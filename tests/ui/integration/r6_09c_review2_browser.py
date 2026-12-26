"""R6 09C final review P1x1 / P2x3 Chromium verification (1280 / 390).

Real official Vite build of `App.tsx` into `--work/dist` (never touches `apps/web/dist`),
real `ApplicationService` + `create_app` over uvicorn loopback TCP. Targeted Playwright
route fault injection used ONLY for:
- A objective GET HTTP 500 inside declared fault window (to hold objective in error state
  so all three retry buttons can each be tested for issuing a real App objective GET).
- A objective GET delayed 2.5s before `route.continue_()` (real response body/status) to
  observe loading Spin state without warning/retry buttons.
Everything else is unmodified real backend responses.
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
A_NAME = "复审终验A项目"
B_NAME = "复审终验B项目"
A_DOMAIN = "A-终验目标领域"
B_DOMAIN = "B-终验目标领域"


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
    for c in candidates:
        if c and c.is_file():
            return str(c)
    raise SystemExit("No Chromium binary found")


def _build_web_dist(out_dir: Path):
    node = shutil.which("node")
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "09c-review2-vite.log"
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
        work = Path(tempfile.mkdtemp(prefix="09c-review2-", dir=str(TMP_PARENT))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ev = work / "evidence"
    (ev / "screenshots").mkdir(parents=True, exist_ok=True)
    dist_dir = work / "dist"
    build_info = _build_web_dist(dist_dir)

    approved_root = work / "approved"
    approved_root.mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(work / "state"), approved_roots=[str(approved_root)])
    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    if (dist_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(dist_dir / "assets")), name="09c-review2-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))

    report = {
        "schema": "xmodel.r6.09c-final-review-fix-verification-browser.v1",
        "state": "FAIL",
        "work_dir": str(work),
        "build": build_info,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "fault_injection_declared": [
            "A 目标 GET 在 fault_window 内返回 HTTP 500（保持目标错误态，验证三个重试按钮各自发出真实 App objective GET）",
            "A 目标 GET 在 route 内 sleep 2.5s 后 continue_（真实响应只延迟送达），用于验证加载中 Spin 且无警告/重试按钮",
            "主动访问 revision=999（真实后端 404）与不匹配 plan_digest（真实 r1 响应被前端摘要核对拒绝）作负例，均在白名单窗口内",
        ],
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in [
            "apps/web/src/App.tsx",
            "apps/web/src/RunWorkbench.tsx",
            "apps/web/src/home/routeContinuation.ts",
            "apps/web/src/home/objectiveSummary.ts",
            "apps/web/src/home/experienceEntry.ts",
            "apps/web/src/home/ObjectiveSummaryDashboard.tsx",
            "apps/web/src/home/LegacyContinuationBar.tsx",
            "tests/ui/integration/r6-home-summary-09c-review.test.tsx",
        ]},
        "widths": {},
        "seed": {},
    }

    try:
        tc = TestClient(app, base_url="http://127.0.0.1")

        def post(path, body, want=(200, 201, 202)):
            r = tc.post(path, json=body)
            assert r.status_code in want, f"POST {path} -> {r.status_code}: {r.text[:400]}"
            return r.json()

        pa = post("/api/v1/projects", {"name": A_NAME, "domain": "translation"})["id"]
        pb = post("/api/v1/projects", {"name": B_NAME, "domain": "translation"})["id"]
        for pid, dom in ((pa, A_DOMAIN), (pb, B_DOMAIN)):
            r = tc.put(f"/api/v1/projects/{pid}/objectives/default", json={
                "languages": ["zh", "my"], "domain": dom, "deployment": "offline-mobile", "quality_priorities": ["quality"],
            })
            assert r.status_code == 200, r.text

        # Real 05C pinned plan with TWO revisions sharing plan_id (r1 and r2, distinct plan_digest).
        td_clean_raw = {
            "project_id": pb, "template_id": "tplRev2Final", "revision": 1, "title": "终验计划模板",
            "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            "nodes": [{
                "id": "n1", "kind": "capability", "capability": "engineering.cpu_scripted",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}},
                "inputs": {}, "parameters": {"emit": {"x": 1}}, "depends_on": [],
            }],
            "parameters": {"steps": {"type": "integer", "default": 1, "minimum": 1, "maximum": 10}},
            "metadata": {"task_type": "data"},
        }
        trev = TemplateRevision(**td_clean_raw)
        t = trev.to_dict()
        svc.template_save(pb, t)
        pv1 = post(f"/api/v1/projects/{pb}/plans/preview", {"bindings": {"template": t}, "overrides": {}})
        assert pv1["preflight"]["state"] == "READY", pv1["preflight"]
        pdg1, plan_id_b = pv1["plan_digest"], pv1["plan"]["plan_id"]
        post(f"/api/v1/projects/{pb}/plans", {"bindings": {"template": t}, "overrides": {}, "preview_digest": pdg1})

        pv2 = post(f"/api/v1/projects/{pb}/plans/preview",
                   {"bindings": {"template": t}, "overrides": {"steps": 2}, "prior_plan_digest": pdg1})
        assert pv2["preflight"]["state"] == "READY", pv2["preflight"]
        pdg2 = pv2["plan_digest"]
        assert pdg2 != pdg1
        post(f"/api/v1/projects/{pb}/plans",
             {"bindings": {"template": t}, "overrides": {"steps": 2}, "preview_digest": pdg2, "prior_plan_digest": pdg1})

        # Confirm exact dagPlan revision endpoint returns respective digests.
        g1 = tc.get(f"/api/v1/projects/{pb}/plans/{plan_id_b}", params={"revision": 1})
        assert g1.status_code == 200 and g1.json()["plan_digest"] == pdg1, g1.text[:300]
        report["seed"] = {"pid_a": pa, "pid_b": pb, "plan_id_b": plan_id_b, "pdg1": pdg1, "pdg2": pdg2,
                          "plan_revision_r2": pv2["plan"].get("revision")}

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
                        wreport = {"checks": [], "page_errors": [], "console_errors_unexpected": [],
                                   "http_errors_unexpected": [], "screenshots": []}
                        checks = wreport["checks"]
                        fault_window = {"open": False}
                        obj_get = {"n": 0}
                        allowed_http_errors: list = []  # dict matcher entries

                        def check(name, cond, detail=None):
                            checks.append({"name": name, "pass": bool(cond), "detail": detail})
                            if not cond:
                                raise AssertionError(f"[{width}] check failed: {name}: {str(detail)[:600]}")

                        ctx = await browser.new_context(viewport={"width": width, "height": height})
                        page = await ctx.new_page()
                        page.on("pageerror", lambda e: wreport["page_errors"].append(str(e)))

                        def on_console(m):
                            if m.type != "error":
                                return
                            if fault_window["open"] and ("500" in m.text or "404" in m.text or "Failed to load resource" in m.text):
                                wreport.setdefault("console_expected_fault", []).append(m.text)
                            else:
                                wreport["console_errors_unexpected"].append(m.text)

                        def on_response(resp):
                            if "/api/v1/" in resp.url and resp.status >= 400:
                                path = "/api/v1/" + resp.url.split("/api/v1/", 1)[1].split("?", 1)[0]
                                if any(resp.request.method == m and path.startswith(pfx) and resp.status == st
                                       for (m, pfx, st) in allowed_http_errors):
                                    wreport.setdefault("http_expected_negative", []).append(
                                        {"method": resp.request.method, "path": path, "status": resp.status})
                                else:
                                    wreport["http_errors_unexpected"].append(
                                        {"method": resp.request.method, "path": path, "status": resp.status})

                        def on_request(req):
                            if req.method == "GET" and f"/api/v1/projects/{pa}/objectives/default" in req.url:
                                obj_get["n"] += 1

                        page.on("console", on_console)
                        page.on("response", on_response)
                        page.on("request", on_request)

                        async def click_global_refresh():
                            await page.locator(".topbar button").filter(has_text=re.compile(r"刷\s*新")).first.click()

                        async def select_project(name):
                            await page.locator('[aria-label="当前项目"]').first.click()
                            await page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=name).first.click()

                        try:
                            # ============ 1. P1 无 pid 段 hash project 保留（B SPA 跳 A + reload）============
                            variants = [
                                ("#/legacy/runs?project=" + pa, "runs", "hash_query"),
                                ("#runs?project=" + pa, "runs", "hash_query"),
                                ("#/legacy/evaluation?project=" + pa, "evaluation", "hash_query"),
                                (f"?project={pa}#/legacy/runs", "runs", "outer_query"),
                                (f"?project={pa}#runs", "runs", "outer_query"),
                                (f"?project={pa}#/legacy/evaluation", "evaluation", "outer_query"),
                            ]
                            for idx, (target, legacy_page, kind) in enumerate(variants):
                                await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                                await expect(page.get_by_label("目标领域")).to_have_value(B_DOMAIN, timeout=20000)
                                await page.evaluate("() => { window.__spaKeepMarker = 'alive'; }")
                                if kind == "hash_query":
                                    await page.evaluate("h => { window.location.hash = h; }", target)
                                else:
                                    await page.evaluate("u => { history.pushState(null, '', u); window.dispatchEvent(new PopStateEvent('popstate')); }", target)
                                await expect(page.get_by_text(f"旧版入口：{legacy_page}", exact=False).first).to_be_visible(timeout=15000)
                                await expect(page.locator(".project-select .ant-select-selection-item").first).to_have_text(A_NAME, timeout=15000)
                                marker_before = await page.evaluate("() => window.__spaKeepMarker || null")
                                hash_after = await page.evaluate("() => location.hash")
                                check(f"spa-jump-{idx}-B-to-A-no-reload-project-preserved",
                                      marker_before == "alive" and pa in hash_after, {"url": page.url, "marker": marker_before})

                                await page.reload(wait_until="domcontentloaded")
                                await expect(page.get_by_text(f"旧版入口：{legacy_page}", exact=False).first).to_be_visible(timeout=20000)
                                await expect(page.locator(".project-select .ant-select-selection-item").first).to_have_text(A_NAME, timeout=20000)
                                marker_after = await page.evaluate("() => window.__spaKeepMarker || null")
                                check(f"reload-after-jump-{idx}-still-project-A", marker_after is None, page.url)

                            # ============ 2. P2 三个重新读取按钮发 objective GET ============
                            await page.goto(f"{base_url}/#/projects/{pa}/home", wait_until="domcontentloaded")
                            await expect(page.get_by_label("目标领域")).to_have_value(A_DOMAIN, timeout=20000)

                            fault_re = re.compile(rf"/api/v1/projects/{re.escape(pa)}/objectives/default")

                            async def fail_a_obj(route):
                                await route.fulfill(status=500, content_type="application/json",
                                                    body=json.dumps({"detail": "final review fault 500"}))

                            await page.route(fault_re, fail_a_obj)
                            fault_window["open"] = True
                            allowed_http_errors.append(("GET", f"/api/v1/projects/{pa}/objectives/default", 500))
                            try:
                                async with page.expect_request(lambda r: r.method == "GET" and f"/api/v1/projects/{pa}/objectives/default" in r.url, timeout=10000):
                                    await click_global_refresh()
                                await page.get_by_test_id("objective-editor-error").wait_for(state="visible", timeout=15000)
                                await page.get_by_test_id("summary-objective-error").wait_for(state="visible", timeout=10000)

                                b1 = page.get_by_test_id("summary-retry-objective-btn")
                                b2 = page.get_by_test_id("next-action-act-retry-objective").locator("button").first
                                b3 = page.locator("button").filter(has_text="重新读取目标与摘要").first
                                for label, btn in (("card", b1), ("next-action", b2), ("blocker", b3)):
                                    await expect(btn).to_be_visible(timeout=5000)
                                    before = obj_get["n"]
                                    async with page.expect_request(lambda r: r.method == "GET" and f"/api/v1/projects/{pa}/objectives/default" in r.url, timeout=10000):
                                        await btn.click()
                                    check(f"retry-btn-{label}-issued-objective-get", obj_get["n"] > before, {"before": before, "after": obj_get["n"]})
                            finally:
                                fault_window["open"] = False
                                await page.unroute(fault_re, fail_a_obj)

                            # After removing fault, card retry recovers real objective.
                            async with page.expect_request(lambda r: r.method == "GET" and f"/api/v1/projects/{pa}/objectives/default" in r.url, timeout=10000):
                                await page.get_by_test_id("summary-retry-objective-btn").click()
                            await expect(page.get_by_label("目标领域")).to_have_value(A_DOMAIN, timeout=15000)
                            check("retry-recovers-real-objective-once-server-healthy", True)

                            # ============ 3. P2 加载中 Spin 且无警告/retry ============
                            delay_re = re.compile(rf"/api/v1/projects/{re.escape(pa)}/objectives/default")

                            async def slow_a(route):
                                await asyncio.sleep(2.5)
                                await route.continue_()

                            await page.route(delay_re, slow_a)
                            try:
                                await select_project(B_NAME)
                                await expect(page.get_by_label("目标领域")).to_have_value(B_DOMAIN, timeout=15000)
                                await select_project(A_NAME)
                                await page.get_by_test_id("objective-summary-loading").wait_for(state="visible", timeout=3000)
                                spin_count = await page.get_by_test_id("objective-summary-loading").locator(".ant-spin").count()
                                check("loading-renders-Spin-and-no-warning-or-retry",
                                      spin_count >= 1
                                      and await page.get_by_test_id("summary-objective-error").count() == 0
                                      and await page.get_by_test_id("summary-retry-objective-btn").count() == 0
                                      and await page.get_by_test_id("next-action-act-retry-objective").count() == 0
                                      and await page.get_by_test_id("objective-save-btn").is_disabled())
                                await expect(page.get_by_label("目标领域")).to_have_value(A_DOMAIN, timeout=10000)
                                await expect(page.get_by_test_id("objective-summary-loading")).to_be_hidden(timeout=5000)
                                check("loading-spin-clears-when-objective-loaded", True)
                            finally:
                                await page.unroute(delay_re, slow_a)

                            # ============ 4. P2 blocker id / 旧 revision 精确加载与不顶替 ============
                            await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                            await page.get_by_test_id("summary-plan-row").first.wait_for(state="visible", timeout=20000)
                            digests_in_rows = await page.get_by_test_id("summary-plan-row").evaluate_all("els => els.map(e => e.getAttribute('data-plan-digest'))")
                            check("plan-rows-dedup-by-planDigest-keep-both-r1-r2-digests",
                                  pdg1 in digests_in_rows and pdg2 in digests_in_rows and len(digests_in_rows) == len(set(digests_in_rows)), digests_in_rows)

                            row_r1 = page.locator(f'[data-testid="summary-plan-row"][data-plan-digest="{pdg1}"]')
                            link_href = await row_r1.locator("a").first.get_attribute("href") or ""
                            link_txt = await row_r1.locator("a").first.inner_text()
                            check("r1-row-link-carries-revision-and-plan_digest",
                                  "revision=1" in link_href and pdg1 in link_href and "r1" in link_txt, {"href": link_href, "text": link_txt})

                            plan_req_urls: list[str] = []
                            page.on("request", lambda r: plan_req_urls.append(r.url) if f"/plans/{plan_id_b}?" in r.url else None)
                            await row_r1.locator("a").first.click()
                            await page.get_by_test_id("plan-revision-deeplink-card").wait_for(state="visible", timeout=20000)
                            await expect(page.get_by_test_id("plan-revision-loaded-value")).to_contain_text("已加载精确版本 r1", timeout=20000)
                            await expect(page.get_by_test_id("plan-revision-digest")).to_have_text(pdg1, timeout=10000)
                            sent_rev1 = any("revision=1" in u for u in plan_req_urls)
                            note_txt = await page.get_by_test_id("plan-revision-note").inner_text()
                            check("r1-revision-link-dagPlan-loads-exact-r1-and-digest-match",
                                  sent_rev1 and pdg1 != pdg2, plan_req_urls[:3])
                            check("plan-revision-note-does-not-imply-lower-workbench-pinned",
                                  "下方通用计划工作台按 plan_id" in note_txt and "不表示下方通用工作台已钉住" in note_txt)
                            # Workbench's own async start()/selectPlan replaceState must not strip revision/plan_digest.
                            await page.wait_for_timeout(600)
                            pos_url = page.url
                            check("r1-deep-link-query-survives-run-workbench-sync",
                                  "revision=1" in pos_url and pdg1 in pos_url and f"#/projects/{pb}/plans" in pos_url
                                  and await page.get_by_test_id("plan-revision-deeplink-card").count() == 1
                                  and await page.get_by_test_id("plan-revision-loaded-value").count() == 1,
                                  {"url": pos_url})
                            await page.get_by_test_id("plan-revision-deeplink-card").screenshot(
                                path=str(ev / "screenshots" / f"09C-p2-plan-revision-r1-{width}.png"))

                            # Negative 1: wrong plan_digest -> mismatch error, no loaded version shown.
                            # Real-browser stability stress (no assertion retry): exercises BOTH
                            # same-document SPA hash change racing in-flight workbench start() AND
                            # full cross-document reload; every trial must mount and KEEP the error card.
                            mismatch_trials: list[dict] = []
                            fault_window["open"] = True
                            try:
                                for mode, count in (("spa-hash-race", 6), ("full-reload", 4)):
                                    for i in range(count):
                                        bad_digest = ("f" if (i + len(mode)) % 2 else "e") * 64
                                        clean_plans_url = f"{base_url}/#/projects/{pb}/plans/{plan_id_b}"
                                        neg_url = f"{base_url}/#/projects/{pb}/plans/{plan_id_b}?revision=1&plan_digest={bad_digest}"
                                        if mode == "spa-hash-race":
                                            # Vary a non-preserved marker so each trial starts from a fresh document load.
                                            await page.goto(f"{base_url}/?trial_seed={i}#/projects/{pb}/plans/{plan_id_b}",
                                                            wait_until="domcontentloaded")
                                            # Immediately change only hash query while start() requests are still in flight.
                                            await page.evaluate(
                                                "h => { window.location.hash = h; }",
                                                f"#/projects/{pb}/plans/{plan_id_b}?revision=1&plan_digest={bad_digest}",
                                            )
                                        else:
                                            await page.goto(
                                                f"{base_url}/?reload_trial={i}&revision=1&plan_digest={bad_digest}#/projects/{pb}/plans/{plan_id_b}",
                                                wait_until="domcontentloaded")
                                        # Single expectation (no retry-to-pass loop); fail immediately if card never mounts.
                                        await page.get_by_test_id("plan-revision-error").wait_for(state="visible", timeout=20000)
                                        await page.wait_for_timeout(500)
                                        err_loc = page.get_by_test_id("plan-revision-error")
                                        card_loc = page.get_by_test_id("plan-revision-deeplink-card")
                                        cur_url = page.url
                                        ok = (
                                            await err_loc.count() == 1
                                            and await err_loc.is_visible()
                                            and "不一致" in await err_loc.inner_text()
                                            and await card_loc.count() == 1
                                            and await page.get_by_test_id("plan-revision-loaded-value").count() == 0
                                            and "revision=1" in cur_url
                                            and bad_digest in cur_url
                                            and f"#/projects/{pb}/plans/" in cur_url
                                        )
                                        rec = {"mode": mode, "iteration": i, "pass": ok, "url": cur_url}
                                        mismatch_trials.append(rec)
                                        if not ok:
                                            raise AssertionError(f"negative-1 stability trial failed: {rec}")
                            finally:
                                fault_window["open"] = False
                            check("negative1-wrong-digest-10x-never-unmounts-never-loses-query",
                                  len(mismatch_trials) == 10 and all(t["pass"] for t in mismatch_trials), mismatch_trials)

                            # Negative 2: revision=999 (real HTTP 404) -> error card, never latest r2.
                            allowed_http_errors.append(("GET", f"/api/v1/projects/{pb}/plans/{plan_id_b}", 404))
                            fault_window["open"] = True
                            try:
                                await page.goto(f"{base_url}/#/projects/{pb}/plans/{plan_id_b}?revision=999&plan_digest={pdg1}", wait_until="domcontentloaded")
                                await page.get_by_test_id("plan-revision-error").wait_for(state="visible", timeout=20000)
                                await page.wait_for_timeout(300)
                                check("unknown-revision-404-never-shows-latest-r2",
                                      await page.get_by_test_id("plan-revision-loaded-value").count() == 0
                                      and "未用最新版本顶替" in await page.get_by_test_id("plan-revision-deeplink-card").inner_text()
                                      and "revision=999" in page.url)
                            finally:
                                fault_window["open"] = False

                            # Plan preflight HOLD blocker id planDigest check via real blocked plan? Covered in tsx; verify
                            # homepage plan link layout has no 390 horizontal overflow.
                            m = await page.evaluate("() => ({doc: document.documentElement.scrollWidth, win: window.innerWidth})")
                            check("final-plans-page-no-horizontal-overflow", m["doc"] <= m["win"], m)

                            check("zero-page-errors", len(wreport["page_errors"]) == 0, wreport["page_errors"][:3])
                            check("zero-unexpected-console-errors", len(wreport["console_errors_unexpected"]) == 0, wreport["console_errors_unexpected"][:5])
                            check("zero-unexpected-http-errors", len(wreport["http_errors_unexpected"]) == 0, wreport["http_errors_unexpected"][:5])

                            # ============ 5. 10B 首页经验入口 -> 正式 ExperienceAdvisorPanel 路由（隔离 context）============
                            # Separate context keeps templates/09B mount diagnostics isolated from core 09C arrays;
                            # this context has its own strict zero-unexpected checks at the end.
                            exp_w = {"checks": [], "page_errors": [], "console_errors_unexpected": [],
                                     "http_errors_unexpected": [], "screenshots": []}
                            exp_advisor_reqs: list[dict] = []
                            exp_advisor_resps: list[dict] = []
                            exp_ctx = await browser.new_context(viewport={"width": width, "height": height})
                            exp_page = await exp_ctx.new_page()

                            def echeck(name, cond, detail=None):
                                exp_w["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
                                if not cond:
                                    raise AssertionError(f"[{width}] experience check failed: {name}: {str(detail)[:700]}")

                            exp_page.on("pageerror", lambda e: exp_w["page_errors"].append(str(e)))

                            def on_exp_console(m):
                                if m.type == "error":
                                    exp_w["console_errors_unexpected"].append(m.text)

                            def on_exp_response(resp):
                                if "/api/v1/projects/" in resp.url and "/experience-advisor/" in resp.url:
                                    exp_advisor_resps.append({"method": resp.request.method, "url": resp.url, "status": resp.status})
                                if "/api/v1/" in resp.url and resp.status >= 400:
                                    path = "/api/v1/" + resp.url.split("/api/v1/", 1)[1].split("?", 1)[0]
                                    exp_w["http_errors_unexpected"].append(
                                        {"method": resp.request.method, "path": path, "status": resp.status})

                            def on_exp_request(req):
                                if "/api/v1/projects/" in req.url and "/experience-advisor/" in req.url:
                                    exp_advisor_reqs.append({"method": req.method, "url": req.url})

                            exp_page.on("console", on_exp_console)
                            exp_page.on("response", on_exp_response)
                            exp_page.on("request", on_exp_request)

                            async def select_exp_project(name):
                                await exp_page.locator('[aria-label="当前项目"]').first.click()
                                await exp_page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=name).first.click()

                            try:
                                await exp_page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                                await exp_page.get_by_test_id("experience-advisor-status-tag").wait_for(state="visible", timeout=20000)
                                await exp_page.locator('[data-testid="plan-experience-entry-btn"][data-plan-id="' + plan_id_b + '"]').first.wait_for(state="visible", timeout=20000)
                                await exp_page.wait_for_timeout(800)
                                card_txt = await exp_page.get_by_test_id("summary-experience-card").inner_text()
                                entry_btn = exp_page.get_by_test_id("experience-advisor-entry-btn")
                                entry_href = await entry_btn.get_attribute("href")
                                plan_entry = exp_page.locator(f'[data-testid="plan-experience-entry-btn"][data-plan-id="{plan_id_b}"]').first
                                plan_entry_href = await plan_entry.get_attribute("href")
                                plan_entry_tag = await plan_entry.evaluate("el => el.tagName")
                                echeck("home-experience-no-hardcoded-unavailable-entry-enabled-and-zero-api-calls",
                                       len(exp_advisor_reqs) == 0
                                       and "正式入口可用" in card_txt and "修复中" not in card_txt and "暂不可用" not in card_txt
                                       and "未通过独立审查" not in card_txt
                                       and await exp_page.get_by_test_id("experience-advisor-panel").count() == 0
                                       and await entry_btn.evaluate("el => el.tagName") == "A"
                                       and entry_href == f"#/projects/{pb}/templates"
                                       and not await entry_btn.is_disabled()
                                       and plan_entry_tag == "A" and plan_entry_href == f"#/projects/{pb}/templates"
                                       and not await plan_entry.is_disabled(),
                                       {"card": card_txt[:240], "entry_href": entry_href, "plan_href": plan_entry_href,
                                        "advisor_reqs_on_home": exp_advisor_reqs})
                                m_home = await exp_page.evaluate("() => ({doc: document.documentElement.scrollWidth, win: window.innerWidth})")
                                echeck("home-experience-entry-layout-no-overflow", m_home["doc"] <= m_home["win"], m_home)
                                await exp_page.get_by_test_id("summary-experience-card").screenshot(
                                    path=str(ev / "screenshots" / f"09C-p2-home-experience-card-{width}.png"))
                                exp_w["screenshots"].append(f"09C-p2-home-experience-card-{width}.png")

                                # Main card entry -> real templates route + mounted formal panel + real 200 GET /experiences.
                                async with exp_page.expect_response(
                                    lambda r: r.request.method == "GET" and f"/api/v1/projects/{pb}/experience-advisor/experiences" in r.url,
                                    timeout=25000,
                                ) as first_search_info:
                                    await entry_btn.click()
                                first_search_resp = await first_search_info.value
                                await exp_page.get_by_test_id("experience-advisor-panel").wait_for(state="visible", timeout=20000)
                                await expect(exp_page.get_by_label("09B目标领域")).to_have_value(B_DOMAIN, timeout=20000)
                                await exp_page.wait_for_timeout(600)
                                echeck("formal-advisor-route-mounted-real-search-200-project-B",
                                       f"#/projects/{pb}/templates" in exp_page.url
                                       and await exp_page.locator(".project-select .ant-select-selection-item").first.inner_text() == B_NAME
                                       and first_search_resp.status == 200
                                       and await exp_page.get_by_test_id("09b-error-alert").count() == 0,
                                       {"url": exp_page.url, "search_status": first_search_resp.status})

                                # Plan row experience entry -> same formal route; panel's plan scope search works for real plan B.
                                await exp_page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                                plan_btn = exp_page.locator(f'[data-testid="plan-experience-entry-btn"][data-plan-id="{plan_id_b}"]').first
                                await plan_btn.wait_for(state="visible", timeout=20000)
                                await plan_btn.click()
                                await exp_page.get_by_test_id("experience-advisor-panel").wait_for(state="visible", timeout=20000)
                                await exp_page.locator('label').filter(has_text="计划内查看").first.click()
                                await exp_page.get_by_test_id("09b-plan-id-input").fill(plan_id_b)
                                async with exp_page.expect_response(
                                    lambda r: r.request.method == "GET" and "/experience-advisor/experiences" in r.url
                                    and "scope=plan" in r.url and f"plan_id={plan_id_b}" in r.url,
                                    timeout=25000,
                                ) as plan_search_info:
                                    await exp_page.get_by_test_id("09b-search-btn").click()
                                plan_search_resp = await plan_search_info.value
                                await exp_page.wait_for_timeout(500)
                                echeck("plan-row-experience-entry-opens-panel-and-plan-search-200",
                                       plan_search_resp.status == 200 and await exp_page.get_by_test_id("09b-error-alert").count() == 0,
                                       {"status": plan_search_resp.status, "url": plan_search_resp.url})

                                # Project switch B -> A while on formal panel: route project updates, state resets,
                                # zero subsequent advisor calls go to project B.
                                before_switch_req_idx = len(exp_advisor_reqs)
                                await select_exp_project(A_NAME)
                                await expect(exp_page.locator(".project-select .ant-select-selection-item").first).to_have_text(A_NAME, timeout=15000)
                                await expect(exp_page.get_by_label("09B目标领域")).to_have_value(A_DOMAIN, timeout=20000)
                                await expect(exp_page.get_by_label("09B全局检索")).to_be_checked(timeout=10000)
                                # Switch radio to plan view temporarily to verify planId state was reset to empty (no B plan leak).
                                await exp_page.locator('label').filter(has_text="计划内查看").first.click()
                                await expect(exp_page.get_by_test_id("09b-plan-id-input")).to_have_value("", timeout=10000)
                                await exp_page.locator('label').filter(has_text="全局检索").first.click()
                                await expect(exp_page.get_by_label("09B全局检索")).to_be_checked(timeout=10000)
                                await exp_page.wait_for_timeout(800)
                                after_switch_reqs = exp_advisor_reqs[before_switch_req_idx:]
                                a_urls = [r["url"] for r in after_switch_reqs]
                                echeck("project-switch-on-advisor-route-uses-only-new-project-and-resets-scope",
                                       f"#/projects/{pa}/templates" in exp_page.url
                                       and len(a_urls) > 0
                                       and all(f"/api/v1/projects/{pa}/experience-advisor/" in u for u in a_urls)
                                       and not any(f"/projects/{pb}/" in u for u in a_urls)
                                       and await exp_page.get_by_test_id("09b-error-alert").count() == 0,
                                       {"url": exp_page.url, "advisor_reqs_after_switch": a_urls})

                                echeck("experience-journey-zero-page-console-http-errors",
                                       len(exp_w["page_errors"]) == 0
                                       and len(exp_w["console_errors_unexpected"]) == 0
                                       and len(exp_w["http_errors_unexpected"]) == 0
                                       and all(r["status"] == 200 for r in exp_advisor_resps),
                                       {"page_errors": exp_w["page_errors"][:3],
                                        "console_errors": exp_w["console_errors_unexpected"][:5],
                                        "http_errors": exp_w["http_errors_unexpected"][:5],
                                        "advisor_bad_resps": [r for r in exp_advisor_resps if r["status"] != 200][:5]})
                                await exp_page.get_by_test_id("experience-advisor-panel").scroll_into_view_if_needed()
                                await exp_page.screenshot(path=str(ev / "screenshots" / f"09C-p2-experience-advisor-{width}.png"), full_page=False)
                                exp_w["screenshots"].append(f"09C-p2-experience-advisor-{width}.png")
                                exp_w["state"] = "PASS"
                                wreport["experience_journey"] = exp_w
                            except Exception as exc:
                                exp_w["state"] = "FAIL"
                                exp_w["error"] = str(exc)
                                wreport["experience_journey"] = exp_w
                                try:
                                    await exp_page.screenshot(path=str(ev / "screenshots" / f"09C-p2-experience-FAILURE-{width}.png"), full_page=False)
                                except Exception:
                                    pass
                                raise
                            finally:
                                await exp_ctx.close()

                            await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                            await page.get_by_test_id("objective-summary-dashboard").wait_for(state="visible", timeout=20000)
                            await page.screenshot(path=str(ev / "screenshots" / f"09C-review2-home-{width}.png"), full_page=True)
                            wreport["screenshots"].append(f"09C-review2-home-{width}.png")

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
                                await page.screenshot(path=str(ev / "screenshots" / f"09C-review2-FAILURE-{width}.png"), full_page=True)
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
        report_path = ev / "09C-review2-browser-report.json"
        with open(report_path, "w", encoding="utf-8", newline="\n") as rf:
            rf.write(json.dumps(report, ensure_ascii=False, indent=2))
        if args.archive_evidence is not None and report["state"] == "PASS":
            arch = args.archive_evidence.resolve()
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, arch / "09C-p2-sync-and-10b-browser-report.json")
            for rel in (
                "09C-p2-plan-revision-r1-1280.png", "09C-p2-plan-revision-r1-390.png",
                "09C-p2-home-experience-card-1280.png", "09C-p2-home-experience-card-390.png",
                "09C-p2-experience-advisor-1280.png", "09C-p2-experience-advisor-390.png",
            ):
                p = ev / "screenshots" / rel
                if p.is_file():
                    shutil.copy2(p, arch / rel)
        try:
            svc.close()
        except Exception:
            pass
    return report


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
