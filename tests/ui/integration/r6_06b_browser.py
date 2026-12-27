"""Real Chromium 1280/390 journey for R6 06B execution plan & task detail.

Starts the real FastAPI ApplicationService on a loopback port (serving the built
apps/web/dist from the SAME origin), backed by real SQLite ledgers, real 05C plan
compiler + confirmation + HOLD + 06A dispatch, real CPU supervisor child workers
and real /chats persistence. Uses Playwright with a real Chromium binary.
Never mocks responses, never fakes completion, never touches GPU or network.

Usage:
  python tests/ui/integration/r6_06b_browser.py \
      --dist apps/web/dist --evidence <new-empty-dir>
"""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.contracts.template_graph import TemplateRevision


def _find_chromium(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_chrome = os.environ.get("CHROME_PATH")
    if env_chrome:
        candidates.append(Path(env_chrome))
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


def _load_eng_helpers(repo_root):
    spec = importlib.util.spec_from_file_location(
        "dur06a_browser", str(repo_root / "tests" / "api" / "test_r6_durable_engine_api.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class SeedHelper:
    """Uses real HTTP routes (in-process TestClient) only to create initial fixtures."""

    def __init__(self, app, svc, pid):
        self.svc = svc
        self.pid = pid
        self.c = TestClient(app, base_url="http://127.0.0.1")
        self.base = f"/api/v1/projects/{pid}"

    def pin(self, nodes, template_id, tag, m):
        t = TemplateRevision(
            project_id=self.pid, template_id=template_id, revision=1, title="06B " + tag,
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes, parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        td = t.to_dict()
        self.svc.template_save(self.pid, td)
        r = self.c.post(self.base + "/plans/preview", json={"bindings": {"template": td}, "overrides": {}})
        assert r.status_code == 200, r.text
        prev = r.json()
        assert prev["preflight"]["state"] == "READY", prev["preflight"].get("issues")
        pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        rp = self.c.post(self.base + "/plans", json={"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg})
        assert rp.status_code == 200, rp.text
        rc = self.c.post(self.base + f"/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "cf-browser-" + tag})
        assert rc.status_code == 200, rc.text
        return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
                "confirmation_id": rc.json()["confirmation_id"]}

    def dispatch(self, info, key, background):
        rh = self.c.post(self.base + f"/plans/{info['plan_id']}/runs", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        assert rh.status_code == 202, rh.text
        hold_id = rh.json()["run_id"]
        rd = self.c.post(self.base + f"/plans/{info['plan_id']}/runs/{hold_id}/dispatch",
                         json={"confirmed": True, "background": background})
        assert rd.status_code == 202, rd.text
        return rd.json()["run_id"]


def _http_json(base_url, path, body=None):
    url = base_url + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", default=None, help="apps/web/dist (default repo apps/web/dist)")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    args = parser.parse_args()

    out = args.evidence.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("evidence dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parents[3]
    dist = Path(args.dist).resolve() if args.dist else (repo_root / "apps" / "web" / "dist")
    index_file = dist / "index.html"
    if not index_file.is_file():
        raise SystemExit("dist build missing: " + str(index_file))

    m = _load_eng_helpers(repo_root)
    state_root = Path(tempfile.mkdtemp(prefix="r6-06b-browser-state-"))
    svc = ApplicationService(str(state_root / "app"), approved_roots=[str(state_root)])

    def forbidden_probe(*a, **kw):
        raise AssertionError("06B browser journey must never call environment/GPU probe")
    svc.environment_probe = forbidden_probe
    svc.environments.probe = forbidden_probe

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-06b-build-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist):
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    pid = svc.create_project("06B Chromium 真实执行项目", "translation")["id"]
    sh = SeedHelper(app, svc, pid)

    # Plan E: external terminal task -> every run parks in WAITING_EXTERNAL (never fake COMPLETE).
    # Non-transitive skip edge side -> ext (stage 0 -> stage 2) tests cross-group edges.
    plan_ext_info = sh.pin([
        m.eng_node("a", params={"emit": {"loss": 0.8, "step": 1,
            "metrics": [{"step": 1, "loss": 0.8}, {"step": 2, "loss": 0.45}],
            "note": "prepared payload password=hunter2-inline token=sk-abcdef1234567890"}}),
        m.eng_node("side", params={"emit": {"loss": 0.7, "step": 1}}),
        m.eng_node("b", deps=["a"], params={"emit": {"loss": 0.4, "step": 2}}),
        m.external_node("ext", ["b", "side"]),
    ], "browser-06b-ext-plan", "06B-浏览器外部等待计划", m)

    # Plan P: pausable scripted task train with wait_marker -> resume -> new attempt.
    plan_pause_info = sh.pin([
        m.eng_node("prep", params={"emit": {"loss": 0.9, "step": 1}}),
        m.eng_node("train", deps=["prep"], params={"wait_marker": "go-train.txt", "wait_timeout_seconds": 180,
                                                   "emit": {"loss": 0.33, "step": 4}}),
        m.eng_node("side", deps=["prep"], params={"emit": {"loss": 0.5, "step": 2}}),
        m.external_node("join_ext", ["train", "side"]),
    ], "browser-06b-pause-plan", "06B-浏览器暂停恢复计划", m)

    ext_run_id = sh.dispatch(plan_ext_info, "rk-browser-ext-seed", True)
    deadline = time.monotonic() + 40.0
    while time.monotonic() < deadline:
        row = svc.store.run(ext_run_id)
        tmap = {t["task_id"]: t["status"] for t in svc.store.dag_tasks(ext_run_id)}
        if row["state"] == "WAITING_EXTERNAL" and tmap.get("ext") == "WAITING_EXTERNAL" and tmap.get("b") == "SUCCEEDED":
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("seed external run did not park")

    with svc.store._tx() as db:
        svc.store._event(db, ext_run_id, "AUDIT_NOTE", {
            "task_id": "ext", "password": "hunter2-secret", "api_key": "sk-test-123",
            "note": "seed secret audit password=hunter2-inline",
        })

    # Four runs with identical created_at on plan_ext -> tie broken by run_id DESC.
    orig_clock = svc.store.clock
    fixed_created_at = 3100000000.0
    svc.store.clock = lambda: fixed_created_at
    tie_ids = [sh.dispatch(plan_ext_info, f"rk-browser-tie-{i}", False) for i in range(4)]
    svc.store.clock = orig_clock
    tie_ids_desc = sorted(tie_ids, reverse=True)

    # Start real background supervisor on loopback uvicorn server.
    loop = asyncio.new_event_loop()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", access_log=False, loop="asyncio"))
    port_box = []

    async def serve_runner():
        asyncio.set_event_loop(loop)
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
        asyncio.set_event_loop(loop)
        loop.run_until_complete(serve_runner())

    th = threading.Thread(target=thread_main, daemon=True)
    th.start()
    deadline = time.monotonic() + 30.0
    while not port_box and time.monotonic() < deadline:
        time.sleep(0.05)
    if not port_box:
        raise RuntimeError("uvicorn port not bound")
    base_url = f"http://127.0.0.1:{port_box[0]}"

    # HTTP helpers against the live server for creating fresh runs per width.
    def http_dispatch(info, key, background=True):
        hold = _http_json(base_url, f"/api/v1/projects/{pid}/plans/{info['plan_id']}/runs", {
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        disp = _http_json(base_url,
            f"/api/v1/projects/{pid}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch",
            {"confirmed": True, "background": background})
        return disp["run_id"]

    report = {
        "schema": "xmodel.r6.06b-browser.v1",
        "state": "FAIL",
        "base_url": base_url,
        "project_id": pid,
        "main_plan_id": plan_ext_info["plan_id"],
        "main_plan_digest": plan_ext_info["plan_digest"],
        "ext_run_id": ext_run_id,
        "tie_run_ids_desc": tie_ids_desc,
        "browser_executable": None,
        "browser_version": None,
        "widths": {},
        "gpu": "NOT_RUN",
        "training": "CPU_ENGINEERING_ONLY_NO_MODEL_TRAINING",
        "model_quality": "NOT_RUN",
        "completion_policy": "No fake completion: external node parks runs in real WAITING_EXTERNAL; pause/resume/attempts/cancel verified in real SQLite and via UI.",
    }

    def check(width_report, name, detail=None):
        width_report["checks"].append({"name": name, "state": "PASS", "detail": detail if detail is not None else True})
        print(f"  [PASS] {name}", flush=True)

    try:
        chromium_path = _find_chromium(args.chromium)
        report["browser_executable"] = chromium_path
        with sync_playwright() as p:
            launch_kw = {"headless": True}
            if chromium_path:
                launch_kw["executable_path"] = chromium_path
            browser = p.chromium.launch(**launch_kw)
            report["browser_version"] = browser.version
            print(f"Chromium version={browser.version} path={chromium_path}", flush=True)
            try:
                dims = [(w, h) for (w, h) in ((1280, 900), (390, 844)) if str(w) in args.widths.split(",")]
                for width, height in dims:
                    tag = str(width)
                    wr = {
                        "viewport": {"width": width, "height": height},
                        "checks": [],
                        "reconnect_records": [],
                        "console_errors_unexpected": [],
                        "console_network_expected": [],
                        "page_errors": [],
                        "request_failures_unexpected": [],
                        "request_failures_expected": [],
                        "screenshots": {},
                        "deep_links": {},
                    }
                    report["widths"][tag] = wr
                    ctx = browser.new_context(viewport={"width": width, "height": height},
                                              permissions=["clipboard-read", "clipboard-write"])
                    page = ctx.new_page()

                    fault = {"abort_logs": False, "windows": [], "open_fault": None}
                    expected_neg = ["no-such-task"]

                    def note_fault_start(label):
                        fault["open_fault"] = {"label": label, "start": time.monotonic()}

                    def note_fault_end():
                        if fault["open_fault"] is not None:
                            fault["open_fault"]["end"] = time.monotonic() + 2.5
                            fault["windows"].append(fault["open_fault"])
                            fault["open_fault"] = None

                    def in_fault_window(t):
                        return any(w["start"] - 0.2 <= t <= w["end"] for w in fault["windows"])

                    def on_console(msg):
                        if msg.type != "error":
                            return
                        t = time.monotonic()
                        loc = (msg.location or {}).get("url", "") if isinstance(msg.location, dict) else str(msg.location)
                        txt = msg.text
                        is_res = txt.startswith("Failed to load resource")
                        if (is_res and ("no-such-task" in loc or in_fault_window(t) or "ERR_INTERNET_DISCONNECTED" in txt or "ERR_CONNECTION_RESET" in txt)):
                            wr["console_network_expected"].append({"text": txt[:200], "url": loc, "reason": "intentional network fault window or negative deep link"})
                        else:
                            wr["console_errors_unexpected"].append({"text": txt[:300], "url": loc})

                    page.on("console", on_console)
                    page.on("pageerror", lambda err: wr["page_errors"].append(str(err)))

                    aborted_log_urls = []
                    def on_req_failed(req):
                        u = req.url
                        if (u in aborted_log_urls or req.failure in ("net::ERR_ABORTED", "net::ERR_INTERNET_DISCONNECTED")
                                or (req.failure == "net::ERR_CONNECTION_RESET" and "/logs" in u and in_fault_window(time.monotonic() - 10))):
                            wr["request_failures_expected"].append({"url": u, "failure": req.failure, "reason": "explicit route abort / browser offline / AbortController navigation-unmount"})
                            return
                        wr["request_failures_unexpected"].append({"url": u, "failure": req.failure})
                    page.on("requestfailed", on_req_failed)

                    logs_posts_bodies = []
                    def on_request(req):
                        if req.method == "POST" and "/chats/" in req.url and req.url.endswith("/messages"):
                            try:
                                logs_posts_bodies.append(req.post_data or "")
                            except Exception:
                                pass
                    page.on("request", on_request)

                    def logs_route_handler(route):
                        if fault["abort_logs"]:
                            aborted_log_urls.append(route.request.url)
                            route.abort("connectionreset")
                        else:
                            route.continue_()
                    logs_pattern = re.compile(r"/api/v1/projects/[^/]+/runs/[^/]+/logs")
                    page.route(logs_pattern, logs_route_handler)

                    def tid_text(test_id):
                        return page.get_by_test_id(test_id).inner_text(timeout=5000).strip()

                    def wait_until(fn, timeout_s, desc, interval=0.1):
                        end = time.monotonic() + timeout_s
                        last_err = None
                        while time.monotonic() < end:
                            try:
                                val = fn()
                                if val:
                                    return val
                            except Exception as exc:
                                last_err = exc
                            page.wait_for_timeout(int(interval * 1000))
                        raise AssertionError(f"timeout ({timeout_s}s) waiting for {desc}; last_err={last_err}; body tail={page.locator('body').inner_text()[-1500:]}")

                    def log_cursor_after():
                        m_after = re.search(r"after=(\d+)", tid_text("dag-log-cursor"))
                        return int(m_after.group(1)) if m_after else -1

                    def log_entry_seqs():
                        return [int(x) for x in page.get_by_test_id("dag-log-entry").evaluate_all("els => els.map(e => Number(e.getAttribute('data-sequence')))")]

                    def check_mobile_layout(label):
                        page.keyboard.press("Escape")
                        page.evaluate("window.scrollTo(0,0)")
                        metrics = page.evaluate("""() => {
                          const root = document.querySelector('[data-testid="dag-06b-root"]');
                          const cards = root ? [...root.querySelectorAll('.ant-card')].map(c => {
                            const r = c.getBoundingClientRect();
                            return {title: (c.querySelector('.ant-card-head-title')?.textContent || '').slice(0, 40), left: r.left, right: r.right, width: r.width};
                          }) : [];
                          const wide = cards.filter(c => c.right > window.innerWidth + 1 || c.width > window.innerWidth + 1);
                          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth, wideCards: wide, cardCount: cards.length};
                        }""")
                        if metrics["scrollWidth"] > width:
                            metrics["offenders"] = page.evaluate("""() => [...document.querySelectorAll('body *')].filter(e => {
                              if (e.closest('.ant-table-content, .ant-table-body, .ant-select-dropdown')) return false;
                              const r = e.getBoundingClientRect();
                              return r.width > 0 && (r.right > 391 || r.width > 390);
                            }).map(e => ({tag: e.tagName, cls: String(e.className || '').slice(0,80), testid: e.getAttribute('data-testid'), text: (e.textContent || '').trim().slice(0,80), left: Math.round(e.getBoundingClientRect().left), right: Math.round(e.getBoundingClientRect().right), width: Math.round(e.getBoundingClientRect().width)})).slice(0, 25)""")
                            (out / f'{label}-offenders.json').write_text(__import__('json').dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
                            assert False, f'{label} document overflow: {metrics}'
                        assert metrics["scrollWidth"] <= width
                        assert not metrics["wideCards"], f"{label} cards exceed viewport: {metrics['wideCards']}"
                        check(wr, label, metrics)

                    try:
                        # 1. Fresh deep link to parked external run + task ext at exact viewport.
                        deep_hash = f"#/projects/{pid}/plans/{plan_ext_info['plan_id']}/runs/{ext_run_id}/tasks/ext"
                        deep_url = base_url + "/" + deep_hash
                        page.goto(deep_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "ext" and "WAITING_EXTERNAL" in tid_text("dag-task-status"), 30, "deep link task ext detail loaded")
                        assert page.url.endswith(deep_hash) or deep_hash in page.url, f"deep link hash changed unexpectedly: {page.url}"
                        assert f"run.state=WAITING_EXTERNAL" in tid_text("dag-run-state")
                        assert tid_text("dag-plan-digest") == f"plan_digest={plan_ext_info['plan_digest']}"
                        assert "b" in page.get_by_test_id("dag-task-upstream").inner_text()
                        assert "dag-task-downstream" in page.content()
                        check(wr, "deep-link-fresh-load-plan-run-task", {"url": page.url})

                        # Run list tie order: first 4 items equal tie_ids_desc and whole DOM order matches server order.
                        page_dom_ids = wait_until(
                            lambda: (lambda ids: ids if ids[:4] == tie_ids_desc and len(ids) >= 4 else None)(
                                page.get_by_test_id("dag-run-item").evaluate_all("els => els.map(e => e.getAttribute('data-run-id'))")),
                            20, "tie-created run list order created_at/ID DESC")
                        api_first = _http_json(base_url, f"/api/v1/projects/{pid}/plans/{plan_ext_info['plan_id']}/runs?limit=50")
                        api_ids = [x["run_id"] for x in api_first["items"]]
                        assert page_dom_ids == api_ids, f"DOM run order differs from server keyset order: {page_dom_ids} vs {api_ids}"
                        check(wr, "run-list-created-at-desc-and-tie-id-desc", {"first4": page_dom_ids[:4]})

                        # DAG (Element DAG shadow DOM), stages collapse preserving cross-group edges, list view.
                        dag_buttons = page.get_by_test_id("dag-element-dag").locator("button.task")
                        wait_until(lambda: dag_buttons.count() >= 4, 10, "ElementDag shadow nodes rendered")
                        # Click Element DAG node 'b' inside shadow DOM.
                        b_shadow = page.get_by_test_id("dag-element-dag").locator('button.task[title^="b ·"]')
                        b_shadow.first.click()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "b", 10, "ElementDag click selects task b")
                        wait_until(lambda: f"/runs/{ext_run_id}/tasks/b" in page.url, 10, "URL updated to task b")
                        check(wr, "element-dag-node-click-and-url-sync", page.url)

                        # Keyboard/button task switches then Back restores prior task.
                        page.get_by_test_id("dag-node-btn-a").click()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "a", 10, "select task a")
                        assert "/tasks/a" in page.url
                        page.go_back()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "b" and "/tasks/b" in page.url, 10, "browser Back restores task b from URL")
                        check(wr, "browser-back-restores-deep-link-task")

                        page.get_by_test_id("dag-view-stages").click()
                        page.get_by_test_id("dag-stages-view").wait_for(timeout=10000)
                        cross_cnt = page.get_by_test_id("dag-cross-edge").count()
                        assert cross_cnt >= 1, "cross-group edges must be listed in stages mode"
                        skip_edge_found = page.get_by_test_id("dag-cross-group-edges").inner_text()
                        assert "side" in skip_edge_found and "ext" in skip_edge_found
                        page.get_by_test_id("dag-view-list").click()
                        page.get_by_test_id("dag-task-table-wrap").locator("tbody tr.ant-table-row-level-0").first.wait_for(timeout=10000)
                        page.get_by_test_id("dag-view-graph").click()
                        check(wr, "stages-collapse-and-list-view-preserve-cross-edges", {"cross_edges": cross_cnt})

                        # Restore exact deep link task ext.
                        page.goto(deep_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "ext" and "WAITING_EXTERNAL" in tid_text("dag-task-status"), 20, "back on task ext deep link")

                        # Curves from real outputs (loss series SVG).
                        loss_svg = page.get_by_test_id("dag-curve-metric-0-svg")
                        loss_svg.wait_for(timeout=10000)
                        polylines = loss_svg.locator("polyline")
                        assert polylines.count() >= 1 and polylines.first.get_attribute("points")
                        check(wr, "curves-from-real-task-outputs-svg")

                        # Environment & checkpoints/handoff cursor visible.
                        assert "environment_probe=NOT_CALLED" in page.get_by_test_id("dag-environment-card").inner_text()
                        # The checkpoints section is filled by the run-level fetch, which can land after
                        # the task-level one (the gate chain read it once while `run` was still null):
                        # wait for both sealed cursors instead of reading the section once.
                        wait_until(lambda: ("run.cursor 已封存" in tid_text("dag-checkpoints")
                                            and "handoff.cursor 已封存" in tid_text("dag-checkpoints")),
                                   20, "sealed run.cursor and handoff.cursor rendered in checkpoints")
                        ck_text = page.get_by_test_id("dag-checkpoints").inner_text()
                        assert "handoff_id=" in ck_text
                        assert "dag-artifacts/" in ck_text, "committed task artifact receipt paths shown in checkpoints"
                        check(wr, "environment-and-checkpoints-and-handoff-cursor")

                        # Log redaction: secrets absent in DOM while non-secret text present.
                        body_txt = page.locator("body").inner_text()
                        assert "hunter2-secret" not in body_txt and "hunter2-inline" not in body_txt and "sk-abcdef1234567890" not in body_txt
                        assert "REDACTED" in page.get_by_test_id("dag-log-list").inner_text()
                        check(wr, "logs-double-redaction-in-dom")

                        # Attempts table on succeeded task a shows real attempt row(s).
                        page.get_by_test_id("dag-node-btn-a").click()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "a", 10, "select task a for attempts")
                        a_rows = wait_until(lambda: (lambda n: n if n >= 1 else None)(
                            page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").count()), 10, "attempt rows for task a")
                        check(wr, "attempts-table-real-rows", {"rows": a_rows})

                        wr["screenshots"]["main"] = str(out / f"06b-{width}-deep-task.png")
                        page.get_by_test_id("dag-task-detail").scroll_into_view_if_needed()
                        page.screenshot(path=str(out / f"06b-{width}-deep-task.png"), full_page=False)
                        page.screenshot(path=str(out / f"06b-{width}-full-page.png"), full_page=True)
                        if width == 390:
                            check_mobile_layout("mobile-390-initial-cards-fit")

                        # 2. Refresh preserves deep link selection.
                        page.get_by_test_id("dag-node-btn-a").click()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "a" and "/tasks/a" in page.url, 10, "task a selected before reload")
                        page.reload(wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "a" and "SUCCEEDED" in tid_text("dag-task-status"), 30, "reload restores deep link run+task")
                        assert f"/runs/{ext_run_id}/tasks/a" in page.url
                        check(wr, "refresh-reloads-and-preserves-deep-link")

                        # 3. Copy deep link -> clipboard content -> open in new real page.
                        page.get_by_test_id("dag-action-copy").click()
                        copy_val = wait_until(lambda: (lambda v: v if "deepLink" not in v and "#/projects/" in v else None)(
                            page.get_by_test_id("dag-copy-textarea").input_value()), 10, "copy textarea populated with deep link")
                        clip_val = page.evaluate("navigator.clipboard.readText()")
                        assert clip_val == copy_val, f"clipboard content mismatch: {clip_val} vs {copy_val}"
                        new_page = ctx.new_page()
                        new_page.goto(copy_val, wait_until="domcontentloaded")
                        wait_until_new = lambda: new_page.get_by_test_id("dag-selected-task-id").inner_text().strip() == "a"
                        end_t = time.monotonic() + 25
                        while time.monotonic() < end_t and not wait_until_new():
                            new_page.wait_for_timeout(100)
                        assert wait_until_new(), "copied deep link did not open same task in new tab"
                        new_page.close()
                        check(wr, "copy-deep-link-clipboard-and-new-tab-navigation", copy_val)

                        # 4. Diagnostic chat via real /chats, pre-network redaction and refresh persistence.
                        chat_box = page.get_by_test_id("dag-element-chat")
                        chat_box.locator("textarea[aria-label='消息']").wait_for(timeout=15000)
                        msg_text = "任务 ext 外部交接如何继续？请说明恢复游标。password=ui-chat-secret token=sk-uichat1234567890"
                        chat_box.locator("textarea[aria-label='消息']").fill(msg_text)
                        before_posts = len(logs_posts_bodies)
                        chat_box.get_by_role("button", name="发送", exact=True).click()
                        wait_until(lambda: len(logs_posts_bodies) > before_posts, 10, "diagnostic POST request sent")
                        sent_body = logs_posts_bodies[-1]
                        assert "ui-chat-secret" not in sent_body and "sk-uichat1234567890" not in sent_body, f"secret leaked in POST body: {sent_body}"
                        def bubbles():
                            return "\n".join(chat_box.locator("article p").all_inner_texts())
                        wait_until(lambda: "任务 ext 外部交接如何继续" in bubbles() and "手工草案已保存" in bubbles(), 20, "chat messages rendered")
                        assert "ui-chat-secret" not in bubbles() and "sk-uichat1234567890" not in bubbles()
                        assert "MANUAL" in page.get_by_test_id("dag-chat-draft").inner_text()
                        assert "execution_started=false" in page.get_by_test_id("dag-chat-card").inner_text()
                        page.reload(wait_until="domcontentloaded")
                        chat_box = page.get_by_test_id("dag-element-chat")
                        chat_box.locator("textarea[aria-label='消息']").wait_for(timeout=20000)
                        wait_until(lambda: "任务 ext 外部交接如何继续" in "\n".join(page.get_by_test_id("dag-element-chat").locator("article p").all_inner_texts()), 20, "chat messages restored after reload")
                        check(wr, "diagnostic-chat-real-persistence-and-pre-network-redaction")

                        # Return to clean task a deep link.
                        page.goto(deep_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "ext", 20, "back on task ext deep link")
                        wait_until(lambda: tid_text("dag-log-status") == "live", 15, "log follow live")

                        # 5. Log page-size limit=5 cursor drain -> catch up to server last_sequence.
                        page.locator('[aria-label="日志每页条数"]').first.click()
                        page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option').filter(has_text="limit=5").first.click()
                        last_seq_server = _http_json(base_url, f"/api/v1/projects/{pid}/runs/{ext_run_id}/logs?after=0&limit=1")["last_sequence"]
                        wait_until(lambda: (lambda c: c == last_seq_server and "has_more=false" in tid_text("dag-log-cursor"))(log_cursor_after()), 25, "limit=5 cursor drains all pages to server last_sequence")
                        seqs5 = log_entry_seqs()
                        assert len(seqs5) == len(set(seqs5)) and seqs5 == sorted(seqs5), f"limit=5 sequences duplicated/unsorted: {seqs5}"
                        page.locator('[aria-label="日志每页条数"]').first.click()
                        page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option').filter(has_text="limit=50").first.click()
                        check(wr, "log-cursor-limit5-pagination-no-duplicates", {"last_sequence": last_seq_server})
                        wait_until(lambda: tid_text("dag-log-status") == "live" and tid_text("dag-log-last-updated") != "—", 15, "limit=50 log stream live before disconnect test")

                        # 6. Route-level connection reset on /logs (断流) while real server ledger events are written.
                        cursor_before_cut = log_cursor_after()
                        ts_before_cut = tid_text("dag-log-last-updated")
                        assert ts_before_cut != "—"
                        note_fault_start("playwright route abort connectionreset on /logs")
                        fault["abort_logs"] = True
                        wait_until(lambda: tid_text("dag-log-status") == "offline" and page.get_by_test_id("dag-offline-banner").count() >= 1, 15, "log stream disconnect enters offline state")
                        # Inject 3 REAL server events while /logs is cut off.
                        for i in range(1, 4):
                            with svc.store._tx() as db:
                                svc.store._event(db, ext_run_id, "AUDIT_NOTE", {
                                    "task_id": "ext", "marker": f"browser-cutoff-{width}-{i}",
                                    "password": "hunter2-cut-secret", "note": f"cutoff line password=hunter2-cut token=sk-cut1234567890 {i}"})
                        page.get_by_test_id("dag-offline-banner").scroll_into_view_if_needed()
                        page.screenshot(path=str(out / f"06b-{width}-offline-disconnect.png"), full_page=False)
                        wr["screenshots"]["offline_disconnect"] = str(out / f"06b-{width}-offline-disconnect.png")
                        # Verify offline banner fields and cursor/frozen timestamp.
                        banner_txt = page.get_by_test_id("dag-offline-banner").inner_text()
                        assert "最后更新时间" in banner_txt and ts_before_cut in banner_txt, f"offline banner missing last update time: {banner_txt}"
                        assert tid_text("dag-log-last-updated") == ts_before_cut, "lastLogUpdatedAt changed while disconnected"
                        assert log_cursor_after() == cursor_before_cut, "log cursor changed while disconnected"
                        disc_items = page.get_by_test_id("dag-reconnect-history").locator('li[data-kind="disconnect"]')
                        assert disc_items.count() >= 1
                        check(wr, "log-disconnect-offline-shows-last-update-time-and-held-cursor", {"cursor": cursor_before_cut, "lastUpdatedAt": ts_before_cut})

                        fault["abort_logs"] = False
                        note_fault_end()
                        # Auto-reconnect without manual click: wait until live and cutoff markers recovered.
                        def reconnected_with_markers():
                            if tid_text("dag-log-status") != "live":
                                return False
                            txt = page.get_by_test_id("dag-log-list").inner_text()
                            return all(f"browser-cutoff-{width}-{i}" in txt for i in (1, 2, 3))
                        wait_until(reconnected_with_markers, 20, "automatic log reconnect recovers events from cursor")
                        server_last_after_cut = _http_json(base_url, f"/api/v1/projects/{pid}/runs/{ext_run_id}/logs?after=0&limit=1")["last_sequence"]
                        wait_until(lambda: log_cursor_after() == server_last_after_cut, 15, "reconnected cursor caught up to exact server last_sequence")
                        seqs_cut = log_entry_seqs()
                        assert seqs_cut == sorted(set(seqs_cut)), f"duplicate sequences after reconnect: {seqs_cut}"
                        rec_items = page.get_by_test_id("dag-reconnect-history").locator('li[data-kind="reconnect"]')
                        assert rec_items.count() >= 1
                        rec_cursors = [int(x) for x in rec_items.evaluate_all("els => els.map(e => Number(e.getAttribute('data-cursor')))")]
                        assert cursor_before_cut in rec_cursors, f"reconnect did not start from pre-disconnect cursor {cursor_before_cut}: {rec_cursors}"
                        dom_after_fault = page.locator("body").inner_text()
                        assert "hunter2-cut" not in dom_after_fault and "sk-cut1234567890" not in dom_after_fault and "hunter2-cut-secret" not in dom_after_fault
                        check(wr, "auto-reconnect-from-exact-cursor-no-dup-redacted", {
                            "cursorBefore": cursor_before_cut, "cursorAfter": server_last_after_cut})

                        # 7. Full browser offline (CDP network offline -> native offline/online events).
                        cursor_before_offline = log_cursor_after()
                        ts_before_offline = tid_text("dag-log-last-updated")
                        note_fault_start("context.set_offline(True)")
                        ctx.set_offline(True)
                        wait_until(lambda: page.get_by_test_id("dag-offline-banner").count() >= 1, 15, "browser offline event shows offline banner")
                        for i in (1, 2):
                            with svc.store._tx() as db:
                                svc.store._event(db, ext_run_id, "AUDIT_NOTE", {
                                    "task_id": "b", "marker": f"browser-offline-{width}-{i}"})
                        assert tid_text("dag-log-last-updated") == ts_before_offline
                        assert log_cursor_after() == cursor_before_offline
                        ctx.set_offline(False)
                        note_fault_end()

                        def offline_markers_recovered():
                            if tid_text("dag-log-status") != "live":
                                return False
                            txt = page.get_by_test_id("dag-log-list").inner_text()
                            return f"browser-offline-{width}-1" in txt and f"browser-offline-{width}-2" in txt
                        wait_until(offline_markers_recovered, 20, "browser online event auto reconnects and recovers offline events")
                        seqs_off = log_entry_seqs()
                        assert seqs_off == sorted(set(seqs_off)), f"duplicate sequences after full offline recovery: {seqs_off}"
                        check(wr, "full-browser-offline-and-online-recovery", {"cursorBefore": cursor_before_offline})

                        # 8. Log follow pause/resume holds cursor and resumes from it.
                        wait_until(lambda: log_cursor_after() > cursor_before_offline, 10, "cursor advanced past offline markers")
                        page.get_by_test_id("dag-log-pause").click()
                        wait_until(lambda: tid_text("dag-log-status") == "paused", 10, "log follow paused")
                        held_cursor = log_cursor_after()
                        with svc.store._tx() as db:
                            svc.store._event(db, ext_run_id, "AUDIT_NOTE", {"task_id": "ext", "marker": f"paused-hold-{width}"})
                        page.wait_for_timeout(2200)
                        assert log_cursor_after() == held_cursor, "log cursor advanced while follow paused"
                        assert f"paused-hold-{width}" not in page.get_by_test_id("dag-log-list").inner_text()
                        page.get_by_test_id("dag-log-resume").click()
                        wait_until(lambda: f"paused-hold-{width}" in page.get_by_test_id("dag-log-list").inner_text(), 15, "resume follow pulls held-cursor events")
                        check(wr, "log-follow-pause-holds-cursor-and-resume-continues")

                        # Reconnect evidence snapshot from real DOM.
                        wr["reconnect_records"] = page.get_by_test_id("dag-reconnect-item").evaluate_all(
                            "els => els.map(e => ({kind: e.getAttribute('data-kind'), cursor: Number(e.getAttribute('data-cursor')), afterCursor: e.getAttribute('data-after-cursor'), text: e.textContent}))")
                        (out / f"reconnect-records-{width}.json").write_text(json.dumps(wr["reconnect_records"], ensure_ascii=False, indent=2), encoding="utf-8")

                        # 9. Real running task pause -> sealed cursor -> resume -> new attempt -> attempt filter deep link.
                        pause_run_id = http_dispatch(plan_pause_info, f"rk-browser-pause-{width}-{int(time.time()*1000)}", True)
                        run_dir = Path(svc.root) / "runs" / pause_run_id
                        deadline = time.monotonic() + 30
                        while time.monotonic() < deadline and not list(run_dir.glob("dag-waiting-train-*.json")):
                            time.sleep(0.05)
                        assert list(run_dir.glob("dag-waiting-train-*.json")), "train task never entered real wait_marker running loop"
                        # In-app SPA hash deep link (no document reload) to new run & train task.
                        hash_js = f"#/projects/{pid}/plans/{plan_pause_info['plan_id']}/runs/{pause_run_id}/tasks/train"
                        page.evaluate("h => { window.location.hash = h; }", hash_js)
                        wait_until(lambda: tid_text("dag-selected-task-id") == "train" and tid_text("dag-run-state") in ("run.state=RUNNING", "run.state=QUEUED", "run.state=CLAIMED"), 25, "SPA hash deep link to running pause run")
                        wait_until(lambda: page.get_by_test_id("dag-action-pause").is_enabled(), 20, "pause button enabled on running run")
                        page.get_by_test_id("dag-action-pause").click()
                        wait_until(lambda: tid_text("dag-run-state") == "run.state=PAUSED", 25, "run reaches real PAUSED via UI button")
                        assert "run.cursor 已封存" in page.get_by_test_id("dag-checkpoints").inner_text(), f"run cursor not sealed in UI: {page.get_by_test_id('dag-checkpoints').inner_text()[:600]}"
                        assert svc.store.run(pause_run_id)["state"] == "PAUSED"
                        assert svc.store.dag_run(pause_run_id)["cursor"] is not None, "server sealed cursor missing"
                        assert page.get_by_test_id("dag-action-pause").is_disabled()
                        check(wr, "ui-pause-real-running-task-seals-cursor-in-server-and-ui")

                        # Release marker on server filesystem then resume via UI.
                        (run_dir / "go-train.txt").write_bytes(b"resume-marker")
                        wait_until(lambda: page.get_by_test_id("dag-action-resume").is_enabled(), 15, "resume enabled after pause")
                        page.get_by_test_id("dag-action-resume").click()
                        wait_until(lambda: tid_text("dag-run-state") == "run.state=WAITING_EXTERNAL", 40, "run resumes, train attempt 2 succeeds, external join parks in WAITING_EXTERNAL")
                        assert svc.store.run(pause_run_id)["state"] == "WAITING_EXTERNAL"
                        # Select train via quick button and verify >=2 attempts retained (history not overwritten).
                        page.get_by_test_id("dag-node-btn-train").click()
                        wait_until(lambda: tid_text("dag-selected-task-id") == "train", 10, "select train after resume")
                        attempt_rows = wait_until(lambda: (lambda n: n if n >= 2 else None)(
                            page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").count()), 15, "train has >=2 attempts after pause+resume")
                        st_obj = svc.store.dag_attempts(pause_run_id, task_id="train")
                        assert len(st_obj) >= 2 and st_obj[-1]["status"] == "SUCCEEDED"
                        check(wr, "ui-resume-creates-new-attempt-and-preserves-attempt-history", {"attempts": [a["status"] for a in st_obj], "rows": attempt_rows})

                        # Attempt filter deep link (attempt=1) -> URL -> reload persists filter.
                        page.locator('[aria-label="筛选任务尝试 attempt"]').first.click()
                        page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option').filter(has_text="attempt 1 ·").first.click()
                        wait_until(lambda: "/attempt/1" in page.url and "1（筛选）" in page.get_by_test_id("dag-attempts-table").inner_text(), 15, "attempt filter updates URL to /attempt/1")
                        page.reload(wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "train" and "/attempt/1" in page.url and "1（筛选）" in page.get_by_test_id("dag-attempts-table").inner_text(), 30, "reload preserves attempt=1 deep link filter")
                        check(wr, "attempt-filter-deep-link-and-refresh-persistence")

                        # 10. Real cancel button on fresh run -> CANCELLED in server and UI.
                        cancel_run_id = http_dispatch(plan_ext_info, f"rk-browser-cancel-{width}-{int(time.time()*1000)}", True)
                        cancel_hash = f"#/projects/{pid}/plans/{plan_ext_info['plan_id']}/runs/{cancel_run_id}/tasks/ext"
                        page.evaluate("h => { window.location.hash = h; }", cancel_hash)
                        wait_until(lambda: "/runs/" + cancel_run_id in page.url and page.get_by_test_id("dag-action-cancel").is_enabled(), 25, "fresh run loaded and cancel enabled")
                        page.get_by_test_id("dag-action-cancel").click()
                        wait_until(lambda: svc.store.run(cancel_run_id)["state"] == "CANCELLED" and tid_text("dag-run-state") == "run.state=CANCELLED", 30, "run cancelled via UI button and reflected in UI + SQLite")
                        check(wr, "ui-cancel-real-run-reaches-CANCELLED")

                        # 11. Query-only deep link and legacy deep link.
                        query_url = base_url + f"/?page=plans&project={pid}&planId={plan_ext_info['plan_id']}&runId={ext_run_id}&taskId=b"
                        page.goto(query_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "b" and "SUCCEEDED" in tid_text("dag-task-status"), 30, "query-only deep link (?page=plans&project&planId&runId&taskId)")
                        check(wr, "query-only-deep-link-modern-plans")

                        legacy_url = base_url + f"/?planId={plan_ext_info['plan_id']}&runId={ext_run_id}&taskId=a#/legacy/runs/{pid}"
                        page.goto(legacy_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "a", 30, "legacy #/legacy/runs deep link selects task")
                        check(wr, "legacy-runs-deep-link-compatible")

                        # 12. Negative task deep link: real 404 -> explicit error, no other task's detail shown, panel stays alive.
                        note_fault_start("expected 404 on nonexistent task deep link")
                        bad_task = f"no-such-task-{width}"
                        bad_url = base_url + f"/#/projects/{pid}/plans/{plan_ext_info['plan_id']}/runs/{ext_run_id}/tasks/{bad_task}"
                        page.goto(bad_url, wait_until="domcontentloaded")
                        wait_until(lambda: page.get_by_test_id("dag-task-error").count() >= 1 and page.get_by_test_id("dag-task-unavailable").count() >= 1, 25, "nonexistent task deep link shows explicit task error")
                        assert tid_text("dag-selected-task-id") == bad_task
                        assert bad_task in page.get_by_test_id("dag-task-error").inner_text()
                        note_fault_end()
                        check(wr, "invalid-task-deep-link-fails-honestly-without-substitution")

                        # Final clean deep link screenshot + mobile width checks at multiple positions.
                        page.goto(deep_url, wait_until="domcontentloaded")
                        wait_until(lambda: tid_text("dag-selected-task-id") == "ext" and tid_text("dag-log-status") == "live", 25, "final clean deep link live")
                        if width == 390:
                            check_mobile_layout("mobile-390-final-cards-fit")
                            # Scroll through page checking cards never escape 390px horizontally while scrolled.
                            for sel in ("dag-graph-card", "dag-actions-card", "dag-task-detail", "dag-curves-card", "dag-logs-card", "dag-environment-card", "dag-chat-card"):
                                page.get_by_test_id(sel).scroll_into_view_if_needed()
                                page.wait_for_timeout(100)
                                r = page.get_by_test_id(sel).bounding_box()
                                assert r is not None and r["x"] >= -1 and r["x"] + r["width"] <= 391, f"{sel} overflows 390: {r}"
                            check(wr, "mobile-390-all-sections-scroll-within-width")
                        page.evaluate("window.scrollTo(0,0)")
                        wr["screenshots"]["final"] = str(out / f"06b-{width}-final.png")
                        page.screenshot(path=str(out / f"06b-{width}-final.png"), full_page=True)

                        # Strict error accounting: zero page errors, zero unexpected console errors or unexpected failed requests.
                        wr["network_fault_windows"] = fault["windows"]
                        assert wr["page_errors"] == [], f"page errors at {width}: {wr['page_errors']}"
                        assert wr["console_errors_unexpected"] == [], f"unexpected console errors at {width}: {wr['console_errors_unexpected']}"
                        assert wr["request_failures_unexpected"] == [], f"unexpected request failures at {width}: {wr['request_failures_unexpected']}"
                        check(wr, "no-page-errors-no-unexpected-console-or-request-failures", {
                            "expected_network_events_recorded": len(wr["console_network_expected"])})
                        wr["state"] = "PASS"
                    except Exception as exc:
                        wr["state"] = "FAIL"
                        wr["error"] = str(exc)
                        try:
                            page.screenshot(path=str(out / f"06b-{width}-FAILURE.png"), full_page=False)
                            (out / f"06b-{width}-failure-body.txt").write_text(page.locator("body").inner_text(), encoding="utf-8")
                        except Exception:
                            pass
                        raise
                    finally:
                        try:
                            ctx.close()
                        except Exception:
                            pass
            finally:
                browser.close()
        report["state"] = "PASS"
    except Exception as exc:
        report["state"] = "FAIL"
        report["fatal_error"] = str(exc)
        raise
    finally:
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            loop.call_soon_threadsafe(setattr, server, "should_exit", True)
        except Exception:
            pass
        th.join(timeout=20)
        try:
            svc.stop_run_supervisor(timeout=20.0)
        except Exception:
            pass
        try:
            svc.close()
        except Exception:
            pass
        shutil.rmtree(state_root, ignore_errors=True)

    print(json.dumps({"state": report["state"], "widths": {k: {"state": v.get("state"), "checks": len(v["checks"])} for k, v in report["widths"].items()}, "evidence": str(out)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
