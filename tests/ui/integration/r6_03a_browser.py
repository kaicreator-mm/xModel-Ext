"""R6 03A dataset import / inspection / file page — real Chromium 1280/390 journeys.

What is real here (zero Playwright route mocks, zero response mocks):
- Official Vite production build of `apps/web/index.html` -> `main.tsx` -> `App.tsx`
  (build output goes ONLY into `--work/dist` under `D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3\\03a-*`;
  `apps/web/dist` is never read or overwritten).
- Real `ApplicationService` + SQLite + production `create_app(svc)` served over loopback
  TCP via uvicorn with SPA fallback.
- Real imports over HTTP from the browser: preview of a JSONL with one broken line
  (BLOCKED), explicit acknowledgement, commit -> exact `revision=1&file=` deep link,
  paginated file preview by ID, reload, repaired file -> revision 2, version switch back
  to the pinned r1, list filter, cross-project and missing-revision deep links.
- Synthetic data only (approved temp root). No training, no admission, no download:
  every response carries `training_authorized=false` / `download_authorized=false`.

Usage (repo root, .venv python):
  .venv/Scripts/python.exe tests/ui/integration/r6_03a_browser.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/03a-browser-r1 \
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
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3") if os.name == "nt" else Path(tempfile.gettempdir())

SOURCE_FILES_FOR_HASH = [
    "apps/web/src/App.tsx",
    "apps/web/src/route.ts",
    "apps/web/src/style.css",
    "apps/web/src/datasets/types.ts",
    "apps/web/src/datasets/model.ts",
    "apps/web/src/datasets/route.ts",
    "apps/web/src/datasets/client.ts",
    "apps/web/src/datasets/DatasetsPage.tsx",
    "apps/web/src/datasets/index.ts",
    "tests/ui/integration/r6_03a_browser.py",
]

REPORT_SCHEMA = "xmodel.r6.03a-dataset-page-browser.v1"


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
    log_path = out_dir.parent / "03a-vite-build.log"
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


def _rows(n: int):
    return [{"source": f"症状{i}", "target": f"ရောဂါလက္ခဏာ{i}", "direction": "zh-my", "role": "FIT"} for i in range(1, n + 1)]


def _jsonl(rows) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"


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
        if not work.name.startswith("03a-"):
            raise SystemExit(f"--work directory name must start with '03a-' (got {work.name})")
    else:
        work = Path(tempfile.mkdtemp(prefix="03a-browser-", dir=str(TMP_PARENT))).resolve()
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

    # Synthetic sources: one broken line at the end of the first file, repaired in the second.
    bad_path = approved_root / "clinic-bad.jsonl"
    bad_path.write_text(_jsonl(_rows(55)) + "not-json\n", encoding="utf-8")
    fixed_path = approved_root / "clinic-fixed.jsonl"
    fixed_path.write_text(_jsonl(_rows(56)), encoding="utf-8")
    notes_path = approved_root / "notes.csv"
    notes_path.write_text("source,target\nA,B\nC,D\nE,F\n", encoding="utf-8")

    svc = ApplicationService(str(state_root), approved_roots=[str(approved_root)])
    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-03a-assets")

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
        "schema": REPORT_SCHEMA,
        "state": "FAIL",
        "base_url_host": "127.0.0.1",
        "work_dir": str(work),
        "build": build_info,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in SOURCE_FILES_FOR_HASH},
        "widths": {},
        "seed": {},
        "boundaries_not_proven": [
            "合成小样本（56 行 JSONL + 3 行 CSV，服务端授权临时目录）；未使用真实大规模数据集或真实远端 HF/GitHub 来源。",
            "不训练、不准入、不下载：所有响应 training_authorized=false / download_authorized=false；本旅程只证明导入、检查、分页、深链与禁训展示。",
            "Parquet / TXT / 多分片来源与 03C 服务端凭据准入不在本旅程内（由后端测试覆盖）。",
        ],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    try:
        report["seed"] = {"bad_source": str(bad_path), "fixed_source": str(fixed_path), "projects": {}}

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
                        "measured_scroll_widths": [], "dataset_api_calls": [],
                    }
                    checks = wreport["checks"]
                    # Fresh projects per width so every run starts from an honest empty list.
                    _, proj_a = _http_json(base_url, "/api/v1/projects", {"name": f"03A 项目A{width}（数据集旅程）", "domain": "translation"}, expect_status=201)
                    _, proj_b = _http_json(base_url, "/api/v1/projects", {"name": f"03A 项目B{width}（跨项目）", "domain": "translation"}, expect_status=201)
                    pid_a, pid_b = proj_a["id"], proj_b["id"]
                    name_a, name_b = proj_a["name"], proj_b["name"]
                    report["seed"]["projects"][str(width)] = {"a": pid_a, "b": pid_b}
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
                        if "/api/v1/projects/" in u and "/datasets" in u or "/imports/" in u:
                            wreport["dataset_api_calls"].append({"method": resp.request.method, "url": u.split("/api/v1/", 1)[1], "status": resp.status})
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

                    def shot(name, locator=None, full=False):
                        rel = f"03A-{name}-{width}.png"
                        if locator is not None:
                            locator.screenshot(path=str(ev / "screenshots" / rel))
                        else:
                            page.screenshot(path=str(ev / "screenshots" / rel), full_page=full)
                        wreport["screenshots"].append(rel)

                    def tid(name):
                        return page.get_by_test_id(name)

                    def select_project(label):
                        page.get_by_label("当前项目").first.click()
                        page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=label).first.click()

                    try:
                        # ================ PART 1: empty list, disabled commit, preserved legacy sections ================
                        page.goto(f"{base_url}/#/projects/{pid_a}/datasets", wait_until="domcontentloaded", timeout=60000)
                        tid("datasets-page").wait_for(state="visible", timeout=30000)
                        tid("datasets-list-empty").wait_for(state="visible", timeout=30000)
                        check("formal-page-mounted-with-honest-empty-list", tid("datasets-list-empty").inner_text().find("尚无数据集版本") >= 0)
                        check("commit-disabled-without-preview", tid("datasets-import-commit").is_disabled())
                        check("preview-disabled-without-path", tid("datasets-import-preview").is_disabled())
                        legacy = page.get_by_text("数据资产与版本管理", exact=True)
                        check("legacy-dataset-tools-preserved-below-formal-page", legacy.count() >= 1 and legacy.first.is_visible())
                        check("exchange-panel-preserved", page.get_by_text("为手机中缅离线翻译生成候选数据").count() >= 1)
                        overflow_check("datasets-list-empty")
                        shot("datasets-list")

                        # ================ PART 2: preview failure surfaced (real 400) ================
                        allowed_neg.add(("POST", f"/api/v1/projects/{pid_a}/imports/preview", 400))
                        fault_window["open"] = True
                        tid("datasets-import-path").fill(str(approved_root / "missing.jsonl"))
                        tid("datasets-import-preview").click()
                        expect(tid("datasets-action-error")).to_contain_text("导入预览失败", timeout=20000)
                        fault_window["open"] = False
                        check("preview-missing-path-error-shown-verbatim", "not found" in tid("datasets-action-error").inner_text())
                        check("commit-still-disabled-after-failed-preview", tid("datasets-import-commit").is_disabled())

                        # ================ PART 3: blocked preview, acknowledgement, commit -> exact deep link ================
                        tid("datasets-import-path").fill(str(bad_path))
                        tid("datasets-import-name").fill("clinic-zh-my")
                        tid("datasets-import-license").fill("CC-BY-4.0")
                        tid("datasets-import-description").fill("门诊问答（含 1 条坏行）")
                        tid("datasets-import-preview").click()
                        tid("datasets-preview-card").wait_for(state="visible", timeout=30000)
                        preview_text = tid("datasets-preview-card").inner_text()
                        check("preview-shows-blocked-state", "禁训 · BLOCKED" in preview_text and "trainable=false" in preview_text)
                        check("preview-keeps-original-bad-line-number", "clinic-bad.jsonl 第 56 行" in preview_text)
                        check("preview-never-claims-admission", "已准入" not in preview_text and "training_authorized=true" not in preview_text)
                        check("blocked-commit-disabled-until-acknowledged", tid("datasets-import-commit").is_disabled())
                        check("blocked-reason-explained", "勾选确认" in tid("datasets-commit-blocked-reason").inner_text())
                        shot("preview-blocked", tid("datasets-preview-card"))
                        tid("datasets-ack-blocked").click()
                        check("blocked-commit-enabled-after-acknowledged", not tid("datasets-import-commit").is_disabled())
                        with page.expect_response(lambda r: r.url.endswith("/imports/commit") and r.request.method == "POST", timeout=30000) as commit_info:
                            tid("datasets-import-commit").click()
                        check("commit-http-200", commit_info.value.status == 200, commit_info.value.status)
                        tid("datasets-detail").wait_for(state="visible", timeout=30000)
                        _, r1 = _http_json(base_url, f"/api/v1/projects/{pid_a}/datasets?studio=true", expect_status=200)
                        clinic = [i for i in r1["items"] if i["name"] == "clinic-zh-my"][0]
                        ds_id, fid_r1 = clinic["id"], clinic["files"][0]["file_id"]
                        expect(page).to_have_url(re.compile(re.escape(f"/datasets/{ds_id}?revision=1&file={fid_r1}")), timeout=15000)
                        check("commit-navigates-to-exact-revision-and-file-deeplink", True)
                        detail_text = tid("datasets-detail").inner_text()
                        check("detail-r1-identity", "· r1" in detail_text and f"r1 / 当前 r1" in detail_text and ds_id in detail_text)
                        check("detail-r1-blocked-banner", "数据准入：禁训 · BLOCKED" in tid("datasets-admission-banner").inner_text())
                        check("detail-r1-no-usage-yet", "尚无训练使用记录" in tid("datasets-usage-summary").inner_text())
                        check("detail-r1-quality-state-verbatim", tid("datasets-quality-state").inner_text() == "QUARANTINED")

                        # ================ PART 4: paginated file preview by ID (56 rows -> 2 pages) ================
                        expect(tid("datasets-file-range")).to_have_text("第 1–50 行，共 56 行", timeout=20000)
                        check("file-page-1-range", True)
                        check("file-page-1-pager-state", tid("datasets-pager-prev").is_disabled() and not tid("datasets-pager-next").is_disabled())
                        check("file-page-1-has-no-bad-row", tid("datasets-bad-row-tag").count() == 0)
                        file_calls = [c["url"] for c in wreport["dataset_api_calls"] if "/files/" in c["url"]]
                        check("file-preview-requests-by-id-with-revision",
                              bool(file_calls) and all("path=" not in u and ".jsonl" not in u and "revision=1" in u for u in file_calls), file_calls)
                        overflow_check("detail-r1-page-1")
                        with page.expect_response(lambda r: "/files/" in r.url and "offset=50" in r.url, timeout=30000):
                            tid("datasets-pager-next").click()
                        expect(tid("datasets-file-range")).to_have_text("第 51–56 行，共 56 行", timeout=20000)
                        check("file-page-2-range", True)
                        check("file-page-2-keeps-bad-row-56-with-error-and-raw",
                              tid("datasets-bad-row-tag").count() == 1 and tid("datasets-row-error-56").count() == 1
                              and "not-json" in tid("datasets-row-error-56").inner_text())
                        check("file-page-2-pager-state", not tid("datasets-pager-prev").is_disabled() and tid("datasets-pager-next").is_disabled())
                        overflow_check("detail-r1-page-2")
                        shot("detail-r1-bad-row", tid("datasets-file-preview"))
                        tid("datasets-pager-prev").click()
                        expect(tid("datasets-file-range")).to_have_text("第 1–50 行，共 56 行", timeout=20000)
                        check("file-pager-prev-returns-first-page", True)

                        # ================ PART 5: reload keeps the exact revision + file ================
                        page.reload(wait_until="domcontentloaded", timeout=60000)
                        tid("datasets-detail").wait_for(state="visible", timeout=30000)
                        expect(tid("datasets-file-range")).to_have_text("第 1–50 行，共 56 行", timeout=20000)
                        check("reload-keeps-exact-revision-and-file",
                              f"revision=1&file={fid_r1}" in page.url and "禁训 · BLOCKED" in tid("datasets-admission-banner").inner_text())

                        # Real history rows for r1 (recorded server-side, as a training run would).
                        svc._dataset_registry(pid_a).record_dataset_usage(
                            pid_a, ds_id, kind="ENGINEERING_RUN", revision=1, run_id="run-03a-1", plan_id="plan-03a-1", note="CPU engineering journey")
                        svc._dataset_registry(pid_a).record_dataset_repair(
                            pid_a, ds_id, revision=1, note="修复第 56 行坏数据后重新登记为 r2", mapping={"line": "56"})

                        # ================ PART 6: repaired file -> revision 2 (no acknowledgement needed) ================
                        # Seed a second dataset (clean CSV) over real HTTP so the list filter has two rows.
                        _, notes_prev = _http_json(base_url, f"/api/v1/projects/{pid_a}/imports/preview",
                                                   {"kind": "dataset", "source": str(notes_path), "role": "FIT", "name": "notes-csv"}, expect_status=200)
                        _, notes_rev = _http_json(base_url, f"/api/v1/projects/{pid_a}/imports/commit",
                                                  {"kind": "dataset", "preview_digest": notes_prev["preview_digest"], "request_key": f"03a-notes-{width}"}, expect_status=200)
                        tid("datasets-back").click()
                        tid("datasets-list-table").wait_for(state="visible", timeout=30000)
                        list_text = tid("datasets-list-table").inner_text()
                        check("list-shows-both-datasets-with-honest-admission", "clinic-zh-my" in list_text and "notes-csv" in list_text and "禁训" in list_text and "候选 · 未准入" in list_text)
                        check("import-form-reset-after-navigation", tid("datasets-import-path").input_value() == "" and tid("datasets-import-commit").is_disabled())
                        tid("datasets-filter").fill("notes")
                        expect(tid("datasets-list-table")).to_contain_text("notes-csv", timeout=15000)
                        check("list-filter-narrows-rows", "clinic-zh-my" not in tid("datasets-list-table").inner_text())
                        tid("datasets-filter").fill("")
                        expect(tid("datasets-list-table")).to_contain_text("clinic-zh-my", timeout=15000)
                        overflow_check("datasets-list-two-rows")
                        tid("datasets-import-path").fill(str(fixed_path))
                        # Re-import into the existing dataset so the commit becomes revision 2.
                        tid("datasets-import-target").click()
                        page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=ds_id).first.click()
                        check("target-dataset-selected-for-new-revision", tid("datasets-import-name").input_value() == "clinic-zh-my")
                        tid("datasets-import-preview").click()
                        tid("datasets-preview-card").wait_for(state="visible", timeout=30000)
                        clean_text = tid("datasets-preview-card").inner_text()
                        check("clean-preview-is-candidate-not-admitted", "候选 · 未准入" in clean_text and "trainable=true" in clean_text and "禁训" not in clean_text)
                        check("clean-preview-needs-no-blocked-acknowledgement", tid("datasets-ack-blocked").count() == 0 and not tid("datasets-import-commit").is_disabled())
                        check("clean-preview-bound-to-target-dataset", ds_id in clean_text)
                        tid("datasets-import-commit").click()
                        tid("datasets-detail").wait_for(state="visible", timeout=30000)
                        expect(page).to_have_url(re.compile(re.escape(f"/datasets/{ds_id}?revision=2&file=")), timeout=15000)
                        check("commit-r2-navigates-to-revision-2", True)
                        check("detail-r2-candidate-banner", "候选 · 未准入" in tid("datasets-admission-banner").inner_text())
                        check("detail-r2-quality-state-verbatim", tid("datasets-quality-state").inner_text() == "CLEAN_CANDIDATE")
                        versions_html = tid("datasets-versions").inner_text()
                        check("versions-mark-current-and-viewing", "版本历史（2）" in versions_html and "r2" in versions_html and "r1" in versions_html)
                        check("generation-models-undeclared-shown-unknown", "未声明（UNKNOWN）" in tid("datasets-generation-models").inner_text())
                        overflow_check("detail-r2")
                        shot("detail-r2-versions", tid("datasets-versions"))

                        # ================ PART 7: switch back to the pinned r1 from the version table ================
                        tid("datasets-open-version-1").click()
                        expect(page).to_have_url(re.compile(re.escape(f"/datasets/{ds_id}?revision=1")), timeout=15000)
                        tid("datasets-admission-banner").wait_for(state="visible", timeout=30000)
                        expect(tid("datasets-admission-banner")).to_contain_text("禁训", timeout=20000)
                        check("open-r1-from-versions-shows-pinned-blocked-revision", True)
                        check("version-switch-drops-other-revision-file-id", "file=" not in page.url and tid("datasets-file-preview").count() == 0)
                        history_text = tid("datasets-history").inner_text()
                        check("r1-usage-and-repair-history-shown", "1 条使用记录" in history_text and "ENGINEERING_RUN" in history_text and "1 条修复记录" in history_text)

                        # ================ PART 8: another project's view of this id, and a missing revision ================
                        # The hash names project B, so this is project B's page asking for an id that only exists
                        # in A: the server enforces isolation (404) and nothing from A is rendered.
                        allowed_neg.add(("GET", f"/api/v1/projects/{pid_b}/datasets/{ds_id}", 404))
                        fault_window["open"] = True
                        page.goto(f"{base_url}/#/projects/{pid_b}/datasets/{ds_id}?revision=1", wait_until="domcontentloaded", timeout=60000)
                        tid("datasets-detail-error").wait_for(state="visible", timeout=30000)
                        fault_window["open"] = False
                        other_text = tid("datasets-detail-error").inner_text()
                        check("other-project-cannot-open-this-dataset", "数据集版本不存在" in other_text and "record not found" in other_text)
                        check("other-project-no-data-leaked", tid("datasets-detail").count() == 0
                              and "第 1–50 行" not in page.content() and "not-json" not in page.content())
                        allowed_neg.add(("GET", f"/api/v1/projects/{pid_a}/datasets/{ds_id}", 404))
                        fault_window["open"] = True
                        page.goto(f"{base_url}/#/projects/{pid_a}/datasets/{ds_id}?revision=9", wait_until="domcontentloaded", timeout=60000)
                        tid("datasets-detail-error").wait_for(state="visible", timeout=30000)
                        fault_window["open"] = False
                        err_text = tid("datasets-detail-error").inner_text()
                        check("missing-revision-deeplink-explicit-404", "数据集版本不存在" in err_text and "record not found" in err_text)
                        check("missing-revision-not-replaced-by-latest", tid("datasets-detail").count() == 0)
                        check("missing-revision-url-kept", "revision=9" in page.url)

                        # ================ PART 9: project switch resets state, never leaks another project's data ================
                        page.goto(f"{base_url}/#/projects/{pid_a}/datasets", wait_until="domcontentloaded", timeout=60000)
                        tid("datasets-list-table").wait_for(state="visible", timeout=30000)
                        select_project(name_b)
                        tid("datasets-list-empty").wait_for(state="visible", timeout=30000)
                        check("project-switch-shows-target-project-list", pid_b in page.url and tid("datasets-list-table").count() == 0)
                        check("project-switch-resets-import-form", tid("datasets-import-path").input_value() == "" and tid("datasets-preview-card").count() == 0)
                        overflow_check("project-b-datasets")

                        shot("final", full=True)
                        check("zero-page-errors", len(wreport["page_errors"]) == 0, wreport["page_errors"][:3])
                        check("zero-unexpected-http-4xx-5xx", len(wreport["http_errors_unexpected"]) == 0, wreport["http_errors_unexpected"][:5])
                        check("zero-unexpected-console-errors", len(wreport["console_errors_unexpected"]) == 0, wreport["console_errors_unexpected"][:5])
                        check("zero-unexpected-request-failures", len(wreport["request_failures_unexpected"]) == 0, wreport["request_failures_unexpected"][:5])
                        check("no-training-or-download-endpoint-called", all(
                            "/training" not in c["url"] and "/download" not in c["url"] and "/admission" not in c["url"] for c in wreport["dataset_api_calls"]))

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
                            wreport["failure_url"] = page.url
                            wreport["failure_dom"] = page.evaluate(
                                "() => { const el = document.querySelector('[data-testid=datasets-page], [data-testid=datasets-detail], [data-testid=datasets-detail-error], [data-testid=datasets-route-error]'); return el ? el.innerText.slice(0, 1500) : document.body.innerText.slice(0, 1500); }")
                        except Exception:
                            pass
                        try:
                            page.screenshot(path=str(ev / "screenshots" / f"03A-FAILURE-{width}.png"), full_page=True)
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
        report_path = ev / "03A-browser-report.json"
        with open(report_path, "w", encoding="utf-8", newline="\n") as rf:
            rf.write(json.dumps(report, ensure_ascii=False, indent=2))
        if args.archive_evidence is not None and report["state"] == "PASS":
            arch = args.archive_evidence.resolve()
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, arch / "03A-browser-report.json")
            for rel in ("03A-datasets-list", "03A-preview-blocked", "03A-detail-r1-bad-row", "03A-detail-r2-versions"):
                for w in report["widths"]:
                    src_png = ev / "screenshots" / f"{rel}-{w}.png"
                    if src_png.is_file():
                        shutil.copy2(src_png, arch / src_png.name)
        try:
            svc.close()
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
