"""R6 10D pioneering CPU full-journey browser evidence script (Chromium 1280/390).

Real stack, zero response mocks:
- Fresh SQLite state root (`engineering_fixture` CPU runs only) + `ApplicationService`.
- Real FastAPI `create_app(svc)` served by uvicorn on 127.0.0.1 TCP, mounting the official
  Vite production build (`apps/web/src` built with existing node_modules into an isolated
  output dir) via StaticFiles + SPA fallback on the same origin.
- Real 05C preflight -> pin -> confirm -> 202 HOLD intent -> explicit 06A dispatch ->
  RunSupervisor subprocess workers with 07B CPU leases -> real /runs, /tasks, /logs and
  /actions endpoints used by the 06B execution workbench UI.
- Real Playwright Chromium at 1280x900 and 390x844 with video recording of recovery
  journeys, full console/network/pageerror capture, screenshots, DOM snapshots, and
  post-journey 09A SQLite experience-ledger cross-checks (facts, terminal experiences,
  policy skips, cross-project isolation, restart compensation idempotency).

Never calls GPU environment probes, never initializes torch/CUDA in server, never calls
paid APIs or downloads models. All runs are `engineering.*` CPU engineering fixtures in
namespace `engineering_fixture` (training_authorized=False, native_training=False) and
explicitly DO NOT count as model training. R41 conditional drill uses R41's exact 12-node
topology (conditions/joins/conditional edges/join barriers preserved verbatim) bound to
allowlisted CPU handlers because 05C FIT credential forwarding is not yet wired in
production (see 10D evidence doc for the real-registry minimal reproduction).

Usage:
  .venv/Scripts/python.exe tests/ui/integration/r6_10d_browser.py \
      --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10d-browser-evidence
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import sync_playwright

from xmodel_ext.api import create_app
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.workflow.service import ApplicationService

WIN_TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
TMP_BASE = WIN_TMP_PARENT if (os.name == "nt" and WIN_TMP_PARENT.parent.exists()) else Path(tempfile.gettempdir())


def _load_api_helpers():
    path = REPO_ROOT / "tests" / "api" / "test_r6_10d_cpu_journey_api.py"
    spec = importlib.util.spec_from_file_location("_r6_10d_api_helpers", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load_api_helpers()


def _ensure_pw_browsers_env():
    """Enable Playwright VP9 video recording using already-installed local binaries only.

    Never downloads anything. Playwright 1.66.x encodes screencasts with `libvpx-vp9`
    into WebM; an older cached minimal `ffmpeg-1011` only has VP8 and cannot encode it.
    If the official expected `ffmpeg-<rev>` folder is absent, we create an isolated
    bridge directory under TMP_BASE (`10d-pw-browsers`) containing:
      - junctions to existing local `chromium-*` / `winldd-*` folders, and
      - `ffmpeg-<rev>/ffmpeg-win64.exe` as a hardlink (fallback copy) to a local static
        ffmpeg that verifiably supports `libvpx-vp9` (e.g. system ffmpeg on PATH).
    Returns bridge metadata or None when default cache already has official ffmpeg.
    """
    pkg_dir = Path(sys.modules["playwright"].__file__).resolve().parent / "driver" / "package"
    browsers_json = json.loads((pkg_dir / "browsers.json").read_text(encoding="utf-8"))
    expected_ffmpeg = next((b["revision"] for b in browsers_json["browsers"] if b["name"] == "ffmpeg"), None)
    default_cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / "AppData" / "Local" / "ms-playwright"))
    ffmpeg_folder_name = f"ffmpeg-{expected_ffmpeg}" if expected_ffmpeg else None
    if not ffmpeg_folder_name or (default_cache / ffmpeg_folder_name / "ffmpeg-win64.exe").is_file() and "10d-pw-browsers" not in str(default_cache):
        return None

    def supports_vp9(exe_path):
        try:
            r = subprocess.run([str(exe_path), "-hide_banner", "-encoders"],
                               capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and "libvpx-vp9" in (r.stdout + r.stderr)
        except Exception:
            return False

    # Find a local ffmpeg with libvpx-vp9 (PATH first, then local ffmpeg-* caches with VP9).
    candidates = []
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    for d in sorted(default_cache.glob("ffmpeg-*")):
        candidates.append(d / "ffmpeg-win64.exe")
    vp9_ffmpeg = next((c for c in candidates if c.is_file() and supports_vp9(c)), None)
    if vp9_ffmpeg is None:
        raise RuntimeError("No local ffmpeg with libvpx-vp9 found; refusing to download ffmpeg for video")

    TMP_BASE.mkdir(parents=True, exist_ok=True)
    bridge = TMP_BASE / "10d-pw-browsers"
    bridge.mkdir(parents=True, exist_ok=True)

    def clean_link(link):
        link = Path(link)
        if link.is_symlink() or (link.exists() and os.path.isdir(link) and os.path.samefile(link, Path(os.path.realpath(link))) and link.resolve() != link):
            try:
                os.rmdir(link)  # Windows junction removal (never deletes target contents)
                return
            except OSError:
                pass
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            # Real directory previously created by us -> remove only our files inside.
            for child in link.iterdir():
                if child.is_file() and child.name in ("ffmpeg-win64.exe", "INSTALLATION_COMPLETE", "DEPENDENCIES_VALIDATED"):
                    child.unlink()
            try:
                link.rmdir()
            except OSError:
                pass

    def junction(target, link):
        target, link = Path(target), Path(link)
        if link.exists():
            return
        res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                             capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            raise RuntimeError(f"mklink /J failed for {link}: {res.stdout} {res.stderr}")

    # Link Chromium/winldd dirs for registry completeness.
    for folder in default_cache.iterdir():
        if folder.is_dir() and (folder.name.startswith("chromium-") or folder.name.startswith("chromium_headless_shell-")
                               or folder.name.startswith("winldd-")):
            if not (bridge / folder.name).exists():
                junction(folder, bridge / folder.name)

    # Build our own real ffmpeg-<rev> directory (not a junction to old VP8-only build).
    fdir = bridge / ffmpeg_folder_name
    target_exe = fdir / "ffmpeg-win64.exe"
    clean_link(fdir)
    fdir.mkdir(parents=True, exist_ok=True)
    if not target_exe.exists():
        try:
            os.link(vp9_ffmpeg, target_exe)
        except OSError:
            shutil.copy2(vp9_ffmpeg, target_exe)
    for marker in ("INSTALLATION_COMPLETE", "DEPENDENCIES_VALIDATED"):
        (fdir / marker).write_text("", encoding="ascii")

    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(bridge)
    info = {
        "PLAYWRIGHT_BROWSERS_PATH": str(bridge),
        "ffmpeg_binary_path": str(target_exe),
        "ffmpeg_source_local_binary": str(vp9_ffmpeg),
        "ffmpeg_expected_folder": ffmpeg_folder_name,
        "supports_libvpx_vp9": True,
        "network_downloads": 0,
    }
    return info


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
    candidates.append(Path("/usr/bin/chromium"))
    candidates.append(Path("/usr/bin/chromium-browser"))
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    return None


def _build_web_dist(out_dir: Path):
    node = shutil.which("node")
    if not node:
        raise SystemExit("node binary not found on PATH (use fnm node 24)")
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_js.is_file():
        raise SystemExit("apps/web node_modules vite missing; run pnpm install in apps/web first")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / (out_dir.name + "-vite-build.log")
    cmd = [node, str(vite_js), "build", "--outDir", str(out_dir), "--emptyOutDir"]
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(web_dir), stdout=lf, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode != 0 or not (out_dir / "index.html").is_file():
        raise SystemExit(f"vite build failed (exit {proc.returncode}), log: {log_path}\n{log_path.read_text(encoding='utf-8')[-3000:]}")
    return {"command": cmd, "dist": str(out_dir), "log": str(log_path),
            "index_sha256": _sha256_file(out_dir / "index.html")}


def _http_json(base_url, path, body=None, method=None):
    url = base_url + path
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw[:500]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--dist", type=Path, default=None,
                        help="Directory to build (or read if already built) official Web bundle into; default isolated temp under 10d-*")
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--skip-build", action="store_true", help="Use existing --dist without rebuilding")
    args = parser.parse_args()

    out = args.evidence.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("evidence dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("screenshots", "dom", "network", "video"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if args.dist is not None:
        dist_dir = args.dist.resolve()
    else:
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        dist_dir = Path(tempfile.mkdtemp(prefix="10d-browser-dist-", dir=str(TMP_BASE)))
    build_info = None
    if not args.skip_build or not (dist_dir / "index.html").is_file():
        build_info = _build_web_dist(dist_dir)
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        raise SystemExit("dist index.html missing: " + str(index_file))

    state_root = Path(tempfile.mkdtemp(prefix="10d-browser-state-", dir=str(TMP_BASE)))
    # Fresh service on an EMPTY SQLite database (never pre-populate projects).
    svc = ApplicationService(str(state_root / "app"), approved_roots=[str(state_root)])
    probe_calls = []

    def forbidden_probe(*a, **kw):
        probe_calls.append(("probe", list(a)[:1]))
        raise AssertionError("10D browser journey must never call environment/GPU probe or legacy preflight")

    svc.environment_probe = forbidden_probe
    svc.plan_preflight = forbidden_probe
    svc.environments.probe = forbidden_probe
    ws_initial = svc.workspace()
    assert ws_initial["projects"] == [], "state DB must start with zero projects"

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-10d-build-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    # Start real uvicorn on loopback TCP in background thread.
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
        "schema": "xmodel.r6.10d-cpu-journey-browser.v1",
        "state": "FAIL",
        "base_url": base_url,
        "browser_executable": None,
        "browser_version": None,
        "code_identity": {},
        "build": build_info,
        "dist_index_sha256": _sha256_file(index_file),
        "dist_js_files": sorted(p.name for p in (dist_dir / "assets").glob("*.js")),
        "fixture_policy": {
            "counts_as_model_training": False,
            "namespace": "engineering_fixture",
            "training_status": "NOT_TRAINING_CPU_ENGINEERING",
            "r41_note": "R41 12-node topology (conditions/joins/depends_on/conditional edges) on allowlisted engineering.cpu_scripted handlers; builtin R41 training template preflight stays BLOCKED on FIT_CREDENTIAL_MISSING (proven separately).",
        },
        "phases": {},
        "entries_sweep": [],
        "screenshots": [],
        "dom_snapshots": [],
        "recovery": {},
        "ledger_09a": {},
        "console_errors_unexpected": [],
        "console_errors_expected_negative": [],
        "console_all_errors": [],
        "resource_404_console_notices": [],
        "http_4xx_non_window_urls": [],
        "http_5xx_all": [],
        "generation_studio_concurrency_guard": {
            "endpoint": "/generation-studio/runs (and /generation-studio/* first concurrent lazy init)",
            "root_cause": "service.py _generation_studio_instance lazy singleton cache is unsynchronized; concurrent first requests race GenerationStudio.__init__ ALTER TABLE ADD COLUMN last_batch_attempt_id -> sqlite3.OperationalError duplicate column -> HTTP 500. Sequential retry returns 200.",
            "http_500_records": [],
            "console_500_records": [],
            "sequential_retry_200_verified": False,
            "status": "fixed-by-coordinator-RLock-2026-12-26; strict zero-5xx guard enforced below",
            "strict_regression_test": "tests/api/test_r6_10d_cpu_journey_api.py :: test_10b_generation_studio_first_init_concurrency_serialized_strict",
        },
        "page_errors": [],
        "request_failures_unexpected": [],
        "request_failures_aborted_navigation": [],
        "network_api_calls_count": 0,
        "network_status_counts": {},
        "expected_negative_http_responses": [],
        "http_status_4xx_5xx": [],
        "checks": [],
        "gpu": "NOT_RUN",
        "training": "NOT_RUN_CPU_ENGINEERING_FIXTURE_ONLY",
        "model_quality": "NOT_RUN",
        "paid_api_calls": 0,
        "probe_calls": [],
    }

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                              capture_output=True, text=True, timeout=20).stdout.strip()
    report["code_identity"] = {
        "git_head": git_head,
        "files_sha256": {
            rel: _sha256_file(REPO_ROOT / rel)
            for rel in ("apps/web/src/RunWorkbench.tsx", "apps/web/src/RunPreflight.tsx", "apps/web/src/api.ts",
                        "src/xmodel_ext/workflow/service.py", "src/xmodel_ext/workflow/engine.py",
                        "src/xmodel_ext/workflow/state.py", "src/xmodel_ext/api/__init__.py",
                        "src/xmodel_ext/contracts/experience.py", "src/xmodel_ext/workflow/plan_compiler.py")
        },
    }

    # Track intentional negative network windows (cross-project 404 probes etc.).
    fault = {"windows": [], "open": None}

    def note_fault_start(label):
        fault["open"] = {"label": label, "start": time.monotonic()}

    def note_fault_end():
        if fault["open"] is not None:
            fault["open"]["end"] = time.monotonic() + 3.0
            fault["windows"].append(fault["open"])
            fault["open"] = None

    def in_fault_window(t):
        # Include currently OPEN window (not yet closed into fault["windows"]) plus closed windows.
        if fault["open"] is not None and t >= fault["open"]["start"] - 0.2:
            return True
        return any(w["start"] - 0.2 <= t <= w["end"] for w in fault["windows"])

    expected_neg_urls = set()   # exact URLs of responses recorded inside intentional negative windows
    readonly_404_urls = set()   # exact URLs of non-window GET 404 responses

    # Attach global log/network listeners to any page we create.
    page_wr = {}  # id(page) -> current phase dict

    def attach_listeners(page, tag):
        wr = {
            "tag": tag,
            "console_errors_unexpected": [],
            "page_errors": [],
            "request_failures_unexpected": [],
        }
        page_wr[id(page)] = wr

        def on_console(msg):
            if msg.type != "error":
                return
            t = time.monotonic()
            loc = (msg.location or {}).get("url", "") if isinstance(msg.location, dict) else str(msg.location)
            txt = msg.text
            report["console_all_errors"].append({"page": tag, "text": txt[:300], "url": loc})
            is_res = txt.startswith("Failed to load resource")
            is_known_03d_500 = is_res and "500" in txt and "/generation-studio/" in loc
            if is_known_03d_500:
                report["generation_studio_concurrency_guard"]["console_500_records"].append(
                    {"page": tag, "text": txt[:200], "url": loc, "note": "03D lazy-init 500 (should be 0 after coordinator RLock fix; strict 5xx check below)"})
            # Chromium automatically logs a `Failed to load resource` console line for HTTP >=400.
            # Classify ONLY console resource lines whose exact request URL matches an actual recorded
            # negative-window response or a recorded GET 404 (timing-independent: console events may
            # fire seconds after the window closes). Every non-resource console.error is unexpected.
            is_expected_resource_line = is_res and not is_known_03d_500 and (
                in_fault_window(t) or loc in expected_neg_urls or loc in readonly_404_urls or "ERR_ABORTED" in txt)
            if is_expected_resource_line:
                rec = {"page": tag, "text": txt[:200], "url": loc,
                       "reason": ("intentional negative window (URL/time matched)" if (in_fault_window(t) or loc in expected_neg_urls)
                                  else ("recorded read-only GET 404 URL" if loc in readonly_404_urls else "navigation abort"))}
                report["console_errors_expected_negative"].append(rec)
                if loc not in expected_neg_urls and not in_fault_window(t):
                    report["resource_404_console_notices"].append(rec)
            elif is_known_03d_500:
                pass  # already recorded in generation_studio_concurrency_guard above
            else:
                report["console_errors_unexpected"].append({"page": tag, "text": txt[:300], "url": loc})
                wr["console_errors_unexpected"].append(txt[:200])

        page.on("console", on_console)
        page.on("pageerror", lambda err: (report["page_errors"].append({"page": tag, "error": str(err)}),
                                          wr["page_errors"].append(str(err))))

        def on_req_failed(req):
            f = req.failure or ""
            if f == "net::ERR_ABORTED" or "ERR_ABORTED" in f:
                report["request_failures_aborted_navigation"].append({"page": tag, "url": req.url[:200], "failure": f})
            elif in_fault_window(time.monotonic()):
                report["request_failures_unexpected"].append({"page": tag, "url": req.url[:200], "failure": f, "in_fault_window": True})
            else:
                report["request_failures_unexpected"].append({"page": tag, "url": req.url[:200], "failure": f})

        page.on("requestfailed", on_req_failed)

        def on_response(resp):
            u = resp.url
            if "/api/" not in u:
                return
            report["network_api_calls_count"] += 1
            st = resp.status
            key = str(st)
            report["network_status_counts"][key] = report["network_status_counts"].get(key, 0) + 1
            if st >= 400:
                rec = {"page": tag, "method": resp.request.method, "url": u[:220], "status": st}
                if st >= 500:
                    report["http_5xx_all"].append(rec)
                    report["generation_studio_concurrency_guard"]["http_500_records"].append(rec)
                elif in_fault_window(time.monotonic()):
                    expected_neg_urls.add(u)
                    report["expected_negative_http_responses"].append(rec)
                else:
                    if st == 404 and resp.request.method == "GET":
                        readonly_404_urls.add(u)
                    report["http_4xx_non_window_urls"].append(rec)
                report["http_status_4xx_5xx"].append(rec)

        page.on("response", on_response)

    checks = report["checks"]

    def check(name, condition, detail=None):
        ok = bool(condition)
        checks.append({"name": name, "state": "PASS" if ok else "FAIL", "detail": detail if detail is not None else ok})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            raise AssertionError(f"CHECK FAILED {name}: {str(detail)[:1500]}")

    def snap(page, label, full_page=True):
        p = out / "screenshots" / f"{label}.png"
        page.screenshot(path=str(p), full_page=full_page)
        entry = {"name": label, "path": str(p), "sha256": _sha256_file(p), "bytes": p.stat().st_size, "url": page.url}
        report["screenshots"].append(entry)
        return entry

    def snap_dom(page, label):
        p = out / "dom" / f"{label}.html"
        p.write_text(page.content(), encoding="utf-8", newline="\n")
        entry = {"name": label, "path": str(p), "sha256": _sha256_file(p), "bytes": p.stat().st_size, "url": page.url}
        report["dom_snapshots"].append(entry)
        return entry

    def wait_until(page, fn, timeout_s, desc, interval=0.12):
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
        raise AssertionError(f"timeout ({timeout_s}s) waiting for {desc}; last_err={last_err}; body tail={page.locator('body').inner_text()[-2000:]}")

    def tid_text(page, test_id):
        return page.get_by_test_id(test_id).inner_text(timeout=8000).strip()

    def http_get(path):
        st, body = _http_json(base_url, path)
        assert st == 200, f"GET {path} -> {st} {body}"
        return body

    def http_post(path, body, expect=(200, 201, 202)):
        st, b = _http_json(base_url, path, body=body, method="POST")
        assert st in expect, f"POST {path} -> {st} {b}"
        return b

    def browser_fetch(page, method, path, body=None):
        return page.evaluate(
            """async ({method, path, body}) => {
                const res = await fetch(path, {
                    method,
                    headers: body ? {'Content-Type': 'application/json', 'Accept': 'application/json'} : {'Accept': 'application/json'},
                    body: body ? JSON.stringify(body) : undefined,
                });
                const text = await res.text();
                let json = null;
                try { json = JSON.parse(text); } catch (e) {}
                return {status: res.status, json, textHead: text.slice(0, 300)};
            }""",
            {"method": method, "path": path, "body": body},
        )

    def pin_plan_http(pid, template, tag):
        base = f"/api/v1/projects/{pid}"
        st, saved = _http_json(base_url, base + "/templates",
                               body={"template": template.to_dict(), "expected_revision": 0}, method="POST")
        assert st in (200, 201), (st, saved)
        bindings = {"task_type": "data", "template": template.ref}
        prev = http_post(base + "/plans/preview", {"bindings": bindings, "overrides": {}})
        assert prev["preflight"]["state"] == "READY", prev["preflight"].get("issues")
        plan_id = prev["plan"]["plan_id"]
        http_post(base + "/plans", {"bindings": bindings, "overrides": {}, "preview_digest": prev["plan_digest"]})
        conf = http_post(base + f"/plans/{plan_id}/confirm", {
            "plan_digest": prev["plan_digest"], "preflight_digest": prev["preflight_digest"],
            "confirmed": True, "request_key": f"10d-browser-pin-{tag}-{int(time.time()*1000)}"})
        return {
            "plan_id": plan_id, "plan_digest": prev["plan_digest"],
            "preflight_digest": prev["preflight_digest"], "confirmation_id": conf["confirmation_id"],
            "template_id": template.template_id, "pid": pid,
        }

    def hold_and_dispatch_http(plan_info, key, facts=None):
        pid = plan_info["pid"]
        base = f"/api/v1/projects/{pid}"
        # Mint a fresh server confirmation per HOLD so long journeys never hit confirmation TTL.
        conf = http_post(base + f"/plans/{plan_info['plan_id']}/confirm", {
            "plan_digest": plan_info["plan_digest"], "preflight_digest": plan_info["preflight_digest"],
            "confirmed": True, "request_key": f"10d-br-reconf-{key}"})
        hold = http_post(base + f"/plans/{plan_info['plan_id']}/runs", {
            "plan_digest": plan_info["plan_digest"], "preflight_digest": plan_info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": conf["confirmation_id"],
        }, expect=(202,))
        body = {"confirmed": True, "background": True}
        if facts is not None:
            body["facts"] = facts
        disp = http_post(base + f"/plans/{plan_info['plan_id']}/runs/{hold['run_id']}/dispatch", body, expect=(202,))
        assert disp["run_id"] == hold["run_id"]
        return hold["run_id"]

    def deep_link(pid, plan_id, run_id=None, task_id=None):
        s = f"{base_url}/#/projects/{pid}/plans/{plan_id}"
        if run_id:
            s += f"/runs/{run_id}"
        if task_id:
            s += f"/tasks/{task_id}"
        return s

    def mobile_nav_select(page, option_label):
        page.locator('[aria-label="页面导航"]').first.click()
        page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
            has_text=option_label).first.click()

    CLIP_TOLERANCE_PX = 8   # observed invisible Chromium layout artifact at 390px: 2-8px, no offender element

    # One JS task measures AND (when the document or the unclipped content exceeds the tolerance)
    # scans the DOM, so a transient element cannot vanish between the measurement and the scan.
    # The R6 shell clips the main content horizontally, so that clip is NOT a legitimate clipping
    # ancestor here (it is the hardening whose hidden content the scan must expose); table scroll
    # containers and every other clipping box are. Each box whose content is wider than itself
    # lists the descendant(s) sticking out of it; when no element box reaches past the viewport
    # and no box spills, a subtree bisect (hide one descendant at a time) names the culprit.
    MEASURE_AND_SCAN_JS = "(" + """function(tol) {
      const content = document.querySelector('.r6-shell .ant-layout-content');
      const m = {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth,
                 contentScrollWidth: content ? content.scrollWidth : null};
      const clippedReal = (m.contentScrollWidth || 0) > 390 + tol;
      if (m.scrollWidth <= 390 && !clippedReal) return {metrics: m};
      const clip = new Set(['auto','scroll','hidden','clip']);
      const desc = e => ({tag: e.tagName, cls: String(e.className || '').slice(0,80), testid: e.getAttribute('data-testid'),
        text: (e.textContent || '').trim().slice(0,80), left: Math.round(e.getBoundingClientRect().left),
        right: Math.round(e.getBoundingClientRect().right), width: Math.round(e.getBoundingClientRect().width)});
      const clippedByAncestor = e => {
        let p = e.parentElement;
        while (p && p !== document.body && p !== content) {
          const s = getComputedStyle(p);
          if (clip.has(s.overflowX) || clip.has(s.overflow)) return true;
          p = p.parentElement;
        }
        return false;
      };
      const unclipped = [], spill = [];
      for (const e of document.querySelectorAll('body *')) {
        if (e.closest('.ant-select-dropdown')) continue;
        const r = e.getBoundingClientRect();
        if (r.width > 0 && (r.right > 391 || r.width > 390) && !clippedByAncestor(e)) unclipped.push(desc(e));
        const cs = getComputedStyle(e);
        if (e !== content && !(clip.has(cs.overflowX) || clip.has(cs.overflow)) && e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1) {
          const sticks = ch => { const cr = ch.getBoundingClientRect(); return cr.width > 0 && cr.right > r.right + 1; };
          const sticking = [...e.querySelectorAll('*')].filter(sticks);
          const leaf = sticking.filter(ch => ![...ch.querySelectorAll('*')].some(sticks));
          spill.push({box: desc(e), sw: e.scrollWidth, cw: e.clientWidth, whiteSpace: cs.whiteSpace,
                      offenders: (leaf.length ? leaf : sticking).slice(0, 4).map(desc)});
        }
      }
      const bisect = [];
      if (clippedReal && unclipped.length === 0) {
        const label = e => e.tagName + (e.id ? '#' + e.id : '') + '.' + String(e.className || '').replace(/[ ]+/g, '.').slice(0, 90)
          + (e.getAttribute('data-testid') ? '[' + e.getAttribute('data-testid') + ']' : '')
          + ' :: ' + (e.textContent || '').trim().slice(0, 60);
        const walk = (node, depth) => {
          if (!(node instanceof Element)) return;
          const before = content.scrollWidth;
          const prev = node.style.getPropertyValue('display'), prevPrio = node.style.getPropertyPriority('display');
          node.style.setProperty('display', 'none', 'important');
          const after = content.scrollWidth;
          node.style.setProperty('display', prev, prevPrio);
          if (prev === '') node.style.removeProperty('display');
          if (after < before) {
            const r = node.getBoundingClientRect(), cs = getComputedStyle(node);
            bisect.push({depth, el: label(node), before, after, rect: [Math.round(r.left), Math.round(r.right), Math.round(r.width)],
                         sw: node.scrollWidth, cw: node.clientWidth, ov: cs.overflowX, pos: cs.position, transform: cs.transform,
                         margin: cs.marginLeft + '/' + cs.marginRight});
            if (depth < 16) for (const ch of node.children) walk(ch, depth + 1);
          }
        };
        for (const ch of content.children) walk(ch, 1);
      }
      return {metrics: m, unclipped: unclipped.slice(0, 40), spilling: spill.slice(0, 12), bisect: bisect.slice(0, 60)};
    }""" + ")"

    def assert_mobile_no_overflow(page, label, *, allow_legacy_defect=False):
        # document width alone can hide real content overflow behind the content clip: also
        # record the unclipped content extent, and fail (with the offender elements) when it
        # exceeds the tolerance.
        res = page.evaluate(MEASURE_AND_SCAN_JS, CLIP_TOLERANCE_PX)
        m = res["metrics"]
        clipped_real = (m.get("contentScrollWidth") or 0) > 390 + CLIP_TOLERANCE_PX
        if m["scrollWidth"] > 390 or clipped_real:
            scan = {k: res.get(k, []) for k in ("unclipped", "spilling", "bisect")}
            offenders = scan["unclipped"] or [o for s in scan["spilling"] for o in s["offenders"]]
            bisect = scan["bisect"]
            (out / f"{label}-overflow-offenders.json").write_text(json.dumps({"metrics": m, "clip_tolerance_px": CLIP_TOLERANCE_PX,
                                                                           "offenders": offenders, **scan},
                                                                           ensure_ascii=False, indent=2), encoding="utf-8")
            if allow_legacy_defect:
                report.setdefault("tracked_legacy_ui_defects", []).append({
                    "defect": "legacy /legacy/artifacts experience/artifact page horizontal overflow at 390px",
                    "page_label": label, "metrics": m, "hidden_by_content_clip": bool(clipped_real and m["scrollWidth"] <= 390),
                    "offenders_file": str(out / f"{label}-overflow-offenders.json"),
                    "offenders_sample": offenders[:12],
                    "note": "StudioPanels.tsx ExperienceTable / legacy artifact panel lacks horizontal scroll containment on 390px; recorded for integration fix, NOT counted as a 10D-owned section PASS.",
                })
                return m
        check(f"{label}-scrollWidth-le-390",
              m["scrollWidth"] <= 390 and m["innerWidth"] == 390 and not clipped_real,
              m if not clipped_real else {**m, "reason": "content wider than the viewport is hidden by overflow-x:clip",
                                          "offenders": (res.get("unclipped") or [o for s in res.get("spilling", []) for o in s["offenders"]])[:5],
                                          "bisect": (res.get("bisect") or [])[-4:]})
        return m

    run_root = Path(svc.root) / "runs"
    created_pids = []

    try:
        report["playwright_browsers_bridge"] = _ensure_pw_browsers_env()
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
                # =====================================================================
                # CONTEXT 1: 1280x900 full journey + recovery video recording
                # =====================================================================
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    permissions=["clipboard-read", "clipboard-write"],
                    record_video_dir=str(out / "video" / "_raw_1280"),
                    record_video_size={"width": 1280, "height": 900},
                )
                page = ctx.new_page()
                attach_listeners(page, "1280")
                main_video = page.video
                pidA = None
                r41_plan = None
                r41_800_rid = r41_1600_rid = r41_799_rid = None
                cancel_rid = fail_rid = None
                pidB = None

                try:
                    # Phase 1: Empty DB -> create project from browser UI.
                    page.goto(base_url + "/", wait_until="domcontentloaded")
                    page.get_by_text("服务已连接", exact=True).wait_for(timeout=20000)
                    page.get_by_label("项目名称").fill("10D 浏览器空库项目 A")
                    page.get_by_label("特化领域").fill("手机中缅离线翻译（CPU工程夹具，不计实训）")
                    page.get_by_role("button", name="创建并进入工作台").click()
                    page.wait_for_function("location.hash.includes('/projects/')", timeout=20000)
                    m = re.search(r"/projects/([a-f0-9]+)/", page.url)
                    check("empty-db-create-project-from-ui", m is not None, page.url)
                    pidA = m.group(1)
                    created_pids.append(pidA)
                    check("empty-db-server-has-only-created-project",
                          [x["id"] for x in http_get("/api/v1/workspace")["projects"]] == [pidA], pidA)

                    # Phase 2: Check all shell navigation entries at 1280.
                    for menu_name, expected_h in [
                        ("模型库", "模型库"), ("数据集", "数据集"), ("训练模板", "训练模板"),
                        ("训练环境", "训练环境"), ("设置", "设置"), ("工作台", "工作台"),
                    ]:
                        page.get_by_role("menuitem", name=menu_name, exact=True).click()
                        page.wait_for_timeout(350)
                        h2s = page.locator("h2").all_inner_texts()
                        check(f"entry-1280-menu-{menu_name}", any(expected_h in h for h in h2s), {"h2": h2s[:5]})
                        report["entries_sweep"].append({"entry": menu_name, "url": page.url, "h2": h2s[:5]})
                    page.screenshot(path=str(out / "screenshots" / "00-1280-home-before-plans.png"), full_page=False)

                    # Register R41 CPU topology fixture template via real HTTP.
                    r41_t = H.r41_cpu_template(pidA, template_id="t10d-r41-cpu-journey")
                    st, _ = _http_json(base_url, f"/api/v1/projects/{pidA}/templates",
                                       body={"template": r41_t.to_dict(), "expected_revision": 0}, method="POST")
                    assert st in (200, 201), st

                    # Phase 3: 05C Preflight -> pin -> confirm via real UI.
                    page.get_by_role("menuitem", name="执行计划", exact=True).click()
                    page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                    page.get_by_test_id("plan-05c-load-assets").click()
                    wait_until(page, lambda: "已读取候选" in page.get_by_test_id("plan-05c-section").inner_text(),
                               20, "real asset candidates loaded in 05C section")
                    sec_txt = page.get_by_test_id("plan-05c-section").inner_text()
                    mcat = re.search(r"已读取候选：模板 (\d+)", sec_txt)
                    check("05c-load-assets-readonly-real-catalog",
                          mcat is not None and int(mcat.group(1)) >= 1
                          and page.get_by_test_id("plan-05c-asset-error").count() == 0,
                          {"tag": mcat.group(0) if mcat else None})

                    # Draft starts with task_type=data; pick template via real asset dropdown.
                    page.get_by_label("05C bindings JSON 草稿").fill(json.dumps({"task_type": "data"}, ensure_ascii=False))
                    page.locator('[aria-label="05C 选择真实模板引用"]').first.click()
                    page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
                        has_text="t10d-r41-cpu-journey").first.click()
                    draft_after = json.loads(page.get_by_label("05C bindings JSON 草稿").input_value())
                    check("asset-dropdown-populates-real-template-ref",
                          draft_after.get("task_type") == "data" and isinstance(draft_after.get("template"), dict)
                          and draft_after["template"].get("id") == "t10d-r41-cpu-journey", draft_after)

                    page.get_by_test_id("plan-05c-apply-bindings").click()
                    page.get_by_test_id("run-preflight-preview-btn").click()
                    page.get_by_test_id("plan-digest-text").wait_for(timeout=25000)
                    digest_0 = tid_text(page, "plan-digest-text")
                    check("ui-preflight-ready-12-node-r41",
                          len(digest_0) == 64
                          and page.get_by_text("当前预检 READY", exact=True).count() >= 1
                          and page.get_by_test_id("run-preflight-blocker-alert").count() == 0
                          and "C_select" in page.get_by_test_id("graph-preview").inner_text(),
                          {"digest": digest_0})
                    check("ui-submit-disabled-before-pin-confirm", not page.get_by_test_id("run-preflight-submit-btn").is_enabled())

                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/plans"), timeout=20000) as pin_resp_info:
                        page.get_by_test_id("run-preflight-save-btn").click()
                    pin_resp = pin_resp_info.value
                    check("ui-pin-POST-plans-200", pin_resp.status == 200, pin_resp.status)
                    plan_id = pin_resp.json().get("plan_id") or pin_resp.json().get("plan", {}).get("plan_id")
                    if not plan_id:
                        plan_id = http_get(f"/api/v1/projects/{pidA}/plans")["items"][0]["plan_id"]
                    r41_plan = {"plan_id": plan_id, "plan_digest": digest_0}

                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/confirm"), timeout=20000) as conf_info:
                        page.get_by_label("确认当前预检计划").click()
                    conf_resp = conf_info.value
                    check("ui-confirm-POST-confirm-200-server-receipt",
                          conf_resp.status == 200 and bool(conf_resp.json().get("confirmation_id")), conf_resp.status)
                    page.get_by_test_id("server-confirmation-tag").wait_for(timeout=15000)
                    wait_until(page, lambda: page.get_by_label("确认当前预检计划").is_checked(), 10, "confirmation checkbox checked after server receipt")
                    pfdg_0 = tid_text(page, "preflight-digest-text")
                    check("ui-submit-enabled-after-server-confirmation", page.get_by_test_id("run-preflight-submit-btn").is_enabled())
                    snap(page, "01-1280-preflight-ready-confirmed")

                    # Phase 4: Submit HOLD via UI -> verify no auto execution -> explicit dispatch -> 06B UI COMPLETE + SKIPPED.
                    with page.expect_response(lambda r: r.request.method == "POST" and "/plans/" in r.url and r.url.endswith("/runs"), timeout=20000) as run_resp_info:
                        page.get_by_test_id("run-preflight-submit-btn").click()
                    run_resp = run_resp_info.value
                    run_body = run_resp.json()
                    check("ui-submit-creates-HOLD-only-no-autostart",
                          run_resp.status == 202 and run_body.get("state") == "HOLD"
                          and run_body.get("runnable") is False and run_body.get("training_authorized") is False
                          and run_body.get("autostart") is False,
                          {k: run_body.get(k) for k in ("state", "runnable", "training_authorized", "autostart")})
                    r41_800_rid = run_body["run_id"]
                    wait_until(page, lambda: r41_800_rid in page.locator('[data-testid="run-preflight"]').inner_text(),
                               10, "run_id tag visible in preflight panel")
                    check("hold-intent-not-materialized-in-06a-yet",
                          svc.store.dag_run(r41_800_rid, required=False) is None
                          and r41_800_rid not in page.get_by_test_id("dag-run-item").evaluate_all("els => els.map(e => e.getAttribute('data-run-id'))"))
                    snap(page, "02-1280-hold-intent-not-autostarted")

                    # Explicit dispatch from the browser page over real HTTP (UI has no dispatch button).
                    disp_res = browser_fetch(page, "POST",
                        f"/api/v1/projects/{pidA}/plans/{plan_id}/runs/{r41_800_rid}/dispatch",
                        {"confirmed": True, "background": True,
                         "facts": {"capacity": {"min_mobile_rows_per_direction": 800},
                                   "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}})
                    check("browser-explicit-dispatch-202-keeps-run-id",
                          disp_res["status"] == 202 and disp_res["json"]["run_id"] == r41_800_rid
                          and disp_res["json"].get("training_authorized") is False, disp_res["status"])

                    # Load via 06B runId input + button (real UI path).
                    page.locator('input[aria-label="runId 输入"]').fill(r41_800_rid)
                    page.get_by_test_id("dag-load-run").click()
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE", 60, "06B run.state=COMPLETE for 800 run")
                    check("06b-ui-complete-with-policy-skips-and-flags",
                          "training_authorized=false" in page.get_by_test_id("dag-06b-panel").inner_text()
                          and "gpu_allocated=false" in page.get_by_test_id("dag-06b-panel").inner_text(),
                          page.get_by_test_id("dag-06b-panel").inner_text()[-600:])

                    page.get_by_test_id("dag-node-btn-C50").click()
                    wait_until(page, lambda: tid_text(page, "dag-selected-task-id") == "C50" and tid_text(page, "dag-task-status") == "SKIPPED",
                               20, "C50 SKIPPED detail in UI")
                    detail_c50 = page.get_by_test_id("dag-task-detail").inner_text()
                    c50_skip_reason = next(x["skip_reason"] for x in http_get(f"/api/v1/projects/{pidA}/runs/{r41_800_rid}")["tasks"] if x["task_id"] == "C50")
                    check("c50-policy-skip-reason-visible-in-ui",
                          bool(c50_skip_reason) and c50_skip_reason[:18] in detail_c50,
                          {"skip_reason": c50_skip_reason})

                    # Curve & attempts from real receipts on A1.
                    page.get_by_test_id("dag-node-btn-A1").click()
                    wait_until(page, lambda: tid_text(page, "dag-task-status") == "SUCCEEDED", 15, "A1 SUCCEEDED")
                    wait_until(page, lambda: page.get_by_test_id("dag-curve-metric-0-svg").count() >= 1, 15, "curve SVG rendered")
                    check("a1-attempts-and-receipt-artifacts-in-ui",
                          "SUCCEEDED" in page.get_by_test_id("dag-attempts-table").inner_text()
                          and len(page.get_by_test_id("dag-checkpoint-receipts").locator("li").all_inner_texts()) >= 1)
                    page.get_by_test_id("dag-task-detail").scroll_into_view_if_needed()
                    snap(page, "03-1280-06b-complete-policy-skip-detail")
                    page.get_by_test_id("dag-graph-card").scroll_into_view_if_needed()

                    # Phase 5: R41 conditional branch variants in browser (1600 all-on, 799 barrier FAILED).
                    r41_plan_full = {"pid": pidA, "plan_id": plan_id, "plan_digest": digest_0, "preflight_digest": pfdg_0}
                    facts_1600 = {"capacity": {"min_mobile_rows_per_direction": 1600},
                                  "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": True}}
                    r41_1600_rid = hold_and_dispatch_http(r41_plan_full, "10d-br-1600-all", facts_1600)
                    page.goto(deep_link(pidA, plan_id, r41_1600_rid, "C50"), wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE" and tid_text(page, "dag-selected-task-id") == "C50",
                               60, "1600 run COMPLETE at C50 deep link")
                    check("r41-1600-c50-d1-d2-all-succeeded",
                          all("SUCCEEDED" in tid_text(page, f"dag-node-btn-{n}") for n in ("C0", "C25", "C50", "D1", "D2", "C_select", "E1", "E2")))
                    snap(page, "04-1280-r41-1600-all-succeeded")

                    facts_799 = {"capacity": {"min_mobile_rows_per_direction": 799},
                                 "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
                    r41_799_rid = hold_and_dispatch_http(r41_plan_full, "10d-br-799-block", facts_799)
                    page.goto(deep_link(pidA, plan_id, r41_799_rid, "C_select"), wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=FAILED" and tid_text(page, "dag-selected-task-id") == "C_select",
                               60, "799 run FAILED at C_select deep link")
                    wait_until(page, lambda: tid_text(page, "dag-task-status") == "BLOCKED", 20, "C_select BLOCKED tag")
                    check("r41-799-c_select-blocked-reason-in-dom",
                          "C25" in page.get_by_test_id("dag-task-detail").inner_text()
                          and "SKIPPED" in tid_text(page, "dag-node-btn-C25")
                          and "BLOCKED" in tid_text(page, "dag-node-btn-E1")
                          and "SUCCEEDED" in tid_text(page, "dag-node-btn-A1"),
                          page.get_by_test_id("dag-task-detail").inner_text()[-800:])
                    page.get_by_test_id("dag-node-btn-C_select").click()
                    snap(page, "05-1280-r41-799-failed-at-c_select-barrier")

                    # Phase 5b: Authentic `builtin_r41_template` (original training.* capabilities).
                    # (i) UI preflight WITHOUT request-scoped credential must show honest BLOCKED (not READY).
                    def post_rel_a(p, body, exp):
                        st, b = _http_json(base_url, f"/api/v1/projects/{pidA}" + p, body=body, method="POST")
                        assert st in exp, f"seed POST {p} -> {st}: {str(b)[:400]}"
                        return b

                    auth_seed = H.seed_real_r41_fit_assets(
                        svc, pidA, state_root / "auth-fit-seed", post_rel_a, lambda p: http_get(f"/api/v1/projects/{pidA}" + p),
                        tag="br10d")
                    auth_secrets = list(auth_seed["secret_signatures"])
                    auth_b = auth_seed["bindings"]
                    auth_ov = auth_seed["overrides"]
                    page.goto(f"{base_url}/#/projects/{pidA}/plans", wait_until="domcontentloaded")
                    page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                    page.get_by_label("05C bindings JSON 草稿").fill(json.dumps(auth_b, ensure_ascii=False))
                    page.get_by_test_id("plan-05c-apply-bindings").click()
                    page.get_by_label("附加参数覆盖 JSON").fill(json.dumps(auth_ov))
                    page.get_by_role("button", name="应用附加覆盖").click()
                    page.get_by_test_id("plan-05c-apply-bindings").click()
                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/plans/preview"), timeout=30000) as ui_prev_info:
                        page.get_by_test_id("run-preflight-preview-btn").click()
                    ui_prev_resp = ui_prev_info.value
                    ui_prev_json = ui_prev_resp.json()
                    page.get_by_test_id("run-preflight-blocker-alert").wait_for(timeout=20000)
                    check("authentic-r41-ui-preflight-without-credential-fails-closed",
                          ui_prev_resp.status == 200 and ui_prev_json["preflight"]["state"] == "BLOCKED"
                          and "FIT_ADMISSION_REJECTED" in (ui_prev_json["preflight"].get("blockers") or [])
                          and not page.get_by_test_id("run-preflight-submit-btn").is_enabled()
                          and page.get_by_test_id("run-preflight-blocker-alert").count() >= 1,
                          ui_prev_json["preflight"].get("blockers"))
                    ui_prev_txt = ui_prev_resp.text()
                    for sig in auth_secrets:
                        assert sig not in ui_prev_txt
                    snap(page, "05b-1280-authentic-r41-ui-blocked-without-credential")

                    # (ii) Request-scoped credential via real browser fetch over HTTP (never rendered into DOM).
                    cred_map = auth_seed["credential_selector_map"]
                    bf_prev = browser_fetch(page, "POST", f"/api/v1/projects/{pidA}/plans/preview", {
                        "bindings": auth_b, "overrides": auth_ov, "credential": cred_map})
                    check("authentic-r41-browser-fetch-preview-with-credential-READY",
                          bf_prev["status"] == 200 and bf_prev["json"]["preflight"]["state"] == "READY", bf_prev["status"])
                    for sig in auth_secrets:
                        assert sig not in bf_prev["textHead"]
                    auth_pdg = bf_prev["json"]["plan_digest"]
                    auth_pfdg = bf_prev["json"]["preflight_digest"]
                    auth_plan_id = bf_prev["json"]["plan"]["plan_id"]
                    bf_pin = browser_fetch(page, "POST", f"/api/v1/projects/{pidA}/plans", {
                        "bindings": auth_b, "overrides": auth_ov, "preview_digest": auth_pdg, "credential": cred_map})
                    assert bf_pin["status"] == 200, bf_pin
                    bf_cf = browser_fetch(page, "POST", f"/api/v1/projects/{pidA}/plans/{auth_plan_id}/confirm", {
                        "plan_digest": auth_pdg, "preflight_digest": auth_pfdg, "confirmed": True,
                        "request_key": "br-auth-r41-cf", "credential": cred_map})
                    assert bf_cf["status"] == 200, bf_cf["status"]
                    auth_cid = bf_cf["json"]["confirmation_id"]
                    bf_hold = browser_fetch(page, "POST", f"/api/v1/projects/{pidA}/plans/{auth_plan_id}/runs", {
                        "plan_digest": auth_pdg, "preflight_digest": auth_pfdg, "confirmed": True,
                        "request_key": "br-auth-r41-hold", "confirmation_id": auth_cid, "credential": cred_map})
                    check("authentic-r41-browser-fetch-HOLD-202-no-autostart",
                          bf_hold["status"] == 202 and bf_hold["json"]["state"] == "HOLD"
                          and bf_hold["json"]["autostart"] is False, bf_hold["status"])
                    auth_rid = bf_hold["json"]["run_id"]
                    r41_caps = sorted({n["capability"] for n in bf_prev["json"]["plan"]["graph"]["nodes"] if n.get("capability")})
                    hb_auth = {c: "engineering.pass" for c in r41_caps}
                    # Missing credential on dispatch fails closed 409 (intentional negative window).
                    note_fault_start("authentic R41 dispatch missing credential negative")
                    try:
                        bf_disp_nocred = browser_fetch(page, "POST",
                            f"/api/v1/projects/{pidA}/plans/{auth_plan_id}/runs/{auth_rid}/dispatch",
                            {"confirmed": True, "background": True, "handler_bindings": hb_auth,
                             "facts": {"capacity": {"min_mobile_rows_per_direction": 800},
                                       "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}})
                    finally:
                        note_fault_end()
                    check("authentic-r41-dispatch-without-credential-409-fail-closed",
                          bf_disp_nocred["status"] == 409 and bf_disp_nocred["status"] != 500, bf_disp_nocred["status"])
                    bf_disp = browser_fetch(page, "POST",
                        f"/api/v1/projects/{pidA}/plans/{auth_plan_id}/runs/{auth_rid}/dispatch",
                        {"confirmed": True, "background": True, "handler_bindings": hb_auth, "credential": cred_map,
                         "facts": {"capacity": {"min_mobile_rows_per_direction": 800},
                                   "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}})
                    check("authentic-r41-dispatch-with-credential-202", bf_disp["status"] == 202, bf_disp["status"])

                    page.goto(deep_link(pidA, auth_plan_id, auth_rid, "C50"), wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE"
                               and tid_text(page, "dag-selected-task-id") == "C50"
                               and tid_text(page, "dag-task-status") == "SKIPPED",
                               60, "authentic R41 run COMPLETE with C50 SKIPPED in 06B UI")
                    check("authentic-r41-06b-ui-complete-and-real-capability-in-node",
                          "SUCCEEDED" in tid_text(page, "dag-node-btn-C25")
                          and "SKIPPED" in tid_text(page, "dag-node-btn-D2")
                          and "SUCCEEDED" in tid_text(page, "dag-node-btn-E1"))
                    c50_node_detail = http_get(f"/api/v1/projects/{pidA}/runs/{auth_rid}/tasks/C50")
                    check("authentic-r41-C50-node-capability-is-training-j_continue-in-graph",
                          (c50_node_detail.get("node") or {}).get("capability") == "training.j_continue",
                          c50_node_detail.get("node", {}).get("capability"))
                    snap(page, "05c-1280-authentic-r41-with-credential-complete-skip")
                    report["authentic_r41_browser"] = {
                        "plan_id": auth_plan_id, "run_id": auth_rid,
                        "ui_no_credential_preflight_state": ui_prev_json["preflight"]["state"],
                        "ui_no_credential_blockers": ui_prev_json["preflight"].get("blockers"),
                        "dispatch_without_credential_http_status": bf_disp_nocred["status"],
                        "with_credential_run_state": "COMPLETE", "C50_status": "SKIPPED",
                        "C25_status": "SUCCEEDED", "D2_status": "SKIPPED",
                        "C50_node_capability": "training.j_continue",
                    }

                    # Phase 6: Cancel running worker via real 06B UI button.
                    from xmodel_ext.contracts.template_graph import TemplateRevision as _TR
                    cancel_t = _TR(
                        project_id=pidA, template_id="t10d-cancel-browser", revision=1, title="10D cancel UI",
                        slots=[], nodes=[H.eng_node("prep"),
                                         H.eng_node("slow", deps=["prep"], params={"wait_marker": "cancel-ui.flag", "wait_timeout_seconds": 40, "emit": {"ok": 1}}),
                                         H.eng_node("after", deps=["slow"])],
                        parameters={}, metadata={"task_type": "data"})
                    cancel_plan = pin_plan_http(pidA, cancel_t, "cancel-ui")
                    cancel_plan["pid"] = pidA
                    cancel_rid = hold_and_dispatch_http(cancel_plan, "10d-br-cancel-1")
                    page.goto(deep_link(pidA, cancel_plan["plan_id"], cancel_rid, "slow"), wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=RUNNING" and tid_text(page, "dag-task-status") == "RUNNING",
                               40, "cancel target slow task RUNNING in UI")
                    cancel_btn = page.get_by_test_id("dag-action-cancel")
                    check("ui-cancel-button-enabled-when-running", cancel_btn.is_enabled())
                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/actions"), timeout=20000) as cancel_act:
                        cancel_btn.click()
                    cact_body = cancel_act.value.json()
                    check("ui-cancel-action-post-body", cancel_act.value.status == 200 and cact_body.get("action_result") is not None
                          and (bodies_has_action(cancel_act.value, "cancel")), cancel_act.value.status)
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=CANCELLED", 40, "run CANCELLED after UI cancel")
                    # `locked` (busyAction) disables all action buttons transiently; wait for settled gate pair.
                    wait_until(page, lambda: page.get_by_test_id("dag-action-retry").is_enabled()
                               and not page.get_by_test_id("dag-action-cancel").is_enabled(),
                               20, "settled action gate after cancel: retry enabled & cancel disabled")
                    check("ui-cancel-gates-updated-available-actions-retry-only",
                          "重试" in page.get_by_test_id("dag-action-retry").inner_text().replace(" ", "").replace("\n", "")
                          and page.get_by_test_id("dag-action-retry").is_enabled()
                          and not page.get_by_test_id("dag-action-cancel").is_enabled()
                          and "cancel" not in page.get_by_test_id("dag-available-actions").inner_text()
                          and "retry" in page.get_by_test_id("dag-available-actions").inner_text(),
                          tid_text(page, "dag-available-actions"))
                    snap(page, "06-1280-cancelled-by-ui-button")

                    # Phase 7: Failure localized -> refresh recovery -> UI task retry -> 2 attempts -> reload.
                    from xmodel_ext.contracts.template_graph import TemplateRevision as _TR
                    fail_t = _TR(
                        project_id=pidA, template_id="t10d-fail-retry-browser", revision=1, title="10D fail retry UI",
                        slots=[],
                        nodes=[
                            H.eng_node("keep", params={"emit": {"kept": True, "loss": 0.6, "step": 1, "metrics": [{"step": 1, "loss": 0.6}]}}),
                            H.eng_node("flaky", params={"wait_marker": "browser-fix.flag", "wait_timeout_seconds": 1.5, "emit": {"loss": 0.2}}),
                            H.eng_node("down", deps=["flaky"]),
                        ],
                        parameters={}, metadata={"task_type": "data"})
                    fail_plan = pin_plan_http(pidA, fail_t, "fail-ui")
                    fail_plan["pid"] = pidA
                    fail_rid = hold_and_dispatch_http(fail_plan, "10d-br-fail-retry-1")
                    fl_deep = deep_link(pidA, fail_plan["plan_id"], fail_rid, "flaky")
                    page.goto(fl_deep, wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=FAILED" and tid_text(page, "dag-task-status") == "FAILED",
                               50, "flaky FAILED in UI")
                    check("ui-failure-localized-flaky-attempt-error-and-branches",
                          "DagTaskFailed" in page.get_by_test_id("dag-attempts-table").inner_text()
                          and "BLOCKED" in tid_text(page, "dag-node-btn-down")
                          and "SUCCEEDED" in tid_text(page, "dag-node-btn-keep"),
                          page.get_by_test_id("dag-attempts-table").inner_text()[:800])

                    api_pre_reload = http_get(f"/api/v1/projects/{pidA}/runs/{fail_rid}")
                    rows_pre = page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()
                    snap(page, "07-1280-failed-flaky-before-reload")

                    # Browser reload on exact deep link -> full recovery of run/task/attempt view.
                    page.reload(wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=FAILED"
                               and tid_text(page, "dag-selected-task-id") == "flaky"
                               and tid_text(page, "dag-task-status") == "FAILED",
                               40, "reload restores FAILED run and flaky task selection")
                    rows_post = page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()
                    api_post_reload = http_get(f"/api/v1/projects/{pidA}/runs/{fail_rid}")
                    check("refresh-recovery-deep-link-state-and-attempt-rows-preserved",
                          page.url.endswith(f"/runs/{fail_rid}/tasks/flaky") and rows_pre == rows_post and len(rows_post) == 1
                          and [t["status"] for t in api_pre_reload["tasks"]] == [t["status"] for t in api_post_reload["tasks"]],
                          {"url": page.url, "rows": rows_post})
                    snap_dom(page, "recovery-after-reload-failed")
                    snap(page, "07b-1280-failed-after-reload")

                    report["recovery"]["failed_reload"] = {
                        "deep_link": fl_deep,
                        "pre_reload_run_state": api_pre_reload["state"],
                        "post_reload_run_state": api_post_reload["state"],
                        "attempt_rows_pre": rows_pre,
                        "attempt_rows_post": rows_post,
                    }

                    # Fix precondition on disk and click real UI button `重试选中任务` (dag-retry-task).
                    (run_root / fail_rid / "browser-fix.flag").write_text("operator-fixed", encoding="utf-8")
                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/actions"), timeout=20000) as retry_resp_info:
                        page.get_by_test_id("dag-retry-task").click()
                    retry_resp = retry_resp_info.value
                    check("ui-task-retry-POST-actions-200", retry_resp.status == 200, retry_resp.status)
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE", 60, "run recovers to COMPLETE via UI retry")
                    wait_until(page, lambda: len(page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()) == 2,
                               20, "flaky attempts table shows 2 attempts")
                    rows_retried = page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()
                    check("ui-retry-preserves-attempt1-FAILED-adds-attempt2-SUCCEEDED",
                          any("1" in r and "FAILED" in r for r in rows_retried) and any("2" in r and "SUCCEEDED" in r for r in rows_retried),
                          rows_retried)
                    check("ui-retry-keeps-sibling-branches-succeeded",
                          "SUCCEEDED" in tid_text(page, "dag-node-btn-keep") and "SUCCEEDED" in tid_text(page, "dag-node-btn-down")
                          and len(svc.store.dag_attempts(fail_rid, task_id="keep")) == 1)
                    page.get_by_test_id("dag-attempts-table").scroll_into_view_if_needed()
                    snap(page, "08-1280-retry-recovered-2-attempts")
                    snap_dom(page, "recovery-retry-2-attempts")

                    page.reload(wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE"
                               and tid_text(page, "dag-selected-task-id") == "flaky"
                               and len(page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()) == 2,
                               40, "second reload keeps COMPLETE and 2 attempts")
                    snap(page, "08b-1280-retry-recovered-after-second-reload")
                    check("second-refresh-after-retry-still-complete-2-attempts", True)
                    report["recovery"]["retry_after_reload"] = {
                        "run_id": fail_rid, "final_state": "COMPLETE", "attempt_rows": rows_retried,
                        "keep_attempts": len(svc.store.dag_attempts(fail_rid, task_id="keep")),
                        "flaky_db_attempts": [{"attempt": a["attempt"], "status": a["status"], "job_id": a["job_id"]}
                                              for a in svc.store.dag_attempts(fail_rid, task_id="flaky")],
                    }

                    # Phase 8: Cross-project isolation (UI switch + foreign runId lookup 404 + API matrix).
                    pidB = http_post("/api/v1/projects", {"name": "10D 浏览器隔离项目 B", "domain": "translation"})["id"]
                    created_pids.append(pidB)
                    # Back to A plans page and populate A draft.
                    page.goto(f"{base_url}/#/projects/{pidA}/plans", wait_until="domcontentloaded")
                    page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                    page.get_by_label("05C bindings JSON 草稿").fill(json.dumps({"task_type": "data", "note": "A-only-draft-10d"}, ensure_ascii=False))
                    with page.expect_response(lambda r: r.request.method == "GET" and r.url.endswith("/api/v1/workspace"), timeout=15000):
                        page.locator(".topbar button").first.click()

                    # Switch project via header `当前项目` Select to B.
                    page.locator('[aria-label="当前项目"]').first.click()
                    page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
                        has_text="10D 浏览器隔离项目 B").first.click()
                    page.wait_for_function(f"location.hash.includes('/projects/{pidB}/')", timeout=15000)
                    page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                    draft_b = page.get_by_label("05C bindings JSON 草稿").input_value()
                    a_run_ids_dom_b = page.get_by_test_id("dag-run-item").evaluate_all("els => els.map(e => e.getAttribute('data-run-id'))")
                    check("switch-to-B-resets-draft-and-no-A-runs-in-list",
                          draft_b.strip() == "{}" and "A-only-draft-10d" not in json.dumps(draft_b)
                          and r41_800_rid not in a_run_ids_dom_b and fail_rid not in a_run_ids_dom_b,
                          {"draft_b": draft_b, "b_dom_runs": a_run_ids_dom_b})

                    # Try loading A's runId from B's 06B panel -> real HTTP 404 + error alert, no A run shown.
                    note_fault_start("cross-project runId lookup from B UI")
                    try:
                        page.locator('input[aria-label="runId 输入"]').fill(r41_800_rid)
                        page.get_by_test_id("dag-load-run").click()
                        wait_until(page, lambda: page.get_by_test_id("dag-run-error").count() >= 1, 20, "cross-project run load shows error alert")
                    finally:
                        note_fault_end()
                    check("B-06b-panel-foreign-runId-rejected-not-shown",
                          tid_text(page, "dag-run-state") != "run.state=COMPLETE"
                          and page.get_by_test_id("dag-run-error").count() >= 1,
                          {"run_state": tid_text(page, "dag-run-state")})

                    # Cross-project API matrix via browser fetch in intentional negative window.
                    note_fault_start("cross-project API fetch matrix from browser")
                    try:
                        cross_results = browser_fetch(page, "GET", f"/api/v1/projects/{pidB}/runs/{fail_rid}")
                        cross_act = browser_fetch(page, "POST", f"/api/v1/projects/{pidB}/runs/{fail_rid}/actions", {"action": "cancel"})
                        cross_plan = browser_fetch(page, "GET", f"/api/v1/projects/{pidB}/plans/{plan_id}")
                        cross_logs = browser_fetch(page, "GET", f"/api/v1/projects/{pidB}/runs/{fail_rid}/logs")
                    finally:
                        note_fault_end()
                    page.wait_for_timeout(500)
                    check("browser-cross-project-api-all-404",
                          all(x["status"] == 404 for x in (cross_results, cross_act, cross_plan, cross_logs)),
                          [x["status"] for x in (cross_results, cross_act, cross_plan, cross_logs)])
                    check("A-run-unaffected-by-B-cross-cancel-attempt",
                          http_get(f"/api/v1/projects/{pidA}/runs/{fail_rid}")["state"] == "COMPLETE")
                    snap(page, "09-1280-cross-project-B-rejects-A-run")

                    # Phase 9: Experience UI entry via home `产物与经验旧入口` -> query real /studio/experience (+ NEGATIVE filter).
                    page.goto(f"{base_url}/#/projects/{pidA}/home", wait_until="domcontentloaded")
                    exp_btn = page.get_by_role("button", name="产物与经验旧入口")
                    exp_btn.scroll_into_view_if_needed()
                    exp_btn.click()
                    page.wait_for_function("location.hash.includes('/legacy/artifacts')", timeout=15000)
                    page.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=15000)
                    card_exp = page.locator(".ant-card").filter(has=page.get_by_role("button", name="查询历史经验")).first
                    with page.expect_response(lambda r: r.request.method == "GET" and "/studio/experience" in r.url, timeout=20000) as exp_resp_info:
                        page.get_by_role("button", name="查询历史经验").click()
                    exp_resp = exp_resp_info.value
                    exp_j = exp_resp.json()
                    wait_until(page, lambda: card_exp.locator("tbody tr").count() >= 1, 15, "experience rows rendered in table")
                    check("experience-ui-entry-renders-advisory-library-non-runnable",
                          exp_resp.status == 200 and exp_j.get("runnable") is False
                          and exp_j["experience"]["training_authorized"] is False
                          and all(r.get("runnable") is False and r.get("training_authorized") is False for r in exp_j["experience"]["records"]),
                          {"count": len(exp_j["experience"]["records"]), "status": exp_resp.status})
                    snap(page, "10-1280-experience-library-entry")

                    page.locator('[aria-label="经验结果筛选"]').first.click()
                    page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
                        has_text="NEGATIVE").first.click()
                    with page.expect_response(lambda r: r.request.method == "GET" and "outcome=NEGATIVE" in r.url, timeout=20000) as exp_neg_info:
                        page.get_by_role("button", name="查询历史经验").click()
                    neg_j = exp_neg_info.value.json()
                    check("experience-ui-outcome-filter-NEGATIVE-real-query",
                          exp_neg_info.value.status == 200 and len(neg_j["experience"]["records"]) >= 1
                          and all(r.get("outcome") == "NEGATIVE" for r in neg_j["experience"]["records"]),
                          len(neg_j["experience"]["records"]))
                    snap(page, "11-1280-experience-negative-filter")

                    # Query all dag runs for A directly from SQLite store for exhaustive coverage.
                    with svc.store._db() as db:
                        rows_a = db.execute("SELECT run_id FROM dag_runs WHERE project_id=? ORDER BY rowid", (pidA,)).fetchall()
                        a_all_rids = [r["run_id"] for r in rows_a]
                    check("browser-journey-produced-multiple-real-06a-runs", len(a_all_rids) == 6, len(a_all_rids))
                    for _ in range(60):
                        for r in a_all_rids:
                            svc.store.process_experience_outbox(run_id=r)
                        recs = [svc.store.reconcile_experience_events(pidA, r)["ok"] for r in a_all_rids]
                        if all(recs):
                            break
                        time.sleep(0.1)
                    check("09a-reconcile-events-ok-for-every-browser-run", all(recs), recs)
                    run_ledger_summary = []
                    for r in a_all_rids:
                        v = http_get(f"/api/v1/projects/{pidA}/runs/{r}")
                        exps = svc.store.run_experiences(pidA, run_id=r)
                        facts = svc.store.experience_facts(pidA, run_id=r)
                        if v["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
                            assert len(exps) >= 1, f"terminal run {r} missing 09A experience"
                        for e in exps:
                            assert e["training_authorized"] is False and e["runnable"] is False
                        run_ledger_summary.append({
                            "run_id": r, "state": v["state"], "plan_digest": v["plan_digest"][:12],
                            "experience_outcomes": [e["outcome"] for e in exps],
                            "experience_count": len(exps),
                            "fact_status_counts": {st: sum(1 for f in facts if f["status"] == st) for st in ("SUCCEEDED", "FAILED", "CANCELLED", "SKIPPED", "BLOCKED") if any(f["status"] == st for f in facts)},
                            "policy_skip_facts": sum(1 for f in facts if f.get("policy_skip") is True),
                            "submission_namespace": json.loads((run_root / r / "submission.json").read_text(encoding="utf-8"))["namespace"],
                        })
                    check("09a-facts-cover-success-failure-cancel-and-policy-skip",
                          any("FAILED" in x["experience_outcomes"] for x in run_ledger_summary)
                          and any("CANCELLED" in x["experience_outcomes"] for x in run_ledger_summary)
                          and any("SUCCEEDED" in x["experience_outcomes"] for x in run_ledger_summary)
                          and sum(x["policy_skip_facts"] for x in run_ledger_summary) >= 6,
                          {"runs": [(x["state"], x["experience_outcomes"], x["policy_skip_facts"]) for x in run_ledger_summary]})
                    check("fixture-runs-all-engineering-fixture-namespace-not-training",
                          all(x["submission_namespace"] == "engineering_fixture" for x in run_ledger_summary)
                          and all(http_get(f"/api/v1/projects/{pidA}/runs/{x['run_id']}")["training_status"] == "NOT_TRAINING_CPU_ENGINEERING" for x in run_ledger_summary))
                    # Independent review (10D P3): the browser journey itself asserts the
                    # run-level markers too, not only the API suite.
                    check("fixture-runs-native-training-false-and-training-unauthorized",
                          all(http_get(f"/api/v1/projects/{pidA}/runs/{x['run_id']}")["native_training"] is False
                              and http_get(f"/api/v1/projects/{pidA}/runs/{x['run_id']}")["training_authorized"] is False
                              for x in run_ledger_summary))
                    # Retried run has 2 immutable terminal experiences (FAILED then SUCCEEDED).
                    retry_exps = svc.store.run_experiences(pidA, run_id=fail_rid)
                    check("09a-retried-browser-run-has-two-terminal-experiences",
                          sorted(e["outcome"] for e in retry_exps) == ["FAILED", "SUCCEEDED"]
                          and len({e["experience_id"] for e in retry_exps}) == 2,
                          [e["outcome"] for e in retry_exps])
                    # Cross-project 09A isolation.
                    b_exps_all = svc.store.run_experiences(pidB)
                    b_facts_all = svc.store.experience_facts(pidB)
                    with_raised = False
                    try:
                        svc.store.experience_facts(pidB, run_id=fail_rid)
                    except KeyError:
                        with_raised = True
                    check("09a-ledger-project-B-isolated-empty-and-cross-read-KeyError",
                          b_exps_all == [] and b_facts_all == [] and with_raised,
                          {"b_exps": len(b_exps_all), "b_facts": len(b_facts_all), "raised": with_raised})
                    comp1 = svc.store.compensate_experience_ledger(project_id=pidA)
                    comp2 = svc.store.compensate_experience_ledger(project_id=pidA)
                    check("09a-compensation-idempotent-and-no-pending-outbox",
                          comp2["processed_outbox"] == 0 and comp2["backfilled_outbox"] == 0 and comp2["pending"] == 0
                          and comp1["facts_total"] == comp2["facts_total"], comp2)
                    # Browser credential non-persistence scan (signatures never persisted in DB/WAL/run_dir).
                    leak_hits = []
                    scanned_files = 0
                    for dbf in Path(svc.root).rglob("*.sqlite3*"):
                        scanned_files += 1
                        rawb = dbf.read_bytes()
                        for sig in auth_secrets:
                            if sig.encode("utf-8") in rawb:
                                leak_hits.append(str(dbf))
                    for fdir in (run_root / auth_rid,):
                        for f in fdir.rglob("*"):
                            if f.is_file() and f.suffix in (".json", ".log", ".txt"):
                                scanned_files += 1
                                txt_f = f.read_text(encoding="utf-8", errors="replace")
                                for sig in auth_secrets:
                                    if sig in txt_f:
                                        leak_hits.append(str(f))
                    check("browser-authentic-R41-credential-signatures-zero-persistence",
                          not leak_hits and scanned_files > 5, {"scanned_files": scanned_files, "leaks": leak_hits})
                    report["credential_non_persistence_scan"] = {
                        "scanned_files_count": scanned_files, "leak_count": len(leak_hits),
                        "scope": "all server workspace/authority/intent SQLite files (+WAL/SHM) and authentic R41 run_dir JSON/log/txt files",
                    }

                    report["ledger_09a"] = {
                        "note": "09A Facts & run-terminal Experiences verified directly against real SQLite via StateStore; 09A has no HTTP/UI ledger surface in current tree (browser experience UI step above covers legacy /studio/experience library).",
                        "project_A_runs": run_ledger_summary,
                        "project_B_experience_count": len(b_exps_all),
                        "project_B_fact_count": len(b_facts_all),
                        "compensation_repeat": comp2,
                    }

                    check("1280-no-page-errors", not report["page_errors"], report["page_errors"][:5])
                    check("1280-no-unexpected-console-errors", not report["console_errors_unexpected"], report["console_errors_unexpected"][:5])
                    check("1280-no-unexpected-request-failures", not report["request_failures_unexpected"], report["request_failures_unexpected"][:5])
                    check("1280-environment-probe-never-called", not probe_calls, probe_calls)

                except Exception as exc:
                    report["phases"]["1280_exception"] = str(exc)
                    try:
                        snap(page, "99-1280-FAILURE-state")
                        snap_dom(page, "99-failure-1280")
                        report["phases"]["1280_failure_body_tail"] = page.locator("body").inner_text()[-6000:]
                    except Exception:
                        pass
                    raise
                finally:
                    try:
                        page.close()
                    except Exception:
                        pass
                    try:
                        ctx.close()
                    except Exception:
                        pass

                # Move 1280 recorded video to stable filename.
                raw_v1280 = list((out / "video" / "_raw_1280").glob("*.webm"))
                video1280_info = None
                if raw_v1280:
                    target_v = out / "video" / "10d-journey-recovery-1280.webm"
                    shutil.move(str(raw_v1280[0]), str(target_v))
                    video1280_info = {"path": str(target_v), "bytes": target_v.stat().st_size, "sha256": _sha256_file(target_v)}
                report["video_1280"] = video1280_info

                # =====================================================================
                # CONTEXT 2: 390x844 mobile journey (real narrow viewport from start)
                # =====================================================================
                ctx_m = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    record_video_dir=str(out / "video" / "_raw_390"),
                    record_video_size={"width": 390, "height": 844},
                )
                mpage = ctx_m.new_page()
                attach_listeners(mpage, "390")
                try:
                    mpage.goto(f"{base_url}/#/projects/{pidA}/home", wait_until="domcontentloaded")
                    mpage.locator('[aria-label="页面导航"]').first.wait_for(timeout=20000)
                    check("mobile-390-nav-select-visible",
                          mpage.locator('[aria-label="页面导航"]').first.is_visible(), mpage.url)
                    assert_mobile_no_overflow(mpage, "mobile-390-home")

                    # Mobile nav Select -> 执行计划 (real mobile menu).
                    mobile_nav_select(mpage, "执行计划")
                    mpage.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                    mpage.get_by_test_id("dag-06b-root").wait_for(timeout=20000)
                    assert_mobile_no_overflow(mpage, "mobile-390-plans")

                    # Mobile 05C preflight READY (bindings draft + apply + preview at 390).
                    mpage.get_by_label("05C bindings JSON 草稿").fill(json.dumps({"task_type": "data", "template": r41_t.ref}, ensure_ascii=False))
                    mpage.get_by_test_id("plan-05c-apply-bindings").click()
                    mpage.get_by_test_id("run-preflight-preview-btn").click()
                    mpage.get_by_test_id("plan-digest-text").wait_for(timeout=25000)
                    check("mobile-390-ui-preflight-ready",
                          len(tid_text(mpage, "plan-digest-text")) == 64 and mpage.get_by_text("当前预检 READY", exact=True).count() >= 1)
                    assert_mobile_no_overflow(mpage, "mobile-390-preflight-ready")
                    mpage.get_by_test_id("run-preflight-card").screenshot(path=str(out / "screenshots" / "12-390-mobile-preflight-ready-card.png"))
                    report["screenshots"].append({"name": "12-390-mobile-preflight-ready-card",
                                                  "path": str(out / "screenshots" / "12-390-mobile-preflight-ready-card.png"),
                                                  "sha256": _sha256_file(out / "screenshots" / "12-390-mobile-preflight-ready-card.png"),
                                                  "bytes": (out / "screenshots" / "12-390-mobile-preflight-ready-card.png").stat().st_size,
                                                  "url": mpage.url})

                    # Mobile deep link to C50 SKIPPED + reload recovery at 390.
                    mpage.goto(deep_link(pidA, plan_id, r41_800_rid, "C50"), wait_until="domcontentloaded")
                    wait_until(mpage, lambda: tid_text(mpage, "dag-run-state") == "run.state=COMPLETE"
                               and tid_text(mpage, "dag-selected-task-id") == "C50"
                               and tid_text(mpage, "dag-task-status") == "SKIPPED",
                               45, "390 deep link C50 SKIPPED restored")
                    mpage.reload(wait_until="domcontentloaded")
                    wait_until(mpage, lambda: tid_text(mpage, "dag-selected-task-id") == "C50" and tid_text(mpage, "dag-task-status") == "SKIPPED",
                               30, "390 reload restores C50 SKIPPED")
                    check("mobile-390-deep-link-and-reload-preserve-task-skip", True, mpage.url)
                    snap(mpage, "13-390-deep-link-reload-C50-skipped")
                    assert_mobile_no_overflow(mpage, "mobile-390-C50-detail")

                    # Mobile view of retry-recovered run attempts and cancel run action gating.
                    mpage.goto(deep_link(pidA, fail_plan["plan_id"], fail_rid, "flaky"), wait_until="domcontentloaded")
                    wait_until(mpage, lambda: tid_text(mpage, "dag-run-state") == "run.state=COMPLETE"
                               and len(mpage.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()) == 2,
                               40, "390 retry-recovered run shows 2 attempts")
                    mpage.get_by_test_id("dag-attempts-table").scroll_into_view_if_needed()
                    snap(mpage, "14-390-retry-recovered-two-attempts")
                    assert_mobile_no_overflow(mpage, "mobile-390-retry-attempts")

                    mpage.goto(deep_link(pidA, cancel_plan["plan_id"], cancel_rid, "slow"), wait_until="domcontentloaded")
                    wait_until(mpage, lambda: tid_text(mpage, "dag-run-state") == "run.state=CANCELLED"
                               and mpage.get_by_test_id("dag-action-retry").is_enabled(), 40, "390 cancelled run loaded and gates settled")
                    check("mobile-390-cancelled-run-retry-enabled-cancel-disabled",
                          mpage.get_by_test_id("dag-action-retry").is_enabled() and not mpage.get_by_test_id("dag-action-cancel").is_enabled())
                    mpage.get_by_test_id("dag-actions-card").scroll_into_view_if_needed()
                    snap(mpage, "15-390-cancelled-actions-gated")
                    assert_mobile_no_overflow(mpage, "mobile-390-cancelled")

                    # Mobile experience page at 390.
                    mpage.goto(f"{base_url}/#/legacy/artifacts/{pidA}", wait_until="domcontentloaded")
                    mpage.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=20000)
                    mpage.get_by_role("button", name="查询历史经验").click()
                    wait_until(mpage, lambda: "历史工程结果保留成功、失败与阻塞" in mpage.locator("body").inner_text(), 15, "experience card at 390")
                    mpage.wait_for_timeout(800)
                    snap(mpage, "16-390-experience-library")
                    m_exp = assert_mobile_no_overflow(mpage, "mobile-390-experience")
                    report["mobile_experience_width_measured"] = m_exp

                    # Check all five business entries + home via mobile nav at 390; record exact scrollWidth for each.
                    for m_label in ("模型库", "数据集", "训练模板", "训练环境", "执行计划", "工作台"):
                        mobile_nav_select(mpage, m_label)
                        mpage.wait_for_timeout(900)
                        w_m = mpage.evaluate("document.documentElement.scrollWidth")
                        w_c = mpage.evaluate("""() => { const c = document.querySelector('.r6-shell .ant-layout-content'); return c ? c.scrollWidth : null; }""")
                        report["entries_sweep"].append({"entry": "mobile-390-" + m_label, "url": mpage.url, "scrollWidth": w_m,
                                                        "contentScrollWidth": w_c})
                        if m_label in ("模型库", "执行计划", "工作台"):
                            check(f"mobile-390-entry-{m_label}-scrollWidth-le-390",
                                  w_m <= 390 and mpage.evaluate("window.innerWidth") == 390
                                  and (w_c or 0) <= 390 + CLIP_TOLERANCE_PX,
                                  w_m if (w_c or 0) <= 390 + CLIP_TOLERANCE_PX else {"scrollWidth": w_m, "contentScrollWidth": w_c,
                                                                                     "reason": "content wider than the viewport is hidden by overflow-x:clip"})
                    report["mobile_all_business_entries_widths"] = {e["entry"]: e["scrollWidth"] for e in report["entries_sweep"] if e["entry"].startswith("mobile-390-")}

                    check("390-no-page-errors", not [e for e in report["page_errors"] if e.get("page") == "390"],
                          [e for e in report["page_errors"] if e.get("page") == "390"][:5])
                    check("390-no-unexpected-console-errors",
                          not [e for e in report["console_errors_unexpected"] if e.get("page") == "390"],
                          [e for e in report["console_errors_unexpected"] if e.get("page") == "390"][:5])
                    check("390-no-unexpected-request-failures",
                          not [e for e in report["request_failures_unexpected"] if e.get("page") == "390"],
                          [e for e in report["request_failures_unexpected"] if e.get("page") == "390"][:5])

                except Exception as exc:
                    report["phases"]["390_exception"] = str(exc)
                    try:
                        snap(mpage, "99-390-FAILURE-state")
                        report["phases"]["390_failure_body_tail"] = mpage.locator("body").inner_text()[-6000:]
                    except Exception:
                        pass
                    raise
                finally:
                    try:
                        mpage.close()
                    except Exception:
                        pass
                    try:
                        ctx_m.close()
                    except Exception:
                        pass

                raw_v390 = list((out / "video" / "_raw_390").glob("*.webm"))
                video390_info = None
                if raw_v390:
                    target_vm = out / "video" / "10d-journey-recovery-390.webm"
                    shutil.move(str(raw_v390[0]), str(target_vm))
                    video390_info = {"path": str(target_vm), "bytes": target_vm.stat().st_size, "sha256": _sha256_file(target_vm)}
                report["video_390"] = video390_info

            finally:
                browser.close()

        def _webm_ok(info):
            if not info or info["bytes"] <= 10000 or not Path(info["path"]).is_file():
                return False
            head = Path(info["path"]).read_bytes()[:4]
            info["webm_ebml_magic_hex"] = head.hex()
            return head.hex() == "1a45dfa3"
        check("recovery-webm-videos-valid-ebml-and-nonempty",
              _webm_ok(video1280_info) and _webm_ok(video390_info),
              {"v1280_bytes": video1280_info and video1280_info["bytes"],
               "v390_bytes": video390_info and video390_info["bytes"]})
        check("global-no-page-errors", not report["page_errors"], report["page_errors"][:5])
        check("global-no-unexpected-console-errors", not report["console_errors_unexpected"], report["console_errors_unexpected"][:5])
        check("global-no-unexpected-request-failures", not report["request_failures_unexpected"], report["request_failures_unexpected"][:5])
        check("http-4xx-only-expected-window-or-readonly-404",
              all(r["status"] == 404 and r["method"] == "GET" for r in report["http_4xx_non_window_urls"]),
              [r for r in report["http_4xx_non_window_urls"] if not (r["status"] == 404 and r["method"] == "GET")][:10])
        # After coordinator's RLock fix, zero HTTP 5xx is enforced strictly across the whole journey.
        k03 = report["generation_studio_concurrency_guard"]
        k03["sequential_retry_200_verified"] = len(report["http_5xx_all"]) == 0
        check("zero-http-5xx-across-entire-browser-journey-after-init-lock-fix",
              len(report["http_5xx_all"]) == 0, report["http_5xx_all"][:10])
        check("no-generation-studio-500-console-lines",
              len(k03["console_500_records"]) == 0, k03["console_500_records"][:5])
        check("environment-probe-still-never-called", not probe_calls, probe_calls)
        report["probe_calls"] = probe_calls
        report["state"] = "PASS" if all(c["state"] == "PASS" for c in checks) else "FAIL"
    finally:
        # Record post-run file hashes to detect concurrent mid-run edits of production code.
        files_after = {}
        for rel in report.get("code_identity", {}).get("files_sha256", {}):
            pth = REPO_ROOT / rel
            try:
                files_after[rel] = _sha256_file(pth)
            except Exception:
                files_after[rel] = None
        # Also include 09A ledger/experience files which affect Facts computed in child workers.
        extra_09a = {}
        for rel in ("src/xmodel_ext/contracts/experience.py", "src/xmodel_ext/workflow/state.py"):
            pth = REPO_ROOT / rel
            try:
                extra_09a[rel] = _sha256_file(pth)
            except Exception:
                extra_09a[rel] = None
        before_all = dict(report.get("code_identity", {}).get("files_sha256", {}), **{})
        # Compare tracked 8 files against start hashes; for the 2 extra files report final hashes.
        tracked_before = report.get("code_identity", {}).get("files_sha256", {})
        changed = [rel for rel, h in tracked_before.items() if files_after.get(rel) != h]
        report["code_identity"]["files_sha256_after"] = files_after
        report["code_identity"]["extra_09a_files_sha256_after"] = extra_09a
        report["code_identity"]["changed_during_run"] = changed
        report["code_identity"]["tracked_code_stable_during_run"] = (len(changed) == 0)
        report["network_api_calls"] = report["network_api_calls_count"]
        report["state"] = "PASS" if (report["checks"] and all(c["state"] == "PASS" for c in report["checks"]) and not report["page_errors"]) else report["state"]
        (out / "10D-browser-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        try:
            svc.stop_run_supervisor(timeout=20.0)
        except Exception:
            pass
        try:
            svc.close()
        except Exception:
            pass
        try:
            server.should_exit = True
            th.join(timeout=15.0)
        except Exception:
            pass

    print(json.dumps({"state": report["state"], "checks": len(report["checks"]),
                      "passed": sum(1 for c in report["checks"] if c["state"] == "PASS"),
                      "evidence": str(out)}, ensure_ascii=False), flush=True)
    return 0 if report["state"] == "PASS" else 1


def bodies_has_action(resp, action):
    try:
        body = resp.request.post_data_json
        return isinstance(body, dict) and body.get("action") == action
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
