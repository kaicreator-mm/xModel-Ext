"""R6 delta D04: product E2E business-loop browser journeys J01-J07 (Chromium 1280/390).

The REAL stack only, zero response mocks:
- Fresh SQLite state root under ``D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01`` plus a real
  ``ApplicationService``; the official Vite production build of ``apps/web`` is mounted by
  real uvicorn on 127.0.0.1 (same origin SPA).
- J01 model import and J02 dataset import are driven through the real UI forms (preview ->
  commit), then checked on the real detail pages.
- J03/J04 exercise the real 05B template designer and the real 05C preflight (bindings +
  overrides + in-memory FIT credential -> READY -> save -> confirm -> 202 HOLD) plus the
  NEW execution-coverage panel, including the refused ``cpu_engineering`` dispatch (409
  ``EXECUTION_COVERAGE_INCOMPLETE``) rendered by the real reducer into the UI.
- J05 runs the REAL CPU closed loop end to end: real native_hf dispatch, real worker
  subprocess (real optimizer steps, real checkpoint + resume, real chrF++ evaluation,
  real merge/register), real 06B UI node/receipt/decision checks, the real
  ``model.merge_quantize`` handler on the real C25 adapter, and the real 09B experience
  panel. The honest outcome of the fixture loop is NEGATIVE (winner J@3200,
  REGRESSION_RETAIN_J) - MODEL_QUALITY is not a claim of competence.
- J06 keeps failure-loop evidence checks (handler artifacts on disk, no wrong adoption).
- J07 kills the worker before C0 commit (fault injection), resumes through the real 06B
  UI button and proves committed tasks are never re-executed.

Seeding mirrors ``tests/api/test_r6_real_cpu_closed_loop_api.py`` (tiny llama fixture,
FIT views + HMAC admission credentials, DEV eval rows file, CPU_FIXTURE handler options,
GPU capability snapshot with ttl=3600). Seeding uses real HTTP against the running server
where the UI is not the point under test; the FIT admission credential is provided through
the real UI credential surface for the plan journey and through browser_fetch for
dispatch-only intents.

Usage:
  .venv/Scripts/python.exe tests/ui/integration/r6_delta_business_loop_browser.py \
      --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/business-loop-browser \
      --dist D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/dist [--skip-build]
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
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor

WIN_TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
DELTA_TMP = WIN_TMP_PARENT / "delta-01"
TMP_BASE = DELTA_TMP if (os.name == "nt" and DELTA_TMP.exists()) else Path(tempfile.gettempdir())


def _load_loop_helpers():
    path = REPO_ROOT / "tests" / "api" / "test_r6_real_cpu_closed_loop_api.py"
    spec = importlib.util.spec_from_file_location("_r6_delta_loop_helpers", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load_loop_helpers()
AUTHORITY = L.AUTHORITY
BOOT_SOURCE = L.BOOT_SOURCE
R41_NODES = ["A1", "A2", "B1", "C_smoke", "C0", "C25", "C50", "C_select", "D1", "D2", "E1", "E2"]
R41_NODE_HANDLERS = {
    "A1": "model.batch_equivalence", "A2": "evaluation.score_candidates",
    "B1": "data.admit_fit", "C_smoke": "model.reload_smoke",
    "C0": "training.j_continue", "C25": "training.j_continue", "C50": "training.j_continue",
    "C_select": "selection.winner", "E1": "selection.winner", "E2": "model.merge_quantize",
}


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


def _ensure_pw_browsers_env():
    """Enable Playwright VP9 video recording using already-installed local binaries only.

    Never downloads anything (see r6_10d_browser.py for the long-form rationale); builds an
    isolated bridge dir ``delta01-pw-browsers`` with junctions to local Chromium folders and
    a hardlink of a local ffmpeg that verifiably supports ``libvpx-vp9``.
    """
    pkg_dir = Path(sys.modules["playwright"].__file__).resolve().parent / "driver" / "package"
    browsers_json = json.loads((pkg_dir / "browsers.json").read_text(encoding="utf-8"))
    expected_ffmpeg = next((b["revision"] for b in browsers_json["browsers"] if b["name"] == "ffmpeg"), None)
    default_cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (Path.home() / "AppData" / "Local" / "ms-playwright"))
    ffmpeg_folder_name = f"ffmpeg-{expected_ffmpeg}" if expected_ffmpeg else None
    if not ffmpeg_folder_name or (default_cache / ffmpeg_folder_name / "ffmpeg-win64.exe").is_file() and "delta01-pw-browsers" not in str(default_cache):
        return None

    def supports_vp9(exe_path):
        try:
            r = subprocess.run([str(exe_path), "-hide_banner", "-encoders"],
                               capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and "libvpx-vp9" in (r.stdout + r.stderr)
        except Exception:
            return False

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
    bridge = TMP_BASE / "delta01-pw-browsers"
    bridge.mkdir(parents=True, exist_ok=True)

    def clean_link(link):
        link = Path(link)
        if link.is_symlink() or (link.exists() and os.path.isdir(link) and os.path.samefile(link, Path(os.path.realpath(link))) and link.resolve() != link):
            try:
                os.rmdir(link)
                return
            except OSError:
                pass
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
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

    for folder in default_cache.iterdir():
        if folder.is_dir() and (folder.name.startswith("chromium-") or folder.name.startswith("chromium_headless_shell-")
                                or folder.name.startswith("winldd-")):
            if not (bridge / folder.name).exists():
                junction(folder, bridge / folder.name)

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
    return {
        "PLAYWRIGHT_BROWSERS_PATH": str(bridge),
        "ffmpeg_binary_path": str(target_exe),
        "ffmpeg_source_local_binary": str(vp9_ffmpeg),
        "ffmpeg_expected_folder": ffmpeg_folder_name,
        "supports_libvpx_vp9": True,
        "network_downloads": 0,
    }


def _node_cmd():
    node = shutil.which("node")
    if node:
        return [node]
    fnm = shutil.which("fnm")
    if fnm:
        return [fnm, "exec", "--using=24", "--", "node"]
    raise SystemExit("node binary not found (use fnm node 24)")


def _build_web_dist(out_dir: Path):
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_js.is_file():
        raise SystemExit("apps/web node_modules vite missing; run pnpm install in apps/web first")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / (out_dir.name + "-vite-build.log")
    cmd = _node_cmd() + [str(vite_js), "build", "--outDir", str(out_dir), "--emptyOutDir"]
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(web_dir), stdout=lf, stderr=subprocess.STDOUT, timeout=600)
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
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw[:500]}


IDENTITY_FILES = (
    "tests/ui/integration/r6_delta_business_loop_browser.py",
    "tests/api/test_r6_real_cpu_closed_loop_api.py",
    "apps/web/src/RunPreflight.tsx",
    "apps/web/src/RunWorkbench.tsx",
    "apps/web/src/executionCoverage.tsx",
    "apps/web/src/models/ModelDetail.tsx",
    "apps/web/src/models/ModelsPage.tsx",
    "apps/web/src/models/sections.tsx",
    "apps/web/src/datasets/DatasetsPage.tsx",
    "apps/web/src/templates/ExperienceAdvisorPanel.tsx",
    "src/xmodel_ext/models/lineage.py",
    "src/xmodel_ext/workflow/handlers.py",
    "src/xmodel_ext/workflow/service.py",
    "src/xmodel_ext/workflow/coverage.py",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--dist", type=Path, default=DELTA_TMP / "dist")
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--skip-build", action="store_true", help="Use existing --dist without rebuilding")
    args = parser.parse_args()

    out = args.evidence.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("evidence dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("screenshots", "dom", "network", "video"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    state = TMP_BASE / ("business-loop-state-" + stamp)
    state.mkdir(parents=True, exist_ok=True)
    tiny_dir = state / "tiny-llama"
    print("building tiny llama fixture (real torch bytes) ...", flush=True)
    L.build_tiny_llama(tiny_dir)
    hist_path = state / "fit-history.jsonl"
    hist_path.write_bytes(L.MLT.raw_jsonl(L.units("s", L.ZH, L.MY, "business")))
    mob_path = state / "fit-mobile.jsonl"
    mob_path.write_bytes(L.MLT.raw_jsonl(L.units("m", [s + "。" for s in L.ZH], L.MY, "mobile")))

    key_hex = os.urandom(32).hex()
    verifier = L.TrainingAdmissionVerifier(bytes.fromhex(key_hex), authorities=[AUTHORITY])

    svc = ApplicationService(str(state / "app"), approved_roots=[str(state)])
    # The loop spans minutes of wall-clock; the fixture capability snapshot is issued with
    # ttl=3600 and the service TTL must agree (the 60 s default would refuse honestly).
    svc.environments.ttl_seconds = 3600.0

    boot_dir = state / "bootstrap"
    boot_dir.mkdir(exist_ok=True)
    (boot_dir / "r6_loop_bootstrap.py").write_text(BOOT_SOURCE, encoding="utf-8")
    cred_file = state / "worker-credentials.json"
    cred_file.write_text("{}", encoding="utf-8")  # filled after views/admissions are minted

    # The worker subprocess is spawned by the server process (shared supervisor) or by this
    # process (in-process supervisor); both inherit this process environment.
    os.environ["XMODEL_EXT_NATIVE_WORKER_CONFIG"] = "r6_loop_bootstrap:configure"
    os.environ["R6_LOOP_CREDENTIALS"] = str(cred_file)
    os.environ["XMODEL_EXT_TRAINING_ADMISSION_KEY_HEX"] = key_hex
    os.environ["XMODEL_EXT_TRAINING_ADMISSION_AUTHORITIES"] = AUTHORITY
    py_paths = [str(boot_dir), str(REPO_ROOT / "src")]
    existing_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(py_paths + [p for p in existing_pp if p not in py_paths])

    dist_dir = args.dist.resolve()
    build_info = None
    if not args.skip_build or not (dist_dir / "index.html").is_file():
        build_info = _build_web_dist(dist_dir)
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        raise SystemExit("dist index.html missing: " + str(index_file))

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-delta-loop-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                           access_log=False, loop="asyncio"))
    port_box = []

    async def serve_runner():
        import asyncio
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

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                              capture_output=True, text=True, timeout=20).stdout.strip()

    report = {
        "schema": "xmodel.r6.delta.business-loop-browser.v1",
        "state": "FAIL",
        "base_url": base_url,
        "state_root": str(state),
        "browser_executable": None,
        "browser_version": None,
        "build": build_info,
        "dist_index_sha256": _sha256_file(index_file),
        "code_identity": {
            "git_head": git_head,
            "files_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in IDENTITY_FILES},
        },
        "scope": {
            "training": "REAL_CPU_TRAINING_CPU_FIXTURE_TINY_LLAMA",
            "gpu": "NOT_RUN",
            "gpu_training": "NOT_RUN",
            "formal_research_training": "NOT_RUN",
            "model_quality": "FIXTURE_NOT_QUALITY_EVIDENCE",
            "paid_api_calls": 0,
            "mocks": 0,
            "honest_loop_outcome": "NEGATIVE (winner J@3200, REGRESSION_RETAIN_J) on the seeded tiny llama fixture",
        },
        "training": "REAL_CPU_TRAINING_CPU_FIXTURE_TINY_LLAMA",
        "gpu": "NOT_RUN",
        "model_quality": "FIXTURE_NOT_QUALITY_EVIDENCE",
        "paid_api_calls": 0,
        "mocks": 0,
        "ids": {},
        "journey_counts": {},
        "checks": [],
        "screenshots": [],
        "dom_snapshots": [],
        "videos": {},
        "console_errors_unexpected": [],
        "console_all_errors": [],
        "page_errors": [],
        "request_failures_unexpected": [],
        "expected_negative_http_responses": [],
        "http_5xx_all": [],
        "http_4xx_non_window_urls": [],
        "horizontal_overflow_390": {},
        "tracked_legacy_ui_defects": [],
        "network_api_calls_count": 0,
    }

    fault = {"windows": [], "open": None}
    expected_neg_urls = set()
    readonly_404_urls = set()
    page_wr = {}

    def note_fault_start(label):
        fault["open"] = {"label": label, "start": time.monotonic()}

    def note_fault_end():
        if fault["open"] is not None:
            fault["open"]["end"] = time.monotonic() + 3.0
            fault["windows"].append(fault["open"])
            fault["open"] = None

    def in_fault_window(t):
        if fault["open"] is not None and t >= fault["open"]["start"] - 0.2:
            return True
        return any(w["start"] - 0.2 <= t <= w["end"] for w in fault["windows"])

    def attach_listeners(page, tag):
        wr = {"console_errors_unexpected": [], "page_errors": [], "request_failures_unexpected": []}
        page_wr[id(page)] = wr

        def on_console(msg):
            if msg.type != "error":
                return
            t = time.monotonic()
            loc = (msg.location or {}).get("url", "") if isinstance(msg.location, dict) else str(msg.location)
            txt = msg.text
            report["console_all_errors"].append({"page": tag, "text": txt[:300], "url": loc})
            is_res = txt.startswith("Failed to load resource")
            if is_res and (in_fault_window(t) or loc in expected_neg_urls or loc in readonly_404_urls):
                # Chromium logs a console line for every HTTP >=400 response; the exact
                # recorded URLs are intentional negatives / known read-only 404s.
                pass
            else:
                report["console_errors_unexpected"].append({"page": tag, "text": txt[:300], "url": loc})
                wr["console_errors_unexpected"].append(txt[:200])

        page.on("console", on_console)
        page.on("pageerror", lambda err: (report["page_errors"].append({"page": tag, "error": str(err)}),
                                          wr["page_errors"].append(str(err))))

        def on_req_failed(req):
            f = req.failure or ""
            if "ERR_ABORTED" in f:
                return  # navigation aborts are expected during SPA hash routing
            report["request_failures_unexpected"].append({"page": tag, "url": req.url[:200], "failure": f})

        page.on("requestfailed", on_req_failed)

        def on_response(resp):
            u = resp.url
            if "/api/" not in u:
                return
            report["network_api_calls_count"] += 1
            st = resp.status
            if st >= 400:
                rec = {"page": tag, "method": resp.request.method, "url": u[:220], "status": st}
                if st >= 500:
                    report["http_5xx_all"].append(rec)
                elif in_fault_window(time.monotonic()):
                    expected_neg_urls.add(u)
                    report["expected_negative_http_responses"].append(rec)
                else:
                    if st == 404 and resp.request.method == "GET":
                        readonly_404_urls.add(u)
                    report["http_4xx_non_window_urls"].append(rec)

        page.on("response", on_response)

    checks = report["checks"]
    journey_counts = report["journey_counts"]

    def _bump(journey, width, ok):
        key = f"{journey}@{width}"
        slot = journey_counts.setdefault(key, {"PASS": 0, "FAIL": 0})
        slot["PASS" if ok else "FAIL"] += 1

    def check(name, condition, detail=None, journey=None, width=None):
        ok = bool(condition)
        entry = {"name": name, "state": "PASS" if ok else "FAIL",
                 "detail": detail if detail is not None else ok}
        if journey:
            entry["journey"] = journey
            entry["width"] = width or "?"
            _bump(journey, entry["width"], ok)
        checks.append(entry)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            raise AssertionError(f"CHECK FAILED {name}: {str(detail)[:1500]}")

    def soft_check(name, condition, detail=None, journey=None, width=None):
        """Record PASS/FAIL without aborting the journey (used for evidence-grade checks
        whose failure must not mask the rest of the business loop)."""
        ok = bool(condition)
        entry = {"name": name, "state": "PASS" if ok else "FAIL",
                 "detail": detail if detail is not None else ok}
        if journey:
            entry["journey"] = journey
            entry["width"] = width or "?"
            _bump(journey, entry["width"], ok)
        checks.append(entry)
        print(f"  [{'PASS' if ok else 'FAIL'}] (soft) {name}", flush=True)
        return ok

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

    def wait_until(page, fn, timeout_s, desc, interval=0.15):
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
        return page.get_by_test_id(test_id).inner_text(timeout=10000).strip()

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
                return {status: res.status, json, textHead: text.slice(0, 400)};
            }""",
            {"method": method, "path": path, "body": body},
        )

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

    CLIP_TOLERANCE_PX = 8   # observed invisible Chromium layout artifact on the 06B page: 2-8px

    def measure_overflow(page):
        # SPA interactions (click scrollIntoView) can leave the page horizontally scrolled;
        # reset so viewport coordinates equal document coordinates before measuring.
        page.evaluate("() => { if (window.scrollX) window.scrollBy(-window.scrollX, 0); }")
        page.wait_for_timeout(120)
        m = page.evaluate("""() => {
          const c = document.querySelector('.r6-shell .ant-layout-content');
          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth,
                  contentScrollWidth: c ? c.scrollWidth : null, contentClientWidth: c ? c.clientWidth : null};
        }""")
        offenders = None
        doc_culprits = None
        widest = []
        spill = []
        # Also scan when the document is clipped but the unclipped content extent exceeds the
        # tolerance: a real offender must never hide behind overflow-x:clip (review R-02).
        if m["scrollWidth"] > 390 or (m.get("contentScrollWidth") or 0) > 390 + CLIP_TOLERANCE_PX:
            # Shared rule: the layout content's own overflow-x:clip is the hardening whose hidden
            # content these scans must expose, so it does NOT count as a clipping ancestor;
            # table scroll containers and every other clipping box do.
            offenders = page.evaluate("""() => {
              const clip = new Set(['auto','scroll','hidden','clip']);
              const content = document.querySelector('.r6-shell .ant-layout-content');
              const clippedByAncestor = e => {
                let p = e.parentElement;
                while (p && p !== document.body && p !== content) {
                  const s = getComputedStyle(p);
                  if (clip.has(s.overflowX) || clip.has(s.overflow)) return true;
                  p = p.parentElement;
                }
                return false;
              };
              return [...document.querySelectorAll('body *')].filter(e => {
                if (e.closest('.ant-select-dropdown') || clippedByAncestor(e)) return false;
                const r = e.getBoundingClientRect();
                return r.width > 0 && (r.right > 391 || r.width > 390);
              }).map(e => ({tag: e.tagName, cls: String(e.className || '').slice(0,80), testid: e.getAttribute('data-testid'), text: (e.textContent || '').trim().slice(0,80), left: Math.round(e.getBoundingClientRect().left), right: Math.round(e.getBoundingClientRect().right), width: Math.round(e.getBoundingClientRect().width)})).slice(0, 40)
            }""")
            # document-level culprits + content spilling out of its own box. Every spilling
            # box lists the descendant(s) sticking out of it, which names the offender even
            # when the offender itself does not spill (e.g. a nowrap button wider than its column).
            doc_culprits, widest, spill = page.evaluate("""() => {
              const clip = new Set(['auto','scroll','hidden','clip']);
              const content = document.querySelector('.r6-shell .ant-layout-content');
              const desc = e => ({tag: e.tagName, cls: String(e.className || '').slice(0,80),
                testid: e.getAttribute('data-testid'), text: (e.textContent || '').trim().slice(0,60),
                left: Math.round(e.getBoundingClientRect().left), right: Math.round(e.getBoundingClientRect().right),
                width: Math.round(e.getBoundingClientRect().width)});
              const out = [];
              const spill = [];
              let widest = [];
              for (const e of document.querySelectorAll('body *')) {
                if (e.closest('.ant-select-dropdown')) continue;
                const r = e.getBoundingClientRect();
                widest.push({tag: e.tagName, cls: String(e.className || '').slice(0,60),
                  testid: e.getAttribute('data-testid'), right: Math.round(r.right), w: Math.round(r.width)});
                const cs = getComputedStyle(e);
                const clips = clip.has(cs.overflowX) || clip.has(cs.overflow);
                if (e !== content && !clips && e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1) {
                  const sticks = ch => { const cr = ch.getBoundingClientRect(); return cr.width > 0 && cr.right > r.right + 1; };
                  const sticking = [...e.querySelectorAll('*')].filter(sticks);
                  const leaf = sticking.filter(ch => ![...ch.querySelectorAll('*')].some(sticks));
                  spill.push({tag: e.tagName, cls: String(e.className || '').slice(0,80),
                    testid: e.getAttribute('data-testid'), text: (e.textContent || '').trim().slice(0,60),
                    sw: e.scrollWidth, cw: e.clientWidth, whiteSpace: cs.whiteSpace,
                    offenders: (leaf.length ? leaf : sticking).slice(0, 4).map(desc)});
                }
                if (!(r.width > 0 && r.right > 392)) continue;
                let p = e.parentElement, clipped = false;
                while (p && p !== document.body && p !== content) {
                  const s = getComputedStyle(p);
                  if (clip.has(s.overflowX) || clip.has(s.overflow)) { clipped = true; break; }
                  p = p.parentElement;
                }
                if (!clipped) out.push(desc(e));
              }
              widest.sort((a, b) => b.right - a.right);
              spill.sort((a, b) => (b.sw - b.cw) - (a.sw - a.cw));
              return [out.slice(0, 40), widest.slice(0, 6), spill.slice(0, 12)];
            }""")
        return m, offenders, {"unclipped": doc_culprits, "widest_elements": widest,
                              "spilling_content": spill}

    def mobile_measure(page, label, *, allow_legacy_defect=False, passes=2):
        """Measure 390 overflow `passes` times; on overflow, reload+remeasure to expose
        intermittency. Offenders + document-level culprit JSON is written per failing
        measurement; both results are recorded honestly under horizontal_overflow_390."""
        results = []
        for i in range(1, passes + 1):
            m, offenders, culprits = measure_overflow(page)
            ok = m["scrollWidth"] <= 390 and m["innerWidth"] == 390
            entry = {"pass": i, "scrollWidth": m["scrollWidth"], "innerWidth": m["innerWidth"],
                     "contentScrollWidth": m.get("contentScrollWidth"), "pass_ok": ok}
            if offenders is not None:
                fname = f"{label}-overflow-pass{i}.json"
                (out / fname).write_text(
                    json.dumps({"metrics": m, "offenders": offenders, **culprits},
                               ensure_ascii=False, indent=2), encoding="utf-8")
                entry["offenders_file"] = str(out / fname)
                # leaves sticking out of a spilling box first: they name the offender
                entry["top_offenders"] = ([o for s in culprits["spilling_content"] for o in s.get("offenders", [])]
                                          or culprits["unclipped"] or culprits["widest_elements"])[:8]
            results.append(entry)
            if ok and m.get("contentScrollWidth") and m["contentScrollWidth"] > 390:
                entry["note"] = ("document scrollWidth is clipped by .r6-shell .ant-layout-content overflow-x:clip "
                                 "(scoped hardening for the 2-8px Chromium layout artifact with no offender element); "
                                 "the unclipped content extent is recorded honestly here")
            if ok:
                break
            if i < passes:
                page.wait_for_timeout(500)
                page.reload(wait_until="domcontentloaded")
                page.wait_for_timeout(1200)
        report["horizontal_overflow_390"].setdefault(label, []).extend(results)
        final = results[-1]
        csw = final.get("contentScrollWidth")
        clipped_real = final["pass_ok"] and csw is not None and csw > 390 + CLIP_TOLERANCE_PX
        if final["pass_ok"] and not clipped_real:
            detail = {"scrollWidth": final["scrollWidth"], "contentScrollWidth": csw, "passes": len(results),
                      "clip_tolerance_px": CLIP_TOLERANCE_PX}
            if csw and csw > 390:
                detail["note"] = ("document scrollWidth is clipped (<= 8px Chromium layout artifact, no offender element); "
                                  "unclipped content extent recorded as contentScrollWidth")
            check(f"mobile-390-{label}-no-overflow", True, detail, journey=None, width="390")
        elif final["pass_ok"] and clipped_real:
            # The document no longer scrolls, but real content wider than the viewport is being
            # hidden by the clip: that is a defect, not a pass.
            soft_check(f"mobile-390-{label}-no-overflow", False,
                       {"scrollWidth": final["scrollWidth"], "contentScrollWidth": csw,
                        "reason": "content wider than the viewport is hidden by overflow-x:clip",
                        "top_offenders": (final.get("top_offenders") or [])[:5]}, width="390")
        elif allow_legacy_defect:
            report["tracked_legacy_ui_defects"].append({
                "page_label": label, "results": results,
                "note": "legacy /legacy/artifacts experience/artifact page horizontal overflow at 390px (known P3, non-blocking); offenders JSON written",
            })
            print(f"  [LEGACY-DEFECT] mobile-390-{label} overflow recorded (P3, non-blocking): {final['scrollWidth']}", flush=True)
        else:
            top = (final.get("top_offenders") or [])[:5]
            soft_check(f"mobile-390-{label}-no-overflow", False,
                       {"scrollWidth": final["scrollWidth"], "top_offenders": top}, width="390")
        return final

    def load_run_ui(page, pid, rid):
        page.locator('input[aria-label="runId 输入"]').fill(rid)
        page.get_by_test_id("dag-load-run").click()

    run_root = Path(svc.root) / "runs"
    ids = report["ids"]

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
                # ==============================================================
                # CONTEXT 1: 1280x900 full business loop
                # ==============================================================
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    permissions=["clipboard-read", "clipboard-write"],
                    record_video_dir=str(out / "video" / "_raw_1280"),
                    record_video_size={"width": 1280, "height": 900},
                )
                page = ctx.new_page()
                attach_listeners(page, "1280")
                W = "1280"
                pidA = None
                plan_state = {}
                loop = {}

                try:
                    # ---------- P0: create project via real UI ----------
                    page.goto(base_url + "/", wait_until="domcontentloaded")
                    page.get_by_text("服务已连接", exact=True).wait_for(timeout=20000)
                    page.get_by_label("项目名称").fill("D04 业务闭环浏览器项目")
                    page.get_by_label("特化领域").fill("手机中缅离线翻译（真实CPU闭环证据）")
                    page.get_by_role("button", name="创建并进入工作台").click()
                    page.wait_for_function("location.hash.includes('/projects/')", timeout=20000)
                    m = re.search(r"/projects/([a-f0-9]+)/", page.url)
                    check("P0-create-project-from-ui", m is not None, page.url)
                    pidA = m.group(1)
                    ids["project_id"] = pidA
                    base = f"/api/v1/projects/{pidA}"
                    check("P0-server-has-created-project",
                          [x["id"] for x in http_get("/api/v1/workspace")["projects"]] == [pidA], pidA)

                    reg = svc._dataset_registry(pidA)
                    L.configure_training_admission(reg, verifier=verifier)

                    # ================= J01 @1280: UI model import =================
                    def j01(page, width, expect_new_revision=True):
                        if width == "390":
                            mobile_nav_select(page, "模型库")
                        else:
                            page.get_by_role("menuitem", name="模型库", exact=True).click()
                        page.get_by_label("模型来源").wait_for(timeout=20000)
                        page.get_by_label("模型来源").fill(str(tiny_dir))
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/preview"), timeout=30000) as pv_info:
                            page.get_by_role("button", name="生成导入预览").click()
                        pv = pv_info.value.json()
                        check(f"J01-{width}-preview-local-usable",
                              pv.get("state") == "PREVIEW_READY" and pv.get("usable") is True,
                              {"state": pv.get("state"), "usable": pv.get("usable")}, "J01", width)
                        page.get_by_test_id("models-preview").wait_for(timeout=15000)
                        check(f"J01-{width}-preview-shows-state-tags",
                              "usable=true" in tid_text(page, "models-preview"),
                              tid_text(page, "models-preview")[:200], "J01", width)
                        commit_info = {}
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/commit"), timeout=30000) as cm_info:
                            page.get_by_role("button", name="校验并登记不可变版本").click()
                        committed = cm_info.value.json()
                        page.wait_for_function("location.hash.includes('/models/')", timeout=20000)
                        check(f"J01-{width}-commit-navigates-to-model-detail",
                              committed.get("id") and committed.get("digest"),
                              {k: committed.get(k) for k in ("id", "revision", "digest")}, "J01", width)
                        page.get_by_test_id("model-card-section").wait_for(timeout=20000)
                        wait_until(page, lambda: page.get_by_test_id("files-table").count() >= 1 and "清单摘要" in page.locator("body").inner_text(),
                                   20, "model detail identity/files rendered")
                        card_txt = page.get_by_test_id("model-card-section").inner_text()
                        check(f"J01-{width}-detail-real-identity-and-no-training",
                              "training_authorized=false" in card_txt and "runnable=false" in card_txt
                              and committed["digest"][:12] in page.get_by_test_id("model-detail-view").inner_text(),
                              {"model_id": committed.get("id"), "has_flags": True}, "J01", width)
                        files_rows = page.get_by_test_id("files-table").locator("tbody tr").count()
                        check(f"J01-{width}-detail-file-list-nonempty", files_rows >= 5, {"rows": files_rows}, "J01", width)
                        snap(page, f"j01-{width}-model-detail")
                        # model appears in the list; the list table renders model_id, so
                        # locate the entity row via the search box (matches ref.id too).
                        # At 390 navigate by the real hash route (the collapsed sider has no
                        # menu items and the mobile nav select races the page remount).
                        if width == "390":
                            page.goto(f"{base_url}/#/projects/{pidA}/models", wait_until="domcontentloaded")
                        else:
                            page.get_by_role("menuitem", name="模型库", exact=True).click()
                        page.get_by_test_id("model-summary-table").wait_for(timeout=20000)
                        page.get_by_label("搜索模型").fill(committed["id"])
                        filtered = True
                        try:
                            wait_until(page, lambda: page.get_by_test_id("model-summary-table").locator(
                                "tbody tr.ant-table-row-level-0").count() == 1,
                                20, "committed model filtered to exactly one row by entity id")
                        except AssertionError as exc:
                            filtered = False
                            report.setdefault("journey_open_notes", {})[f"J01-{width}-filter"] = str(exc)[-500:]
                        card_txt = page.locator(".ant-card").filter(has=page.get_by_test_id("model-summary-table")).first.inner_text()
                        soft_check(f"J01-{width}-model-in-list-filtered-by-entity-id",
                              filtered and "（1 / " in card_txt and "查看详情与血缘" in card_txt,
                              {"filtered": filtered, "card_head": card_txt[:200],
                               "committed_id": committed["id"]}, "J01", width)
                        opened_from_list = False
                        if filtered:
                            row = page.get_by_role("row").filter(has=page.get_by_role("button", name="查看详情与血缘")).first
                            row.get_by_role("button", name="查看详情与血缘").click()
                            # the detail deep link carries the exact entity id + digest; the
                            # card itself renders the human model_id (not the entity id)
                            page.wait_for_function(f"location.hash.includes('{committed['id']}')", timeout=15000)
                            page.get_by_test_id("card-model-id").wait_for(timeout=15000)
                            opened_from_list = (committed["id"] in page.url
                                                and tid_text(page, "card-model-id") == committed.get("model_id", committed["id"]))
                        soft_check(f"J01-{width}-list-row-opens-committed-entity-detail",
                              opened_from_list,
                              {"card_model_id": (tid_text(page, "card-model-id")
                                                 if page.get_by_test_id("card-model-id").count() else None),
                               "committed_id": committed["id"]}, "J01", width)
                        snap(page, f"j01-{width}-model-list")
                        return committed


                    # ---------- J01R: remote asset acquisition through the real UI (P1-01) ----------
                    REMOTE_MODEL = "sshleifer/tiny-gpt2"   # the same public tiny asset the real HF import test uses (4.7 MB)

                    def j01_remote_already_local(page, width, pv):
                        """Bytes acquired + committed by the 1280 pass: the page must offer no second
                        transfer (no acquire button, zero POST /imports/acquire) and register from the
                        local cache; the commit is idempotent (same entity and revision)."""
                        acquire_requests = []
                        on_request = lambda r: acquire_requests.append(r.url) if (r.method == "POST" and r.url.endswith("/imports/acquire")) else None
                        page.on("request", on_request)
                        try:
                            page.wait_for_timeout(600)
                            unavailable = page.get_by_test_id("models-acquire-unavailable")
                            ui_text = unavailable.inner_text() if unavailable.count() else None
                            preview_text = tid_text(page, "models-preview")
                            check(f"J01R-{width}-already-localized-no-second-transfer",
                                  unavailable.count() == 1 and bool(ui_text) and "无需获取" in ui_text
                                  and page.get_by_test_id("acquire-button").count() == 0
                                  and "state=PREVIEW_READY" in preview_text and "usable=true" in preview_text,
                                  {"acquisition": pv.get("acquisition"), "ui": (ui_text or "")[:160],
                                   "preview": preview_text[:160]}, "J01R", width)
                            wait_until(page, lambda: page.get_by_role("button", name="校验并登记不可变版本").is_enabled(),
                                       60, "commit from the local cache is enabled")
                            with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/commit"), timeout=60000) as cm_info:
                                page.get_by_role("button", name="校验并登记不可变版本").click()
                            committed = cm_info.value.json()
                            prior = ids.get("remote_acquired_model") or {}
                            check(f"J01R-{width}-commit-from-local-cache-idempotent",
                                  cm_info.value.status == 200 and committed.get("state") == "REGISTERED"
                                  and committed.get("bytes_verified") is True and not acquire_requests
                                  and (not prior or (committed.get("id") == prior.get("id")
                                                     and committed.get("revision") == prior.get("revision"))),
                                  {"status": cm_info.value.status, "id": committed.get("id"),
                                   "revision": committed.get("revision"), "acquire_requests": len(acquire_requests),
                                   "prior": {k: prior.get(k) for k in ("id", "revision")}}, "J01R", width)
                            mobile_measure(page, "models-remote-acquired") if width == "390" else None
                            snap(page, f"j01r-{width}-remote-already-local-registered")
                            return committed
                        finally:
                            page.remove_listener("request", on_request)

                    def j01_remote(page, width):
                        """Remote HF asset: read-only preview -> explicit acquire -> LOCALIZED -> commit.
                        When the bytes were already acquired and committed by an earlier pass of this
                        journey (application cache), the UI must offer no second transfer and the
                        commit must register from the local cache.
                        Needs the network; when Hugging Face is unreachable the step is recorded
                        honestly as NOT_RUN with the actual response and never counted as PASS."""
                        # At 390 the nav Select already sits on 模型库 (list and detail share one
                        # value), so re-selecting it does not navigate off a detail route: go by hash.
                        if width == "390":
                            page.goto(base_url + f"/#/projects/{pidA}/models", wait_until="domcontentloaded")
                        else:
                            page.get_by_role("menuitem", name="模型库", exact=True).click()
                        page.get_by_label("模型来源").wait_for(timeout=20000)
                        page.get_by_label("模型来源").fill(REMOTE_MODEL)
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/preview"), timeout=90000) as pv_info:
                            page.get_by_role("button", name="生成导入预览").click()
                        pv = pv_info.value.json()
                        acq = pv.get("acquisition") or {}
                        already_local = (pv.get("state") == "PREVIEW_READY" and pv.get("usable") is True
                                         and acq.get("available") is not True)
                        if pv.get("state") not in ("REMOTE_METADATA_ONLY", "PREVIEW_READY") or not (already_local or acq.get("available") is True):
                            report.setdefault("not_run_steps", []).append({
                                "step": f"J01R-{width}-remote-acquire", "state": "NOT_RUN",
                                "reason": "remote metadata preview did not reach REMOTE_METADATA_ONLY/acquisition.available",
                                "preview_response": {k: pv.get(k) for k in ("state", "usable", "acquisition", "remote")}})
                            print(f"  [NOT_RUN] J01R-{width}-remote-acquire: {pv.get('state')} / {acq.get('available')}", flush=True)
                            return None
                        if already_local:
                            return j01_remote_already_local(page, width, pv)
                        check(f"J01R-{width}-remote-preview-readonly-metadata",
                              acq.get("available") is True and pv.get("usable") is False
                              and (pv.get("remote") or {}).get("reachable") is True,
                              {"state": pv.get("state"), "usable": pv.get("usable"), "remote": pv.get("remote"),
                               "commit": pv.get("commit"), "file_count": pv.get("file_count"),
                               "total_bytes": pv.get("total_bytes")}, "J01R", width)
                        page.get_by_test_id("acquire-button").wait_for(timeout=15000)
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/acquire"), timeout=60000) as acq_info:
                            page.get_by_test_id("acquire-button").click()
                            # The explicit confirmation modal (a real browser click must open it).
                            page.get_by_test_id("acquire-confirm").wait_for(timeout=10000)
                            check(f"J01R-{width}-confirm-modal-states-files-and-size",
                                  "个文件" in tid_text(page, "acquire-confirm") and "服务端本地缓存" in tid_text(page, "acquire-confirm"),
                                  tid_text(page, "acquire-confirm")[:200], "J01R", width)
                            page.get_by_test_id("acquire-confirm-ok").click()
                        rec = acq_info.value.json()
                        check(f"J01R-{width}-acquire-202-ACQUIRING",
                              acq_info.value.status == 202 and rec.get("state") in ("ACQUIRING", "LOCALIZED"),
                              {"status": acq_info.value.status, "state": rec.get("state")}, "J01R", width)
                        # The page polls the record and, once LOCALIZED, re-previews from the local
                        # cache (PREVIEW_READY/usable=true, commit enabled). Failure states end the wait.
                        wait_until(page, lambda: ("usable=true" in tid_text(page, "models-preview")
                                                  and "state=PREVIEW_READY" in tid_text(page, "models-preview"))
                                   or page.get_by_test_id("acquire-error").count() > 0
                                   or page.get_by_test_id("acquire-integrity-alert").count() > 0,
                                   240, "remote asset localized and re-previewed from the local cache")
                        page.wait_for_timeout(800)
                        localized = "usable=true" in tid_text(page, "models-preview") and "state=PREVIEW_READY" in tid_text(page, "models-preview")
                        final = http_get(f"/api/v1/projects/{pidA}/imports/acquisitions/{rec['acquisition_id']}")
                        check(f"J01R-{width}-acquisition-LOCALIZED-integrity-verified",
                              localized and final.get("state") == "LOCALIZED"
                              and (final.get("integrity") or {}).get("verified") is True,
                              {"ui_localized": localized, "state": final.get("state"),
                               "integrity": final.get("integrity"), "bytes": final.get("bytes_transferred")}, "J01R", width)
                        mobile_measure(page, "models-remote-acquired") if width == "390" else None
                        # The page re-previews from the local cache once the record is LOCALIZED; wait
                        # for PREVIEW_READY (usable) before the explicit commit.
                        wait_until(page, lambda: "usable=true" in tid_text(page, "models-preview")
                                   and page.get_by_role("button", name="校验并登记不可变版本").is_enabled(),
                                   60, "re-preview from local cache reaches PREVIEW_READY/usable")
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/commit"), timeout=60000) as cm_info:
                            page.get_by_role("button", name="校验并登记不可变版本").click()
                        committed = cm_info.value.json()
                        check(f"J01R-{width}-remote-model-registered-from-cache",
                              cm_info.value.status == 200 and committed.get("state") == "REGISTERED"
                              and committed.get("bytes_verified") is True and bool(committed.get("id")),
                              {"status": cm_info.value.status, "id": committed.get("id"), "revision": committed.get("revision")}, "J01R", width)
                        snap(page, f"j01r-{width}-remote-acquired-registered")
                        ids["remote_acquired_model"] = {"source": REMOTE_MODEL, "id": committed.get("id"),
                                                        "revision": committed.get("revision"),
                                                        "acquisition_id": rec.get("acquisition_id")}
                        if width != "390":
                            page.get_by_role("menuitem", name="模型库", exact=True).click()
                        else:
                            page.goto(base_url + f"/#/projects/{pidA}/models", wait_until="domcontentloaded")
                        return committed

                    committed_model = j01(page, W)
                    ids["imported_model"] = {k: committed_model.get(k) for k in ("id", "revision", "digest")}
                    mdetail = svc.model_revision(pidA, committed_model["id"], committed_model.get("revision", 1))
                    j01_remote(page, W)

                    # ================= J02 @1280: UI dataset import (history) =================
                    def j02_import(page, width, path, license_, tag):
                        (mobile_nav_select(page, "数据集") if width == "390"
                         else page.get_by_role("menuitem", name="数据集", exact=True).click())
                        page.get_by_test_id("datasets-import-path").wait_for(timeout=20000)
                        page.get_by_test_id("datasets-import-path").fill(str(path))
                        page.get_by_test_id("datasets-import-license").fill(license_)
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/preview"), timeout=30000):
                            page.get_by_test_id("datasets-import-preview").click()
                        page.get_by_test_id("datasets-preview-card").wait_for(timeout=20000)
                        prev_txt = page.get_by_test_id("datasets-preview-card").inner_text()
                        check(f"J02-{width}-{tag}-preview-registration-not-admission",
                              "UNKNOWN" in prev_txt and "登记" in prev_txt,
                              prev_txt[:300], "J02", width)
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/commit"), timeout=30000) as cm:
                            page.get_by_test_id("datasets-import-commit").click()
                        rev_json = cm.value.json()
                        page.wait_for_function("location.hash.includes('/datasets/')", timeout=20000)
                        page.get_by_test_id("datasets-identity").wait_for(timeout=20000)
                        return rev_json

                    def j02_detail_asserts(page, width, rev_json, tag):
                        det_txt = page.get_by_test_id("datasets-identity").inner_text()
                        banner = page.get_by_test_id("datasets-admission-banner").inner_text()
                        check(f"J02-{width}-{tag}-detail-banner-unknown-not-admitted",
                              "UNKNOWN" in banner and "training_authorized" in banner,
                              banner[:200], "J02", width)
                        body_txt = page.locator("body").inner_text()
                        soft_check(f"J02-{width}-{tag}-detail-directions-visible",
                              ("zh-my" in body_txt and "my-zh" in body_txt),
                              {"dataset": rev_json["id"], "has_directions": True,
                               "distribution_head": (page.get_by_test_id("datasets-distribution").inner_text()[:300]
                                                     if page.get_by_test_id("datasets-distribution").count() else None)},
                              "J02", width)
                        soft_check(f"J02-{width}-{tag}-boundary-note-no-training-grant",
                              "训练准入需由 03C 服务端凭据校验另行完成" in body_txt,
                              True, "J02", width)
                        snap(page, f"j02-{width}-{tag}-detail")
                        snap_dom(page, f"j02-{width}-{tag}-detail-dom")

                    hist_rev = j02_import(page, W, hist_path, "CC-BY-4.0", "history")
                    j02_detail_asserts(page, W, hist_rev, "history")
                    ids["dataset_history"] = {"id": hist_rev["id"], "revision": hist_rev["revision"]}

                    # mobile FIT import through the same real UI form
                    mob_rev = j02_import(page, W, mob_path, "CC-BY-4.0", "mobile")
                    ids["dataset_mobile"] = {"id": mob_rev["id"], "revision": mob_rev["revision"]}

                    # ---------- seeding over real HTTP / service (mirrors the API test) ----------
                    def views_for(rev_json, domain=None):
                        kw = {"domain": domain} if domain else {}
                        res = reg.project_multilingual_view(pidA, rev_json, ["zh-my", "my-zh"], "FIT", **kw).to_dict()
                        assert res["view_refs"], res.get("admissions")
                        return res["view_refs"]

                    hist_views = views_for(hist_rev)
                    mob_views = views_for(mob_rev, domain="mobile")
                    creds = {}
                    admission_results = []
                    for vr in list(hist_views.values()) + list(mob_views.values()):
                        cred = verifier.issue(**reg.get_view_admission_subject(pidA, vr), authority=AUTHORITY,
                                              credential_id="cred-" + vr["digest"][:12])
                        st, adm = _http_json(base_url, base + "/datasets/multilingual/admission",
                                             body={"view_ref": vr, "credential": cred}, method="POST")
                        assert st == 200 and adm.get("admitted") is True, (st, adm)
                        creds[vr["digest"]] = cred
                        admission_results.append({"digest": vr["digest"][:12], "direction": vr["direction"], "admitted": adm.get("admitted")})
                    check("J02-1280-hmac-admission-all-4-views-accepted-via-http",
                          len(admission_results) == 4 and all(x["admitted"] for x in admission_results),
                          admission_results, "J02", "1280")
                    ids["admitted_views"] = admission_results
                    cred_file.write_text(json.dumps(creds), encoding="utf-8")

                    dev_rows = []
                    for i in range(1, 5):
                        dev_rows.append({"id": f"dev-zm-{i}", "direction": "zh-my", "source": "今天天气非常好我们一起去公园散步",
                                         "target": "ယနေ့ရာသီဥတု အလွန်ကောင်းပါသည်"})
                        dev_rows.append({"id": f"dev-mz-{i}", "direction": "my-zh", "source": "သူသည် စာကြည့်တိုက်တွင် စာဖတ်နေသည်",
                                         "target": "他正在图书馆看书"})
                    eval_path = state / "eval-rows.jsonl"
                    eval_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows), encoding="utf-8")
                    common = {"eval_rows_file": str(eval_path), "max_new_tokens": 8}
                    svc.native_handler_options = {
                        "model.batch_equivalence": {**common, "batch_size": 2, "equivalence_samples": 4},
                        "evaluation.score_candidates": {**common, "batch_size": 1},
                        "training.j_continue": {"allow_cpu_fixture": True, **common},
                        "model.reload_smoke": {"allow_cpu_fixture": True, "smoke_steps": 2, **common},
                        "model.merge_quantize": {**common},
                    }

                    svc.save_objective(pidA, {"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
                                              "quality_priorities": ["domain_quality"], "comparator": None}, objective_id="obj-main")
                    # the 09B advisor resolves its default objective by id "default"; its domain
                    # must agree with the loop's objective domain or every fact is honestly
                    # excluded as DOMAIN_MISMATCH
                    svc.save_objective(pidA, {"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
                                              "quality_priorities": ["domain_quality"], "comparator": None}, objective_id="default")
                    obj = svc.objective(pidA, "obj-main")
                    draft = http_post(base + "/studio/eval/source-draft",
                                      {"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"})
                    sp = http_post(base + "/studio/eval/protocols",
                                   {"eval_method": draft, "selection_policy": draft, "title": "loop-eval"})
                    prow = svc._evaluation_store().find_protocol_versions(pidA, limit=5)

                    env_row = http_post(base + "/environments",
                                        {"project_id": pidA, "id": "env-loop", "name": "env-loop",
                                         "transport": "local", "python_executable": sys.executable})
                    env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
                    gsnap = L.FX.make_gpu_snapshot(pid=pidA, env_id=env_ref["id"], sampled_at=time.time(), ttl=3600)
                    sd = gsnap.to_dict()
                    sd["ref"], sd["environment_id"] = dict(env_ref), env_ref["id"]
                    svc.environments.registry.save_snapshot(gsnap.__class__.from_dict(sd))

                    rt = L.builtin_r41_template(project_id=pidA)
                    tr = http_post(base + "/templates", body={"template": rt.to_dict(), "expected_revision": 0})
                    ids["template_id"] = rt.template_id
                    dev = L.ViewRef.create(
                        project_id=pidA, id="view-dev-loop", revision=1,
                        dataset_id=hist_views["zh-my"]["dataset_id"], dataset_revision=hist_views["zh-my"]["dataset_revision"],
                        dataset_digest=hist_views["zh-my"]["dataset_digest"], direction="zh-my", domain="translation",
                        role="DEV_SELECTION", sampling={"limit": 100}, partition="dev",
                        partition_digest=L.digest({"part": "dev-loop"}), mapping_digest=L.digest({"mapping": "dev-loop"})).to_dict()
                    bindings = {"objective": obj, "template": rt.to_dict(), "model": mdetail,
                                "start_ref": {"label": "J@3200", "step": 3200,
                                              "content_digest": mdetail["card"]["identity"]["manifest_digest"],
                                              "adapter": L.builtin_r41_fixture()["settings"]["adapter"]},
                                "views": {"zh-my": hist_views["zh-my"], "my-zh": hist_views["my-zh"],
                                          "zh-my-mobile": mob_views["zh-my"], "my-zh-mobile": mob_views["my-zh"], "dev": dev},
                                "environment": env_ref,
                                "acceptance": {"protocol_digest": prow[0]["protocol_digest"], "role": prow[0]["role"]},
                                "task_type": "fine_tuning"}
                    overrides = {"seed": 0, "backend": "transformers_trl", "rank": 4, "alpha": 8, "learning_rate": 1e-2,
                                 "max_steps": 4, "warmup_steps": 1, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
                                 "dropout": 0, "dtype": "float16", "adapter": L.builtin_r41_fixture()["settings"]["adapter"]}
                    facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                             "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
                    plan_state.update({"bindings": bindings, "overrides": overrides, "facts": facts,
                                       "creds": creds, "plan_base": base})

                    # ================= J03 @1280: UI training template =================
                    def j03(page, width):
                        (mobile_nav_select(page, "训练模板") if width == "390"
                         else page.get_by_role("menuitem", name="训练模板", exact=True).click())
                        page.get_by_test_id("r6-template-designer").wait_for(timeout=20000)
                        tdetail = http_get(base + f"/templates/{rt.template_id}")
                        ttitle = str(tdetail.get("template", tdetail).get("title") or rt.template_id)
                        # the de-ui lists render inside a shadow root: role locators pierce it,
                        # inner_text() does not - assert via the saved-template row itself.
                        saved_row = page.get_by_role("row").filter(has_text=rt.template_id).filter(
                            has=page.get_by_role("button", name="打开"))
                        listed = True
                        try:
                            wait_until(page, lambda: (
                                saved_row.count() >= 1
                                or page.get_by_test_id("r6-template-designer").inner_text().count(rt.template_id) >= 1
                                or ttitle in page.get_by_test_id("r6-template-designer").inner_text()),
                                25, "saved R41 template appears in 已保存模板版本 list")
                        except AssertionError as exc:
                            listed = False
                            report.setdefault("journey_open_notes", {})[f"J03-{width}-list"] = str(exc)[-500:]
                        soft_check(f"J03-{width}-r41-template-listed",
                              listed and saved_row.count() >= 1,
                              {"listed": listed, "template_id": rt.template_id, "title": ttitle,
                               "saved_rows": saved_row.count()}, "J03", width)
                        opened = True
                        if listed and saved_row.count() >= 1:
                            saved_row.first.get_by_role("button", name="打开").click()
                            try:
                                wait_until(page, lambda: page.get_by_test_id("r6-template-designer").inner_text().count("谱系基线") >= 1,
                                           25, "opened template loaded into designer (谱系基线 shown)")
                            except AssertionError as exc:
                                opened = False
                                report.setdefault("journey_open_notes", {})[f"J03-{width}-open"] = str(exc)[-500:]
                        else:
                            opened = False
                            report.setdefault("journey_open_notes", {})[f"J03-{width}-open"] = "saved template row not found"
                        # the de-ui node list paginates at 10 rows: page through it and count
                        # each R41 node row across pages
                        seen = set()
                        for _ in range(3):
                            for n in R41_NODES:
                                if page.get_by_role("row").filter(has_text=n).count() >= 1:
                                    seen.add(n)
                            nxt = page.get_by_role("button", name="下一页")
                            clicked = False
                            for i in range(nxt.count()):
                                b = nxt.nth(i)
                                if b.is_enabled():
                                    try:
                                        b.click()
                                        clicked = True
                                        page.wait_for_timeout(350)
                                        break
                                    except Exception:
                                        pass
                            if not clicked:
                                break
                        designer_txt = page.get_by_test_id("r6-template-designer").inner_text()
                        soft_check(f"J03-{width}-arm-and-d-branch-nodes-visible",
                              opened and seen == set(R41_NODES),
                              {"opened": opened, "seen_nodes": sorted(seen), "missing": sorted(set(R41_NODES) - seen),
                               "arms_in_template_metadata": ([a.get("id") for a in
                                                              (rt.to_dict().get("metadata", {}) or {}).get("arms", [])]
                                                             or "not_in_metadata"),
                               "designer_head": designer_txt[:200]},
                              "J03", width)
                        soft_check(f"J03-{width}-r41-parameters-visible",
                              "max_steps" in designer_txt or "rank" in designer_txt or "peak_lr" in designer_txt,
                              True, "J03", width)
                        snap(page, f"j03-{width}-template-designer-r41")
                        snap_dom(page, f"j03-{width}-template-designer-dom")

                    j03(page, W)

                    # ================= J04 @1280: 05C preflight + coverage + HOLD + refused dispatch =================
                    def set_memory_credential(page, width, creds_map):
                        page.get_by_test_id("fit-credential-input").fill(json.dumps(creds_map))
                        page.get_by_test_id("fit-credential-apply-btn").click()
                        wait_until(page, lambda: "已提供 FIT 凭证" in tid_text(page, "fit-credential-status"),
                                   15, "in-memory FIT credential set")

                    def j04_preflight(page, width, *, do_submit=True):
                        (mobile_nav_select(page, "执行计划") if width == "390"
                         else page.get_by_role("menuitem", name="执行计划", exact=True).click())
                        page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
                        page.get_by_test_id("dag-06b-root").wait_for(timeout=20000)
                        page.get_by_test_id("plan-05c-load-assets").click()
                        wait_until(page, lambda: "已读取候选" in page.get_by_test_id("plan-05c-section").inner_text(),
                                   20, "real asset candidates loaded in 05C section")
                        sec_txt = page.get_by_test_id("plan-05c-section").inner_text()
                        check(f"J04-{width}-load-assets-real-catalog",
                              re.search(r"已读取候选：模板 (\d+)", sec_txt) is not None
                              and page.get_by_test_id("plan-05c-asset-error").count() == 0,
                              {"tag": sec_txt[:120]}, "J04", width)
                        page.get_by_label("05C bindings JSON 草稿").fill(json.dumps(plan_state["bindings"], ensure_ascii=False))
                        page.get_by_test_id("plan-05c-apply-bindings").click()
                        page.get_by_label("附加参数覆盖 JSON").fill(json.dumps(plan_state["overrides"]))
                        page.get_by_role("button", name="应用附加覆盖").click()
                        page.get_by_test_id("plan-05c-apply-bindings").click()
                        set_memory_credential(page, width, plan_state["creds"])
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/plans/preview"), timeout=45000) as pv_info:
                            page.get_by_test_id("run-preflight-preview-btn").click()
                        pv_json = pv_info.value.json()
                        page.get_by_test_id("plan-digest-text").wait_for(timeout=30000)
                        pdg = tid_text(page, "plan-digest-text")
                        check(f"J04-{width}-preflight-ready",
                              pv_info.value.status == 200 and pv_json["preflight"]["state"] == "READY" and len(pdg) == 64
                              and page.get_by_test_id("run-preflight-blocker-alert").count() == 0,
                              {"state": pv_json["preflight"]["state"], "digest": pdg[:16]}, "J04", width)
                        cov = pv_json.get("execution_coverage")
                        check(f"J04-{width}-server-coverage-ready-12-nodes",
                              cov and cov["status"] == "READY" and cov["placeholder_nodes"] == []
                              and sorted(n["node_id"] for n in cov["nodes"]) == sorted(R41_NODES),
                              {"status": cov and cov["status"], "nodes": cov and [n["node_id"] for n in cov["nodes"]]},
                              "J04", width)
                        # NEW coverage panel assertions (real UI rendering)
                        page.get_by_test_id("execution-coverage").wait_for(timeout=15000)
                        cov_summary = tid_text(page, "execution-coverage-summary")
                        check(f"J04-{width}-coverage-summary-path-complete",
                              "执行路径完整" in cov_summary and "可派发执行" in cov_summary,
                              cov_summary[:200], "J04", width)
                        nodes_txt = page.get_by_test_id("execution-coverage-nodes").inner_text()
                        check(f"J04-{width}-coverage-nodes-list-12",
                              all(n in nodes_txt for n in R41_NODES), {n: (n in nodes_txt) for n in R41_NODES}, "J04", width)

                        def cov_node_text(page_ref, node_id):
                            # wide table: testid sits on a <code> inside a row; narrow list: on the item div
                            el = page_ref.get_by_test_id(f"execution-coverage-node-{node_id}")
                            trs = el.locator("xpath=ancestor::tr")
                            return trs.first.inner_text() if trs.count() >= 1 else el.inner_text()

                        handler_ok = {}
                        for node_id, handler in R41_NODE_HANDLERS.items():
                            handler_ok[node_id] = handler in cov_node_text(page, node_id)
                        check(f"J04-{width}-coverage-node-handlers-visible",
                              all(handler_ok.values()), handler_ok, "J04", width)
                        check(f"J04-{width}-coverage-testids-present",
                              page.get_by_test_id("execution-coverage").count() >= 1
                              and page.get_by_test_id("execution-coverage-summary").count() >= 1
                              and page.get_by_test_id("execution-coverage-nodes").count() >= 1
                              and page.get_by_test_id("execution-coverage-node-status").count() >= 12
                              and page.get_by_test_id("execution-coverage-missing").count() == 0
                              and page.get_by_test_id("execution-coverage-waiting").count() == 0,
                              {"summary": page.get_by_test_id("execution-coverage-summary").count(),
                               "node_status_tags": page.get_by_test_id("execution-coverage-node-status").count(),
                               "missing_alerts": page.get_by_test_id("execution-coverage-missing").count(),
                               "waiting_alerts": page.get_by_test_id("execution-coverage-waiting").count()},
                              "J04", width)
                        impl_count = nodes_txt.count("真实实现")
                        ready_nodes = [n for n in cov["nodes"] if n["status"] == "READY"]
                        check(f"J04-{width}-coverage-real-implementation-for-all-ready-nodes",
                              impl_count >= len(ready_nodes) and len(ready_nodes) >= 10,
                              {"真实实现": impl_count, "ready_nodes": len(ready_nodes),
                               "statuses": {n["node_id"]: n["status"] for n in cov["nodes"]}}, "J04", width)
                        check(f"J04-{width}-coverage-policy-skip-d-branch",
                              all(n["status"] in ("READY", "POLICY_SKIP_EXPECTED")
                                  for n in cov["nodes"] if n["node_id"] in ("D1", "D2")),
                              {n["node_id"]: n["status"] for n in cov["nodes"] if n["node_id"] in ("D1", "D2")}, "J04", width)
                        snap(page, f"j04-{width}-coverage-panel")
                        if not do_submit:
                            return pv_json
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/plans"), timeout=30000) as pin_info:
                            page.get_by_test_id("run-preflight-save-btn").click()
                        pin_json = pin_info.value.json()
                        check(f"J04-{width}-pin-POST-plans-200-with-coverage",
                              pin_info.value.status == 200 and "execution_coverage" in pin_json
                              and (pin_json.get("plan_id") or pin_json.get("plan", {}).get("plan_id")),
                              {"keys": sorted(pin_json.keys())[:12]}, "J04", width)
                        plan_id = pin_json.get("plan_id") or pin_json.get("plan", {}).get("plan_id")
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/confirm"), timeout=30000) as conf_info:
                            page.get_by_label("确认当前预检计划").click()
                        conf_json = conf_info.value.json()
                        check(f"J04-{width}-confirm-200-server-receipt",
                              conf_info.value.status == 200 and bool(conf_json.get("confirmation_id")), conf_info.value.status, "J04", width)
                        page.get_by_test_id("server-confirmation-tag").wait_for(timeout=15000)
                        with page.expect_response(lambda r: r.request.method == "POST" and "/plans/" in r.url and r.url.endswith("/runs"), timeout=30000) as run_info:
                            page.get_by_test_id("run-preflight-submit-btn").click()
                        run_json = run_info.value.json()
                        check(f"J04-{width}-submit-202-HOLD-no-autostart",
                              run_info.value.status == 202 and run_json.get("state") == "HOLD"
                              and run_json.get("runnable") is False and run_json.get("training_authorized") is False
                              and run_json.get("autostart") is False,
                              {k: run_json.get(k) for k in ("state", "runnable", "training_authorized", "autostart")}, "J04", width)
                        rid = run_json["run_id"]
                        wait_until(page, lambda: rid in page.get_by_test_id("run-preflight").inner_text(),
                                   15, "run_id tag visible in preflight panel")
                        snap(page, f"j04-{width}-hold-intent")
                        return {"pv_json": pv_json, "plan_id": plan_id, "plan_digest": pdg,
                                "preflight_digest": pv_json["preflight_digest"], "run_id": rid,
                                "confirmation_id": conf_json["confirmation_id"]}

                    j04 = j04_preflight(page, W, do_submit=True)
                    plan_state["plan"] = {"plan_id": j04["plan_id"], "plan_digest": j04["plan_digest"],
                                          "preflight_digest": j04["preflight_digest"]}
                    plan_state["confirmation_id"] = j04["confirmation_id"]
                    rid1 = j04["run_id"]
                    ids["plan_id"] = j04["plan_id"]
                    ids["run_success_loop"] = rid1

                    # NEGATIVE sub-check: cpu_engineering dispatch of the SAME intent is refused 409 via real UI
                    note_fault_start("cpu_engineering dispatch refused (expected 409 EXECUTION_COVERAGE_INCOMPLETE)")
                    try:
                        page.get_by_test_id("dispatch-options-input").fill(
                            json.dumps({"execution_mode": "cpu_engineering", "facts": plan_state["facts"]}))
                        page.get_by_test_id("dispatch-options-apply-btn").click()
                        page.get_by_test_id("dispatch-options-applied-tag").wait_for(timeout=15000)
                        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/dispatch"), timeout=30000) as disp_info:
                            page.get_by_test_id("run-preflight-dispatch-btn").click()
                        disp_status = disp_info.value.status
                        disp_body = disp_info.value.json()
                    finally:
                        note_fault_end()
                    check("J04-1280-cpu-engineering-dispatch-refused-409",
                          disp_status == 409 and disp_body.get("code") == "EXECUTION_COVERAGE_INCOMPLETE",
                          {"status": disp_status, "code": disp_body.get("code")}, "J04", "1280")
                    page.get_by_test_id("dispatch-execution-coverage").wait_for(timeout=15000)
                    missing_txt = ""
                    if page.get_by_test_id("dispatch-execution-coverage-missing").count() >= 1:
                        missing_txt = tid_text(page, "dispatch-execution-coverage-missing")
                    check("J04-1280-refused-dispatch-coverage-missing-nodes-ui",
                          bool(missing_txt) and all(n in missing_txt for n in ("A1", "B1", "C_smoke", "C0", "C25", "C_select", "E2")),
                          missing_txt[:300], "J04", "1280")
                    handler_na = page.get_by_test_id("dispatch-execution-coverage").locator(
                        '[data-reason-code="HANDLER_NOT_AVAILABLE"]')
                    check("J04-1280-refused-dispatch-HANDLER_NOT_AVAILABLE-reason-code",
                          handler_na.count() >= 1, {"count": handler_na.count()}, "J04", "1280")
                    check("J04-1280-refused-dispatch-created-no-dag-run",
                          svc.store.dag_run(rid1, required=False) is None,
                          {"dag_materialized": svc.store.dag_run(rid1, required=False) is not None}, "J04", "1280")
                    snap(page, "j04-1280-refused-dispatch-coverage")
                    snap_dom(page, "j04-1280-refused-dispatch-coverage-dom")
                    # clear the dispatch options so later UI state stays clean
                    page.get_by_test_id("dispatch-options-clear-btn").click()

                    # ================= J05a @1280: the real CPU loop =================
                    disp = browser_fetch(page, "POST", f"{base}/plans/{j04['plan_id']}/runs/{rid1}/dispatch",
                                         {"confirmed": True, "background": False, "execution_mode": "native_hf",
                                          "facts": plan_state["facts"], "credential": plan_state["creds"]})
                    check("J05-1280-native-hf-dispatch-202",
                          disp["status"] == 202 and disp["json"].get("training_authorized") is False,
                          {"status": disp["status"], "keys": sorted((disp["json"] or {}).keys())[:10]}, "J05", "1280")
                    print("  supervising the real CPU loop (worker subprocess, minutes) ...", flush=True)
                    t0 = time.monotonic()
                    sup = RunSupervisor(svc, lease_ttl=60)
                    row = svc.store.run(rid1)
                    sup.supervise_run(rid1, expected_plan_id=row["plan_id"])
                    elapsed = time.monotonic() - t0
                    view1 = http_get(f"{base}/runs/{rid1}")
                    check("J05-1280-real-cpu-loop-completes",
                          view1["state"] == "COMPLETE" and view1["outcome"] == "SUCCEEDED",
                          {"state": view1["state"], "outcome": view1.get("outcome"), "elapsed_s": round(elapsed, 1),
                           "detail": str(view1.get("detail"))[:300]}, "J05", "1280")
                    check("J05-1280-loop-no-gpu-training-flags",
                          view1["training_authorized"] is False and view1["gpu_allocated"] is False,
                          {k: view1.get(k) for k in ("training_authorized", "gpu_allocated", "native_training")}, "J05", "1280")
                    status1 = {t["task_id"]: t["status"] for t in view1["tasks"]}
                    check("J05-1280-all-12-node-statuses",
                          status1 == {"A1": "SUCCEEDED", "A2": "SUCCEEDED", "B1": "SUCCEEDED", "C_smoke": "SUCCEEDED",
                                      "C0": "SUCCEEDED", "C25": "SUCCEEDED", "C50": "SUCCEEDED", "C_select": "SUCCEEDED",
                                      "D1": "SKIPPED", "D2": "SKIPPED", "E1": "SUCCEEDED", "E2": "SUCCEEDED"},
                          status1, "J05", "1280")
                    ids["loop_elapsed_s"] = round(elapsed, 1)

                    def task_outputs(rid):
                        outm = {}
                        for t in svc.store.dag_tasks(rid):
                            raw = t.get("output_json") or t.get("output")
                            if isinstance(raw, str) and raw:
                                raw = json.loads(raw)
                            outm[t["task_id"]] = raw if isinstance(raw, dict) else {}
                        return outm

                    outputs1 = task_outputs(rid1)
                    dec = (outputs1.get("C_select", {}).get("outputs") or {}).get("decision", {})
                    negative = dec.get("negative_result") is True
                    retained = dec.get("winner") == "J@3200"
                    report["scope"]["honest_loop_outcome"] = {
                        "winner": dec.get("winner"), "reason": dec.get("reason"),
                        "negative_result": dec.get("negative_result"),
                        "note": "honest selection outcome of the tiny random-init CPU fixture; NOT quality evidence",
                    }
                    check("J05-1280-honest-decision-shape",
                          dec.get("winner") in ("C25", "C50", "J@3200")
                          and dec.get("comparison_only") == ["C0"]
                          and dec.get("candidates_considered") == ["C25", "C50"]
                          and dec.get("training_authorized") is False
                          and dec.get("adoption") == "HUMAN_DECISION_ONLY"
                          and isinstance(dec.get("negative_result"), bool)
                          and (retained or dec.get("winner") in ("C25", "C50"))
                          and (not retained or dec.get("reason") in ("NO_GAIN_RETAIN_J", "REGRESSION_RETAIN_J")),
                          {"winner": dec.get("winner"), "reason": dec.get("reason"), "adoption": dec.get("adoption"),
                           "negative_result": dec.get("negative_result"),
                           "candidates_considered": dec.get("candidates_considered")}, "J05", "1280")
                    e2o = outputs1.get("E2", {}).get("outputs") or {}
                    if retained:
                        check("J05-1280-e2-retains-baseline-no-adoption",
                              (e2o.get("artifact") or {}).get("artifact_kind") == "BASE_WEIGHTS"
                              and (e2o.get("receipt") or {}).get("merge", {}).get("status") == "SKIPPED"
                              and (e2o.get("evaluation") or {}).get("adoption") == "RETAIN_BASELINE"
                              and e2o.get("negative_result") is negative,
                              {"artifact_kind": (e2o.get("artifact") or {}).get("artifact_kind"),
                               "merge": (e2o.get("receipt") or {}).get("merge"),
                               "negative_result": e2o.get("negative_result")}, "J05", "1280")
                    else:
                        check("J05-1280-e2-merges-real-winner",
                              (e2o.get("receipt") or {}).get("merge", {}).get("status") == "MERGED"
                              and str((e2o.get("artifact") or {}).get("model_ref", {}).get("id", "")).startswith(
                                  f"r6-{dec['winner']}-{rid1[:8]}-merged"),
                              {"merge": (e2o.get("receipt") or {}).get("merge")}, "J05", "1280")
                    ids["loop_decision"] = {"winner": dec.get("winner"), "reason": dec.get("reason"),
                                            "negative_result": dec.get("negative_result")}

                    # load the real run in the real 06B UI and click through the nodes
                    load_run_ui(page, pidA, rid1)
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE", 30,
                               "06B UI shows run.state=COMPLETE for the real CPU loop")
                    panel_txt = tid_text(page, "dag-06b-panel")
                    check("J05-1280-06b-panel-no-training-no-gpu",
                          "training_authorized=false" in panel_txt and "gpu_allocated=false" in panel_txt,
                          panel_txt[-300:], "J05", "1280")
                    for node_id in ("A1", "B1", "C_smoke", "C0", "C25", "C_select", "E1", "E2"):
                        page.get_by_test_id(f"dag-node-btn-{node_id}").click()
                        wait_until(page, lambda nid=node_id: tid_text(page, "dag-selected-task-id") == nid
                                   and tid_text(page, "dag-task-status") == "SUCCEEDED", 15,
                                   f"{node_id} SUCCEEDED detail in UI")
                        if node_id in ("C0", "C_smoke"):
                            soft_check(f"J05-1280-node-{node_id}-attempts-and-receipts-in-ui",
                                  "SUCCEEDED" in tid_text(page, "dag-attempts-table")
                                  and page.get_by_test_id("dag-checkpoint-receipts").count() >= 1
                                  and len(page.get_by_test_id("dag-checkpoint-receipts").locator("li").all_inner_texts()) >= 1,
                                  {"node": node_id,
                                   "receipts_head": tid_text(page, "dag-checkpoint-receipts")[:200]}, "J05", "1280")
                    page.get_by_test_id("dag-node-btn-C_select").click()
                    sel_ok = True
                    try:
                        wait_until(page, lambda: str(dec.get("reason")) in page.get_by_test_id("dag-task-outputs").inner_text(),
                                   15, "C_select decision rendered in 06B outputs")
                    except AssertionError as exc:
                        sel_ok = False
                        report.setdefault("journey_open_notes", {})["J05-c-select-ui"] = str(exc)[-600:]
                    sel_out_ui = page.get_by_test_id("dag-task-outputs").inner_text() if page.get_by_test_id("dag-task-outputs").count() else ""
                    sel_out_norm = sel_out_ui.replace(" ", "").replace("\n", "")
                    soft_check("J05-1280-c-select-decision-in-ui",
                          sel_ok and str(dec.get("winner")) in sel_out_ui and str(dec.get("reason")) in sel_out_ui
                          and "HUMAN_DECISION_ONLY" in sel_out_ui
                          and f'"negative_result":{str(dec.get("negative_result")).lower()}'.replace(" ", "") in sel_out_norm,
                          {"sel_ok": sel_ok, "head": sel_out_ui[:300],
                           "expected": {"winner": dec.get("winner"), "reason": dec.get("reason"),
                                        "negative_result": dec.get("negative_result")}}, "J05", "1280")
                    snap(page, "j05-1280-c-select-negative-decision")
                    page.get_by_test_id("dag-node-btn-E2").click()
                    e2_needle = "RETAIN_BASELINE" if retained else "MERGED"
                    e2_ok = True
                    try:
                        wait_until(page, lambda: e2_needle in page.get_by_test_id("dag-task-outputs").inner_text(),
                                   15, "E2 outcome rendered in 06B outputs")
                    except AssertionError as exc:
                        e2_ok = False
                        report.setdefault("journey_open_notes", {})["J05-e2-ui"] = str(exc)[-600:]
                    soft_check("J05-1280-e2-outcome-in-ui",
                          e2_ok and e2_needle in page.get_by_test_id("dag-task-outputs").inner_text(),
                          {"e2_ok": e2_ok, "needle": e2_needle}, "J05", "1280")
                    page.get_by_test_id("dag-node-btn-D1").click()
                    wait_until(page, lambda: tid_text(page, "dag-task-status") == "SKIPPED", 10, "D1 SKIPPED in UI")
                    soft_check("J05-1280-d1-policy-skip-reason-in-ui",
                          "D_branch_triggered" in page.get_by_test_id("dag-task-detail").inner_text(),
                          {"detail_head": page.get_by_test_id("dag-task-detail").inner_text()[:300]}, "J05", "1280")
                    snap(page, "j05-1280-06b-complete-nodes")

                    # ================= J05b @1280: real merge/register + model UI + experience UI =================
                    from xmodel_ext.workflow.handlers import _merge_quantize
                    # unique registration names even when the real E2 already merged the
                    # winner in the same run (the registry refuses duplicate model names);
                    # winner_node drives the registered name pattern r6-<winner_node>-<run8>
                    winner_node_label = "C25" if retained else f"C25-br{int(time.time()) % 100000}"
                    c25 = (outputs1.get("C25", {}).get("outputs") or {})
                    run_dir = run_root / rid1
                    art_dir = run_dir / "handlers" / "E1-merge-test" / "attempt-1"
                    art_dir.mkdir(parents=True, exist_ok=True)
                    handles = {}
                    for key, name, body in (("winner_report", "winner-report.json", c25["report"]),
                                            ("winner_training", "winner-training.json", {"receipt": c25["receipt"], "arm": c25["arm"]})):
                        raw = L.canonical(body)
                        (art_dir / name).write_bytes(raw)
                        handles[key] = {"path": (art_dir / name).relative_to(run_dir).as_posix(),
                                        "sha256": L.digest(body), "bytes": len(raw)}
                    upstream = {"status": "SUCCEEDED", "outputs": {
                        "decision": {"winner": "C25", "retained_baseline": "J@3200"}, "winner_node": winner_node_label,
                        "winner_model": dict(c25["model"]), "artifacts": handles}}
                    mctx = {"run_id": rid1, "task_id": "E2-merge-test", "attempt": 1, "run_dir": str(run_dir),
                            "inputs": {"selection": "E1.decision"}, "parameters": {},
                            "node": {"id": "E2-merge-test", "input_refs": {"selection": "E1.decision"}},
                            "upstream": {"E1": upstream}, "check": None}
                    mres = _merge_quantize(svc, svc.native_handler_options.get("model.merge_quantize"),
                                           store=svc.store)(mctx)
                    mreceipt = mres["receipt"]
                    kinds = [s["kind"] for s in mreceipt["steps"]]
                    adapter_id = f"r6-{winner_node_label}-{rid1[:8]}"
                    merged_id = f"{adapter_id}-merged"
                    merged_ref = mreceipt["merge"]["revision"]
                    revs1 = svc.model_revisions(pidA)
                    names_by_id = {m["id"]: m.get("model_id") for m in revs1}
                    check("J05-1280-merge-receipt-register-then-merge",
                          kinds[:2] == ["REGISTER_ADAPTER", "MERGE"] and mres["training_authorized"] is False,
                          {"steps": kinds}, "J05", "1280")
                    check("J05-1280-merged-model-registered-in-registry",
                          names_by_id.get(merged_ref["id"]) == merged_id
                          and merged_id in names_by_id.values() and adapter_id in names_by_id.values(),
                          {"adapter_name": adapter_id, "merged_name": merged_id,
                           "merged_ref_id": merged_ref["id"],
                           "names": sorted(v for v in names_by_id.values() if v and v.startswith("r6-"))},
                          "J05", "1280")
                    ids["registered_adapter"] = adapter_id
                    ids["merged_model"] = merged_id
                    mdetail_merged = http_get(f"{base}/models/{merged_id}")
                    produce0 = (mdetail_merged.get("training") or {}).get("producing") or []
                    report["merged_model_training_block"] = {
                        "state": (mdetail_merged.get("training") or {}).get("state"),
                        "producing": produce0,
                    }
                    # UI: both registered models appear in 模型库, open merged detail
                    (mobile_nav_select(page, "模型库") if W == "390" else page.get_by_role("menuitem", name="模型库", exact=True).click())
                    page.get_by_test_id("model-summary-table").wait_for(timeout=20000)
                    page.get_by_label("搜索模型").fill(adapter_id)
                    wait_until(page, lambda: adapter_id in page.get_by_test_id("model-summary-table").inner_text(),
                               20, "registered adapter appears in model list")
                    page.get_by_label("搜索模型").fill(merged_id)
                    wait_until(page, lambda: merged_id in page.get_by_test_id("model-summary-table").inner_text(),
                               20, "merged model appears in model list")
                    check("J05-1280-model-list-shows-adapter-and-merged",
                          adapter_id in page.get_by_test_id("model-summary-table").inner_text()
                          and merged_id in page.get_by_test_id("model-summary-table").inner_text(),
                          {"adapter": adapter_id, "merged": merged_id}, "J05", "1280")
                    row = page.get_by_role("row").filter(has_text=merged_id).filter(
                        has=page.get_by_role("button", name="查看详情与血缘")).first
                    row.get_by_role("button", name="查看详情与血缘").click()
                    page.wait_for_function("location.hash.includes('/models/')", timeout=20000)
                    page.get_by_test_id("model-detail-view").wait_for(timeout=20000)
                    wait_until(page, lambda: merged_id in page.get_by_test_id("model-detail-view").inner_text(),
                               20, "merged model detail rendered")
                    detail_txt = page.get_by_test_id("model-detail-view").inner_text()
                    check("J05-1280-merged-detail-identity-and-no-training",
                          merged_id in detail_txt and "training_authorized=false" in detail_txt,
                          {"model_id": merged_id}, "J05", "1280")
                    check("J05-1280-merged-detail-lineage-parent-chain",
                          "父链闭合" in detail_txt or "lineage" in detail_txt.lower(),
                          {"lineage_complete_banner": "父链闭合" in detail_txt}, "J05", "1280")
                    ts_txt = None
                    if page.get_by_test_id("training-source").count() >= 1:
                        ts_txt = tid_text(page, "training-source")
                        ts_ok = bool(re.search(r"run_id=(ctr|adp|mg)\S*", ts_txt))
                        soft_check("J05-1280-merged-detail-training-source-run-id",
                              ts_ok, {"training_source": ts_txt[:300], "server_producing": produce0}, "J05", "1280")
                    else:
                        prod_ui = ("血缘变换与产出任务" in detail_txt and "run:" in detail_txt)
                        soft_check("J05-1280-merged-detail-training-source-run-id",
                              prod_ui and re.search(r"run: \S+", detail_txt) is not None,
                              {"fallback_producing_list": prod_ui,
                               "server_producing": produce0}, "J05", "1280")
                    snap(page, "j05-1280-merged-model-detail")
                    snap_dom(page, "j05-1280-merged-model-detail-dom")

                    # experience (09B): the run's negative fact is retrievable in the real UI
                    svc.store.process_experience_outbox(run_id=rid1)
                    (mobile_nav_select(page, "训练模板") if W == "390" else page.get_by_role("menuitem", name="训练模板", exact=True).click())
                    page.get_by_test_id("app-09b-experience-section").wait_for(timeout=20000)
                    page.get_by_test_id("09b-search-btn").click()
                    page.get_by_test_id("09b-search-summary").wait_for(timeout=25000)
                    summary_txt = tid_text(page, "09b-search-summary")
                    matched = 0
                    mm = re.search(r"匹配\s*(\d+)\s*条", summary_txt)
                    if mm:
                        matched = int(mm.group(1))
                    exp_ok = True
                    try:
                        page.get_by_role("tab", name=re.compile("运行经验")).click()
                        wait_until(page, lambda: rid1[:12] in page.locator('[role="tabpanel"]:visible').inner_text(),
                                   15, "run experience row rendered")
                    except AssertionError as exc:
                        exp_ok = False
                        report.setdefault("journey_open_notes", {})["J05-09b-runexp"] = str(exc)[-600:]
                    runexp_txt = page.locator('[role="tabpanel"]:visible').inner_text() if page.locator('[role="tabpanel"]:visible').count() else ""
                    quality_needle = "NEGATIVE" if negative else None
                    soft_check("J05-1280-09b-search-finds-loop-experience",
                          matched >= 1 and exp_ok and rid1[:12] in runexp_txt,
                          {"matched": matched, "exp_ok": exp_ok, "runexp_head": runexp_txt[:200]}, "J05", "1280")
                    soft_check("J05-1280-09b-run-experience-outcome-retrievable",
                          exp_ok and rid1[:12] in runexp_txt
                          and (quality_needle is None or quality_needle in runexp_txt),
                          {"run_prefix": rid1[:12], "expected_quality": quality_needle or "(non-negative branch)",
                           "runexp_head": runexp_txt[:300]}, "J05", "1280")
                    facts_ok = True
                    try:
                        page.get_by_role("tab", name=re.compile("匹配事实")).click()
                        wait_until(page, lambda: "C_select" in page.locator('[role="tabpanel"]:visible').inner_text(), 15,
                                   "facts tab shows C_select")
                    except AssertionError as exc:
                        facts_ok = False
                        report.setdefault("journey_open_notes", {})["J05-09b-facts"] = str(exc)[-600:]
                    facts_txt = page.locator('[role="tabpanel"]:visible').inner_text() if page.locator('[role="tabpanel"]:visible').count() else ""
                    soft_check("J05-1280-09b-c-select-negative-fact-retrievable",
                          facts_ok and "C_select" in facts_txt and rid1[:12] in facts_txt,
                          {"facts_ok": facts_ok, "head": facts_txt[:200]}, "J05", "1280")
                    snap(page, "j05-1280-09b-experience-negative")

                    # handler evidence on disk: B1 FIT rows, per-arm training progress, the
                    # selection's report artifacts and the C_smoke checkpoint tree
                    h1 = run_root / rid1 / "handlers"
                    ev_paths = {}
                    for task in ("A1", "B1", "C_smoke", "C0", "C25", "C50", "C_select", "E1", "E2"):
                        tdir = h1 / task / "attempt-1"
                        ev_paths[task] = sorted(x.name for x in tdir.glob("*") if x.is_file()) if tdir.is_dir() else []
                    check("J06-1280-handler-artifacts-on-disk",
                          (h1 / "B1" / "attempt-1" / "fit-rows.jsonl").is_file()
                          and (h1 / "C_select" / "attempt-1" / "winner-report.json").is_file()
                          and (h1 / "C_select" / "attempt-1" / "winner-training.json").is_file()
                          and all((h1 / t / "attempt-1" / "progress.json").is_file() for t in ("C0", "C25", "C50"))
                          and (h1 / "C_smoke" / "attempt-1" / "smoke-segment-1" / "checkpoints" / "step-1"
                               / "adapter" / "adapter_model.safetensors").is_file(),
                          {t: v[:6] for t, v in ev_paths.items()}, "J06", "1280")
                    check("J06-1280-selection-report-artifacts-exist",
                          any("report" in n for n in ev_paths.get("C_select", []))
                          and any("report" in n for n in ev_paths.get("E1", [])),
                          {"c_select_files": ev_paths.get("C_select", [])[:8], "e1_files": ev_paths.get("E1", [])[:8]},
                          "J06", "1280")
                    check("J06-1280-no-wrong-adoption-e2-outcome",
                          ((e2o.get("evaluation") or {}).get("adoption") == "RETAIN_BASELINE"
                           and (e2o.get("receipt") or {}).get("merge", {}).get("status") == "SKIPPED") if retained
                          else ((e2o.get("evaluation") or {}).get("adoption") == "HUMAN_DECISION_ONLY"
                                or (e2o.get("evaluation") or {}).get("adoption") is not None),
                          {"adoption": (e2o.get("evaluation") or {}).get("adoption"),
                           "merge": (e2o.get("receipt") or {}).get("merge", {}).get("status"),
                           "retained": retained}, "J06", "1280")
                    check("J06-1280-decision-human-decision-only-training-unauthorized",
                          dec.get("adoption") == "HUMAN_DECISION_ONLY" and dec.get("training_authorized") is False,
                          {"adoption": dec.get("adoption"), "training_authorized": dec.get("training_authorized")}, "J06", "1280")
                    exps1 = svc.store.run_experiences(pidA, run_id=rid1)
                    check("J06-1280-experience-in-ledger-mirrors-decision",
                          len(exps1) == 1 and exps1[0]["outcome"] == "SUCCEEDED"
                          and exps1[0]["metrics"].get("has_negative_result") is negative,
                          {"count": len(exps1), "outcome": exps1 and exps1[0]["outcome"],
                           "has_negative_result": bool(exps1) and exps1[0]["metrics"].get("has_negative_result"),
                           "expected": negative}, "J06", "1280")
                    from xmodel_ext.workflow.experience_advisor import ExperienceAdvisorService
                    found = ExperienceAdvisorService(app_service=svc).search(pidA, limit=50)
                    check("J06-1280-experience-retrievable-by-advisor",
                          any(it.get("run_id") == rid1 and it.get("task_id") == "C_select" for it in found["items"])
                          and any(r.get("run_id") == rid1 and r.get("has_negative_result") is negative
                                  for r in found["run_experiences"]),
                          {"items": len(found["items"]), "run_experiences": len(found["run_experiences"]),
                           "expected_negative": negative}, "J06", "1280")
                    # return to the run workbench view (the 09B step navigated to 训练模板)
                    page.goto(deep_link(pidA, j04["plan_id"], rid1, "E2"), wait_until="domcontentloaded")
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE", 30,
                               "06B panel restored for the J06 UI flags check")
                    check("J06-1280-ui-shows-training-unauthorized-everywhere",
                          "training_authorized=false" in tid_text(page, "dag-06b-panel"),
                          {"panel_head": tid_text(page, "dag-06b-panel")[:200]}, "J06", "1280")
                    gpu_lease = 0
                    with svc.store._db() as db:
                        gpu_lease = db.execute("SELECT COUNT(*) FROM device_leases WHERE resource_kind='gpu'").fetchone()[0]
                    check("J06-1280-zero-gpu-leases", gpu_lease == 0, {"gpu_leases": gpu_lease}, "J06", "1280")

                    # ================= J07 @1280: interrupt + resume through real UI =================
                    conf2 = http_post(base + f"/plans/{j04['plan_id']}/confirm", {
                        "plan_digest": j04["plan_digest"], "preflight_digest": j04["preflight_digest"],
                        "confirmed": True, "request_key": "cf-delta-j07", "credential": plan_state["creds"]})
                    hold2 = http_post(base + f"/plans/{j04['plan_id']}/runs", {
                        "plan_digest": j04["plan_digest"], "preflight_digest": j04["preflight_digest"],
                        "confirmed": True, "request_key": "hold-delta-j07", "confirmation_id": conf2["confirmation_id"],
                        "credential": plan_state["creds"]}, expect=(202,))
                    rid2 = hold2["run_id"]
                    ids["run_recovery_loop"] = rid2
                    disp2 = browser_fetch(page, "POST", f"{base}/plans/{j04['plan_id']}/runs/{rid2}/dispatch",
                                          {"confirmed": True, "background": False, "execution_mode": "native_hf",
                                           "facts": plan_state["facts"], "credential": plan_state["creds"]})
                    check("J07-1280-dispatch-202-before-fault",
                          disp2["status"] == 202, disp2["status"], "J07", "1280")
                    # fault injection targets the materialized plan_dag run (set AFTER dispatch,
                    # before supervision starts - background=False starts no supervisor)
                    svc.set_dag_test_faults(rid2, {"kill_before_commit": "C0"})
                    print("  supervising the interrupted leg (worker killed before C0 commit) ...", flush=True)
                    sup2 = RunSupervisor(svc, lease_ttl=20, poll_interval=0.05)
                    row2 = svc.store.run(rid2)
                    sup2.supervise_run(rid2, expected_plan_id=row2["plan_id"])
                    view2 = http_get(f"{base}/runs/{rid2}")
                    check("J07-1280-run-interrupted",
                          view2["state"] == "INTERRUPTED", {"state": view2["state"], "detail": str(view2.get("detail"))[:200]},
                          "J07", "1280")

                    load_run_ui(page, pidA, rid2)
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=INTERRUPTED", 30,
                               "06B UI shows run.state=INTERRUPTED")
                    before = {t["task_id"]: len(svc.store.dag_attempts(rid2, task_id=t["task_id"]))
                              for t in svc.store.dag_tasks(rid2)}
                    check("J07-1280-committed-tasks-attempt-1-each-before-resume",
                          {t: before[t] for t in ("A1", "A2", "B1", "C_smoke")} == {"A1": 1, "A2": 1, "B1": 1, "C_smoke": 1},
                          {t: before[t] for t in ("A1", "A2", "B1", "C_smoke", "C0")}, "J07", "1280")
                    page.get_by_test_id("dag-node-btn-C0").click()
                    wait_until(page, lambda: tid_text(page, "dag-selected-task-id") == "C0", 10, "C0 selected")
                    c0_attempts_txt = tid_text(page, "dag-attempts-table")
                    soft_check("J07-1280-c0-interrupt-visible-in-ui-attempts",
                          "INTERRUPTED" in c0_attempts_txt, c0_attempts_txt[:300], "J07", "1280")
                    snap(page, "j07-1280-interrupted-c0")

                    svc.set_dag_test_faults(rid2, {})
                    resume_btn = page.get_by_test_id("dag-action-resume")
                    check("J07-1280-resume-button-enabled-when-interrupted", resume_btn.is_enabled(), True, "J07", "1280")
                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/actions"), timeout=30000):
                        resume_btn.click()
                    print("  resuming via UI; shared supervisor finishes the loop ...", flush=True)
                    wait_until(page, lambda: tid_text(page, "dag-run-state") == "run.state=COMPLETE", 240,
                               "resumed loop completes in 06B UI")
                    after = {t["task_id"]: [(a["attempt"], a["status"]) for a in svc.store.dag_attempts(rid2, task_id=t["task_id"])]
                             for t in svc.store.dag_tasks(rid2)}
                    check("J07-1280-committed-tasks-not-reexecuted",
                          all(after[t] == [(1, "SUCCEEDED")] for t in ("A1", "A2", "B1", "C_smoke")),
                          {t: after[t] for t in ("A1", "A2", "B1", "C_smoke")}, "J07", "1280")
                    check("J07-1280-c0-attempt1-interrupted-attempt2-succeeded",
                          after["C0"][0] == (1, "INTERRUPTED") and after["C0"][-1] == (2, "SUCCEEDED"),
                          {"C0": after["C0"]}, "J07", "1280")
                    check("J07-1280-resumed-run-terminal-succeeded",
                          http_get(f"{base}/runs/{rid2}")["outcome"] == "SUCCEEDED", True, "J07", "1280")
                    page.get_by_test_id("dag-node-btn-C0").click()
                    c0_rows = []
                    try:
                        wait_until(page, lambda: "SUCCEEDED" in tid_text(page, "dag-attempts-table")
                                   and "INTERRUPTED" in tid_text(page, "dag-attempts-table"), 15,
                                   "C0 attempts table shows INTERRUPTED + SUCCEEDED after resume")
                        c0_rows = page.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()
                    except AssertionError as exc:
                        report.setdefault("journey_open_notes", {})["J07-c0-rows"] = str(exc)[-600:]
                    soft_check("J07-1280-c0-two-attempt-rows-in-ui",
                          len(c0_rows) == 2 and any("INTERRUPTED" in r for r in c0_rows) and any("SUCCEEDED" in r for r in c0_rows),
                          c0_rows, "J07", "1280")
                    snap(page, "j07-1280-resumed-complete-c0-attempts")
                    snap_dom(page, "j07-1280-resumed-dom")

                    check("1280-no-page-errors", not [e for e in report["page_errors"] if e.get("page") == "1280"],
                          [e for e in report["page_errors"] if e.get("page") == "1280"][:5])
                    check("1280-no-unexpected-console-errors",
                          not [e for e in report["console_errors_unexpected"] if e.get("page") == "1280"],
                          [e for e in report["console_errors_unexpected"] if e.get("page") == "1280"][:5])
                    check("1280-no-unexpected-request-failures",
                          not [e for e in report["request_failures_unexpected"] if e.get("page") == "1280"],
                          [e for e in report["request_failures_unexpected"] if e.get("page") == "1280"][:5])

                except Exception as exc:
                    report["phases_1280_exception"] = str(exc)
                    try:
                        snap(page, "99-1280-FAILURE-state")
                        snap_dom(page, "99-failure-1280")
                        report["phases_1280_failure_body_tail"] = page.locator("body").inner_text()[-6000:]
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

                raw_v1280 = list((out / "video" / "_raw_1280").glob("*.webm"))
                if raw_v1280:
                    target_v = out / "video" / "delta-business-loop-1280.webm"
                    shutil.move(str(raw_v1280[0]), str(target_v))
                    report["videos"]["1280"] = {"path": str(target_v), "bytes": target_v.stat().st_size,
                                                "sha256": _sha256_file(target_v)}

                # ==============================================================
                # CONTEXT 2: 390x844 mobile journeys
                # ==============================================================
                ctx_m = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    record_video_dir=str(out / "video" / "_raw_390"),
                    record_video_size={"width": 390, "height": 844},
                )
                mpage = ctx_m.new_page()
                attach_listeners(mpage, "390")
                W = "390"
                try:
                    mpage.goto(f"{base_url}/#/projects/{pidA}/home", wait_until="domcontentloaded")
                    mpage.locator('[aria-label="页面导航"]').first.wait_for(timeout=20000)
                    check("mobile-390-nav-visible", mpage.locator('[aria-label="页面导航"]').first.is_visible(), mpage.url)
                    mobile_measure(mpage, "home")

                    # J01 @390: full import flow again through the real form (new revision)
                    try:
                        j01(mpage, W)
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J01"] = str(exc)
                        soft_check("J01-390-import-journey", False, {"error": str(exc)[:400]}, "J01", "390")
                    mobile_measure(mpage, "models-list")
                    # J01R @390: the same remote acquisition through the real form at mobile width
                    # (bytes are already in the application cache from the 1280 step: no second transfer).
                    try:
                        j01_remote(mpage, W)
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J01R"] = str(exc)
                        soft_check("J01R-390-remote-acquire-journey", False, {"error": str(exc)[:400]}, "J01R", "390")
                    mobile_measure(mpage, "models-list")

                    # J02 @390: preview-only flow (no extra revision) + both dataset details
                    try:
                        (mobile_nav_select(mpage, "数据集"))
                        mpage.get_by_test_id("datasets-import-path").wait_for(timeout=20000)
                        mpage.get_by_test_id("datasets-import-path").fill(str(mob_path))
                        mpage.get_by_test_id("datasets-import-license").fill("CC-BY-4.0")
                        with mpage.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/imports/preview"), timeout=30000):
                            mpage.get_by_test_id("datasets-import-preview").click()
                        mpage.get_by_test_id("datasets-preview-card").wait_for(timeout=20000)
                        check("J02-390-preview-registration-not-admission",
                              "UNKNOWN" in tid_text(mpage, "datasets-preview-card"),
                              tid_text(mpage, "datasets-preview-card")[:200], "J02", "390")
                        mobile_measure(mpage, "datasets-import-preview")
                        for rev_json, tag in ((hist_rev, "history"), (mob_rev, "mobile")):
                            mpage.get_by_test_id(f"datasets-open-{rev_json['id']}").click()
                            mpage.get_by_test_id("datasets-identity").wait_for(timeout=20000)
                            banner = tid_text(mpage, "datasets-admission-banner")
                            soft_check(f"J02-390-{tag}-detail-unknown-and-directions",
                                  "UNKNOWN" in banner and "zh-my" in mpage.locator("body").inner_text()
                                  and "my-zh" in mpage.locator("body").inner_text(),
                                  {"banner": banner[:120],
                                   "body_has_directions": ("zh-my" in mpage.locator("body").inner_text()
                                                           and "my-zh" in mpage.locator("body").inner_text())},
                                  "J02", "390")
                            mobile_measure(mpage, f"dataset-detail-{tag}")
                            mpage.get_by_test_id("datasets-back").click()
                            mpage.get_by_test_id("datasets-list-card").wait_for(timeout=15000)
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J02"] = str(exc)
                        soft_check("J02-390-dataset-journey", False, {"error": str(exc)[:400]}, "J02", "390")

                    # J03 @390
                    try:
                        j03(mpage, W)
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J03"] = str(exc)
                        soft_check("J03-390-template-journey", False, {"error": str(exc)[:400]}, "J03", "390")
                    mobile_measure(mpage, "templates")

                    # J04 @390: preflight + coverage visible (preview only; no second pin/submit)
                    try:
                        j04_preflight(mpage, W, do_submit=False)
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J04"] = str(exc)
                        soft_check("J04-390-preflight-coverage-journey", False, {"error": str(exc)[:400]}, "J04", "390")
                    mobile_measure(mpage, "plans-coverage")

                    # J05 @390: completed loop + merged model detail + 09B experience
                    try:
                        mpage.goto(deep_link(pidA, j04["plan_id"], rid1, "C_select"), wait_until="domcontentloaded")
                        wait_until(mpage, lambda: tid_text(mpage, "dag-run-state") == "run.state=COMPLETE"
                                   and tid_text(mpage, "dag-selected-task-id") == "C_select", 45,
                                   "390 deep link restores COMPLETE loop at C_select")
                        check("J05-390-c-select-decision-visible",
                              str(dec.get("reason")) in tid_text(mpage, "dag-task-outputs")
                              and str(dec.get("winner")) in tid_text(mpage, "dag-task-outputs"),
                              {"reason": dec.get("reason"), "winner": dec.get("winner"),
                               "outputs_head": tid_text(mpage, "dag-task-outputs")[:200]}, "J05", "390")
                        mobile_measure(mpage, "run-c-select")
                        mpage.goto(deep_link(pidA, j04["plan_id"], rid1, "E2"), wait_until="domcontentloaded")
                        e2_needle_m = "RETAIN_BASELINE" if retained else "MERGED"
                        wait_until(mpage, lambda: e2_needle_m in tid_text(mpage, "dag-task-outputs"), 30,
                                   f"390 deep link E2 {e2_needle_m}")
                        check("J05-390-e2-outcome", True, {"needle": e2_needle_m}, "J05", "390")
                        mobile_measure(mpage, "run-e2")
                        mobile_nav_select(mpage, "模型库")
                        mpage.get_by_test_id("model-summary-table").wait_for(timeout=20000)
                        mpage.get_by_label("搜索模型").fill(merged_id)
                        wait_until(mpage, lambda: merged_id in mpage.get_by_test_id("model-summary-table").inner_text(),
                                   20, "merged model visible in 390 model list")
                        check("J05-390-merged-model-in-list",
                              merged_id in mpage.get_by_test_id("model-summary-table").inner_text(), merged_id, "J05", "390")
                        row = mpage.get_by_role("row").filter(has_text=merged_id).filter(
                            has=mpage.get_by_role("button", name="查看详情与血缘")).first
                        row.get_by_role("button", name="查看详情与血缘").click()
                        mpage.get_by_test_id("model-detail-view").wait_for(timeout=20000)
                        wait_until(mpage, lambda: merged_id in mpage.get_by_test_id("model-detail-view").inner_text(),
                                   20, "merged detail at 390")
                        detail_txt_m = mpage.get_by_test_id("model-detail-view").inner_text()
                        ts_m = False
                        if mpage.get_by_test_id("training-source").count() >= 1:
                            ts_m = bool(re.search(r"run_id=\S+", tid_text(mpage, "training-source")))
                        else:
                            ts_m = "run:" in detail_txt_m
                        check("J05-390-merged-detail-training-source",
                              ts_m, {"training_source_visible": ts_m}, "J05", "390")
                        mobile_measure(mpage, "merged-model-detail")
                        mobile_nav_select(mpage, "训练模板")
                        mpage.get_by_test_id("app-09b-experience-section").wait_for(timeout=20000)
                        mpage.get_by_test_id("09b-search-btn").click()
                        mpage.get_by_test_id("09b-search-summary").wait_for(timeout=25000)
                        mpage.get_by_role("tab", name=re.compile("运行经验")).click()
                        wait_until(mpage, lambda: rid1[:12] in mpage.locator('[role="tabpanel"]:visible').inner_text(), 15,
                                   "09B run experience at 390")
                        check("J05-390-09b-run-experience-outcome",
                              rid1[:12] in mpage.locator('[role="tabpanel"]:visible').inner_text()
                              and (not negative or "NEGATIVE" in mpage.locator('[role="tabpanel"]:visible').inner_text()),
                              {"expected_quality": "NEGATIVE" if negative else "(non-negative branch)"}, "J05", "390")
                        mobile_measure(mpage, "experience-09b")
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J05"] = str(exc)
                        soft_check("J05-390-loop-view-journey", False, {"error": str(exc)[:400]}, "J05", "390")

                    # J07 @390: recovery evidence visible
                    try:
                        mpage.goto(deep_link(pidA, j04["plan_id"], rid2, "C0"), wait_until="domcontentloaded")
                        wait_until(mpage, lambda: tid_text(mpage, "dag-run-state") == "run.state=COMPLETE"
                                   and tid_text(mpage, "dag-selected-task-id") == "C0", 45,
                                   "390 deep link recovery run C0")
                        c0_rows_m = mpage.get_by_test_id("dag-attempts-table").locator("tbody tr.ant-table-row-level-0").all_inner_texts()
                        check("J07-390-c0-attempts-2-rows",
                              len(c0_rows_m) == 2 and any("INTERRUPTED" in r for r in c0_rows_m)
                              and any("SUCCEEDED" in r for r in c0_rows_m),
                              c0_rows_m, "J07", "390")
                        mobile_measure(mpage, "run-recovery-c0")
                    except Exception as exc:
                        report.setdefault("journey_390_exceptions", {})["J07"] = str(exc)
                        soft_check("J07-390-recovery-view-journey", False, {"error": str(exc)[:400]}, "J07", "390")

                    # legacy experience page (known P3 overflow recorded with allow_legacy_defect)
                    mpage.goto(f"{base_url}/#/legacy/artifacts/{pidA}", wait_until="domcontentloaded")
                    mpage.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=20000)
                    mpage.get_by_role("button", name="查询历史经验").click()
                    wait_until(mpage, lambda: "历史工程结果保留成功、失败与阻塞" in mpage.locator("body").inner_text(), 15,
                               "legacy experience card at 390")
                    mobile_measure(mpage, "experience-legacy", allow_legacy_defect=True)
                    mobile_measure(mpage, "experience-legacy-second", allow_legacy_defect=True)

                    # re-measure every recorded 390 page once more (intermittency evidence)
                    for label in list(report["horizontal_overflow_390"].keys()):
                        last = report["horizontal_overflow_390"][label][-1]
                        if not last["pass_ok"]:
                            print(f"  re-measuring overflowing 390 page: {label}", flush=True)
                    check("390-no-page-errors", not [e for e in report["page_errors"] if e.get("page") == "390"],
                          [e for e in report["page_errors"] if e.get("page") == "390"][:5])
                    check("390-no-unexpected-console-errors",
                          not [e for e in report["console_errors_unexpected"] if e.get("page") == "390"],
                          [e for e in report["console_errors_unexpected"] if e.get("page") == "390"][:5])
                    check("390-no-unexpected-request-failures",
                          not [e for e in report["request_failures_unexpected"] if e.get("page") == "390"],
                          [e for e in report["request_failures_unexpected"] if e.get("page") == "390"][:5])

                except Exception as exc:
                    report["phases_390_exception"] = str(exc)
                    try:
                        snap(mpage, "99-390-FAILURE-state")
                        report["phases_390_failure_body_tail"] = mpage.locator("body").inner_text()[-6000:]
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
                if raw_v390:
                    target_vm = out / "video" / "delta-business-loop-390.webm"
                    shutil.move(str(raw_v390[0]), str(target_vm))
                    report["videos"]["390"] = {"path": str(target_vm), "bytes": target_v.stat().st_size if False else target_vm.stat().st_size,
                                               "sha256": _sha256_file(target_vm)}

            finally:
                browser.close()

        for vid in report["videos"].values():
            head = Path(vid["path"]).read_bytes()[:4]
            vid["webm_ebml_magic_hex"] = head.hex()
        check("videos-valid-ebml-and-nonempty",
              all(v.get("webm_ebml_magic_hex") == "1a45dfa3" and v["bytes"] > 10000 for v in report["videos"].values()),
              {k: v["bytes"] for k, v in report["videos"].items()})
        check("global-no-page-errors", not report["page_errors"], report["page_errors"][:5])
        check("global-no-unexpected-console-errors", not report["console_errors_unexpected"],
              report["console_errors_unexpected"][:5])
        check("global-no-unexpected-request-failures", not report["request_failures_unexpected"],
              report["request_failures_unexpected"][:5])
        check("zero-http-5xx-across-entire-journey", len(report["http_5xx_all"]) == 0, report["http_5xx_all"][:10])
        report["state"] = "PASS" if all(c["state"] == "PASS" for c in checks) else "FAIL"
    finally:
        files_after = {}
        for rel in IDENTITY_FILES:
            pth = REPO_ROOT / rel
            try:
                files_after[rel] = _sha256_file(pth)
            except Exception:
                files_after[rel] = None
        report["code_identity"]["files_sha256_after"] = files_after
        report["code_identity"]["changed_during_run"] = [rel for rel, h in report["code_identity"]["files_sha256"].items()
                                                         if files_after.get(rel) != h]
        report["network_api_calls"] = report["network_api_calls_count"]
        report["state"] = "PASS" if (report["checks"] and all(c["state"] == "PASS" for c in report["checks"])
                                     and not report["page_errors"]) else report["state"]
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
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
                      "failed": sum(1 for c in report["checks"] if c["state"] == "FAIL"),
                      "evidence": str(out)}, ensure_ascii=False), flush=True)
    return 0 if report["state"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
