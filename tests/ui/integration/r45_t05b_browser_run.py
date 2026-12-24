"""One-command orchestrator for the R4.5 T05B browser acceptance harness.

Builds the production frontend (unless --skip-build), starts real FastAPI serving
apps/web/dist on a loopback port (r45_t05b_browser_service.py), waits for /api/v1/workspace,
runs Playwright Chromium against it (r45_t05b_browser_smoke.mjs), and always shuts
down the service cleanly (SIGBREAK/CTRL_BREAK on Windows -> uvicorn shutdown ->
service.stop_run_supervisor reaps supervised workers).

Status for this Builder: NOT_RUN (coordinator instructed to execute browser & GPU).
Never launches GPU or browser unless run explicitly by an operator/coordinator.
No browser or model download is performed.

Examples (from repository root, using an environment with native deps + fastapi/uvicorn):
  # CPU native fixture mode (no GPU):
  python tests/ui/integration/r45_t05b_browser_run.py \
      --mode fixture --playwright C:/path/to/node_modules/playwright \
      --evidence D:/xDev/_tmp/t05b-browser-fixture

  # Coordinator-only actual DF13 V100 run (verify V100 free first):
  python tests/ui/integration/r45_t05b_browser_run.py \
      --mode df13 --approve-gpu --playwright C:/path/to/node_modules/playwright \
      --evidence D:/xDev/_tmp/t05b-browser-df13 \
      --student-dir <local-student-dir> --pilot-dir <pilot-dir> \
      --asset-root <approved-parent-containing-student> \
      --overrides '{"row_budget":60,"max_steps":60}' --timeout-ms 3600000
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def _free_loopback_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _http_ready(url, timeout_s=90.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/v1/workspace", timeout=3) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("service did not become ready at " + url)


def main():
    p = argparse.ArgumentParser(description="Run T05B real-browser harness against production build + real FastAPI.")
    p.add_argument("--mode", choices=("fixture", "df13"), default="fixture")
    p.add_argument("--approve-gpu", action="store_true", help="Required for df13 mode (coordinator-only V100).")
    p.add_argument("--playwright", required=True, help="Path to installed playwright npm module (directory or index.js).")
    p.add_argument("--evidence", required=True, help="New/empty evidence output directory.")
    p.add_argument("--skip-build", action="store_true", help="Skip pnpm build (uses existing apps/web/dist).")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--state-root", default=None)
    p.add_argument("--asset-root", default=None)
    p.add_argument("--student-dir", default=None)
    p.add_argument("--pilot-dir", default=None)
    p.add_argument("--overrides", default=None)
    p.add_argument("--reload-prompt", default=None)
    p.add_argument("--timeout-ms", type=int, default=None)
    args = p.parse_args()

    if args.mode == "df13" and not args.approve_gpu:
        p.error("--mode df13 requires explicit --approve-gpu")

    repo = Path(__file__).resolve().parents[3]
    dist = repo / "apps" / "web" / "dist"
    evidence = Path(args.evidence).resolve()
    evidence.parent.mkdir(parents=True, exist_ok=True)
    if evidence.exists() and any(evidence.iterdir()):
        raise SystemExit("evidence directory must be empty/nonexistent for fresh trace: " + str(evidence))

    if not args.skip_build:
        cmd = ["pnpm", "--prefix", str(repo / "apps" / "web"), "run", "build"]
        print("BUILD:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(repo), shell=(os.name == "nt"))
    if not (dist / "index.html").is_file():
        raise SystemExit("production build missing: " + str(dist / "index.html"))

    info_file = evidence.parent / (evidence.name + "-info.json")
    if info_file.exists():
        info_file.unlink()
    port = args.port or _free_loopback_port()
    service_log = open(evidence.parent / (evidence.name + "-service.log"), "wb")

    svc_cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "r45_t05b_browser_service.py"),
        "--mode", args.mode, "--port", str(port), "--dist", str(dist), "--info-file", str(info_file),
    ]
    if args.state_root:
        svc_cmd += ["--state-root", args.state_root]
    if args.asset_root:
        svc_cmd += ["--asset-root", args.asset_root]
    if args.student_dir:
        svc_cmd += ["--student-dir", args.student_dir]
    if args.pilot_dir:
        svc_cmd += ["--pilot-dir", args.pilot_dir]
    if args.approve_gpu:
        svc_cmd += ["--approve-gpu"]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        svc_cmd, cwd=str(repo), env=env, stdout=service_log, stderr=subprocess.STDOUT,
        creationflags=creationflags)
    url = f"http://127.0.0.1:{port}"
    rc = 1
    try:
        ws = _http_ready(url, timeout_s=90.0)
        print("SERVICE_READY runs_capability=" + str(ws.get("capabilities", {}).get("runs")), flush=True)
        if not info_file.is_file():
            raise RuntimeError("info json not written by service")
        smoke = Path(__file__).resolve().parent / "r45_t05b_browser_smoke.mjs"
        node_cmd = ["node", str(smoke), args.playwright, str(info_file), str(evidence), url, "--mode", args.mode]
        if args.overrides:
            node_cmd += ["--overrides", args.overrides]
        if args.reload_prompt:
            node_cmd += ["--reload-prompt", args.reload_prompt]
        if args.timeout_ms is not None:
            node_cmd += ["--timeout-ms", str(args.timeout_ms)]
        print("BROWSER_CMD:", " ".join(node_cmd), flush=True)
        completed = subprocess.run(node_cmd, cwd=str(repo), check=False)
        rc = completed.returncode
    except Exception as exc:
        print("ORCHESTRATOR_ERROR:", type(exc).__name__, str(exc), flush=True)
        rc = 2
    finally:
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=45)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=15)
            except Exception:
                pass
        service_log.close()
        print("SERVICE_EXIT_CODE=" + str(proc.returncode), flush=True)
    print("BROWSER_ORCHESTRATOR_EXIT=" + str(rc), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
