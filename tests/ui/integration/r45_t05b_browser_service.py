"""Real FastAPI service launcher for the R4.5 T05B browser acceptance harness.

Starts the production xmodel_ext FastAPI application (no route mocks, no fake
receipts) on loopback with an isolated SQLite state root and explicit approved
asset roots. Optional --dist serves the production Vite build (apps/web/dist)
directly from the same FastAPI origin, so a single process serves UI + /api/v1
(satisfies origin_guard without CORS/proxy work).

Modes:
  fixture (default, CPU only):
    - Teacher route disabled and non-loopback socket connections blocked.
    - df13 CUDA entrypoints patched to raise if called, proving fixture flow never
      touches GPU. Uses native engineering-fixture Popen runs on CPU.
  df13 (coordinator execution only, V100):
    - Refuses to start unless --approve-gpu is explicitly passed.
    - Teacher route disabled and non-loopback outbound connections blocked.
    - Uses /projects/{id}/runs kind=df13 real DF13 native route; requires student
      directory inside --asset-root so PEFT parent lineage archives in place
      without copying or replacing base weights.

Writes an info JSON file (default <state_root>/browser-info.json, or --info-file)
containing ASSET_ROOT/STATE_ROOT paths for the Node Playwright smoke script.

Usage:
  # CPU fixture mode, production build served on http://127.0.0.1:8765:
  python tests/ui/integration/r45_t05b_browser_service.py \
      --mode fixture --port 8765 --dist apps/web/dist --info-file /tmp/t05b-info.json

  # Coordinator-only actual DF13 mode on a free V100 (production build):
  python tests/ui/integration/r45_t05b_browser_service.py \
      --mode df13 --approve-gpu --port 8765 --dist apps/web/dist \
      --asset-root <approved-parent-dir-containing-student> \
      --student-dir <local-student-dir> --pilot-dir <pilot-v1-dir> \
      --info-file /tmp/t05b-df13-info.json

This script is NEVER run by automated CI without an explicit operator/coordinator.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description="R4.5 T05B real FastAPI browser harness service (loopback only).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("fixture", "df13"), default="fixture")
    parser.add_argument("--approve-gpu", action="store_true",
                        help="Required for --mode df13 (coordinator-executed V100 runs only).")
    parser.add_argument("--dist", default=None,
                        help="Production build directory (apps/web/dist) to serve on the same FastAPI origin.")
    parser.add_argument("--state-root", default=None, help="Isolated state root directory (default fresh temp dir).")
    parser.add_argument("--asset-root", default=None,
                        help="Approved asset root directory (default fresh temp dir, or student parent in df13 mode).")
    parser.add_argument("--student-dir", default=None, help="DF13 local student directory (required for --mode df13).")
    parser.add_argument("--pilot-dir", default=None, help="DF13 pilot-v1 directory (required for --mode df13).")
    parser.add_argument("--info-file", default=None, help="Where to write bootstrap JSON for the browser smoke.")
    args = parser.parse_args()

    if args.mode == "df13":
        if not args.approve_gpu:
            parser.error("--mode df13 requires explicit --approve-gpu (coordinator-only V100 execution)")
        if not args.student_dir or not args.pilot_dir:
            parser.error("--mode df13 requires --student-dir and --pilot-dir")

    # Offline-first environment before importing native/model packages.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    base_tmp = Path(tempfile.mkdtemp(prefix="t05b-browser-")).resolve()
    state_root = Path(args.state_root).expanduser().resolve() if args.state_root else (base_tmp / "state").resolve()
    state_root.mkdir(parents=True, exist_ok=True)

    if args.student_dir:
        student_dir = Path(args.student_dir).expanduser().resolve(strict=True)
        if not student_dir.is_dir():
            raise SystemExit("student_dir must be an existing directory")
    else:
        student_dir = None
    if args.pilot_dir:
        pilot_dir = Path(args.pilot_dir).expanduser().resolve(strict=True)
        if not pilot_dir.is_dir():
            raise SystemExit("pilot_dir must be an existing directory")
    else:
        pilot_dir = None

    if args.asset_root:
        asset_root = Path(args.asset_root).expanduser().resolve(strict=True)
    elif student_dir is not None:
        asset_root = student_dir.parent.resolve()
    else:
        asset_root = (base_tmp / "assets").resolve()
        asset_root.mkdir(parents=True, exist_ok=True)
    if not asset_root.is_dir():
        raise SystemExit("asset_root must be an existing directory")

    if args.mode == "df13":
        assert student_dir is not None and pilot_dir is not None
        if not student_dir.is_relative_to(asset_root):
            raise SystemExit(
                "For DF13 PEFT parent lineage without base weight copies, student_dir must be inside "
                "--asset-root (pass --asset-root an ancestor directory of student_dir)."
            )

    approved = [asset_root]
    for extra in (student_dir, pilot_dir):
        if extra is not None and extra not in approved:
            approved.append(extra)

    # Patch loopback-only outbound connections and disable remote teacher BEFORE
    # creating the app, so no accidental external/paid request can ever be sent.
    real_connect = socket.socket.connect

    def loopback_connect_only(sock, address):
        host = address[0] if isinstance(address, tuple) and address else None
        if host in ("127.0.0.1", "::1", "localhost", ""):
            return real_connect(sock, address)
        raise RuntimeError("T05B browser harness blocks non-loopback outbound connections: " + repr(address))

    socket.socket.connect = loopback_connect_only

    import xmodel_ext.data.generation.builder as teacher_builder
    from xmodel_ext.workflow.service import ApplicationService
    from xmodel_ext.api import create_app

    original_configured_teacher = teacher_builder.configured_teacher

    def teacher_never_enabled():
        adapter, _ = original_configured_teacher()
        return adapter, False

    teacher_builder.configured_teacher = teacher_never_enabled

    if args.mode == "fixture":
        from unittest.mock import patch
        gpu_patchers = []
        for fn in ("train_cuda", "load_base_cuda"):
            p = patch("xmodel_ext.workflow.df13_cuda." + fn,
                      side_effect=RuntimeError("GPU/" + fn + " forbidden in fixture browser harness"))
            p.start()
            gpu_patchers.append(p)
        assert gpu_patchers
        print("GPU_GUARDS=df13_cuda.train_cuda,load_base_cuda forbidden", flush=True)

    service = ApplicationService(state_root, approved_roots=approved)
    app = create_app(service, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))

    dist_path = None
    if args.dist:
        dist_path = Path(args.dist).expanduser().resolve(strict=True)
        index_file = dist_path / "index.html"
        if not index_file.is_file():
            raise SystemExit("--dist must contain index.html (run pnpm --prefix apps/web build first)")
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
        assets_dir = dist_path / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="t05b-build-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_static(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "not found"}, status_code=404)
            candidate = (dist_path / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_path):
                return FileResponse(str(candidate))
            return FileResponse(str(index_file))

    @app.on_event("shutdown")
    def stop_supervised_runs():
        try:
            service.stop_run_supervisor(timeout=20.0)
        except Exception:
            pass

    info = {
        "mode": args.mode,
        "asset_root": str(asset_root),
        "state_root": str(state_root),
        "student_dir": str(student_dir) if student_dir else None,
        "pilot_dir": str(pilot_dir) if pilot_dir else None,
        "server_pid": os.getpid(),
        "dist": str(dist_path) if dist_path else None,
        "port": args.port,
    }
    info_file = Path(args.info_file).expanduser().resolve() if args.info_file else (state_root / "browser-info.json").resolve()
    info_file.parent.mkdir(parents=True, exist_ok=True)
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("ASSET_ROOT=" + str(asset_root), flush=True)
    print("STATE_ROOT=" + str(state_root), flush=True)
    print("INFO_FILE=" + str(info_file), flush=True)
    print("SERVER_PID=" + str(os.getpid()), flush=True)
    print("MODE=" + args.mode, flush=True)

    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning",
                            timeout_graceful_shutdown=20)
    server = uvicorn.Server(config)
    try:
        server.run()
    finally:
        try:
            service.stop_run_supervisor(timeout=20.0)
        except Exception:
            pass


if __name__ == "__main__":
    main()
