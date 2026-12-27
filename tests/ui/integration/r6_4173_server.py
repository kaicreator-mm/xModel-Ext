"""Real 4173 server for the four shell journeys that drive an already-running app
(`r6_shell_browser.py`, `r6_method_browser.py`, `r6_plan_browser.py`, `r6_generation_browser.py`).

Why this runner exists (gate-chain bug fixed): those journeys take ``--output <dir>`` and the
shell journey writes its fixture model INTO that directory and imports it by path. The model
import registry only accepts paths under the service's ``approved_roots``, so the server's
approved root MUST be the journey's ``--output`` directory. An earlier gate chain passed a
separate ``shell-approved`` directory and the shell journey stalled at the import preview
(`PREVIEW_READY` never arrived, 15 s timeout, 0 checks). This runner makes the rule explicit:
``--approved-root`` is required and the gate chain passes the journey's ``--output`` dir.

Usage (one server per journey, fresh isolated state, official Vite build served on the same origin):

  .venv/Scripts/python.exe tests/ui/integration/r6_4173_server.py \
      --dist apps/web/dist --state-root <tmp>/state-shell --approved-root <journey --output dir> [--port 4173]

Real ``ApplicationService`` + ``create_app`` only: no GPU, no environment probe, no network.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

WIN_TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
TMP_BASE = WIN_TMP_PARENT if (WIN_TMP_PARENT.parent.exists()) else Path(tempfile.gettempdir())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, required=True, help="Official Vite build output (apps/web/dist).")
    parser.add_argument("--state-root", type=Path, default=None, help="Fresh isolated state root (default: temp dir).")
    parser.add_argument("--approved-root", type=Path, required=True,
                        help="The journey's --output directory (the shell journey imports its fixture model from there).")
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()

    dist_dir = args.dist.resolve()
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        print(f"dist index.html missing: {index_file}", file=sys.stderr)
        return 2
    approved = args.approved_root.resolve()
    approved.mkdir(parents=True, exist_ok=True)
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    state_root = (args.state_root.resolve() if args.state_root
                  else Path(tempfile.mkdtemp(prefix="r6-4173-state-", dir=str(TMP_BASE))))

    svc = ApplicationService(str(state_root), approved_roots=[str(approved)])

    def forbidden_probe(*a, **kw):
        raise AssertionError("4173 shell-journey server must never call environment/GPU probe or legacy preflight")

    svc.environment_probe = forbidden_probe
    svc.plan_preflight = forbidden_probe
    svc.environments.probe = forbidden_probe

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-4173-build-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    print(f"r6-4173-server dist={dist_dir} state_root={state_root} approved_root={approved} port={args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
