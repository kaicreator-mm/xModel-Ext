"""Controlled local provider for the DF14 factory browser smoke.

Starts the existing FastAPI application on loopback with a fresh isolated
state root, a synthetic approved asset root containing a two-row FIT JSONL
file, and -- only with --teacher on -- a stubbed DeepSeek adapter whose
send() never leaves the process. No live credential, no external request,
no GPU work. Usage:

  python factory_browser_service.py --port 8765 --teacher on
  # prints ASSET_ROOT=<path> before serving; poll /api/v1/workspace first
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--teacher", choices=("on", "off"), default="on")
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="factory-smoke-"))
    asset_root = root / "assets"
    asset_root.mkdir()
    rows = [
        {"id": "a", "group": "a", "role": "FIT", "origin": "fixture", "direction": "zh-my", "source": "医院", "target": "original"},
        {"id": "b", "group": "b", "role": "FIT", "origin": "fixture", "direction": "zh-my", "source": "车站", "target": "original"},
    ]
    fit = asset_root / "fit.jsonl"
    fit.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("ASSET_ROOT=" + str(asset_root), flush=True)
    print("FIT_SHA256=" + hashlib.sha256(fit.read_bytes()).hexdigest(), flush=True)

    from xmodel_ext.workflow.service import ApplicationService
    from xmodel_ext.api import create_app

    service = ApplicationService(root / "state", approved_roots=[asset_root])
    app = create_app(service, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    if args.teacher == "on":
        import xmodel_ext.data.generation.builder as builder
        from unittest.mock import patch
        from xmodel_ext.contracts import canonical
        from xmodel_ext.data.generation.deepseek import DeepSeekAdapter

        calls = []

        def send(key, body, timeout):
            calls.append(body)
            return {"model": body["model"], "id": "fixture-" + str(len(calls)), "system_fingerprint": "fixture",
                    "choices": [{"message": {"role": "assistant", "content": canonical({"target": "ဆေးရုံ"}).decode()},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}

        provider = DeepSeekAdapter(api_key="local-stub-not-real", allow_remote=True, send=send, timeout=1)
        patcher = patch("xmodel_ext.data.generation.builder.configured_teacher", return_value=(provider, True))
        patcher.start()
        print("TEACHER=controlled-local-stub", flush=True)
    else:
        print("TEACHER=unconfigured", flush=True)

    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
