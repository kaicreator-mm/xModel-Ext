"""Versioned local-LLM draft worker boundary; API never loads model weights."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..contracts import canonical, loads, require


class LocalDraftProvider:
    def __init__(self, model_path, *, python_executable=None, worker_path=None, timeout_seconds=120,
                 max_new_tokens=192, runner=None):
        self.model_path = Path(model_path).expanduser().resolve(strict=True)
        require(self.model_path.is_dir(), "local draft model directory required")
        self.python_executable = str(python_executable or os.sys.executable)
        self.worker_path = Path(worker_path or Path(__file__).resolve().parents[3] / "tools" / "llm_draft_worker.py").resolve(strict=True)
        require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 600, "invalid local LLM timeout")
        require(type(max_new_tokens) is int and 16 <= max_new_tokens <= 512, "invalid local LLM token budget")
        self.timeout_seconds = timeout_seconds
        self.max_new_tokens = max_new_tokens
        self.runner = runner or subprocess.run

    def __call__(self, context):
        require(type(context) is dict and isinstance(context.get("text"), str), "chat context required")
        request = {"schema": "xmodel.r6.llm-draft-request.v1", "intent": context.get("intent"),
                   "text": context["text"], "refs": context.get("refs", []),
                   "max_new_tokens": self.max_new_tokens}
        env = dict(os.environ)
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                    "TOKENIZERS_PARALLELISM": "false", "PYTHONHASHSEED": "0"})
        with tempfile.TemporaryDirectory(prefix="xmodel-llm-draft-") as isolated:
            try:
                completed = self.runner(
                    [self.python_executable, "-I", str(self.worker_path), "--model", str(self.model_path)],
                    input=canonical(request) + b"\n", capture_output=True, timeout=self.timeout_seconds,
                    cwd=isolated, env=env, check=False)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("local LLM worker timeout") from exc
        if completed.returncode != 0:
            raise RuntimeError("local LLM worker failed")
        raw = completed.stdout
        require(isinstance(raw, (bytes, str)) and len(raw) <= 1024 * 1024, "invalid local LLM output")
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        lines = [line for line in text.splitlines() if line.strip()]
        require(lines, "empty local LLM output")
        response = loads(lines[-1])
        require(type(response) is dict and response.get("schema") == "xmodel.r6.llm-draft-response.v1",
                "local LLM response schema mismatch")
        proposal = response.get("proposal")
        require(type(proposal) is dict, "local LLM proposal required")
        return proposal
