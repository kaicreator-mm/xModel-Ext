#!/usr/bin/env python3
"""Isolated R44 historical/current prompt identity verifier (CPU only)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def main():
    source = Path(sys.argv[1])
    model_dir = Path(sys.argv[2])
    panel_path = Path(sys.argv[3])
    rows_path = Path(sys.argv[4])
    output_path = Path(sys.argv[5])
    code_dir = Path(__file__).resolve().parent
    try:
        from transformers import AutoTokenizer
        sys.path.insert(0, str(source.parent))
        spec = importlib.util.spec_from_file_location("r48_r44_prompt_identity", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        panel = [json.loads(line) for line in panel_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        prompts, historical_budget_sha, _ = module.hf.prompts(tok, panel, model_dir.name)
        by_key = {p["key"]: p for p in prompts}
        sys.path.insert(0, str(code_dir))
        import modeling as M
        current = []
        for row in rows:
            key = row["token_record_sha256"]
            old = by_key.get(key)
            if old is None:
                raise ValueError(f"historical_prompt_missing:{key}")
            ids = M.prepare_prompt_ids(tok, tok, row)
            if list(old["prompt_ids"]) != list(ids):
                raise ValueError(f"prompt_ids_mismatch:{key}")
            if int(old["budget"]) != int(row["budget"]):
                raise ValueError(f"budget_mismatch:{key}")
            current.append({"key": key, "prompt_ids": list(ids), "budget": int(row["budget"])})
        result = {"ok": True, "checked": len(rows), "historical_budget_sha256": historical_budget_sha,
                  "current": current}
    except Exception as exc:
        result = {"ok": False, "reason": f"{type(exc).__name__}:{exc}"}
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
