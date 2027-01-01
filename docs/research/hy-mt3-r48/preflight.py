#!/usr/bin/env python3
"""R44/R46 input, model, scoring and environment preflight for R48/R49.

This module is CPU-safe: it never imports torch and never initializes CUDA. Optional
prompt verification imports transformers with CUDA hidden by the scheduler.
"""
from __future__ import annotations

import ast
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import common as C
import modeling as M

R44_ROOT = M.ROOT_CACHE / "r44-candidates-v2"
R44_SOURCE = Path.home() / "worktrees/mt-pruning-r39r2-v25-recovery/scripts/r39_r2_admission"
R39_PREPARED_SUMMARY = M.ROOT_CACHE / "r39-r2-v25-queue-20261223/prepared/summary.json"
R44_ARM_DIRS = {"base18": "base", "m64clip2": "m64clip2", "7b": "7b"}
CURRENT_QUANT = {"base18": "float16", "m64clip2": "float16", "7b": "nf4_double_quant"}
R44_QUANT = "float16"
R44_BUDGET_SHA256 = "973a3ade76a551e4d68e4a4faf41bd472ceb1ebaba0e8d85c1bf699fbf20ba98"


def _read(path, default=None):
    return C.read_json(Path(path), default)


def _problem(problems, value):
    if value not in problems:
        problems.append(value)


def _ast_string_constant(path, name):
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    except (OSError, SyntaxError):
        pass
    return None


def read_r44_records(r44_root, arm, rows):
    """Read R44 records by panel position, preserving exact raw-record identity."""
    directory = R44_ARM_DIRS[arm]
    arm_dir = Path(r44_root) / "eval" / "mobile" / directory
    panel = M.read_jsonl(arm_dir / "panel.jsonl")
    panel_by_id = {r["token_record_sha256"]: (i, r) for i, r in enumerate(panel)}
    records = {}
    for row in rows:
        key = row["token_record_sha256"]
        if key not in panel_by_id:
            raise ValueError(f"input_row_missing_from_r44:{key}")
        index, panel_row = panel_by_id[key]
        for field in ("id", "direction", "source", "reference", "semantic_family", "domain"):
            if field == "semantic_family":
                panel_value = panel_row.get("semantic_family", panel_row.get("family"))
            else:
                panel_value = panel_row.get(field)
            if row.get(field) != panel_value:
                raise ValueError(f"input_identity_mismatch:{key}:{field}")
        raw = _read(arm_dir / f"{index:04d}.json")
        if not isinstance(raw, dict):
            raise ValueError(f"raw_record_missing:{key}")
        expected = {
            "id": key, "source": row["source"], "reference": row["reference"],
            "direction": row["direction"], "family": row["semantic_family"],
        }
        for field, value in expected.items():
            if raw.get(field) != value:
                raise ValueError(f"raw_record_identity_mismatch:{key}:{field}")
        if not isinstance(raw.get("translation"), str) or not raw["translation"].strip():
            raise ValueError(f"raw_translation_missing:{key}")
        if not isinstance(raw.get("seconds"), (int, float)) or not math.isfinite(raw["seconds"]) or raw["seconds"] < 0:
            raise ValueError(f"raw_seconds_invalid:{key}")
        if not isinstance(raw.get("capped"), bool):
            raise ValueError(f"raw_capped_invalid:{key}")
        records[key] = raw
    inputs = M.read_jsonl(arm_dir / "inputs.jsonl")
    by_id = {r.get("id"): r for r in inputs}
    if len(by_id) != len(inputs):
        raise ValueError("raw_inputs_duplicate_id")
    if any(by_id.get(key) != raw for key, raw in records.items()):
        raise ValueError("raw_inputs_mismatch")
    return records


def _default_prompt_verifier(panel_rows, rows, model_name):
    """Recompute prompts in a clean subprocess so historical `common` cannot collide."""
    source_file = R44_SOURCE / "fresh_dev_eval.py"
    if not source_file.is_file():
        return {"ok": False, "reason": "historical_prompt_source_missing"}
    import tempfile
    try:
        with tempfile.TemporaryDirectory(prefix="r48-r44-prompt-") as tmp:
            work = Path(tmp)
            (work / "panel.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in panel_rows), encoding="utf-8")
            (work / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            output = work / "result.json"
            model_dir = M.MODEL7B if model_name.startswith("7") else M.BASE18
            env = os.environ.copy()
            env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"})
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("r44_prompt_verify.py")),
                 str(source_file), str(model_dir), str(work / "panel.jsonl"),
                 str(work / "rows.jsonl"), str(output)],
                capture_output=True, text=True, timeout=300, env=env)
            result = _read(output, {}) if output.is_file() else {}
            if not result:
                return {"ok": False, "reason": "prompt_verifier_no_result",
                        "stderr": (proc.stderr or proc.stdout)[-1000:]}
            if result.get("ok"):
                current = result.pop("current")
                result["current_prompt_budget_sha256"] = C.sha256_obj(current)
                if result.get("historical_budget_sha256") != R44_BUDGET_SHA256:
                    result["ok"] = False
                    result["reason"] = "historical_budget_sha_mismatch"
            return result
    except Exception as exc:
        return {"ok": False, "reason": f"prompt_verification_error:{type(exc).__name__}:{exc}"}


def audit_r44_arm(arm, identities, rows, *, r44_root=R44_ROOT, model_dir=None,
                  historical_summary=R39_PREPARED_SUMMARY, prompt_verifier=None):
    """Return (manifest, records). Records are non-empty only after all checks pass."""
    if arm not in R44_ARM_DIRS:
        raise ValueError(f"unsupported R44 arm: {arm}")
    root = Path(r44_root)
    directory = R44_ARM_DIRS[arm]
    arm_dir = root / "eval" / "mobile" / directory
    model_dir = Path(model_dir or (M.MODEL7B if arm == "7b" else M.BASE18))
    problems = []
    manifest = {
        "schema": "hy-mt3-r44-reuse-v2", "arm": arm, "r44_directory": directory,
        "eligible": False, "problems": problems, "quantization": CURRENT_QUANT[arm],
        "r44_quantization": R44_QUANT, "identity_sha256": C.sha256_obj(identities),
        "input_rows_sha256": C.sha256_obj(rows), "rows": len(rows),
    }
    required = [arm_dir / n for n in ("identity.json", "panel.jsonl", "receipt.json", "inputs.jsonl",
                                      "scores/scores.jsonl", "scores/summary.json")]
    required += [root / "decode.py", root / "train.py", Path(historical_summary)]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        problems.extend("missing:" + p for p in missing)
        return manifest, {}
    identity = _read(arm_dir / "identity.json", {}) or {}
    decode_sha = C.sha256_file(root / "decode.py")
    panel_sha = C.sha256_file(arm_dir / "panel.jsonl")
    if identity.get("model") != directory:
        _problem(problems, "model_arm_mismatch")
    if identity.get("code") != decode_sha:
        _problem(problems, "decode_code_sha256_mismatch")
    if identity.get("panel") != panel_sha:
        _problem(problems, "panel_sha256_mismatch")
    decode_text = (root / "decode.py").read_text(encoding="utf-8")
    if "dtype=torch.float16" not in decode_text or "BitsAndBytesConfig" in decode_text:
        _problem(problems, "r44_quantization_unproven")
    if R44_QUANT != CURRENT_QUANT[arm]:
        _problem(problems, f"quantization_mismatch:r44={R44_QUANT}:current={CURRENT_QUANT[arm]}")

    expected_adapter = identities.get("m64_adapter") if arm == "m64clip2" else None
    expected_config = identities.get("m64_config") if arm == "m64clip2" else None
    if identity.get("adapter") != expected_adapter:
        _problem(problems, "adapter_sha256_mismatch")
    if identity.get("config") != expected_config:
        _problem(problems, "adapter_config_sha256_mismatch")
    if arm in ("base18", "m64clip2"):
        model_sha = C.sha256_file(model_dir / "model.safetensors")
        historical_model_sha = _ast_string_constant(root / "train.py", "MODEL_SHA")
        if not (model_sha == historical_model_sha == identities.get("base_model")):
            _problem(problems, "model_sha256_mismatch")
        tokenizer_sha = C.sha256_file(model_dir / "tokenizer.json")
        historical_tokenizer_sha = (_read(historical_summary, {}) or {}).get("tokenizer_sha256")
        if not (tokenizer_sha == historical_tokenizer_sha == identities.get("base_tokenizer")):
            _problem(problems, "tokenizer_sha256_mismatch")
        manifest.update({"model_sha256": model_sha, "tokenizer_sha256": tokenizer_sha})
    else:
        manifest.update({"model_sha256": identities.get("model7b_index"),
                         "tokenizer_sha256": identities.get("model7b_tokenizer")})

    receipt = _read(arm_dir / "receipt.json", {}) or {}
    score_summary = _read(arm_dir / "scores" / "summary.json", {}) or {}
    scoring = {
        "historical_inputs_sha256": receipt.get("inputs"),
        "historical_scores_sha256": receipt.get("scores"),
        "current_evaluator_sha256": identities.get("comet_evaluator"),
        "current_checkpoint_identity_sha256": identities.get("comet_checkpoint_sha_file"),
        "rescore_required": True,
    }
    if receipt.get("inputs") != C.sha256_file(arm_dir / "inputs.jsonl"):
        _problem(problems, "score_inputs_sha256_mismatch")
    if receipt.get("scores") != C.sha256_file(arm_dir / "scores" / "scores.jsonl"):
        _problem(problems, "scores_sha256_mismatch")
    if (receipt.get("metrics") or {}).get("checkpoint") != "Unbabel/wmt22-comet-da" or score_summary.get("checkpoint") != "Unbabel/wmt22-comet-da":
        _problem(problems, "scoring_checkpoint_mismatch")
    if not scoring["current_evaluator_sha256"] or not scoring["current_checkpoint_identity_sha256"]:
        _problem(problems, "current_scoring_identity_missing")
    manifest["scoring"] = scoring
    manifest["inference"] = {
        "decode_sha256": decode_sha, "dtype": R44_QUANT, "do_sample": False,
        "num_beams": 1, "repetition_penalty": 1.0, "per_row_budget": True,
    }

    try:
        records = read_r44_records(root, arm, rows)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _problem(problems, str(exc).split(":")[0])
        records = {}
    if not records:
        return manifest, {}
    manifest["records_sha256"] = C.sha256_obj([records[r["token_record_sha256"]] for r in rows])
    verifier = prompt_verifier or _default_prompt_verifier
    prompt_result = verifier(M.read_jsonl(arm_dir / "panel.jsonl"), rows, directory)
    manifest["prompt_budget"] = prompt_result
    if not prompt_result.get("ok") or prompt_result.get("checked") != len(rows):
        _problem(problems, "prompt_budget_mismatch")
    manifest["eligible"] = not problems
    return manifest, records if manifest["eligible"] else {}


def assert_identities_current(identities):
    """Fail closed if any locked model/data/scoring file changed after C00/C02."""
    mismatches = []
    for name, path in required_identity_paths().items():
        if name not in identities:
            continue
        actual = C.sha256_file(path) if path.is_file() else None
        if actual != identities[name]:
            mismatches.append(name)
    if mismatches:
        raise RuntimeError("cache_mismatch: locked identities changed: " + ",".join(mismatches))


def manifest_matches_current(manifest, identities, rows, records):
    """Bind a C00 reuse manifest to the C02 lock and raw records read by G01."""
    if not manifest or not manifest.get("eligible"):
        return False
    if manifest.get("identity_sha256") != C.sha256_obj(identities):
        return False
    if manifest.get("input_rows_sha256") != C.sha256_obj(rows):
        return False
    try:
        digest = C.sha256_obj([records[r["token_record_sha256"]] for r in rows])
    except (KeyError, TypeError):
        return False
    return manifest.get("records_sha256") == digest


def required_identity_paths():
    paths = {
        "base_model": M.BASE18 / "model.safetensors",
        "base_tokenizer": M.BASE18 / "tokenizer.json",
        "base_config": M.BASE18 / "config.json",
        "base_generation_config": M.BASE18 / "generation_config.json",
        "base_chat_template": M.BASE18 / "chat_template.jinja",
        "base_tokenizer_config": M.BASE18 / "tokenizer_config.json",
        "q07_adapter": M.Q07_DIR / "pilot/out/adapter/adapter_model.safetensors",
        "q07_config": M.Q07_DIR / "pilot/out/adapter/adapter_config.json",
        "q04_adapter": M.Q04_DIR / "pilot/out/adapter/adapter_model.safetensors",
        "q04_config": M.Q04_DIR / "pilot/out/adapter/adapter_config.json",
        "q04_rows": M.Q04_DIR / "pilot/out/rows.safetensors",
        "q04_tokenizer": M.Q04_DIR / "tokenizer.json",
        "q05_adapter": M.Q05_DIR / "pilot/out/adapter/adapter_model.safetensors",
        "q05_config": M.Q05_DIR / "pilot/out/adapter/adapter_config.json",
        "q05_rows": M.Q05_DIR / "pilot/out/rows.safetensors",
        "q05_tokenizer": M.Q05_DIR / "tokenizer.json",
        "m64_adapter": M.M64_ADAPTER / "adapter_model.safetensors",
        "m64_config": M.M64_ADAPTER / "adapter_config.json",
        "model7b_index": M.MODEL7B / "model.safetensors.index.json",
        "model7b_tokenizer": M.MODEL7B / "tokenizer.json",
        "model7b_config": M.MODEL7B / "config.json",
        "model7b_generation_config": M.MODEL7B / "generation_config.json",
        "dev900": M.DEV900_PATH, "budgets": M.BUDGETS_PATH,
        "fit_tokens_q07": M.FIT_TOKENS_Q07, "fit_tokens_q04": M.FIT_TOKENS_Q04,
        "merges_1024": M.MERGES_1024,
        "quick100": M.ROOT_CACHE / "r45-w25-quick-v1/quick.jsonl",
        "comet_checkpoint_sha_file": M.ROOT_CACHE / "comet-eval-v1/checkpoint.sha256",
        "comet_evaluator": M.COMET_SCRIPT,
        "comet_requirements": M.COMET_SCRIPT.parent / "requirements.lock",
        "q07_plan": M.Q07_DIR / "pilot/plan.json",
        "q04_summary": M.Q04_DIR / "summary.json",
        "q05_summary": M.Q05_DIR / "summary.json",
        "m64_receipt": M.ROOT_CACHE / "r42-queue-v2/jobs/m64clip2/output/receipt.json",
        "r46_timing": M.ROOT_CACHE / "r468-v1/timing.json",
    }
    index = _read(M.MODEL7B / "model.safetensors.index.json", {}) or {}
    for i, name in enumerate(sorted(set((index.get("weight_map") or {}).values()))):
        paths[f"model7b_shard_{i}"] = M.MODEL7B / name
    return paths


def _environment():
    packages = {}
    missing = []
    for name in ("torch", "transformers", "peft", "numpy", "safetensors", "sacrebleu", "bitsandbytes"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append("package:" + name)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        gpu = {"available": proc.returncode == 0, "devices": [x.strip() for x in proc.stdout.splitlines() if x.strip()]}
        if proc.returncode != 0:
            missing.append("runtime:nvidia-smi")
    except (OSError, subprocess.TimeoutExpired) as exc:
        gpu = {"available": False, "error": str(exc)}
        missing.append("runtime:nvidia-smi")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "gpu": gpu, "missing": missing}


def run_preflight():
    """Execute real R44/R46/model/data/environment preflight without A100 input."""
    identities = {}
    missing = []
    for name, path in required_identity_paths().items():
        if path.is_file():
            identities[name] = C.sha256_file(path)
        else:
            identities[name] = None
            missing.append(name)
    env = _environment()
    missing.extend(env.pop("missing"))
    data = {}
    try:
        rows = M.load_dev900()
        keys = [r["token_record_sha256"] for r in rows]
        assert len(rows) == len(set(keys)) == 900
        assert all(isinstance(r["budget"], int) and r["budget"] > 0 for r in rows)
        data["dev900"] = {"rows": 900, "per_direction": {d: sum(r["direction"] == d for r in rows) for d in ("my-zh", "zh-my")},
                          "unique_token_records": len(set(keys)), "budgets_valid": True}
    except Exception as exc:
        rows = []
        missing.append("data:dev900")
        data["dev900"] = {"valid": False, "error": str(exc)}
    for name, path in (("fit_tokens_q07", M.FIT_TOKENS_Q07), ("fit_tokens_q04", M.FIT_TOKENS_Q04)):
        try:
            count = 0
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        json.loads(line)
                        count += 1
            if not count:
                raise ValueError("empty")
            data[name] = {"rows": count, "jsonl_valid": True}
        except Exception as exc:
            missing.append("data:" + name)
            data[name] = {"jsonl_valid": False, "error": str(exc)}
    r44 = {}
    if rows:
        for arm in R44_ARM_DIRS:
            manifest, _ = audit_r44_arm(arm, identities, rows)
            r44[arm] = manifest
    code_dir = Path(__file__).resolve().parent
    code = {p.name: C.sha256_file(p) for p in sorted(code_dir.glob("*.py"))}
    return {
        "schema": "hy-mt3-r48-preflight-v2", "task": "R48C00",
        "status": "DONE" if not missing else "BLOCKED", "missing": sorted(set(missing)),
        "identities": identities, "environment": env, "data": data, "r44_reuse": r44,
        "code_sha256": code, "r47_handoff_required": False,
        "note": "R44 ineligibility rejects reuse only; fresh generation remains allowed",
        "time_utc": C.now_utc(),
    }
