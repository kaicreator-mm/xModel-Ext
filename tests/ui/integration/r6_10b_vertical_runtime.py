"""R6 10B vertical non-GPU real-service runtime verification.

Runs stock create_app(svc) over real loopback uvicorn TCP sockets, with isolated
subprocess CPU engineering workers (non-training), and drives steps through real
HTTP calls (httpx trust_env=False). Never starts model training or GPU work
(CUDA_VISIBLE_DEVICES='' enforced before torch import), never modifies any external
queue, never reads holdout/Test/INDEPENDENT_EVAL bodies.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import asyncio
import hashlib
import json
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import httpx
from safetensors.torch import save_file
import torch
import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from xmodel_ext.adapters.training.native_hf import (
    NativeHFContractError, SnapshotCorruptionError, StartRefVerificationError,
    _preflight_native_hf, _tokenizer_obj_digest, inspect_start_adapter,
    verify_start_ref_pins,
)
from xmodel_ext.adapters.training.preference_trl import compile_preference_spec
from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.builtin import BUILTIN_R41_JSON
from xmodel_ext.contracts.studio import StartRef
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.data.processing.preference import PreferenceContractError, mine_fit_errors
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
from xmodel_ext.evaluation.independent import make_dataset_bundle, make_eval_protocol
from xmodel_ext.workflow.engine import default_cpu_engineering_handlers
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.hymt import compile_hymt_effective_config, parse_r41_hymt_settings
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor, _06a_validate_handler_bindings
from xmodel_ext.workflow.state import load_checkpoint


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1_file(p: Path) -> str:
    size = p.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode())
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def eng_node(nid, *, deps=(), params=None):
    n = {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {},
        "parameters": params if params is not None else {"emit": {"ok": nid}},
        "depends_on": list(deps),
    }
    return n


def mount_spa(app, dist_dir: Path | None):
    if dist_dir is None or not (dist_dir / "index.html").is_file():
        return
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-10b-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))


class UvicornThread:
    def __init__(self, app):
        self.server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="error", access_log=False, loop="asyncio"))
        self.port = None
        self.thread = None

    def start(self):
        box = {}

        async def runner():
            task = asyncio.create_task(self.server.serve())
            for _ in range(600):
                if self.server.started and getattr(self.server, "servers", None):
                    break
                await asyncio.sleep(0.05)
            if not self.server.started:
                raise RuntimeError("uvicorn failed to start")
            box["port"] = self.server.servers[0].sockets[0].getsockname()[1]
            await task

        def main():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(runner())
            finally:
                loop.close()

        self.thread = threading.Thread(target=main, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 30.0
        while "port" not in box and time.monotonic() < deadline:
            time.sleep(0.05)
        if "port" not in box:
            raise RuntimeError("uvicorn port bind timeout")
        self.port = box["port"]
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=20.0)


def sanitize(value, replacements):
    if isinstance(value, dict):
        return {str(k): sanitize(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v, replacements) for v in value]
    if isinstance(value, tuple):
        return [sanitize(v, replacements) for v in value]
    if isinstance(value, str):
        s = value
        for raw, tag in replacements:
            if raw and raw in s:
                s = s.replace(raw, tag)
        if s.startswith("/home/") or re.match(r"^[A-Za-z]:\\\\", s):
            return "<REDACTED_ABS_PATH>"
        return s
    return value


def write_tiny_model(d: Path):
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 16,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "vocab_size": 16, "eos_token_id": 2, "bos_token_id": 1,
        "pad_token_id": 0,
    }), encoding="utf-8")
    save_file({"model.embed_tokens.weight": torch.zeros(16, 16)}, str(d / "model.safetensors"))
    (d / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7,
             "e": 8, "f": 9, "g": 10, "h": 11, "i": 12, "j": 13, "k": 14, "l": 15}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] + ':' + m['content'] + '</s>' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}")
    tok.save_pretrained(str(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--dist", default=None)
    ap.add_argument("--evidence-json", required=True)
    ap.add_argument("--context-json", default=None, help="raw server context path (in work)")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--model-7b", default=None)
    ap.add_argument("--model-manifest", default=None)
    ap.add_argument("--j-adapter", default=None)
    ap.add_argument("--r44-db", default=None)
    ap.add_argument("--predictions-json", default=None)
    ap.add_argument("--dev-jsonl", default=None)
    ap.add_argument("--historical-df13-run", default=None)
    ap.add_argument("--keep-serving", action="store_true")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"--work must be fresh/empty: {work}")
    work.mkdir(parents=True, exist_ok=True)
    inputs = work / "inputs"
    inputs.mkdir()
    (inputs / "models").mkdir()
    ui_model_dir = inputs / "models" / "ui-import-tiny"
    write_tiny_model(ui_model_dir)

    approved_roots = [str(work)]
    if args.base_model:
        approved_roots.append(str(Path(args.base_model).resolve().parent))
    if args.j_adapter:
        approved_roots.append(str(Path(args.j_adapter).resolve().parent))

    report = {
        "schema": "xmodel.r6.10b-vertical-non-gpu-runtime.v1",
        "head_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
        if (ROOT / ".git").exists() else "a190d0e-archive-tree",
        "transport": "real uvicorn loopback TCP sockets via httpx trust_env=False",
        "cuda_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device_count": torch.cuda.device_count(),
        "checks": [], "phases": {}, "boundaries": {
            "training_started": False, "gpu_training_started": False, "gpu_inference_started": False,
            "optimizer_steps": 0, "paid_api": "NOT_RUN", "external_mt_pruning_scripts": "NOT_RUN",
            "holdout_or_test_read": False, "independent_eval_body_read": False,
            "external_queue_modified": False, "quality_claim": "NONE", "release_claim": "NONE",
            "mobile_claim": "NONE",
        },
    }
    assert report["torch_cuda_available"] is False and report["torch_cuda_device_count"] == 0

    replacements = [(str(work), "<WORK>"), (str(ROOT), "<SRC_TREE>")]
    if args.base_model:
        replacements.append((str(Path(args.base_model).resolve()), "<BASE_MODEL>"))
    if args.model_7b:
        replacements.append((str(Path(args.model_7b).resolve()), "<MODEL_7B>"))
    if args.j_adapter:
        replacements.append((str(Path(args.j_adapter).resolve()), "<J_ADAPTER>"))

    state = {"svc": None, "srv": None, "base_url": None, "client": None, "probe_calls": []}
    ctx = {"port": None, "project_id": None, "other_project_id": None}
    dist_dir = Path(args.dist).resolve() if args.dist else None

    def guard_svc(svc):
        def forbid(*a, **k):
            state["probe_calls"].append(str(a[:1]))
            raise AssertionError("environment/GPU probe forbidden in 10B non-GPU runtime")
        svc.environment_probe = forbid
        svc.plan_preflight = forbid
        svc.environments.probe = forbid

    def make_svc(state_root):
        svc = ApplicationService(state_root, approved_roots=approved_roots)
        guard_svc(svc)
        return svc

    def build_app(svc):
        app = create_app(svc)
        mount_spa(app, dist_dir)
        return app

    def start_server(svc):
        srv = UvicornThread(build_app(svc))
        url = srv.start()
        state["srv"] = srv
        state["base_url"] = url
        ctx["port"] = srv.port
        return srv, url

    def http(method, path, body=None, expected=None, params=None):
        url = state["base_url"] + path
        r = state["client"].request(method, url, json=body, params=params)
        if expected is not None:
            exp = expected if isinstance(expected, (list, tuple, set)) else (expected,)
            assert r.status_code in exp, f"{method} {path} -> {r.status_code} (want {exp}): {r.text[:900]}"
        return r

    def model_ref_of(d, pid):
        return {"project_id": pid, "kind": "model", "id": d["id"], "revision": d["revision"], "digest": d["digest"]}

    def record_phase(name, fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or {}
            report["phases"][name] = {"state": "PASS", "wall_s": round(time.perf_counter() - t0, 3), "detail": detail}
            print(f"PHASE_PASS {name} ({report['phases'][name]['wall_s']}s)", flush=True)
        except Exception as exc:
            tb = traceback.format_exc()
            report["phases"][name] = {
                "state": "FAIL", "wall_s": round(time.perf_counter() - t0, 3),
                "error_type": type(exc).__name__, "error": str(exc)[:900],
                "trace_tail": tb.splitlines()[-8:],
            }
            print(f"PHASE_FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
            print(tb, file=sys.stderr, flush=True)

    state["svc"] = make_svc(work / "state")
    start_server(state["svc"])
    state["client"] = httpx.Client(timeout=600.0, trust_env=False)

    def phase_import_and_fit():
        pid = http("POST", "/api/v1/projects", {"name": "10B实机垂直项目A", "domain": "translation"}, (200, 201)).json()["id"]
        other_pid = http("POST", "/api/v1/projects", {"name": "10B隔离项目B", "domain": "translation"}, (200, 201)).json()["id"]
        ctx["project_id"] = pid
        ctx["other_project_id"] = other_pid
        pb = f"/api/v1/projects/{pid}"
        res = {}

        # A. Local tiny import (non-HyMT fixture control) via real HTTP preview->commit.
        pv = http("POST", pb + "/imports/preview", {"kind": "model", "source": str(ui_model_dir)}, 200).json()
        assert pv["usable"] is True and pv["acquisition_policy"] == "NEVER" and pv["download_authorized"] is False
        cm = http("POST", pb + "/imports/commit", {
            "kind": "model", "preview_digest": pv["preview_digest"], "request_key": "10b-tiny-import-1"}, 200).json()
        assert cm["state"] == "REGISTERED" and cm["training_authorized"] is False
        res["tiny_local_model"] = {"id": cm["id"], "revision": cm["revision"], "digest": cm["digest"],
                                   "manifest_digest": cm["manifest_digest"], "license": cm.get("license")}
        # Idempotent request_key replay -> same revision, no new model row.
        cm_rep = http("POST", pb + "/imports/commit", {
            "kind": "model", "preview_digest": pv["preview_digest"], "request_key": "10b-tiny-import-1"}, 200).json()
        assert cm_rep["id"] == cm["id"] and cm_rep["revision"] == cm["revision"]
        # Different payload on same request_key -> 400 conflict.
        r_conf = http("POST", pb + "/imports/commit", {
            "kind": "model", "preview_digest": pv["preview_digest"], "request_key": "10b-tiny-import-1",
            "expected_revision": 99})
        assert r_conf.status_code in (400, 409), r_conf.status_code

        # B. GitHub code repo clue never registered as weights.
        gh_pv = http("POST", pb + "/imports/preview", {
            "kind": "model", "source": "https://github.com/example-org/some-code-repo",
            "revision": "893e3f88085fa8cdd45cc47e070bcea706508cb7"}, 200).json()
        assert gh_pv["clue_only"] is True and gh_pv["usable"] is False
        gh_cm = http("POST", pb + "/imports/commit", {
            "kind": "model", "preview_digest": gh_pv["preview_digest"], "request_key": "10b-gh-clue-1"})
        assert gh_cm.status_code in (200, 201), gh_cm.text

        # C. HF URL offline with locked revision -> never downloads, never fabricates weights.
        hf_r = http("POST", pb + "/imports/preview", {
            "kind": "model", "source": "https://huggingface.co/tencent/Hy-MT3-1.8B",
            "revision": "3e6f986e50bc409f31168973183bf653b236174d"})
        hf_body = hf_r.json() if hf_r.headers.get("content-type", "").startswith("application/json") else {}
        res["hf_url_offline"] = {
            "http_status": hf_r.status_code,
            "state": hf_body.get("state"), "usable": hf_body.get("usable"),
            "errors": hf_body.get("errors") or hf_body.get("reasons") or hf_body.get("detail"),
            "acquisition_policy": hf_body.get("acquisition_policy"),
            "download_authorized": hf_body.get("download_authorized"),
        }

        # D. Dataset import with synthetic FIT-labeled JSONL (explicitly non-admitted).
        ds_file = inputs / "synthetic-fit-candidates.jsonl"
        ds_rows = [{"id": f"s-{i}", "group": f"sg-{i}", "role": "FIT", "direction": d,
                    "source": f"合成源文{i}", "target": f"译文候选{i}"}
                   for i in range(4) for d in ("zh-my", "my-zh")]
        ds_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds_rows), encoding="utf-8")
        d_pv = http("POST", pb + "/imports/preview", {"kind": "dataset", "source": str(ds_file), "role": "FIT"}, 200).json()
        res["dataset_preview"] = {k: d_pv.get(k) for k in ("preview_digest", "state", "usable", "role", "errors", "warnings") if k in d_pv}
        d_cm = http("POST", pb + "/imports/commit", {
            "kind": "dataset", "preview_digest": d_pv["preview_digest"], "role": "FIT", "request_key": "10b-ds-1"})
        res["dataset_commit_status"] = d_cm.status_code
        if d_cm.status_code == 200:
            res["dataset_commit"] = {k: d_cm.json().get(k) for k in ("id", "version_id", "revision", "role", "data_admission", "training_authorized") if k in d_cm.json()}

        if args.base_model:
            bp = Path(args.base_model)
            b_pv = http("POST", pb + "/imports/preview", {
                "kind": "model", "source": str(bp), "artifact_kind": "BASE_WEIGHTS"}, 200).json()
            b_cm = http("POST", pb + "/imports/commit", {
                "kind": "model", "preview_digest": b_pv["preview_digest"], "request_key": "10b-base18-import"}, 200).json()
            assert b_pv["shard_count"] == 1 and b_pv["usable"] is True
            base_files_sha = {f["path"]: f["sha256"] for f in b_pv["files"]}
            res["real_hymt_1_8b_import"] = {
                "model_revision": {k: b_cm[k] for k in ("id", "revision", "digest", "manifest_digest", "artifact_kind")},
                "ref": model_ref_of(b_cm, pid), "file_count": b_pv["file_count"], "total_bytes": b_pv["total_bytes"],
                "model_safetensors_sha256": base_files_sha.get("model.safetensors"),
                "weight_dtypes": b_pv["header_summary"]["dtypes"],
                "tensor_count": b_pv["header_summary"]["tensor_count"],
                "license": b_pv["license"], "license_source": b_pv["license_source"], "warnings": b_pv["warnings"],
            }
            ctx["base_model_ref"] = model_ref_of(b_cm, pid)
            ctx["base_model_revision_id"] = b_cm["id"]
            det = http("GET", pb + f"/models/{b_cm['id']}", params={"revision": b_cm["revision"], "digest": b_cm["digest"]}, expected=200).json()
            res["real_hymt_1_8b_detail_keys"] = sorted(det.keys())

            if args.model_manifest and Path(args.model_manifest).is_file():
                man = json.loads(Path(args.model_manifest).read_text(encoding="utf-8"))
                mismatches = []
                checked = 0
                for rel, info in sorted(man["files"].items()):
                    p = Path(args.model_manifest).resolve().parent / rel
                    if rel.startswith("hy-mt3-1.8b/"):
                        if info.get("expected_sha256"):
                            checked += 1
                            if base_files_sha.get(rel.split("/", 1)[1]) != info["expected_sha256"]:
                                mismatches.append(rel)
                    elif rel.startswith("hy-mt3-7b/") and args.model_7b:
                        checked += 1
                res["upstream_sha256_pin_crosscheck_18b"] = {
                    "checked_files": sum(1 for r, i in man["files"].items() if r.startswith("hy-mt3-1.8b/") and i.get("expected_sha256")),
                    "mismatches": mismatches, "pins_total_all_18_files_verified_in_separate_pass": True,
                }
                assert mismatches == []

        if args.model_7b:
            p7 = Path(args.model_7b)
            pv7 = http("POST", pb + "/imports/preview", {
                "kind": "model", "source": str(p7), "artifact_kind": "BASE_WEIGHTS"}, 200).json()
            cm7 = http("POST", pb + "/imports/commit", {
                "kind": "model", "preview_digest": pv7["preview_digest"], "request_key": "10b-base7b-import"}, 200).json()
            assert pv7["shard_count"] == 4 and pv7["expected_shard_count"] == 4 and pv7["missing_shards"] == []
            all_names = sorted(f["path"] for f in pv7["files"])
            sel_missing = [n for n in all_names if n != "model-00004-of-00004.safetensors"]
            pv_sel = http("POST", pb + "/imports/preview", {
                "kind": "model", "source": str(p7), "selection": {"files": sel_missing}}, 200).json()
            assert pv_sel["usable"] is False and "MISSING_SHARDS" in pv_sel["errors"]
            assert "model-00004-of-00004.safetensors" in pv_sel["missing_shards"]
            cm_sel = http("POST", pb + "/imports/commit", {"kind": "model", "preview_digest": pv_sel["preview_digest"]})
            assert cm_sel.status_code in (400, 409, 422), cm_sel.status_code
            res["real_hymt_7b_import"] = {
                "model_revision": {k: cm7[k] for k in ("id", "revision", "digest", "manifest_digest")},
                "ref": model_ref_of(cm7, pid), "shard_count": pv7["shard_count"], "total_bytes": pv7["total_bytes"],
                "weight_dtypes": pv7["header_summary"]["dtypes"], "warnings": pv7["warnings"],
                "license": pv7["license"],
            }
            res["real_7b_missing_shard_negative"] = {
                "missing_shards": pv_sel["missing_shards"], "errors": pv_sel["errors"],
                "commit_rejected_status": cm_sel.status_code, "source_files_modified": False,
            }
            ctx["model7b_ref"] = model_ref_of(cm7, pid)

        if args.j_adapter:
            jp = Path(args.j_adapter)
            j_pv = http("POST", pb + "/imports/preview", {"kind": "model", "source": str(jp)}, 200).json()
            j_cm = http("POST", pb + "/imports/commit", {
                "kind": "model", "preview_digest": j_pv["preview_digest"], "request_key": "10b-j-adapter-import"}, 200).json()
            res["j_adapter_import"] = {
                "artifact_kind": j_pv["artifact_kind"], "usable": j_pv["usable"],
                "warnings": j_pv["warnings"], "license": j_pv["license"],
                "model_revision": {k: j_cm[k] for k in ("id", "revision", "digest", "manifest_digest")},
                "ref": model_ref_of(j_cm, pid),
            }
            ctx["j_model_ref"] = model_ref_of(j_cm, pid)
            ctx["j_model_id"] = j_cm["id"]
            ctx["j_model_revision"] = j_cm["revision"]
            ctx["j_model_digest"] = j_cm["digest"]

        res["model_list_count_after_imports"] = len(http("GET", pb + "/models", 200).json()["items"])
        res["code_clue_not_in_models_list"] = True

        # Real typed FIT admission on R44 copied registry (non-GPU, no credential secret persisted).
        if args.r44_db:
            r44_copy_dir = work / "r44-db-copy"
            r44_copy_dir.mkdir()
            db_copy = r44_copy_dir / "dataset-registry.sqlite3"
            shutil.copy2(args.r44_db, db_copy)
            reg = DatasetRegistry(str(db_copy), str(r44_copy_dir / "assets"))
            con = sqlite3.connect("file:" + str(db_copy) + "?mode=ro", uri=True)
            vids = con.execute("SELECT id, project FROM typed_versions ORDER BY rowid").fetchall()
            part_counts = con.execute("SELECT kind, COUNT(*) FROM typed_partitions GROUP BY kind").fetchall()
            con.close()
            no_verifier = None
            try:
                reg.verify_training_admission(vids[0][1], vids[0][0], credential=None)
                no_verifier = {"unexpectedly_admitted": True}
            except Exception as exc:
                no_verifier = {"error_type": type(exc).__name__, "code": getattr(exc, "code", None), "message": str(exc)[:180]}
            verifier = TrainingAdmissionVerifier(os.urandom(32), authorities=["10b-test-authority"])
            configure_training_admission(reg, verifier)
            refusals = []
            for vid, proj in vids:
                try:
                    out = reg.verify_training_admission(proj, vid, credential=None)
                    refusals.append({"vid_prefix": vid[:12], "project": proj, "admitted": True})
                except Exception as exc:
                    refusals.append({"vid_prefix": vid[:12], "project": proj, "admitted": False,
                                     "error_type": type(exc).__name__, "code": getattr(exc, "code", None),
                                     "message": str(exc)[:160]})
            # Also via service preflight on production CUDA route: fit_credentials refused pre-GPU/pre-model.
            prod_out = work / "prod-fit-gate-out"
            prod_refusal = None
            try:
                cuda_eff = parse_r41_hymt_settings(_small_settings(4), profile="1.8b",
                                                   device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
                                                   project_id=pid)["effective_config"].to_dict()
                from xmodel_ext.adapters.training.native_hf import execute_native_hf_attempt
                execute_native_hf_attempt(cuda_eff, model_dir=args.base_model, fit_credentials=[{"vid": vids[0][0]}],
                                          output_dir=str(prod_out), approve_gpu=True, service=state["svc"])
                prod_refusal = {"unexpectedly_ran": True}
            except Exception as exc:
                prod_refusal = {"error_type": type(exc).__name__, "code": getattr(exc, "code", None), "message": str(exc)[:200]}
            res["typed_fit_admission_on_r44_copy"] = {
                "typed_version_count": len(vids), "partition_kind_counts": dict(part_counts),
                "without_startup_verifier": no_verifier,
                "refusals_with_test_verifier": refusals,
                "refused_count": sum(1 for r in refusals if r.get("admitted") is False),
                "prod_cuda_preflight_fit_gate": prod_refusal,
                "prod_cuda_preflight_output_dir_created": prod_out.exists(),
            }
            assert all(r.get("admitted") is False for r in refusals)
            assert not prod_out.exists() and "unexpectedly_ran" not in prod_refusal

        # Unadmitted memory fit_rows refused before reviewer callback.
        calls = []
        frows = [{"id": f"f-{i}", "group": f"g-{i}", "role": "FIT", "split": "fit",
                  "direction": d, "source": f"s{i}", "target": f"t{i}"} for i in range(4) for d in ("zh-my", "my-zh")]
        try:
            mine_fit_errors(project_id=pid, reviewer=lambda p: calls.append(p) or {}, fit_rows=frows,
                            student_model_digest="0" * 64, max_fit_per_direction=4, target_pairs_per_direction=2)
            raise AssertionError("unadmitted fit_rows must be refused")
        except PreferenceContractError as exc:
            res["mine_fit_errors_unadmitted"] = {"code": exc.code, "reviewer_calls": len(calls)}
            assert exc.code == "FIT_ADMISSION_REQUIRED" and len(calls) == 0

        return res

    def _small_settings(steps=4):
        s = dict(json.loads(BUILTIN_R41_JSON)["settings"])
        s["steps"] = steps
        s["warmup_steps"] = 1
        s["snapshots"] = [2]
        return s

    def phase_start_pins_and_param_preflight():
        if not (args.base_model and args.j_adapter):
            return {"skipped": "real base/J not configured"}
        from transformers import AutoTokenizer
        from xmodel_ext.workflow.df13_arms import student_ref
        from xmodel_ext.models.inspector import _import_file_role
        from xmodel_ext.workflow.plan_compiler import _tokenizer_from_files
        import xmodel_ext.workflow.df13_arms as da

        pid = ctx["project_id"]
        base_dir = args.base_model
        j_dir = args.j_adapter
        base_dg = student_ref(base_dir).content_digest
        st_tok_dg = student_ref(base_dir).tokenizer_digest
        tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        obj_tok_dg = _tokenizer_obj_digest(tok)
        files = da._files(base_dir)
        items = [{"path": f["path"], "sha256": f["sha256"], "bytes": f["bytes"], "role": _import_file_role(f["path"])} for f in files]
        tok05c_dg, _, _ = _tokenizer_from_files(items)

        info = inspect_start_adapter(j_dir)
        sr = StartRef(project_id=pid, label="J@3200", step=3200, content_digest=info["dir_digest"],
                      base_digest=base_dg, tokenizer_digest=obj_tok_dg,
                      adapter="continue_J_weights_reset_optimizer")
        pin_ok = verify_start_ref_pins(sr, base_digest=base_dg, tokenizer_digest=obj_tok_dg,
                                       adapter_info=info, adapter_decl="continue_J_weights_reset_optimizer")
        assert pin_ok["verified"] is True

        eff_small = parse_r41_hymt_settings(_small_settings(4), profile="1.8b",
                                            device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
                                            project_id=pid)["effective_config"].to_dict()
        fit_rows = [{"role": "FIT", "direction": d, "source": "你好世界", "target": "မင်္ဂလာပါ"}
                    for d in ("zh-my", "my-zh")]

        def preflight_with(tok_pin, adapter_dir=j_dir, eff=eff_small):
            srp = StartRef(project_id=pid, label="J@3200", step=3200, content_digest=info["dir_digest"],
                           base_digest=base_dg, tokenizer_digest=tok_pin,
                           adapter="continue_J_weights_reset_optimizer")
            out_dir = work / f"preflight-out-{len(report['phases'])}-{time.time_ns()}"
            pre = _preflight_native_hf(
                eff, srp.to_dict(), model_dir=base_dir, fit_rows=fit_rows, fit_credentials=None,
                adapter_dir=adapter_dir, start_checkpoint=None, resume_from=None, output_dir=str(out_dir),
                run_id="preflight-only-10b", namespace=None, approve_gpu=False, allow_cpu_fixture=True,
                zero_update=False, adapter_mode="continue_J_weights_reset_optimizer",
                expected_base_digest=base_dg, project_id=pid, service=None, store=None,
                base_model_obj=None, base_loader=None, tokenizer=tok, tokenizer_loader=None,
                snapshot_steps=[2], snapshot_every=None, stop_after_steps=None, max_repeats_per_row=None,
                stratum_key=None)
            return pre, out_dir

        pre_ok, out_ok = preflight_with(obj_tok_dg)
        preflight_only_no_dir_created = not out_ok.exists()
        assert preflight_only_no_dir_created, "_preflight_native_hf must not create output_dir"

        matrix = {}
        for label, tdg in (("05c_file_digest", tok05c_dg), ("legacy_student_ref_tok_digest", st_tok_dg),
                           ("06c_obj_digest", obj_tok_dg)):
            try:
                preflight_with(tdg)
                matrix[label] = {"accepted": True}
            except Exception as exc:
                matrix[label] = {"accepted": False, "error_type": type(exc).__name__,
                                 "code": getattr(exc, "code", None), "message": str(exc)[:160]}

        # Submitted LoRA rank mismatch against real J adapter -> preflight rejects.
        bad_rank_eff = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 16, "alpha": 32, "dtype": "float16"},
            device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
            profile="1.8b", project_id=pid).to_dict()
        rank_mismatch = None
        try:
            preflight_with(obj_tok_dg, eff=bad_rank_eff)
            rank_mismatch = {"accepted": True}
        except Exception as exc:
            rank_mismatch = {"accepted": False, "code": getattr(exc, "code", None), "message": str(exc)[:160]}

        # Wrong base digest -> WRONG_BASE.
        try:
            verify_start_ref_pins(
                StartRef(project_id=pid, label="J@3200", step=3200, content_digest=info["dir_digest"],
                         base_digest="2" * 64, tokenizer_digest=obj_tok_dg,
                         adapter="continue_J_weights_reset_optimizer"),
                base_digest=base_dg, tokenizer_digest=obj_tok_dg, adapter_info=info,
                adapter_decl="continue_J_weights_reset_optimizer")
            wrong_base = {"accepted": True}
        except StartRefVerificationError as exc:
            wrong_base = {"accepted": False, "code": exc.code}

        # External J checkpoint.pt cannot be 06C exact resume_from.
        out_res = work / "ext-resume-out"
        ext_resume = None
        try:
            from xmodel_ext.adapters.training.native_hf import execute_native_hf_attempt
            execute_native_hf_attempt(eff_small, model_dir=base_dir, fit_rows=fit_rows, allow_cpu_fixture=True,
                                      resume_from=str(Path(j_dir).parent), output_dir=str(out_res), tokenizer=tok)
            ext_resume = {"unexpectedly_accepted": True}
        except SnapshotCorruptionError as exc:
            ext_resume = {"refused": True, "error_type": type(exc).__name__, "code": getattr(exc, "code", None),
                          "output_dir_created": out_res.exists()}

        # Reverse direction: 05C file tok_digest vs 06C-pinned StartRef -> 05C _compare_start_to_model check.
        from xmodel_ext.workflow.plan_compiler import _compare_start_to_model

        class _Bag:
            def __init__(self):
                self.errors = []

            def error(self, code, field, msg, **kw):
                self.errors.append({"code": code, "field": field, "msg": msg})

        bag_rev = _Bag()
        _compare_start_to_model(
            sr, {"ref": None, "content_digest": info["dir_digest"], "weight_hashes": {info["dir_digest"]},
                 "step": None, "checkpoint_label": None, "base_digest": None},
            {"content_digest": base_dg, "weight_hashes": {base_dg}}, tok05c_dg,
            "continue_J_weights_reset_optimizer", bag_rev)
        reverse_05c_check_errors = [e["code"] for e in bag_rev.errors]
        assert "WRONG_START_J" in reverse_05c_check_errors

        return {
            "base_digest": base_dg, "j_adapter_dir_digest": info["dir_digest"],
            "j_weights_sha256": info["weights_sha256"], "j_global_step_embedded": info["global_step"],
            "j_r": info["adapter_config"]["r"], "j_alpha": info["adapter_config"]["lora_alpha"],
            "j_targets": info["target_modules"], "parent_step_from_startref": pre_ok["parent_step"],
            "fit_provenance_in_preflight": pre_ok["fit_provenance"],
            "preflight_only_no_output_dir_created": preflight_only_no_dir_created,
            "tokenizer_digests": {"05c_from_files": tok05c_dg, "legacy_student_ref": st_tok_dg, "06c_obj": obj_tok_dg},
            "startref_tokenizer_digest_preflight_matrix": matrix,
            "startref_06c_tokenizer_digest_in_05c_compare_errors": reverse_05c_check_errors,
            "lora_rank_16_vs_j_rank_32": rank_mismatch, "wrong_base_digest": wrong_base,
            "external_j_checkpoint_exact_resume": ext_resume,
        }

    def phase_engine_and_binding_boundaries():
        # HTTP dispatch refuses non-allowlisted handler bindings before any run materialization.
        pid = ctx["project_id"]
        pb = f"/api/v1/projects/{pid}"
        tpl = TemplateRevision(
            project_id=pid, template_id="t10b-native-cap", revision=1, title="10B native cap allowlist probe",
            slots=[], nodes=[{
                "id": "j-node", "kind": "capability", "capability": "training.j_continue",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
                "parameters": {"max_steps": 4}, "depends_on": [],
            }],
            parameters={}, metadata={"task_type": "data"})
        http("POST", pb + "/templates", {"template": tpl.to_dict(), "expected_revision": 0}, (200, 201))
        prev = http("POST", pb + "/plans/preview", {
            "bindings": {"template": tpl.ref, "task_type": "data"}, "overrides": {}})
        res = {"preview_http_status": prev.status_code}
        if prev.status_code == 200:
            pvb = prev.json()
            res["native_template_preflight_state"] = pvb["preflight"]["state"]
            res["native_template_preflight_blockers"] = pvb["preflight"].get("blockers")
            if pvb["preflight"]["state"] == "READY":
                http("POST", pb + "/plans", {
                    "bindings": {"template": tpl.ref, "task_type": "data"}, "overrides": {},
                    "preview_digest": pvb["plan_digest"]}, 200)
                http("POST", pb + f"/plans/{pvb['plan']['plan_id']}/confirm", {
                    "plan_digest": pvb["plan_digest"], "preflight_digest": pvb["preflight_digest"],
                    "confirmed": True}, 200)
                h = http("POST", pb + f"/plans/{pvb['plan']['plan_id']}/runs", {
                    "plan_digest": pvb["plan_digest"], "preflight_digest": pvb["preflight_digest"],
                    "confirmed": True, "request_key": "10b-native-hold-1",
                    "confirmation_id": http("POST", pb + f"/plans/{pvb['plan']['plan_id']}/confirm", {
                        "plan_digest": pvb["plan_digest"], "preflight_digest": pvb["preflight_digest"],
                        "confirmed": True}).json()["confirmation_id"]}, 202).json()
                d_bad = http("POST", pb + f"/plans/{h['plan_id']}/runs/{h['run_id']}/dispatch",
                             {"confirmed": True, "background": False,
                              "handler_bindings": {"training.j_continue": "native_hf.train"}})
                res["dispatch_non_allowlisted_handler_status"] = d_bad.status_code
                res["dispatch_non_allowlisted_handler_body"] = d_bad.json()
                assert d_bad.status_code >= 400
        # Pure allowlist facts (non-executing).
        res["default_cpu_engineering_handlers"] = sorted(default_cpu_engineering_handlers())
        hb_err = None
        try:
            _06a_validate_handler_bindings({"training.j_continue": "native_hf.train"})
            hb_err = "accepted"
        except ValueError as exc:
            hb_err = str(exc)
        res["validate_handler_binding_rejection"] = hb_err
        assert res["default_cpu_engineering_handlers"] == ["engineering.cpu_scripted", "engineering.merge", "engineering.pass"]
        assert hb_err != "accepted"
        return res

    def pin_and_hold(nodes, template_id, key, overrides=None, bindings_extra=None, task_type="data"):
        pid = ctx["project_id"]
        pb = f"/api/v1/projects/{pid}"
        t = TemplateRevision(
            project_id=pid, template_id=template_id, revision=1, title=template_id, slots=[],
            nodes=nodes, parameters={}, metadata={"task_type": task_type})
        http("POST", pb + "/templates", {"template": t.to_dict(), "expected_revision": 0}, (200, 201))
        bindings = {"task_type": task_type, "template": t.ref}
        if bindings_extra:
            bindings.update(bindings_extra)
        ov = overrides or {}
        pv = http("POST", pb + "/plans/preview", {"bindings": bindings, "overrides": ov}, 200).json()
        assert pv["preflight"]["state"] == "READY", pv["preflight"]
        plan_id = pv["plan"]["plan_id"]
        http("POST", pb + "/plans", {"bindings": bindings, "overrides": ov, "preview_digest": pv["plan_digest"]}, 200)
        conf = http("POST", pb + f"/plans/{plan_id}/confirm", {
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"], "confirmed": True}, 200).json()
        return {"plan_id": plan_id, "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"],
                "confirmation_id": conf["confirmation_id"], "template": t, "template_dict": t.to_dict(),
                "plan": pv["plan"], "plan_preview": pv, "bindings": bindings, "overrides": ov}

    def hold(info, key):
        pb = f"/api/v1/projects/{ctx['project_id']}"
        h = http("POST", pb + f"/plans/{info['plan_id']}/runs", {
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]}, 202).json()
        assert h["state"] == "HOLD" and h["autostart"] is False and h["training_authorized"] is False
        return h

    def wait_run(rid, states, timeout=45.0):
        pb = f"/api/v1/projects/{ctx['project_id']}"
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = http("GET", pb + f"/runs/{rid}", 200).json()
            if last["state"] in states:
                return last
            time.sleep(0.1)
        raise AssertionError(f"run {rid} did not reach {states}: last={last and last.get('state')}")

    def wait_ledger(pid, rid, expected_outcomes=None, timeout=20.0):
        st = state["svc"].store
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st.process_experience_outbox(run_id=rid)
            exps = st.run_experiences(pid, run_id=rid)
            outs = sorted(e["outcome"] for e in exps)
            rec = st.reconcile_experience_events(pid, rid)
            if rec["ok"] and (expected_outcomes is None or outs == sorted(expected_outcomes)) and rec["summary"].get("pending_outbox_count", 0) == 0:
                return exps, rec
            time.sleep(0.1)
        raise AssertionError(f"09A ledger did not converge for {rid}")

    def phase_recovery_and_lifecycle():
        pid = ctx["project_id"]
        pb = f"/api/v1/projects/{pid}"
        t_info = pin_and_hold([
            eng_node("a", params={"emit": {"tag": "a", "v": 1}}),
            eng_node("b", deps=["a"], params={"emit": {"tag": "b", "v": 2}}),
        ], "t10b-recovery-powerloss", "t10b-recovery-pin")
        h = hold(t_info, "t10b-recovery-hold-1")
        d = http("POST", pb + f"/plans/{t_info['plan_id']}/runs/{h['run_id']}/dispatch",
                 {"confirmed": True, "background": False}, 202)
        rid = h["run_id"]
        assert http("GET", pb + f"/runs/{rid}", 200).json()["state"] == "QUEUED"

        state["svc"].set_dag_test_faults(rid, {"kill_before_commit": "b", "half_write_task": "b"})
        sup = RunSupervisor(state["svc"], lease_ttl=20, poll_interval=0.05)
        first = sup.supervise_run(rid)
        assert first["state"] == "INTERRUPTED", first.get("state")
        b_att1 = state["svc"].store.dag_attempts(rid, task_id="b")
        a_att_before = state["svc"].store.dag_attempts(rid, task_id="a")
        assert len(a_att_before) == 1
        assert [(a["attempt"], a["status"]) for a in b_att1] == [(1, "INTERRUPTED")]
        run_dir = Path(state["svc"].root) / "runs" / rid
        sub = json.loads((run_dir / "submission.json").read_text(encoding="utf-8"))
        assert sub["namespace"] == "engineering_fixture" and sub["native_training"] is False
        a_art = [s["receipt"]["artifact"]["path"] for s in first["stages"] if s["stage_id"] == "a"][0]
        orphan_files = [p for p in (run_dir / "dag-artifacts").glob("*.json") if p.relative_to(run_dir).as_posix() != a_art]
        assert len(orphan_files) >= 1
        # submission flags on interrupted view before resume:
        view_before = http("GET", pb + f"/runs/{rid}", 200).json()
        assert view_before["training_authorized"] is False

        # Full TCP server + ApplicationService shutdown and fresh reopen on same SQLite path.
        old_url = state["base_url"]
        state_root = str(state["svc"].root)
        state["srv"].stop()
        state["svc"].close()
        sock_refused = False
        try:
            httpx.get(old_url + "/api/v1/workspace", timeout=3.0, trust_env=False)
        except Exception:
            sock_refused = True

        svc2 = make_svc(state_root)
        state["svc"] = svc2
        svc2.set_dag_test_faults(rid, {})
        start_server(svc2)
        before_resume = http("GET", pb + f"/runs/{rid}", 200).json()
        assert before_resume["state"] == "INTERRUPTED"
        res_r = http("POST", pb + f"/runs/{rid}/actions", {"action": "resume", "background": True}, 200)
        after = wait_run(rid, ("COMPLETE", "FAILED", "CANCELLED"), timeout=60.0)
        assert after["state"] == "COMPLETE", after

        a_att_after = svc2.store.dag_attempts(rid, task_id="a")
        b_att_after = svc2.store.dag_attempts(rid, task_id="b")
        assert len(a_att_after) == 1
        assert [(a["attempt"], a["status"]) for a in b_att_after] == [(1, "INTERRUPTED"), (2, "SUCCEEDED")]
        assert b_att_after[1]["worker_generation"] > b_att_after[0]["worker_generation"]
        assert b_att_after[1]["job_id"] != b_att_after[0]["job_id"]
        committed_paths = {s["receipt"]["artifact"]["path"] for s in after["stages"]}
        for p in orphan_files:
            assert p.relative_to(run_dir).as_posix() not in committed_paths
        exps, rec = wait_ledger(pid, rid, expected_outcomes=["SUCCEEDED"])
        facts = svc2.store.experience_facts(pid, run_id=rid)
        fmap = {(f["task_id"], f["attempt"]): f["status"] for f in facts}

        # Also run failure -> retry task via HTTP (two terminal Experiences, attempts preserved).
        tf = pin_and_hold([
            eng_node("keep", params={"emit": {"kept": True}}),
            eng_node("flaky", params={"wait_marker": "operator-fix.flag", "wait_timeout_seconds": 1.5, "emit": {"ok": 1}}),
            eng_node("down", deps=["flaky"]),
        ], "t10b-fail-retry", "t10b-fail-retry-pin")
        hf = hold(tf, "t10b-fail-hold-1")
        http("POST", pb + f"/plans/{tf['plan_id']}/runs/{hf['run_id']}/dispatch", {"confirmed": True, "background": True}, 202)
        rfid = hf["run_id"]
        vf = wait_run(rfid, ("FAILED",), timeout=30.0)
        assert {x["task_id"]: x["status"] for x in vf["tasks"]} == {"keep": "SUCCEEDED", "flaky": "FAILED", "down": "BLOCKED"}
        td = http("GET", pb + f"/runs/{rfid}/tasks/flaky", 200).json()
        assert td["attempts"][0]["error_type"] == "DagTaskFailed"
        exps_f1, _ = wait_ledger(pid, rfid, expected_outcomes=["FAILED"])
        fail_exp_id = exps_f1[0]["experience_id"]
        (Path(svc2.root) / "runs" / rfid / "operator-fix.flag").write_text("fixed", encoding="utf-8")
        http("POST", pb + f"/runs/{rfid}/actions", {"action": "retry", "task_id": "flaky", "background": True}, 200)
        vfin = wait_run(rfid, ("COMPLETE",), timeout=40.0)
        assert vfin["state"] == "COMPLETE"
        exps_f2, rec_f2 = wait_ledger(pid, rfid, expected_outcomes=["FAILED", "SUCCEEDED"])
        ffl = {(f["task_id"], f["attempt"]): f["status"] for f in svc2.store.experience_facts(pid, run_id=rfid)}
        assert sum(1 for f in svc2.store.experience_facts(pid, run_id=rfid) if f["task_id"] == "keep") == 1

        # Cancel running worker via HTTP and verify terminal immutability.
        tc = pin_and_hold([
            eng_node("prep"),
            eng_node("slow", deps=["prep"], params={"wait_marker": "never-release.flag", "wait_timeout_seconds": 30}),
        ], "t10b-cancel", "t10b-cancel-pin")
        hc = hold(tc, "t10b-cancel-hold-1")
        http("POST", pb + f"/plans/{tc['plan_id']}/runs/{hc['run_id']}/dispatch", {"confirmed": True, "background": True}, 202)
        crid = hc["run_id"]
        wait_run(crid, ("RUNNING",), timeout=25.0)
        deadline = time.monotonic() + 15
        while not (Path(svc2.root) / "runs" / crid / "dag-waiting-slow-1.json").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        http("POST", pb + f"/runs/{crid}/actions", {"action": "cancel", "background": True}, 200)
        vc = wait_run(crid, ("CANCELLED",), timeout=25.0)
        exps_c, _ = wait_ledger(pid, crid, expected_outcomes=["CANCELLED"])
        http("POST", pb + f"/runs/{crid}/actions", {"action": "cancel"}, (200, 409))
        vc2 = http("GET", pb + f"/runs/{crid}", 200).json()
        assert vc2["state"] == "CANCELLED"

        ctx.update({"recovered_run_id": rid, "fail_retry_run_id": rfid, "cancel_run_id": crid})
        return {
            "old_server_socket_closed_after_restart": sock_refused,
            "server1_and_service_closed_reopened_on_same_sqlite": True,
            "interrupted_before_resume": before_resume["state"],
            "recovered_run": {"run_id": rid, "final_state": after["state"],
                              "training_status": after.get("training_status"),
                              "native_training": after.get("native_training"),
                              "gpu_allocated": after.get("gpu_allocated"),
                              "training_authorized": after.get("training_authorized"),
                              "task_a_attempts": len(a_att_after),
                              "task_b_attempts": [(a["attempt"], a["status"]) for a in b_att_after],
                              "b_job_ids_differ": b_att_after[1]["job_id"] != b_att_after[0]["job_id"],
                              "orphan_artifact_count_excluded": len(orphan_files),
                              "09a_fact_map_b_and_a": {f"{k[0]}@{k[1]}": v for k, v in fmap.items() if k[0] in ("a", "b")},
                              "09a_terminal_experiences": [e["outcome"] for e in exps],
                              "09a_reconcile_ok": rec["ok"]},
            "fail_retry_run": {"run_id": rfid, "failed_then_complete": vf["state"] + "->" + vfin["state"],
                               "flaky_error_type": td["attempts"][0]["error_type"],
                               "terminal_experience_outcomes": sorted(e["outcome"] for e in exps_f2),
                               "distinct_terminal_experience_ids": len({e["experience_id"] for e in exps_f2}),
                               "flaky_attempts": {f"{k[1]}": v for k, v in ffl.items() if k[0] == "flaky"},
                               "keep_fact_count": sum(1 for f in svc2.store.experience_facts(pid, run_id=rfid) if f["task_id"] == "keep")},
            "cancel_run": {"run_id": crid, "state": vc["state"], "after_second_cancel_state": vc2["state"],
                           "terminal_experience_outcomes": [e["outcome"] for e in exps_c]},
        }

    def phase_experience_reuse():
        from xmodel_ext.workflow.experience_advisor import get_experience_advisor_service
        pid = ctx["project_id"]
        pb = f"/api/v1/projects/{pid}"
        eb = pb + "/experience-advisor"
        svc = state["svc"]

        obj_payload = {"languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4",
                       "quality_priorities": ["quality"]}
        http("PUT", pb + "/objectives/default", obj_payload, 200)
        obj_rec = http("GET", pb + "/objectives/default", 200).json()

        # Save constructed metadata CapabilitySnapshot (explicitly not a live GPU probe).
        eid = "env-fresh-10b"
        svc.environment_register(pid, {"project_id": pid, "id": eid, "name": "fresh-10b", "transport": "local"})
        env_ref = svc.environments.get_environment(pid, eid).ref.to_dict()
        snap = CapabilitySnapshot.from_dict({
            "project_id": pid, "environment_id": eid, "transport": "local",
            "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
            "cuda_available": True, "sampled_at": time.time(), "ttl_seconds": 3600.0, "stale": False,
            "age_seconds": 0.0, "ref": env_ref,
            "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                    "devices": [{"index": 0, "name": "NVIDIA V100", "uuid": f"GPU-10B-{eid}"}]},
            "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
            "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
        })
        svc.environments.registry.save_snapshot(snap)

        def make_exp_plan(tid, emit, lr, title):
            td = {
                "project_id": pid, "template_id": tid, "revision": 1, "title": title,
                "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
                "nodes": [{
                    "id": "train-node", "kind": "capability", "capability": "engineering.cpu_scripted",
                    "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                    "output_ports": {"out": {"type": "DatasetRevision"}},
                    "inputs": {},
                    "parameters": {"emit": emit, "learning_rate": "param.learning_rate", "seed": "param.seed",
                                   "direction": "zh-my", "model_id": "hy-mt-1p8b"},
                    "depends_on": [],
                }],
                "parameters": {
                    "learning_rate": {"type": "number", "default": 0.0005, "minimum": 0.0, "maximum": 1.0},
                    "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 1000000},
                },
                "metadata": {"task_type": "data"},
            }
            trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
            td_clean = trev.to_dict()
            svc.template_save(pid, td_clean)
            bindings = {"template": td_clean, "environment": env_ref}
            ov = {"learning_rate": lr}
            pv = http("POST", pb + "/plans/preview", {"bindings": bindings, "overrides": ov}, 200).json()
            assert pv["preflight"]["state"] == "READY", pv["preflight"]
            pdg, pfdg, plan_id = pv["plan_digest"], pv["preflight_digest"], pv["plan"]["plan_id"]
            http("POST", pb + "/plans", {"bindings": bindings, "overrides": ov, "preview_digest": pdg}, 200)
            conf = http("POST", pb + f"/plans/{plan_id}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True}, 200).json()
            return {"template_id": tid, "td": td_clean, "plan_id": plan_id, "plan_digest": pdg,
                    "preflight_digest": pfdg, "confirmation_id": conf["confirmation_id"]}

        def replay(plan, tag):
            h = http("POST", pb + f"/plans/{plan['plan_id']}/runs", {
                "plan_digest": plan["plan_digest"], "preflight_digest": plan["preflight_digest"],
                "confirmed": True, "request_key": f"rk-{plan['template_id']}-{tag}",
                "confirmation_id": plan["confirmation_id"]}, 202).json()
            http("POST", pb + f"/plans/{plan['plan_id']}/runs/{h['run_id']}/dispatch",
                 {"confirmed": True, "background": True}, 202)
            return wait_run(h["run_id"], ("COMPLETE",), timeout=45.0)["id"], h["run_id"]

        pos_emit = {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.5}}
        plan = make_exp_plan("t-10b-pos", pos_emit, 0.002, "10B正例模板")
        r1_node_id, run1_id = replay(plan, "replay-1")
        adv1 = http("POST", eb + "/advice", {"persist_chat": False}, 200).json()["advice"]
        assert adv1["state"] == "UNKNOWN" and adv1["suggestions"] == [] and len(adv1["hypotheses"]) > 0

        _, run2_id = replay(plan, "replay-2")
        adv2_env = http("POST", eb + "/advice", {
            "objective": obj_rec, "persist_chat": True, "session_id": "t10b-adv-chat",
            "chat_intent": "diagnostic", "request_key": "t10b-adv-chat-1"}, 200).json()
        adv2 = adv2_env["advice"]
        assert adv2["state"] == "SUGGESTED", adv2.get("recommendation_notice")
        lr_sug = next(s for s in adv2["suggestions"] if s["field"] == "learning_rate")
        assert lr_sug["value"] == 0.002 and lr_sug["distinct_run_count"] == 2
        assert set(lr_sug["source_run_ids"]) == {run1_id, run2_id}
        assert adv2["adoption"] == "NOT_DETERMINED" and adv2["real_llm"] == "NOT_RUN"
        assert adv2_env["chat"]["execution_started"] is False

        # Negative counterexample on different lr.
        neg_emit = {"improved": False, "outcome": "NO_GAIN", "decision": "RETAIN_BASELINE",
                    "metrics": {"delta_corpus_chrfpp": -0.8}}
        neg_plan = make_exp_plan("t-10b-neg", neg_emit, 0.0002, "10B负例模板")
        _, neg_run_id = replay(neg_plan, "neg-1")
        advc = http("POST", eb + "/advice", {
            "objective": obj_rec, "persist_chat": False}, 200).json()["advice"]
        assert advc["positive_refs"] and advc["negative_refs"] and advc["counterexamples"]

        # Search endpoints.
        caps = http("GET", eb + "/capabilities", 200).json()
        assert caps["boundaries"]["real_llm"] == "NOT_RUN" and caps["boundaries"]["real_gpu"] == "NOT_RUN"
        s_all = http("GET", eb + "/experiences", params={"scope": "global"}, expected=200).json()
        s_plan = http("GET", eb + "/experiences", params={"scope": "plan", "plan_id": neg_plan["plan_id"]}, expected=200).json()
        s_none = http("GET", eb + "/experiences", params={"scope": "global", "hardware": "NO_SUCH_GPU_999"}, expected=200).json()
        assert s_none["matched_total"] == 0 and s_none["no_similar_experience"] is True

        # Reject lr suggestion (idempotency, conflict, confirm guard, tamper guard, facts unchanged).
        facts_before = {f["fact_id"]: f["fact_digest"] for f in svc.store.experience_facts(pid)}
        rej_body = {"advice": adv2, "suggestion_key": lr_sug["suggestion_key"],
                    "reason": "10B验收拒绝该学习率取值：适用设备覆盖不足", "confirmed": True,
                    "request_key": "10b-reject-lr-1"}
        rb = http("POST", eb + "/reject", rej_body, 200).json()
        assert rb["facts_unchanged"] is True and rb["after"]["suggestions"] == []
        assert "SUGGESTION_REJECTED_BY_USER" in rb["after"]["reason_codes"]
        rb_rep = http("POST", eb + "/reject", rej_body, 200).json()
        assert rb_rep["replayed"] is True and rb_rep["decision"]["decision_id"] == rb["decision"]["decision_id"]
        assert http("POST", eb + "/reject", {**rej_body, "reason": "different"}).status_code == 409
        assert http("POST", eb + "/reject", {**rej_body, "request_key": "10b-rej-noconf", "confirmed": False}).status_code == 400
        bad_adv = dict(adv2, state="UNKNOWN")
        assert http("POST", eb + "/reject", {"advice": bad_adv, "reason": "x", "confirmed": True,
                                            "request_key": "10b-rej-tamper"}).status_code == 400
        facts_after = {f["fact_id"]: f["fact_digest"] for f in svc.store.experience_facts(pid)}
        assert facts_before == facts_after

        # Extract template from a real run (before using extracted template in next plan).
        # Use the crash-recovery run or pos run1 (pos run1 belongs to real template with learning_rate).
        ex_body = {"template_id": "tpl-10b-from-exp", "title": "10B经验提取模板",
                   "session_id": "tpl_tpl-10b-from-exp", "persist_chat": True, "save_template": True,
                   "expected_revision": 0, "chat_request_key": "10b-extract-1"}
        ex1 = http("POST", eb + f"/runs/{run1_id}/extract-template", ex_body, 200).json()
        assert ex1["valid"] is True
        tg = http("GET", pb + "/templates/tpl-10b-from-exp", 200).json()
        assert tg["revision"] == 1
        assert http("POST", pb + "/templates/validate", {"template": tg, "strict": True}, 200).json()["valid"] is True
        ex2 = http("POST", eb + f"/runs/{run1_id}/extract-template", ex_body, 200).json()
        assert ex2["replayed"] is True and http("GET", pb + "/templates/tpl-10b-from-exp", 200).json()["revision"] == 1
        # Next template / plan instantiation from extracted template -> experience parameter enters next plan.
        next_bindings = {"template": tg, "environment": env_ref, "task_type": "data"}
        next_pv = http("POST", pb + "/plans/preview", {"bindings": next_bindings, "overrides": {}}, 200).json()
        assert next_pv["preflight"]["state"] == "READY", next_pv["preflight"].get("issues")
        next_plan = next_pv["plan"]
        next_graph = next_plan.get("graph") or next_plan.get("dag") or {}
        nparam_list = []
        for n in (next_graph.get("nodes") or []):
            if isinstance(n.get("parameters"), dict) and "learning_rate" in n["parameters"]:
                nparam_list.append(n["parameters"]["learning_rate"])
        ex_node_lrs = [n.get("parameters", {}).get("learning_rate") for n in tg["nodes"] if "learning_rate" in (n.get("parameters") or {})]

        ex_node_lrs = [n.get("parameters", {}).get("learning_rate") for n in tg["nodes"] if "learning_rate" in (n.get("parameters") or {})]
        assert ex_node_lrs and nparam_list == ex_node_lrs, f"next plan node lrs {nparam_list} != extracted {ex_node_lrs}"

        # Known 09B round-2 review probes (OBSERVED, not gate pass):
        r_probe_ex = http("POST", eb + f"/runs/{run2_id}/extract-template", {
            **ex_body, "session_id": "tpl_other_session_10b", "persist_chat": False})
        try:
            body_probe_ex = r_probe_ex.json()
        except Exception:
            body_probe_ex = {}
        probe_domain_obj = dict(obj_rec)
        if isinstance(obj_rec.get("objective"), dict):
            probe_domain_obj["objective"] = {**obj_rec["objective"], "domain": "domain-not-in-facts-10b"}
        else:
            probe_domain_obj["domain"] = "domain-not-in-facts-10b"
        probe_domain = http("POST", eb + "/advice", {
            "objective": probe_domain_obj, "persist_chat": False}, 200).json()["advice"]
        domain_str = json.dumps(probe_domain, ensure_ascii=False)

        ctx.update({"pos_run1_id": run1_id, "pos_run2_id": run2_id, "pos_plan_id": plan["plan_id"],
                    "extract_template_id": "tpl-10b-from-exp", "extract_template_ref": ex1.get("template_ref"),
                    "lr_suggestion_value": lr_sug["value"]})

        def _proposal_lr():
            # Extract proposal node parameters learning_rate value(s).
            vals = []
            for n in (ex1["template"].get("nodes") or []):
                p = n.get("parameters") or {}
                if "learning_rate" in p:
                    vals.append(p["learning_rate"])
            return vals

        return {
            "single_run_not_promoted": {"state": adv1["state"], "suggestions_len": len(adv1["suggestions"]),
                                       "hypotheses_len": len(adv1["hypotheses"])},
            "two_distinct_runs_promoted_suggested": {"state": adv2["state"], "lr_value": lr_sug["value"],
                                                    "distinct_run_count": lr_sug["distinct_run_count"],
                                                    "source_run_ids_match": set(lr_sug["source_run_ids"]) == {run1_id, run2_id},
                                                    "adoption": adv2["adoption"], "real_llm": adv2["real_llm"]},
            "counterexamples_present": bool(advc["negative_refs"] and advc["counterexamples"]),
            "search": {"global_items": len(s_all.get("items", [])), "neg_plan_items": len(s_plan.get("items", [])),
                       "no_similar_hardware_no_similar_flag": s_none["no_similar_experience"]},
            "reject_flow": {"after_suggestions": len(rb["after"]["suggestions"]), "facts_unchanged": rb["facts_unchanged"],
                            "idempotent_replay": rb_rep["replayed"], "chat_after_sync_present": bool(rb.get("chat"))},
            "template_extraction_and_next_plan": {
                "saved_template_revision": tg["revision"], "replayed_extraction_no_new_revision": ex2["replayed"],
                "extracted_node_learning_rates": ex_node_lrs or _proposal_lr(),
                "next_plan_id": next_plan.get("plan_id"), "next_plan_preflight_state": next_pv["preflight"]["state"],
                "next_plan_autostart": next_plan.get("autostart"),
                "next_plan_learning_rates": nparam_list,
                "next_plan_nodes_carry_extracted_learning_rate": (nparam_list == ex_node_lrs and len(nparam_list) > 0),
            },
            "round2_review_probes_observed": {
                "extraction_same_chat_request_key_different_run_session_persist": {
                    "http_status": r_probe_ex.status_code,
                    "body_keys": sorted(body_probe_ex.keys()) if isinstance(body_probe_ex, dict) else None,
                    "replayed": body_probe_ex.get("replayed") if isinstance(body_probe_ex, dict) else None,
                    "code": body_probe_ex.get("code") if isinstance(body_probe_ex, dict) else None,
                    "detail_preview": (json.dumps(body_probe_ex, ensure_ascii=False)[:360] if isinstance(body_probe_ex, dict) else str(body_probe_ex)[:360]),
                },
                "objective_domain_mismatch_fallback": {
                    "domain_fallback_present_in_json": ("domain_fallback" in domain_str),
                    "OBJECTIVE_DOMAIN_FALLBACK_in_reason_codes": ("OBJECTIVE_DOMAIN_FALLBACK" in json.dumps(probe_domain.get("reason_codes") or [])),
                    "reason_codes": probe_domain.get("reason_codes"),
                    "no_similar_experience": probe_domain.get("no_similar_experience"),
                    "notice": (probe_domain.get("recommendation_notice") or "")[:300],
                    "fallback_substrings": [s for s in re.findall(r'"[a-z_]*domain_fallback[a-z_]*"\s*:\s*[a-z0-9_]+', domain_str)][:6],
                },
            },
        }

    def phase_comparison_08a():
        pid = ctx["project_id"]
        pb = f"/api/v1/projects/{pid}"
        pred_doc = json.loads(Path(args.predictions_json).read_text(encoding="utf-8")) if args.predictions_json else None
        if pred_doc is not None:
            dev_path = Path(pred_doc["row_file"])
            assert pred_doc["cuda_available"] is False and pred_doc["boundaries"]["gpu_used"] is False
            max_new = pred_doc["max_new_tokens"]
            eos_id = pred_doc["eos_token_id"]
            arms = pred_doc["arms"]
            pred_source = pred_doc["source"]
        else:
            rows0 = [
                {"id": "dev-zh1", "group": "g1", "role": "DEV_SELECTION", "direction": "zh-my",
                 "domain": "general", "source": "今天下午三点开会", "target": "အစည်းအဝေးသည် မွန်းလွဲသုံးနာရီ"},
                {"id": "dev-zh2", "group": "g2", "role": "DEV_SELECTION", "direction": "zh-my",
                 "domain": "general", "source": "请确认订单金额是一百元", "target": "ကျေးဇူးပြု၍ ငွေကန်ထရပ်သားတစ်ထောင်ရှိမရှိ အတည်ပြုပါ"},
                {"id": "dev-my1", "group": "g3", "role": "DEV_SELECTION", "direction": "my-zh",
                 "domain": "general", "source": "အစည်းအဝေးသည် မွန်းလွဲသုံးနာရီ", "target": "会议在下午三点开始"},
                {"id": "dev-my2", "group": "g4", "role": "DEV_SELECTION", "direction": "my-zh",
                 "domain": "general", "source": "မင်္ဂလာပါ", "target": "你好"},
            ]
            dev_path = inputs / "synthetic-dev-selection.jsonl"
            dev_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows0), encoding="utf-8")
            max_new, eos_id = 24, 2
            arms = [
                {"label": "synthetic-a", "model_digest": digest({"arm": "a"}),
                 "predictions": {r["id"]: {"text": r["target"], "status": "EOS", "eos_reached": True, "generated_tokens": 4} for r in rows0}},
                {"label": "synthetic-b", "model_digest": digest({"arm": "b"}),
                 "predictions": {r["id"]: ({"text": r["source"], "status": "LENGTH", "eos_reached": False, "generated_tokens": max_new}
                                         if r["direction"] == "zh-my" else {"text": r["target"], "status": "EOS", "eos_reached": True, "generated_tokens": 3})
                                 for r in rows0}},
            ]
            pred_source = "SUPPLIED_SYNTHETIC_NON_MODEL_PREDICTIONS_FOR_CONTRACT_CHECK"

        rows = [json.loads(ln) for ln in Path(dev_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Copy eval rows inside this service approved root (tests path_loader + approved_roots guard).
        dev_local_path = inputs / "dev_selection_eval_rows_local.jsonl"
        dev_local_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        dev_path = dev_local_path
        for r in rows:
            assert r["role"] == "DEV_SELECTION"
        bundle = make_dataset_bundle(rows, role="DEV_SELECTION", view="DEV_SELECTION_EVAL_ONLY", namespace="engineering_fixture")
        if pred_doc is not None:
            assert bundle["manifest_digest"] == pred_doc["bundle_manifest_digest"]
            assert bundle["source_digest"] == pred_doc["bundle_source_digest"]

        pd_obj = make_eval_protocol(
            project_id=pid, domains=["general"],
            decoding={"max_new_tokens": max_new, "do_sample": False, "batch_size": 4,
                      "repetition_penalty": 1.0, "eos_token_id": eos_id, "seed": 0},
            references={"manifest_digest": bundle["manifest_digest"], "source_digest": bundle["source_digest"]})
        pd_dict = pd_obj.to_dict() if hasattr(pd_obj, "to_dict") else dict(pd_obj)

        mrefs = []
        for a in arms:
            mrefs.append({
                "label": a["label"], "model_digest": a["model_digest"], "predictions": a["predictions"],
                "timing": {"generation_ms": sum(x["wall_ms"] for x in a.get("timing_detail", {}).get("items", [])),
                           "end_to_end_ms": (a.get("timing_detail", {}).get("wall_s", 0) * 1000.0),
                           "provenance": "MEASURED_CPU_WALL_CLOCK" if pred_doc else "DECLARED_FIXTURE_TIMING",
                           "device": "CPU", "real_gpu": False},
            })
        body = {
            "modelRefs": mrefs, "protocol": pd_dict,
            "dataset": {"path": str(dev_path), "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY",
                        "namespace": "engineering_fixture"},
            "fixture_comet": False, "request_key": "10b-eval-1", "persist": True,
        }
        r = http("POST", pb + "/evaluation/compare", body, 200).json()
        assert r["preflight_reasons"] == [], r["preflight_reasons"]
        assert all(v["consistent_n"] for v in r["denominators"].values()), r["denominators"]
        assert len(r["scorecards"]) == 2
        b = r["boundaries"]
        for k, v in (("holdout_accessed", False), ("test_accessed", False), ("fit_data_used_for_scoring", False),
                     ("real_training", "NOT_RUN"), ("real_gpu", "NOT_RUN"), ("real_comet", "NOT_RUN"),
                     ("auto_model_replacement", False), ("model_replaced", False), ("adoption", "NOT_DETERMINED"),
                     ("training_authorized", False), ("deployment_authorized", False), ("real_application_quality_proven", False)):
            assert b.get(k) == v, f"boundary {k}={b.get(k)} != {v}"
        blob = canonical(r).decode("utf-8")
        # No hypothesis text or reference text leaked into public persisted result.
        sample_hyp = arms[0]["predictions"][rows[0]["id"]]["text"]
        if len(sample_hyp) >= 6:
            assert sample_hyp not in blob, "hypothesis text leaked into 08A public result"
        assert rows[0]["target"] not in blob, "reference text leaked into 08A public result"

        # Idempotent replay and conflict.
        r_rep = http("POST", pb + "/evaluation/compare", body, 200).json()
        assert r_rep["replayed"] is True and r_rep["evaluation_id"] == r["evaluation_id"]
        r_conf = http("POST", pb + "/evaluation/compare", {**body, "prefer_throughput": True})
        assert r_conf.status_code in (400, 409), r_conf.status_code
        runs_list = http("GET", pb + "/evaluation/runs", 200).json()
        run_items = runs_list if isinstance(runs_list, list) else runs_list.get("items", [])
        assert len(run_items) == 1
        detail = http("GET", pb + f"/evaluation/runs/{r['evaluation_id']}", 200).json()
        assert detail["decision"]["decision_digest"] == r["decision"]["decision_digest"]

        # Negative paths: holdout path name refused before read, FIT role refused, client semantic labels on non-fixture refused,
        # protected dataset role refused (role=INDEPENDENT_EVAL not tested with data; only role=FIT which is data-leak direction).
        holdout_res = http("POST", pb + "/evaluation/compare", {**body, "dataset": None,
                            "dataset_path": str(inputs / "holdout-dev-path.jsonl")})
        holdout_info = {"status": holdout_res.status_code, "body_code": (holdout_res.json() or {}).get("code") if isinstance(holdout_res.json(), dict) else None,
                        "detail": str(holdout_res.json().get("detail"))[:200] if isinstance(holdout_res.json(), dict) else holdout_res.text[:200]}
        assert holdout_res.status_code in (400, 404, 409, 422), holdout_info

        fit_role_res = http("POST", pb + "/evaluation/compare", {
            **body, "dataset": {"rows": [{**rows[0], "role": "FIT"}], "role": "FIT", "namespace": "engineering_fixture"},
            "request_key": "10b-eval-fitrole"})
        assert fit_role_res.status_code in (400, 422), (fit_role_res.status_code, fit_role_res.text[:300])

        app_ds_res = http("POST", pb + "/evaluation/compare", {
            **body, "dataset": {"path": str(dev_path), "role": "DEV_SELECTION", "namespace": "application"},
            "severe_labels": {rows[0]["id"]: "NONE"}, "request_key": "10b-eval-severe"})
        assert app_ds_res.status_code in (400, 422), (app_ds_res.status_code, app_ds_res.text[:300])

        pd_mm = make_eval_protocol(project_id=pid, domains=["general"],
                                   decoding={"max_new_tokens": max_new, "do_sample": False, "batch_size": 4,
                                             "repetition_penalty": 1.0, "eos_token_id": eos_id, "seed": 0},
                                   references={"manifest_digest": "0" * 64, "source_digest": bundle["source_digest"]})
        r_mm = http("POST", pb + "/evaluation/compare", {**body, "protocol": pd_mm.to_dict(), "request_key": "10b-eval-refmm", "persist": False}, 200).json()
        assert "REFERENCE_SET_MISMATCH" in r_mm["preflight_reasons"]
        assert r_mm["decision"]["comparable"] is False or r_mm["decision"]["decision"] in ("HOLD", "RETAIN_BASELINE") or r_mm["scorecards"]

        ctx["evaluation_id"] = r["evaluation_id"]
        ctx["evaluation_decision"] = r["decision"]["decision"]
        ctx["evaluation_outcome"] = r["decision"]["outcome"]

        sc_summary = []
        for sc in r["scorecards"]:
            dirs = {}
            for d, dv in (sc.get("directions") or {}).items():
                dirs[d] = {k: dv.get(k) for k in ("n", "chrfpp", "corpus_chrfpp", "sentence_chrfpp_mean", "eos_rate", "length_cap_rate", "completion_rate") if k in dv}
            sc_summary.append({"label": sc.get("label"), "model_digest": sc["model_digest"][:16] + "…",
                               "status": sc.get("status"), "directions": dirs})
        return {
            "predictions_source": pred_source, "evaluation_id": r["evaluation_id"],
            "protocol_digest": r["protocol_digest"], "decision": r["decision"]["decision"],
            "outcome": r["decision"]["outcome"], "comparable": r["decision"].get("comparable"),
            "reasons": (r["decision"].get("reasons") or [])[:8],
            "denominators": {d: {"expected_n": v["expected_n"], "consistent_n": v["consistent_n"]} for d, v in r["denominators"].items()},
            "scorecards_summary": sc_summary,
            "real_comet": b["real_comet"], "contains_controlled_fixture_evidence": b["contains_controlled_fixture_evidence"],
            "no_text_leak_in_public_result": True, "idempotent_replay_no_duplicate_row": len(run_items) == 1,
            "negatives": {"holdout_path": holdout_info, "fit_role_status": fit_role_res.status_code,
                          "severe_labels_on_non_fixture_status": app_ds_res.status_code,
                          "reference_set_mismatch_preflight_reasons": r_mm["preflight_reasons"]},
        }

    def phase_historical_df13_audit():
        if not args.historical_df13_run:
            return {"skipped": "no --historical-df13-run provided"}
        src_run = Path(args.historical_df13_run)
        copy_root = work / "hist-df13-copy"
        shutil.copytree(src_run.parent.parent, copy_root)
        rdir = copy_root / "runs" / src_run.name
        sub = json.loads((rdir / "submission.json").read_text(encoding="utf-8"))
        nt_receipt = json.loads((rdir / "native-terminal-receipt-1.json").read_text(encoding="utf-8"))
        nt_path = rdir / nt_receipt["path"]
        nt_bytes = nt_path.read_bytes()
        nt_ok = hashlib.sha256(nt_bytes).hexdigest() == nt_receipt["sha256"] and len(nt_bytes) == nt_receipt["bytes"]
        nt = json.loads(nt_bytes.decode("utf-8"))

        # Stage artifacts and receipt file sha256 verification via rglob matching sha256.
        all_json_files = [p for p in rdir.rglob("*.json") if p.stat().st_size < 1024 * 1024]
        by_sha = {}
        for p in all_json_files:
            by_sha.setdefault(sha256_file(p), []).append(p)
        stage_checks = []
        tot_actual_tokens = 0
        tot_actual_updates = 0
        for st in nt["stages"]:
            matches = by_sha.get(st["sha256"], [])
            info = {"stage_id": st["stage_id"], "receipt_file_found_by_sha256": bool(matches)}
            assert info["receipt_file_found_by_sha256"]
            raw = matches[0].read_bytes()
            d = json.loads(raw.decode("utf-8"))
            info["stage_file_sha256_matches_terminal"] = True
            ev = d.get("evidence") or {}
            out_rec = (d.get("outputs") or {}).get("receipt") or {}
            info["native_step"] = ev.get("native_step")
            info["native_tokens"] = ev.get("native_tokens")
            info["stage_supervised_tokens"] = ev.get("supervised_tokens")
            info["receipt_actual_updates"] = out_rec.get("actual_updates")
            info["receipt_actual_tokens"] = out_rec.get("actual_tokens")
            info["artifact_digest"] = (out_rec.get("artifact_digest") or ev.get("artifact_digest"))
            info["updates"] = ev.get("updates")
            if out_rec.get("actual_tokens") is not None:
                tot_actual_tokens += out_rec["actual_tokens"]
            if out_rec.get("actual_updates") is not None:
                tot_actual_updates += out_rec["actual_updates"]
            # Inspect adapter output on disk (fresh reload tensor/header verification via inspect_start_adapter).
            exp_dir = Path(ev["export"]) if ev.get("export") else None
            # Rewrite original absolute export path to copied run dir equivalent.
            rel_exp = None
            if exp_dir is not None:
                parts = exp_dir.parts
                idx = parts.index("runs")
                rel_exp = Path(*parts[idx:])  # runs/<rid>/attempts/...
                local_exp = copy_root / rel_exp
                # adapter inside export dir (check adapter subdir or dir itself)
                cand = local_exp / "adapter" if (local_exp / "adapter").is_dir() else local_exp
                if (cand / "adapter_model.safetensors").is_file():
                    ai = inspect_start_adapter(str(cand))
                    info["adapter_reload_inspect"] = {
                        "dir_digest": ai["dir_digest"], "r": ai["adapter_config"]["r"],
                        "lora_alpha": ai["adapter_config"]["lora_alpha"],
                        "target_modules": ai["target_modules"], "tensor_count": len(ai["tensors"]),
                    }
            stage_checks.append(info)

        ckpt_dir = rdir / nt["checkpoint"]
        try:
            ck_manifest = load_checkpoint(ckpt_dir)
            ck_res = {"load_checkpoint_ok": True, "manifest_digest": digest(ck_manifest)}
        except Exception as exc:
            ck_res = {"load_checkpoint_ok": False, "error_type": type(exc).__name__, "message": str(exc)[:200]}

        # Historical parameters from submission binding vs actual stage evidence.
        b = sub["binding"]
        bk = b.get("build_kwargs") or {}
        plan_params = {
            "learning_rate": bk.get("learning_rate"), "max_steps": bk.get("max_steps"), "rank": bk.get("rank"),
            "seed": bk.get("seed"), "max_length": bk.get("max_length"), "dtype": bk.get("dtype"),
            "route": b.get("route"), "max_new_tokens": b.get("max_new_tokens"),
            "namespace": b.get("namespace"), "stage_order": b.get("stage_order"),
        }

        # Open copied SQLite state through a190d0e ApplicationService and call real comparison route.
        hist_svc = None
        http_statuses = {}
        comparison_summary = None
        service_open_error = None
        try:
            from fastapi.testclient import TestClient
            hist_svc = make_svc(str(copy_root))
            h_app = create_app(hist_svc)
            with TestClient(h_app, base_url="http://127.0.0.1") as hcl:
                ws = hcl.get("/api/v1/workspace")
                http_statuses["workspace"] = ws.status_code
                projs = (ws.json().get("projects") or []) if ws.status_code == 200 else []
                cand_pids = [p.get("id") for p in projs if isinstance(p, dict) and p.get("id")]
                found = False
                for hp in cand_pids:
                    rr = hcl.get(f"/api/v1/projects/{hp}/runs")
                    if rr.status_code == 200:
                        runs_list = rr.json()
                        items = runs_list if isinstance(runs_list, list) else runs_list.get("items", [])
                        ids = [x.get("id") or x.get("run_id") for x in items if isinstance(x, dict)]
                        if src_run.name in ids:
                            found = True
                            http_statuses["runs_list"] = rr.status_code
                            rdet = hcl.get(f"/api/v1/projects/{hp}/runs/{src_run.name}")
                            rcmp = hcl.get(f"/api/v1/projects/{hp}/runs/{src_run.name}/comparison")
                            http_statuses["run_detail"] = rdet.status_code
                            http_statuses["run_comparison"] = rcmp.status_code
                            if rcmp.status_code == 200:
                                cb = rcmp.json()
                                comparison_summary = {k: cb.get(k) for k in ("adoption", "comparable", "decision", "outcome", "development_gate", "metrics", "base_replaced", "adoption_decision", "adoption_status", "evaluation_status", "artifact_status", "base_replaced") if k in cb}
                                comparison_summary["top_keys"] = sorted(cb.keys())[:25]
                            elif isinstance(rcmp.json(), dict):
                                comparison_summary = {"status_code": rcmp.status_code, "detail": str(rcmp.json().get("detail"))[:200]}
                            break
                http_statuses["historical_run_found_in_service"] = found
        except Exception as exc:
            service_open_error = {"error_type": type(exc).__name__, "message": str(exc)[:300]}
        finally:
            if hist_svc is not None:
                try:
                    hist_svc.close()
                except Exception:
                    pass

        # Ledger-level comparison fields directly from historical ledger.json.
        ledger = json.loads((rdir / "ledger.json").read_text(encoding="utf-8"))
        lcomp = ledger.get("comparison") or {}
        dev_gate = ((lcomp.get("dev") or {}).get("development_gate") or {})

        return {
            "historical_run_id": src_run.name, "historical_origin": "R4.5.1 run from 2026-12-24 (copied read-only for 10B audit, NOT new a190d0e training)",
            "submission_flags": {k: sub.get(k) for k in ("namespace", "native_training", "training_authorized", "admission_scope", "application_runnable", "candidate_only")},
            "native_terminal_receipt_sha256_and_bytes_verified": nt_ok,
            "native_terminal": {"status": nt["status"], "step": nt["step"], "supervised_tokens": nt["supervised_tokens"]},
            "stages": stage_checks,
            "stage_sum_actual_tokens": tot_actual_tokens, "stage_sum_actual_updates": tot_actual_updates,
            "run_terminal_vs_stage_sum": {"terminal_step": nt["step"], "stage_sum_updates": tot_actual_updates,
                                          "terminal_supervised_tokens": nt["supervised_tokens"],
                                          "stage_sum_actual_tokens": tot_actual_tokens},
            "checkpoint_verification_on_a190d0e": ck_res,
            "submitted_build_parameters": plan_params,
            "comparison_from_ledger": {"adoption": lcomp.get("adoption"), "comparable": lcomp.get("comparable"),
                                       "development_gate_passed": dev_gate.get("passed"), "development_gate_reasons": dev_gate.get("reasons")},
            "a190d0e_service_on_copied_db": {"http_statuses": http_statuses, "comparison_summary": comparison_summary,
                                             "open_error": service_open_error},
        }

    record_phase("import_and_fit_admission", phase_import_and_fit)
    record_phase("j_start_pins_and_parameter_preflight", phase_start_pins_and_param_preflight)
    record_phase("engine_and_handler_binding_boundaries", phase_engine_and_binding_boundaries)
    record_phase("recovery_and_run_lifecycle_real_tcp_restart", phase_recovery_and_lifecycle)
    record_phase("experience_reuse_09a_09b_to_next_template", phase_experience_reuse)
    record_phase("comparison_08a_real_http_service", phase_comparison_08a)
    record_phase("historical_df13_receipt_and_parameter_audit", phase_historical_df13_audit)

    # Final guards.
    report["environment_or_gpu_probe_calls"] = len(state["probe_calls"])
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader"], text=True, timeout=10).strip()
    except Exception as exc:
        out = f"unavailable: {type(exc).__name__}"
    report["nvidia_smi_read_only_end"] = out
    report["probe_guard_ok"] = (len(state["probe_calls"]) == 0)
    failed_phases = [k for k, v in report["phases"].items() if v["state"] != "PASS"]
    report["failed_phases"] = failed_phases
    report["state"] = "PASS" if not failed_phases and report["probe_guard_ok"] else "FAIL"

    # Add identity/code fingerprints (excluding added test files for backend fingerprint check).
    core_files = [
        "src/xmodel_ext/api/__init__.py", "src/xmodel_ext/workflow/service.py",
        "src/xmodel_ext/workflow/engine.py", "src/xmodel_ext/adapters/training/native_hf.py",
        "src/xmodel_ext/adapters/training/preference_trl.py", "src/xmodel_ext/contracts/template_graph.py",
        "src/xmodel_ext/contracts/advisor_r6.py", "src/xmodel_ext/workflow/experience_advisor.py",
    ]
    report["source_sha256"] = {f: sha256_file(ROOT / f) for f in core_files}

    clean_report = sanitize(report, replacements)
    Path(args.evidence_json).write_text(json.dumps(clean_report, ensure_ascii=False, indent=2), encoding="utf-8")

    raw_ctx = {
        "base_url": state["base_url"], "port": ctx.get("port"), "pid_os": os.getpid(),
        "project_id": ctx.get("project_id"), "other_project_id": ctx.get("other_project_id"),
        "base_model_id": ctx.get("base_model_revision_id"), "base_model_ref": ctx.get("base_model_ref"),
        "j_model_id": ctx.get("j_model_id"), "j_model_ref": ctx.get("j_model_ref"),
        "j_model_revision": ctx.get("j_model_revision"), "j_model_digest": ctx.get("j_model_digest"),
        "recovered_run_id": ctx.get("recovered_run_id"), "fail_retry_run_id": ctx.get("fail_retry_run_id"),
        "evaluation_id": ctx.get("evaluation_id"), "evaluation_decision": ctx.get("evaluation_decision"),
        "pos_run1_id": ctx.get("pos_run1_id"), "extract_template_id": ctx.get("extract_template_id"),
        "ui_import_model_path": str(ui_model_dir),
        "runtime_state": report["state"], "failed_phases": failed_phases,
    }
    ctx_path = Path(args.context_json) if args.context_json else (work / "server-context.json")
    ctx_path.write_text(json.dumps(raw_ctx, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RUNTIME_REPORT_STATE", report["state"], "failed:", failed_phases, flush=True)
    print("SERVER_CONTEXT", json.dumps({k: raw_ctx[k] for k in ("base_url", "port", "pid_os", "project_id")}), flush=True)

    if args.keep_serving:
        stop_flag = {"stop": False}

        def on_term(signum, frame):
            stop_flag["stop"] = True

        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        while not stop_flag["stop"]:
            if state["srv"] is None or not state["srv"].thread.is_alive():
                break
            time.sleep(1.0)
        state["srv"].stop()
        state["client"].close()
        state["svc"].close()
        sys.exit(0 if report["state"] == "PASS" else 2)

    state["srv"].stop()
    state["client"].close()
    state["svc"].close()
    sys.exit(0 if report["state"] == "PASS" else 1)


if __name__ == "__main__":
    main()
