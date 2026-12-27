"""Real Chromium 1280/390 journey for R6 08B candidate registration, merge, Q4/Q8 and lineage.

Mounts the UNMODIFIED formal component `CandidateModelsPanel` from
apps/web/src/models/CandidateModelsPanel.tsx (Vite production bundle written ONLY to
this run's temp work dir — apps/web/dist is never read or overwritten), served
same-origin by a REAL FastAPI ApplicationService (`create_app(svc)`) with our
`create_candidate_router` included on the app instance (no edits to api/__init__.py,
service.py, RunWorkbench.tsx or api.ts). Backed by real SQLite databases, real tiny
Qwen3 CPU weights, real PEFT LoRA trained 4 CPU steps, real onednn INT8 PTQ, real
GGUF Q4_0 pack/reload/dequantize and real subprocess reloads.

Zero route mocks, zero network downloads, zero GPU, zero holdout.

Usage:
  python tests/ui/integration/r6_08b_browser.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-browser-r1 \
      [--chromium path/to/chrome.exe] [--widths 1280,390]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn
from fastapi import Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from xmodel_ext.adapters.training import _files
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.api import create_app
from xmodel_ext.models.registry.candidates import CandidateModelService, create_candidate_router
from xmodel_ext.models.registry import ModelImportRegistry
from xmodel_ext.workflow.service import ApplicationService

WORDS = [
    "[UNK]", "[PAD]", "[EOS]", "hello", "world", "model", "merge", "q4",
    "q8", "quant", "lora", "cpu", "translate", "zh", "my", "base",
]
DEFAULT_NAME_WORDS = {1280: "候选甲-1280", 390: "候选乙-390"}


def _find_chromium(explicit=None) -> str:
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
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    candidates.append(Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    raise SystemExit("No Chromium/Chrome binary found")


def _make_base_and_adapter(src_root: Path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(1)
    vocab = {w: i for i, w in enumerate(WORDS)}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")

    base_dir = src_root / "base-qwen3"
    base_dir.mkdir(parents=True, exist_ok=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        cfg = Qwen3Config(vocab_size=len(WORDS), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                          pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=False)
        model = Qwen3ForCausalLM(cfg).cpu().eval()
    model.config._name_or_path = str(base_dir.resolve())
    model.save_pretrained(base_dir, safe_serialization=True)
    tok.save_pretrained(base_dir)
    del model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        m = AutoModelForCausalLM.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False, dtype=torch.float32).cpu()
        lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                          bias="none", task_type="CAUSAL_LM")
        pm = get_peft_model(m, lcfg)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=0.03)
    pairs = [("hello world", "model merge"), ("model q4", "q8 quant"), ("merge lora", "cpu reload")]
    seqs = [tok(s + " " + t, add_special_tokens=False, return_tensors="pt")["input_ids"] for s, t in pairs]
    losses = []
    for _ in range(4):
        opt.zero_grad()
        tot = 0.0
        for ids in seqs:
            loss = pm(input_ids=ids, labels=ids).loss
            loss.backward()
            tot += float(loss.detach())
        opt.step()
        losses.append(tot / len(seqs))
    pm.eval()
    adp_dir = src_root / "lora-adapter"
    adp_dir.mkdir(parents=True, exist_ok=False)
    pm.save_pretrained(adp_dir, safe_serialization=True)
    tok.save_pretrained(adp_dir)
    return base_dir, adp_dir, losses


def _write_mount_bundle(mount_src: Path, mount_dist: Path) -> None:
    mount_src.mkdir(parents=True, exist_ok=True)
    comp = (REPO_ROOT / "apps/web/src/models/CandidateModelsPanel.tsx").as_posix()
    main_tsx = f"""
import "antd/dist/reset.css";
import React, {{useEffect, useState}} from "react";
import {{createRoot}} from "react-dom/client";
import {{CandidateModelsPanel}} from "{comp}";
import type {{ModelRef}} from "{(REPO_ROOT / 'apps/web/src/models/types.ts').as_posix()}";

type Meta = {{project_id: string; adapter_path: string; parent_ref: ModelRef}};

function MountApp(): React.ReactElement {{
  const [meta, setMeta] = useState<Meta | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [navTarget, setNavTarget] = useState<string | null>(null);
  const pid = new URLSearchParams(window.location.search).get("project") || "";

  useEffect(() => {{
    let cancelled = false;
    const ctrl = new AbortController();
    fetch("/__08b/meta?project=" + encodeURIComponent(pid), {{signal: ctrl.signal}})
      .then(r => {{ if (!r.ok) throw new Error("meta HTTP " + r.status); return r.json(); }})
      .then((m: Meta) => {{ if (!cancelled) setMeta(m); }})
      .catch((e: unknown) => {{ if (!cancelled) setErr(e instanceof Error ? e.message : String(e)); }});
    return () => {{ cancelled = true; ctrl.abort(); }};
  }}, [pid]);

  return (
    <main style={{{{maxWidth: "min(1180px, 100%)", margin: "0 auto", padding: "10px", boxSizing: "border-box"}}}} data-testid="browser-harness-root">
      <header style={{{{marginBottom: 10}}}}>
        <h1 style={{{{fontSize: 18, margin: "0 0 4px"}}}}>R6 08B 正式组件 CandidateModelsPanel 挂载验证（真实 FastAPI + SQLite + CPU 量化，无 mock）</h1>
        <p style={{{{fontSize: 12, color: "#555", margin: 0}}}}>
          挂载位置说明：按 apps/web/src/models/CANDIDATE_MOUNT.md 的 props 契约独立挂载正式组件（共享入口由协调者后续接入，此处不改 App/ToolWorkspace/ModelsPage）。
        </p>
      </header>
      {{err && <div data-testid="meta-error" style={{{{color: "red"}}}}>{{err}}</div>}}
      {{!meta && !err && <div data-testid="meta-loading">loading meta...</div>}}
      {{meta && (
        <>
          <CandidateModelsPanel
            projectId={{meta.project_id}}
            initialForm={{{{adapterPath: meta.adapter_path, parentRef: meta.parent_ref}}}}
            initialSlot="browser-slot"
            onOpenModelRevision={{(ref: ModelRef) => setNavTarget(ref.id + "@" + String(ref.revision) + ":" + String(ref.digest))}}
          />
          <div data-testid="harness-nav-target" style={{{{fontSize: 12, marginTop: 8, wordBreak: "break-all"}}}}>{{navTarget ?? "NO_NAV_CALLBACK"}}</div>
        </>
      )}}
    </main>
  );
}}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <MountApp />
  </React.StrictMode>,
);
"""
    (mount_src / "main.tsx").write_text(main_tsx, encoding="utf-8")
    (mount_src / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>R6 08B Candidate Models</title></head>"
        '<body><div id="root"></div><script type="module" src="/main.tsx"></script></body></html>',
        encoding="utf-8",
    )
    nm = (REPO_ROOT / "apps/web/node_modules").as_posix()
    vite_cfg = f"""
export default {{
  root: {json.dumps(mount_src.as_posix())},
  base: "/",
  esbuild: {{jsx: "automatic"}},
  define: {{"process.env.NODE_ENV": '"production"'}},
  resolve: {{
    alias: [
      {{find: "react-dom", replacement: {json.dumps(nm + "/react-dom")}}},
      {{find: "react", replacement: {json.dumps(nm + "/react")}}},
      {{find: "antd", replacement: {json.dumps(nm + "/antd")}}},
    ],
    modules: [{json.dumps(nm)}, "node_modules"],
    dedupe: ["react", "react-dom"],
  }},
  build: {{
    outDir: {json.dumps(mount_dist.as_posix())},
    emptyOutDir: true,
    rollupOptions: {{input: {json.dumps((mount_src / "index.html").as_posix())}}},
  }},
  logLevel: "warn",
}};
"""
    (mount_src / "vite.config.mjs").write_text(vite_cfg, encoding="utf-8")
    vite_js = REPO_ROOT / "apps/web/node_modules/vite/bin/vite.js"
    node_exe = shutil.which("node.exe") or shutil.which("node") or "node"
    proc = subprocess.run(
        [node_exe, str(vite_js), "build", "--config", str(mount_src / "vite.config.mjs")],
        cwd=str(mount_src), capture_output=True, text=True, timeout=300, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise SystemExit(f"Vite mount build failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")


def _check_checkbox(locator):
    if locator.evaluate("el => el.tagName === 'INPUT'"):
        locator.check()
    else:
        locator.locator('input[type="checkbox"]').first.check()


def _uncheck_checkbox(locator):
    if locator.evaluate("el => el.tagName === 'INPUT'"):
        locator.uncheck()
    else:
        locator.locator('input[type="checkbox"]').first.uncheck()


def _fill_inputnumber(page, test_id: str, value: str):
    loc = page.get_by_test_id(test_id)
    inner = loc.locator("input").first
    target = inner if inner.count() > 0 else loc
    target.fill(value)
    target.press("Tab")
    got = target.input_value()
    assert float(got) == float(value), f"InputNumber {test_id} value {got} != {value}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True, help="New empty/non-existent work dir under 08b-*")
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    args = parser.parse_args()

    work = args.work.expanduser().resolve()
    if work.exists():
        raise SystemExit("--work must be a new non-existent dir: " + str(work))
    work.mkdir(parents=True, exist_ok=False)
    for sub in ("tmp", "downloads", "evidence"):
        (work / sub).mkdir()
    os.environ["TEMP"] = str(work / "tmp")
    os.environ["TMP"] = str(work / "tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    widths = [int(w.strip()) for w in args.widths.split(",") if w.strip()]
    for w in widths:
        if w <= 0:
            raise SystemExit("width must be positive")

    evidence_dir = work / "evidence"
    report = {
        "schema": "xmodel-ext-r6-08b-browser-report-v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(work),
        "mount_kind": "Formal unmodified CandidateModelsPanel compiled by Vite to temp mount-dist; real create_app(svc) FastAPI + create_candidate_router; real SQLite + CPU quantization",
        "mock_routes_used": False,
        "gpu_used": False, "downloads_used": False, "holdout_used": False,
        "checks": [], "width_runs": {}, "errors": [],
    }

    def C(name, ok, detail=""):
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"CHECK FAILED: {name} :: {detail}")
        print(f"CHECK PASS {name} {str(detail)[:140]}", flush=True)

    base_dir, adp_dir, train_losses = _make_base_and_adapter(work / "src-assets")
    base_files_initial = _files(base_dir)

    svc = ApplicationService(str(work / "app-state"), approved_roots=[str(work)])
    meta_by_project = {}

    for w in widths:
        p_row = svc.store.create_project(f"08B 浏览器项目 {w}", "translation")
        pid = p_row["id"]
        pv = svc.import_preview(pid, "model", str(base_dir), artifact_kind="BASE_WEIGHTS", license="apache-2.0")
        base_rev = svc.import_commit(pid, "model", pv["preview_digest"], model_id=f"browser-base-{w}",
                                     id=f"baseModel{w}", request_key=f"browser-imp-base-{w}")
        meta_by_project[pid] = {
            "width": w, "project_id": pid, "adapter_path": str(adp_dir.resolve()),
            "base_model_dir": str(base_dir.resolve()),
            "parent_ref": {"project_id": pid, "kind": "model", "id": base_rev["id"],
                           "revision": base_rev["revision"], "digest": base_rev["digest"]},
            "default_name": DEFAULT_NAME_WORDS.get(w, f"候选-{w}"),
        }

    # Other project for cross-project isolation check.
    other_pid = svc.store.create_project("08B 相邻项目（跨项目隔离）", "translation")["id"]

    cand_service = CandidateModelService(
        svc._model_import_registry(), work / "candidate-assets",
        authorize_project=lambda p: p in meta_by_project or p == other_pid,
    )
    report["meta_by_project"] = meta_by_project

    mount_src = work / "mount-src"
    mount_dist = work / "mount-dist"
    print("Building CandidateModelsPanel temp Vite bundle...", flush=True)
    _write_mount_bundle(mount_src, mount_dist)

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))

    def _project_allowed(pid: str) -> bool:
        return pid in meta_by_project or pid == other_pid

    app.include_router(create_candidate_router(cand_service, authorize_project=_project_allowed))

    @app.get("/__08b/meta", include_in_schema=False)
    def meta_ep(project: str):
        m = meta_by_project.get(project)
        if not m:
            return Response(content=json.dumps({"detail": "unknown project"}), status_code=404, media_type="application/json")
        return m

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    if (mount_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(mount_dist / "assets")), name="r608b-mount-assets")

    @app.get("/", include_in_schema=False)
    def root_page():
        return FileResponse(str(mount_dist / "index.html"))

    # Pre-flight same-origin route sanity via TestClient before Chromium starts.
    tc = TestClient(app, base_url="http://127.0.0.1")
    p0 = meta_by_project[meta_by_project.keys().__iter__().__next__()]["project_id"]
    r_ov = tc.get(f"/api/v1/projects/{p0}/candidate-models")
    C("preflight_overview_http_200", r_ov.status_code == 200, f"status={r_ov.status_code}")
    C("preflight_index_html", tc.get("/").status_code == 200)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    base_url = f"http://127.0.0.1:{port}"

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, name="r608b-uvicorn", daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("uvicorn server did not start")

    try:
        chromium_exe = _find_chromium(args.chromium)
        report["chromium_executable_name"] = Path(chromium_exe).name
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chromium_exe, headless=True, args=["--disable-gpu", "--no-sandbox"])
            report["chromium_version"] = browser.version
            try:
                for w in widths:
                    wr = _run_width_journey(browser, base_url, w, meta_by_project, other_pid, cand_service, svc, work, evidence_dir, C)
                    report["width_runs"][str(w)] = wr
                    report["base_files_unchanged_so_far"] = _files(base_dir) == base_files_initial
            finally:
                browser.close()
    except Exception as exc:
        import traceback
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()[-6000:]
        report["completed"] = False
    finally:
        server.should_exit = True
        thread.join(timeout=20)

    report["base_files_unchanged_end"] = _files(base_dir) == base_files_initial
    report["base_model_replaced"] = False
    report["completed"] = not report["errors"] and all(c["ok"] for c in report["checks"])
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = {
        "checks_total": len(report["checks"]),
        "checks_passed": sum(1 for c in report["checks"] if c["ok"]),
        "checks_failed": sum(1 for c in report["checks"] if not c["ok"]),
    }
    report["report_digest"] = digest({k: v for k, v in report.items() if k != "report_digest"})
    out_json = evidence_dir / "browser-report.json"
    out_json.write_bytes(canonical(report))
    print("BROWSER_REPORT", out_json)
    print("BROWSER_SUMMARY", json.dumps(report["summary"], ensure_ascii=False), "completed", report["completed"])
    if not report["completed"]:
        print("ERRORS", report["errors"])
        return 1
    return 0


def _run_width_journey(browser, base_url, w, meta_by_project, other_pid, cand_service, svc, work, evidence_dir, C):
    from playwright.sync_api import sync_playwright  # noqa: F401
    m = next(v for v in meta_by_project.values() if v["width"] == w)
    pid = m["project_id"]
    ov_base = f"{base_url}/api/v1/projects/{pid}/candidate-models"
    model_name = m["default_name"]

    ctx = browser.new_context(viewport={"width": w, "height": 900}, accept_downloads=True, device_scale_factor=1)
    page = ctx.new_page()
    page.set_default_timeout(90000)

    console_errors = []
    page_errors = []
    failed_requests = []
    external_requests = []
    api_error_responses = []
    transform_posts = []

    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))

    def on_req(req):
        u = req.url
        if not (u.startswith(base_url + "/") or u.startswith("data:") or u.startswith("blob:")):
            external_requests.append(u)
        if u.endswith("/candidate-models/transform") and req.method == "POST":
            transform_posts.append({"url": u, "body": req.post_data})

    def on_resp(resp):
        u = resp.url
        if "/api/" in u and resp.status >= 400:
            api_error_responses.append({"status": resp.status, "method": resp.request.method, "path": u.split("/api/")[-1]})

    page.on("request", on_req)
    page.on("response", on_resp)
    page.on("requestfailed", lambda req: failed_requests.append({"url": req.url, "error": req.failure}))

    prefix = f"{w}-"
    width_stats = {"width": w, "project_id": pid, "viewport_inner_width": page.evaluate("window.innerWidth")}
    C(f"{prefix}viewport_inner_width_matches", width_stats["viewport_inner_width"] == w, width_stats["viewport_inner_width"])

    def overflow(tag):
        sw = page.evaluate("({doc: document.documentElement.scrollWidth, body: document.body.scrollWidth, win: window.innerWidth})")
        ok = sw["doc"] <= sw["win"] and sw["body"] <= sw["win"]
        C(f"{prefix}no_horizontal_overflow_{tag}", ok, json.dumps(sw))

    try:
        page.goto(f"{base_url}/?project={encodeURIComponent_py(pid)}", wait_until="domcontentloaded", timeout=60000)
        page.get_by_test_id("candidate-models-panel").wait_for(state="visible")
        page.get_by_test_id("candidate-empty-overview").wait_for(state="visible", timeout=30000)
        C(f"{prefix}initial_empty_from_real_db", True)
        overflow("empty_initial")

        # 1. Fill candidate name (real typing) and select known base via clickable base tag.
        page.get_by_test_id("candidate-form-name").fill(model_name)
        page.get_by_test_id("candidate-form-adapter-path").fill(m["adapter_path"])
        page.get_by_test_id("known-base-tag").first.click()
        parent_val = page.get_by_test_id("candidate-form-parent-id").input_value()
        C(f"{prefix}known_base_tag_pins_parent", parent_val == m["parent_ref"]["id"], parent_val)

        # 2. Missing parent failure in browser (project HAS base A, but missing ref must not fall back).
        page.get_by_test_id("candidate-form-parent-id").fill("missingBaseEntity")
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("failure-code")).to_have_text("PARENT_NOT_FOUND", timeout=60000)
        expect(page.get_by_test_id("failure-base-unchanged")).to_contain_text("true")
        expect(page.get_by_test_id("candidate-empty-overview")).to_be_visible()
        C(f"{prefix}missing_parent_fail_closed_ui", True, "PARENT_NOT_FOUND + base_unchanged=true + still empty")
        overflow("missing_parent_error")

        # Restore base via known tag.
        page.get_by_test_id("known-base-tag").first.click()

        # 3. Merge inequivalence via real merge_scale_multiplier=2.
        _fill_inputnumber(page, "candidate-form-merge-scale", "2")
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("failure-code")).to_have_text("MERGE_NOT_EQUIVALENT", timeout=60000)
        expect(page.get_by_test_id("failure-metrics")).to_contain_text("mean_abs_error")
        expect(page.get_by_test_id("failure-base-unchanged")).to_contain_text("true")
        expect(page.get_by_test_id("failure-published-count")).to_contain_text("0")
        expect(page.get_by_test_id("candidate-empty-overview")).to_be_visible()
        C(f"{prefix}merge_inequivalence_rejected_ui", True, page.get_by_test_id("failure-metrics").inner_text()[:120])
        overflow("merge_error")

        # 4. Q4 quantization degradation via strict zero MAE bound.
        _fill_inputnumber(page, "candidate-form-merge-scale", "1")
        _check_checkbox(page.get_by_test_id("candidate-form-strict-q4"))
        page.get_by_test_id("candidate-new-request-key").click()
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("failure-code")).to_have_text("QUANTIZATION_DEGRADATION", timeout=90000)
        expect(page.get_by_test_id("failure-stage")).to_have_text("Q4")
        expect(page.get_by_test_id("failure-metrics")).to_contain_text("mean_abs_error")
        expect(page.get_by_test_id("failure-base-unchanged")).to_contain_text("true")
        expect(page.get_by_test_id("candidate-empty-overview")).to_be_visible()
        C(f"{prefix}q4_degradation_atomic_rollback_ui", True, page.get_by_test_id("failure-metrics").inner_text()[:120])
        _uncheck_checkbox(page.get_by_test_id("candidate-form-strict-q4"))
        page.get_by_test_id("candidate-new-request-key").click()
        overflow("q4_degradation_error")

        # 4b. Real preflight UI button -> server metadata-only preflight endpoint lists supported/default precisions.
        page.get_by_test_id("candidate-preflight-precision-btn").click()
        expect(page.get_by_test_id("precision-preflight-result")).to_be_visible(timeout=30000)
        expect(page.get_by_test_id("preflight-supported-precisions")).to_contain_text("FP16, Q8, Q4")
        expect(page.get_by_test_id("preflight-default-precisions")).to_contain_text("FP16, Q8, Q4")
        C(f"{prefix}preflight_ui_lists_supported_default_precisions", True,
          page.get_by_test_id("preflight-supported-precisions").inner_text())
        overflow("preflight_result")

        # 5. Successful MERGE deriving FP16 + Q8 + Q4 — double click must issue exactly ONE POST.
        posts_before = len(transform_posts)
        page.get_by_test_id("candidate-submit-transform").dblclick()
        expect(page.get_by_test_id("candidate-notice")).to_contain_text("原子发布", timeout=120000)
        page.get_by_test_id("candidate-detail").wait_for(state="visible", timeout=60000)
        expect(page.get_by_test_id("candidate-detail-precision")).to_contain_text("FP16", timeout=60000)
        posts_delta = len(transform_posts) - posts_before
        C(f"{prefix}double_click_single_transform_post", posts_delta == 1, f"post_delta={posts_delta}")

        # Official existing 02A list_models and 02B model detail routes see 08B revisions without modifications.
        api_resp = page.request.get(f"{base_url}/api/v1/projects/{encodeURIComponent_py(pid)}/models")
        models_items = api_resp.json()["items"]
        # base + adapter + FP16 + Q8 + Q4 = 5 current ModelRevisions
        C(f"{prefix}official_02a_models_list_includes_derived", len(models_items) == 5, f"count={len(models_items)}")

        ov_now = page.request.get(ov_base).json()
        items = ov_now["items"]
        by_prec = {}
        for it in items:
            by_prec.setdefault(it["precision"], it)
        C(f"{prefix}four_precisions_in_overview", set(by_prec) >= {"ADAPTER", "FP16", "Q8", "Q4"}, list(by_prec.keys()))

        # Select Q4 candidate in UI list and verify real metrics + Q4 boundaries.
        q4_item_loc = page.locator('[data-testid="candidate-item"]').filter(has_text="Q4 (GGUF Q4_0)").first
        q4_item_loc.locator("button").first.click()
        expect(page.get_by_test_id("candidate-detail-precision")).to_contain_text("Q4", timeout=60000)
        expect(page.get_by_test_id("metric-q4_tensor_count")).to_have_text("14", timeout=30000)
        expect(page.get_by_test_id("metric-q4_bits_per_weight")).to_have_text("4.5")
        expect(page.get_by_test_id("metric-packed_bytes_verified")).to_have_text("true")
        expect(page.get_by_test_id("metric-llama_runtime")).to_have_text("NOT_RUN")
        expect(page.get_by_test_id("metric-native_q4_kernel")).to_have_text("false")
        expect(page.get_by_test_id("metric-reload_max_abs_error")).to_have_text("0")
        C(f"{prefix}q4_real_metrics_and_not_run_boundaries_shown", True)

        # Open embedded official 02B Card and Lineage sections and verify no rejected edges/cycles.
        for summary_text in ("02B 模型 Card / 层精度 / 量化头部详情（复用正式组件）", "02B 血缘节点 / 边表 / 拒绝与环检查（复用正式组件）"):
            page.locator("summary").filter(has_text=summary_text).first.click()
        page.get_by_test_id("lineage-section").wait_for(state="visible", timeout=30000)
        expect(page.get_by_test_id("lineage-complete-banner")).to_be_visible()
        C(f"{prefix}embedded_02b_lineage_complete_no_rejected", page.get_by_test_id("rejected-edges-section").count() == 0)
        # Close them again for compact screenshots (layout verified above).
        for summary_text in ("02B 模型 Card / 层精度 / 量化头部详情（复用正式组件）", "02B 血缘节点 / 边表 / 拒绝与环检查（复用正式组件）"):
            page.locator("summary").filter(has_text=summary_text).first.click()
        overflow("q4_detail_open")

        # Official unmodified 02B GET /models/{id} returns ModelDetail with resolved lineage and bits=4.
        q4_meta = by_prec["Q4"]
        r_off = page.request.get(f"{base_url}/api/v1/projects/{encodeURIComponent_py(pid)}/models/{encodeURIComponent_py(q4_meta['id'])}"
                                 f"?revision={q4_meta['revision']}&digest={q4_meta['digest']}")
        C(f"{prefix}official_02b_detail_http_200", r_off.status == 200, f"status={r_off.status}")
        off_detail = r_off.json()
        C(f"{prefix}official_02b_detail_serves_q4_lineage",
          off_detail.get("card", {}).get("quantization", {}).get("bits") == 4
          and off_detail.get("lineage", {}).get("base_state") == "RESOLVED"
          and off_detail.get("lineage", {}).get("base_ref", {}).get("id") == m["parent_ref"]["id"],
          str(off_detail.get("lineage", {}).get("base_ref")))

        # 6. Trial / manual adoption / export separation on Q4.
        expect(page.get_by_test_id("candidate-trial-state")).to_have_text("NO_VERIFIED_RECEIPT")
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text("NONE")
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("0")
        C(f"{prefix}adopt_and_export_initially_disabled",
          page.get_by_test_id("candidate-adopt-btn").is_disabled() and page.get_by_test_id("candidate-export-btn").is_disabled())

        # 6a. Trial in real subprocess (mode new_process preselected).
        page.get_by_test_id("candidate-trial-btn").click()
        expect(page.get_by_test_id("candidate-trial-state")).to_have_text("VERIFIED_RECEIPT", timeout=120000)
        expect(page.get_by_test_id("candidate-trial-count")).to_have_text("1")
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text("NONE")
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("0")
        C(f"{prefix}trial_new_process_does_not_adopt_or_export", True,
          "trial=" + page.get_by_test_id("candidate-last-trial-reload-max").inner_text())

        # 6b. Manual adopt Q4 only — checkbox enables adopt but NOT export.
        _check_checkbox(page.get_by_test_id("candidate-adopt-confirm"))
        C(f"{prefix}adopt_checkbox_does_not_enable_export",
          (not page.get_by_test_id("candidate-adopt-btn").is_disabled()) and page.get_by_test_id("candidate-export-btn").is_disabled())
        page.get_by_test_id("candidate-adopt-btn").click()
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text(q4_meta["digest"], timeout=60000)
        expect(page.get_by_test_id("candidate-adoption-seq")).to_have_text("1")
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("0")
        C(f"{prefix}manual_adopt_does_not_export", True, "adopted Q4 digest, exports still 0")

        # 6c. Export Q4 only — separate checkbox/button — adoption unchanged; real browser download bytes verified.
        _check_checkbox(page.get_by_test_id("candidate-export-confirm"))
        C(f"{prefix}export_checkbox_independent", not page.get_by_test_id("candidate-export-btn").is_disabled())
        page.get_by_test_id("candidate-export-btn").click()
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("1", timeout=60000)
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text(q4_meta["digest"])
        expect(page.get_by_test_id("candidate-adoption-seq")).to_have_text("1")
        C(f"{prefix}export_does_not_change_adoption", True)

        dl_btn = page.get_by_test_id("candidate-export-download").first
        with page.expect_download(timeout=30000) as dl_info:
            dl_btn.click()
        dl = dl_info.value
        dl_target = work / "downloads" / f"q4-{w}-model.gguf"
        dl.save_as(str(dl_target))
        q4_source_file = Path(cand_service.registry.get_model(pid, q4_meta["id"], revision=q4_meta["revision"])["path"]) / "model.gguf"
        sha_dl = hashlib.sha256(dl_target.read_bytes()).hexdigest()
        sha_src = hashlib.sha256(q4_source_file.read_bytes()).hexdigest()
        C(f"{prefix}browser_download_bytes_sha256_verified", sha_dl == sha_src and sha_dl != "", sha_dl[:20])

        # Idempotent repeat export does not create a second export row.
        page.get_by_test_id("candidate-export-btn").click()
        page.wait_for_timeout(500)
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("1")
        C(f"{prefix}repeat_export_idempotent_ui", True)
        overflow("after_lifecycle")

        # 6d. REVOKE while VIEWING a different revision (FP16) must bind current adopted (Q4), never the viewed FP16.
        fp16_item_loc = page.locator('[data-testid="candidate-item"]').filter(has_text="FP16 合并").first
        fp16_item_loc.locator("button").first.click()
        expect(page.get_by_test_id("candidate-detail-precision")).to_contain_text("FP16", timeout=60000)
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text(q4_meta["digest"])
        C(f"{prefix}viewing_fp16_shows_slot_adopted_q4_digest", True)
        _check_checkbox(page.get_by_test_id("candidate-adopt-confirm"))
        expect(page.get_by_test_id("candidate-revoke-btn")).to_be_enabled()
        page.get_by_test_id("candidate-revoke-btn").click()
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text("NONE", timeout=60000)
        expect(page.get_by_test_id("candidate-adoption-seq")).to_have_text("2")
        # Verify exact persisted REVOKE decision ref via detail API for viewed FP16 with slot=browser-slot.
        items_now_for_fp = page.request.get(ov_base).json()["items"]
        fp16_meta_now = next(it for it in items_now_for_fp if it["precision"] == "FP16")
        det_fp = page.request.get(
            f"{ov_base}/{encodeURIComponent_py(fp16_meta_now['id'])}?revision={fp16_meta_now['revision']}&digest={fp16_meta_now['digest']}&slot=browser-slot"
        ).json()
        hist = det_fp["adoption"]["history"]
        last_dec = hist[-1]
        C(f"{prefix}revoke_decision_binds_adopted_q4_not_viewed_fp16",
          last_dec["decision"] == "REVOKE" and last_dec["ref"]["digest"] == q4_meta["digest"]
          and last_dec["ref"]["digest"] != fp16_meta_now["digest"] and det_fp["adoption"]["adopted_ref"] is None,
          f"revoke_ref={last_dec['ref']['digest'][:12]} viewed_fp16={fp16_meta_now['digest'][:12]}")

        # Re-adopt Q4 so subsequent refresh assertions verify stable persisted state.
        q4_item_loc3 = page.locator('[data-testid="candidate-item"]').filter(has_text="Q4 (GGUF Q4_0)").first
        q4_item_loc3.locator("button").first.click()
        expect(page.get_by_test_id("candidate-detail-precision")).to_contain_text("Q4", timeout=60000)
        _check_checkbox(page.get_by_test_id("candidate-adopt-confirm"))
        page.get_by_test_id("candidate-adopt-btn").click()
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text(q4_meta["digest"], timeout=60000)
        expect(page.get_by_test_id("candidate-adoption-seq")).to_have_text("3")
        C(f"{prefix}readopt_after_revoke_cas_seq_3", True)

        # 7. Duplicate name via REGISTER_ADAPTER using the existing adapter's model_id.
        adapter_item = next(it for it in items if it["artifact_kind"] == "ADAPTER")
        page.get_by_text("仅登记 Adapter", exact=True).first.click()
        page.get_by_test_id("candidate-form-name").fill(adapter_item["model_id"])
        page.get_by_test_id("known-base-tag").first.click()
        page.get_by_test_id("candidate-new-request-key").click()
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("failure-code")).to_have_text("DUPLICATE_MODEL_NAME", timeout=60000)
        expect(page.get_by_test_id("failure-base-unchanged")).to_contain_text("true")
        C(f"{prefix}duplicate_name_rejected_in_browser", True)

        # 8. Idempotent replay of the original successful MERGE (same request_key + identical payload) -> replayed=true, no new rows.
        merge_body_req = None
        for p in reversed(transform_posts):
            b = json.loads(p["body"])
            if b.get("transform", {}).get("kind") == "MERGE" and b.get("transform", {}).get("merge_scale_multiplier", 1.0) == 1.0 and "thresholds" not in b.get("transform", {}):
                merge_body_req = b
                break
        assert merge_body_req is not None, "original successful merge request body captured"
        orig_rk = merge_body_req["request_key"]
        page.get_by_text("合并并派生 MERGE", exact=True).first.click()
        page.get_by_test_id("candidate-form-name").fill(model_name)
        page.get_by_test_id("candidate-form-adapter-path").fill(m["adapter_path"])
        page.get_by_test_id("known-base-tag").first.click()
        _fill_inputnumber(page, "candidate-form-merge-scale", "1")
        page.get_by_test_id("candidate-form-request-key").fill(orig_rk)

        items_before_replay = len(page.request.get(ov_base).json()["items"])
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("last-transform-replayed")).to_have_text("true", timeout=120000)
        expect(page.get_by_test_id("candidate-notice")).to_contain_text("幂等重放", timeout=60000)
        page.wait_for_timeout(800)
        items_after_replay = len(page.request.get(ov_base).json()["items"])
        C(f"{prefix}idempotent_replay_same_key_no_new_rows", items_before_replay == items_after_replay == 4,
          f"before={items_before_replay} after={items_after_replay}")

        # Same request_key with different payload -> 409 REQUEST_KEY_CONFLICT surfaced in UI.
        _fill_inputnumber(page, "candidate-form-merge-scale", "1.5")
        page.get_by_test_id("candidate-submit-transform").click()
        expect(page.get_by_test_id("failure-code")).to_have_text("REQUEST_KEY_CONFLICT", timeout=60000)
        C(f"{prefix}request_key_different_payload_conflict_409", True)
        _fill_inputnumber(page, "candidate-form-merge-scale", "1")

        # 9. Cross-project read isolation via HTTP from browser context.
        r_cross = page.request.get(f"{base_url}/api/v1/projects/{encodeURIComponent_py(other_pid)}/candidate-models/{encodeURIComponent_py(q4_meta['id'])}"
                                   f"?revision={q4_meta['revision']}&digest={q4_meta['digest']}")
        C(f"{prefix}cross_project_candidate_read_rejected", r_cross.status in (400, 403, 404), f"status={r_cross.status}")

        # 10. Real browser refresh -> state persists from SQLite ledgers.
        page.reload(wait_until="domcontentloaded")
        page.get_by_test_id("candidate-models-panel").wait_for(state="visible")
        page.locator('[data-testid="candidate-item"]').first.wait_for(state="visible", timeout=60000)
        q4_item_loc2 = page.locator('[data-testid="candidate-item"]').filter(has_text="Q4 (GGUF Q4_0)").first
        q4_item_loc2.locator("button").first.click()
        expect(page.get_by_test_id("candidate-detail-precision")).to_contain_text("Q4", timeout=60000)
        expect(page.get_by_test_id("candidate-trial-state")).to_have_text("VERIFIED_RECEIPT")
        expect(page.get_by_test_id("candidate-adopted-digest")).to_have_text(q4_meta["digest"])
        expect(page.get_by_test_id("candidate-export-count")).to_have_text("1")
        C(f"{prefix}browser_refresh_persists_trials_adoption_exports", True)
        overflow("after_refresh_persisted")

        # External official detail navigation callback button (mounted harness callback).
        page.get_by_test_id("open-official-model-detail").click()
        expect(page.get_by_test_id("harness-nav-target")).to_contain_text(q4_meta["id"], timeout=15000)
        C(f"{prefix}onOpenModelRevision_navigation_callback_fires", True)

        # Screenshot at this width (full page).
        page.evaluate("window.scrollTo(0, 0)")
        shot_path = evidence_dir / f"08B-models-{w}.png"
        page.screenshot(path=str(shot_path), full_page=True)
        C(f"{prefix}screenshot_written", shot_path.is_file() and shot_path.stat().st_size > 10000, str(shot_path))

        # Error/console hygiene: allow only Chromium's generic network status console lines for intentional 4xx/409 and ERR_ABORTED from cancelled GETs.
        real_console_errors = [
            e for e in console_errors
            if not e.startswith("Failed to load resource: the server responded with a status of")
            and not e.startswith("Failed to load resource: net::ERR_ABORTED")
        ]
        unexpected_req_failures = [f for f in failed_requests if "ERR_ABORTED" not in str(f.get("error"))]
        unexpected_api_errs = [
            r for r in api_error_responses
            if not (r["status"] in (400, 409) and r["path"].endswith("candidate-models/transform"))
            and not (r["status"] == 404 and f"/{other_pid}/candidate-models/" in "/" + r["path"])
        ]
        C(f"{prefix}zero_pageerrors", len(page_errors) == 0, str(page_errors)[:300])
        C(f"{prefix}zero_unexpected_console_errors", len(real_console_errors) == 0, str(real_console_errors)[:300])
        C(f"{prefix}zero_external_network_requests", len(external_requests) == 0, str(external_requests)[:200])
        C(f"{prefix}zero_unexpected_failed_requests", len(unexpected_req_failures) == 0, str(unexpected_req_failures)[:300])
        C(f"{prefix}all_http_error_responses_are_expected_negatives", len(unexpected_api_errs) == 0, str(unexpected_api_errs)[:300])

        width_stats.update({
            "screenshot": shot_path.name,
            "console_errors_raw_count": len(console_errors),
            "unexpected_console_errors": real_console_errors,
            "page_errors": page_errors,
            "expected_api_error_responses_count": len(api_error_responses),
            "external_requests": external_requests,
            "final_q4_digest": q4_meta["digest"],
            "final_export_download_sha256": sha_dl,
            "checks_ok": True,
        })
    finally:
        ctx.close()
    return width_stats


def encodeURIComponent_py(s: str) -> str:
    from urllib.parse import quote
    return quote(str(s), safe="")


if __name__ == "__main__":
    raise SystemExit(main())
