"""Real Chromium 1280/390 journey for R6 09B retrieval, advice, rejection & run->draft.

- Formal component: mounts UNMODIFIED `ExperienceAdvisorPanel` (re-exported from
  `apps/web/src/IterationPanel.tsx` — import taken from there to verify the L3 landing
  re-export) and formal `TemplateDesignerPanel` embedded by it (05B bridge).
- Bundle: Vite production build written ONLY into this run's `--work` temp dir
  (never reads or overwrites `apps/web/dist`).
- Server: real `ApplicationService` + SQLite + `create_app(svc)` + our mountable
  `create_experience_advisor_router` included on app instance via uvicorn loopback TCP.
- Data: real 05C plan pin/confirm/run via HTTP, real 06A engine runs, real 09A Fact &
  RunExperience ledger projection, real 08A `IndependentEvaluationService` persisted
  Scorecards/Decision, real 07A CapabilitySnapshot environment rows, real 01D ChatStore,
  real 05B template revision store.
- Zero Playwright route mocks, zero external network, zero GPU, zero external LLM
  (real_llm=NOT_RUN). Environment probes are monkeypatched to raise if called.

Usage:
  python tests/ui/integration/r6_09b_browser.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-browser-r1 \
      [--archive-evidence docs/evidence/r6] \
      [--summary-json docs/evidence/r6/09B-browser-report.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import httpx
import uvicorn
from fastapi import Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from xmodel_ext.api import create_app
from xmodel_ext.contracts import RunSpec, canonical, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, TemplateRevision
from xmodel_ext.evaluation.independent import get_independent_evaluation_service, scenario_catalog
from xmodel_ext.workflow.engine import prepare_dag_graph, run_dag_graph
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.experience_advisor import (
    create_experience_advisor_router, get_experience_advisor_service,
)
from xmodel_ext.workflow.service import ApplicationService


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


def _write_mount_bundle(mount_src: Path, mount_dist: Path) -> None:
    mount_src.mkdir(parents=True, exist_ok=True)
    # Import from L3 landing file apps/web/src/IterationPanel.tsx to verify re-export path too.
    comp = (REPO_ROOT / "apps/web/src/IterationPanel.tsx").as_posix()
    main_tsx = f"""
import "antd/dist/reset.css";
import React, {{useEffect, useState}} from "react";
import {{createRoot}} from "react-dom/client";
import {{ConfigProvider}} from "antd";
import {{ExperienceAdvisorPanel}} from "{comp}";

function MountApp(): React.ReactElement {{
  const [pid, setPid] = useState<string>("");
  const [err, setErr] = useState<string>("");
  useEffect(() => {{
    const ctrl = new AbortController();
    const qpid = new URLSearchParams(window.location.search).get("project") || "";
    fetch("/__09b/meta?project=" + encodeURIComponent(qpid), {{signal: ctrl.signal}})
      .then(r => {{ if (!r.ok) throw new Error("meta HTTP " + r.status); return r.json(); }})
      .then(m => setPid(String(m.project_id)))
      .catch(e => {{ if (!ctrl.signal.aborted) setErr(e instanceof Error ? e.message : String(e)); }});
    return () => ctrl.abort();
  }}, []);
  return (
    <ConfigProvider theme={{{{token: {{colorPrimary: "#176b63", borderRadius: 10, fontFamily: "system-ui, sans-serif"}}}}}}>
      <main style={{{{maxWidth: "min(1180px, 100%)", margin: "0 auto", padding: "10px", boxSizing: "border-box"}}}}
            data-testid="browser-harness-root">
        <header style={{{{marginBottom: 10}}}}>
          <h1 style={{{{fontSize: 17, margin: "0 0 4px"}}}}>R6 09B 正式组件 ExperienceAdvisorPanel 挂载（真实 FastAPI + 09A/08A/01D/05B，零 mock）</h1>
          <p style={{{{fontSize: 12, color: "#555", margin: 0}}}}>
            正式组件来源 apps/web/src/IterationPanel.tsx（re-export）；后端挂载方式见 apps/web/src/templates/EXPERIENCE_ADVISOR_MOUNT.md。
          </p>
        </header>
        {{err ? <div data-testid="meta-error">{{err}}</div> : (pid ? <ExperienceAdvisorPanel project={{pid}} /> : <div data-testid="meta-loading">loading...</div>)}}
      </main>
    </ConfigProvider>
  );
}}

createRoot(document.getElementById("root")!).render(<MountApp />);
"""
    (mount_src / "main.tsx").write_text(main_tsx, encoding="utf-8")
    (mount_src / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<link rel="icon" href="data:,">'
        "<title>R6 09B ExperienceAdvisorPanel</title></head>"
        '<body><div id="root"></div><script type="module" src="/main.tsx"></script></body></html>',
        encoding="utf-8",
    )
    nm = (REPO_ROOT / "apps/web/node_modules").as_posix()
    vite_cfg = f"""
export default {{
  root: {json.dumps(mount_src.as_posix())},
  base: "/",
  publicDir: false,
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


def _make_plan_via_http(hc, pid, template_id, emit, default_lr):
    pb = f"/api/v1/projects/{pid}"
    td = {
        "project_id": pid, "template_id": template_id, "revision": 1, "title": template_id,
        "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
        "nodes": [{
            "id": "train-node", "kind": "capability", "capability": "engineering.cpu_scripted",
            "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
            "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
            "parameters": {
                "emit": emit, "learning_rate": "param.learning_rate", "seed": "param.seed",
                "model_id": "hy-mt-1p8b", "direction": "zh-my",
            },
            "depends_on": [],
        }],
        "parameters": {
            "learning_rate": {"type": "number", "default": default_lr, "minimum": 0.0, "maximum": 1.0},
            "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 100000},
        },
        "metadata": {"task_type": "data"},
    }
    trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
    tdc = trev.to_dict()
    sv_r = hc.post(pb + "/templates", json={"template": tdc, "expected_revision": 0})
    assert sv_r.status_code < 400, f"save template -> {sv_r.status_code}: {sv_r.text[:600]}"
    prev_r = hc.post(pb + "/plans/preview", json={"bindings": {"template": tdc}, "overrides": {}})
    assert prev_r.status_code == 200, prev_r.text
    prev = prev_r.json()
    assert prev["preflight"]["state"] == "READY", prev["preflight"].get("blockers")
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    for path, body in [
        (pb + "/plans", {"bindings": {"template": tdc}, "overrides": {}, "preview_digest": pdg}),
        (f"{pb}/plans/{plan_id}/confirm", {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-" + template_id}),
    ]:
        r = hc.post(path, json=body)
        assert r.status_code < 400, f"{path} -> {r.status_code}: {r.text[:800]}"
        if path.endswith("/confirm"):
            conf = r.json()
    return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
            "confirmation_id": conf["confirmation_id"], "template_id": template_id}


def _run_plan_http(client, pb, plan, tag, timeout=45.0):
    hold_r = client.post(f"{pb}/plans/{plan['plan_id']}/runs", json={
        "plan_digest": plan["plan_digest"], "preflight_digest": plan["preflight_digest"],
        "confirmed": True, "request_key": f"rk-{plan['template_id']}-{tag}",
        "confirmation_id": plan["confirmation_id"],
    })
    assert hold_r.status_code in (200, 202), hold_r.text
    rid = hold_r.json()["run_id"]
    disp = client.post(f"{pb}/plans/{plan['plan_id']}/runs/{rid}/dispatch",
                       json={"confirmed": True, "background": True})
    assert disp.status_code in (200, 202), disp.text
    deadline = time.monotonic() + timeout
    resumes = 0
    while time.monotonic() < deadline:
        st = client.get(f"{pb}/runs/{rid}")
        assert st.status_code == 200, st.text
        body = st.json()
        if body["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
            assert body["state"] == "COMPLETE", f"run {rid} state {body['state']}"
            return rid
        tasks = body.get("tasks") or []
        if body["state"] == "INTERRUPTED" and resumes < 3 and tasks and all(t.get("status") == "PENDING" for t in tasks):
            body_r = {"action": "resume", "background": True}
            if isinstance(body.get("generation"), int):
                body_r["expected_generation"] = body["generation"]
            rr = client.post(f"{pb}/runs/{rid}/actions", json=body_r)
            assert rr.status_code in (200, 409), rr.text
            resumes += 1
            time.sleep(0.2)
            continue
        time.sleep(0.1)
    raise AssertionError(f"plan run {rid} timed out")


def _seed_raw_runs(svc, app, pid, other_pid, tag, work: Path):
    """Phase 1 (before ANY HTTP background supervisor starts): raw in-process DAG runs."""
    root = svc.root
    pb = f"/api/v1/projects/{pid}"
    now_ts = time.time()
    meta = {"project_id": pid, "other_project_id": other_pid, "tag": tag}
    hc = TestClient(app, base_url="http://127.0.0.1")
    r = hc.put(pb + "/objectives/default", json={
        "languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4",
        "quality_priorities": ["quality"],
    })
    hc.close()
    assert r.status_code == 200, r.text
    dirty_secret = f"sk-09b-DO-NOT-LEAK-{tag}-7766554433"
    dirty_model_path = str((root / "approved" / "private-weights" / f"{tag}.safetensors").resolve())
    dirty_out_dir = str((work / "dirty-private-out" / tag).resolve())
    nodes = [
        {"id": "prep", "kind": "capability", "capability": "engineering.cpu_scripted",
         "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
         "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
         "parameters": {"emit": {"ok": True}, "model_path": dirty_model_path,
                        "api_key": dirty_secret, "hf_token": "hf_09bsecretTOKEN99112233"}},
        {"id": "train", "kind": "capability", "capability": "engineering.cpu_scripted",
         "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
         "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {}, "depends_on": ["prep"],
         "parameters": {
             "emit": {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 0.9}},
             "learning_rate": 0.004, "seed": 0, "output_dir": dirty_out_dir,
             "command": f"python train.py --token {dirty_secret}",
             "sample_text": "浏览器样本原文不得进入模板XYZ",
         }},
    ]
    graph = {
        "schema": DAG_SCHEMA, "template_id": f"t-dirty-{tag}", "revision": 1,
        "template_digest": digest({"dirty-t": tag}), "project_id": pid, "nodes": nodes,
        "edges": [{"source": "prep", "target": "train", "conditional": False}],
        "dependencies": {"prep": [], "train": ["prep"]}, "parameters": {"learning_rate": 0.004},
    }
    store = svc.store
    prepared = prepare_dag_graph(graph)
    pdg = digest({"dirty-plan": tag})
    spec = RunSpec.create(pid, "engineering_fixture", digest({"engine": tag}), {"plan_digest": pdg},
                          {"dag.engine": "r6-06a-dag-engine-v1"},
                          {"plan_digest": pdg, "graph_digest": prepared["graph_digest"], "scope": "R6_06A_DAG"})
    row = store.start_dag_run(spec, digest({"ik": f"dirty-{tag}"}), {
        "project_id": pid, "plan_digest": pdg, "plan_id": f"plan-dirty-{tag}",
        "graph_digest": prepared["graph_digest"], "graph": graph,
        "public_request_key": f"pub-dirty-{tag}", "request_digest": digest({"r": tag}),
        "facts": {}, "options": {},
    }, [{"task_id": "prep", "kind": "capability", "human_gate": 0},
        {"task_id": "train", "kind": "capability", "human_gate": 0}], run_id=f"run-dirty-{tag}-{pid[:8]}")
    dirty_rid = row["id"]
    gen = store.claim(dirty_rid, f"dirty-worker-{tag}", ttl=60)
    out = run_dag_graph(graph, store=store, run_id=dirty_rid, owner=f"dirty-worker-{tag}", generation=gen,
                        run_dir=work / "engine-runs" / tag / dirty_rid)
    assert out["state"] == "COMPLETE", out

    # Stale-by-age real 07A environment snapshot (sampled 2 hours ago, ttl 60s -> naturally stale at wall now).
    env_id = f"env-stale-{tag}"
    svc.environment_register(pid, {"project_id": pid, "id": env_id, "name": "过期V100环境", "transport": "local"})
    env_ref = svc.environments.get_environment(pid, env_id).ref.to_dict()
    snap = CapabilitySnapshot.from_dict({
        "project_id": pid, "environment_id": env_id, "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": now_ts - 7200.0, "ttl_seconds": 60.0,
        "stale": False, "age_seconds": 0.0, "ref": env_ref,
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "name": "Tesla V100S-PCIE-32GB", "uuid": f"GPU-STALE-{tag}"}]},
        "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
        "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
    })
    svc.environments.registry.save_snapshot(snap)
    stale_rids = []
    for i in range(2):
        g = {
            "schema": DAG_SCHEMA, "template_id": f"t-stale-{tag}", "revision": 1,
            "template_digest": digest({"stale-t": tag}), "project_id": pid,
            "environment": env_ref,
            "nodes": [{
                "id": "stale-train", "kind": "capability", "capability": "engineering.cpu_scripted",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
                "parameters": {"emit": {"improved": True, "outcome": "IMPROVED",
                                        "metrics": {"delta_corpus_chrfpp": 1.1}},
                               "learning_rate": 0.006, "seed": 0},
            }],
            "edges": [], "dependencies": {"stale-train": []}, "parameters": {"learning_rate": 0.006},
        }
        prep = prepare_dag_graph(g)
        spd = digest({"stale-plan": tag})
        sp = RunSpec.create(pid, "engineering_fixture", digest({"s": tag, "i": i}), {"plan_digest": spd},
                            {"dag.engine": "r6-06a-dag-engine-v1"},
                            {"plan_digest": spd, "graph_digest": prep["graph_digest"], "scope": "R6_06A_DAG"})
        srow = store.start_dag_run(sp, digest({"sik": f"{tag}-{i}"}), {
            "project_id": pid, "plan_digest": spd, "plan_id": f"plan-stale-{tag}-{i}",
            "graph_digest": prep["graph_digest"], "graph": g,
            "public_request_key": f"s-pub-{tag}-{i}", "request_digest": digest({"sr": f"{tag}-{i}"}),
            "facts": {}, "options": {},
        }, [{"task_id": "stale-train", "kind": "capability", "human_gate": 0}],
            run_id=f"run-stale-{tag}-{i}-{pid[:8]}")
        sgen = store.claim(srow["id"], f"stale-w-{tag}-{i}", ttl=60)
        sout = run_dag_graph(g, store=store, run_id=srow["id"], owner=f"stale-w-{tag}-{i}", generation=sgen,
                             run_dir=work / "engine-runs" / f"stale-{i}-{tag}" / srow["id"])
        assert sout["state"] == "COMPLETE", sout
        stale_rids.append(srow["id"])

    meta.update({
        "dirty_run_id": dirty_rid, "dirty_secret": dirty_secret,
        "dirty_model_path": dirty_model_path, "dirty_out_dir": dirty_out_dir,
        "stale_run_ids": stale_rids,
    })
    return meta


def _seed_plan_runs(svc, app, meta, work: Path):
    """Phase 2: 08A persisted evals + real HTTP 05C/06A plan runs (background supervisor)."""
    pid = meta["project_id"]
    tag = meta["tag"]
    pb = f"/api/v1/projects/{pid}"
    store = svc.store

    ie = get_independent_evaluation_service(svc)
    scs = {s["id"]: s for s in scenario_catalog(pid)}
    for sid in ("bidirectional_improve", "semantic_degraded"):
        s = scs[sid]
        ie.evaluate(pid, s["model_refs"], s["protocol"], dataset=s["dataset"],
                    benchmark=bool(s["benchmark"]), fixture_comet=s.get("fixture_comet"))

    hc = TestClient(app, base_url="http://127.0.0.1")
    pos_plan = _make_plan_via_http(hc, pid, f"t-pos-{tag}",
                                  {"improved": True, "outcome": "IMPROVED",
                                   "metrics": {"delta_corpus_chrfpp": 1.6}}, 0.002)
    run1_pos = _run_plan_http(hc, pb, pos_plan, "replay-1")
    neg_plan = _make_plan_via_http(hc, pid, f"t-neg-{tag}",
                                  {"improved": False, "outcome": "NO_GAIN", "decision": "RETAIN_BASELINE",
                                   "metrics": {"delta_corpus_chrfpp": -1.1}}, 0.05)
    run1_neg = _run_plan_http(hc, pb, neg_plan, "neg-1")
    hc.close()

    facts = store.experience_facts(pid)
    pos_facts = [f for f in facts if f["run_id"] == run1_pos and f["metrics"]["negative_result"] is False]
    neg_facts = [f for f in facts if f["run_id"] == run1_neg and f["metrics"]["negative_result"] is True]
    stale_facts = [f for f in facts if f["run_id"] in meta["stale_run_ids"] and f["metrics"]["negative_result"] is False]
    assert pos_facts and neg_facts, (len(pos_facts), len(neg_facts))
    assert len(stale_facts) >= 2, f"expected stale facts bound with environment snapshot, got {len(stale_facts)}"
    for sf in stale_facts:
        assert (sf["environment"].get("snapshot") or {}).get("gpu", {}).get("devices"), "stale env snapshot missing GPU info"

    meta.update({
        "plan_pos": pos_plan, "run1_pos_id": run1_pos, "run2_pos_id": None,
        "pos_fact_ids": [f["fact_id"] for f in pos_facts],
        "neg_fact_ids": [f["fact_id"] for f in neg_facts],
        "stale_fact_ids": [f["fact_id"] for f in stale_facts],
    })
    return meta


def _ant_checkbox_input(page, testid: str):
    return page.locator(
        f'[data-testid="{testid}"] input[type="checkbox"], input[data-testid="{testid}"]'
    ).first


def run_journey(browser, base_url, archive_dir: Path | None, work_evidence: Path, svc, meta, width):
    height = 900 if width >= 1000 else 844
    pid = meta["project_id"]
    other_pid = meta["other_project_id"]
    ctx = browser.new_context(viewport={"width": width, "height": height}, locale="zh-CN")
    page = ctx.new_page()
    wr = {
        "width": width, "height": height, "project_id": pid, "checks": [],
        "page_errors": [], "console_errors_unexpected": [], "console_expected_404s": [],
        "request_failures_unexpected": [], "request_abort_cancellations": [],
        "http_5xx_responses": [], "screenshots": [], "facts_captured": 0,
    }
    expected_404_urls = set()
    expected_404_mode = [0]
    chat_resps = []

    def check(name, detail=None):
        wr["checks"].append({"name": name, "status": "PASS", "detail": detail})
        print(f"[{width}] PASS {name}", flush=True)

    page.on("pageerror", lambda err: wr["page_errors"].append(str(err)))

    def on_console(msg):
        if msg.type != "error":
            return
        u = (msg.location or {}).get("url") or ""
        if "Failed to load resource" in msg.text and (
                expected_404_mode[0] > 0 or any(u.startswith(e) for e in expected_404_urls)):
            wr["console_expected_404s"].append({"text": msg.text[:160], "url": u})
        else:
            wr["console_errors_unexpected"].append({"text": msg.text[:400], "url": u})

    page.on("console", on_console)

    def on_req_failed(req):
        err = str(req.failure)
        if "ERR_ABORTED" in err:
            wr["request_abort_cancellations"].append({"url": req.url, "error": err})
        else:
            wr["request_failures_unexpected"].append({"url": req.url, "error": err})

    page.on("requestfailed", on_req_failed)

    def on_response(resp):
        if resp.status >= 500:
            wr["http_5xx_responses"].append({"status": resp.status, "url": resp.url})

    page.on("response", on_response)
    page.on("response", lambda r: chat_resps.append((r.status, r.url)) if "/chats/" in r.url else None)

    hc = httpx.Client(base_url=base_url, timeout=60.0)
    facts_before_map = {f["fact_id"]: f["fact_digest"] for f in svc.store.experience_facts(pid)}

    def text_of(testid):
        return page.locator(f'[data-testid="{testid}"]').inner_text()

    def shot(label):
        p = work_evidence / f"09B-{label}-{width}.png"
        page.screenshot(path=str(p), full_page=False)
        wr["screenshots"].append(str(p))
        return p

    def check_layout(label):
        page.keyboard.press("Escape")
        page.evaluate("window.scrollTo(0,0)")
        page.wait_for_timeout(120)
        m = page.evaluate("""() => {
          const root = document.querySelector('[data-testid="experience-advisor-panel"]');
          const els = root ? [...root.querySelectorAll('.ant-card, .ant-alert')] : [];
          const items = els.map(e => {
            const r = e.getBoundingClientRect();
            return {left: r.left, right: r.right, width: r.width};
          }).filter(x => x.width > 0);
          const wide = items.filter(x => x.right > window.innerWidth + 1 || x.left < -1 || x.width > window.innerWidth + 1);
          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth,
                  wideCount: wide.length, wide: wide.slice(0, 4), checkedCount: items.length};
        }""")
        assert m["scrollWidth"] <= width, f"{label}: document scrollWidth {m['scrollWidth']} > {width}"
        assert m["wideCount"] == 0, f"{label}: overflowing cards/alerts: {m['wide']}"
        check(label + ":layout-no-horizontal-overflow", m)

    try:
        page.goto(f"{base_url}/?project={encodeURIComponentSafe(pid)}", wait_until="domcontentloaded")
        expect(page.locator('[data-testid="experience-advisor-panel"]')).to_be_visible(timeout=20000)
        expect(page.locator('[data-testid="09b-search-summary"]')).to_contain_text("匹配 ", timeout=30000)
        page.wait_for_function(
            "document.querySelector('[data-testid=\"09b-search-summary\"]').innerText.match(/匹配 (\\d+) 条/)?.[1] > 0",
            timeout=30000,
        )
        check("open-formal-panel-and-initial-real-search", text_of("09b-search-summary"))
        check_layout("initial")

        # 08A persisted Scorecards/Decision visible in UI tab.
        page.get_by_role("tab", name=re.compile("08A Scorecards")).click()
        active_pane = page.locator(".ant-tabs-tabpane-active").first
        expect(active_pane).to_contain_text("NOT_DETERMINED", timeout=10000)
        # On 390px the horizontal tab strip translates selected tab into view and can leave
        # earlier tabs outside visual viewport; trigger React tab click directly.
        page.get_by_role("tab", name=re.compile("匹配事实")).evaluate("el => el.click()")
        check("08a-scorecards-decision-tab-rendered")

        # Plan-scoped view vs global.
        page.locator("label").filter(has_text="计划内查看").first.click()
        page.locator('[data-testid="09b-plan-id-input"]').fill(meta["plan_pos"]["plan_id"])
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and r.request.method == "GET",
                                  timeout=20000) as resp_info:
            page.locator('[data-testid="09b-search-btn"]').click()
        ps_body = resp_info.value.json()
        assert ps_body["view_scope"] == "plan" and ps_body["matched_total"] >= 1, ps_body.get("matched_total")
        tbl_text = text_of("experience-advisor-panel")
        assert meta["run1_pos_id"][:12] in page.locator("table").first.inner_text()
        page.locator('[data-testid="09b-plan-id-input"]').fill("plan-belongs-to-other-or-missing")
        expected_404_urls.add(f"{base_url}/api/v1/projects/{other_pid}/experience-advisor/plans/")
        expected_404_mode[0] += 1
        try:
            resp404 = page.evaluate(
                """async ([pid, planId]) => {
                    const r = await fetch(`/api/v1/projects/${pid}/experience-advisor/plans/${planId}/experiences?scope=plan`);
                    return r.status;
                }""", [other_pid, meta["plan_pos"]["plan_id"]],
            )
        finally:
            expected_404_mode[0] -= 1
            page.wait_for_timeout(150)
        assert resp404 == 404, f"expected 404 for other project plan scope, got {resp404}"
        check("plan-scoped-view-and-other-project-plan-404", {"plan_matched": ps_body["matched_total"], "other_plan_status": resp404})

        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and "scope=global" in r.url,
                                  timeout=20000):
            page.locator('[data-testid="09b-reset-filters"]').click()
        check_layout("after-plan-scope")

        # Five-dimension filters together match real facts.
        vals = {"model": "hy-mt", "language": "zh", "domain": "translation", "hardware": "cpu", "deployment": "android_offline"}
        for k, v in vals.items():
            page.locator(f'[data-testid="09b-filter-{k}"]').fill(v)
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and r.request.method == "GET",
                                  timeout=20000) as f_resp:
            page.locator('[data-testid="09b-search-btn"]').click()
        fb = f_resp.value.json()
        assert fb["matched_total"] > 0, "combined 5-dimension matching filters returned 0"
        for k, v in vals.items():
            assert fb["filters"][k] in (v, [v]) or v in str(fb["filters"].get(k)), (k, fb["filters"])
        check("five-dimension-filters-combined-match", {"matched_total": fb["matched_total"]})

        # No-similar explicit in UI.
        page.locator('[data-testid="09b-filter-hardware"]').fill("NO_SUCH_GPU_999")
        page.locator('[data-testid="09b-search-btn"]').click()
        expect(page.locator('[data-testid="09b-no-similar-alert"]')).to_be_visible(timeout=20000)
        expect(page.locator('[data-testid="09b-no-similar-alert"]')).to_contain_text("无相似项")
        check_layout("no-similar")
        page.locator('[data-testid="09b-no-similar-alert"]').scroll_into_view_if_needed()
        shot("no-similar-explicit")
        check("no-similar-explicit-ui-alert")
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and "scope=global" in r.url,
                                  timeout=20000):
            page.locator('[data-testid="09b-reset-filters"]').click()

        # Single observation non-promotion + Chat positive/negative citations.
        page.locator('[data-testid="09b-advice-session-input"]').fill(f"adv-browser-{width}")
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a1_info:
            page.locator('[data-testid="09b-advice-chat-btn"]').click()
        a1 = a1_info.value.json()["advice"]
        expect(page.locator('[data-testid="09b-advice-state"]')).to_have_text("UNKNOWN", timeout=20000)
        assert a1["suggestions"] == [] and a1["hypotheses"], (a1["state"], len(a1["hypotheses"]))
        hyp_text = text_of("09b-hypotheses")
        assert "learning_rate" in hyp_text and "1/2" in hyp_text, hyp_text
        assert page.locator('[data-testid="09b-positive-refs"] li').count() >= 1
        assert page.locator('[data-testid="09b-negative-refs"] li').count() >= 1
        transcript = text_of("09b-chat-transcript")
        assert "正例（" in transcript and "反例（" in transcript, transcript[:300]
        assert any(fid in transcript for fid in meta["pos_fact_ids"]), "positive fact_id not in Chat transcript"
        assert any(fid in transcript for fid in meta["neg_fact_ids"]), "negative fact_id not in Chat transcript"
        check_layout("single-observation")
        page.locator('[data-testid="09b-advice-state"]').scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -120)")
        shot("single-observation")

        # Verify real 01D route and ChatStore draft.
        c_resp = hc.get(f"/api/v1/projects/{pid}/chats/adv-browser-{width}/messages")
        assert c_resp.status_code == 200, c_resp.text
        cb = c_resp.json()
        assert cb["execution_started"] is False and cb["training_authorized"] is False
        assert cb["draft"]["state"] == "DRAFT" and cb["draft"]["source"] == "DETERMINISTIC_ADVISOR"
        assert len(cb["draft"]["proposal"]["positive_examples"]) >= 1
        assert len(cb["draft"]["proposal"]["counterexamples"]) >= 1
        check("single-observation-not-promoted-and-chat-cites-pos-neg", {
            "chat_revision": cb["draft"]["revision"], "state": a1["state"],
            "hypotheses_count": len(a1["hypotheses"]),
        })

        # Replay #2 of the exact same pinned plan (real 06A run over live TCP HTTP).
        pos2_rid = _run_plan_http(hc, f"/api/v1/projects/{pid}", meta["plan_pos"], "replay-2")
        assert pos2_rid != meta["run1_pos_id"]
        meta["run2_pos_id"] = pos2_rid
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a2_info:
            page.locator('[data-testid="09b-advice-chat-btn"]').click()
        a2 = a2_info.value.json()["advice"]
        expect(page.locator('[data-testid="09b-advice-state"]')).to_have_text("SUGGESTED", timeout=20000)
        lr_sug = next(s for s in a2["suggestions"] if s["field"] == "learning_rate")
        assert lr_sug["value"] == 0.002 and lr_sug["distinct_run_count"] >= 2
        assert set([meta["run1_pos_id"], pos2_rid]).issubset(set(lr_sug["source_run_ids"]))
        expect(page.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_have_count(0)
        check_layout("two-replays-suggested")
        page.locator('[data-testid="09b-advice-state"]').scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -120)")
        shot("two-replays-suggested")
        check("two-real-plan-replays-promote-suggestion", {
            "run1": meta["run1_pos_id"], "run2": pos2_rid, "lr_value": lr_sug["value"],
            "distinct_runs": lr_sug["distinct_run_count"],
        })

        # Reject learning_rate with explicit confirmation -> before/after diff in UI.
        page.locator('[data-testid="09b-choose-reject-learning_rate"]').click()
        expect(page.locator('[data-testid="09b-selected-reject-label"]')).to_contain_text("learning_rate")
        reason = f"Chromium-{width}实测拒绝：硬件覆盖不足，拒绝采用该学习率"
        page.locator('[data-testid="09b-reject-reason"]').fill(reason)
        cb_loc = _ant_checkbox_input(page, "09b-reject-confirm-check")
        cb_loc.check()
        expect(cb_loc).to_be_checked()
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/reject") and r.request.method == "POST",
                                  timeout=30000) as rej_info:
            page.locator('[data-testid="09b-submit-reject"]').click()
        assert rej_info.value.status == 200, f"reject HTTP {rej_info.value.status}: {rej_info.value.text()[:800]}"
        rej_body = rej_info.value.json()
        assert rej_body["facts_unchanged"] is True
        assert rej_body["before"]["state"] == "SUGGESTED"
        assert rej_body["after"]["suggestions"] == []
        assert rej_body["diff"]["evidence_preserved"] is True
        expect(page.locator('[data-testid="09b-reject-diff-card"]')).to_be_visible(timeout=20000)
        expect(page.locator('[data-testid="09b-advice-state"]')).to_have_text("UNKNOWN")
        diff_lines = text_of("09b-reject-diff-lines")
        assert "状态变化：SUGGESTED → UNKNOWN" in diff_lines, diff_lines
        assert "事实账本未改变：是" in diff_lines
        expect(page.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_contain_text("硬件覆盖不足")
        check_layout("after-reject")
        page.locator('[data-testid="09b-reject-diff-card"]').scroll_into_view_if_needed()
        shot("reject-before-after")
        check("rejection-before-after-diff-in-ui", {
            "decision_id": rej_body["decision"]["decision_id"],
            "diff_suggestions": rej_body["diff"]["suggestions"]["before_count"],
        })

        # Fresh UI advice request still honors persisted rejection.
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a3_info:
            page.locator('[data-testid="09b-advice-btn"]').click()
        a3 = a3_info.value.json()["advice"]
        assert all(s["field"] != "learning_rate" for s in a3["suggestions"]), a3["suggestions"]
        assert a3["rejected_suggestions"], "rejected_suggestions missing after fresh advice"
        expect(page.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_be_visible()
        check("rejection-persists-on-fresh-ui-advice")

        # Stale hardware: stale hardware filter shows 过期快照 in list; advice excludes stale positives from support.
        page.locator('[data-testid="09b-filter-hardware"]').fill("V100")
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url, timeout=20000):
            page.locator('[data-testid="09b-search-btn"]').click()
        panel_text = text_of("experience-advisor-panel")
        assert "过期快照（不作正向支持）" in panel_text, "stale hardware tag not visible in table"
        assert a3["stale_hardware"], "advice stale_hardware list empty despite pre-seeded stale runs"
        stale_ref_rows = [r for r in a3["refs"] if r.get("fact_id") in set(meta["stale_fact_ids"])]
        assert stale_ref_rows and all(r["usable_for_support"] is False for r in stale_ref_rows)
        assert all(s["field"] != "learning_rate" or s["value"] != 0.006 for s in a3["suggestions"])
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000):
            page.locator('[data-testid="09b-advice-btn"]').click()
        expect(page.locator('[data-testid="09b-stale-hardware-alert"]')).to_be_visible()
        check_layout("stale-hardware")
        page.locator('[data-testid="09b-stale-hardware-alert"]').scroll_into_view_if_needed()
        shot("stale-hardware-excluded")
        check("stale-hardware-excluded-from-support-and-visible", {
            "stale_count": len(a3["stale_hardware"]),
        })
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url, timeout=20000):
            page.locator('[data-testid="09b-reset-filters"]').click()

        # Contrary evidence: add real negative run at lr=0.002 -> contradiction with 2 positive runs at 0.002.
        con_plan = _make_plan_via_http(hc, pid, f"t-contra-neg-{width}",
                                      {"improved": False, "outcome": "REGRESSED", "decision": "RETAIN_BASELINE",
                                       "metrics": {"delta_corpus_chrfpp": -1.4}}, 0.002)
        _run_plan_http(hc, f"/api/v1/projects/{pid}", con_plan, "contra-1")
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as ac_info:
            page.locator('[data-testid="09b-advice-btn"]').click()
        ac = ac_info.value.json()["advice"]
        assert ac["contradictions"] and "CONTRADICTED_EVIDENCE" in ac["reason_codes"], ac["reason_codes"]
        assert all(s["field"] != "learning_rate" for s in ac["suggestions"])
        expect(page.locator('[data-testid="09b-contradictions-alert"]')).to_be_visible(timeout=15000)
        assert page.locator('[data-testid="09b-positive-refs"] li').count() >= 2
        assert page.locator('[data-testid="09b-negative-refs"] li').count() >= 2
        check_layout("contrary-evidence")
        page.locator('[data-testid="09b-contradictions-alert"]').scroll_into_view_if_needed()
        shot("contradiction-evidence")
        check("contrary-evidence-blocks-promotion-and-cites-both-sides", {
            "contradictions": len(ac["contradictions"]),
        })

        # Extract template from dirty run: strip secrets/paths and persist Chat draft + 05B template.
        tid_w = f"tpl-09b-ex-{width}"
        page.locator('[data-testid="09b-extract-run-input"]').fill(meta["dirty_run_id"])
        page.locator('[data-testid="09b-extract-tid-input"]').fill(tid_w)
        _ant_checkbox_input(page, "09b-extract-save-check").check()
        with page.expect_response(lambda r: r.url.endswith(f"/runs/{meta['dirty_run_id']}/extract-template")
                                  and r.request.method == "POST", timeout=30000) as ex_info:
            page.locator('[data-testid="09b-extract-submit"]').click()
        ex = ex_info.value.json()
        expect(page.locator('[data-testid="09b-extract-result"]')).to_be_visible(timeout=20000)
        expect(page.locator('[data-testid="09b-extract-valid"]')).to_contain_text("valid=true")
        assert ex["valid"] is True and ex["validation"]["valid"] is True
        proposal_text = page.locator('[data-testid="09b-extract-proposal-json"]').inner_text()
        for leak in (meta["dirty_secret"], meta["dirty_model_path"], meta["dirty_out_dir"],
                     "浏览器样本原文不得进入模板XYZ"):
            assert leak not in proposal_text, f"secret/path leaked into rendered proposal: {leak}"
            assert leak not in canonical(ex["template"]).decode("utf-8")
        cats = ex["redaction_summary"]["counts_by_category"]
        assert cats.get("secret", 0) >= 1 and cats.get("path", 0) >= 1, cats
        assert "model_path" in ex["unbound_fields"] and "api_key" in ex["unbound_fields"]
        assert ex["chat"] and ex["chat"]["execution_started"] is False
        assert ex["saved_template"] and ex["saved_template"]["revision"] == 1

        tg = hc.get(f"/api/v1/projects/{pid}/templates/{tid_w}")
        assert tg.status_code == 200 and tg.json()["revision"] == 1
        check_layout("after-extract")
        page.locator('[data-testid="09b-extract-result"]').scroll_into_view_if_needed()
        shot("extract-template")
        check("run-to-draft-strips-paths-secrets-and-saves-clean-template", {
            "removed_counts": cats, "template_id": tid_w,
        })

        # Open extracted template session directly in formal 05B TemplateDesignerPanel.
        page.locator('[data-testid="09b-open-in-designer"]').click()
        designer = page.locator('[data-testid="09b-embedded-designer"] [data-testid="r6-template-designer"]').first
        expect(designer).to_be_visible(timeout=30000)
        sid = ex["chat"]["session_id"]
        expect(designer).to_contain_text(f"session: {sid}", timeout=30000)
        expect(designer.locator('[aria-label="模板 ID"]').first).to_have_value(tid_w, timeout=30000)
        tid_input_val = designer.locator('[aria-label="模板 ID"]').first.input_value()
        check_layout("designer-opened")
        designer.scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -80)")
        page.wait_for_timeout(150)
        shot("designer-opened")
        check("extracted-chat-draft-opened-in-real-05b-designer", {
            "session_id": sid, "designer_template_id_value": tid_input_val,
        })

        # Cross-project negative checks executed inside browser context (fetch).
        expected_404_urls.add(f"{base_url}/api/v1/projects/{other_pid}/experience-advisor/runs/")
        expected_404_mode[0] += 1
        try:
            cross = page.evaluate(
                """async ([otherPid, runId, planId]) => {
                    const r1 = await fetch(`/api/v1/projects/${otherPid}/experience-advisor/runs/${runId}/extract-template`,
                                           {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
                    const r2 = await fetch(`/api/v1/projects/${otherPid}/experience-advisor/plans/${planId}/experiences`);
                    const r3 = await fetch(`/api/v1/projects/${otherPid}/experience-advisor/experiences?scope=global`);
                    const b3 = await r3.json();
                    return {extractOtherRunStatus: r1.status, planOtherStatus: r2.status,
                            otherGlobalMatched: b3.matched_total};
                }""", [other_pid, meta["run1_pos_id"], meta["plan_pos"]["plan_id"]],
            )
        finally:
            expected_404_mode[0] -= 1
            page.wait_for_timeout(150)
        assert cross["extractOtherRunStatus"] == 404 and cross["planOtherStatus"] == 404
        assert cross["otherGlobalMatched"] == 0, cross
        check("browser-fetch-cross-project-isolated", cross)

        # Keyboard focus accessibility smoke check.
        page.keyboard.press("Escape")
        page.evaluate("window.scrollTo(0,0)")
        page.locator("body").click(position={"x": 5, "y": 5})
        focused_tags = []
        for _ in range(6):
            page.keyboard.press("Tab")
            info = page.evaluate("() => ({tag: document.activeElement?.tagName || '', label: document.activeElement?.getAttribute('aria-label') || ''})")
            if info["tag"] and info["tag"] not in ("BODY", "HTML"):
                focused_tags.append(info)
        assert focused_tags, "keyboard Tab did not focus any interactive element"
        check("keyboard-tab-focus-reaches-controls", focused_tags[:3])

        # Refresh recovery (cold load from persistent SQLite, still zero mocks).
        page.reload(wait_until="domcontentloaded")
        expect(page.locator('[data-testid="09b-search-summary"]')).to_contain_text("匹配 ", timeout=30000)
        check_layout("after-refresh")
        check("refresh-recovers-persistent-ledger-without-mocks")

        # 09A facts from before rejection were never mutated or deleted.
        facts_after_map = {f["fact_id"]: f["fact_digest"] for f in svc.store.experience_facts(pid)}
        assert all(facts_after_map.get(k) == v for k, v in facts_before_map.items()), "09A Fact changed after rejection!"
        check("09a-facts-immutable-through-reject-and-extract", {
            "original_facts_count": len(facts_before_map),
            "final_facts_count": len(facts_after_map),
        })

        assert wr["page_errors"] == [], f"page errors: {wr['page_errors']}"
        assert wr["console_errors_unexpected"] == [], f"unexpected console errors: {wr['console_errors_unexpected'][:3]}"
        assert wr["request_failures_unexpected"] == [], f"unexpected request failures: {wr['request_failures_unexpected'][:3]}"
        assert wr["http_5xx_responses"] == [], f"5xx responses: wr['http_5xx_responses']"
        check("zero-page-console-unexpected-network-errors", {
            "aborted_cancellations": len(wr["request_abort_cancellations"]),
            "expected_404_console_resources": len(wr["console_expected_404s"]),
        })

        # Archive selected durable PNGs into docs/evidence/r6 (if requested).
        if archive_dir is not None:
            archive_dir.mkdir(parents=True, exist_ok=True)
            mapping = {
                "two-replays-suggested": "09B-advice-suggested",
                "reject-before-after": "09B-reject-diff",
                "contradiction-evidence": "09B-contradiction",
                "extract-template": "09B-extract-template",
                "designer-opened": "09B-designer-opened",
            }
            for label, arch_name in mapping.items():
                src = work_evidence / f"09B-{label}-{width}.png"
                if src.is_file():
                    shutil.copyfile(src, archive_dir / f"{arch_name}-{width}.png")
    finally:
        ctx.close()
        hc.close()
    wr["status"] = "PASS" if all(c["status"] == "PASS" for c in wr["checks"]) else "FAIL"
    wr["checks_passed"] = sum(1 for c in wr["checks"] if c["status"] == "PASS")
    wr["checks_total"] = len(wr["checks"])
    return wr


def encodeURIComponentSafe(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe="")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True,
                        help="New non-existent dir under D:/xDev/_tmp/xModel-Ext-i106-r6-k3 (name starting 09b-)")
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    parser.add_argument("--archive-evidence", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    work = args.work.expanduser().resolve()
    if work.exists():
        raise SystemExit("--work must be a new non-existent dir: " + str(work))
    work.mkdir(parents=True, exist_ok=False)
    (work / "tmp").mkdir()
    work_evidence = work / "evidence"
    work_evidence.mkdir()
    os.environ["TEMP"] = str(work / "tmp")
    os.environ["TMP"] = str(work / "tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    widths = [int(w.strip()) for w in args.widths.split(",") if w.strip()]
    report = {
        "schema": "xmodel-ext-r6-09b-browser-report-v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(work),
        "formal_component": "ExperienceAdvisorPanel imported from apps/web/src/IterationPanel.tsx; embedded TemplateDesignerPanel from apps/web/src/templates/TemplateDesigner.tsx",
        "mount_kind": "Vite production bundle in isolated temp mount-dist (apps/web/dist untouched); real create_app(svc) FastAPI + create_experience_advisor_router on uvicorn loopback TCP; real SQLite",
        "mock_routes_used": False, "playwright_route_calls": 0,
        "gpu_used": False, "downloads_used": False, "paid_api_used": False, "external_llm_called": False,
        "real_llm": "NOT_RUN", "real_external_llm": "NOT_RUN", "real_gpu": "NOT_RUN",
        "environment_probe_calls": 0, "env_probe_forbidden_patch_active": True,
        "width_runs": {}, "checks_passed_total": 0, "checks_total_total": 0,
    }

    tmp_base = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
    assert str(work).lower().startswith(str(tmp_base.resolve()).lower()), f"--work must be under {tmp_base}"
    assert work.name.startswith("09b-"), "work dir name must start with 09b-"

    approved = work / "approved"
    approved.mkdir()
    svc = ApplicationService(work / "state", approved_roots=(approved,))
    # Verify zero environment probes (hardware comes only from bound 09A snapshots / facts).
    def _forbid_probe(*a, **kw):
        report["environment_probe_calls"] += 1
        raise AssertionError("environment probe must NOT be called in 09B CPU browser verification")
    svc.environments.probe = _forbid_probe  # type: ignore[assignment]

    app = create_app(svc)
    adv = get_experience_advisor_service(svc)
    app.include_router(create_experience_advisor_router(adv))

    mount_src = work / "mount-src"
    mount_dist = work / "mount-dist"
    print("Building isolated Vite mount bundle...", flush=True)
    _write_mount_bundle(mount_src, mount_dist)
    print("Vite mount build done; seeding projects...", flush=True)

    project_metas = {}
    raw_keys = []
    # Phase 1 for ALL projects first: manual in-process claims run with supervisor never started.
    for w in widths:
        tag = f"w{w}"
        pid = svc.create_project(f"09B Chromium 项目 {w}", "translation")["id"]
        other_pid = svc.create_project(f"09B Chromium 隔离项目 {w}", "translation")["id"]
        project_metas[pid] = _seed_raw_runs(svc, app, pid, other_pid, tag, work)
        raw_keys.append(pid)
    # Phase 2 for ALL projects: HTTP plan runs via background supervisor (no manual claims afterwards).
    for pid in raw_keys:
        _seed_plan_runs(svc, app, project_metas[pid], work)
        print(f"Seeded project: {pid} (tag {project_metas[pid]['tag']})", flush=True)

    @app.get("/__09b/meta")
    def meta_route(project: str | None = None):
        if project and project in project_metas:
            return project_metas[project]
        # Default to first project for convenience.
        return project_metas[next(iter(project_metas))]

    @app.get("/")
    def index_route():
        return FileResponse(str(mount_dist / "index.html"), media_type="text/html")

    if (mount_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(mount_dist / "assets")), name="assets09b")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if server.started:
            try:
                r = httpx.get(base_url + "/api/v1/workspace", timeout=3.0)
                if r.status_code == 200:
                    break
            except Exception:
                pass
        time.sleep(0.1)
    else:
        raise SystemExit("uvicorn server failed to start")

    chrome = _find_chromium(args.chromium)
    rc = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True, args=["--no-sandbox"])
            try:
                for w in widths:
                    m = project_metas_for_width(project_metas, w)
                    wr = run_journey(browser, base_url, args.archive_evidence, work_evidence, svc, m, w)
                    report["width_runs"][str(w)] = wr
                    report["checks_passed_total"] += wr["checks_passed"]
                    report["checks_total_total"] += wr["checks_total"]
            finally:
                browser.close()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report["fatal_error"] = str(exc)
        report["traceback_tail"] = traceback.format_exc()[-2500:]
        rc = 1
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        for key in ("_r6_05c_plan_authority",):
            obj = svc.__dict__.get(key)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        adv.close()
        svc.close()

    all_ok = (rc == 0
              and set(report["width_runs"].keys()) == {str(w) for w in widths}
              and all(v["status"] == "PASS" for v in report["width_runs"].values())
              and report["environment_probe_calls"] == 0)
    report["status"] = "PASS" if all_ok else "FAIL"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["real_chromium"] = chrome
    report["boundaries"] = {
        "real_llm": "NOT_RUN（未加载真实 LLM 权重推理，未调用任何外部/付费 LLM；默认确定性离线 advisor + 可选注入 provider 已测）",
        "real_gpu": "NOT_RUN（环境探针被替换为调用即抛错，environment_probe_calls=0；硬件新鲜度来自 07A 持久化快照与 09A Fact）",
        "gpu_hardware_quality_claim": "NOT_PROVEN（正/反证据为工程 CPU 脚本化回执与 08A 受控 fixture，不代表模型真实质量提升）",
        "human_adoption": "未执行（所有 Decision/Advice 均 adoption=NOT_DETERMINED）",
        "independent_review": "NOT_RUN（本报告为 Builder 证据；09B DAG review=required 需独立上下文复审）",
        "commit_push": "NOT_RUN（按任务要求未提交）",
    }
    out_json = work_evidence / "09B-browser-report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"09B browser journey status={report['status']} checks={report['checks_passed_total']}/{report['checks_total_total']} rc={0 if all_ok else 1}", flush=True)
    return 0 if all_ok else 1


def project_metas_for_width(project_metas, w):
    for m in project_metas.values():
        if m["tag"] == f"w{w}":
            return m
    raise KeyError(w)


if __name__ == "__main__":
    sys.exit(main())
