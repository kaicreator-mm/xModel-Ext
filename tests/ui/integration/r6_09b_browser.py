"""Real Chromium 1280/390 journey for R6 09B on the REAL `App.tsx` shell + stock `create_app`.

- Formal page entry: real production bundle built from `apps/web` (`vite build --outDir <work>/app-dist`,
  `apps/web/dist` untouched), served at `/` from the SAME stock `create_app(svc)` instance.
  Navigates to `#/projects/<pid>/templates` and drives `ExperienceAdvisorPanel` mounted inside
  `App.tsx` (plus embedded `TemplateDesignerPanel` for run->draft continuation).
- Backend mount: stock `create_app(svc)` with ZERO manual `include_router` calls — asserts advisor
  routes are already registered by `create_app`.
- Data: real 05C plan pin/confirm/run via HTTP with FRESH 07A `CapabilitySnapshot` bound in
  `bindings.environment` (only FRESH hardware promotes), template preset `learning_rate` default
  `0.0005` + plan `overrides` lr so `changes_current=True`, raw 06A engine runs with UNKNOWN hardware
  and STALE snapshots (never promote), real 08A `IndependentEvaluationService` persisted
  Scorecards/Decision, real 09A Fact & RunExperience ledgers, real 01D ChatStore, real 05B RevisionStore.
- Zero Playwright route mocks, zero external network, zero GPU, zero external LLM
  (`real_llm=NOT_RUN`). Environment probes are monkeypatched to raise if called.

Usage:
  python tests/ui/integration/r6_09b_browser.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-browser-r2 \
      [--archive-evidence docs/evidence/r6] \
      [--summary-json docs/evidence/r6/09B-browser-report.json]
"""
from __future__ import annotations

import argparse
import hashlib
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
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from xmodel_ext.api import create_app
from xmodel_ext.contracts import RunSpec, canonical, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, TemplateRevision
from xmodel_ext.evaluation.independent import get_independent_evaluation_service, scenario_catalog
from xmodel_ext.workflow.engine import prepare_dag_graph, run_dag_graph
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.experience_advisor import get_experience_advisor_service
from xmodel_ext.workflow.service import ApplicationService


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return proc.stdout.strip() if proc.returncode == 0 else ""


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


def _build_real_app_bundle(app_dist: Path) -> None:
    """Production build of real apps/web (App.tsx entry) into temp --outDir only."""
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_js.is_file():
        raise SystemExit("apps/web dependencies missing (node_modules/vite not found)")
    cmd = ["node", str(vite_js), "build", "--outDir", str(app_dist), "--emptyOutDir"]
    proc = subprocess.run(cmd, cwd=str(web_dir), capture_output=True, text=True,
                          timeout=600, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"Vite real App build failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    if not (app_dist / "index.html").is_file():
        raise SystemExit("Vite real App build produced no index.html")


def _fresh_env_ref(svc, pid, tag):
    eid = f"env-fresh-{tag}"
    svc.environment_register(pid, {"project_id": pid, "id": eid, "name": f"fresh-{eid}", "transport": "local"})
    env_ref = svc.environments.get_environment(pid, eid).ref.to_dict()
    snap = CapabilitySnapshot.from_dict({
        "project_id": pid, "environment_id": eid, "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": time.time(), "ttl_seconds": 3600.0, "stale": False,
        "age_seconds": 0.0, "ref": env_ref,
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "name": "NVIDIA V100", "uuid": f"GPU-FRESH-{tag}"}]},
        "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
        "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
    })
    svc.environments.registry.save_snapshot(snap)
    return env_ref


def _make_plan_via_http(hc, pid, template_id, emit, run_lr, env_ref):
    """Plan with preset default lr=0.0005 and run override run_lr; FRESH env bound in bindings."""
    pb = f"/api/v1/projects/{pid}"
    preset_lr = 0.0005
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
            "learning_rate": {"type": "number", "default": preset_lr, "minimum": 0.0, "maximum": 1.0},
            "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 100000},
        },
        "metadata": {"task_type": "data"},
    }
    trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
    tdc = trev.to_dict()
    sv_r = hc.post(pb + "/templates", json={"template": tdc, "expected_revision": 0})
    assert sv_r.status_code < 400, f"save template -> {sv_r.status_code}: {sv_r.text[:600]}"
    bindings = {"template": tdc, "environment": env_ref}
    ov = {"learning_rate": run_lr}
    prev_r = hc.post(pb + "/plans/preview", json={"bindings": bindings, "overrides": ov})
    assert prev_r.status_code == 200, prev_r.text
    prev = prev_r.json()
    assert prev["preflight"]["state"] == "READY", prev["preflight"].get("blockers")
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    for path, body in [
        (pb + "/plans", {"bindings": bindings, "overrides": ov, "preview_digest": pdg}),
        (f"{pb}/plans/{plan_id}/confirm", {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-" + template_id}),
    ]:
        r = hc.post(path, json=body)
        assert r.status_code < 400, f"{path} -> {r.status_code}: {r.text[:800]}"
        if path.endswith("/confirm"):
            conf = r.json()
    return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
            "confirmation_id": conf["confirmation_id"], "template_id": template_id, "run_lr": run_lr}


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
    main_name = f"09B Chromium 项目 {tag}"
    other_name = f"09B 隔离切换项目 {tag}"
    meta = {"project_id": pid, "other_project_id": other_pid, "tag": tag,
            "main_project_name": main_name, "other_project_name": other_name}
    hc = TestClient(app, base_url="http://127.0.0.1")
    r = hc.put(pb + "/objectives/default", json={
        "languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4",
        "quality_priorities": ["quality"],
    })
    # Give switch target its own objective so project switch can also load a distinct objective.
    r_other = hc.put(f"/api/v1/projects/{other_pid}/objectives/default", json={
        "languages": ["en"], "domain": "general-corpus", "deployment": "cloud_batch",
        "quality_priorities": ["quality"],
    })
    hc.close()
    assert r.status_code == 200 and r_other.status_code == 200, (r.text, r_other.text)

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
             "apiSecret": "camel-secret-99887766", "model_id": "hy-mt-1p8b", "direction": "zh-my",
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

    facts = store.experience_facts(pid)
    dirty_fids = [f["fact_id"] for f in facts if f["run_id"] == dirty_rid]
    meta.update({
        "dirty_run_id": dirty_rid, "dirty_secret": dirty_secret,
        "dirty_model_path": dirty_model_path, "dirty_out_dir": dirty_out_dir,
        "dirty_fact_ids": dirty_fids, "stale_run_ids": stale_rids,
    })
    return meta


def _seed_plan_runs(svc, app, meta, work: Path):
    """Phase 2: 08A persisted evals + real HTTP 05C/06A plan runs bound to FRESH environment snapshot."""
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

    env_ref = _fresh_env_ref(svc, pid, tag)
    hc = TestClient(app, base_url="http://127.0.0.1")
    pos_plan = _make_plan_via_http(hc, pid, f"t-pos-{tag}",
                                  {"improved": True, "outcome": "IMPROVED",
                                   "metrics": {"delta_corpus_chrfpp": 1.6}}, 0.002, env_ref)
    run1_pos = _run_plan_http(hc, pb, pos_plan, "replay-1")
    neg_plan = _make_plan_via_http(hc, pid, f"t-neg-{tag}",
                                  {"improved": False, "outcome": "NO_GAIN", "decision": "RETAIN_BASELINE",
                                   "metrics": {"delta_corpus_chrfpp": -1.1}}, 0.05, env_ref)
    run1_neg = _run_plan_http(hc, pb, neg_plan, "neg-1")
    hc.close()

    facts = store.experience_facts(pid)
    pos_facts = [f for f in facts if f["run_id"] == run1_pos and f["metrics"]["negative_result"] is False]
    neg_facts = [f for f in facts if f["run_id"] == run1_neg and f["metrics"]["negative_result"] is True]
    stale_facts = [f for f in facts if f["run_id"] in meta["stale_run_ids"] and f["metrics"]["negative_result"] is False]
    assert pos_facts and neg_facts, (len(pos_facts), len(neg_facts))
    assert len(stale_facts) >= 2, f"expected stale facts bound with environment snapshot, got {len(stale_facts)}"
    for pf in pos_facts:
        snap_p = (pf.get("environment") or {}).get("snapshot") or {}
        assert snap_p.get("status") == "OBSERVED" and snap_p.get("stale") is False, "pos fact not bound to FRESH snapshot"
    for sf in stale_facts:
        assert (sf["environment"].get("snapshot") or {}).get("gpu", {}).get("devices"), "stale env snapshot missing GPU info"

    meta.update({
        "plan_pos": pos_plan, "run1_pos_id": run1_pos, "run2_pos_id": None,
        "fresh_env_ref": env_ref,
        "pos_fact_ids": [f["fact_id"] for f in pos_facts],
        "neg_fact_ids": [f["fact_id"] for f in neg_facts],
        "stale_fact_ids": [f["fact_id"] for f in stale_facts],
    })
    return meta


def _ant_checkbox_input(page, testid: str):
    return page.locator(
        f'[data-testid="{testid}"] input[type="checkbox"], input[data-testid="{testid}"]'
    ).first


_ACC_NAME_FN_JS = """(el) => {
  const ownAria = el.getAttribute('aria-label') || '';
  let lblBy = '';
  const ids = (el.getAttribute('aria-labelledby') || '').split(/\\s+/).filter(Boolean);
  for (const id of ids) { const t = document.getElementById(id); if (t) lblBy += ' ' + (t.innerText || ''); }
  let labelText = '';
  if (el.labels && el.labels.length) { for (const l of el.labels) labelText += ' ' + (l.innerText || ''); }
  const descAria = [...el.querySelectorAll('[aria-label]')].map(x => x.getAttribute('aria-label') || '').join(' ');
  return (ownAria || lblBy || labelText || el.innerText || descAria || el.getAttribute('title') || '').trim();
}"""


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
        "http_5xx_responses": [], "screenshots": [], "screenshots_work_temp": [],
        "archived_screenshots": [], "facts_captured": 0,
    }
    expected_404_urls = set()
    expected_404_mode = [0]

    def check(name, detail=None):
        wr["checks"].append({"name": name, "status": "PASS", "detail": detail})
        print(f"[{width}] PASS {name}", flush=True)

    page.on("pageerror", lambda err: wr["page_errors"].append(str(err)))

    def on_console(msg):
        if msg.type != "error":
            return
        u = (msg.location or {}).get("url") or ""
        txt = msg.text or ""
        is_expected_404 = (
            (expected_404_mode[0] > 0 or any(u.startswith(e) for e in expected_404_urls))
            or ("Failed to load resource" in txt and "404" in txt)
        )
        if is_expected_404:
            wr["console_expected_404s"].append({"text": txt[:160], "url": u})
        else:
            wr["console_errors_unexpected"].append({"text": txt[:400], "url": u})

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

    hc = httpx.Client(base_url=base_url, timeout=60.0)
    facts_before_map = {f["fact_id"]: f["fact_digest"] for f in svc.store.experience_facts(pid)}

    panel = page.locator('[data-testid="experience-advisor-panel"]').first

    def text_of(testid):
        if testid == "experience-advisor-panel":
            return panel.inner_text()
        return panel.locator(f'[data-testid="{testid}"]').first.inner_text()

    def click_tab(re_pattern):
        loc = panel.get_by_role("tab", name=re_pattern)
        if width >= 1000:
            loc.click()
        else:
            loc.evaluate("el => el.click()")

    def shot(label):
        p = work_evidence / f"09B-{label}-{width}.png"
        page.screenshot(path=str(p), full_page=False)
        wr["screenshots_work_temp"].append(str(p))
        return p

    def check_layout(label):
        page.keyboard.press("Escape")
        page.evaluate("window.scrollTo(0,0)")
        page.wait_for_timeout(120)
        m = page.evaluate("""() => {
          const root = document.querySelector('[data-testid="experience-advisor-panel"]');
          const rr = root ? root.getBoundingClientRect() : null;
          const els = root ? [...root.querySelectorAll('.ant-card, .ant-alert')] : [];
          const items = els.map(e => {
            const r = e.getBoundingClientRect();
            return {left: r.left, right: r.right, width: r.width};
          }).filter(x => x.width > 0);
          const wide = items.filter(x => x.right > window.innerWidth + 1 || x.left < -1 || x.width > window.innerWidth + 1);
          // P2-9: 390px text readability — Alert message/description never squeezed into 1-char column.
          const alertMsgs = root ? [...root.querySelectorAll('.ant-alert-message, .ant-alert-description')].map(e => {
            const r = e.getBoundingClientRect();
            const cs = getComputedStyle(e);
            return {width: r.width, text: (e.innerText || '').slice(0, 40), display: cs.display};
          }).filter(x => x.width > 0 && x.display !== 'none') : [];
          const narrowAlerts = alertMsgs.filter(x => x.width < 160);
          // Leaf visible text nodes (outside scrollable tables/tabs, pre, code, closed details) must fit viewport.
          const leafBad = [];
          if (root) {
            for (const el of root.querySelectorAll('*')) {
              if (el.closest('table, .ant-table, .ant-tabs-nav, pre, code, details:not([open]), [aria-hidden="true"], .ant-select-selection-search')) continue;
              if (el.closest('[style*="display: none"]')) continue;
              const tag = el.tagName;
              if (['SCRIPT', 'STYLE', 'PRE', 'CODE', 'INPUT', 'TEXTAREA'].includes(tag)) continue;
              const cs = getComputedStyle(el);
              if (cs.visibility === 'hidden' || cs.display === 'none') continue;
              const hasOwnText = [...el.childNodes].some(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim());
              if (!hasOwnText) continue;
              const r = el.getBoundingClientRect();
              if (r.width <= 0 || r.height <= 0) continue;
              if (r.right > window.innerWidth + 2 || r.left < -2) {
                if (leafBad.length < 5) leafBad.push({tag, left: Math.round(r.left), right: Math.round(r.right), text: el.textContent.slice(0, 40)});
              }
            }
          }
          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth,
                  rootLeft: rr ? rr.left : null, rootRight: rr ? rr.right : null,
                  wideCount: wide.length, wide: wide.slice(0, 4), checkedCount: items.length,
                  alertTextCount: alertMsgs.length, minAlertTextWidth: alertMsgs.length ? Math.min(...alertMsgs.map(a => a.width)) : null,
                  narrowAlerts: narrowAlerts.slice(0, 4), leafTextOverflow: leafBad};
        }""")
        assert m["scrollWidth"] <= width, f"{label}: document scrollWidth {m['scrollWidth']} > {width}"
        assert m["wideCount"] == 0, f"{label}: overflowing cards/alerts: {m['wide']}"
        assert m["rootLeft"] is not None and m["rootLeft"] >= -1 and m["rootRight"] <= width + 1, (
            f"{label}: 09B root exceeds viewport: {m['rootLeft']}..{m['rootRight']}")
        assert m["narrowAlerts"] == [], f"{label}: Alert text squeezed below 160px (1-char column): {m['narrowAlerts']}"
        assert m["leafTextOverflow"] == [], f"{label}: leaf text outside viewport at {width}px: {m['leafTextOverflow']}"
        check(label + ":layout-and-390-text-readability", {
            "scrollWidth": m["scrollWidth"], "checkedCardsAlerts": m["checkedCount"],
            "alertTextCount": m["alertTextCount"], "minAlertTextWidth": round(m["minAlertTextWidth"] or 0, 1),
        })

    try:
        # Real App.tsx formal templates route (hash route on real production bundle).
        page.goto(f"{base_url}/#/projects/{pid}/templates", wait_until="domcontentloaded")
        expect(page.locator(".page-heading h2").filter(has_text="训练模板")).to_be_visible(timeout=20000)
        expect(page.locator('[data-testid="app-09b-experience-section"]')).to_be_visible(timeout=20000)
        expect(panel).to_be_visible(timeout=30000)
        expect(panel.locator('[data-testid="09b-search-summary"]')).to_contain_text("匹配 ", timeout=30000)
        page.wait_for_function(
            "(document.querySelector('[data-testid=\"experience-advisor-panel\"] [data-testid=\"09b-search-summary\"]')?.innerText || '').match(/匹配 (\\d+) 条/)?.[1] > 0",
            timeout=30000,
        )
        assert f"/projects/{pid}/templates" in page.evaluate("() => window.location.hash")
        check("open-real-App-templates-page-and-initial-search", {
            "hash": page.evaluate("() => window.location.hash"),
            "summary": text_of("09b-search-summary"),
        })
        check_layout("initial")

        # 08A persisted Scorecards/Decision visible in UI tab (scoped to 09B panel).
        click_tab(re.compile("08A Scorecards"))
        expect(panel.locator(".ant-tabs-tabpane-active").first).to_contain_text("NOT_DETERMINED", timeout=10000)
        click_tab(re.compile("匹配事实"))
        check("08a-scorecards-decision-tab-rendered")

        # Plan-scoped view vs global.
        panel.locator("label").filter(has_text="计划内查看").first.click()
        panel.locator('[data-testid="09b-plan-id-input"]').fill(meta["plan_pos"]["plan_id"])
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and r.request.method == "GET",
                                  timeout=20000) as resp_info:
            panel.locator('[data-testid="09b-search-btn"]').click()
        ps_body = resp_info.value.json()
        assert ps_body["view_scope"] == "plan" and ps_body["matched_total"] >= 1, ps_body.get("matched_total")
        assert meta["run1_pos_id"][:12] in panel.locator("table").first.inner_text()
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
            panel.locator('[data-testid="09b-reset-filters"]').click()
        check_layout("after-plan-scope")

        # Five-dimension filters together match real facts.
        vals = {"model": "hy-mt", "language": "zh", "domain": "translation", "hardware": "V100", "deployment": "android_offline"}
        for k, v in vals.items():
            panel.locator(f'[data-testid="09b-filter-{k}"]').fill(v)
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and r.request.method == "GET",
                                  timeout=20000) as f_resp:
            panel.locator('[data-testid="09b-search-btn"]').click()
        fb = f_resp.value.json()
        assert fb["matched_total"] > 0, "combined 5-dimension matching filters returned 0"
        for k, v in vals.items():
            assert fb["filters"][k] in (v, [v]) or v in str(fb["filters"].get(k)), (k, fb["filters"])
        check("five-dimension-filters-combined-match", {"matched_total": fb["matched_total"]})

        # No-similar explicit in UI.
        panel.locator('[data-testid="09b-filter-hardware"]').fill("NO_SUCH_GPU_999")
        panel.locator('[data-testid="09b-search-btn"]').click()
        expect(panel.locator('[data-testid="09b-no-similar-alert"]')).to_be_visible(timeout=20000)
        expect(panel.locator('[data-testid="09b-no-similar-alert"]')).to_contain_text("无相似项")
        check_layout("no-similar")
        panel.locator('[data-testid="09b-no-similar-alert"]').scroll_into_view_if_needed()
        shot("no-similar-explicit")
        check("no-similar-explicit-ui-alert")
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url and "scope=global" in r.url,
                                  timeout=20000):
            panel.locator('[data-testid="09b-reset-filters"]').click()

        # Single FRESH observation non-promotion + UNKNOWN-hardware raw run also excluded from positive_refs.
        session_id = f"adv-browser-{width}"
        panel.locator('[data-testid="09b-advice-session-input"]').fill(session_id)
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a1_info:
            panel.locator('[data-testid="09b-advice-chat-btn"]').click()
        a1 = a1_info.value.json()["advice"]
        expect(panel.locator('[data-testid="09b-advice-state"]')).to_have_text("UNKNOWN", timeout=20000)
        assert a1["suggestions"] == [] and a1["hypotheses"], (a1["state"], len(a1["hypotheses"]))
        hyp_text = text_of("09b-hypotheses")
        assert "learning_rate" in hyp_text and "1/2" in hyp_text, hyp_text
        assert page.locator('[data-testid="09b-positive-refs"] li').count() >= 1
        assert page.locator('[data-testid="09b-negative-refs"] li').count() >= 1
        # Only FRESH run1 (not stale 0.006 nor UNKNOWN-hardware dirty 0.004) in positive_refs.
        pos_ref_runs = {r.get("run_id") for r in a1["positive_refs"]}
        assert meta["run1_pos_id"] in pos_ref_runs, pos_ref_runs
        assert meta["dirty_run_id"] not in pos_ref_runs and not (pos_ref_runs & set(meta["stale_run_ids"])), (
            "UNKNOWN/STALE hardware run leaked into positive_refs", pos_ref_runs)
        for rf in a1["refs"]:
            if rf.get("fact_id") in set(meta["dirty_fact_ids"]):
                assert rf["usable_for_support"] is False, rf
        transcript = text_of("09b-chat-transcript")
        assert "正例（" in transcript and "反例（" in transcript, transcript[:300]
        assert any(fid in transcript for fid in meta["pos_fact_ids"]), "positive fact_id not in Chat transcript"
        assert any(fid in transcript for fid in meta["neg_fact_ids"]), "negative fact_id not in Chat transcript"
        check_layout("single-observation")
        panel.locator('[data-testid="09b-advice-state"]').scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -120)")
        shot("single-observation")

        # Real 01D ChatStore refs are RevisionStore-resolvable; proposal.revision_refs == draft.refs.
        c_resp = hc.get(f"/api/v1/projects/{pid}/chats/{session_id}/messages")
        assert c_resp.status_code == 200, c_resp.text
        cb = c_resp.json()
        assert cb["execution_started"] is False and cb["training_authorized"] is False
        assert cb["draft"]["state"] == "DRAFT" and cb["draft"]["source"] == "DETERMINISTIC_ADVISOR"
        assert len(cb["draft"]["proposal"]["positive_examples"]) >= 1
        assert len(cb["draft"]["proposal"]["counterexamples"]) >= 1
        assert cb["draft"]["refs"] and cb["draft"]["proposal"]["revision_refs"] == cb["draft"]["refs"]
        kinds_seen = set()
        plans_list = hc.get(f"/api/v1/projects/{pid}/plans", params={"limit": 50}).json()
        plan_items = plans_list if isinstance(plans_list, list) else (plans_list.get("items") or [])
        for r in cb["draft"]["refs"]:
            assert r["project_id"] == pid and r["kind"] in ("template", "plan", "objective", "environment"), r
            kinds_seen.add(r["kind"])
            if r["kind"] == "template":
                tr = hc.get(f"/api/v1/projects/{pid}/templates/{r['id']}", params={"revision": r["revision"]})
                assert tr.status_code == 200 and tr.json()["digest"] == r["digest"], (r, tr.status_code)
            elif r["kind"] == "objective":
                tr = hc.get(f"/api/v1/projects/{pid}/objectives/{r['id']}")
                assert tr.status_code == 200 and tr.json()["digest"] == r["digest"], (r, tr.status_code)
            elif r["kind"] == "environment":
                tr = hc.get(f"/api/v1/projects/{pid}/environments/{r['id']}", params={"revision": r["revision"]})
                assert tr.status_code == 200 and tr.json()["digest"] == r["digest"], (r, tr.status_code)
            elif r["kind"] == "plan":
                assert any(str(pl.get("plan_id") or pl.get("id")) == r["id"]
                           and str(pl.get("plan_digest") or pl.get("digest")) == r["digest"]
                           for pl in plan_items), r
        assert "plan" in kinds_seen or "objective" in kinds_seen, f"non-template refs must be preserved: {kinds_seen}"
        check("single-observation-not-promoted-and-chat-refs-revisionstore-resolvable", {
            "chat_revision": cb["draft"]["revision"], "state": a1["state"],
            "revision_refs": len(cb["draft"]["refs"]),
        })

        # Replay #2 of the exact same pinned plan -> FRESH SUGGESTED (UNKNOWN dirty run still excluded).
        pos2_rid = _run_plan_http(hc, f"/api/v1/projects/{pid}", meta["plan_pos"], "replay-2")
        assert pos2_rid != meta["run1_pos_id"]
        meta["run2_pos_id"] = pos2_rid
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a2_info:
            panel.locator('[data-testid="09b-advice-chat-btn"]').click()
        a2 = a2_info.value.json()["advice"]
        expect(panel.locator('[data-testid="09b-advice-state"]')).to_have_text("SUGGESTED", timeout=20000)
        expect(panel.locator('[data-testid="09b-advice-adoption-tag"]')).to_have_text("adoption=NOT_DETERMINED")
        lr_sug = next(s for s in a2["suggestions"] if s["field"] == "learning_rate" and s.get("task_id") == "train-node")
        assert lr_sug["value"] == 0.002 and lr_sug["distinct_run_count"] == 2, (lr_sug["value"], lr_sug["distinct_run_count"])
        assert set([meta["run1_pos_id"], pos2_rid]).issubset(set(lr_sug["source_run_ids"]))
        assert meta["dirty_run_id"] not in lr_sug["source_run_ids"]
        assert all(s["freshness_state"] == "FRESH" for s in lr_sug["sources"])
        assert lr_sug["changes_current"] is True and lr_sug["current_value"] == 0.0005, (
            "expected current_value=preset default 0.0005 != suggested 0.002", lr_sug["current_value"])
        expect(panel.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_have_count(0)
        check_layout("two-replays-suggested")
        panel.locator('[data-testid="09b-advice-state"]').scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -120)")
        shot("two-replays-suggested")
        check("two-real-plan-replays-fresh-only-promote-suggestion", {
            "run1": meta["run1_pos_id"], "run2": pos2_rid, "lr_value": lr_sug["value"],
            "distinct_runs": lr_sug["distinct_run_count"], "current_value": lr_sug["current_value"],
        })

        # Pre-rejection Chat revision for verifying rejection syncs ChatStore.
        pre_rej_c = hc.get(f"/api/v1/projects/{pid}/chats/{session_id}/messages").json()
        pre_rej_rev = pre_rej_c["draft"]["revision"]

        # Reject learning_rate with explicit confirmation -> before/after diff + ChatStore sync in UI.
        panel.locator('[data-testid="09b-choose-reject-learning_rate"]').first.click()
        expect(panel.locator('[data-testid="09b-selected-reject-label"]')).to_contain_text("learning_rate")
        reason = f"Chromium-{width}实测拒绝：硬件覆盖不足，拒绝采用该学习率"
        panel.locator('[data-testid="09b-reject-reason"]').fill(reason)
        cb_loc = _ant_checkbox_input(page, "09b-reject-confirm-check")
        cb_loc.check()
        expect(cb_loc).to_be_checked()
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/reject") and r.request.method == "POST",
                                  timeout=30000) as rej_info:
            panel.locator('[data-testid="09b-submit-reject"]').click()
        assert rej_info.value.status == 200, f"reject HTTP {rej_info.value.status}: {rej_info.value.text()[:800]}"
        rej_body = rej_info.value.json()
        assert rej_body["facts_unchanged"] is True
        assert rej_body["before"]["state"] == "SUGGESTED"
        assert rej_body["after"]["suggestions"] == []
        assert rej_body["diff"]["evidence_preserved"] is True
        # P1-9: after preserves before baseline/current/eval switches.
        for key in ("baseline_parameters_input", "current_parameters_input", "include_evaluations",
                    "require_semantic_complete"):
            assert rej_body["after"].get(key) == rej_body["before"].get(key), f"after lost before.{key}"
        # P2-3: reject synchronizes ChatStore and UI renders res.chat (post-reject draft), not old chat.
        assert rej_body["chat"] is not None and rej_body["chat_session_id"] == session_id
        assert rej_body["chat"]["revision"] > pre_rej_rev
        assert rej_body["chat"]["messages"], "post-rejection chat must carry messages"
        expect(panel.locator('[data-testid="09b-reject-diff-card"]')).to_be_visible(timeout=20000)
        expect(panel.locator('[data-testid="09b-advice-state"]')).to_have_text("UNKNOWN")
        diff_lines = text_of("09b-reject-diff-lines")
        assert "状态变化：SUGGESTED → UNKNOWN" in diff_lines, diff_lines
        assert "事实账本未改变：是" in diff_lines
        expect(panel.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_contain_text("硬件覆盖不足")
        chat_text_after_rej = text_of("09b-chat-transcript")
        assert "09B 用户拒绝建议已生效" in chat_text_after_rej, (
            "UI chat transcript must show post-rejection ChatStore messages, got: " + chat_text_after_rej[-300:])
        server_chat_now = hc.get(f"/api/v1/projects/{pid}/chats/{session_id}/messages").json()
        assert server_chat_now["draft"]["revision"] == rej_body["chat"]["revision"]
        assert server_chat_now["draft"]["proposal"]["last_rejection_decision_id"] == rej_body["decision"]["decision_id"]
        check_layout("after-reject")
        panel.locator('[data-testid="09b-reject-diff-card"]').scroll_into_view_if_needed()
        shot("reject-before-after")
        check("rejection-before-after-diff-and-chat-sync-in-ui", {
            "decision_id": rej_body["decision"]["decision_id"],
            "chat_revision_before": pre_rej_rev, "chat_revision_after": rej_body["chat"]["revision"],
        })

        # Fresh UI advice request still honors persisted rejection.
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as a3_info:
            panel.locator('[data-testid="09b-advice-btn"]').click()
        a3 = a3_info.value.json()["advice"]
        assert all(s["field"] != "learning_rate" or s.get("task_id") != "train-node" for s in a3["suggestions"]), a3["suggestions"]
        assert a3["rejected_suggestions"], "rejected_suggestions missing after fresh advice"
        expect(panel.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_be_visible()
        check("rejection-persists-on-fresh-ui-advice")

        # Stale hardware: stale hardware filter shows 过期快照 in list; advice excludes stale positives from support.
        panel.locator('[data-testid="09b-filter-hardware"]').fill("V100")
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url, timeout=20000):
            panel.locator('[data-testid="09b-search-btn"]').click()
        panel_text = text_of("experience-advisor-panel")
        assert "过期快照（不作正向支持）" in panel_text, "stale hardware tag not visible in table"
        assert a3["stale_hardware"], "advice stale_hardware list empty despite pre-seeded stale runs"
        stale_ref_rows = [r for r in a3["refs"] if r.get("fact_id") in set(meta["stale_fact_ids"])]
        assert stale_ref_rows and all(r["usable_for_support"] is False for r in stale_ref_rows)
        assert all(s["field"] != "learning_rate" or s["value"] != 0.006 for s in a3["suggestions"])
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000):
            panel.locator('[data-testid="09b-advice-btn"]').click()
        expect(panel.locator('[data-testid="09b-stale-hardware-alert"]')).to_be_visible()
        check_layout("stale-hardware")
        panel.locator('[data-testid="09b-stale-hardware-alert"]').scroll_into_view_if_needed()
        shot("stale-hardware-excluded")
        check("stale-hardware-excluded-from-support-and-visible", {
            "stale_count": len(a3["stale_hardware"]),
        })
        with page.expect_response(lambda r: "/experience-advisor/experiences" in r.url, timeout=20000):
            panel.locator('[data-testid="09b-reset-filters"]').click()

        # Contrary evidence: add real FRESH negative run at lr=0.002 (same model/hardware/task) -> contradiction.
        con_plan = _make_plan_via_http(hc, pid, f"t-contra-neg-{width}",
                                      {"improved": False, "outcome": "REGRESSED", "decision": "RETAIN_BASELINE",
                                       "metrics": {"delta_corpus_chrfpp": -1.4}}, 0.002, meta["fresh_env_ref"])
        _run_plan_http(hc, f"/api/v1/projects/{pid}", con_plan, "contra-1")
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as ac_info:
            panel.locator('[data-testid="09b-advice-btn"]').click()
        ac = ac_info.value.json()["advice"]
        assert ac["contradictions"] and "CONTRADICTED_EVIDENCE" in ac["reason_codes"], ac["reason_codes"]
        assert all(s["field"] != "learning_rate" or s.get("task_id") != "train-node" for s in ac["suggestions"])
        expect(panel.locator('[data-testid="09b-contradictions-alert"]')).to_be_visible(timeout=15000)
        assert page.locator('[data-testid="09b-positive-refs"] li').count() >= 2
        assert page.locator('[data-testid="09b-negative-refs"] li').count() >= 2
        check_layout("contrary-evidence")
        panel.locator('[data-testid="09b-contradictions-alert"]').scroll_into_view_if_needed()
        shot("contradiction-evidence")
        check("contrary-evidence-same-value-fresh-blocks-promotion", {
            "contradictions": len(ac["contradictions"]),
        })

        # Extract template from dirty run: strip secrets/paths/model binding and persist Chat draft + 05B template.
        tid_w = f"tpl-09b-ex-{width}"
        panel.locator('[data-testid="09b-extract-run-input"]').fill(meta["dirty_run_id"])
        panel.locator('[data-testid="09b-extract-tid-input"]').fill(tid_w)
        _ant_checkbox_input(page, "09b-extract-save-check").check()
        with page.expect_response(lambda r: r.url.endswith(f"/runs/{meta['dirty_run_id']}/extract-template")
                                  and r.request.method == "POST", timeout=30000) as ex_info:
            panel.locator('[data-testid="09b-extract-submit"]').click()
        ex = ex_info.value.json()
        expect(panel.locator('[data-testid="09b-extract-result"]')).to_be_visible(timeout=20000)
        expect(panel.locator('[data-testid="09b-extract-valid"]')).to_contain_text("valid=true")
        assert ex["valid"] is True and ex["validation"]["valid"] is True
        proposal_text = panel.locator('[data-testid="09b-extract-proposal-json"]').inner_text()
        for leak in (meta["dirty_secret"], meta["dirty_model_path"], meta["dirty_out_dir"],
                     "浏览器样本原文不得进入模板XYZ", "camel-secret-99887766"):
            assert leak not in proposal_text, f"secret/path leaked into rendered proposal: {leak}"
            assert leak not in canonical(ex["template"]).decode("utf-8")
        cats = ex["redaction_summary"]["counts_by_category"]
        assert cats.get("secret", 0) >= 1 and cats.get("path", 0) >= 1, cats
        assert "model_path" in ex["unbound_fields"] and "api_key" in ex["unbound_fields"]
        for bad_unb in ("command", "sample_text", "model_id"):
            assert bad_unb not in ex["unbound_fields"], bad_unb
        assert ex["chat"] and ex["chat"]["execution_started"] is False
        assert ex["saved_template"] and ex["saved_template"]["revision"] == 1
        # Saved template_ref included in persisted Chat refs (P1-6) and resolvable in RevisionStore.
        ex_chat_view = hc.get(f"/api/v1/projects/{pid}/chats/{ex['chat']['session_id']}/messages").json()
        t_refs = [r for r in ex_chat_view["draft"]["refs"] if r.get("kind") == "template" and r.get("id") == tid_w]
        assert t_refs and any(r["revision"] == 1 for r in t_refs), ex_chat_view["draft"]["refs"]

        tg = hc.get(f"/api/v1/projects/{pid}/templates/{tid_w}")
        assert tg.status_code == 200 and tg.json()["revision"] == 1
        # Hardcoded concrete model_id/protocol_digest stripped from template node params (P2-9).
        for node in ex["template"]["nodes"]:
            np = node.get("parameters") or {}
            assert "model_id" not in np and "protocol_digest" not in np, np
        check_layout("after-extract")
        panel.locator('[data-testid="09b-extract-result"]').scroll_into_view_if_needed()
        shot("extract-template")
        check("run-to-draft-strips-paths-secrets-binding-and-saves-clean-template", {
            "removed_counts": cats, "template_id": tid_w, "chat_refs_count": len(ex_chat_view["draft"]["refs"]),
        })

        # Open extracted template session directly in formal 05B TemplateDesignerPanel.
        panel.locator('[data-testid="09b-open-in-designer"]').click()
        designer = panel.locator('[data-testid="09b-embedded-designer"] [data-testid="r6-template-designer"]').first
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
                    const r4 = await fetch(`/api/v1/projects/${otherPid}/experience-advisor/advice`, {
                        method: 'POST', headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({objective: {languages: ['zh'], domain: 'translation'}, persist_chat: false, now: 1})
                    });
                    return {extractOtherRunStatus: r1.status, planOtherStatus: r2.status,
                            otherGlobalMatched: b3.matched_total, otherAdvNowStatus: r4.status};
                }""", [other_pid, meta["run1_pos_id"], meta["plan_pos"]["plan_id"]],
            )
        finally:
            expected_404_mode[0] -= 1
            page.wait_for_timeout(150)
        assert cross["extractOtherRunStatus"] == 404 and cross["planOtherStatus"] == 404
        assert cross["otherGlobalMatched"] == 0 and cross["otherAdvNowStatus"] == 200, cross
        check("browser-fetch-cross-project-isolated-and-client-now-accepted-as-ignored", cross)

        # Keyboard accessibility: (a) every visible button in 09B panel has non-empty accessible name;
        # (b) Tab focus sequence focuses only controls with non-empty accessible labels.
        page.keyboard.press("Escape")
        kb = page.evaluate("""(accSrc) => {
          const root = document.querySelector('[data-testid="experience-advisor-panel"]');
          const accName = eval('(' + accSrc + ')');
          const btns = [...root.querySelectorAll('button')].filter(b => {
            const r = b.getBoundingClientRect();
            return r.width > 0 && r.height > 0 && getComputedStyle(b).visibility !== 'hidden';
          });
          const unlabeledBtns = btns.filter(b => !accName(b)).map(b => b.outerHTML.slice(0, 120));
          return {buttonCount: btns.length, unlabeledButtons: unlabeledBtns};
        }""", _ACC_NAME_FN_JS)
        assert kb["buttonCount"] >= 5 and kb["unlabeledButtons"] == [], kb
        panel.locator('[data-testid="09b-advice-btn"]').scroll_into_view_if_needed()
        panel.locator('[data-testid="09b-advice-btn"]').focus()
        focused_labels = []
        for _ in range(14):
            page.keyboard.press("Tab")
            info = page.evaluate("""(accSrc) => {
              const el = document.activeElement;
              if (!el) return {tag: ''};
              const name = eval('(' + accSrc + ')')(el);
              return {tag: el.tagName || '', name: name.slice(0, 80), testid: el.getAttribute('data-testid') || ''};
            }""", _ACC_NAME_FN_JS)
            if info["tag"] and info["tag"] not in ("BODY", "HTML"):
                assert info["name"], f"focused interactive element has empty accessible name: {info}"
                focused_labels.append({"tag": info["tag"], "name": info["name"][:40]})
        assert len(focused_labels) >= 5, f"Tab did not reach interactive controls: {focused_labels}"
        check("keyboard-labels-nonempty-and-buttons-labeled", {
            "panel_buttons": kb["buttonCount"], "tab_focused_sample": focused_labels[:4],
        })

        # Strong refresh recovery: persistent ledger + rejection suppression + server ChatStore draft intact.
        pre_reload_chat = hc.get(f"/api/v1/projects/{pid}/chats/{session_id}/messages").json()
        page.reload(wait_until="domcontentloaded")
        expect(page.locator(".page-heading h2").filter(has_text="训练模板")).to_be_visible(timeout=20000)
        expect(panel.locator('[data-testid="09b-search-summary"]')).to_contain_text("匹配 ", timeout=30000)
        page.wait_for_function(
            "(document.querySelector('[data-testid=\"experience-advisor-panel\"] [data-testid=\"09b-search-summary\"]')?.innerText || '').match(/匹配 (\\d+) 条/)?.[1] > 0",
            timeout=30000,
        )
        # Reload / initial mount must NOT overwrite post-rejection ChatStore draft with anything else.
        post_reload_chat = hc.get(f"/api/v1/projects/{pid}/chats/{session_id}/messages").json()
        assert post_reload_chat["draft"]["revision"] == pre_reload_chat["draft"]["revision"] == rej_body["chat"]["revision"]
        assert post_reload_chat["draft"]["proposal"]["last_rejection_decision_id"] == rej_body["decision"]["decision_id"]
        # After reload, fresh advice from reloaded UI still suppresses rejected learning_rate.
        panel.locator('[data-testid="09b-advice-session-input"]').fill(session_id)
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as ar_info:
            panel.locator('[data-testid="09b-advice-btn"]').click()
        ar = ar_info.value.json()["advice"]
        assert all(s["field"] != "learning_rate" or s.get("task_id") != "train-node" for s in ar["suggestions"]), ar["suggestions"]
        assert ar["rejected_suggestions"]
        expect(panel.locator('[data-testid="09b-rejected-suggestions-alert"]')).to_be_visible(timeout=15000)
        check_layout("after-refresh")
        check("refresh-recovers-ledger-rejection-suppression-and-post-reject-chat-draft", {
            "chat_revision_unchanged": post_reload_chat["draft"]["revision"],
            "rejected_suggestions": len(ar["rejected_suggestions"]),
        })

        # P2-7 project switch via real App topbar Select: all stale ids/filters/drafts cleared, no cross-project leak.
        # Dirty the filter inputs and plan scope first so we prove they get reset (not merely empty by default).
        panel.locator('[data-testid="09b-filter-model"]').fill("dirty-filter-must-reset")
        panel.locator("label").filter(has_text="计划内查看").first.click()
        panel.locator('[data-testid="09b-plan-id-input"]').fill(meta["plan_pos"]["plan_id"])
        panel.locator('[data-testid="09b-extract-run-input"]').fill("dirty-run-must-reset")

        page.locator(".project-select").click()
        page.locator(".ant-select-dropdown:visible .ant-select-item-option").filter(
            has_text=meta["other_project_name"]).first.click()
        page.wait_for_function(f"window.location.hash.includes('/projects/{other_pid}/templates')", timeout=15000)
        expect(panel.locator('[data-testid="09b-search-summary"]')).to_contain_text("匹配 0 ", timeout=30000)
        expect(panel.locator('[data-testid="09b-no-similar-alert"]')).to_be_visible(timeout=20000)
        assert panel.locator('[data-testid="09b-filter-model"]').input_value() == ""
        assert panel.locator('[data-testid="09b-extract-run-input"]').input_value() == ""
        # reject-reason textarea is only rendered while a rejection target is selected: count 0 proves reset.
        assert panel.locator('[data-testid="09b-reject-reason"]').count() == 0
        assert panel.locator('[data-testid="09b-selected-reject-label"]').count() == 0
        assert panel.locator('[data-testid="09b-advice-result"]').count() == 0, "prior project advice leaked after project switch"
        assert panel.locator('[data-testid="09b-reject-diff-card"]').count() == 0
        assert panel.locator('[data-testid="09b-extract-result"]').count() == 0
        assert panel.locator('[data-testid="09b-embedded-designer"]').count() == 0
        # Plan scope reset to global: switch back to plan radio to inspect planId input is empty (not old plan_id).
        panel.locator("label").filter(has_text="计划内查看").first.click()
        assert panel.locator('[data-testid="09b-plan-id-input"]').input_value() == ""
        panel.locator('[data-testid="09b-reset-filters"]').click()
        check_layout("after-project-switch-away")
        check("project-switch-resets-stale-plan-run-filters-advice-and-extract", {"new_project": other_pid})

        # Switch back to main project via topbar Select: clean state, fresh search of current project only.
        page.locator(".project-select").click()
        page.locator(".ant-select-dropdown:visible .ant-select-item-option").filter(
            has_text=meta["main_project_name"]).first.click()
        page.wait_for_function(f"window.location.hash.includes('/projects/{pid}/templates')", timeout=15000)
        page.wait_for_function(
            "(document.querySelector('[data-testid=\"experience-advisor-panel\"] [data-testid=\"09b-search-summary\"]')?.innerText || '').match(/匹配 (\\d+) 条/)?.[1] > 0",
            timeout=30000,
        )
        assert panel.locator('[data-testid="09b-advice-result"]').count() == 0
        assert panel.locator('[data-testid="09b-filter-model"]').input_value() == ""
        check("project-switch-back-loads-current-project-cleanly")

        # Round 3 P1-1: strict domain default NO_SIMILAR on search & advice + explicit opt-in hypotheses-only.
        obj_cross = {"languages": ["zh", "my"], "domain": "cross-domain-empty-browser-xyz",
                     "deployment": "android_offline_q4"}
        a_cross_def = hc.post(f"/api/v1/projects/{pid}/experience-advisor/advice",
                              json={"objective": obj_cross, "persist_chat": False}).json()["advice"]
        assert a_cross_def["state"] == "NO_SIMILAR_EVIDENCE" and a_cross_def["no_similar_experience"] is True
        assert a_cross_def["suggestions"] == [] and a_cross_def["domain_fallback_used"] is False
        a_cross_opt = hc.post(f"/api/v1/projects/{pid}/experience-advisor/advice",
                              json={"objective": obj_cross, "persist_chat": False,
                                    "allow_domain_fallback": True}).json()["advice"]
        assert a_cross_opt["state"] == "NO_SIMILAR_EVIDENCE" and a_cross_opt["suggestions"] == []
        assert a_cross_opt["no_similar_experience"] is True and a_cross_opt["domain_fallback_used"] is True
        assert a_cross_opt["hypotheses"] and all(h["promoted"] is False for h in a_cross_opt["hypotheses"])
        check("cross-domain-strict-default-and-optin-http-hypotheses-only", {
            "default_state": a_cross_def["state"], "opt_state": a_cross_opt["state"],
            "opt_hypotheses": len(a_cross_opt["hypotheses"]),
        })

        # UI opt-in checkbox produces fallback warning Alert; default (unchecked) strict has no fallback and no SUGGESTED.
        panel.locator('[aria-label="09B目标领域"]').fill("cross-domain-empty-browser-xyz")
        cb_fb = _ant_checkbox_input(page, "09b-allow-domain-fallback-check")
        cb_fb.check()
        expect(cb_fb).to_be_checked()
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as afb_info:
            panel.locator('[data-testid="09b-advice-btn"]').click()
        afb = afb_info.value.json()["advice"]
        assert afb["domain_fallback_used"] is True and afb["suggestions"] == []
        expect(panel.locator('[data-testid="09b-domain-fallback-alert"]')).to_be_visible(timeout=15000)
        expect(panel.locator('[data-testid="09b-domain-fallback-tag"]')).to_be_visible()
        expect(panel.locator('[data-testid="09b-advice-state"]')).to_have_text("NO_SIMILAR_EVIDENCE")
        expect(panel.locator('[data-testid="09b-advice-no-similar-tag"]')).to_be_visible()
        check_layout("cross-domain-fallback-warning")
        shot("cross-domain-fallback-warning")

        cb_fb.uncheck()
        expect(cb_fb).not_to_be_checked()
        with page.expect_response(lambda r: r.url.endswith("/experience-advisor/advice") and r.request.method == "POST",
                                  timeout=30000) as afb2_info:
            panel.locator('[data-testid="09b-advice-btn"]').click()
        afb2 = afb2_info.value.json()["advice"]
        assert afb2["domain_fallback_used"] is False and afb2["suggestions"] == [] and afb2["state"] == "NO_SIMILAR_EVIDENCE"
        expect(panel.locator('[data-testid="09b-domain-fallback-alert"]')).to_have_count(0)
        # Restore objective domain to translation for clean state.
        panel.locator('[aria-label="09B目标领域"]').fill("translation")
        check("cross-domain-ui-optin-warning-alert-and-strict-no-similar", {
            "optin_fallback_used": afb["domain_fallback_used"], "default_fallback_used": afb2["domain_fallback_used"],
        })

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
        assert wr["http_5xx_responses"] == [], f"5xx responses: {wr['http_5xx_responses'][:3]}"
        check("zero-page-console-unexpected-network-errors", {
            "aborted_cancellations": len(wr["request_abort_cancellations"]),
            "expected_404_console_resources": len(wr["console_expected_404s"]),
        })

        # Archive selected durable PNGs into docs/evidence/r6 and index by repo-relative POSIX paths.
        if archive_dir is not None:
            archive_dir.mkdir(parents=True, exist_ok=True)
            mapping = {
                "two-replays-suggested": "09B-advice-suggested",
                "reject-before-after": "09B-reject-diff",
                "contradiction-evidence": "09B-contradiction",
                "extract-template": "09B-extract-template",
                "designer-opened": "09B-designer-opened",
            }
            repo_resolved = REPO_ROOT.resolve()
            for label, arch_name in mapping.items():
                src = work_evidence / f"09B-{label}-{width}.png"
                if src.is_file():
                    dst = (archive_dir / f"{arch_name}-{width}.png").resolve()
                    shutil.copyfile(src, dst)
                    try:
                        rel = dst.relative_to(repo_resolved).as_posix()
                    except ValueError:
                        rel = os.path.relpath(dst, repo_resolved).replace("\\", "/")
                    wr["screenshots"].append(rel)
                    wr["archived_screenshots"].append({"path": rel, "sha256": _sha256_file(dst)})
    finally:
        ctx.close()
        hc.close()
    wr["status"] = "PASS" if all(c["status"] == "PASS" for c in wr["checks"]) else "FAIL"
    wr["checks_passed"] = sum(1 for c in wr["checks"] if c["status"] == "PASS")
    wr["checks_total"] = len(wr["checks"])
    return wr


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
    app_dist = work / "app-dist"
    print("Building real apps/web production bundle into temp app-dist...", flush=True)
    _build_real_app_bundle(app_dist)
    print("Real App.tsx bundle built.", flush=True)

    report = {
        "schema": "xmodel-ext-r6-09b-browser-report-v2",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(work),
        "formal_component": "ExperienceAdvisorPanel mounted in real apps/web/src/App.tsx route.page==='templates' (re-exported from apps/web/src/templates/index.ts); embedded TemplateDesignerPanel from apps/web/src/templates/TemplateDesigner.tsx",
        "formal_page_entry": "App.tsx templates block -> #/projects/<pid>/templates (additive alongside 09C TemplateDesignerPanel and ToolWorkspace; 09C home/legacy blocks untouched)",
        "mount_kind": "Real Vite production build of apps/web served at '/' from stock create_app(svc) (advisor router included by create_app itself, zero manual include_router); real SQLite; uvicorn loopback TCP",
        "create_app_builtin_advisor_router_verified": False,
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

    def _forbid_probe(*a, **kw):
        report["environment_probe_calls"] += 1
        raise AssertionError("environment probe must NOT be called in 09B CPU browser verification")
    svc.environments.probe = _forbid_probe  # type: ignore[assignment]

    # Stock create_app: advisor router is wired inside create_app (P1-10).
    app = create_app(svc)
    adv = get_experience_advisor_service(svc)
    adv_paths = [getattr(r, "path", "") for r in app.routes]
    builtin_advice = f"/api/v1/projects/{{project_id}}/experience-advisor/advice" in adv_paths
    report["create_app_builtin_advisor_router_verified"] = builtin_advice
    if not builtin_advice:
        raise SystemExit("stock create_app(svc) is missing built-in 09B advisor router")

    project_metas = {}
    raw_keys = []
    # Phase 1 for ALL projects first: manual in-process claims run with supervisor never started.
    for w in widths:
        tag = f"w{w}"
        pid = svc.create_project(f"09B Chromium 项目 {tag}", "translation")["id"]
        other_pid = svc.create_project(f"09B 隔离切换项目 {tag}", "translation")["id"]
        project_metas[pid] = _seed_raw_runs(svc, app, pid, other_pid, tag, work)
        raw_keys.append(pid)
    # Phase 2 for ALL projects: HTTP plan runs via background supervisor (no manual claims afterwards).
    for pid in raw_keys:
        _seed_plan_runs(svc, app, project_metas[pid], work)
        print(f"Seeded project: {pid} (tag {project_metas[pid]['tag']})", flush=True)

    # Serve real App production bundle from the same FastAPI app (only '/' and '/assets' added).
    @app.get("/", include_in_schema=False)
    def index_route():
        return FileResponse(str(app_dist / "index.html"), media_type="text/html")

    if (app_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(app_dist / "assets")), name="assets09b_app")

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
              and report["create_app_builtin_advisor_router_verified"] is True
              and report["environment_probe_calls"] == 0)
    report["status"] = "PASS" if all_ok else "FAIL"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["real_chromium"] = chrome
    head_sha = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    remote_sha = _git("rev-parse", "origin/task/i106-r6-local")
    porcelain = _git("status", "--porcelain")
    dirty = bool(porcelain.strip())
    non_evidence_lines = [ln for ln in porcelain.splitlines()
                          if ln.strip() and "docs/evidence/r6/" not in ln]
    report["git"] = {
        "branch": branch, "head_sha": head_sha, "origin_task_sha": remote_sha,
        "worktree_dirty_at_run": dirty, "porcelain_line_count": len(porcelain.splitlines()) if porcelain else 0,
        "worktree_dirty_excluding_evidence_dir": bool(non_evidence_lines),
        "non_evidence_porcelain": non_evidence_lines[:20],
        "note": "Runtime git snapshot at browser run time; authoritative commit SHA & push status are recorded in the final evidence summary.",
    }
    pushed_now = bool(head_sha and remote_sha and head_sha == remote_sha and not dirty)
    report["boundaries"] = {
        "real_llm": "NOT_RUN（未加载真实 LLM 权重推理，未调用任何外部/付费 LLM；默认确定性离线 advisor）",
        "real_gpu": "NOT_RUN（环境探针被替换为调用即抛错，environment_probe_calls=0；硬件新鲜度来自 07A 持久化 FRESH/STALE 快照与 09A Fact）",
        "gpu_hardware_quality_claim": "NOT_PROVEN（正/反证据为工程 CPU 脚本化回执与 08A 受控 fixture，不代表模型真实质量提升）",
        "human_adoption": "未执行（所有 Decision/Advice 均 adoption=NOT_DETERMINED）",
        "independent_review": "NOT_RUN（本报告为 Builder 自测证据，不构成独立 Review PASS；独立复审由独立上下文执行）",
        "commit_push_at_run_time": (
            f"HEAD={head_sha} origin/task/i106-r6-local={remote_sha} worktree_dirty={dirty} "
            f"head_equals_remote_and_clean={pushed_now}"
        ),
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
