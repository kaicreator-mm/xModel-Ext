"""Real Chromium 1280/390 journey for R6 08A independent evaluation & selection.

Starts real FastAPI ApplicationService + real SQLite ledgers (04C EvaluationProtocolStore,
08A independent-evaluations.sqlite3, workspace.sqlite3) on a loopback TCP uvicorn server,
serving built apps/web/dist from the SAME origin. Uses real 02A model imports, a real 06A
DAG run with persisted node predictions, real /studio/eval/protocols persistence and real
08A HTTP evaluation routes. Zero Playwright route mocks; no downloads, no paid API, no GPU.

Usage:
  python tests/ui/integration/r6_08a_browser.py --evidence <new-empty-dir> --summary-json <optional.json>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import httpx
import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import sync_playwright, expect

from xmodel_ext.api import create_app
from xmodel_ext.evaluation.independent import fixture_bundle, make_fixture_runner, scenario_catalog
from xmodel_ext.workflow.service import ApplicationService

# Code identity bound into the report (independent review R5 P3-b: every browser report
# must tie its checks to the exact code that produced them).
SOURCE_FILES_FOR_HASH = [
    "apps/web/src/App.tsx",
    "apps/web/src/route.ts",
    "apps/web/src/api.ts",
    "apps/web/src/EvaluationStudioPanel.tsx",
    "apps/web/src/style.css",
    "src/xmodel_ext/evaluation/independent.py",
    "src/xmodel_ext/evaluation/protocol.py",
    "src/xmodel_ext/evaluation/lab.py",
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*args):
    out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False)
    return out.stdout.strip() if out.returncode == 0 else None


def _code_identity(dist: Path):
    dirty = _git("status", "--short", "--untracked-files=no") or ""
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_tree": _git("rev-parse", "HEAD^{tree}"),
        "git_dirty_tracked_files": [line for line in dirty.splitlines() if line.strip()],
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "dist_index_sha256": _sha256_file(dist / "index.html"),
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in SOURCE_FILES_FOR_HASH},
    }


def _find_chromium(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_chrome = os.environ.get("CHROME_PATH")
    if env_chrome:
        candidates.append(Path(env_chrome))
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
    return None


def write_safetensors(path):
    header = {"model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)
    return path


def make_model_dir(root, name, tag):
    p = Path(root) / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2, "hidden_size": 4,
    }), encoding="utf-8")
    write_safetensors(p / "model.safetensors")
    (p / "tokenizer.json").write_text(json.dumps({"version": "1.0", "tag": tag}), encoding="utf-8")
    return p


def eng_node(nid, params):
    return {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": params, "depends_on": [],
    }


def seed_server(svc, base_url):
    """Seed real project, real 02A model imports, real saved protocol, real 06A DAG run via TCP HTTP."""
    approved = Path(svc.root).parent / "approved"
    approved.mkdir(parents=True, exist_ok=True)
    hc = httpx.Client(base_url=base_url, timeout=60.0)

    def post(path, body):
        r = hc.post(path, json=body)
        assert r.status_code < 400, f"{path} -> {r.status_code}: {r.text[:800]}"
        return r.json()

    pid = post("/api/v1/projects", {"name": "08A Chromium 真实评测项目", "domain": "translation"})["id"]
    other_pid = post("/api/v1/projects", {"name": "08A 其它隔离项目", "domain": "translation"})["id"]
    pbase = f"/api/v1/projects/{pid}"

    imports = []
    for name, tag in (("m-base", "base"), ("m-cand", "cand")):
        mdir = make_model_dir(approved, name, tag)
        prev = post(pbase + "/imports/preview", {"kind": "model", "source": str(mdir), "license": "apache-2.0"})
        committed = post(pbase + "/imports/commit", {
            "kind": "model", "preview_digest": prev["preview_digest"],
            "request_key": "ck-" + name, "license": "apache-2.0",
        })
        imports.append({"id": committed["id"], "revision": committed["revision"], "digest": committed["digest"]})

    scens = {s["id"]: s for s in scenario_catalog(pid)}
    s_imp = scens["bidirectional_improve"]
    saved = post(pbase + "/studio/eval/protocols", {
        "eval_method": s_imp["protocol"]["eval_method"],
        "selection_policy": s_imp["protocol"]["selection_policy"],
        "title": "08A 浏览器保存协议",
    })
    from xmodel_ext.evaluation.independent import resolve_protocol
    expected_pdg = resolve_protocol(s_imp["protocol"], project_id=pid).protocol_digest
    assert saved["protocol_digest"] == expected_pdg

    # Real 06A DAG run: two nodes emit fixture predictions; persisted in task output by real supervisor.
    b_sc = fixture_bundle("std-bidirectional_improve", role="DEV_SELECTION")
    gen_b = make_fixture_runner("baseline")
    gen_c = make_fixture_runner("candidate_improved")
    out_b = gen_b(b_sc["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
    out_c = gen_c(b_sc["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
    slim = lambda outs: [{"id": o["id"], "text": o["text"], "status": o["status"],
                          "eos_reached": o["eos_reached"], "generated_tokens": o["generated_tokens"]} for o in outs]
    tdict = {
        "project_id": pid, "template_id": "t-08a-browser", "revision": 1, "title": "08A 节点评测种子",
        "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
        "nodes": [
            eng_node("base-node", {"emit": {"predictions": slim(out_b), "model_digest": "a" * 64}}),
            eng_node("cand-node", {"emit": {"predictions": slim(out_c), "model_digest": "b" * 64}}),
        ],
        "parameters": {"seed": {"type": "integer", "default": 0, "minimum": 0}},
        "metadata": {"task_type": "data"},
    }
    from xmodel_ext.contracts.template_graph import TemplateRevision
    trev = TemplateRevision(**{k: v for k, v in tdict.items() if k in TemplateRevision.__dataclass_fields__})
    td = trev.to_dict()
    svc.template_save(pid, td)
    prev = post(pbase + "/plans/preview", {"bindings": {"template": td}, "overrides": {}})
    assert prev["preflight"]["state"] == "READY", prev["preflight"].get("issues")
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    post(pbase + "/plans", {"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg})
    conf = post(f"{pbase}/plans/{plan_id}/confirm", {
        "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-08a-browser"})
    hold = post(f"{pbase}/plans/{plan_id}/runs", {
        "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
        "request_key": "rk-08a-browser", "confirmation_id": conf["confirmation_id"]})
    assert hold["state"] == "HOLD"
    disp = post(f"{pbase}/plans/{plan_id}/runs/{hold['run_id']}/dispatch", {"confirmed": True, "background": True})
    run_id = disp["run_id"]
    deadline = time.monotonic() + 60.0
    startup_resumes = 0
    body = None
    while time.monotonic() < deadline:
        st = hc.get(f"{pbase}/runs/{run_id}")
        assert st.status_code == 200, st.text
        body = st.json()
        if body["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
            assert body["state"] == "COMPLETE", body
            break
        tasks = body.get("tasks") or []
        if (body["state"] == "INTERRUPTED" and startup_resumes < 3 and tasks
                and all(t.get("status") == "PENDING" for t in tasks)):
            rb = {"action": "resume", "background": True}
            if isinstance(body.get("generation"), int):
                rb["expected_generation"] = body["generation"]
            rr = hc.post(f"{pbase}/runs/{run_id}/actions", json=rb)
            assert rr.status_code in (200, 409), rr.text
            startup_resumes += 1
            time.sleep(0.3)
        time.sleep(0.1)
    else:
        raise AssertionError(f"seed DAG run did not complete: {body and body.get('state')}")

    hc.close()
    return {
        "pid": pid, "other_pid": other_pid, "imports": imports, "run_id": run_id,
        "plan_id": plan_id, "startup_resumes_for_worker_launch": startup_resumes,
        "saved_protocol_digest": saved["protocol_digest"],
        "saved_protocol_id": saved["id"], "saved_protocol_revision": saved["revision"],
    }


def run_journey(browser, base_url, out, seed, width):
    height = 900 if width >= 1000 else 844
    ctx = browser.new_context(viewport={"width": width, "height": height})
    page = ctx.new_page()
    pid = seed["pid"]
    wr = {
        "width": width, "height": height, "checks": [], "page_errors": [],
        "console_errors_unexpected": [], "request_failures": [], "screenshots": [],
    }

    def check(name, detail=None):
        wr["checks"].append({"name": name, "status": "PASS", "detail": detail})

    page.on("pageerror", lambda err: wr["page_errors"].append(str(err)))

    def on_console(msg):
        if msg.type == "error":
            wr["console_errors_unexpected"].append({"text": msg.text[:400], "url": msg.location.get("url")})

    page.on("console", on_console)
    page.on("requestfailed", lambda req: wr["request_failures"].append({"url": req.url, "error": str(req.failure)}))
    counters = {"compare_posts": 0}

    def on_request(req):
        if req.method == "POST" and req.url.endswith("/evaluation/compare"):
            counters["compare_posts"] += 1
    page.on("request", on_request)

    def text_sel(testid):
        return page.locator(f'[data-testid="{testid}"]').inner_text()

    def expect_text(testid, expected, timeout=30000):
        expect(page.locator(f'[data-testid="{testid}"]')).to_have_text(expected, timeout=timeout)

    def check_layout(label):
        page.keyboard.press("Escape")
        page.evaluate("window.scrollTo(0,0)")
        m = page.evaluate("""() => {
          const root = document.querySelector('[data-testid="independent-eval-panel"]');
          const cards = root ? [...root.querySelectorAll('.ant-card')].map(c => {
            const r = c.getBoundingClientRect();
            return {left: r.left, right: r.right, width: r.width};
          }) : [];
          const wide = cards.filter(c => c.width > 0 && (c.right > window.innerWidth + 1 || c.left < -1 || c.width > window.innerWidth + 1));
          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth, wideCount: wide.length, wide: wide.slice(0, 5), cardCount: cards.length};
        }""")
        assert m["scrollWidth"] <= width, f"{label} scrollWidth {m['scrollWidth']} > {width}: {m}"
        assert m["wideCount"] == 0, f"{label} cards overflow viewport: {m}"
        check(label + ":layout-no-horizontal-overflow", m)

    def choose_select(wrap_testid, option_text):
        page.locator(f'[data-testid="{wrap_testid}"] .ant-select-selector').first.click()
        opt = page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option').filter(has_text=option_text).first
        opt.wait_for(state="visible", timeout=10000)
        opt.click()
        page.keyboard.press("Escape")

    def run_scenario(option_label, expected_outcome, expected_decision, shot=None):
        choose_select("indep-scenario-select", option_label)
        page.locator('[data-testid="indep-run-btn"]').click()
        expect_text("indep-outcome-value", expected_outcome, timeout=40000)
        expect_text("indep-decision-value", expected_decision, timeout=15000)
        if shot:
            p = out / shot
            page.screenshot(path=str(p), full_page=True)
            wr["screenshots"].append(str(p))

    try:
        # 1. Cold open formal app route (legacy evaluation entry mounted inside formal App shell).
        page.goto(base_url + f"/#/legacy/evaluation/{pid}", wait_until="domcontentloaded")
        page.locator('[data-testid="independent-eval-panel"]').wait_for(state="visible", timeout=30000)
        page.locator('[data-testid="indep-scenario-select"] .ant-select-selection-item').wait_for(state="visible", timeout=30000)
        check("cold-open-panel-and-boundaries-visible",
              {"tags": text_sel("indep-boundaries-tags")})
        assert "真实 GPU: NOT_RUN" in text_sel("indep-boundaries-tags")
        assert "真实 COMET: NOT_RUN" in text_sel("indep-boundaries-tags")

        # 2. L3 / prompt scenario matrix in real browser against real service.
        run_scenario("单独比较（单方向提升）", "IMPROVED", "RECOMMEND_CANDIDATE", f"08a-{width}-single-direction.png")
        assert "候选 S" in text_sel("indep-recommended-label")
        assert "adoption=NOT_DETERMINED" in page.locator('[data-testid="indep-eval-decision"]').inner_text()
        # Direction summary + 2 domain rows = 3 slice rows in each scorecard.
        rows1 = page.locator('[data-testid="indep-scorecard-1"] .ant-table-row').count()
        assert rows1 == 3, f"expected 1 direction + 2 domain rows, got {rows1}"
        check("single-direction-metric-recommend-and-domain-slices", {"slice_rows": rows1})

        run_scenario("双向相反（一升一降）", "PARTIAL_IMPROVEMENT", "RETAIN_BASELINE")
        assert "基线 J" in text_sel("indep-retained-label")
        sc1_text = page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        assert "medical" in sc1_text and "general" in sc1_text
        check("bidirectional-opposite-retains-baseline-with-domain-breakdown")

        run_scenario("缺 COMET（排序依赖 COMET）", "MISSING_METRIC", "RETAIN_BASELINE")
        null_cells = page.locator('[data-testid="indep-scorecard-1"] .indep-comet-null').count()
        assert null_cells == 6, f"expected all 6 direction/domain COMET cells null, got {null_cells}"
        assert "MISSING_METRIC:comet" in page.locator('[data-testid="indep-reason-codes"]').inner_text()
        check("missing-comet-null-never-zero-policy-gated", {"null_comet_cells_in_candidate": null_cells})

        run_scenario("语义待审不采纳", "PENDING_REVIEW", "RETAIN_BASELINE")
        assert "PENDING_REVIEW" in page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        assert "无（未推荐候选）" in text_sel("indep-recommended-label")
        check("pending-semantics-never-adopted-despite-chrfpp-gain")

        run_scenario("语义退化不采纳", "HARD_CONSTRAINT_FAILED", "RETAIN_BASELINE")
        assert "SEMANTIC_DEGRADED" in page.locator('[data-testid="indep-reason-codes"]').inner_text()
        assert "DEGRADED" in page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        check("semantic-degraded-never-adopted-despite-chrfpp-gain")

        run_scenario("无收益保留基线", "NO_GAIN", "RETAIN_BASELINE")
        assert "基线 J" in text_sel("indep-retained-label")
        check("no-gain-retains-baseline")

        run_scenario("截断 / EOS 未达上限", "HARD_CONSTRAINT_FAILED", "RETAIN_BASELINE")
        check("truncation-hard-constraint-blocks-promotion")

        run_scenario("协议不匹配不可比", "INCOMPARABLE", "RETAIN_BASELINE")
        assert "不可比（comparable=false" in text_sel("indep-comparable-value")
        assert "协议摘要不一致" in page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        assert "PROTOCOL_MISMATCH" in page.locator('[data-testid="indep-reason-codes"]').inner_text()
        check("protocol-mismatch-incomparable-null-deltas")

        run_scenario("单独模型评测（无对照）", "SINGLE_MODEL_ONLY", "HOLD")
        assert page.locator('[data-testid="indep-scorecard-0"]').count() == 1
        assert page.locator('[data-testid="indep-scorecard-1"]').count() == 0
        check("single-model-only-scorecard-hold-no-baseline")

        # #100 batch parity and batch anomaly fallback to 1.
        run_scenario("#100 batch 1/4/8 与 EOS 核对（一致）", "IMPROVED", "RECOMMEND_CANDIDATE", f"08a-{width}-batch-parity.png")
        bb_text = page.locator('[data-testid="indep-batch-block-1"]').inner_text()
        assert "batch 1/4/8 核对完成：等价一致，未触发回退" in bb_text
        assert "等价一致" in bb_text
        check("batch-1-4-8-parity-eos-comet-facts-verified")

        run_scenario("批量异常回退 batch 1", "IMPROVED", "RECOMMEND_CANDIDATE", f"08a-{width}-batch-anomaly.png")
        bb_cand = page.locator('[data-testid="indep-batch-block-1"]').inner_text()
        bb_base = page.locator('[data-testid="indep-batch-block-0"]').inner_text()
        assert "批量异常已回退 batch_size=1" in bb_cand
        assert "选定 batch=1" in bb_cand
        assert "批量异常已回退 batch_size=1" not in bb_base
        check("batch-anomaly-falls-back-to-1-only-for-anomalous-model")
        check_layout("after-scenario-matrix")

        # 3. Persistence deep link: reload with ?eval_id=... must GET persisted receipt with zero new compare POSTs.
        eval_id = page.evaluate("new URLSearchParams(window.location.search).get('eval_id')")
        assert eval_id and str(eval_id).startswith("ie-"), f"expected eval_id in URL query, got {eval_id}"
        assert f"eval_id={eval_id}" in page.url
        counters["compare_posts"] = 0
        page.reload(wait_until="domcontentloaded")
        expect_text("indep-outcome-value", "IMPROVED", timeout=30000)
        assert "已从持久化回执读取/已持久化" in page.locator('[data-testid="indep-eval-denominators"]').inner_text()
        assert counters["compare_posts"] == 0, f"reload must not re-run compare, got {counters['compare_posts']}"
        check("deep-link-refresh-loads-persisted-scorecards-decision-with-zero-rerun", {"evaluation_id": eval_id})

        # Recent run click loads receipt without POSTing new evaluation.
        counters["compare_posts"] = 0
        first_open = page.locator('[data-testid^="indep-open-run-"]').first
        first_open.wait_for(state="visible", timeout=15000)
        first_open.click()
        page.locator('[data-testid="indep-eval-denominators"]').filter(has_text="已从持久化回执读取/已持久化").wait_for(timeout=15000)
        assert counters["compare_posts"] == 0
        check("recent-run-receipt-open-is-read-only")

        # 4. Saved 04C protocol selection through UI by protocol_digest.
        page.goto(base_url + f"/#/legacy/evaluation/{pid}", wait_until="domcontentloaded")
        page.locator('[data-testid="independent-eval-panel"]').wait_for(state="visible", timeout=30000)
        page.locator('[data-testid="indep-scenario-select"] .ant-select-selection-item').wait_for(state="visible", timeout=30000)
        choose_select("indep-scenario-select", "双向一致提升")
        choose_select("indep-protocol-source-select", "04C 已保存协议版本")
        choose_select("indep-saved-protocol-select", "08A 浏览器保存协议")
        page.locator('[data-testid="indep-run-btn"]').click()
        expect_text("indep-outcome-value", "IMPROVED", timeout=30000)
        expect(page.locator('[data-testid="indep-eval-denominators"]')).to_contain_text(seed["saved_protocol_digest"], timeout=10000)
        check("saved-04c-protocol-selected-by-digest-over-http")

        # 5. Model library flow: legacy model library link -> 08A library mode with real /models entries.
        page.goto(base_url + f"/#/legacy/models/{pid}", wait_until="domcontentloaded")
        link = page.get_by_text("前往 08A 独立评测与选优", exact=False).first
        link.wait_for(state="visible", timeout=20000)
        link.click()
        page.wait_for_url("**source=library**", timeout=20000)
        page.locator('[data-testid="indep-library-models-select"]').wait_for(state="visible", timeout=30000)
        # Open multiple select and pick first two real imported model options.
        page.locator('[data-testid="indep-library-models-select"] .ant-select-selector').click()
        opts = page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option')
        expect(opts.first).to_be_visible(timeout=15000)
        assert opts.count() >= 2, f"expected >=2 model library items from /models, got {opts.count()}"
        labels = [opts.nth(0).inner_text(), opts.nth(1).inner_text()]
        opts.nth(0).click()
        opts.nth(1).click()
        page.keyboard.press("Escape")
        page.get_by_text("对所选模型库引用使用受控样例预测", exact=False).click()
        page.locator('[data-testid="indep-run-btn"]').click()
        expect_text("indep-outcome-value", "IMPROVED", timeout=30000)
        expect_text("indep-decision-value", "RECOMMEND_CANDIDATE", timeout=15000)
        p_lib = out / f"08a-{width}-library.png"
        page.screenshot(path=str(p_lib), full_page=True)
        wr["screenshots"].append(str(p_lib))
        check("model-library-real-items-fixture-profile-comparison", {"selected_options": labels})

        # Uncheck controlled fixture -> model weights have no bound executor -> honest NOT_RUN metrics null.
        page.get_by_text("对所选模型库引用使用受控样例预测", exact=False).click()
        page.locator('[data-testid="indep-run-btn"]').click()
        expect_text("indep-outcome-value", "NOT_RUN", timeout=30000)
        expect_text("indep-decision-value", "HOLD", timeout=15000)
        assert "未测量 (null)" in page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        check("unexecuted-model-library-refs-honest-not-run-no-fabricated-metrics")
        check_layout("after-library-flow")

        # 6. Plan node flow via deep link: real 06A node outputs -> shared service -> PENDING_REVIEW retained baseline.
        node_url = base_url + f"/?source=node&scenario=bidirectional_improve&run_id={seed['run_id']}&task_ids=base-node,cand-node#/legacy/evaluation/{pid}"
        page.goto(node_url, wait_until="domcontentloaded")
        expect(page.locator('input[aria-label="节点计划运行 run_id"]')).to_have_value(seed["run_id"], timeout=20000)
        expect(page.locator('input[aria-label="节点 task_id 列表"]')).to_have_value("base-node,cand-node", timeout=10000)
        page.locator('[data-testid="indep-run-btn"]').click()
        expect_text("indep-outcome-value", "PENDING_REVIEW", timeout=40000)
        expect_text("indep-decision-value", "RETAIN_BASELINE", timeout=15000)
        assert "SCORED" in page.locator('[data-testid="indep-scorecard-1"]').inner_text()
        p_node = out / f"08a-{width}-node.png"
        page.screenshot(path=str(p_node), full_page=True)
        wr["screenshots"].append(str(p_node))
        check("plan-node-real-persisted-predictions-shared-service-unreviewed-hold-baseline")

        # 7. Client-side invalid node form rejected without any network POST.
        page.locator('input[aria-label="节点 task_id 列表"]').fill("base-node,base-node")
        counters["compare_posts"] = 0
        page.locator('[data-testid="indep-run-btn"]').click()
        expect(page.locator('[data-testid="indep-eval-error"]')).to_contain_text("重复", timeout=10000)
        assert counters["compare_posts"] == 0, "client validation error must not issue POST"
        check("client-duplicate-node-task-input-rejected-before-network")

        check_layout("final-layout")

        p_full = out / f"08a-{width}-full-page.png"
        page.screenshot(path=str(p_full), full_page=True)
        wr["screenshots"].append(str(p_full))

        assert wr["page_errors"] == [], f"page errors at {width}: {wr['page_errors']}"
        assert wr["console_errors_unexpected"] == [], f"unexpected console errors at {width}: {wr['console_errors_unexpected']}"
        assert wr["request_failures"] == [], f"unexpected request failures at {width}: {wr['request_failures']}"
        check("zero-pageerror-zero-unexpected-console-error-zero-request-failure")
        return wr
    finally:
        ctx.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", default=None)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    args = parser.parse_args()

    out = args.evidence.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("evidence dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    dist = Path(args.dist).resolve() if args.dist else (REPO_ROOT / "apps" / "web" / "dist")
    index_file = dist / "index.html"
    if not index_file.is_file():
        raise SystemExit("dist build missing: " + str(index_file))

    chrome = _find_chromium(args.chromium)
    if not chrome:
        raise SystemExit("Chromium binary not found")

    state_dir = out / "state"
    (state_dir / "approved").mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(state_dir / "app"), approved_roots=[str(state_dir / "approved")])

    def forbidden_probe(*a, **kw):
        raise AssertionError("08A browser journey must never probe GPU environments")
    svc.environment_probe = forbidden_probe
    svc.environments.probe = forbidden_probe

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-08a-build-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist):
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn server failed to start"
    base_url = f"http://127.0.0.1:{port}"

    report = {
        "task": "R6 08A 独立评测和选优", "base_url": base_url, "chromium_executable": chrome,
        "evidence_dir": str(out), "real_comet": "NOT_RUN", "real_gpu": "NOT_RUN",
        "model_download": "NOT_RUN", "paid_api": "NOT_RUN", "route_mocks": 0,
        "code_identity": _code_identity(dist),
        "seed": None, "widths": {}, "http_boundary_checks": [],
    }
    ok = False
    try:
        seed = seed_server(svc, base_url)
        report["seed"] = seed
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chrome, headless=True, args=["--no-sandbox"])
            report["chromium_version"] = browser.version
            try:
                for w in [int(x) for x in args.widths.split(",") if x.strip()]:
                    report["widths"][str(w)] = run_journey(browser, base_url, out, seed, w)
            finally:
                browser.close()

        # HTTP-level negative boundary checks against the same real running server (no browser console noise).
        hc = httpx.Client(base_url=base_url, timeout=30.0)
        pid = seed["pid"]
        pbase = f"/api/v1/projects/{pid}"
        s = scenario_catalog(pid)[0]
        r_fit = hc.post(pbase + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": s["protocol"],
            "dataset": {"fixture": "fit-http", "role": "FIT", "directions": ["zh-my"]},
        })
        assert r_fit.status_code == 400 and r_fit.json()["field_errors"][0]["code"] == "INVALID_EVAL_ROLE", r_fit.text
        report["http_boundary_checks"].append({"case": "FIT dataset role rejected HTTP 400", "status": r_fit.status_code,
                                               "code": r_fit.json()["field_errors"][0]["code"]})
        r_hold = hc.post(pbase + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": s["protocol"],
            "dataset": {"path": str(state_dir / "approved" / "holdout.jsonl"), "role": "DEV_SELECTION"},
        })
        assert r_hold.status_code == 400 and r_hold.json()["field_errors"][0]["code"] == "FORBIDDEN_DATASET_PATH", r_hold.text
        report["http_boundary_checks"].append({"case": "holdout file path rejected HTTP 400 before FS open",
                                               "status": r_hold.status_code})
        cross = hc.get(f"/api/v1/projects/{seed['other_pid']}/evaluation/runs/{'ie-not-here'}")
        assert cross.status_code == 404
        report["http_boundary_checks"].append({"case": "cross-project run lookup HTTP 404", "status": 404})
        hc.close()

        ok = True
        return 0
    finally:
        (out / "08a-browser-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        server.should_exit = True
        thread.join(timeout=20)
        svc.close()
        if args.summary_json is not None:
            summary = {
                "task": report["task"], "chromium_version": report.get("chromium_version"),
                "real_comet": "NOT_RUN", "real_gpu": "NOT_RUN",
                "route_mocks": 0, "code_identity": report["code_identity"],
                "passed": ok,
                "widths": {
                    k: {
                        "checks_passed": sum(1 for c in v["checks"] if c["status"] == "PASS"),
                        "checks": v["checks"],
                        "page_errors": v["page_errors"],
                        "console_errors_unexpected": v["console_errors_unexpected"],
                        "request_failures": v["request_failures"],
                    } for k, v in report["widths"].items()
                },
                "http_boundary_checks": report["http_boundary_checks"],
                "full_report_temp_path": str(out / "08a-browser-report.json"),
            }
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "ok": ok, "report": str(out / "08a-browser-report.json"),
            "widths": {k: len(v["checks"]) for k, v in report["widths"].items()},
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
