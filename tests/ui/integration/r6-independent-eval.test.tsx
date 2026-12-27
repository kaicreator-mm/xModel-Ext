/**
 * R6 08A independent evaluation & selection UI/client tests.
 *
 * Layers:
 *  A. Pure helpers, payload builders, column renderers (offline, deterministic).
 *  B. SSR mount checks — zero fetch during renderToStaticMarkup, original QualityPanel intact.
 *  C. REAL live FastAPI (uvicorn TCP on 127.0.0.1, real SQLite stores) driven by
 *     createIndependentEvalClient over native fetch. Zero response mocks.
 * Real Chromium 1280/390 journeys live in r6_08a_browser.py.
 */
import test, {after} from "node:test";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import type {ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, mkdirSync} from "node:fs";
import {mkdtemp, rm, writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {createRequire} from "node:module";
const webRequire=createRequire(new URL("../../../apps/web/package.json",import.meta.url));
const React=webRequire("react") as typeof import("react");
const {renderToStaticMarkup}=webRequire("react-dom/server") as typeof import("react-dom/server");

import {
  QualityPanel, IndependentEvaluationPanel, buildIndependentEvalPayload,
  parseIndependentEvalDeepLink, format08aMetric, format08aPercent, decision08aBannerSpec,
  createIndependentEvalClient, flattenScorecardSlices, semanticSliceText, scorecard08aColumns,
} from "../../../apps/web/src/QualityPanel.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";
import {toolClient} from "../../../apps/web/src/api.ts";

type Dict = Record<string, any>;

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");

const LIVE_SERVER_PY = String.raw`
import asyncio, json, socket, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import uvicorn
from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService

root = Path(sys.argv[2])
svc = ApplicationService(str(root / "app"), approved_roots=[str(root)])
pid = svc.create_project("08A live TCP project", "translation")["id"]
app = create_app(svc)
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()
config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
server = uvicorn.Server(config)

async def main():
    task = asyncio.create_task(server.serve())
    for _ in range(600):
        if server.started or task.done():
            break
        await asyncio.sleep(0.05)
    print(json.dumps({"port": port, "pid": pid}), flush=True)
    stop = Path(sys.argv[2]) / "STOP"
    while not stop.exists() and not task.done():
        await asyncio.sleep(0.05)
    server.should_exit = True
    await task
    svc.close()

asyncio.run(main())
`;

let livePromise: Promise<{port: number; pid: string; baseUrl: string; workDir: string; child: ChildProcessWithoutNullStreams}> | null = null;

async function startLive() {
  const tmpBase = "D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3";
  try { mkdirSync(tmpBase, {recursive: true}); } catch { /* fallback to os tmp */ }
  const parent = existsSync(tmpBase) ? tmpBase : os.tmpdir();
  const workDir = await mkdtemp(path.join(parent, "08a-node-live-"));
  const venvPy = path.join(REPO, ".venv", "Scripts", "python.exe");
  const pyExe = process.env["PYTHON"] || (existsSync(venvPy) ? venvPy : "python");
  const child = spawn(pyExe, ["-I", "-u", "-c", LIVE_SERVER_PY, path.join(REPO, "src"), workDir], {
    cwd: REPO, stdio: ["ignore", "pipe", "pipe"],
  });
  let stderr = "";
  child.stderr.on("data", d => { stderr = (stderr + String(d)).slice(-20000); });
  const info = await new Promise<{port: number; pid: string}>((resolve, reject) => {
    let out = "";
    const timer = setTimeout(() => reject(new Error("08A live server start timeout: " + stderr)), 90000);
    child.stdout.on("data", chunk => {
      out += String(chunk);
      const nl = out.indexOf("\n");
      if (nl >= 0) {
        clearTimeout(timer);
        try { resolve(JSON.parse(out.slice(0, nl))); } catch (e) { reject(e); }
      }
    });
    child.on("exit", code => {
      clearTimeout(timer);
      reject(new Error(`08A live server exited early code=${code}: ${stderr}`));
    });
  });
  return {port: info.port, pid: info.pid, baseUrl: `http://127.0.0.1:${info.port}`, workDir, child};
}

async function getLive() {
  if (!livePromise) livePromise = startLive();
  return livePromise;
}

after(async () => {
  if (!livePromise) return;
  const live = await livePromise.catch(() => null);
  if (!live) return;
  const exited = new Promise<boolean>(resolve => {
    if (live.child.exitCode !== null) return resolve(true);
    live.child.once("exit", () => resolve(true));
  });
  await writeFile(path.join(live.workDir, "STOP"), "1", "utf-8").catch(() => undefined);
  let clean = await Promise.race([exited, new Promise<boolean>(r => setTimeout(() => r(false), 10000))]);
  if (!clean && live.child.exitCode === null) {
    live.child.kill("SIGTERM");
    clean = await Promise.race([exited, new Promise<boolean>(r => setTimeout(() => r(false), 5000))]);
  }
  await rm(live.workDir, {recursive: true, force: true}).catch(() => undefined);
});

function findScenario(cap: Dict, id: string): Dict {
  const s = (cap.scenarios as Dict[]).find(x => x.id === id);
  assert.ok(s, `scenario ${id} exists in capabilities`);
  return s!;
}

// ---------------------------------------------------------------------------
// A. Pure helpers
// ---------------------------------------------------------------------------

test("08A deep-link parser extracts valid fields and drops malformed or injection tokens", () => {
  const pd = "a".repeat(64);
  const d = parseIndependentEvalDeepLink(`?eval_id=ie-abc123&scenario=batch_anomaly&protocol_digest=${pd}&run_id=r-1&task_ids=t1,t2,t1&source=node`);
  assert.equal(d.evalId, "ie-abc123");
  assert.equal(d.scenario, "batch_anomaly");
  assert.equal(d.protocolDigest, pd);
  assert.equal(d.runId, "r-1");
  assert.deepEqual(d.taskIds, ["t1", "t2"]);
  assert.equal(d.mode, "node");

  const bad = parseIndependentEvalDeepLink("?eval_id=<script>&scenario=..%2F..&protocol_digest=xyz&task_ids=");
  assert.equal(bad.evalId, null);
  assert.equal(bad.scenario, null);
  assert.equal(bad.protocolDigest, null);
  assert.deepEqual(bad.taskIds, []);
  assert.doesNotThrow(() => parseIndependentEvalDeepLink("%%%not-a-query"));
});

test("08A formatters never turn missing metrics into 0 but keep measured zero exact", () => {
  assert.equal(format08aMetric(null), "未测量 (null)");
  assert.equal(format08aMetric(undefined), "未测量 (null)");
  assert.equal(format08aMetric(Number.NaN), "未测量 (null)");
  assert.equal(format08aMetric(0, 2), "0.00");
  assert.equal(format08aPercent(null), "未测量");
  assert.equal(format08aPercent(1), "100.0%");
});

test("08A decision banners keep metric recommendation and non-promoting states distinct from adoption", () => {
  const rec = decision08aBannerSpec({decision: "RECOMMEND_CANDIDATE", outcome: "IMPROVED", adoption: "NOT_DETERMINED"});
  assert.equal(rec.alertType, "info");
  assert.match(rec.headline, /不等于人工采纳/);
  const keep = decision08aBannerSpec({decision: "RETAIN_BASELINE", outcome: "NO_GAIN"});
  assert.equal(keep.alertType, "warning");
  assert.match(keep.headline, /基线不变/);
  const hold = decision08aBannerSpec({decision: "HOLD", outcome: "SINGLE_MODEL_ONLY"});
  assert.notEqual(hold.alertType, "success");
});

test("08A buildIndependentEvalPayload emits explicit modelRefs+protocol for scenario, library and node", () => {
  const sc = {
    id: "batch_parity", model_refs: [{profile: "baseline"}, {profile: "candidate_improved"}],
    protocol: {eval_method: {directions: ["zh-my"]}}, dataset: {fixture: "std-batch_parity"},
    benchmark: true, fixture_comet: true,
  };
  const p1 = buildIndependentEvalPayload({mode: "scenario", scenario: sc});
  assert.deepEqual(p1.modelRefs, sc.model_refs);
  assert.deepEqual(p1.protocol, sc.protocol);
  assert.deepEqual(p1.dataset, sc.dataset);
  assert.equal(p1.benchmark, true);

  const models = [
    {model_id: "m-base", ref: {id: "mb", kind: "model", revision: 1, digest: "a".repeat(64)}},
    {model_id: "m-cand", ref: {id: "mc", kind: "model", revision: 2, digest: "b".repeat(64)}},
  ];
  const p2 = buildIndependentEvalPayload({
    mode: "library", scenario: sc, selectedModels: models, useFixtureOnModels: true,
    modelFixtureProfile: "candidate_improved",
  });
  assert.equal(p2.modelRefs.length, 2);
  assert.equal(p2.modelRefs[0].kind, "model");
  assert.equal(p2.modelRefs[0].profile, "baseline");
  assert.equal(p2.modelRefs[1].profile, "candidate_improved");
  assert.equal(p2.modelRefs[1].fixture_only, true);

  const p2NoFx = buildIndependentEvalPayload({mode: "library", selectedModels: models, protocolSource: "digest", customProtocolDigest: "c".repeat(64)});
  assert.equal(p2NoFx.modelRefs[0].profile, undefined);
  assert.equal(p2NoFx.protocol, "c".repeat(64));

  const p3 = buildIndependentEvalPayload({mode: "node", runId: "run-9", taskIdsText: "n1, n2", scenario: sc});
  assert.deepEqual(p3.modelRefs.map((r: Dict) => r.task_id), ["n1", "n2"]);
  assert.equal(p3.modelRefs[0].kind, "node_output");
  assert.throws(() => buildIndependentEvalPayload({mode: "node", runId: "r", taskIdsText: "n1,n1"}), /重复/);
  assert.throws(() => buildIndependentEvalPayload({mode: "node", runId: "", taskIdsText: "n1"}), /run_id/);
  assert.throws(() => buildIndependentEvalPayload({mode: "library", selectedModels: []}), /至少选择/);
});

test("08A slice flattening and column renderers show null COMET and unreviewed severe rate without zero fill", () => {
  const card = {
    directions: {
      "zh-my": {
        present: true, n: 8, reference_count: 8, missing_reference_count: 0, chrfpp: 55.5, comet: null,
        comet_status: "NOT_MEASURED", semantic: {status: "PENDING_REVIEW", severe_rate: null},
        performance: {eos_rate: null, length_cap_rate: 0, latency_ms_mean: null, peak_vram_bytes: null},
      },
    },
    domains: {"zh-my": {medical: {
      present: true, n: 4, reference_count: 4, missing_reference_count: 0, chrfpp: 50, comet: null,
      semantic: {status: "PENDING_REVIEW", severe_rate: null}, performance: {eos_rate: null},
    }}},
  };
  const rows = flattenScorecardSlices(card);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].rowKind, "direction");
  assert.equal(rows[1].rowKind, "domain");
  assert.equal(rows[1].domainLabel, "medical");
  assert.equal(semanticSliceText(card.directions["zh-my"].semantic), "PENDING_REVIEW · 严重率 未审(null)");
  const cols = scorecard08aColumns();
  const cometCol = cols.find(c => c.key === "comet")!;
  const html = renderToStaticMarkup(<div>{cometCol.render(null, rows[0])}</div>);
  assert.match(html, /未测量 \(null\)/);
  assert.ok(!html.includes("0.00"));
});


// ---------------------------------------------------------------------------
// B. SSR mount checks (zero fetch side effects, original QualityPanel preserved).
// ---------------------------------------------------------------------------

test("08A IndependentEvaluationPanel SSR is non-executing and mounts cleanly on ToolWorkspace evaluation route", () => {
  let fetchCalls = 0;
  const spyFetch: typeof fetch = (async () => { fetchCalls += 1; return new Response("{}"); }) as typeof fetch;
  const html = renderToStaticMarkup(<IndependentEvaluationPanel project="proj-ssr" fetchImpl={spyFetch} />);
  assert.match(html, /data-testid="independent-eval-panel"/);
  assert.match(html, /真实 GPU: NOT_RUN/);
  assert.match(html, /真实 COMET: NOT_RUN/);
  assert.match(html, /运行独立评测与选优/);
  assert.equal(fetchCalls, 0, "SSR must not issue fetch calls");

  const prevSs = (globalThis as Dict).sessionStorage;
  (globalThis as Dict).sessionStorage = {getItem: () => null, setItem: () => {}};
  try {
    const tools = toolClient(async () => new Response("{}")) as any;
    const factory = {} as any;
    const evalHtml = renderToStaticMarkup(<ToolWorkspace project="proj-ssr" page="evaluation" client={tools} factory={factory}/>);
    assert.match(evalHtml, /data-testid="independent-eval-panel"/);
    const modelsHtml = renderToStaticMarkup(<ToolWorkspace project="proj-ssr" page="models" client={tools} factory={factory}/>);
    assert.match(modelsHtml, /前往 08A 独立评测与选优/);
  } finally {
    if (prevSs === undefined) delete (globalThis as Dict).sessionStorage;
    else (globalThis as Dict).sessionStorage = prevSs;
  }

  // Original FIT rule QualityPanel contract still renders with its own props/labels.
  const qHtml = renderToStaticMarkup(
    <QualityPanel project="proj-ssr" client={toolClient(async () => new Response("{}"))}
                  source={{path: "x.jsonl", schema_type: "translation"}} disabled={false} onSaved={() => {}} />,
  );
  assert.match(qHtml, /筛选数据质量/);
  assert.ok(!qHtml.includes('data-testid="independent-eval-panel"'));
});

// ---------------------------------------------------------------------------
// C. Real live FastAPI TCP server tests (no response mocks).
// ---------------------------------------------------------------------------

test("08A live TCP client runs full scenario matrix via explicit modelRefs+protocol", async () => {
  const live = await getLive();
  const client = createIndependentEvalClient(live.pid, undefined, {baseUrl: live.baseUrl});
  const cap = await client.capabilities();
  assert.equal(cap.contract, "modelRefs+protocol->Scorecards+Decision");
  assert.equal(cap.boundaries.real_gpu, "NOT_RUN");
  assert.equal(cap.boundaries.real_comet, "NOT_RUN");
  assert.equal((cap.scenarios as Dict[]).length, 13);

  const expected: Record<string, [string, string]> = {
    single_direction: ["IMPROVED", "RECOMMEND_CANDIDATE"],
    single_model_only: ["SINGLE_MODEL_ONLY", "HOLD"],
    bidirectional_improve: ["IMPROVED", "RECOMMEND_CANDIDATE"],
    bidirectional_opposite: ["PARTIAL_IMPROVEMENT", "RETAIN_BASELINE"],
    missing_comet: ["MISSING_METRIC", "RETAIN_BASELINE"],
    missing_comet_report_only: ["IMPROVED", "RECOMMEND_CANDIDATE"],
    truncated: ["HARD_CONSTRAINT_FAILED", "RETAIN_BASELINE"],
    pending_semantics: ["PENDING_REVIEW", "RETAIN_BASELINE"],
    semantic_degraded: ["HARD_CONSTRAINT_FAILED", "RETAIN_BASELINE"],
    no_gain: ["NO_GAIN", "RETAIN_BASELINE"],
    protocol_mismatch: ["INCOMPARABLE", "RETAIN_BASELINE"],
    batch_parity: ["IMPROVED", "RECOMMEND_CANDIDATE"],
    batch_anomaly: ["IMPROVED", "RECOMMEND_CANDIDATE"],
  };
  for (const [sid, [outcome, decision]] of Object.entries(expected)) {
    const s = findScenario(cap, sid);
    const payload = buildIndependentEvalPayload({mode: "scenario", scenario: s});
    const r = await client.compare(payload);
    assert.equal(r.decision.outcome, outcome, sid + " outcome");
    assert.equal(r.decision.decision, decision, sid + " decision");
    assert.equal(r.decision.adoption, "NOT_DETERMINED", sid + " adoption");
    assert.equal(r.boundaries.real_gpu, "NOT_RUN");
    assert.equal(r.boundaries.holdout_accessed, false);
    assert.equal(r.boundaries.test_accessed, false);
    assert.equal(r.includes_reference_text, false);
    if (sid === "batch_anomaly") {
      assert.equal(r.scorecards[1].batch_benchmark.fallback_applied, true);
      assert.equal(r.scorecards[1].batch_benchmark.selected_batch_size, 1);
      assert.equal(r.scorecards[0].batch_benchmark.fallback_applied, false);
    }
    if (sid === "semantic_degraded") {
      assert.ok((r.decision.reasons as string[]).includes("SEMANTIC_DEGRADED"));
      assert.equal(r.scorecards[1].directions["zh-my"].semantic.status, "DEGRADED");
    }
    if (sid === "missing_comet") {
      assert.equal(r.scorecards[1].directions["zh-my"].comet, null);
    }
  }
});

test("08A live TCP persisted runs, request_key replay and cross-route shared service digests", async () => {
  const live = await getLive();
  const client = createIndependentEvalClient(live.pid, undefined, {baseUrl: live.baseUrl});
  const cap = await client.capabilities();
  const s = findScenario(cap, "bidirectional_improve");
  const payload = {...buildIndependentEvalPayload({mode: "scenario", scenario: s}), request_key: "ui-test-rk-1"};
  const r1 = await client.compare(payload);
  const r2 = await client.compare(payload);
  assert.equal(r2.evaluation_id, r1.evaluation_id);
  assert.equal(r2.replayed, true);

  const listed = await client.recentRuns();
  assert.ok((listed.items as Dict[]).some(x => x.evaluation_id === r1.evaluation_id));
  const detail = await client.runDetail(String(r1.evaluation_id));
  assert.equal(detail.decision.decision_digest, r1.decision.decision_digest);
  assert.equal(detail.scorecards[1].scorecard_digest, r1.scorecards[1].scorecard_digest);

  // Model-library namespaced HTTP route and standard evaluation route return identical canonical digests.
  const aliasRes = await fetch(`${live.baseUrl}/api/v1/projects/${encodeURIComponent(live.pid)}/models/compare-evaluation`, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({modelRefs: s.model_refs, protocol: s.protocol, dataset: s.dataset, fixture_comet: s.fixture_comet}),
  });
  assert.equal(aliasRes.status, 200);
  const aliasBody = await aliasRes.json();
  assert.equal(aliasBody.decision.decision_digest, r1.decision.decision_digest);
  assert.deepEqual(aliasBody.scorecards.map((x: Dict) => x.scorecard_digest),
                   r1.scorecards.map((x: Dict) => x.scorecard_digest));
});

test("08A live TCP client surfaces real HTTP errors and other project isolation", async () => {
  const live = await getLive();
  const client = createIndependentEvalClient(live.pid, undefined, {baseUrl: live.baseUrl});
  await assert.rejects(() => client.compare({scenario: "does-not-exist"}), /unknown 08A scenario/);
  await assert.rejects(() => client.runDetail("ie-nonexistent"), /record not found|HTTP 404/);

  // Create a second real project and confirm run detail cannot be read cross-project (404).
  const pr = await fetch(`${live.baseUrl}/api/v1/projects`, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({name: "08A second project", domain: "translation"}),
  });
  const p2 = await pr.json();
  const otherClient = createIndependentEvalClient(String(p2.id), undefined, {baseUrl: live.baseUrl});
  const cap = await client.capabilities();
  const s = findScenario(cap, "no_gain");
  const saved = await client.compare({scenario: s.id});
  await assert.rejects(() => otherClient.runDetail(String(saved.evaluation_id)), /record not found|HTTP 404/);
});
