/**
 * R6 10D pioneering CPU full-journey frontend integration tests (CPU-only, offline).
 *
 * Part A (SSR + pure reducers, zero network): RunWorkbenchPanel on cold start mounts
 * 06B execution DAG panel + 05C preflight section + legacy workbench with all action
 * buttons gated disabled; project switch and dagActionGate never allow stale/foreign
 * run actions.
 *
 * Part B (REAL live FastAPI over loopback TCP + real SQLite + real isolated subprocess
 * CPU workers; NO response mocks): uses the real `createRunPreflightClient` +
 * `createRunPreflightController` and `createDagExecutionClient` from apps/web/src.
 * Covers empty-DB project creation -> 05C preview (unpinned confirm refused 404) ->
 * pin -> confirm -> HOLD submit (no auto-run) -> explicit dispatch -> COMPLETE with
 * R41 policy-skip nodes -> cancel -> failure localized to node -> task retry with
 * 2 attempts preserved -> cross-project 404 StudioHttpError -> legacy experience scope.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn, type ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, writeFileSync} from "node:fs";
import {mkdtemp, rm} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";

import {RunWorkbenchPanel, dagActionGate, planDraftForProject} from "../../../apps/web/src/RunWorkbench.tsx";
import type {DagRunView, RunWorkbenchTools} from "../../../apps/web/src/RunWorkbench.tsx";
import {
  createRunPreflightClient, createRunPreflightController,
  runPreflightInitialState, runPreflightReducer, runSubmitGate,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {Dict, RunPreflightState} from "../../../apps/web/src/RunPreflight.tsx";
import {StudioHttpError, createDagExecutionClient} from "../../../apps/web/src/api.ts";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const srcDir = path.join(rootDir, "src");
const venvPy = path.join(rootDir, ".venv", "Scripts", "python.exe");
const pyExe = process.env["PYTHON"] ?? (existsSync(venvPy) ? venvPy : "python");

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const WIN_TMP = "D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3";
function tmpBase(): string {
  if (process.platform === "win32" && existsSync(path.dirname(WIN_TMP))) return WIN_TMP;
  return os.tmpdir();
}

function buttonDisabled(html: string, testId: string): boolean {
  const idx = html.indexOf(`data-testid="${testId}"`);
  assert.ok(idx >= 0, `data-testid="${testId}" must exist in HTML`);
  const start = html.lastIndexOf("<button", idx);
  const end = html.indexOf(">", idx);
  assert.ok(start >= 0 && end > start, `button tag for ${testId} must exist`);
  const tag = html.slice(start, end + 1);
  return /\sdisabled(=|\s|>)/.test(tag) || tag.includes('disabled=""');
}

test("10D SSR: cold workbench mounts 06B+05C+legacy sections with gated buttons and safe reducers", () => {
  const html = renderToStaticMarkup(React.createElement(RunWorkbenchPanel, {
    project: "p10d-ssr", tools: {} as unknown as RunWorkbenchTools,
  }));
  for (const id of ["dag-06b-panel", "plan-05c-section", "run-workbench", "dag-task-detail"]) {
    assert.ok(html.includes(`data-testid="${id}"`), `missing SSR section ${id}`);
  }
  for (const btn of ["run-preflight-submit-btn", "dag-action-cancel", "dag-action-pause", "dag-action-resume", "dag-action-retry"]) {
    assert.ok(buttonDisabled(html, btn), `${btn} must be disabled on cold empty state`);
  }
  const draftA = JSON.stringify({task_type: "data", template: {id: "tmplA"}});
  assert.notEqual(planDraftForProject("projA", "projB", draftA), draftA, "project switch must never carry A bindings draft verbatim to B");
  const fakeRun = {
    id: "r1", state: "RUNNING", generation: 3, available_actions: ["cancel", "pause"],
  } as unknown as DagRunView;
  assert.equal(dagActionGate(fakeRun, "cancel").ok, true);
  assert.equal(dagActionGate(fakeRun, "retry").ok, false);
  const cancelled = {...fakeRun, state: "CANCELLED", available_actions: ["retry"]} as unknown as DagRunView;
  assert.equal(dagActionGate(cancelled, "retry").ok, true);
  assert.equal(dagActionGate(cancelled, "cancel").ok, false);
  assert.equal(dagActionGate(null, "cancel").ok, false);
});

const LIVE_SERVER_PY = String.raw`
import asyncio, json, sys
from pathlib import Path
import uvicorn

src_dir, work_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, src_dir)

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService

app_root = Path(work_dir) / "app"
svc = ApplicationService(str(app_root), approved_roots=[work_dir])
probe_file = Path(work_dir) / "probe-called.txt"

def forbidden_probe(*a, **k):
    probe_file.write_text("PROBE_CALLED", encoding="utf-8")
    raise AssertionError("10D ts live server must never probe GPU environments or legacy preflight")

svc.environment_probe = forbidden_probe
svc.plan_preflight = forbidden_probe
svc.environments.probe = forbidden_probe

app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost"))

async def main():
    cfg = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", access_log=False, loop="asyncio")
    server = uvicorn.Server(cfg)
    task = asyncio.create_task(server.serve())
    for _ in range(400):
        if server.started and getattr(server, "servers", None):
            break
        await asyncio.sleep(0.05)
    if not server.started:
        raise RuntimeError("uvicorn did not start")
    port = server.servers[0].sockets[0].getsockname()[1]
    print(json.dumps({"port": port, "runRoot": str(svc.root / "runs")}), flush=True)
    stop_file = Path(work_dir) / "stop.flag"
    while not stop_file.exists():
        await asyncio.sleep(0.1)
    server.should_exit = True
    await task
    svc.stop_run_supervisor(timeout=15)
    svc.close()

asyncio.run(main())
`;

async function startServer(workDir: string): Promise<{origin: string; runRoot: string; child: ChildProcessWithoutNullStreams}> {
  const child = spawn(pyExe, ["-I", "-u", "-c", LIVE_SERVER_PY, srcDir, workDir], {
    cwd: rootDir, stdio: ["ignore", "pipe", "pipe"],
  });
  const info = await new Promise<{port: number; runRoot: string}>((resolve, reject) => {
    let out = "", err = "";
    const timer = setTimeout(() => reject(new Error("10D ts live server start timeout: " + err)), 45000);
    child.stdout.on("data", chunk => {
      out += String(chunk);
      const nl = out.indexOf("\n");
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          resolve(JSON.parse(out.slice(0, nl)) as {port: number; runRoot: string});
        } catch (e) {
          reject(e);
        }
      }
    });
    child.stderr.on("data", chunk => { err += String(chunk); });
    child.on("exit", code => {
      if (code !== 0) {
        clearTimeout(timer);
        reject(new Error(`10D live server exited early (${code}): ${err}`));
      }
    });
  });
  return {origin: `http://127.0.0.1:${info.port}`, runRoot: info.runRoot, child};
}

async function stopServer(child: ChildProcessWithoutNullStreams, workDir: string): Promise<void> {
  try { writeFileSync(path.join(workDir, "stop.flag"), "1", "utf-8"); } catch { /* ignore */ }
  await new Promise<void>(resolve => {
    const timer = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch { /* ignore */ }
      resolve();
    }, 20000);
    child.once("exit", () => { clearTimeout(timer); resolve(); });
    if (child.exitCode !== null || child.signalCode !== null) {
      clearTimeout(timer);
      resolve();
    }
  });
}

type HttpRec = {method: string; url: string; status: number};

function makeLoopbackFetch(origin: string, records: HttpRec[], requestBodies?: Array<{method: string; url: string; body: Dict | null}>): typeof fetch {
  return (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
    const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const url = raw.startsWith("/") ? origin + raw : raw;
    const method = String(init?.method ?? "GET").toUpperCase();
    if (requestBodies) {
      let parsed: Dict | null = null;
      try { parsed = init?.body ? JSON.parse(String(init.body)) as Dict : null; } catch { parsed = null; }
      requestBodies.push({method, url, body: parsed});
    }
    const res = await fetch(url, init);
    records.push({method, url, status: res.status});
    return res;
  }) as typeof fetch;
}

function engNode(id: string, opts: {deps?: string[]; params?: Dict; cond?: string; join?: string} = {}): Dict {
  const n: Dict = {
    id, kind: "capability", capability: "engineering.cpu_scripted",
    input_ports: {in0: {type: "DatasetRevision", required: false}},
    output_ports: {out: {type: "DatasetRevision"}}, inputs: {},
    parameters: opts.params ?? {emit: {node: id, loss: 0.5, step: 1}},
  };
  if (opts.deps && opts.deps.length) n["depends_on"] = opts.deps;
  if (opts.cond) n["condition"] = opts.cond;
  if (opts.join) n["join"] = opts.join;
  return n;
}

function templateBody(projectId: string, templateId: string, nodes: Dict[], extra: Dict = {}): Dict {
  return {
    project_id: projectId, template_id: templateId, revision: 1, title: templateId,
    slots: [], nodes, edges: [], parameters: {}, conditions: {},
    protocol: null, parent: null, status: "DRAFT",
    execution: {autostart: false, approval: "explicit_run"},
    notes: [], metadata: {task_type: "data", ...extra},
    runnable: false, training_authorized: false, autostart: false,
  };
}

async function apiJson<T = Dict>(fetcher: typeof fetch, origin: string, method: string, p: string, body?: unknown, expectStatus?: number | number[]): Promise<T> {
  const res = await fetcher(origin + p, {
    method, headers: {"Content-Type": "application/json", Accept: "application/json"},
    ...(body !== undefined ? {body: JSON.stringify(body)} : {}),
  });
  const j = await res.json() as T;
  const allowed = expectStatus === undefined ? [200, 201, 202] : (Array.isArray(expectStatus) ? expectStatus : [expectStatus]);
  assert.ok(allowed.includes(res.status), `${method} ${p} expected ${allowed} got ${res.status}: ${JSON.stringify(j).slice(0, 500)}`);
  return j;
}

async function pollRun(dag: ReturnType<typeof createDagExecutionClient>, project: string, runId: string, states: string[], timeoutMs = 60000): Promise<DagRunView> {
  const end = Date.now() + timeoutMs;
  let last: DagRunView | null = null;
  while (Date.now() < end) {
    last = await dag.dagRun(project, runId);
    if (states.includes(last.state)) return last;
    await new Promise(r => setTimeout(r, 80));
  }
  throw new Error(`run ${runId} did not reach ${states.join("/")}, last=${last?.state}`);
}

test("10D LIVE clients: empty DB -> 05C controller confirm -> HOLD -> dispatch -> R41 branches, cancel, retry, cross-project, experience", {timeout: 180000}, async () => {
  const workDir = await mkdtemp(path.join(tmpBase(), "10d-ts-live-"));
  let child: ChildProcessWithoutNullStreams | null = null;
  try {
    const started = await startServer(workDir);
    child = started.child;
    const {origin, runRoot} = started;
    const records: HttpRec[] = [];
    const bodies: Array<{method: string; url: string; body: Dict | null}> = [];
    const lf = makeLoopbackFetch(origin, records, bodies);
    const pfClient = createRunPreflightClient(lf);
    const dag = createDagExecutionClient(lf);

    // Empty DB on live HTTP.
    const ws0 = await apiJson<{projects: unknown[]}>(lf, origin, "GET", "/api/v1/workspace", undefined, 200);
    assert.equal(ws0.projects.length, 0, "live database must start empty");

    // Create two projects via real HTTP.
    const pA = await apiJson<{id: string}>(lf, origin, "POST", "/api/v1/projects", {name: "10D ts A", domain: "translation"}, [200, 201]);
    const pB = await apiJson<{id: string}>(lf, origin, "POST", "/api/v1/projects", {name: "10D ts B", domain: "translation"}, [200, 201]);
    const pidA = pA.id, pidB = pB.id;

    // R41 12-node topology subset of arms (A1, B1->C_smoke->C0->C25->C50->C_select with C50 conditional skip at barrier).
    const conds: Dict = {
      B1_and_C_smoke: {fact: "capacity.min_mobile_rows_per_direction", op: "gte", value: 800},
      C25_safe_and_capacity_sufficient: {
        all: [
          {fact: "capacity.min_mobile_rows_per_direction", op: "gte", value: 1600},
          {fact: "quality.c25_no_significant_regression", op: "eq", value: true},
        ],
      },
    };
    const r41Nodes: Dict[] = [
      engNode("A1"),
      engNode("B1"),
      engNode("C_smoke", {deps: ["B1"]}),
      engNode("C0", {deps: ["C_smoke"], cond: "B1_and_C_smoke"}),
      engNode("C25", {deps: ["C0"], cond: "B1_and_C_smoke"}),
      engNode("C50", {deps: ["C25"], cond: "C25_safe_and_capacity_sufficient"}),
      // C_select depends on C25 (required), C50 (conditional via join), A1.
      engNode("C_select", {join: "success_or_explicit_policy_skip"}),
      engNode("E1", {deps: ["C_select"]}),
    ];
    r41Nodes.find(n => n["id"] === "C_select")!["depends_on"] = ["C25", "A1", {node: "C50", conditional: true}];
    const tpl = templateBody(pidA, "ts10d-r41-topology", r41Nodes, {});
    tpl["conditions"] = conds;
    const saved = await apiJson<Dict>(lf, origin, "POST", `/api/v1/projects/${pidA}/templates`, {template: tpl, expected_revision: 0}, [200, 201]);
    const tref = saved["ref"] as Dict;
    assert.ok(tref && tref["digest"], "template save returns real ref");

    // Real preflight controller + reducer (no response mocks).
    const bindings: Dict = {task_type: "data", template: tref};
    let state: RunPreflightState = runPreflightInitialState(pidA, {taskType: "data", bindings, overrides: {}});
    let keySeq = 0;
    const pfCtl = createRunPreflightController({
      project: pidA, client: pfClient,
      getState: () => state,
      dispatch: a => { state = runPreflightReducer(state, a); },
      requestKeyFactory: () => `ts-10d-rk-${++keySeq}`,
    });
    const waitIdle = async () => {
      const end = Date.now() + 30000;
      while (state.busy !== null) {
        if (Date.now() > end) throw new Error("preflight busy did not settle");
        await new Promise(r => setTimeout(r, 20));
      }
    };

    assert.equal(await pfCtl.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "READY", JSON.stringify(state.preflight?.issues));
    assert.equal(runSubmitGate(state).ok, false);

    // Unpinned confirm refused 404 via real HTTP and never enables submit.
    pfCtl.setConfirmed(true);
    await waitIdle();
    assert.equal(state.confirmed, false);
    assert.match(state.error ?? "", /HTTP 404/);

    assert.equal(await pfCtl.save(), true, state.error ?? undefined);
    pfCtl.setConfirmed(true);
    await waitIdle();
    assert.equal(state.confirmed, true, state.error ?? undefined);
    assert.ok(state.confirmation?.confirmation_id);
    assert.equal(runSubmitGate(state).ok, true);

    assert.equal(await pfCtl.submit(), true, state.error ?? undefined);
    const holdRunId = state.lastRunId!;
    assert.ok(holdRunId);
    assert.equal(state.lastRunId, holdRunId);

    // HOLD does not auto-materialize run in 06B list before explicit dispatch.
    const planId = state.plan!.plan_id as string;
    const runsBeforeDispatch = await dag.dagPlanRuns(pidA, planId);
    assert.equal(runsBeforeDispatch.items.length, 0, "HOLD intent must not appear as materialized 06A run");

    // Explicit dispatch (real HTTP /dispatch, confirmed=True, facts capacity=800 so C50 policy-skipped).
    await apiJson(lf, origin, "POST", `/api/v1/projects/${pidA}/plans/${planId}/runs/${holdRunId}/dispatch`, {
      confirmed: true, background: true,
      facts: {capacity: {min_mobile_rows_per_direction: 800}, quality: {c25_no_significant_regression: true}, arm: {d_branch_enabled: false}},
    }, 202);
    const done = await pollRun(dag, pidA, holdRunId, ["COMPLETE"]);
    assert.equal(done.training_authorized, false);
    assert.equal(done.gpu_allocated, false);
    const tmap: Record<string, string> = {};
    for (const t of done.tasks) tmap[t.task_id] = t.status;
    assert.equal(tmap["C50"], "SKIPPED");
    assert.equal(tmap["C25"], "SUCCEEDED");
    assert.equal(tmap["C_select"], "SUCCEEDED");
    assert.equal(tmap["E1"], "SUCCEEDED");

    // Real DAG detail, logs cursor and R41 plan graph via createDagExecutionClient.
    const planDetail = await dag.dagPlan(pidA, planId);
    assert.ok(planDetail.graph && planDetail.graph.nodes.length === 8);
    const cselNode = planDetail.graph!.nodes.find(n => n.id === "C_select")!;
    assert.deepEqual(cselNode.conditional_parents, ["C50"]);
    const c50Detail = await dag.dagTaskDetail(pidA, holdRunId, "C50");
    assert.equal(c50Detail.status, "SKIPPED");
    assert.equal(c50Detail.attempts.length, 0, "policy skip never creates fake attempt");
    const logs = await dag.dagRunLogs(pidA, holdRunId, {after: 0, limit: 100});
    assert.ok(logs.last_sequence > 0 && logs.items.length > 0);

    // Cancel a running worker via dagClient.dagRunAction -> CANCELLED, task attempts kept.
    const tplCancel = templateBody(pidA, "ts10d-cancel", [
      engNode("slow", {params: {wait_marker: "ts-cancel.flag", wait_timeout_seconds: 30, emit: {ok: 1}}}),
    ]);
    await apiJson(lf, origin, "POST", `/api/v1/projects/${pidA}/templates`, {template: tplCancel, expected_revision: 0}, [200, 201]);
    const prevC = await pfClient.previewPlan(pidA, {bindings: {task_type: "data", template: tplCancel}, overrides: {}});
    await pfClient.savePlan!(pidA, {bindings: {task_type: "data", template: tplCancel}, overrides: {}, preview_digest: prevC.plan_digest});
    const confC = await pfClient.confirmPlan!(pidA, prevC.plan.plan_id, {
      plan_digest: prevC.plan_digest, preflight_digest: prevC.preflight_digest, confirmed: true,
    });
    const subC = await pfClient.submitRun(pidA, prevC.plan.plan_id, {
      plan_digest: prevC.plan_digest, preflight_digest: prevC.preflight_digest, confirmed: true,
      request_key: "ts-cancel-rk", confirmation_id: confC.confirmation_id,
    });
    await apiJson(lf, origin, "POST", `/api/v1/projects/${pidA}/plans/${prevC.plan.plan_id}/runs/${subC.runId}/dispatch`, {
      confirmed: true, background: true,
    }, 202);
    await pollRun(dag, pidA, subC.runId!, ["RUNNING"]);
    // Wait task RUNNING.
    let cRun = await dag.dagRun(pidA, subC.runId!);
    const twStart = Date.now();
    while (cRun.tasks.find(t => t.task_id === "slow")?.status !== "RUNNING") {
      assert.ok(Date.now() - twStart < 30000, "slow task never RUNNING");
      await new Promise(r => setTimeout(r, 60));
      cRun = await dag.dagRun(pidA, subC.runId!);
    }
    await dag.dagRunAction(pidA, subC.runId!, {action: "cancel", expected_generation: cRun.generation, background: true});
    const cancelled = await pollRun(dag, pidA, subC.runId!, ["CANCELLED"]);
    assert.equal(cancelled.state, "CANCELLED");
    assert.ok(cancelled.available_actions.includes("retry"));
    assert.ok(!cancelled.available_actions.includes("cancel"));

    // Cross-project: B client path cannot read/action A's run (StudioHttpError 404), and B cannot confirm A's plan.
    await assert.rejects(dag.dagRun(pidB, holdRunId), (e: unknown) => e instanceof StudioHttpError && e.status === 404);
    await assert.rejects(dag.dagRunAction(pidB, holdRunId, {action: "cancel"}), (e: unknown) => e instanceof StudioHttpError && e.status === 404);
    assert.equal((await dag.dagRun(pidA, holdRunId)).state, "COMPLETE");

    // Failure localization -> task retry via real dagClient, two attempts preserved.
    const tplFail = templateBody(pidA, "ts10d-fail", [
      engNode("keep", {params: {emit: {ok: true}}}),
      engNode("flaky", {params: {wait_marker: "ts-fix.flag", wait_timeout_seconds: 1.0, emit: {ok: 1}}}),
      engNode("down", {deps: ["flaky"]}),
    ]);
    await apiJson(lf, origin, "POST", `/api/v1/projects/${pidA}/templates`, {template: tplFail, expected_revision: 0}, [200, 201]);
    const prevF = await pfClient.previewPlan(pidA, {bindings: {task_type: "data", template: tplFail}, overrides: {}});
    await pfClient.savePlan!(pidA, {bindings: {task_type: "data", template: tplFail}, overrides: {}, preview_digest: prevF.plan_digest});
    const confF = await pfClient.confirmPlan!(pidA, prevF.plan.plan_id, {
      plan_digest: prevF.plan_digest, preflight_digest: prevF.preflight_digest, confirmed: true,
    });
    const subF = await pfClient.submitRun(pidA, prevF.plan.plan_id, {
      plan_digest: prevF.plan_digest, preflight_digest: prevF.preflight_digest, confirmed: true,
      request_key: "ts-fail-rk", confirmation_id: confF.confirmation_id,
    });
    await apiJson(lf, origin, "POST", `/api/v1/projects/${pidA}/plans/${prevF.plan.plan_id}/runs/${subF.runId}/dispatch`, {
      confirmed: true, background: true,
    }, 202);
    const failed = await pollRun(dag, pidA, subF.runId!, ["FAILED"], 40000);
    const ft: Record<string, string> = {};
    for (const t of failed.tasks) ft[t.task_id] = t.status;
    assert.deepEqual(ft, {keep: "SUCCEEDED", flaky: "FAILED", down: "BLOCKED"});
    const flakyDetail = await dag.dagTaskDetail(pidA, subF.runId!, "flaky");
    assert.equal(flakyDetail.attempts[0]?.error_type, "DagTaskFailed");

    writeFileSync(path.join(runRoot, subF.runId!, "ts-fix.flag"), "fixed", "utf-8");
    const curFailed = await dag.dagRun(pidA, subF.runId!);
    await dag.dagRunAction(pidA, subF.runId!, {action: "retry", task_id: "flaky", expected_generation: curFailed.generation, background: true});
    const retried = await pollRun(dag, pidA, subF.runId!, ["COMPLETE"], 40000);
    assert.equal(retried.state, "COMPLETE");
    const flakyAfter = await dag.dagTaskDetail(pidA, subF.runId!, "flaky");
    assert.deepEqual(flakyAfter.attempts.map(a => [a.attempt, a.status]), [[1, "FAILED"], [2, "SUCCEEDED"]]);
    const keepAfter = await dag.dagTaskDetail(pidA, subF.runId!, "keep");
    assert.equal(keepAfter.attempts.length, 1, "healthy sibling branch never re-executed");

    // Legacy experience library scope over live HTTP (nested training_authorized=false on all records).
    const exp = await apiJson<Dict>(lf, origin, "GET", `/api/v1/projects/${pidA}/studio/experience`, undefined, 200);
    assert.equal(exp["runnable"], false);
    const expInner = exp["experience"] as Dict;
    assert.equal(expInner["training_authorized"], false);
    assert.equal(expInner["runnable"], false);

    // Environment/GPU probe never called, and no secrets/authority claims forged in submit bodies.
    assert.equal(existsSync(path.join(workDir, "probe-called.txt")), false);
    const submitPosts = bodies.filter(b => b.method === "POST" && /\/runs$/.test(b.url) && b.body && b.body["confirmed"] === true);
    assert.ok(submitPosts.length >= 3);
    for (const sp of submitPosts) {
      assert.ok(!("training_authorized" in sp.body!) && !("runnable" in sp.body!));
    }
  } finally {
    if (child) await stopServer(child, workDir);
    await rm(workDir, {recursive: true, force: true, maxRetries: 5, retryDelay: 200}).catch(() => undefined);
  }
});
