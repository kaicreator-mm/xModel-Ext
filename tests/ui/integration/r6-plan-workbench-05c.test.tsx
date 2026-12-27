/**
 * R6 05C formal plans-page mount & live HTTP RunPreflightClient integration tests.
 *
 * Part A (SSR, offline): RunWorkbenchPanel and ToolWorkspace page="runs" mount RunPreflightPanel
 * visibly with disabled submit/checkbox on cold start, and P3 draft project-switch helper.
 *
 * Part B (REAL LIVE HTTP, loopback TCP only, CPU-only, no GPU): spawns a real Python uvicorn
 * server running xmodel_ext.api.create_app(ApplicationService) and drives it using the REAL
 * `createRunPreflightClient` + `createRunPreflightController` from RunPreflight.tsx. Zero
 * response mocks: a recording wrapper only logs outgoing real HTTP requests.
 * Independent-confirm flow verified end to end:
 *   preview (unpinned, /confirm refused 404) -> save/pin (POST /plans) ->
 *   setConfirmed(true) -> POST /confirm (server-actor confirmation_id receipt) ->
 *   submit (POST /runs carrying confirmation_id) -> revoke -> default submit/confirm
 *   refused and local confirmation invalidated -> fresh confirm recovers.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn, execFileSync} from "node:child_process";
import type {ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, writeFileSync} from "node:fs";
import {mkdtemp, rm} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";

import {
  RunWorkbenchPanel, RunPlanPreflightSection, planAssetRefOptions,
  objectiveRefFromRecord, planTaskTypeFromBindings, planDraftForProject,
} from "../../../apps/web/src/RunWorkbench.tsx";
import type {RunWorkbenchTools} from "../../../apps/web/src/RunWorkbench.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";
import {toolClient} from "../../../apps/web/src/api.ts";
import {
  RunPreflightHttpError, RunPreflightView, createRunPreflightClient, createRunPreflightController,
  parsePlanPreviewPayload, preflightConfirmGate, runPreflightInitialState, runPreflightReducer, runSubmitGate,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {Dict, PlanConfirmationData, RunPreflightClient, RunPreflightState} from "../../../apps/web/src/RunPreflight.tsx";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const srcDir = path.join(rootDir, "src");
const venvPy = path.join(rootDir, ".venv", "Scripts", "python.exe");
const pyExe = process.env["PYTHON"] ?? (existsSync(venvPy) ? venvPy : "python");

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

function submitButtonDisabled(html: string, testId: string): boolean {
  const idx = html.indexOf(`data-testid="${testId}"`);
  assert.ok(idx >= 0, `data-testid="${testId}" must exist in HTML`);
  const start = html.lastIndexOf("<button", idx);
  const end = html.indexOf(">", idx);
  assert.ok(start >= 0 && end > start, `button tag for ${testId} must exist`);
  return /\sdisabled(=|\s|>)/.test(html.slice(start, end + 1)) || html.slice(start, end + 1).includes('disabled=""');
}

function dummyToolsClient(): ReturnType<typeof toolClient> {
  return toolClient(); // closures only; never invoked during SSR
}

// ---------------------------------------------------------------------------
// Part A: official plans page mount + P3 (SSR / pure, zero network)
// ---------------------------------------------------------------------------

test("RunWorkbenchPanel and ToolWorkspace page=runs visibly mount 05C RunPreflight with HOLD/submit gates", () => {
  const PID = "proj-05c-ssr";
  const tools = dummyToolsClient() as unknown as RunWorkbenchTools;
  const panelHtml = renderToStaticMarkup(<RunWorkbenchPanel project={PID} tools={tools}/>);

  assert.match(panelHtml, /data-testid="plan-05c-section"/);
  assert.match(panelHtml, /data-testid="run-preflight"/);
  assert.match(panelHtml, /05C 实例化与预检/);
  assert.match(panelHtml, /固定当前计划版本/);
  assert.match(panelHtml, /aria-label="05C bindings JSON 草稿"/);
  assert.match(panelHtml, /data-testid="run-preflight-preview-btn"/);
  assert.match(panelHtml, /training_authorized=false/);
  assert.match(panelHtml, /不驻留 CUDA/);
  assert.ok(submitButtonDisabled(panelHtml, "run-preflight-submit-btn"), "05C submit disabled on cold mount");
  const checkboxIdx = panelHtml.indexOf('aria-label="确认当前预检计划"');
  assert.ok(checkboxIdx >= 0, "explicit confirm checkbox rendered");
  const cbStart = panelHtml.lastIndexOf("<input", checkboxIdx);
  const cbEnd = panelHtml.indexOf(">", checkboxIdx);
  assert.ok(cbStart >= 0 && cbEnd > cbStart && panelHtml.slice(cbStart, cbEnd).includes("disabled"),
    "confirm checkbox disabled before preflight");
  assert.match(panelHtml, /data-testid="run-workbench"/);

  const g = globalThis as Record<string, unknown>;
  const prevSession = g.sessionStorage;
  g.sessionStorage = {getItem: () => null, setItem: () => {}, removeItem: () => {}};
  try {
    const client = dummyToolsClient();
    const factory = {} as Parameters<typeof ToolWorkspace>[0]["factory"];
    const runsHtml = renderToStaticMarkup(<ToolWorkspace project={PID} page="runs" client={client} factory={factory}/>);
    assert.match(runsHtml, /data-testid="plan-05c-section"/);
    assert.match(runsHtml, /data-testid="run-preflight"/);
    assert.ok(submitButtonDisabled(runsHtml, "run-preflight-submit-btn"));

    const modelsHtml = renderToStaticMarkup(<ToolWorkspace project={PID} page="models" client={client} factory={factory}/>);
    assert.doesNotMatch(modelsHtml, /data-testid="plan-05c-section"/);
  } finally {
    if (prevSession === undefined) delete g.sessionStorage; else g.sessionStorage = prevSession;
  }

  const directHtml = renderToStaticMarkup(<RunPlanPreflightSection project={PID}/>);
  assert.match(directHtml, /data-testid="run-preflight"/);
});

test("P3 project switch resets host draft; asset ref helpers keep project isolation", () => {
  const draftA = JSON.stringify({plan_id: "a-only", model: {id: "m-a"}});
  assert.equal(planDraftForProject("proj-a", "proj-b", draftA), "{}");
  assert.equal(planDraftForProject("proj-a", "proj-a", draftA), draftA);

  const PID = "proj-assets-a";
  const D1 = "a".repeat(64), D2 = "b".repeat(64);
  const opts = planAssetRefOptions({items: [
    {project_id: PID, template_id: "tpl-a", revision: 2, digest: D1},
    {ref: {project_id: PID, kind: "template", id: "tpl-b", revision: 1, digest: D2}},
    {project_id: "proj-foreign", template_id: "tpl-x", revision: 1, digest: D1},
    {project_id: PID, template_id: "tpl-draft", revision: 1, digest: null},
  ]}, "template", PID);
  assert.equal(opts.length, 2);
  assert.deepEqual(opts[0]!.ref, {project_id: PID, kind: "template", id: "tpl-a", revision: 2, digest: D1});
  assert.equal(objectiveRefFromRecord({project_id: PID, kind: "objective", id: "default", revision: 0, digest: null}, PID), null);
  const frozen = {project_id: PID, kind: "objective", id: "obj-main", revision: 1, digest: D2};
  assert.deepEqual(objectiveRefFromRecord(frozen, PID), frozen);
  assert.equal(planTaskTypeFromBindings({task_type: "data"}), "data");
});

test("setConfirmed(false) aborts in-flight confirmPlan and ignores late/out-of-order receipts (TEST DOUBLE)", async () => {
  // Explicitly labelled TEST DOUBLE: deferred confirmPlan mock that INTENTIONALLY ignores
  // AbortSignal, so only controller's abort + confirmSeq guards can prevent stale writes.
  const PID = "proj-confirm-race";
  const PD = "a".repeat(64), PFD = "b".repeat(64);
  const payload = parsePlanPreviewPayload({
    plan: {
      project_id: PID, plan_id: "plan-race-1", revision: 1, task_type: "fine_tuning",
      state: "READY", plan_digest: PD, digest: PD, bindings: {}, overrides: {}, parameters: {},
      graph: null,
    },
    preflight: {
      project_id: PID, plan_id: "plan-race-1", plan_revision: 1, plan_digest: PD,
      preflight_digest: PFD, digest: PFD, task_type: "fine_tuning", state: "READY",
      blockers: [], can_confirm: true, environment: {}, binding_report: {},
      issues: [], field_errors: [],
    },
    confirmation: null, confirmation_valid: false,
  }, PID);

  const pending: Array<{
    resolve: (c: PlanConfirmationData) => void;
    signal?: AbortSignal;
  }> = [];
  const client: RunPreflightClient = {
    async previewPlan() { return payload; },
    async confirmPlan(_pid, _planId, _input, opts) {
      return new Promise<PlanConfirmationData>((resolve) => {
        pending.push({resolve, signal: opts?.signal});
      });
    },
    async submitRun() { return {runId: "never", raw: {}}; },
  };

  let state: RunPreflightState = runPreflightInitialState(PID, {taskType: "fine_tuning"});
  let seq = 0;
  const controller = createRunPreflightController({
    project: PID, client,
    getState: () => state,
    dispatch: (a) => { state = runPreflightReducer(state, a); },
    requestKeyFactory: () => `rk-race-${++seq}`,
  });

  assert.equal(await controller.preview(), true);
  const makeReceipt = (cid: string): PlanConfirmationData => ({
    confirmation_id: cid, project_id: PID, plan_id: "plan-race-1",
    plan_digest: PD, preflight_digest: PFD, confirmed: true, revoked: false, actor: "HUMAN",
  });

  // Case 1: check -> uncheck while /confirm in flight -> late response cannot restore true.
  controller.setConfirmed(true);
  assert.equal(pending.length, 1);
  assert.equal(state.busy, "confirm");
  assert.equal(pending[0]!.signal?.aborted, false);

  controller.setConfirmed(false);
  assert.equal(state.confirmed, false);
  assert.equal(state.busy, null, "cancel must release confirm busy state");
  assert.equal(pending[0]!.signal?.aborted, true, "cancel must abort in-flight confirm signal");

  pending[0]!.resolve(makeReceipt("late-cid-1"));
  await new Promise(r => setTimeout(r, 30));
  assert.equal(state.confirmed, false, "late /confirm response must not restore confirmed=true");
  assert.equal(state.confirmation, null);
  assert.equal(state.busy, null);

  // Case 2: uncheck/recheck -> newer request wins; older late response must not overwrite.
  controller.setConfirmed(true); // call A (index 1)
  assert.equal(pending.length, 2);
  controller.setConfirmed(false); // cancels A
  controller.setConfirmed(true); // call B (index 2)
  assert.equal(pending.length, 3);

  pending[2]!.resolve(makeReceipt("fresh-cid-B"));
  await waitForIdle(() => state);
  assert.equal(state.confirmed, true);
  assert.equal(state.confirmation?.confirmation_id, "fresh-cid-B");

  pending[1]!.resolve(makeReceipt("stale-cid-A")); // older response arrives last
  await new Promise(r => setTimeout(r, 30));
  assert.equal(state.confirmed, true);
  assert.equal(state.confirmation?.confirmation_id, "fresh-cid-B", "stale response must not overwrite newer confirmation");

  controller.dispose();
});

test("save() locks the confirm gate while POST /plans is in flight (TEST DOUBLE: deferred savePlan)", async () => {
  // Gate-chain regression: a confirmation issued during an in-flight save targeted the UNSAVED
  // preview plan (404 PLAN_NOT_FOUND) and the checkbox stayed unchecked for good. The save now
  // holds busy="save", which closes preflightConfirmGate and blocks runConfirm.
  const PID = "proj-save-race";
  const PD = "a".repeat(64), PFD = "b".repeat(64);
  const planRaw = {
    project_id: PID, plan_id: "plan-save-race-1", revision: 1, task_type: "fine_tuning",
    state: "READY", plan_digest: PD, digest: PD, bindings: {}, overrides: {}, parameters: {},
    graph: null,
  };
  const payload = parsePlanPreviewPayload({
    plan: planRaw,
    preflight: {
      project_id: PID, plan_id: "plan-save-race-1", plan_revision: 1, plan_digest: PD,
      preflight_digest: PFD, digest: PFD, task_type: "fine_tuning", state: "READY",
      blockers: [], can_confirm: true, environment: {}, binding_report: {},
      issues: [], field_errors: [],
    },
    confirmation: null, confirmation_valid: false,
  }, PID);
  let confirmCalls = 0;
  const pendingSave: Array<{resolve: (raw: Dict) => void}> = [];
  const client: RunPreflightClient = {
    async previewPlan() { return payload; },
    async savePlan() {
      return new Promise<Dict>((resolve) => { pendingSave.push({resolve}); });
    },
    async confirmPlan() {
      confirmCalls += 1;
      return {
        confirmation_id: "cid-after-save", project_id: PID, plan_id: "plan-save-race-1",
        plan_digest: PD, preflight_digest: PFD, confirmed: true, revoked: false, actor: "HUMAN",
      };
    },
    async submitRun() { return {runId: "never", raw: {}}; },
  };
  let state: RunPreflightState = runPreflightInitialState(PID, {taskType: "fine_tuning"});
  let seq = 0;
  const controller = createRunPreflightController({
    project: PID, client,
    getState: () => state,
    dispatch: (a) => { state = runPreflightReducer(state, a); },
    requestKeyFactory: () => `rk-save-${++seq}`,
  });
  assert.equal(await controller.preview(), true);
  assert.equal(state.busy, null);

  const saving = controller.save();
  assert.equal(pendingSave.length, 1, "save issued POST /plans");
  assert.equal(state.busy, "save");
  assert.equal(preflightConfirmGate(state).ok, false, "confirm gate closed while the save is in flight");
  assert.equal(await controller.save(), false, "no second save while one is in flight");

  controller.setConfirmed(true); // the checkbox path during the save
  await new Promise(r => setTimeout(r, 30));
  assert.equal(confirmCalls, 0, "no /confirm may be issued against the unsaved preview plan");
  assert.equal(state.confirmed, false);
  assert.equal(state.busy, "save", "ignored confirm must not release the save lock");

  pendingSave[0]!.resolve(planRaw);
  assert.equal(await saving, true);
  assert.equal(state.busy, null, "save completion releases the lock");
  assert.equal(preflightConfirmGate(state).ok, true);

  controller.setConfirmed(true); // now the confirm targets the stored plan
  await waitForIdle(() => state);
  assert.equal(confirmCalls, 1);
  assert.equal(state.confirmed, true);
  assert.equal(state.confirmation?.confirmation_id, "cid-after-save");

  controller.dispose();
});

// ---------------------------------------------------------------------------
// Part B: REAL live FastAPI (uvicorn) server + REAL RunPreflightClient/Controller
// ---------------------------------------------------------------------------

const LIVE_SERVER_PY = String.raw`
import asyncio, json, sys, time
from pathlib import Path
from dataclasses import asdict
import uvicorn

src_dir, work_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, src_dir)

import importlib.util
spec = importlib.util.spec_from_file_location("fx05c", str(Path(src_dir).parent / "tests" / "workflow" / "test_r6_plan_compiler.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService

clock_file = Path(work_dir) / "clock.txt"
clock_file.write_text("1000.0", encoding="utf-8")
def now():
    txt = clock_file.read_text(encoding="utf-8").strip()
    return float(txt) if txt != "STOP" else time.time()

svc = ApplicationService(str(Path(work_dir) / "app"), approved_roots=[work_dir])
svc._r6_05c_clock = now

pid_a = svc.create_project("live-05c-a", "translation")["id"]
pid_b = svc.create_project("live-05c-b", "translation")["id"]

base_dir = m.make_base_dir(work_dir, "base-a")
pv = svc.import_preview(pid_a, "model", {"kind": "local", "locator": str(base_dir)})
rev = svc.import_commit(pid_a, "model", pv["preview_digest"], id="SvcBase")
detail = svc.model_revision(pid_a, rev["id"], rev["revision"])
svc.save_objective(pid_a, {"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
    "quality_priorities": ["domain_quality"], "comparator": None}, objective_id="obj-main")
obj = svc.objective(pid_a, "obj-main")
t = m.lora_template(project_id=pid_a)
svc.template_save(pid_a, t.to_dict())
env_row = svc.environment_register(pid_a, {"project_id": pid_a, "id": "env-gpu", "name": "env-gpu",
    "transport": "local", "python_executable": sys.executable})
env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
snap = m.make_gpu_snapshot(pid=pid_a, env_id="env-gpu", sampled_at=1000.0, ttl=60.0)
sd = snap.to_dict(); sd["ref"] = dict(env_ref); sd["environment_id"] = env_ref["id"]
svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))
v = m.make_view(pid=pid_a)
adm = m.make_fit_admission(v)
class FitRegFixture:
    # TEST-ONLY server-internal admission fixture; Admission object is real contract.
    def verify_multilingual_training_admission(self, project_id, view_ref, credential=None):
        return adm
svc._dataset_registry = lambda p: FitRegFixture()
method = m.new_eval_method(pid_a, "eval-main", 1, role="DEV_SELECTION", directions=["zh-my", "my-zh"])
saved_pd = svc._evaluation_store().save_protocol(method, protocol_id="eval-proto-main")
bindings_a = {
    "objective": json.loads(json.dumps(obj)),
    "template": json.loads(json.dumps(t.to_dict())),
    "model": json.loads(json.dumps(detail)),
    "views": {"fit": v.to_dict()},
    "environment": dict(env_ref),
    "acceptance": {"protocol_digest": saved_pd["protocol_digest"], "role": saved_pd["role"]},
    "budget": asdict(m.make_budget()),
}
app = create_app(svc)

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
    print(json.dumps({"port": port, "pidA": pid_a, "pidB": pid_b, "bindingsA": bindings_a}), flush=True)
    while True:
        if clock_file.read_text(encoding="utf-8").strip() == "STOP":
            break
        await asyncio.sleep(0.1)
    server.should_exit = True
    await task
    svc.close()

asyncio.run(main())
`;

interface LiveInfo {
  port: number;
  pidA: string;
  pidB: string;
  bindingsA: Dict;
}

async function startLiveServer(workDir: string): Promise<{info: LiveInfo; child: ChildProcessWithoutNullStreams}> {
  writeFileSync(path.join(workDir, "clock.txt"), "1000.0", "utf-8");
  const child = spawn(pyExe, ["-I", "-u", "-c", LIVE_SERVER_PY, srcDir, workDir], {
    cwd: rootDir, stdio: ["ignore", "pipe", "pipe"],
  });
  const info = await new Promise<LiveInfo>((resolve, reject) => {
    let out = "";
    let err = "";
    const timer = setTimeout(() => reject(new Error("live server start timeout: " + err)), 45000);
    child.stdout.on("data", chunk => {
      out += String(chunk);
      const nl = out.indexOf("\n");
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          resolve(JSON.parse(out.slice(0, nl)) as LiveInfo);
        } catch (e) {
          reject(e);
        }
      }
    });
    child.stderr.on("data", chunk => { err += String(chunk); });
    child.on("error", e => { clearTimeout(timer); reject(e); });
    child.on("exit", code => {
      if (code !== 0) {
        clearTimeout(timer);
        reject(new Error(`live server exited early (${code}): ${err}`));
      }
    });
  });
  return {info, child};
}

async function stopLiveServer(child: ChildProcessWithoutNullStreams, workDir: string): Promise<void> {
  try { writeFileSync(path.join(workDir, "clock.txt"), "STOP", "utf-8"); } catch { /* ignore */ }
  await new Promise<void>((resolve) => {
    const timer = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch { /* ignore */ }
      resolve();
    }, 10000);
    child.once("exit", () => { clearTimeout(timer); resolve(); });
    if (child.exitCode !== null || child.signalCode !== null) {
      clearTimeout(timer);
      resolve();
    }
  });
}

async function waitForIdle(getState: () => RunPreflightState, timeoutMs = 20000): Promise<void> {
  const start = Date.now();
  while (getState().busy !== null) {
    if (Date.now() - start > timeoutMs) throw new Error("controller busy did not settle");
    await new Promise(r => setTimeout(r, 20));
  }
}

test("LIVE HTTP (no response mocks): preview->pin->confirmPlan->confirmation_id submit and revoke/expiry refusal", {timeout: 120000}, async () => {
  const workDir = await mkdtemp(path.join(os.tmpdir(), "r6-05c-live-ts-"));
  let child: ChildProcessWithoutNullStreams | null = null;
  try {
    const started = await startLiveServer(workDir);
    child = started.child;
    const {port, pidA, pidB, bindingsA} = started.info;
    const basePath = `http://127.0.0.1:${port}/api/v1`;

    const calls: Array<{method: string; url: string; body: Dict | null}> = [];
    const recordingFetch: typeof fetch = (async (url: unknown, init?: RequestInit) => {
      const method = String(init?.method ?? "GET").toUpperCase();
      const body = init?.body ? JSON.parse(String(init.body)) as Dict : null;
      calls.push({method, url: String(url), body});
      return fetch(url as Parameters<typeof fetch>[0], init);
    }) as typeof fetch;

    const realClient = createRunPreflightClient(recordingFetch, basePath);
    assert.equal(typeof realClient.confirmPlan, "function", "RunPreflightClient exposes confirmPlan");

    let lastSubmitInput: Dict | null = null;
    const client: RunPreflightClient = {
      previewPlan: (pid, input, opts) => realClient.previewPlan(pid, input, opts),
      savePlan: (pid, input, opts) => realClient.savePlan!(pid, input, opts),
      confirmPlan: (pid, planId, input, opts) => realClient.confirmPlan!(pid, planId, input, opts),
      async submitRun(pid, planId, input, opts) {
        lastSubmitInput = input as unknown as Dict;
        return realClient.submitRun(pid, planId, input, opts);
      },
    };

    const overrides: Dict = {seed: 0, rank: 16, backend: "transformers_trl"};
    let state: RunPreflightState = runPreflightInitialState(pidA, {taskType: "fine_tuning", bindings: bindingsA, overrides});
    let keySeq = 0;
    const controller = createRunPreflightController({
      project: pidA, client,
      getState: () => state,
      dispatch: (a) => { state = runPreflightReducer(state, a); },
      requestKeyFactory: () => `rk-node-live-${++keySeq}`,
    });

    // 1) Pure unpinned preview -> not confirmed; trying to confirm unpinned plan fails 404 at /confirm.
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "READY", JSON.stringify(state.preflight?.issues));
    assert.equal(state.confirmed, false);
    assert.equal(runSubmitGate(state).ok, false);

    controller.setConfirmed(true); // checkbox path triggers async confirmPlan
    await waitForIdle(() => state);
    assert.equal(state.confirmed, false, "unpinned preview must not produce valid server confirmation");
    assert.equal(state.confirmation, null);
    assert.match(state.error ?? "", /HTTP 404/);
    assert.ok(calls.some(c => c.method === "POST" && c.url.endsWith(`/plans/${encodeURIComponent(state.plan!.plan_id)}/confirm`)));

    // Pin via client.savePlan -> POST /plans carrying preview_digest.
    const previewPlanDigest = state.plan!.plan_digest;
    assert.equal(await controller.save(), true, state.notice ?? state.error ?? undefined);
    const pinCall = calls.filter(c => c.method === "POST" && c.url.endsWith("/plans")).pop()!;
    assert.equal(pinCall.body!["preview_digest"], previewPlanDigest);

    // 2) Independent prior confirm via /confirm -> store confirmation_id receipt -> submit passes confirmation_id.
    controller.setConfirmed(true);
    await waitForIdle(() => state);
    assert.equal(state.error, null, state.error ?? undefined);
    assert.equal(state.confirmed, true);
    assert.ok(state.confirmation?.confirmation_id);
    assert.equal(state.confirmation?.actor, "HUMAN");
    const cid1 = state.confirmation!.confirmation_id;
    assert.equal(runSubmitGate(state).ok, true);
    const htmlConfirmed = renderToStaticMarkup(<RunPreflightView state={state} actions={controller}/>);
    assert.match(htmlConfirmed, /data-testid="server-confirmation-tag"/);

    const submitCallsBefore = calls.filter(c => c.url.endsWith("/runs")).length;
    assert.equal(await controller.submit(), true, state.error ?? undefined);
    assert.equal(calls.filter(c => c.url.endsWith("/runs")).length, submitCallsBefore + 1);
    assert.ok(state.lastRunId);
    assert.equal(lastSubmitInput!["confirmation_id"], cid1);
    assert.equal(lastSubmitInput!["confirmed"], true);
    assert.ok(!("confirmation_digest" in lastSubmitInput!), "UI must not send confirmation_digest");

    // 3) Seed edit invalidates local confirmation AND blocks confirm/submit until re-preview.
    const seed1BeforeConfirmCalls = calls.filter(c => c.url.includes("/confirm")).length;
    controller.editOverride("seed", 1);
    assert.equal(state.confirmed, false);
    assert.equal(state.confirmation, null);
    assert.equal(await controller.submit(), false);
    controller.setConfirmed(true);
    await waitForIdle(() => state);
    assert.equal(state.confirmed, false);
    assert.equal(calls.filter(c => c.url.includes("/confirm")).length, seed1BeforeConfirmCalls,
      "client gate must not call /confirm when current preflight is stale after seed edit");

    // Re-preview + pin + confirm + submit with new confirmation_id.
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.notEqual(state.plan!.plan_digest, previewPlanDigest);
    assert.equal(state.plan!.parameters["seed"], 1);
    assert.equal(await controller.save(), true);
    assert.equal(await controller.confirm!(), true, state.error ?? undefined);
    assert.equal(state.confirmed, true);
    const cid2 = state.confirmation!.confirmation_id;
    assert.notEqual(cid2, cid1);
    assert.equal(await controller.submit(), true, state.error ?? undefined);
    assert.equal(lastSubmitInput!["confirmation_id"], cid2);

    // 4) Revoke server confirmation in store (separate process sharing sqlite authority file):
    //    default submit flow must be refused by HTTP and clear local confirmation automatically.
    const storePath = path.join(workDir, "app", "plan-authority.sqlite3");
    execFileSync(pyExe, ["-I", "-c",
      "import sys; sys.path.insert(0, sys.argv[1]); from xmodel_ext.workflow.plan_authority import PlanAuthorityStore; "
      + "s=PlanAuthorityStore(sys.argv[2], clock=lambda: 1005.0); s.revoke_confirmation(sys.argv[3], sys.argv[4], actor='HUMAN', reason='ts revoke')",
      srcDir, storePath, pidA, cid2], {cwd: rootDir, stdio: ["ignore", "pipe", "pipe"]});

    assert.equal(state.confirmed, true, "local UI still checked before server refusal");
    assert.equal(await controller.submit(), false, "revoked confirmation must be refused by /runs");
    assert.equal(state.confirmed, false, "server refusal invalidates local checkbox confirmation");
    assert.equal(state.confirmation, null);

    // Direct confirmPlan with stale/expired key returns rejection (RunPreflightHttpError), not forged receipt.
    await assert.rejects(
      realClient.confirmPlan!(pidA, state.plan!.plan_id, {
        plan_digest: state.plan!.plan_digest, preflight_digest: state.preflight!.preflight_digest,
        confirmed: false,
      }),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status >= 400,
    );

    // Fresh explicit confirm (fresh request_key generated by controller) recovers after revocation.
    assert.equal(await controller.confirm!(), true, state.error ?? undefined);
    assert.equal(state.confirmed, true);
    assert.notEqual(state.confirmation!.confirmation_id, cid2);

    // 5) Cross-project run with confirmation_id over real HTTP -> 404.
    await assert.rejects(
      realClient.submitRun(pidB, state.plan!.plan_id, {
        plan_digest: state.plan!.plan_digest, preflight_digest: state.preflight!.preflight_digest,
        confirmed: true, request_key: "rk-cross-node-2", confirmation_id: state.confirmation!.confirmation_id,
      }),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status === 404,
    );

    // 6) Advance server clock past snapshot TTL -> /confirm and /runs refuse and UI invalidates.
    writeFileSync(path.join(workDir, "clock.txt"), "1120.0", "utf-8");
    assert.equal(await controller.confirm!(), false, "confirm on stale snapshot must fail");
    assert.equal(state.confirmed, false);
    assert.equal(state.confirmation, null);

    const pfBefore = state.preflight!.preflight_digest;
    const pdBefore = state.plan!.plan_digest;
    await assert.rejects(
      realClient.submitRun(pidA, state.plan!.plan_id, {
        plan_digest: pdBefore, preflight_digest: pfBefore,
        confirmed: true, request_key: "rk-stale-node-x", confirmation_id: cid1,
      }),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status === 409,
    );

    controller.dispose();
  } finally {
    if (child) await stopLiveServer(child, workDir);
    await rm(workDir, {recursive: true, force: true}).catch(() => {});
  }
});
