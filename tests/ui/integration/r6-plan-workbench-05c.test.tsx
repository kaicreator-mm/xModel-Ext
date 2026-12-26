/**
 * R6 05C formal plans-page mount & live HTTP RunPreflightClient integration tests.
 *
 * Part A (SSR, offline): proves RunWorkbenchPanel and ToolWorkspace page="runs" (official
 * plans route mapping in App.tsx) visibly mount RunPreflightPanel with explicit confirm
 * and disabled submit on cold start, without replacing legacy RunWorkbenchView.
 *
 * Part B (REAL LIVE HTTP, loopback TCP only, CPU-only, no GPU): spawns a real Python
 * uvicorn server running xmodel_ext.api.create_app(ApplicationService) and drives it
 * using the REAL `createRunPreflightClient` + `createRunPreflightController` from
 * apps/web/src/RunPreflight.tsx. No fetch mocks in Part B. Server-internal FIT registry
 * admission uses an explicit Python fixture double in the child process; all HTTP
 * routing, origin/content-type guards, Pydantic strict bodies, plan compilation,
 * PlanAuthorityStore, live environment freshness & submission checks are real.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import type {ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, writeFileSync} from "node:fs";
import {mkdtemp, rm} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";

import {
  RunWorkbenchPanel, RunPlanPreflightSection, planAssetRefOptions,
  objectiveRefFromRecord, planTaskTypeFromBindings,
} from "../../../apps/web/src/RunWorkbench.tsx";
import type {RunWorkbenchTools} from "../../../apps/web/src/RunWorkbench.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";
import {toolClient} from "../../../apps/web/src/api.ts";
import {
  RunPreflightHttpError, createRunPreflightClient, createRunPreflightController,
  planInputSignature, runPreflightInitialState, runPreflightReducer, runSubmitGate,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {Dict, RunPreflightClient, RunPreflightState} from "../../../apps/web/src/RunPreflight.tsx";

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
  // Never called during SSR: toolClient(fetch) only builds closures until invoked.
  return toolClient();
}

// ---------------------------------------------------------------------------
// Part A: official plans page mount (SSR, zero network)
// ---------------------------------------------------------------------------

test("RunWorkbenchPanel and ToolWorkspace page=runs visibly mount 05C RunPreflight with HOLD/submit gates", () => {
  const PID = "proj-05c-ssr";
  const tools = dummyToolsClient() as unknown as RunWorkbenchTools;
  const panelHtml = renderToStaticMarkup(<RunWorkbenchPanel project={PID} tools={tools}/>);

  assert.match(panelHtml, /data-testid="plan-05c-section"/);
  assert.match(panelHtml, /data-testid="run-preflight"/);
  assert.match(panelHtml, /data-testid="run-preflight-card"/);
  assert.match(panelHtml, /05C 实例化与预检/);
  assert.match(panelHtml, /aria-label="05C bindings JSON 草稿"/);
  assert.match(panelHtml, /data-testid="plan-05c-apply-bindings"/);
  assert.match(panelHtml, /data-testid="run-preflight-preview-btn"/);
  assert.match(panelHtml, /训练预检|运行计划预检/);
  assert.match(panelHtml, /training_authorized=false/);
  assert.match(panelHtml, /runnable=false/);
  assert.match(panelHtml, /不驻留 CUDA/);
  // Cold mount: confirm checkbox and submit button are both disabled; no fake runnable plan.
  assert.ok(submitButtonDisabled(panelHtml, "run-preflight-submit-btn"), "05C submit disabled on cold mount");
  const checkboxIdx = panelHtml.indexOf('aria-label="确认当前预检计划"');
  assert.ok(checkboxIdx >= 0, "explicit confirm checkbox rendered");
  const cbStart = panelHtml.lastIndexOf("<input", checkboxIdx);
  const cbEnd = panelHtml.indexOf(">", checkboxIdx);
  assert.ok(cbStart >= 0 && cbEnd > cbStart && panelHtml.slice(cbStart, cbEnd).includes("disabled"),
    "confirm checkbox disabled before preflight");
  // Legacy RunWorkbench is preserved on the same panel.
  assert.match(panelHtml, /data-testid="run-workbench"/);
  assert.match(panelHtml, /T05B 候选运行工作台/);

  // Official route mapping in App.tsx: route.page==="plans" -> ToolWorkspace page="runs".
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

  // Section is also directly renderable with injected client (used by live tests/hosts).
  const directHtml = renderToStaticMarkup(<RunPlanPreflightSection project={PID}/>);
  assert.match(directHtml, /data-testid="run-preflight"/);
});

test("plan asset ref option helpers keep project isolation and never accept unpinned digests", () => {
  const PID = "proj-assets-a";
  const D1 = "a".repeat(64), D2 = "b".repeat(64);
  const opts = planAssetRefOptions({items: [
    {project_id: PID, template_id: "tpl-a", revision: 2, digest: D1},
    {ref: {project_id: PID, kind: "template", id: "tpl-b", revision: 1, digest: D2}},
    // Foreign project, missing digest, and duplicate must all be excluded:
    {project_id: "proj-foreign", template_id: "tpl-x", revision: 1, digest: D1},
    {project_id: PID, template_id: "tpl-draft", revision: 1, digest: null},
    {project_id: PID, template_id: "tpl-a", revision: 2, digest: D1},
  ]}, "template", PID);
  assert.equal(opts.length, 2);
  assert.deepEqual(opts[0]!.ref, {project_id: PID, kind: "template", id: "tpl-a", revision: 2, digest: D1});

  const draftObj = {project_id: PID, kind: "objective", id: "default", revision: 0, digest: null};
  assert.equal(objectiveRefFromRecord(draftObj, PID), null);
  const frozenObj = {project_id: PID, kind: "objective", id: "obj-main", revision: 1, digest: D2};
  assert.deepEqual(objectiveRefFromRecord(frozenObj, PID), frozenObj);
  assert.equal(planTaskTypeFromBindings({task_type: "data"}), "data");
  assert.equal(planTaskTypeFromBindings({task_type: "bogus"}), undefined);
});

// ---------------------------------------------------------------------------
// Part B: REAL live FastAPI (uvicorn) server + REAL RunPreflightClient/Controller
// ---------------------------------------------------------------------------

const LIVE_SERVER_PY = String.raw`
import asyncio, json, sys, tempfile, threading, time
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

def seed(pid):
    base_dir = m.make_base_dir(work_dir, "base-" + pid[-6:])
    pv = svc.import_preview(pid, "model", {"kind": "local", "locator": str(base_dir)})
    rev = svc.import_commit(pid, "model", pv["preview_digest"], id="SvcBase")
    detail = svc.model_revision(pid, rev["id"], rev["revision"])
    svc.save_objective(pid, {"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
        "quality_priorities": ["domain_quality"], "comparator": None}, objective_id="obj-main")
    obj = svc.objective(pid, "obj-main")
    t = m.lora_template(project_id=pid)
    svc.template_save(pid, t.to_dict())
    env_row = svc.environment_register(pid, {"project_id": pid, "id": "env-gpu", "name": "env-gpu",
        "transport": "local", "python_executable": sys.executable})
    env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    snap = m.make_gpu_snapshot(pid=pid, env_id="env-gpu", sampled_at=1000.0, ttl=60.0)
    sd = snap.to_dict(); sd["ref"] = dict(env_ref); sd["environment_id"] = env_ref["id"]
    svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))
    v = m.make_view(pid=pid)
    adm = m.make_fit_admission(v)
    class FitRegFixture:
        # TEST-ONLY server-internal admission fixture; Admission object is real contract.
        def verify_multilingual_training_admission(self, project_id, view_ref, credential=None):
            return adm
    svc._dataset_registry = lambda p: FitRegFixture()
    pd_method = m.new_eval_method(pid, "eval-main", 1, role="DEV_SELECTION", directions=["zh-my", "my-zh"])
    saved_pd = svc._evaluation_store().save_protocol(pd_method, protocol_id="eval-proto-main")
    return {
        "objective": json.loads(json.dumps(obj)),
        "template": json.loads(json.dumps(t.to_dict())),
        "model": json.loads(json.dumps(detail)),
        "views": {"fit": v.to_dict()},
        "environment": dict(env_ref),
        "acceptance": {"protocol_digest": saved_pd["protocol_digest"], "role": saved_pd["role"]},
        "budget": asdict(m.make_budget()),
    }

b_a = seed(pid_a)
app = create_app(svc)  # default allowed_hosts includes 127.0.0.1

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
    print(json.dumps({"port": port, "pidA": pid_a, "pidB": pid_b, "bindingsA": b_a}, ensure_ascii=False), flush=True)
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
  const clockPath = path.join(workDir, "clock.txt");
  writeFileSync(clockPath, "1000.0", "utf-8");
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

test("LIVE HTTP (no mocks): createRunPreflightClient/Controller against real FastAPI 05C routes", {timeout: 120000}, async () => {
  const workDir = await mkdtemp(path.join(os.tmpdir(), "r6-05c-live-ts-"));
  let child: ChildProcessWithoutNullStreams | null = null;
  try {
    const started = await startLiveServer(workDir);
    child = started.child;
    const {port, pidA, pidB, bindingsA} = started.info;
    const basePath = `http://127.0.0.1:${port}/api/v1`;

    // Exact client factory used by RunPreflightPanel.
    const realClient: RunPreflightClient = createRunPreflightClient(fetch, basePath);
    let lastSubmitRaw: Dict | null = null;
    const client: RunPreflightClient = {
      previewPlan: (pid, input, opts) => realClient.previewPlan(pid, input, opts),
      savePlan: (pid, input, opts) => realClient.savePlan!(pid, input, opts),
      async submitRun(pid, planId, input, opts) {
        const res = await realClient.submitRun(pid, planId, input, opts);
        lastSubmitRaw = res.raw;
        return res;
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

    // 1) Real preview -> strict TS parser accepts real server response.
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "READY", JSON.stringify(state.preflight?.issues));
    assert.equal(state.plan?.parameters["seed"], 0);
    assert.equal(state.plan?.runnable, false);
    assert.equal(state.confirmed, false, "preview alone never confirms");
    assert.equal(runSubmitGate(state).ok, false);

    // Explicit user confirmation + submit over real HTTP -> 202 run_id with HOLD record.
    controller.setConfirmed(true);
    assert.equal(runSubmitGate(state).ok, true);
    assert.equal(await controller.submit(), true, state.error ?? undefined);
    assert.ok(state.lastRunId, "server returned run_id");
    assert.ok(lastSubmitRaw);
    assert.equal(lastSubmitRaw!["state"], "HOLD");
    assert.equal(lastSubmitRaw!["training_authorized"], false);
    assert.equal(lastSubmitRaw!["runnable"], false);
    assert.equal(lastSubmitRaw!["autostart"], false);

    // 2) Seed edit invalidates local confirmation and client gate prevents submit.
    const prevPlanDigest = state.plan!.plan_digest;
    const prevPfDigest = state.preflight!.preflight_digest;
    controller.editOverride("seed", 1);
    assert.equal(state.confirmed, false);
    assert.equal(state.requestKey, null);
    assert.equal(await controller.submit(), false, "edited seed must block submit until re-preview");

    // 3) Re-preview seed=1: new digest + real diff from server, must confirm again.
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.notEqual(state.plan!.plan_digest, prevPlanDigest);
    assert.equal(state.plan?.parameters["seed"], 1);
    assert.equal(state.confirmed, false);
    const seedChange = (state.preflight?.changes ?? []).find(c => c.field === "parameters.seed" || c.field === "overrides.seed");
    assert.ok(seedChange, "server diff includes seed change");
    assert.equal(seedChange!.before, 0);
    assert.equal(seedChange!.after, 1);
    controller.setConfirmed(true);
    assert.equal(await controller.submit(), true, state.error ?? undefined);

    const curPlanDigest = state.plan!.plan_digest;
    const curPfDigest = state.preflight!.preflight_digest;
    const curPlanId = state.plan!.plan_id;

    // 4) Cross-project submit with valid plan from project A under project B is refused.
    await assert.rejects(
      realClient.submitRun(pidB, curPlanId, {
        plan_digest: curPlanDigest, preflight_digest: curPfDigest, confirmed: true, request_key: "rk-cross-node",
      }),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status === 404,
    );

    // 5) Tampered cross-digest pairing of two REAL stored records over real HTTP -> 409 with MISMATCH reason.
    await assert.rejects(
      realClient.submitRun(pidA, curPlanId, {
        plan_digest: curPlanDigest, preflight_digest: prevPfDigest, confirmed: true, request_key: "rk-tamper-node",
      }),
      (err: unknown) => {
        if (!(err instanceof RunPreflightHttpError) || err.status !== 409) return false;
        return err.reasons.some(r => r.includes("MISMATCH"));
      },
    );

    // 6) Advance server clock past snapshot TTL via clock file (no real sleeping).
    writeFileSync(path.join(workDir, "clock.txt"), "1120.0", "utf-8");
    // Old preflight submit is refused by live server with SNAPSHOT_STALE in reasons.
    await assert.rejects(
      realClient.submitRun(pidA, curPlanId, {
        plan_digest: curPlanDigest, preflight_digest: curPfDigest, confirmed: true, request_key: "rk-stale-node-1",
      }),
      (err: unknown) => {
        if (!(err instanceof RunPreflightHttpError) || err.status !== 409) return false;
        return err.reasons.includes("SNAPSHOT_STALE");
      },
    );
    // Fresh preview now returns BLOCKED with SNAPSHOT_STALE; checkbox cannot enable submit.
    controller.setConfirmed(false);
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "BLOCKED");
    assert.ok(state.preflight?.blockers.includes("SNAPSHOT_STALE"));
    controller.setConfirmed(true);
    assert.equal(state.confirmed, false);
    assert.equal(runSubmitGate(state).ok, false);

    // 7) savePlan with stale preview_digest after input change -> 409 rejection.
    await assert.rejects(
      realClient.savePlan!(pidA, {bindings: {...bindingsA, task_type: "fine_tuning"}, overrides: {seed: 7}, preview_digest: curPlanDigest}),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status === 409,
    );

    assert.ok(planInputSignature(pidA, "fine_tuning", bindingsA, overrides).length > 0);
    controller.dispose();
  } finally {
    if (child) await stopLiveServer(child, workDir);
    await rm(workDir, {recursive: true, force: true}).catch(() => {});
  }
});
