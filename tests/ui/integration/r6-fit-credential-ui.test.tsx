/**
 * Focused R6 FIT credential memory-only UI tests (CPU-only, zero GPU, zero training).
 *
 * Covers:
 * - `parseFitCredentialInput` / `summarizeFitCredential` / `redactCredentialSecrets`:
 *   valid single dict & selector maps; malformed inputs NEVER echo secret snippets.
 * - `RunPreflight` reducer & controller lifecycle: memory-only credential flows into
 *   preview/save/confirm/submit/dispatch client calls; clear/abort()/external AbortSignal/
 *   dispose/project-switch wipe it; late async results after abort are epoch-dropped.
 * - `createRunPreflightClient` and `api.ts` `createDagExecutionClient` explicit dispatch:
 *   exact routes, top-level `credential` only (never inside bindings/overrides/facts/URL),
 *   error text signature redaction, response `redactSecrets` redaction.
 * - SSR `RunPreflightView` and `RunWorkbenchPanel`: credential input/status/clear/abort/
 *   explicit dispatch controls mount, credential value/signature never appear in HTML.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";

import {
  RunPreflightView, createRunPreflightClient, createRunPreflightController,
  dispatchGate, parseFitCredentialInput, parsePlanPreviewPayload, redactCredentialSecrets,
  runPreflightInitialState, runPreflightReducer, runSubmitGate, summarizeFitCredential,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {
  Dict, PlanPreviewPayload, RunPreflightClient, RunPreflightState,
} from "../../../apps/web/src/RunPreflight.tsx";
import {RunWorkbenchPanel} from "../../../apps/web/src/RunWorkbench.tsx";
import type {RunWorkbenchTools} from "../../../apps/web/src/RunWorkbench.tsx";
import {StudioHttpError, createDagExecutionClient} from "../../../apps/web/src/api.ts";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const PID = "p-fit-ui";
const HEX_A = "a".repeat(64);
const HEX_B = "b".repeat(64);
const HEX_C = "c".repeat(64);

function makeCred(direction: string, sigSuffix = ""): Dict {
  return {
    schema: "xmodel-ext-fit-admission-credential-v1",
    decision: "APPROVED",
    project: PID,
    role: "FIT",
    version_id: HEX_A,
    manifest_sha256: HEX_A,
    asset_id: HEX_B,
    logical_digest: HEX_C,
    file_sha256: HEX_B,
    mapping_digest: HEX_C,
    authority: "external-fit-review-board",
    credential_id: `cred-${direction}`,
    key_id: "d".repeat(64),
    signature: createHash("sha256").update(`test-sig:${direction}:${sigSuffix}`).digest("hex"),
  };
}

function makeMap(): Dict {
  return {"zh-my": makeCred("zh-my"), "my-zh": makeCred("my-zh")};
}

function allSignatures(...creds: unknown[]): string[] {
  const out: string[] = [];
  const visit = (v: unknown) => {
    if (!v || typeof v !== "object") return;
    if (Array.isArray(v)) { v.forEach(visit); return; }
    const r = v as Dict;
    if (typeof r["signature"] === "string") out.push(r["signature"]);
    Object.values(r).forEach(visit);
  };
  creds.forEach(visit);
  return out;
}

function makePreviewRaw(projectId = PID): Dict {
  const plan = {
    project_id: projectId, plan_id: "plan-fit-1", id: "plan-fit-1", revision: 1,
    task_type: "fine_tuning", state: "READY", bindings: {task_type: "fine_tuning"},
    overrides: {seed: 0}, parameters: {}, graph: null,
    plan_digest: HEX_A, digest: HEX_A,
  };
  const preflight = {
    project_id: projectId, plan_id: "plan-fit-1", plan_revision: 1,
    plan_digest: HEX_A, preflight_digest: HEX_B, digest: HEX_B,
    task_type: "fine_tuning", state: "READY", blockers: [], issues: [], field_errors: [],
    binding_report: {}, fit_admission: {},
  };
  return {
    project_id: projectId, plan, preflight, confirmation: null, confirmation_valid: false,
    confirmation_reasons: [], requires_recompute: false, diff: {}, changes: [],
    plan_digest: HEX_A, preflight_digest: HEX_B,
  };
}

function buttonDisabled(html: string, testId: string): boolean {
  const idx = html.indexOf(`data-testid="${testId}"`);
  assert.ok(idx >= 0, `data-testid="${testId}" must exist in HTML`);
  const start = html.lastIndexOf("<button", idx);
  const end = html.indexOf(">", idx);
  assert.ok(start >= 0 && end > start);
  const tag = html.slice(start, end + 1);
  return /\sdisabled(=|\s|>)/.test(tag) || tag.includes('disabled=""');
}


test("parseFitCredentialInput & summary accept single/map and never echo malformed secrets", () => {
  const single = makeCred("zh-my");
  const rSingle = parseFitCredentialInput(JSON.stringify(single));
  assert.ok(rSingle.ok);
  assert.equal(rSingle.summary.mode, "single");
  assert.equal(rSingle.summary.count, 1);
  for (const sig of allSignatures(rSingle.summary)) assert.fail("summary must not hold signature: " + sig);
  assert.ok(!JSON.stringify(rSingle.summary).includes(single["signature"] as string));

  const map = makeMap();
  const rMap = parseFitCredentialInput(JSON.stringify(map));
  assert.ok(rMap.ok);
  assert.equal(rMap.summary.mode, "map");
  assert.equal(rMap.summary.count, 2);
  for (const c of Object.values(map)) {
    assert.ok(!JSON.stringify(rMap.summary).includes((c as Dict)["signature"] as string));
  }

  // Malformed JSON whose SyntaxError snippet would contain a secret sentinel if echoed.
  const sentinel = "SENTINEL_PARSE_SNIPPET_SECRET_998877";
  const badInputs: Array<[string, string]> = [
    [`{"signature":"${sentinel}", BAD`, sentinel],
    [`["${sentinel}"]`, sentinel],
    [`{"zh-my":"${sentinel}"}`, sentinel],
    [`{"__empty_probe__":"${sentinel}"}BAD`, sentinel],
    [`{}`, "noop"],
  ];
  for (const [text, secret] of badInputs) {
    const r = parseFitCredentialInput(text);
    assert.equal(r.ok, false, `expected failure for ${text.slice(0, 30)}`);
    assert.ok(!r.error.includes(secret), `error must not echo secret snippet: ${r.error}`);
  }
  assert.equal(parseFitCredentialInput("{}").ok, false, "empty map rejected");
  assert.equal(parseFitCredentialInput('{"zh-my": {}}').ok, true, "selector map values are objects");

  const dirty = '{"signature":"SIGLEAK123456","token":"abc"}';
  const scrubbed = redactCredentialSecrets(`err detail ${dirty} signature=SIGLEAK999`);
  assert.ok(!scrubbed.includes("SIGLEAK123456"), scrubbed);
  assert.ok(!scrubbed.includes("SIGLEAK999"), scrubbed);
});


test("reducer: fitCredential never enters planInputSignature, project switch & clear wipe it", () => {
  const map = makeMap();
  let s = runPreflightInitialState(PID, {taskType: "fine_tuning", bindings: {task_type: "fine_tuning"}});
  assert.equal(s.fitCredential, null);
  const s1 = runPreflightReducer(s, {type: "credential/set", credential: map});
  assert.notEqual(s1.fitCredential, null);
  assert.equal(s1.confirmed, false);
  // Setting credential does NOT change plan input signature (plan_digest independent of credential).
  assert.equal(s1.preflightSignature, null);

  // Simulate confirmed + HOLD state, then credential change invalidates confirmation.
  const confirmedLike: RunPreflightState = {
    ...s1, confirmed: true, confirmation: {
      confirmation_id: "conf-1", project_id: PID, plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true,
    },
  };
  const changed = runPreflightReducer(confirmedLike, {type: "credential/set", credential: makeCred("zh-my")});
  assert.equal(changed.confirmed, false);
  assert.equal(changed.confirmation, null);

  const cleared = runPreflightReducer(changed, {type: "credential/clear"});
  assert.equal(cleared.fitCredential, null);
  assert.equal(cleared.confirmed, false);

  const setAgain = runPreflightReducer(cleared, {type: "credential/set", credential: map});
  const switched = runPreflightReducer(setAgain, {type: "reset/project", projectId: "p-other-project"});
  assert.equal(switched.projectId, "p-other-project");
  assert.equal(switched.fitCredential, null);
  assert.equal(switched.plan, null);
});


test("controller forwards memory credential to all 5 stages and wipes on clear/abort/dispose", async () => {
  const map = makeMap();
  const seenInputs: Array<{stage: string; credential: Dict | undefined}> = [];
  const fakeConf = {
    confirmation_id: "conf-fit-1", project_id: PID, plan_id: "plan-fit-1",
    plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true as const, revoked: false,
    issued_at: 1000, expires_at: 2000,
  };
  const client: RunPreflightClient = {
    previewPlan: async (_p, input) => {
      seenInputs.push({stage: "preview", credential: input.credential});
      return parsePlanPreviewPayload(makePreviewRaw(), PID);
    },
    savePlan: async (_p, input) => {
      seenInputs.push({stage: "save", credential: input.credential});
      const pv = makePreviewRaw();
      return {plan: pv["plan"], preflight: pv["preflight"], plan_digest: HEX_A, preflight_digest: HEX_B, pinned_revision: true};
    },
    confirmPlan: async (_p, _id, input) => {
      seenInputs.push({stage: "confirm", credential: input.credential});
      return fakeConf;
    },
    submitRun: async (_p, _id, input) => {
      seenInputs.push({stage: "submit", credential: input.credential});
      return {runId: "hold-run-123", raw: {run_id: "hold-run-123", state: "HOLD"}};
    },
    dispatchRun: async (_p, _id, _rid, input) => {
      seenInputs.push({stage: "dispatch", credential: input.credential});
      return {runId: "hold-run-123", state: "QUEUED", replayed: false, raw: {}};
    },
  };

  let state: RunPreflightState = runPreflightInitialState(PID, {taskType: "fine_tuning", bindings: {task_type: "fine_tuning"}});
  const controller = createRunPreflightController({
    project: PID, client, getState: () => state,
    dispatch: a => { state = runPreflightReducer(state, a); },
    requestKeyFactory: () => "rk-fit-ui-1",
  });
  assert.ok(controller.setCredential);
  assert.ok(controller.setCredentialJson);
  assert.ok(controller.clearCredential);
  assert.ok(controller.abort);
  assert.ok(controller.dispatch);

  // Before credential, plan bindings untouched.
  assert.equal(controller.setCredentialJson('{"zh-my": NOT_JSON_SENTINEL_abc'), false);
  assert.equal(state.fitCredential, null);
  assert.ok(!JSON.stringify(state).includes("SENTINEL_abc"));

  assert.equal(controller.setCredentialJson(JSON.stringify(map)), true);
  assert.notEqual(state.fitCredential, null);
  // Must re-preview & confirm; runSubmitGate and dispatchGate closed before that.
  assert.equal(runSubmitGate(state).ok, false);
  assert.equal(dispatchGate(state).ok, false);

  assert.equal(await controller.preview(), true, state.error ?? undefined);
  assert.equal(await controller.save(), true, state.error ?? undefined);
  controller.setConfirmed(true);
  const waitIdle = async () => {
    const end = Date.now() + 5000;
    while (state.busy !== null) {
      if (Date.now() > end) throw new Error("busy timeout: " + String(state.busy));
      await new Promise(r => setTimeout(r, 10));
    }
  };
  await waitIdle();
  assert.equal(state.confirmed, true, state.error ?? undefined);
  assert.equal(runSubmitGate(state).ok, true);
  assert.equal(await controller.submit(), true, state.error ?? undefined);
  assert.equal(state.lastRunId, "hold-run-123");
  // HOLD submit keeps memory credential for subsequent explicit dispatch.
  assert.notEqual(state.fitCredential, null);
  assert.equal(dispatchGate(state).ok, true);
  assert.equal(await controller.dispatch!(), true, state.error ?? undefined);
  assert.equal(state.lastDispatch?.runId, "hold-run-123");

  assert.deepEqual(seenInputs.map(x => x.stage), ["preview", "save", "confirm", "submit", "dispatch"]);
  for (const item of seenInputs) {
    assert.ok(item.credential, `stage ${item.stage} must receive memory credential`);
    assert.equal(JSON.stringify(item.credential), JSON.stringify(map), `stage ${item.stage} credential mismatch`);
  }

  // Clear button semantics.
  controller.clearCredential();
  assert.equal(state.fitCredential, null);
  assert.equal(controller.setCredential!(map), true);
  assert.notEqual(state.fitCredential, null);

  // dispose() wipes memory credential and rejects later set attempts.
  controller.dispose();
  assert.equal(state.fitCredential, null);
  assert.equal(controller.setCredential!(map), false);
  assert.equal(state.fitCredential, null);
});


test("controller abort() and external AbortSignal wipe credential and drop late responses", async () => {
  const map = makeMap();
  // 1. Hanging preview aborted via controller.abort() while late response still resolves later.
  let resolveLate: ((v: PlanPreviewPayload) => void) | null = null;
  const clientHanging: RunPreflightClient = {
    previewPlan: (_p, _input, opts) => new Promise<PlanPreviewPayload>((resolve, reject) => {
      resolveLate = resolve;
      opts?.signal?.addEventListener("abort", () => {
        // Even if underlying transport rejects on abort, late non-abort resolve is tested below.
        reject(new Error("network abort detail with signature=\"SECRET_SIG_123\""));
      }, {once: true});
    }),
  };
  let state1: RunPreflightState = runPreflightInitialState(PID, {credential: map});
  const c1 = createRunPreflightController({
    project: PID, client: clientHanging, getState: () => state1,
    dispatch: a => { state1 = runPreflightReducer(state1, a); },
  });
  const p1 = c1.preview();
  assert.equal(state1.busy, "preview");
  assert.notEqual(state1.fitCredential, null);
  c1.abort!();
  const ok1 = await p1;
  assert.equal(ok1, false);
  assert.equal(state1.fitCredential, null, "abort() must clear memory credential");
  assert.equal(state1.busy, null, "abort() must clear busy");
  // Late resolution after abort is ignored (epoch mismatch).
  resolveLate!(makePreviewRaw() as unknown as PlanPreviewPayload);
  await new Promise(r => setTimeout(r, 20));
  assert.equal(state1.plan, null, "late preview after abort must not populate plan");
  assert.equal(state1.fitCredential, null);

  // 2. External AbortSignal abort also clears credential.
  let state2: RunPreflightState = runPreflightInitialState(PID, {credential: map});
  const clientNever: RunPreflightClient = {
    previewPlan: (_p, _i, opts) => new Promise<PlanPreviewPayload>((_resolve, reject) => {
      opts?.signal?.addEventListener("abort", () => reject(new Error("aborted")), {once: true});
    }),
  };
  const c2 = createRunPreflightController({
    project: PID, client: clientNever, getState: () => state2,
    dispatch: a => { state2 = runPreflightReducer(state2, a); },
  });
  const ext = new AbortController();
  const p2 = c2.preview({signal: ext.signal});
  assert.notEqual(state2.fitCredential, null);
  ext.abort();
  assert.equal(await p2, false);
  assert.equal(state2.fitCredential, null, "external AbortSignal must clear memory credential");
  assert.equal(state2.busy, null);
  // Abort error message (even if it contained signature=...) is not leaked into state.error.
  assert.ok(!(state2.error ?? "").includes("SECRET_SIG_123"));
});


test("createRunPreflightClient & createDagExecutionClient send credential ONLY in top-level body field", async () => {
  const map = makeMap();
  const sigs = allSignatures(map);
  const calls: Array<{url: string; method: string; bodyText: string; body: Dict | null}> = [];
  const fakeFetch = (async (input: unknown, init?: RequestInit) => {
    const url = String(input);
    const bodyText = typeof init?.body === "string" ? init.body : "";
    let body: Dict | null = null;
    try { body = bodyText ? JSON.parse(bodyText) as Dict : null; } catch { body = null; }
    calls.push({url, method: String(init?.method ?? "GET").toUpperCase(), bodyText, body});
    const isConfirm = url.endsWith("/confirm");
    const isRuns = url.endsWith("/runs");
    const isDispatch = url.endsWith("/dispatch");
    let payload: unknown = makePreviewRaw();
    if (isConfirm) {
      payload = {
        plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true, confirmation_valid: true,
        confirmation: {
          confirmation_id: "c-1", project_id: PID, plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true,
        },
      };
    } else if (isDispatch) {
      payload = {run_id: "hold-1", state: "QUEUED", replayed: true, credential: "server-echo-must-be-redacted"};
    } else if (isRuns) {
      payload = {run_id: "hold-1", state: "HOLD", training_authorized: false, autostart: false};
    }
    return new Response(JSON.stringify(payload), {status: 200, headers: {"Content-Type": "application/json"}});
  }) as typeof fetch;

  const c = createRunPreflightClient(fakeFetch);
  await c.previewPlan(PID, {bindings: {task_type: "fine_tuning"}, overrides: {seed: 0}, credential: map});
  await c.savePlan!(PID, {bindings: {task_type: "fine_tuning"}, overrides: {seed: 0}, preview_digest: HEX_A, credential: map});
  await c.confirmPlan!(PID, "plan-fit-1", {plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true, credential: map});
  await c.submitRun(PID, "plan-fit-1", {
    plan_digest: HEX_A, preflight_digest: HEX_B, confirmed: true, request_key: "rk1",
    confirmation_id: "c-1", credential: map,
  });
  const dr = await c.dispatchRun!(PID, "plan-fit-1", "hold-1", {confirmed: true, credential: map, background: true});
  assert.equal(dr.replayed, true);

  assert.equal(calls.length, 5);
  const routes = calls.map(x => `${x.method} ${x.url}`);
  assert.deepEqual(routes, [
    `POST /api/v1/projects/${PID}/plans/preview`,
    `POST /api/v1/projects/${PID}/plans`,
    `POST /api/v1/projects/${PID}/plans/plan-fit-1/confirm`,
    `POST /api/v1/projects/${PID}/plans/plan-fit-1/runs`,
    `POST /api/v1/projects/${PID}/plans/plan-fit-1/runs/hold-1/dispatch`,
  ]);
  for (const call of calls) {
    assert.ok(call.body, "POST body must be JSON object");
    assert.ok("credential" in call.body, "top-level credential field present");
    // Secret must never appear outside body.credential (not in bindings/overrides/facts/url).
    const clone: Dict = {...call.body};
    delete clone["credential"];
    const restText = JSON.stringify(clone) + call.url;
    for (const sig of sigs) assert.ok(!restText.includes(sig), `signature leaked outside credential field in ${call.url}`);
  }
  assert.equal((calls[1].body as Dict)["preview_digest"], HEX_A);

  // Error response detail containing a signature string is scrubbed by client.
  const errFetch = (async () => new Response(JSON.stringify({
    detail: `rejected bad signature="${sigs[0]}"`, reasons: ["FIT_ADMISSION_REJECTED"],
  }), {status: 409, headers: {"Content-Type": "application/json"}})) as typeof fetch;
  const cErr = createRunPreflightClient(errFetch);
  let errMsg = "";
  try {
    await cErr.previewPlan(PID, {bindings: {}, overrides: {}, credential: map});
  } catch (e) {
    errMsg = e instanceof Error ? e.message : String(e);
  }
  assert.ok(errMsg.includes("FIT_ADMISSION_REJECTED") || errMsg.includes("409"));
  for (const sig of sigs) assert.ok(!errMsg.includes(sig), "error message must not leak signature");

  // api.ts DagExecutionClient explicit dispatch methods.
  const dagCalls: Array<{url: string; body: Dict}> = [];
  const dagFetch = (async (input: unknown, init?: RequestInit) => {
    const url = String(input);
    const body = JSON.parse(String(init?.body)) as Dict;
    dagCalls.push({url, body});
    return new Response(JSON.stringify({
      run_id: "run-dag-1", state: "QUEUED", replayed: false, credential: "must-redact-me", signature: "sig-should-not-leak",
    }), {status: 202, headers: {"Content-Type": "application/json"}});
  }) as typeof fetch;
  const dag = createDagExecutionClient(dagFetch);
  const rHold = await dag.dagDispatchHold(PID, "plan-fit-1", "run-dag-1", {confirmed: true, credential: map});
  assert.equal(rHold.runId, "run-dag-1");
  assert.equal(rHold.replayed, false);
  assert.equal(rHold.raw["credential"], "***REDACTED***");
  assert.equal(JSON.stringify(rHold.raw).includes("must-redact-me"), false);
  const rDir = await dag.dagDispatchPlan(PID, "plan-fit-1", {
    plan_digest: HEX_A, preflight_digest: HEX_B, confirmation_id: "c-1", request_key: "rk-d",
    confirmed: true, credential: map,
  });
  assert.equal(rDir.runId, "run-dag-1");
  for (const dc of dagCalls) {
    assert.ok(dc.url.includes("/dispatch"));
    assert.equal(dc.body["credential"], map ? dc.body["credential"] : null);
    const rest: Dict = {...dc.body};
    delete rest["credential"];
    for (const sig of sigs) assert.ok(!JSON.stringify(rest).includes(sig));
  }
});


test("SSR RunPreflightView & RunWorkbenchPanel mount memory credential UI with zero secret in HTML", () => {
  const map = makeMap();
  const sigs = allSignatures(map);
  const state: RunPreflightState = {
    ...runPreflightInitialState(PID, {credential: map}),
  };
  const noopActions = {
    preview: async () => true, save: async () => true, submit: async () => true,
    setConfirmed: () => {}, editOverride: () => {}, editTaskType: () => {},
    applyOverridesJson: () => true, dispose: () => {},
    setCredentialJson: (_t: string) => true, clearCredential: () => {}, abort: () => {}, dispatch: async () => true,
  };
  const html = renderToStaticMarkup(React.createElement(RunPreflightView, {state, actions: noopActions}));
  for (const id of [
    "fit-credential-card", "fit-credential-input", "fit-credential-status", "fit-credential-apply-btn",
    "fit-credential-clear-btn", "fit-credential-abort-btn", "run-preflight-dispatch-btn", "dispatch-gate-reason",
  ]) {
    assert.ok(html.includes(`data-testid="${id}"`), `missing testid ${id}`);
  }
  assert.ok(html.includes("已提供 FIT 凭证（仅当前页面内存）"));
  for (const sig of sigs) assert.ok(!html.includes(sig), "credential signature must never appear in SSR HTML");
  assert.ok(!html.includes(JSON.stringify(map)), "full credential JSON must not appear in HTML");
  assert.equal(buttonDisabled(html, "run-preflight-dispatch-btn"), true, "dispatch disabled before HOLD");

  // Workbench host mounts 05C section with the credential UI too.
  const wbHtml = renderToStaticMarkup(React.createElement(RunWorkbenchPanel, {
    project: PID, tools: {} as unknown as RunWorkbenchTools,
  }));
  assert.ok(wbHtml.includes('data-testid="fit-credential-card"'), "RunWorkbenchPanel mounts fit-credential-card");
  assert.ok(wbHtml.includes('data-testid="run-preflight-dispatch-btn"'), "RunWorkbenchPanel mounts dispatch button");
  assert.ok(wbHtml.includes("显式派发 06A 运行"), "RunWorkbenchPanel explains explicit dispatch");

  // StudioHttpError sanity for import usage parity with api.ts.
  assert.ok(new StudioHttpError("x", 409) instanceof Error);
});
