/**
 * R6 controlled native_hf explicit dispatch frontend contract tests.
 *
 * Boundary & honesty statement:
 * - ALL client/fetch responses below are STRICT MOCKS / TEST DOUBLES labelled in code.
 *   They verify ONLY browser request construction, allowlist/mode gating and zero-request
 *   rejection. They are NOT evidence that the backend executes native_hf training, and
 *   they never launch a model, training process, GPU probe or real HTTP server.
 * - Contract pinned with backend agent: execution_mode="native_hf" + registered string
 *   handler name "native_hf.train" only; default cpu_engineering allows engineering.*
 *   allowlist only; gpu_training rejected; approve_gpu / allow_cpu_fixture / probe /
 *   extra credential/secrets / arbitrary execution params never accepted from browser.
 * - FIT credential remains memory-only and is sent only as top-level `credential`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";

import {
  NATIVE_HF_HANDLER_ALLOWLIST, RUN_PREFLIGHT_BUTTONS,
  RunPreflightHttpError, RunPreflightView,
  createRunPreflightClient, createRunPreflightController,
  dispatchGate, parseDispatchOptionsJson, parsePlanPreviewPayload,
  runPreflightInitialState, runPreflightReducer, validateDispatchOptionsInput,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {
  Dict, ParseDispatchOptionsResult, RunPreflightActions, RunPreflightClient, RunPreflightState,
} from "../../../apps/web/src/RunPreflight.tsx";
import {createDagExecutionClient} from "../../../apps/web/src/api.ts";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

function expectParseOk(r: ParseDispatchOptionsResult): asserts r is {ok: true} & import("../../../apps/web/src/RunPreflight.tsx").DispatchOptionsInput {
  if (!r.ok) throw new Error("expected dispatch options parse success, got: " + r.error);
}

const PID = "p-native-dispatch";
const PID_B = "p-native-dispatch-b";
const HEX_A = "a".repeat(64);
const HEX_B = "b".repeat(64);
const SECRET_SENTINEL = "SENTINEL_DO_NOT_ECHO_7f3c9a21";

function makeCred(): Dict {
  return {
    schema: "xmodel-ext-fit-admission-credential-v1",
    decision: "APPROVED", project: PID, role: "FIT",
    version_id: HEX_A, key_id: "d".repeat(64),
    signature: createHash("sha256").update("native-dispatch-test-sig").digest("hex"),
  };
}

function makePreviewRaw(projectId: string): Dict {
  const plan = {
    project_id: projectId, plan_id: "plan-native-1", id: "plan-native-1", revision: 1,
    task_type: "fine_tuning", state: "READY", bindings: {task_type: "fine_tuning"},
    overrides: {seed: 0}, parameters: {}, graph: null,
    plan_digest: HEX_A, digest: HEX_A,
  };
  const preflight = {
    project_id: projectId, plan_id: "plan-native-1", plan_revision: 1,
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

interface StrictHarness {
  getState(): RunPreflightState;
  controller: ReturnType<typeof createRunPreflightController>;
  dispatchInputs: Array<{projectId: string; planId: string; runId: string; input: Dict}>;
  prepareHold(credential?: Dict | null): Promise<void>;
}

/** Strict in-memory client mock: no network, no server, no training; records exact dispatchRun inputs. */
function makeStrictHarness(projectId = PID): StrictHarness {
  const dispatchInputs: StrictHarness["dispatchInputs"] = [];
  let state: RunPreflightState = runPreflightInitialState(projectId, {
    taskType: "fine_tuning", bindings: {task_type: "fine_tuning"},
  });
  let keySeq = 0;
  const client: RunPreflightClient = {
    previewPlan: async pid => parsePlanPreviewPayload(makePreviewRaw(pid), pid),
    confirmPlan: async (pid, planId, input) => ({
      confirmation_id: `conf-${keySeq + 1}`, project_id: pid, plan_id: planId,
      plan_digest: input.plan_digest, preflight_digest: input.preflight_digest,
      confirmed: true, revoked: false, issued_at: 1000, expires_at: 2000,
    }),
    submitRun: async () => ({runId: "hold-native-1", raw: {run_id: "hold-native-1", state: "HOLD"}}),
    dispatchRun: async (pid, planId, runId, input) => {
      dispatchInputs.push({
        projectId: pid, planId, runId,
        input: JSON.parse(JSON.stringify(input)) as Dict,
      });
      return {runId, state: "QUEUED", replayed: false, raw: {run_id: runId, state: "QUEUED"}};
    },
  };
  const controller = createRunPreflightController({
    project: projectId, client,
    getState: () => state,
    dispatch: a => { state = runPreflightReducer(state, a); },
    requestKeyFactory: () => `rk-native-${++keySeq}`,
  });
  const waitIdle = async () => {
    const end = Date.now() + 5000;
    while (state.busy !== null) {
      if (Date.now() > end) throw new Error("busy timeout: " + String(state.busy));
      await new Promise(r => setTimeout(r, 5));
    }
  };
  return {
    getState: () => state,
    controller,
    dispatchInputs,
    async prepareHold(credential?: Dict | null) {
      if (credential) {
        assert.equal(controller.setCredential!(credential), true);
      }
      assert.equal(await controller.preview(), true, state.error ?? undefined);
      controller.setConfirmed(true);
      await waitIdle();
      assert.equal(state.confirmed, true, state.error ?? undefined);
      assert.equal(await controller.submit(), true, state.error ?? undefined);
      assert.equal(dispatchGate(state).ok, true);
    },
  };
}

test("parseDispatchOptionsJson & validateDispatchOptionsInput: native_hf strict allowlist and zero-echo static errors", () => {
  assert.deepEqual(NATIVE_HF_HANDLER_ALLOWLIST, [
    "native_hf.train", "r41.d1.mine_fit_errors", "r41.d2.preference_pair"]);

  // Default omitted execution_mode stays CPU engineering.
  for (const text of ["", "   ", "{}"]) {
    const r = parseDispatchOptionsJson(text);
    expectParseOk(r);
    assert.equal(r.execution_mode, undefined);
  }
  const cpuExplicit = parseDispatchOptionsJson(JSON.stringify({
    execution_mode: "cpu_engineering", handler_bindings: {"training.j_continue": "engineering.pass"},
    facts: {capacity: {min_mobile_rows_per_direction: 1600}},
  }));
  expectParseOk(cpuExplicit);
  assert.equal(cpuExplicit.execution_mode, "cpu_engineering");

  const nativeOk = parseDispatchOptionsJson(JSON.stringify({
    execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  }));
  expectParseOk(nativeOk);
  assert.deepEqual(nativeOk, {
    ok: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });

  // Registered R41 D1/D2 names are selectable in native mode only (server still gates them).
  const r41Native = parseDispatchOptionsJson(JSON.stringify({
    execution_mode: "native_hf",
    handler_bindings: {D1: "r41.d1.mine_fit_errors", D2: "r41.d2.preference_pair"},
  }));
  expectParseOk(r41Native);
  assert.deepEqual(r41Native.handler_bindings, {D1: "r41.d1.mine_fit_errors", D2: "r41.d2.preference_pair"});
  for (const r41Name of ["r41.d1.mine_fit_errors", "r41.d2.preference_pair"]) {
    assert.equal(parseDispatchOptionsJson(JSON.stringify({
      execution_mode: "cpu_engineering", handler_bindings: {D1: r41Name}})).ok, false);
    assert.equal(parseDispatchOptionsJson(JSON.stringify({
      handler_bindings: {D1: r41Name}})).ok, false);
  }
  for (const nearMiss of ["r41.d1.mine_fit_error", "r41.d1", "r41.d3.preference_pair", "r41.d2.preference_pair "]) {
    assert.equal(parseDispatchOptionsJson(JSON.stringify({
      execution_mode: "native_hf", handler_bindings: {D1: nearMiss}})).ok, false, nearMiss);
  }

  const badValues: unknown[] = [
    "engineering.pass", "engineering.merge", "engineering.cpu_scripted",
    "native_hf", "NATIVE_HF.TRAIN", "native_hf.train ", " native_hf.train",
    "preference.cpo", "evil.module:fn", "os.system", "/tmp/handler.py",
    "C:\\handlers\\x.py", "subprocess.Popen", "", SECRET_SENTINEL,
    123, null, true, {handler: "native_hf.train"}, ["native_hf.train"],
  ];
  const badPayloads: unknown[] = [
    {execution_mode: "gpu_training", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "gpu_training"},
    {execution_mode: "unknown_mode", handler_bindings: {a: "engineering.pass"}},
    {execution_mode: "", handler_bindings: {a: "engineering.pass"}},
    {execution_mode: null, handler_bindings: {a: "engineering.pass"}},
    {execution_mode: 123, handler_bindings: {a: "engineering.pass"}},
    // Mixing engineering/native in either direction or with omitted mode.
    {execution_mode: "native_hf", handler_bindings: {a: "engineering.pass"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train", b: "engineering.merge"}},
    {execution_mode: "cpu_engineering", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {handler_bindings: {"training.j_continue": "native_hf.train"}},
    // Missing or empty native bindings.
    {execution_mode: "native_hf"},
    {execution_mode: "native_hf", handler_bindings: {}},
    {execution_mode: "native_hf", handler_bindings: null},
    {execution_mode: "native_hf", handler_bindings: []},
    // Non-object / array handler_bindings.
    {handler_bindings: "native_hf.train"},
    // Privileged flags / secrets / credential / arbitrary execution params at top level.
    {approve_gpu: true}, {allow_cpu_fixture: true}, {probe: true}, {queue_idle_probe: "x"},
    {credential: {signature: SECRET_SENTINEL}},
    {execution_mode: "native_hf", handler_bindings: {j: "native_hf.train"}, credential: {signature: SECRET_SENTINEL}},
    {parameters: {max_steps: 100}}, {overrides: {rank: 4}}, {model_dir: "/tmp/weights"},
    // Privileged flags / probe / secrets nested inside facts.
    {facts: {approve_gpu: true}},
    {facts: {allow_cpu_fixture: true}},
    {facts: {probe: {queue: "idle"}}},
    {facts: {nested: {queue_idle_probe: true}}},
    {facts: {nested: [{credential: SECRET_SENTINEL}]}},
    {facts: {hmac_key: SECRET_SENTINEL}},
    {facts: {password: SECRET_SENTINEL}},
    // Non-finite facts.
    '{"raw_nan": 1}',
  ];
  for (const val of badValues) {
    badPayloads.push({execution_mode: "native_hf", handler_bindings: {j: val}});
  }
  for (const item of badPayloads) {
    const text = typeof item === "string" ? item : JSON.stringify(item);
    const r = parseDispatchOptionsJson(text);
    assert.equal(r.ok, false, `expected parse rejection for ${text.slice(0, 90)}`);
    if (!r.ok) assert.ok(!r.error.includes(SECRET_SENTINEL), "error must never echo secret sentinel");
    const rv = validateDispatchOptionsInput(typeof item === "string" ? {unknown_field: SECRET_SENTINEL} : item);
    assert.equal(rv.ok, false);
    if (!rv.ok) assert.ok(!rv.error.includes(SECRET_SENTINEL));
  }
});

test("controller strict mock: default CPU unchanged, explicit native_hf passes mode+bindings+credential, invalid opts make ZERO calls", async () => {
  const cred = makeCred();
  const h = makeStrictHarness();
  await h.prepareHold(cred);

  // 1. Default omitted options stays CPU: no execution_mode key forwarded, memory credential only at input.credential.
  assert.equal(await h.controller.dispatch!(), true, h.getState().error ?? undefined);
  assert.equal(h.dispatchInputs.length, 1);
  assert.deepEqual(Object.keys(h.dispatchInputs[0]!.input).sort(), ["background", "confirmed", "credential"]);
  assert.deepEqual(h.dispatchInputs[0]!.input["credential"], h.getState().fitCredential ?? undefined);

  // Default CPU handler binding accepted without execution_mode.
  assert.equal(await h.controller.dispatch!({handler_bindings: {"training.j_continue": "engineering.pass"}}), true);
  assert.equal(h.dispatchInputs.length, 2);
  assert.equal("execution_mode" in h.dispatchInputs[1]!.input, false);
  assert.deepEqual(h.dispatchInputs[1]!.input["handler_bindings"], {"training.j_continue": "engineering.pass"});

  // 2. Explicit native_hf + native_hf.train passes execution_mode and bindings.
  assert.equal(await h.controller.dispatch!({
    execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  }), true, h.getState().error ?? undefined);
  assert.equal(h.dispatchInputs.length, 3);
  const nativeCall = h.dispatchInputs[2]!.input;
  assert.equal(nativeCall["execution_mode"], "native_hf");
  assert.deepEqual(nativeCall["handler_bindings"], {"training.j_continue": "native_hf.train"});
  assert.deepEqual(nativeCall["credential"], cred, "credential still comes solely from memory-only fitCredential");
  assert.equal(nativeCall["confirmed"], true);
  // Never inside handler_bindings / facts.
  assert.equal(JSON.stringify(nativeCall["handler_bindings"]).includes(cred["signature"] as string), false);
  assert.ok(!h.getState().notice?.includes(cred["signature"] as string));

  // 3. Every invalid dispatch option object rejected locally with zero client.dispatchRun calls.
  const before = h.dispatchInputs.length;
  const invalidOpts: Array<Record<string, unknown>> = [
    {execution_mode: "gpu_training", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "unknown_mode"},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "engineering.pass"}},
    {execution_mode: "native_hf", handler_bindings: {"a": "native_hf.train", "b": "engineering.pass"}},
    {handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "evil.mod:fn"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train", "x": 1}},
    {execution_mode: "native_hf"},
    {execution_mode: "native_hf", handler_bindings: {}},
    {approve_gpu: true},
    {allow_cpu_fixture: true},
    {probe: true},
    {credential: cred},
    {facts: {approve_gpu: true}},
    {facts: {allow_cpu_fixture: false}},
    {facts: {queue_idle_probe: "x"}},
  ];
  for (const bad of invalidOpts) {
    const ok = await h.controller.dispatch!(bad as never);
    assert.equal(ok, false, `controller.dispatch must reject ${JSON.stringify(bad).slice(0, 70)}`);
    assert.ok(h.getState().error, "local gate failure recorded in state.error");
    assert.ok(!(h.getState().error ?? "").includes(cred["signature"] as string));
  }
  assert.equal(h.dispatchInputs.length, before, "all invalid controller dispatches must emit ZERO client requests");
  assert.notEqual(h.getState().fitCredential, null, "local option failure does not wipe memory credential");
  assert.equal(h.getState().confirmed, true, "local option failure does not invalidate prior plan confirmation");

  // 4. Memory credential clear still wipes and invalidates confirmation -> subsequent native dispatch zero requests.
  h.controller.clearCredential!();
  assert.equal(h.getState().fitCredential, null);
  assert.equal(h.getState().confirmed, false);
  assert.equal(dispatchGate(h.getState()).ok, false);
  assert.equal(await h.controller.dispatch!({
    execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train"},
  }), false);
  assert.equal(h.dispatchInputs.length, before, "cleared/unconfirmed credential state cannot dispatch");
  h.controller.dispose();
  assert.equal(h.getState().fitCredential, null);
});

test("HTTP clients TEST DOUBLE: execution_mode forwarded only when explicit; invalid modes/bindings rejected with zero fetch", async () => {
  const fetchCalls: Array<{url: string; body: Dict}> = [];
  const fakeFetch = (async (input: unknown, init?: RequestInit) => {
    fetchCalls.push({url: String(input), body: JSON.parse(String(init?.body)) as Dict});
    return new Response(JSON.stringify({run_id: "hold-1", state: "QUEUED", replayed: false}), {
      status: 202, headers: {"Content-Type": "application/json"},
    });
  }) as typeof fetch;

  const pf = createRunPreflightClient(fakeFetch);
  await pf.dispatchRun!(PID, "plan-native-1", "hold-1", {
    confirmed: true, handler_bindings: {"training.j_continue": "engineering.pass"},
  });
  await pf.dispatchRun!(PID, "plan-native-1", "hold-1", {
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[0]!.url, `/api/v1/projects/${PID}/plans/plan-native-1/runs/hold-1/dispatch`);
  assert.equal("execution_mode" in fetchCalls[0]!.body, false, "default body keeps server cpu_engineering default");
  assert.deepEqual(fetchCalls[1]!.body, {
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });

  for (const badInput of [
    {confirmed: true, execution_mode: "gpu_training", handler_bindings: {"j": "native_hf.train"}},
    {confirmed: true, execution_mode: "native_hf", handler_bindings: {"j": "engineering.pass"}},
    {confirmed: true, handler_bindings: {"j": "native_hf.train"}},
    {confirmed: true, facts: {allow_cpu_fixture: true}},
  ]) {
    await assert.rejects(
      () => pf.dispatchRun!(PID, "plan-native-1", "hold-1", badInput as never),
      (err: unknown) => err instanceof RunPreflightHttpError && err.status === 400,
    );
  }
  assert.equal(fetchCalls.length, 2, "preflight client rejected invalid mode/bindings before fetch");

  // api.ts DagExecutionClient explicit dispatch also carries explicit execution_mode and blocks bad combos.
  fetchCalls.length = 0;
  const dag = createDagExecutionClient(fakeFetch);
  await dag.dagDispatchHold(PID, "plan-native-1", "hold-1", {
    confirmed: true, handler_bindings: {"j": "engineering.pass"},
  });
  await dag.dagDispatchHold(PID, "plan-native-1", "hold-1", {
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });
  await dag.dagDispatchPlan(PID, "plan-native-1", {
    plan_digest: HEX_A, preflight_digest: HEX_B, confirmation_id: "c-1", request_key: "rk-1",
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });
  assert.equal(fetchCalls.length, 3);
  assert.equal("execution_mode" in fetchCalls[0]!.body, false);
  assert.equal(fetchCalls[1]!.body["execution_mode"], "native_hf");
  assert.deepEqual(fetchCalls[1]!.body["handler_bindings"], {"training.j_continue": "native_hf.train"});
  assert.equal(fetchCalls[2]!.body["execution_mode"], "native_hf");

  await assert.rejects(() => dag.dagDispatchHold(PID, "plan-native-1", "hold-1", {
    confirmed: true, execution_mode: "gpu_training", handler_bindings: {"j": "native_hf.train"},
  }));
  await assert.rejects(() => dag.dagDispatchPlan(PID, "plan-native-1", {
    plan_digest: HEX_A, preflight_digest: HEX_B, confirmation_id: "c-1", request_key: "rk-1",
    confirmed: true, execution_mode: "native_hf", handler_bindings: {"j": "engineering.pass"},
  }));
  assert.equal(fetchCalls.length, 3, "api.ts dispatch clients reject invalid native/gpu modes with zero fetch");
});

// ---------------------------------------------------------------------------
// RunPreflightView hook-state harness (executes the real component function and its
// real useState handlers without a browser DOM; child antd components are not mounted).
// ---------------------------------------------------------------------------

type AnyEl = {type: unknown; props: Record<string, unknown>};

function collect(node: unknown, out: AnyEl[] = []): AnyEl[] {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) {
    for (const child of node) collect(child, out);
    return out;
  }
  const el = node as AnyEl;
  if (el.props && typeof el.props === "object") {
    out.push(el);
    collect(el.props["children"], out);
  }
  return out;
}

function findByTestId(tree: unknown, testId: string): AnyEl {
  const el = collect(tree).find(e => e.props["data-testid"] === testId);
  assert.ok(el, `element data-testid="${testId}" must exist in RunPreflightView tree`);
  return el!;
}

function createViewHarness() {
  const internals = (React as unknown as Record<string, Record<string, unknown>>)[
    "__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE"
  ]!;
  const origH = (internals["H"] ?? {}) as Record<string, unknown>;
  let slots: Array<{value: unknown}> = [];
  let cursor = 0;
  const dispatcher = new Proxy({} as Record<string | symbol, unknown>, {
    get(_target, prop) {
      if (prop === "useState") {
        return <T,>(init: T | (() => T)) => {
          const i = cursor++;
          if (slots.length <= i) {
            slots[i] = {value: typeof init === "function" ? (init as () => T)() : init};
          }
          const slot = slots[i] as {value: T};
          const setState = (next: T | ((prev: T) => T)) => {
            slot.value = typeof next === "function" ? (next as (prev: T) => T)(slot.value) : next;
          };
          return [slot.value, setState];
        };
      }
      const val = origH[prop as string];
      return typeof val === "function" ? (val as (...a: unknown[]) => unknown).bind(origH) : val;
    },
  });

  return {
    render(props: {state: RunPreflightState; actions: RunPreflightActions; disabled?: boolean}): AnyEl {
      const prevH = internals["H"];
      internals["H"] = dispatcher;
      try {
        for (let pass = 0; pass < 6; pass++) {
          cursor = 0;
          const before = slots.map(s => s.value);
          const tree = RunPreflightView(props) as AnyEl;
          const changed = slots.length !== before.length ||
            slots.some((s, i) => !Object.is(s.value, before[i]));
          if (!changed) return tree;
        }
        throw new Error("RunPreflightView hook render did not settle");
      } finally {
        internals["H"] = prevH;
      }
    },
  };
}

function inputEvent(value: string) {
  return {target: {value}} as never;
}

test("RunPreflightView UI flow (strict mock client): native apply/dispatch, invalid draft lock, project switch wipe, no secret HTML leak", async () => {
  const cred = makeCred();
  const sig = cred["signature"] as string;
  const h = makeStrictHarness();
  await h.prepareHold(cred);

  const viewHarness = createViewHarness();
  const props = () => ({state: h.getState(), actions: h.controller as RunPreflightActions, disabled: false});

  // Default UI stays CPU engineering copy and label.
  let tree = viewHarness.render(props());
  let html = renderToStaticMarkup(tree as never);
  assert.ok(html.includes(RUN_PREFLIGHT_BUTTONS.dispatch));
  assert.ok(html.includes("cpu_engineering"));
  assert.ok(html.includes("native_hf.train"));
  assert.ok(!html.includes(sig), "FIT signature never rendered into HTML");
  assert.equal(findByTestId(tree, "run-preflight-dispatch-btn").props["disabled"], false);

  const textarea = () => findByTestId(viewHarness.render(props()), "dispatch-options-input");
  const applyBtn = () => findByTestId(viewHarness.render(props()), "dispatch-options-apply-btn");
  const dispatchBtn = () => findByTestId(viewHarness.render(props()), "run-preflight-dispatch-btn");

  // Fill native JSON WITHOUT applying: dispatch is locked and even direct onClick emits zero requests.
  const nativeJson = JSON.stringify({
    execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train"},
  });
  (textarea().props["onChange"] as (e: unknown) => void)(inputEvent(nativeJson));
  assert.equal(dispatchBtn().props["disabled"], true, "unapplied dirty draft locks dispatch");
  (dispatchBtn().props["onClick"] as () => void)();
  await new Promise(r => setTimeout(r, 20));
  assert.equal(h.dispatchInputs.length, 0, "dirty unapplied draft produces zero dispatch calls");

  // Apply native options -> dynamic label/tag -> dispatch sends native execution_mode and bindings.
  (applyBtn().props["onClick"] as () => void)();
  tree = viewHarness.render(props());
  assert.equal(collect(tree).some(e => e.props["data-testid"] === "dispatch-options-error"), false);
  assert.ok(collect(tree).find(e => e.props["data-testid"] === "dispatch-options-applied-tag"));
  assert.equal(dispatchBtn().props["disabled"], false);
  assert.equal(dispatchBtn().props["children"], RUN_PREFLIGHT_BUTTONS.dispatchNative);
  html = renderToStaticMarkup(tree as never);
  assert.ok(html.includes("execution_mode=native_hf"));
  assert.ok(!html.includes(sig), "native applied state HTML still never leaks FIT signature");

  (dispatchBtn().props["onClick"] as () => void)();
  await new Promise(r => setTimeout(r, 20));
  assert.equal(h.dispatchInputs.length, 1, "applied native options dispatch exactly once");
  assert.equal(h.dispatchInputs[0]!.input["execution_mode"], "native_hf");
  assert.deepEqual(h.dispatchInputs[0]!.input["handler_bindings"], {"training.j_continue": "native_hf.train"});
  assert.deepEqual(h.dispatchInputs[0]!.input["credential"], cred);

  // Negative UI cases: mixing, gpu_training, unknown handler, injected credential -> Apply error + zero new dispatch requests.
  const uiBadTexts = [
    JSON.stringify({execution_mode: "native_hf", handler_bindings: {"training.j_continue": "engineering.pass"}}),
    JSON.stringify({execution_mode: "gpu_training", handler_bindings: {"training.j_continue": "native_hf.train"}}),
    JSON.stringify({execution_mode: "native_hf", handler_bindings: {"training.j_continue": "evil.module:fn"}}),
    JSON.stringify({
      execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train"},
      credential: {signature: SECRET_SENTINEL},
    }),
  ];
  for (const text of uiBadTexts) {
    (textarea().props["onChange"] as (e: unknown) => void)(inputEvent(text));
    (applyBtn().props["onClick"] as () => void)();
    tree = viewHarness.render(props());
    const errEl = collect(tree).find(e => e.props["data-testid"] === "dispatch-options-error");
    assert.ok(errEl, `dispatch-options-error shown for ${text.slice(0, 50)}`);
    // Error text, applied tag, notice and state.error never echo injected secret sentinel (draft textarea
    // itself is a controlled input holding the user's own unsubmitted draft text in memory).
    const errText = String(errEl.props["message"] ?? "");
    assert.ok(!errText.includes(SECRET_SENTINEL), "static error message must never echo secret sentinel");
    assert.ok(!JSON.stringify(errEl.props).includes(SECRET_SENTINEL));
    const tagEl = collect(tree).find(e => e.props["data-testid"] === "dispatch-options-applied-tag");
    assert.ok(!JSON.stringify(tagEl?.props ?? {}).includes(SECRET_SENTINEL));
    assert.ok(!(h.getState().error ?? "").includes(SECRET_SENTINEL));
    assert.ok(!(h.getState().notice ?? "").includes(SECRET_SENTINEL));
    assert.ok(!errText.includes(sig));
    const errHtml = renderToStaticMarkup(tree as never);
    assert.ok(!errHtml.includes(sig), "rejected native options HTML still never leaks memory FIT signature");
    assert.equal(dispatchBtn().props["disabled"], true);
    (dispatchBtn().props["onClick"] as () => void)();
    await new Promise(r => setTimeout(r, 10));
  }
  assert.equal(h.dispatchInputs.length, 1, "all invalid UI option attempts emitted ZERO additional dispatch requests");

  // Clear resets back to default CPU options/button.
  (findByTestId(viewHarness.render(props()), "dispatch-options-clear-btn").props["onClick"] as () => void)();
  tree = viewHarness.render(props());
  assert.equal(dispatchBtn().props["children"], RUN_PREFLIGHT_BUTTONS.dispatch);
  assert.equal(dispatchBtn().props["disabled"], false);
  assert.equal(collect(tree).some(e => e.props["data-testid"] === "dispatch-options-applied-tag"), false);

  // Project switch: local draft/applied options wiped synchronously and reducer reset wipes memory credential + confirmation.
  const projBState: RunPreflightState = runPreflightReducer(h.getState(), {type: "reset/project", projectId: PID_B});
  assert.equal(projBState.fitCredential, null);
  assert.equal(projBState.confirmed, false);
  assert.equal(projBState.lastRunId, null);
  tree = viewHarness.render({state: projBState, actions: h.controller as RunPreflightActions});
  assert.equal(findByTestId(tree, "dispatch-options-input").props["value"], "");
  assert.equal(collect(tree).some(e => e.props["data-testid"] === "dispatch-options-applied-tag"), false);
  assert.equal(dispatchBtn().props["children"], RUN_PREFLIGHT_BUTTONS.dispatch);

  h.controller.dispose();
  assert.equal(h.getState().fitCredential, null);
});
