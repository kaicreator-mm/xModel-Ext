/**
 * R4.5.1 Issue #96 + Hy-MT UX contract tests (pure api.ts contracts / pollers / launcher).
 * EVERY response here is an explicitly labeled MOCKED RESPONSE (模拟响应，非真实 GPU 证据).
 * This file intentionally imports only api.ts so parser/poller/launcher contracts can run
 * with or without React/AntD installed; React component rendering is covered by
 * r451-workbench-hymt-components.test.tsx under the standard tsx --test runner.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {
  parseRunPlanPreflight,effectiveRunParameters,toolClient,
  HYMT_RETRY_DELAYS_MS,hymtRetryDelay,fetchHyMTSnapshot,launchHyMTTraining,
  createHyMTPoller,createHyMTLauncher,hyMTLogHint,
} from "../../../apps/web/src/api.ts";

const MOCK_BANNER = "MOCKED RESPONSE — 明确标注的模拟响应，非真实服务/浏览器/GPU 证据";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const PROJECT = "proj-r451";
type Dict = Record<string, unknown>;

const DF13_OVERRIDES = {row_budget: 4, max_steps: 2, max_length: 128, max_new_tokens: 256, dtype: "float32"};
const CONSUMED_FP32: Dict = {
  seed: 42, rank: 8, learning_rate: 0.0001, max_steps: 2, max_length: 128,
  row_budget: 4, near_threshold: 0.85, check_language: true, dtype: "float32",
  namespace_id: "engineering_fixture", max_new_tokens: 256,
};

function baseDf13(over: Dict = {}, summaryOver: Dict = {}): Dict {
  return {
    scope: "STUDIO_PLAN_PREFLIGHT", run_kind: "df13", state: "PLANNABLE", plannable: true,
    plan_digest: sha("df13-plan"), preflight_digest: sha("df13-pf"), project_id: PROJECT,
    plan_summary: {
      kind: "RUN_SPEC", project: PROJECT, namespace: "engineering_fixture",
      parameters: {rank: 8, learning_rate: 0.0001, max_steps: 2, max_length: 128, seed: 42},
      dtype: "float32", route: "trl-peft-cuda-fp32-v1", max_new_tokens: null, max_steps: 2,
      consumed_overrides: {...CONSUMED_FP32}, ...summaryOver,
    },
    fields: {plan: {field: "plan", state: "PASS", reasons: []}}, field_errors: [],
    environment: {source: "LIVE_OBSERVED", environment_digest: sha("env")},
    resources: {}, bindings: {plan_digest: sha("df13-plan"), dtype: "float32", route: "trl-peft-cuda-fp32-v1"},
    candidate_only: true, confirmation_required: true, runnable: false, verified_runnable: false,
    training_authorized: false, run_authorized: false, execution_authorized: false,
    reasons: [], ...over,
  };
}

function baseFixture(over: Dict = {}): Dict {
  return {
    scope: "STUDIO_PLAN_PREFLIGHT", run_kind: "fixture", state: "PLANNABLE", plannable: true,
    plan_digest: sha("fixture-plan"), preflight_digest: sha("fixture-pf"), project_id: PROJECT,
    plan_summary: {parameters: {rank: 4, learning_rate: 0.0001, max_steps: 2, max_new_tokens: 4}},
    fields: {plan: {field: "plan", state: "PASS", reasons: []}}, field_errors: [],
    environment: {source: "LIVE_OBSERVED"}, resources: {}, bindings: {},
    candidate_only: true, confirmation_required: true, runnable: false, verified_runnable: false,
    training_authorized: false, run_authorized: false, execution_authorized: false, reasons: [], ...over,
  };
}

function hyMtSnapshot(state = "PLANNED", extraStatus: Dict = {}): Dict {
  return {
    plan: {
      plan_id: "p".repeat(64), profile: "1.8b", route: "fp16-lora", scope: "PILOT_ONLY", minimum_free_gib: 8,
      model_digest: "m".repeat(64),
      parameters: {steps: 2, rank: 16, alpha: 32, targets: "attention", accumulation: 4, lr: 0.00005, seed: 42},
      counts: {FIT: {"zh-my": 4, "my-zh": 4}},
    },
    status: {state, ...extraStatus},
  };
}

test("[MOCKED RESPONSE] DF13 consumed_overrides valid values are accepted and exposed for effective display", () => {
  const pf = parseRunPlanPreflight(baseDf13(), {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT);
  assert.equal(pf.run_kind, "df13");
  assert.equal(pf.state, "PLANNABLE");
  assert.equal(pf.plannable, true);
  assert.deepEqual(effectiveRunParameters(pf), {
    route: "trl-peft-cuda-fp32-v1", dtype: "float32", row_budget: 4, max_steps: 2, max_new_tokens: 256,
  });
  // Defaults merged server-side in consumed_overrides are fine when matching requested subset.
  const partial = parseRunPlanPreflight(baseDf13(), {kind: "df13", overrides: {row_budget: 4}}, PROJECT);
  assert.equal(partial.candidate_only, true);
  // Empty overrides still require canonical consumed_overrides but nothing to mismatch.
  assert.equal(parseRunPlanPreflight(baseDf13(), {kind: "df13", overrides: {}}, PROJECT).run_kind, "df13");
  // effectiveRunParameters falls back to plan_summary parameters when consumed_overrides absent (legacy/fixture).
  assert.deepEqual(effectiveRunParameters(baseFixture() as never), {
    route: null, dtype: null, row_budget: null, max_steps: 2, max_new_tokens: 4,
  });
});

test("[MOCKED RESPONSE] DF13 consumed_overrides value mismatches are rejected (never skipped)", () => {
  // Inconsistent echo where canonical fields were NOT adjusted: caught by override check.
  const wrongConsumed: [string, unknown][] = [
    ["row_budget", 60], ["max_new_tokens", 4], ["max_steps", 99], ["max_length", 512],
  ];
  for (const [k, v] of wrongConsumed) {
    const body = baseDf13({}, {consumed_overrides: {...CONSUMED_FP32, [k]: v}});
    assert.throws(() => parseRunPlanPreflight(body, {kind: "df13", overrides: {[k]: DF13_OVERRIDES[k as keyof typeof DF13_OVERRIDES]}}, PROJECT),
      /未消费|consumed_overrides/, `mismatch on ${k} must throw`);
  }
  // Coherent summary/binding forgery claiming dtype=float16 while client asked float32.
  const coherentWrong = baseDf13({}, {
    dtype: "float16", route: "trl-peft-cuda-fp16-v1",
    consumed_overrides: {...CONSUMED_FP32, dtype: "float16"},
  });
  (coherentWrong.bindings as Dict).dtype = "float16";
  (coherentWrong.bindings as Dict).route = "trl-peft-cuda-fp16-v1";
  assert.throws(() => parseRunPlanPreflight(coherentWrong, {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT), /未消费/);

  // max_steps mismatch coherent with parameters still fails requested override check.
  const coherentSteps = baseDf13({}, {
    max_steps: 60, parameters: {rank: 8, learning_rate: 0.0001, max_steps: 60, max_length: 128, seed: 42},
    consumed_overrides: {...CONSUMED_FP32, max_steps: 60},
  });
  assert.throws(() => parseRunPlanPreflight(coherentSteps, {kind: "df13", overrides: {max_steps: 2}}, PROJECT), /未消费/);
});

test("[MOCKED RESPONSE] DF13 missing consumed_overrides or missing keys are rejected even for empty/omitted overrides", () => {
  const noConsumed = baseDf13();
  delete (noConsumed.plan_summary as Dict).consumed_overrides;
  assert.throws(() => parseRunPlanPreflight(noConsumed, {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT), /consumed_overrides/);
  assert.throws(() => parseRunPlanPreflight(noConsumed, {kind: "df13", overrides: {}}, PROJECT), /consumed_overrides/);
  assert.throws(() => parseRunPlanPreflight(noConsumed, {kind: "df13"}, PROJECT), /consumed_overrides/);
  assert.throws(() => parseRunPlanPreflight(noConsumed, undefined, PROJECT), /consumed_overrides/);

  const missingKey = baseDf13();
  const c = (missingKey.plan_summary as Dict).consumed_overrides as Dict;
  delete c.row_budget;
  assert.throws(() => parseRunPlanPreflight(missingKey, {kind: "df13", overrides: {row_budget: 4}}, PROJECT), /未消费.*row_budget|row_budget/);

  for (const bad of [null, [4], "float32", 42]) {
    assert.throws(() => parseRunPlanPreflight(baseDf13({}, {consumed_overrides: bad}),
      {kind: "df13", overrides: {row_budget: 4}}, PROJECT), /consumed_overrides/);
  }
});

test("[MOCKED RESPONSE] forged DF13 responses cannot pass via echo-only consumed_overrides or forged authority", () => {
  // Echo-only consumed_overrides (echoes request) while summary/binding show float16.
  const echoDtype = baseDf13({}, {
    dtype: "float16", route: "trl-peft-cuda-fp16-v1", consumed_overrides: {...CONSUMED_FP32},
  });
  (echoDtype.bindings as Dict).dtype = "float16";
  assert.throws(() => parseRunPlanPreflight(echoDtype, {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT), /不一致|回显/);

  // Echo-only consumed_overrides for unrequested max_steps diverging from RunSpec parameters.
  const echoSteps = baseDf13({}, {
    parameters: {rank: 8, learning_rate: 0.0001, max_steps: 60, max_length: 128, seed: 42},
    consumed_overrides: {...CONSUMED_FP32, max_steps: 2},
  });
  assert.throws(() => parseRunPlanPreflight(echoSteps, {kind: "df13", overrides: {row_budget: 4}}, PROJECT), /不一致|回显/);

  // Route inconsistent with consumed dtype.
  const badRoute = baseDf13({}, {route: "trl-peft-cuda-bf16-v1"});
  assert.throws(() => parseRunPlanPreflight(badRoute, {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT), /不一致|路线/);

  // Authority forgeries all rejected even with matching consumed_overrides.
  for (const [patch, re] of [
    [{runnable: true}, /授权/],
    [{verified_runnable: true}, /授权/],
    [{training_authorized: true}, /授权/],
    [{run_authorized: true}, /授权/],
    [{execution_authorized: true}, /授权/],
    [{candidate_only: false}, /授权/],
    [{confirmation_required: false}, /授权/],
    [{environment: {source: "CALLER_SNAPSHOT"}}, /LIVE_OBSERVED/],
    [{plan_digest: "not-hex"}, /格式无效/],
    [{preflight_digest: ""}, /格式无效/],
    [{project_id: "foreign-project"}, /跨项目/],
  ] as [Dict, RegExp][]) {
    assert.throws(() => parseRunPlanPreflight(baseDf13(patch), {kind: "df13", overrides: DF13_OVERRIDES}, PROJECT), re);
  }
  assert.throws(() => parseRunPlanPreflight(baseDf13(), {kind: "fixture", overrides: DF13_OVERRIDES}, PROJECT), /run_kind/);
});

test("[MOCKED RESPONSE] fixture backward-compatible parameter checks retained and never skip missing params", () => {
  assert.equal(parseRunPlanPreflight(baseFixture(), {kind: "fixture", overrides: {rank: 4, max_steps: 2}}, PROJECT).run_kind, "fixture");
  assert.throws(() => parseRunPlanPreflight(baseFixture({plan_summary: {parameters: {rank: 8, max_steps: 2}}}),
    {kind: "fixture", overrides: {rank: 4}}, PROJECT), /未消费|参数/);
  assert.throws(() => parseRunPlanPreflight(baseFixture(), {kind: "fixture", overrides: {row_budget: 4}}, PROJECT), /未消费/);
  assert.throws(() => parseRunPlanPreflight(baseFixture({plan_summary: {}}), {kind: "fixture", overrides: {rank: 4}}, PROJECT), /parameters/);
});

test("[MOCKED RESPONSE] toolClient.runPlanPreflight enforces consumed_overrides over HTTP contract", async () => {
  const client = toolClient((async (_input: RequestInfo | URL, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body)) as Dict;
    assert.equal(body.kind, "df13");
    return Response.json(baseDf13());
  }) as typeof fetch);
  const pf = await client.runPlanPreflight(PROJECT, {
    kind: "df13", overrides: DF13_OVERRIDES, model_ref: "/srv/student", data_refs: "/srv/pilot",
  });
  assert.equal(pf.preflight_digest, sha("df13-pf"));

  const badClient = toolClient((async () => Response.json(baseDf13({}, {
    consumed_overrides: {...CONSUMED_FP32, row_budget: 60},
    parameters: {rank: 8, learning_rate: 0.0001, max_steps: 2, max_length: 128, seed: 42, row_budget: 60},
  }))) as unknown as typeof fetch);
  await assert.rejects(() => badClient.runPlanPreflight(PROJECT, {
    kind: "df13", overrides: DF13_OVERRIDES, model_ref: "/srv/student", data_refs: "/srv/pilot",
  }), /未消费/);
});

test("[MOCKED RESPONSE] Hy-MT bounded backoff delay schedule is capped and detail/log hints surfaced", async () => {
  assert.deepEqual(HYMT_RETRY_DELAYS_MS, [1000, 2000, 4000, 8000, 15000]);
  assert.equal(hymtRetryDelay(1), 1000);
  assert.equal(hymtRetryDelay(2), 2000);
  assert.equal(hymtRetryDelay(5), 15000);
  assert.equal(hymtRetryDelay(6), 15000);
  assert.equal(hymtRetryDelay(100), 15000, "backoff must stay bounded under persistent failures");
  assert.equal(hyMTLogHint("p1", undefined, "abc123"), hyMTLogHint("p1", undefined, "abc123"));
  assert.match(hyMTLogHint("p1", undefined, "abc123"), /hymt\/p1\/abc123\.log/);
  assert.doesNotMatch(hyMTLogHint("p1"), /hymt\/p1\.log/);
  assert.equal(hyMTLogHint("p1", "/var/log/custom.log"), "/var/log/custom.log");

  await assert.rejects(() => fetchHyMTSnapshot((async () =>
    Response.json({detail: "prepare the server recipe first"}, {status: 409})) as typeof fetch, "p1"),
    (e: unknown) => e instanceof Error && e.message.includes("409") && e.message.includes("prepare the server recipe first"));

  await assert.rejects(() => fetchHyMTSnapshot((async () =>
    new Response("Internal Server Error", {status: 500, headers: {"content-type": "text/plain"}})) as typeof fetch, "p1"),
    /HTTP 500.*Internal Server Error/);

  await assert.rejects(() => fetchHyMTSnapshot((async () =>
    Response.json({plan: {profile: "1.8b"}})) as typeof fetch, "p1"), /plan\.plan_id/);
});

function makeFakeTimers() {
  let seq = 1;
  const timers = new Map<number, {cb: () => void; ms: number}>();
  const timersScheduled: number[] = [];
  return {
    timers,
    scheduled: timersScheduled,
    setTimer: (cb: () => void, ms: number) => { const id = seq++; timers.set(id, {cb, ms}); timersScheduled.push(ms); return id; },
    clearTimer: (h: unknown) => { timers.delete(Number(h)); },
    async fireNext() {
      const entry = timers.entries().next().value as [number, {cb: () => void; ms: number}] | undefined;
      assert.ok(entry, "expected a scheduled timer to fire");
      timers.delete(entry[0]);
      entry[1].cb();
      await new Promise(r => setTimeout(r, 15));
    },
  };
}
const flush = (ms = 15) => new Promise(r => setTimeout(r, ms));

test("[MOCKED RESPONSE] Hy-MT poller retries 404/500/network with bounded backoff, recovers, and never POSTs", async () => {
  const ft = makeFakeTimers();
  const methods: string[] = [];
  const queue: ("404" | "500" | "NET" | "PLANNED" | "RUNNING" | "COMPLETE")[] = ["404", "500", "NET", "PLANNED", "RUNNING", "COMPLETE"];
  const fetcher = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    methods.push(init?.method ?? "GET");
    const next = queue.shift() ?? "COMPLETE";
    if (next === "NET") throw new TypeError("socket hang up");
    if (next === "404") return Response.json({detail: "recipe route disabled or not found"}, {status: 404});
    if (next === "500") return Response.json({detail: "adapter digest mismatch in ledger", log_hint: "see /srv/state/hymt/p.log"}, {status: 500});
    return Response.json(hyMtSnapshot(next));
  }) as typeof fetch;

  const errors: {msg: string; failures: number; hint: string | null}[] = [];
  const states: string[] = [];
  const poller = createHyMTPoller({
    fetcher, project: "p1", pollMs: 400,
    onData: s => states.push(s.status.state),
    onError: (msg, failures, hint) => errors.push({msg, failures, hint}),
    setTimer: ft.setTimer, clearTimer: ft.clearTimer,
  });
  poller.start();
  await flush();
  assert.equal(errors.length, 1);
  assert.match(errors[0]!.msg, /HTTP 404.*recipe route disabled or not found/);
  assert.equal(errors[0]!.failures, 1);

  await ft.fireNext(); // 500
  assert.equal(errors.length, 2);
  assert.match(errors[1]!.msg, /HTTP 500.*adapter digest mismatch in ledger/);
  assert.equal(errors[1]!.hint, "see /srv/state/hymt/p.log");
  assert.equal(errors[1]!.failures, 2);

  await ft.fireNext(); // network error
  assert.equal(errors.length, 3);
  assert.match(errors[2]!.msg, /socket hang up/);
  assert.equal(errors[2]!.failures, 3);

  assert.deepEqual(ft.scheduled, [1000, 2000, 4000]);
  await ft.fireNext(); // recovers -> PLANNED
  assert.deepEqual(states, ["PLANNED"]);
  assert.equal(ft.timers.size, 1, "polling continues after recovery on PLANNED");

  await ft.fireNext(); // RUNNING
  assert.deepEqual(states, ["PLANNED", "RUNNING"]);
  assert.equal(ft.timers.size, 1);

  await ft.fireNext(); // COMPLETE -> terminal stops polling
  assert.deepEqual(states, ["PLANNED", "RUNNING", "COMPLETE"]);
  assert.equal(ft.timers.size, 0, "no scheduled timer after terminal state");
  assert.ok(methods.length >= 6 && methods.every(m => m === "GET"), "poller must only issue read-only GET requests: " + methods.join(","));
  poller.stop();
});

test("[MOCKED RESPONSE] Hy-MT repeated 404 pauses after three attempts and manual refresh restarts only GET polling", async () => {
  const ft = makeFakeTimers();
  const methods: string[] = [];
  const retrying: boolean[] = [];
  const fetcher = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    methods.push(init?.method ?? "GET");
    return Response.json({detail: "recipe route disabled or not found"}, {status: 404});
  }) as typeof fetch;
  const poller = createHyMTPoller({
    fetcher, project: "non-hymt-project", pollMs: 400,
    onData: () => { throw new Error("unexpected data"); },
    onError: (_msg, _failures, _hint, canRetry) => retrying.push(canRetry),
    setTimer: ft.setTimer, clearTimer: ft.clearTimer,
  });
  poller.start();
  await flush();
  assert.deepEqual(retrying, [true]);
  await ft.fireNext();
  assert.deepEqual(retrying, [true, true]);
  await ft.fireNext();
  assert.deepEqual(retrying, [true, true, false]);
  assert.equal(ft.timers.size, 0, "permanent 404 must pause rather than retry forever");
  poller.refreshNow();
  await flush();
  assert.deepEqual(retrying, [true, true, false, true]);
  assert.equal(ft.timers.size, 1, "manual refresh restarts polling");
  assert.ok(methods.every(m => m === "GET"), "404 handling must never issue training POST");
  poller.stop();
});

test("[MOCKED RESPONSE] Hy-MT poller refreshNow cancels pending timer and stop prevents late updates", async () => {
  const ft = makeFakeTimers();
  let calls = 0;
  let allowLate = true;
  const fetcher = (async () => {
    calls++;
    if (calls === 1) {
      await new Promise(r => setTimeout(r, 30));
      if (!allowLate) return Response.json(hyMtSnapshot("PLANNED"));
    }
    return Response.json(hyMtSnapshot("PLANNED"));
  }) as typeof fetch;
  const seen: string[] = [];
  const poller = createHyMTPoller({
    fetcher, project: "p1", pollMs: 5000,
    onData: s => { if (allowLate) seen.push(s.status.state); },
    onError: () => { throw new Error("unexpected error"); },
    setTimer: ft.setTimer, clearTimer: ft.clearTimer,
  });
  poller.start();
  await flush(40);
  assert.equal(calls, 1);
  assert.equal(ft.timers.size, 1);
  poller.refreshNow();
  await flush(20);
  assert.equal(calls, 2);
  assert.equal(ft.timers.size, 1, "refreshNow must replace rather than duplicate timers");
  poller.stop();
  assert.equal(ft.timers.size, 0);
  void allowLate;
});

test("[MOCKED RESPONSE] Hy-MT launcher resets busy and refreshes after POST with zero automatic POST retry", async () => {
  // Success path: busy true->false, refresh called once, POST once.
  const busy: boolean[] = [];
  const errors: string[] = [];
  let refreshCount = 0, postCount = 0;
  let release!: () => void;
  const gate = new Promise<void>(r => { release = r; });
  const fetcher = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    assert.equal(init?.method, "POST");
    postCount++;
    const body = JSON.parse(String(init?.body)) as Dict;
    assert.deepEqual(body, {plan_id: "p".repeat(64), approve_gpu: true});
    if (postCount === 1) await gate;
    return Response.json({plan_id: "p".repeat(64)}, {status: 202});
  }) as typeof fetch;
  const launcher = createHyMTLauncher({
    fetcher, project: "p1",
    onBusy: b => busy.push(b),
    onError: m => errors.push(m),
    refresh: () => { refreshCount++; },
  });
  const first = launcher.launch("p".repeat(64));
  const second = await launcher.launch("p".repeat(64)); // double-click while in-flight
  assert.equal(second, false, "concurrent double-click must be rejected synchronously");
  assert.equal(postCount, 1, "only one training POST may be in flight");
  release();
  assert.equal(await first, true);
  await flush(20);
  assert.deepEqual(busy, [true, false], "busy must return to false after POST success");
  assert.equal(refreshCount, 1, "must refresh read-only status after POST");
  assert.equal(postCount, 1, "POST is never automatically retried");
  assert.deepEqual(errors, [""], "only initial error clear emitted on success");

  // Failure path: POST 500 -> detail surfaced, busy reset, refresh called, still exactly one POST.
  busy.length = 0; errors.length = 0; refreshCount = 0; postCount = 0;
  const failFetch = (async () => {
    postCount++;
    return Response.json({detail: "launch failed: GPU slot busy"}, {status: 500});
  }) as typeof fetch;
  const failLauncher = createHyMTLauncher({
    fetcher: failFetch, project: "p1",
    onBusy: b => busy.push(b),
    onError: (m) => { if (m) errors.push(m); },
    refresh: () => { refreshCount++; },
  });
  const ok = await failLauncher.launch("p".repeat(64));
  await flush(20);
  assert.equal(ok, false);
  assert.equal(postCount, 1, "failed training POST must never be retried automatically");
  assert.deepEqual(busy, [true, false], "busy reset to false on POST failure");
  assert.equal(refreshCount, 1, "refresh triggered after failed POST too");
  assert.equal(errors.length, 1);
  assert.match(errors[0]!, /HTTP 500.*launch failed: GPU slot busy/);
  assert.ok(MOCK_BANNER.length > 0);
});
