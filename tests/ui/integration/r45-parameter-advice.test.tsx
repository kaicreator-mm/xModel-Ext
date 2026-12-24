/**
 * R4.5 T06B parameter advice & apply UI component + strict client tests.
 *
 * IMPORTANT: EVERY response in this file is an explicitly labeled MOCKED RESPONSE.
 * No live FastAPI service, real model recommendation, model weights, teacher route,
 * GPU or training run is invoked or claimed. Tests run the real ParameterAdviceView /
 * reducer / controller and real toolClient HTTP contract validation against mock
 * fetchers returning clearly synthetic MOCKED RESPONSE bodies.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import type {ReactElement} from "react";
import {createRequire} from "node:module";
import {
  toolClient,StudioHttpError,parseStudioParameterAdvice,parseStudioParameterApply,
} from "../../../apps/web/src/api.ts";
import type {ToolClient} from "../../../apps/web/src/api.ts";
import {
  ParameterAdvicePanel,ParameterAdviceView,parameterAdviceInitialState,parameterAdviceReducer,
  createParameterAdviceController,defaultAdviceConditionsJson,StudioConfigPanel,
  type ParameterAdviceState,type ParameterAdviceAction,type ParameterAdviceActions,type AdviceTools,
} from "../../../apps/web/src/StudioPanels.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const MOCK_BANNER = "MOCKED RESPONSE — 明确标注的模拟响应，非真实模型建议/服务/GPU 证据";
const PROJECT = "p-advice-mock";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const ORIG_SNAP = sha("mock-original-snapshot");
const NEW_SNAP = sha("mock-new-snapshot");
const LR_SID = sha("suggestion-lr");
const RANK_SID = sha("suggestion-rank");
const MAX_STEPS_SID = sha("suggestion-max-steps");

type Dict = Record<string, unknown>;

const CONDITIONS = {
  model: {model_id: "SYNTHETIC-MOCK-MODEL", version: "mock-rev-1"},
  directions: ["zh-my", "my-zh"],
  backend: {route: "trl-peft-cuda-fp32-v1", dtype: "float32"},
  data_distribution: {dataset_id: "mock-fit", version: "fit-v1", role: "FIT", direction_counts: {"zh-my": 20, "my-zh": 20}, unique_rows: 40},
  budget: {max_steps: 80},
};

function mockProposalSnapshot(): Dict {
  return {
    template_id: "teacher-assisted-lora", version: "1.1.0", source_template_version: "1.1.0",
    snapshot_digest: ORIG_SNAP, overrides: {rank: 10, learning_rate: 0.0001, max_steps: 50}, base_overrides: {},
    parameters: {rank: 10, learning_rate: 0.0001, max_steps: 50, max_new_tokens: 4},
  };
}

function mockCounterexamples(): Dict[] {
  return [
    {kind: "STRUCTURED_LOCAL_NONPOSITIVE", evidence_kind: "STRUCTURED", record_digest: sha("neg-rec"), outcome: "NEGATIVE",
      reasons: ["CORPUS_CHRFPP_NOT_IMPROVED@my-zh"], numeric_suggestion_allowed: false},
    {kind: "HISTORICAL_TEXT_NEGATIVE", evidence_kind: "HISTORICAL_TEXT", experience_id: "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d",
      outcome: "NEGATIVE", lesson: "MOCK DF13 matched-arm negative lesson (risk only)", is_df13_negative: true, numeric_suggestion_allowed: false},
  ];
}

function mockSuggestion(field: string, value: number, currentValue: number, suggestionId: string): Dict {
  return {
    suggestion_id: suggestionId, field, parameter: field, value, suggested_value: value,
    current_value: currentValue, preset_value: currentValue, overrides: {[field]: value},
    changes_current: true, state: "SUGGESTED", method: "lora_sft", template_id: "teacher-assisted-lora",
    directions: ["my-zh", "zh-my"], conditions_digest: sha("mock-conditions"),
    source: {origin: "LOCAL", evidence_kind: "STRUCTURED_LOCAL_POSITIVE", evidence_role: "NUMERIC_SUPPORT",
      provenances: ["LOCAL_RUN"], synthetic_fixture: false, verified_local_receipt_count: 2,
      record_digests: [sha("rec-a"), sha("rec-b")], run_ids: ["mock-run-a", "mock-run-b"], seeds: [7, 8]},
    sources: [
      {record_digest: sha("rec-a"), origin: "LOCAL", provenance: "LOCAL_RUN", run_id: "mock-run-a", seed: 7, value, verified_source: true, verified_receipt_digest: sha("tr-a")},
      {record_digest: sha("rec-b"), origin: "LOCAL", provenance: "LOCAL_RUN", run_id: "mock-run-b", seed: 8, value, verified_source: true, verified_receipt_digest: sha("tr-b")},
    ],
    sample_count: 2, record_count: 2, seed_count: 2, seeds: [7, 8], distinct_run_count: 2,
    counterexamples: mockCounterexamples(), counterexample_count: 2,
    direction_evidence: {"zh-my": {direction: "zh-my", sample_count: 2}, "my-zh": {direction: "my-zh", sample_count: 2}},
    explanation: `${field}=${value} supported by 2 MOCKED RESPONSE synthetic records (not a real recommendation).`,
    reason_codes: ["COMPARABLE_LOCAL_POSITIVE_SUPPORT"],
    uncertainty: {level: "MEDIUM", reasons: ["SMALL_SAMPLE_SIZE", "MOCK_SINGLE_SEED_RISK_REASON"], reason_codes: ["SMALL_SAMPLE_SIZE"]},
    editable: true, auto_apply: false, auto_execute: false, runnable: false, training_authorized: false,
    training_admission_granted: false, requires_user_confirmation: true, requires_fresh_preflight: true,
  };
}

function mockAdviceBody(state: "SUGGESTED" | "UNKNOWN" = "SUGGESTED"): Dict {
  const suggestions = state === "SUGGESTED" ? [
    mockSuggestion("rank", 16, 10, RANK_SID),
    mockSuggestion("learning_rate", 0.0002, 0.0001, LR_SID),
    mockSuggestion("max_steps", 80, 50, MAX_STEPS_SID),
  ] : [];
  const parameterAssessments: Dict = {};
  for (const f of ["rank", "learning_rate", "max_steps"]) {
    const s = suggestions.find(x => x.field === f);
    parameterAssessments[f] = s ? {...s} : {
      field: f, parameter: f, state: "UNKNOWN", current_value: 10, preset_value: 10, suggested_value: null, value: 10,
      changes_current: false, sample_count: 0, sources: [], counterexamples: mockCounterexamples(), counterexample_count: 2,
      reason_codes: ["NO_COMPARABLE_LOCAL_POSITIVE", "PRESET_RETAINED_UNKNOWN"],
      uncertainty: {level: "UNKNOWN", reasons: ["NO_COMPARABLE_LOCAL_POSITIVE"]},
    };
  }
  return {
    scope: "STUDIO_PARAMETER_ADVICE_T06B", project_id: PROJECT, advice_version: "r45-advisor-t06b-v1",
    template_id: "teacher-assisted-lora", state, status: state, reason_codes: state === "UNKNOWN"
      ? ["NO_COMPARABLE_LOCAL_POSITIVE", "PRESET_RETAINED_UNKNOWN"] : ["COMPARABLE_LOCAL_POSITIVE_PRESENT"],
    suggestions, parameter_assessments: parameterAssessments,
    conditions: CONDITIONS, conditions_digest: sha("mock-conditions"),
    proposal_digest: ORIG_SNAP, proposal_kind: "template_snapshot", proposal_snapshot: mockProposalSnapshot(),
    advice_context: {conditions: CONDITIONS, proposal: mockProposalSnapshot()},
    baseline: {snapshot_digest: ORIG_SNAP, parameters: mockProposalSnapshot().parameters},
    preset_overrides: {rank: 10, learning_rate: 0.0001, max_steps: 50},
    effective_overrides: {rank: 10, learning_rate: 0.0001, max_steps: 50},
    keep_preset: state !== "SUGGESTED", advice_digest: sha("mock-advice-" + state),
    uncertainty: state === "UNKNOWN"
      ? {level: "UNKNOWN", reasons: ["NO_COMPARABLE_LOCAL_POSITIVE"]}
      : {level: "MEDIUM", reasons: ["SMALL_SAMPLE_SIZE"]},
    counterexamples: mockCounterexamples(), risk_notes: [], sources: [], sample_count: state === "SUGGESTED" ? 2 : 0,
    service_evidence: {synthetic_persisted_record_count: 2, contains_synthetic_persisted_receipts: true, rejected_receipt_count: 0, trusted_receipt_count: 2},
    evidence_disclosure: "MOCKED RESPONSE: synthetic persisted test fixtures, NOT real model recommendations.",
    client_trusted_receipts_accepted: false, client_structured_records_accepted: false,
    runnable: false, training_authorized: false, training_admission_granted: false,
    auto_apply: false, auto_execute: false, auto_executed: false,
    proposal_mutated: false, original_proposal_preserved: true,
    requires_user_confirmation: true, requires_fresh_preflight: true,
  };
}

function mockApplyBody(): Dict {
  const snap = {...mockProposalSnapshot(), snapshot_digest: NEW_SNAP,
    overrides: {rank: 10, learning_rate: 0.00025, max_steps: 50},
    parameters: {rank: 10, learning_rate: 0.00025, max_steps: 50, max_new_tokens: 4}};
  return {
    scope: "STUDIO_PARAMETER_SUGGESTION_APPLY_T06B", project_id: PROJECT, applied: true, accepted_by_user: true,
    applied_suggestion_ids: [LR_SID], applied_overrides: {learning_rate: 0.00025},
    overrides: {rank: 10, learning_rate: 0.00025, max_steps: 50},
    plan: snap, snapshot: snap, snapshot_digest: NEW_SNAP, new_snapshot_digest: NEW_SNAP,
    previous_snapshot_digest: ORIG_SNAP, previous_proposal_digest: ORIG_SNAP,
    advice_digest: sha("mock-advice-SUGGESTED"), applied_advice_digest: sha("mock-applied-advice"),
    server_rederived_advice_digest: sha("mock-advice-SUGGESTED"), advice_digest_verified: true,
    user_edited_fields: ["learning_rate"], proposal_immutable_verified: true,
    original_proposal_preserved: true, original_proposal_sha256: sha("orig-proposal-bytes"),
    preflight_request: {
      method: "service.plan_preflight", fresh_preflight_required: true,
      kwargs: {plan: snap, expected_snapshot_digest: NEW_SNAP, project_id: PROJECT},
      studio_kwargs: {template_id: "teacher-assisted-lora", overrides: {rank: 10, learning_rate: 0.00025, max_steps: 50},
        version: "1.1.0", model_ref: null, data_refs: null, expected_snapshot_digest: NEW_SNAP},
    },
    preflight_instruction: "Prior preflight invalidated; run fresh preflight on new snapshot.",
    fresh_preflight: null, fresh_preflight_check: null,
    fresh_preflight_required: true, requires_fresh_preflight: true, preflight_required: true, preflight_performed: false,
    prior_preflight_reused: false, prior_preflight_reusable: false, prior_preflight_invalidated: true,
    auto_executed: false, auto_execute: false, execution_started: false, training_started: false,
    runnable: false, training_authorized: false, training_admission_granted: false, requires_user_confirmation: true,
  };
}

function mockPreflightBody(snapshotDigest: string): Dict {
  return {
    scope: "STUDIO_PLAN_PREFLIGHT", project_id: PROJECT, state: "PLANNABLE", plannable: true,
    plan_digest: sha("mock-plan-" + snapshotDigest), snapshot_digest: snapshotDigest,
    template_id: "teacher-assisted-lora", version: "1.1.0", fields: {}, field_errors: [],
    environment: {python_version: "3.13"}, resources: {}, bindings: {route: "trl-peft-cuda-fp32-v1"},
    preflight_digest: sha("mock-preflight-for-" + snapshotDigest),
    runnable: false, verified_runnable: false, training_authorized: false,
  };
}

type Call = {url: string; method: string; body?: Dict};

function makeMockFetcher(opts: {adviceState?: "SUGGESTED" | "UNKNOWN"; preflightSnapshot?: string; failApplyStatus?: number} = {}) {
  const calls: Call[] = [];
  const fetcher = (async (input: unknown, init?: {method?: string; body?: string}) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(init.body) as Dict : undefined;
    calls.push({url, method, body});
    if (url.endsWith("/studio/parameter-advice")) {
      const bodyOut = mockAdviceBody(opts.adviceState ?? "SUGGESTED");
      if (body?.proposal) {
        // Keep mock advice bound to caller proposal digest only if snapshot matches default mock; otherwise default.
      }
      return Response.json(bodyOut);
    }
    if (url.endsWith("/studio/parameter-advice/apply")) {
      if (opts.failApplyStatus) return Response.json({detail: "MOCKED apply rejected by server"}, {status: opts.failApplyStatus});
      const applied = mockApplyBody();
      if (body?.edited_overrides && typeof body.edited_overrides === "object") {
        const ed = body.edited_overrides as Dict;
        const snapObj = applied.snapshot as Dict;
        const params = {...(snapObj.parameters as Dict)};
        Object.assign(params, ed);
        applied.snapshot = {...snapObj, parameters: params};
        applied.plan = applied.snapshot;
      }
      return Response.json(applied);
    }
    if (url.endsWith("/studio/plan-preflight")) {
      return Response.json(mockPreflightBody(opts.preflightSnapshot ?? NEW_SNAP));
    }
    if (url.endsWith("/studio/templates")) {
      return Response.json({scope: "STUDIO_TEMPLATES", templates: [], catalog_digest: sha("cat"), runnable: false, training_authorized: false});
    }
    return Response.json({detail: MOCK_BANNER + " unhandled mock route " + method + " " + url}, {status: 500});
  }) as typeof fetch;
  return {fetcher, calls};
}

type TreeEl = {type: unknown; props: Record<string, any>};
function collect(node: unknown, out: TreeEl[] = []): TreeEl[] {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { for (const child of node) collect(child, out); return out; }
  const el = node as TreeEl;
  if (el.props && typeof el.props === "object") {
    out.push(el);
    collect(el.props.children, out);
  }
  return out;
}
function byAria(tree: unknown, label: string): TreeEl {
  const el = collect(tree).find(e => e.props["aria-label"] === label);
  assert.ok(el, `element aria-label="${label}" must exist`);
  return el!;
}

function harness(tools: AdviceTools, onApplied?: (a: ReturnType<typeof mockApplyBody>) => void) {
  let state: ParameterAdviceState = {...parameterAdviceInitialState(PROJECT), conditionsText: JSON.stringify(CONDITIONS)};
  const dispatch = (a: ParameterAdviceAction) => { state = parameterAdviceReducer(state, a); };
  const controller = createParameterAdviceController({
    project: PROJECT, tools, getState: () => state, dispatch,
    getProposal: () => ({templateId: state.templateId}),
    ...(onApplied ? {onApplied: onApplied as never} : {}),
  });
  return {
    get state() { return state; },
    controller,
    view() {
      return ParameterAdviceView({state, actions: controller as unknown as ParameterAdviceActions, proposalDigest: ORIG_SNAP}) as ReactElement;
    },
    html() {
      return renderToStaticMarkup(<ParameterAdviceView state={state} actions={controller as unknown as ParameterAdviceActions} proposalDigest={ORIG_SNAP}/>);
    },
  };
}

test("[MOCKED RESPONSE] cold-start SSR and StudioConfigPanel/ToolWorkspace mounting are non-executing and do not auto-fetch advice", () => {
  const svc = makeMockFetcher();
  const client = toolClient(svc.fetcher);
  const html = renderToStaticMarkup(<ParameterAdvicePanel project={PROJECT} tools={client}/>);
  assert.match(html, /有依据的参数建议（T06B）/);
  assert.match(html, /绝不接受客户端回执/);
  assert.equal(svc.calls.length, 0, "SSR cold start makes zero network/advice calls");
  const st = parameterAdviceInitialState(PROJECT);
  assert.equal(st.accepted, false);
  assert.deepEqual(st.selectedIds, []);
  assert.equal(st.applied, null);
  const parsed = JSON.parse(defaultAdviceConditionsJson()) as Dict;
  for (const k of ["model", "directions", "backend", "data_distribution", "budget"]) assert.ok(k in parsed);

  const cfgHtml = renderToStaticMarkup(<StudioConfigPanel project={PROJECT} tools={client}/>);
  assert.match(cfgHtml, /Studio 配置面板 · 模板解析与计划预检/);
  assert.match(cfgHtml, /有依据的参数建议（T06B）/);

  const g = globalThis as Record<string, unknown>;
  const prevSession = g.sessionStorage;
  g.sessionStorage = {getItem: () => null, setItem: () => {}, removeItem: () => {}};
  try {
    const factory = {} as Parameters<typeof ToolWorkspace>[0]["factory"];
    const recipes = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="recipes" client={client} factory={factory}/>);
    assert.match(recipes, /有依据的参数建议（T06B）/);
    const other = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="generation" client={client} factory={factory}/>);
    assert.doesNotMatch(other, /有依据的参数建议（T06B）/);
  } finally {
    if (prevSession === undefined) delete g.sessionStorage; else g.sessionStorage = prevSession;
  }
});

test("[MOCKED RESPONSE] UNKNOWN advice preserves preset, shows DF13 risk/counterexamples, and cannot be accepted/applied", async () => {
  const svc = makeMockFetcher({adviceState: "UNKNOWN"});
  const client = toolClient(svc.fetcher);
  const h = harness(client);
  assert.equal(await h.controller.requestAdvice(), true);
  assert.equal(h.state.advice?.state, "UNKNOWN");
  assert.equal(h.state.advice?.keep_preset, true);
  assert.equal(h.state.accepted, false);
  assert.deepEqual(h.state.selectedIds, []);

  const tree = h.view();
  assert.equal(byAria(tree, "我明确接受所选建议").props.disabled, true);
  assert.equal(byAria(tree, "应用所选参数建议").props.disabled, true);
  assert.equal(await h.controller.applySelected(), false);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/parameter-advice/apply")).length, 0,
    MOCK_BANNER + ": UNKNOWN advice must never trigger apply HTTP calls");

  const html = h.html();
  assert.match(html, /state=UNKNOWN/);
  assert.match(html, /keep_preset=true/);
  assert.match(html, /NO_COMPARABLE_LOCAL_POSITIVE/);
  assert.match(html, /DF13 负例/);
  assert.match(html, /numeric_suggestion_allowed=false/);
  assert.match(html, /0\.0001/);
  assert.match(html, /training_authorized=false/);
});

test("[MOCKED RESPONSE] local-positive suggestions render sources, sample counts, counterexamples and uncertainty without auto-applying", async () => {
  const svc = makeMockFetcher();
  const client = toolClient(svc.fetcher);
  const h = harness(client);
  await h.controller.requestAdvice();
  assert.equal(h.state.advice?.suggestions.length, 3);
  assert.deepEqual(h.state.selectedIds, [], "suggestions are never auto-selected");
  assert.equal(h.state.accepted, false);
  assert.equal(svc.calls.filter(c => c.url.includes("/apply")).length, 0, "advice never auto-applies");

  const tree = h.view();
  assert.equal(byAria(tree, "应用所选参数建议").props.disabled, true);
  const lrInput = byAria(tree, "建议值 learning_rate");
  assert.equal(lrInput.props.value, 0.0002, "editable suggestion InputNumber shows advisor value");

  const html = h.html();
  assert.match(html, /mock-run-a/);
  assert.match(html, /mock-run-b/);
  assert.match(html, /verified_source=true/);
  assert.match(html, /样本数 2/);
  assert.match(html, /不确定性 MEDIUM/);
  assert.match(html, /MOCK_SINGLE_SEED_RISK_REASON/);
  assert.match(html, /MOCK DF13 matched-arm negative lesson/);
  assert.match(html, new RegExp(LR_SID));
});

test("[MOCKED RESPONSE] apply requires selection + explicit acceptance, resets on edit, returns NEW snapshot and never reuses old preflight", async () => {
  const svc = makeMockFetcher();
  const client = toolClient(svc.fetcher);
  let notified = 0;
  const h = harness(client, () => { notified += 1; });
  const proposalBefore = JSON.stringify(mockProposalSnapshot());
  await h.controller.requestAdvice();
  const adviceBefore = h.state.advice!;

  assert.equal(await h.controller.applySelected(), false, "no selection -> no apply");
  h.controller.toggleSuggestion(LR_SID, true);
  assert.equal(h.state.accepted, false);
  assert.equal(byAria(h.view(), "应用所选参数建议").props.disabled, true);
  assert.equal(await h.controller.applySelected(), false, "selection without explicit acceptance -> no apply");

  h.controller.setAccepted(true);
  assert.equal(h.state.accepted, true);
  // Editing a value after checking acceptance revokes acceptance (must explicitly accept exact values).
  h.controller.editValue("learning_rate", 0.00025);
  assert.equal(h.state.accepted, false);
  assert.equal(await h.controller.applySelected(), false);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/parameter-advice/apply")).length, 0);

  h.controller.setAccepted(true);
  assert.equal(byAria(h.view(), "应用所选参数建议").props.disabled, false);
  assert.equal(await h.controller.applySelected(), true);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/parameter-advice/apply")).length, 1);
  assert.equal(notified, 1, "parent notification fired once with applied new snapshot");

  const applyCall = svc.calls.find(c => c.url.endsWith("/parameter-advice/apply"))!;
  assert.equal(applyCall.url, `/api/v1/projects/${PROJECT}/studio/parameter-advice/apply`);
  assert.equal(applyCall.method, "POST");
  assert.deepEqual(applyCall.body?.accepted, true);
  assert.deepEqual(applyCall.body?.suggestion_ids, [LR_SID]);
  assert.deepEqual(applyCall.body?.edited_overrides, {learning_rate: 0.00025});
  assert.equal(applyCall.body?.advice_digest, adviceBefore.advice_digest);
  assert.ok(applyCall.body?.advice_context);
  for (const forbidden of ["trusted_receipts", "structured_records", "allow_synthetic_fixtures", "training_authorized", "runnable", "auto_execute"]) {
    assert.ok(!(forbidden in applyCall.body!), `apply body must not carry ${forbidden}`);
  }

  assert.equal(h.state.applied?.snapshot_digest, NEW_SNAP);
  assert.notEqual(h.state.applied?.snapshot_digest, ORIG_SNAP);
  assert.equal(h.state.applied?.previous_snapshot_digest, ORIG_SNAP);
  assert.equal(h.state.preflightResult, null, "prior preflight is not reused after apply");
  assert.equal(h.state.accepted, false, "acceptance resets after apply to prevent accidental double-apply");
  assert.equal(JSON.stringify(mockProposalSnapshot()), proposalBefore, "original proposal snapshot unchanged");
  assert.equal(JSON.stringify(h.state.advice?.proposal_snapshot), JSON.stringify(mockProposalSnapshot()), "advice-bound proposal snapshot unchanged");

  const html = h.html();
  assert.match(html, new RegExp(NEW_SNAP));
  assert.match(html, /prior_preflight_invalidated=true/);
  assert.match(html, /original_proposal_preserved=true/);
  assert.match(html, /尚未完成新快照的全新预检/);
  assert.match(html, /fresh_preflight_required=true/);
  assert.doesNotMatch(html, new RegExp("mock-preflight-for-" + NEW_SNAP));
});

test("[MOCKED RESPONSE] fresh preflight targets ONLY the new snapshot and rejects stale snapshot preflight", async () => {
  const svc = makeMockFetcher();
  const client = toolClient(svc.fetcher);
  const h = harness(client);
  await h.controller.requestAdvice();
  h.controller.toggleSuggestion(LR_SID, true);
  h.controller.setAccepted(true);
  assert.equal(await h.controller.applySelected(), true);

  assert.equal(await h.controller.preflightApplied(), true);
  const pfCalls = svc.calls.filter(c => c.url.endsWith("/studio/plan-preflight"));
  assert.equal(pfCalls.length, 1);
  assert.equal(pfCalls[0].body?.expected_snapshot_digest, NEW_SNAP);
  assert.notEqual(pfCalls[0].body?.expected_snapshot_digest, ORIG_SNAP);
  assert.equal((pfCalls[0].body?.overrides as Dict).learning_rate, 0.00025);
  assert.equal(h.state.preflightResult?.snapshot_digest, NEW_SNAP);
  assert.equal(h.state.preflightResult?.training_authorized, false);
  const html = h.html();
  assert.match(html, new RegExp(sha("mock-preflight-for-" + NEW_SNAP)));
  assert.match(html, /PLANNABLE ≠ 可运行/);
  assert.equal(svc.calls.some(c => c.url.endsWith("/runs") || c.url.includes("/engineering-fixture")), false,
    "advice/apply/preflight flow never calls any run execution endpoint");

  // Stale preflight for OLD snapshot is refused and never shown as new-plan preflight.
  const staleSvc = makeMockFetcher({preflightSnapshot: ORIG_SNAP});
  const hStale = harness(toolClient(staleSvc.fetcher));
  await hStale.controller.requestAdvice();
  hStale.controller.toggleSuggestion(LR_SID, true);
  hStale.controller.setAccepted(true);
  assert.equal(await hStale.controller.applySelected(), true);
  assert.equal(await hStale.controller.preflightApplied(), false);
  assert.equal(hStale.state.preflightResult, null);
  assert.match(hStale.state.error ?? "", /快照摘要或安全状态不符|快照摘要已过期/);
});

test("[MOCKED RESPONSE] strict client parsers reject forged authority, non-new snapshots, client receipts and cross-project data", async () => {
  for (const patch of [
    {runnable: true}, {training_authorized: true}, {auto_executed: true}, {auto_apply: true},
    {client_trusted_receipts_accepted: true}, {proposal_mutated: true},
  ]) {
    assert.throws(() => parseStudioParameterAdvice({...mockAdviceBody(), ...patch}, PROJECT), /安全范围|自动|保留|建议|无效/);
  }
  const unknownWithSugs = {...mockAdviceBody("UNKNOWN"), suggestions: mockAdviceBody("SUGGESTED").suggestions, keep_preset: true};
  assert.throws(() => parseStudioParameterAdvice(unknownWithSugs, PROJECT));
  const externalSource = mockAdviceBody("SUGGESTED");
  (externalSource.suggestions as Dict[])[0] = {
    ...(externalSource.suggestions as Dict[])[0], source: {origin: "EXTERNAL"},
  };
  assert.throws(() => parseStudioParameterAdvice(externalSource, PROJECT));
  assert.throws(() => parseStudioParameterAdvice({...mockAdviceBody(), project_id: "other-project"}, PROJECT));

  for (const patch of [
    {applied: false}, {accepted_by_user: false}, {original_proposal_preserved: false},
    {prior_preflight_reused: true}, {auto_executed: true}, {training_authorized: true},
    {snapshot_digest: ORIG_SNAP, new_snapshot_digest: ORIG_SNAP},
  ]) {
    assert.throws(() => parseStudioParameterApply({...mockApplyBody(), ...patch}, PROJECT));
  }

  // toolClient pre-network guards: forbidden fields or accepted=false never touch fetcher.
  let networkCalls = 0;
  const counting = toolClient((async () => { networkCalls += 1; return Response.json({}); }) as typeof fetch);
  await assert.rejects(() => counting.studioParameterAdvice(PROJECT, {trusted_receipts: []} as never), /禁止携带/);
  await assert.rejects(() => counting.studioParameterAdvice(PROJECT, {structured_records: []} as never), /禁止携带/);
  await assert.rejects(() => counting.studioApplyParameterSuggestion(PROJECT, {accepted: false}), /accepted=true/);
  await assert.rejects(() => counting.studioApplyParameterSuggestion(PROJECT, {accepted: true, training_authorized: true} as never), /权限标志/);
  assert.equal(networkCalls, 0);

  // Server HTTP 409 stale advice rejection is surfaced and keeps no applied snapshot.
  const failing = makeMockFetcher({failApplyStatus: 409});
  const hFail = harness(toolClient(failing.fetcher));
  await hFail.controller.requestAdvice();
  hFail.controller.toggleSuggestion(LR_SID, true);
  hFail.controller.setAccepted(true);
  assert.equal(await hFail.controller.applySelected(), false);
  assert.equal(hFail.state.applied, null);
  assert.match(hFail.state.error ?? "", /409/);
  assert.ok(hFail.state.error);
});

test("[MOCKED RESPONSE] editing conditions or selection invalidates prior acceptance and apply never reuses edited-away proposal", async () => {
  const svc = makeMockFetcher();
  const client = toolClient(svc.fetcher);
  const h = harness(client);
  await h.controller.requestAdvice();
  h.controller.toggleSuggestion(LR_SID, true);
  h.controller.toggleSuggestion(RANK_SID, true);
  h.controller.setAccepted(true);
  assert.deepEqual(h.state.selectedIds.slice().sort(), [LR_SID, RANK_SID].sort());

  // Unchecking one selection clears acceptance immediately.
  h.controller.toggleSuggestion(RANK_SID, false);
  assert.equal(h.state.accepted, false);

  h.controller.setAccepted(true);
  assert.equal(await h.controller.applySelected(), true);
  assert.equal(byAria(h.view(), "对新快照运行全新预检").props.disabled, false);

  // Changing conditions afterwards clears advice/applied and requires re-fetching advice.
  h.controller.editContext({conditionsText: JSON.stringify({...CONDITIONS, directions: ["zh-my"]})});
  assert.equal(h.state.advice, null);
  assert.equal(h.state.applied, null);
  assert.equal(h.state.preflightResult, null);
  assert.equal(h.state.accepted, false);
  assert.equal(collect(h.view()).some(e => e.props["aria-label"] === "应用所选参数建议"), false);
});
