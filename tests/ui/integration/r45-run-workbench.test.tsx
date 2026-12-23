/**
 * R4.5 T05B run workbench component + strict client tests.
 *
 * IMPORTANT: EVERY response in this file is an explicitly labeled MOCKED RESPONSE
 * (MOCKED RESPONSE — 明确标注的模拟响应，非真实服务/浏览器/GPU 证据).
 * Tests exercise the real RunWorkbenchView / reducer / controller and real
 * toolClient HTTP contract validation against mock fetchers. Real API/native
 * runs are covered by tests/api/test_r45_workbench_api.py, and real-browser
 * production-build acceptance by tests/ui/integration/r45_t05b_browser_smoke.mjs.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import type {ReactElement} from "react";
import {createRequire} from "node:module";
import {
  toolClient,parseProjectRun,parseRunComparison,parseRunArchive,parseArtifactReload,parseRunPlanPreflight,parseWorkspace,
} from "../../../apps/web/src/api.ts";
import type {ProjectRun,RunComparison,RunPlanPreflight,ToolClient} from "../../../apps/web/src/api.ts";
import {
  RunWorkbenchPanel,RunWorkbenchView,runWorkbenchInitialState,runWorkbenchReducer,createRunWorkbenchController,
  runSubmitGate,freshPlannablePreflight,archiveGate,reloadGate,buildRunPreflightParts,RUN_BUTTONS,
  type RunWorkbenchState,type RunWorkbenchAction,type RunWorkbenchActions,type RunWorkbenchTools,
} from "../../../apps/web/src/RunWorkbench.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const MOCK_BANNER = "MOCKED RESPONSE — 明确标注的模拟响应，非真实服务/浏览器/GPU 证据";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const PROJECT = "proj-t05b";
const RUN_ID = "a".repeat(32);
const PLAN_DIGEST = sha("plan-1");
const PLAN_DIGEST_2 = sha("plan-2");
const PF_DIGEST = sha("pf-1");
const ART_DIGEST = sha("artifact-teacher");
const REF_ART_DIGEST = sha("artifact-reference");
const ASSET_ID = sha("asset-1");
const BASE_ASSET_ID = sha("asset-base");

type Dict = Record<string, unknown>;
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
  assert.ok(el, `element aria-label="${label}" must exist in RunWorkbenchView`);
  return el!;
}
function byTextAction(tree: unknown, label: string): TreeEl {
  const el = collect(tree).find(e => e.props.children === label && (typeof e.props.onClick === "function" || e.props.disabled !== undefined));
  assert.ok(el, `action element "${label}" must exist in RunWorkbenchView`);
  return el!;
}
function byTestId(tree: unknown, id: string): TreeEl {
  const el = collect(tree).find(e => e.props["data-testid"] === id);
  assert.ok(el, `element data-testid="${id}" must exist`);
  return el!;
}
function hasTestId(tree: unknown, id: string): boolean {
  return collect(tree).some(e => e.props["data-testid"] === id);
}

function mockArm(arm: "teacher" | "reference", over: Dict = {}): Dict {
  const committed = over.committed ?? true;
  return {
    arm, stage_id: arm === "teacher" ? "teacher_sft" : "reference_sft", committed,
    stage_verified: committed, export_path: `/srv/runs/${RUN_ID}/attempts/1/${arm}/export`,
    artifact_digest: arm === "teacher" ? ART_DIGEST : REF_ART_DIGEST,
    export_verified: committed, verified: committed,
    step: committed ? 2 : null, supervised_tokens: committed ? 40 : null, actual_tokens: committed ? 40 : null,
    updates: committed ? 2 : null, spec_identity: sha("spec-" + arm), checkpoint_digest: sha("ck-" + arm),
    reload_digest: null, export_receipt: null, scientific_adoption: "NOT_DETERMINED", ...over,
  };
}

function mockDirection(state: "EVALUATED" | "UNEVALUATED" = "UNEVALUATED", dc: number | null = null, over: Dict = {}): Dict {
  return {
    direction: "zh-my", state, n: state === "EVALUATED" ? 2 : null,
    delta_corpus_chrfpp: state === "EVALUATED" ? dc : null,
    delta_sentence_chrfpp: state === "EVALUATED" ? dc : null,
    delta_completion: state === "EVALUATED" ? 0 : null,
    reference_chrfpp: 10, candidate_chrfpp: state === "EVALUATED" ? 10 + (dc ?? 0) : null,
    candidate_severe_rate: 0, reference_severe_rate: 0,
    candidate_semantic_status: state === "EVALUATED" ? (dc !== null && dc <= 0 ? "DEGRADED" : "PENDING_REVIEW") : null,
    reference_semantic_status: state === "EVALUATED" ? "REVIEWED" : null,
    sentence_positive_corpus_negative: false,
    reasons: state === "EVALUATED" ? [] : ["DIRECTION_NOT_EVALUATED_IN_VERIFIED_RECEIPTS"], ...over,
  };
}

function mockComparison(over: Dict = {}): RunComparison {
  const base = {
    scope: "PROJECT_RUN_COMPARISON", project_id: PROJECT, run_id: RUN_ID, kind: "fixture",
    run_state: "QUEUED", run_scope: "engineering_fixture", scope_label: "engineering_fixture", namespace: "engineering_fixture",
    candidate_only: true, runnable: false, training_authorized: false, application_runnable: false,
    training_status: "QUEUED", quality_status: "UNEVALUATED", evaluation_status: "UNEVALUATED",
    adoption_status: "NOT_DETERMINED", adoption_decision: null, artifact_status: "NOT_COMMITTED",
    stage_files_verified: true, native_terminal_verified: false, native_terminal_digest: null, verified: false,
    comparable: null, reasons: [], directions: {"zh-my": mockDirection("UNEVALUATED"), "my-zh": mockDirection("UNEVALUATED")},
    evaluated_directions: [], missing_directions: ["zh-my", "my-zh"], two_direction_complete: false,
    retention: {state: "UNEVALUATED"}, sealed_independent_eval_read: false,
    comparison_source: null, comparison_receipt_digest: null, ledger_sha256: null,
    reference: mockArm("reference", {committed: false, verified: false, export_verified: false, stage_verified: false}),
    candidate: mockArm("teacher", {committed: false, verified: false, export_verified: false, stage_verified: false}),
    arms: {
      reference: mockArm("reference", {committed: false, verified: false, export_verified: false, stage_verified: false}),
      teacher: mockArm("teacher", {committed: false, verified: false, export_verified: false, stage_verified: false}),
    },
    export_stage: {committed: false, verified: false},
    digests: {
      parent_model_digest: sha("base-model"), config_digest: sha("cfg"), recipe_digest: sha("recipe"),
      dataset_digest: sha("fit"), plan_digest: PLAN_DIGEST, expected_plan_digest: PLAN_DIGEST,
      preflight_digest: PF_DIGEST, native_terminal_digest: null,
      artifact_digests: {reference: REF_ART_DIGEST, teacher: ART_DIGEST},
    },
    logs: {worker_stdout: [], worker_stderr: [], native_terminals: []}, archives: [],
    base_replaced: false, replaces_base: false, selected_model_qualified: false, scientific_adoption: "NOT_DETERMINED",
  } as Dict;
  const merged = {...base, ...over};
  const rawDirs = (over.directions as Dict | undefined) ?? (base.directions as Dict);
  const normDirs: Dict = {};
  for (const [k, v] of Object.entries(rawDirs)) normDirs[k] = {...(v as Dict), direction: k};
  merged.directions = normDirs;
  if (over.arms === undefined) {
    const ref = (over.reference as Dict) ?? (merged.arms as Dict).reference as Dict;
    const t = (over.candidate as Dict) ?? (merged.arms as Dict).teacher as Dict;
    merged.reference = ref; merged.candidate = t;
    merged.arms = {reference: ref, teacher: t};
  }
  return parseRunComparison(merged, {projectId: PROJECT, runId: RUN_ID});
}

function mockRun(state = "QUEUED", comp?: RunComparison, over: Dict = {}): ProjectRun {
  const c = comp ?? mockComparison({
    run_state: state, training_status: state, native_terminal_digest: state === "COMPLETE" ? sha("nt") : null,
  });
  return parseProjectRun({
    id: RUN_ID, run_id: RUN_ID, plan_id: PLAN_DIGEST, project_id: PROJECT,
    request_key: "req-key-1", state, detail: "", stages: [], events: [], terminal: ["COMPLETE", "FAILED", "CANCELLED"].includes(state),
    recovery_required: state === "INTERRUPTED" || state === "RECOVERY_REQUIRED", cancel_requested: false,
    expected_plan_digest: PLAN_DIGEST, preflight_digest: PF_DIGEST, summary_digest: sha("summary"),
    completed: 0, total: 11, next: "baseline", step: null, supervised_tokens: null,
    kind: "fixture", scope: "engineering_fixture", candidate_only: true, runnable: false, training_authorized: false,
    application_runnable: false, training_status: state, quality_status: c.quality_status,
    evaluation_status: c.evaluation_status, adoption_status: c.adoption_status, artifact_status: c.artifact_status,
    base_replaced: false, selected_model_qualified: false, scientific_adoption: "NOT_DETERMINED",
    resume_available: state === "INTERRUPTED", retry_available: state === "FAILED" || state === "CANCELLED",
    cancel_available: state === "QUEUED" || state === "RUNNING",
    digests: c.digests, archives: [], comparison: c, ...over,
  }, {projectId: PROJECT, runId: RUN_ID});
}

function mockPreflight(over: Dict = {}): RunPlanPreflight {
  return parseRunPlanPreflight({
    scope: "STUDIO_PLAN_PREFLIGHT", run_kind: "fixture", state: "PLANNABLE", plannable: true,
    plan_digest: PLAN_DIGEST, preflight_digest: PF_DIGEST, project_id: PROJECT,
    plan_summary: {parameters: {rank: 4, learning_rate: 0.0001, max_steps: 2}},
    fields: {plan: {field: "plan", state: "PASS", reasons: []}}, field_errors: [],
    environment: {source: "LIVE_OBSERVED", environment_digest: sha("env")}, resources: {}, bindings: {plan_digest: PLAN_DIGEST},
    candidate_only: true, confirmation_required: true, runnable: false, verified_runnable: false,
    training_authorized: false, run_authorized: false, execution_authorized: false, reasons: [], ...over,
  }, {kind: "fixture", overrides: {rank: 4}}, PROJECT);
}

function mockArchiveRecord(over: Dict = {}): Dict {
  return {
    scope: "RUN_ARTIFACT_ARCHIVE", version: "r45-t05b-run-archive-v1", project_id: PROJECT, run_id: RUN_ID,
    kind: "fixture", arm: "teacher", stage_id: "teacher_sft",
    asset_id: ASSET_ID, base_asset_id: BASE_ASSET_ID, artifact_digest: ART_DIGEST, base_artifact_digest: sha("base-art"),
    root: "/srv/assets", path: "/srv/assets/run-exports/x/adapter", export_path: "/srv/assets/run-exports/x/adapter",
    base_path: "/srv/assets/run-exports/x/base", base_source_mode: "MATERIALIZED_FIXTURE_BASE_COPY",
    parent_model_digest: sha("base-model"), tokenizer_digest: sha("tok"), recipe_digest: sha("recipe"),
    dataset_digest: sha("fit"), evaluation_digest: sha("cmp"), training_status: "COMPLETE",
    quality_status: "NEGATIVE", evaluation_status: "EVALUATED", comparable: true, artifact_status: "VERIFIED",
    run_state_at_archive: "COMPLETE", adoption_status: "ARCHIVED_NEGATIVE",
    adoption_decision: "ARCHIVE_ONLY_NO_BASE_REPLACEMENT", base_replaced: false, replaces_base: false,
    base_model_unchanged: true, candidate_only: true, run_scope: "engineering_fixture", scope_label: "engineering_fixture",
    namespace: "engineering_fixture", expected_plan_digest: PLAN_DIGEST, plan_digest: PLAN_DIGEST,
    preflight_digest: PF_DIGEST, summary_digest: sha("summary"), native_terminal_digest: sha("nt"),
    note: null, confirmed_by_user: true, runnable: false, training_authorized: false, application_runnable: false,
    selected_model_qualified: false, scientific_adoption: "NOT_DETERMINED", created_at: 1000.0,
    archive_receipt_digest: sha("archive-receipt"), ...over,
  };
}

function mockReload(over: Dict = {}): Dict {
  return {
    scope: "ARTIFACT_RELOAD_PROBE", project_id: PROJECT, root: "/srv/assets", mode: "new_process",
    process_isolated: true, server_pid: 1000, child_pid: 2001, exit_code: 0, availability: "LOCAL_BYTES_VERIFIED",
    asset_id: ASSET_ID, artifact_digest: ART_DIGEST, receipt_digest: sha("reload-receipt"),
    receipt: {
      scope: "ARTIFACT_NATIVE_RELOAD", asset_id: ASSET_ID, artifact_digest: ART_DIGEST, format: "PEFT_ADAPTER",
      finite: true, logits_shape: [1, 1, 9], selected_model_qualified: false, receipt_digest: sha("reload-receipt"),
    },
    selected_model_qualified: false, base_replaced: false, replaces_base: false, scientific_adoption: "NOT_DETERMINED",
    runnable: false, training_authorized: false, ...over,
  };
}

function mockTemplatesBody(): Dict {
  return {scope: "STUDIO_TEMPLATES", catalog_digest: sha("catalog"), runnable: false, training_authorized: false,
    templates: [
      {template_id: "teacher-assisted-lora", version: "1.1.0", title: "教师辅助 LoRA", runnable: false, training_authorized: false},
    ]};
}

interface MockServiceOpts {
  onPreflight?: (body: Dict) => Dict | undefined;
  onSubmit?: (body: Dict) => Dict;
  onArchive?: (body: Dict) => Response;
  onReload?: (body: Dict) => Response;
  onRunStatus?: () => Dict;
}

function makeMockService(opts: MockServiceOpts = {}) {
  const calls: {method: string; url: string; body?: Dict}[] = [];
  let runs: ProjectRun[] = [];
  let preflightCount = 0;
  let submitCount = 0;
  const fetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({method, url, body});
    const reply = (r: Dict, status = 200) => Response.json(r, {status});
    if (url.endsWith("/studio/templates") && method === "GET") return reply(mockTemplatesBody());
    if (url.endsWith("/runs/plan-preflight") && method === "POST") {
      preflightCount++;
      const custom = opts.onPreflight?.(body);
      if (custom) return reply(custom);
      const isPlan2 = body.overrides?.rank === 5;
      const pd = isPlan2 ? PLAN_DIGEST_2 : PLAN_DIGEST;
      return reply(mockPreflight({
        plan_digest: pd, preflight_digest: sha("pf-" + preflightCount),
        plan_summary: {parameters: {...body.overrides}},
      }));
    }
    if (/\/runs$/.test(url) && method === "GET") return reply(runs);
    if (/\/runs$/.test(url) && method === "POST") {
      submitCount++;
      const custom = opts.onSubmit?.(body!);
      const row = custom ?? mockRun("QUEUED", undefined, {
        id: RUN_ID, run_id: RUN_ID, expected_plan_digest: body!.expected_plan_digest,
        request_key: body!.request_key, preflight_digest: body!.expected_preflight_digest,
        replayed: submitCount > 1,
      });
      runs = [row as ProjectRun];
      return reply(row);
    }
    const m = url.match(/\/runs\/([a-f0-9]{32})(\/comparison|\/archive|\/archives|\/cancel|\/resume|\/retry)?$/);
    if (m) {
      const [, id, sub] = m;
      if (!sub || sub === "") {
        if (opts.onRunStatus) return reply(opts.onRunStatus());
        const found = runs.find(r => r.id === id) ?? mockRun("QUEUED");
        return reply(found);
      }
      if (sub === "/comparison") {
        const r = runs.find(x => x.id === id);
        return reply(r?.comparison ?? mockComparison());
      }
      if (sub === "/archive" && method === "POST") {
        if (opts.onArchive) return opts.onArchive(body!);
        return reply(mockArchiveRecord({...body, artifact_digest: body!.expected_artifact_digest}));
      }
      if (sub === "/archives") {
        return reply({scope: "PROJECT_RUN_ARCHIVES", project_id: PROJECT, run_id: id, records: [], count: 0, base_replaced: false, runnable: false, training_authorized: false});
      }
      if (sub === "/cancel" && method === "POST") {
        const base = runs.find(x => x.id === id) ?? mockRun("RUNNING");
        const updated = {...base, state: "CANCELLED", training_status: "CANCELLED", terminal: true, cancel_requested: true};
        runs = [updated as ProjectRun];
        return reply(updated);
      }
      if ((sub === "/resume" || sub === "/retry") && method === "POST") {
        const base = runs.find(x => x.id === id) ?? mockRun("INTERRUPTED");
        if (body.expected_plan_digest !== base.expected_plan_digest)
          return reply({detail: "expected plan digest mismatch"}, 400);
        const updated = {...base, state: "QUEUED", training_status: "QUEUED", terminal: false, cancel_requested: false};
        runs = [updated as ProjectRun];
        return reply(updated);
      }
    }
    if (url.endsWith("/studio/assets/reload") && method === "POST") {
      if (opts.onReload) return opts.onReload(body!);
      return reply(mockReload({asset_id: body!.asset_id, artifact_digest: body!.expected_artifact_digest ?? ART_DIGEST,
        receipt: {...(mockReload().receipt as Dict), asset_id: body!.asset_id}}));
    }
    if (url.endsWith("/selection/evaluate")) {
      return reply({
        assessment_digest: sha("assessment"), namespace: "engineering_fixture", state: "PAIR_CONFIRMATION_REQUIRED",
        fixture_only: true, training_authorized: false, max_new_tokens: body?.max_new_tokens ?? 4,
        candidates_status: [], pairs: [{teacher: "t".repeat(64), student: "s".repeat(64), state: "CANDIDATE"}], evidence: {},
      });
    }
    if (url.endsWith("/selection/confirm")) {
      return reply({selection_id: sha("selection"), assessment_digest: body.assessment_digest, namespace: "engineering_fixture", application_runnable: false, receipt: {}});
    }
    throw new Error(MOCK_BANNER + " unhandled route: " + method + " " + url);
  }) as typeof fetch;
  return {fetcher, calls};
}

function makeHarness(tools: RunWorkbenchTools, initial?: Partial<RunWorkbenchState>) {
  let state: RunWorkbenchState = {...runWorkbenchInitialState(PROJECT), ...(initial ?? {})};
  const stateRef = {current: state};
  const dispatch = (a: RunWorkbenchAction) => { stateRef.current = runWorkbenchReducer(stateRef.current, a); };
  const controller = createRunWorkbenchController({
    project: PROJECT, tools, getState: () => stateRef.current, dispatch,
    makeKey: (() => { let n = 0; return () => "mock-request-key-" + (++n); })(), sessionStorage: null,
  });
  return {
    get state() { return stateRef.current; },
    controller, dispatch,
    view(actions: RunWorkbenchActions = controller): ReactElement {
      return RunWorkbenchView({state: stateRef.current, actions, disabled: false});
    },
    html(): string { return renderToStaticMarkup(<RunWorkbenchView state={stateRef.current} actions={controller}/>); },
  };
}

// =============================================================================
// All tests below use explicitly labeled MOCKED RESPONSE fixtures.
// =============================================================================

test("[MOCKED RESPONSE] parser contracts reject forged authority, stale summary, fake unevaluated metrics and non-isolated reload", () => {
  assert.equal(parseWorkspace({projects: [], resources: [], capabilities: {runs: "CANDIDATE"}}).capabilities.runs, "CANDIDATE");
  assert.throws(() => parseWorkspace({projects: [], resources: [], capabilities: {runs: "RUNNING"}}), /能力/);

  // Preflight parser: strict LIVE_OBSERVED, run_kind, candidate_only, override echo consistency.
  assert.equal(mockPreflight().state, "PLANNABLE");
  assert.throws(() => parseRunPlanPreflight(mockPreflight({runnable: true}), undefined, PROJECT), /授权/);
  assert.throws(() => parseRunPlanPreflight(mockPreflight({training_authorized: true}), undefined, PROJECT), /授权/);
  assert.throws(() => parseRunPlanPreflight(mockPreflight({candidate_only: false}), undefined, PROJECT), /授权/);
  assert.throws(() => parseRunPlanPreflight(mockPreflight({environment: {source: "CALLER_SNAPSHOT"}}), undefined, PROJECT), /LIVE_OBSERVED/);
  assert.throws(() => parseRunPlanPreflight(mockPreflight({run_kind: "test_worker"}), undefined, PROJECT), /run_kind/);
  // Stale parameter echo (server ignored rank override) rejected.
  assert.throws(() => parseRunPlanPreflight(mockPreflight({plan_summary: {parameters: {rank: 8}}}),
    {kind: "fixture", overrides: {rank: 4}}, PROJECT), /未消费|参数/);

  // ProjectRun parser: stale plan_digest / request_key rejected on submit response.
  const validRun = mockRun("QUEUED");
  assert.throws(() => parseProjectRun(validRun, {projectId: PROJECT, expectedPlanDigest: PLAN_DIGEST_2}), /计划摘要|预期/);
  assert.throws(() => parseProjectRun(validRun, {projectId: "other-project"}), /跨项目/);
  assert.throws(() => parseProjectRun({...validRun, training_authorized: true}, {projectId: PROJECT}), /授权/);
  assert.throws(() => parseProjectRun({...validRun, base_replaced: true}, {projectId: PROJECT}), /候选范围/);
  assert.throws(() => parseProjectRun({...validRun, quality_status: "POSITIVE", evaluation_status: "UNEVALUATED"}, {projectId: PROJECT}), /UNEVALUATED|矛盾/);

  // Comparison parser: unevaluated direction must never carry numbers; INDEPENDENT_EVAL read flag forbidden.
  const badDir = mockComparison();
  const badDirs = {...badDir.directions, "my-zh": {...badDir.directions["my-zh"]!, state: "UNEVALUATED", delta_corpus_chrfpp: 1.5}};
  assert.throws(() => parseRunComparison({...badDir, directions: badDirs}), /未评价方向/);
  assert.throws(() => parseRunComparison({...badDir, sealed_independent_eval_read: true}), /非候选范围/);
  assert.throws(() => parseRunComparison({...badDir, directions: {"zh-my": badDir.directions["zh-my"]}}), /双向/);

  // Archive parser: base replacement or non-archive adoption rejected.
  assert.equal(parseRunArchive(mockArchiveRecord()).adoption_status, "ARCHIVED_NEGATIVE");
  assert.throws(() => parseRunArchive(mockArchiveRecord({base_replaced: true})), /base_replaced/);
  assert.throws(() => parseRunArchive(mockArchiveRecord({adoption_decision: "ADOPTED"})), /base_replaced|候选隔离/);

  // Reload parser: child_pid must be a real distinct process, finite and not qualified.
  assert.equal(parseArtifactReload(mockReload(), {mode: "new_process"}).child_pid, 2001);
  assert.throws(() => parseArtifactReload(mockReload({child_pid: 1000}), {mode: "new_process"}), /子进程 PID/);
  assert.throws(() => parseArtifactReload(mockReload({receipt: {...(mockReload().receipt as Dict), selected_model_qualified: true}})), /重载回执/);
  assert.throws(() => parseArtifactReload(mockReload({receipt: {...(mockReload().receipt as Dict), finite: false}})), /重载回执/);
});

test("[MOCKED RESPONSE] cold start, selection/edit/preflight, PLANNABLE + explicit confirmation gate, stale preflight race and field errors", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = makeHarness(client as RunWorkbenchTools);

  // True cold start SSR: submit disabled, checkbox disabled, no preflight, no API call from View itself.
  const coldHtml = renderToStaticMarkup(<RunWorkbenchPanel project={PROJECT} tools={client as RunWorkbenchTools}/>);
  assert.match(coldHtml, /T05B 候选运行工作台/);
  assert.match(coldHtml, /尚无有效运行预检/);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/runs")).length, 0);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, true);
  assert.equal(byAria(h.view(), "确认提交当前候选运行计划").props.disabled, true);
  assert.equal(freshPlannablePreflight(h.state), false);

  // Submit without preflight/confirmation never calls POST /runs.
  assert.equal(await h.controller.submit(), false);
  assert.equal(svc.calls.filter(c => /\/runs$/.test(c.url) && c.method === "POST").length, 0);

  // Bind selection via real controller calls -> sets selection_id and invalidates any prior preflight.
  await h.controller.assessSelection(4);
  assert.ok(h.state.assessment);
  await h.controller.confirmSelection();
  assert.equal(h.state.selectionId, sha("selection"));

  // Preflight success alone is NOT enough: explicit confirmation after fresh PLANNABLE still required.
  assert.equal(await h.controller.preflight(), true);
  assert.equal(h.state.preflight?.state, "PLANNABLE");
  assert.equal(h.state.confirmed, false, "fresh preflight resets confirmation so user confirms the displayed plan");
  assert.equal(runSubmitGate(h.state).ok, false);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, true);

  // Explicit confirmation opens submit gate; view enables submit button.
  h.controller.setConfirmed(true);
  assert.equal(h.state.confirmed, true);
  assert.equal(runSubmitGate(h.state).ok, true);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, false);

  // Edit preserves value, immediately invalidates preflight AND confirmation, disables run control.
  h.controller.editField("rank", 5);
  assert.equal(h.state.overrides.rank, 5, "user edit value preserved");
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.confirmed, false);
  assert.equal(h.state.requestKey, null);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, true);
  assert.match(h.html(), /旧预检与确认已失效/);

  // Out-of-order / stale preflight response after edit never lands in state.
  let release!: (r: Response) => void;
  const slowFetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/runs/plan-preflight")) {
      return new Promise<Response>(resolve => { release = resolve; });
    }
    return svc.fetcher(input, init);
  }) as typeof fetch;
  const hSlow = makeHarness(toolClient(slowFetcher) as RunWorkbenchTools);
  const pendingPf = hSlow.controller.preflight();
  await new Promise(r => setTimeout(r, 10));
  hSlow.controller.editField("rank", 6);
  const staleBody = mockPreflight({plan_digest: sha("stale-plan"), plan_summary: {parameters: {rank: 4}}});
  release(Response.json(staleBody));
  assert.equal(await pendingPf, false);
  assert.equal(hSlow.state.preflight, null, "stale in-flight preflight response discarded after user edit");
  assert.equal(hSlow.state.overrides.rank, 6, "newer user edit kept");

  // FieldError 400 response points to exact field and preserves user values.
  const fieldSvc = makeMockService({
    onPreflight: () => ({detail: "max_steps out of fixture range", field_errors: [
      {field: "max_steps", reason: "must be 2..4", code: "MAX_STEPS_RANGE", range: {minimum: 2, maximum: 4}, allowed: null},
    ], config_valid: false, runnable: false, training_authorized: false} as unknown as Dict),
  });
  // Note: fieldError response returns HTTP 400 via custom fetcher below.
  const errFetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/runs/plan-preflight")) {
      return Response.json({detail: "max_steps out of fixture range", field_errors: [
        {field: "max_steps", reason: "must be 2..4", code: "MAX_STEPS_RANGE", range: {minimum: 2, maximum: 4}, allowed: null},
      ], config_valid: false, runnable: false, training_authorized: false}, {status: 400});
    }
    return fieldSvc.fetcher(input, init);
  }) as typeof fetch;
  void fieldSvc;
  const hErr = makeHarness(toolClient(errFetcher) as RunWorkbenchTools);
  hErr.controller.editField("max_steps", 99);
  assert.equal(await hErr.controller.preflight(), false);
  assert.equal(hErr.state.overrides.max_steps, 99, "rejected override value preserved for user correction");
  assert.equal(hErr.state.fieldErrors[0]?.field, "max_steps");
  assert.equal(hErr.state.preflight, null);
  assert.equal(byAria(hErr.view(), RUN_BUTTONS.submit).props.disabled, true);
  assert.ok(byTextAction(hErr.view(), RUN_BUTTONS.submit)); // button still rendered for stable queries
});

test("[MOCKED RESPONSE] double-click idempotency, replay same run_id, stale submit summary rejection and request key binding", async () => {
  const svc = makeMockService();
  const h = makeHarness(toolClient(svc.fetcher) as RunWorkbenchTools);
  await h.controller.preflight();
  h.controller.setConfirmed(true);

  // Two rapid concurrent submit() calls (double-click) -> at most ONE POST /runs request, one run_id.
  const [r1, r2] = await Promise.all([h.controller.submit(), h.controller.submit()]);
  assert.equal(r1, true);
  assert.equal(r2, false, "second concurrent click blocked by client inflight guard");
  const submitPosts = svc.calls.filter(c => /\/runs$/.test(c.url) && c.method === "POST");
  assert.equal(submitPosts.length, 1, MOCK_BANNER + ": double-click sends exactly one submit request");
  const firstKey = submitPosts[0]!.body!.request_key;
  assert.equal(firstKey, "mock-request-key-1");
  assert.ok(h.state.runId);
  const rid = h.state.runId;
  assert.equal(h.state.runs.filter(r => r.id === rid).length, 1);

  // Sequential repeat submit for the SAME preflight reuses the fixed request_key -> server replays same run_id.
  assert.equal(await h.controller.submit(), true);
  const submitPostsAfter = svc.calls.filter(c => /\/runs$/.test(c.url) && c.method === "POST");
  assert.equal(submitPostsAfter.length, 2);
  assert.equal(submitPostsAfter[1]!.body!.request_key, firstKey, "same preflight keeps identical request_key");
  assert.equal(h.state.runId, rid);
  assert.equal(h.state.lastSubmitReplayed, true);
  assert.equal(h.state.runs.filter(r => r.id === rid).length, 1);
  assert.match(h.html(), /replayed=true/);

  // Server returns run with a DIFFERENT plan_digest than confirmed preflight -> client parser rejects stale summary.
  const badSvc = makeMockService({
    onSubmit: body => mockRun("QUEUED", undefined, {expected_plan_digest: PLAN_DIGEST_2, request_key: body.request_key}) as unknown as Dict,
  });
  const hBad = makeHarness(toolClient(badSvc.fetcher) as RunWorkbenchTools);
  await hBad.controller.preflight();
  hBad.controller.setConfirmed(true);
  assert.equal(await hBad.controller.submit(), false);
  assert.equal(hBad.state.run, null, "mismatched plan_digest run is never adopted into UI state");
  assert.match(hBad.state.error ?? "", /计划摘要/);
});

test("[MOCKED RESPONSE] three statuses distinct: negative quality, unevaluated DF13-like, corrupt artifact never shows success or enables archive", () => {
  // Negative quality with COMPLETE training.
  const negComp = mockComparison({
    run_state: "COMPLETE", training_status: "COMPLETE", quality_status: "NEGATIVE", evaluation_status: "EVALUATED",
    artifact_status: "VERIFIED", verified: true, native_terminal_verified: true, native_terminal_digest: sha("nt"),
    comparable: true, comparison_source: "FIXTURE_COMPARE_STAGE", comparison_receipt_digest: sha("cmp"),
    reference: mockArm("reference"), candidate: mockArm("teacher"), arms: {reference: mockArm("reference"), teacher: mockArm("teacher")},
    directions: {
      "zh-my": mockDirection("EVALUATED", -2.5, {direction: "zh-my", candidate_semantic_status: "DEGRADED"}),
      "my-zh": mockDirection("EVALUATED", 0.0, {direction: "my-zh", candidate_semantic_status: "DEGRADED"}),
    },
    evaluated_directions: ["my-zh", "zh-my"], missing_directions: [], two_direction_complete: true,
  });
  const negRun = mockRun("COMPLETE", negComp, {quality_status: "NEGATIVE", evaluation_status: "EVALUATED"});
  const hNeg = makeHarness({} as RunWorkbenchTools, {
    runId: RUN_ID, run: negRun, comparison: negComp, archiveRoot: "/srv/assets",
  });
  const negHtml = hNeg.html();
  assert.match(negHtml, /data-testid="training-status">COMPLETE</);
  assert.match(negHtml, /data-testid="quality-status">NEGATIVE</);
  assert.match(negHtml, /data-testid="adoption-status">NOT_DETERMINED</);
  assert.ok(hasTestId(hNeg.view(), "negative-quality-banner"));
  assert.ok(hasTestId(hNeg.view(), "run-verified-banner"), "training+artifact verification banner explicitly says not quality pass");
  assert.match(negHtml, /不代表质量达标或采纳/);
  assert.match(negHtml, /base_replaced=false/);
  assert.ok(byAria(hNeg.view(), "归档资产根目录"));
  assert.equal(archiveGate(hNeg.state).ok, false, "archive still needs explicit checkbox confirmation");
  hNeg.dispatch({type: "edit/archiveConfirmed", value: true});
  assert.equal(archiveGate(hNeg.state).ok, true, "negative-quality verified artifact CAN be archived");

  // Unevaluated DF13-like comparison: quality UNEVALUATED even though training COMPLETE, directions show no numbers.
  const unComp = mockComparison({
    run_state: "COMPLETE", training_status: "COMPLETE", quality_status: "UNEVALUATED", evaluation_status: "UNEVALUATED",
    artifact_status: "VERIFIED", verified: true, native_terminal_verified: true, native_terminal_digest: sha("nt2"),
    kind: "df13", comparison_source: null, reasons: ["DF13_RUN_COMMITS_ARM_TRAINING_AND_RELOAD_ONLY_NO_DEV_COMPARISON"],
    reference: mockArm("reference"), candidate: mockArm("teacher"), arms: {reference: mockArm("reference"), teacher: mockArm("teacher")},
  });
  const hUn = makeHarness({} as RunWorkbenchTools, {
    runId: RUN_ID, run: mockRun("COMPLETE", unComp), comparison: unComp, archiveRoot: "/srv/assets", archiveConfirmed: true,
  });
  const unHtml = hUn.html();
  assert.match(unHtml, /data-testid="training-status">COMPLETE</);
  assert.match(unHtml, /data-testid="quality-status">UNEVALUATED</);
  assert.ok(hasTestId(hUn.view(), "unevaluated-banner"));
  assert.ok(!hasTestId(hUn.view(), "negative-quality-banner"));
  const dirTableHtml = unHtml;
  assert.match(dirTableHtml, /DIRECTION_NOT_EVALUATED_IN_VERIFIED_RECEIPTS/);
  assert.equal(archiveGate(hUn.state).ok, true, "unevaluated verified artifact CAN be archived without base replacement");

  // Corrupt/missing artifact: error banner shown, training verified banner NOT shown, archive disabled even if checkbox true.
  const badComp = mockComparison({
    ...negComp, artifact_status: "MISSING_OR_CHANGED", verified: false, quality_status: "UNEVALUATED", evaluation_status: "UNEVALUATED",
    candidate: mockArm("teacher", {export_verified: false, verified: false}),
    arms: {reference: mockArm("reference"), teacher: mockArm("teacher", {export_verified: false, verified: false})},
    reasons: ["ARM_EXPORT_BYTES_MISSING_OR_CHANGED"],
  });
  const hBad = makeHarness({} as RunWorkbenchTools, {
    runId: RUN_ID, run: mockRun("COMPLETE", badComp), comparison: badComp, archiveRoot: "/srv/assets", archiveConfirmed: true,
  });
  const badHtml = hBad.html();
  assert.ok(hasTestId(hBad.view(), "artifact-error-banner"));
  assert.ok(!hasTestId(hBad.view(), "run-verified-banner"), "corrupt artifact NEVER shows success banner");
  assert.doesNotMatch(badHtml, /data-testid="archive-success-banner"/);
  assert.equal(archiveGate(hBad.state).ok, false);
  assert.equal(byAria(hBad.view(), RUN_BUTTONS.archive).props.disabled, true);
});

test("[MOCKED RESPONSE] cancel/resume/retry controls, archive failure clears success, new-process reload and failure clearing", async () => {
  // Start with an INTERRUPTED run: resume enabled, retry disabled; cancel disabled.
  const intComp = mockComparison({run_state: "INTERRUPTED", training_status: "INTERRUPTED", quality_status: "UNEVALUATED"});
  const intRun = mockRun("INTERRUPTED", intComp, {quality_status: "UNEVALUATED"});
  let currentRow: Dict = intRun as unknown as Dict;
  const baseSvc = makeMockService();
  const fetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (/\/runs\/[a-f0-9]{32}$/.test(url) && method === "GET") return Response.json(currentRow);
    return baseSvc.fetcher(input, init);
  }) as typeof fetch;
  const svcClient = toolClient(fetcher);
  const h = makeHarness(svcClient as RunWorkbenchTools, {runId: RUN_ID, run: intRun, comparison: intComp});
  assert.equal(byAria(h.view(), RUN_BUTTONS.resume).props.disabled, false);
  assert.equal(byAria(h.view(), RUN_BUTTONS.retry).props.disabled, true);
  assert.equal(byAria(h.view(), RUN_BUTTONS.cancel).props.disabled, true);

  await h.controller.resume();
  assert.equal(h.state.run?.state, "QUEUED");
  assert.equal(h.state.pollEnabled, true);
  const resumeCalls = baseSvc.calls.filter(c => c.url.endsWith("/resume"));
  assert.equal(resumeCalls.length, 1);
  assert.equal(resumeCalls[0]!.body?.expected_plan_digest, PLAN_DIGEST);

  // Cancel QUEUED run -> CANCELLED, retry becomes enabled, cancel disabled.
  await h.controller.cancel();
  assert.equal(h.state.run?.state, "CANCELLED");
  assert.equal(byAria(h.view(), RUN_BUTTONS.retry).props.disabled, false);
  assert.equal(byAria(h.view(), RUN_BUTTONS.cancel).props.disabled, true);

  // Archive success then failed archive clears previous success banner.
  const doneComp = mockComparison({
    run_state: "COMPLETE", training_status: "COMPLETE", quality_status: "NEGATIVE", evaluation_status: "EVALUATED",
    missing_directions: [],
    artifact_status: "VERIFIED", verified: true, native_terminal_verified: true,
    reference: mockArm("reference"), candidate: mockArm("teacher"), arms: {reference: mockArm("reference"), teacher: mockArm("teacher")},
  });
  const doneRun = mockRun("COMPLETE", doneComp, {quality_status: "NEGATIVE", evaluation_status: "EVALUATED"});
  currentRow = {...doneRun, adoption_status: "ARCHIVED_NEGATIVE", archives: [mockArchiveRecord()]} as unknown as Dict;

  let archiveShouldFail = false;
  const h2 = makeHarness(svcClient as RunWorkbenchTools, {
    runId: RUN_ID, run: {...doneRun, adoption_status: "ARCHIVED_NEGATIVE" as const}, comparison: doneComp,
    archiveRoot: "/srv/assets", archiveConfirmed: true,
  });
  // Override controller's fetch through a fresh toolClient wrapper that can fail archive on demand.
  const flexFetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/archive") && methodOf(init) === "POST" && archiveShouldFail)
      return Response.json({detail: "selected run artifact is missing or failed byte verification"}, {status: 400});
    return fetcher(input, init);
  }) as typeof fetch;
  const hFlex = makeHarness(toolClient(flexFetcher) as RunWorkbenchTools, {
    runId: RUN_ID, run: doneRun, comparison: doneComp, archiveRoot: "/srv/assets", archiveConfirmed: true,
  });
  void h2;
  assert.equal(await hFlex.controller.archive(), true);
  assert.ok(hFlex.state.archiveResult);
  assert.ok(hasTestId(hFlex.view(), "archive-success-banner"));
  assert.equal(hFlex.state.run?.adoption_status, "ARCHIVED_NEGATIVE", "run status refreshed after archive updates adoption badge");
  assert.equal(hFlex.state.reloadAssetId, ASSET_ID);

  archiveShouldFail = true;
  hFlex.dispatch({type: "edit/archiveConfirmed", value: true});
  assert.equal(await hFlex.controller.archive(), false);
  assert.equal(hFlex.state.archiveResult, null, "failed archive never leaves stale success receipt on screen");
  assert.ok(!hasTestId(hFlex.view(), "archive-success-banner"));
  assert.ok(hasTestId(hFlex.view(), "run-workbench-error"));

  // New-process reload success and subsequent failure clearing.
  assert.equal(await hFlex.controller.reloadProbe(), true);
  assert.ok(hFlex.state.reloadResult);
  assert.ok(hasTestId(hFlex.view(), "reload-success"));
  const reloadCalls = (flexFetcher as unknown as {calls?: unknown[]});
  void reloadCalls;
  const failReloadFetcher: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/studio/assets/reload"))
      return Response.json({detail: "artifact missing or changed"}, {status: 400});
    return flexFetcher(input, init);
  }) as typeof fetch;
  const hR = makeHarness(toolClient(failReloadFetcher) as RunWorkbenchTools, {
    ...hFlex.state, reloadAssetId: ASSET_ID, archiveRoot: "/srv/assets", reloadPrompt: "fit_src",
  });
  assert.equal(await hR.controller.reloadProbe(), false);
  assert.equal(hR.state.reloadResult, null);
  assert.ok(!hasTestId(hR.view(), "reload-success"));
});

function methodOf(init?: RequestInit): string { return init?.method ?? "GET"; }

test("[MOCKED RESPONSE] df13 kind preflight parts and candidate namespace guard; ToolWorkspace runs mount integration", async () => {
  const s0 = runWorkbenchInitialState(PROJECT);
  const sDf: RunWorkbenchState = {...s0, kind: "df13", overrides: {row_budget: 20}, modelRef: "/srv/student", dataRefsText: "/srv/pilot"};
  const built = buildRunPreflightParts(sDf);
  assert.equal(built.ok, true);
  if (built.ok) {
    assert.equal(built.input.kind, "df13");
    assert.equal(built.input.model_ref, "/srv/student");
    assert.equal(built.input.data_refs, "/srv/pilot");
  }
  const badNs = buildRunPreflightParts({...sDf, extraOverridesText: '{"namespace_id":"application"}'});
  assert.equal(badNs.ok, false, "non-candidate namespace blocked locally and fail-closed on server");
  const forged = buildRunPreflightParts({...sDf, extraOverridesText: '{"training_authorized":true}'});
  assert.equal(forged.ok, false);
  const missingRefs = buildRunPreflightParts({...sDf, modelRef: ""});
  assert.equal(missingRefs.ok, false);
  if (!missingRefs.ok) assert.equal(missingRefs.error.field, "model_ref");

  // ToolWorkspace mounting: run workbench only on runs page; submit disabled on SSR.
  const g = globalThis as Record<string, unknown>;
  const prevSession = g.sessionStorage;
  g.sessionStorage = {getItem: () => null, setItem: () => {}, removeItem: () => {}};
  try {
    const client = toolClient(makeMockService().fetcher);
    const factory = {} as Parameters<typeof ToolWorkspace>[0]["factory"];
    const runsHtml = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="runs" client={client} factory={factory}/>);
    assert.match(runsHtml, /data-testid="run-workbench"/);
    const attrIdx = runsHtml.indexOf('aria-label="' + RUN_BUTTONS.submit + '"');
    assert.ok(attrIdx >= 0, "submit button aria-label present in SSR HTML");
    const btnStart = runsHtml.lastIndexOf("<button", attrIdx);
    const btnOpenEnd = runsHtml.indexOf(">", btnStart);
    const openTag = runsHtml.slice(btnStart, btnOpenEnd);
    assert.ok(openTag.includes("disabled"), "workbench submit button rendered disabled on mount: " + openTag);
    const modelsHtml = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="models" client={client} factory={factory}/>);
    assert.doesNotMatch(modelsHtml, /data-testid="run-workbench"/);
    // Studio application execution button on recipes page stays fail-closed disabled (T05A contract preserved).
    const recipesHtml = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="recipes" client={client} factory={factory}/>);
    assert.match(recipesHtml, /启动训练（保持禁用）/);
  } finally {
    if (prevSession === undefined) delete g.sessionStorage; else g.sessionStorage = prevSession;
  }
});
