/**
 * R6 09C independent-review P1/P2 regression tests (tsx).
 *
 * Covers:
 *  P1-1 buildObjectivePart project_id/cross-project/read-error fail-closed, no save next-action
 *       on unknown objective; (App project-bound state, switch/catch clear, slow-response race,
 *       PUT/refs guard verified in real Chromium `r6_09c_review_browser.py`).
 *  P1-2 `?page=experience` never hijacks explicit hash routes; `canonicalizeRouteUrl` one-shot
 *       normalization preserving non-route search params and model-detail hash query.
 *  P2   non-DAG training label never implies 实训; comparison banner never writes 未采纳 when
 *       recommended model is already adopted (or project has another adopted model); dataset
 *       admission missing field shown as 未查询 (not hardcoded UNKNOWN); plan dedupe by
 *       plan_digest, key/digest and href revision+plan_digest; >50 global runs never asserts
 *       未派发 (tri-state hasRuns + authoritative per-plan query); path runId extraction.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createRequire} from "node:module";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

import {buildObjectivePart, buildObjectiveSummary, buildExperienceEntrySummary, classifyRunRecord, deriveNextActions} from "../../../apps/web/src/home/objectiveSummary.ts";
import {createSummaryHttpClient} from "../../../apps/web/src/home/summaryClient.ts";
import {ObjectiveSummaryDashboard} from "../../../apps/web/src/home/ObjectiveSummaryDashboard.tsx";
import {LegacyContinuationBar, PlanRevisionDeepLinkCard} from "../../../apps/web/src/home/LegacyContinuationBar.tsx";
import {
  canonicalizeRouteUrl, extractDeepLinkContext, hashPathHasProject, isExperienceRouteIntent, parseStudioRouteWithLegacy,
} from "../../../apps/web/src/home/routeContinuation.ts";
import type {DagPlanDetail, ObjectiveRecord} from "../../../apps/web/src/api.ts";
import type {CandidateDetail, CandidateOverview} from "../../../apps/web/src/models/candidateTypes.ts";
import {createDagExecutionController, dagWorkbenchInitialState, dagWorkbenchReducer, mergeRunWorkbenchExternalQuery} from "../../../apps/web/src/RunWorkbench.tsx";
import {buildExperienceAdvisorHref} from "../../../apps/web/src/home/experienceEntry.ts";

const PID_A = "09cReviewProjA";
const PID_B = "09cReviewProjB";
const DG_BASE = "1".repeat(64);
const DG_CAND = "2".repeat(64);
const DG_ALT = "3".repeat(64);

function recFor(pid: string, domain: string): ObjectiveRecord {
  return {
    project_id: pid, kind: "objective", id: "default", revision: 3, digest: DG_BASE, state: "FROZEN_REVISION",
    objective: {languages: ["zh", "my"], domain, deployment: "offline", quality_priorities: ["quality"], comparator: null},
  };
}

function ovWithAdoption(pid: string, refObj: Record<string, unknown> | null): CandidateOverview {
  return {
    schema: "xmodel-ext-candidate-overview-v1", project_id: pid, items: [],
    adoption: refObj
      ? {slot: "default", adoption_seq: 1, current: {decision: "ADOPT", ref: refObj}, adopted_ref: refObj, history: [], auto_adopted: false}
      : {slot: "default", adoption_seq: 0, current: null, adopted_ref: null, history: [], auto_adopted: false},
    recent_runs: [], boundaries: {},
  } as unknown as CandidateOverview;
}

function minimalSources(overrides: Record<string, unknown> = {}) {
  return {
    projectId: PID_A, projectName: "项目A", domainFallback: "fallback-domain",
    workspaceResources: [{device: "GPU", state: "UNKNOWN" as const, detail: "selected route not qualified"}],
    objective: recFor(PID_A, "A项目真实目标领域"), candidateOverview: ovWithAdoption(PID_A, null), adoptedDetail: null,
    modelSummaries: [], evaluationRuns: [], plans: [], runs: [], environments: [], deviceMonitors: [], errors: {},
    ...overrides,
  } as Parameters<typeof buildObjectiveSummary>[0];
}

function jsonRes(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {status, headers: {"content-type": "application/json"}});
}

// ---------------- P1-1 ----------------

test("R1 P1-1 buildObjectivePart 拒绝跨项目目标记录，不泄露 A 领域/digest/语言", () => {
  const recA = recFor(PID_A, "A独有目标领域机密标记");
  const part = buildObjectivePart(PID_B, "项目B", "b-fallback", recA);
  assert.equal(part.verified, false);
  assert.equal(part.crossProjectRejected, true);
  assert.equal(part.persisted, false);
  const ser = JSON.stringify(part);
  assert.ok(!ser.includes("A独有目标领域机密标记"), "must not render A objective domain under B");
  assert.ok(!ser.includes(DG_BASE), "must not render A objective digest under B");
  assert.ok(!ser.includes("zh/my") && !part.languages.includes("zh"));

  const sB = buildObjectiveSummary(minimalSources({projectId: PID_B, projectName: "B", objective: recA}));
  assert.equal(sB.objective.verified, false);
  assert.ok(!JSON.stringify(sB.objective).includes("A独有目标领域机密标记"));
});

test("R1 P1-1 读取失败（errors.objective / readError）显示未知、禁保存下一步、不用 DRAFT 默认值顶替", () => {
  const partErr = buildObjectivePart(PID_A, "A", "fallback-dom", recFor(PID_A, "旧目标领域不应出现"), "HTTP 500 injected failure");
  assert.equal(partErr.verified, false);
  assert.equal(partErr.domain, "未知");
  assert.ok(!partErr.summaryText.includes("旧目标领域不应出现"));
  assert.ok(partErr.errorNote?.includes("HTTP 500 injected failure"));

  // Even a non-null stale record is ignored when readError is set.
  const s = buildObjectiveSummary(minimalSources({
    objective: recFor(PID_A, "陈旧目标字段不应出现"),
    errors: {objective: "HTTP 500 目标读取异常"},
  }));
  assert.equal(s.objective.verified, false);
  assert.equal(s.objective.persisted, false);
  assert.ok(!JSON.stringify(s.objective).includes("陈旧目标字段不应出现"));
  assert.equal(s.nextActions.some(a => a.kind === "focus_objective" || a.kind === "save_objective"), false, "no save action on unknown objective");
  assert.ok(s.nextActions.some(a => a.kind === "retry_objective" && a.id === "act-retry-objective"));
  assert.equal(s.blockers.some(b => b.id === "objective-draft"), false);
});

test("R1 P1-1 SSR 目标失败摘要卡渲染未知与重试按钮、不渲染编辑保存入口与陈旧领域", () => {
  const initialSources = {
    candidateOverview: null, adoptedDetail: null, modelSummaries: null, evaluationRuns: null,
    plans: null, runs: null, environments: null, deviceMonitors: [], errors: {},
  };
  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_A, name: "A", domain: "d"}, objective: null, objectiveError: "HTTP 500 server down",
    workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined,
    initialSources,
  }));
  assert.ok(html.includes('data-testid="summary-objective-error"'));
  assert.ok(html.includes('data-testid="summary-retry-objective-btn"'));
  assert.ok(html.includes("目标读取失败（未知）"));
  assert.ok(!html.includes('data-testid="summary-edit-objective-btn"'), "edit button hidden when objective unknown");
  assert.ok(!html.includes("陈旧") && !html.includes('aria-label="目标领域"'));
});

// ---------------- P1-2 ----------------

test("R1 P1-2 ?page=experience 不劫持任何显式 hash 路由（modern/legacy/简写 hash）", () => {
  const explicitCases: Array<[string, Partial<ReturnType<typeof parseStudioRouteWithLegacy>>]> = [
    ["#/projects/p1/home", {page: "home", project: "p1"}],
    ["#/projects/p1/models", {page: "models", project: "p1"}],
    ["#/projects/p1/datasets", {page: "datasets", project: "p1"}],
    ["#/projects/p1/templates", {page: "templates", project: "p1"}],
    ["#/legacy/runs/p1", {page: "legacy", project: "p1", legacyPage: "runs"}],
    ["#/legacy/artifacts/p1", {page: "legacy", project: "p1", legacyPage: "artifacts"}],
    ["#runs", {page: "legacy", legacyPage: "runs"}],
  ];
  for (const [h, expected] of explicitCases) {
    const r = parseStudioRouteWithLegacy(h, "?page=experience&project=p1");
    for (const [k, v] of Object.entries(expected)) assert.equal((r as unknown as Record<string, unknown>)[k], v, `${h} vs ?page=experience`);
    assert.equal(isExperienceRouteIntent(h, "?page=experience&project=p1"), false, `${h} must not be experience intent`);
    const dl = extractDeepLinkContext(h, "?page=experience&project=p1");
    assert.equal(dl.experienceIntent, false);
  }
});

test("R1 P1-2 落地 canonicalizeRouteUrl 规范化 replaceState 目标、保留非路由参数、不动干净或模型详情 URL", () => {
  const norm1 = canonicalizeRouteUrl("", "?page=experience&project=p1&returnTo=%23%2Fprojects%2Fp1%2Fhome");
  assert.ok(norm1 !== null);
  assert.ok(norm1!.includes("#/legacy/artifacts/p1"));
  const q1 = new URLSearchParams(norm1!.split("#")[0]!.replace(/^\?/, ""));
  assert.equal(q1.get("page"), null);
  assert.equal(q1.get("project"), null);
  assert.equal(q1.get("view"), "experience");
  assert.equal(q1.get("returnTo"), "#/projects/p1/home");
  // Canonical URL still resolves to artifacts with experience intent & alert context.
  assert.equal(parseStudioRouteWithLegacy("#/legacy/artifacts/p1", "?view=experience").legacyPage, "artifacts");
  assert.equal(extractDeepLinkContext("#/legacy/artifacts/p1", "?view=experience").experienceIntent, true);

  const norm2 = canonicalizeRouteUrl("#/projects/p1/models", "?page=experience&project=p1");
  assert.equal(norm2, "#/projects/p1/models");

  // Already canonical URL -> null (no replaceState loop).
  assert.equal(canonicalizeRouteUrl("#/projects/p1/models", ""), null);
  assert.equal(canonicalizeRouteUrl("#/legacy/runs/p1?runId=r1", ""), null);

  // Model detail hash query preserved verbatim (parseModelDetailRoute contract).
  const normModel = canonicalizeRouteUrl("#/projects/p1/models/m-1?kind=model&revision=2", "?page=foo&keep=1");
  assert.ok(normModel !== null && normModel!.startsWith("#/projects/p1/models/m-1?"));
  assert.ok(normModel!.includes("revision=2") && normModel!.includes("kind=model") && !normModel!.includes("page=foo"));
});

// ---------------- P2 non-DAG training label ----------------

test("R1 P2 非 DAG training_status 标签不暗示实训", () => {
  const r1 = classifyRunRecord({id: "leg-1", project_id: PID_A, state: "COMPLETE", training_status: "COMPLETE", quality_status: "UNEVALUATED"}, PID_A)!;
  assert.ok(r1.trainingLabel && !r1.trainingLabel.includes("训练执行"), r1.trainingLabel ?? "null");
  assert.ok(r1.trainingLabel!.includes("不推断实训") && r1.trainingLabel!.includes("COMPLETE"));
  const r2 = classifyRunRecord({id: "leg-2", project_id: PID_A, state: "UNKNOWN", training_status: "UNKNOWN"}, PID_A)!;
  assert.ok(r2.trainingLabel && !r2.trainingLabel.includes("训练执行"));
  const dag = classifyRunRecord({id: "dag-1", kind: "plan_dag", state: "COMPLETE", outcome: "SUCCEEDED", training_status: "NOT_TRAINING_CPU_ENGINEERING"}, PID_A)!;
  assert.equal(dag.trainingLabel, "非实训（CPU 工程验证）");
});

// ---------------- P2 comparison banner adoption awareness ----------------

test("R1 P2 指标推荐模型已被手工采纳时对照横幅不再写未采纳，也不混淆他模型已采纳", () => {
  const aref = {project_id: PID_A, kind: "model", id: "m-cand", revision: 1, digest: DG_CAND};
  const ov = ovWithAdoption(PID_A, aref);
  const detail = {
    ref: aref, model_revision: {model_id: "cand-model", artifact_kind: "ADAPTER"},
    lineage: {base_ref: null}, derivation: {}, metrics: {}, adoption: {current: null}, adopted_in_any_slot: ["default"],
    mobile_usable: false, quality_qualified: false, base_replaced: false,
  } as unknown as CandidateDetail;

  const sAdopted = buildObjectiveSummary(minimalSources({
    candidateOverview: ov, adoptedDetail: detail,
    evaluationRuns: [{
      evaluation_id: "ev-1", outcome: "IMPROVED", decision: "RECOMMEND_CANDIDATE", comparable: true,
      baseline_model_digest: DG_BASE, recommended_model_digest: DG_CAND, retained_model_digest: null, adoption: "NOT_DETERMINED",
    }],
  }));
  assert.equal(sAdopted.adoptedModel.present, true);
  assert.equal(sAdopted.comparison.metricRecommended, true);
  assert.equal(sAdopted.comparison.recommendedCurrentlyAdopted, true);
  assert.ok(sAdopted.comparison.keepBaselineBanner.includes("已手工采纳"));
  assert.ok(!sAdopted.comparison.keepBaselineBanner.includes("未采纳"));
  assert.ok(!sAdopted.comparison.keepBaselineReason.includes("未采纳") && !sAdopted.comparison.keepBaselineReason.includes("尚未人工采纳"));
  const compAction = sAdopted.nextActions.find(a => a.id === "act-review-comparison")!;
  assert.ok(!compAction.title.includes("决定是否手工采纳") && !compAction.title.includes("未采纳"));

  // Different model is currently adopted -> banner states non-replacement, not blanket 未采纳.
  const sOther = buildObjectiveSummary(minimalSources({
    candidateOverview: ov, adoptedDetail: detail,
    evaluationRuns: [{
      evaluation_id: "ev-2", outcome: "IMPROVED", decision: "RECOMMEND_CANDIDATE", comparable: true,
      baseline_model_digest: DG_BASE, recommended_model_digest: DG_ALT, retained_model_digest: null, adoption: "NOT_DETERMINED",
    }],
  }));
  assert.equal(sOther.comparison.recommendedCurrentlyAdopted, false);
  assert.ok(!sOther.comparison.keepBaselineBanner.includes("未采纳"));

  // Malformed RECOMMEND_CANDIDATE without recommended digest -> keep baseline.
  const sNull = buildObjectiveSummary(minimalSources({
    evaluationRuns: [{evaluation_id: "ev-3", outcome: "IMPROVED", decision: "RECOMMEND_CANDIDATE", comparable: true, recommended_model_digest: null, baseline_model_digest: DG_BASE}],
  }));
  assert.equal(sNull.comparison.keepBaseline, true);
});

// ---------------- P2 data admission ----------------

test("R1 P2 数据准入未返回字段显示未查询而非硬编码 UNKNOWN；后端返回值原样展示", () => {
  const baseCtx = extractDeepLinkContext(`#/legacy/data/${PID_A}?version_id=v-123`, "");
  const mk = (ds: Record<string, unknown>) => renderToStaticMarkup(React.createElement(LegacyContinuationBar, {
    project: PID_A, page: "data", ctx: baseCtx, initialDataset: ds,
  }));

  const htmlMissing = mk({id: "ds-typed-1", scope: "DATASET_REVISION_DETAIL", row_count: 5});
  assert.ok(htmlMissing.includes("数据准入：未查询/未返回"));
  assert.ok(!htmlMissing.includes("数据准入 UNKNOWN"), "never hardcode 数据准入 UNKNOWN when field absent");
  assert.ok(htmlMissing.includes("不补写 UNKNOWN"));

  const htmlUnknown = mk({version_id: "v1", data_admission: "UNKNOWN"});
  assert.ok(htmlUnknown.includes("数据准入 UNKNOWN"));
  assert.ok(htmlUnknown.includes("来自后端返回原值"));

  const htmlAdmitted = mk({version_id: "v1", data_admission: "ADMITTED"});
  assert.ok(htmlAdmitted.includes("数据准入 ADMITTED"));

  // Next action must not assert a fixed data admission value without querying.
  const s = buildObjectiveSummary(minimalSources());
  const da = s.nextActions.find(a => a.id === "act-cross-datasets")!;
  assert.ok(!da.reason.includes("保持 UNKNOWN") && !da.reason.includes("UNKNOWN，需"));
});

// ---------------- P2 plans dedupe / href revision / >50 runs ----------------

test("R1 P2 plan 按 plan_digest 去重、不同 digest 同 plan_id 保留且 href 带 revision/plan_digest", () => {
  const s = buildObjectiveSummary(minimalSources({
    plans: [
      {plan_id: "pl-1", plan_digest: DG_CAND, revision: 2, state: "READY", task_type: "data"},
      {plan_id: "pl-1-other-row", plan_digest: DG_CAND, revision: 2, state: "DRAFT", task_type: "data"},
      {plan_id: "pl-1", plan_digest: DG_BASE, revision: 3, state: "DRAFT", task_type: "data"},
    ],
  }));
  assert.equal(s.recentPlans.length, 2);
  assert.deepEqual(s.recentPlans.map(p => p.planDigest), [DG_CAND, DG_BASE]);
  assert.equal(s.recentPlans[0]!.revision, 2);
  assert.equal(s.recentPlans[1]!.revision, 3);
  assert.ok(s.recentPlans[0]!.planHref.includes("revision=2") && s.recentPlans[0]!.planHref.includes(`plan_digest=${DG_CAND}`));
  assert.ok(s.recentPlans[1]!.planHref.includes("revision=3") && s.recentPlans[1]!.planHref.includes(`plan_digest=${DG_BASE}`));
});

function makeDagRunView(runId: string, state = "RUNNING") {
  return {
    id: runId, run_id: runId, project_id: PID_A, state, plan_id: "pl-target",
    plan_digest: DG_CAND, tasks: [{task_id: "t1", status: state}], task_counts: {[state]: 1},
    training_authorized: false, runnable: false, created_at: 1700000000,
  };
}

test("R1 P2 >50 全局运行样本下目标计划仍经 per-plan 查询判定：不误报未派发；查询失败标未知", async () => {
  // Global /runs returns 80 runs for other plans (target plan's run is NOT in first 50).
  const otherRuns = Array.from({length: 80}, (_, i) => ({
    id: `other-run-${i}`, run_id: `other-run-${i}`, project_id: PID_A, plan_id: `other-plan-${i}`,
    kind: "plan_dag", state: "RUNNING", quality_status: "UNEVALUATED",
  }));
  let perPlanStatus: "has" | "empty" | "fail" = "has";
  const calledUrls: string[] = [];
  const fakeFetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    calledUrls.push(url);
    if (url.endsWith("/candidate-models")) return jsonRes(ovWithAdoption(PID_A, null));
    if (url.endsWith("/models")) return jsonRes({items: []});
    if (url.includes("/evaluation/runs")) return jsonRes({items: []});
    if (url.endsWith("/plans?limit=8")) {
      return jsonRes({items: [{plan_id: "pl-target", plan_digest: DG_CAND, revision: 2, state: "READY", task_type: "data"}], next: null, project_id: PID_A});
    }
    if (url.includes("/plans/pl-target/runs")) {
      if (perPlanStatus === "fail") return jsonRes({detail: "temporarily unavailable"}, 503);
      return jsonRes({
        items: perPlanStatus === "has" ? [makeDagRunView("run-beyond-50", "RUNNING")] : [],
        next: null, project_id: PID_A, plan_id: "pl-target",
      });
    }
    if (url.endsWith("/runs")) return jsonRes(otherRuns);
    if (url.includes("/environments")) return jsonRes({items: [], next: null});
    throw new Error("unexpected url " + url);
  }) as typeof fetch;

  const client = createSummaryHttpClient(fakeFetch);
  const data = await client.loadSources(PID_A);
  assert.equal(data.runs?.length, 80, "global runs not truncated to 50 before matching");
  assert.ok(calledUrls.some(u => u.includes("/plans/pl-target/runs") && u.includes("limit=1")), "authoritative per-plan query issued");
  assert.ok(!calledUrls.some(u => u.includes("experience-advisor")), "still never calls 09B routes");

  const sHas = buildObjectiveSummary(minimalSources({
    plans: data.plans, runs: data.runs, planRunStates: data.planRunStates,
  }));
  assert.equal(sHas.recentPlans[0]!.hasRuns, true);
  assert.equal(sHas.recentPlans[0]!.latestRun?.id, "run-beyond-50");
  assert.ok(!sHas.nextActions.find(a => a.id === "act-continue-recent-plan")!.reason.includes("尚未派发"));

  // Verified empty per-plan query -> explicit confirmed empty.
  perPlanStatus = "empty";
  const dataEmpty = await client.loadSources(PID_A);
  const sNone = buildObjectiveSummary(minimalSources({
    plans: dataEmpty.plans, runs: dataEmpty.runs, planRunStates: dataEmpty.planRunStates,
  }));
  assert.equal(sNone.recentPlans[0]!.hasRuns, false);
  assert.ok(sNone.recentPlans[0]!.runCheckNote.includes("已查询该计划运行列表确认为空"));

  // Failing per-plan query -> hasRuns null (unknown), UI never renders 尚未派发运行.
  perPlanStatus = "fail";
  const dataFail = await client.loadSources(PID_A);
  const sUnknown = buildObjectiveSummary(minimalSources({
    plans: dataFail.plans, runs: dataFail.runs, planRunStates: dataFail.planRunStates,
  }));
  assert.equal(sUnknown.recentPlans[0]!.hasRuns, null);
  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_A, name: "A", domain: "d"}, objective: recFor(PID_A, "A项目真实目标领域"),
    workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined, initialSummary: sUnknown,
  }));
  const rowStart = html.indexOf('data-testid="summary-plan-row"');
  const rowEnd = html.indexOf("</div></div></div>", rowStart);
  const rowHtml = html.slice(rowStart, rowStart + 1800);
  void rowEnd;
  assert.ok(!rowHtml.includes("尚未派发运行"), "failed per-plan query must not render 尚未派发运行");
  assert.ok(rowHtml.includes("不断言未派发") || rowHtml.includes("未确认"));
});

// ---------------- P2 path runId extraction ----------------

test("R1 P2 路径型 runId 提取覆盖 legacy/modern 简写/多层 plans 路径，并给出可规范化 URL", () => {
  const pathCases: Array<[string, string]> = [
    ["#/legacy/runs/p1/run-path-1", "run-path-1"],
    ["#/legacy/runs/p1/runs/run-path-2", "run-path-2"],
    ["#/runs/p1/run-path-3", "run-path-3"],
    ["#/projects/p1/plans/pl-9/runs/run-path-4", "run-path-4"],
    ["#/projects/p1/plans/runs/run-path-5", "run-path-5"],
    ["#/projects/p1/runs/run-path-6", "run-path-6"],
  ];
  for (const [h, expectedRun] of pathCases) {
    const ctx = extractDeepLinkContext(h, "");
    assert.equal(ctx.runId, expectedRun, `runId from path ${h}`);
    if (h.includes("/projects/")) assert.equal(ctx.projectId, "p1");
  }

  // Canonicalization rewrites bare path run URLs to forms BOTH parseStudioRoute and parseExecutionDeepLink understand.
  const c1 = canonicalizeRouteUrl("#/legacy/runs/p1/run-bare", "");
  assert.equal(c1, "#/legacy/runs/p1/runs/run-bare");
  const c2 = canonicalizeRouteUrl("#/projects/p1/runs/run-bare2", "");
  assert.equal(c2, "#/projects/p1/plans/runs/run-bare2");
  assert.equal(extractDeepLinkContext(c2!, "").runId, "run-bare2");
  assert.equal(parseStudioRouteWithLegacy(c2!, "").page, "plans");
  assert.equal(parseStudioRouteWithLegacy("#/projects/p1/runs/run-bare2", "").page, "plans");
});

test("R1 P2 deriveNextActions 对目标未知只给重读，对正常草稿仍给保存入口", () => {
  const sUnknown = buildObjectiveSummary(minimalSources({objective: null}));
  assert.ok(!sUnknown.nextActions.some(a => a.kind === "focus_objective"));
  const draftRec = {...recFor(PID_A, "草稿目标"), revision: 0, digest: null, state: "DRAFT"};
  const sDraft = buildObjectiveSummary(minimalSources({objective: draftRec}));
  assert.ok(sDraft.nextActions.some(a => a.kind === "focus_objective"));
  assert.ok(deriveNextActions(sDraft).length === sDraft.nextActions.length);
});

// ---------------- Final review P1x1 / P2x3 ----------------

test("R2 P1 canonicalizeRouteUrl 在无 pid 段 hash 不丢显式 project，规范化幂等且 reload 恢复同项目", () => {
  const pidA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const cases: Array<[string, string, string]> = [
    ["#/legacy/runs?project=" + pidA, "", "runs"],
    ["#runs?project=" + pidA, "", "runs"],
    ["#/legacy/evaluation?project=" + pidA, "", "evaluation"],
    ["#/legacy/runs", "?project=" + pidA, "runs"],
    ["#runs", "?project=" + pidA, "runs"],
    ["#/legacy/evaluation", "?project=" + pidA, "evaluation"],
    ["#/legacy/runs?project=" + pidA, "?project=" + pidA, "runs"],
  ];
  for (const [h, s, expectedLegacyPage] of cases) {
    const out = canonicalizeRouteUrl(h, s);
    assert.ok(out !== null, `expected normalization for ${h} ${s}`);
    const hi = out!.indexOf("#");
    const outSearch = hi >= 0 ? out!.slice(0, hi) : out!;
    const outHash = hi >= 0 ? out!.slice(hi) : "";
    assert.ok(hashPathHasProject(outHash, pidA), `canonical hash path embeds project ${pidA}: ${outHash}`);
    const routeAfter = parseStudioRouteWithLegacy(outHash, outSearch);
    assert.equal(routeAfter.project, pidA, `reload restores project for ${out}`);
    assert.equal(routeAfter.legacyPage, expectedLegacyPage, `legacyPage preserved for ${out}`);
    assert.equal(routeAfter.page, "legacy");
    // Idempotent: running canonicalize again returns null (no loop, no further loss).
    assert.equal(canonicalizeRouteUrl(outHash, outSearch), null, "second pass is a no-op");
  }

  // Path already has the SAME project -> query project is removed as redundant.
  const sameOut = canonicalizeRouteUrl(`#/legacy/runs/${pidA}`, `?project=${pidA}`);
  assert.equal(sameOut, `#/legacy/runs/${pidA}`);
  assert.equal(parseStudioRouteWithLegacy(sameOut!, "").project, pidA);

  // Path has DIFFERENT pid than query -> path project wins and conflicting query project dropped.
  const conflictOut = canonicalizeRouteUrl(`#/legacy/runs/${pidA}`, "?project=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
  assert.ok(conflictOut === null || !conflictOut.includes("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"));
});

test("R2 P2 加载中 objectiveLoading 只显示 Spin，不显示警告/重试下一步或保存，且屏蔽过期 error", () => {
  const s = buildObjectiveSummary(minimalSources({
    objective: null, objectiveLoading: true, errors: {objective: "HTTP 500 stale previous error"},
  }));
  assert.equal(s.objective.loading, true);
  assert.equal(s.objective.verified, false);
  assert.equal(s.objective.stateLabel, "目标读取中");
  assert.equal(s.blockers.some(b => b.id === "objective-unknown"), false);
  assert.equal(s.nextActions.some(a => a.kind === "retry_objective" || a.kind === "focus_objective"), false);

  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_A, name: "A", domain: "d"}, objective: null, objectiveError: null, objectiveLoading: true,
    onRetryObjective: () => undefined, workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined,
    initialSources: {candidateOverview: null, adoptedDetail: null, modelSummaries: null, evaluationRuns: null,
      plans: null, runs: null, environments: null, deviceMonitors: [], errors: {objective: "HTTP 500 stale"}},
  }));
  assert.ok(html.includes('data-testid="objective-summary-loading"'));
  assert.ok(html.includes('role="status"'));
  assert.ok(!html.includes('data-testid="summary-objective-error"'), "no warning Alert during loading");
  assert.ok(!html.includes('data-testid="summary-retry-objective-btn"'), "no retry button during loading");
  assert.ok(!html.includes('data-testid="next-action-act-retry-objective"'), "no retry next-action during loading");
  assert.ok(!html.includes('data-testid="summary-edit-objective-btn"'), "no edit button during loading");
});

test("R2 P2 错误态摘要三个重试入口均渲染且阻断重复旧 warning（由浏览器逐一验证发 objective GET）", () => {
  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_A, name: "A", domain: "d"}, objective: null, objectiveError: "HTTP 500 injected", objectiveLoading: false,
    onRetryObjective: () => undefined, workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined,
    initialSources: {candidateOverview: null, adoptedDetail: null, modelSummaries: null, evaluationRuns: null,
      plans: null, runs: null, environments: null, deviceMonitors: [], errors: {}},
  }));
  assert.ok(html.includes('data-testid="summary-retry-objective-btn"'));
  assert.ok(html.includes('data-testid="next-action-act-retry-objective"'));
  assert.ok(html.includes("重新读取目标与摘要"), "blocker retry button rendered");
  assert.ok(!html.includes('data-testid="objective-summary-loading"'));
});

test("R2 P2 计划预检 blocker id 使用 planDigest（同 plan_id 不同 revision/digest 的 id 不冲突）", () => {
  const s = buildObjectiveSummary(minimalSources({
    plans: [
      {plan_id: "pl-same", plan_digest: DG_CAND, revision: 1, state: "HOLD", task_type: "data"},
      {plan_id: "pl-same", plan_digest: DG_BASE, revision: 2, state: "HOLD", task_type: "data"},
    ],
  }));
  const planBlockers = s.blockers.filter(b => b.category === "plan");
  assert.equal(planBlockers.length, 2);
  const ids = planBlockers.map(b => b.id).sort();
  assert.deepEqual(ids, [`plan-preflight-${DG_BASE}`, `plan-preflight-${DG_CAND}`].sort());
  assert.equal(new Set(ids).size, 2);
});

test("R2 P2 PlanRevisionDeepLinkCard SSR 精确版本与摘要在卡内展示且不暗示通用工作台钉住 r1", () => {
  const dg = DG_CAND;
  const detail = {
    project_id: PID_A, plan_id: "pl-1", plan_digest: dg, revision: 1, state: "READY", task_type: "data",
    plan: {plan_id: "pl-1", graph: {nodes: [{id: "n1"}], dependencies: {}, edges: []}},
    preflight: {state: "READY"}, graph: null,
  } as unknown as DagPlanDetail;
  const okHtml = renderToStaticMarkup(React.createElement(PlanRevisionDeepLinkCard, {
    project: PID_A, planId: "pl-1", planDigest: dg, revision: 1, initialDetail: detail,
  }));
  assert.ok(okHtml.includes('data-testid="plan-revision-loaded-value"'));
  assert.ok(okHtml.includes("已加载精确版本 r1"));
  assert.ok(okHtml.includes(dg));
  assert.ok(okHtml.includes('data-testid="plan-revision-note"'));
  assert.ok(okHtml.includes("下方通用计划工作台按 plan_id") && okHtml.includes("不表示下方通用工作台已钉住"));

  const errHtml = renderToStaticMarkup(React.createElement(PlanRevisionDeepLinkCard, {
    project: PID_A, planId: "pl-1", planDigest: dg, revision: 1, initialError: "HTTP 404 plan not found",
  }));
  assert.ok(errHtml.includes('data-testid="plan-revision-error"'));
  assert.ok(errHtml.includes("未用最新版本顶替"));
  assert.ok(!errHtml.includes('data-testid="plan-revision-digest"'));
});

// ---------------- P2 syncUrl external query retention & 10B formal experience entry ----------------

test("P2 syncUrl 纯函数保留 revision/plan_digest 原值且不丢 project/route，不覆盖工作台选择参数", () => {
  const dg = DG_CAND;
  const badDg = "f".repeat(64);
  // Hash-query deep link -> workbench target has bare plan path; query survives verbatim.
  const merged1 = mergeRunWorkbenchExternalQuery(
    `/#/projects/${PID_A}/plans/pl-1`,
    {hash: `#/projects/${PID_A}/plans/pl-1?revision=1&plan_digest=${dg}`, search: ""},
  );
  const u1 = new URL(merged1, "http://local");
  assert.equal(u1.searchParams.get("revision"), "1");
  assert.equal(u1.searchParams.get("plan_digest"), dg);
  assert.equal(u1.hash, `#/projects/${PID_A}/plans/pl-1`);
  assert.deepEqual(parseStudioRouteWithLegacy(u1.hash, u1.search), {page: "plans", project: PID_A, legacyPage: "projects"});
  const ctx1 = extractDeepLinkContext(u1.hash, u1.search);
  assert.equal(ctx1.projectId, PID_A);
  assert.equal(ctx1.planId, "pl-1");
  assert.equal(ctx1.revision, 1);
  assert.equal(ctx1.planDigest, dg);

  // Mismatch / unknown-revision values are NOT rewritten or dropped (strict card validation still runs).
  const mergedNeg = mergeRunWorkbenchExternalQuery(
    `/app#/projects/${PID_A}/plans/pl-1`,
    {hash: `#/projects/${PID_A}/plans/pl-1?revision=999&plan_digest=${badDg}`, search: ""},
  );
  const un = new URL(mergedNeg, "http://local");
  assert.equal(un.searchParams.get("revision"), "999");
  assert.equal(un.searchParams.get("plan_digest"), badDg);
  assert.equal(parseStudioRouteWithLegacy(un.hash, un.search).project, PID_A);

  // Outer search wins over hash query for the same key; route selectors in current query never hijack target route.
  const mergedOuter = mergeRunWorkbenchExternalQuery(
    `/?page=runs&project=${PID_B}&planId=pl-legacy#/legacy/runs/${PID_B}`,
    {
      search: `?revision=2&plan_digest=${badDg}&page=home`,
      hash: `#/legacy/runs/${PID_B}?revision=7&plan_digest=${dg}`,
    },
  );
  const ul = new URL(mergedOuter, "http://local");
  assert.equal(ul.searchParams.get("revision"), "2");
  assert.equal(ul.searchParams.get("plan_digest"), badDg);
  assert.equal(ul.searchParams.get("page"), "runs");
  assert.equal(ul.searchParams.get("project"), PID_B);
  assert.deepEqual(parseStudioRouteWithLegacy(ul.hash, ul.search), {page: "legacy", project: PID_B, legacyPage: "runs"});

  // No external query -> clean target unchanged.
  assert.equal(mergeRunWorkbenchExternalQuery("/#/projects/p1/plans/pl-1", {hash: "#/projects/p1/plans/pl-1", search: ""}), "/#/projects/p1/plans/pl-1");
});

test("P2 DagExecutionController.start() 的 replaceState 同步保留 plan 深链 query 与 project/route", async () => {
  const dg = DG_CAND;
  const hash0 = `#/projects/${PID_A}/plans/pl-1?revision=1&plan_digest=${dg}`;
  const loc = {pathname: "/app", hash: hash0, search: ""};
  const replaced: string[] = [];
  const prevWindow = (globalThis as Record<string, unknown>).window;
  const fakeWindow = {
    location: loc,
    history: {
      state: null,
      replaceState: (_s: unknown, _t: string, url?: string) => {
        const next = String(url);
        replaced.push(next);
        const u = new URL(next, "http://local");
        loc.pathname = u.pathname; loc.search = u.search; loc.hash = u.hash;
      },
      pushState: () => undefined,
    },
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  };
  (globalThis as Record<string, unknown>).window = fakeWindow;
  const detail = {
    project_id: PID_A, plan_id: "pl-1", plan_digest: dg, revision: 2, state: "READY", task_type: "data",
    plan: {plan_id: "pl-1", graph: {nodes: [], edges: []}}, preflight: {state: "READY"},
    graph: {nodes: [], edges: [], levels: []}, environment: {environmentId: null, preflight: null},
  };
  const client = {
    dagPlans: async () => ({items: [], next: null}),
    dagPlan: async () => detail,
    dagPlanRuns: async () => ({items: [], next: null}),
    dagChatView: async () => ({project_id: PID_A, session_id: "s", messages: [], draft: null}),
  };
  let state = dagWorkbenchInitialState(PID_A);
  const ctl = createDagExecutionController({
    project: PID_A,
    client: client as never,
    getState: () => state,
    dispatch: a => { state = dagWorkbenchReducer(state, a); },
    storage: null,
    autoPoll: false,
  });
  try {
    await ctl.start();
  } finally {
    ctl.dispose();
    if (prevWindow === undefined) delete (globalThis as Record<string, unknown>).window;
    else (globalThis as Record<string, unknown>).window = prevWindow;
  }
  assert.ok(replaced.length >= 1, "syncUrl replaceState ran");
  for (const u of replaced) {
    const parsed = new URL(u, "http://local");
    assert.equal(parsed.searchParams.get("revision"), "1", u);
    assert.equal(parsed.searchParams.get("plan_digest"), dg, u);
    assert.ok(parsed.hash.startsWith(`#/projects/${PID_A}/plans/pl-1`), u);
    assert.equal(parseStudioRouteWithLegacy(parsed.hash, parsed.search).project, PID_A);
  }
});

test("10B 首页经验入口纯函数直达正式 templates 路由、保留 project 且不可用才禁用", () => {
  const globalHref = buildExperienceAdvisorHref(PID_B);
  assert.equal(globalHref, `#/projects/${PID_B}/templates`);
  const u = new URL(globalHref!, "http://local");
  assert.deepEqual(parseStudioRouteWithLegacy(u.hash, u.search), {page: "templates", project: PID_B, legacyPage: "projects"});
  assert.equal(parseStudioRouteWithLegacy(u.hash, "?page=experience").page, "templates");

  // Invalid/missing project -> no route href (honest disable).
  assert.equal(buildExperienceAdvisorHref(""), null);
  assert.equal(buildExperienceAdvisorHref("bad id with spaces"), null);

  const avail = buildExperienceEntrySummary(PID_B);
  assert.equal(avail.advisorEnabled, true);
  assert.equal(avail.advisorStatus, "AVAILABLE");
  assert.equal(avail.advisorHref, `#/projects/${PID_B}/templates`);
  const unavail = buildExperienceEntrySummary(PID_B, {advisorAvailable: false});
  assert.equal(unavail.advisorEnabled, false);
  assert.equal(unavail.advisorStatus, "UNAVAILABLE");
  assert.equal(unavail.advisorHref, null);
  assert.ok(!JSON.stringify(unavail).includes("修复中"));

  const s = buildObjectiveSummary(minimalSources({
    projectId: PID_B, projectName: "B",
    plans: [{plan_id: "plan-b-1", plan_digest: DG_CAND, revision: 1, state: "READY", task_type: "data"}],
  }));
  assert.equal(s.experience.advisorEnabled, true);
  assert.equal(s.recentPlans[0]!.experienceHref, `#/projects/${PID_B}/templates`);
  const htmlOn = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_B, name: "B", domain: "d"}, objective: recFor(PID_B, "B域"),
    workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined,
    initialSummary: s,
  }));
  assert.ok(htmlOn.includes('data-testid="plan-experience-entry-btn"'));
  assert.ok(htmlOn.includes(`href="#/projects/${PID_B}/templates"`));
  assert.ok(!htmlOn.includes("修复中 · 暂不可用"));

  const htmlOff = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID_B, name: "B", domain: "d"}, objective: recFor(PID_B, "B域"),
    workspaceResources: [], onNavigatePage: () => undefined, onFocusObjective: () => undefined,
    initialSummary: s, experienceAdvisorAvailable: false,
  }));
  const btnIdx = htmlOff.indexOf('data-testid="experience-advisor-entry-btn"');
  const btnTag = htmlOff.slice(htmlOff.lastIndexOf("<button", btnIdx), htmlOff.indexOf("</button>", btnIdx));
  assert.ok(btnTag.includes("disabled") && !btnTag.includes("href="), "unavailable button is disabled <button> without href");
  assert.ok(!htmlOff.includes('data-testid="experience-advisor-panel"'), "home never mounts ExperienceAdvisorPanel itself");
});
