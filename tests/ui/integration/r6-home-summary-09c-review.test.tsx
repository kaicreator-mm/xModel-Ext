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

import {buildObjectivePart, buildObjectiveSummary, classifyRunRecord, deriveNextActions} from "../../../apps/web/src/home/objectiveSummary.ts";
import {createSummaryHttpClient} from "../../../apps/web/src/home/summaryClient.ts";
import {ObjectiveSummaryDashboard} from "../../../apps/web/src/home/ObjectiveSummaryDashboard.tsx";
import {LegacyContinuationBar} from "../../../apps/web/src/home/LegacyContinuationBar.tsx";
import {
  canonicalizeRouteUrl, extractDeepLinkContext, isExperienceRouteIntent, parseStudioRouteWithLegacy,
} from "../../../apps/web/src/home/routeContinuation.ts";
import type {ObjectiveRecord} from "../../../apps/web/src/api.ts";
import type {CandidateDetail, CandidateOverview} from "../../../apps/web/src/models/candidateTypes.ts";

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
