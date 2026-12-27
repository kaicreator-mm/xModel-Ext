/**
 * R6 09C homepage & legacy-entry continuation tests (Node tsx --test).
 *
 * Layers:
 *  1. Pure ObjectiveSummary model & ObjectiveSummary -> next-action contract:
 *     manual-adoption-only best model (honest none / cross-project & integrity reject),
 *     keep-baseline on no qualifying candidate, separate execution/quality/adoption,
 *     legacy UNKNOWN never marked success, preflight != run result, GPU/blocker mapping,
 *     09B formal route entry enabled without mounting panel or calling advisor APIs on home.
 *  2. Legacy & modern deep-link parsing / continuation (`routeContinuation.ts`):
 *     hash-query links, `?page=` links, retired aliases, returnTo safety, plan/run deep links.
 *  3. Summary HTTP composition client contract with explicit mock fetcher:
 *     GET-only on real production routes, never calls 09B routes, per-section failure
 *     isolation (failure != empty/none), cross-project rejection, SPA HTML guard.
 *  4. SSR render checks (renderToStaticMarkup, zero fetch): App shell, summary dashboard
 *     cards/testids/disabled 09B button, ToolWorkspace deep-link context & returnTo.
 *
 * Real Chromium 1280/390 zero-mock journeys are in `r6_09c_browser.py`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createRequire} from "node:module";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

import {App} from "../../../apps/web/src/App.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";
import {
  buildObjectiveSummary, classifyRunRecord, deriveNextActions,
  type ObjectiveSummary, type SummarySources,
} from "../../../apps/web/src/home/objectiveSummary.ts";
import {createSummaryHttpClient} from "../../../apps/web/src/home/summaryClient.ts";
import {
  extractDeepLinkContext, mergedLocationSearch, parseStudioRouteWithLegacy,
} from "../../../apps/web/src/home/routeContinuation.ts";
import {ObjectiveSummaryDashboard} from "../../../apps/web/src/home/ObjectiveSummaryDashboard.tsx";
import {buildExecutionDeepLink, parseExecutionDeepLink} from "../../../apps/web/src/api.ts";
import type {CandidateDetail, CandidateOverview} from "../../../apps/web/src/models/candidateTypes.ts";
import type {EnvironmentRecord} from "../../../apps/web/src/environments/types.ts";

const PID = "proj09cA";
const PID_B = "proj09cB";
const DIG_BASE = "a".repeat(64);
const DIG_CAND = "b".repeat(64);
const DIG_OTHER = "c".repeat(64);

function ref(id: string, digest: string, revision = 1, projectId = PID) {
  return {project_id: projectId, kind: "model", id, revision, digest};
}

function emptyOverview(overrides: Partial<CandidateOverview> = {}): CandidateOverview {
  return {
    schema: "xmodel-ext-candidate-overview-v1",
    project_id: PID,
    items: [],
    adoption: {slot: "default", adoption_seq: 0, current: null, adopted_ref: null, history: [], auto_adopted: false},
    recent_runs: [],
    boundaries: {},
    base_replaced: false,
    mobile_usable: false,
    quality_qualified: false,
    runnable: false,
    ...overrides,
  } as unknown as CandidateOverview;
}

function baseSources(overrides: Partial<SummarySources> = {}): SummarySources {
  return {
    projectId: PID,
    projectName: "09C测试项目A",
    domainFallback: "translation",
    workspaceResources: [
      {device: "CPU", state: "AVAILABLE", detail: "local service lease"},
      {device: "GPU", state: "UNKNOWN", detail: "selected route not qualified"},
    ],
    objective: {
      project_id: PID, kind: "objective", id: "default", revision: 0, digest: null, state: "DRAFT",
      objective: {languages: ["zh", "my"], domain: "手机中缅离线翻译", deployment: "offline-mobile", quality_priorities: ["quality"], comparator: null},
    },
    candidateOverview: emptyOverview(),
    adoptedDetail: null,
    modelSummaries: [],
    evaluationRuns: [],
    plans: [],
    runs: [],
    environments: [],
    deviceMonitors: [],
    errors: {},
    ...overrides,
  };
}

function modelSummary(id: string, modelId: string, digest: string, revision = 1, projectId = PID) {
  return {
    project_id: projectId, ref: ref(id, digest, revision, projectId), model_id: modelId, name: modelId,
    digest, revision,
  } as never;
}

// ---------- 1. ObjectiveSummary pure contract ----------

test("09C 无最佳已采用模型时诚实显示无，候选或未替换基座均不冒充已采用", () => {
  const ov = emptyOverview({
    items: [{
      id: "m-cand-1", model_id: "cand-1", revision: 1, digest: DIG_CAND, ref: ref("m-cand-1", DIG_CAND),
      precision: "Q4", metrics: {chrf: 0.6},
    } as never],
  });
  const s = buildObjectiveSummary(baseSources({candidateOverview: ov}));
  assert.equal(s.adoptedModel.present, false);
  assert.equal(s.adoptedModel.verified, true);
  assert.equal(s.adoptedModel.headline, "无已采用模型");
  assert.ok(s.adoptedModel.reason.includes("均未手工采纳"));
  assert.equal(s.adoptedModel.detailHref, null);
  assert.equal(s.adoptedModel.label, null);
  // modelSummaries empty but candidates exist -> modelCount is 0 (models registry), not fabricated
  assert.equal(s.adoptedModel.candidateCount, 1);
});

test("09C 手工采纳后展示最佳已采用模型、基座、槽位与模型详情返回路径", () => {
  const aref = ref("m-adopted-9", DIG_CAND, 2);
  const ov = emptyOverview({
    adoption: {
      slot: "default", adoption_seq: 3,
      current: {decision_id: "d1", project_id: PID, slot: "default", adoption_seq: 3, decision: "ADOPT", ref: aref, decision_digest: DIG_OTHER, note: "人工试用后采纳"},
      adopted_ref: aref, history: [], auto_adopted: false,
    } as never,
    items: [{
      id: "m-adopted-9", model_id: "mt-student-q4", revision: 2, digest: DIG_CAND, ref: aref,
      precision: "Q4", artifact_kind: "MODEL_REVISION", base_ref: ref("m-base", DIG_BASE, 1), metrics: {chrf: 0.5123},
    } as never],
  });
  const detail = {
    ref: aref,
    model_revision: {model_id: "mt-student-q4", artifact_kind: "MODEL_REVISION"},
    lineage: {base_ref: ref("m-base", DIG_BASE, 1)},
    derivation: {precision: "Q4", base_ref: ref("m-base", DIG_BASE, 1)},
    metrics: {chrf: 0.512345},
    adoption: {slot: "default", adoption_seq: 3, current: {note: "人工试用后采纳"}, adopted_ref: aref, history: []},
    adopted_in_any_slot: ["default", "mobile-candidate"],
    mobile_usable: false, quality_qualified: false, base_replaced: false,
  } as unknown as CandidateDetail;
  const s = buildObjectiveSummary(baseSources({
    candidateOverview: ov, adoptedDetail: detail,
    modelSummaries: [modelSummary("m-base", "mt-base-fp16", DIG_BASE, 1)],
  }));
  assert.equal(s.adoptedModel.present, true);
  assert.equal(s.adoptedModel.verified, true);
  assert.ok(s.adoptedModel.label?.includes("mt-student-q4"));
  assert.deepEqual(s.adoptedModel.adoptedSlots, ["default", "mobile-candidate"]);
  assert.equal(s.adoptedModel.precision, "Q4");
  assert.ok(s.adoptedModel.baseLabel?.includes("mt-base-fp16"));
  assert.ok(s.adoptedModel.metrics.some(m => m.key === "chrf"));
  assert.equal(s.adoptedModel.qualityQualified, false);
  assert.equal(s.adoptedModel.mobileUsable, false);
  assert.equal(s.adoptedModel.baseReplaced, false);
  assert.ok(s.adoptedModel.detailHref?.startsWith(`#/projects/${PID}/models/m-adopted-9`));
  assert.ok(s.adoptedModel.detailHref?.includes("returnTo="));
  assert.ok(s.adoptedModel.boundaryNote.includes("手工采纳不构成质量达标"));
});

test("09C 撤回(REVOKE)后无生效采纳诚实无；跨项目采纳或 current 非 ADOPT 拒绝展示且不冒充有效无", () => {
  const ovRevoke = emptyOverview({
    adoption: {
      slot: "default", adoption_seq: 2, current: {decision: "REVOKE", ref: ref("m1", DIG_CAND)},
      adopted_ref: null, history: [{decision: "ADOPT"}, {decision: "REVOKE"}], auto_adopted: false,
    } as never,
  });
  const sRev = buildObjectiveSummary(baseSources({candidateOverview: ovRevoke}));
  assert.equal(sRev.adoptedModel.present, false);
  assert.equal(sRev.adoptedModel.headline, "无已采用模型");
  assert.ok(sRev.adoptedModel.reason.includes("撤回/拒绝"));

  const foreignRef = ref("foreign-m", DIG_OTHER, 1, PID_B);
  const ovForeign = emptyOverview({
    adoption: {slot: "default", adoption_seq: 1, current: {decision: "ADOPT", ref: foreignRef}, adopted_ref: foreignRef, history: [], auto_adopted: false} as never,
  });
  const sForeign = buildObjectiveSummary(baseSources({candidateOverview: ovForeign}));
  assert.equal(sForeign.adoptedModel.verified, false);
  assert.equal(sForeign.adoptedModel.ref, null);
  assert.equal(sForeign.adoptedModel.label, null);

  const conflictRef = ref("m1", DIG_CAND);
  const ovConflict = emptyOverview({
    adoption: {slot: "default", adoption_seq: 5, current: {decision: "REJECT", ref: conflictRef}, adopted_ref: conflictRef, history: [], auto_adopted: false} as never,
  });
  const sConflict = buildObjectiveSummary(baseSources({candidateOverview: ovConflict}));
  assert.equal(sConflict.adoptedModel.present, false);
  assert.equal(sConflict.adoptedModel.verified, false);
});

test("09C 采纳指针与详情 ref 不一致时不展示未核实指标", () => {
  const aref = ref("m1", DIG_CAND, 2);
  const ov = emptyOverview({
    adoption: {slot: "default", adoption_seq: 1, current: {decision: "ADOPT", ref: aref}, adopted_ref: aref, history: [], auto_adopted: false} as never,
  });
  const detail = {
    ref: ref("m1", DIG_OTHER, 2), model_revision: {model_id: "spoofed"},
    lineage: {}, derivation: {}, metrics: {chrf: 0.99}, adoption: {current: null}, adopted_in_any_slot: ["default"],
    mobile_usable: false, quality_qualified: false, base_replaced: false,
  } as unknown as CandidateDetail;
  const s = buildObjectiveSummary(baseSources({candidateOverview: ov, adoptedDetail: detail}));
  assert.equal(s.adoptedModel.present, true);
  assert.equal(s.adoptedModel.verified, false);
  assert.equal(s.adoptedModel.metrics.length, 0);
  assert.ok(!JSON.stringify(s.adoptedModel).includes("0.99"));
});

test("09C 无达标候选保留基线：RETAIN_BASELINE/HOLD/不可比/未知决策均保留基线", () => {
  const s = buildObjectiveSummary(baseSources({
    modelSummaries: [modelSummary("m-base", "baseline-1.8b", DIG_BASE), modelSummary("m-cand", "cand-q4", DIG_CAND)],
    evaluationRuns: [{
      evaluation_id: "ev-retain-1", created_at: "2026-12-26T10:00:00Z", outcome: "NO_GAIN", decision: "RETAIN_BASELINE",
      comparable: true, baseline_model_digest: DIG_BASE, recommended_model_digest: null, retained_model_digest: DIG_BASE,
      adoption: "NOT_DETERMINED", evidence_class_summary: true, real_comet: "NOT_RUN", real_gpu: "NOT_RUN",
    }],
  }));
  assert.equal(s.comparison.keepBaseline, true);
  assert.equal(s.comparison.keepBaselineBanner, "无达标候选保留基线");
  assert.equal(s.comparison.retainedLabel, "baseline-1.8b");
  assert.equal(s.comparison.baselineReplaced, false);
  assert.equal(s.comparison.containsFixtureEvidence, true);
  assert.ok(s.comparison.evidenceLabel.includes("夹具"));
  assert.equal(s.comparison.realGpu, "NOT_RUN");

  for (const [decision, outcome, comparable] of [
    ["HOLD", "PENDING_REVIEW", true], ["RETAIN_BASELINE", "DEGRADED", true],
    ["RECOMMEND_CANDIDATE", "IMPROVED", false], ["OLD_UNKNOWN_DECISION", "UNKNOWN", null],
  ] as Array<[string, string, boolean | null]>) {
    const sc = buildObjectiveSummary(baseSources({
      evaluationRuns: [{evaluation_id: "ev-x", decision, outcome, comparable, baseline_model_digest: DIG_BASE, retained_model_digest: DIG_BASE, adoption: "NOT_DETERMINED"}],
    }));
    assert.equal(sc.comparison.keepBaseline, true, `${decision}/${outcome}/${comparable} must keep baseline`);
    assert.equal(sc.comparison.baselineReplaced, false);
  }

  // Comparator cross-project ref is rejected, never used.
  const sComp = buildObjectiveSummary(baseSources({
    objective: {
      project_id: PID, kind: "objective", id: "default", revision: 2, digest: DIG_BASE, state: "FROZEN_REVISION",
      objective: {languages: ["zh"], domain: "d", deployment: "p", quality_priorities: [], comparator: {project_id: PID_B, kind: "model", id: "x", revision: 1, digest: DIG_OTHER}},
    },
  }));
  assert.equal(sComp.objective.comparatorCrossProject, true);
  assert.equal(sComp.objective.comparator, null);
});

test("09C 指标推荐候选不等于已采用模型；未手工采纳时仍诚实无最佳已采用", () => {
  const s = buildObjectiveSummary(baseSources({
    evaluationRuns: [{
      evaluation_id: "ev-imp", outcome: "IMPROVED", decision: "RECOMMEND_CANDIDATE", comparable: true,
      baseline_model_digest: DIG_BASE, recommended_model_digest: DIG_CAND, retained_model_digest: null,
      adoption: "NOT_DETERMINED", evidence_class_summary: false,
    }],
  }));
  assert.equal(s.comparison.metricRecommended, true);
  assert.equal(s.comparison.keepBaseline, false);
  assert.ok(s.comparison.recommendedLabel);
  assert.equal(s.comparison.adoption, "NOT_DETERMINED");
  assert.equal(s.comparison.baselineReplaced, false);
  assert.equal(s.adoptedModel.present, false, "08A RECOMMEND_CANDIDATE must never auto-populate adopted model");
});

test("09C 旧未知不标成功 & 执行/质量/采纳/训练分列", () => {
  const cases: Array<{raw: Record<string, unknown>; explicit: boolean; kind: string}> = [
    {raw: {id: "r-unk", project_id: PID, state: "UNKNOWN", quality_status: "UNKNOWN", adoption_status: "NOT_DETERMINED"}, explicit: false, kind: "unknown"},
    {raw: {id: "r-missing-state", project_id: PID}, explicit: false, kind: "unknown"},
    {raw: {id: "r-not-run", project_id: PID, state: "NOT_RUN"}, explicit: false, kind: "unknown"},
    {raw: {id: "r-legacy-comp", project_id: PID, state: "COMPLETE", training_status: "COMPLETE", quality_status: "UNEVALUATED", adoption_status: "ARCHIVED_CANDIDATE"}, explicit: false, kind: "complete_unverified"},
    {raw: {id: "r-dag-no-outcome", project_id: PID, kind: "plan_dag", state: "COMPLETE", quality_status: "UNEVALUATED"}, explicit: false, kind: "complete_unverified"},
    {raw: {id: "r-dag-ok", project_id: PID, kind: "plan_dag", state: "COMPLETE", outcome: "SUCCEEDED", quality_status: "UNEVALUATED", training_status: "NOT_TRAINING_CPU_ENGINEERING"}, explicit: true, kind: "dag_complete_verified"},
  ];
  for (const c of cases) {
    const r = classifyRunRecord(c.raw, PID)!;
    assert.ok(r, `run ${c.raw.id} should parse`);
    assert.equal(r.explicitSuccess, c.explicit, `explicitSuccess for ${c.raw.id}`);
    assert.equal(r.statusKind, c.kind);
    assert.equal(r.unknownNotSuccess, !c.explicit);
    if (!c.explicit) assert.notEqual(r.statusColor, "success");
    assert.equal(r.qualityStatus === "UNEVALUATED" ? r.qualityLabel : "skip", r.qualityStatus === "UNEVALUATED" ? "质量未评" : "skip");
  }
  const legacy = classifyRunRecord(cases[3]!.raw, PID)!;
  assert.equal(legacy.adoptionLabel, "归档候选（非当前手工采纳）");
  const dagOk = classifyRunRecord(cases[5]!.raw, PID)!;
  assert.equal(dagOk.qualityLabel, "质量未评");
  assert.equal(dagOk.adoptionLabel, "未决定采纳");
  assert.equal(dagOk.trainingLabel, "非实训（CPU 工程验证）");
});

test("09C 最近计划预检状态与运行结果分离，预检 READY 无运行不标运行成功", () => {
  const s = buildObjectiveSummary(baseSources({
    plans: [
      {plan_id: "pl-ready-1", plan_digest: DIG_BASE, revision: 1, state: "READY", task_type: "train"},
      {plan_id: "pl-hold-2", plan_digest: DIG_CAND, revision: 2, state: "HOLD", task_type: "data"},
    ],
    runs: [{id: "run-dag-1", plan_id: "pl-ready-1", plan_digest: DIG_BASE, kind: "plan_dag", state: "SUCCEEDED", quality_status: "UNEVALUATED"}],
  }));
  const holdPlan = s.recentPlans.find(p => p.planId === "pl-hold-2")!;
  assert.equal(holdPlan.hasRuns, null, "unconfirmed sample match must be null, never asserted unexecuted");
  assert.ok(holdPlan.runCheckNote.includes("未确认"));
  assert.equal(holdPlan.preflightBlocked, true);
  assert.ok(holdPlan.preflightLabel.includes("非运行结果"));
  const readyPlan = s.recentPlans.find(p => p.planId === "pl-ready-1")!;
  assert.equal(readyPlan.hasRuns, true);
  assert.ok(readyPlan.latestRun?.explicitSuccess);
  assert.equal(readyPlan.latestRun?.qualityStatus, "UNEVALUATED");
  assert.ok(s.recentPlans[0]?.planHref.startsWith(`#/projects/${PID}/plans/${s.recentPlans[0]?.planId}?`));
  assert.ok(s.recentPlans[0]?.planHref.includes("revision=") && s.recentPlans[0]?.planHref.includes("plan_digest="));
  assert.ok(s.blockers.some(b => b.category === "plan" && b.title.includes("HOLD")));
});

test("09C GPU 未观测不推断可用；STALE/HOLD 快照不给 OBSERVED_CUDA；阻塞生成可点击处理动作", () => {
  const sEmpty = buildObjectiveSummary(baseSources());
  assert.equal(sEmpty.gpu.state, "UNKNOWN");
  assert.ok(sEmpty.gpu.workspaceResources.some(r => r.device === "GPU" && r.state === "UNKNOWN"));
  assert.ok(sEmpty.nextActions.some(a => a.page === "environments"));

  const mkEnv = (id: string, snap: Record<string, unknown>) => ({
    project_id: PID, kind: "environment", id, revision: 1, digest: DIG_BASE, ref: ref(id, DIG_BASE),
    name: "env-" + id, transport: "local", connection: {}, created_at: null,
    snapshot_state: snap.state, capability_level: snap.capability_level, stale: snap.stale, latest_snapshot: snap,
  } as unknown as EnvironmentRecord);

  const sStale = buildObjectiveSummary(baseSources({
    environments: [mkEnv("e1", {state: "READY", status: "OBSERVED", cuda_available: true, stale: true, capability_level: "GPU_CUDA", gpu: {devices: [{uuid: "GPU-1", name: "V100"}]}, reasons: []})],
  }));
  assert.equal(sStale.gpu.state, "STALE");

  const sFresh = buildObjectiveSummary(baseSources({
    environments: [mkEnv("e2", {state: "READY", status: "OBSERVED", cuda_available: true, stale: false, capability_level: "GPU_CUDA", gpu: {devices: [{uuid: "GPU-1", name: "V100"}]}, reasons: []})],
    deviceMonitors: [{
      deviceUuid: "GPU-1",
      result: {
        schema_version: 1, scope: "XMODEL_R6_07C_DEVICE_RESOURCE_MONITOR_V1", generated_at: 1, project_id: PID,
        device: {device_uuid: "GPU-1"},
        idle: {idle: true, idle_reason_code: null, idle_reason_label: "无排队任务"},
        queue_summary: {total_items: 0, queued_count: 0, project_queued_count: 0, running_count: 0, paused_count: 0, waiting_external_count: 0},
      } as never,
    }],
  }));
  assert.equal(sFresh.gpu.state, "OBSERVED_CUDA");
  assert.ok(sFresh.gpu.note.includes("非训练执行授权"));

  const sBlock = buildObjectiveSummary(baseSources({
    runs: [{id: "run-wait-9", plan_id: "pl-9", kind: "plan_dag", project_id: PID, state: "WAITING_EXTERNAL", pending: 1,
      handoffs: [{handoff_id: "h1", state: "PENDING"}], quality_status: "UNEVALUATED"}],
  }));
  assert.ok(sBlock.blockers.some(b => b.category === "handoff" && b.severity === "blocking"));
  assert.equal(sBlock.nextActions[0]?.id, "act-resolve-handoff");
  assert.ok(sBlock.nextActions[0]?.href?.includes(`runId`) || sBlock.nextActions[0]?.href?.includes("runs/run-wait-9"));
});

test("09C ObjectiveSummary→下一步操作契约：新项目全动作可执行且经验链正式 templates 路由不链 404", () => {
  const s = buildObjectiveSummary(baseSources());
  assert.equal(s.experience.advisorStatus, "AVAILABLE");
  assert.equal(s.experience.advisorEnabled, true);
  assert.ok(s.experience.advisorHref === `#/projects/${PID}/templates`);
  assert.ok(s.experience.legacyLibraryHref.endsWith(`/legacy/artifacts/${PID}`));
  const ids = s.nextActions.map(a => a.id);
  assert.equal(new Set(ids).size, ids.length, "action ids unique");
  assert.ok(ids.includes("act-save-objective"));
  assert.ok(ids.includes("act-import-first-model"));
  assert.ok(ids.includes("act-create-first-plan"));
  assert.ok(ids.includes("act-check-gpu"));
  assert.ok(ids.includes("act-open-experience-advisor"));
  for (const a of s.nextActions) {
    if (a.kind === "navigate_hash") {
      assert.ok(a.href && (a.href.startsWith("#") || a.href.startsWith("?")), `hash action ${a.id} has internal href`);
      if (a.href) assert.ok(!/^https?:\/\//i.test(a.href) && !a.href.startsWith("//"), "internal only");
    }
    if (a.href) {
      assert.ok(!a.href.includes("/experience-advisor"), "no 09B HTTP API links");
      assert.ok(!a.href.includes("#/experience") && !a.href.includes("/experience/"), "no unmounted experience routes");
    }
  }
  // Pure derivation determinism
  const again = deriveNextActions(Object.assign({}, s, {nextActions: undefined as never}));
  assert.deepEqual(again, deriveNextActions(s));
});

// ---------- 2. Legacy & modern route continuation ----------

test("09C 旧链接解析：hash 内 query、?page、hash 无斜杠、已退役别名均保留项目/页/对象", () => {
  assert.deepEqual(parseStudioRouteWithLegacy("", "?page=evaluation&project=p1"), {page: "legacy", project: "p1", legacyPage: "evaluation"});
  assert.deepEqual(parseStudioRouteWithLegacy("#runs", "?project=p1"), {page: "legacy", project: "p1", legacyPage: "runs"});
  assert.deepEqual(parseStudioRouteWithLegacy("#runs?project=p1&runId=r-1", ""), {page: "legacy", project: "p1", legacyPage: "runs"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/legacy/runs/p1?runId=r-1", ""), {page: "legacy", project: "p1", legacyPage: "runs"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/projects/p1/plans?planId=pl1&runId=r1", ""), {page: "plans", project: "p1", legacyPage: "projects"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/projects/p1/datasets?role=FIT", ""), {page: "datasets", project: "p1", legacyPage: "projects"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/datasets/p1", ""), {page: "legacy", project: "p1", legacyPage: "data"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/templates/p1", ""), {page: "legacy", project: "p1", legacyPage: "recipes"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/plans/p1", ""), {page: "legacy", project: "p1", legacyPage: "runs"});
  assert.deepEqual(parseStudioRouteWithLegacy("#/legacy/artifacts/p2", ""), {page: "legacy", project: "p2", legacyPage: "artifacts"});
  assert.equal(parseStudioRouteWithLegacy("#/projects/new/home").project, null);
  assert.equal(parseStudioRouteWithLegacy("#/projects/%E0%A4%A/models").project, null);

  // Experience legacy/modern intent lands on the real mounted legacy artifacts experience page (never 404 / never unmounted 09B).
  for (const [h, s] of [["", "?page=experience&project=p1"], ["#/experience/p1", ""], ["#/legacy/experience/p1", ""], ["#/projects/p1/experience", ""]]) {
    const r = parseStudioRouteWithLegacy(h, s);
    assert.deepEqual(r, {page: "legacy", project: "p1", legacyPage: "artifacts"});
  }
});

test("09C 深链上下文保留对象/筛选/returnTo；execution deep link 与 RunWorkbench 完全互操作", () => {
  const ctx = extractDeepLinkContext("#/legacy/data/p1?version_id=v-123&role=FIT&returnTo=%23%2Fprojects%2Fp1%2Fhome", "?extra=1");
  assert.equal(ctx.projectId, "p1");
  assert.equal(ctx.datasetId, "v-123");
  assert.equal(ctx.role, "FIT");
  assert.equal(ctx.returnTo, "#/projects/p1/home");
  assert.ok(ctx.mergedSearch.includes("extra=1") && ctx.mergedSearch.includes("version_id=v-123"));

  // Unsafe returnTo rejected (no open redirect).
  assert.equal(extractDeepLinkContext("#/legacy/runs/p1?returnTo=https://evil.example/x", "").returnTo, null);
  assert.equal(extractDeepLinkContext("#/legacy/runs/p1?returnTo=javascript:alert(1)", "").returnTo, null);
  assert.equal(extractDeepLinkContext("#/legacy/runs/p1?returnTo=//evil.example", "").returnTo, null);

  // Dataset path object from lineage href preserved.
  const dctx = extractDeepLinkContext(`#/projects/${PID}/datasets/ds-zhmy`, "");
  assert.equal(dctx.route.page, "datasets");
  assert.equal(dctx.datasetId, "ds-zhmy");

  // Modern plan/run/task deep link generated by buildExecutionDeepLink is accepted by both parsers.
  const link = buildExecutionDeepLink({projectId: PID, planId: "pl-1", runId: "run-9", taskId: "node A", attempt: 2});
  const li = link.indexOf("#");
  const builtHash = link.slice(li);
  const sRoute = parseStudioRouteWithLegacy(builtHash, "");
  assert.equal(sRoute.page, "plans");
  assert.equal(sRoute.project, PID);
  const pExec = parseExecutionDeepLink({hash: builtHash, search: ""});
  assert.deepEqual(pExec, {projectId: PID, planId: "pl-1", runId: "run-9", taskId: "node A", attempt: 2});

  // Legacy link with query only before hash also yields mergedSearch for 08A panel.
  assert.equal(mergedLocationSearch("#/legacy/evaluation/p1", "?eval_id=ev123&source=library"), "?eval_id=ev123&source=library");
  assert.equal(mergedLocationSearch("#/legacy/evaluation/p1?eval_id=ev123&source=library", ""), "?eval_id=ev123&source=library");
});

// ---------- 3. Summary HTTP client composition contract (explicit mock fetcher) ----------

function jsonRes(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {status, headers: {"content-type": "application/json"}});
}

test("09C SummaryClient 只发起既有生产只读 GET，首页不预取 /experience-advisor，各分区故障隔离且跨项目拒绝", async () => {
  const called: string[] = [];
  const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    called.push(`${init?.method ?? "GET"} ${url}`);
    if (url.includes("/candidate-models")) return jsonRes({detail: "boom"}, 500);
    if (url.endsWith("/models")) return jsonRes({items: []});
    if (url.includes("/evaluation/runs")) return jsonRes({items: [{evaluation_id: "ev-x", project_id: PID_B, decision: "RETAIN_BASELINE"}]});
    if (url.endsWith("/plans") || url.includes("/plans?")) return jsonRes({items: [], next: null, project_id: PID});
    if (url.endsWith("/runs")) return jsonRes([]);
    if (url.includes("/environments?")) return jsonRes({items: [], next: null});
    throw new Error("unexpected fetch: " + url);
  }) as typeof fetch;

  const client = createSummaryHttpClient(fakeFetch);
  const data = await client.loadSources(PID);
  assert.ok(called.length >= 6, "core sources queried");
  for (const c of called) {
    assert.ok(c.startsWith("GET "), `GET only, got ${c}`);
    assert.ok(!c.includes("experience-advisor"), `must not call 09B advisor, got ${c}`);
    assert.ok(c.includes(`/projects/${PID}`) || c.endsWith(`/runs`), `project-scoped path: ${c}`);
  }
  assert.ok(data.errors.adoption, "candidate-models 500 recorded in adoption error");
  assert.equal(data.candidateOverview, null);
  assert.ok(data.errors.comparison?.includes("跨项目"), "cross-project evaluation item rejected");
  assert.equal(data.evaluationRuns, null);
  assert.equal(data.errors.gpu, undefined);

  // Pure summary keeps failure != empty/none distinction and still builds remaining sections.
  const s = buildObjectiveSummary({
    ...baseSources(), candidateOverview: data.candidateOverview, adoptedDetail: data.adoptedDetail,
    modelSummaries: data.modelSummaries, evaluationRuns: data.evaluationRuns, plans: data.plans, runs: data.runs,
    environments: data.environments, deviceMonitors: data.deviceMonitors, errors: data.errors,
  });
  assert.equal(s.adoptedModel.headline, "已采用模型读取失败（未知）");
  assert.notEqual(s.adoptedModel.headline, "无已采用模型");
  assert.equal(s.comparison.keepBaseline, true);
  assert.equal(s.comparison.available, false);
  assert.ok(s.nextActions.length > 0);
});

test("09C SummaryClient 拒绝 SPA HTML 回退响应（非 JSON 不当数据）", async () => {
  const fakeFetch = (async () => new Response("<!doctype html><html></html>", {status: 200, headers: {"content-type": "text/html"}})) as typeof fetch;
  const client = createSummaryHttpClient(fakeFetch);
  const data = await client.loadSources(PID);
  assert.ok(data.errors.adoption);
  assert.ok(data.errors.models);
  assert.ok(data.errors.comparison);
  assert.ok(data.errors.gpu);
});

// ---------- 4. SSR render checks (zero fetch in render) ----------

function ssrSummary(overrides: Partial<SummarySources> = {}): ObjectiveSummary {
  return buildObjectiveSummary(baseSources(overrides));
}

test("09C SSR：首页仪表盘渲染目标/最佳/对照/最近计划/GPU阻塞/下一步/经验正式入口与互跳 testid，且不链 09B API", () => {
  const summary = ssrSummary({
    plans: [{plan_id: "pl-exp-1", plan_digest: DIG_CAND, revision: 1, state: "READY", task_type: "data"}],
  });
  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID, name: "09C测试项目A", domain: "translation"},
    objective: null,
    workspaceResources: [],
    onNavigatePage: () => undefined,
    onFocusObjective: () => undefined,
    initialSummary: summary,
  }));
  for (const tid of [
    "summary-objective-card", "summary-adopted-card", "adopted-model-none", "summary-comparison-card",
    "keep-baseline-banner", "summary-gpu-card", "summary-blocker-list", "summary-plans-card",
    "summary-experience-card", "experience-advisor-status-tag", "experience-advisor-entry-btn",
    "plan-experience-entry-btn", "cross-link-experience-advisor", "legacy-experience-library-btn",
    "next-actions-list", "summary-cross-nav-card", "cross-link-models", "cross-link-datasets", "cross-link-legacy-experience",
  ]) {
    assert.ok(html.includes(`data-testid="${tid}"`), `SSR contains testid ${tid}`);
  }
  assert.ok(html.includes("无已采用模型"));
  assert.ok(html.includes("正式入口可用"));
  assert.ok(!html.includes("修复中 · 暂不可用"));
  assert.ok(!html.includes("/experience-advisor"), "never links to 09B HTTP API route");
  assert.ok(!html.includes('data-testid="experience-advisor-panel"'), "formal panel itself is NOT mounted on home");
  const btnIdx = html.indexOf('data-testid="experience-advisor-entry-btn"');
  const tagStart = html.lastIndexOf("<a", btnIdx);
  const tagEnd = html.indexOf("</a>", btnIdx);
  const btnHtml = html.slice(tagStart, tagEnd);
  assert.ok(!btnHtml.includes("ant-btn-disabled") && !btnHtml.includes('aria-disabled="true"'), "available experience button is not disabled");
  assert.ok(btnHtml.includes(`href="#/projects/${PID}/templates"`), "href goes to formal panel route with project");
});

test("09C SSR：跨项目采纳内容不进入 HTML；保留基线标签在 HTML 可见", () => {
  const foreignRef = ref("foreign-xyz", DIG_OTHER, 1, PID_B);
  const summary = ssrSummary({
    candidateOverview: emptyOverview({
      adoption: {slot: "default", adoption_seq: 1, current: {decision: "ADOPT", ref: foreignRef}, adopted_ref: foreignRef, history: [], auto_adopted: false} as never,
    }),
    evaluationRuns: [{
      evaluation_id: "ev-r", outcome: "DEGRADED", decision: "RETAIN_BASELINE", comparable: true,
      baseline_model_digest: DIG_BASE, retained_model_digest: DIG_BASE, adoption: "NOT_DETERMINED",
    }],
    modelSummaries: [modelSummary("m-base", "my-true-baseline", DIG_BASE)],
  });
  const html = renderToStaticMarkup(React.createElement(ObjectiveSummaryDashboard, {
    project: {id: PID, name: "P", domain: "translation"}, objective: null, workspaceResources: [],
    onNavigatePage: () => undefined, onFocusObjective: () => undefined, initialSummary: summary,
  }));
  assert.ok(!html.includes("foreign-xyz"), "foreign project model id never rendered");
  assert.ok(html.includes("my-true-baseline"), "retained baseline model label rendered");
  assert.ok(html.includes("无达标候选保留基线"));
});

test("09C SSR：App 保持 01C 必需标签与草案挂载，ToolWorkspace 展示旧深链上下文与 returnTo", () => {
  const client = {workspace: async () => ({projects: [], resources: [], capabilities: {}}), createProject: async () => { throw Error("not used"); }};
  const appHtml = renderToStaticMarkup(React.createElement(App, {client}));
  for (const label of ["工作台", "模型库", "数据集", "训练模板", "执行计划", "训练环境", "设置", "从目标开始 · 可接续草案"]) {
    assert.ok(appHtml.includes(label), `App SSR contains ${label}`);
  }

  const tools = new Proxy({}, {get: () => async () => ({})}) as never;
  const factory = {} as never;
  const prevSs = (globalThis as Record<string, unknown>).sessionStorage;
  const mem = new Map<string, string>();
  (globalThis as Record<string, unknown>).sessionStorage = {
    getItem: (k: string) => mem.get(k) ?? null,
    setItem: (k: string, v: string) => { mem.set(k, String(v)); },
    removeItem: (k: string) => { mem.delete(k); },
  };
  let wsHtml = "";
  let runsHtml = "";
  try {
    wsHtml = renderToStaticMarkup(React.createElement(ToolWorkspace, {
      project: "p1", page: "artifacts", client: tools, factory,
      locationOverride: {hash: "#/legacy/artifacts/p1?run_id=run-77&role=FIT&returnTo=%23%2Fprojects%2Fp1%2Fhome", search: ""},
    }));
    runsHtml = renderToStaticMarkup(React.createElement(ToolWorkspace, {
      project: "p1", page: "runs", client: tools, factory,
      locationOverride: {hash: "#/legacy/runs/p1?run_id=run-77", search: ""},
    }));
  } finally {
    if (prevSs === undefined) delete (globalThis as Record<string, unknown>).sessionStorage;
    else (globalThis as Record<string, unknown>).sessionStorage = prevSs;
  }
  assert.ok(wsHtml.includes('data-testid="tool-continuation-bar"'));
  assert.ok(wsHtml.includes('data-testid="ctx-tag-run"'));
  assert.ok(wsHtml.includes("run-77"));
  assert.ok(wsHtml.includes('data-testid="deep-link-return-to"'));
  assert.ok(wsHtml.includes("#/projects/p1/home"), "safe returnTo target rendered");
  // Runs page mounts ToolWorkspace continuation as before (neighbour regression).
  assert.ok(runsHtml.includes('data-testid="tool-continuation-bar"'));
});
