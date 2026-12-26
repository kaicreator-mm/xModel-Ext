/**
 * R6 09C ObjectiveSummary read model and ObjectiveSummary -> next-action contract (L3 §09C).
 *
 * Pure functions only (no fetch / DOM / Date.now side effects; timestamps are taken from
 * server payloads). Design rules from L2 & L3:
 * - Training execution, evaluation completeness, quality, manual adoption and deployment
 *   are reported as separate dimensions, never collapsed into one "success".
 * - "Best adopted model" comes ONLY from explicit manual adoption (`candidate_adoption`
 *   slot pointer `adopted_ref` with `current.decision === "ADOPT"`); never from model
 *   `is_current`, unadopted candidates or 08A `RECOMMEND_CANDIDATE` (adoption NOT_DETERMINED).
 * - No qualifying candidate keeps baseline (`keepBaseline`); baseline is never auto-replaced.
 * - Legacy UNKNOWN / missing outcome / COMPLETE without explicit SUCCEEDED outcome is never
 *   marked as success.
 * - Homepage links to the formal 09B ExperienceAdvisorPanel mounted on the templates route
 *   (controlled route entry only; homepage itself never calls /experience-advisor APIs).
 */
import type {ObjectiveRecord, Resource} from "../api.ts";
import {buildExperienceAdvisorHref} from "./experienceEntry.ts";
import {buildExecutionDeepLink} from "../api.ts";
import type {EnvironmentRecord} from "../environments/types.ts";
import type {DeviceResourceMonitorResult} from "../environments/resourceEta.ts";
import type {CandidateDetail, CandidateOverview} from "../models/candidateTypes.ts";
import type {ModelSummary} from "../models/types.ts";
import {modelDetailHash} from "../models/route.ts";

export type SummaryRef = {
  projectId: string;
  kind: string;
  id: string;
  revision: number | null;
  digest: string | null;
};

export type ObjectiveSummaryPart = {
  projectId: string;
  projectName: string;
  domainFallback: string;
  verified: boolean;
  loading: boolean;
  errorNote: string | null;
  crossProjectRejected: boolean;
  revision: number;
  digest: string | null;
  persisted: boolean;
  state: string;
  stateLabel: string;
  languages: string[];
  domain: string;
  deployment: string;
  qualityPriorities: string[];
  comparator: SummaryRef | null;
  comparatorNote: string;
  comparatorCrossProject: boolean;
  summaryText: string;
};

export type AdoptedModelSummary = {
  present: boolean;
  verified: boolean;
  headline: string;
  reason: string;
  ref: SummaryRef | null;
  label: string | null;
  modelId: string | null;
  precision: string | null;
  artifactKind: string | null;
  adoptionSeq: number;
  slot: string;
  adoptedSlots: string[];
  note: string | null;
  baseRef: SummaryRef | null;
  baseLabel: string | null;
  metrics: Array<{key: string; value: string}>;
  metricsNote: string;
  qualityQualified: boolean;
  mobileUsable: boolean;
  baseReplaced: boolean;
  boundaryNote: string;
  detailHref: string | null;
  candidateCount: number;
  modelCount: number | null;
  historyCount: number;
};

export type ComparisonSummary = {
  available: boolean;
  unavailableReason: string | null;
  evaluationId: string | null;
  createdAt: string | null;
  outcome: string;
  outcomeLabel: string;
  decision: string;
  decisionLabel: string;
  comparable: boolean | null;
  adoption: string;
  baselineDigest: string | null;
  baselineLabel: string | null;
  recommendedDigest: string | null;
  recommendedLabel: string | null;
  retainedDigest: string | null;
  retainedLabel: string | null;
  metricRecommended: boolean;
  recommendedCurrentlyAdopted: boolean;
  keepBaseline: boolean;
  keepBaselineBanner: string;
  keepBaselineReason: string;
  baselineReplaced: false;
  containsFixtureEvidence: boolean | null;
  evidenceLabel: string;
  realComet: string;
  realGpu: string;
  detailHref: string;
  historyCount: number;
};

export type RunStatusKind =
  | "dag_complete_verified" | "explicit_succeeded" | "complete_unverified"
  | "failed" | "cancelled" | "waiting" | "paused" | "blocked" | "recovery" | "running" | "unknown";

export type RecentRunSummary = {
  id: string;
  planId: string;
  isDag: boolean;
  state: string;
  outcome: string | null;
  statusKind: RunStatusKind;
  statusLabel: string;
  statusColor: string;
  executionEnded: boolean;
  explicitSuccess: boolean;
  unknownNotSuccess: boolean;
  trainingStatus: string | null;
  trainingLabel: string | null;
  qualityStatus: string;
  qualityLabel: string;
  evaluationStatus: string;
  adoptionStatus: string;
  adoptionLabel: string;
  createdAt: number | null;
  blockedTaskCount: number;
  waitTaskCount: number;
  blockReasons: string[];
  waitReasons: string[];
  pendingHandoffCount: number;
  href: string;
  crossProjectRejected?: boolean;
};

export type RecentPlanSummary = {
  planId: string;
  planDigest: string;
  revision: number;
  preflightState: string;
  preflightLabel: string;
  taskType: string | null;
  latestRun: RecentRunSummary | null;
  hasRuns: boolean | null;
  runCheckNote: string;
  preflightBlocked: boolean;
  planHref: string;
  experienceHref: string | null;
};

export type PlanRunState =
  | {status: "has_run"; run: Record<string, unknown>}
  | {status: "none"}
  | {status: "unknown"; error?: string};

export type EnvGpuSummaryItem = {
  id: string;
  name: string;
  transport: string;
  snapshotState: string;
  snapshotStatus: string;
  capabilityLevel: string;
  cudaAvailable: boolean | null;
  stale: boolean;
  gpuNames: string[];
  devices: Array<{uuid: string | null; name: string; memoryGiB: number | null}>;
  reasons: string[];
  hasFreshObservedCuda: boolean;
  statusLabel: string;
  statusColor: string;
};

export type DeviceMonitorSummaryItem = {
  deviceUuid: string;
  error: string | null;
  idle: boolean | null;
  idleReasonCode: string | null;
  idleReasonLabel: string;
  queuedCount: number | null;
  projectQueuedCount: number | null;
  runningCount: number;
};

export type GpuSummary = {
  state: "OBSERVED_CUDA" | "HOLD" | "STALE" | "UNKNOWN";
  stateLabel: string;
  stateColor: string;
  note: string;
  environmentCount: number | null;
  freshCudaEnvironmentCount: number;
  staleEnvironmentCount: number;
  items: EnvGpuSummaryItem[];
  deviceMonitors: DeviceMonitorSummaryItem[];
  workspaceResources: Resource[];
};

export type BlockerItem = {
  id: string;
  category: "gpu" | "run" | "handoff" | "recovery" | "plan" | "objective" | "adoption" | "data";
  severity: "blocking" | "warning" | "info";
  severityLabel: string;
  title: string;
  detail: string;
  href: string | null;
  hrefLabel: string | null;
};

export type NextActionKind =
  | "focus_objective" | "save_objective" | "retry_objective" | "navigate_hash" | "navigate_page";

export type NextAction = {
  id: string;
  priority: number;
  kind: NextActionKind;
  title: string;
  reason: string;
  href: string | null;
  page: string | null;
  primary: boolean;
};

export type ExperienceEntrySummary = {
  advisorStatus: "AVAILABLE" | "UNAVAILABLE";
  advisorBadge: string;
  advisorTitle: string;
  advisorDetail: string;
  advisorEnabled: boolean;
  advisorHref: string | null;
  ledgerNote: string;
  legacyLibraryHref: string;
  legacyLibraryLabel: string;
  legacyLibraryBoundary: string;
};

export function buildExperienceEntrySummary(
  projectId: string,
  opts?: {advisorAvailable?: boolean},
): ExperienceEntrySummary {
  const href = opts?.advisorAvailable === false ? null : buildExperienceAdvisorHref(projectId);
  const enabled = href !== null;
  return {
    advisorStatus: enabled ? "AVAILABLE" : "UNAVAILABLE",
    advisorBadge: enabled ? "正式入口可用" : "暂不可用",
    advisorTitle: "09B 经验检索、建议与模板提取",
    advisorDetail: enabled
      ? "已接入训练模板页的正式 ExperienceAdvisorPanel（支持全局检索与计划内查看）；点击后进入当前项目的训练模板路由，由用户在面板内显式检索、生成建议或提取模板（首页不预取、不自动执行）。"
      : "当前宿主未开放正式经验面板入口或项目不可路由，按钮诚实禁用，不跳转到 404 或不可用地址。",
    advisorEnabled: enabled,
    advisorHref: href,
    ledgerNote: "09A 事实与运行经验由正式面板按需读取；首页只提供项目内路由入口，不在首页发起经验检索请求。",
    legacyLibraryHref: `#/legacy/artifacts/${encodeURIComponent(projectId)}`,
    legacyLibraryLabel: "旧版内置经验库（种子库，非本项目运行事实）",
    legacyLibraryBoundary: "旧入口「产物与经验」可打开既有 EXPERIENCE_LIBRARY 种子库与工程产物查询；其中 SCOPED_SUCCESS 为历史限定范围工程记录，不代表本项目模型达标。",
  };
}

export type SummarySectionErrors = {
  objective?: string | null;
  adoption?: string | null;
  adoptedDetail?: string | null;
  models?: string | null;
  comparison?: string | null;
  plans?: string | null;
  runs?: string | null;
  gpu?: string | null;
};

export type EvalRunListItem = {
  evaluation_id: string;
  created_at?: unknown;
  outcome?: unknown;
  decision?: unknown;
  comparable?: unknown;
  baseline_model_digest?: unknown;
  recommended_model_digest?: unknown;
  retained_model_digest?: unknown;
  adoption?: unknown;
  evidence_class_summary?: unknown;
  real_comet?: unknown;
  real_gpu?: unknown;
};

export type SummarySources = {
  projectId: string;
  projectName: string;
  domainFallback: string;
  workspaceResources: Resource[];
  objective: ObjectiveRecord | null;
  objectiveLoading?: boolean;
  candidateOverview: CandidateOverview | null;
  adoptedDetail: CandidateDetail | null;
  modelSummaries: ModelSummary[] | null;
  evaluationRuns: EvalRunListItem[] | null;
  plans: Array<{plan_id: string; plan_digest: string; revision: number; state: string; task_type: string | null}> | null;
  runs: Array<Record<string, unknown>> | null;
  planRunStates?: Record<string, PlanRunState> | null;
  environments: EnvironmentRecord[] | null;
  deviceMonitors: Array<{deviceUuid: string; result: DeviceResourceMonitorResult | null; error?: string | null}>;
  errors: SummarySectionErrors;
};

export type ObjectiveSummary = {
  projectId: string;
  projectName: string;
  objective: ObjectiveSummaryPart;
  adoptedModel: AdoptedModelSummary;
  comparison: ComparisonSummary;
  recentPlans: RecentPlanSummary[];
  recentRuns: RecentRunSummary[];
  gpu: GpuSummary;
  blockers: BlockerItem[];
  blockerTotalCount: number;
  blockingCount: number;
  experience: ExperienceEntrySummary;
  modelCount: number | null;
  candidateCount: number;
  planTotalShown: number;
  runTotalShown: number;
  errors: SummarySectionErrors;
  nextActions: NextAction[];
};

const KNOWN_RUN_STATES = new Set([
  "SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "QUEUED", "RUNNING", "PENDING",
  "WAITING_EXTERNAL", "PAUSED", "BLOCKED", "HOLD", "RECOVERY_REQUIRED", "INTERRUPTED", "NOT_RUN",
]);

function shortDigest(d: string): string {
  return d.length > 12 ? d.slice(0, 10) + "…" : d;
}

function strOrNull(v: unknown): string | null {
  return typeof v === "string" && v.trim() ? v : null;
}

function safeModelDetailHref(projectId: string, ref: SummaryRef | null, returnTo?: string | null): string | null {
  if (!ref) return null;
  try {
    return modelDetailHash({
      projectId,
      id: ref.id,
      revision: ref.revision !== null && ref.revision >= 1 ? ref.revision : undefined,
      digest: ref.digest && /^[0-9a-f]{64}$/i.test(ref.digest) ? ref.digest : undefined,
      returnTo: returnTo ?? null,
    });
  } catch {
    return null;
  }
}

function toSummaryRef(raw: unknown, expectedProjectId: string): {ref: SummaryRef | null; crossProject: boolean} {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {ref: null, crossProject: false};
  const r = raw as Record<string, unknown>;
  const pid = strOrNull(r.project_id);
  const id = strOrNull(r.id);
  if (!id) return {ref: null, crossProject: false};
  if (pid && pid !== expectedProjectId) return {ref: null, crossProject: true};
  return {
    ref: {
      projectId: pid ?? expectedProjectId,
      kind: strOrNull(r.kind) ?? "model",
      id,
      revision: typeof r.revision === "number" && Number.isInteger(r.revision) ? r.revision : null,
      digest: strOrNull(r.digest),
    },
    crossProject: false,
  };
}

export function buildObjectivePart(
  projectId: string,
  projectName: string,
  domainFallback: string,
  rec: ObjectiveRecord | null,
  readError: string | null = null,
  loading = false,
): ObjectiveSummaryPart {
  // Cross-project record is NEVER displayed under this project's summary.
  if (rec && rec.project_id !== projectId) {
    return {
      projectId, projectName, domainFallback,
      verified: false, loading: false, crossProjectRejected: true,
      errorNote: `目标记录 project_id=${rec.project_id} 与当前项目 ${projectId} 不一致（跨项目拒绝展示，已禁止保存）`,
      revision: 0, digest: null, persisted: false, state: "UNKNOWN",
      stateLabel: "目标跨项目拒绝（未知）",
      languages: [], domain: "未知（跨项目目标已拒绝）", deployment: "未知", qualityPriorities: [],
      comparator: null, comparatorNote: "跨项目目标已拒绝，comparator 不使用", comparatorCrossProject: true,
      summaryText: "目标归属不一致（未知，不展示任何项目目标值）",
    };
  }
  if (loading) {
    return {
      projectId, projectName, domainFallback,
      verified: false, loading: true, crossProjectRejected: false,
      errorNote: null,
      revision: 0, digest: null, persisted: false, state: "LOADING",
      stateLabel: "目标读取中",
      languages: [], domain: "加载中", deployment: "加载中", qualityPriorities: [],
      comparator: null, comparatorNote: "目标读取中，comparator 尚未读取", comparatorCrossProject: false,
      summaryText: "正在读取当前项目目标…",
    };
  }
  if (readError || !rec) {
    const note = readError
      ? `目标读取失败（已清空旧值并禁止保存）：${readError}`
      : "目标尚未读取成功（未知），已禁止保存直到读取完成";
    return {
      projectId, projectName, domainFallback,
      verified: false, loading: false, crossProjectRejected: false,
      errorNote: note,
      revision: 0, digest: null, persisted: false, state: "UNKNOWN",
      stateLabel: readError ? "目标读取失败（未知）" : "目标未读取（未知）",
      languages: [], domain: "未知", deployment: "未知", qualityPriorities: [],
      comparator: null, comparatorNote: "目标未知，comparator 不作推断", comparatorCrossProject: false,
      summaryText: "目标状态未知（未展示目标值，保存已禁用）",
    };
  }
  const o = rec.objective;
  const revision = typeof rec?.revision === "number" ? rec.revision : 0;
  const persisted = Boolean(rec && revision > 0 && rec.digest);
  const comp = toSummaryRef(o?.comparator ?? null, projectId);
  const languages = Array.isArray(o?.languages) ? o.languages.filter(x => typeof x === "string") : [];
  const domain = strOrNull(o?.domain) ?? domainFallback;
  const deployment = strOrNull(o?.deployment) ?? "未指定部署目标";
  const qualityPriorities = Array.isArray(o?.quality_priorities) ? o.quality_priorities.filter(x => typeof x === "string") : [];
  const comparatorNote = comp.crossProject
    ? "目标 comparator 引用指向其他项目，已拒绝展示与使用"
    : comp.ref
      ? `comparator: ${comp.ref.kind}/${comp.ref.id} · r${comp.ref.revision ?? "?"}`
      : "未绑定目标 comparator 引用（comparator=null）";
  const langText = languages.length ? languages.join(" / ") : "未指定语言";
  const summaryText = `${domain} · ${langText} · ${deployment}`;
  return {
    projectId,
    projectName,
    domainFallback,
    verified: true,
    loading: false,
    errorNote: null,
    crossProjectRejected: false,
    revision,
    digest: rec?.digest ?? null,
    persisted,
    state: rec?.state ?? "UNKNOWN",
    stateLabel: persisted ? "已持久化目标版本" : "目标草稿（尚未保存版本）",
    languages,
    domain,
    deployment,
    qualityPriorities,
    comparator: comp.crossProject ? null : comp.ref,
    comparatorNote,
    comparatorCrossProject: comp.crossProject,
    summaryText,
  };
}

export function classifyQualityLabel(qs: string): string {
  switch (qs) {
    case "UNEVALUATED": return "质量未评";
    case "UNKNOWN": return "质量未知（不标成功）";
    case "POSITIVE": return "质量正向（限评测协议）";
    case "NEGATIVE": return "质量负向";
    case "MIXED": return "质量混合（含相反方向）";
    case "INCOMPARABLE": return "质量不可比";
    default: return "质量状态 " + qs;
  }
}

export function classifyAdoptionLabel(as: string): string {
  switch (as) {
    case "NOT_DETERMINED": return "未决定采纳";
    case "ARCHIVED_CANDIDATE": return "归档候选（非当前手工采纳）";
    case "ARCHIVED_NEGATIVE": return "归档负结果（未采纳）";
    case "ARCHIVED_UNEVALUATED": return "归档未评（未采纳）";
    case "ADOPTED": return "已采纳（人工）";
    default: return "采纳状态 " + as;
  }
}

/** Classify a run's execution/quality/adoption dimensions without promoting unknown to success. */
export function classifyRunRecord(raw: Record<string, unknown>, projectId: string): RecentRunSummary | null {
  const id = strOrNull(raw.id) ?? strOrNull(raw.run_id);
  if (!id) return null;
  const isDag = raw.kind === "plan_dag" || raw.scope === "R6_06A_PLAN_DAG" ||
    (Array.isArray(raw.tasks) && typeof raw.plan_digest === "string");
  const state = strOrNull(raw.state) ?? "UNKNOWN";
  const outcome = strOrNull(raw.outcome) ?? strOrNull(raw.run_outcome);
  let statusKind: RunStatusKind = "unknown";
  let statusLabel = `未知状态 ${state}（不标成功）`;
  let statusColor = "default";
  let executionEnded = false;
  let explicitSuccess = false;

  if (state === "SUCCEEDED") {
    statusKind = "explicit_succeeded";
    statusLabel = "执行完成（SUCCEEDED）";
    statusColor = "blue";
    executionEnded = true;
    explicitSuccess = true;
  } else if (state === "COMPLETE") {
    executionEnded = true;
    if (isDag && outcome === "SUCCEEDED") {
      statusKind = "dag_complete_verified";
      statusLabel = "DAG 执行完成（COMPLETE · outcome=SUCCEEDED）";
      statusColor = "blue";
      explicitSuccess = true;
    } else {
      statusKind = "complete_unverified";
      statusLabel = isDag
        ? `运行结束 COMPLETE（outcome=${outcome ?? "未知"}，未见显式 SUCCEEDED）`
        : "工程流程结束 COMPLETE（旧记录不按质量成功计）";
      statusColor = "default";
      explicitSuccess = false;
    }
  } else if (state === "FAILED") {
    statusKind = "failed"; statusLabel = "执行失败 FAILED"; statusColor = "error"; executionEnded = true;
  } else if (state === "CANCELLED") {
    statusKind = "cancelled"; statusLabel = "已取消 CANCELLED"; statusColor = "default"; executionEnded = true;
  } else if (state === "WAITING_EXTERNAL") {
    statusKind = "waiting"; statusLabel = "等待外部回传 WAITING_EXTERNAL"; statusColor = "warning";
  } else if (state === "PAUSED") {
    statusKind = "paused"; statusLabel = "已暂停 PAUSED"; statusColor = "warning";
  } else if (state === "BLOCKED" || state === "HOLD") {
    statusKind = "blocked"; statusLabel = "阻塞 " + state; statusColor = "warning";
  } else if (state === "RECOVERY_REQUIRED" || state === "INTERRUPTED") {
    statusKind = "recovery"; statusLabel = "中断/需恢复 " + state; statusColor = "error";
  } else if (state === "QUEUED" || state === "RUNNING" || state === "PENDING") {
    statusKind = "running"; statusLabel = "在途 " + state; statusColor = "processing";
  } else if (!KNOWN_RUN_STATES.has(state) || state === "NOT_RUN" || state === "UNKNOWN") {
    statusKind = "unknown";
    statusLabel = `旧/未确认状态 ${state}（不标成功）`;
    statusColor = "default";
  }

  const qualityStatus = strOrNull(raw.quality_status) ?? (isDag ? "UNEVALUATED" : "UNKNOWN");
  const evaluationStatus = strOrNull(raw.evaluation_status) ?? (isDag ? "UNEVALUATED" : "UNKNOWN");
  const adoptionStatus = strOrNull(raw.adoption_status) ?? "NOT_DETERMINED";
  const trainingStatus = strOrNull(raw.training_status);
  let trainingLabel: string | null = null;
  if (trainingStatus === "NOT_TRAINING_CPU_ENGINEERING") trainingLabel = "非实训（CPU 工程验证）";
  else if (trainingStatus && !isDag) trainingLabel = `旧记录 training_status=${trainingStatus}（不推断实训）`;
  else if (trainingStatus) trainingLabel = `training_status=${trainingStatus}（不推断实训资格）`;

  const tasks = Array.isArray(raw.tasks) ? raw.tasks.filter(t => t && typeof t === "object") as Array<Record<string, unknown>> : [];
  const blockReasons: string[] = [];
  const waitReasons: string[] = [];
  let blockedTaskCount = 0;
  let waitTaskCount = 0;
  for (const t of tasks) {
    const br = strOrNull(t.block_reason);
    const wr = strOrNull(t.wait_reason);
    if (br) { blockedTaskCount += 1; if (blockReasons.length < 4) blockReasons.push(br); }
    if (wr) { waitTaskCount += 1; if (waitReasons.length < 4) waitReasons.push(wr); }
  }
  const handoffs = Array.isArray(raw.handoffs) ? raw.handoffs.filter(h => h && typeof h === "object") as Array<Record<string, unknown>> : [];
  const pendingHandoffCount = handoffs.filter(h => String(h.state ?? "").toUpperCase() === "PENDING").length;

  const href = isDag
    ? buildExecutionDeepLink({projectId, runId: id})
    : `#/legacy/artifacts/${encodeURIComponent(projectId)}?run_id=${encodeURIComponent(id)}`;

  return {
    id,
    planId: strOrNull(raw.plan_id) ?? "",
    isDag,
    state,
    outcome,
    statusKind,
    statusLabel,
    statusColor,
    executionEnded,
    explicitSuccess,
    unknownNotSuccess: !explicitSuccess,
    trainingStatus,
    trainingLabel,
    qualityStatus,
    qualityLabel: classifyQualityLabel(qualityStatus),
    evaluationStatus,
    adoptionStatus,
    adoptionLabel: classifyAdoptionLabel(adoptionStatus),
    createdAt: typeof raw.created_at === "number" && Number.isFinite(raw.created_at) ? raw.created_at : null,
    blockedTaskCount,
    waitTaskCount,
    blockReasons,
    waitReasons,
    pendingHandoffCount,
    href,
  };
}

function outcomeLabel08a(outcome: string): string {
  switch (outcome) {
    case "IMPROVED": return "指标改善（限该协议）";
    case "DEGRADED": return "指标退化";
    case "NO_GAIN": return "无收益";
    case "HARD_CONSTRAINT_FAILED": return "硬约束未通过";
    case "PARTIAL_IMPROVEMENT": return "部分方向改善（非全向达标）";
    case "PENDING_REVIEW": return "语义/人工待审";
    case "INCOMPARABLE": return "协议/条件不可比";
    default: return "结果未知或未分类 " + outcome;
  }
}

function decisionLabel08a(decision: string): string {
  switch (decision) {
    case "RECOMMEND_CANDIDATE": return "指标推荐候选（不等于已采纳）";
    case "RETAIN_BASELINE": return "保留基线（RETAIN_BASELINE）";
    case "HOLD": return "暂缓晋级（HOLD）";
    default: return "决策未知 " + decision + "（按不晋级处理）";
  }
}

export function buildComparisonSummary(
  projectId: string,
  runs: EvalRunListItem[] | null,
  labelForDigest: (d: string | null) => string | null,
  unavailableReason: string | null,
  currentAdopted?: {present: boolean; verified: boolean; digest: string | null},
): ComparisonSummary {
  const list = (runs ?? []).filter(r => r && typeof r.evaluation_id === "string");
  const first = list[0] ?? null;
  const detailHref = first
    ? `?source=library&eval_id=${encodeURIComponent(first.evaluation_id)}#/legacy/evaluation/${encodeURIComponent(projectId)}`
    : `?source=library&scenario=bidirectional_improve#/legacy/evaluation/${encodeURIComponent(projectId)}`;
  if (!first) {
    return {
      available: false,
      unavailableReason,
      evaluationId: null,
      createdAt: null,
      outcome: "UNKNOWN",
      outcomeLabel: "尚无对照评测",
      decision: "NONE",
      decisionLabel: "尚无选优决策",
      comparable: null,
      adoption: "NOT_DETERMINED",
      baselineDigest: null,
      baselineLabel: null,
      recommendedDigest: null,
      recommendedLabel: null,
      retainedDigest: null,
      retainedLabel: null,
      metricRecommended: false,
      recommendedCurrentlyAdopted: false,
      keepBaseline: true,
      keepBaselineBanner: "无达标候选对照记录，保留基线/现状",
      keepBaselineReason: unavailableReason
        ? "08A 评测列表读取失败，不能推断候选达标；保留基线/现状不替换"
        : "尚无 08A 独立评测对照记录；未证明候选达标或优于基线，保留基线/现状",
      baselineReplaced: false,
      containsFixtureEvidence: null,
      evidenceLabel: "无评测证据",
      realComet: "UNKNOWN",
      realGpu: "UNKNOWN",
      detailHref,
      historyCount: 0,
    };
  }

  const outcome = strOrNull(first.outcome) ?? "UNKNOWN";
  const decision = strOrNull(first.decision) ?? "UNKNOWN";
  const comparable = typeof first.comparable === "boolean" ? first.comparable : null;
  const adoption = strOrNull(first.adoption) ?? "NOT_DETERMINED";
  const baselineDigest = strOrNull(first.baseline_model_digest);
  const recommendedDigest = strOrNull(first.recommended_model_digest);
  const retainedDigest = strOrNull(first.retained_model_digest) ?? baselineDigest;
  const metricRecommended = decision === "RECOMMEND_CANDIDATE" && outcome === "IMPROVED" && comparable !== false && recommendedDigest !== null;
  const keepBaseline = !metricRecommended;
  const recommendedCurrentlyAdopted = Boolean(
    recommendedDigest && currentAdopted?.present && currentAdopted.verified &&
    currentAdopted.digest && currentAdopted.digest.toLowerCase() === recommendedDigest.toLowerCase(),
  );

  let keepBaselineBanner: string;
  let keepBaselineReason: string;
  if (keepBaseline) {
    keepBaselineBanner = "无达标候选保留基线";
    if (decision === "RETAIN_BASELINE") keepBaselineReason = `08A 决策 RETAIN_BASELINE（outcome=${outcome}）：无达标候选，保留基线，基座未替换。`;
    else if (decision === "HOLD") keepBaselineReason = `08A 决策 HOLD（outcome=${outcome}）：证据不足/待审，保留基线，基座未替换。`;
    else if (comparable === false) keepBaselineReason = `对照协议不可比（comparable=false，decision=${decision}）：不作晋级，保留基线。`;
    else keepBaselineReason = `无达标候选（decision=${decision}，outcome=${outcome}）：不晋级、不替换基线，保留基线。`;
  } else if (recommendedCurrentlyAdopted) {
    keepBaselineBanner = "指标推荐模型已手工采纳（当前采纳指针生效）";
    keepBaselineReason = `该 08A 推荐模型已被当前手工采纳指针采纳（当前采纳指针生效）。08A 记录内 adoption=${adoption} 仅为评估时点快照；采纳记录不自动改写为基座替换（base_replaced=false）。`;
  } else if (!currentAdopted?.present) {
    keepBaselineBanner = "指标推荐候选（未手工采纳，基线未替换）";
    keepBaselineReason = `指标层推荐候选（IMPROVED / RECOMMEND_CANDIDATE），当前槽位尚无生效手工采纳（评估时点 adoption 快照=${adoption}）：未替换基线，可在模型库人工采纳。`;
  } else {
    keepBaselineBanner = "指标推荐候选（未替换当前已采纳模型）";
    keepBaselineReason = `该对照在评估时点给出指标推荐，但当前槽位已另有手工采纳模型（见最佳已采用模型卡）；08A 内 adoption=${adoption} 为评估时点快照，不代表当前采纳状态，亦不自动替换基座（base_replaced=false）。`;
  }

  const fixture = typeof first.evidence_class_summary === "boolean" ? first.evidence_class_summary : null;
  const realComet = typeof first.real_comet === "string" ? first.real_comet : String(first.real_comet ?? "UNKNOWN");
  const realGpu = typeof first.real_gpu === "string" ? first.real_gpu : String(first.real_gpu ?? "UNKNOWN");
  const evidenceLabel = fixture === true
    ? "含工程夹具评测证据（非受保护盲测/非真实模型质量资格）"
    : fixture === false ? "非夹具标记（仍按协议与实机边界核对）" : "证据级别未知（不推断为真实质量）";

  return {
    available: true,
    unavailableReason: null,
    evaluationId: first.evaluation_id,
    createdAt: strOrNull(first.created_at) ?? (typeof first.created_at === "number" ? String(first.created_at) : null),
    outcome,
    outcomeLabel: outcomeLabel08a(outcome),
    decision,
    decisionLabel: decisionLabel08a(decision),
    comparable,
    adoption,
    baselineDigest,
    baselineLabel: labelForDigest(baselineDigest),
    recommendedDigest,
    recommendedLabel: labelForDigest(recommendedDigest),
    retainedDigest: keepBaseline ? retainedDigest : null,
    retainedLabel: keepBaseline ? labelForDigest(retainedDigest) : null,
    metricRecommended,
    recommendedCurrentlyAdopted,
    keepBaseline,
    keepBaselineBanner,
    keepBaselineReason,
    baselineReplaced: false,
    containsFixtureEvidence: fixture,
    evidenceLabel,
    realComet,
    realGpu,
    detailHref,
    historyCount: list.length,
  };
}

function parseEnvGpuItem(rec: EnvironmentRecord): EnvGpuSummaryItem {
  const snap = rec.latest_snapshot ?? null;
  const snapshotState = snap?.state ?? rec.snapshot_state ?? "UNKNOWN";
  const snapshotStatus = snap?.status ?? "UNKNOWN";
  const capabilityLevel = snap?.capability_level ?? rec.capability_level ?? "UNKNOWN";
  const cudaAvailable = snap && typeof snap.cuda_available === "boolean" ? snap.cuda_available : null;
  const stale = snap ? Boolean(snap.stale) : Boolean(rec.stale ?? true);
  const gpuSection = snap?.gpu && typeof snap.gpu === "object" ? snap.gpu as Record<string, unknown> : {};
  const rawDevices = Array.isArray(gpuSection.devices) ? gpuSection.devices : [];
  const devices: Array<{uuid: string | null; name: string; memoryGiB: number | null}> = [];
  for (const d of rawDevices) {
    if (!d || typeof d !== "object") continue;
    const dr = d as Record<string, unknown>;
    const uuid = strOrNull(dr.uuid);
    const name = strOrNull(dr.name) ?? uuid ?? "GPU 设备";
    const bytes = typeof dr.total_memory_bytes === "number" && Number.isFinite(dr.total_memory_bytes) ? dr.total_memory_bytes : null;
    devices.push({uuid, name, memoryGiB: bytes !== null ? Math.round(bytes / (1024 * 1024 * 1024) * 100) / 100 : null});
  }
  const gpuNames = devices.length ? Array.from(new Set(devices.map(d => d.name)))
    : gpuSection.state === "OBSERVED" && strOrNull(gpuSection.name) ? [String(gpuSection.name)] : [];
  const hasFreshObservedCuda = snapshotState === "READY" && snapshotStatus === "OBSERVED" &&
    cudaAvailable === true && !stale && capabilityLevel === "GPU_CUDA";

  let statusLabel = "GPU 状态未知";
  let statusColor = "default";
  if (hasFreshObservedCuda) {
    statusLabel = "快照观测到 CUDA GPU（新鲜）";
    statusColor = "blue";
  } else if (stale && snapshotState !== "UNKNOWN") {
    statusLabel = "环境快照已过期 STALE（不作当前可用）";
    statusColor = "warning";
  } else if (snapshotState === "HOLD" || cudaAvailable === false) {
    statusLabel = "环境 HOLD / 未观测到可用 CUDA";
    statusColor = "warning";
  } else if (snapshotState === "READY" && capabilityLevel !== "GPU_CUDA") {
    statusLabel = "环境 READY（非 GPU_CUDA 能力）";
    statusColor = "default";
  }
  return {
    id: rec.id,
    name: rec.name,
    transport: rec.transport,
    snapshotState,
    snapshotStatus,
    capabilityLevel,
    cudaAvailable,
    stale,
    gpuNames,
    devices,
    reasons: Array.isArray(snap?.reasons) ? snap.reasons.map(String).slice(0, 5) : [],
    hasFreshObservedCuda,
    statusLabel,
    statusColor,
  };
}

export function buildObjectiveSummary(src: SummarySources): ObjectiveSummary {
  const pid = src.projectId;
  const homeHref = `#/projects/${encodeURIComponent(pid)}/home`;
  const objective = buildObjectivePart(pid, src.projectName, src.domainFallback, src.objective, src.errors.objective ?? null, Boolean(src.objectiveLoading));

  // Label lookup: ModelSummary (02A) + candidate overview items (08B). Never invent names.
  const labelsByDigest: Record<string, string> = {};
  const labelsById: Record<string, string> = {};
  for (const item of src.candidateOverview?.items ?? []) {
    if (item.digest) labelsByDigest[item.digest.toLowerCase()] = `${item.model_id} (r${item.revision})`;
    if (item.id) labelsById[item.id] = `${item.model_id} (r${item.revision})`;
  }
  for (const s of src.modelSummaries ?? []) {
    if (s.project_id !== pid) continue;
    const label = s.model_id || s.name;
    if (s.ref?.digest) labelsByDigest[s.ref.digest.toLowerCase()] = label;
    if (s.ref?.id) labelsById[s.ref.id] = label;
  }
  const labelForDigest = (d: string | null): string | null => {
    if (!d) return null;
    return labelsByDigest[d.toLowerCase()] ?? "模型摘要 " + shortDigest(d);
  };

  // -- Adopted model (manual adoption slot pointer only) --
  const adoption = src.candidateOverview?.adoption ?? null;
  const adoptedRefRaw = adoption?.adopted_ref ?? null;
  const current = adoption?.current ?? null;
  const candidateCount = src.candidateOverview?.items?.length ?? 0;
  const modelCount = src.modelSummaries ? src.modelSummaries.length : null;
  const adoptionSlot = adoption?.slot ?? "default";
  const adoptionSeq = adoption?.adoption_seq ?? 0;
  const historyCount = adoption?.history?.length ?? 0;

  let adoptedModel: AdoptedModelSummary;
  const refCheck = toSummaryRef(adoptedRefRaw, pid);
  const refDigest = refCheck.ref?.digest ?? null;
  const matchItem = refCheck.ref
    ? src.candidateOverview?.items.find(i => i.id === refCheck.ref!.id && i.revision === refCheck.ref!.revision) ?? null
    : null;
  const detailRefMismatch = Boolean(
    refCheck.ref && src.adoptedDetail !== null &&
    (src.adoptedDetail.ref.id !== refCheck.ref.id ||
      (refCheck.ref.revision !== null && src.adoptedDetail.ref.revision !== refCheck.ref.revision) ||
      (refDigest && src.adoptedDetail.ref.digest !== refDigest)),
  );
  const decisionMismatch = Boolean(adoptedRefRaw && current && current.decision !== "ADOPT");

  if (src.errors.adoption && !src.candidateOverview) {
    adoptedModel = {
      present: false, verified: false, headline: "已采用模型读取失败（未知）",
      reason: "候选与采纳状态接口读取失败；不能据此断言有或无已采用模型，也未展示猜测结果。",
      ref: null, label: null, modelId: null, precision: null, artifactKind: null,
      adoptionSeq, slot: adoptionSlot, adoptedSlots: [], note: null,
      baseRef: null, baseLabel: null, metrics: [], metricsNote: "未读取", qualityQualified: false,
      mobileUsable: false, baseReplaced: false,
      boundaryNote: "读取失败时不推断模型资格、质量或采纳状态。", detailHref: null,
      candidateCount: 0, modelCount, historyCount,
    };
  } else if (!adoptedRefRaw) {
    adoptedModel = {
      present: false, verified: true, headline: "无已采用模型",
      reason: historyCount > 0
        ? `当前槽位 ${adoptionSlot} 无生效手工采纳（历史决定 ${historyCount} 条，含撤回/拒绝）；候选版本 ${candidateCount} 个。`
        : candidateCount > 0
          ? `已登记候选版本 ${candidateCount} 个，但均未手工采纳（最佳已采用模型为空，不用未采纳候选顶替）。`
          : "当前项目尚无手工采纳的模型；可导入模型或发起 08A 评测选优后人工采纳。",
      ref: null, label: null, modelId: null, precision: null, artifactKind: null,
      adoptionSeq, slot: adoptionSlot, adoptedSlots: [], note: null,
      baseRef: null, baseLabel: null, metrics: [], metricsNote: "无已采用模型，不展示候选指标冒充",
      qualityQualified: false, mobileUsable: false, baseReplaced: false,
      boundaryNote: "采纳与评测、部署分开记录；无手工采纳时首页诚实显示无已采用模型。",
      detailHref: null, candidateCount, modelCount, historyCount,
    };
  } else if (refCheck.crossProject || !refCheck.ref || decisionMismatch) {
    adoptedModel = {
      present: false, verified: false, headline: "采纳记录校验未通过（不展示为有效已采用）",
      reason: refCheck.crossProject
        ? "采纳指针引用其他项目（跨项目），已拒绝展示"
        : decisionMismatch
          ? `采纳指针与当前决定不一致（current.decision=${current?.decision}），不展示为生效采纳`
          : "采纳引用缺少有效模型标识，不展示",
      ref: null, label: null, modelId: null, precision: null, artifactKind: null,
      adoptionSeq, slot: adoptionSlot, adoptedSlots: [], note: null,
      baseRef: null, baseLabel: null, metrics: [], metricsNote: "未展示",
      qualityQualified: false, mobileUsable: false, baseReplaced: false,
      boundaryNote: "跨项目或状态不一致的引用一律不展示、不标成功。", detailHref: null,
      candidateCount, modelCount, historyCount,
    };
  } else {
    const ref = refCheck.ref;
    const detail = detailRefMismatch || src.errors.adoptedDetail ? null : src.adoptedDetail;
    const modelRev = detail?.model_revision && typeof detail.model_revision === "object"
      ? detail.model_revision as Record<string, unknown> : null;
    const modelId = strOrNull(modelRev?.model_id) ?? matchItem?.model_id ?? ref.id;
    const labelBase = labelsByDigest[refDigest ?? ""] ?? labelsById[ref.id] ?? modelId;
    const label = labelBase.includes(`r${ref.revision}`) ? labelBase : `${labelBase} · r${ref.revision}`;
    const baseCandidate = detail?.lineage?.base_ref ?? detail?.derivation?.base_ref ?? matchItem?.base_ref ?? null;
    const baseCheck = toSummaryRef(baseCandidate, pid);
    const baseRef = baseCheck.ref;
    const baseLabel = baseRef
      ? (labelsByDigest[baseRef.digest ?? ""] ?? labelsById[baseRef.id] ?? `基座 ${baseRef.id} r${baseRef.revision ?? "?"}`)
      : null;
    const rawMetrics = (detail?.metrics && typeof detail.metrics === "object" && !Array.isArray(detail.metrics))
      ? detail.metrics as Record<string, unknown>
      : (matchItem?.metrics && typeof matchItem.metrics === "object" ? matchItem.metrics as Record<string, unknown> : {});
    const metricEntries = Object.entries(rawMetrics).slice(0, 4).map(([k, v]) => ({
      key: k,
      value: typeof v === "number" ? String(Math.round(v * 10000) / 10000) : typeof v === "object" ? JSON.stringify(v) : String(v ?? "null"),
    }));
    const precision = strOrNull((detail?.derivation as Record<string, unknown> | undefined)?.precision) ?? matchItem?.precision ?? null;
    const artifactKind = strOrNull(modelRev?.artifact_kind) ?? matchItem?.artifact_kind ?? null;
    const adoptedSlots = Array.isArray(detail?.adopted_in_any_slot) && detail!.adopted_in_any_slot.length
      ? detail!.adopted_in_any_slot.slice() : [adoptionSlot];
    const qQual = Boolean(detail?.quality_qualified ?? false);
    const mUsable = Boolean(detail?.mobile_usable ?? false);
    const bReplaced = Boolean(detail?.base_replaced ?? false);

    adoptedModel = {
      present: true,
      verified: !detailRefMismatch && !src.errors.adoptedDetail,
      headline: detailRefMismatch ? "采纳模型详情摘要校验不一致（未核实部分已隐藏）" : "当前槽位手工采纳模型",
      reason: detailRefMismatch
        ? "采纳指针存在，但详情接口返回的引用与采纳指针不一致；仅展示采纳指针标识，不展示未核实指标。"
        : src.errors.adoptedDetail
          ? "采纳指针有效；模型详情补充信息暂读取失败，已展示指针与列表可核实字段。"
          : "该模型由用户显式手工采纳（manual adoption）；与自动指标推荐分离记录。",
      ref,
      label: detailRefMismatch ? `已采纳版本 ${ref.id} · r${ref.revision}` : label,
      modelId: detailRefMismatch ? ref.id : modelId,
      precision: detailRefMismatch ? null : precision,
      artifactKind: detailRefMismatch ? null : artifactKind,
      adoptionSeq,
      slot: adoptionSlot,
      adoptedSlots,
      note: src.adoptedDetail && !detailRefMismatch && src.adoptedDetail.adoption?.current?.note
        ? String(src.adoptedDetail.adoption.current.note) : null,
      baseRef: detailRefMismatch ? null : baseRef,
      baseLabel: detailRefMismatch ? null : baseLabel,
      metrics: detailRefMismatch ? [] : metricEntries,
      metricsNote: metricEntries.length && !detailRefMismatch
        ? "候选摘要记录的指标（未绑定完整协议时不构成达标证明）"
        : "无已绑定候选指标摘要（采纳不等于质量达标）",
      qualityQualified: qQual,
      mobileUsable: mUsable,
      baseReplaced: bReplaced,
      boundaryNote: "手工采纳不构成质量达标、手机实机可用或 V100 验证资格；模型替换与部署仍须单独显式决定。",
      detailHref: safeModelDetailHref(pid, ref, homeHref),
      candidateCount,
      modelCount,
      historyCount,
    };
  }

  // -- Comparison / keep baseline --
  const comparison = buildComparisonSummary(
    pid,
    src.errors.comparison ? null : src.evaluationRuns,
    labelForDigest,
    src.errors.comparison ?? null,
    {present: adoptedModel.present, verified: adoptedModel.verified, digest: adoptedModel.ref?.digest ?? null},
  );

  // -- Recent runs & plans --
  const runs = (src.runs ?? [])
    .filter(r => r && typeof r === "object")
    .map(r => classifyRunRecord(r, pid))
    .filter((r): r is RecentRunSummary => r !== null);
  const recentRuns = runs.slice(0, 6);

  // Dedupe pinned plan rows by plan_digest (never collapse distinct digests sharing plan_id).
  const seenPlanDigests = new Set<string>();
  const dedupedPlans = (src.plans ?? []).filter(p => {
    if (!p || typeof p.plan_digest !== "string" || !p.plan_digest || seenPlanDigests.has(p.plan_digest)) return false;
    seenPlanDigests.add(p.plan_digest);
    return true;
  });
  const plans: RecentPlanSummary[] = dedupedPlans.slice(0, 5).map(p => {
    const related = runs.find(r => {
      const raw = (src.runs ?? []).find(x => String(x.id ?? x.run_id) === r.id) ?? {};
      return raw.plan_digest === p.plan_digest || raw.plan_revision_id === p.plan_id ||
        raw.expected_plan_digest === p.plan_digest || raw.run_spec_digest === p.plan_digest || (r.planId !== "" && r.planId === p.plan_id);
    }) ?? null;
    const prs = src.planRunStates?.[p.plan_digest];
    let hasRuns: boolean | null = related !== null ? true : null;
    let latestRun = related;
    let runCheckNote = "";
    if (related === null && prs) {
      if (prs.status === "has_run") {
        latestRun = classifyRunRecord(prs.run, pid);
        hasRuns = latestRun ? true : null;
      } else if (prs.status === "none") {
        latestRun = null;
        hasRuns = false;
        runCheckNote = "尚未派发运行（已查询该计划运行列表确认为空）";
      } else {
        latestRun = null;
        hasRuns = null;
        runCheckNote = `运行状态读取失败/未确认（不断言未派发）${prs.error ? "：" + prs.error : ""}`;
      }
    } else if (related === null) {
      // Never assert "unexecuted" from a bounded/truncated global run list.
      hasRuns = null;
      runCheckNote = "未在本次加载运行样本中匹配到（未确认是否从未派发，不作未派发断言）";
    }
    const preflightState = strOrNull(p.state) ?? "UNKNOWN";
    const preflightBlocked = preflightState === "BLOCKED" || preflightState === "HOLD" || preflightState === "FAILED";
    return {
      planId: p.plan_id,
      planDigest: p.plan_digest,
      revision: p.revision,
      preflightState,
      preflightLabel: `预检状态 ${preflightState}（非运行结果）`,
      taskType: strOrNull(p.task_type),
      latestRun,
      hasRuns,
      runCheckNote,
      preflightBlocked,
      planHref: `#/projects/${encodeURIComponent(pid)}/plans/${encodeURIComponent(p.plan_id)}?revision=${encodeURIComponent(String(p.revision))}&plan_digest=${encodeURIComponent(p.plan_digest)}`,
      experienceHref: buildExperienceAdvisorHref(pid),
    };
  });

  // -- GPU & environments --
  const envItems = src.environments ? src.environments.map(parseEnvGpuItem) : [];
  const freshCudaCount = envItems.filter(e => e.hasFreshObservedCuda).length;
  const staleCount = envItems.filter(e => e.stale).length;
  let gpuState: GpuSummary["state"] = "UNKNOWN";
  let gpuStateLabel = "GPU 未观测 / 状态未知";
  let gpuStateColor = "default";
  let gpuNote = "当前环境快照未证明存在新鲜可用的 CUDA GPU；不会推断 GPU 可用，也不会把 CPU 工程结果当成 GPU 结果。";
  if (src.errors.gpu) {
    gpuNote = "训练环境列表读取失败（" + src.errors.gpu + "）；GPU 状态未知，不推断可用。";
  } else if (src.environments && envItems.length === 0) {
    gpuState = "UNKNOWN";
    gpuStateLabel = "未登记训练环境（GPU UNKNOWN）";
    gpuNote = "尚未登记/探测训练环境，GPU 能力未观测；可先到训练环境页登记并探测设备能力。";
  } else if (freshCudaCount > 0) {
    gpuState = "OBSERVED_CUDA";
    gpuStateLabel = `观测到新鲜 CUDA 环境（${freshCudaCount} 个）`;
    gpuStateColor = "blue";
    gpuNote = "环境能力快照观测到新鲜 CUDA（仍非训练执行授权）；实际运行还须通过显式预检、准入与设备租约。";
  } else if (envItems.length > 0 && staleCount === envItems.length) {
    gpuState = "STALE";
    gpuStateLabel = "GPU 环境快照全部过期（STALE）";
    gpuStateColor = "warning";
    gpuNote = "已有环境快照均过期或失效，过期 GPU 能力不作为当前可用依据；请重新探测。";
  } else if (envItems.some(e => e.snapshotState === "HOLD" || e.cudaAvailable === false)) {
    gpuState = "HOLD";
    gpuStateLabel = "环境 HOLD / 未观测到可用 CUDA";
    gpuStateColor = "warning";
    gpuNote = "环境快照为 HOLD 或未观测到 CUDA（含无卡、探测失败或未知原因），不按 GPU 可用处理。";
  }

  const deviceMonitors: DeviceMonitorSummaryItem[] = src.deviceMonitors.map(m => {
    if (!m.result) {
      return {
        deviceUuid: m.deviceUuid, error: m.error ?? "读取失败", idle: null, idleReasonCode: null,
        idleReasonLabel: "读取失败（未知）", queuedCount: null, projectQueuedCount: null, runningCount: 0,
      };
    }
    const r = m.result;
    return {
      deviceUuid: m.deviceUuid, error: null,
      idle: r.idle.idle, idleReasonCode: r.idle.idle_reason_code, idleReasonLabel: r.idle.idle_reason_label,
      queuedCount: r.queue_summary.queued_count, projectQueuedCount: r.queue_summary.project_queued_count,
      runningCount: r.queue_summary.running_count,
    };
  });

  const gpu: GpuSummary = {
    state: gpuState,
    stateLabel: gpuStateLabel,
    stateColor: gpuStateColor,
    note: gpuNote,
    environmentCount: src.environments ? envItems.length : null,
    freshCudaEnvironmentCount: freshCudaCount,
    staleEnvironmentCount: staleCount,
    items: envItems.slice(0, 6),
    deviceMonitors,
    workspaceResources: src.workspaceResources,
  };

  // -- Blockers (explicit, actionable, never silently hidden) --
  const blockers: BlockerItem[] = [];
  if (!objective.verified && !objective.loading) {
    blockers.push({
      id: "objective-unknown", category: "objective", severity: "warning", severityLabel: "目标未知",
      title: objective.crossProjectRejected ? "目标跨项目引用已拒绝（未知）" : "目标读取失败/未读取（未知，已禁保存）",
      detail: objective.errorNote ?? objective.comparatorNote, href: null, hrefLabel: null,
    });
  } else if (objective.verified && objective.revision === 0) {
    blockers.push({
      id: "objective-draft", category: "objective", severity: "info", severityLabel: "提示",
      title: "目标尚未保存为持久版本",
      detail: "当前目标为 DRAFT（revision=0）。可先浏览/建草案，正式计划绑定目标前建议保存目标版本。",
      href: null, hrefLabel: null,
    });
  }
  if (objective.comparatorCrossProject) {
    blockers.push({
      id: "objective-cross-comparator", category: "objective", severity: "warning", severityLabel: "注意",
      title: "目标 comparator 跨项目引用已拒绝",
      detail: objective.comparatorNote, href: null, hrefLabel: null,
    });
  }
  if (!src.errors.gpu) {
    for (const item of envItems) {
      if (item.stale && item.snapshotState !== "UNKNOWN") {
        blockers.push({
          id: `gpu-stale-${item.id}`, category: "gpu", severity: "warning", severityLabel: "注意",
          title: `环境「${item.name}」GPU 快照已过期`,
          detail: `STALE · 采样能力 ${item.capabilityLevel}；需重新探测后再用于 GPU 计划。`,
          href: `#/projects/${encodeURIComponent(pid)}/environments`, hrefLabel: "去环境页处理",
        });
      } else if (item.snapshotState === "HOLD" || item.cudaAvailable === false) {
        blockers.push({
          id: `gpu-hold-${item.id}`, category: "gpu", severity: "warning", severityLabel: "GPU 受限",
          title: `环境「${item.name}」未满足 GPU CUDA 可用（${item.snapshotState}）`,
          detail: item.reasons.length ? item.reasons.slice(0, 3).join("；") : "未观测到可用 CUDA（可能为无 GPU、驱动/权限或探测超时）",
          href: `#/projects/${encodeURIComponent(pid)}/environments`, hrefLabel: "查看环境原因",
        });
      }
    }
  }
  for (const dm of deviceMonitors) {
    if (dm.error) {
      blockers.push({
        id: `gpu-monitor-err-${dm.deviceUuid}`, category: "gpu", severity: "warning", severityLabel: "注意",
        title: `07C 设备监控读取失败（${shortDigest(dm.deviceUuid)}）`,
        detail: dm.error, href: `#/projects/${encodeURIComponent(pid)}/environments`, hrefLabel: "环境详情",
      });
    } else if (dm.idle === false || (dm.queuedCount !== null && dm.queuedCount > 0 && dm.idle !== true)) {
      const waiting = dm.queuedCount !== null && dm.queuedCount > 0;
      blockers.push({
        id: `gpu-queue-${dm.deviceUuid}`, category: "gpu", severity: waiting ? "warning" : "info", severityLabel: waiting ? "排队" : "占用中",
        title: waiting ? `GPU 队列有等待任务（${shortDigest(dm.deviceUuid)}）` : `GPU 租约占用中（${shortDigest(dm.deviceUuid)}）`,
        detail: `${dm.idleReasonLabel}；全局队列 ${dm.queuedCount ?? "未知"} 项（本项目排队 ${dm.projectQueuedCount ?? "未知"}），在途运行 ${dm.runningCount}。物理卡租约跨项目互斥。`,
        href: `#/projects/${encodeURIComponent(pid)}/environments`, hrefLabel: "查看资源队列",
      });
    }
  }
  for (const r of runs) {
    if (r.isDag && r.state === "WAITING_EXTERNAL") {
      blockers.push({
        id: `run-wait-${r.id}`, category: "handoff", severity: "blocking", severityLabel: "阻塞",
        title: `运行 ${shortDigest(r.id)} 等待外部交接回传`,
        detail: `${r.pendingHandoffCount > 0 ? `待处理交接 ${r.pendingHandoffCount} 个 · ` : ""}外部等待期间已封存游标；请进入运行处理 06E 交接或恢复动作。`,
        href: r.href, hrefLabel: "打开运行处理",
      });
    } else if (r.state === "RECOVERY_REQUIRED" || r.state === "INTERRUPTED" || r.statusKind === "recovery") {
      blockers.push({
        id: `run-rec-${r.id}`, category: "recovery", severity: "blocking", severityLabel: "需恢复",
        title: `运行 ${shortDigest(r.id)} 需要恢复核对（${r.state}）`,
        detail: "崩溃/中断后不能凭目录存在推断成功；请进入运行详情核对回执后选择恢复或重试。",
        href: r.href, hrefLabel: "去恢复核对",
      });
    } else if (r.statusKind === "blocked" || r.statusKind === "paused" || r.blockedTaskCount > 0) {
      blockers.push({
        id: `run-block-${r.id}`, category: "run", severity: "blocking", severityLabel: "阻塞",
        title: `运行 ${shortDigest(r.id)} 处于 ${r.state}（含阻塞任务 ${r.blockedTaskCount}）`,
        detail: r.blockReasons.length ? r.blockReasons.join("；") : "任务/运行被阻塞或暂停，未自动推进，未标成功。",
        href: r.href, hrefLabel: "查看阻塞详情",
      });
    } else if (r.unknownNotSuccess && !r.executionEnded && r.statusKind !== "failed" && r.statusKind !== "cancelled" && r.statusKind !== "waiting") {
      blockers.push({
        id: `run-unknown-${r.id}`, category: "run", severity: "warning", severityLabel: "未知状态",
        title: `运行 ${shortDigest(r.id)} 状态未知/未确认（${r.state}）`,
        detail: "旧记录或缺少终态字段的运行不按成功处理，请打开运行详情核对原始回执。",
        href: r.href, hrefLabel: "核对原始记录",
      });
    }
  }
  for (const p of plans) {
    if (p.preflightBlocked) {
      blockers.push({
        id: `plan-preflight-${p.planDigest}`, category: "plan", severity: "warning", severityLabel: "计划预检未过",
        title: `最近计划 ${shortDigest(p.planId)} 预检状态 ${p.preflightState}`,
        detail: "预检未 READY 的计划不能派发执行；请打开计划查看预检阻塞原因。",
        href: p.planHref, hrefLabel: "打开计划",
      });
    }
  }

  const blockingCount = blockers.filter(b => b.severity === "blocking").length;
  const experience: ExperienceEntrySummary = buildExperienceEntrySummary(pid);

  const summaryCore = {
    projectId: pid,
    projectName: src.projectName,
    objective,
    adoptedModel,
    comparison,
    recentPlans: plans,
    recentRuns,
    gpu,
    blockers,
    blockerTotalCount: blockers.length,
    blockingCount,
    experience,
    modelCount,
    candidateCount,
    planTotalShown: plans.length,
    runTotalShown: runs.length,
    errors: src.errors,
  };
  return {...summaryCore, nextActions: deriveNextActions(summaryCore)};
}

/** L3 contract: ObjectiveSummary -> 下一步操作 (deterministic, pure). */
export function deriveNextActions(s: Omit<ObjectiveSummary, "nextActions">): NextAction[] {
  const pid = s.projectId;
  const encPid = encodeURIComponent(pid);
  const actions: NextAction[] = [];
  const push = (a: NextAction) => { if (!actions.some(x => x.id === a.id)) actions.push(a); };

  // 1. Active blockers first (external handoff / recovery / blocked run).
  const handoffBlocker = s.blockers.find(b => b.category === "handoff" && b.href);
  if (handoffBlocker) {
    push({
      id: "act-resolve-handoff", priority: 10, kind: "navigate_hash",
      title: "处理等待回传的外部交接（06E）",
      reason: handoffBlocker.title + "；" + handoffBlocker.detail,
      href: handoffBlocker.href, page: null, primary: true,
    });
  }
  const recoveryBlocker = s.blockers.find(b => b.category === "recovery" && b.href);
  if (recoveryBlocker) {
    push({
      id: "act-recover-run", priority: 15, kind: "navigate_hash",
      title: recoveryBlocker.title,
      reason: recoveryBlocker.detail,
      href: recoveryBlocker.href, page: null, primary: !handoffBlocker,
    });
  }
  const runBlocker = s.blockers.find(b => b.category === "run" && b.href && b.severity === "blocking");
  if (runBlocker) {
    push({
      id: "act-inspect-blocked-run", priority: 18, kind: "navigate_hash",
      title: "查看并解除运行阻塞",
      reason: runBlocker.title,
      href: runBlocker.href, page: null, primary: !handoffBlocker && !recoveryBlocker,
    });
  }

  // 2. Objective draft -> persist objective (never suggest save when objective is unknown/unverified).
  if (!s.objective.verified && !s.objective.loading) {
    push({
      id: "act-retry-objective", priority: 20, kind: "retry_objective",
      title: "重新读取目标（当前目标未知，已禁保存）",
      reason: (s.objective.errorNote ?? "目标读取状态未知") + "；重新读取成功前不会用旧值或他项目目标覆盖。",
      href: null, page: null, primary: false,
    });
  } else if (s.objective.verified && !s.objective.persisted) {
    push({
      id: "act-save-objective", priority: 20, kind: "focus_objective",
      title: "完善并保存目标版本",
      reason: "当前目标为草稿（revision=0）；保存后形成不可变目标版本供计划绑定与经验检索引用。",
      href: null, page: "home", primary: actions.length === 0,
    });
  }

  // 3. GPU / environment blockers -> environment detail.
  if (s.gpu.state !== "OBSERVED_CUDA") {
    push({
      id: "act-check-gpu", priority: 30, kind: "navigate_page",
      title: s.gpu.state === "UNKNOWN" ? "登记并探测训练环境（确认 GPU 状态）" : "处理 GPU 环境阻塞 / 过期快照",
      reason: s.gpu.stateLabel + "。" + s.gpu.note,
      href: null, page: "environments", primary: false,
    });
  }

  // 4. Models / adoption progression.
  if (s.modelCount === 0) {
    push({
      id: "act-import-first-model", priority: 40, kind: "navigate_page",
      title: "导入第一个基础模型",
      reason: "模型库尚无已登记版本。无模型也可浏览与建草案，或先导入基础模型作为基座。",
      href: null, page: "models", primary: false,
    });
  } else if (!s.adoptedModel.present || !s.adoptedModel.verified) {
    push({
      id: "act-adopt-model", priority: 41, kind: "navigate_page",
      title: s.adoptedModel.present ? "核对采纳记录" : "到模型库比较并手工采纳候选",
      reason: s.adoptedModel.present ? s.adoptedModel.reason : "当前无生效已采用模型；" + s.adoptedModel.reason,
      href: null, page: "models", primary: actions.length === 0,
    });
  }

  // 5. Comparison / keep baseline action.
  push({
    id: "act-review-comparison", priority: 50,
    kind: "navigate_hash",
    title: s.comparison.recommendedCurrentlyAdopted
      ? "查看已采纳模型的 08A 对照详情"
      : s.comparison.keepBaseline
        ? "查看基线保留理由与发起对照"
        : s.adoptedModel.present
          ? "查看指标推荐与当前已采纳模型对照"
          : "查看推荐候选对照并决定是否手工采纳",
    reason: s.comparison.keepBaselineBanner + "：" + s.comparison.keepBaselineReason,
    href: s.comparison.detailHref, page: "models", primary: false,
  });

  // 6. Recent plans or create plan.
  if (s.recentPlans.length === 0) {
    push({
      id: "act-create-first-plan", priority: 60, kind: "navigate_page",
      title: "创建模板并形成首个执行计划",
      reason: "尚无固定计划记录。可从模板页生成计划、预检后显式确认派发（不会自动执行）。",
      href: null, page: "templates", primary: false,
    });
  } else {
    const first = s.recentPlans[0]!;
    const planRunText = first.latestRun
      ? " · 最近运行 " + first.latestRun.statusLabel
      : " · " + (first.runCheckNote || "运行状态未确认（不断言未派发）");
    push({
      id: "act-continue-recent-plan", priority: 61, kind: "navigate_hash",
      title: "查看最近计划版本 r" + first.revision + " 详情（" + first.planId.slice(0, 12) + "）",
      reason: first.preflightLabel + planRunText + `；链接携带 revision=${first.revision} 与 plan_digest，目标页版本卡按该 revision 精确加载并核对摘要（通用工作台版本以其自身选择为准）。`,
      href: first.planHref, page: null, primary: false,
    });
  }

  // Cross-entry navigation & experience state (formal advisor linked only when enabled).
  push({
    id: "act-cross-datasets", priority: 80, kind: "navigate_page",
    title: "查看数据集与数据准入",
    reason: "数据质量与准入独立于模型采纳；准入须以显式准入核验回执为准，首页未单独查询准入结果，不作固定值断言。",
    href: null, page: "datasets", primary: false,
  });
  push({
    id: "act-cross-models", priority: 81, kind: "navigate_page",
    title: "返回模型库浏览候选与版本血缘",
    reason: "模型详情可追溯层结构、父模型、训练与试用记录。",
    href: null, page: "models", primary: false,
  });

  if (s.experience.advisorEnabled && s.experience.advisorHref) {
    push({
      id: "act-open-experience-advisor", priority: 84, kind: "navigate_hash",
      title: "打开经验检索、建议与模板提取（正式面板）",
      reason: "进入训练模板页正式 ExperienceAdvisorPanel，按当前项目检索经验与显式操作",
      href: s.experience.advisorHref, page: "templates", primary: false,
    });
  }

  // Also direct legacy experience library jump (real working route, explicitly labelled as seed library).
  push({
    id: "act-legacy-experience-library", priority: 85, kind: "navigate_hash",
    title: "打开旧版内置经验库（非本项目运行事实）",
    reason: s.experience.legacyLibraryBoundary,
    href: s.experience.legacyLibraryHref, page: null, primary: false,
  });

  return actions.sort((a, b) => a.priority - b.priority);
}
