/**
 * R6 09B TypeScript contracts and strict boundary parsers for experience retrieval,
 * advice (`objective+facts -> Advice+refs`), rejection diff and `run -> draft`.
 *
 * Fail-closed invariants on every parsed payload:
 * - project_id (when present) must match the requested project (never render cross-project data);
 * - execution/adoption flags must never claim true (runnable / training_authorized /
 *   execution_started / auto_promote / model_replaced);
 * - `real_llm` stays "NOT_RUN" unless explicitly labeled local provider metadata still
 *   carrying `real_llm === "NOT_RUN"` (real external LLM is NOT_RUN in this build).
 */
export type Dict = Record<string, unknown>;
export type AdviceState = "SUGGESTED" | "UNKNOWN" | "NO_SIMILAR_EVIDENCE";
export const ADVICE_STATES: readonly AdviceState[] = ["SUGGESTED", "UNKNOWN", "NO_SIMILAR_EVIDENCE"] as const;

export const CHAT_FORBIDDEN_KEYS: readonly string[] = [
  "execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell",
] as const;

export class ExperienceAdvisorParseError extends Error {
  readonly code: string;
  constructor(message: string, code = "INVALID_RESPONSE") {
    super(message);
    this.name = "ExperienceAdvisorParseError";
    this.code = code;
  }
}

export function isObj(v: unknown): v is Dict {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function isHex64(v: unknown): v is string {
  return typeof v === "string" && /^[0-9a-f]{64}$/.test(v);
}

function reqStr(o: Dict, k: string): string {
  if (typeof o[k] !== "string") throw new ExperienceAdvisorParseError(`缺少字符串字段 ${k}`);
  return o[k] as string;
}

function reqArr(o: Dict, k: string): unknown[] {
  if (!Array.isArray(o[k])) throw new ExperienceAdvisorParseError(`缺少数组字段 ${k}`);
  return o[k] as unknown[];
}

function reqBool(o: Dict, k: string): boolean {
  if (typeof o[k] !== "boolean") throw new ExperienceAdvisorParseError(`缺少布尔字段 ${k}`);
  return o[k] as boolean;
}

export function findForbiddenChatKey(value: unknown, path = ""): string | null {
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      const hit = findForbiddenChatKey(value[i], `${path}[${i}]`);
      if (hit) return hit;
    }
    return null;
  }
  if (isObj(value)) {
    for (const [k, v] of Object.entries(value)) {
      if (CHAT_FORBIDDEN_KEYS.includes(k)) return path ? `${path}.${k}` : k;
      const hit = findForbiddenChatKey(v, path ? `${path}.${k}` : k);
      if (hit) return hit;
    }
  }
  return null;
}

const AUTHORITY_TRUE_FORBIDDEN = [
  "runnable", "training_authorized", "execution_started", "auto_promote", "auto_execute",
  "auto_apply", "auto_executed", "model_replaced", "training_admission_granted",
  "adoption_authorized", "adoption_granted", "run_authorized", "execution_authorized",
] as const;

export function assertNonExecuting(value: unknown, label: string, projectId?: string): void {
  if (isObj(value)) {
    const expectedPid = (typeof projectId === "string" && projectId) ||
      (typeof value.project_id === "string" && value.project_id) || undefined;
    const walk = (v: unknown, path: string, expected: string | undefined): void => {
      if (Array.isArray(v)) {
        v.forEach((item, i) => walk(item, `${path}[${i}]`, expected));
        return;
      }
      if (!isObj(v)) return;
      if (expected !== undefined && "project_id" in v) {
        if (typeof v.project_id !== "string" || v.project_id !== expected) {
          throw new ExperienceAdvisorParseError(
            `${label} ${path} 携带不一致或非法的 project_id（拒绝跨项目/嵌套串项目展示）`,
            "CROSS_PROJECT_RESPONSE");
        }
      }
      for (const flag of AUTHORITY_TRUE_FORBIDDEN) {
        if (v[flag] === true) {
          throw new ExperienceAdvisorParseError(`${label} ${path} 嵌套携带禁止标志 ${flag}=true`, "AUTHORITY_FLAG_REJECTED");
        }
      }
      if (typeof v.adoption === "string" && v.adoption !== "NOT_DETERMINED") {
        throw new ExperienceAdvisorParseError(`${label} ${path} 携带非预期 adoption=${v.adoption}`, "ADOPTION_FLAG_REJECTED");
      }
      for (const [k, child] of Object.entries(v)) {
        walk(child, path ? `${path}.${k}` : k, expected);
      }
    };
    walk(value, "", expectedPid);
  }
}

// ---------------------------------------------------------------------------
// Domain types (subset of server payload fields typed explicitly; passthrough Dict fields retained)
// ---------------------------------------------------------------------------

export type ObjectiveInput = {
  project_id?: string;
  languages?: string[];
  domain?: string;
  deployment?: string;
  quality_priorities?: string[];
  model?: string | null;
  hardware?: string | null;
  [k: string]: unknown;
};

export type FiltersInput = {
  model?: string;
  language?: string | string[];
  domain?: string;
  hardware?: string;
  deployment?: string;
  outcome?: "POSITIVE" | "NEGATIVE";
  method?: string;
  template_id?: string;
  query?: string;
  [k: string]: unknown;
};

export type Freshness = {
  state: "FRESH" | "STALE" | "UNKNOWN";
  stale: boolean;
  sampled_at?: number | null;
  age_seconds?: number | null;
  ttl_seconds?: number;
  reasons?: string[];
};

export type EvidenceRef = {
  kind: string;
  id?: string;
  digest?: string;
  fact_id?: string;
  fact_digest?: string;
  run_id?: string;
  scorecard_digest?: string;
  decision_digest?: string;
  evaluation_id?: string;
  polarity?: string;
  role?: string;
  usable_for_support?: boolean;
  reason?: string;
  [k: string]: unknown;
};

export type FactSearchItem = {
  kind: string;
  fact_id: string;
  fact_digest: string;
  run_id: string;
  task_id: string;
  status: string;
  polarity: string;
  polarity_kind?: string;
  quality_status?: string | null;
  negative_reasons?: string[];
  candidate_parameters?: Dict;
  facets?: Dict;
  freshness?: Freshness;
  hardware_label?: string;
  plan_id?: string | null;
  plan_digest?: string | null;
  experience_id?: string;
  experience_digest?: string;
  run_outcome?: string;
  [k: string]: unknown;
};

export type RunExpSummary = {
  experience_id: string;
  run_id: string;
  outcome?: string;
  status?: string;
  quality_status?: string | null;
  fact_count?: number;
  has_negative_result?: boolean;
  [k: string]: unknown;
};

export type ScorecardSummary = {
  evaluation_id?: string;
  decision_digest: string;
  outcome: string;
  decision: string;
  comparable?: boolean;
  adoption?: string;
  polarity?: string;
  scorecards?: Array<{scorecard_digest: string; model_digest?: string; label?: string; status?: string}>;
  [k: string]: unknown;
};

export type SearchResult = {
  scope: string;
  project_id: string;
  view_scope: string;
  plan_id: string | null;
  items: FactSearchItem[];
  next: string | null;
  matched_total: number;
  no_similar_experience: boolean;
  notice: string;
  scanned_fact_count: number;
  excluded_count: number;
  exclusion_reason_counts: Record<string, number>;
  stale_matched_count: number;
  run_experiences: RunExpSummary[];
  scorecards: ScorecardSummary[];
  [k: string]: unknown;
};

export type Suggestion = {
  suggestion_id: string;
  suggestion_key: string;
  field: string;
  value: unknown;
  current_value?: unknown;
  distinct_run_count: number;
  sample_count?: number;
  source_run_ids?: string[];
  counterexample_count?: number;
  reason_codes?: string[];
  uncertainty?: {level?: string; reasons?: string[]};
  [k: string]: unknown;
};

export type Hypothesis = {
  field?: string;
  value?: unknown;
  stage?: string;
  distinct_run_count: number;
  required_distinct_runs?: number;
  promoted?: boolean;
  reasons?: string[];
  [k: string]: unknown;
};

export type Advice = {
  scope: string;
  advice_version: string;
  project_id: string;
  advice_digest: string;
  objective_digest: string;
  rejection_scope_digest: string;
  state: AdviceState;
  adoption: string;
  domain_fallback?: boolean;
  domain_fallback_used?: boolean;
  allow_domain_fallback?: boolean;
  no_similar_experience: boolean;
  keep_preset: boolean;
  min_distinct_runs: number;
  suggestions: Suggestion[];
  hypotheses: Hypothesis[];
  parameter_assessments: Record<string, Dict>;
  positive_examples: Dict[];
  counterexamples: Dict[];
  positive_refs: EvidenceRef[];
  negative_refs: EvidenceRef[];
  refs: EvidenceRef[];
  contradictions: Dict[];
  stale_hardware: Dict[];
  rejected_suggestions: Dict[];
  pending_reviews: Dict[];
  reason_codes: string[];
  recommendation_notice: string;
  evaluated_at?: number | null;
  filters?: Dict;
  view_scope?: string;
  plan_id?: string | null;
  llm: {mode?: string; real_llm: string; [k: string]: unknown};
  real_llm: string;
  [k: string]: unknown;
};

export type ChatInfo = {
  session_id: string;
  intent: string;
  revision: number;
  digest: string;
  state: string;
  source: string;
  text?: string;
  messages?: Array<{id: string; role: string; text: string}>;
  execution_started: false;
  training_authorized: false;
  provider_warning?: string | null;
  [k: string]: unknown;
};

export type AdviceEnvelope = {
  advice: Advice;
  chat: ChatInfo | null;
  text?: string | null;
};

export type DiffSummary = {
  before_advice_digest: string;
  after_advice_digest: string;
  digest_changed: boolean;
  state: {before: string; after: string; changed: boolean};
  keep_preset: {before: boolean; after: boolean; changed: boolean};
  suggestions: {before_count: number; after_count: number; removed: Array<{suggestion_key?: string}>};
  parameters: Record<string, {before_value: unknown; after_value: unknown; changed: boolean}>;
  changed_fields: string[];
  evidence_preserved: boolean;
  [k: string]: unknown;
};

export type RejectResult = {
  decision: {decision_id: string; reason: string; suggestion_key?: string | null; [k: string]: unknown};
  before: Advice;
  after: Advice;
  diff: DiffSummary;
  chat: ChatInfo | null;
  chat_session_id?: string;
  facts_unchanged: boolean;
  replayed: boolean;
  execution_started: false;
  [k: string]: unknown;
};

export type DecisionItem = {
  decision_id: string;
  reason: string;
  suggestion_key?: string | null;
  created_at?: number;
  [k: string]: unknown;
};

export type ExtractResult = {
  scope: string;
  project_id: string;
  run_id: string;
  valid: boolean;
  validation: {valid: boolean; errors?: unknown[]; diagnostics?: unknown[]; [k: string]: unknown};
  template: Dict;
  chat_proposal: Dict;
  removed_fields: Array<{path: string; key?: string | null; category: string; reason?: string}>;
  removed: string[];
  redaction_summary: {counts_by_category: Record<string, number>; total_removed: number};
  unbound_fields: string[];
  evidence_refs: EvidenceRef[];
  chat: ChatInfo | null;
  saved_template: Dict | null;
  template_ref: Dict | null;
  [k: string]: unknown;
};

export type PlanLite = {plan_id: string; plan_digest?: string; revision?: number; title?: string};
export type RunLite = {run_id: string; state?: string; plan_id?: string};
export type ObjectiveRecordLite = {project_id?: string; revision?: number; digest?: string | null; objective: ObjectiveInput};

// ---------------------------------------------------------------------------
// Strict parsers
// ---------------------------------------------------------------------------

export function parseSearchResult(raw: unknown, projectId?: string): SearchResult {
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("检索响应不是对象");
  const pidVal = raw.project_id;
  if (typeof pidVal !== "string" || !pidVal.trim()) {
    throw new ExperienceAdvisorParseError("响应缺少非空 project_id", "MISSING_PROJECT_ID");
  }
  const pidRaw = pidVal.trim();
  if (!pidRaw) throw new ExperienceAdvisorParseError("检索响应缺少非空 project_id", "MISSING_PROJECT_ID");
  assertNonExecuting(raw, "search", projectId ?? pidRaw);
  const scope = reqStr(raw, "scope");
  if (scope !== "R6_09B_EXPERIENCE_SEARCH") throw new ExperienceAdvisorParseError(`未知检索 scope: ${scope}`);
  const items = reqArr(raw, "items");
  for (const it of items) {
    if (!isObj(it) || typeof it.fact_id !== "string" || typeof it.run_id !== "string") {
      throw new ExperienceAdvisorParseError("检索条目缺少 fact_id/run_id");
    }
  }
  const reasonCounts = isObj(raw.exclusion_reason_counts) ? (raw.exclusion_reason_counts as Record<string, number>) : {};
  return {
    ...(raw as SearchResult),
    scope,
    project_id: pidRaw,
    view_scope: typeof raw.view_scope === "string" ? raw.view_scope : "global",
    plan_id: typeof raw.plan_id === "string" ? raw.plan_id : null,
    items: items as FactSearchItem[],
    next: typeof raw.next === "string" ? raw.next : null,
    matched_total: typeof raw.matched_total === "number" ? raw.matched_total : items.length,
    no_similar_experience: reqBool(raw, "no_similar_experience"),
    notice: typeof raw.notice === "string" ? raw.notice : "",
    scanned_fact_count: typeof raw.scanned_fact_count === "number" ? raw.scanned_fact_count : items.length,
    excluded_count: typeof raw.excluded_count === "number" ? raw.excluded_count : 0,
    exclusion_reason_counts: reasonCounts,
    stale_matched_count: typeof raw.stale_matched_count === "number" ? raw.stale_matched_count : 0,
    run_experiences: Array.isArray(raw.run_experiences) ? (raw.run_experiences as RunExpSummary[]) : [],
    scorecards: Array.isArray(raw.scorecards) ? (raw.scorecards as ScorecardSummary[]) : [],
  };
}

export function parseAdvice(raw: unknown, projectId?: string): Advice {
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("advice 不是对象");
  const pidVal = raw.project_id;
  if (typeof pidVal !== "string" || !pidVal.trim()) {
    throw new ExperienceAdvisorParseError("响应缺少非空 project_id", "MISSING_PROJECT_ID");
  }
  const pidRaw = pidVal.trim();
  if (!pidRaw) throw new ExperienceAdvisorParseError("advice 缺少非空 project_id", "MISSING_PROJECT_ID");
  assertNonExecuting(raw, "advice", projectId ?? pidRaw);
  if (raw.adoption !== "NOT_DETERMINED") {
    throw new ExperienceAdvisorParseError("09B advice adoption 必须为 NOT_DETERMINED", "ADOPTION_FLAG_REJECTED");
  }
  if (raw.real_llm !== "NOT_RUN") {
    throw new ExperienceAdvisorParseError("09B 顶层 real_llm 必须为 NOT_RUN", "REAL_LLM_NOT_RUN_REQUIRED");
  }
  for (const flag of ["allow_domain_fallback", "domain_fallback_used"] as const) {
    if (flag in raw && typeof raw[flag] !== "boolean") {
      throw new ExperienceAdvisorParseError(`${flag} 必须为 boolean`, "INVALID_DOMAIN_FALLBACK_FLAG");
    }
  }
  const scope = reqStr(raw, "scope");
  if (scope !== "R6_09B_EXPERIENCE_ADVICE") throw new ExperienceAdvisorParseError(`未知 advice scope: ${scope}`);
  const digest = reqStr(raw, "advice_digest");
  if (!isHex64(digest)) throw new ExperienceAdvisorParseError("advice_digest 不是 hex64");
  const state = reqStr(raw, "state") as AdviceState;
  if (!ADVICE_STATES.includes(state)) throw new ExperienceAdvisorParseError(`未知 advice state: ${state}`);
  if (!isObj(raw.llm) || raw.llm.real_llm !== "NOT_RUN") {
    throw new ExperienceAdvisorParseError("09B 必须明示 real_llm=NOT_RUN", "REAL_LLM_NOT_RUN_REQUIRED");
  }
  if (!isObj(raw.parameter_assessments)) throw new ExperienceAdvisorParseError("parameter_assessments 缺失");
  return {
    ...(raw as unknown as Advice),
    scope,
    advice_version: reqStr(raw, "advice_version"),
    project_id: pidRaw,
    advice_digest: digest,
    objective_digest: reqStr(raw, "objective_digest"),
    rejection_scope_digest: reqStr(raw, "rejection_scope_digest"),
    state,
    no_similar_experience: reqBool(raw, "no_similar_experience"),
    keep_preset: reqBool(raw, "keep_preset"),
    min_distinct_runs: typeof raw.min_distinct_runs === "number" ? raw.min_distinct_runs : 2,
    suggestions: reqArr(raw, "suggestions") as Suggestion[],
    hypotheses: reqArr(raw, "hypotheses") as Hypothesis[],
    parameter_assessments: raw.parameter_assessments as Record<string, Dict>,
    positive_examples: Array.isArray(raw.positive_examples) ? (raw.positive_examples as Dict[]) : [],
    counterexamples: reqArr(raw, "counterexamples") as Dict[],
    positive_refs: reqArr(raw, "positive_refs") as EvidenceRef[],
    negative_refs: reqArr(raw, "negative_refs") as EvidenceRef[],
    refs: reqArr(raw, "refs") as EvidenceRef[],
    contradictions: reqArr(raw, "contradictions") as Dict[],
    stale_hardware: reqArr(raw, "stale_hardware") as Dict[],
    rejected_suggestions: reqArr(raw, "rejected_suggestions") as Dict[],
    pending_reviews: Array.isArray(raw.pending_reviews) ? (raw.pending_reviews as Dict[]) : [],
    reason_codes: reqArr(raw, "reason_codes").filter((x): x is string => typeof x === "string"),
    recommendation_notice: reqStr(raw, "recommendation_notice"),
    adoption: "NOT_DETERMINED",
    real_llm: "NOT_RUN",
    llm: raw.llm as Advice["llm"],
  };
}

const ADVISOR_CHAT_REF_KINDS = ["template", "plan", "objective", "environment"] as const;

function parseChatInfo(raw: unknown, projectId?: string): ChatInfo | null {
  if (raw === null || raw === undefined) return null;
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("chat 信息不是对象");
  assertNonExecuting(raw, "chat", projectId);
  if (raw.execution_started !== false || raw.training_authorized !== false) {
    throw new ExperienceAdvisorParseError("ChatStore 响应必须 execution_started=false / training_authorized=false");
  }
  // Strict RevisionRef validation on 09B Chat draft refs (never arbitrary kind/project/digest strings).
  if (raw.draft !== null && raw.draft !== undefined) {
    if (!isObj(raw.draft) || !Array.isArray(raw.draft.refs)) {
      throw new ExperienceAdvisorParseError("chat.draft.refs 必须为数组", "CHAT_REF_INVALID");
    }
    const expectedKeys = ["digest", "id", "kind", "project_id", "revision"];
    for (const r of raw.draft.refs) {
      if (!isObj(r) || JSON.stringify(Object.keys(r).sort()) !== JSON.stringify(expectedKeys)) {
        throw new ExperienceAdvisorParseError("chat ref 必须恰含 5 个 RevisionRef 字段", "CHAT_REF_INVALID");
      }
      if (typeof r.project_id !== "string" || (projectId && r.project_id !== projectId)) {
        throw new ExperienceAdvisorParseError("chat ref project_id 跨项目或不匹配", "CROSS_PROJECT_RESPONSE");
      }
      if (typeof r.kind !== "string" || !(ADVISOR_CHAT_REF_KINDS as readonly string[]).includes(r.kind)) {
        throw new ExperienceAdvisorParseError(`09B chat ref kind 非法: ${String(r.kind)}`, "CHAT_REF_KIND_INVALID");
      }
      if (typeof r.id !== "string" || !r.id || typeof r.revision !== "number"
          || !Number.isInteger(r.revision) || r.revision < 1
          || typeof r.digest !== "string" || !isHex64(r.digest)) {
        throw new ExperienceAdvisorParseError("chat ref id/revision/digest 不合法", "CHAT_REF_INVALID");
      }
    }
  }
  return raw as unknown as ChatInfo;
}

export function parseAdviceEnvelope(raw: unknown, projectId?: string): AdviceEnvelope {
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("建议响应不是对象");
  const advice = parseAdvice(raw.advice, projectId);
  const chat = parseChatInfo(raw.chat, advice.project_id);
  return {advice, chat, text: typeof raw.text === "string" ? raw.text : null};
}

export function parseRejectResult(raw: unknown, projectId?: string): RejectResult {
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("拒绝响应不是对象");
  const pidVal = raw.project_id;
  if (typeof pidVal !== "string" || !pidVal.trim()) {
    throw new ExperienceAdvisorParseError("响应缺少非空 project_id", "MISSING_PROJECT_ID");
  }
  const pidRaw = pidVal.trim();
  if (!pidRaw) throw new ExperienceAdvisorParseError("拒绝响应缺少 project_id", "MISSING_PROJECT_ID");
  assertNonExecuting(raw, "reject", projectId ?? pidRaw);
  const diff = raw.diff;
  if (!isObj(diff) || !isObj(diff.state) || !isObj(diff.suggestions) || !Array.isArray(diff.changed_fields)) {
    throw new ExperienceAdvisorParseError("拒绝响应缺少 diff 结构");
  }
  if (!isObj(raw.decision) || typeof raw.decision.decision_id !== "string") {
    throw new ExperienceAdvisorParseError("拒绝响应缺少 decision.decision_id");
  }
  return {
    decision: raw.decision as RejectResult["decision"],
    before: parseAdvice(raw.before, pidRaw),
    after: parseAdvice(raw.after, pidRaw),
    diff: diff as unknown as DiffSummary,
    chat: parseChatInfo(raw.chat, pidRaw),
    ...(typeof raw.chat_session_id === "string" ? {chat_session_id: raw.chat_session_id} : {}),
    facts_unchanged: reqBool(raw, "facts_unchanged"),
    replayed: typeof raw.replayed === "boolean" ? raw.replayed : false,
    execution_started: false,
  };
}

export function parseDecisionList(raw: unknown, projectId?: string): {items: DecisionItem[]; next: string | null} {
  if (!isObj(raw) || !Array.isArray(raw.items)) throw new ExperienceAdvisorParseError("decisions 列表格式错误");
  const expectedPid = projectId ?? (typeof raw.project_id === "string" && raw.project_id ? raw.project_id : undefined);
  assertNonExecuting(raw, "decisions", expectedPid);
  for (const it of raw.items) {
    if (!isObj(it) || typeof it.decision_id !== "string") throw new ExperienceAdvisorParseError("decision 条目缺少 decision_id");
    if (typeof it.project_id !== "string" || !it.project_id) {
      throw new ExperienceAdvisorParseError("decision 条目缺少 project_id", "MISSING_PROJECT_ID");
    }
    if (expectedPid && it.project_id !== expectedPid) {
      throw new ExperienceAdvisorParseError("decision 条目 project_id 与当前项目不一致", "CROSS_PROJECT_RESPONSE");
    }
  }
  return {items: raw.items as DecisionItem[], next: typeof raw.next === "string" ? raw.next : null};
}

export function parseExtractResult(raw: unknown, projectId?: string): ExtractResult {
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("提取响应不是对象");
  const pidVal = raw.project_id;
  if (typeof pidVal !== "string" || !pidVal.trim()) {
    throw new ExperienceAdvisorParseError("响应缺少非空 project_id", "MISSING_PROJECT_ID");
  }
  const pidRaw = pidVal.trim();
  if (!pidRaw) throw new ExperienceAdvisorParseError("提取响应缺少 project_id", "MISSING_PROJECT_ID");
  assertNonExecuting(raw, "extract", projectId ?? pidRaw);
  if (typeof raw.valid !== "boolean" || !isObj(raw.validation) || !isObj(raw.template) || !isObj(raw.chat_proposal)) {
    throw new ExperienceAdvisorParseError("提取响应缺少 template/chat_proposal/validation");
  }
  const forbidden = findForbiddenChatKey(raw.chat_proposal);
  if (forbidden) {
    throw new ExperienceAdvisorParseError(`chat_proposal 含 ChatStore 禁止字段: ${forbidden}`, "CHAT_FORBIDDEN_KEY");
  }
  if (!Array.isArray(raw.removed_fields) || !Array.isArray(raw.unbound_fields)) {
    throw new ExperienceAdvisorParseError("提取响应缺少 removed_fields/unbound_fields");
  }
  const rs = isObj(raw.redaction_summary) ? raw.redaction_summary : {};
  const chat = parseChatInfo(raw.chat, pidRaw);
  return {
    ...(raw as unknown as ExtractResult),
    scope: reqStr(raw, "scope"),
    project_id: pidRaw,
    run_id: reqStr(raw, "run_id"),
    valid: raw.valid,
    validation: raw.validation as ExtractResult["validation"],
    template: raw.template,
    chat_proposal: raw.chat_proposal,
    removed_fields: raw.removed_fields as ExtractResult["removed_fields"],
    removed: Array.isArray(raw.removed) ? (raw.removed as string[]) : [],
    redaction_summary: {
      counts_by_category: isObj(rs.counts_by_category) ? (rs.counts_by_category as Record<string, number>) : {},
      total_removed: typeof rs.total_removed === "number" ? rs.total_removed : raw.removed_fields.length,
    },
    unbound_fields: raw.unbound_fields as string[],
    evidence_refs: Array.isArray(raw.evidence_refs) ? (raw.evidence_refs as EvidenceRef[]) : [],
    chat,
    saved_template: isObj(raw.saved_template) ? raw.saved_template : null,
    template_ref: isObj(raw.template_ref) ? raw.template_ref : null,
  };
}

export function parseObjectiveRecord(raw: unknown, projectId?: string): ObjectiveRecordLite | null {
  if (raw === null || raw === undefined) return null;
  if (!isObj(raw)) throw new ExperienceAdvisorParseError("目标记录格式错误");
  if (projectId && typeof raw.project_id === "string" && raw.project_id !== projectId) {
    throw new ExperienceAdvisorParseError("目标记录跨项目", "CROSS_PROJECT_RESPONSE");
  }
  const inner = isObj(raw.objective) ? raw.objective : raw;
  return {
    project_id: typeof raw.project_id === "string" ? raw.project_id : projectId,
    revision: typeof raw.revision === "number" ? raw.revision : undefined,
    digest: typeof raw.digest === "string" ? raw.digest : null,
    objective: {
      languages: Array.isArray(inner.languages) ? inner.languages.filter((x): x is string => typeof x === "string") : [],
      domain: typeof inner.domain === "string" ? inner.domain : "",
      deployment: typeof inner.deployment === "string" ? inner.deployment : "",
      quality_priorities: Array.isArray(inner.quality_priorities)
        ? inner.quality_priorities.filter((x): x is string => typeof x === "string") : [],
    },
  };
}
