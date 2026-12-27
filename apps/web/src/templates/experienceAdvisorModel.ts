/**
 * R6 09B pure UI helpers (filter/objective/request builders, labels, diff summaries).
 * No React, no fetch, no window access -> unit-testable and SSR-safe.
 */
import type {
  Advice, ChatInfo, DecisionItem, ExtractResult, PlanLite, RejectResult, RunLite, SearchResult,
} from "./experienceAdvisorTypes.ts";

export type FilterFormState = {
  model: string;
  language: string;
  domain: string;
  hardware: string;
  deployment: string;
  query: string;
};

export type ObjectiveFormState = {
  languagesText: string;
  domain: string;
  deployment: string;
  model: string;
};

export function defaultFilterForm(): FilterFormState {
  return {model: "", language: "", domain: "", hardware: "", deployment: "", query: ""};
}

export function defaultObjectiveForm(domain = "translation"): ObjectiveFormState {
  return {languagesText: "zh,my", domain, deployment: "android_offline_q4", model: ""};
}

export function objectiveFormFromRecord(rec: {objective?: {languages?: string[]; domain?: string; deployment?: string}} | null,
                                        fallbackDomain = "translation"): ObjectiveFormState {
  const base = defaultObjectiveForm(fallbackDomain);
  if (!rec || !rec.objective) return base;
  return {
    languagesText: rec.objective.languages && rec.objective.languages.length
      ? rec.objective.languages.join(",") : base.languagesText,
    domain: rec.objective.domain || base.domain,
    deployment: rec.objective.deployment || base.deployment,
    model: "",
  };
}

/** Build backend filters dict omitting empty fields. */
export function buildFiltersPayload(form: FilterFormState) {
  const out: Record<string, unknown> = {};
  for (const k of ["model", "language", "domain", "hardware", "deployment"] as const) {
    const v = form[k].trim();
    if (v) out[k] = v;
  }
  if (form.query.trim()) out.query = form.query.trim();
  return out;
}

/** Build objective flat dict with project_id bound (backend rejects cross-project envelopes). */
export function buildObjectivePayload(projectId: string, form: ObjectiveFormState) {
  const langs = form.languagesText.split(/[,，\s]+/).map(s => s.trim()).filter(Boolean);
  return {
    project_id: projectId,
    languages: langs.length ? langs : ["zh", "my"],
    domain: form.domain.trim() || "translation",
    deployment: form.deployment.trim() || "android_offline_q4",
    quality_priorities: ["quality"],
    ...(form.model.trim() ? {model: form.model.trim()} : {}),
  };
}

export function buildAdviceRequest(opts: {
  projectId: string;
  objectiveForm: ObjectiveFormState;
  filters: FilterFormState;
  scope: "global" | "plan";
  planId?: string;
  persistChat: boolean;
  sessionId: string;
  requestKey?: string;
}) {
  return {
    objective: buildObjectivePayload(opts.projectId, opts.objectiveForm),
    filters: buildFiltersPayload(opts.filters),
    scope: opts.scope,
    ...(opts.scope === "plan" && opts.planId?.trim() ? {plan_id: opts.planId.trim()} : {}),
    persist_chat: opts.persistChat,
    ...(opts.persistChat && opts.sessionId.trim() ? {session_id: opts.sessionId.trim(), chat_intent: "diagnostic"} : {}),
    ...(opts.requestKey ? {request_key: opts.requestKey} : {}),
  };
}

export function canSubmitReject(opts: {selected: boolean; reason: string; confirmed: boolean; busy: boolean}): boolean {
  return opts.selected && opts.reason.trim().length > 0 && opts.confirmed === true && !opts.busy;
}

export function makeClientRequestKey(prefix: string): string {
  const rand = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID().replace(/-/g, "").slice(0, 20)
    : Math.random().toString(36).slice(2, 22);
  const clean = prefix.replace(/[^A-Za-z0-9_-]/g, "-").slice(0, 40) || "req";
  return `${clean}-${rand}`.slice(0, 120);
}

export function polarityLabel(polarity: string | undefined): string {
  switch ((polarity ?? "").toUpperCase()) {
    case "POSITIVE": return "正例";
    case "NEGATIVE": return "反例";
    default: return "上下文/未知";
  }
}

export function polarityTagColor(polarity: string | undefined): string {
  switch ((polarity ?? "").toUpperCase()) {
    case "POSITIVE": return "blue"; // blue = evidence tag, not a quality/adoption PASS claim
    case "NEGATIVE": return "volcano";
    default: return "default";
  }
}

export function adviceStateColor(state: string): string {
  switch (state) {
    case "SUGGESTED": return "blue"; // metric/evidence-level suggestion only, never auto-adopted
    case "UNKNOWN": return "orange";
    case "NO_SIMILAR_EVIDENCE": return "default";
    default: return "default";
  }
}

export function stateLabelZh(state: string): string {
  switch (state) {
    case "SUGGESTED": return "有复验建议（待人工确认）";
    case "NO_SIMILAR_EVIDENCE": return "无相似项（明示）";
    default: return "UNKNOWN（保留基线/预设）";
  }
}

export function shortHex(value: unknown, n = 14): string {
  return typeof value === "string" && value.length > n ? `${value.slice(0, n)}…` : String(value ?? "—");
}

export function formatValueBrief(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

export function formatParamBrief(params: Record<string, unknown> | undefined, maxKeys = 4): string {
  if (!params || typeof params !== "object") return "—";
  const entries = Object.entries(params).filter(([k]) => k !== "emit");
  const shown = entries.slice(0, maxKeys).map(([k, v]) => `${k}=${formatValueBrief(v)}`);
  return (shown.length ? shown.join(", ") : "—") + (entries.length > maxKeys ? ` …(+${entries.length - maxKeys})` : "");
}

/** Human-readable diff lines for the rejection before/after card. */
export function summarizeRejectDiff(res: {
  diff: {
    state: {before: string; after: string};
    suggestions: {before_count: number; after_count: number};
    changed_fields: string[];
    parameters: Record<string, {before_value: unknown; after_value: unknown; before_suggested_value?: unknown; after_suggested_value?: unknown}>;
    evidence_preserved: boolean;
  };
  facts_unchanged: boolean;
}): string[] {
  const d = res.diff;
  const lines = [
    `状态变化：${d.state.before} → ${d.state.after}`,
    `激活建议数：${d.suggestions.before_count} → ${d.suggestions.after_count}`,
    `事实账本未改变：${res.facts_unchanged ? "是（09A Fact 摘要前后一致）" : "否（需检查并发变化）"}`,
    `正反证据引用保留：${d.evidence_preserved ? "是（拒绝不删除事实与引用）" : "否"}`,
  ];
  if (d.changed_fields.length) {
    lines.push("变化字段明细：");
    for (const f of d.changed_fields.slice(0, 8)) {
      const p = d.parameters[f];
      if (p) {
        lines.push(`  ${f}：建议值 ${formatValueBrief(p.before_suggested_value)} → ${formatValueBrief(p.after_suggested_value)}（回退当前/基线 ${formatValueBrief(p.before_value)} → ${formatValueBrief(p.after_value)}）`);
      }
    }
  }
  return lines;
}

/** Deterministic canonical JSON stringify (sorted object keys). */
export function stableStringify(v: unknown): string {
  if (v === null || typeof v !== "object") return JSON.stringify(v) ?? "null";
  if (Array.isArray(v)) return "[" + v.map(stableStringify).join(",") + "]";
  const o = v as Record<string, unknown>;
  const keys = Object.keys(o).sort();
  return "{" + keys.map(k => JSON.stringify(k) + ":" + stableStringify(o[k])).join(",") + "}";
}

function fnv1a(text: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

/** Deterministic idempotency request_key so identical UI submissions replay server-side. */
export function deterministicRequestKey(prefix: string, payload: unknown): string {
  const s = stableStringify(payload);
  const h = fnv1a(s) + fnv1a(s + ":b");
  const clean = prefix.replace(/[^A-Za-z0-9_-]/g, "-").slice(0, 40) || "req";
  return `${clean}-${h}`.slice(0, 120);
}

/** Full project-scoped UI reset snapshot (switching project must not leak prior project ids/filters/drafts). */
export function projectScopedResetSnapshot(opts?: {
  initialPlanId?: string;
  initialRunId?: string;
  initialViewScope?: "global" | "plan";
  initialObjective?: Partial<ObjectiveFormState>;
}) {
  const initialPlanId = opts?.initialPlanId ?? "";
  const initialViewScope = opts?.initialViewScope ?? "global";
  const initialRunId = opts?.initialRunId ?? "";
  return {
    viewScope: initialViewScope as "global" | "plan",
    planId: initialPlanId,
    filters: defaultFilterForm(),
    objForm: {
      ...defaultObjectiveForm(opts?.initialObjective?.domain ?? "translation"),
      ...(opts?.initialObjective ?? {}),
    } as ObjectiveFormState,
    objMeta: null as {revision?: number; digest?: string | null} | null,
    plans: [] as PlanLite[],
    knownRuns: [] as RunLite[],
    searchResult: null as SearchResult | null,
    searching: false,
    adviceEnv: null as {advice: Advice; chat: ChatInfo | null; text?: string | null} | null,
    adviceStale: false,
    allowDomainFallback: false,
    selectedReject: null as {key?: string; id?: string; label: string} | null,
    rejectReason: "",
    rejectConfirmed: false,
    rejectResult: null as RejectResult | null,
    extractRunId: initialRunId,
    extractTemplateId: "",
    extractSessionId: "",
    extractChat: true,
    extractSave: false,
    extractResult: null as ExtractResult | null,
    designerSession: null as {sessionId: string; templateId: string} | null,
    decisions: [] as DecisionItem[],
    notice: null,
    error: null,
  };
}

export type SessionBridgePlan = {
  kind: "project_init" | "session_change" | "none";
  dispatchReset: boolean;
  sessionId: string | null;
  force: boolean;
};

/** Pure session-bridge decision used by TemplateDesignerPanel for mount/project/prop changes. */
export function planTemplateSessionBridge(
  prev: {project: string | null; sessionId?: string | null} | null,
  nextProject: string | null,
  nextSessionId: string | undefined,
  opts: {localDirty: boolean; controllerChanged: boolean},
): SessionBridgePlan {
  const projectOrControllerReset = prev === null || prev.project !== nextProject || opts.controllerChanged;
  if (projectOrControllerReset) {
    const clean = nextProject && nextSessionId && nextSessionId.trim() ? nextSessionId.trim() : null;
    return {kind: "project_init", dispatchReset: true, sessionId: clean, force: true};
  }
  const sessionChanged = prev.sessionId !== nextSessionId;
  if (sessionChanged && nextProject && nextSessionId && nextSessionId.trim()) {
    // Non-mount prop changes never force-overwrite local dirty edits without confirmation.
    return {kind: "session_change", dispatchReset: false, sessionId: nextSessionId.trim(), force: !opts.localDirty};
  }
  return {kind: "none", dispatchReset: false, sessionId: null, force: false};
}
