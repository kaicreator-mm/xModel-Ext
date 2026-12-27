/**
 * R6 09B HTTP client for `/api/v1/projects/{pid}/experience-advisor/...` and existing
 * 01D/05B/05C read routes (no modification to `api.ts` or `App.tsx`).
 *
 * Every POST sends `Content-Type: application/json` (same-origin origin_guard middleware).
 */
import {
  ExperienceAdvisorParseError, isObj, parseAdviceEnvelope, parseDecisionList, parseExtractResult,
  parseObjectiveRecord, parseRejectResult, parseSearchResult,
  type AdviceEnvelope, type DecisionItem, type Dict, type ExtractResult, type FiltersInput,
  type ObjectiveRecordLite, type PlanLite, type RejectResult, type RunLite, type SearchResult,
} from "./experienceAdvisorTypes.ts";

export type SearchQuery = {
  scope?: "global" | "plan";
  planId?: string;
  filters?: FiltersInput;
  limit?: number;
  cursor?: string | null;
};

export type AdviceRequestInput = {
  objective?: Dict;
  objective_id?: string;
  filters?: FiltersInput;
  scope?: "global" | "plan";
  plan_id?: string;
  persist_chat?: boolean;
  session_id?: string;
  chat_intent?: string;
  request_key?: string;
  include_evaluations?: boolean;
  require_semantic_complete?: boolean;
  baseline_parameters?: Dict;
  current_parameters?: Dict;
  allow_domain_fallback?: boolean;
};

export type RejectRequestInput = {
  advice?: Dict;
  advice_digest?: string;
  suggestion_id?: string;
  suggestion_key?: string;
  reason: string;
  confirmed: boolean;
  request_key: string;
  session_id?: string;
};

export type ExtractRequestInput = {
  template_id?: string;
  title?: string;
  session_id?: string;
  persist_chat?: boolean;
  chat_request_key?: string;
  save_template?: boolean;
  expected_revision?: number | null;
};

export type RequestOpts = {signal?: AbortSignal};

export interface ExperienceAdvisorClient {
  capabilities(projectId: string, opts?: RequestOpts): Promise<Dict>;
  search(projectId: string, query?: SearchQuery, opts?: RequestOpts): Promise<SearchResult>;
  advice(projectId: string, input: AdviceRequestInput, opts?: RequestOpts): Promise<AdviceEnvelope>;
  reject(projectId: string, input: RejectRequestInput, opts?: RequestOpts): Promise<RejectResult>;
  listDecisions(projectId: string, opts?: RequestOpts): Promise<{items: DecisionItem[]; next: string | null}>;
  extractTemplate(projectId: string, runId: string, input?: ExtractRequestInput, opts?: RequestOpts): Promise<ExtractResult>;
  validateTemplate(projectId: string, template: Dict, opts?: RequestOpts): Promise<Dict>;
  saveTemplate(projectId: string, input: {template: Dict; expected_revision?: number | null}, opts?: RequestOpts): Promise<Dict>;
  getObjective(projectId: string, objectiveId?: string, opts?: RequestOpts): Promise<ObjectiveRecordLite | null>;
  listPlans(projectId: string, opts?: RequestOpts): Promise<PlanLite[]>;
  listPlanRuns(projectId: string, planId: string, opts?: RequestOpts): Promise<RunLite[]>;
  listRuns(projectId: string, opts?: RequestOpts): Promise<RunLite[]>;
}

export class ExperienceAdvisorHttpError extends Error {
  readonly status: number;
  readonly code: string;
  readonly body: unknown;

  constructor(message: string, status: number, code: string, body: unknown) {
    super(message);
    this.name = "ExperienceAdvisorHttpError";
    this.status = status;
    this.code = code;
    this.body = body;
  }
}

function extractErrorInfo(body: unknown, status: number): {message: string; code: string} {
  if (isObj(body)) {
    const detail = body.detail;
    if (isObj(detail)) {
      const code = typeof detail.code === "string" ? detail.code : `HTTP_${status}`;
      const msg = typeof detail.message === "string" ? detail.message : JSON.stringify(detail);
      return {message: `HTTP ${status} [${code}] ${msg}`, code};
    }
    if (typeof detail === "string") {
      const fe = Array.isArray(body.field_errors) && body.field_errors.length
        ? " · " + body.field_errors.map(x => (isObj(x) ? `${String(x.field ?? "")}: ${String(x.reason ?? "")}` : String(x))).slice(0, 3).join("; ")
        : "";
      return {message: `HTTP ${status} ${detail}${fe}`.slice(0, 600), code: `HTTP_${status}`};
    }
    if (typeof body.code === "string") {
      return {message: `HTTP ${status} [${body.code}]`, code: body.code};
    }
  }
  return {message: `HTTP ${status}：请求未通过`, code: `HTTP_${status}`};
}

export function createExperienceAdvisorHttpClient(
  fetcher: typeof fetch = fetch,
  basePath = "/api/v1",
): ExperienceAdvisorClient {
  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const method = (init.method ?? "GET").toUpperCase();
    const headers: Record<string, string> = {
      Accept: "application/json",
      ...(method !== "GET" ? {"Content-Type": "application/json"} : {}),
      ...((init.headers as Record<string, string> | undefined) ?? {}),
    };
    const resp = await fetcher(basePath + path, {...init, method, headers});
    const ct = (resp.headers.get("content-type") ?? "").toLowerCase();
    if (!ct.includes("application/json")) {
      throw new ExperienceAdvisorHttpError(`本地服务未返回 JSON（HTTP ${resp.status}）`, resp.status, "NON_JSON_RESPONSE", null);
    }
    const body: unknown = await resp.json();
    if (!resp.ok) {
      const info = extractErrorInfo(body, resp.status);
      throw new ExperienceAdvisorHttpError(info.message, resp.status, info.code, body);
    }
    return body;
  }

  function projPath(projectId: string): string {
    const p = (projectId ?? "").trim();
    if (!p) throw new ExperienceAdvisorParseError("projectId 不能为空", "PROJECT_REQUIRED");
    return `/projects/${encodeURIComponent(p)}`;
  }

  async function requestOptional404(path: string, opts?: RequestOpts): Promise<unknown | null> {
    try {
      return await request(path, {method: "GET", signal: opts?.signal});
    } catch (e) {
      if (e instanceof ExperienceAdvisorHttpError && e.status === 404) return null;
      throw e;
    }
  }

  return {
    capabilities(projectId, opts) {
      return request(`${projPath(projectId)}/experience-advisor/capabilities`, {method: "GET", signal: opts?.signal})
        .then(b => (isObj(b) ? b : {}));
    },

    search(projectId, query = {}, opts) {
      const params = new URLSearchParams();
      params.set("scope", query.scope ?? "global");
      if (query.planId) params.set("plan_id", query.planId);
      const f = query.filters ?? {};
      for (const k of ["model", "language", "domain", "hardware", "deployment", "outcome", "method", "template_id", "query"]) {
        const v = f[k];
        if (typeof v === "string" && v.trim()) params.set(k === "query" ? "q" : k, v.trim());
        else if (Array.isArray(v) && v.length) params.set("language", v.join(","));
      }
      params.set("limit", String(query.limit ?? 50));
      if (query.cursor) params.set("cursor", query.cursor);
      return request(`${projPath(projectId)}/experience-advisor/experiences?${params.toString()}`,
                     {method: "GET", signal: opts?.signal})
        .then(b => parseSearchResult(b, projectId));
    },

    advice(projectId, input, opts) {
      const body: Dict = {...input};
      return request(`${projPath(projectId)}/experience-advisor/advice`, {
        method: "POST", body: JSON.stringify(body), signal: opts?.signal,
      }).then(b => parseAdviceEnvelope(b, projectId));
    },

    reject(projectId, input, opts) {
      return request(`${projPath(projectId)}/experience-advisor/reject`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      }).then(b => parseRejectResult(b, projectId));
    },

    listDecisions(projectId, opts) {
      return request(`${projPath(projectId)}/experience-advisor/decisions?limit=50`, {method: "GET", signal: opts?.signal})
        .then(b => parseDecisionList(b, projectId));
    },

    extractTemplate(projectId, runId, input = {}, opts) {
      const rid = (runId ?? "").trim();
      if (!rid) return Promise.reject(new ExperienceAdvisorParseError("runId 不能为空", "RUN_ID_REQUIRED"));
      return request(`${projPath(projectId)}/experience-advisor/runs/${encodeURIComponent(rid)}/extract-template`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      }).then(b => parseExtractResult(b, projectId));
    },

    validateTemplate(projectId, template, opts) {
      return request(`${projPath(projectId)}/templates/validate`, {
        method: "POST", body: JSON.stringify({template, strict: true}), signal: opts?.signal,
      }).then(b => (isObj(b) ? b : {}));
    },

    saveTemplate(projectId, input, opts) {
      return request(`${projPath(projectId)}/templates`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      }).then(b => (isObj(b) ? b : {}));
    },

    getObjective(projectId, objectiveId = "default", opts) {
      return requestOptional404(`${projPath(projectId)}/objectives/${encodeURIComponent(objectiveId)}`, opts)
        .then(b => (b === null ? null : parseObjectiveRecord(b, projectId)));
    },

    async listPlans(projectId, opts) {
      const b = await request(`${projPath(projectId)}/plans?limit=50`, {method: "GET", signal: opts?.signal});
      const list = Array.isArray(b) ? b : (isObj(b) && Array.isArray(b.items) ? b.items : []);
      const out: PlanLite[] = [];
      const seen = new Set<string>();
      for (const item of list) {
        if (!isObj(item)) continue;
        const pid = item.plan_id ?? item.id;
        if (typeof pid !== "string" || !pid || seen.has(pid)) continue;
        seen.add(pid);
        out.push({
          plan_id: pid,
          plan_digest: typeof (item.plan_digest ?? item.digest) === "string" ? String(item.plan_digest ?? item.digest) : undefined,
          revision: typeof item.revision === "number" ? item.revision : undefined,
          title: typeof item.title === "string" ? item.title : undefined,
        });
      }
      return out;
    },

    async listPlanRuns(projectId, planId, opts) {
      const b = await request(`${projPath(projectId)}/plans/${encodeURIComponent(planId)}/runs?limit=50`,
                              {method: "GET", signal: opts?.signal});
      const list = Array.isArray(b) ? b : (isObj(b) && Array.isArray(b.items) ? b.items : []);
      const out: RunLite[] = [];
      for (const item of list) {
        if (!isObj(item)) continue;
        const rid = item.run_id ?? item.id;
        if (typeof rid !== "string" || !rid) continue;
        out.push({run_id: rid, state: typeof item.state === "string" ? item.state : undefined, plan_id: planId});
      }
      return out;
    },

    async listRuns(projectId, opts) {
      const b = await request(`${projPath(projectId)}/runs`, {method: "GET", signal: opts?.signal});
      const list = Array.isArray(b) ? b : (isObj(b) && Array.isArray(b.items) ? b.items : []);
      const out: RunLite[] = [];
      const seen = new Set<string>();
      for (const item of list.slice(0, 50)) {
        if (!isObj(item)) continue;
        const rid = item.id ?? item.run_id;
        if (typeof rid !== "string" || !rid || seen.has(rid)) continue;
        seen.add(rid);
        out.push({
          run_id: rid, state: typeof item.state === "string" ? item.state : undefined,
          plan_id: typeof item.plan_id === "string" ? item.plan_id : undefined,
        });
      }
      return out;
    },
  };
}
