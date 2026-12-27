/**
 * HTTP client for R6 08B candidate models router (create_candidate_router).
 *
 * Parses structured FastAPI error details into CandidateApiError so UI can show
 * exact failure receipts (measured errors, thresholds, base_unchanged, digest).
 */
import {
  parseCandidateDetail,
  parseCandidateOverview,
  parseCandidatePreflightReport,
  parseCandidateTransformResponse,
  parseRunItem,
} from "./candidateModel.ts";
import type {
  CandidateActionOptions,
  CandidateDetail,
  CandidateDetailQuery,
  CandidateModelsClient,
  CandidateOverview,
  CandidateRunItem,
  CandidateTransformRequest,
  CandidateTransformResponse,
} from "./candidateTypes.ts";

export class CandidateApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly reasons: string[];
  readonly receipt: Record<string, unknown> | null;
  readonly details: Record<string, unknown> | null;
  readonly replayed: boolean;

  constructor(message: string, init: {
    status: number; code?: string; reasons?: string[];
    receipt?: Record<string, unknown> | null; details?: Record<string, unknown> | null; replayed?: boolean;
  }) {
    super(message);
    this.name = "CandidateApiError";
    this.status = init.status;
    this.code = init.code || "HTTP_" + init.status;
    this.reasons = init.reasons || [];
    this.receipt = init.receipt ?? null;
    this.details = init.details ?? null;
    this.replayed = Boolean(init.replayed);
  }
}

export function createCandidateModelsHttpClient(
  fetcher: typeof fetch = fetch,
  opts?: {baseUrl?: string},
): CandidateModelsClient {
  const base = (opts?.baseUrl ?? "").replace(/\/+$/, "");

  function basePath(projectId: string): string {
    return `${base}/api/v1/projects/${encodeURIComponent(projectId)}/candidate-models`;
  }

  async function request(path: string, init: {method: "GET" | "POST"; body?: unknown; signal?: AbortSignal}): Promise<unknown> {
    const headers: Record<string, string> = {Accept: "application/json"};
    if (init.body !== undefined) headers["Content-Type"] = "application/json";
    const res = await fetcher(path, {
      method: init.method, headers, signal: init.signal,
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
    });
    let payload: unknown = null;
    try {
      payload = await res.json();
    } catch {
      payload = null;
    }
    if (!res.ok) {
      const det = payload && typeof payload === "object" && "detail" in payload
        ? (payload as {detail: unknown}).detail : null;
      if (det && typeof det === "object" && !Array.isArray(det)) {
        const d = det as Record<string, unknown>;
        throw new CandidateApiError(typeof d.message === "string" ? d.message : `HTTP ${res.status}`, {
          status: res.status,
          code: typeof d.code === "string" ? d.code : `HTTP_${res.status}`,
          reasons: Array.isArray(d.reasons) ? d.reasons.map(String) : [],
          receipt: d.receipt && typeof d.receipt === "object" ? (d.receipt as Record<string, unknown>) : null,
          details: d.details && typeof d.details === "object" ? (d.details as Record<string, unknown>) : null,
          replayed: d.replayed === true,
        });
      }
      const msg = typeof det === "string" ? det : `HTTP ${res.status}`;
      throw new CandidateApiError(msg, {status: res.status, code: `HTTP_${res.status}`});
    }
    return payload;
  }

  return {
    async overview(projectId, reqOpts): Promise<CandidateOverview> {
      const raw = await request(basePath(projectId), {method: "GET", signal: reqOpts?.signal});
      return parseCandidateOverview(raw, projectId);
    },

    async detail(projectId, query: CandidateDetailQuery, reqOpts): Promise<CandidateDetail> {
      const params = new URLSearchParams();
      if (query.revision !== undefined && query.revision !== null) params.set("revision", String(query.revision));
      if (query.digest) params.set("digest", query.digest);
      if (query.slot) params.set("slot", query.slot);
      const qs = params.toString();
      const path = `${basePath(projectId)}/${encodeURIComponent(query.id)}${qs ? "?" + qs : ""}`;
      const raw = await request(path, {method: "GET", signal: reqOpts?.signal});
      return parseCandidateDetail(raw, {
        projectId,
        expectedId: query.id,
        expectedRevision: query.revision ?? undefined,
        expectedDigest: query.digest ?? undefined,
      });
    },

    async transform(projectId, body: CandidateTransformRequest, reqOpts): Promise<CandidateTransformResponse> {
      const raw = await request(basePath(projectId) + "/transform", {method: "POST", body, signal: reqOpts?.signal});
      return parseCandidateTransformResponse(raw, projectId);
    },

    async transformRuns(projectId, limit = 50, reqOpts): Promise<CandidateRunItem[]> {
      const raw = await request(`${basePath(projectId)}/transform-runs?limit=${encodeURIComponent(String(limit))}`,
        {method: "GET", signal: reqOpts?.signal});
      if (!raw || typeof raw !== "object" || !Array.isArray((raw as {items?: unknown}).items)) {
        throw new Error("transform-runs response must contain items array");
      }
      return ((raw as {items: unknown[]}).items).map((r, i) => parseRunItem(r, `items[${i}]`));
    },

    async preflight(projectId, body, reqOpts) {
      const raw = await request(basePath(projectId) + "/preflight", {method: "POST", body, signal: reqOpts?.signal});
      return parseCandidatePreflightReport(raw, projectId);
    },

    trial(projectId, modelId, body, reqOpts) {
      return request(`${basePath(projectId)}/${encodeURIComponent(modelId)}/trial`,
        {method: "POST", body, signal: reqOpts?.signal}) as Promise<Record<string, unknown>>;
    },

    adopt(projectId, modelId, body, reqOpts) {
      return request(`${basePath(projectId)}/${encodeURIComponent(modelId)}/adopt`,
        {method: "POST", body, signal: reqOpts?.signal}) as Promise<Record<string, unknown>>;
    },

    exportCandidate(projectId, modelId, body, reqOpts) {
      return request(`${basePath(projectId)}/${encodeURIComponent(modelId)}/export`,
        {method: "POST", body, signal: reqOpts?.signal}) as Promise<Record<string, unknown>>;
    },
  };
}
