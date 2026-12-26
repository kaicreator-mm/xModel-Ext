/**
 * R6 07A HTTP client for environment registration and probing.
 *
 * Targets L2 project-scoped REST endpoints under /api/v1:
 *   GET  /projects/{pid}/environments
 *   GET  /projects/{pid}/environments/{id}
 *   POST /projects/{pid}/environments
 *   POST /projects/{pid}/environments/{id}/probe
 *
 * Every POST sends application/json (required by the same-origin API middleware).
 * Bare secrets are rejected locally before any network request is made.
 */
import {
  containsRawSecret, isObj, parseCapabilitySnapshot, parseEnvironmentList, parseEnvironmentRecord, parseEnvironmentRef,
} from "./types.ts";
import type {CapabilitySnapshot, EnvironmentRecord, EnvironmentRef, EnvironmentSpecInput} from "./types.ts";

export type EnvironmentFieldError = {field: string; reason: string};

export class EnvironmentHttpError extends Error {
  readonly status: number;
  readonly fieldErrors: EnvironmentFieldError[];
  constructor(message: string, status: number, fieldErrors: EnvironmentFieldError[] = []) {
    super(message);
    this.name = "EnvironmentHttpError";
    this.status = status;
    this.fieldErrors = fieldErrors;
  }
}

export type EnvironmentListQuery = {
  cursor?: string;
  limit?: number;
  filter?: string;
  transport?: "local" | "ssh" | "all";
  signal?: AbortSignal;
};

export interface EnvironmentClient {
  list(projectId: string, query?: EnvironmentListQuery): Promise<{items: EnvironmentRecord[]; next: string | null}>;
  get(projectId: string, environmentId: string, options?: {revision?: number; signal?: AbortSignal}): Promise<EnvironmentRecord>;
  register(projectId: string, input: EnvironmentSpecInput, options?: {expectedRevision?: number; signal?: AbortSignal}): Promise<EnvironmentRecord>;
  probe(projectId: string, environmentId: string, ref?: EnvironmentRef, options?: {signal?: AbortSignal}): Promise<CapabilitySnapshot>;
}

function extractFieldErrors(body: unknown): EnvironmentFieldError[] {
  if (!isObj(body) || !Array.isArray(body.field_errors)) return [];
  const out: EnvironmentFieldError[] = [];
  for (const item of body.field_errors) {
    if (isObj(item) && typeof item.field === "string" && typeof item.reason === "string") {
      out.push({field: item.field, reason: item.reason});
    }
  }
  return out;
}

function specRef(record: EnvironmentRecord): EnvironmentRef {
  return {project_id: record.project_id, kind: "environment", id: record.id, revision: record.revision, digest: record.digest};
}

export function recordRef(record: EnvironmentRecord): EnvironmentRef {
  return record.ref ? parseEnvironmentRef(record.ref) : specRef(record);
}

export function createEnvironmentClient(fetcher: typeof fetch = fetch, basePath = "/api/v1"): EnvironmentClient {
  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const isPost = (init.method ?? "GET").toUpperCase() !== "GET";
    const headers: Record<string, string> = {
      Accept: "application/json",
      ...(isPost ? {"Content-Type": "application/json"} : {}),
      ...((init.headers as Record<string, string> | undefined) ?? {}),
    };
    const response = await fetcher(basePath + path, {...init, headers});
    const contentType = response.headers.get("content-type") ?? "";
    if (!contentType.toLowerCase().includes("application/json")) {
      throw new Error("无法连接本地 JSON API (HTTP " + response.status + ")");
    }
    const body: unknown = await response.json();
    if (!response.ok) {
      const detail = isObj(body) ? body.detail : undefined;
      const fieldErrors = extractFieldErrors(body);
      const detailText = typeof detail === "string" ? detail
        : fieldErrors.length ? fieldErrors.map(e => `${e.field}: ${e.reason}`).join("；")
        : detail !== undefined ? JSON.stringify(detail) : "请求未通过，请检查输入及服务状态";
      throw new EnvironmentHttpError(`HTTP ${response.status}：${detailText}`, response.status, fieldErrors);
    }
    return body;
  }

  const enc = encodeURIComponent;

  return {
    async list(projectId, query = {}) {
      if (!projectId) throw new Error("project_id 不能为空");
      const params = new URLSearchParams();
      if (query.cursor) params.set("cursor", query.cursor);
      if (query.limit !== undefined) params.set("limit", String(query.limit));
      if (query.filter && query.filter.trim()) params.set("filter", query.filter);
      if (query.transport && query.transport !== "all") params.set("transport", query.transport);
      const qs = params.toString();
      const data = await request(`/projects/${enc(projectId)}/environments${qs ? `?${qs}` : ""}`, {method: "GET", signal: query.signal});
      const parsed = parseEnvironmentList(data);
      for (const item of parsed.items) {
        if (item.project_id !== projectId) throw new Error("拒绝跨项目环境列表响应（project_id 与请求项目不一致）");
      }
      return parsed;
    },

    async get(projectId, environmentId, options = {}) {
      if (!projectId || !environmentId) throw new Error("project_id 与 environment_id 不能为空");
      const suffix = options.revision !== undefined ? `?revision=${encodeURIComponent(String(options.revision))}` : "";
      const data = await request(`/projects/${enc(projectId)}/environments/${enc(environmentId)}${suffix}`,
        {method: "GET", signal: options.signal});
      const record = parseEnvironmentRecord(data);
      if (record.project_id !== projectId || record.id !== environmentId) {
        throw new Error("拒绝跨项目或 ID 不匹配的环境详情响应（project_id / id 不一致）");
      }
      return record;
    },

    async register(projectId, input, options = {}) {
      if (!projectId) throw new Error("project_id 不能为空");
      if (containsRawSecret(input)) {
        throw new Error("不允许裸密钥、密码或 secret/password 字段；请改用 SSH 密钥文件路径或 ~/.ssh/config 引用");
      }
      if (!isObj(input) || input.project_id !== projectId || input.transport !== "local" && input.transport !== "ssh") {
        throw new Error("环境登记输入 project_id 或 transport 不合法");
      }
      if (input.transport === "ssh" && (!isObj(input.ssh) || containsRawSecret(input.ssh))) {
        throw new Error("SSH 环境必须提供安全的 SSH 配置引用（ssh），且不得含密钥内容");
      }
      const body: Record<string, unknown> = {...input, project_id: projectId};
      if (options.expectedRevision !== undefined) body.expected_revision = options.expectedRevision;
      const data = await request(`/projects/${enc(projectId)}/environments`, {
        method: "POST", body: JSON.stringify(body), signal: options.signal,
      });
      const record = parseEnvironmentRecord(data);
      if (record.project_id !== projectId || record.id !== input.id) {
        throw new Error("环境登记响应 project_id/id 与请求不匹配（跨项目拒绝）");
      }
      return record;
    },

    async probe(projectId, environmentId, ref, options = {}) {
      if (!projectId || !environmentId) throw new Error("project_id 与 environment_id 不能为空");
      const checkedRef = ref === undefined ? undefined : parseEnvironmentRef(ref);
      if (checkedRef && (checkedRef.project_id !== projectId || checkedRef.id !== environmentId)) {
        throw new Error("探测引用 project_id/id 与目标环境路径不一致");
      }
      const data = await request(`/projects/${enc(projectId)}/environments/${enc(environmentId)}/probe`, {
        method: "POST",
        body: JSON.stringify(checkedRef ? {ref: checkedRef} : {}),
        signal: options.signal,
      });
      const raw = isObj(data) && isObj(data.snapshot) ? data.snapshot : data;
      const snap = parseCapabilitySnapshot(raw);
      if (snap.project_id !== null && snap.project_id !== projectId) {
        throw new Error("探测响应 project_id 与请求不匹配（拒绝跨项目快照）");
      }
      if (snap.environment_id !== null && snap.environment_id !== environmentId) {
        throw new Error("探测响应 environment_id 与请求不匹配");
      }
      if (checkedRef && snap.ref && (snap.ref.digest !== checkedRef.digest || snap.ref.revision !== checkedRef.revision)) {
        throw new Error("探测响应 ref 版本/digest 与请求引用不匹配");
      }
      return snap;
    },
  };
}
