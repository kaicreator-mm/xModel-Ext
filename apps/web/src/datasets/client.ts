/**
 * R6 03A dataset HTTP client (injected client interface + fetch adapter).
 *
 * Targets only existing production routes mounted by unified `create_app(svc)`:
 *   GET  /api/v1/projects/{pid}/datasets?studio=true[&cursor=...]
 *   GET  /api/v1/projects/{pid}/datasets/{id}[?revision=N]
 *   GET  /api/v1/projects/{pid}/datasets/{id}/files/{fileId}[?revision=N&offset=&limit=]
 *   POST /api/v1/projects/{pid}/imports/preview   {kind:"dataset", source, role:"FIT", ...}
 *   POST /api/v1/projects/{pid}/imports/commit    {kind:"dataset", preview_digest, request_key}
 *   POST /api/v1/projects/{pid}/imports/acquire   {kind:"dataset", preview_digest, confirm: true, request_key}
 *   GET  /api/v1/projects/{pid}/imports/acquisitions?limit=50
 *   GET  /api/v1/projects/{pid}/imports/acquisitions/{acquisition_id}
 *
 * File previews are requested by IDs only — never by `path` (the server rejects
 * path query params with 400). Every response is strictly parsed in model.ts.
 */
import {
  buildAcquireBody,
  createAssetAcquisitionClient,
} from "../acquisition/client.ts";
import type {AssetAcquireBody, AssetAcquisition} from "../acquisition/types.ts";
import {
  parseDatasetDetail,
  parseDatasetFilePreview,
  parseDatasetList,
  parseDatasetPreview,
  parseDatasetRevision,
} from "./model.ts";
import type {
  DatasetDetail,
  DatasetFilePreview,
  DatasetList,
  DatasetPreview,
  DatasetRevision,
} from "./types.ts";

export const DATASET_FILE_PREVIEW_LIMIT = 50;
export const DATASET_FILE_PREVIEW_MAX_LIMIT = 100;

export interface DatasetDetailQuery {
  id: string;
  revision?: number | null;
  fileId?: string | null;
}

export interface DatasetClient {
  list(projectId: string, opts?: {signal?: AbortSignal; cursor?: string | null}): Promise<DatasetList>;
  preview(projectId: string, body: Record<string, unknown>, opts?: {signal?: AbortSignal}): Promise<DatasetPreview>;
  commit(projectId: string, body: {preview_digest: string; request_key: string}, opts?: {signal?: AbortSignal}): Promise<DatasetRevision>;
  detail(projectId: string, query: DatasetDetailQuery, opts?: {signal?: AbortSignal}): Promise<DatasetDetail>;
  filePreview(projectId: string, query: DatasetDetailQuery, offset: number, limit: number, opts?: {signal?: AbortSignal}): Promise<DatasetFilePreview>;
  /** i106: user-confirmed acquisition of a persisted remote preview (confirm: true). */
  acquire(projectId: string, body: AssetAcquireBody, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
  /** i106: persisted acquisition records, newest first. */
  acquisitions(projectId: string, opts?: {signal?: AbortSignal; limit?: number}): Promise<AssetAcquisition[]>;
  /** i106: poll one acquisition record while it is ACQUIRING. */
  acquisition(projectId: string, acquisitionId: string, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
}

export class DatasetHttpError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "DatasetHttpError";
    this.status = status;
  }
}

function validOffset(offset: number): number {
  if (!Number.isSafeInteger(offset) || offset < 0) throw new Error("文件分页 offset 不合法");
  return offset;
}
function validLimit(limit: number): number {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > DATASET_FILE_PREVIEW_MAX_LIMIT) throw new Error("文件分页 limit 不合法");
  return limit;
}

export function createDatasetHttpClient(fetcher?: typeof fetch, baseUrl = ""): DatasetClient {
  const base = baseUrl.replace(/\/+$/, "");
  const acquisitionClient = createAssetAcquisitionClient(fetcher ?? fetch, base);

  async function request(path: string, init: {method: "GET" | "POST"; body?: unknown; signal?: AbortSignal}): Promise<unknown> {
    const headers: Record<string, string> = {Accept: "application/json"};
    let payload: string | undefined;
    if (init.body !== undefined) {
      headers["Content-Type"] = "application/json";
      payload = JSON.stringify(init.body);
    }
    const doFetch: typeof fetch = fetcher ?? ((input, init2) => fetch(input, init2));
    let res: Response;
    try {
      res = await doFetch(base + path, {method: init.method, headers, body: payload, signal: init.signal});
    } catch (e) {
      // Network / abort: surface as a plain message; never fabricate an empty result.
      throw new Error(e instanceof Error && e.name === "AbortError" ? "请求已取消" : "无法连接数据集服务（离线或服务未启动）");
    }
    const contentType = res.headers.get("content-type") ?? "";
    let value: unknown = null;
    if (contentType.includes("json")) {
      try { value = await res.json(); } catch { value = null; }
    } else {
      // SPA fallback HTML is not a dataset payload; refuse to parse it.
      const text = await res.text().catch(() => "");
      if (!res.ok) throw new DatasetHttpError(`HTTP ${res.status}`, res.status);
      throw new DatasetHttpError("数据集接口返回了非 JSON 内容（可能是前端页面回退），未解析", res.status);
    }
    if (!res.ok) {
      const detail = value && typeof value === "object" && typeof (value as {detail?: unknown}).detail === "string"
        ? String((value as {detail: unknown}).detail) : `HTTP ${res.status}`;
      throw new DatasetHttpError(detail, res.status);
    }
    return value;
  }

  function revisionSuffix(revision: number | null | undefined): string {
    return revision ? `?revision=${encodeURIComponent(String(revision))}` : "";
  }
  function detailPath(projectId: string, id: string): string {
    return `/api/v1/projects/${encodeURIComponent(projectId)}/datasets/${encodeURIComponent(id)}`;
  }

  return {
    async list(projectId, opts) {
      const params = new URLSearchParams({studio: "true"});
      if (opts?.cursor) params.set("cursor", opts.cursor);
      const raw = await request(`/api/v1/projects/${encodeURIComponent(projectId)}/datasets?${params.toString()}`,
        {method: "GET", signal: opts?.signal});
      return parseDatasetList(raw, {projectId});
    },
    async preview(projectId, body, opts) {
      const raw = await request(`/api/v1/projects/${encodeURIComponent(projectId)}/imports/preview`,
        {method: "POST", body, signal: opts?.signal});
      return parseDatasetPreview(raw, {projectId});
    },
    async commit(projectId, body, opts) {
      if (!/^[0-9a-f]{64}$/.test(body.preview_digest)) throw new Error("preview_digest 不合法");
      const raw = await request(`/api/v1/projects/${encodeURIComponent(projectId)}/imports/commit`,
        {method: "POST", body: {kind: "dataset", preview_digest: body.preview_digest, request_key: body.request_key}, signal: opts?.signal});
      return parseDatasetRevision(raw, {projectId});
    },
    async detail(projectId, query, opts) {
      const raw = await request(detailPath(projectId, query.id) + revisionSuffix(query.revision),
        {method: "GET", signal: opts?.signal});
      return parseDatasetDetail(raw, {
        projectId, expectedId: query.id,
        ...(query.revision ? {expectedRevision: query.revision} : {}),
      });
    },
    async filePreview(projectId, query, offset, limit, opts) {
      const params = new URLSearchParams({offset: String(validOffset(offset)), limit: String(validLimit(limit))});
      if (query.revision) params.set("revision", String(query.revision));
      if (!query.fileId) throw new Error("缺少 file_id");
      const raw = await request(
        `${detailPath(projectId, query.id)}/files/${encodeURIComponent(query.fileId)}?${params.toString()}`,
        {method: "GET", signal: opts?.signal});
      return parseDatasetFilePreview(raw, {
        projectId, datasetId: query.id, fileId: query.fileId,
        ...(query.revision ? {expectedRevision: query.revision} : {}),
      });
    },
    async acquire(projectId, body, opts) {
      // Body passes through buildAcquireBody so `confirm` must be exactly true.
      const normalized = buildAcquireBody(body.kind, body.preview_digest, body.request_key);
      return acquisitionClient.acquire(projectId, normalized, opts);
    },
    async acquisitions(projectId, opts) {
      return acquisitionClient.acquisitions(projectId, opts);
    },
    async acquisition(projectId, acquisitionId, opts) {
      return acquisitionClient.acquisition(projectId, acquisitionId, opts);
    },
  };
}
