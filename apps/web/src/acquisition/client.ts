/**
 * HTTP adapter for the confirmed remote asset acquisition routes:
 *   POST /api/v1/projects/{pid}/imports/acquire                      {kind, preview_digest, confirm: true, request_key}
 *   GET  /api/v1/projects/{pid}/imports/acquisitions?limit=50        {items: [record...]} newest first
 *   GET  /api/v1/projects/{pid}/imports/acquisitions/{acquisition_id} record
 *
 * The POST never sends `confirm` implicitly: callers build the body through
 * `buildAcquireBody`, which refuses anything but an exact `true`.
 * HTTP 409 refusals carry `{detail, code}`; the code is surfaced on
 * `AssetAcquisitionError.code` so the UI can explain it in Chinese.
 */
import {parseAssetAcquisition, parseAssetAcquisitionList} from "./parse.ts";
import type {AssetAcquireBody, AssetAcquisition, AssetKind} from "./types.ts";

export const ACQUIRE_LIST_LIMIT = 50;
const HEX64 = /^[0-9a-f]{64}$/;

export class AssetAcquisitionError extends Error {
  readonly status: number;
  readonly code: string | null;
  constructor(message: string, status: number, code: string | null) {
    super(message);
    this.name = "AssetAcquisitionError";
    this.status = status;
    this.code = code;
  }
}

export function buildAcquireBody(kind: AssetKind, previewDigest: string, requestKey: string): AssetAcquireBody {
  if (!HEX64.test(previewDigest)) throw new Error("preview_digest 不合法");
  if (typeof requestKey !== "string" || !requestKey.trim() || requestKey.length > 200) throw new Error("request_key 不合法");
  return {kind, preview_digest: previewDigest, confirm: true, request_key: requestKey};
}

/** Fresh idempotency key per acquire submission (crypto.randomUUID when present). */
export function newAcquireRequestKey(): string {
  const c = globalThis.crypto;
  return c && typeof c.randomUUID === "function"
    ? c.randomUUID()
    : `acq-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export interface AssetAcquisitionClient {
  acquire(projectId: string, body: AssetAcquireBody, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
  acquisitions(projectId: string, opts?: {signal?: AbortSignal; limit?: number}): Promise<AssetAcquisition[]>;
  acquisition(projectId: string, acquisitionId: string, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
}

type RequestInit = {method: "GET" | "POST"; body?: unknown; signal?: AbortSignal};

async function requestVia(fetcher: typeof fetch, base: string, path: string, init: RequestInit): Promise<unknown> {
  const headers: Record<string, string> = {Accept: "application/json"};
  let payload: string | undefined;
  if (init.body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(init.body);
  }
  let res: Response;
  try {
    res = await fetcher(base + path, {method: init.method, headers, body: payload, signal: init.signal});
  } catch (e) {
    throw new Error(e instanceof Error && e.name === "AbortError" ? "请求已取消" : "无法连接获取服务（离线或服务未启动）");
  }
  let value: unknown = null;
  const contentType = res.headers.get("content-type") ?? "";
  if (contentType.includes("json")) {
    try { value = await res.json(); } catch { value = null; }
  }
  if (!res.ok) {
    const obj = value && typeof value === "object" ? value as {detail?: unknown; code?: unknown} : null;
    const detail = typeof obj?.detail === "string" ? obj.detail : `HTTP ${res.status}`;
    const code = typeof obj?.code === "string" ? obj.code : null;
    throw new AssetAcquisitionError(detail, res.status, code);
  }
  return value;
}

function projectPath(projectId: string, suffix: string): string {
  return `/api/v1/projects/${encodeURIComponent(projectId)}/imports/acquisitions${suffix}`;
}

export function createAssetAcquisitionClient(fetcher: typeof fetch = fetch, baseUrl = ""): AssetAcquisitionClient {
  const base = baseUrl.replace(/\/+$/, "");
  return {
    async acquire(projectId, body, opts) {
      if (body.confirm !== true) throw new Error("获取必须显式确认（confirm: true）");
      const raw = await requestVia(fetcher, base, `/api/v1/projects/${encodeURIComponent(projectId)}/imports/acquire`,
        {method: "POST", body, signal: opts?.signal});
      return parseAssetAcquisition(raw);
    },
    async acquisitions(projectId, opts) {
      const params = new URLSearchParams({limit: String(Math.max(1, Math.min(opts?.limit ?? ACQUIRE_LIST_LIMIT, 200)))});
      const raw = await requestVia(fetcher, base, projectPath(projectId, `?${params.toString()}`), {method: "GET", signal: opts?.signal});
      return parseAssetAcquisitionList(raw).items;
    },
    async acquisition(projectId, acquisitionId, opts) {
      if (!acquisitionId) throw new Error("缺少 acquisition_id");
      const raw = await requestVia(fetcher, base, projectPath(projectId, `/${encodeURIComponent(acquisitionId)}`), {method: "GET", signal: opts?.signal});
      return parseAssetAcquisition(raw);
    },
  };
}
