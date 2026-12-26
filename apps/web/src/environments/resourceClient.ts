/**
 * R6 07C read-only HTTP client for resource monitoring & ETA.
 *
 * Proposed endpoints for the integration owner to wire onto existing
 * ApplicationService / StateStore (07C itself does not edit api/__init__.py or
 * service.py to avoid conflicts in the shared worktree):
 *
 *   GET  /api/v1/projects/{pid}/jobs/{job_id}/resource-eta
 *        -> estimate_resource_eta(collect_job_telemetry(store, job_id, project_id=pid))
 *           (or collect_job_resource_eta(store, job_id, project_id=pid))
 *   GET  /api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor
 *        -> collect_device_resource_monitor(store, device_uuid, project_id=pid)
 *   POST /api/v1/projects/{pid}/resource-eta/estimate   (body IS telemetry dict)
 *        -> estimate_resource_eta(body)
 *
 * Every call is GET (no queue/GPU side effects) or pure POST /estimate (pure
 * function on supplied telemetry, never touches queue or GPU). Response bodies
 * are strictly parsed and cross-project checked.
 */
import {parseDeviceResourceMonitor, parseResourceEtaResult, isRecord} from "./resourceEta.ts";
import type {DeviceResourceMonitorResult, ResourceEtaResult} from "./resourceEta.ts";

export class ResourceEtaHttpError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ResourceEtaHttpError";
    this.status = status;
  }
}

export interface ResourceEtaClient {
  jobEta(projectId: string, jobId: string, options?: {signal?: AbortSignal}): Promise<ResourceEtaResult>;
  deviceMonitor(projectId: string, deviceUuid: string, options?: {signal?: AbortSignal}): Promise<DeviceResourceMonitorResult>;
  estimateTelemetry(projectId: string, telemetry: Record<string, unknown>, options?: {signal?: AbortSignal}): Promise<ResourceEtaResult>;
}

export function isOfflineFetchError(e: unknown): boolean {
  if (e instanceof ResourceEtaHttpError) return e.status === 0 || e.status >= 500; // 4xx means server responded (online)
  return true; // TypeError network failure / non-HTTP failure
}

export function createResourceEtaClient(fetcher: typeof fetch = fetch, basePath = "/api/v1"): ResourceEtaClient {
  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const isPost = (init.method ?? "GET").toUpperCase() !== "GET";
    let response: Response;
    try {
      response = await fetcher(basePath + path, {
        ...init,
        headers: {
          Accept: "application/json",
          ...(isPost ? {"Content-Type": "application/json"} : {}),
          ...((init.headers as Record<string, string> | undefined) ?? {}),
        },
      });
    } catch (e) {
      throw new ResourceEtaHttpError("网络连接中断（无法到达本地 API）：" + (e instanceof Error ? e.message : String(e)), 0);
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (!contentType.toLowerCase().includes("application/json")) {
      throw new ResourceEtaHttpError(`无法连接本地 JSON API (HTTP ${response.status})`, response.status);
    }
    const body: unknown = await response.json();
    if (!response.ok) {
      const detail = isRecord(body) ? body.detail : undefined;
      const msg = typeof detail === "string" ? detail
        : (isRecord(detail) && typeof detail.message === "string" ? detail.message : "请求未通过");
      throw new ResourceEtaHttpError(`HTTP ${response.status}：${msg}`, response.status);
    }
    return body;
  }

  const enc = encodeURIComponent;

  return {
    async jobEta(projectId, jobId, options = {}) {
      if (!projectId || !jobId) throw new Error("projectId 与 jobId 不能为空");
      const raw = await request(`/projects/${enc(projectId)}/jobs/${enc(jobId)}/resource-eta`, {method: "GET", signal: options.signal});
      // Also accept {eta: {...}} envelope or bare result.
      const body = isRecord(raw) && isRecord(raw.result) ? raw.result : (isRecord(raw) && isRecord(raw.eta_result) ? raw.eta_result : raw);
      return parseResourceEtaResult(body, {projectId});
    },

    async deviceMonitor(projectId, deviceUuid, options = {}) {
      if (!projectId || !deviceUuid) throw new Error("projectId 与 deviceUuid 不能为空");
      const raw = await request(`/projects/${enc(projectId)}/resource-devices/${enc(deviceUuid)}/monitor`, {method: "GET", signal: options.signal});
      return parseDeviceResourceMonitor(raw, {projectId});
    },

    async estimateTelemetry(projectId, telemetry, options = {}) {
      if (!projectId || !isRecord(telemetry)) throw new Error("projectId 与 telemetry 必填");
      const raw = await request(`/projects/${enc(projectId)}/resource-eta/estimate`, {
        method: "POST", body: JSON.stringify(telemetry), signal: options.signal,
      });
      return parseResourceEtaResult(raw, {projectId});
    },
  };
}
