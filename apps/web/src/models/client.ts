/**
 * Injected client interfaces and HTTP adapter for R6 02B model detail & lineage.
 *
 * The panel never hardcodes global fetch when a client is supplied. HTTP adapter
 * targets L2's `GET /api/v1/projects/{pid}/models` and `GET .../models/{id}` routes
 * and strictly parses Card+Lineage payloads via parseModelDetail / parseModelSummary.
 */
import {createAssetAcquisitionClient} from "../acquisition/client.ts";
import type {AssetAcquireBody, AssetAcquisition} from "../acquisition/types.ts";
import {parseModelDetail, parseModelSummary, summaryFromModelRevisionSnapshot} from "./model.ts";
import {MODEL_DETAIL_SCHEMA} from "./types.ts";
import {parseModelDetailRoute} from "./route.ts";
import type {ModelDetail, ModelRef, ModelSummary} from "./types.ts";

export interface ModelDetailQuery {
  id: string;
  kind?: "model" | "artifact";
  revision?: number | null;
  digest?: string | null;
}

export interface ModelDetailClient {
  modelDetail(projectId: string, query: ModelDetailQuery, opts?: {signal?: AbortSignal}): Promise<ModelDetail>;
  listModels?(projectId: string, opts?: {signal?: AbortSignal}): Promise<ModelSummary[]>;
  /** i106: user-confirmed acquisition of a persisted remote preview (confirm: true). */
  acquire?(projectId: string, body: AssetAcquireBody, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
  /** i106: persisted acquisition records, newest first. */
  acquisitions?(projectId: string, opts?: {signal?: AbortSignal; limit?: number}): Promise<AssetAcquisition[]>;
  /** i106: poll one acquisition record while it is ACQUIRING. */
  acquisition?(projectId: string, acquisitionId: string, opts?: {signal?: AbortSignal}): Promise<AssetAcquisition>;
}

export interface ModelActionContext {
  projectId: string;
  detail: ModelDetail;
}

export type ModelActionHandler = (context: ModelActionContext, item?: unknown) => void | Promise<void>;

/** Coordinator-supplied action callbacks for operations that are wired up. */
export interface ModelActionHandlers {
  trial?: ModelActionHandler;
  export?: ModelActionHandler;
  download?: ModelActionHandler;
  compare?: ModelActionHandler;
  train?: ModelActionHandler;
  file?: ModelActionHandler;
}

export type PanelTargetResolution =
  | {ok: true; projectId: string; query: ModelDetailQuery; returnTo: string | null}
  | {ok: false; error: string};

export function resolvePanelTarget(props: {
  projectId: string;
  modelId?: string | null;
  kind?: "model" | "artifact";
  revision?: number | null;
  digest?: string | null;
  hashRoute?: string | null;
}): PanelTargetResolution {
  if (props.hashRoute !== undefined && props.hashRoute !== null) {
    const route = parseModelDetailRoute(props.hashRoute);
    if (!route) return {ok: false, error: "模型详情深链格式不合法或包含不安全参数"};
    if (route.projectId !== props.projectId) {
      return {ok: false, error: "深链项目与当前项目不一致（拒绝跨项目展示）"};
    }
    return {
      ok: true, projectId: props.projectId, returnTo: route.returnTo,
      query: {id: route.id, kind: route.kind, revision: route.revision, digest: route.digest},
    };
  }
  const id = props.modelId;
  if (typeof id !== "string" || !id.trim()) return {ok: false, error: "未指定模型 ID，无法读取模型详情"};
  if (props.revision !== undefined && props.revision !== null &&
      (typeof props.revision !== "number" || !Number.isInteger(props.revision) || props.revision < 1)) {
    return {ok: false, error: "指定的模型版本 revision 不合法"};
  }
  if (props.digest !== undefined && props.digest !== null && !/^[0-9a-f]{64}$/i.test(props.digest)) {
    return {ok: false, error: "指定的模型摘要 digest 格式不合法"};
  }
  return {
    ok: true, projectId: props.projectId, returnTo: null,
    query: {
      id, kind: props.kind ?? "model",
      revision: props.revision ?? null, digest: props.digest ?? null,
    },
  };
}

function toQuerySuffix(query: ModelDetailQuery): string {
  const params = new URLSearchParams();
  if (query.kind && query.kind !== "model") params.set("kind", query.kind);
  if (query.revision !== undefined && query.revision !== null) params.set("revision", String(query.revision));
  if (query.digest) params.set("digest", query.digest);
  const s = params.toString();
  return s ? `?${s}` : "";
}

export function createModelDetailHttpClient(
  fetcher: typeof fetch = fetch,
  opts?: {baseUrl?: string},
): ModelDetailClient {
  const base = (opts?.baseUrl ?? "").replace(/\/+$/, "");
  const acquisitionClient = createAssetAcquisitionClient(fetcher, base);

  async function request(path: string, signal?: AbortSignal): Promise<unknown> {
    const res = await fetcher(base + path, {method: "GET", signal, headers: {Accept: "application/json"}});
    let payload: unknown = null;
    if (typeof res.json === "function") {
      try { payload = await res.json(); } catch { payload = null; }
    } else if (typeof res.text === "function") {
      const t = await res.text();
      try { payload = JSON.parse(t); } catch { payload = t; }
    }
    if (!res.ok) {
      const detail = payload && typeof payload === "object" && "detail" in payload && typeof (payload as {detail: unknown}).detail === "string"
        ? String((payload as {detail: unknown}).detail) : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    return payload;
  }

  return {
    async modelDetail(projectId, query, reqOpts) {
      const path = `/api/v1/projects/${encodeURIComponent(projectId)}/models/${encodeURIComponent(query.id)}${toQuerySuffix(query)}`;
      const raw = await request(path, reqOpts?.signal);
      const isDetail = (v: unknown): boolean => Boolean(v && typeof v === "object" &&
        (v as {schema?: unknown}).schema === MODEL_DETAIL_SCHEMA &&
        "card" in (v as object) && "lineage" in (v as object));
      let candidate: unknown = null;
      if (isDetail(raw)) candidate = raw;
      else if (raw && typeof raw === "object" && isDetail((raw as {detail?: unknown}).detail)) candidate = (raw as {detail: unknown}).detail;
      else if (raw && typeof raw === "object" && "model" in raw && "versions" in raw) {
        throw new Error("模型详情接口当前仅返回 {model, versions} 登记快照，未接通 02B Card+Lineage；请协调者在 service/API 中接入 xmodel_ext.models.lineage.build_model_detail");
      } else {
        throw new Error("模型详情响应不是有效的 Card+Lineage（schema xmodel-ext-model-detail-v1），未猜测或补造结构");
      }
      return parseModelDetail(candidate, {
        projectId,
        expectedId: query.id,
        ...(query.revision !== undefined && query.revision !== null ? {expectedRevision: query.revision} : {}),
        ...(query.digest ? {expectedDigest: query.digest} : {}),
      });
    },
    async listModels(projectId, reqOpts) {
      const raw = await request(`/api/v1/projects/${encodeURIComponent(projectId)}/models`, reqOpts?.signal);
      const list = Array.isArray(raw) ? raw
        : raw && typeof raw === "object" && Array.isArray((raw as {items?: unknown}).items) ? (raw as {items: unknown[]}).items
        : null;
      if (!list) throw new Error("模型列表响应缺少 items 数组");
      return list.map(item => {
        const isSummary = Boolean(item && typeof item === "object" && (item as {schema?: unknown}).schema === "xmodel-ext-model-summary-v1");
        const s = isSummary ? parseModelSummary(item) : summaryFromModelRevisionSnapshot(item);
        if (s.project_id !== projectId) throw new Error("模型列表包含跨项目条目，已拒绝");
        return s;
      });
    },
    acquire: (projectId, body, reqOpts) => acquisitionClient.acquire(projectId, body, reqOpts),
    acquisitions: (projectId, reqOpts) => acquisitionClient.acquisitions(projectId, reqOpts),
    acquisition: (projectId, acquisitionId, reqOpts) => acquisitionClient.acquisition(projectId, acquisitionId, reqOpts),
  };
}

/** Convenience pure adapter: ref -> ModelDetailQuery. */
export function queryFromRef(ref: ModelRef): ModelDetailQuery {
  return {id: ref.id, kind: ref.kind, revision: ref.revision, digest: ref.digest};
}
