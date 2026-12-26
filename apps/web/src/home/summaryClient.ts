/**
 * R6 09C read-only HTTP composition client for ObjectiveSummary.
 *
 * Uses ONLY existing production endpoints mounted by unified `create_app(svc)`:
 * - GET /api/v1/projects/{pid}/candidate-models (+ /{id} for adopted pointer detail)
 * - GET /api/v1/projects/{pid}/models
 * - GET /api/v1/projects/{pid}/evaluation/runs
 * - GET /api/v1/projects/{pid}/plans
 * - GET /api/v1/projects/{pid}/runs
 * - GET /api/v1/projects/{pid}/environments
 * - GET /api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor (07C, for observed GPU UUIDs)
 *
 * Per coordinator's 09C directive this client NEVER calls `/experience-advisor/*` or
 * 09B endpoints (09B is under independent-review repair). Objective is supplied by
 * App's single existing objective query so saving an objective immediately updates
 * the summary without duplicate fetches. Sections fail independently and honestly.
 */
import type {Resource} from "../api.ts";
import {createDagExecutionClient} from "../api.ts";
import {createEnvironmentClient} from "../environments/client.ts";
import {createResourceEtaClient} from "../environments/resourceClient.ts";
import type {DeviceResourceMonitorResult} from "../environments/resourceEta.ts";
import type {EnvironmentRecord} from "../environments/types.ts";
import {createCandidateModelsHttpClient} from "../models/candidateClient.ts";
import {createModelDetailHttpClient} from "../models/client.ts";
import type {CandidateDetail, CandidateOverview} from "../models/candidateTypes.ts";
import type {ModelSummary} from "../models/types.ts";
import type {EvalRunListItem, PlanRunState, SummarySectionErrors} from "./objectiveSummary.ts";

export type SummarySourcesData = {
  candidateOverview: CandidateOverview | null;
  adoptedDetail: CandidateDetail | null;
  modelSummaries: ModelSummary[] | null;
  evaluationRuns: EvalRunListItem[] | null;
  plans: Array<{plan_id: string; plan_digest: string; revision: number; state: string; task_type: string | null}> | null;
  runs: Array<Record<string, unknown>> | null;
  planRunStates?: Record<string, PlanRunState>;
  environments: EnvironmentRecord[] | null;
  deviceMonitors: Array<{deviceUuid: string; result: DeviceResourceMonitorResult | null; error?: string | null}>;
  errors: SummarySectionErrors;
};

export interface SummaryClient {
  loadSources(projectId: string, opts?: {signal?: AbortSignal}): Promise<SummarySourcesData>;
}

export class SummaryHttpError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(message: string, status: number, code: string) {
    super(message);
    this.name = "SummaryHttpError";
    this.status = status;
    this.code = code;
  }
}

function isObj(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

function errMessage(e: unknown): string {
  if (e instanceof Error && e.message) return e.message;
  return String(e ?? "读取失败");
}

const DEVICE_UUID_RE = /^[A-Za-z0-9][A-Za-z0-9:_-]{0,127}$/;

export function createSummaryHttpClient(fetcher?: typeof fetch, baseUrl = ""): SummaryClient {
  const doFetch: typeof fetch = fetcher ?? ((input, init) => fetch(input, init));

  async function getJson(path: string, signal?: AbortSignal): Promise<unknown> {
    const res = await doFetch(baseUrl + path, {method: "GET", signal, headers: {Accept: "application/json"}});
    const ct = (res.headers.get("content-type") ?? "").toLowerCase();
    if (!ct.includes("application/json")) {
      throw new SummaryHttpError(`接口未返回 JSON（HTTP ${res.status}）`, res.status, "NON_JSON_RESPONSE");
    }
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      body = null;
    }
    if (!res.ok) {
      const det = isObj(body) ? body.detail : null;
      let msg = `HTTP ${res.status}`;
      let code = `HTTP_${res.status}`;
      if (isObj(det)) {
        if (typeof det.message === "string") msg = `HTTP ${res.status}: ${det.message}`;
        if (typeof det.code === "string") code = det.code;
      } else if (typeof det === "string") {
        msg = `HTTP ${res.status}: ${det}`;
      }
      throw new SummaryHttpError(msg, res.status, code);
    }
    return body;
  }

  async function settled<T>(fn: () => Promise<T>): Promise<{value: T | null; error: string | null}> {
    try {
      return {value: await fn(), error: null};
    } catch (e) {
      return {value: null, error: errMessage(e)};
    }
  }

  return {
    async loadSources(projectId: string, opts?: {signal?: AbortSignal}): Promise<SummarySourcesData> {
      const signal = opts?.signal;
      const enc = encodeURIComponent(projectId);
      const candidateClient = createCandidateModelsHttpClient(doFetch, {baseUrl});
      const modelClient = createModelDetailHttpClient(doFetch, {baseUrl});
      const envClient = createEnvironmentClient(doFetch, `${baseUrl}/api/v1`);
      const resourceClient = createResourceEtaClient(doFetch, `${baseUrl}/api/v1`);
      const dagClient = createDagExecutionClient(fetcher);

      const [ovR, modelsR, evalR, plansR, runsR, envR] = await Promise.all([
        settled(() => candidateClient.overview(projectId, {signal})),
        settled(() => modelClient.listModels!(projectId, {signal})),
        settled(async (): Promise<EvalRunListItem[]> => {
          const body = await getJson(`/api/v1/projects/${enc}/evaluation/runs?limit=5`, signal);
          if (!isObj(body) || !Array.isArray(body.items)) throw new Error("评测列表缺少 items 数组");
          const out: EvalRunListItem[] = [];
          for (const raw of body.items) {
            if (!isObj(raw) || typeof raw.evaluation_id !== "string") continue;
            if (typeof raw.project_id === "string" && raw.project_id !== projectId) {
              throw new Error("拒绝跨项目 08A 评测条目（project_id 与当前项目不一致）");
            }
            out.push(raw as unknown as EvalRunListItem);
          }
          return out;
        }),
        settled(async () => {
          const res = await dagClient.dagPlans(projectId, {limit: 8, signal});
          return res.items.map(p => ({
            plan_id: p.plan_id, plan_digest: p.plan_digest, revision: p.revision,
            state: p.state, task_type: p.task_type ?? null,
          }));
        }),
        settled(async (): Promise<Array<Record<string, unknown>>> => {
          const body = await getJson(`/api/v1/projects/${enc}/runs`, signal);
          if (!Array.isArray(body)) throw new Error("项目运行列表响应不是数组");
          const out: Array<Record<string, unknown>> = [];
          for (const raw of body) {
            if (!isObj(raw)) continue;
            if (typeof raw.project_id === "string" && raw.project_id !== projectId) {
              throw new Error("拒绝跨项目运行条目（project_id 与当前项目不一致）");
            }
            if (typeof (raw.id ?? raw.run_id) === "string") out.push(raw);
          }
          // Keep full server-bounded list (up to 200) for matching/blockers; never truncate to 50
          // and then claim plans beyond that slice were "never dispatched".
          return out;
        }),
        settled(async () => (await envClient.list(projectId, {limit: 20, signal})).items),
      ]);

      // Adopted model detail (optional, own error channel, never fabricates on failure).
      let adoptedDetail: CandidateDetail | null = null;
      let adoptedDetailError: string | null = null;
      const ov = ovR.value;
      const adoptedRef = ov?.adoption?.adopted_ref ?? null;
      if (ov && ov.project_id === projectId && adoptedRef && adoptedRef.project_id === projectId && adoptedRef.id) {
        const d = await settled(() => candidateClient.detail(projectId, {
          id: adoptedRef.id, revision: adoptedRef.revision, digest: adoptedRef.digest ?? undefined,
        }, {signal}));
        adoptedDetail = d.value;
        adoptedDetailError = d.error;
      }

      // 07C device monitor for real observed GPU device UUIDs (max 2, read-only).
      const monitorsInput: Array<{deviceUuid: string; result: DeviceResourceMonitorResult | null; error?: string | null}> = [];
      if (envR.value) {
        const seen = new Set<string>();
        for (const env of envR.value) {
          const gpu = env.latest_snapshot?.gpu as Record<string, unknown> | undefined;
          const devs = gpu && Array.isArray(gpu.devices) ? gpu.devices : [];
          for (const d of devs) {
            if (!isObj(d) || typeof d.uuid !== "string" || !DEVICE_UUID_RE.test(d.uuid) || seen.has(d.uuid)) continue;
            seen.add(d.uuid);
            if (seen.size > 2) break;
          }
        }
        for (const uuid of Array.from(seen).slice(0, 2)) {
          const m = await settled(() => resourceClient.deviceMonitor(projectId, uuid, {signal}));
          monitorsInput.push({deviceUuid: uuid, result: m.value, error: m.error ?? undefined});
        }
      }

      // Authoritative per-plan dispatch check (limit=1) for shown plans so we never infer
      // "never dispatched" from a bounded global run sample or cross-page truncation.
      const planRunStates: Record<string, PlanRunState> = {};
      if (plansR.value) {
        const seenDigest = new Set<string>();
        const topPlans = plansR.value.filter(p => {
          if (!p.plan_digest || seenDigest.has(p.plan_digest)) return false;
          seenDigest.add(p.plan_digest);
          return true;
        }).slice(0, 6);
        await Promise.all(topPlans.map(async p => {
          const pr = await settled(() => dagClient.dagPlanRuns(projectId, p.plan_id, {limit: 1, signal}));
          if (pr.value) {
            const firstRun = pr.value.items[0];
            planRunStates[p.plan_digest] = firstRun && typeof firstRun === "object"
              ? {status: "has_run", run: firstRun as unknown as Record<string, unknown>}
              : {status: "none"};
          } else {
            planRunStates[p.plan_digest] = {status: "unknown", error: pr.error ?? "查询失败"};
          }
        }));
      }

      const errors: SummarySectionErrors = {};
      if (ovR.error) errors.adoption = ovR.error;
      if (adoptedDetailError) errors.adoptedDetail = adoptedDetailError;
      if (modelsR.error) errors.models = modelsR.error;
      if (evalR.error) errors.comparison = evalR.error;
      if (plansR.error) errors.plans = plansR.error;
      if (runsR.error) errors.runs = runsR.error;
      if (envR.error) errors.gpu = envR.error;

      return {
        candidateOverview: ov && ov.project_id === projectId ? ov : null,
        adoptedDetail,
        modelSummaries: modelsR.value,
        evaluationRuns: evalR.value,
        plans: plansR.value,
        runs: runsR.value,
        planRunStates,
        environments: envR.value,
        deviceMonitors: monitorsInput,
        errors,
      };
    },
  };
}

export type {Resource};
