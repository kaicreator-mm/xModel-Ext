/**
 * R6 06E generation return HTTP client over STOCK routes only.
 *
 * Routes used (all already served by create_app; no new backend routes required):
 * - 03B: POST /handoffs/prompts, /handoffs/export, /handoffs/preview,
 *        /handoffs/{id}/mapping-drafts, /handoffs/accept; GET /handoffs/{id}
 * - 06A: GET /dag-handoffs/{dagHandoffId}, GET /runs/{runId},
 *        POST /runs/{runId}/tasks/{taskId}/handoff/preview,
 *        POST /runs/{runId}/tasks/{taskId}/handoff/accept
 * - 03A: GET /datasets/{datasetId}?revision=..., GET /datasets/{datasetId}/files/{fileId}?revision=...
 *
 * Never touches Host rclone/shell/credentials; never uploads private corpus; never calls paid APIs.
 */
import {
  ExchangeHttpError,
  assertBrowserSafePayload,
  assertSafeRelativePath,
  createExchangeHttpClient,
  encodeProjectPath,
} from "./client.ts";
import type {ExchangeClient, PreviewReturnInput} from "./client.ts";
import {
  GENERATION_BINDING_TAG_PREFIX,
  GENERATION_RETURN_SCHEMA,
  GenerationReturnClientError,
  buildGenerationLinks,
  evaluateDraftAcceptanceGate,
  parseDagHandoffAccept,
  parseDagHandoffDetail,
  parseDagHandoffPreview,
  parseDagRunSummary,
  parseDatasetRevisionDetail,
  parseGenerationHandoffContract,
  renderConcretePrompt,
  verifyExchangeBindingForDagHandoff,
} from "./generationTypes.ts";
import type {
  DagHandoffAcceptView, DagHandoffDetail, DagHandoffPreviewView, DagRunSummaryView,
  DatasetRevisionDetailView, GenerationHandoffContract, GenerationPromptExport,
  GenerationReturnOutcome, GenerationTaskContext,
} from "./generationTypes.ts";
import type {
  AcceptResult, HandoffDetail, MappingDraft,
} from "./types.ts";

const LOGICAL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/;
const HEX64_RE = /^[0-9a-f]{64}$/;

export type PreviewTaskReturnInput = {
  exchangeHandoffId: string;
  returnDir?: string | null;
  source?: PreviewReturnInput["source"];
  selection?: {files: string[]} | null;
  noteText?: string | null;
  readmePath?: string | null;
  allowBadRows?: boolean;
};

export type ReviseTaskMappingInput = {
  exchangeHandoffId: string;
  mapping: Record<string, string>;
  expectedRevision: number;
  selection?: {files: string[]} | null;
  allowBadRows?: boolean;
};

export type AcceptTaskReturnInput = {
  exchangeHandoffId: string;
  draft: MappingDraft;
  confirmed: boolean;
  requestKey?: string;
  background?: boolean;
  name?: string;
  license?: string;
  nowEpoch?: number;
  planId?: string | null;
};

export interface GenerationReturnClient {
  readonly exchange: ExchangeClient;
  getDagHandoff(projectId: string, dagHandoffId: string): Promise<DagHandoffDetail>;
  getDagRun(projectId: string, runId: string): Promise<DagRunSummaryView>;
  previewDagHandoff(
    projectId: string, runId: string, taskId: string,
    input: {manifest_digest: string; mapping_revision?: number | string | null; payload?: Record<string, unknown>},
  ): Promise<DagHandoffPreviewView>;
  acceptDagHandoff(
    projectId: string, runId: string, taskId: string,
    input: {
      preview_digest?: string; manifest_digest?: string;
      mapping_revision?: number | string | null; payload?: Record<string, unknown>; background?: boolean;
    },
  ): Promise<DagHandoffAcceptView>;
  getDatasetRevision(projectId: string, datasetId: string, revision: number): Promise<DatasetRevisionDetailView>;
  previewDatasetFile(
    projectId: string, datasetId: string, fileId: string, revision: number, offset?: number, limit?: number,
  ): Promise<Record<string, unknown>>;
  verifyBinding(
    projectId: string,
    ids: {dagHandoffId: string; exchangeHandoffId: string; runId?: string; taskId?: string},
  ): Promise<{dagHandoff: DagHandoffDetail; exchangeDetail: HandoffDetail; contract: GenerationHandoffContract}>;
  exportForDagHandoff(projectId: string, dagHandoff: DagHandoffDetail, opts?: {confirmed?: boolean}): Promise<GenerationPromptExport>;
  previewTaskReturn(projectId: string, ctx: GenerationTaskContext, input: PreviewTaskReturnInput): Promise<MappingDraft>;
  reviseTaskMapping(projectId: string, ctx: GenerationTaskContext, input: ReviseTaskMappingInput): Promise<MappingDraft>;
  acceptTaskReturn(projectId: string, ctx: GenerationTaskContext, input: AcceptTaskReturnInput): Promise<GenerationReturnOutcome>;
}

function checkLogicalId(id: string, what: string): string {
  if (typeof id !== "string" || !LOGICAL_ID_RE.test(id)) {
    throw new GenerationReturnClientError(`无效的 ${what}`, {code: "INVALID_ID", status: 400});
  }
  return encodeURIComponent(id);
}

function extractHttpError(body: unknown, status: number): ExchangeHttpError {
  const top = body && typeof body === "object" && !Array.isArray(body)
    ? (body as Record<string, unknown>) : {};
  const detailObj = top.detail && typeof top.detail === "object" && !Array.isArray(top.detail)
    ? (top.detail as Record<string, unknown>) : null;
  const src = detailObj || top;
  const message = typeof src.message === "string" ? src.message
    : typeof top.detail === "string" ? top.detail
      : typeof top.message === "string" ? top.message : `请求失败 (HTTP ${status})`;
  const code = typeof src.code === "string" ? src.code
    : Array.isArray(src.reasons) && typeof src.reasons[0] === "string" ? String(src.reasons[0])
      : typeof src.error_code === "string" ? src.error_code : `HTTP_${status}`;
  const repairPrompt = typeof src.repair_prompt === "string" ? src.repair_prompt : null;
  const details = src.details && typeof src.details === "object" && !Array.isArray(src.details)
    ? (src.details as Record<string, unknown>) : src;
  return new ExchangeHttpError(message, {status, code, details, repairPrompt});
}

function toGenerationError(err: unknown, fallbackCode = "GENERATION_HTTP_ERROR"): GenerationReturnClientError {
  if (err instanceof GenerationReturnClientError) return err;
  if (err instanceof ExchangeHttpError) {
    let code = err.code;
    if (code === "HTTP_400" && /跨项目/.test(err.message)) code = "CROSS_PROJECT_DENIED";
    else if (code === "HTTP_404") code = "HANDOFF_OR_RESOURCE_NOT_FOUND";
    return new GenerationReturnClientError(err.message, {
      code, status: err.status, details: err.details, repairPrompt: err.repairPrompt,
    });
  }
  if (err instanceof Error) {
    return new GenerationReturnClientError(err.message || "操作失败", {
      code: (err as Error & {code?: string}).code || fallbackCode, status: 400,
    });
  }
  return new GenerationReturnClientError("操作失败（未知错误）", {code: fallbackCode, status: 400});
}

export async function sha256Hex(text: string): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new GenerationReturnClientError("当前环境不支持 WebCrypto SHA-256，拒绝在无法核验哈希时伪称已核验", {
      code: "WEBCRYPTO_UNAVAILABLE", status: 500,
    });
  }
  const buf = await subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
}

export function createGenerationReturnHttpClient(
  fetchImpl?: typeof fetch,
  basePrefix = "/api/v1",
  exchangeClient?: ExchangeClient,
): GenerationReturnClient {
  const f: typeof fetch | undefined = fetchImpl
    ?? (typeof fetch === "function" ? fetch.bind(globalThis) : undefined);
  const exchange = exchangeClient ?? createExchangeHttpClient(fetchImpl, basePrefix);
  const prefix = basePrefix.replace(/\/+$/, "");

  async function call(
    projectId: string, pathSuffix: string, method: "GET" | "POST", body?: Record<string, unknown>,
  ): Promise<unknown> {
    if (!f) throw new GenerationReturnClientError("fetch implementation required", {code: "NO_FETCH"});
    if (body !== undefined) assertBrowserSafePayload(body, "body");
    const url = `${prefix}/projects/${encodeProjectPath(projectId)}${pathSuffix}`;
    let resp: Awaited<ReturnType<typeof fetch>>;
    try {
      resp = await f(url, {
        method,
        headers: body !== undefined
          ? {"Content-Type": "application/json", Accept: "application/json"} : {Accept: "application/json"},
        body: body !== undefined ? JSON.stringify(body) : undefined,
        credentials: "same-origin",
      });
    } catch {
      throw new GenerationReturnClientError("无法连接工作台服务（网络不可用）", {
        code: "NETWORK_UNAVAILABLE", status: 0,
      });
    }
    let parsed: unknown = null;
    try {
      parsed = await resp.json();
    } catch {
      parsed = null;
    }
    if (!resp.ok) throw extractHttpError(parsed, resp.status);
    return parsed;
  }

  async function getDagHandoff(projectId: string, dagHandoffId: string): Promise<DagHandoffDetail> {
    checkLogicalId(dagHandoffId, "dagHandoffId");
    const raw = await call(projectId, `/dag-handoffs/${encodeURIComponent(dagHandoffId)}`, "GET");
    const d = parseDagHandoffDetail(raw);
    if (d.project_id !== projectId || d.handoff_id !== dagHandoffId) {
      throw new GenerationReturnClientError("06A handoff 响应与请求的项目/ID 不一致", {
        code: "DAG_HANDOFF_BINDING_MISMATCH", status: 409,
      });
    }
    return d;
  }

  async function getDagRun(projectId: string, runId: string): Promise<DagRunSummaryView> {
    checkLogicalId(runId, "runId");
    const raw = await call(projectId, `/runs/${encodeURIComponent(runId)}`, "GET");
    return parseDagRunSummary(raw, projectId);
  }

  async function previewDagHandoff(
    projectId: string, runId: string, taskId: string,
    input: {manifest_digest: string; mapping_revision?: number | string | null; payload?: Record<string, unknown>},
  ): Promise<DagHandoffPreviewView> {
    checkLogicalId(runId, "runId");
    checkLogicalId(taskId, "taskId");
    if (!HEX64_RE.test(input.manifest_digest)) {
      throw new GenerationReturnClientError("manifest_digest 必须为 64 位小写十六进制", {
        code: "INVALID_MANIFEST_DIGEST", status: 400,
      });
    }
    const body: Record<string, unknown> = {manifest_digest: input.manifest_digest};
    if (input.mapping_revision !== undefined) body.mapping_revision = input.mapping_revision;
    if (input.payload !== undefined) body.payload = input.payload;
    const raw = await call(projectId, `/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}/handoff/preview`,
      "POST", body);
    return parseDagHandoffPreview(raw, {projectId, runId, taskId, handoffId: rawHandoffId(raw)});
  }

  function rawHandoffId(raw: unknown): string {
    return raw && typeof raw === "object" && typeof (raw as Record<string, unknown>).handoff_id === "string"
      ? String((raw as Record<string, unknown>).handoff_id) : "";
  }

  async function acceptDagHandoff(
    projectId: string, runId: string, taskId: string,
    input: {
      preview_digest?: string; manifest_digest?: string;
      mapping_revision?: number | string | null; payload?: Record<string, unknown>; background?: boolean;
    },
  ): Promise<DagHandoffAcceptView> {
    checkLogicalId(runId, "runId");
    checkLogicalId(taskId, "taskId");
    const body: Record<string, unknown> = {background: input.background ?? false};
    if (input.preview_digest !== undefined) body.preview_digest = input.preview_digest;
    if (input.manifest_digest !== undefined) body.manifest_digest = input.manifest_digest;
    if (input.mapping_revision !== undefined) body.mapping_revision = input.mapping_revision;
    if (input.payload !== undefined) body.payload = input.payload;
    const raw = await call(projectId, `/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}/handoff/accept`,
      "POST", body);
    const obj = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
    const actualDagHid = typeof obj.handoff_id === "string" ? obj.handoff_id : "";
    return parseDagHandoffAccept(raw, {projectId, runId, dagHandoffId: actualDagHid});
  }

  async function getDatasetRevision(
    projectId: string, datasetId: string, revision: number,
  ): Promise<DatasetRevisionDetailView> {
    checkLogicalId(datasetId, "datasetId");
    if (!Number.isSafeInteger(revision) || revision < 1) {
      throw new GenerationReturnClientError("revision 必须为正整数", {code: "INVALID_REVISION"});
    }
    const raw = await call(projectId,
      `/datasets/${encodeURIComponent(datasetId)}?revision=${encodeURIComponent(String(revision))}`, "GET");
    return parseDatasetRevisionDetail(raw, {projectId, datasetId, revision});
  }

  async function previewDatasetFile(
    projectId: string, datasetId: string, fileId: string, revision: number, offset = 0, limit = 10,
  ): Promise<Record<string, unknown>> {
    checkLogicalId(datasetId, "datasetId");
    checkLogicalId(fileId, "fileId");
    const lim = Number.isSafeInteger(limit) && limit >= 1 && limit <= 50 ? limit : 10;
    const off = Number.isSafeInteger(offset) && offset >= 0 ? offset : 0;
    // Never pass `path` query param: API rejects file preview by path by contract.
    const raw = await call(projectId,
      `/datasets/${encodeURIComponent(datasetId)}/files/${encodeURIComponent(fileId)}`
      + `?revision=${encodeURIComponent(String(revision))}&offset=${off}&limit=${lim}`, "GET");
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new GenerationReturnClientError("文件预览响应不是对象", {code: "INVALID_FILE_PREVIEW"});
    }
    return raw as Record<string, unknown>;
  }

  async function verifyBinding(
    projectId: string,
    ids: {dagHandoffId: string; exchangeHandoffId: string; runId?: string; taskId?: string},
  ): Promise<{dagHandoff: DagHandoffDetail; exchangeDetail: HandoffDetail; contract: GenerationHandoffContract}> {
    checkLogicalId(ids.exchangeHandoffId, "exchangeHandoffId");
    let dagHandoff: DagHandoffDetail;
    try {
      dagHandoff = await getDagHandoff(projectId, ids.dagHandoffId);
    } catch (e) {
      throw toGenerationError(e, "DAG_HANDOFF_LOOKUP_FAILED");
    }
    if (ids.runId !== undefined && dagHandoff.run_id !== ids.runId) {
      throw new GenerationReturnClientError("06A handoff 不属于当前 run_id（错交接 ID）", {
        code: "DAG_HANDOFF_SCOPE_MISMATCH", status: 409,
      });
    }
    if (ids.taskId !== undefined && dagHandoff.task_id !== ids.taskId) {
      throw new GenerationReturnClientError("06A handoff 不属于当前 task_id（错交接 ID）", {
        code: "DAG_HANDOFF_SCOPE_MISMATCH", status: 409,
      });
    }
    let exchangeDetail: HandoffDetail;
    try {
      exchangeDetail = await exchange.getHandoff(projectId, ids.exchangeHandoffId);
    } catch (e) {
      throw toGenerationError(e, "EXCHANGE_HANDOFF_LOOKUP_FAILED");
    }
    const check = verifyExchangeBindingForDagHandoff(projectId, dagHandoff, exchangeDetail);
    if (!check.ok || !check.contract) {
      throw new GenerationReturnClientError(check.message, {
        code: check.code || "BINDING_MISMATCH",
        status: check.code === "CROSS_PROJECT_DENIED" ? 404 : 409,
      });
    }
    return {dagHandoff, exchangeDetail, contract: check.contract};
  }

  async function exportForDagHandoff(
    projectId: string, dagHandoff: DagHandoffDetail, opts?: {confirmed?: boolean},
  ): Promise<GenerationPromptExport> {
    if (opts?.confirmed !== true) {
      throw new GenerationReturnClientError("导出交接包前必须勾选显式确认（confirmed=true）", {
        code: "CONFIRMATION_REQUIRED", status: 400,
      });
    }
    if (dagHandoff.project_id !== projectId) {
      throw new GenerationReturnClientError("06A handoff 跨项目", {code: "CROSS_PROJECT_DENIED", status: 404});
    }
    const contract = parseGenerationHandoffContract(dagHandoff.cursor?.handoff_contract ?? null);
    try {
      const spec = await exchange.configurePrompt(projectId, {
        schema: contract.prompt_input.schema,
        direction: contract.prompt_input.direction,
        task_description: contract.prompt_input.task_description,
        constraints: contract.prompt_input.constraints,
        prompt_template: contract.prompt_input.prompt_template,
      });
      if (spec.digest !== contract.prompt_digest) {
        throw new GenerationReturnClientError("重算提示词 digest 与 06A 契约 prompt_digest 不一致", {
          code: "PROMPT_DIGEST_MISMATCH", status: 409,
        });
      }
      const ex = await exchange.exportHandoff(projectId, {
        prompt_spec: spec,
        confirmed: true,
        request_key: `exp-06e-${dagHandoff.handoff_id}`,
        name: `${GENERATION_BINDING_TAG_PREFIX}${dagHandoff.handoff_id}`,
      });
      if (ex.name !== `${GENERATION_BINDING_TAG_PREFIX}${dagHandoff.handoff_id}` || ex.prompt_digest !== contract.prompt_digest) {
        throw new GenerationReturnClientError("导出回执绑定标签或 prompt_digest 不匹配", {
          code: "EXCHANGE_HANDOFF_TASK_MISMATCH", status: 409,
        });
      }
      const rendered = renderConcretePrompt(spec.prompt_text, ex.handoff_id, ex.package_id);
      const promptBytesText = `${rendered}\n`;
      const sha = await sha256Hex(promptBytesText);
      const entry = ex.files.find(f => f.path === "PROMPT.md");
      if (!entry || entry.sha256 !== sha) {
        throw new GenerationReturnClientError("本地重建 PROMPT.md 的 SHA-256 与导出清单不符", {
          code: "PROMPT_RENDER_DRIFT", status: 409,
        });
      }
      // Verify the freshly exported 03B handoff passes the exact same binding guard.
      await verifyBinding(projectId, {
        dagHandoffId: dagHandoff.handoff_id, exchangeHandoffId: ex.handoff_id,
        runId: dagHandoff.run_id, taskId: dagHandoff.task_id,
      });
      return {
        projectId,
        exchangeHandoffId: ex.handoff_id,
        handoffId: ex.handoff_id,
        dagHandoffId: dagHandoff.handoff_id,
        exportResult: ex,
        promptSpec: spec,
        contract,
        promptText: promptBytesText,
        promptSha256: sha,
        promptSha256Verified: true,
        remoteSynced: ex.remote_synced,
        remoteSyncLabel: ex.remote_sync_label,
        remoteSyncState: ex.remote_sync_state,
        realDriveVerified: ex.remote_sync.real_drive_verified,
        trainingAuthorized: false,
      };
    } catch (e) {
      throw toGenerationError(e, "EXPORT_HANDOFF_FAILED");
    }
  }

  async function previewTaskReturn(
    projectId: string, ctx: GenerationTaskContext, input: PreviewTaskReturnInput,
  ): Promise<MappingDraft> {
    try {
      await verifyBinding(projectId, {
        dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: input.exchangeHandoffId,
        runId: ctx.runId, taskId: ctx.taskId,
      });
      const req: PreviewReturnInput = {handoff_id: input.exchangeHandoffId};
      if (input.returnDir !== undefined && input.returnDir !== null) req.return_dir = input.returnDir;
      if (input.source !== undefined && input.source !== null) {
        if (input.source.kind !== "rclone") {
          throw new GenerationReturnClientError("source.kind 必须为 rclone", {code: "INVALID_REMOTE_SOURCE"});
        }
        req.source = input.source;
      } else {
        if (!input.returnDir || !input.returnDir.trim()) {
          throw new GenerationReturnClientError("请选择或填写回传目录路径", {code: "RETURN_DIR_REQUIRED"});
        }
      }
      if (input.selection !== undefined) {
        for (const f of input.selection?.files ?? []) assertSafeRelativePath(f, "selection.files[]");
        req.selection = input.selection;
      }
      if (input.noteText !== undefined) req.note_text = input.noteText;
      if (input.readmePath !== undefined) {
        if (input.readmePath) assertSafeRelativePath(input.readmePath, "readmePath");
        req.readme_path = input.readmePath;
      }
      if (input.allowBadRows !== undefined) req.allow_bad_rows = input.allowBadRows;
      return await exchange.previewReturn(projectId, req);
    } catch (e) {
      throw toGenerationError(e, "PREVIEW_RETURN_FAILED");
    }
  }

  async function reviseTaskMapping(
    projectId: string, ctx: GenerationTaskContext, input: ReviseTaskMappingInput,
  ): Promise<MappingDraft> {
    try {
      await verifyBinding(projectId, {
        dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: input.exchangeHandoffId,
        runId: ctx.runId, taskId: ctx.taskId,
      });
      if (input.selection) {
        for (const f of input.selection.files) assertSafeRelativePath(f, "selection.files[]");
      }
      return await exchange.reviseMapping(projectId, input.exchangeHandoffId, {
        mapping: input.mapping,
        expected_revision: input.expectedRevision,
        selection: input.selection ?? null,
        allow_bad_rows: input.allowBadRows,
        request_key: `rev-06e-${input.exchangeHandoffId}-${input.expectedRevision + 1}`,
      });
    } catch (e) {
      throw toGenerationError(e, "REVISE_MAPPING_FAILED");
    }
  }

  async function acceptTaskReturn(
    projectId: string, ctx: GenerationTaskContext, input: AcceptTaskReturnInput,
  ): Promise<GenerationReturnOutcome> {
    if (input.confirmed !== true) {
      throw new GenerationReturnClientError("接收回传必须显式确认（confirmed=true）", {
        code: "CONFIRMATION_REQUIRED", status: 400,
      });
    }
    let acc: AcceptResult;
    let contract: GenerationHandoffContract;
    try {
      // 1) Verify live binding + scope (wrong dagHandoffId / run / task / handoff tag rejected here).
      const bound = await verifyBinding(projectId, {
        dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: input.exchangeHandoffId,
        runId: ctx.runId, taskId: ctx.taskId,
      });
      contract = bound.contract;
      // 2) Pure shared gate: current mapping_revision, exact active draft_id/draft_digest, TTL, verification.
      const gate = evaluateDraftAcceptanceGate({
        draft: input.draft,
        detail: bound.exchangeDetail,
        projectId,
        handoffId: input.exchangeHandoffId,
        nowEpoch: input.nowEpoch ?? Date.now() / 1000,
        draftTtlSeconds: contract.draft_ttl_seconds,
        draftId: input.draft.draft_id,
        draftDigest: input.draft.draft_digest,
        manifestDigest: input.draft.manifest_digest,
      });
      if (!gate.ok) {
        throw new GenerationReturnClientError(gate.message, {
          code: gate.code || "DRAFT_GATE_REJECTED", status: gate.statusCode,
          repairPrompt: gate.repairPrompt,
          details: {currentMappingRevision: gate.currentMappingRevision},
        });
      }
      // 3) 03B live directory-byte re-verification + DatasetRevision commit (idempotent request_key).
      const requestKey = input.requestKey
        ?? `06e-acc-${(await sha256Hex(input.draft.draft_digest)).slice(0, 40)}`;
      acc = await exchange.acceptReturn(projectId, input.exchangeHandoffId, {
        manifest_digest: input.draft.manifest_digest,
        mapping_revision: input.draft.mapping_revision,
        confirmed: true,
        request_key: requestKey,
        name: input.name,
        license: input.license,
      });
    } catch (e) {
      throw toGenerationError(e, "ACCEPT_RETURN_FAILED");
    }

    // Deterministic payload: IDENTICAL shape to Python GenerationReturnBridge.accept payload.
    const payload: Record<string, unknown> = {
      schema: "xmodel.r6.generation-return-task-output.v1",
      dataset_ref: acc.dataset_ref,
      dataset_id: acc.dataset_id,
      dataset_revision: acc.dataset_revision,
      acceptance_id: acc.acceptance_id,
      content_digest: acc.content_digest,
      rows: acc.dataset.rows,
      valid_rows: acc.dataset.valid_rows,
      bad_row_count: acc.dataset.bad_row_count,
      data_admission: acc.data_admission,
      role: "FIT",
      exchange_handoff_id: input.exchangeHandoffId,
      return_manifest_digest: input.draft.manifest_digest,
      mapping_revision: acc.mapping_revision,
      draft_digest: input.draft.draft_digest,
      generation_plan_digest: contract!.generation_plan_digest,
    };
    const manifestDigest = input.draft.manifest_digest;
    const mr = acc.mapping_revision;
    try {
      const prev = await previewDagHandoff(projectId, ctx.runId, ctx.taskId, {
        manifest_digest: manifestDigest, mapping_revision: mr, payload,
      });
      // Confirm 06A dag_handoff belongs to this task before committing (defense in depth).
      if (prev.handoff_id !== ctx.dagHandoffId) {
        throw new GenerationReturnClientError("06A 预览 handoff_id 与目标 dag_handoff_id 不一致", {
          code: "DAG_HANDOFF_ID_MISMATCH", status: 409,
        });
      }
      const dagAcc = await acceptDagHandoff(projectId, ctx.runId, ctx.taskId, {
        preview_digest: prev.preview_digest,
        manifest_digest: manifestDigest,
        mapping_revision: mr,
        payload,
        background: input.background ?? false,
      });
      if (dagAcc.handoff_id !== ctx.dagHandoffId) {
        throw new GenerationReturnClientError("06A 接收回执 handoff_id 与目标 dag_handoff_id 不一致", {
          code: "DAG_HANDOFF_ID_MISMATCH", status: 409,
        });
      }
      let datasetDetail: DatasetRevisionDetailView | null = null;
      try {
        datasetDetail = await getDatasetRevision(projectId, acc.dataset_id, acc.dataset_revision);
      } catch {
        datasetDetail = null;
      }
      const links = buildGenerationLinks({
        projectId, planId: input.planId ?? ctx.planId ?? null,
        runId: ctx.runId, taskId: ctx.taskId,
        dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: input.exchangeHandoffId,
        datasetId: acc.dataset_id, datasetRevision: acc.dataset_revision,
      });
      return {
        schema: GENERATION_RETURN_SCHEMA,
        path: "external",
        projectId,
        runId: ctx.runId,
        taskId: ctx.taskId,
        dagHandoffId: ctx.dagHandoffId,
        exchangeHandoffId: input.exchangeHandoffId,
        handoffId: input.exchangeHandoffId,
        datasetRef: acc.dataset_ref,
        datasetId: acc.dataset_id,
        datasetRevision: acc.dataset_revision,
        dataset: acc.dataset,
        acceptance: {
          acceptanceId: acc.acceptance_id, contentDigest: acc.content_digest,
          idempotentReplay: acc.idempotent_replay,
        },
        runState: dagAcc.state,
        handoffState: dagAcc.handoff_state,
        duplicate: dagAcc.duplicate,
        committed: dagAcc.committed && !dagAcc.duplicate,
        idempotentReplay: acc.idempotent_replay || dagAcc.duplicate,
        links,
        datasetDetail,
        remoteSynced: acc.remote_synced,
        remoteSyncLabel: acc.remote_sync_label,
        realDriveVerified: acc.remote_sync.real_drive_verified,
        dataAdmission: acc.data_admission,
        trainingAuthorized: false,
      };
    } catch (e) {
      // Note: 03B DatasetRevision may already have been committed above; surface exact code and do
      // NOT claim 06A run completed. Next retry with same draft replays 03B idempotently and 06A preview.
      const err = toGenerationError(e, "DAG_HANDOFF_COMMIT_FAILED");
      throw new GenerationReturnClientError(
        `${err.message}（03B DatasetRevision ${acc.dataset_id} r${acc.dataset_revision} 已生成，06A 任务回写未完成，可用相同草案重试续接）`,
        {code: err.code, status: err.status, details: err.details, repairPrompt: err.repairPrompt},
      );
    }
  }

  return {
    exchange,
    getDagHandoff,
    getDagRun,
    previewDagHandoff,
    acceptDagHandoff,
    getDatasetRevision,
    previewDatasetFile,
    verifyBinding,
    exportForDagHandoff,
    previewTaskReturn,
    reviseTaskMapping,
    acceptTaskReturn,
  };
}
