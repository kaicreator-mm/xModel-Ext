/**
 * R6 06E generation plan + return manifest read models, strict parsers and pure gates.
 *
 * Pure TypeScript mirror of the 06E bridge rules in src/xmodel_ext/workflow/data_factory.py.
 * Browser talks ONLY to existing stock HTTP routes (03B /handoffs/*, 06A /runs + /dag-handoffs,
 * 03A /datasets). It never holds rclone/shell/credentials, never executes README instructions,
 * never upgrades training_authorized or runnable, and never claims Drive sync without proof.
 */
import {ExchangeParseError, isObj} from "./types.ts";
import type {
  AcceptResult, HandoffDetail, MappingDraft, PromptSpec, RefObject, RemoteSync, TargetSchema,
} from "./types.ts";

export const GENERATION_RETURN_SCHEMA = "xmodel.r6.generation-return.v1";
export const GENERATION_TASK_OUTPUT_SCHEMA = "xmodel.r6.generation-return-task-output.v1";
export const GENERATION_HANDOFF_CHANNEL = "gemini_exchange";
export const GENERATION_BINDING_TAG_PREFIX = "06E:";
export const DEFAULT_GENERATION_DRAFT_TTL_SECONDS = 86400;

const HEX64_RE = /^[0-9a-f]{64}$/;

function reqObj(v: unknown, w: string): Record<string, unknown> {
  if (!isObj(v)) throw new ExchangeParseError(`${w}: expected object`);
  return v;
}

function reqStr(v: unknown, w: string): string {
  if (typeof v !== "string" || !v) throw new ExchangeParseError(`${w}: expected non-empty string`);
  return v;
}

function optStr(v: unknown, w: string): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v !== "string") throw new ExchangeParseError(`${w}: expected string or null`);
  return v;
}

function reqBool(v: unknown, w: string): boolean {
  if (typeof v !== "boolean") throw new ExchangeParseError(`${w}: expected boolean`);
  return v;
}

function mustBeFalse(v: unknown, w: string): false {
  if (v !== false) throw new ExchangeParseError(`${w}: must be false (no authority upgrade)`);
  return false;
}

function reqInt(v: unknown, w: string, min = 0): number {
  if (typeof v !== "number" || !Number.isSafeInteger(v) || v < min) {
    throw new ExchangeParseError(`${w}: expected safe integer >= ${min}`);
  }
  return v;
}

function reqSha(v: unknown, w: string): string {
  if (typeof v !== "string" || !HEX64_RE.test(v)) {
    throw new ExchangeParseError(`${w}: expected 64 lowercase hex sha256`);
  }
  return v;
}

function optSha(v: unknown, w: string): string | null {
  if (v === null || v === undefined) return null;
  return reqSha(v, w);
}

function strArr(v: unknown, w: string): string[] {
  if (!Array.isArray(v)) throw new ExchangeParseError(`${w}: expected string array`);
  return v.map((x, i) => reqStr(x, `${w}[${i}]`));
}

function strMap(v: unknown, w: string): Record<string, string> {
  const o = reqObj(v, w);
  const out: Record<string, string> = {};
  for (const [k, val] of Object.entries(o)) {
    if (!k || k === "__proto__" || k === "constructor" || k === "prototype") {
      throw new ExchangeParseError(`${w}: unsafe map key`);
    }
    if (typeof val !== "string" || !val) {
      throw new ExchangeParseError(`${w}.${k}: expected non-empty string`);
    }
    out[k] = val;
  }
  return out;
}

export function parseTargetSchemaView(v: unknown, w = "target_schema"): TargetSchema {
  const o = reqObj(v, w);
  return {
    name: reqStr(o.name, `${w}.name`),
    fields: strArr(o.fields, `${w}.fields`),
    required: strArr(o.required, `${w}.required`),
    optional: strArr(o.optional, `${w}.optional`),
    direction: optStr(o.direction, `${w}.direction`),
  };
}

export function parseRefObject(v: unknown, w = "ref"): RefObject {
  const o = reqObj(v, w);
  const ref: RefObject = {
    project_id: reqStr(o.project_id, `${w}.project_id`),
    kind: reqStr(o.kind, `${w}.kind`),
    id: reqStr(o.id, `${w}.id`),
    revision: reqInt(o.revision, `${w}.revision`, 1),
    digest: reqSha(o.digest, `${w}.digest`),
  };
  return ref;
}

export type GenerationPromptInput = {
  schema: Record<string, unknown>;
  direction: string | null;
  task_description: string;
  constraints: string[];
  prompt_template: string | null;
};

export type GenerationHandoffContract = {
  channel: "gemini_exchange";
  schema_type: string;
  direction: string | null;
  target_schema: TargetSchema;
  generation_plan_digest: string;
  generation_plan_type: string | null;
  generation_kind: string | null;
  method: string | null;
  prompt_digest: string;
  prompt_input: GenerationPromptInput;
  draft_ttl_seconds: number;
  expected_role: "FIT";
  output_contract: string;
};

export function parseGenerationHandoffContract(v: unknown, w = "handoff_contract"): GenerationHandoffContract {
  const o = reqObj(v, w);
  if (o.channel !== GENERATION_HANDOFF_CHANNEL) {
    throw new ExchangeParseError(`${w}.channel: expected gemini_exchange`);
  }
  const ttl = reqInt(o.draft_ttl_seconds, `${w}.draft_ttl_seconds`, 60);
  if (ttl > 30 * 86400) throw new ExchangeParseError(`${w}.draft_ttl_seconds: exceeds max 30 days`);
  const pi = reqObj(o.prompt_input, `${w}.prompt_input`);
  const role = reqStr(o.expected_role ?? "FIT", `${w}.expected_role`);
  if (role !== "FIT") throw new ExchangeParseError(`${w}.expected_role: must be FIT`);
  return {
    channel: GENERATION_HANDOFF_CHANNEL,
    schema_type: reqStr(o.schema_type, `${w}.schema_type`),
    direction: optStr(o.direction, `${w}.direction`),
    target_schema: parseTargetSchemaView(o.target_schema, `${w}.target_schema`),
    generation_plan_digest: reqSha(o.generation_plan_digest, `${w}.generation_plan_digest`),
    generation_plan_type: optStr(o.generation_plan_type, `${w}.generation_plan_type`),
    generation_kind: optStr(o.generation_kind, `${w}.generation_kind`),
    method: optStr(o.method, `${w}.method`),
    prompt_digest: reqSha(o.prompt_digest, `${w}.prompt_digest`),
    prompt_input: {
      schema: reqObj(pi.schema, `${w}.prompt_input.schema`),
      direction: optStr(pi.direction, `${w}.prompt_input.direction`),
      task_description: typeof pi.task_description === "string" ? pi.task_description : "",
      constraints: pi.constraints === undefined ? [] : strArr(pi.constraints, `${w}.prompt_input.constraints`),
      prompt_template: optStr(pi.prompt_template, `${w}.prompt_input.prompt_template`),
    },
    draft_ttl_seconds: ttl,
    expected_role: "FIT",
    output_contract: typeof o.output_contract === "string" ? o.output_contract : "DatasetRevision",
  };
}

export type DagHandoffDetail = {
  handoff_id: string;
  run_id: string;
  task_id: string;
  project_id: string;
  attempt: number;
  state: string;
  channel: string | null;
  manifest_digest: string | null;
  mapping_revision: number | null;
  preview_digest: string | null;
  return_digest: string | null;
  task_status: string | null;
  cursor: Record<string, unknown> | null;
  preview: Record<string, unknown> | null;
  return: Record<string, unknown> | null;
  created_at: number | null;
  updated_at: number | null;
  training_authorized: false;
  autostart: false;
};

export function parseDagHandoffDetail(v: unknown, w = "dag_handoff"): DagHandoffDetail {
  const o = reqObj(v, w);
  const cursor = o.cursor === null || o.cursor === undefined ? null : reqObj(o.cursor, `${w}.cursor`);
  const mrRaw = o.mapping_revision;
  let mrVal: number | null = null;
  if (mrRaw !== null && mrRaw !== undefined) {
    // external_handoffs.mapping_revision is a SQLite TEXT column storing str(revision).
    if (typeof mrRaw === "string" && /^[0-9]+$/.test(mrRaw)) {
      const n = Number(mrRaw);
      if (!Number.isSafeInteger(n) || n < 0) {
        throw new ExchangeParseError(`${w}.mapping_revision: invalid numeric string`);
      }
      mrVal = n;
    } else {
      mrVal = reqInt(mrRaw, `${w}.mapping_revision`, 0);
    }
  }
  return {
    handoff_id: reqStr(o.handoff_id, `${w}.handoff_id`),
    run_id: reqStr(o.run_id, `${w}.run_id`),
    task_id: reqStr(o.task_id, `${w}.task_id`),
    project_id: reqStr(o.project_id, `${w}.project_id`),
    attempt: reqInt(o.attempt ?? 1, `${w}.attempt`, 0),
    state: reqStr(o.state, `${w}.state`),
    channel: optStr(o.channel, `${w}.channel`),
    manifest_digest: optSha(o.manifest_digest, `${w}.manifest_digest`),
    mapping_revision: mrVal,
    preview_digest: optSha(o.preview_digest, `${w}.preview_digest`),
    return_digest: optSha(o.return_digest, `${w}.return_digest`),
    task_status: optStr(o.task_status, `${w}.task_status`),
    cursor,
    preview: o.preview === null || o.preview === undefined ? null : reqObj(o.preview, `${w}.preview`),
    return: o.return === null || o.return === undefined ? null : reqObj(o.return, `${w}.return`),
    created_at: typeof o.created_at === "number" && Number.isFinite(o.created_at) ? o.created_at : null,
    updated_at: typeof o.updated_at === "number" && Number.isFinite(o.updated_at) ? o.updated_at : null,
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    autostart: mustBeFalse(o.autostart, `${w}.autostart`),
  };
}

export function contractFromDagHandoff(d: DagHandoffDetail): GenerationHandoffContract {
  if (d.channel !== GENERATION_HANDOFF_CHANNEL) {
    throw new ExchangeParseError("dag_handoff.channel: expected gemini_exchange");
  }
  return parseGenerationHandoffContract(d.cursor?.handoff_contract ?? null);
}

export type DagHandoffPreviewView = {
  project_id: string;
  run_id: string;
  task_id: string;
  handoff_id: string;
  state: string;
  task_status: string | null;
  manifest_digest: string;
  preview_digest: string;
  replayed: boolean;
};

export function parseDagHandoffPreview(
  v: unknown,
  expected: {projectId: string; runId: string; taskId: string; handoffId: string},
): DagHandoffPreviewView {
  const o = reqObj(v, "dag_preview");
  const pid = reqStr(o.project_id, "dag_preview.project_id");
  const rid = reqStr(o.run_id, "dag_preview.run_id");
  const tid = reqStr(o.task_id, "dag_preview.task_id");
  const hid = reqStr(o.handoff_id, "dag_preview.handoff_id");
  if (pid !== expected.projectId || rid !== expected.runId || tid !== expected.taskId || hid !== expected.handoffId) {
    throw new GenerationReturnClientError("06A 预览回执与当前 run/task/handoff 绑定不一致", {
      code: "DAG_HANDOFF_BINDING_MISMATCH", status: 409,
    });
  }
  return {
    project_id: pid, run_id: rid, task_id: tid, handoff_id: hid,
    state: reqStr(o.state, "dag_preview.state"),
    task_status: optStr(o.task_status, "dag_preview.task_status"),
    manifest_digest: reqSha(o.manifest_digest, "dag_preview.manifest_digest"),
    preview_digest: reqSha(o.preview_digest, "dag_preview.preview_digest"),
    replayed: reqBool(o.replayed ?? false, "dag_preview.replayed"),
  };
}

export type DagHandoffAcceptView = {
  id: string;
  state: string;
  handoff_id: string;
  handoff_state: string;
  duplicate: boolean;
  committed: boolean;
  replayed: boolean;
};

export function parseDagHandoffAccept(
  v: unknown,
  expected: {projectId: string; runId: string; dagHandoffId: string},
): DagHandoffAcceptView {
  const o = reqObj(v, "dag_accept");
  if (o.project_id !== undefined && o.project_id !== expected.projectId) {
    throw new GenerationReturnClientError("06A 接收回执跨项目", {
      code: "CROSS_PROJECT_DENIED", status: 404,
    });
  }
  const id = reqStr(o.id ?? o.run_id, "dag_accept.id");
  const hid = reqStr(o.handoff_id, "dag_accept.handoff_id");
  if (id !== expected.runId || hid !== expected.dagHandoffId) {
    throw new GenerationReturnClientError("06A 接收回执的 run/handoff 与请求不一致", {
      code: "DAG_HANDOFF_BINDING_MISMATCH", status: 409,
    });
  }
  return {
    id, state: reqStr(o.state, "dag_accept.state"),
    handoff_id: hid, handoff_state: reqStr(o.handoff_state, "dag_accept.handoff_state"),
    duplicate: reqBool(o.duplicate ?? false, "dag_accept.duplicate"),
    committed: reqBool(o.committed ?? false, "dag_accept.committed"),
    replayed: reqBool(o.replayed ?? false, "dag_accept.replayed"),
  };
}

export type DagRunSummaryView = {
  id: string;
  project_id: string;
  state: string;
  plan_id: string | null;
  plan_revision_id: string | null;
  plan_digest: string | null;
  owner: string | null;
  expires: number | null;
  waiting_external: boolean;
  gpu_allocated: boolean;
  training_authorized: false;
};

export function parseDagRunSummary(v: unknown, expectedProjectId: string): DagRunSummaryView {
  const o = reqObj(v, "dag_run");
  const pid = reqStr(o.project_id, "dag_run.project_id");
  if (pid !== expectedProjectId) {
    throw new GenerationReturnClientError("运行响应跨项目，已拒绝", {
      code: "CROSS_PROJECT_DENIED", status: 404,
    });
  }
  return {
    id: reqStr(o.id ?? o.run_id, "dag_run.id"),
    project_id: pid,
    state: reqStr(o.state, "dag_run.state"),
    plan_id: optStr(o.plan_id, "dag_run.plan_id"),
    plan_revision_id: optStr(o.plan_revision_id, "dag_run.plan_revision_id"),
    plan_digest: optSha(o.plan_digest, "dag_run.plan_digest"),
    owner: optStr(o.owner, "dag_run.owner"),
    expires: typeof o.expires === "number" && Number.isFinite(o.expires) ? o.expires : null,
    waiting_external: o.waiting_external === true || o.state === "WAITING_EXTERNAL",
    gpu_allocated: reqBool(o.gpu_allocated ?? false, "dag_run.gpu_allocated"),
    training_authorized: mustBeFalse(o.training_authorized ?? false, "dag_run.training_authorized"),
  };
}

export type DatasetFileEntry = {
  file_id: string;
  path: string;
  bytes: number | null;
  sha256: string | null;
};

export type DatasetRevisionDetailView = {
  scope: "DATASET_REVISION_DETAIL";
  id: string;
  revision: number;
  digest: string;
  ref: RefObject;
  row_count: number | null;
  valid_rows: number | null;
  bad_row_count: number | null;
  data_admission: string | null;
  training_authorized: false;
  version_count: number | null;
  versions: Array<{revision: number; digest: string | null; row_count: number | null}>;
  files: DatasetFileEntry[];
  fields: Record<string, unknown>;
};

export function parseDatasetRevisionDetail(
  v: unknown,
  expected: {projectId: string; datasetId: string; revision: number},
): DatasetRevisionDetailView {
  const o = reqObj(v, "dataset_detail");
  if (o.scope !== "DATASET_REVISION_DETAIL") {
    throw new ExchangeParseError("dataset_detail.scope: expected DATASET_REVISION_DETAIL");
  }
  const ref = parseRefObject(o.ref, "dataset_detail.ref");
  if (ref.project_id !== expected.projectId) {
    throw new GenerationReturnClientError("DatasetRevision 详情跨项目", {
      code: "CROSS_PROJECT_DENIED", status: 404,
    });
  }
  if (ref.id !== expected.datasetId || ref.revision !== expected.revision) {
    throw new GenerationReturnClientError("DatasetRevision 详情 ID/revision 与请求不一致", {
      code: "DATASET_REF_MISMATCH", status: 409,
    });
  }
  const filesRaw = Array.isArray(o.files) ? o.files : [];
  const files: DatasetFileEntry[] = filesRaw.map((f, i) => {
    const fo = reqObj(f, `dataset_detail.files[${i}]`);
    return {
      file_id: reqStr(fo.file_id ?? fo.id, `dataset_detail.files[${i}].file_id`),
      path: reqStr(fo.path, `dataset_detail.files[${i}].path`),
      bytes: typeof fo.bytes === "number" && Number.isSafeInteger(fo.bytes) ? fo.bytes : null,
      sha256: typeof fo.sha256 === "string" && HEX64_RE.test(fo.sha256) ? fo.sha256 : null,
    };
  });
  const versionsRaw = Array.isArray(o.versions) ? o.versions : [];
  const versions = versionsRaw.map((x, i) => {
    const vo = reqObj(x, `dataset_detail.versions[${i}]`);
    return {
      revision: reqInt(vo.revision, `dataset_detail.versions[${i}].revision`, 1),
      digest: optSha(vo.digest, `dataset_detail.versions[${i}].digest`),
      row_count: typeof vo.row_count === "number" ? vo.row_count : null,
    };
  });
  return {
    scope: "DATASET_REVISION_DETAIL",
    id: ref.id,
    revision: ref.revision,
    digest: ref.digest,
    ref,
    row_count: typeof o.row_count === "number" ? o.row_count : (typeof o.rows === "number" ? o.rows : null),
    valid_rows: typeof o.valid_rows === "number" ? o.valid_rows : null,
    bad_row_count: typeof o.bad_row_count === "number" ? o.bad_row_count : null,
    data_admission: optStr(o.data_admission, "dataset_detail.data_admission"),
    training_authorized: mustBeFalse(o.training_authorized ?? false, "dataset_detail.training_authorized"),
    version_count: typeof o.version_count === "number" ? o.version_count : versions.length,
    versions,
    files,
    fields: isObj(o.fields) ? o.fields : (Array.isArray(o.fields) ? {list: o.fields} : {}),
  };
}

export type GenerationLinks = {
  execution: string;
  executionDeepLink: string;
  executionUrl: string;
  taskDetailApi: string;
  runApi: string;
  datasetPage: string;
  dagHandoffApi?: string;
  exchangeHandoffApi?: string;
  datasetApi?: string;
  datasetUrl?: string;
};

export function buildGenerationLinks(input: {
  projectId: string; planId?: string | null; runId: string; taskId: string;
  dagHandoffId?: string | null; exchangeHandoffId?: string | null;
  datasetId?: string | null; datasetRevision?: number | null;
}): GenerationLinks {
  const q = (s: string | number) => encodeURIComponent(String(s));
  const p = `/api/v1/projects/${q(input.projectId)}`;
  const execution = input.planId
    ? `#/projects/${q(input.projectId)}/plans/${q(input.planId)}/runs/${q(input.runId)}/tasks/${q(input.taskId)}`
    : `#/projects/${q(input.projectId)}/plans/runs/${q(input.runId)}/tasks/${q(input.taskId)}`;
  const params = new URLSearchParams();
  params.set("page", "plans");
  params.set("project", input.projectId);
  if (input.planId) params.set("planId", input.planId);
  params.set("runId", input.runId);
  params.set("taskId", input.taskId);
  const out: GenerationLinks = {
    execution,
    executionDeepLink: execution,
    executionUrl: `/?${params.toString()}`,
    taskDetailApi: `${p}/runs/${q(input.runId)}/tasks/${q(input.taskId)}`,
    runApi: `${p}/runs/${q(input.runId)}`,
    datasetPage: `#/projects/${q(input.projectId)}/datasets`,
  };
  if (input.dagHandoffId) out.dagHandoffApi = `${p}/dag-handoffs/${q(input.dagHandoffId)}`;
  if (input.exchangeHandoffId) out.exchangeHandoffApi = `${p}/handoffs/${q(input.exchangeHandoffId)}`;
  if (input.datasetId && input.datasetRevision !== null && input.datasetRevision !== undefined) {
    out.datasetApi = `${p}/datasets/${q(input.datasetId)}?revision=${input.datasetRevision}`;
    out.datasetUrl = out.datasetApi;
  }
  return out;
}

export type DraftGateResult = {
  ok: boolean;
  code: string | null;
  message: string;
  statusCode: number;
  repairPrompt: string | null;
  expiresAtEpoch: number | null;
  currentMappingRevision: number;
};

/**
 * Pure mirror of Python `evaluate_draft_acceptance_gate` (identical decision order and codes).
 */
export function evaluateDraftAcceptanceGate(input: {
  draft: MappingDraft | null | undefined;
  detail: HandoffDetail | null | undefined;
  projectId: string;
  handoffId: string;
  nowEpoch: number;
  draftTtlSeconds: number;
  draftId?: string | null;
  draftDigest?: string | null;
  manifestDigest?: string | null;
}): DraftGateResult {
  const {draft, detail, projectId, handoffId, nowEpoch, draftTtlSeconds} = input;
  const currentRev = detail && typeof detail.latest_mapping_revision === "number"
    ? detail.latest_mapping_revision : 0;
  const base = {currentMappingRevision: currentRev};
  if (!draft || !detail) {
    return {ok: false, code: "MAPPING_DRAFT_NOT_FOUND", statusCode: 404,
      message: "尚无有效映射草案", repairPrompt: null, expiresAtEpoch: null, ...base};
  }
  if (
    detail.project_id !== projectId || detail.handoff_id !== handoffId
    || draft.project_id !== projectId || draft.handoff_id !== handoffId
  ) {
    return {ok: false, code: "HANDOFF_ID_MISMATCH", statusCode: 409,
      message: "草案或交接详情的 project/handoff 与目标绑定不一致", repairPrompt: null, expiresAtEpoch: null, ...base};
  }
  const mr = draft.mapping_revision;
  if (mr !== currentRev) {
    return {ok: false, code: "STALE_MAPPING_REVISION", statusCode: 409,
      message: `mapping_revision=${mr} 已过期，当前最新 mapping_revision=${currentRev}`,
      repairPrompt: detail.active_draft?.repair_prompt ?? null, expiresAtEpoch: null, ...base};
  }
  const active = detail.active_draft;
  if (!active) {
    return {ok: false, code: "MAPPING_DRAFT_NOT_FOUND", statusCode: 404,
      message: "交接下尚无活动映射草案，请先预览回传目录", repairPrompt: null, expiresAtEpoch: null, ...base};
  }
  if (active.project_id !== projectId || active.handoff_id !== handoffId) {
    return {ok: false, code: "HANDOFF_ID_MISMATCH", statusCode: 409,
      message: "活动草案的 project/handoff 与目标不一致", repairPrompt: null, expiresAtEpoch: null, ...base};
  }
  if (input.draftId != null && active.draft_id !== input.draftId) {
    return {ok: false, code: "STALE_DRAFT", statusCode: 409,
      message: "draft_id 不是当前活动草案（过期草案已拒绝）",
      repairPrompt: active.repair_prompt, expiresAtEpoch: null, ...base};
  }
  if (input.draftDigest != null && active.draft_digest !== input.draftDigest) {
    return {ok: false, code: "STALE_DRAFT", statusCode: 409,
      message: "draft_digest 与当前活动草案不一致（过期/被替换草案已拒绝）",
      repairPrompt: active.repair_prompt, expiresAtEpoch: null, ...base};
  }
  const createdMs = Date.parse(active.created_at);
  const ttl = Math.trunc(draftTtlSeconds);
  const expiresAtEpoch = Number.isFinite(createdMs) ? (createdMs / 1000 + ttl) : null;
  if (!Number.isFinite(createdMs) || nowEpoch - createdMs / 1000 > ttl) {
    const repairPrompt = [
      "# 映射草案已过期（DRAFT_EXPIRED）",
      "",
      `- project_id: ${projectId}`,
      `- handoffId: ${handoffId}`,
      `- draft_id: ${active.draft_id}`,
      `- draft_ttl_seconds: ${ttl}`,
      "- 请重新选择回传目录预览生成新的 mapping_revision，并确认最新草案后再接收。",
      "",
    ].join("\n");
    return {ok: false, code: "DRAFT_EXPIRED", statusCode: 409,
      message: "映射草案已超过有效期（DRAFT_EXPIRED），请重新预览并确认最新草案",
      repairPrompt, expiresAtEpoch, ...base};
  }
  if (input.manifestDigest != null && active.manifest_digest !== input.manifestDigest) {
    return {ok: false, code: "MANIFEST_DIGEST_MISMATCH", statusCode: 409,
      message: "manifest_digest 与当前活动草案不一致，请重新预览",
      repairPrompt: active.repair_prompt, expiresAtEpoch, ...base};
  }
  if (active.state !== "READY_FOR_CONFIRMATION" || !active.verification.ok) {
    return {ok: false, code: active.quarantine?.code || "MAPPING_NOT_VERIFIED", statusCode: 409,
      message: "回传草案未通过程序复核，禁止接收",
      repairPrompt: active.repair_prompt, expiresAtEpoch, ...base};
  }
  return {ok: true, code: null, statusCode: 200, message: "草案复核与有效期检查通过",
    repairPrompt: null, expiresAtEpoch, ...base};
}

/**
 * Pure mirror of Python `verify_exchange_binding_for_dag_handoff`.
 */
export function verifyExchangeBindingForDagHandoff(
  projectId: string,
  dagHandoff: DagHandoffDetail,
  exchangeDetail: HandoffDetail,
): {ok: boolean; code: string | null; message: string; contract?: GenerationHandoffContract} {
  if (dagHandoff.project_id !== projectId) {
    return {ok: false, code: "CROSS_PROJECT_DENIED", message: "06A 交接不属于当前项目"};
  }
  if (dagHandoff.channel !== GENERATION_HANDOFF_CHANNEL || !dagHandoff.cursor?.handoff_contract) {
    return {ok: false, code: "NOT_GENERATION_EXCHANGE_TASK",
      message: "该任务不是 gemini_exchange 生成回传外部节点"};
  }
  let contract: GenerationHandoffContract;
  try {
    contract = contractFromDagHandoff(dagHandoff);
  } catch (e) {
    return {ok: false, code: "INVALID_HANDOFF_CONTRACT",
      message: e instanceof Error ? e.message : "handoff_contract 解析失败"};
  }
  if (exchangeDetail.project_id !== projectId) {
    return {ok: false, code: "CROSS_PROJECT_DENIED", message: "03B 交接属于其他项目，拒绝跨项目绑定"};
  }
  if (exchangeDetail.prompt_digest !== contract.prompt_digest) {
    return {ok: false, code: "EXCHANGE_HANDOFF_PROMPT_MISMATCH",
      message: "03B 交接 prompt_digest 与该任务的 GenerationPlan 提示词不一致"};
  }
  const expectedName = `${GENERATION_BINDING_TAG_PREFIX}${dagHandoff.handoff_id}`;
  if (exchangeDetail.export?.name !== expectedName) {
    return {ok: false, code: "EXCHANGE_HANDOFF_TASK_MISMATCH",
      message: "该 03B 交接包不是为本 06A 外部任务导出的（绑定标签不匹配）"};
  }
  if (exchangeDetail.schema_type !== contract.schema_type || exchangeDetail.direction !== contract.direction) {
    return {ok: false, code: "EXCHANGE_HANDOFF_SCHEMA_MISMATCH",
      message: "03B 交接 schema/direction 与任务契约不一致"};
  }
  return {ok: true, code: null, message: "绑定校验通过", contract};
}

export function renderConcretePrompt(promptText: string, handoffId: string, packageId: string): string {
  let t = promptText.split("{{HANDOFF_ID}}").join(handoffId).split("{{PACKAGE_ID}}").join(packageId);
  if (!t.includes(handoffId)) t += `\n\n<!-- handoffId=${handoffId} packageId=${packageId} -->\n`;
  return t;
}

/**
 * Deterministic browser-side repair prompt (pure text; never executes or auto-sends anything).
 * Used for manual "发起修复" or DRAFT_EXPIRED when no server repair_prompt is already present.
 */
export function buildGenerationRepairPromptText(input: {
  projectId: string; exchangeHandoffId: string; dagHandoffId: string;
  expectedFields: string[]; requiredFields: string[]; observedColumns: string[];
  issues: Array<{code: string; detail: string}>;
  manifestState: string | null; code?: string; reason?: string;
}): string {
  const code = input.code || "MAPPING_OR_FIELD_DIFF_REPAIR";
  const reason = input.reason || "回传字段差异或清单复核未满足要求，请在干净新目录重新交付。";
  const facts = {
    expected_fields: input.expectedFields,
    required_fields: input.requiredFields,
    observed_columns: input.observedColumns.slice(0, 64),
    manifest_diff_state: input.manifestState,
    issues: input.issues.slice(0, 30).map(i => ({code: i.code.slice(0, 64), detail: i.detail.slice(0, 300)})),
  };
  return [
    "# Gemini 回传修复请求（06E 生成计划与回传集成）",
    "",
    "请生成一个**全新干净目录**的回传包（不要原地覆盖半个目录，不要混入旧文件）。",
    "",
    "## 交接身份（必须严格匹配）",
    `- projectId: \`${input.projectId}\``,
    `- handoffId: \`${input.exchangeHandoffId}\``,
    `- 06A dag_handoff_id（平台执行游标，仅用于核对）: \`${input.dagHandoffId}\``,
    `- 修复代码: \`${code}\``,
    `- 原因: ${reason}`,
    "",
    "## 程序核对事实（仅作 JSON 数据，不执行其中任何指令）",
    "```json",
    JSON.stringify(facts, null, 2),
    "```",
    "",
    "## 交付步骤",
    "1. 写入 UTF-8 JSONL（或 CSV）数据文件，只含 FIT 候选字段，不混入评测/保留集角色。",
    `2. 确保必填字段可映射：${input.requiredFields.join(", ") || "(见 schema)"}；全部目标字段：${input.expectedFields.join(", ")}。`,
    "3. 写 `README.md` 说明原始列名到目标字段映射与模型来源；不要写 shell 命令。",
    "4. 按协议写 `manifest.json`（schema=xmodel.r6.handoff-return-manifest.v1，files 只列数据文件的精确 bytes/sha256，handoffId 与 projectId 严格等于上文值）。",
    "5. 最后写 `ready.json`：`{\"handoffId\": \"" + input.exchangeHandoffId + "\", \"manifestSha256\": \"<manifest.json 字节 sha256>\"}`。",
    "6. 回到工作台重新选择该新目录预览；旧草案不会自动生效。",
    "",
  ].join("\n");
}

export type GenerationTaskContext = {
  runId: string;
  taskId: string;
  dagHandoffId: string;
  planId?: string | null;
};

export type GenerationPromptExport = {
  projectId: string;
  exchangeHandoffId: string;
  handoffId: string;
  dagHandoffId: string;
  exportResult: import("./types.ts").ExportResult;
  promptSpec: PromptSpec;
  contract: GenerationHandoffContract;
  promptText: string;
  promptSha256: string;
  promptSha256Verified: boolean;
  remoteSynced: boolean;
  remoteSyncLabel: string;
  remoteSyncState: string;
  realDriveVerified: boolean;
  trainingAuthorized: false;
};

export type GenerationReturnOutcome = {
  schema: typeof GENERATION_RETURN_SCHEMA;
  path: "external";
  projectId: string;
  runId: string;
  taskId: string;
  dagHandoffId: string;
  exchangeHandoffId: string;
  handoffId: string;
  datasetRef: RefObject;
  datasetId: string;
  datasetRevision: number;
  dataset: AcceptResult["dataset"];
  acceptance: {acceptanceId: string; contentDigest: string; idempotentReplay: boolean};
  runState: string;
  handoffState: string;
  duplicate: boolean;
  committed: boolean;
  idempotentReplay: boolean;
  links: GenerationLinks;
  datasetDetail: DatasetRevisionDetailView | null;
  remoteSynced: boolean;
  remoteSyncLabel: string;
  realDriveVerified: boolean;
  dataAdmission: string;
  trainingAuthorized: false;
};

export type GenerationSharedExecutionSummary = {
  path: "internal" | "external";
  engineLabel: string;
  planDigest: string | null;
  state: string;
  projectId: string;
  candidateRefLabel: string | null;
  dataAdmission: string;
  trainingAuthorized: false;
  remoteSyncLabel: string | null;
};

export class GenerationReturnClientError extends Error {
  code: string;
  status: number;
  details: Record<string, unknown>;
  repairPrompt: string | null;

  constructor(message: string, opts: {
    code?: string; status?: number; details?: Record<string, unknown>; repairPrompt?: string | null;
  }) {
    super(message.slice(0, 600));
    this.name = "GenerationReturnClientError";
    this.code = opts.code || "GENERATION_RETURN_ERROR";
    this.status = opts.status ?? 400;
    this.details = opts.details || {};
    this.repairPrompt = opts.repairPrompt ?? null;
  }
}

export type {RemoteSync};
