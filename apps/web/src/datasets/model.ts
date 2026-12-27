/**
 * R6 03A strict parsers and pure derived views (no React, no fetch).
 *
 * Parsing rules:
 *  - schema / scope / project_id / id / revision / digest are cross-checked; a
 *    cross-project or mismatched payload is rejected instead of rendered;
 *  - `training_authorized` and `download_authorized` must be exactly false — a
 *    payload claiming otherwise is rejected so the page can never show a
 *    dataset as admitted;
 *  - optional facts that the server did not provide stay `null` and render as
 *    UNKNOWN; they are never defaulted to 0 / "none" (未知不补零).
 */
import {
  parseAcquisitionOptions,
  parseRemoteStatus,
  lenientStringList,
} from "../acquisition/parse.ts";
import {
  DATASET_DETAIL_SCOPE,
  DATASET_FILE_SCOPE,
  DATASET_LIST_SCOPE,
  DATASET_PREVIEW_SCHEMA,
  DATASET_REVISION_RECORD_TYPE,
  DATASET_REVISION_SCHEMA,
} from "./types.ts";
import type {
  BadRowRef,
  DatasetDetail,
  DatasetDistribution,
  DatasetFilePreview,
  DatasetFileRef,
  DatasetFileRow,
  DatasetList,
  DatasetPreview,
  DatasetPreviewFile,
  DatasetRevision,
  DatasetUsageRow,
  DatasetVersionRow,
  FieldStat,
  LengthStat,
} from "./types.ts";

export class DatasetParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DatasetParseError";
  }
}

const HEX64 = /^[0-9a-f]{64}$/;
export const DATASET_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
export const DATASET_FILE_ID_RE = /^f[0-9a-f]{24}$/;
const FORMATS = new Set(["jsonl", "csv", "parquet", "txt", "json"]);

function isObj(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
function fail(message: string): never {
  throw new DatasetParseError(message);
}
function obj(value: unknown, field: string): Record<string, unknown> {
  if (!isObj(value)) fail(`数据响应缺少对象字段 ${field}`);
  return value;
}
function str(value: unknown, field: string): string {
  if (typeof value !== "string") fail(`数据响应缺少字符串字段 ${field}`);
  return value;
}
function optStr(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}
function int(value: unknown, field: string, min = 0): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < min) {
    fail(`数据响应字段 ${field} 必须是 ≥ ${min} 的整数`);
  }
  return value;
}
function optInt(value: unknown, min = 0): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= min ? value : null;
}
function bool(value: unknown, field: string): boolean {
  if (typeof value !== "boolean") fail(`数据响应字段 ${field} 必须是布尔值`);
  return value;
}
function list(value: unknown, field: string): unknown[] {
  if (!Array.isArray(value)) fail(`数据响应缺少数组字段 ${field}`);
  return value;
}
function strList(value: unknown, field: string): string[] {
  return list(value, field).map(item => str(item, field));
}
function hex64(value: unknown, field: string): string {
  const text = str(value, field);
  if (!HEX64.test(text)) fail(`数据响应字段 ${field} 必须是 64 位十六进制摘要`);
  return text;
}
function mustBeFalse(value: unknown, field: string): false {
  if (value !== false) fail(`数据响应字段 ${field} 必须为 false（数据集页面不展示准入状态）`);
  return false;
}
function countMap(value: unknown): Record<string, number> {
  if (value === undefined || value === null) return {};
  const out: Record<string, number> = {};
  for (const [key, raw] of Object.entries(obj(value, "count map"))) out[key] = int(raw, key);
  return out;
}

// ---------------------------------------------------------------------------
// Field / distribution parsing
// ---------------------------------------------------------------------------

export function parseFieldStat(raw: unknown): FieldStat {
  const item = obj(raw, "fields[]");
  const types: Record<string, number> = {};
  const rawTypes = item.types === undefined ? {} : obj(item.types, "fields[].types");
  for (const [key, value] of Object.entries(rawTypes)) types[key] = int(value, "fields[].types");
  return {
    name: str(item.name, "fields[].name"),
    present: int(item.present, "fields[].present"),
    stringValues: int(item.string_values, "fields[].string_values"),
    types,
  };
}

function parseLengthStat(raw: unknown, key: string): LengthStat {
  const item = obj(raw, `lengths.${key}`);
  const buckets = item.buckets === undefined ? {} : obj(item.buckets, `lengths.${key}.buckets`);
  return {
    count: int(item.count, `lengths.${key}.count`),
    min: int(item.min, `lengths.${key}.min`),
    max: int(item.max, `lengths.${key}.max`),
    // A missing mean stays null (rendered UNKNOWN) instead of being defaulted to 0.
    mean: typeof item.mean === "number" && Number.isFinite(item.mean) ? item.mean : null,
    buckets: {
      lt64: int(buckets.lt_64 ?? 0, "lt_64"),
      b64_255: int(buckets["64_255"] ?? 0, "64_255"),
      b256_1023: int(buckets["256_1023"] ?? 0, "256_1023"),
      gte1024: int(buckets.gte_1024 ?? 0, "gte_1024"),
    },
  };
}

export function parseDistribution(raw: unknown): DatasetDistribution | null {
  if (raw === undefined || raw === null) return null;
  const item = obj(raw, "distribution");
  const lengths: Record<string, LengthStat> = {};
  const rawLengths = item.lengths === undefined ? {} : obj(item.lengths, "distribution.lengths");
  for (const [key, value] of Object.entries(rawLengths)) lengths[key] = parseLengthStat(value, key);
  const categorical: Record<string, Record<string, number>> = {};
  const rawCategorical = item.categorical === undefined ? {} : obj(item.categorical, "distribution.categorical");
  for (const [key, value] of Object.entries(rawCategorical)) categorical[key] = countMap(value);
  return {
    rows: int(item.rows, "distribution.rows"),
    validRows: int(item.valid_rows, "distribution.valid_rows"),
    badRows: int(item.bad_rows, "distribution.bad_rows"),
    skippedBlankLines: int(item.skipped_blank_lines ?? 0, "distribution.skipped_blank_lines"),
    lengths,
    categorical,
    directions: countMap(item.directions),
    roles: countMap(item.roles),
    origins: countMap(item.origins),
  };
}

function parseBadRows(raw: unknown): BadRowRef[] {
  return list(raw, "bad_rows").map(item => {
    const row = obj(item, "bad_rows[]");
    return {
      fileId: str(row.file_id, "bad_rows[].file_id"),
      index: int(row.index, "bad_rows[].index"),
      lineNumber: int(row.line_number ?? row.line, "bad_rows[].line_number", 1),
      path: str(row.path ?? row.name, "bad_rows[].path"),
      reason: optStr(row.reason),
    };
  });
}

// ---------------------------------------------------------------------------
// Shared facts present on both preview and revision snapshots
// ---------------------------------------------------------------------------

type SharedFacts = Pick<DatasetRevision,
  "fields" | "distribution" | "badRows" | "generationModels" | "prompts" | "promptVersion" | "warnings" |
  "license" | "licenseSource" | "description" | "prompt" | "metadata" | "qualityState" | "sourceKind" |
  "sourceLocator" | "sourceRevision" | "totalBytes" | "rowCount" | "validRowCount" | "badRowCount" |
  "trainable" | "trainingEligible" | "trainingBlockers" | "dataAdmission" | "usable">;

function parseSharedFacts(item: Record<string, unknown>): SharedFacts {
  const source = item.source === undefined || item.source === null ? {} : obj(item.source, "source");
  return {
    fields: list(item.fields ?? [], "fields").map(parseFieldStat),
    distribution: parseDistribution(item.distribution ?? item.distributions),
    badRows: parseBadRows(item.bad_rows ?? []),
    generationModels: item.generation_models === undefined || item.generation_models === null
      ? null : obj(item.generation_models, "generation_models"),
    prompts: list(item.prompts ?? [], "prompts"),
    promptVersion: optStr(item.prompt_version),
    warnings: strList(item.warnings ?? [], "warnings"),
    license: optStr(item.license),
    licenseSource: optStr(item.license_source),
    description: optStr(item.description),
    prompt: optStr(item.prompt),
    metadata: item.metadata === undefined || item.metadata === null ? null : obj(item.metadata, "metadata"),
    qualityState: item.quality === undefined || item.quality === null
      ? null : optStr(obj(item.quality, "quality").state),
    sourceKind: optStr(source.kind),
    sourceLocator: optStr(source.locator),
    sourceRevision: optStr(source.revision),
    totalBytes: optInt(item.total_bytes),
    rowCount: optInt(item.row_count ?? item.rows),
    validRowCount: optInt(item.valid_row_count ?? item.valid_rows),
    badRowCount: int(item.bad_row_count ?? 0, "bad_row_count"),
    trainable: bool(item.trainable, "trainable"),
    trainingEligible: bool(item.training_eligible, "training_eligible"),
    trainingBlockers: strList(item.training_blockers ?? [], "training_blockers"),
    dataAdmission: str(item.data_admission, "data_admission"),
    usable: bool(item.usable, "usable"),
  };
}

// ---------------------------------------------------------------------------
// File references
// ---------------------------------------------------------------------------

function parsePreviewFile(raw: unknown): DatasetPreviewFile {
  const item = obj(raw, "files[]");
  return {
    fileId: str(item.file_id ?? item.id, "files[].file_id"),
    name: str(item.path ?? item.name, "files[].path"),
    format: str(item.format, "files[].format"),
    bytes: optInt(item.bytes),
    sha256: typeof item.sha256 === "string" && HEX64.test(item.sha256) ? item.sha256 : null,
    rowCount: optInt(item.row_count ?? item.rows),
    validRows: optInt(item.valid_rows),
    badRowCount: optInt(item.bad_row_count),
    previewable: item.previewable === undefined ? true : bool(item.previewable, "files[].previewable"),
    previewType: optStr(item.preview_type),
    parseError: optStr(item.parse_error),
    shardIndex: optInt(item.shard_index),
    fields: list(item.fields ?? [], "files[].fields").map(parseFieldStat),
  };
}

export function parseFileRef(raw: unknown, ctx: {projectId: string; datasetId: string; revision: number}): DatasetFileRef {
  const item = obj(raw, "files[]");
  const projectId = str(item.project_id, "files[].project_id");
  const datasetId = str(item.dataset_id, "files[].dataset_id");
  const revision = int(item.revision, "files[].revision", 1);
  if (projectId !== ctx.projectId || datasetId !== ctx.datasetId || revision !== ctx.revision) {
    fail("文件引用与数据集版本身份不一致（拒绝跨项目/跨版本文件）");
  }
  const fileId = str(item.file_id ?? item.id, "files[].file_id");
  if (!DATASET_FILE_ID_RE.test(fileId)) fail("文件引用 file_id 格式不合法");
  const format = str(item.format, "files[].format");
  if (!FORMATS.has(format)) fail("文件引用包含不支持的格式");
  const source = item.source === undefined || item.source === null ? {} : obj(item.source, "files[].source");
  return {
    projectId,
    datasetId,
    revision,
    fileId,
    digest: hex64(item.digest, "files[].digest"),
    name: str(item.name ?? item.path, "files[].name"),
    format,
    bytes: int(item.bytes, "files[].bytes"),
    sha256: hex64(item.sha256, "files[].sha256"),
    role: str(item.role ?? "data", "files[].role"),
    previewType: str(item.preview_type ?? format, "files[].preview_type"),
    previewable: bool(item.previewable, "files[].previewable"),
    rowCount: int(item.row_count ?? item.rows, "files[].row_count"),
    validRows: int(item.valid_rows, "files[].valid_rows"),
    badRowCount: int(item.bad_row_count, "files[].bad_row_count"),
    shardIndex: int(item.shard_index ?? 0, "files[].shard_index"),
    sourceKind: optStr(source.kind),
    sourceLocator: optStr(source.locator),
    fields: list(item.fields ?? [], "files[].fields").map(parseFieldStat),
  };
}

// ---------------------------------------------------------------------------
// Preview / revision / detail / file / list
// ---------------------------------------------------------------------------

export interface ParseContext {
  projectId: string;
  expectedId?: string;
  expectedRevision?: number;
  expectedDigest?: string;
}

export function parseDatasetPreview(raw: unknown, ctx: {projectId: string}): DatasetPreview {
  const item = obj(raw, "preview");
  if (item.schema !== DATASET_PREVIEW_SCHEMA) fail("导入预览响应不是 xmodel-ext-dataset-preview-v1，未猜测结构");
  const projectId = str(item.project_id, "project_id");
  if (projectId !== ctx.projectId) fail("导入预览属于其他项目，已拒绝跨项目展示");
  mustBeFalse(item.training_authorized, "training_authorized");
  if (item.download_authorized !== undefined) mustBeFalse(item.download_authorized, "download_authorized");
  return {
    ...parseSharedFacts(item),
    projectId,
    previewDigest: hex64(item.preview_digest, "preview_digest"),
    name: str(item.name, "name"),
    datasetId: str(item.dataset_id, "dataset_id"),
    state: str(item.state, "state"),
    availability: optStr(item.availability),
    sourceKind: optStr(item.source_kind) ?? optStr(item.source && obj(item.source, "source").kind),
    acquisitionPolicy: optStr(item.acquisition_policy),
    errors: strList(item.errors ?? [], "errors"),
    missingFiles: strList(item.missing_files ?? [], "missing_files"),
    missingShards: strList(item.missing_shards ?? [], "missing_shards"),
    files: list(item.files ?? [], "files").map(parsePreviewFile),
    // i106: absent on previews persisted before acquisition existed — null / []
    // keeps those previews renderable; never fail on a missing optional block.
    remote: parseRemoteStatus(item.remote),
    acquisition: parseAcquisitionOptions(item.acquisition),
    missing: lenientStringList(item.missing ?? []),
    next_actions: lenientStringList(item.next_actions ?? []),
  };
}

export function parseDatasetRevision(raw: unknown, ctx: ParseContext): DatasetRevision {
  const item = obj(raw, "dataset revision");
  if (item.schema !== DATASET_REVISION_SCHEMA) fail("数据集版本响应不是 xmodel-ext-dataset-revision-v1，未猜测结构");
  if (item.record_type !== undefined && item.record_type !== DATASET_REVISION_RECORD_TYPE) {
    fail("数据集版本 record_type 不合法");
  }
  const projectId = str(item.project_id, "project_id");
  const id = str(item.id, "id");
  const revision = int(item.revision, "revision", 1);
  const digest = hex64(item.digest, "digest");
  if (!DATASET_ID_RE.test(id)) fail("数据集 id 格式不合法");
  if (item.ref !== undefined) {
    const ref = obj(item.ref, "ref");
    if (ref.project_id !== projectId || ref.kind !== "dataset" || ref.id !== id ||
        ref.revision !== revision || ref.digest !== digest) {
      fail("数据集版本内嵌 ref 与顶层身份不一致");
    }
  }
  if (projectId !== ctx.projectId) fail("数据集版本属于其他项目，已拒绝跨项目展示");
  if (ctx.expectedId !== undefined && id !== ctx.expectedId) fail("数据集版本 id 与请求不一致");
  if (ctx.expectedRevision !== undefined && revision !== ctx.expectedRevision) fail("数据集版本 revision 与请求不一致");
  if (ctx.expectedDigest !== undefined && digest !== ctx.expectedDigest) fail("数据集版本 digest 与请求不一致");
  mustBeFalse(item.training_authorized, "training_authorized");
  if (item.download_authorized !== undefined) mustBeFalse(item.download_authorized, "download_authorized");
  return {
    projectId,
    id,
    revision,
    digest,
    name: str(item.name, "name"),
    state: optStr(item.state),
    baseRevision: optInt(item.base_revision),
    previousDigest: typeof item.previous_digest === "string" && HEX64.test(item.previous_digest) ? item.previous_digest : null,
    role: str(item.role, "role"),
    schemaType: optStr(item.schema_type),
    mapping: item.mapping === undefined || item.mapping === null ? null : obj(item.mapping, "mapping"),
    selection: item.selection === undefined || item.selection === null ? null : obj(item.selection, "selection"),
    previewDigest: typeof item.preview_digest === "string" && HEX64.test(item.preview_digest) ? item.preview_digest : null,
    manifestDigest: typeof item.manifest_digest === "string" && HEX64.test(item.manifest_digest) ? item.manifest_digest : null,
    ...parseSharedFacts(item),
    files: list(item.files ?? [], "files").map(file =>
      parseFileRef(file, {projectId, datasetId: id, revision})),
  };
}

export function parseDatasetDetail(raw: unknown, ctx: ParseContext): DatasetDetail {
  const item = obj(raw, "dataset detail");
  if (item.scope !== DATASET_DETAIL_SCOPE) fail("数据集详情响应缺少 DATASET_REVISION_DETAIL 范围标记");
  const revision = parseDatasetRevision(item, ctx);
  const versions: DatasetVersionRow[] = list(item.versions ?? [], "versions").map(entry => {
    const row = obj(entry, "versions[]");
    return {
      revision: int(row.revision, "versions[].revision", 1),
      digest: hex64(row.digest, "versions[].digest"),
      createdAt: optStr(row.created_at),
      rowCount: optInt(row.row_count),
      trainable: typeof row.trainable === "boolean" ? row.trainable : null,
      baseRevision: optInt(row.base_revision),
    };
  });
  if (versions.length && !versions.some(version => version.revision === revision.revision && version.digest === revision.digest)) {
    fail("数据集详情版本列表不包含当前版本");
  }
  const usageHistory: DatasetUsageRow[] = list(item.usage_history ?? [], "usage_history").map(entry => {
    const row = obj(entry, "usage_history[]");
    return {
      id: str(row.usage_id ?? row.id, "usage_history[].usage_id"),
      kind: str(row.kind, "usage_history[].kind"),
      createdAt: optStr(row.created_at),
      runId: optStr(row.run_id),
      planId: optStr(row.plan_id),
      revision: optInt(row.revision),
      note: optStr(row.note),
      raw: row,
    };
  });
  return {
    ...revision,
    versions,
    versionCount: int(item.version_count ?? versions.length, "version_count"),
    currentRevision: int(item.current_revision ?? revision.revision, "current_revision", 1),
    usageHistory,
    repairHistory: list(item.repair_history ?? [], "repair_history").map(entry => obj(entry, "repair_history[]")),
  };
}

export function parseDatasetFilePreview(raw: unknown, ctx: {
  projectId: string; datasetId: string; fileId: string; expectedRevision?: number;
}): DatasetFilePreview {
  const item = obj(raw, "dataset file preview");
  if (item.scope !== DATASET_FILE_SCOPE) fail("文件预览响应缺少 DATASET_FILE_PREVIEW 范围标记");
  const projectId = str(item.project_id, "project_id");
  const datasetId = str(item.dataset_id ?? item.id, "dataset_id");
  const fileId = str(item.file_id, "file_id");
  if (projectId !== ctx.projectId || datasetId !== ctx.datasetId || fileId !== ctx.fileId) {
    fail("文件预览属于其他项目 / 数据集 / 文件，已拒绝展示");
  }
  const revision = int(item.revision, "revision", 1);
  if (ctx.expectedRevision !== undefined && revision !== ctx.expectedRevision) {
    fail("文件预览版本与请求的 revision 不一致");
  }
  mustBeFalse(item.training_authorized, "training_authorized");
  mustBeFalse(item.download_authorized, "download_authorized");
  const offset = int(item.offset, "offset");
  const limit = int(item.limit, "limit", 1);
  const items: DatasetFileRow[] = list(item.items ?? item.rows ?? item.records ?? [], "items").map(entry => {
    const row = obj(entry, "items[]");
    const record = isObj(row.record) ? row.record : null;
    return {
      index: int(row.index, "items[].index"),
      lineNumber: int(row.line_number ?? row.line, "items[].line_number", 1),
      valid: bool(row.valid, "items[].valid"),
      record,
      text: optStr(row.text),
      error: optStr(row.error),
      raw: optStr(row.raw),
    };
  });
  if (items.length > limit) fail("文件预览返回行数超过 limit");
  const nextOffset = item.next_offset === null || item.next_offset === undefined
    ? null : int(item.next_offset, "next_offset");
  if (nextOffset !== null && nextOffset !== offset + items.length) fail("文件预览 next_offset 与分页位置不一致");
  const file = parseFileRef(item.file, {projectId, datasetId, revision});
  return {
    projectId,
    datasetId,
    revision,
    datasetDigest: hex64(item.dataset_digest, "dataset_digest"),
    fileId,
    file,
    format: optStr(item.format) ?? file.format,
    previewType: optStr(item.preview_type) ?? file.previewType,
    previewable: bool(item.previewable, "previewable"),
    fields: list(item.fields ?? [], "fields").map(parseFieldStat),
    offset,
    limit,
    total: int(item.total ?? item.total_rows, "total"),
    returned: int(item.returned, "returned"),
    items,
    nextOffset,
    hasMore: bool(item.has_more, "has_more"),
    badRowCount: int(item.bad_row_count, "bad_row_count"),
  };
}

export function parseDatasetList(raw: unknown, ctx: {projectId: string}): DatasetList {
  const item = obj(raw, "dataset list");
  if (item.scope !== DATASET_LIST_SCOPE) fail("数据集列表响应缺少 DATASET_REVISION_LIST 范围标记");
  const projectId = str(item.project_id, "project_id");
  if (projectId !== ctx.projectId) fail("数据集列表属于其他项目，已拒绝跨项目展示");
  mustBeFalse(item.training_authorized, "training_authorized");
  const items = list(item.items ?? [], "items").map(entry => parseDatasetRevision(entry, {projectId}));
  const returned = int(item.returned, "returned");
  if (returned !== items.length) fail("数据集列表 returned 与实际条目数不一致");
  const nextCursor = optStr(item.next_cursor ?? item.next);
  return {projectId, items, returned, nextCursor};
}

// ---------------------------------------------------------------------------
// Derived views (pure)
// ---------------------------------------------------------------------------

export const BLOCKER_LABELS: Record<string, string> = {
  BAD_ROWS_PRESENT: "存在坏行：原始行号与原文已保留并隔离，整版本禁训",
  LICENSE_UNDECLARED: "未声明许可：不影响登记，准入前需补充",
};

export function blockerLabel(code: string): string {
  return BLOCKER_LABELS[code] ?? code;
}

export type AdmissionView = {
  level: "error" | "warning";
  label: string;
  reasons: string[];
};

/** Dataset pages only ever show blocked or unadmitted candidates; never "admitted". */
export function admissionView(rev: Pick<DatasetRevision,
  "dataAdmission" | "trainable" | "trainingEligible" | "trainingBlockers" | "badRowCount">): AdmissionView {
  const reasons = rev.trainingBlockers.map(blockerLabel);
  // Any bad row blocks training even if a (contradictory) payload claims trainable=true:
  // the server derives trainable from bad_row_count, so this is defense in depth.
  if (rev.badRowCount > 0 || rev.dataAdmission === "BLOCKED" || !rev.trainable) {
    if (rev.badRowCount > 0 && !reasons.some(reason => reason.includes("坏行"))) {
      reasons.push(`坏行 ${rev.badRowCount} 条（见文件分页中 valid=false 的行）`);
    }
    if (!reasons.length) reasons.push(`服务端判定不可训练（data_admission=${rev.dataAdmission}），未给出具体原因`);
    return {level: "error", label: "禁训 · BLOCKED", reasons};
  }
  if (!rev.trainingEligible) reasons.push("未通过训练资格检查（training_eligible=false）");
  return {
    level: "warning",
    label: `候选 · 未准入（${rev.dataAdmission}）`,
    reasons: [...reasons, "质量检查通过不等于训练准入：本页不授予训练授权，training_authorized 恒为 false"],
  };
}

export type ImportDecision = {canCommit: boolean; reasons: string[]};

/** Mirrors the server gate: only a usable, ready preview may be committed. */
export function importDecision(preview: DatasetPreview | null): ImportDecision {
  if (!preview) return {canCommit: false, reasons: ["尚未生成导入预览"]};
  const reasons: string[] = [];
  if (preview.state !== "PREVIEW_READY") reasons.push(`预览状态为 ${preview.state}，不是 PREVIEW_READY`);
  if (!preview.usable) reasons.push("服务端判定该来源不可导入（usable=false）");
  if (preview.errors.length) reasons.push(`预览错误：${preview.errors.join("；")}`);
  if (preview.missingFiles.length) reasons.push(`缺少文件：${preview.missingFiles.join("，")}`);
  if (preview.missingShards.length) reasons.push(`缺少分片：${preview.missingShards.join("，")}`);
  if (!preview.files.length) reasons.push("预览未包含任何数据文件");
  return {canCommit: reasons.length === 0, reasons};
}

/**
 * Commit gate: a blocked (bad-row) source may still be registered for
 * inspection, but only after explicit acknowledgement — never silently.
 */
export function commitGate(preview: DatasetPreview | null, acknowledgedBlocked: boolean): ImportDecision {
  const decision = importDecision(preview);
  if (!decision.canCommit || !preview) return decision;
  if (!preview.trainable && !acknowledgedBlocked) {
    return {canCommit: false, reasons: [...decision.reasons, "该来源含坏行或不可训练：需勾选确认后才可登记为禁训候选版本"]};
  }
  return decision;
}

export type ImportForm = {path: string; name: string; license: string; description: string; prompt: string; datasetId: string};
export const EMPTY_IMPORT_FORM: ImportForm = {path: "", name: "", license: "", description: "", prompt: "", datasetId: ""};

export const IMPORT_LIMITS = {path: 4096, name: 120, license: 128, description: 4096, prompt: 8192} as const;

export type ImportFormValidation = {ok: true; body: Record<string, unknown>} | {ok: false; errors: string[]};

export function buildImportRequest(form: ImportForm): ImportFormValidation {
  const errors: string[] = [];
  const path = form.path.trim();
  if (!path) errors.push("请填写服务端已授权的数据文件或目录路径");
  else if (path.length > IMPORT_LIMITS.path) errors.push(`路径长度超过 ${IMPORT_LIMITS.path}`);
  else if (/[\u0000-\u001f\u007f]/.test(path)) errors.push("路径不能包含控制字符");
  const name = form.name.trim();
  const license = form.license.trim();
  const description = form.description.trim();
  const prompt = form.prompt.trim();
  if (name.length > IMPORT_LIMITS.name) errors.push(`名称长度超过 ${IMPORT_LIMITS.name}`);
  if (license.length > IMPORT_LIMITS.license) errors.push(`许可长度超过 ${IMPORT_LIMITS.license}`);
  if (description.length > IMPORT_LIMITS.description) errors.push(`说明长度超过 ${IMPORT_LIMITS.description}`);
  if (prompt.length > IMPORT_LIMITS.prompt) errors.push(`提示词长度超过 ${IMPORT_LIMITS.prompt}`);
  if (errors.length) return {ok: false, errors};
  // Preview-only inputs; license/description/prompt are bound into preview_digest server-side.
  // dataset_id targets an existing dataset so the commit becomes its next revision
  // (base_revision chain) instead of a new dataset derived from name + source path.
  const target = (form.datasetId ?? "").trim();
  if (target && !DATASET_ID_RE.test(target)) return {ok: false, errors: ["目标数据集 ID 格式不合法"]};
  const body: Record<string, unknown> = {kind: "dataset", source: path, role: "FIT"};
  if (name) body.name = name;
  if (license) body.license = license;
  if (description) body.description = description;
  if (prompt) body.prompt = prompt;
  if (target) body.dataset_id = target;
  return {ok: true, body};
}

export function makeDatasetRequestKey(prefix = "dsimport"): string {
  const c = globalThis.crypto;
  const token = c && typeof c.randomUUID === "function"
    ? c.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  return `${prefix}-${token}`.slice(0, 128);
}

export function buildCommitBody(preview: DatasetPreview, requestKey: string): {kind: "dataset"; preview_digest: string; request_key: string} {
  return {kind: "dataset", preview_digest: preview.previewDigest, request_key: requestKey};
}

export type PagerState = {prevOffset: number | null; nextOffset: number | null; rangeText: string};

export function filePager(page: Pick<DatasetFilePreview, "offset" | "limit" | "total" | "nextOffset" | "hasMore">): PagerState {
  const shown = page.nextOffset !== null ? page.nextOffset - page.offset : page.total - page.offset;
  const from = Math.min(page.offset + 1, page.total);
  const to = Math.min(page.total, page.offset + Math.max(shown, 0));
  let rangeText: string;
  if (page.total === 0) rangeText = "文件无记录";
  else if (page.offset >= page.total) rangeText = `当前偏移 ${page.offset} 超出文件行数（共 ${page.total} 行）`;
  else rangeText = `第 ${from}–${Math.max(from, to)} 行，共 ${page.total} 行`;
  return {
    prevOffset: page.offset > 0 ? Math.max(0, page.offset - page.limit) : null,
    nextOffset: page.hasMore ? page.nextOffset : null,
    rangeText,
  };
}

export type RowColumns = {keys: string[]; truncated: boolean; textOnly: boolean};

/** Ordered union of record keys across the page; capped so wide rows cannot blow up the table. */
export function rowColumns(items: DatasetFileRow[], max = 8): RowColumns {
  const keys: string[] = [];
  let textOnly = false;
  for (const item of items) {
    if (item.text !== null && item.record === null) textOnly = true;
    if (!item.record) continue;
    for (const key of Object.keys(item.record)) if (!keys.includes(key)) keys.push(key);
  }
  return {keys: keys.slice(0, max), truncated: keys.length > max, textOnly};
}

export function cellText(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

export function formatInt(value: number | null): string {
  return value === null ? "UNKNOWN" : value.toLocaleString("en-US");
}

export function formatBytes(value: number | null): string {
  if (value === null) return "UNKNOWN";
  if (value < 1024) return `${value} B`;
  const units = ["KiB", "MiB", "GiB"];
  let size = value / 1024;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit += 1; }
  return `${size.toFixed(1)} ${units[unit]}`;
}

export function shortDigest(value: string | null | undefined, length = 12): string {
  return typeof value === "string" && value.length > length ? value.slice(0, length) : String(value ?? "UNKNOWN");
}

export function boolText(value: boolean | null): string {
  return value === null ? "UNKNOWN" : value ? "是" : "否";
}

export const LENGTH_BUCKET_LABELS: Array<[keyof LengthStat["buckets"], string]> = [
  ["lt64", "< 64"], ["b64_255", "64–255"], ["b256_1023", "256–1023"], ["gte1024", "≥ 1024"],
];
