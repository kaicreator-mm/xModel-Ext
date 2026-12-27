/**
 * Lenient-but-typed parsing for the acquisition payloads.
 *
 * Preview-side blocks (`remote` / `acquisition` / `missing` / `next_actions`)
 * were added later than the original previews, so absent fields parse to
 * null / [] and never fail: older persisted previews must keep rendering.
 * Acquisition records are stricter: identity and state are required, everything
 * the server may omit stays null instead of being defaulted to 0 / "none".
 */
import type {
  AssetAcquisition,
  AssetAcquisitionList,
  AssetAcquisitionOptions,
  AssetAcquisitionProblem,
  AssetPreviewFile,
  AssetRemoteStatus,
} from "./types.ts";

export class AssetAcquisitionParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AssetAcquisitionParseError";
  }
}

function isObj(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function optStr(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function optInt(value: unknown): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function optBool(value: unknown): boolean | null {
  return typeof value === "boolean" ? value : null;
}

/** Server error lists may mix strings and {path, reason} objects; keep text only. */
export function lenientStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.map(item => {
    if (typeof item === "string") return item;
    if (isObj(item) && typeof item.reason === "string") return item.reason;
    if (isObj(item)) return JSON.stringify(item);
    return String(item);
  });
}

export function parseRemoteStatus(value: unknown): AssetRemoteStatus | null {
  if (!isObj(value)) return null;
  const provider = value.provider === "huggingface" || value.provider === "github" ? value.provider : null;
  const out: AssetRemoteStatus = {
    provider,
    reachable: optBool(value.reachable),
    http_status: optInt(value.http_status),
    restricted: optBool(value.restricted),
    error: optStr(value.error),
    reason: optStr(value.reason),
    release: isObj(value.release) ? value.release : null,
  };
  if (value.truncated !== undefined) out.truncated = value.truncated === true;
  return out;
}

export function parseAcquisitionOptions(value: unknown): AssetAcquisitionOptions | null {
  if (!isObj(value) || typeof value.available !== "boolean") return null;
  const out: AssetAcquisitionOptions = {
    available: value.available,
    reason: optStr(value.reason),
    file_count: optInt(value.file_count) ?? 0,
    total_bytes: optInt(value.total_bytes) ?? 0,
  };
  if (value.budget_bytes !== undefined) out.budget_bytes = optInt(value.budget_bytes) ?? undefined;
  if (value.within_budget !== undefined) out.within_budget = optBool(value.within_budget) ?? undefined;
  if (value.sizes_known !== undefined) out.sizes_known = optBool(value.sizes_known) ?? undefined;
  if (value.repair !== undefined) out.repair = optBool(value.repair) ?? undefined;
  return out;
}

export function parsePreviewFiles(value: unknown): AssetPreviewFile[] {
  if (!Array.isArray(value)) return [];
  const out: AssetPreviewFile[] = [];
  for (const item of value) {
    if (!isObj(item)) continue;
    const path = typeof item.path === "string" ? item.path : typeof item.name === "string" ? item.name : null;
    if (!path) continue;
    const file: AssetPreviewFile = {path, bytes: optInt(item.bytes)};
    if (item.role !== undefined) file.role = optStr(item.role);
    out.push(file);
  }
  return out;
}

function parseProblems(value: unknown): AssetAcquisitionProblem[] {
  if (!Array.isArray(value)) return [];
  const out: AssetAcquisitionProblem[] = [];
  for (const item of value) {
    if (!isObj(item) || typeof item.path !== "string" || typeof item.reason !== "string") continue;
    const problem: AssetAcquisitionProblem = {path: item.path, reason: item.reason};
    if (item.expected !== undefined) problem.expected = item.expected as string | number | null;
    if (item.actual !== undefined) problem.actual = item.actual as string | number | null;
    out.push(problem);
  }
  return out;
}

export function parseAssetAcquisition(raw: unknown): AssetAcquisition {
  if (!isObj(raw)) throw new AssetAcquisitionParseError("获取记录响应不是对象");
  const acquisitionId = raw.acquisition_id;
  const state = raw.state;
  if (typeof acquisitionId !== "string" || !acquisitionId) {
    throw new AssetAcquisitionParseError("获取记录缺少 acquisition_id");
  }
  if (typeof state !== "string" || !state) {
    throw new AssetAcquisitionParseError("获取记录缺少 state");
  }
  const source = isObj(raw.source) ? raw.source : {};
  const progress = isObj(raw.progress)
    ? {files_done: optInt(raw.progress.files_done) ?? 0, bytes_transferred: optInt(raw.progress.bytes_transferred) ?? 0}
    : null;
  const integrity = isObj(raw.integrity)
    ? {
        verified: raw.integrity.verified === true,
        checked_files: optInt((raw.integrity as Record<string, unknown>).checked_files),
        problems: parseProblems((raw.integrity as Record<string, unknown>).problems),
      }
    : null;
  const error = isObj(raw.error)
    ? {
        code: optStr(raw.error.code),
        message: optStr(raw.error.message),
        http_status: optInt(raw.error.http_status),
      }
    : null;
  const localState = raw.local_state;
  const out: AssetAcquisition = {
    acquisition_id: acquisitionId,
    project_id: optStr(raw.project_id),
    kind: typeof raw.kind === "string" ? raw.kind : "unknown",
    state,
    progress,
    file_count: optInt(raw.file_count) ?? 0,
    total_bytes: optInt(raw.total_bytes) ?? 0,
    commit: optStr(raw.commit),
    source: {kind: optStr(source.kind), locator: optStr(source.locator)},
    preview_digest: typeof raw.preview_digest === "string" && raw.preview_digest ? raw.preview_digest : null,
    integrity,
    result_preview_digest: optStr(raw.result_preview_digest),
    result_state: optStr(raw.result_state),
    result_usable: optBool(raw.result_usable),
    result_blockers: Array.isArray(raw.result_blockers) ? lenientStringList(raw.result_blockers) : null,
    error,
    local_state: localState === "LOCAL_PRESENT" || localState === "LOCAL_PARTIAL" || localState === "LOCAL_MISSING" ? localState : null,
    missing_paths: Array.isArray(raw.missing_paths) ? lenientStringList(raw.missing_paths) : null,
    created_at: typeof raw.created_at === "number" || typeof raw.created_at === "string" ? raw.created_at : null,
    updated_at: typeof raw.updated_at === "number" || typeof raw.updated_at === "string" ? raw.updated_at : null,
  };
  return out;
}

export function parseAssetAcquisitionList(raw: unknown): AssetAcquisitionList {
  if (!isObj(raw) || !Array.isArray(raw.items)) {
    throw new AssetAcquisitionParseError("获取记录列表响应缺少 items 数组");
  }
  return {items: raw.items.map(item => parseAssetAcquisition(item))};
}
