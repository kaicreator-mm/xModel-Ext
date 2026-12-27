/**
 * Shared contracts for confirmed remote asset acquisition (i106).
 *
 * Boundaries (must hold on every page that renders these types):
 *  - a preview never downloads anything; `acquisition.available` only grants
 *    permission to ASK. The acquisition itself is a separate user-confirmed
 *    POST (`confirm: true`) that copies files into the server-side local cache;
 *  - nothing here trains, registers or grants runnable authority:
 *    `training_authorized` and `download_authorized` stay false everywhere and
 *    the UI copy says so next to every acquire action.
 */

export type AssetKind = "model" | "dataset";

/** What the remote answered for a source (or why it could not answer). */
export type AssetRemoteStatus = {
  provider: "huggingface" | "github" | null;
  reachable: boolean | null;
  http_status: number | null;
  restricted: boolean | null;
  error: string | null;
  reason: string | null;
  release?: Record<string, unknown> | null;
  truncated?: boolean;
};

/** Preview-body block: may the user explicitly acquire, and under which limits. */
export type AssetAcquisitionOptions = {
  available: boolean;
  /** ALREADY_LOCAL | REVISION_UNRESOLVED | NO_IMPORTABLE_FILES when unavailable. */
  reason: string | null;
  file_count: number;
  total_bytes: number;
  budget_bytes?: number;
  within_budget?: boolean;
  sizes_known?: boolean;
  repair?: boolean;
};

/** Remote file listed by a preview (models also carry a role). */
export type AssetPreviewFile = {
  path: string;
  bytes: number | null;
  role?: string | null;
};

export type AssetAcquisitionState = "ACQUIRING" | "LOCALIZED" | "VERIFY_FAILED" | "FAILED";

export type AssetAcquisitionProblem = {
  path: string;
  reason: string;
  expected?: string | number | null;
  actual?: string | number | null;
};

/** One imports/acquisitions record (GET single + list item). */
export type AssetAcquisition = {
  acquisition_id: string;
  project_id: string | null;
  kind: AssetKind | string;
  state: AssetAcquisitionState | string;
  progress: {files_done: number; bytes_transferred: number} | null;
  file_count: number;
  total_bytes: number;
  commit: string | null;
  source: {kind: string | null; locator: string | null};
  /** Digest of the preview the acquisition was started from. */
  preview_digest: string | null;
  integrity: {verified: boolean; checked_files: number | null; problems: AssetAcquisitionProblem[]} | null;
  result_preview_digest: string | null;
  result_state: string | null;
  result_usable: boolean | null;
  result_blockers: string[] | null;
  error: {code: string | null; message: string | null; http_status: number | null} | null;
  local_state: "LOCAL_PRESENT" | "LOCAL_PARTIAL" | "LOCAL_MISSING" | null;
  missing_paths: string[] | null;
  created_at: number | string | null;
  updated_at: number | string | null;
};

export type AssetAcquisitionList = {items: AssetAcquisition[]};

/** POST imports/acquire body: confirmation must be exactly `true`. */
export type AssetAcquireBody = {
  kind: AssetKind;
  preview_digest: string;
  confirm: true;
  request_key: string;
};

// ---------------------------------------------------------------------------
// Labels (consistent Chinese wording across the model and dataset pages)
// ---------------------------------------------------------------------------

export const ACQUISITION_STATE_TAGS: Record<string, {color: string; text: string}> = {
  ACQUIRING: {color: "processing", text: "获取中"},
  LOCALIZED: {color: "success", text: "已本地化"},
  VERIFY_FAILED: {color: "error", text: "校验失败"},
  FAILED: {color: "error", text: "获取失败"},
};

/** Preview states must stay distinguishable from acquisition states. */
export const PREVIEW_STATE_LABELS: Record<string, string> = {
  REMOTE_METADATA_ONLY: "仅发现元数据（未本地）",
  PREVIEW_READY: "可用（字节已在本地）",
  PREVIEW_BLOCKED: "字节已在本地但不可用",
  CODE_CLUE_ONLY: "代码线索（无可导入文件）",
};

export const ACQUIRE_REFUSAL_LABELS: Record<string, string> = {
  ALREADY_LOCAL: "文件已在本地：无需获取，可直接校验并登记",
  REVISION_UNRESOLVED: "远端元数据未解析出精确版本（commit）：暂不可获取",
  NO_IMPORTABLE_FILES: "该来源没有可导入文件：获取也无法把它变成可用资产",
};

/** 409 codes returned by POST imports/acquire. */
export const ACQUIRE_CONFLICT_LABELS: Record<string, string> = {
  REVISION_UNRESOLVED: "未能解析精确版本：远端可达后请重新生成预览再获取",
  BUDGET_EXCEEDED: "超过服务端获取预算：需运维调高 max_acquire_bytes 后重试",
  ALREADY_LOCAL: "文件已在本地：无需获取，可直接登记",
};

export const REMOTE_REASON_LABELS: Record<string, string> = {
  METADATA_PROVIDER_NOT_CONFIGURED: "未配置元数据服务，无法查询远端文件清单",
  REMOTE_NOT_FOUND: "来源不存在或为私有",
  REMOTE_RESTRICTED: "受限仓库（需在 Hub 接受许可并提供 HF_TOKEN）",
  REMOTE_UNAVAILABLE: "远端暂时不可用",
  REMOTE_METADATA_UNAVAILABLE: "远端元数据读取失败",
};

export const MISSING_ASSET_LABELS: Record<string, string> = {
  model_weights: "模型权重",
  model_config: "模型配置",
  tokenizer_files: "分词器文件",
};

export const PROVIDER_LABELS: Record<string, string> = {
  huggingface: "Hugging Face",
  github: "GitHub",
};

export const ASSET_KIND_LABELS: Record<string, string> = {
  model: "模型",
  dataset: "数据集",
};

export const ACQUIRE_BOUNDARY_COPY =
  "获取是你显式确认的操作：仅把文件复制到服务端本地缓存；不登记、不训练，training_authorized 与 download_authorized 恒为 false。";

export function acquisitionStateTag(state: string): {color: string; text: string} {
  return ACQUISITION_STATE_TAGS[state] ?? {color: "default", text: state};
}

export function missingAssetLabel(code: string): string {
  return MISSING_ASSET_LABELS[code] ?? code;
}

export function providerLabel(provider: string | null | undefined): string {
  return provider ? PROVIDER_LABELS[provider] ?? provider : "未知来源服务";
}

export function formatAssetBytes(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "UNKNOWN";
  if (value < 1024) return `${value} B`;
  const units = ["KiB", "MiB", "GiB"];
  let size = value / 1024;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit += 1; }
  return `${size.toFixed(1)} ${units[unit]}`;
}

/** created_at / updated_at are epoch seconds (float) from the backend. */
export function formatAcquisitionTime(value: number | string | null | undefined): string {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    const date = new Date(value * 1000);
    return Number.isNaN(date.getTime()) ? "UNKNOWN" : date.toLocaleString();
  }
  if (typeof value === "string" && value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
  }
  return "UNKNOWN";
}

/** True when the record was produced from (or resulted in) the given preview digest. */
export function acquisitionMatchesPreview(record: AssetAcquisition, previewDigest: string | null | undefined): boolean {
  if (!previewDigest) return false;
  return record.preview_digest === previewDigest || record.result_preview_digest === previewDigest;
}
