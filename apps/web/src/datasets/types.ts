/**
 * R6 03A dataset import & file page types.
 *
 * Shapes mirror the Python builders in `xmodel_ext/data/typed_registry.py`
 * (`DatasetImportPreview`, `DatasetRevision.to_dict`, `get_dataset_detail`,
 * `preview_file`, `list_datasets`). Every payload is a candidate snapshot:
 * `training_authorized` is always false and `download_authorized` is always
 * false on previews / file pages; the UI must never upgrade either. A preview
 * also never downloads: acquisition to the local cache happens only after an
 * explicit user-confirmed POST imports/acquire (see ../acquisition).
 */
import type {AssetAcquisitionOptions, AssetRemoteStatus} from "../acquisition/types.ts";


export const DATASET_PREVIEW_SCHEMA = "xmodel-ext-dataset-preview-v1";
export const DATASET_REVISION_SCHEMA = "xmodel-ext-dataset-revision-v1";
export const DATASET_REVISION_RECORD_TYPE = "DATASET_REVISION";
export const DATASET_DETAIL_SCOPE = "DATASET_REVISION_DETAIL";
export const DATASET_FILE_SCOPE = "DATASET_FILE_PREVIEW";
export const DATASET_LIST_SCOPE = "DATASET_REVISION_LIST";

export type FieldStat = {
  name: string;
  present: number;
  stringValues: number;
  types: Record<string, number>;
};

export type LengthStat = {
  count: number;
  min: number;
  max: number;
  mean: number | null;
  buckets: {lt64: number; b64_255: number; b256_1023: number; gte1024: number};
};

export type DatasetDistribution = {
  rows: number;
  validRows: number;
  badRows: number;
  skippedBlankLines: number;
  lengths: Record<string, LengthStat>;
  categorical: Record<string, Record<string, number>>;
  directions: Record<string, number>;
  roles: Record<string, number>;
  origins: Record<string, number>;
};

export type DatasetFileRef = {
  projectId: string;
  datasetId: string;
  revision: number;
  fileId: string;
  digest: string;
  name: string;
  format: string;
  bytes: number;
  sha256: string;
  role: string;
  previewType: string;
  previewable: boolean;
  rowCount: number;
  validRows: number;
  badRowCount: number;
  shardIndex: number;
  sourceKind: string | null;
  sourceLocator: string | null;
  fields: FieldStat[];
};

export type BadRowRef = {
  fileId: string;
  index: number;
  lineNumber: number;
  path: string;
  reason: string | null;
};

export type DatasetPreview = {
  projectId: string;
  previewDigest: string;
  name: string;
  datasetId: string;
  state: string;
  availability: string | null;
  sourceKind: string | null;
  usable: boolean;
  trainable: boolean;
  trainingEligible: boolean;
  trainingBlockers: string[];
  dataAdmission: string;
  acquisitionPolicy: string | null;
  rowCount: number | null;
  validRowCount: number | null;
  badRowCount: number;
  badRows: BadRowRef[];
  files: DatasetPreviewFile[];
  fields: FieldStat[];
  distribution: DatasetDistribution | null;
  generationModels: Record<string, unknown> | null;
  prompts: unknown[];
  promptVersion: string | null;
  license: string | null;
  licenseSource: string | null;
  description: string | null;
  prompt: string | null;
  metadata: Record<string, unknown> | null;
  qualityState: string | null;
  warnings: string[];
  errors: string[];
  missingFiles: string[];
  missingShards: string[];
  totalBytes: number | null;
  sourceLocator: string | null;
  sourceRevision: string | null;
  /** What the remote answered (or why it could not); null when absent/older preview. */
  remote: AssetRemoteStatus | null;
  /** Whether the user may explicitly acquire this remote asset to local cache. */
  acquisition: AssetAcquisitionOptions | null;
  /** e.g. ["model_weights","model_config"] on GitHub clue previews. */
  missing: string[];
  /** Chinese guidance sentences produced by the server. */
  next_actions: string[];
};

export type DatasetPreviewFile = {
  fileId: string;
  name: string;
  format: string;
  bytes: number | null;
  sha256: string | null;
  rowCount: number | null;
  validRows: number | null;
  badRowCount: number | null;
  previewable: boolean;
  previewType: string | null;
  parseError: string | null;
  shardIndex: number | null;
  fields: FieldStat[];
};

export type DatasetRevision = {
  projectId: string;
  id: string;
  revision: number;
  digest: string;
  name: string;
  state: string | null;
  baseRevision: number | null;
  previousDigest: string | null;
  role: string;
  schemaType: string | null;
  sourceKind: string | null;
  sourceLocator: string | null;
  sourceRevision: string | null;
  license: string | null;
  licenseSource: string | null;
  description: string | null;
  prompt: string | null;
  metadata: Record<string, unknown> | null;
  mapping: Record<string, unknown> | null;
  selection: Record<string, unknown> | null;
  rowCount: number | null;
  validRowCount: number | null;
  badRowCount: number;
  badRows: BadRowRef[];
  files: DatasetFileRef[];
  fields: FieldStat[];
  distribution: DatasetDistribution | null;
  generationModels: Record<string, unknown> | null;
  prompts: unknown[];
  promptVersion: string | null;
  qualityState: string | null;
  trainable: boolean;
  trainingEligible: boolean;
  trainingBlockers: string[];
  dataAdmission: string;
  usable: boolean;
  warnings: string[];
  totalBytes: number | null;
  previewDigest: string | null;
  manifestDigest: string | null;
};

export type DatasetVersionRow = {
  revision: number;
  digest: string;
  createdAt: string | null;
  rowCount: number | null;
  trainable: boolean | null;
  baseRevision: number | null;
};

export type DatasetUsageRow = {
  id: string;
  kind: string;
  createdAt: string | null;
  runId: string | null;
  planId: string | null;
  revision: number | null;
  note: string | null;
  raw: Record<string, unknown>;
};

export type DatasetDetail = DatasetRevision & {
  versions: DatasetVersionRow[];
  versionCount: number;
  currentRevision: number;
  usageHistory: DatasetUsageRow[];
  repairHistory: Record<string, unknown>[];
};

export type DatasetFileRow = {
  index: number;
  lineNumber: number;
  valid: boolean;
  record: Record<string, unknown> | null;
  text: string | null;
  error: string | null;
  raw: string | null;
};

export type DatasetFilePreview = {
  projectId: string;
  datasetId: string;
  revision: number;
  datasetDigest: string;
  fileId: string;
  file: DatasetFileRef;
  format: string;
  previewType: string;
  previewable: boolean;
  fields: FieldStat[];
  offset: number;
  limit: number;
  total: number;
  returned: number;
  items: DatasetFileRow[];
  nextOffset: number | null;
  hasMore: boolean;
  badRowCount: number;
};

export type DatasetList = {
  projectId: string;
  items: DatasetRevision[];
  returned: number;
  nextCursor: string | null;
};
