/**
 * Public entry for the R6 03A dataset import / inspection / file page.
 * Coordinator wires DatasetsPage into App's `datasets` route; this module does
 * not modify shared shell (route.ts / api.ts) files.
 */
export * from "./types.ts";
export {
  DatasetParseError,
  parseDatasetPreview,
  parseDatasetRevision,
  parseDatasetDetail,
  parseDatasetFilePreview,
  parseDatasetList,
  parseFieldStat,
  parseDistribution,
  admissionView,
  blockerLabel,
  importDecision,
  commitGate,
  buildImportRequest,
  buildCommitBody,
  makeDatasetRequestKey,
  filePager,
  rowColumns,
  cellText,
  formatInt,
  formatBytes,
  shortDigest,
  boolText,
  EMPTY_IMPORT_FORM,
  IMPORT_LIMITS,
  LENGTH_BUCKET_LABELS,
  DATASET_ID_RE,
  DATASET_FILE_ID_RE,
} from "./model.ts";
export type {ImportDecision, ImportForm, ImportFormValidation, PagerState, RowColumns, AdmissionView, ParseContext} from "./model.ts";
export {
  datasetListHash,
  datasetDetailHash,
  parseDatasetDetailRoute,
  resolveDatasetRoute,
} from "./route.ts";
export type {DatasetDetailRoute, DatasetDetailRouteInput, DatasetRouteResolution} from "./route.ts";
export {
  createDatasetHttpClient,
  DatasetHttpError,
  DATASET_FILE_PREVIEW_LIMIT,
  DATASET_FILE_PREVIEW_MAX_LIMIT,
} from "./client.ts";
export type {DatasetClient, DatasetDetailQuery} from "./client.ts";
// i106 acquisition contracts shared with ../acquisition (re-exported for convenience).
export type {AssetAcquireBody, AssetAcquisition, AssetAcquisitionOptions, AssetRemoteStatus} from "../acquisition/types.ts";
export {
  DatasetsPage,
  DatasetListPanel,
  DatasetDetailPanel,
  AdmissionBanner,
  FieldsSection,
  DistributionSection,
  ProvenanceSection,
  VersionsSection,
  HistorySection,
  ImportPreviewView,
  FileRowsTable,
} from "./DatasetsPage.tsx";
export type {DatasetsPageProps} from "./DatasetsPage.tsx";
