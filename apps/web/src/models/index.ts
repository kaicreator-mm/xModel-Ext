/**
 * Public entry for R6 02B model detail & lineage integration.
 * Coordinator wires these into App / ToolWorkspace / service routes without this
 * module modifying shared shell or API files.
 */
export * from "./types.ts";
export {
  modelDetailHash,
  modelListHash,
  parseModelDetailRoute,
  isSafeInternalHref,
  isSafeReturnTo,
} from "./route.ts";
export type {ModelDetailRoute, ModelDetailRouteInput} from "./route.ts";
export {
  ModelDetailParseError,
  parseLinkStatus,
  parseModelRef,
  parseModelDetail,
  parseModelSummary,
  summaryFromModelRevisionSnapshot,
  parseStructureComparison,
  parseModelImportPreview,
  formatInt,
  formatBytes,
  shortDigest,
  kindLabel,
  familyLabel,
  baseStateLabel,
  boolText,
  jsonPreview,
  quantizationLabel,
  layerPrecisionText,
  renderLinkReason,
  collectAllLinks,
  filterModelSummaries,
  compareModelStructures,
  linkButtonDecision,
} from "./model.ts";
export type {ParseModelDetailOptions, ModelSummaryFilter, LinkButtonDecision} from "./model.ts";
export type {AssetAcquireBody, AssetAcquisition, AssetAcquisitionOptions, AssetRemoteStatus} from "../acquisition/types.ts";
export {
  createModelDetailHttpClient,
  resolvePanelTarget,
  queryFromRef,
} from "./client.ts";
export type {
  ModelDetailClient,
  ModelDetailQuery,
  ModelActionContext,
  ModelActionHandler,
  ModelActionHandlers,
  PanelTargetResolution,
} from "./client.ts";
export {
  ModelCardView,
  LineageView,
  ModelDetailView,
  ModelDetailPanel,
  ModelSummaryList,
  fetchPanelDetail,
} from "./ModelDetail.tsx";
export type {
  ModelDetailViewProps,
  ModelDetailPanelProps,
  ModelSummaryListProps,
} from "./ModelDetail.tsx";
export {
  LinkField,
  LayersSectionView,
  FilesSectionView,
  TrainingSectionView,
  DataSectionView,
  EvaluationSectionView,
  VersionsSectionView,
  TrialSectionView,
  ExportSectionView,
  StructureComparisonView,
} from "./sections.tsx";
export type {LinkFieldProps} from "./sections.tsx";
export {
  CANDIDATE_LINEAGE_SCHEMA,
  CANDIDATE_DETAIL_SCHEMA,
  CANDIDATE_OVERVIEW_SCHEMA,
} from "./candidateTypes.ts";
export type {
  CandidateTransformKind,
  CandidatePrecision,
  CandidateEdge,
  CandidateLineage,
  CandidateAdoptionDecision,
  CandidateAdoptionState,
  CandidateExportItem,
  CandidateOverviewItem,
  CandidateRunItem,
  CandidateOverview,
  CandidateDerivationInfo,
  CandidateDetail,
  CandidateTransformRequest,
  CandidateTransformResponse,
  CandidateActionOptions,
  CandidateDetailQuery,
  CandidateModelsClient,
  CandidateFailureView,
  CandidatePreflightReport,
} from "./candidateTypes.ts";
export {
  CandidateParseError,
  metricNum,
  formatMetric,
  shortHex,
  formatBytesSafe,
  precisionLabel,
  parseCandidateOverview,
  parseCandidateDetail,
  parseCandidateTransformResponse,
  parseCandidatePreflightReport,
  unsupportedPrecisionsSummary,
  parseAdoptionState,
  parseRunItem,
  canRunTrial,
  canManualAdopt,
  canExportCandidate,
  failureViewFromReceipt,
} from "./candidateModel.ts";
export {CandidateApiError, createCandidateModelsHttpClient} from "./candidateClient.ts";
export {
  CandidateModelsPanel,
  CandidateDetailSections,
  CandidateFailureAlert,
  buildCandidateTransformRequest,
  makeCandidateRequestKey,
} from "./CandidateModelsPanel.tsx";
export type {
  CandidateModelsPanelProps,
  CandidateFormSeed,
  CandidateDetailSectionsProps,
} from "./CandidateModelsPanel.tsx";
