import type {ModelDetail, ModelRef} from "./types.ts";

export const CANDIDATE_LINEAGE_SCHEMA = "xmodel-ext-candidate-lineage-v1";
export const CANDIDATE_DETAIL_SCHEMA = "xmodel-ext-candidate-detail-v1";
export const CANDIDATE_OVERVIEW_SCHEMA = "xmodel-ext-candidate-overview-v1";

export type CandidateTransformKind = "REGISTER_ADAPTER" | "MERGE" | "QUANTIZE";
export type CandidatePrecision = "ADAPTER" | "FP16" | "Q8" | "Q4";

export interface CandidateEdge {
  edge_id: string;
  from: string;
  to: string;
  child_ref: ModelRef;
  parent_ref: ModelRef;
  state: string;
  resolved: boolean;
  transform: string | null;
  transform_digest: string | null;
  run_id: string | null;
  task_id: string | null;
  recipe_digest: string | null;
  artifact_digest?: string;
}

export interface CandidateLineage {
  schema: string;
  project_id: string;
  root_ref: ModelRef;
  nodes: Array<Record<string, unknown>>;
  edges: CandidateEdge[];
  chain: ModelRef[];
  base_ref: ModelRef | null;
  base_state: string;
  complete: boolean;
  cycles: unknown[];
  model_lineage: ModelDetail["lineage"];
  lineage_digest: string;
}

export interface CandidateAdoptionDecision {
  decision_id: string;
  project_id: string;
  slot: string;
  adoption_seq: number;
  decision: string;
  ref: ModelRef;
  decision_digest: string;
  confirmed_by_user?: boolean;
  base_replaced?: boolean;
  mobile_usable?: boolean;
  note?: string | null;
}

export interface CandidateAdoptionState {
  slot: string;
  adoption_seq: number;
  current: CandidateAdoptionDecision | null;
  adopted_ref: ModelRef | null;
  history: CandidateAdoptionDecision[];
  auto_adopted: boolean;
}

export interface CandidateExportItem {
  export_id: string;
  format: string;
  kind: string;
  artifact_digest: string;
  artifact_status: string;
  export_verified: boolean;
  file_bytes: number;
  download_href: string | null;
  path: string | null;
  export_path: string | null;
  primary_file?: string;
  receipt_digest?: string;
}

export interface CandidateOverviewItem {
  id: string;
  model_id: string;
  revision: number;
  digest: string;
  ref: ModelRef;
  artifact_kind: string | null;
  precision: CandidatePrecision | null;
  bits: number | null;
  parent_ref: ModelRef | null;
  base_ref: ModelRef | null;
  artifact_digest: string | null;
  file_bytes: number;
  producing_transform: string | null;
  metrics: Record<string, unknown>;
  detail_href: string;
  candidate_detail_href: string;
}

export interface CandidateRunItem {
  run_id: string;
  project_id: string;
  request_key: string | null;
  status: "SUCCEEDED" | "FAILED" | string;
  error_code: string | null;
  receipt_digest: string;
  receipt: Record<string, unknown>;
  created_at: string | null;
}

export interface CandidateOverview {
  schema: string;
  project_id: string;
  items: CandidateOverviewItem[];
  adoption: CandidateAdoptionState;
  recent_runs: CandidateRunItem[];
  boundaries: Record<string, unknown>;
}

export interface CandidateDerivationInfo {
  kind?: string;
  producing_transform?: string | null;
  transform_digest?: string;
  run_id?: string;
  task_id?: string | null;
  recipe_digest?: string | null;
  parent_ref?: ModelRef | null;
  base_ref?: ModelRef | null;
  precision?: string | null;
  bits?: number | null;
}

export interface CandidateDetail {
  schema: string;
  project_id: string;
  ref: ModelRef;
  model_revision: Record<string, unknown> & {artifact_kind?: string; precision?: string; bits?: number; artifact_digest?: string; total_bytes?: number};
  model_detail: ModelDetail;
  lineage: CandidateLineage;
  derivation: CandidateDerivationInfo;
  metrics: Record<string, unknown>;
  boundaries: Record<string, unknown>;
  trials: Array<Record<string, unknown>>;
  exports: CandidateExportItem[];
  adoption: CandidateAdoptionState;
  adopted_in_any_slot: string[];
  links: {trial_href: string; adopt_href: string; export_href: string; lineage_href?: string};
  detail_digest: string;
  mobile_usable: false;
  quality_qualified: false;
  base_replaced: false;
}

export interface CandidateTransformRequest {
  candidate: Record<string, unknown>;
  transform: Record<string, unknown>;
  expected_revision?: number | null;
  request_key?: string | null;
}

export interface CandidateTransformResponse {
  schema?: string;
  project_id: string;
  revision: Record<string, unknown> & {id: string; revision: number; digest: string; artifact_kind?: string; precision?: string};
  revisions: Array<Record<string, unknown>>;
  lineage: CandidateLineage;
  receipt: Record<string, unknown> & {status: string; model_revisions_published?: number};
  replayed: boolean;
}

export interface CandidatePreflightReport {
  schema: string;
  project_id: string;
  kind: string;
  ok: boolean;
  error_code: string | null;
  blockers: string[];
  message: string;
  supported_precisions: string[];
  recommended_default_precisions: string[];
  unsupported_precisions: Record<string, unknown>;
  effective_precisions_preview: string[];
  threshold_policy: Record<string, Record<string, number>>;
  allow_adapter_path: boolean;
  weights_loaded: false;
  staging_written: false;
  preflight_digest: string;
  precision_plan?: Record<string, unknown> | null;
  precision_selection?: Record<string, unknown> | null;
  details?: Record<string, unknown>;
}

export interface CandidateActionOptions {
  signal?: AbortSignal;
}

export interface CandidateDetailQuery {
  id: string;
  revision?: number | null;
  digest?: string | null;
  slot?: string;
}

export interface CandidateModelsClient {
  overview(projectId: string, reqOpts?: CandidateActionOptions): Promise<CandidateOverview>;
  detail(projectId: string, query: CandidateDetailQuery, reqOpts?: CandidateActionOptions): Promise<CandidateDetail>;
  transform(projectId: string, body: CandidateTransformRequest, reqOpts?: CandidateActionOptions): Promise<CandidateTransformResponse>;
  preflight(projectId: string, body: {candidate: Record<string, unknown>; transform: Record<string, unknown>}, reqOpts?: CandidateActionOptions): Promise<CandidatePreflightReport>;
  transformRuns(projectId: string, limit?: number, reqOpts?: CandidateActionOptions): Promise<CandidateRunItem[]>;
  trial(projectId: string, modelId: string, body: Record<string, unknown>, reqOpts?: CandidateActionOptions): Promise<Record<string, unknown>>;
  adopt(projectId: string, modelId: string, body: Record<string, unknown>, reqOpts?: CandidateActionOptions): Promise<Record<string, unknown>>;
  exportCandidate(projectId: string, modelId: string, body: Record<string, unknown>, reqOpts?: CandidateActionOptions): Promise<Record<string, unknown>>;
}

export interface CandidateFailureView {
  code: string;
  message: string;
  stage: string | null;
  baseUnchanged: boolean | null;
  publishedCount: number | null;
  metricLines: string[];
  receiptDigest: string | null;
  hasReceipt: boolean;
}
