/**
 * R6 02B model detail & lineage TypeScript contracts.
 * Mirrors src/xmodel_ext/models/lineage.py (schema version model-lineage-v1).
 */
import type {AssetAcquisitionOptions, AssetRemoteStatus} from "../acquisition/types.ts";

/** Remote file listed by a model import preview (models carry a role). */
export interface ModelPreviewFile {
  path: string;
  bytes: number | null;
  role?: string | null;
}

/**
 * Typed snapshot of the model import preview JSON (ModelsPage renders the raw
 * response plus these facts). A preview never downloads: `acquisition.available`
 * only grants permission to ask; bytes are copied to the server cache only by a
 * separate user-confirmed POST imports/acquire (see ../acquisition).
 */
export interface ModelImportPreview {
  preview_digest: string;
  state: string;
  usable: boolean | null;
  commit: string | null;
  files: ModelPreviewFile[];
  file_count: number | null;
  total_bytes: number | null;
  errors: string[];
  warnings: string[];
  /** What the remote answered (or why it could not); null on older previews. */
  remote: AssetRemoteStatus | null;
  /** Whether the user may explicitly acquire this remote asset. */
  acquisition: AssetAcquisitionOptions | null;
  /** e.g. ["model_weights","model_config","tokenizer_files"] on GitHub clues. */
  missing: string[];
  /** Chinese guidance sentences produced by the server. */
  next_actions: string[];
}

export const MODEL_LINEAGE_VERSION = "model-lineage-v1";
export const MODEL_CARD_SCHEMA = "xmodel-ext-model-card-v1";
export const MODEL_LINEAGE_SCHEMA = "xmodel-ext-model-lineage-v1";
export const MODEL_DETAIL_SCHEMA = "xmodel-ext-model-detail-v1";
export const MODEL_COMPARISON_SCHEMA = "xmodel-ext-model-structure-comparison-v1";

export interface ModelRef {
  project_id: string;
  kind: "model" | "artifact";
  id: string;
  revision: number | null;
  digest: string | null;
  asset_id?: string;
}

export interface ModelRefInput {
  project_id?: string;
  project?: string;
  kind?: string;
  id?: string;
  model_id?: string;
  asset_id?: string;
  revision?: number | null;
  digest?: string | null;
}

export type LinkStatusKind = "NAVIGATION" | "ACTION";
export type LinkStatusState = "READY" | "VERIFIED" | "BLOCKED" | "UNAVAILABLE" | "NOT_CONNECTED";

export interface LinkStatus {
  id: string;
  kind: LinkStatusKind;
  status: LinkStatusState;
  enabled: boolean;
  href: string | null;
  reason: string | null;
  reasons: string[];
}

export interface DtypeBreakdown {
  dtype: string;
  tensor_count: number;
  stored_elements: number;
  bytes: number;
}

export interface LayerSummary {
  index: number;
  module: string;
  tensor_count: number;
  stored_elements: number;
  payload_bytes: number;
  parameter_basis: string;
  unique_parameters: number | null;
  dtypes: string[];
  precision: string;
  dtype_breakdown: DtypeBreakdown[];
  categories: Record<string, number>;
  expert_elements: number;
  shared_expert_elements: number;
  non_expert_elements: number;
  observed_expert_count: number;
  expert_observation: "NAMED_TENSORS" | "PACKED_GGUF" | "NONE" | string;
  shards: string[];
  missing_tensor_count: number;
  complete: boolean;
}

export interface NonLayerGroup {
  module: string;
  category: string;
  tensor_count: number;
  stored_elements: number;
  payload_bytes: number;
  dtypes: string[];
  precision: string;
  dtype_breakdown: DtypeBreakdown[];
  shards: string[];
}

export interface LayersSection {
  state: "OBSERVED" | "PARTIAL" | "UNAVAILABLE" | "CLUE_ONLY" | string;
  basis: "SAFETENSORS_HEADERS" | "GGUF_TENSOR_HEADERS" | "NONE" | string;
  items: LayerSummary[];
  non_layer: NonLayerGroup[];
  layer_count: number;
  indexed_stored_elements: number;
  non_layer_stored_elements: number;
  observed_stored_elements: number;
  complete: boolean;
  index_verified: boolean | null;
  dtypes: string[];
  missing_weight_files: string[];
  unlocated_tensor_count: number | null;
  reasons: string[];
}

export interface FileItem {
  path: string;
  name: string;
  role: string;
  bytes: number;
  sha256: string | null;
  is_shard: boolean;
  present_on_disk: boolean | null;
  size_matches: boolean | null;
  byte_verified: boolean | null;
  link: LinkStatus;
}

export interface FilesSection {
  state: string;
  path: string | null;
  path_exists: boolean | null;
  file_count: number;
  total_bytes: number;
  record_total_bytes: number | null;
  weight_file_count: number;
  weight_bytes: number;
  weight_files: string[];
  formats: string[];
  shards: string[];
  shard_count: number;
  expected_shard_count: number;
  missing_shards: string[];
  index_status: string;
  manifest_digest: string | null;
  items: FileItem[];
  reasons: string[];
}

export interface QuantizationInfo {
  quantized: boolean | null;
  non_float_storage: boolean | null;
  state: string;
  quant_method: string | null;
  bits: number | null;
  group_size: number | null;
  weight_dtypes: string[];
  non_float_dtypes: string[];
  non_float_tensor_count: number | null;
  non_float_stored_elements: number | null;
  scales_or_qzeros_present: boolean | null;
  declared_config: Record<string, unknown> | null;
  quantization_json: Record<string, unknown> | null;
  sources: string[];
  notes: string[];
}

export interface MoeInfo {
  is_moe: boolean;
  configured_experts: number | null;
  experts_per_token: number | null;
  configured_shared_experts: number | null;
  observed_expert_indices: number[];
  observed_expert_count: number | null;
  min_layer_experts: number | null;
  max_layer_experts: number | null;
  expert_observation: string;
  expert_consistency: "MATCH" | "MISMATCH" | "UNKNOWN" | string;
  active_parameters: number | null;
  active_parameters_basis: string;
  issues: string[];
}

export interface AdapterInfo {
  present: boolean;
  peft_type: string | null;
  rank: number | null;
  lora_alpha: number | null;
  lora_dropout: number | null;
  bias: string | null;
  task_type: string | null;
  target_modules: string[] | null;
  base_model_name_or_path: string | null;
  lora_tensor_count: number | null;
  lora_trainable_elements: number | null;
  parameter_basis: string;
}

export interface ModelConfigSummary {
  basis: string;
  model_type: string | null;
  architectures: string[];
  layers: number | null;
  hidden_size: number | null;
  intermediate_size: number | null;
  attention_heads: number | null;
  kv_heads: number | null;
  context: number | null;
  vocab_size: number | null;
  torch_dtype: string | null;
  tie_word_embeddings: boolean | null;
  is_encoder_decoder: boolean | null;
}

export interface StructureInfo {
  family: string;
  structure_known: boolean;
  scope: string;
  state: string;
  stored_elements: number | null;
  unique_parameters: number | null;
  active_parameters: number | null;
  parameter_basis: string;
  payload_bytes: number | null;
  disk_bytes: number;
  tensor_count: number | null;
  dtypes: string[];
  non_float_storage: boolean | null;
  quantized_or_non_float: boolean | null;
  formats: string[];
  header_ok: boolean;
  header_error: string | null;
  estimated_weight_bytes: Record<string, number>;
  native_load: string;
  runnable: false;
  training_authorized: false;
  issues: string[];
}

export interface LineageSummary {
  complete: boolean;
  base_state: string;
  immediate_parent_ref: ModelRef | null;
  resolved_parent_refs: ModelRef[];
  resolved_node_count: number;
  missing_parent_count: number;
  rejected_parent_count: number;
}

export interface CardIdentity {
  manifest_digest: string | null;
  config_digest: string | null;
  preview_digest: string | null;
  record_digest: string | null;
  artifact_digest: string | null;
  asset_id: string | null;
}

export interface ModelCard {
  schema: string;
  version: string;
  project_id: string;
  ref: ModelRef;
  record_type: "MODEL_REVISION" | "ARTIFACT" | "MODEL_CLUE" | string;
  source_registry: string;
  model_id: string;
  name: string;
  entity_id: string;
  artifact_kind: string | null;
  artifact_kind_raw: string | null;
  category: string | null;
  model_type: string | null;
  architectures: string[];
  formats: string[];
  license: string | null;
  license_source: string | null;
  license_info: Record<string, unknown>;
  source: Record<string, unknown> | null;
  source_kind: string | null;
  commit: string | null;
  source_revision: string | null;
  state: string | null;
  usable: boolean | null;
  availability: string | null;
  bytes_verified: boolean;
  verification: {checked: boolean; state: string; issues: string[]; rechecked: boolean};
  identity: CardIdentity;
  config: ModelConfigSummary;
  structure: StructureInfo;
  quantization: QuantizationInfo;
  moe: MoeInfo;
  adapter: AdapterInfo | null;
  lineage_summary: LineageSummary;
  runnable: false;
  training_authorized: false;
  native_load: string;
  card_digest: string;
}

export interface LineageNode {
  node_id: string;
  ref: ModelRef | null;
  resolved: boolean;
  state: "ROOT" | "RESOLVED" | "MISSING_PARENT" | "CLUE" | string;
  label: string;
  model_id: string | null;
  artifact_kind: string | null;
  revision: number | null;
  digest: string | null;
  declared_base: string | null;
  depth: number;
  reasons: string[];
  cycle: boolean;
}

export interface LineageEdge {
  edge_id: string;
  from: string;
  to: string;
  state: "RESOLVED" | "MISSING" | string;
  resolved: boolean;
  required: boolean;
  basis: string;
  transform: string | null;
  run_id: string | null;
  task_id: string | null;
  recipe_digest: string | null;
  reasons: string[];
}

export interface RejectedEdge {
  edge_id: string;
  from: string;
  candidate_ref: ModelRef | null;
  candidate: {
    id: string | null;
    model_id: string | null;
    artifact_kind: string | null;
    revision: number | null;
    digest: string | null;
    asset_id?: string | null;
  } | null;
  state: "REJECTED";
  resolved: false;
  reasons: string[];
  message: string;
}

export interface ImmediateParent {
  state: string;
  resolved: boolean;
  ref: ModelRef | null;
  reasons: string[];
}

export interface BaseModelBinding {
  state: string;
  resolved: boolean;
  ref: ModelRef | null;
  declared: string | null;
  reasons: string[];
}

export interface ModelLineage {
  schema: string;
  version: string;
  project_id: string;
  root_ref: ModelRef;
  root_node_id: string;
  nodes: LineageNode[];
  edges: LineageEdge[];
  rejected_edges: RejectedEdge[];
  chain: string[];
  root_to_base: string[];
  complete: boolean;
  requires_parent: boolean;
  base_state: string;
  base_ref: ModelRef | null;
  base_model: BaseModelBinding;
  immediate_parent: ImmediateParent;
  declared_base: string | null;
  declared_base_source: string | null;
  cycles: string[][];
  unresolved_candidates: ModelRef[];
  issues: string[];
  runnable: false;
  training_authorized: false;
  lineage_digest: string;
}

export interface TrainingItem {
  run_id: string | null;
  plan_id: string | null;
  stage_id: string | null;
  method: string | null;
  state: string | null;
  parameters: Record<string, unknown> | null;
  parameters_digest: string | null;
  recipe_digest: string | null;
  dataset_digest: string | null;
  evaluation_digest: string | null;
  receipt_verified: boolean;
  source: string;
  link: LinkStatus;
}

export interface ProducingSource {
  /** The R6 DAG run that trained the candidate, as declared when it was registered. */
  run_id: string | null;
  winner: string | null;
  selection: string | null;
}

export interface ProducingTransform {
  transform: string | null;
  parent_ref: ModelRef | null;
  run_id: string | null;
  task_id: string | null;
  recipe_digest: string | null;
  source: ProducingSource | null;
}

export interface TrainingInfo {
  state: "RECORDED" | "PARTIAL" | "UNKNOWN" | string;
  method: string | null;
  hyperparameters: Record<string, unknown> | null;
  hyperparameters_source: string | null;
  producing: ProducingTransform[];
  items: TrainingItem[];
  recipe_digest: string | null;
  reasons: string[];
  runnable: false;
  training_authorized: false;
}

export interface DataItem {
  id: string | null;
  project_id: string;
  revision: number | null;
  digest: string | null;
  name: string | null;
  role: string | null;
  direction: string | null;
  admission: string;
  ref: {project_id: string; kind: string; id: string; revision: number | null; digest: string | null} | null;
  status: "LINKED" | "DIGEST_ONLY" | "CROSS_PROJECT_REJECTED" | "INVALID_REF" | string;
  source: string;
  reasons: string[];
  link: LinkStatus;
}

export interface DataInfo {
  state: "LINKED" | "PARTIAL" | "UNLINKED" | "NONE_RECORDED" | string;
  items: DataItem[];
  admission: string | null;
  reasons: string[];
}

export interface EvaluationItem {
  id: string | null;
  digest: string | null;
  evaluation_digest: string | null;
  evaluation_status: string;
  quality_status: string;
  training_status: string | null;
  comparable: boolean | null;
  namespace: string | null;
  protocol_digest: string | null;
  run_id: string | null;
  metrics: Record<string, unknown> | null;
  receipt_verified: boolean;
  source: string;
  reasons: string[];
  link: LinkStatus;
}

export interface EvaluationInfo {
  state: string;
  evaluation_digests: string[];
  items: EvaluationItem[];
  reasons: string[];
  quality_qualified: false;
}

export interface VersionItem {
  ref: ModelRef;
  model_id: string;
  artifact_kind: string | null;
  commit: string | null;
  source_revision: string | null;
  state: string | null;
  is_current: boolean;
  is_requested: boolean;
  created_at: string | null;
  href: string;
  link: LinkStatus;
}

export interface VersionsInfo {
  state: string;
  current_revision: number | null;
  items: VersionItem[];
  reasons: string[];
}

export interface TrialReceiptItem {
  receipt_digest: string;
  scope: string;
  format: string | null;
  asset_id: string | null;
  artifact_digest: string | null;
  finite: true;
  logits_shape: number[];
  mode: string | null;
  process_isolated: boolean | null;
  server_pid: number | null;
  child_pid: number | null;
  selected_model_qualified: false;
  receipt: Record<string, unknown>;
}

export interface RejectedReceipt {
  reasons: string[];
  receipt_digest: string | null;
  asset_id: string | null;
}

export interface TrialInfo {
  state: "VERIFIED_RECEIPT" | "NO_VERIFIED_RECEIPT" | "NOT_APPLICABLE" | string;
  link: LinkStatus;
  receipts: TrialReceiptItem[];
  rejected_receipts: RejectedReceipt[];
  runnable: false;
  training_authorized: false;
  selected_model_qualified: false;
  reasons: string[];
}

export interface ExportItem {
  export_id: string;
  run_id: string | null;
  stage_id: string | null;
  arm: string | null;
  path: string | null;
  format: string | null;
  kind: string | null;
  artifact_digest: string | null;
  artifact_status: string;
  export_verified: boolean;
  receipt_verified: boolean;
  current_bytes_rechecked: false;
  source: string;
  link: LinkStatus;
  reasons: string[];
}

export interface ExportInfo {
  state: string;
  link: LinkStatus;
  items: ExportItem[];
  available_count: number;
  reasons: string[];
}

export interface ModelDetailLinks {
  trial: LinkStatus;
  export: LinkStatus;
  compare: LinkStatus;
  train: LinkStatus;
  parent: LinkStatus;
}

export interface ModelDetail {
  schema: string;
  version: string;
  project_id: string;
  ref: ModelRef;
  card: ModelCard;
  lineage: ModelLineage;
  layers: LayersSection;
  files: FilesSection;
  training: TrainingInfo;
  data: DataInfo;
  evaluation: EvaluationInfo;
  versions: VersionsInfo;
  trial: TrialInfo;
  export: ExportInfo;
  links: ModelDetailLinks;
  issues: string[];
  native_load: string;
  runnable: false;
  training_authorized: false;
  detail_digest: string;
}

export interface ModelSummary {
  schema: string;
  project_id: string;
  ref: ModelRef;
  model_id: string;
  name: string;
  artifact_kind: string | null;
  artifact_kind_raw: string | null;
  model_type: string | null;
  architectures: string[];
  state: string | null;
  usable: boolean | null;
  availability: string | null;
  is_current: boolean | null;
  license: string | null;
  commit: string | null;
  source_kind: string | null;
  source_locator: string | null;
  file_count: number;
  total_bytes: number;
  weight_bytes: number;
  formats: string[];
  stored_elements: number | null;
  dtypes: string[];
  quantized: boolean | null;
  quantized_basis: string;
  detail_href: string;
  link: LinkStatus;
  runnable: false;
  training_authorized: false;
}

export interface ConfigComparisonField {
  left: string | number | null;
  right: string | number | null;
  changed: boolean | null;
}

export interface ComparisonLayerItem {
  index: number;
  state: "BOTH" | "LEFT_ONLY" | "RIGHT_ONLY";
  match_basis: "MODULE" | "LAYER_INDEX" | null;
  left_module: string | null;
  right_module: string | null;
  left_stored_elements: number | null;
  right_stored_elements: number | null;
  delta_stored_elements: number | null;
  left_precision: string | null;
  right_precision: string | null;
  dtypes_changed: boolean | null;
  elements_changed: boolean | null;
  left_expert_count: number | null;
  right_expert_count: number | null;
}

export interface StructureComparison {
  schema: string;
  version: string;
  left: {ref: ModelRef; model_id: string; artifact_kind: string | null};
  right: {ref: ModelRef; model_id: string; artifact_kind: string | null};
  cross_project: boolean;
  comparable: boolean;
  reasons: string[];
  family: {left: string; right: string; same: boolean};
  config: Record<string, ConfigComparisonField>;
  quantization: {
    left_bits: number | null;
    right_bits: number | null;
    bits_changed: boolean | null;
    left_method: string | null;
    right_method: string | null;
    left_quantized: boolean | null;
    right_quantized: boolean | null;
  };
  moe: {
    left_experts: number | null;
    right_experts: number | null;
    experts_changed: boolean | null;
    left_top_k: number | null;
    right_top_k: number | null;
    top_k_changed: boolean | null;
  };
  stored_elements: {left: number | null; right: number | null; delta: number | null};
  layers: {
    matched_by: string;
    common_count: number;
    only_left: number[];
    only_right: number[];
    changed_count: number;
    items: ComparisonLayerItem[];
  };
  parameter_note: string;
}
