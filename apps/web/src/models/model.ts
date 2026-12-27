/**
 * Pure parsers, invariants and view-model helpers for R6 02B model detail & lineage.
 * Untrusted API payloads are validated field-by-field; forged success, wrong-base
 * bindings and unreasoned disabled links are rejected with ModelDetailParseError.
 */
import {
  MODEL_CARD_SCHEMA,
  MODEL_COMPARISON_SCHEMA,
  MODEL_DETAIL_SCHEMA,
  MODEL_LINEAGE_SCHEMA,
  MODEL_LINEAGE_VERSION,
  type AdapterInfo,
  type BaseModelBinding,
  type CardIdentity,
  type ComparisonLayerItem,
  type ConfigComparisonField,
  type DataInfo,
  type DataItem,
  type DtypeBreakdown,
  type EvaluationInfo,
  type EvaluationItem,
  type ExportInfo,
  type ExportItem,
  type FileItem,
  type FilesSection,
  type ImmediateParent,
  type LayerSummary,
  type LayersSection,
  type LineageEdge,
  type LineageNode,
  type LineageSummary,
  type LinkStatus,
  type LinkStatusKind,
  type LinkStatusState,
  type ModelCard,
  type ModelConfigSummary,
  type ModelDetail,
  type ModelDetailLinks,
  type ModelLineage,
  type ModelRef,
  type ModelSummary,
  type MoeInfo,
  type NonLayerGroup,
  type ProducingSource,
  type ProducingTransform,
  type QuantizationInfo,
  type RejectedEdge,
  type RejectedReceipt,
  type StructureComparison,
  type StructureInfo,
  type TrainingInfo,
  type TrainingItem,
  type TrialInfo,
  type TrialReceiptItem,
  type VersionItem,
  type VersionsInfo,
} from "./types.ts";
import {lenientStringList, parseAcquisitionOptions, parsePreviewFiles, parseRemoteStatus} from "../acquisition/parse.ts";
import type {ModelImportPreview} from "./types.ts";
import {isSafeInternalHref, modelDetailHash} from "./route.ts";

export class ModelDetailParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelDetailParseError";
  }
}

type Dict = Record<string, unknown>;

function fail(msg: string): never {
  throw new ModelDetailParseError(msg);
}

function obj(x: unknown, where: string): Dict {
  if (!x || typeof x !== "object" || Array.isArray(x)) fail(`${where} must be an object`);
  return x as Dict;
}

function dictOrNull(x: unknown, where: string): Dict | null {
  return x === null || x === undefined ? null : obj(x, where);
}

function str(x: unknown, where: string): string {
  if (typeof x !== "string") fail(`${where} must be a string`);
  return x;
}

function strOrNull(x: unknown, where: string): string | null {
  if (x === null || x === undefined) return null;
  return str(x, where);
}

function nonEmptyStr(x: unknown, where: string): string {
  const s = str(x, where);
  if (!s.trim()) fail(`${where} must be non-empty`);
  return s;
}

function bool(x: unknown, where: string): boolean {
  if (typeof x !== "boolean") fail(`${where} must be boolean`);
  return x;
}

function boolOrNull(x: unknown, where: string): boolean | null {
  if (x === null || x === undefined) return null;
  return bool(x, where);
}

function int(x: unknown, where: string): number {
  if (typeof x !== "number" || !Number.isInteger(x)) fail(`${where} must be integer`);
  return x;
}

function intOrNull(x: unknown, where: string): number | null {
  if (x === null || x === undefined) return null;
  return int(x, where);
}

function numOrNull(x: unknown, where: string): number | null {
  if (x === null || x === undefined) return null;
  if (typeof x !== "number" || !Number.isFinite(x)) fail(`${where} must be finite number or null`);
  return x;
}

function strArr(x: unknown, where: string): string[] {
  if (!Array.isArray(x) || !x.every(v => typeof v === "string")) fail(`${where} must be string[]`);
  return [...x];
}

function strArrOrNull(x: unknown, where: string): string[] | null {
  if (x === null || x === undefined) return null;
  return strArr(x, where);
}

function intArr(x: unknown, where: string): number[] {
  if (!Array.isArray(x) || !x.every(v => typeof v === "number" && Number.isInteger(v))) fail(`${where} must be integer[]`);
  return [...x] as number[];
}

function hex64OrNull(x: unknown, where: string): string | null {
  if (x === null || x === undefined) return null;
  const s = str(x, where);
  if (!/^[0-9a-f]{64}$/i.test(s)) fail(`${where} must be 64-hex`);
  return s.toLowerCase();
}

function hex64(x: unknown, where: string): string {
  const s = hex64OrNull(x, where);
  if (s === null) fail(`${where} must be 64-hex`);
  return s;
}

function numRecord(x: unknown, where: string): Record<string, number> {
  const o = obj(x, where);
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(o)) {
    if (typeof v !== "number" || !Number.isFinite(v)) fail(`${where}.${k} must be finite number`);
    out[k] = v;
  }
  return out;
}

function strListArr(x: unknown, where: string): string[][] {
  if (!Array.isArray(x)) fail(`${where} must be array of string arrays`);
  return x.map((row, i) => strArr(row, `${where}[${i}]`));
}

const LINK_STATUSES = new Set<LinkStatusState>(["READY", "VERIFIED", "BLOCKED", "UNAVAILABLE", "NOT_CONNECTED"]);
const LINK_KINDS = new Set<LinkStatusKind>(["NAVIGATION", "ACTION"]);

export function parseLinkStatus(x: unknown, where = "link"): LinkStatus {
  const o = obj(x, where);
  const id = nonEmptyStr(o.id, `${where}.id`);
  const kindRaw = str(o.kind, `${where}.kind`);
  if (!LINK_KINDS.has(kindRaw as LinkStatusKind)) fail(`${where}.kind invalid`);
  const kind = kindRaw as LinkStatusKind;
  const statusRaw = str(o.status, `${where}.status`);
  if (!LINK_STATUSES.has(statusRaw as LinkStatusState)) fail(`${where}.status invalid`);
  const status = statusRaw as LinkStatusState;
  const enabled = bool(o.enabled, `${where}.enabled`);
  const href = strOrNull(o.href, `${where}.href`);
  const reason = strOrNull(o.reason, `${where}.reason`);
  const reasons = strArr(o.reasons, `${where}.reasons`);

  const readyStatus = status === "READY" || status === "VERIFIED";
  if (enabled !== readyStatus) fail(`${where} enabled flag contradicts status ${status}`);
  if (!enabled) {
    if (!reason || !reason.trim()) fail(`${where} disabled link must carry non-empty reason (未接通操作显示原因)`);
    if (href !== null) fail(`${where} disabled link must not expose href`);
  }
  if (href !== null && !isSafeInternalHref(href)) fail(`${where} href is not a controlled internal route or /api/ path`);
  if (enabled && kind === "NAVIGATION" && href === null) fail(`${where} enabled NAVIGATION link requires href`);
  return {id, kind, status, enabled, href, reason, reasons};
}

export function parseModelRef(x: unknown, where = "ref"): ModelRef {
  const o = obj(x, where);
  const projectId = nonEmptyStr(o.project_id, `${where}.project_id`);
  if (projectId.includes("/") || projectId.includes("\\")) fail(`${where}.project_id invalid`);
  const kindRaw = str(o.kind, `${where}.kind`);
  if (kindRaw !== "model" && kindRaw !== "artifact") fail(`${where}.kind invalid`);
  const id = nonEmptyStr(o.id, `${where}.id`);
  const revision = intOrNull(o.revision, `${where}.revision`);
  if (revision !== null && revision < 1) fail(`${where}.revision must be >= 1`);
  const digest = hex64OrNull(o.digest, `${where}.digest`);
  const out: ModelRef = {project_id: projectId, kind: kindRaw, id, revision, digest};
  if (o.asset_id !== undefined && o.asset_id !== null) out.asset_id = hex64(o.asset_id, `${where}.asset_id`);
  return out;
}

function sameRef(a: ModelRef, b: ModelRef): boolean {
  return a.project_id === b.project_id && a.kind === b.kind && a.id === b.id &&
    a.revision === b.revision && a.digest === b.digest && (a.asset_id ?? null) === (b.asset_id ?? null);
}

function parseDtypeBreakdown(x: unknown, where: string): DtypeBreakdown[] {
  if (!Array.isArray(x)) fail(`${where} must be array`);
  return x.map((row, i) => {
    const r = obj(row, `${where}[${i}]`);
    return {dtype: str(r.dtype, `${where}.dtype`), tensor_count: int(r.tensor_count, `${where}.tensor_count`),
            stored_elements: int(r.stored_elements, `${where}.stored_elements`), bytes: int(r.bytes, `${where}.bytes`)};
  });
}

function parseLayer(x: unknown, i: number): LayerSummary {
  const w = `layers.items[${i}]`;
  const o = obj(x, w);
  return {
    index: int(o.index, `${w}.index`), module: nonEmptyStr(o.module, `${w}.module`),
    tensor_count: int(o.tensor_count, `${w}.tensor_count`), stored_elements: int(o.stored_elements, `${w}.stored_elements`),
    payload_bytes: int(o.payload_bytes, `${w}.payload_bytes`), parameter_basis: str(o.parameter_basis, `${w}.parameter_basis`),
    unique_parameters: intOrNull(o.unique_parameters, `${w}.unique_parameters`),
    dtypes: strArr(o.dtypes, `${w}.dtypes`), precision: str(o.precision, `${w}.precision`),
    dtype_breakdown: parseDtypeBreakdown(o.dtype_breakdown, `${w}.dtype_breakdown`),
    categories: numRecord(o.categories, `${w}.categories`),
    expert_elements: int(o.expert_elements, `${w}.expert_elements`),
    shared_expert_elements: int(o.shared_expert_elements, `${w}.shared_expert_elements`),
    non_expert_elements: int(o.non_expert_elements, `${w}.non_expert_elements`),
    observed_expert_count: int(o.observed_expert_count, `${w}.observed_expert_count`),
    expert_observation: str(o.expert_observation, `${w}.expert_observation`),
    shards: strArr(o.shards, `${w}.shards`), missing_tensor_count: int(o.missing_tensor_count, `${w}.missing_tensor_count`),
    complete: bool(o.complete, `${w}.complete`),
  };
}

function parseNonLayer(x: unknown, i: number): NonLayerGroup {
  const w = `layers.non_layer[${i}]`;
  const o = obj(x, w);
  return {
    module: nonEmptyStr(o.module, `${w}.module`), category: str(o.category, `${w}.category`),
    tensor_count: int(o.tensor_count, `${w}.tensor_count`), stored_elements: int(o.stored_elements, `${w}.stored_elements`),
    payload_bytes: int(o.payload_bytes, `${w}.payload_bytes`), dtypes: strArr(o.dtypes, `${w}.dtypes`),
    precision: str(o.precision, `${w}.precision`), dtype_breakdown: parseDtypeBreakdown(o.dtype_breakdown, `${w}.dtype_breakdown`),
    shards: strArr(o.shards, `${w}.shards`),
  };
}

function parseLayers(x: unknown): LayersSection {
  const o = obj(x, "layers");
  if (!Array.isArray(o.items) || !Array.isArray(o.non_layer)) fail("layers.items/non_layer must be arrays");
  const state = str(o.state, "layers.state");
  const complete = bool(o.complete, "layers.complete");
  const items = o.items.map(parseLayer);
  if (complete && state !== "OBSERVED") fail("layers.complete=true requires state OBSERVED");
  if (state === "UNAVAILABLE" && items.length > 0) fail("layers.state UNAVAILABLE must not contain fabricated layer rows");
  return {
    state, basis: str(o.basis, "layers.basis"), items, non_layer: o.non_layer.map(parseNonLayer),
    layer_count: int(o.layer_count, "layers.layer_count"),
    indexed_stored_elements: int(o.indexed_stored_elements, "layers.indexed_stored_elements"),
    non_layer_stored_elements: int(o.non_layer_stored_elements, "layers.non_layer_stored_elements"),
    observed_stored_elements: int(o.observed_stored_elements, "layers.observed_stored_elements"),
    complete, index_verified: boolOrNull(o.index_verified, "layers.index_verified"),
    dtypes: strArr(o.dtypes, "layers.dtypes"), missing_weight_files: strArr(o.missing_weight_files, "layers.missing_weight_files"),
    unlocated_tensor_count: intOrNull(o.unlocated_tensor_count, "layers.unlocated_tensor_count"),
    reasons: strArr(o.reasons, "layers.reasons"),
  };
}

function parseFileItem(x: unknown, i: number): FileItem {
  const w = `files.items[${i}]`;
  const o = obj(x, w);
  return {
    path: nonEmptyStr(o.path, `${w}.path`), name: str(o.name, `${w}.name`), role: str(o.role, `${w}.role`),
    bytes: int(o.bytes, `${w}.bytes`), sha256: hex64OrNull(o.sha256, `${w}.sha256`),
    is_shard: bool(o.is_shard, `${w}.is_shard`),
    present_on_disk: boolOrNull(o.present_on_disk, `${w}.present_on_disk`),
    size_matches: boolOrNull(o.size_matches, `${w}.size_matches`),
    byte_verified: boolOrNull(o.byte_verified, `${w}.byte_verified`),
    link: parseLinkStatus(o.link, `${w}.link`),
  };
}

function parseFiles(x: unknown): FilesSection {
  const o = obj(x, "files");
  if (!Array.isArray(o.items)) fail("files.items must be array");
  return {
    state: str(o.state, "files.state"), path: strOrNull(o.path, "files.path"),
    path_exists: boolOrNull(o.path_exists, "files.path_exists"),
    file_count: int(o.file_count, "files.file_count"), total_bytes: int(o.total_bytes, "files.total_bytes"),
    record_total_bytes: intOrNull(o.record_total_bytes, "files.record_total_bytes"),
    weight_file_count: int(o.weight_file_count, "files.weight_file_count"),
    weight_bytes: int(o.weight_bytes, "files.weight_bytes"),
    weight_files: strArr(o.weight_files, "files.weight_files"), formats: strArr(o.formats, "files.formats"),
    shards: strArr(o.shards, "files.shards"), shard_count: int(o.shard_count, "files.shard_count"),
    expected_shard_count: int(o.expected_shard_count, "files.expected_shard_count"),
    missing_shards: strArr(o.missing_shards, "files.missing_shards"),
    index_status: str(o.index_status, "files.index_status"),
    manifest_digest: hex64OrNull(o.manifest_digest, "files.manifest_digest"),
    items: o.items.map(parseFileItem), reasons: strArr(o.reasons, "files.reasons"),
  };
}

function parseConfigSummary(x: unknown): ModelConfigSummary {
  const o = obj(x, "card.config");
  return {
    basis: str(o.basis, "config.basis"), model_type: strOrNull(o.model_type, "config.model_type"),
    architectures: strArr(o.architectures, "config.architectures"),
    layers: intOrNull(o.layers, "config.layers"), hidden_size: intOrNull(o.hidden_size, "config.hidden_size"),
    intermediate_size: intOrNull(o.intermediate_size, "config.intermediate_size"),
    attention_heads: intOrNull(o.attention_heads, "config.attention_heads"),
    kv_heads: intOrNull(o.kv_heads, "config.kv_heads"), context: intOrNull(o.context, "config.context"),
    vocab_size: intOrNull(o.vocab_size, "config.vocab_size"), torch_dtype: strOrNull(o.torch_dtype, "config.torch_dtype"),
    tie_word_embeddings: boolOrNull(o.tie_word_embeddings, "config.tie_word_embeddings"),
    is_encoder_decoder: boolOrNull(o.is_encoder_decoder, "config.is_encoder_decoder"),
  };
}

function parseStructure(x: unknown): StructureInfo {
  const o = obj(x, "card.structure");
  if (o.unique_parameters !== null) fail("structure.unique_parameters must remain null (not inferred from headers)");
  if (o.active_parameters !== null) fail("structure.active_parameters must remain null (not inferred from headers)");
  if (o.native_load !== "NOT_RUN" || o.runnable !== false || o.training_authorized !== false) {
    fail("structure must never claim native load, runnable or training authorization");
  }
  return {
    family: str(o.family, "structure.family"), structure_known: bool(o.structure_known, "structure.structure_known"),
    scope: str(o.scope, "structure.scope"), state: str(o.state, "structure.state"),
    stored_elements: intOrNull(o.stored_elements, "structure.stored_elements"),
    unique_parameters: null, active_parameters: null,
    parameter_basis: str(o.parameter_basis, "structure.parameter_basis"),
    payload_bytes: intOrNull(o.payload_bytes, "structure.payload_bytes"),
    disk_bytes: int(o.disk_bytes, "structure.disk_bytes"),
    tensor_count: intOrNull(o.tensor_count, "structure.tensor_count"),
    dtypes: strArr(o.dtypes, "structure.dtypes"), non_float_storage: boolOrNull(o.non_float_storage, "structure.non_float_storage"),
    quantized_or_non_float: boolOrNull(o.quantized_or_non_float, "structure.quantized_or_non_float"),
    formats: strArr(o.formats, "structure.formats"), header_ok: bool(o.header_ok, "structure.header_ok"),
    header_error: strOrNull(o.header_error, "structure.header_error"),
    estimated_weight_bytes: numRecord(o.estimated_weight_bytes, "structure.estimated_weight_bytes"),
    native_load: "NOT_RUN", runnable: false, training_authorized: false,
    issues: strArr(o.issues, "structure.issues"),
  };
}

function parseQuantization(x: unknown): QuantizationInfo {
  const o = obj(x, "card.quantization");
  return {
    quantized: boolOrNull(o.quantized, "quantization.quantized"),
    non_float_storage: boolOrNull(o.non_float_storage, "quantization.non_float_storage"),
    state: str(o.state, "quantization.state"), quant_method: strOrNull(o.quant_method, "quantization.quant_method"),
    bits: intOrNull(o.bits, "quantization.bits"), group_size: intOrNull(o.group_size, "quantization.group_size"),
    weight_dtypes: strArr(o.weight_dtypes, "quantization.weight_dtypes"),
    non_float_dtypes: strArr(o.non_float_dtypes, "quantization.non_float_dtypes"),
    non_float_tensor_count: intOrNull(o.non_float_tensor_count, "quantization.non_float_tensor_count"),
    non_float_stored_elements: intOrNull(o.non_float_stored_elements, "quantization.non_float_stored_elements"),
    scales_or_qzeros_present: boolOrNull(o.scales_or_qzeros_present, "quantization.scales_or_qzeros_present"),
    declared_config: dictOrNull(o.declared_config, "quantization.declared_config"),
    quantization_json: dictOrNull(o.quantization_json, "quantization.quantization_json"),
    sources: strArr(o.sources, "quantization.sources"), notes: strArr(o.notes, "quantization.notes"),
  };
}

function parseMoe(x: unknown): MoeInfo {
  const o = obj(x, "card.moe");
  if (o.active_parameters !== null) fail("moe.active_parameters must remain null (never inferred)");
  return {
    is_moe: bool(o.is_moe, "moe.is_moe"), configured_experts: intOrNull(o.configured_experts, "moe.configured_experts"),
    experts_per_token: intOrNull(o.experts_per_token, "moe.experts_per_token"),
    configured_shared_experts: intOrNull(o.configured_shared_experts, "moe.configured_shared_experts"),
    observed_expert_indices: intArr(o.observed_expert_indices, "moe.observed_expert_indices"),
    observed_expert_count: intOrNull(o.observed_expert_count, "moe.observed_expert_count"),
    min_layer_experts: intOrNull(o.min_layer_experts, "moe.min_layer_experts"),
    max_layer_experts: intOrNull(o.max_layer_experts, "moe.max_layer_experts"),
    expert_observation: str(o.expert_observation, "moe.expert_observation"),
    expert_consistency: str(o.expert_consistency, "moe.expert_consistency"),
    active_parameters: null, active_parameters_basis: str(o.active_parameters_basis, "moe.active_parameters_basis"),
    issues: strArr(o.issues, "moe.issues"),
  };
}

function parseAdapter(x: unknown): AdapterInfo | null {
  if (x === null || x === undefined) return null;
  const o = obj(x, "card.adapter");
  return {
    present: bool(o.present, "adapter.present"), peft_type: strOrNull(o.peft_type, "adapter.peft_type"),
    rank: intOrNull(o.rank, "adapter.rank"), lora_alpha: numOrNull(o.lora_alpha, "adapter.lora_alpha"),
    lora_dropout: numOrNull(o.lora_dropout, "adapter.lora_dropout"), bias: strOrNull(o.bias, "adapter.bias"),
    task_type: strOrNull(o.task_type, "adapter.task_type"), target_modules: strArrOrNull(o.target_modules, "adapter.target_modules"),
    base_model_name_or_path: strOrNull(o.base_model_name_or_path, "adapter.base_model_name_or_path"),
    lora_tensor_count: intOrNull(o.lora_tensor_count, "adapter.lora_tensor_count"),
    lora_trainable_elements: intOrNull(o.lora_trainable_elements, "adapter.lora_trainable_elements"),
    parameter_basis: str(o.parameter_basis, "adapter.parameter_basis"),
  };
}

function parseLineageSummary(x: unknown): LineageSummary {
  const o = obj(x, "card.lineage_summary");
  if (!Array.isArray(o.resolved_parent_refs)) fail("lineage_summary.resolved_parent_refs must be array");
  return {
    complete: bool(o.complete, "lineage_summary.complete"), base_state: str(o.base_state, "lineage_summary.base_state"),
    immediate_parent_ref: o.immediate_parent_ref === null ? null : parseModelRef(o.immediate_parent_ref, "lineage_summary.immediate_parent_ref"),
    resolved_parent_refs: o.resolved_parent_refs.map((r, i) => parseModelRef(r, `resolved_parent_refs[${i}]`)),
    resolved_node_count: int(o.resolved_node_count, "lineage_summary.resolved_node_count"),
    missing_parent_count: int(o.missing_parent_count, "lineage_summary.missing_parent_count"),
    rejected_parent_count: int(o.rejected_parent_count, "lineage_summary.rejected_parent_count"),
  };
}

function parseCardIdentity(x: unknown): CardIdentity {
  const o = obj(x, "card.identity");
  return {
    manifest_digest: hex64OrNull(o.manifest_digest, "identity.manifest_digest"),
    config_digest: hex64OrNull(o.config_digest, "identity.config_digest"),
    preview_digest: hex64OrNull(o.preview_digest, "identity.preview_digest"),
    record_digest: hex64OrNull(o.record_digest, "identity.record_digest"),
    artifact_digest: hex64OrNull(o.artifact_digest, "identity.artifact_digest"),
    asset_id: hex64OrNull(o.asset_id, "identity.asset_id"),
  };
}

function parseCard(x: unknown, expectedRef: ModelRef, expectedProject: string): ModelCard {
  const o = obj(x, "card");
  if (o.schema !== MODEL_CARD_SCHEMA) fail("unsupported card schema");
  const ref = parseModelRef(o.ref, "card.ref");
  if (!sameRef(ref, expectedRef)) fail("card.ref does not match detail.ref");
  if (o.project_id !== expectedProject || ref.project_id !== expectedProject) fail("card project mismatch");
  if (o.runnable !== false || o.training_authorized !== false || o.native_load !== "NOT_RUN") {
    fail("card must not claim runnable or training authorization");
  }
  const v = obj(o.verification, "card.verification");
  const ls = parseLineageSummary(o.lineage_summary);
  return {
    schema: MODEL_CARD_SCHEMA, version: str(o.version, "card.version"), project_id: expectedProject, ref,
    record_type: str(o.record_type, "card.record_type"), source_registry: str(o.source_registry, "card.source_registry"),
    model_id: nonEmptyStr(o.model_id, "card.model_id"), name: nonEmptyStr(o.name, "card.name"),
    entity_id: nonEmptyStr(o.entity_id, "card.entity_id"),
    artifact_kind: strOrNull(o.artifact_kind, "card.artifact_kind"),
    artifact_kind_raw: strOrNull(o.artifact_kind_raw, "card.artifact_kind_raw"),
    category: strOrNull(o.category, "card.category"),
    model_type: strOrNull(o.model_type, "card.model_type"), architectures: strArr(o.architectures, "card.architectures"),
    formats: strArr(o.formats, "card.formats"), license: strOrNull(o.license, "card.license"),
    license_source: strOrNull(o.license_source, "card.license_source"),
    license_info: obj(o.license_info, "card.license_info"),
    source: dictOrNull(o.source, "card.source"), source_kind: strOrNull(o.source_kind, "card.source_kind"),
    commit: strOrNull(o.commit, "card.commit"), source_revision: strOrNull(o.source_revision, "card.source_revision"),
    state: strOrNull(o.state, "card.state"), usable: boolOrNull(o.usable, "card.usable"),
    availability: strOrNull(o.availability, "card.availability"), bytes_verified: bool(o.bytes_verified, "card.bytes_verified"),
    verification: {checked: bool(v.checked, "card.verification.checked"), state: str(v.state, "card.verification.state"),
                   issues: strArr(v.issues, "card.verification.issues"), rechecked: bool(v.rechecked, "card.verification.rechecked")},
    identity: parseCardIdentity(o.identity), config: parseConfigSummary(o.config), structure: parseStructure(o.structure),
    quantization: parseQuantization(o.quantization), moe: parseMoe(o.moe), adapter: parseAdapter(o.adapter),
    lineage_summary: ls, runnable: false, training_authorized: false,
    native_load: str(o.native_load, "card.native_load"), card_digest: hex64(o.card_digest, "card.card_digest"),
  };
}

function assertAcyclicEdges(edges: LineageEdge[]): void {
  const adj = new Map<string, string[]>();
  for (const e of edges) adj.set(e.from, [...(adj.get(e.from) ?? []), e.to]);
  const state = new Map<string, number>(); // 0 unvisited, 1 visiting, 2 done
  const visit = (n: string) => {
    const st = state.get(n) ?? 0;
    if (st === 1) fail("lineage.edges must form a DAG (cycle detected)");
    if (st === 2) return;
    state.set(n, 1);
    for (const nxt of adj.get(n) ?? []) visit(nxt);
    state.set(n, 2);
  };
  for (const n of adj.keys()) visit(n);
}

function parseLineage(x: unknown, expectedRef: ModelRef, expectedProject: string): ModelLineage {
  const o = obj(x, "lineage");
  if (o.schema !== MODEL_LINEAGE_SCHEMA) fail("unsupported lineage schema");
  if (o.project_id !== expectedProject || o.runnable !== false || o.training_authorized !== false) fail("lineage scope/runnable invalid");
  const rootRef = parseModelRef(o.root_ref, "lineage.root_ref");
  if (!sameRef(rootRef, expectedRef)) fail("lineage.root_ref must match detail.ref");

  const rawNodes = o.nodes;
  if (!Array.isArray(rawNodes) || !rawNodes.length) fail("lineage.nodes must be non-empty array");
  const nodes: LineageNode[] = rawNodes.map((rn, i) => {
    const n = obj(rn, `lineage.nodes[${i}]`);
    const resolved = bool(n.resolved, "node.resolved");
    const ref = n.ref === null ? null : parseModelRef(n.ref, `node[${i}].ref`);
    if (resolved !== (ref !== null)) fail(`node[${i}] resolved flag contradicts presence of ref (缺父不得伪造 ref)`);
    return {
      node_id: nonEmptyStr(n.node_id, "node.node_id"), ref, resolved, state: str(n.state, "node.state"),
      label: nonEmptyStr(n.label, "node.label"), model_id: strOrNull(n.model_id, "node.model_id"),
      artifact_kind: strOrNull(n.artifact_kind, "node.artifact_kind"), revision: intOrNull(n.revision, "node.revision"),
      digest: hex64OrNull(n.digest, "node.digest"), declared_base: strOrNull(n.declared_base, "node.declared_base"),
      depth: int(n.depth, "node.depth"), reasons: strArr(n.reasons, "node.reasons"), cycle: bool(n.cycle, "node.cycle"),
    };
  });
  const nodeMap = new Map<string, LineageNode>();
  for (const n of nodes) {
    if (nodeMap.has(n.node_id)) fail(`duplicate lineage node_id ${n.node_id}`);
    nodeMap.set(n.node_id, n);
  }

  const rawEdges = o.edges;
  if (!Array.isArray(rawEdges)) fail("lineage.edges must be array");
  const edges: LineageEdge[] = rawEdges.map((re, i) => {
    const e = obj(re, `lineage.edges[${i}]`);
    const from = nonEmptyStr(e.from, "edge.from"), to = nonEmptyStr(e.to, "edge.to");
    if (!nodeMap.has(from) || !nodeMap.has(to)) fail(`edge[${i}] references unknown node`);
    const resolved = bool(e.resolved, "edge.resolved");
    const state = str(e.state, "edge.state");
    if (resolved !== (state === "RESOLVED")) fail(`edge[${i}] state/resolved mismatch`);
    if (state !== "RESOLVED" && state !== "MISSING") fail(`edge[${i}] unsupported state`);
    const target = nodeMap.get(to)!;
    if (resolved && !target.resolved) fail(`edge[${i}] marked RESOLVED points to unresolved node (错误基模防护)`);
    if (!resolved && target.resolved) fail(`edge[${i}] MISSING edge points to resolved node`);
    return {
      edge_id: nonEmptyStr(e.edge_id, "edge.edge_id"), from, to, state, resolved,
      required: bool(e.required, "edge.required"), basis: str(e.basis, "edge.basis"),
      transform: strOrNull(e.transform, "edge.transform"), run_id: strOrNull(e.run_id, "edge.run_id"),
      task_id: strOrNull(e.task_id, "edge.task_id"), recipe_digest: hex64OrNull(e.recipe_digest, "edge.recipe_digest"),
      reasons: strArr(e.reasons, "edge.reasons"),
    };
  });
  assertAcyclicEdges(edges);

  const rawRejected = o.rejected_edges;
  if (!Array.isArray(rawRejected)) fail("lineage.rejected_edges must be array");
  const rejected_edges: RejectedEdge[] = rawRejected.map((rr, i) => {
    const r = obj(rr, `lineage.rejected_edges[${i}]`);
    if (r.state !== "REJECTED" || r.resolved !== false) fail(`rejected_edges[${i}] must have state REJECTED and resolved false`);
    const from = nonEmptyStr(r.from, "rejected.from");
    if (!nodeMap.has(from)) fail(`rejected_edges[${i}].from unknown node`);
    let candidate: RejectedEdge["candidate"] = null;
    if (r.candidate !== null && r.candidate !== undefined) {
      const c = obj(r.candidate, "rejected.candidate");
      candidate = {
        id: strOrNull(c.id, "candidate.id"), model_id: strOrNull(c.model_id, "candidate.model_id"),
        artifact_kind: strOrNull(c.artifact_kind, "candidate.artifact_kind"),
        revision: intOrNull(c.revision, "candidate.revision"), digest: hex64OrNull(c.digest, "candidate.digest"),
        asset_id: hex64OrNull(c.asset_id, "candidate.asset_id"),
      };
    }
    return {
      edge_id: nonEmptyStr(r.edge_id, "rejected.edge_id"), from,
      candidate_ref: r.candidate_ref === null ? null : parseModelRef(r.candidate_ref, "rejected.candidate_ref"),
      candidate, state: "REJECTED", resolved: false,
      reasons: strArr(r.reasons, "rejected.reasons"), message: nonEmptyStr(r.message, "rejected.message"),
    };
  });

  const rootNodeId = nonEmptyStr(o.root_node_id, "lineage.root_node_id");
  if (!nodeMap.has(rootNodeId)) fail("lineage.root_node_id not in nodes");

  const rawIp = obj(o.immediate_parent, "lineage.immediate_parent");
  const ipResolved = bool(rawIp.resolved, "immediate_parent.resolved");
  const ipRef = rawIp.ref === null ? null : parseModelRef(rawIp.ref, "immediate_parent.ref");
  if (ipResolved !== (ipRef !== null)) fail("immediate_parent resolved/ref mismatch");
  const immediate_parent: ImmediateParent = {state: str(rawIp.state, "immediate_parent.state"), resolved: ipResolved, ref: ipRef, reasons: strArr(rawIp.reasons, "immediate_parent.reasons")};

  const rawBm = obj(o.base_model, "lineage.base_model");
  const bmResolved = bool(rawBm.resolved, "base_model.resolved");
  const bmRef = rawBm.ref === null ? null : parseModelRef(rawBm.ref, "base_model.ref");
  if (bmResolved !== (bmRef !== null)) fail("base_model resolved/ref mismatch");
  const base_model: BaseModelBinding = {
    state: str(rawBm.state, "base_model.state"), resolved: bmResolved, ref: bmRef,
    declared: strOrNull(rawBm.declared, "base_model.declared"), reasons: strArr(rawBm.reasons, "base_model.reasons"),
  };

  const baseState = str(o.base_state, "lineage.base_state");
  const baseRef = o.base_ref === null ? null : parseModelRef(o.base_ref, "lineage.base_ref");
  if ((baseState === "MISSING_PARENT" || baseState === "REJECTED_WRONG_BASE") && (baseRef !== null || base_model.ref !== null)) {
    fail("missing or rejected base must not expose a base_ref (缺父/错基模不得绑定基模)");
  }
  const complete = bool(o.complete, "lineage.complete");
  const cycles = strListArr(o.cycles, "lineage.cycles");
  if (complete && (edges.some(e => !e.resolved) || rejected_edges.length > 0 || cycles.length > 0)) {
    fail("lineage.complete=true contradicts unresolved/rejected edges or cycles");
  }

  return {
    schema: MODEL_LINEAGE_SCHEMA, version: str(o.version, "lineage.version"), project_id: expectedProject,
    root_ref: rootRef, root_node_id: rootNodeId, nodes, edges, rejected_edges,
    chain: strArr(o.chain, "lineage.chain"), root_to_base: strArr(o.root_to_base, "lineage.root_to_base"),
    complete, requires_parent: bool(o.requires_parent, "lineage.requires_parent"), base_state: baseState,
    base_ref: baseRef, base_model, immediate_parent,
    declared_base: strOrNull(o.declared_base, "lineage.declared_base"),
    declared_base_source: strOrNull(o.declared_base_source, "lineage.declared_base_source"),
    cycles, unresolved_candidates: (Array.isArray(o.unresolved_candidates) ? o.unresolved_candidates : []).map((r, i) => parseModelRef(r, `unresolved_candidates[${i}]`)),
    issues: strArr(o.issues, "lineage.issues"), runnable: false, training_authorized: false,
    lineage_digest: hex64(o.lineage_digest, "lineage.lineage_digest"),
  };
}

function parseProducingSource(raw: unknown, label: string): ProducingSource | null {
  if (raw === undefined || raw === null) return null;
  const r = obj(raw, label);
  return {
    run_id: strOrNull(r.run_id, `${label}.run_id`), winner: strOrNull(r.winner, `${label}.winner`),
    selection: strOrNull(r.selection, `${label}.selection`),
  };
}

function parseTraining(x: unknown): TrainingInfo {
  const o = obj(x, "training");
  if (o.runnable !== false || o.training_authorized !== false) fail("training must not grant runnable/training_authorized");
  if (!Array.isArray(o.items) || !Array.isArray(o.producing)) fail("training items/producing must be arrays");
  const items: TrainingItem[] = o.items.map((it, i) => {
    const w = `training.items[${i}]`;
    const r = obj(it, w);
    return {
      run_id: strOrNull(r.run_id, `${w}.run_id`), plan_id: strOrNull(r.plan_id, `${w}.plan_id`),
      stage_id: strOrNull(r.stage_id, `${w}.stage_id`), method: strOrNull(r.method, `${w}.method`),
      state: strOrNull(r.state, `${w}.state`), parameters: dictOrNull(r.parameters, `${w}.parameters`),
      parameters_digest: hex64OrNull(r.parameters_digest, `${w}.parameters_digest`),
      recipe_digest: hex64OrNull(r.recipe_digest, `${w}.recipe_digest`),
      dataset_digest: hex64OrNull(r.dataset_digest, `${w}.dataset_digest`),
      evaluation_digest: hex64OrNull(r.evaluation_digest, `${w}.evaluation_digest`),
      receipt_verified: bool(r.receipt_verified, `${w}.receipt_verified`), source: str(r.source, `${w}.source`),
      link: parseLinkStatus(r.link, `${w}.link`),
    };
  });
  const producing: ProducingTransform[] = o.producing.map((p, i) => {
    const r = obj(p, `training.producing[${i}]`);
    return {
      transform: strOrNull(r.transform, "producing.transform"),
      parent_ref: r.parent_ref === null ? null : parseModelRef(r.parent_ref, "producing.parent_ref"),
      run_id: strOrNull(r.run_id, "producing.run_id"), task_id: strOrNull(r.task_id, "producing.task_id"),
      recipe_digest: hex64OrNull(r.recipe_digest, "producing.recipe_digest"),
      source: parseProducingSource(r.source, `producing[${i}].source`),
    };
  });
  return {
    state: str(o.state, "training.state"), method: strOrNull(o.method, "training.method"),
    hyperparameters: dictOrNull(o.hyperparameters, "training.hyperparameters"),
    hyperparameters_source: strOrNull(o.hyperparameters_source, "training.hyperparameters_source"),
    producing, items, recipe_digest: hex64OrNull(o.recipe_digest, "training.recipe_digest"),
    reasons: strArr(o.reasons, "training.reasons"), runnable: false, training_authorized: false,
  };
}

function parseData(x: unknown): DataInfo {
  const o = obj(x, "data");
  if (!Array.isArray(o.items)) fail("data.items must be array");
  const items: DataItem[] = o.items.map((it, i) => {
    const w = `data.items[${i}]`;
    const r = obj(it, w);
    let ref: DataItem["ref"] = null;
    if (r.ref !== null && r.ref !== undefined) {
      const rf = obj(r.ref, `${w}.ref`);
      ref = {project_id: nonEmptyStr(rf.project_id, `${w}.ref.project_id`), kind: str(rf.kind, `${w}.ref.kind`),
             id: nonEmptyStr(rf.id, `${w}.ref.id`), revision: intOrNull(rf.revision, `${w}.ref.revision`),
             digest: hex64OrNull(rf.digest, `${w}.ref.digest`)};
    }
    return {
      id: strOrNull(r.id, `${w}.id`), project_id: nonEmptyStr(r.project_id, `${w}.project_id`),
      revision: intOrNull(r.revision, `${w}.revision`), digest: hex64OrNull(r.digest, `${w}.digest`),
      name: strOrNull(r.name, `${w}.name`), role: strOrNull(r.role, `${w}.role`),
      direction: strOrNull(r.direction, `${w}.direction`), admission: str(r.admission, `${w}.admission`),
      ref, status: str(r.status, `${w}.status`), source: str(r.source, `${w}.source`),
      reasons: strArr(r.reasons, `${w}.reasons`), link: parseLinkStatus(r.link, `${w}.link`),
    };
  });
  return {state: str(o.state, "data.state"), items, admission: strOrNull(o.admission, "data.admission"), reasons: strArr(o.reasons, "data.reasons")};
}

function parseEvaluation(x: unknown): EvaluationInfo {
  const o = obj(x, "evaluation");
  if (o.quality_qualified !== false) fail("evaluation.quality_qualified must be false (detail never auto-qualifies)");
  if (!Array.isArray(o.items)) fail("evaluation.items must be array");
  const items: EvaluationItem[] = o.items.map((it, i) => {
    const w = `evaluation.items[${i}]`;
    const r = obj(it, w);
    return {
      id: strOrNull(r.id, `${w}.id`), digest: hex64OrNull(r.digest, `${w}.digest`),
      evaluation_digest: hex64OrNull(r.evaluation_digest, `${w}.evaluation_digest`),
      evaluation_status: str(r.evaluation_status, `${w}.evaluation_status`),
      quality_status: str(r.quality_status, `${w}.quality_status`),
      training_status: strOrNull(r.training_status, `${w}.training_status`),
      comparable: boolOrNull(r.comparable, `${w}.comparable`), namespace: strOrNull(r.namespace, `${w}.namespace`),
      protocol_digest: hex64OrNull(r.protocol_digest, `${w}.protocol_digest`), run_id: strOrNull(r.run_id, `${w}.run_id`),
      metrics: dictOrNull(r.metrics, `${w}.metrics`), receipt_verified: bool(r.receipt_verified, `${w}.receipt_verified`),
      source: str(r.source, `${w}.source`), reasons: strArr(r.reasons, `${w}.reasons`),
      link: parseLinkStatus(r.link, `${w}.link`),
    };
  });
  return {state: str(o.state, "evaluation.state"), evaluation_digests: strArr(o.evaluation_digests, "evaluation.evaluation_digests"),
          items, reasons: strArr(o.reasons, "evaluation.reasons"), quality_qualified: false};
}

function parseVersions(x: unknown): VersionsInfo {
  const o = obj(x, "versions");
  if (!Array.isArray(o.items)) fail("versions.items must be array");
  const items: VersionItem[] = o.items.map((it, i) => {
    const w = `versions.items[${i}]`;
    const r = obj(it, w);
    return {
      ref: parseModelRef(r.ref, `${w}.ref`), model_id: nonEmptyStr(r.model_id, `${w}.model_id`),
      artifact_kind: strOrNull(r.artifact_kind, `${w}.artifact_kind`), commit: strOrNull(r.commit, `${w}.commit`),
      source_revision: strOrNull(r.source_revision, `${w}.source_revision`), state: strOrNull(r.state, `${w}.state`),
      is_current: bool(r.is_current, `${w}.is_current`), is_requested: bool(r.is_requested, `${w}.is_requested`),
      created_at: strOrNull(r.created_at, `${w}.created_at`), href: str(r.href, `${w}.href`),
      link: parseLinkStatus(r.link, `${w}.link`),
    };
  });
  return {state: str(o.state, "versions.state"), current_revision: intOrNull(o.current_revision, "versions.current_revision"),
          items, reasons: strArr(o.reasons, "versions.reasons")};
}

function parseTrial(x: unknown, card: ModelCard): TrialInfo {
  const o = obj(x, "trial");
  if (o.runnable !== false || o.training_authorized !== false || o.selected_model_qualified !== false) {
    fail("trial must never claim runnable, training_authorized or selected_model_qualified");
  }
  if (!Array.isArray(o.receipts) || !Array.isArray(o.rejected_receipts)) fail("trial receipts arrays required");
  const receipts: TrialReceiptItem[] = o.receipts.map((it, i) => {
    const w = `trial.receipts[${i}]`;
    const r = obj(it, w);
    if (r.finite !== true || r.selected_model_qualified !== false || r.scope !== "ARTIFACT_NATIVE_RELOAD") {
      fail(`${w} must be finite reload probe with selected_model_qualified=false`);
    }
    const shape = intArr(r.logits_shape, `${w}.logits_shape`);
    if (!shape.length || shape.some(v => v <= 0)) fail(`${w}.logits_shape must contain positive ints`);
    const assetId = hex64OrNull(r.asset_id, `${w}.asset_id`);
    if (card.record_type === "ARTIFACT" && card.identity.asset_id && assetId !== card.identity.asset_id) {
      fail(`${w} receipt asset_id belongs to another model (试用回执身份不符)`);
    }
    return {
      receipt_digest: hex64(r.receipt_digest, `${w}.receipt_digest`), scope: "ARTIFACT_NATIVE_RELOAD",
      format: strOrNull(r.format, `${w}.format`), asset_id: assetId,
      artifact_digest: hex64OrNull(r.artifact_digest, `${w}.artifact_digest`), finite: true, logits_shape: shape,
      mode: strOrNull(r.mode, `${w}.mode`), process_isolated: boolOrNull(r.process_isolated, `${w}.process_isolated`),
      server_pid: intOrNull(r.server_pid, `${w}.server_pid`), child_pid: intOrNull(r.child_pid, `${w}.child_pid`),
      selected_model_qualified: false, receipt: obj(r.receipt, `${w}.receipt`),
    };
  });
  const rejected_receipts: RejectedReceipt[] = o.rejected_receipts.map((it, i) => {
    const r = obj(it, `trial.rejected_receipts[${i}]`);
    return {reasons: strArr(r.reasons, "rejected.reasons"), receipt_digest: hex64OrNull(r.receipt_digest, "rejected.receipt_digest"),
            asset_id: hex64OrNull(r.asset_id, "rejected.asset_id")};
  });
  return {
    state: str(o.state, "trial.state"), link: parseLinkStatus(o.link, "trial.link"), receipts, rejected_receipts,
    runnable: false, training_authorized: false, selected_model_qualified: false, reasons: strArr(o.reasons, "trial.reasons"),
  };
}

function parseExport(x: unknown): ExportInfo {
  const o = obj(x, "export");
  if (!Array.isArray(o.items)) fail("export.items must be array");
  const items: ExportItem[] = o.items.map((it, i) => {
    const w = `export.items[${i}]`;
    const r = obj(it, w);
    if (r.current_bytes_rechecked !== false) fail(`${w}.current_bytes_rechecked must be false unless verified`);
    return {
      export_id: nonEmptyStr(r.export_id, `${w}.export_id`), run_id: strOrNull(r.run_id, `${w}.run_id`),
      stage_id: strOrNull(r.stage_id, `${w}.stage_id`), arm: strOrNull(r.arm, `${w}.arm`),
      path: strOrNull(r.path, `${w}.path`), format: strOrNull(r.format, `${w}.format`),
      kind: strOrNull(r.kind, `${w}.kind`), artifact_digest: hex64OrNull(r.artifact_digest, `${w}.artifact_digest`),
      artifact_status: str(r.artifact_status, `${w}.artifact_status`), export_verified: bool(r.export_verified, `${w}.export_verified`),
      receipt_verified: bool(r.receipt_verified, `${w}.receipt_verified`), current_bytes_rechecked: false,
      source: str(r.source, `${w}.source`), link: parseLinkStatus(r.link, `${w}.link`),
      reasons: strArr(r.reasons, `${w}.reasons`),
    };
  });
  return {
    state: str(o.state, "export.state"), link: parseLinkStatus(o.link, "export.link"), items,
    available_count: int(o.available_count, "export.available_count"), reasons: strArr(o.reasons, "export.reasons"),
  };
}

export interface ParseModelDetailOptions {
  projectId?: string;
  expectedId?: string;
  expectedRevision?: number;
  expectedDigest?: string;
}

export function parseModelDetail(x: unknown, opts?: ParseModelDetailOptions): ModelDetail {
  const o = obj(x, "detail");
  if (o.schema !== MODEL_DETAIL_SCHEMA) fail("unsupported model detail schema");
  if (o.version !== MODEL_LINEAGE_VERSION) fail("unsupported model detail version");
  if (o.runnable !== false || o.training_authorized !== false || o.native_load !== "NOT_RUN") {
    fail("model detail must not claim runnable, training_authorized or native load");
  }
  const ref = parseModelRef(o.ref, "ref");
  const projectId = nonEmptyStr(o.project_id, "project_id");
  if (ref.project_id !== projectId) fail("detail ref project_id mismatch");
  if (opts?.projectId !== undefined && projectId !== opts.projectId) fail("跨项目模型详情响应被拒绝");
  if (opts?.expectedId !== undefined && ref.id !== opts.expectedId) fail("详情响应 ref.id 与请求深链 ID 不一致");
  if (opts?.expectedRevision !== undefined && ref.revision !== opts.expectedRevision) fail("详情响应 revision 与请求版本不一致");
  if (opts?.expectedDigest !== undefined && ref.digest !== opts.expectedDigest.toLowerCase()) fail("详情响应 digest 与请求摘要钉不一致");

  const card = parseCard(o.card, ref, projectId);
  const lineage = parseLineage(o.lineage, ref, projectId);
  if (card.lineage_summary.base_state !== lineage.base_state || card.lineage_summary.complete !== lineage.complete) {
    fail("card.lineage_summary does not match lineage summary");
  }
  const lo = obj(o.links, "links");
  const links: ModelDetailLinks = {
    trial: parseLinkStatus(lo.trial, "links.trial"), export: parseLinkStatus(lo.export, "links.export"),
    compare: parseLinkStatus(lo.compare, "links.compare"), train: parseLinkStatus(lo.train, "links.train"),
    parent: parseLinkStatus(lo.parent, "links.parent"),
  };
  return {
    schema: MODEL_DETAIL_SCHEMA, version: MODEL_LINEAGE_VERSION, project_id: projectId, ref,
    card, lineage, layers: parseLayers(o.layers), files: parseFiles(o.files), training: parseTraining(o.training),
    data: parseData(o.data), evaluation: parseEvaluation(o.evaluation), versions: parseVersions(o.versions),
    trial: parseTrial(o.trial, card), export: parseExport(o.export), links,
    issues: strArr(o.issues, "issues"), native_load: "NOT_RUN", runnable: false, training_authorized: false,
    detail_digest: hex64(o.detail_digest, "detail_digest"),
  };
}

export function parseModelSummary(x: unknown): ModelSummary {
  const o = obj(x, "summary");
  if (o.runnable !== false || o.training_authorized !== false) fail("summary must not claim runnable/training_authorized");
  return {
    schema: str(o.schema, "summary.schema"), project_id: nonEmptyStr(o.project_id, "summary.project_id"),
    ref: parseModelRef(o.ref, "summary.ref"), model_id: nonEmptyStr(o.model_id, "summary.model_id"),
    name: nonEmptyStr(o.name, "summary.name"), artifact_kind: strOrNull(o.artifact_kind, "summary.artifact_kind"),
    artifact_kind_raw: strOrNull(o.artifact_kind_raw, "summary.artifact_kind_raw"),
    model_type: strOrNull(o.model_type, "summary.model_type"), architectures: strArr(o.architectures, "summary.architectures"),
    state: strOrNull(o.state, "summary.state"), usable: boolOrNull(o.usable, "summary.usable"),
    availability: strOrNull(o.availability, "summary.availability"),
    is_current: boolOrNull(o.is_current, "summary.is_current"), license: strOrNull(o.license, "summary.license"),
    commit: strOrNull(o.commit, "summary.commit"), source_kind: strOrNull(o.source_kind, "summary.source_kind"),
    source_locator: strOrNull(o.source_locator, "summary.source_locator"),
    file_count: int(o.file_count, "summary.file_count"), total_bytes: int(o.total_bytes, "summary.total_bytes"),
    weight_bytes: int(o.weight_bytes, "summary.weight_bytes"), formats: strArr(o.formats, "summary.formats"),
    stored_elements: intOrNull(o.stored_elements, "summary.stored_elements"), dtypes: strArr(o.dtypes, "summary.dtypes"),
    quantized: boolOrNull(o.quantized, "summary.quantized"), quantized_basis: str(o.quantized_basis, "summary.quantized_basis"),
    detail_href: str(o.detail_href, "summary.detail_href"), link: parseLinkStatus(o.link, "summary.link"),
    runnable: false, training_authorized: false,
  };
}

/**
 * Convert a 02A ModelRevision snapshot (`ModelRevision.to_dict()`, as currently returned
 * by `GET /models` and `service.model_revisions`) into a ModelSummary list row.
 * Never reads weight headers from disk; summary element counts come from header_summary.
 */
export function summaryFromModelRevisionSnapshot(x: unknown): ModelSummary {
  const o = obj(x, "modelRevisionSnapshot");
  if (o.kind !== "model" || typeof o.id !== "string" || typeof o.model_id !== "string" ||
      typeof o.project_id !== "string" || typeof o.revision !== "number" || !Number.isInteger(o.revision) || o.revision < 1) {
    fail("snapshot is not a ModelRevision.to_dict() record");
  }
  const hs = o.header_summary && typeof o.header_summary === "object" && !Array.isArray(o.header_summary)
    ? o.header_summary as Dict : null;
  const headerOk = hs?.ok === true;
  const src = o.source && typeof o.source === "object" && !Array.isArray(o.source) ? o.source as Dict : null;
  const files = Array.isArray(o.files) ? o.files.filter(f => f && typeof f === "object") as Dict[] : [];
  const sumBytes = (roleOnly: boolean) => files.reduce((acc, f) => {
    if (roleOnly && f.role !== "weights") return acc;
    return acc + (typeof f.bytes === "number" && Number.isFinite(f.bytes) ? f.bytes : 0);
  }, 0);
  const candidate: Record<string, unknown> = {
    schema: "xmodel-ext-model-summary-v1",
    project_id: o.project_id,
    ref: {
      project_id: o.project_id, kind: "model", id: o.id,
      revision: o.revision, digest: o.digest ?? null,
    },
    model_id: o.model_id, name: o.model_id,
    artifact_kind: o.artifact_kind ?? null, artifact_kind_raw: o.artifact_kind ?? null,
    model_type: o.model_type ?? null,
    architectures: Array.isArray(o.architectures) ? o.architectures : [],
    state: o.state ?? null, usable: o.usable ?? null, availability: o.availability ?? null,
    is_current: true,
    license: o.license ?? null, commit: o.commit ?? null,
    source_kind: o.source_kind ?? null, source_locator: src && typeof src.locator === "string" ? src.locator : null,
    file_count: typeof o.file_count === "number" ? o.file_count : files.length,
    total_bytes: typeof o.total_bytes === "number" ? o.total_bytes : sumBytes(false),
    weight_bytes: typeof o.weight_bytes === "number" ? o.weight_bytes : sumBytes(true),
    formats: Array.isArray(o.formats) ? o.formats : [],
    stored_elements: headerOk && typeof hs?.stored_elements === "number" ? hs.stored_elements : null,
    dtypes: headerOk && Array.isArray(hs?.dtypes) ? hs.dtypes : [],
    quantized: o.artifact_kind === "QUANTIZED", quantized_basis: "ARTIFACT_KIND",
    detail_href: modelDetailHash({
      projectId: o.project_id, id: o.id, kind: "model",
      revision: o.revision, digest: typeof o.digest === "string" ? o.digest : null,
    }),
    link: {
      id: "model", kind: "NAVIGATION", status: "READY", enabled: true,
      href: modelDetailHash({
        projectId: o.project_id, id: o.id, kind: "model",
        revision: o.revision, digest: typeof o.digest === "string" ? o.digest : null,
      }),
      reason: null, reasons: [],
    },
    runnable: false, training_authorized: false,
  };
  return parseModelSummary(candidate);
}

export function parseStructureComparison(x: unknown): StructureComparison {
  const o = obj(x, "comparison");
  if (o.schema !== MODEL_COMPARISON_SCHEMA) fail("unsupported comparison schema");
  const side = (v: unknown, where: string) => {
    const s = obj(v, where);
    return {ref: parseModelRef(s.ref, `${where}.ref`), model_id: nonEmptyStr(s.model_id, `${where}.model_id`),
            artifact_kind: strOrNull(s.artifact_kind, `${where}.artifact_kind`)};
  };
  const cfRaw = obj(o.config, "comparison.config");
  const config: Record<string, ConfigComparisonField> = {};
  for (const [k, v] of Object.entries(cfRaw)) {
    const c = obj(v, `comparison.config.${k}`);
    const lv = c.left, rv = c.right;
    if ((lv !== null && typeof lv !== "string" && typeof lv !== "number") || (rv !== null && typeof rv !== "string" && typeof rv !== "number")) {
      fail(`comparison.config.${k} invalid scalar`);
    }
    config[k] = {left: lv as string | number | null, right: rv as string | number | null, changed: boolOrNull(c.changed, "config.changed")};
  }
  const fam = obj(o.family, "comparison.family");
  const q = obj(o.quantization, "comparison.quantization");
  const m = obj(o.moe, "comparison.moe");
  const se = obj(o.stored_elements, "comparison.stored_elements");
  const ly = obj(o.layers, "comparison.layers");
  if (!Array.isArray(ly.items)) fail("comparison.layers.items must be array");
  const items: ComparisonLayerItem[] = ly.items.map((it, i) => {
    const w = `comparison.layers.items[${i}]`;
    const r = obj(it, w);
    return {
      index: int(r.index, `${w}.index`), state: str(r.state, `${w}.state`) as ComparisonLayerItem["state"],
      match_basis: strOrNull(r.match_basis, `${w}.match_basis`) as ComparisonLayerItem["match_basis"],
      left_module: strOrNull(r.left_module, `${w}.left_module`), right_module: strOrNull(r.right_module, `${w}.right_module`),
      left_stored_elements: intOrNull(r.left_stored_elements, `${w}.left_stored_elements`),
      right_stored_elements: intOrNull(r.right_stored_elements, `${w}.right_stored_elements`),
      delta_stored_elements: intOrNull(r.delta_stored_elements, `${w}.delta_stored_elements`),
      left_precision: strOrNull(r.left_precision, `${w}.left_precision`), right_precision: strOrNull(r.right_precision, `${w}.right_precision`),
      dtypes_changed: boolOrNull(r.dtypes_changed, `${w}.dtypes_changed`), elements_changed: boolOrNull(r.elements_changed, `${w}.elements_changed`),
      left_expert_count: intOrNull(r.left_expert_count, `${w}.left_expert_count`), right_expert_count: intOrNull(r.right_expert_count, `${w}.right_expert_count`),
    };
  });
  return {
    schema: MODEL_COMPARISON_SCHEMA, version: str(o.version, "comparison.version"),
    left: side(o.left, "comparison.left"), right: side(o.right, "comparison.right"),
    cross_project: bool(o.cross_project, "comparison.cross_project"), comparable: bool(o.comparable, "comparison.comparable"),
    reasons: strArr(o.reasons, "comparison.reasons"),
    family: {left: str(fam.left, "family.left"), right: str(fam.right, "family.right"), same: bool(fam.same, "family.same")},
    config,
    quantization: {
      left_bits: intOrNull(q.left_bits, "q.left_bits"), right_bits: intOrNull(q.right_bits, "q.right_bits"),
      bits_changed: boolOrNull(q.bits_changed, "q.bits_changed"), left_method: strOrNull(q.left_method, "q.left_method"),
      right_method: strOrNull(q.right_method, "q.right_method"), left_quantized: boolOrNull(q.left_quantized, "q.left_quantized"),
      right_quantized: boolOrNull(q.right_quantized, "q.right_quantized"),
    },
    moe: {
      left_experts: intOrNull(m.left_experts, "moe.left_experts"), right_experts: intOrNull(m.right_experts, "moe.right_experts"),
      experts_changed: boolOrNull(m.experts_changed, "moe.experts_changed"), left_top_k: intOrNull(m.left_top_k, "moe.left_top_k"),
      right_top_k: intOrNull(m.right_top_k, "moe.right_top_k"), top_k_changed: boolOrNull(m.top_k_changed, "moe.top_k_changed"),
    },
    stored_elements: {left: intOrNull(se.left, "se.left"), right: intOrNull(se.right, "se.right"), delta: intOrNull(se.delta, "se.delta")},
    layers: {
      matched_by: str(ly.matched_by, "layers.matched_by"), common_count: int(ly.common_count, "layers.common_count"),
      only_left: intArr(ly.only_left, "layers.only_left"), only_right: intArr(ly.only_right, "layers.only_right"),
      changed_count: int(ly.changed_count, "layers.changed_count"), items,
    },
    parameter_note: str(o.parameter_note, "comparison.parameter_note"),
  };
}

// ---------------------------------------------------------------------------
// Pure view-model helpers and local structure comparison (parity with Python).
// ---------------------------------------------------------------------------

export function formatInt(n: number | null | undefined): string {
  return typeof n === "number" && Number.isFinite(n) && Number.isInteger(n) ? String(n) : "未知";
}

export function formatBytes(n: number | null | undefined): string {
  if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return "未知";
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(2)} KiB`;
  if (n < 1073741824) return `${(n / 1048576).toFixed(2)} MiB`;
  return `${(n / 1073741824).toFixed(2)} GiB`;
}

export function shortDigest(d: string | null | undefined): string {
  return d ? d.slice(0, 12) : "—";
}

export function kindLabel(kind: string | null | undefined): string {
  switch (kind) {
    case "BASE_WEIGHTS": return "基础权重";
    case "ADAPTER": return "Adapter";
    case "MERGED": return "合并模型";
    case "QUANTIZED": return "量化模型";
    case "PRUNED": return "剪枝模型";
    case "CHECKPOINT": return "检查点";
    default: return "未知类型";
  }
}

export function familyLabel(family: string | null | undefined): string {
  if (family === "MOE") return "MoE（专家混合）";
  if (family === "DENSE_OR_UNSPECIFIED") return "稠密或未声明专家";
  return "结构家族未知";
}

export function baseStateLabel(state: string): string {
  switch (state) {
    case "ROOT_BASE": return "自身即基座权重";
    case "RESOLVED": return "基模已解析";
    case "MISSING_PARENT": return "缺父模型（未替代基模）";
    case "REJECTED_WRONG_BASE": return "已拒绝错误基模";
    case "NOT_RECORDED": return "父来源未记录";
    default: return state || "未知";
  }
}

export function boolText(v: boolean | null | undefined): string {
  return v === true ? "是" : v === false ? "否" : "未知";
}

export function jsonPreview(v: unknown, max = 160): string {
  if (v === null || v === undefined) return "未知";
  const s = typeof v === "string" ? v : JSON.stringify(v);
  const text = typeof s === "string" ? s : "未知";
  return text.length > max ? text.slice(0, max) + "…" : text;
}

export function quantizationLabel(q: QuantizationInfo): string {
  const bits = q.bits !== null ? `${q.bits} bit` : q.quantized ? "位宽未声明" : "";
  const method = q.quant_method ?? (q.quantized ? "方法未声明" : "");
  if (q.quantized === true) return ["量化", method, bits].filter(Boolean).join(" · ") + ` · dtype: ${q.weight_dtypes.join(", ") || "未知"}`;
  if (q.quantized === false) return `未量化 · dtype: ${q.weight_dtypes.join(", ") || "未知"}`;
  return `量化状态未知 · dtype: ${q.weight_dtypes.join(", ") || "未知"}`;
}

export function layerPrecisionText(row: LayerSummary): string {
  return row.precision === "MIXED" ? `MIXED (${row.dtypes.join(", ")})` : row.precision;
}

export function renderLinkReason(link: LinkStatus): string | null {
  if (!link.enabled) return link.reason ?? "操作不可用";
  return link.reason;
}

export function collectAllLinks(d: ModelDetail): LinkStatus[] {
  return [
    ...Object.values(d.links), d.trial.link, d.export.link,
    ...d.files.items.map(i => i.link), ...d.versions.items.map(i => i.link),
    ...d.training.items.map(i => i.link), ...d.data.items.map(i => i.link),
    ...d.evaluation.items.map(i => i.link), ...d.export.items.map(i => i.link),
  ];
}

export interface ModelSummaryFilter {
  query?: string | null;
  artifactKind?: string | null;
  modelType?: string | null;
}

/** Pure list search/filter; never mutates input and never reorders (server/stable order kept). */
export function filterModelSummaries(items: readonly ModelSummary[], filter: ModelSummaryFilter = {}): ModelSummary[] {
  const q = filter.query && filter.query.trim() ? filter.query.trim().toLowerCase() : null;
  const ak = filter.artifactKind || null;
  const mt = filter.modelType || null;
  return items.filter(s => {
    if (ak !== null && s.artifact_kind !== ak) return false;
    if (mt !== null && s.model_type !== mt) return false;
    if (q !== null) {
      const hay = [s.model_id, s.ref.id, s.source_locator, s.artifact_kind, s.model_type]
        .filter((v): v is string => typeof v === "string" && v.length > 0)
        .join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

interface PairRow {
  l: LayerSummary | null;
  r: LayerSummary | null;
  basis: "MODULE" | "LAYER_INDEX" | null;
}

function pairLayers(lItems: LayerSummary[], rItems: LayerSummary[]): PairRow[] {
  const lByMod = new Map<string, LayerSummary[]>();
  const rByMod = new Map<string, LayerSummary[]>();
  for (const r of lItems) lByMod.set(r.module, [...(lByMod.get(r.module) ?? []), r]);
  for (const r of rItems) rByMod.set(r.module, [...(rByMod.get(r.module) ?? []), r]);
  const lUsed = new Set<LayerSummary>(), rUsed = new Set<LayerSummary>();
  const pairs: PairRow[] = [];
  const commonMods = [...lByMod.keys()].filter(m => rByMod.has(m)).sort();
  for (const mod of commonMods) {
    const ls = lByMod.get(mod)!, rs = rByMod.get(mod)!;
    if (ls.length === 1 && rs.length === 1) {
      lUsed.add(ls[0]);
      rUsed.add(rs[0]);
      pairs.push({l: ls[0], r: rs[0], basis: "MODULE"});
    }
  }
  const lRem = lItems.filter(r => !lUsed.has(r)), rRem = rItems.filter(r => !rUsed.has(r));
  const lIdx = new Map<number, LayerSummary[]>(), rIdx = new Map<number, LayerSummary[]>();
  for (const r of lRem) lIdx.set(r.index, [...(lIdx.get(r.index) ?? []), r]);
  for (const r of rRem) rIdx.set(r.index, [...(rIdx.get(r.index) ?? []), r]);
  const commonIdx = [...lIdx.keys()].filter(i => rIdx.has(i)).sort((a, b) => a - b);
  for (const idx of commonIdx) {
    const ls = lIdx.get(idx)!, rs = rIdx.get(idx)!;
    if (ls.length === 1 && rs.length === 1) {
      lUsed.add(ls[0]);
      rUsed.add(rs[0]);
      pairs.push({l: ls[0], r: rs[0], basis: "LAYER_INDEX"});
    }
  }
  for (const r of lItems) if (!lUsed.has(r)) pairs.push({l: r, r: null, basis: null});
  for (const r of rItems) if (!rUsed.has(r)) pairs.push({l: null, r, basis: null});
  return pairs;
}

/** Pure in-browser structure comparison, identical logic to Python compare_model_details. */
export function compareModelStructures(left: ModelDetail, right: ModelDetail): StructureComparison {
  if (!left || !right || !left.card || !right.card || !left.layers || !right.layers) {
    throw new ModelDetailParseError("compareModelStructures expects two ModelDetail objects");
  }
  const lc = left.card, rc = right.card, ll = left.layers, rl = right.layers;
  const comparable = ll.state === "OBSERVED" && rl.state === "OBSERVED";
  const reasons: string[] = [];
  if (ll.state !== "OBSERVED") reasons.push("LEFT_LAYERS_UNAVAILABLE");
  if (rl.state !== "OBSERVED") reasons.push("RIGHT_LAYERS_UNAVAILABLE");
  const ls = lc.structure.stored_elements, rs = rc.structure.stored_elements;

  const cfgKeys = ["model_type", "layers", "hidden_size", "intermediate_size", "attention_heads", "kv_heads", "context"] as const;
  const config: Record<string, ConfigComparisonField> = {};
  for (const k of cfgKeys) {
    const lv = lc.config[k], rv = rc.config[k];
    config[k] = {left: lv, right: rv, changed: lv !== null && rv !== null ? lv !== rv : null};
  }

  const pairs = pairLayers(ll.items, rl.items);
  const items: ComparisonLayerItem[] = pairs.map(({l, r, basis}) => {
    if (l && r) {
      return {
        index: l.index, state: "BOTH", match_basis: basis, left_module: l.module, right_module: r.module,
        left_stored_elements: l.stored_elements, right_stored_elements: r.stored_elements,
        delta_stored_elements: r.stored_elements - l.stored_elements,
        left_precision: l.precision, right_precision: r.precision,
        dtypes_changed: JSON.stringify(l.dtypes) !== JSON.stringify(r.dtypes),
        elements_changed: l.stored_elements !== r.stored_elements,
        left_expert_count: l.observed_expert_count, right_expert_count: r.observed_expert_count,
      };
    }
    if (l) {
      return {
        index: l.index, state: "LEFT_ONLY", match_basis: null, left_module: l.module, right_module: null,
        left_stored_elements: l.stored_elements, right_stored_elements: null, delta_stored_elements: null,
        left_precision: l.precision, right_precision: null, dtypes_changed: null, elements_changed: null,
        left_expert_count: l.observed_expert_count, right_expert_count: null,
      };
    }
    const rr = r!;
    return {
      index: rr.index, state: "RIGHT_ONLY", match_basis: null, left_module: null, right_module: rr.module,
      left_stored_elements: null, right_stored_elements: rr.stored_elements, delta_stored_elements: null,
      left_precision: null, right_precision: rr.precision, dtypes_changed: null, elements_changed: null,
      left_expert_count: null, right_expert_count: rr.observed_expert_count,
    };
  });
  items.sort((a, b) => {
    const d = a.index - b.index;
    if (d !== 0) return d;
    const x = a.left_module ?? a.right_module ?? "", y = b.left_module ?? b.right_module ?? "";
    return x < y ? -1 : x > y ? 1 : 0;
  });
  const onlyLeft = items.filter(i => i.state === "LEFT_ONLY").map(i => i.index).sort((a, b) => a - b);
  const onlyRight = items.filter(i => i.state === "RIGHT_ONLY").map(i => i.index).sort((a, b) => a - b);
  const commonCount = items.filter(i => i.state === "BOTH").length;
  const changedCount = items.filter(i => i.state === "BOTH" && (i.dtypes_changed === true || i.elements_changed === true)).length;

  return {
    schema: MODEL_COMPARISON_SCHEMA, version: MODEL_LINEAGE_VERSION,
    left: {ref: lc.ref, model_id: lc.model_id, artifact_kind: lc.artifact_kind},
    right: {ref: rc.ref, model_id: rc.model_id, artifact_kind: rc.artifact_kind},
    cross_project: lc.project_id !== rc.project_id, comparable, reasons,
    family: {left: lc.structure.family, right: rc.structure.family, same: lc.structure.family === rc.structure.family},
    config,
    quantization: {
      left_bits: lc.quantization.bits, right_bits: rc.quantization.bits,
      bits_changed: lc.quantization.bits !== null && rc.quantization.bits !== null ? lc.quantization.bits !== rc.quantization.bits : null,
      left_method: lc.quantization.quant_method, right_method: rc.quantization.quant_method,
      left_quantized: lc.quantization.quantized, right_quantized: rc.quantization.quantized,
    },
    moe: {
      left_experts: lc.moe.configured_experts, right_experts: rc.moe.configured_experts,
      experts_changed: lc.moe.configured_experts !== null && rc.moe.configured_experts !== null ? lc.moe.configured_experts !== rc.moe.configured_experts : null,
      left_top_k: lc.moe.experts_per_token, right_top_k: rc.moe.experts_per_token,
      top_k_changed: lc.moe.experts_per_token !== null && rc.moe.experts_per_token !== null ? lc.moe.experts_per_token !== rc.moe.experts_per_token : null,
    },
    stored_elements: {left: ls, right: rs, delta: ls !== null && rs !== null ? rs - ls : null},
    layers: {matched_by: "MODULE_OR_UNIQUE_INDEX", common_count: commonCount, only_left: onlyLeft, only_right: onlyRight, changed_count: changedCount, items},
    parameter_note: "对照基于权重头部存储张量元素与 dtype / GGML 类型，非去重参数量，未加载或比较权重数值；差值为右−左。",
  };
}


export interface LinkButtonDecision {
  mode: "anchor" | "callback" | "disabled";
  effectiveEnabled: boolean;
  disabledReason: string | null;
}

/**
 * Pure UI binding decision: even when the data layer marks a link enabled, a callback
 * ACTION without href or without a bound handler must render disabled WITH a reason.
 */
export function linkButtonDecision(link: LinkStatus, hasHandler: boolean, hasContext: boolean): LinkButtonDecision {
  if (!link.enabled) {
    return {mode: "disabled", effectiveEnabled: false, disabledReason: link.reason || "操作不可用（未返回原因）"};
  }
  if (link.href) {
    return {mode: "anchor", effectiveEnabled: true, disabledReason: link.reason};
  }
  if (link.kind === "ACTION" || !hasHandler) {
    if (!hasHandler) {
      return {mode: "disabled", effectiveEnabled: false,
              disabledReason: "操作入口已声明可用，但当前视图未绑定执行回调或目标链接（未接通）"};
    }
    if (!hasContext) {
      return {mode: "disabled", effectiveEnabled: false, disabledReason: "缺少模型上下文，未绑定可执行环境"};
    }
    return {mode: "callback", effectiveEnabled: true, disabledReason: null};
  }
  return {mode: "disabled", effectiveEnabled: false, disabledReason: "链接缺少受控地址且不是可执行回调动作"};
}

// ---------------------------------------------------------------------------
// i106: model import preview snapshot (remote status + acquisition options)
// ---------------------------------------------------------------------------

/**
 * Typed view of the raw model import preview JSON the page renders. Lenient by
 * design: `remote` / `acquisition` / `missing` / `next_actions` were added after
 * the original preview schema, so absent blocks parse to null / [] instead of
 * failing (older persisted previews must keep rendering). Identity facts
 * (preview_digest, state) are required — a response without them is rejected.
 */
export function parseModelImportPreview(raw: unknown): ModelImportPreview {
  const item = obj(raw, "model import preview");
  const digest = item.preview_digest;
  const state = item.state;
  if (typeof digest !== "string" || !/^[0-9a-f]{64}$/.test(digest)) fail("model preview_preview_digest must be a 64-hex digest");
  if (typeof state !== "string" || !state) fail("model preview state must be a non-empty string");
  const files = parsePreviewFiles(item.files);
  const errorsSource = Array.isArray(item.errors) ? item.errors : [];
  return {
    preview_digest: digest,
    state,
    usable: typeof item.usable === "boolean" ? item.usable : null,
    commit: typeof item.commit === "string" ? item.commit : null,
    files,
    file_count: typeof item.file_count === "number" && Number.isSafeInteger(item.file_count) && item.file_count >= 0
      ? item.file_count : files.length,
    total_bytes: typeof item.total_bytes === "number" && Number.isSafeInteger(item.total_bytes) && item.total_bytes >= 0
      ? item.total_bytes : null,
    errors: lenientStringList(errorsSource),
    warnings: lenientStringList(Array.isArray(item.warnings) ? item.warnings : []),
    remote: parseRemoteStatus(item.remote),
    acquisition: parseAcquisitionOptions(item.acquisition),
    missing: lenientStringList(Array.isArray(item.missing) ? item.missing : []),
    next_actions: lenientStringList(Array.isArray(item.next_actions) ? item.next_actions : []),
  };
}
