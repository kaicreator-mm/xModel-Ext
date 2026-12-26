/**
 * Pure parsers and view-model helpers for R6 08B candidate models (trial / manual
 * adoption / export separation, merge equivalence and FP16/Q8/Q4 reload metrics).
 *
 * Fail-closed rules:
 * - Reject forged runnable / mobile_usable / quality_qualified / base_replaced claims.
 * - Reuse 02B parseModelDetail / parseModelRef so embedded Card+Lineage keeps exact
 *   cross-language invariants and link safety.
 * - Never coerce missing numeric metrics to zero; missing stays null ("—" in UI).
 */
import {parseModelDetail, parseModelRef} from "./model.ts";
import {isSafeInternalHref} from "./route.ts";
import type {ModelRef} from "./types.ts";
import {
  CANDIDATE_DETAIL_SCHEMA,
  CANDIDATE_LINEAGE_SCHEMA,
  CANDIDATE_OVERVIEW_SCHEMA,
  type CandidateAdoptionDecision,
  type CandidateAdoptionState,
  type CandidateDetail,
  type CandidateEdge,
  type CandidateExportItem,
  type CandidateFailureView,
  type CandidateLineage,
  type CandidateOverview,
  type CandidateOverviewItem,
  type CandidatePreflightReport,
  type CandidateRunItem,
  type CandidateTransformResponse,
} from "./candidateTypes.ts";

export class CandidateParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CandidateParseError";
  }
}

function fail(msg: string): never {
  throw new CandidateParseError(msg);
}

function obj(x: unknown, label: string): Record<string, unknown> {
  if (!x || typeof x !== "object" || Array.isArray(x)) fail(`${label} must be an object`);
  return x as Record<string, unknown>;
}

function str(x: unknown, label: string): string {
  if (typeof x !== "string" || !x.trim()) fail(`${label} must be a non-empty string`);
  return x;
}

function hex64(x: unknown, label: string): string {
  if (typeof x !== "string" || !/^[0-9a-f]{64}$/i.test(x)) fail(`${label} must be 64-hex`);
  return x.toLowerCase();
}

function intAtLeast(x: unknown, min: number, label: string): number {
  if (typeof x !== "number" || !Number.isInteger(x) || x < min) fail(`${label} must be integer >= ${min}`);
  return x;
}

function bool(x: unknown, label: string): boolean {
  if (typeof x !== "boolean") fail(`${label} must be boolean`);
  return x;
}

function mustBeFalse(x: unknown, label: string): false {
  if (x !== false) fail(`${label} must be false (forged claim rejected)`);
  return false;
}

function refOrNull(x: unknown, label: string): ModelRef | null {
  if (x === null || x === undefined) return null;
  return parseModelRef(x);
}

export function metricNum(metrics: Record<string, unknown> | null | undefined, key: string): number | null {
  if (!metrics) return null;
  const v = metrics[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function formatMetric(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e6) return v.toExponential(4);
  return String(Number(v.toPrecision(6)));
}

export function shortHex(d: string | null | undefined, n = 12): string {
  return typeof d === "string" && d ? d.slice(0, n) : "—";
}

export function formatBytesSafe(n: number | null | undefined): string {
  if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

export function precisionLabel(artifactKind: string | null | undefined, precision: string | null | undefined, bits?: number | null): string {
  const p = precision || (artifactKind === "ADAPTER" ? "ADAPTER" : artifactKind === "MERGED" ? "FP16" : null);
  if (p === "ADAPTER") return "Adapter";
  if (p === "FP16") return "FP16 合并";
  if (p === "Q8") return "Q8 (动态 INT8)";
  if (p === "Q4") return "Q4 (GGUF Q4_0)";
  if (bits) return `${bits} bit`;
  return String(artifactKind || "未知");
}

function parseLineage(x: unknown, ref: ModelRef): CandidateLineage {
  const o = obj(x, "lineage");
  if (o.schema !== CANDIDATE_LINEAGE_SCHEMA) fail("unsupported 08B lineage schema");
  const rootRef = parseModelRef(o.root_ref);
  if (rootRef.id !== ref.id || rootRef.digest !== ref.digest || rootRef.project_id !== ref.project_id) {
    fail("08B lineage root_ref does not match detail ref");
  }
  if (!Array.isArray(o.chain) || o.chain.length === 0) fail("08B lineage.chain must be non-empty");
  const chain = o.chain.map((c, i) => parseModelRef(c, `chain[${i}]`));
  if (chain[0].digest !== ref.digest) fail("lineage chain[0] must be root revision");
  if (o.complete === true && (!Array.isArray(o.cycles) || o.cycles.length !== 0)) {
    fail("complete lineage cannot have cycles");
  }
  if (!Array.isArray(o.edges)) fail("lineage.edges must be array");
  const edges: CandidateEdge[] = o.edges.map((e, i) => {
    const eo = obj(e, `edges[${i}]`);
    return {
      edge_id: str(eo.edge_id, "edge_id"), from: str(eo.from, "edge.from"), to: str(eo.to, "edge.to"),
      child_ref: parseModelRef(eo.child_ref), parent_ref: parseModelRef(eo.parent_ref),
      state: str(eo.state, "edge.state"), resolved: bool(eo.resolved, "edge.resolved"),
      transform: eo.transform === null || eo.transform === undefined ? null : str(eo.transform, "edge.transform"),
      transform_digest: typeof eo.transform_digest === "string" ? eo.transform_digest : null,
      run_id: typeof eo.run_id === "string" ? eo.run_id : null,
      task_id: typeof eo.task_id === "string" ? eo.task_id : null,
      recipe_digest: typeof eo.recipe_digest === "string" ? eo.recipe_digest : null,
    };
  });
  return {
    schema: CANDIDATE_LINEAGE_SCHEMA,
    project_id: str(o.project_id, "lineage.project_id"),
    root_ref: rootRef, nodes: Array.isArray(o.nodes) ? (o.nodes as Array<Record<string, unknown>>) : [],
    edges, chain, base_ref: refOrNull(o.base_ref, "lineage.base_ref"),
    base_state: str(o.base_state, "lineage.base_state"),
    complete: bool(o.complete, "lineage.complete"),
    cycles: Array.isArray(o.cycles) ? o.cycles : [],
    model_lineage: (o.model_lineage as CandidateLineage["model_lineage"]),
    lineage_digest: hex64(o.lineage_digest, "lineage_digest"),
  };
}

export function parseAdoptionDecision(x: unknown, label = "decision"): CandidateAdoptionDecision {
  const o = obj(x, label);
  return {
    decision_id: str(o.decision_id, `${label}.decision_id`),
    project_id: str(o.project_id, `${label}.project_id`),
    slot: str(o.slot, `${label}.slot`),
    adoption_seq: intAtLeast(o.adoption_seq, 1, `${label}.adoption_seq`),
    decision: str(o.decision, `${label}.decision`),
    ref: parseModelRef(o.ref),
    decision_digest: hex64(o.decision_digest, `${label}.decision_digest`),
    confirmed_by_user: typeof o.confirmed_by_user === "boolean" ? o.confirmed_by_user : undefined,
    base_replaced: o.base_replaced === undefined ? undefined : mustBeFalse(o.base_replaced, "decision.base_replaced"),
    mobile_usable: o.mobile_usable === undefined ? undefined : mustBeFalse(o.mobile_usable, "decision.mobile_usable"),
    note: typeof o.note === "string" ? o.note : o.note === null ? null : undefined,
  };
}

export function parseAdoptionState(x: unknown): CandidateAdoptionState {
  const o = obj(x, "adoption");
  const current = o.current === null || o.current === undefined ? null : parseAdoptionDecision(o.current, "adoption.current");
  const adopted = refOrNull(o.adopted_ref, "adoption.adopted_ref");
  const seq = intAtLeast(o.adoption_seq, 0, "adoption.adoption_seq");
  if (!Array.isArray(o.history)) fail("adoption.history must be array");
  const history = o.history.map((h, i) => parseAdoptionDecision(h, `history[${i}]`));
  if (adopted !== null && (current === null || current.decision !== "ADOPT")) {
    fail("adopted_ref present without ADOPT current decision");
  }
  if (current && current.adoption_seq !== seq) fail("adoption_seq does not match current decision seq");
  return {
    slot: str(o.slot, "adoption.slot"), adoption_seq: seq, current, adopted_ref: adopted,
    history, auto_adopted: o.auto_adopted === true ? fail("auto_adopted cannot be true") : false,
  };
}

function parseOverviewItem(x: unknown, i: number): CandidateOverviewItem {
  const o = obj(x, `items[${i}]`);
  mustBeFalse(o.mobile_usable, "item.mobile_usable");
  mustBeFalse(o.quality_qualified, "item.quality_qualified");
  mustBeFalse(o.runnable, "item.runnable");
  return {
    id: str(o.id, "item.id"), model_id: str(o.model_id, "item.model_id"),
    revision: intAtLeast(o.revision, 1, "item.revision"), digest: hex64(o.digest, "item.digest"),
    ref: parseModelRef(o.ref), artifact_kind: typeof o.artifact_kind === "string" ? o.artifact_kind : null,
    precision: (typeof o.precision === "string" ? o.precision : null) as CandidateOverviewItem["precision"],
    bits: typeof o.bits === "number" ? o.bits : null,
    parent_ref: refOrNull(o.parent_ref, "item.parent_ref"), base_ref: refOrNull(o.base_ref, "item.base_ref"),
    artifact_digest: typeof o.artifact_digest === "string" ? o.artifact_digest : null,
    file_bytes: intAtLeast(o.file_bytes, 0, "item.file_bytes"),
    producing_transform: typeof o.producing_transform === "string" ? o.producing_transform : null,
    metrics: obj(o.metrics, "item.metrics"),
    detail_href: str(o.detail_href, "item.detail_href"),
    candidate_detail_href: str(o.candidate_detail_href, "item.candidate_detail_href"),
  };
}

export function parseRunItem(x: unknown, label = "run"): CandidateRunItem {
  const o = obj(x, label);
  const status = str(o.status, `${label}.status`);
  if (status !== "SUCCEEDED" && status !== "FAILED") fail(`${label}.status invalid`);
  return {
    run_id: str(o.run_id, `${label}.run_id`),
    project_id: str(o.project_id, `${label}.project_id`),
    request_key: typeof o.request_key === "string" ? o.request_key : null,
    status, error_code: typeof o.error_code === "string" ? o.error_code : null,
    receipt_digest: hex64(o.receipt_digest, `${label}.receipt_digest`),
    receipt: obj(o.receipt, `${label}.receipt`),
    created_at: typeof o.created_at === "string" ? o.created_at : null,
  };
}

export function parseCandidateOverview(x: unknown, expectedProjectId?: string): CandidateOverview {
  const o = obj(x, "overview");
  if (o.schema !== CANDIDATE_OVERVIEW_SCHEMA) fail("unsupported candidate overview schema");
  const pid = str(o.project_id, "overview.project_id");
  if (expectedProjectId !== undefined && pid !== expectedProjectId) fail("overview project_id mismatch");
  if (!Array.isArray(o.items)) fail("overview.items must be array");
  if (!Array.isArray(o.recent_runs)) fail("overview.recent_runs must be array");
  mustBeFalse(o.mobile_usable, "overview.mobile_usable");
  mustBeFalse(o.base_replaced, "overview.base_replaced");
  return {
    schema: CANDIDATE_OVERVIEW_SCHEMA, project_id: pid,
    items: o.items.map(parseOverviewItem),
    adoption: parseAdoptionState(o.adoption),
    recent_runs: o.recent_runs.map((r, i) => parseRunItem(r, `recent_runs[${i}]`)),
    boundaries: obj(o.boundaries, "overview.boundaries"),
  };
}

export function parseCandidateExportItem(x: unknown, label = "export"): CandidateExportItem {
  const o = obj(x, label);
  const dl = o.download_href;
  if (dl !== null && dl !== undefined && (typeof dl !== "string" || !isSafeInternalHref(dl))) {
    fail(`${label}.download_href is not a safe internal /api/ or #/ href`);
  }
  return {
    export_id: str(o.export_id, `${label}.export_id`),
    format: str(o.format, `${label}.format`), kind: str(o.kind, `${label}.kind`),
    artifact_digest: hex64(o.artifact_digest, `${label}.artifact_digest`),
    artifact_status: str(o.artifact_status, `${label}.artifact_status`),
    export_verified: bool(o.export_verified, `${label}.export_verified`),
    file_bytes: typeof o.file_bytes === "number" && Number.isFinite(o.file_bytes) && o.file_bytes >= 0 ? o.file_bytes : 0,
    download_href: typeof dl === "string" ? dl : null,
    path: typeof o.path === "string" ? o.path : null,
    export_path: typeof o.export_path === "string" ? o.export_path : null,
    primary_file: typeof o.primary_file === "string" ? o.primary_file : undefined,
    receipt_digest: typeof o.receipt_digest === "string" ? o.receipt_digest : undefined,
  };
}

export function parseCandidateDetail(
  x: unknown,
  opts?: {projectId?: string; expectedId?: string; expectedRevision?: number; expectedDigest?: string},
): CandidateDetail {
  const o = obj(x, "detail");
  if (o.schema !== CANDIDATE_DETAIL_SCHEMA) fail("unsupported candidate detail schema");
  const ref = parseModelRef(o.ref);
  const pid = str(o.project_id, "detail.project_id");
  if (ref.project_id !== pid) fail("detail ref project_id mismatch");
  if (opts?.projectId !== undefined && pid !== opts.projectId) fail("跨项目候选详情响应被拒绝");
  if (opts?.expectedId !== undefined && ref.id !== opts.expectedId) fail("候选详情 ref.id 与请求 ID 不一致");
  if (opts?.expectedRevision !== undefined && ref.revision !== opts.expectedRevision) fail("候选详情 revision 与请求不一致");
  if (opts?.expectedDigest !== undefined && ref.digest !== opts.expectedDigest.toLowerCase()) fail("候选详情 digest 钉不匹配");
  mustBeFalse(o.mobile_usable, "detail.mobile_usable");
  mustBeFalse(o.quality_qualified, "detail.quality_qualified");
  mustBeFalse(o.base_replaced, "detail.base_replaced");

  const modelDetail = parseModelDetail(o.model_detail, {
    projectId: pid, expectedId: ref.id,
    expectedRevision: ref.revision ?? undefined, expectedDigest: ref.digest ?? undefined,
  });
  const lineage = parseLineage(o.lineage, ref);
  lineage.model_lineage = modelDetail.lineage;
  const lo = obj(o.links, "links");
  if (!Array.isArray(o.exports)) fail("detail.exports must be array");
  if (!Array.isArray(o.trials)) fail("detail.trials must be array");
  const mr = obj(o.model_revision, "model_revision");

  return {
    schema: CANDIDATE_DETAIL_SCHEMA, project_id: pid, ref,
    model_revision: o.model_revision as CandidateDetail["model_revision"],
    model_detail: modelDetail, lineage,
    derivation: o.derivation ? (obj(o.derivation, "derivation") as CandidateDetail["derivation"]) : {},
    metrics: obj(o.metrics, "metrics"),
    boundaries: obj(o.boundaries, "boundaries"),
    trials: o.trials as Array<Record<string, unknown>>,
    exports: o.exports.map((e, i) => parseCandidateExportItem(e, `exports[${i}]`)),
    adoption: parseAdoptionState(o.adoption),
    adopted_in_any_slot: Array.isArray(o.adopted_in_any_slot) ? o.adopted_in_any_slot.filter((s): s is string => typeof s === "string") : [],
    links: {
      trial_href: str(lo.trial_href, "links.trial_href"),
      adopt_href: str(lo.adopt_href, "links.adopt_href"),
      export_href: str(lo.export_href, "links.export_href"),
      lineage_href: typeof lo.lineage_href === "string" ? lo.lineage_href : undefined,
    },
    detail_digest: hex64(o.detail_digest, "detail_digest"),
    mobile_usable: false, quality_qualified: false, base_replaced: false,
  };
}

export function parseCandidateTransformResponse(x: unknown, expectedProjectId?: string): CandidateTransformResponse {
  const o = obj(x, "transformResult");
  const pid = str(o.project_id, "transformResult.project_id");
  if (expectedProjectId !== undefined && pid !== expectedProjectId) fail("transform result project_id mismatch");
  const rev = obj(o.revision, "transformResult.revision");
  str(rev.id, "revision.id"); intAtLeast(rev.revision, 1, "revision.revision"); hex64(rev.digest, "revision.digest");
  if (!Array.isArray(o.revisions)) fail("transformResult.revisions must be array");
  const receipt = obj(o.receipt, "transformResult.receipt");
  if (receipt.status !== "SUCCEEDED") fail("transformResult.receipt must have status SUCCEEDED");
  hex64(receipt.receipt_digest, "receipt.receipt_digest");
  const lineageRaw = obj(o.lineage, "transformResult.lineage");
  // Reuse full lineage parser via a synthetic root ref check against o.lineage.root_ref.
  const linRoot = parseModelRef(lineageRaw.root_ref);
  const lineage = parseLineage(o.lineage, linRoot);
  return {
    schema: typeof o.schema === "string" ? o.schema : undefined,
    project_id: pid,
    revision: o.revision as CandidateTransformResponse["revision"],
    revisions: o.revisions as Array<Record<string, unknown>>,
    lineage,
    receipt: o.receipt as CandidateTransformResponse["receipt"],
    replayed: bool(o.replayed, "replayed"),
  };
}

export function parseCandidatePreflightReport(x: unknown, expectedProjectId?: string): CandidatePreflightReport {
  const o = obj(x, "preflight");
  if (o.schema !== "xmodel-ext-candidate-preflight-v1") fail("unsupported preflight schema");
  const pid = str(o.project_id, "preflight.project_id");
  if (expectedProjectId !== undefined && pid !== expectedProjectId) fail("preflight project_id mismatch");
  const ok = bool(o.ok, "preflight.ok");
  mustBeFalse(o.weights_loaded, "preflight.weights_loaded");
  mustBeFalse(o.staging_written, "preflight.staging_written");
  if (!Array.isArray(o.supported_precisions) || !o.supported_precisions.every(v => typeof v === "string")) {
    fail("preflight.supported_precisions must be string array");
  }
  if (!Array.isArray(o.recommended_default_precisions) || !o.recommended_default_precisions.every(v => typeof v === "string")) {
    fail("preflight.recommended_default_precisions must be string array");
  }
  return o as unknown as CandidatePreflightReport;
}

export function unsupportedPrecisionsSummary(map: Record<string, unknown> | null | undefined): string {
  if (!map || typeof map !== "object") return "无";
  const entries = Object.entries(map);
  if (!entries.length) return "无";
  return entries.map(([k, v]) => {
    const code = v && typeof v === "object" && typeof (v as {code?: unknown}).code === "string" ? (v as {code: string}).code : "UNSUPPORTED";
    return `${k}(${code})`;
  }).join(", ");
}

// ---------------------------------------------------------------------------
// Action enablement and failure summary helpers (pure, unit-testable).
// ---------------------------------------------------------------------------

export function canRunTrial(detail: CandidateDetail): {enabled: boolean; reason: string} {
  const link = detail.model_detail.trial.link;
  if (!link.enabled) return {enabled: false, reason: link.reason || "模型试用重载未通过前置校验"};
  return {enabled: true, reason: "可运行只读重载与有限前向检查；不改变采纳状态"};
}

export function canManualAdopt(detail: CandidateDetail, confirmedChecked: boolean): {enabled: boolean; reason: string} {
  if (detail.model_detail.card.verification.state !== "BYTES_VERIFIED" && !detail.model_detail.card.bytes_verified) {
    return {enabled: false, reason: "当前模型字节校验未通过或已变化，不可采纳"};
  }
  if (!confirmedChecked) return {enabled: false, reason: "请先勾选确认该确切 revision/digest 的手工采纳"};
  return {enabled: true, reason: "将以 expected_digest 与 adoption_seq CAS 提交人工决定；不触发导出或替换基座"};
}

export function canExportCandidate(detail: CandidateDetail, confirmedChecked: boolean): {enabled: boolean; reason: string} {
  if (detail.model_detail.files.state === "MISSING_OR_CHANGED" || detail.model_detail.files.state === "MODEL_ROOT_MISSING") {
    return {enabled: false, reason: "模型文件缺失或字节变化，拒绝导出"};
  }
  if (!confirmedChecked) return {enabled: false, reason: "请先勾选确认导出不可变副本（与试用、采纳分离）"};
  return {enabled: true, reason: "复制并校验该版本原始已验证字节到新目录；不修改采纳指针"};
}

export function failureViewFromReceipt(receipt: unknown, codeHint?: string | null, messageHint?: string | null): CandidateFailureView {
  const o = obj(receipt || {}, "failureReceipt");
  const recCode = typeof o.error_code === "string" ? o.error_code : (codeHint || "CANDIDATE_TRANSFORM_FAILED");
  const code = codeHint && codeHint !== "CONTRACT_ERROR" ? codeHint : recCode;
  const msg = typeof o.message === "string" ? o.message : (messageHint || recCode);
  const details = o.details && typeof o.details === "object" ? (o.details as Record<string, unknown>) : {};
  const metrics = details.metrics && typeof details.metrics === "object" ? (details.metrics as Record<string, unknown>) : null;
  const thresholds = o.thresholds && typeof o.thresholds === "object" ? (o.thresholds as Record<string, unknown>) : null;
  const failedStage = typeof o.failed_stage === "string" ? o.failed_stage : null;
  const tSec = thresholds && failedStage && thresholds[failedStage] && typeof thresholds[failedStage] === "object"
    ? (thresholds[failedStage] as Record<string, unknown>) : (thresholds && thresholds.merge && typeof thresholds.merge === "object" ? (thresholds.merge as Record<string, unknown>) : null);

  const metricLines: string[] = [];
  const mae = metricNum(metrics, "mean_abs_error");
  const maxErr = metricNum(metrics, "max_abs_error");
  if (mae !== null) {
    const tMae = tSec && typeof tSec.mean_abs_error === "number" ? tSec.mean_abs_error : null;
    metricLines.push(`实测 mean_abs_error=${formatMetric(mae)}${tMae !== null ? `（阈值 ≤ ${formatMetric(tMae)}）` : ""}`);
  }
  if (maxErr !== null) {
    const tMax = tSec && typeof tSec.max_abs_error === "number" ? tSec.max_abs_error : null;
    metricLines.push(`实测 max_abs_error=${formatMetric(maxErr)}${tMax !== null ? `（阈值 ≤ ${formatMetric(tMax)}）` : ""}`);
  }
  if (metrics && Array.isArray(details.violations) && details.violations.length) {
    metricLines.push("违约指标: " + (details.violations as unknown[]).map(String).join(", "));
  }
  if (Array.isArray(details.supported_precisions)) {
    const sup = (details.supported_precisions as unknown[]).map(String).join(", ");
    const rec = Array.isArray(details.recommended_default_precisions)
      ? (details.recommended_default_precisions as unknown[]).map(String).join(", ") : "";
    metricLines.push(`预检可选精度: ${sup || "—"}${rec ? `；推荐默认: ${rec}` : ""}（不静默降级）`);
  }
  if (details.unsupported_precisions && typeof details.unsupported_precisions === "object") {
    const entries = Object.entries(details.unsupported_precisions as Record<string, unknown>);
    if (entries.length) {
      metricLines.push("不支持精度原因: " + entries.map(([k, v]) => {
        const code = v && typeof v === "object" && typeof (v as {code?: unknown}).code === "string" ? (v as {code: string}).code : "";
        return k + (code ? `(${code})` : "");
      }).join(", "));
    }
  }
  const baseUnchanged = typeof o.base_unchanged === "boolean" ? o.base_unchanged : null;
  const publishedCount = typeof o.model_revisions_published === "number" ? o.model_revisions_published : null;
  return {
    code, message: msg, stage: failedStage, baseUnchanged, publishedCount,
    metricLines,
    receiptDigest: typeof o.receipt_digest === "string" ? o.receipt_digest : null,
    hasReceipt: receipt !== null && receipt !== undefined && Object.keys(o).length > 0,
  };
}
