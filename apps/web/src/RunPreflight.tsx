/**
 * R6 05C plan instantiation & preflight workbench panel: bindings + overrides -> PlanRevision + Preflight.
 *
 * Scope & boundaries:
 * - Pure React read-model presentation and user-intent actions. Never executes a graph,
 *   never contacts a model runtime or GPU from the browser, and never treats a
 *   preview/preflight as training authorization (`training_authorized=false`,
 *   `runnable=false`, `autostart=false` are enforced by parsers).
 * - Follows L2 routes:
 *     POST /api/v1/projects/{pid}/plans/preview   body: {bindings, overrides}
 *     POST /api/v1/projects/{pid}/plans           body: {bindings, overrides, preview_digest?}
 *     POST /api/v1/projects/{pid}/plans/{id}/runs body: {plan_digest, preflight_digest, confirmed, request_key}
 * - Any edit to taskType / bindings / overrides after preflight immediately invalidates
 *   local `confirmed` and `requestKey` and marks preflight stale via signature mismatch
 *   (including `seed` edits where `seed=0` is preserved). Server rejection with stale /
 *   digest-mismatch reasons also forces re-preview + re-confirmation.
 * - Graph preview uses de-ui ElementDag (via ./elements adapter) with an always-rendered
 *   read-only node table so SSR, narrow screens and Element mount failures keep full data.
 *
 * Coordinator integration:
 *   import {RunPreflightPanel} from "./RunPreflight.tsx";
 *   <RunPreflightPanel project={projectId} client={runPreflightClient} />
 * (Can be embedded inside RunWorkbench.tsx by the integrator without replacing its legacy run list.)
 */
import {useCallback, useEffect, useMemo, useReducer, useRef, useState} from "react";
import type {ReactNode} from "react";
import {
  Alert, Button, Card, Checkbox, Descriptions, Empty, Input, InputNumber,
  Select, Space, Table, Tag, Typography,
} from "antd";
import type {ColumnsType} from "antd/es/table";
import {ElementDag} from "./elements/index.tsx";
import type {DeTask} from "./elements/index.tsx";

export type Dict = Record<string, unknown>;

export const PLAN_TASK_TYPES = [
  "fine_tuning", "from_scratch", "distillation", "compression", "evaluation", "data", "general",
] as const;
export type PlanTaskType = typeof PLAN_TASK_TYPES[number];

export const TASK_TYPE_LABELS: Record<PlanTaskType, string> = {
  fine_tuning: "微调（须绑定基模/模型）",
  from_scratch: "从零训练（须结构与分词器）",
  distillation: "蒸馏",
  compression: "压缩/量化",
  evaluation: "评测",
  data: "数据任务（免模型）",
  general: "通用计划",
};

export const MAIN_BINDING_KEYS = [
  "objective", "template", "model", "view", "environment", "acceptance",
] as const;
export type MainBindingKey = typeof MAIN_BINDING_KEYS[number];

export const BINDING_LABELS: Record<string, string> = {
  objective: "目标",
  template: "模板",
  model: "模型",
  view: "视图/数据",
  environment: "环境",
  acceptance: "验收（评价协议）",
  structure: "模型结构",
  tokenizer: "分词器",
  start_ref: "起点 J/Checkpoint",
};

export const BLOCKER_LABELS: Record<string, string> = {
  MODEL_REQUIRED: "微调/评测缺少绑定模型（微调缺基模）",
  BASE_MODEL_REQUIRED: "缺少基模",
  BASE_MODEL_MISSING: "Adapter 缺少已解析基模（微调缺基模）",
  BASE_MODEL_MISMATCH: "绑定的基模与 Adapter 基座不一致",
  MODEL_NOT_WEIGHTS: "绑定模型不是可用权重（代码仓线索不可训练）",
  MODEL_NOT_USABLE: "模型修订不可用或未通过导入校验",
  MODEL_NOT_FOUND: "模型修订在项目中不存在",
  WRONG_START_J: "起点 J 不匹配（错 J：摘要、步数或模型引用不一致）",
  START_REF_UNVERIFIED: "起点 J 摘要无法在绑定模型上核实",
  START_REF_REQUIRED: "缺少起点 J / StartRef 绑定",
  FROM_SCRATCH_STRUCTURE_REQUIRED: "从零训练必须绑定已知模型结构（architecture）",
  FROM_SCRATCH_TOKENIZER_REQUIRED: "从零训练必须绑定分词器（tokenizer）",
  SNAPSHOT_STALE: "环境能力快照已过期（SNAPSHOT_STALE）：须重新探测并重新预检确认",
  ENVIRONMENT_SNAPSHOT_MISSING: "环境未绑定能力快照",
  ENVIRONMENT_REF_MISMATCH: "环境引用与快照引用 revision/digest 不一致",
  ENVIRONMENT_REQUIRED: "训练类计划必须绑定训练环境",
  FIT_ADMISSION_REQUIRED: "训练视图缺少 FIT 准入回执（Admission）",
  FIT_ADMISSION_REJECTED: "FIT 准入复核未通过",
  FIT_VIEW_REQUIRED: "训练计划至少需要绑定 FIT 角色视图",
  FIT_ROLE_REQUIRED: "训练输入必须使用 FIT 角色视图，受保护视图禁止训练",
  VIEW_REQUIRED: "按计划类型须绑定数据视图",
  ACCEPTANCE_REQUIRED: "按计划类型须绑定验收协议（ProtocolDigest）",
  ACCEPTANCE_PROTOCOL_MISMATCH: "验收协议与模板固定 protocol_digest 不一致",
  ACCEPTANCE_VIEW_MISMATCH: "验收协议固定的视图与绑定视图摘要不同",
  UNKNOWN_PARAMETER: "未知参数覆盖：拒绝静默丢参",
  NON_FINITE_PARAMETER: "参数含非有限数值（NaN/Infinity），已拒绝",
  SLOT_UNBOUND: "模板必填输入槽位未绑定",
  SLOT_TYPE_MISMATCH: "槽位绑定值类型/角色/视图与端口不兼容",
  CROSS_PROJECT_REFERENCE: "包含跨项目引用：须显式导入形成本项目新引用",
  FORGED_CLAIM: "客户端输入不得声明执行/训练权限标志",
  CONFIRMATION_REQUIRED: "必须显式勾选确认当前预检",
  PREFLIGHT_DIGEST_MISMATCH: "preflight_digest 与当前预检不匹配（需重算确认）",
  PLAN_DIGEST_MISMATCH: "plan_digest 已变化（如改种子或改绑定），旧预检/确认失效",
};

export const PREFLIGHT_INVALIDATED_NOTICE =
  "计划输入已修改（含改种子、改绑定）：旧预检与确认已失效，输入已保留；请重新预检并再次显式确认。";
export const STALE_SNAPSHOT_NOTICE =
  "环境快照已过期或预检已过期：请重新探测/重新预检并再次显式确认。";

export const RUN_PREFLIGHT_BUTTONS = {
  preview: "运行计划预检",
  save: "固定当前计划版本",
  submit: "提交计划运行（显式确认）",
} as const;

const PLAN_STATES = new Set(["DRAFT", "BLOCKED", "READY", "FIXED"]);
const TASK_TYPE_SET: Set<string> = new Set(PLAN_TASK_TYPES);

export function isObj(v: unknown): v is Dict {
  return !!v && typeof v === "object" && !Array.isArray(v);
}

export function isHex64(v: unknown): v is string {
  return typeof v === "string" && /^[a-f0-9]{64}$/.test(v);
}

function isNonFiniteNumber(v: unknown): boolean {
  return typeof v === "number" && !Number.isFinite(v);
}

export function containsNonFinite(v: unknown, depth = 0): boolean {
  if (isNonFiniteNumber(v)) return true;
  if (depth > 30) return false;
  if (Array.isArray(v)) return v.some(x => containsNonFinite(x, depth + 1));
  if (isObj(v)) return Object.values(v).some(x => containsNonFinite(x, depth + 1));
  return false;
}

/** Deterministic JSON stringify with recursively sorted object keys (seed=0 kept). */
export function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    if (typeof value === "number" && !Number.isFinite(value)) return JSON.stringify(String(value));
    if (value === undefined) return "null";
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) return "[" + value.map(stableStringify).join(",") + "]";
  const obj = value as Dict;
  const keys = Object.keys(obj).filter(k => obj[k] !== undefined).sort();
  return "{" + keys.map(k => JSON.stringify(k) + ":" + stableStringify(obj[k])).join(",") + "}";
}

export function planInputSignature(
  projectId: string, taskType: PlanTaskType | string, bindings: Dict, overrides: Dict,
): string {
  return stableStringify([projectId, taskType, bindings, overrides]);
}

export function defaultRequestKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
}

/** Format parameter values without dropping 0 or false ("未知" only for null/undefined). */
export function formatValue(v: unknown): string {
  if (v === null || v === undefined || v === "") return "未知";
  if (v === 0) return "0";
  if (v === false) return "false";
  if (typeof v === "string" || typeof v === "number") return String(v);
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

export function shortDigest(d: unknown): string {
  return typeof d === "string" && d.length >= 12 ? d.slice(0, 12) + "…" : (typeof d === "string" && d ? d : "—");
}

// ---------------------------------------------------------------------------
// Read-model types & strict parsers
// ---------------------------------------------------------------------------

export interface EntityRef extends Dict {
  project_id: string;
  kind: string;
  id: string;
  revision: number;
  digest: string;
}

export interface PlanRevisionData extends Dict {
  project_id: string;
  plan_id: string;
  id: string;
  revision: number;
  task_type: PlanTaskType;
  state: string;
  bindings: Dict;
  overrides: Dict;
  parameters: Dict;
  graph: Dict | null;
  effective_config: Dict | null;
  resource_estimate: Dict;
  cost_range: Dict;
  diff: Dict;
  plan_digest: string;
  digest: string;
}

export interface PreflightFieldError {
  field: string;
  reason: string;
  code?: string;
  range?: unknown;
  allowed?: unknown;
}

export interface PreflightIssue {
  code: string;
  field: string;
  reason: string;
  severity: "error" | "warning";
  node?: string | null;
  [k: string]: unknown;
}

export interface PreflightData extends Dict {
  project_id: string;
  plan_id: string;
  plan_revision: number;
  plan_digest: string;
  task_type: PlanTaskType;
  state: "READY" | "BLOCKED";
  plannable: boolean;
  can_confirm: boolean;
  blockers: string[];
  reasons: string[];
  issues: PreflightIssue[];
  field_errors: PreflightFieldError[];
  binding_report: Record<string, {required: boolean; bound: boolean; ok: boolean; reasons: string[]}>;
  model_exempt: boolean;
  parameters: Dict;
  parameter_preview: Dict;
  environment: Dict;
  resource_estimate: Dict;
  cost_range: Dict;
  preflight_digest: string;
}

export interface PlanConfirmationData extends Dict {
  // Native PlanAuthorityStore confirmation receipt shape (never fed into 6-field plan body parsing).
  confirmation_id: string;
  project_id: string;
  plan_id?: string;
  plan_digest: string;
  preflight_digest: string;
  actor?: string;
  issued_at?: number;
  expires_at?: number;
  confirmed: true;
  revoked?: boolean;
}

export interface ChangeEntry {
  field: string;
  before?: unknown;
  after?: unknown;
  key?: string;
  section?: string;
}

export interface PlanPreviewPayload {
  plan: PlanRevisionData;
  preflight: PreflightData;
  confirmation: PlanConfirmationData | null;
  confirmation_valid: boolean;
  confirmation_reasons: string[];
  requires_recompute: boolean;
  diff: Dict;
  changes: ChangeEntry[];
  plan_digest: string;
  preflight_digest: string;
}

export class RunPreflightParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RunPreflightParseError";
  }
}

function assertNoAuthorityClaim(v: Dict, label: string): void {
  for (const flag of ["runnable", "training_authorized", "autostart", "run_authorized", "execution_authorized"]) {
    if (v[flag] === true) throw new RunPreflightParseError(`${label} 声明了禁止的执行权限字段 ${flag}=true`);
  }
  if (v["cuda_context_resident"] === true || v["gpu_allocated"] === true) {
    throw new RunPreflightParseError(`${label} 声明驻留 CUDA / 已分配 GPU，拒绝采信`);
  }
}

export function parsePlanRevision(value: unknown, expectedProjectId?: string): PlanRevisionData {
  if (!isObj(value)) throw new RunPreflightParseError("plan 必须是对象");
  assertNoAuthorityClaim(value, "PlanRevision");
  const projectId = value["project_id"];
  if (typeof projectId !== "string" || !projectId) throw new RunPreflightParseError("plan.project_id 缺失");
  if (expectedProjectId !== undefined && projectId !== expectedProjectId) {
    throw new RunPreflightParseError(`拒绝跨项目计划响应（${projectId} != ${expectedProjectId}）`);
  }
  const planId = typeof value["plan_id"] === "string" ? value["plan_id"] as string
    : typeof value["id"] === "string" ? value["id"] as string : "";
  if (!planId) throw new RunPreflightParseError("plan.plan_id 缺失");
  const revision = value["revision"];
  if (typeof revision !== "number" || !Number.isInteger(revision) || revision < 1) {
    throw new RunPreflightParseError("plan.revision 必须为 >=1 整数");
  }
  const pd1 = value["plan_digest"], pd2 = value["digest"];
  if (!isHex64(pd1) || !isHex64(pd2)) {
    throw new RunPreflightParseError("plan_digest 与 digest 字段必须同时存在且为 64 位十六进制");
  }
  const planDigest = pd1;
  if (pd1 !== pd2) {
    throw new RunPreflightParseError("plan_digest 与 digest 不一致");
  }
  const state = value["state"];
  if (typeof state !== "string" || !PLAN_STATES.has(state)) {
    throw new RunPreflightParseError(`plan.state 非法: ${String(state)}`);
  }
  const taskType = value["task_type"];
  if (typeof taskType !== "string" || !TASK_TYPE_SET.has(taskType)) {
    throw new RunPreflightParseError(`plan.task_type 非法: ${String(taskType)}`);
  }
  for (const k of ["bindings", "overrides", "parameters"]) {
    if (!isObj(value[k])) throw new RunPreflightParseError(`plan.${k} 必须是对象`);
  }
  if (value["graph"] !== null && value["graph"] !== undefined && !isObj(value["graph"])) {
    throw new RunPreflightParseError("plan.graph 必须为对象或 null");
  }
  return {
    ...value,
    project_id: projectId, plan_id: planId, id: planId, revision,
    task_type: taskType as PlanTaskType, state,
    plan_digest: planDigest, digest: planDigest,
    bindings: value["bindings"] as Dict, overrides: value["overrides"] as Dict,
    parameters: value["parameters"] as Dict,
    graph: (value["graph"] as Dict | null | undefined) ?? null,
    effective_config: isObj(value["effective_config"]) ? value["effective_config"] as Dict : null,
    resource_estimate: isObj(value["resource_estimate"]) ? value["resource_estimate"] as Dict : {},
    cost_range: isObj(value["cost_range"]) ? value["cost_range"] as Dict : {},
    diff: isObj(value["diff"]) ? value["diff"] as Dict : {},
  } as PlanRevisionData;
}

export function parsePreflight(value: unknown, expectedProjectId?: string): PreflightData {
  if (!isObj(value)) throw new RunPreflightParseError("preflight 必须是对象");
  assertNoAuthorityClaim(value, "Preflight");
  if (value["confirmation_valid"] === true || value["confirmed"] === true) {
    throw new RunPreflightParseError("Preflight 不得携带 confirmation_valid=true 或 confirmed=true（确认只来自可信 store 记录）");
  }
  const projectId = value["project_id"];
  if (typeof projectId !== "string" || !projectId) throw new RunPreflightParseError("preflight.project_id 缺失");
  if (expectedProjectId !== undefined && projectId !== expectedProjectId) {
    throw new RunPreflightParseError(`拒绝跨项目预检响应（${projectId} != ${expectedProjectId}）`);
  }
  if (!isHex64(value["plan_digest"])) throw new RunPreflightParseError("preflight.plan_digest 非法");
  const f1 = value["preflight_digest"], f2 = value["digest"];
  if (!isHex64(f1) || !isHex64(f2)) {
    throw new RunPreflightParseError("preflight_digest 与 digest 字段必须同时存在且为 64 位十六进制");
  }
  const pfDigest = f1;
  if (f1 !== f2) {
    throw new RunPreflightParseError("preflight_digest 与 digest 不一致");
  }
  const state = value["state"];
  if (state !== "READY" && state !== "BLOCKED") {
    throw new RunPreflightParseError(`preflight.state 必须为 READY 或 BLOCKED，收到 ${String(state)}`);
  }
  const blockersRaw = Array.isArray(value["blockers"]) ? value["blockers"]
    : Array.isArray(value["reasons"]) ? value["reasons"] : [];
  const blockers = blockersRaw.filter((x): x is string => typeof x === "string");
  if ((state === "READY") !== (blockers.length === 0)) {
    throw new RunPreflightParseError("preflight state 与 blockers 不一致（READY 必须无 blockers）");
  }
  const issues: PreflightIssue[] = Array.isArray(value["issues"])
    ? value["issues"].filter(isObj).map(i => ({
      code: typeof i["code"] === "string" ? i["code"] as string : "UNKNOWN",
      field: typeof i["field"] === "string" ? i["field"] as string : "plan",
      reason: typeof i["reason"] === "string" ? i["reason"] as string : "",
      severity: i["severity"] === "warning" ? "warning" as const : "error" as const,
      ...(typeof i["node"] === "string" ? {node: i["node"] as string} : {}),
    }))
    : [];
  const fieldErrors: PreflightFieldError[] = Array.isArray(value["field_errors"])
    ? value["field_errors"].filter(isObj).map(e => ({
      field: typeof e["field"] === "string" ? e["field"] as string : "plan",
      reason: typeof e["reason"] === "string" ? e["reason"] as string : "",
      ...(typeof e["code"] === "string" ? {code: e["code"] as string} : {}),
      ...(e["range"] !== undefined ? {range: e["range"]} : {}),
      ...(e["allowed"] !== undefined ? {allowed: e["allowed"]} : {}),
    }))
    : [];

  const brRaw = isObj(value["binding_report"]) ? value["binding_report"] as Dict : {};
  const bindingReport: PreflightData["binding_report"] = {};
  for (const [k, v] of Object.entries(brRaw)) {
    if (!isObj(v)) continue;
    bindingReport[k] = {
      required: v["required"] === true, bound: v["bound"] === true, ok: v["ok"] === true,
      reasons: Array.isArray(v["reasons"]) ? v["reasons"].filter((x): x is string => typeof x === "string") : [],
    };
  }

  if (state === "READY") {
    for (const row of Object.values(bindingReport)) {
      if (row.required && (!row.ok || !row.bound)) {
        throw new RunPreflightParseError("READY preflight 要求所有必填 binding_report 行 bound 且 ok");
      }
    }
  }

  const planId = typeof value["plan_id"] === "string" ? value["plan_id"] as string : "";
  return {
    ...value,
    project_id: projectId, plan_id: planId,
    plan_revision: typeof value["plan_revision"] === "number" ? value["plan_revision"] as number : 1,
    plan_digest: value["plan_digest"] as string,
    task_type: (value["task_type"] as PlanTaskType) ?? "general",
    state, blockers, reasons: blockers, issues, field_errors: fieldErrors,
    plannable: state === "READY" && blockers.length === 0,
    can_confirm: state === "READY" && blockers.length === 0 && value["can_confirm"] !== false,
    binding_report: bindingReport,
    model_exempt: value["model_exempt"] === true,
    parameters: isObj(value["parameters"]) ? value["parameters"] as Dict : {},
    parameter_preview: isObj(value["parameter_preview"]) ? value["parameter_preview"] as Dict : {},
    environment: isObj(value["environment"]) ? value["environment"] as Dict : {},
    resource_estimate: isObj(value["resource_estimate"]) ? value["resource_estimate"] as Dict : {},
    cost_range: isObj(value["cost_range"]) ? value["cost_range"] as Dict : {},
    preflight_digest: pfDigest,
  } as PreflightData;
}

export function parsePlanConfirmation(value: unknown): PlanConfirmationData {
  if (!isObj(value)) throw new RunPreflightParseError("confirmation 必须是对象");
  assertNoAuthorityClaim(value, "Confirmation");
  if (value["confirmed"] !== true) throw new RunPreflightParseError("confirmation.confirmed 必须为 true");
  if (value["revoked"] === true) throw new RunPreflightParseError("confirmation 已撤销（revoked=true），不可用于运行");
  if (typeof value["confirmation_id"] !== "string" || !(value["confirmation_id"] as string).trim()) {
    throw new RunPreflightParseError("store confirmation 必须携带 confirmation_id");
  }
  if (!isHex64(value["plan_digest"]) || !isHex64(value["preflight_digest"])) {
    throw new RunPreflightParseError("confirmation 缺少合法 plan_digest/preflight_digest");
  }
  const iat = value["issued_at"], exp = value["expires_at"];
  if (iat !== undefined && (typeof iat !== "number" || !Number.isFinite(iat))) {
    throw new RunPreflightParseError("confirmation.issued_at 非法");
  }
  if (exp !== undefined && (typeof exp !== "number" || !Number.isFinite(exp))) {
    throw new RunPreflightParseError("confirmation.expires_at 非法");
  }
  if (typeof iat === "number" && typeof exp === "number" && exp <= iat) {
    throw new RunPreflightParseError("confirmation 有效期窗口非法（expires_at 必须晚于 issued_at）");
  }
  return value as PlanConfirmationData;
}

export function confirmationMatches(plan: PlanRevisionData | null, preflight: PreflightData | null,
                                    confirmation: PlanConfirmationData | null): boolean {
  if (!plan || !preflight || !confirmation) return false;
  return confirmation.project_id === plan.project_id &&
    confirmation.confirmed === true && confirmation.revoked !== true &&
    typeof confirmation.confirmation_id === "string" && confirmation.confirmation_id.length > 0 &&
    confirmation.plan_digest === plan.plan_digest &&
    confirmation.preflight_digest === preflight.preflight_digest &&
    preflight.plan_digest === plan.plan_digest;
}

function normalizeChange(raw: unknown, prefix = ""): ChangeEntry | null {
  if (!isObj(raw) || typeof raw["field"] !== "string") return null;
  const f = raw["field"] as string;
  return {
    field: prefix && !f.startsWith(prefix) ? `${prefix}.${f}` : f,
    before: raw["before"], after: raw["after"],
    ...(typeof raw["key"] === "string" ? {key: raw["key"] as string} : {}),
    ...(typeof raw["section"] === "string" ? {section: raw["section"] as string} : {}),
  };
}

function extractChanges(source: Dict): ChangeEntry[] {
  if (Array.isArray(source["changes"])) {
    const out: ChangeEntry[] = [];
    for (const c of source["changes"]) {
      const n = normalizeChange(c);
      if (n) out.push(n);
    }
    if (out.length) return out;
  }
  const diff = isObj(source["diff"]) ? source["diff"] as Dict : null;
  if (diff && isObj(diff["parameters"])) {
    const pd = diff["parameters"] as Dict;
    if (Array.isArray(pd["changes"])) {
      const out: ChangeEntry[] = [];
      for (const c of pd["changes"]) {
        const n = normalizeChange(c, "parameters");
        if (n) out.push(n);
      }
      return out;
    }
  }
  return [];
}

export function parsePlanPreviewPayload(value: unknown, expectedProjectId?: string): PlanPreviewPayload {
  if (!isObj(value)) throw new RunPreflightParseError("预检响应必须是对象");
  assertNoAuthorityClaim(value, "plans/preview response");
  const planRaw = value["plan"] ?? value["plan_revision"];
  const preflightRaw = value["preflight"];
  const plan = parsePlanRevision(planRaw, expectedProjectId);
  const preflight = parsePreflight(preflightRaw, expectedProjectId);
  if (preflight.plan_digest !== plan.plan_digest || preflight.plan_id !== plan.plan_id) {
    throw new RunPreflightParseError("preflight.plan_digest/plan_id 与 plan 不一致");
  }
  if (value["plan_digest"] !== undefined && value["plan_digest"] !== plan.plan_digest) {
    throw new RunPreflightParseError("响应顶层 plan_digest 与 plan 不一致");
  }
  if (value["preflight_digest"] !== undefined && value["preflight_digest"] !== preflight.preflight_digest) {
    throw new RunPreflightParseError("响应顶层 preflight_digest 与 preflight 不一致");
  }
  let confirmation: PlanConfirmationData | null = null;
  if (value["confirmation"] !== null && value["confirmation"] !== undefined) {
    const c = parsePlanConfirmation(value["confirmation"]);
    if (!confirmationMatches(plan, preflight, c)) {
      throw new RunPreflightParseError("服务端返回的 confirmation 与当前 plan/preflight 摘要不同，已拒绝");
    }
    confirmation = c;
  }
  const cvClaim = value["confirmation_valid"] === true;
  const confirmationValid = cvClaim && confirmationMatches(plan, preflight, confirmation);
  const changesRaw = extractChanges(value);
  const changes = changesRaw.length ? changesRaw : extractChanges({...preflight, diff: plan.diff});
  return {
    plan, preflight, confirmation: confirmationValid ? confirmation : null,
    confirmation_valid: confirmationValid,
    confirmation_reasons: Array.isArray(value["confirmation_reasons"])
      ? (value["confirmation_reasons"] as unknown[]).filter((x): x is string => typeof x === "string") : [],
    requires_recompute: value["requires_recompute"] === true || preflight["requires_recompute"] === true,
    diff: isObj(value["diff"]) ? value["diff"] as Dict : plan.diff,
    changes,
    plan_digest: plan.plan_digest,
    preflight_digest: preflight.preflight_digest,
  };
}

// ---------------------------------------------------------------------------
// Gates & view-model projections
// ---------------------------------------------------------------------------

export interface RunPreflightState {
  projectId: string;
  taskType: PlanTaskType;
  bindings: Dict;
  overrides: Dict;
  plan: PlanRevisionData | null;
  preflight: PreflightData | null;
  confirmation: PlanConfirmationData | null;
  preflightSignature: string | null;
  confirmed: boolean;
  requestKey: string | null;
  busy: "preview" | "save" | "confirm" | "submit" | null;
  error: string | null;
  fieldErrors: PreflightFieldError[];
  notice: string | null;
  lastRunId: string | null;
  epoch: number;
}

export function runPreflightInitialState(
  projectId: string,
  init?: {taskType?: PlanTaskType; bindings?: Dict; overrides?: Dict},
): RunPreflightState {
  return {
    projectId, taskType: init?.taskType ?? "fine_tuning",
    bindings: {...(init?.bindings ?? {})}, overrides: {...(init?.overrides ?? {})},
    plan: null, preflight: null, confirmation: null, preflightSignature: null,
    confirmed: false, requestKey: null, busy: null, error: null, fieldErrors: [],
    notice: null, lastRunId: null, epoch: 0,
  };
}

export function isPreflightCurrent(state: RunPreflightState): boolean {
  if (!state.plan || !state.preflight) return false;
  if (state.preflight.project_id !== state.projectId || state.plan.project_id !== state.projectId) return false;
  if (state.preflight.plan_digest !== state.plan.plan_digest) return false;
  if (!state.preflightSignature) return false;
  const sig = planInputSignature(state.projectId, state.taskType, state.bindings, state.overrides);
  return sig === state.preflightSignature;
}

export interface GateResult {
  ok: boolean;
  reason: string | null;
}

export function preflightConfirmGate(state: RunPreflightState): GateResult {
  if (state.busy !== null) return {ok: false, reason: "请求进行中，请稍候"};
  if (!state.plan || !state.preflight) return {ok: false, reason: "尚未生成当前输入的计划预检"};
  if (!isPreflightCurrent(state)) {
    return {ok: false, reason: PREFLIGHT_INVALIDATED_NOTICE};
  }
  const p = state.preflight;
  if (p.environment && p.environment["stale"] === true) {
    return {ok: false, reason: BLOCKER_LABELS["SNAPSHOT_STALE"]!};
  }
  if (p.state !== "READY" || !p.plannable || p.blockers.length > 0 || !p.can_confirm) {
    return {ok: false, reason: `预检未通过（BLOCKED）：${p.blockers.map(blockerLabel).join("、") || "存在阻塞项"}`};
  }
  return {ok: true, reason: null};
}

export function runSubmitGate(state: RunPreflightState): GateResult {
  const base = preflightConfirmGate(state);
  if (!base.ok) return base;
  if (state.confirmation && !confirmationMatches(state.plan, state.preflight, state.confirmation)) {
    return {ok: false, reason: "确认回执与当前计划/预检摘要不一致，须重新预检确认"};
  }
  if (!state.confirmed) {
    return {ok: false, reason: BLOCKER_LABELS["CONFIRMATION_REQUIRED"]!};
  }
  if (!state.requestKey) {
    return {ok: false, reason: "缺少绑定当前预检的 request_key，请重新预检"};
  }
  return {ok: true, reason: null};
}

export function blockerLabel(code: string): string {
  return BLOCKER_LABELS[code] ? `${code}（${BLOCKER_LABELS[code]}）` : code;
}

export function bindingLabel(key: string): string {
  return BINDING_LABELS[key] ?? key;
}

export interface BindingReportViewRow {
  key: string;
  label: string;
  required: boolean;
  bound: boolean;
  ok: boolean;
  statusLabel: string;
  reasons: string[];
  targetSummary: string;
}

export function bindingReportRows(preflight: PreflightData | null): BindingReportViewRow[] {
  if (!preflight) return [];
  const br = preflight.binding_report || {};
  const keys: string[] = [
    ...MAIN_BINDING_KEYS,
    ...Object.keys(br).filter(k => !(MAIN_BINDING_KEYS as readonly string[]).includes(k)),
  ];
  return keys.map(k => {
    const r = br[k] ?? {required: false, bound: false, ok: false, reasons: []};
    const statusLabel = !r.required && !r.bound ? "未绑定（可选/豁免）"
      : r.ok ? "已绑定/就绪"
      : "阻塞";
    return {
      key: k, label: bindingLabel(k), required: r.required, bound: r.bound, ok: r.ok,
      statusLabel, reasons: r.reasons,
      targetSummary: r.reasons.length ? r.reasons.map(blockerLabel).join("；") : (r.bound ? "已固定引用/摘要" : "—"),
    };
  });
}

export interface ParamPreviewViewRow {
  name: string;
  defaultText: string;
  presetText: string;
  overrideText: string;
  actualText: string;
  source: string;
  targetsText: string;
}

export function parameterPreviewRows(preflight: PreflightData | null): ParamPreviewViewRow[] {
  if (!preflight) return [];
  const pp = preflight.parameter_preview || {};
  return Object.keys(pp).sort().map(name => {
    const raw = pp[name];
    const row = isObj(raw) ? raw : {actual: raw};
    const targets = Array.isArray(row["targets"]) ? row["targets"] : [];
    return {
      name,
      defaultText: formatValue(row["default"]),
      presetText: row["preset"] === null || row["preset"] === undefined ? "—" : formatValue(row["preset"]),
      overrideText: row["override"] === null || row["override"] === undefined ? "—" : formatValue(row["override"]),
      actualText: formatValue(row["actual"] !== undefined ? row["actual"] : row["value"]),
      source: typeof row["source"] === "string" ? row["source"] as string : "—",
      targetsText: targets.length ? targets.map(String).join(", ") : "（图/非训练参数）",
    };
  });
}

export interface GraphNodeViewRow {
  id: string;
  kind: string;
  capability: string;
  bound: boolean;
  dependsText: string;
  inputsText: string;
  paramsText: string;
  unboundText: string;
}

export function graphNodeRows(graph: Dict | null | undefined): GraphNodeViewRow[] {
  if (!graph || !Array.isArray(graph["nodes"])) return [];
  return (graph["nodes"] as unknown[]).filter(isObj).map(n => {
    const unbound = Array.isArray(n["unbound_slots"]) ? n["unbound_slots"].map(String) : [];
    const inputs = isObj(n["inputs"]) ? n["inputs"] : {};
    const params = isObj(n["parameters"]) ? n["parameters"] : {};
    const deps = Array.isArray(n["depends_on"]) ? n["depends_on"].map(String) : [];
    return {
      id: String(n["id"] ?? ""),
      kind: String(n["kind"] ?? "capability"),
      capability: String(n["capability"] ?? "typed"),
      bound: n["bound"] !== false,
      dependsText: deps.length ? deps.join(", ") : "—",
      inputsText: Object.keys(inputs).length ? Object.entries(inputs).map(([k, v]) => `${k}=${shortSummary(v)}`).join("; ") : "—",
      paramsText: Object.keys(params).length ? Object.entries(params).map(([k, v]) => `${k}=${formatValue(v)}`).join(", ") : "—",
      unboundText: unbound.length ? unbound.join(", ") : "无",
    };
  });
}

function shortSummary(v: unknown): string {
  if (v === null || v === undefined) return "未绑定";
  if (isObj(v)) {
    if (typeof v["id"] === "string") return v["id"];
    if (typeof v["model_id"] === "string") return v["model_id"];
    if (typeof v["direction"] === "string") return `${v["direction"]}@${String(v["digest"] ?? "").slice(0, 8)}`;
  }
  return formatValue(v);
}

export function toDeTasksFromGraph(graph: Dict | null | undefined): DeTask[] {
  const rows = graphNodeRows(graph);
  const ids = new Set(rows.map(r => r.id));
  const rawNodes = graph && Array.isArray(graph["nodes"]) ? graph["nodes"] : [];
  const depMap = new Map<string, string[]>();
  for (const n of rawNodes) {
    if (!isObj(n)) continue;
    const id = String(n["id"] ?? "");
    const deps = Array.isArray(n["depends_on"]) ? n["depends_on"].map(String).filter(d => ids.has(d) && d !== id) : [];
    depMap.set(id, Array.from(new Set(deps)).slice(0, 128));
  }
  return rows.map(r => ({
    id: r.id,
    label: `${r.id} · ${r.capability}${r.bound ? "" : "（未完全绑定）"}`,
    status: "pending",
    dependsOn: depMap.get(r.id) ?? [],
  }));
}

export function extractChangesFromPlan(
  plan: PlanRevisionData | null, preflight: PreflightData | null, changes?: ChangeEntry[],
): ChangeEntry[] {
  if (changes && changes.length) return changes;
  if (plan) {
    const direct = extractChanges({diff: plan.diff});
    if (direct.length) return direct;
  }
  if (preflight && Array.isArray(preflight["changes"])) {
    const out: ChangeEntry[] = [];
    for (const c of preflight["changes"] as unknown[]) {
      const n = normalizeChange(c);
      if (n) out.push(n);
    }
    return out;
  }
  return [];
}

export function extractServerReasons(errBody: unknown): string[] {
  if (!isObj(errBody)) return [];
  const reasons: string[] = [];
  if (Array.isArray(errBody["reasons"])) {
    for (const r of errBody["reasons"]) if (typeof r === "string") reasons.push(r);
  }
  if (Array.isArray(errBody["blockers"])) {
    for (const r of errBody["blockers"]) if (typeof r === "string" && !reasons.includes(r)) reasons.push(r);
  }
  if (Array.isArray(errBody["detail"])) {
    for (const d of errBody["detail"]) if (isObj(d) && typeof d["msg"] === "string") reasons.push(d["msg"] as string);
  } else if (typeof errBody["detail"] === "string") {
    const d = errBody["detail"] as string;
    for (const code of Object.keys(BLOCKER_LABELS)) {
      if (d.includes(code)) reasons.push(code);
    }
  }
  return Array.from(new Set(reasons));
}

const STALE_OR_MISMATCH_CODES = new Set([
  "SNAPSHOT_STALE", "PLAN_DIGEST_MISMATCH", "PREFLIGHT_DIGEST_MISMATCH",
  "PREFLIGHT_NOT_READY", "CONFIRMATION_REQUIRED", "ENVIRONMENT_CAPABILITY_HOLD",
  "OVERRIDES_CHANGED", "CONFIRMATION_EXPIRED", "CONFIRMATION_REVOKED", "FIT_ADMISSION_REJECTED", "FIT_ADMISSION_UNVERIFIED",
]);

export function reasonsRequireRecompute(reasons: string[]): boolean {
  return reasons.some(r => STALE_OR_MISMATCH_CODES.has(r) || Array.from(STALE_OR_MISMATCH_CODES).some(c => r.includes(c)));
}

function hasTopLevelForeignProject(bindings: Dict, projectId: string): string | null {
  const checkObj = (o: unknown): string | null => {
    if (!isObj(o)) return null;
    if (typeof o["project_id"] === "string" && o["project_id"] !== projectId) return o["project_id"] as string;
    if (isObj(o["ref"]) && typeof (o["ref"] as Dict)["project_id"] === "string" &&
        (o["ref"] as Dict)["project_id"] !== projectId) return (o["ref"] as Dict)["project_id"] as string;
    return null;
  };
  for (const [k, v] of Object.entries(bindings)) {
    if (k === "template" && isObj(v) && Array.isArray(v["nodes"])) {
      // Full TemplateRevision body is checked by server 05A compiler; also verify top-level project_id.
      if (typeof v["project_id"] === "string" && v["project_id"] !== projectId) return v["project_id"] as string;
      continue;
    }
    if (Array.isArray(v)) {
      for (const item of v) {
        const f = checkObj(item);
        if (f) return `${k}:${f}`;
      }
    } else if (isObj(v)) {
      const direct = checkObj(v);
      if (direct) return `${k}:${direct}`;
      // One level of mapping-of-views (views: {fit: ViewRef}).
      for (const inner of Object.values(v)) {
        const f = checkObj(inner);
        if (f) return `${k}:${f}`;
      }
    }
  }
  return null;
}

export type BuildPreviewInputResult =
  | {ok: true; input: {bindings: Dict; overrides: Dict}}
  | {ok: false; error: string; fieldErrors: PreflightFieldError[]};

export function buildPlanPreviewInput(state: Pick<
  RunPreflightState, "projectId" | "taskType" | "bindings" | "overrides"
>): BuildPreviewInputResult {
  const projectId = state.projectId.trim();
  if (!projectId) return {ok: false, error: "缺少 project_id", fieldErrors: [{field: "project_id", reason: "project_id 必填"}]};
  if (containsNonFinite(state.overrides) || containsNonFinite(state.bindings)) {
    return {
      ok: false, error: "bindings/overrides 包含 NaN/Infinity 非有限数值，请修正后再预检",
      fieldErrors: [{field: "overrides", code: "NON_FINITE_PARAMETER", reason: "非有限数值拒绝提交"}],
    };
  }
  for (const flag of ["runnable", "training_authorized", "autostart", "run_authorized", "execution_authorized"]) {
    if (state.overrides[flag] === true || state.bindings[flag] === true) {
      return {
        ok: false, error: `客户端输入不得声明权限标志 ${flag}=true`,
        fieldErrors: [{field: `overrides.${flag}`, code: "FORGED_CLAIM", reason: "禁止伪造执行权限"}],
      };
    }
  }
  const foreign = hasTopLevelForeignProject(state.bindings, projectId);
  if (foreign) {
    return {
      ok: false, error: `检测到跨项目引用（${foreign}），跨项目复用须显式导入形成新引用`,
      fieldErrors: [{field: "bindings", code: "CROSS_PROJECT_REFERENCE", reason: foreign}],
    };
  }
  let bindings: Dict, overrides: Dict;
  try {
    bindings = JSON.parse(JSON.stringify(state.bindings)) as Dict;
    overrides = JSON.parse(JSON.stringify(state.overrides)) as Dict;
  } catch {
    return {ok: false, error: "bindings/overrides 无法序列化为 JSON", fieldErrors: []};
  }
  bindings["task_type"] = state.taskType;
  return {ok: true, input: {bindings, overrides}};
}

// ---------------------------------------------------------------------------
// Reducer
// ---------------------------------------------------------------------------

export type RunPreflightAction =
  | {type: "taskType/change"; taskType: PlanTaskType}
  | {type: "binding/set"; key: string; value: unknown}
  | {type: "bindings/set"; bindings: Dict}
  | {type: "override/set"; key: string; value: unknown}
  | {type: "overrides/set"; overrides: Dict}
  | {type: "preview/start"}
  | {type: "preview/success"; payload: PlanPreviewPayload; signature: string; requestKey: string; epoch: number}
  | {type: "preview/failure"; message: string; fieldErrors: PreflightFieldError[]; epoch: number}
  | {type: "confirm/set"; confirmed: boolean}
  | {type: "confirm/start"}
  | {type: "confirm/success"; confirmation: PlanConfirmationData; epoch: number}
  | {type: "confirm/failure"; message: string; invalidateConfirmation: boolean; epoch: number}
  | {type: "submit/start"}
  | {type: "submit/success"; runId: string | null; epoch: number}
  | {type: "submit/failure"; message: string; reasons: string[]; invalidateConfirmation: boolean; epoch: number}
  | {type: "notice/set"; message: string | null}
  | {type: "reset/project"; projectId: string};

function touchPlanInputs(state: RunPreflightState, patch: Partial<RunPreflightState>): RunPreflightState {
  const hadPreflight = state.preflight !== null;
  return {
    ...state, ...patch,
    confirmed: false, confirmation: null, requestKey: null,
    error: null, fieldErrors: [], busy: null,
    notice: hadPreflight ? PREFLIGHT_INVALIDATED_NOTICE : state.notice,
    epoch: state.epoch + 1,
  };
}

export function runPreflightReducer(state: RunPreflightState, action: RunPreflightAction): RunPreflightState {
  switch (action.type) {
    case "taskType/change":
      if (action.taskType === state.taskType) return state;
      return touchPlanInputs(state, {taskType: action.taskType});
    case "binding/set":
      return touchPlanInputs(state, {bindings: {...state.bindings, [action.key]: action.value}});
    case "bindings/set":
      return touchPlanInputs(state, {bindings: {...action.bindings}});
    case "override/set": {
      if (action.value !== undefined && stableStringify(state.overrides[action.key]) === stableStringify(action.value) && action.key in state.overrides) return state;
      const nextOverrides = {...state.overrides};
      if (action.value === undefined) delete nextOverrides[action.key];
      else nextOverrides[action.key] = action.value;
      return touchPlanInputs(state, {overrides: nextOverrides});
    }
    case "overrides/set":
      return touchPlanInputs(state, {overrides: {...action.overrides}});
    case "preview/start":
      return {...state, busy: "preview", error: null, fieldErrors: []};
    case "preview/success": {
      if (action.epoch !== state.epoch) return state;
      const p = action.payload;
      const hasValidServerConf = p.confirmation_valid && confirmationMatches(p.plan, p.preflight, p.confirmation);
      return {
        ...state,
        plan: p.plan, preflight: p.preflight,
        confirmation: hasValidServerConf ? p.confirmation : null,
        preflightSignature: action.signature,
        confirmed: hasValidServerConf, requestKey: action.requestKey,
        busy: null, error: null, fieldErrors: [],
        notice: p.preflight.state === "READY"
          ? (hasValidServerConf ? null : "预检通过（READY）。请核对实际参数与图后显式勾选确认；确认不等于训练授权。")
          : `预检阻塞（BLOCKED）：${p.preflight.blockers.length} 个阻塞项，请按列表修正后重新预检。`,
      };
    }
    case "preview/failure":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state, plan: null, preflight: null, confirmation: null, preflightSignature: null,
        confirmed: false, requestKey: null, busy: null,
        error: action.message, fieldErrors: action.fieldErrors, notice: null,
      };
    case "confirm/set":
      return {
        ...state,
        busy: !action.confirmed && state.busy === "confirm" ? null : state.busy,
        confirmed: action.confirmed && preflightConfirmGate(state).ok,
        ...(action.confirmed ? {} : {confirmation: null}),
      };
    case "confirm/start":
      return {...state, busy: "confirm", confirmed: false, confirmation: null, error: null};
    case "confirm/success": {
      if (action.epoch !== state.epoch) return state;
      if (!confirmationMatches(state.plan, state.preflight, action.confirmation)) {
        return {
          ...state, busy: null, confirmed: false, confirmation: null,
          error: "服务端确认回执与当前计划/预检摘要不一致，已拒绝",
        };
      }
      return {
        ...state, busy: null, confirmed: true, confirmation: action.confirmation,
        error: null, fieldErrors: [],
        notice: "服务端已签发当前预检的独立确认回执（confirmation_id 已绑定，不授予训练权限）；可提交运行意向。",
      };
    }
    case "confirm/failure":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state, busy: null, confirmed: false, confirmation: null, error: action.message,
        ...(action.invalidateConfirmation ? {
          requestKey: null, notice: PREFLIGHT_INVALIDATED_NOTICE,
        } : {}),
      };
    case "submit/start":
      return {...state, busy: "submit", error: null};
    case "submit/success":
      if (action.epoch !== state.epoch) return state;
      return {...state, busy: null, lastRunId: action.runId, error: null,
              notice: action.runId ? `已提交计划运行（run_id=${action.runId}）。训练准入仍由后端注册表与租约复核。` : "已提交运行请求（等待服务端 run_id）。"};
    case "submit/failure":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state, busy: null, error: action.message,
        ...(action.invalidateConfirmation ? {
          confirmed: false, confirmation: null, requestKey: null,
          notice: PREFLIGHT_INVALIDATED_NOTICE,
        } : {}),
      };
    case "notice/set":
      return {...state, notice: action.message};
    case "reset/project":
      return runPreflightInitialState(action.projectId);
    default:
      return state;
  }
}

// ---------------------------------------------------------------------------
// HTTP client (L2 routes; injectable fetcher; strict response validation)
// ---------------------------------------------------------------------------

export type RunPreflightClient = {
  previewPlan(
    projectId: string, input: {bindings: Dict; overrides: Dict},
    opts?: {signal?: AbortSignal},
  ): Promise<PlanPreviewPayload>;
  savePlan?(
    projectId: string, input: {bindings: Dict; overrides: Dict; preview_digest?: string},
    opts?: {signal?: AbortSignal},
  ): Promise<Dict>;
  confirmPlan?(
    projectId: string, planId: string,
    input: {
      plan_digest: string; preflight_digest: string; confirmed: boolean; request_key?: string;
    },
    opts?: {signal?: AbortSignal},
  ): Promise<PlanConfirmationData>;
  submitRun(
    projectId: string, planId: string,
    input: {
      plan_digest: string; preflight_digest: string; confirmed: boolean; request_key: string;
      confirmation_id?: string;
    },
    opts?: {signal?: AbortSignal},
  ): Promise<{runId: string | null; raw: Dict}>;
};

export class RunPreflightHttpError extends Error {
  readonly status: number;
  readonly fieldErrors: PreflightFieldError[];
  readonly reasons: string[];
  readonly body: unknown;

  constructor(message: string, status: number, opts?: {fieldErrors?: PreflightFieldError[]; reasons?: string[]; body?: unknown}) {
    super(message);
    this.name = "RunPreflightHttpError";
    this.status = status;
    this.fieldErrors = opts?.fieldErrors ?? [];
    this.reasons = opts?.reasons ?? [];
    this.body = opts?.body;
  }
}

function fieldErrorsFromUnknown(raw: unknown): PreflightFieldError[] {
  if (!Array.isArray(raw)) return [];
  const out: PreflightFieldError[] = [];
  for (const item of raw) {
    if (isObj(item)) {
      out.push({
        field: typeof item["field"] === "string" ? item["field"] as string : "request",
        reason: typeof item["reason"] === "string" ? item["reason"] as string
          : typeof item["msg"] === "string" ? item["msg"] as string : String(item["reason"] ?? "invalid"),
        ...(typeof item["code"] === "string" ? {code: item["code"] as string} : {}),
      });
    } else if (typeof item === "string") {
      out.push({field: "request", reason: item});
    }
  }
  return out;
}

export function createRunPreflightClient(
  fetcher: typeof fetch = fetch, basePath = "/api/v1",
): RunPreflightClient {
  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const method = (init.method ?? "GET").toUpperCase();
    const headers: Record<string, string> = {
      Accept: "application/json",
      ...(method !== "GET" ? {"Content-Type": "application/json"} : {}),
      ...((init.headers as Record<string, string> | undefined) ?? {}),
    };
    const response = await fetcher(basePath + path, {...init, method, headers});
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      throw new RunPreflightHttpError(`应用服务未返回 JSON (HTTP ${response.status})`, response.status);
    }
    if (!response.ok) {
      const root = isObj(body) ? body : {};
      const detailObj = isObj(root["detail"]) ? root["detail"] as Dict : null;
      const fieldErrors = fieldErrorsFromUnknown(root["field_errors"] ?? detailObj?.["field_errors"] ?? root["detail"]);
      const reasons = extractServerReasons(detailObj ?? root);
      const detailText = typeof root["detail"] === "string" ? root["detail"]
        : fieldErrors.length ? fieldErrors.map(f => `${f.field}: ${f.reason}`).join("；")
        : reasons.length ? reasons.join("、")
        : `HTTP ${response.status}`;
      throw new RunPreflightHttpError(`HTTP ${response.status}：${detailText}`, response.status, {
        fieldErrors, reasons, body,
      });
    }
    return body;
  }

  const enc = encodeURIComponent;

  return {
    async previewPlan(projectId, input, opts) {
      const body = await request(`/projects/${enc(projectId)}/plans/preview`, {
        method: "POST",
        body: JSON.stringify({bindings: input.bindings, overrides: input.overrides}),
        signal: opts?.signal,
      });
      try {
        return parsePlanPreviewPayload(body, projectId);
      } catch (err) {
        if (err instanceof RunPreflightParseError) {
          throw new RunPreflightHttpError(err.message, 200, {body});
        }
        throw err;
      }
    },

    async savePlan(projectId, input, opts) {
      const body = await request(`/projects/${enc(projectId)}/plans`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      if (!isObj(body)) throw new RunPreflightParseError("POST plans 响应必须为对象");
      return body;
    },

    async confirmPlan(projectId, planId, input, opts) {
      const body = await request(`/projects/${enc(projectId)}/plans/${enc(planId)}/confirm`, {
        method: "POST",
        body: JSON.stringify({
          plan_digest: input.plan_digest, preflight_digest: input.preflight_digest,
          confirmed: input.confirmed,
          ...(input.request_key ? {request_key: input.request_key} : {}),
        }),
        signal: opts?.signal,
      });
      try {
        if (isObj(body) && body["confirmation_valid"] === false) {
          throw new RunPreflightParseError("服务端确认回执 confirmation_valid=false，已拒绝");
        }
        const rawConf = isObj(body) && isObj(body["confirmation"]) ? body["confirmation"] : body;
        const conf = parsePlanConfirmation(rawConf);
        if (conf.project_id !== projectId) {
          throw new RunPreflightParseError(`拒绝跨项目确认回执（${conf.project_id} != ${projectId}）`);
        }
        if (isObj(body) && body["plan_digest"] !== undefined && body["plan_digest"] !== conf.plan_digest) {
          throw new RunPreflightParseError("确认响应顶层 plan_digest 与回执不一致");
        }
        if (isObj(body) && body["preflight_digest"] !== undefined && body["preflight_digest"] !== conf.preflight_digest) {
          throw new RunPreflightParseError("确认响应顶层 preflight_digest 与回执不一致");
        }
        return conf;
      } catch (err) {
        if (err instanceof RunPreflightParseError) {
          throw new RunPreflightHttpError(err.message, 200, {body});
        }
        throw err;
      }
    },

    async submitRun(projectId, planId, input, opts) {
      const body = await request(`/projects/${enc(projectId)}/plans/${enc(planId)}/runs`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      const raw = isObj(body) ? body : {};
      const runObj = isObj(raw["run"]) ? raw["run"] as Dict : null;
      const runId = typeof raw["run_id"] === "string" ? raw["run_id"]
        : typeof raw["id"] === "string" ? raw["id"]
        : runObj && typeof runObj["id"] === "string" ? runObj["id"] as string : null;
      return {runId, raw};
    },
  };
}

// ---------------------------------------------------------------------------
// Controller (AbortController + epoch/seq guards, disposable)
// ---------------------------------------------------------------------------

export interface RunPreflightActions {
  preview(opts?: {signal?: AbortSignal}): Promise<boolean>;
  save(opts?: {signal?: AbortSignal}): Promise<boolean>;
  confirm?(opts?: {signal?: AbortSignal}): Promise<boolean>;
  setConfirmed(confirmed: boolean): void;
  editOverride(key: string, value: unknown): void;
  editTaskType(taskType: PlanTaskType): void;
  applyOverridesJson(text: string): boolean;
  submit(opts?: {signal?: AbortSignal}): Promise<boolean>;
  dispose(): void;
}

export interface CreateRunPreflightControllerOptions {
  project: string | null;
  client: RunPreflightClient;
  getState: () => RunPreflightState;
  dispatch: (action: RunPreflightAction) => void;
  requestKeyFactory?: () => string;
}

export function createRunPreflightController(options: CreateRunPreflightControllerOptions): RunPreflightActions {
  const {client, getState, dispatch, requestKeyFactory} = options;
  let disposed = false;
  let seq = 0;
  let acPreview: AbortController | null = null;
  let acSubmit: AbortController | null = null;
  let acConfirm: AbortController | null = null;
  let confirmSeq = 0;

  const makeKey = (): string => requestKeyFactory ? requestKeyFactory() : defaultRequestKey();

  function linkExternalSignal(ac: AbortController, external?: AbortSignal): () => void {
    if (!external) return () => {};
    const onAbort = () => ac.abort();
    if (external.aborted) ac.abort();
    else external.addEventListener("abort", onAbort, {once: true});
    return () => external.removeEventListener("abort", onAbort);
  }

  function errInfo(err: unknown): {message: string; fieldErrors: PreflightFieldError[]; reasons: string[]} {
    if (err instanceof RunPreflightHttpError) {
      return {message: err.message, fieldErrors: err.fieldErrors, reasons: err.reasons};
    }
    if (err instanceof Error) {
      const code = (err as Error & {code?: string}).code;
      return {message: code ? `${code}: ${err.message}` : err.message, fieldErrors: [], reasons: code ? [code] : []};
    }
    return {message: String(err ?? "未知错误"), fieldErrors: [], reasons: []};
  }

  async function runConfirm(opts?: {signal?: AbortSignal}): Promise<boolean> {
    const state = getState();
    if (disposed) return false;
    if (typeof client.confirmPlan !== "function") {
      const ok = preflightConfirmGate(state).ok;
      dispatch({type: "confirm/set", confirmed: true});
      return ok;
    }
    if (state.busy !== null) return false;
    const projectId = options.project ?? state.projectId;
    const gate = preflightConfirmGate(state);
    if (!gate.ok || !state.plan || !state.preflight) {
      dispatch({
        type: "confirm/failure", message: gate.reason ?? "当前预检不可确认",
        invalidateConfirmation: false, epoch: state.epoch,
      });
      return false;
    }
    const epoch = state.epoch;
    acConfirm?.abort();
    const ac = new AbortController();
    acConfirm = ac;
    const myConfirmSeq = ++confirmSeq;
    const unlink = linkExternalSignal(ac, opts?.signal);
    dispatch({type: "confirm/start"});
    try {
      const conf = await client.confirmPlan(projectId, state.plan.plan_id, {
        plan_digest: state.plan.plan_digest,
        preflight_digest: state.preflight.preflight_digest,
        confirmed: true,
        request_key: makeKey(),
      }, {signal: ac.signal});
      if (disposed || ac.signal.aborted || myConfirmSeq !== confirmSeq || getState().epoch !== epoch) return false;
      if (!confirmationMatches(state.plan, state.preflight, conf)) {
        dispatch({
          type: "confirm/failure", message: "服务端确认回执与当前计划/预检摘要不一致，已拒绝",
          invalidateConfirmation: true, epoch,
        });
        return false;
      }
      dispatch({type: "confirm/success", confirmation: conf, epoch});
      return true;
    } catch (err) {
      if (disposed || ac.signal.aborted || myConfirmSeq !== confirmSeq || getState().epoch !== epoch) return false;
      const info = errInfo(err);
      const unpinnedOnly = info.reasons.length > 0 &&
        info.reasons.every(r => r === "PLAN_NOT_FOUND_IN_STORE" || r === "PREFLIGHT_NOT_FOUND_IN_STORE");
      const invalidate = !unpinnedOnly && (
        reasonsRequireRecompute(info.reasons) || info.reasons.some(r => r.includes("CONFIRMATION_"))
      );
      dispatch({
        type: "confirm/failure", message: info.message,
        invalidateConfirmation: invalidate, epoch,
      });
      return false;
    } finally {
      unlink();
      if (acConfirm === ac) acConfirm = null;
    }
  }

  return {
    async preview(opts) {
      const state = getState();
      const projectId = options.project ?? state.projectId;
      const built = buildPlanPreviewInput({...state, projectId});
      if (!built.ok) {
        dispatch({type: "preview/failure", message: built.error, fieldErrors: built.fieldErrors, epoch: state.epoch});
        return false;
      }
      if (!client || typeof client.previewPlan !== "function") {
        dispatch({type: "preview/failure", message: "未配置预检 client", fieldErrors: [], epoch: state.epoch});
        return false;
      }
      acPreview?.abort();
      const ac = new AbortController();
      acPreview = ac;
      const mySeq = ++seq;
      const epoch = state.epoch;
      const unlink = linkExternalSignal(ac, opts?.signal);
      const uiSignature = planInputSignature(projectId, state.taskType, state.bindings, state.overrides);
      dispatch({type: "preview/start"});
      try {
        const payload = await client.previewPlan(projectId, built.input, {signal: ac.signal});
        if (disposed || ac.signal.aborted || mySeq !== seq || getState().epoch !== epoch) return false;
        dispatch({
          type: "preview/success", payload,
          signature: uiSignature,
          requestKey: makeKey(), epoch,
        });
        return true;
      } catch (err) {
        if (disposed || ac.signal.aborted || mySeq !== seq || getState().epoch !== epoch) return false;
        const info = errInfo(err);
        dispatch({
          type: "preview/failure", message: info.message,
          fieldErrors: info.fieldErrors.length ? info.fieldErrors : info.reasons.map(r => ({field: "preflight", code: r, reason: blockerLabel(r)})),
          epoch,
        });
        return false;
      } finally {
        unlink();
      }
    },

    async save(opts) {
      const state = getState();
      if (typeof client.savePlan !== "function") return false;
      const built = buildPlanPreviewInput({...state, projectId: options.project ?? state.projectId});
      if (!built.ok) {
        dispatch({type: "notice/set", message: built.error});
        return false;
      }
      try {
        const pid = options.project ?? state.projectId;
        const res = await client.savePlan(pid, {
          ...built.input,
          ...(state.plan?.plan_digest ? {preview_digest: state.plan.plan_digest} : {}),
        }, {signal: opts?.signal});
        if (disposed) return false;
        const savedPlanRaw = res["plan"] ?? res["plan_revision"] ?? res;
        const savedPlan = parsePlanRevision(savedPlanRaw, options.project ?? state.projectId);
        const next = getState();
        if (next.preflight && isPreflightCurrent(next)) {
          const payload: PlanPreviewPayload = {
            plan: savedPlan, preflight: next.preflight, confirmation: next.confirmation,
            confirmation_valid: next.confirmed && confirmationMatches(savedPlan, next.preflight, next.confirmation),
            confirmation_reasons: [], requires_recompute: false, diff: savedPlan.diff,
            changes: extractChangesFromPlan(savedPlan, next.preflight),
            plan_digest: savedPlan.plan_digest, preflight_digest: next.preflight.preflight_digest,
          };
          dispatch({
            type: "preview/success", payload,
            signature: planInputSignature(next.projectId, next.taskType, next.bindings, next.overrides),
            requestKey: makeKey(), epoch: next.epoch,
          });
        }
        dispatch({type: "notice/set", message: `计划版本已固定（revision=${savedPlan.revision}, digest=${shortDigest(savedPlan.plan_digest)}）`});
        return true;
      } catch (err) {
        if (disposed) return false;
        const info = errInfo(err);
        dispatch({type: "notice/set", message: `保存计划版本失败：${info.message}`});
        return false;
      }
    },

    setConfirmed(confirmed) {
      if (disposed) return;
      if (!confirmed) {
        // Cancel in-flight server confirmation so a late /confirm response can
        // never restore confirmed=true after user unchecked. Also release busy.
        confirmSeq += 1;
        acConfirm?.abort();
        acConfirm = null;
        dispatch({type: "confirm/set", confirmed: false});
        return;
      }
      if (typeof client.confirmPlan === "function") {
        void runConfirm();
        return;
      }
      dispatch({type: "confirm/set", confirmed});
    },

    editOverride(key, value) {
      if (!disposed) dispatch({type: "override/set", key, value});
    },

    editTaskType(taskType) {
      if (!disposed) dispatch({type: "taskType/change", taskType});
    },

    applyOverridesJson(text) {
      if (disposed) return false;
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        dispatch({type: "notice/set", message: "附加覆盖 JSON 语法错误，未应用（原输入保留）"});
        return false;
      }
      if (!isObj(parsed)) {
        dispatch({type: "notice/set", message: "附加覆盖必须是 JSON 对象，未应用"});
        return false;
      }
      if (containsNonFinite(parsed)) {
        dispatch({type: "notice/set", message: "附加覆盖包含非有限数值，未应用"});
        return false;
      }
      dispatch({type: "overrides/set", overrides: parsed});
      return true;
    },

    async confirm(opts) {
      return runConfirm(opts);
    },

    async submit(opts) {
      const state = getState();
      const gate = runSubmitGate(state);
      const serverConfOk = typeof client.confirmPlan !== "function" ||
        (!!state.confirmation && confirmationMatches(state.plan, state.preflight, state.confirmation));
      if (!gate.ok || !state.plan || !state.preflight || !state.requestKey || !serverConfOk) {
        dispatch({
          type: "submit/failure", message: gate.reason ?? "提交门禁未通过",
          reasons: ["SUBMIT_GATE_BLOCKED"], invalidateConfirmation: false, epoch: state.epoch,
        });
        return false;
      }
      const projectId = options.project ?? state.projectId;
      const epoch = state.epoch;
      acSubmit?.abort();
      const ac = new AbortController();
      acSubmit = ac;
      const unlink = linkExternalSignal(ac, opts?.signal);
      dispatch({type: "submit/start"});
      try {
        const input: Parameters<RunPreflightClient["submitRun"]>[2] = {
          plan_digest: state.plan.plan_digest,
          preflight_digest: state.preflight.preflight_digest,
          confirmed: true,
          request_key: state.requestKey,
          ...(state.confirmation?.confirmation_id ? {confirmation_id: state.confirmation.confirmation_id} : {}),
        };
        const res = await client.submitRun(projectId, state.plan.plan_id, input, {signal: ac.signal});
        if (disposed || ac.signal.aborted || getState().epoch !== epoch) return false;
        dispatch({type: "submit/success", runId: res.runId, epoch});
        return true;
      } catch (err) {
        if (disposed || ac.signal.aborted || getState().epoch !== epoch) return false;
        const info = errInfo(err);
        const invalidate = reasonsRequireRecompute(info.reasons);
        dispatch({
          type: "submit/failure", message: info.message, reasons: info.reasons,
          invalidateConfirmation: invalidate, epoch,
        });
        return false;
      } finally {
        unlink();
      }
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      confirmSeq += 1;
      acPreview?.abort();
      acSubmit?.abort();
      acConfirm?.abort();
      acPreview = null;
      acSubmit = null;
      acConfirm = null;
    },
  };
}

// ---------------------------------------------------------------------------
// View & Panel components
// ---------------------------------------------------------------------------

export interface RunPreflightViewProps {
  state: RunPreflightState;
  actions: RunPreflightActions;
  disabled?: boolean;
}

function BoolTag({ok, yes, no}: {ok: boolean; yes: string; no: string}) {
  return <Tag color={ok ? "green" : "red"}>{ok ? yes : no}</Tag>;
}

export function RunPreflightView({state, actions, disabled = false}: RunPreflightViewProps): ReactNode {
  const [jsonText, setJsonText] = useState(() => JSON.stringify(state.overrides, null, 2));
  const [jsonError, setJsonError] = useState<string | null>(null);

  const busy = state.busy !== null;
  const locked = disabled || busy;
  const current = isPreflightCurrent(state);
  const confirmGate = preflightConfirmGate(state);
  const submitGate = runSubmitGate(state);
  const pf = state.preflight;
  const plan = state.plan;

  const bRows = bindingReportRows(pf);
  const pRows = parameterPreviewRows(pf);
  const nRows = graphNodeRows(plan?.graph ?? null);
  const changes = extractChangesFromPlan(plan, pf);
  const deTasks = toDeTasksFromGraph(plan?.graph ?? null);

  const bindingCols: ColumnsType<BindingReportViewRow> = [
    {title: "绑定类别", dataIndex: "label", key: "label", render: (v: string, row) => <span>{v}<code style={{marginLeft: 6, fontSize: 11}}>{row.key}</code></span>},
    {title: "按类型必填", dataIndex: "required", key: "required", render: (v: boolean) => v ? <Tag color="blue">必填</Tag> : <Tag>可选/豁免</Tag>},
    {title: "状态", dataIndex: "statusLabel", key: "statusLabel", render: (v: string, row) => <BoolTag ok={row.ok && (!row.required || row.bound)} yes={v} no={v}/>},
    {title: "说明/原因码", dataIndex: "targetSummary", key: "targetSummary"},
  ];

  const paramCols: ColumnsType<ParamPreviewViewRow> = [
    {title: "参数", dataIndex: "name", key: "name", render: (v: string) => <code>{v}</code>},
    {title: "默认", dataIndex: "defaultText", key: "defaultText"},
    {title: "预设", dataIndex: "presetText", key: "presetText"},
    {title: "覆盖", dataIndex: "overrideText", key: "overrideText"},
    {title: "实际参数", dataIndex: "actualText", key: "actualText", render: (v: string) => <strong>{v}</strong>},
    {title: "来源", dataIndex: "source", key: "source", render: (v: string) => <Tag>{v}</Tag>},
    {title: "后端消费目标路径", dataIndex: "targetsText", key: "targetsText"},
  ];

  const nodeCols: ColumnsType<GraphNodeViewRow> = [
    {title: "节点", dataIndex: "id", key: "id", render: (v: string) => <code>{v}</code>},
    {title: "类型/能力", dataIndex: "capability", key: "capability", render: (v: string, r) => `${r.kind}:${v}`},
    {title: "上游", dataIndex: "dependsText", key: "dependsText"},
    {title: "绑定输入", dataIndex: "inputsText", key: "inputsText"},
    {title: "实际节点参数", dataIndex: "paramsText", key: "paramsText"},
    {title: "未绑定非豁免槽", dataIndex: "unboundText", key: "unboundText"},
  ];

  const changeCols: ColumnsType<ChangeEntry> = [
    {title: "变更字段", dataIndex: "field", key: "field", render: (v: string) => <code>{v}</code>},
    {title: "变更前", dataIndex: "before", key: "before", render: (v: unknown) => formatValue(v)},
    {title: "变更后", dataIndex: "after", key: "after", render: (v: unknown) => formatValue(v)},
  ];

  const est = (plan?.resource_estimate ?? pf?.resource_estimate ?? {}) as Dict;
  const cost = (plan?.cost_range ?? pf?.cost_range ?? {}) as Dict;
  const errorIssues = pf ? pf.issues.filter(i => i.severity !== "warning") : [];

  return (
    <Space direction="vertical" size={12} style={{width: "100%"}} data-testid="run-preflight">
      <Card
        title="05C 实例化与预检 · bindings + overrides → PlanRevision + Preflight"
        data-testid="run-preflight-card"
      >
        <Space wrap size={8}>
          <Tag color="purple">CPU 预检 · 不驻留 CUDA</Tag>
          <Tag>training_authorized=false</Tag>
          <Tag>runnable=false</Tag>
          <Tag>autostart=false</Tag>
          {pf && <BoolTag ok={current && pf.state === "READY"} yes={current ? "当前预检 READY" : "预检已过期（输入已变更）"} no={current ? "BLOCKED" : "需重算确认"}/>}
          {pf && <Tag>预检不授予训练权限</Tag>}
        </Space>
        <Alert
          type="info" showIcon style={{marginTop: 8}}
          message="按类型绑定目标、模板、模型、视图、环境、验收。数据任务免模型；从零训练须结构与分词器。预检通过仍需显式确认，训练授权由注册表与租约复核。"
          data-testid="run-preflight-policy"
        />
        {state.notice && (
          <Alert
            type="info" showIcon closable style={{marginTop: 8}}
            onClose={() => actions.setConfirmed(false)}
            message={state.notice}
            data-testid="preflight-notice"
          />
        )}
        {(!current && pf) && (
          <Alert
            type="warning" showIcon style={{marginTop: 8}}
            message={PREFLIGHT_INVALIDATED_NOTICE}
            data-testid="preflight-invalidation-notice"
          />
        )}
        {state.error && (
          <Alert
            type="error" showIcon style={{marginTop: 8}}
            message="操作未通过（未产生成功结论）"
            description={state.error}
            data-testid="run-preflight-error"
          />
        )}
        {(state.fieldErrors.length > 0 || (pf && pf.field_errors.length > 0)) && (
          <div style={{marginTop: 8}} data-testid="run-preflight-field-errors">
            <ul aria-label="预检字段错误列表" style={{margin: 0, paddingLeft: 20, color: "#cf1322"}}>
              {(state.fieldErrors.length ? state.fieldErrors : pf!.field_errors).map((fe, i) => (
                <li key={`${fe.field}:${i}`} data-error-field={fe.field}>
                  <code>{fe.field}</code>：{fe.reason}{fe.code ? `（${fe.code}）` : ""}
                </li>
              ))}
            </ul>
          </div>
        )}
      </Card>

      <Card size="small" title="1. 任务类型与绑定要求（六类绑定）">
        <Space wrap style={{marginBottom: 8}}>
          <span>计划任务类型</span>
          <Select
            aria-label="计划任务类型" style={{minWidth: 260}} virtual={false}
            value={state.taskType} disabled={locked}
            onChange={v => actions.editTaskType(v as PlanTaskType)}
            options={PLAN_TASK_TYPES.map(t => ({value: t, label: TASK_TYPE_LABELS[t]}))}
          />
          <Button
            type="primary" loading={state.busy === "preview"} disabled={locked}
            onClick={() => void actions.preview()}
            data-testid="run-preflight-preview-btn"
          >
            {RUN_PREFLIGHT_BUTTONS.preview}
          </Button>
          {actions.save && (
            <Button loading={state.busy === "save"} disabled={locked || !current || pf?.state !== "READY"}
                    onClick={() => void actions.save()} data-testid="run-preflight-save-btn">
              {RUN_PREFLIGHT_BUTTONS.save}
            </Button>
          )}
        </Space>
        <Typography.Paragraph type="secondary" style={{marginTop: 4, marginBottom: 8, fontSize: 12}}>
          视图、模型、环境、协议等资源引用在宿主 bindings 中提供（可在 RunWorkbench 集成时传入 bindings 或通过绑定 JSON 编辑）；
          此处展示服务端绑定矩阵与实际计算结果。
        </Typography.Paragraph>
        <div data-testid="binding-report">
          {bRows.length ? (
            <Table<BindingReportViewRow>
              rowKey="key" size="small" pagination={false}
              columns={bindingCols} dataSource={bRows} scroll={{x:560}}
            />
          ) : <Empty description="尚未运行预检：运行预检后展示各类型绑定状态"/>}
        </div>

        <Descriptions size="small" column={1} bordered style={{marginTop: 8}} title="当前参数覆盖与附加覆盖 JSON">
          <Descriptions.Item label="seed（可为 0）">
            <InputNumber
              aria-label="覆盖 seed" min={0} max={4294967295} step={1} disabled={locked}
              value={typeof state.overrides["seed"] === "number" ? state.overrides["seed"] as number : null}
              onChange={v => actions.editOverride("seed", v === null ? undefined : v)}
            />
          </Descriptions.Item>
          <Descriptions.Item label="rank">
            <InputNumber
              aria-label="覆盖 rank" min={1} max={512} step={1} disabled={locked}
              value={typeof state.overrides["rank"] === "number" ? state.overrides["rank"] as number : null}
              onChange={v => actions.editOverride("rank", v === null ? undefined : v)}
            />
          </Descriptions.Item>
          <Descriptions.Item label="learning_rate">
            <InputNumber
              aria-label="覆盖 learning_rate" min={0} step={0.0001} disabled={locked}
              value={typeof state.overrides["learning_rate"] === "number" ? state.overrides["learning_rate"] as number : null}
              onChange={v => actions.editOverride("learning_rate", v === null ? undefined : v)}
            />
          </Descriptions.Item>
          <Descriptions.Item label="max_steps">
            <InputNumber
              aria-label="覆盖 max_steps" min={1} step={1} disabled={locked}
              value={typeof state.overrides["max_steps"] === "number" ? state.overrides["max_steps"] as number : null}
              onChange={v => actions.editOverride("max_steps", v === null ? undefined : v)}
            />
          </Descriptions.Item>
          <Descriptions.Item label="附加参数覆盖 JSON（点击应用后生效并触发重算确认）">
            <Space direction="vertical" style={{width: "100%"}}>
              <Input.TextArea
                aria-label="附加参数覆盖 JSON" rows={3}
                value={jsonText}
                disabled={locked}
                onChange={e => setJsonText(e.target.value)}
              />
              <Space wrap>
                <Button size="small" disabled={locked} onClick={() => {
                  const ok = actions.applyOverridesJson(jsonText);
                  setJsonError(ok ? null : "附加覆盖未应用：须为合法有限数值 JSON 对象（原输入已保留）");
                }}>应用附加覆盖</Button>
                <Button size="small" disabled={locked} onClick={() => {
                  setJsonText(JSON.stringify(state.overrides, null, 2));
                  setJsonError(null);
                }}>重置为当前覆盖</Button>
              </Space>
              {jsonError && <Typography.Text type="danger">{jsonError}</Typography.Text>}
            </Space>
          </Descriptions.Item>
        </Descriptions>
      </Card>

      <Card size="small" title="2. 服务端预检结论与摘要">
        {pf ? (
          <Space direction="vertical" style={{width: "100%"}} size={8}>
            <Descriptions size="small" column={1} bordered>
              <Descriptions.Item label="计划版本 / 状态">
                <code>{pf.plan_id}</code> · revision {pf.plan_revision} · <Tag>{plan?.state ?? pf.state}</Tag>
              </Descriptions.Item>
              <Descriptions.Item label="plan_digest">
                <code data-testid="plan-digest-text">{pf.plan_digest}</code>
              </Descriptions.Item>
              <Descriptions.Item label="preflight_digest">
                <code data-testid="preflight-digest-text">{pf.preflight_digest}</code>
              </Descriptions.Item>
              <Descriptions.Item label="环境快照新鲜度">
                {pf.environment["snapshot_present"] === false
                  ? <span>未绑定快照（非训练任务可选）</span>
                  : pf.environment["stale"] === true || pf.environment["fresh"] === false
                    ? <Tag color="red">已过期 / HOLD（须重探针）</Tag>
                    : <Tag color="green">当前采样未过期（执行前仍复核）</Tag>}
              </Descriptions.Item>
            </Descriptions>
            {pf.blockers.length > 0 && (
              <Alert
                type="error" showIcon
                message={`预检阻塞（${pf.blockers.length} 项）`}
                description={
                  <ul style={{margin: 0, paddingLeft: 20}} data-testid="run-preflight-blockers">
                    {pf.blockers.map(code => <li key={code} data-blocker-code={code}>{blockerLabel(code)}</li>)}
                    {errorIssues.slice(0, 12).map((iss, i) => (
                      <li key={`iss-${i}`} style={{fontSize: 12, color: "#595959"}}>
                        <code>{iss.field}</code>：{iss.reason}
                      </li>
                    ))}
                  </ul>
                }
                data-testid="run-preflight-blocker-alert"
              />
            )}
          </Space>
        ) : <Empty description="暂无预检报告"/>}
      </Card>

      <Card size="small" title="3. 实际参数预览（默认 / 预设 / 覆盖 / 实际与消费路径）">
        <div data-testid="parameter-preview">
          {pRows.length ? (
            <Table<ParamPreviewViewRow> rowKey="name" size="small" pagination={false} columns={paramCols} dataSource={pRows} scroll={{x:760}}/>
          ) : <Empty description="预检通过后展示后端消费的实际参数"/>}
        </div>
      </Card>

      <Card size="small" title="4. 实例化图预览与资源成本范围">
        <Space direction="vertical" style={{width: "100%"}} size={8}>
          {plan?.graph && (
            <Typography.Text type="secondary" style={{fontSize: 12}}>
              拓扑顺序：{(plan.graph["order"] as unknown[] | undefined)?.map(String).join(" → ") || "—"}
              ｜层级数：{Array.isArray(plan.graph["levels"]) ? plan.graph["levels"].length : 0}
              ｜绑定图摘要：<code>{shortDigest(plan.graph["bound_digest"])}</code>
            </Typography.Text>
          )}
          {deTasks.length > 0 && (
            <div style={{["--de-height" as string]: "360px"} as React.CSSProperties} data-testid="element-dag-wrap">
              <ElementDag title="计划实例化图（预览 · 未执行）" tasks={deTasks}/>
            </div>
          )}
          <div data-testid="graph-preview">
            {nRows.length ? (
              <Table<GraphNodeViewRow> rowKey="id" size="small" pagination={false} columns={nodeCols} dataSource={nRows} scroll={{x:720}}/>
            ) : <Empty description="实例化图在预检后展示"/>}
          </div>
          <Descriptions size="small" column={2} bordered title="成本与资源预估范围（解析估算，非实测峰值）" data-testid="cost-range">
            <Descriptions.Item label="显存/内存范围字节">
              {isObj(est["memory_range_bytes"]) || Array.isArray(est["memory_range_bytes"])
                ? formatValue(est["memory_range_bytes"])
                : formatValue(cost["memory_range_bytes"])}
            </Descriptions.Item>
            <Descriptions.Item label="时间范围秒">
              {est["time_range_seconds"] !== undefined && est["time_range_seconds"] !== null
                ? formatValue(est["time_range_seconds"]) : formatValue(cost["time_range_seconds"])}
            </Descriptions.Item>
            <Descriptions.Item label="预算步数 max_steps">
              {formatValue((plan?.parameters ?? {})["max_steps"])}
            </Descriptions.Item>
            <Descriptions.Item label="预估内存可容纳">
              {est["fits_memory"] === true ? "是（估算）" : est["fits_memory"] === false ? "否（超预算）" : "未知"}
            </Descriptions.Item>
          </Descriptions>
        </Space>
      </Card>

      {changes.length > 0 && (
        <Card size="small" title="5. 相对上一计划版本的变更差异">
          <div data-testid="plan-changes">
            <Table<ChangeEntry>
              rowKey={(r) => r.field} size="small" pagination={false} columns={changeCols} dataSource={changes} scroll={{x:560}}
            />
          </div>
        </Card>
      )}

      <Card size="small" title="确认与提交（变更须重算确认）">
        <Space direction="vertical" size={8} style={{width: "100%"}} data-testid="confirm-submit-section">
          <Checkbox
            aria-label="确认当前预检计划"
            checked={state.confirmed}
            disabled={locked || !confirmGate.ok}
            onChange={e => actions.setConfirmed(e.target.checked)}
          >
            我已核对当前实际参数与实例化图，显式确认当前预检（仅表达执行意愿，不授予训练权限）
          </Checkbox>
          {state.busy === "confirm" && (
            <Typography.Text type="secondary" data-testid="server-confirm-loading">正在向服务端请求独立确认回执…</Typography.Text>
          )}
          <Space wrap>
            <Button
              type="primary" danger
              disabled={locked || !submitGate.ok}
              loading={state.busy === "submit"}
              onClick={() => void actions.submit()}
              data-testid="run-preflight-submit-btn"
            >
              {RUN_PREFLIGHT_BUTTONS.submit}
            </Button>
            {state.lastRunId && <Tag color="blue">run_id: {state.lastRunId}</Tag>}
          </Space>
          {!submitGate.ok && submitGate.reason && (
            <Typography.Text type="secondary" data-testid="submit-gate-reason">{submitGate.reason}</Typography.Text>
          )}
          {state.confirmation && confirmationMatches(state.plan, state.preflight, state.confirmation) && (
            <Tag color="blue" data-testid="server-confirmation-tag" style={{whiteSpace:"normal",height:"auto",overflowWrap:"anywhere"}}>
              服务端确认记录：{state.confirmation.confirmation_id.slice(0, 12)}…（仍须提交时复核准入与租约）
            </Tag>
          )}
        </Space>
      </Card>
    </Space>
  );
}

export interface RunPreflightPanelProps {
  project?: string | null;
  projectId?: string | null;
  client?: RunPreflightClient;
  fetcher?: typeof fetch;
  taskType?: PlanTaskType;
  bindings?: Dict;
  overrides?: Dict;
  disabled?: boolean;
  requestKeyFactory?: () => string;
}

export function RunPreflightPanel({
  project, projectId, client, fetcher, taskType, bindings, overrides, disabled, requestKeyFactory,
}: RunPreflightPanelProps) {
  const effectiveProject = project ?? projectId ?? "";
  const resolvedClient = useMemo(
    () => client ?? createRunPreflightClient(fetcher ?? fetch),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [client, fetcher],
  );
  const initial = useMemo(
    () => runPreflightInitialState(effectiveProject, {taskType, bindings, overrides}),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const [state, reactDispatch] = useReducer(runPreflightReducer, initial);
  const stateRef = useRef(state);
  stateRef.current = state;

  const dispatch = useCallback((action: RunPreflightAction) => {
    stateRef.current = runPreflightReducer(stateRef.current, action);
    reactDispatch(action);
  }, []);

  const controller = useMemo(
    () => createRunPreflightController({
      project: effectiveProject, client: resolvedClient,
      getState: () => stateRef.current, dispatch,
      ...(requestKeyFactory ? {requestKeyFactory} : {}),
    }),
    [effectiveProject, resolvedClient, dispatch, requestKeyFactory],
  );

  useEffect(() => {
    if (stateRef.current.projectId !== effectiveProject) {
      dispatch({type: "reset/project", projectId: effectiveProject});
    }
    return () => controller.dispose();
  }, [effectiveProject, controller, dispatch]);

  return <RunPreflightView state={state} actions={controller} disabled={disabled}/>;
}

export const RunPreflight = RunPreflightPanel;
export default RunPreflightPanel;
