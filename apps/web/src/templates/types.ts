/**
 * R6 05B template designer shared types and strict response parsers.
 *
 * Frontend renders read models and emits user intents only. Saved records and
 * chat payloads must never claim execution, training or auto-promotion authority.
 */
export type Dict = Record<string, unknown>;

export const TEMPLATE_SCHEMA = "xmodel.r6.template.v1";
export const TEMPLATE_SCHEMA_VERSION = 1;

export const DESIGNER_TABS = ["template", "method", "evaluation", "preset"] as const;
export type DesignerTab = typeof DESIGNER_TABS[number];

export const TAB_LABELS: Record<DesignerTab, string> = {
  template: "模板",
  method: "训练方式",
  evaluation: "评测方式",
  preset: "预设",
};

/** ChatStore intents allowlisted by 01D (no "preset" intent: presets share method intent with proposal_type="preset"). */
export const CHAT_INTENT_BY_TAB: Record<DesignerTab, string> = {
  template: "template",
  method: "method",
  evaluation: "evaluation",
  preset: "method",
};

/** RevisionRef kinds allowlisted by contracts/studio.py for Chat refs. */
export const CHAT_REF_KINDS = new Set(["objective", "model", "dataset", "template", "plan", "environment", "run"]);

/** Keys forbidden anywhere inside a 01D ChatStore proposal (even with false values). */
export const CHAT_FORBIDDEN_KEYS = new Set([
  "execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell",
]);

export type EntityRef = {project_id: string; kind: string; id: string; revision: number; digest: string};

export type ChatMessage = {id: string; role: "user" | "assistant" | "system"; text: string; created_at?: string};

export type ChatDraft = {
  project_id: string;
  id: string;
  session_id: string;
  revision: number;
  parent_digest: string | null;
  digest: string;
  intent: string;
  proposal: Dict;
  refs: Dict[];
  state: string;
  source: string;
  created_at?: string;
};

export type ChatView = {
  project_id: string;
  session_id: string;
  messages: ChatMessage[];
  draft: ChatDraft | null;
  warning: string | null;
  execution_started: false;
  training_authorized: false;
  diff?: Dict;
};

export type Diagnostic = {
  node: string | null;
  field: string;
  code: string;
  reason: string;
  severity: "error" | "warning";
  source?: string;
  allowed?: unknown[];
  expected?: unknown;
  actual?: unknown;
};

export type FieldIssue = {field: string; reason: string; code?: string; range?: unknown; allowed?: unknown};

export type CompiledDagEdge = {
  source: string;
  target: string;
  kind: "data" | "control" | string;
  source_node: string | null;
  source_slot: string | null;
  source_port: string | null;
  target_node: string | null;
  target_port: string | null;
  conditional: boolean;
};

export type CompiledDagNode = {
  id: string;
  base_id?: string;
  kind: string;
  capability: string | null;
  title?: string;
  inputs?: Record<string, unknown>;
  depends_on?: string[];
  input_ports?: Record<string, Dict>;
  output_ports?: Record<string, Dict>;
  parameters?: Dict;
  [key: string]: unknown;
};

export type CompiledDag = {
  schema: string;
  project_id: string;
  template_id: string;
  revision?: number;
  nodes: CompiledDagNode[];
  edges: CompiledDagEdge[];
  order: string[];
  levels: string[][];
  [key: string]: unknown;
};

export type TemplateValidationResult = {
  valid: boolean;
  diagnostics: Diagnostic[];
  errors: Diagnostic[];
  warnings: Diagnostic[];
  dag: CompiledDag | null;
  order: string[];
  levels: string[][];
  template_digest: string | null;
  template_ref: EntityRef | null;
  dag_digest: string | null;
  graph_digest: string | null;
  source: "server" | "local";
};

export type MethodFieldSpec = {
  name: string;
  field: string;
  label: string;
  dimension: string;
  type: string;
  widget?: string;
  default: unknown;
  value?: unknown;
  value_source?: string;
  parameter_source?: string;
  editable: boolean;
  read_only?: boolean;
  visible?: boolean;
  options?: unknown[] | null;
  option_labels?: Record<string, string>;
  range?: Dict | null;
  minimum?: number;
  maximum?: number;
  reason?: string;
  native_consumed?: boolean;
  recipe_wired?: boolean;
  [key: string]: unknown;
};

export type MethodSchemaView = {
  scope?: string;
  project_id: string;
  method_id: string;
  title: string;
  revision: number;
  method_revision: number;
  digest?: string;
  method_digest: string;
  method_ref: EntityRef;
  config_valid: boolean;
  parameters: Dict;
  all_values: Dict;
  method_defaults: Dict;
  dimensions: Array<{key: string; label: string; fields: MethodFieldSpec[]; visible_fields?: string[]; editable_fields?: string[]}>;
  field_errors: FieldIssue[];
  conflicts: Array<Dict & {code?: string; reason?: string; severity?: string}>;
  warnings: Array<Dict & {code?: string; reason?: string}>;
  support_level: string;
  support?: Dict & {label?: string; color?: string; description?: string};
  adaptation_requirements: Array<Dict & {requirement_id?: string; title?: string; detail?: string}>;
  sources: Dict[];
  run_block_reason?: string;
  chat_confirmed?: boolean;
  preset?: Dict | null;
  [key: string]: unknown;
};

export type EvalSchemaView = {
  kind?: string;
  project_id: string;
  method_id: string | null;
  policy_id: string | null;
  method_revision?: number | null;
  role: string | null;
  title?: string | null;
  config_valid: boolean;
  valid?: boolean;
  values: Dict;
  protocol_digest: string | null;
  evaluation_protocol?: {protocol_digest: string; role: string} | null;
  field_errors: FieldIssue[];
  sections?: Array<{key: string; label: string; fields: string[]}>;
  schema_digest?: string;
  [key: string]: unknown;
};

export const ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
export const HEX64_RE = /^[0-9a-f]{64}$/;
export const CHAT_SESSION_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;

export function isObj(value: unknown): value is Dict {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function isStr(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function isHex64(value: unknown): value is string {
  return typeof value === "string" && HEX64_RE.test(value);
}

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function cloneJson<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export function isDesignerTab(value: unknown): value is DesignerTab {
  return typeof value === "string" && (DESIGNER_TABS as readonly string[]).includes(value);
}

export function parseEntityRef(value: unknown, label = "ref"): EntityRef {
  if (!isObj(value) || !isStr(value.project_id) || !isStr(value.kind) || !isStr(value.id) ||
      !Number.isInteger(value.revision) || (value.revision as number) < 1 || !isHex64(value.digest)) {
    throw new Error(`无效的 ${label}（需要 project_id/kind/id/revision/digest 且 digest 为 hex64）`);
  }
  return {
    project_id: value.project_id, kind: value.kind, id: value.id,
    revision: value.revision as number, digest: value.digest,
  };
}

export function refFromRecord(record: Dict, kindHint?: string): EntityRef | null {
  if (isObj(record.ref)) {
    try {
      return parseEntityRef(record.ref);
    } catch {
      return null;
    }
  }
  const id = record.template_id ?? record.method_id ?? record.preset_id ?? record.policy_id ?? record.id;
  const kind = kindHint ?? (typeof record.kind === "string" ? record.kind : "");
  if (isStr(record.project_id) && isStr(kind) && isStr(id) &&
      Number.isInteger(record.revision) && (record.revision as number) >= 1 && isHex64(record.digest)) {
    return {project_id: record.project_id, kind, id, revision: record.revision as number, digest: record.digest};
  }
  return null;
}

export function assertNonExecuting(record: Dict, label: string): void {
  if (record.runnable === true || record.training_authorized === true || record.training_admitted === true ||
      record.autostart === true || record.auto_promote === true || record.execution_started === true) {
    throw new Error(`${label} 声称执行/训练/自动采纳权限，已拒绝接收`);
  }
}

function unwrapRecord(body: unknown, keys: string[]): Dict {
  if (!isObj(body)) throw new Error("服务返回格式不正确（应为 JSON 对象）");
  for (const key of keys) {
    if (isObj(body[key])) return body[key];
  }
  return body;
}

export function parseTemplateRecord(body: unknown, expectedProject?: string, expectedId?: string): Dict {
  const rec = unwrapRecord(body, ["template", "item", "record"]);
  if (!isStr(rec.project_id) || !isStr(rec.template_id ?? rec.id) ||
      !Number.isInteger(rec.revision) || (rec.revision as number) < 1 ||
      !Array.isArray(rec.nodes) || !Array.isArray(rec.slots)) {
    throw new Error("服务返回的模板版本格式不正确");
  }
  if (rec.template_id === undefined && isStr(rec.id)) rec.template_id = rec.id;
  assertNonExecuting(rec, "模板版本");
  if (expectedProject !== undefined && rec.project_id !== expectedProject) {
    throw new Error("拒绝跨项目模板响应（project_id 与请求项目不一致）");
  }
  const id = String(rec.template_id);
  if (expectedId !== undefined && id !== expectedId) {
    throw new Error("返回的 template_id 与请求 ID 不一致");
  }
  return rec;
}

export function parseTemplateList(body: unknown, expectedProject?: string): {items: Dict[]; next: string | null} {
  if (!isObj(body) || !Array.isArray(body.items)) throw new Error("模板列表响应缺少 items 数组");
  const items = body.items.map(item => parseTemplateRecord(item, expectedProject));
  return {items, next: typeof body.next === "string" ? body.next : null};
}

export function parseMethodRecord(body: unknown, expectedProject?: string, expectedId?: string): Dict {
  const rec = unwrapRecord(body, ["method_revision", "method", "item", "record"]);
  const mid = rec.method_id ?? rec.id;
  if (!isStr(rec.project_id) || !isStr(mid) || !Number.isInteger(rec.revision) || (rec.revision as number) < 1 ||
      !isObj(rec.dimensions) && !isObj(rec.parameters)) {
    throw new Error("服务返回的 MethodRevision 格式不正确");
  }
  assertNonExecuting(rec, "MethodRevision");
  if (expectedProject !== undefined && rec.project_id !== expectedProject) {
    throw new Error("拒绝跨项目 MethodRevision 响应");
  }
  if (expectedId !== undefined && mid !== expectedId) {
    throw new Error("返回的 method_id 与请求 ID 不一致");
  }
  return rec;
}

export function parsePresetRecord(body: unknown, expectedProject?: string, expectedId?: string): Dict {
  const rec = unwrapRecord(body, ["preset", "item", "record"]);
  const pid = rec.preset_id ?? rec.id;
  if (!isStr(rec.project_id) || !isStr(pid) || !isStr(rec.method_id) ||
      !Number.isInteger(rec.revision) || (rec.revision as number) < 1 || !isObj(rec.parameters)) {
    throw new Error("服务返回的 Preset 格式不正确");
  }
  assertNonExecuting(rec, "Preset");
  if (expectedProject !== undefined && rec.project_id !== expectedProject) {
    throw new Error("拒绝跨项目 Preset 响应");
  }
  if (expectedId !== undefined && pid !== expectedId) {
    throw new Error("返回的 preset_id 与请求 ID 不一致");
  }
  return rec;
}

export function parseProtocolVersion(body: unknown, expectedProject?: string): Dict {
  const rec = unwrapRecord(body, ["protocol", "item", "record"]);
  if (!isStr(rec.project_id) || !isStr(rec.id ?? rec.protocol_id) ||
      !Number.isInteger(rec.revision) || (rec.revision as number) < 1 || !isHex64(rec.protocol_digest)) {
    throw new Error("服务返回的评测协议版本格式不正确");
  }
  assertNonExecuting(rec, "评测协议版本");
  if (expectedProject !== undefined && rec.project_id !== expectedProject) {
    throw new Error("拒绝跨项目评测协议响应");
  }
  return rec;
}

export function parseGenericList(body: unknown, label: string): {items: Dict[]; next: string | null} {
  if (Array.isArray(body)) return {items: body.filter(isObj), next: null};
  if (!isObj(body) || !Array.isArray(body.items)) throw new Error(`${label}响应缺少 items 数组`);
  return {items: body.items.filter(isObj), next: typeof body.next === "string" ? body.next : null};
}

export function parseChatDraft(value: unknown, expectedProject: string, expectedSession: string): ChatDraft {
  if (!isObj(value) || value.project_id !== expectedProject || value.session_id !== expectedSession ||
      !Number.isInteger(value.revision) || (value.revision as number) < 1 ||
      !isHex64(value.digest) || !isStr(value.intent) || !isObj(value.proposal) || !Array.isArray(value.refs)) {
    throw new Error("ChatStore 草案格式不正确或会话/项目不匹配");
  }
  if (value.parent_digest !== null && value.parent_digest !== undefined && !isHex64(value.parent_digest)) {
    throw new Error("ChatStore 草案 parent_digest 格式不正确");
  }
  return {
    project_id: value.project_id,
    id: typeof value.id === "string" ? value.id : value.session_id,
    session_id: value.session_id,
    revision: value.revision as number,
    parent_digest: (value.parent_digest as string | null | undefined) ?? null,
    digest: value.digest,
    intent: value.intent,
    proposal: cloneJson(value.proposal),
    refs: cloneJson(value.refs),
    state: typeof value.state === "string" ? value.state : "DRAFT",
    source: typeof value.source === "string" ? value.source : "MANUAL",
    created_at: typeof value.created_at === "string" ? value.created_at : undefined,
  };
}

export function parseChatView(body: unknown, expectedProject: string, expectedSession: string): ChatView {
  if (!isObj(body) || body.project_id !== expectedProject || body.session_id !== expectedSession ||
      body.execution_started !== false || body.training_authorized === true || !Array.isArray(body.messages)) {
    throw new Error("Chat 响应格式不正确或跨项目/会话不匹配");
  }
  const messages: ChatMessage[] = body.messages.map(m => {
    if (!isObj(m) || !isStr(m.id) || typeof m.text !== "string" ||
        (m.role !== "user" && m.role !== "assistant" && m.role !== "system")) {
      throw new Error("Chat 消息格式不正确");
    }
    return {id: m.id, role: m.role, text: m.text, ...(typeof m.created_at === "string" ? {created_at: m.created_at} : {})};
  });
  if (new Set(messages.map(m => m.id)).size !== messages.length) throw new Error("Chat 消息 ID 重复");
  const draft = body.draft === null || body.draft === undefined
    ? null
    : parseChatDraft(body.draft, expectedProject, expectedSession);
  return {
    project_id: body.project_id,
    session_id: body.session_id,
    messages,
    draft,
    warning: typeof body.warning === "string" ? body.warning : null,
    execution_started: false,
    training_authorized: false,
    ...(isObj(body.diff) ? {diff: body.diff} : {}),
  };
}

export function parseDiagnostics(raw: unknown, severityDefault: "error" | "warning" = "error"): Diagnostic[] {
  if (!Array.isArray(raw)) return [];
  const out: Diagnostic[] = [];
  for (const item of raw) {
    if (!isObj(item)) continue;
    const sev = item.severity === "warning" ? "warning" : severityDefault;
    out.push({
      node: typeof item.node === "string" ? item.node : null,
      field: typeof item.field === "string" ? item.field : "template",
      code: typeof item.code === "string" ? item.code : "INVALID",
      reason: typeof item.reason === "string" ? item.reason : JSON.stringify(item),
      severity: sev,
      ...(item.allowed !== undefined ? {allowed: item.allowed as unknown[]} : {}),
      ...(item.expected !== undefined ? {expected: item.expected} : {}),
      ...(item.actual !== undefined ? {actual: item.actual} : {}),
      source: "server",
    });
  }
  return out;
}

export function parseFieldIssues(raw: unknown): FieldIssue[] {
  if (!Array.isArray(raw)) return [];
  const out: FieldIssue[] = [];
  for (const item of raw) {
    if (!isObj(item)) continue;
    out.push({
      field: typeof item.field === "string" ? item.field : "field",
      reason: typeof item.reason === "string" ? item.reason : String(item.reason ?? ""),
      ...(typeof item.code === "string" ? {code: item.code} : {}),
      ...(item.range !== undefined ? {range: item.range} : {}),
      ...(item.allowed !== undefined ? {allowed: item.allowed} : {}),
    });
  }
  return out;
}

export function parseTemplateValidation(body: unknown): TemplateValidationResult {
  if (!isObj(body)) throw new Error("模板校验响应格式不正确");
  const diagnostics = parseDiagnostics(body.diagnostics);
  const errors = diagnostics.filter(d => d.severity === "error");
  const warnings = diagnostics.filter(d => d.severity === "warning");
  const dag = isObj(body.dag) && Array.isArray(body.dag.nodes) ? body.dag as unknown as CompiledDag : null;
  let templateRef: EntityRef | null = null;
  if (isObj(body.template_ref)) {
    try {
      templateRef = parseEntityRef(body.template_ref, "template_ref");
    } catch {
      templateRef = null;
    }
  }
  const valid = body.valid === true && errors.length === 0 && dag !== null;
  return {
    valid,
    diagnostics: diagnostics.length ? diagnostics : (valid ? [] : parseDiagnostics(body.errors)),
    errors,
    warnings,
    dag: valid ? dag : null,
    order: Array.isArray(body.order) ? body.order.filter((x): x is string => typeof x === "string") : [],
    levels: Array.isArray(body.levels) ? body.levels.filter(Array.isArray).map(lv => lv.filter((x): x is string => typeof x === "string")) : [],
    template_digest: isHex64(body.template_digest) ? body.template_digest : null,
    template_ref: templateRef,
    dag_digest: isHex64(body.dag_digest) ? body.dag_digest : null,
    graph_digest: isHex64(body.graph_digest) ? body.graph_digest : null,
    source: "server",
  };
}

export function parseMethodSchema(body: unknown, expectedProject: string): MethodSchemaView {
  if (!isObj(body) || body.project_id !== expectedProject || !isStr(body.method_id) ||
      typeof body.config_valid !== "boolean" || !Array.isArray(body.dimensions) ||
      !isHex64(body.method_digest)) {
    throw new Error("方法 Schema 响应格式不正确或项目不匹配");
  }
  assertNonExecuting(body, "方法 Schema");
  const methodRef = parseEntityRef(body.method_ref ?? body.ref, "method_ref");
  return body as unknown as MethodSchemaView;
}

export function parseEvalSchema(body: unknown, expectedProject: string): EvalSchemaView {
  if (!isObj(body) || body.project_id !== expectedProject || typeof body.config_valid !== "boolean" ||
      !isObj(body.values)) {
    throw new Error("评测 Schema 响应格式不正确或项目不匹配");
  }
  if (body.protocol_digest !== null && body.protocol_digest !== undefined && !isHex64(body.protocol_digest)) {
    throw new Error("评测 Schema protocol_digest 格式不正确");
  }
  assertNonExecuting(body, "评测 Schema");
  return body as unknown as EvalSchemaView;
}

/** Extract hex64 digest refs that are safe to send to ChatStore refs (kind allowlist + exact fields). */
export function chatSafeRefs(refs: Array<EntityRef | null | undefined>, projectId: string): Dict[] {
  const out: Dict[] = [];
  const seen = new Set<string>();
  for (const r of refs) {
    if (!r || r.project_id !== projectId || !CHAT_REF_KINDS.has(r.kind) ||
        !ID_RE.test(r.id) || !Number.isInteger(r.revision) || r.revision < 1 || !isHex64(r.digest)) continue;
    const key = `${r.kind}:${r.id}:r${r.revision}`;
    if (seen.has(key) || out.length >= 32) continue;
    seen.add(key);
    out.push({project_id: r.project_id, kind: r.kind, id: r.id, revision: r.revision, digest: r.digest});
  }
  return out;
}
