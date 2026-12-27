/**
 * Local pre-validation for 05B host sidebar (fast, non-raising, node/field/code/reason).
 *
 * Mirrors the structural checks in contracts/template_graph.py so users get
 * immediate feedback while editing. Saving ALWAYS runs authoritative server
 * validation (POST templates/validate, studio/methods/schema, studio/eval/schema)
 * on the exact payload right before persistence; local valid=true alone never saves.
 */
import {
  ALL_SUCCESS, CAPABILITY_CATALOG, CONDITION_FACT_ROOTS, CONDITION_OPS, EVAL_ROLES, EXTERNAL_CHANNELS,
  JOIN_MODES, NODE_KINDS, PORT_TYPES, SUCCESS_OR_EXPLICIT_POLICY_SKIP, VIEWS,
  normalizePortSpec, portsCompatible, portTypesOf, type PortSpec,
} from "./catalog.ts";
import {
  edgesArray, edgeKey, inputPortsForNode, nodesArray, normalizeTemplateProposal,
  outputPortsForNode, parseEndpoint, slotPortSpec,
} from "./model.ts";
import {ID_RE, isFiniteNumber, isHex64, isObj, type Dict, type Diagnostic, type TemplateValidationResult} from "./types.ts";

const PORT_NAME_RE = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
const FACT_RE = /^[A-Za-z][A-Za-z0-9_]{0,31}(\.[A-Za-z0-9_]{1,32}){0,4}$/;
const CAP_ID_RE = /^[A-Za-z][A-Za-z0-9_.-]{0,127}$/;
const PROJ_ID_RE = /^[A-Za-z0-9_-]{1,128}$/;

const EXPR_KEYS = new Set(["expr", "expression", "eval", "exec", "python", "code", "script", "lambda", "sql", "formula", "__import__"]);
const OP_ALIASES: Record<string, string> = {"==": "eq", "!=": "ne", "<": "lt", "<=": "lte", ">": "gt", ">=": "gte"};
const COMBINATORS: Record<string, string> = {all: "all", and: "all", any: "any", or: "any"};
const CONSTRAINT_OPS = [">=", "<=", ">", "<", "=="];

const SECRET_KEYS = new Set(["api_key", "apikey", "password", "passwd", "secret", "access_token", "refresh_token", "auth_token", "private_key", "credentials", "credential", "authorization", "cookie"]);
const SCRIPT_KEYS = new Set(["command", "shell", "script", "argv", "executable", "subprocess", "exec_cmd"]);
const RUNTIME_KEYS = new Set(["run_id", "run_state", "runtime_status", "attempt_id", "worker_pid", "lease_id", "started_at", "finished_at", "attempt_status"]);
const SAMPLE_KEYS = new Set(["sample_text", "sample_rows", "sample_content"]);
const AUTO_PROMOTE_KEYS = new Set(["auto_promote", "auto_adopt", "auto_replace", "autopromote", "autoapply", "replace_baseline"]);
const AUTHORITY_BOOL_KEYS = new Set(["autostart", "auto_start", "execute", "training_authorized", "runnable"]);
const ABS_PATH_RE = /^(?:[A-Za-z]:[\\/]|\\\\|~\/|\/[A-Za-z_][A-Za-z0-9_.-]*(?:\/|$))/;

const NODE_ALLOWED = new Set([
  "id", "kind", "capability", "title", "scope", "inputs", "input_ports", "output_ports",
  "parameters", "depends_on", "condition", "join", "matrix", "retry", "method",
  "method_ref", "preset", "preset_ref", "protocol", "protocol_digest", "human", "handoff",
  "candidates", "min_candidates", "conditional", "allow_policy_skip", "auto_execute",
  "adoption_policy", "metadata",
]);

function diag(code: string, reason: string, opts?: {node?: string | null; field?: string; severity?: "error" | "warning"; allowed?: unknown[]}): Diagnostic {
  return {
    node: opts?.node ?? null,
    field: opts?.field ?? "template",
    code,
    reason,
    severity: opts?.severity ?? "error",
    ...(opts?.allowed !== undefined ? {allowed: opts.allowed} : {}),
  };
}

function dedupe(diags: Diagnostic[]): Diagnostic[] {
  const seen = new Set<string>();
  const out: Diagnostic[] = [];
  for (const d of diags) {
    const k = `${d.severity}|${d.node}|${d.field}|${d.code}|${d.reason}`;
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(d);
  }
  return out;
}

function isScalar(v: unknown): boolean {
  if (v === null || typeof v === "boolean") return true;
  if (typeof v === "number") return Number.isFinite(v);
  return typeof v === "string" && v.length <= 256;
}

function scanHygiene(value: unknown, nodeId: string | null, prefix: string, out: Diagnostic[]): void {
  function walk(val: unknown, path: string): void {
    if (Array.isArray(val)) {
      val.forEach((item, i) => {
        const sub = path ? `${path}[${i}]` : `[${i}]`;
        if (typeof item === "string" && ABS_PATH_RE.test(item)) {
          out.push(diag("ABSOLUTE_PATH_FORBIDDEN", "绝对路径必须在计划绑定时提供，不能写入模板", {node: nodeId, field: sub}));
        } else {
          walk(item, sub);
        }
      });
      return;
    }
    if (isObj(val)) {
      for (const [k, v] of Object.entries(val)) {
        const kn = k.toLowerCase().replace(/-/g, "_");
        const sub = path ? `${path}.${k}` : k;
        if (SECRET_KEYS.has(kn)) {
          out.push(diag("SECRET_FIELD_FORBIDDEN", `模板中禁止凭据字段 ${k}`, {node: nodeId, field: sub}));
        } else if (SCRIPT_KEYS.has(kn)) {
          out.push(diag("SCRIPT_FORBIDDEN", `声明式模板中禁止可执行脚本字段 ${k}`, {node: nodeId, field: sub}));
        } else if (RUNTIME_KEYS.has(kn)) {
          out.push(diag("RUNTIME_STATE_FORBIDDEN", `模板中禁止运行状态字段 ${k}`, {node: nodeId, field: sub}));
        } else if (SAMPLE_KEYS.has(kn)) {
          out.push(diag("SAMPLE_CONTENT_FORBIDDEN", `模板中禁止样本正文字段 ${k}`, {node: nodeId, field: sub}));
        } else if (AUTHORITY_BOOL_KEYS.has(kn) && v !== false) {
          out.push(diag("EXECUTION_AUTHORITY_FORBIDDEN", `${k} 声称执行权限；模板是非执行声明`, {node: nodeId, field: sub}));
        } else if (AUTO_PROMOTE_KEYS.has(kn) && v) {
          out.push(diag("AUTO_PROMOTION_FORBIDDEN", `禁止自动晋升/采纳标志 ${k}`, {node: nodeId, field: sub}));
        } else if (kn === "adoption_policy" && v !== "HUMAN_DECISION_ONLY") {
          out.push(diag("AUTO_PROMOTION_FORBIDDEN", "adoption_policy 必须保持 HUMAN_DECISION_ONLY", {node: nodeId, field: sub}));
        } else {
          walk(v, sub);
        }
      }
      return;
    }
    if (typeof val === "string" && ABS_PATH_RE.test(val)) {
      out.push(diag("ABSOLUTE_PATH_FORBIDDEN", `路径 ${path} 的值是绝对路径，须改在计划阶段绑定`, {node: nodeId, field: path}));
    }
  }
  walk(value, prefix);
}

function checkPort(value: unknown, field: string, out: Diagnostic[], node: string | null = null): PortSpec | null {
  if (!isObj(value)) {
    out.push(diag("INVALID_PORT", "port 必须是包含 type 的对象", {node, field}));
    return null;
  }
  const allowedKeys = new Set(["type", "role", "view", "required", "multiple"]);
  const unknown = Object.keys(value).filter(k => !allowedKeys.has(k));
  if (unknown.length) {
    out.push(diag("INVALID_PORT", `port 包含未知字段 ${unknown.join(",")}`, {node, field: `${field}.${unknown[0]}`}));
    return null;
  }
  const spec = normalizePortSpec(value);
  if (!spec) {
    out.push(diag("INVALID_PORT", "port type 缺失或格式不正确", {node, field}));
    return null;
  }
  const types = portTypesOf(spec);
  const bad = types.filter(t => !PORT_TYPES.includes(t));
  if (!types.length || bad.length) {
    out.push(diag("INVALID_PORT", `不支持的端口类型 ${bad.join(",") || "(空)"}`, {node, field, allowed: PORT_TYPES}));
    return null;
  }
  const r = spec.role ?? null;
  const v = spec.view ?? null;
  if ((r !== null && typeof r !== "string") || (v !== null && typeof v !== "string")) {
    out.push(diag("INVALID_PORT", "port role/view 必须是字符串或 null", {node, field}));
    return null;
  }
  const evalRoles = new Set<string>(EVAL_ROLES);
  for (const t of types) {
    let ok = true;
    if (t === "ModelRef") ok = (r === null || r === "student" || r === "teacher") && v === null;
    else if (t === "ProviderModelRef") ok = (r === null || r === "teacher") && v === null;
    else if (t === "DatasetManifest") ok = (r === null || r in VIEWS) && (v === null || (r !== null && r in VIEWS && (VIEWS[r] as string[]).includes(v)));
    else if (t === "TypedDatasetRef") ok = (r === null || r === "FIT") && (v === null || v === "TYPED_FIT_CANDIDATE");
    else if (t === "EvaluationProtocol" || t === "ProtocolDigest") ok = (r === null || evalRoles.has(r)) && v === null;
    else if (t === "ViewRef") ok = (r === null || r in VIEWS) && v === null;
    else ok = r === null && v === null;
    if (!ok) {
      out.push(diag("INVALID_PORT", `端口类型 ${t} 的 role=${String(r)} / view=${String(v)} 组合不合法`, {node, field}));
      return null;
    }
  }
  return spec;
}

function checkCondition(cond: unknown, named: Dict, field: string, out: Diagnostic[], depth = 0, seen: Set<string> = new Set(), budget: {n: number} = {n: 0}): void {
  budget.n += 1;
  if (budget.n > 128 || depth > 6) {
    out.push(diag("CONDITION_INVALID", "条件嵌套过深或节点过多", {field}));
    return;
  }
  if (typeof cond === "string") {
    if (!ID_RE.test(cond)) {
      out.push(diag("ARBITRARY_EXPRESSION", `禁止表达式字符串条件 ${JSON.stringify(cond)}；请使用白名单命名条件或结构化谓词`, {field}));
      return;
    }
    if (!(cond in named)) {
      out.push(diag("CONDITION_NOT_WHITELISTED", `命名条件 ${cond} 不在模板 conditions 白名单中`, {field}));
      return;
    }
    if (seen.has(cond)) {
      out.push(diag("CONDITION_INVALID", `命名条件循环引用 ${cond}`, {field}));
      return;
    }
    checkCondition(named[cond], named, field, out, depth + 1, new Set([...seen, cond]), budget);
    return;
  }
  if (!isObj(cond) || !Object.keys(cond).length) {
    out.push(diag("CONDITION_INVALID", "condition 必须是非空谓词对象或命名条件名", {field}));
    return;
  }
  const keys = Object.keys(cond);
  const badExpr = keys.filter(k => EXPR_KEYS.has(k));
  if (badExpr.length) {
    out.push(diag("ARBITRARY_EXPRESSION", `禁止任意表达式字段 ${badExpr[0]}`, {field}));
    return;
  }
  if (keys.length === 1 && keys[0] === "ref") {
    const name = cond.ref;
    if (typeof name !== "string" || !(name in named)) {
      out.push(diag("CONDITION_NOT_WHITELISTED", `引用命名条件 ${String(name)} 未在白名单中声明`, {field}));
      return;
    }
    if (seen.has(name)) {
      out.push(diag("CONDITION_INVALID", `命名条件循环引用 ${name}`, {field}));
      return;
    }
    checkCondition(named[name], named, field, out, depth + 1, new Set([...seen, name]), budget);
    return;
  }
  if (keys.length === 1 && keys[0] in COMBINATORS) {
    const target = COMBINATORS[keys[0]];
    const items = cond[keys[0]];
    if (!Array.isArray(items) || items.length < 1 || items.length > 32) {
      out.push(diag("CONDITION_INVALID", `${target} 需要 1..32 个子谓词`, {field}));
      return;
    }
    items.forEach((c, i) => checkCondition(c, named, `${field}.${target}[${i}]`, out, depth + 1, seen, budget));
    return;
  }
  if (keys.length === 1 && keys[0] === "not") {
    if (!isObj(cond.not) && typeof cond.not !== "string") {
      out.push(diag("CONDITION_INVALID", "not 需要一个谓词子节点", {field}));
      return;
    }
    checkCondition(cond.not, named, `${field}.not`, out, depth + 1, seen, budget);
    return;
  }
  if (!(keys.length === 3 && "fact" in cond && "op" in cond && "value" in cond)) {
    out.push(diag("CONDITION_INVALID", "谓词必须是 {fact,op,value} 或单个 all/any/not 组合器", {field}));
    return;
  }
  const fact = cond.fact;
  if (typeof fact !== "string" || !FACT_RE.test(fact)) {
    out.push(diag("CONDITION_FACT_NOT_ALLOWED", `事实键 ${String(fact)} 不合法`, {field: `${field}.fact`}));
  } else if (!CONDITION_FACT_ROOTS.has(fact.split(".")[0])) {
    out.push(diag("CONDITION_FACT_NOT_ALLOWED", `事实 ${fact} 的根不在条件事实白名单中`, {field: `${field}.fact`}));
  }
  const opRaw = cond.op;
  const op = typeof opRaw === "string" ? (OP_ALIASES[opRaw] ?? opRaw) : "";
  if (!(CONDITION_OPS as readonly string[]).includes(op)) {
    out.push(diag("CONDITION_OP_NOT_ALLOWED", `操作符 ${String(opRaw)} 不在白名单中`, {field: `${field}.op`, allowed: [...CONDITION_OPS]}));
    return;
  }
  const val = cond.value;
  if (["lt", "lte", "gt", "gte"].includes(op)) {
    if (!isFiniteNumber(val)) out.push(diag("CONDITION_INVALID", `${op} 需要有限数值`, {field: `${field}.value`}));
  } else if (op === "in" || op === "not_in") {
    if (!Array.isArray(val) || val.length < 1 || val.length > 32 || !val.every(isScalar)) {
      out.push(diag("CONDITION_INVALID", `${op} 需要 1..32 个标量值`, {field: `${field}.value`}));
    } else if (new Set(val.map(v => JSON.stringify(v))).size !== val.length) {
      out.push(diag("CONDITION_INVALID", `${op} 的值必须唯一`, {field: `${field}.value`}));
    }
  } else if (!isScalar(val)) {
    out.push(diag("CONDITION_INVALID", `${op} 需要标量值`, {field: `${field}.value`}));
  }
}

function checkRef(value: unknown, expectedKind: string, field: string, node: string | null, projectId: string, out: Diagnostic[]): void {
  if (!isObj(value) || Object.keys(value).length !== 5 ||
      !("project_id" in value && "kind" in value && "id" in value && "revision" in value && "digest" in value)) {
    out.push(diag("INVALID_REF", `${field} 必须是精确的 {project_id,kind,id,revision,digest} 引用`, {node, field}));
    return;
  }
  if (value.kind !== expectedKind) {
    out.push(diag("INVALID_REF", `${field}.kind 应为 ${expectedKind}，实际 ${String(value.kind)}`, {node, field}));
  }
  if (value.project_id !== projectId) {
    out.push(diag("CROSS_PROJECT_REFERENCE", `${field} 属于项目 ${String(value.project_id)}，跨项目复用须先显式导入`, {node, field}));
  }
  if (typeof value.id !== "string" || !ID_RE.test(value.id) || !Number.isInteger(value.revision) || (value.revision as number) < 1 || !isHex64(value.digest)) {
    out.push(diag("INVALID_REF", `${field} 的 id/revision/digest 字段不合法`, {node, field}));
  }
}

function baseIdOf(sel: string): string {
  const idx = sel.indexOf("[");
  return idx > 0 && sel.endsWith("]") ? sel.slice(0, idx) : sel;
}

export function validateTemplateLocal(input: Dict, projectId: string): TemplateValidationResult {
  const t = normalizeTemplateProposal(input);
  const diags: Diagnostic[] = [];
  const push = (d: Diagnostic) => diags.push(d);

  if (!PROJ_ID_RE.test(projectId)) push(diag("INVALID_PROJECT_ID", "project_id 须匹配 [A-Za-z0-9_-]{1,128}", {field: "project_id"}));
  if (typeof t.template_id !== "string" || !ID_RE.test(t.template_id)) {
    push(diag("INVALID_IDENTIFIER", "template_id 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}", {field: "template_id"}));
  }
  if (!Number.isInteger(t.revision) || (t.revision as number) < 1) push(diag("INVALID_REVISION", "revision 必须是 >=1 的整数", {field: "revision"}));
  if (typeof t.title !== "string" || t.title.length > 200) push(diag("INVALID_FIELD", "title 必须是 <=200 字符的字符串", {field: "title"}));

  scanHygiene({metadata: t.metadata, title: t.title, notes: t.notes, slots: t.slots, conditions: t.conditions, parameters: t.parameters}, null, "", diags);

  if (t.parent !== null && t.parent !== undefined) {
    checkRef(t.parent, "template", "parent", null, projectId, diags);
    if (isObj(t.parent)) {
      if (t.parent.id !== t.template_id) push(diag("CROSS_VERSION_REFERENCE", "parent.id 必须与 template_id 相同（同一线谱）", {field: "parent"}));
      if (typeof t.parent.revision === "number" && typeof t.revision === "number" && t.parent.revision >= t.revision) {
        push(diag("CROSS_VERSION_REFERENCE", "parent.revision 必须小于派生的 template revision", {field: "parent"}));
      }
    }
  }

  for (const [field, kind] of [["eval_method", "eval_method"], ["selection_policy", "selection_policy"]] as const) {
    if (t[field] !== null && t[field] !== undefined) checkRef(t[field], kind, field, null, projectId, diags);
  }
  if (t.protocol !== null && t.protocol !== undefined) {
    if (!isObj(t.protocol) || !isHex64(t.protocol.protocol_digest)) {
      push(diag("INVALID_DIGEST", "template protocol 需要 64 位 hex protocol_digest", {field: "protocol.protocol_digest"}));
    }
  }

  // Slots
  const slotPorts = new Map<string, PortSpec>();
  const rawSlots = Array.isArray(t.slots) ? t.slots : [];
  if (!Array.isArray(t.slots) || rawSlots.length > 64) push(diag("INVALID_FIELD", "slots 必须是 <=64 项的列表", {field: "slots"}));
  rawSlots.forEach((s, i) => {
    if (!isObj(s)) {
      push(diag("INVALID_FIELD", "slot 必须是对象", {field: `slots[${i}]`}));
      return;
    }
    const name = s.name;
    if (typeof name !== "string" || !ID_RE.test(name)) {
      push(diag("INVALID_IDENTIFIER", `无效输入槽名称 ${String(name)}`, {field: `slots[${i}].name`}));
      return;
    }
    if (slotPorts.has(name)) {
      push(diag("DUPLICATE_SLOT", `重复输入槽 ${name}`, {field: `slots.${name}`}));
      return;
    }
    if (s.required !== undefined && typeof s.required !== "boolean") {
      push(diag("INVALID_FIELD", "slot required 必须是布尔值", {field: `slots.${name}`}));
      return;
    }
    const spec = checkPort(s.port, `slots.${name}`, diags);
    if (spec) slotPorts.set(name, spec);
  });

  // Template parameter space
  const paramNames = new Set<string>();
  if (!isObj(t.parameters)) {
    push(diag("INVALID_PARAMETER", "parameters 必须是对象", {field: "parameters"}));
  } else {
    const keys = Object.keys(t.parameters);
    if (keys.length > 64) push(diag("INVALID_PARAMETER", "模板参数数量超过 64", {field: "parameters"}));
    for (const name of keys) {
      const spec = (t.parameters as Dict)[name];
      if (!ID_RE.test(name)) {
        push(diag("INVALID_PARAMETER", `无效参数名 ${name}`, {field: `parameters.${name}`}));
        continue;
      }
      if (!isObj(spec) || !["integer", "number", "boolean", "string"].includes(String(spec.type))) {
        push(diag("INVALID_PARAMETER", `参数 ${name} 需要 type ∈ integer/number/boolean/string`, {field: `parameters.${name}`}));
        continue;
      }
      const tName = String(spec.type);
      if ("default" in spec) {
        const d = spec.default;
        const ok = tName === "integer" ? (Number.isInteger(d)) : tName === "number" ? isFiniteNumber(d) : tName === "boolean" ? typeof d === "boolean" : typeof d === "string";
        if (!ok || (isFiniteNumber(d) && typeof spec.minimum === "number" && d < spec.minimum) || (isFiniteNumber(d) && typeof spec.maximum === "number" && d > spec.maximum)) {
          push(diag("INVALID_PARAMETER", `参数 ${name} 的 default 超出类型/范围约束`, {field: `parameters.${name}`}));
          continue;
        }
      }
      paramNames.add(name);
    }
  }

  // Named conditions
  const named = isObj(t.conditions) ? t.conditions : {};
  if (!isObj(t.conditions)) push(diag("CONDITION_INVALID", "conditions 必须是对象", {field: "conditions"}));
  else {
    for (const [k, v] of Object.entries(named)) {
      if (!ID_RE.test(k)) {
        push(diag("CONDITION_INVALID", `命名条件名 ${k} 不合法`, {field: `conditions.${k}`}));
        continue;
      }
      checkCondition(typeof v === "string" ? v : v, named, `conditions.${k}`, diags);
    }
  }

  // Nodes & ports
  const allRawNodes = Array.isArray(input.nodes) ? input.nodes : [];
  if (!allRawNodes.length || allRawNodes.length > 128) {
    push(diag("GRAPH_TOO_LARGE", "nodes 必须包含 1..128 个模板节点", {field: "nodes"}));
  }
  const baseNodes = new Map<string, {
    raw: Dict; kind: string; cap: string | null;
    inPorts: Record<string, {port: PortSpec | null; required: boolean; multiple: boolean}>;
    outPorts: Record<string, PortSpec>; join: string; cond: unknown; matrix: boolean;
  }>();

  allRawNodes.forEach((raw, idx) => {
    if (!isObj(raw)) {
      push(diag("INVALID_NODE", `第 ${idx} 个节点必须是对象`, {field: `nodes[${idx}]`}));
      return;
    }
    const nid = typeof raw.id === "string" ? raw.id : "";
    const nodeLabel = nid || null;
    if (!ID_RE.test(nid) && raw.matrix === undefined) {
      push(diag("INVALID_NODE_ID", `无效节点 ID ${JSON.stringify(nid)}`, {node: nodeLabel, field: "id"}));
      return;
    }
    if (baseNodes.has(nid)) {
      push(diag("DUPLICATE_NODE_ID", `重复节点 ID ${nid}`, {node: nid, field: "id"}));
      return;
    }
    for (const k of Object.keys(raw)) {
      if (k === "invalid" || k === "method_ref" || k === "preset_ref") continue; // aliases normalized by TemplateRevision
      if (!NODE_ALLOWED.has(k)) push(diag("UNKNOWN_FIELD", `节点不支持字段 ${k}`, {node: nid, field: k}));
    }
    scanHygiene(raw, nid, "", diags);

    const kind = typeof raw.kind === "string" ? raw.kind : "capability";
    if (!(NODE_KINDS as readonly string[]).includes(kind)) {
      push(diag("INVALID_NODE_KIND", `kind=${kind} 必须是 ${NODE_KINDS.join("/")}`, {node: nid, field: "kind"}));
    }
    let capId: string | null = typeof raw.capability === "string" && raw.capability ? raw.capability : null;
    if (kind === "capability") {
      if (capId === null) {
        if (!isObj(raw.input_ports) && !isObj(raw.inputs) && !isObj(raw.output_ports)) {
          push(diag("INVALID_CAPABILITY", "capability 节点需要能力 ID 或显式类型端口声明", {node: nid, field: "capability"}));
        }
      } else if (!CAP_ID_RE.test(capId)) {
        push(diag("INVALID_CAPABILITY", `无效能力 ID ${capId}`, {node: nid, field: "capability"}));
        capId = null;
      }
    } else if (raw.capability !== undefined && raw.capability !== null && typeof raw.capability !== "string") {
      push(diag("INVALID_CAPABILITY", "capability 必须是字符串", {node: nid, field: "capability"}));
      capId = null;
    }

    const inPorts = inputPortsForNode(raw);
    const outPorts = outputPortsForNode(raw);
    const knownCap = capId && CAPABILITY_CATALOG[capId] ? CAPABILITY_CATALOG[capId] : null;
    const rawIp = isObj(raw.input_ports) ? raw.input_ports : {};
    for (const [pn, pspec] of Object.entries(rawIp)) {
      if (!PORT_NAME_RE.test(pn)) {
        push(diag("INVALID_PORT", `无效输入端口名 ${pn}`, {node: nid, field: `input_ports.${pn}`}));
        continue;
      }
      const parsed = checkPort(pspec, `input_ports.${pn}`, diags, nid);
      if (!parsed) continue;
      if (knownCap && !(pn in knownCap.inputs)) {
        push(diag("INVALID_PORT", `端口 ${pn} 不属于能力 ${knownCap.capability_id}（允许 ${Object.keys(knownCap.inputs).join(",")}）`, {node: nid, field: `input_ports.${pn}`}));
      } else if (knownCap && !portsCompatible(parsed, knownCap.inputs[pn])) {
        push(diag("INVALID_PORT", `声明的输入端口 ${pn} 与能力端口类型不兼容`, {node: nid, field: `input_ports.${pn}`}));
      }
      if (isObj(pspec) && pspec.multiple !== undefined && typeof pspec.multiple !== "boolean") {
        push(diag("INVALID_PORT", `端口 ${pn} multiple 必须是布尔值`, {node: nid, field: `input_ports.${pn}`}));
      }
    }
    const rawOp = isObj(raw.output_ports) ? raw.output_ports : {};
    for (const [pn, pspec] of Object.entries(rawOp)) {
      if (!PORT_NAME_RE.test(pn)) {
        push(diag("INVALID_PORT", `无效输出端口名 ${pn}`, {node: nid, field: `output_ports.${pn}`}));
        continue;
      }
      const parsed = checkPort(pspec, `output_ports.${pn}`, diags, nid);
      if (!parsed) continue;
      if (knownCap && !(pn in knownCap.outputs)) {
        push(diag("INVALID_PORT", `输出端口 ${pn} 不属于能力 ${knownCap.capability_id}`, {node: nid, field: `output_ports.${pn}`}));
      } else if (knownCap && !portsCompatible(parsed, knownCap.outputs[pn])) {
        push(diag("INVALID_PORT", `声明的输出端口 ${pn} 与能力输出端口不兼容`, {node: nid, field: `output_ports.${pn}`}));
      }
    }

    // Recompute clean inPorts/outPorts maps after explicit overrides (filter invalid declarations conservatively by retaining declared for edge checks).
    const cleanIn: typeof inPorts = {};
    for (const [pn, meta] of Object.entries(inPorts)) {
      if (knownCap && !(pn in knownCap.inputs)) continue;
      cleanIn[pn] = meta;
    }
    const cleanOut: Record<string, PortSpec> = {};
    for (const [pn, ps] of Object.entries(outPorts)) {
      if (knownCap && !(pn in knownCap.outputs)) continue;
      cleanOut[pn] = ps;
    }

    if (kind === "human") {
      const h = raw.human ?? {};
      if (!isObj(h)) push(diag("INVALID_FIELD", "human 配置必须是对象", {node: nid, field: "human"}));
      else if (h.requires_confirmation === false || h.auto_approve === true || h.auto_complete === true) {
        push(diag("HUMAN_CONFIRMATION_REQUIRED", "人工任务不能关闭确认或开启自动审批", {node: nid, field: "human"}));
      }
      if (!Object.keys(cleanOut).length) push(diag("HUMAN_OUTPUT_REQUIRED", "human 任务必须声明带类型的输出回执端口", {node: nid, field: "output_ports"}));
    }
    if (kind === "external") {
      const ho = raw.handoff;
      if (!isObj(ho) || !Object.keys(ho).length) push(diag("EXTERNAL_HANDOFF_REQUIRED", "external 任务需要 handoff 合同对象", {node: nid, field: "handoff"}));
      else {
        const ch = ho.channel ?? ho.kind;
        if (typeof ch !== "string" || !EXTERNAL_CHANNELS.includes(ch)) {
          push(diag("EXTERNAL_CHANNEL_FORBIDDEN", `外部通道 ${String(ch)} 不在白名单中`, {node: nid, field: "handoff", allowed: EXTERNAL_CHANNELS}));
        }
        if (ho.auto_accept === true || raw.auto_accept === true) {
          push(diag("EXTERNAL_AUTO_ACCEPT_FORBIDDEN", "外部交接必须先预览再显式接收，禁止 auto_accept", {node: nid, field: "handoff"}));
        }
      }
      if (!Object.keys(cleanOut).length) push(diag("EXTERNAL_OUTPUT_REQUIRED", "external 任务必须声明带类型的输出 manifest/receipt 端口", {node: nid, field: "output_ports"}));
    }

    // Node parameters against capability params
    const nparams = raw.parameters ?? {};
    if (!isObj(nparams)) push(diag("INVALID_PARAMETER", "节点 parameters 必须是对象", {node: nid, field: "parameters"}));
    else {
      for (const [pk, pv] of Object.entries(nparams)) {
        if (knownCap && Object.keys(knownCap.params).length > 0 && !(pk in knownCap.params)) {
          push(diag("INVALID_PARAMETER", `参数 ${pk} 未在能力 ${knownCap.capability_id} 中声明（允许 ${Object.keys(knownCap.params).join(",")}）`, {node: nid, field: `parameters.${pk}`}));
        }
        if (typeof pv === "string" && pv.startsWith("param.")) {
          const pname = pv.slice(6);
          if (!paramNames.has(pname)) push(diag("INVALID_PARAMETER", `未知模板参数引用 ${pv}`, {node: nid, field: `parameters.${pk}`}));
        } else if (knownCap && pk in knownCap.params && (knownCap.params[pk] === "integer" || knownCap.params[pk] === "number") && typeof pv !== "object") {
          if (typeof pv !== "number" || !Number.isFinite(pv)) {
            push(diag("INVALID_PARAMETER", `参数 ${pk} 需要 ${knownCap.params[pk]} 字面量或 param.引用`, {node: nid, field: `parameters.${pk}`}));
          }
        }
      }
    }

    // Retry bounds
    const retry = raw.retry;
    if (retry !== undefined && retry !== null && retry !== false) {
      if (!isObj(retry)) push(diag("INFINITE_RETRY_FORBIDDEN", "retry 必须是显式有限对象 {max_attempts: N}", {node: nid, field: "retry"}));
      else {
        const ma = retry.max_attempts ?? (typeof retry.max_retries === "number" ? retry.max_retries + 1 : undefined);
        if (retry.infinite === true || retry.forever === true || !Number.isInteger(ma) || (ma as number) <= 0) {
          push(diag("INFINITE_RETRY_FORBIDDEN", "retry max_attempts 必须是有限正整数，禁止无限重试", {node: nid, field: "retry"}));
        } else if ((ma as number) > 16) {
          push(diag("RETRY_LIMIT_EXCEEDED", `retry max_attempts 超过上限 16`, {node: nid, field: "retry"}));
        }
      }
    }

    // Matrix bounds
    const m = raw.matrix;
    if (m !== undefined && m !== null) {
      if (!isObj(m)) push(diag("INVALID_MATRIX", "matrix 必须是轴对象", {node: nid, field: "matrix"}));
      else {
        const axes = isObj(m.axes) ? m.axes as Dict : m as Dict;
        const entries = Object.entries(axes);
        if (!entries.length || entries.length > 8) push(diag("INVALID_MATRIX", "matrix 轴数量须为 1..8", {node: nid, field: "matrix"}));
        let cells = 1;
        for (const [, vals] of entries) {
          if (!Array.isArray(vals) || vals.length < 1 || vals.length > 64) push(diag("INVALID_MATRIX", "matrix 每个轴需要 1..64 个取值", {node: nid, field: "matrix"}));
          else cells *= vals.length;
        }
        if (cells > 256) push(diag("MATRIX_TOO_LARGE", `matrix 展开格数 ${cells} 超过 256`, {node: nid, field: "matrix"}));
      }
    }

    // Condition, method/preset refs, protocol_digest
    if (raw.condition !== undefined && raw.condition !== null) {
      checkCondition(raw.condition, named, "condition", diags);
    }
    const methodRef = raw.method ?? raw.method_ref;
    if (methodRef !== undefined && methodRef !== null) checkRef(methodRef, "method", "method", nid, projectId, diags);
    const presetRef = raw.preset ?? raw.preset_ref;
    if (presetRef !== undefined && presetRef !== null) checkRef(presetRef, "preset", "preset", nid, projectId, diags);
    const pdig = raw.protocol_digest ?? (isObj(raw.protocol) ? raw.protocol.protocol_digest : (typeof raw.protocol === "string" ? raw.protocol : undefined));
    if (pdig !== undefined && pdig !== null && !isHex64(pdig)) {
      push(diag("INVALID_DIGEST", "节点 protocol_digest 必须是 64 位 hex 字符串", {node: nid, field: "protocol_digest"}));
    }

    const join = typeof raw.join === "string" ? raw.join : ALL_SUCCESS;
    if (!(JOIN_MODES as readonly string[]).includes(join)) {
      push(diag(kind === "selection" ? "PREMATURE_SELECTION" : "INVALID_JOIN_MODE", `join=${join} 不在支持范围（${JOIN_MODES.join("/")}）`, {node: nid, field: "join"}));
    }

    baseNodes.set(nid, {
      raw, kind: (NODE_KINDS as readonly string[]).includes(kind) ? kind : "capability", cap: capId,
      inPorts: cleanIn, outPorts: cleanOut, join, cond: raw.condition ?? null, matrix: m !== undefined && m !== null,
    });
  });

  // Build pair graph and port binding maps from canonical edges + leftover node.inputs
  type DataCand = {srcLabel: string; srcBase: string | null; tPort: string; cond: boolean; field: string; tNode: string};
  const dataCands: DataCand[] = [];
  const ctrlCands: Array<{src: string; dst: string; cond: boolean}> = [];
  const rawEdges = Array.isArray(input.edges) ? input.edges : [];

  const addDataBinding = (srcRaw: string, tNode: string, tPort: string, cond: boolean, field: string, nodeLabel: string | null) => {
    const sp = parseEndpoint(srcRaw);
    const tInfo = baseNodes.get(tNode);
    if (!tInfo || !tPort) return;
    if (!inPortExists(tInfo, tPort)) {
      push(diag("INVALID_PORT", `节点 ${tNode} 上不存在输入端口 ${tPort}`, {node: nodeLabel, field, allowed: Object.keys(tInfo.inPorts)}));
      return;
    }
    if (srcRaw.startsWith("input.") || srcRaw.startsWith("slot.")) {
      const sname = srcRaw.split(".")[1];
      if (!slotPorts.has(sname)) {
        push(diag("DANGLING_DEPENDENCY", `绑定了不存在的输入槽 ${sname}`, {node: nodeLabel, field}));
        return;
      }
      dataCands.push({srcLabel: `input.${sname}`, srcBase: null, tPort, cond, field, tNode});
      return;
    }
    const parsedS = parseEndpoint(srcRaw);
    const sBase = parsedS?.node ? baseIdOf(parsedS.node) : "";
    const sPort = parsedS?.port ?? null;
    if (!sBase || !baseNodes.has(sBase)) {
      push(diag("DANGLING_DEPENDENCY", `输入绑定引用了不存在的节点 ${sBase || srcRaw}`, {node: nodeLabel, field}));
      return;
    }
    if (sPort === null) {
      push(diag("INVALID_PORT", `输入绑定 ${srcRaw} 必须指向 'node.out_port' 或 'input.slot'`, {node: nodeLabel, field}));
      return;
    }
    if (!(sPort in baseNodes.get(sBase)!.outPorts)) {
      push(diag("INVALID_PORT", `源节点 ${sBase} 没有输出端口 ${sPort}`, {node: nodeLabel, field}));
      return;
    }
    dataCands.push({srcLabel: `${sBase}.${sPort}`, srcBase: sBase, tPort, cond, field, tNode});
  };

  function inPortExists(info: {inPorts: Record<string, unknown>}, pn: string): boolean {
    return Object.prototype.hasOwnProperty.call(info.inPorts, pn);
  }

  rawEdges.forEach((e, i) => {
    const f = `edges[${i}]`;
    if (!isObj(e)) {
      push(diag("INVALID_EDGE", "edge 必须是对象", {field: f}));
      return;
    }
    const srcS = e.source ?? e.from;
    const tgtS = e.target ?? e.to;
    if (typeof srcS !== "string" || typeof tgtS !== "string" || !srcS.trim() || !tgtS.trim()) {
      push(diag("INVALID_EDGE", "edge source 和 target 必须是非空字符串", {field: f}));
      return;
    }
    const condRaw = e.conditional ?? e.allow_policy_skip ?? false;
    if (typeof condRaw !== "boolean") push(diag("INVALID_EDGE", "edge conditional 必须是布尔值", {field: `${f}.conditional`}));
    const cond = condRaw === true;
    const sCanon = srcS.trim().startsWith("slot.") ? "input." + srcS.trim().slice(5) : srcS.trim();
    const tCanon = tgtS.trim();
    if (tCanon.startsWith("input.") || tCanon.startsWith("slot.")) {
      push(diag("INVALID_EDGE", "edge target 不能是输入槽", {field: `${f}.target`}));
      return;
    }
    const tP = parseEndpoint(tCanon);
    const tNodeSel = tP?.node ?? "";
    const tBase = baseIdOf(tNodeSel);
    if (!baseNodes.has(tBase)) {
      push(diag("DANGLING_DEPENDENCY", `edge 指向未知节点 ${tNodeSel || tCanon}`, {field: `${f}.target`, node: tBase || null}));
      return;
    }
    const tPort = tP?.port ?? null;
    const isSlotSrc = sCanon.startsWith("input.");
    const sP = isSlotSrc ? null : parseEndpoint(sCanon);
    const sNodeSel = sP?.node ?? "";
    const sBase = baseIdOf(sNodeSel);
    if (!isSlotSrc && !baseNodes.has(sBase)) {
      push(diag("DANGLING_DEPENDENCY", `edge 引用了未知源节点 ${sNodeSel || sCanon}`, {field: `${f}.source`, node: tBase}));
      return;
    }
    if (tPort === null && (!isSlotSrc && sP?.port)) {
      push(diag("TARGET_PORT_REQUIRED", "携带数据的边必须指向具体输入端口（node.port）", {field: `${f}.target`, node: tBase}));
      return;
    }
    if (tPort === null && isSlotSrc) {
      push(diag("TARGET_PORT_REQUIRED", "输入槽绑定必须指向具体输入端口（node.port）", {field: `${f}.target`, node: tBase}));
      return;
    }
    if (tPort === null && !isSlotSrc && !sP?.port) {
      ctrlCands.push({src: sNodeSel, dst: tNodeSel, cond});
      return;
    }
    // Data edge
    if (isSlotSrc) {
      const sname = sCanon.split(".")[1];
      if (!slotPorts.has(sname)) {
        push(diag("DANGLING_DEPENDENCY", `edge source 引用了未知输入槽 ${sname}`, {field: `${f}.source`, node: tBase}));
        return;
      }
      if (tPort && inPortExists(baseNodes.get(tBase)!, tPort)) {
        dataCands.push({srcLabel: `input.${sname}`, srcBase: null, tPort, cond, field: `${f}.target`, tNode: tNodeSel});
      } else if (tPort) {
        push(diag("INVALID_PORT", `节点 ${tBase} 上不存在输入端口 ${tPort}`, {field: `${f}.target`, node: tBase}));
      }
      return;
    }
    const sPort = sP?.port ?? null;
    if (sPort === null) {
      push(diag("INVALID_PORT", "控制源不能绑定带类型输入端口", {field: `${f}.source`, node: tBase}));
      return;
    }
    if (!baseNodes.get(sBase) || !(sPort in baseNodes.get(sBase)!.outPorts)) {
      push(diag("INVALID_PORT", `源节点 ${sBase} 没有输出端口 ${sPort}`, {field: `${f}.source`, node: tBase}));
      return;
    }
    if (tPort && !inPortExists(baseNodes.get(tBase)!, tPort)) {
      push(diag("INVALID_PORT", `节点 ${tBase} 上不存在输入端口 ${tPort}`, {field: `${f}.target`, node: tBase}));
      return;
    }
    dataCands.push({srcLabel: `${sBase}.${sPort}`, srcBase: sBase, tPort: tPort as string, cond, field: `${f}.target`, tNode: tNodeSel});
  });

  // Leftover node.inputs (bindings normalizeTemplateProposal intentionally did not convert)
  for (const n of allRawNodes.filter(isObj)) {
    const nid = typeof n.id === "string" ? n.id : "";
    if (!isObj(n.inputs)) {
      if (n.inputs !== undefined && n.inputs !== null) push(diag("INVALID_PORT", "node inputs 必须是对象", {node: nid, field: "inputs"}));
      continue;
    }
    for (const [pn, val] of Object.entries(n.inputs as Dict)) {
      if (!baseNodes.has(nid)) continue;
      const info = baseNodes.get(nid)!;
      if (!inPortExists(info, pn)) {
        push(diag("INVALID_PORT", `节点 ${nid} 上不存在输入端口 ${pn}`, {node: nid, field: `inputs.${pn}`, allowed: Object.keys(info.inPorts)}));
        continue;
      }
      const items = Array.isArray(val) ? val : [val];
      if (Array.isArray(val) && !info.inPorts[pn].multiple) {
        push(diag("PORT_MULTIPLE_BINDINGS", `输入端口 ${pn} 非 multiple 却绑定了数组`, {node: nid, field: `inputs.${pn}`}));
      }
      for (const item of items) {
        const ref = typeof item === "string" ? item : (isObj(item) && typeof item.ref === "string" ? item.ref : "");
        const condOverride = isObj(item) && typeof item.conditional === "boolean" ? item.conditional : null;
        if (!ref) {
          push(diag("INVALID_PORT", `无法解析端口 ${pn} 的绑定`, {node: nid, field: `inputs.${pn}`}));
          continue;
        }
        const cond = condOverride !== null ? condOverride : !info.inPorts[pn].required;
        addDataBinding(ref, nid, pn, cond, `inputs.${pn}`, nid);
      }
    }
    if (Array.isArray(n.depends_on)) {
      n.depends_on.forEach((d, di) => {
        if (typeof d === "string") {
          if (!ID_RE.test(d) || d.includes(".") || !baseNodes.has(d)) {
            push(diag("DANGLING_DEPENDENCY", `depends_on 需要存在的节点 ID，收到 ${d}`, {node: nid, field: `depends_on[${di}]`}));
          } else {
            ctrlCands.push({src: d, dst: nid, cond: false});
          }
        } else if (isObj(d) && typeof d.node === "string" && baseNodes.has(baseIdOf(d.node))) {
          ctrlCands.push({src: d.node, dst: nid, cond: d.conditional === true || d.allow_policy_skip === true});
        } else {
          push(diag("DANGLING_DEPENDENCY", "depends_on 项引用了未知节点", {node: nid, field: `depends_on[${di}]`}));
        }
      });
    }
  }

  // Port compatibility & multiplicity & conditional-required & missing required inputs
  const byTargetPort = new Map<string, {sources: Set<string>; cond: boolean; node: string; port: string}>();
  for (const c of dataCands) {
    const tInfo = baseNodes.get(baseIdOf(c.tNode));
    if (!tInfo) continue;
    const dstMeta = tInfo.inPorts[c.tPort];
    if (!dstMeta) continue;
    let actual: PortSpec | null = null;
    if (c.srcLabel.startsWith("input.")) {
      actual = slotPorts.get(c.srcLabel.slice(6)) ?? null;
    } else {
      const parsed = parseEndpoint(c.srcLabel);
      if (parsed?.node) actual = baseNodes.get(baseIdOf(parsed.node))?.outPorts[parsed.port ?? ""] ?? null;
    }
    if (dstMeta.port && actual && !portsCompatible(actual, dstMeta.port)) {
      push(diag("PORT_MISMATCH", `端口 ${c.tPort} 期望 ${JSON.stringify(dstMeta.port)}，收到 ${JSON.stringify(actual)}`, {node: tInfo.raw.id as string, field: c.field}));
    }
    const key = `${c.tNode}\u0000${c.tPort}`;
    const entry = byTargetPort.get(key) ?? {sources: new Set<string>(), cond: true, node: c.tNode, port: c.tPort};
    entry.sources.add(c.srcLabel);
    entry.cond = entry.cond && c.cond;
    byTargetPort.set(key, entry);
  }
  for (const entry of byTargetPort.values()) {
    const tBase = baseIdOf(entry.node);
    const dstMeta = baseNodes.get(tBase)?.inPorts[entry.port];
    if (!dstMeta) continue;
    if (entry.sources.size > 1 && !dstMeta.multiple) {
      push(diag("PORT_MULTIPLE_BINDINGS", `输入端口 ${entry.port} 收到 ${entry.sources.size} 个数据源，但 multiple=False`, {node: tBase, field: `inputs.${entry.port}`}));
    }
    // Conditional required check: per edge (if any conditional source edge targets required port).
    const hasCondEdge = dataCands.some(c => c.tNode === entry.node && c.tPort === entry.port && c.cond);
    if (hasCondEdge && dstMeta.required) {
      push(diag("CONDITIONAL_REQUIRED_PORT", `必需输入端口 ${entry.port} 绑定了可策略跳过的 conditional 来源（请改用控制依赖或 optional 端口）`, {node: tBase, field: `inputs.${entry.port}`}));
    }
  }
  for (const [nid, info] of baseNodes) {
    for (const [pn, meta] of Object.entries(info.inPorts)) {
      if (!meta.required) continue;
      const has = dataCands.some(c => baseIdOf(c.tNode) === nid && c.tPort === pn);
      if (!has) {
        push(diag("MISSING_REQUIRED_INPUT", `节点 ${nid} 的必需输入端口 ${pn} 未绑定`, {node: nid, field: `inputs.${pn}`}));
      }
    }
  }

  // Pair adjacency & conditions (skip cell-qualified selectors for cycle check to avoid base-level false positives; server checks expanded graph).
  const nodeIds = Array.from(baseNodes.keys()).sort();
  const idSet = new Set(nodeIds);
  const depsMap = new Map<string, Set<string>>();
  for (const id of nodeIds) depsMap.set(id, new Set());
  const pairCond = new Map<string, boolean>();
  const nonConcretePairs = (a: string, b: string) => !a.includes("[") && !b.includes("]");

  for (const c of dataCands) {
    if (!c.srcBase || baseIdOf(c.tNode) !== c.tNode) continue;
    if (!nonConcretePairs(c.srcBase, c.tNode)) continue;
    if (idSet.has(c.srcBase) && idSet.has(c.tNode)) {
      depsMap.get(c.tNode)?.add(c.srcBase);
      const k = `${c.srcBase}\u0000${c.tNode}`;
      pairCond.set(k, (pairCond.get(k) ?? true) && c.cond);
    }
  }
  for (const c of ctrlCands) {
    const sb = baseIdOf(c.src);
    const tb = baseIdOf(c.dst);
    if (!nonConcretePairs(c.src, c.dst)) continue;
    if (idSet.has(sb) && idSet.has(tb)) {
      depsMap.get(tb)?.add(sb);
      const k = `${sb}\u0000${tb}`;
      pairCond.set(k, (pairCond.get(k) ?? true) && c.cond);
    }
  }

  // Kahn topological sort on base graph (used for local order/levels preview).
  const remaining = new Map<string, number>();
  const children = new Map<string, string[]>();
  for (const id of nodeIds) children.set(id, []);
  for (const [id, ds] of depsMap) {
    remaining.set(id, ds.size);
    for (const d of ds) children.get(d)?.push(id);
  }
  let wave = nodeIds.filter(id => remaining.get(id) === 0).sort();
  const order: string[] = [];
  const levels: string[][] = [];
  while (wave.length) {
    levels.push(wave);
    const next: string[] = [];
    for (const id of wave) {
      order.push(id);
      for (const child of children.get(id) ?? []) {
        remaining.set(child, (remaining.get(child) ?? 0) - 1);
        if (remaining.get(child) === 0) next.push(child);
      }
    }
    wave = next.sort();
  }

  if (order.length !== nodeIds.length) {
    // Find a concrete cycle via DFS for localization.
    const cyclePath = findCycle(nodeIds, depsMap);
    push(diag("DEPENDENCY_CYCLE", `依赖展开后存在循环：${cyclePath.join(" -> ") || "cycle"}`, {node: cyclePath[0] ?? null, field: "depends_on"}));
  }

  // Join barrier and selection semantics per node.
  const ancestorsCache = new Map<string, Set<string>>();
  function ancestorsOf(id: string): Set<string> {
    if (ancestorsCache.has(id)) return ancestorsCache.get(id)!;
    const seen = new Set<string>();
    const stack = [...(depsMap.get(id) ?? [])];
    while (stack.length) {
      const cur = stack.pop()!;
      if (seen.has(cur)) continue;
      seen.add(cur);
      stack.push(...(depsMap.get(cur) ?? []));
    }
    ancestorsCache.set(id, seen);
    return seen;
  }

  for (const [nid, info] of baseNodes) {
    const parents = Array.from(depsMap.get(nid) ?? []).sort();
    const condParents = parents.filter(p => pairCond.get(`${p}\u0000${nid}`) === true);
    if (info.join === SUCCESS_OR_EXPLICIT_POLICY_SKIP && condParents.length === 0) {
      push(diag("BARRIER_NO_CONDITIONAL_PARENT", "success_or_explicit_policy_skip 汇合要求至少一条 dependency 标记 conditional: true", {node: nid, field: "join"}));
    }
    for (const cp of condParents) {
      if (info.join === "all_success") {
        push(diag("JOIN_MODE_MISMATCH", `条件依赖父项 ${cp} 允许策略跳过，但节点 join 为 all_success；请使用 success_or_explicit_policy_skip`, {node: nid, field: "join"}));
      }
      const cpInfo = baseNodes.get(baseIdOf(cp));
      if (info.kind === "selection" && cpInfo?.kind === "human") {
        push(diag("PREMATURE_SELECTION", `selection 不能策略跳过人工审核节点 ${cp}`, {node: nid, field: "join"}));
      }
    }

    if (info.kind === "selection") {
      let hasProtoInput = false;
      for (const [pn, meta] of Object.entries(info.inPorts)) {
        const pts = portTypesOf(meta.port);
        if (pts.some(t => t === "EvaluationProtocol" || t === "ProtocolDigest")) {
          if (dataCands.some(c => baseIdOf(c.tNode) === nid && c.tPort === pn)) hasProtoInput = true;
        }
      }
      const nodePd = info.raw.protocol_digest ?? (isObj(info.raw.protocol) ? info.raw.protocol.protocol_digest : undefined);
      const tplPd = isObj(t.protocol) ? t.protocol.protocol_digest : undefined;
      if (!hasProtoInput && !isHex64(nodePd) && !isHex64(tplPd)) {
        push(diag("PREMATURE_SELECTION", "selection 需要绑定 protocol_digest 或 EvaluationProtocol/ProtocolDigest 输入", {node: nid, field: "protocol"}));
      }
      if (!parents.length) {
        push(diag("PREMATURE_SELECTION", "selection 没有任何上游候选/评测依赖", {node: nid, field: "depends_on"}));
      }
      const cands = info.raw.candidates;
      if (cands !== undefined && cands !== null) {
        if (!Array.isArray(cands) || !cands.every(c => typeof c === "string")) {
          push(diag("PREMATURE_SELECTION", "selection candidates 必须是节点 ID 列表", {node: nid, field: "candidates"}));
        } else {
          const anc = ancestorsOf(nid);
          const missing = (cands as string[]).filter(c => !baseNodes.has(c) || !anc.has(c));
          if (missing.length) {
            push(diag("PREMATURE_SELECTION", `selection candidates 未包含在上游依赖闭包中：${missing.join(",")}`, {node: nid, field: "candidates"}));
          }
        }
      }
    }
  }

  const finalDiags = dedupe(diags);
  const errors = finalDiags.filter(d => d.severity === "error");
  const warnings = finalDiags.filter(d => d.severity === "warning");
  const valid = errors.length === 0;
  return {
    valid,
    diagnostics: finalDiags,
    errors,
    warnings,
    dag: null,
    order: valid ? order : [],
    levels: valid ? levels : [],
    template_digest: null,
    template_ref: null,
    dag_digest: null,
    graph_digest: null,
    source: "local",
  };
}

function findCycle(ids: string[], deps: Map<string, Set<string>>): string[] {
  const state = new Map<string, number>();
  const stack: string[] = [];
  function dfs(u: string): string[] | null {
    state.set(u, 1);
    stack.push(u);
    for (const v of Array.from(deps.get(u) ?? []).sort()) {
      if (state.get(v) === 1) {
        const idx = stack.indexOf(v);
        return [...stack.slice(idx), v];
      }
      if (!state.get(v)) {
        const r = dfs(v);
        if (r) return r;
      }
    }
    stack.pop();
    state.set(u, 2);
    return null;
  }
  for (const id of ids) {
    if (!state.get(id)) {
      const r = dfs(id);
      if (r) return r;
    }
  }
  return [];
}

// ---------------------------------------------------------------------------
// Method / Preset / Evaluation local checks (server schema also runs pre-save)
// ---------------------------------------------------------------------------

export function validateMethodLocal(proposal: Dict, projectId: string): Diagnostic[] {
  const out: Diagnostic[] = [];
  if (!proposal.project_id && !projectId) out.push(diag("INVALID_PROJECT_ID", "缺少项目 ID", {field: "project_id"}));
  const mid = proposal.method_id;
  if (typeof mid !== "string" || !ID_RE.test(mid)) out.push(diag("INVALID_IDENTIFIER", "method_id 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}", {field: "method_id"}));
  if (proposal.catalog_method_id !== undefined && proposal.catalog_method_id !== null && typeof proposal.catalog_method_id !== "string") {
    out.push(diag("INVALID_FIELD", "catalog_method_id 必须是字符串或 null", {field: "catalog_method_id"}));
  }
  if (!isObj(proposal.parameters)) out.push(diag("INVALID_FIELD", "parameters 必须是 JSON 对象", {field: "parameters"}));
  else {
    for (const [k, v] of Object.entries(proposal.parameters)) {
      if (typeof v === "number" && !Number.isFinite(v)) out.push(diag("INVALID_NUMBER", `参数 ${k} 不能为非有限数值`, {field: `parameters.${k}`}));
      if (["execute", "autostart", "runnable", "training_authorized", "command", "shell"].includes(k)) {
        out.push(diag("FORBIDDEN_AUTHORITY_KEY", `参数名 ${k} 属于禁止的执行权限字段`, {field: `parameters.${k}`}));
      }
    }
  }
  return out;
}

export function validatePresetLocal(proposal: Dict): Diagnostic[] {
  const out: Diagnostic[] = [];
  const pid = proposal.preset_id;
  const mid = proposal.method_id;
  if (typeof pid !== "string" || !ID_RE.test(pid)) out.push(diag("INVALID_IDENTIFIER", "preset_id 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}", {field: "preset_id"}));
  if (typeof mid !== "string" || !ID_RE.test(mid)) out.push(diag("INVALID_IDENTIFIER", "预设的 method_id 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}", {field: "method_id"}));
  if (!isObj(proposal.parameters)) out.push(diag("INVALID_FIELD", "preset parameters 必须是对象", {field: "parameters"}));
  return out;
}

export function validateEvalLocal(proposal: Dict): Diagnostic[] {
  const out: Diagnostic[] = [];
  if (typeof proposal.method_id !== "string" || !ID_RE.test(proposal.method_id)) out.push(diag("INVALID_IDENTIFIER", "评测 method_id 不合法", {field: "method_id"}));
  if (proposal.policy_id !== undefined && (typeof proposal.policy_id !== "string" || !ID_RE.test(proposal.policy_id))) {
    out.push(diag("INVALID_IDENTIFIER", "policy_id 不合法", {field: "policy_id"}));
  }
  if (typeof proposal.role !== "string" || !(EVAL_ROLES as readonly string[]).includes(proposal.role)) {
    out.push(diag("INVALID_EVAL_ROLE", "role 必须是 DEV_SELECTION / INDEPENDENT_EVAL / RETENTION", {field: "role"}));
  }
  const dirs = proposal.directions;
  if (!Array.isArray(dirs) || !dirs.length) out.push(diag("INVALID_FIELD", "directions 必须是非空语言方向列表（不补零）", {field: "directions"}));
  else {
    for (const d of dirs) {
      if (typeof d !== "string" || !/^[a-z]{2,3}-[a-z]{2,3}$/.test(d) || d.split("-")[0] === d.split("-")[1]) {
        out.push(diag("INVALID_DIRECTION", `无效方向代码 ${String(d)}`, {field: "directions"}));
      }
    }
  }
  if (Array.isArray(proposal.metrics) && proposal.metrics.length === 0) out.push(diag("INVALID_FIELD", "至少声明一个评测指标", {field: "metrics"}));
  if (isObj(proposal.fallback) && (proposal.fallback.auto_promote === true || proposal.fallback.auto_adopt === true)) {
    out.push(diag("AUTO_PROMOTION_FORBIDDEN", "禁止自动晋级", {field: "fallback"}));
  }
  return out;
}
