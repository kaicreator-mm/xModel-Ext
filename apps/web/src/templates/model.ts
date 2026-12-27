/**
 * Pure draft/proposal/graph model helpers for R6 05B template designer.
 *
 * Chat (`DraftRevision.proposal`) and host-sidebar forms share one `proposal`
 * object per tab. Saved entities (`TemplateRevision`, `MethodRevision`,
 * `EvalMethod`+`SelectionPolicy`, `Preset`) are derived from that shared proposal.
 * No network, no fabricated digests: authoritative digests/refs always come from
 * server responses or saved records.
 */
import type {DeRow, DeTask} from "../elements/index.tsx";
import {
  ALL_SUCCESS, CAPABILITY_CATALOG, DECODING_DEFAULTS, DEFAULT_EXECUTION, DIMENSIONS, DIMENSION_LABELS,
  FALLBACK_DEFAULTS, FIELD_DIMENSION, METRIC_CATALOG, PORT_TYPES, SUCCESS_OR_EXPLICIT_POLICY_SKIP, VIEWS,
  normalizePortSpec, portsCompatible, portTypesOf, type PortSpec,
} from "./catalog.ts";
import {
  CHAT_FORBIDDEN_KEYS, ID_RE, TEMPLATE_SCHEMA, TEMPLATE_SCHEMA_VERSION,
  cloneJson, isFiniteNumber, isHex64, isObj, refFromRecord,
  type DesignerTab, type Dict, type EntityRef,
} from "./types.ts";

export type EdgeDraft = {source: string; target: string; conditional: boolean};

export const NODE_ALLOWED_KEYS = new Set([
  "id", "kind", "capability", "title", "scope", "inputs", "input_ports", "output_ports",
  "parameters", "depends_on", "condition", "join", "matrix", "retry", "method",
  "method_ref", "preset", "preset_ref", "protocol", "protocol_digest", "human", "handoff",
  "candidates", "min_candidates", "conditional", "allow_policy_skip", "auto_execute",
  "adoption_policy", "metadata",
]);

export function shortHash(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < text.length; i += 1) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 16777619) >>> 0;
    h2 = Math.imul(h2 + c, 2246822519) >>> 0;
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0").slice(0, 4);
}

/** Produce a valid ChatStore session id ([A-Za-z][A-Za-z0-9_-]{0,63}). */
export function sanitizeSessionId(raw: string, fallback = "session"): string {
  const cleaned = (raw || "").trim().replace(/[^A-Za-z0-9_-]/g, "_").replace(/_+/g, "_");
  const prefixed = /^[A-Za-z]/.test(cleaned) ? cleaned : `${fallback}_${cleaned}`;
  const out = prefixed.length <= 64 ? prefixed : prefixed.slice(0, 51) + "_" + shortHash(raw).slice(0, 12);
  return out.slice(0, 64);
}

export function sanitizeEntityId(raw: string, fallback = "item"): string {
  const cleaned = (raw || "").trim().replace(/[^A-Za-z0-9_-]/g, "-").replace(/-+/g, "-").replace(/^[^A-Za-z]+/, "");
  const base = cleaned || fallback;
  const out = base.length <= 64 ? base : base.slice(0, 51) + "-" + shortHash(raw).slice(0, 12);
  return out;
}

export function defaultSessionForTab(tab: DesignerTab): string {
  switch (tab) {
    case "template": return "template-designer";
    case "method": return "method-designer";
    case "evaluation": return "eval-designer";
    case "preset": return "preset-designer";
  }
}

export function sessionForEntity(tab: DesignerTab, entityId: string): string {
  const prefix = tab === "template" ? "tpl" : tab === "method" ? "mth" : tab === "evaluation" ? "evl" : "pst";
  return sanitizeSessionId(`${prefix}_${sanitizeEntityId(entityId, "draft")}`, prefix);
}

// ---------------------------------------------------------------------------
// Endpoint & port helpers
// ---------------------------------------------------------------------------

export function canonEndpointRef(raw: string): string {
  let s = raw.trim();
  if (s.startsWith("stage.")) s = s.slice("stage.".length);
  if (s.startsWith("slot.")) s = "input." + s.slice("slot.".length);
  return s;
}

export type ParsedEndpoint = {
  raw: string;
  isSlot: boolean;
  slot: string | null;
  node: string | null;
  port: string | null;
};

const PORT_NAME_RE = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;

export function parseEndpoint(raw: unknown): ParsedEndpoint | null {
  if (typeof raw !== "string" || !raw.trim()) return null;
  const s = canonEndpointRef(raw);
  if (s.startsWith("input.")) {
    const slot = s.slice("input.".length);
    return {raw: s, isSlot: true, slot: slot || null, node: null, port: null};
  }
  const dot = s.lastIndexOf(".");
  if (dot > 0) {
    const node = s.slice(0, dot);
    const port = s.slice(dot + 1);
    if (PORT_NAME_RE.test(port) && node.length > 0) {
      return {raw: s, isSlot: false, slot: null, node, port};
    }
  }
  return {raw: s, isSlot: false, slot: null, node: s, port: null};
}

export function edgeKey(source: string, target: string): string {
  return `${source}->${target}`;
}

export function portSpecPlain(spec: PortSpec | null | undefined): Dict | null {
  if (!spec) return null;
  const out: Dict = {type: Array.isArray(spec.type) ? [...spec.type] : spec.type};
  if (spec.role !== undefined) out.role = spec.role;
  if (spec.view !== undefined) out.view = spec.view;
  return out;
}

export function slotPortSpec(slot: unknown): PortSpec | null {
  if (!isObj(slot)) return null;
  if (slot.port !== undefined) return normalizePortSpec(slot.port);
  if (slot.type !== undefined) return normalizePortSpec({type: slot.type, ...(slot.role !== undefined ? {role: slot.role} : {}), ...(slot.view !== undefined ? {view: slot.view} : {})});
  return null;
}

/** Resolved input ports (spec, required, multiple) for a template node dict. */
export function inputPortsForNode(node: Dict, capabilities: Record<string, {inputs: Record<string, PortSpec>}> = CAPABILITY_CATALOG): Record<string, {port: PortSpec | null; required: boolean; multiple: boolean}> {
  const out: Record<string, {port: PortSpec | null; required: boolean; multiple: boolean}> = {};
  const cap = typeof node.capability === "string" ? capabilities[node.capability] : undefined;
  if (cap) {
    for (const [pn, ps] of Object.entries(cap.inputs)) out[pn] = {port: ps, required: true, multiple: false};
  }
  const rawIp = isObj(node.input_ports) ? node.input_ports : {};
  for (const [pn, pspec] of Object.entries(rawIp)) {
    const port = normalizePortSpec(pspec);
    const req = isObj(pspec) && typeof pspec.required === "boolean" ? pspec.required : true;
    const mult = isObj(pspec) && typeof pspec.multiple === "boolean" ? pspec.multiple : false;
    out[pn] = {port, required: req, multiple: mult};
  }
  const knownCap = !!cap;
  if (Object.keys(out).length === 0 && (!knownCap || !node.capability) && isObj(node.inputs)) {
    for (const pn of Object.keys(node.inputs)) {
      if (PORT_NAME_RE.test(pn)) out[pn] = {port: null, required: true, multiple: false};
    }
  }
  return out;
}

export function outputPortsForNode(node: Dict, capabilities: Record<string, {outputs: Record<string, PortSpec>}> = CAPABILITY_CATALOG): Record<string, PortSpec> {
  const out: Record<string, PortSpec> = {};
  const cap = typeof node.capability === "string" ? capabilities[node.capability] : undefined;
  if (cap) Object.assign(out, cap.outputs);
  const rawOp = isObj(node.output_ports) ? node.output_ports : {};
  for (const [pn, pspec] of Object.entries(rawOp)) {
    const parsed = normalizePortSpec(pspec);
    if (parsed) out[pn] = parsed;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Default proposals
// ---------------------------------------------------------------------------

export function defaultTemplateProposal(_projectId = "default", templateId = "starter-template"): Dict {
  return {
    template_id: sanitizeEntityId(templateId, "starter-template"),
    revision: 1,
    title: "起始评测模板",
    status: "TEMPLATE_DRAFT",
    slots: [
      {name: "student", port: {type: "ModelRef", role: "student"}, required: true},
      {name: "dev", port: {type: "DatasetManifest", role: "DEV_SELECTION", view: "DEV_SELECTION_EVAL_ONLY"}, required: true},
      {name: "protocol", port: {type: "EvaluationProtocol"}, required: true},
    ],
    parameters: {
      max_new_tokens: {type: "integer", default: 8, minimum: 1, maximum: 64},
    },
    conditions: {},
    nodes: [
      {
        id: "baseline", kind: "capability", capability: "evaluation.generate_score", title: "基线打分",
        parameters: {max_new_tokens: "param.max_new_tokens"}, join: ALL_SUCCESS,
      },
    ],
    edges: [
      {source: "input.student", target: "baseline.model", conditional: false},
      {source: "input.dev", target: "baseline.data", conditional: false},
      {source: "input.protocol", target: "baseline.protocol", conditional: false},
    ],
    protocol: null,
    eval_method: null,
    selection_policy: null,
    notes: [],
    metadata: {},
  };
}

export function defaultMethodProposal(_projectId = "default", catalogMethodId = "lora_sft"): Dict {
  return {
    proposal_type: "method",
    method_id: catalogMethodId,
    catalog_method_id: catalogMethodId,
    title: `${catalogMethodId} 训练方式`,
    parameters: {},
    sources: [{kind: "catalog", locator: `method_pool:${catalogMethodId}`, title: catalogMethodId}],
    field_sources: {},
    execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
  };
}

export function defaultPresetProposal(_projectId = "default", methodId = "lora_sft", presetId = "custom-preset"): Dict {
  return {
    proposal_type: "preset",
    preset_id: presetId,
    method_id: methodId,
    title: `${presetId} 预设`,
    parameters: {rank: 8, learning_rate: 0.0001, max_steps: 100, seed: 0},
    method_revision: null,
    method_digest: null,
    sources: [],
    execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
  };
}

export function defaultEvalProposal(_projectId = "default", methodId = "custom-eval"): Dict {
  return {
    proposal_type: "eval_method",
    method_id: methodId,
    policy_id: "selection-policy",
    title: "自定义评测方式",
    role: "DEV_SELECTION",
    metrics: ["chrfpp"],
    references: {},
    decoding: {max_new_tokens: 128, do_sample: false, num_beams: 1, batch_size: 1, repetition_penalty: 1.0, length_penalty: 1.0},
    domains: ["*"],
    directions: ["zh-my", "my-zh"],
    hard_constraints: [],
    ranking: {mode: "LEXICOGRAPHIC", criteria: ["chrfpp"]},
    fallback: {...FALLBACK_DEFAULTS},
    sources: [],
    field_sources: {},
    execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
  };
}

export function defaultProposal(tab: DesignerTab, projectId = "default"): Dict {
  switch (tab) {
    case "template": return defaultTemplateProposal(projectId);
    case "method": return defaultMethodProposal(projectId);
    case "evaluation": return defaultEvalProposal(projectId);
    case "preset": return defaultPresetProposal(projectId);
  }
}

// ---------------------------------------------------------------------------
// Template normalization: consolidate inputs/depends_on/edges -> canonical edges
// ---------------------------------------------------------------------------

function normalizeSlotInput(raw: unknown, defaultName?: string): Dict {
  if (!isObj(raw)) return {name: defaultName ?? "", invalid: cloneJsonSafe(raw)} as Dict;
  const d: Dict = cloneJson(raw);
  if (d.name === undefined && defaultName !== undefined) d.name = defaultName;
  const port = slotPortSpec(d);
  if (port) {
    const cleanPort: Dict = {type: port.type};
    if (port.role !== undefined && port.role !== null && port.role !== "") cleanPort.role = port.role;
    if (port.view !== undefined && port.view !== null && port.view !== "") cleanPort.view = port.view;
    d.port = cleanPort;
    delete d.type;
    delete d.role;
    delete d.view;
  }
  d.required = typeof d.required === "boolean" ? d.required : true;
  if (typeof d.label !== "string") delete d.label;
  return d;
}

function cloneJsonSafe(value: unknown): unknown {
  if (value === undefined || typeof value === "function" || typeof value === "symbol") return null;
  if (typeof value === "number" && !Number.isFinite(value)) return String(value);
  return cloneJson(value);
}

function normalizeNodeForProposal(raw: unknown): Dict | null {
  if (!isObj(raw)) return null;
  const out: Dict = {};
  for (const [k, v] of Object.entries(raw)) {
    if (k === "inputs" || k === "depends_on" || k === "outputs" || k === "method_ref" || k === "preset_ref") continue;
    out[k] = cloneJsonSafe(v);
  }
  if (raw.method === undefined && raw.method_ref !== undefined) out.method = cloneJsonSafe(raw.method_ref);
  else if (raw.method !== undefined) out.method = cloneJsonSafe(raw.method);
  if (raw.preset === undefined && raw.preset_ref !== undefined) out.preset = cloneJsonSafe(raw.preset_ref);
  else if (raw.preset !== undefined) out.preset = cloneJsonSafe(raw.preset);
  if (raw.output_ports === undefined && raw.outputs !== undefined) {
    const ro = raw.outputs;
    if (isObj(ro)) {
      out.output_ports = Object.fromEntries(Object.entries(ro).map(([pk, pv]) => [pk, typeof pv === "string" ? {type: pv} : cloneJsonSafe(pv)]));
    }
  }
  out.id = typeof raw.id === "string" ? raw.id : raw.id;
  out.kind = typeof raw.kind === "string" && raw.kind ? raw.kind : "capability";
  out.join = typeof raw.join === "string" && raw.join ? raw.join : ALL_SUCCESS;
  if (isObj(raw.parameters)) out.parameters = cloneJson(raw.parameters);
  else if (raw.parameters === undefined) out.parameters = {};
  return out;
}

function bindingToEdgeParts(item: unknown): {ref: string; conditional: boolean | null} | null {
  if (typeof item === "string") {
    const ref = canonEndpointRef(item);
    return ref ? {ref, conditional: null} : null;
  }
  if (isObj(item)) {
    if (typeof item.ref === "string") {
      return {
        ref: canonEndpointRef(item.ref),
        conditional: typeof item.conditional === "boolean" ? item.conditional : null,
      };
    }
    if (item.matrix === undefined && typeof item.node === "string") {
      return {
        ref: item.port !== undefined ? `${item.node}.${String(item.port)}` : item.node,
        conditional: typeof item.conditional === "boolean" ? item.conditional : null,
      };
    }
    if (typeof item.slot === "string" || typeof item.input === "string") {
      return {ref: `input.${String(item.slot ?? item.input)}`, conditional: typeof item.conditional === "boolean" ? item.conditional : null};
    }
  }
  return null;
}

export function normalizeTemplateProposal(input: unknown, fallback?: Dict): Dict {
  const src = isObj(input) ? (isObj(input.template) ? input.template as Dict : input) : {};
  const base: Dict = fallback ? cloneJson(fallback) : defaultTemplateProposal("default");
  const tidRaw = src.template_id ?? src.id ?? base.template_id;
  const templateId = typeof tidRaw === "string" && tidRaw.trim() ? tidRaw.trim() : String(base.template_id);

  const rawSlots = src.slots !== undefined ? src.slots
    : isObj(src.inputs) && src.nodes === undefined ? src.inputs : (src.slots ?? base.slots);
  let slots: Dict[] = [];
  if (Array.isArray(rawSlots)) slots = rawSlots.map(item => normalizeSlotInput(item));
  else if (isObj(rawSlots)) slots = Object.entries(rawSlots).map(([k, v]) => normalizeSlotInput(v, k));
  else if (rawSlots !== undefined) slots = [rawSlots as Dict];
  slots.sort((a, b) => String(a.name ?? "").localeCompare(String(b.name ?? "")));

  const rawNodes = Array.isArray(src.nodes) ? src.nodes : (Array.isArray(base.nodes) ? base.nodes : []);
  const nodeDicts = new Map<string, Dict>();
  const nodes: Dict[] = [];
  const extraEdges: Array<{source: string; target: string; conditional: boolean}> = [];
  const rawEdgeSource = Array.isArray(src.edges) ? src.edges : (src.nodes === undefined && Array.isArray(base.edges) ? base.edges : []);

  for (const rawEdge of rawEdgeSource) {
    if (isObj(rawEdge)) {
      const s = rawEdge.source ?? rawEdge.from;
      const t = rawEdge.target ?? rawEdge.to;
      if (typeof s === "string" && typeof t === "string" && s.trim() && t.trim()) {
        const c = rawEdge.conditional ?? rawEdge.allow_policy_skip ?? false;
        extraEdges.push({source: canonEndpointRef(s), target: canonEndpointRef(t), conditional: c === true});
      } else {
        // Preserve malformed edge in synthetic leftover via non-array marker handled in diagnostics.
        extraEdges.push({source: typeof s === "string" ? s : "", target: typeof t === "string" ? t : "", conditional: false});
      }
    }
  }

  const leftoverInputs: Record<string, Dict> = {};
  for (const rn of rawNodes) {
    const node = normalizeNodeForProposal(rn);
    if (!node) {
      nodes.push({id: "", kind: "capability", invalid: cloneJsonSafe(rn)} as Dict);
      continue;
    }
    const nid = String(node.id ?? "");
    const inPorts = inputPortsForNode(node);
    const leftoverIn: Dict = {};
    if (isObj(rn.inputs)) {
      for (const [pn, val] of Object.entries(rn.inputs as Dict)) {
        const items = Array.isArray(val) ? val : [val];
        const req = inPorts[pn] ? inPorts[pn].required : true;
        let allOk = true;
        for (const it of items) {
          const parsed = bindingToEdgeParts(it);
          if (!parsed || !parsed.ref || !nid || !PORT_NAME_RE.test(pn)) {
            allOk = false;
            continue;
          }
          const c = parsed.conditional !== null ? parsed.conditional : !req;
          extraEdges.push({source: parsed.ref, target: `${nid}.${pn}`, conditional: c});
        }
        if (!allOk) leftoverIn[pn] = cloneJsonSafe(val) as Dict;
      }
    } else if (rn.inputs !== undefined && rn.inputs !== null) {
      node.inputs = cloneJsonSafe(rn.inputs) as Dict;
    }
    node.inputs = leftoverIn;

    const leftoverDeps: unknown[] = [];
    const deps = rn.depends_on;
    if (Array.isArray(deps)) {
      for (const d of deps) {
        if (typeof d === "string" && ID_RE.test(d) && nid) {
          extraEdges.push({source: d, target: nid, conditional: false});
        } else if (isObj(d) && typeof d.node === "string" && ID_RE.test(d.node) && d.matrix === undefined && d.input === undefined && d.port === undefined && nid) {
          extraEdges.push({
            source: d.node, target: nid,
            conditional: (typeof d.conditional === "boolean" ? d.conditional : (d.allow_policy_skip === true)),
          });
        } else {
          leftoverDeps.push(cloneJsonSafe(d));
        }
      }
    } else if (deps !== undefined && deps !== null) {
      leftoverDeps.push(cloneJsonSafe(deps));
    }
    node.depends_on = leftoverDeps;

    if (nid) {
      if (nodeDicts.has(nid)) {
        // Duplicate id kept in list so compiler/local validator flags DUPLICATE_NODE_ID.
        nodes.push(node);
      } else {
        nodeDicts.set(nid, node);
        nodes.push(node);
      }
    } else {
      nodes.push(node);
    }
  }

  // Dedupe by (source, target) combining conditional flags with AND (matches compiler pair_conds).
  const merged = new Map<string, {source: string; target: string; conditional: boolean}>();
  for (const e of extraEdges) {
    const key = `${e.source}\u0000${e.target}`;
    const prev = merged.get(key);
    if (prev) prev.conditional = prev.conditional && e.conditional;
    else merged.set(key, {source: e.source, target: e.target, conditional: e.conditional});
  }
  const edges = Array.from(merged.values()).sort((a, b) => a.source.localeCompare(b.source) || a.target.localeCompare(b.target));

  const params = src.parameters !== undefined ? src.parameters : (src.nodes === undefined && base.parameters !== undefined ? base.parameters : (src.parameters ?? base.parameters));
  const conds = src.conditions !== undefined ? src.conditions : (src.conditions ?? base.conditions);
  const metadataIn = isObj(src.metadata) ? cloneJson(src.metadata) : (isObj(base.metadata) ? cloneJson(base.metadata) : {});
  // Never carry computed/authority fields in metadata from to_dict() round trips.
  const notes = Array.isArray(src.notes) ? src.notes.filter((x): x is string => typeof x === "string")
    : (Array.isArray(base.notes) ? (base.notes as unknown[]).filter((x): x is string => typeof x === "string") : []);

  const protocol = src.protocol !== undefined ? cloneJsonSafe(src.protocol) : (base.protocol ?? null);
  const evalMethod = src.eval_method !== undefined ? cloneJsonSafe(src.eval_method) : (base.eval_method ?? null);
  const selectionPolicy = src.selection_policy !== undefined ? cloneJsonSafe(src.selection_policy) : (base.selection_policy ?? null);
  const parent = src.parent !== undefined ? cloneJsonSafe(src.parent) : null;

  return {
    template_id: templateId,
    revision: typeof src.revision === "number" ? src.revision : 1,
    title: typeof src.title === "string" ? src.title : (typeof base.title === "string" ? base.title : templateId),
    status: typeof src.status === "string" && src.status ? src.status : "TEMPLATE_DRAFT",
    parent,
    slots,
    parameters: isObj(params) ? cloneJson(params) : (params === undefined ? {} : cloneJsonSafe(params)),
    conditions: isObj(conds) ? cloneJson(conds) : (conds === undefined ? {} : cloneJsonSafe(conds)),
    nodes,
    edges,
    protocol,
    eval_method: evalMethod,
    selection_policy: selectionPolicy,
    notes,
    metadata: metadataIn,
  };
}

/** Build exact TemplateRevision input dict (no Chat-only keys, no computed digest/ref). */
export function buildTemplatePayload(
  proposal: Dict,
  opts: {projectId: string; revision?: number; parent?: EntityRef | Dict | null; status?: string},
): Dict {
  const norm = normalizeTemplateProposal(proposal);
  const normNodeList = Array.isArray(norm.nodes) ? norm.nodes : [];
  const nodes = normNodeList.map((n: unknown): Dict => {
    if (!isObj(n)) return cloneJsonSafe(n) as Dict;
    const out: Dict = {};
    for (const [k, v] of Object.entries(n)) {
      if (k === "invalid" || k === "digest" || k === "ref") continue;
      if (v !== undefined) out[k] = cloneJsonSafe(v);
    }
    return out;
  });
  const parent = opts.parent !== undefined ? opts.parent : (norm.parent ?? null);
  return {
    schema: TEMPLATE_SCHEMA,
    schema_version: TEMPLATE_SCHEMA_VERSION,
    project_id: opts.projectId,
    template_id: norm.template_id,
    revision: opts.revision ?? norm.revision ?? 1,
    title: norm.title ?? "",
    parent: parent === null ? null : cloneJsonSafe(parent),
    slots: cloneJsonSafe(norm.slots),
    nodes,
    edges: cloneJsonSafe(norm.edges),
    parameters: cloneJsonSafe(norm.parameters),
    conditions: cloneJsonSafe(norm.conditions),
    protocol: norm.protocol === null ? null : cloneJsonSafe(norm.protocol),
    eval_method: norm.eval_method === null ? null : cloneJsonSafe(norm.eval_method),
    selection_policy: norm.selection_policy === null ? null : cloneJsonSafe(norm.selection_policy),
    execution: {...DEFAULT_EXECUTION},
    status: opts.status ?? (typeof norm.status === "string" && norm.status ? norm.status : "TEMPLATE_DRAFT"),
    notes: Array.isArray(norm.notes) ? [...(norm.notes as string[])] : [],
    metadata: isObj(norm.metadata) ? cloneJson(norm.metadata) : {},
  };
}

// ---------------------------------------------------------------------------
// Sanitization on save (mirrors template_graph.sanitize_template, L2 hygiene rule)
// ---------------------------------------------------------------------------

const SECRET_KEYS = new Set(["api_key", "apikey", "password", "passwd", "secret", "access_token", "refresh_token", "auth_token", "private_key", "credentials", "credential", "authorization", "cookie"]);
const SCRIPT_KEYS = new Set(["command", "shell", "script", "argv", "executable", "subprocess", "exec_cmd"]);
const RUNTIME_KEYS = new Set(["run_id", "run_state", "runtime_status", "attempt_id", "worker_pid", "lease_id", "started_at", "finished_at", "attempt_status"]);
const SAMPLE_KEYS = new Set(["sample_text", "sample_rows", "sample_content"]);
const AUTO_PROMOTE_KEYS = new Set(["auto_promote", "auto_adopt", "auto_replace", "autopromote", "autoapply", "replace_baseline"]);
const AUTHORITY_BOOL_KEYS = new Set(["autostart", "auto_start", "execute", "training_authorized", "runnable"]);
const ABS_PATH_RE = /^(?:[A-Za-z]:[\\/]|\\\\|~\/|\/[A-Za-z_][A-Za-z0-9_.-]*(?:\/|$))/;

function knOf(k: string): string {
  return k.toLowerCase().replace(/-/g, "_");
}

export function sanitizeTemplateForSave(payload: Dict): {template: Dict; removed: string[]; changed: string[]} {
  const removed: string[] = [];
  const changed: string[] = [];

  function clean(v: unknown, path: string, inExecution: boolean): unknown {
    if (Array.isArray(v)) {
      const out: unknown[] = [];
      v.forEach((item, i) => {
        if (typeof item === "string" && ABS_PATH_RE.test(item)) {
          removed.push(`${path}[${i}]`);
          return;
        }
        out.push(clean(item, `${path}[${i}]`, inExecution));
      });
      return out;
    }
    if (isObj(v)) {
      const out: Dict = {};
      for (const [k, val] of Object.entries(v)) {
        const kn = knOf(k);
        const sub = path ? `${path}.${k}` : k;
        if (SECRET_KEYS.has(kn) || SCRIPT_KEYS.has(kn) || RUNTIME_KEYS.has(kn) || SAMPLE_KEYS.has(kn) || AUTO_PROMOTE_KEYS.has(kn)) {
          removed.push(sub);
          continue;
        }
        if (kn === "adoption_policy") {
          if (val !== "HUMAN_DECISION_ONLY") changed.push(sub);
          out[k] = "HUMAN_DECISION_ONLY";
          continue;
        }
        if (AUTHORITY_BOOL_KEYS.has(kn)) {
          if (inExecution && kn === "autostart") {
            out[k] = false;
          } else {
            removed.push(sub);
          }
          continue;
        }
        if (typeof val === "string" && ABS_PATH_RE.test(val)) {
          removed.push(sub);
          continue;
        }
        out[k] = clean(val, sub, inExecution || kn === "execution");
      }
      if (inExecution || ("approval" in v && "autostart" in v)) {
        out.approval = "explicit_run";
        out.autostart = false;
      }
      return out;
    }
    if (typeof v === "number" && !Number.isFinite(v)) return null;
    if (typeof v === "bigint" || typeof v === "function" || typeof v === "symbol") return null;
    return v ?? null;
  }

  const cleaned = clean(payload, "", false) as Dict;
  cleaned.execution = {...DEFAULT_EXECUTION};
  return {template: cleaned, removed: Array.from(new Set(removed)), changed: Array.from(new Set(changed))};
}

/** Remove keys forbidden by ChatStore recursively + template execution policy; returns cleaned proposal and stripped paths. */
export function cleanChatProposal(tab: DesignerTab, proposal: Dict): {proposal: Dict; stripped: string[]} {
  const stripped: string[] = [];
  function walk(v: unknown, path: string, root: boolean): unknown {
    if (Array.isArray(v)) return v.map((x, i) => walk(x, `${path}[${i}]`, false));
    if (isObj(v)) {
      const out: Dict = {};
      for (const [k, val] of Object.entries(v)) {
        const kn = knOf(k);
        const sub = path ? `${path}.${k}` : k;
        if (CHAT_FORBIDDEN_KEYS.has(kn) || AUTO_PROMOTE_KEYS.has(kn) ||
            (root && tab === "template" && kn === "execution") ||
            (root && (k === "digest" || k === "ref" || k === "support_level"))) {
          stripped.push(sub);
          continue;
        }
        out[k] = walk(val, sub, false);
      }
      return out;
    }
    if (typeof v === "number" && !Number.isFinite(v)) return null;
    if (v === undefined || typeof v === "function" || typeof v === "symbol") return null;
    return v;
  }
  const cleaned = walk(proposal, "", true) as Dict;
  return {proposal: cleaned, stripped: Array.from(new Set(stripped))};
}

// ---------------------------------------------------------------------------
// Method / Preset / Evaluation proposal <-> clean contract payload builders
// ---------------------------------------------------------------------------

function sourcesOrDefault(raw: unknown, fallbackLocator: string, title: string, kind = "manual"): Dict[] {
  if (Array.isArray(raw) && raw.length) return raw.filter(isObj).map(s => cloneJson(s));
  return [{kind, locator: fallbackLocator, title}];
}

export function proposalFromMethod(record: Dict): Dict {
  const methodId = String(record.method_id ?? record.id ?? "custom-method");
  const allParams = isObj(record.parameters) ? record.parameters : {};
  const explicitNames: string[] = Array.isArray(record.explicit_parameters)
    ? record.explicit_parameters.filter((x): x is string => typeof x === "string")
    : [];
  let params: Dict = {};
  if (explicitNames.length) {
    for (const k of explicitNames) if (k in allParams) params[k] = cloneJsonSafe(allParams[k]);
  } else if (isObj(record.dimensions)) {
    for (const mapping of Object.values(record.dimensions)) {
      if (isObj(mapping)) for (const [k, v] of Object.entries(mapping)) params[k] = cloneJsonSafe(v);
    }
  } else {
    params = cloneJson(allParams);
  }
  return {
    proposal_type: "method",
    method_id: methodId,
    catalog_method_id: typeof record.catalog_method_id === "string" ? record.catalog_method_id : null,
    title: typeof record.title === "string" && record.title ? record.title : methodId,
    parameters: params,
    sources: sourcesOrDefault(record.sources, `method:${methodId}`, methodId),
    field_sources: isObj(record.field_sources) ? cloneJson(record.field_sources) : {},
    ...(isObj(record.imported_from) ? {imported_from: cloneJson(record.imported_from)} : {}),
    execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
  };
}

export function buildMethodRevisionPayload(
  proposal: Dict,
  opts: {projectId: string; revision?: number; parentDigest?: string | null},
): Dict {
  const methodId = typeof proposal.method_id === "string" && proposal.method_id.trim() ? proposal.method_id.trim() : "custom-method";
  const params = isObj(proposal.parameters) ? proposal.parameters : {};
  const dims: Dict = {};
  for (const d of DIMENSIONS) dims[d] = {};
  const explicit: string[] = [];
  for (const [k, v] of Object.entries(params)) {
    const dim = FIELD_DIMENSION[k] ?? "optimization";
    if (!isObj(dims[dim])) dims[dim] = {};
    (dims[dim] as Dict)[k] = cloneJsonSafe(v);
    explicit.push(k);
  }
  const catId = typeof proposal.catalog_method_id === "string" && proposal.catalog_method_id.trim()
    ? proposal.catalog_method_id.trim() : null;
  const title = typeof proposal.title === "string" && proposal.title.trim() ? proposal.title.trim() : methodId;
  const parentDigest = opts.parentDigest !== undefined
    ? opts.parentDigest
    : (typeof proposal.parent_digest === "string" ? proposal.parent_digest : null);
  const out: Dict = {
    project_id: opts.projectId,
    method_id: methodId,
    revision: opts.revision ?? (typeof proposal.revision === "number" ? proposal.revision : 1),
    title,
    dimensions: dims,
    explicit_parameters: explicit.sort(),
    sources: sourcesOrDefault(proposal.sources, `method:${methodId}`, title),
    catalog_method_id: catId,
    parent_digest: parentDigest,
    field_sources: isObj(proposal.field_sources) ? cloneJson(proposal.field_sources) : {},
  };
  if (isObj(proposal.origin)) out.origin = cloneJson(proposal.origin);
  if (isObj(proposal.imported_from)) out.imported_from = cloneJson(proposal.imported_from);
  return out;
}

export function proposalFromPreset(record: Dict): Dict {
  const pid = String(record.preset_id ?? record.id ?? "custom-preset");
  return {
    proposal_type: "preset",
    preset_id: pid,
    method_id: typeof record.method_id === "string" ? record.method_id : "lora_sft",
    title: typeof record.title === "string" && record.title ? record.title : pid,
    parameters: isObj(record.parameters) ? cloneJson(record.parameters) : {},
    method_revision: typeof record.method_revision === "number" ? record.method_revision : null,
    method_digest: isHex64(record.method_digest) ? record.method_digest : null,
    sources: Array.isArray(record.sources) ? record.sources.filter(isObj).map(s => cloneJson(s)) : [],
    ...(isObj(record.imported_from) ? {imported_from: cloneJson(record.imported_from)} : {}),
    execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
  };
}

export function buildPresetPayload(
  proposal: Dict,
  opts: {projectId: string; revision?: number; methodRevision?: number | null; methodDigest?: string | null},
): Dict {
  const pid = typeof proposal.preset_id === "string" && proposal.preset_id.trim() ? proposal.preset_id.trim() : "custom-preset";
  const mid = typeof proposal.method_id === "string" && proposal.method_id.trim() ? proposal.method_id.trim() : "lora_sft";
  const mr = opts.methodRevision !== undefined ? opts.methodRevision
    : (typeof proposal.method_revision === "number" ? proposal.method_revision : null);
  const md = opts.methodDigest !== undefined ? opts.methodDigest
    : (isHex64(proposal.method_digest) ? proposal.method_digest : null);
  const out: Dict = {
    project_id: opts.projectId,
    preset_id: pid,
    method_id: mid,
    revision: opts.revision ?? (typeof proposal.revision === "number" ? proposal.revision : 1),
    title: typeof proposal.title === "string" && proposal.title.trim() ? proposal.title.trim() : pid,
    parameters: isObj(proposal.parameters) ? cloneJson(proposal.parameters) : {},
    method_revision: mr,
    method_digest: md,
    sources: Array.isArray(proposal.sources) && proposal.sources.length
      ? proposal.sources.filter(isObj).map(s => cloneJson(s))
      : [{kind: "manual", locator: `preset:${pid}`, title: pid}],
  };
  if (isObj(proposal.origin)) out.origin = cloneJson(proposal.origin);
  if (isObj(proposal.imported_from)) out.imported_from = cloneJson(proposal.imported_from);
  return out;
}

const EM_KEYS = [
  "project_id", "method_id", "revision", "title", "role", "metrics", "references", "decoding",
  "domains", "directions", "direction_contract_digest", "views", "sources", "parent_digest",
  "origin", "imported_from", "field_sources",
] as const;
const SP_KEYS = [
  "project_id", "policy_id", "revision", "title", "hard_constraints", "ranking", "fallback",
  "sources", "parent_digest", "origin", "imported_from", "field_sources",
] as const;

/** Canonical flat shared proposal for the evaluation tab (EvalMethod + SelectionPolicy in one proposal). */
export function normalizeEvalProposal(input: unknown, fallback?: Dict): Dict {
  const base = fallback ? cloneJson(fallback) : defaultEvalProposal("default");
  const srcRaw = isObj(input) ? input : {};
  const src: Dict = isObj(srcRaw.proposal) && srcRaw.proposal_type === undefined ? {...srcRaw.proposal, ...Object.fromEntries(Object.entries(srcRaw).filter(([k]) => k !== "proposal"))} : {...srcRaw};
  const nestedPolicy = isObj(src.selection_policy) ? src.selection_policy
    : isObj(src.policy) ? src.policy : {};
  const out: Dict = {...base};

  const pick = (k: string, nestedK?: string): unknown => {
    if (src[k] !== undefined) return src[k];
    if (nestedK && nestedPolicy[nestedK] !== undefined) return nestedPolicy[nestedK];
    return undefined;
  };

  out.method_id = typeof (src.method_id ?? (isObj(src.eval_method) ? src.eval_method.method_id : undefined)) === "string"
    ? String(src.method_id ?? (isObj(src.eval_method) ? src.eval_method.method_id : "")) : base.method_id;
  out.policy_id = typeof (src.policy_id ?? nestedPolicy.policy_id) === "string"
    ? String(src.policy_id ?? nestedPolicy.policy_id) : base.policy_id;
  out.title = typeof src.title === "string" ? src.title : base.title;
  out.role = typeof src.role === "string" ? src.role : base.role;

  const metrics = pick("metrics");
  out.metrics = Array.isArray(metrics) ? cloneJson(metrics) : (isObj(metrics) ? cloneJson(metrics) : base.metrics);
  const refs = pick("references");
  out.references = isObj(refs) ? cloneJson(refs) : cloneJson(base.references ?? {});
  const dec = pick("decoding");
  out.decoding = isObj(dec) ? cloneJson(dec) : cloneJson(base.decoding ?? DECODING_DEFAULTS);
  const domains = pick("domains");
  out.domains = Array.isArray(domains) ? [...domains] : (typeof domains === "string" && domains.trim() ? [domains.trim()] : cloneJson(base.domains));
  const dirs = pick("directions");
  out.directions = Array.isArray(dirs) ? [...dirs] : (typeof dirs === "string" && dirs.trim() ? dirs.split(",").map(s => s.trim()).filter(Boolean) : cloneJson(base.directions));

  const hc = pick("hard_constraints");
  out.hard_constraints = Array.isArray(hc) || isObj(hc) ? cloneJson(hc) : (hc === null ? [] : cloneJson(base.hard_constraints));
  const rk = pick("ranking");
  out.ranking = isObj(rk) || Array.isArray(rk) ? cloneJson(rk) : cloneJson(base.ranking);
  const fb = pick("fallback");
  out.fallback = isObj(fb) ? cloneJson(fb) : cloneJson(base.fallback);

  if (src.direction_contract_digest !== undefined) out.direction_contract_digest = src.direction_contract_digest;
  else if (base.direction_contract_digest !== undefined) out.direction_contract_digest = base.direction_contract_digest;
  if (src.views !== undefined) out.views = cloneJsonSafe(src.views);
  else if (Array.isArray(base.views)) out.views = cloneJson(base.views);

  out.sources = Array.isArray(src.sources) ? src.sources.filter(isObj).map(s => cloneJson(s)) : (Array.isArray(base.sources) ? base.sources : []);
  out.field_sources = isObj(src.field_sources) ? cloneJson(src.field_sources) : (isObj(base.field_sources) ? base.field_sources : {});
  out.proposal_type = "eval_method";
  out.execution_policy = "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION";
  if (isObj(src.imported_from)) out.imported_from = cloneJson(src.imported_from);
  else if (isObj(base.imported_from)) out.imported_from = cloneJson(base.imported_from);
  return out;
}

export function proposalFromProtocolVersion(record: Dict): Dict {
  const em = isObj(record.eval_method) ? record.eval_method : {};
  const sp = isObj(record.selection_policy) ? record.selection_policy : {};
  return normalizeEvalProposal({
    method_id: em.method_id ?? record.id,
    policy_id: sp.policy_id ?? "selection-policy",
    title: record.title ?? em.title ?? "",
    role: em.role ?? record.role ?? "DEV_SELECTION",
    metrics: em.metrics,
    references: em.references,
    decoding: em.decoding,
    domains: em.domains,
    directions: em.directions,
    direction_contract_digest: em.direction_contract_digest,
    views: em.views,
    sources: em.sources ?? sp.sources,
    field_sources: em.field_sources ?? {},
    hard_constraints: sp.hard_constraints ?? [],
    ranking: sp.ranking ?? {mode: "LEXICOGRAPHIC"},
    fallback: sp.fallback ?? {...FALLBACK_DEFAULTS},
  });
}

export function proposalFromEvalMethod(method: Dict, policy?: Dict | null): Dict {
  return normalizeEvalProposal({
    method_id: method.method_id ?? method.id,
    policy_id: policy?.policy_id ?? "selection-policy",
    title: method.title ?? "",
    role: method.role ?? "DEV_SELECTION",
    metrics: method.metrics,
    references: method.references,
    decoding: method.decoding,
    domains: method.domains,
    directions: method.directions,
    direction_contract_digest: method.direction_contract_digest,
    views: method.views,
    sources: method.sources,
    field_sources: method.field_sources,
    hard_constraints: policy?.hard_constraints ?? [],
    ranking: policy?.ranking ?? {mode: "LEXICOGRAPHIC"},
    fallback: policy?.fallback ?? {...FALLBACK_DEFAULTS},
  });
}

export function buildEvalMethodPayload(proposal: Dict, opts: {projectId: string; revision?: number; parentDigest?: string | null}): Dict {
  const norm = normalizeEvalProposal(proposal);
  const mid = String(norm.method_id || "custom-eval");
  const out: Dict = {
    project_id: opts.projectId,
    method_id: mid,
    revision: opts.revision ?? 1,
    title: typeof norm.title === "string" && norm.title ? norm.title : mid,
    role: norm.role || "DEV_SELECTION",
    metrics: norm.metrics,
    references: isObj(norm.references) ? norm.references : {},
    decoding: isObj(norm.decoding) ? norm.decoding : DECODING_DEFAULTS,
    domains: norm.domains,
    directions: norm.directions,
    direction_contract_digest: norm.direction_contract_digest ?? null,
    views: norm.views ?? null,
    sources: Array.isArray(norm.sources) && norm.sources.length ? norm.sources : [{kind: "manual", locator: `eval_method:${mid}`, title: String(norm.title || mid)}],
    parent_digest: opts.parentDigest !== undefined ? opts.parentDigest : (isHex64(norm.parent_digest) ? norm.parent_digest : null),
    field_sources: isObj(norm.field_sources) ? norm.field_sources : {},
  };
  if (isObj(norm.origin)) out.origin = norm.origin;
  if (isObj(norm.imported_from)) out.imported_from = norm.imported_from;
  return out;
}

export function buildSelectionPolicyPayload(proposal: Dict, opts: {projectId: string; revision?: number; parentDigest?: string | null}): Dict {
  const norm = normalizeEvalProposal(proposal);
  const pid = String(norm.policy_id || "selection-policy");
  const out: Dict = {
    project_id: opts.projectId,
    policy_id: pid,
    revision: opts.revision ?? 1,
    title: typeof norm.policy_title === "string" && norm.policy_title ? norm.policy_title : pid,
    hard_constraints: norm.hard_constraints ?? [],
    ranking: norm.ranking ?? {mode: "LEXICOGRAPHIC"},
    fallback: isObj(norm.fallback) ? norm.fallback : {...FALLBACK_DEFAULTS},
    sources: Array.isArray(norm.sources) && norm.sources.length ? norm.sources : [{kind: "manual", locator: `selection_policy:${pid}`, title: pid}],
    parent_digest: opts.parentDigest !== undefined ? opts.parentDigest : null,
    field_sources: {},
  };
  if (isObj(proposal.policy_origin)) out.origin = proposal.policy_origin;
  return out;
}

/** Build DraftRevision-shaped wrapper consumed directly by method_schema / eval_method_schema. */
export function chatDraftEnvelope(projectId: string, intent: string, revision: number, proposal: Dict, refs: Dict[] = []): Dict {
  return {project_id: projectId, session_id: "", intent, revision, proposal: cloneJson(proposal), refs};
}

// ---------------------------------------------------------------------------
// Normalize proposal by tab when adopting Chat drafts / imports
// ---------------------------------------------------------------------------

export function normalizeProposalForTab(tab: DesignerTab, input: unknown, fallback?: Dict): Dict {
  switch (tab) {
    case "template": return normalizeTemplateProposal(input, fallback ?? defaultTemplateProposal());
    case "method": {
      const base = fallback ? cloneJson(fallback) : defaultMethodProposal();
      const src = isObj(input) ? (isObj(input.proposal) && input.proposal_type === undefined ? input.proposal : input) : {};
      const methodId = typeof src.method_id === "string" && src.method_id ? src.method_id
        : typeof src.id === "string" && src.id ? src.id : String(base.method_id);
      const params: Dict = {};
      if (isObj(base.parameters)) Object.assign(params, cloneJson(base.parameters));
      if (isObj(src.parameters)) Object.assign(params, cloneJson(src.parameters));
      if (isObj(src.overrides)) Object.assign(params, cloneJson(src.overrides));
      if (isObj(src.dimensions)) {
        for (const m of Object.values(src.dimensions)) {
          if (isObj(m)) for (const [pk, pv] of Object.entries(m)) params[pk] = cloneJsonSafe(pv);
        }
      }
      // Flat top-level known parameter keys (manual Chat edits).
      for (const k of Object.keys(FIELD_DIMENSION)) {
        if (src[k] !== undefined) params[k] = cloneJsonSafe(src[k]);
      }
      const sources = Array.isArray(src.sources) ? src.sources.filter(isObj) : (Array.isArray(base.sources) ? base.sources : []);
      return {
        proposal_type: "method",
        method_id: methodId,
        catalog_method_id: src.catalog_method_id !== undefined
          ? (typeof src.catalog_method_id === "string" ? src.catalog_method_id : null)
          : (base.catalog_method_id ?? null),
        title: typeof src.title === "string" ? src.title : (base.title ?? methodId),
        parameters: params,
        sources: cloneJson(sources),
        field_sources: isObj(src.field_sources) ? cloneJson(src.field_sources) : (base.field_sources ?? {}),
        ...((src.imported_from !== undefined || base.imported_from !== undefined) ? {imported_from: cloneJsonSafe(src.imported_from ?? base.imported_from)} : {}),
        execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
      };
    }
    case "preset": {
      const base = fallback ? cloneJson(fallback) : defaultPresetProposal();
      const src = isObj(input) ? (isObj(input.proposal) && input.proposal_type === undefined ? input.proposal : input) : {};
      const presetId = typeof src.preset_id === "string" && src.preset_id ? src.preset_id : String(base.preset_id);
      const params: Dict = {};
      if (isObj(base.parameters)) Object.assign(params, cloneJson(base.parameters));
      for (const key of ["parameters", "overrides", "base_overrides"]) {
        if (isObj(src[key])) for (const [pk, pv] of Object.entries(src[key] as Dict)) params[pk] = cloneJsonSafe(pv);
      }
      if (isObj(src.preset) && isObj((src.preset as Dict).parameters)) {
        for (const [pk, pv] of Object.entries((src.preset as Dict).parameters as Dict)) params[pk] = cloneJsonSafe(pv);
      }
      if (isObj(src.dimensions)) {
        for (const m of Object.values(src.dimensions)) {
          if (isObj(m)) for (const [pk, pv] of Object.entries(m)) params[pk] = cloneJsonSafe(pv);
        }
      }
      return {
        proposal_type: "preset",
        preset_id: presetId,
        method_id: typeof src.method_id === "string" && src.method_id ? src.method_id : String(base.method_id),
        title: typeof src.title === "string" ? src.title : String(base.title ?? presetId),
        parameters: params,
        method_revision: src.method_revision !== undefined ? src.method_revision : (base.method_revision ?? null),
        method_digest: src.method_digest !== undefined ? src.method_digest : (base.method_digest ?? null),
        sources: Array.isArray(src.sources) ? src.sources.filter(isObj).map(s => cloneJson(s)) : (base.sources ?? []),
        ...((src.imported_from !== undefined || base.imported_from !== undefined) ? {imported_from: cloneJsonSafe(src.imported_from ?? base.imported_from)} : {}),
        execution_policy: "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
      };
    }
    case "evaluation":
      return normalizeEvalProposal(input, fallback ?? defaultEvalProposal());
  }
}

export function proposalFromSavedRecord(tab: DesignerTab, record: Dict): Dict {
  switch (tab) {
    case "template": return normalizeTemplateProposal(record);
    case "method": return proposalFromMethod(record);
    case "preset": return proposalFromPreset(record);
    case "evaluation": return proposalFromProtocolVersion(record);
  }
}

// ---------------------------------------------------------------------------
// Copy / cross-project import helpers
// ---------------------------------------------------------------------------

function recordSourceProject(record: Dict): string | null {
  if (typeof record.project_id === "string") return record.project_id;
  if (isObj(record.ref) && typeof record.ref.project_id === "string") return record.ref.project_id;
  return null;
}

export type ImportedDraftResult = {
  proposal: Dict;
  crossProject: boolean;
  sourceProject: string | null;
  importedFrom: Dict | null;
  warnings: string[];
};

/** Convert arbitrary imported JSON (template/method/preset/protocol version/draft/ChatView) into current-project shared proposal. */
export function importJsonToProposal(tab: DesignerTab, raw: unknown, currentProject: string, currentProposal: Dict): ImportedDraftResult {
  const warnings: string[] = [];
  if (!isObj(raw)) throw new Error("导入内容必须是 JSON 对象");

  // Unwrap common envelopes: {template: ...}, {draft: ...}, ChatView {draft: {proposal}}, {proposal: ...}
  let body: Dict = raw;
  if (isObj(raw.template)) body = raw.template;
  else if (isObj(raw.protocol_version)) body = raw.protocol_version;

  const sourceProject = recordSourceProject(body) ?? (isObj(raw.draft) ? recordSourceProject(raw.draft) : (recordSourceProject(raw)));
  let crossProject = sourceProject !== null && sourceProject !== currentProject;

  if (isObj(body.draft) && isObj(body.draft.proposal)) {
    body = body.draft;
  }

  // DraftRevision or Chat-draft wrapper -> extract proposal and convert to entity-like or direct proposal.
  if (isObj(body.proposal)) {
    if (typeof body.intent === "string") {
      const expectedIntent = tab === "preset" ? "method" : tab;
      if (body.intent !== expectedIntent) {
        warnings.push(`导入草案 intent=${body.intent} 与当前页签 ${tab} 不一致；已按目标页签结构解释 proposal`);
      }
    }
    const proposal = normalizeProposalForTab(tab, body.proposal, currentProposal);
    return applyCrossProjectAdjustments(tab, proposal, currentProject, {
      crossProject: crossProject || (sourceProject !== null && sourceProject !== currentProject),
      sourceProject,
      originRef: null,
      warnings,
    });
  }

  // Protocol version carries eval_method + selection_policy explicitly.
  if (tab === "evaluation" && isObj(body.eval_method)) {
    const proposal = proposalFromProtocolVersion(body);
    const srcProj = String(body.project_id ?? sourceProject ?? "");
    crossProject = crossProject || (!!srcProj && srcProj !== currentProject);
    const originRef = refFromRecord(body, "evaluation_protocol") ?? null;
    return applyCrossProjectAdjustments(tab, proposal, currentProject, {
      crossProject, sourceProject: srcProj || null, originRef, warnings,
    });
  }
  // EvalMethod + SelectionPolicy records pair or bare EvalMethod / SelectionPolicy
  if (tab === "evaluation" && (isObj(body.metrics) || isObj(body.decoding) || body.kind === "eval_method")) {
    const policy = isObj(body.selection_policy) ? body.selection_policy : null;
    const proposal = proposalFromEvalMethod(body, policy);
    crossProject = crossProject || (!!sourceProject && sourceProject !== currentProject);
    return applyCrossProjectAdjustments(tab, proposal, currentProject, {
      crossProject, sourceProject, originRef: refFromRecord(body, "eval_method"), warnings,
    });
  }

  const proposal = tab === "template"
    ? proposalFromTemplateLike(body, currentProposal)
    : proposalFromSavedRecord(tab, body);

  const originRef = refFromRecord(body, tab === "preset" ? "preset" : tab === "method" ? "method" : tab === "template" ? "template" : undefined);
  crossProject = crossProject || (!!sourceProject && sourceProject !== currentProject);
  return applyCrossProjectAdjustments(tab, proposal, currentProject, {
    crossProject, sourceProject, originRef, warnings,
  });
}

function proposalFromTemplateLike(body: Dict, fallback?: Dict): Dict {
  // MethodRevision records also carry method_id and parameters; disambiguate for template import:
  // template requires nodes/slots/edges/template_id.
  return normalizeTemplateProposal(body, fallback && !("template_id" in body || "nodes" in body || "slots" in body || "edges" in body) ? fallback : undefined);
}

function applyCrossProjectAdjustments(
  tab: DesignerTab,
  proposal: Dict,
  currentProject: string,
  info: {crossProject: boolean; sourceProject: string | null; originRef: Dict | null; warnings: string[]},
): ImportedDraftResult {
  const p = cloneJson(proposal);
  const importedFrom = info.originRef;
  if (info.crossProject) {
    info.warnings.push(`跨项目显式导入（来源项目 ${info.sourceProject ?? "未知"}）：已改写为本项目 ${currentProject} 的新草案，跨项目引用已剥离需重新绑定`);
    if (tab === "template") {
      p.parent = null;
      p.eval_method = null;
      p.selection_policy = null;
      // Strip node method/preset refs from another project (exact project_id check).
      const cleanNodes = Array.isArray(p.nodes) ? p.nodes : [];
      for (const n of cleanNodes) {
        if (!isObj(n)) continue;
        for (const field of ["method", "preset"]) {
          const ref = n[field];
          if (isObj(ref) && ref.project_id !== currentProject) {
            delete n[field];
            info.warnings.push(`节点 ${String(n.id)} 的 ${field} 引用属于其他项目，已清除待重绑`);
          }
        }
      }
      const md = isObj(p.metadata) ? p.metadata : {};
      if (importedFrom) md.imported_from = cloneJson(importedFrom);
      p.metadata = md;
    } else {
      if (importedFrom) p.imported_from = cloneJson(importedFrom);
      if (tab === "method") {
        p.parent_digest = null;
      }
      if (tab === "evaluation") {
        // Mirror import_eval_method: FIT/eval ViewRefs and view/dataset pins belong to source project.
        p.views = [];
        p.direction_contract_digest = null;
        if (isObj(p.references)) {
          for (const k of ["view_digest", "dataset_digest", "admission_digest", "projection_digest"]) p.references[k] = null;
        }
        info.warnings.push("评测视图 ViewRef 与参考集摘要属于来源项目，导入时已清空，需在本项目重新绑定");
      }
      const extraSource = {
        kind: "manual",
        locator: `import:${tab}:${String(importedFrom?.id ?? "external")}`,
        title: `Imported from ${info.sourceProject ?? "external"}`,
        notes: importedFrom ? `原引用 ${String(importedFrom.project_id)}:${String(importedFrom.digest)}` : "外部导入草案",
      };
      p.sources = [...(Array.isArray(p.sources) ? p.sources.filter(isObj) : []), extraSource].slice(0, 32);
    }
  } else if (importedFrom) {
    if (tab === "template") {
      const md = isObj(p.metadata) ? p.metadata : {};
      md.imported_from = cloneJson(importedFrom);
      p.metadata = md;
    } else {
      p.imported_from = cloneJson(importedFrom);
    }
  }
  return {
    proposal: normalizeProposalForTab(tab, p),
    crossProject: info.crossProject,
    sourceProject: info.sourceProject,
    importedFrom,
    warnings: info.warnings,
  };
}

/** Duplicate current draft under a new identifier (fresh lineage, revision 1, no self-parent). */
export function duplicateProposalWithNewId(tab: DesignerTab, proposal: Dict, newId: string, originRecord?: Dict | null): Dict {
  const id = sanitizeEntityId(newId, "copy");
  if (tab === "template") {
    const norm = normalizeTemplateProposal(proposal);
    const md = isObj(norm.metadata) ? norm.metadata : {};
    md.duplicated_from_id = String(proposal.template_id ?? "");
    if (originRecord) {
      const r = refFromRecord(originRecord, "template");
      if (r) md.duplicated_from_ref = cloneJson(r);
    }
    return {
      ...norm,
      template_id: id,
      title: `${String(norm.title || id)}（副本）`,
      revision: 1,
      parent: null,
      metadata: md,
    };
  }
  if (tab === "method") {
    const norm = normalizeProposalForTab("method", proposal);
    norm.method_id = id;
    norm.title = `${String(norm.title || id)}（副本）`;
    norm.parent_digest = null;
    return norm;
  }
  if (tab === "preset") {
    const norm = normalizeProposalForTab("preset", proposal);
    norm.preset_id = id;
    norm.title = `${String(norm.title || id)}（副本）`;
    return norm;
  }
  const norm = normalizeEvalProposal(proposal);
  norm.method_id = id;
  norm.title = `${String(norm.title || id)}（副本）`;
  norm.parent_digest = null;
  return norm;
}

// ---------------------------------------------------------------------------
// Chat result merge (Chat and form share proposal)
// ---------------------------------------------------------------------------

function hasSubstantiveProposal(tab: DesignerTab, sp: Dict): boolean {
  const keys = Object.keys(sp);
  const onlyGoal = keys.length > 0 && keys.every(k => k === "goal" || k === "execution_policy");
  if (onlyGoal) return false;
  switch (tab) {
    case "template":
      return Array.isArray(sp.nodes) || Array.isArray(sp.slots) || Array.isArray(sp.edges) || typeof sp.template_id === "string";
    case "method":
      return isObj(sp.parameters) || typeof sp.method_id === "string" || isObj(sp.dimensions) || sp.proposal_type === "method";
    case "preset":
      return isObj(sp.parameters) || typeof sp.preset_id === "string" || sp.proposal_type === "preset";
    case "evaluation":
      return Array.isArray(sp.metrics) || isObj(sp.decoding) || isObj(sp.selection_policy) || Array.isArray(sp.hard_constraints) || sp.proposal_type === "eval_method";
  }
}

export function extractJsonObject(text: string): Dict | null {
  const start = text.indexOf("{");
  if (start < 0) return null;
  // Brace scan respecting strings so trailing prose after first object is ignored.
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === "\"") inStr = false;
      continue;
    }
    if (ch === "\"") inStr = true;
    else if (ch === "{") depth += 1;
    else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        try {
          const parsed = JSON.parse(text.slice(start, i + 1));
          return isObj(parsed) ? parsed : null;
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

export function mergeServerChatProposal(tab: DesignerTab, prevProposal: Dict, serverProposal: unknown, chatText: string): {proposal: Dict; mode: "adopted" | "goal-merged"} {
  const sp = isObj(serverProposal) ? serverProposal : {};
  if (hasSubstantiveProposal(tab, sp)) {
    if (tab === "template") {
      // If Chat supplied a new node list without edges, derive edges from new nodes rather than keeping stale old edges.
      const base = Array.isArray(sp.nodes) && !Array.isArray(sp.edges) ? {...prevProposal, edges: []} : prevProposal;
      const merged = normalizeTemplateProposal({...base, ...sp}, prevProposal);
      // Keep current template_id unless Chat explicitly supplied one.
      if (typeof sp.template_id !== "string" && typeof sp.id !== "string") merged.template_id = prevProposal.template_id;
      return {proposal: normalizeProposalForTab("template", merged, prevProposal), mode: "adopted"};
    }
    if (tab === "method" || tab === "preset") {
      const prevParams = isObj(prevProposal.parameters) ? prevProposal.parameters : {};
      const prevMid = prevProposal.method_id;
      const next = normalizeProposalForTab(tab, {...prevProposal, ...sp}, prevProposal);
      const newMid = next.method_id;
      if (sp.parameters && tab === "method" && prevMid !== newMid && sp.catalog_method_id !== undefined) {
        // New method identity: do not leak old method's explicit parameters unless explicitly in sp.parameters.
        next.parameters = cloneJson(sp.parameters);
      } else if (sp.parameters) {
        next.parameters = {...prevParams, ...(next.parameters as Dict)};
      }
      return {proposal: next, mode: "adopted"};
    }
    const next = normalizeEvalProposal({...prevProposal, ...sp}, prevProposal);
    return {proposal: next, mode: "adopted"};
  }

  // Thin goal-only fallback (offline/manual provider): keep structured draft, try JSON block or attach intent note.
  if (tab === "template") {
    const embedded = extractJsonObject(chatText);
    if (embedded && (Array.isArray(embedded.nodes) || isObj(embedded.template))) {
      const tpl = isObj(embedded.template) ? embedded.template : embedded;
      const norm = normalizeTemplateProposal(tpl, prevProposal);
      return {proposal: normalizeProposalForTab("template", norm, prevProposal), mode: "adopted"};
    }
  }
  const base = normalizeProposalForTab(tab, prevProposal);
  const prevMd = isObj(base.metadata) ? base.metadata : {};
  const notes = Array.isArray(base.notes) ? [...(base.notes as string[])] : [];
  if (tab === "template") {
    notes.push(chatText.slice(0, 500));
    base.notes = notes.slice(-20);
    base.metadata = {...prevMd, last_chat_goal: chatText.slice(0, 500)};
  }
  if (tab === "method" || tab === "preset") {
    base.chat_goal = chatText.slice(0, 500);
  }
  if (tab === "evaluation") {
    base.chat_goal = chatText.slice(0, 500);
  }
  return {proposal: base, mode: "goal-merged"};
}

const EVAL_METRIC_WORD_RE = /chrf|comet|bleu|severe|disputed|completion|length_cap|latency|vram|tokens_mean|指标|metric/i;

/** Apply offline source-draft parser output (methodSourceDraft / evalSourceDraft) to a goal-merged proposal. */
export function applySourceDraftHints(
  tab: DesignerTab,
  goalProposal: Dict,
  srcDraft: Dict,
  chatText: string,
): Dict {
  const sp = isObj(srcDraft.proposal) ? srcDraft.proposal : {};
  if (tab === "method" || tab === "preset") {
    const next = cloneJson(goalProposal);
    const params = isObj(sp.parameters) ? sp.parameters : {};
    next.parameters = {...(isObj(next.parameters) ? next.parameters : {}), ...cloneJson(params)};
    // Only adopt method identity if parser uniquely matched a catalog method AND user did not lock an explicit non-catalog method.
    if (tab === "method" && typeof sp.catalog_method_id === "string" && sp.catalog_method_id &&
        Array.isArray(sp.candidate_method_ids) && sp.candidate_method_ids.length <= 1) {
      // Switching catalog method via explicit method name in Chat: reset non-mentioned parameters to new method defaults.
      const mentionedParams = isObj(sp.parameters) ? sp.parameters : {};
      next.method_id = String(sp.method_id);
      next.catalog_method_id = sp.catalog_method_id;
      next.parameters = cloneJson(mentionedParams);
    }
    const prevSources = Array.isArray(next.sources) ? next.sources.filter(isObj) : [];
    const newSources = Array.isArray(sp.sources) ? sp.sources.filter(isObj) : [];
    const byKey = new Map<string, Dict>();
    for (const s of [...prevSources, ...newSources]) {
      const key = String(s.digest ?? s.locator ?? JSON.stringify(s));
      byKey.set(key, s);
    }
    next.sources = Array.from(byKey.values()).slice(0, 32);
    next.field_sources = {...(isObj(next.field_sources) ? next.field_sources : {}), ...(isObj(sp.field_sources) ? sp.field_sources : {})};
    delete next.chat_goal;
    return next;
  }
  if (tab === "evaluation") {
    const next = normalizeEvalProposal(goalProposal);
    const fs = isObj(sp.field_sources) ? sp.field_sources : {};
    const nestedSp = isObj(sp.selection_policy) ? sp.selection_policy : {};
    if (fs.decoding && isObj(sp.decoding)) {
      const dec: Dict = {...(isObj(next.decoding) ? next.decoding : {}), ...sp.decoding};
      if (dec.do_sample === false) {
        dec.temperature = null; dec.top_p = null; dec.top_k = null;
      } else {
        // Drop null sampling knobs when do_sample is true? Protocol requires temperature number when do_sample true.
        if (dec.temperature === null || dec.temperature === undefined) dec.temperature = 1.0;
      }
      next.decoding = dec;
    }
    if (fs.directions && Array.isArray(sp.directions) && sp.directions.length) next.directions = [...sp.directions];
    if (fs.domains && Array.isArray(sp.domains) && sp.domains.length) next.domains = [...sp.domains];
    if (EVAL_METRIC_WORD_RE.test(chatText) && Array.isArray(sp.metrics) && sp.metrics.length) {
      const existing: Dict[] = Array.isArray(next.metrics)
        ? (next.metrics as unknown[]).map(m => (typeof m === "string" ? {name: m} : (isObj(m) ? cloneJson(m) : {name: String(m)})))
        : [];
      const byName = new Map<string, Dict>();
      for (const m of existing) byName.set(String(m.name ?? m.metric ?? ""), m);
      for (const m of sp.metrics) {
        if (typeof m === "string") byName.set(m, {name: m});
        else if (isObj(m)) byName.set(String(m.name ?? ""), cloneJson(m));
      }
      next.metrics = Array.from(byName.values()).map(m => (isObj(m.params) && Object.keys(m.params as Dict).length === 0 ? (METRIC_CATALOG[String(m.name)] ? String(m.name) : m) : m));
    }
    if (fs.hard_constraints || /约束|至少|不超过|margin|gate|chrf|severe/i.test(chatText)) {
      if (nestedSp.hard_constraints !== undefined) next.hard_constraints = cloneJson(nestedSp.hard_constraints);
    }
    if (fs.ranking) {
      if (nestedSp.ranking !== undefined) next.ranking = cloneJson(nestedSp.ranking);
    }
    if (fs.fallback) {
      if (nestedSp.fallback !== undefined) next.fallback = cloneJson(nestedSp.fallback);
    }
    if (fs.references && isObj(sp.references)) {
      next.references = {...(isObj(next.references) ? next.references : {}), ...cloneJson(sp.references)};
    }
    const prevSources = Array.isArray(next.sources) ? next.sources.filter(isObj) : [];
    const newSources = Array.isArray(sp.sources) ? sp.sources.filter(isObj) : [];
    const byLoc = new Map<string, Dict>();
    for (const s of [...prevSources, ...newSources]) byLoc.set(String(s.locator ?? s.digest ?? JSON.stringify(s)), s);
    next.sources = Array.from(byLoc.values()).slice(0, 32);
    next.field_sources = {...(isObj(next.field_sources) ? next.field_sources : {}), ...fs};
    delete next.chat_goal;
    return normalizeEvalProposal(next);
  }
  return goalProposal;
}

// ---------------------------------------------------------------------------
// Node/edge/slot pure mutations for host sidebar ("改边")
// ---------------------------------------------------------------------------

export function resolveInputPorts(node: Dict): Record<string, {port: PortSpec | null; required: boolean; multiple: boolean}> {
  return inputPortsForNode(node);
}

export function resolveOutputPorts(node: Dict): Record<string, PortSpec> {
  return outputPortsForNode(node);
}

export function nodesArray(proposal: Dict): Dict[] {
  return Array.isArray(proposal.nodes) ? proposal.nodes.filter(isObj) : [];
}

export function edgesArray(proposal: Dict): EdgeDraft[] {
  if (!Array.isArray(proposal.edges)) return [];
  const out: EdgeDraft[] = [];
  for (const e of proposal.edges) {
    if (!isObj(e)) continue;
    out.push({source: String(e.source ?? ""), target: String(e.target ?? ""), conditional: e.conditional === true});
  }
  return out;
}

export function dedupeEdges(edges: EdgeDraft[]): EdgeDraft[] {
  const map = new Map<string, EdgeDraft>();
  for (const e of edges) {
    const key = `${e.source}\u0000${e.target}`;
    const prev = map.get(key);
    if (prev) prev.conditional = prev.conditional && e.conditional;
    else map.set(key, {...e});
  }
  return Array.from(map.values()).sort((a, b) => a.source.localeCompare(b.source) || a.target.localeCompare(b.target));
}

export function withTemplateNodesAndEdges(proposal: Dict, nodes: Dict[], edges: EdgeDraft[]): Dict {
  return normalizeTemplateProposal({...proposal, nodes, edges}, proposal);
}

export function addTemplateNode(proposal: Dict, opts: {kind?: string; capability?: string; id?: string; title?: string}): {proposal: Dict; nodeId: string} {
  const nodes = nodesArray(proposal).map(n => cloneJson(n));
  const kind = opts.kind && ["capability", "human", "external", "selection"].includes(opts.kind) ? opts.kind : "capability";
  const existing = new Set(nodes.map(n => String(n.id)));
  let base = opts.id && opts.id.trim() ? opts.id.trim() : (kind === "selection" ? "select" : kind === "human" ? "review" : kind === "external" ? "external" : "node");
  base = sanitizeEntityId(base, "node");
  let id = base;
  let counter = 2;
  while (existing.has(id)) {
    id = `${base}_${counter}`.slice(0, 64);
    counter += 1;
  }
  const capId = opts.capability && CAPABILITY_CATALOG[opts.capability]
    ? opts.capability
    : (kind === "selection" ? "selection.winner" : kind === "capability" ? "evaluation.generate_score" : "");
  const node: Dict = {
    id, kind, join: ALL_SUCCESS, parameters: {},
    inputs: {}, depends_on: [],
  };
  if (opts.title) node.title = opts.title;
  if (capId) node.capability = capId;

  if (kind === "human") {
    node.output_ports = {receipt: {type: "HumanDecision"}};
    node.human = {review_kind: "manual_review", gate: false, requires_confirmation: true};
  } else if (kind === "external") {
    node.output_ports = {manifest: {type: "HandoffManifest"}};
    node.handoff = {channel: "manual_import"};
  } else if (kind === "selection") {
    node.candidates = [];
  }

  const newNodes = [...nodes, node];
  let next = withTemplateNodesAndEdges(proposal, newNodes, edgesArray(proposal));
  // Auto-bind required protocol input for selection nodes from an EvaluationProtocol slot if present.
  if (kind === "selection") {
    const inPorts = inputPortsForNode(node);
    const slots = Array.isArray(proposal.slots) ? proposal.slots.filter(isObj) : [];
    const newEdges = edgesArray(next);
    for (const [pn, meta] of Object.entries(inPorts)) {
      const pt = portTypesOf(meta.port);
      if (!pt.some(t => t === "EvaluationProtocol" || t === "ProtocolDigest")) continue;
      const slot = slots.find(s => portTypesOf(slotPortSpec(s)).includes("EvaluationProtocol") || portTypesOf(slotPortSpec(s)).includes("ProtocolDigest"));
      if (slot) {
        newEdges.push({source: `input.${String(slot.name)}`, target: `${id}.${pn}`, conditional: false});
      }
    }
    next = withTemplateNodesAndEdges(proposal, newNodes, newEdges);
  }
  return {proposal: next, nodeId: id};
}

export function updateTemplateNode(proposal: Dict, nodeId: string, patch: Dict): Dict {
  const nodes = nodesArray(proposal).map(n => {
    if (n.id !== nodeId) return cloneJson(n);
    const next: Dict = {...n, ...cloneJson(patch)};
    if (patch.method === undefined && "method" in patch) delete next.method;
    if (patch.preset === undefined && "preset" in patch) delete next.preset;
    if (patch.condition === undefined && "condition" in patch) delete next.condition;
    if (patch.protocol_digest === undefined && "protocol_digest" in patch) delete next.protocol_digest;
    return next;
  });
  return withTemplateNodesAndEdges(proposal, nodes, edgesArray(proposal));
}

export function removeTemplateNode(proposal: Dict, nodeId: string): Dict {
  const nodes = nodesArray(proposal).filter(n => n.id !== nodeId).map(n => cloneJson(n));
  const edges = edgesArray(proposal).filter(e => {
    const s = parseEndpoint(e.source);
    const t = parseEndpoint(e.target);
    return s?.node !== nodeId && t?.node !== nodeId;
  });
  return withTemplateNodesAndEdges(proposal, nodes, edges);
}

export function renameTemplateNode(proposal: Dict, oldId: string, newIdRaw: string): {proposal: Dict; ok: boolean; reason?: string} {
  const newId = newIdRaw.trim();
  if (!ID_RE.test(newId)) return {proposal, ok: false, reason: "节点 ID 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}"};
  const nodes = nodesArray(proposal);
  if (!nodes.some(n => n.id === oldId)) return {proposal, ok: false, reason: "未找到要改名的节点"};
  if (newId !== oldId && nodes.some(n => n.id === newId)) return {proposal, ok: false, reason: "节点 ID 已存在"};
  const nextNodes = nodes.map(n => {
    const copy = cloneJson(n);
    if (copy.id === oldId) copy.id = newId;
    return copy;
  });
  const rewrite = (ref: string): string => {
    const p = parseEndpoint(ref);
    if (!p || p.isSlot || p.node !== oldId) return ref;
    return p.port ? `${newId}.${p.port}` : newId;
  };
  const nextEdges = edgesArray(proposal).map(e => ({source: rewrite(e.source), target: rewrite(e.target), conditional: e.conditional}));
  // Rewrite any leftover depends_on strings too.
  for (const n of nextNodes) {
    if (Array.isArray(n.depends_on)) n.depends_on = (n.depends_on as unknown[]).map(d => d === oldId ? newId : d);
  }
  return {proposal: normalizeTemplateProposal({...proposal, nodes: nextNodes, edges: nextEdges}), ok: true};
}

/** Upsert a canonical edge by (source, target). Does not wipe unrelated edges. */
export function upsertTemplateEdge(proposal: Dict, edge: {source: string; target: string; conditional?: boolean}, previous?: {source: string; target: string}): Dict {
  const src = canonEndpointRef(edge.source);
  const tgt = canonEndpointRef(edge.target);
  let list = edgesArray(proposal).filter(e => !(previous && e.source === canonEndpointRef(previous.source) && e.target === canonEndpointRef(previous.target)));
  list = list.filter(e => !(e.source === src && e.target === tgt));
  list.push({source: src, target: tgt, conditional: edge.conditional === true});
  return withTemplateNodesAndEdges(proposal, nodesArray(proposal), dedupeEdges(list));
}

export function removeTemplateEdge(proposal: Dict, source: string, target: string): Dict {
  const list = edgesArray(proposal).filter(e => !(e.source === source && e.target === target));
  return withTemplateNodesAndEdges(proposal, nodesArray(proposal), list);
}

/** Rewire an input port cleanly: replaces existing single-port data edges into (targetNode, targetPort). */
export function connectInputPort(proposal: Dict, targetNode: string, targetPort: string, sourceRef: string | null, opts?: {conditional?: boolean}): Dict {
  const target = `${targetNode}.${targetPort}`;
  let list = edgesArray(proposal).filter(e => {
    const t = parseEndpoint(e.target);
    return !(t && !t.isSlot && t.node === targetNode && t.port === targetPort);
  });
  if (sourceRef && sourceRef.trim()) {
    const s = canonEndpointRef(sourceRef);
    list.push({source: s, target, conditional: opts?.conditional === true});
  }
  return withTemplateNodesAndEdges(proposal, nodesArray(proposal), dedupeEdges(list));
}

export function addTemplateSlot(proposal: Dict, slot: {name: string; type?: string; role?: string | null; view?: string | null; required?: boolean}): Dict {
  const slots = Array.isArray(proposal.slots) ? proposal.slots.filter(isObj).map(s => cloneJson(s)) : [];
  const port: Dict = {type: slot.type || "ModelRef"};
  if (slot.role) port.role = slot.role;
  if (slot.view) port.view = slot.view;
  slots.push({name: slot.name.trim(), port, required: slot.required !== false});
  return normalizeTemplateProposal({...proposal, slots}, proposal);
}

export function removeTemplateSlot(proposal: Dict, slotName: string): Dict {
  const slots = (Array.isArray(proposal.slots) ? proposal.slots.filter(isObj) : []).filter(s => s.name !== slotName).map(s => cloneJson(s));
  const edges = edgesArray(proposal).filter(e => {
    const p = parseEndpoint(e.source);
    return !(p?.isSlot && p.slot === slotName);
  });
  return normalizeTemplateProposal({...proposal, slots, edges}, proposal);
}

// ---------------------------------------------------------------------------
// de-ui display projections (must NEVER violate dagPage/listPage/chatPage invariants)
// ---------------------------------------------------------------------------

/**
 * Convert template proposal (or compiled DAG nodes) to de-ui DeTask[].
 * - status always "pending" (template design never executed tasks).
 * - dependsOn only references present task ids, deduped, and cycle-broken for display
 *   (full cycles are reported via validation diagnostics, never crash de-ui).
 */
export function toDeTasks(proposal: Dict, opts?: {expandedDag?: Dict | null; nodeIssues?: Map<string, number>}): DeTask[] {
  const tasks: DeTask[] = [];
  if (opts?.expandedDag && Array.isArray(opts.expandedDag.nodes)) {
    const dagNodes = opts.expandedDag.nodes.filter(isObj);
    const ids = new Set(dagNodes.map(n => String(n.id)));
    for (const n of dagNodes) {
      const id = String(n.id);
      const rawDeps = Array.isArray(n.depends_on) ? n.depends_on : [];
      const deps = Array.from(new Set(rawDeps.map(String).filter(d => ids.has(d) && d !== id))).slice(0, 128);
      tasks.push({
        id,
        label: `${id} · ${String(n.kind ?? "capability")}`,
        status: "pending",
        dependsOn: deps,
      });
    }
  } else {
    const nodes = nodesArray(proposal);
    const ids = new Set(nodes.map(n => String(n.id)));
    const depMap = new Map<string, Set<string>>();
    for (const n of nodes) {
      const id = String(n.id);
      if (!depMap.has(id)) depMap.set(id, new Set());
    }
    for (const e of edgesArray(proposal)) {
      const s = parseEndpoint(e.source);
      const t = parseEndpoint(e.target);
      if (s && t && !s.isSlot && s.node && t.node && ids.has(s.node) && ids.has(t.node) && s.node !== t.node) {
        depMap.get(t.node)?.add(s.node);
      }
    }
    for (const n of nodes) {
      const id = String(n.id);
      if (Array.isArray(n.depends_on)) {
        for (const d of n.depends_on) {
          const ds = typeof d === "string" ? d : (isObj(d) && typeof d.node === "string" ? d.node : "");
          if (ds && ids.has(ds) && ds !== id) depMap.get(id)?.add(ds);
        }
      }
    }
    for (const n of nodes) {
      const id = String(n.id);
      const deps = Array.from(depMap.get(id) ?? []).filter(d => d !== id).slice(0, 128);
      const cap = typeof n.capability === "string" && n.capability ? ` · ${n.capability}` : ` · ${String(n.kind ?? "capability")}`;
      tasks.push({id, label: `${id}${cap}`.slice(0, 120), status: "pending", dependsOn: deps});
    }
  }
  return breakDisplayCycles(tasks);
}

/** Greedy DFS back-edge removal so dagPage never throws CYCLE; pure, non-mutating. */
export function breakDisplayCycles(tasks: DeTask[]): DeTask[] {
  const idSet = new Set(tasks.map(t => t.id));
  const state = new Map<string, number>(); // 0=unvisited,1=on stack,2=done
  const dropped = new Set<string>();
  function visit(u: string) {
    state.set(u, 1);
    const t = tasks.find(x => x.id === u);
    for (const v of t?.dependsOn ?? []) {
      if (!idSet.has(v)) continue;
      const key = `${v}\u0000${u}`;
      const st = state.get(v) ?? 0;
      if (st === 1) dropped.add(key); // v is ancestor on stack -> u depends on v closes cycle
      else if (st === 0) visit(v);
    }
    state.set(u, 2);
  }
  for (const t of tasks) if ((state.get(t.id) ?? 0) === 0) visit(t.id);
  return tasks.map(t => ({
    ...t,
    dependsOn: t.dependsOn.filter(d => !dropped.has(`${d}\u0000${t.id}`)),
  }));
}

export function toTemplateNodeRows(proposal: Dict, localDiags: Array<{node: string | null; code: string}> = []): DeRow[] {
  const rows: DeRow[] = [];
  const seen = new Set<string>();
  for (const n of nodesArray(proposal)) {
    const id = String(n.id);
    if (seen.has(id)) continue;
    seen.add(id);
    const inPorts = Object.keys(inputPortsForNode(n));
    const outPorts = Object.keys(outputPortsForNode(n));
    const bound = Object.keys(isObj(n.inputs) ? n.inputs : {}).length;
    const dataIns = edgesArray(proposal).filter(e => {
      const t = parseEndpoint(e.target);
      return t && !t.isSlot && t.node === id && t.port !== null;
    }).length;
    const issues = localDiags.filter(d => d.node === id).map(d => d.code);
    rows.push({
      id,
      node: id,
      kind: String(n.kind ?? "capability"),
      capability: typeof n.capability === "string" && n.capability ? n.capability : "-",
      ports: `入 ${inPorts.length}(绑 ${dataIns + bound})/出 ${outPorts.length}`,
      status: "草案",
      issues: issues.length ? Array.from(new Set(issues)).join(",") : "无本地错误",
    });
  }
  return rows;
}

export function buildEntityRows(items: Dict[], kind: DesignerTab | "protocol" | "builtinPreset"): Array<{row: DeRow; item: Dict}> {
  const out: Array<{row: DeRow; item: Dict}> = [];
  const used = new Set<string>();
  items.forEach((rec, idx) => {
    let id = "";
    let title = "";
    let rev = 1;
    let extra = "";
    const digest = typeof rec.digest === "string" ? rec.digest.slice(0, 12) : "-";
    if (kind === "template") {
      id = String(rec.template_id ?? rec.id ?? "");
      title = String(rec.title ?? "");
      rev = Number(rec.revision ?? 1);
      extra = `节点 ${Array.isArray(rec.nodes) ? rec.nodes.length : 0}`;
    } else if (kind === "method") {
      id = String(rec.method_id ?? rec.id ?? "");
      title = String(rec.title ?? "");
      rev = Number(rec.revision ?? 1);
      extra = String(rec.support_level ?? "-");
    } else if (kind === "preset" || kind === "builtinPreset") {
      id = String(rec.preset_id ?? rec.id ?? "");
      title = String(rec.title ?? "");
      rev = Number(rec.revision ?? 1);
      extra = String(rec.method_id ?? "-");
    } else {
      id = String(rec.id ?? rec.protocol_id ?? "");
      title = String(rec.title ?? "");
      rev = Number(rec.revision ?? 1);
      extra = typeof rec.protocol_digest === "string" ? rec.protocol_digest.slice(0, 12) : "-";
    }
    if (!id) return;
    const baseRowId = kind === "builtinPreset" ? `builtin:${id}` : id;
    const rowId = used.has(baseRowId) ? `${baseRowId}:r${rev}:${idx}` : baseRowId;
    used.add(rowId);
    out.push({
      row: {
        id: rowId,
        name: id,
        title: title || id,
        revision: Number.isSafeInteger(rev) && rev >= 1 ? rev : 1,
        detail: extra,
        digest: digest || "-",
        scope: kind === "builtinPreset" ? "内置预设" : "本项目版本",
      },
      item: rec,
    });
  });
  return out;
}

export function toEntityRows(items: Dict[], kind: DesignerTab | "protocol" | "builtinPreset"): DeRow[] {
  return buildEntityRows(items, kind).map(x => x.row);
}

export function nodeListColumns(): {columns: string[]; labels: Record<string, string>} {
  return {
    columns: ["node", "kind", "capability", "ports", "issues"],
    labels: {node: "节点", kind: "类型", capability: "能力", ports: "端口", issues: "本地诊断"},
  };
}

export function entityListColumns(): {columns: string[]; labels: Record<string, string>} {
  return {
    columns: ["name", "title", "revision", "detail", "digest"],
    labels: {name: "ID", title: "标题", revision: "版本", detail: "摘要信息", digest: "Digest"},
  };
}

/** Available compatible source refs for an input port (slots + other nodes' output ports). */
export function sourceOptionsForPort(proposal: Dict, targetNodeId: string, targetPortSpec: PortSpec | null): string[] {
  const out: string[] = [];
  const slots = Array.isArray(proposal.slots) ? proposal.slots.filter(isObj) : [];
  for (const s of slots) {
    if (typeof s.name !== "string") continue;
    const ps = slotPortSpec(s);
    if (!targetPortSpec || portsCompatible(ps, targetPortSpec)) out.push(`input.${s.name}`);
  }
  for (const n of nodesArray(proposal)) {
    const nid = String(n.id);
    for (const [pn, ps] of Object.entries(outputPortsForNode(n))) {
      if (!targetPortSpec || portsCompatible(ps, targetPortSpec)) out.push(`${nid}.${pn}`);
    }
  }
  // Include target's own outputs only in error (would self-loop); exclude self edges by default except control handled separately.
  return Array.from(new Set(out)).filter(ref => {
    const p = parseEndpoint(ref);
    return !(p && p.node === targetNodeId);
  });
}
