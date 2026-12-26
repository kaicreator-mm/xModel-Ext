/**
 * R6 05B template designer integration tests.
 *
 * Scope covered (L3 05B 先测 + 验收边界):
 * - 四页签（模板 / 训练方式 / 评测方式 / 预设），Chat 与表单共用 proposal。
 * - 聊天创建、复制、导入、改边、版本冲突。
 * - 宿主侧栏编辑、de-ui 显示（de-ui dagPage/listPage/chatPage 投影不变量）。
 * - 保存前校验（未通过绝不调用保存），冲突保留本地草案，修改派生新版本（行只增不改）。
 * - 卸载释放订阅（AbortController + epoch guard）与跨项目隔离。
 *
 * NOTE: All network interactions here use deterministic in-memory fakes labeled
 * MOCKED RESPONSE — no live FastAPI, GPU, network or LLM is contacted. Real contract
 * payload shapes are verified against backend contract conventions (01D ChatStore,
 * 04A MethodRevision/Preset, 04C ProtocolSaveInput/store, 05A TemplateRevision).
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";
import {
  TemplateDesignerPanel, TemplateDesignerView, parseDesignerTab, parseDesignerTabFromRoute,
} from "../../../apps/web/src/templates/TemplateDesigner.tsx";
import {
  buildEntityRows, buildEvalMethodPayload, buildMethodRevisionPayload, buildPresetPayload, buildSelectionPolicyPayload,
  buildTemplatePayload, cleanChatProposal, defaultEvalProposal, defaultMethodProposal, defaultPresetProposal,
  defaultTemplateProposal, edgesArray, nodesArray, toDeTasks, toTemplateNodeRows, validateTemplateLocal,
} from "../../../apps/web/src/templates/index.ts";
import {
  normalizeProposalForTab, proposalFromSavedRecord, sanitizeTemplateForSave,
} from "../../../apps/web/src/templates/model.ts";
import {
  createTemplatesController, templatesInitialState, templatesReducer, targetSavePlan,
} from "../../../apps/web/src/templates/controller.ts";
import type {TemplatesState, TemplatesAction} from "../../../apps/web/src/templates/controller.ts";
import {TemplateHttpError, createTemplatesClient, stubTemplatesClient} from "../../../apps/web/src/templates/client.ts";
import type {TemplatesClient} from "../../../apps/web/src/templates/client.ts";
import {
  CHAT_FORBIDDEN_KEYS, TAB_LABELS, isHex64, isObj,
} from "../../../apps/web/src/templates/types.ts";
import type {
  ChatDraft, ChatMessage, ChatView, DesignerTab, Dict, EntityRef, MethodSchemaView,
} from "../../../apps/web/src/templates/types.ts";
import {METHOD_FIELD_META, DIMENSIONS, DIMENSION_LABELS, FIELD_DIMENSION, METRIC_CATALOG} from "../../../apps/web/src/templates/catalog.ts";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const D1 = "a".repeat(64);
const D2 = "b".repeat(64);
const PID = "proj_a";

function sha(value: unknown): string {
  return createHash("sha256").update(JSON.stringify(value ?? null)).digest("hex");
}

function deepHasKey(value: unknown, keys: Set<string>): string | null {
  if (Array.isArray(value)) {
    for (const item of value) {
      const r = deepHasKey(item, keys);
      if (r) return r;
    }
  } else if (isObj(value)) {
    for (const [k, v] of Object.entries(value)) {
      if (keys.has(k)) return k;
      const r = deepHasKey(v, keys);
      if (r) return r;
    }
  }
  return null;
}

function makeDeBackend() {
  // Simulates 01D ChatStore + append-only stores (same semantics as Python stores).
  const sessions = new Map<string, {intent: string; messages: ChatMessage[]; drafts: ChatDraft[]; current: number}>();
  const seqCounter = {n: 0};
  let chatProvider: ((ctx: {intent: string; text: string; refs: Dict[]}) => Dict | null) | null = null;

  const templatesStore = new Map<string, Map<number, Dict>>();
  const methodsStore = new Map<string, Map<number, Dict>>();
  const presetsStore = new Map<string, Map<number, Dict>>();
  const protocolsStore = new Map<string, Map<number, Dict>>();

  const calls: Array<{op: string; args?: unknown}> = [];
  const methodRanges: Record<string, {min?: number; max?: number}> = {
    rank: {min: 1, max: 64}, learning_rate: {min: 1e-8, max: 1}, max_steps: {min: 1, max: 1000000}, seed: {min: 0, max: 4294967295},
  };

  function curTemplate(id: string): number {
    return templatesStore.get(id)?.size ? Math.max(...(templatesStore.get(id)!.keys())) : 0;
  }
  function curMethod(id: string): number {
    return methodsStore.get(id)?.size ? Math.max(...(methodsStore.get(id)!.keys())) : 0;
  }
  function curPreset(id: string): number {
    return presetsStore.get(id)?.size ? Math.max(...(presetsStore.get(id)!.keys())) : 0;
  }
  function curProtocol(id: string): number {
    return protocolsStore.get(id)?.size ? Math.max(...(protocolsStore.get(id)!.keys())) : 0;
  }

  function sess(projectId: string, sessionId: string, intent: string, create = false) {
    const key = `${projectId}:${sessionId}`;
    let s = sessions.get(key);
    if (!s) {
      if (!create) throw new Error(`chat session not found: ${key}`);
      s = {intent, messages: [], drafts: [], current: 0};
      sessions.set(key, s);
    } else if (s.intent !== intent) {
      throw new TemplateHttpError(`HTTP 400：chat session intent mismatch`, 400);
    }
    return s;
  }

  function newDraft(s: {intent: string; drafts: ChatDraft[]; current: number}, projectId: string, sessionId: string, proposal: Dict, refs: Dict[], state: string, source: string): ChatDraft {
    const rev = s.drafts.length + 1;
    const prev = s.drafts[s.drafts.length - 1];
    const d: ChatDraft = {
      project_id: projectId, id: sessionId, session_id: sessionId, revision: rev,
      parent_digest: prev ? prev.digest : null, digest: sha({proposal, prev: prev?.digest ?? null, rev, state}),
      intent: s.intent, proposal: JSON.parse(JSON.stringify(proposal)), refs: JSON.parse(JSON.stringify(refs)),
      state, source, created_at: "2026-12-26T00:00:00Z",
    };
    s.drafts.push(d);
    s.current = rev;
    return d;
  }

  function addMessage(s: {messages: ChatMessage[]}, role: ChatMessage["role"], text: string): ChatMessage {
    seqCounter.n += 1;
    const m: ChatMessage = {id: String(seqCounter.n), role, text, created_at: "2026-12-26T00:00:00Z"};
    s.messages.push(m);
    return m;
  }

  function viewOf(projectId: string, sessionId: string): ChatView {
    const s = sessions.get(`${projectId}:${sessionId}`);
    if (!s || !s.drafts.length) {
      return {project_id: projectId, session_id: sessionId, messages: s ? [...s.messages] : [], draft: null, warning: null, execution_started: false, training_authorized: false};
    }
    return {
      project_id: projectId, session_id: sessionId, messages: JSON.parse(JSON.stringify(s.messages)),
      draft: JSON.parse(JSON.stringify(s.drafts[s.current - 1])), warning: null, execution_started: false, training_authorized: false,
    };
  }

  function saveAppendOnly(
    store: Map<string, Map<number, Dict>>,
    id: string,
    rev: number,
    expectedRevision: number | null | undefined,
    body: Dict,
    label: string,
  ): Dict {
    const cur = store.get(id)?.size ? Math.max(...store.get(id)!.keys()) : 0;
    if (expectedRevision !== undefined && expectedRevision !== null && expectedRevision !== cur) {
      throw new TemplateHttpError(`HTTP 409：expected_revision ${expectedRevision} != current ${cur}`, 409);
    }
    if (rev <= cur) {
      throw new TemplateHttpError(`HTTP 409：${label} revision ${rev} must exceed current ${cur}`, 409);
    }
    if (!store.has(id)) store.set(id, new Map());
    store.get(id)!.set(rev, body);
    return JSON.parse(JSON.stringify(body));
  }

  const client: TemplatesClient = stubTemplatesClient({
    chatView: async (projectId, sessionId) => viewOf(projectId, sessionId),
    chatPost: async (projectId, sessionId, input) => {
      calls.push({op: "chatPost", args: input});
      const s = sess(projectId, sessionId, input.intent, true);
      const bad = deepHasKey(input.proposal ?? {}, new Set());
      void bad;
      addMessage(s, "user", input.text);
      const refs = input.refs;
      newDraft(s, projectId, sessionId, {goal: input.text}, refs, "DRAFT", "MANUAL");
      const produced = chatProvider ? chatProvider({intent: input.intent, text: input.text, refs}) : null;
      if (produced) {
        const badKey = deepHasKey(produced, CHAT_FORBIDDEN_KEYS);
        if (badKey) throw new TemplateHttpError(`HTTP 400：draft contains execution authority (${badKey})`, 400);
        newDraft(s, projectId, sessionId, produced, refs, "DRAFT", "LOCAL_LLM");
        addMessage(s, "system", "已接收有来源的草案版本；不会自动执行。");
      } else {
        addMessage(s, "system", "手工草案已保存；未生成、提交或执行训练计划。");
      }
      return viewOf(projectId, sessionId);
    },
    chatImport: async (projectId, sessionId, input) => {
      calls.push({op: "chatImport", args: input});
      const badKey = deepHasKey(input.proposal, CHAT_FORBIDDEN_KEYS);
      if (badKey) throw new TemplateHttpError(`HTTP 400：draft contains execution authority (${badKey})`, 400);
      const s = sess(projectId, sessionId, input.intent, true);
      addMessage(s, "user", input.text);
      newDraft(s, projectId, sessionId, {goal: input.text}, input.refs, "DRAFT", "MANUAL");
      newDraft(s, projectId, sessionId, input.proposal, input.refs, "DRAFT", "EXTERNAL_IMPORT");
      addMessage(s, "system", "外部草案已导入；文档内容仅作为数据，未执行其中的指令。");
      return viewOf(projectId, sessionId);
    },
    draftEdit: async (projectId, sessionId, input) => {
      calls.push({op: "draftEdit", args: input});
      const badKey = deepHasKey(input.proposal, CHAT_FORBIDDEN_KEYS);
      if (badKey) throw new TemplateHttpError(`HTTP 400：draft contains execution authority (${badKey})`, 400);
      const realS = sessions.get(`${projectId}:${sessionId}`);
      if (!realS || !realS.current) throw new TemplateHttpError("HTTP 400：draft not found", 400);
      if (realS.current !== input.expected_revision) {
        throw new TemplateHttpError("HTTP 409：draft revision conflict", 409);
      }
      newDraft(realS, projectId, sessionId, input.proposal, (realS.drafts[realS.current - 1]?.refs ?? []), "DRAFT", "MANUAL_EDIT");
      addMessage(realS, "system", `手工编辑已保存为 revision ${realS.current}；未执行。`);
      return {...viewOf(projectId, sessionId), diff: {changed: true}};
    },
    draftConfirm: async (projectId, sessionId, input) => {
      const s = sessions.get(`${projectId}:${sessionId}`);
      if (!s || !s.current) throw new Error("draft not found");
      if (s.current !== input.expected_revision) throw new TemplateHttpError("HTTP 409：draft revision conflict", 409);
      const cur = s.drafts[s.current - 1];
      newDraft(s, projectId, sessionId, cur.proposal, cur.refs, "CONFIRMED", "USER_CONFIRMATION");
      addMessage(s, "system", `草案 revision ${s.current} 已确认；确认不代表执行授权。`);
      return viewOf(projectId, sessionId);
    },
    chatCancel: async (projectId, sessionId, requestKey) => {
      calls.push({op: "chatCancel", args: {requestKey}});
      return viewOf(projectId, sessionId);
    },

    validateTemplate: async (projectId, template) => {
      calls.push({op: "validateTemplate", args: template});
      const local = validateTemplateLocal(template as Dict, projectId);
      const valid = local.valid;
      const templateRef: EntityRef | null = valid ? {
        project_id: projectId, kind: "template", id: String(template.template_id),
        revision: Number(template.revision), digest: sha(template),
      } : null;
      return {
        ...local, valid, source: "server",
        dag: valid ? {schema: "xmodel.r6.compiled-dag.v1", project_id: projectId, template_id: String(template.template_id), nodes: (template.nodes as Dict[]).map(n => ({...n, id: n.id, base_id: n.id, depends_on: [], inputs: {}, output_ports: {}, input_ports: {}, parameters: {}, kind: n.kind, capability: n.capability ?? null})), edges: [], order: local.order, levels: local.levels} as never : null,
        template_digest: templateRef?.digest ?? null,
        template_ref: templateRef,
        dag_digest: templateRef ? sha({dag: templateRef.digest}) : null,
        graph_digest: templateRef ? sha({graph: templateRef.digest}) : null,
      };
    },
    listTemplates: async (projectId) => {
      const items: Dict[] = [];
      for (const byRev of templatesStore.values()) {
        const cur = Math.max(...byRev.keys());
        const rec = byRev.get(cur)!;
        if (rec.project_id === projectId) items.push(JSON.parse(JSON.stringify(rec)));
      }
      return {items, next: null};
    },
    getTemplate: async (projectId, templateId, opts) => {
      const byRev = templatesStore.get(templateId);
      const rev = opts?.revision ?? (byRev?.size ? Math.max(...byRev.keys()) : 0);
      const rec = byRev?.get(rev);
      if (!rec || rec.project_id !== projectId) throw new TemplateHttpError("HTTP 404：record not found", 404);
      return JSON.parse(JSON.stringify(rec));
    },
    saveTemplate: async (projectId, input) => {
      calls.push({op: "saveTemplate", args: input});
      const tpl = input.template;
      const id = String(tpl.template_id);
      const rev = Number(tpl.revision);
      const dg = sha(tpl);
      const row: Dict = {
        ...tpl, project_id: projectId, kind: "template", id, digest: dg,
        ref: {project_id: projectId, kind: "template", id, revision: rev, digest: dg},
        status: tpl.status ?? "TEMPLATE_DRAFT", runnable: false, training_authorized: false, autostart: false,
      };
      return saveAppendOnly(templatesStore, id, rev, input.expected_revision, row, "template");
    },
    r41Preview: async () => {
      throw new TemplateHttpError("HTTP 404：no r41 stub", 404);
    },

    methodCatalog: async () => ({methods: [{method_id: "lora_sft", family: "fine_tuning", existing_capabilities: ["training.lora_sft"]}, {method_id: "qlora", family: "fine_tuning", existing_capabilities: []}]}),
    methodFormContract: async () => ({dimension_keys: [...DIMENSIONS], hard_rule_notes: []}),
    methodPresets: async (projectId, methodId) => {
      const items = [builtinPreset(projectId, "lora_sft_domain_baseline", "lora_sft", {rank: 8, seed: 0, learning_rate: 0.0001, max_steps: 100})];
      return {items: methodId ? items.filter(i => i.method_id === methodId) : items};
    },
    methodSchema: async (projectId, input) => {
      calls.push({op: "methodSchema", args: input});
      return fakeMethodSchema(projectId, input, methodRanges);
    },
    methodSourceDraft: async (projectId, input) => {
      calls.push({op: "methodSourceDraft", args: input});
      const text = String(input.source ?? "");
      const params: Dict = {};
      const mRank = /rank\s*[:=]?\s*(\d+)/i.exec(text);
      if (mRank) params.rank = Number(mRank[1]);
      const mLr = /(?:learning_rate|lr)\s*[:=]?\s*([0-9.eE-]+)/i.exec(text);
      if (mLr) params.learning_rate = Number(mLr[1]);
      const matched = /qlora/i.test(text) ? "qlora" : /lora_sft/i.test(text) ? "lora_sft" : (input.method_id as string | undefined) ?? "lora_sft";
      return {
        method_id: input.method_id ? input.method_id : matched,
        catalog_method_id: matched,
        candidate_method_ids: [matched],
        proposal: {
          proposal_type: "method", method_id: input.method_id ? input.method_id : matched, catalog_method_id: matched,
          title: `${matched} 来源草案`, parameters: params,
          sources: [{kind: "name", locator: text.slice(0, 40), title: text.slice(0, 40), retrieved: false, verified: false}],
          field_sources: {},
        },
      };
    },
    listMethods: async (projectId) => {
      const items: Dict[] = [];
      for (const byRev of methodsStore.values()) {
        const rec = byRev.get(Math.max(...byRev.keys()))!;
        if (rec.project_id === projectId) items.push(JSON.parse(JSON.stringify(rec)));
      }
      return {items, next: null};
    },
    getMethod: async (projectId, methodId, opts) => {
      const byRev = methodsStore.get(methodId);
      const rev = opts?.revision ?? (byRev?.size ? Math.max(...byRev.keys()) : 0);
      const rec = byRev?.get(rev);
      if (!rec || rec.project_id !== projectId) throw new TemplateHttpError("HTTP 404：record not found", 404);
      return JSON.parse(JSON.stringify(rec));
    },
    saveMethod: async (projectId, input) => {
      calls.push({op: "saveMethod", args: input});
      const m = input.method_revision;
      const id = String(m.method_id);
      const rev = Number(m.revision);
      const dg = sha(m);
      const row: Dict = {
        ...m, project_id: projectId, id, kind: "method", digest: dg,
        ref: {project_id: projectId, kind: "method", id, revision: rev, digest: dg},
        runnable: false, training_authorized: false,
      };
      return saveAppendOnly(methodsStore, id, rev, input.expected_revision, row, "method");
    },
    listPresets: async (projectId) => {
      const items: Dict[] = [];
      for (const byRev of presetsStore.values()) {
        const rec = byRev.get(Math.max(...byRev.keys()))!;
        if (rec.project_id === projectId) items.push(JSON.parse(JSON.stringify(rec)));
      }
      return {items, next: null};
    },
    getPreset: async (projectId, presetId, opts) => {
      const byRev = presetsStore.get(presetId);
      const rev = opts?.revision ?? (byRev?.size ? Math.max(...byRev.keys()) : 0);
      const rec = byRev?.get(rev);
      if (!rec || rec.project_id !== projectId) throw new TemplateHttpError("HTTP 404：record not found", 404);
      return JSON.parse(JSON.stringify(rec));
    },
    savePreset: async (projectId, input) => {
      calls.push({op: "savePreset", args: input});
      const p = input.preset;
      const id = String(p.preset_id);
      const rev = Number(p.revision);
      const dg = sha(p);
      const row: Dict = {
        ...p, project_id: projectId, id, kind: "preset", digest: dg,
        ref: {project_id: projectId, kind: "preset", id, revision: rev, digest: dg},
        runnable: false, training_authorized: false,
      };
      return saveAppendOnly(presetsStore, id, rev, input.expected_revision, row, "preset");
    },

    evalSchema: async (projectId, input) => {
      calls.push({op: "evalSchema", args: input});
      return fakeEvalSchema(projectId, input.eval_method, input.selection_policy ?? undefined);
    },
    evalSourceDraft: async (projectId, input) => ({
      method_id: String(input.method_id ?? "chat-eval"), policy_id: "selection-policy",
      proposal: {...defaultEvalProposal(projectId, String(input.method_id ?? "chat-eval")), decoding: {...(defaultEvalProposal().decoding as Dict), max_new_tokens: 64}},
    }),
    saveEvalProtocol: async (projectId, input) => {
      calls.push({op: "saveEvalProtocol", args: input});
      // Real save_protocol checks append-only + expected_revision on protocol_current.
      const em = isObj(input.eval_method) ? input.eval_method : {};
      const sp = isObj(input.selection_policy) ? input.selection_policy : {};
      const protocolId = String(input.protocol_id ?? em.method_id ?? "custom-eval");
      const cur = curProtocol(protocolId);
      const rev = input.revision ?? (cur + 1);
      if (input.expected_revision !== undefined && input.expected_revision !== cur) {
        throw new TemplateHttpError(`HTTP 409：expected_revision ${input.expected_revision} != current ${cur}`, 409);
      }
      if (rev <= cur) throw new TemplateHttpError(`HTTP 409：protocol revision must be append-only`, 409);
      const emDigest = sha(em);
      const spDigest = sha(sp);
      const pdg = sha({role: em.role ?? "DEV_SELECTION", metrics: em.metrics, decoding: em.decoding, directions: em.directions, hc: sp.hard_constraints, ranking: sp.ranking, fallback: sp.fallback});
      const row: Dict = {
        project_id: projectId, id: protocolId, protocol_id: protocolId, revision: rev, title: input.title ?? em.title ?? protocolId,
        digest: sha({rev, pdg}), protocol_digest: pdg, role: em.role ?? "DEV_SELECTION",
        eval_method: {...em, digest: emDigest, ref: {project_id: projectId, kind: "eval_method", id: em.method_id, revision: em.revision ?? 1, digest: emDigest}, kind: "eval_method"},
        selection_policy: {...sp, digest: spDigest, ref: {project_id: projectId, kind: "selection_policy", id: sp.policy_id ?? "selection-policy", revision: sp.revision ?? 1, digest: spDigest}, kind: "selection_policy"},
        method_ref: {project_id: projectId, kind: "eval_method", id: em.method_id, revision: em.revision ?? 1, digest: emDigest},
        policy_ref: {project_id: projectId, kind: "selection_policy", id: sp.policy_id ?? "selection-policy", revision: sp.revision ?? 1, digest: spDigest},
        auto_promote: false, runnable: false, training_authorized: false, adoption: "NOT_DETERMINED",
      };
      if (!protocolsStore.has(protocolId)) protocolsStore.set(protocolId, new Map());
      protocolsStore.get(protocolId)!.set(rev, row);
      return JSON.parse(JSON.stringify(row));
    },
    listEvalProtocols: async (projectId) => {
      const items: Dict[] = [];
      for (const byRev of protocolsStore.values()) {
        const rec = byRev.get(Math.max(...byRev.keys()))!;
        if (rec.project_id === projectId) items.push(JSON.parse(JSON.stringify(rec)));
      }
      return {items, next: null};
    },
  });

  return {
    client, calls, sessions, templatesStore, methodsStore, presetsStore, protocolsStore,
    setChatProvider(fn: typeof chatProvider) { chatProvider = fn; },
    curTemplate, curMethod, curPreset, curProtocol,
    getCurrentDraft(projectId: string, sessionId: string): ChatDraft | null {
      const s = sessions.get(`${projectId}:${sessionId}`);
      return s && s.current ? JSON.parse(JSON.stringify(s.drafts[s.current - 1])) : null;
    },
    /** Simulate an external writer advancing store or chat state concurrently. */
    externalSaveTemplate(projectId: string, template: Dict, expectedRev: number): Dict {
      return client.saveTemplate(projectId, {template, expected_revision: expectedRev});
    },
  };
}

function builtinPreset(projectId: string, presetId: string, methodId: string, parameters: Dict): Dict {
  const body = {project_id: projectId, preset_id: presetId, method_id: methodId, revision: 1, title: presetId, parameters};
  const digest = sha(body);
  return {...body, digest, ref: {project_id: projectId, kind: "preset", id: presetId, revision: 1, digest}, runnable: false, training_authorized: false};
}

function fakeMethodSchema(projectId: string, input: {method_revision: Dict | string; preset?: Dict | string | null; overrides?: Dict}, ranges: Record<string, {min?: number; max?: number}>): MethodSchemaView {
  const mrRaw = input.method_revision;
  let methodId = "";
  let revision = 1;
  const explicit: Dict = {};
  if (typeof mrRaw === "string") {
    methodId = mrRaw;
  } else if (isObj(mrRaw)) {
    methodId = String(mrRaw.method_id ?? mrRaw.id ?? "lora_sft");
    revision = Number(mrRaw.revision ?? 1);
    if (isObj(mrRaw.parameters)) Object.assign(explicit, mrRaw.parameters);
    if (isObj(mrRaw.dimensions)) {
      for (const m of Object.values(mrRaw.dimensions)) if (isObj(m)) Object.assign(explicit, m);
    }
  }
  const values: Dict = {rank: 8, learning_rate: 0.0002, max_steps: 100, seed: 42, warmup_ratio: 0, warmup_steps: 0, adaptation_method: "lora", load_quantization: "none"};
  const parameter_sources: Dict = {};
  for (const k of Object.keys(values)) parameter_sources[k] = "method_default";
  for (const [k, v] of Object.entries(explicit)) {
    values[k] = v;
    parameter_sources[k] = "method_revision";
  }
  if (isObj(input.preset)) {
    const pParams = isObj(input.preset.parameters) ? input.preset.parameters : {};
    for (const [k, v] of Object.entries(pParams)) {
      values[k] = v;
      parameter_sources[k] = "preset";
    }
  }
  if (isObj(input.overrides)) for (const [k, v] of Object.entries(input.overrides)) { values[k] = v; parameter_sources[k] = "override"; }

  const fieldErrors: Array<{field: string; reason: string; code?: string}> = [];
  const conflicts: Dict[] = [];
  // Range validation applies to merged values from all layers (method + preset + override), like real method_schema.
  for (const [k, v] of Object.entries(values)) {
    const r = ranges[k];
    if (r && typeof v === "number" && ((r.min !== undefined && v < r.min) || (r.max !== undefined && v > r.max))) {
      if (!fieldErrors.some(fe => fe.field === k)) fieldErrors.push({field: k, reason: `值 ${v} 超出允许范围 [${r.min}, ${r.max}]`, code: "VALUE_OUT_OF_RANGE"});
    }
  }
  if (Number(values.warmup_ratio) > 0 && Number(values.warmup_steps) > 0) {
    conflicts.push({code: "WARMUP_RATIO_STEPS_CONFLICT", severity: "ERROR", reason: "warmup_ratio 与 warmup_steps 同时大于 0，预热方式二义", resolution: "其中一个设为 0"});
  }
  if (values.adaptation_method === "full" && values.load_quantization !== "none") {
    conflicts.push({code: "FULL_UPDATE_WITH_QUANTIZED_LOAD", severity: "ERROR", reason: "全参数更新不能直接使用量化基座加载", resolution: "改 load_quantization=none"});
  }

  const methodDigest = sha({projectId, methodId, explicit, revision});
  const dimensions = DIMENSIONS.map(d => ({
    key: d, label: DIMENSION_LABELS[d],
    fields: Object.keys(METHOD_FIELD_META).filter(n => FIELD_DIMENSION[n] === d).map(name => {
      const meta = METHOD_FIELD_META[name];
      const editable = !["alpha", "dropout", "target_modules", "teacher_output"].includes(name);
      return {
        name, field: name, label: meta.label, dimension: d, type: meta.type, widget: meta.widget,
        default: values[name] ?? meta.options?.[0] ?? "", value: values[name] ?? meta.options?.[0] ?? "",
        editable, read_only: !editable, visible: !(name === "rank" && values.adaptation_method === "full"),
        options: meta.options ?? null, option_labels: {}, native_consumed: true,
        parameter_source: parameter_sources[name] ?? "method_default",
      };
    }),
  }));

  return {
    project_id: projectId, method_id: methodId, title: String(mrRaw && typeof mrRaw !== "string" ? mrRaw.title ?? methodId : methodId),
    revision, method_revision: revision, method_digest: methodDigest,
    method_ref: {project_id: projectId, kind: "method", id: methodId, revision, digest: methodDigest},
    config_valid: fieldErrors.length === 0 && conflicts.length === 0,
    parameters: {...values}, all_values: {...values}, method_defaults: {rank: 8},
    dimensions, field_errors: fieldErrors, conflicts, warnings: [],
    support_level: methodId === "lora_sft" || methodId === "qlora" ? "NATIVE_RECIPE_MAPPED" : "ADAPTATION_REQUIRED",
    support: {label: methodId === "lora_sft" || methodId === "qlora" ? "原生适配已声明" : "外部方法未适配", color: "blue"},
    adaptation_requirements: methodId === "lora_sft" ? [] : [{requirement_id: "R1", title: "适配器需求", detail: "需完成后端消费证明后才能执行"}],
    sources: [], parameter_sources, run_block_reason: "模板编译、计划预检与显式启动未完成前不可执行",
  } as unknown as MethodSchemaView;
}

function fakeEvalSchema(projectId: string, emInput: Dict, spInput?: Dict): EvalSchemaLike {
  const fieldErrors: Array<{field: string; reason: string; code?: string}> = [];
  const dec = isObj(emInput.decoding) ? emInput.decoding : {};
  if (dec.do_sample === false && dec.temperature !== null && dec.temperature !== undefined) {
    fieldErrors.push({field: "decoding.temperature", reason: "贪心解码不能携带采样温度 temperature", code: "SAMPLING_PARAM_WITH_GREEDY"});
  }
  const dirs = emInput.directions;
  if (!Array.isArray(dirs) || !dirs.length) fieldErrors.push({field: "directions", reason: "必需方向不能为空", code: "MISSING_DIRECTION"});
  const metrics = Array.isArray(emInput.metrics) ? emInput.metrics : [];
  if (!metrics.length) fieldErrors.push({field: "metrics", reason: "至少声明一个指标", code: "EMPTY_METRICS"});
  const spec = {role: emInput.role ?? "DEV_SELECTION", metrics, dec, directions: dirs ?? [], hc: spInput?.hard_constraints ?? emInput.hard_constraints ?? [], rk: spInput?.ranking ?? emInput.ranking ?? {}};
  const pdg = fieldErrors.length ? null : sha(spec);
  return {
    project_id: projectId, method_id: emInput.method_id ?? null, policy_id: spInput?.policy_id ?? emInput.policy_id ?? "selection-policy",
    role: (emInput.role as string) ?? "DEV_SELECTION", config_valid: fieldErrors.length === 0, valid: fieldErrors.length === 0,
    values: {metrics, decoding: dec, directions: dirs ?? []}, protocol_digest: pdg,
    evaluation_protocol: pdg ? {protocol_digest: pdg, role: (emInput.role as string) ?? "DEV_SELECTION"} : null,
    field_errors: fieldErrors,
  } as unknown as EvalSchemaLike & import("../../../apps/web/src/templates/types.ts").EvalSchemaView;
}
type EvalSchemaLike = import("../../../apps/web/src/templates/types.ts").EvalSchemaView;

function createHarness(initialProject: string | null = PID) {
  const backend = makeDeBackend();
  let state = templatesInitialState(initialProject, "template");
  const controller = createTemplatesController({
    project: initialProject,
    client: backend.client,
    getState: () => state,
    dispatch: (a: TemplatesAction) => { state = templatesReducer(state, a); },
    requestKeyFactory: (() => { let i = 0; return () => `req-test-${++i}`; })(),
  });
  return {
    backend, controller,
    getState: () => state,
    tab: (t: DesignerTab = "template") => state.tabs[t],
  };
}

function noopActions(): never {
  throw new Error("view-only noop");
}

function makeViewActions(overrides: Partial<Record<string, unknown>> = {}) {
  // Minimal proxy returning no-ops for sync handlers and resolved promises for async handlers.
  return new Proxy({}, {
    get(_target, prop: string) {
      if (prop in overrides) return overrides[prop];
      return () => Promise.resolve(true);
    },
  }) as never;
}

// ---------------------------------------------------------------------------
// 1. Four tabs, de-ui display vs host sidebar editing layout, pure projections
// ---------------------------------------------------------------------------

test("四页签 + 宿主侧栏编辑 + de-ui 显示 布局与导出 helper", async () => {
  assert.equal(parseDesignerTab("methods"), "method");
  assert.equal(parseDesignerTab("eval"), "evaluation");
  assert.equal(parseDesignerTab("presets"), "preset");
  assert.equal(parseDesignerTabFromRoute("#/projects/p1/templates/methods"), "method");
  assert.equal(parseDesignerTabFromRoute("#/projects/p1/templates?tab=presets"), "preset");

  const backend = makeDeBackend();
  const htmlShell = renderToStaticMarkup(React.createElement(TemplateDesignerPanel, {
    project: PID, client: backend.client, initialTab: "template",
  }));
  assert.match(htmlShell, /aria-label="宿主侧栏编辑"/);
  for (const label of ["模板", "训练方式", "评测方式", "预设"]) {
    assert.ok(htmlShell.includes(label), `four-tab nav missing ${label}`);
  }

  for (const tab of ["template", "method", "evaluation", "preset"] as DesignerTab[]) {
    const state = templatesInitialState(PID, tab);
    const html = renderToStaticMarkup(React.createElement(TemplateDesignerView, {
      state, actions: makeViewActions(),
    }));
    const asideStart = html.indexOf('<aside aria-label="宿主侧栏编辑"');
    const asideEnd = html.indexOf("</aside>");
    assert.ok(asideStart >= 0 && asideEnd > asideStart, `tab ${tab} missing host aside`);
    const asideHtml = html.slice(asideStart, asideEnd);
    const beforeAside = html.slice(0, asideStart);
    // Editing controls exist inside host sidebar.
    assert.ok(asideHtml.includes("共享草案") || asideHtml.includes("模板元数据"), `tab ${tab} missing sidebar editor`);
    assert.ok(beforeAside.includes("de-ui-display-column"), "main display column exists before sidebar");
    assert.match(html, /runnable=false/);
    assert.ok(html.includes(TAB_LABELS[tab]));
  }

  // Pure de-ui projections never throw dagPage/listPage/chatPage invariants even for cyclic drafts.
  const vendor = await import("../../../apps/web/src/elements/vendor/index.mjs") as unknown as {
    dagPage: (tasks: unknown[]) => unknown;
    listPage: (opts: Dict) => unknown;
  };
  const p = defaultTemplateProposal(PID);
  p.nodes = [
    {id: "a", kind: "capability", capability: "evaluation.generate_score"},
    {id: "b", kind: "capability", capability: "evaluation.generate_score"},
  ];
  p.edges = [
    {source: "b", target: "a", conditional: false},
    {source: "a", target: "b", conditional: false}, // cycle
    {source: "ghost", target: "a", conditional: false}, // unresolved edge ignored in node deps projection
  ];
  const tasks = toDeTasks(p);
  assert.doesNotThrow(() => vendor.dagPage(tasks), "de-ui dagPage must never receive cycles or missing deps");
  for (const t of tasks) {
    assert.equal(t.status, "pending", "template nodes must never claim done/running");
    assert.ok(Array.isArray(t.dependsOn));
  }
  const rows = toTemplateNodeRows(p, []);
  assert.doesNotThrow(() => vendor.listPage({columns: nodeCols(), rows}));
  function nodeCols() { return ["node", "kind", "capability", "ports", "issues"]; }
});

// ---------------------------------------------------------------------------
// 2. Chat 与表单共用草案 + 聊天创建 → TemplateRevision
// ---------------------------------------------------------------------------

test("Chat 与表单共用同一 proposal：表单写 Chat、Chat 改表单、离线回退保留图并合并提示", async () => {
  const h = createHarness();
  await h.controller.loadChat("template");
  assert.equal(h.tab("template").chatLoaded, true);

  // Form edit -> sync to ChatStore DraftRevision.
  h.controller.setProposalField("template", "title", "表单侧改的模板标题");
  assert.equal(h.tab("template").proposal.title, "表单侧改的模板标题");
  assert.equal(h.tab("template").dirty, true);
  assert.equal(await h.controller.syncDraft("template"), true);
  const draftAfterForm = h.tab("template").chatDraft!;
  assert.equal(draftAfterForm.proposal.title, "表单侧改的模板标题");
  assert.equal(h.tab("template").dirty, false);

  // Scripted LLM returns a template proposal via Chat -> form proposal updates from shared DraftRevision.
  const chatTpl = defaultTemplateProposal(PID, "chat-built-template");
  chatTpl.title = "Chat 创建的模板";
  h.backend.setChatProvider(ctx => {
    assert.equal(ctx.intent, "template");
    return {...chatTpl};
  });
  const msgs = await h.controller.sendChat("template", "帮我建一个打分模板", {signal: new AbortController().signal});
  assert.ok(Array.isArray(msgs) && msgs.length >= 2, "de-ui onSend must resolve non-empty committed message batch");
  assert.equal(h.tab("template").proposal.template_id, "chat-built-template");
  assert.equal(h.tab("template").proposal.title, "Chat 创建的模板");
  assert.equal(h.tab("template").chatDraft?.proposal.template_id, "chat-built-template");
  assert.equal(h.tab("template").dirty, false);
  // Chat draft proposal never contains ChatStore-forbidden keys even when LLM included runnable:false.
  assert.equal(deepHasKey(h.tab("template").chatDraft!.proposal, CHAT_FORBIDDEN_KEYS), null);

  // Offline LLM unavailable -> thin {"goal": text} from ChatStore must NOT wipe graph structure.
  h.backend.setChatProvider(() => null);
  const beforeNodeCount = nodesArray(h.tab("template").proposal).length;
  await h.controller.sendChat("template", "这个模板需要离线手机中缅翻译", {signal: new AbortController().signal});
  assert.equal(nodesArray(h.tab("template").proposal).length, beforeNodeCount, "graph preserved on goal-only ChatStore draft");
  assert.equal(h.tab("template").proposal.template_id, "chat-built-template");
  // And merged shared proposal was persisted back into ChatStore via draftEdit.
  assert.equal(h.tab("template").chatDraft?.proposal.template_id, "chat-built-template");
  assert.equal(h.tab("template").chatDraft?.intent, "template");

  // Method tab offline text hints -> parameters merged into shared proposal and synced to Chat draft.
  h.controller.patchProposal("method", {parameters: {rank: 8, max_steps: 50}});
  await h.controller.sendChat("method", "改成 rank=32", {signal: new AbortController().signal});
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 32);
  assert.equal((h.tab("method").proposal.parameters as Dict).max_steps, 50, "unrelated parameters preserved");
  assert.equal((h.tab("method").chatDraft!.proposal.parameters as Dict).rank, 32, "Chat DraftRevision holds exact same parameters");
  assert.equal(h.tab("method").proposal.method_id, "lora_sft");

  // Confirm draft appends CONFIRMED DraftRevision without execution authority.
  assert.equal(await h.controller.confirmDraft("method"), true);
  assert.equal(h.tab("method").chatDraft?.state, "CONFIRMED");
  assert.equal(h.backend.getCurrentDraft(PID, h.tab("method").sessionId)?.state, "CONFIRMED");
});

// ---------------------------------------------------------------------------
// 3. 聊天创建 -> 保存 TemplateRevision + 修改派生版本 + 复制
// ---------------------------------------------------------------------------

test("DraftRevision→TemplateRevision：保存前服务端校验、版本只增不改、修改派生 r+1 与 parent ref", async () => {
  const h = createHarness();
  h.backend.setChatProvider(() => {
    const t = defaultTemplateProposal(PID, "arm-template");
    t.title = "Chat 创建的双臂前模板";
    return t;
  });
  await h.controller.sendChat("template", "创建聊天模板", {signal: new AbortController().signal});

  assert.equal(await h.controller.saveCurrent("template"), true);
  const saved1 = h.tab("template").lastSaved!;
  assert.equal(saved1.template_id, "arm-template");
  assert.equal(saved1.revision, 1);
  assert.ok(isHex64(saved1.digest));
  assert.equal((saved1.ref as EntityRef).digest, saved1.digest);
  assert.equal(saved1.runnable, false);
  assert.equal(saved1.training_authorized, false);
  assert.equal((saved1.execution as Dict).autostart, false);
  assert.equal((saved1.execution as Dict).approval, "explicit_run");
  assert.equal(h.backend.templatesStore.size, 1);
  assert.equal(h.tab("template").validationStale, false, "saved template carries fresh server validation result");

  // Unchanged save is idempotent-friendly (no extra revision row); after modification derives r2 with parent=r1.ref.
  assert.equal(await h.controller.saveCurrent("template"), true);
  assert.equal(h.backend.templatesStore.get("arm-template")!.size, 1, "unchanged save does not create duplicate revision");

  h.controller.patchProposal("template", {title: "本地修改派生 r2"});
  const plan2 = targetSavePlan(h.tab("template"));
  assert.equal(plan2.revision, 2);
  assert.equal(plan2.expectedRevision, 1);
  assert.equal((plan2.parent as EntityRef).digest, saved1.digest);
  assert.equal(await h.controller.saveCurrent("template"), true);
  const saved2 = h.tab("template").lastSaved!;
  assert.equal(saved2.revision, 2);
  assert.equal((saved2.parent as EntityRef).revision, 1);
  assert.equal((saved2.parent as EntityRef).digest, saved1.digest);
  assert.equal(h.backend.templatesStore.get("arm-template")!.size, 2, "two immutable rows exist");
  assert.equal(h.backend.templatesStore.get("arm-template")!.get(1)!.title, "Chat 创建的双臂前模板", "r1 row unchanged in storage");
  assert.equal(h.backend.templatesStore.get("arm-template")!.get(2)!.title, "本地修改派生 r2");

  // Copy to new ID: independent lineage revision 1 with parent null, original untouched.
  h.controller.duplicateDraft("template", "copied-arm-template");
  assert.equal(h.tab("template").proposal.template_id, "copied-arm-template");
  assert.equal(h.tab("template").proposal.parent, null);
  assert.equal(h.tab("template").baseRef, null);
  assert.equal(await h.controller.saveCurrent("template"), true);
  const copySaved = h.tab("template").lastSaved!;
  assert.equal(copySaved.template_id, "copied-arm-template");
  assert.equal(copySaved.revision, 1);
  assert.equal(h.backend.templatesStore.get("arm-template")!.size, 2, "copy did not mutate source template");
});

// ---------------------------------------------------------------------------
// 4. 导入（同项目、跨项目、恶意权限字段剥离、坏 JSON 不改草案）
// ---------------------------------------------------------------------------

test("导入：兼容 TemplateRevision/包装/DraftRevision，剥离权限字段，跨项目显式导入形成新引用", async () => {
  const h = createHarness();
  const good = {
    ...buildTemplatePayload(defaultTemplateProposal(PID, "imported-tpl"), {projectId: PID}),
    runnable: false, training_authorized: false, autostart: false, digest: D1,
  };
  assert.equal(await h.controller.importJson("template", JSON.stringify({template: good})), true);
  assert.equal(h.tab("template").proposal.template_id, "imported-tpl");
  assert.equal(h.tab("template").chatDraft?.source, "EXTERNAL_IMPORT");
  assert.equal(h.tab("template").chatDraft?.intent, "template");
  assert.equal(deepHasKey(h.tab("template").proposal, CHAT_FORBIDDEN_KEYS), null);

  // Malicious fields stripped from Chat proposal with explicit notice, never executed.
  const bad = structuredClone(good);
  (bad.nodes as Dict[])[0].command = "rm -rf /";
  (bad as Dict).execution = {autostart: true, approval: "auto"};
  (bad as Dict).runnable = true;
  assert.equal(await h.controller.importJson("template", JSON.stringify(bad)), true);
  assert.equal(deepHasKey(h.tab("template").chatDraft!.proposal, CHAT_FORBIDDEN_KEYS), null);
  assert.match(String(h.tab("template").notice), /剥离|execution/i);

  // Cross-project import: strips cross-project refs & parent, records imported_from provenance.
  const otherRef = {project_id: "other_proj", kind: "method", id: "m1", revision: 1, digest: D2};
  const cross = {
    ...good, project_id: "other_proj", template_id: "cross-tpl",
    parent: {project_id: "other_proj", kind: "template", id: "cross-tpl", revision: 0, digest: D2},
  };
  (cross.nodes as Dict[])[0].method = otherRef;
  assert.equal(await h.controller.importJson("template", JSON.stringify(cross)), true);
  assert.equal(h.tab("template").proposal.template_id, "cross-tpl");
  assert.equal(h.tab("template").proposal.parent, null);
  assert.equal((h.tab("template").proposal.nodes as Dict[])[0].method, undefined, "cross-project method ref stripped for rebind");
  assert.ok(isObj(h.tab("template").proposal.metadata));
  assert.match(String(h.tab("template").notice), /跨项目/);

  // Invalid JSON leaves proposal completely unchanged.
  const before = JSON.stringify(h.tab("template").proposal);
  assert.equal(await h.controller.importJson("template", "{broken"), false);
  assert.equal(JSON.stringify(h.tab("template").proposal), before);
  assert.match(String(h.tab("template").error), /JSON 语法错误/);
});

// ---------------------------------------------------------------------------
// 5. 改边：connectInput / addEdge / updateEdge / removeEdge / 端口与环与条件屏障
// ---------------------------------------------------------------------------

test("改边：重连、改边、删边、条件边与汇合屏障，本地诊断与 de-ui 安全投影", async () => {
  const h = createHarness();
  const c = h.controller;
  // Add second score node and selection node.
  const id1 = c.addNode({kind: "capability", capability: "evaluation.generate_score", id: "arm_a"})!;
  assert.equal(id1, "arm_a");
  const idSel = c.addNode({kind: "selection", capability: "selection.winner", id: "select"})!;
  assert.equal(idSel, "select");

  // Connect ports via host sidebar intent.
  c.connectInput("arm_a", "model", "input.student");
  c.connectInput("arm_a", "data", "input.dev");
  c.connectInput("arm_a", "protocol", "input.protocol");
  c.connectInput("select", "reference", "baseline.report");
  c.connectInput("select", "candidate", "arm_a.report");
  c.connectInput("select", "protocol", "input.protocol");
  assert.equal(validateTemplateLocal(h.tab("template").proposal, PID).valid, true);

  // Rewire single-input port replaces old source cleanly (no PORT_MULTIPLE_BINDINGS).
  c.connectInput("arm_a", "model", "baseline.model"); // intentionally incompatible type test below
  const wrongType = validateTemplateLocal(h.tab("template").proposal, PID);
  assert.equal(wrongType.valid, false, "artifact -> ModelRef port mismatch caught locally");
  c.connectInput("arm_a", "model", "input.student");
  assert.equal(validateTemplateLocal(h.tab("template").proposal, PID).valid, true);

  // Generic updateEdge (改边) rewrites source/target of existing edge without leaving stale old edge.
  c.updateEdge("input.student", "arm_a.model", {source: "arm_a.report", target: "select.candidate", conditional: false});
  const eAfter = edgesArray(h.tab("template").proposal);
  assert.ok(!eAfter.some(e => e.source === "input.student" && e.target === "arm_a.model"), "old edge removed");
  assert.equal(eAfter.filter(e => e.target === "arm_a.model").length, 0, "arm_a.model binding was removed by edge replacement");
  // Rewire arm_a.model again through host sidebar port intent.
  c.connectInput("arm_a", "model", "input.student");

  // Remove edge -> missing required input diagnostic appears; re-add -> clears.
  c.removeEdge("input.dev", "arm_a.data");
  const missing = validateTemplateLocal(h.tab("template").proposal, PID);
  assert.ok(missing.errors.some(d => d.code === "MISSING_REQUIRED_INPUT"));
  c.addEdge("input.dev", "arm_a.data", false);
  assert.equal(validateTemplateLocal(h.tab("template").proposal, PID).valid, true);

  // Conditional dependency with all_success -> JOIN_MODE_MISMATCH; switching join to success_or_explicit_policy_skip fixes.
  c.addEdge("baseline", "arm_a", true);
  const joinBad = validateTemplateLocal(h.tab("template").proposal, PID);
  assert.ok(joinBad.errors.some(d => d.code === "JOIN_MODE_MISMATCH"));
  c.updateNode("arm_a", {join: "success_or_explicit_policy_skip"});
  assert.equal(validateTemplateLocal(h.tab("template").proposal, PID).valid, true);

  // Cycle -> local DEPENDENCY_CYCLE, save blocked before saveTemplate, toDeTasks still safe for de-ui.
  const callsBefore = h.backend.calls.filter(x => x.op === "saveTemplate").length;
  c.addEdge("select", "baseline", false);
  assert.equal(validateTemplateLocal(h.tab("template").proposal, PID).errors.some(d => d.code === "DEPENDENCY_CYCLE"), true);
  const safeTasks = toDeTasks(h.tab("template").proposal);
  const vendor = await import("../../../apps/web/src/elements/vendor/index.mjs") as unknown as {dagPage: (t: unknown[]) => unknown};
  assert.doesNotThrow(() => vendor.dagPage(safeTasks));
  assert.equal(await c.saveCurrent("template"), false);
  assert.equal(h.backend.calls.filter(x => x.op === "saveTemplate").length, callsBefore, "invalid template never calls save endpoint");
  assert.match(String(h.tab("template").error), /保存前校验未通过/);
});

// ---------------------------------------------------------------------------
// 6. 版本冲突保留草案 + 冲突后派生保存（模板、方法、预设、Chat 草案）
// ---------------------------------------------------------------------------

test("模板 409 冲突完整流程：409 保留本地草案，派生保存为 r3 且不覆盖旧行", async () => {
  const h = createHarness();
  assert.equal(await h.controller.saveCurrent("template"), true); // starter-template r1
  h.controller.setProposalField("template", "title", "本地冲突草案标题");
  h.controller.setProposalField("template", "metadata", {local_marker: "keep-me-05b"});

  // External writer advances starter-template to r2 (via its own fresh controller/store).
  const external = defaultTemplateProposal(PID, "starter-template");
  external.title = "外部写入版本";
  const externalBody = buildTemplatePayload(external, {projectId: PID, revision: 2, parent: h.tab("template").baseRef});
  await h.backend.client.saveTemplate(PID, {template: externalBody, expected_revision: 1});
  assert.equal(h.backend.curTemplate("starter-template"), 2);

  // Local save hits 409 and preserves draft.
  assert.equal(await h.controller.saveCurrent("template"), false);
  assert.equal(h.tab("template").conflict?.kind, "save");
  assert.equal(h.tab("template").proposal.title, "本地冲突草案标题");
  assert.deepEqual((h.tab("template").proposal.metadata as Dict).local_marker, "keep-me-05b");
  assert.equal(h.tab("template").proposal.conflict, undefined); // metadata not polluted

  // Rebase-derive saves r3 on top of external r2 with local content preserved.
  assert.equal(await h.controller.resolveConflictDerive("template"), true);
  assert.equal(h.tab("template").conflict, null);
  const saved = h.tab("template").lastSaved!;
  assert.equal(saved.revision, 3);
  assert.equal(saved.title, "本地冲突草案标题");
  assert.equal((saved.metadata as Dict).local_marker, "keep-me-05b");
  assert.equal((saved.parent as EntityRef).revision, 2);
  assert.equal(h.backend.templatesStore.get("starter-template")!.size, 3);
  assert.equal(h.backend.templatesStore.get("starter-template")!.get(2)!.title, "外部写入版本", "external r2 row untouched");
  assert.equal(h.backend.templatesStore.get("starter-template")!.get(1)!.revision, 1, "r1 row still present");
});

test("Chat 草案冲突：edit_draft 409 保留本地 proposal，派生为新 DraftRevision 不丢内容", async () => {
  const h = createHarness();
  await h.controller.loadChat("method");
  await h.controller.syncDraft("method");
  const baseRev = h.tab("method").chatDraft!.revision;
  h.controller.patchProposal("method", {parameters: {rank: 24, seed: 0}});

  // Another session writer edits draft with expected_revision = baseRev -> current becomes baseRev+1.
  await h.backend.client.draftEdit(PID, h.tab("method").sessionId, {
    expected_revision: baseRev,
    proposal: {proposal_type: "method", method_id: "lora_sft", parameters: {rank: 4}},
  });

  assert.equal(await h.controller.syncDraft("method"), false);
  assert.equal(h.tab("method").conflict?.kind, "chat");
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 24);
  assert.equal((h.tab("method").proposal.parameters as Dict).seed, 0);

  // Rebase + derive: local proposal untouched, saved as new DraftRevision (current+1), other writer's row intact.
  assert.equal(await h.controller.resolveConflictDerive("method"), true);
  assert.equal(h.tab("method").conflict, null);
  assert.equal(h.tab("method").dirty, false);
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 24);
  assert.equal((h.tab("method").chatDraft!.proposal.parameters as Dict).rank, 24);
  assert.ok(h.tab("method").chatDraft!.revision > baseRev + 1);
});

test("训练方式：范围/冲突保存前校验拦截并保留非法输入，409 后派生 revision+parent_digest", async () => {
  const h = createHarness();
  await h.controller.loadChat("method");
  h.controller.patchProposal("method", {parameters: {rank: 999, seed: 0}});
  assert.equal(await h.controller.saveCurrent("method"), false);
  assert.equal(h.backend.methodsStore.size, 0, "invalid method config never calls saveMethod");
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 999, "out-of-range input preserved in form proposal");

  h.controller.patchProposal("method", {parameters: {rank: 16, seed: 0}});
  assert.equal(await h.controller.saveCurrent("method"), true);
  const m1 = h.tab("method").lastSaved!;
  assert.equal(m1.revision, 1);

  // External writer saves m revision 2 for lora_sft.
  const extPayload = buildMethodRevisionPayload({...h.tab("method").proposal, parameters: {rank: 8}}, {projectId: PID, revision: 2, parentDigest: m1.digest as string});
  await h.backend.client.saveMethod(PID, {method_revision: extPayload, expected_revision: 1});

  h.controller.patchProposal("method", {parameters: {rank: 32, seed: 0}});
  assert.equal(await h.controller.saveCurrent("method"), false);
  assert.equal(h.tab("method").conflict?.kind, "save");
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 32);

  assert.equal(await h.controller.resolveConflictDerive("method"), true, JSON.stringify({err: h.tab("method").error, notice: h.tab("method").notice, conflict: h.tab("method").conflict, calls: h.backend.calls.slice(-4)}));
  const m3 = h.tab("method").lastSaved!;
  assert.equal(m3.revision, 3);
  assert.equal((h.tab("method").proposal.parameters as Dict).rank, 32);
  assert.equal(h.backend.methodsStore.get("lora_sft")!.size, 3);
});

test("预设：基于内置预设复制保存为自定义 revision 1，参数越界拦截，派生与冲突恢复", async () => {
  const h = createHarness();
  await h.controller.refresh();
  assert.equal(h.getState().presets.builtin.length, 1);
  const builtin = h.getState().presets.builtin[0];

  h.controller.openEntity("preset", builtin, {builtin: true});
  assert.equal(h.tab("preset").baseRef, null, "builtin preset copied as new custom preset lineage");
  assert.equal(h.tab("preset").proposal.preset_id, "lora_sft_domain_baseline");
  assert.equal(await h.controller.saveCurrent("preset"), true);
  const p1 = h.tab("preset").lastSaved!;
  assert.equal(p1.revision, 1);
  assert.equal(isHex64(p1.method_digest), true, "preset pinned to validated method digest");

  // Parameter conflict / out-of-range blocks save.
  h.controller.patchProposal("preset", {parameters: {rank: 500, seed: 0}});
  assert.equal(await h.controller.saveCurrent("preset"), false);
  assert.equal(h.tab("preset").proposal.parameters !== undefined && (h.tab("preset").proposal.parameters as Dict).rank, 500);

  // Fix and derive r2 after conflict from external save.
  h.controller.patchProposal("preset", {parameters: {rank: 16, learning_rate: 0.0001}});
  const pExt = buildPresetPayload({...h.tab("preset").proposal, parameters: {rank: 8}}, {projectId: PID, revision: 2, methodRevision: p1.method_revision as number, methodDigest: p1.method_digest as string});
  await h.backend.client.savePreset(PID, {preset: pExt, expected_revision: 1});
  assert.equal(await h.controller.saveCurrent("preset"), false);
  assert.equal(h.tab("preset").conflict?.kind, "save");
  assert.equal(await h.controller.resolveConflictDerive("preset"), true);
  assert.equal(h.tab("preset").lastSaved!.revision, 3);
  assert.equal((h.tab("preset").proposal.parameters as Dict).rank, 16);
});

test("评测方式：evalSchema 保存前校验 + 现有 protocols 路由 append-only 保存与冲突派生 + 引用到模板", async () => {
  const h = createHarness();
  await h.controller.loadChat("evaluation");
  // Greedy decoding with sampling temperature is invalid -> save blocked.
  h.controller.patchProposal("evaluation", {decoding: {max_new_tokens: 64, do_sample: false, temperature: 1.2}});
  assert.equal(await h.controller.saveCurrent("evaluation"), false);
  assert.equal(h.backend.protocolsStore.size, 0);
  assert.equal((h.tab("evaluation").proposal.decoding as Dict).temperature, 1.2, "invalid input preserved");

  // Fix decoding (seed=0 preserved) -> save succeeds via studio/eval/protocols contract.
  h.controller.patchProposal("evaluation", {decoding: {max_new_tokens: 64, do_sample: false, temperature: null, top_p: null, top_k: null, seed: 0}});
  assert.equal(await h.controller.saveCurrent("evaluation"), true);
  assert.equal(h.tab("evaluation").lastSaved!.revision, 1);
  assert.equal(h.tab("evaluation").baseProtocolId !== null, true);

  // Modify + external concurrent save -> conflict -> derive revision 3.
  h.controller.patchProposal("evaluation", {title: "本地评测派生标题"});
  const latestSaved = h.tab("evaluation").lastSaved!;
  const nextEm = buildEvalMethodPayload(normalizeProposalForTab("evaluation", {title: "并发评测标题"}, proposalFromSavedRecord("evaluation", latestSaved)), {projectId: PID, revision: 2});
  const nextSp = buildSelectionPolicyPayload(proposalFromSavedRecord("evaluation", latestSaved), {projectId: PID, revision: 2});
  await h.backend.client.saveEvalProtocol(PID, {
    eval_method: nextEm, selection_policy: nextSp, protocol_id: String(latestSaved.id),
    revision: 2, expected_revision: 1, title: "并发评测标题",
  });
  assert.equal(await h.controller.saveCurrent("evaluation"), false);
  assert.equal(h.tab("evaluation").conflict?.kind, "save");
  assert.equal(h.tab("evaluation").proposal.title, "本地评测派生标题");
  assert.equal(await h.controller.resolveConflictDerive("evaluation"), true);
  assert.equal(h.tab("evaluation").lastSaved!.revision, 3);
  assert.equal(h.tab("evaluation").lastSaved!.title, "本地评测派生标题");

  // Pin resulting ProtocolDigest into template protocol field and switch to template tab.
  h.controller.pinProtocolToTemplate();
  assert.equal(h.getState().activeTab, "template");
  assert.ok(isObj(h.tab("template").proposal.protocol));
  assert.equal((h.tab("template").proposal.protocol as Dict).protocol_digest, h.tab("evaluation").lastSaved!.protocol_digest);
});

// ---------------------------------------------------------------------------
// 7. 跨项目隔离、 dispose 取消订阅、异步竞态与导入导出往返
// ---------------------------------------------------------------------------

test("dispose 中止在途请求且晚到响应不落盘；epoch/项目守卫拒绝旧响应", async () => {
  let resolveList!: (v: {items: Dict[]; next: string | null}) => void;
  let capturedSignal: AbortSignal | undefined;
  const listGate = new Promise<{items: Dict[]; next: string | null}>(res => { resolveList = res; });
  let state = templatesInitialState("slow-proj", "template");
  let dispatchCount = 0;
  const client = stubTemplatesClient({
    listTemplates: async (_p, q) => { capturedSignal = q?.signal; return listGate; },
    listMethods: async () => ({items: [], next: null}),
    listPresets: async () => ({items: [], next: null}),
    listEvalProtocols: async () => ({items: [], next: null}),
    methodCatalog: async () => ({methods: []}),
    methodPresets: async () => ({items: []}),
    methodFormContract: async () => ({}),
    evalFormContract: async () => ({}),
    chatView: async (p, s) => ({project_id: p, session_id: s, messages: [], draft: null, warning: null, execution_started: false, training_authorized: false}),
  });
  const c = createTemplatesController({
    project: "slow-proj", client, getState: () => state,
    dispatch: a => { dispatchCount += 1; state = templatesReducer(state, a); },
  });
  const p = c.refresh();
  assert.ok(capturedSignal, "list request carries AbortSignal");
  c.dispose();
  assert.equal(capturedSignal!.aborted, true, "dispose aborts in-flight HTTP signal");
  const beforeLate = dispatchCount;
  resolveList({items: [], next: null});
  await p;
  await new Promise(r => setTimeout(r, 0));
  assert.equal(dispatchCount, beforeLate, "no dispatch after dispose");

  // Reducer epoch guard ignores stale epoch list success.
  const base = templatesInitialState("p1", "template");
  const reset = templatesReducer(base, {type: "reset/project", project: "p2", epoch: 2, initialTab: "template"});
  const stale = templatesReducer(reset, {type: "list/success", which: "templates", items: [buildTemplatePayload(defaultTemplateProposal("p1"), {projectId: "p1"})], next: null, epoch: 1});
  assert.equal(stale.templates.items.length, 0);
});

test("方法参数表单与 Chat proposal 同步、导出往返 importJson 幂等共享", async () => {
  const h = createHarness();
  await h.controller.refreshSchema("method");
  assert.ok(h.tab("method").methodSchema, "method schema loaded");
  h.controller.patchProposal("method", {parameters: {learning_rate: 0.0005, warmup_ratio: 0.1, warmup_steps: 10}});
  assert.equal(await h.controller.saveCurrent("method"), false);
  assert.ok(h.tab("method").methodSchema && !h.tab("method").methodSchema!.config_valid, "conflict surfaced in schema");
  h.controller.patchProposal("method", {parameters: {learning_rate: 0.0005, warmup_ratio: 0, warmup_steps: 0}});
  assert.equal(await h.controller.saveCurrent("method"), true);

  // Template export-style payload -> sanitize strips hygiene fields before validation -> import roundtrip shares Chat.
  const dirtyTpl = buildTemplatePayload({...defaultTemplateProposal(PID, "roundtrip-tpl")}, {projectId: PID});
  (dirtyTpl.metadata as Dict).model_path = "/mnt/models/student";
  (dirtyTpl as Dict).auto_promote = true;
  const cleanRes = sanitizeTemplateForSave(dirtyTpl);
  assert.equal(cleanRes.removed.length >= 2, true);
  assert.ok(!JSON.stringify(cleanRes.template).includes("/mnt/models"));

  assert.equal(await h.controller.importJson("template", JSON.stringify(cleanRes.template)), true);
  assert.equal(h.tab("template").proposal.template_id, "roundtrip-tpl");
  assert.equal(await h.controller.syncDraft("template"), true);
  assert.equal(h.tab("template").chatDraft?.proposal.template_id, "roundtrip-tpl");
});

// ---------------------------------------------------------------------------
// 8. HTTP client wire contract (URLs, headers, bodies, project/digest guards)
// ---------------------------------------------------------------------------

function jsonRes(body: unknown, status = 200, contentType = "application/json"): Response {
  return {
    ok: status >= 200 && status < 300, status,
    headers: {get: (name: string) => (name.toLowerCase() === "content-type" ? contentType : null)},
    json: async () => body,
  } as unknown as Response;
}

test("HTTP client：受控路由、JSON Content-Type、请求体包装与跨项目/权限拒绝", async () => {
  const seen: Array<{url: string; init?: RequestInit}> = [];
  let nextBody: unknown = {};
  let nextStatus = 200;
  const fetcher = (async (url: string | URL | Request, init?: RequestInit) => {
    seen.push({url: String(url), init});
    return jsonRes(nextBody, nextStatus);
  }) as unknown as typeof fetch;
  const http = createTemplatesClient(fetcher);

  const tpl = {...buildTemplatePayload(defaultTemplateProposal(PID, "t_http"), {projectId: PID}), digest: D1};
  nextBody = {
    valid: true, diagnostics: [], errors: [], warnings: [], field_errors: [], dag: {schema: "xmodel.r6.compiled-dag.v1", project_id: PID, template_id: "t_http", nodes: [{id: "baseline"}], edges: [], order: ["baseline"], levels: [["baseline"]]},
    order: ["baseline"], levels: [["baseline"]], template_digest: D1, template_ref: {project_id: PID, kind: "template", id: "t_http", revision: 1, digest: D1},
    dag_digest: D2, graph_digest: D2, runnable: false, training_authorized: false, autostart: false,
  };
  const vr = await http.validateTemplate(PID, tpl);
  assert.equal(vr.valid, true);
  assert.equal(seen[0].url, `/api/v1/projects/${PID}/templates/validate`);
  assert.equal(seen[0].init?.method, "POST");
  assert.match(String((seen[0].init?.headers as Dict)["Content-Type"]), /application\/json/);
  assert.deepEqual(JSON.parse(String(seen[0].init?.body)), {template: tpl, strict: true});

  // Save template sends {template, expected_revision} and verifies project/id.
  nextBody = {...tpl, ref: {project_id: PID, kind: "template", id: "t_http", revision: 2, digest: D2}, revision: 2, runnable: false, training_authorized: false};
  const saved = await http.saveTemplate(PID, {template: tpl, expected_revision: 1});
  assert.equal(saved.revision, 2);
  const saveCall = seen[seen.length - 1];
  assert.equal(saveCall.url, `/api/v1/projects/${PID}/templates`);
  assert.deepEqual(JSON.parse(String(saveCall.init?.body)), {template: tpl, expected_revision: 1});

  // Cross-project template response rejected.
  nextBody = {...saved, project_id: "evil_proj"};
  await assert.rejects(() => http.saveTemplate(PID, {template: tpl}), /跨项目|project/i);

  // Method & preset save bodies.
  nextBody = {project_id: PID, method_id: "lora_sft", revision: 1, dimensions: {}, digest: D1, ref: {project_id: PID, kind: "method", id: "lora_sft", revision: 1, digest: D1}, runnable: false, training_authorized: false};
  await http.saveMethod(PID, {method_revision: nextBody, expected_revision: 0});
  assert.equal(seen[seen.length - 1].url, `/api/v1/projects/${PID}/methods`);
  assert.ok("method_revision" in JSON.parse(String(seen[seen.length - 1].init?.body)));

  nextBody = builtinPreset(PID, "p1", "lora_sft", {rank: 8});
  await http.savePreset(PID, {preset: nextBody, expected_revision: 0});
  assert.equal(seen[seen.length - 1].url, `/api/v1/projects/${PID}/presets`);
  assert.ok("preset" in JSON.parse(String(seen[seen.length - 1].init?.body)));

  // DELETE chat cancel carries application/json and {} body for origin_guard middleware.
  nextBody = {project_id: PID, session_id: "s1", messages: [], draft: null, warning: null, execution_started: false, training_authorized: false};
  await http.chatCancel(PID, "s1", "key_1");
  const delCall = seen[seen.length - 1];
  assert.equal(delCall.init?.method, "DELETE");
  assert.equal(delCall.url, `/api/v1/projects/${PID}/chats/s1/requests/key_1`);
  assert.match(String((delCall.init?.headers as Dict)["Content-Type"]), /application\/json/);

  // Executable authority claim in response rejected.
  nextBody = {...saved, project_id: PID, runnable: true};
  await assert.rejects(() => http.getTemplate(PID, "t_http"), /权限|执行/);

  // HTTP 400 from strict validate with diagnostics/field_errors becomes non-raising valid:false.
  nextStatus = 400;
  nextBody = {detail: "cycle", field_errors: [{field: "depends_on", reason: "cycle", code: "DEPENDENCY_CYCLE"}]};
  const vrBad = await http.validateTemplate(PID, tpl);
  assert.equal(vrBad.valid, false);
  assert.equal(vrBad.errors.length, 1);
  assert.equal(vrBad.errors[0].code, "DEPENDENCY_CYCLE");
});
