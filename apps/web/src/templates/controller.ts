/**
 * R6 05B reducer + controller: four tabs sharing DraftRevision proposals with forms.
 *
 * Invariants enforced here:
 * - Local form edits update shared `proposal` immediately and never get wiped by
 *   slow async responses, 409 version conflicts, LLM timeouts or failed validation.
 * - Entity save is append-only version derivation (`revision = base + 1`,
 *   `parent`/`parent_digest` pin the base ref, `expected_revision` guards the store
 *   current pointer). Modifying a saved version never mutates it in place.
 * - Pre-save validation MUST succeed on the exact (sanitized for template) payload
 *   before any save endpoint is called. Validation failure never calls save.
 * - Conflict paths keep local draft intact and offer explicit rebase-derive save or
 *   explicit server-reload (never silent overwrite).
 * - All async work is bound to project epoch and AbortController, released on dispose.
 */
import type {DeMessage} from "../elements/index.tsx";
import {
  CAPABILITY_CATALOG, DIMENSION_LABELS, DIMENSIONS, FIELD_DIMENSION, METHOD_FIELD_META,
} from "./catalog.ts";
import {TemplateHttpError, extractExpectedCurrent, isHttpStatus} from "./client.ts";
import type {TemplatesClient} from "./client.ts";
import {
  addTemplateNode, addTemplateSlot, applySourceDraftHints, buildEvalMethodPayload,
  buildMethodRevisionPayload, buildPresetPayload, buildSelectionPolicyPayload, buildTemplatePayload,
  cleanChatProposal, connectInputPort, defaultProposal, defaultSessionForTab, duplicateProposalWithNewId,
  edgesArray, importJsonToProposal, mergeServerChatProposal, nodesArray, normalizeProposalForTab,
  normalizeTemplateProposal, proposalFromSavedRecord, removeTemplateEdge, removeTemplateNode,
  removeTemplateSlot, renameTemplateNode, sanitizeEntityId, sanitizeTemplateForSave, updateTemplateNode,
  upsertTemplateEdge, withTemplateNodesAndEdges, dedupeEdges, slotPortSpec,
} from "./model.ts";
import {
  CHAT_INTENT_BY_TAB, isHex64, isObj, refFromRecord, TAB_LABELS,
} from "./types.ts";
import type {
  ChatDraft, ChatMessage, ChatView, DesignerTab, Dict, EntityRef, EvalSchemaView,
  FieldIssue, MethodSchemaView, TemplateValidationResult,
} from "./types.ts";
import {validateEvalLocal, validateMethodLocal, validatePresetLocal, validateTemplateLocal} from "./validate.ts";

export type ConflictInfo = {
  kind: "chat" | "save" | "chat_send" | "confirm";
  message: string;
  expectedRevision: number | null;
  serverRevision: number | null;
};

export type TabDraftState = {
  tab: DesignerTab;
  sessionId: string;
  intent: string;
  proposal: Dict;
  chatDraft: ChatDraft | null;
  messages: ChatMessage[];
  chatLoaded: boolean;
  baseRef: EntityRef | null;
  baseProtocolId: string | null;
  storeRevision: number;
  lastSaved: Dict | null;
  dirty: boolean;
  modifiedFromBase: boolean;
  editSeq: number;
  syncing: boolean;
  validating: boolean;
  saving: boolean;
  schemaLoading: boolean;
  chatLoading: boolean;
  validationStale: boolean;
  schemaStale: boolean;
  validation: TemplateValidationResult | null;
  methodSchema: MethodSchemaView | null;
  evalSchema: EvalSchemaView | null;
  conflict: ConflictInfo | null;
  notice: string | null;
  error: string | null;
  selectedNodeId: string | null;
};

export type ResourceListState = {
  items: Dict[];
  next: string | null;
  loading: boolean;
  error: string | null;
  unavailable: boolean;
};

export type TemplatesState = {
  project: string | null;
  epoch: number;
  activeTab: DesignerTab;
  tabs: Record<DesignerTab, TabDraftState>;
  templates: ResourceListState;
  methods: ResourceListState & {catalog: Dict[]; catalogError: string | null};
  presets: ResourceListState & {builtin: Dict[]};
  protocols: ResourceListState;
  formContracts: {method: Dict | null; eval: Dict | null};
};

const ALL_TABS: DesignerTab[] = ["template", "method", "evaluation", "preset"];

function initialTabState(tab: DesignerTab): TabDraftState {
  const proposal = defaultProposal(tab);
  const firstNode = Array.isArray(proposal.nodes) && isObj(proposal.nodes[0]) ? String(proposal.nodes[0].id) : null;
  return {
    tab,
    sessionId: defaultSessionForTab(tab),
    intent: CHAT_INTENT_BY_TAB[tab],
    proposal,
    chatDraft: null,
    messages: [],
    chatLoaded: false,
    baseRef: null,
    baseProtocolId: null,
    storeRevision: 0,
    lastSaved: null,
    dirty: true,
    modifiedFromBase: false,
    editSeq: 0,
    syncing: false,
    validating: false,
    saving: false,
    schemaLoading: false,
    chatLoading: false,
    validationStale: false,
    schemaStale: false,
    validation: null,
    methodSchema: null,
    evalSchema: null,
    conflict: null,
    notice: null,
    error: null,
    selectedNodeId: firstNode,
  };
}

export function templatesInitialState(project: string | null, initialTab: DesignerTab = "template"): TemplatesState {
  return {
    project,
    epoch: 0,
    activeTab: initialTab,
    tabs: {
      template: initialTabState("template"),
      method: initialTabState("method"),
      evaluation: initialTabState("evaluation"),
      preset: initialTabState("preset"),
    },
    templates: {items: [], next: null, loading: false, error: null, unavailable: false},
    methods: {items: [], next: null, loading: false, error: null, unavailable: false, catalog: [], catalogError: null},
    presets: {items: [], next: null, loading: false, error: null, unavailable: false, builtin: []},
    protocols: {items: [], next: null, loading: false, error: null, unavailable: false},
    formContracts: {method: null, eval: null},
  };
}

export type TemplatesAction =
  | {type: "reset/project"; project: string | null; epoch: number; initialTab?: DesignerTab}
  | {type: "tab/set"; tab: DesignerTab}
  | {type: "tab/flag"; tab: DesignerTab; flags: Partial<Pick<TabDraftState, "syncing" | "validating" | "saving" | "schemaLoading" | "chatLoading" | "chatLoaded" | "validationStale" | "schemaStale">>}
  | {type: "proposal/set"; tab: DesignerTab; proposal: Dict; selectedNodeId?: string | null; notice?: string | null}
  | {type: "proposal/meta"; tab: DesignerTab; notice?: string | null; error?: string | null; conflict?: ConflictInfo | null}
  | {type: "node/select"; nodeId: string | null}
  | {type: "session/change"; tab: DesignerTab; sessionId: string}
  | {type: "chat/loaded"; tab: DesignerTab; view: ChatView; force?: boolean; epoch: number}
  | {type: "sync/success"; tab: DesignerTab; view: ChatView; proposal: Dict; expectedEditSeq: number; epoch: number; notice?: string}
  | {type: "sync/error"; tab: DesignerTab; error: string | null; notice?: string | null; conflict?: ConflictInfo | null; epoch: number}
  | {type: "chat/messages-only"; tab: DesignerTab; view: ChatView; conflict?: ConflictInfo | null; error?: string | null; proposal?: Dict; epoch: number}
  | {type: "chat/applied"; tab: DesignerTab; view: ChatView; proposal: Dict; editSeqAtStart: number; epoch: number; notice?: string; resetLineage?: boolean; baseRef?: EntityRef | null; storeRevision?: number; baseProtocolId?: string | null}
  | {type: "open/record"; tab: DesignerTab; record: Dict; proposal: Dict; baseRef: EntityRef | null; storeRevision: number; baseProtocolId: string | null; notice?: string}
  | {type: "duplicate/local"; tab: DesignerTab; proposal: Dict; newId: string}
  | {type: "validate/result"; tab: DesignerTab; validation?: TemplateValidationResult; methodSchema?: MethodSchemaView; evalSchema?: EvalSchemaView; editSeqAtStart: number; epoch: number}
  | {type: "validate/error"; tab: DesignerTab; error: string; epoch: number}
  | {type: "schema/success"; tab: DesignerTab; methodSchema?: MethodSchemaView | null; evalSchema?: EvalSchemaView | null; editSeqAtStart: number; epoch: number}
  | {type: "save/success"; tab: DesignerTab; record: Dict; baseRef: EntityRef | null; storeRevision: number; baseProtocolId?: string | null; editSeqAtStart: number; epoch: number; notice: string; methodSchema?: MethodSchemaView | null; evalSchema?: EvalSchemaView | null; validation?: TemplateValidationResult | null}
  | {type: "save/error"; tab: DesignerTab; error: string | null; notice?: string | null; conflict?: ConflictInfo | null; epoch: number}
  | {type: "rebase/chat"; tab: DesignerTab; view: ChatView; epoch: number}
  | {type: "rebase/save-target"; tab: DesignerTab; baseRef: EntityRef | null; storeRevision: number; baseProtocolId?: string | null; epoch: number}
  | {type: "list/start"; which: "templates" | "methods" | "presets" | "protocols"; epoch: number}
  | {type: "list/success"; which: "templates" | "methods" | "presets" | "protocols"; items: Dict[]; next: string | null; epoch: number}
  | {type: "list/error"; which: "templates" | "methods" | "presets" | "protocols"; error: string | null; unavailable?: boolean; epoch: number}
  | {type: "catalog/methods"; catalog: Dict[]; error?: string | null; epoch: number}
  | {type: "presets/builtin"; items: Dict[]; epoch: number}
  | {type: "contracts/set"; method?: Dict; eval?: Dict; epoch: number};

function patchTab(state: TemplatesState, tab: DesignerTab, patch: Partial<TabDraftState>): TemplatesState {
  return {...state, tabs: {...state.tabs, [tab]: {...state.tabs[tab], ...patch}}};
}

function upsertCurrentItem(items: Dict[], record: Dict, idKey: string): Dict[] {
  const id = String(record[idKey] ?? record.id ?? "");
  const filtered = items.filter(item => String(item[idKey] ?? item.id ?? "") !== id);
  return id ? [record, ...filtered] : items;
}

export function templatesReducer(state: TemplatesState, action: TemplatesAction): TemplatesState {
  switch (action.type) {
    case "reset/project": {
      const next = templatesInitialState(action.project, action.initialTab ?? state.activeTab);
      return {...next, epoch: action.epoch};
    }
    case "tab/set":
      return {...state, activeTab: action.tab};
    case "tab/flag":
      return patchTab(state, action.tab, action.flags);
    case "proposal/set": {
      const t = state.tabs[action.tab];
      const proposal = action.proposal;
      const nodes = Array.isArray(proposal.nodes) ? proposal.nodes.filter(isObj) : [];
      let selectedNodeId = action.selectedNodeId !== undefined ? action.selectedNodeId : t.selectedNodeId;
      if (action.tab === "template") {
        const ids = new Set(nodes.map(n => String(n.id)));
        if (selectedNodeId && !ids.has(selectedNodeId)) selectedNodeId = nodes.length ? String(nodes[0].id) : null;
        else if (!selectedNodeId && nodes.length) selectedNodeId = String(nodes[0].id);
      }
      return patchTab(state, action.tab, {
        proposal,
        selectedNodeId,
        editSeq: t.editSeq + 1,
        dirty: true,
        modifiedFromBase: true,
        validationStale: action.tab === "template" ? true : t.validationStale,
        schemaStale: true,
        ...(action.notice !== undefined ? {notice: action.notice} : {}),
        error: null,
      });
    }
    case "proposal/meta": {
      return patchTab(state, action.tab, {
        ...(action.notice !== undefined ? {notice: action.notice} : {}),
        ...(action.error !== undefined ? {error: action.error} : {}),
        ...(action.conflict !== undefined ? {conflict: action.conflict} : {}),
      });
    }
    case "node/select":
      return state.tabs.template.selectedNodeId === action.nodeId ? state : patchTab(state, "template", {selectedNodeId: action.nodeId});
    case "session/change":
      return patchTab(state, action.tab, {
        sessionId: action.sessionId, chatDraft: null, messages: [], chatLoaded: false,
        notice: null, error: null,
      });
    case "chat/loaded": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      const adopt = (action.force === true || !t.dirty) && action.view.draft !== null;
      const nextProposal = adopt && action.view.draft
        ? normalizeProposalForTab(action.tab, action.view.draft.proposal, t.proposal)
        : t.proposal;
      const firstNode = Array.isArray(nextProposal.nodes) && isObj(nextProposal.nodes[0]) ? String(nextProposal.nodes[0].id) : t.selectedNodeId;
      return patchTab(state, action.tab, {
        chatLoaded: true,
        chatLoading: false,
        messages: action.view.messages,
        chatDraft: action.view.draft ?? t.chatDraft,
        ...(adopt ? {
          proposal: nextProposal,
          dirty: false,
          validationStale: true,
          schemaStale: true,
          selectedNodeId: action.tab === "template" ? firstNode : t.selectedNodeId,
        } : {}),
        notice: action.view.warning
          ? `Chat 警告：${action.view.warning}；手工草案已保留。`
          : (adopt ? `已从 Chat 恢复共享草案 revision ${action.view.draft?.revision}（${action.view.draft?.state}）。` : t.notice),
        error: null,
      });
    }
    case "sync/success": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      const stillCurrent = t.editSeq === action.expectedEditSeq;
      const draft = action.view.draft;
      return patchTab(state, action.tab, {
        syncing: false,
        chatLoaded: true,
        messages: action.view.messages,
        chatDraft: draft ?? t.chatDraft,
        ...(stillCurrent ? {proposal: action.proposal, dirty: false} : {}),
        conflict: t.conflict && (t.conflict.kind === "chat" || t.conflict.kind === "confirm") ? null : t.conflict,
        notice: action.notice ?? (draft
          ? `表单与 Chat 共享草案已同步为 DraftRevision r${draft.revision}（${draft.state}）；未授予执行权限。`
          : "已同步。"),
        error: null,
      });
    }
    case "sync/error": {
      if (action.epoch !== state.epoch) return state;
      return patchTab(state, action.tab, {
        syncing: false,
        ...(action.error !== undefined ? {error: action.error} : {}),
        ...(action.notice !== undefined ? {notice: action.notice} : {}),
        ...(action.conflict !== undefined ? {conflict: action.conflict} : {}),
      });
    }
    case "chat/messages-only": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      return patchTab(state, action.tab, {
        chatLoading: false,
        messages: action.view.messages,
        chatDraft: action.view.draft ?? t.chatDraft,
        chatLoaded: true,
        ...(action.proposal ? {proposal: action.proposal, dirty: true, modifiedFromBase: true} : {}),
        ...(action.conflict !== undefined ? {conflict: action.conflict} : {}),
        ...(action.error !== undefined ? {error: action.error} : {}),
      });
    }
    case "chat/applied": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      const canApply = t.editSeq === action.editSeqAtStart;
      const firstNode = Array.isArray(action.proposal.nodes) && isObj(action.proposal.nodes[0]) ? String(action.proposal.nodes[0].id) : null;
      return patchTab(state, action.tab, {
        chatLoading: false,
        chatLoaded: true,
        messages: action.view.messages,
        chatDraft: action.view.draft ?? t.chatDraft,
        ...(canApply ? {
          proposal: action.proposal,
          dirty: false,
          modifiedFromBase: true,
          validationStale: true,
          schemaStale: true,
          ...(action.tab === "template" ? {selectedNodeId: firstNode} : {}),
        } : {}),
        ...(action.resetLineage ? {baseRef: action.baseRef ?? null, storeRevision: action.storeRevision ?? 0, lastSaved: null, baseProtocolId: action.baseProtocolId ?? null} : {}),
        ...(action.baseRef && !action.resetLineage ? {baseRef: action.baseRef} : {}),
        ...(action.storeRevision !== undefined && !action.resetLineage ? {storeRevision: action.storeRevision} : {}),
        conflict: t.conflict && (t.conflict.kind === "chat" || t.conflict.kind === "chat_send" || t.conflict.kind === "confirm") ? null : t.conflict,
        notice: action.notice ?? (action.view.warning
          ? `模型侧提示 ${action.view.warning}：已保留并合并本地共享草案（未丢失结构），草案 revision r${action.view.draft?.revision ?? "?"}。`
          : `Chat 草案与表单已共用同一 proposal（DraftRevision r${action.view.draft?.revision ?? "?"}，确认/保存不授予执行授权）。`),
        error: null,
      });
    }
    case "open/record": {
      const t = state.tabs[action.tab];
      const nodes = Array.isArray(action.proposal.nodes) ? action.proposal.nodes.filter(isObj) : [];
      return patchTab(state, action.tab, {
        proposal: action.proposal,
        baseRef: action.baseRef,
        storeRevision: action.storeRevision,
        baseProtocolId: action.baseProtocolId,
        modifiedFromBase: false,
        dirty: true,
        editSeq: t.editSeq + 1,
        validationStale: true,
        schemaStale: true,
        conflict: null,
        error: null,
        selectedNodeId: action.tab === "template" ? (nodes.length ? String(nodes[0].id) : null) : t.selectedNodeId,
        notice: action.notice ?? `已载入 ${TAB_LABELS[action.tab]} 版本到共享表单草案（保存将派生新 revision）；点击「同步草案到 Chat」可写入 Chat 版本链。`,
      });
    }
    case "duplicate/local":
      return patchTab(state, action.tab, {
        proposal: action.proposal,
        baseRef: null,
        storeRevision: 0,
        baseProtocolId: null,
        lastSaved: null,
        modifiedFromBase: true,
        dirty: true,
        editSeq: state.tabs[action.tab].editSeq + 1,
        validationStale: true,
        schemaStale: true,
        conflict: null,
        error: null,
        selectedNodeId: Array.isArray(action.proposal.nodes) && isObj(action.proposal.nodes[0]) ? String(action.proposal.nodes[0].id) : null,
        notice: `已复制为新 ID「${action.newId}」的独立草案（revision 1，不覆盖原对象）；编辑后点击保存将先校验再创建。`,
      });
    case "validate/result": {
      if (action.epoch !== state.epoch) return state;
      return patchTab(state, action.tab, {
        validating: false,
        ...(action.validation ? {validation: action.validation, validationStale: false} : {}),
        ...(action.methodSchema !== undefined ? {methodSchema: action.methodSchema, schemaStale: state.tabs[action.tab].editSeq !== action.editSeqAtStart} : {}),
        ...(action.evalSchema !== undefined ? {evalSchema: action.evalSchema, schemaStale: state.tabs[action.tab].editSeq !== action.editSeqAtStart} : {}),
      });
    }
    case "validate/error":
      if (action.epoch !== state.epoch) return state;
      return patchTab(state, action.tab, {validating: false, schemaLoading: false, error: action.error});
    case "schema/success": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      return patchTab(state, action.tab, {
        schemaLoading: false,
        ...(action.methodSchema !== undefined ? {methodSchema: action.methodSchema} : {}),
        ...(action.evalSchema !== undefined ? {evalSchema: action.evalSchema} : {}),
        schemaStale: t.editSeq !== action.editSeqAtStart,
      });
    }
    case "save/success": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      const changedDuringSave = t.editSeq !== action.editSeqAtStart;
      let next: TemplatesState = patchTab(state, action.tab, {
        saving: false,
        baseRef: action.baseRef,
        storeRevision: action.storeRevision,
        baseProtocolId: action.baseProtocolId !== undefined ? action.baseProtocolId : t.baseProtocolId,
        lastSaved: action.record,
        modifiedFromBase: changedDuringSave,
        conflict: t.conflict && t.conflict.kind === "save" ? null : t.conflict,
        notice: action.notice + (changedDuringSave ? "（保存期间您又有新的修改，已保留并可继续派生下一版本）" : ""),
        error: null,
        ...(action.methodSchema !== undefined ? {methodSchema: action.methodSchema, schemaStale: changedDuringSave} : {}),
        ...(action.evalSchema !== undefined ? {evalSchema: action.evalSchema, schemaStale: changedDuringSave} : {}),
        ...(action.validation !== undefined ? {validation: action.validation, validationStale: changedDuringSave} : {}),
      });
      if (action.tab === "template") next = {...next, templates: {...next.templates, items: upsertCurrentItem(next.templates.items, action.record, "template_id"), unavailable: false}};
      else if (action.tab === "method") next = {...next, methods: {...next.methods, items: upsertCurrentItem(next.methods.items, action.record, "method_id")}};
      else if (action.tab === "preset") next = {...next, presets: {...next.presets, items: upsertCurrentItem(next.presets.items, action.record, "preset_id")}};
      else next = {...next, protocols: {...next.protocols, items: upsertCurrentItem(next.protocols.items, action.record, "id")}};
      return next;
    }
    case "save/error": {
      if (action.epoch !== state.epoch) return state;
      return patchTab(state, action.tab, {
        saving: false,
        validating: false,
        ...(action.error !== undefined ? {error: action.error} : {}),
        ...(action.notice !== undefined ? {notice: action.notice} : {}),
        ...(action.conflict !== undefined ? {conflict: action.conflict} : {}),
      });
    }
    case "rebase/chat": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      return patchTab(state, action.tab, {
        chatDraft: action.view.draft ?? t.chatDraft,
        messages: action.view.messages,
        chatLoaded: true,
        dirty: true,
        conflict: null,
        notice: "已对齐 Chat 最新 revision，本地草案内容未做任何改动；现在同步将派生新的 DraftRevision。",
      });
    }
    case "rebase/save-target": {
      if (action.epoch !== state.epoch) return state;
      const t = state.tabs[action.tab];
      return patchTab(state, action.tab, {
        baseRef: action.baseRef,
        storeRevision: action.storeRevision,
        baseProtocolId: action.baseProtocolId !== undefined ? action.baseProtocolId : t.baseProtocolId,
        notice: "已对齐存储最新基线版本，本地草案修改完整保留；正在派生下一版本…",
      });
    }
    case "list/start":
      if (action.epoch !== state.epoch) return state;
      return {...state, [action.which]: {...state[action.which], loading: true}};
    case "list/success":
      if (action.epoch !== state.epoch) return state;
      return {...state, [action.which]: {...state[action.which], items: action.items, next: action.next, loading: false, error: null, unavailable: false}};
    case "list/error":
      if (action.epoch !== state.epoch) return state;
      return {...state, [action.which]: {
        ...state[action.which],
        loading: false,
        items: state[action.which].items,
        error: action.unavailable ? null : action.error,
        unavailable: action.unavailable === true,
      }};
    case "catalog/methods":
      if (action.epoch !== state.epoch) return state;
      return {...state, methods: {...state.methods, catalog: action.catalog, catalogError: action.error ?? null}};
    case "presets/builtin":
      if (action.epoch !== state.epoch) return state;
      return {...state, presets: {...state.presets, builtin: action.items}};
    case "contracts/set":
      if (action.epoch !== state.epoch) return state;
      return {...state, formContracts: {
        method: action.method ?? state.formContracts.method,
        eval: action.eval ?? state.formContracts.eval,
      }};
    default:
      return state;
  }
}

// ---------------------------------------------------------------------------
// Pure derived selectors / save planning
// ---------------------------------------------------------------------------

export function localDiagnosticsForTab(state: TemplatesState, tab: DesignerTab) {
  const t = state.tabs[tab];
  const pid = state.project ?? "default";
  if (tab === "template") {
    const vr = validateTemplateLocal(t.proposal, pid);
    return {valid: vr.valid, diagnostics: vr.errors.concat(vr.warnings), order: vr.order, levels: vr.levels};
  }
  const list = tab === "method" ? validateMethodLocal(t.proposal, pid)
    : tab === "preset" ? validatePresetLocal(t.proposal)
    : validateEvalLocal(t.proposal);
  return {valid: list.length === 0, diagnostics: list, order: [] as string[], levels: [] as string[][]};
}

export type SavePlan = {
  id: string;
  protocolId: string | null;
  revision: number;
  expectedRevision: number;
  parent: EntityRef | Dict | null;
  parentDigest: string | null;
  unchangedSinceSave: boolean;
};

export function targetSavePlan(t: TabDraftState): SavePlan {
  if (t.tab === "template") {
    const targetId = String(t.proposal.template_id ?? "");
    const sameLineage = t.baseRef !== null && t.baseRef.id === targetId && t.storeRevision === t.baseRef.revision;
    if (sameLineage) {
      return {
        id: targetId, protocolId: null, revision: t.storeRevision + 1, expectedRevision: t.storeRevision,
        parent: t.baseRef, parentDigest: null, unchangedSinceSave: t.lastSaved !== null && !t.modifiedFromBase,
      };
    }
    const explicitParent = isObj(t.proposal.parent) && t.proposal.parent.id === targetId ? t.proposal.parent as Dict : null;
    const rev = explicitParent && Number.isInteger(t.proposal.revision) && (t.proposal.revision as number) >= 1
      ? t.proposal.revision as number : 1;
    return {id: targetId, protocolId: null, revision: rev, expectedRevision: 0, parent: explicitParent, parentDigest: null, unchangedSinceSave: false};
  }
  if (t.tab === "method") {
    const targetId = String(t.proposal.method_id ?? "");
    const sameLineage = t.baseRef !== null && t.baseRef.id === targetId && t.storeRevision === t.baseRef.revision;
    return {
      id: targetId, protocolId: null,
      revision: sameLineage ? t.storeRevision + 1 : 1,
      expectedRevision: sameLineage ? t.storeRevision : 0,
      parent: null,
      parentDigest: sameLineage && t.baseRef ? t.baseRef.digest : null,
      unchangedSinceSave: sameLineage && t.lastSaved !== null && !t.modifiedFromBase,
    };
  }
  if (t.tab === "preset") {
    const targetId = String(t.proposal.preset_id ?? "");
    const sameLineage = t.baseRef !== null && t.baseRef.id === targetId && t.storeRevision === t.baseRef.revision;
    return {
      id: targetId, protocolId: null,
      revision: sameLineage ? t.storeRevision + 1 : 1,
      expectedRevision: sameLineage ? t.storeRevision : 0,
      parent: null,
      parentDigest: null,
      unchangedSinceSave: sameLineage && t.lastSaved !== null && !t.modifiedFromBase,
    };
  }
  const protocolId = t.baseProtocolId ?? String(t.proposal.method_id ?? "custom-eval");
  const hasBase = t.baseProtocolId !== null && t.storeRevision >= 1;
  return {
    id: String(t.proposal.method_id ?? protocolId), protocolId,
    revision: hasBase ? t.storeRevision + 1 : 1,
    expectedRevision: hasBase ? t.storeRevision : 0,
    parent: null, parentDigest: null,
    unchangedSinceSave: hasBase && t.lastSaved !== null && !t.modifiedFromBase,
  };
}

function fallbackMethodSchema(projectId: string, proposal: Dict, fieldErrors: FieldIssue[] = []): MethodSchemaView {
  const params = isObj(proposal.parameters) ? proposal.parameters : {};
  return {
    project_id: projectId,
    method_id: String(proposal.method_id ?? "custom-method"),
    title: String(proposal.title ?? proposal.method_id ?? ""),
    revision: 1,
    method_revision: 1,
    method_digest: "0".repeat(64),
    method_ref: {project_id: projectId, kind: "method", id: String(proposal.method_id ?? "custom-method"), revision: 1, digest: "0".repeat(64)},
    config_valid: false,
    parameters: {...params},
    all_values: {...params},
    method_defaults: {},
    dimensions: DIMENSIONS.map(d => ({
      key: d, label: DIMENSION_LABELS[d],
      fields: Object.entries(METHOD_FIELD_META).filter(([name]) => FIELD_DIMENSION[name] === d).map(([name, meta]) => ({
        name, field: name, label: meta.label, dimension: d, type: meta.type, widget: meta.widget,
        default: params[name] ?? "", value: params[name], options: meta.options ?? null, option_labels: {},
        editable: name !== "alpha" && name !== "dropout" && name !== "target_modules", visible: true,
        read_only: false, reason: "本地兜底字段视图（服务端结构校验未通过，字段错误见上）",
      })),
    })),
    field_errors: fieldErrors,
    conflicts: [],
    warnings: [],
    support_level: "UNKNOWN",
    adaptation_requirements: [],
    sources: [],
  } as unknown as MethodSchemaView;
}

export interface TemplatesActions {
  refresh(): Promise<void>;
  setActiveTab(tab: DesignerTab): Promise<void>;
  loadChat(tab: DesignerTab, opts?: {force?: boolean}): Promise<void>;
  setSessionId(tab: DesignerTab, sessionId: string, opts?: {force?: boolean}): Promise<void>;
  patchProposal(tab: DesignerTab, patch: Dict): void;
  setProposalField(tab: DesignerTab, field: string, value: unknown): void;
  setSessionLabelField(tab: DesignerTab, field: string, value: unknown): void;
  syncDraft(tab: DesignerTab): Promise<boolean>;
  confirmDraft(tab: DesignerTab): Promise<boolean>;
  sendChat(tab: DesignerTab, text: string, context?: {signal: AbortSignal}): Promise<DeMessage[]>;
  cancelCurrentChat(tab: DesignerTab, requestKey: string): Promise<void>;
  refreshSchema(tab: DesignerTab): Promise<boolean>;
  validateCurrent(tab: DesignerTab): Promise<boolean>;
  saveCurrent(tab: DesignerTab, opts?: {force?: boolean}): Promise<boolean>;
  resolveConflictDerive(tab: DesignerTab): Promise<boolean>;
  reloadFromServer(tab: DesignerTab): Promise<boolean>;
  dismissConflict(tab: DesignerTab): void;
  clearMessages(tab: DesignerTab): void;
  importJson(tab: DesignerTab, text: string): Promise<boolean>;
  importR41Preview(): Promise<boolean>;
  duplicateDraft(tab: DesignerTab, newId: string): void;
  openEntity(tab: DesignerTab, record: Dict, opts?: {builtin?: boolean}): void;
  pinProtocolToTemplate(protocolDigest?: string, role?: string): void;
  copyMethodParamsToPreset(): void;
  createFromSource(tab: "method" | "evaluation" | "preset", sourceText: string): Promise<boolean>;

  // Template graph editing intents (host sidebar)
  selectNode(nodeId: string | null): void;
  addNode(opts: {kind?: string; capability?: string; id?: string; title?: string}): string | null;
  updateNode(nodeId: string, patch: Dict): void;
  renameNode(oldId: string, newId: string): boolean;
  removeNode(nodeId: string): void;
  addEdge(source: string, target: string, conditional?: boolean): void;
  updateEdge(oldSource: string, oldTarget: string, next: {source: string; target: string; conditional?: boolean}): void;
  removeEdge(source: string, target: string): void;
  connectInput(targetNode: string, targetPort: string, sourceRef: string | null, conditional?: boolean): void;
  addSlot(slot: {name: string; type?: string; role?: string | null; view?: string | null; required?: boolean}): void;
  updateSlot(slotName: string, patch: {type?: string; role?: string | null; view?: string | null; required?: boolean}): void;
  removeSlot(slotName: string): void;
  bindNodeRef(nodeId: string, field: "method" | "preset", ref: Dict | null): void;
  setParameterSpec(name: string, spec: Dict | null): void;
  setNamedCondition(name: string, predicate: unknown): void;

  dispose(): void;
}

export type CreateTemplatesControllerOptions = {
  project: string | null;
  client: TemplatesClient;
  getState: () => TemplatesState;
  dispatch: (action: TemplatesAction) => void;
  objectiveRef?: EntityRef | null;
  requestKeyFactory?: () => string;
};

function isAbortError(err: unknown): boolean {
  return (err instanceof Error && (err.name === "AbortError" || /abort|取消/i.test(err.message))) || (isObj(err) && err.name === "AbortError");
}

function formatError(err: unknown, fallback: string): string {
  if (err instanceof TemplateHttpError) {
    const base = err.message;
    if (err.fieldErrors.length) {
      return base + "（字段：" + err.fieldErrors.map(f => `${f.field}: ${f.reason}${f.code ? ` [${f.code}]` : ""}`).join("；") + "）";
    }
    return base;
  }
  return err instanceof Error ? err.message : (err ? String(err) : fallback);
}

function formatMethodFailure(ms: MethodSchemaView): string {
  const parts: string[] = [];
  for (const f of ms.field_errors ?? []) parts.push(`${f.field}: ${f.reason}${f.code ? ` (${f.code})` : ""}`);
  for (const c of ms.conflicts ?? []) {
    if (!c.severity || c.severity === "ERROR") parts.push(`冲突 ${String(c.code ?? "")}: ${String(c.reason ?? "")}`);
  }
  return parts.join("；") || "方法参数组合存在冲突或超出范围";
}

function formatEvalFailure(es: EvalSchemaView): string {
  return (es.field_errors ?? []).map(f => `${f.field}: ${f.reason}${f.code ? ` (${f.code})` : ""}`).join("；") || "评测协议字段校验未通过";
}

export function createTemplatesController(options: CreateTemplatesControllerOptions): TemplatesActions {
  const {client, getState, dispatch, requestKeyFactory} = options;
  let disposed = false;
  const acByKey = new Map<string, AbortController>();
  const seqByKey = new Map<string, number>();
  const loadedContractKeys = new Set<string>();

  const rk = (): string => requestKeyFactory
    ? requestKeyFactory()
    : (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `req_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`);

  function beginOp(key: string, externalSignal?: AbortSignal) {
    acByKey.get(key)?.abort();
    const ac = new AbortController();
    acByKey.set(key, ac);
    const seq = (seqByKey.get(key) ?? 0) + 1;
    seqByKey.set(key, seq);
    const epoch = getState().epoch;
    let onExternal: (() => void) | null = null;
    if (externalSignal) {
      onExternal = () => ac.abort();
      if (externalSignal.aborted) ac.abort();
      else externalSignal.addEventListener("abort", onExternal, {once: true});
    }
    const isLatest = () => !disposed && seqByKey.get(key) === seq && getState().epoch === epoch;
    return {signal: ac.signal, seq, epoch, isLatest, isAborted: () => ac.signal.aborted};
  }

  function chatRefsFor(tab: DesignerTab): Dict[] {
    const projectId = getState().project;
    const out: Dict[] = [];
    const allowed = new Set(["objective", "model", "dataset", "template", "plan", "environment", "run"]);
    const candidates: Array<EntityRef | null | undefined> = [
      options.objectiveRef ?? null,
      tab === "template" ? getState().tabs.template.baseRef : null,
    ];
    for (const r of candidates) {
      if (!r || r.project_id !== projectId || !allowed.has(r.kind) || !isHex64(r.digest) ||
          !Number.isInteger(r.revision) || r.revision < 1 || !/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(r.id)) continue;
      if (out.some(x => x.kind === r.kind && x.id === r.id && x.revision === r.revision)) continue;
      if (out.length >= 32) break;
      out.push({project_id: r.project_id, kind: r.kind, id: r.id, revision: r.revision, digest: r.digest});
    }
    return out;
  }

  function requireProject(tab: DesignerTab): string | null {
    const p = getState().project;
    if (!p) {
      if (!disposed) dispatch({type: "proposal/meta", tab, error: "请先选择项目后再编辑或保存模板/方式/预设"});
      return null;
    }
    return p;
  }

  function setLocalProposal(tab: DesignerTab, proposal: Dict, opts?: {selectedNodeId?: string | null; notice?: string | null}) {
    if (disposed) return;
    dispatch({type: "proposal/set", tab, proposal, ...opts});
  }

  async function loadList(
    which: "templates" | "methods" | "presets" | "protocols",
    fn: (p: string, opts: {signal: AbortSignal}) => Promise<{items: Dict[]; next: string | null}>,
  ): Promise<void> {
    const p = getState().project;
    if (!p) return;
    const op = beginOp("list:" + which);
    dispatch({type: "list/start", which, epoch: op.epoch});
    try {
      const res = await fn(p, {signal: op.signal});
      if (!op.isLatest()) return;
      dispatch({type: "list/success", which, items: res.items, next: res.next, epoch: op.epoch});
    } catch (err) {
      if (!op.isLatest()) return;
      const unavailable = isHttpStatus(err, 404) || isHttpStatus(err, 405);
      dispatch({type: "list/error", which, error: unavailable ? null : formatError(err, "列表读取失败"), unavailable, epoch: op.epoch});
    }
  }

  async function refreshSchema(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    if (tab === "template") return validateCurrent("template");
    const t = getState().tabs[tab];
    const editSeqAtStart = t.editSeq;
    const op = beginOp("schema:" + tab);
    dispatch({type: "tab/flag", tab, flags: {schemaLoading: true}, });
    try {
      if (tab === "method") {
        const mp = buildMethodRevisionPayload(t.proposal, {
          projectId: p, revision: targetSavePlan(t).revision, parentDigest: targetSavePlan(t).parentDigest,
        });
        const ms = await client.methodSchema(p, {method_revision: mp, overrides: {}}, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "schema/success", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        return ms.config_valid;
      }
      if (tab === "preset") {
        const mid = String(t.proposal.method_id ?? "lora_sft");
        const targetMethodInput = resolveTargetMethodInput(getState(), p, mid);
        const probe = buildPresetPayload(t.proposal, {projectId: p, revision: targetSavePlan(t).revision, methodRevision: null, methodDigest: null});
        const ms = await client.methodSchema(p, {method_revision: targetMethodInput, preset: probe, overrides: {}}, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "schema/success", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        return ms.config_valid;
      }
      const es = await client.evalSchema(p, {
        eval_method: buildEvalMethodPayload(t.proposal, {projectId: p, revision: targetSavePlan(t).revision}),
        selection_policy: buildSelectionPolicyPayload(t.proposal, {projectId: p, revision: targetSavePlan(t).revision}),
      }, {signal: op.signal});
      if (!op.isLatest()) return false;
      dispatch({type: "schema/success", tab, evalSchema: es, editSeqAtStart, epoch: op.epoch});
      return es.config_valid && !!es.protocol_digest;
    } catch (err) {
      if (!op.isLatest()) return false;
      const fieldErrors = err instanceof TemplateHttpError ? err.fieldErrors : [];
      if (tab === "method" || tab === "preset") {
        dispatch({
          type: "schema/success", tab, editSeqAtStart, epoch: op.epoch,
          methodSchema: tab === "method" || !getState().tabs[tab].methodSchema
            ? fallbackMethodSchema(p, t.proposal, fieldErrors)
            : {...getState().tabs[tab].methodSchema!, config_valid: false, field_errors: fieldErrors.length ? fieldErrors : getState().tabs[tab].methodSchema!.field_errors},
        });
      } else {
        const prev = getState().tabs[tab].evalSchema;
        if (prev) {
          dispatch({type: "schema/success", tab, editSeqAtStart, epoch: op.epoch, evalSchema: {...prev, config_valid: false, field_errors: fieldErrors.length ? fieldErrors : prev.field_errors}});
        }
      }
      dispatch({type: "proposal/meta", tab, error: "配置编译未通过：" + formatError(err, "字段或结构不合法")});
      return false;
    }
  }

  function resolveTargetMethodInput(state: TemplatesState, projectId: string, methodId: string): Dict | string {
    const found = state.methods.items.find(m => String(m.method_id ?? m.id) === methodId);
    if (found && found.dimensions) return found;
    const mt = state.tabs.method;
    if (String(mt.proposal.method_id) === methodId) {
      return buildMethodRevisionPayload(mt.proposal, {projectId, revision: targetSavePlan(mt).revision, parentDigest: targetSavePlan(mt).parentDigest});
    }
    return methodId;
  }

  async function syncDraft(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    const t = getState().tabs[tab];
    const editSeqAtStart = t.editSeq;
    const {proposal: clean, stripped} = cleanChatProposal(tab, t.proposal);
    const op = beginOp("sync:" + tab);
    dispatch({type: "tab/flag", tab, flags: {syncing: true}});
    try {
      const view = t.chatDraft
        ? await client.draftEdit(p, t.sessionId, {expected_revision: t.chatDraft.revision, proposal: clean}, {signal: op.signal})
        : await client.chatImport(p, t.sessionId, {
          intent: t.intent, refs: chatRefsFor(tab), proposal: clean,
          text: `表单同步${TAB_LABELS[tab]}草案（手工表单与 Chat 共用同一 proposal）`, request_key: rk(),
        }, {signal: op.signal});
      if (!op.isLatest()) return false;
      if (!view.draft) throw new Error("同步响应缺少持久化草案 DraftRevision");
      const norm = normalizeProposalForTab(tab, view.draft.proposal, clean);
      const extra = stripped.length ? `（Chat 安全规则已剥离 ${stripped.length} 个执行权限字段：${stripped.slice(0, 4).join(",")}）` : "";
      dispatch({type: "sync/success", tab, view, proposal: norm, expectedEditSeq: editSeqAtStart, epoch: op.epoch, notice: `表单草案已写入 ChatStore DraftRevision r${view.draft.revision}（append-only 新草案行，未执行）。${extra}`});
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      if (op.isAborted() || isAbortError(err)) {
        dispatch({type: "sync/error", tab, error: null, notice: "同步已取消；本地草案保持不变。", epoch: op.epoch});
        return false;
      }
      const isConflict = isHttpStatus(err, 409);
      const conflict: ConflictInfo | null = isConflict ? {
        kind: "chat",
        message: formatError(err, "草案版本冲突"),
        expectedRevision: t.chatDraft?.revision ?? null,
        serverRevision: extractExpectedCurrent(err),
      } : null;
      dispatch({
        type: "sync/error", tab, epoch: op.epoch,
        error: isConflict ? null : "同步到 Chat 失败：" + formatError(err, "同步失败"),
        notice: isConflict ? "Chat 草案版本冲突：本地表单草案已完整保留，可点击下方「保留草案并派生新 DraftRevision」。" : undefined,
        conflict,
      });
      return false;
    }
  }

  async function confirmDraft(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    let t = getState().tabs[tab];
    if (t.dirty || !t.chatDraft) {
      const ok = await syncDraft(tab);
      if (!ok) return false;
      t = getState().tabs[tab];
      if (t.dirty || !t.chatDraft) return false;
    }
    if (!t.chatDraft) return false;
    const op = beginOp("confirm:" + tab);
    try {
      const view = await client.draftConfirm(p, t.sessionId, {expected_revision: t.chatDraft.revision}, {signal: op.signal});
      if (!op.isLatest()) return false;
      const norm = view.draft ? normalizeProposalForTab(tab, view.draft.proposal, t.proposal) : t.proposal;
      dispatch({
        type: "sync/success", tab, view, proposal: norm, expectedEditSeq: getState().tabs[tab].editSeq, epoch: op.epoch,
        notice: `草案已确认为 DraftRevision r${view.draft?.revision}（state=CONFIRMED）；确认不代表执行授权，不会启动训练。`,
      });
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      const isConflict = isHttpStatus(err, 409);
      dispatch({
        type: "sync/error", tab, epoch: op.epoch,
        error: isConflict ? null : "确认草案失败：" + formatError(err, "确认失败"),
        notice: isConflict ? "确认时发生版本冲突：本地草案已保留，未确认任何内容。" : undefined,
        conflict: isConflict ? {kind: "confirm", message: formatError(err, "版本冲突"), expectedRevision: t.chatDraft.revision, serverRevision: extractExpectedCurrent(err)} : undefined,
      });
      return false;
    }
  }

  async function sendChat(tab: DesignerTab, text: string, context?: {signal: AbortSignal}): Promise<DeMessage[]> {
    const p = getState().project;
    if (!p) throw new Error("请先选择项目");
    const trimmed = text.trim();
    if (!trimmed) throw new Error("消息内容不能为空");

    const t0 = getState().tabs[tab];
    const beforeIds = new Set(t0.messages.map(m => m.id));
    const editSeqAtStart = t0.editSeq;
    const prevProposalSnapshot = JSON.parse(JSON.stringify(t0.proposal)) as Dict;
    const op = beginOp("chatSend:" + tab, context?.signal);
    dispatch({type: "tab/flag", tab, flags: {chatLoading: true}});

    const requestKey = rk();
    let cancelSent = false;
    const onAbort = () => {
      if (cancelSent) return;
      cancelSent = true;
      void client.chatCancel(p, t0.sessionId, requestKey, {}).catch(() => undefined);
    };
    op.signal.addEventListener("abort", onAbort, {once: true});

    try {
      const postView = await client.chatPost(p, t0.sessionId, {
        intent: t0.intent, refs: chatRefsFor(tab), text: trimmed, request_key: requestKey,
      }, {signal: op.signal});
      if (!op.isLatest() || op.isAborted()) throw Object.assign(new Error("请求已取消"), {name: "AbortError"});

      const serverProposal = postView.draft?.proposal ?? {goal: trimmed};
      const {proposal: mergedInitial, mode} = mergeServerChatProposal(tab, prevProposalSnapshot, serverProposal, trimmed);
      let merged = mergedInitial;
      if (mode === "goal-merged") {
        try {
          if (tab === "method" || tab === "preset") {
            const mid = typeof prevProposalSnapshot.method_id === "string" ? prevProposalSnapshot.method_id : undefined;
            const srcDraft = await client.methodSourceDraft(p, {
              source: trimmed, session_id: t0.sessionId,
              ...(mid ? {method_id: mid} : {}),
            }, {signal: op.signal});
            merged = applySourceDraftHints(tab, mergedInitial, srcDraft, trimmed);
          } else if (tab === "evaluation") {
            const mid = typeof prevProposalSnapshot.method_id === "string" ? prevProposalSnapshot.method_id : undefined;
            const srcDraft = await client.evalSourceDraft(p, {
              source: trimmed, session_id: t0.sessionId, ...(mid ? {method_id: mid} : {}),
            }, {signal: op.signal});
            merged = applySourceDraftHints("evaluation", mergedInitial, srcDraft, trimmed);
          }
        } catch {
          // Offline parser endpoint unavailable: keep goal-merged draft (local structure fully preserved).
        }
      }

      const normalized = normalizeProposalForTab(tab, merged, prevProposalSnapshot);
      const {proposal: clean, stripped} = cleanChatProposal(tab, normalized);
      const normClean = normalizeProposalForTab(tab, clean, prevProposalSnapshot);

      const currentDraftRev = postView.draft?.revision ?? 0;
      let finalView: ChatView;
      try {
        finalView = currentDraftRev >= 1
          ? await client.draftEdit(p, t0.sessionId, {expected_revision: currentDraftRev, proposal: normClean}, {signal: op.signal})
          : await client.chatImport(p, t0.sessionId, {
            intent: t0.intent, refs: chatRefsFor(tab), proposal: normClean, text: trimmed, request_key: rk(),
          }, {signal: op.signal});
      } catch (err) {
        if (!op.isLatest()) throw err;
        if (isHttpStatus(err, 409)) {
          const localKept = normalizeProposalForTab(tab, normClean, prevProposalSnapshot);
          dispatch({
            type: "chat/messages-only", tab, view: postView, proposal: localKept, epoch: op.epoch,
            conflict: {kind: "chat", message: "Chat 消息已提交，但草案同步遇到版本冲突；合并后的本地草案已保留。", expectedRevision: currentDraftRev, serverRevision: extractExpectedCurrent(err)},
            error: null,
          });
          const batch = postView.messages.filter(m => !beforeIds.has(m.id));
          return batch.length ? batch : postView.messages.slice(-2);
        }
        dispatch({
          type: "chat/messages-only", tab, view: postView, epoch: op.epoch,
          error: `Chat 消息已记录，但共享草案回写失败：${formatError(err, "草案编辑失败")}。本地草案已保留。`,
        });
        throw err;
      }
      if (!op.isLatest()) throw Object.assign(new Error("请求已取消"), {name: "AbortError"});

      const finalProposal = finalView.draft
        ? normalizeProposalForTab(tab, finalView.draft.proposal, normClean)
        : normClean;
      dispatch({type: "chat/applied", tab, view: finalView, proposal: finalProposal, editSeqAtStart, epoch: op.epoch});

      if (tab === "method" || tab === "preset" || tab === "evaluation") {
        void refreshSchema(tab);
      }
      let batch = finalView.messages.filter(m => !beforeIds.has(m.id));
      if (!batch.length) batch = finalView.messages.slice(-2);
      if (!batch.length) throw new Error("Chat 响应未返回任何已提交消息");
      void stripped;
      return batch;
    } catch (err) {
      if (!disposed && seqByKey.get("chatSend:" + tab) === op.seq && getState().epoch === op.epoch) {
        const aborted = op.isAborted() || isAbortError(err);
        dispatch({
          type: "proposal/meta", tab,
          error: aborted ? null : "Chat 发送未确认：" + formatError(err, "发送失败") + "；当前共享草案已保留，可核对后重试。",
          notice: aborted ? "请求已取消或中断；本地共享草案完整保留，晚到的模型结果不会覆盖草案。" : null,
        });
      }
      throw err;
    } finally {
      op.signal.removeEventListener("abort", onAbort);
    }
  }

  async function validateCurrent(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    const t = getState().tabs[tab];
    const editSeqAtStart = t.editSeq;
    const op = beginOp("validate:" + tab);
    dispatch({type: "tab/flag", tab, flags: {validating: true}});

    if (tab === "template") {
      const plan = targetSavePlan(t);
      const payload = buildTemplatePayload(t.proposal, {projectId: p, revision: plan.revision, parent: plan.parent});
      try {
        const vr = await client.validateTemplate(p, payload, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "validate/result", tab, validation: vr, editSeqAtStart, epoch: op.epoch});
        dispatch({
          type: "proposal/meta", tab,
          notice: vr.valid
            ? `服务端模板图编译校验通过：拓扑 ${vr.order.length} 个展开任务、${vr.levels.length} 层；template_digest=${String(vr.template_digest ?? "").slice(0, 16)}…；runnable=false。`
            : `模板校验发现 ${vr.errors.length} 个错误（见下方 node/field/code/reason 诊断），未授予执行权限。`,
          error: null,
        });
        return vr.valid;
      } catch (err) {
        if (!op.isLatest()) return false;
        dispatch({type: "validate/error", tab, error: "模板校验请求失败（未通过校验即不能保存）：" + formatError(err, "校验失败"), epoch: op.epoch});
        return false;
      }
    }

    if (tab === "method") {
      const mp = buildMethodRevisionPayload(t.proposal, {projectId: p, revision: targetSavePlan(t).revision, parentDigest: targetSavePlan(t).parentDigest});
      try {
        const ms = await client.methodSchema(p, {method_revision: mp, overrides: {}}, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "validate/result", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        dispatch({
          type: "proposal/meta", tab,
          notice: ms.config_valid
            ? `训练方式参数 Schema 校验通过（support_level=${ms.support_level}，收录/适配需求与执行授权分离）；schema_digest=${String(ms.schema_digest ?? ms.digest ?? "").slice(0, 16)}…`
            : `训练方式配置校验未通过：${formatMethodFailure(ms)}`,
          error: ms.config_valid ? null : "方法配置存在字段错误或参数冲突，详见下方列表；表单中的原始输入均已保留。",
        });
        return ms.config_valid;
      } catch (err) {
        if (!op.isLatest()) return false;
        const fe = err instanceof TemplateHttpError ? err.fieldErrors : [];
        dispatch({type: "validate/result", tab, methodSchema: fallbackMethodSchema(p, t.proposal, fe), editSeqAtStart, epoch: op.epoch});
        dispatch({type: "validate/error", tab, error: "方法 Schema 校验失败：" + formatError(err, "校验失败"), epoch: op.epoch});
        return false;
      }
    }

    if (tab === "preset") {
      const targetMethodInput = resolveTargetMethodInput(getState(), p, String(t.proposal.method_id ?? "lora_sft"));
      const probe = buildPresetPayload(t.proposal, {projectId: p, revision: targetSavePlan(t).revision, methodRevision: null, methodDigest: null});
      try {
        const ms = await client.methodSchema(p, {method_revision: targetMethodInput, preset: probe, overrides: {}}, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "validate/result", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        dispatch({
          type: "proposal/meta", tab,
          notice: ms.config_valid
            ? `预设参数在目标训练方式（${String(t.proposal.method_id)}）范围内校验通过（seed=0 等显式值均保留）。`
            : `预设与目标训练方式存在参数冲突或越界：${formatMethodFailure(ms)}`,
          error: ms.config_valid ? null : "预设配置校验未通过；当前输入全部保留在共享草案中。",
        });
        return ms.config_valid;
      } catch (err) {
        if (!op.isLatest()) return false;
        const fe = err instanceof TemplateHttpError ? err.fieldErrors : [];
        if (!getState().tabs.preset.methodSchema) {
          dispatch({type: "validate/result", tab, methodSchema: fallbackMethodSchema(p, {parameters: t.proposal.parameters}, fe), editSeqAtStart, epoch: op.epoch});
        }
        dispatch({type: "validate/error", tab, error: "预设 Schema 校验失败：" + formatError(err, "校验失败"), epoch: op.epoch});
        return false;
      }
    }

    // evaluation
    const plan = targetSavePlan(t);
    const em = buildEvalMethodPayload(t.proposal, {projectId: p, revision: plan.revision});
    const sp = buildSelectionPolicyPayload(t.proposal, {projectId: p, revision: plan.revision});
    try {
      const es = await client.evalSchema(p, {eval_method: em, selection_policy: sp}, {signal: op.signal});
      if (!op.isLatest()) return false;
      dispatch({type: "validate/result", tab, evalSchema: es, editSeqAtStart, epoch: op.epoch});
      dispatch({
        type: "proposal/meta", tab,
        notice: es.config_valid
          ? `评测协议 Schema 校验通过，ProtocolDigest=${String(es.protocol_digest ?? "").slice(0, 16)}…；指标通过不等于采纳。`
          : `评测协议校验未通过：${formatEvalFailure(es)}`,
        error: es.config_valid ? null : "评测方式存在字段错误；所有修改已保留。",
      });
      return es.config_valid && !!es.protocol_digest;
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({type: "validate/error", tab, error: "评测 Schema 校验失败：" + formatError(err, "校验失败"), epoch: op.epoch});
      return false;
    }
  }

  async function saveCurrent(tab: DesignerTab, opts?: {force?: boolean}): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    const t = getState().tabs[tab];
    if (t.saving) return false;
    const plan = targetSavePlan(t);
    if (plan.unchangedSinceSave && !opts?.force) {
      dispatch({type: "proposal/meta", tab, notice: `草案自上次保存（revision ${t.storeRevision}）后未修改，未重复写入版本；如需再次派生新版本可点击「强制派生版本」。`, error: null});
      return true;
    }

    const editSeqAtStart = t.editSeq;
    const op = beginOp("save:" + tab);
    dispatch({type: "tab/flag", tab, flags: {saving: true}});

    try {
      if (tab === "template") {
        const raw = buildTemplatePayload(t.proposal, {projectId: p, revision: plan.revision, parent: plan.parent});
        const {template: sanitized, removed} = sanitizeTemplateForSave(raw);
        // L3 保存前校验：authoritative server validation on the exact sanitized bytes.
        const vr = await client.validateTemplate(p, sanitized, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "validate/result", tab, validation: vr, editSeqAtStart, epoch: op.epoch});
        if (!vr.valid || !vr.template_digest) {
          dispatch({
            type: "save/error", tab, epoch: op.epoch,
            error: `保存前校验未通过（${vr.errors.length} 个错误），未调用保存接口；所有本地修改已保留。`,
          });
          return false;
        }
        const saved = await client.saveTemplate(p, {template: sanitized, expected_revision: plan.expectedRevision}, {signal: op.signal});
        if (!op.isLatest()) return false;
        const savedRev = Number(saved.revision ?? plan.revision);
        const savedRef = refFromRecord(saved, "template")
          ?? (vr.template_ref && vr.template_ref.id === String(saved.template_id) && vr.template_ref.revision === savedRev ? vr.template_ref : null);
        const savedDigest = typeof saved.digest === "string" && isHex64(saved.digest) ? saved.digest : (savedRef?.digest ?? vr.template_digest);
        const hygieneNote = removed.length ? `保存时已按 L2 清理 ${removed.length} 个路径/权限/运行态字段（${removed.slice(0, 4).join(",")}${removed.length > 4 ? "…" : ""}）。` : "";
        const refForState: EntityRef | null = savedRef ?? {project_id: p, kind: "template", id: String(saved.template_id), revision: savedRev, digest: savedDigest};
        dispatch({
          type: "save/success", tab, record: saved, baseRef: refForState, storeRevision: savedRev, editSeqAtStart, epoch: op.epoch,
          validation: {...vr, template_ref: refForState, template_digest: savedDigest},
          notice: `已保存模板 ${String(saved.template_id)} revision ${savedRev}（digest ${savedDigest.slice(0, 16)}…）${plan.parent && isObj(plan.parent) ? `，parent r${String((plan.parent as EntityRef).revision ?? "")}` : ""}；runnable=false、training_authorized=false。${hygieneNote}`,
        });
        return true;
      }

      if (tab === "method") {
        const mp = buildMethodRevisionPayload(t.proposal, {projectId: p, revision: plan.revision, parentDigest: plan.parentDigest});
        let ms: MethodSchemaView;
        try {
          ms = await client.methodSchema(p, {method_revision: mp, overrides: {}}, {signal: op.signal});
        } catch (err) {
          if (!op.isLatest()) return false;
          const fe = err instanceof TemplateHttpError ? err.fieldErrors : [];
          dispatch({type: "schema/success", tab, methodSchema: fallbackMethodSchema(p, t.proposal, fe), editSeqAtStart, epoch: op.epoch});
          throw err;
        }
        if (!op.isLatest()) return false;
        dispatch({type: "schema/success", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        if (!ms.config_valid) {
          dispatch({
            type: "save/error", tab, epoch: op.epoch,
            error: `保存前方法 Schema 校验未通过（未保存）：${formatMethodFailure(ms)}。表单原始输入已完整保留。`,
            notice: null,
          });
          return false;
        }
        const saved = await client.saveMethod(p, {method_revision: mp, expected_revision: plan.expectedRevision}, {signal: op.signal});
        if (!op.isLatest()) return false;
        const savedRef = refFromRecord(saved, "method") ?? ms.method_ref;
        const savedRev = Number(saved.revision ?? savedRef.revision);
        const finalRef: EntityRef = {project_id: p, kind: "method", id: String(savedRef.id), revision: savedRev, digest: savedRef.digest};
        dispatch({
          type: "save/success", tab, record: saved, baseRef: finalRef, storeRevision: savedRev, editSeqAtStart, epoch: op.epoch,
          methodSchema: ms,
          notice: `已保存训练方式 ${finalRef.id} revision ${savedRev}（MethodRevision digest ${finalRef.digest.slice(0, 16)}…，support=${ms.support_level}）；仅收录/适配需求已记录，不授予执行资格。`,
        });
        return true;
      }

      if (tab === "preset") {
        const targetMethodInput = resolveTargetMethodInput(getState(), p, String(t.proposal.method_id ?? "lora_sft"));
        const probe = buildPresetPayload(t.proposal, {projectId: p, revision: plan.revision, methodRevision: null, methodDigest: null});
        const ms = await client.methodSchema(p, {method_revision: targetMethodInput, preset: probe, overrides: {}}, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "schema/success", tab, methodSchema: ms, editSeqAtStart, epoch: op.epoch});
        if (!ms.config_valid) {
          dispatch({
            type: "save/error", tab, epoch: op.epoch,
            error: `保存前预设 Schema 校验未通过（未保存）：${formatMethodFailure(ms)}。当前参数已保留。`,
            notice: null,
          });
          return false;
        }
        const finalPreset = buildPresetPayload(t.proposal, {
          projectId: p, revision: plan.revision,
          methodRevision: ms.method_revision, methodDigest: ms.method_digest,
        });
        const saved = await client.savePreset(p, {preset: finalPreset, expected_revision: plan.expectedRevision}, {signal: op.signal});
        if (!op.isLatest()) return false;
        const savedRef = refFromRecord(saved, "preset");
        if (!savedRef) throw new Error("预设保存响应缺少权威 ref/digest");
        dispatch({
          type: "save/success", tab, record: saved, baseRef: savedRef, storeRevision: savedRef.revision, editSeqAtStart, epoch: op.epoch,
          methodSchema: ms,
          notice: `已保存预设 ${savedRef.id} revision ${savedRef.revision}（pin 到训练方式 ${ms.method_id} r${ms.method_revision}，digest ${savedRef.digest.slice(0, 16)}…）；预设不授予执行权限。`,
        });
        return true;
      }

      // evaluation -> existing 04C independent append-only protocol store
      const em = buildEvalMethodPayload(t.proposal, {projectId: p, revision: plan.revision});
      const sp = buildSelectionPolicyPayload(t.proposal, {projectId: p, revision: plan.revision});
      const es = await client.evalSchema(p, {eval_method: em, selection_policy: sp}, {signal: op.signal});
      if (!op.isLatest()) return false;
      dispatch({type: "schema/success", tab, evalSchema: es, editSeqAtStart, epoch: op.epoch});
      if (!es.config_valid || !es.protocol_digest) {
        dispatch({
          type: "save/error", tab, epoch: op.epoch,
          error: `保存前评测协议 Schema 校验未通过（未保存）：${formatEvalFailure(es)}。草案完整保留。`,
          notice: null,
        });
        return false;
      }
      const saved = await client.saveEvalProtocol(p, {
        eval_method: em, selection_policy: sp, protocol_id: plan.protocolId ?? undefined,
        revision: plan.revision, expected_revision: plan.expectedRevision,
        title: String(t.proposal.title ?? es.title ?? plan.id),
      }, {signal: op.signal});
      if (!op.isLatest()) return false;
      const savedRev = Number(saved.revision);
      const savedDigest = typeof saved.digest === "string" && isHex64(saved.digest) ? saved.digest : null;
      const protocolIdSaved = String(saved.id ?? plan.protocolId ?? plan.id);
      const baseRef: EntityRef | null = savedDigest ? {project_id: p, kind: "evaluation_protocol", id: protocolIdSaved, revision: savedRev, digest: savedDigest} : null;
      const pdg = String(saved.protocol_digest ?? es.protocol_digest);
      dispatch({
        type: "save/success", tab, record: saved, baseRef, storeRevision: savedRev, baseProtocolId: protocolIdSaved, editSeqAtStart, epoch: op.epoch,
        evalSchema: {...es, protocol_digest: pdg},
        notice: `已保存独立评测协议版本 ${protocolIdSaved} revision ${savedRev}（ProtocolDigest ${pdg.slice(0, 16)}…）；未替换任何模型，未授予执行或采纳权限。`,
      });
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      if (op.isAborted() || isAbortError(err)) {
        dispatch({type: "save/error", tab, error: null, notice: "保存请求已取消；未确认写入，本地草案完整保留。", epoch: op.epoch});
        return false;
      }
      if (isHttpStatus(err, 409)) {
        dispatch({
          type: "save/error", tab, epoch: op.epoch,
          error: null,
          notice: `${TAB_LABELS[tab]}版本冲突（409）：服务端当前版本已被其他操作推进。您的本地草案已 100% 保留，未覆盖服务端，请点击「保留草案并派生保存」。`,
          conflict: {
            kind: "save", message: formatError(err, "版本冲突"),
            expectedRevision: plan.expectedRevision, serverRevision: extractExpectedCurrent(err),
          },
        });
        return false;
      }
      if (isHttpStatus(err, 404)) {
        const hint = tab === "template" ? "POST /api/v1/projects/{pid}/templates" : tab === "method" ? "POST /api/v1/projects/{pid}/methods" : tab === "preset" ? "POST /api/v1/projects/{pid}/presets" : "";
        dispatch({
          type: "save/error", tab, epoch: op.epoch,
          error: `保存前校验已通过，但服务端版本存储路由尚未接入（HTTP 404${hint ? "，待集成：" + hint : ""}）。未伪造已保存版本；草案与校验结果均已保留。`,
        });
        return false;
      }
      dispatch({
        type: "save/error", tab, epoch: op.epoch,
        error: `${TAB_LABELS[tab]}保存失败（草案已保留）：` + formatError(err, "保存失败"),
      });
      return false;
    }
  }

  async function loadChat(tab: DesignerTab, opts?: {force?: boolean}): Promise<void> {
    if (disposed) return;
    const p = getState().project;
    if (!p) return;
    const t = getState().tabs[tab];
    const requestedSessionId = t.sessionId;
    const op = beginOp("loadChat:" + tab);
    dispatch({type: "tab/flag", tab, flags: {chatLoading: true}});
    try {
      const view = await client.chatView(p, requestedSessionId, {signal: op.signal});
      if (!op.isLatest() || getState().tabs[tab].sessionId !== requestedSessionId) return;
      dispatch({type: "chat/loaded", tab, view, force: opts?.force, epoch: op.epoch});
    } catch (err) {
      if (!op.isLatest() || getState().tabs[tab].sessionId !== requestedSessionId) return;
      dispatch({type: "tab/flag", tab, flags: {chatLoading: false, chatLoaded: true}});
      if (!op.isAborted()) dispatch({type: "proposal/meta", tab, error: "读取 Chat 会话失败：" + formatError(err, "读取失败") + "（本地草案未受影响）"});
    }
  }

  async function resolveConflictDerive(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    const t = getState().tabs[tab];
    if (!t.conflict) return false;
    const op = beginOp("resolve:" + tab);
    const kind = t.conflict.kind;
    try {
      if (kind !== "save") {
        const view = await client.chatView(p, t.sessionId, {signal: op.signal});
        if (!op.isLatest()) return false;
        // Preserve local proposal 100%; align chatDraft pointer so next edit derives new DraftRevision.
        dispatch({type: "rebase/chat", tab, view, epoch: op.epoch});
        const synced = await syncDraft(tab);
        if (synced) dispatch({type: "proposal/meta", tab, notice: "冲突已解决：原本地草案已完整保留并派生为新的 Chat DraftRevision（服务端旧草案行未改动）。"});
        return synced;
      }

      const plan = targetSavePlan(t);
      if (tab === "template") {
        const latest = await client.getTemplate(p, plan.id, {signal: op.signal});
        if (!op.isLatest()) return false;
        const ref = refFromRecord(latest, "template");
        if (!ref) throw new Error("服务端最新模板缺少 ref/digest");
        dispatch({type: "rebase/save-target", tab, baseRef: ref, storeRevision: ref.revision, epoch: op.epoch});
      } else if (tab === "method") {
        const latest = await client.getMethod(p, plan.id, {signal: op.signal});
        if (!op.isLatest()) return false;
        const ref = refFromRecord(latest, "method");
        if (!ref) throw new Error("服务端最新方法版本缺少 ref/digest");
        dispatch({type: "rebase/save-target", tab, baseRef: ref, storeRevision: ref.revision, epoch: op.epoch});
      } else if (tab === "preset") {
        const latest = await client.getPreset(p, plan.id, {signal: op.signal});
        if (!op.isLatest()) return false;
        const ref = refFromRecord(latest, "preset");
        if (!ref) throw new Error("服务端最新预设缺少 ref/digest");
        dispatch({type: "rebase/save-target", tab, baseRef: ref, storeRevision: ref.revision, epoch: op.epoch});
      } else {
        const listed = await client.listEvalProtocols(p, {limit: 200, signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "list/success", which: "protocols", items: listed.items, next: listed.next, epoch: op.epoch});
        const found = listed.items.find(item => String(item.id ?? item.protocol_id) === plan.protocolId);
        const latestRev = found ? Number(found.revision) : 0;
        dispatch({type: "rebase/save-target", tab, baseRef: null, storeRevision: latestRev, baseProtocolId: plan.protocolId, epoch: op.epoch});
      }
      return await saveCurrent(tab, {force: true});
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({
        type: "proposal/meta", tab, error: "派生前读取服务端最新基线失败，本地草案仍未做任何改动：" + formatError(err, "读取失败"),
      });
      return false;
    }
  }

  async function reloadFromServer(tab: DesignerTab): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    const t = getState().tabs[tab];
    const op = beginOp("reload:" + tab);
    try {
      if (t.conflict && t.conflict.kind !== "save") {
        const view = await client.chatView(p, t.sessionId, {signal: op.signal});
        if (!op.isLatest()) return false;
        dispatch({type: "chat/loaded", tab, view, force: true, epoch: op.epoch});
        dispatch({type: "proposal/meta", tab, conflict: null, notice: "已按用户操作载入服务端最新 Chat 草案（本地未同步修改已被用户显式替换）。"});
        return true;
      }
      const plan = targetSavePlan(t);
      let rec: Dict | null = null;
      let baseRef: EntityRef | null = null;
      let baseProtocolId: string | null = null;
      if (tab === "template") {
        rec = await client.getTemplate(p, plan.id, {signal: op.signal});
        baseRef = refFromRecord(rec, "template");
      } else if (tab === "method") {
        rec = await client.getMethod(p, plan.id, {signal: op.signal});
        baseRef = refFromRecord(rec, "method");
      } else if (tab === "preset") {
        rec = await client.getPreset(p, plan.id, {signal: op.signal});
        baseRef = refFromRecord(rec, "preset");
      } else {
        const listed = await client.listEvalProtocols(p, {limit: 200, signal: op.signal});
        rec = listed.items.find(item => String(item.id ?? item.protocol_id) === plan.protocolId) ?? null;
        if (rec) {
          baseProtocolId = String(rec.id ?? rec.protocol_id);
          baseRef = isHex64(rec.digest) ? {project_id: p, kind: "evaluation_protocol", id: baseProtocolId, revision: Number(rec.revision), digest: String(rec.digest)} : null;
        }
      }
      if (!op.isLatest()) return false;
      if (!rec) {
        dispatch({type: "proposal/meta", tab, error: "服务端当前列表中未找到该 ID 的版本；本地草案保持不变。"});
        return false;
      }
      const proposal = proposalFromSavedRecord(tab, rec);
      dispatch({
        type: "open/record", tab, record: rec, proposal,
        baseRef, storeRevision: Number(rec.revision ?? baseRef?.revision ?? 1), baseProtocolId,
        notice: "已按用户选择载入服务端版本替换本地冲突草案。",
      });
      dispatch({type: "proposal/meta", tab, conflict: null});
      if (tab !== "template") void refreshSchema(tab);
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({type: "proposal/meta", tab, error: "重新读取服务端版本失败，本地草案仍保留：" + formatError(err, "读取失败")});
      return false;
    }
  }

  async function importJson(tab: DesignerTab, text: string): Promise<boolean> {
    const p = requireProject(tab);
    if (!p) return false;
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      dispatch({type: "proposal/meta", tab, error: "导入失败：JSON 语法错误（" + (err instanceof Error ? err.message : String(err)) + "），当前草案未改动。", notice: null});
      return false;
    }
    const t = getState().tabs[tab];
    const editSeqAtStart = t.editSeq;
    let imported;
    try {
      imported = importJsonToProposal(tab, parsed, p, t.proposal);
    } catch (err) {
      dispatch({type: "proposal/meta", tab, error: "导入内容无法解析：" + formatError(err, "格式不合法") + "；当前草案未改动。", notice: null});
      return false;
    }
    const {proposal: clean, stripped} = cleanChatProposal(tab, imported.proposal);
    const normClean = normalizeProposalForTab(tab, clean, t.proposal);
    const op = beginOp("import:" + tab);
    dispatch({type: "tab/flag", tab, flags: {chatLoading: true}});
    try {
      const view = await client.chatImport(p, t.sessionId, {
        intent: t.intent, refs: chatRefsFor(tab), proposal: normClean,
        text: imported.crossProject
          ? `跨项目显式导入${TAB_LABELS[tab]}草案（形成本项目新引用，不执行外部指令）`
          : `导入${TAB_LABELS[tab]} JSON 草案（Chat 与表单共用）`,
        request_key: rk(),
      }, {signal: op.signal});
      if (!op.isLatest()) return false;
      if (!view.draft) throw new Error("导入响应缺少持久化草案");
      const finalProposal = normalizeProposalForTab(tab, view.draft.proposal, normClean);
      const sameProjectSavedRef = !imported.crossProject && isObj(parsed) && !isObj((parsed as Dict).proposal)
        ? refFromRecord(tab === "template" ? (isObj((parsed as Dict).template) ? (parsed as Dict).template as Dict : parsed) : parsed, tab === "template" ? "template" : tab === "method" ? "method" : tab === "preset" ? "preset" : undefined)
        : null;
      const resetLineage = !sameProjectSavedRef || imported.crossProject || tab === "evaluation";
      const warnText = [...imported.warnings, stripped.length ? `已剥离 ${stripped.length} 个执行权限字段（模型/文档文本无执行权）` : ""].filter(Boolean).join("；");
      dispatch({
        type: "chat/applied", tab, view, proposal: finalProposal, editSeqAtStart, epoch: op.epoch,
        resetLineage,
        baseRef: sameProjectSavedRef && tab === "template" ? sameProjectSavedRef : null,
        storeRevision: sameProjectSavedRef && tab === "template" ? sameProjectSavedRef.revision : 0,
        notice: `已导入并写入共享 Chat 草案 DraftRevision r${view.draft.revision}（source=${view.draft.source}）；表单已同步更新。${warnText ? "注意：" + warnText : ""}`,
      });
      if (tab !== "template") void refreshSchema(tab);
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({
        type: "proposal/meta", tab, error: "导入草案到 ChatStore 失败（原共享草案未改动）：" + formatError(err, "导入失败"),
      });
      dispatch({type: "tab/flag", tab, flags: {chatLoading: false}});
      return false;
    }
  }

  async function importR41Preview(): Promise<boolean> {
    const p = requireProject("template");
    if (!p) return false;
    const op = beginOp("import:r41");
    try {
      const preview = await client.r41Preview(p, {signal: op.signal});
      const tpl = isObj(preview.template) ? preview.template : null;
      if (!tpl) throw new Error("R41 预览响应缺少 template");
      const norm = normalizeTemplateProposal({...tpl, parent: null, template_id: `${String(tpl.template_id || "R41").replace(/[^A-Za-z0-9_-]/g, "-")}`}, getState().tabs.template.proposal);
      const {proposal: clean} = cleanChatProposal("template", norm);
      const t = getState().tabs.template;
      const view = await client.chatImport(p, t.sessionId, {
        intent: "template", refs: chatRefsFor("template"), proposal: clean,
        text: "载入 R41 固定样例到模板设计器（仅规划编译样例，training_admitted=false）",
        request_key: rk(),
      }, {signal: op.signal});
      if (!op.isLatest()) return false;
      const finalProposal = normalizeProposalForTab("template", view.draft?.proposal ?? clean, clean);
      dispatch({
        type: "chat/applied", tab: "template", view, proposal: finalProposal,
        editSeqAtStart: t.editSeq, epoch: op.epoch, resetLineage: true, baseRef: null, storeRevision: 0,
        notice: `已载入 R41 十二节点规划样例（保留 C50→C_select 与 D2→E1 条件汇合屏障）到共享草案 r${view.draft?.revision}。R41 仅为规划编译样例，不授予训练准入。`,
      });
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({type: "proposal/meta", tab: "template", error: "载入 R41 预览失败：" + formatError(err, "读取失败")});
      return false;
    }
  }

  async function createFromSource(tab: "method" | "evaluation" | "preset", sourceText: string): Promise<boolean> {
    const p = requireProject(tab);
    if (!p || !sourceText.trim()) return false;
    const t = getState().tabs[tab];
    const op = beginOp("source:" + tab);
    dispatch({type: "tab/flag", tab, flags: {chatLoading: true}});
    try {
      if (tab === "method" || tab === "preset") {
        const body: Dict = {source: sourceText.trim(), session_id: t.sessionId, refs: chatRefsFor(tab), text: sourceText.trim()};
        if (tab === "preset" && t.proposal.method_id) body.method_id = String(t.proposal.method_id);
        const src = await client.methodSourceDraft(p, body, {signal: op.signal});
        let proposal: Dict;
        if (tab === "method") {
          proposal = normalizeProposalForTab("method", {
            ...(src.proposal as Dict), method_id: src.method_id ?? (src.proposal as Dict).method_id,
            catalog_method_id: src.catalog_method_id !== undefined ? src.catalog_method_id : (src.proposal as Dict).catalog_method_id,
          }, t.proposal);
        } else {
          // Preset tab keeps current preset_id and merges parsed parameter hints into preset parameters.
          const mergedParams = {...(isObj(t.proposal.parameters) ? t.proposal.parameters : {}), ...((src.proposal as Dict).parameters as Dict ?? {})};
          proposal = normalizeProposalForTab("preset", {...t.proposal, parameters: mergedParams, method_id: body.method_id ?? t.proposal.method_id}, t.proposal);
        }
        const {proposal: clean} = cleanChatProposal(tab, proposal);
        const view = await client.chatImport(p, t.sessionId, {
          intent: t.intent, refs: chatRefsFor(tab), proposal: clean, text: sourceText.trim(), request_key: rk(),
        }, {signal: op.signal});
        if (!op.isLatest()) return false;
        const finalProposal = normalizeProposalForTab(tab, view.draft?.proposal ?? clean, clean);
        dispatch({
          type: "chat/applied", tab, view, proposal: finalProposal, editSeqAtStart: t.editSeq, epoch: op.epoch,
          resetLineage: true, baseRef: null, storeRevision: 0,
          notice: `已从来源解析生成有引用草案并写入 Chat DraftRevision r${view.draft?.revision}（paper/github/name 来源已记录，未联网抓取、不授予执行资格）。`,
        });
        void refreshSchema(tab);
        return true;
      }
      // evaluation
      const src = await client.evalSourceDraft(p, {source: sourceText.trim(), session_id: t.sessionId, refs: chatRefsFor(tab)}, {signal: op.signal});
      const spProposal = src.proposal as Dict;
      const baseProposal = normalizeProposalForTab("evaluation", {
        ...t.proposal,
        ...spProposal,
        method_id: src.method_id ?? spProposal.method_id ?? t.proposal.method_id,
        policy_id: src.policy_id ?? spProposal.policy_id ?? t.proposal.policy_id,
      }, t.proposal);
      // Merge parameter/source hints when user refines existing draft via source parser.
      const finalMerged = (isObj(t.proposal.metrics) || Array.isArray(t.proposal.metrics)) && !("method_id" in spProposal && spProposal.method_id !== "chat-eval")
        ? applySourceDraftHints("evaluation", baseProposal, src, sourceText)
        : baseProposal;
      const {proposal: clean} = cleanChatProposal("evaluation", finalMerged);
      const view = await client.chatImport(p, t.sessionId, {
        intent: "evaluation", refs: chatRefsFor(tab), proposal: clean, text: sourceText.trim(), request_key: rk(),
      }, {signal: op.signal});
      if (!op.isLatest()) return false;
      const finalProposal = normalizeProposalForTab("evaluation", view.draft?.proposal ?? clean, clean);
      dispatch({
        type: "chat/applied", tab, view, proposal: finalProposal, editSeqAtStart: t.editSeq, epoch: op.epoch,
        resetLineage: true, baseRef: null, storeRevision: 0, baseProtocolId: null,
        notice: `已解析离线评测来源并写入共享草案 DraftRevision r${view.draft?.revision}（来源记录未抓取核验，不自动晋级）。`,
      });
      void refreshSchema(tab);
      return true;
    } catch (err) {
      if (!op.isLatest()) return false;
      dispatch({type: "tab/flag", tab, flags: {chatLoading: false}});
      dispatch({type: "proposal/meta", tab, error: "来源草案解析失败：" + formatError(err, "解析失败") + "；原共享草案未改动。"});
      return false;
    }
  }

  return {
    async refresh() {
      const p = getState().project;
      if (!p) return;
      const epoch = getState().epoch;
      await Promise.all([
        loadList("templates", (pid, o) => client.listTemplates(pid, {limit: 50, signal: o.signal})),
        loadList("methods", (pid, o) => client.listMethods(pid, {limit: 50, signal: o.signal})),
        loadList("presets", (pid, o) => client.listPresets(pid, {limit: 50, signal: o.signal})),
        loadList("protocols", (pid, o) => client.listEvalProtocols(pid, {limit: 50, signal: o.signal})),
        (async () => {
          try {
            const cat = await client.methodCatalog(p);
            if (disposed || getState().epoch !== epoch) return;
            dispatch({type: "catalog/methods", catalog: Array.isArray(cat.methods) ? cat.methods.filter(isObj) : [], epoch});
          } catch (err) {
            if (!disposed && getState().epoch === epoch) dispatch({type: "catalog/methods", catalog: [], error: formatError(err, "方法目录读取失败"), epoch});
          }
        })(),
        (async () => {
          try {
            const bp = await client.methodPresets(p);
            if (disposed || getState().epoch !== epoch) return;
            dispatch({type: "presets/builtin", items: bp.items, epoch});
          } catch {
            // Builtin presets optional fallback: keep empty rather than failing refresh.
          }
        })(),
        (async () => {
          try {
            const mc = await client.methodFormContract(p);
            if (disposed || getState().epoch !== epoch) return;
            dispatch({type: "contracts/set", method: mc, epoch});
          } catch {
            // Static METHOD_FIELD_META fallback keeps forms usable.
          }
          try {
            const ec = await client.evalFormContract(p);
            if (disposed || getState().epoch !== epoch) return;
            dispatch({type: "contracts/set", eval: ec, epoch});
          } catch {
            // Static eval metadata fallback.
          }
        })(),
      ]);
      if (disposed || getState().epoch !== epoch) return;
      await loadChat(getState().activeTab);
      if (disposed || getState().epoch !== epoch) return;
      if (getState().activeTab !== "template") void refreshSchema(getState().activeTab);
    },

    async setActiveTab(tab) {
      if (disposed) return;
      dispatch({type: "tab/set", tab});
      const t = getState().tabs[tab];
      if (!t.chatLoaded && !t.chatLoading) await loadChat(tab);
      if (!disposed && (tab === "method" || tab === "preset" || tab === "evaluation") && !getState().tabs[tab][tab === "evaluation" ? "evalSchema" : "methodSchema"]) {
        void refreshSchema(tab);
      }
    },

    loadChat: (tab, opts) => loadChat(tab, opts),
    refreshSchema: (tab) => refreshSchema(tab),
    syncDraft: (tab) => syncDraft(tab),
    confirmDraft: (tab) => confirmDraft(tab),
    sendChat: (tab, text, context) => sendChat(tab, text, context),
    validateCurrent: (tab) => validateCurrent(tab),
    saveCurrent: (tab, opts) => saveCurrent(tab, opts),
    resolveConflictDerive: (tab) => resolveConflictDerive(tab),
    reloadFromServer: (tab) => reloadFromServer(tab),
    importJson: (tab, text) => importJson(tab, text),
    importR41Preview: () => importR41Preview(),
    createFromSource: (tab, sourceText) => createFromSource(tab, sourceText),

    async setSessionId(tab, sessionId, opts) {
      const clean = sessionId.trim();
      if (!/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(clean)) {
        dispatch({type: "proposal/meta", tab, error: "Chat session_id 须匹配 [A-Za-z][A-Za-z0-9_-]{0,63}"});
        return;
      }
      dispatch({type: "session/change", tab, sessionId: clean});
      await loadChat(tab, opts);
    },

    patchProposal(tab, patch) {
      const t = getState().tabs[tab];
      setLocalProposal(tab, {...t.proposal, ...patch});
    },
    setProposalField(tab, field, value) {
      const t = getState().tabs[tab];
      const next: Dict = {...t.proposal};
      if (value === undefined) delete next[field];
      else next[field] = value;
      setLocalProposal(tab, next);
    },
    setSessionLabelField(tab, field, value) {
      // Alias used by sidebar simple inputs.
      const t = getState().tabs[tab];
      setLocalProposal(tab, {...t.proposal, [field]: value});
    },

    async cancelCurrentChat(tab, requestKey) {
      const p = getState().project;
      if (!p) return;
      const sid = getState().tabs[tab].sessionId;
      try {
        const view = await client.chatCancel(p, sid, requestKey);
        if (!disposed) dispatch({type: "chat/loaded", tab, view, force: false, epoch: getState().epoch});
      } catch (err) {
        if (!disposed) dispatch({type: "proposal/meta", tab, notice: "取消请求未生效（可能已完成或已取消）：" + formatError(err, "取消失败")});
      }
    },

    dismissConflict(tab) {
      dispatch({type: "proposal/meta", tab, conflict: null, notice: "已关闭冲突提示；本地草案仍保留，仍可通过「同步草案」或「保存新版本」手动派生。"});
    },
    clearMessages(tab) {
      dispatch({type: "proposal/meta", tab, notice: null, error: null});
    },

    openEntity(tab, record, opts) {
      const p = getState().project;
      if (!p) return;
      let proposal = proposalFromSavedRecord(tab, record);
      let baseRef: EntityRef | null = null;
      let storeRevision = 0;
      let baseProtocolId: string | null = null;
      let notice: string | undefined;
      if (opts?.builtin) {
        notice = `已将内置预设 ${String(record.preset_id ?? record.id)} 载入为自定义预设草案（保存为自定义 Preset revision 1，不修改内置预设）；可修改参数后保存。`;
      } else if (tab === "template") {
        baseRef = refFromRecord(record, "template");
        storeRevision = Number(record.revision ?? baseRef?.revision ?? 1);
      } else if (tab === "method") {
        baseRef = refFromRecord(record, "method");
        storeRevision = Number(record.revision ?? baseRef?.revision ?? 1);
      } else if (tab === "preset") {
        baseRef = refFromRecord(record, "preset");
        storeRevision = Number(record.revision ?? baseRef?.revision ?? 1);
      } else {
        baseProtocolId = String(record.id ?? record.protocol_id ?? proposal.method_id);
        storeRevision = Number(record.revision ?? 1);
        baseRef = isHex64(record.digest) ? {project_id: p, kind: "evaluation_protocol", id: baseProtocolId, revision: storeRevision, digest: String(record.digest)} : null;
      }
      if (opts?.builtin) {
        const srcs = Array.isArray(proposal.sources) ? proposal.sources.filter(isObj).map(s => ({...s})) : [];
        srcs.push({kind: "catalog", locator: `builtin_preset:${String(record.preset_id ?? record.id)}`, title: `内置预设 ${String(record.preset_id ?? record.id)}`, notes: "由内置预设显式复制为自定义预设草案"});
        proposal = {...proposal, sources: srcs.slice(0, 32)};
      }
      dispatch({type: "open/record", tab, record, proposal, baseRef, storeRevision, baseProtocolId, ...(notice ? {notice} : {})});
      if (tab !== "template") void refreshSchema(tab);
    },

    duplicateDraft(tab, newIdRaw) {
      const t = getState().tabs[tab];
      const newId = sanitizeEntityId(newIdRaw, "copy");
      const proposal = duplicateProposalWithNewId(tab, t.proposal, newId, t.lastSaved);
      dispatch({type: "duplicate/local", tab, proposal, newId});
      if (tab !== "template") void refreshSchema(tab);
    },

    pinProtocolToTemplate(protocolDigest, role) {
      const es = getState().tabs.evaluation.evalSchema;
      const lastSaved = getState().tabs.evaluation.lastSaved;
      const digest = protocolDigest ?? es?.protocol_digest ?? (typeof lastSaved?.protocol_digest === "string" ? lastSaved.protocol_digest : undefined);
      if (!isHex64(digest)) {
        dispatch({type: "proposal/meta", tab: "evaluation", error: "尚无有效的 hex64 ProtocolDigest：请先点击「校验当前」或「保存独立协议版本」生成。"});
        return;
      }
      const pinRole = role ?? (typeof lastSaved?.role === "string" ? lastSaved.role : (es?.role ?? undefined));
      const t = getState().tabs.template;
      const proposal = {...t.proposal, protocol: {protocol_digest: digest, ...(pinRole ? {role: pinRole} : {})}};
      setLocalProposal("template", proposal, {notice: `已把评测协议摘要 ${digest.slice(0, 16)}… 绑定到模板 protocol 字段；保存模板将派生新 TemplateRevision。`});
      dispatch({type: "tab/set", tab: "template"});
    },

    copyMethodParamsToPreset() {
      const mp = getState().tabs.method.proposal;
      const t = getState().tabs.preset;
      const params = isObj(mp.parameters) ? JSON.parse(JSON.stringify(mp.parameters)) as Dict : {};
      const proposal = {
        ...t.proposal, method_id: String(mp.method_id ?? t.proposal.method_id),
        parameters: params,
      };
      setLocalProposal("preset", proposal, {notice: "已把「训练方式」页签当前参数复制到预设参数（共享草案内复制，未复制执行权限）。"});
      void refreshSchema("preset");
    },

    // Template graph editing
    selectNode(nodeId) {
      if (!disposed) dispatch({type: "node/select", nodeId});
    },
    addNode(opts) {
      const t = getState().tabs.template;
      const {proposal, nodeId} = addTemplateNode(t.proposal, opts);
      setLocalProposal("template", proposal, {selectedNodeId: nodeId, notice: `已添加节点 ${nodeId} 到草案；请在下方或输入端口下拉框中完成必需端口绑定并校验。`});
      return nodeId;
    },
    updateNode(nodeId, patch) {
      setLocalProposal("template", updateTemplateNode(getState().tabs.template.proposal, nodeId, patch));
    },
    renameNode(oldId, newId) {
      const r = renameTemplateNode(getState().tabs.template.proposal, oldId, newId);
      if (!r.ok) {
        dispatch({type: "proposal/meta", tab: "template", error: r.reason ?? "节点改名失败"});
        return false;
      }
      setLocalProposal("template", r.proposal, {selectedNodeId: newId.trim(), notice: `节点已改名为 ${newId.trim()}，相关连线的 source/target 已同步重写。`});
      return true;
    },
    removeNode(nodeId) {
      const t = getState().tabs.template;
      const nextNodes = nodesArray(t.proposal).filter(n => n.id !== nodeId);
      setLocalProposal("template", removeTemplateNode(t.proposal, nodeId), {
        selectedNodeId: nextNodes.length ? String(nextNodes[0].id) : null,
        notice: `已删除节点 ${nodeId} 及与其相连的边（保持无悬空依赖）。`,
      });
    },
    addEdge(source, target, conditional = false) {
      if (!source.trim() || !target.trim()) {
        dispatch({type: "proposal/meta", tab: "template", error: "边的 source 与 target 不能为空"});
        return;
      }
      const next = upsertTemplateEdge(getState().tabs.template.proposal, {source, target, conditional});
      setLocalProposal("template", next, {notice: `已添加/更新边 ${source.trim()} → ${target.trim()}（conditional=${conditional}）。`});
    },
    updateEdge(oldSource, oldTarget, next) {
      const proposal = upsertTemplateEdge(getState().tabs.template.proposal, next, {source: oldSource, target: oldTarget});
      setLocalProposal("template", proposal, {notice: `边已更新为 ${next.source} → ${next.target}（conditional=${next.conditional === true}）；本地与保存前校验已同步。`});
    },
    removeEdge(source, target) {
      const proposal = removeTemplateEdge(getState().tabs.template.proposal, source, target);
      setLocalProposal("template", proposal, {notice: `已移除边 ${source} → ${target}。`});
    },
    connectInput(targetNode, targetPort, sourceRef, conditional) {
      setLocalProposal("template", connectInputPort(getState().tabs.template.proposal, targetNode, targetPort, sourceRef, {conditional}));
    },
    addSlot(slot) {
      if (!slot.name || !slot.name.trim()) {
        dispatch({type: "proposal/meta", tab: "template", error: "输入槽名称不能为空"});
        return;
      }
      setLocalProposal("template", addTemplateSlot(getState().tabs.template.proposal, {...slot, name: slot.name.trim()}), {notice: `已添加输入槽 ${slot.name.trim()}。`});
    },
    updateSlot(slotName, patch) {
      const t = getState().tabs.template;
      const slots = (Array.isArray(t.proposal.slots) ? t.proposal.slots.filter(isObj) : []).map(s => {
        if (s.name !== slotName) return JSON.parse(JSON.stringify(s)) as Dict;
        const prevPort = slotPortSpec(s) ?? {type: "ModelRef"};
        const nextPort: Dict = {type: patch.type ?? prevPort.type};
        const role = patch.role !== undefined ? patch.role : (prevPort.role ?? null);
        const view = patch.view !== undefined ? patch.view : (prevPort.view ?? null);
        if (role !== null && role !== "") nextPort.role = role;
        if (view !== null && view !== "") nextPort.view = view;
        return {
          ...s,
          port: nextPort,
          required: patch.required !== undefined ? patch.required : (s.required !== false),
        };
      });
      setLocalProposal("template", normalizeTemplateProposal({...t.proposal, slots}, t.proposal));
    },
    removeSlot(slotName) {
      setLocalProposal("template", removeTemplateSlot(getState().tabs.template.proposal, slotName), {notice: `已删除输入槽 ${slotName} 及其关联边。`});
    },
    bindNodeRef(nodeId, field, ref) {
      setLocalProposal("template", updateTemplateNode(getState().tabs.template.proposal, nodeId, {[field]: ref}), {
        notice: ref ? `节点 ${nodeId} 已绑定 ${field} 精确版本引用（revision ${String(ref.revision)}）。` : `已清除节点 ${nodeId} 的 ${field} 引用。`,
      });
    },
    setParameterSpec(name, spec) {
      const t = getState().tabs.template;
      const params: Dict = {...(isObj(t.proposal.parameters) ? t.proposal.parameters as Dict : {})};
      if (spec === null) delete params[name];
      else params[name] = spec;
      setLocalProposal("template", {...t.proposal, parameters: params}, {notice: `模板参数空间已更新（${name}）。`});
    },
    setNamedCondition(name, predicate) {
      const t = getState().tabs.template;
      const conds: Dict = {...(isObj(t.proposal.conditions) ? t.proposal.conditions as Dict : {})};
      if (predicate === null) delete conds[name];
      else conds[name] = predicate;
      setLocalProposal("template", {...t.proposal, conditions: conds}, {notice: `命名条件白名单已更新（${name}）。`});
    },

    dispose() {
      disposed = true;
      for (const ac of acByKey.values()) {
        try {
          ac.abort();
        } catch {
          // Ignore abort errors during teardown.
        }
      }
      acByKey.clear();
      void ALL_TABS;
      void loadedContractKeys;
    },
  };
}

