/**
 * R6 03B exchange controller and pure view labels.
 *
 * - Holds user edits (`editedMapping`) locally so conflicts/timeouts never wipe drafts.
 * - Binds async completions to an epoch; project switch or dispose invalidates stale replies.
 * - Confirmation flags are client-side intent only; Host re-validates authority and bytes.
 */
import {ExchangeHttpError} from "./client.ts";
import type {
  ConfigurePromptInput, ExchangeClient, PreviewReturnInput,
} from "./client.ts";
import type {
  AcceptResult, ContextSource, DraftState, ExportResult, HandoffSummary, MappingDraft,
  PromptSpec, RemoteSync,
} from "./types.ts";

export type ReadmeChoice = "README" | "NOTE" | "SELECTED_DOC";
export type RemoteSourceMode = "FOLDER" | "RCLONE_REMOTE";

export type PromptDraftForm = {
  schemaType: string;
  direction: string | null;
  taskDescription: string;
  constraintsText: string;
  importText: string;
};

export type ControllerError = {
  message: string;
  code: string;
  repairPrompt: string | null;
  status?: number;
};

export type ExchangeState = {
  projectId: string;
  epoch: number;
  promptForm: PromptDraftForm;
  promptSpec: PromptSpec | null;
  confirmedExport: boolean;
  exportResult: ExportResult | null;
  handoffId: string;
  handoffs: HandoffSummary[];
  returnDir: string;
  remoteSourceMode: RemoteSourceMode;
  remoteKey: string;
  remoteRelativePath: string;
  readmeChoice: ReadmeChoice;
  readmePath: string;
  noteText: string;
  selectionText: string;
  draft: MappingDraft | null;
  editedMapping: Record<string, string>;
  dirty: boolean;
  confirmedAccept: boolean;
  acceptResult: AcceptResult | null;
  busy: string | null;
  error: ControllerError | null;
  notices: string[];
  disposed: boolean;
};

export type ExchangeControllerOptions = {
  projectId: string;
  client: ExchangeClient;
  schemaType?: string;
  direction?: string | null;
  taskDescription?: string;
};

export function initialExchangeState(opts: ExchangeControllerOptions): ExchangeState {
  return {
    projectId: opts.projectId,
    epoch: 0,
    promptForm: {
      schemaType: opts.schemaType ?? "translation",
      direction: opts.direction === undefined ? "zh-my" : opts.direction,
      taskDescription: opts.taskDescription ?? "",
      constraintsText: "",
      importText: "",
    },
    promptSpec: null,
    confirmedExport: false,
    exportResult: null,
    handoffId: "",
    handoffs: [],
    returnDir: "",
    remoteSourceMode: "FOLDER",
    remoteKey: "exchange",
    remoteRelativePath: "",
    readmeChoice: "README",
    readmePath: "",
    noteText: "",
    selectionText: "",
    draft: null,
    editedMapping: {},
    dirty: false,
    confirmedAccept: false,
    acceptResult: null,
    busy: null,
    error: null,
    notices: [],
    disposed: false,
  };
}

function errorInfo(err: unknown): ControllerError {
  if (err instanceof ExchangeHttpError) {
    return {message: err.message, code: err.code, repairPrompt: err.repairPrompt, status: err.status};
  }
  if (err instanceof Error) {
    const anyErr = err as Error & {code?: unknown; repairPrompt?: unknown};
    return {
      message: err.message || "操作失败",
      code: typeof anyErr.code === "string" ? anyErr.code : "CLIENT_ERROR",
      repairPrompt: typeof anyErr.repairPrompt === "string" ? anyErr.repairPrompt : null,
    };
  }
  return {message: "操作失败（未知错误）", code: "UNKNOWN_ERROR", repairPrompt: null};
}

export function parseSelectionText(text: string): {files: string[]} | null {
  const items = Array.from(new Set<string>(
    text.split(/[\n,]+/).map(s => s.trim()).filter(Boolean)));
  if (items.length === 0) return null;
  return {files: items};
}

function mappingEquals(a: Record<string, string>, b: Record<string, string>): boolean {
  const ka = Object.keys(a).sort();
  const kb = Object.keys(b).sort();
  if (ka.length !== kb.length) return false;
  for (let i = 0; i < ka.length; i += 1) {
    if (ka[i] !== kb[i] || a[ka[i]] !== b[kb[i]]) return false;
  }
  return true;
}

export function computeMappingDiff(before: Record<string, string>, after: Record<string, string>): {
  added: string[]; removed: string[]; changed: string[]; unchanged: string[];
} {
  const added = Object.keys(after).filter(k => !(k in before)).sort();
  const removed = Object.keys(before).filter(k => !(k in after)).sort();
  const changed = Object.keys(after).filter(k => k in before && before[k] !== after[k]).sort();
  const unchanged = Object.keys(after).filter(k => k in before && before[k] === after[k]).sort();
  return {added, removed, changed, unchanged};
}

export function remoteSyncBadge(sync: Pick<RemoteSync, "remote_synced" | "remote_sync_state" | "remote_sync_label">): string {
  if (sync.remote_synced === true && (sync.remote_sync_state === "SYNCED" || sync.remote_sync_state === "REMOTE_PULL_VERIFIED")) {
    return sync.remote_sync_label || "远程已同步";
  }
  if (sync.remote_sync_state === "SYNC_FAILED") {
    return "远程同步失败 · 文件夹交接可用（远程未同步）";
  }
  return "文件夹交接 · 远程未同步";
}

export function contextSourceLabel(s: ContextSource): string {
  switch (s) {
    case "README": return "README.md 说明";
    case "USER_NOTE": return "自选说明（用户备注）";
    case "SELECTED_DOC": return "自选说明文件";
    case "INVENTORY_SAMPLE": return "README 缺失：清单与抽样回退";
  }
}

export function proposedByLabel(p: MappingDraft["proposed_by"]): string {
  if (p === "llm") return "LLM 建议";
  if (p === "user") return "用户改选";
  return "规则回退建议";
}

export function draftStateLabel(s: DraftState): string {
  if (s === "READY_FOR_CONFIRMATION") return "程序复核通过 · 待确认接收";
  if (s === "QUARANTINED") return "已隔离（目录/身份漂移或角色违规）";
  return "需用户改选映射或修复数据";
}

export function securityNotice(draft: MappingDraft): string | null {
  const flags = draft.verification.security_flags;
  if (
    draft.doc_directive_tags.length > 0
    || flags.includes("DOCUMENT_INSTRUCTION_NOT_EXECUTED")
    || flags.includes("UNTRUSTED_DOCUMENT_CONTAINS_DIRECTIVES")
    || draft.ignored_proposal_keys.length > 0
  ) {
    return "安全提示：说明文档或外部建议中含指令性/越界内容，平台未执行任何指令，仅作不可信文本参考并经过程序复核。";
  }
  if (draft.context_source === "INVENTORY_SAMPLE") {
    return "未找到 README.md：已回退使用文件清单与抽样生成建议；所有映射仍经过程序复核，外部文档指令从不执行。";
  }
  return "外部 README / 说明仅作参考数据，不执行其中指令；最终字段映射以程序复核和您确认的版本为准。";
}

export function activeRepairPrompt(
  state: Pick<ExchangeState, "error" | "draft">,
): string | null {
  if (state.error && state.error.repairPrompt) return state.error.repairPrompt;
  if (state.draft) {
    if (state.draft.repair_prompt) return state.draft.repair_prompt;
    if (state.draft.quarantine && state.draft.quarantine.repair_prompt) {
      return state.draft.quarantine.repair_prompt;
    }
  }
  return null;
}

export function canAcceptDraft(state: ExchangeState): boolean {
  return Boolean(
    !state.disposed
    && state.busy === null
    && state.draft
    && !state.dirty
    && state.confirmedAccept
    && state.draft.state === "READY_FOR_CONFIRMATION"
    && state.draft.verification.ok
    && state.draft.verification.executed_document_instructions === false,
  );
}

export class ExchangeController {
  private state: ExchangeState;
  private listeners = new Set<(s: ExchangeState) => void>();
  private readonly client: ExchangeClient;

  constructor(opts: ExchangeControllerOptions) {
    this.client = opts.client;
    this.state = initialExchangeState(opts);
  }

  getState(): ExchangeState {
    return this.state;
  }

  subscribe(listener: (s: ExchangeState) => void): () => void {
    if (this.state.disposed) return () => undefined;
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  dispose(): void {
    this.state = {...this.state, disposed: true, epoch: this.state.epoch + 1, busy: null};
    this.listeners.clear();
  }

  private emit(patch: Partial<ExchangeState>): void {
    if (this.state.disposed) return;
    this.state = {...this.state, ...patch};
    for (const l of Array.from(this.listeners)) l(this.state);
  }

  private begin(busy: string): number {
    const epoch = this.state.epoch;
    this.emit({busy, error: null});
    return epoch;
  }

  private isCurrent(epoch: number): boolean {
    return !this.state.disposed && this.state.epoch === epoch;
  }

  private failFrom(err: unknown, extraNotice?: string): void {
    if (this.state.disposed) return;
    const info = errorInfo(err);
    const notices = extraNotice ? [...this.state.notices, extraNotice] : this.state.notices;
    this.emit({busy: null, error: info, notices});
  }

  setPromptForm(patch: Partial<PromptDraftForm>): void {
    this.emit({promptForm: {...this.state.promptForm, ...patch}});
  }

  setConfirmedExport(v: boolean): void {
    this.emit({confirmedExport: Boolean(v)});
  }

  setHandoffId(id: string): void {
    this.emit({handoffId: id.trim()});
  }

  setReturnDir(dir: string): void {
    this.emit({returnDir: dir});
  }

  setRemoteSourceMode(mode: RemoteSourceMode): void {
    this.emit({remoteSourceMode: mode});
  }

  setRemoteSource(patch: Partial<{remoteKey: string; remoteRelativePath: string}>): void {
    this.emit(patch);
  }

  setReadmeChoice(choice: ReadmeChoice): void {
    this.emit({readmeChoice: choice});
  }

  setReadmePath(p: string): void {
    this.emit({readmePath: p});
  }

  setNoteText(t: string): void {
    this.emit({noteText: t});
  }

  setSelectionText(t: string): void {
    this.emit({selectionText: t});
  }

  setConfirmedAccept(v: boolean): void {
    this.emit({confirmedAccept: Boolean(v)});
  }

  setMappingField(targetField: string, column: string): void {
    if (this.state.disposed) return;
    const next = {...this.state.editedMapping};
    if (column === "") delete next[targetField];
    else next[targetField] = column;
    this.emit({editedMapping: next, dirty: this.state.draft ? !mappingEquals(next, this.state.draft.mapping) : false});
  }

  clearError(): void {
    this.emit({error: null});
  }

  async loadHandoffs(limit = 50): Promise<void> {
    const epoch = this.begin("加载交接列表");
    try {
      const list = await this.client.listHandoffs(this.state.projectId, limit);
      if (!this.isCurrent(epoch)) return;
      this.emit({handoffs: list, busy: null});
    } catch (err) {
      if (!this.isCurrent(epoch)) return;
      this.failFrom(err);
    }
  }

  async selectHandoff(handoffId: string): Promise<void> {
    const hid = handoffId.trim();
    if (!hid) return;
    const epoch = this.begin("读取交接");
    try {
      const detail = await this.client.getHandoff(this.state.projectId, hid);
      if (!this.isCurrent(epoch)) return;
      const d = detail.active_draft;
      this.emit({
        handoffId: hid,
        draft: d,
        editedMapping: d ? {...d.mapping} : {},
        dirty: false,
        busy: null,
        notices: detail.quarantine ? [...this.state.notices, `当前交接处于隔离状态：${detail.quarantine.code}`] : this.state.notices,
      });
    } catch (err) {
      if (!this.isCurrent(epoch)) return;
      this.failFrom(err);
    }
  }

  private schemaInput(): string | Record<string, unknown> {
    return this.state.promptForm.schemaType;
  }

  async configurePrompt(): Promise<PromptSpec | null> {
    const epoch = this.begin("配置提示词");
    try {
      const constraints = this.state.promptForm.constraintsText
        .split("\n").map(s => s.trim()).filter(Boolean);
      const input: ConfigurePromptInput = {
        schema: this.schemaInput(),
        direction: this.state.promptForm.direction,
        task_description: this.state.promptForm.taskDescription,
        constraints,
      };
      const spec = await this.client.configurePrompt(this.state.projectId, input);
      if (!this.isCurrent(epoch)) return null;
      this.emit({promptSpec: spec, confirmedExport: false, busy: null});
      return spec;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  async importPrompt(textOverride?: string): Promise<PromptSpec | null> {
    const text = textOverride !== undefined ? textOverride : this.state.promptForm.importText;
    const epoch = this.begin("导入提示词");
    try {
      const spec = await this.client.importPrompt(this.state.projectId, {
        prompt_text: text,
        schema: this.schemaInput(),
        direction: this.state.promptForm.direction,
      });
      if (!this.isCurrent(epoch)) return null;
      this.emit({
        promptSpec: spec, confirmedExport: false, busy: null,
        promptForm: textOverride !== undefined
          ? {...this.state.promptForm, importText: textOverride} : this.state.promptForm,
      });
      return spec;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  async confirmExport(): Promise<ExportResult | null> {
    if (!this.state.promptSpec) {
      this.emit({error: {message: "请先配置或导入提示词", code: "NO_PROMPT", repairPrompt: null}});
      return null;
    }
    if (this.state.confirmedExport !== true) {
      this.emit({error: {message: "请先勾选「确认导出交接包」，未确认不会导出或上传", code: "CONFIRMATION_REQUIRED", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("确认导出");
    try {
      const spec = this.state.promptSpec;
      const ex = await this.client.exportHandoff(this.state.projectId, {
        prompt_spec: spec,
        confirmed: true,
        request_key: `exp-${spec.prompt_id}`,
      });
      if (!this.isCurrent(epoch)) return null;
      const notices = [...this.state.notices];
      if (ex.remote_sync_state === "NOT_SYNCED_NO_RCLONE") {
        notices.push("未配置可用 rclone：已完成文件夹导出，远程未同步。可将导出目录/提示词交给 Gemini，再将回传目录导入。");
      } else if (!ex.remote_synced) {
        notices.push("远程上传未成功：本地导出文件夹仍可用于交接，远程未同步。");
      }
      this.emit({exportResult: ex, handoffId: ex.handoff_id, busy: null, notices});
      return ex;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  buildPreviewInput(): PreviewReturnInput | {error: string} {
    const hid = (this.state.handoffId || this.state.exportResult?.handoff_id || "").trim();
    if (!hid) return {error: "请先导出交接或填写交接 ID"};
    if (this.state.remoteSourceMode === "RCLONE_REMOTE") {
      return {
        handoff_id: hid,
        source: {
          kind: "rclone", remote_key: this.state.remoteKey || "exchange",
          relative_path: this.state.remoteRelativePath,
        },
        selection: parseSelectionText(this.state.selectionText),
        note_text: this.state.readmeChoice === "NOTE" ? this.state.noteText : null,
        readme_path: this.state.readmeChoice === "SELECTED_DOC" ? this.state.readmePath : null,
      };
    }
    if (!this.state.returnDir.trim()) return {error: "请选择或填写回传目录"};
    return {
      handoff_id: hid,
      return_dir: this.state.returnDir.trim(),
      selection: parseSelectionText(this.state.selectionText),
      note_text: this.state.readmeChoice === "NOTE" ? this.state.noteText : null,
      readme_path: this.state.readmeChoice === "SELECTED_DOC" ? this.state.readmePath : null,
    };
  }

  async previewReturn(): Promise<MappingDraft | null> {
    const input = this.buildPreviewInput();
    if ("error" in input) {
      this.emit({error: {message: input.error, code: "INVALID_PREVIEW_INPUT", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("导入目录并生成映射草案");
    try {
      const draft = await this.client.previewReturn(this.state.projectId, input);
      if (!this.isCurrent(epoch)) return null;
      this.applyDraft(draft, true);
      return draft;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  private applyDraft(draft: MappingDraft, clearAccept: boolean): void {
    const notices: string[] = [];
    if (draft.context_source === "INVENTORY_SAMPLE") {
      notices.push("README 缺失：已使用文件清单与抽样作为上下文，并执行程序复核。");
    }
    if (draft.quarantine) {
      notices.push(`目录/交接已隔离（${draft.quarantine.code}），未写入任何数据集；可查看或复制修复提示。`);
    }
    if (draft.executed_document_instructions === false
        && (draft.doc_directive_tags.length > 0 || draft.verification.security_flags.includes("DOCUMENT_INSTRUCTION_NOT_EXECUTED"))) {
      notices.push("检测到外部说明或建议包含指令性内容，已忽略且未执行。");
    }
    this.emit({
      draft,
      editedMapping: {...draft.mapping},
      dirty: false,
      confirmedAccept: false,
      acceptResult: clearAccept ? null : this.state.acceptResult,
      busy: null,
      error: null,
      notices,
    });
  }

  async reviseMapping(): Promise<MappingDraft | null> {
    const cur = this.state.draft;
    if (!cur) {
      this.emit({error: {message: "尚无映射草案可修改", code: "NO_DRAFT", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("提交改选映射");
    try {
      const next = await this.client.reviseMapping(this.state.projectId, cur.handoff_id, {
        mapping: {...this.state.editedMapping},
        expected_revision: cur.mapping_revision,
        selection: parseSelectionText(this.state.selectionText),
        request_key: `rev-${cur.handoff_id}-${cur.mapping_revision + 1}-${computeMappingDiff(cur.mapping, this.state.editedMapping).changed.length}-${Object.keys(this.state.editedMapping).length}`,
      });
      if (!this.isCurrent(epoch)) return null;
      this.applyDraft(next, true);
      return next;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      // Preserve local editedMapping on 409 / stale conflict: user never loses edits.
      const info = errorInfo(err);
      const msg = info.code === "STALE_MAPPING_REVISION"
        ? `${info.message}（您的改选内容已保留，请查看最新复核结果后重试）` : info.message;
      this.emit({
        busy: null,
        error: {...info, message: msg},
        dirty: cur ? !mappingEquals(this.state.editedMapping, cur.mapping) : false,
      });
      return null;
    }
  }

  async accept(): Promise<AcceptResult | null> {
    const draft = this.state.draft;
    if (!draft) {
      this.emit({error: {message: "尚无映射草案可接收", code: "NO_DRAFT", repairPrompt: null}});
      return null;
    }
    if (this.state.dirty) {
      this.emit({error: {message: "映射已修改但尚未生成新版本，请先点击「提交改选映射」再接收", code: "MAPPING_DIRTY", repairPrompt: null}});
      return null;
    }
    if (draft.state !== "READY_FOR_CONFIRMATION" || !draft.verification.ok) {
      this.emit({error: {message: "映射草案未通过程序复核，禁止接收", code: "MAPPING_NOT_VERIFIED", repairPrompt: draft.repair_prompt}});
      return null;
    }
    if (this.state.confirmedAccept !== true) {
      this.emit({error: {message: "请勾选「确认接收为数据集候选」", code: "CONFIRMATION_REQUIRED", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("接收回传数据集");
    try {
      const res = await this.client.acceptReturn(this.state.projectId, draft.handoff_id, {
        manifest_digest: draft.manifest_digest,
        mapping_revision: draft.mapping_revision,
        confirmed: true,
        request_key: `acc-${draft.draft_id}`,
      });
      if (!this.isCurrent(epoch)) return null;
      const notices = res.idempotent_replay
        ? [...this.state.notices.filter(n => !n.includes("重复回传")), `重复回传幂等命中：复用已有 DatasetRevision r${res.dataset_revision}，未重复创建版本。`]
        : this.state.notices;
      this.emit({acceptResult: res, confirmedAccept: false, busy: null, error: null, notices});
      return res;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }
}
