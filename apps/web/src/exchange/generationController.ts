/**
 * R6 06E generation return controller (framework-agnostic, React-wired by GenerationReturnPanel).
 *
 * - Holds user mapping edits across conflicts/network errors (`dirty` never wiped by refresh).
 * - sessionStorage only stores an UNTRUSTED exchangeHandoffId hint for refresh recovery;
 *   every use is re-verified live through verifyBinding (tag + prompt_digest + project).
 * - Epoch-guarded async completions; dispose() blocks late callbacks.
 */
import {GenerationReturnClientError} from "./generationTypes.ts";
import {
  buildGenerationLinks,
  buildGenerationRepairPromptText,
  contractFromDagHandoff,
  evaluateDraftAcceptanceGate,
} from "./generationTypes.ts";
import type {
  DagHandoffDetail, DagRunSummaryView, DatasetRevisionDetailView,
  GenerationHandoffContract, GenerationLinks, GenerationTaskContext,
} from "./generationTypes.ts";
import type {GenerationReturnClient} from "./generationClient.ts";
import {parseSelectionText} from "./controller.ts";
import type {
  ExportResult, HandoffDetail, MappingDraft,
} from "./types.ts";

function fallbackDownload(filename: string, text: string): void {
  if (typeof document === "undefined" || typeof URL === "undefined" || typeof Blob === "undefined") return;
  const blob = new Blob([text], {type: "text/plain;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement("a");
    a.href = url;
    a.download = filename.replace(/[\\/]/g, "_");
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function fallbackCopy(text: string): void {
  if (typeof navigator !== "undefined" && navigator.clipboard) {
    void navigator.clipboard.writeText(text);
  }
}

export type GenerationControllerError = {
  message: string;
  code: string;
  repairPrompt: string | null;
  status?: number;
};

export type ReadmeChoice06E = "README" | "NOTE" | "SELECTED_DOC";

export type GenerationReturnState = {
  projectId: string;
  context: GenerationTaskContext;
  epoch: number;
  disposed: boolean;
  busy: string | null;
  error: GenerationControllerError | null;
  notices: string[];

  contract: GenerationHandoffContract | null;
  dagHandoff: DagHandoffDetail | null;
  run: DagRunSummaryView | null;

  exchangeIdInput: string;
  exchangeHandoffId: string;
  exchangeDetail: HandoffDetail | null;
  exportResult: ExportResult | null;
  promptText: string;
  promptSha256Verified: boolean;

  confirmedExport: boolean;
  returnDir: string;
  readmeChoice: ReadmeChoice06E;
  noteText: string;
  readmePath: string;
  selectionText: string;

  draft: MappingDraft | null;
  editedMapping: Record<string, string>;
  dirty: boolean;
  confirmedAccept: boolean;

  repairPrompt: string | null;
  repairRequestedAt: string | null;
  outcome: import("./generationTypes.ts").GenerationReturnOutcome | null;
  datasetDetail: DatasetRevisionDetailView | null;
  filePreview: {fileId: string; data: Record<string, unknown>} | null;
};

export type GenerationControllerOptions = {
  projectId: string;
  client: GenerationReturnClient;
  context: GenerationTaskContext;
  storage?: Pick<Storage, "getItem" | "setItem" | "removeItem"> | null;
  now?: () => number; // epoch seconds
  onDownloadText?: (filename: string, text: string) => void;
  onCopyText?: (text: string) => void;
};

function defaultStorage(): Pick<Storage, "getItem" | "setItem" | "removeItem"> | null {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) return window.sessionStorage;
  } catch { /* storage disabled */ }
  return null;
}

function storageKey(projectId: string, dagHandoffId: string): string {
  return `xmodel.06e.exchange-hint.${projectId}.${dagHandoffId}`;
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

function errorInfo(err: unknown): GenerationControllerError {
  if (err instanceof GenerationReturnClientError) {
    return {message: err.message, code: err.code, repairPrompt: err.repairPrompt, status: err.status};
  }
  if (err instanceof Error) {
    const e = err as Error & {code?: unknown; repairPrompt?: unknown; status?: unknown; statusCode?: unknown};
    return {
      message: err.message || "操作失败",
      code: typeof e.code === "string" ? e.code : "CLIENT_ERROR",
      repairPrompt: typeof e.repairPrompt === "string" ? e.repairPrompt : null,
      status: typeof e.status === "number" ? e.status : (typeof e.statusCode === "number" ? e.statusCode : undefined),
    };
  }
  return {message: "操作失败（未知错误）", code: "UNKNOWN_ERROR", repairPrompt: null};
}

function remoteNotice(label: string, synced: boolean): string {
  if (synced) return `远程状态：${label}（请以 real_drive_verified 字段核对是否为真实 Drive 读回）`;
  return "文件夹交接可用 · 远程未同步（未声称 Drive 上传或读回验证）";
}

export class GenerationReturnController {
  private state: GenerationReturnState;
  private listeners = new Set<(s: GenerationReturnState) => void>();
  private readonly client: GenerationReturnClient;
  private readonly storage: Pick<Storage, "getItem" | "setItem" | "removeItem"> | null;
  private readonly now: () => number;

  constructor(opts: GenerationControllerOptions) {
    this.client = opts.client;
    this.storage = opts.storage === undefined ? defaultStorage() : opts.storage;
    this.now = opts.now ?? (() => Date.now() / 1000);
    this.downloadHandler = opts.onDownloadText ?? fallbackDownload;
    this.copyHandler = opts.onCopyText ?? fallbackCopy;
    this.state = {
      projectId: opts.projectId,
      context: {...opts.context},
      epoch: 0,
      disposed: false,
      busy: null,
      error: null,
      notices: [],
      contract: null,
      dagHandoff: null,
      run: null,
      exchangeIdInput: "",
      exchangeHandoffId: "",
      exchangeDetail: null,
      exportResult: null,
      promptText: "",
      promptSha256Verified: false,
      confirmedExport: false,
      returnDir: "",
      readmeChoice: "README",
      noteText: "",
      readmePath: "",
      selectionText: "",
      draft: null,
      editedMapping: {},
      dirty: false,
      confirmedAccept: false,
      repairPrompt: null,
      repairRequestedAt: null,
      outcome: null,
      datasetDetail: null,
      filePreview: null,
    };
  }

  getState(): GenerationReturnState {
    return this.state;
  }

  subscribe(listener: (s: GenerationReturnState) => void): () => void {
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

  private emit(patch: Partial<GenerationReturnState>): void {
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

  private failFrom(err: unknown, extra?: Partial<GenerationReturnState>): void {
    if (this.state.disposed) return;
    const info = errorInfo(err);
    this.emit({busy: null, error: info, ...(extra || {})});
  }

  private readHint(): string | null {
    try {
      const v = this.storage?.getItem(storageKey(this.state.projectId, this.state.context.dagHandoffId));
      return typeof v === "string" && v ? v : null;
    } catch {
      return null;
    }
  }

  private writeHint(value: string | null): void {
    try {
      if (!this.storage) return;
      const k = storageKey(this.state.projectId, this.state.context.dagHandoffId);
      if (value) this.storage.setItem(k, value);
      else this.storage.removeItem(k);
    } catch { /* ignore storage quota/denial */ }
  }

  setConfirmedExport(v: boolean): void {
    this.emit({confirmedExport: Boolean(v)});
  }

  setReturnDir(v: string): void {
    this.emit({returnDir: v});
  }

  setReadmeChoice(c: ReadmeChoice06E): void {
    this.emit({readmeChoice: c});
  }

  setNoteText(t: string): void {
    this.emit({noteText: t});
  }

  setReadmePath(p: string): void {
    this.emit({readmePath: p});
  }

  setSelectionText(t: string): void {
    this.emit({selectionText: t});
  }

  setExchangeIdInput(v: string): void {
    this.emit({exchangeIdInput: v.trim()});
  }

  setConfirmedAccept(v: boolean): void {
    this.emit({confirmedAccept: Boolean(v)});
  }

  clearError(): void {
    this.emit({error: null});
  }

  setMappingField(targetField: string, column: string): void {
    if (this.state.disposed) return;
    const next = {...this.state.editedMapping};
    if (column === "") delete next[targetField];
    else next[targetField] = column;
    this.emit({
      editedMapping: next,
      dirty: this.state.draft ? !mappingEquals(next, this.state.draft.mapping) : false,
    });
  }

  private applyVerifiedExchange(
    exchangeHandoffId: string,
    detail: HandoffDetail,
    keepLocalDraftEdits: boolean,
    promptText?: string,
    promptVerified?: boolean,
  ): Partial<GenerationReturnState> {
    const activeDraft = keepLocalDraftEdits && this.state.dirty ? this.state.draft : detail.active_draft;
    const patch: Partial<GenerationReturnState> = {
      exchangeHandoffId,
      exchangeIdInput: exchangeHandoffId,
      exchangeDetail: detail,
      exportResult: detail.export ?? this.state.exportResult,
      draft: activeDraft,
      editedMapping: activeDraft
        ? (keepLocalDraftEdits && this.state.dirty ? this.state.editedMapping : {...activeDraft.mapping})
        : {},
      dirty: keepLocalDraftEdits ? this.state.dirty : false,
      confirmedAccept: false,
    };
    if (promptText !== undefined) {
      patch.promptText = promptText;
      patch.promptSha256Verified = Boolean(promptVerified);
    }
    return patch;
  }

  async loadInitial(): Promise<boolean> {
    const epoch = this.begin("读取 06E 外部生成任务");
    try {
      const ctx = this.state.context;
      const [dag, run] = await Promise.all([
        this.client.getDagHandoff(this.state.projectId, ctx.dagHandoffId),
        this.client.getDagRun(this.state.projectId, ctx.runId),
      ]);
      if (!this.isCurrent(epoch)) return false;
      if (dag.project_id !== this.state.projectId || dag.run_id !== ctx.runId || dag.task_id !== ctx.taskId) {
        throw new GenerationReturnClientError("06A handoff 与当前 project/run/task 不匹配", {
          code: "DAG_HANDOFF_SCOPE_MISMATCH", status: 409,
        });
      }
      const contract = contractFromDagHandoff(dag);
      this.emit({dagHandoff: dag, run, contract, busy: null});

      // Refresh recovery: untrusted session hint is always verified live via binding guard.
      const hint = this.readHint();
      if (hint) {
        try {
          const bound = await this.client.verifyBinding(this.state.projectId, {
            dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: hint,
            runId: ctx.runId, taskId: ctx.taskId,
          });
          if (!this.isCurrent(epoch)) return false;
          // Idempotent replay with deterministic request_key returns existing export receipt
          // (server returns stored export_json without rewriting files) -> recovers exact PROMPT.md.
          const res = await this.client.exportForDagHandoff(this.state.projectId, dag, {confirmed: true});
          if (!this.isCurrent(epoch)) return false;
          this.emit({
            ...this.applyVerifiedExchange(res.exchangeHandoffId, bound.exchangeDetail, false, res.promptText, true),
            exportResult: res.exportResult,
            notices: [...this.state.notices, "刷新后已按原幂等键恢复交接包与已核验提示词（未重复创建交接）"],
          });
        } catch {
          // Stale hint from another run/storage corruption: ignore silently, keep clean unbound state.
          this.writeHint(null);
        }
      }
      return true;
    } catch (err) {
      if (!this.isCurrent(epoch)) return false;
      this.failFrom(err);
      return false;
    }
  }

  async refresh(): Promise<boolean> {
    const epoch = this.begin("刷新执行与草案状态");
    try {
      const ctx = this.state.context;
      const dag = await this.client.getDagHandoff(this.state.projectId, ctx.dagHandoffId);
      const run = await this.client.getDagRun(this.state.projectId, ctx.runId);
      if (!this.isCurrent(epoch)) return false;
      const patch: Partial<GenerationReturnState> = {dagHandoff: dag, run, busy: null};
      if (this.state.exchangeHandoffId) {
        const bound = await this.client.verifyBinding(this.state.projectId, {
          dagHandoffId: ctx.dagHandoffId, exchangeHandoffId: this.state.exchangeHandoffId,
          runId: ctx.runId, taskId: ctx.taskId,
        });
        if (!this.isCurrent(epoch)) return false;
        Object.assign(patch, this.applyVerifiedExchange(bound.exchangeDetail.handoff_id, bound.exchangeDetail, true));
      }
      this.emit(patch);
      return true;
    } catch (err) {
      if (!this.isCurrent(epoch)) return false;
      this.failFrom(err); // preserves draft & editedMapping
      return false;
    }
  }

  async exportAndLoadPrompt(): Promise<boolean> {
    if (!this.state.dagHandoff) {
      this.emit({error: {message: "请先加载外部任务上下文", code: "DAG_HANDOFF_NOT_LOADED", repairPrompt: null}});
      return false;
    }
    if (this.state.confirmedExport !== true) {
      this.emit({error: {message: "请先勾选确认导出交接包（未确认不会导出或上传）", code: "CONFIRMATION_REQUIRED", repairPrompt: null}});
      return false;
    }
    const epoch = this.begin("导出/恢复 06E 提示词交接包");
    try {
      const res = await this.client.exportForDagHandoff(this.state.projectId, this.state.dagHandoff, {confirmed: true});
      if (!this.isCurrent(epoch)) return false;
      const bound = await this.client.verifyBinding(this.state.projectId, {
        dagHandoffId: this.state.context.dagHandoffId, exchangeHandoffId: res.exchangeHandoffId,
        runId: this.state.context.runId, taskId: this.state.context.taskId,
      });
      if (!this.isCurrent(epoch)) return false;
      this.writeHint(res.exchangeHandoffId);
      const notices = [
        ...this.state.notices,
        res.remoteSynced
          ? res.remoteSyncLabel
          : remoteNotice(res.remoteSyncLabel, res.remoteSynced),
        res.exportResult.idempotent_replay ? "幂等恢复已有交接包，未重复导出或创建交接" : "交接包已导出并通过 SHA-256 核验",
      ];
      this.emit({
        ...this.applyVerifiedExchange(res.exchangeHandoffId, bound.exchangeDetail, false, res.promptText, true),
        exportResult: res.exportResult,
        contract: res.contract,
        notices,
        busy: null,
        error: null,
      });
      return true;
    } catch (err) {
      if (!this.isCurrent(epoch)) return false;
      this.failFrom(err);
      return false;
    }
  }

  downloadPrompt(): void {
    if (!this.state.promptText || !this.state.promptSha256Verified) {
      this.emit({error: {message: "提示词尚未导出或 SHA-256 未核验，禁止下载未核验文本冒充交接提示词", code: "PROMPT_NOT_VERIFIED", repairPrompt: null}});
      return;
    }
    if (this.downloadHandler) this.downloadHandler("PROMPT.md", this.state.promptText);
  }

  copyPrompt(): void {
    if (this.state.promptText && this.copyHandler) this.copyHandler(this.state.promptText);
  }

  private downloadHandler?: (filename: string, text: string) => void;
  private copyHandler?: (text: string) => void;

  setTransferHandlers(handlers: {
    onDownloadText?: (filename: string, text: string) => void;
    onCopyText?: (text: string) => void;
  }): void {
    this.downloadHandler = handlers.onDownloadText;
    this.copyHandler = handlers.onCopyText;
  }

  async loadExchangeHandoff(): Promise<boolean> {
    const target = this.state.exchangeIdInput.trim();
    if (!target) {
      this.emit({error: {message: "请输入要读取的 exchange handoff_id", code: "INVALID_HANDOFF_ID", repairPrompt: null}});
      return false;
    }
    const epoch = this.begin("校验并绑定 exchange handoff_id");
    try {
      const bound = await this.client.verifyBinding(this.state.projectId, {
        dagHandoffId: this.state.context.dagHandoffId, exchangeHandoffId: target,
        runId: this.state.context.runId, taskId: this.state.context.taskId,
      });
      if (!this.isCurrent(epoch)) return false;
      this.writeHint(target);
      const ex = bound.exchangeDetail.export;
      let pText = "";
      let pOk = false;
      if (ex) {
        // Full prompt text is recovered via explicit idempotent export button; metadata is still shown.
        const promptRes = await this.client.exportForDagHandoff(this.state.projectId, bound.dagHandoff, {confirmed: true});
        if (!this.isCurrent(epoch)) return false;
        if (promptRes.exchangeHandoffId === target) {
          pText = promptRes.promptText;
          pOk = promptRes.promptSha256Verified;
        }
      }
      this.emit({
        ...this.applyVerifiedExchange(target, bound.exchangeDetail, false, pText, pOk),
        notices: [...this.state.notices, `已核验并绑定交接 ${target}（与当前 dag_handoff 标签一致）`],
        busy: null,
      });
      return true;
    } catch (err) {
      if (!this.isCurrent(epoch)) return false;
      this.failFrom(err); // verified binding (exchangeHandoffId) stays untouched on failed verify
      return false;
    }
  }

  async previewReturn(): Promise<MappingDraft | null> {
    const hid = this.state.exchangeHandoffId || this.state.exchangeIdInput.trim();
    if (!hid) {
      this.emit({error: {message: "请先导出交接包或先点击「绑定并读取交接」验证已有交接 ID", code: "EXCHANGE_HANDOFF_NOT_BOUND", repairPrompt: null}});
      return null;
    }
    if (!this.state.returnDir.trim()) {
      this.emit({error: {message: "请选择或填写回传目录路径", code: "RETURN_DIR_REQUIRED", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("导入回传目录并核对字段差异");
    try {
      const draft = await this.client.previewTaskReturn(this.state.projectId, this.state.context, {
        exchangeHandoffId: hid,
        returnDir: this.state.returnDir.trim() || null,
        selection: parseSelectionText(this.state.selectionText),
        noteText: this.state.readmeChoice === "NOTE" ? this.state.noteText : null,
        readmePath: this.state.readmeChoice === "SELECTED_DOC" ? this.state.readmePath || null : null,
      });
      if (!this.isCurrent(epoch)) return null;
      let detail = this.state.exchangeDetail;
      try {
        const bound = await this.client.verifyBinding(this.state.projectId, {
          dagHandoffId: this.state.context.dagHandoffId, exchangeHandoffId: hid,
          runId: this.state.context.runId, taskId: this.state.context.taskId,
        });
        if (this.isCurrent(epoch)) detail = bound.exchangeDetail;
      } catch { /* keep returned draft; accept re-verifies server-side anyway */ }
      if (!this.isCurrent(epoch)) return null;
      const notices: string[] = [
        `字段核对完成：状态 ${draft.state} · mapping_revision=${draft.mapping_revision} · 未映射必填 ${draft.field_diff.unmapped_required_fields.join(",") || "无"}`,
      ];
      if (draft.context_source === "INVENTORY_SAMPLE") notices.push("README.md 缺失：已回退使用文件清单与抽样复核。");
      if (draft.verification.security_flags.length > 0 || draft.doc_directive_tags.length > 0) {
        notices.push("说明文档含指令性文本或安全标记：平台未执行任何外部指令。");
      }
      this.emit({
        exchangeHandoffId: hid,
        draft,
        editedMapping: {...draft.mapping},
        dirty: false,
        confirmedAccept: false,
        exchangeDetail: detail,
        repairPrompt: draft.state !== "READY_FOR_CONFIRMATION" ? draft.repair_prompt : null,
        notices,
        busy: null,
        error: null,
      });
      return draft;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  async reviseMapping(): Promise<MappingDraft | null> {
    const draft = this.state.draft;
    const hid = this.state.exchangeHandoffId;
    if (!draft || !hid) {
      this.emit({error: {message: "尚无已核验映射草案可改选", code: "NO_DRAFT", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("提交改选映射（新 mapping_revision）");
    try {
      const next = await this.client.reviseTaskMapping(this.state.projectId, this.state.context, {
        exchangeHandoffId: hid,
        mapping: {...this.state.editedMapping},
        expectedRevision: draft.mapping_revision,
        selection: parseSelectionText(this.state.selectionText) ?? draft.selection,
      });
      if (!this.isCurrent(epoch)) return null;
      const bound = await this.client.verifyBinding(this.state.projectId, {
        dagHandoffId: this.state.context.dagHandoffId, exchangeHandoffId: hid,
        runId: this.state.context.runId, taskId: this.state.context.taskId,
      }).catch(() => null);
      if (!this.isCurrent(epoch)) return null;
      this.emit({
        draft: next,
        editedMapping: {...next.mapping},
        dirty: false,
        confirmedAccept: false,
        exchangeDetail: bound?.exchangeDetail ?? this.state.exchangeDetail,
        repairPrompt: next.state !== "READY_FOR_CONFIRMATION" ? next.repair_prompt : null,
        notices: [...this.state.notices, `已生成 mapping_revision=${next.mapping_revision}，原映射差异已记录`],
        busy: null,
        error: null,
      });
      return next;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      const info = errorInfo(err);
      // Never wipe user's local mapping edits on conflict/timeout.
      this.emit({
        busy: null,
        error: {
          ...info,
          message: info.code === "STALE_MAPPING_REVISION" || info.status === 409
            ? `${info.message}（本地改选已保留，请刷新最新复核结果后重试）` : info.message,
        },
      });
      return null;
    }
  }

  async initiateRepair(): Promise<string | null> {
    const contract = this.state.contract;
    const draft = this.state.draft;
    const expected = draft?.field_diff.expected_fields ?? contract?.target_schema.fields ?? [];
    const required = draft?.field_diff.required_fields ?? contract?.target_schema.required ?? [];
    const observed = draft?.field_diff.observed_columns ?? draft?.observed_columns ?? [];
    const issues = draft?.verification.issues?.length
      ? draft.verification.issues
      : (this.state.error ? [{code: this.state.error.code, detail: this.state.error.message}] : [
          {code: "MANUAL_REPAIR_REQUEST", detail: "用户主动发起修复：请按目标 schema 重新核对回传文件与 manifest.json"},
        ]);
    const prompt = (draft && draft.repair_prompt && !this.state.error)
      ? draft.repair_prompt
      : buildGenerationRepairPromptText({
          projectId: this.state.projectId,
          exchangeHandoffId: this.state.exchangeHandoffId || this.state.exchangeIdInput || "(未绑定)",
          dagHandoffId: this.state.context.dagHandoffId,
          expectedFields: expected,
          requiredFields: required,
          observedColumns: observed,
          issues: issues.map(i => ({code: i.code, detail: i.detail})),
          manifestState: draft?.manifest_diff.state ?? null,
          code: draft?.quarantine?.code
            || (this.state.error && this.state.error.code !== "CLIENT_ERROR" ? this.state.error.code : "MAPPING_OR_FIELD_DIFF_REPAIR"),
          reason: issues[0]?.detail,
        });
    const nowIso = new Date(this.now() * 1000).toISOString();
    // Verify external task is still parked / not auto-advanced by initiating repair.
    let runState = this.state.run?.state ?? "UNKNOWN";
    let taskStatus = this.state.dagHandoff?.task_status ?? "UNKNOWN";
    try {
      const dag = await this.client.getDagHandoff(this.state.projectId, this.state.context.dagHandoffId);
      const run = await this.client.getDagRun(this.state.projectId, this.state.context.runId);
      if (this.state.disposed) return null;
      taskStatus = dag.task_status ?? dag.state;
      runState = run.state;
      this.emit({dagHandoff: dag, run});
    } catch { /* keep last known state label */ }
    this.emit({
      repairPrompt: prompt,
      repairRequestedAt: nowIso,
      error: this.state.error && this.state.error.repairPrompt ? null : this.state.error,
      notices: [
        ...this.state.notices,
        `已生成修复提示（未发送给 Gemini、未上传 Drive、未执行任何指令）；当前外部任务状态 run=${runState} / task=${taskStatus}`,
      ],
    });
    return prompt;
  }

  canAcceptState(): {ok: boolean; code: string | null; reason: string} {
    if (this.state.disposed) return {ok: false, code: "DISPOSED", reason: "组件已卸载"};
    if (this.state.busy !== null) return {ok: false, code: "BUSY", reason: this.state.busy};
    if (!this.state.draft) return {ok: false, code: "NO_DRAFT", reason: "尚无映射草案"};
    if (this.state.dirty) return {ok: false, code: "MAPPING_DIRTY", reason: "有未提交的映射改选，请先提交改选或重新预览"};
    if (!this.state.confirmedAccept) return {ok: false, code: "CONFIRMATION_REQUIRED", reason: "请先勾选确认接收"};
    const hid = this.state.exchangeHandoffId;
    const gate = evaluateDraftAcceptanceGate({
      draft: this.state.draft,
      detail: this.state.exchangeDetail,
      projectId: this.state.projectId,
      handoffId: hid,
      nowEpoch: this.now(),
      draftTtlSeconds: this.state.contract?.draft_ttl_seconds ?? 0,
      draftId: this.state.draft.draft_id,
      draftDigest: this.state.draft.draft_digest,
      manifestDigest: this.state.draft.manifest_digest,
    });
    return gate.ok
      ? {ok: true, code: null, reason: gate.message}
      : {ok: false, code: gate.code, reason: gate.message};
  }

  async acceptReturn(): Promise<import("./generationTypes.ts").GenerationReturnOutcome | null> {
    const gate = this.canAcceptState();
    if (!gate.ok || !this.state.draft) {
      this.emit({error: {
        message: gate.reason, code: gate.code || "ACCEPT_GATE_BLOCKED",
        repairPrompt: this.state.repairPrompt,
      }});
      return null;
    }
    const epoch = this.begin("确认接收为 DatasetRevision 并回写执行任务");
    try {
      const outcome = await this.client.acceptTaskReturn(this.state.projectId, this.state.context, {
        exchangeHandoffId: this.state.exchangeHandoffId,
        draft: this.state.draft,
        confirmed: true,
        background: false,
        planId: this.state.context.planId ?? null,
        nowEpoch: this.now(),
      });
      if (!this.isCurrent(epoch)) return null;
      let dag: DagHandoffDetail | null = this.state.dagHandoff;
      let run: DagRunSummaryView | null = this.state.run;
      try {
        const [d2, r2] = await Promise.all([
          this.client.getDagHandoff(this.state.projectId, this.state.context.dagHandoffId),
          this.client.getDagRun(this.state.projectId, this.state.context.runId),
        ]);
        if (this.isCurrent(epoch)) {
          dag = d2; run = r2;
        }
      } catch { /* outcome already carries verified commit receipts */ }
      if (!this.isCurrent(epoch)) return null;
      const notices = [
        ...this.state.notices,
        `已生成 DatasetRevision ${outcome.datasetId} r${outcome.datasetRevision}（行数 ${outcome.dataset.rows}），回写 06A 外部任务后 run=${outcome.runState}`,
      ];
      if (outcome.idempotentReplay || outcome.duplicate) {
        notices.push("重复回传幂等命中：复用已有 DatasetRevision 与已提交外部回执，未重复创建版本。");
      }
      this.emit({
        outcome,
        datasetDetail: outcome.datasetDetail,
        dagHandoff: dag,
        run,
        confirmedAccept: false,
        repairPrompt: null,
        notices,
        busy: null,
        error: null,
      });
      return outcome;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      const info = errorInfo(err);
      // Refresh handoff detail best-effort so quarantine/new revision shows up, while preserving draft selection.
      let detail = this.state.exchangeDetail;
      try {
        detail = await this.client.exchange.getHandoff(this.state.projectId, this.state.exchangeHandoffId);
      } catch { /* keep last known detail */ }
      if (!this.isCurrent(epoch)) return null;
      this.emit({
        busy: null,
        exchangeDetail: detail,
        error: info,
        ...(info.repairPrompt ? {repairPrompt: info.repairPrompt} : {}),
      });
      return null;
    }
  }

  async openDatasetDetail(): Promise<DatasetRevisionDetailView | null> {
    const o = this.state.outcome;
    const dref = o?.datasetRef ?? this.state.exchangeDetail?.dataset_ref ?? null;
    if (!dref) {
      this.emit({error: {message: "尚无已接收 DatasetRevision 可查看", code: "NO_DATASET_REF", repairPrompt: null}});
      return null;
    }
    const epoch = this.begin("读取 DatasetRevision 详情");
    try {
      const detail = await this.client.getDatasetRevision(this.state.projectId, dref.id, dref.revision);
      if (!this.isCurrent(epoch)) return null;
      this.emit({datasetDetail: detail, busy: null, error: null});
      return detail;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  async openDatasetFile(fileId: string): Promise<Record<string, unknown> | null> {
    const ds = this.state.datasetDetail;
    const o = this.state.outcome;
    const datasetId = ds?.id ?? o?.datasetId;
    const revision = ds?.revision ?? o?.datasetRevision;
    if (!datasetId || !revision) return null;
    const epoch = this.state.epoch;
    this.emit({busy: "预览数据集文件"});
    try {
      const data = await this.client.previewDatasetFile(this.state.projectId, datasetId, fileId, revision, 0, 5);
      if (!this.isCurrent(epoch)) return null;
      this.emit({filePreview: {fileId, data}, busy: null, error: null});
      return data;
    } catch (err) {
      if (!this.isCurrent(epoch)) return null;
      this.failFrom(err);
      return null;
    }
  }

  links(): GenerationLinks {
    const planId = this.state.context.planId ?? this.state.run?.plan_revision_id ?? this.state.run?.plan_id ?? null;
    const dref = this.state.outcome?.datasetRef ?? this.state.exchangeDetail?.dataset_ref ?? null;
    return buildGenerationLinks({
      projectId: this.state.projectId,
      planId,
      runId: this.state.context.runId,
      taskId: this.state.context.taskId,
      dagHandoffId: this.state.context.dagHandoffId,
      exchangeHandoffId: this.state.exchangeHandoffId || null,
      datasetId: dref?.id ?? null,
      datasetRevision: dref?.revision ?? null,
    });
  }
}

export type {GenerationTaskContext};
