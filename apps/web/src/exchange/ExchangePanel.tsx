/**
 * R6 03B Gemini & Drive handoff panel.
 *
 * Read models + user intents only:
 * - No shell, process spawning, dynamic code evaluation, credential fields or rclone bindings in browser.
 * - External README / LLM notes are rendered as escaped text inside <pre>/<p>.
 * - Pure `ExchangeView` supports deterministic SSR testing; `ExchangePanel` wires controller.
 */
import {useEffect, useRef, useState} from "react";
import type {ChangeEvent, ReactElement} from "react";
import {ExchangeController} from "./controller.ts";
import type {
  ExchangeState, PromptDraftForm, ReadmeChoice, RemoteSourceMode,
} from "./controller.ts";
import {
  activeRepairPrompt,
  canAcceptDraft,
  contextSourceLabel,
  draftStateLabel,
  proposedByLabel,
  remoteSyncBadge,
  securityNotice,
} from "./controller.ts";
import type {ExchangeClient} from "./client.ts";
import type {MappingDraft, PromptSpec} from "./types.ts";

export type ExchangeViewProps = {
  state: ExchangeState;
  onPromptFormChange?: (patch: Partial<PromptDraftForm>) => void;
  onConfigurePrompt?: () => void;
  onImportPrompt?: () => void;
  onImportPromptFileText?: (text: string) => void;
  onConfirmedExportChange?: (v: boolean) => void;
  onExport?: () => void;
  onHandoffIdChange?: (v: string) => void;
  onLoadHandoff?: (handoffId: string) => void;
  onReturnDirChange?: (v: string) => void;
  onRemoteSourceModeChange?: (m: RemoteSourceMode) => void;
  onRemoteKeyChange?: (v: string) => void;
  onRemoteRelativePathChange?: (v: string) => void;
  onReadmeChoiceChange?: (c: ReadmeChoice) => void;
  onReadmePathChange?: (v: string) => void;
  onNoteTextChange?: (v: string) => void;
  onSelectionTextChange?: (v: string) => void;
  onPreviewReturn?: () => void;
  onMappingFieldChange?: (target: string, column: string) => void;
  onReviseMapping?: () => void;
  onConfirmedAcceptChange?: (v: boolean) => void;
  onAccept?: () => void;
  onCopyPrompt?: (text: string) => void;
  onDownloadPrompt?: (filename: string, text: string) => void;
  onCopyRepairPrompt?: (text: string) => void;
  onDownloadRepairPrompt?: (filename: string, text: string) => void;
};

function promptSourceLabel(p: PromptSpec): string {
  return p.source === "IMPORTED" ? "导入提示词" : "配置提示词";
}

function baselineKindLabel(kind?: string): string {
  if (kind === "previous_revision") return "相对上一版本";
  if (kind === "heuristic") return "相对规则基线";
  if (kind === "empty") return "初始空映射";
  return "相对基线";
}

function MappingDiffBlock({draft}: {draft: MappingDraft}): ReactElement {
  const md = draft.mapping_diff;
  const fd = draft.field_diff;
  return (
    <div className="exchange-diff-box" data-testid="mapping-field-diff">
      <h5>字段与映射差异（{baselineKindLabel(md.baseline_kind)}）</h5>
      <p>
        新增映射 {md.added.length} 项
        {md.added.length > 0 ? `（${md.added.join(", ")}）` : ""}；
        移除 {md.removed.length} 项
        {md.removed.length > 0 ? `（${md.removed.join(", ")}）` : ""}；
        变更 {Object.keys(md.changed).length} 项。
      </p>
      {Object.entries(md.changed).map(([k, ch]) => (
        <div key={k} data-testid={`mapping-diff-changed-${k}`}>
          字段 <code>{k}</code>：<code>{ch.from}</code> → <code>{ch.to}</code>
        </div>
      ))}
      {fd.manifest_mapping_diff && fd.manifest_mapping_diff.has_changes && (
        <p data-testid="manifest-mapping-diff-note">
          与 manifest.json 声明映射不一致：变更 {Object.keys(fd.manifest_mapping_diff.changed).length} 项、
          新增 {fd.manifest_mapping_diff.added.length} 项、移除 {fd.manifest_mapping_diff.removed.length} 项（已采用当前复核映射）。
        </p>
      )}
      <p>
        未映射必填字段：
        {fd.unmapped_required_fields.length > 0 ? fd.unmapped_required_fields.join(", ") : "无"}；
        未知源列：{fd.unknown_source_columns.length > 0 ? fd.unknown_source_columns.join(", ") : "无"}；
        尚未使用的观测列：{fd.observed_unmapped_columns.length > 0 ? fd.observed_unmapped_columns.join(", ") : "无"}。
      </p>
    </div>
  );
}

export function ExchangeView(props: ExchangeViewProps): ReactElement {
  const {state} = props;
  const pf = state.promptForm;
  const draft = state.draft;
  const repairPrompt = activeRepairPrompt(state);
  const acceptDisabled = !canAcceptDraft(state);

  const handlePromptFile = (e: ChangeEvent<HTMLInputElement>): void => {
    const file = e.currentTarget.files && e.currentTarget.files[0];
    if (!file || !props.onImportPromptFileText) return;
    void file.text().then(text => props.onImportPromptFileText?.(text));
  };

  return (
    <section className="exchange-panel" aria-label="Gemini 与 Drive 交接" data-testid="exchange-panel">
      <header className="exchange-header">
        <h3>Gemini 与 Drive 交接</h3>
        <p className="exchange-subtitle">
          prompt + schema → manifest → mapping draft；先预览复核、用户确认后再接收。de-exchange 固定 eb6610ed · Node 24 受控进程。
        </p>
        <p className="exchange-boundary-note">
          浏览器不持有 shell、rclone 配置或云端凭据；外部 README / 说明中的指令从不执行。
        </p>
      </header>

      {state.error && (
        <div className="exchange-error" role="alert" data-testid="exchange-error">
          <strong>操作未完成（{state.error.code}）：</strong>{state.error.message}
        </div>
      )}
      {state.notices.length > 0 && (
        <ul className="exchange-notices" aria-live="polite" data-testid="exchange-notices">
          {state.notices.slice(-6).map((n, i) => <li key={`${i}-${n.slice(0, 12)}`}>{n}</li>)}
        </ul>
      )}

      <section className="exchange-step" aria-label="配置或导入提示词">
        <h4>1. 配置或导入提示词</h4>
        <div className="exchange-form-grid">
          <label>
            目标 schema
            <input
              aria-label="提示词目标 schema"
              value={pf.schemaType}
              onChange={e => props.onPromptFormChange?.({schemaType: e.currentTarget.value})}
            />
          </label>
          <label>
            语言方向
            <select
              aria-label="提示词语言方向"
              value={pf.direction ?? ""}
              onChange={e => props.onPromptFormChange?.({direction: e.currentTarget.value || null})}
            >
              <option value="zh-my">zh-my（中 → 缅）</option>
              <option value="my-zh">my-zh（缅 → 中）</option>
              <option value="">不限定</option>
            </select>
          </label>
        </div>
        <label>
          任务说明
          <textarea
            aria-label="任务说明"
            rows={3}
            value={pf.taskDescription}
            onChange={e => props.onPromptFormChange?.({taskDescription: e.currentTarget.value})}
          />
        </label>
        <label>
          附加约束（每行一条）
          <textarea
            aria-label="附加约束（每行一条）"
            rows={2}
            value={pf.constraintsText}
            onChange={e => props.onPromptFormChange?.({constraintsText: e.currentTarget.value})}
          />
        </label>
        <button type="button" data-testid="exchange-configure-prompt" onClick={() => props.onConfigurePrompt?.()} disabled={state.busy !== null}>
          生成配置提示词
        </button>

        <div className="exchange-import-box">
          <label>
            导入已有提示词（文本）
            <textarea
              aria-label="导入提示词文本"
              rows={3}
              value={pf.importText}
              onChange={e => props.onPromptFormChange?.({importText: e.currentTarget.value})}
            />
          </label>
          <button type="button" data-testid="exchange-import-prompt" onClick={() => props.onImportPrompt?.()} disabled={state.busy !== null}>
            导入提示词并绑定协议
          </button>
          <label>
            或选择本地提示词文件（.md/.txt，浏览器只读取文本上传，不传本机路径）
            <input type="file" accept=".md,.txt" aria-label="选择提示词文件" onChange={handlePromptFile} />
          </label>
        </div>

        {state.promptSpec && (
          <div className="exchange-prompt-preview" data-testid="exchange-prompt-summary">
            <p>
              {promptSourceLabel(state.promptSpec)} · <code>{state.promptSpec.prompt_id}</code> ·
              摘要 <code>{state.promptSpec.digest.slice(0, 16)}</code> · 字段 {state.promptSpec.target_schema.fields.join(", ")}
            </p>
            <pre data-testid="exchange-prompt-text">{state.promptSpec.prompt_text.slice(0, 12000)}</pre>
            <button type="button" onClick={() => props.onCopyPrompt?.(state.promptSpec!.prompt_text)}>复制提示词</button>
            <button
              type="button"
              data-testid="exchange-download-prompt"
              onClick={() => props.onDownloadPrompt?.("PROMPT.md", state.promptSpec!.prompt_text)}
            >
              下载提示词 (.md)
            </button>
          </div>
        )}
      </section>

      <section className="exchange-step" aria-label="确认导出与远程同步">
        <h4>2. 确认导出交接包</h4>
        <label className="exchange-confirm-label">
          <input
            type="checkbox"
            data-testid="exchange-export-confirm"
            checked={state.confirmedExport}
            onChange={e => props.onConfirmedExportChange?.(e.currentTarget.checked)}
          />
          确认导出到隔离交接目录（未确认不会写出文件；配置可用 rclone 时才尝试远程同步）
        </label>
        <div>
          <button
            type="button"
            data-testid="exchange-export-btn"
            disabled={!state.confirmedExport || !state.promptSpec || state.busy !== null}
            onClick={() => props.onExport?.()}
          >
            确认导出
          </button>
          <span data-testid="export-busy">{state.busy ? `进行中：${state.busy}` : ""}</span>
        </div>

        {state.exportResult && (
          <div className="exchange-export-summary" data-testid="exchange-export-summary">
            <p>
              交接 ID：<code data-testid="export-handoff-id">{state.exportResult.handoff_id}</code> ·
              packageId：<code>{state.exportResult.package_id}</code>
            </p>
            <p className="remote-sync-badge" data-testid="remote-sync-badge">
              远程状态：<strong>{remoteSyncBadge(state.exportResult.remote_sync)}</strong>
            </p>
            <p>
              导出请求清单摘要：<code>{state.exportResult.manifest_digest.slice(0, 16)}</code> ·
              文件 {state.exportResult.files.length} 个（PROMPT.md / schema.json / request-manifest.json）
            </p>
            <button
              type="button"
              onClick={() => props.onDownloadPrompt?.("request-manifest.json", JSON.stringify(state.exportResult!.request_manifest, null, 2))}
            >
              下载导出清单 JSON
            </button>
          </div>
        )}
      </section>

      <section className="exchange-step" aria-label="选定目录导入与说明来源">
        <h4>3. 选定目录导入与说明来源</h4>
        <div className="exchange-form-grid">
          <label>
            回传来源方式
            <select
              aria-label="回传来源方式"
              value={state.remoteSourceMode}
              onChange={e => props.onRemoteSourceModeChange?.(e.currentTarget.value as RemoteSourceMode)}
            >
              <option value="FOLDER">本地/共享文件夹交接（远程未同步也可导入）</option>
              <option value="RCLONE_REMOTE">rclone 远程目录拉取（Host 受控）</option>
            </select>
          </label>
          <label>
            交接 ID
            <input
              aria-label="交接 ID"
              value={state.handoffId}
              placeholder="导出后自动填入，或粘贴已有 handoff_id"
              onChange={e => props.onHandoffIdChange?.(e.currentTarget.value)}
            />
          </label>
        </div>

        {state.remoteSourceMode === "FOLDER" ? (
          <label>
            选定回传目录（由 Host 校验与读取，浏览器不直接访问文件系统）
            <input
              data-testid="exchange-return-dir"
              aria-label="选定回传目录"
              value={state.returnDir}
              placeholder="例如回传解压目录或共享盘挂载目录"
              onChange={e => props.onReturnDirChange?.(e.currentTarget.value)}
            />
          </label>
        ) : (
          <div className="exchange-form-grid">
            <label>
              逻辑远端名称（非凭据，rclone remote 绑定由 Host 管理）
              <input
                aria-label="逻辑远端名称"
                value={state.remoteKey}
                onChange={e => props.onRemoteKeyChange?.(e.currentTarget.value)}
              />
            </label>
            <label>
              远端相对目录（禁止 .. 与绝对路径）
              <input
                aria-label="远端相对目录"
                value={state.remoteRelativePath}
                onChange={e => props.onRemoteRelativePathChange?.(e.currentTarget.value)}
              />
            </label>
          </div>
        )}

        <div className="exchange-form-grid">
          <label>
            映射上下文来源
            <select
              aria-label="说明来源选择"
              value={state.readmeChoice}
              onChange={e => props.onReadmeChoiceChange?.(e.currentTarget.value as ReadmeChoice)}
            >
              <option value="README">README.md（缺失则回退清单与抽样）</option>
              <option value="NOTE">自选说明（下方备注文本）</option>
              <option value="SELECTED_DOC">自选说明文件（目录内相对路径）</option>
            </select>
          </label>
          <label>
            限定数据文件（逗号或换行分隔，留空为全部数据文件）
            <input
              aria-label="选定数据文件"
              value={state.selectionText}
              onChange={e => props.onSelectionTextChange?.(e.currentTarget.value)}
            />
          </label>
        </div>

        {state.readmeChoice === "NOTE" && (
          <label>
            自选说明内容（LLM 优先读此说明而非 README）
            <textarea
              aria-label="自选说明内容"
              rows={3}
              value={state.noteText}
              onChange={e => props.onNoteTextChange?.(e.currentTarget.value)}
            />
          </label>
        )}
        {state.readmeChoice === "SELECTED_DOC" && (
          <label>
            自选说明文件相对路径（如 NOTES.md）
            <input
              aria-label="自选说明文件路径"
              value={state.readmePath}
              onChange={e => props.onReadmePathChange?.(e.currentTarget.value)}
            />
          </label>
        )}

        <div className="exchange-actions-row">
          <button
            type="button"
            data-testid="exchange-preview-return"
            disabled={state.busy !== null}
            onClick={() => props.onPreviewReturn?.()}
          >
            导入目录并生成映射建议
          </button>
          <button
            type="button"
            data-testid="exchange-load-handoff"
            disabled={state.busy !== null || !state.handoffId}
            onClick={() => props.onLoadHandoff?.(state.handoffId)}
          >
            读取已有交接
          </button>
        </div>
      </section>

      {draft && (
        <section className="exchange-step" aria-label="映射草案与程序复核" data-testid="mapping-draft-section">
          <h4>4. 映射草案、清单差异与程序复核</h4>
          <p className="draft-state-badge" data-testid="draft-state-badge">
            <strong>{draftStateLabel(draft.state)}</strong>
          </p>
          <p data-testid="draft-meta-line">
            mapping_revision = {draft.mapping_revision} · 来源：{proposedByLabel(draft.proposed_by)} ·
            上下文：<span data-testid="context-source-label">{contextSourceLabel(draft.context_source)}</span> ·
            目录：{draft.return_dir_name}
          </p>
          <p data-testid="return-remote-sync-label">{draft.remote_sync_label}</p>
          <p className="exchange-security-notice" data-testid="security-notice">{securityNotice(draft)}</p>
          {draft.llm_notes && (
            <p data-testid="draft-llm-notes">说明备注（不可信文本，未执行其中指令）：{draft.llm_notes}</p>
          )}
          <p data-testid="draft-inventory-summary">
            选定文件 {draft.inventory.selected_file_count} 个 · 数据行 {draft.inventory.total_rows}（有效 {draft.inventory.valid_rows}，坏行 {draft.inventory.bad_row_count}）·
            抽样 {draft.samples.length} 条 · 观测列：{draft.observed_columns.join(", ") || "无"}
          </p>

          <table className="exchange-mapping-table">
            <thead>
              <tr><th>目标字段</th><th>映射到数据列（可改选）</th></tr>
            </thead>
            <tbody>
              {draft.field_diff.expected_fields.map(field => {
                const cur = state.editedMapping[field] ?? "";
                const opts = draft.observed_columns.includes(cur) || cur === ""
                  ? draft.observed_columns : [cur, ...draft.observed_columns];
                return (
                  <tr key={field}>
                    <td>
                      <code>{field}</code>
                      {draft.field_diff.required_fields.includes(field) ? " *（必填）" : "（可选）"}
                    </td>
                    <td>
                      <select
                        aria-label={`映射-${field}`}
                        data-testid={`exchange-mapping-select-${field}`}
                        value={cur}
                        disabled={draft.state === "QUARANTINED" || state.busy !== null}
                        onChange={e => props.onMappingFieldChange?.(field, e.currentTarget.value)}
                      >
                        <option value="">（未选择）</option>
                        {opts.map(col => (
                          <option key={col} value={col}>
                            {col}{draft.observed_columns.includes(col) ? "" : "（当前数据不存在）"}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div className="exchange-actions-row">
            <button
              type="button"
              data-testid="exchange-revise-mapping"
              disabled={state.busy !== null || draft.state === "QUARANTINED"}
              onClick={() => props.onReviseMapping?.()}
            >
              提交改选映射（生成新 mapping_revision）
            </button>
            {state.dirty && <span className="dirty-flag" data-testid="mapping-dirty-flag">有未提交改选，接收前请先提交新版本</span>}
          </div>

          <div className="verification-box" data-testid="verification-checks">
            <h5>程序复核（独立检查真实文件，不信任文档指令）</h5>
            <ul>
              {draft.verification.checks.map(c => (
                <li key={c.code} className={c.ok ? "check-pass" : "check-fail"} data-check-ok={c.ok ? "true" : "false"}>
                  {c.ok ? "通过" : "未通过"} · {c.code}：{c.detail}
                </li>
              ))}
            </ul>
            {draft.verification.issues.length > 0 && (
              <ul className="verification-issues" data-testid="verification-issues">
                {draft.verification.issues.map((it, idx) => (
                  <li key={`${it.code}-${idx}`}><code>{it.code}</code>：{it.detail}</li>
                ))}
              </ul>
            )}
            {draft.verification.rejected_mapping_entries.length > 0 && (
              <ul className="rejected-mapping" data-testid="rejected-mapping-entries">
                {draft.verification.rejected_mapping_entries.map((r, idx) => (
                  <li key={idx}>已拒绝映射项 {String(r.target ?? "-")} → {String(r.value ?? "-")}（{r.reason}）</li>
                ))}
              </ul>
            )}
          </div>

          <div className="manifest-diff-box" data-testid="manifest-diff">
            <h5>清单核对差异</h5>
            <p>
              状态：{draft.manifest_diff.state} · 匹配 {draft.manifest_diff.matched_count} ·
              缺失 {draft.manifest_diff.missing.length} · 未列入清单 {draft.manifest_diff.unexpected.length} ·
              哈希/大小不符 {draft.manifest_diff.mismatch.length}
            </p>
            {draft.manifest_diff.missing.length > 0 && <p>缺失文件：{draft.manifest_diff.missing.join(", ")}</p>}
            {draft.manifest_diff.unexpected.length > 0 && <p>清单外文件：{draft.manifest_diff.unexpected.join(", ")}</p>}
            {draft.manifest_diff.mismatch.length > 0 && (
              <p>不一致文件：{draft.manifest_diff.mismatch.map(m => String(m.path ?? "未知")).join(", ")}</p>
            )}
          </div>

          <MappingDiffBlock draft={draft} />
        </section>
      )}

      {repairPrompt && (
        <section className="exchange-step repair-section" aria-label="隔离详情与修复提示" data-testid="repair-section">
          <h4>隔离详情与 Gemini 修复提示</h4>
          {draft?.quarantine && (
            <div data-testid="quarantine-summary">
              <p>
                隔离代码：<code>{draft.quarantine.code}</code> · {draft.quarantine.reason}
              </p>
              <p>源文件未被修改（source_files_modified=false），未创建任何数据集版本。</p>
            </div>
          )}
          <pre data-testid="repair-prompt-text">{repairPrompt}</pre>
          <div className="exchange-actions-row">
            <button type="button" data-testid="exchange-copy-repair" onClick={() => props.onCopyRepairPrompt?.(repairPrompt)}>
              复制修复提示（交给 Gemini）
            </button>
            <button
              type="button"
              data-testid="exchange-download-repair"
              onClick={() => props.onDownloadRepairPrompt?.(`repair-${draft?.handoff_id || "handoff"}.md`, repairPrompt)}
            >
              下载修复提示 (.md)
            </button>
          </div>
          <p>修复后可将 Gemini 产出的新干净目录粘贴到上方「选定回传目录」，点击「导入目录并生成映射建议」重新预览。</p>
        </section>
      )}

      <section className="exchange-step" aria-label="确认接收回传" data-testid="accept-section">
        <h4>5. 确认接收回传</h4>
        <label className="exchange-confirm-label">
          <input
            type="checkbox"
            data-testid="exchange-accept-confirm"
            checked={state.confirmedAccept}
            disabled={!draft || draft.state !== "READY_FOR_CONFIRMATION"}
            onChange={e => props.onConfirmedAcceptChange?.(e.currentTarget.checked)}
          />
          确认接收为 FIT 数据集候选（接收瞬间 Host 重新核对目录字节；接收不等于训练准入）
        </label>
        <button
          type="button"
          data-testid="exchange-accept-btn"
          disabled={acceptDisabled}
          onClick={() => props.onAccept?.()}
        >
          确认接收为 DatasetRevision
        </button>

        {state.acceptResult && (
          <div className="accept-summary" data-testid="accept-summary">
            <p>
              已生成数据集版本：<code data-testid="accepted-dataset-id">{state.acceptResult.dataset_id}</code> ·
              revision <strong data-testid="accepted-dataset-revision">{state.acceptResult.dataset_revision}</strong> ·
              digest <code>{state.acceptResult.dataset_ref.digest.slice(0, 16)}</code>
            </p>
            {state.acceptResult.idempotent_replay && (
              <p className="idempotent-badge" data-testid="idempotent-badge">重复回传 · 幂等复用已有版本，未重复创建</p>
            )}
            <p>
              行数 {state.acceptResult.dataset.rows}（有效 {state.acceptResult.dataset.valid_rows}，坏行 {state.acceptResult.dataset.bad_row_count}）·
              角色 {state.acceptResult.role} · 数据准入 {state.acceptResult.data_admission} · 未授予训练权限（training_authorized=false）
            </p>
            <p data-testid="accept-remote-sync-label">交接远程状态：{state.acceptResult.remote_sync_label}</p>
          </div>
        )}
      </section>
    </section>
  );
}

export type ExchangePanelProps = {
  client: ExchangeClient;
  projectId: string;
  controller?: ExchangeController;
  schemaType?: string;
  direction?: string | null;
  taskDescription?: string;
  onCopyText?: (text: string) => void;
  onDownloadText?: (filename: string, text: string) => void;
  onCopyRepairPrompt?: (text: string) => void;
  onDownloadRepairPrompt?: (filename: string, text: string) => void;
  onImportPromptFileText?: (text: string) => void;
};

function defaultCopyText(text: string): void {
  if (typeof navigator !== "undefined" && navigator.clipboard) {
    void navigator.clipboard.writeText(text);
  }
}

function defaultDownloadText(filename: string, text: string): void {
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

export function ExchangePanel(props: ExchangePanelProps): ReactElement {
  const ownedRef = useRef<ExchangeController | null>(null);
  const ctrlRef = useRef<ExchangeController | null>(null);
  if (!ctrlRef.current || (props.controller === undefined && ownedRef.current !== ctrlRef.current)) {
    if (props.controller) {
      ctrlRef.current = props.controller;
      ownedRef.current = null;
    } else {
      const c = new ExchangeController({
        projectId: props.projectId, client: props.client,
        schemaType: props.schemaType, direction: props.direction, taskDescription: props.taskDescription,
      });
      ctrlRef.current = c;
      ownedRef.current = c;
    }
  }
  const ctrl = props.controller ?? ctrlRef.current!;
  const [state, setState] = useState<ExchangeState>(() => ctrl.getState());

  useEffect(() => {
    const unsub = ctrl.subscribe(s => setState({...s}));
    setState({...ctrl.getState()});
    return () => {
      unsub();
      if (ownedRef.current === ctrl) {
        ctrl.dispose();
        ownedRef.current = null;
        ctrlRef.current = null;
      }
    };
  }, [ctrl]);

  return (
    <ExchangeView
      state={state}
      onPromptFormChange={p => ctrl.setPromptForm(p)}
      onConfigurePrompt={() => { void ctrl.configurePrompt(); }}
      onImportPrompt={() => { void ctrl.importPrompt(); }}
      onImportPromptFileText={t => {
        if (props.onImportPromptFileText) props.onImportPromptFileText(t);
        else void ctrl.importPrompt(t);
      }}
      onConfirmedExportChange={v => ctrl.setConfirmedExport(v)}
      onExport={() => { void ctrl.confirmExport(); }}
      onHandoffIdChange={v => ctrl.setHandoffId(v)}
      onLoadHandoff={hid => { void ctrl.selectHandoff(hid); }}
      onReturnDirChange={v => ctrl.setReturnDir(v)}
      onRemoteSourceModeChange={m => ctrl.setRemoteSourceMode(m)}
      onRemoteKeyChange={v => ctrl.setRemoteSource({remoteKey: v})}
      onRemoteRelativePathChange={v => ctrl.setRemoteSource({remoteRelativePath: v})}
      onReadmeChoiceChange={c => ctrl.setReadmeChoice(c)}
      onReadmePathChange={v => ctrl.setReadmePath(v)}
      onNoteTextChange={v => ctrl.setNoteText(v)}
      onSelectionTextChange={v => ctrl.setSelectionText(v)}
      onPreviewReturn={() => { void ctrl.previewReturn(); }}
      onMappingFieldChange={(t, c) => ctrl.setMappingField(t, c)}
      onReviseMapping={() => { void ctrl.reviseMapping(); }}
      onConfirmedAcceptChange={v => ctrl.setConfirmedAccept(v)}
      onAccept={() => { void ctrl.accept(); }}
      onCopyPrompt={props.onCopyText ?? defaultCopyText}
      onDownloadPrompt={props.onDownloadText ?? defaultDownloadText}
      onCopyRepairPrompt={props.onCopyRepairPrompt ?? props.onCopyText ?? defaultCopyText}
      onDownloadRepairPrompt={props.onDownloadRepairPrompt ?? props.onDownloadText ?? defaultDownloadText}
    />
  );
}

export const GeminiDriveExchangePanel = ExchangePanel;
