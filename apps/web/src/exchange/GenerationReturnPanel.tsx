/**
 * R6 06E shared generation execution & return exchange UI.
 *
 * Mounting contract for RunWorkbench (mounted later by integrator, no edits here):
 *   import {createGenerationReturnHttpClient, GenerationReturnPanel} from "./exchange/index.ts";
 *   const generationReturnClient = createGenerationReturnHttpClient(); // module scope singleton
 *   <GenerationReturnPanel projectId={project} client={generationReturnClient}
 *     context={{runId, taskId, dagHandoffId, planId}} />
 *
 * Pure `GenerationReturnView` is DOM-free/SSR-friendly; `GenerationReturnPanel` wires controller.
 * External README/repair/model text is rendered as plain escaped React text only.
 */
import {useEffect, useRef, useState} from "react";
import type {CSSProperties, ReactElement} from "react";
import {GenerationReturnController} from "./generationController.ts";
import type {GenerationReturnState} from "./generationController.ts";
import {
  GENERATION_HANDOFF_CHANNEL,
  buildGenerationLinks,
  parseGenerationHandoffContract,
} from "./generationTypes.ts";
import type {GenerationTaskContext} from "./generationTypes.ts";
import type {GenerationReturnClient} from "./generationClient.ts";
import {remoteSyncBadge, securityNotice} from "./controller.ts";
import type {MappingDraft} from "./types.ts";

const boxStyle: CSSProperties = {
  minWidth: 0,
  maxWidth: "100%",
  overflowWrap: "anywhere",
};

const preStyle: CSSProperties = {
  maxWidth: "100%",
  overflowX: "auto",
  whiteSpace: "pre-wrap",
  wordBreak: "break-word",
  fontSize: 12,
  background: "rgba(127,127,127,0.08)",
  padding: 8,
  borderRadius: 6,
  margin: "6px 0",
};

const codeStyle: CSSProperties = {overflowWrap: "anywhere", wordBreak: "break-all"};

export type GenerationSharedExecutionHeaderProps = {
  path: "internal" | "external";
  projectId: string;
  planDigest?: string | null;
  stateLabel: string;
  engineLabel: string;
  dataAdmission?: string;
  remoteSyncLabel?: string | null;
  links?: {execution: string; executionUrl: string} | null;
  onOpenExecution?: (deepLink: string) => void;
};

/**
 * Shared execution summary header used by BOTH internal (03D studio) and external
 * (06A external handoff) generation views -> 内外生成共用执行语义/执行概览.
 */
export function GenerationSharedExecutionHeader(props: GenerationSharedExecutionHeaderProps): ReactElement {
  return (
    <div
      data-testid="gen-shared-execution-header"
      data-generation-path={props.path}
      style={{border: "1px solid rgba(127,127,127,0.25)", borderRadius: 8, padding: 10, marginBottom: 10, ...boxStyle}}
    >
      <div style={{display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginBottom: 6}}>
        <span style={{fontWeight: 600}}>
          {props.path === "internal" ? "内部生成（03D Studio）" : "外部生成（Gemini / Drive 交接）"}
        </span>
        <code style={codeStyle}>state={props.stateLabel}</code>
        <code style={codeStyle}>training_authorized=false</code>
        <code style={codeStyle}>data_admission={props.dataAdmission ?? "UNKNOWN"}</code>
      </div>
      <p style={{margin: "4px 0", fontSize: 13}}>
        执行引擎：<strong>{props.engineLabel}</strong>
      </p>
      <p style={{margin: "4px 0", fontSize: 12}}>
        GenerationPlan 摘要：<code style={codeStyle} data-testid="gen-shared-plan-digest">{props.planDigest || "—"}</code>
      </p>
      {props.remoteSyncLabel && (
        <p style={{margin: "4px 0", fontSize: 12}} data-testid="gen-shared-remote-label">{props.remoteSyncLabel}</p>
      )}
      {props.links && (
        <p style={{margin: "4px 0", fontSize: 12}}>
          {props.onOpenExecution ? (
            <a
              href={props.links.executionUrl}
              data-testid="gen-shared-exec-link"
              onClick={e => {
                e.preventDefault();
                props.onOpenExecution!(props.links!.execution);
              }}
            >
              打开 06B 执行详情深链
            </a>
          ) : (
            <a href={props.links.executionUrl} data-testid="gen-shared-exec-link">打开 06B 执行详情深链</a>
          )}
        </p>
      )}
    </div>
  );
}

export type GenerationReturnViewProps = {
  state: GenerationReturnState;
  onConfirmedExportChange?: (v: boolean) => void;
  onExport?: () => void;
  onDownloadPrompt?: () => void;
  onCopyPrompt?: () => void;
  onExchangeIdInputChange?: (v: string) => void;
  onBindExchangeId?: () => void;
  onReturnDirChange?: (v: string) => void;
  onSelectionTextChange?: (v: string) => void;
  onReadmeChoiceChange?: (c: "README" | "NOTE" | "SELECTED_DOC") => void;
  onNoteTextChange?: (v: string) => void;
  onReadmePathChange?: (v: string) => void;
  onPreviewReturn?: () => void;
  onMappingFieldChange?: (target: string, column: string) => void;
  onReviseMapping?: () => void;
  onRepair?: () => void;
  onCopyRepair?: (text: string) => void;
  onDownloadRepair?: (text: string) => void;
  onConfirmedAcceptChange?: (v: boolean) => void;
  onAccept?: () => void;
  onRefresh?: () => void;
  onOpenDatasetDetail?: () => void;
  onOpenDatasetFile?: (fileId: string) => void;
  onOpenExecution?: (deepLink: string) => void;
};

function mappingDiffSummary(draft: MappingDraft): string {
  const md = draft.mapping_diff;
  return `新增 ${md.added.length}（${md.added.join(",") || "无"}）· 移除 ${md.removed.length}（${md.removed.join(",") || "无"}）`
    + `· 变更 ${Object.keys(md.changed).length}`;
}

export function GenerationReturnView(props: GenerationReturnViewProps): ReactElement {
  const {state} = props;
  const d = state.draft;
  const o = state.outcome;
  const busy = state.busy !== null;
  const canAccept = (() => {
    if (!d || state.dirty || !state.confirmedAccept || busy || state.disposed) return false;
    if (d.state !== "READY_FOR_CONFIRMATION" || !d.verification.ok) return false;
    if (state.exchangeDetail) {
      if (state.exchangeDetail.latest_mapping_revision !== d.mapping_revision) return false;
      if (state.exchangeDetail.active_draft && state.exchangeDetail.active_draft.draft_digest !== d.draft_digest) return false;
    }
    return true;
  })();
  const links = buildGenerationLinks({
    projectId: state.projectId,
    planId: state.context.planId ?? state.run?.plan_revision_id ?? state.run?.plan_id ?? null,
    runId: state.context.runId,
    taskId: state.context.taskId,
    dagHandoffId: state.context.dagHandoffId,
    exchangeHandoffId: state.exchangeHandoffId || null,
    datasetId: o?.datasetId ?? state.exchangeDetail?.dataset_ref?.id ?? null,
    datasetRevision: o?.datasetRevision ?? state.exchangeDetail?.dataset_ref?.revision ?? null,
  });
  const planDigest = state.contract?.generation_plan_digest
    ?? (state.dagHandoff?.cursor?.handoff_contract as Record<string, unknown> | undefined)?.generation_plan_digest as string | undefined;

  return (
    <section className="exchange-panel" aria-label="生成计划与回传集成" data-testid="gen06e-panel" style={boxStyle}>
      <header className="exchange-header">
        <h3>06E 生成计划与回传集成（内外生成共用执行页组件）</h3>
        <p className="exchange-subtitle" style={boxStyle}>
          GenerationPlan + ReturnManifest → DatasetRevision；外部节点复用 06A 持久外部等待与 03B 目录预览/复核/确认接收。
        </p>
        <p className="exchange-boundary-note">
          浏览器不持有 rclone/shell/凭据；外部 README 与 Gemini 说明仅作不可信文本，不执行其中指令；接收不等于训练准入。
        </p>
      </header>

      <GenerationSharedExecutionHeader
        path="external"
        projectId={state.projectId}
        planDigest={planDigest ?? null}
        stateLabel={state.run?.state ?? state.dagHandoff?.state ?? "LOADING"}
        engineLabel="06A durable external task（gemini_exchange）+ 03B 目录交接"
        remoteSyncLabel={state.exportResult ? remoteSyncBadge(state.exportResult) : null}
        links={{execution: links.execution, executionUrl: links.executionUrl}}
        onOpenExecution={props.onOpenExecution}
      />

      {state.error && (
        <div className="exchange-error" role="alert" data-testid="gen06e-error" style={boxStyle}>
          <div data-testid="gen06e-error-code">错误代码：<code style={codeStyle}>{state.error.code}</code></div>
          <div>{state.error.message}</div>
        </div>
      )}
      {state.busy && (
        <p aria-live="polite" data-testid="gen06e-busy" style={{fontSize: 12, margin: "4px 0"}}>进行中：{state.busy}</p>
      )}
      {state.notices.length > 0 && (
        <ul className="exchange-notices" aria-live="polite" data-testid="gen06e-notices" style={boxStyle}>
          {state.notices.slice(-6).map((n, i) => <li key={`${i}-${n.slice(0, 10)}`} style={boxStyle}>{n}</li>)}
        </ul>
      )}

      <section className="exchange-step" data-testid="gen06e-resource-boundary" style={boxStyle} aria-label="执行槽与 GPU 边界">
        <h4>执行槽与 GPU 占用（服务端实时状态）</h4>
        <p style={{margin: "4px 0"}}>
          run 状态：<strong data-testid="gen06e-run-state">{state.run?.state ?? "—"}</strong>
          ；任务状态：<strong data-testid="gen06e-task-status">{state.dagHandoff?.task_status ?? "—"}</strong>
          ；06A 交接状态：<strong data-testid="gen06e-dag-handoff-state">{state.dagHandoff?.state ?? "—"}</strong>
        </p>
        <p style={{margin: "4px 0"}} data-testid="gen06e-slot-status">
          执行槽释放判定（run.owner）：<code>{state.run ? String(state.run.owner) : "—"}</code>
          {state.run && state.run.owner === null
            ? "（owner=null，未占用运行执行槽；外部等待与终态均已释放）" : "（当前持有运行执行槽或尚未读取）"}
        </p>
        <p style={{margin: "4px 0"}} data-testid="gen06e-gpu-status">
          GPU 分配标记（服务端 gpu_allocated）：<code>{String(state.run?.gpu_allocated ?? false)}</code>
          {state.run?.gpu_allocated === false ? "（未持有 GPU）" : "（异常：外部等待不应分配 GPU）"}
        </p>
        <div style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center"}}>
          <button type="button" data-testid="gen06e-refresh-btn" disabled={busy} onClick={() => props.onRefresh?.()}>
            刷新执行与草案状态
          </button>
          <a href={links.executionUrl} data-testid="gen06e-exec-backlink" style={{fontSize: 13}}>
            回链 06B 执行任务详情（run/task 深链）
          </a>
          <code style={{...codeStyle, fontSize: 11}} data-testid="gen06e-exec-deep-link">{links.execution}</code>
        </div>
        <details style={{marginTop: 6}}>
          <summary style={{fontSize: 12}}>查看上下文标识（project / run / task / dag_handoff）</summary>
          <p style={{fontSize: 12, margin: "4px 0"}}>project：<code style={codeStyle}>{state.projectId}</code></p>
          <p style={{fontSize: 12, margin: "4px 0"}}>run：<code style={codeStyle}>{state.context.runId}</code></p>
          <p style={{fontSize: 12, margin: "4px 0"}}>task：<code style={codeStyle}>{state.context.taskId}</code></p>
          <p style={{fontSize: 12, margin: "4px 0"}}>
            dag_handoff_id：<code style={codeStyle} data-testid="gen06e-dag-handoff-id">{state.context.dagHandoffId}</code>
          </p>
        </details>
      </section>

      <section className="exchange-step" style={boxStyle} aria-label="下载提示词与交接包">
        <h4>1. 导出交接包并下载提示词（交给 Gemini）</h4>
        <label style={{display: "block", marginBottom: 6}}>
          <input
            type="checkbox"
            data-testid="gen06e-export-confirm"
            checked={state.confirmedExport}
            onChange={e => props.onConfirmedExportChange?.(e.currentTarget.checked)}
          />
          {" "}确认导出交接包到隔离 outbox（未配置 rclone 时仅本地文件夹交接，不上传远程）
        </label>
        <div style={{display: "flex", flexWrap: "wrap", gap: 8}}>
          <button
            type="button"
            data-testid="gen06e-export-btn"
            disabled={!state.confirmedExport || busy || !state.dagHandoff}
            onClick={() => props.onExport?.()}
          >
            导出 / 幂等恢复提示词交接包
          </button>
        </div>
        {state.exchangeHandoffId && (
          <p style={{fontSize: 13, margin: "6px 0"}}>
            exchange handoff_id：<code data-testid="gen06e-exchange-handoff-id" style={codeStyle}>{state.exchangeHandoffId}</code>
          </p>
        )}
        {state.exportResult && (
          <p style={{fontSize: 12, margin: "4px 0"}} data-testid="gen06e-remote-sync">
            远程状态：<strong>{remoteSyncBadge(state.exportResult)}</strong> · real_drive_verified=
            {String(state.exportResult.remote_sync.real_drive_verified)}
          </p>
        )}
        {state.promptText && (
          <div>
            <pre data-testid="gen06e-prompt-text" style={preStyle}>{state.promptText}</pre>
            <div style={{display: "flex", flexWrap: "wrap", gap: 8}}>
              <button
                type="button"
                data-testid="gen06e-download-prompt"
                disabled={!state.promptSha256Verified}
                onClick={() => props.onDownloadPrompt?.()}
              >
                下载提示词 PROMPT.md（SHA-256 已核验）
              </button>
              <button type="button" data-testid="gen06e-copy-prompt" onClick={() => props.onCopyPrompt?.()}>
                复制提示词
              </button>
            </div>
          </div>
        )}
        <div style={{marginTop: 10, borderTop: "1px dashed rgba(127,127,127,0.25)", paddingTop: 8}}>
          <label style={{display: "block", fontSize: 13}}>
            或粘贴已有 exchange handoff_id（必须为本任务导出的 06E: 标签交接，否则拒绝绑定）
            <input
              aria-label="06E 已有交接 ID"
              data-testid="gen06e-exchange-id-input"
              style={{width: "100%", boxSizing: "border-box", marginTop: 4}}
              value={state.exchangeIdInput}
              onChange={e => props.onExchangeIdInputChange?.(e.currentTarget.value)}
              placeholder="导出后自动填入；粘贴其他任务交接 ID 将被守卫拒绝"
            />
          </label>
          <button
            type="button"
            data-testid="gen06e-bind-handoff-btn"
            disabled={busy || !state.exchangeIdInput}
            style={{marginTop: 4}}
            onClick={() => props.onBindExchangeId?.()}
          >
            校验并绑定交接
          </button>
        </div>
      </section>

      <section className="exchange-step" style={boxStyle} aria-label="选回传目录与字段差异核对">
        <h4>2. 选回传目录并核对字段差异</h4>
        <label style={{display: "block", fontSize: 13}}>
          回传目录路径（由 Host 读取复核；不读取浏览器本地绝对路径）
          <input
            aria-label="06E 选定回传目录"
            data-testid="gen06e-return-dir"
            style={{width: "100%", boxSizing: "border-box", marginTop: 4}}
            value={state.returnDir}
            placeholder="例如已解压的 Gemini 回传目录（含 data.jsonl / manifest.json / README.md）"
            onChange={e => props.onReturnDirChange?.(e.currentTarget.value)}
          />
        </label>
        <div className="exchange-form-grid" style={{marginTop: 6}}>
          <label>
            说明上下文
            <select
              aria-label="06E 说明来源"
              value={state.readmeChoice}
              onChange={e => props.onReadmeChoiceChange?.(e.currentTarget.value as "README" | "NOTE" | "SELECTED_DOC")}
            >
              <option value="README">README.md（缺失回退清单与抽样）</option>
              <option value="NOTE">自选备注文本</option>
              <option value="SELECTED_DOC">目录内说明文件路径</option>
            </select>
          </label>
          <label>
            限定数据文件（逗号分隔，可空）
            <input
              aria-label="06E 限定数据文件"
              data-testid="gen06e-selection"
              value={state.selectionText}
              onChange={e => props.onSelectionTextChange?.(e.currentTarget.value)}
            />
          </label>
        </div>
        {state.readmeChoice === "NOTE" && (
          <label style={{display: "block", marginTop: 6, fontSize: 13}}>
            自选备注内容（不可信数据）
            <textarea rows={2} style={{width: "100%", boxSizing: "border-box"}} value={state.noteText}
              onChange={e => props.onNoteTextChange?.(e.currentTarget.value)} />
          </label>
        )}
        {state.readmeChoice === "SELECTED_DOC" && (
          <label style={{display: "block", marginTop: 6, fontSize: 13}}>
            说明文件相对路径（如 NOTES.md）
            <input style={{width: "100%", boxSizing: "border-box"}} value={state.readmePath}
              onChange={e => props.onReadmePathChange?.(e.currentTarget.value)} />
          </label>
        )}
        <div style={{marginTop: 8}}>
          <button type="button" data-testid="gen06e-preview-btn" disabled={busy} onClick={() => props.onPreviewReturn?.()}>
            导入回传目录并生成字段核对草案
          </button>
        </div>

        {d && (
          <div style={{marginTop: 10}} data-testid="gen06e-draft-block">
            <p style={{margin: "4px 0"}} data-testid="gen06e-draft-state">
              草案状态：<strong>{d.state}</strong>
              {state.exchangeDetail ? `（当前最新 mapping_revision=${state.exchangeDetail.latest_mapping_revision}）` : ""}
            </p>
            <p style={{margin: "4px 0", fontSize: 12}} data-testid="gen06e-mapping-revision">
              mapping_revision={d.mapping_revision} · draft_id=<code style={codeStyle}>{d.draft_id}</code> ·
              选定文件 {d.inventory.selected_file_count} · 有效行 {d.inventory.valid_rows}/{d.inventory.total_rows}（坏行 {d.inventory.bad_row_count}）
            </p>
            <p style={{margin: "4px 0", fontSize: 12, color: "#666"}}>{securityNotice(d)}</p>

            <div data-testid="gen06e-field-diff" style={{border: "1px solid rgba(127,127,127,0.25)", borderRadius: 6, padding: 8, margin: "8px 0", ...boxStyle}}>
              <h5 style={{margin: "0 0 4px"}}>字段与映射差异</h5>
              <p style={{margin: "3px 0", fontSize: 12}}>期望字段：{d.field_diff.expected_fields.join(", ")}</p>
              <p style={{margin: "3px 0", fontSize: 12}}>观测列：{d.observed_columns.join(", ") || "（无）"}</p>
              <p
                style={{margin: "3px 0", fontSize: 12, color: d.field_diff.unmapped_required_fields.length ? "#b42318" : undefined}}
                data-testid="gen06e-unmapped-required"
              >
                未映射必填字段：{d.field_diff.unmapped_required_fields.join(", ") || "无"}
              </p>
              <p style={{margin: "3px 0", fontSize: 12}}>
                未知源列：{d.field_diff.unknown_source_columns.join(", ") || "无"} ·
                未使用观测列：{d.field_diff.observed_unmapped_columns.join(", ") || "无"}
              </p>
              <p style={{margin: "3px 0", fontSize: 12}}>映射版本差异：{mappingDiffSummary(d)}</p>
              <p style={{margin: "3px 0", fontSize: 12}} data-testid="gen06e-manifest-diff-state">
                清单文件核对：{d.manifest_diff.state}（匹配 {d.manifest_diff.matched_count}，缺失 {d.manifest_diff.missing.length}，
                清单外 {d.manifest_diff.unexpected.length}，哈希不符 {d.manifest_diff.mismatch.length}）
              </p>
            </div>

            <div style={{overflowX: "auto", maxWidth: "100%"}}>
              <table className="exchange-mapping-table" data-testid="gen06e-mapping-table" style={{width: "100%"}}>
                <thead><tr><th>目标字段</th><th>映射到回传列（可改选）</th></tr></thead>
                <tbody>
                  {d.field_diff.expected_fields.map(field => {
                    const cur = state.editedMapping[field] ?? "";
                    const opts = cur && !d.observed_columns.includes(cur)
                      ? [cur, ...d.observed_columns] : d.observed_columns;
                    return (
                      <tr key={field}>
                        <td><code style={codeStyle}>{field}</code>{d.field_diff.required_fields.includes(field) ? " *" : ""}</td>
                        <td>
                          <select
                            aria-label={`06E 映射 ${field}`}
                            data-testid={`gen06e-map-${field}`}
                            value={cur}
                            disabled={busy || d.state === "QUARANTINED"}
                            onChange={e => props.onMappingFieldChange?.(field, e.currentTarget.value)}
                          >
                            <option value="">（未选择）</option>
                            {opts.map(col => (
                              <option key={col} value={col}>{col}{d.observed_columns.includes(col) ? "" : "（当前不存在）"}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", marginTop: 6}}>
              <button type="button" data-testid="gen06e-revise-btn" disabled={busy || d.state === "QUARANTINED"}
                onClick={() => props.onReviseMapping?.()}>
                提交改选映射（生成新 mapping_revision）
              </button>
              {state.dirty && <span data-testid="gen06e-dirty-flag" style={{fontSize: 12, color: "#b54708"}}>有未提交改选</span>}
            </div>
            {d.verification.issues.length > 0 && (
              <ul data-testid="gen06e-verification-issues" style={{fontSize: 12, paddingLeft: 18}}>
                {d.verification.issues.slice(0, 12).map((it, i) => (
                  <li key={`${it.code}-${i}`}><code>{it.code}</code>：{it.detail}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      <section className="exchange-step" style={boxStyle} aria-label="发起修复">
        <h4>3. 发起修复（生成 Gemini 修复提示，不自动发送）</h4>
        <p style={{fontSize: 12, margin: "4px 0"}}>
          生成修复提示不会改变外部任务状态；外部任务继续保持 WAITING_EXTERNAL，等待你回传新目录。
        </p>
        <button type="button" data-testid="gen06e-repair-btn" disabled={busy} onClick={() => props.onRepair?.()}>
          发起修复（生成修复提示）
        </button>
        {state.repairPrompt && (
          <div data-testid="gen06e-repair-section" style={{marginTop: 6}}>
            <pre data-testid="gen06e-repair-prompt" style={preStyle}>{state.repairPrompt}</pre>
            <div style={{display: "flex", flexWrap: "wrap", gap: 8}}>
              <button type="button" data-testid="gen06e-copy-repair" onClick={() => props.onCopyRepair?.(state.repairPrompt!)}>
                复制修复提示
              </button>
              <button type="button" data-testid="gen06e-download-repair" onClick={() => props.onDownloadRepair?.(state.repairPrompt!)}>
                下载修复提示 (.md)
              </button>
            </div>
          </div>
        )}
      </section>

      <section className="exchange-step" style={boxStyle} aria-label="确认接收与回链详情" data-testid="gen06e-accept-section">
        <h4>4. 确认接收为 DatasetRevision 并回写执行任务</h4>
        <label style={{display: "block", marginBottom: 6, fontSize: 13}}>
          <input
            type="checkbox"
            data-testid="gen06e-accept-confirm"
            checked={state.confirmedAccept}
            disabled={busy || !d || d.state !== "READY_FOR_CONFIRMATION"}
            onChange={e => props.onConfirmedAcceptChange?.(e.currentTarget.checked)}
          />
          {" "}确认接收当前 mapping_revision 为 FIT DatasetRevision（Host 接收瞬间重新核对目录字节）
        </label>
        <button type="button" data-testid="gen06e-accept-btn" disabled={!canAccept} onClick={() => props.onAccept?.()}>
          确认接收并回写 06A 外部任务
        </button>

        {(o || state.exchangeDetail?.dataset_ref) && (
          <div data-testid="gen06e-dataset-result" style={{marginTop: 10, border: "1px solid rgba(82,196,26,0.35)", borderRadius: 6, padding: 8, ...boxStyle}}>
            <p style={{margin: "4px 0"}}>
              DatasetRevision：
              <code data-testid="gen06e-dataset-id" style={codeStyle}>{o?.datasetId ?? state.exchangeDetail?.dataset_ref?.id}</code>
              {" "}revision <strong data-testid="gen06e-dataset-revision">{o?.datasetRevision ?? state.exchangeDetail?.dataset_ref?.revision}</strong>
            </p>
            <p style={{margin: "4px 0", fontSize: 12}}>
              digest：<code style={codeStyle}>{o?.datasetRef.digest ?? state.exchangeDetail?.dataset_ref?.digest}</code>
            </p>
            {o && (
              <p style={{margin: "4px 0", fontSize: 12}}>
                行数 {o.dataset.rows}（有效 {o.dataset.valid_rows}，坏行 {o.dataset.bad_row_count}）· run 状态：
                <strong data-testid="gen06e-run-state-after">{o.runState}</strong> · 交接状态 {o.handoffState}
              </p>
            )}
            {(o?.idempotentReplay || o?.duplicate) && (
              <p data-testid="gen06e-idempotent-badge" style={{fontSize: 12, color: "#1677ff", margin: "4px 0"}}>
                幂等回放/重复回传：复用已有 DatasetRevision 与外部任务回执
              </p>
            )}
            <p style={{margin: "4px 0", fontSize: 12}}>
              role=FIT · data_admission={o?.dataAdmission ?? "UNKNOWN"} · training_authorized=false ·{" "}
              {o ? (o.remoteSyncLabel || "远程未同步") : ""}{o ? ` · real_drive_verified=${String(o.realDriveVerified)}` : ""}
            </p>
            <div style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", marginTop: 6}}>
              <a
                href={links.executionUrl}
                data-testid="gen06e-dataset-backlink"
                onClick={props.onOpenExecution ? e => { e.preventDefault(); props.onOpenExecution!(links.execution); } : undefined}
              >
                回链执行任务详情（06B）
              </a>
              {links.datasetApi && (
                <a href={links.datasetApi} target="_blank" rel="noopener" data-testid="gen06e-dataset-api-link">
                  DatasetRevision API JSON
                </a>
              )}
              <button type="button" data-testid="gen06e-load-dataset-detail" disabled={busy} onClick={() => props.onOpenDatasetDetail?.()}>
                读取版本详情 / 文件列表
              </button>
            </div>
          </div>
        )}

        {state.datasetDetail && (
          <div data-testid="gen06e-dataset-detail" style={{marginTop: 8, ...boxStyle}}>
            <p style={{fontSize: 12, margin: "4px 0"}}>
              详情 scope={state.datasetDetail.scope} · 版本数 {state.datasetDetail.version_count ?? state.datasetDetail.versions.length} ·
              字段：{Object.keys(state.datasetDetail.fields).slice(0, 10).join(", ") || "见 API"}
            </p>
            <ul style={{fontSize: 12, paddingLeft: 18}}>
              {state.datasetDetail.files.map(f => (
                <li key={f.file_id} style={{marginBottom: 4}}>
                  <code style={codeStyle}>{f.path}</code>（{f.bytes ?? "?"} bytes）
                  <button
                    type="button"
                    data-testid={`gen06e-file-btn-${f.file_id}`}
                    disabled={busy}
                    style={{marginLeft: 8}}
                    onClick={() => props.onOpenDatasetFile?.(f.file_id)}
                  >
                    预览文件内容
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {state.filePreview && (
          <pre data-testid="gen06e-file-preview" style={preStyle}>
            {JSON.stringify(state.filePreview.data, null, 2).slice(0, 6000)}
          </pre>
        )}
      </section>
    </section>
  );
}

export type GenerationReturnPanelProps = {
  client: GenerationReturnClient;
  projectId: string;
  context: GenerationTaskContext;
  controller?: GenerationReturnController;
  onOpenExecution?: (deepLink: string) => void;
  onDownloadText?: (filename: string, text: string) => void;
  onCopyText?: (text: string) => void;
};

export function GenerationReturnPanel(props: GenerationReturnPanelProps): ReactElement {
  const ctxKey = `${props.projectId}:${props.context.runId}:${props.context.taskId}:${props.context.dagHandoffId}:${props.context.planId ?? ""}`;
  const ctrlRef = useRef<GenerationReturnController | null>(null);
  const ownedKeyRef = useRef<string>("");
  if (!props.controller && (!ctrlRef.current || ownedKeyRef.current !== ctxKey)) {
    ctrlRef.current = new GenerationReturnController({
      projectId: props.projectId,
      client: props.client,
      context: props.context,
      onDownloadText: props.onDownloadText,
      onCopyText: props.onCopyText,
    });
    ownedKeyRef.current = ctxKey;
  }
  const [, forceRender] = useState(0);

  useEffect(() => {
    // StrictMode-safe: React 19 dev mount runs setup -> cleanup -> setup on the same render
    // closure. If cleanup disposed the owned controller, create a fresh one here and bind UI to it.
    if (props.controller) {
      const ext = props.controller;
      const unsubExt = ext.subscribe(() => forceRender(n => n + 1));
      forceRender(n => n + 1);
      return () => { unsubExt(); };
    }
    let active = ctrlRef.current;
    if (!active || active.getState().disposed || ownedKeyRef.current !== ctxKey) {
      active = new GenerationReturnController({
        projectId: props.projectId,
        client: props.client,
        context: props.context,
        onDownloadText: props.onDownloadText,
        onCopyText: props.onCopyText,
      });
      ctrlRef.current = active;
      ownedKeyRef.current = ctxKey;
    }
    const inst = active;
    const unsub = inst.subscribe(() => forceRender(n => n + 1));
    void inst.loadInitial().then(() => {
      forceRender(n => n + 1);
    });
    return () => {
      unsub();
      inst.dispose();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ctxKey, props.controller, props.client, props.projectId]);

  const liveCtrl = props.controller ?? ctrlRef.current!;
  const state = liveCtrl.getState();

  return (
    <GenerationReturnView
      state={state}
      onConfirmedExportChange={v => (props.controller ?? ctrlRef.current)?.setConfirmedExport(v)}
      onExport={() => { void (props.controller ?? ctrlRef.current)?.exportAndLoadPrompt(); }}
      onDownloadPrompt={() => (props.controller ?? ctrlRef.current)?.downloadPrompt()}
      onCopyPrompt={() => (props.controller ?? ctrlRef.current)?.copyPrompt()}
      onExchangeIdInputChange={v => (props.controller ?? ctrlRef.current)?.setExchangeIdInput(v)}
      onBindExchangeId={() => { void (props.controller ?? ctrlRef.current)?.loadExchangeHandoff(); }}
      onReturnDirChange={v => (props.controller ?? ctrlRef.current)?.setReturnDir(v)}
      onSelectionTextChange={v => (props.controller ?? ctrlRef.current)?.setSelectionText(v)}
      onReadmeChoiceChange={c => (props.controller ?? ctrlRef.current)?.setReadmeChoice(c)}
      onNoteTextChange={t => (props.controller ?? ctrlRef.current)?.setNoteText(t)}
      onReadmePathChange={p => (props.controller ?? ctrlRef.current)?.setReadmePath(p)}
      onPreviewReturn={() => { void (props.controller ?? ctrlRef.current)?.previewReturn(); }}
      onMappingFieldChange={(t, c) => (props.controller ?? ctrlRef.current)?.setMappingField(t, c)}
      onReviseMapping={() => { void (props.controller ?? ctrlRef.current)?.reviseMapping(); }}
      onRepair={() => { void (props.controller ?? ctrlRef.current)?.initiateRepair(); }}
      onCopyRepair={t => { (props.onCopyText ?? fallbackCopyRepair)(t); }}
      onDownloadRepair={t => {
        const name = `repair-${liveCtrl.getState().exchangeHandoffId || liveCtrl.getState().context.dagHandoffId}.md`;
        if (props.onDownloadText) props.onDownloadText(name, t);
        else fallbackDownloadRepair(name, t);
      }}
      onConfirmedAcceptChange={v => (props.controller ?? ctrlRef.current)?.setConfirmedAccept(v)}
      onAccept={() => { void (props.controller ?? ctrlRef.current)?.acceptReturn(); }}
      onRefresh={() => { void (props.controller ?? ctrlRef.current)?.refresh(); }}
      onOpenDatasetDetail={() => { void (props.controller ?? ctrlRef.current)?.openDatasetDetail(); }}
      onOpenDatasetFile={fid => { void (props.controller ?? ctrlRef.current)?.openDatasetFile(fid); }}
      onOpenExecution={props.onOpenExecution}
    />
  );
}

function fallbackCopyRepair(text: string): void {
  if (typeof navigator !== "undefined" && navigator.clipboard) {
    void navigator.clipboard.writeText(text);
  }
}

function fallbackDownloadRepair(name: string, text: string): void {
  if (typeof document === "undefined") return;
  const blob = new Blob([text], {type: "text/markdown;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement("a");
    a.href = url;
    a.download = name.replace(/[\\/]/g, "_");
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export type InternalGenerationExecutionPanelProps = {
  summary: Record<string, unknown> | null;
  projectId?: string;
  onOpenExecution?: (deepLink: string) => void;
};

/**
 * Internal 03D generation path rendered through the SAME shared execution header contract.
 * Never claims the 03D studio batch state machine ran as a 05A/06A DAG CPU node.
 */
export function InternalGenerationExecutionPanel(props: InternalGenerationExecutionPanelProps): ReactElement {
  const s = props.summary;
  const projectId = props.projectId ?? (typeof s?.project_id === "string" ? s.project_id : "");
  const stateLabel = typeof s?.state === "string" ? s.state : "UNKNOWN";
  const plan = s?.generation_plan && typeof s.generation_plan === "object"
    ? (s.generation_plan as Record<string, unknown>) : {};
  return (
    <section className="exchange-panel" aria-label="内部生成执行概览" data-testid="internal-generation-panel" style={boxStyle}>
      <GenerationSharedExecutionHeader
        path="internal"
        projectId={projectId}
        planDigest={typeof plan.plan_digest === "string" ? plan.plan_digest : null}
        stateLabel={stateLabel}
        engineLabel={typeof s?.execution_engine === "string" ? s.execution_engine : "03D GenerationStudio 批次状态机"}
        dataAdmission={typeof s?.data_admission === "string" ? s.data_admission : "UNKNOWN"}
        onOpenExecution={props.onOpenExecution}
      />
      <p style={{fontSize: 12}} data-testid="internal-generation-disclaimer">
        {typeof s?.execution_disclaimer === "string"
          ? s.execution_disclaimer : "03D studio 批次状态机执行，非 05A/06A DAG CPU 节点直接执行"}
      </p>
      {s && (
        <ul style={{fontSize: 12, paddingLeft: 18}} data-testid="internal-generation-facts">
          <li>studio_run_id：<code style={codeStyle}>{String(s.studio_run_id ?? "—")}</code></li>
          <li>version_id（typed FIT 候选）：<code style={codeStyle}>{String(s.version_id ?? "未生成（HOLD/未完成）")}</code></li>
          <li>hold_reason：{String(s.hold_reason ?? "—")}</li>
          <li>training_authorized=false · data_admission={String(s.data_admission ?? "UNKNOWN")}</li>
        </ul>
      )}
    </section>
  );
}

export const GenerationPlanExchangePanel = GenerationReturnPanel;
export const GenerationPlanReturnPanel = GenerationReturnPanel;

export function parseTaskContractForMount(dagHandoff: unknown) {
  const o = dagHandoff as {cursor?: {handoff_contract?: unknown}; channel?: unknown} | null;
  if (!o || o.channel !== GENERATION_HANDOFF_CHANNEL) return null;
  return parseGenerationHandoffContract(o.cursor?.handoff_contract ?? null);
}
