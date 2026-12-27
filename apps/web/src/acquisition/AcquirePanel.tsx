/**
 * Shared UI for confirmed remote asset acquisition, used by both the model
 * import page and the dataset import page.
 *
 * Flow: preview says `acquisition.available` (permission to ask) → the user
 * clicks 获取到本地 → a controlled confirm modal states file count / total size (and blocks
 * when over the server budget) → POST imports/acquire with `confirm: true` and
 * a fresh request_key → poll GET imports/acquisitions/{id} every 700 ms until
 * the record leaves ACQUIRING. LOCALIZED triggers `onLocalized` so the page
 * re-runs the same preview and the normal register/commit flow takes over.
 *
 * The 获取记录 card renders the persisted records on page load and keeps
 * polling any record that is still ACQUIRING, so state survives a refresh.
 * Nothing here trains or registers: training_authorized / download_authorized
 * stay false and the copy says so next to every action.
 */
import {useCallback, useEffect, useRef, useState} from "react";
import {Alert, Button, Card, Empty, Modal, Progress, Space, Spin, Tag, Typography} from "antd";
import {
  ACQUIRE_BOUNDARY_COPY,
  ACQUIRE_CONFLICT_LABELS,
  ACQUIRE_REFUSAL_LABELS,
  ASSET_KIND_LABELS,
  acquisitionMatchesPreview,
  acquisitionStateTag,
  formatAcquisitionTime,
  formatAssetBytes,
  missingAssetLabel,
  providerLabel,
  REMOTE_REASON_LABELS,
} from "./types.ts";
import type {
  AssetAcquisition,
  AssetAcquisitionOptions,
  AssetKind,
  AssetPreviewFile,
  AssetRemoteStatus,
} from "./types.ts";
import {ACQUIRE_LIST_LIMIT, AssetAcquisitionError, buildAcquireBody, createAssetAcquisitionClient, newAcquireRequestKey} from "./client.ts";
import type {AssetAcquisitionClient} from "./client.ts";

function errorText(e: unknown): string {
  return e instanceof Error && e.message ? e.message : String(e ?? "未知错误");
}

function percent(done: number, total: number): number {
  if (total <= 0) return 0;
  return Math.min(100, Math.round((done / total) * 1000) / 10);
}

// ---------------------------------------------------------------------------
// Small building blocks
// ---------------------------------------------------------------------------

export function AcquisitionTag({state, testId = "acquire-state-tag"}: {state: string; testId?: string}) {
  const tag = acquisitionStateTag(state);
  return <Tag color={tag.color} data-testid={testId}>{tag.text}</Tag>;
}

/** What the remote answered: unreachable / not found / restricted / reachable. */
export function RemoteStatusView({remote}: {remote: AssetRemoteStatus | null}) {
  if (!remote) return null;
  let level: "success" | "warning" | "info" = "info";
  let message = "远端状态未知";
  const details: string[] = [];
  const reason = remote.reason ?? "";
  if (reason === "METADATA_PROVIDER_NOT_CONFIGURED") {
    message = REMOTE_REASON_LABELS[reason]!;
    details.push("服务端未配置元数据服务，无法查询远端文件清单");
  } else if (reason === "REMOTE_NOT_FOUND") {
    level = "warning";
    message = REMOTE_REASON_LABELS[reason]!;
    if (remote.http_status !== null) details.push(`HTTP ${remote.http_status}`);
  } else if (remote.restricted === true) {
    level = "warning";
    message = REMOTE_REASON_LABELS.REMOTE_RESTRICTED!;
  } else if (remote.reachable === false) {
    level = "warning";
    message = "远端不可达";
    if (reason && REMOTE_REASON_LABELS[reason]) details.push(REMOTE_REASON_LABELS[reason]!);
    if (remote.error) details.push(`错误：${remote.error}`);
    if (remote.http_status !== null) details.push(`HTTP ${remote.http_status}`);
  } else if (remote.reachable === true) {
    level = "success";
    message = `远端可达（${providerLabel(remote.provider)}）`;
    if (remote.truncated === true) details.push("文件清单被截断，可能不完整");
    const release = remote.release;
    if (release && typeof release === "object" && typeof (release as {tag?: unknown}).tag === "string") {
      details.push(`Release：${String((release as {tag?: unknown}).tag)}`);
    }
  }
  return <Alert type={level} showIcon data-testid="remote-status" message={`远端状态：${message}`}
    description={details.length ? details.join(" · ") : null}/>;
}

/** GitHub clue guidance: what the repo is missing and what to do next. */
export function PreviewGuidance({missing, nextActions}: {missing: string[]; nextActions: string[]}) {
  if (!missing.length && !nextActions.length) return null;
  return <Space direction="vertical" size={4} style={{width: "100%"}}>
    {missing.length > 0 && <div data-testid="preview-missing">
      <Typography.Text strong>该仓库缺少：</Typography.Text>
      <ul style={{margin: "4px 0 0", paddingLeft: 18}}>
        {missing.map(code => <li key={code}>{missingAssetLabel(code)}（{code}）</li>)}
      </ul>
    </div>}
    {nextActions.length > 0 && <div data-testid="preview-next-actions">
      <Typography.Text strong>后续操作</Typography.Text>
      <ol style={{margin: "4px 0 0", paddingLeft: 18}}>
        {nextActions.map((action, index) => <li key={index}><span style={{overflowWrap: "anywhere"}}>{action}</span></li>)}
      </ol>
    </div>}
  </Space>;
}

/** Compact reflection of a matching record near the preview (after re-preview). */
export function InlineAcquisitionNote({record}: {record: AssetAcquisition}) {
  return <Space wrap size={4} data-testid="acquire-inline-note">
    <AcquisitionTag state={record.state}/>
    {record.state === "ACQUIRING" && <Typography.Text type="secondary">获取中 {record.progress?.files_done ?? 0}/{record.file_count} 个文件</Typography.Text>}
    {record.state === "LOCALIZED" && <Typography.Text type="secondary">该预览的字节已获取到本地缓存（获取 ≠ 登记 ≠ 准入）</Typography.Text>}
    {record.state === "VERIFY_FAILED" && <Typography.Text type="danger">文件校验未通过 {record.integrity?.problems.length ?? 0} 处：资产不可用，未登记任何内容</Typography.Text>}
    {record.state === "FAILED" && <Typography.Text type="danger">获取失败：{record.error?.message ?? "未知原因"}</Typography.Text>}
  </Space>;
}

/** Full state block while / after polling: progress, integrity problems, retry. */
export function AcquisitionStateBlock({record, onRetry, retrying, testIdPrefix = "acquire"}: {
  record: AssetAcquisition;
  onRetry?: () => void;
  retrying?: boolean;
  testIdPrefix?: string;
}) {
  if (record.state === "ACQUIRING") {
    const progress = record.progress ?? {files_done: 0, bytes_transferred: 0};
    return <Space direction="vertical" size={4} style={{width: "100%"}} data-testid={`${testIdPrefix}-progress`}>
      <Space wrap size={4}>
        <AcquisitionTag state={record.state}/>
        <Typography.Text>已完成 {progress.files_done}/{record.file_count} 个文件 · 已传输 {formatAssetBytes(progress.bytes_transferred)} / {formatAssetBytes(record.total_bytes)}</Typography.Text>
      </Space>
      <Progress percent={percent(progress.files_done, record.file_count)} size="small" status="active"/>
      <Progress percent={percent(progress.bytes_transferred, record.total_bytes)} size="small" status="active"/>
    </Space>;
  }
  if (record.state === "LOCALIZED") {
    return <Space wrap size={4} data-testid={`${testIdPrefix}-localized`}>
      <AcquisitionTag state={record.state}/>
      <Typography.Text>文件已获取到本地缓存；正在重新生成预览，随后即可校验并登记不可变版本。</Typography.Text>
    </Space>;
  }
  if (record.state === "VERIFY_FAILED") {
    const problems = record.integrity?.problems ?? [];
    return <Space direction="vertical" size={4} style={{width: "100%"}} data-testid={`${testIdPrefix}-verify-failed`}>
      <Space wrap size={4}><AcquisitionTag state={record.state}/></Space>
      <Alert type="error" showIcon data-testid="acquire-integrity-alert"
        message="资产不可用：文件校验未通过，未登记任何内容，也不会用于训练（training_authorized 恒为 false）"
        description={`${problems.length} 处不一致${record.integrity?.checked_files !== null && record.integrity?.checked_files !== undefined ? `（已校验 ${record.integrity.checked_files} 个文件）` : ""}；请重新预览确认来源后再试。`}/>
      {problems.length > 0 && <ul style={{margin: 0, paddingLeft: 18, maxHeight: 160, overflow: "auto"}} data-testid="acquire-integrity-problems">
        {problems.map((problem, index) => <li key={`${problem.path}:${index}`}>
          <Typography.Text code style={{overflowWrap: "anywhere"}}>{problem.path}</Typography.Text>：{problem.reason}
          {problem.expected !== undefined && problem.actual !== undefined
            ? `（期望 ${String(problem.expected)} / 实际 ${String(problem.actual)}）` : ""}
        </li>)}
      </ul>}
    </Space>;
  }
  // FAILED
  return <Space direction="vertical" size={4} style={{width: "100%"}} data-testid={`${testIdPrefix}-failed`}>
    <Space wrap size={4}>
      <AcquisitionTag state={record.state}/>
      {onRetry && <Button size="small" data-testid="acquire-retry" loading={retrying === true} onClick={onRetry}>重试</Button>}
    </Space>
    <Alert type="error" showIcon data-testid="acquire-error"
      message={`获取失败：${record.error?.message ?? "未知原因"}`}
      description={record.error?.code ? `错误码 ${record.error.code}${record.error.http_status !== null ? ` · HTTP ${record.error.http_status}` : ""}` : null}/>
  </Space>;
}

// ---------------------------------------------------------------------------
// Acquire section (file list + confirm modal + inline states)
// ---------------------------------------------------------------------------

export interface AcquireSectionProps {
  acquisition: AssetAcquisitionOptions;
  files: AssetPreviewFile[];
  record: AssetAcquisition | null;
  submitting: boolean;
  actionError: {message: string; code: string | null} | null;
  onDismissActionError: () => void;
  /** Performs the confirmed POST (with a fresh request_key); throws on refusal. */
  submitAcquire: () => Promise<void>;
  testIdPrefix?: string;
}

export function AcquireSection({acquisition, files, record, submitting, actionError, onDismissActionError, submitAcquire, testIdPrefix = "acquire"}: AcquireSectionProps) {
  const overBudget = acquisition.within_budget === false;
  // A controlled <Modal> instead of the static Modal.confirm: the static method renders into a
  // detached root that never appeared in the real browser (React 19 + antd 5 in this app), so the
  // acquire button did nothing; found by the business-loop Chromium journey (J01R).
  const [confirmOpen, setConfirmOpen] = useState(false);
  function onConfirmOk() {
    void submitAcquire().then(() => setConfirmOpen(false)).catch(() => undefined);
  }
  const confirmContent = <Space direction="vertical" size="small" style={{width: "100%"}}>
    <Typography.Text>
      将从远端获取 <Typography.Text strong>{acquisition.file_count}</Typography.Text> 个文件
      （共 <Typography.Text strong>{formatAssetBytes(acquisition.total_bytes)}</Typography.Text>）到服务端本地缓存。
    </Typography.Text>
    {acquisition.sizes_known === false && <Typography.Text type="warning">服务端未报告全部文件大小，实际大小可能不同。</Typography.Text>}
    <Typography.Text type="secondary">{ACQUIRE_BOUNDARY_COPY}</Typography.Text>
  </Space>;
  const budgetBlock = overBudget && <Alert type="error" showIcon data-testid="acquire-budget-block"
    message={`该来源共 ${formatAssetBytes(acquisition.total_bytes)}，超过服务端获取预算 ${formatAssetBytes(acquisition.budget_bytes ?? null)}；需运维调高服务端预算（max_acquire_bytes）后才能获取。`}/>;
  const confirmModal = <Modal open={confirmOpen} title="确认获取到本地？" okText="确认获取到本地" cancelText="取消"
    okButtonProps={{danger: overBudget, disabled: overBudget, loading: submitting, "data-testid": "acquire-confirm-ok"}}
    cancelButtonProps={{"data-testid": "acquire-confirm-cancel"}}
    onOk={onConfirmOk} onCancel={() => { if (!submitting) setConfirmOpen(false); }} destroyOnClose>
    <div data-testid="acquire-confirm">{confirmContent}</div>
  </Modal>;
  if (!acquisition.available) {
    const reason = acquisition.reason ?? "";
    return <div data-testid={`${testIdPrefix}-unavailable`}>
      <Typography.Text type="secondary">获取不可用：{ACQUIRE_REFUSAL_LABELS[reason] ?? (reason || "原因未知")}</Typography.Text>
    </div>;
  }
  return <Space direction="vertical" size="small" style={{width: "100%"}} data-testid={`${testIdPrefix}-section`}>
    {actionError && <Alert type="error" showIcon data-testid="acquire-action-error" closable onClose={onDismissActionError}
      message={`获取被拒绝：${actionError.message}`}
      description={actionError.code ? ACQUIRE_CONFLICT_LABELS[actionError.code] ?? `错误码 ${actionError.code}` : null}/>}
    <div data-testid="acquire-file-total">
      <Typography.Text strong>远端文件清单：</Typography.Text>
      <Typography.Text>共 {acquisition.file_count} 个文件 · 总计 {formatAssetBytes(acquisition.total_bytes)}</Typography.Text>
    </div>
    <div data-testid="acquire-file-list"
      style={{maxHeight: 240, overflow: "auto", border: "1px solid #f0f0f0", borderRadius: 4, padding: "4px 8px", minWidth: 0, maxWidth: "100%"}}>
      {files.map(file => <div key={file.path}
        style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "baseline", justifyContent: "space-between", minWidth: 0}}>
        <Typography.Text ellipsis title={file.path} style={{minWidth: 0, maxWidth: "100%", flex: "1 1 160px"}}>{file.path}</Typography.Text>
        <Space size={4} wrap>
          {file.role && <Tag style={{marginInlineEnd: 0}}>{file.role}</Tag>}
          <Typography.Text type="secondary">{formatAssetBytes(file.bytes)}</Typography.Text>
        </Space>
      </div>)}
    </div>
    {/* Shown next to the (disabled) button: the confirmation dialog cannot be opened over budget,
        so the reason must be visible in the section itself. */}
    {budgetBlock}
    <Space wrap size={8}>
      <Button type="primary" data-testid="acquire-button" loading={submitting} disabled={overBudget}
        onClick={() => setConfirmOpen(true)}>获取到本地</Button>
      {acquisition.repair === true && <Tag color="orange">将修复本地已有缓存（repair）</Tag>}
    </Space>
    <Typography.Text type="secondary">{ACQUIRE_BOUNDARY_COPY}</Typography.Text>
    {confirmModal}
    {record && <AcquisitionStateBlock record={record} onRetry={record.state === "FAILED" ? () => { void submitAcquire().catch(() => undefined); } : undefined} retrying={submitting} testIdPrefix={testIdPrefix}/>}
  </Space>;
}

// ---------------------------------------------------------------------------
// 获取记录 card (persisted records; survives refresh)
// ---------------------------------------------------------------------------

export function AcquisitionRecordsCard({records, loading, error, onReload, maxRows = 8}: {
  records: AssetAcquisition[];
  loading: boolean;
  error: string | null;
  onReload: () => void;
  maxRows?: number;
}) {
  const shown = records.slice(0, maxRows);
  return <Card size="small" title={`获取记录（${records.length}）`} data-testid="acquire-records"
    extra={<Button size="small" data-testid="acquire-records-reload" loading={loading} onClick={onReload}>刷新</Button>}>
    {error && <Alert type="error" showIcon message={`获取记录读取失败：${error}`}
      action={<Button size="small" onClick={onReload}>重试</Button>}/>}
    {!error && loading && records.length === 0 && <div role="status" data-testid="acquire-records-loading"><Spin size="small"/> 正在读取获取记录…</div>}
    {!error && !loading && records.length === 0 &&
      <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="尚无获取记录；只有你确认后才会获取到本地缓存"/>}
    {shown.length > 0 && <Space direction="vertical" size={6} style={{width: "100%", marginTop: error ? 8 : 0}}>
      {shown.map(record => <div key={record.acquisition_id} data-testid="acquire-record"
        style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", minWidth: 0}}>
        <Tag>{ASSET_KIND_LABELS[record.kind] ?? record.kind}</Tag>
        <Typography.Text ellipsis title={record.source.locator ?? "UNKNOWN"} style={{minWidth: 0, maxWidth: 280}}>
          {record.source.locator ?? "UNKNOWN"}
        </Typography.Text>
        {record.commit && <Typography.Text code>{record.commit.slice(0, 12)}</Typography.Text>}
        <AcquisitionTag state={record.state}/>
        {record.state === "ACQUIRING" &&
          <Typography.Text type="secondary">{record.progress?.files_done ?? 0}/{record.file_count} · {formatAssetBytes(record.progress?.bytes_transferred ?? 0)}/{formatAssetBytes(record.total_bytes)}</Typography.Text>}
        <Typography.Text type="secondary">{formatAcquisitionTime(record.created_at)}</Typography.Text>
      </div>)}
      {records.length > shown.length && <Typography.Text type="secondary">仅显示最近 {shown.length} 条（共 {records.length} 条）。</Typography.Text>}
    </Space>}
  </Card>;
}

// ---------------------------------------------------------------------------
// Polling / records hook shared by both pages
// ---------------------------------------------------------------------------

export interface UseAcquisitionTrackingParams {
  client: AssetAcquisitionClient;
  projectId: string;
  kind: AssetKind;
  /** Digest of the preview currently shown; used to fire onLocalized once. */
  previewDigest?: string | null;
  /** Called when a matching record transitions ACQUIRING → LOCALIZED. */
  onLocalized?: () => void;
  /** Skip loading / polling entirely (e.g. on a detail route that shows no acquire UI). */
  enabled?: boolean;
}

export interface AcquisitionTracking {
  records: AssetAcquisition[];
  recordsLoading: boolean;
  recordsError: string | null;
  reloadRecords: () => void;
  submitting: boolean;
  actionError: {message: string; code: string | null} | null;
  clearActionError: () => void;
  /** POST acquire with confirm:true and a fresh request_key for this digest. */
  submitAcquire: (previewDigest: string) => Promise<void>;
  /** Newest record matching the given preview digest (origin or result). */
  recordForPreview: (previewDigest: string | null | undefined) => AssetAcquisition | null;
}

export function useAcquisitionTracking(params: UseAcquisitionTrackingParams): AcquisitionTracking {
  const {client, projectId, kind} = params;
  const enabled = params.enabled !== false;
  const [records, setRecords] = useState<AssetAcquisition[]>([]);
  const [recordsLoading, setRecordsLoading] = useState(enabled);
  const [recordsError, setRecordsError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<{message: string; code: string | null} | null>(null);
  // Refs keep the 700 ms interval closure fresh without re-subscribing.
  const recordsRef = useRef<AssetAcquisition[]>(records);
  const digestRef = useRef<string | null>(params.previewDigest ?? null);
  const onLocalizedRef = useRef(params.onLocalized);
  recordsRef.current = records;
  digestRef.current = params.previewDigest ?? null;
  onLocalizedRef.current = params.onLocalized;

  useEffect(() => {
    if (!enabled) { setRecordsLoading(false); return; }
    let cancelled = false;
    setRecordsLoading(true);
    setRecordsError(null);
    client.acquisitions(projectId, {limit: ACQUIRE_LIST_LIMIT})
      .then(items => { if (!cancelled) setRecords(items); })
      .catch((e: unknown) => { if (!cancelled) setRecordsError(errorText(e)); })
      .finally(() => { if (!cancelled) setRecordsLoading(false); });
    return () => { cancelled = true; };
  }, [client, projectId, reloadToken, enabled]);

  async function pollAcquiring() {
    const acquiring = recordsRef.current.filter(record => record.state === "ACQUIRING");
    if (!acquiring.length) return;
    const settled = await Promise.allSettled(acquiring.map(record => client.acquisition(projectId, record.acquisition_id)));
    let localizedMatch = false;
    setRecords(previous => previous.map(record => {
      for (const result of settled) {
        if (result.status !== "fulfilled") continue;
        const next = result.value;
        if (next.acquisition_id !== record.acquisition_id) continue;
        if (record.state === "ACQUIRING" && next.state === "LOCALIZED" && acquisitionMatchesPreview(next, digestRef.current)) {
          localizedMatch = true;
        }
        return next;
      }
      return record;
    }));
    if (localizedMatch) onLocalizedRef.current?.();
  }

  useEffect(() => {
    if (!enabled) return;
    const timer = setInterval(() => { void pollAcquiring(); }, 700);
    return () => clearInterval(timer);
  }, [client, projectId, enabled]);

  const submitAcquire = useCallback(async (previewDigest: string) => {
    const body = buildAcquireBody(kind, previewDigest, newAcquireRequestKey());
    setSubmitting(true);
    setActionError(null);
    try {
      const record = await client.acquire(projectId, body);
      setRecords(previous => [record, ...previous.filter(item => item.acquisition_id !== record.acquisition_id)]);
    } catch (e) {
      setActionError({message: errorText(e), code: e instanceof AssetAcquisitionError ? e.code : null});
      throw e;
    } finally {
      setSubmitting(false);
    }
  }, [client, kind, projectId]);

  const recordForPreview = useCallback((previewDigest: string | null | undefined): AssetAcquisition | null => {
    if (!previewDigest) return null;
    return records.find(record => acquisitionMatchesPreview(record, previewDigest)) ?? null;
  }, [records]);

  return {
    records,
    recordsLoading,
    recordsError,
    reloadRecords: useCallback(() => setReloadToken(token => token + 1), []),
    submitting,
    actionError,
    clearActionError: useCallback(() => setActionError(null), []),
    submitAcquire,
    recordForPreview,
  };
}

/** Default acquisition client for pages that do not inject one (browser fetch). */
export function defaultAcquisitionClient(): AssetAcquisitionClient {
  return createAssetAcquisitionClient();
}
