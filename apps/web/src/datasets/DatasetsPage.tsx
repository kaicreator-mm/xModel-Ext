/**
 * R6 03A formal dataset page: SourceSpec → preview → explicit commit, revision
 * list, detail (identity / files / fields / distribution / generation facts /
 * versions / usage & repair history) and ID-only paginated file preview.
 *
 * Boundaries:
 *  - nothing here trains, downloads, admits or overwrites; `training_authorized`
 *    and `download_authorized` are always false and the parsers reject anything
 *    else; a preview never downloads — a remote source is copied to the local
 *    cache only by an explicit user-confirmed POST imports/acquire (i106, see
 *    ../acquisition) and the page keeps polling that record until it settles;
 *  - a blocked (bad-row) source can be registered for inspection only after an
 *    explicit acknowledgement; blocked revisions render a 禁训 banner;
 *  - deep links carry exact `revision` (and optional `file`); a refresh re-reads
 *    that revision and a mismatch is an error, never "latest";
 *  - project switch and stale responses are handled with AbortController + an
 *    epoch guard; failures show the server message and a retry, never blanks.
 */
import {useEffect, useMemo, useRef, useState, type ReactNode} from "react";
import {Alert, Button, Card, Checkbox, Descriptions, Empty, Input, Select, Space, Spin, Table, Tag, Typography} from "antd";
import {
  AcquisitionRecordsCard,
  AcquireSection,
  InlineAcquisitionNote,
  PreviewGuidance,
  RemoteStatusView,
  PREVIEW_STATE_LABELS,
  useAcquisitionTracking,
} from "../acquisition/index.ts";
import type {AssetAcquisitionClient} from "../acquisition/index.ts";
import {createDatasetHttpClient, DATASET_FILE_PREVIEW_LIMIT, type DatasetClient, type DatasetDetailQuery, DatasetHttpError} from "./client.ts";
import {
  EMPTY_IMPORT_FORM,
  IMPORT_LIMITS,
  LENGTH_BUCKET_LABELS,
  admissionView,
  boolText,
  buildCommitBody,
  buildImportRequest,
  cellText,
  commitGate,
  filePager,
  formatBytes,
  formatInt,
  importDecision,
  makeDatasetRequestKey,
  rowColumns,
  shortDigest,
} from "./model.ts";
import {datasetDetailHash, datasetListHash, resolveDatasetRoute} from "./route.ts";
import type {
  DatasetDetail,
  DatasetFilePreview,
  DatasetFileRow,
  DatasetPreview,
  DatasetRevision,
  DatasetVersionRow,
} from "./types.ts";

export interface DatasetsPageProps {
  projectId: string;
  hashRoute?: string | null;
  client?: DatasetClient;
  onNavigate?: (href: string) => void;
}

function defaultNavigate(href: string): void {
  window.location.hash = href;
}

function errorText(e: unknown): string {
  if (e instanceof Error && e.message) return e.message;
  return String(e ?? "未知错误");
}

// ---------------------------------------------------------------------------
// Pure presentational sections (exported for SSR tests)
// ---------------------------------------------------------------------------

export function AdmissionBanner({rev, testId = "datasets-admission-banner"}: {
  rev: Pick<DatasetRevision, "dataAdmission" | "trainable" | "trainingEligible" | "trainingBlockers" | "badRowCount">;
  testId?: string;
}) {
  const view = admissionView(rev);
  return <Alert type={view.level} showIcon data-testid={testId} message={`数据准入：${view.label}`}
    description={<ul style={{margin: 0, paddingLeft: 18}}>{view.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>}/>;
}

export function FieldsSection({fields, distribution}: {fields: DatasetRevision["fields"]; distribution: DatasetRevision["distribution"]}) {
  if (!fields.length) return <Card size="small" title="字段" data-testid="datasets-fields"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="服务端未报告字段（UNKNOWN）"/></Card>;
  return <Card size="small" title={`字段（${fields.length}）`} data-testid="datasets-fields">
    <Table size="small" rowKey="name" pagination={fields.length > 10 ? {pageSize: 10} : false} dataSource={fields} scroll={{x:520}}
      columns={[
        {title: "字段", dataIndex: "name", render: (v: string) => <Typography.Text code>{v}</Typography.Text>},
        {title: "出现行数", dataIndex: "present", render: (v: number) => formatInt(v)},
        {title: "字符串值", dataIndex: "stringValues", render: (v: number) => formatInt(v)},
        {title: "类型", dataIndex: "types", render: (types: Record<string, number>) =>
          Object.entries(types).map(([type, count]) => <Tag key={type}>{type} × {formatInt(count)}</Tag>)},
        {title: "长度 min/mean/max", key: "len", render: (_: unknown, row: DatasetRevision["fields"][number]) => {
          const length = distribution?.lengths[row.name];
          return length ? `${formatInt(length.min)} / ${length.mean === null ? "UNKNOWN" : length.mean.toFixed(1)} / ${formatInt(length.max)}` : "UNKNOWN";
        }},
      ]}/></Card>;
}

export function DistributionSection({distribution}: {distribution: DatasetRevision["distribution"]}) {
  if (!distribution) return <Card size="small" title="分布" data-testid="datasets-distribution"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="服务端未报告分布（UNKNOWN）"/></Card>;
  const lengthRows = Object.entries(distribution.lengths).map(([field, stat]) => ({field, ...stat}));
  const categorical = Object.entries(distribution.categorical);
  return <Card size="small" title="分布（逐来源统计，坏行单列）" data-testid="datasets-distribution">
    <Descriptions size="small" column={{xs: 1, sm: 2, md: 4}} items={[
      {key: "rows", label: "总行数", children: formatInt(distribution.rows)},
      {key: "valid", label: "有效行", children: formatInt(distribution.validRows)},
      {key: "bad", label: "坏行", children: <Typography.Text type={distribution.badRows ? "danger" : undefined}>{formatInt(distribution.badRows)}</Typography.Text>},
      {key: "blank", label: "跳过空行", children: formatInt(distribution.skippedBlankLines)},
      ...Object.entries(distribution.directions).map(([direction, count]) => ({key: "dir:" + direction, label: `方向 ${direction}`, children: formatInt(count)})),
      ...Object.entries(distribution.roles).map(([role, count]) => ({key: "role:" + role, label: `角色 ${role}`, children: formatInt(count)})),
    ]}/>
    {lengthRows.length > 0 && <Table size="small" rowKey="field" pagination={false} dataSource={lengthRows} scroll={{x:520}}
      columns={[
        {title: "文本字段", dataIndex: "field"},
        {title: "样本数", dataIndex: "count", render: (v: number) => formatInt(v)},
        {title: "min", dataIndex: "min", render: (v: number) => formatInt(v)},
        {title: "mean", dataIndex: "mean", render: (v: number | null) => v === null ? "UNKNOWN" : v.toFixed(1)},
        {title: "max", dataIndex: "max", render: (v: number) => formatInt(v)},
        ...LENGTH_BUCKET_LABELS.map(([key, label]) => ({title: label, key, render: (_: unknown, row: typeof lengthRows[number]) => formatInt(row.buckets[key])})),
      ]}/>}
    {categorical.length > 0 && <Space wrap style={{marginTop: 8}}>{categorical.map(([field, values]) =>
      <span key={field}>{field}：{Object.entries(values).map(([value, count]) => <Tag key={value}>{value} × {formatInt(count)}</Tag>)}</span>)}</Space>}
  </Card>;
}

/** Generation model / prompt / license / mapping facts: declared values only, UNKNOWN when undeclared. */
function generationModelsChildren(rev: DatasetRevision): ReactNode {
  if (rev.generationModels === null) return "UNKNOWN";
  if (Object.keys(rev.generationModels).length === 0) return <span data-testid="datasets-generation-models">未声明（UNKNOWN）</span>;
  return <pre className="result-json" data-testid="datasets-generation-models">{JSON.stringify(rev.generationModels, null, 2)}</pre>;
}

function promptsChildren(rev: DatasetRevision): ReactNode {
  if (rev.prompts.length) {
    return <ol style={{margin: 0, paddingLeft: 18}}>{rev.prompts.map((prompt, index) =>
      <li key={index}><span style={{whiteSpace: "pre-wrap"}}>{typeof prompt === "string" ? prompt : JSON.stringify(prompt)}</span></li>)}</ol>;
  }
  if (rev.prompt) return <span style={{whiteSpace: "pre-wrap"}}>{rev.prompt}</span>;
  return <span data-testid="datasets-prompts">未声明（UNKNOWN）</span>;
}

export function ProvenanceSection({rev}: {rev: DatasetRevision}) {
  return <Card size="small" title="来源、生成模型与提示词（仅声明值）" data-testid="datasets-provenance">
    <Descriptions size="small" column={{xs: 1, sm: 1}} items={[
      {key: "source", label: "来源类型", children: rev.sourceKind ?? "UNKNOWN"},
      {key: "locator", label: "来源位置", children: rev.sourceLocator
        ? <Typography.Text style={{wordBreak: "break-all"}}>{rev.sourceLocator}</Typography.Text> : "UNKNOWN"},
      ...(rev.sourceRevision ? [{key: "srev", label: "来源版本", children: <Typography.Text code>{rev.sourceRevision}</Typography.Text>}] : []),
      {key: "models", label: "生成模型", children: generationModelsChildren(rev)},
      {key: "prompts", label: "提示词", children: promptsChildren(rev)},
      ...(rev.promptVersion ? [{key: "pver", label: "提示词版本", children: <Typography.Text code>{rev.promptVersion}</Typography.Text>}] : []),
      {key: "license", label: "许可", children: rev.license ? `${rev.license}（${rev.licenseSource ?? "UNKNOWN"}）` : <Typography.Text type="warning">未声明</Typography.Text>},
      {key: "schema", label: "schema_type", children: rev.schemaType ?? "UNKNOWN"},
      ...(rev.description ? [{key: "desc", label: "说明", children: <span style={{whiteSpace: "pre-wrap"}}>{rev.description}</span>}] : []),
      ...(rev.mapping && Object.keys(rev.mapping).length ? [{key: "map", label: "字段映射", children: <pre className="result-json">{JSON.stringify(rev.mapping, null, 2)}</pre>}] : []),
      ...(rev.metadata && Object.keys(rev.metadata).length ? [{key: "meta", label: "元数据", children: <pre className="result-json">{JSON.stringify(rev.metadata, null, 2)}</pre>}] : []),
    ]}/>
  </Card>;
}

export function VersionsSection({detail, onOpen}: {detail: DatasetDetail; onOpen: (revision: number) => void}) {
  if (!detail.versions.length) return <Card size="small" title="版本" data-testid="datasets-versions"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="服务端未报告版本历史（UNKNOWN）"/></Card>;
  return <Card size="small" title={`版本历史（${detail.versionCount}）`} data-testid="datasets-versions">
    <Table size="small" rowKey="revision" pagination={false} dataSource={detail.versions} scroll={{x:560}}
      columns={[
        {title: "版本", dataIndex: "revision", render: (v: number) => <span data-testid={`datasets-version-${v}`}>r{v}{v === detail.currentRevision ? <Tag color="blue" style={{marginLeft: 6}}>当前</Tag> : null}{v === detail.revision ? <Tag style={{marginLeft: 6}}>查看中</Tag> : null}</span>},
        {title: "摘要", dataIndex: "digest", render: (v: string) => <Typography.Text code>{shortDigest(v)}</Typography.Text>},
        {title: "行数", dataIndex: "rowCount", render: (v: number | null) => formatInt(v)},
        {title: "可训练", dataIndex: "trainable", render: (v: boolean | null) => boolText(v)},
        {title: "基于", dataIndex: "baseRevision", render: (v: number | null) => v === null ? "—" : `r${v}`},
        {title: "登记时间", dataIndex: "createdAt", render: (v: string | null) => v ?? "UNKNOWN"},
        ...(detail.versions.length > 1 ? [{title: "操作", key: "open", render: (_: unknown, row: DatasetVersionRow) =>
          <Button size="small" disabled={row.revision === detail.revision} data-testid={`datasets-open-version-${row.revision}`} onClick={() => onOpen(row.revision)}>查看该版本</Button>}] : []),
      ]}/>
  </Card>;
}

export function HistorySection({detail}: {detail: DatasetDetail}) {
  const usage = detail.usageHistory;
  const repairs = detail.repairHistory;
  return <Card size="small" title="使用与修复历史（本版本）" data-testid="datasets-history">
    <Space direction="vertical" size="small" style={{width: "100%"}}>
      <div data-testid="datasets-usage-summary">{usage.length
        ? `本版本有 ${usage.length} 条使用记录（记录不等于质量结论）`
        : "本版本尚无训练使用记录（服务端返回空历史）"}</div>
      {usage.length > 0 && <Table size="small" rowKey="id" pagination={false} dataSource={usage} scroll={{x:520}}
        columns={[
          {title: "类型", dataIndex: "kind"},
          {title: "时间", dataIndex: "createdAt", render: (v: string | null) => v ?? "UNKNOWN"},
          {title: "运行", dataIndex: "runId", render: (v: string | null) => v ?? "—"},
          {title: "计划", dataIndex: "planId", render: (v: string | null) => v ?? "—"},
          {title: "备注", dataIndex: "note", render: (v: string | null) => v ?? "—"},
        ]}/>}
      <div data-testid="datasets-repair-summary">{repairs.length
        ? <details><summary>{repairs.length} 条修复记录</summary><pre className="result-json">{JSON.stringify(repairs, null, 2)}</pre></details>
        : "本版本尚无修复记录（服务端返回空历史）"}</div>
    </Space>
  </Card>;
}

export function ImportPreviewView({preview, acquire, inlineNote}: {preview: DatasetPreview; acquire?: ReactNode; inlineNote?: ReactNode}) {
  const view = admissionView(preview);
  const decision = importDecision(preview);
  const previewStateLabel = PREVIEW_STATE_LABELS[preview.state];
  return <Card size="small" title={`导入预览 · ${preview.name}`} data-testid="datasets-preview-card"
    extra={<Space size={4} wrap><Tag>{preview.state}</Tag>
      {previewStateLabel && <Tag color="blue" data-testid="datasets-preview-state-label">{previewStateLabel}</Tag>}
      <Tag color={preview.usable ? "green" : "red"}>usable={String(preview.usable)}</Tag><Tag color={view.level}>trainable={String(preview.trainable)}</Tag></Space>}>
    <Space direction="vertical" size="small" style={{width: "100%"}}>
      <Alert type={decision.canCommit ? "info" : "warning"} showIcon data-testid="datasets-import-decision"
        message={decision.canCommit ? "该预览可登记为不可变候选版本（登记 ≠ 准入 ≠ 训练）" : "该预览不可登记"}
        description={decision.reasons.length ? <ul style={{margin: 0, paddingLeft: 18}}>{decision.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
          : "登记后生成新的 DatasetRevision；原始字节按内容寻址保存，不覆盖任何已有版本。"}/>
      <AdmissionBanner rev={preview} testId="datasets-preview-admission"/>
      <RemoteStatusView remote={preview.remote}/>
      <PreviewGuidance missing={preview.missing} nextActions={preview.next_actions}/>
      <Descriptions size="small" column={{xs: 1, sm: 2, md: 3}} items={[
        {key: "dsid", label: "数据集 ID（登记目标）", children: <Typography.Text code copyable style={{wordBreak: "break-all"}} data-testid="datasets-preview-dataset-id">{preview.datasetId}</Typography.Text>},
        {key: "rows", label: "总行数", children: formatInt(preview.rowCount)},
        {key: "valid", label: "有效行", children: formatInt(preview.validRowCount)},
        {key: "bad", label: "坏行", children: <Typography.Text type={preview.badRowCount ? "danger" : undefined}>{formatInt(preview.badRowCount)}</Typography.Text>},
        {key: "bytes", label: "总字节", children: formatBytes(preview.totalBytes)},
        {key: "files", label: "文件数", children: formatInt(preview.files.length)},
        {key: "avail", label: "可用性", children: preview.availability ?? "UNKNOWN"},
        {key: "admission", label: "数据准入", children: preview.dataAdmission},
        {key: "policy", label: "获取策略", children: preview.acquisitionPolicy ?? "UNKNOWN"},
        {key: "license", label: "许可", children: preview.license ? `${preview.license}（${preview.licenseSource ?? "UNKNOWN"}）` : <Typography.Text type="warning">未声明</Typography.Text>},
      ]}/>
      {preview.badRows.length > 0 && <div data-testid="datasets-preview-bad-rows">
        <Typography.Text type="danger">坏行 {preview.badRows.length} 条（原始行号保留，登记后禁训）：</Typography.Text>
        <ul style={{margin: "4px 0 0", paddingLeft: 18, maxHeight: 160, overflow: "auto"}}>{preview.badRows.map(row =>
          <li key={`${row.fileId}:${row.lineNumber}`}>{row.path} 第 {row.lineNumber} 行{row.reason ? `：${row.reason}` : ""}</li>)}</ul>
      </div>}
      {preview.warnings.length > 0 && <div>警告：{preview.warnings.map(warning => <Tag key={warning} color="orange">{warning}</Tag>)}</div>}
      {preview.files.length > 0 && <Table size="small" rowKey="fileId" pagination={false} dataSource={preview.files} scroll={{x:560}}
        columns={[
          {title: "文件", dataIndex: "name"},
          {title: "格式", dataIndex: "format"},
          {title: "字节", dataIndex: "bytes", render: (v: number | null) => formatBytes(v)},
          {title: "行数", dataIndex: "rowCount", render: (v: number | null) => formatInt(v)},
          {title: "有效", dataIndex: "validRows", render: (v: number | null) => formatInt(v)},
          {title: "坏行", dataIndex: "badRowCount", render: (v: number | null) => v === null ? "UNKNOWN" : <Typography.Text type={v ? "danger" : undefined}>{formatInt(v)}</Typography.Text>},
          {title: "解析错误", dataIndex: "parseError", render: (v: string | null) => v ?? "—"},
        ]}/>}
      {inlineNote}
      {acquire}
      <FieldsSection fields={preview.fields} distribution={preview.distribution}/>
    </Space>
  </Card>;
}

export function FileRowsTable({page}: {page: DatasetFilePreview}) {
  const columns = rowColumns(page.items);
  const pager = filePager(page);
  return <Space direction="vertical" size="small" style={{width: "100%"}}>
    <Space wrap>
      <Tag>{page.format}</Tag>
      <Typography.Text type="secondary" data-testid="datasets-file-range">{pager.rangeText}</Typography.Text>
      <Typography.Text type="secondary">本文件坏行 {formatInt(page.badRowCount)}</Typography.Text>
    </Space>
    <div style={{width: "100%", minWidth: 0, overflow: "hidden"}}>
      <Table size="small" rowKey="lineNumber" pagination={false} dataSource={page.items} scroll={{x: "max-content"}} data-testid="datasets-file-rows"
        rowClassName={(row: DatasetFileRow) => row.valid ? "" : "datasets-bad-row"}
        columns={[
          {title: "行", dataIndex: "lineNumber", width: 72, fixed: "left", render: (v: number) => <span data-testid={`datasets-row-${v}`}>{v}</span>},
          {title: "有效", dataIndex: "valid", width: 72, render: (v: boolean) => v ? <Tag color="green">valid</Tag> : <Tag color="red" data-testid="datasets-bad-row-tag">坏行</Tag>},
          // The reason sits right after validity so a bad row is explained without
          // horizontally scrolling past every record field (narrow viewports).
          {title: "错误 / 原文", key: "error", render: (_: unknown, row: DatasetFileRow) => row.valid ? "—" :
            <span data-testid={`datasets-row-error-${row.lineNumber}`} style={{whiteSpace: "pre-wrap", overflowWrap: "anywhere", maxWidth: 360, display: "inline-block"}}>
              {row.error ?? "服务端未给出原因"}{row.raw ? `\n原文：${row.raw}` : ""}</span>},
          ...(columns.textOnly ? [{title: "文本", key: "text", render: (_: unknown, row: DatasetFileRow) => <span style={{whiteSpace: "pre-wrap", overflowWrap: "anywhere"}}>{row.text ?? ""}</span>}]
            : columns.keys.map(key => ({title: key, key, render: (_: unknown, row: DatasetFileRow) =>
              <span style={{whiteSpace: "pre-wrap", overflowWrap: "anywhere", maxWidth: 360}}>{cellText(row.record?.[key])}</span>}))),
        ]}/>
    </div>
    {columns.truncated && <Typography.Text type="secondary">记录字段较多，仅显示前 {columns.keys.length} 个；完整结构见上方字段表。</Typography.Text>}
  </Space>;
}

// ---------------------------------------------------------------------------
// Import + list panel
// ---------------------------------------------------------------------------

export function DatasetListPanel({projectId, client, onNavigate = defaultNavigate}: {
  projectId: string; client: DatasetClient; onNavigate?: (href: string) => void;
}) {
  const [items, setItems] = useState<DatasetRevision[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [filter, setFilter] = useState("");
  const [form, setForm] = useState(EMPTY_IMPORT_FORM);
  const [formErrors, setFormErrors] = useState<string[]>([]);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [busy, setBusy] = useState<"preview" | "commit" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [ackBlocked, setAckBlocked] = useState(false);
  // Separate staleness guards per concern: a list reload must never invalidate an
  // in-flight preview and vice versa (a shared counter left the page stuck loading).
  const listEpoch = useRef(0);
  const actionEpoch = useRef(0);
  // i106: acquisition adapter over DatasetClient + shared tracking hook: loads
  // 获取记录 on mount, resumes polling ACQUIRING records, re-runs this preview
  // once a matching record becomes LOCALIZED (bytes then verify as local).
  const acquisitionClient = useMemo<AssetAcquisitionClient>(() => ({
    acquire: (pid, body, opts) => client.acquire(pid, body, opts),
    acquisitions: (pid, opts) => client.acquisitions(pid, opts),
    acquisition: (pid, id, opts) => client.acquisition(pid, id, opts),
  }), [client]);
  const acq = useAcquisitionTracking({
    client: acquisitionClient, projectId, kind: "dataset",
    previewDigest: preview?.previewDigest ?? null,
    onLocalized: () => { void runPreview(); },
  });

  useEffect(() => {
    const current = ++listEpoch.current;
    const abort = new AbortController();
    setLoading(true); setError(null); setNextCursor(null);
    client.list(projectId, {signal: abort.signal})
      .then(value => {
        if (listEpoch.current !== current) return;
        setItems(value.items); setNextCursor(value.nextCursor);
      })
      .catch((e: unknown) => {
        if (listEpoch.current === current && !(e instanceof Error && e.name === "AbortError")) setError(errorText(e));
      })
      .finally(() => { if (listEpoch.current === current) setLoading(false); });
    return () => abort.abort();
  }, [client, projectId, reload]);

  // Follow the server cursor instead of silently truncating at the first page.
  async function loadMore() {
    if (!nextCursor || loadingMore) return;
    const current = listEpoch.current;
    const abort = new AbortController();
    setLoadingMore(true);
    try {
      const value = await client.list(projectId, {signal: abort.signal, cursor: nextCursor});
      if (listEpoch.current === current) { setItems(previous => [...previous, ...value.items]); setNextCursor(value.nextCursor); }
    } catch (e) {
      if (listEpoch.current === current) setError("加载更多失败：" + errorText(e));
    } finally {
      if (listEpoch.current === current) setLoadingMore(false);
    }
  }

  // A project switch must never carry over another project's preview / form state,
  // and any preview still in flight for the previous project is discarded.
  useEffect(() => {
    actionEpoch.current += 1;
    setForm(EMPTY_IMPORT_FORM); setPreview(null); setAckBlocked(false); setActionError(null); setFormErrors([]); setFilter("");
  }, [projectId]);

  function update(key: keyof typeof EMPTY_IMPORT_FORM, value: string) {
    setForm(previous => ({...previous, [key]: value}));
    setPreview(null); setAckBlocked(false); setActionError(null);
  }

  async function runPreview() {
    const validation = buildImportRequest(form);
    if (!validation.ok) { setFormErrors(validation.errors); return; }
    setFormErrors([]); setBusy("preview"); setActionError(null); setPreview(null);
    const current = ++actionEpoch.current;
    try {
      const value = await client.preview(projectId, validation.body);
      if (actionEpoch.current === current) setPreview(value);
    } catch (e) {
      if (actionEpoch.current === current) setActionError("导入预览失败：" + errorText(e));
    } finally {
      if (actionEpoch.current === current) setBusy(null);
    }
  }

  async function runCommit() {
    if (!preview) return;
    const gate = commitGate(preview, ackBlocked);
    if (!gate.canCommit) { setActionError(gate.reasons.join("；")); return; }
    setBusy("commit"); setActionError(null);
    try {
      const committed = await client.commit(projectId, buildCommitBody(preview, makeDatasetRequestKey()));
      const firstFile = committed.files.find(file => file.previewable);
      onNavigate(datasetDetailHash({projectId, id: committed.id, revision: committed.revision, fileId: firstFile?.fileId ?? null}));
    } catch (e) {
      setActionError("登记失败：" + errorText(e));
      setBusy(null);
    }
  }

  const gate = commitGate(preview, ackBlocked);
  const activeRecord = preview ? acq.recordForPreview(preview.previewDigest) : null;
  const inlineNote = preview && !preview.acquisition?.available && activeRecord
    ? <InlineAcquisitionNote record={activeRecord}/> : null;
  const acquireNode = preview?.acquisition
    ? <AcquireSection
        acquisition={preview.acquisition}
        files={preview.files.map(file => ({path: file.name, bytes: file.bytes}))}
        record={activeRecord}
        submitting={acq.submitting}
        actionError={acq.actionError}
        onDismissActionError={acq.clearActionError}
        submitAcquire={() => acq.submitAcquire(preview.previewDigest)}
        testIdPrefix="datasets-acquire"/>
    : null;
  const shown = filter.trim()
    ? items.filter(item => item.name.toLowerCase().includes(filter.trim().toLowerCase()) || item.id.toLowerCase().includes(filter.trim().toLowerCase()))
    : items;

  return <Space direction="vertical" size="middle" className="page-stack" data-testid="datasets-page">
    <Card title="数据集导入 · SourceSpec → 预览 → 显式登记不可变版本" extra={<Tag>preview → commit</Tag>}>
      <Alert type="info" message="支持本地 JSONL / CSV / Parquet / TXT（服务端已授权路径）与远端 HF / GitHub 数据集；预览不会下载任何文件，只有你确认后才会获取到本地缓存；登记不等于准入或训练授权。" data-testid="datasets-import-note"/>
      <Space direction="vertical" className="page-stack" style={{marginTop: 12}} size="small">
        <Input aria-label="数据来源路径" data-testid="datasets-import-path" value={form.path} maxLength={IMPORT_LIMITS.path} disabled={busy !== null}
          onChange={e => update("path", e.target.value)} placeholder="服务端已授权的数据文件或目录（单文件 ≤ 64 MiB，≤ 200000 行）"/>
        <Input aria-label="数据集名称（可选）" data-testid="datasets-import-name" value={form.name} maxLength={IMPORT_LIMITS.name} disabled={busy !== null}
          onChange={e => update("name", e.target.value)} placeholder="数据集名称（可选，≤ 120 字符；留空由服务端按来源命名）"/>
        <Select allowClear aria-label="目标数据集（可选）" data-testid="datasets-import-target" placeholder="登记为已有数据集的新版本（可选；留空则新建）"
          style={{width: "100%"}} value={form.datasetId || undefined} disabled={busy !== null || items.length === 0}
          onChange={value => {
            update("datasetId", value ?? "");
            const target = items.find(item => item.id === value);
            if (target && !form.name.trim()) setForm(previous => ({...previous, name: target.name}));
          }}
          options={items.map(item => ({value: item.id, label: `${item.name} · ${item.id} · 当前 r${item.revision}`}))}/>
        <Input aria-label="许可（可选）" data-testid="datasets-import-license" value={form.license} maxLength={IMPORT_LIMITS.license} disabled={busy !== null}
          onChange={e => update("license", e.target.value)} placeholder="许可（可选，如 CC-BY-4.0）"/>
        <Input.TextArea aria-label="说明（可选）" data-testid="datasets-import-description" value={form.description} maxLength={IMPORT_LIMITS.description} disabled={busy !== null} rows={2}
          onChange={e => update("description", e.target.value)} placeholder="说明（可选）"/>
        <Input.TextArea aria-label="提示词（可选）" data-testid="datasets-import-prompt" value={form.prompt} maxLength={IMPORT_LIMITS.prompt} disabled={busy !== null} rows={2}
          onChange={e => update("prompt", e.target.value)} placeholder="提示词（可选；若数据由模型生成，记录所用提示词）"/>
        {formErrors.length > 0 && <Alert type="error" showIcon message="表单未通过校验" description={<ul style={{margin: 0, paddingLeft: 18}}>{formErrors.map(err => <li key={err}>{err}</li>)}</ul>}/>}
        {actionError && <Alert type="error" showIcon message={actionError} data-testid="datasets-action-error" closable onClose={() => setActionError(null)}/>}
        <Space wrap>
          <Button type="primary" data-testid="datasets-import-preview" loading={busy === "preview"} disabled={busy !== null || !form.path.trim()} onClick={() => void runPreview()}>生成导入预览</Button>
          <Button data-testid="datasets-import-commit" danger={!!preview && !preview.trainable} loading={busy === "commit"} disabled={busy !== null || !gate.canCommit} onClick={() => void runCommit()}>登记为不可变候选版本</Button>
        </Space>
        {preview && !preview.trainable && <Checkbox data-testid="datasets-ack-blocked" checked={ackBlocked} disabled={busy !== null} onChange={e => setAckBlocked(e.target.checked)}>
          我已知悉该来源含坏行或不可训练：仅登记为禁训候选版本供检查与修复，不用于训练</Checkbox>}
        {preview && !gate.canCommit && <Typography.Text type="secondary" data-testid="datasets-commit-blocked-reason">{gate.reasons.join("；")}</Typography.Text>}
      </Space>
      {busy === "preview" && <div role="status" className="loading" data-testid="datasets-preview-loading"><Spin size="small"/> 正在解析来源并生成预览…</div>}
      {preview && <div style={{marginTop: 12, minWidth: 0}}><ImportPreviewView preview={preview} acquire={acquireNode} inlineNote={inlineNote}/></div>}
    </Card>

    <AcquisitionRecordsCard records={acq.records} loading={acq.recordsLoading} error={acq.recordsError} onReload={acq.reloadRecords}/>

    <Card title={`数据集版本列表（${shown.length} / ${items.length}）`} data-testid="datasets-list-card"
      extra={<Space><Input aria-label="筛选数据集" data-testid="datasets-filter" allowClear value={filter} onChange={e => setFilter(e.target.value)} placeholder="按名称或 ID 筛选" style={{width: 200}}/>
        <Button data-testid="datasets-reload" loading={loading} onClick={() => setReload(n => n + 1)}>刷新</Button></Space>}>
      {error && <Alert type="error" showIcon message={`数据集列表读取失败：${error}`} data-testid="datasets-list-error"
        action={<Button size="small" onClick={() => setReload(n => n + 1)}>重试</Button>}/>}
      {loading ? <div role="status" className="loading" data-testid="datasets-list-loading"><Spin/> 正在读取数据集版本…</div>
        : error ? null
        : shown.length === 0 ? <Empty data-testid="datasets-list-empty" description={items.length ? "没有匹配的数据集" : "尚无数据集版本；先在上方生成导入预览并登记"}/>
        : <div style={{width: "100%", minWidth: 0, overflow: "hidden"}}><Table size="small" rowKey={item => `${item.id}@${item.revision}`} pagination={{pageSize: 10}} dataSource={shown} scroll={{x: 720}} data-testid="datasets-list-table"
            columns={[
              {title: "数据集", dataIndex: "name", render: (v: string, item: DatasetRevision) => <Button type="link" size="small" style={{padding: 0, maxWidth: 240}} data-testid={`datasets-open-${item.id}`}
                onClick={() => onNavigate(datasetDetailHash({projectId, id: item.id, revision: item.revision}))}>{v}</Button>},
              {title: "ID", dataIndex: "id", render: (v: string) => <Typography.Text code>{v}</Typography.Text>},
              {title: "版本", dataIndex: "revision", render: (v: number) => `r${v}`},
              {title: "行数", key: "rows", render: (_: unknown, item: DatasetRevision) => `${formatInt(item.validRowCount)} 有效 / ${formatInt(item.rowCount)}`},
              {title: "坏行", dataIndex: "badRowCount", render: (v: number) => <Typography.Text type={v ? "danger" : undefined}>{formatInt(v)}</Typography.Text>},
              {title: "准入", key: "adm", render: (_: unknown, item: DatasetRevision) => {
                const blocked = admissionView(item).level === "error";
                return <Tag color={blocked ? "red" : "orange"}>{blocked ? "禁训" : "候选 · 未准入"}</Tag>;
              }},
              {title: "摘要", dataIndex: "digest", render: (v: string) => shortDigest(v)},
            ]}/></div>}
      {nextCursor !== null && <Button data-testid="datasets-list-more" loading={loadingMore} disabled={loading} onClick={() => void loadMore()}>
        {loadingMore ? "正在加载更多…" : "加载更多数据集（服务端还有下一页）"}</Button>}
    </Card>
  </Space>;
}

// ---------------------------------------------------------------------------
// Detail panel
// ---------------------------------------------------------------------------

export function DatasetDetailPanel({projectId, query, client, onNavigate = defaultNavigate}: {
  projectId: string; query: DatasetDetailQuery; client: DatasetClient; onNavigate?: (href: string) => void;
}) {
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{message: string; notFound: boolean} | null>(null);
  const [page, setPage] = useState<DatasetFilePreview | null>(null);
  const [pageLoading, setPageLoading] = useState(false);
  const [pageError, setPageError] = useState<{message: string; notFound: boolean} | null>(null);
  const [offset, setOffset] = useState(0);
  // Separate staleness guards: paging a file must not invalidate the detail request.
  const detailEpoch = useRef(0);
  const pageEpoch = useRef(0);
  const pageAbort = useRef<AbortController | null>(null);

  useEffect(() => {
    const current = ++detailEpoch.current;
    const abort = new AbortController();
    setLoading(true); setError(null); setDetail(null);
    client.detail(projectId, {id: query.id, revision: query.revision}, {signal: abort.signal})
      .then(value => { if (detailEpoch.current === current) setDetail(value); })
      .catch((e: unknown) => {
        if (detailEpoch.current !== current || (e instanceof Error && e.name === "AbortError")) return;
        setError({message: errorText(e), notFound: e instanceof DatasetHttpError && e.status === 404});
      })
      .finally(() => { if (detailEpoch.current === current) setLoading(false); });
    return () => abort.abort();
  }, [client, projectId, query.id, query.revision]);

  useEffect(() => {
    const current = ++pageEpoch.current;
    const abort = new AbortController();
    pageAbort.current = abort;
    setPage(null); setPageError(null); setOffset(0);
    if (!query.fileId) { setPageLoading(false); return; }
    setPageLoading(true);
    client.filePreview(projectId, {id: query.id, revision: query.revision, fileId: query.fileId}, 0, DATASET_FILE_PREVIEW_LIMIT, {signal: abort.signal})
      .then(value => { if (pageEpoch.current === current) setPage(value); })
      .catch((e: unknown) => {
        if (pageEpoch.current !== current || (e instanceof Error && e.name === "AbortError")) return;
        setPageError({message: errorText(e), notFound: e instanceof DatasetHttpError && e.status === 404});
      })
      .finally(() => { if (pageEpoch.current === current) setPageLoading(false); });
    return () => { abort.abort(); pageAbort.current?.abort(); };
  }, [client, projectId, query.id, query.revision, query.fileId]);

  async function loadOffset(nextOffset: number) {
    if (!query.fileId) return;
    const current = ++pageEpoch.current;
    // Abandon the previous page request (switching files/versions or paging quickly).
    pageAbort.current?.abort();
    const abort = new AbortController();
    pageAbort.current = abort;
    setPageLoading(true); setPageError(null);
    try {
      const value = await client.filePreview(projectId, {id: query.id, revision: query.revision, fileId: query.fileId}, nextOffset, DATASET_FILE_PREVIEW_LIMIT, {signal: abort.signal});
      if (pageEpoch.current === current) { setPage(value); setOffset(nextOffset); }
    } catch (e) {
      if (pageEpoch.current !== current || (e instanceof Error && e.name === "AbortError")) return;
      setPageError({message: errorText(e), notFound: e instanceof DatasetHttpError && e.status === 404});
    } finally {
      if (pageEpoch.current === current) setPageLoading(false);
    }
  }

  const href = datasetDetailHash({projectId, id: query.id, revision: query.revision, fileId: query.fileId ?? null});
  const back = <Button size="small" data-testid="datasets-back" onClick={() => onNavigate(datasetListHash(projectId))}>返回数据集列表</Button>;

  if (loading) return <div role="status" className="loading" data-testid="datasets-detail-loading"><Spin/> 正在读取数据集版本…</div>;
  if (error || !detail) {
    let title = "数据集版本读取失败";
    if (error?.notFound) {
      title = "数据集版本不存在（" + query.id + (query.revision ? " r" + String(query.revision) : "") + "）";
    }
    return <Space direction="vertical" className="page-stack" data-testid="datasets-detail-error">
      <Alert type="error" showIcon message={title}
        description={error?.message ?? "未返回数据"} action={back}/>
      {error?.notFound && <Alert type="info" message="该版本可能是旧版 FIT 登记库中的记录；本页只展示 03A 导入生成的 DatasetRevision。"/>}
    </Space>;
  }

  const pager = page ? filePager(page) : null;
  return <Space direction="vertical" size="middle" className="page-stack" data-testid="datasets-detail">
    <Card title={`${detail.name} · r${detail.revision}`} extra={back} data-testid="datasets-identity">
      <AdmissionBanner rev={detail}/>
      <Descriptions size="small" column={{xs: 1, sm: 2}} style={{marginTop: 12}} items={[
        {key: "id", label: "数据集 ID", children: <Typography.Text code copyable data-testid="datasets-id">{detail.id}</Typography.Text>},
        {key: "rev", label: "版本", children: <span data-testid="datasets-revision">r{detail.revision} / 当前 r{detail.currentRevision}（共 {detail.versionCount}）</span>},
        {key: "digest", label: "版本摘要", children: <Typography.Text code copyable style={{wordBreak: "break-all"}}>{detail.digest}</Typography.Text>},
        {key: "ref", label: "身份（project · kind · id · revision）", children: <Typography.Text data-testid="datasets-ref">{detail.projectId} · dataset · {detail.id} · {detail.revision}</Typography.Text>},
        {key: "state", label: "状态", children: detail.state ?? "UNKNOWN"},
        {key: "quality", label: "质量检查", children: <span data-testid="datasets-quality-state">{detail.qualityState ?? "UNKNOWN"}</span>},
        {key: "role", label: "角色", children: detail.role},
        {key: "rows", label: "有效行 / 总行数", children: `${formatInt(detail.validRowCount)} / ${formatInt(detail.rowCount)}`},
        {key: "bad", label: "坏行", children: <Typography.Text type={detail.badRowCount ? "danger" : undefined}>{formatInt(detail.badRowCount)}</Typography.Text>},
        {key: "bytes", label: "总字节", children: formatBytes(detail.totalBytes)},
        {key: "files", label: "文件数", children: formatInt(detail.files.length)},
        {key: "train", label: "可训练 / 训练授权", children: `${boolText(detail.trainable)} / 否（本页不授予）`},
        {key: "link", label: "可刷新深链", children: <Typography.Text code style={{wordBreak: "break-all"}} data-testid="datasets-deep-link">{href}</Typography.Text>},
      ]}/>
      {detail.badRows.length > 0 && <div style={{marginTop: 8}} data-testid="datasets-detail-bad-rows">
        <Typography.Text type="danger">坏行 {detail.badRows.length} 条（原始行号保留）：</Typography.Text>
        <ul style={{margin: "4px 0 0", paddingLeft: 18, maxHeight: 160, overflow: "auto"}}>{detail.badRows.map(row =>
          <li key={`${row.fileId}:${row.lineNumber}`}>{row.path} 第 {row.lineNumber} 行{row.reason ? `：${row.reason}` : ""}</li>)}</ul>
      </div>}
    </Card>

    <Card size="small" title="文件（按 ID 分页预览，不按路径）" data-testid="datasets-files">
      {detail.files.length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该版本无文件引用"/> :
        <div style={{width: "100%", minWidth: 0, overflow: "hidden"}}><Table size="small" rowKey="fileId" pagination={false} dataSource={detail.files} scroll={{x: 640}} data-testid="datasets-files-table"
          rowClassName={(file: DatasetRevision["files"][number]) => file.fileId === query.fileId ? "datasets-file-selected" : ""}
          columns={[
            {title: "文件", dataIndex: "name", render: (v: string) => <Typography.Text style={{wordBreak: "break-all"}}>{v}</Typography.Text>},
            {title: "格式", dataIndex: "format"},
            {title: "字节", dataIndex: "bytes", render: (v: number) => formatBytes(v)},
            {title: "行数", dataIndex: "rowCount", render: (v: number) => formatInt(v)},
            {title: "有效", dataIndex: "validRows", render: (v: number) => formatInt(v)},
            {title: "坏行", dataIndex: "badRowCount", render: (v: number) => <Typography.Text type={v ? "danger" : undefined}>{formatInt(v)}</Typography.Text>},
            {title: "SHA-256", dataIndex: "sha256", render: (v: string) => <Typography.Text code>{shortDigest(v)}</Typography.Text>},
            {title: "分片", dataIndex: "shardIndex", render: (v: number) => formatInt(v)},
            {title: "操作", key: "open", render: (_: unknown, file: DatasetRevision["files"][number]) =>
              <Button size="small" type={file.fileId === query.fileId ? "primary" : "default"} disabled={!file.previewable} data-testid={`datasets-preview-file-${file.fileId}`}
                onClick={() => onNavigate(datasetDetailHash({projectId, id: detail.id, revision: detail.revision, fileId: file.fileId}))}>
                {file.previewable ? (file.fileId === query.fileId ? "预览中" : "分页预览") : "不可预览"}</Button>},
          ]}/></div>}
    </Card>

    {query.fileId && <Card size="small" title={`文件分页预览 · ${page?.file.name ?? detail.files.find(file => file.fileId === query.fileId)?.name ?? query.fileId} · 固定 r${detail.revision}`}
      data-testid="datasets-file-preview" extra={pager && <Space wrap>
        <Button size="small" data-testid="datasets-pager-prev" disabled={pageLoading || pager.prevOffset === null} onClick={() => pager.prevOffset !== null && void loadOffset(pager.prevOffset)}>上一页</Button>
        <Button size="small" data-testid="datasets-pager-next" disabled={pageLoading || pager.nextOffset === null} onClick={() => pager.nextOffset !== null && void loadOffset(pager.nextOffset)}>下一页</Button>
      </Space>}>
      {pageLoading ? <div role="status" className="loading" data-testid="datasets-file-loading"><Spin size="small"/> 正在读取文件分页…</div>
        : pageError ? <Alert type="error" showIcon message={pageError.notFound ? "该文件不属于此版本（或已被移除）；未以其他版本顶替" : "文件分页读取失败"} description={pageError.message}
            action={<Button size="small" onClick={() => void loadOffset(offset)}>重试</Button>}/>
        : page ? <FileRowsTable page={page}/>
        : null}
    </Card>}

    <FieldsSection fields={detail.fields} distribution={detail.distribution}/>
    <DistributionSection distribution={detail.distribution}/>
    <ProvenanceSection rev={detail}/>
    <VersionsSection detail={detail} onOpen={revision => onNavigate(datasetDetailHash({
      projectId, id: detail.id, revision,
      // File ids belong to one revision; carry the open file only when staying on it.
      fileId: revision === detail.revision ? query.fileId ?? null : null,
    }))}/>
    <HistorySection detail={detail}/>
    <Typography.Paragraph type="secondary" data-testid="datasets-boundary-note">
      预览与详情恒为 training_authorized=false、download_authorized=false；训练准入需由 03C 服务端凭据校验另行完成，本页不发起。
    </Typography.Paragraph>
  </Space>;
}

// ---------------------------------------------------------------------------
// Page (route resolution)
// ---------------------------------------------------------------------------

export function DatasetsPage({projectId, hashRoute, client, onNavigate = defaultNavigate}: DatasetsPageProps) {
  const resolved = useMemo(() => resolveDatasetRoute(projectId, hashRoute), [projectId, hashRoute]);
  const http = useMemo(() => client ?? createDatasetHttpClient(), [client]);
  if (!resolved.ok) {
    return <Space direction="vertical" className="page-stack" data-testid="datasets-route-error">
      <Alert type="error" showIcon message="数据集深链无法展示" description={resolved.error}/>
      <Button onClick={() => onNavigate(datasetListHash(projectId))}>返回当前项目的数据集列表</Button>
    </Space>;
  }
  if (resolved.view === "detail") {
    return <DatasetDetailPanel projectId={projectId} query={resolved.query} client={http} onNavigate={onNavigate}/>;
  }
  return <DatasetListPanel projectId={projectId} client={http} onNavigate={onNavigate}/>;
}
