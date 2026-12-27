/**
 * R6 08B formal models UI component (standalone mount; no shared entry edits).
 *
 * Mount instructions and coordinator wiring snippet: see ./CANDIDATE_MOUNT.md.
 * Uses the real create_candidate_router HTTP endpoints via CandidateModelsClient.
 * Trial, manual adoption and export are three separate cards with separate
 * confirmation state, buttons, CAS tokens and result receipts. Failure alerts
 * always show the measured error vs predeclared threshold and base_unchanged.
 */
import {useEffect, useMemo, useRef, useState} from "react";
import {
  Alert, Button, Card, Checkbox, Descriptions, Empty, Input, InputNumber, Radio, Select, Space, Spin, Tag, Typography,
} from "antd";
import type {ModelRef} from "./types.ts";
import {createCandidateModelsHttpClient, CandidateApiError} from "./candidateClient.ts";
import {
  canExportCandidate,
  canManualAdopt,
  canRunTrial,
  failureViewFromReceipt,
  formatBytesSafe,
  formatMetric,
  metricNum,
  precisionLabel,
  shortHex,
  unsupportedPrecisionsSummary,
} from "./candidateModel.ts";
import type {
  CandidateDetail,
  CandidateFailureView,
  CandidateModelsClient,
  CandidateOverview,
  CandidateOverviewItem,
  CandidatePrecision,
  CandidatePreflightReport,
  CandidateTransformKind,
  CandidateTransformRequest,
} from "./candidateTypes.ts";
import {LineageView, ModelCardView} from "./ModelDetail.tsx";

export interface CandidateFormSeed {
  name?: string;
  adapterPath?: string;
  adapterRef?: ModelRef | null;
  parentRef?: ModelRef | null;
  sourceRef?: ModelRef | null;
  kind?: CandidateTransformKind;
  precisions?: string[];
  mergeScale?: number;
  strictQ4?: boolean;
}

export interface CandidateModelsPanelProps {
  projectId: string;
  client?: CandidateModelsClient;
  initialForm?: CandidateFormSeed;
  initialModelId?: string | null;
  initialRevision?: number | null;
  initialDigest?: string | null;
  initialSlot?: string;
  onOpenModelRevision?: (ref: ModelRef) => void;
  testId?: string;
}

export function makeCandidateRequestKey(): string {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  } catch { /* fallback below */ }
  return "rk-" + Math.random().toString(36).slice(2, 12) + "-" + String(Date.now());
}

export function buildCandidateTransformRequest(input: {
  projectId: string;
  name: string;
  transformKind: CandidateTransformKind;
  adapterSourceMode: "path" | "ref";
  adapterPath: string;
  adapterRefId: string;
  parentId: string;
  sourceId: string;
  precisions: string[];
  quantPrecision: "Q8" | "Q4";
  mergeScale: number;
  strictQ4: boolean;
  requestKey: string;
  knownRefs?: Array<ModelRef | null>;
}): CandidateTransformRequest {
  const findRef = (id: string): ModelRef | null => {
    const t = id.trim();
    if (!t) return null;
    for (const r of input.knownRefs || []) {
      if (r && r.id === t) return r;
    }
    return null;
  };
  const projectId = input.projectId;
  let candidate: Record<string, unknown>;
  if (input.transformKind === "QUANTIZE") {
    const src = findRef(input.sourceId) || (input.sourceId.trim() ? {project_id: projectId, kind: "model" as const, id: input.sourceId.trim(), revision: null, digest: null} : null);
    candidate = {project_id: projectId, name: input.name.trim(), ...(src ? {source_ref: src} : {})};
  } else {
    candidate = {project_id: projectId, name: input.name.trim()};
    if (input.adapterSourceMode === "ref") {
      const ar = findRef(input.adapterRefId) || (input.adapterRefId.trim()
        ? {project_id: projectId, kind: "model" as const, id: input.adapterRefId.trim(), revision: null, digest: null} : null);
      if (ar) candidate.adapter_ref = ar;
    } else {
      candidate.adapter_path = input.adapterPath.trim();
    }
    const pref = findRef(input.parentId) || (input.parentId.trim()
      ? {project_id: projectId, kind: "model" as const, id: input.parentId.trim(), revision: null, digest: null} : null);
    if (pref) candidate.parent_ref = pref;
  }

  let transform: Record<string, unknown>;
  if (input.transformKind === "MERGE") {
    transform = {
      kind: "MERGE",
      precisions: input.precisions.filter(p => p === "FP16" || p === "Q8" || p === "Q4"),
      merge_scale_multiplier: input.mergeScale,
      ...(input.strictQ4 ? {thresholds: {Q4: {mean_abs_error: 0}}} : {}),
    };
  } else if (input.transformKind === "QUANTIZE") {
    transform = {kind: "QUANTIZE", precision: input.quantPrecision};
  } else {
    transform = {kind: "REGISTER_ADAPTER"};
  }
  return {
    candidate, transform,
    ...(input.requestKey.trim() ? {request_key: input.requestKey.trim()} : {}),
  };
}

// ---------------------------------------------------------------------------
// Pure presentational subcomponents (testable offline with real Python JSON).
// ---------------------------------------------------------------------------

export function CandidateFailureAlert({failure, testId = "candidate-failure-alert"}: {failure: CandidateFailureView; testId?: string}) {
  return (
    <Alert
      type="error" showIcon data-testid={testId}
      message={`变换未通过并已拒绝提交：${failure.code}`}
      description={
        <Space direction="vertical" size={4} style={{display: "flex", maxWidth: "100%"}}>
          <div><span>错误码：</span><Typography.Text strong data-testid="failure-code">{failure.code}</Typography.Text></div>
          <div><span>失败阶段：</span><span data-testid="failure-stage">{failure.stage ?? "输入/登记前校验"}</span></div>
          <div style={{wordBreak: "break-word"}}>{failure.message}</div>
          {failure.metricLines.length > 0 && (
            <div data-testid="failure-metrics">{failure.metricLines.join("；")}</div>
          )}
          <Space wrap size={6}>
            <Tag color={failure.baseUnchanged === false ? "red" : "green"} data-testid="failure-base-unchanged">
              基座未变 base_unchanged={String(failure.baseUnchanged)}
            </Tag>
            <Tag data-testid="failure-published-count">本次发布 ModelRevision 行数={String(failure.publishedCount ?? 0)}</Tag>
          </Space>
          <div style={{fontSize: 12, wordBreak: "break-all"}}>
            失败回执 receipt_digest：<span data-testid="failure-receipt-digest">{failure.receiptDigest ?? "—"}</span>
          </div>
        </Space>
      }
    />
  );
}

export interface CandidateDetailSectionsProps {
  detail: CandidateDetail;
  slot: string;
  onSlotChange: (s: string) => void;
  trialPrompt: string;
  onTrialPromptChange: (s: string) => void;
  trialMode: "new_process" | "in_process";
  onTrialModeChange: (m: "new_process" | "in_process") => void;
  adoptConfirmed: boolean;
  onAdoptConfirmedChange: (b: boolean) => void;
  exportConfirmed: boolean;
  onExportConfirmedChange: (b: boolean) => void;
  adoptNote: string;
  onAdoptNoteChange: (s: string) => void;
  onTrial?: () => void;
  onAdopt?: (decision: "ADOPT" | "REVOKE") => void;
  onExport?: () => void;
  onOpenRef?: (ref: ModelRef) => void;
  busy?: boolean;
}

export function CandidateDetailSections(props: CandidateDetailSectionsProps) {
  const {detail, busy = false} = props;
  const m = detail.metrics;
  const isQ4 = detail.derivation.precision === "Q4" || detail.model_revision.precision === "Q4";
  const isQ8 = detail.derivation.precision === "Q8" || detail.model_revision.precision === "Q8";
  const prec = detail.derivation.precision ?? detail.model_revision.precision ?? null;

  const trialDecision = canRunTrial(detail);
  const adoptDecision = canManualAdopt(detail, props.adoptConfirmed);
  const exportDecision = canExportCandidate(detail, props.exportConfirmed);
  const adoptedDigest = detail.adoption.adopted_ref?.digest ?? "NONE";

  const nodeByDigest = new Map<string, Record<string, unknown>>();
  for (const n of detail.lineage.nodes) {
    const r = n.ref as ModelRef | null | undefined;
    if (r?.digest) nodeByDigest.set(r.digest, n);
  }
  const transformForChild = (c: ModelRef): string | null => {
    const e = detail.lineage.edges.find(x => x.child_ref.digest === c.digest);
    return e?.transform ?? null;
  };

  return (
    <Card
      size="small" title={`选中候选版本 · ${detail.model_detail.card.model_id}`}
      data-testid="candidate-detail" style={{maxWidth: "100%"}}
      extra={<Tag color={detail.lineage.complete ? "green" : "orange"} data-testid="candidate-lineage-complete">{detail.lineage.complete ? "父链闭合" : "父链未闭合"}</Tag>}
    >
      <Space direction="vertical" size="middle" style={{display: "flex", maxWidth: "100%"}}>
        <Descriptions size="small" column={{xs: 1, sm: 2, md: 3}} items={[
          {key: "aid", label: "实体 ID", children: <span data-testid="candidate-detail-id">{detail.ref.id}</span>},
          {key: "rev", label: "revision", children: String(detail.ref.revision)},
          {key: "kind", label: "类型 / 精度", children: <span data-testid="candidate-detail-precision">{precisionLabel(detail.model_detail.card.artifact_kind, prec, detail.model_revision.bits)}</span>},
          {key: "dg", label: "ModelRevision digest", children: <Typography.Text code style={{fontSize: 11, wordBreak: "break-all"}} data-testid="candidate-detail-digest">{detail.ref.digest}</Typography.Text>},
          {key: "art", label: "artifact_digest", children: <Typography.Text code style={{fontSize: 11, wordBreak: "break-all"}}>{String(detail.model_revision.artifact_digest ?? detail.lineage.root_ref.digest)}</Typography.Text>},
          {key: "bits", label: "量化位宽 bits", children: <span data-testid="candidate-detail-bits">{detail.model_detail.card.quantization.bits ?? detail.model_revision.bits ?? "—"}</span>},
          {key: "vf", label: "字节校验", children: `${detail.model_detail.card.verification.state} (bytes_verified=${String(detail.model_detail.card.bytes_verified)})`},
          {key: "ev", label: "质量状态", children: `${detail.model_detail.evaluation.items[0]?.quality_status ?? "UNEVALUATED"}（quality_qualified=false）`},
          {key: "pt", label: "产出变换", children: detail.derivation.producing_transform ?? "—"},
        ]}/>

        <Card size="small" type="inner" title="重载再测实测误差（相对 FP32 参照，工程冒烟非质量认证）" data-testid="candidate-metrics-card">
          <Descriptions size="small" column={{xs: 1, sm: 2, md: 3}} items={[
            {key: "mae", label: "mean_abs_error", children: <span data-testid="metric-mean_abs_error">{formatMetric(metricNum(m, "mean_abs_error"))}</span>},
            {key: "max", label: "max_abs_error", children: <span data-testid="metric-max_abs_error">{formatMetric(metricNum(m, "max_abs_error"))}</span>},
            {key: "cos", label: "cosine_similarity", children: <span data-testid="metric-cosine_similarity">{formatMetric(metricNum(m, "cosine_similarity"))}</span>},
            {key: "tok", label: "top1 token_agreement", children: <span data-testid="metric-token_agreement">{formatMetric(metricNum(m, "token_agreement"))}</span>},
            {key: "nll", label: "prompt NLL", children: <span data-testid="metric-nll">{formatMetric(metricNum(m, "nll"))}</span>},
            {key: "nllinc", label: "nll_increase", children: <span data-testid="metric-nll_increase">{formatMetric(metricNum(m, "nll_increase"))}</span>},
            {key: "rl", label: "两次独立重载最大偏差", children: <span data-testid="metric-reload_max_abs_error">{formatMetric(metricNum(m, "reload_max_abs_error"))}</span>},
            {key: "fb", label: "产物目录字节", children: formatBytesSafe(detail.model_revision.total_bytes ?? metricNum(m, "file_bytes"))},
          ]}/>
          {isQ4 && (
            <Descriptions size="small" column={{xs: 1, sm: 2, md: 3}} style={{marginTop: 8}} items={[
              {key: "qc", label: "Q4_0 张量数", children: <span data-testid="metric-q4_tensor_count">{String(metricNum(m, "q4_tensor_count") ?? "—")}</span>},
              {key: "qb", label: "Q4 有效位宽 bits/weight", children: <span data-testid="metric-q4_bits_per_weight">{formatMetric(metricNum(m, "q4_effective_bits_per_weight"))}</span>},
              {key: "qp", label: "packed 字节 sha256 校验", children: <span data-testid="metric-packed_bytes_verified">{String(m.packed_bytes_verified === true)}</span>},
              {key: "lk", label: "llama.cpp 原生 Q4 内核", children: <span data-testid="metric-llama_runtime">{String(m.llama_cpp_runtime ?? "NOT_RUN")}</span>},
              {key: "nk", label: "原生 Q4 整数矩阵乘执行", children: <span data-testid="metric-native_q4_kernel">{String(m.native_q4_kernel_executed === true)}</span>},
            ]}/>
          )}
          {isQ8 && (
            <div style={{marginTop: 6}}>
              <Tag>原生 INT8 Linear 模块数: <span data-testid="metric-quantized_modules">{String(metricNum(m, "quantized_modules") ?? "—")}</span></Tag>
              <Tag>INT8 载荷字节: {formatBytesSafe(metricNum(m, "int8_payload_bytes"))}</Tag>
            </div>
          )}
        </Card>

        <Card size="small" type="inner" title="派生血缘 Lineage（当前候选 → 直接父项 → 基座，无环 DAG）" data-testid="candidate-lineage">
          <ol data-testid="candidate-lineage-chain" style={{paddingLeft: 22, margin: 0}}>
            {detail.lineage.chain.map((c, idx) => {
              const node = nodeByDigest.get(c.digest || "");
              const label = typeof node?.model_id === "string" ? node.model_id : c.id;
              const tr = transformForChild(c);
              return (
                <li key={`${c.id}-${c.revision}-${idx}`} data-testid="candidate-lineage-item" data-ref-id={c.id} style={{marginBottom: 6}}>
                  <Space wrap size={4}>
                    <Typography.Text strong>{label}</Typography.Text>
                    <Tag>{String(node?.artifact_kind ?? "")}</Tag>
                    <Typography.Text type="secondary">r{c.revision} · {shortHex(c.digest, 10)}</Typography.Text>
                    {idx === detail.lineage.chain.length - 1 && <Tag color="blue">基座</Tag>}
                    {idx < detail.lineage.chain.length - 1 && (
                      <>
                        <Typography.Text type="secondary">← 变换 {tr ?? "parent_ref"}</Typography.Text>
                        {props.onOpenRef && <Button size="small" type="link" onClick={() => props.onOpenRef!(c)}>查看</Button>}
                      </>
                    )}
                  </Space>
                </li>
              );
            })}
          </ol>
          <div style={{marginTop: 8, fontSize: 12, wordBreak: "break-all"}}>lineage_digest: {detail.lineage.lineage_digest}</div>

          <details style={{marginTop: 8}}>
            <summary>02B 模型 Card / 层精度 / 量化头部详情（复用正式组件）</summary>
            <div style={{maxWidth: "100%", overflowX: "auto", marginTop: 6}}><ModelCardView card={detail.model_detail.card}/></div>
          </details>
          <details style={{marginTop: 6}}>
            <summary>02B 血缘节点 / 边表 / 拒绝与环检查（复用正式组件）</summary>
            <div style={{maxWidth: "100%", overflowX: "auto", marginTop: 6}}>
              <LineageView lineage={detail.model_detail.lineage} onOpenModel={props.onOpenRef}/>
            </div>
          </details>
        </Card>

        {/* 1. Trial — strictly separated from adoption and export */}
        <Card size="small" type="inner" title="① 试用重载再测（只读推理，不改变采纳或导出）" data-testid="candidate-trial-section">
          <Space direction="vertical" size={8} style={{display: "flex", maxWidth: "100%"}}>
            <Space wrap size={8}>
              <Tag color={detail.model_detail.trial.state === "VERIFIED_RECEIPT" ? "green" : "default"} data-testid="candidate-trial-state">
                {detail.model_detail.trial.state}
              </Tag>
              <span>已验证试用回执数：<span data-testid="candidate-trial-count">{detail.model_detail.trial.receipts.length}</span></span>
              <span>最近重载最大误差：<span data-testid="candidate-last-trial-reload-max">{formatMetric(metricNum(detail.model_detail.trial.receipts[0]?.receipt as Record<string, unknown> | undefined, "reload_max_abs_error"))}</span></span>
            </Space>
            <Input
              aria-label="试用提示词" data-testid="candidate-trial-prompt" value={props.trialPrompt}
              onChange={e => props.onTrialPromptChange(e.target.value)} maxLength={512}
            />
            <Radio.Group
              data-testid="candidate-trial-mode-group" value={props.trialMode}
              onChange={e => props.onTrialModeChange(e.target.value as "new_process" | "in_process")}
              options={[{label: "独立子进程重载", value: "new_process"}, {label: "当前进程重载", value: "in_process"}]}
            />
            <Space wrap>
              <Button
                type="primary" data-testid="candidate-trial-btn" loading={busy}
                disabled={!trialDecision.enabled || busy} onClick={() => props.onTrial?.()}
              >运行试用重载再测</Button>
              <Typography.Text type="secondary" style={{fontSize: 12}}>{trialDecision.reason}；试用结果不写入采纳或导出。</Typography.Text>
            </Space>
          </Space>
        </Card>

        {/* 2. Manual adoption — human choice only, CAS-bound */}
        <Card size="small" type="inner" title="② 手工采纳（显式人工决定，不替换基座、不自动导出）" data-testid="candidate-adopt-section">
          <Space direction="vertical" size={8} style={{display: "flex", maxWidth: "100%"}}>
            <Space wrap size={8}>
              <span>当前槽位已采纳 digest：</span>
              <Typography.Text code style={{fontSize: 12, wordBreak: "break-all"}} data-testid="candidate-adopted-digest">{adoptedDigest}</Typography.Text>
            </Space>
            <div style={{fontSize: 12}}>
              adoption_seq=<span data-testid="candidate-adoption-seq">{detail.adoption.adoption_seq}</span>；
              本版本被采纳槽位：<span data-testid="candidate-adopted-slots">{detail.adopted_in_any_slot.join(", ") || "无"}</span>；
              历史决定条数={detail.adoption.history.length}
            </div>
            <Input
              aria-label="采纳槽位" data-testid="candidate-adopt-slot" value={props.slot}
              onChange={e => props.onSlotChange(e.target.value)} maxLength={64}
            />
            <Checkbox
              data-testid="candidate-adopt-confirm" checked={props.adoptConfirmed}
              onChange={e => props.onAdoptConfirmedChange(e.target.checked)}
            >我确认手工选择此确切 revision/digest（人工决定，非自动选优）</Checkbox>
            <Input
              aria-label="采纳备注" data-testid="candidate-adopt-note" placeholder="备注（可选，<=500 字）"
              value={props.adoptNote} onChange={e => props.onAdoptNoteChange(e.target.value)} maxLength={500}
            />
            <Space wrap>
              <Button
                type="primary" data-testid="candidate-adopt-btn" loading={busy}
                disabled={!adoptDecision.enabled || busy} onClick={() => props.onAdopt?.("ADOPT")}
              >手工采纳 ADOPT</Button>
              <Button
                data-testid="candidate-revoke-btn" disabled={!adoptDecision.enabled || busy || !detail.adoption.adopted_ref}
                onClick={() => props.onAdopt?.("REVOKE")}
              >撤回槽位采纳 REVOKE</Button>
            </Space>
            <Typography.Text type="secondary" style={{fontSize: 12}} data-testid="candidate-adopt-reason">{adoptDecision.reason}。mobile_usable=false，采纳不构成质量、手机或 V100 资格。</Typography.Text>
          </Space>
        </Card>

        {/* 3. Export — verified bytes only, independent of adoption */}
        <Card size="small" type="inner" title="③ 导出（不可变副本 + 受控下载，独立于试用与采纳）" data-testid="candidate-export-section">
          <Space direction="vertical" size={8} style={{display: "flex", maxWidth: "100%"}}>
            <div>已登记导出数：<span data-testid="candidate-export-count">{detail.exports.length}</span></div>
            <Checkbox
              data-testid="candidate-export-confirm" checked={props.exportConfirmed}
              onChange={e => props.onExportConfirmedChange(e.target.checked)}
            >确认导出当前已验证字节到新不可变目录（不改变采纳指针）</Checkbox>
            <Space wrap>
              <Button
                data-testid="candidate-export-btn" loading={busy}
                disabled={!exportDecision.enabled || busy} onClick={() => props.onExport?.()}
              >导出已验证产物</Button>
              <Typography.Text type="secondary" style={{fontSize: 12}} data-testid="candidate-export-reason">{exportDecision.reason}</Typography.Text>
            </Space>
            <div data-testid="candidate-export-list" style={{maxWidth: "100%"}}>
              {detail.exports.length === 0 ? (
                <Typography.Text type="secondary" style={{fontSize: 12}}>尚无导出副本（导出不会随登记、试用或采纳自动生成）。</Typography.Text>
              ) : detail.exports.map(ex => (
                <Card size="small" key={ex.export_id} data-testid="candidate-export-item" style={{marginTop: 6}}>
                  <Space direction="vertical" size={2} style={{maxWidth: "100%"}}>
                    <Space wrap size={4}>
                      <Tag color={ex.export_verified ? "green" : "orange"}>{ex.export_verified ? "VERIFIED" : "UNVERIFIED"}</Tag>
                      <Tag>{ex.format}</Tag>
                      <span style={{fontSize: 12}}>{formatBytesSafe(ex.file_bytes)}</span>
                    </Space>
                    <Typography.Text code style={{fontSize: 11, wordBreak: "break-all"}}>{ex.artifact_digest}</Typography.Text>
                    {ex.download_href && (
                      <a href={ex.download_href} download data-testid="candidate-export-download">受控下载主权重文件（{ex.primary_file ?? ex.format}）</a>
                    )}
                  </Space>
                </Card>
              ))}
            </div>
          </Space>
        </Card>

        <Space wrap size={4}>
          <Tag color="blue">mobile_usable=false</Tag>
          <Tag color="blue">quality_qualified=false</Tag>
          <Tag color="blue">base_replaced=false</Tag>
          <Tag>native_q4_kernel=false / llama.cpp=NOT_RUN</Tag>
        </Space>
      </Space>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Stateful container: list, derive form, detail fetch, separated actions.
// ---------------------------------------------------------------------------

export function CandidateModelsPanel(props: CandidateModelsPanelProps) {
  const {projectId, client: clientProp, initialForm} = props;
  const client = useMemo(() => clientProp ?? createCandidateModelsHttpClient(), [clientProp]);
  const testId = props.testId ?? "candidate-models-panel";
  const initialSlot = props.initialSlot || "default";

  const [overview, setOverview] = useState<CandidateOverview | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(false);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const [selected, setSelected] = useState<{id: string; revision: number | null; digest: string | null} | null>(
    props.initialModelId ? {id: props.initialModelId, revision: props.initialRevision ?? null, digest: props.initialDigest ?? null} : null);
  const [detail, setDetail] = useState<CandidateDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  // Form state.
  const [name, setName] = useState(initialForm?.name ?? "");
  const [transformKind, setTransformKind] = useState<CandidateTransformKind>(initialForm?.kind ?? "MERGE");
  const [adapterSourceMode, setAdapterSourceMode] = useState<"path" | "ref">("path");
  const [adapterPath, setAdapterPath] = useState(initialForm?.adapterPath ?? "");
  const [adapterRefId, setAdapterRefId] = useState(initialForm?.adapterRef?.id ?? "");
  const [parentId, setParentId] = useState(initialForm?.parentRef?.id ?? "");
  const [sourceId, setSourceId] = useState(initialForm?.sourceRef?.id ?? "");
  const [precisions, setPrecisions] = useState<string[]>(initialForm?.precisions ?? ["FP16", "Q8", "Q4"]);
  const [quantPrecision, setQuantPrecision] = useState<"Q8" | "Q4">("Q8");
  const [mergeScale, setMergeScale] = useState<number>(initialForm?.mergeScale ?? 1);
  const [strictQ4, setStrictQ4] = useState<boolean>(initialForm?.strictQ4 ?? false);
  const [requestKey, setRequestKey] = useState<string>(() => makeCandidateRequestKey());
  // Auto-key mode: editing derivation form fields rotates request_key so a modified
  // retry never collides with an earlier failed run's key. Explicit request_key edits
  // switch to manual override until "新键" is clicked (enables deliberate conflict tests).
  const manualKeyOverrideRef = useRef(false);
  const [precisionPreflight, setPrecisionPreflight] = useState<CandidatePreflightReport | null>(null);
  function editFormField<T>(setter: (v: T) => void, value: T) {
    setter(value);
    setPrecisionPreflight(null);
    if (!manualKeyOverrideRef.current) setRequestKey(makeCandidateRequestKey());
  }
  const [filter, setFilter] = useState("");

  // Detail action state — separate flags per lifecycle action on purpose.
  const [slot, setSlot] = useState(initialSlot);
  const [trialPrompt, setTrialPrompt] = useState("hello world");
  const [trialMode, setTrialMode] = useState<"new_process" | "in_process">("new_process");
  const [adoptConfirmed, setAdoptConfirmed] = useState(false);
  const [exportConfirmed, setExportConfirmed] = useState(false);
  const [adoptNote, setAdoptNote] = useState("");

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const inFlightRef = useRef(false);
  const mountedRef = useRef(true);
  const actionAbortRef = useRef<AbortController | null>(null);
  const detailSeqRef = useRef(0);
  const autoSelectedRef = useRef(false);

  const [lastFailure, setLastFailure] = useState<CandidateFailureView | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionErrorCode, setActionErrorCode] = useState<string | null>(null);
  const [notice, setNotice] = useState<{type: "success" | "info" | "warning"; text: string} | null>(null);
  const [lastTransformMeta, setLastTransformMeta] = useState<{replayed: boolean; published: number} | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      actionAbortRef.current?.abort();
    };
  }, []);

  // Overview list loading with abort cleanup.
  useEffect(() => {
    const ctrl = new AbortController();
    setOverviewLoading(true);
    setOverviewError(null);
    client.overview(projectId, {signal: ctrl.signal})
      .then(ov => {
        if (ctrl.signal.aborted) return;
        setOverview(ov);
        if (!autoSelectedRef.current && !selected) {
          autoSelectedRef.current = true;
          const first = ov.items.find(i => i.artifact_kind === "MERGED") || ov.items[0];
          if (first) setSelected({id: first.id, revision: first.revision, digest: first.digest});
        }
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setOverviewError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setOverviewLoading(false);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, projectId, reloadTick]);

  // Detail loading with abort + sequence guard against out-of-order responses.
  useEffect(() => {
    if (!selected) {
      setDetail(null);
      setDetailError(null);
      return;
    }
    const ctrl = new AbortController();
    const seq = ++detailSeqRef.current;
    setDetailLoading(true);
    setDetailError(null);
    client.detail(projectId, {
      id: selected.id, revision: selected.revision, digest: selected.digest, slot,
    }, {signal: ctrl.signal})
      .then(d => {
        if (ctrl.signal.aborted || seq !== detailSeqRef.current) return;
        setDetail(d);
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted || seq !== detailSeqRef.current) return;
        setDetailError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted && seq === detailSeqRef.current) setDetailLoading(false);
      });
    return () => ctrl.abort();
  }, [client, projectId, selected, slot, reloadTick]);

  function refreshAll() {
    setReloadTick(t => t + 1);
  }

  function openRef(ref: ModelRef) {
    setSelected({id: ref.id, revision: ref.revision, digest: ref.digest});
  }

  function selectItem(it: CandidateOverviewItem) {
    setSelected({id: it.id, revision: it.revision, digest: it.digest});
  }

  const knownRefs = useMemo(() => {
    const out: Array<ModelRef | null> = [];
    const seen = new Set<string>();
    for (const it of overview?.items || []) {
      for (const r of [it.ref, it.parent_ref, it.base_ref]) {
        if (!r) continue;
        const k = `${r.id}@${r.revision ?? ""}:${r.digest ?? ""}`;
        if (!seen.has(k)) {
          seen.add(k);
          out.push(r);
        }
      }
    }
    if (initialForm?.parentRef) out.push(initialForm.parentRef);
    if (initialForm?.sourceRef) out.push(initialForm.sourceRef);
    return out;
  }, [overview, initialForm]);

  const knownBaseRefs = useMemo(() => {
    const map = new Map<string, ModelRef>();
    for (const it of overview?.items || []) {
      if (it.base_ref) map.set(`${it.base_ref.id}@${it.base_ref.revision ?? 0}`, it.base_ref);
    }
    if (initialForm?.parentRef) map.set(`${initialForm.parentRef.id}@${initialForm.parentRef.revision ?? 0}`, initialForm.parentRef);
    return Array.from(map.values());
  }, [overview, initialForm]);

  const knownAdapters = useMemo(
    () => (overview?.items || []).filter(i => i.artifact_kind === "ADAPTER"),
    [overview],
  );
  const knownSources = useMemo(
    () => (overview?.items || []).filter(i => i.artifact_kind !== "ADAPTER" && i.artifact_kind !== "QUANTIZED"),
    [overview],
  );

  async function runBusy(label: string, task: (signal: AbortSignal) => Promise<void>) {
    if (inFlightRef.current) return; // double-click / concurrent submit guard
    inFlightRef.current = true;
    actionAbortRef.current?.abort();
    const ctrl = new AbortController();
    actionAbortRef.current = ctrl;
    setBusyAction(label);
    setActionError(null);
    setActionErrorCode(null);
    try {
      await task(ctrl.signal);
    } catch (e: unknown) {
      if (ctrl.signal.aborted || !mountedRef.current) return;
      if (e instanceof CandidateApiError) {
        setActionError(e.message);
        setActionErrorCode(e.code);
      } else {
        setActionError(e instanceof Error ? e.message : String(e));
        setActionErrorCode("CLIENT_ERROR");
      }
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current && !ctrl.signal.aborted) setBusyAction(null);
    }
  }

  async function submitTransform() {
    if (inFlightRef.current) return;
    setLastFailure(null);
    setNotice(null);
    const body = buildCandidateTransformRequest({
      projectId, name, transformKind, adapterSourceMode, adapterPath, adapterRefId,
      parentId, sourceId, precisions, quantPrecision, mergeScale, strictQ4, requestKey, knownRefs,
    });
    await runBusy("transform", async signal => {
      try {
        const res = await client.transform(projectId, body, {signal});
        if (signal.aborted) return;
        setLastTransformMeta({replayed: res.replayed, published: Number(res.receipt.model_revisions_published ?? 0)});
        const ps = res.receipt.precision_selection as {omitted_unsupported?: Record<string, unknown>} | undefined;
        const omitted = ps && ps.omitted_unsupported ? Object.keys(ps.omitted_unsupported) : [];
        const baseNotice = res.replayed
          ? `幂等重放：request_key=${body.request_key ?? "—"} 返回已存在版本，未新增行（replayed=true）。`
          : `变换成功：原子发布 ${res.receipt.model_revisions_published ?? 0} 个不可变 ModelRevision；基座未变、未自动采纳。`;
        setNotice(omitted.length && !res.replayed
          ? {type: "info", text: baseNotice + ` 默认精度按服务端支持列表解析为 [${(res.receipt.precisions_effective as string[] | undefined)?.join(", ") ?? ""}]，显式排除不支持项：${omitted.join(", ")}（原因见 precision_selection.omitted_unsupported，未静默降级）。`}
          : {type: res.replayed ? "info" : "success", text: baseNotice});
        setReloadTick(t => t + 1);
        setSelected({id: res.revision.id, revision: res.revision.revision, digest: res.revision.digest});
      } catch (e: unknown) {
        if (signal.aborted) return;
        if (e instanceof CandidateApiError) {
          setLastFailure(failureViewFromReceipt(e.receipt || {error_code: e.code, message: e.message, details: e.details}, e.code, e.message));
          setLastTransformMeta({replayed: e.replayed, published: 0});
          setReloadTick(t => t + 1);
        } else {
          setLastFailure(failureViewFromReceipt(null, "CLIENT_ERROR", e instanceof Error ? e.message : String(e)));
        }
        throw e;
      }
    });
  }

  async function runPreflightAction() {
    if (inFlightRef.current) return;
    setActionError(null);
    setActionErrorCode(null);
    const body = buildCandidateTransformRequest({
      projectId, name, transformKind, adapterSourceMode, adapterPath, adapterRefId,
      parentId, sourceId, precisions, quantPrecision, mergeScale, strictQ4, requestKey, knownRefs,
    });
    await runBusy("preflight", async signal => {
      const res = await client.preflight(projectId, {candidate: body.candidate, transform: body.transform}, {signal});
      if (!signal.aborted) setPrecisionPreflight(res);
    });
  }

  const busy = busyAction !== null;

  async function runTrialAction() {
    if (!detail) return;
    await runBusy("trial", async signal => {
      await client.trial(projectId, detail.ref.id, {
        revision: detail.ref.revision, expected_digest: detail.ref.digest,
        prompt: trialPrompt, mode: trialMode,
      }, {signal});
      if (signal.aborted) return;
      setNotice({type: "info", text: "试用重载完成：只追加只读前向回执，未改变采纳指针，未生成导出。"});
      setReloadTick(t => t + 1);
    });
  }

  async function runAdoptAction(decision: "ADOPT" | "REVOKE") {
    if (!detail) return;
    const target = decision === "REVOKE" ? detail.adoption.adopted_ref : detail.ref;
    if (!target) return;
    await runBusy("adopt", async signal => {
      await client.adopt(projectId, target.id, {
        revision: target.revision, expected_digest: target.digest,
        slot: slot.trim() || "default", decision, confirmed: true,
        expected_adoption_seq: detail.adoption.adoption_seq, note: adoptNote.trim() || null,
      }, {signal});
      if (signal.aborted) return;
      setNotice({type: "success", text: decision === "ADOPT" ? "手工采纳决定已按 CAS 记录（仅追加决定账本，未导出、未替换基座）。" : "已按当前槽位 adopted_ref（非查看版本）绑定撤回采纳决定。"});
      setReloadTick(t => t + 1);
    });
  }

  async function runExportAction() {
    if (!detail) return;
    await runBusy("export", async signal => {
      await client.exportCandidate(projectId, detail.ref.id, {
        revision: detail.ref.revision, expected_digest: detail.ref.digest, confirmed: true,
      }, {signal});
      if (signal.aborted) return;
      setNotice({type: "success", text: "已导出并逐文件核验不可变副本；采纳指针保持不变。"});
      setReloadTick(t => t + 1);
    });
  }

  const filteredItems = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const items = overview?.items || [];
    if (!q) return items;
    return items.filter(it =>
      it.model_id.toLowerCase().includes(q) || it.id.toLowerCase().includes(q) ||
      String(it.precision || "").toLowerCase().includes(q) || String(it.artifact_kind || "").toLowerCase().includes(q));
  }, [overview, filter]);

  const recentRuns = overview?.recent_runs || [];
  const succCount = recentRuns.filter(r => r.status === "SUCCEEDED").length;
  const failCount = recentRuns.filter(r => r.status === "FAILED").length;

  return (
    <div data-testid={testId} style={{maxWidth: "100%", boxSizing: "border-box"}}>
      <Space direction="vertical" size="middle" style={{display: "flex", maxWidth: "100%"}}>
        <Card
          size="small" title="候选登记、合并与量化 · R6 08B"
          extra={<Button size="small" data-testid="candidate-refresh-btn" onClick={refreshAll} loading={overviewLoading}>刷新</Button>}
        >
          <Space direction="vertical" size={6} style={{display: "flex", maxWidth: "100%"}}>
            <Space wrap size={4}>
              <Tag color="blue">project={projectId}</Tag>
              <Tag>mobile_usable=false</Tag>
              <Tag>quality_qualified=false</Tag>
              <Tag>llama.cpp Q4 kernel=NOT_RUN</Tag>
            </Space>
            <Typography.Text type="secondary" style={{fontSize: 12}}>
              流程：登记 Adapter → 验证合并等价（FP32 基座+Adapter 对照）→ 派生 FP16 / Q8 / Q4 并各自独立重载再测 → 原子发布不可变 ModelRevision+Lineage。
              试用、手工采纳、导出三个动作严格分离；任何失败保留基座并记录失败回执，绝不自动顶替或覆盖原模型。
            </Typography.Text>
          </Space>
        </Card>

        {overviewError && (
          <Alert
            type="warning" showIcon data-testid="candidate-overview-error"
            message="候选列表读取失败（若正式路由尚未挂载，请先按 CANDIDATE_MOUNT.md 挂载 create_candidate_router）"
            description={overviewError}
            action={<Button size="small" data-testid="candidate-retry-btn" onClick={() => setReloadTick(t => t + 1)}>重试</Button>}
          />
        )}

        <div style={{display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 360px), 1fr))", gap: 12, maxWidth: "100%"}}>
          {/* Derive form card */}
          <Card size="small" title="登记候选 / 发起派生变换" data-testid="candidate-form-card" style={{maxWidth: "100%", minWidth: 0}}>
            <Space direction="vertical" size={8} style={{display: "flex", maxWidth: "100%"}}>
              <Typography.Text strong>变换类型</Typography.Text>
              <Radio.Group
                data-testid="candidate-form-kind" value={transformKind}
                onChange={e => editFormField(setTransformKind, e.target.value as CandidateTransformKind)}
                options={[
                  {label: "合并并派生 MERGE", value: "MERGE"},
                  {label: "仅登记 Adapter", value: "REGISTER_ADAPTER"},
                  {label: "单模型量化 QUANTIZE", value: "QUANTIZE"},
                ]}
              />

              <span>候选名称（项目内唯一，重名拒绝）</span>
              <Input
                aria-label="候选名称" data-testid="candidate-form-name" value={name}
                onChange={e => editFormField(setName, e.target.value)} placeholder="例如 zh-my-cand-a" maxLength={128}
              />

              {transformKind !== "QUANTIZE" ? (
                <>
                  <Radio.Group
                    value={adapterSourceMode} onChange={e => editFormField(setAdapterSourceMode, e.target.value as "path" | "ref")}
                    options={[{label: "本地 Adapter 目录", value: "path"}, {label: "已登记 Adapter ref", value: "ref"}]}
                  />
                  {adapterSourceMode === "path" ? (
                    <Input
                      aria-label="Adapter 目录路径" data-testid="candidate-form-adapter-path"
                      value={adapterPath} onChange={e => editFormField(setAdapterPath, e.target.value)} placeholder="含 adapter_config.json 与 adapter_model.safetensors"
                    />
                  ) : (
                    <>
                      <Input
                        aria-label="已登记 Adapter ID" data-testid="candidate-form-adapter-ref-id"
                        value={adapterRefId} onChange={e => editFormField(setAdapterRefId, e.target.value)} placeholder="选择或输入项目内 ADAPTER 实体 id"
                      />
                      {knownAdapters.length > 0 && (
                        <Space wrap size={4}>
                          {knownAdapters.map(a => (
                            <Button key={a.id} size="small" type="link" style={{paddingLeft: 0}} onClick={() => editFormField(setAdapterRefId, a.id)}>
                              选 {a.model_id}
                            </Button>
                          ))}
                        </Space>
                      )}
                    </>
                  )}
                  <span>父基模实体 ID（显式 parent_ref，缺父不顶替）</span>
                  <Input
                    aria-label="父基模实体 ID" data-testid="candidate-form-parent-id" value={parentId}
                    onChange={e => editFormField(setParentId, e.target.value)} placeholder="父基模在当前项目的实体 id"
                  />
                  {knownBaseRefs.length > 0 && (
                    <Space wrap size={4}>
                      <Typography.Text type="secondary" style={{fontSize: 12}}>已知基座：</Typography.Text>
                      {knownBaseRefs.map(b => (
                        <Tag
                          key={`${b.id}-${b.revision}`} color={parentId === b.id ? "blue" : "default"}
                          style={{cursor: "pointer"}} data-testid="known-base-tag" data-base-id={b.id}
                          onClick={() => editFormField(setParentId, b.id)}
                        >{b.id}@r{b.revision}</Tag>
                      ))}
                    </Space>
                  )}
                </>
              ) : (
                <>
                  <span>待量化源模型实体 ID（已登记 FP32/MERGED 等 safetensors 版本）</span>
                  <Input
                    aria-label="源模型实体 ID" data-testid="candidate-form-source-id" value={sourceId}
                    onChange={e => editFormField(setSourceId, e.target.value)}
                  />
                  {knownSources.length > 0 && (
                    <Space wrap size={4}>
                      {knownSources.map(s => (
                        <Button key={s.id} size="small" type="link" style={{paddingLeft: 0}} onClick={() => editFormField(setSourceId, s.id)}>
                          选 {s.model_id}
                        </Button>
                      ))}
                    </Space>
                  )}
                </>
              )}

              {transformKind === "MERGE" && (
                <>
                  <span>派生精度（FP32 合并母本 → FP16 / Q8 / Q4，均独立重载再测）</span>
                  <Checkbox.Group
                    data-testid="candidate-form-precisions" value={precisions}
                    onChange={vals => editFormField(setPrecisions, vals as string[])} options={["FP16", "Q8", "Q4"]}
                  />
                  <span>LoRA 合并缩放倍数（正常合并 = 1.0；修改它会真实改变合并权重并触发不等价门）</span>
                  <InputNumber
                    aria-label="合并缩放倍数" data-testid="candidate-form-merge-scale"
                    min={0.05} max={10} step={0.5} value={mergeScale}
                    onChange={v => editFormField(setMergeScale, typeof v === "number" && Number.isFinite(v) ? v : 1)}
                    style={{width: "100%"}}
                  />
                  <Checkbox
                    data-testid="candidate-form-strict-q4" checked={strictQ4}
                    onChange={e => editFormField(setStrictQ4, e.target.checked)}
                  >Q4 零均值误差硬阈值（工程负例测试：thresholds.Q4.mean_abs_error=0）</Checkbox>
                </>
              )}

              {transformKind === "QUANTIZE" && (
                <>
                  <span>量化精度</span>
                  <Select
                    value={quantPrecision} onChange={v => editFormField(setQuantPrecision, v as "Q8" | "Q4")}
                    options={[{label: "Q8 (动态 INT8)", value: "Q8"}, {label: "Q4 (GGUF Q4_0)", value: "Q4"}]}
                    style={{width: "100%"}}
                  />
                </>
              )}

              <span>request_key（同键同内容幂等重放；同键异内容 409）</span>
              <Space.Compact style={{width: "100%"}}>
                <Input
                  aria-label="request_key" data-testid="candidate-form-request-key" value={requestKey}
                  onChange={e => { manualKeyOverrideRef.current = true; setRequestKey(e.target.value); }}
                />
                <Button data-testid="candidate-new-request-key" onClick={() => { manualKeyOverrideRef.current = false; setRequestKey(makeCandidateRequestKey()); }}>新键</Button>
              </Space.Compact>

              {(transformKind === "MERGE" || transformKind === "QUANTIZE") && (
                <>
                  <Button
                    data-testid="candidate-preflight-precision-btn" disabled={busy}
                    loading={busyAction === "preflight"} onClick={() => { void runPreflightAction(); }}
                  >预检可选精度与支持列表（只读配置，不加载权重）</Button>
                  {precisionPreflight && (
                    <Alert
                      data-testid="precision-preflight-result" showIcon
                      type={precisionPreflight.ok ? "info" : "warning"}
                      message={precisionPreflight.ok ? "精度预检结果（服务端策略）" : `预检阻断：${precisionPreflight.error_code ?? "BLOCKED"}`}
                      description={
                        <Space direction="vertical" size={4} style={{display: "flex", maxWidth: "100%"}}>
                          <div>支持精度：<strong data-testid="preflight-supported-precisions">{precisionPreflight.supported_precisions.join(", ") || "—"}</strong></div>
                          <div>推荐默认：<strong data-testid="preflight-default-precisions">{precisionPreflight.recommended_default_precisions.join(", ") || "—"}</strong></div>
                          <div style={{fontSize: 12}}>不支持项：<span data-testid="preflight-unsupported-summary">{unsupportedPrecisionsSummary(precisionPreflight.unsupported_precisions)}</span></div>
                          {precisionPreflight.message && <div style={{fontSize: 12, wordBreak: "break-word"}}>{precisionPreflight.message}</div>}
                          {transformKind === "MERGE" && precisionPreflight.recommended_default_precisions.length > 0 && (
                            <Button
                              size="small" data-testid="preflight-apply-default-btn"
                              onClick={() => editFormField(setPrecisions, [...precisionPreflight.recommended_default_precisions])}
                            >采用推荐默认精度 ({precisionPreflight.recommended_default_precisions.join("+")})</Button>
                          )}
                        </Space>
                      }
                    />
                  )}
                </>
              )}
              <Button
                type="primary" block data-testid="candidate-submit-transform"
                disabled={busy || !name.trim() || precisions.length === 0 && transformKind === "MERGE"}
                loading={busyAction === "transform"} onClick={() => { void submitTransform(); }}
              >校验、派生、重载再测并原子登记</Button>
              <Typography.Text type="secondary" style={{fontSize: 12}}>
                登记候选不会自动手工采纳，也不会自动导出；失败时不写入任何可用 ModelRevision。
              </Typography.Text>
            </Space>
          </Card>

          {/* Candidate list card */}
          <Card
            size="small" title={`候选版本列表（${overview?.items.length ?? 0}）`}
            data-testid="candidate-list-card" style={{maxWidth: "100%", minWidth: 0}}
          >
            <Space direction="vertical" size={8} style={{display: "flex", maxWidth: "100%"}}>
              <Input
                aria-label="过滤候选" data-testid="candidate-filter" value={filter}
                onChange={e => setFilter(e.target.value)} placeholder="按名称 / 精度 / 类型过滤"
                allowClear
              />
              {overviewLoading && !overview ? <Spin data-testid="candidate-list-loading"/> : null}
              {!overviewLoading && overview && overview.items.length === 0 && (
                <Empty description="当前项目尚无 08B 候选版本；可先在左侧提交 Adapter 登记或合并派生" data-testid="candidate-empty-overview"/>
              )}
              {overview && overview.items.length > 0 && filteredItems.length === 0 && (
                <Empty description="没有匹配过滤条件的候选版本" data-testid="candidate-empty-filter"/>
              )}
              <div data-testid="candidate-list" style={{display: "flex", flexDirection: "column", gap: 8, maxWidth: "100%"}}>
                {filteredItems.map(it => (
                  <div
                    key={it.id} data-testid="candidate-item" data-item-id={it.id}
                    style={{
                      border: selected?.id === it.id ? "1px solid #1677ff" : "1px solid #f0f0f0",
                      borderRadius: 8, padding: 8, maxWidth: "100%", boxSizing: "border-box",
                    }}
                  >
                    <Space direction="vertical" size={4} style={{display: "flex", maxWidth: "100%"}}>
                      <Space wrap size={4}>
                        <Typography.Text strong style={{wordBreak: "break-all"}}>{it.model_id}</Typography.Text>
                        <Tag color="blue">{precisionLabel(it.artifact_kind, it.precision, it.bits)}</Tag>
                        <Tag>{it.artifact_kind}</Tag>
                      </Space>
                      <div style={{fontSize: 12, wordBreak: "break-all"}}>
                        r{it.revision} · {shortHex(it.digest, 14)} · {formatBytesSafe(it.file_bytes)}
                      </div>
                      <div>
                        <Button
                          size="small" type={selected?.id === it.id ? "primary" : "default"}
                          data-testid={`select-${it.id}`} onClick={() => selectItem(it)}
                        >{selected?.id === it.id ? "当前查看中" : "查看详情与操作"}</Button>
                      </div>
                    </Space>
                  </div>
                ))}
              </div>
            </Space>
          </Card>
        </div>

        {notice && <Alert type={notice.type} showIcon message={notice.text} closable onClose={() => setNotice(null)} data-testid="candidate-notice"/>}
        {lastTransformMeta && (
          <div style={{fontSize: 12}}>
            最近一次提交结果：<span data-testid="last-transform-replayed">{String(lastTransformMeta.replayed)}</span>
            （replayed）；发布行数 <span data-testid="last-transform-published">{lastTransformMeta.published}</span>
          </div>
        )}
        {lastFailure && <CandidateFailureAlert failure={lastFailure}/>}
        {actionError && (
          <Alert
            type="error" showIcon data-testid="candidate-action-error"
            message="操作被拒绝或失败（采纳/试用/导出互不回填成功状态）"
            description={
              <div>
                <div data-testid="action-error-code">{actionErrorCode}</div>
                <div style={{wordBreak: "break-word"}}>{actionError}</div>
              </div>
            }
          />
        )}

        {detailError && (
          <Alert
            type="error" showIcon data-testid="candidate-detail-error" message="候选详情读取失败" description={detailError}
            action={<Button size="small" onClick={() => setReloadTick(t => t + 1)}>重试</Button>}
          />
        )}
        {detailLoading && !detail && <Spin data-testid="candidate-detail-loading"/>}

        {detail && (
          <div style={{maxWidth: "100%"}}>
            <CandidateDetailSections
              detail={detail} slot={slot} onSlotChange={s => { setAdoptConfirmed(false); setSlot(s); }}
              trialPrompt={trialPrompt} onTrialPromptChange={setTrialPrompt}
              trialMode={trialMode} onTrialModeChange={setTrialMode}
              adoptConfirmed={adoptConfirmed} onAdoptConfirmedChange={setAdoptConfirmed}
              exportConfirmed={exportConfirmed} onExportConfirmedChange={setExportConfirmed}
              adoptNote={adoptNote} onAdoptNoteChange={setAdoptNote}
              onTrial={() => { void runTrialAction(); }}
              onAdopt={d => { void runAdoptAction(d); }}
              onExport={() => { void runExportAction(); }}
              onOpenRef={openRef}
              busy={busy}
            />
          </div>
        )}

        <Card size="small" title="最近候选变换运行（成功与失败均不可变入账）" data-testid="candidate-runs-section" style={{maxWidth: "100%"}}>
          <Space wrap size={12} style={{marginBottom: 6}}>
            <span>最近窗口成功数：<strong data-testid="runs-succeeded-count">{succCount}</strong></span>
            <span>最近窗口失败数：<strong data-testid="runs-failed-count">{failCount}</strong></span>
            <Tag color="green">基座永不自动替换</Tag>
          </Space>
          <details>
            <summary>展开最近运行摘要（receipt digest / 失败码 / 基座核对）</summary>
            <div style={{marginTop: 6, display: "flex", flexDirection: "column", gap: 4}}>
              {recentRuns.map(r => (
                <div key={r.run_id} data-testid="candidate-run-row" data-status={r.status} data-run-id={r.run_id} style={{fontSize: 12, wordBreak: "break-all"}}>
                  <Tag color={r.status === "SUCCEEDED" ? "green" : "red"}>{r.status}</Tag>
                  {r.error_code ? <Tag color="orange">{r.error_code}</Tag> : null}
                  <span>run={r.run_id} · failed_stage={String(r.receipt.failed_stage ?? "—")} · base_unchanged={String(r.receipt.base_unchanged ?? "—")} · receipt={shortHex(r.receipt_digest, 12)}</span>
                </div>
              ))}
            </div>
          </details>
        </Card>

        {props.onOpenModelRevision && detail && (
          // The model id makes this label wider than a 390px column: a nowrap button here
          // pushed the main content to 407px (hidden by the content clip), so let it wrap.
          <Button size="small" data-testid="open-official-model-detail" onClick={() => props.onOpenModelRevision?.(detail.ref)}
                  style={{whiteSpace: "normal", height: "auto", textAlign: "left", maxWidth: "100%"}}>
            跳转正式 02B 模型详情页
            <br />
            <Typography.Text type="secondary" style={{fontSize: 12}}>{detail.ref.id}</Typography.Text>
          </Button>
        )}
        {overviewError && overview && (
          <Typography.Text type="secondary" style={{fontSize: 12}}>当前显示缓存的最近一次读取结果；上次刷新失败原因：{overviewError}</Typography.Text>
        )}
      </Space>
    </div>
  );
}

export type {CandidatePrecision};
export {CandidateApiError};
