import {useEffect, useMemo, useRef, useState} from "react";
import {Alert, Button, Card, Descriptions, Empty, Input, Space, Spin, Table, Tag, Typography} from "antd";
import type {
  ModelDetail,
  ModelLineage,
  ModelRef,
  ModelSummary,
  StructureComparison,
} from "./types.ts";
import {
  baseStateLabel,
  compareModelStructures,
  familyLabel,
  filterModelSummaries,
  formatBytes,
  formatInt,
  kindLabel,
  quantizationLabel,
  shortDigest,
} from "./model.ts";
import {isSafeReturnTo, modelDetailHash} from "./route.ts";
import {
  type ModelActionContext,
  type ModelActionHandlers,
  type ModelDetailClient,
  type ModelDetailQuery,
  resolvePanelTarget,
  type PanelTargetResolution,
} from "./client.ts";
import {
  DataSectionView,
  EvaluationSectionView,
  ExportSectionView,
  FilesSectionView,
  LayersSectionView,
  LinkField,
  StructureComparisonView,
  TrainingSectionView,
  TrialSectionView,
  VersionsSectionView,
} from "./sections.tsx";

export function ModelCardView({card}: {card: ModelDetail["card"]}) {
  const s = card.structure;
  const q = card.quantization;
  const m = card.moe;
  return (
    <section id="model-sec-card" data-testid="model-card-section">
      <Card
        title={`模型详情 Card · ${card.model_id}`}
        extra={<Space size={4} wrap><Tag>{kindLabel(card.artifact_kind)}</Tag><Tag>{card.structure.family === "MOE" ? "MoE" : card.structure.family}</Tag></Space>}
      >
        <Space direction="vertical" size="middle" style={{display: "flex"}}>
          {card.record_type === "MODEL_CLUE" && (
            <Alert type="info" showIcon data-testid="clue-alert" message="代码仓线索（非模型权重）"
                   description="该记录来自代码仓库导入线索，仅登记来源与文件信息，不具备模型权重、试用或导出资格。" />
          )}
          {card.lineage_summary.base_state === "MISSING_PARENT" && (
            <Alert type="warning" showIcon data-testid="missing-parent-alert"
                   message="缺父模型：父基模未在当前项目解析，未绑定任何替代基模"
                   description="血缘保持未解析状态；不会挑选项目内其他基座或跨项目同名模型顶替。试用等依赖基模的操作已被阻止并说明原因。" />
          )}
          {(card.lineage_summary.base_state === "REJECTED_WRONG_BASE" || card.lineage_summary.rejected_parent_count > 0) && (
            <Alert type="error" showIcon data-testid="rejected-base-alert"
                   message="已拒绝错误基模引用"
                   description={`存在 ${card.lineage_summary.rejected_parent_count} 个被拒绝的父模型候选（声明基模不一致、摘要/版本钉不符、跨项目、自环或结构不匹配），均未绑定为父基模。`} />
          )}

          <Descriptions size="small" column={{xs: 1, md: 2}} items={[
            {key: "mid", label: "模型标识 model_id", children: <Typography.Text strong data-testid="card-model-id">{card.model_id}</Typography.Text>},
            {key: "eid", label: "实体/资产 ID", children: card.entity_id},
            {key: "rev", label: "不可变版本引用", children: `project=${card.ref.project_id} · kind=${card.ref.kind} · revision=${card.ref.revision ?? "—"} · digest=${shortDigest(card.ref.digest)}`},
            {key: "mt", label: "model_type / 架构", children: `${card.model_type ?? "未知"} / ${card.architectures.join(", ") || "未声明"}`},
            {key: "rawk", label: "登记类型", children: `${card.artifact_kind ?? "未知"}（原始: ${card.artifact_kind_raw ?? "—"}）`},
            {key: "lic", label: "许可与来源", children: `${card.license ?? "未声明许可"}${card.license_source ? `（${card.license_source}）` : ""} · 来源 ${card.source_kind ?? "未知"}`},
            {key: "commit", label: "来源提交 / 源版本", children: card.commit ?? card.source_revision ?? "未记录精确提交"},
            {key: "state", label: "登记状态 / 可用性", children: `${card.state ?? "未知"} · ${card.availability ?? "未知"} · usable=${card.usable === null ? "未知" : String(card.usable)}`},
            {key: "se", label: "存储元素（参数未去重）", children: <Typography.Text data-testid="card-stored-elements">{formatInt(s.stored_elements)}</Typography.Text>},
            {key: "up", label: "去重参数量 / 激活参数量", children: `${s.unique_parameters === null ? "未计算（不以存储元素冒充）" : String(s.unique_parameters)} / ${s.active_parameters === null ? "未推断" : String(s.active_parameters)}`},
            {key: "pb", label: "载荷字节 / 权重组磁盘字节", children: `${formatBytes(s.payload_bytes)} / ${formatBytes(s.disk_bytes)}`},
            {key: "dt", label: "头部精度类型", children: s.dtypes.join(", ") || "未知"},
            {key: "vb", label: "文件与字节校验", children: `${card.verification.state} · bytes_verified=${String(card.bytes_verified)}${card.verification.rechecked ? "（已重新哈希）" : "（未重新哈希）"}`},
            {key: "cfgh", label: "配置维度（层/隐层/上下文）", children: `layers=${formatInt(card.config.layers)} · hidden=${formatInt(card.config.hidden_size)} · context=${formatInt(card.config.context)}`},
          ]}/>

          <Space wrap size={4}>
            <Tag color="blue">runnable=false</Tag>
            <Tag color="blue">training_authorized=false</Tag>
            <Tag>native_load={card.native_load}</Tag>
            <Tag>结构已知={card.structure.structure_known ? "完整头部已观测" : "否/未完整观测"}</Tag>
          </Space>

          <Card size="small" type="inner" title="量化与精度" data-testid="card-quantization-card">
            <Typography.Text data-testid="card-quantization">{quantizationLabel(q)}</Typography.Text>
            <div><Typography.Text type="secondary" style={{fontSize: 12}}>{q.notes.join("；")}</Typography.Text></div>
            {q.declared_config && (
              <details style={{marginTop: 6}}>
                <summary>声明的 quantization_config</summary>
                <pre className="result-json">{JSON.stringify(q.declared_config, null, 2)}</pre>
              </details>
            )}
          </Card>

          {m.is_moe && (
            <Card size="small" type="inner" title="MoE 专家结构（仅报告声明与观测值）" data-testid="moe-subcard">
              <Descriptions size="small" column={{xs: 1, md: 2}} items={[
                {key: "ce", label: "配置专家数", children: formatInt(m.configured_experts)},
                {key: "tk", label: "每 token 路由专家数 top-k", children: formatInt(m.experts_per_token)},
                {key: "sh", label: "配置共享专家数", children: formatInt(m.configured_shared_experts)},
                {key: "obs", label: "观测专家索引数 / 范围", children: `${formatInt(m.observed_expert_count)}（${m.observed_expert_indices.length ? `[${m.observed_expert_indices[0]}..${m.observed_expert_indices[m.observed_expert_indices.length - 1]}]` : "打包/未单列"}）`},
                {key: "con", label: "层专家数一致性", children: <Tag color={m.expert_consistency === "MATCH" ? "success" : m.expert_consistency === "MISMATCH" ? "error" : "default"} data-testid="moe-consistency-tag">{m.expert_consistency}</Tag>},
                {key: "ap", label: "激活参数量", children: "未推断（激活量取决于路由与口径，头部不含该事实）"},
              ]}/>
              {m.issues.length > 0 && <Alert type="warning" showIcon style={{marginTop: 6}} message={m.issues.join("、")} />}
            </Card>
          )}

          {card.adapter && (
            <Card size="small" type="inner" title="Adapter 配置（adapter_config.json 与适配器权重头）" data-testid="adapter-subcard">
              <Descriptions size="small" column={{xs: 1, md: 2}} items={[
                {key: "pt", label: "PEFT 类型 / 任务", children: `${card.adapter.peft_type ?? "未知"} / ${card.adapter.task_type ?? "未知"}`},
                {key: "r", label: "LoRA rank / alpha / dropout", children: `r=${card.adapter.rank ?? "未知"} · alpha=${card.adapter.lora_alpha ?? "未知"} · dropout=${card.adapter.lora_dropout ?? "未知"}`},
                {key: "bias", label: "bias", children: card.adapter.bias ?? "未记录"},
                {key: "tm", label: "目标模块 target_modules", children: card.adapter.target_modules?.length ? card.adapter.target_modules.join(", ") : "未声明"},
                {key: "db", label: "声明基模 base_model_name_or_path", children: <Typography.Text data-testid="adapter-base-declared">{card.adapter.base_model_name_or_path ?? "未声明"}</Typography.Text>},
                {key: "lel", label: "Adapter LoRA 张量元素（非基模参数）", children: `${formatInt(card.adapter.lora_trainable_elements)}（${formatInt(card.adapter.lora_tensor_count)} 个张量）`},
              ]}/>
            </Card>
          )}
        </Space>
      </Card>
    </section>
  );
}

function refHref(ref: ModelRef): string {
  return modelDetailHash({
    projectId: ref.project_id, id: ref.id, kind: ref.kind,
    revision: ref.revision, digest: ref.digest,
  });
}

export function LineageView({
  lineage,
  onOpenModel,
}: {
  lineage: ModelLineage;
  onOpenModel?: (ref: ModelRef) => void;
}) {
  const nodeMap = new Map<string, ModelLineage["nodes"][number]>(lineage.nodes.map(n => [n.node_id, n]));
  const chainNodes = lineage.chain.map(id => nodeMap.get(id)).filter((n): n is ModelLineage["nodes"][number] => Boolean(n));
  const labelOf = (id: string) => {
    const n = nodeMap.get(id);
    return n ? `${n.label}${n.revision !== null ? ` @r${n.revision}` : ""}` : id;
  };
  return (
    <section id="model-sec-lineage" data-testid="lineage-section">
      <Card title="血缘 Lineage（父版本 / 变换 / 缺父与拒绝记录）" extra={<Tag>{lineage.complete ? "父链闭合" : "父链未闭合"}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          {lineage.base_state === "MISSING_PARENT" && (
            <Alert type="warning" showIcon data-testid="lineage-missing-banner" message="血缘缺父：声明或引用的父模型未在当前项目内解析" description={`未自动替换为其他基模。原因码：${lineage.immediate_parent.reasons.join("、") || "MISSING_PARENT"}`} />
          )}
          {lineage.base_state === "REJECTED_WRONG_BASE" && (
            <Alert type="error" showIcon data-testid="lineage-rejected-banner" message="已拒绝错误基模：候选父模型未通过身份或结构核验，未绑定替代基模" description={`问题码：${lineage.issues.join("、")}`} />
          )}
          {lineage.cycles.length > 0 && (
            <Alert type="error" showIcon data-testid="lineage-cycle-alert" message="血缘中存在环依赖引用（成环边已拒绝以保持 DAG）" description={`${lineage.cycles.length} 个环`} />
          )}
          {lineage.complete && (
            <Alert type="info" showIcon data-testid="lineage-complete-banner" message="平台内父链已闭合且无被拒绝候选（仅代表引用完整性，不代表模型质量或训练资格）" />
          )}

          <Descriptions size="small" column={{xs: 1, md: 2}} items={[
            {key: "bs", label: "基模状态", children: baseStateLabel(lineage.base_state)},
            {key: "br", label: "已绑定基模引用", children: lineage.base_model.ref ? `${lineage.base_model.ref.id}@${lineage.base_model.ref.revision ?? "asset"}` : "未绑定（null）"},
            {key: "db", label: "声明基模（来源）", children: lineage.declared_base ? `${lineage.declared_base}（${lineage.declared_base_source ?? "未知来源"}）` : "无声明基模"},
            {key: "ip", label: "直接父项", children: lineage.immediate_parent.ref ? `${lineage.immediate_parent.ref.id}` : `${lineage.immediate_parent.state}（未解析）`},
          ]}/>

          <div>
            <Typography.Text strong>主链路径（当前模型 → 祖先）：</Typography.Text>
            <ol data-testid="lineage-chain-list" style={{paddingLeft: 22, marginTop: 6}}>
              {chainNodes.map((n, idx) => (
                <li key={n.node_id} data-testid="lineage-chain-item" data-node-state={n.state} style={{marginBottom: 6}}>
                  <Space direction="vertical" size={2}>
                    <Space wrap size={4}>
                      <Typography.Text strong>{n.label}</Typography.Text>
                      <Tag color={!n.resolved ? "warning" : n.state === "ROOT" ? "blue" : "success"}>{n.state}</Tag>
                      {n.revision !== null && <Tag>r{n.revision}</Tag>}
                      {n.digest && <Typography.Text code style={{fontSize: 12}}>{shortDigest(n.digest)}</Typography.Text>}
                      {!n.cycle && lineage.cycles.some(c => c.includes(n.node_id)) && <Tag color="error">涉环</Tag>}
                    </Space>
                    {!n.resolved && (
                      <Space direction="vertical" size={2}>
                        <Typography.Text type="warning" style={{fontSize: 12}}>原因：{n.reasons.join("、")}</Typography.Text>
                        <Button size="small" disabled data-testid={`unresolved-node-${idx}`}>打开父模型（未解析）</Button>
                        <Typography.Text type="secondary" style={{fontSize: 12}}>父模型未在项目内解析，拒绝跳转到猜测基模</Typography.Text>
                      </Space>
                    )}
                    {n.resolved && n.node_id !== lineage.root_node_id && n.ref && (
                      onOpenModel
                        ? <Button size="small" type="link" style={{paddingLeft: 0}} onClick={() => onOpenModel(n.ref!)}>打开该父模型</Button>
                        : <Button size="small" type="link" style={{paddingLeft: 0}} href={refHref(n.ref)}>打开该父模型</Button>
                    )}
                  </Space>
                </li>
              ))}
            </ol>
          </div>

          {lineage.edges.length > 0 && (
            <Table
              size="small"
              rowKey="edge_id"
              data-testid="lineage-edges-table"
              dataSource={lineage.edges}
              pagination={false}
              scroll={{x: 900}}
              columns={[
                {title: "子（from）", key: "f", render: (_v: unknown, r: ModelLineage["edges"][number]) => labelOf(r.from)},
                {title: "父（to）", key: "t", render: (_v: unknown, r: ModelLineage["edges"][number]) => labelOf(r.to)},
                {title: "状态", dataIndex: "state", render: (v: string) => <Tag color={v === "RESOLVED" ? "success" : "warning"}>{v}</Tag>},
                {title: "绑定依据", dataIndex: "basis"},
                {title: "变换 / 运行", key: "tr", render: (_v: unknown, r: ModelLineage["edges"][number]) => `${r.transform ?? "—"} / ${r.run_id ?? "—"}`},
              ]}
            />
          )}

          {lineage.unresolved_candidates.length > 0 && (
            <Alert
              type="warning"
              showIcon
              data-testid="ambiguous-candidates"
              message="声明基模匹配到多个候选实体，未自动选择"
              description={lineage.unresolved_candidates.map(r => `${r.id}${r.revision ? `@r${r.revision}` : ""}`).join("；")}
            />
          )}

          {lineage.rejected_edges.length > 0 && (
            <Card size="small" type="inner" title="被拒绝的父模型候选（错误基模隔离区，不参与父链）" data-testid="rejected-edges-section">
              <Table
                size="small"
                rowKey="edge_id"
                data-testid="rejected-edges-table"
                dataSource={lineage.rejected_edges}
                pagination={false}
                scroll={{x: 960}}
                columns={[
                  {title: "候选模型", key: "c", width: 180, render: (_v: unknown, r: ModelLineage["rejected_edges"][number]) => r.candidate?.model_id ?? r.candidate_ref?.id ?? "未知候选"},
                  {title: "候选引用", key: "cr", width: 170, render: (_v: unknown, r: ModelLineage["rejected_edges"][number]) => r.candidate_ref ? `${r.candidate_ref.id}${r.candidate_ref.revision ? `@r${r.candidate_ref.revision}` : ""}` : "未解析为本地引用"},
                  {title: "拒绝原因码", key: "rc", width: 240, render: (_v: unknown, r: ModelLineage["rejected_edges"][number]) => (
                    <Space wrap size={2}>{r.reasons.map(c => <Tag key={c} color="error">{c}</Tag>)}</Space>
                  )},
                  {title: "说明", dataIndex: "message"},
                ]}
              />
            </Card>
          )}
        </Space>
      </Card>
    </section>
  );
}

export interface ModelDetailViewProps {
  detail: ModelDetail | null;
  loading?: boolean;
  error?: string | null;
  comparison?: StructureComparison | null;
  comparisonLoading?: boolean;
  comparisonError?: string | null;
  returnTo?: string | null;
  deepLink?: string | null;
  handlers?: ModelActionHandlers;
  onNavigate?: (href: string) => void;
  onOpenModel?: (ref: ModelRef) => void;
  onSelectRef?: (ref: ModelRef) => void;
  onCompareAction?: ModelActionHandlers["compare"];
  onRetry?: () => void;
  onRefresh?: () => void;
}

export function ModelDetailView({
  detail, loading = false, error = null, comparison = null, comparisonLoading = false, comparisonError = null,
  returnTo = null, deepLink = null, handlers, onNavigate, onOpenModel, onSelectRef, onCompareAction, onRetry, onRefresh,
}: ModelDetailViewProps) {
  const handleNavigate = onNavigate ? (href: string) => onNavigate(href) : undefined;
  const linkNav = onNavigate ? (href: string) => onNavigate(href) : undefined;

  const jump = (id: string) => {
    if (typeof document !== "undefined") {
      const el = document.getElementById(id);
      if (el && typeof el.scrollIntoView === "function") el.scrollIntoView();
    }
  };

  if (!detail && loading) {
    return <div role="status" data-testid="detail-loading" className="loading"><Spin /> 正在读取模型详情与血缘…</div>;
  }
  if (!detail && error) {
    return (
      <Space direction="vertical" size="middle" style={{display: "flex"}} data-testid="detail-error-state">
        <Alert type="error" showIcon message="模型详情读取失败" description={error} data-testid="detail-error-alert"
               action={onRetry ? <Button size="small" onClick={onRetry}>重试</Button> : undefined} />
        {onNavigate && <Button onClick={() => onNavigate("#/projects")}>返回工作台模型入口</Button>}
      </Space>
    );
  }
  if (!detail) {
    return <Card><Empty data-testid="detail-empty-state" description="请选择或导入模型以查看详情与血缘" /></Card>;
  }

  const ctx: ModelActionContext = {projectId: detail.project_id, detail};
  const href = deepLink ?? modelDetailHash({
    projectId: detail.ref.project_id, id: detail.ref.id, kind: detail.ref.kind,
    revision: detail.ref.revision, digest: detail.ref.digest,
  });
  const safeReturn = returnTo && isSafeReturnTo(returnTo) ? returnTo : null;

  return (
    <Space direction="vertical" size="middle" style={{display: "flex"}} data-testid="model-detail-view">
      <Card
        title={<span>模型详情与血缘 · {detail.card.name}</span>}
        extra={
          <Space wrap>
            {onRefresh && <Button size="small" onClick={onRefresh} disabled={loading}>刷新详情</Button>}
            {safeReturn && (
              <Button size="small" data-testid="detail-back-button"
                      onClick={() => {
                        if (onNavigate) onNavigate(safeReturn);
                        else if (typeof window !== "undefined") window.location.hash = safeReturn;
                      }}>
                返回来源
              </Button>
            )}
          </Space>
        }
      >
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Space wrap size={4}>
            <Tag>{kindLabel(detail.card.artifact_kind)}</Tag>
            <Tag>{familyLabel(detail.card.structure.family)}</Tag>
            <Tag>revision={detail.ref.revision ?? "—"}</Tag>
            <Tag color={detail.lineage.complete ? "blue" : detail.lineage.base_state === "REJECTED_WRONG_BASE" ? "error" : "warning"}>
              {detail.lineage.complete ? "血缘完整" : detail.lineage.base_state === "REJECTED_WRONG_BASE" ? "拒绝错误基模" : "缺父/血缘未闭合"}
            </Tag>
          </Space>
          <div data-testid="detail-deep-link">
            <Typography.Text type="secondary">详情深链（保留项目与版本，可直接打开或分享）：</Typography.Text>
            <br />
            <Typography.Text code copyable={{text: href}}>{href}</Typography.Text>
          </div>
          {error && <Alert type="warning" showIcon message="最新刷新失败，以下为最近一次已读取内容" description={error} />}
          <Space wrap size={4}>
            <Button size="small" onClick={() => jump("model-sec-card")}>Card</Button>
            <Button size="small" onClick={() => jump("model-sec-lineage")}>血缘</Button>
            <Button size="small" onClick={() => jump("model-sec-layers")}>逐层参数</Button>
            <Button size="small" onClick={() => jump("model-sec-files")}>文件</Button>
            <Button size="small" onClick={() => jump("model-sec-training")}>训练</Button>
            <Button size="small" onClick={() => jump("model-sec-data")}>数据</Button>
            <Button size="small" onClick={() => jump("model-sec-evaluation")}>评测</Button>
            <Button size="small" onClick={() => jump("model-sec-versions")}>版本</Button>
            <Button size="small" onClick={() => jump("model-sec-trial")}>试用</Button>
            <Button size="small" onClick={() => jump("model-sec-export")}>导出</Button>
            {comparison && <Button size="small" onClick={() => jump("model-sec-comparison")}>结构对照</Button>}
          </Space>
        </Space>
      </Card>

      <Card size="small" title="父模型 / 比较 / 训练入口状态">
        <Space wrap size="large">
          <LinkField link={detail.links.parent} label="打开直接父模型" type="default" onNavigate={handleNavigate} dataTestId="linkbar-parent" />
          <LinkField
            link={detail.links.compare}
            label="结构对照入口"
            type="default"
            actionKey="compare"
            handlers={onCompareAction ? {...handlers, compare: onCompareAction} : handlers}
            context={ctx}
            onNavigate={handleNavigate}
            dataTestId="linkbar-compare"
          />
          <LinkField link={detail.links.train} label="前往训练模板预检" type="default" actionKey="train" handlers={handlers} context={ctx} onNavigate={handleNavigate} dataTestId="linkbar-train" />
        </Space>
      </Card>

      <ModelCardView card={detail.card} />
      <LineageView lineage={detail.lineage} onOpenModel={onOpenModel} />
      <LayersSectionView layers={detail.layers} />
      <FilesSectionView files={detail.files} handlers={handlers} context={ctx} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />
      <TrainingSectionView training={detail.training} handlers={handlers} context={ctx} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />
      <DataSectionView data={detail.data} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />
      <EvaluationSectionView evaluation={detail.evaluation} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />
      <VersionsSectionView versions={detail.versions} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} onSelectRef={onSelectRef} />
      <TrialSectionView trial={detail.trial} handlers={handlers} context={ctx} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />
      <ExportSectionView export={detail.export} handlers={handlers} context={ctx} onNavigate={linkNav ? (href, _l) => linkNav(href) : undefined} />

      {comparisonLoading && <div role="status" className="loading"><Spin size="small" /> 正在计算结构对照…</div>}
      {comparisonError && <Alert type="warning" showIcon message="结构对照不可用" description={comparisonError} />}
      {comparison && <StructureComparisonView comparison={comparison} />}
    </Space>
  );
}

export async function fetchPanelDetail(
  client: ModelDetailClient,
  target: PanelTargetResolution,
  signal?: AbortSignal,
): Promise<{ok: true; detail: ModelDetail} | {ok: false; error: string}> {
  if (!target.ok) return {ok: false, error: target.error};
  try {
    const detail = await client.modelDetail(target.projectId, target.query, {signal});
    return {ok: true, detail};
  } catch (e) {
    if (signal?.aborted) return {ok: false, error: "ABORTED"};
    return {ok: false, error: e instanceof Error ? e.message : "模型详情读取失败"};
  }
}

export interface ModelDetailPanelProps {
  projectId: string;
  modelId?: string | null;
  revision?: number | null;
  digest?: string | null;
  kind?: "model" | "artifact";
  hashRoute?: string | null;
  returnTo?: string | null;
  client: ModelDetailClient;
  handlers?: ModelActionHandlers;
  compareTarget?: ModelDetailQuery | null;
  onNavigate?: (href: string) => void;
  onOpenModel?: (ref: ModelRef) => void;
  onDetailLoaded?: (detail: ModelDetail) => void;
  onError?: (message: string) => void;
}

export function ModelDetailPanel({
  projectId, modelId = null, revision = null, digest = null, kind = "model", hashRoute = null, returnTo = null,
  client, handlers, compareTarget = null, onNavigate, onOpenModel, onDetailLoaded, onError,
}: ModelDetailPanelProps) {
  const target = useMemo(
    () => resolvePanelTarget({projectId, modelId, kind, revision, digest, hashRoute}),
    [projectId, modelId, kind, revision, digest, hashRoute],
  );
  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [loading, setLoading] = useState(target.ok);
  const [error, setError] = useState<string | null>(() => (target.ok ? null : target.error));
  const [reloadKey, setReloadKey] = useState(0);
  const [comparison, setComparison] = useState<StructureComparison | null>(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [comparisonError, setComparisonError] = useState<string | null>(null);

  const loadedRef = useRef(onDetailLoaded);
  loadedRef.current = onDetailLoaded;
  const errorRef = useRef(onError);
  errorRef.current = onError;

  const compareKey = compareTarget
    ? `${compareTarget.kind ?? "model"}|${compareTarget.id}|${compareTarget.revision ?? ""}|${compareTarget.digest ?? ""}`
    : null;
  const compareQuery = useMemo<ModelDetailQuery | null>(() => (compareTarget ? {...compareTarget} : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [compareKey]);

  useEffect(() => {
    if (!target.ok) {
      setDetail(null);
      setLoading(false);
      setError(target.error);
      setComparison(null);
      return;
    }
    const ctrl = new AbortController();
    let active = true;
    setLoading(true);
    setError(null);
    setDetail(null);
    setComparison(null);
    setComparisonError(null);
    client.modelDetail(target.projectId, target.query, {signal: ctrl.signal})
      .then(d => {
        if (!active || ctrl.signal.aborted) return;
        setDetail(d);
        loadedRef.current?.(d);
      })
      .catch((e: unknown) => {
        if (!active || ctrl.signal.aborted) return;
        const msg = e instanceof Error ? e.message : "模型详情读取失败";
        setDetail(null);
        setError(msg);
        errorRef.current?.(msg);
      })
      .finally(() => {
        if (active && !ctrl.signal.aborted) setLoading(false);
      });
    return () => {
      active = false;
      ctrl.abort();
    };
  }, [client, target, reloadKey]);

  useEffect(() => {
    if (!detail || !compareQuery) {
      setComparison(null);
      setComparisonLoading(false);
      setComparisonError(null);
      return;
    }
    const ctrl = new AbortController();
    let active = true;
    setComparisonLoading(true);
    setComparisonError(null);
    client.modelDetail(projectId, compareQuery, {signal: ctrl.signal})
      .then(right => {
        if (!active || ctrl.signal.aborted) return;
        setComparison(compareModelStructures(detail, right));
        setComparisonLoading(false);
      })
      .catch((e: unknown) => {
        if (!active || ctrl.signal.aborted) return;
        setComparison(null);
        setComparisonError(e instanceof Error ? e.message : "对照模型读取失败");
        setComparisonLoading(false);
      });
    return () => {
      active = false;
      ctrl.abort();
    };
  }, [client, projectId, detail, compareQuery]);

  const selectRef = (ref: ModelRef) => {
    const h = refHref(ref);
    if (onNavigate) onNavigate(h);
    else if (typeof window !== "undefined") window.location.hash = h;
  };

  const defaultOpenModel = onOpenModel ?? selectRef;
  const effectiveReturnTo = returnTo ?? (target.ok ? target.returnTo : null);

  return (
    <ModelDetailView
      detail={detail}
      loading={loading}
      error={error}
      comparison={comparison}
      comparisonLoading={comparisonLoading}
      comparisonError={comparisonError}
      returnTo={effectiveReturnTo}
      handlers={handlers}
      onNavigate={onNavigate}
      onOpenModel={defaultOpenModel}
      onSelectRef={selectRef}
      onRetry={() => setReloadKey(n => n + 1)}
      onRefresh={() => setReloadKey(n => n + 1)}
    />
  );
}

export interface ModelSummaryListProps {
  items: ModelSummary[];
  loading?: boolean;
  initialQuery?: string;
  onOpen?: (ref: ModelRef) => void;
  onNavigate?: (href: string) => void;
}

/** Lightweight list + search into model details (import page itself belongs to 02A/coordinator). */
export function ModelSummaryList({items, loading = false, initialQuery = "", onOpen, onNavigate}: ModelSummaryListProps) {
  const [query, setQuery] = useState(initialQuery);
  const [kind, setKind] = useState<string | undefined>(undefined);
  const shown = filterModelSummaries(items, {query, artifactKind: kind});
  return (
    <Card title={`模型列表（${shown.length} / ${items.length}）`} data-testid="model-summary-list-card">
      <Space direction="vertical" size="small" style={{display: "flex"}}>
        <Space wrap>
          <Input
            aria-label="搜索模型"
            placeholder="搜索 model_id、来源或实体 ID"
            value={query}
            onChange={e => setQuery(e.target.value)}
            style={{width: 260, maxWidth: "100%"}}
            allowClear
          />
          <Button size="small" onClick={() => setKind(undefined)} type={kind === undefined ? "primary" : "default"}>全部</Button>
          <Button size="small" onClick={() => setKind("BASE_WEIGHTS")} type={kind === "BASE_WEIGHTS" ? "primary" : "default"}>基座</Button>
          <Button size="small" onClick={() => setKind("ADAPTER")} type={kind === "ADAPTER" ? "primary" : "default"}>Adapter</Button>
          <Button size="small" onClick={() => setKind("QUANTIZED")} type={kind === "QUANTIZED" ? "primary" : "default"}>量化</Button>
        </Space>
        <Table
          size="small"
          rowKey={(r: ModelSummary) => `${r.ref.id}@${r.ref.revision ?? r.ref.digest}`}
          data-testid="model-summary-table"
          dataSource={shown}
          loading={loading}
          pagination={shown.length > 20 ? {pageSize: 20} : false}
          scroll={{x: 860}}
          columns={[
            {title: "模型", dataIndex: "model_id"},
            {title: "类型", key: "k", render: (_v: unknown, r: ModelSummary) => kindLabel(r.artifact_kind)},
            {title: "model_type", dataIndex: "model_type", render: (v: string | null) => v ?? "未知"},
            {title: "精度类型", dataIndex: "dtypes", render: (v: string[]) => v.join(", ") || "未知"},
            {title: "状态", dataIndex: "state", render: (v: string | null) => v ?? "—"},
            {title: "详情", key: "open", render: (_v: unknown, r: ModelSummary) => (
              onOpen
                ? <Button size="small" type="link" onClick={() => onOpen(r.ref)}>查看详情与血缘</Button>
                : <LinkField link={r.link} label="查看详情与血缘" onNavigate={onNavigate ? (href) => onNavigate(href) : undefined} />
            )},
          ]}
        />
      </Space>
    </Card>
  );
}
