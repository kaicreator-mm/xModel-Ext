import {useState} from "react";
import {Alert, Button, Card, Descriptions, Empty, Space, Table, Tag, Typography} from "antd";
import type {LinkStatus} from "./types.ts";
import type {ModelActionContext, ModelActionHandler, ModelActionHandlers} from "./client.ts";
import {
  boolText,
  formatBytes,
  formatInt,
  jsonPreview,
  kindLabel,
  linkButtonDecision,
  layerPrecisionText,
  shortDigest,
} from "./model.ts";
import {modelDetailHash} from "./route.ts";
import type {
  DataInfo,
  EvaluationInfo,
  ExportInfo,
  FilesSection,
  LayersSection,
  TrainingInfo,
  TrialInfo,
  VersionsInfo,
  StructureComparison,
} from "./types.ts";

export interface LinkFieldProps {
  link: LinkStatus;
  label: string;
  actionKey?: keyof ModelActionHandlers;
  handlers?: ModelActionHandlers;
  context?: ModelActionContext;
  item?: unknown;
  onNavigate?: (href: string, link: LinkStatus) => void;
  onError?: (message: string) => void;
  type?: "link" | "default" | "primary";
  size?: "small" | "middle" | "large";
  dataTestId?: string;
}

/** Renders a link/action button; disabled or unbound operations always show reason text. */
export function LinkField({
  link, label, actionKey, handlers, context, item, onNavigate, onError,
  type = "link", size = "small", dataTestId,
}: LinkFieldProps) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const handler: ModelActionHandler | undefined = actionKey ? handlers?.[actionKey] : undefined;

  const decision = linkButtonDecision(link, Boolean(handler), Boolean(context));
  const effectiveEnabled = decision.effectiveEnabled;
  const disabledReason = decision.disabledReason;

  if (decision.mode === "anchor" && link.href) {
    return (
      <Space direction="vertical" size={2}>
        <Button
          type={type}
          size={size}
          href={link.href}
          data-testid={dataTestId}
          aria-label={label}
          onClick={e => {
            if (onNavigate) {
              e.preventDefault();
              onNavigate(link.href!, link);
            }
          }}
        >
          {label}
        </Button>
        {link.reason ? <Typography.Text type="secondary" style={{fontSize: 12}}>{link.reason}</Typography.Text> : null}
      </Space>
    );
  }

  async function runHandler() {
    if (!handler || busy || !effectiveEnabled) return;
    if (!context) {
      setErr("缺少模型上下文，未执行操作");
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      await handler(context, item);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "操作执行失败";
      setErr(msg);
      onError?.(msg);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Space direction="vertical" size={4} style={{maxWidth: "100%"}}>
      <Button
        type={type}
        size={size}
        disabled={!effectiveEnabled || busy}
        loading={busy}
        data-testid={dataTestId}
        aria-label={label}
        onClick={() => { void runHandler(); }}
      >
        {label}
      </Button>
      {!effectiveEnabled && disabledReason ? (
        <Typography.Text type="secondary" data-testid={dataTestId ? `${dataTestId}-reason` : undefined} style={{fontSize: 12, whiteSpace: "normal"}}>
          {disabledReason}
        </Typography.Text>
      ) : null}
      {err ? <Alert type="error" showIcon message={err} style={{marginTop: 4}}/> : null}
    </Space>
  );
}

function triBoolTag(v: boolean | null | undefined) {
  if (v === true) return <Tag color="success">是</Tag>;
  if (v === false) return <Tag>否</Tag>;
  return <Tag>未知</Tag>;
}

export function LayersSectionView({layers}: {layers: LayersSection}) {
  return (
    <section id="model-sec-layers" data-testid="layers-section">
      <Card
        title={`逐层参数与精度（${layers.layer_count} 层）`}
        extra={<Tag data-testid="layers-state-tag">{layers.state}</Tag>}
      >
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Typography.Text type="secondary">
            口径：{layers.basis} · 存储张量元素未去重（不等同去重参数量）；精度来自权重头部 dtype / GGML 类型，未知不猜测。
          </Typography.Text>
          {layers.state !== "OBSERVED" && (
            <Alert
              type={layers.state === "PARTIAL" ? "warning" : "info"}
              showIcon
              data-testid="layers-partial-alert"
              message={layers.state === "PARTIAL" ? "部分权重头可解析：仅展示实际观察到的层，汇总参数保持未知" : "逐层结构不可用（未按配置层数猜测）"}
              description={layers.reasons.join("、") || "未观察到完整张量头信息"}
            />
          )}
          {layers.missing_weight_files.length > 0 && (
            <Alert type="error" showIcon message="部分权重分片在磁盘缺失" description={layers.missing_weight_files.join(", ")} />
          )}
          {layers.items.length === 0 ? (
            <Empty description={layers.state === "CLUE_ONLY" ? "代码仓线索无模型层权重" : "无可用逐层张量信息，未补零或猜测"} />
          ) : (
            <Table
              size="small"
              rowKey="module"
              data-testid="layer-table"
              dataSource={layers.items}
              pagination={layers.items.length > 25 ? {pageSize: 25} : false}
              scroll={{x: 1080}}
              columns={[
                {title: "层索引", dataIndex: "index", width: 80},
                {title: "模块前缀", dataIndex: "module", width: 170},
                {title: "存储元素（参数未去重）", dataIndex: "stored_elements", width: 160,
                 render: (v: number) => formatInt(v)},
                {title: "精度（dtype）", key: "precision", width: 190,
                 render: (_v: unknown, r: LayersSection["items"][number]) => (
                   <Space wrap size={2}>
                     <Tag data-testid="layer-precision">{layerPrecisionText(r)}</Tag>
                     {r.dtypes.length > 1 && r.dtypes.map(d => <Tag key={d} style={{fontSize: 11}}>{d}</Tag>)}
                   </Space>
                 )},
                {title: "载荷字节", dataIndex: "payload_bytes", width: 110, render: (v: number) => formatBytes(v)},
                {title: "专家元素 / 非专家元素", key: "experts", width: 180,
                 render: (_v: unknown, r: LayersSection["items"][number]) => (
                   <span>{formatInt(r.expert_elements)} / {formatInt(r.non_expert_elements)}
                     {r.expert_elements > 0 || r.observed_expert_count > 0 ? `（观测专家数 ${r.observed_expert_count}）` : ""}</span>
                 )},
                {title: "分片", key: "shards", width: 180,
                 render: (_v: unknown, r: LayersSection["items"][number]) => (
                   <Typography.Text ellipsis={{tooltip: r.shards.join(", ")}} style={{maxWidth: 170}}>{r.shards.join(", ")}</Typography.Text>
                 )},
                {title: "完整", dataIndex: "complete", width: 70, render: (v: boolean) => (v ? "是" : "否")},
              ]}
            />
          )}
          {layers.non_layer.length > 0 && (
            <details data-testid="non-layer-groups">
              <summary>非逐层模块组（嵌入 / 输出 / 归一化等，{layers.non_layer.length} 组，合计 {formatInt(layers.non_layer_stored_elements)} 存储元素）</summary>
              <Table
                size="small"
                rowKey="module"
                dataSource={layers.non_layer}
                pagination={false}
                scroll={{x: 700}}
                style={{marginTop: 8}}
                columns={[
                  {title: "模块", dataIndex: "module"},
                  {title: "类别", dataIndex: "category"},
                  {title: "张量数", dataIndex: "tensor_count"},
                  {title: "存储元素", dataIndex: "stored_elements", render: (v: number) => formatInt(v)},
                  {title: "精度", dataIndex: "precision"},
                ]}
              />
            </details>
          )}
        </Space>
      </Card>
    </section>
  );
}

export function FilesSectionView({
  files, handlers, context, onNavigate,
}: {
  files: FilesSection;
  handlers?: ModelActionHandlers;
  context?: ModelActionContext;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  return (
    <section id="model-sec-files" data-testid="files-section">
      <Card title={`文件清单（${files.file_count} 个）`} extra={<Tag>{files.state}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Descriptions size="small" column={{xs: 1, md: 3}} items={[
            {key: "bytes", label: "文件总字节", children: formatBytes(files.total_bytes)},
            {key: "wbytes", label: "权重字节", children: formatBytes(files.weight_bytes)},
            {key: "shards", label: "分片（当前/预期）", children: `${files.shard_count} / ${files.expected_shard_count}`},
            {key: "formats", label: "格式", children: files.formats.join(", ") || "未知"},
            {key: "index", label: "分片索引状态", children: files.index_status},
            {key: "mdig", label: "清单摘要", children: shortDigest(files.manifest_digest)},
          ]}/>
          {files.missing_shards.length > 0 && (
            <Alert type="error" showIcon data-testid="missing-shards-alert" message="缺失分片" description={files.missing_shards.join(", ")} />
          )}
          {files.items.length === 0 ? <Empty description="清单中没有文件记录" /> : (
            <Table
              size="small"
              rowKey="path"
              data-testid="files-table"
              dataSource={files.items}
              pagination={files.items.length > 25 ? {pageSize: 25} : false}
              scroll={{x: 1050}}
              columns={[
                {title: "相对路径", dataIndex: "path", width: 230},
                {title: "角色", dataIndex: "role", width: 100},
                {title: "大小", dataIndex: "bytes", width: 110, render: (v: number) => formatBytes(v)},
                {title: "SHA-256", key: "sha", width: 130,
                 render: (_v: unknown, r: FilesSection["items"][number]) => <Typography.Text code>{shortDigest(r.sha256)}</Typography.Text>},
                {title: "磁盘存在", key: "present", width: 90, render: (_v: unknown, r: FilesSection["items"][number]) => boolText(r.present_on_disk)},
                {title: "字节校验", key: "bv", width: 110,
                 render: (_v: unknown, r: FilesSection["items"][number]) => r.byte_verified === null || r.byte_verified === undefined ? "未逐字节重算" : (r.byte_verified ? "通过" : "不一致")},
                {title: "受控读取", key: "link", width: 230,
                 render: (_v: unknown, r: FilesSection["items"][number]) => (
                   <LinkField link={r.link} label="读取文件" actionKey="file" handlers={handlers} context={context}
                              item={r} onNavigate={onNavigate} dataTestId={`file-link-${r.name}`} />
                 )},
              ]}
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function TrainingSectionView({
  training, handlers, context, onNavigate,
}: {
  training: TrainingInfo;
  handlers?: ModelActionHandlers;
  context?: ModelActionContext;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  const hyperRows = training.hyperparameters ? Object.entries(training.hyperparameters) : [];
  return (
    <section id="model-sec-training" data-testid="training-section">
      <Card title="训练参数与产出记录" extra={<Tag>{training.state}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          {training.reasons.length > 0 && <Typography.Text type="secondary">{training.reasons.join(" · ")}</Typography.Text>}
          {training.producing.length > 0 && (
            <Card size="small" type="inner" title="训练来源（登记与血缘记录的产出运行）" data-testid="training-source">
              <Descriptions size="small" column={{xs: 1, md: 2}} items={training.producing.map((p, idx) => ({
                key: `ts-${idx}`,
                label: p.transform ?? "变换未记录",
                children: (
                  <span data-testid={`training-source-run-${idx}`} style={{wordBreak: "break-all"}}>
                    run_id=<Typography.Text code>{p.run_id ?? "未记录"}</Typography.Text>
                    {p.task_id ? <> · task=<Typography.Text code>{p.task_id}</Typography.Text></> : null}
                  </span>
                ),
              }))}/>
              {training.producing.some(p => p.source?.run_id) && (
                <Descriptions size="small" column={{xs: 1, md: 1}} style={{marginTop: 6}} data-testid="training-source-dag"
                  items={training.producing.filter(p => p.source?.run_id).map((p, idx) => ({
                    key: `dag-${idx}`,
                    label: "训练运行（xModel-Ext 执行计划）",
                    children: (
                      <span data-testid={`training-source-dag-run-${idx}`} style={{wordBreak: "break-all"}}>
                        run_id=<Typography.Text code>{p.source!.run_id}</Typography.Text>
                        {p.source!.winner ? <> · 获胜 <Typography.Text code>{p.source!.winner}</Typography.Text></> : null}
                        {p.source!.selection ? <> · 选择节点 <Typography.Text code>{p.source!.selection}</Typography.Text></> : null}
                      </span>
                    ),
                  }))}/>
              )}
            </Card>
          )}
          {training.hyperparameters ? (
            <Card size="small" type="inner" title={`训练超参数（来源：${training.hyperparameters_source ?? "未知"}）`}>
              <Table
                size="small"
                rowKey="key"
                pagination={false}
                dataSource={hyperRows.map(([key, value]) => ({key, value}))}
                columns={[
                  {title: "参数", dataIndex: "key", width: 260},
                  {title: "值（原样记录）", key: "v", render: (_v: unknown, r: {key: string; value: unknown}) => <Typography.Text code>{jsonPreview(r.value, 240)}</Typography.Text>},
                ]}
              />
            </Card>
          ) : (
            <Alert type="info" showIcon message="未获得训练超参数记录" description="模型登记文件与提供的证据中不含 training_args.json 或训练运行参数，不以默认值猜测。" />
          )}
          {training.producing.length > 0 && (
            <div>
              <Typography.Text strong>血缘变换与产出任务：</Typography.Text>
              <ul data-testid="training-producing-list">
                {training.producing.map((p, idx) => (
                  <li key={idx}>{p.transform ?? "变换未记录"} · run: {p.run_id ?? "未知"} · recipe: {shortDigest(p.recipe_digest)}</li>
                ))}
              </ul>
            </div>
          )}
          {training.items.length > 0 && (
            <Table
              size="small"
              rowKey={(r: TrainingInfo["items"][number], i?: number) => `${r.run_id ?? "no-run"}-${i ?? 0}`}
              data-testid="training-runs-table"
              dataSource={training.items}
              pagination={false}
              scroll={{x: 900}}
              columns={[
                {title: "运行 ID", dataIndex: "run_id", render: (v: string | null) => v ?? "未知"},
                {title: "方法", dataIndex: "method", render: (v: string | null) => v ?? "未记录"},
                {title: "状态", dataIndex: "state", render: (v: string | null) => v ?? "未知"},
                {title: "参数摘要", key: "pd", render: (_v: unknown, r: TrainingInfo["items"][number]) => shortDigest(r.parameters_digest)},
                {title: "参数内容", key: "params",
                 render: (_v: unknown, r: TrainingInfo["items"][number]) => r.parameters ? jsonPreview(r.parameters, 120) : "未记录"},
                {title: "运行链接", key: "link",
                 render: (_v: unknown, r: TrainingInfo["items"][number]) => (
                   <LinkField link={r.link} label="打开运行" onNavigate={onNavigate} />
                 )},
              ]}
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function DataSectionView({
  data, onNavigate,
}: {
  data: DataInfo;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  return (
    <section id="model-sec-data" data-testid="data-section">
      <Card title="关联数据与来源摘要" extra={<Tag>{data.state}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Typography.Text type="secondary">数据准入按各数据集版本独立记录；仅摘要或跨项目引用不会伪造数据集跳转。</Typography.Text>
          {data.items.length === 0 ? (
            <Empty description={data.reasons.includes("DATASET_PROVENANCE_NOT_RECORDED") ? "未记录训练数据来源（外部预训练数据未知）" : "无关联数据记录"} />
          ) : (
            <Table
              size="small"
              rowKey={(r: DataInfo["items"][number], i?: number) => `${r.id ?? "digest-only"}-${r.digest ?? ""}-${i ?? 0}`}
              data-testid="data-table"
              dataSource={data.items}
              pagination={false}
              scroll={{x: 980}}
              columns={[
                {title: "数据集", key: "ds", width: 180, render: (_v: unknown, r: DataInfo["items"][number]) => r.id ? `${r.name ? r.name + " · " : ""}${r.id}` : "（仅摘要，ID 未解析）"},
                {title: "角色", dataIndex: "role", width: 120, render: (v: string | null) => v ?? "—"},
                {title: "版本", dataIndex: "revision", width: 80, render: (v: number | null) => v === null ? "—" : `r${v}`},
                {title: "摘要", key: "d", width: 120, render: (_v: unknown, r: DataInfo["items"][number]) => shortDigest(r.digest)},
                {title: "状态", dataIndex: "status", width: 170, render: (v: string) => <Tag color={v === "LINKED" ? "success" : v === "CROSS_PROJECT_REJECTED" ? "error" : "warning"}>{v}</Tag>},
                {title: "准入（该版本自报）", dataIndex: "admission", width: 130},
                {title: "链接与原因", key: "link", width: 260,
                 render: (_v: unknown, r: DataInfo["items"][number]) => <LinkField link={r.link} label="打开数据集" onNavigate={onNavigate} />},
              ]}
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function EvaluationSectionView({
  evaluation, onNavigate,
}: {
  evaluation: EvaluationInfo;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  return (
    <section id="model-sec-evaluation" data-testid="evaluation-section">
      <Card title="评测记录" extra={<Space size={4}><Tag>{evaluation.state}</Tag><Tag>quality_qualified=false</Tag></Space>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Typography.Text type="secondary">训练完成、评测完整度、质量状态与人工采用分别展示；自动指标或详情页不触发模型晋级。</Typography.Text>
          {evaluation.evaluation_digests.length > 0 && (
            <Typography.Text type="secondary">评测摘要引用：{evaluation.evaluation_digests.map(shortDigest).join("、")}</Typography.Text>
          )}
          {evaluation.items.length === 0 ? (
            <Empty description="尚无评测记录（不视为评测通过）" />
          ) : (
            <Table
              size="small"
              rowKey={(r: EvaluationInfo["items"][number], i?: number) => `${r.id ?? "ev"}-${i ?? 0}`}
              data-testid="evaluation-table"
              dataSource={evaluation.items}
              pagination={false}
              scroll={{x: 1000}}
              columns={[
                {title: "标识", dataIndex: "id", render: (v: string | null) => v ?? "未命名记录"},
                {title: "评测状态", dataIndex: "evaluation_status", render: (v: string) => <Tag>{v}</Tag>},
                {title: "质量状态", dataIndex: "quality_status",
                 render: (v: string) => <Tag color={v === "NEGATIVE" ? "error" : v === "POSITIVE" ? "warning" : "default"}>{v}</Tag>},
                {title: "同协议可比", key: "c", render: (_v: unknown, r: EvaluationInfo["items"][number]) => boolText(r.comparable)},
                {title: "指标（记录原值）", key: "m", render: (_v: unknown, r: EvaluationInfo["items"][number]) => <Typography.Text code>{jsonPreview(r.metrics, 140)}</Typography.Text>},
                {title: "详情链接", key: "link", width: 230,
                 render: (_v: unknown, r: EvaluationInfo["items"][number]) => <LinkField link={r.link} label="查看评测运行" onNavigate={onNavigate} />},
              ]}
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function VersionsSectionView({
  versions, onNavigate, onSelectRef,
}: {
  versions: VersionsInfo;
  onNavigate?: (href: string, link: LinkStatus) => void;
  onSelectRef?: (ref: VersionsInfo["items"][number]["ref"]) => void;
}) {
  return (
    <section id="model-sec-versions" data-testid="versions-section">
      <Card title={`版本历史（当前指针 revision: ${versions.current_revision ?? "未知"}）`} extra={<Tag>{versions.state}</Tag>}>
        {versions.items.length === 0 ? <Empty description="无版本记录" /> : (
          <Table
            size="small"
            rowKey={(r: VersionsInfo["items"][number]) => `${r.ref.id}@${r.ref.revision ?? r.ref.digest}`}
            data-testid="versions-table"
            dataSource={versions.items}
            pagination={false}
            scroll={{x: 960}}
            rowClassName={(r: VersionsInfo["items"][number]) => (r.is_requested ? "ant-table-row-selected" : "")}
            columns={[
              {title: "版本", key: "v", width: 80, render: (_v: unknown, r: VersionsInfo["items"][number]) => r.ref.revision === null ? "asset" : `r${r.ref.revision}`},
              {title: "标记", key: "flags", width: 180,
               render: (_v: unknown, r: VersionsInfo["items"][number]) => (
                 <Space size={2}>{r.is_current && <Tag color="success">当前</Tag>}{r.is_requested && <Tag color="blue" data-testid="version-requested-tag">正在查看</Tag>}</Space>
               )},
              {title: "模型 ID", dataIndex: "model_id", width: 170},
              {title: "类型", key: "k", width: 110, render: (_v: unknown, r: VersionsInfo["items"][number]) => kindLabel(r.artifact_kind)},
              {title: "源提交 / 版本", key: "c", width: 150, render: (_v: unknown, r: VersionsInfo["items"][number]) => r.commit ?? r.source_revision ?? "未记录"},
              {title: "修订摘要", key: "d", width: 120, render: (_v: unknown, r: VersionsInfo["items"][number]) => <Typography.Text code>{shortDigest(r.ref.digest)}</Typography.Text>},
              {title: "打开版本", key: "link", width: 160,
               render: (_v: unknown, r: VersionsInfo["items"][number]) => (
                 onSelectRef ? (
                   <Button size="small" type="link" data-testid={`open-version-${r.ref.revision ?? "asset"}`} onClick={() => onSelectRef(r.ref)}>查看该版本</Button>
                 ) : (
                   <LinkField link={r.link} label="查看该版本" onNavigate={onNavigate} />
                 )
               )},
            ]}
          />
        )}
      </Card>
    </section>
  );
}

export function TrialSectionView({
  trial, handlers, context, onNavigate,
}: {
  trial: TrialInfo;
  handlers?: ModelActionHandlers;
  context?: ModelActionContext;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  return (
    <section id="model-sec-trial" data-testid="trial-section">
      <Card title="试用（重载探针）与链接状态" extra={<Tag data-testid="trial-state-tag">{trial.state}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <Space wrap>
            <LinkField link={trial.link} label="发起试用/重载" actionKey="trial" handlers={handlers} context={context} onNavigate={onNavigate} dataTestId="trial-action-button" />
            <Typography.Text type="secondary">selected_model_qualified=false · 重载通过不等于选型或训练资格</Typography.Text>
          </Space>
          {trial.receipts.length > 0 && (
            <div data-testid="trial-receipts-list">
              {trial.receipts.map(r => (
                <Card key={r.receipt_digest} size="small" type="inner" title={`已校验试用回执 · ${shortDigest(r.receipt_digest)}`} style={{marginBottom: 8}}>
                  <Descriptions size="small" column={{xs: 1, md: 2}} items={[
                    {key: "rd", label: "receipt_digest", children: <Typography.Text code data-testid="trial-receipt-digest">{r.receipt_digest}</Typography.Text>},
                    {key: "mode", label: "执行模式", children: r.mode ?? "未标注（原始探针）"},
                    {key: "iso", label: "进程隔离", children: r.process_isolated === null ? "未验证" : (r.process_isolated ? "已验证新进程" : "非隔离进程 / 未满足隔离条件")},
                    {key: "pid", label: "server_pid / child_pid", children: `${r.server_pid ?? "—"} / ${r.child_pid ?? "—"}`},
                    {key: "logits", label: "logits_shape", children: r.logits_shape.join(" × ")},
                    {key: "fmt", label: "格式 / finite", children: `${r.format ?? "未知"} · finite=${String(r.finite)}`},
                  ]}/>
                  <details style={{marginTop: 6}}>
                    <summary>完整探针回执 JSON</summary>
                    <pre className="result-json">{JSON.stringify(r.receipt, null, 2)}</pre>
                  </details>
                </Card>
              ))}
            </div>
          )}
          {trial.rejected_receipts.length > 0 && (
            <Alert
              type="warning"
              showIcon
              data-testid="rejected-trial-receipts"
              message={`${trial.rejected_receipts.length} 条试用回执被拒绝作为当前模型证据`}
              description={
                <ul style={{margin: 0, paddingLeft: 18}}>
                  {trial.rejected_receipts.map((r, i) => (
                    <li key={i}>{r.reasons.join(", ")} {r.asset_id ? `（asset: ${shortDigest(r.asset_id)}）` : ""}</li>
                  ))}
                </ul>
              }
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function ExportSectionView({
  export: exp, handlers, context, onNavigate,
}: {
  export: ExportInfo;
  handlers?: ModelActionHandlers;
  context?: ModelActionContext;
  onNavigate?: (href: string, link: LinkStatus) => void;
}) {
  return (
    <section id="model-sec-export" data-testid="export-section">
      <Card title={`导出产物与链接状态（可用下载 ${exp.available_count}）`} extra={<Tag data-testid="export-state-tag">{exp.state}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          <LinkField link={exp.link} label="导出当前模型" actionKey="export" handlers={handlers} context={context} onNavigate={onNavigate} dataTestId="export-action-button" />
          {exp.items.length === 0 ? (
            <Empty description="尚无已登记的模型导出产物" />
          ) : (
            <Table
              size="small"
              rowKey="export_id"
              data-testid="export-table"
              dataSource={exp.items}
              pagination={false}
              scroll={{x: 1000}}
              columns={[
                {title: "导出 ID", dataIndex: "export_id", width: 160},
                {title: "产物摘要", key: "d", width: 120, render: (_v: unknown, r: ExportInfo["items"][number]) => shortDigest(r.artifact_digest)},
                {title: "产物状态", dataIndex: "artifact_status", width: 160,
                 render: (v: string) => <Tag color={v === "VERIFIED" ? "success" : v === "UNVERIFIED" ? "default" : "error"}>{v}</Tag>},
                {title: "回执/导出标志", key: "f", width: 130, render: (_v: unknown, r: ExportInfo["items"][number]) => `export=${r.export_verified} · receipt=${r.receipt_verified}`},
                {title: "受控下载链接与原因", key: "link", width: 280,
                 render: (_v: unknown, r: ExportInfo["items"][number]) => (
                   <LinkField link={r.link} label="下载/导出" actionKey="download" handlers={handlers} context={context} item={r}
                              onNavigate={onNavigate} dataTestId={`export-link-${r.export_id}`} />
                 )},
              ]}
            />
          )}
        </Space>
      </Card>
    </section>
  );
}

export function StructureComparisonView({comparison}: {comparison: StructureComparison}) {
  const cfgEntries = Object.entries(comparison.config);
  return (
    <section id="model-sec-comparison" data-testid="comparison-section">
      <Card title={`结构对照：${comparison.left.model_id} ↔ ${comparison.right.model_id}`}
            extra={<Tag color={comparison.comparable ? "success" : "warning"} data-testid="comparison-comparable-tag">{comparison.comparable ? "头部结构完整可比" : "部分不可比"}</Tag>}>
        <Space direction="vertical" size="small" style={{display: "flex"}}>
          {!comparison.comparable && (
            <Alert type="warning" showIcon data-testid="comparison-incomparable-alert"
                   message="两侧层参数并非全部可解析，总量差值保持未知（不补零）" description={comparison.reasons.join("、")} />
          )}
          <Descriptions size="small" column={{xs: 1, md: 3}} items={[
            {key: "l", label: "左侧存储元素", children: formatInt(comparison.stored_elements.left)},
            {key: "r", label: "右侧存储元素", children: formatInt(comparison.stored_elements.right)},
            {key: "d", label: "差值（右−左）", children: <Typography.Text strong data-testid="comparison-delta">{comparison.stored_elements.delta === null ? "未知（不补零）" : String(comparison.stored_elements.delta)}</Typography.Text>},
            {key: "f", label: "结构家族", children: `${comparison.family.left} ↔ ${comparison.family.right}（${comparison.family.same ? "相同" : "不同"}）`},
            {key: "m", label: "专家数 左/右", children: `${formatInt(comparison.moe.left_experts)} / ${formatInt(comparison.moe.right_experts)}`},
            {key: "q", label: "量化位宽 左/右", children: `${formatInt(comparison.quantization.left_bits)} / ${formatInt(comparison.quantization.right_bits)}`},
          ]}/>
          <details>
            <summary>配置字段对照（{cfgEntries.filter(([, c]) => c.changed === true).length} 项不同）</summary>
            <Table
              size="small"
              rowKey={(r: [string, ConfigFieldLike]) => r[0]}
              dataSource={cfgEntries}
              pagination={false}
              style={{marginTop: 8}}
              columns={[
                {title: "字段", key: "k", render: (_v: unknown, r: [string, ConfigFieldLike]) => r[0]},
                {title: "左", key: "l", render: (_v: unknown, r: [string, ConfigFieldLike]) => String(r[1].left ?? "未知")},
                {title: "右", key: "r", render: (_v: unknown, r: [string, ConfigFieldLike]) => String(r[1].right ?? "未知")},
                {title: "变化", key: "c", render: (_v: unknown, r: [string, ConfigFieldLike]) => (r[1].changed === null ? "未知" : r[1].changed ? "是" : "否")},
              ]}
            />
          </details>
          <Table
            size="small"
            rowKey={(r: ComparisonRowLike, i?: number) => `${r.index}-${r.left_module ?? ""}-${r.right_module ?? ""}-${i ?? 0}`}
            data-testid="comparison-layer-table"
            dataSource={comparison.layers.items}
            pagination={false}
            scroll={{x: 1080}}
            columns={[
              {title: "层索引", dataIndex: "index", width: 80},
              {title: "状态", dataIndex: "state", width: 100, render: (v: string) => <Tag color={v === "BOTH" ? "blue" : "orange"}>{v}</Tag>},
              {title: "左模块", dataIndex: "left_module", render: (v: string | null) => v ?? "—"},
              {title: "右模块", dataIndex: "right_module", render: (v: string | null) => v ?? "—"},
              {title: "左存储元素", dataIndex: "left_stored_elements", render: (v: number | null) => formatInt(v)},
              {title: "右存储元素", dataIndex: "right_stored_elements", render: (v: number | null) => formatInt(v)},
              {title: "元素差值（右−左）", dataIndex: "delta_stored_elements", render: (v: number | null) => formatInt(v)},
              {title: "左精度", dataIndex: "left_precision", render: (v: string | null) => v ?? "—"},
              {title: "右精度", dataIndex: "right_precision", render: (v: string | null) => v ?? "—"},
              {title: "精度变化", dataIndex: "dtypes_changed", render: (v: boolean | null) => boolText(v)},
            ]}
          />
          <Typography.Text type="secondary" style={{fontSize: 12}}>{comparison.parameter_note}</Typography.Text>
        </Space>
      </Card>
    </section>
  );
}

type ConfigFieldLike = {left: string | number | null; right: string | number | null; changed: boolean | null};
type ComparisonRowLike = {index: number; left_module: string | null; right_module: string | null};
