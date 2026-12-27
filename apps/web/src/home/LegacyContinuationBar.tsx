/**
 * R6 09C continuation banner & deep-link object loader for legacy / tool pages.
 *
 * Preserves and surfaces project, object (`run_id`/`plan_id`/`dataset_id`), filters
 * (`role`, `view_scope`, `eval_id`) and `returnTo` path from old links; provides
 * model / data / legacy-experience cross-jumps. All auto-fetches are GET on
 * project-scoped endpoints and verify project ownership — cross-project or unknown
 * objects surface explicit errors and never render foreign data or fake success.
 */
import {useEffect, useState} from "react";
import {Alert, Button, Card, Empty, Space, Spin, Tag, Typography} from "antd";
import {createDagExecutionClient, type DagExecutionClient, type DagPlanDetail} from "../api.ts";
import {classifyRunRecord} from "./objectiveSummary.ts";
import {buildExperienceAdvisorHref} from "./experienceEntry.ts";
import type {DeepLinkContext} from "./routeContinuation.ts";

const sharedDagClient = createDagExecutionClient();

export type PlanRevisionDeepLinkCardProps = {
  project: string;
  planId: string | null;
  planDigest?: string | null;
  revision: number | null;
  client?: Pick<DagExecutionClient, "dagPlan">;
  initialDetail?: DagPlanDetail | null;
  initialError?: string | null;
};

/**
 * Loads the exact pinned plan revision via dagPlan(project, planId, {revision}) and verifies
 * revision + plan_digest (and project_id). Never substitutes the latest revision on failure.
 */
export function PlanRevisionDeepLinkCard(props: PlanRevisionDeepLinkCardProps) {
  const {project, planId, planDigest, revision} = props;
  const client = props.client ?? sharedDagClient;
  const [detail, setDetail] = useState<DagPlanDetail | null>(props.initialDetail ?? null);
  const [error, setError] = useState<string | null>(props.initialError ?? null);
  const [loading, setLoading] = useState(!props.initialDetail && !props.initialError);

  useEffect(() => {
    if (props.initialDetail !== undefined || props.initialError !== undefined) return;
    if (!planId || revision === null) { setDetail(null); setError(null); setLoading(false); return; }
    const abort = new AbortController();
    setDetail(null);
    setError(null);
    setLoading(true);
    client.dagPlan(project, planId, {revision, signal: abort.signal}).then(d => {
      if (abort.signal.aborted) return;
      if (d.project_id !== project || d.revision !== revision) {
        setError(`返回归属或 revision 与请求不一致（返回 r${d.revision}，请求 r${revision}，未用其他版本顶替）`);
      } else if (planDigest && d.plan_digest.toLowerCase() !== planDigest.toLowerCase()) {
        setError(`返回 plan_digest 与深链 plan_digest 不一致（摘要校验失败，未展示可疑版本）`);
      } else {
        setDetail(d);
      }
    }).catch((e: unknown) => {
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e ?? "读取失败"));
    }).finally(() => {
      if (!abort.signal.aborted) setLoading(false);
    });
    return () => abort.abort();
  }, [client, project, planId, planDigest, revision, props.initialDetail, props.initialError]);

  if (!planId || revision === null) return null;
  const nodeCount = detail?.graph && Array.isArray(detail.graph.nodes) ? detail.graph.nodes.length : null;

  return (
    <Card size="small" title="深链指定计划版本（精确 revision 加载 · plan_digest 核对）" data-testid="plan-revision-deeplink-card">
      {loading && (
        <div role="status" data-testid="plan-revision-loading" style={{padding: "4px 0"}}>
          <Spin size="small"/> <Typography.Text type="secondary"> 正在按 revision={revision} 精确读取计划版本…</Typography.Text>
        </div>
      )}
      {!loading && error && (
        <Alert type="warning" showIcon message="深链指定计划版本未加载（未用最新版本顶替）" description={error} data-testid="plan-revision-error"/>
      )}
      {!loading && !error && detail && (
        <Space direction="vertical" size={6} style={{display: "flex"}}>
          <Space wrap size={4}>
            <Tag color="blue" data-testid="plan-revision-loaded-value">已加载精确版本 r{detail.revision}</Tag>
            <Tag>状态 {detail.state}</Tag>
            {nodeCount !== null && <Tag>节点 {nodeCount}</Tag>}
          </Space>
          <div style={{fontSize: 12, overflowWrap: "anywhere"}}>plan_id：<code>{detail.plan_id}</code>（r{detail.revision}）</div>
          <div style={{fontSize: 12, overflowWrap: "anywhere"}}>plan_digest：<code data-testid="plan-revision-digest">{detail.plan_digest}</code></div>
          <Typography.Text type="secondary" style={{fontSize: 12}} data-testid="plan-revision-note">
            本卡通过 dagPlan 按 revision={detail.revision} 精确请求并核对 plan_digest 一致。下方通用计划工作台按 plan_id 加载与选择版本，其当前版本以面板内显示为准；本卡不表示下方通用工作台已钉住 r{detail.revision}。
          </Typography.Text>
        </Space>
      )}
    </Card>
  );
}

export type LegacyContinuationBarProps = {
  project: string;
  page: string;
  ctx: DeepLinkContext;
  fetcher?: typeof fetch;
  initialRun?: Record<string, unknown> | null;
  initialRunError?: string | null;
  initialDataset?: Record<string, unknown> | null;
  initialDatasetError?: string | null;
};

function short(s: string | null | undefined, n = 20): string {
  if (!s) return "—";
  return s.length > n ? s.slice(0, n) + "…" : s;
}

function isObj(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

export function LegacyContinuationBar(props: LegacyContinuationBarProps) {
  const {project, page, ctx} = props;
  const encP = encodeURIComponent(project);

  const [run, setRun] = useState<Record<string, unknown> | null>(props.initialRun ?? null);
  const [runError, setRunError] = useState<string | null>(props.initialRunError ?? null);
  const [runLoading, setRunLoading] = useState(false);

  const [dataset, setDataset] = useState<Record<string, unknown> | null>(props.initialDataset ?? null);
  const [dsError, setDsError] = useState<string | null>(props.initialDatasetError ?? null);
  const [dsLoading, setDsLoading] = useState(false);

  const doFetch: typeof fetch = props.fetcher ?? ((input, init) => fetch(input, init));
  const wantRun = Boolean(ctx.runId) && ["runs", "artifacts", "generation", "evaluation"].includes(page);
  const wantDataset = Boolean(ctx.datasetId) && page === "data";

  useEffect(() => {
    if (!wantRun || !ctx.runId) { setRun(null); setRunError(null); return; }
    if (props.initialRun !== undefined || props.initialRunError !== undefined) return;
    const abort = new AbortController();
    setRun(null);
    setRunError(null);
    setRunLoading(true);
    (async () => {
      try {
        const res = await doFetch(`/api/v1/projects/${encP}/runs/${encodeURIComponent(ctx.runId!)}`, {
          method: "GET", signal: abort.signal, headers: {Accept: "application/json"},
        });
        const body: unknown = await res.json().catch(() => null);
        if (abort.signal.aborted) return;
        if (!res.ok || !isObj(body)) {
          setRunError(res.status === 404
            ? `HTTP 404：该运行不存在或不属于当前项目（拒绝跨项目展示，旧链接未冒充成功）`
            : `HTTP ${res.status}：运行读取失败`);
          return;
        }
        const pidField = typeof body.project_id === "string" ? body.project_id : null;
        if (pidField && pidField !== project) {
          setRunError("运行 project_id 与当前项目不一致（跨项目拒绝展示）");
          return;
        }
        setRun(body);
      } catch (e) {
        if (!abort.signal.aborted) setRunError(e instanceof Error ? e.message : "运行读取异常");
      } finally {
        if (!abort.signal.aborted) setRunLoading(false);
      }
    })();
    return () => abort.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantRun, ctx.runId, project, encP, props.fetcher]);

  useEffect(() => {
    if (!wantDataset || !ctx.datasetId) { setDataset(null); setDsError(null); return; }
    if (props.initialDataset !== undefined || props.initialDatasetError !== undefined) return;
    const abort = new AbortController();
    setDataset(null);
    setDsError(null);
    setDsLoading(true);
    (async () => {
      try {
        const res = await doFetch(`/api/v1/projects/${encP}/datasets/${encodeURIComponent(ctx.datasetId!)}`, {
          method: "GET", signal: abort.signal, headers: {Accept: "application/json"},
        });
        const body: unknown = await res.json().catch(() => null);
        if (abort.signal.aborted) return;
        if (!res.ok || !isObj(body)) {
          setDsError(res.status === 404
            ? "HTTP 404：该数据版本在当前项目不存在或属于其他项目（未展示其他项目数据）"
            : `HTTP ${res.status}：数据版本读取失败`);
          return;
        }
        const pidField = typeof body.project_id === "string" ? body.project_id : (typeof body.project === "string" ? body.project : null);
        if (pidField && pidField !== project) {
          setDsError("数据版本归属项目与当前项目不一致（跨项目拒绝展示）");
          return;
        }
        setDataset(body);
      } catch (e) {
        if (!abort.signal.aborted) setDsError(e instanceof Error ? e.message : "数据版本读取异常");
      } finally {
        if (!abort.signal.aborted) setDsLoading(false);
      }
    })();
    return () => abort.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantDataset, ctx.datasetId, project, encP, props.fetcher]);

  const runSummary = run ? classifyRunRecord(run, project) : null;
  const showCtxTags = Boolean(ctx.runId || ctx.planId || ctx.taskId || ctx.datasetId || ctx.role || ctx.evalId);

  return (
    <div style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 10, minWidth: 0, width: "100%"}} data-testid="tool-continuation-root">
      <div data-testid="tool-continuation-bar" style={{padding: "10px 12px", border: "1px solid #dfe7e8", borderRadius: 10, background: "#fbfcfc", minWidth: 0}}>
        <Space wrap size={[6, 6]}>
          <Button size="small" type="link" href={`#/projects/${encP}/home`} data-testid="tool-cross-home">返回工作台首页</Button>
          <Button size="small" type="link" href={`#/projects/${encP}/models`} data-testid="tool-cross-models">现代模型库</Button>
          <Button size="small" type="link" href={`#/projects/${encP}/datasets`} data-testid="tool-cross-datasets">现代数据集</Button>
          <Button size="small" type="link" href={`#/projects/${encP}/templates`}>训练模板</Button>
          <Button size="small" type="link" href={`#/projects/${encP}/plans`}>现代执行计划</Button>
          {page !== "artifacts" && <Button size="small" type="link" href={`#/legacy/artifacts/${encP}`} data-testid="tool-cross-legacy-experience">旧版内置经验库（非运行事实）</Button>}
          {ctx.returnTo && <Button size="small" href={ctx.returnTo} data-testid="deep-link-return-to">返回来源路径</Button>}
        </Space>
        {showCtxTags && (
          <div data-testid="tool-deep-link-context" style={{marginTop: 8, display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", fontSize: 12}}>
            <Typography.Text type="secondary" style={{fontSize: 12}}>旧深链已保留：</Typography.Text>
            {ctx.runId && <Tag data-testid="ctx-tag-run">运行 {short(ctx.runId)}</Tag>}
            {ctx.planId && <Tag data-testid="ctx-tag-plan">计划 {short(ctx.planId)}</Tag>}
            {ctx.taskId && <Tag>任务 {short(ctx.taskId)}</Tag>}
            {ctx.datasetId && <Tag data-testid="ctx-tag-dataset">数据对象 {short(ctx.datasetId)}</Tag>}
            {ctx.role && <Tag data-testid="ctx-tag-role">角色筛选 {ctx.role}</Tag>}
            {ctx.evalId && <Tag>评测 {short(ctx.evalId)}</Tag>}
            {ctx.viewScope === "plan" && <Tag>范围=计划内</Tag>}
          </div>
        )}
      </div>

      {ctx.experienceIntent && (
        <Alert type="info" showIcon data-testid="legacy-experience-continuation-alert"
          message="旧经验链接已接续到当前可用入口（非 404）"
          description={<Space direction="vertical" size={6} style={{display: "flex"}}>
            <span>本页展示既有「经验库与扩展 SDK」（EXPERIENCE_LIBRARY 内置种子经验库，非本项目 09A 运行事实；种子库 SCOPED_SUCCESS 不代表本项目模型达标）。09B 正式经验检索/建议/模板提取已挂载在训练模板页：</span>
            {buildExperienceAdvisorHref(project) && <div><Button size="small" type="link" style={{padding: 0}} href={buildExperienceAdvisorHref(project)!} data-testid="legacy-open-formal-experience-advisor">前往正式经验检索与提取面板</Button></div>}
          </Space>}/>
      )}

      {page === "runs" && ctx.planId && ctx.revision !== null && (
        <PlanRevisionDeepLinkCard project={project} planId={ctx.planId} planDigest={ctx.planDigest} revision={ctx.revision}/>
      )}

      {wantRun && (
        <Card size="small" title="深链目标运行（项目内归属校验 · 旧未知不标成功）" data-testid="deeplink-run-card">
          {runLoading && <div role="status"><Spin size="small"/> 正在按项目边界读取运行…</div>}
          {runError && <Alert type="error" showIcon message="深链运行未加载" description={runError} data-testid="deeplink-run-error"/>}
          {!runLoading && !runError && !runSummary && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="无可用运行记录"/>}
          {runSummary && !runError && (
            <Space direction="vertical" size={6} style={{display: "flex"}}>
              <div style={{display: "flex", flexWrap: "wrap", gap: 4}}>
                <Tag color={runSummary.statusColor} data-testid="deeplink-run-state-tag">{runSummary.statusLabel}</Tag>
                <Tag>{runSummary.qualityLabel}</Tag>
                <Tag>{runSummary.adoptionLabel}</Tag>
              </div>
              <div style={{fontSize: 12, overflowWrap: "anywhere"}}>
                <code>{runSummary.id}</code> · 已通过当前项目归属校验加载（深链对象已保留）
              </div>
              {runSummary.trainingLabel && <Typography.Text type="secondary" style={{fontSize: 12}}>{runSummary.trainingLabel}</Typography.Text>}
              {typeof run?.detail === "string" && run.detail && <Typography.Text type="secondary" style={{fontSize: 12}}>{run.detail}</Typography.Text>}
              <Space wrap>
                <Button size="small" href={runSummary.href}>在运行工作台打开</Button>
                <Button size="small" href={`#/legacy/artifacts/${encP}?run_id=${encodeURIComponent(runSummary.id)}`}>在产物页查看</Button>
              </Space>
            </Space>
          )}
        </Card>
      )}

      {wantDataset && (
        <Card size="small" title="深链目标数据集 / 版本（项目内归属校验）" data-testid="deeplink-dataset-card">
          {dsLoading && <div role="status"><Spin size="small"/> 正在按项目边界读取数据版本…</div>}
          {dsError && <Alert type="error" showIcon message="深链数据对象未加载" description={dsError} data-testid="deeplink-dataset-error"/>}
          {!dsLoading && !dsError && !dataset && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="无可用数据版本"/>}
          {dataset && !dsError && (() => {
            const rec = isObj(dataset.ref) ? dataset.ref : null;
            const dsId = String(dataset.id ?? dataset.version_id ?? rec?.id ?? ctx.datasetId ?? "");
            const name = String(dataset.name ?? dataset.title ?? dsId);
            const schema = String(dataset.schema_type ?? dataset.schema ?? "未声明");
            const admRaw = typeof dataset.data_admission === "string" && dataset.data_admission.trim() ? dataset.data_admission : null;
            const summaryObj = isObj(dataset.summary) ? dataset.summary : null;
            const rows = summaryObj && typeof summaryObj.rows === "number" ? summaryObj.rows
              : typeof dataset.row_count === "number" ? dataset.row_count
              : Array.isArray(dataset.preview) ? dataset.preview.length : null;
            return (
              <Space direction="vertical" size={6} style={{display: "flex"}}>
                <Space wrap size={4}>
                  <Typography.Text strong>{name}</Typography.Text>
                  <Tag>{schema}</Tag>
                  <Tag color="default" data-testid="deeplink-dataset-admission">{admRaw ? `数据准入 ${admRaw}` : "数据准入：未查询/未返回"}</Tag>
                </Space>
                <div style={{fontSize: 12, overflowWrap: "anywhere"}}>
                  对象 ID：<code>{dsId}</code>{dataset.version_id && dsId !== dataset.version_id ? ` · 版本 ${String(dataset.version_id)}` : ""}
                  {rows !== null ? ` · 条数 ${rows}` : ""}
                </div>
                <Typography.Text type="secondary" style={{fontSize: 12}}>
                  {admRaw
                    ? `已保留深链对象与筛选；data_admission=${admRaw} 来自后端返回原值，不因深链打开而自动准入或授权训练。`
                    : "深链详情响应未包含 data_admission 字段，且本卡未单独查询准入接口，因此如实标为未查询（不补写 UNKNOWN）。"}
                </Typography.Text>
                <Space wrap>
                  <Button size="small" href={`#/projects/${encP}/models`}>前往模型库</Button>
                  <Button size="small" href={`#/projects/${encP}/home`}>返回首页摘要</Button>
                </Space>
              </Space>
            );
          })()}
        </Card>
      )}
    </div>
  );
}
