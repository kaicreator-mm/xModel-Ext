/**
 * R6 09C formal homepage ObjectiveSummary dashboard (presentational + summary loader).
 *
 * Reads real existing APIs via `SummaryClient` in `useEffect` (zero fetch in SSR);
 * cross-project or failed sub-sources degrade per section with explicit notices.
 * Never mounts 09B ExperienceAdvisorPanel on home and never calls `/experience-advisor/*`
 * APIs on home; links to the formal panel mounted on the templates route when enabled.
 */
import {useEffect, useMemo, useState} from "react";
import {Alert, Button, Card, Col, Divider, Empty, Row, Space, Spin, Tag, Typography} from "antd";
import type {ObjectiveRecord, Project, Resource} from "../api.ts";
import {buildExperienceEntrySummary, buildObjectiveSummary, type ObjectiveSummary} from "./objectiveSummary.ts";
import {createSummaryHttpClient, type SummaryClient, type SummarySourcesData} from "./summaryClient.ts";

export type ObjectiveSummaryDashboardProps = {
  project: Project;
  objective: ObjectiveRecord | null;
  workspaceResources: Resource[];
  onNavigatePage: (page: "models" | "datasets" | "templates" | "plans" | "environments") => void;
  onFocusObjective: () => void;
  summaryClient?: SummaryClient;
  refreshNonce?: number;
  objectiveError?: string | null;
  objectiveLoading?: boolean;
  onRetryObjective?: () => void;
  initialSources?: SummarySourcesData | null;
  initialSummary?: ObjectiveSummary | null;
  experienceAdvisorAvailable?: boolean;
};

const sharedSummaryClient = createSummaryHttpClient();

function shortId(s: string | null | undefined, n = 16): string {
  if (!s) return "—";
  return s.length > n ? s.slice(0, n) + "…" : s;
}

function InlineRow({label, children}: {label: string; children: React.ReactNode}) {
  return (
    <div style={{display: "flex", flexWrap: "wrap", gap: "4px 8px", marginBottom: 6, alignItems: "baseline"}}>
      <Typography.Text type="secondary" style={{flexShrink: 0}}>{label}：</Typography.Text>
      <div style={{minWidth: 0, flex: "1 1 200px", overflowWrap: "anywhere"}}>{children}</div>
    </div>
  );
}

export function ObjectiveSummaryDashboard(props: ObjectiveSummaryDashboardProps) {
  const {project, objective, workspaceResources} = props;
  const client = props.summaryClient ?? sharedSummaryClient;
  const [sources, setSources] = useState<SummarySourcesData | null>(props.initialSources ?? null);
  const [loading, setLoading] = useState(!props.initialSources && !props.initialSummary);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [lastLoadedProject, setLastLoadedProject] = useState<string | null>(props.initialSources || props.initialSummary ? project.id : null);

  useEffect(() => {
    const abort = new AbortController();
    setLoading(true);
    client.loadSources(project.id, {signal: abort.signal})
      .then(data => {
        if (abort.signal.aborted) return;
        setSources(data);
        setLastLoadedProject(project.id);
      })
      .catch(() => {
        // loadSources settles per-section; only unexpected catastrophic errors land here.
      })
      .finally(() => {
        if (!abort.signal.aborted) setLoading(false);
      });
    return () => abort.abort();
  }, [client, project.id, reloadNonce, props.refreshNonce]);

  const summary = useMemo<ObjectiveSummary | null>(() => {
    if (props.initialSummary) return props.initialSummary;
    if (!sources || (lastLoadedProject !== project.id)) return null;
    return buildObjectiveSummary({
      projectId: project.id,
      projectName: project.name,
      domainFallback: project.domain,
      workspaceResources,
      objective,
      candidateOverview: sources.candidateOverview,
      adoptedDetail: sources.adoptedDetail,
      modelSummaries: sources.modelSummaries,
      evaluationRuns: sources.evaluationRuns,
      plans: sources.plans,
      runs: sources.runs,
      planRunStates: sources.planRunStates ?? null,
      environments: sources.environments,
      deviceMonitors: sources.deviceMonitors,
      errors: props.objectiveError ? {...sources.errors, objective: props.objectiveError} : sources.errors,
      objectiveLoading: props.objectiveLoading,
    });
  }, [props.initialSummary, sources, lastLoadedProject, project.id, project.name, project.domain, workspaceResources, objective, props.objectiveError, props.objectiveLoading]);

  const reload = () => setReloadNonce(n => n + 1);
  const handleRetryObjective = () => {
    // App's onRetryObjective increments App revision, which re-fetches client.objective AND
    // passes new refreshNonce down here (also refreshing local sources). Fallback if absent.
    if (props.onRetryObjective) props.onRetryObjective();
    else reload();
  };
  const pidEnc = encodeURIComponent(project.id);

  return (
    <div data-testid="objective-summary-dashboard" style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 16, width: "100%", minWidth: 0}}>
      <Card
        size="small"
        title="首页总览 · ObjectiveSummary（同源真实状态组合，各维度分列）"
        data-testid="objective-summary-card"
        extra={<Space wrap size={4}>
          {loading && sources && <Typography.Text type="secondary" style={{fontSize: 12}}>正在刷新…</Typography.Text>}
          <Button size="small" onClick={reload} loading={loading} data-testid="summary-reload-btn">刷新摘要</Button>
        </Space>}
      >
        {loading && !summary ? (
          <div role="status" data-testid="summary-loading" style={{padding: "8px 0"}}>
            <Spin size="small"/> <Typography.Text type="secondary"> 正在读取目标采纳、对照、计划与 GPU/阻塞状态（未知项不补零、未运行不标成功）…</Typography.Text>
          </div>
        ) : summary ? (
          <Space direction="vertical" size={4} style={{display: "flex"}}>
            <Typography.Text type="secondary" style={{fontSize: 12}}>
              项目：{summary.projectName} · 首页刷新/项目切换后自动重读；最佳已采用模型只认显式手工采纳；经验入口跳转正式面板（首页不预取经验数据）。
            </Typography.Text>
          </Space>
        ) : (
          <Typography.Text type="secondary">摘要尚未加载。</Typography.Text>
        )}
      </Card>

      {!summary ? null : <>
        {/* Row 1: Objective + Next actions */}
        <Row gutter={[16, 16]}>
          <Col xs={24} xl={12}>
            <Card size="small" title="目标（Objective）" extra={<Tag color={summary.objective.persisted ? "blue" : "default"} data-testid="objective-state-tag">{(summary.objective.loading || props.objectiveLoading) ? "目标读取中" : summary.objective.stateLabel}</Tag>} data-testid="summary-objective-card" style={{height: "100%"}}>
              <Space direction="vertical" size={8} style={{display: "flex"}}>
                {(summary.objective.loading || props.objectiveLoading) ? (
                  <div role="status" data-testid="objective-summary-loading" style={{padding: "10px 0"}}>
                    <Spin size="small"/> <Typography.Text type="secondary"> 正在读取当前项目目标（加载完成后自动展示；加载中不显示错误与重试）…</Typography.Text>
                  </div>
                ) : (
                  <>
                    {summary.objective.verified ? null : (
                      <Alert type="warning" showIcon message={summary.objective.stateLabel} description={summary.objective.errorNote ?? undefined} data-testid="summary-objective-error" style={{fontSize: 12}}/>
                    )}
                    <Typography.Text strong data-testid="objective-summary-text">{summary.objective.summaryText}</Typography.Text>
                    <InlineRow label="语言方向">{summary.objective.languages.join(", ") || (summary.objective.verified ? "未指定" : "未知")}</InlineRow>
                    <InlineRow label="领域">{summary.objective.domain}</InlineRow>
                    <InlineRow label="部署目标">{summary.objective.deployment}</InlineRow>
                    <InlineRow label="质量优先级">{summary.objective.qualityPriorities.join(", ") || (summary.objective.verified ? "未指定" : "未知")}</InlineRow>
                    <InlineRow label="目标版本">{summary.objective.verified ? `版本 r${summary.objective.revision} · 状态 ${summary.objective.state} · ${summary.objective.digest ? `digest ${shortId(summary.objective.digest, 12)}` : "尚未持久化摘要"}` : "摘要未知（不展示旧值或其他项目版本）"}</InlineRow>
                    <Space wrap>
                      {summary.objective.verified ? (
                        <Button size="small" type="primary" onClick={props.onFocusObjective} data-testid="summary-edit-objective-btn">
                          {summary.objective.persisted ? "编辑目标版本" : "去完善目标表单"}
                        </Button>
                      ) : (
                        <Button size="small" data-testid="summary-retry-objective-btn" onClick={handleRetryObjective}>重新读取目标</Button>
                      )}
                    </Space>
                  </>
                )}
              </Space>
            </Card>
          </Col>
          <Col xs={24} xl={12}>
            <Card size="small" title="下一步操作（ObjectiveSummary → 下一步操作）" data-testid="summary-next-actions" style={{height: "100%"}}>
              <div data-testid="next-actions-list" style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 10}}>
                {summary.nextActions.slice(0, 5).map((a, idx) => (
                  <div key={a.id} data-testid={`next-action-${a.id}`} style={{padding: "8px 10px", border: "1px solid #e6efee", borderRadius: 8, minWidth: 0}}>
                    <div style={{marginBottom: 4}}>
                      {a.kind === "navigate_hash" && a.href ? (
                        <Button type={idx === 0 ? "primary" : "default"} size="small" href={a.href}>{a.title}</Button>
                      ) : a.kind === "navigate_page" && a.page ? (
                        <Button type={idx === 0 ? "primary" : "default"} size="small"
                          onClick={() => props.onNavigatePage(a.page as "models" | "datasets" | "templates" | "plans" | "environments")}>
                          {a.title}
                        </Button>
                      ) : a.kind === "retry_objective" ? (
                        <Button type={idx === 0 ? "primary" : "default"} size="small" onClick={handleRetryObjective}>{a.title}</Button>
                      ) : (
                        <Button type={idx === 0 ? "primary" : "default"} size="small" onClick={props.onFocusObjective}>{a.title}</Button>
                      )}
                    </div>
                    <Typography.Text type="secondary" style={{fontSize: 12, display: "block", overflowWrap: "anywhere"}}>{a.reason}</Typography.Text>
                  </div>
                ))}
              </div>
            </Card>
          </Col>
        </Row>

        {/* Row 2: Adopted model + Comparison */}
        <Row gutter={[16, 16]}>
          <Col xs={24} xl={12}>
            <Card size="small" title="最佳已采用模型（仅显式手工采纳）" data-testid="summary-adopted-card" style={{height: "100%"}}>
              {sources?.errors.adoption ? <Alert type="warning" showIcon message="候选/采纳状态读取失败" description={sources.errors.adoption} style={{marginBottom: 12}}/> : null}
              <Space direction="vertical" size={8} style={{display: "flex"}}>
                {!summary.adoptedModel.present ? (
                  <>
                    <Typography.Text strong style={{fontSize: 16}} data-testid="adopted-model-none">{summary.adoptedModel.headline}</Typography.Text>
                    <Tag color={summary.adoptedModel.verified ? "default" : "warning"}>{summary.adoptedModel.verified ? "当前槽位无生效采纳" : "未核实 / 读取异常（未当作无模型成功态）"}</Tag>
                  </>
                ) : (
                  <>
                    <Space wrap size={4}>
                      <Typography.Text strong style={{fontSize: 16}} data-testid="adopted-model-name">{summary.adoptedModel.label}</Typography.Text>
                      <Tag color="blue">手工采纳</Tag>
                      <Tag>slot={summary.adoptedModel.slot}</Tag>
                      <Tag>seq {summary.adoptedModel.adoptionSeq}</Tag>
                    </Space>
                    <InlineRow label="模型标识">{summary.adoptedModel.modelId} · 版本 r{summary.adoptedModel.ref?.revision ?? "?"}</InlineRow>
                    {summary.adoptedModel.ref?.digest && <InlineRow label="digest"><code style={{wordBreak: "break-all"}}>{summary.adoptedModel.ref.digest}</code></InlineRow>}
                    <InlineRow label="生效采纳槽位">{summary.adoptedModel.adoptedSlots.join(", ")}</InlineRow>
                    {(summary.adoptedModel.precision || summary.adoptedModel.artifactKind) && (
                      <Space wrap size={4}>
                        {summary.adoptedModel.precision && <Tag>{summary.adoptedModel.precision}</Tag>}
                        {summary.adoptedModel.artifactKind && <Tag>{summary.adoptedModel.artifactKind}</Tag>}
                      </Space>
                    )}
                    {summary.adoptedModel.baseLabel && <InlineRow label="派生基座">{summary.adoptedModel.baseLabel}</InlineRow>}
                    <Space wrap size={4}>
                      <Tag color="default">手机实机可用：{summary.adoptedModel.mobileUsable ? "已声明" : `未验证（mobile_usable=${String(summary.adoptedModel.mobileUsable)}）`}</Tag>
                      <Tag color="default">质量资格：{summary.adoptedModel.qualityQualified ? "已声明" : "未确认（quality_qualified=false）"}</Tag>
                    </Space>
                    <div style={{fontSize: 12, color: "#555", overflowWrap: "anywhere"}}>
                      {summary.adoptedModel.metrics.length
                        ? summary.adoptedModel.metrics.map(m => `${m.key}=${m.value}`).join(" · ")
                        : "无指标摘要"}
                    </div>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>{summary.adoptedModel.metricsNote}</Typography.Text>
                    {summary.adoptedModel.note && <div style={{fontSize: 12}}>采纳备注：{summary.adoptedModel.note}</div>}
                  </>
                )}
                <Typography.Text type="secondary" style={{fontSize: 12}}>{summary.adoptedModel.reason}</Typography.Text>
                <Alert type="info" showIcon message={summary.adoptedModel.boundaryNote} style={{fontSize: 12}}/>
                {sources?.errors.models && <Typography.Text type="warning" style={{fontSize: 12}}>模型名称映射部分不可用（{sources.errors.models}），已回退候选列表标签或摘要标识。</Typography.Text>}
                <Space wrap>
                  {summary.adoptedModel.detailHref && (
                    <Button size="small" type="primary" href={summary.adoptedModel.detailHref} data-testid="open-adopted-detail-btn">查看模型详情（含返回路径）</Button>
                  )}
                  <Button size="small" href={`#/projects/${pidEnc}/models`} data-testid="adopted-go-models-btn">模型库与候选采纳</Button>
                  <Button size="small" href={`?source=library&scenario=bidirectional_improve#/legacy/evaluation/${pidEnc}`}>08A 独立评测选优</Button>
                </Space>
              </Space>
            </Card>
          </Col>

          <Col xs={24} xl={12}>
            <Card size="small" title="对照与基线保留（08A Decision / adoption 分离）" data-testid="summary-comparison-card" style={{height: "100%"}}>
              <Space direction="vertical" size={8} style={{display: "flex"}}>
                <Alert
                  type={!summary.comparison.available ? "info" : summary.comparison.keepBaseline ? "warning" : "info"}
                  showIcon
                  message={<span data-testid="keep-baseline-banner">{summary.comparison.keepBaselineBanner}</span>}
                  description={summary.comparison.keepBaselineReason}
                />
                {summary.comparison.available ? (
                  <>
                    <InlineRow label="对照编号"><code style={{wordBreak: "break-all"}}>{shortId(summary.comparison.evaluationId, 28)}</code></InlineRow>
                    <InlineRow label="outcome / decision">
                      <Space wrap size={4}>
                        <Tag>{summary.comparison.outcome}</Tag>
                        <Tag color={summary.comparison.keepBaseline ? "default" : "blue"}>{summary.comparison.decision}</Tag>
                        <Typography.Text type="secondary" style={{fontSize: 12}}>{summary.comparison.outcomeLabel} · {summary.comparison.decisionLabel}</Typography.Text>
                      </Space>
                    </InlineRow>
                    <InlineRow label="协议可比 / 采纳状态">comparable={summary.comparison.comparable === null ? "未知" : String(summary.comparison.comparable)} · adoption={summary.comparison.adoption}</InlineRow>
                    {summary.comparison.baselineLabel && <InlineRow label="对照基线模型">{summary.comparison.baselineLabel}</InlineRow>}
                    {summary.comparison.recommendedLabel && (
                      <InlineRow label="指标推荐候选（未采纳）"><span data-testid="recommended-candidate-label">{summary.comparison.recommendedLabel}</span></InlineRow>
                    )}
                    {summary.comparison.keepBaseline && summary.comparison.retainedLabel && (
                      <InlineRow label="当前保留基线"><span data-testid="retained-model-label">{summary.comparison.retainedLabel}</span></InlineRow>
                    )}
                    <Space wrap size={4}>
                      <Tag color={summary.comparison.containsFixtureEvidence ? "orange" : "default"}>{summary.comparison.evidenceLabel}</Tag>
                    </Space>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>real_comet={summary.comparison.realComet} · real_gpu={summary.comparison.realGpu} · 基座替换 base_replaced=false</Typography.Text>
                  </>
                ) : (
                  <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={summary.comparison.unavailableReason ? "08A 评测记录读取失败（不推断候选优于基线）" : "尚无 08A 独立评测对照记录（未运行不标成功）"} />
                )}
                <Typography.Text type={summary.objective.comparatorCrossProject ? "danger" : "secondary"} style={{fontSize: 12}}>{summary.objective.comparatorNote}</Typography.Text>
                <Space wrap>
                  <Button size="small" href={summary.comparison.detailHref} data-testid="open-comparison-detail-btn">打开 08A 评测详情</Button>
                  <Button size="small" href={`?source=library&scenario=bidirectional_improve#/legacy/evaluation/${pidEnc}`}>发起模型对照</Button>
                </Space>
              </Space>
            </Card>
          </Col>
        </Row>

        {/* Row 3: GPU & blockers + Recent plans/runs */}
        <Row gutter={[16, 16]}>
          <Col xs={24} xl={12}>
            <Card size="small" title="GPU 与阻塞（07A/07C 快照与队列 / 运行交接）" data-testid="summary-gpu-card" style={{height: "100%"}}>
              <Space direction="vertical" size={8} style={{display: "flex"}}>
                <Space wrap size={4}>
                  <Tag>{summary.gpu.state}</Tag>
                  <Tag color={summary.gpu.stateColor} data-testid="gpu-state-label">{summary.gpu.stateLabel}</Tag>
                </Space>
                <Typography.Text type="secondary" style={{fontSize: 12}}>{summary.gpu.note}</Typography.Text>
                {summary.gpu.items.length > 0 && (
                  <div data-testid="gpu-environment-list">
                    {summary.gpu.items.slice(0, 3).map(e => (
                      <div key={e.id} style={{padding: "6px 0", borderBottom: "1px dashed #eef2f2"}}>
                        <Space wrap size={4}>
                          <Typography.Text strong style={{fontSize: 13}}>{e.name}</Typography.Text>
                          <Tag color={e.statusColor}>{e.statusLabel}</Tag>
                        </Space>
                        <div style={{fontSize: 12, color: "#555", overflowWrap: "anywhere"}}>
                          {e.gpuNames.length ? e.gpuNames.join("、") : "未观测到 GPU 型号"} · transport={e.transport}
                        </div>
                        {e.reasons.length > 0 && <div style={{fontSize: 12, color: "#8a5a00", overflowWrap: "anywhere"}}>{e.reasons.slice(0, 2).join("；")}</div>}
                      </div>
                    ))}
                  </div>
                )}
                {summary.gpu.deviceMonitors.map(dm => (
                  <div key={dm.deviceUuid} data-testid="gpu-device-monitor" style={{fontSize: 12, overflowWrap: "anywhere"}}>
                    <Tag>07C 设备 {shortId(dm.deviceUuid, 14)}</Tag>
                    {dm.error ? (
                      <Typography.Text type="warning">监控读取失败：{dm.error}</Typography.Text>
                    ) : (
                      <Typography.Text type="secondary">
                        {dm.idle === null ? "空闲状态未知" : dm.idle ? "设备空闲" : "设备租约占用中"} · {dm.idleReasonLabel} · 队列 {dm.queuedCount ?? "未知"} / 本项目排队 {dm.projectQueuedCount ?? "未知"} · 运行中 {dm.runningCount}
                      </Typography.Text>
                    )}
                  </div>
                ))}
                {workspaceResources.length > 0 && (
                  <Typography.Text type="secondary" style={{fontSize: 12}}>
                    服务租约快照（原样）：{workspaceResources.map(r => `${r.device}=${r.state}`).join(" · ")}
                  </Typography.Text>
                )}
                <Divider style={{margin: "6px 0"}}/>
                <div style={{display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 8}}>
                  <Typography.Text strong>阻塞与关注项（共 {summary.blockerTotalCount} 项 · 阻塞 {summary.blockingCount} 项）</Typography.Text>
                  <Button size="small" type="link" href={`#/projects/${pidEnc}/environments`}>训练环境详情</Button>
                </div>
                {summary.blockers.length === 0 ? (
                  <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="摘要范围内未发现已知阻塞（不代表外部服务或实机资格已全部验证）" />
                ) : (
                  <div data-testid="summary-blocker-list" style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 8}}>
                    {summary.blockers.slice(0, 6).map(b => (
                      <div key={b.id} data-testid="summary-blocker-item" style={{padding: "8px 10px", background: b.severity === "blocking" ? "#fff2f0" : b.severity === "warning" ? "#fffbe6" : "#f6f9ff", borderRadius: 8, minWidth: 0}}>
                        <Space wrap size={4} style={{marginBottom: 2}}>
                          <Tag color={b.severity === "blocking" ? "red" : b.severity === "warning" ? "orange" : "blue"}>{b.severityLabel}</Tag>
                          <Typography.Text strong style={{fontSize: 13}}>{b.title}</Typography.Text>
                        </Space>
                        <div style={{fontSize: 12, color: "#555", overflowWrap: "anywhere"}}>{b.detail}</div>
                        <div style={{marginTop: 4}}>
                          {b.href ? (
                            <Button size="small" type="link" style={{padding: 0}} href={b.href}>{b.hrefLabel ?? "去处理"}</Button>
                          ) : b.id === "objective-draft" ? (
                            <Button size="small" type="link" style={{padding: 0}} onClick={props.onFocusObjective}>去完善目标</Button>
                          ) : b.id === "objective-unknown" ? (
                            <Button size="small" type="link" style={{padding: 0}} onClick={handleRetryObjective}>重新读取目标与摘要</Button>
                          ) : null}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
                {summary.blockerTotalCount > 6 && <Typography.Text type="secondary" style={{fontSize: 12}}>仅显示前 6 项；其余请打开计划/环境页查看。</Typography.Text>}
              </Space>
            </Card>
          </Col>

          <Col xs={24} xl={12}>
            <Card size="small" title="最近计划与运行（预检、执行、质量、采纳分别记录）" data-testid="summary-plans-card" style={{height: "100%"}}>
              <Space direction="vertical" size={8} style={{display: "flex"}}>
                <Typography.Text strong>最近计划（05C 固定计划）</Typography.Text>
                {sources?.errors.plans ? <Alert type="warning" showIcon message="计划列表读取失败" description={sources.errors.plans}/> : summary.recentPlans.length === 0 ? (
                  <div data-testid="recent-plans-empty"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="尚无固定计划（可在模板页生成并显式预检）"/></div>
                ) : (
                  <div data-testid="recent-plans-list" style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 8}}>
                    {summary.recentPlans.map(p => (
                      <div key={p.planDigest} data-testid="summary-plan-row" data-plan-digest={p.planDigest} style={{padding: "8px 10px", border: "1px solid #eef2f2", borderRadius: 8, minWidth: 0}}>
                        <Space wrap size={4}>
                          <code style={{fontSize: 12, wordBreak: "break-all"}}>{shortId(p.planId, 20)}</code>
                          <Tag>r{p.revision}</Tag>
                          <Tag color={p.preflightState === "READY" ? "blue" : p.preflightBlocked ? "orange" : "default"}>预检 {p.preflightState}</Tag>
                        </Space>
                        <div style={{fontSize: 11, color: "#888", marginTop: 2, overflowWrap: "anywhere"}}>plan_digest {shortId(p.planDigest, 20)}</div>
                        <div style={{fontSize: 12, color: "#666", marginTop: 4}}>
                          {p.taskType ? `任务类型 ${p.taskType} · ` : ""}
                          {p.latestRun ? <>最近运行：<Tag color={p.latestRun.statusColor}>{p.latestRun.statusLabel}</Tag></> : p.hasRuns === false ? "尚未派发运行（已核验该计划运行列表为空）" : (p.runCheckNote || "运行状态未确认（不断言未派发）")}
                        </div>
                        <Space wrap size={4} style={{marginTop: 4}}>
                          <Button size="small" type="link" style={{padding: 0}} href={p.planHref}>查看计划版本 r{p.revision} 快照</Button>
                          {p.latestRun && <Button size="small" type="link" style={{padding: 0}} href={p.latestRun.href}>最近运行详情</Button>}
                          {summary.experience.advisorEnabled && p.experienceHref ? (
                            <Button size="small" type="link" style={{padding: 0}} href={p.experienceHref} data-testid="plan-experience-entry-btn" data-plan-id={p.planId}>计划内经验</Button>
                          ) : (
                            <Button size="small" type="link" style={{padding: 0}} disabled data-testid="plan-experience-entry-btn" data-plan-id={p.planId}>计划内经验（暂不可用）</Button>
                          )}
                        </Space>
                      </div>
                    ))}
                  </div>
                )}
                <Divider style={{margin: "6px 0"}}/>
                <Typography.Text strong>最近运行（执行状态与质量/采纳分列，旧未知不标成功）</Typography.Text>
                {sources?.errors.runs ? <Alert type="warning" showIcon message="运行列表读取失败" description={sources.errors.runs + "（读取失败不等于无运行或成功）"}/> : summary.recentRuns.length === 0 ? (
                  <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="尚无运行记录（未运行不标成功）"/>
                ) : (
                  <div data-testid="recent-runs-list" style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 8}}>
                    {summary.recentRuns.map(r => (
                      <div key={r.id} data-testid="summary-run-row" style={{padding: "8px 10px", background: "#fafcfc", borderRadius: 8, minWidth: 0}}>
                        <div style={{display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center"}}>
                          <Tag color={r.statusColor}>{r.statusLabel}</Tag>
                          <Tag>{r.qualityLabel}</Tag>
                          <Tag>{r.adoptionLabel}</Tag>
                        </div>
                        <div style={{fontSize: 12, color: "#666", marginTop: 4, overflowWrap: "anywhere"}}>
                          <code>{shortId(r.id, 24)}</code>{r.trainingLabel ? ` · ${r.trainingLabel}` : ""}{!r.isDag ? " · 旧工程运行记录" : ""}
                        </div>
                        <Button size="small" type="link" style={{padding: 0, marginTop: 2}} href={r.href}>打开该运行</Button>
                      </div>
                    ))}
                  </div>
                )}
              </Space>
            </Card>
          </Col>
        </Row>

        {/* Row 4: Experience status (formal panel route bridge) + cross-navigation */}
        <Row gutter={[16, 16]}>
          <Col xs={24} xl={12}>
            {(() => {
              const exp = props.experienceAdvisorAvailable === false
                ? buildExperienceEntrySummary(project.id, {advisorAvailable: false})
                : summary.experience;
              return (
                <Card size="small" title="经验（09B 正式入口与旧版种子库分列）" data-testid="summary-experience-card" style={{height: "100%"}}>
                  <Space direction="vertical" size={8} style={{display: "flex"}}>
                    <Space wrap size={4}>
                      <Tag color={exp.advisorEnabled ? "blue" : "warning"} data-testid="experience-advisor-status-tag">{exp.advisorBadge}</Tag>
                      <Typography.Text strong>{exp.advisorTitle}</Typography.Text>
                    </Space>
                    <Typography.Text type="secondary" style={{fontSize: 13}}>{exp.advisorDetail}</Typography.Text>
                    <div>
                      {exp.advisorEnabled && exp.advisorHref ? (
                        <Button type="primary" href={exp.advisorHref} data-testid="experience-advisor-entry-btn">打开经验检索与提取（正式面板）</Button>
                      ) : (
                        <Button disabled data-testid="experience-advisor-entry-btn">经验检索与提取（暂不可用）</Button>
                      )}
                    </div>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>{exp.ledgerNote}</Typography.Text>
                    <Divider style={{margin: "4px 0"}}/>
                    <Space direction="vertical" size={6} style={{display: "flex"}}>
                      <Button href={exp.legacyLibraryHref} data-testid="legacy-experience-library-btn">{exp.legacyLibraryLabel}</Button>
                      <Typography.Text type="secondary" style={{fontSize: 12}}>{exp.legacyLibraryBoundary}</Typography.Text>
                    </Space>
                  </Space>
                </Card>
              );
            })()}
          </Col>
          <Col xs={24} xl={12}>
            <Card size="small" title="模型 / 数据 / 经验互跳与业务入口" data-testid="summary-cross-nav-card" style={{height: "100%"}}>
              <Space direction="vertical" size={10} style={{display: "flex"}}>
                <Typography.Text type="secondary" style={{fontSize: 12}}>一级入口与经验入口互相可达；旧深链在目标页保留项目、对象、筛选与返回路径。正式经验入口跳转当前项目训练模板页的 ExperienceAdvisorPanel，旧版种子库单独标注。</Typography.Text>
                <Space wrap size={[8, 8]}>
                  <Button type="primary" href={`#/projects/${pidEnc}/models`} data-testid="cross-link-models">模型库</Button>
                  <Button type="primary" href={`#/projects/${pidEnc}/datasets`} data-testid="cross-link-datasets">数据集</Button>
                  <Button href={`#/projects/${pidEnc}/templates`} data-testid="cross-link-templates">训练模板</Button>
                  <Button href={`#/projects/${pidEnc}/plans`} data-testid="cross-link-plans">执行计划</Button>
                  <Button href={`#/projects/${pidEnc}/environments`} data-testid="cross-link-environments">训练环境</Button>
                  <Button href={summary.experience.legacyLibraryHref} data-testid="cross-link-legacy-experience">旧版经验库（种子库）</Button>
                </Space>
                <Space wrap size={[8, 8]}>
                  <Button size="small" href={`?source=library&scenario=bidirectional_improve#/legacy/evaluation/${pidEnc}`}>08A 模型对照（旧入口）</Button>
                  <Button size="small" href={`#/legacy/data/${pidEnc}`}>旧版数据导入与筛选</Button>
                  {summary.experience.advisorEnabled && summary.experience.advisorHref && props.experienceAdvisorAvailable !== false ? (
                    <Button size="small" href={summary.experience.advisorHref} data-testid="cross-link-experience-advisor">全局经验检索（正式面板）</Button>
                  ) : (
                    <Button size="small" disabled data-testid="cross-link-experience-advisor">全局经验检索（暂不可用）</Button>
                  )}
                </Space>
              </Space>
            </Card>
          </Col>
        </Row>
      </>}
    </div>
  );
}
