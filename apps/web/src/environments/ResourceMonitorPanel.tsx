/**
 * R6 07C formal standalone resource monitoring & ETA components.
 *
 * Official component module (NOT a demo page). RunWorkbench / EnvironmentPanel
 * integration is owned by the coordinator; this file never imports or edits them.
 *
 * ---------------------------------------------------------------------------
 * Mounting instructions (for main session integration, all props read-only):
 *
 * 1) RunWorkbench task detail — zero new endpoints required (uses existing
 *    DagTaskDetail + optional run / environmentDetail already loaded by 06B):
 *
 *      import {ResourceEtaPanel} from "./environments";
 *      // Inside task detail card (alongside 指标曲线 / 环境卡片):
 *      <ResourceEtaPanel
 *        projectId={project}
 *        taskDetail={td}
 *        environmentDetail={state.environmentDetail}
 *        nowSeconds={Math.floor(Date.now() / 1000)}
 *        title="资源监控与预计剩余时间（07C）"
 *      />
 *    When main session also has live worker telemetry samples / 07B history, pass
 *    `samples={...}` and `history={...}` (and `context` overrides for target
 *    input_length / batch_size / total_units) to get calibrated ETA ranges; with
 *    insufficient samples the component intentionally shows UNKNOWN.
 *
 * 2) Job by 07B job_id via HTTP (recommended once endpoint is wired):
 *
 *      const resourceClient = createResourceEtaClient(); // from ./environments
 *      <ResourceEtaPanel projectId={project} jobId={jobId} client={resourceClient} />
 *
 * 3) Environment / device detail — 07B device_status idle reason + per-job ETA:
 *
 *      <ResourceMonitorPanel projectId={project} deviceUuid={deviceUuid} client={resourceClient} />
 *
 * 4) Pure telemetry -> ETA range (local TS mirror of recovery.py, no network):
 *
 *      <ResourceEtaPanel projectId={projectId} telemetry={telemetryDict} nowSeconds={now} />
 *
 * Endpoints for option 2 / 3 (wired in formal `create_app`):
 *   GET  /api/v1/projects/{pid}/jobs/{job_id}/resource-eta
 *   GET  /api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor
 *   POST /api/v1/projects/{pid}/resource-eta/estimate   (body = telemetry dict)
 * Backend functions (already in workflow/recovery.py):
 *   collect_job_resource_eta / collect_job_telemetry / estimate_resource_eta /
 *   collect_device_resource_monitor
 * ---------------------------------------------------------------------------
 */

import {useEffect, useMemo, useRef, useState} from "react";
import {Alert, Button, Card, Col, Descriptions, Empty, Row, Space, Spin, Tag, Typography} from "antd";
import type {ReactNode} from "react";
import type {ResourceEtaClient} from "./resourceClient.ts";
import {ResourcePoller, describeFetchFreshness, offlineFromFetchState} from "./resourceController.ts";
import type {FetchFreshnessView, FetchViewState} from "./resourceController.ts";
import {
  buildTelemetryFromTaskDetail, estimateResourceEta, etaReasonLabel, etaWarningLabel,
  formatBytesShort, formatDurationSeconds, formatThroughputRange, idleReasonLabel, isRecord,
} from "./resourceEta.ts";
import type {DeviceResourceMonitorResult, EtaCore, ResourceEtaResult} from "./resourceEta.ts";

export const ACTIVITY_LABELS: Record<string, string> = {
  training: "训练", generation: "生成", scoring: "打分",
};

export function formatActivityLabel(a: string | null | undefined): string {
  return a && ACTIVITY_LABELS[a] ? ACTIVITY_LABELS[a] : "未知 / 未分类";
}

export function formatIsoUtc(epochSeconds: number | null | undefined): string {
  if (epochSeconds === null || epochSeconds === undefined || !Number.isFinite(epochSeconds)) return "未知";
  try {
    return new Date(epochSeconds * 1000).toISOString();
  } catch {
    return "未知";
  }
}

export function formatEtaRangeText(core: EtaCore): string {
  if (core.status === "UNKNOWN" || core.low_seconds === null || core.high_seconds === null) return "未知";
  if (core.low_seconds === 0 && core.high_seconds === 0) return "0 秒";
  return `${formatDurationSeconds(core.low_seconds)} – ${formatDurationSeconds(core.high_seconds)}`;
}

const JOB_STATE_COLOR: Record<string, string> = {
  RUNNING: "blue", QUEUED: "orange", PAUSED: "default", WAITING_EXTERNAL: "purple",
  BLOCKED: "volcano", INTERRUPTED: "volcano", SUCCEEDED: "green", COMPLETE: "green",
  SKIPPED: "cyan", FAILED: "red", CANCELLED: "red",
};

function FreshnessTag({label, color}: {label: string; color: string}) {
  return <Tag color={color} data-testid="r07c-freshness-tag">{label}</Tag>;
}

function ConfidenceNote({core}: {core: EtaCore}) {
  return (
    <div style={{fontSize: 12, color: "#555", marginTop: 4}} data-testid="r07c-confidence-note">
      置信水平 {Math.round(core.confidence_level * 100)}% · 样本数 n={core.sample_count}（当前代 {core.sample_count_breakdown.current_attempt} /
      历史代 {core.sample_count_breakdown.prior_attempts} / 其他运行 {core.sample_count_breakdown.other_runs}）· 最少需 {core.min_samples_required} 个匹配样本 ·{" "}
      模型残差预测区间（非保证上下界）
    </div>
  );
}

function hasTerminalRecord(core: EtaCore): boolean {
  return core.basis === "TERMINAL" && !!core.expected_finish
    && core.expected_finish.low_at !== null && core.expected_finish.high_at !== null;
}

function CoreRangeBlock({core, testPrefix}: {core: EtaCore; testPrefix: string}) {
  if (core.status === "UNKNOWN" || (core.basis === "TERMINAL" && !hasTerminalRecord(core))) {
    const reasons = core.reason_codes.length ? core.reason_codes : ["TERMINAL_RECORD_MISSING"];
    return (
      <div data-testid={`${testPrefix}-unknown`}>
        <Space wrap size={4} style={{marginBottom: 4}}>
          <Tag color="orange">ETA UNKNOWN</Tag>
          {core.basis === "TERMINAL_RECORD_MISSING" || (core.basis === "TERMINAL" && !hasTerminalRecord(core)) ? (
            <Typography.Text strong>缺少终态完成时间记录</Typography.Text>
          ) : (
            <Typography.Text strong>匹配样本 {core.sample_count} / 最少 {core.min_samples_required}</Typography.Text>
          )}
        </Space>
        <ul style={{margin: "4px 0 0", paddingLeft: 18, fontSize: 13}}>
          {reasons.map(code => <li key={code} data-testid={`${testPrefix}-reason`}>{etaReasonLabel(code)}</li>)}
        </ul>
        {core.basis === "TERMINAL_RECORD_MISSING" || core.basis === "TERMINAL" ? null : <ConfidenceNote core={core}/>}
      </div>
    );
  }
  return (
    <div data-testid={`${testPrefix}-known`}>
      <div style={{fontSize: 18, fontWeight: 600, wordBreak: "break-word"}} data-testid={`${testPrefix}-range`}>
        {hasTerminalRecord(core) ? "已结束（剩余 0 秒）" : formatEtaRangeText(core)}
      </div>
      {!hasTerminalRecord(core) ? (
        <div style={{fontSize: 12, color: "#444"}}>
          点估计：{formatDurationSeconds(core.point_seconds)}
          {core.throughput_range ? ` · 校准吞吐区间：${core.throughput_range.low.toFixed(1)}–${core.throughput_range.high.toFixed(1)} ${core.throughput_range.unit}` : ""}
        </div>
      ) : null}
      <ConfidenceNote core={core}/>
    </div>
  );
}

function TimeBar({accounts}: {accounts: ResourceEtaResult["accounts"]}) {
  const w = accounts.wall_seconds;
  if (w <= 0) return null;
  const segs: Array<{label: string; v: number; color: string}> = [
    {label: "训练", v: accounts.training.elapsed_seconds, color: "#1677ff"},
    {label: "生成", v: accounts.generation.elapsed_seconds, color: "#722ed1"},
    {label: "打分", v: accounts.scoring.elapsed_seconds, color: "#13c2c2"},
    {label: "等待", v: accounts.wait.elapsed_seconds, color: "#faad14"},
    {label: "未分类", v: accounts.unclassified_seconds, color: "#bfbfbf"},
  ];
  return (
    <div style={{marginBottom: 10}} data-testid="r07c-time-bar">
      <div style={{display: "flex", width: "100%", height: 12, borderRadius: 4, overflow: "hidden", background: "#f0f0f0"}}>
        {segs.filter(s => s.v > 0).map(s => (
          <div key={s.label} title={`${s.label}: ${formatDurationSeconds(s.v)}`} style={{width: `${Math.min(100, Math.max(0, (s.v / w) * 100))}%`, background: s.color}}/>
        ))}
      </div>
      <div style={{fontSize: 11, color: "#666", marginTop: 4}}>
        墙钟 {formatDurationSeconds(w)} = 训练 {formatDurationSeconds(accounts.training.elapsed_seconds)} + 生成 {formatDurationSeconds(accounts.generation.elapsed_seconds)}
        {" "}+ 打分 {formatDurationSeconds(accounts.scoring.elapsed_seconds)} + 等待 {formatDurationSeconds(accounts.wait.elapsed_seconds)}
        {accounts.unclassified_seconds > 0 ? ` + 未分类 ${formatDurationSeconds(accounts.unclassified_seconds)}` : ""}
      </div>
    </div>
  );
}

export interface ResourceEtaViewProps {
  result: ResourceEtaResult;
  title?: string;
  nowSeconds?: number;
  sourceLabel?: string;
  fetchFreshness?: FetchFreshnessView | null;
  onRefresh?: () => void;
  refreshing?: boolean;
  refreshError?: string | null;
  offline?: boolean;
  disabled?: boolean;
  compact?: boolean;
  testId?: string;
}

export function ResourceEtaView({
  result, title = "资源监控与估时（07C）", nowSeconds, sourceLabel, fetchFreshness, onRefresh, refreshing, refreshError,
  offline, disabled = false, compact = false, testId = "r07c-eta-panel",
}: ResourceEtaViewProps) {
  const nowF = typeof nowSeconds === "number" && Number.isFinite(nowSeconds) ? nowSeconds : result.generated_at;
  const ttl = result.freshness.ttl_seconds;
  const resultAge = nowF - result.generated_at;
  const resultStale = result.freshness.state === "STALE" || resultAge > ttl || resultAge < -5;
  const eta = result.eta;
  const accounts = result.accounts;
  const obs = result.observed;

  const projectMismatchTag = result.job.project_id
    ? <Tag>项目 {result.job.project_id}</Tag> : null;

  const headerTags: ReactNode = (
    <Space wrap size={4}>
      <Tag color={JOB_STATE_COLOR[result.job_state] ?? "default"} data-testid="r07c-job-state">{result.job_state}</Tag>
      {eta.status === "KNOWN" ? <Tag color="green" data-testid="r07c-eta-status">ETA KNOWN</Tag> : <Tag color="orange" data-testid="r07c-eta-status">ETA UNKNOWN</Tag>}
      <Tag color={result.freshness.state === "FRESH" || result.freshness.state === "CALLER_SUPPLIED" ? "green" : "orange"}>
        进度 {result.freshness.state}
      </Tag>
      {resultStale && result.freshness.state !== "STALE" ? <Tag color="orange">结果快照已过期</Tag> : null}
      {sourceLabel ? <Tag>{sourceLabel}</Tag> : null}
      {projectMismatchTag}
    </Space>
  );

  return (
    <Card
      size="small"
      title={title}
      data-testid={testId}
      extra={onRefresh ? <Button size="small" data-testid={`${testId}-refresh`} onClick={() => { if (!disabled) onRefresh(); }} loading={!disabled && !!refreshing} disabled={disabled}>刷新</Button> : undefined}
    >
      <Space direction="vertical" size="small" style={{width: "100%"}}>
        <div data-testid="r07c-header-tags" style={{width: "100%"}}><Space wrap size={4}>{headerTags}</Space></div>
        {fetchFreshness && fetchFreshness.hasData ? <FreshnessTag label={fetchFreshness.label} color={fetchFreshness.color}/> : null}
        {refreshError && offline !== false ? (
          <Alert
            type="warning" showIcon data-testid="r07c-offline-alert"
            message="离线 / 连接中断：显示最后已同步数据，未伪造在线或新鲜 ETA"
            description={`${refreshError}（最后同步：${fetchFreshness?.ageSeconds !== null && fetchFreshness?.ageSeconds !== undefined ? formatIsoUtc(nowF - fetchFreshness.ageSeconds) : "未知"}）`}
          />
        ) : null}
        {refreshError && offline === false ? (
          <Alert
            type="error" showIcon data-testid="r07c-http-error-alert"
            message="请求未通过（HTTP 4xx / 服务拒绝，服务在线非离线）：保留最后已同步数据但不冒充刷新成功"
            description={`${refreshError}（最后同步：${fetchFreshness?.ageSeconds !== null && fetchFreshness?.ageSeconds !== undefined ? formatIsoUtc(nowF - fetchFreshness.ageSeconds) : "未知"}）`}
          />
        ) : null}

        <Alert
          type={eta.status === "KNOWN" ? "info" : "warning"}
          showIcon
          data-testid="r07c-eta-banner"
          message={hasTerminalRecord(eta) ? "任务已进入终态"
            : (eta.basis === "TERMINAL" || eta.basis === "TERMINAL_RECORD_MISSING" ? "缺少终态完成记录（finished_at），无法确认终态完成或剩余时间结论"
            : (eta.status === "KNOWN" ? "预计剩余执行时间区间（基于匹配遥测校准）" : "完成 ETA 未知（不给出虚构秒数）"))}
          description={<CoreRangeBlock core={eta} testPrefix="r07c-eta"/>}
        />

        {eta.conditional_compute_eta ? (
          <div style={{border: "1px dashed #d9d9d9", borderRadius: 6, padding: 8}} data-testid="r07c-cond-eta">
            <Typography.Text strong style={{fontSize: 13}}>若立即派发 / 恢复执行（仅剩余计算耗时，不含排队、暂停或外部等待时间）：</Typography.Text>
            <div style={{marginTop: 4}}><CoreRangeBlock core={eta.conditional_compute_eta} testPrefix="r07c-cond"/></div>
          </div>
        ) : null}

        {eta.expected_finish && eta.status === "KNOWN" && eta.expected_finish.low_at !== null ? (
          <div style={{fontSize: 12}} data-testid="r07c-expected-finish">
            预计完成时刻（区间）：{formatIsoUtc(eta.expected_finish.low_at)} – {formatIsoUtc(eta.expected_finish.high_at)}
          </div>
        ) : null}

        <div data-testid="r07c-idle-reason" style={{background: "#fafafa", padding: "6px 8px", borderRadius: 4}}>
          <Space wrap size={4}>
            <Tag color={result.idle.device_idle === null ? "default" : (result.idle.device_idle ? "green" : "blue")}>
              {result.idle.device_idle === null ? "设备空闲未知" : (result.idle.device_idle ? "设备空闲" : "设备被租约占用")}
            </Tag>
            <Typography.Text strong style={{wordBreak: "break-word"}}>{result.idle.idle_reason_label}</Typography.Text>
            {result.idle.idle_reason_code ? <Tag style={{fontFamily: "monospace"}}>{result.idle.idle_reason_code}</Tag> : null}
          </Space>
          <div style={{fontSize: 12, color: "#444", marginTop: 4}}>
            任务等待原因：{result.idle.job_wait_reason_label ?? "无（非排队/等待状态或未上报）"}
            {" · "}累计排队等待：{formatDurationSeconds(accounts.wait.queue_seconds)}
            {" · "}队位参考：{result.idle.queue_position_hint !== null ? `第 ${result.idle.queue_position_hint}` : "未知"}
            {result.idle.blocking_job_id ? ` · 阻塞任务：${result.idle.blocking_job_id}` : ""}
          </div>
        </div>

        <div data-testid="r07c-accounts">
          <Typography.Text strong>耗时与活动分账（训练 / 生成 / 打分 / 等待互不混算）</Typography.Text>
          <div style={{marginTop: 6}}><TimeBar accounts={accounts}/></div>
          <Row gutter={[8, 8]}>
            {(["training", "generation", "scoring"] as const).map(cat => {
              const a = accounts[cat];
              return (
                <Col xs={24} sm={8} key={cat}>
                  <div style={{border: "1px solid #f0f0f0", borderRadius: 6, padding: 8, height: "100%"}} data-testid={`r07c-account-${cat}`}>
                    <div><Tag>{formatActivityLabel(cat)}</Tag><Typography.Text type="secondary" style={{fontSize: 12}}>样本 {a.sample_count}</Typography.Text></div>
                    <div style={{fontSize: 12, marginTop: 4}}>已执行：{formatDurationSeconds(a.elapsed_seconds)}</div>
                    <div style={{fontSize: 12}}>吞吐：{a.throughput !== null ? `${a.throughput.toFixed(1)} ${a.unit ?? ""}/s` : "未知"}</div>
                    <div style={{fontSize: 12}}>峰值显存：{formatBytesShort(a.peak_memory_bytes)}</div>
                  </div>
                </Col>
              );
            })}
          </Row>
          <div style={{fontSize: 12, marginTop: 6, wordBreak: "break-word"}}>
            等待分账：排队 {formatDurationSeconds(accounts.wait.queue_seconds)} · 暂停 {formatDurationSeconds(accounts.wait.pause_seconds)}
            {" "}· 外部等待 {formatDurationSeconds(accounts.wait.external_seconds)} · 阻塞/中断 {formatDurationSeconds(accounts.wait.blocked_seconds)}
            {accounts.wait.other_seconds > 0 ? ` · 其他 ${formatDurationSeconds(accounts.wait.other_seconds)}` : ""}
          </div>
          <div style={{fontSize: 12, color: "#555"}}>
            有效计算合计 {formatDurationSeconds(accounts.active_seconds)} / 墙钟 {formatDurationSeconds(accounts.wall_seconds)} · 运行代数 {accounts.attempt_count} · 重启/续跑 {accounts.restart_count} 次
          </div>
        </div>

        {!compact ? (
          <>
            <div data-testid="r07c-observed-metrics">
              <Typography.Text strong>吞吐、峰值与校准上下文</Typography.Text>
              <Descriptions size="small" column={{xs: 1, sm: 2}} style={{marginTop: 4}} items={[
                {key: "t_obs", label: "当前观测吞吐", children: <span>{formatThroughputRange(obs.throughput)}{obs.throughput ? <Tag style={{marginLeft: 4}} color={obs.throughput.freshness === "FRESH" ? "green" : "orange"}>{obs.throughput.freshness}</Tag> : null}</span>},
                {key: "t_cal", label: "校准吞吐区间", children: eta.throughput_range ? `${eta.throughput_range.low.toFixed(1)} – ${eta.throughput_range.high.toFixed(1)} ${eta.throughput_range.unit}` : "未知"},
                {key: "peak", label: "峰值显存（观测最大值）", children: <span>{formatBytesShort(obs.peak_memory_bytes)}{obs.peak_memory_source ? <Typography.Text type="secondary" style={{fontSize: 11}}>（{obs.peak_memory_source}）</Typography.Text> : null}</span>},
                {key: "gpu_mem", label: "整卡显存（快照空闲/总量）", children: `${formatBytesShort(obs.gpu_free_memory_bytes)} / ${formatBytesShort(obs.gpu_total_memory_bytes)}`},
                {key: "ctx", label: "硬件 / 精度", children: <span style={{wordBreak: "break-word"}}>{result.hardware.label ?? result.hardware.hardware_key ?? "未知"} · {result.context.precision_key ?? "精度未知"}</span>},
                {key: "lb", label: "输入长度 / micro batch", children: `${result.context.input_length ?? "未知"} / ${result.context.batch_size ?? "未知"}`},
                {key: "prog", label: "工作量进度（已完成/总量）", children: `${result.context.completed_units ?? "未知"} / ${result.context.total_units ?? "未知"} ${result.context.unit}`},
                {key: "rej", label: "校准拒绝样本数", children: `${eta.rejected_samples.total}（硬件不符 ${eta.rejected_samples.hardware_mismatch}、精度不符 ${eta.rejected_samples.precision_mismatch}、样本不足/无效另计）`},
              ]}/>
            </div>
            {eta.warnings.length ? (
              <div style={{fontSize: 12}} data-testid="r07c-warnings">
                <Space wrap size={4}>
                  {eta.warnings.map(w => <Tag key={w} color="gold" style={{whiteSpace: "normal", height: "auto", marginBottom: 2}}>{etaWarningLabel(w)}</Tag>)}
                </Space>
              </div>
            ) : null}
            <div style={{fontSize: 11, color: "#888", wordBreak: "break-all"}}>
              scope={result.scope} · job={result.job.job_id ?? "未知"} · 生成于 {formatIsoUtc(result.generated_at)} · 只读监控（runnable=false, training_authorized=false, queue_mutated=false）
            </div>
          </>
        ) : null}
      </Space>
    </Card>
  );
}

export interface ResourceEtaPanelProps {
  projectId?: string | null;
  result?: ResourceEtaResult | null;
  telemetry?: object | null;
  taskDetail?: object | null;
  run?: object | null;
  environmentDetail?: object | null;
  deviceStatus?: object | null;
  hardware?: unknown;
  samples?: Record<string, unknown>[];
  history?: Record<string, unknown>[];
  context?: Record<string, unknown>;
  intervals?: Record<string, unknown>[];
  client?: ResourceEtaClient;
  jobId?: string | null;
  pollIntervalMs?: number;
  nowSeconds?: number;
  ttlSeconds?: number;
  compact?: boolean;
  title?: string;
  testId?: string;
  disabled?: boolean;
}

export function ResourceEtaPanel(props: ResourceEtaPanelProps) {
  const {
    projectId, client, jobId, pollIntervalMs = 5000, nowSeconds, disabled = false,
    result, telemetry, taskDetail, title = "资源监控与估时（07C）", compact = false, testId = "r07c-eta-panel",
  } = props;

  const useFetch = !!(client && projectId && jobId);
  const [fetchState, setFetchState] = useState<FetchViewState<ResourceEtaResult> | null>(null);
  const pollerRef = useRef<ResourcePoller<ResourceEtaResult> | null>(null);

  useEffect(() => {
    if (!useFetch || !client || !projectId || !jobId) {
      setFetchState(null);
      return;
    }
    if (disabled) return; // cleanup of previous effect disposes poller; keep last fetchState for static display
    const poller = new ResourcePoller<ResourceEtaResult>({
      fetcher: signal => client.jobEta(projectId, jobId, {signal}),
      onState: s => setFetchState(s),
      intervalMs: pollIntervalMs,
    });
    pollerRef.current = poller;
    poller.start();
    return () => {
      pollerRef.current = null;
      poller.dispose();
    };
  }, [useFetch, client, projectId, jobId, pollIntervalMs, disabled]);

  const localComputed = useMemo(() => {
    if (useFetch) return null;
    if (result) return result;
    if (telemetry) {
      const telObj = isRecord(telemetry) ? telemetry : {};
      if (projectId) {
        const tj = isRecord(telObj.job) ? telObj.job : {};
        const tp = (typeof tj.project_id === "string" ? tj.project_id : null) ?? (typeof telObj.project_id === "string" ? telObj.project_id : null);
        if (tp && tp !== projectId) {
          return {error: `跨项目 telemetry 拒绝展示（telemetry project_id=${tp}，当前 project=${projectId}）`};
        }
      }
      return estimateResourceEta(telemetry, nowSeconds);
    }
    if (taskDetail) {
      const t = buildTelemetryFromTaskDetail(taskDetail, {
        nowSeconds,
        run: props.run,
        environmentDetail: props.environmentDetail,
        deviceStatus: props.deviceStatus,
        hardware: props.hardware,
        samples: props.samples,
        history: props.history,
        context: props.context,
        intervals: props.intervals,
        ttlSeconds: props.ttlSeconds,
      });
      if (projectId) {
        const j = isRecord(t.job) ? t.job : {};
        if (!j.project_id) t.job = {...j, project_id: projectId};
      }
      return estimateResourceEta(t, nowSeconds);
    }
    return null;
  }, [
    useFetch, result, telemetry, taskDetail, nowSeconds, projectId,
    props.run, props.environmentDetail, props.deviceStatus, props.hardware,
    props.samples, props.history, props.context, props.intervals, props.ttlSeconds,
  ]);

  if (useFetch) {
    const st = fetchState;
    if (st && st.data) {
      if (projectId && st.data.job.project_id && st.data.job.project_id !== projectId) {
        return <Alert type="error" showIcon message="拒绝展示跨项目资源 ETA 响应"/>;
      }
      const fresh = disabled ? {
        hasData: true, stale: true,
        ageSeconds: st.lastSyncedAt !== null ? Math.max(0, (nowSeconds ?? Date.now() / 1000) - st.lastSyncedAt) : null,
        label: "监控已禁用（未在轮询）：显示最后已同步数据", color: "default",
      } : describeFetchFreshness(st, nowSeconds ?? Date.now() / 1000, (pollIntervalMs * 4) / 1000);
      return (
        <ResourceEtaView
          result={st.data} title={title} compact={compact} testId={testId}
          sourceLabel={disabled ? "服务端 07B/06A 遥测（已停用轮询）" : "服务端 07B/06A 遥测"} nowSeconds={nowSeconds}
          fetchFreshness={fresh} refreshError={disabled ? null : st.error} offline={offlineFromFetchState(st)}
          refreshing={!disabled && st.loading} disabled={disabled}
          onRefresh={disabled ? undefined : () => { if (!disabled) void pollerRef.current?.refreshNow(); }}
        />
      );
    }
    return (
      <Card size="small" title={title} data-testid={testId}>
        {disabled ? (
          <Empty data-testid="r07c-disabled-empty" description="资源监控已禁用（未发起轮询，不显示加载中）"/>
        ) : st?.error ? (
          <Alert type={st.online === false ? "warning" : "error"} showIcon data-testid="r07c-fetch-error"
            message={st.online === false ? "资源遥测离线（无已同步缓存）" : "资源遥测请求未通过（HTTP 4xx / 非离线错误，无已同步缓存）"} description={st.error}/>
        ) : <div role="status"><Spin size="small"/> 正在读取资源遥测与 ETA</div>}
      </Card>
    );
  }

  if (localComputed && "error" in localComputed && typeof localComputed.error === "string") {
    return <Alert type="error" showIcon data-testid="r07c-project-mismatch" message={localComputed.error}/>;
  }
  if (localComputed) {
    const r = localComputed as ResourceEtaResult;
    if (projectId && r.job.project_id && r.job.project_id !== projectId) {
      return <Alert type="error" showIcon data-testid="r07c-project-mismatch" message="拒绝展示跨项目资源 ETA 结果"/>;
    }
    const src = result ? "服务端 ETA 结果" : (taskDetail && !telemetry ? "06B 任务详情计算" : "本地 telemetry→ETA");
    return <ResourceEtaView result={r} title={title} nowSeconds={nowSeconds} compact={compact} sourceLabel={src} testId={testId} disabled={disabled}/>;
  }
  return (
    <Card size="small" title={title} data-testid={testId}>
      <Empty description="未提供 telemetry、taskDetail、result 或可用 client/jobId，不生成默认 ETA"/>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Device / environment monitor (07B device_status idle reason + per-job ETA).
// ---------------------------------------------------------------------------

const thStyle: React.CSSProperties = {textAlign: "left", padding: "6px 8px", borderBottom: "1px solid #e8e8e8", fontWeight: 600, whiteSpace: "nowrap"};
const tdStyle: React.CSSProperties = {padding: "6px 8px", borderBottom: "1px solid #f0f0f0", verticalAlign: "top", wordBreak: "break-word"};

export interface ResourceMonitorViewProps {
  monitor: DeviceResourceMonitorResult;
  title?: string;
  nowSeconds?: number;
  fetchFreshness?: FetchFreshnessView | null;
  refreshError?: string | null;
  refreshing?: boolean;
  offline?: boolean;
  disabled?: boolean;
  onRefresh?: () => void;
  testId?: string;
}

export function ResourceMonitorView({
  monitor, title = "训练环境资源监控与队列估时（07C）", nowSeconds, fetchFreshness, refreshError, refreshing,
  offline, disabled = false, onRefresh, testId = "r07c-monitor-panel",
}: ResourceMonitorViewProps) {
  const idle = monitor.idle;
  const qs = monitor.queue_summary;
  const devUuid = typeof monitor.device.device_uuid === "string" ? monitor.device.device_uuid : "未知设备";
  return (
    <Card
      size="small" title={title} data-testid={testId}
      extra={onRefresh ? <Button size="small" data-testid={`${testId}-refresh`} onClick={() => { if (!disabled) onRefresh(); }} loading={!disabled && !!refreshing} disabled={disabled}>刷新设备监控</Button> : null}
    >
      <Space direction="vertical" size="small" style={{width: "100%"}}>
        <Space wrap size={4}>
          <Tag color={idle.idle === null ? "default" : (idle.idle ? "green" : "blue")} data-testid="r07c-device-idle-tag">
            {idle.idle === null ? "空闲状态未知" : (idle.idle ? "设备空闲" : "设备非空闲")}
          </Tag>
          <Typography.Text strong>{idle.idle_reason_label || idleReasonLabel(idle.idle_reason_code)}</Typography.Text>
          {idle.idle_reason_code ? <Tag style={{fontFamily: "monospace", whiteSpace: "normal", height: "auto"}} data-testid="r07c-device-idle-code">{idle.idle_reason_code}</Tag> : null}
          <Tag style={{fontFamily: "monospace", whiteSpace: "normal", height: "auto"}}>{devUuid}</Tag>
        </Space>
        {fetchFreshness && fetchFreshness.hasData ? <FreshnessTag label={fetchFreshness.label} color={fetchFreshness.color}/> : null}
        {refreshError && offline !== false ? (
          <Alert type="warning" showIcon data-testid="r07c-monitor-offline-alert" message="离线 / 连接中断：显示最后已同步设备监控数据" description={refreshError}/>
        ) : null}
        {refreshError && offline === false ? (
          <Alert type="error" showIcon data-testid="r07c-monitor-http-error-alert" message="请求未通过（HTTP 4xx / 服务拒绝，服务在线非离线）：保留最后已同步设备监控数据" description={refreshError}/>
        ) : null}

        <div data-testid="r07c-queue-summary">
          <Space wrap size={4}>
            <Tag>排队 {qs.queued_count ?? "未知"}</Tag>
            <Tag color="blue">运行 {qs.running_count}</Tag>
            <Tag>暂停 {qs.paused_count}</Tag>
            <Tag color="purple">外部等待 {qs.waiting_external_count}</Tag>
            {qs.project_queued_count !== null ? <Tag>本项目排队 {qs.project_queued_count}</Tag> : null}
            <Tag>本视图观测峰值显存最大值 {formatBytesShort(monitor.observed_peak_memory_bytes)}</Tag>
          </Space>
        </div>

        {(() => {
          const terminalStates = new Set(["SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "SKIPPED"]);
          const inFlightJobs = monitor.jobs.filter(j => !terminalStates.has(j.job_state));
          const finishedCount = monitor.jobs.length - inFlightJobs.length;
          return (
        <>
        {inFlightJobs.length === 0 ? (
          <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={monitor.jobs.length ? "当前设备无在途队列项（排队/运行/暂停/外部等待均为 0）" : "当前设备无队列记录（不据此推断 GPU 可用或可训练）"}/>
        ) : (
          <div style={{overflowX: "auto", maxWidth: "100%"}} data-testid="r07c-jobs-table-wrap">
            <table style={{width: "100%", borderCollapse: "collapse", fontSize: 12, minWidth: 760}} data-testid="r07c-jobs-table">
              <thead>
                <tr>
                  <th style={thStyle}>任务 / 项目</th>
                  <th style={thStyle}>状态</th>
                  <th style={thStyle}>活动</th>
                  <th style={thStyle}>运行 / 等待耗时</th>
                  <th style={thStyle}>观测吞吐</th>
                  <th style={thStyle}>峰值显存</th>
                  <th style={thStyle}>剩余 ETA（区间）</th>
                  <th style={thStyle}>样本数</th>
                  <th style={thStyle}>空闲 / 排队原因</th>
                </tr>
              </thead>
              <tbody>
                {inFlightJobs.map(j => {
                  const e = j.eta;
                  const etaText = e.basis === "TERMINAL" && e.expected_finish?.low_at != null ? "已结束" : (e.status === "KNOWN" ? formatEtaRangeText(e) : "未知");
                  return (
                    <tr key={j.job.job_id ?? `${j.job.project_id}-${j.job.run_id}`} data-testid="r07c-job-row">
                      <td style={tdStyle}>
                        <div style={{fontFamily: "monospace"}}>{j.job.job_id ?? j.job.task_id ?? "未知"}</div>
                        <div style={{color: "#888", fontSize: 11}}>{j.job.project_id ?? ""}</div>
                      </td>
                      <td style={tdStyle}><Tag color={JOB_STATE_COLOR[j.job_state] ?? "default"}>{j.job_state}</Tag></td>
                      <td style={tdStyle}>{formatActivityLabel(j.activity ?? j.context.activity)}</td>
                      <td style={tdStyle}>{formatDurationSeconds(j.accounts.active_seconds)} / {formatDurationSeconds(j.accounts.wait.elapsed_seconds)}</td>
                      <td style={tdStyle}>{j.observed.throughput && j.observed.throughput.value !== null ? `${j.observed.throughput.value.toFixed(1)} ${j.observed.throughput.unit}` : "未知"}</td>
                      <td style={tdStyle}>{formatBytesShort(j.observed.peak_memory_bytes)}</td>
                      <td style={tdStyle}>
                        <span data-testid="r07c-row-eta">{etaText}</span>
                        {e.status === "UNKNOWN" && e.reason_codes[0] ? <div style={{fontSize: 11, color: "#888"}}>{e.reason_codes[0]}</div> : null}
                      </td>
                      <td style={tdStyle}>{e.sample_count}</td>
                      <td style={tdStyle}>{j.idle.idle_reason_label}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {finishedCount > 0 ? <div style={{fontSize: 12, color: "#666", marginTop: 4}}>另有 {finishedCount} 条已结束历史记录不在在途队列表重复列出（见后端 job_receipts / lease_history）。</div> : null}
        </>
          );
        })()}

        {monitor.active_job ? (
          <details data-testid="r07c-active-detail-details">
            <summary style={{cursor: "pointer", fontWeight: 600}}>查看当前租约任务完整分账与置信区间</summary>
            <div style={{marginTop: 8}}>
              <ResourceEtaView result={monitor.active_job} compact nowSeconds={nowSeconds} title="当前活动租约任务" testId="r07c-active-job-card"/>
            </div>
          </details>
        ) : null}
      </Space>
    </Card>
  );
}

export interface ResourceMonitorPanelProps {
  projectId?: string;
  deviceUuid?: string | null;
  client?: ResourceEtaClient;
  monitor?: DeviceResourceMonitorResult | null;
  pollIntervalMs?: number;
  nowSeconds?: number;
  title?: string;
  testId?: string;
  disabled?: boolean;
}

export function ResourceMonitorPanel(props: ResourceMonitorPanelProps) {
  const {projectId, deviceUuid, client, monitor, pollIntervalMs = 5000, nowSeconds, title, testId, disabled} = props;
  const useFetch = !!(client && projectId && deviceUuid);
  const [fetchState, setFetchState] = useState<FetchViewState<DeviceResourceMonitorResult> | null>(null);
  const pollerRef = useRef<ResourcePoller<DeviceResourceMonitorResult> | null>(null);

  useEffect(() => {
    if (!useFetch || !client || !projectId || !deviceUuid) {
      setFetchState(null);
      return;
    }
    if (disabled) return; // cleanup of previous effect disposes poller; keep last fetchState for static display
    const poller = new ResourcePoller<DeviceResourceMonitorResult>({
      fetcher: signal => client.deviceMonitor(projectId, deviceUuid, {signal}),
      onState: s => setFetchState(s),
      intervalMs: pollIntervalMs,
    });
    pollerRef.current = poller;
    poller.start();
    return () => {
      pollerRef.current = null;
      poller.dispose();
    };
  }, [useFetch, client, projectId, deviceUuid, pollIntervalMs, disabled]);

  if (useFetch) {
    const st = fetchState;
    if (st && st.data) {
      const fresh: FetchFreshnessView = disabled ? {
        hasData: true, stale: true,
        ageSeconds: st.lastSyncedAt !== null ? Math.max(0, (nowSeconds ?? Date.now() / 1000) - st.lastSyncedAt) : null,
        label: "监控已禁用（未在轮询）：显示最后已同步数据", color: "default",
      } : describeFetchFreshness(st, nowSeconds ?? Date.now() / 1000, (pollIntervalMs * 4) / 1000);
      return (
        <ResourceMonitorView
          monitor={st.data} title={title} nowSeconds={nowSeconds} testId={testId}
          fetchFreshness={fresh} refreshError={disabled ? null : st.error} offline={offlineFromFetchState(st)}
          refreshing={!disabled && st.loading} disabled={disabled}
          onRefresh={disabled ? undefined : () => { if (!disabled) void pollerRef.current?.refreshNow(); }}
        />
      );
    }
    return (
      <Card size="small" title={title ?? "训练环境资源监控与队列估时（07C）"} data-testid={testId}>
        {disabled ? <Empty data-testid="r07c-monitor-disabled-empty" description="设备资源监控已禁用（未发起轮询，不显示加载中）"/>
          : st?.error ? <Alert type={st.online === false ? "warning" : "error"} showIcon
              message={st.online === false ? "设备资源监控离线（无已同步缓存）" : "设备资源监控请求未通过（HTTP 4xx / 非离线错误，无已同步缓存）"} description={st.error}/>
          : <div role="status"><Spin size="small"/> 正在读取设备监控</div>}
      </Card>
    );
  }
  if (monitor) {
    return <ResourceMonitorView monitor={monitor} title={title} nowSeconds={nowSeconds} testId={testId} disabled={disabled}/>;
  }
  return (
    <Card size="small" title={title ?? "训练环境资源监控与队列估时（07C）"} data-testid={testId}>
      <Empty description="未提供 monitor 数据或 client/projectId/deviceUuid"/>
    </Card>
  );
}
