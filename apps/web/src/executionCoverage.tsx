/**
 * R6 delta P1-02: execution-path coverage for an execution plan.
 *
 * The server walks the whole required subgraph of a plan and reports, per node, which
 * handler is bound, whether its implementation is real, and every reason the plan is not
 * executable (missing handler, contract gap, data not admitted, GPU/device, worker
 * offline ...) together with a human resolution. One matching handler never makes a plan
 * executable; this panel shows the exact per-node state so the user can see why a plan is
 * template-savable / plan-creatable but not startable.
 *
 * Source of truth: `xmodel_ext.workflow.coverage` (schema `xmodel.r6.execution-coverage.v1`),
 * returned by `POST .../plans/preview`, `POST .../plans`, `GET .../plans/{id}` and in the
 * 409 body of a refused dispatch (`EXECUTION_COVERAGE_INCOMPLETE` / `EXECUTION_WAITING_RESOURCE`).
 */
import {Alert, Card, Grid, List, Space, Table, Tag, Typography} from "antd";
import type {ColumnsType} from "antd/es/table";
import type {CSSProperties} from "react";

export interface CoverageReason {
  code: string;
  message: string;
  resolution: string;
}

export interface CoverageNode {
  node_id: string;
  capability: string | null;
  kind: string | null;
  handler: string | null;
  backend: string | null;
  implementation: string | null;
  optional: boolean;
  expected: string | null;
  status: string;
  reasons: CoverageReason[];
  dependencies: string[];
}

export interface ExecutionCoverage {
  schema: string;
  execution_mode: string;
  status: string;
  startable: boolean;
  template_savable: boolean;
  plan_creatable: boolean;
  plan_startable: boolean;
  required: string[];
  optional: string[];
  nodes: CoverageNode[];
  placeholder_nodes: string[];
  coverage_digest: string | null;
}

export const COVERAGE_SCHEMA = "xmodel.r6.execution-coverage.v1";

export const COVERAGE_STATUS_LABELS: Record<string, string> = {
  READY: "就绪：handler 已绑定、资源可用",
  WAITING_RESOURCE: "等待外部资源（GPU / 数据准入 / worker）",
  MISSING_IMPLEMENTATION: "缺少实现：该节点没有可用 handler",
  POLICY_SKIP_EXPECTED: "按条件跳过（本次不需要）",
};

const STATUS_COLOR: Record<string, string> = {
  READY: "green", WAITING_RESOURCE: "gold", MISSING_IMPLEMENTATION: "error", POLICY_SKIP_EXPECTED: "default",
};

const IMPLEMENTATION_LABELS: Record<string, string> = {
  real: "真实实现", engineering_placeholder: "工程占位（不代表真实执行）", none: "无",
};

export function coverageStatusLabel(status: string): string {
  return COVERAGE_STATUS_LABELS[status] ?? status;
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown): string | null {
  return typeof v === "string" && v.length > 0 ? v : null;
}

function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function parseReason(v: unknown): CoverageReason | null {
  if (!isObj(v)) return null;
  const code = str(v["code"]);
  if (!code) return null;
  return {
    code,
    message: typeof v["message"] === "string" ? v["message"] : code,
    resolution: typeof v["resolution"] === "string" ? v["resolution"] : "",
  };
}

function parseNode(v: unknown): CoverageNode | null {
  if (!isObj(v)) return null;
  const id = str(v["node_id"]);
  if (!id) return null;
  return {
    node_id: id,
    capability: str(v["capability"]),
    kind: str(v["kind"]),
    handler: str(v["handler"]),
    backend: str(v["backend"]),
    implementation: str(v["implementation"]),
    optional: v["optional"] === true,
    expected: str(v["expected"]),
    status: str(v["status"]) ?? "UNKNOWN",
    reasons: Array.isArray(v["reasons"]) ? v["reasons"].map(parseReason).filter((r): r is CoverageReason => r !== null) : [],
    dependencies: strList(v["dependencies"]),
  };
}

/** Lenient parser: an absent or malformed coverage block never breaks the preview (returns null). */
export function parseExecutionCoverage(value: unknown): ExecutionCoverage | null {
  if (!isObj(value)) return null;
  if (value["schema"] !== undefined && value["schema"] !== COVERAGE_SCHEMA) return null;
  if (!Array.isArray(value["nodes"])) return null;
  const nodes = value["nodes"].map(parseNode).filter((n): n is CoverageNode => n !== null);
  if (nodes.length === 0) return null;
  return {
    schema: COVERAGE_SCHEMA,
    execution_mode: str(value["execution_mode"]) ?? "unknown",
    status: str(value["status"]) ?? "UNKNOWN",
    startable: value["startable"] === true,
    template_savable: value["template_savable"] !== false,
    plan_creatable: value["plan_creatable"] !== false,
    plan_startable: value["plan_startable"] === true,
    required: strList(value["required"]),
    optional: strList(value["optional"]),
    nodes,
    placeholder_nodes: strList(value["placeholder_nodes"]),
    coverage_digest: str(value["coverage_digest"]),
  };
}

/** Coverage carried by a refused dispatch (409 body: top-level or nested under `detail`). */
export function coverageFromErrorBody(body: unknown): ExecutionCoverage | null {
  if (!isObj(body)) return null;
  return parseExecutionCoverage(body["execution_coverage"])
    ?? (isObj(body["detail"]) ? parseExecutionCoverage(body["detail"]["execution_coverage"]) : null);
}

export function coverageMissingNodes(c: ExecutionCoverage): CoverageNode[] {
  return c.nodes.filter(n => n.status === "MISSING_IMPLEMENTATION");
}

export function coverageWaitingNodes(c: ExecutionCoverage): CoverageNode[] {
  return c.nodes.filter(n => n.status === "WAITING_RESOURCE");
}

export function coverageSummaryText(c: ExecutionCoverage): string {
  const missing = coverageMissingNodes(c).length, waiting = coverageWaitingNodes(c).length;
  const head = coveragePlaceholderSummary(c) ?? (c.startable
    ? "执行路径完整：所有必经节点均有真实 handler，可派发执行。"
    : c.plan_startable
      ? "执行路径完整，但仍在等待外部资源，暂不可派发。"
      : "执行路径不完整：存在没有 handler 的必经节点，不能派发（可保存为草稿/模板）。");
  const parts = [`必经 ${c.required.length} 个节点`, `可选 ${c.optional.length} 个`];
  if (missing) parts.push(`缺少实现 ${missing} 个`);
  if (waiting) parts.push(`等待资源 ${waiting} 个`);
  if (c.placeholder_nodes.length) parts.push(`工程占位 ${c.placeholder_nodes.length} 个`);
  return `${head}（${parts.join("、")}）`;
}

/** A startable plan whose nodes are bound to engineering placeholders is a replay, not real execution. */
export function coveragePlaceholderSummary(c: ExecutionCoverage): string | null {
  if (!c.startable || c.placeholder_nodes.length === 0) return null;
  const real = c.nodes.filter(n => n.implementation === "real").length;
  if (real > 0) {
    return `可启动，但 ${c.placeholder_nodes.length} 个节点绑定的是工程占位 handler（不代表真实执行）；仅 ${real} 个节点为真实实现。`;
  }
  return "工程回放可启动：全部节点绑定的是工程占位 handler，不执行真实工作，不代表真实执行或训练。";
}

const wrapAnywhere: CSSProperties = {overflowWrap: "anywhere", wordBreak: "break-word"};

function ReasonList({reasons}: {reasons: CoverageReason[]}) {
  if (!reasons.length) return <Typography.Text type="secondary" style={{fontSize: 12}}>—</Typography.Text>;
  return (
    <ul style={{margin: 0, paddingLeft: 18, ...wrapAnywhere}} data-testid="execution-coverage-reasons">
      {reasons.map((r, i) => (
        <li key={`${r.code}-${i}`} style={{fontSize: 12}} data-reason-code={r.code}>
          <Tag style={{marginInlineEnd: 4}} color={r.code === "PLACEHOLDER_HANDLER" ? "orange" : "red"}>{r.code}</Tag>
          <span>{r.message}</span>
          {r.resolution ? <div style={{color: "#595959"}}>解决：{r.resolution}</div> : null}
        </li>
      ))}
    </ul>
  );
}

function StatusTag({status}: {status: string}) {
  return <Tag color={STATUS_COLOR[status] ?? "default"} data-testid="execution-coverage-node-status">{coverageStatusLabel(status)}</Tag>;
}

const narrowItem: CSSProperties = {border: "1px solid #f0f0f0", borderRadius: 6, padding: 8, ...wrapAnywhere};

/** Per-node coverage table (>= md) or stacked list (< md, e.g. 390 px): never overflows the page. */
export function ExecutionCoveragePanel(props: {coverage: ExecutionCoverage | null; title?: string; testId?: string}) {
  const screens = Grid.useBreakpoint();
  const {coverage, title = "执行路径覆盖（逐节点 handler / 缺口 / 解决方式）"} = props;
  const testId = props.testId ?? "execution-coverage";
  if (!coverage) return null;
  const wide = screens.md === true;
  const missing = coverageMissingNodes(coverage).length, waiting = coverageWaitingNodes(coverage).length;
  const alertType = coveragePlaceholderSummary(coverage) ? "warning"
    : coverage.startable ? "success" : coverage.plan_startable ? "warning" : "error";
  const columns: ColumnsType<CoverageNode> = [
    {title: "节点", dataIndex: "node_id", key: "node_id", width: 92, fixed: "left",
      render: (_: unknown, n) => (
        <span style={wrapAnywhere}>
          <code data-testid={`execution-coverage-node-${n.node_id}`}>{n.node_id}</code>
          {n.optional ? <div style={{fontSize: 12, color: "#8c8c8c"}}>可选</div> : null}
        </span>
      )},
    {title: "能力 / handler", key: "handler", width: 230,
      render: (_: unknown, n) => (
        <div style={wrapAnywhere}>
          <div>{n.capability ?? "—"}</div>
          <div style={{fontSize: 12, color: "#595959"}}>handler：<code>{n.handler ?? "（无）"}</code></div>
          <div style={{fontSize: 12, color: "#595959"}}>依赖：{n.dependencies.length ? n.dependencies.join(", ") : "—"}</div>
        </div>
      )},
    {title: "后端 / 实现", key: "implementation", width: 150,
      render: (_: unknown, n) => (
        <div style={{...wrapAnywhere, fontSize: 12}}>
          <div>{n.backend ?? "—"}</div>
          <div style={{color: n.implementation === "real" ? "#389e0d" : "#d46b08"}}>
            {IMPLEMENTATION_LABELS[n.implementation ?? "none"] ?? n.implementation}
          </div>
        </div>
      )},
    {title: "状态", dataIndex: "status", key: "status", width: 150, render: (s: string) => <StatusTag status={s}/>},
    {title: "原因 / 缺少的能力 / 解决方式", key: "reasons", render: (_: unknown, n) => <ReasonList reasons={n.reasons}/>},
  ];
  return (
    <Card size="small" title={title} data-testid={testId} style={{minWidth: 0}}>
      <Space direction="vertical" size={8} style={{width: "100%", minWidth: 0}}>
        <Alert
          type={alertType} showIcon data-testid={`${testId}-summary`}
          message={coverageSummaryText(coverage)}
          description={
            <Space size={[4, 4]} wrap style={wrapAnywhere}>
              <Tag>模式 {coverage.execution_mode}</Tag>
              <Tag color={coverage.template_savable ? "green" : "default"}>可存模板 {coverage.template_savable ? "是" : "否"}</Tag>
              <Tag color={coverage.plan_creatable ? "green" : "default"}>可建计划 {coverage.plan_creatable ? "是" : "否"}</Tag>
              <Tag color={coverage.plan_startable ? "green" : "default"}>可派发 {coverage.plan_startable ? "是" : "否"}</Tag>
              {coverage.coverage_digest ? <Typography.Text type="secondary" style={{fontSize: 12, ...wrapAnywhere}}>覆盖摘要 <code>{coverage.coverage_digest.slice(0, 16)}…</code></Typography.Text> : null}
            </Space>
          }
        />
        {missing > 0 ? (
          <Alert type="error" showIcon data-testid={`${testId}-missing`}
            message={`缺少实现的节点：${coverageMissingNodes(coverage).map(n => n.node_id).join("、")}`}/>
        ) : null}
        {waiting > 0 ? (
          <Alert type="warning" showIcon data-testid={`${testId}-waiting`}
            message={`等待外部资源的节点：${coverageWaitingNodes(coverage).map(n => n.node_id).join("、")}`}/>
        ) : null}
        <div style={{width: "100%", maxWidth: "100%", minWidth: 0}} data-testid={`${testId}-nodes`}>
          {wide ? (
            <Table<CoverageNode> rowKey="node_id" size="small" pagination={false} columns={columns} dataSource={coverage.nodes} scroll={{x: 820}}/>
          ) : (
            <List
              size="small" dataSource={coverage.nodes} split={false}
              renderItem={n => (
                <List.Item style={{padding: 0}}>
                  <div style={{...narrowItem, width: "100%", marginTop: 6}} data-testid={`execution-coverage-node-${n.node_id}`}>
                    <Space size={[4, 4]} wrap>
                      <code>{n.node_id}</code><StatusTag status={n.status}/>{n.optional ? <Tag>可选</Tag> : null}
                    </Space>
                    <div style={{fontSize: 12, color: "#595959", ...wrapAnywhere}}>
                      {n.capability ?? "—"} · handler <code>{n.handler ?? "（无）"}</code> · {n.backend ?? "—"} · {IMPLEMENTATION_LABELS[n.implementation ?? "none"] ?? n.implementation}
                    </div>
                    {n.dependencies.length ? <div style={{fontSize: 12, color: "#8c8c8c"}}>依赖：{n.dependencies.join(", ")}</div> : null}
                    <ReasonList reasons={n.reasons}/>
                  </div>
                </List.Item>
              )}
            />
          )}
        </div>
      </Space>
    </Card>
  );
}
