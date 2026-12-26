/**
 * R6 05B TemplateDesigner — 四页签（模板 / 训练方式 / 评测方式 / 预设）.
 *
 * Layout contract (L3 05B):
 * - Left/main column: de-ui 显示 —— ElementDag / ElementList / ElementChat 挂载在专属 div 上。
 * - Right column: 宿主侧栏编辑 (<aside aria-label="宿主侧栏编辑">) —— 所有结构/参数/改边表单都在 React 宿主侧栏。
 * - Chat 与表单读写同一个共享 proposal；冲突保留本地草案；保存派生新版本且保存前必须通过服务端校验。
 *
 * Integrator wiring (App.tsx owns route & project):
 *   import {TemplateDesignerPanel} from "./templates/index.ts";
 *   <TemplateDesignerPanel project={current?.id ?? null} client={templatesClient} initialTab="template" />
 * Replaces legacy stacked MethodStudioPanel / EvaluationStudioPanel on route.page === "templates"
 * (those files are intentionally untouched by 05B).
 */
import {useCallback, useEffect, useMemo, useReducer, useRef, useState} from "react";
import {
  Alert, Button, Card, Col, Collapse, Descriptions, Empty, Radio, Row, Space, Spin, Tag, Typography,
} from "antd";
import {ElementChat, ElementDag, ElementList} from "../elements/index.tsx";
import {createTemplatesClient} from "./client.ts";
import type {TemplatesClient} from "./client.ts";
import {
  createTemplatesController, localDiagnosticsForTab, templatesInitialState, templatesReducer, targetSavePlan,
} from "./controller.ts";
import type {TemplatesActions, TemplatesState, TabDraftState} from "./controller.ts";
import {
  buildEntityRows, edgesArray, nodeListColumns, nodesArray, toDeTasks, toTemplateNodeRows,
} from "./model.ts";
import {DESIGNER_TABS, TAB_LABELS, isHex64, isObj} from "./types.ts";
import type {DesignerTab, Dict, EntityRef} from "./types.ts";
import {
  EvaluationSidebar, MethodSidebar, PresetSidebar, TemplateSidebar,
} from "./editors.tsx";
import {planTemplateSessionBridge} from "./experienceAdvisorModel.ts";

export function parseDesignerTab(value: unknown): DesignerTab | null {
  if (typeof value !== "string") return null;
  const v = value.trim().toLowerCase();
  if (v === "template" || v === "templates" || v === "训练模板" || v === "模板") return "template";
  if (v === "method" || v === "methods" || v === "training" || v === "训练方式") return "method";
  if (v === "evaluation" || v === "eval" || v === "评测方式") return "evaluation";
  if (v === "preset" || v === "presets" || v === "预设") return "preset";
  return null;
}

export function parseDesignerTabFromRoute(hashRoute?: string | null): DesignerTab | null {
  if (!hashRoute || typeof hashRoute !== "string") return null;
  const qIdx = hashRoute.indexOf("?");
  if (qIdx >= 0) {
    const params = new URLSearchParams(hashRoute.slice(qIdx + 1));
    const fromQuery = parseDesignerTab(params.get("tab")) ?? parseDesignerTab(params.get("designerTab"));
    if (fromQuery) return fromQuery;
  }
  const pathOnly = (qIdx >= 0 ? hashRoute.slice(0, qIdx) : hashRoute).replace(/^#\/?/, "");
  const parts = pathOnly.split("/").filter(Boolean);
  // e.g. projects/<pid>/templates/methods or templates/evaluation
  const tIdx = parts.indexOf("templates");
  if (tIdx >= 0 && parts[tIdx + 1]) {
    const t = parseDesignerTab(parts[tIdx + 1]);
    if (t) return t;
  }
  return null;
}

export function DiagnosticsList({title, items}: {title: string; items: Array<{node: string | null; field: string; code: string; reason: string; severity: string}>}) {
  if (!items.length) return null;
  const errors = items.filter(d => d.severity !== "warning");
  return (
    <Alert
      type={errors.length ? "error" : "warning"}
      showIcon
      message={`${title}（错误 ${errors.length} / 警告 ${items.length - errors.length}）`}
      description={
        <ul style={{margin: 0, paddingLeft: 18, maxHeight: 240, overflow: "auto"}}>
          {items.map((d, i) => (
            <li key={`${d.field}:${d.code}:${i}`} style={{marginBottom: 2}}>
              <Tag color={d.severity === "warning" ? "orange" : "red"}>{d.code}</Tag>
              <code>{d.node ? `${d.node} · ` : ""}{d.field}</code>：{d.reason}
            </li>
          ))}
        </ul>
      }
    />
  );
}

export function TemplateWorkspaceView({state, actions}: {state: TemplatesState; actions: TemplatesActions}) {
  const t = state.tabs.template;
  const [mode, setMode] = useState<"base" | "expanded">("base");
  const local = localDiagnosticsForTab(state, "template");
  const serverFresh = t.validation !== null && !t.validationStale;
  const expandedAvailable = serverFresh && !!t.validation?.dag;

  const tasks = toDeTasks(t.proposal, {
    expandedDag: mode === "expanded" && expandedAvailable ? (t.validation!.dag as unknown as Dict) : null,
  });
  const nodeRows = toTemplateNodeRows(t.proposal, local.diagnostics.filter(d => d.severity === "error"));
  const nodeCols = nodeListColumns();
  const savedPairs = buildEntityRows(state.templates.items, "template");
  const savedByRow = new Map(savedPairs.map(p => [String(p.row.id), p.item]));
  const colsEntity = nodeCols; // separate stable labels below
  void colsEntity;

  const levels = serverFresh && t.validation!.levels.length ? t.validation!.levels : local.levels;
  const order = serverFresh ? t.validation!.order : local.order;
  const serverDiags = serverFresh ? t.validation!.diagnostics : [];

  const sidebarNodeHint = t.selectedNodeId ? `当前选中节点：${t.selectedNodeId}` : "点击 DAG 节点或列表「打开」在右侧宿主侧栏编辑";

  return (
    <Space direction="vertical" size={12} style={{width: "100%"}}>
      <Card
        size="small"
        title="模板图显示（de-ui）"
        extra={
          <Radio.Group size="small" value={mode} onChange={e => setMode(e.target.value as "base" | "expanded")}>
            <Radio.Button value="base">模板节点</Radio.Button>
            <Radio.Button value="expanded" disabled={!expandedAvailable}>服务端展开 DAG</Radio.Button>
          </Radio.Group>
        }
      >
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <Typography.Text type="secondary" style={{fontSize: 12}}>{sidebarNodeHint}；所有编辑均在右侧宿主侧栏完成。</Typography.Text>
          <div style={{["--de-height" as string]: "460px", ["--de-accent" as string]: "#176b63"} as React.CSSProperties}>
            <ElementDag
              title="模板依赖图（草案 · 非运行记录）"
              tasks={tasks}
              onSelect={id => {
                if (mode === "expanded" && t.validation?.dag) {
                  const dn = t.validation.dag.nodes.find(n => n.id === id) as Dict | undefined;
                  const baseId = dn && typeof dn.base_id === "string" ? dn.base_id : id.replace(/\[.*$/, "");
                  actions.selectNode(baseId);
                } else {
                  actions.selectNode(id);
                }
              }}
            />
          </div>
          <ElementList
            key="template-node-element-list"
            title="节点列表视图（与图同源数据）"
            columns={nodeCols.columns}
            labels={nodeCols.labels}
            rows={nodeRows}
            onOpen={id => actions.selectNode(id)}
          />
        </Space>
      </Card>

      <Card
        size="small"
        title="保存前校验与拓扑层"
        extra={
          <Space size={4} wrap>
            <Tag color={local.valid ? "green" : "red"}>{local.valid ? "本地预检通过" : `本地预检错误 ${local.diagnostics.filter(d => d.severity === "error").length}`}</Tag>
            <Tag color={serverFresh ? (t.validation!.valid ? "green" : "red") : "default"}>
              {serverFresh ? (t.validation!.valid ? "服务端校验通过（当前草案）" : "服务端校验未通过（当前草案）") : (t.validation ? "服务端结果已过期（草案已改）" : "尚未做服务端校验")}
            </Tag>
            <Tag>runnable=false</Tag>
          </Space>
        }
      >
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          {t.saving || t.validating ? <div><Spin size="small" /> 正在执行保存前校验…</div> : null}
          {order.length > 0 && (
            <Typography.Text style={{fontSize: 12}}>
              拓扑顺序：<code>{order.join(" → ")}</code>
            </Typography.Text>
          )}
          {t.validation?.dag_digest && serverFresh && (
            <Typography.Text type="secondary" style={{fontSize: 12}}>
              DAG digest：<code>{t.validation.dag_digest}</code> · template_digest：<code>{t.validation.template_digest ?? "-"}</code>
            </Typography.Text>
          )}
          <DiagnosticsList title="本地预检诊断" items={local.diagnostics} />
          <DiagnosticsList title="服务端编译诊断" items={serverDiags} />
          {levels.length > 0 && (
            <Collapse
              size="small"
              items={levels.map((lv, i) => ({
                key: `level-${i}`,
                label: `第 ${i + 1} 层（并行层，${lv.length} 个任务）`,
                children: <Typography.Text style={{fontSize: 12}}>{lv.join("、")}</Typography.Text>,
              }))}
            />
          )}
          {!tasks.length && <Empty description="草案中暂无节点" />}
        </Space>
      </Card>

      <Card size="small" title={`已保存模板版本（${state.templates.items.length}）`}>
        {state.templates.unavailable && (
          <Alert type="info" style={{marginBottom: 8}} message="模板版本列表路由尚未接入（404）；已保留本会话内保存的模板版本，可在下方打开复用。" />
        )}
        {state.templates.error && <Alert type="warning" style={{marginBottom: 8}} message={state.templates.error} />}
        <ElementList
          key="template-saved-element-list"
          title="模板版本列表"
          columns={["name", "title", "revision", "detail", "digest"]}
          labels={{name: "模板 ID", title: "标题", revision: "当前版本", detail: "规模", digest: "Digest"}}
          rows={savedPairs.map(p => p.row)}
          onOpen={rowId => {
            const rec = savedByRow.get(rowId);
            if (rec) actions.openEntity("template", rec);
          }}
        />
      </Card>
    </Space>
  );
}

function MethodCatalogList({state}: {state: TemplatesState}) {
  const rows = state.methods.catalog.map(c => ({
    id: `cat:${String(c.method_id)}`,
    code: String(c.method_id ?? ""),
    family: String(c.family ?? "-"),
    detail: Array.isArray(c.existing_capabilities) && c.existing_capabilities.length ? c.existing_capabilities.join(",") : "无 Recipe v1 映射",
  }));
  if (!rows.length) return <Typography.Text type="secondary" style={{fontSize: 12}}>{state.methods.catalogError ? `方法目录读取失败：${state.methods.catalogError}` : "方法目录为空或尚未加载"}</Typography.Text>;
  return (
    <ElementList
      key="method-catalog-element-list"
      title="方法目录（收录不等于可执行）"
      columns={["code", "family", "detail"]}
      labels={{code: "目录方法", family: "族", detail: "声明能力"}}
      rows={rows}
    />
  );
}

export function MethodWorkspaceView({state, actions}: {state: TemplatesState; actions: TemplatesActions}) {
  const t = state.tabs.method;
  const pairs = buildEntityRows(state.methods.items, "method");
  const byRow = new Map(pairs.map(p => [String(p.row.id), p.item]));
  const ms = t.methodSchema;

  return (
    <Space direction="vertical" size={12} style={{width: "100%"}}>
      <Card size="small" title="已保存训练方式版本（MethodRevision）" extra={<Tag>runnable=false</Tag>}>
        {state.methods.unavailable && (
          <Alert type="info" style={{marginBottom: 8}} message="MethodRevision 版本列表路由（GET /methods）尚未接入（404）；本会话保存的版本仍列在下方，也可先通过来源解析 / Chat 创建草案。" />
        )}
        {state.methods.error && <Alert type="warning" style={{marginBottom: 8}} message={state.methods.error} />}
        <ElementList
          key="method-saved-element-list"
          title="训练方式版本列表"
          columns={["name", "title", "revision", "detail", "digest"]}
          labels={{name: "方法 ID", title: "标题", revision: "版本", detail: "支持等级", digest: "Digest"}}
          rows={pairs.map(p => p.row)}
          onOpen={id => {
            const rec = byRow.get(id);
            if (rec) actions.openEntity("method", rec);
          }}
        />
      </Card>

      <Card size="small" title="方法 Schema 与参数范围编译结果">
        {ms ? (
          <Space direction="vertical" size={8} style={{width: "100%"}}>
            <Space wrap size={4}>
              <Tag color={ms.config_valid ? "green" : "red"}>{ms.config_valid ? "config_valid=true" : "config_valid=false"}</Tag>
              <Tag color={ms.support?.color}>{ms.support?.label ?? ms.support_level}</Tag>
              <Tag>revision {ms.method_revision}</Tag>
              {t.schemaStale && <Tag color="orange">参数已修改，保存前将重新编译</Tag>}
            </Space>
            <Descriptions size="small" column={1} items={[
              {key: "mid", label: "method_id", children: ms.method_id},
              {key: "mdg", label: "MethodRevision digest", children: <code>{ms.method_digest}</code>},
              {key: "sup", label: "支持等级说明", children: ms.support?.description ?? ms.support_level},
              {key: "blk", label: "运行阻塞原因", children: ms.run_block_reason ?? "未授予执行资格（需显式计划、准入与运行）"},
            ]} />
            <details>
              <summary>实际生效参数、未消费参数与来源（点击展开）</summary>
              <pre style={{fontSize: 12, overflowX: "auto"}}>{JSON.stringify({parameters: ms.parameters, unconsumed: ms.unconsumed_parameters, sources: ms.parameter_sources}, null, 2)}</pre>
            </details>
          </Space>
        ) : (
          <Typography.Text type="secondary">{t.schemaLoading ? "正在编译方法 Schema…" : "尚无 Schema 编译结果；可点击「保存前校验」或「刷新参数范围与冲突编译」。"}</Typography.Text>
        )}
      </Card>

      <Card size="small" title="本地方法目录">
        <MethodCatalogList state={state} />
      </Card>
    </Space>
  );
}

export function EvaluationWorkspaceView({state, actions}: {state: TemplatesState; actions: TemplatesActions}) {
  const t = state.tabs.evaluation;
  const pairs = buildEntityRows(state.protocols.items, "protocol");
  const byRow = new Map(pairs.map(p => [String(p.row.id), p.item]));
  const es = t.evalSchema;
  const pdg = es?.protocol_digest ?? (typeof t.lastSaved?.protocol_digest === "string" ? t.lastSaved.protocol_digest : null);

  return (
    <Space direction="vertical" size={12} style={{width: "100%"}}>
      <Card size="small" title="独立评测协议版本（EvaluationProtocolStore）" extra={<Tag color={es?.config_valid ? "green" : "default"}>{pdg ? `Protocol ${String(pdg).slice(0, 12)}…` : "未编译"}</Tag>}>
        {state.protocols.error && <Alert type="warning" style={{marginBottom: 8}} message={state.protocols.error} />}
        <ElementList
          key="eval-protocol-element-list"
          title="评测协议版本列表"
          columns={["name", "title", "revision", "detail", "digest"]}
          labels={{name: "协议 ID", title: "标题", revision: "协议版本", detail: "协议摘要", digest: "行摘要"}}
          rows={pairs.map(p => p.row)}
          onOpen={id => {
            const rec = byRow.get(id);
            if (rec) actions.openEntity("evaluation", rec);
          }}
        />
      </Card>

      <Card size="small" title="ProtocolDigest 与不可补偿门禁">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          {pdg ? (
            <Descriptions size="small" column={1} items={[
              {key: "pd", label: "protocol_digest", children: <code>{pdg}</code>},
              {key: "role", label: "role", children: es?.role ?? String(t.proposal.role ?? "DEV_SELECTION")},
              {key: "st", label: "Schema 校验", children: es ? (es.config_valid ? "config_valid=true" : "config_valid=false") : "未编译"},
            ]} />
          ) : (
            <Empty description="尚未编译 ProtocolDigest；点击右侧「编译 ProtocolDigest」或「保存前校验」" image={Empty.PRESENTED_IMAGE_SIMPLE} />
          )}
          {es && es.values && (
            <details>
              <summary>规范化协议值（指标、参考、解码、分域与方向、硬约束、排序、回退）</summary>
              <pre style={{fontSize: 12, overflowX: "auto"}}>{JSON.stringify(es.values, null, 2)}</pre>
            </details>
          )}
        </Space>
      </Card>
    </Space>
  );
}

export function PresetWorkspaceView({state, actions}: {state: TemplatesState; actions: TemplatesActions}) {
  const customPairs = buildEntityRows(state.presets.items, "preset").map(p => ({...p, builtin: false}));
  const builtinPairs = buildEntityRows(state.presets.builtin, "builtinPreset").map(p => ({...p, builtin: true}));
  const allPairs = [...customPairs, ...builtinPairs];
  const byRow = new Map(allPairs.map(p => [String(p.row.id), p]));
  const ms = state.tabs.preset.methodSchema;

  return (
    <Space direction="vertical" size={12} style={{width: "100%"}}>
      <Card size="small" title={`预设列表（自定义 ${customPairs.length} + 内置 ${builtinPairs.length}）`} extra={<Tag>runnable=false</Tag>}>
        {state.presets.unavailable && (
          <Alert type="info" style={{marginBottom: 8}} message="自定义预设存储路由（GET/POST /presets）尚未接入（404）；内置预设来自 /studio/method-presets，本会话保存的自定义预设仍保留在列表。" />
        )}
        <ElementList
          key="preset-list-element-list"
          title="预设版本列表（点击打开载入共享草案）"
          columns={["name", "title", "revision", "detail", "scope"]}
          labels={{name: "预设 ID", title: "标题", revision: "版本", detail: "目标方法", scope: "来源范围"}}
          rows={allPairs.map(p => p.row)}
          onOpen={rowId => {
            const found = byRow.get(rowId);
            if (found) actions.openEntity("preset", found.item, {builtin: found.builtin});
          }}
        />
      </Card>
      <Card size="small" title="预设应用后的参数视图（目标方法 Schema）">
        {ms ? (
          <Space direction="vertical" size={8} style={{width: "100%"}}>
            <Space wrap>
              <Tag color={ms.config_valid ? "green" : "red"}>{ms.config_valid ? "参数组合有效" : "参数组合无效/冲突"}</Tag>
              <Tag>{ms.method_id} r{ms.method_revision}</Tag>
            </Space>
            <details open>
              <summary>应用预设后的参数与来源</summary>
              <pre style={{fontSize: 12, overflowX: "auto"}}>{JSON.stringify({parameters: ms.parameters, parameter_sources: ms.parameter_sources, base_overrides: ms.base_overrides}, null, 2)}</pre>
            </details>
          </Space>
        ) : (
          <Typography.Text type="secondary">选择或编辑预设后自动编译参数视图。</Typography.Text>
        )}
      </Card>
    </Space>
  );
}

export function TemplateDesignerView({state, actions, onTabChange}: {
  state: TemplatesState;
  actions: TemplatesActions;
  onTabChange?: (tab: DesignerTab) => void;
}) {
  const activeTab = state.activeTab;
  const active = state.tabs[activeTab];
  const local = localDiagnosticsForTab(state, activeTab);

  const items = DESIGNER_TABS.map(tab => ({
    key: tab,
    label: TAB_LABELS[tab],
    children: null as React.ReactNode,
  }));

  const mainView = activeTab === "template"
    ? <TemplateWorkspaceView state={state} actions={actions} />
    : activeTab === "method"
      ? <MethodWorkspaceView state={state} actions={actions} />
      : activeTab === "evaluation"
        ? <EvaluationWorkspaceView state={state} actions={actions} />
        : <PresetWorkspaceView state={state} actions={actions} />;

  const sidebar = activeTab === "template"
    ? <TemplateSidebar t={active} state={state} actions={actions} />
    : activeTab === "method"
      ? <MethodSidebar t={active} state={state} actions={actions} />
      : activeTab === "evaluation"
        ? <EvaluationSidebar t={active} state={state} actions={actions} />
        : <PresetSidebar t={active} state={state} actions={actions} />;

  return (
    <div className="r6-template-designer" data-testid="r6-template-designer" data-active-tab={activeTab}>
      <Alert
        type="info"
        showIcon
        style={{marginBottom: 12}}
        message="模板 · 训练方式 · 评测方式 · 预设（四页签共用 Chat / 表单草案架构）"
        description="Chat 与表单读写同一个 proposal（01D DraftRevision）；宿主侧栏编辑、de-ui 显示；保存前强制校验，修改派生新版本（版本只增不改）；冲突保留本地草案，绝不自动执行或自动采纳。"
      />
      {!state.project && (
        <Alert type="warning" showIcon style={{marginBottom: 12}} message="未选择项目" description="请在工作台右上角选择或创建一个项目后再保存版本；当前可浏览表单结构。" />
      )}
      <Card size="small" style={{marginBottom: 12}}>
        <Space wrap size={8}>
          <Tag color="geekblue">页签：{TAB_LABELS[activeTab]}</Tag>
          <Tag>intent: {active.intent}</Tag>
          <Tag>session: {active.sessionId}</Tag>
          <Tag color={active.chatDraft ? "blue" : "default"}>
            Chat 草案 {active.chatDraft ? `r${active.chatDraft.revision}` : "未持久化"}
          </Tag>
          <Tag color={local.valid ? "green" : "red"}>{local.valid ? "本地预检 OK" : `本地预检 ${local.diagnostics.filter(d => d.severity === "error").length} 错误`}</Tag>
          <Tag color="default">非执行草案（autostart=false）</Tag>
        </Space>
      </Card>

      <TabsWithExplicitLabels items={items} activeTab={activeTab} onChange={tab => {
        void actions.setActiveTab(tab);
        onTabChange?.(tab);
      }} />

      <Row gutter={[16, 16]} style={{marginTop: 12}}>
        <Col xs={24} xl={15} className="de-ui-display-column">
          {active.chatLoading && <div style={{marginBottom: 8}}><Spin size="small" /> 正在同步 Chat 会话…</div>}
          <Card size="small" title={`${TAB_LABELS[activeTab]}对话（de-ui Chat · 与表单共用草案）`} style={{marginBottom: 12}}>
            <div style={{["--de-height" as string]: "360px", ["--de-accent" as string]: "#176b63"} as React.CSSProperties}>
              <ElementChat
                key={`${state.project ?? "no-project"}:${active.sessionId}`}
                title={`${TAB_LABELS[activeTab]}共享草案对话`}
                messages={active.messages.map(m => ({id: m.id, role: m.role, text: m.text}))}
                onSend={state.project ? (text, ctx) => actions.sendChat(activeTab, text, ctx) : undefined}
              />
            </div>
          </Card>
          <div data-testid={`tab-display-${activeTab}`}>{mainView}</div>
        </Col>
        <Col xs={24} xl={9} className="host-sidebar-column">
          <aside aria-label="宿主侧栏编辑" style={{display: "block"}}>
            <div data-testid={`host-sidebar-${activeTab}`}>{sidebar}</div>
          </aside>
        </Col>
      </Row>
    </div>
  );
}

import {Tabs} from "antd";

function TabsWithExplicitLabels({items, activeTab, onChange}: {
  items: Array<{key: DesignerTab; label: string; children: React.ReactNode}>;
  activeTab: DesignerTab;
  onChange: (tab: DesignerTab) => void;
}) {
  return <Tabs activeKey={activeTab} items={items} onChange={key => onChange(key as DesignerTab)} />;
}

export type TemplateDesignerPanelProps = {
  project?: string | null;
  projectId?: string | null;
  client?: TemplatesClient;
  initialTab?: DesignerTab;
  tab?: DesignerTab;
  onTabChange?: (tab: DesignerTab) => void;
  objectiveRef?: EntityRef | null;
  hashRoute?: string | null;
  requestKeyFactory?: () => string;
  /** Optional R6 09B bridge: open an existing template ChatStore session on mount/change. */
  initialSessionId?: string;
};

export function TemplateDesignerPanel({
  project, projectId, client, initialTab, tab, onTabChange, objectiveRef, hashRoute, requestKeyFactory,
  initialSessionId,
}: TemplateDesignerPanelProps) {
  const effectiveProject = project !== undefined ? project : (projectId ?? null);
  const resolvedInitialTab = tab ?? initialTab ?? parseDesignerTabFromRoute(hashRoute) ?? "template";
  const resolvedClient = useMemo(() => client ?? createTemplatesClient(), [client]);

  const [state, reactDispatch] = useReducer(
    templatesReducer,
    templatesInitialState(effectiveProject, resolvedInitialTab),
  );
  const stateRef = useRef(state);
  stateRef.current = state;

  const dispatch = useCallback((action: Parameters<typeof templatesReducer>[1]) => {
    stateRef.current = templatesReducer(stateRef.current, action);
    reactDispatch(action);
  }, []);

  const objectiveKey = objectiveRef
    ? `${objectiveRef.project_id}:${objectiveRef.kind}:${objectiveRef.id}:${objectiveRef.revision}:${objectiveRef.digest}`
    : "";

  const controller = useMemo(
    () => createTemplatesController({
      project: effectiveProject,
      client: resolvedClient,
      getState: () => stateRef.current,
      dispatch,
      ...(objectiveRef ? {objectiveRef} : {}),
      ...(requestKeyFactory ? {requestKeyFactory} : {}),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [effectiveProject, resolvedClient, dispatch, objectiveKey, requestKeyFactory],
  );

  const initialTabRef = useRef(resolvedInitialTab);
  const bridgePrevRef = useRef<{project: string | null; sessionId?: string | null; controller: unknown} | null>(null);
  const bridgeTokenRef = useRef(0);
  const sessionQueueRef = useRef<Promise<void>>(Promise.resolve());

  // Dispose controller only on unmount or controller identity change (never on session prop change).
  useEffect(() => {
    return () => controller.dispose();
  }, [controller]);

  // Single serialized session/project bridge (no concurrent setSessionId or stale session refs).
  useEffect(() => {
    const prev = bridgePrevRef.current;
    const controllerChanged = prev === null || prev.controller !== controller;
    const plan = planTemplateSessionBridge(
      prev ? {project: prev.project, sessionId: prev.sessionId} : null,
      effectiveProject, initialSessionId,
      {localDirty: Boolean(stateRef.current.tabs.template.dirty), controllerChanged},
    );
    bridgePrevRef.current = {project: effectiveProject, sessionId: initialSessionId, controller};
    if (plan.kind === "none") return;
    const token = ++bridgeTokenRef.current;
    if (plan.dispatchReset) {
      dispatch({type: "reset/project", project: effectiveProject, epoch: stateRef.current.epoch + 1, initialTab: initialTabRef.current});
    }
    const run = async () => {
      if (token !== bridgeTokenRef.current) return;
      if (plan.kind === "project_init") {
        if (plan.sessionId && effectiveProject) {
          await controller.setSessionId("template", plan.sessionId, {force: true});
        }
        if (token !== bridgeTokenRef.current) return;
        await controller.refresh();
      } else if (plan.kind === "session_change" && plan.sessionId) {
        await controller.setSessionId("template", plan.sessionId, {force: plan.force});
      }
    };
    sessionQueueRef.current = sessionQueueRef.current.then(run, run);
  }, [effectiveProject, controller, initialSessionId, dispatch]);

  const prevControlledTab = useRef<DesignerTab | undefined>(tab);
  useEffect(() => {
    if (tab && tab !== state.activeTab) {
      void controller.setActiveTab(tab);
    }
    prevControlledTab.current = tab;
  }, [tab, controller, state.activeTab]);

  return (
    <TemplateDesignerView
      state={state}
      actions={controller}
      onTabChange={next => {
        if (!tab) dispatch({type: "tab/set", tab: next});
        onTabChange?.(next);
      }}
    />
  );
}

export const TemplatesPanel = TemplateDesignerPanel;
export const TemplateDesigner = TemplateDesignerPanel;

export type {TemplatesState, TemplatesActions, TabDraftState};
