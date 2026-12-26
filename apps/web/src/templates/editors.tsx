/**
 * Host-sidebar editing controls for R6 05B ("宿主侧栏编辑，de-ui 显示").
 *
 * All edits mutate the shared `proposal` via TemplatesActions. Invalid form input
 * stays in `proposal` (never overwritten by schema fallback values) so validation
 * messages and user text remain visible together.
 */
import {useEffect, useRef, useState} from "react";
import {
  Alert, AutoComplete, Button, Card, Collapse, Divider, Input, InputNumber, Select, Space, Switch, Tag, Typography,
} from "antd";
import type {ReactNode} from "react";
import {
  CAPABILITY_CATALOG, DATASET_ROLES, DIMENSIONS, DIMENSION_LABELS, EVAL_ROLES, EXTERNAL_CHANNELS,
  FIELD_DIMENSION, JOIN_MODES, METRIC_CATALOG, METHOD_FIELD_META, NODE_KINDS, PORT_TYPES,
  SUCCESS_OR_EXPLICIT_POLICY_SKIP, VIEWS, type PortSpec,
} from "./catalog.ts";
import {
  edgesArray, inputPortsForNode, nodesArray, outputPortsForNode, slotPortSpec, sourceOptionsForPort,
} from "./model.ts";
import type {TemplatesActions, TabDraftState, TemplatesState} from "./controller.ts";
import {isHex64, isObj, refFromRecord} from "./types.ts";
import type {Dict, EntityRef, MethodFieldSpec} from "./types.ts";

function numOrNull(v: unknown): number | null {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) return Number(v);
  return null;
}

export function JsonDraftEditor({label, value, onApply, rows = 5, allowArray = false, hint, applyLabel}: {
  label: string;
  value: unknown;
  onApply: (parsed: unknown) => void;
  rows?: number;
  allowArray?: boolean;
  hint?: string;
  applyLabel?: string;
}) {
  const serialized = JSON.stringify(value ?? (allowArray ? [] : {}), null, 2);
  const [text, setText] = useState(serialized);
  const [err, setErr] = useState<string | null>(null);
  const lastExternal = useRef(serialized);
  useEffect(() => {
    if (serialized !== lastExternal.current) {
      lastExternal.current = serialized;
      setText(serialized);
      setErr(null);
    }
  }, [serialized]);

  return (
    <div style={{marginBottom: 8}}>
      <Typography.Text strong>{label}</Typography.Text>
      {hint && <div><Typography.Text type="secondary" style={{fontSize: 12}}>{hint}</Typography.Text></div>}
      <Input.TextArea
        aria-label={label}
        rows={rows}
        value={text}
        onChange={e => setText(e.target.value)}
        spellCheck={false}
        style={{fontFamily: "ui-monospace, monospace", fontSize: 12, marginTop: 4}}
      />
      {err && <Alert type="error" showIcon style={{marginTop: 4}} message={err} />}
      <Button size="small" style={{marginTop: 4}} onClick={() => {
        try {
          const parsed: unknown = JSON.parse(text);
          if (Array.isArray(parsed)) {
            if (!allowArray) throw new Error("此处需要 JSON 对象（{...}），不接受数组");
            onApply(parsed);
          } else if (isObj(parsed)) {
            onApply(parsed);
          } else {
            throw new Error("JSON 根节点必须是对象" + (allowArray ? "或数组" : ""));
          }
          setErr(null);
        } catch (e) {
          setErr("JSON 未应用（原草案未改动）：" + (e instanceof Error ? e.message : String(e)));
        }
      }} aria-label={`应用-${label}`}>{applyLabel ?? "应用 JSON"}</Button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Shared schema-driven parameter controls (MethodRevision & Preset)
// ---------------------------------------------------------------------------

export function MethodFieldsEditor({proposal, schema, variant, onChangeParam, schemaLoading}: {
  proposal: Dict;
  schema: TemplatesState["tabs"]["method"]["methodSchema"];
  variant: "method" | "preset";
  onChangeParam: (name: string, value: unknown) => void;
  schemaLoading?: boolean;
}) {
  const params = isObj(proposal.parameters) ? proposal.parameters : {};
  const schemaFields = new Map<string, MethodFieldSpec>();
  if (schema) {
    for (const dim of schema.dimensions ?? []) {
      for (const f of dim.fields ?? []) schemaFields.set(f.name, f);
    }
  }

  const allNames = Object.keys(FIELD_DIMENSION);
  const byDim = (dim: string): Array<{spec: MethodFieldSpec; explicit: boolean}> => {
    const out: Array<{spec: MethodFieldSpec; explicit: boolean}> = [];
    for (const name of allNames) {
      if ((FIELD_DIMENSION[name] ?? "optimization") !== dim) continue;
      const sf = schemaFields.get(name);
      const meta = METHOD_FIELD_META[name] ?? {label: name, type: "string", widget: "Input"};
      const base: MethodFieldSpec = sf ?? {
        name, field: name, label: meta.label, dimension: dim, type: meta.type, widget: meta.widget,
        default: "", options: meta.options ?? null, option_labels: meta.optionLabels ?? {}, editable: name !== "alpha",
        visible: true, read_only: name === "alpha", value: params[name],
      };
      const visible = variant === "preset" ? (base.visible !== false || name in params) : base.visible !== false;
      if (!visible) continue;
      out.push({spec: base, explicit: Object.prototype.hasOwnProperty.call(params, name)});
    }
    return out;
  };

  const renderField = (spec: MethodFieldSpec, explicit: boolean): ReactNode => {
    const name = spec.name;
    const resolvedFallback = variant === "preset"
      ? (schema?.parameters?.[name] ?? schema?.all_values?.[name] ?? spec.default)
      : (spec.value ?? spec.default);
    const rawVal = explicit ? params[name] : resolvedFallback;
    const disabled = variant === "method" ? (!spec.editable || spec.read_only === true) : false;
    const fieldErrors = (schema?.field_errors ?? []).filter(fe => fe.field === name || fe.field.endsWith(`.${name}`));

    let control: ReactNode;
    const widget = spec.widget ?? METHOD_FIELD_META[name]?.widget ?? "Input";
    if (widget === "InputNumber" || spec.type === "integer" || spec.type === "number") {
      control = (
        <InputNumber
          aria-label={name}
          value={typeof rawVal === "number" || typeof rawVal === "string" ? (rawVal as never) : undefined}
          disabled={disabled || schemaLoading}
          min={spec.range?.minimum !== undefined ? Number(spec.range.minimum) : (typeof spec.minimum === "number" ? spec.minimum : undefined)}
          max={spec.range?.maximum !== undefined ? Number(spec.range.maximum) : (typeof spec.maximum === "number" ? spec.maximum : undefined)}
          step={name === "learning_rate" ? 0.00001 : undefined}
          style={{width: "100%"}}
          onChange={(v: unknown) => onChangeParam(name, numOrNull(v) ?? v)}
        />
      );
    } else if (widget === "Switch" || spec.type === "boolean") {
      control = <Switch aria-label={name} checked={Boolean(rawVal)} disabled={disabled || schemaLoading} onChange={(checked: boolean) => onChangeParam(name, checked)} />;
    } else if (widget === "SelectTags" || spec.type === "list[string]") {
      control = (
        <Select
          mode="tags"
          aria-label={name}
          style={{width: "100%"}}
          value={Array.isArray(rawVal) ? rawVal.map(String) : []}
          disabled={disabled || schemaLoading}
          onChange={(vals: string[]) => onChangeParam(name, vals)}
        />
      );
    } else if (widget === "Select" && Array.isArray(spec.options) && spec.options.length) {
      const opts = spec.options.map(o => ({value: String(o), label: spec.option_labels?.[String(o)] ?? String(o)}));
      control = (
        <Select
          aria-label={name}
          style={{width: "100%"}}
          value={rawVal === undefined || rawVal === null ? undefined : String(rawVal)}
          disabled={disabled || schemaLoading}
          options={opts}
          onChange={(v: string) => onChangeParam(name, v)}
        />
      );
    } else {
      control = (
        <Input
          aria-label={name}
          value={rawVal === undefined || rawVal === null ? "" : String(rawVal)}
          disabled={disabled || schemaLoading}
          onChange={e => onChangeParam(name, e.target.value)}
        />
      );
    }

    return (
      <div key={name} data-param={name} style={{marginBottom: 10, paddingBottom: 8, borderBottom: "1px dashed #eef2f3"}}>
        <Space size={4} wrap style={{marginBottom: 4}}>
          <Typography.Text strong>{spec.label}</Typography.Text>
          <Tag color={explicit ? "blue" : "default"} style={{fontSize: 11}}>
            {explicit ? (variant === "preset" ? "预设覆盖" : "方法显式值") : "默认"}
          </Tag>
          {spec.native_consumed === false && <Tag color="orange" style={{fontSize: 11}}>Recipe 未直接消费</Tag>}
          {explicit && (
            <Button type="link" size="small" onClick={() => onChangeParam(name, undefined)}>
              {variant === "preset" ? "移除覆盖" : "恢复方法默认"}
            </Button>
          )}
        </Space>
        {control}
        <div style={{fontSize: 11, color: "#6b7d82", marginTop: 2}}>
          <code>{name}</code> · {spec.parameter_source ? `来源 ${spec.parameter_source}` : (disabled ? "只读/原生派生" : "可编辑")}
        </div>
        {fieldErrors.map((fe, i) => <Alert key={i} type="error" style={{marginTop: 4}} message={`${fe.reason}${fe.code ? `（${fe.code}）` : ""}`} />)}
      </div>
    );
  };

  const panels = DIMENSIONS.map(d => {
    const items = byDim(d);
    return {
      key: d,
      label: `${DIMENSION_LABELS[d]}（${items.length}）`,
      children: items.length
        ? <div>{items.map(({spec, explicit}) => renderField(spec, explicit))}</div>
        : <Typography.Text type="secondary">当前方法/取值下无适用字段</Typography.Text>,
    };
  });

  return (
    <div className="method-fields-editor">
      {schemaLoading && <Alert type="info" message="正在刷新方法 Schema 编译…" style={{marginBottom: 8}} />}
      <Collapse size="small" defaultActiveKey={["update", "loading", "optimization", "schedule", "sampling"]} items={panels} />
    </div>
  );
}

function setParamInProposal(proposal: Dict, name: string, value: unknown): Dict {
  const nextParams: Dict = {...(isObj(proposal.parameters) ? proposal.parameters : {})};
  if (value === undefined) delete nextParams[name];
  else nextParams[name] = value;
  return {...proposal, parameters: nextParams};
}

// ---------------------------------------------------------------------------
// Common sidebar pieces (header info, conflict banner, import/export, messages)
// ---------------------------------------------------------------------------

export function ConflictBanner({t, actions}: {t: TabDraftState; actions: TemplatesActions}) {
  if (!t.conflict) return null;
  const isSave = t.conflict.kind === "save";
  return (
    <Alert
      type="error"
      showIcon
      className="version-conflict-banner"
      data-conflict-kind={t.conflict.kind}
      message={`版本冲突（${isSave ? "实体版本保存" : "Chat 草案版本"}）：本地草案已完整保留`}
      description={
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <Typography.Text style={{fontSize: 12}}>{t.conflict.message}</Typography.Text>
          <Typography.Text type="secondary" style={{fontSize: 12}}>
            本地 proposal 未回滚、未覆盖；服务端版本也未被强行覆盖。请选择解决方式：
          </Typography.Text>
          <Space wrap>
            <Button size="small" type="primary" onClick={() => void actions.resolveConflictDerive(t.tab)}>
              {isSave ? "保留草案并派生保存" : "保留草案并派生新 DraftRevision"}
            </Button>
            <Button size="small" danger onClick={() => void actions.reloadFromServer(t.tab)}>
              载入服务端版本替换本地（放弃冲突本地修改）
            </Button>
            <Button size="small" onClick={() => actions.dismissConflict(t.tab)}>暂不处理（保留草案）</Button>
          </Space>
        </Space>
      }
    />
  );
}

export function StatusNotices({t, actions}: {t: TabDraftState; actions: TemplatesActions}) {
  return (
    <>
      {t.error && (
        <Alert type="error" showIcon closable onClose={() => actions.clearMessages(t.tab)} message={t.error} style={{marginBottom: 8}} />
      )}
      {t.notice && (
        <Alert type="info" showIcon closable onClose={() => actions.clearMessages(t.tab)} message={t.notice} style={{marginBottom: 8}} />
      )}
    </>
  );
}

function ImportExportCard({t, actions}: {t: TabDraftState; actions: TemplatesActions}) {
  const [jsonText, setJsonText] = useState("");
  const [copyId, setCopyId] = useState("");
  const tRef = useRef(t);
  tRef.current = t;

  let exportPreview: unknown;
  if (t.tab === "template") {
    exportPreview = {
      schema: "xmodel.r6.template.v1", schema_version: 1,
      template_id: t.proposal.template_id, title: t.proposal.title,
      slots: t.proposal.slots, nodes: t.proposal.nodes, edges: t.proposal.edges,
      parameters: t.proposal.parameters, conditions: t.proposal.conditions,
      protocol: t.proposal.protocol ?? null, notes: t.proposal.notes ?? [],
    };
  } else if (t.tab === "method") {
    exportPreview = {proposal_type: "method", method_id: t.proposal.method_id, title: t.proposal.title, parameters: t.proposal.parameters, sources: t.proposal.sources};
  } else if (t.tab === "preset") {
    exportPreview = {proposal_type: "preset", preset_id: t.proposal.preset_id, method_id: t.proposal.method_id, title: t.proposal.title, parameters: t.proposal.parameters};
  } else {
    exportPreview = {
      eval_method: {
        method_id: t.proposal.method_id, title: t.proposal.title, role: t.proposal.role,
        metrics: t.proposal.metrics, decoding: t.proposal.decoding, directions: t.proposal.directions,
        domains: t.proposal.domains, references: t.proposal.references,
      },
      selection_policy: {
        policy_id: t.proposal.policy_id, hard_constraints: t.proposal.hard_constraints,
        ranking: t.proposal.ranking, fallback: t.proposal.fallback,
      },
    };
  }

  return (
    <Card size="small" title="复制、导入与导出" className="template-import-export">
      <Space direction="vertical" size={8} style={{width: "100%"}}>
        <Space.Compact block>
          <Input
            aria-label="复制目标新 ID"
            placeholder={`新 ID（默认副本后缀）`}
            value={copyId}
            onChange={e => setCopyId(e.target.value)}
          />
          <Button onClick={() => {
            const curId = String(t.proposal.template_id ?? t.proposal.method_id ?? t.proposal.preset_id ?? "item");
            const target = copyId.trim() || `${curId}-copy`;
            actions.duplicateDraft(t.tab, target);
          }}>复制为新 ID</Button>
        </Space.Compact>
        <Typography.Text type="secondary" style={{fontSize: 12}}>
          导入支持 {t.tab === "template" ? "TemplateRevision、{template}、DraftRevision/ChatView、proposal" : t.tab === "evaluation" ? "协议版本（含 eval_method/selection_policy）、EvalMethod、DraftRevision" : "MethodRevision/Preset、DraftRevision、裸 proposal"}。
          跨项目内容走显式导入并形成新引用。
        </Typography.Text>
        <Input.TextArea
          aria-label="导入 JSON 文本"
          rows={4}
          placeholder='粘贴 JSON 后点击「导入 JSON 草案」'
          value={jsonText}
          onChange={e => setJsonText(e.target.value)}
          spellCheck={false}
        />
        <Space wrap>
          <Button size="small" disabled={!jsonText.trim() || t.chatLoading} onClick={() => {
            void actions.importJson(t.tab, jsonText).then(ok => { if (ok) setJsonText(""); });
          }}>导入 JSON 草案</Button>
          <label style={{display: "inline-block"}}>
            <input
              type="file"
              aria-label="选择 JSON 文件导入"
              accept=".json,application/json"
              style={{fontSize: 12}}
              onChange={e => {
                const file = e.target.files?.[0];
                if (!file) return;
                void file.text().then(text => actions.importJson(tRef.current.tab, text));
                e.target.value = "";
              }}
            />
          </label>
        </Space>
        <Collapse size="small" items={[{
          key: "export",
          label: "查看 / 复制当前共享草案 JSON",
          children: <Input.TextArea aria-label="导出草案 JSON" readOnly rows={8} value={JSON.stringify(exportPreview, null, 2)} style={{fontFamily: "ui-monospace, monospace", fontSize: 12}} />,
        }]} />
      </Space>
    </Card>
  );
}

function SessionSyncCard({t, actions, saveLabel}: {t: TabDraftState; actions: TemplatesActions; saveLabel: string}) {
  const [sessionInput, setSessionInput] = useState(t.sessionId);
  useEffect(() => setSessionInput(t.sessionId), [t.sessionId]);
  const planRevisionHint = t.baseRef
    ? (t.storeRevision >= 1 && t.baseRef.revision === t.storeRevision ? `r${t.storeRevision + 1}（派生自 r${t.baseRef.revision}）` : `r${t.storeRevision + 1}`)
    : "r1（新 lineage）";

  return (
    <Card
      size="small"
      title="共享草案 · 保存与校验"
      extra={<Tag color={t.dirty ? "orange" : "green"}>{t.dirty ? "未同步到 Chat" : "已与 Chat 同步"}</Tag>}
      className="session-sync-card"
    >
      <Space direction="vertical" size={8} style={{width: "100%"}}>
        <Space size={4} wrap style={{fontSize: 12}}>
          <Tag>Chat session: {t.sessionId}</Tag>
          <Tag color="blue">DraftRevision {t.chatDraft ? `r${t.chatDraft.revision}` : "未创建"}</Tag>
          {t.chatDraft && <Tag>state {t.chatDraft.state} · {t.chatDraft.source}</Tag>}
          <Tag color="purple">目标保存版本 {planRevisionHint}</Tag>
        </Space>
        <Typography.Text type="secondary" style={{fontSize: 12}}>
          Chat 与宿主侧栏表单读写同一个 proposal；实体版本行只增不改，确认或保存均不授予执行/训练/采纳权限（runnable=false）。
        </Typography.Text>
        <Space wrap>
          <Button size="small" loading={t.syncing} onClick={() => void actions.syncDraft(t.tab)} aria-label="同步草案到 Chat">
            同步草案到 Chat
          </Button>
          <Button size="small" loading={t.syncing} onClick={() => void actions.confirmDraft(t.tab)} aria-label="确认草案（不执行）">
            确认草案（不执行）
          </Button>
        </Space>
        <Space.Compact block>
          <Input aria-label="Chat 会话 ID" value={sessionInput} onChange={e => setSessionInput(e.target.value)} placeholder="切换 Chat session_id" />
          <Button size="small" onClick={() => void actions.setSessionId(t.tab, sessionInput)}>打开会话</Button>
        </Space.Compact>
        <Divider style={{margin: "4px 0"}} />
        <Space wrap>
          <Button size="small" loading={t.validating || t.schemaLoading} onClick={() => void actions.validateCurrent(t.tab)} aria-label="保存前校验">
            保存前校验
          </Button>
          <Button size="small" type="primary" loading={t.saving} disabled={t.saving} onClick={() => void actions.saveCurrent(t.tab)} aria-label={saveLabel}>
            {saveLabel}
          </Button>
          {t.lastSaved && (
            <Button size="small" loading={t.saving} onClick={() => void actions.saveCurrent(t.tab, {force: true})}>
              强制派生版本
            </Button>
          )}
        </Space>
        <StatusNotices t={t} actions={actions} />
        <ConflictBanner t={t} actions={actions} />
      </Space>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Template tab host sidebar
// ---------------------------------------------------------------------------

function EditableJsonValue({label, value, onApply, hint}: {label: string; value: unknown; onApply: (v: unknown) => void; hint?: string}) {
  return <JsonDraftEditor label={label} value={value} onApply={onApply} rows={4} hint={hint} />;
}

function SlotsEditor({t, actions}: {t: TabDraftState; actions: TemplatesActions}) {
  const [name, setName] = useState("");
  const [type, setType] = useState("ModelRef");
  const [role, setRole] = useState<string | undefined>("student");
  const [required, setRequired] = useState(true);
  const slots = Array.isArray(t.proposal.slots) ? t.proposal.slots.filter(isObj) : [];

  return (
    <Card size="small" title={`输入槽（${slots.length}）`}>
      <Space direction="vertical" size={6} style={{width: "100%"}}>
        {slots.map((s, i) => {
          const sname = String(s.name ?? "");
          const ps = slotPortSpec(s);
          const ptype = typeof ps?.type === "string" ? ps.type : (Array.isArray(ps?.type) ? ps.type.join("|") : "ModelRef");
          const isModel = ptype === "ModelRef";
          const isDataset = ptype === "DatasetManifest";
          return (
            <Card size="small" key={`${sname}:${i}`} styles={{body: {padding: 8}}}>
              <Space direction="vertical" size={4} style={{width: "100%"}}>
                <Space wrap>
                  <Tag color="geekblue">{sname}</Tag>
                  <Switch
                    size="small"
                    aria-label={`必需输入槽 ${sname}`}
                    checked={s.required !== false}
                    onChange={(checked: boolean) => actions.updateSlot(sname, {required: checked})}
                  />
                  <Typography.Text type="secondary" style={{fontSize: 12}}>必需</Typography.Text>
                  <Button size="small" danger onClick={() => actions.removeSlot(sname)}>删除槽</Button>
                </Space>
                <Space wrap>
                  <Select
                    size="small"
                    aria-label={`输入槽类型 ${sname}`}
                    style={{minWidth: 190}}
                    value={ptype}
                    showSearch
                    options={PORT_TYPES.map(pt => ({value: pt, label: pt}))}
                    onChange={(v: string) => {
                      const newRole = v === "ModelRef" ? (role ?? "student") : v === "DatasetManifest" ? (s.role as string ?? "FIT") : null;
                      actions.updateSlot(sname, {type: v, role: newRole, view: v === "DatasetManifest" ? (VIEWS[String(newRole)]?.[0] ?? null) : null});
                    }}
                  />
                  {isModel && (
                    <Select
                      size="small" aria-label={`输入槽角色 ${sname}`} style={{width: 110}} allowClear
                      value={ps?.role ?? undefined}
                      options={[{value: "student", label: "student"}, {value: "teacher", label: "teacher"}]}
                      onChange={(v: string | undefined) => actions.updateSlot(sname, {role: v ?? null})}
                    />
                  )}
                  {isDataset && (
                    <Select
                      size="small" aria-label={`数据角色 ${sname}`} style={{width: 180}}
                      value={ps?.role ?? "FIT"}
                      options={DATASET_ROLES.map(r => ({value: r, label: r}))}
                      onChange={(v: string) => actions.updateSlot(sname, {role: v, view: VIEWS[v]?.[0] ?? null})}
                    />
                  )}
                  {isDataset && (
                    <Select
                      size="small" aria-label={`数据视图 ${sname}`} style={{width: 220}} allowClear
                      value={ps?.view ?? undefined}
                      options={(VIEWS[String(ps?.role ?? "FIT")] ?? []).map(v => ({value: v, label: v}))}
                      onChange={(v: string | undefined) => actions.updateSlot(sname, {view: v ?? null})}
                    />
                  )}
                </Space>
              </Space>
            </Card>
          );
        })}
        <Divider style={{margin: "4px 0"}}>新增输入槽</Divider>
        <Space.Compact block>
          <Input size="small" aria-label="新输入槽名称" placeholder="如 fit 或 budget" value={name} onChange={e => setName(e.target.value)} />
          <Button size="small" type="primary" onClick={() => {
            actions.addSlot({name, type, role: type === "ModelRef" ? (role ?? "student") : type === "DatasetManifest" ? (role || "FIT") : null, view: type === "DatasetManifest" ? (VIEWS[role || "FIT"]?.[0] ?? null) : null, required});
            setName("");
          }}>添加槽</Button>
        </Space.Compact>
        <Space wrap size={4}>
          <Select size="small" aria-label="新输入槽类型" style={{width: 200}} value={type} showSearch options={PORT_TYPES.map(pt => ({value: pt, label: pt}))} onChange={(v: string) => {
            setType(v);
            if (v === "ModelRef") setRole("student");
            else if (v === "DatasetManifest") setRole("FIT");
            else setRole(undefined);
          }} />
          {type === "ModelRef" && <Select size="small" aria-label="新输入槽角色" style={{width: 110}} value={role} options={["student", "teacher"].map(r => ({value: r, label: r}))} onChange={setRole} />}
          {type === "DatasetManifest" && <Select size="small" aria-label="新输入槽数据角色" style={{width: 170}} value={role ?? "FIT"} options={DATASET_ROLES.map(r => ({value: r, label: r}))} onChange={setRole} />}
          <Switch size="small" checked={required} onChange={setRequired} aria-label="新输入槽必需" />
          <Typography.Text type="secondary" style={{fontSize: 12}}>必需</Typography.Text>
        </Space>
      </Space>
    </Card>
  );
}

function EdgeEditor({t, actions}: {t: TabDraftState; actions: TemplatesActions}) {
  const [editing, setEditing] = useState<{source: string; target: string} | null>(null);
  const [source, setSource] = useState("");
  const [target, setTarget] = useState("");
  const [conditional, setConditional] = useState(false);
  const edges = edgesArray(t.proposal);

  const sourceOptions = [
    ...(Array.isArray(t.proposal.slots) ? t.proposal.slots.filter(isObj).map(s => `input.${String(s.name)}`) : []),
    ...nodesArray(t.proposal).flatMap(n => [
      String(n.id),
      ...Object.keys(outputPortsForNode(n)).map(pn => `${String(n.id)}.${pn}`),
    ]),
  ];
  const targetOptions = nodesArray(t.proposal).flatMap(n => [
    String(n.id),
    ...Object.keys(inputPortsForNode(n)).map(pn => `${String(n.id)}.${pn}`),
  ]);

  return (
    <Card size="small" title={`连线与改边（${edges.length}）`} className="template-edges-editor">
      <Space direction="vertical" size={8} style={{width: "100%"}}>
        <Typography.Text type="secondary" style={{fontSize: 12}}>
          数据边：input.槽 → node.端口 或 node.输出端口 → node.输入端口；控制依赖：node → node（不带端口）。
        </Typography.Text>
        {edges.map(e => {
          const isEdit = editing?.source === e.source && editing?.target === e.target;
          return (
            <div key={`${e.source}->${e.target}`} style={{padding: "6px 0", borderBottom: "1px solid #f0f4f5"}}>
              <Space size={4} wrap>
                <code style={{fontSize: 12}}>{e.source} → {e.target}</code>
                {e.conditional && <Tag color="orange">conditional</Tag>}
                <Button size="small" type="link" onClick={() => {
                  setEditing({source: e.source, target: e.target});
                  setSource(e.source); setTarget(e.target); setConditional(e.conditional);
                }}>{isEdit ? "编辑中" : "改边"}</Button>
                <Button size="small" type="link" danger onClick={() => {
                  if (isEdit) { setEditing(null); setSource(""); setTarget(""); setConditional(false); }
                  actions.removeEdge(e.source, e.target);
                }}>删除边</Button>
              </Space>
            </div>
          );
        })}
        <Divider style={{margin: "4px 0"}}>{editing ? `修改边 ${editing.source} → ${editing.target}` : "添加边"}</Divider>
        <AutoComplete
          aria-label="边 source"
          style={{width: "100%"}} size="small" value={source} onChange={setSource}
          placeholder="源：input.slot 或 node.out_port 或 node（控制）"
          options={sourceOptions.map(v => ({value: v}))}
          filterOption={(input, opt) => String(opt?.value ?? "").toLowerCase().includes(input.toLowerCase())}
        />
        <AutoComplete
          aria-label="边 target"
          style={{width: "100%"}} size="small" value={target} onChange={setTarget}
          placeholder="目标：node.in_port（数据）或 node（控制）"
          options={targetOptions.map(v => ({value: v}))}
          filterOption={(input, opt) => String(opt?.value ?? "").toLowerCase().includes(input.toLowerCase())}
        />
        <Space size={6}>
          <Switch size="small" aria-label="边 conditional" checked={conditional} onChange={setConditional} />
          <Typography.Text style={{fontSize: 12}}>conditional（允许策略跳过，需配合 success_or_explicit_policy_skip）</Typography.Text>
        </Space>
        <Space wrap>
          <Button size="small" type="primary" onClick={() => {
            if (editing) {
              actions.updateEdge(editing.source, editing.target, {source, target, conditional});
              setEditing(null);
            } else {
              actions.addEdge(source, target, conditional);
            }
            setSource(""); setTarget(""); setConditional(false);
          }}>{editing ? "保存改边" : "添加边"}</Button>
          {editing && <Button size="small" onClick={() => { setEditing(null); setSource(""); setTarget(""); setConditional(false); }}>取消改边</Button>}
        </Space>
      </Space>
    </Card>
  );
}

function NodeEditor({t, actions, methodOpts, presetOpts}: {
  t: TabDraftState;
  actions: TemplatesActions;
  methodOpts: Array<{value: string; label: string}>;
  presetOpts: Array<{value: string; label: string}>;
}) {
  const [newKind, setNewKind] = useState<string>("capability");
  const [newCap, setNewCap] = useState<string>("evaluation.generate_score");
  const nodes = nodesArray(t.proposal);
  const selectedId = t.selectedNodeId && nodes.some(n => n.id === t.selectedNodeId) ? t.selectedNodeId : (nodes.length ? String(nodes[0].id) : null);
  const node = nodes.find(n => n.id === selectedId) ?? null;
  const [renameText, setRenameText] = useState("");
  useEffect(() => setRenameText(selectedId ?? ""), [selectedId]);

  return (
    <Card size="small" title="节点编辑（选中后在此侧栏编辑）" className="template-node-editor">
      <Space direction="vertical" size={8} style={{width: "100%"}}>
        <Select
          aria-label="选择模板节点"
          style={{width: "100%"}}
          value={selectedId ?? undefined}
          placeholder="选择节点（也可在 de-ui DAG 中点击）"
          options={nodes.map(n => ({value: String(n.id), label: `${String(n.id)} · ${String(n.kind)}`}))}
          onChange={(id: string) => actions.selectNode(id)}
        />
        <Divider style={{margin: "4px 0"}}>新增节点</Divider>
        <Space wrap size={4}>
          <Select size="small" aria-label="新节点类型" value={newKind} style={{width: 115}} options={NODE_KINDS.map(k => ({value: k, label: k}))} onChange={(k: string) => {
            setNewKind(k);
            if (k === "selection") setNewCap("selection.winner");
            else if (k === "capability" && !newCap) setNewCap("evaluation.generate_score");
          }} />
          <Select size="small" aria-label="新节点能力" value={newCap || undefined} allowClear placeholder="能力 ID" showSearch style={{width: 215}}
            options={Object.values(CAPABILITY_CATALOG).map(c => ({value: c.capability_id, label: `${c.capability_id}`}))}
            onChange={(v: string | undefined) => setNewCap(v ?? "")} />
          <Button size="small" type="primary" onClick={() => actions.addNode({kind: newKind, capability: newCap || undefined})}>添加节点</Button>
        </Space>

        {node && (() => {
          const nid = String(node.id);
          const inPorts = inputPortsForNode(node);
          const outPorts = Object.keys(outputPortsForNode(node));
          const edges = edgesArray(t.proposal);
          const conditions = isObj(t.proposal.conditions) ? Object.keys(t.proposal.conditions) : [];
          const kind = String(node.kind ?? "capability");

          return (
            <Card size="small" type="inner" title={`当前节点：${nid}`} styles={{body: {padding: 10}}}>
              <Space direction="vertical" size={6} style={{width: "100%"}}>
                <Space.Compact block>
                  <Input aria-label="节点 ID 改名" value={renameText} onChange={e => setRenameText(e.target.value)} />
                  <Button size="small" onClick={() => actions.renameNode(nid, renameText)}>改名</Button>
                  <Button size="small" danger onClick={() => actions.removeNode(nid)}>删节点</Button>
                </Space.Compact>
                <div>
                  <Typography.Text type="secondary" style={{fontSize: 12}}>标题</Typography.Text>
                  <Input size="small" aria-label="节点标题" value={String(node.title ?? "")} onChange={e => actions.updateNode(nid, {title: e.target.value})} />
                </div>
                <Space wrap size={4}>
                  <Typography.Text type="secondary" style={{fontSize: 12}}>join</Typography.Text>
                  <Select size="small" aria-label="节点 join 模式" style={{width: 260}} value={String(node.join ?? "all_success")}
                    options={JOIN_MODES.map(j => ({value: j, label: j}))}
                    onChange={(j: string) => actions.updateNode(nid, {join: j})} />
                </Space>

                {kind === "capability" && (
                  <div>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>能力 ID</Typography.Text>
                    <AutoComplete
                      size="small" style={{width: "100%"}} aria-label="节点 capability"
                      value={String(node.capability ?? "")} onChange={v => actions.updateNode(nid, {capability: v})}
                      options={Object.keys(CAPABILITY_CATALOG).map(c => ({value: c}))}
                    />
                  </div>
                )}

                {Object.keys(inPorts).length > 0 && <Typography.Text strong style={{fontSize: 12}}>输入端口绑定（改线即改 proposal.edges）</Typography.Text>}
                {Object.entries(inPorts).map(([pn, meta]) => {
                  const targetSuffix = `${nid}.${pn}`;
                  const boundEdges = edges.filter(e => e.target === targetSuffix);
                  const currentVal = boundEdges.length ? boundEdges[0].source : undefined;
                  const opts = sourceOptionsForPort(t.proposal, nid, meta.port).map(s => ({value: s}));
                  if (currentVal && !opts.some(o => o.value === currentVal)) opts.unshift({value: currentVal});
                  return (
                    <div key={pn}>
                      <Typography.Text style={{fontSize: 12}}>
                        {pn} · {meta.required ? "必需" : "可选"}{meta.multiple ? " · 可多值" : ""} · {JSON.stringify(meta.port?.type)}
                      </Typography.Text>
                      <Select
                        size="small" showSearch allowClear style={{width: "100%"}} aria-label={`${nid}.${pn} 输入源`}
                        placeholder="选择 input.slot 或 node.out_port"
                        value={currentVal}
                        options={opts}
                        onChange={(val: string | undefined) => actions.connectInput(nid, pn, val ?? null, boundEdges[0]?.conditional)}
                      />
                      {boundEdges.length > 1 && <Typography.Text type="warning" style={{fontSize: 11}}>当前有 {boundEdges.length} 条绑定进入非单值端口</Typography.Text>}
                    </div>
                  );
                })}
                {outPorts.length > 0 && <Typography.Text type="secondary" style={{fontSize: 12}}>输出端口：{outPorts.join("、")}</Typography.Text>}

                {/* Exact version refs for method / preset */}
                <div>
                  <Typography.Text type="secondary" style={{fontSize: 12}}>绑定训练方式版本引用（MethodRevision ref）</Typography.Text>
                  <Select
                    size="small" style={{width: "100%"}} allowClear aria-label={`${nid} 绑定 method ref`}
                    placeholder="选择已加载的 MethodRevision 版本"
                    value={isObj(node.method) && isHex64(node.method.digest) ? JSON.stringify(node.method) : undefined}
                    options={methodOpts}
                    onChange={(val: string | undefined) => {
                      if (!val) { actions.bindNodeRef(nid, "method", null); return; }
                      try { actions.bindNodeRef(nid, "method", JSON.parse(val) as Dict); } catch { /* ignore */ }
                    }}
                  />
                </div>
                <div>
                  <Typography.Text type="secondary" style={{fontSize: 12}}>绑定预设版本引用（Preset ref）</Typography.Text>
                  <Select
                    size="small" style={{width: "100%"}} allowClear aria-label={`${nid} 绑定 preset ref`}
                    placeholder="选择内置或自定义预设版本"
                    value={isObj(node.preset) && isHex64(node.preset.digest) ? JSON.stringify(node.preset) : undefined}
                    options={presetOpts}
                    onChange={(val: string | undefined) => {
                      if (!val) { actions.bindNodeRef(nid, "preset", null); return; }
                      try { actions.bindNodeRef(nid, "preset", JSON.parse(val) as Dict); } catch { /* ignore */ }
                    }}
                  />
                </div>

                <Space direction="vertical" size={4} style={{width: "100%"}}>
                  <Typography.Text type="secondary" style={{fontSize: 12}}>白名单条件（conditions 中的命名条件或结构化谓词）</Typography.Text>
                  <Space wrap>
                    <Select
                      size="small" aria-label="节点命名条件" allowClear placeholder="无条件" style={{width: 180}}
                      value={typeof node.condition === "string" ? node.condition : undefined}
                      options={conditions.map(c => ({value: c, label: c}))}
                      onChange={(val: string | undefined) => actions.updateNode(nid, {condition: val ?? undefined})}
                    />
                    {node.condition !== undefined && node.condition !== null && <Button size="small" onClick={() => actions.updateNode(nid, {condition: undefined})}>清除条件</Button>}
                  </Space>
                  {node.condition !== undefined && node.condition !== null && typeof node.condition !== "string" && (
                    <Tag color="cyan">内联结构化条件已设置</Tag>
                  )}
                </Space>

                {kind === "external" && (
                  <div>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>外部交接通道（handoff.channel）</Typography.Text>
                    <Select size="small" style={{width: "100%"}} aria-label="外部通道" value={String(isObj(node.handoff) ? node.handoff.channel ?? "manual_import" : "manual_import")}
                      options={EXTERNAL_CHANNELS.map(c => ({value: c, label: c}))}
                      onChange={(ch: string) => actions.updateNode(nid, {handoff: {...(isObj(node.handoff) ? node.handoff : {}), channel: ch, auto_accept: false, preview_required: true}})} />
                  </div>
                )}

                <EditableJsonValue
                  label={`编辑节点参数 parameters（${nid}）`}
                  value={isObj(node.parameters) ? node.parameters : {}}
                  onApply={v => actions.updateNode(nid, {parameters: v})}
                  hint="可引用模板参数 param.<name> 或字面量；不允许 command/shell 等脚本字段"
                />
                {kind === "selection" && (
                  <EditableJsonValue
                    label={`编辑候选 candidates（${nid}）`}
                    value={Array.isArray(node.candidates) ? {ids: node.candidates} : {ids: []}}
                    onApply={v => { if (isObj(v) && Array.isArray(v.ids)) actions.updateNode(nid, {candidates: v.ids}); }}
                    hint='填写 {"ids": ["候选节点A","候选节点B"]}，须都在上游依赖闭包内'
                  />
                )}
              </Space>
            </Card>
          );
        })()}
      </Space>
    </Card>
  );
}

export function TemplateSidebar({t, state, actions}: {t: TabDraftState; state: TemplatesState; actions: TemplatesActions}) {
  // Build method & preset ref option lists from state (injected via closure map below).
  const mOpts: Array<{value: string; label: string}> = [];
  for (const m of state.methods.items) {
    const r = refFromRecord(m, "method");
    if (r) mOpts.push({value: JSON.stringify(r), label: `${r.id} r${r.revision} (${r.digest.slice(0, 8)}…)`});
  }
  const pOpts: Array<{value: string; label: string}> = [];
  const seenP = new Set<string>();
  for (const p of [...state.presets.items, ...state.presets.builtin]) {
    const r = refFromRecord(p, "preset");
    if (r && !seenP.has(r.id)) { seenP.add(r.id); pOpts.push({value: JSON.stringify(r), label: `${r.id} r${r.revision} (${r.digest.slice(0, 8)}…)`}); }
  }
  return (
    <Space direction="vertical" size={10} style={{width: "100%"}} className="template-host-sidebar-content">
      <SessionSyncCard t={t} actions={actions} saveLabel="保存模板新版本" />
      <Card size="small" title="模板元数据与协议引用">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>模板 ID（template_id）</Typography.Text>
            <Input aria-label="模板 ID" value={String(t.proposal.template_id ?? "")} onChange={e => actions.setProposalField("template", "template_id", e.target.value)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>标题（title）</Typography.Text>
            <Input aria-label="模板标题" value={String(t.proposal.title ?? "")} onChange={e => actions.setProposalField("template", "title", e.target.value)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>绑定评测协议（protocol.protocol_digest）</Typography.Text>
            <Select
              aria-label="模板协议摘要引用"
              style={{width: "100%"}} allowClear placeholder="选择已保存评测协议或从评测页签引用"
              value={isObj(t.proposal.protocol) && isHex64(t.proposal.protocol.protocol_digest) ? String(t.proposal.protocol.protocol_digest) : undefined}
              options={state.protocols.items.filter(p => isHex64(p.protocol_digest)).map(p => ({
                value: String(p.protocol_digest),
                label: `${String(p.title ?? p.id)} · r${String(p.revision)} · ${String(p.protocol_digest).slice(0, 10)}… (${String(p.role)})`,
              }))}
              onChange={(pdg: string | undefined) => {
                if (!pdg) { actions.setProposalField("template", "protocol", null); return; }
                const rec = state.protocols.items.find(p => p.protocol_digest === pdg);
                actions.setProposalField("template", "protocol", {protocol_digest: pdg, ...(rec?.role ? {role: rec.role} : {})});
              }}
            />
          </div>
          <Space wrap>
            <Button size="small" onClick={() => void actions.importR41Preview()} loading={t.chatLoading}>载入 R41 规划样例</Button>
          </Space>
          {t.baseRef && (
            <Typography.Text type="secondary" style={{fontSize: 12}}>
              谱系基线：{t.baseRef.id} r{t.baseRef.revision} · digest {t.baseRef.digest.slice(0, 16)}…（修改未执行部分也会派生新 revision）
            </Typography.Text>
          )}
        </Space>
      </Card>
      <SlotsEditor t={t} actions={actions} />
      <NodeEditor t={t} actions={actions} methodOpts={mOpts} presetOpts={pOpts} />
      <EdgeEditor t={t} actions={actions} />
      <Card size="small" title="参数空间、命名条件与输入端口补充">
        <EditableJsonValue
          label="编辑模板参数空间 parameters"
          value={t.proposal.parameters ?? {}}
          onApply={v => actions.setProposalField("template", "parameters", v)}
          hint='如 {"rank":{"type":"integer","default":16,"minimum":1,"maximum":64}}'
        />
        <EditableJsonValue
          label="编辑命名条件 conditions"
          value={t.proposal.conditions ?? {}}
          onApply={v => actions.setProposalField("template", "conditions", v)}
          hint='白名单谓词，如 {"need_more":{"fact":"capacity.rows","op":"gte","value":800}}；禁止 JS/Python 表达式'
        />
      </Card>
      <ImportExportCard t={t} actions={actions} />
    </Space>
  );
}

import {BackendConfigCard} from "./BackendConfigCard.tsx";


function MethodFieldsWrapper({proposal, schema, variant, onChangeParam, schemaLoading}: {
  proposal: Dict;
  schema: TemplatesState["tabs"]["method"]["methodSchema"];
  variant: "method" | "preset";
  onChangeParam: (name: string, value: unknown) => void;
  schemaLoading?: boolean;
}) {
  return <MethodFieldsEditor proposal={proposal} schema={schema} variant={variant} onChangeParam={onChangeParam} schemaLoading={schemaLoading} />;
}

function setParam(proposal: Dict, name: string, value: unknown): Dict {
  return setParamInProposal(proposal, name, value);
}

export function MethodSidebar({t, state, actions}: {t: TabDraftState; state: TemplatesState; actions: TemplatesActions}) {
  const [sourceText, setSourceText] = useState("lora_sft rank=16 learning_rate=1e-4 max_steps=100");
  const catalogIds = state.methods.catalog.map(c => String(c.method_id ?? "")).filter(Boolean);

  return (
    <Space direction="vertical" size={10} style={{width: "100%"}}>
      <SessionSyncCard t={t} actions={actions} saveLabel="保存训练方式新版本" />
      <Card size="small" title="来源解析（论文 / 名称 / GitHub → 有来源草案）">
        <Space direction="vertical" size={6} style={{width: "100%"}}>
          <Input.TextArea aria-label="训练方式来源输入" rows={2} value={sourceText} onChange={e => setSourceText(e.target.value)} placeholder="如 lora_sft rank=16 或 https://arxiv.org/abs/2106.09685 或 GitHub 仓库" />
          <Button size="small" type="primary" loading={t.chatLoading} disabled={!sourceText.trim()} onClick={() => void actions.createFromSource("method", sourceText)}>
            解析来源并写入共享草案
          </Button>
          <Typography.Text type="secondary" style={{fontSize: 12}}>离线解析来源标识与文本提示，不联网抓取、不执行论文/仓库代码；未适配方法保留适配需求。</Typography.Text>
        </Space>
      </Card>
      <Card size="small" title="训练方式标识">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>method_id</Typography.Text>
            <Input aria-label="训练方式 method_id" value={String(t.proposal.method_id ?? "")} onChange={e => actions.setProposalField("method", "method_id", e.target.value)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>目录方法引用（catalog_method_id，外部未收录方法留空）</Typography.Text>
            <Select aria-label="目录方法 catalog_method_id" style={{width: "100%"}} allowClear value={typeof t.proposal.catalog_method_id === "string" ? t.proposal.catalog_method_id : undefined}
              showSearch options={catalogIds.map(id => ({value: id, label: id}))}
              onChange={(v: string | undefined) => actions.setProposalField("method", "catalog_method_id", v ?? null)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>标题</Typography.Text>
            <Input aria-label="训练方式标题" value={String(t.proposal.title ?? "")} onChange={e => actions.setProposalField("method", "title", e.target.value)} />
          </div>
          <Button size="small" onClick={() => void actions.refreshSchema("method")} loading={t.schemaLoading}>刷新参数范围与冲突编译</Button>
        </Space>
      </Card>
      <Card size="small" title="参数表单（与 Chat 共用 proposal.parameters）">
        <MethodFieldsWrapper
          proposal={t.proposal} schema={t.methodSchema} variant="method" schemaLoading={t.schemaLoading}
          onChangeParam={(name, value) => actions.patchProposal("method", setParam(t.proposal, name, value))}
        />
      </Card>
      <BackendConfigCard
        draft={t.proposal}
        projectId={state.project ?? ""}
        presetId={typeof t.proposal.preset_id === "string" ? t.proposal.preset_id : isObj(t.proposal.preset) && typeof t.proposal.preset.preset_id === "string" ? t.proposal.preset.preset_id : undefined}
        parameters={t.proposal.parameters ?? {}}
      />
      {t.methodSchema && (
        <Card size="small" title="冲突、适配需求与来源" className="method-evidence-card">
          <Space direction="vertical" size={6} style={{width: "100%"}}>
            <Space wrap>
              <Tag color={t.methodSchema.config_valid ? "green" : "red"}>{t.methodSchema.config_valid ? "config_valid" : "config_invalid"}</Tag>
              <Tag color={t.methodSchema.support?.color}>{t.methodSchema.support?.label ?? t.methodSchema.support_level}</Tag>
            </Space>
            {(t.methodSchema.conflicts ?? []).map((c, i) => (
              <Alert key={i} type={c.severity === "ERROR" || !c.severity ? "error" : "warning"} message={`${String(c.code ?? "CONFLICT")}：${String(c.reason ?? "")}`} description={typeof c.resolution === "string" ? c.resolution : undefined} />
            ))}
            {(t.methodSchema.field_errors ?? []).filter(fe => !String(fe.field).startsWith("parameters.")).map((fe, i) => (
              <Alert key={i} type="warning" message={`${fe.field}：${fe.reason}（${fe.code ?? "INVALID"}）`} />
            ))}
            {(t.methodSchema.adaptation_requirements ?? []).length > 0 && (
              <ul style={{paddingLeft: 18, margin: 0, fontSize: 12}}>
                {(t.methodSchema.adaptation_requirements ?? []).map((r, i) => <li key={i}><strong>{String(r.title ?? r.requirement_id)}</strong>：{String(r.detail ?? "")}</li>)}
              </ul>
            )}
          </Space>
        </Card>
      )}
      <ImportExportCard t={t} actions={actions} />
    </Space>
  );
}

// ---------------------------------------------------------------------------
// Preset sidebar
// ---------------------------------------------------------------------------

export function PresetSidebar({t, state, actions}: {t: TabDraftState; state: TemplatesState; actions: TemplatesActions}) {
  const [sourceText, setSourceText] = useState("rank=16 lr=2e-4 max_steps=200");
  const methodIds = Array.from(new Set([
    ...state.methods.catalog.map(c => String(c.method_id ?? "")),
    ...state.methods.items.map(m => String(m.method_id ?? m.id ?? "")),
    String(t.proposal.method_id ?? ""),
  ].filter(Boolean)));

  return (
    <Space direction="vertical" size={10} style={{width: "100%"}}>
      <SessionSyncCard t={t} actions={actions} saveLabel="保存预设新版本" />
      <Card size="small" title="预设标识与目标训练方式">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>preset_id</Typography.Text>
            <Input aria-label="预设 preset_id" value={String(t.proposal.preset_id ?? "")} onChange={e => actions.setProposalField("preset", "preset_id", e.target.value)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>目标训练方式 method_id（预设绑定校验对象）</Typography.Text>
            <Select aria-label="预设目标 method_id" style={{width: "100%"}} showSearch value={String(t.proposal.method_id ?? "")} options={methodIds.map(id => ({value: id, label: id}))} onChange={(v: string) => actions.setProposalField("preset", "method_id", v)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>标题</Typography.Text>
            <Input aria-label="预设标题" value={String(t.proposal.title ?? "")} onChange={e => actions.setProposalField("preset", "title", e.target.value)} />
          </div>
          <Space wrap>
            <Button size="small" onClick={() => actions.copyMethodParamsToPreset()}>从当前训练方式复制参数</Button>
            <Button size="small" onClick={() => void actions.refreshSchema("preset")} loading={t.schemaLoading}>编译预设校验</Button>
          </Space>
          <Typography.Text type="secondary" style={{fontSize: 12}}>
            保存时自动 pin 到校验通过的目标 MethodRevision（method_revision / method_digest），不授予执行权限。
          </Typography.Text>
        </Space>
      </Card>
      <Card size="small" title="预设参数覆盖（Chat 来源解析同效）">
        <Space direction="vertical" size={6} style={{width: "100%"}}>
          <Space.Compact block>
            <Input aria-label="预设参数提示输入" value={sourceText} onChange={e => setSourceText(e.target.value)} placeholder="rank=16 lr=1e-4" />
            <Button size="small" loading={t.chatLoading} onClick={() => void actions.createFromSource("preset", sourceText)}>解析提示</Button>
          </Space.Compact>
          <MethodFieldsWrapper
            proposal={t.proposal} schema={t.methodSchema} variant="preset" schemaLoading={t.schemaLoading}
            onChangeParam={(name, value) => actions.patchProposal("preset", setParam(t.proposal, name, value))}
          />
        </Space>
      </Card>
      <ImportExportCard t={t} actions={actions} />
    </Space>
  );
}

// ---------------------------------------------------------------------------
// Evaluation sidebar (EvalMethod + SelectionPolicy shared in one proposal)
// ---------------------------------------------------------------------------

export function EvaluationSidebar({t, state, actions}: {t: TabDraftState; state: TemplatesState; actions: TemplatesActions}) {
  const [sourceText, setSourceText] = useState("chrF++ zh-my,my-zh max_new_tokens=128 seed=0 保留基线 unless improved");
  const contract = state.formContracts.eval;
  const ruleNotes: string[] = contract && Array.isArray(contract.hard_rule_notes) ? contract.hard_rule_notes.map(String) : [
    "缺方向不补零且不自动晋级", "同名但语义不同的协议不可直接比较",
    "分母或参考集变化不可比", "未审语义不得晋级或采纳", "指标通过不等于采纳，采纳须另行人工确认",
  ];
  const metricNames = Object.keys(METRIC_CATALOG);
  const selectedMetrics: string[] = Array.isArray(t.proposal.metrics)
    ? (t.proposal.metrics as unknown[]).map(m => (typeof m === "string" ? m : (isObj(m) ? String(m.name ?? "") : ""))).filter(Boolean)
    : [];
  const decoding = isObj(t.proposal.decoding) ? t.proposal.decoding : {};
  const doSample = decoding.do_sample === true;
  const ranking = isObj(t.proposal.ranking) ? t.proposal.ranking : {mode: "LEXICOGRAPHIC"};
  const rankingCriteria = Array.isArray(ranking.criteria) ? (ranking.criteria as unknown[]).map(c => typeof c === "string" ? c : (isObj(c) ? String(c.metric ?? "") : "")).filter(Boolean) : [];
  const fallback = isObj(t.proposal.fallback) ? t.proposal.fallback : {};

  return (
    <Space direction="vertical" size={10} style={{width: "100%"}}>
      <SessionSyncCard t={t} actions={actions} saveLabel="保存独立评测版本" />
      <Card size="small" title="离线来源解析（评测指标/方向/解码/约束）">
        <Space direction="vertical" size={6} style={{width: "100%"}}>
          <Input.TextArea aria-label="评测来源与要求" rows={2} value={sourceText} onChange={e => setSourceText(e.target.value)} />
          <Button size="small" type="primary" loading={t.chatLoading} onClick={() => void actions.createFromSource("evaluation", sourceText)}>解析评测要求到共享草案</Button>
        </Space>
      </Card>
      <Card size="small" title="评测方式 EvalMethod（指标/参考/解码/分域）">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <Space size={8} style={{width: "100%"}}>
            <div style={{flex: 1}}>
              <Typography.Text type="secondary" style={{fontSize: 12}}>method_id</Typography.Text>
              <Input aria-label="评测 method_id" value={String(t.proposal.method_id ?? "")} onChange={e => actions.setProposalField("evaluation", "method_id", e.target.value)} />
            </div>
            <div style={{width: 170}}>
              <Typography.Text type="secondary" style={{fontSize: 12}}>评测角色 role</Typography.Text>
              <Select aria-label="评测角色 role" style={{width: "100%"}} value={String(t.proposal.role ?? "DEV_SELECTION")} options={EVAL_ROLES.map(r => ({value: r, label: r}))} onChange={(r: string) => actions.setProposalField("evaluation", "role", r)} />
            </div>
          </Space>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>标题</Typography.Text>
            <Input aria-label="评测标题" value={String(t.proposal.title ?? "")} onChange={e => actions.setProposalField("evaluation", "title", e.target.value)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>指标 metrics（可自定义名称，自定义指标须声明方向）</Typography.Text>
            <Select
              mode="tags" aria-label="评测指标 metrics" style={{width: "100%"}} value={selectedMetrics}
              options={metricNames.map(m => ({value: m, label: `${m} · ${METRIC_CATALOG[m].label}`}))}
              onChange={(vals: string[]) => {
                actions.setProposalField("evaluation", "metrics", vals.map(v => METRIC_CATALOG[v] ? v : {name: v, direction: "higher", params: {}}));
              }}
            />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>必需方向 directions（缺失不补零）</Typography.Text>
            <Select mode="tags" aria-label="评测方向 directions" style={{width: "100%"}} value={Array.isArray(t.proposal.directions) ? (t.proposal.directions as string[]).map(String) : []}
              options={["zh-my", "my-zh", "zh-en", "en-zh", "my-en", "en-my"].map(d => ({value: d, label: d}))}
              onChange={(vals: string[]) => actions.setProposalField("evaluation", "directions", vals)} />
          </div>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>分域 domains（["*"] 或具体领域）</Typography.Text>
            <Select mode="tags" aria-label="评测分域 domains" style={{width: "100%"}} value={Array.isArray(t.proposal.domains) ? (t.proposal.domains as string[]).map(String) : ["*"]}
              options={[{value: "*", label: "*"}]} onChange={(vals: string[]) => actions.setProposalField("evaluation", "domains", vals.length ? vals : ["*"])} />
          </div>
          <Divider style={{margin: "4px 0"}}>解码参数 decoding</Divider>
          <Space wrap size={8}>
            <span style={{fontSize: 12}}>max_new_tokens <InputNumber aria-label="解码 max_new_tokens" size="small" min={1} value={Number(decoding.max_new_tokens ?? 128)} onChange={(v: unknown) => actions.patchProposal("evaluation", {decoding: {...decoding, max_new_tokens: numOrNull(v) ?? 1}})} /></span>
            <span style={{fontSize: 12}}>do_sample <Switch aria-label="解码 do_sample" size="small" checked={doSample} onChange={(checked: boolean) => {
              if (!checked) actions.patchProposal("evaluation", {decoding: {...decoding, do_sample: false, temperature: null, top_p: null, top_k: null}});
              else actions.patchProposal("evaluation", {decoding: {...decoding, do_sample: true, temperature: typeof decoding.temperature === "number" ? decoding.temperature : 1.0}});
            }} /></span>
            <span style={{fontSize: 12}}>temperature <InputNumber aria-label="解码 temperature" size="small" min={0.05} max={2} disabled={!doSample} value={typeof decoding.temperature === "number" ? decoding.temperature : undefined} onChange={(v: unknown) => actions.patchProposal("evaluation", {decoding: {...decoding, temperature: numOrNull(v)}})} /></span>
            <span style={{fontSize: 12}}>batch_size <InputNumber aria-label="解码 batch_size" size="small" min={1} value={Number(decoding.batch_size ?? 1)} onChange={(v: unknown) => actions.patchProposal("evaluation", {decoding: {...decoding, batch_size: numOrNull(v) ?? 1}})} /></span>
            <span style={{fontSize: 12}}>seed <InputNumber aria-label="解码 seed" size="small" min={0} placeholder="空=不固定" value={typeof decoding.seed === "number" ? decoding.seed : undefined} onChange={(v: unknown) => actions.patchProposal("evaluation", {decoding: {...decoding, seed: v === null || v === undefined ? null : numOrNull(v)}})} /></span>
          </Space>
          <Typography.Text type="secondary" style={{fontSize: 11}}>贪心解码（do_sample=false）下不携带 temperature/top_p/top_k；seed=0 合法。</Typography.Text>
        </Space>
      </Card>
      <Card size="small" title="选择策略 SelectionPolicy（硬约束/排序/回退）">
        <Space direction="vertical" size={8} style={{width: "100%"}}>
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>policy_id</Typography.Text>
            <Input aria-label="选择策略 policy_id" value={String(t.proposal.policy_id ?? "")} onChange={e => actions.setProposalField("evaluation", "policy_id", e.target.value)} />
          </div>
          <JsonDraftEditor
            label="应用硬约束 hard_constraints"
            value={t.proposal.hard_constraints ?? []}
            allowArray
            rows={4}
            hint='支持数组 [{metric, mode:"ABSOLUTE", op:">=", value:..., scope:"direction"}] 或简写对象 {"min_chrfpp": 50}。约束失败绝不晋级。'
            onApply={v => {
              if (Array.isArray(v)) actions.setProposalField("evaluation", "hard_constraints", v);
              else if (isObj(v)) {
                // Expand shorthand object to array for clean editing/preview while preserving explicit list shape for server.
                actions.setProposalField("evaluation", "hard_constraints", v);
              }
            }}
          />
          <div>
            <Typography.Text type="secondary" style={{fontSize: 12}}>排序指标优先级 ranking.criteria（字典序，硬门不可补偿）</Typography.Text>
            <Select mode="multiple" aria-label="排序指标 ranking.criteria" style={{width: "100%"}} value={rankingCriteria}
              options={metricNames.map(m => ({value: m, label: `${m}（${METRIC_CATALOG[m].direction === "higher" ? "越高越好" : "越低越好"}）`}))}
              onChange={(vals: string[]) => actions.setProposalField("evaluation", "ranking", {mode: "LEXICOGRAPHIC", criteria: vals.length ? vals : ["chrfpp"]})} />
          </div>
          <Space wrap size={8}>
            <span style={{fontSize: 12}}>不可比回退</span>
            <Select size="small" aria-label="不可比回退" value={String(fallback.on_incomparable ?? "RETAIN_BASELINE")} style={{width: 170}}
              options={[{value: "RETAIN_BASELINE", label: "RETAIN_BASELINE（保留基线）"}, {value: "HOLD", label: "HOLD（暂缓）"}]}
              onChange={(v: string) => actions.setProposalField("evaluation", "fallback", {...fallback, on_incomparable: v})} />
            <span style={{fontSize: 12}}>缺指标回退</span>
            <Select size="small" aria-label="缺指标回退" value={String(fallback.on_missing_metric ?? "RETAIN_BASELINE")} style={{width: 170}}
              options={[{value: "RETAIN_BASELINE", label: "RETAIN_BASELINE（保留基线）"}, {value: "HOLD", label: "HOLD（暂缓）"}]}
              onChange={(v: string) => actions.setProposalField("evaluation", "fallback", {...fallback, on_missing_metric: v})} />
          </Space>
          <Typography.Text type="secondary" style={{fontSize: 12}}>
            无收益/门禁失败/缺方向固定 RETAIN_BASELINE，批量异常固定降回 batch_size=1；永不自动替换基线。
          </Typography.Text>
          {ruleNotes.map((note, i) => <Tag key={i} color="default" style={{marginBottom: 2}}>{note}</Tag>)}
          <Button size="small" onClick={() => void actions.refreshSchema("evaluation")} loading={t.schemaLoading}>编译 ProtocolDigest</Button>
          {t.evalSchema?.protocol_digest && (
            <Alert type="success" message={<span>ProtocolDigest：<code style={{fontSize: 11}}>{t.evalSchema.protocol_digest}</code></span>} />
          )}
          {t.evalSchema && t.evalSchema.field_errors.length > 0 && (
            <Alert type="warning" message="评测 Schema 字段错误" description={<ul style={{paddingLeft: 16, margin: 0}}>{t.evalSchema.field_errors.map((fe, i) => <li key={i}>{fe.field}：{fe.reason}（{fe.code}）</li>)}</ul>} />
          )}
          <Button size="small" type="primary" ghost onClick={() => actions.pinProtocolToTemplate()} disabled={!t.evalSchema?.protocol_digest && !isHex64(t.lastSaved?.protocol_digest)}>
            将协议摘要引用到模板页签
          </Button>
        </Space>
      </Card>
      <ImportExportCard t={t} actions={actions} />
    </Space>
  );
}
