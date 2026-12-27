/**
 * R6 09B formal component: ExperienceAdvisorPanel (检索与提取模板).
 *
 * 落点说明（L3 09B / 任务边界）：
 * - 本组件是正式 React + Ant Design + de-ui（ElementChat）组件，导出供宿主挂载；
 * - 同时在 `apps/web/src/IterationPanel.tsx` 追加 re-export（原 `IterationPanel` 0 改动），
 *   并追加到 `apps/web/src/templates/index.ts` re-export；不在组件内修改 App / api.ts / service。
 * - 数据源全部来自真实后端：09A Fact/RunExperience（只读）、08A Scorecards/Decision（只读已验摘要）、
 *   01D ChatStore（非执行草案与消息）、05A/05B validate_template 与模板版本库。
 * - 确定性离线 advisor；real_llm=NOT_RUN；单次观察不直升推荐；拒绝前后差异可见；
 *   跨项目响应由解析器拒绝展示；所有长 hex 换行，宽表在容器内横向滚动（390px 不撑破文档）。
 */
import {useEffect, useMemo, useRef, useState} from "react";
import {
  Alert, Button, Card, Checkbox, Col, Empty, Input, Radio, Row, Select, Space, Table, Tabs, Tag, Typography,
} from "antd";
import {ElementChat} from "../elements/index.tsx";
import {TemplateDesignerPanel} from "./TemplateDesigner.tsx";
import {createExperienceAdvisorHttpClient} from "./experienceAdvisorClient.ts";
import type {ExperienceAdvisorClient} from "./experienceAdvisorClient.ts";
import {
  adviceStateColor, buildAdviceRequest, canSubmitReject, defaultFilterForm, deterministicRequestKey,
  formatParamBrief, formatValueBrief, objectiveFormFromRecord, polarityLabel, polarityTagColor,
  projectScopedResetSnapshot, shortHex, stateLabelZh, summarizeRejectDiff,
  type FilterFormState, type ObjectiveFormState,
} from "./experienceAdvisorModel.ts";
import type {
  Advice, ChatInfo, DecisionItem, Dict, ExtractResult, FactSearchItem, PlanLite, RejectResult, RunLite,
  SearchResult,
} from "./experienceAdvisorTypes.ts";

const sharedClient = createExperienceAdvisorHttpClient();

export type ExperienceAdvisorPanelProps = {
  project?: string | null;
  projectId?: string | null;
  client?: ExperienceAdvisorClient;
  initialPlanId?: string;
  initialRunId?: string;
  initialViewScope?: "global" | "plan";
  initialObjective?: Partial<ObjectiveFormState>;
  defaultAdviceSessionId?: string;
  onOpenTemplateSession?: (sessionId: string, templateId: string) => void;
};

const PRE_STYLE: React.CSSProperties = {
  whiteSpace: "pre-wrap", wordBreak: "break-all", overflowWrap: "anywhere",
  maxWidth: "100%", maxHeight: 320, overflowY: "auto", margin: 0, fontSize: 12,
};

function Mono({value}: {value: unknown}) {
  return <code style={{wordBreak: "break-all", overflowWrap: "anywhere"}}>{String(value ?? "—")}</code>;
}

export function ExperienceAdvisorPanel(props: ExperienceAdvisorPanelProps) {
  const project = (props.project ?? props.projectId ?? "")?.trim() || "";
  const client = props.client ?? sharedClient;
  const initialScope = props.initialViewScope ?? "global";

  const [viewScope, setViewScope] = useState<"global" | "plan">(initialScope);
  const [planId, setPlanId] = useState(props.initialPlanId ?? "");
  const [objForm, setObjForm] = useState<ObjectiveFormState>(() => ({
    ...objectiveFormFromRecord(null),
    ...(props.initialObjective ?? {}),
  }));
  const [objMeta, setObjMeta] = useState<{revision?: number; digest?: string | null} | null>(null);
  const [filters, setFilters] = useState<FilterFormState>(() => defaultFilterForm());
  const [plans, setPlans] = useState<PlanLite[]>([]);
  const [knownRuns, setKnownRuns] = useState<RunLite[]>([]);
  const [searchResult, setSearchResult] = useState<SearchResult | null>(null);
  const [searching, setSearching] = useState(false);

  const [adviceSessionId, setAdviceSessionId] = useState(props.defaultAdviceSessionId ?? "experience-advisor");
  const [adviceEnv, setAdviceEnv] = useState<{advice: Advice; chat: ChatInfo | null; text?: string | null} | null>(null);
  const [adviceStale, setAdviceStale] = useState(false);
  const [allowDomainFallback, setAllowDomainFallback] = useState(false);

  const [selectedReject, setSelectedReject] = useState<{key?: string; id?: string; label: string} | null>(null);
  const [rejectReason, setRejectReason] = useState("");
  const [rejectConfirmed, setRejectConfirmed] = useState(false);
  const [rejectResult, setRejectResult] = useState<RejectResult | null>(null);

  const [extractRunId, setExtractRunId] = useState(props.initialRunId ?? "");
  const [extractTemplateId, setExtractTemplateId] = useState("");
  const [extractSessionId, setExtractSessionId] = useState("");
  const [extractChat, setExtractChat] = useState(true);
  const [extractSave, setExtractSave] = useState(false);
  const [extractResult, setExtractResult] = useState<ExtractResult | null>(null);
  const [designerSession, setDesignerSession] = useState<{sessionId: string; templateId: string} | null>(null);

  const [decisions, setDecisions] = useState<DecisionItem[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const epochRef = useRef(0);
  const searchSeqRef = useRef(0);
  const projectRef = useRef(project);
  const busyRef = useRef(false);
  const controllersRef = useRef<Set<AbortController>>(new Set());
  projectRef.current = project;

  function trackController(): {signal: AbortSignal; done: () => void} {
    const c = new AbortController();
    controllersRef.current.add(c);
    return {signal: c.signal, done: () => controllersRef.current.delete(c)};
  }

  function abortAllTracked() {
    for (const c of controllersRef.current) c.abort();
    controllersRef.current.clear();
  }

  useEffect(() => {
    return () => {
      epochRef.current += 1;
      searchSeqRef.current += 1;
      abortAllTracked();
    };
  }, []);

  function invalidateAdvice() {
    setAdviceStale(true);
  }

  async function refreshDecisions(pid: string, signal?: AbortSignal) {
    try {
      const dl = await client.listDecisions(pid, signal ? {signal} : undefined);
      if (!signal?.aborted && pid === projectRef.current) setDecisions(dl.items);
    } catch {
      // Audit history is supplementary; main flows report their own errors.
    }
  }

  async function runSearch(overrideScope?: "global" | "plan", overridePlanId?: string) {
    if (!project) return;
    const scope = overrideScope ?? viewScope;
    const pidPlan = overridePlanId !== undefined ? overridePlanId : planId;
    const ep = epochRef.current;
    const seq = ++searchSeqRef.current;
    const t = trackController();
    setSearching(true);
    setError(null);
    const alive = () => !t.signal.aborted && ep === epochRef.current && seq === searchSeqRef.current;
    try {
      const res = await client.search(project, {
        scope, planId: scope === "plan" ? pidPlan.trim() : undefined, filters, limit: 50,
      }, {signal: t.signal});
      if (alive()) {
        setSearchResult(res);
        setExtractRunId(old => (old && res.items.some(it => it.run_id === old) ? old : (res.items[0]?.run_id ?? "")));
      }
    } catch (e) {
      if (alive()) setError(e instanceof Error ? e.message : String(e));
    } finally {
      t.done();
      if (alive()) setSearching(false);
    }
  }

  async function runExclusive(key: string, fn: (signal: AbortSignal, pid: string) => Promise<void>) {
    if (!project || busyRef.current) return;
    busyRef.current = true;
    setBusyAction(key);
    setError(null);
    const ep = ++epochRef.current;
    const pidAtStart = project;
    const t = trackController();
    try {
      await fn(t.signal, pidAtStart);
      if (ep !== epochRef.current || t.signal.aborted || projectRef.current !== pidAtStart) return;
    } catch (e) {
      if (!t.signal.aborted && ep === epochRef.current && projectRef.current === pidAtStart) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      t.done();
      if (ep === epochRef.current) {
        busyRef.current = false;
        setBusyAction(null);
      }
    }
  }

  // Initial project load & full project-switch reset (no stale ids/filters/drafts leak across projects).
  useEffect(() => {
    projectRef.current = project;
    let cancelled = false;
    epochRef.current += 1;
    searchSeqRef.current += 1;
    abortAllTracked();
    busyRef.current = false;
    const snap = projectScopedResetSnapshot({
      initialPlanId: props.initialPlanId, initialRunId: props.initialRunId,
      initialViewScope: initialScope, initialObjective: props.initialObjective,
    });
    setViewScope(snap.viewScope);
    setPlanId(snap.planId);
    setFilters(snap.filters);
    setObjForm(snap.objForm);
    setObjMeta(snap.objMeta);
    setPlans(snap.plans);
    setKnownRuns(snap.knownRuns);
    setSearchResult(snap.searchResult);
    setSearching(snap.searching);
    setAdviceEnv(snap.adviceEnv);
    setAdviceStale(snap.adviceStale);
    setAdviceSessionId(props.defaultAdviceSessionId ?? "experience-advisor");
    setAllowDomainFallback(false);
    setSelectedReject(snap.selectedReject);
    setRejectReason(snap.rejectReason);
    setRejectConfirmed(snap.rejectConfirmed);
    setRejectResult(snap.rejectResult);
    setExtractRunId(snap.extractRunId);
    setExtractTemplateId(snap.extractTemplateId);
    setExtractSessionId(snap.extractSessionId);
    setExtractChat(snap.extractChat);
    setExtractSave(snap.extractSave);
    setExtractResult(snap.extractResult);
    setDesignerSession(snap.designerSession);
    setDecisions(snap.decisions);
    setNotice(snap.notice);
    setError(snap.error);
    setBusyAction(null);

    if (!project) return;
    const c = new AbortController();

    (async () => {
      try {
        const [rec, pl, rns] = await Promise.all([
          client.getObjective(project, "default", {signal: c.signal}),
          client.listPlans(project, {signal: c.signal}).catch(() => [] as PlanLite[]),
          client.listRuns(project, {signal: c.signal}).catch(() => [] as RunLite[]),
        ]);
        if (cancelled || c.signal.aborted || projectRef.current !== project) return;
        setObjForm(old => ({
          ...objectiveFormFromRecord(rec, old.domain || "translation"),
          ...(props.initialObjective ?? {}),
        }));
        setObjMeta(rec ? {revision: rec.revision, digest: rec.digest} : null);
        setPlans(pl);
        setKnownRuns(rns);
        // Initial global retrieval load so the panel opens on real ledger state.
        const initial = await client.search(project, {
          scope: snap.viewScope, planId: snap.planId || undefined, limit: 50,
        }, {signal: c.signal});
        if (cancelled || c.signal.aborted || projectRef.current !== project) return;
        setSearchResult(initial);
        setExtractRunId(old => (old && initial.items.some(it => it.run_id === old)
          ? old : (initial.items[0]?.run_id ?? snap.extractRunId)));
      } catch (e) {
        if (!cancelled && !c.signal.aborted && projectRef.current === project) {
          setError(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    void refreshDecisions(project, c.signal);
    return () => {
      cancelled = true;
      c.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project, client]);

  const runOptions = useMemo(() => {
    const ids = new Set<string>();
    for (const it of searchResult?.items ?? []) ids.add(it.run_id);
    for (const r of knownRuns) ids.add(r.run_id);
    const all = Array.from(ids);
    return all.slice(0, 50).map(id => ({value: id, label: `${id.slice(0, 12)}…`}));
  }, [searchResult, knownRuns]);

  async function handleGenerateAdvice(persistChat: boolean) {
    await runExclusive(persistChat ? "adviceChat" : "advice", async signal => {
      const body = {
        ...buildAdviceRequest({
          projectId: project, objectiveForm: objForm, filters, scope: viewScope,
          planId: viewScope === "plan" ? planId : undefined,
          persistChat, sessionId: adviceSessionId,
        }),
        ...(allowDomainFallback ? {allow_domain_fallback: true} : {}),
      };
      // Omit request_key -> backend derives idempotency key from canonical advice_digest:
      // identical advice replays ChatStore response; changed facts/advice append a new revision.
      const res = await client.advice(project, body as Parameters<ExperienceAdvisorClient["advice"]>[1], {signal});
      setAdviceEnv({advice: res.advice, chat: res.chat, text: res.text});
      setAdviceStale(false);
      setSelectedReject(null);
      setRejectResult(null);
      if (res.chat) setNotice(`已写入 01D ChatStore：session=${res.chat.session_id}，DraftRevision r${res.chat.revision}（非执行）`);
    });
  }

  async function handleReject() {
    if (!adviceEnv || !selectedReject) return;
    await runExclusive("reject", async (signal, pid) => {
      const payload = {
        advice: adviceEnv.advice as unknown as Dict,
        ...(selectedReject.key ? {suggestion_key: selectedReject.key} : {}),
        ...(selectedReject.id ? {suggestion_id: selectedReject.id} : {}),
        reason: rejectReason.trim(), confirmed: true, session_id: adviceSessionId,
      };
      const request_key = deterministicRequestKey("09brej", payload);
      const res = await client.reject(pid, {...payload, request_key}, {signal});
      if (signal.aborted || projectRef.current !== pid) return;
      setRejectResult(res);
      // Rejection synchronizes server-side ChatStore; never mix post-reject `after` with pre-reject chat.
      setAdviceEnv({advice: res.after, chat: res.chat ?? null, text: adviceEnv.text});
      if (res.chat_session_id) setAdviceSessionId(res.chat_session_id);
      setAdviceStale(false);
      setRejectConfirmed(false);
      if (res.chat) {
        setNotice(`拒绝已同步 01D ChatStore：session=${res.chat.session_id}，DraftRevision r${res.chat.revision}（非执行）`);
      }
      await refreshDecisions(pid, signal);
    });
  }

  async function handleExtract() {
    await runExclusive("extract", async signal => {
      const res = await client.extractTemplate(project, extractRunId.trim(), {
        ...(extractTemplateId.trim() ? {template_id: extractTemplateId.trim()} : {}),
        ...(extractSessionId.trim() ? {session_id: extractSessionId.trim()} : {}),
        persist_chat: extractChat, save_template: extractSave,
      }, {signal});
      setExtractResult(res);
    });
  }

  const advice = adviceEnv?.advice ?? null;
  const chatMessages = (adviceEnv?.chat?.messages ?? []).map(m => ({
    id: String(m.id), role: (m.role === "user" ? "user" : m.role === "assistant" ? "assistant" : "system") as "user" | "assistant" | "system",
    text: m.text,
  }));

  const factColumns = [
    {
      title: "极性", key: "polarity", width: 92,
      render: (_v: unknown, r: FactSearchItem) => (
        <Tag color={polarityTagColor(r.polarity)}>{polarityLabel(r.polarity)}</Tag>
      ),
    },
    {
      title: "任务 / 运行", key: "task", width: 170,
      render: (_v: unknown, r: FactSearchItem) => (
        <div style={{wordBreak: "break-all"}}>
          <div>{r.task_id}</div>
          <Typography.Text type="secondary" style={{fontSize: 12}}>run {shortHex(r.run_id, 12)}</Typography.Text>
        </div>
      ),
    },
    {
      title: "参数摘要", key: "params", width: 220,
      render: (_v: unknown, r: FactSearchItem) => (
        <span style={{wordBreak: "break-all"}}>{formatParamBrief(r.candidate_parameters)}</span>
      ),
    },
    {
      title: "硬件与新鲜度", key: "hw", width: 180,
      render: (_v: unknown, r: FactSearchItem) => (
        <div>
          <div style={{wordBreak: "break-word"}}>{r.hardware_label ?? "未知"}</div>
          {r.freshness?.stale
            ? <Tag color="orange">过期快照（不作正向支持）</Tag>
            : <Tag>{r.freshness?.state === "FRESH" ? "新鲜" : "未知"}</Tag>}
        </div>
      ),
    },
    {
      title: "Fact 摘要", key: "fid", width: 190,
      render: (_v: unknown, r: FactSearchItem) => <Mono value={r.fact_id} />,
    },
  ];

  const suggestionColumns = [
    {title: "参数", dataIndex: "field", key: "field", render: (v: string) => <Mono value={v} />},
    {title: "建议值", key: "value", render: (_v: unknown, s: NonNullable<Advice["suggestions"]>[number]) => <Mono value={s.value} />},
    {title: "当前/基线", key: "cur", render: (_v: unknown, s: NonNullable<Advice["suggestions"]>[number]) => <Mono value={s.current_value} />},
    {title: "独立运行", key: "runs", render: (_v: unknown, s: NonNullable<Advice["suggestions"]>[number]) => `${s.distinct_run_count} 个`},
    {title: "反例数", key: "ce", render: (_v: unknown, s: NonNullable<Advice["suggestions"]>[number]) => s.counterexample_count ?? 0},
    {
      title: "操作", key: "act",
      render: (_v: unknown, s: NonNullable<Advice["suggestions"]>[number]) => (
        <Button
          size="small" danger data-testid={`09b-choose-reject-${s.field}`}
          onClick={() => {
            setSelectedReject({key: s.suggestion_key, id: s.suggestion_id, label: `${s.field}=${formatValueBrief(s.value)}`});
            setRejectResult(null);
          }}
        >选择拒绝</Button>
      ),
    },
  ];

  const tabsItems = [
    {
      key: "facts",
      label: `匹配事实 (${searchResult?.items.length ?? 0}/${searchResult?.matched_total ?? 0})`,
      children: (
        searchResult && searchResult.items.length
          ? <Table size="small" rowKey="fact_id" pagination={false} scroll={{x: 860}}
                   dataSource={searchResult.items} columns={factColumns} />
          : <Empty description="当前过滤与查看范围内无匹配事实（无相似项已明示）" />
      ),
    },
    {
      key: "runexp",
      label: `运行经验 (${searchResult?.run_experiences.length ?? 0})`,
      children: (
        searchResult?.run_experiences.length
          ? <Table size="small" rowKey="experience_id" pagination={false} scroll={{x: 680}}
                   dataSource={searchResult.run_experiences}
                   columns={[
                     {title: "Experience ID", dataIndex: "experience_id", render: (v: string) => <Mono value={v} />},
                     {title: "Run", dataIndex: "run_id", render: (v: string) => <Mono value={shortHex(v, 16)} />},
                     {title: "终态", dataIndex: "outcome"},
                     {title: "质量状态", dataIndex: "quality_status"},
                     {title: "Fact 数", dataIndex: "fact_count"},
                   ]} />
          : <Empty description="匹配运行暂无 RunExperience 汇总" />
      ),
    },
    {
      key: "scorecards",
      label: `08A Scorecards/Decision (${searchResult?.scorecards.length ?? 0})`,
      children: (
        searchResult?.scorecards.length
          ? <Table size="small" rowKey="decision_digest" pagination={false} scroll={{x: 760}}
                   dataSource={searchResult.scorecards}
                   columns={[
                     {title: "Outcome", dataIndex: "outcome", render: (v: string) => <Tag color="blue">{v}</Tag>},
                     {title: "Decision", dataIndex: "decision"},
                     {title: "adoption", dataIndex: "adoption"},
                     {title: "Decision 摘要", dataIndex: "decision_digest", render: (v: string) => <Mono value={v} />},
                     {
                       title: "Scorecard 摘要", key: "sc",
                       render: (_v: unknown, r: NonNullable<SearchResult["scorecards"]>[number]) => (
                         <span>{(r.scorecards ?? []).map(sc => sc.label ?? shortHex(sc.scorecard_digest, 10)).join(", ")}</span>
                       ),
                     },
                   ]} />
          : <Empty description="当前项目暂无持久化 08A 评测摘要（或有模型过滤不匹配）" />
      ),
    },
  ];

  const refList = (items: Advice["refs"], testId: string, emptyText: string) => (
    items.length ? (
      <ul data-testid={testId} style={{margin: 0, paddingLeft: 18}}>
        {items.slice(0, 8).map((r, i) => (
          <li key={`${r.kind}-${String(r.id ?? i)}`} style={{wordBreak: "break-all", marginBottom: 4}}>
            <Tag>{r.kind}</Tag>
            <Mono value={r.fact_id ?? r.scorecard_digest ?? r.decision_digest ?? r.id} />
            {r.usable_for_support === false && r.reason === "STALE_HARDWARE_SNAPSHOT"
              ? <Tag color="orange">过期硬件</Tag> : null}
          </li>
        ))}
      </ul>
    ) : <Typography.Text type="secondary">{emptyText}</Typography.Text>
  );

  return (
    <div
      className="experience-advisor-panel"
      data-testid="experience-advisor-panel"
      style={{width: "100%", maxWidth: "100%", overflowWrap: "anywhere"}}
    >
      <style>{`
        .experience-advisor-panel { max-width: 100%; overflow-x: hidden; }
        .experience-advisor-panel .ant-tag { white-space: normal; overflow-wrap: anywhere; word-break: break-word; max-width: 100%; height: auto; line-height: 1.5; padding-top: 2px; padding-bottom: 2px; }
        .experience-advisor-panel .ant-alert-message, .experience-advisor-panel .ant-alert-description { word-break: break-word; overflow-wrap: anywhere; min-width: 0; }
        .experience-advisor-panel .ant-alert-content { min-width: 0; flex: 1 1 auto; }
        .experience-advisor-panel .ant-space { max-width: 100%; }
      `}</style>
      <Space direction="vertical" size={12} style={{width: "100%"}}>
        <Alert
          type="info" showIcon
          message="09B 经验检索与模板提取 · 确定性离线（real_llm=NOT_RUN）"
          description="计划内查看与项目内全局检索；按模型/语言/领域/硬件/部署过滤；Chat 引用正反例；单次观察不直升推荐，≥2 个独立运行复验且通过门禁才形成建议；拒绝建议写追加式审计账本并给出前后差异；提取模板移除绝对路径、密钥、运行态和样本正文。全程不自动执行、不自动采纳。"
        />
        {error && <Alert type="error" showIcon closable onClose={() => setError(null)} message={error} data-testid="09b-error-alert" />}
        {notice && <Alert type="info" showIcon closable onClose={() => setNotice(null)} message={notice} />}

        {/* 1. Objective + retrieval filters */}
        <Card
          size="small" title="目标与检索过滤（objective + filters）"
          extra={<Space wrap>
            <Tag>{objMeta?.revision ? `目标 revision ${objMeta.revision}` : "目标（本地表单）"}</Tag>
            <Tag color="default">GPU NOT_RUN</Tag>
          </Space>}
        >
          <Space direction="vertical" size={10} style={{width: "100%"}}>
            <Row gutter={[8, 8]}>
              <Col xs={24} sm={12} md={6}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">目标语言（逗号分隔）</Typography.Text></div>
                <Input aria-label="09B目标语言" value={objForm.languagesText} style={{width: "100%"}}
                       onChange={e => {setObjForm({...objForm, languagesText: e.target.value}); invalidateAdvice()}} />
              </Col>
              <Col xs={24} sm={12} md={6}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">目标领域</Typography.Text></div>
                <Input aria-label="09B目标领域" value={objForm.domain} style={{width: "100%"}}
                       onChange={e => {setObjForm({...objForm, domain: e.target.value}); invalidateAdvice()}} />
              </Col>
              <Col xs={24} sm={12} md={6}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">目标部署</Typography.Text></div>
                <Input aria-label="09B目标部署" value={objForm.deployment} style={{width: "100%"}}
                       onChange={e => {setObjForm({...objForm, deployment: e.target.value}); invalidateAdvice()}} />
              </Col>
              <Col xs={24} sm={12} md={6}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">目标模型（可选）</Typography.Text></div>
                <Input aria-label="09B目标模型" value={objForm.model} placeholder="留空不按模型限缩建议"
                       style={{width: "100%"}}
                       onChange={e => {setObjForm({...objForm, model: e.target.value}); invalidateAdvice()}} />
              </Col>
            </Row>

            <Row gutter={[8, 8]} align="middle">
              <Col xs={24} md={10}>
                <Radio.Group value={viewScope} optionType="button" buttonStyle="solid" style={{maxWidth: "100%"}}
                             onChange={e => {
                               const s = e.target.value as "global" | "plan";
                               setViewScope(s); invalidateAdvice();
                             }}>
                  <Radio.Button value="global" aria-label="09B全局检索">全局检索（仅当前项目）</Radio.Button>
                  <Radio.Button value="plan" aria-label="09B计划内查看">计划内查看</Radio.Button>
                </Radio.Group>
              </Col>
              {viewScope === "plan" && (
                <>
                  <Col xs={24} sm={12} md={8}>
                    <Input aria-label="09B计划ID" data-testid="09b-plan-id-input" placeholder="输入计划 plan_id"
                           value={planId} onChange={e => {setPlanId(e.target.value); invalidateAdvice()}} />
                  </Col>
                  <Col xs={24} sm={12} md={6}>
                    <Select
                      aria-label="09B选择计划" style={{width: "100%"}} placeholder="选择已有计划填入"
                      value={plans.some(p => p.plan_id === planId) ? planId : undefined}
                      onChange={v => {setPlanId(String(v)); invalidateAdvice()}}
                      options={plans.map(p => ({
                        value: p.plan_id,
                        label: `${p.plan_id}${p.revision ? ` (r${p.revision})` : ""}`,
                      }))}
                    />
                  </Col>
                </>
              )}
            </Row>

            <Row gutter={[8, 8]}>
              {([
                ["model", "模型过滤（model）", "如 hy-mt 或模型 digest"],
                ["language", "语言过滤（language）", "如 zh 或 zh,my"],
                ["domain", "领域过滤（domain）", "如 translation / medical"],
                ["hardware", "硬件过滤（hardware）", "如 V100 / cpu / RTX 4090"],
                ["deployment", "部署过滤（deployment）", "如 android_offline_q4"],
                ["query", "关键词（全文检索）", "任务名/参数/原因片段"],
              ] as Array<[keyof FilterFormState, string, string]>).map(([k, label, ph]) => (
                <Col xs={24} sm={12} md={8} key={k}>
                  <div style={{marginBottom: 4}}><Typography.Text type="secondary">{label}</Typography.Text></div>
                  <Input
                    aria-label={`09B过滤-${k}`} data-testid={`09b-filter-${k}`} placeholder={ph}
                    value={filters[k]}
                    onChange={e => {
                      setFilters({...filters, [k]: e.target.value});
                      invalidateAdvice();
                    }}
                  />
                </Col>
              ))}
            </Row>

            <Space wrap>
              <Button type="primary" loading={searching} disabled={!project} data-testid="09b-search-btn"
                      onClick={() => void runSearch()}>检索经验</Button>
              <Button disabled={searching} data-testid="09b-reset-filters"
                      onClick={() => {
                        setFilters(defaultFilterForm());
                        setViewScope("global");
                        invalidateAdvice();
                        // Fetch unfiltered global directly to avoid stale closure.
                        void (async () => {
                          setSearching(true);
                          setError(null);
                          try {
                            const res = await client.search(project, {scope: "global", filters: {}, limit: 50});
                            setSearchResult(res);
                          } catch (e) {
                            setError(e instanceof Error ? e.message : String(e));
                          } finally {
                            setSearching(false);
                          }
                        })();
                      }}>清空过滤并全局检索</Button>
              {searchResult && (
                <Typography.Text type="secondary" data-testid="09b-search-summary">
                  匹配 {searchResult.matched_total} 条 · 扫描 {searchResult.scanned_fact_count} 条 ·
                  过滤排除 {searchResult.excluded_count} 条 · 过期硬件 {searchResult.stale_matched_count} 条
                </Typography.Text>
              )}
            </Space>

            {searchResult && Object.keys(searchResult.exclusion_reason_counts).length > 0 && (
              <div data-testid="09b-exclusion-reasons">
                <Typography.Text type="secondary">排除原因统计：</Typography.Text>{" "}
                {Object.entries(searchResult.exclusion_reason_counts).map(([k, n]) => (
                  <Tag key={k}>{k}: {n}</Tag>
                ))}
              </div>
            )}

            {searchResult?.no_similar_experience && (
              <Alert type="warning" showIcon data-testid="09b-no-similar-alert"
                     message="无相似项明示（no_similar_experience=true）"
                     description={searchResult.notice || "当前模型/语言/领域/硬件/部署过滤条件下未检索到相似经验；未编造事实或建议。"} />
            )}

            <Tabs size="small" items={tabsItems} />
          </Space>
        </Card>

        {/* 2. Advice + Chat positive/negative citations + rejection diff */}
        <Card size="small" title="经验建议与 Chat 正反例引用（objective + facts → Advice + refs）">
          <Space direction="vertical" size={10} style={{width: "100%"}}>
            <Row gutter={[8, 8]} align="middle">
              <Col xs={24} sm={12} md={8}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">建议 Chat 会话 ID</Typography.Text></div>
                <Input aria-label="09B建议Chat会话ID" data-testid="09b-advice-session-input"
                       value={adviceSessionId} onChange={e => setAdviceSessionId(e.target.value)} />
              </Col>
              <Col xs={24} sm={24} md={16}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">操作</Typography.Text></div>
                <Space wrap>
                  <Button disabled={!project || busyAction !== null} loading={busyAction === "advice"}
                          data-testid="09b-advice-btn" onClick={() => void handleGenerateAdvice(false)}>
                    生成建议（不写 Chat）
                  </Button>
                  <Button type="primary" disabled={!project || busyAction !== null}
                          loading={busyAction === "adviceChat"} data-testid="09b-advice-chat-btn"
                          onClick={() => void handleGenerateAdvice(true)}>
                    生成建议并写入 Chat（引用正反例）
                  </Button>
                </Space>
              </Col>
            </Row>
            <div>
              <Checkbox data-testid="09b-allow-domain-fallback-check" checked={allowDomainFallback}
                        onChange={e => {setAllowDomainFallback(e.target.checked); invalidateAdvice();}}>
                显式跨领域参考 opt-in（allow_domain_fallback：仅列跨领域参考假设，不生成 SUGGESTED 建议）
              </Checkbox>
            </div>

            {advice && (
              <div data-testid="09b-advice-result" style={{width: "100%"}}>
                <Space direction="vertical" size={10} style={{width: "100%"}}>
                  {advice.domain_fallback_used && (
                    <Alert
                      type="warning" showIcon data-testid="09b-domain-fallback-alert" style={{width: "100%"}}
                      message="跨领域参考警示（显式 opt-in allow_domain_fallback）：目标领域内无相似经验"
                      description="下方跨领域内容仅以参考假设形式列出（domain_fallback=true），不生成激活 SUGGESTED 建议、不作参数晋级依据；请人工核对领域、模型与硬件差异。上方目标检索保持无相似项明示。"
                    />
                  )}
                  <Space wrap>
                    <span>状态：</span>
                    <Tag color={adviceStateColor(advice.state)} data-testid="09b-advice-state">{advice.state}</Tag>
                    <Typography.Text type="secondary">{stateLabelZh(advice.state)}</Typography.Text>
                    {advice.no_similar_experience && <Tag data-testid="09b-advice-no-similar-tag">no_similar_experience=true</Tag>}
                    {advice.domain_fallback_used && (
                      <Tag color="orange" data-testid="09b-domain-fallback-tag">domain_fallback=true（仅参考假设）</Tag>
                    )}
                    {advice.keep_preset && <Tag>keep_preset=true（保留基线/预设）</Tag>}
                    <Tag>real_llm={advice.real_llm}</Tag>
                    <Tag data-testid="09b-advice-adoption-tag">adoption={advice.adoption}</Tag>
                    <Tag>min_distinct_runs={advice.min_distinct_runs}</Tag>
                    {adviceStale && <Tag color="orange">输入已修改，请重新生成建议</Tag>}
                  </Space>
                  <Alert
                    type={advice.state === "SUGGESTED" ? "info" : "warning"} showIcon
                    data-testid="09b-advice-notice" message={advice.recommendation_notice}
                    description={(
                      <div style={{wordBreak: "break-all", fontSize: 12}}>
                        advice_digest=<Mono value={advice.advice_digest} />
                      </div>
                    )}
                  />

                  {advice.contradictions.length > 0 && (
                    <Alert type="error" showIcon data-testid="09b-contradictions-alert"
                           message={`相反证据冲突（contradictions=${advice.contradictions.length}）：同一取值在相同条件下同时存在正反观察，已阻止该参数晋级`}
                           description={advice.contradictions.slice(0, 4).map((c, i) => (
                             <div key={i} style={{wordBreak: "break-all"}}>
                               {String(c.parameter)} = {formatValueBrief(c.value)}（正例运行 {(c.positive_run_ids as unknown[])?.length ?? 0}，反例运行 {(c.negative_run_ids as unknown[])?.length ?? 0}）
                             </div>
                           ))} />
                  )}

                  {advice.stale_hardware.length > 0 && (
                    <Alert type="warning" showIcon data-testid="09b-stale-hardware-alert"
                           message={`过期硬件（stale）排除正向支持：${advice.stale_hardware.length} 条正向事实的硬件环境快照已过期`}
                           description="过期快照仅作历史上下文引用（refs 中 usable_for_support=false），不作为当前硬件正向建议依据；重新探测环境或重新运行后再评估。" />
                  )}

                  {advice.hypotheses.length > 0 && (
                    <div>
                      <Typography.Text strong>单次观察不直升推荐 · 候选假设（未晋级）：</Typography.Text>
                      <ul data-testid="09b-hypotheses" style={{marginBottom: 0, paddingLeft: 20}}>
                        {advice.hypotheses.slice(0, 10).map((h, i) => (
                          <li key={i}>
                            <Tag color="default">{h.stage ?? "HYPOTHESIS"}</Tag>
                            <Mono value={`${h.field}=${formatValueBrief(h.value)}`} />
                            {" "}独立运行 {h.distinct_run_count}/{h.required_distinct_runs ?? advice.min_distinct_runs}
                            <Typography.Text type="secondary">（{(h.reasons ?? []).join("；") || "复验不足"}）</Typography.Text>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div>
                    <Typography.Text strong>激活建议（suggestions={advice.suggestions.length}）：</Typography.Text>
                    {advice.suggestions.length ? (
                      <Table size="small" rowKey="suggestion_key" pagination={false} scroll={{x: 820}}
                             dataSource={advice.suggestions} columns={suggestionColumns} />
                    ) : <Typography.Text type="secondary"> 当前无激活建议（未自动执行，也未替换基线/预设）。</Typography.Text>}
                  </div>

                  {advice.rejected_suggestions.length > 0 && (
                    <Alert type="info" showIcon data-testid="09b-rejected-suggestions-alert"
                           message={`已被用户拒绝抑制的建议（${advice.rejected_suggestions.length}）`}
                           description={advice.rejected_suggestions.map((r, i) => (
                             <div key={i} data-testid="09b-rejected-item">
                               <Tag color="default">REJECTED</Tag>
                               <Mono value={`${String(r.field)}=${formatValueBrief(r.value)}`} />
                               <span> 原因：{String(r.rejection_reason ?? "")}</span>
                             </div>
                           ))} />
                  )}

                  {/* Rejection form */}
                  <Card size="small" type="inner" title="拒绝建议（追加式审计账本 · 需显式确认）">
                    <Space direction="vertical" size={8} style={{width: "100%"}}>
                      <Space wrap>
                        <Button size="small" disabled={!advice.suggestions.length}
                                data-testid="09b-choose-reject-all"
                                onClick={() => {setSelectedReject({label: "全部当前激活建议"}); setRejectResult(null)}}>
                          选择拒绝全部激活建议
                        </Button>
                        <Typography.Text data-testid="09b-selected-reject-label">
                          当前选择：{selectedReject ? selectedReject.label : "未选择（点击上方某建议「选择拒绝」或选择全部）"}
                        </Typography.Text>
                      </Space>
                      <Input
                        aria-label="拒绝建议原因" data-testid="09b-reject-reason"
                        placeholder="填写拒绝原因（会写入追加式审计账本，不删除 09A 事实）"
                        value={rejectReason} onChange={e => setRejectReason(e.target.value)} maxLength={500}
                      />
                      <Checkbox
                        checked={rejectConfirmed} data-testid="09b-reject-confirm-check"
                        onChange={e => setRejectConfirmed(e.target.checked)}
                      >
                        我确认拒绝所选建议（confirmed=true；仅影响后续建议，不授予也不启动执行）
                      </Checkbox>
                      <Button
                        danger type="primary" data-testid="09b-submit-reject"
                        disabled={!canSubmitReject({
                          selected: !!selectedReject && !!adviceEnv,
                          reason: rejectReason, confirmed: rejectConfirmed, busy: busyAction !== null,
                        })}
                        loading={busyAction === "reject"}
                        onClick={() => void handleReject()}
                      >确认拒绝并生成前后差异</Button>
                    </Space>
                  </Card>

                  {rejectResult && (
                    <Card size="small" title="拒绝前后差异（拒绝前 advice vs 拒绝后 advice）" data-testid="09b-reject-diff-card">
                      <Space direction="vertical" size={8} style={{width: "100%"}}>
                        <Space wrap>
                          <Tag color="blue">decision_id: {rejectResult.decision.decision_id}</Tag>
                          <Tag color={rejectResult.facts_unchanged ? "default" : "red"}>
                            facts_unchanged={String(rejectResult.facts_unchanged)}
                          </Tag>
                          <Tag>replayed={String(rejectResult.replayed)}</Tag>
                          <Tag>evidence_preserved={String(rejectResult.diff.evidence_preserved)}</Tag>
                        </Space>
                        <ul data-testid="09b-reject-diff-lines" style={{margin: 0, paddingLeft: 20}}>
                          {summarizeRejectDiff(rejectResult).map((line, i) => (
                            <li key={i} style={{whiteSpace: "pre-wrap", wordBreak: "break-word"}}>{line}</li>
                          ))}
                        </ul>
                        <details>
                          <summary>查看完整 diff JSON</summary>
                          <pre style={PRE_STYLE}>{JSON.stringify(rejectResult.diff, null, 2)}</pre>
                        </details>
                      </Space>
                    </Card>
                  )}

                  {/* Positive & negative refs */}
                  <Row gutter={[12, 12]}>
                    <Col xs={24} md={12}>
                      <Card size="small" title={`正例引用（positive_refs ${advice.positive_refs.length}）`}>
                        {refList(advice.positive_refs, "09b-positive-refs", "无正例引用（未编造）")}
                      </Card>
                    </Col>
                    <Col xs={24} md={12}>
                      <Card size="small" title={`反例引用（negative_refs ${advice.negative_refs.length}）`}>
                        {refList(advice.negative_refs, "09b-negative-refs", "反例事实为 0（已明示，不代表无风险）")}
                        {advice.counterexamples.some(c => c.evidence_kind === "SCORECARD_DECISION") && (
                          <div style={{marginTop: 6}} data-testid="09b-scorecard-counterexamples">
                            <Typography.Text type="secondary">08A 非晋级 Decision：</Typography.Text>
                            <ul style={{margin: 0, paddingLeft: 18}}>
                              {advice.counterexamples.filter(c => c.evidence_kind === "SCORECARD_DECISION").slice(0, 4).map((c, i) => (
                                <li key={i} style={{wordBreak: "break-all"}}>
                                  outcome={String(c.outcome)} · digest=<Mono value={shortHex(String(c.decision_digest), 16)} />
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </Card>
                    </Col>
                  </Row>

                  {/* ChatStore result */}
                  {adviceEnv?.chat && (
                    <Card size="small" title="01D ChatStore 持久化结果（最近一次写入 · de-ui Chat + 完整引用记录）" data-testid="09b-chat-card">
                      <Space direction="vertical" size={8} style={{width: "100%"}}>
                        <Alert
                          type="info" data-testid="09b-chat-persisted"
                          message={`已持久化：session=${adviceEnv.chat.session_id} · DraftRevision r${adviceEnv.chat.revision} · state=${adviceEnv.chat.state} · source=${adviceEnv.chat.source}`}
                          description={`execution_started=false · training_authorized=false · intent=${adviceEnv.chat.intent} · real_llm=NOT_RUN`}
                        />
                        {adviceEnv.chat.provider_warning && (
                          <Alert type="warning" data-testid="09b-provider-warning"
                                 message={`本地 provider 提示：${adviceEnv.chat.provider_warning}（确定性事实与正反例引用已完整保留）`} />
                        )}
                        <div style={{maxWidth: "100%", overflow: "hidden"}}>
                          <ElementChat title="09B 经验建议对话（de-ui Chat）" messages={chatMessages} />
                        </div>
                        <div data-testid="09b-chat-transcript" style={{maxWidth: "100%"}}>
                          <Typography.Text type="secondary">最近消息原文（含正反例引用，可直接阅读）：</Typography.Text>
                          <ul style={{paddingLeft: 20, marginTop: 4}}>
                            {(adviceEnv.chat.messages ?? []).slice(-3).map(m => (
                              <li key={String(m.id)} data-role={m.role}
                                  style={{whiteSpace: "pre-wrap", wordBreak: "break-word", marginBottom: 4}}>
                                [{m.role}] {m.text}
                              </li>
                            ))}
                          </ul>
                        </div>
                        <details>
                          <summary>查看 Chat draft.proposal（positive_examples / counterexamples 结构化引用）</summary>
                          <pre style={PRE_STYLE}>{JSON.stringify({
                            draft_revision: adviceEnv.chat.revision,
                            state: adviceEnv.chat.state,
                            proposal: (adviceEnv.chat as unknown as {draft?: {proposal?: unknown}}).draft?.proposal,
                          }, null, 2)}</pre>
                        </details>
                      </Space>
                    </Card>
                  )}
                </Space>
              </div>
            )}

            {decisions.length > 0 && (
              <div data-testid="09b-decision-history">
                <Typography.Text type="secondary">本项目拒绝审计记录（只增不改，共 {decisions.length} 条）：</Typography.Text>
                <ul style={{margin: 0, paddingLeft: 18}}>
                  {decisions.slice(0, 5).map(d => (
                    <li key={d.decision_id} style={{wordBreak: "break-all", fontSize: 12}}>
                      <Mono value={d.decision_id} /> · {d.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Space>
        </Card>

        {/* 3. run -> draft template extraction */}
        <Card size="small" title="从运行提取脱敏模板（run → draft）">
          <Space direction="vertical" size={10} style={{width: "100%"}}>
            <Row gutter={[8, 8]}>
              <Col xs={24} sm={12} md={10}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">运行 ID（run_id）</Typography.Text></div>
                <Input aria-label="09B提取运行ID" data-testid="09b-extract-run-input"
                       placeholder="输入本项目的 06A 运行 run_id" value={extractRunId}
                       onChange={e => {setExtractRunId(e.target.value); setExtractResult(null)}} />
              </Col>
              <Col xs={24} sm={12} md={6}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">从列表选择运行</Typography.Text></div>
                <Select
                  aria-label="09B选择提取运行" style={{width: "100%"}} placeholder="选择已有运行"
                  value={runOptions.some(o => o.value === extractRunId) ? extractRunId : undefined}
                  onChange={v => {setExtractRunId(String(v)); setExtractResult(null)}} options={runOptions}
                />
              </Col>
              <Col xs={24} sm={24} md={8}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">自动填充</Typography.Text></div>
                <Button style={{width: "100%"}} disabled={!searchResult?.items.length}
                        data-testid="09b-fill-first-run"
                        onClick={() => {
                          const r = searchResult?.items[0]?.run_id;
                          if (r) {setExtractRunId(r); setExtractResult(null)}
                        }}>使用当前检索首个运行</Button>
              </Col>
            </Row>
            <Row gutter={[8, 8]}>
              <Col xs={24} sm={12} md={8}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">提取模板 ID</Typography.Text></div>
                <Input aria-label="09B提取模板ID" data-testid="09b-extract-tid-input"
                       placeholder="留空自动派生（如 ...-exp）" value={extractTemplateId}
                       onChange={e => setExtractTemplateId(e.target.value)} />
              </Col>
              <Col xs={24} sm={12} md={8}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">模板草案会话 ID</Typography.Text></div>
                <Input aria-label="09B模板草案会话ID" data-testid="09b-extract-session-input"
                       placeholder="留空自动派生 tpl_<template_id>" value={extractSessionId}
                       onChange={e => setExtractSessionId(e.target.value)} />
              </Col>
              <Col xs={24} md={8}>
                <div style={{marginBottom: 4}}><Typography.Text type="secondary">持久化选项（默认不执行）</Typography.Text></div>
                <Space wrap>
                  <Checkbox checked={extractChat} onChange={e => setExtractChat(e.target.checked)}
                            data-testid="09b-extract-chat-check">写入 01D ChatStore</Checkbox>
                  <Checkbox checked={extractSave} onChange={e => setExtractSave(e.target.checked)}
                            data-testid="09b-extract-save-check">保存 05B 模板版本</Checkbox>
                </Space>
              </Col>
            </Row>
            <Space wrap>
              <Button type="primary" disabled={!project || !extractRunId.trim() || busyAction !== null}
                      loading={busyAction === "extract"} data-testid="09b-extract-submit"
                      onClick={() => void handleExtract()}>提取脱敏模板草案</Button>
            </Space>

            {extractResult && (
              <Card size="small" type="inner" title={`提取结果：${String(extractResult.template.template_id ?? "")}`}
                    data-testid="09b-extract-result">
                <Space direction="vertical" size={8} style={{width: "100%"}}>
                  <Space wrap>
                    <Tag color={extractResult.valid ? "blue" : "red"} data-testid="09b-extract-valid">
                      validate_template valid={String(extractResult.valid)}（非执行资格）
                    </Tag>
                    <Tag>移除字段 {extractResult.redaction_summary.total_removed} 处</Tag>
                    {extractResult.chat && <Tag color="blue">Chat DraftRevision r{extractResult.chat.revision}</Tag>}
                    {extractResult.saved_template && (
                      <Tag color="blue">已保存模板 revision {String(extractResult.saved_template.revision ?? "")}</Tag>
                    )}
                  </Space>
                  <div data-testid="09b-extract-redaction-counts">
                    <Typography.Text type="secondary">脱敏统计：</Typography.Text>{" "}
                    <Tag>密钥 secret: {extractResult.redaction_summary.counts_by_category.secret ?? 0}</Tag>
                    <Tag>路径 path: {extractResult.redaction_summary.counts_by_category.path ?? 0}</Tag>
                    <Tag>运行态 runtime: {extractResult.redaction_summary.counts_by_category.runtime ?? 0}</Tag>
                    <Tag>样本 sample: {extractResult.redaction_summary.counts_by_category.sample ?? 0}</Tag>
                    <Tag>脚本 script: {extractResult.redaction_summary.counts_by_category.script ?? 0}</Tag>
                  </div>
                  {extractResult.unbound_fields.length > 0 && (
                    <div data-testid="09b-extract-unbound">
                      <Typography.Text type="secondary">需计划绑定时重新提供的字段：</Typography.Text>{" "}
                      {extractResult.unbound_fields.map(u => <Tag key={u}>{u}</Tag>)}
                    </div>
                  )}
                  {extractResult.chat && (
                    <Alert
                      type="info" data-testid="09b-extract-chat-info" style={{width: "100%"}}
                      message={`模板草案已写入 01D ChatStore：session=${extractResult.chat.session_id}（intent=template，r${extractResult.chat.revision}）`}
                      description={(
                        <Space direction="vertical" size={8} style={{width: "100%"}}>
                          <div>在下方点击「在 05B 模板设计器中打开此会话」可直接加载本共享草案；也可在模板设计器页「Chat 会话 ID」输入该会话后点「打开会话」。</div>
                          <div>
                            <Button size="small" type="primary" data-testid="09b-open-in-designer"
                                    onClick={() => {
                                      const s = extractResult.chat;
                                      const tid = String(extractResult.template.template_id ?? "");
                                      if (!s) return;
                                      setDesignerSession({sessionId: s.session_id, templateId: tid});
                                      props.onOpenTemplateSession?.(s.session_id, tid);
                                    }}>在 05B 模板设计器中打开此会话</Button>
                          </div>
                        </Space>
                      )}
                    />
                  )}
                  <div>
                    <Typography.Text strong>模板节点预览（已去绑定/脱敏）：</Typography.Text>
                    <ul style={{paddingLeft: 20, marginBottom: 4}} data-testid="09b-extract-nodes">
                      {((extractResult.template.nodes as Array<Dict>) ?? []).map(n => (
                        <li key={String(n.id)}>
                          <Mono value={n.id} /> · {String(n.capability ?? n.kind)}
                        </li>
                      ))}
                    </ul>
                  </div>
                  <details>
                    <summary>查看去绑定草案 chat_proposal JSON（05B 可直接加载）</summary>
                    <pre style={PRE_STYLE} data-testid="09b-extract-proposal-json">
                      {JSON.stringify(extractResult.chat_proposal, null, 2)}
                    </pre>
                  </details>
                </Space>
              </Card>
            )}

            {designerSession && (
              <div data-testid="09b-embedded-designer" style={{width: "100%", maxWidth: "100%"}}>
                <Alert
                  type="success" showIcon style={{marginBottom: 8, width: "100%"}}
                  message={`05B 模板设计器接续打开：session=${designerSession.sessionId}`}
                  description={(
                    <Space direction="vertical" size={8} style={{width: "100%"}}>
                      <div>{`目标草案 template_id=${designerSession.templateId}（共享 01D DraftRevision；保存前仍须通过服务端模板校验，修改派生新版本）。`}</div>
                      <div>
                        <Button size="small" data-testid="09b-close-designer"
                                onClick={() => setDesignerSession(null)}>收起设计器</Button>
                      </div>
                    </Space>
                  )}
                />
                <TemplateDesignerPanel
                  key={`${designerSession.sessionId}:${designerSession.templateId}`}
                  project={project} initialTab="template" tab="template"
                  initialSessionId={designerSession.sessionId}
                />
              </div>
            )}
          </Space>
        </Card>
      </Space>
    </div>
  );
}

export type {ExperienceAdvisorClient};
export default ExperienceAdvisorPanel;
