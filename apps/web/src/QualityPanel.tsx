import {useEffect,useMemo,useRef,useState,type CSSProperties} from "react";
import {Alert,Button,Card,Checkbox,Col,Descriptions,Empty,Input,InputNumber,Row,Select,Space,Table,Tag,Typography} from "antd";
import type {ToolClient} from "./api.ts";
import {createModelDetailHttpClient} from "./models/client.ts";
type Repair={row:number;changes:Record<string,string>};
type Finding={row:number;id:string|null;status:string;reasons:string[];content?:Record<string,string>};
export function QualityPanel({project,client,source,disabled,onSaved}:{project:string;client:ToolClient;source:Record<string,unknown>;disabled:boolean;onSaved:(path:string)=>void}){
  const [threshold,setThreshold]=useState(.85);
  const [language,setLanguage]=useState(true);
  const [report,setReport]=useState<Record<string,unknown>|null>(null);
  const [sourceSha,setSourceSha]=useState<string|null>(null);
  const [repairs,setRepairs]=useState<Repair[]>([]);
  const [selected,setSelected]=useState<number|null>(null);
  const [changes,setChanges]=useState<Record<string,string>>({});
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const locked=disabled||busy;
  const preview=(Array.isArray(report?.review_preview)?report.review_preview:[]) as Finding[];
  const findings=(Array.isArray(report?.findings)?report.findings:[]) as Finding[];
  async function run(save=false,next=repairs){
    setBusy(true);setError("");
    try{
      const r=await client.quality(project,{...source,near_threshold:threshold,check_language:language,repairs:next,...(sourceSha&&(save||next.length)?{expected_source:sourceSha}:{}),...(save?{expected_report:report?.report_id}:{})},save);
      setSourceSha(String(r.source_sha256));setReport(r);setSelected(null);setChanges({});setRepairs(next);
      if(save)onSaved(String(r.candidate_path));
    }catch(e){setReport(null);setSourceSha(null);setRepairs([]);setSelected(null);setChanges({});setError(e instanceof Error?e.message:String(e));}finally{setBusy(false)}
  }
  return <Space direction="vertical" style={{width:"100%",marginTop:12}}>
    <Alert type="info" message="规则质量筛选：精确重复排除，冲突及近似样本进入复核。未验证语义正确性；原始文件不改动。"/>
    {error&&<Alert type="error" message={error}/>}
    <Space wrap>近似匹配阈值 <InputNumber min={.7} max={1} step={.05} value={threshold} disabled={locked} onChange={v=>{setThreshold(v??.85);setReport(null)}}/>
      <Checkbox checked={language} disabled={locked} onChange={e=>{setLanguage(e.target.checked);setReport(null)}}>翻译语种脚本提示</Checkbox>
      <Button disabled={locked} loading={busy} onClick={()=>void run()}>筛选数据质量</Button>
      {repairs.length>0&&<Button disabled={locked} onClick={()=>void run(false,[])}>清除 {repairs.length} 项修正并重新筛选</Button>}
    </Space>
    {report&&<>
      <Typography.Text>共 {String(report.rows)} 条 · 可用候选 {String(report.accepted)} · 待复核 {String(report.review)} · 拒绝 {String(report.rejected)}</Typography.Text>
      {report.near_scan_truncated===true&&<Alert type="warning" message="近似扫描达到资源上限，可能有未发现的相似项。"/>}
      <Table size="small" rowKey="row" pagination={{pageSize:8}} dataSource={findings} columns={[{title:"行号（从0开始）",dataIndex:"row"},{title:"状态",dataIndex:"status"},{title:"原因",dataIndex:"reasons",render:v=>Array.isArray(v)?v.join(", "):String(v)}]}/>
      {preview.length>0&&<><Select placeholder="选择待修正样本" style={{width:"100%"}} value={selected??undefined} disabled={locked} onChange={v=>{setSelected(v);setChanges({...preview.find(r=>r.row===v)?.content})}} options={preview.map(r=>({label:"第 "+r.row+" 行 · "+r.reasons.join(", "),value:r.row}))}/>
        {selected!==null&&<>{Object.entries(changes).map(([k,v])=><div key={k}><Typography.Text>{k}</Typography.Text><Input.TextArea value={v} maxLength={4096} disabled={locked} onChange={e=>setChanges(x=>({...x,[k]:e.target.value}))}/></div>)}
          <Button disabled={locked} onClick={()=>void run(false,[...repairs.filter(r=>r.row!==selected),{row:selected,changes}])}>应用内容修正并重新筛选</Button></>}
      </>}
      <details><summary>质量统计、覆盖及候选预览</summary><pre className="result-json">{JSON.stringify({reason_counts:report.reason_counts,coverage:report.coverage,preview:report.preview,report_id:report.report_id},null,2)}</pre></details>
      <Button type="primary" disabled={locked||Number(report.accepted)<=0||report.state==="CANDIDATE_SAVED"||selected!==null} onClick={()=>void run(true)}>保存筛选后候选，供数据建设复用</Button>
      {report.state==="CANDIDATE_SAVED"&&<Typography.Text copyable>{String(report.candidate_path)}</Typography.Text>}
    </>}
  </Space>
}


// ---------------------------------------------------------------------------
// R6 08A 独立评测和选优: modelRefs + protocol -> Scorecards + Decision.
// Shared by model-library, scenario and plan-node callers via one backend service.
// Pure helpers below are SSR-safe and unit-tested without DOM mocks.
// ---------------------------------------------------------------------------

type AnyDict = Record<string, any>;
export type IndependentEvalMode = "scenario" | "library" | "node";

export interface IndependentEvalDeepLink {
  scenario: string | null;
  evalId: string | null;
  protocolDigest: string | null;
  runId: string | null;
  taskIds: string[];
  mode: IndependentEvalMode | null;
}

export function parseIndependentEvalDeepLink(search?: string | null): IndependentEvalDeepLink {
  let params: URLSearchParams;
  try {
    params = new URLSearchParams(typeof search === "string" ? search.replace(/^\?/, "") : "");
  } catch {
    params = new URLSearchParams();
  }
  const cleanToken = (v: string | null, max = 128): string | null => {
    if (!v) return null;
    const s = v.trim();
    return s.length > 0 && s.length <= max && /^[A-Za-z0-9_.:-]+$/.test(s) ? s : null;
  };
  const pdRaw = (params.get("protocol_digest") || params.get("eval_protocol") || "").trim();
  const protocolDigest = /^[0-9a-f]{64}$/.test(pdRaw) ? pdRaw : null;
  const modeRaw = params.get("source") || params.get("eval_mode");
  const mode: IndependentEvalMode | null =
    modeRaw === "scenario" || modeRaw === "library" || modeRaw === "node" ? modeRaw : null;
  const taskRaw = params.get("task_ids") || params.get("task_id") || "";
  const taskIds = Array.from(new Set(taskRaw.split(",").map(s => s.trim()).filter(Boolean))).slice(0, 32);
  return {
    scenario: cleanToken(params.get("scenario")),
    evalId: cleanToken(params.get("eval_id")),
    protocolDigest,
    runId: cleanToken(params.get("run_id")),
    taskIds,
    mode,
  };
}

export function format08aMetric(value: unknown, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "未测量 (null)";
}

export function format08aPercent(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "未测量";
}

export function decision08aBannerSpec(decision: AnyDict | null | undefined): {
  alertType: "info" | "warning" | "success" | "error";
  tagColor: string;
  headline: string;
} {
  const d = decision && typeof decision === "object" ? decision : {};
  if (d.decision === "RECOMMEND_CANDIDATE" && d.outcome === "IMPROVED" && d.adoption !== "ADOPTED") {
    return {
      alertType: "info", tagColor: "blue",
      headline: "指标层建议候选（metric recommendation only，不等于人工采纳或部署）",
    };
  }
  if (d.decision === "RETAIN_BASELINE") {
    return {
      alertType: "warning", tagColor: "gold",
      headline: "保留基线（RETAIN_BASELINE）：候选未通过采纳门禁或无收益/不可比，基线不变",
    };
  }
  return {
    alertType: "info", tagColor: "default",
    headline: d.decision === "HOLD" ? "HOLD：暂不晋级，保留现状并需补充证据" : "未运行 / 未知评测结论（不作晋级）",
  };
}

export interface IndependentEvalPayloadInput {
  mode: IndependentEvalMode;
  scenario?: AnyDict | null;
  protocolSource?: "scenario" | "saved" | "digest";
  savedProtocolDigest?: string | null;
  customProtocolDigest?: string | null;
  selectedModels?: Array<{ref?: AnyDict; model_id?: string; id?: string; [k: string]: any} | AnyDict>;
  modelBaselineId?: string | null;
  useFixtureOnModels?: boolean;
  modelFixtureProfile?: string;
  runId?: string;
  taskIdsText?: string;
  benchmark?: boolean;
  fixtureComet?: boolean | null;
}

export function buildIndependentEvalPayload(input: IndependentEvalPayloadInput): AnyDict {
  const mode = input.mode;
  const protocolSource = input.protocolSource || "scenario";

  // 1) Build and validate modelRefs first so model/node input errors are deterministic.
  let modelRefs: AnyDict[];
  let baseline: string | undefined;
  let useDataset = mode === "scenario";
  if (mode === "scenario") {
    if (!input.scenario || !Array.isArray(input.scenario.model_refs) || input.scenario.model_refs.length === 0) {
      throw new Error("评测场景缺少 modelRefs");
    }
    modelRefs = input.scenario.model_refs;
  } else if (mode === "library") {
    const models = Array.isArray(input.selectedModels) ? input.selectedModels : [];
    if (models.length === 0) throw new Error("请至少选择一个模型库版本（单选产出 Scorecard，多选与基线比较）");
    modelRefs = models.map(m => {
      const r: AnyDict = m && m.ref && typeof m.ref === "object" ? m.ref : m;
      const id = String(r.id || m.id || m.model_id || "");
      if (!id) throw new Error("所选模型缺少 id");
      const out: AnyDict = {kind: "model", id, label: String(m.model_id || r.label || id)};
      if (typeof r.revision === "number") out.revision = r.revision;
      if (typeof r.digest === "string" && r.digest) out.digest = r.digest;
      return out;
    });
    if (input.useFixtureOnModels) {
      const candProfile = input.modelFixtureProfile || "candidate_improved";
      const bIdx = modelRefs.findIndex(r => r.id === input.modelBaselineId);
      const baselineIdx = bIdx >= 0 ? bIdx : 0;
      modelRefs.forEach((r, idx) => {
        r.profile = idx === baselineIdx ? "baseline" : candProfile;
        r.fixture_only = true;
      });
      const b = modelRefs[baselineIdx];
      if (b) baseline = b.id;
      useDataset = true;
    }
  } else {
    const runId = String(input.runId || "").trim();
    const rawTasks = String(input.taskIdsText || "").split(",").map(s => s.trim()).filter(Boolean);
    const tasks = Array.from(new Set(rawTasks));
    if (!runId) throw new Error("节点模式需要填写计划运行 run_id");
    if (tasks.length === 0) throw new Error("节点模式需要至少一个 task_id（多个用英文逗号分隔）");
    if (tasks.length !== rawTasks.length) throw new Error("节点 task_id 列表存在重复项，请去重后再评测");
    modelRefs = tasks.map(t => ({kind: "node_output", run_id: runId, task_id: t, label: "node:" + t}));
    useDataset = true;
  }

  // 2) Resolve pinned protocol (explicit hex digest string or inline scenario protocol).
  let protocol: unknown;
  if (protocolSource === "saved") {
    const pdg = String(input.savedProtocolDigest || "").trim();
    if (!/^[0-9a-f]{64}$/.test(pdg)) throw new Error("请选择或输入 64 位 hex 的已保存 protocol_digest");
    protocol = pdg;
  } else if (protocolSource === "digest") {
    const pdg = String(input.customProtocolDigest || "").trim();
    if (!/^[0-9a-f]{64}$/.test(pdg)) throw new Error("protocol_digest 必须为 64 位小写 hex");
    protocol = pdg;
  } else {
    if (!input.scenario || !input.scenario.protocol) throw new Error("场景协议尚未加载完成");
    protocol = input.scenario.protocol;
  }

  const payload: AnyDict = {
    modelRefs, protocol,
    benchmark: input.benchmark === undefined ? Boolean(input.scenario?.benchmark) : Boolean(input.benchmark),
  };
  if (input.scenario && input.scenario.dataset && useDataset) payload.dataset = input.scenario.dataset;
  if (mode === "scenario" && input.scenario?.id) payload.scenario = input.scenario.id;
  if (baseline) payload.baseline = baseline;
  const fc = input.fixtureComet !== undefined && input.fixtureComet !== null
    ? input.fixtureComet : (input.scenario && input.scenario.fixture_comet);
  if (fc !== undefined && fc !== null) payload.fixture_comet = Boolean(fc);
  return payload;
}


const defaultHttpFetch: typeof fetch = (input, init) => fetch(input, init);

export function createIndependentEvalClient(project: string, fetchImpl?: typeof fetch, opts?: {baseUrl?: string}) {
  const fetcher = fetchImpl || defaultHttpFetch;
  const origin = (opts?.baseUrl || "").replace(/\/+$/, "");
  const base = `${origin}/api/v1/projects/${encodeURIComponent(project)}`;
  const modelClient = createModelDetailHttpClient(fetcher, {baseUrl: origin});

  async function request(path: string, body?: unknown, signal?: AbortSignal): Promise<AnyDict> {
    const init: RequestInit = body === undefined
      ? {method: "GET", headers: {Accept: "application/json"}, signal}
      : {method: "POST", headers: {Accept: "application/json", "Content-Type": "application/json"}, body: JSON.stringify(body), signal};
    const res = await fetcher(base + path, init);
    let payload: unknown = null;
    try {
      if (typeof res.text === "function") {
        const t = await res.text();
        payload = t ? JSON.parse(t) : null;
      } else if (typeof res.json === "function") {
        payload = await res.json();
      }
    } catch {
      payload = null;
    }
    if (!res.ok) {
      const p = payload as AnyDict | null;
      let msg = p && typeof p.detail === "string" ? p.detail : `HTTP ${res.status}`;
      if (Array.isArray(p?.field_errors) && p.field_errors.length > 0) {
        const fe = p.field_errors[0] as AnyDict;
        msg += `（${String(fe.code || fe.field || "")}）`;
      }
      throw new Error(msg);
    }
    return (payload && typeof payload === "object" ? payload : {}) as AnyDict;
  }

  return {
    capabilities: (signal?: AbortSignal) => request("/evaluation/capabilities", undefined, signal),
    protocols: (signal?: AbortSignal) => request("/studio/eval/protocols?limit=100", undefined, signal),
    recentRuns: (signal?: AbortSignal) => request("/evaluation/runs?limit=20", undefined, signal),
    runDetail: (id: string, signal?: AbortSignal) =>
      request(`/evaluation/runs/${encodeURIComponent(id)}`, undefined, signal),
    compare: (payload: AnyDict, signal?: AbortSignal) => request("/evaluation/compare", payload, signal),
    listModels: (signal?: AbortSignal) => modelClient.listModels
      ? modelClient.listModels(project, {signal})
      : Promise.reject(new Error("模型列表客户端未提供 listModels")),
  };
}

export type IndependentEvalClient = ReturnType<typeof createIndependentEvalClient>;

export function flattenScorecardSlices(card: AnyDict): AnyDict[] {
  const out: AnyDict[] = [];
  const dirs = card && card.directions && typeof card.directions === "object" ? card.directions : {};
  const doms = card && card.domains && typeof card.domains === "object" ? card.domains : {};
  for (const d of Object.keys(dirs)) {
    out.push({key: `dir:${d}`, rowKind: "direction", direction: d, domainLabel: "方向汇总", slice: dirs[d] || {}});
    const dm = doms[d] && typeof doms[d] === "object" ? doms[d] : {};
    for (const dom of Object.keys(dm).sort()) {
      out.push({key: `dom:${d}:${dom}`, rowKind: "domain", direction: d, domainLabel: dom, slice: dm[dom] || {}});
    }
  }
  return out;
}

export function semanticSliceText(sem: AnyDict | null | undefined): string {
  const s = sem && typeof sem === "object" ? sem : {};
  const status = typeof s.status === "string" ? s.status : "PENDING_REVIEW";
  return `${status} · 严重率 ${s.severe_rate == null ? "未审(null)" : format08aPercent(s.severe_rate)}`;
}

function msText(v: unknown): string {
  return typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(3)} ms` : "未测量 (null)";
}

function shortHex(v: unknown, n = 14): string {
  return typeof v === "string" && v.length > n ? `${v.slice(0, n)}…` : String(v ?? "—");
}

const wrapCodeStyle: CSSProperties = {wordBreak: "break-all", overflowWrap: "anywhere"};

export const INDEPENDENT_EVAL_TEXT = {
  title: "独立评测与选优（08A · modelRefs+protocol→Scorecards+Decision）",
  run: "运行独立评测与选优",
  refresh: "刷新评测数据",
  scenarioLabel: "08A 评测场景",
  protocolSourceLabel: "协议来源",
  savedProtocolLabel: "已保存评测协议版本",
  modeLabel: "评测对象来源",
  benchmarkLabel: "核对 batch 1/4/8 与 EOS（#100）",
} as const;


export function scorecard08aColumns(): AnyDict[] {
  return [
    {title: "方向", dataIndex: "direction", key: "direction", width: 90},
    {title: "领域/切片", dataIndex: "domainLabel", key: "domain", width: 120},
    {
      title: "分母 n / 参考", key: "n", width: 120,
      render: (_v: unknown, row: AnyDict) => {
        const s = row.slice || {};
        return `${s.n == null ? "—" : String(s.n)} / ${s.reference_count == null ? "—" : String(s.reference_count)}（缺参 ${s.missing_reference_count == null ? "—" : String(s.missing_reference_count)}）`;
      },
    },
    {
      title: "chrF++", key: "chrfpp", width: 110,
      render: (_v: unknown, row: AnyDict) => format08aMetric(row.slice?.chrfpp, 2),
    },
    {
      title: "本地 COMET", key: "comet", width: 150,
      render: (_v: unknown, row: AnyDict) => {
        const s = row.slice || {};
        if (s.comet == null) return <span className="indep-comet-null">未测量 (null)</span>;
        const tag = s.comet_provenance === "CONTROLLED_FIXTURE_COMET" ? "（受控样例）"
          : s.real_local_comet ? "（本地离线 COMET）" : "（声明来源）";
        return <span>{format08aMetric(s.comet, 4)}{tag}</span>;
      },
    },
    {
      title: "语义状态 / 严重率", key: "semantic", width: 210,
      render: (_v: unknown, row: AnyDict) => {
        const sem = row.slice?.semantic || {};
        const color = sem.status === "REVIEWED" ? "green" : sem.status === "DEGRADED" ? "red" : "orange";
        return <Space size={4} wrap><Tag color={color}>{sem.status || "PENDING_REVIEW"}</Tag><span>{semanticSliceText(sem).split(" · ")[1]}</span></Space>;
      },
    },
    {
      title: "EOS / 截断率", key: "eos", width: 170,
      render: (_v: unknown, row: AnyDict) => {
        const p = row.slice?.performance || {};
        return `EOS ${format08aPercent(p.eos_rate)} · 截断 ${format08aPercent(p.length_cap_rate)}`;
      },
    },
    {
      title: "延迟 / 峰值显存", key: "perf", width: 200,
      render: (_v: unknown, row: AnyDict) => {
        const p = row.slice?.performance || {};
        return <div><div>延迟均ms {format08aMetric(p.latency_ms_mean, 2)}</div><div>显存 {p.peak_vram_bytes == null ? "未测量 (null)" : format08aMetric(p.peak_vram_bytes, 0) + " B"}</div></div>;
      },
    },
  ];
}

export function batchRun08aColumns(): AnyDict[] {
  return [
    {title: "batch", dataIndex: "batch_size", key: "bs", width: 70},
    {title: "有效 batch", dataIndex: "effective_batch_size", key: "ebs", width: 90},
    {
      title: "EOS 数 / 率", key: "eos", width: 125,
      render: (_v: unknown, r: AnyDict) => `${r.eos_count ?? "—"} (${format08aPercent(r.eos_rate)})`,
    },
    {
      title: "截断 数 / 率", key: "cap", width: 125,
      render: (_v: unknown, r: AnyDict) => `${r.length_cap_count ?? "—"} (${format08aPercent(r.length_cap_rate)})`,
    },
    {
      title: "chrF++（分方向）", key: "chrfpp", width: 170,
      render: (_v: unknown, r: AnyDict) => {
        const cb = r.chrfpp_by_direction || {};
        const keys = Object.keys(cb);
        return keys.length ? <div>{keys.map(d => <div key={d}>{d}: {format08aMetric(cb[d], 2)}</div>)}</div> : "—";
      },
    },
    {
      title: "本地 COMET", key: "comet", width: 135,
      render: (_v: unknown, r: AnyDict) => r.comet == null
        ? <span>未测量 (null)</span>
        : <span>{format08aMetric(r.comet, 4)}{r.comet_status === "MEASURED" ? "" : ` (${r.comet_status})`}</span>,
    },
    {
      title: "吞吐 句/s（实测时钟）", key: "sps", width: 160,
      render: (_v: unknown, r: AnyDict) => {
        const p = r.performance || {};
        return <div><div>{format08aMetric(p.sentences_per_s, 1)}</div><div style={{fontSize: 11}}>{String(p.provenance || "—")}</div></div>;
      },
    },
    {
      title: "与 batch 1 等价核对", key: "eq", width: 250,
      render: (_v: unknown, r: AnyDict) => {
        const c = r.comparison_vs_batch1;
        if (!c) return <Tag color="blue">batch 1 基线参照</Tag>;
        return (
          <div>
            <Tag color={c.equivalent ? "green" : "red"}>{c.equivalent ? "等价一致" : "不等价（异常）"}</Tag>
            {!c.equivalent && <div style={{fontSize: 12, wordBreak: "break-all"}}>{(c.reasons || []).join(", ")}</div>}
          </div>
        );
      },
    },
    {
      title: "逐条 ID/结果记录", key: "items", width: 120,
      render: (_v: unknown, r: AnyDict) => `${Array.isArray(r.item_results) ? r.item_results.length : 0} 条`,
    },
  ];
}

function modelKeyOf(m: AnyDict): string {
  const r = m?.ref || {};
  return `${String(r.id || m.id || m.model_id || "")}@${String(r.revision ?? "asset")}|${String(r.digest || "").slice(0, 12)}`;
}

export function IndependentEvaluationPanel({project, initialSearch, fetchImpl, baseUrl}: {
  project: string;
  initialSearch?: string;
  fetchImpl?: typeof fetch;
  baseUrl?: string;
}) {
  const [deepLink] = useState<IndependentEvalDeepLink>(() =>
    parseIndependentEvalDeepLink(initialSearch !== undefined
      ? initialSearch
      : (typeof window !== "undefined" ? window.location.search : "")));
  const api = useMemo(
    () => createIndependentEvalClient(project, fetchImpl, baseUrl ? {baseUrl} : undefined),
    [project, fetchImpl, baseUrl],
  );

  const [capabilities, setCapabilities] = useState<AnyDict | null>(null);
  const [models, setModels] = useState<AnyDict[]>([]);
  const [savedProtocols, setSavedProtocols] = useState<AnyDict[]>([]);
  const [recentRuns, setRecentRuns] = useState<AnyDict[]>([]);
  const [loadingMeta, setLoadingMeta] = useState(false);
  const [metaErrors, setMetaErrors] = useState<string[]>([]);
  const [reloadNonce, setReloadNonce] = useState(0);

  const [mode, setMode] = useState<IndependentEvalMode>(() =>
    deepLink.mode || (deepLink.runId && deepLink.taskIds.length ? "node" : "scenario"));
  const [scenarioId, setScenarioId] = useState<string>(() => {
    if (deepLink.scenario) return deepLink.scenario;
    return (deepLink.mode === "node" || (deepLink.runId && deepLink.taskIds.length)) ? "bidirectional_improve" : "single_direction";
  });
  const [protocolSource, setProtocolSource] = useState<"scenario" | "saved" | "digest">(
    deepLink.protocolDigest ? "digest" : "scenario");
  const [savedProtocolDigest, setSavedProtocolDigest] = useState<string | null>(null);
  const [customProtocolDigest, setCustomProtocolDigest] = useState<string>(deepLink.protocolDigest || "");
  const [selectedModelKeys, setSelectedModelKeys] = useState<string[]>([]);
  const [modelBaselineId, setModelBaselineId] = useState<string | null>(null);
  const [useFixtureOnModels, setUseFixtureOnModels] = useState(false);
  const [modelFixtureProfile, setModelFixtureProfile] = useState("candidate_improved");
  const [runId, setRunId] = useState(deepLink.runId || "");
  const [taskIdsText, setTaskIdsText] = useState(deepLink.taskIds.join(","));
  const [benchmarkOverride, setBenchmarkOverride] = useState<boolean | null>(null);
  const [fixtureCometOverride, setFixtureCometOverride] = useState<boolean | null>(null);

  const [result, setResult] = useState<AnyDict | null>(null);
  const [resultOrigin, setResultOrigin] = useState<"live" | "persisted" | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const deepLinkLoadedRef = useRef<string | null>(null);

  const scenarios: AnyDict[] = Array.isArray(capabilities?.scenarios) ? capabilities.scenarios : [];
  const currentScenario = scenarios.find(s => s.id === scenarioId) || null;
  const modelsByKey = useMemo(() => {
    const m = new Map<string, AnyDict>();
    for (const item of models) m.set(modelKeyOf(item), item);
    return m;
  }, [models]);
  const selectedModels = selectedModelKeys.map(k => modelsByKey.get(k)).filter(Boolean) as AnyDict[];

  const invalidate = () => { setResult(null); setResultOrigin(null); setError(""); };

  useEffect(() => {
    let cancelled = false;
    const ctrl = new AbortController();
    setLoadingMeta(true);
    setMetaErrors([]);
    Promise.allSettled([
      api.capabilities(ctrl.signal),
      api.listModels(ctrl.signal),
      api.protocols(ctrl.signal),
      api.recentRuns(ctrl.signal),
    ]).then(([capR, modR, protR, runR]) => {
      if (cancelled) return;
      const errs: string[] = [];
      if (capR.status === "fulfilled") {
        setCapabilities(capR.value);
        const list = Array.isArray(capR.value.scenarios) ? capR.value.scenarios : [];
        setScenarioId(prev => (list.some((s: AnyDict) => s.id === prev) ? prev : String(list[0]?.id || prev)));
      } else errs.push("能力/场景接口: " + String(capR.reason?.message || capR.reason));
      if (modR.status === "fulfilled") setModels(Array.isArray(modR.value) ? modR.value : []);
      else errs.push("模型库列表: " + String(modR.reason?.message || modR.reason));
      if (protR.status === "fulfilled") {
        const items = Array.isArray(protR.value.items) ? protR.value.items : [];
        setSavedProtocols(items);
        setSavedProtocolDigest(prev => prev || (items[0]?.protocol_digest ? String(items[0].protocol_digest) : null));
      } else errs.push("已保存协议: " + String(protR.reason?.message || protR.reason));
      if (runR.status === "fulfilled") setRecentRuns(Array.isArray(runR.value.items) ? runR.value.items : []);
      else errs.push("最近评测记录: " + String(runR.reason?.message || runR.reason));
      setMetaErrors(errs);
      setLoadingMeta(false);
    });
    return () => { cancelled = true; ctrl.abort(); };
  }, [api, reloadNonce]);

  useEffect(() => {
    if (!deepLink.evalId) return;
    const k = `${project}:${deepLink.evalId}`;
    if (deepLinkLoadedRef.current === k) return;
    deepLinkLoadedRef.current = k;
    let cancelled = false;
    api.runDetail(deepLink.evalId).then(r => {
      if (!cancelled) { setResult(r); setResultOrigin("persisted"); setError(""); }
    }).catch(e => {
      if (!cancelled) setError("深链评测回执读取失败：" + (e instanceof Error ? e.message : String(e)));
    });
    return () => { cancelled = true; };
  }, [api, deepLink.evalId, project]);

  const syncEvalUrl = (evalId: string) => {
    if (typeof window === "undefined" || !evalId) return;
    try {
      const u = new URL(window.location.href);
      u.searchParams.set("eval_id", evalId);
      window.history.replaceState(null, "", u.pathname + u.search + u.hash);
    } catch { /* history may be unavailable in embedded test environments */ }
  };

  async function runEvaluation() {
    if (busy) return;
    let payload: AnyDict;
    try {
      payload = buildIndependentEvalPayload({
        mode, scenario: currentScenario, protocolSource, savedProtocolDigest, customProtocolDigest,
        selectedModels, modelBaselineId, useFixtureOnModels, modelFixtureProfile, runId, taskIdsText,
        benchmark: benchmarkOverride ?? undefined, fixtureComet: fixtureCometOverride,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    setBusy(true);
    setError("");
    try {
      const r = await api.compare(payload);
      setResult(r);
      setResultOrigin("live");
      syncEvalUrl(String(r.evaluation_id || ""));
      try {
        const rr = await api.recentRuns();
        setRecentRuns(Array.isArray(rr.items) ? rr.items : []);
      } catch { /* keep primary evaluation result visible */ }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function openPersisted(evalId: string) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const r = await api.runDetail(evalId);
      setResult(r);
      setResultOrigin("persisted");
      syncEvalUrl(String(r.evaluation_id || evalId));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const benchmarkChecked = benchmarkOverride !== null ? benchmarkOverride : Boolean(currentScenario?.benchmark);
  const fixtureCometChecked = fixtureCometOverride !== null
    ? fixtureCometOverride
    : Boolean(currentScenario ? currentScenario.fixture_comet : false);

  return (
    <div data-testid="independent-eval-panel" style={{width: "100%", maxWidth: "100%", minWidth: 0, marginTop: 12}}>
      <Card
        title={INDEPENDENT_EVAL_TEXT.title}
        extra={<Space size={8} wrap><Tag color="blue">模型库与节点共用服务</Tag><Typography.Link href={"#/projects/"+encodeURIComponent(project)+"/models"}>模型库</Typography.Link><Typography.Link href={"#/projects/"+encodeURIComponent(project)+"/plans"}>执行计划</Typography.Link></Space>}
        style={{maxWidth: "100%"}}
      >
        <Space direction="vertical" size="middle" style={{width: "100%"}}>
          <Alert
            type="info" showIcon
            message="模型库比较、场景对照与计划节点选择共用同一后端 IndependentEvaluationService。"
            description="严格使用协议固定参考与分母；FIT 不作评测集，绝不读取 holdout/Test；指标建议与人工采纳、模型替换分离。"
          />
          <div data-testid="indep-boundaries-tags">
            <Space size={4} wrap>
              <Tag color="default">真实 GPU: {capabilities?.boundaries?.real_gpu || "NOT_RUN"}</Tag>
              <Tag color="default">真实 COMET: {capabilities?.boundaries?.real_comet || "NOT_RUN"}</Tag>
              <Tag color="default">模型下载: {capabilities?.boundaries?.model_download || "NOT_RUN"}</Tag>
              <Tag color="default">付费 API: NOT_RUN</Tag>
              <Tag color="red">holdout/Test 不访问</Tag>
              <Tag color="red">FIT 不作评测分母</Tag>
            </Space>
          </div>
          {metaErrors.length > 0 && (
            <Alert type="warning" showIcon message="部分元数据读取失败（可重试；失败不会伪造空数据通过）" description={metaErrors.join("；")} />
          )}
          {error && (
            <div data-testid="indep-eval-error">
              <Alert type="error" showIcon message={error} closable onClose={() => setError("")} />
            </div>
          )}

          <Row gutter={[12, 12]}>
            <Col xs={24} md={8}>
              <Typography.Text strong>评测对象来源</Typography.Text>
              <div data-testid="indep-mode-select" style={{marginTop: 4}}>
                <Select
                  aria-label={INDEPENDENT_EVAL_TEXT.modeLabel}
                  style={{width: "100%"}} virtual={false} value={mode}
                  options={[
                    {value: "scenario", label: "固定对照场景（受控样例）"},
                    {value: "library", label: "模型库版本（从模型库发起比较）"},
                    {value: "node", label: "执行计划节点输出（06B run/task）"},
                  ]}
                  onChange={v => { setMode(v as IndependentEvalMode); invalidate(); }}
                />
              </div>
            </Col>
            <Col xs={24} md={8}>
              <Typography.Text strong>评测协议来源</Typography.Text>
              <div data-testid="indep-protocol-source-select" style={{marginTop: 4}}>
                <Select
                  aria-label={INDEPENDENT_EVAL_TEXT.protocolSourceLabel}
                  style={{width: "100%"}} virtual={false} value={protocolSource}
                  options={[
                    {value: "scenario", label: "场景固定协议（inline EvalMethod）"},
                    {value: "saved", label: "04C 已保存协议版本（protocol_digest）"},
                    {value: "digest", label: "手工输入 protocol_digest"},
                  ]}
                  onChange={v => { setProtocolSource(v as "scenario" | "saved" | "digest"); invalidate(); }}
                />
              </div>
            </Col>
            <Col xs={24} md={8}>
              <Typography.Text strong>选项（#100 批量与 COMET）</Typography.Text>
              <div style={{marginTop: 4}}>
                <Space direction="vertical" size={2}>
                  <Checkbox
                    checked={benchmarkChecked}
                    onChange={e => { setBenchmarkOverride(e.target.checked); invalidate(); }}
                  >{INDEPENDENT_EVAL_TEXT.benchmarkLabel}</Checkbox>
                  <Checkbox
                    checked={fixtureCometChecked}
                    onChange={e => { setFixtureCometOverride(e.target.checked); invalidate(); }}
                  >受控 COMET 样例（非真实 COMET）</Checkbox>
                </Space>
              </div>
            </Col>
          </Row>

          {mode === "scenario" && (
            <Card size="small" title="场景 modelRefs 与固定协议预览" style={{maxWidth: "100%"}}>
              <Space direction="vertical" size="small" style={{width: "100%"}}>
                <div data-testid="indep-scenario-select">
                  <Select
                    aria-label={INDEPENDENT_EVAL_TEXT.scenarioLabel}
                    style={{width: "100%"}} virtual={false}
                    value={scenarioId}
                    loading={loadingMeta && scenarios.length === 0}
                    options={scenarios.map(s => ({value: String(s.id), label: String(s.title)}))}
                    onChange={v => {
                      setScenarioId(v); setBenchmarkOverride(null); setFixtureCometOverride(null); invalidate();
                    }}
                  />
                </div>
                {currentScenario ? (
                  <>
                    <Typography.Paragraph type="secondary" style={{marginBottom: 0}}>{currentScenario.description}</Typography.Paragraph>
                    <div>
                      {(currentScenario.model_refs || []).map((m: AnyDict, i: number) => (
                        <Tag key={i} style={{marginBottom: 4}}>{m.label || m.id || m.profile || m.task_id}（{m.profile || m.kind}）</Tag>
                      ))}
                    </div>
                    <Typography.Text type="secondary">
                      方向：{(currentScenario.protocol?.eval_method?.directions || []).join("、") || "—"} ·
                      领域：{(currentScenario.protocol?.eval_method?.domains || []).join("、") || "—"} ·
                      协议 batch={currentScenario.protocol?.eval_method?.decoding?.batch_size ?? "—"}
                    </Typography.Text>
                  </>
                ) : <Empty description="场景列表加载中或暂无场景" image={Empty.PRESENTED_IMAGE_SIMPLE} />}
              </Space>
            </Card>
          )}

          {mode === "library" && (
            <Card size="small" title="从模型库选择比较对象" style={{maxWidth: "100%"}}>
              <Space direction="vertical" size="small" style={{width: "100%"}}>
                {models.length === 0 ? (
                  <Empty description="模型库暂无版本；可切换「固定对照场景」或在上方模型库导入" image={Empty.PRESENTED_IMAGE_SIMPLE} />
                ) : (
                  <div data-testid="indep-library-models-select">
                    <Select
                      aria-label="选择模型库比较模型"
                      mode="multiple" style={{width: "100%"}} virtual={false}
                      placeholder="选择 1 个或多个模型库版本（默认首个为基线）"
                      value={selectedModelKeys}
                      options={models.map(m => ({
                        value: modelKeyOf(m),
                        label: `${m.model_id || m.ref?.id} · rev ${m.ref?.revision ?? "—"} · ${shortHex(m.ref?.digest, 10)}`,
                      }))}
                      onChange={vals => {
                        setSelectedModelKeys(vals);
                        if (vals.length > 0) {
                          const first = modelsByKey.get(vals[0]);
                          setModelBaselineId(first?.ref?.id || first?.model_id || null);
                        } else setModelBaselineId(null);
                        invalidate();
                      }}
                    />
                  </div>
                )}
                <Checkbox
                  checked={useFixtureOnModels}
                  onChange={e => { setUseFixtureOnModels(e.target.checked); invalidate(); }}
                >对所选模型库引用使用受控样例预测（fixture_only，非真实权重推理）</Checkbox>
                {useFixtureOnModels && (
                  <div data-testid="indep-library-profile-select">
                    <Select
                      aria-label="候选受控样例 profile"
                      style={{width: "100%"}} virtual={false} value={modelFixtureProfile}
                      options={[
                        {value: "candidate_improved", label: "candidate_improved（候选提升）"},
                        {value: "bidirectional_opposite", label: "bidirectional_opposite（双向相反）"},
                        {value: "candidate_no_gain", label: "candidate_no_gain（无收益）"},
                        {value: "candidate_truncated", label: "candidate_truncated（截断）"},
                        {value: "candidate_unreviewed_semantics", label: "candidate_unreviewed_semantics（语义待审）"},
                      ]}
                      onChange={v => { setModelFixtureProfile(v); invalidate(); }}
                    />
                  </div>
                )}
                <Typography.Text type="secondary">
                  未勾选受控样例预测且无本地绑定执行器时，服务端如实返回 NOT_RUN Scorecard（全部指标 null），绝不编造模型分数。
                </Typography.Text>
              </Space>
            </Card>
          )}

          {mode === "node" && (
            <Card size="small" title="从执行计划节点选择评测对象（06B 持久化任务回执）" style={{maxWidth: "100%"}}>
              <Space direction="vertical" size="small" style={{width: "100%"}}>
                <Input
                  aria-label="节点计划运行 run_id" placeholder="计划运行 run_id（服务端校验项目归属）"
                  value={runId} onChange={e => { setRunId(e.target.value); invalidate(); }}
                />
                <Input
                  aria-label="节点 task_id 列表" placeholder="节点 task_id，多个用英文逗号分隔（首项默认基线，不重复）"
                  value={taskIdsText} onChange={e => { setTaskIdsText(e.target.value); invalidate(); }}
                />
                <Typography.Text type="secondary">
                  节点引用为 kind=node_output（run_id + task_id）；服务端读取真实任务 output 中的 predictions/score_report 或模型摘要。
                  节点输出未附语义评审标签时 semantic_status=PENDING_REVIEW，不自动采纳。
                </Typography.Text>
              </Space>
            </Card>
          )}

          {protocolSource === "saved" && (
            <Card size="small" title="选择 04C 已保存协议版本（按 protocol_digest 固定，不受后续修订漂移影响）" style={{maxWidth: "100%"}}>
              {savedProtocols.length === 0
                ? <Empty description="当前项目暂无已保存的评测协议版本" image={Empty.PRESENTED_IMAGE_SIMPLE} />
                : (
                  <div data-testid="indep-saved-protocol-select">
                    <Select
                      aria-label={INDEPENDENT_EVAL_TEXT.savedProtocolLabel}
                      style={{width: "100%"}} virtual={false}
                      value={savedProtocolDigest || undefined}
                      options={savedProtocols.map(p => ({
                        value: String(p.protocol_digest || ""),
                        label: `${p.title || p.id || "协议"} · rev ${p.revision} · ${shortHex(p.protocol_digest, 12)}`,
                      })).filter(o => o.value.length === 64)}
                      onChange={v => { setSavedProtocolDigest(v); invalidate(); }}
                    />
                  </div>
                )}
            </Card>
          )}

          {protocolSource === "digest" && (
            <Input
              aria-label="protocol_digest 手工输入" placeholder="64 位小写 hex protocol_digest"
              value={customProtocolDigest} onChange={e => { setCustomProtocolDigest(e.target.value); invalidate(); }}
            />
          )}

          <Space wrap>
            <Button
              type="primary" data-testid="indep-run-btn" loading={busy}
              disabled={!api || (mode === "scenario" && !currentScenario)}
              onClick={() => void runEvaluation()}
            >{INDEPENDENT_EVAL_TEXT.run}</Button>
            <Button
              disabled={busy || loadingMeta} loading={loadingMeta}
              onClick={() => { setReloadNonce(n => n + 1); }}
            >{INDEPENDENT_EVAL_TEXT.refresh}</Button>
            {result?.evaluation_id && typeof window !== "undefined" && (
              <Typography.Text type="secondary" style={{fontSize: 12}}>
                深链参数：<code style={wrapCodeStyle}>?eval_id={String(result.evaluation_id)}</code>（可用上方地址栏复制完整深链）
              </Typography.Text>
            )}
          </Space>

          {result && (
            <div data-testid="indep-eval-result" style={{width: "100%", maxWidth: "100%"}}>
              <Space direction="vertical" size="middle" style={{width: "100%"}}>
                {(() => {
                  const dec: AnyDict = result.decision || {};
                  const banner = decision08aBannerSpec(dec);
                  const labelFor = (md: unknown): string => {
                    if (typeof md !== "string" || !md) return "—";
                    const hit = (result.scorecards || []).find((sc: AnyDict) => sc.model_digest === md);
                    return hit ? String(hit.label || md.slice(0, 12)) : md.slice(0, 12);
                  };
                  return (
                    <Card size="small" title="选优 Decision（指标与采纳分离）" data-testid="indep-eval-decision">
                      <Space direction="vertical" size="small" style={{width: "100%"}}>
                        <Alert type={banner.alertType} showIcon message={banner.headline} />
                        <Descriptions size="small" column={1} items={[
                          {key: "o", label: "结果 outcome", children: <span data-testid="indep-outcome-value" style={{fontWeight: 600}}>{String(dec.outcome)}</span>},
                          {key: "d", label: "决策 decision", children: <span data-testid="indep-decision-value" style={{fontWeight: 600}}>{String(dec.decision)}</span>},
                          {
                            key: "c", label: "协议/分母可比",
                            children: (
                              <span data-testid="indep-comparable-value">
                                {dec.comparable === null ? "单模型无对照（null）" : dec.comparable ? "可比（comparable=true）" : "不可比（comparable=false，差异为 null）"}
                              </span>
                            ),
                          },
                          {key: "b", label: "基线模型", children: labelFor(dec.baseline_model_digest)},
                          {
                            key: "r", label: dec.decision === "RETAIN_BASELINE" ? "保留基线" : "基线/保留状态",
                            children: <span data-testid="indep-retained-label">{dec.retained_model_digest ? labelFor(dec.retained_model_digest) : (dec.decision === "RETAIN_BASELINE" ? labelFor(dec.baseline_model_digest) : "—")}</span>,
                          },
                          {
                            key: "m", label: "指标推荐模型（非采纳）",
                            children: <span data-testid="indep-recommended-label">{dec.recommended_model_digest ? labelFor(dec.recommended_model_digest) : "无（未推荐候选）"}</span>,
                          },
                          {key: "role", label: "角色 / 选优权限", children: `${String(dec.role)} · selection_permitted=${String(dec.selection_permitted)}`},
                          {key: "ad", label: "采纳与替换状态", children: "adoption=NOT_DETERMINED · auto_promote=false · model_replaced=false · human_adoption_required=true"},
                        ]} />
                        {Array.isArray(dec.batch_notes) && dec.batch_notes.length > 0 && (
                          <div data-testid="indep-batch-notes">
                            {dec.batch_notes.map((n: string, i: number) => <Alert key={i} type="warning" message={n} style={{marginBottom: 4}} />)}
                          </div>
                        )}
                        {Array.isArray(dec.rationale) && dec.rationale.length > 0 && (
                          <ul data-testid="indep-rationale-list" style={{margin: 0, paddingLeft: 20}}>
                            {dec.rationale.map((r: string, i: number) => <li key={i}>{r}</li>)}
                          </ul>
                        )}
                        {Array.isArray(dec.reasons) && dec.reasons.length > 0 && (
                          <div data-testid="indep-reason-codes">
                            <Typography.Text type="secondary">原因码：</Typography.Text>
                            <Space size={4} wrap>
                              {dec.reasons.map((r: string) => <Tag key={r}>{r}</Tag>)}
                            </Space>
                          </div>
                        )}
                        {Array.isArray(dec.candidates) && dec.candidates.length > 0 && (
                          <Table
                            size="small" rowKey="model_digest" pagination={false} scroll={{x: 720}}
                            dataSource={dec.candidates}
                            columns={[
                              {title: "候选", dataIndex: "label"},
                              {title: "outcome", dataIndex: "outcome"},
                              {title: "pair decision", dataIndex: "decision"},
                              {title: "可比", render: (_v: unknown, r: AnyDict) => (r.comparable ? "是" : "否")},
                              {title: "排序资格", render: (_v: unknown, r: AnyDict) => (r.eligible ? `可入排序 (#${r.rank ?? "—"})` : "不具备晋级资格")},
                            ]}
                          />
                        )}
                      </Space>
                    </Card>
                  );
                })()}

                <Card size="small" title="协议、严格分母与证据边界" data-testid="indep-eval-denominators">
                  <Space direction="vertical" size="small" style={{width: "100%"}}>
                    <div>
                      protocol_digest：<Typography.Text code style={wrapCodeStyle}>{String(result.protocol_digest)}</Typography.Text>
                    </div>
                    <div data-testid="indep-dataset-summary">
                      评测集角色：{result.dataset?.role || "无（预计算评分报告）"} · namespace：{result.dataset?.namespace || "—"} ·
                      行数 n={result.dataset?.row_count ?? "—"} · manifest：<code style={wrapCodeStyle}>{shortHex(result.dataset?.manifest_digest, 20)}</code>
                    </div>
                    <Table
                      size="small" rowKey="direction" pagination={false} scroll={{x: 680}}
                      dataSource={Object.entries(result.denominators || {}).map(([d, info]) => ({direction: d, ...(info as AnyDict)}))}
                      columns={[
                        {title: "方向", dataIndex: "direction", width: 90},
                        {title: "期望分母", dataIndex: "expected_n", width: 90, render: (v: unknown) => v == null ? "—" : String(v)},
                        {
                          title: "各模型有效 n / 参考", key: "pm", width: 260,
                          render: (_v: unknown, r: AnyDict) => (r.per_model || []).map((pm: AnyDict) =>
                            `${pm.label}: n=${pm.n == null ? "未运行" : pm.n}, 参考=${pm.reference_count == null ? "—" : pm.reference_count}`).join("；"),
                        },
                        {title: "分母一致", dataIndex: "consistent_n", width: 100, render: (v: boolean) => (v ? "一致" : "不一致")},
                      ]}
                    />
                    <div data-testid="indep-result-boundaries">
                      <Space size={4} wrap>
                        <Tag>fit_data_used_for_scoring=false</Tag>
                        <Tag>holdout_accessed=false</Tag>
                        <Tag>test_accessed=false</Tag>
                        <Tag>model_download=NOT_RUN</Tag>
                        <Tag>paid_api=NOT_RUN</Tag>
                        <Tag>real_gpu={String(result.boundaries?.real_gpu || "NOT_RUN")}</Tag>
                        <Tag data-testid="indep-real-comet-tag">real_comet={String(result.boundaries?.real_comet || "NOT_RUN")}</Tag>
                        <Tag>受控样例证据={String(Boolean(result.boundaries?.contains_controlled_fixture_evidence))}</Tag>
                        <Tag>真实应用质量证明=false</Tag>
                      </Space>
                    </div>
                    <Typography.Text type="secondary" style={{fontSize: 12}}>
                      {result.evaluation_id ? <span data-testid="indep-eval-run-id">evaluation_id={String(result.evaluation_id)}（{resultOrigin === "persisted" || result.persisted ? "已从持久化回执读取/已持久化" : "未持久化"}）</span> : "纯内存评测结果"}
                    </Typography.Text>
                  </Space>
                </Card>

                <Card size="small" title="独立 Scorecards（按方向与方向×领域报告 chrF++ / COMET / 语义 / 性能）" data-testid="indep-eval-scorecards">
                  {(result.scorecards || []).map((sc: AnyDict, idx: number) => (
                    <div key={sc.scorecard_digest || idx} data-testid={"indep-scorecard-" + idx} style={{marginBottom: 12}}>
                      <Card
                        size="small" style={{maxWidth: "100%"}}
                        title={<Space size={4} wrap><span>{sc.label}</span><Tag color={sc.is_baseline ? "geekblue" : "default"}>{sc.is_baseline ? "基线" : "候选/被评"}</Tag><Tag>{sc.status}</Tag></Space>}
                      >
                        <Space direction="vertical" size="small" style={{width: "100%"}}>
                          <div>
                            <Space size={4} wrap>
                              <Tag color={sc.protocol_matches_request ? "green" : "red"}>{sc.protocol_matches_request ? "协议摘要匹配" : "协议摘要不一致"}</Tag>
                              <Tag>{String(sc.evidence_provenance?.evidence_class || "—")}</Tag>
                              {sc.model_ref?.fixture_only && <Tag color="orange">fixture_only 受控样例</Tag>}
                            </Space>
                          </div>
                          <div style={{fontSize: 12}}>model_digest：<code style={wrapCodeStyle}>{String(sc.model_digest)}</code></div>
                          {sc.status !== "SCORED" && (
                            <Alert type="warning" showIcon message={`未产出有效评分（${sc.status}）：${(sc.status_reasons || []).join(", ")}；所有指标保持 null`} />
                          )}
                          <Table
                            size="small" rowKey="key" pagination={false} scroll={{x: 1050}}
                            dataSource={flattenScorecardSlices(sc)}
                            columns={scorecard08aColumns()}
                          />
                          <details open>
                            <summary>模型级分项耗时与性能（load / generate / persist / score 分开记账）</summary>
                            <Descriptions
                              size="small" column={1} style={{marginTop: 8}}
                              items={[
                                {key: "l", label: "模型加载 load_ms", children: msText(sc.performance?.load_ms)},
                                {key: "g", label: "生成耗时 generation_ms", children: msText(sc.performance?.generation_ms)},
                                {key: "p", label: "落盘/检查点 persist_ms", children: msText(sc.performance?.persist_ms)},
                                {key: "s", label: "评分耗时 score_ms", children: msText(sc.performance?.score_ms)},
                                {key: "e", label: "端到端 end_to_end_ms", children: msText(sc.performance?.end_to_end_ms)},
                                {key: "sps", label: "句/s / token/s", children: `${format08aMetric(sc.performance?.sentences_per_s, 2)} / ${format08aMetric(sc.performance?.tokens_per_s, 2)}`},
                                {key: "pk", label: "峰值显存 peak_vram_bytes", children: format08aMetric(sc.performance?.peak_vram_bytes, 0)},
                                {key: "prov", label: "计时来源 / 设备", children: `${String(sc.performance?.provenance || "—")} · ${String(sc.performance?.device || "—")}`},
                              ]}
                            />
                          </details>
                        </Space>
                      </Card>
                    </div>
                  ))}
                </Card>

                {(result.scorecards || []).some((sc: AnyDict) => sc.batch_benchmark) && (
                  <Card size="small" title="#100 batch 1/4/8、EOS、截断、重复惩罚、COMET 与关键事实核对" data-testid="indep-eval-batch-benchmark">
                    {(result.scorecards || []).map((sc: AnyDict, idx: number) => {
                      const bb = sc.batch_benchmark;
                      if (!bb) return null;
                      return (
                        <div key={sc.scorecard_digest || idx} data-testid={"indep-batch-block-" + idx} style={{marginBottom: 16}}>
                          <Card
                            size="small" title={`${sc.label} · 批量执行与配置选择`}
                            extra={<Tag color={bb.fallback_applied ? "orange" : "blue"}>{bb.selection_mode}</Tag>}
                            style={{maxWidth: "100%"}}
                          >
                            <Space direction="vertical" size="small" style={{width: "100%"}}>
                              <Alert
                                type={bb.fallback_applied ? "warning" : "info"} showIcon
                                message={bb.fallback_applied ? "批量异常已回退 batch_size=1" : "batch 1/4/8 核对完成：等价一致，未触发回退"}
                                description={`配置 batch=${bb.configured_batch_size} · 选定 batch=${bb.selected_batch_size} · 有效 batch=${bb.effective_batch_size} · 原因：${(bb.reasons || []).join(", ")}`}
                              />
                              <Table
                                size="small" rowKey="batch_size" pagination={false} scroll={{x: 1250}}
                                dataSource={bb.runs} columns={batchRun08aColumns()}
                              />
                              <div style={{fontSize: 12}}>
                                峰值显存（选定运行）：{format08aMetric(sc.performance?.peak_vram_bytes, 0)}（未在 GPU 实测为 null）·
                                重复惩罚：{bb.runs?.[0]?.performance ? String(currentScenario?.protocol?.eval_method?.decoding?.repetition_penalty ?? "见协议 controls") : "见协议 controls"} ·
                                2–5x 仅为待验证估计，speedup 仅按实测计时计算。
                              </div>
                            </Space>
                          </Card>
                        </div>
                      );
                    })}
                  </Card>
                )}
              </Space>
            </div>
          )}

          <Card size="small" title="最近持久化独立评测记录（Scorecards + Decision 回执）" data-testid="indep-eval-recent">
            {recentRuns.length === 0
              ? <Empty description="尚无持久化评测记录（运行一次后会在此出现）" image={Empty.PRESENTED_IMAGE_SIMPLE} />
              : (
                <Table
                  size="small" rowKey="evaluation_id" pagination={false} scroll={{x: 760}}
                  dataSource={recentRuns}
                  columns={[
                    {title: "时间", dataIndex: "created_at", width: 175, render: (v: string) => String(v || "").slice(0, 19)},
                    {title: "outcome / decision", key: "od", width: 230, render: (_v: unknown, r: AnyDict) => `${r.outcome} / ${r.decision}`},
                    {title: "模型", key: "ml", width: 160, render: (_v: unknown, r: AnyDict) => (r.model_labels || []).join(" vs ")},
                    {title: "协议", dataIndex: "protocol_digest", width: 120, render: (v: string) => shortHex(v, 10)},
                    {
                      title: "操作", key: "act", width: 110,
                      render: (_v: unknown, r: AnyDict) => (
                        <Button
                          size="small" disabled={busy} data-testid={"indep-open-run-" + r.evaluation_id}
                          onClick={() => void openPersisted(String(r.evaluation_id))}
                        >查看回执</Button>
                      ),
                    },
                  ]}
                />
              )}
          </Card>
        </Space>
      </Card>
    </div>
  );
}
