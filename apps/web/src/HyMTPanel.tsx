import {useEffect,useId,useRef,useState} from "react";
import {Alert,Button,Card,Checkbox,Descriptions,Empty,Progress,Space,Table,Tag,Typography} from "antd";
import {createHyMTLauncher,createHyMTPoller,hyMTLogHint} from "./api.ts";
import type {HyMTSnapshot} from "./api.ts";

type PollerHandle={start:()=>void;refreshNow:()=>void;stop:()=>void};
type LauncherHandle={isBusy:()=>boolean;launch:(planId:string)=>Promise<boolean>};

async function defaultFetch(input:RequestInfo|URL,init?:RequestInit):Promise<Response>{return fetch(input,init);}

export function HyMTPanel({project,fetcher,pollMs,retryDelays}:{
  project:string;fetcher?:typeof fetch;pollMs?:number;retryDelays?:readonly number[];
}) {
  const [data,setData]=useState<HyMTSnapshot>();
  const [approved,setApproved]=useState("");
  const [busy,setBusy]=useState(false);
  const [pollError,setPollError]=useState("");
  const [launchError,setLaunchError]=useState("");
  const [logHint,setLogHint]=useState<string|null>(null);
  const [failures,setFailures]=useState(0);
  const [retrying,setRetrying]=useState(true);
  const pollerRef=useRef<PollerHandle|null>(null);
  const launcherRef=useRef<LauncherHandle|null>(null);
  const reasonId=useId();
  useEffect(()=>{
    const doFetch=fetcher??defaultFetch;
    const poller=createHyMTPoller({
      fetcher:doFetch,project,pollMs,retryDelays,
      onData:next=>{
        setData(next);setPollError("");setFailures(0);setRetrying(true);
        setLogHint(next.log_hint??next.status.log_hint??null);
      },
      onError:(msg,f,serverLogHint,canRetry)=>{
        setPollError(msg);setFailures(f);setRetrying(canRetry);
        if(serverLogHint)setLogHint(serverLogHint);
      },
    });
    const launcher=createHyMTLauncher({
      fetcher:doFetch,project,
      onBusy:b=>{setBusy(b);if(!b)setApproved("");},
      onError:msg=>setLaunchError(msg),
      refresh:()=>poller.refreshNow(),
    });
    pollerRef.current=poller;
    launcherRef.current=launcher;
    poller.start();
    return ()=>{
      poller.stop();
      if(pollerRef.current===poller)pollerRef.current=null;
      if(launcherRef.current===launcher)launcherRef.current=null;
    };
  },[project,fetcher,pollMs,retryDelays]);
  const effectiveHint=hyMTLogHint(project,logHint,data?.plan.plan_id);
  const refreshBtn=<Button size="small" data-testid="hymt-refresh" aria-label="刷新 Hy-MT 状态"
    disabled={busy} onClick={()=>pollerRef.current?.refreshNow()}>刷新状态</Button>;

  if(!data)return <Card title="Hy-MT · 中缅双向微调" data-testid="hymt-panel" extra={<Tag>{retrying?"退避重试中":"等待配置/手动刷新"}</Tag>}>
    <Space direction="vertical" style={{width:"100%"}}>
      <div data-testid="hymt-empty">
        <Empty description={failures>0?
          retrying?
            "尚未获取到 Hy-MT 计划快照（服务端配方可能尚未生成、接口未启用或服务暂不可达）；下方展示服务端详情并按有限退避继续只读轮询。":
            "连续 404：未配置 Hy-MT 配方或接口未启用。只读轮询已暂停，请检查配方或服务后手动刷新；不会自动发起训练。":
          "正在加载 Hy-MT 计划快照…"}/>
      </div>
      <Space wrap>{refreshBtn}</Space>
      {pollError&&<Alert type="warning" showIcon data-testid="hymt-error" message={pollError}
        description={retrying?
          "连续失败 "+failures+" 次 · 只读 GET 自动退避重试中（不自动发起训练 POST）。"+effectiveHint:
          "连续失败 "+failures+" 次 · 只读轮询已暂停，可手动刷新（不自动发起训练 POST）。"+effectiveHint}/>}
    </Space>
  </Card>;

  const {plan,status:s}=data;
  const p=plan.parameters;
  const result=s.result;
  const rows=result?Object.entries(result.delta).flatMap(([role,pair])=>
    Object.entries(pair).map(([direction,change])=>({key:role+direction,role,direction,change,
      base:result.M0[role][direction],candidate:result.M1[role][direction]}))):[];
  const launchDisabled=busy||approved!==plan.plan_id;
  const disabledReason=busy?
    "正在提交训练启动请求，请稍候（每次启动仅提交一次 POST，绝不自动重试）":
    approved!==plan.plan_id?
      "未启用原因：请先勾选“确认使用单卡执行此计划”以确认当前计划 "+plan.plan_id.slice(0,16)+"…":
      null;
  const statusDetail=[s.detail,s.error_detail].find((v):v is string=>typeof v==="string"&&!!v.trim())??"";
  const statusMessage=s.error?(statusDetail?s.error+"："+statusDetail:s.error):
    s.state==="FAILED"?"训练或评价失败（未产生已核验对比结论）":
    s.state==="INTERRUPTED"?"进程中断，请保留本次记录并使用新 attempt":"";

  function launch(){
    if(!data||approved!==data.plan.plan_id)return;
    void launcherRef.current?.launch(data.plan.plan_id);
  }
  return <Card title={"Hy-MT "+plan.profile+" · 中缅双向微调"} data-testid="hymt-panel"
    extra={<Space wrap>{refreshBtn}<Tag><span data-testid="hymt-state">{s.state}</span></Tag></Space>}>
    <Space direction="vertical" style={{width:"100%"}}>
      <Descriptions size="small" column={2}>
        <Descriptions.Item label="训练路线">{plan.route} · 空闲显存 ≥ {plan.minimum_free_gib} GiB</Descriptions.Item>
        <Descriptions.Item label="训练范围">{plan.scope==="PILOT_ONLY"?"仅工程验证":"已准入 FIT"}</Descriptions.Item>
        <Descriptions.Item label="参数">r={p.rank} α={p.alpha} · {p.targets} · lr={p.lr}</Descriptions.Item>
        <Descriptions.Item label="更新">{p.steps} 步 · 累积 {p.accumulation} · seed={p.seed}</Descriptions.Item>
        {Object.entries(plan.counts).map(([role,n])=><Descriptions.Item key={role} label={role}>
          中译缅 {n["zh-my"]} · 缅译中 {n["my-zh"]}</Descriptions.Item>)}
      </Descriptions>
      <Typography.Text copyable={{text:plan.plan_id}}>计划 {plan.plan_id.slice(0,16)} · 底模 {plan.model_digest.slice(0,16)}</Typography.Text>
      {s.state==="PLANNED"?<Space direction="vertical" style={{width:"100%"}} size={4}>
        <Space wrap>
          <Checkbox data-testid="hymt-approve" aria-label="确认使用单卡执行此计划" aria-describedby={reasonId}
            checked={approved===plan.plan_id} disabled={busy}
            onChange={e=>setApproved(e.target.checked?plan.plan_id:"")}>确认使用单卡执行此计划</Checkbox>
          <Button type="primary" data-testid="hymt-launch" aria-label="启动训练与对比" aria-describedby={reasonId}
            loading={busy} disabled={launchDisabled} title={disabledReason??"启动训练与对比"} onClick={launch}>启动训练与对比</Button>
        </Space>
        <div id={reasonId} data-testid="hymt-launch-reason">
          <Typography.Text type="secondary">{disabledReason??"已显式确认当前计划；点击仅提交一次训练 POST，不会自动重试。"}</Typography.Text>
        </div>
      </Space>:<Typography.Text type="secondary" data-testid="hymt-launch-unavailable">
        当前状态 {s.state} 不可重复启动训练（训练启动仅在 PLANNED 状态开放，且须显式确认）。
      </Typography.Text>}
      {typeof s.step==="number"&&<Progress percent={Math.floor(100*s.step/p.steps)} format={()=>s.step+" / "+p.steps+" · loss "+s.loss?.toFixed(4)}/>}
      {s.role&&<span>{s.role} · {s.direction} · {s.completed} / {s.total}</span>}
      {pollError&&<Alert type="warning" showIcon data-testid="hymt-error" message={pollError}
        description={retrying?
          "只读 GET 将按有限退避继续自动刷新（连续失败 "+failures+" 次，不自动重试训练 POST）。"+effectiveHint:
          "连续失败 "+failures+" 次 · 只读轮询已暂停，可手动刷新（不自动重试训练 POST）。"+effectiveHint}/>}
      {launchError&&<Alert type="error" showIcon data-testid="hymt-launch-error" message={launchError}
        description={"训练启动 POST 失败（不会自动重试 POST；已重置忙碌状态并刷新只读状态）。日志线索："+effectiveHint}/>}
      {(statusMessage||s.log_hint)&&<Alert type="error" showIcon data-testid="hymt-status-error"
        message={statusMessage||"服务端返回日志/校验提示"} description={"日志线索："+hyMTLogHint(project,s.log_hint??logHint,plan.plan_id)}/>}
      {result?<>
        <Table size="small" pagination={false} dataSource={rows} scroll={{x:620}} columns={[
          {title:"数据",dataIndex:"role"},{title:"方向",dataIndex:"direction"},
          {title:"底模 chrF++",render:(_,r)=>r.base.corpus.toFixed(2)},
          {title:"微调 chrF++",render:(_,r)=>r.candidate.corpus.toFixed(2)},
          {title:"语料变化",render:(_,r)=>r.change.corpus.toFixed(2)},
          {title:"句均变化",render:(_,r)=>r.change.sentence.toFixed(2)},
          {title:"空译 / 截断",render:(_,r)=>r.candidate.empty+" / "+r.candidate.truncated}
        ]}/>
        <Typography.Text copyable={{text:result.training.adapter_digest}}>适配器 {result.training.adapter_digest.slice(0,16)} · 监督 token {result.training.supervised_tokens}</Typography.Text>
        <Alert type="info" message="自动指标仅供对比，语义待核验，未采纳或替换模型。"/>
      </>:s.state==="PLANNED"?null:<div data-testid="hymt-result-empty"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="尚无对比结果（运行未完成或评价未通过核验）"/></div>}
    </Space>
  </Card>;
}
