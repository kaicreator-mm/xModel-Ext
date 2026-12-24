import {useEffect,useState} from "react";
import {Alert,Button,Card,Checkbox,Descriptions,Progress,Space,Table,Tag,Typography} from "antd";

type Metric = {corpus:number;sentence:number;empty:number;truncated:number};
type Scores = Record<string,Record<string,Metric>>;
type Snapshot = {
  plan:{plan_id:string;profile:string;route:string;scope:string;minimum_free_gib:number;
    model_digest:string;parameters:{steps:number;rank:number;alpha:number;targets:string;
      accumulation:number;lr:number;seed:number};counts:Record<string,Record<string,number>>};
  status:{state:string;step?:number;loss?:number;role?:string;direction?:string;
    completed?:number;total?:number;error?:string;result?:{M0:Scores;M1:Scores;delta:Scores;
      training:{adapter_digest:string;supervised_tokens:number}}};
};

export function HyMTPanel({project}:{project:string}) {
  const url="/api/v1/projects/"+encodeURIComponent(project)+"/hymt";
  const [data,setData]=useState<Snapshot>();
  const [approved,setApproved]=useState("");
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  useEffect(()=>{
    let stopped=false;
    let timer:ReturnType<typeof setTimeout>;
    async function refresh(){
      try{
        const res=await fetch(url,{cache:"no-store"});
        if(stopped || res.status===404)return;
        if(!res.ok)throw Error("请检查服务端配方并重新生成计划");
        const next:Snapshot=await res.json();
        if(stopped || !next.plan?.plan_id)return;
        setData(next);
        if(["COMPLETE","FAILED","INTERRUPTED"].includes(next.status.state))return;
        timer=setTimeout(refresh,4000);
      }catch(e){if(!stopped)setError(String(e))}
    }
    void refresh();
    return ()=>{stopped=true;clearTimeout(timer)};
  },[url]);
  if(!data)return error?<Alert type="warning" message={error}/>:null;
  const {plan,status:s}=data;
  const p=plan.parameters;
  const result=s.result;
  const rows=result?Object.entries(result.delta).flatMap(([role,pair])=>
    Object.entries(pair).map(([direction,change])=>({key:role+direction,role,direction,change,
      base:result.M0[role][direction],candidate:result.M1[role][direction]}))):[];
  async function launch(){
    setBusy(true);
    setError("");
    try{
      const res=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({plan_id:plan.plan_id,approve_gpu:true})});
      if(!res.ok)throw Error("提交失败，请刷新核对计划和已有运行");
    }catch(e){setError(String(e));setBusy(false)}
  }
  return <Card title={"Hy-MT "+plan.profile+" · 中缅双向微调"} extra={<Tag>{s.state}</Tag>}>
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
      {s.state==="PLANNED"&&<Space wrap>
        <Checkbox checked={approved===plan.plan_id} onChange={e=>setApproved(e.target.checked?plan.plan_id:"")}>确认使用单卡执行此计划</Checkbox>
        <Button type="primary" loading={busy} disabled={approved!==plan.plan_id||busy} onClick={launch}>启动训练与对比</Button>
      </Space>}
      {s.step&&<Progress percent={Math.floor(100*s.step/p.steps)} format={()=>s.step+" / "+p.steps+" · loss "+s.loss?.toFixed(4)}/>}
      {s.role&&<span>{s.role} · {s.direction} · {s.completed} / {s.total}</span>}
      {(error||s.error||s.state==="INTERRUPTED")&&<Alert type="error" message={error||s.error||"进程中断，请保留本次记录并使用新 attempt"}/>}
      {result&&<>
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
      </>}
    </Space>
  </Card>;
}
