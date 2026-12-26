import {useEffect,useMemo,useState} from "react";
import {Alert,Button,Card,Empty,Input,Space,Spin,Tag,Typography} from "antd";
import {createModelDetailHttpClient,ModelDetailPanel,ModelSummaryList,modelDetailHash,parseModelDetailRoute,type ModelSummary} from "./index.ts";
import {CandidateModelsPanel} from "./CandidateModelsPanel.tsx";
import {IndependentEvaluationPanel} from "../QualityPanel.tsx";

async function post(project:string,route:string,body:unknown){
  const response=await fetch(`/api/v1/projects/${encodeURIComponent(project)}/${route}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const value=await response.json();
  if(!response.ok)throw Error(typeof value?.detail==="string"?value.detail:`HTTP ${response.status}`);
  return value;
}

export function ModelsPage({project,hashRoute,onLegacy}:{project:string;hashRoute:string;onLegacy:()=>void}){
  const client=useMemo(()=>createModelDetailHttpClient(),[]);
  const detailRoute=useMemo(()=>parseModelDetailRoute(hashRoute),[hashRoute]);
  const [items,setItems]=useState<ModelSummary[]>([]);
  const [loading,setLoading]=useState(false);
  const [error,setError]=useState<string|null>(null);
  const [source,setSource]=useState("");
  const [revision,setRevision]=useState("");
  const [preview,setPreview]=useState<Record<string,unknown>|null>(null);
  const [busy,setBusy]=useState(false);
  const [reload,setReload]=useState(0);
  const [evalOpen,setEvalOpen]=useState(false);
  useEffect(()=>{
    if(detailRoute)return;
    const abort=new AbortController();setLoading(true);setError(null);
    client.listModels!(project,{signal:abort.signal}).then(value=>{if(!abort.signal.aborted)setItems(value)})
      .catch((e:unknown)=>{if(!abort.signal.aborted)setError(e instanceof Error?e.message:"模型列表读取失败")})
      .finally(()=>{if(!abort.signal.aborted)setLoading(false)});
    return()=>abort.abort();
  },[client,project,reload,detailRoute]);
  async function previewImport(){
    if(!source.trim()||busy)return;
    setBusy(true);setError(null);setPreview(null);
    try{setPreview(await post(project,"imports/preview",{kind:"model",source:source.trim(),...(revision.trim()?{revision:revision.trim()}:{})}))}
    catch(e){setError(e instanceof Error?e.message:"模型导入预览失败")}
    finally{setBusy(false)}
  }
  async function commitImport(){
    if(!preview||busy)return;
    setBusy(true);setError(null);
    try{
      const committed=await post(project,"imports/commit",{kind:"model",preview_digest:preview.preview_digest,request_key:crypto.randomUUID()});
      setReload(n=>n+1);setPreview(null);setSource("");
      window.location.hash=modelDetailHash({projectId:project,id:committed.id,kind:"model",revision:committed.revision,digest:committed.digest});
    }catch(e){setError(e instanceof Error?e.message:"模型导入登记失败")}
    finally{setBusy(false)}
  }
  if(detailRoute)return <ModelDetailPanel projectId={project} hashRoute={hashRoute} client={client} onNavigate={href=>{window.location.hash=href}}/>;
  return <Space direction="vertical" size="middle" className="page-stack">
    <Card title="独立模型导入" extra={<Tag>preview → commit</Tag>}>
      <Alert type="info" message="支持 HF ID / HF 链接 / GitHub 线索 / 本地与已有缓存；不自动下载，不把代码仓登记为可用权重。"/>
      <Space direction="vertical" className="page-stack" style={{marginTop:12}}>
        <Input aria-label="模型来源" value={source} onChange={e=>{setSource(e.target.value);setPreview(null)}} placeholder="org/model、HF/GitHub URL 或已授权模型目录"/>
        <Input aria-label="来源 revision（可选）" value={revision} onChange={e=>{setRevision(e.target.value);setPreview(null)}} placeholder="精确 commit 或已锁定 ref"/>
        <Space wrap><Button type="primary" loading={busy} disabled={!source.trim()} onClick={previewImport}>生成导入预览</Button>
          <Button disabled={!preview||busy} loading={busy} onClick={commitImport}>校验并登记不可变版本</Button>
          <Button onClick={onLegacy}>旧版模型工具</Button></Space>
      </Space>
      {preview&&<details open style={{marginTop:12}}><summary>预览：{String(preview.state)} · usable={String(preview.usable)}</summary><pre className="result-json">{JSON.stringify(preview,null,2)}</pre></details>}
    </Card>
    {error&&<Alert type="error" showIcon message={error} action={<Button size="small" onClick={()=>setReload(n=>n+1)}>重试</Button>}/>}
    {loading?<Spin/>:items.length||preview?null:<Empty description="尚无模型版本；先导入或打开旧版模型工具"/>}
    <ModelSummaryList items={items} loading={loading} onOpen={ref=>{window.location.hash=modelDetailHash({projectId:project,id:ref.id,kind:ref.kind,revision:ref.revision,digest:ref.digest})}}/>
    <div data-testid="models-candidate-mount" style={{minWidth:0,maxWidth:"100%"}}>
      <CandidateModelsPanel
        projectId={project}
        onOpenModelRevision={ref=>{window.location.hash=modelDetailHash({projectId:ref.project_id,id:ref.id,kind:"model",revision:ref.revision,digest:ref.digest})}}
      />
    </div>
    <Card title="独立评测与选优（08A · 模型库与计划节点共用评测服务）">
      <Space direction="vertical" style={{width:"100%"}} size="small">
        <Space wrap>
          <Button type="primary" ghost data-testid="models-open-independent-eval" onClick={()=>setEvalOpen(v=>!v)}>
            {evalOpen?"收起模型库独立评测":"进入模型库独立评测（08A）"}
          </Button>
          <Typography.Link href={"?source=library#/legacy/evaluation/"+encodeURIComponent(project)}>打开可刷新深链 →</Typography.Link>
        </Space>
        {evalOpen&&<div data-testid="models-independent-eval-panel"><IndependentEvaluationPanel key={"indep-lib-"+project} project={project} initialSearch="source=library"/></div>}
      </Space>
    </Card>
    <Typography.Text type="secondary">模型结构、血缘、试用、比较、量化与导出状态分别展示；未接通操作保持禁用并说明原因。</Typography.Text>
  </Space>;
}
