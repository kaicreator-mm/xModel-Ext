import {useEffect,useState} from "react";
import {Alert,Button,Card,Checkbox,Input,InputNumber,Select,Space,Table,Tag,Typography} from "antd";
import type {
  ChatView,GenerationStudioCandidateVersion,GenerationStudioOverview,GenerationStudioRunView,
  GenerationStudioTemplateDetail,GenerationStudioTemplateSummary,GenerationStudioValidateResult,ToolClient,
} from "./api.ts";
type Version={version_id:string;name:string;schema:string;summary?:{rows:number};parents:string[];tags:string[]};
type TemplateBatch={id:string;count:number};

export type GenerationFormState={
  kind:"translation"|"instruction"|"response";brief:string;direction:"zh-my"|"my-zh";
  title:string;count:number;batchSize:number;maxNewTokens:number;
  pilotEnabled:boolean;pilotCount:number;
};
export function defaultGenerationForm():GenerationFormState{
  return {kind:"translation",brief:"门诊常见问答与翻译合成候选数据",direction:"zh-my",title:"",
          count:6,batchSize:2,maxNewTokens:1024,pilotEnabled:true,pilotCount:2};
}
function clampInt(v:number,min:number,max:number):number{
  return Math.min(max,Math.max(min,Number.isFinite(v)?Math.trunc(v):min));
}
export function buildGenerationProposal(form:GenerationFormState):Record<string,unknown>{
  const kind=form.kind;
  const count=clampInt(form.count,1,80);
  const batchSize=clampInt(form.batchSize,1,8);
  const pilotCount=clampInt(form.pilotCount,1,Math.min(16,count));
  const proposal:Record<string,unknown>={
    kind,brief:form.brief.trim()||"合成 FIT 候选数据生成",count,
    batching:{batch_size:batchSize,max_new_tokens:clampInt(form.maxNewTokens,1,4096)},
    pilot:{enabled:form.pilotEnabled,count:pilotCount,batch_size:Math.min(batchSize,pilotCount),
           min_accept_rate:0.5,min_accept_count:1,include_in_candidate:false},
  };
  if(kind==="translation")proposal.direction=form.direction;
  if(form.title.trim())proposal.title=form.title.trim();
  return proposal;
}
export function shortStudioDigest(d:string|null|undefined,n=12):string{
  return typeof d==="string"&&d.length>n?d.slice(0,n):String(d??"-");
}
export function defaultGenerationRunKey(t:{template_id:string;revision:number}):string{
  return `${t.template_id}-r${t.revision}`.slice(0,128);
}
export function newGenerationRequestKey(prefix="gsexec"):string{
  const c=globalThis.crypto;
  const token=c&&typeof c.randomUUID==="function"?c.randomUUID():`${Date.now().toString(36)}-${Math.random().toString(36).slice(2,10)}`;
  return `${prefix}-${token}`.slice(0,128);
}
export function studioRunStateLabel(r:Pick<GenerationStudioRunView,"state"|"production_deferred">):string{
  switch(r.state){
    case "HOLD":return "HOLD / DISABLED（未派发 teacher，未生成）";
    case "PAUSED_AFTER_PILOT":return "试产通过 · 已暂停待批次执行（未跑完生产批次）";
    case "PILOT_FAILED":return "试产未通过 · 生产已阻断";
    case "COMPLETE":return "批次完成 · 已发布 FIT 候选（未准入）";
    case "FAILED":return "运行失败 · 未发布新候选版本";
    case "CANCELLED":return "运行已取消 · 未发布新候选版本";
    case "RUNNING":return "运行中";
    case "PENDING":return "待执行";
    default:return r.state;
  }
}
function errorText(e:unknown):string{return e instanceof Error?e.message:String(e);}

export function canPlanFromChatDraft(view:ChatView|null,sessionId:string):boolean{
  const d=view&&view.session_id===sessionId?view.draft:null;
  return !!d&&d.state==="CONFIRMED"&&(d.intent==="data"||d.intent==="generation");
}

export function candidatePublicationBadge(v:{publication_state?:string;complete?:boolean;orphaned?:boolean}):{color:"green"|"orange";label:string}{
  // Never mark a candidate green COMPLETE unless linked to a PUBLISHED journal and COMPLETE attempt.
  if(v.publication_state==="PUBLISHED"&&v.complete!==false&&v.orphaned!==true)
    return {color:"green",label:"COMPLETE 完整候选"};
  const extra=v.publication_state&&v.publication_state!=="ORPHANED"?"（"+v.publication_state+"）":"";
  return {color:"orange",label:"孤立未关联版本"+extra};
}
export function isCompletePublishedCandidate(v:{publication_state?:string;complete?:boolean;orphaned?:boolean}):boolean{
  return candidatePublicationBadge(v).color==="green";
}
export type StudioListSlices={
  overview?:GenerationStudioOverview;templates?:GenerationStudioTemplateSummary[];
  runs?:GenerationStudioRunView[];candidates?:GenerationStudioCandidateVersion[];
};
export async function settleStudioListSlices(client:Pick<ToolClient,
  "generationStudioOverview"|"generationStudioTemplates"|"generationStudioRuns"|"generationStudioCandidates">,
  project:string):Promise<{slices:StudioListSlices;errors:string[]}>{
  // Promise.allSettled isolation: one failing endpoint never rolls back healthy slices.
  const [o,t,r,c]=await Promise.allSettled([
   client.generationStudioOverview(project),client.generationStudioTemplates(project),
   client.generationStudioRuns(project),client.generationStudioCandidates(project),
  ]);
  const slices:StudioListSlices={};const errors:string[]=[];
  if(o.status==="fulfilled")slices.overview=o.value;else errors.push("overview="+errorText(o.reason));
  if(t.status==="fulfilled")slices.templates=t.value.templates;else errors.push("templates="+errorText(t.reason));
  if(r.status==="fulfilled")slices.runs=r.value.runs;else errors.push("runs="+errorText(r.reason));
  if(c.status==="fulfilled")slices.candidates=c.value.candidates;else errors.push("candidates="+errorText(c.reason));
  return {slices,errors};
}
function templateBatches(detail:GenerationStudioTemplateDetail|null):TemplateBatch[]{
  if(!detail||!Array.isArray(detail.template.batches))return [];
  return detail.template.batches.filter((b):b is Record<string,unknown>&TemplateBatch=>
    !!b&&typeof b==="object"&&typeof (b as {id?:unknown}).id==="string"&&typeof (b as {count?:unknown}).count==="number")
    .map(b=>({id:String(b.id),count:Number(b.count)}));
}

export function DatasetRegistryPanel({project,client,suggestedPath,disabled,onUse}:{project:string;client:ToolClient;suggestedPath:string;disabled:boolean;onUse:(p:string)=>void}){
 const [versions,setVersions]=useState<Version[]>([]);const [name,setName]=useState("");const [path,setPath]=useState("");const [plan,setPlan]=useState("");const [schema,setSchema]=useState("translation");const [tags,setTags]=useState("");const [parent,setParent]=useState<string|undefined>();const [left,setLeft]=useState<string|undefined>();const [right,setRight]=useState<string|undefined>();const [result,setResult]=useState<Record<string,unknown>|null>(null);const [view,setView]=useState("full");const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 const [gsSourceMode,setGsSourceMode]=useState<"form"|"chat">("form");
 const [gsForm,setGsForm]=useState<GenerationFormState>(defaultGenerationForm);
 const [chatSession,setChatSession]=useState("data-generation");const [chatViewState,setChatViewState]=useState<ChatView|null>(null);const [tplIdHint,setTplIdHint]=useState("");
 const [sourceVersionId,setSourceVersionId]=useState<string|undefined>();
 const [studioOv,setStudioOv]=useState<GenerationStudioOverview|null>(null);
 const [studioTpls,setStudioTpls]=useState<GenerationStudioTemplateSummary[]>([]);
 const [studioDetail,setStudioDetail]=useState<GenerationStudioTemplateDetail|null>(null);
 const [studioValidation,setStudioValidation]=useState<GenerationStudioValidateResult|null>(null);
 const [studioRuns,setStudioRuns]=useState<GenerationStudioRunView[]>([]);
 const [studioRun,setStudioRun]=useState<GenerationStudioRunView|null>(null);
 const [studioCands,setStudioCands]=useState<GenerationStudioCandidateVersion[]>([]);
 const [runKey,setRunKey]=useState("");const [runApproved,setRunApproved]=useState(false);
 const [targetBatchIds,setTargetBatchIds]=useState<string[]>([]);
 const [candView,setCandView]=useState<"FIT_SUPERVISION"|"FIT_PROMPTS_ONLY">("FIT_SUPERVISION");
 const locked=disabled||busy;
 async function refresh(){const r=await client.datasetRegistry(project,"");setVersions((Array.isArray(r.versions)?r.versions:[]) as Version[])}
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const opts=versions.map(v=>({label:v.name+" · "+v.schema+" · "+v.version_id.slice(0,10),value:v.version_id}));
 const labels=()=>tags.split(",").map(x=>x.trim()).filter(Boolean);

 function applyStudioSlices(slices:StudioListSlices){
  if(slices.overview!==undefined)setStudioOv(slices.overview);
  if(slices.templates!==undefined)setStudioTpls(slices.templates);
  if(slices.runs!==undefined)setStudioRuns(slices.runs);
  if(slices.candidates!==undefined)setStudioCands(slices.candidates);
 }
 async function refreshStudioLists(){
  const {slices,errors}=await settleStudioListSlices(client,project);
  applyStudioSlices(slices);
  if(errors.length)throw Error("部分 03D 列表刷新失败（其余分区已更新）："+errors.join("；"));
 }
 function applyTemplateDetail(d:GenerationStudioTemplateDetail){
  setStudioDetail(d);setStudioValidation(null);setTargetBatchIds([]);setRunApproved(false);setRunKey(defaultGenerationRunKey(d));
 }
 useEffect(()=>{
  let alive=true;
  (async()=>{
   const {slices,errors}=await settleStudioListSlices(client,project);
   if(!alive)return;
   applyStudioSlices(slices);
   if(errors.length)setError("部分 03D 初始状态加载失败（其余分区可用）："+errors.join("；"));
  })();
  return ()=>{alive=false;};
 },[project,client]);

 async function planStudio(){
  await act(async()=>{
   const common={request_key:newGenerationRequestKey("gsplan"),template_id:tplIdHint.trim()||undefined,source_version_id:sourceVersionId??null};
   const d=chatViewState?.session_id===chatSession.trim()?chatViewState.draft:null;
   if(gsSourceMode==="chat"&&(!d||d.state!=="CONFIRMED"))throw Error("Chat 草案未确认（state 必须为 CONFIRMED）；请先读取并确认草案");
   const r=gsSourceMode==="chat"
    ?await client.generationStudioPlan(project,{...common,session_id:chatSession.trim(),
      expected_draft_revision:d?.revision,expected_draft_digest:d?.digest})
    :await client.generationStudioPlan(project,{...common,proposal:buildGenerationProposal(gsForm)});
   applyTemplateDetail(r);
   await refreshStudioLists();
   setResult(r);
  });
 }
 async function executeStudio(mode:"pilot"|"batch",batchIds?:string[]){
  await act(async()=>{
   if(!studioDetail)throw Error("请先离线规划或选择 GenerationTemplate 版本");
   const r=await client.generationStudioExecute(project,{
    template_id:studioDetail.template_id,template_revision:studioDetail.revision,
    expected_template_digest:studioDetail.digest,run_key:runKey.trim(),request_key:newGenerationRequestKey("gsexec"),
    mode,approved:runApproved,allow_remote:false,source_version_id:sourceVersionId??studioDetail.source_version_id??null,
    ...(batchIds&&batchIds.length?{batch_ids:batchIds}:{}),
   });
   setStudioRun(r);
   await refreshStudioLists();
  });
 }

 const batchList=templateBatches(studioDetail);
 const localReady=studioOv?.local_teacher.configured===true;
 const pilotPlan=studioDetail?.template.pilot as {enabled?:boolean}|undefined;
 const currentChatDraft=chatViewState&&chatViewState.session_id===chatSession.trim()?chatViewState.draft:null;
 const chatConfirmed=canPlanFromChatDraft(chatViewState,chatSession.trim());

 return <Space direction="vertical" style={{width:"100%"}}>
  <Alert type="info" message="仅管理 FIT 候选版本；注册、合并、导出不代表已通过语义评价或训练准入。原始文件不会覆盖。"/>
  {error&&<Alert type="error" message={error}/>}
  <Button disabled={locked} onClick={()=>void act(refresh)}>加载 / 刷新数据版本</Button>
  <Space wrap><Input placeholder="数据集名称" value={name} maxLength={120} disabled={locked} onChange={e=>setName(e.target.value)}/><Select value={schema} disabled={locked} onChange={setSchema} options={[{label:"翻译",value:"translation"},{label:"指令问答",value:"instruction"}]}/><Input placeholder="标签，逗号分隔" value={tags} disabled={locked} onChange={e=>setTags(e.target.value)}/></Space>
  <Space.Compact block><Input placeholder="FIT JSONL 路径" value={path} disabled={locked||!!plan} onChange={e=>setPath(e.target.value)}/><Button disabled={locked||!suggestedPath||!!plan} onClick={()=>setPath(suggestedPath)}>使用当前文件</Button></Space.Compact>
  <Input placeholder="或生成计划 ID（与文件二选一）" value={plan} disabled={locked||!!path} onChange={e=>setPlan(e.target.value)}/>
  <Select allowClear placeholder="可选父版本" style={{width:"100%"}} value={parent} disabled={locked} onChange={setParent} options={opts}/>
  <Button type="primary" disabled={locked||!name.trim()||!!path.trim()===!!plan.trim()} onClick={()=>void act(async()=>{setResult(await client.datasetRegistry(project,"/register",{name:name.trim(),schema_type:schema,path:path.trim()||null,plan_id:plan.trim()||null,tags:labels(),parents:parent?[parent]:[]}));await refresh()})}>注册不可变候选版本</Button>
  <Table size="small" rowKey="version_id" pagination={{pageSize:8}} dataSource={versions} columns={[{title:"数据集",dataIndex:"name"},{title:"模式",dataIndex:"schema"},{title:"条数",render:(_,v)=>v.summary?.rows},{title:"版本",render:(_,v)=>v.version_id.slice(0,12)},{title:"操作",render:(_,v)=><Button size="small" disabled={locked} onClick={()=>void act(async()=>setResult(await client.datasetRegistry(project,"/"+v.version_id)))}>预览</Button>}]}/>
  <Space wrap><Select placeholder="左版本" style={{width:240}} value={left} disabled={locked} onChange={setLeft} options={opts}/><Select placeholder="右版本" style={{width:240}} value={right} disabled={locked} onChange={setRight} options={opts}/><Button disabled={locked||!left||!right} onClick={()=>void act(async()=>setResult(await client.datasetRegistry(project,"/diff",{left,right})))}>比较差分</Button><Button disabled={locked||!left||!right||left===right} onClick={()=>void act(async()=>{setResult(await client.datasetRegistry(project,"/merge",{left,right,tags:labels()}));await refresh()})}>合并为新版本</Button></Space>
  {result&&<><details open><summary>版本信息 / 差分与预览</summary><pre className="result-json">{JSON.stringify(result,null,2)}</pre></details>
   {typeof result.candidate_path==="string"&&<Button disabled={locked} onClick={()=>onUse(String(result.candidate_path))}>选择为 Dataset Factory 现有候选</Button>}
   {result.scope==="FIT_DATASET_VERSION"&&<Space wrap><Select value={view} disabled={locked} onChange={setView} options={[{label:"完整血缘 JSONL",value:"full"},{label:"训练候选视图",value:"training"},{label:"仅输入校准视图",value:"calibration"}]}/><Button disabled={locked} onClick={()=>void act(async()=>{const r=await client.datasetRegistry(project,"/"+String(result.version_id)+"/export?view="+view);if(typeof r.jsonl!=="string")throw Error("无效导出");const u=URL.createObjectURL(new Blob([r.jsonl],{type:"application/x-ndjson"}));const a=document.createElement("a");a.href=u;a.download=String(result.version_id).slice(0,16)+"-"+view+".jsonl";a.click();URL.revokeObjectURL(u)})}>导出</Button></Space>}
  </>}

  <Card size="small" title="03D 生成工作流 · Chat / 表单 → GenerationTemplate → FIT 候选版">
   <Space direction="vertical" style={{width:"100%"}} size="small">
    <Alert type={localReady?"success":"warning"}
      message={localReady?`本地离线 teacher 已绑定：${studioOv?.local_teacher.model_id}（付费远程仍禁止）`:"无可用本地 teacher：试产/批次执行将诚实返回 HOLD（未生成），不会自动调用 DeepSeek 等付费远程"}
      description={`远程调用策略：${studioOv?.remote.policy??"PAID_REMOTE_DISABLED_BY_DEFAULT"}（allow_remote=false）。候选版本均为 FIT typed 候选，data_admission=UNKNOWN、training_authorized=false，不自动发布 FIT 准入或训练授权。`}/>
    <Button disabled={locked} onClick={()=>void act(async()=>{await refreshStudioLists();if(studioDetail)applyTemplateDetail(await client.generationStudioTemplate(project,studioDetail.template_id,studioDetail.revision));})}>刷新 03D 模板 / 运行 / 候选状态</Button>

    <Typography.Text strong>1. 离线生成规划与 GenerationTemplate 版本（不调用 LLM、不执行生成）</Typography.Text>
    <Space wrap>
     <Select value={gsSourceMode} disabled={locked} style={{width:"100%",maxWidth:220}} onChange={v=>setGsSourceMode(v as "form"|"chat")}
       options={[{label:"表单 proposal 规划",value:"form"},{label:"数据集 Chat 草案规划",value:"chat"}]}/>
     <Input placeholder="可选模板 ID（如 clinicGen）" value={tplIdHint} maxLength={64} disabled={locked} style={{width:"100%",maxWidth:230}} onChange={e=>setTplIdHint(e.target.value)}/>
     <Select allowClear placeholder="可选去重源（application typed FIT 版本）" style={{width:"100%",minWidth:0}} value={sourceVersionId} disabled={locked} onChange={setSourceVersionId}
       options={(studioOv?.source_candidates??[]).map(s=>({label:`${s.name} · ${s.kind} · ${s.rows}条 · ${s.version_id.slice(0,10)}`,value:s.version_id}))}/>
    </Space>
    {gsSourceMode==="chat"
     ?<Space direction="vertical" style={{width:"100%"}} size="small">
       <Space wrap>
        <Input placeholder="数据集 Chat session_id（intent=data 或 generation）" value={chatSession} disabled={locked} style={{width:"100%",maxWidth:360}} onChange={e=>{setChatSession(e.target.value);setChatViewState(null);}}/>
        <Button disabled={locked||!chatSession.trim()} onClick={()=>void act(async()=>{setChatViewState(await client.generationStudioChatView(project,chatSession.trim()));})}>读取 Chat 草案确认状态</Button>
        {currentChatDraft&&<><Tag color={currentChatDraft.state==="CONFIRMED"?"green":"red"}>state={currentChatDraft.state}</Tag><Tag>intent={currentChatDraft.intent}</Tag><Tag>rev{currentChatDraft.revision}</Tag><code>{shortStudioDigest(currentChatDraft.digest)}</code></>}
       </Space>
       <Alert type={chatConfirmed?"success":"warning"}
         message={chatConfirmed?"Chat 确认前置已满足（CONFIRMED），将按当前 revision/digest 离线规划":currentChatDraft?"Chat 确认前置未满足：普通 DRAFT 会被拒绝，请先在数据集 Chat 中确认草案":"请先点击“读取 Chat 草案确认状态”核实 state=CONFIRMED 后再规划"}
         description="规划绑定确切的 expected_draft_digest 与 revision；草稿确认不等于生成执行授权，也不会自动触发试产或批次。"/>
      </Space>
     :<Space wrap>
       <Select value={gsForm.kind} disabled={locked} onChange={v=>setGsForm({...gsForm,kind:v as GenerationFormState["kind"]})} options={[{label:"翻译 translation",value:"translation"},{label:"指令问答 instruction",value:"instruction"},{label:"提示词应答 response",value:"response"}]}/>
       {gsForm.kind==="translation"&&<Select value={gsForm.direction} disabled={locked} onChange={v=>setGsForm({...gsForm,direction:v as "zh-my"|"my-zh"})} options={[{label:"中→缅 zh-my",value:"zh-my"},{label:"缅→中 my-zh",value:"my-zh"}]}/>}
       <Input placeholder="生成需求 brief" value={gsForm.brief} maxLength={512} disabled={locked} style={{width:"100%",maxWidth:360}} onChange={e=>setGsForm({...gsForm,brief:e.target.value})}/>
       <Input placeholder="可选标题" value={gsForm.title} maxLength={120} disabled={locked} style={{width:180}} onChange={e=>setGsForm({...gsForm,title:e.target.value})}/>
       <span>目标条数 <InputNumber min={1} max={80} value={gsForm.count} disabled={locked} onChange={v=>setGsForm({...gsForm,count:Number(v??1)})}/></span>
       <span>批大小 <InputNumber min={1} max={8} value={gsForm.batchSize} disabled={locked} onChange={v=>setGsForm({...gsForm,batchSize:Number(v??1)})}/></span>
       <span>max_new_tokens <InputNumber min={1} max={4096} value={gsForm.maxNewTokens} disabled={locked} onChange={v=>setGsForm({...gsForm,maxNewTokens:Number(v??1024)})}/></span>
       <Checkbox checked={gsForm.pilotEnabled} disabled={locked} onChange={e=>setGsForm({...gsForm,pilotEnabled:e.target.checked})}>启用试产门禁 pilot</Checkbox>
       {gsForm.pilotEnabled&&<span>试产条数 <InputNumber min={1} max={16} value={gsForm.pilotCount} disabled={locked} onChange={v=>setGsForm({...gsForm,pilotCount:Number(v??2)})}/></span>}
      </Space>}
    <Space wrap style={{width:"100%"}}>
     <Button type="primary" disabled={locked||(gsSourceMode==="chat"?!chatConfirmed:!gsForm.brief.trim())} onClick={()=>void planStudio()}>离线规划并保存 GenerationTemplate 版本</Button>
    </Space>
    <div style={{width:"100%",minWidth:0}}>
     <Select placeholder="选择已保存的 GenerationTemplate（最新版本列表）" style={{display:"block",width:"100%",minWidth:0,maxWidth:"100%"}} value={studioDetail?.template_id} disabled={locked} onChange={id=>void act(async()=>{applyTemplateDetail(await client.generationStudioTemplate(project,id));})}
       options={studioTpls.map(t=>({label:`${t.title} · ${t.template_id} rev${t.revision} · ${t.digest.slice(0,12)}`,value:t.template_id}))}/>
    </div>

    {studioDetail&&<Card size="small" type="inner" title={`模板身份与校验 · ${studioDetail.template_id} rev${studioDetail.revision}`}>
     <Space direction="vertical" style={{width:"100%"}} size="small">
      <div>GenerationTemplate digest：<Typography.Text code copyable>{studioDetail.template_digest}</Typography.Text></div>
      <div>DAG digest：<Typography.Text code copyable>{studioDetail.dag_digest}</Typography.Text></div>
      {typeof studioDetail.template.execution_plan_digest==="string"&&<div>执行计划 execution_plan_digest（studio 批次状态机，非 05A DAG 节点直接执行）：<Typography.Text code copyable>{studioDetail.template.execution_plan_digest}</Typography.Text></div>}
      <div>结构摘要：kind={studioDetail.summary.kind} · direction={studioDetail.summary.direction??"-"} · 计划 {studioDetail.summary.total_count} 条 · {studioDetail.summary.batch_count} 个生产批次 · 计划 teacher={studioDetail.summary.teacher.provider}/{studioDetail.summary.teacher.model}（allow_remote=false）</div>
      <div>来源：<Typography.Text code style={{wordBreak:"break-all",overflowWrap:"anywhere"}}>{JSON.stringify(studioDetail.source)}</Typography.Text></div>
      <Space wrap>
       <Tag color={studioDetail.validation.valid?"green":"red"}>{studioDetail.validation.valid?"DAG 校验通过":"DAG 校验未通过"}</Tag>
       <Button disabled={locked} onClick={()=>void act(async()=>{const v=await client.generationStudioValidate(project,studioDetail.template);setStudioValidation(v);setResult(v);})}>独立模板校验（digest 绑定）</Button>
       {studioValidation&&<Tag color={studioValidation.valid?"green":"red"}>最近校验：{studioValidation.valid?"PASS":"FAIL"} · errors={studioValidation.validation.errors} · dag={shortStudioDigest(studioValidation.dag_digest)}</Tag>}
       {studioDetail.reused_revision!==undefined&&<Tag>本次规划{studioDetail.reused_revision?"复用相同内容版本":"新增不可变版本"}</Tag>}
      </Space>
     </Space>
    </Card>}

    <Typography.Text strong>2. 明确的试产 / 批次执行入口（默认禁止付费远程；无真实本地 teacher 时后端返回 HOLD）</Typography.Text>
    <Space wrap>
     <Input placeholder="运行 run_key（试产与批次续跑共用同一 run_key）" value={runKey} maxLength={128} disabled={locked} style={{width:"100%",maxWidth:320}} onChange={e=>setRunKey(e.target.value)}/>
     <Checkbox checked={runApproved} disabled={locked} onChange={e=>setRunApproved(e.target.checked)}>显式批准本次离线候选生成（不授权付费远程、不授权训练）</Checkbox>
    </Space>
    <Space wrap>
     <Button disabled={locked||!studioDetail||!runApproved||!runKey.trim()||pilotPlan?.enabled!==true} onClick={()=>void executeStudio("pilot")}>试产（仅 pilot 门禁，不跑生产批次）</Button>
     <Button type="primary" disabled={locked||!studioDetail||!runApproved||!runKey.trim()} onClick={()=>void executeStudio("batch")}>批次执行 / 续跑受影响批次</Button>
     <Select mode="multiple" placeholder="可选：仅定向重放/修复这些批次" style={{width:"100%",minWidth:0}} value={targetBatchIds} disabled={locked} onChange={setTargetBatchIds} options={batchList.map(b=>({label:`${b.id}（${b.count}条）`,value:b.id}))}/>
     <Button disabled={locked||!studioDetail||!runApproved||!runKey.trim()||!targetBatchIds.length} onClick={()=>void executeStudio("batch",targetBatchIds)}>定向重放选中批次</Button>
    </Space>
    {studioDetail&&!pilotPlan?.enabled&&<Typography.Text type="secondary">当前模板 pilot.enabled=false，“试产”按钮不可用；可直接显式批次执行（或在表单启用 pilot 重新规划）。</Typography.Text>}

    {studioRun&&<Card size="small" type="inner" title={`运行状态 · ${studioRun.run_key} · attempt ${studioRun.attempt}`}>
     <Space direction="vertical" style={{width:"100%"}} size="small">
      <Alert type={studioRun.state==="COMPLETE"?"success":studioRun.state==="HOLD"||studioRun.state==="PAUSED_AFTER_PILOT"?"info":studioRun.state==="PILOT_FAILED"||studioRun.state==="FAILED"?"error":"warning"}
        message={`${studioRun.state} · ${studioRunStateLabel(studioRun)}`}
        description={studioRun.state==="HOLD"?`原因：${studioRun.reason_code??studioRun.hold_reason}；candidate=None、version_id=None、executed=false，未伪造成已生成。`:`studio 原始状态=${studioRun.studio_state} · executed=${String(studioRun.executed)} · replayed=${String(studioRun.replayed)} · failed_stage=${studioRun.failed_stage??"-"} · data_admission=${studioRun.data_admission} · training_authorized=${String(studioRun.training_authorized)}`}/>
      {studioRun.candidate&&<div>候选信息：state={String(studioRun.candidate.state)} · published={String(studioRun.candidate.published)} · rows={String(studioRun.candidate.rows)} / target={String(studioRun.candidate.target_rows)} · complete={String(studioRun.candidate.complete)} {studioRun.candidate.complete===true?<Tag color="green">完整候选</Tag>:<Tag color="orange">非完整结果（未发布为新候选版本）</Tag>}</div>}
      {!studioRun.candidate&&studioRun.state!=="HOLD"&&<div><Tag color="orange">无候选产物（{studioRun.state}）</Tag></div>}
      {studioRun.version_id&&<div>FIT typed 候选 version_id：<Typography.Text code copyable>{studioRun.version_id}</Typography.Text></div>}
      <div>运行绑定 template_digest=<code>{shortStudioDigest(studioRun.template_digest)}</code> · dag_digest=<code>{shortStudioDigest(studioRun.dag_digest)}</code></div>
      <Space wrap>
       {studioRun.run_id&&<Button size="small" disabled={locked} onClick={()=>void act(async()=>{setStudioRun(await client.generationStudioRun(project,String(studioRun.run_id)));await refreshStudioLists();})}>刷新该运行状态与血缘</Button>}
      </Space>
      <details><summary>同一 DAG 多次尝试与来源（attempts={studioRun.attempts.length} · batch_attempts={studioRun.batch_attempts.length}）</summary>
       <pre className="result-json">{JSON.stringify({attempts:studioRun.attempts,batch_attempts:studioRun.batch_attempts,candidates:studioRun.candidates,provenance:studioRun.provenance},null,2)}</pre>
      </details>
     </Space>
    </Card>}

    <Typography.Text strong>3. 生成运行列表与 FIT typed 候选版本</Typography.Text>
    <Table size="small" rowKey={(r:GenerationStudioRunView)=>r.run_id??r.run_key} pagination={{pageSize:5}} dataSource={studioRuns}
      columns={[
       {title:"run_key",dataIndex:"run_key"},
       {title:"状态",render:(_,r:GenerationStudioRunView)=><Tag color={r.state==="COMPLETE"?"green":r.state==="PAUSED_AFTER_PILOT"?"blue":r.state==="HOLD"?"orange":r.state==="FAILED"||r.state==="PILOT_FAILED"?"red":"default"}>{studioRunStateLabel(r)}</Tag>},
       {title:"尝试",dataIndex:"attempt"},
       {title:"操作",render:(_,r:GenerationStudioRunView)=><Button size="small" disabled={locked||!r.run_id} onClick={()=>void act(async()=>{if(r.run_id)setStudioRun(await client.generationStudioRun(project,r.run_id));})}>查看状态 / 血缘</Button>},
      ]}/>
    <Space wrap>
     <Typography.Text type="secondary">GenerationStudio 产出存储为 v2 typed FIT 候选（Parquet + DatasetRegistry 清单），在此单独列出，不自动写入上方 legacy v1 JSONL 版本表，也不改变其准入状态。</Typography.Text>
     <Select value={candView} disabled={locked} onChange={v=>setCandView(v)} options={[{label:"FIT_SUPERVISION（监督视图）",value:"FIT_SUPERVISION"},{label:"FIT_PROMPTS_ONLY（仅输入视图）",value:"FIT_PROMPTS_ONLY"}]}/>
    </Space>
    {studioCands.some(v=>!isCompletePublishedCandidate(v))&&<Alert type="warning" showIcon
      message={`存在 ${studioCands.filter(v=>!isCompletePublishedCandidate(v)).length} 个孤立未关联版本（未关联到已完成的 PUBLISHED 发布日志）`}
      description="这些物理 registry 记录按原样保留展示（未隐藏、未删除），但不标记为完整候选版本；可在对应运行查看 ORPHANED/失败详情。"/>}
    <Table size="small" rowKey="version_id" pagination={{pageSize:5}} dataSource={studioCands}
      columns={[
       {title:"候选版本名",dataIndex:"name"},
       {title:"类型",render:(_,v:GenerationStudioCandidateVersion)=>String(v.asset.kind)},
       {title:"发布关联状态",render:(_,v:GenerationStudioCandidateVersion)=>{const b=candidatePublicationBadge(v);return <Space direction="vertical" size={0}><Tag color={b.color}>{b.label}</Tag><Typography.Text type="secondary" style={{fontSize:11}}>journal={v.publication_state??"ORPHANED"} · 物理记录保留</Typography.Text></Space>;}},
       {title:"条数",render:(_,v:GenerationStudioCandidateVersion)=>String(v.asset.rows)},
       {title:"version_id",render:(_,v:GenerationStudioCandidateVersion)=>v.version_id.slice(0,12)},
       {title:"准入",render:()=>"UNKNOWN / 未授权"},
       {title:"操作",render:(_,v:GenerationStudioCandidateVersion)=><Space>
        <Button size="small" disabled={locked} onClick={()=>void act(async()=>setResult({...await client.generationStudioCandidate(project,v.version_id),attempt_refs:v.attempt_refs??[]}))}>预览候选</Button>
        <Button size="small" disabled={locked} onClick={()=>void act(async()=>{const r=await client.generationStudioCandidateExport(project,v.version_id,candView);const u=URL.createObjectURL(new Blob([r.jsonl],{type:"application/x-ndjson"}));const a=document.createElement("a");a.href=u;a.download=v.version_id.slice(0,16)+"-"+candView+".jsonl";a.click();URL.revokeObjectURL(u);setResult({scope:r.view,version_id:r.version_id,rows:r.rows.length,sha256:r.sha256,data_admission:r.data_admission,training_authorized:r.training_authorized});})}>导出 JSONL</Button>
       </Space>},
      ]}/>
   </Space>
  </Card>
 </Space>
}
