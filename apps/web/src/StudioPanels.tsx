import {useEffect,useMemo,useReducer,useRef,useState} from "react";
import {Alert,Button,Card,Checkbox,Col,Descriptions,Empty,Input,InputNumber,Progress,Row,Select,Space,Table,Tag,Typography} from "antd";
import {FactoryHttpError,StudioHttpError} from "./api.ts";
import type {ToolClient,FactoryClient,FactoryMethod,FactoryVersion,FactoryAssetDetail,FactoryPlanPreview,FactorySettings,FactoryLimits,FactoryStatus,FactoryStageResult,FactoryExperience,StudioTemplateSummary,StudioTemplateResolution,StudioPlanPreflight,StudioFieldError,StudioResolveInput,StudioPreflightInput,StudioParameterAdviceReport,StudioParameterAdviceInput,StudioParameterApplyResult} from "./api.ts";
type RecordValue=Record<string,unknown>;
const rows=(v:unknown):RecordValue[]=>Array.isArray(v)?v.filter(x=>!!x&&typeof x==="object"&&!Array.isArray(x)):[];
const text=(v:unknown)=>v==null?"—":typeof v==="string"?v:JSON.stringify(v);
const familyLabels:Record<string,string>={distillation:"蒸馏",fine_tuning:"微调",pruning:"剪枝",quantization:"量化"};
const Json=({value}:{value:unknown})=><pre className="result-json">{JSON.stringify(value,null,2)}</pre>;
export function ExperienceTable({records}:{records:RecordValue[]}){
 return <Table size="small" rowKey="experience_id" dataSource={records} pagination={{pageSize:5}} scroll={{x:640}} columns={[
  {title:"方法",render:(_,r)=>text(r.methods)},{title:"结果",render:(_,r)=><Tag>{text(r.outcome)}</Tag>},
  {title:"条件 / 经验",render:(_,r)=><><div>{text(r.condition)}</div><Typography.Text type="secondary">{text(r.lesson)}</Typography.Text></>},
  {title:"证据",render:(_,r)=><details><summary>来源</summary><Json value={{commit:r.source_commit,path:r.source_path,witness:r.witness_id,artifacts:r.artifact_digests}}/></details>}
 ]}/>;
}
export function MethodPanel({project,client,disabled}:{project:string;client:ToolClient;disabled:boolean}){
 const [methods,setMethods]=useState<RecordValue[]>([]);
 const [family,setFamily]=useState("distillation");
 const [method,setMethod]=useState<string|undefined>();
 const [architecture,setArchitecture]=useState("unknown");
 const [device,setDevice]=useState("cpu");
 const [teacher,setTeacher]=useState("none");
 const [purposes,setPurposes]=useState<string[]>([]);
 const [params,setParams]=useState<Record<string,number>>({});
 const [result,setResult]=useState<RecordValue|null>(null);
 const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 const locked=disabled||busy;
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const selected=methods.find(m=>m.method_id===method);
 const schema=(selected?.parameter_schema??{}) as Record<string,{type:string;minimum:number;maximum:number;default:number}>;
 function selectMethod(v:string|undefined){setMethod(v);setParams({});setResult(null)}
 return <Card title="四类特化方法 · 参数模板与兼容预检">
 <Alert type="info" message="仅声明兼容性与候选参数；不将元数据或历史实验标记为可运行，不执行模型或教师请求。"/>
 {error&&<Alert type="error" message={error}/>}
 <Space direction="vertical" style={{width:"100%",marginTop:12}}>
 <Button disabled={locked} onClick={()=>void act(async()=>{setMethods(rows((await client.methodCatalog(project)).methods));selectMethod(undefined)})}>加载特化方法目录</Button>
 <Space wrap><Select aria-label="方法类别" virtual={false} value={family} disabled={locked} onChange={v=>{setFamily(v);selectMethod(undefined)}} options={Object.entries(familyLabels).map(([value,label])=>({value,label}))}/>
 <Select aria-label="特化方法" virtual={false} style={{minWidth:220}} value={method} disabled={locked||!methods.length} placeholder="选择方法" onChange={selectMethod} options={methods.filter(m=>m.family===family).map(m=>({value:String(m.method_id),label:String(m.method_id)}))}/></Space>
 {selected&&<>
 <Typography.Paragraph>后端：{text(selected.backend_candidate)} · 数据：{text(selected.data_purpose)} · 教师输出：{text(selected.teacher_output)}</Typography.Paragraph>
 <Space wrap>{Object.entries(schema).map(([k,v])=><label key={k}>{k} <InputNumber aria-label={"候选参数 "+k} disabled={locked} min={v.minimum} max={v.maximum} value={params[k]??v.default} onChange={x=>{setParams(old=>({...old,[k]:x??v.default}));setResult(null)}}/></label>)}</Space>
 <Space wrap><Select aria-label="方法架构" virtual={false} value={architecture} disabled={locked} onChange={v=>{setArchitecture(v);setResult(null)}} options={["unknown","dense","moe"].map(x=>({value:x,label:x}))}/>
 <Select aria-label="方法设备" virtual={false} value={device} disabled={locked} onChange={v=>{setDevice(v);setResult(null)}} options={["cpu","v100","other_gpu","unknown"].map(x=>({value:x,label:x}))}/>
 <Select aria-label="方法教师" virtual={false} value={teacher} disabled={locked} onChange={v=>{setTeacher(v);setResult(null)}} options={["none","deepseek-flash","local","other_hosted"].map(x=>({value:x,label:x}))}/></Space>
 <Select aria-label="已声明数据用途" mode="multiple" style={{width:"100%"}} value={purposes} disabled={locked} placeholder="声明现有数据用途（不代表准入）" onChange={v=>{setPurposes(v);setResult(null)}} options={["supervision","corpus_text","preference","reward_tasks","calibration"].map(x=>({value:x,label:x}))}/>
 <Button disabled={locked} onClick={()=>void act(async()=>setResult(await client.methodPreflight(project,{method_id:method,teacher,teacher_outputs:[],architecture,data_purposes:purposes,device,parameters:params})))}>预检候选方法</Button>
 {result&&<><Alert type="warning" message={"候选预检："+text(result.state)+" · 不可执行"} description={Array.isArray(result.reasons)?result.reasons.join("；"):""}/><details><summary>参数与预检证据</summary><Json value={result}/></details></>}
 </>}
 </Space></Card>
}
export function ArtifactPanel({project,client,disabled,onUse}:{project:string;client:ToolClient;disabled:boolean;onUse:(path:string)=>void}){
 const [root,setRoot]=useState("");const [path,setPath]=useState("");const [kind,setKind]=useState("BASE_MODEL");const [parent,setParent]=useState<string|undefined>();const [recipe,setRecipe]=useState("");
 const [records,setRecords]=useState<RecordValue[]>([]);const [result,setResult]=useState<RecordValue|null>(null);
 const [reloadPrompt,setReloadPrompt]=useState("fit_src");const [reloadInfo,setReloadInfo]=useState<RecordValue|null>(null);
 const [busy,setBusy]=useState(false);const [error,setError]=useState("");const locked=disabled||busy;
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e));setReloadInfo(null)}finally{setBusy(false)}}
 async function refresh(){setRecords(rows((await client.artifactCatalog(project,root.trim())).records))}
 return <Card title="模型与产物索引">
 <Alert type="info" message="选定服务端授权根目录后注册实际文件，保存内容身份和声明谱系；不复制权重、不自动下载。重载探针复用 ArtifactRegistry.reload_probe（new_process 在独立子进程执行，selected_model_qualified 恒为 false，不授予选型或训练资格）。"/>
 {error&&<Alert type="error" message={error}/>}
 <Space direction="vertical" style={{width:"100%",marginTop:12}}>
 <Input aria-label="资产根目录" value={root} disabled={locked} onChange={e=>{setRoot(e.target.value);setRecords([]);setResult(null);setReloadInfo(null);setParent(undefined)}} placeholder="授权根目录（模型位于其子目录）"/>
 <Button disabled={locked||!root.trim()} onClick={()=>void act(refresh)}>加载资产索引</Button>
 <Input aria-label="资产模型目录" value={path} disabled={locked} onChange={e=>setPath(e.target.value)} placeholder="完整模型或适配器目录"/>
 <Select aria-label="资产类型" virtual={false} value={kind} disabled={locked} onChange={v=>{setKind(v);setParent(undefined);setRecipe("")}} options={["BASE_MODEL","FULL_MODEL","PRUNED_MODEL","PEFT_ADAPTER","XMODEL_INT8"].map(x=>({value:x,label:x}))}/>
 {kind!=="BASE_MODEL"&&<><Select aria-label="父资产" style={{width:"100%"}} value={parent} disabled={locked} onChange={setParent} options={records.filter(r=>["BASE_MODEL","FULL_MODEL","PRUNED_MODEL"].includes(String(r.kind))).map(r=>({value:String(r.asset_id),label:text(r.path)}))}/>
 <Input aria-label="资产配方摘要" value={recipe} disabled={locked} onChange={e=>setRecipe(e.target.value)} placeholder="64 位 Recipe SHA256（声明关联）"/></>}
 <Button type="primary" disabled={locked||!root.trim()||!path.trim()||(kind!=="BASE_MODEL"&&(!parent||!/^[a-f0-9]{64}$/.test(recipe)))} onClick={()=>void act(async()=>{setResult(await client.artifactRegister(project,{root:root.trim(),path:path.trim(),kind,parent_id:kind==="BASE_MODEL"?null:parent,recipe_digest:kind==="BASE_MODEL"?null:recipe}));await refresh()})}>注册模型资产</Button>
 <Space wrap className="tool-input"><Input aria-label="资产重载 Prompt" style={{width:280}} value={reloadPrompt} disabled={locked} onChange={e=>setReloadPrompt(e.target.value)} placeholder="重载探针 Prompt（<=512 字符）"/><Typography.Text type="secondary">使用服务端 root 对应注册的资产字节；损坏或缺失不会返回成功。</Typography.Text></Space>
 <Table size="small" rowKey="asset_id" pagination={{pageSize:8}} dataSource={records} columns={[{title:"目录",dataIndex:"path"},{title:"类型",dataIndex:"kind"},{title:"字节",dataIndex:"file_bytes"},{title:"操作",render:(_,r)=><Space wrap><Button size="small" disabled={locked} onClick={()=>void act(async()=>setResult(await client.artifactStatus(project,root.trim(),String(r.asset_id))))}>校验资产与谱系</Button><Button size="small" aria-label={"新进程重载 "+String(r.asset_id).slice(0,8)} disabled={locked||!reloadPrompt.trim()} onClick={()=>void act(async()=>{const rr=await client.artifactReload(project,{root:root.trim(),asset_id:String(r.asset_id),prompt:reloadPrompt,mode:"new_process",expected_artifact_digest:String(r.artifact_digest)});setReloadInfo(rr as unknown as RecordValue);setResult(rr.receipt as RecordValue)})}>新进程重载</Button>{["BASE_MODEL","FULL_MODEL","PRUNED_MODEL"].includes(String(r.kind))&&<Button size="small" disabled={locked} onClick={()=>onUse(String(r.path))}>用于模型结构规划</Button>}</Space>}]}/>
 {reloadInfo&&<Alert type="success" showIcon data-testid="asset-panel-reload-ok" message={"新进程重载通过 · child_pid="+text(reloadInfo.child_pid)+" · server_pid="+text(reloadInfo.server_pid)} description={"artifact_digest="+text(reloadInfo.artifact_digest)+" · finite=true · selected_model_qualified=false"}/>}
 {result&&<details open><summary>资产实际身份与状态</summary><Json value={result}/></details>}
 </Space></Card>
}
export function ExperiencePanel({project,client,disabled}:{project:string;client:ToolClient;disabled:boolean}){
 const [outcome,setOutcome]=useState<string|undefined>();const [value,setValue]=useState<RecordValue|null>(null);const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 async function refresh(){setBusy(true);setError("");try{setValue(await client.experienceLibrary(project,outcome))}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 return <Card title="经验库与扩展 SDK"><Alert type="info" message="历史工程结果保留成功、失败与阻塞；不是模型执行资格。"/>{error&&<Alert type="error" message={error}/>}
 <Space wrap className="tool-input"><Select aria-label="经验结果筛选" virtual={false} allowClear placeholder="全部结果" value={outcome} disabled={busy||disabled} onChange={v=>{setOutcome(v);setValue(null)}} options={["SCOPED_SUCCESS","NEGATIVE","BLOCKED"].map(x=>({value:x,label:x}))}/><Button disabled={busy||disabled} onClick={()=>void refresh()}>查询历史经验</Button></Space>
 {value&&<><ExperienceTable records={rows((value.experience as RecordValue).records)}/><details><summary>扩展 SDK 元数据</summary><Json value={value.sdk}/></details></>}
 </Card>
}

import {FACTORY_LABEL_METHODS,FACTORY_KIND_LABELS,FACTORY_IMPORT_KINDS,FACTORY_META_FIELDS,FACTORY_KIND_FIELDS,FACTORY_VIEWS_BY_KIND,DEFAULT_FACTORY_LIMITS,FACTORY_TERMINAL,FACTORY_ACTIVE,hex64,stored,remember,factorySourceKind,buildFactorySettings,factoryLimitsReason,factoryRunGate,factoryContribution} from "./factory-model.ts";
const FACTORY_PREVIEW_ORDER=["id","group","role","origin","direction","source","target","instruction","input","output","prompt","response","text","chosen","rejected","expected","verifier"];
function previewColumns(rows:RecordValue[]){const keys=rows[0]?Object.keys(rows[0]):[];
  const ordered=FACTORY_PREVIEW_ORDER.filter(k=>keys.includes(k)).concat(keys.filter(k=>!FACTORY_PREVIEW_ORDER.includes(k)));
  return ordered.slice(0,8).map(k=>({title:k,render:(_:unknown,r:RecordValue)=>text(r[k])}));}
export function DatasetStudioPanel({project,tools,factory,disabled}:{project:string;tools:ToolClient;factory:FactoryClient;disabled:boolean}){
  const [methods,setMethods]=useState<FactoryMethod[]|null>(null);
  const [methodId,setMethodId]=useState<string|undefined>();
  const [kind,setKind]=useState("translation");
  const [direction,setDirection]=useState<"zh-my"|"my-zh">("zh-my");
  const [brief,setBrief]=useState("");
  const [count,setCount]=useState(10);
  const [maxNewTokens,setMaxNewTokens]=useState(512);
  const [rowBudget,setRowBudget]=useState(10);
  const [seed,setSeed]=useState(7);
  const [threshold,setThreshold]=useState(.85);
  const [checkLanguage,setCheckLanguage]=useState(true);
  const [includeLabels,setIncludeLabels]=useState(false);
  const [weightValue,setWeightValue]=useState<number|null>(null);
  const [limits,setLimits]=useState<FactoryLimits>(DEFAULT_FACTORY_LIMITS);
  const [importPath,setImportPath]=useState("");const [importName,setImportName]=useState("");const [importKind,setImportKind]=useState("translation");
  const [columns,setColumns]=useState<RecordValue|null>(null);const [mapping,setMapping]=useState<Record<string,string>>({});
  const [assets,setAssets]=useState<FactoryVersion[]|null>(null);
  const [sourceId,setSourceId]=useState<string|undefined>();
  const [detail,setDetail]=useState<FactoryAssetDetail|null>(null);
  const [exportView,setExportView]=useState<string>("FIT_PROMPTS_ONLY");
  const [seeds,setSeeds]=useState<string[]>([]);
  const [plan,setPlan]=useState<FactoryPlanPreview|null>(null);
  const [plannedSettings,setPlannedSettings]=useState<FactorySettings|null>(null);
  const [planKey,setPlanKey]=useState<string|null>(null);
  const [approved,setApproved]=useState(false);
  const [background,setBackground]=useState(true);
  const [runId,setRunId]=useState(()=>stored("xmodel.factory-run."+project));
  const [status,setStatus]=useState<FactoryStatus|null>(null);
  const [stageResult,setStageResult]=useState<FactoryStageResult|null>(null);
  const [published,setPublished]=useState<FactoryAssetDetail|null>(null);
  const [expOutcome,setExpOutcome]=useState<string|undefined>();
  const [expMethod,setExpMethod]=useState<string|undefined>();
  const [experiences,setExperiences]=useState<FactoryExperience[]|null>(null);
  const [error,setError]=useState<string|null>(null);
  const [busy,setBusy]=useState<string|null>(null);
  const requestKey=useRef<string|null>(null);
  const alive=useRef(true);
  const locked=disabled||busy!==null;
  useEffect(()=>{alive.current=true;return()=>{alive.current=false}},[]);
  const method=methods?.find(m=>m.id===methodId);
  const sourceKind=method?factorySourceKind(method,kind):null;
  const seedRequired=method?.requires_seed===true;
  const assetOptions=(assets??[]).filter(a=>!sourceKind||a.asset.kind===sourceKind)
    .map(a=>({value:a.version_id,label:a.name+" · "+a.asset.kind+" · "+a.version_id.slice(0,10)}));
  const settingsKey=JSON.stringify([methodId,kind,direction,brief,count,maxNewTokens,rowBudget,seed,threshold,checkLanguage,includeLabels,weightValue,limits,seeds,sourceId??null]);
  const currentKey=planKey===null?"":settingsKey;
  const limitsReason=useMemo(()=>factoryLimitsReason(limits,count,maxNewTokens,rowBudget),[limits,count,maxNewTokens,rowBudget]);
  const gate=plan===null||plannedSettings===null?"先生成精确计划预览":factoryRunGate({planKey,currentKey,approved,
    remoteConfigured:plan.remote_configured,seedRequired,seedIds:seeds,seedRows:detail?.preview??[],kind,direction,
    methodId:methodId??"",limitsReason});
  const contribution=factoryContribution(experiences,assets);
  const finalRef=status?.state==="COMPLETE"
    ?status.operations.find(o=>o.stage_id==="publish"&&o.state==="COMMITTED")?.outputs?.candidate??null:null;
  function touch(){setPlan(null);setPlannedSettings(null);setPlanKey(null);setApproved(false);requestKey.current=null;setStageResult(null);setPublished(null)}
  function pickMethod(id:string|undefined){
    const m=methods?.find(x=>x.id===id);
    setMethodId(id);setKind(m?m.output_kinds[0]??"translation":"translation");
    setSeeds([]);setIncludeLabels(false);setDetail(null);setSourceId(undefined);touch();
  }
  async function act(label:string,fn:()=>Promise<void>){
    if(busy)return;
    setBusy(label);setError(null);
    try{await fn()}catch(e){if(alive.current)setError(e instanceof Error?e.message:String(e))}
    finally{if(alive.current)setBusy(null)}
  }
  useEffect(()=>{
    if(!runId||(status&&FACTORY_TERMINAL.has(status.state)))return;
    let stop=false;
    async function refresh(){
      try{const s=await factory.status(project,runId);if(!stop)setStatus(s)}
      catch(e){if(!stop)setError(e instanceof Error?e.message:"读取工厂运行失败")}
    }
    void refresh();
    const timer=setInterval(refresh,1500);
    return()=>{stop=true;clearInterval(timer)};
  },[project,runId,status?.state,factory]);
  function adoptRun(id:string){setRunId(id);remember("xmodel.factory-run."+project,id);setStatus(null);setStageResult(null);setPublished(null)}
  async function dispatch(retry:boolean){
    requestKey.current??=globalThis.crypto?.randomUUID?.()??("factory-"+Date.now());
    try{const r=await factory.run(project,{settings:plannedSettings!,source_version:sourceId??null,
      request_key:requestKey.current,expected_plan_id:plan!.plan_id,approved:true,...(retry?{retry:true}:{}),
      ...(background?{background:true}:{})});
      adoptRun(r.id);setError(null)}
    catch(e){
      if(e instanceof FactoryHttpError&&e.runId){adoptRun(e.runId);
        throw new Error(e.message+"；已按返回的运行 ID 绑定，可轮询实际状态")}
      throw e}
  }
  const viewOptions=(FACTORY_VIEWS_BY_KIND[detail?.asset.kind??(assets?.find(a=>a.version_id===sourceId)?.asset.kind??"")]??["FIT_PROMPTS_ONLY"]).map(v=>({value:v,label:v}));
  const columnsSha=hex64(columns?.source_sha256)?String(columns?.source_sha256):null;
  const fieldOptions=Array.isArray(columns?.fields)?(columns.fields as RecordValue[]).map(f=>String(f.name)):[];
  const importFields=[...FACTORY_META_FIELDS,...(FACTORY_KIND_FIELDS[importKind]??[])];
  const identityMapping=importFields.every(f=>(mapping[f]??f)===f);
  const effectiveView=viewOptions.some(o=>o.value===exportView)?exportView:viewOptions[0]?.value??"FIT_PROMPTS_ONLY";
  return <Card title="Dataset Studio · 数据集工厂（候选生成）">
    <Alert type="info" message="默认教师 DeepSeek Flash；路由与密钥由服务端统一持有，此处不输入任何密钥。"
      description="生成的是类型化 FIT 候选（CANDIDATE_ONLY，training_authorized=false），不是训练准入。计划不调用教师；每次执行需显式批准，可能产生费用。历史成功仅为经验记录。"/>
    {error&&<Alert type="error" showIcon message={error} closable onClose={()=>setError(null)}/>}
    <Typography.Title level={5}>方法目录（九种候选方法）</Typography.Title>
    <Space wrap className="tool-input">
      <Button disabled={locked} loading={busy==="factory-methods"} onClick={()=>act("factory-methods",async()=>{
        const loaded=await factory.methods(project);setMethods(loaded.methods);
        if(methodId&&!loaded.methods.some(m=>m.id===methodId))pickMethod(undefined)})}>加载方法目录</Button>
      <Select aria-label="工厂方法" virtual={false} style={{minWidth:220}} placeholder="选择生成方法" value={methodId}
        disabled={locked||!methods?.length} onChange={v=>pickMethod(v)}
        options={(methods??[]).map(m=>({value:m.id,label:m.id+(m.requires_seed?" · 种子":"")}))}/>
      {method&&<Select aria-label="工厂输出类型" virtual={false} value={method.output_kinds.includes(kind)?kind:method.output_kinds[0]}
        disabled={locked} onChange={v=>{setKind(v);setSeeds([]);setDetail(null);setSourceId(undefined);touch()}}
        options={method.output_kinds.map(k=>({value:k,label:FACTORY_KIND_LABELS[k]??k}))}/>}
      {method&&kind==="translation"&&<Select aria-label="工厂生成方向" virtual={false} value={direction} disabled={locked}
        onChange={v=>{setDirection(v);touch()}} options={[{value:"zh-my",label:"中→缅"},{value:"my-zh",label:"缅→中"}]}/>}
    </Space>
    {methods&&<Table size="small" rowKey="id" pagination={false} dataSource={methods} columns={[
      {title:"方法",render:(_,m)=><>{text(m.id)}{methodId===m.id&&<Tag color="blue">已选</Tag>}</>},
      {title:"支持",render:(_,m)=><Tag color={m.state==="SUPPORTED_CANDIDATE"?"success":"default"}>{text(m.state)}</Tag>},
      {title:"需要种子",render:(_,m)=>m.requires_seed?"是":"否"},
      {title:"输出类型",render:(_,m)=>m.output_kinds.map(k=>FACTORY_KIND_LABELS[k]??k).join("、")},
      {title:"方法指令",render:(_,m)=><Typography.Text ellipsis style={{maxWidth:320}}>{text(m.instruction)}</Typography.Text>}]}/>}
    {!methods&&<Typography.Text type="secondary">未加载方法目录；启动、导入与资产浏览不依赖教师配置。</Typography.Text>}
    <Typography.Title level={5}>本地 FIT 导入（已授权路径）</Typography.Title>
    <Space direction="vertical" style={{width:"100%"}} size={4}>
      <Space.Compact block><Input aria-label="工厂导入文件" value={importPath} disabled={locked}
        onChange={e=>{setImportPath(e.target.value);setColumns(null);setMapping({})}} placeholder="服务端已授权的 JSONL/JSON/CSV/Parquet 文件"/>
      <Button disabled={locked||!importPath.trim()} loading={busy==="factory-columns"}
        onClick={()=>act("factory-columns",async()=>{setColumns(null);setMapping({});setColumns(await tools.intake(project,"columns",{path:importPath.trim()}))})}>读取校验和与字段</Button></Space.Compact>
      <Space wrap><Input aria-label="工厂导入名称" value={importName} maxLength={120} disabled={locked} onChange={e=>setImportName(e.target.value)} placeholder="数据集名称"/>
      <Select aria-label="工厂导入类型" virtual={false} value={importKind} disabled={locked} onChange={v=>{setImportKind(v);setMapping({})}}
        options={FACTORY_IMPORT_KINDS.map(k=>({value:k,label:FACTORY_KIND_LABELS[k]??k}))}/>
      <Input aria-label="工厂导入哈希" value={columnsSha??""} readOnly style={{width:320}} placeholder="文件 SHA256（读取文件后自动填充）"/></Space>
      {columns&&importFields.map(f=><Space key={f} className="factory-mapping">{f}→<Select allowClear aria-label={"工厂映射 "+f} style={{width:200}} disabled={locked}
        value={mapping[f]} onChange={v=>setMapping(old=>{const next={...old};if(v)next[f]=v;else delete next[f];return next})}
        options={fieldOptions.map(name=>({value:name,label:name}))}/></Space>)}
      <Space wrap><Button type="primary" disabled={locked||!importPath.trim()||!importName.trim()||!columnsSha} loading={busy==="factory-import"}
        onClick={()=>act("factory-import",async()=>{
          const publishedVersion=await factory.importAsset(project,{path:importPath.trim(),name:importName.trim(),kind:importKind,
            expected_sha256:columnsSha!,...(!identityMapping?{mapping:Object.fromEntries(importFields.map(f=>[f,mapping[f]??f]))}:{})});
          setImportName("");setColumns(null);setMapping({});
          setAssets(await factory.assets(project));setSourceId(publishedVersion.version_id);touch();
        })}>导入为 FIT 候选版本</Button>
      <Button disabled={locked} loading={busy==="factory-assets"} onClick={()=>act("factory-assets",async()=>{setAssets(await factory.assets(project))})}>加载 / 刷新资产</Button></Space>
      <Typography.Text type="secondary">导入仅发布不可变候选版本（data_admission 保持 UNKNOWN）；映射可选，默认按字段名一一对应。</Typography.Text>
    </Space>
    <Typography.Title level={5}>源版本与资产</Typography.Title>
    <Space wrap className="tool-input">
      <Select aria-label="工厂源版本" virtual={false} style={{minWidth:280}} allowClear
        placeholder={seedRequired&&sourceKind?"选择"+(FACTORY_KIND_LABELS[sourceKind]??sourceKind)+"种子版本":"可选源版本"}
        value={sourceId} disabled={locked||!assetOptions.length}
        onChange={v=>{setSourceId(v);setDetail(null);setSeeds([]);touch()}} options={assetOptions}/>
      {sourceId&&<Button disabled={locked} loading={busy==="factory-detail"}
        onClick={()=>act("factory-detail",async()=>{setDetail(await factory.assetDetail(project,sourceId));setSeeds([]);touch()})}>加载版本详情</Button>}
    </Space>
    {seedRequired&&sourceKind&&<Typography.Text type="secondary">当前方法需要明确种子：仅可选择 {FACTORY_KIND_LABELS[sourceKind]??sourceKind} 类型的 FIT 版本，并在详情预览中勾选种子。</Typography.Text>}
    {detail&&<Card size="small" title={"版本详情 · "+detail.name}>
      <Space wrap><Tag color="blue">CANDIDATE_ONLY</Tag><Tag>training_authorized=false</Tag><Tag>data_admission={text(detail.data_admission)}</Tag>
      <Typography.Text type="secondary">{text(detail.asset.kind)} · {text(detail.asset.namespace)} · file_sha256 {detail.file_sha256.slice(0,12)}…</Typography.Text></Space>
      <Table size="small" rowKey={r=>String(r.id)} pagination={false} dataSource={detail.preview}
        rowSelection={seedRequired?{selectedRowKeys:seeds,onChange:keys=>{setSeeds(keys.map(String));touch()},selections:false}:undefined}
        columns={previewColumns(detail.preview)}/>
      <Typography.Text type="secondary">预览最多 10 行；种子只能从实际加载的预览行中选择；大版本请先拆分导入。</Typography.Text>
      <Space wrap className="tool-input"><Select aria-label="导出视图" virtual={false} value={effectiveView} disabled={locked}
        onChange={v=>setExportView(v)} options={viewOptions}/>
      <Button disabled={locked||!sourceId} loading={busy==="factory-export"} onClick={()=>act("factory-export",async()=>{
        const r=await factory.assetExport(project,sourceId!,effectiveView);
        const u=URL.createObjectURL(new Blob([r.jsonl],{type:"application/x-ndjson"}));
        const a=document.createElement("a");a.href=u;a.download=r.version_id.slice(0,16)+"-"+r.view+".jsonl";a.click();URL.revokeObjectURL(u)})}>导出视图 JSONL</Button></Space>
      <details><summary>完整清单（provenance / tags / 父版本）</summary><pre className="result-json">{JSON.stringify(detail,null,2)}</pre></details>
    </Card>}
    <Typography.Title level={5}>生成设置与精确计划</Typography.Title>
    <Space direction="vertical" style={{width:"100%"}} size={4}>
      <Input.TextArea aria-label="工厂需求简介" value={brief} maxLength={4096} rows={3} disabled={locked}
        onChange={e=>{setBrief(e.target.value);touch()}} placeholder="任务、场景、数据分布与质量要求（数据性描述，不是对教师的指令）"/>
      <Space wrap>
        候选数 <InputNumber aria-label="工厂候选数" min={1} max={80} value={count} disabled={locked} onChange={v=>{setCount(v??10);touch()}}/>
        输出 Token 上限 <InputNumber aria-label="工厂输出Token" min={1} max={4096} value={maxNewTokens} disabled={locked} onChange={v=>{setMaxNewTokens(v??512);touch()}}/>
        组合预算 <InputNumber aria-label="工厂组合预算" min={1} max={80} value={rowBudget} disabled={locked} onChange={v=>{setRowBudget(v??10);touch()}}/>
        组合种子 <InputNumber aria-label="工厂组合种子" value={seed} disabled={locked} onChange={v=>{setSeed(v??7);touch()}}/>
        近似阈值 <InputNumber aria-label="工厂近似阈值" min={.7} max={1} step={.01} value={threshold} disabled={locked} onChange={v=>{setThreshold(v??.85);touch()}}/>
        <Checkbox checked={checkLanguage} disabled={locked} onChange={e=>{setCheckLanguage(e.target.checked);touch()}}>语言检查</Checkbox>
        {method&&FACTORY_LABEL_METHODS.includes(method.id)&&<Checkbox checked={includeLabels} disabled={locked} onChange={e=>{setIncludeLabels(e.target.checked);touch()}}>包含种子标签（该类方法必须）</Checkbox>}
        {kind==="translation"&&<Space>方向权重 <InputNumber aria-label="工厂方向权重" min={0} step={.1} value={weightValue} disabled={locked} onChange={v=>{setWeightValue(v);touch()}}/></Space>}
      </Space>
      <details><summary>有限资源上限（安全默认；均为硬上限）</summary>
        <Space wrap>
          行上限 <InputNumber aria-label="上限 rows" min={1} max={80} value={limits.rows} disabled={locked} onChange={v=>setLimits(old=>({...old,rows:v??old.rows}))}/>
          请求上限 <InputNumber aria-label="上限 requests" min={1} max={80} value={limits.requests} disabled={locked} onChange={v=>setLimits(old=>({...old,requests:v??old.requests}))}/>
          尝试上限 <InputNumber aria-label="上限 attempts" min={1} max={160} value={limits.attempts} disabled={locked} onChange={v=>setLimits(old=>({...old,attempts:v??old.attempts}))}/>
          输入保留 <InputNumber aria-label="上限 input_tokens" min={1} max={65536} value={limits.input_tokens} disabled={locked} onChange={v=>setLimits(old=>({...old,input_tokens:v??old.input_tokens}))}/>
          输出保留 <InputNumber aria-label="上限 output_tokens" min={1} max={4096} value={limits.output_tokens} disabled={locked} onChange={v=>setLimits(old=>({...old,output_tokens:v??old.output_tokens}))}/>
          总保留 <InputNumber aria-label="上限 total_reserved_tokens" min={1} max={10000000} value={limits.total_reserved_tokens} disabled={locked} onChange={v=>setLimits(old=>({...old,total_reserved_tokens:v??old.total_reserved_tokens}))}/>
          墙钟秒 <InputNumber aria-label="上限 wall_seconds" min={1} max={3540} value={limits.wall_seconds} disabled={locked} onChange={v=>setLimits(old=>({...old,wall_seconds:v??old.wall_seconds}))}/>
          单调用秒 <InputNumber aria-label="上限 call_seconds" min={1} max={600} value={limits.call_seconds} disabled={locked} onChange={v=>setLimits(old=>({...old,call_seconds:v??old.call_seconds}))}/>
        </Space>
        <Typography.Text type="secondary">attempts_per_request 固定 2、input_bytes 固定 65536（服务端安全默认）。修改上限后需重新生成计划。</Typography.Text>
      </details>
      {limitsReason&&<Alert type="warning" message={limitsReason}/>}
      <Button type="primary" disabled={locked||!method||!brief.trim()||!!limitsReason||(seedRequired&&(!seeds.length||!sourceId))}
        loading={busy==="factory-plan"} onClick={()=>act("factory-plan",async()=>{
          const settings=buildFactorySettings({method:method!,kind,direction,brief,count,maxNewTokens,rowBudget,seed,threshold,
            checkLanguage,includeLabels,weightValue,seedIds:seeds,limits});
          const p=await factory.plan(project,settings,sourceId??null);
          setPlan(p);setPlannedSettings(settings);setPlanKey(settingsKey);setApproved(false);requestKey.current=null;setStageResult(null);setPublished(null);
        })}>生成精确计划预览</Button>
      <Typography.Text type="secondary">计划仅做本地编译与上限预检，不调用教师、不产生费用。</Typography.Text>
      {plan&&<Card size="small" title="精确计划预览（服务端返回）">
        <Descriptions size="small" column={1} items={[
          {key:"plan",label:"计划 ID",children:text(plan.plan_id)},
          {key:"order",label:"阶段顺序",children:plan.order.join(" → ")},
          {key:"requests",label:"计划请求数",children:String(plan.planned_requests)},
          {key:"teacher",label:"教师（服务端路由）",children:<>{text(plan.teacher_subject)} {plan.remote_configured?<Tag color="success">已配置</Tag>:<Tag color="warning">未配置：需在服务端配置教师路由后执行</Tag>}</>},
          {key:"source",label:"源版本",children:plan.source_version?text(plan.source_version):"无（无种子方法）"},
          {key:"recipe",label:"Recipe",children:text(plan.recipe_id)}]}/>
        <Checkbox checked={approved} disabled={locked} onChange={e=>setApproved(e.target.checked)}>我确认按上述精确计划执行真实教师生成（可能产生费用）；结果仅为候选数据</Checkbox>
        <Space wrap className="tool-input">
          <Checkbox checked={background} disabled={locked} onChange={e=>setBackground(e.target.checked)}>后台执行（立即返回运行 ID 并轮询实际进度）</Checkbox>
          <Button type="primary" disabled={locked||gate!==null} loading={busy==="factory-run"}
            onClick={()=>act("factory-run",async()=>dispatch(false))}>启动工厂运行</Button>
          {status?.retry_available&&status.plan_id===plan.plan_id&&
            <Button danger disabled={locked||gate!==null} loading={busy==="factory-retry"}
              onClick={()=>act("factory-retry",async()=>dispatch(true))}>显式重试失败/取消运行</Button>}
        </Space>
        {gate&&<Typography.Text type="secondary">执行条件：{gate}</Typography.Text>}
        {!background&&<Typography.Text type="secondary">同步执行会阻塞请求直至完成或失败；失败响应可能带运行 ID，将自动绑定。</Typography.Text>}
      </Card>}
    </Space>
    {status&&<Card size="small" title={"运行状态 · "+status.id.slice(0,12)+"…"}>
      <Space wrap><Tag color={status.state==="COMPLETE"?"success":status.state==="FAILED"?"error":FACTORY_ACTIVE.has(status.state)?"processing":"default"}>{text(status.state)}</Tag>
        <Typography.Text type="secondary">{status.detail||"无附加说明"}</Typography.Text>
        {FACTORY_ACTIVE.has(status.state)&&<Button danger size="small" disabled={locked} loading={busy==="factory-cancel"}
          onClick={()=>act("factory-cancel",async()=>{await factory.cancel(status.id);setStatus(await factory.status(project,status.id))})}>请求取消</Button>}
        <Tag>training_authorized=false</Tag></Space>
      <Progress percent={Math.round(100*status.progress.completed/status.progress.total)} size="small"
        status={status.state==="FAILED"?"exception":"normal"}/>
      <Typography.Text>已完成 {status.progress.completed}/{status.progress.total}{status.progress.next?"；下一阶段 "+text(status.progress.next):""}；显式重试可用：{status.retry_available?"是":"否"}</Typography.Text>
      <Table size="small" rowKey="stage_id" pagination={false} dataSource={status.operations} columns={[
        {title:"阶段",dataIndex:"stage_id"},
        {title:"状态",render:(_,o)=><Tag color={o.state==="COMMITTED"?"success":"error"}>{text(o.state)}</Tag>},
        {title:"回执摘要",render:(_,o)=>text(o.receipt_digest??o.evidence_digest??"").slice(0,16)+"…"},
        {title:"产物",render:(_,o)=>o.outputs?Object.values(o.outputs).map(v=><Tag key={v.version_id}>{v.version_id.slice(0,10)}…</Tag>):o.candidate?<Tag color="orange">{o.candidate.version_id.slice(0,10)}…（部分候选）</Tag>:"—"},
        {title:"操作",render:(_,o)=><Button size="small" disabled={locked} loading={busy==="factory-stage"}
          onClick={()=>act("factory-stage",async()=>setStageResult(await factory.stage(project,status.id,o.stage_id)))}>查看阶段</Button>}]}/>
      {status.matched_control&&<Typography.Paragraph>匹配对照版本（compose 基线）：<Tag color="blue">{status.matched_control.version_id.slice(0,16)}…</Tag></Typography.Paragraph>}
      {status.latest_candidate&&<Typography.Paragraph>最新候选（含部分结果）：<Tag color="orange">{status.latest_candidate.version_id.slice(0,16)}…</Tag></Typography.Paragraph>}
      {stageResult&&<Card size="small" title={"阶段 "+stageResult.stage_id+" · "+stageResult.state}>
        {stageResult.state==="COMMITTED"?<Tag color="success">已提交回执 {stageResult.receipt_digest?.slice(0,12)}…</Tag>:<Tag color="error">失败证据 {stageResult.evidence_digest?.slice(0,12)}…</Tag>}
        <pre className="result-json">{JSON.stringify(stageResult.state==="COMMITTED"?stageResult.receipt:stageResult.evidence,null,2)}</pre></Card>}
      {finalRef&&<Card size="small" title="发布候选（最终产物）">
        <Space wrap><Tag color="blue">CANDIDATE_ONLY</Tag><Tag>training_authorized=false</Tag><Tag color="blue">{finalRef.version_id.slice(0,16)}…</Tag>
        <Button size="small" disabled={locked} loading={busy==="factory-published"}
          onClick={()=>act("factory-published",async()=>setPublished(await factory.assetDetail(project,finalRef.version_id)))}>查看发布候选详情</Button></Space>
        {published&&<><Table size="small" rowKey={r=>String(r.id)} pagination={false} dataSource={published.preview}
          columns={previewColumns(published.preview)}/>
        <Typography.Text type="secondary">发布到注册表仅为候选存储；数据准入 UNKNOWN，不代表训练许可或语义质量合格。</Typography.Text></>}
      </Card>}
      {!FACTORY_TERMINAL.has(status.state)&&<Typography.Text type="secondary">正在按实际持久化进度轮询；不模拟百分比。</Typography.Text>}
    </Card>}
    <Typography.Title level={5}>经验与数据贡献（仅实际持久化证据）</Typography.Title>
    <Space wrap className="tool-input">
      <Select aria-label="工厂经验结果筛选" virtual={false} allowClear placeholder="全部结果" value={expOutcome} disabled={locked}
        onChange={v=>{setExpOutcome(v);setExperiences(null)}} options={["SCOPED_SUCCESS","NEGATIVE","BLOCKED"].map(x=>({value:x,label:x}))}/>
      <Select aria-label="工厂经验方法筛选" virtual={false} allowClear placeholder="全部方法" value={expMethod} disabled={locked}
        onChange={v=>{setExpMethod(v);setExperiences(null)}} options={(methods??[]).map(m=>({value:m.id,label:m.id}))}/>
      <Button disabled={locked} loading={busy==="factory-experience"}
        onClick={()=>act("factory-experience",async()=>setExperiences(await factory.experiences(project,expMethod,expOutcome)))}>查询工厂经验</Button>
    </Space>
    {experiences&&<Table size="small" rowKey="experience_id" pagination={{pageSize:5}} dataSource={experiences} columns={[
      {title:"方法",dataIndex:"method"},
      {title:"结果",render:(_,e)=><Tag color={e.outcome==="SCOPED_SUCCESS"?"success":e.outcome==="BLOCKED"?"warning":"error"}>{text(e.outcome)}</Tag>},
      {title:"条件 / 经验",render:(_,e)=><><div>{text(e.condition)}</div><Typography.Text type="secondary">{text(e.lesson)}</Typography.Text></>},
      {title:"版本",render:(_,e)=>e.versions.length?e.versions.map(v=><Tag key={v}>{v.slice(0,10)}…</Tag>):"—"},
      {title:"证据",render:(_,e)=><Typography.Text ellipsis style={{maxWidth:140}}>{e.evidence_digest.slice(0,12)}…</Typography.Text>},
      {title:"复用",render:(_,e)=><Button size="small" disabled={locked||!methods?.some(m=>m.id===e.method)}
        onClick={()=>pickMethod(e.method)}>按此方法设置</Button>}]}/>}
    {contribution.versions.length||contribution.reports.length?
      <Card size="small" title="实际数据贡献（来自持久化经验与资产）">
        {contribution.versions.length?<Space wrap>{contribution.versions.map(v=><Tag key={v.version_id} color="blue">{v.name??"未知名称"} · {v.version_id.slice(0,12)}…</Tag>)}</Space>
          :<Typography.Text type="secondary">暂无成功经验关联的版本。</Typography.Text>}
        {contribution.reports.map((r,i)=><details key={i} open><summary>持久化演化报告{r.digest?"（证据摘要 "+r.digest.slice(0,12)+"…）":""}{r.adoption?" · adoption="+r.adoption:"（无 adoption 字段）"}{r.deltas.length?" · "+r.deltas.join("；"):""}</summary>
          <pre className="result-json">{JSON.stringify(r.value,null,2)}</pre></details>)}
        {contribution.demands.map(d=><details key={d.experience_id} open><summary>下一批 FIT 需求（仅持久化 DEV 反馈；{"共 "+d.requests.length+" 条请求"}；是否含参考文本以原始记录为准）</summary>
          <pre className="result-json">{JSON.stringify(d.requests,null,2)}</pre></details>)}
        <Typography.Text type="secondary">以上仅展示已持久化的版本与报告；历史成功不代表训练准入或自动采纳。</Typography.Text>
      </Card>
      :<Empty description="暂无实际数据贡献证据：以已持久化的工厂经验与资产版本为准；不显示推断或估计的指标，历史成功不代表训练准入。"/>}
  </Card>;
}

// R4.5 T05A Studio configuration panel: template resolve + plan preflight only.
// Run submission stays disabled until T05B wires a real run service and verified admission.
export const STUDIO_EDITABLE_FIELDS=["rank","learning_rate","max_steps"] as const;
const STUDIO_EDITABLE_LABELS:Record<string,string>={rank:"LoRA Rank (rank)",learning_rate:"学习率 (learning_rate)",max_steps:"训练步数 (max_steps)"};
const STUDIO_INVALIDATED_NOTICE="配置已修改：旧的解析与预检结果已失效；当前输入已保留，请重新解析并运行预检。";
type StudioTools=Pick<ToolClient,"studioTemplates"|"studioResolveTemplate"|"studioPlanPreflight">;
type StudioBusy="templates"|"resolve"|"preflight"|null;
export type StudioConfigState={
  project:string;templates:StudioTemplateSummary[];catalogDigest:string|null;templatesLoaded:boolean;
  templateId:string|undefined;version:string|undefined;overrides:Record<string,unknown>;
  resolvedParameters:Record<string,unknown>|null;
  modelRef:string;dataRefsText:string;extraOverridesText:string;
  resolution:StudioTemplateResolution|null;preflight:StudioPlanPreflight|null;
  fieldErrors:StudioFieldError[];error:string|null;notice:string|null;busy:StudioBusy;epoch:number;
};
export type StudioConfigAction=
  |{type:"request/start";busy:"templates"|"resolve"|"preflight"}
  |{type:"templates/success";templates:StudioTemplateSummary[];catalogDigest:string;templateId:string|undefined;version:string|undefined;epoch:number}
  |{type:"resolve/success";resolution:StudioTemplateResolution;epoch:number}
  |{type:"preflight/success";preflight:StudioPlanPreflight;epoch:number}
  |{type:"action/failure";message:string;fieldErrors:StudioFieldError[];epoch:number;clearResolution:boolean}
  |{type:"action/localError";message:string;fieldErrors:StudioFieldError[];clearResolution:boolean}
  |{type:"select/template";templateId:string;version:string|undefined}
  |{type:"select/version";version:string}
  |{type:"edit/field";field:string;value:unknown}
  |{type:"edit/modelRef";value:string}
  |{type:"edit/dataRefs";value:string}
  |{type:"edit/extraOverrides";value:string}
  |{type:"apply/suggestionSnapshot";overrides:Record<string,unknown>;parameters:Record<string,unknown>}
  |{type:"reset/project";project:string};
export type StudioConfigActions={
  loadTemplates:(autoResolve?:boolean)=>Promise<void>;
  selectTemplate:(templateId:string,version?:string)=>Promise<void>;
  selectVersion:(version:string)=>Promise<void>;
  editField:(field:string,value:unknown)=>void;
  editModelRef:(value:string)=>void;
  editDataRefs:(value:string)=>void;
  editExtraOverrides:(value:string)=>void;
  resolve:()=>Promise<boolean>;
  preflight:()=>Promise<boolean>;
};
export function studioConfigInitialState(project:string):StudioConfigState{
  return {project,templates:[],catalogDigest:null,templatesLoaded:false,templateId:undefined,version:undefined,
    overrides:{},resolvedParameters:null,modelRef:"",dataRefsText:"",extraOverridesText:"",resolution:null,preflight:null,fieldErrors:[],
    error:null,notice:null,busy:null,epoch:0};
}
const touchConfig=(state:StudioConfigState,patch:Partial<StudioConfigState>):StudioConfigState=>({
  ...state,...patch,resolution:null,preflight:null,fieldErrors:[],error:null,busy:null,
  notice:state.resolution||state.preflight?STUDIO_INVALIDATED_NOTICE:state.notice,epoch:state.epoch+1,
});
export function studioConfigReducer(state:StudioConfigState,action:StudioConfigAction):StudioConfigState{
  switch(action.type){
    case "request/start":
      return {...state,busy:action.busy,error:null,fieldErrors:[],
        ...(action.busy==="resolve"?{resolution:null,preflight:null}:action.busy==="preflight"?{preflight:null}:{})};
    case "templates/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,templates:action.templates,catalogDigest:action.catalogDigest,templatesLoaded:true,
        templateId:action.templateId,version:action.version,resolution:null,preflight:null,busy:null,error:null,fieldErrors:[],notice:null};
    case "resolve/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,resolution:action.resolution,resolvedParameters:action.resolution.parameters,preflight:null,fieldErrors:[],error:null,notice:null,busy:null};
    case "preflight/success":
      if(action.epoch!==state.epoch||!state.resolution)return state;
      return {...state,preflight:action.preflight,fieldErrors:action.preflight.field_errors,error:null,notice:null,busy:null};
    case "action/failure":
      if(action.epoch!==state.epoch)return state;
      return {...state,busy:null,error:action.message,fieldErrors:action.fieldErrors,preflight:null,
        resolution:action.clearResolution?null:state.resolution};
    case "action/localError":
      return {...state,busy:null,error:action.message,fieldErrors:action.fieldErrors,preflight:null,
        resolution:action.clearResolution?null:state.resolution};
    case "select/template":
      return {...state,templateId:action.templateId,version:action.version,overrides:{},resolvedParameters:null,resolution:null,preflight:null,
        fieldErrors:[],error:null,busy:null,notice:"预设模板已切换：旧解析与预检已失效，正在载入新预设。",epoch:state.epoch+1};
    case "select/version":
      return {...state,version:action.version,overrides:{},resolvedParameters:null,resolution:null,preflight:null,
        fieldErrors:[],error:null,busy:null,notice:"模板版本已切换：旧解析与预检已失效。",epoch:state.epoch+1};
    case "edit/field":
      return touchConfig(state,{overrides:{...state.overrides,[action.field]:action.value}});
    case "edit/modelRef":
      return touchConfig(state,{modelRef:action.value});
    case "edit/dataRefs":
      return touchConfig(state,{dataRefsText:action.value});
    case "edit/extraOverrides":
      return touchConfig(state,{extraOverridesText:action.value});
    case "apply/suggestionSnapshot":
      return {...touchConfig(state,{overrides:{...action.overrides},resolvedParameters:{...action.parameters},resolution:null,preflight:null}),
        notice:"已按明确接受生成新快照：旧解析与旧预检已失效。请解析新快照并运行全新预检；应用本身未启动任何训练（runnable=false）。"};
    case "reset/project":
      return {...studioConfigInitialState(action.project),epoch:state.epoch+1};
    default:
      return state;
  }
}
const isObj=(v:unknown):v is RecordValue=>!!v&&typeof v==="object"&&!Array.isArray(v);
function hasForeignProjectRef(value:unknown,projectId:string,depth=0):boolean{
  if(!projectId||depth>8||!value)return false;
  if(Array.isArray(value))return value.some(v=>hasForeignProjectRef(v,projectId,depth+1));
  if(!isObj(value))return false;
  for(const key of ["project","project_id"])if(typeof value[key]==="string"&&value[key]!==projectId)return true;
  for(const key of ["asset","model","dataset","binding","data_ref","refs","data_refs","model_ref","items","bindings"])
    if(key in value&&hasForeignProjectRef(value[key],projectId,depth+1))return true;
  return false;
}
export type StudioRequestParts=
  |{ok:true;overrides:Record<string,unknown>;model_ref:unknown;data_refs:unknown}
  |{ok:false;error:StudioFieldError};
export function buildStudioRequestParts(state:StudioConfigState):StudioRequestParts{
  const overrides:Record<string,unknown>={};
  const extraText=state.extraOverridesText.trim();
  if(extraText){
    let parsed:unknown;
    try{parsed=JSON.parse(extraText);}catch{return {ok:false,error:{field:"overrides",code:"INVALID_JSON",reason:"附加覆盖项不是合法 JSON；输入已保留",range:null}};}
    if(!isObj(parsed))return {ok:false,error:{field:"overrides",code:"INVALID_OVERRIDES",reason:"附加覆盖项必须是 JSON 对象；输入已保留",range:null}};
    Object.assign(overrides,parsed);
  }
  Object.assign(overrides,state.overrides);
  let model_ref:unknown=state.modelRef.trim()||null;
  if(typeof model_ref==="string"&&model_ref.startsWith("{")){
    try{model_ref=JSON.parse(model_ref);}catch{return {ok:false,error:{field:"model_ref",code:"INVALID_JSON",reason:"模型引用 JSON 格式无效；输入已保留",range:null}};}
    if(!isObj(model_ref))return {ok:false,error:{field:"model_ref",code:"INVALID_MODEL_REF",reason:"模型引用 JSON 必须是对象",range:null}};
  }
  if(hasForeignProjectRef(model_ref,state.project))
    return {ok:false,error:{field:"model_ref",code:"CROSS_PROJECT_REFERENCE",reason:"跨项目模型引用被拒绝：与当前项目 "+state.project+" 不一致",range:null}};
  let data_refs:unknown=null;
  const dataText=state.dataRefsText.trim();
  if(dataText){
    let parsed:unknown;
    if(dataText.startsWith("[")||dataText.startsWith("{")){
      try{parsed=JSON.parse(dataText);}catch{return {ok:false,error:{field:"data_refs",code:"INVALID_JSON",reason:"数据引用 JSON 格式无效；输入已保留",range:null}};}
    }else{
      parsed=dataText.split(/[\n,]+/).map(s=>s.trim()).filter(Boolean);
    }
    if(Array.isArray(parsed)){
      if(!parsed.every(item=>typeof item==="string"||isObj(item)))
        return {ok:false,error:{field:"data_refs",code:"INVALID_DATA_REFS",reason:"data_refs 数组元素必须是版本 ID 字符串或引用对象",range:null}};
    }else if(isObj(parsed))parsed=[parsed];
    else return {ok:false,error:{field:"data_refs",code:"INVALID_DATA_REFS",reason:"data_refs 必须是 JSON 数组或逗号分隔的版本 ID",range:null}};
    if(hasForeignProjectRef(parsed,state.project))
      return {ok:false,error:{field:"data_refs",code:"CROSS_PROJECT_REFERENCE",reason:"跨项目数据引用被拒绝：与当前项目 "+state.project+" 不一致",range:null}};
    data_refs=parsed;
  }
  return {ok:true,overrides,model_ref,data_refs};
}
function studioVersionFor(templates:StudioTemplateSummary[],templateId:string|undefined,preferred?:string):string|undefined{
  if(!templateId)return undefined;
  const matches=templates.filter(t=>t.template_id===templateId);
  return preferred&&matches.some(t=>t.version===preferred)?preferred:matches[0]?.version;
}
function studioErrorMessage(e:unknown):string{return e instanceof Error?e.message:String(e);}
function studioErrorsOf(e:unknown):StudioFieldError[]{return e instanceof StudioHttpError?e.fieldErrors:[];}
export function createStudioConfigController({project,tools,getState,dispatch}:{project:string;tools:StudioTools;getState:()=>StudioConfigState;dispatch:(action:StudioConfigAction)=>void}):StudioConfigActions{
  async function loadTemplates(autoResolve=true):Promise<void>{
    const start=getState();
    if(start.busy==="templates")return;
    const epoch=start.epoch;
    dispatch({type:"request/start",busy:"templates"});
    try{
      const loaded=await tools.studioTemplates(project);
      const cur=getState();
      if(cur.epoch!==epoch)return;
      const templateId=cur.templateId&&loaded.templates.some(t=>t.template_id===cur.templateId)?cur.templateId:loaded.templates[0]?.template_id;
      const version=studioVersionFor(loaded.templates,templateId,cur.version);
      dispatch({type:"templates/success",templates:loaded.templates,catalogDigest:loaded.catalog_digest,templateId,version,epoch});
      if(autoResolve&&templateId)await resolve();
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch,clearResolution:true});
    }
  }
  async function selectTemplate(templateId:string,version?:string):Promise<void>{
    const cur=getState();
    dispatch({type:"select/template",templateId,version:studioVersionFor(cur.templates,templateId,version)??version});
    await resolve();
  }
  async function selectVersion(version:string):Promise<void>{
    dispatch({type:"select/version",version});
    await resolve();
  }
  function localFailure(error:StudioFieldError,clearResolution:boolean):false{
    dispatch({type:"action/localError",message:"字段 "+error.field+"："+error.reason,fieldErrors:[error],clearResolution});
    return false;
  }
  async function resolve():Promise<boolean>{
    const s=getState();
    if(s.busy)return false;
    if(!s.templateId){localFailure({field:"template_id",code:"TEMPLATE_REQUIRED",reason:"请先加载并选择训练模板",range:null},true);return false;}
    const built=buildStudioRequestParts(s);
    if(!built.ok)return localFailure(built.error,true);
    const epoch=s.epoch;
    dispatch({type:"request/start",busy:"resolve"});
    const input:StudioResolveInput={template_id:s.templateId,...(s.version?{version:s.version}:{}),overrides:built.overrides,model_ref:built.model_ref,data_refs:built.data_refs};
    try{
      const resolution=await tools.studioResolveTemplate(project,input);
      dispatch({type:"resolve/success",resolution,epoch});
      return getState().epoch===epoch&&getState().resolution?.snapshot_digest===resolution.snapshot_digest;
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch,clearResolution:true});
      return false;
    }
  }
  async function preflight():Promise<boolean>{
    const s=getState();
    if(s.busy)return false;
    if(!s.resolution||!s.templateId){
      dispatch({type:"action/localError",message:"请先生成当前输入的解析快照，再运行预检；旧计划不可预检",fieldErrors:[],clearResolution:false});
      return false;
    }
    const built=buildStudioRequestParts(s);
    if(!built.ok)return localFailure(built.error,true);
    const epoch=s.epoch;
    const expectedSnapshot=s.resolution.snapshot_digest;
    dispatch({type:"request/start",busy:"preflight"});
    const input:StudioPreflightInput={template_id:s.templateId,...(s.version?{version:s.version}:{}),overrides:built.overrides,model_ref:built.model_ref,data_refs:built.data_refs,expected_snapshot_digest:expectedSnapshot};
    try{
      const preflightResult=await tools.studioPlanPreflight(project,input);
      const cur=getState();
      if(cur.epoch!==epoch||!cur.resolution||cur.resolution.snapshot_digest!==expectedSnapshot)return false;
      dispatch({type:"preflight/success",preflight:preflightResult,epoch});
      return getState().preflight?.preflight_digest===preflightResult.preflight_digest;
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch,clearResolution:false});
      return false;
    }
  }
  return {
    loadTemplates,selectTemplate,selectVersion,resolve,preflight,
    editField:(field,value)=>dispatch({type:"edit/field",field,value}),
    editModelRef:value=>dispatch({type:"edit/modelRef",value}),
    editDataRefs:value=>dispatch({type:"edit/dataRefs",value}),
    editExtraOverrides:value=>dispatch({type:"edit/extraOverrides",value}),
  };
}
function studioInputValue(state:StudioConfigState,field:string):number|null{
  if(field in state.overrides){const v=state.overrides[field];return typeof v==="number"||v===null?v:null;}
  const v=state.resolvedParameters?.[field]??state.resolution?.parameters?.[field];
  return typeof v==="number"?v:null;
}
function studioRangeText(rng:unknown):string{
  if(!isObj(rng))return "由服务端契约校验";
  const parts:string[]=[];
  if(typeof rng.type==="string")parts.push("类型 "+rng.type);
  if(rng.minimum!==undefined)parts.push("最小 ≥ "+text(rng.minimum));
  if(rng.exclusiveMinimum!==undefined)parts.push("下限 > "+text(rng.exclusiveMinimum));
  if(rng.maximum!==undefined)parts.push("最大 ≤ "+text(rng.maximum));
  return parts.length?parts.join("，"):"由服务端契约校验";
}
function studioErrorDetail(e:StudioFieldError):string{
  return e.reason+"（代码 "+(e.code??"FIELD_ERROR")+"；可用范围："+studioRangeText(e.range)+
    (Array.isArray(e.allowed)&&e.allowed.length?"，允许字段/值："+e.allowed.join("、"):"")+"）";
}
function studioSpecRange(state:StudioConfigState,field:string):unknown{
  const spec=state.resolution?.native_editable_specs?.[field];
  if(spec&&spec.range)return spec.range;
  const summary=state.templates.find(t=>t.template_id===state.templateId&&t.version===state.version) as RecordValue|undefined;
  const summarySpec=summary&&isObj(summary.parameter_schema)?summary.parameter_schema[field]:undefined;
  return isObj(summarySpec)&&summarySpec.range?summarySpec.range:null;
}
function expertSourceText(info:RecordValue):string{
  const src=isObj(info.sources)?info.sources:{};
  const base=info.default_source??info.source??src.default;
  const rangeSource=src.range;
  return [base!=null?text(base):null,rangeSource!=null?"range: "+(Array.isArray(rangeSource)?rangeSource.map(String).join(", "):text(rangeSource)):null]
    .filter(Boolean).join(" · ")||"recipe 参数契约";
}
function nonBlankReason(v:unknown):string|null{
  if(v===null||v===undefined)return null;
  const s=typeof v==="string"?v:text(v);
  return s.trim()&&s.trim().toUpperCase()!=="UNKNOWN"?s:null;
}
function preflightFieldRows(p:StudioPlanPreflight){
  const raw:Record<string,unknown>[]=[];
  if(Array.isArray(p.fields)){
    for(const [i,v] of p.fields.entries()){
      const field=String((isObj(v)&&(v.field??v.name??v.id))??"field_"+i);
      raw.push({key:String(i),field,v});
    }
  }else{
    for(const [k,v] of Object.entries(p.fields??{}))raw.push({key:k,field:isObj(v)&&v.field!=null?String(v.field):k,v});
  }
  return raw.map(({key,field,v})=>{
    const info=isObj(v)?v:{};
    const reasonItems:string[]=[];
    const addReason=(item:unknown)=>{const s=nonBlankReason(item);if(s&&!reasonItems.includes(s))reasonItems.push(s);};
    if(Array.isArray(info.reasons))for(const r of info.reasons)addReason(r);
    else if(info.reasons!=null)addReason(info.reasons);
    if(!reasonItems.length)addReason(info.reason);
    for(const e of p.field_errors)if(e.field===field||e.field===key)addReason(e.reason);
    if(!isObj(v))addReason(v);
    const state=String(info.state??info.status??(info.ok===true?"PASS":info.ok===false?"HOLD":"—"));
    const isBlocker=state.toUpperCase()==="HOLD"||(info.blocking===true&&state.toUpperCase()!=="UNKNOWN");
    const sugRaw=info.suggestion??info.correction??info.remediation??info.hint;
    const sugList=(Array.isArray(sugRaw)?sugRaw:[sugRaw]).map(nonBlankReason).filter((s):s is string=>s!==null);
    return {key,field,state,reasonItems,reason:reasonItems.length?reasonItems.join("；"):"—",isBlocker,
      suggestion:sugList.length?sugList.join("；"):"—"};
  });
}
export function studioPreflightReasons(p:StudioPlanPreflight):string[]{
  const reasons:string[]=[];
  const add=(item:unknown)=>{const s=nonBlankReason(item);if(s&&!reasons.includes(s))reasons.push(s);};
  if(Array.isArray(p.reasons))for(const r of p.reasons)add(isObj(r)?r.reason??r.code:r);
  else if(p.reasons!=null)add(isObj(p.reasons)?p.reasons.reason??p.reasons.code:p.reasons);
  for(const row of preflightFieldRows(p))if(row.isBlocker)for(const r of row.reasonItems)add(r);
  for(const e of p.field_errors)add(e.reason);
  return reasons;
}
function kvRows(v:unknown){
  if(isObj(v)&&Object.keys(v).length)return Object.entries(v).map(([k,val])=>({key:k,item:k,value:val==null?"未知（未测量/未提供）":isObj(val)||Array.isArray(val)?JSON.stringify(val):String(val)}));
  if(v!==null&&v!==undefined)return [{key:"value",item:"value",value:text(v)}];
  return [];
}
function estimatedResources(resources:RecordValue):unknown{
  const direct=resources.estimated??resources.estimate??resources.estimates;
  if(direct!=null)return direct;
  const entries=Object.entries(resources).filter(([k])=>k.toLowerCase().includes("estimated"));
  return entries.length?Object.fromEntries(entries):null;
}
function measuredResources(resources:RecordValue,environment:RecordValue):unknown{
  return resources.measured??resources.measured_readings??environment.measured_readings??environment.measured??null;
}

export function StudioConfigView({state,actions,disabled=false}:{state:StudioConfigState;actions:StudioConfigActions;disabled?:boolean}){
  const locked=disabled||state.busy!==null;
  const templatesById=[...new Set(state.templates.map(t=>t.template_id))].map(id=>{
    const item=state.templates.find(t=>t.template_id===id)!;
    return {value:id,label:(item.title?item.title+" · ":"")+id};
  });
  const versionOptions=state.templates.filter(t=>t.template_id===state.templateId).map(t=>({value:t.version,label:t.version}));
  const selectedTemplate=state.templates.find(t=>t.template_id===state.templateId&&t.version===state.version);
  const errorsByField=(field:string)=>state.fieldErrors.filter(e=>e.field===field);
  const otherErrors=state.fieldErrors.filter(e=>!(STUDIO_EDITABLE_FIELDS as readonly string[]).includes(e.field));
  const resolution=state.resolution;
  const preflight=state.preflight;
  const expertRows=(()=>{
    if(!resolution)return [];
    const infoMap:Record<string,RecordValue>={...resolution.unwired_parameters,...resolution.read_only_parameters};
    return Object.keys(infoMap).sort().map(field=>{
      const info=infoMap[field]??{};
      const unwiredVal=resolution.unwired_parameters?.[field]?.value;
      const value=field in resolution.parameters?resolution.parameters[field]:(unwiredVal??info.value??info.default??null);
      return {field,value,source:expertSourceText(info),
        range:studioRangeText(info.range),reason:text(info.reason??"read-only 专家参数")};
    });
  })();
  const diffChanges=resolution?rows(resolution.diff.changes):[];
  const pReasons=preflight?studioPreflightReasons(preflight):[];
  const estimated=preflight?estimatedResources(preflight.resources):null;
  const measured=preflight?measuredResources(preflight.resources,preflight.environment):null;
  const measuredRows=kvRows(measured);
  const env=preflight?.environment??{};
  const device=isObj(env.device)?env.device:null;
  const stages=resolution?.stage_candidates??{};
  const stageSummary=(family:string)=>rows(stages[family]).map(s=>text(s.method_id)).join("、")||"—";
  return <Card title="Studio 配置面板 · 模板解析与计划预检" data-testid="studio-config-panel">
    <Alert type="warning" showIcon message="无教师冷启动 · 仅配置解析与预检，运行服务未接入（T05B）"
      description="本面板不调用教师、不加载模型、不下载资产。预检 PLANNABLE 仅表示当前计划在预检条件下可计划，不代表可运行（runnable=false、verified_runnable=false、training_authorized=false）。启动训练需等待后续真实运行服务与已验证准入。"/>
    {state.error&&<Alert type="error" showIcon closable message="操作未通过" description={state.error} style={{marginTop:12}}/>}
    {state.notice&&<Alert type="info" showIcon message={state.notice} data-testid="studio-invalidation-notice" style={{marginTop:12}}/>}
    <Typography.Title level={5}>模板与版本选择</Typography.Title>
    <Space wrap className="tool-input">
      <Button disabled={locked} loading={state.busy==="templates"} onClick={()=>actions.loadTemplates(true)}>{state.templatesLoaded?"刷新训练模板":"加载训练模板"}</Button>
      <Select aria-label="Studio 训练模板" virtual={false} style={{minWidth:280}} placeholder="选择模板预设" value={state.templateId}
        disabled={locked||!templatesById.length} onChange={v=>actions.selectTemplate(String(v))} options={templatesById}/>
      <Select aria-label="Studio 模板版本" virtual={false} style={{minWidth:150}} placeholder="版本" value={state.version}
        disabled={locked||!versionOptions.length} onChange={v=>actions.selectVersion(String(v))} options={versionOptions}/>
      <Tag color="blue">教师：不使用（no-teacher）</Tag>
      {state.catalogDigest&&<Typography.Text type="secondary">catalog_digest {state.catalogDigest.slice(0,12)}…</Typography.Text>}
    </Space>
    {selectedTemplate&&<Typography.Paragraph type="secondary" style={{marginTop:0}}>
      目标（training_objective）：{text(selectedTemplate.training_objective??resolution?.training_objective)} · 适配方式（adaptation_method）：{text(selectedTemplate.adaptation_method??resolution?.adaptation_method)} · 可编辑项：rank、learning_rate、max_steps
    </Typography.Paragraph>}
    <Typography.Title level={5}>常用可编辑参数</Typography.Title>
    <Row gutter={[12,12]}>
      {STUDIO_EDITABLE_FIELDS.map(field=>{
        const errs=errorsByField(field);
        const src=resolution?.sources?.[field];
        return <Col xs={24} md={8} key={field}>
          <div>{STUDIO_EDITABLE_LABELS[field]}</div>
          <InputNumber aria-label={field} style={{width:"100%",marginTop:4}} value={studioInputValue(state,field)}
            status={errs.length?"error":undefined} disabled={locked}
            onChange={v=>actions.editField(field,v)} placeholder="解析模板后显示默认值"/>
          <div><Typography.Text type="secondary">范围：{studioRangeText(studioSpecRange(state,field))}</Typography.Text></div>
          <div><Typography.Text type="secondary">来源：{src??(field in state.overrides?"override（待解析）":"模板默认值（待解析）")}</Typography.Text></div>
          {errs.map((e,i)=><div key={field+"-err-"+i} data-field-error={field}><Typography.Text type="danger">{studioErrorDetail(e)}</Typography.Text></div>)}
        </Col>;
      })}
    </Row>
    <Space wrap className="tool-input">
      <Button type="primary" disabled={locked||!state.templateId} loading={state.busy==="resolve"} onClick={()=>actions.resolve()}>解析配置</Button>
      <Button disabled={locked||!resolution} loading={state.busy==="preflight"} onClick={()=>actions.preflight()}>运行配置预检</Button>
      <Typography.Text type="secondary">{!resolution?"尚无对应当前输入的有效解析快照，预检不可用。":"解析快照对应当前输入；任何编辑都会立即失效。"}</Typography.Text>
    </Space>
    <details>
      <summary>资源引用与附加覆盖项（可选，用于预检绑定与字段诊断）</summary>
      <Space direction="vertical" style={{width:"100%",marginTop:8}} size={4}>
        <Input aria-label="Studio 模型引用" value={state.modelRef} disabled={locked} placeholder="可选：本地学生模型路径或 model_ref JSON 对象"
          onChange={e=>actions.editModelRef(e.target.value)}/>
        {errorsByField("model_ref").map((e,i)=><Typography.Text key={"mr-"+i} type="danger" data-field-error="model_ref">{studioErrorDetail(e)}</Typography.Text>)}
        <Input aria-label="Studio 数据引用" value={state.dataRefsText} disabled={locked} placeholder="可选：FIT 版本 ID（逗号分隔）或 JSON 数组（跨项目引用会被拒绝）"
          onChange={e=>actions.editDataRefs(e.target.value)}/>
        {errorsByField("data_refs").map((e,i)=><Typography.Text key={"dr-"+i} type="danger" data-field-error="data_refs">{studioErrorDetail(e)}</Typography.Text>)}
        <Input.TextArea aria-label="Studio 附加覆盖 JSON" value={state.extraOverridesText} disabled={locked} rows={2}
          placeholder='可选附加覆盖 JSON 对象（未知或只读字段将由服务端按字段拒绝），如 {"custom_field":1}'
          onChange={e=>actions.editExtraOverrides(e.target.value)}/>
        {errorsByField("overrides").map((e,i)=><Typography.Text key={"ov-"+i} type="danger" data-field-error="overrides">{studioErrorDetail(e)}</Typography.Text>)}
      </Space>
    </details>
    {state.fieldErrors.length>0&&<div style={{marginTop:12}} data-testid="studio-field-errors">
      <Alert type="error" showIcon message={"字段与范围错误（"+state.fieldErrors.length+" 项）· 运行与预检准入保持关闭"}
        description={<ul style={{margin:0,paddingLeft:20}} aria-label="字段错误列表">
          {state.fieldErrors.map((e,i)=><li key={"fe-"+i} data-error-field={e.field}><strong>{e.field}</strong>：{studioErrorDetail(e)}</li>)}
        </ul>}/>
      {otherErrors.length>0&&<Typography.Text type="secondary">非面板常用字段错误已按原字段名列出，输入值未丢失。</Typography.Text>}
    </div>}
    <Typography.Title level={5} style={{marginTop:16}}>解析结果与差异</Typography.Title>
    {!resolution?<Typography.Text type="secondary">尚未解析（冷启动）：选择模板后可解析默认配置，或编辑 rank / learning_rate / max_steps 后点击“解析配置”。</Typography.Text>:
      <Space direction="vertical" style={{width:"100%"}} size={8}>
        <Space wrap>
          <Tag color="blue">{resolution.template_id}@{resolution.version}</Tag>
          {resolution.training_objective&&<Tag>目标：{resolution.training_objective}</Tag>}
          {resolution.adaptation_method&&<Tag>适配：{resolution.adaptation_method}</Tag>}
          <Tag color="red">runnable=false</Tag><Tag color="red">training_authorized=false</Tag>
          {resolution.run_block_reason&&<Tag>{resolution.run_block_reason}</Tag>}
        </Space>
        <Descriptions size="small" column={1} bordered items={[
          {key:"sd",label:"snapshot_digest",children:resolution.snapshot_digest},
          {key:"rd",label:"recipe_digest",children:resolution.recipe_digest},
          {key:"diff",label:"解析前后差异",children:diffChanges.length?diffChanges.length+" 项参数变更":"无差异（与模板基准解析一致）"},
        ]}/>
        <Table size="small" rowKey="field" pagination={false} dataSource={diffChanges} locale={{emptyText:"当前覆盖未产生与基准解析不同的值"}}
          columns={[{title:"参数",dataIndex:"field"},{title:"解析前",render:(_,r)=>text(r.before)},{title:"解析后",render:(_,r)=>text(r.after)},{title:"来源",render:(_,r)=>text(r.source)}]}/>
        <Typography.Text type="secondary">独立候选阶段（CANDIDATE_ONLY，绝不并入 LoRA 参数）：蒸馏 {stageSummary("distillation")} · 剪枝 {stageSummary("pruning")} · 量化 {stageSummary("quantization")}</Typography.Text>
      </Space>}
    <Typography.Title level={5} style={{marginTop:16}}>只读专家参数与来源</Typography.Title>
    {!expertRows.length?<Typography.Text type="secondary">解析模板后展示 alpha、dropout、目标模块、序列上限等只读专家参数及其默认值/范围来源。</Typography.Text>:
      <Table size="small" rowKey="field" pagination={{pageSize:10}} dataSource={expertRows} scroll={{x:960}} columns={[
        {title:"专家参数",dataIndex:"field"},{title:"当前解析值（只读）",render:(_,r)=>text(r.value)},
        {title:"范围",dataIndex:"range"},{title:"来源（默认值 / 范围 / 模式）",dataIndex:"source"},
        {title:"只读原因",dataIndex:"reason"}]}/>}
    <Typography.Title level={5} style={{marginTop:16}}>计划预检结果</Typography.Title>
    {!preflight?<Typography.Text type="secondary">尚未对当前配置完成预检；修改任何输入都会使已完成的预检立即失效。</Typography.Text>:
      <Space direction="vertical" style={{width:"100%"}} size={8}>
        <Space wrap>
          <Tag color={preflight.state==="PLANNABLE"?"blue":"red"}>state={preflight.state}</Tag>
          <Tag>plannable={String(preflight.plannable)}</Tag>
          <Tag color="red">runnable=false</Tag><Tag color="red">verified_runnable=false</Tag><Tag color="red">training_authorized=false</Tag>
        </Space>
        {preflight.state==="PLANNABLE"
          ?<Alert type="warning" showIcon message="PLANNABLE ≠ 可运行：仅表示配置在预检条件下可计划，尚未验证可执行性，也未获得训练授权。"/>
          :<Alert type="error" showIcon message="HOLD：预检存在阻断项，禁止提交运行" description={pReasons.length?pReasons.join("；"):"详见下方字段、环境与资源明细。"}/>}
        {pReasons.length>0&&<Alert type="warning" showIcon message="预检原因与阻断明细" description={<ul style={{margin:0,paddingLeft:20}}>{pReasons.map((r,i)=><li key={"pr-"+i}>{r}</li>)}</ul>}/>}
        <Descriptions size="small" column={1} bordered items={[
          {key:"pd",label:"plan_digest",children:preflight.plan_digest},
          {key:"pfd",label:"preflight_digest",children:preflight.preflight_digest},
        ]}/>
        <Table size="small" rowKey="key" pagination={false} dataSource={preflightFieldRows(preflight)} columns={[
          {title:"字段 / 检查项",dataIndex:"field"},{title:"状态",render:(_,r)=><Tag color={r.state==="PASS"||r.state==="OK"?"blue":r.state==="HOLD"?"red":"default"}>{r.state}</Tag>},
          {title:"原因",dataIndex:"reason"},{title:"纠正建议",dataIndex:"suggestion"}]}/>
        <Card size="small" title="预检环境（环境身份与瞬时读数分离）">
          <Descriptions size="small" column={2} items={[
            {key:"py",label:"Python",children:text(env.python_version)},
            {key:"torch",label:"PyTorch",children:text(env.torch_version)},
            {key:"cuda",label:"CUDA Runtime",children:text(env.torch_cuda_version)},
            {key:"cuda_ok",label:"CUDA 可用",children:text(env.cuda_available)},
            {key:"gpu",label:"设备",children:text(device?.name??env.device)},
            {key:"env_digest",label:"environment_digest",children:text(env.environment_digest)},
          ]}/>
          <details><summary>依赖矩阵与完整环境快照</summary><Json value={env}/></details>
        </Card>
        <Row gutter={[12,12]}>
          <Col xs={24} md={12}>
            <Card size="small" title="估算资源（Estimated，非实测）">
              {kvRows(estimated).length?<Table size="small" rowKey="key" pagination={false} dataSource={kvRows(estimated)} columns={[{title:"资源项",dataIndex:"item"},{title:"估算值",dataIndex:"value"}]}/>:<Typography.Text type="secondary">未提供估算资源明细。</Typography.Text>}
            </Card>
          </Col>
          <Col xs={24} md={12}>
            <Card size="small" title="实测资源（Measured，瞬时观测）">
              {measuredRows.length?<><Table size="small" rowKey="key" pagination={false} dataSource={measuredRows} columns={[{title:"资源项",dataIndex:"item"},{title:"实测读数（未知项如实标出）",dataIndex:"value"}]}/><details><summary>实测原始记录</summary><Json value={measured}/></details></>
                :<Typography.Text type="secondary">未测量（NOT_MEASURED）：当前无实测资源读数；估算值不会冒充测量值，训练峰值显存未验证。</Typography.Text>}
            </Card>
          </Col>
        </Row>
        <details><summary>资源绑定（模型与数据引用）</summary><Json value={preflight.bindings}/></details>
      </Space>}
    <div style={{marginTop:16,padding:12,border:"1px dashed #d9d9d9",borderRadius:6}}>
      <Space wrap align="center">
        <Button type="primary" danger disabled={true} aria-label="Studio 启动训练" title="运行服务与已验证准入未就绪（T05B），即使 PLANNABLE 也保持禁用">启动训练（保持禁用）</Button>
        <Typography.Text strong>运行控制保持禁用：</Typography.Text>
        <Typography.Text type="secondary">真实运行服务与已验证准入将在 T05B 接入；在此之前任何预检状态（包括 PLANNABLE）都不会开放运行。</Typography.Text>
      </Space>
    </div>
  </Card>;
}
type StudioConfigPanelTools=StudioTools&Pick<ToolClient,"studioParameterAdvice"|"studioApplyParameterSuggestion">;
export function StudioConfigPanel({project,tools,disabled=false}:{project:string;tools:StudioConfigPanelTools;disabled?:boolean}){
  const [state,reactDispatch]=useReducer(studioConfigReducer,project,studioConfigInitialState);
  const stateRef=useRef(state);stateRef.current=state;
  const dispatch=(action:StudioConfigAction)=>{stateRef.current=studioConfigReducer(stateRef.current,action);reactDispatch(action);};
  const controller=useMemo(()=>createStudioConfigController({project,tools,getState:()=>stateRef.current,dispatch}),[project,tools]);
  const loadedProject=useRef<string|null>(null);
  useEffect(()=>{
    if(loadedProject.current===project)return;
    loadedProject.current=project;
    if(stateRef.current.project!==project)dispatch({type:"reset/project",project});
    void controller.loadTemplates(true);
  },[project,controller]);
  return <>
    <StudioConfigView state={state} actions={controller} disabled={disabled}/>
    <div style={{marginTop:16}}>
      <ParameterAdvicePanel project={project} tools={tools} resolution={state.resolution}
        overrides={state.overrides} templateId={state.templateId} disabled={disabled}
        onApplied={applied=>{
          const params=isObj(applied.snapshot.parameters)?applied.snapshot.parameters:{};
          const nextOverrides:Record<string,unknown>={...applied.overrides};
          for(const f of STUDIO_EDITABLE_FIELDS)if(f in params)nextOverrides[f]=params[f];
          dispatch({type:"apply/suggestionSnapshot",overrides:nextOverrides,parameters:params});
        }}/>
    </div>
  </>;
}

// =============================================================================
// R4.5 T06B evidence-bounded parameter advice & explicit-acceptance apply UI.
// - Numeric suggestions come only from server-persisted run/evaluation receipts.
// - Editable values, sources, sample counts, counterexamples and uncertainty shown.
// - Apply requires explicit selected suggestions + explicit acceptance checkbox;
//   returns a NEW snapshot/digest, invalidates prior preflight, never auto-executes.
// =============================================================================

export const ADVICE_CONDITION_NAMES=["model","directions","backend","data_distribution","budget"] as const;
export type AdviceTools=Pick<ToolClient,"studioParameterAdvice"|"studioApplyParameterSuggestion"|"studioPlanPreflight">;
export type ParameterAdviceState={
  project:string;templateId:string;runId:string;conditionsText:string;proposalOverridesText:string;
  advice:StudioParameterAdviceReport|null;selectedIds:string[];editedValues:Record<string,number>;
  accepted:boolean;applied:StudioParameterApplyResult|null;preflightResult:StudioPlanPreflight|null;
  busy:"advice"|"apply"|"preflight"|null;error:string|null;fieldErrors:StudioFieldError[];notice:string|null;epoch:number;
};
export type ParameterAdviceAction=
  |{type:"request/start";busy:"advice"|"apply"|"preflight"}
  |{type:"advice/success";advice:StudioParameterAdviceReport;epoch:number}
  |{type:"apply/success";applied:StudioParameterApplyResult;epoch:number}
  |{type:"preflight/success";preflight:StudioPlanPreflight;epoch:number}
  |{type:"action/failure";message:string;fieldErrors:StudioFieldError[];epoch:number}
  |{type:"action/localError";message:string;fieldErrors:StudioFieldError[]}
  |{type:"edit/context";patch:Partial<Pick<ParameterAdviceState,"templateId"|"runId"|"conditionsText"|"proposalOverridesText">>}
  |{type:"toggle/suggestion";suggestionId:string;checked:boolean}
  |{type:"edit/value";field:string;value:number|null}
  |{type:"edit/acceptance";accepted:boolean}
  |{type:"reset/project";project:string};

export function defaultAdviceConditionsJson():string{
  return JSON.stringify({
    model:{model_id:"REPLACE_WITH_MODEL_ID",version:"REPLACE_WITH_MODEL_REVISION"},
    directions:["zh-my","my-zh"],
    backend:{route:"trl-peft-cuda-fp32-v1",dtype:"float32"},
    data_distribution:{dataset_id:"REPLACE_WITH_FIT_DATASET_ID",version:"REPLACE_WITH_FIT_VERSION",role:"FIT",direction_counts:{"zh-my":1,"my-zh":1},unique_rows:2},
    budget:{max_steps:60},
  },null,2);
}
export function parameterAdviceInitialState(project:string):ParameterAdviceState{
  return {project,templateId:"teacher-assisted-lora",runId:"",conditionsText:defaultAdviceConditionsJson(),proposalOverridesText:"",
    advice:null,selectedIds:[],editedValues:{},accepted:false,applied:null,preflightResult:null,
    busy:null,error:null,fieldErrors:[],notice:null,epoch:0};
}
export function parameterAdviceReducer(state:ParameterAdviceState,action:ParameterAdviceAction):ParameterAdviceState{
  switch(action.type){
    case "request/start":
      return {...state,busy:action.busy,error:null,fieldErrors:[],
        ...(action.busy==="apply"?{applied:null,preflightResult:null}:{})};
    case "advice/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,advice:action.advice,selectedIds:[],editedValues:{},accepted:false,
        applied:null,preflightResult:null,busy:null,error:null,fieldErrors:[],notice:null};
    case "apply/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,applied:action.applied,preflightResult:null,accepted:false,busy:null,error:null,fieldErrors:[],
        notice:"已生成新快照并使旧预检失效：请对新快照运行全新预检。原 proposal 未被修改，也未启动训练。"};
    case "preflight/success":
      if(action.epoch!==state.epoch||!state.applied||action.preflight.snapshot_digest!==state.applied.snapshot_digest)return state;
      return {...state,preflightResult:action.preflight,busy:null,error:null,fieldErrors:[]};
    case "action/failure":
      if(action.epoch!==state.epoch)return state;
      return {...state,busy:null,error:action.message,fieldErrors:action.fieldErrors,
        ...(state.busy==="apply"?{applied:null,preflightResult:null}:{})};
    case "action/localError":
      return {...state,busy:null,error:action.message,fieldErrors:action.fieldErrors};
    case "edit/context":
      return {...state,...action.patch,advice:null,selectedIds:[],editedValues:{},accepted:false,applied:null,preflightResult:null,
        error:null,fieldErrors:[],epoch:state.epoch+1,
        notice:state.advice||state.applied?"建议条件/预设已修改：旧建议与应用上下文已失效，请重新获取参数建议。":state.notice};
    case "toggle/suggestion":{
      const ids=new Set(state.selectedIds);
      if(action.checked)ids.add(action.suggestionId);else ids.delete(action.suggestionId);
      return {...state,selectedIds:[...ids].sort(),accepted:false,
        applied:state.selectedIds.includes(action.suggestionId)&&!action.checked?null:state.applied};
    }
    case "edit/value":{
      const next={...state.editedValues};
      if(action.value===null)delete next[action.field];else next[action.field]=action.value;
      return {...state,editedValues:next,accepted:false};
    }
    case "edit/acceptance":
      return {...state,accepted:action.accepted===true};
    case "reset/project":
      return {...parameterAdviceInitialState(action.project),epoch:state.epoch+1};
    default:
      return state;
  }
}

export type ParameterAdviceActions={
  requestAdvice:()=>Promise<boolean>;
  applySelected:()=>Promise<boolean>;
  preflightApplied:()=>Promise<boolean>;
  editContext:(patch:Partial<Pick<ParameterAdviceState,"templateId"|"runId"|"conditionsText"|"proposalOverridesText">>)=>void;
  toggleSuggestion:(suggestionId:string,checked:boolean)=>void;
  editValue:(field:string,value:number|null)=>void;
  setAccepted:(accepted:boolean)=>void;
};
type ProposalBinding={proposal?:RecordValue|null;templateId?:string;overrides?:Record<string,unknown>};

export function createParameterAdviceController({project,tools,getState,dispatch,getProposal,onApplied}:{project:string;tools:AdviceTools;getState:()=>ParameterAdviceState;dispatch:(action:ParameterAdviceAction)=>void;getProposal:()=>ProposalBinding;onApplied?:(applied:StudioParameterApplyResult)=>void}):ParameterAdviceActions{
  function localError(field:string,reason:string,code="INVALID_INPUT"):false{
    dispatch({type:"action/localError",message:"字段 "+field+"："+reason,fieldErrors:[{field,reason,code,range:null}]});
    return false;
  }
  function parseObjectText(text:string,field:string,label:string):{ok:true;value:Record<string,unknown>|undefined}|{ok:false;error:string}{
    const t=text.trim();
    if(!t)return {ok:true,value:undefined};
    let parsed:unknown;
    try{parsed=JSON.parse(t);}catch{return {ok:false,error:label+"不是合法 JSON；输入已保留"};}
    if(!isObj(parsed))return {ok:false,error:label+"必须是 JSON 对象；输入已保留"};
    return {ok:true,value:parsed};
  }
  async function requestAdvice():Promise<boolean>{
    const s=getState();
    if(s.busy)return false;
    const runId=s.runId.trim();
    const condParsed=parseObjectText(s.conditionsText,"conditions","五类匹配条件 JSON");
    if(!condParsed.ok)return localError("conditions",condParsed.error,"INVALID_JSON");
    let conditions=condParsed.value;
    if(conditions&&!runId){
      const missing=ADVICE_CONDITION_NAMES.filter(k=>!(k in conditions!));
      if(missing.length)return localError("conditions","缺少条件字段："+missing.join("、")+"（或填写持久化 run_id 由服务端回执推导条件）","MISSING_CONDITIONS");
    }
    if(!runId&&!conditions)return localError("conditions","请填写完整五类匹配条件 JSON，或填写持久化 run_id 由服务端回执推导条件","MISSING_CONDITIONS");
    const ovParsed=parseObjectText(s.proposalOverridesText,"overrides","预设覆盖 JSON");
    if(!ovParsed.ok)return localError("overrides",ovParsed.error,"INVALID_JSON");
    const binding=getProposal();
    const templateId=(binding.proposal&&typeof binding.proposal.template_id==="string"?binding.proposal.template_id:null)??(binding.templateId||s.templateId||"teacher-assisted-lora");
    const input:StudioParameterAdviceInput={
      template_id:templateId,run_id:runId||null,conditions:conditions??null,
      ...(binding.proposal?{proposal:binding.proposal}:{overrides:ovParsed.value??binding.overrides??{}}),
    };
    const epoch=s.epoch;
    dispatch({type:"request/start",busy:"advice"});
    try{
      const advice=await tools.studioParameterAdvice(project,input);
      if(getState().epoch!==epoch)return false;
      dispatch({type:"advice/success",advice,epoch});
      return getState().advice?.advice_digest===advice.advice_digest;
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch});
      return false;
    }
  }
  async function applySelected():Promise<boolean>{
    const s=getState();
    if(s.busy)return false;
    if(!s.advice||s.advice.state!=="SUGGESTED"||!s.advice.suggestions.length){
      return localError("suggestions","当前建议状态为 UNKNOWN（保留预设），无可应用的数值建议。","NO_SUGGESTIONS");
    }
    if(s.accepted!==true)return localError("accepted","必须勾选显式用户接受确认（accepted=true），建议绝不自动应用。","ACCEPTANCE_REQUIRED");
    if(!s.selectedIds.length)return localError("suggestion_ids","请至少勾选一个要应用的建议（不会默认全选或自动应用）。","SELECTION_REQUIRED");
    const editedOverrides:Record<string,unknown>={};
    for(const sg of s.advice.suggestions){
      if(s.selectedIds.includes(sg.suggestion_id)&&sg.field in s.editedValues&&s.editedValues[sg.field]!==sg.value)
        editedOverrides[sg.field]=s.editedValues[sg.field];
    }
    const epoch=s.epoch;
    dispatch({type:"request/start",busy:"apply"});
    try{
      const applied=await tools.studioApplyParameterSuggestion(project,{
        accepted:true,suggestion_ids:[...s.selectedIds],advice_digest:s.advice.advice_digest,
        advice_context:s.advice.advice_context,
        ...(Object.keys(editedOverrides).length?{edited_overrides:editedOverrides}:{}),
        run_preflight:false,
      });
      if(getState().epoch!==epoch)return false;
      dispatch({type:"apply/success",applied,epoch});
      if(onApplied)onApplied(applied);
      return getState().applied?.snapshot_digest===applied.snapshot_digest;
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch});
      return false;
    }
  }
  async function preflightApplied():Promise<boolean>{
    const s=getState();
    if(s.busy||!s.applied)return false;
    const applied=s.applied;
    const sk=applied.preflight_request.studio_kwargs;
    const expected=applied.snapshot_digest;
    const input:StudioPreflightInput={
      template_id:String(sk.template_id??applied.snapshot.template_id??"teacher-assisted-lora"),
      ...(sk.version?{version:String(sk.version)}:{}),
      overrides:isObj(sk.overrides)?sk.overrides:applied.overrides,
      model_ref:sk.model_ref??null,data_refs:sk.data_refs??null,expected_snapshot_digest:expected,
    };
    const epoch=s.epoch;
    dispatch({type:"request/start",busy:"preflight"});
    try{
      const pf=await tools.studioPlanPreflight(project,input);
      const cur=getState();
      if(cur.epoch!==epoch||!cur.applied||cur.applied.snapshot_digest!==expected)return false;
      if(pf.snapshot_digest!==expected||pf.runnable!==false||pf.training_authorized!==false){
        dispatch({type:"action/failure",message:"新快照预检返回的快照摘要或安全状态不符，已拒绝展示",fieldErrors:[],epoch});
        return false;
      }
      dispatch({type:"preflight/success",preflight:pf,epoch});
      return getState().preflightResult?.snapshot_digest===expected;
    }catch(e){
      dispatch({type:"action/failure",message:studioErrorMessage(e),fieldErrors:studioErrorsOf(e),epoch});
      return false;
    }
  }
  return {
    requestAdvice,applySelected,preflightApplied,
    editContext:patch=>dispatch({type:"edit/context",patch}),
    toggleSuggestion:(suggestionId,checked)=>dispatch({type:"toggle/suggestion",suggestionId,checked}),
    editValue:(field,value)=>dispatch({type:"edit/value",field,value}),
    setAccepted:accepted=>dispatch({type:"edit/acceptance",accepted}),
  };
}

function shortHex(v:unknown):string{
  return typeof v==="string"?v.slice(0,12)+"…":text(v);
}
function reasonListOf(v:unknown):string[]{
  if(!isObj(v))return [];
  const raw=Array.isArray(v.reasons)?v.reasons:Array.isArray(v.reason_codes)?v.reason_codes:[];
  return raw.map(x=>String(x));
}

export function ParameterAdviceView({state,actions,proposalDigest,disabled=false}:{state:ParameterAdviceState;actions:ParameterAdviceActions;proposalDigest?:string|null;disabled?:boolean}){
  const locked=disabled||state.busy!==null;
  const advice=state.advice;
  const applied=state.applied;
  const se=advice?.service_evidence;
  const boundProposalDigest=advice?(typeof (advice as RecordValue).proposal_digest==="string"?String((advice as RecordValue).proposal_digest):(isObj(advice.advice_context.proposal)?text(advice.advice_context.proposal.snapshot_digest):"—")):"—";
  const assessments=advice?Object.keys(advice.parameter_assessments).sort().map(f=>({field:f,row:advice.parameter_assessments[f]})):[];
  const editedCount=state.selectedIds.filter(id=>{
    const sg=advice?.suggestions.find(x=>x.suggestion_id===id);
    return sg?state.editedValues[sg.field]!==undefined&&state.editedValues[sg.field]!==sg.value:false;
  }).length;
  return <Card title="有依据的参数建议（T06B）· 可编辑建议与新快照应用" data-testid="parameter-advice-panel" style={{marginTop:8}}>
    <Alert type="info" showIcon
      message="证据仅来自本项目服务端持久化运行/评价回执（服务端核验 trusted_receipts）；绝不接受客户端回执、原始结构化记录或权限标志"
      description="先按模型版本、方向、后端、FIT 数据分布和预算筛选，再按方向与语义结果解释建议。历史文字、外部记录与 DF13 负例仅作风险/反例说明，绝不提供数值建议。证据不足或无本地可比正例时返回 UNKNOWN 并保留预设；不自动应用、不自动执行、不修改原 proposal。"/>
    {state.error&&<Alert type="error" showIcon closable message="参数建议操作未通过" description={state.error} style={{marginTop:12}} data-testid="parameter-advice-error"/>}
    {state.fieldErrors.length>0&&<ul aria-label="参数建议字段错误" style={{color:"#cf1322",marginTop:8}}>
      {state.fieldErrors.map((e,i)=><li key={"pae-"+i} data-field-error={e.field}>{e.field}：{studioErrorDetail(e)}</li>)}
    </ul>}
    {state.notice&&<Alert type="info" showIcon message={state.notice} style={{marginTop:12}} data-testid="parameter-advice-notice"/>}

    <Typography.Title level={5} style={{marginTop:16}}>匹配条件与提案基准</Typography.Title>
    {proposalDigest
      ?<Typography.Paragraph type="secondary">当前提案基准绑定父面板解析快照 <code>{proposalDigest}</code>（应用只针对该提案生成新快照，绝不改写它）。</Typography.Paragraph>
      :<Typography.Paragraph type="secondary">当前父面板无有效解析快照时，使用下方模板 ID 与预设覆盖 JSON 生成基准提案快照。</Typography.Paragraph>}
    <Space direction="vertical" style={{width:"100%"}} size={8}>
      <Space wrap>
        <label>模板 ID <Input aria-label="建议模板ID" style={{width:220}} value={state.templateId} disabled={locked||!!proposalDigest} onChange={e=>actions.editContext({templateId:e.target.value})}/></label>
        <label>参考持久化 run_id <Input aria-label="建议参考持久化运行ID" style={{width:300}} placeholder="可选：从该项目持久化回执推导条件" value={state.runId} disabled={locked} onChange={e=>actions.editContext({runId:e.target.value})}/></label>
      </Space>
      <div>五类匹配条件 JSON（model、directions、backend、data_distribution、budget；上方 run_id 存在时可留空部分字段由持久化回执补全）</div>
      <Input.TextArea aria-label="建议五类匹配条件JSON" rows={8} value={state.conditionsText} disabled={locked} onChange={e=>actions.editContext({conditionsText:e.target.value})}/>
      {!proposalDigest&&<>
        <div>基准提案预设覆盖 JSON（可选，仅 T01 可编辑字段 rank / learning_rate / max_steps）</div>
        <Input.TextArea aria-label="建议预设覆盖JSON" rows={2} placeholder='例如 {"rank":8,"max_steps":40}（留空使用模板默认预设）' value={state.proposalOverridesText} disabled={locked} onChange={e=>actions.editContext({proposalOverridesText:e.target.value})}/>
      </>}
      <Space wrap>
        <Button type="primary" aria-label="获取参数建议" disabled={locked} loading={state.busy==="advice"} onClick={()=>void actions.requestAdvice()}>获取参数建议</Button>
        <Typography.Text type="secondary">不会自动应用任何建议；获取后需逐项勾选并勾选显式接受确认。</Typography.Text>
      </Space>
    </Space>

    {advice&&<div style={{marginTop:16}} data-testid="parameter-advice-result">
      <Typography.Title level={5}>建议结果与证据边界</Typography.Title>
      <Alert type={advice.state==="SUGGESTED"?"info":"warning"} showIcon
        message={"建议状态 state="+advice.state+" · keep_preset="+String(advice.keep_preset)}
        description={advice.evidence_disclosure} data-testid="parameter-advice-state"/>
      <Space wrap style={{marginTop:8}}>
        <Tag color="red">runnable=false</Tag><Tag color="red">training_authorized=false</Tag><Tag>training_admission_granted=false</Tag>
        <Tag>auto_apply=false</Tag><Tag>auto_execute=false</Tag>
        <Tag color="blue">本地可比正例 {advice.sample_count}</Tag>
        <Tag>服务端可信回执数 {String(se?.trusted_receipt_count??0)}</Tag>
        {se&&Number(se.synthetic_persisted_record_count)>0&&<Tag color="orange">含显式合成持久化测试回执 {String(se.synthetic_persisted_record_count)}</Tag>}
        {se&&Number(se.rejected_receipt_count)>0&&<Tag color="red">已拒绝篡改/伪造持久化回执 {String(se.rejected_receipt_count)}</Tag>}
      </Space>
      <Descriptions size="small" column={1} style={{marginTop:8}} items={[
        {key:"cd",label:"conditions_digest",children:<code>{advice.conditions_digest}</code>},
        {key:"pd",label:"绑定 proposal_digest",children:<code>{boundProposalDigest}</code>},
        {key:"ad",label:"advice_digest",children:<code>{advice.advice_digest}</code>},
        {key:"preset",label:"当前保留的预设覆盖 preset_overrides",children:<code>{JSON.stringify(advice.preset_overrides)}</code>},
        {key:"rc",label:"reason_codes",children:advice.reason_codes.join("、")||"—"},
      ]}/>

      <Typography.Title level={5} style={{marginTop:16}}>可编辑建议项（显式勾选；可改值后再应用）</Typography.Title>
      {!advice.suggestions.length?<Empty description="当前无 SUGGESTED 数值建议：无可比本地正例、证据冲突或证据仅外部/风险类时保持 UNKNOWN 并保留预设。"/>:
        <Space direction="vertical" style={{width:"100%"}} size={8}>
          {advice.suggestions.map(s=>{
            const selected=state.selectedIds.includes(s.suggestion_id);
            const ureasons=reasonListOf(s.uncertainty);
            return <Card size="small" key={s.suggestion_id} data-suggestion-field={s.field}
              title={<Space wrap>
                <Checkbox aria-label={"选择建议 "+s.field} checked={selected} disabled={locked} onChange={e=>actions.toggleSuggestion(s.suggestion_id,e.target.checked)}/>
                <span>{STUDIO_EDITABLE_LABELS[s.field]??s.field}</span>
                <Tag color="blue">当前 {text(s.current_value)} → 建议 {text(s.value)}</Tag>
                <Tag>样本数 {s.sample_count}</Tag><Tag>种子数 {s.seed_count}</Tag><Tag>不确定性 {text(s.uncertainty.level)}</Tag>
              </Space>}>
              <Space direction="vertical" style={{width:"100%"}} size={6}>
                <Space wrap align="center">
                  <span>应用值（可编辑，服务端 T01 范围复核）：</span>
                  <InputNumber aria-label={"建议值 "+s.field} value={state.editedValues[s.field]??s.value} disabled={locked}
                    onChange={v=>actions.editValue(s.field,typeof v==="number"?v:null)}/>
                  <Typography.Text type="secondary">advisor 建议值 {text(s.value)}</Typography.Text>
                </Space>
                <div>{s.explanation}</div>
                <div><Typography.Text type="secondary">uncertainty：{ureasons.length?ureasons.join("；"):"—"}</Typography.Text></div>
                <details open><summary>来源与逐 run 核验（{s.sources.length} 条来源记录）</summary>
                  <ul style={{margin:"4px 0",paddingLeft:20}}>
                    {s.sources.map((src,i)=><li key={"src-"+s.field+"-"+i}>
                      run_id={text(src.run_id)} · record={shortHex(src.record_digest)} · seed={text(src.seed)} · value={text(src.value)} · verified_source={text(src.verified_source)} · origin={text(src.origin)}
                    </li>)}
                  </ul>
                </details>
                <details><summary>反例与不同意证据（{s.counterexample_count} 条；仅作风险对照，绝不做数值来源）</summary>
                  <ul style={{margin:"4px 0",paddingLeft:20}}>
                    {s.counterexamples.slice(0,50).map((ce,i)=><li key={"ce-"+s.field+"-"+i}>
                      {text(ce.kind)} · outcome={text(ce.outcome)} · reasons={Array.isArray(ce.reasons)?ce.reasons.join(","):text(ce.reasons)}
                      {ce.lesson?` · ${text(ce.lesson)}`:""} · {ce.is_df13_negative?"[DF13 负例·仅风险] ":""}numeric_suggestion_allowed=false
                    </li>)}
                  </ul>
                </details>
                <Typography.Text type="secondary" copyable={{text:s.suggestion_id}}>suggestion_id: {s.suggestion_id}</Typography.Text>
              </Space>
            </Card>;
          })}
        </Space>}

      <Typography.Title level={5} style={{marginTop:16}}>全部可编辑参数评估（含 UNKNOWN 项与保留预设原因）</Typography.Title>
      <Table size="small" rowKey="field" pagination={false} dataSource={assessments} columns={[
        {title:"参数",dataIndex:"field"},
        {title:"状态",render:(_,r)=><Tag color={r.row.state==="SUGGESTED"?"blue":"orange"}>{text(r.row.state)}</Tag>},
        {title:"当前/保留预设值",render:(_,r)=>text(r.row.value)},
        {title:"建议值（UNKNOWN 无）",render:(_,r)=>r.row.suggested_value==null?"—（保留预设）":text(r.row.suggested_value)},
        {title:"样本数",render:(_,r)=>text(r.row.sample_count)},
        {title:"不确定性 / 原因",render:(_,r)=>{const codes=Array.isArray(r.row.reason_codes)?r.row.reason_codes.join("、"):"";const ul=isObj(r.row.uncertainty)?text(r.row.uncertainty.level):"UNKNOWN";return ul+" · "+codes;}},
      ]}/>

      <details style={{marginTop:12}}><summary>反例与历史/外部/DF13 风险说明（共 {advice.counterexamples.length} 反例 / {advice.risk_notes.length} 风险注记）</summary>
        <ul style={{paddingLeft:20}}>
          {advice.counterexamples.slice(0,50).map((ce,i)=><li key={"rce-"+i}>
            [{text(ce.kind)}] outcome={text(ce.outcome)} {ce.is_df13_negative?"（DF13 负例，仅风险/反例）":""} · {Array.isArray(ce.reasons)?ce.reasons.join("、"):""} {ce.lesson?text(ce.lesson):""} · numeric_suggestion_allowed=false
          </li>)}
        </ul>
      </details>

      <div style={{marginTop:16,padding:12,border:"1px solid #d9d9d9",borderRadius:6}} data-testid="parameter-advice-acceptance-box">
        <Checkbox aria-label="我明确接受所选建议" checked={state.accepted} disabled={locked||advice.state!=="SUGGESTED"}
          onChange={e=>actions.setAccepted(e.target.checked)}>
          我明确接受所选建议并确认生成新快照（accepted=true；不修改原 proposal；旧预检失效、必须对新快照重新预检；绝不自动执行或授权训练）
        </Checkbox>
        <div style={{marginTop:8}}><Space wrap>
          <Button type="primary" aria-label="应用所选参数建议" disabled={locked||!state.accepted||state.selectedIds.length===0||advice.state!=="SUGGESTED"}
            loading={state.busy==="apply"} onClick={()=>void actions.applySelected()}>应用所选建议（生成新快照）</Button>
          <Typography.Text type="secondary">已选 {state.selectedIds.length} 项{editedCount?`，其中 ${editedCount} 项经用户改值`:""}；未勾选确认或未知状态保持禁用。</Typography.Text>
        </Space></div>
      </div>
    </div>}

    {applied&&<div style={{marginTop:16}} data-testid="parameter-apply-result">
      <Typography.Title level={5}>应用结果：新快照与强制全新预检</Typography.Title>
      <Alert type="success" showIcon data-testid="parameter-apply-success"
        message="已生成新的 T01 快照与摘要（未执行任何训练，未授予运行资格）"
        description={`旧预检已失效（prior_preflight_invalidated=true，prior_preflight_reusable=false）；原 proposal 保持不变（original_proposal_preserved=true）。`}/>
      <Descriptions size="small" column={1} bordered style={{marginTop:8}} items={[
        {key:"ns",label:"新 snapshot_digest",children:<code data-testid="new-snapshot-digest">{applied.snapshot_digest}</code>},
        {key:"ps",label:"原 snapshot_digest / previous",children:<code>{String(applied.previous_snapshot_digest??applied.previous_proposal_digest)}</code>},
        {key:"ov",label:"新快照 overrides",children:<code>{JSON.stringify(applied.overrides)}</code>},
        {key:"ued",label:"用户改值字段 user_edited_fields",children:applied.user_edited_fields.length?applied.user_edited_fields.join("、"):"（无改值，使用 advisor 建议值）"},
        {key:"sha",label:"原 proposal sha256（未变）",children:<code>{applied.original_proposal_sha256}</code>},
      ]}/>
      <Space wrap style={{marginTop:8}}>
        <Tag color="red">runnable=false</Tag><Tag color="red">training_authorized=false</Tag>
        <Tag color="orange">fresh_preflight_required=true</Tag><Tag>preflight_performed={String(applied.preflight_performed)}</Tag>
        <Tag>auto_executed=false</Tag>
      </Space>
      <Table size="small" rowKey="field" pagination={false} style={{marginTop:8}}
        dataSource={STUDIO_EDITABLE_FIELDS.map(f=>({field:f,value:isObj(applied.snapshot.parameters)?applied.snapshot.parameters[f]:undefined}))}
        columns={[{title:"新快照参数",dataIndex:"field"},{title:"新解析值",render:(_,r)=>text(r.value)}]}/>

      <div style={{marginTop:12,padding:12,border:"1px dashed #d9d9d9",borderRadius:6}} data-testid="fresh-preflight-section">
        <Space direction="vertical" style={{width:"100%"}} size={8}>
          <Typography.Text strong>必须对新快照重新预检（旧预检绝不复用）</Typography.Text>
          {!state.preflightResult&&<Alert type="warning" showIcon message="尚未完成新快照的全新预检；在此之前的任何预检结果对新快照均无效。"/>}
          <Space wrap>
            <Button aria-label="对新快照运行全新预检" type="primary" disabled={locked} loading={state.busy==="preflight"} onClick={()=>void actions.preflightApplied()}>对新快照运行全新预检</Button>
            <Typography.Text type="secondary">仅 CPU 观察性预检（service.studioPlanPreflight）；即使 PLANNABLE 也不启动训练。</Typography.Text>
          </Space>
          {state.preflightResult&&<div data-testid="applied-fresh-preflight">
            <Space wrap>
              <Tag color={state.preflightResult.state==="PLANNABLE"?"blue":"red"}>state={state.preflightResult.state}</Tag>
              <Tag>plannable={String(state.preflightResult.plannable)}</Tag>
              <Tag color="red">runnable=false</Tag><Tag color="red">training_authorized=false</Tag>
            </Space>
            <div>新预检 snapshot_digest：<code>{text(state.preflightResult.snapshot_digest)}</code></div>
            <div>新预检 preflight_digest：<code>{state.preflightResult.preflight_digest}</code></div>
            {state.preflightResult.state==="PLANNABLE"&&<Alert type="warning" showIcon message="PLANNABLE ≠ 可运行：仍需显式用户运行确认与已验证训练准入。"/>}
          </div>}
        </Space>
      </div>
    </div>}
  </Card>;
}

export function ParameterAdvicePanel({project,tools,resolution=null,overrides={},templateId,disabled=false,onApplied}:{project:string;tools:AdviceTools;resolution?:StudioTemplateResolution|null;overrides?:Record<string,unknown>;templateId?:string;disabled?:boolean;onApplied?:(applied:StudioParameterApplyResult)=>void}){
  const [state,reactDispatch]=useReducer(parameterAdviceReducer,project,parameterAdviceInitialState);
  const stateRef=useRef(state);stateRef.current=state;
  const dispatch=(action:ParameterAdviceAction)=>{stateRef.current=parameterAdviceReducer(stateRef.current,action);reactDispatch(action);};
  const propsRef=useRef({resolution,overrides,templateId,onApplied});
  propsRef.current={resolution,overrides,templateId,onApplied};
  const controller=useMemo(()=>createParameterAdviceController({project,tools,getState:()=>stateRef.current,dispatch,
    getProposal:()=>{
      const p=propsRef.current;
      return {proposal:p.resolution as unknown as RecordValue|null,templateId:p.templateId,overrides:p.overrides};
    },
    onApplied:applied=>{propsRef.current.onApplied?.(applied);}
  }),[project,tools]);
  const loadedProject=useRef(project);
  useEffect(()=>{
    if(loadedProject.current===project)return;
    loadedProject.current=project;
    dispatch({type:"reset/project",project});
  },[project]);
  const pd=resolution?.snapshot_digest??(state.advice?String(state.advice.proposal_snapshot.snapshot_digest??""):null);
  return <ParameterAdviceView state={state} actions={controller} proposalDigest={pd||null} disabled={disabled}/>;
}
