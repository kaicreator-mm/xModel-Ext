import {useEffect,useMemo,useRef,useState} from "react";
import {QualityPanel} from "./QualityPanel.tsx";
import {IndependentEvaluationPanel} from "./QualityPanel.tsx";
import {IterationPanel} from "./IterationPanel.tsx";
import {DatasetRegistryPanel} from "./DatasetRegistryPanel.tsx";
import {MethodPanel,ArtifactPanel,ExperiencePanel,ExperienceTable,DatasetStudioPanel,StudioConfigPanel} from "./StudioPanels.tsx";
import {RunWorkbenchPanel} from "./RunWorkbench.tsx";
import {SixDirectionPanel} from "./SixDirectionPanel.tsx";
import {Alert,Button,Card,Checkbox,Col,Descriptions,Divider,Empty,Input,InputNumber,Progress,Row,Select,Space,Table,Tag,Typography} from "antd";
import type {FixturePlan,PlanInput,Run,StageResult,ToolClient,PairAssessment,PairConfirmation,LocalPreflight,LocalDevPlan,LocalDevInput,FactoryClient} from "./api.ts";
import {extractDeepLinkContext} from "./home/routeContinuation.ts";
import {LegacyContinuationBar} from "./home/LegacyContinuationBar.tsx";

const stagesByPage:Record<string,string[]>={
  generation:["generate","teacher_qualify","match"],
  evaluation:["baseline","teacher_baseline","score_reference","score_teacher","compare","local_dev_diagnostic"],
  artifacts:["export","reference_sft","teacher_sft"]
};
const terminal=new Set(["COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED","RECOVERY_REQUIRED"]);
function Json({value}:{value:unknown}){return <pre className="result-json">{JSON.stringify(value,null,2)}</pre>}
function text(x:unknown){return typeof x==="string"?x:JSON.stringify(x)??"未知"}
export function ToolWorkspace({project,page,client,factory,locationOverride}:{project:string;page:string;client:ToolClient;factory:FactoryClient;locationOverride?:{hash?:string;search?:string}}){
  const readLoc=()=>locationOverride
    ? {hash:locationOverride.hash??"",search:locationOverride.search??""}
    : typeof window!=="undefined"
      ? {hash:window.location.hash,search:window.location.search}
      : {hash:"",search:""};
  const [locState,setLocState]=useState<{hash:string;search:string}>(readLoc);
  useEffect(()=>{
    setLocState(readLoc());
    if(locationOverride||typeof window==="undefined")return;
    const onLoc=()=>setLocState({hash:window.location.hash,search:window.location.search});
    window.addEventListener("hashchange",onLoc);
    window.addEventListener("popstate",onLoc);
    return()=>{window.removeEventListener("hashchange",onLoc);window.removeEventListener("popstate",onLoc)};
    // eslint-disable-next-line react-hooks/exhaustive-deps
  },[locationOverride?.hash,locationOverride?.search]);
  const dlCtx=useMemo(()=>extractDeepLinkContext(locState.hash,locState.search),[locState.hash,locState.search]);
  const [path,setPath]=useState("");
  const [qualitySchema,setQualitySchema]=useState("translation");
  const [intakePath,setIntakePath]=useState("");
  const [intakeSchema,setIntakeSchema]=useState("translation");
  const [intakeDirection,setIntakeDirection]=useState("zh-my");
  const [intakeColumns,setIntakeColumns]=useState<Record<string,unknown>|null>(null);
  const [intakeMapping,setIntakeMapping]=useState<Record<string,string>>({});
  const [intakeGroup,setIntakeGroup]=useState<string|undefined>();
  const [intakeStratum,setIntakeStratum]=useState<string|undefined>();
  const [intakeReport,setIntakeReport]=useState<Record<string,unknown>|null>(null);
  const [knowledgePath,setKnowledgePath]=useState("");
  const [knowledgeQuery,setKnowledgeQuery]=useState("");
  const [knowledgeReport,setKnowledgeReport]=useState<Record<string,unknown>|null>(null);
  const [role,setRole]=useState<string|undefined>();
  const [studioDomain,setStudioDomain]=useState("");
  const [studioGoals,setStudioGoals]=useState<string[]>(["domain_quality"]);
  const [studioTeacher,setStudioTeacher]=useState("deepseek-flash");
  const [studioBase,setStudioBase]=useState<number|null>(null);
  const [studioTarget,setStudioTarget]=useState<number|null>(null);
  const [studioSize,setStudioSize]=useState<number|null>(null);
  const [studioMemory,setStudioMemory]=useState<number|null>(null);
  const [studioProposal,setStudioProposal]=useState<Record<string,unknown>|null>(null);
  const [studioAdvice,setStudioAdvice]=useState<Record<string,unknown>|null>(null);
  const [studioModelAdvice,setStudioModelAdvice]=useState<Record<string,unknown>|null>(null);
  const [studioModelPath,setStudioModelPath]=useState("");
  const [demandPreset,setDemandPreset]=useState<"translation"|"instruction">("translation");
  const [demandScale,setDemandScale]=useState(1);
  const [derivedDemand,setDerivedDemand]=useState<Record<string,unknown>|null>(null);
  const [builderInput,setBuilderInput]=useState({domain:"",brief:"",schema_type:"translation",direction:"zh-my",count:10,batch_size:4,max_tokens:2048});
  const [builder,setBuilder]=useState<Record<string,unknown>|null>(null);
  const [builderId,setBuilderId]=useState(()=>sessionStorage.getItem("xmodel.builder."+project)??"");
  const [builderApproved,setBuilderApproved]=useState(false);
  const [demandMode,setDemandMode]=useState(true);
  const [demandRecipe,setDemandRecipe]=useState("teacher-assisted-sft");
  const [demandExisting,setDemandExisting]=useState("");
  const [generationMethods,setGenerationMethods]=useState<string[]>(["self_instruct"]);
  const [seedPath,setSeedPath]=useState("");
  const [groundingPath,setGroundingPath]=useState("");
  const [groundingQuery,setGroundingQuery]=useState("");
  const [contextAllowed,setContextAllowed]=useState(false);
  const [demandStrata,setDemandStrata]=useState('[{"id":"core","description":"核心常见场景","direction":"zh-my","target_groups":20},{"id":"hard","description":"困难边界场景","direction":"my-zh","target_groups":10}]');
  const [windowSize,setWindowSize]=useState(1);
  function rememberBuilder(r:Record<string,unknown>){setBuilder(r);const id=String(r.plan_id);setBuilderId(id);sessionStorage.setItem("xmodel.builder."+project,id);setBuilderApproved(false)}
  const [sourceProvider,setSourceProvider]=useState<"huggingface"|"opus">("huggingface");
  const [sourceQuery,setSourceQuery]=useState("flores_plus");
  const [sourceLang,setSourceLang]=useState("zh");
  const [targetLang,setTargetLang]=useState("my");
  const [discovery,setDiscovery]=useState<Record<string,unknown>|null>(null);
  const [searchQuery,setSearchQuery]=useState("");
  const [searchDirection,setSearchDirection]=useState<"zh-my"|"my-zh">("zh-my");
  const [searchResult,setSearchResult]=useState<Record<string,unknown>|null>(null);
  const [modelPath,setModelPath]=useState("");
  const [structure,setStructure]=useState<Record<string,unknown>|null>(null);
  const [structureMemory,setStructureMemory]=useState<number|null>(null);
  const [modelRole,setModelRole]=useState<"teacher"|"student">("student");
  const [localCheck,setLocalCheck]=useState<LocalPreflight|null>(null);
  const [devInput,setDevInput]=useState<LocalDevInput>({teacher:"provider:deepseek-flash",student:"",dev:"",max_new_tokens:64});
  const [devPlan,setDevPlan]=useState<LocalDevPlan|null>(null);
  const [devApproved,setDevApproved]=useState(false);
  const devKey=useRef<string|null>(null);
  function changeDev(patch:Partial<LocalDevInput>){setDevInput(v=>({...v,...patch}));setDevPlan(null);setDevApproved(false);devKey.current=null;}
  const [asset,setAsset]=useState<Record<string,unknown>|null>(null);
  const [recipe,setRecipe]=useState<Record<string,unknown>|null>(null);
  const [raw,setRaw]=useState("");
  const [rank,setRank]=useState(4);
  const [steps,setSteps]=useState(4);
  const [tokens,setTokens]=useState(4);
  const [lr,setLr]=useState(.0001);
  const [plan,setPlan]=useState<FixturePlan|null>(null);
  const [planInput,setPlanInput]=useState<PlanInput|null>(null);
  const [approved,setApproved]=useState(false);
  const [assessment,setAssessment]=useState<PairAssessment|null>(null);
  const [pair,setPair]=useState<string|undefined>();
  const [confirmed,setConfirmed]=useState<PairConfirmation|null>(null);
  const [pairApproved,setPairApproved]=useState(false);
  const [run,setRun]=useState<Run|null>(null);
  const [runId,setRunId]=useState(()=>sessionStorage.getItem("xmodel.run."+project)??"");
  const [result,setResult]=useState<StageResult|null>(null);
  const [error,setError]=useState<string|null>(null);
  const [busy,setBusy]=useState<string|null>(null);
  const requestKey=useRef<string|null>(null);
  const inflight=useRef(false);
  const alive=useRef(true);
  useEffect(()=>{alive.current=true;return()=>{alive.current=false}},[]);
  useEffect(()=>{setAsset(null);setPath("");setRole(undefined);setSearchQuery("");setSearchResult(null);setDiscovery(null);setResult(null);setError(null)},[page]);
  useEffect(()=>{
    if(dlCtx.role&&["FIT","DEV_SELECTION","INDEPENDENT_EVAL","RETENTION"].includes(dlCtx.role))setRole(dlCtx.role);
  },[dlCtx.role,page]);
  useEffect(()=>{
    if(dlCtx.runId&&["runs","generation","evaluation","artifacts"].includes(page))setRunId(dlCtx.runId);
  },[dlCtx.runId,page]);
  function remember(value:Run){setRun(value);setRunId(value.id);sessionStorage.setItem("xmodel.run."+project,value.id)}
  useEffect(()=>{
    if(!runId || !run || terminal.has(run.state))return;
    let stop=false;
    async function refresh(){
      try{const r=await client.status(runId);if(!stop)remember(r)}
      catch(e){if(!stop)setError(e instanceof Error?e.message:"读取运行失败")}
    }
    void refresh();
    const timer=setInterval(refresh,1500);
    return()=>{stop=true;clearInterval(timer)};
  },[runId,run?.id,run?.state,client]);
  async function action(label:string,fn:()=>Promise<void>){
    if(inflight.current)return;
    inflight.current=true;setBusy(label);setError(null);
    try{await fn()}catch(e){if(alive.current)setError(e instanceof Error?e.message:"操作失败")}
    finally{inflight.current=false;if(alive.current)setBusy(null)}
  }
  function invalidate(){setPlan(null);setPlanInput(null);setApproved(false);requestKey.current=null}
  function inputs():PlanInput{
    // Imported recipes use their own validated parameters; default preset uses
    // explicit native controls, all bounded by W01.
    const base:PlanInput=raw.trim()?{raw:raw.trim(),overrides:{}}:{overrides:{rank,max_steps:steps,max_new_tokens:tokens,learning_rate:lr}};
    return confirmed?{...base,selection_id:confirmed.selection_id}:base;
  }
  const records:Record<string,unknown>[]=Array.isArray(asset?.records)?asset.records.filter((r):r is Record<string,unknown>=>!!r&&typeof r==="object"&&!Array.isArray(r)):[];
  const preview=asset?.preview as {total?:number;rows?:Record<string,unknown>[]} | undefined;
  const shown=run?.stages.filter(s=>page==="runs"||!stagesByPage[page]||stagesByPage[page].includes(s.stage_id))??[];
  const running=!!busy;
  const options=(assessment?.pairs??[]).filter(p=>p.state==="CANDIDATE");
  const chosen=options.find(p=>p.teacher+":"+p.student===pair);
  const candidateName=(id:string)=>assessment?.candidates_status.find(c=>c.id===id)?.model_id??id;
  return <Space direction="vertical" size="middle" style={{display:"flex"}}>
    <div style={{width:"100%",minWidth:0,maxWidth:"100%"}}><LegacyContinuationBar project={project} page={page} ctx={dlCtx}/></div>
    {error&&<Alert type="error" showIcon message={error} description="检查已授权目录、原生运行环境及输入后重试。"/>}
    {page==="models"&&<div style={{marginTop:4}}><Typography.Link href={"?source=library#/legacy/evaluation/"+encodeURIComponent(project)}>前往 08A 独立评测与选优（模型库与计划节点共用评测服务）→</Typography.Link></div>}
    {page==="models"&&<Card title="本地模型发现">
      <Alert type="info" message="仅检查本地文件和元数据；不自动下载，不代表模型可运行。"/>
      <Space.Compact block className="tool-input"><Input aria-label="模型目录" value={path} onChange={e=>setPath(e.target.value)} placeholder="服务端已授权模型目录"/>
      <Button type="primary" disabled={!path.trim()||running} loading={busy==="scan"} onClick={()=>action("scan",async()=>setAsset(await client.scan(project,path.trim())))}>扫描目录</Button>
      <Button disabled={!path.trim()||running} onClick={()=>action("inspect",async()=>setAsset(await client.scan(project,path.trim(),true)))}>检查单个模型</Button></Space.Compact>
      {asset&&(records.length?<Table size="small" rowKey={(r)=>text(r.model_id)} dataSource={records} pagination={false} columns={[
        {title:"模型",render:(_,r)=>text(r.model_id)},{title:"来源",render:(_,r)=>text(r.source)},{title:"兼容状态",render:(_,r)=>text(r.capability)}]}/>:<Empty description={Array.isArray(asset.records)?"目录中没有发现模型":"单模型检查结果"}/>)}
      {asset&&<details><summary>完整实际元数据及错误</summary><Json value={asset}/></details>}
    </Card>}
    {page==="models"&&<Card title="本地权重 · 原生 CPU 路线预检">
      <Alert type="info" message="检查已选择的本地 Safetensors 模型及宿主机可用内存。不会加载权重、下载模型或启动训练。"/>
      <Space wrap className="tool-input">
        <Input aria-label="预检模型目录" value={modelPath} disabled={running} onChange={e=>{setModelPath(e.target.value);setLocalCheck(null);setStructure(null)}} placeholder="单个完整模型目录" style={{width:300}}/>
        <Select aria-label="预检模型角色" value={modelRole} disabled={running} options={[{label:"学生",value:"student"},{label:"教师",value:"teacher"}]} onChange={v=>{setModelRole(v);setLocalCheck(null)}}/>
        <Button disabled={!modelPath.trim()||running} loading={busy==="model-preflight"} onClick={()=>action("model-preflight",async()=>{setLocalCheck(null);setLocalCheck(await client.preflight(project,modelPath.trim(),modelRole))})}>CPU 路线预检</Button>
      </Space>
      <Space wrap className="tool-input">可用内存/显存（MiB）<InputNumber min={1} value={structureMemory} disabled={running} onChange={v=>{setStructureMemory(v);setStructure(null)}}/>
      <Button disabled={!modelPath.trim()||running} loading={busy==="model-structure"} onClick={()=>action("model-structure",async()=>setStructure(await client.modelStructure(project,modelPath.trim(),structureMemory===null?null:Math.round(structureMemory*1048576))))}>分析模型结构与特化候选</Button></Space>
      {structure&&<Card size="small" title="Model Inspector · 权重头部分析">
        <Alert type="info" message="存储元素数不等于去重后参数量或激活参数量；内存仅为权重估算，未执行原生加载。"/>
        <Typography.Paragraph>状态：{text(structure.state)} · 存储元素：{text(structure.stored_elements)} · 文件字节：{text(structure.disk_bytes)}</Typography.Paragraph>
        <Table size="small" rowKey="module" dataSource={Array.isArray(structure.distribution)?structure.distribution:[]} pagination={false} columns={[{title:"模块",dataIndex:"module"},{title:"张量",dataIndex:"tensor_count"},{title:"存储元素",dataIndex:"stored_elements"},{title:"载荷字节",dataIndex:"payload_bytes"}]}/>
        <Table size="small" rowKey="method" dataSource={Array.isArray(structure.methods)?structure.methods:[]} pagination={false} columns={[{title:"特化方法",dataIndex:"method"},{title:"状态",dataIndex:"state"}]}/>
        <details open><summary>结构、LoRA/剪枝候选、资源与限制</summary><Json value={structure}/></details>
      </Card>}
      {localCheck&&<><Descriptions size="small" column={1} items={[
        {key:"state",label:"预检状态",children:localCheck.state==="READY_FOR_EXPLICIT_NATIVE_PROBE"?"可进一步执行实际加载验证":"当前路线不满足预检"},
        {key:"memory",label:"估算加载内存 / 当前可用内存",children:[localCheck.estimated_load_bytes,localCheck.available_bytes].map(v=>typeof v==="number"?(v/1073741824).toFixed(2)+" GiB":"未知").join(" / ")},
        {key:"native",label:"实际加载",children:"未执行；不可视为已通过运行资格"}]}/>
        <details><summary>实际预检信息及限制</summary><Json value={localCheck}/></details></>}
    </Card>}
    {page==="evaluation"&&<IndependentEvaluationPanel key={"indep-eval-"+project+":"+dlCtx.mergedSearch} project={project} initialSearch={dlCtx.mergedSearch}/>}
    {page==="evaluation"&&<Card title="真实模型 · DEV 诊断">
      <Alert type="warning" showIcon message="非盲合成开发数据诊断" description="可比较本地教师或 DeepSeek Flash 与本地学生，仅使用已暴露合成 DEV。远程请求须在服务端启用，可能产生费用；预检不发送请求。不会训练、下载模型或授予应用选型资格。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}>
        <Button disabled={running} onClick={()=>changeDev({teacher:"provider:deepseek-flash"})}>选择默认教师 DeepSeek Flash</Button>
        <Input aria-label="诊断教师模型目录" placeholder="本地教师目录或 provider:deepseek-flash" value={devInput.teacher} disabled={running} onChange={e=>changeDev({teacher:e.target.value})}/>
        <Input aria-label="诊断学生模型目录" placeholder="学生模型完整目录" value={devInput.student} disabled={running} onChange={e=>changeDev({student:e.target.value})}/>
        <Input aria-label="已暴露 DEV 文件" placeholder="已授权的 dev_selection.candidate.jsonl" value={devInput.dev} disabled={running} onChange={e=>changeDev({dev:e.target.value})}/>
        <Space wrap>生成 Token 上限 <InputNumber aria-label="诊断 Token 上限" min={1} max={128} value={devInput.max_new_tokens} disabled={running} onChange={v=>changeDev({max_new_tokens:v??64})}/>
        <Button disabled={running||![devInput.teacher,devInput.student,devInput.dev].every(v=>v.trim())} loading={busy==="dev-plan"} onClick={()=>action("dev-plan",async()=>{setDevApproved(false);devKey.current=null;setDevPlan(await client.localDevPlan(project,devInput))})}>预检真实模型对比</Button></Space>
        {devPlan&&<><Typography.Text>预检：{devPlan.state} · {devPlan.dev_rows} 条 / {devPlan.dev_groups} 组</Typography.Text>
        <details><summary>预检及精确计划标识</summary><Json value={devPlan}/></details>
        <Checkbox checked={devApproved} disabled={running||devPlan.state!=="READY"} onChange={e=>setDevApproved(e.target.checked)}>{devPlan.teacher_route==="hosted"?"确认实际远程教师推理（仅诊断，可能产生费用）":"确认在当前主机实际运行两个 CPU 模型（仅诊断）"}</Checkbox>
        <Button type="primary" disabled={running||!devApproved||devPlan.state!=="READY"} loading={busy==="dev-run"} onClick={()=>action("dev-run",async()=>{devKey.current??=crypto.randomUUID();const r=await client.localDevRun(project,devInput,devPlan.plan_id,devKey.current);remember(r);setResult(null);if(r.state==="COMPLETE")setResult(await client.stage(r.id,"local_dev_diagnostic"));})}>启动真实模型诊断</Button>
        {busy==="dev-run"&&<Alert type="info" message="正在同步执行实际模型推理；返回后显示持久化结果，不模拟实时进度。"/>}</>}
      </Space>
    </Card>}
    {page==="models"&&<Card title="教师 / 学生选型 · 工程验证">
      <Alert type="warning" showIcon message="仅内置合成模型的原生 CPU 比较，不评价本地扫描的预训练模型。" description="方向标签是合成工程分组，不是中缅翻译质量。实际领域数据和模型资格尚待验证。"/>
      <Space wrap className="tool-input">
        <Button type="primary" disabled={running} loading={busy==="assess"} onClick={()=>action("assess",async()=>{
          setAssessment(null);setConfirmed(null);setPair(undefined);setPairApproved(false);invalidate();
          setAssessment(await client.assessPair(project,tokens));
        })}>实际评价候选模型</Button>
        <Typography.Text type="secondary">使用当前工程生成 Token 上限：{tokens}</Typography.Text>
      </Space>
      {assessment&&<>
        <Table size="small" rowKey="id" pagination={false} dataSource={assessment.candidates_status} columns={[
          {title:"候选",dataIndex:"model_id"},{title:"角色",dataIndex:"role"},{title:"状态",dataIndex:"state"},
          {title:"说明",render:(_,c)=>c.reasons.join("、")||"已返回实际 DEV 证据"}]}/>
        <Typography.Paragraph>评价状态：{assessment.state}</Typography.Paragraph>
        <Table size="small" rowKey={p=>p.teacher+":"+p.student} pagination={false} dataSource={assessment.pairs} columns={[
          {title:"教师",render:(_,p)=>candidateName(p.teacher)},{title:"学生",render:(_,p)=>candidateName(p.student)},
          {title:"状态",dataIndex:"state"},{title:"方向 chrF++ 差值",render:(_,p)=>text(p.directional_margin)}]}/>
        <details><summary>实际原生评价报告、完成率和资源</summary><Json value={assessment.evidence}/></details>
        <Space direction="vertical" style={{width:"100%",marginTop:12}}>
          <Select virtual={false} aria-label="候选教师学生组合" placeholder="选择可行组合" style={{width:"100%"}} disabled={running||!options.length} value={pair}
            options={options.map(p=>({value:p.teacher+":"+p.student,label:candidateName(p.teacher)+" → "+candidateName(p.student)}))}
            onChange={v=>{setPair(v);setPairApproved(false);setConfirmed(null);invalidate()}}/>
          <Checkbox checked={pairApproved} disabled={!chosen||running} onChange={e=>setPairApproved(e.target.checked)}>确认此工程模型组合，仅用于合成 CPU Recipe</Checkbox>
          <Button type="primary" disabled={!chosen||!pairApproved||running} loading={busy==="confirm-pair"} onClick={()=>action("confirm-pair",async()=>{
            const c=await client.confirmPair(project,assessment.assessment_digest,chosen!.teacher,chosen!.student);
            setConfirmed(c);invalidate();
          })}>确认选型</Button>
          {confirmed&&<Alert type="success" message="已确认工程选型" description={"前往特化配方，运行计划将绑定回执："+confirmed.selection_id}/>}
        </Space>
      </>}
    </Card>}
    {page==="data"&&<Card title="本地数据导入与预览">
      <Alert type="info" message="JSONL 文件仅做结构、角色及重复检查；数据准入保持 UNKNOWN。"/>
      <Row gutter={12} className="tool-input"><Col flex="auto"><Input aria-label="数据文件" value={path} disabled={running} onChange={e=>{setPath(e.target.value);setSearchResult(null)}} placeholder="服务端已授权 JSONL 文件"/></Col>
      <Col><Select aria-label="数据角色" allowClear placeholder="全部角色" style={{width:160}} value={role} onChange={setRole} options={["FIT","DEV_SELECTION","INDEPENDENT_EVAL","RETENTION"].map(x=>({value:x,label:x}))}/></Col>
      <Col><Button type="primary" disabled={!path.trim()||running} loading={busy==="preview"} onClick={()=>action("preview",async()=>setAsset(await client.preview(project,path.trim(),role)))}>预览数据</Button></Col></Row>
      {asset&&<><Typography.Text>实际匹配 {preview?.total??"未知"} 条，最多预览 20 条</Typography.Text><Table size="small" rowKey={(r)=>text(r.id)} dataSource={preview?.rows??[]} pagination={false} scroll={{x:700}} columns={[
        {title:"角色",dataIndex:"role"},{title:"方向",dataIndex:"direction"},{title:"输入",dataIndex:"source"},{title:"参考",dataIndex:"target"}]}/>
        <details><summary>结构检查、分组与重复报告</summary><Json value={asset}/></details></>}
    </Card>}
    {page==="data"&&<Card title="数据转换 · 字段映射">
      <Alert type="info" message="导入已选择的本地 JSONL / JSON / CSV / Parquet，统一转换为 FIT 候选。不会自动准入或训练；Parquet 依赖本机后端。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}>
        <Space.Compact block><Input aria-label="候选原始文件" value={intakePath} disabled={running} onChange={e=>{setIntakePath(e.target.value);setIntakeColumns(null);setIntakeMapping({});setIntakeReport(null);setIntakeGroup(undefined);setIntakeStratum(undefined)}} placeholder="本地原始文件路径"/><Button disabled={running||!intakePath.trim()} onClick={()=>action("data-columns",async()=>{setIntakeReport(null);setIntakeColumns(await client.intake(project,"columns",{path:intakePath.trim()}))})}>读取字段</Button></Space.Compact>
        <Space wrap><Select value={intakeSchema} disabled={running} onChange={v=>{setIntakeSchema(v);setIntakeMapping({});setIntakeReport(null)}} options={[{label:"翻译",value:"translation"},{label:"指令问答",value:"instruction"}]}/>{intakeSchema==="translation"&&<Select value={intakeDirection} disabled={running} onChange={v=>{setIntakeDirection(v);setIntakeReport(null)}} options={[{label:"中→缅",value:"zh-my"},{label:"缅→中",value:"my-zh"}]}/>}</Space>
        {intakeColumns&&<>
          {(intakeSchema==="translation"?["source","target"]:["instruction","input","output"]).map(k=><Space key={k}>{k}<Select allowClear aria-label={"映射 "+k} style={{width:220}} value={intakeMapping[k]} disabled={running} onChange={v=>{setIntakeMapping(old=>{const next={...old};if(v)next[k]=v;else delete next[k];return next});setIntakeReport(null)}} options={(Array.isArray(intakeColumns.fields)?intakeColumns.fields:[]).map((c:any)=>({label:String(c.name),value:String(c.name)}))}/></Space>)}
          <Space wrap>场景组<Select allowClear style={{width:180}} value={intakeGroup} disabled={running} onChange={v=>{setIntakeGroup(v);setIntakeReport(null)}} options={(Array.isArray(intakeColumns.fields)?intakeColumns.fields:[]).map((c:any)=>({label:String(c.name),value:String(c.name)}))}/>覆盖标签<Select allowClear style={{width:180}} value={intakeStratum} disabled={running} onChange={v=>{setIntakeStratum(v);setIntakeReport(null)}} options={(Array.isArray(intakeColumns.fields)?intakeColumns.fields:[]).map((c:any)=>({label:String(c.name),value:String(c.name)}))}/></Space>
          <Button disabled={running} onClick={()=>action("data-map",async()=>setIntakeReport(await client.intake(project,"map",{path:intakePath.trim(),schema_type:intakeSchema,mapping:intakeMapping,direction:intakeSchema==="translation"?intakeDirection:null,group_field:intakeGroup??null,stratum_field:intakeStratum??null,expected_source:intakeColumns.source_sha256})))}>预览映射与错误</Button>
          {intakeReport&&<><Typography.Text>接受 {text(intakeReport.accepted)} / {text(intakeReport.rows)} 条</Typography.Text><details open><summary>转换预览及拒绝原因</summary><Json value={intakeReport}/></details>
          <Button disabled={running||!Number(intakeReport.accepted)||intakeReport.state==="CANDIDATE_SAVED"} onClick={()=>action("data-convert",async()=>{const r=await client.intake(project,"convert",{path:intakePath.trim(),schema_type:intakeSchema,mapping:intakeMapping,direction:intakeSchema==="translation"?intakeDirection:null,group_field:intakeGroup??null,stratum_field:intakeStratum??null,expected_source:intakeReport.source_sha256,expected_mapping:intakeReport.mapping_id});setIntakeReport(r);setDemandExisting(String(r.candidate_path));setPath(String(r.candidate_path))})}>保存候选并供 Dataset Factory 复用</Button></>}
        </>}
      </Space>
    </Card>}
    {page==="data"&&<Card title="领域知识资料检索">
      <Alert type="info" message="本地 TXT / Markdown 资料按字符分块检索；结果带来源与位置，不自动发送给教师。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}><Input aria-label="知识资料路径" value={knowledgePath} disabled={running} onChange={e=>{setKnowledgePath(e.target.value);setKnowledgeReport(null)}} placeholder="已授权的 UTF-8 文档路径"/>
      <Input.TextArea aria-label="知识检索查询" value={knowledgeQuery} maxLength={4096} disabled={running} onChange={e=>{setKnowledgeQuery(e.target.value);setKnowledgeReport(null)}}/>
      <Button disabled={running||!knowledgePath.trim()||!knowledgeQuery.trim()} onClick={()=>action("knowledge-search",async()=>setKnowledgeReport(await client.intake(project,"knowledge-search",{path:knowledgePath.trim(),query:knowledgeQuery})))}>检索知识片段</Button>
      {knowledgeReport&&<Table size="small" rowKey="chunk_id" dataSource={Array.isArray(knowledgeReport.results)?knowledgeReport.results:[]} pagination={false} columns={[{title:"知识片段",dataIndex:"text"},{title:"位置",dataIndex:"start"},{title:"相似度",dataIndex:"score"}]}/>}</Space>
    </Card>}
    {page==="data"&&<Card title="FIT 数据质量">
      <Space wrap><Select value={qualitySchema} onChange={setQualitySchema} disabled={running} options={[{value:"translation",label:"翻译"},{value:"instruction",label:"指令问答"}]}/><Typography.Text type="secondary">使用上方指定的标准化 FIT JSONL 文件</Typography.Text></Space>
      {path.trim()&&<QualityPanel key={project+":"+path+":"+qualitySchema} project={project} client={client} source={{path:path.trim(),schema_type:qualitySchema}} disabled={running} onSaved={p=>setDemandExisting(p)}/>}
    </Card>}
    {page==="data"&&<Card title="数据资产与版本管理"><DatasetRegistryPanel key={project} project={project} client={client} suggestedPath={path||demandExisting} disabled={running} onUse={p=>{setPath(p);setDemandExisting(p)}}/></Card>}
    {page==="data"&&<Card title="公开数据源发现">
      <Alert type="info" message="只查询公开元数据；不下载语料、不使用凭据。语言标签、许可与版本是候选信息，不能代替导入和质量核验。"/>
      <Space wrap className="tool-input">
        <Select aria-label="数据源" value={sourceProvider} disabled={running} onChange={v=>{setSourceProvider(v);setSourceQuery(v==="huggingface"?"flores_plus":"");setDiscovery(null)}} options={[{value:"huggingface",label:"Hugging Face"},{value:"opus",label:"OPUS"}]}/>
        <Input aria-label="数据源关键词" value={sourceQuery} disabled={running} maxLength={128} onChange={e=>{setSourceQuery(e.target.value);setDiscovery(null)}} placeholder="数据集或语料名称"/>
        <Input aria-label="源语言" value={sourceLang} disabled={running} maxLength={8} onChange={e=>{setSourceLang(e.target.value);setDiscovery(null)}} style={{width:100}}/>
        <Input aria-label="目标语言" value={targetLang} disabled={running} maxLength={8} onChange={e=>{setTargetLang(e.target.value);setDiscovery(null)}} style={{width:100}}/>
        <Button type="primary" disabled={running||!sourceLang.trim()||!targetLang.trim()||(sourceProvider==="huggingface"&&!sourceQuery.trim())} loading={busy==="discover"} onClick={()=>action("discover",async()=>{setDiscovery(null);setDiscovery(await client.discoverData(project,sourceProvider,sourceQuery.trim(),sourceLang.trim(),targetLang.trim()))})}>查找数据源</Button>
      </Space>
      {discovery&&<><Typography.Text>返回 {text(discovery.returned)} 个元数据候选</Typography.Text>
        <Table size="small" rowKey={r=>text(r.id)+":"+text(r.revision)} dataSource={Array.isArray(discovery.results)?discovery.results:[]} pagination={false} scroll={{x:850}} columns={[
          {title:"数据集",dataIndex:"id"},{title:"版本",dataIndex:"revision",ellipsis:true},{title:"语言匹配",dataIndex:"language_pair"},{title:"许可标签",dataIndex:"license_tags",render:v=>Array.isArray(v)&&v.length?v.join(", "):"待确认"},{title:"访问",dataIndex:"access"},{title:"句对数",dataIndex:"pair_count"}]}/>
        <details><summary>候选导入计划及缺口</summary><Json value={discovery}/></details></>}
    </Card>}
    {page==="data"&&<Card title="FIT 语料检索">
      <Alert type="info" message="仅检索上方指定的 FIT-only JSONL 文件。CPU 字符级 BM25，无模型加载或网络访问；结果仅供候选示例参考。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}>
        <Select aria-label="检索方向" value={searchDirection} disabled={running} onChange={v=>{setSearchDirection(v);setSearchResult(null)}} options={[{value:"zh-my",label:"中→缅"},{value:"my-zh",label:"缅→中"}]}/>
        <Input.TextArea aria-label="检索文本" value={searchQuery} disabled={running} maxLength={4096} onChange={e=>{setSearchQuery(e.target.value);setSearchResult(null)}} placeholder="输入相似示例查询文本"/>
        <Button disabled={running||!path.trim()||!searchQuery.trim()} loading={busy==="fit-search"} onClick={()=>action("fit-search",async()=>{setSearchResult(null);setSearchResult(await client.searchFit(project,path.trim(),searchQuery,searchDirection))})}>检索 FIT 示例</Button>
        {searchResult&&<><Typography.Text>匹配 {text(searchResult.matched_rows)} 条（最多展示 5 个不同场景组）</Typography.Text>
        <Table size="small" rowKey={r=>text(r.id)} dataSource={Array.isArray(searchResult.results)?searchResult.results:[]} pagination={false} scroll={{x:600}} columns={[{title:"源文本",dataIndex:"source"},{title:"参考文本",dataIndex:"target"},{title:"相似分数",dataIndex:"score"}]}/>
        <details><summary>检索身份与来源记录</summary><Json value={searchResult}/></details></>}
      </Space>
    </Card>}
    {page==="recipes"&&<Card title="Small Model Specialization Studio · 目标规划">
      <Alert type="info" message="规则优先推荐路线；仅生成规划，不加载模型、不调用教师、不授权执行。实际资源与模型兼容性需验证。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}>
        <Input aria-label="特化领域" value={studioDomain} placeholder="领域或任务，如中缅翻译" maxLength={120} disabled={running} onChange={e=>{setStudioDomain(e.target.value);setStudioProposal(null)}}/>
        <Space.Compact block><Input aria-label="规划模型目录" placeholder="可选：本地授权完整模型目录" value={studioModelPath} disabled={running} onChange={e=>{setStudioModelPath(e.target.value);setStudioProposal(null)}}/><Button disabled={running||!modelPath.trim()} onClick={()=>{setStudioModelPath(modelPath);setStudioProposal(null)}}>使用已选模型</Button></Space.Compact>
        <Checkbox.Group value={studioGoals} disabled={running} onChange={v=>{setStudioGoals(v as string[]);setStudioProposal(null)}} options={[{label:"增强领域能力",value:"domain_quality"},{label:"减少参数量",value:"parameter_reduction"},{label:"减少部署体积",value:"deployment_size"}]}/>
        <Space wrap>教师 <Select value={studioTeacher} disabled={running} onChange={v=>{setStudioTeacher(v);setStudioProposal(null)}} options={[{label:"DeepSeek Flash",value:"deepseek-flash"},{label:"本地教师",value:"local"},{label:"不使用教师",value:"none"}]}/></Space>
        <Row gutter={[12,12]}>
          <Col xs={12} md={6}>原始参数（百万）<InputNumber min={1} value={studioBase} onChange={v=>{setStudioBase(v);setStudioProposal(null)}} disabled={running} style={{width:"100%"}}/></Col>
          <Col xs={12} md={6}>目标参数（百万）<InputNumber min={1} value={studioTarget} onChange={v=>{setStudioTarget(v);setStudioProposal(null)}} disabled={running} style={{width:"100%"}}/></Col>
          <Col xs={12} md={6}>部署体积（MiB）<InputNumber min={1} value={studioSize} onChange={v=>{setStudioSize(v);setStudioProposal(null)}} disabled={running} style={{width:"100%"}}/></Col>
          <Col xs={12} md={6}>可用内存/显存（MiB）<InputNumber min={1} value={studioMemory} onChange={v=>{setStudioMemory(v);setStudioProposal(null)}} disabled={running} style={{width:"100%"}}/></Col>
        </Row>
        <Button type="primary" disabled={running||!studioDomain.trim()||studioGoals.length===0} onClick={()=>action("studio-proposal",async()=>{setDerivedDemand(null);setStudioProposal(null);setStudioAdvice(null);setStudioModelAdvice(null);const r=await client.studioExperience(project,{domain:studioDomain.trim(),goals:studioGoals,teacher:studioTeacher,model_path:studioModelPath.trim()||null,base_parameters:studioBase===null?null:Math.round(studioBase*1e6),target_parameters:studioTarget===null?null:Math.round(studioTarget*1e6),target_bytes:studioSize===null?null:Math.round(studioSize*1048576),available_bytes:studioMemory===null?null:Math.round(studioMemory*1048576)});setStudioProposal(r.proposal as Record<string,unknown>);setStudioAdvice(r.advice as Record<string,unknown>);setStudioModelAdvice((r.model_advice as Record<string,unknown>|undefined)??null)})}>规划特化路线</Button>
        {studioProposal&&<><Table size="small" rowKey="index" dataSource={Array.isArray(studioModelAdvice?.steps)?studioModelAdvice.steps:Array.isArray(studioProposal.steps)?studioProposal.steps:[]} pagination={false} columns={[{title:"方法",dataIndex:"method"},{title:"类别",dataIndex:"family"},{title:"状态",dataIndex:"state"},{title:"候选后端 / 限制",render:(_,r)=><>{text(r.candidate_route)}<div>{text(r.reason)}</div></>}]}/><details open><summary>数据需求及前置条件</summary><Json value={studioProposal}/></details>
          {studioModelAdvice&&<details open><summary>实际模型头部分析与后端建议（不可执行）</summary><Json value={studioModelAdvice}/></details>}
          {studioAdvice&&<><Typography.Title level={5}>相关历史经验（含负结果）</Typography.Title><ExperienceTable records={Array.isArray(studioAdvice.records)?studioAdvice.records:[]}/></>}
          <Space wrap><Select aria-label="数据需求模板" value={demandPreset} onChange={v=>{setDemandPreset(v);setDerivedDemand(null)}} options={[{label:"双向中缅翻译",value:"translation"},{label:"领域指令问答",value:"instruction"}]}/>覆盖倍率 <InputNumber min={1} max={100} value={demandScale} onChange={v=>{setDemandScale(v??1);setDerivedDemand(null)}}/>
          <Button disabled={running} onClick={()=>action("derive-demand",async()=>setDerivedDemand(await client.deriveDemand(project,{domain:studioProposal.domain,preset:demandPreset,directions:demandPreset==="translation"?["zh-my","my-zh"]:[null],scale:demandScale,proposal:studioProposal})))}>派生数据建设需求</Button></Space>
          {derivedDemand&&<><details open><summary>训练、校准及评价数据要求</summary><Json value={derivedDemand}/></details>
          {derivedDemand.generation!==null&&<Button disabled={running} onClick={()=>action("demand-to-builder",async()=>{const g=derivedDemand.generation as Record<string,unknown>;rememberBuilder(await client.datasetDemand(project,g))})}>创建候选生成计划（在数据生成页查看）</Button>}</>}
        </>}
      </Space>
    </Card>}
    {page==="recipes"&&<StudioConfigPanel key={"studio-cfg-"+project} project={project} tools={client} disabled={running}/>}
    {page==="recipes"&&<MethodPanel project={project} client={client} disabled={running}/>}
    {page==="artifacts"&&<><ArtifactPanel project={project} client={client} disabled={running} onUse={p=>{setStudioModelPath(p);setStudioProposal(null)}}/><ExperiencePanel project={project} client={client} disabled={running}/></>}
    {(page==="recipes"||page==="runs")&&<Card title="特化配方与工程运行计划">
      <Alert type="warning" showIcon message="工程验证模式" description="仅运行服务内置微型合成 CPU 模型与数据，不使用上面浏览的真实资产。所选模型、GPU、领域质量仍未验证。"/>
      <Space wrap className="tool-input">
        <Button disabled={running} onClick={()=>action("recipe",async()=>setRecipe(await client.recipe()))}>查看默认教师辅助 LoRA</Button>
        <Button disabled={!raw.trim()||running} onClick={()=>action("recipe",async()=>setRecipe(await client.recipe(raw.trim())))}>校验导入配方</Button>
      </Space>
      <Input.TextArea aria-label="自定义 Recipe JSON" disabled={running} rows={3} value={raw} onChange={e=>{setRaw(e.target.value);invalidate()}} placeholder="可选：导入声明式 Recipe JSON；留空使用默认配方"/>
      {!raw.trim()&&<Row gutter={[12,12]} className="tool-input">
        <Col xs={12} md={6}>LoRA Rank<InputNumber aria-label="LoRA Rank" min={1} max={8} disabled={running} value={rank} onChange={v=>{setRank(v??4);invalidate()}} style={{width:"100%"}}/></Col>
        <Col xs={12} md={6}>训练步数<InputNumber aria-label="训练步数" min={2} max={4} disabled={running} value={steps} onChange={v=>{setSteps(v??4);invalidate()}} style={{width:"100%"}}/></Col>
        <Col xs={12} md={6}>生成 Token 上限<InputNumber aria-label="生成 Token 上限" min={2} max={8} disabled={running} value={tokens} onChange={v=>{setTokens(v??4);setConfirmed(null);setAssessment(null);setPair(undefined);setPairApproved(false);invalidate()}} style={{width:"100%"}}/></Col>
        <Col xs={12} md={6}>学习率<InputNumber aria-label="学习率" min={.000001} max={.01} step={.0001} disabled={running} value={lr} onChange={v=>{setLr(v??.0001);invalidate()}} style={{width:"100%"}}/></Col>
      </Row>}
      {confirmed&&<Alert type="success" message="当前计划将绑定已确认工程选型" description={confirmed.selection_id} action={<Button size="small" disabled={running} onClick={()=>{setConfirmed(null);setPairApproved(false);invalidate()}}>清除绑定</Button>}/>}
      {recipe&&<details><summary>实际配方校验结果</summary><Json value={recipe}/></details>}
      <Space wrap className="tool-input"><Button type="primary" disabled={running} loading={busy==="plan"} onClick={()=>action("plan",async()=>{
        const input=inputs();const p=await client.plan(project,input);setPlan(p);setPlanInput(input);setApproved(false);requestKey.current=null
      })}>生成运行计划</Button>{plan&&<Tag color="success">服务预检 READY</Tag>}</Space>
      {plan&&<><Descriptions size="small" column={1} items={[{key:"id",label:"计划 ID",children:plan.plan_id},{key:"stage",label:"实际阶段",children:plan.stages.join(" → ")}]}/>
      <Checkbox checked={approved} disabled={running} onChange={e=>setApproved(e.target.checked)}>我确认执行微型合成 CPU 工程测试（不下载模型）</Checkbox>
      <div className="tool-input"><Button type="primary" disabled={!approved||running||!planInput} loading={busy==="start"} onClick={()=>action("start",async()=>{
        requestKey.current??=crypto.randomUUID();remember(await client.start(project,planInput!,requestKey.current,plan.plan_id))
      })}>启动工程验证</Button></div></>}
      {busy==="start"&&<Alert type="info" message="服务正在同步执行原生工具链；返回实际运行 ID 后展示阶段结果。" description="当前接口不提供启动期间的实时进度；不会模拟百分比。"/>}
    </Card>}
    {page==="generation"&&<DatasetStudioPanel key={"dfs-"+project} project={project} tools={client} factory={factory} disabled={running}/>}
    {page==="generation"&&<Card title="Dataset Factory · DeepSeek 数据集工厂（旧版）">
      <Alert type="info" message="默认 DeepSeek Flash；生成合成 FIT 候选，不生成盲测数据。计划不调用 API，每批执行须确认，可能产生费用。"/>
      <Space direction="vertical" style={{width:"100%",marginTop:12}}>
        <Input aria-label="生成领域" placeholder="领域，例如旅游、客服、教育" maxLength={120} disabled={running} value={builderInput.domain} onChange={e=>setBuilderInput(v=>({...v,domain:e.target.value}))}/>
        <Input.TextArea aria-label="数据生成要求" placeholder="任务、场景、数据分布和质量要求" maxLength={3000} disabled={running} value={builderInput.brief} onChange={e=>setBuilderInput(v=>({...v,brief:e.target.value}))}/>
        <Checkbox checked={demandMode} disabled={running} onChange={e=>setDemandMode(e.target.checked)}>需求驱动模式（按现有覆盖缺口分配生成任务）</Checkbox>
        <Space wrap><Select aria-label="数据格式" value={builderInput.schema_type} disabled={running} onChange={v=>setBuilderInput(x=>({...x,schema_type:v}))} options={[{value:"translation",label:"中缅翻译"},{value:"instruction",label:"通用指令 SFT"}]}/>
        {!demandMode&&builderInput.schema_type==="translation"&&<Select aria-label="生成方向" value={builderInput.direction} disabled={running} onChange={v=>setBuilderInput(x=>({...x,direction:v}))} options={[{value:"zh-my",label:"中→缅"},{value:"my-zh",label:"缅→中"}]}/>}
        {demandMode?"新增候选上限":"总条数"} <InputNumber min={1} max={80} disabled={running} value={builderInput.count} onChange={v=>setBuilderInput(x=>({...x,count:v??10}))}/>
        每批 <InputNumber min={1} max={8} disabled={running} value={builderInput.batch_size} onChange={v=>setBuilderInput(x=>({...x,batch_size:v??4}))}/>
        输出 token <InputNumber min={256} max={4096} disabled={running} value={builderInput.max_tokens} onChange={v=>setBuilderInput(x=>({...x,max_tokens:v??2048}))}/>
        </Space>
        {demandMode&&<>
          <Input aria-label="Recipe 引用" value={demandRecipe} disabled={running} onChange={e=>setDemandRecipe(e.target.value)} placeholder="Recipe 标识或版本"/>
          <Input aria-label="现有 FIT 文件" value={demandExisting} disabled={running} onChange={e=>setDemandExisting(e.target.value)} placeholder="可选：已有 FIT-only JSONL，带 factory_stratum 标签"/>
          <Input.TextArea aria-label="领域覆盖需求 JSON" value={demandStrata} disabled={running} onChange={e=>setDemandStrata(e.target.value)} rows={5}/>
          <Typography.Text type="secondary">每个需求包含 id、description、direction、target_groups。通用指令的 direction 为 null。现有语料仅在本地计数及去重，不上传给教师。</Typography.Text>
          <Typography.Text strong>生成方法组合</Typography.Text>
          <Checkbox.Group value={generationMethods} disabled={running} onChange={v=>{setGenerationMethods(v as string[]);setContextAllowed(false)}} options={[{label:"Self-Instruct",value:"self_instruct"},{label:"种子扩展",value:"seed_expand"},{label:"知识依据生成",value:"grounded"},{label:"困难样本",value:"hard_cases"},{label:"数据增强",value:"augment"}]}/>
          {generationMethods.includes("seed_expand")&&<Input aria-label="FIT 种子文件" value={seedPath} disabled={running} onChange={e=>{setSeedPath(e.target.value);setContextAllowed(false)}} placeholder="明确选择 FIT-only JSONL 种子"/>}
          {generationMethods.includes("grounded")&&<><Input aria-label="知识依据文档" value={groundingPath} disabled={running} onChange={e=>{setGroundingPath(e.target.value);setContextAllowed(false)}} placeholder="明确选择 TXT / Markdown 知识文档"/><Input aria-label="知识依据查询" value={groundingQuery} disabled={running} onChange={e=>{setGroundingQuery(e.target.value);setContextAllowed(false)}} placeholder="检索知识依据的主题"/></>}
          {(generationMethods.includes("seed_expand")||generationMethods.includes("grounded"))&&<Checkbox checked={contextAllowed} disabled={running} onChange={e=>setContextAllowed(e.target.checked)}>允许将明确选择的少量 FIT 示例 / 知识片段纳入教师请求；仅创建计划，不立即发送</Checkbox>}
          <Typography.Text type="secondary">偏好对、独立评价及校准数据不在当前 SFT 生成路线中。</Typography.Text>
        </>}
        <Button type="primary" disabled={running||!builderInput.domain.trim()||!builderInput.brief.trim()} onClick={()=>action("dataset-plan",async()=>{
          if(demandMode){const strata=JSON.parse(demandStrata);rememberBuilder(await client.datasetDemand(project,{domain:builderInput.domain,brief:builderInput.brief,schema_type:builderInput.schema_type,recipe_ref:demandRecipe,strata,budget:builderInput.count,batch_size:builderInput.batch_size,max_tokens:builderInput.max_tokens,existing_path:demandExisting.trim()||null,methods:generationMethods,seed_path:generationMethods.includes("seed_expand")?seedPath.trim():null,knowledge_path:generationMethods.includes("grounded")?groundingPath.trim():null,knowledge_query:generationMethods.includes("grounded")?groundingQuery.trim():null,include_context:(generationMethods.includes("seed_expand")||generationMethods.includes("grounded"))&&contextAllowed}))}
          else rememberBuilder(await client.datasetPlan(project,{...builderInput,direction:builderInput.schema_type==="translation"?builderInput.direction:null}));
        })}>创建生成计划</Button>
        <Space.Compact block><Input aria-label="数据生成计划 ID" value={builderId} disabled={running} onChange={e=>{setBuilderId(e.target.value);setBuilder(null);setBuilderApproved(false)}}/><Button disabled={running||!builderId.trim()} onClick={()=>action("dataset-status",async()=>rememberBuilder(await client.datasetStatus(project,builderId.trim())))}>恢复/查询计划</Button></Space.Compact>
        {builder&&<>
          <Typography.Text>状态：{text(builder.state)} · 已接受 {text(builder.accepted)} 条 · 服务端远程配置 {builder.remote_configured?"已启用":"未启用"}</Typography.Text>
          <Typography.Text type="secondary">执行的是已保存计划；修改上方表单后请重新创建计划。生成结果仍需语义质量检查。</Typography.Text>
          {Array.isArray(builder.preview)&&builder.preview.length>0&&<details open><summary>实际候选预览（最多 5 条）</summary><Json value={builder.preview}/></details>}
          {Number(builder.accepted)>0&&<QualityPanel key={project+":"+String(builder.plan_id)+":"+String(builder.accepted)} project={project} client={client} source={{plan_id:String(builder.plan_id),schema_type:String((builder.spec as Record<string,unknown>)?.schema)}} disabled={running} onSaved={p=>setDemandExisting(p)}/>}

          {builder.state==="FINISHED"&&Array.isArray(builder.coverage)&&<IterationPanel key={project+":"+String(builder.plan_id)} project={project} client={client} plan={builder} existingPath={demandExisting} disabled={running} onSaved={p=>setDemandExisting(p)} onNext={rememberBuilder}/>}
          {Array.isArray(builder.coverage)&&<Table size="small" rowKey="id" dataSource={builder.coverage} pagination={false} scroll={{x:650}} columns={[{title:"需求",dataIndex:"id"},{title:"目标",dataIndex:"target_groups"},{title:"已有",dataIndex:"existing_groups"},{title:"计划新增",dataIndex:"planned"},{title:"已生成",dataIndex:"generated_candidates"},{title:"剩余缺口",dataIndex:"remaining_gap"}]}/>}
          <Space>每次执行批次 <InputNumber min={1} max={4} disabled={running} value={windowSize} onChange={v=>{setWindowSize(v??1);setBuilderApproved(false)}}/></Space>
          <Checkbox checked={builderApproved} disabled={running||builder.remote_configured!==true||typeof builder.next_batch!=="number"} onChange={e=>setBuilderApproved(e.target.checked)}>确认执行最多 {windowSize} 批 DeepSeek 请求（可能产生费用，含已选择的上下文时将发送对应片段）</Checkbox>
          <Space wrap><Button type="primary" disabled={running||!builderApproved||builder.remote_configured!==true||typeof builder.next_batch!=="number"} onClick={()=>action("dataset-advance",async()=>rememberBuilder(await client.datasetWindow(project,String(builder.plan_id),Number(builder.next_batch),windowSize)))}>执行生成批次</Button>
          <Button disabled={running||Number(builder.accepted)<=0} onClick={()=>action("dataset-export",async()=>{const r=await client.datasetExport(project,String(builder.plan_id));if(typeof r.jsonl!=="string")throw Error("无效 JSONL");const u=URL.createObjectURL(new Blob([r.jsonl],{type:"application/x-ndjson"}));const a=document.createElement("a");a.href=u;a.download=String(r.plan_id)+".jsonl";a.click();URL.revokeObjectURL(u)})}>导出候选 JSONL</Button></Space>
          <details><summary>计划、批次结果和教师回执</summary><Json value={builder}/></details>
        </>}
      </Space>
    </Card>}
    {page==="runs"&&<RunWorkbenchPanel key={"run-wb-"+project} project={project} tools={client}/>}
    {page==="runs"&&<SixDirectionPanel key={"sd-run-"+project} project={project} tools={client}/>}
    {page==="evaluation"&&<SixDirectionPanel key={"sd-eval-"+project} project={project} tools={client}/>}
    {["runs","generation","evaluation","artifacts"].includes(page)&&<Card title={page==="runs"?"运行状态与日志":"实际运行产物"}>
      <Space.Compact block><Input aria-label="运行 ID" value={runId} onChange={e=>{setRunId(e.target.value);setRun(null);setResult(null)}} placeholder="已有运行 ID"/>
      <Button disabled={!runId.trim()||running} loading={busy==="status"} onClick={()=>action("status",async()=>remember(await client.status(runId.trim())))}>查询运行</Button></Space.Compact>
      {!run?<Empty description="尚无运行记录；先在特化配方中创建计划并执行"/>:<>
      <Space wrap className="tool-input"><Tag color={run.state==="COMPLETE"?"success":run.state==="FAILED"?"error":"default"}>{run.state}</Tag>
      <Typography.Text>{run.detail||"服务未返回附加说明"}</Typography.Text>
      <Button danger disabled={running||!["QUEUED","RUNNING"].includes(run.state)} onClick={()=>action("cancel",async()=>remember(await client.cancel(run.id)))}>请求取消</Button></Space>
      <Typography.Paragraph>已持久化阶段：{run.stages.length}{plan&&plan.plan_id===run.plan_id?" / "+plan.stages.length:""}</Typography.Paragraph>
      {plan&&plan.plan_id===run.plan_id&&<Progress percent={Math.round(100*run.stages.length/plan.stages.length)} status={run.state==="FAILED"?"exception":"normal"}/>}
      <Table rowKey="stage_id" size="small" dataSource={shown} pagination={false} columns={[{title:"阶段",dataIndex:"stage_id"},
        {title:"证据",render:(_,s)=><Typography.Text ellipsis style={{maxWidth:180}}>{text(s.receipt.sha256)}</Typography.Text>},
        {title:"操作",render:(_,s)=><Button type="link" disabled={running} onClick={()=>action("stage",async()=>setResult(await client.stage(run.id,s.stage_id)))}>查看实际结果</Button>}]}/>
      {result&&<Card size="small" title={result.stage_id+" · 已校验产物"}><Json value={result.result}/></Card>}
      {page==="runs"&&<><Divider>实际事件</Divider><Table rowKey="sequence" size="small" dataSource={run.events} pagination={false} columns={[{title:"序号",dataIndex:"sequence"},{title:"事件",dataIndex:"kind"},{title:"详情",render:(_,e)=>text(e.detail)}]}/>
      <Typography.Paragraph type="secondary">内部原生检查点恢复已验证；外部中断运行的跨进程续跑接口尚未提供。</Typography.Paragraph></>}
      </>}
    </Card>}
  </Space>
}
