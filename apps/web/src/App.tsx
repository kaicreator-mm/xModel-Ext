import {useEffect,useRef,useState} from "react";
import {Alert,Button,Card,Col,ConfigProvider,Empty,Form,Input,Layout,Menu,Row,Select,Space,Spin,Tag,Typography} from "antd";
import {httpClient,factoryClient,toolClient,type ChatView,type ObjectiveRecord,type ProjectInput,type Workspace,type WorkspaceClient,type FactoryClient,type ToolClient} from "./api.ts";
import {ElementChat,ElementDag,ElementList,type DeMessage,type DeTask} from "./elements/index.tsx";
import {studioHash,studioPages,type StudioRoute} from "./route.ts";
import {parseStudioRouteWithLegacy,canonicalizeRouteUrl} from "./home/routeContinuation.ts";
import {ObjectiveSummaryDashboard} from "./home/ObjectiveSummaryDashboard.tsx";
import {ToolWorkspace} from "./ToolWorkspace.tsx";
import {EnvironmentPanel} from "./environments/index.ts";
import {ModelsPage} from "./models/ModelsPage.tsx";
import {DatasetsPage} from "./datasets/index.ts";
import {createExchangeHttpClient,ExchangePanel} from "./exchange/index.ts";
import {ExperienceAdvisorPanel,TemplateDesignerPanel} from "./templates/index.ts";

const pageLabels:Record<string,string>={
  home:"工作台",models:"模型库",datasets:"数据集",templates:"训练模板",plans:"执行计划",environments:"训练环境",settings:"设置",legacy:"旧版工具",
};
const pageDescriptions:Record<string,string>={
  home:"查看目标、当前资源、阻塞和下一步；从已有资产或对话继续。",
  models:"搜索、导入并追溯基础模型、Adapter、量化和检查点。",
  datasets:"导入、检查、映射、准入并回看具体文件和修复历史。",
  templates:"以统一 Chat 和表单创建训练、评测方式与可执行模板。",
  plans:"查看计划图、任务输入输出、日志、尝试和恢复动作。",
  environments:"核对实际设备能力、队列、租约和资源测量。",
  settings:"只管理连接引用；密钥保存在服务端配置，不进入浏览器或版本库。",
  legacy:"保留 R4.5/R5 的工具、研究视图和旧深链。",
};
const defaultClient=httpClient();
const defaultTools=toolClient();
const defaultFactory=factoryClient();
const defaultExchange=createExchangeHttpClient();
const initialRoute=()=>typeof window==="undefined"?{page:"home",project:null,legacyPage:"projects"} as StudioRoute:parseStudioRouteWithLegacy(window.location.hash,window.location.search);
type ObjectiveLoadState={projectId:string|null;record:ObjectiveRecord|null;error:string|null;loading:boolean};

export function App({client=defaultClient,tools=defaultTools,factory=defaultFactory}:{client?:WorkspaceClient;tools?:ToolClient;factory?:FactoryClient}){
  const [route,setRoute]=useState<StudioRoute>(initialRoute);
  const [workspace,setWorkspace]=useState<Workspace|null>(null);
  const [selected,setSelected]=useState<string|null>(route.project);
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState<string|null>(null);
  const [creating,setCreating]=useState(false);
  const [saving,setSaving]=useState(false);
  const [objState,setObjState]=useState<ObjectiveLoadState>({projectId:null,record:null,error:null,loading:false});
  const [messages,setMessages]=useState<DeMessage[]>([]);
  const [draft,setDraft]=useState<ChatView["draft"]>(null);
  const [proposalText,setProposalText]=useState("{}");
  const [form]=Form.useForm<ProjectInput>();
  const latest=useRef(0);
  const objectiveEpoch=useRef(0);
  const chatEpoch=useRef(0);
  const currentIdRef=useRef<string|null>(null);
  const [revision,reload]=useState(0);

  function applyWindowLocation(){
    if(typeof window==="undefined")return;
    const norm=canonicalizeRouteUrl(window.location.hash,window.location.search);
    if(norm!==null)window.history.replaceState(null,"",window.location.pathname+norm);
    const next=parseStudioRouteWithLegacy(window.location.hash,window.location.search);
    setRoute(next);setSelected(prev=>next.project??prev);
  }
  function navigate(page:StudioRoute["page"],project=selected,legacyPage=route.legacyPage){
    const next={page,project,legacyPage};
    setRoute(next);
    if(typeof window!=="undefined"){
      const targetHash=studioHash(next);
      // Preserve window.location.search (history/search retention); explicit hash route wins
      // over legacy ?page= via parseStudioRouteWithLegacy hash-first precedence.
      if(window.location.hash!==targetHash)window.location.hash=targetHash;
    }
  }
  useEffect(()=>{
    applyWindowLocation();
    const listener=()=>applyWindowLocation();
    window.addEventListener("hashchange",listener);
    window.addEventListener("popstate",listener);
    return()=>{window.removeEventListener("hashchange",listener);window.removeEventListener("popstate",listener)};
  },[]);
  useEffect(()=>{
    const epoch=++latest.current;
    const abort=new AbortController();
    setLoading(true);setError(null);
    client.workspace(abort.signal).then(value=>{
      if(epoch!==latest.current||abort.signal.aborted)return;
      setWorkspace(value);
      setSelected(old=>{
        const requested=old&&value.projects.some(p=>p.id===old)?old:null;
        return requested??(value.projects.length===1?value.projects[0].id:null);
      });
    }).catch((e:unknown)=>{
      if(epoch!==latest.current||abort.signal.aborted)return;
      setWorkspace(null);setSelected(null);setError(e instanceof Error?e.message:"无法连接应用服务");
    }).finally(()=>{if(epoch===latest.current&&!abort.signal.aborted)setLoading(false)});
    return()=>abort.abort();
  },[client,revision]);
  const missingRouteProject=route.project&&workspace&&!workspace.projects.some(p=>p.id===route.project)?route.project:null;
  const current=missingRouteProject?null:(workspace?.projects.find(p=>p.id===selected)??null);
  useEffect(()=>{currentIdRef.current=current?.id??null;},[current?.id]);
  const objective:ObjectiveRecord|null=(current&&objState.projectId===current.id&&objState.record&&objState.record.project_id===current.id&&!objState.error)?objState.record:null;
  const objectiveError=current&&objState.projectId===current.id?objState.error:null;
  const objectiveLoading=Boolean(current&&(objState.projectId!==current.id||objState.loading));
  useEffect(()=>{
    const epoch=++objectiveEpoch.current;
    const abort=new AbortController();
    const targetId=current?.id??null;
    // Switch/clear immediately so A's objective can never render or be PUT to B.
    setObjState({projectId:targetId,record:null,error:null,loading:Boolean(targetId)});
    if(!targetId||!client.objective){
      setObjState({projectId:targetId,record:null,error:null,loading:false});
      return()=>abort.abort();
    }
    client.objective(targetId,"default",abort.signal).then(value=>{
      if(epoch!==objectiveEpoch.current||abort.signal.aborted)return;
      if(!value||value.project_id!==targetId){
        setObjState({projectId:targetId,record:null,error:"目标响应 project_id 与请求项目不一致（跨项目拒绝展示）",loading:false});
        return;
      }
      setObjState({projectId:targetId,record:value,error:null,loading:false});
    }).catch((e:unknown)=>{
      if(epoch!==objectiveEpoch.current||abort.signal.aborted)return;
      setObjState({projectId:targetId,record:null,error:e instanceof Error?e.message:"目标读取失败",loading:false});
    });
    return()=>abort.abort();
  },[current?.id,client,revision]);
  useEffect(()=>{
    const epoch=++chatEpoch.current;
    const abort=new AbortController();
    const targetId=current?.id??null;
    setMessages([]);setDraft(null);
    if(!targetId||!client.chatView)return()=>abort.abort();
    client.chatView(targetId,"objective",abort.signal).then(value=>{
      if(epoch!==chatEpoch.current||abort.signal.aborted||value.project_id!==targetId)return;
      setMessages(value.messages);setDraft(value.draft);setProposalText(JSON.stringify(value.draft?.proposal??{},null,2));
    }).catch(()=>{if(epoch===chatEpoch.current&&!abort.signal.aborted){setMessages([]);setDraft(null)}});
    return()=>abort.abort();
  },[current?.id,client,revision]);

  async function create(values:ProjectInput){
    if(!workspace||loading||creating)return;
    setCreating(true);setError(null);
    try{
      const project=await client.createProject({name:values.name.trim(),domain:values.domain.trim()});
      setWorkspace(value=>value?{...value,projects:[...value.projects.filter(p=>p.id!==project.id),project]}:value);
      setSelected(project.id);form.resetFields();navigate("home",project.id);
    }catch(e){setError(e instanceof Error?e.message:"创建失败")}
    finally{setCreating(false)}
  }
  async function saveObjective(){
    const pid=current?.id??null;
    if(!pid||!objective||objective.project_id!==pid||objState.projectId!==pid||objState.loading||objState.error||!client.saveObjective||saving)return;
    const epochAtSave=objectiveEpoch.current;
    setSaving(true);setError(null);
    try{
      const saved=await client.saveObjective(pid,"default",{...objective.objective,
        ...(objective.revision>0?{expected_revision:objective.revision}:{})});
      // Late save response after project switch must not write into another project's state.
      if(objectiveEpoch.current!==epochAtSave||currentIdRef.current!==pid)return;
      if(!saved||saved.project_id!==pid){
        setObjState({projectId:pid,record:null,error:"保存响应 project_id 与当前项目不一致（未采纳）",loading:false});
        return;
      }
      setObjState({projectId:pid,record:saved,error:null,loading:false});
    }catch(e){
      if(currentIdRef.current===pid)setError(e instanceof Error?e.message:"目标保存失败");
    }
    finally{setSaving(false)}
  }
  function editObjective(patch:Partial<ObjectiveRecord["objective"]>){
    const pid=current?.id??null;
    if(!pid)return;
    setObjState(old=>(old.projectId===pid&&old.record&&old.record.project_id===pid&&!old.error)
      ?{...old,record:{...old.record,objective:{...old.record.objective,...patch}}}
      :old);
  }
  function applyChat(value:ChatView){
    if(!value||value.project_id!==currentIdRef.current)return;
    setMessages(value.messages);setDraft(value.draft);setProposalText(JSON.stringify(value.draft?.proposal??{},null,2));
  }
  async function sendDraft(text:string,{signal}:{signal:AbortSignal}):Promise<DeMessage[]>{
    if(!current||!client.sendChat||signal.aborted)throw Error("请先选择项目");
    const pid=current.id;
    const boundObj=objective&&objective.project_id===pid&&objState.projectId===pid&&!objState.error?objective:null;
    const refs=boundObj&&boundObj.revision>0&&boundObj.digest?[{project_id:pid,kind:"objective",id:boundObj.id,revision:boundObj.revision,digest:boundObj.digest}]:[];
    const before=new Set(messages.map(message=>message.id));
    const requestKey=crypto.randomUUID();
    if(client.cancelChat)signal.addEventListener("abort",()=>{void client.cancelChat!(pid,"objective",requestKey).catch(()=>undefined)},{once:true});
    const value=await client.sendChat(pid,"objective",{intent:"objective",refs,text,request_key:requestKey},signal);
    applyChat(value);
    return value.messages.filter(message=>!before.has(message.id));
  }
  function focusObjectiveEditor(){
    if(typeof document==="undefined")return;
    const el=document.getElementById("home-objective-editor");
    if(el&&typeof el.scrollIntoView==="function")el.scrollIntoView({block:"start",behavior:"smooth"});
    const input=document.querySelector<HTMLInputElement>('input[aria-label="目标领域"]');
    if(input)input.focus();
  }
  async function editDraft(){
    if(!current||!draft||!client.editDraft||saving)return;
    setSaving(true);setError(null);
    try{
      const proposal=JSON.parse(proposalText);
      if(!proposal||typeof proposal!=="object"||Array.isArray(proposal))throw Error("草案必须是 JSON 对象");
      applyChat(await client.editDraft(current.id,"objective",{expected_revision:draft.revision,proposal}));
    }catch(e){setError(e instanceof Error?e.message:"草案编辑失败")}
    finally{setSaving(false)}
  }
  async function confirmDraft(){
    if(!current||!draft||!client.confirmDraft||saving)return;
    setSaving(true);setError(null);
    try{applyChat(await client.confirmDraft(current.id,"objective",{expected_revision:draft.revision}))}
    catch(e){setError(e instanceof Error?e.message:"草案确认失败")}
    finally{setSaving(false)}
  }

  const projectRows=(workspace?.projects??[]).map(project=>({id:project.id,name:project.name,domain:project.domain,state:project.id===selected?"当前":"可打开"}));
  const tasks:DeTask[]=[
    {id:"objective",label:"目标与项目",status:current?"done":"pending",dependsOn:[]},
    {id:"assets",label:"模型与数据",status:"pending",dependsOn:["objective"]},
    {id:"preflight",label:"模板与预检",status:"pending",dependsOn:["assets"]},
    {id:"run",label:"显式启动与恢复",status:"pending",dependsOn:["preflight"]},
  ];
  const legacyPage=route.page==="legacy"?route.legacyPage:null;
  const objectiveRef=current&&objective&&objective.revision>0&&objective.digest?{project_id:current.id,kind:"objective" as const,id:objective.id,revision:objective.revision,digest:objective.digest}:null;
  return <ConfigProvider theme={{token:{colorPrimary:"#176b63",borderRadius:10,fontFamily:"system-ui, sans-serif"}}}>
    <Layout className="shell r6-shell">
      <Layout.Sider width={224} breakpoint="lg" collapsedWidth={64} theme="light">
        <div className="brand"><strong>xModel-Ext</strong><span>0.1.0 · 模型特化工作台</span></div>
        <Menu mode="inline" selectedKeys={[route.page]} items={[...studioPages.map(key=>({key,label:pageLabels[key]})),{key:"settings",label:"设置"}]}
          onClick={({key})=>navigate(key as StudioRoute["page"])}/>
        <div className="sider-note">本地优先 · 显式执行 · 全程留痕</div>
      </Layout.Sider>
      <Layout>
        <Layout.Header className="topbar">
          <Space wrap><Typography.Text strong>项目</Typography.Text>
            <Select aria-label="当前项目" placeholder="选择项目" value={selected??undefined}
              options={(workspace?.projects??[]).map(p=>({value:p.id,label:p.name}))}
              onChange={value=>{setSelected(value);navigate(route.page,value)}} disabled={!workspace||loading||creating} className="project-select"/>
          </Space>
          <Space wrap><Tag color={loading?"default":workspace?"success":"warning"}>{loading?"连接中":workspace?"服务已连接":"服务未连接"}</Tag>
            <Button onClick={()=>reload(n=>n+1)} disabled={loading||creating}>刷新</Button></Space>
          <Select aria-label="页面导航" className="mobile-nav" value={route.page} options={[...studioPages.map(key=>({value:key,label:pageLabels[key]})),{value:"legacy",label:route.page==="legacy"&&route.legacyPage?`旧版工具 · ${route.legacyPage}`:pageLabels.legacy},{value:"settings",label:"设置"}]} onChange={value=>navigate(value)}/>
        </Layout.Header>
        <Layout.Content className="content">
          <div className="page-heading"><Typography.Title level={2}>{pageLabels[route.page]}</Typography.Title>
            <Typography.Paragraph type="secondary">{pageDescriptions[route.page]}</Typography.Paragraph></div>
          {error&&<Alert type="error" showIcon message={error} description="核对本地服务和当前输入后重试；未完成的操作不会被视为成功。" action={<Button size="small" onClick={()=>reload(n=>n+1)}>重试</Button>}/>}
          {loading&&<div role="status" className="loading"><Spin/> 正在读取实际服务状态</div>}
          {missingRouteProject&&<Alert type="warning" showIcon data-testid="missing-route-project-alert" message={`链接指向的项目不存在或不可见：${missingRouteProject}`}
            description={`当前目标页面：${pageLabels[route.page]}${route.page==="legacy"?`（旧入口 ${route.legacyPage}）`:""}。已保留原链接项目标识，未静默切换为其他项目冒充；请通过顶部「当前项目」选择已有项目，或点击「返回工作台」创建新项目。`}/>}
          {route.page==="home"&&<div style={{display:"grid",gridTemplateColumns:"minmax(0, 1fr)",gap:16,width:"100%",minWidth:0}}>
            {current?<ObjectiveSummaryDashboard project={current} objective={objective} objectiveError={objectiveError} objectiveLoading={objectiveLoading} onRetryObjective={()=>reload(n=>n+1)} workspaceResources={workspace?.resources??[]}
              onNavigatePage={p=>navigate(p)} onFocusObjective={focusObjectiveEditor} refreshNonce={revision}/>:null}
            <Card title="项目与目标（编辑并持久化目标版本）" extra={<Tag>{objective?.state??(objectiveError?"UNKNOWN":objectiveLoading?"LOADING":"未读取")}</Tag>}>
              <div id="home-objective-editor">
                {current?<Space direction="vertical" className="page-stack" style={{maxWidth:720}}>
                  <Typography.Text strong>{current.name}</Typography.Text>
                  {objectiveError&&<Alert type="warning" showIcon message="目标读取失败（未知），已禁止保存" description={objectiveError} data-testid="objective-editor-error"/>}
                  {!objectiveError&&objective?<>
                    <div><Typography.Text type="secondary">语言（逗号分隔）</Typography.Text><Input aria-label="目标语言" value={objective.objective.languages.join(",")} onChange={e=>editObjective({languages:e.target.value.split(",").map(x=>x.trim()).filter(Boolean)})}/></div>
                    <div><Typography.Text type="secondary">领域</Typography.Text><Input aria-label="目标领域" value={objective.objective.domain} onChange={e=>editObjective({domain:e.target.value})}/></div>
                    <div><Typography.Text type="secondary">部署目标</Typography.Text><Input aria-label="部署目标" value={objective.objective.deployment} onChange={e=>editObjective({deployment:e.target.value})}/></div>
                    <div><Typography.Text type="secondary">质量优先级（逗号分隔）</Typography.Text><Input aria-label="质量优先级" value={objective.objective.quality_priorities.join(",")} onChange={e=>editObjective({quality_priorities:e.target.value.split(",").map(x=>x.trim()).filter(Boolean)})}/></div>
                  </>:<Empty description={objectiveError?"目标状态未知（不展示旧值或其他项目目标）":"目标读取中或尚未读取（保存已禁用）"}/>}
                  <Space wrap>
                    <Button type="primary" loading={saving} disabled={!client.saveObjective||!objective||Boolean(objectiveError)||objectiveLoading} onClick={saveObjective} data-testid="objective-save-btn">保存新目标版本</Button>
                    {objective&&<Typography.Text type="secondary">revision {objective.revision} · {objective.digest??"尚未持久化"}</Typography.Text>}
                  </Space>
                </Space>:<Empty description="请先创建或选择项目；首启无模型也能浏览与创建草案"/>}
              </div>
            </Card>
            <Card title="从目标开始 · 可接续草案"><ElementChat title="目标对话" messages={messages} onSend={current&&client.sendChat?sendDraft:undefined}/>
              {draft&&<div className="draft-editor"><Space direction="vertical" className="page-stack">
                <Typography.Text type="secondary">草案 revision {draft.revision} · {draft.state} · {draft.source} · 确认不产生执行授权</Typography.Text>
                <Input.TextArea aria-label="草案 JSON" rows={5} value={proposalText} onChange={e=>setProposalText(e.target.value)}/>
                <Space wrap><Button loading={saving} onClick={editDraft} disabled={!client.editDraft}>保存草案新版本</Button>
                  <Button loading={saving} onClick={confirmDraft} disabled={!client.confirmDraft||draft.state==="CONFIRMED"}>确认草案（不执行）</Button></Space>
              </Space></div>}
            </Card>
            <Row gutter={[16,16]}>
              <Col xs={24} xl={12}><ElementList title="最近项目" columns={["name","domain","state"]} labels={{name:"项目",domain:"领域",state:"状态"}} rows={projectRows} onOpen={id=>{setSelected(id);navigate("home",id)}}/></Col>
              <Col xs={24} xl={12}><ElementDag title="下一步（流程概览，非运行记录）" tasks={tasks} onSelect={id=>{if(id==="assets")navigate("models");if(id==="preflight")navigate("templates");if(id==="run")navigate("plans")}}/></Col>
            </Row>
            <Row gutter={[16,16]}>
              <Col xs={24} xl={12}><Card title="创建项目"><Form form={form} layout="vertical" onFinish={create} disabled={!workspace||loading||creating}>
                <Form.Item name="name" label="项目名称" rules={[{required:true,whitespace:true},{max:80}]}><Input maxLength={80}/></Form.Item>
                <Form.Item name="domain" label="特化领域" rules={[{required:true,whitespace:true},{max:120}]}><Input placeholder="例如：手机中缅离线翻译" maxLength={120}/></Form.Item>
                <Button type="primary" htmlType="submit" loading={creating} block>创建并进入工作台</Button>
              </Form></Card></Col>
              <Col xs={24} xl={12}><Card title="旧版与恢复入口"><Space direction="vertical" style={{display:"flex"}}><Button onClick={()=>navigate("legacy",selected,"generation")}>教师生成旧入口</Button><Button onClick={()=>navigate("legacy",selected,"evaluation")}>评价与对比旧入口</Button><Button onClick={()=>navigate("legacy",selected,"artifacts")}>产物与经验旧入口</Button></Space></Card></Col>
            </Row>
          </div>}
          {route.page==="models"&&(current?<div style={{display:"grid",gridTemplateColumns:"minmax(0,1fr)",gap:12,minWidth:0,width:"100%"}}>
            <div data-testid="models-cross-bar" style={{padding:"8px 12px",background:"#fff",border:"1px solid #dfe7e8",borderRadius:10,minWidth:0}}>
              <Space wrap size={[8,4]}>
                <Button size="small" type="link" href={`#/projects/${encodeURIComponent(current.id)}/home`} data-testid="models-cross-home">返回工作台首页</Button>
                <Button size="small" type="link" href={`#/projects/${encodeURIComponent(current.id)}/datasets`} data-testid="models-cross-datasets">现代数据集</Button>
                <Button size="small" type="link" href={`#/legacy/artifacts/${encodeURIComponent(current.id)}`} data-testid="models-cross-legacy-exp">旧版内置经验库（非运行事实）</Button>
              </Space>
            </div>
            <ModelsPage key={`${current.id}:${window.location.hash}`} project={current.id} hashRoute={window.location.hash} onLegacy={()=>navigate("legacy",current.id,"models")}/>
          </div>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          {route.page==="datasets"&&(current?<div style={{display:"grid",gridTemplateColumns:"minmax(0,1fr)",gap:12,minWidth:0,width:"100%"}}><DatasetsPage key={`datasets:${current.id}`} projectId={current.id} hashRoute={window.location.hash}/><ExchangePanel projectId={current.id} client={defaultExchange} direction="zh-my" taskDescription="为手机中缅离线翻译生成候选数据"/><ToolWorkspace key={`${current.id}:${route.page}`} project={current.id} page="data" client={tools} factory={factory}/></div>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          {route.page==="templates"&&(current?<><TemplateDesignerPanel project={current.id} initialTab="template" objectiveRef={objectiveRef} hashRoute={window.location.hash}/><div style={{marginTop:16}} data-testid="app-09b-experience-section"><ExperienceAdvisorPanel key={`exp:${current.id}`} project={current.id}/></div><ToolWorkspace key={`${current.id}:${route.page}`} project={current.id} page="recipes" client={tools} factory={factory}/></>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          {route.page!=="home"&&route.page!=="settings"&&route.page!=="environments"&&route.page!=="legacy"&&route.page!=="models"&&route.page!=="datasets"&&route.page!=="templates"&&(current?<ToolWorkspace key={`${current.id}:${route.page}`} project={current.id} page={{plans:"runs"}[route.page]!} client={tools} factory={factory}/>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          {route.page==="environments"&&(current?<EnvironmentPanel project={current.id}/>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          {route.page==="settings"&&<Row gutter={[16,16]}>{[["LLM","手工草案由服务端持久化；本地 LLM 未配置，未执行模型生成"],["GitHub","仅支持登记连接引用，不在浏览器保存令牌"],["存储 / Drive","尚未执行远程同步；文件夹交接与 Drive 回传分开验证"],["环境连接","本地与 SSH 引用由服务端管理，不接受裸密钥表单"]].map(([title,text])=><Col xs={24} md={12} key={title}><Card title={title}><Typography.Text type="secondary">{text}</Typography.Text></Card></Col>)}</Row>}
          {route.page==="legacy"&&(current?<><Alert type="info" message={`旧版入口：${legacyPage}`} description="保留原有项目、对象和返回路径；这些视图不自动获得新的执行或质量资格。"/><ToolWorkspace key={`${current.id}:${legacyPage}`} project={current.id} page={legacyPage!} client={tools} factory={factory}/></>:<Card><Empty description="请先创建或选择项目"/><Button onClick={()=>navigate("home")}>返回工作台</Button></Card>)}
          <Typography.Paragraph type="secondary" className="footer">工程状态、真实设备结果、数据准入、模型质量和部署结论分别记录；未知不补零，未运行不标成功。</Typography.Paragraph>
        </Layout.Content>
      </Layout>
    </Layout>
  </ConfigProvider>
}
