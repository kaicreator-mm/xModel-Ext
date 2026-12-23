export type Project = { id: string; name: string; domain: string };
export type Resource = { device: string; state: "AVAILABLE"|"BUSY"|"UNKNOWN"; detail: string };
export type Workspace = {
  projects: Project[];
  resources: Resource[];
  capabilities: Record<string, "SUPPORTED"|"CANDIDATE"|"PENDING"|"UNSUPPORTED">;
};
export type ProjectInput = { name: string; domain: string };
export interface WorkspaceClient {
  workspace(signal?: AbortSignal): Promise<Workspace>;
  createProject(input: ProjectInput): Promise<Project>;
}
const obj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === "object" && !Array.isArray(x);
const str = (x: unknown): x is string => typeof x === "string" && !!x.trim();
function project(x: unknown): Project {
  if (!obj(x) || !str(x.id) || !str(x.name) || !str(x.domain)) throw Error("服务返回的项目格式不正确");
  return {id:x.id,name:x.name,domain:x.domain};
}
export function parseWorkspace(x: unknown): Workspace {
  if (!obj(x) || !Array.isArray(x.projects) || !Array.isArray(x.resources) || !obj(x.capabilities))
    throw Error("服务返回的工作区格式不正确");
  const projects=x.projects.map(project);
  if (new Set(projects.map(p=>p.id)).size!==projects.length) throw Error("服务返回重复项目");
  const resources=x.resources.map((r):Resource=>{
    if (!obj(r)||!str(r.device)||typeof r.detail!=="string"||
        (r.state!=="AVAILABLE"&&r.state!=="BUSY"&&r.state!=="UNKNOWN")) throw Error("服务返回的资源状态不正确");
    return {device:r.device,state:r.state,detail:r.detail};
  });
  const capabilities:Workspace["capabilities"]={};
  for (const [key,val] of Object.entries(x.capabilities)) {
    if(val!=="SUPPORTED"&&val!=="CANDIDATE"&&val!=="PENDING"&&val!=="UNSUPPORTED") throw Error("服务返回的能力状态不正确");
    capabilities[key]=val;
  }
  return {projects,resources,capabilities};
}
export function httpClient(fetcher: typeof fetch = fetch): WorkspaceClient {
  async function request(path: string, init: RequestInit={}):Promise<unknown>{
    const res=await fetcher("/api/v1"+path,{...init,headers:{"Accept":"application/json",...init.headers}});
    if(!res.ok) throw Error("应用服务暂不可用 (HTTP "+res.status+")");
    if(!res.headers.get("content-type")?.includes("application/json")) throw Error("应用服务未返回 JSON；请检查同源 API");
    return res.json();
  }
  return {
    workspace:async signal=>parseWorkspace(await request("/workspace",{signal})),
    createProject:async input=>project(await request("/projects",{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)}))
  };
}

export type PlanInput = { raw?: string; overrides?: Record<string,number>; selection_id?:string };
export type FixturePlan = {plan_id:string; namespace:"engineering_fixture"; recipe_digest:string; stages:string[]; parameters:Record<string,unknown>; state:"READY"; application_runnable:false; selection_id?:string|null};
export type Stage = {stage_id:string; receipt:Record<string,unknown>};
export type Run = {id:string; plan_id:string; state:string; detail:string; cancel_requested:number; stages:Stage[]; events:{sequence:number;kind:string;detail:unknown}[]};
export type StageResult = {stage_id:string; receipt:Record<string,unknown>; result:Record<string,unknown>};
export type PairCandidate={id:string;model_id:string;role:"teacher"|"student";state:string;reasons:string[]};
export type PairOption={teacher:string;student:string;state:string;directional_margin?:Record<string,number>;reasons?:unknown[]};
export type PairAssessment={assessment_digest:string;namespace:"engineering_fixture";state:string;fixture_only:true;training_authorized:false;max_new_tokens:number;candidates_status:PairCandidate[];pairs:PairOption[];evidence:Record<string,{report:Record<string,unknown>}>};
export type PairConfirmation={selection_id:string;assessment_digest:string;namespace:"engineering_fixture";application_runnable:false;receipt:Record<string,unknown>};
export type LocalPreflight={state:"READY_FOR_EXPLICIT_NATIVE_PROBE"|"HOLD";model_id:string;role:"teacher"|"student";native_load:"NOT_RUN";runnable:false;training_authorized:false;estimated_load_bytes:number|null;available_bytes:number|null;registry_digest:string;metadata:Record<string,unknown>};
export type HostedTeacherPreflight={state:"READY_FOR_EXPLICIT_NATIVE_PROBE"|"HOLD";model_id:string;role:"teacher";provider:"deepseek";native_load:"NOT_APPLICABLE";runnable:false;training_authorized:false;registry_digest:string;metadata:Record<string,unknown>;remote_configured:boolean;live_request:"NOT_RUN";estimated_load_bytes:null;available_bytes:null};
export type LocalDevInput={teacher:string;student:string;dev:string;max_new_tokens:number};
export type LocalDevPlan={state:"READY"|"HOLD";plan_id:string;scope:"EXPOSED_SYNTHETIC_DEV_ONLY";namespace:"engineering_fixture";application_runnable:false;selection_authorized:false;training_authorized:false;dev_rows:number;dev_groups:number;teacher:LocalPreflight|HostedTeacherPreflight;student:LocalPreflight;teacher_route?:"local"|"hosted"};
export type StudioFieldError={field:string;reason:string;code?:string;range?:Record<string,unknown>|null;allowed?:unknown[]|null;suggestion?:string};
export type StudioTemplateSummary={template_id:string;version:string;title?:string;method_id?:string;training_objective?:string|null;adaptation_method?:string|null;method_family?:string|null;editable_parameters?:string[];runnable:false;training_authorized:false};
export type StudioTemplateList={scope:"STUDIO_TEMPLATES";templates:StudioTemplateSummary[];catalog_digest:string;runnable:false;training_authorized:false};
export type StudioTemplateResolution={
  scope:"STUDIO_TEMPLATE_RESOLUTION";snapshot_version?:string;template_format_version?:string;
  template_id:string;base_template_id?:string;version:string;source_template_version?:string;
  title?:string;recipe_id?:string;recipe_revision?:string;revision?:string;recipe_digest:string;snapshot_digest:string;
  training_objective?:string|null;adaptation_method?:string|null;method_id?:string|null;method_family?:string|null;
  editable_parameters:string[];native_editable_specs:Record<string,Record<string,unknown>>;
  read_only_parameters:Record<string,Record<string,unknown>>;unwired_parameters?:Record<string,Record<string,unknown>>;
  parameters:Record<string,unknown>;resolved_parameters?:Record<string,unknown>;
  overrides:Record<string,unknown>;base_overrides?:Record<string,unknown>;
  sources:Record<string,string>;
  diff:{changes:Record<string,unknown>[];before?:Record<string,unknown>;after?:Record<string,unknown>;complete?:boolean};
  stage_candidates?:Record<string,Record<string,unknown>[]>;
  resource_bindings?:Record<string,unknown>;project_id?:string;run_block_reason?:string;
  config_valid:true;runnable:false;training_authorized:false;
};
export type StudioResolveInput={template_id:string;version?:string;overrides:Record<string,unknown>;model_ref?:unknown;data_refs?:unknown};
export type StudioPlanPreflight={
  scope:"STUDIO_PLAN_PREFLIGHT";state:"PLANNABLE"|"HOLD";plannable:boolean;plan_digest:string;
  fields:Record<string,unknown>[]|Record<string,unknown>;field_errors:StudioFieldError[];
  environment:Record<string,unknown>;resources:Record<string,unknown>;bindings:Record<string,unknown>;
  preflight_digest:string;runnable:false;verified_runnable:false;training_authorized:false;
  reasons?:unknown;snapshot_digest?:string;template_id?:string;version?:string;
};
export type StudioPreflightInput={template_id:string;version?:string;overrides:Record<string,unknown>;model_ref?:unknown;data_refs?:unknown;expected_snapshot_digest:string};
export interface ToolClient {
  localDevPlan(project:string,input:LocalDevInput):Promise<LocalDevPlan>;
  localDevRun(project:string,input:LocalDevInput,planId:string,key:string):Promise<Run>;
  modelStructure(project:string,path:string,availableBytes:number|null):Promise<Record<string,unknown>>;
  preflight(project:string,path:string,role:"teacher"|"student"):Promise<LocalPreflight>;
  assessPair(project:string,tokens:number):Promise<PairAssessment>;
  confirmPair(project:string,assessment:string,teacher:string,student:string):Promise<PairConfirmation>;
  scan(project:string,path:string,inspect?:boolean):Promise<Record<string,unknown>>;
  preview(project:string,path:string,role?:string):Promise<Record<string,unknown>>;
  deriveDemand(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  studioProposal(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  studioTemplates(project:string):Promise<StudioTemplateList>;
  studioResolveTemplate(project:string,input:StudioResolveInput):Promise<StudioTemplateResolution>;
  studioPlanPreflight(project:string,input:StudioPreflightInput):Promise<StudioPlanPreflight>;
  studioExperience(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  experienceLibrary(project:string,outcome?:string):Promise<Record<string,unknown>>;
  methodCatalog(project:string):Promise<Record<string,unknown>>;
  methodPreflight(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  artifactCatalog(project:string,root:string):Promise<Record<string,unknown>>;
  artifactRegister(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  artifactStatus(project:string,root:string,assetId:string):Promise<Record<string,unknown>>;
  datasetFeedback(project:string,plan:string,input:Record<string,unknown>,commit?:boolean):Promise<Record<string,unknown>>;
  datasetDemand(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  datasetWindow(project:string,plan:string,start:number,maxBatches:number):Promise<Record<string,unknown>>;
  datasetPlan(project:string,input:Record<string,unknown>):Promise<Record<string,unknown>>;
  datasetStatus(project:string,plan:string):Promise<Record<string,unknown>>;
  datasetAdvance(project:string,plan:string,index:number):Promise<Record<string,unknown>>;
  datasetExport(project:string,plan:string):Promise<Record<string,unknown>>;
  datasetRegistry(project:string,route:string,input?:Record<string,unknown>):Promise<Record<string,unknown>>;
  quality(project:string,input:Record<string,unknown>,save?:boolean):Promise<Record<string,unknown>>;
  intake(project:string,operation:"columns"|"map"|"convert"|"knowledge-search",input:Record<string,unknown>):Promise<Record<string,unknown>>;
  discoverData(project:string,provider:"huggingface"|"opus",query:string,source:string,target:string):Promise<Record<string,unknown>>;
  searchFit(project:string,path:string,query:string,direction:"zh-my"|"my-zh"):Promise<Record<string,unknown>>;
  recipe(raw?:string,revision?:string,overrides?:Record<string,number>):Promise<Record<string,unknown>>;
  plan(project:string,input:PlanInput):Promise<FixturePlan>;
  start(project:string,input:PlanInput,key:string,planId:string):Promise<Run>;
  status(id:string):Promise<Run>;
  cancel(id:string):Promise<Run>;
  stage(id:string,stage:string):Promise<StageResult>;
  runPlanPreflight(project:string,input:RunPreflightInput):Promise<RunPlanPreflight>;
  runSubmit(project:string,input:RunSubmitInput):Promise<ProjectRun>;
  projectRuns(project:string):Promise<ProjectRun[]>;
  projectRun(project:string,runId:string):Promise<ProjectRun>;
  runCancel(project:string,runId:string):Promise<ProjectRun>;
  runResume(project:string,runId:string,expectedPlanDigest:string,background?:boolean):Promise<ProjectRun>;
  runRetry(project:string,runId:string,expectedPlanDigest:string,background?:boolean):Promise<ProjectRun>;
  runComparison(project:string,runId:string):Promise<RunComparison>;
  runArchives(project:string,runId:string):Promise<RunArchivesList>;
  runArchive(project:string,runId:string,input:RunArchiveInput):Promise<RunArchiveRecord>;
  artifactReload(project:string,input:ArtifactReloadInput):Promise<ArtifactReloadResult>;
}
const enc=encodeURIComponent;
function record(x:unknown):Record<string,unknown>{
  if(!obj(x)) throw Error("应用服务返回无效对象");
  return x;
}
function datasetCandidate(x:unknown,plan?:string):Record<string,unknown>{
  const r=record(x);
  if(r.scope!=="SYNTHETIC_FIT_CANDIDATE"||r.data_admission!=="UNKNOWN"||r.training_authorized!==false||!str(r.plan_id)||(plan&&r.plan_id!==plan))throw Error("数据集生成范围错误");
  return r;
}
function parsePlan(x:unknown):FixturePlan{
  const p=record(x);
  if(!str(p.plan_id)||!str(p.recipe_digest)||p.namespace!=="engineering_fixture"||p.application_runnable!==false||
    p.state!=="READY"||!Array.isArray(p.stages)||!p.stages.every(str)||!obj(p.parameters))
    throw Error("计划范围或格式无效");
  return p as FixturePlan;
}
function parseRun(x:unknown):Run{
  const r=record(x);
  if(!str(r.id)||!str(r.plan_id)||!["QUEUED","RUNNING","COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED","RECOVERY_REQUIRED"].includes(String(r.state))||
    typeof r.detail!=="string"||!Array.isArray(r.stages)||!Array.isArray(r.events)||
    !r.stages.every(s=>obj(s)&&str(s.stage_id)&&obj(s.receipt))||
    !r.events.every(e=>obj(e)&&typeof e.sequence==="number"&&str(e.kind)))
    throw Error("运行状态格式无效");
  return r as Run;
}
export class StudioHttpError extends Error{
  readonly status:number;readonly fieldErrors:StudioFieldError[];
  constructor(message:string,status:number,fieldErrors:StudioFieldError[]=[]){super(message);this.name="StudioHttpError";this.status=status;this.fieldErrors=fieldErrors;}
}
function fieldErrorItem(x:unknown):StudioFieldError|null{
  if(!obj(x))return null;
  const field=typeof x.field==="string"?x.field:Array.isArray(x.loc)?x.loc.filter(p=>p!=="body").map(String).join("."):null;
  const reason=typeof x.reason==="string"?x.reason:typeof x.msg==="string"?x.msg:null;
  if(!field||reason===null)return null;
  const out:StudioFieldError={field,reason};
  if(typeof x.code==="string")out.code=x.code;
  if(obj(x.range))out.range=x.range;else if(x.range===null)out.range=null;
  if(Array.isArray(x.allowed))out.allowed=x.allowed;
  if(typeof x.suggestion==="string")out.suggestion=x.suggestion;
  return out;
}
function extractStudioFieldErrors(body:unknown):StudioFieldError[]{
  if(!obj(body))return [];
  const lists=[body.field_errors,body.errors];
  if(obj(body.detail))lists.push(body.detail.field_errors,body.detail.errors);
  for(const list of lists)if(Array.isArray(list)){
    const items=list.map(fieldErrorItem).filter((e):e is StudioFieldError=>e!==null);
    if(items.length)return items;
  }
  if(Array.isArray(body.detail)){
    const items=body.detail.map(fieldErrorItem).filter((e):e is StudioFieldError=>e!==null);
    if(items.length)return items;
  }
  return [];
}
const TEMPLATE_ALIASES:Record<string,string>={lora_sft:"teacher-assisted-lora"};
function sameJson(a:unknown,b:unknown):boolean{
  if(a===b)return true;
  if(Array.isArray(a)&&Array.isArray(b))return a.length===b.length&&a.every((v,i)=>sameJson(v,b[i]));
  if(obj(a)&&obj(b)){const ka=Object.keys(a),kb=Object.keys(b);return ka.length===kb.length&&ka.every(k=>k in b&&sameJson(a[k],b[k]));}
  return false;
}
function hasForeignProjectRef(value:unknown,projectId:string,depth=0):boolean{
  if(!projectId||depth>8||!value)return false;
  if(Array.isArray(value))return value.some(v=>hasForeignProjectRef(v,projectId,depth+1));
  if(!obj(value))return false;
  for(const key of ["project","project_id"])if(typeof value[key]==="string"&&value[key]!==projectId)return true;
  for(const key of ["asset","model","dataset","binding","data_ref","refs","data_refs","model_ref","items","bindings"])
    if(key in value&&hasForeignProjectRef(value[key],projectId,depth+1))return true;
  return false;
}
function assertStudioProject(r:Record<string,unknown>,projectId:string|undefined,label:string,bindings?:unknown){
  if(!projectId)return;
  if((typeof r.project_id==="string"&&r.project_id!==projectId)||(typeof r.project==="string"&&r.project!==projectId)||
    hasForeignProjectRef(r.bindings,projectId)||hasForeignProjectRef(bindings,projectId))
    throw Error(label+"跨项目引用被拒绝（与当前项目 "+projectId+" 不符）");
}
export function parseStudioTemplateList(x:unknown,projectId?:string):StudioTemplateList{
  const r=record(x);
  if(r.scope!=="STUDIO_TEMPLATES"||r.runnable!==false||r.training_authorized!==false||!str(r.catalog_digest)||!Array.isArray(r.templates))
    throw Error("Studio 模板列表范围或格式无效（期望 scope=STUDIO_TEMPLATES 且 runnable/training_authorized=false）");
  assertStudioProject(r,projectId,"模板列表");
  const templates:StudioTemplateSummary[]=[];
  for(const item of r.templates){
    if(!obj(item)||!str(item.template_id)||!str(item.version)||item.runnable!==false||item.training_authorized!==false)
      throw Error("Studio 模板列表包含伪造支持状态或无效模板项");
    templates.push(item as StudioTemplateSummary);
  }
  if(new Set(templates.map(t=>t.template_id+"\n"+t.version)).size!==templates.length)
    throw Error("Studio 模板列表包含重复模板版本");
  return {...r,scope:"STUDIO_TEMPLATES",templates} as unknown as StudioTemplateList;
}
export function parseStudioTemplateResolution(x:unknown,input?:{template_id?:string;version?:string;overrides?:Record<string,unknown>;expected_snapshot_digest?:string},projectId?:string):StudioTemplateResolution{
  const r=record(x);
  if(r.scope!=="STUDIO_TEMPLATE_RESOLUTION")throw Error("Studio 模板解析范围无效（未知或伪造 scope）");
  if(r.runnable!==false||r.training_authorized!==false)throw Error("Studio 模板解析范围无效：runnable/training_authorized 必须为 false");
  const fieldErrors=extractStudioFieldErrors(r);
  if(r.config_valid===false||(Array.isArray(r.field_errors)&&fieldErrors.length))
    throw new StudioHttpError("Studio 配置解析未通过："+(typeof r.detail==="string"?r.detail:fieldErrors.map(e=>e.field+": "+e.reason).join("；")||"字段错误"),200,fieldErrors);
  if(r.config_valid!==true||!str(r.template_id)||!str(r.version)||!str(r.snapshot_digest)||!str(r.recipe_digest)||
    !obj(r.parameters)||!obj(r.sources)||!obj(r.overrides)||!obj(r.read_only_parameters)||!obj(r.native_editable_specs)||
    !obj(r.diff)||!Array.isArray(r.diff.changes)||!Array.isArray(r.editable_parameters)||!r.editable_parameters.every(str))
    throw Error("Studio 模板解析快照格式无效");
  assertStudioProject(r,projectId,"模板解析",r.resource_bindings);
  if(input?.template_id&&r.template_id!==input.template_id&&TEMPLATE_ALIASES[input.template_id]!==r.template_id)
    throw Error("Studio 模板解析 template_id 与请求不符");
  if(input?.version&&r.version!==input.version)throw Error("Studio 模板版本与请求不符（拒绝过期或跨版本摘要）");
  if(input?.expected_snapshot_digest&&r.snapshot_digest!==input.expected_snapshot_digest)
    throw Error("Studio 模板快照摘要与预期不符（过期摘要被拒绝）");
  for(const [k,v] of Object.entries(input?.overrides??{}))
    if(!(k in (r.parameters as Record<string,unknown>))||!sameJson((r.parameters as Record<string,unknown>)[k],v))
      throw Error("Studio 模板参数未被解析消费或静默丢参："+k);
  return r as unknown as StudioTemplateResolution;
}
export function parseStudioPlanPreflight(x:unknown,input?:{template_id?:string;version?:string;expected_snapshot_digest?:string},projectId?:string):StudioPlanPreflight{
  const r=record(x);
  if(r.scope!=="STUDIO_PLAN_PREFLIGHT")
    throw Error("Studio 计划预检范围无效（缺少或未知/伪造 scope，期望 scope=STUDIO_PLAN_PREFLIGHT）");
  if(r.runnable!==false||r.verified_runnable!==false||r.training_authorized!==false)
    throw Error("Studio 计划预检范围无效：runnable、verified_runnable、training_authorized 必须全部为 false");
  if((r.state!=="PLANNABLE"&&r.state!=="HOLD")||typeof r.plannable!=="boolean"||(r.state==="PLANNABLE")!==r.plannable)
    throw Error("Studio 计划预检状态与 plannable 标志不一致");
  if(!str(r.plan_digest)||!str(r.preflight_digest)||
    !(Array.isArray(r.fields)||obj(r.fields))||!Array.isArray(r.field_errors)||
    !obj(r.environment)||!obj(r.resources)||!obj(r.bindings))
    throw Error("Studio 计划预检格式无效（缺少字段、摘要、环境、资源或绑定信息）");
  const fieldErrors=r.field_errors.map(fieldErrorItem);
  if(fieldErrors.some(e=>e===null))throw Error("Studio 计划预检 field_errors 格式无效");
  if(r.state==="PLANNABLE"&&fieldErrors.length>0)throw Error("Studio 计划预检范围矛盾：PLANNABLE 不得携带 field_errors");
  assertStudioProject(r,projectId,"计划预检",r.bindings);
  if(input?.template_id&&typeof r.template_id==="string"&&r.template_id!==input.template_id)
    throw Error("Studio 计划预检 template_id 与当前模板不符");
  if(input?.version&&typeof r.version==="string"&&r.version!==input.version)
    throw Error("Studio 计划预检模板版本与当前版本不符（过期摘要）");
  if(input?.expected_snapshot_digest&&typeof r.snapshot_digest==="string"&&r.snapshot_digest!==input.expected_snapshot_digest)
    throw Error("Studio 计划预检快照摘要已过期（与当前解析快照不符）");
  return r as unknown as StudioPlanPreflight;
}
export function toolClient(fetcher:typeof fetch=fetch):ToolClient{
  async function request(path:string,body?:unknown):Promise<unknown>{
    const response=await fetcher("/api/v1"+path,body===undefined?{headers:{Accept:"application/json"}}:
      {method:"POST",headers:{Accept:"application/json","Content-Type":"application/json"},body:JSON.stringify(body)});
    if(!response.headers.get("content-type")?.includes("application/json"))throw Error("无法连接本地 JSON API (HTTP "+response.status+")");
    const result=await response.json();
    if(!response.ok){
      const fieldErrors=extractStudioFieldErrors(result);
      const detail=obj(result)?result.detail:undefined;
      const detailText=typeof detail==="string"?detail:detail!==undefined?JSON.stringify(detail):
        fieldErrors.map(e=>e.field+": "+e.reason).join("；")||"请求未通过，请检查输入及服务状态";
      throw new StudioHttpError("HTTP "+response.status+"："+detailText,response.status,fieldErrors);
    }
    return result;
  }
  const project=(id:string)=>"/projects/"+enc(id);
  const run=(id:string)=>"/runs/"+enc(id);
  return {
    localDevPlan:async(id,input)=>{
      const p=record(await request(project(id)+"/local-dev/plan",input));
      if(!["READY","HOLD"].includes(String(p.state))||p.scope!=="EXPOSED_SYNTHETIC_DEV_ONLY"||p.namespace!=="engineering_fixture"||p.application_runnable!==false||p.selection_authorized!==false||p.training_authorized!==false||!str(p.plan_id)||typeof p.dev_rows!=="number"||!obj(p.teacher)||!obj(p.student))throw Error("本地诊断范围无效");
      const hosted=input.teacher.startsWith("provider:");
      if(hosted){
        if(p.teacher_route!=="hosted"||p.teacher.provider!=="deepseek"||p.teacher.model_id!==input.teacher.slice(9)||p.teacher.live_request!=="NOT_RUN"||p.teacher.native_load!=="NOT_APPLICABLE"||p.teacher.training_authorized!==false||p.teacher.runnable!==false||typeof p.teacher.remote_configured!=="boolean"||(p.state==="READY"&&!p.teacher.remote_configured))throw Error("远程教师诊断计划身份不符");
      }else if(p.teacher_route!==undefined&&p.teacher_route!=="local")throw Error("本地教师诊断计划身份不符");
      return p as LocalDevPlan;
    },
    localDevRun:async(id,input,planId,key)=>{const r=parseRun(await request(project(id)+"/local-dev/run",{...input,expected_plan_id:planId,request_key:key,approved:true}));if(r.plan_id!==planId)throw Error("诊断运行计划不符");return r;},
    modelStructure:async(id,path,availableBytes)=>{
      const r=record(await request(project(id)+"/models/structure",{path,available_bytes:availableBytes}));
      if(r.scope!=="HEADER_METADATA_ONLY"||r.native_load!=="NOT_RUN"||r.runnable!==false||r.training_authorized!==false||!str(r.inspection_digest)||!Array.isArray(r.distribution)||!Array.isArray(r.methods)||!r.methods.every(x=>obj(x)&&x.runnable===false))throw Error("模型结构报告范围无效");
      return r;
    },
    preflight:async(id,path,role)=>{
      const p=record(await request(project(id)+"/models/preflight",{path,role}));
      if(!["READY_FOR_EXPLICIT_NATIVE_PROBE","HOLD"].includes(String(p.state))||p.role!==role||p.native_load!=="NOT_RUN"||p.runnable!==false||p.training_authorized!==false||!str(p.registry_digest)||!str(p.model_id)||!obj(p.metadata))throw Error("本地模型预检结果无效");
      return p as LocalPreflight;
    },
    assessPair:async(id,tokens)=>{
      const p=record(await request(project(id)+"/selection/evaluate",{max_new_tokens:tokens}));
      if(p.namespace!=="engineering_fixture"||p.fixture_only!==true||p.training_authorized!==false||!str(p.assessment_digest)||p.max_new_tokens!==tokens||!Array.isArray(p.candidates_status)||!Array.isArray(p.pairs)||!obj(p.evidence))throw Error("选型评价范围无效");
      return p as PairAssessment;
    },
    confirmPair:async(id,assessment,teacher,student)=>{
      const p=record(await request(project(id)+"/selection/confirm",{assessment_digest:assessment,teacher_id:teacher,student_id:student,approved:true}));
      if(p.namespace!=="engineering_fixture"||p.application_runnable!==false||p.assessment_digest!==assessment||!str(p.selection_id)||!obj(p.receipt))throw Error("选型确认回执无效");
      return p as PairConfirmation;
    },
    scan:async(id,path,inspect=false)=>record(await request(project(id)+"/models/"+(inspect?"inspect":"scan"),{path})),
    preview:async(id,path,role)=>record(await request(project(id)+"/data/preview",{path,role:role||null,limit:20})),
    deriveDemand:async(id,input)=>{
      const r=record(await request(project(id)+"/studio/derive-demand",input));
      if(r.state!=="DEMAND_ONLY"||r.training_authorized!==false||r.data_admission!=="UNKNOWN"||!str(r.demand_id)||!Array.isArray(r.requirements)||(r.generation!==null&&!obj(r.generation)))throw Error("数据需求范围无效");
      return r;
    },
    studioProposal:async(id,input)=>{
      const r=record(await request(project(id)+"/studio/proposal",input));
      if(r.state!=="PROPOSAL_ONLY"||r.runnable!==false||r.training_authorized!==false||!str(r.proposal_id)||!Array.isArray(r.steps)||!r.steps.every(s=>obj(s)&&s.runnable===false)||!Array.isArray(r.data_requirements))throw Error("特化方案范围无效");
      return r;
    },
    studioTemplates:async id=>{
      if(!str(id))throw Error("项目 ID 不能为空");
      return parseStudioTemplateList(await request(project(id)+"/studio/templates"),id);
    },
    studioResolveTemplate:async(id,input)=>{
      if(!str(id)||!obj(input)||!str(input.template_id)||!obj(input.overrides))throw Error("Studio 模板解析请求无效");
      const body={template_id:input.template_id,version:input.version??null,overrides:input.overrides,model_ref:input.model_ref??null,data_refs:input.data_refs??null};
      return parseStudioTemplateResolution(await request(project(id)+"/studio/templates/resolve",body),{template_id:input.template_id,...(input.version?{version:input.version}:{}) ,overrides:input.overrides},id);
    },
    studioPlanPreflight:async(id,input)=>{
      if(!str(id)||!obj(input)||!str(input.template_id)||!obj(input.overrides)||!str(input.expected_snapshot_digest))throw Error("Studio 计划预检请求无效");
      const body={template_id:input.template_id,version:input.version??null,overrides:input.overrides,model_ref:input.model_ref??null,data_refs:input.data_refs??null,expected_snapshot_digest:input.expected_snapshot_digest};
      return parseStudioPlanPreflight(await request(project(id)+"/studio/plan-preflight",body),{template_id:input.template_id,...(input.version?{version:input.version}:{}) ,expected_snapshot_digest:input.expected_snapshot_digest},id);
    },
    studioExperience:async(id,input)=>{
      const r=record(await request(project(id)+"/studio/experience-advice",input));
      const p=r.proposal,a=r.advice,m=r.model_advice;
      if(r.runnable!==false||!obj(p)||p.state!=="PROPOSAL_ONLY"||p.runnable!==false||p.training_authorized!==false||!str(p.proposal_id)||!Array.isArray(p.steps)||!p.steps.every(s=>obj(s)&&s.runnable===false)||!Array.isArray(p.data_requirements)||!obj(a)||a.scope!=="ADVISORY_EXPERIENCE"||a.proposal_id!==p.proposal_id||a.runnable!==false||a.training_authorized!==false||!Array.isArray(a.records)||!a.records.every(s=>obj(s)&&s.runnable===false))throw Error("经验建议范围无效");
      if(input.model_path && (!obj(m)||m.runnable!==false||m.training_authorized!==false||!Array.isArray(m.steps)||!m.steps.every(s=>obj(s)&&s.runnable===false)||!obj(r.inspection)||m.inspection_digest!==r.inspection.inspection_digest))throw Error("模型建议范围无效");
      return r;
    },
    experienceLibrary:async(id,outcome)=>{
      const r=record(await request(project(id)+"/studio/experience"+(outcome?"?outcome="+enc(outcome):"")));
      if(r.runnable!==false||!obj(r.experience)||r.experience.scope!=="EXPERIENCE_LIBRARY"||r.experience.runnable!==false||!Array.isArray(r.experience.records)||!r.experience.records.every(x=>obj(x)&&x.runnable===false)||!obj(r.sdk)||r.sdk.runnable!==false)throw Error("经验库范围无效");
      return r;
    },
    methodCatalog:async id=>{
      const r=record(await request(project(id)+"/studio/methods"));
      if(r.scope!=="METHOD_CATALOG_ONLY"||r.runnable!==false||r.training_authorized!==false||!Array.isArray(r.methods)||!r.methods.every(x=>obj(x)&&x.runnable===false))throw Error("方法目录范围无效");
      return r;
    },
    methodPreflight:async(id,input)=>{
      const r=record(await request(project(id)+"/studio/method-preflight",input));
      if(r.scope!=="METHOD_PREFLIGHT_ONLY"||r.runnable!==false||r.training_authorized!==false||!obj(r.method)||r.method.method_id!==input.method_id||!Array.isArray(r.reasons))throw Error("方法预检范围无效");
      return r;
    },
    artifactCatalog:async(id,root)=>{
      const r=record(await request(project(id)+"/studio/assets?root="+enc(root)));
      if(r.scope!=="ARTIFACT_CATALOG"||r.runnable!==false||!Array.isArray(r.records)||!r.records.every(x=>obj(x)&&x.runnable===false&&str(x.asset_id)))throw Error("资产目录范围无效");
      return r;
    },
    artifactRegister:async(id,input)=>{
      const r=record(await request(project(id)+"/studio/assets/register",input));
      if(r.scope!=="ARTIFACT_REGISTRATION"||r.runnable!==false||!obj(r.record)||!str(r.record.asset_id))throw Error("资产注册范围无效");
      return r;
    },
    artifactStatus:async(id,root,assetId)=>{
      const r=record(await request(project(id)+"/studio/assets/status",{root,asset_id:assetId}));
      if(r.scope!=="ARTIFACT_STATUS"||r.runnable!==false||!obj(r.record)||r.record.asset_id!==assetId||r.record.runnable!==false||!Array.isArray(r.lineage))throw Error("资产状态范围无效");
      return r;
    },
    datasetFeedback:async(id,plan,input,commit=false)=>{
      const r=record(await request(project(id)+"/dataset-builder/"+enc(plan)+(commit?"/refill":"/feedback"),input));
      if(r.scope!=="FIT_GAP_ITERATION"||r.parent_plan!==plan||r.training_authorized!==false||r.data_admission!=="UNKNOWN"||!str(r.feedback_id)||!Array.isArray(r.coverage)||!["TARGET_MET","NEXT_READY","RETRY_REQUIRED","STOPPED"].includes(String(r.state))||(commit&&r.committed!==true))throw Error("迭代反馈范围无效");
      return r;
    },
    datasetDemand:async(id,input)=>datasetCandidate(await request(project(id)+"/dataset-builder/demand",input)),
    datasetWindow:async(id,plan,start,maxBatches)=>datasetCandidate(await request(project(id)+"/dataset-builder/"+enc(plan)+"/window",{start,max_batches:maxBatches,approved:true}),plan),
    datasetPlan:async(id,input)=>datasetCandidate(await request(project(id)+"/dataset-builder/plan",input)),
    datasetStatus:async(id,plan)=>datasetCandidate(await request(project(id)+"/dataset-builder/"+enc(plan)),plan),
    datasetAdvance:async(id,plan,index)=>datasetCandidate(await request(project(id)+"/dataset-builder/"+enc(plan)+"/advance",{index,approved:true}),plan),
    datasetExport:async(id,plan)=>datasetCandidate(await request(project(id)+"/dataset-builder/"+enc(plan)+"/export"),plan),
    datasetRegistry:async(id,route,input)=>{
      const valid=/^(|\/(register|diff|merge)|\/[a-f0-9]{64}(\/export\?view=(full|training|calibration))?)$/.test(route);
      if(!valid)throw Error("无效数据版本路由");
      const r=record(await request(project(id)+"/datasets"+route,input));
      if(!["FIT_DATASET_REGISTRY","FIT_DATASET_VERSION","FIT_DATASET_DIFF","FIT_DATASET_EXPORT"].includes(String(r.scope))||r.training_authorized!==false||r.data_admission!=="UNKNOWN")throw Error("数据版本范围无效");
      return r;
    },
    quality:async(id,input,save=false)=>{
      const r=record(await request(project(id)+"/data/"+(save?"quality-save":"quality"),input));
      if(r.scope!=="FIT_QUALITY_CANDIDATE"||r.training_authorized!==false||r.data_admission!=="UNKNOWN"||r.semantic_quality!=="NOT_EVALUATED"||!str(r.report_id)||!Array.isArray(r.findings)||!Array.isArray(r.review_preview)||r.state!==(save?"CANDIDATE_SAVED":"SCREENED"))throw Error("质量报告范围无效");
      if(save&&(!str(r.candidate_path)||!str(r.candidate_sha256)))throw Error("候选资产无效");
      return r;
    },
    intake:async(id,operation,input)=>{
      const r=record(await request(project(id)+"/data/"+operation,input));
      if(r.scope!==(operation==="knowledge-search"?"LOCAL_KNOWLEDGE_CANDIDATE":"LOCAL_FIT_CANDIDATE")||r.training_authorized!==false||r.data_admission!=="UNKNOWN"||!str(r.source_sha256))throw Error("候选数据范围无效");
      if(operation==="convert"&&(!str(r.candidate_path)||!str(r.candidate_sha256)))throw Error("候选资产无效");
      return r;
    },
    discoverData:async(id,provider,query,source,target)=>{
      const r=record(await request(project(id)+"/data/discover",{provider,query,source,target,limit:10}));
      if(r.provider!==provider||r.source!==source||r.target!==target||r.scope!=="PUBLIC_METADATA_ONLY"||r.download_authorized!==false||r.data_admission!=="UNKNOWN"||!Array.isArray(r.results)||r.results.length>10||r.results.some(v=>!v||v.provider!==provider||v.import_plan?.download_authorized!==false||v.import_plan?.training_authorized!==false))throw Error("数据发现范围错误");
      return r;
    },
    searchFit:async(id,path,query,direction)=>{
      const r=record(await request(project(id)+"/data/search",{path,query,direction,limit:5}));
      if(r.role!=="FIT"||r.direction!==direction||r.data_admission!=="UNKNOWN"||r.training_authorized!==false||!Array.isArray(r.results)||r.results.length>5||r.results.some(v=>!v||v.role!=="FIT"||v.direction!==direction))throw Error("检索结果范围错误");
      return r;
    },
    recipe:async(raw,revision,overrides)=>record(await (raw||revision?request("/recipes/validate",{raw:raw||null,revision:revision||null,overrides:overrides??{}}):request("/recipes/default"))),
    plan:async(id,input)=>{const p=parsePlan(await request(project(id)+"/engineering-fixture/plan",input));if((p.selection_id??undefined)!==input.selection_id)throw Error("运行计划选型绑定不符");return p;},
    start:async(id,input,key,planId)=>parseRun(await request(project(id)+"/engineering-fixture",{...input,request_key:key,expected_plan_id:planId})),
    status:async id=>parseRun(await request(run(id))),
    cancel:async id=>parseRun(await request(run(id)+"/cancel",{})),
    stage:async(id,stage)=>{
      const r=record(await request(run(id)+"/stages/"+enc(stage)));
      if(r.stage_id!==stage||!obj(r.receipt)||!obj(r.result))throw Error("阶段产物身份或格式不符");
      return r as StageResult;
    },
    runPlanPreflight:async(id,input)=>{
      if(!str(id)||!obj(input)||(input.kind!=="fixture"&&input.kind!=="df13"))throw Error("候选运行预检请求无效");
      const body={kind:input.kind,template_id:input.template_id??"teacher-assisted-lora",
        version:input.version??null,overrides:input.overrides??{},
        model_ref:input.model_ref??null,data_refs:input.data_refs??null,
        selection_id:input.selection_id??null,
        expected_plan_digest:input.expected_plan_digest??null,
        expected_preflight_digest:input.expected_preflight_digest??null};
      return parseRunPlanPreflight(await request(project(id)+"/runs/plan-preflight",body),
        {kind:input.kind,overrides:input.overrides??{},template_id:input.template_id},id);
    },
    runSubmit:async(id,input)=>{
      if(!str(id)||!str(input.request_key)||!hex64(input.expected_preflight_digest))throw Error("运行提交请求无效");
      const expectedPlan=input.expected_plan_digest??input.expected_plan_id??null;
      if(!hex64(expectedPlan))throw Error("expected_plan_digest 必须为 64 位哈希");
      const body={request_key:input.request_key,expected_plan_digest:expectedPlan,
        expected_plan_id:input.expected_plan_id??null,
        expected_preflight_digest:input.expected_preflight_digest,
        confirmed:input.confirmed===true,background:input.background!==false};
      return parseProjectRun(await request(project(id)+"/runs",body),
        {projectId:id,expectedPlanDigest:expectedPlan,expectedRequestKey:input.request_key});
    },
    projectRuns:async id=>{
      if(!str(id))throw Error("项目 ID 不能为空");
      const list=await request(project(id)+"/runs");
      if(!Array.isArray(list))throw Error("项目运行列表格式无效");
      return list.map(x=>parseProjectRun(x,{projectId:id}));
    },
    projectRun:async(id,runId)=>parseProjectRun(await request(project(id)+"/runs/"+enc(runId)),{projectId:id,runId}),
    runCancel:async(id,runId)=>parseProjectRun(await request(project(id)+"/runs/"+enc(runId)+"/cancel",{}),{projectId:id,runId}),
    runResume:async(id,runId,expectedPlanDigest,background=true)=>{
      if(!hex64(expectedPlanDigest))throw Error("恢复运行需要预期计划摘要");
      return parseProjectRun(await request(project(id)+"/runs/"+enc(runId)+"/resume",{expected_plan_digest:expectedPlanDigest,background}),{projectId:id,runId,expectedPlanDigest});
    },
    runRetry:async(id,runId,expectedPlanDigest,background=true)=>{
      if(!hex64(expectedPlanDigest))throw Error("重试运行需要预期计划摘要");
      return parseProjectRun(await request(project(id)+"/runs/"+enc(runId)+"/retry",{expected_plan_digest:expectedPlanDigest,background}),{projectId:id,runId,expectedPlanDigest});
    },
    runComparison:async(id,runId)=>parseRunComparison(await request(project(id)+"/runs/"+enc(runId)+"/comparison"),{projectId:id,runId}),
    runArchives:async(id,runId)=>{
      const r=record(await request(project(id)+"/runs/"+enc(runId)+"/archives"));
      if(r.scope!=="PROJECT_RUN_ARCHIVES"||r.project_id!==id||r.run_id!==runId||!Array.isArray(r.records)||r.base_replaced!==false||r.runnable!==false||r.training_authorized!==false)
        throw Error("运行归档列表范围无效");
      const records=r.records.map(x=>parseRunArchive(x,{projectId:id,runId}));
      return {...r,records} as unknown as RunArchivesList;
    },
    runArchive:async(id,runId,input)=>{
      if(!str(id)||!str(runId)||!str(input.root)||!hex64(input.expected_artifact_digest)||!hex64(input.expected_plan_digest))
        throw Error("运行归档请求无效");
      return parseRunArchive(await request(project(id)+"/runs/"+enc(runId)+"/archive",{
        root:input.root,arm:input.arm??"teacher",
        expected_artifact_digest:input.expected_artifact_digest,
        expected_plan_digest:input.expected_plan_digest,
        confirmed:input.confirmed===true,note:input.note??null}),
        {projectId:id,runId,expectedArtifactDigest:input.expected_artifact_digest});
    },
    artifactReload:async(id,input)=>{
      if(!str(id)||!str(input.root)||!hex64(input.asset_id)||!str(input.prompt))throw Error("资产重载探针请求无效");
      const mode=input.mode??"new_process";
      return parseArtifactReload(await request(project(id)+"/studio/assets/reload",{
        root:input.root,asset_id:input.asset_id,prompt:input.prompt,mode,
        expected_artifact_digest:input.expected_artifact_digest??null}),
        {assetId:input.asset_id,expectedArtifactDigest:input.expected_artifact_digest??undefined,mode});
    },
  };
}
// R4.5 T05B run workbench contracts over /projects/{id}/runs and artifact reload.
// Candidate-only; never accepts or promotes runnable/training_authorized/support claims.
export type RunKind="fixture"|"df13";
export type TrainingStatus="QUEUED"|"RUNNING"|"COMPLETE"|"FAILED"|"CANCELLED"|"PAUSED"|"INTERRUPTED"|"RECOVERY_REQUIRED";
export type EvaluationStatus="UNEVALUATED"|"PARTIAL"|"EVALUATED";
export type QualityStatus="UNEVALUATED"|"POSITIVE"|"NEGATIVE"|"MIXED"|"INCOMPARABLE";
export type AdoptionStatus="NOT_DETERMINED"|"ARCHIVED_CANDIDATE"|"ARCHIVED_NEGATIVE"|"ARCHIVED_UNEVALUATED";
export type RunArtifactStatus="VERIFIED"|"MISSING_OR_CHANGED"|"NOT_COMMITTED"|"NOT_APPLICABLE"|"NOT_RECHECKED"|"UNVERIFIED";
export interface RunPreflightInput{
  kind:RunKind;template_id?:string;version?:string|null;overrides:Record<string,unknown>;
  model_ref?:unknown;data_refs?:unknown;selection_id?:string|null;
  expected_plan_digest?:string|null;expected_preflight_digest?:string|null;
}
export interface RunPlanPreflight{
  scope:"STUDIO_PLAN_PREFLIGHT";run_kind:RunKind;state:"PLANNABLE"|"HOLD";plannable:boolean;
  plan_digest:string;preflight_digest:string;project_id:string;
  plan_summary:Record<string,unknown>;fields:Record<string,unknown>|Record<string,unknown>[];
  field_errors:StudioFieldError[];environment:Record<string,unknown>;resources:Record<string,unknown>;
  bindings:Record<string,unknown>;candidate_only:true;confirmation_required:true;
  runnable:false;verified_runnable:false;training_authorized:false;
  run_authorized?:false;execution_authorized?:false;reasons?:unknown[];blocking_fields?:string[];
}
export interface RunDirectionMetric{
  direction:string;state:"EVALUATED"|"UNEVALUATED";n:number|null;
  delta_corpus_chrfpp:number|null;delta_sentence_chrfpp:number|null;delta_completion:number|null;
  reference_chrfpp:number|null;candidate_chrfpp:number|null;
  candidate_severe_rate:number|null;reference_severe_rate:number|null;
  candidate_semantic_status:string|null;reference_semantic_status:string|null;
  sentence_positive_corpus_negative:boolean|null;reasons:string[];
}
export interface RunArmInfo{
  arm:string;stage_id:string;committed:boolean;stage_verified:boolean;
  export_path:string|null;artifact_digest:string|null;export_verified:boolean;verified:boolean;
  step:number|null;supervised_tokens:number|null;actual_tokens:number|null;updates:number|null;
  spec_identity:string|null;checkpoint_digest:string|null;reload_digest:string|null;
  export_receipt:Record<string,unknown>|null;scientific_adoption:string;
}
export interface RunArchiveRecord{
  scope:"RUN_ARTIFACT_ARCHIVE";version:string;project_id:string;run_id:string;kind:string;arm:string;stage_id:string;
  asset_id:string;base_asset_id:string;artifact_digest:string;base_artifact_digest:string;
  root:string;path:string;export_path:string;base_path:string;base_source_mode:string;
  parent_model_digest:string|null;tokenizer_digest:string|null;recipe_digest:string;
  dataset_digest:string|null;evaluation_digest:string|null;
  training_status:string;quality_status:QualityStatus;evaluation_status:EvaluationStatus;comparable:boolean|null;
  artifact_status:string;run_state_at_archive:string;adoption_status:AdoptionStatus;adoption_decision:string;
  base_replaced:false;replaces_base:false;base_model_unchanged:true;candidate_only:true;
  run_scope:string|null;namespace:string|null;expected_plan_digest:string;plan_digest:string;
  preflight_digest:string|null;summary_digest:string|null;native_terminal_digest:string|null;
  note:string|null;confirmed_by_user:true;runnable:false;training_authorized:false;application_runnable:false;
  selected_model_qualified:false;scientific_adoption:string;created_at:number;
  archive_receipt_digest:string;replayed?:boolean;
}
export interface RunArchivesList{
  scope:"PROJECT_RUN_ARCHIVES";project_id:string;run_id:string;records:RunArchiveRecord[];count:number;
  base_replaced:false;runnable:false;training_authorized:false;
}
export interface RunComparison{
  scope:"PROJECT_RUN_COMPARISON";project_id:string;run_id:string;kind:string;run_state:string;
  run_scope:string|null;scope_label:string|null;namespace:string|null;
  candidate_only:true;runnable:false;training_authorized:false;application_runnable:false;
  training_status:string;quality_status:QualityStatus;evaluation_status:EvaluationStatus;adoption_status:AdoptionStatus;
  adoption_decision:string|null;artifact_status:RunArtifactStatus;stage_files_verified:boolean;
  native_terminal_verified:boolean;native_terminal_digest:string|null;verified:boolean;
  comparable:boolean|null;reasons:string[];directions:Record<string,RunDirectionMetric>;
  evaluated_directions:string[];missing_directions:string[];two_direction_complete:boolean;
  retention:Record<string,unknown>;sealed_independent_eval_read:false;
  comparison_source:string|null;comparison_receipt_digest:string|null;ledger_sha256:string|null;
  reference:RunArmInfo;candidate:RunArmInfo;arms:{reference:RunArmInfo;teacher:RunArmInfo};
  export_stage:Record<string,unknown>;
  digests:Record<string,unknown>&{expected_plan_digest?:string|null;artifact_digests?:Record<string,string|null>};
  logs:Record<string,unknown>;archives:RunArchiveRecord[];
  base_replaced:false;replaces_base:false;selected_model_qualified:false;scientific_adoption:string;
}
export interface ProjectRun{
  id:string;run_id:string;plan_id:string;project_id:string;request_key:string;state:string;detail:string;
  stages:{stage_id:string;receipt:Record<string,unknown>}[];events:{sequence:number;kind:string;detail:unknown}[];
  terminal:boolean;recovery_required:boolean;cancel_requested:boolean;replayed?:boolean;
  expected_plan_digest:string;preflight_digest:string|null;summary_digest:string|null;
  completed:number;total:number|null;next:string|null;step:number|null;supervised_tokens:number|null;
  kind:string;scope:string|null;candidate_only:true;runnable:false;training_authorized:false;application_runnable:false;
  training_status:TrainingStatus;quality_status:QualityStatus;evaluation_status:EvaluationStatus;adoption_status:AdoptionStatus;
  artifact_status:RunArtifactStatus;base_replaced:false;selected_model_qualified:false;
  resume_available?:boolean;retry_available?:boolean;cancel_available?:boolean;
  digests?:Record<string,unknown>;archives?:RunArchiveRecord[];logs?:Record<string,unknown>;comparison?:RunComparison|null;
}
export interface RunSubmitInput{
  request_key:string;expected_plan_digest?:string;expected_plan_id?:string;
  expected_preflight_digest:string;confirmed:boolean;background?:boolean;
}
export interface RunArchiveInput{
  root:string;arm?:"teacher"|"reference";expected_artifact_digest:string;expected_plan_digest:string;
  confirmed:boolean;note?:string|null;
}
export interface ArtifactReloadInput{
  root:string;asset_id:string;prompt:string;mode?:"new_process"|"in_process";expected_artifact_digest?:string|null;
}
export interface ArtifactReloadResult{
  scope:"ARTIFACT_RELOAD_PROBE";project_id:string;root:string;mode:"new_process"|"in_process";process_isolated:boolean;
  server_pid:number;child_pid:number|null;exit_code:number;availability:"LOCAL_BYTES_VERIFIED";
  asset_id:string;artifact_digest:string;receipt:Record<string,unknown>&{scope:"ARTIFACT_NATIVE_RELOAD";finite:true;selected_model_qualified:false;receipt_digest:string;logits_shape:unknown[]};
  receipt_digest:string;selected_model_qualified:false;runnable:false;training_authorized:false;base_replaced:false;
}
const RUN_STATES=["QUEUED","RUNNING","COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED","RECOVERY_REQUIRED"];
const QUALITY_STATES=["UNEVALUATED","POSITIVE","NEGATIVE","MIXED","INCOMPARABLE"];
const EVAL_STATES=["UNEVALUATED","PARTIAL","EVALUATED"];
const ADOPTION_STATES=["NOT_DETERMINED","ARCHIVED_CANDIDATE","ARCHIVED_NEGATIVE","ARCHIVED_UNEVALUATED"];
const ARTIFACT_STATES=["VERIFIED","MISSING_OR_CHANGED","NOT_COMMITTED","NOT_APPLICABLE","NOT_RECHECKED","UNVERIFIED"];
function numOrNull(x:unknown):number|null{return typeof x==="number"&&Number.isFinite(x)?x:null;}
function parseDirectionMetric(d:unknown,dirKey:string):RunDirectionMetric{
  if(!obj(d)||(d.state!=="EVALUATED"&&d.state!=="UNEVALUATED"))throw Error("方向评价状态格式无效");
  if(d.state==="UNEVALUATED"&&(d.delta_corpus_chrfpp!==null||d.delta_sentence_chrfpp!==null))
    throw Error("未评价方向不得携带评价分数（拒绝伪造指标）");
  if(d.direction!=null&&d.direction!==dirKey)throw Error("方向条目与键不一致");
  return {
    direction:dirKey,state:d.state,n:typeof d.n==="number"&&Number.isInteger(d.n)?d.n:null,
    delta_corpus_chrfpp:numOrNull(d.delta_corpus_chrfpp),delta_sentence_chrfpp:numOrNull(d.delta_sentence_chrfpp),
    delta_completion:numOrNull(d.delta_completion),reference_chrfpp:numOrNull(d.reference_chrfpp),
    candidate_chrfpp:numOrNull(d.candidate_chrfpp),candidate_severe_rate:numOrNull(d.candidate_severe_rate),
    reference_severe_rate:numOrNull(d.reference_severe_rate),
    candidate_semantic_status:typeof d.candidate_semantic_status==="string"?d.candidate_semantic_status:null,
    reference_semantic_status:typeof d.reference_semantic_status==="string"?d.reference_semantic_status:null,
    sentence_positive_corpus_negative:typeof d.sentence_positive_corpus_negative==="boolean"?d.sentence_positive_corpus_negative:null,
    reasons:Array.isArray(d.reasons)?d.reasons.filter((x):x is string=>typeof x==="string"):[]
  };
}
function parseRunArm(x:unknown):RunArmInfo{
  if(!obj(x)||typeof x.committed!=="boolean"||typeof x.verified!=="boolean"||typeof x.export_verified!=="boolean"||typeof x.stage_verified!=="boolean")
    throw Error("运行分支产物结构无效");
  if(x.verified&&(!x.committed||!x.export_verified))throw Error("分支产物 verified 标志与字节校验不一致");
  return x as unknown as RunArmInfo;
}
export function parseRunArchive(x:unknown,opts?:{projectId?:string;runId?:string;expectedArtifactDigest?:string}):RunArchiveRecord{
  const r=record(x);
  if(r.scope!=="RUN_ARTIFACT_ARCHIVE"||!str(r.asset_id)||!hex64(r.asset_id)||!hex64(r.base_asset_id)||!hex64(r.artifact_digest)||
     !hex64(r.archive_receipt_digest)||!QUALITY_STATES.includes(String(r.quality_status))||
     !EVAL_STATES.includes(String(r.evaluation_status))||
     !["ARCHIVED_CANDIDATE","ARCHIVED_NEGATIVE","ARCHIVED_UNEVALUATED"].includes(String(r.adoption_status))||
     r.base_replaced!==false||r.replaces_base!==false||r.base_model_unchanged!==true||
     r.adoption_decision!=="ARCHIVE_ONLY_NO_BASE_REPLACEMENT"||r.selected_model_qualified!==false||
     r.runnable!==false||r.training_authorized!==false)
    throw Error("运行归档回执范围或字段无效（要求 base_replaced=false、候选隔离且三态独立）");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("运行归档 project_id 与当前项目不符");
  if(opts?.runId&&r.run_id!==opts.runId)throw Error("运行归档 run_id 与当前运行不符");
  if(opts?.expectedArtifactDigest&&r.artifact_digest!==opts.expectedArtifactDigest)throw Error("归档产物摘要与预期不符");
  return r as unknown as RunArchiveRecord;
}
export function parseRunComparison(x:unknown,opts?:{projectId?:string;runId?:string}):RunComparison{
  const r=record(x);
  if(r.scope!=="PROJECT_RUN_COMPARISON")throw Error("运行比较 scope 无效");
  if(r.candidate_only!==true||r.runnable!==false||r.training_authorized!==false||r.application_runnable!==false||
     r.base_replaced!==false||r.selected_model_qualified!==false||r.scientific_adoption!=="NOT_DETERMINED"||
     r.sealed_independent_eval_read!==false)
    throw Error("运行比较非候选范围或伪造训练/采纳状态");
  if(!RUN_STATES.includes(String(r.training_status))||!QUALITY_STATES.includes(String(r.quality_status))||
     !EVAL_STATES.includes(String(r.evaluation_status))||!ADOPTION_STATES.includes(String(r.adoption_status))||
     !ARTIFACT_STATES.includes(String(r.artifact_status))||typeof r.native_terminal_verified!=="boolean"||
     !Array.isArray(r.reasons)||!obj(r.directions)||!obj(r.arms)||!obj(r.digests)||!obj(r.logs)||!Array.isArray(r.archives))
    throw Error("运行比较状态字段格式无效");
  if(r.evaluation_status==="UNEVALUATED"&&r.quality_status!=="UNEVALUATED")
    throw Error("未评价运行的质量状态必须为 UNEVALUATED（不得以训练完成冒充质量）");
  if(r.directions["zh-my"]===undefined||r.directions["my-zh"]===undefined)
    throw Error("运行比较缺少双向 zh-my / my-zh 槽位");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("运行比较跨项目引用被拒绝");
  if(opts?.runId&&r.run_id!==opts.runId)throw Error("运行比较 run_id 与请求不符");
  const dirs:Record<string,RunDirectionMetric>={};
  for(const [k,v] of Object.entries(r.directions))dirs[k]=parseDirectionMetric(v,k);
  const armsR=parseRunArm(r.arms.reference),armsT=parseRunArm(r.arms.teacher);
  const archives=r.archives.map(a=>parseRunArchive(a,{projectId:opts?.projectId,runId:opts?.runId}));
  return {...r,directions:dirs,arms:{reference:armsR,teacher:armsT},reference:armsR,candidate:parseRunArm(r.candidate),archives} as unknown as RunComparison;
}
export function parseProjectRun(x:unknown,opts?:{projectId?:string;runId?:string;expectedPlanDigest?:string;expectedRequestKey?:string}):ProjectRun{
  const r=record(x);
  if(!str(r.id)||!str(r.run_id)||r.id!==r.run_id||!hex64(r.plan_id)||
     !RUN_STATES.includes(String(r.state))||typeof r.detail!=="string"||
     !Array.isArray(r.stages)||!Array.isArray(r.events)||typeof r.terminal!=="boolean")
    throw Error("项目运行状态格式无效");
  if(r.candidate_only!==true||r.runnable!==false||r.training_authorized!==false||r.application_runnable!==false||
     r.base_replaced!==false||r.selected_model_qualified!==false)
    throw Error("项目运行非候选范围或包含伪造运行/训练授权");
  if(!RUN_STATES.includes(String(r.training_status))||!QUALITY_STATES.includes(String(r.quality_status))||
     !EVAL_STATES.includes(String(r.evaluation_status))||!ADOPTION_STATES.includes(String(r.adoption_status))||
     !ARTIFACT_STATES.includes(String(r.artifact_status)))
    throw Error("项目运行三项状态字段无效");
  if(r.quality_status!=="UNEVALUATED"&&r.evaluation_status==="UNEVALUATED")
    throw Error("运行质量状态与评价状态矛盾");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("运行 project_id 与当前项目不符（跨项目拒绝）");
  if(opts?.runId&&r.id!==opts.runId)throw Error("运行 run_id 与请求不符");
  if(opts?.expectedPlanDigest&&r.expected_plan_digest!==opts.expectedPlanDigest)
    throw Error("返回运行的计划摘要与预期不符（拒绝过期摘要或串单）");
  if(opts?.expectedRequestKey&&r.request_key!==opts.expectedRequestKey)
    throw Error("返回运行的 request_key 与预期不符");
  const comparison=r.comparison===null||r.comparison===undefined?r.comparison??null:parseRunComparison(r.comparison,{projectId:opts?.projectId,runId:r.id as string});
  return {...r,comparison} as unknown as ProjectRun;
}
export function parseRunPlanPreflight(x:unknown,input?:{kind?:string;overrides?:Record<string,unknown>;template_id?:string},projectId?:string):RunPlanPreflight{
  const r=record(x);
  if(r.scope!=="STUDIO_PLAN_PREFLIGHT"||(r.run_kind!=="fixture"&&r.run_kind!=="df13"))
    throw Error("运行预检 scope 或 run_kind 无效（必须经 /runs/plan-preflight 服务端签发）");
  if(r.candidate_only!==true||r.runnable!==false||r.verified_runnable!==false||r.training_authorized!==false||
     r.run_authorized===true||r.execution_authorized===true||r.confirmation_required!==true)
    throw Error("运行预检包含伪造运行/训练授权或缺少确认要求");
  if((r.state!=="PLANNABLE"&&r.state!=="HOLD")||typeof r.plannable!=="boolean"||(r.state==="PLANNABLE")!==r.plannable)
    throw Error("运行预检 state 与 plannable 不一致");
  if(!hex64(r.plan_digest)||!hex64(r.preflight_digest)||!obj(r.plan_summary)||!(Array.isArray(r.fields)||obj(r.fields))||
     !Array.isArray(r.field_errors)||!obj(r.environment)||!obj(r.resources)||!obj(r.bindings))
    throw Error("运行预检回执格式无效");
  const fieldErrors=r.field_errors.map(fieldErrorItem);
  if(fieldErrors.some(e=>e===null)||(r.state==="PLANNABLE"&&fieldErrors.length>0))
    throw Error("运行预检 field_errors 无效");
  if(r.environment.source!=="LIVE_OBSERVED")
    throw Error("运行预检环境必须是服务端实时观测 LIVE_OBSERVED（拒绝快照伪造）");
  if(projectId&&(r.project_id!==projectId||hasForeignProjectRef(r.bindings,projectId)))
    throw Error("运行预检跨项目引用被拒绝");
  if(input?.kind&&r.run_kind!==input.kind)throw Error("运行预检 run_kind 与请求不符");
  const params=(r.plan_summary as Record<string,unknown>).parameters;
  if(input?.overrides&&obj(params)){
    for(const [k,v] of Object.entries(input.overrides)){
      if(!(k in params)||!sameJson(params[k],v))
        throw Error("运行预检 plan_summary 未消费当前参数覆盖："+k+"（拒绝过期或错配摘要）");
    }
  }
  return {...r,field_errors:fieldErrors} as unknown as RunPlanPreflight;
}
export function parseArtifactReload(x:unknown,opts?:{assetId?:string;expectedArtifactDigest?:string;mode?:"new_process"|"in_process"}):ArtifactReloadResult{
  const r=record(x);
  if(r.scope!=="ARTIFACT_RELOAD_PROBE"||!hex64(r.asset_id)||!hex64(r.artifact_digest)||
     r.availability!=="LOCAL_BYTES_VERIFIED"||r.selected_model_qualified!==false||r.runnable!==false||
     r.training_authorized!==false||r.base_replaced!==false||!obj(r.receipt))
    throw Error("资产重载探针范围或字段无效");
  const rc=r.receipt;
  if(rc.scope!=="ARTIFACT_NATIVE_RELOAD"||rc.finite!==true||rc.selected_model_qualified!==false||
     !hex64(rc.receipt_digest)||!Array.isArray(rc.logits_shape)||rc.asset_id!==r.asset_id||rc.artifact_digest!==r.artifact_digest)
    throw Error("资产原生重载回执无效（必须 finite=true 且 selected_model_qualified=false）");
  if(opts?.assetId&&r.asset_id!==opts.assetId)throw Error("重载资产 ID 与请求不符");
  if(opts?.expectedArtifactDigest&&(r.artifact_digest!==opts.expectedArtifactDigest||rc.artifact_digest!==opts.expectedArtifactDigest))
    throw Error("重载产物摘要与预期不符");
  const mode=opts?.mode??r.mode;
  if(r.mode!==mode)throw Error("重载模式与请求不符");
  if(mode==="new_process"){
    if(r.process_isolated!==true||r.exit_code!==0||typeof r.child_pid!=="number"||!Number.isInteger(r.child_pid)||
       typeof r.server_pid!=="number"||!Number.isInteger(r.server_pid)||r.child_pid<=0||r.child_pid===r.server_pid)
      throw Error("新进程重载必须返回与 server_pid 不同的真实子进程 PID 且 exit_code=0");
  }
  return r as unknown as ArtifactReloadResult;
}

// /dataset-factory endpoints. The teacher route is server-owned (no secret
// input); outputs stay CANDIDATE_ONLY with training_authorized=false.
export type FactoryLimits={rows:number;requests:number;attempts:number;attempts_per_request:number;input_bytes:number;input_tokens:number;output_tokens:number;total_reserved_tokens:number;wall_seconds:number;call_seconds:number};
export type FactorySettings={method:string;kind:string;brief:string;count:number;seed_ids:string[]|null;direction:string|null;include_seed_labels:boolean;max_new_tokens:number;row_budget:number;seed:number;weights:Record<string,number>|null;near_threshold:number;check_language:boolean;limits:FactoryLimits};
export type FactoryMethod={id:string;output_kinds:string[];requires_seed:boolean;version:string;state:string;instruction:string};
export type FactoryMethods={methods:FactoryMethod[];scope:"CANDIDATE_ONLY";training_authorized:false};
export type FactoryVersion={version_id:string;version:string;name:string;tags:string[];parent_versions:string[];provenance:Record<string,unknown>;format:string;file_sha256:string;row_provenance_status:string;
  asset:{project:string;namespace:string;kind:string;role:string;source_digest:string;parents:string[];operation_digest:Record<string,unknown>};
  scope:"TYPED_DATASET_VERSION";data_admission:"UNKNOWN";training_authorized:false};
export type FactoryAssetDetail=FactoryVersion&{preview:Record<string,unknown>[]};
export type FactoryExport={version_id:string;asset_id:string;kind:string;role:string;view:string;rows:Record<string,unknown>[];view_digest:string;jsonl:string;sha256:string;data_admission:"UNKNOWN";training_authorized:false};
export type FactoryPlanPreview={plan_id:string;recipe_id:string;generation_plan_id:string;order:string[];teacher_subject:string;source_version:string|null;planned_requests:number;remote_configured:boolean;requires_explicit_approval:true;training_authorized:false};
export type TypedDatasetRef={project:string;namespace:string;version_id:string;asset_id:string;role:"FIT";view:"TYPED_FIT_CANDIDATE"};
export type FactoryProgress={completed:number;total:number;next:string|null};
export type FactoryOperation={stage_id:string;state:"COMMITTED"|"FAILED";receipt_digest?:string;outputs?:Record<string,TypedDatasetRef>;evidence_digest?:string;candidate?:TypedDatasetRef|null};
export type FactoryStageReceipt={stage_id:string;receipt:Record<string,unknown>};
export type FactoryRunRow={id:string;plan_id:string;state:string;detail:string;cancel_requested:number;stages:FactoryStageReceipt[];events:{sequence:number;kind:string;detail:unknown}[]};
export type FactoryStatus=FactoryRunRow&{progress:FactoryProgress;latest_candidate:TypedDatasetRef|null;matched_control:{version_id:string;asset_id:string}|null;operations:FactoryOperation[];retry_available:boolean;training_authorized:false};
export type FactoryRunAccepted={id:string;candidate:TypedDatasetRef|null;background:boolean;training_authorized:false};
export type FactoryStageResult={stage_id:string;state:"COMMITTED"|"FAILED";receipt?:Record<string,unknown>;receipt_digest?:string;evidence?:Record<string,unknown>;evidence_digest?:string;training_authorized:false};
export type FactoryExperience={experience_id:string;project:string;method:string;outcome:"SCOPED_SUCCESS"|"NEGATIVE"|"BLOCKED";condition:string;lesson:string;evidence_digest:string;versions:string[];runnable:false;training_authorized:false;evidence?:Record<string,unknown>};
export class FactoryHttpError extends Error{readonly runId:string|null;
  constructor(message:string,runId:string|null){super(message);this.runId=runId}
}
const hex64=(x:unknown):x is string=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const bool=(x:unknown):x is boolean=>typeof x==="boolean";
const int=(x:unknown):x is number=>typeof x==="number"&&Number.isInteger(x);
function ref(x:unknown):TypedDatasetRef{
  if(!obj(x)||!str(x.project)||!str(x.namespace)||!hex64(x.version_id)||!hex64(x.asset_id)||x.role!=="FIT"||x.view!=="TYPED_FIT_CANDIDATE")
    throw Error("工厂候选引用无效");
  return {project:x.project,namespace:x.namespace,version_id:x.version_id,asset_id:x.asset_id,role:"FIT",view:"TYPED_FIT_CANDIDATE"};
}
function refOrNull(x:unknown):TypedDatasetRef|null{return x===null?null:ref(x)}
function version(x:unknown):FactoryVersion{
  if(!obj(x)||!hex64(x.version_id)||x.version!=="typed-dataset-registry-v2"||!str(x.name)||!str(x.format)||
     !hex64(x.file_sha256)||!str(x.row_provenance_status)||!Array.isArray(x.tags)||!x.tags.every(str)||
     !Array.isArray(x.parent_versions)||!x.parent_versions.every(hex64)||!obj(x.provenance)||!obj(x.asset)||
     !str(x.asset.project)||!str(x.asset.namespace)||!str(x.asset.kind)||x.asset.role!=="FIT"||
     !hex64(x.asset.source_digest)||!Array.isArray(x.asset.parents)||!x.asset.parents.every(hex64)||!hex64(x.asset.operation_digest)||
     x.scope!=="TYPED_DATASET_VERSION"||x.data_admission!=="UNKNOWN"||x.training_authorized!==false)
    throw Error("数据资产版本范围无效");
  return x as unknown as FactoryVersion;
}
function runRow(x:unknown):FactoryRunRow{
  if(!obj(x)||!str(x.id)||!str(x.plan_id)||typeof x.detail!=="string"||x.cancel_requested!==0&&x.cancel_requested!==1||
     !Array.isArray(x.stages)||!x.stages.every(s=>obj(s)&&str(s.stage_id)&&obj(s.receipt))||
     !Array.isArray(x.events)||!x.events.every(e=>obj(e)&&typeof e.sequence==="number"&&str(e.kind))||
     !["QUEUED","RUNNING","COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED","RECOVERY_REQUIRED"].includes(String(x.state)))
    throw Error("工厂运行状态格式无效");
  return x as unknown as FactoryRunRow;
}
export function parseFactoryMethods(x:unknown):FactoryMethods{
  if(!obj(x)||x.scope!=="CANDIDATE_ONLY"||x.training_authorized!==false||!Array.isArray(x.methods))throw Error("工厂方法目录范围无效");
  const methods=x.methods.map((m):FactoryMethod=>{
    if(!obj(m)||!str(m.id)||!str(m.version)||!str(m.state)||!str(m.instruction)||!Array.isArray(m.output_kinds)||
       !m.output_kinds.every(str)||new Set(m.output_kinds).size!==m.output_kinds.length||!bool(m.requires_seed))
      throw Error("工厂方法条目无效");
    return {id:m.id,output_kinds:m.output_kinds,requires_seed:m.requires_seed,version:m.version,state:m.state,instruction:m.instruction};
  });
  if(new Set(methods.map(m=>m.id)).size!==methods.length)throw Error("工厂方法目录重复");
  return {methods,scope:"CANDIDATE_ONLY",training_authorized:false};
}
export function parseFactoryAssets(x:unknown):FactoryVersion[]{
  if(!Array.isArray(x))throw Error("工厂资产列表无效");
  const ids=x.map(version);
  if(new Set(ids.map(v=>v.version_id)).size!==ids.length)throw Error("工厂资产列表重复");
  return ids;
}
export function parseFactoryAssetDetail(x:unknown):FactoryAssetDetail{
  const v=version(x);
  if(!obj(x)||!Array.isArray(x.preview)||!x.preview.every(row=>obj(row)))throw Error("工厂资产预览无效");
  return {...v,preview:x.preview as Record<string,unknown>[]};
}
export function parseFactoryExport(x:unknown,versionId:string):FactoryExport{
  if(!obj(x)||!hex64(x.version_id)||x.version_id!==versionId||!hex64(x.asset_id)||!str(x.kind)||x.role!=="FIT"||
     !str(x.view)||!Array.isArray(x.rows)||!x.rows.every(r=>obj(r))||!str(x.view_digest)||
     typeof x.jsonl!=="string"||!hex64(x.sha256)||x.data_admission!=="UNKNOWN"||x.training_authorized!==false)
    throw Error("资产导出范围无效");
  return x as unknown as FactoryExport;
}
export function parseFactoryPlan(x:unknown,sourceVersion:string|null):FactoryPlanPreview{
  if(!obj(x)||!hex64(x.plan_id)||!hex64(x.recipe_id)||!hex64(x.generation_plan_id)||!Array.isArray(x.order)||
     !x.order.every(str)||!x.order.length||!str(x.teacher_subject)||(x.source_version!==null&&!hex64(x.source_version))||
     (x.source_version??null)!==sourceVersion||!int(x.planned_requests)||x.planned_requests<0||
     !bool(x.remote_configured)||x.requires_explicit_approval!==true||x.training_authorized!==false)
    throw Error("工厂计划预览范围无效");
  return x as unknown as FactoryPlanPreview;
}
export function parseFactoryStatus(x:unknown):FactoryStatus{
  const row=runRow(x);
  if(!obj(x)||!obj(x.progress)||!int(x.progress.completed)||x.progress.completed<0||
     !int(x.progress.total)||x.progress.total<1||(x.progress.next!==null&&!str(x.progress.next))||
     x.progress.completed>x.progress.total||!Array.isArray(x.operations)||
     !x.operations.every(o=>obj(o)&&str(o.stage_id)&&(o.state==="COMMITTED"||o.state==="FAILED")&&
       (o.state!=="COMMITTED"||str(o.receipt_digest)&&obj(o.outputs))&&(o.state!=="FAILED"||str(o.evidence_digest)))||
     !bool(x.retry_available)||x.training_authorized!==false)
    throw Error("工厂进度状态范围无效");
  const s=x as unknown as FactoryStatus;
  s.latest_candidate=refOrNull(x.latest_candidate);
  s.matched_control=obj(x.matched_control)&&hex64(x.matched_control.version_id)&&hex64(x.matched_control.asset_id)
    ?{version_id:x.matched_control.version_id,asset_id:x.matched_control.asset_id}:null;
  s.operations=(x.operations as FactoryOperation[]).map(o=>({...o,outputs:o.state==="COMMITTED"?Object.fromEntries(
    Object.entries(o.outputs??{}).map(([k,v])=>[k,ref(v)])):undefined,candidate:o.state==="FAILED"?refOrNull(o.candidate??null):undefined}));
  return s;
}
function parseRunAccepted(x:unknown):FactoryRunAccepted{
  if(!obj(x)||x.training_authorized!==false||!obj(x.run))throw Error("工厂启动响应范围无效");
  if(x.background===true){
    const s=parseFactoryStatus(x.run);
    if(x.candidate!==null)throw Error("后台启动不应携带候选");
    return {id:s.id,candidate:null,background:true,training_authorized:false};
  }
  const row=runRow(x.run);
  return {id:row.id,candidate:refOrNull(x.candidate),background:false,training_authorized:false};
}
export function parseFactoryStage(x:unknown,stageId:string):FactoryStageResult{
  if(!obj(x)||!str(x.stage_id)||x.stage_id!==stageId||x.training_authorized!==false||
     (x.state!=="COMMITTED"&&x.state!=="FAILED"))throw Error("工厂阶段结果范围无效");
  if(x.state==="COMMITTED"&&!obj(x.receipt)||!str(x.receipt_digest)&&!str(x.evidence_digest))throw Error("工厂阶段结果范围无效");
  return x as unknown as FactoryStageResult;
}
export function parseFactoryExperiences(x:unknown):FactoryExperience[]{
  if(!Array.isArray(x))throw Error("工厂经验列表无效");
  const ids=x.map((e):FactoryExperience=>{
    if(!obj(e)||!hex64(e.experience_id)||!str(e.project)||!str(e.method)||
       !["SCOPED_SUCCESS","NEGATIVE","BLOCKED"].includes(String(e.outcome))||!str(e.condition)||!str(e.lesson)||
       !hex64(e.evidence_digest)||!Array.isArray(e.versions)||!e.versions.every(hex64)||e.runnable!==false||e.training_authorized!==false||
       (e.evidence!==undefined&&e.evidence!==null&&!obj(e.evidence)))
      throw Error("工厂经验记录范围无效");
    return e as unknown as FactoryExperience;
  });
  if(new Set(ids.map(e=>e.experience_id)).size!==ids.length)throw Error("工厂经验列表重复");
  return ids;
}
export interface FactoryRunInput{settings:FactorySettings;source_version:string|null;request_key:string;expected_plan_id:string;approved:true;retry?:boolean;background?:boolean}
export interface FactoryClient{
  methods(project:string):Promise<FactoryMethods>;
  importAsset(project:string,input:{path:string;name:string;kind:string;expected_sha256:string;mapping?:Record<string,string>}):Promise<FactoryVersion>;
  assets(project:string):Promise<FactoryVersion[]>;
  assetDetail(project:string,versionId:string):Promise<FactoryAssetDetail>;
  assetExport(project:string,versionId:string,view:string):Promise<FactoryExport>;
  plan(project:string,settings:FactorySettings,sourceVersion:string|null):Promise<FactoryPlanPreview>;
  run(project:string,input:FactoryRunInput):Promise<FactoryRunAccepted>;
  status(project:string,runId:string):Promise<FactoryStatus>;
  stage(project:string,runId:string,stageId:string):Promise<FactoryStageResult>;
  experiences(project:string,method?:string,outcome?:string):Promise<FactoryExperience[]>;
  cancel(runId:string):Promise<FactoryRunRow>;
}
export function factoryClient(fetcher:typeof fetch=fetch):FactoryClient{
  async function request(path:string,body?:unknown):Promise<unknown>{
    const response=await fetcher("/api/v1"+path,body===undefined?{headers:{Accept:"application/json"}}:
      {method:"POST",headers:{Accept:"application/json","Content-Type":"application/json"},body:JSON.stringify(body)});
    if(!response.headers.get("content-type")?.includes("application/json"))throw Error("无法连接本地 JSON API (HTTP "+response.status+")");
    const result=await response.json();
    if(!response.ok){
      const detail=obj(result)&&typeof result.detail==="string"?result.detail:"请求未通过，请检查输入及服务状态";
      const runId=obj(result)&&str(result.run_id)?result.run_id:null;
      throw new FactoryHttpError("HTTP "+response.status+"："+detail,runId);
    }
    return result;
  }
  const base=(id:string)=>"/projects/"+enc(id)+"/dataset-factory";
  return {
    methods:async project=>parseFactoryMethods(await request(base(project)+"/methods")),
    importAsset:async(project,input)=>version(await request(base(project)+"/import",{path:input.path,name:input.name,kind:input.kind,
      expected_sha256:input.expected_sha256,...(input.mapping?{mapping:input.mapping}:{})})),
    assets:async project=>parseFactoryAssets(await request(base(project)+"/assets")),
    assetDetail:async(project,versionId)=>{if(!hex64(versionId))throw Error("无效数据版本");return parseFactoryAssetDetail(await request(base(project)+"/assets/"+enc(versionId)))},
    assetExport:async(project,versionId,view)=>parseFactoryExport(await request(base(project)+"/assets/"+enc(versionId)+"/export?view="+enc(view)),versionId),
    plan:async(project,settings,sourceVersion)=>parseFactoryPlan(await request(base(project)+"/plan",
      {settings,source_version:sourceVersion}),sourceVersion),
    run:async(project,input)=>parseRunAccepted(await request(base(project)+"/run",{
      settings:input.settings,source_version:input.source_version,request_key:input.request_key,
      expected_plan_id:input.expected_plan_id,approved:input.approved,
      ...(input.retry?{retry:true}:{}),...(input.background?{background:true}:{})})),
    status:async(project,runId)=>parseFactoryStatus(await request(base(project)+"/runs/"+enc(runId))),
    stage:async(project,runId,stageId)=>parseFactoryStage(await request(base(project)+"/runs/"+enc(runId)+"/stages/"+enc(stageId)),stageId),
    experiences:async(project,method,outcome)=>parseFactoryExperiences(await request(base(project)+"/experience"+
      (method||outcome?"?"+[method?"method="+enc(method):"",outcome?"outcome="+enc(outcome):""].filter(Boolean).join("&"):""))),
    cancel:async runId=>runRow(await request("/runs/"+enc(runId)+"/cancel",{}))
  };
}
