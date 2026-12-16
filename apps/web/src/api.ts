export type Project = { id: string; name: string; domain: string };
export type Resource = { device: string; state: "AVAILABLE"|"BUSY"|"UNKNOWN"; detail: string };
export type Workspace = {
  projects: Project[];
  resources: Resource[];
  capabilities: Record<string, "SUPPORTED"|"PENDING"|"UNSUPPORTED">;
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
    if(val!=="SUPPORTED"&&val!=="PENDING"&&val!=="UNSUPPORTED") throw Error("服务返回的能力状态不正确");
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
export function toolClient(fetcher:typeof fetch=fetch):ToolClient{
  async function request(path:string,body?:unknown):Promise<unknown>{
    const response=await fetcher("/api/v1"+path,body===undefined?{headers:{Accept:"application/json"}}:
      {method:"POST",headers:{Accept:"application/json","Content-Type":"application/json"},body:JSON.stringify(body)});
    if(!response.headers.get("content-type")?.includes("application/json"))throw Error("无法连接本地 JSON API (HTTP "+response.status+")");
    const result=await response.json();
    if(!response.ok)throw Error("HTTP "+response.status+"："+(obj(result)&&typeof result.detail==="string"?result.detail:"请求未通过，请检查输入及服务状态"));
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
    }
  };
}
