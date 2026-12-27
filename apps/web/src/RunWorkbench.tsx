import {useEffect,useMemo,useReducer,useRef,useState} from "react";import {Alert,Button,Card,Checkbox,Col,Collapse,Descriptions,Empty,Input,InputNumber,Progress,Row,Select,Space,Table,Tag,Typography} from "antd";
import {StudioHttpError,createDagExecutionClient,redactLogText,redactSecrets,sortPlanRunsDesc,parseExecutionDeepLink,buildExecutionDeepLink,diagnosticSessionId,isDagOfflineError} from "./api.ts";
import type {
  PairAssessment,ProjectRun,QualityStatus,RunComparison,RunKind,RunPlanPreflight,
  RunArchiveRecord,ArtifactReloadResult,StudioFieldError,StudioTemplateSummary,ToolClient,
  ChatView,DagExecutionClient,DagPlanSummary,DagPlanDetail,DagRunView,DagTaskDetail,DagLogEntry,DagLogPage,
  DagTaskAttempt,DagRunAction,ExecutionDeepLink,
} from "./api.ts";
import {ElementChat,ElementDag,type DeMessage,type DeTask} from "./elements/index.tsx";
import {PLAN_TASK_TYPES,RunPreflightPanel,createRunPreflightClient} from "./RunPreflight.tsx";
import type {PlanTaskType,RunPreflightClient} from "./RunPreflight.tsx";
import {GenerationReturnPanel} from "./exchange/GenerationReturnPanel.tsx";
import {createGenerationReturnHttpClient} from "./exchange/generationClient.ts";
import type {GenerationReturnClient} from "./exchange/generationClient.ts";
import {ResourceEtaPanel} from "./environments/ResourceMonitorPanel.tsx";

const defaultGenerationReturnClient=createGenerationReturnHttpClient();

export function independentEvalNodeHref(project:string,runId:string,taskId:string):string{
  return "?source=node&scenario=bidirectional_improve&run_id="+encodeURIComponent(runId)
    +"&task_ids="+encodeURIComponent(taskId)+"#/legacy/evaluation/"+encodeURIComponent(project);
}

type RecordValue=Record<string,unknown>;
const isObj=(v:unknown):v is RecordValue=>!!v&&typeof v==="object"&&!Array.isArray(v);

export function isGeminiExchangeHandoff(h:unknown):boolean{
  if(!isObj(h))return false;
  if(h.channel==="gemini_exchange")return true;
  const cur=isObj(h.cursor)?h.cursor:null;
  const contract=cur&&isObj(cur.handoff_contract)?cur.handoff_contract:null;
  return !!contract&&contract.channel==="gemini_exchange";
}
const text=(v:unknown)=>v==null||v===""?"—":typeof v==="string"?v:JSON.stringify(v);
const hex64=(x:unknown):x is string=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const numText=(v:number|null,signed=false):string=>{
  if(v===null||v===undefined||!Number.isFinite(v))return "—";
  return (signed&&v>0?"+":"")+v.toFixed(3);
};
export const RUN_TERMINAL_STATES=new Set(["COMPLETE","FAILED","CANCELLED"]);
export const RUN_INVALIDATED_NOTICE="运行配置已修改：旧预检与确认已失效，输入值已保留；请重新运行预检并再次显式确认。";
const CONFIRM_LABEL="确认提交当前候选运行计划";
export const RUN_BUTTONS={
  preflight:"运行计划预检",
  submit:"提交候选运行",
  cancel:"取消候选运行",
  resume:"恢复运行",
  retry:"重试运行",
  refresh:"刷新运行状态",
  compare:"加载双向比较",
  archive:"注册并归档产物",
  reload:"新进程重载探针",
} as const;

export type RunWorkbenchTools=Pick<ToolClient,
  "studioTemplates"|"assessPair"|"confirmPair"|
  "runPlanPreflight"|"runSubmit"|"projectRuns"|"projectRun"|"runCancel"|"runResume"|"runRetry"|
  "runComparison"|"runArchives"|"runArchive"|"artifactReload">;

export type RunWorkbenchBusy="init"|"preflight"|"submit"|"cancel"|"resume"|"retry"|"compare"|"archive"|"reload"|"selection"|"list"|null;
export interface RunWorkbenchState{
  project:string;kind:RunKind;templates:StudioTemplateSummary[];templatesLoaded:boolean;
  templateId:string;version:string|undefined;overrides:Record<string,unknown>;
  modelRef:string;dataRefsText:string;selectionId:string;extraOverridesText:string;
  preflight:RunPlanPreflight|null;preflightSignature:string|null;confirmed:boolean;requestKey:string|null;
  assessment:PairAssessment|null;selectedPairKey:string|null;
  runId:string;run:ProjectRun|null;comparison:RunComparison|null;runs:ProjectRun[];
  comparisonScope:"legacy"|"contract";comparisonXLanguage:string;
  pollEnabled:boolean;lastSubmitReplayed:boolean|null;
  archiveRoot:string;archiveArm:"teacher"|"reference";archiveConfirmed:boolean;archiveNote:string;
  archiveResult:RunArchiveRecord|null;
  reloadAssetId:string;reloadExpectedDigest:string|null;reloadPrompt:string;reloadResult:ArtifactReloadResult|null;
  fieldErrors:StudioFieldError[];error:string|null;notice:string|null;busy:RunWorkbenchBusy;epoch:number;
}

export type RunWorkbenchAction=
  |{type:"request/start";busy:RunWorkbenchBusy;clearPreflight?:boolean}
  |{type:"init/success";templates:StudioTemplateSummary[];runs:ProjectRun[]}
  |{type:"preflight/success";preflight:RunPlanPreflight;signature:string;requestKey:string;epoch:number}
  |{type:"preflight/failure";message:string;fieldErrors:StudioFieldError[];epoch:number}
  |{type:"confirm/set";confirmed:boolean}
  |{type:"selection/assessment";assessment:PairAssessment;pairKey:string|null}
  |{type:"selection/pairKey";pairKey:string}
  |{type:"selection/confirmed";selectionId:string}
  |{type:"kind/change";kind:RunKind}
  |{type:"edit/field";field:string;value:unknown}
  |{type:"edit/modelRef";value:string}
  |{type:"edit/dataRefs";value:string}
  |{type:"edit/selectionId";value:string}
  |{type:"edit/extraOverrides";value:string}
  |{type:"select/template";templateId:string;version:string|undefined}
  |{type:"select/version";version:string}
  |{type:"edit/archiveRoot";value:string}
  |{type:"edit/archiveArm";value:"teacher"|"reference"}
  |{type:"edit/archiveConfirmed";value:boolean}
  |{type:"edit/archiveNote";value:string}
  |{type:"edit/reloadAssetId";value:string}
  |{type:"edit/reloadPrompt";value:string}
  |{type:"run/select";runId:string}
  |{type:"run/adopt";run:ProjectRun;replayed?:boolean}
  |{type:"run/status";run:ProjectRun}
  |{type:"run/pollError";message:string}
  |{type:"compare/success";comparison:RunComparison}
  |{type:"comparisonScope/change";scope:"legacy"|"contract";xLanguage?:string}
  |{type:"list/success";runs:ProjectRun[]}
  |{type:"requestKey/rotate";requestKey:string}
  |{type:"action/failure";message:string}
  |{type:"archive/start"}
  |{type:"archive/success";record:RunArchiveRecord}
  |{type:"archive/failure";message:string}
  |{type:"reload/start"}
  |{type:"reload/success";result:ArtifactReloadResult}
  |{type:"reload/failure";message:string}
  |{type:"busy/done"}
  |{type:"notice/set";message:string};

export function runWorkbenchInitialState(project:string):RunWorkbenchState{
  return {
    project,kind:"fixture",templates:[],templatesLoaded:false,
    templateId:"teacher-assisted-lora",version:"1.1.0",
    overrides:{rank:4,learning_rate:0.0001,max_steps:2},
    modelRef:"",dataRefsText:"",selectionId:"",extraOverridesText:"",
    preflight:null,preflightSignature:null,confirmed:false,requestKey:null,
    assessment:null,selectedPairKey:null,
    runId:"",run:null,comparison:null,runs:[],comparisonScope:"legacy",comparisonXLanguage:"my",pollEnabled:false,lastSubmitReplayed:null,
    archiveRoot:"",archiveArm:"teacher",archiveConfirmed:false,archiveNote:"",
    archiveResult:null,reloadAssetId:"",reloadExpectedDigest:null,reloadPrompt:"fit_src",reloadResult:null,
    fieldErrors:[],error:null,notice:null,busy:null,epoch:0,
  };
}

export function runConfigSignature(state:RunWorkbenchState):string{
  return JSON.stringify([
    state.kind,state.templateId,state.version??null,state.overrides,
    state.modelRef.trim(),state.dataRefsText.trim(),state.selectionId.trim(),state.extraOverridesText.trim(),
  ]);
}

const touchRun=(state:RunWorkbenchState,patch:Partial<RunWorkbenchState>,notice?:string):RunWorkbenchState=>({
  ...state,...patch,
  preflight:null,preflightSignature:null,confirmed:false,requestKey:null,
  fieldErrors:[],error:null,busy:null,
  notice:notice??(state.preflight?RUN_INVALIDATED_NOTICE:state.notice),epoch:state.epoch+1,
});

const upsertRun=(list:ProjectRun[],run:ProjectRun):ProjectRun[]=>{
  const i=list.findIndex(x=>x.id===run.id);
  if(i<0)return [run,...list];
  const next=[...list];next[i]=run;return next;
};

export function runWorkbenchReducer(state:RunWorkbenchState,action:RunWorkbenchAction):RunWorkbenchState{
  switch(action.type){
    case "request/start":
      return {...state,busy:action.busy,error:null,
        ...(action.clearPreflight?{preflight:null,preflightSignature:null,confirmed:false,requestKey:null}:{})};
    case "init/success":{
      const hasCur=action.templates.some(t=>t.template_id===state.templateId);
      const tid=hasCur?state.templateId:(action.templates.find(t=>t.template_id==="teacher-assisted-lora")?.template_id??action.templates[0]?.template_id??state.templateId);
      const versions=action.templates.filter(t=>t.template_id===tid).map(t=>t.version);
      const ver=state.version&&versions.includes(state.version)?state.version:versions[0];
      return {...state,templates:action.templates,templatesLoaded:true,templateId:tid,version:ver,runs:action.runs,busy:null,error:null};
    }
    case "preflight/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,preflight:action.preflight,preflightSignature:action.signature,requestKey:action.requestKey,
        confirmed:false,fieldErrors:[],error:null,notice:null,busy:null};
    case "preflight/failure":
      if(action.epoch!==state.epoch)return state;
      return {...state,preflight:null,preflightSignature:null,confirmed:false,requestKey:null,
        fieldErrors:action.fieldErrors,error:action.message,busy:null};
    case "confirm/set":
      return {...state,confirmed:action.confirmed&&freshPlannablePreflight(state)};
    case "selection/assessment":{
      const first=action.assessment.pairs.find(p=>p.state==="CANDIDATE");
      const pk=action.pairKey??(first?first.teacher+":"+first.student:null);
      return {...state,assessment:action.assessment,selectedPairKey:pk,busy:null,error:null};
    }
    case "selection/pairKey":return {...state,selectedPairKey:action.pairKey};
    case "selection/confirmed":
      return touchRun(state,{selectionId:action.selectionId},"选型已确认并绑定 selection_id；旧预检已失效，请重新预检。");
    case "kind/change":{
      const defaults:Record<string,unknown>=action.kind==="fixture"?{rank:4,learning_rate:0.0001,max_steps:2}:{};
      const tpl=action.kind==="fixture"?"teacher-assisted-lora":state.templateId;
      return touchRun(state,{kind:action.kind,overrides:defaults,templateId:tpl,version:action.kind==="fixture"?"1.1.0":state.version,selectionId:action.kind==="fixture"?state.selectionId:""},RUN_INVALIDATED_NOTICE);
    }
    case "edit/field":
      return touchRun(state,{overrides:{...state.overrides,[action.field]:action.value}});
    case "edit/modelRef":return touchRun(state,{modelRef:action.value});
    case "edit/dataRefs":return touchRun(state,{dataRefsText:action.value});
    case "edit/selectionId":return touchRun(state,{selectionId:action.value});
    case "edit/extraOverrides":return touchRun(state,{extraOverridesText:action.value});
    case "select/template":
      return touchRun(state,{templateId:action.templateId,version:action.version},"模板已切换：旧预检已失效，请重新预检。");
    case "select/version":return touchRun(state,{version:action.version});
    case "edit/archiveRoot":return {...state,archiveRoot:action.value,archiveResult:null,reloadResult:null};
    case "edit/archiveArm":return {...state,archiveArm:action.value,archiveConfirmed:false,archiveResult:null};
    case "edit/archiveConfirmed":return {...state,archiveConfirmed:action.value};
    case "edit/archiveNote":return {...state,archiveNote:action.value};
    case "edit/reloadAssetId":return {...state,reloadAssetId:action.value,reloadResult:null};
    case "edit/reloadPrompt":return {...state,reloadPrompt:action.value,reloadResult:null};
    case "run/select":{
      const known=state.runs.find(r=>r.id===action.runId)??null;
      return {...state,runId:action.runId,run:known,comparison:known?.comparison??null,
        pollEnabled:action.runId.trim().length>0,archiveResult:null,reloadResult:null,error:null,
        reloadAssetId:known?.archives?.length?known.archives[known.archives.length-1]!.asset_id:state.reloadAssetId,
        reloadExpectedDigest:known?.archives?.length?known.archives[known.archives.length-1]!.artifact_digest:state.reloadExpectedDigest};
    }
    case "run/adopt":{
      const archives=action.run.archives??[];
      const latest=archives.length?archives[archives.length-1]!:null;
      return {...state,runId:action.run.id,run:action.run,comparison:action.run.comparison??null,
        runs:upsertRun(state.runs,action.run),pollEnabled:!RUN_TERMINAL_STATES.has(action.run.state),
        lastSubmitReplayed:action.replayed??action.run.replayed??false,
        archiveResult:null,reloadResult:null,busy:null,error:null,
        ...(latest?{reloadAssetId:latest.asset_id,reloadExpectedDigest:latest.artifact_digest}:{})};
    }
    case "run/status":{
      if(state.runId&&state.runId!==action.run.id)return state;
      const archives=action.run.archives??[];
      const latest=archives.length?archives[archives.length-1]!:null;
      const shouldContinuePoll=state.pollEnabled&&!RUN_TERMINAL_STATES.has(action.run.state);
      return {...state,run:action.run,comparison:action.run.comparison??state.comparison,
        runs:upsertRun(state.runs,action.run),pollEnabled:shouldContinuePoll,
        ...(latest?{reloadAssetId:state.reloadAssetId||latest.asset_id,reloadExpectedDigest:state.reloadExpectedDigest??latest.artifact_digest}:{})};
    }
    case "run/pollError":return {...state,pollEnabled:false,error:action.message};
    case "compare/success":
      if(state.runId&&state.runId!==action.comparison.run_id)return state;
      return {...state,comparison:action.comparison,busy:null,error:null};
    case "comparisonScope/change":
      return {...state,comparisonScope:action.scope,
        comparisonXLanguage:action.xLanguage??state.comparisonXLanguage,comparison:null};
    case "list/success":return {...state,runs:action.runs,busy:null};
    case "requestKey/rotate":return {...state,requestKey:action.requestKey};
    case "action/failure":return {...state,error:action.message,busy:null};
    case "archive/start":return {...state,archiveResult:null,error:null,busy:"archive"};
    case "archive/success":return {...state,archiveResult:action.record,
      reloadAssetId:action.record.asset_id,reloadExpectedDigest:action.record.artifact_digest,
      archiveConfirmed:false,busy:null,error:null};
    case "archive/failure":return {...state,archiveResult:null,error:action.message,busy:null};
    case "reload/start":return {...state,reloadResult:null,error:null,busy:"reload"};
    case "reload/success":return {...state,reloadResult:action.result,busy:null,error:null};
    case "reload/failure":return {...state,reloadResult:null,error:action.message,busy:null};
    case "busy/done":return {...state,busy:null};
    case "notice/set":return {...state,notice:action.message};
    default:return state;
  }
}

export function freshPlannablePreflight(state:RunWorkbenchState):boolean{
  const p=state.preflight;
  if(!p)return false;
  return p.state==="PLANNABLE"&&p.plannable===true&&p.run_kind===state.kind&&
    p.candidate_only===true&&p.runnable===false&&p.training_authorized===false&&
    p.environment?.source==="LIVE_OBSERVED"&&state.preflightSignature===runConfigSignature(state);
}

export function runSubmitGate(state:RunWorkbenchState):{ok:boolean;reason:string|null}{
  if(state.busy!==null&&state.busy!=="preflight")return {ok:false,reason:"其他操作正在进行中"};
  if(!freshPlannablePreflight(state))
    return {ok:false,reason:"需要当前输入对应的服务端签发 LIVE_OBSERVED PLANNABLE 预检（任何编辑后必须重新预检）"};
  if(!state.confirmed)return {ok:false,reason:"预检 PLANNABLE 后须显式勾选确认当前计划（确认后编辑会再次失效）"};
  if(!state.requestKey)return {ok:false,reason:"缺少绑定当前预检的 request_key，请重新预检"};
  return {ok:true,reason:null};
}

export function archiveGate(state:RunWorkbenchState):{ok:boolean;reason:string|null}{
  if(state.busy!==null)return {ok:false,reason:"操作进行中"};
  if(!state.archiveRoot.trim())return {ok:false,reason:"请填写服务端授权的归档资产根目录"};
  if(!state.archiveConfirmed)return {ok:false,reason:"请显式勾选确认归档且不替换基座"};
  const comp=state.comparison??state.run?.comparison??null;
  if(!comp)return {ok:false,reason:"请先加载运行状态或双向比较（需要已校验产物摘要）"};
  const armInfo=comp.arms?.[state.archiveArm];
  if(!armInfo||!armInfo.committed)return {ok:false,reason:"所选分支尚未提交产物阶段"};
  if(!armInfo.verified||!armInfo.export_verified||!hex64(armInfo.artifact_digest))
    return {ok:false,reason:"所选分支产物缺失或字节校验未通过，禁止归档"};
  const pd=comp.digests?.expected_plan_digest??state.run?.expected_plan_digest;
  if(!hex64(pd))return {ok:false,reason:"缺少运行计划摘要"};
  return {ok:true,reason:null};
}

export function reloadGate(state:RunWorkbenchState):{ok:boolean;reason:string|null}{
  if(state.busy!==null)return {ok:false,reason:"操作进行中"};
  if(!state.archiveRoot.trim())return {ok:false,reason:"请填写资产根目录"};
  if(!hex64(state.reloadAssetId))return {ok:false,reason:"请提供有效的 64 位归档资产 asset_id"};
  if(!state.reloadPrompt.trim()||state.reloadPrompt.length>512)return {ok:false,reason:"探针 Prompt 不能为空且不超过 512 字符"};
  return {ok:true,reason:null};
}

function hasForeignProject(value:unknown,projectId:string,depth=0):boolean{
  if(!projectId||depth>8||value===null||value===undefined)return false;
  if(Array.isArray(value))return value.some(v=>hasForeignProject(v,projectId,depth+1));
  if(!isObj(value))return false;
  for(const k of ["project","project_id"])if(typeof value[k]==="string"&&value[k]!==projectId)return true;
  return Object.values(value).some(v=>hasForeignProject(v,projectId,depth+1));
}

export type RunPreflightParts=
  |{ok:true;input:{kind:RunKind;template_id:string;version?:string;overrides:Record<string,unknown>;model_ref:unknown;data_refs:unknown;selection_id:string|null}}
  |{ok:false;error:StudioFieldError};

export function buildRunPreflightParts(state:RunWorkbenchState):RunPreflightParts{
  let extra:RecordValue={};
  const extraText=state.extraOverridesText.trim();
  if(extraText){
    try{const p:unknown=JSON.parse(extraText);if(!isObj(p))throw Error("not object");extra=p;}
    catch{return {ok:false,error:{field:"overrides",code:"INVALID_JSON",reason:"附加覆盖 JSON 无效或不是对象；输入已保留"}};}
  }
  const overrides:Record<string,unknown>={...extra,...state.overrides};
  const ns=overrides.namespace_id;
  if(ns!==undefined&&ns!=="engineering_fixture")
    return {ok:false,error:{field:"namespace_id",code:"CANDIDATE_NAMESPACE_ONLY",reason:"T05B 工作台仅开放 engineering_fixture 候选命名空间；application 命名空间与 application-studio 执行在服务端 fail-closed"}};
  for(const flag of ["runnable","training_authorized","run_authorized","verified_runnable","supported","admission","command"]){
    if(flag in overrides)
      return {ok:false,error:{field:"overrides",code:"FORGED_CLAIM",reason:"覆盖项不得声明权限、支持状态或命令字段："+flag}};
  }
  if(state.kind==="fixture"){
    const sid=state.selectionId.trim();
    if(sid&&!hex64(sid))return {ok:false,error:{field:"selection_id",code:"INVALID_SELECTION_ID",reason:"selection_id 必须为 64 位十六进制摘要"}};
    return {ok:true,input:{kind:"fixture",template_id:state.templateId||"teacher-assisted-lora",
      ...(state.version?{version:state.version}:{}),overrides,model_ref:null,data_refs:null,selection_id:sid||null}};
  }
  const mr=state.modelRef.trim(),dr=state.dataRefsText.trim();
  if(!mr)return {ok:false,error:{field:"model_ref",code:"MODEL_REF_REQUIRED",reason:"DF13 候选需要本地学生模型目录（model_ref）"}};
  if(!dr)return {ok:false,error:{field:"data_refs",code:"DATA_REFS_REQUIRED",reason:"DF13 候选需要本地 pilot 目录（含 manifest 与分角色 JSONL）"}};
  let model_ref:unknown=mr,data_refs:unknown=dr;
  if(mr.startsWith("{")){
    try{const p:unknown=JSON.parse(mr);if(!isObj(p))throw Error("x");model_ref=p;}
    catch{return {ok:false,error:{field:"model_ref",code:"INVALID_JSON",reason:"model_ref JSON 无效；输入已保留"}};}
  }
  if(dr.startsWith("[")||dr.startsWith("{")){
    try{data_refs=JSON.parse(dr);}catch{return {ok:false,error:{field:"data_refs",code:"INVALID_JSON",reason:"data_refs JSON 无效；输入已保留"}};}
  }
  if(hasForeignProject(model_ref,state.project))
    return {ok:false,error:{field:"model_ref",code:"CROSS_PROJECT_REFERENCE",reason:"model_ref 包含跨项目引用，已拒绝"}};
  if(hasForeignProject(data_refs,state.project))
    return {ok:false,error:{field:"data_refs",code:"CROSS_PROJECT_REFERENCE",reason:"data_refs 包含跨项目引用，已拒绝"}};
  return {ok:true,input:{kind:"df13",template_id:state.templateId||"teacher-assisted-lora",
    ...(state.version?{version:state.version}:{}),overrides,model_ref,data_refs,selection_id:null}};
}

export interface RunWorkbenchActions{
  loadInitial:()=>Promise<void>;
  refreshRuns:()=>Promise<void>;
  refreshRun:(runId?:string)=>Promise<void>;
  editKind:(kind:RunKind)=>void;
  editField:(field:string,value:unknown)=>void;
  editModelRef:(value:string)=>void;
  editDataRefs:(value:string)=>void;
  editSelectionId:(value:string)=>void;
  editExtraOverrides:(value:string)=>void;
  selectTemplate:(templateId:string,version?:string)=>void;
  setConfirmed:(value:boolean)=>void;
  assessSelection:(maxNewTokens?:number)=>Promise<void>;
  selectPairKey:(value:string)=>void;
  confirmSelection:()=>Promise<void>;
  preflight:()=>Promise<boolean>;
  submit:(forceNewKey?:boolean)=>Promise<boolean>;
  selectRun:(runId:string)=>void;
  openRunIdInput:(value:string)=>void;
  cancel:()=>Promise<void>;
  resume:()=>Promise<void>;
  retry:()=>Promise<void>;
  openComparison:()=>Promise<void>;
  setComparisonScope?:(scope:"legacy"|"contract",xLanguage?:string)=>void;
  editArchiveRoot:(value:string)=>void;
  editArchiveArm:(value:"teacher"|"reference")=>void;
  setArchiveConfirmed:(value:boolean)=>void;
  editArchiveNote:(value:string)=>void;
  archive:()=>Promise<boolean>;
  editReloadAssetId:(value:string)=>void;
  editReloadPrompt:(value:string)=>void;
  reloadProbe:()=>Promise<boolean>;
}

export const STORAGE_RUN_KEY=(project:string)=>"xmodel.t05b.run."+project;
function defaultRequestKey():string{
  return globalThis.crypto?.randomUUID?.()??("req-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,12));
}
function errMsg(e:unknown):string{
  if(e instanceof StudioHttpError)return e.message+(e.fieldErrors.length?"（"+e.fieldErrors.map(f=>f.field+": "+f.reason).join("；")+"）":"");
  return e instanceof Error?e.message:String(e);
}
function errFields(e:unknown):StudioFieldError[]{return e instanceof StudioHttpError?e.fieldErrors:[];}

export function createRunWorkbenchController({project,tools,getState,dispatch,makeKey=defaultRequestKey,sessionStorage:storage}:{
  project:string;tools:RunWorkbenchTools;getState:()=>RunWorkbenchState;dispatch:(a:RunWorkbenchAction)=>void;
  makeKey?:()=>string;sessionStorage?:Pick<Storage,"getItem"|"setItem">|null;
}):RunWorkbenchActions{
  let submitInFlight=false;
  let pollInFlight=false;
  let gen=0; // local monotonic preflight token independent of reducer identity
  const rememberRunId=(id:string)=>{try{storage?.setItem(STORAGE_RUN_KEY(project),id)}catch{/* ignore storage quota */}};

  async function loadInitial():Promise<void>{
    const s=getState();
    if(s.busy==="init")return;
    dispatch({type:"request/start",busy:"init"});
    try{
      const [tpls,runs]=await Promise.all([tools.studioTemplates(project),tools.projectRuns(project)]);
      dispatch({type:"init/success",templates:tpls.templates,runs});
      const rid=getState().runId;
      if(rid)await refreshRun(rid);
    }catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function refreshRuns():Promise<void>{
    try{dispatch({type:"list/success",runs:await tools.projectRuns(project)});}
    catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function refreshRun(runId?:string):Promise<void>{
    const target=(runId??getState().runId).trim();
    if(!target||pollInFlight)return;
    pollInFlight=true;
    try{
      const r=await tools.projectRun(project,target);
      if((getState().runId||target)===r.id){
        dispatch({type:"run/status",run:r});
        rememberRunId(r.id);
      }
    }catch(e){
      if(getState().runId===target||!runId)dispatch({type:"run/pollError",message:errMsg(e)});
    }finally{pollInFlight=false;}
  }
  async function assessSelection(maxNewTokens=4):Promise<void>{
    const s=getState();if(s.busy)return;
    dispatch({type:"request/start",busy:"selection"});
    try{
      const a=await tools.assessPair(project,maxNewTokens);
      dispatch({type:"selection/assessment",assessment:a,pairKey:null});
    }catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function confirmSelection():Promise<void>{
    const s=getState();if(s.busy)return;
    const opts=(s.assessment?.pairs??[]).filter(p=>p.state==="CANDIDATE");
    const chosen=opts.find(p=>p.teacher+":"+p.student===s.selectedPairKey)??opts[0];
    if(!s.assessment||!chosen){
      dispatch({type:"action/failure",message:"请先评估并选择 CANDIDATE 工程模型组合后再确认选型"});
      return;
    }
    dispatch({type:"request/start",busy:"selection"});
    try{
      const c=await tools.confirmPair(project,s.assessment.assessment_digest,chosen.teacher,chosen.student);
      dispatch({type:"selection/confirmed",selectionId:c.selection_id});
    }catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function preflight():Promise<boolean>{
    const s=getState();if(s.busy)return false;
    const built=buildRunPreflightParts(s);
    if(!built.ok){
      dispatch({type:"preflight/failure",message:"字段 "+built.error.field+"："+built.error.reason,fieldErrors:[built.error],epoch:s.epoch});
      return false;
    }
    const epoch=s.epoch,signature=runConfigSignature(s);
    const localGen=++gen;
    dispatch({type:"request/start",busy:"preflight",clearPreflight:true});
    try{
      const pf=await tools.runPlanPreflight(project,built.input);
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"preflight/success",preflight:pf,signature,requestKey:makeKey(),epoch});
      return getState().preflight?.preflight_digest===pf.preflight_digest;
    }catch(e){
      if(localGen!==gen||getState().epoch!==epoch){dispatch({type:"busy/done"});return false;}
      dispatch({type:"preflight/failure",message:errMsg(e),fieldErrors:errFields(e),epoch});
      return false;
    }
  }
  async function submit(forceNewKey=false):Promise<boolean>{
    if(submitInFlight){
      dispatch({type:"notice/set",message:"已拦截并发重复提交点击（客户端保护）；同一预检 request_key 固定幂等。"});
      return false;
    }
    submitInFlight=true;
    try{
      if(forceNewKey&&getState().busy===null)dispatch({type:"requestKey/rotate",requestKey:makeKey()});
      const gate=runSubmitGate(getState());
      if(!gate.ok){if(getState().busy===null)dispatch({type:"notice/set",message:"运行未提交："+gate.reason});return false;}
      const s=getState(),pf=s.preflight!,key=s.requestKey!;
      dispatch({type:"request/start",busy:"submit"});
      try{
        const r=await tools.runSubmit(project,{request_key:key,expected_plan_digest:pf.plan_digest,
          expected_preflight_digest:pf.preflight_digest,confirmed:true,background:true});
        if(r.expected_plan_digest!==pf.plan_digest)throw Error("返回运行的计划摘要与已确认预检不一致，已拒绝采纳");
        rememberRunId(r.id);
        dispatch({type:"run/adopt",run:r,replayed:r.replayed===true});
        // Refresh persisted detail + list; failure here must not hide the already accepted run.
        try{
          const detail=await tools.projectRun(project,r.id);
          dispatch({type:"run/status",run:detail});
          dispatch({type:"list/success",runs:await tools.projectRuns(project)});
        }catch{/* next poll refreshes */}
        return true;
      }catch(e){
        dispatch({type:"action/failure",message:errMsg(e)});
        return false;
      }
    }finally{submitInFlight=false;}
  }
  function selectRun(runId:string){
    dispatch({type:"run/select",runId});
    if(runId.trim())void refreshRun(runId.trim());
  }
  function openRunIdInput(value:string){dispatch({type:"run/select",runId:value.trim()});}
  async function lifecycle(kind:"cancel"|"resume"|"retry"):Promise<void>{
    const s=getState(),rid=s.runId||s.run?.id;
    if(!rid||s.busy)return;
    if((kind==="resume"||kind==="retry")&&(!s.run||s.run.id!==rid)){
      dispatch({type:"action/failure",message:"请先刷新加载当前运行详情后再执行恢复/重试"});return;
    }
    dispatch({type:"request/start",busy:kind});
    try{
      let r:ProjectRun;
      if(kind==="cancel")r=await tools.runCancel(project,rid);
      else if(kind==="resume")r=await tools.runResume(project,rid,s.run!.expected_plan_digest,true);
      else r=await tools.runRetry(project,rid,s.run!.expected_plan_digest,true);
      rememberRunId(r.id);
      dispatch({type:"run/adopt",run:r,replayed:false});
      dispatch({type:"run/status",run:r});
    }catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function openComparison():Promise<void>{
    const s=getState(),rid=s.runId||s.run?.id;
    if(!rid||s.busy)return;
    const scoped=s.comparisonScope==="contract";
    const xl=(s.comparisonXLanguage||"").trim();
    if(scoped&&!/^[a-z]{2,3}$/.test(xl)||scoped&&(xl==="zh"||xl==="en")){
      dispatch({type:"action/failure",message:"显式方向集比较需要 zh/en 之外的 2-3 位小写 X 语言代码"});
      return;
    }
    dispatch({type:"request/start",busy:"compare"});
    try{
      dispatch({type:"compare/success",comparison:await tools.runComparison(project,rid,
        scoped?{xLanguage:xl}:undefined)});
    }
    catch(e){dispatch({type:"action/failure",message:errMsg(e)});}
  }
  async function archive():Promise<boolean>{
    const gate=archiveGate(getState());
    if(!gate.ok){dispatch({type:"notice/set",message:"归档未执行："+gate.reason});return false;}
    const s=getState(),comp=(s.comparison??s.run!.comparison)!;
    const armInfo=comp.arms[s.archiveArm];
    const expectedPlan=(comp.digests?.expected_plan_digest as string|undefined)??s.run?.expected_plan_digest??"";
    const rid=s.runId||s.run!.id;
    dispatch({type:"archive/start"});
    try{
      const rec=await tools.runArchive(project,rid,{root:s.archiveRoot.trim(),arm:s.archiveArm,
        expected_artifact_digest:armInfo.artifact_digest!,expected_plan_digest:expectedPlan,
        confirmed:true,note:s.archiveNote.trim()||null});
      dispatch({type:"archive/success",record:rec});
      await refreshRun(rid);
      return true;
    }catch(e){dispatch({type:"archive/failure",message:errMsg(e)});return false;}
  }
  async function reloadProbe():Promise<boolean>{
    const gate=reloadGate(getState());
    if(!gate.ok){dispatch({type:"notice/set",message:"重载未执行："+gate.reason});return false;}
    const s=getState();
    dispatch({type:"reload/start"});
    try{
      const res=await tools.artifactReload(project,{root:s.archiveRoot.trim(),asset_id:s.reloadAssetId.trim(),
        prompt:s.reloadPrompt,mode:"new_process",expected_artifact_digest:s.reloadExpectedDigest});
      dispatch({type:"reload/success",result:res});
      return true;
    }catch(e){dispatch({type:"reload/failure",message:errMsg(e)});return false;}
  }

  return {
    loadInitial,refreshRuns,refreshRun,
    editKind:k=>dispatch({type:"kind/change",kind:k}),
    editField:(f,v)=>dispatch({type:"edit/field",field:f,value:v}),
    editModelRef:v=>dispatch({type:"edit/modelRef",value:v}),
    editDataRefs:v=>dispatch({type:"edit/dataRefs",value:v}),
    editSelectionId:v=>dispatch({type:"edit/selectionId",value:v}),
    editExtraOverrides:v=>dispatch({type:"edit/extraOverrides",value:v}),
    selectTemplate:(id,v)=>dispatch({type:"select/template",templateId:id,version:v}),
    setConfirmed:v=>dispatch({type:"confirm/set",confirmed:v}),
    assessSelection,selectPairKey:v=>dispatch({type:"selection/pairKey",pairKey:v}),confirmSelection,preflight,submit,selectRun,openRunIdInput,
    cancel:()=>lifecycle("cancel"),resume:()=>lifecycle("resume"),retry:()=>lifecycle("retry"),
    openComparison,
    setComparisonScope:(scope,xLanguage)=>dispatch({type:"comparisonScope/change",scope,xLanguage}),
    editArchiveRoot:v=>dispatch({type:"edit/archiveRoot",value:v}),
    editArchiveArm:v=>dispatch({type:"edit/archiveArm",value:v}),
    setArchiveConfirmed:v=>dispatch({type:"edit/archiveConfirmed",value:v}),
    editArchiveNote:v=>dispatch({type:"edit/archiveNote",value:v}),
    archive,
    editReloadAssetId:v=>dispatch({type:"edit/reloadAssetId",value:v}),
    editReloadPrompt:v=>dispatch({type:"edit/reloadPrompt",value:v}),
    reloadProbe,
  };
}

function qualityTagColor(q:QualityStatus|string):string{
  if(q==="POSITIVE")return "blue"; // metric-level candidate positive only, never green adoption
  if(q==="NEGATIVE"||q==="INCOMPARABLE")return "red";
  if(q==="MIXED")return "orange";
  return "default";
}

function preflightFieldList(p:RunPlanPreflight){
  const out:{key:string;field:string;state:string;reason:string;suggestion:string}[]=[];
  const entries=Array.isArray(p.fields)?p.fields.map((v,i)=>["field_"+i,v] as const):Object.entries(p.fields??{});
  for(const [k,v] of entries){
    const info=isObj(v)?v:{};
    const field=String(info.field??info.name??k);
    const st=String(info.state??"UNKNOWN");
    const reasons:unknown[]=Array.isArray(info.reasons)?info.reasons:(info.reasons?[info.reasons]:[]);
    const reasonText=[...reasons,info.reason].filter(x=>typeof x==="string"&&x.trim()&&x!=="UNKNOWN").filter((x,i,a)=>a.indexOf(x)===i).join("；")||"—";
    const corr=info.correction??info.suggestion;
    const isHold=st==="HOLD";
    out.push({key:k,field,state:st,reason:reasonText,suggestion:isHold?text(corr??"查看纠正说明后修改并重新预检"):(reasonText!=="—"?reasonText:"—")});
  }
  return out;
}

export function RunWorkbenchView({state,actions,disabled=false}:{state:RunWorkbenchState;actions:RunWorkbenchActions;disabled?:boolean}){
  const busy=state.busy!==null;
  const locked=disabled||busy;
  const freshPf=freshPlannablePreflight(state);
  const submitGate=runSubmitGate(state);
  const canAttemptSubmit=!disabled&&submitGate.ok&&!busy;
  const archiveG=archiveGate(state);
  const reloadG=reloadGate(state);
  const comp=state.comparison??state.run?.comparison??null;
  const run=state.run;
  const displayRunId=state.runId||run?.id||"";
  const pf=state.preflight;
  const templatesForKind=state.kind==="fixture"
    ?state.templates.filter(t=>t.template_id==="teacher-assisted-lora")
    :state.templates.filter(t=>t.template_id===state.templateId);
  const templateIds=[...new Set((state.kind==="fixture"?templatesForKind:state.templates).map(t=>t.template_id))];
  const versionOpts=(state.kind==="fixture"?templatesForKind:state.templates.filter(t=>t.template_id===state.templateId)).map(t=>({value:t.version,label:t.version}));
  const pairOptions=(state.assessment?.pairs??[]).filter(p=>p.state==="CANDIDATE").map(p=>({value:p.teacher+":"+p.student,label:p.teacher.slice(0,10)+"… → "+p.student.slice(0,10)+"…"}));
  const dirExpected=comp?.expected_directions&&comp.expected_directions.length?comp.expected_directions:["zh-my","my-zh"];
  const dirKeys=comp?[...dirExpected,...Object.keys(comp.directions??{}).filter(d=>!dirExpected.includes(d))]:["zh-my","my-zh"];
  const dirRows=dirKeys.map(d=>({key:d,direction:d,m:comp?.directions?.[d]??null}));
  const scopedComp=!!comp?.direction_contract_digest||state.comparisonScope==="contract";
  const digests=comp?.digests??(state.run?.digests as RecordValue|undefined)??{};
  const logs=(comp?.logs??(run?.logs as RecordValue|undefined)??{}) as RecordValue;
  const stdoutLogs=Array.isArray(logs.worker_stdout)?logs.worker_stdout as RecordValue[]:[];
  const ntList=Array.isArray(logs.native_terminals)?logs.native_terminals as RecordValue[]:[];
  const ntVerified=comp?comp.native_terminal_verified:false;
  const showTrainingVerifiedBanner=!!comp&&comp.run_state==="COMPLETE"&&comp.training_status==="COMPLETE"&&ntVerified&&comp.artifact_status==="VERIFIED";
  const cancelEnabled=!!run&&!locked&&["QUEUED","RUNNING"].includes(run.state)&&!run.cancel_requested;
  const resumeEnabled=!!run&&!locked&&run.state==="INTERRUPTED";
  const retryEnabled=!!run&&!locked&&(run.state==="FAILED"||run.state==="CANCELLED");
  const totalStages=typeof run?.total==="number"&&run.total>0?run.total:null;
  const doneStages=typeof run?.completed==="number"?run.completed:(run?.stages.length??0);

  return <Space direction="vertical" size="middle" style={{display:"flex"}}>
    <Card title="T05B 候选运行工作台 · 模板/引用 → 预检 → 确认运行 → 比较 → 归档重载" data-testid="run-workbench">
      <Alert type="info" showIcon
        message="候选范围运行（candidate_only=true · training_authorized=false · selected_model_qualified=false）"
        description="本工作台只调用 /projects/{id}/runs 系列接口。fixture 为服务端内置微型 CPU 合成模型与数据（无需外部模型/数据引用）；df13 使用服务端已授权的学生模型与 pilot 目录（namespace=engineering_fixture 候选范围）。application-studio 执行与非候选命名空间在服务端保持 fail-closed，不通过本面板提交。PLANNABLE 不等于可运行或质量达标，运行须再次显式确认。"/>
      {state.error&&<Alert type="error" showIcon closable style={{marginTop:12}} message="操作未通过（未产生成功结论）" description={state.error} data-testid="run-workbench-error"/>}
      {state.notice&&<Alert type="info" showIcon style={{marginTop:12}} message={state.notice} data-testid="run-invalidation-notice"/>}

      <Typography.Title level={5} style={{marginTop:12}}>1. 模板、数据/模型引用与参数编辑</Typography.Title>
      <Space wrap className="tool-input">
        <Button disabled={locked} loading={state.busy==="init"} onClick={()=>void actions.loadInitial()}>加载模板与运行列表</Button>
        <Select aria-label="候选运行类型" virtual={false} style={{minWidth:240}} value={state.kind} disabled={locked}
          onChange={v=>actions.editKind(v as RunKind)}
          options={[{value:"fixture",label:"fixture（CPU 工程候选）"},{value:"df13",label:"df13（DF13 匹配臂候选）"}]}/>
        <Select aria-label="候选运行模板" virtual={false} style={{minWidth:240}} value={state.templateId} disabled={locked}
          onChange={v=>actions.selectTemplate(String(v))}
          options={(templateIds.length?templateIds:[state.templateId]).map(id=>({value:id,label:id}))}/>
        <Select aria-label="候选模板版本" virtual={false} style={{minWidth:120}} value={state.version} disabled={locked||!versionOpts.length}
          onChange={v=>actions.selectTemplate(state.templateId,String(v))} options={versionOpts}/>
        {state.templatesLoaded&&<Tag>模板目录已加载（{state.templates.length}）</Tag>}
      </Space>

      <Row gutter={[12,12]} style={{marginTop:8}}>
        <Col xs={24} md={8}>
          <div>LoRA rank（候选覆盖）</div>
          <InputNumber aria-label="候选 rank" style={{width:"100%"}} min={1} max={64} disabled={locked}
            value={typeof state.overrides.rank==="number"?state.overrides.rank as number:null}
            onChange={v=>actions.editField("rank",v)}/>
        </Col>
        <Col xs={24} md={8}>
          <div>learning_rate（候选覆盖）</div>
          <InputNumber aria-label="候选 learning_rate" style={{width:"100%"}} min={0.000001} max={1} step={0.0001} disabled={locked}
            value={typeof state.overrides.learning_rate==="number"?state.overrides.learning_rate as number:null}
            onChange={v=>actions.editField("learning_rate",v)}/>
        </Col>
        <Col xs={24} md={8}>
          <div>max_steps（fixture 2..4；df13 由计划校验）</div>
          <InputNumber aria-label="候选 max_steps" style={{width:"100%"}} min={1} max={1000000} disabled={locked}
            value={typeof state.overrides.max_steps==="number"?state.overrides.max_steps as number:null}
            onChange={v=>actions.editField("max_steps",v)}/>
        </Col>
      </Row>

      {state.kind==="fixture"?<Space direction="vertical" style={{width:"100%",marginTop:8}} size={4}>
        <Space wrap align="center">
          <Input aria-label="候选选型 ID" style={{width:"100%",maxWidth:440}} placeholder="可选 selection_id（64 位；绑定确认选型后启用双向 DEV）" value={state.selectionId}
            disabled={locked} onChange={e=>actions.editSelectionId(e.target.value)}/>
          <Button disabled={locked} loading={state.busy==="selection"} onClick={()=>void actions.assessSelection(4)}>评估工程候选选型</Button>
          {pairOptions.length>0&&<Select aria-label="选型候选组合" virtual={false} style={{minWidth:240}} value={state.selectedPairKey??undefined}
            disabled={locked} options={pairOptions} onChange={v=>actions.selectPairKey(String(v))}/>}
          <Button disabled={locked||!pairOptions.length} loading={state.busy==="selection"} onClick={()=>void actions.confirmSelection()}>确认选型并绑定</Button>
        </Space>
        {state.selectionId?<Typography.Text type="secondary">已绑定 selection_id={state.selectionId.slice(0,16)}…（包含 zh-my 与 my-zh 两向 DEV 分母）</Typography.Text>
          :<Typography.Text type="secondary">未绑定 selection_id：fixture 使用服务端合成 FIT/DEV（DEV 默认仅含 zh-my；my-zh 如实标 UNEVALUATED）。</Typography.Text>}
      </Space>:<Space direction="vertical" style={{width:"100%",marginTop:8}} size={4}>
        <Input aria-label="候选学生模型目录" placeholder="服务端已授权学生模型目录（model_ref）" value={state.modelRef} disabled={locked}
          onChange={e=>actions.editModelRef(e.target.value)}/>
        <Input aria-label="候选 pilot 数据目录" placeholder="服务端已授权 pilot 目录（data_refs，含 manifest.json 与角色文件）" value={state.dataRefsText} disabled={locked}
          onChange={e=>actions.editDataRefs(e.target.value)}/>
        <Typography.Text type="secondary">候选命名空间固定为 engineering_fixture（candidate_only）。pilot 的 INDEPENDENT_EVAL 密封文件不会被读取。</Typography.Text>
      </Space>}

      <details style={{marginTop:8}}>
        <summary>附加参数覆盖 JSON（可选，服务端字段级校验，未知/只读项拒绝）</summary>
        <Input.TextArea aria-label="候选附加覆盖 JSON" rows={2} value={state.extraOverridesText} disabled={locked}
          placeholder='例如 df13: {"row_budget":40,"max_length":64,"dtype":"float16"}'
          onChange={e=>actions.editExtraOverrides(e.target.value)}/>
      </details>
      {state.fieldErrors.length>0&&<div style={{marginTop:8}} data-testid="run-preflight-field-errors">
        <ul aria-label="运行预检字段错误" style={{margin:0,paddingLeft:20,color:"#cf1322"}}>
          {state.fieldErrors.map((e,i)=><li key={i} data-error-field={e.field}><strong>{e.field}</strong>：{e.reason}{e.code?`（${e.code}）`:""}</li>)}
        </ul>
      </div>}

      <Typography.Title level={5} style={{marginTop:16}}>2. 服务端运行预检与显式确认</Typography.Title>
      <Space wrap className="tool-input">
        <Button type="primary" aria-label={RUN_BUTTONS.preflight} disabled={locked} loading={state.busy==="preflight"} onClick={()=>void actions.preflight()}>{RUN_BUTTONS.preflight}</Button>
        <Tag color={!pf?"default":pf.state==="PLANNABLE"?"blue":"red"}>{pf?`preflight.state=${pf.state}`:"尚无有效运行预检"}</Tag>
        {pf&&<Tag>run_kind={pf.run_kind}</Tag>}
        {pf&&<Tag color={pf.plannable?"blue":"red"}>plannable={String(pf.plannable)}</Tag>}
        <Tag color="red">runnable=false</Tag><Tag color="red">training_authorized=false</Tag>
      </Space>
      {pf&&<Space direction="vertical" style={{width:"100%",marginTop:8}} size={6}>
        {pf.state==="PLANNABLE"
          ?<Alert type="warning" showIcon message="服务端预检 PLANNABLE（LIVE_OBSERVED，仍需显式确认后才可提交候选运行；不代表已验证质量）"/>
          :<Alert type="error" showIcon message="预检 HOLD：运行提交保持禁用" description={(pf.reasons??[]).map(String).join("；")||"查看下方阻断字段原因与纠正建议"}/>}
        <Descriptions size="small" column={1} bordered items={[
          {key:"pd",label:"plan_digest",children:<code data-testid="preflight-plan-digest">{pf.plan_digest}</code>},
          {key:"pfd",label:"preflight_digest",children:pf.preflight_digest},
          {key:"rk",label:"request_key（本预检幂等键）",children:<code data-testid="preflight-request-key">{state.requestKey??"—"}</code>},
        ]}/>
        <Table size="small" rowKey="key" pagination={false} dataSource={preflightFieldList(pf)} columns={[
          {title:"检查字段",dataIndex:"field"},{title:"状态",dataIndex:"state",render:v=><Tag color={v==="PASS"?"blue":v==="HOLD"?"red":"default"}>{text(v)}</Tag>},
          {title:"原因",dataIndex:"reason"},{title:"纠正建议/说明",dataIndex:"suggestion"}]}/>
      </Space>}

      <div style={{marginTop:12,padding:12,border:"1px solid #d9d9d9",borderRadius:6}} data-testid="run-submit-box">
        <Space wrap align="center">
          <Checkbox aria-label={CONFIRM_LABEL} checked={state.confirmed} disabled={locked||!freshPf} onChange={e=>actions.setConfirmed(e.target.checked)}>{CONFIRM_LABEL}</Checkbox>
          <Button type="primary" aria-label={RUN_BUTTONS.submit} disabled={!canAttemptSubmit} loading={state.busy==="submit"} onClick={()=>void actions.submit(false)}>{RUN_BUTTONS.submit}</Button>
          <Button aria-label="新请求键提交新运行" disabled={locked||!freshPf||!state.confirmed} onClick={()=>void actions.submit(true)}>新请求键提交新运行</Button>
          {state.lastSubmitReplayed!==null&&<Tag color="blue" data-testid="submit-replayed-tag">replayed={String(state.lastSubmitReplayed)}</Tag>}
        </Space>
        <div><Typography.Text type="secondary">提交门控：{submitGate.ok?"已满足（fresh PLANNABLE 预检 + 显式确认 + 固定 request_key）":"未满足："+submitGate.reason}</Typography.Text></div>
      </div>
    </Card>

    <Card title="3. 运行进度、刷新与恢复（持久化状态轮询）" data-testid="run-progress-card">
      <Space.Compact block>
        <Input aria-label="工作台运行 ID" placeholder="输入已有 run_id 查询恢复，或从下方运行列表选择" value={state.runId} disabled={locked}
          onChange={e=>actions.openRunIdInput(e.target.value)}/>
        <Button aria-label="恢复查询运行" disabled={!state.runId.trim()} onClick={()=>actions.selectRun(state.runId.trim())}>查询/恢复</Button>
      </Space.Compact>
      <Space wrap className="tool-input">
        <Button aria-label={RUN_BUTTONS.refresh} disabled={locked||!state.runId} onClick={()=>void actions.refreshRun()}>{RUN_BUTTONS.refresh}</Button>
        <Button aria-label={RUN_BUTTONS.cancel} danger disabled={!cancelEnabled} onClick={()=>void actions.cancel()}>{RUN_BUTTONS.cancel}</Button>
        <Button aria-label={RUN_BUTTONS.resume} disabled={!resumeEnabled} onClick={()=>void actions.resume()}>{RUN_BUTTONS.resume}</Button>
        <Button aria-label={RUN_BUTTONS.retry} disabled={!retryEnabled} onClick={()=>void actions.retry()}>{RUN_BUTTONS.retry}</Button>
        <Button aria-label={RUN_BUTTONS.compare} disabled={locked||!displayRunId} onClick={()=>void actions.openComparison()}>{RUN_BUTTONS.compare}</Button>
        <Button disabled={locked} onClick={()=>void actions.refreshRuns()}>刷新运行列表</Button>
      </Space>
      {run?<>
        <Space wrap>
          <Tag color="blue" data-testid="run-state-tag">state={run.state}</Tag>
          <Tag data-testid="run-training-status">{run.training_status}</Tag>
          <Tag color={qualityTagColor(run.quality_status)} data-testid="run-quality-summary">{run.quality_status}</Tag>
          <Tag data-testid="run-adoption-summary">{run.adoption_status}</Tag>
          <Tag color={run.artifact_status==="VERIFIED"?"blue":run.artifact_status==="MISSING_OR_CHANGED"?"red":"default"} data-testid="run-artifact-status-tag">artifact={run.artifact_status}</Tag>
          {run.cancel_requested? <Tag color="orange">cancel_requested=1</Tag>:null}
        </Space>
        <Typography.Paragraph style={{marginTop:8}}>
          {totalStages?`已持久化阶段 ${doneStages}/${totalStages}${run.next?"；下一阶段 "+run.next:""}`:`已持久化阶段 ${doneStages}`}
          ；step={run.step??"未知"}；supervised_tokens={run.supervised_tokens??"未知"}；detail={run.detail||"—"}
        </Typography.Paragraph>
        {totalStages&&<Progress percent={Math.min(100,Math.round(100*doneStages/totalStages))} size="small" status={run.state==="FAILED"?"exception":"normal"}/>}
        {!RUN_TERMINAL_STATES.has(run.state)&&<Typography.Text type="secondary">正在按服务端持久化进度轮询（QUEUED/RUNNING/INTERRUPTED 可查询，资源忙时排队不抢占）。</Typography.Text>}
        <Table size="small" rowKey="stage_id" pagination={false} dataSource={run.stages} style={{marginTop:8}} columns={[
          {title:"已提交阶段",dataIndex:"stage_id"},{title:"sha256",render:(_,s)=>String(s.receipt.sha256??"—").slice(0,20)+"…"},
          {title:"step",render:(_,s)=>text(s.receipt.step)},{title:"tokens",render:(_,s)=>text(s.receipt.supervised_tokens)}]}/>
      </>:<Empty description="尚未绑定运行；可在完成预检确认后提交，或输入已有 run_id 恢复查询。"/>}
      <Table size="small" rowKey="id" style={{marginTop:12}} dataSource={state.runs} pagination={{pageSize:8}}
        locale={{emptyText:"本项目尚无 /projects/{id}/runs 运行记录"}}
        columns={[
          {title:"run_id",render:(_,r)=><code>{r.id.slice(0,12)}…</code>},
          {title:"kind",dataIndex:"kind"},{title:"state",dataIndex:"state"},
          {title:"训练/质量/采纳",render:(_,r)=>`${r.training_status} / ${r.quality_status} / ${r.adoption_status}`},
          {title:"操作",render:(_,r)=><Button size="small" aria-label={"选择运行 "+r.id.slice(0,12)} onClick={()=>actions.selectRun(r.id)}>查看</Button>},
        ]}/>
    </Card>

    <Card title={scopedComp?`4. 三项独立状态与方向集比较（zh/en/${state.comparisonXLanguage}）`:"4. 三项独立状态与双向比较（zh-my / my-zh）"} data-testid="run-comparison-card">
      <Space wrap className="tool-input" style={{marginBottom:8}}>
        <Select aria-label="比较方向集范围" virtual={false} style={{minWidth:280}} value={state.comparisonScope} disabled={locked}
          onChange={v=>actions.setComparisonScope?.(v as "legacy"|"contract")}
          options={[{value:"legacy",label:"默认双向视图（zh-my / my-zh，旧版不变）"},
                    {value:"contract",label:"显式 zh/en/X 方向集契约（六向结果与缺口）"}]}/>
        {state.comparisonScope==="contract"&&<Input aria-label="比较方向集 X 语言" style={{width:140}} maxLength={3}
          placeholder="X 语言（如 my / vi）" value={state.comparisonXLanguage} disabled={locked}
          onChange={e=>actions.setComparisonScope?.("contract",e.target.value)}/>}
        {state.comparisonScope==="contract"&&<Typography.Text type="secondary">选择后点击“加载双向比较”按所选方向集契约重新加载；缺向不会显示 EVALUATED。</Typography.Text>}
      </Space>
      <Typography.Paragraph type="secondary" style={{marginBottom:8}}>
        训练状态（原生执行结果） ≠ 质量状态（已验证方向指标评价，未评价如实标 UNEVALUATED） ≠ 采纳状态（独立持久化归档/采纳记录，从不替换基座）。
      </Typography.Paragraph>
      {comp?<>
        <Space wrap>
          <Tag color="blue">训练状态 <span data-testid="training-status">{comp.training_status}</span></Tag>
          <Tag color={qualityTagColor(comp.quality_status)}>质量状态 <span data-testid="quality-status">{comp.quality_status}</span></Tag>
          <Tag color={comp.adoption_status==="NOT_DETERMINED"?"default":"purple"}>采纳状态 <span data-testid="adoption-status">{comp.adoption_status}</span></Tag>
          <Tag>evaluation_status={comp.evaluation_status}</Tag>
          <Tag data-testid="comparison-run-scope">scope={text(comp.run_scope)}</Tag>
          <Tag>namespace={text(comp.namespace)}</Tag>
          <Tag color={comp.artifact_status==="MISSING_OR_CHANGED"?"red":"default"}>artifact_status={comp.artifact_status}</Tag>
          <Tag>base_replaced=false</Tag>
        </Space>
        <div style={{marginTop:8}}>
          {comp.artifact_status==="MISSING_OR_CHANGED"&&
            <Alert type="error" showIcon message="产物缺失或字节校验失败：不显示成功，禁止归档" data-testid="artifact-error-banner" description={comp.reasons.join("；")||"committed stage 或导出目录校验失败"}/>}
          {comp.artifact_status!=="MISSING_OR_CHANGED"&&comp.run_state==="COMPLETE"&&comp.training_status==="COMPLETE"&&!showTrainingVerifiedBanner&&
            <Alert type="warning" showIcon message="原生终态回执未通过当前磁盘核验，不显示成功" data-testid="terminal-unverified-banner"/>}
          {showTrainingVerifiedBanner&&
            <Alert type="info" showIcon message="训练执行与产物字节校验完成（候选范围，不代表质量达标或采纳）" data-testid="run-verified-banner"/>}
          {comp.quality_status==="NEGATIVE"&&
            <Alert type="warning" showIcon style={{marginTop:8}} message="工程质量负结果：候选未形成正向质量改进，可归档但不替换基座" data-testid="negative-quality-banner"/>}
          {comp.quality_status==="UNEVALUATED"&&
            <Alert type="info" showIcon style={{marginTop:8}} message="质量尚未评价（UNEVALUATED）：不以训练完成或重载有限值冒充质量评价" data-testid="unevaluated-banner"/>}
          {comp.quality_status==="INCOMPARABLE"&&
            <Alert type="warning" showIcon style={{marginTop:8}} message="预算或协议不可比（INCOMPARABLE）：不作质量胜负结论" data-testid="incomparable-banner"/>}
        </div>
        <Descriptions size="small" column={2} bordered style={{marginTop:12}} items={[
          {key:"src",label:"比较证据来源",children:text(comp.comparison_source)},
          {key:"cmpd",label:"比较回执摘要",children:text(comp.comparison_receipt_digest)},
          {key:"cmpable",label:"预算可比 (comparable)",children:text(comp.comparable)},
          {key:"2dir",label:comp.direction_contract_digest?"所选方向集覆盖":"双向覆盖",
           children:(comp.direction_contract_digest?comp.direction_coverage_complete===true:comp.two_direction_complete)
             ?(comp.direction_contract_digest?"契约期望方向均已评价":"zh-my 与 my-zh 均已评价")
             :"未覆盖方向："+(comp.missing_directions.join(", ")||"无")},
          ...(comp.direction_contract_digest?[{key:"dcd",label:"方向集契约摘要 (direction_contract_digest)",children:<code data-testid="comparison-direction-contract-digest">{comp.direction_contract_digest}</code>}]:[]),
        ]}/>
        <Table size="small" rowKey="direction" style={{marginTop:12}} pagination={false} dataSource={dirRows}
          rowClassName={r=>`run-direction-row-${r.direction}`}
          columns={[
            {title:"方向",dataIndex:"direction",render:d=><strong>{d}</strong>},
            {title:"评价状态",render:(_,r)=>r.m?<Tag color={r.m.state==="EVALUATED"?"blue":"default"}>{r.m.state}</Tag>:<Tag>UNEVALUATED</Tag>},
            {title:"chrF++ 语料差值",render:(_,r)=>r.m&&r.m.state==="EVALUATED"?numText(r.m.delta_corpus_chrfpp,true):"—"},
            {title:"句均差值",render:(_,r)=>r.m&&r.m.state==="EVALUATED"?numText(r.m.delta_sentence_chrfpp,true):"—"},
            {title:"分母 n",render:(_,r)=>r.m&&r.m.state==="EVALUATED"?text(r.m.n):"—"},
            {title:"候选语义状态",render:(_,r)=>r.m&&r.m.state==="EVALUATED"?text(r.m.candidate_semantic_status):"—"},
            {title:"原因 / 说明",render:(_,r)=>r.m?(r.m.reasons.join("；")||(r.m.state==="EVALUATED"?"已验证回执":"—")):"未评价"},
          ]}/>
        <Typography.Paragraph type="secondary" style={{marginTop:8}}>
          RETENTION 独立报告：{text(comp.retention?.state)}（不与 DEV 混合，不进入质量胜负均值）；INDEPENDENT_EVAL 密封集：未读取（sealed_independent_eval_read=false）。
        </Typography.Paragraph>
        <Typography.Title level={5}>父模型 / 配置 / 数据 / 产物摘要（与当前 run 绑定）</Typography.Title>
        <Descriptions size="small" column={1} bordered items={[
          {key:"pm",label:"父模型摘要 (parent_model_digest)",children:<code data-testid="digest-parent-model">{text(digests.parent_model_digest)}</code>},
          {key:"tk",label:"分词器摘要 (tokenizer_digest)",children:<code>{text(digests.tokenizer_digest)}</code>},
          {key:"cfg",label:"配置摘要 (config_digest)",children:<code data-testid="digest-config">{text(digests.config_digest)}</code>},
          {key:"rc",label:"配方摘要 (recipe_digest)",children:<code data-testid="digest-recipe">{text(digests.recipe_digest)}</code>},
          {key:"ds",label:"数据摘要 (dataset_digest / FIT)",children:<code data-testid="digest-dataset">{text(digests.dataset_digest)}</code>},
          {key:"at",label:"候选分支产物摘要 (teacher artifact_digest)",children:<code data-testid="digest-candidate-artifact">{text(comp.candidate?.artifact_digest)}</code>},
          {key:"ar",label:"对照分支产物摘要 (reference artifact_digest)",children:<code>{text(comp.reference?.artifact_digest)}</code>},
          {key:"pl",label:"计划摘要 (plan_digest)",children:<code data-testid="digest-plan">{text(digests.plan_digest)}</code>},
          {key:"pf",label:"预检摘要 (preflight_digest)",children:<code>{text(digests.preflight_digest)}</code>},
          {key:"nt",label:"原生终态摘要 (native_terminal_digest)",children:<code data-testid="digest-native-terminal">{text(digests.native_terminal_digest)}</code>},
        ]}/>
        <details style={{marginTop:8}}>
          <summary>原生日志与终态文件对应（run_id={comp.run_id}）</summary>
          <Space direction="vertical" size={4} style={{width:"100%",marginTop:8}}>
            {stdoutLogs.map((l,i)=><Typography.Text key={"so"+i} code>stdout: {text(l.path)} · bytes={text(l.bytes)} · sha256={text(l.sha256)}</Typography.Text>)}
            {ntList.map((t,i)=><Typography.Text key={"nt"+i} code>native-terminal[{i}]: verified={String(t.verified)} · receipt_digest={text(t.receipt_digest)}</Typography.Text>)}
          </Space>
        </details>
      </>:<Typography.Text type="secondary">暂无比较数据：运行中或尚未完成/加载比较。未评价方向不会显示伪造分数。</Typography.Text>}
    </Card>

    <Card title="5. 产物注册/归档导出与新进程重载探针（不替换基座）" data-testid="run-archive-card">
      <Alert type="warning" showIcon message="负结果与未评价结果均可归档为候选资产，但绝不替换基座模型（base_replaced=false，adoption_decision=ARCHIVE_ONLY_NO_BASE_REPLACEMENT）。缺产物或字节损坏将被服务端拒绝。"/>
      <Space wrap className="tool-input" style={{marginTop:8}}>
        <Input aria-label="归档资产根目录" style={{width:"100%",maxWidth:360}} placeholder="服务端授权的资产根目录（weight root）" value={state.archiveRoot} disabled={locked}
          onChange={e=>actions.editArchiveRoot(e.target.value)}/>
        <Select aria-label="归档分支" virtual={false} style={{minWidth:200}} value={state.archiveArm} disabled={locked}
          onChange={v=>actions.editArchiveArm(v as "teacher"|"reference")}
          options={[{value:"teacher",label:"teacher（候选 M2）"},{value:"reference",label:"reference（对照 M1）"}]}/>
      </Space>
      <Space wrap className="tool-input">
        <Checkbox aria-label="确认归档产物且不替换基座" checked={state.archiveConfirmed} disabled={locked}
          onChange={e=>actions.setArchiveConfirmed(e.target.checked)}>确认归档该产物且不替换基座</Checkbox>
        <Input aria-label="归档备注" style={{width:300}} placeholder="可选归档备注（负结果原因等）" maxLength={500} value={state.archiveNote} disabled={locked}
          onChange={e=>actions.editArchiveNote(e.target.value)}/>
        <Button type="primary" aria-label={RUN_BUTTONS.archive} disabled={!archiveG.ok} loading={state.busy==="archive"} onClick={()=>void actions.archive()}>{RUN_BUTTONS.archive}</Button>
      </Space>
      {!archiveG.ok&&<Typography.Text type="secondary">归档条件：{archiveG.reason}</Typography.Text>}
      {state.archiveResult&&<Alert type="success" showIcon style={{marginTop:8}} data-testid="archive-success-banner"
        message="产物已注册归档（候选资产，基座未替换）"
        description={<Space direction="vertical" size={2}>
          <Typography.Text>asset_id: <code data-testid="archive-asset-id">{state.archiveResult.asset_id}</code></Typography.Text>
          <Typography.Text>adoption_status={state.archiveResult.adoption_status} · quality_status={state.archiveResult.quality_status} · training_status={state.archiveResult.training_status} · base_replaced=false · replayed={String(state.archiveResult.replayed??false)}</Typography.Text>
          <Typography.Text>导出路径：{state.archiveResult.path}</Typography.Text>
        </Space>}/>}
      <Typography.Title level={5} style={{marginTop:16}}>新进程重载探针（复用 ArtifactRegistry.reload_probe，selected_model_qualified=false）</Typography.Title>
      <Space wrap className="tool-input">
        <Input aria-label="重载资产 ID" style={{width:"100%",maxWidth:400}} placeholder="归档后的 asset_id（64 位十六进制）" value={state.reloadAssetId} disabled={locked}
          onChange={e=>actions.editReloadAssetId(e.target.value)}/>
        <Input aria-label="重载探针 Prompt" style={{width:240}} value={state.reloadPrompt} disabled={locked}
          onChange={e=>actions.editReloadPrompt(e.target.value)}/>
        <Button aria-label={RUN_BUTTONS.reload} disabled={!reloadG.ok} loading={state.busy==="reload"} onClick={()=>void actions.reloadProbe()}>{RUN_BUTTONS.reload}</Button>
      </Space>
      {state.reloadResult&&<div data-testid="reload-success" style={{marginTop:8}}>
        <Alert type="success" showIcon message="新进程重载探针通过（有限 logits；不代表模型质量或选型合格）"
          description={<Space direction="vertical" size={2}>
            <Typography.Text>child_pid=<code data-testid="reload-child-pid">{state.reloadResult.child_pid}</code> · server_pid=<code data-testid="reload-server-pid">{state.reloadResult.server_pid}</code> · process_isolated=true</Typography.Text>
            <Typography.Text>artifact_digest={state.reloadResult.artifact_digest} · logits_shape={JSON.stringify(state.reloadResult.receipt.logits_shape)} · finite=true · selected_model_qualified=false</Typography.Text>
            <Typography.Text>receipt_digest={state.reloadResult.receipt_digest}</Typography.Text>
          </Space>}/>
      </div>}
    </Card>
  </Space>;
}

export function RunWorkbenchPanel({project,tools,disabled=false,preflightClient,preflightFetcher,dagClient,dagFetcher}:{
  project:string;tools:RunWorkbenchTools;disabled?:boolean;
  preflightClient?:RunPreflightClient;preflightFetcher?:typeof fetch;
  dagClient?:DagExecutionClient;dagFetcher?:typeof fetch;
}){
  const safeSession=useMemo<Pick<Storage,"getItem"|"setItem">|null>(()=>{
    try{
      if(typeof window!=="undefined"&&window.sessionStorage)return window.sessionStorage;
    }catch{/* storage disabled */}
    return null;
  },[]);
  const [state,reactDispatch]=useReducer(runWorkbenchReducer,project,p=>{
    const init=runWorkbenchInitialState(p);
    let saved="";
    try{saved=sessionStorage.getItem(STORAGE_RUN_KEY(p))??"";}catch{/* ignore */}
    return saved?{...init,runId:saved,pollEnabled:true}:init;
  });
  const stateRef=useRef(state);stateRef.current=state;
  const dispatch=(a:RunWorkbenchAction)=>{stateRef.current=runWorkbenchReducer(stateRef.current,a);reactDispatch(a);};
  const controller=useMemo(()=>createRunWorkbenchController({
    project,tools,getState:()=>stateRef.current,dispatch,sessionStorage:safeSession,
  }),[project,tools,safeSession]);
  const loadedProject=useRef<string|null>(null);
  useEffect(()=>{
    if(loadedProject.current===project)return;
    loadedProject.current=project;
    void controller.loadInitial();
  },[project,controller]);
  useEffect(()=>{
    if(!state.runId||!state.pollEnabled||RUN_TERMINAL_STATES.has(state.run?.state??""))return;
    let stop=false;
    const tick=async()=>{if(!stop)await controller.refreshRun(state.runId);};
    void tick();
    const timer=setInterval(()=>{void tick();},1200);
    return()=>{stop=true;clearInterval(timer);};
  },[state.runId,state.pollEnabled,state.run?.state,controller]);
  return <>
    <DagExecutionPanel project={project} disabled={disabled} client={dagClient} fetcher={dagFetcher}/>
    <RunPlanPreflightSection key={project} project={project} disabled={disabled} client={preflightClient} fetcher={preflightFetcher}/>
    <RunWorkbenchView state={state} actions={controller} disabled={disabled}/>
  </>;
}

// ---------------------------------------------------------------------------
// R6 05C official plans-page instantiation & preflight section.
// Reuses RunPreflight.tsx createRunPreflightClient / RunPreflightPanel directly
// (no rewritten preflight UI). Host bindings editor supplies real resource refs;
// applying new bindings remounts the panel so prior preflight/confirmation can
// never be reused for changed bindings. Seed/rank/taskType edits inside the panel
// invalidate confirmation via RunPreflight's own reducer/gates.
// ---------------------------------------------------------------------------

export interface PlanAssetRefOption {
  value:string;
  label:string;
  ref:RecordValue;
}

export interface PlanAssetCandidateCatalog {
  objective:RecordValue|null;
  templates:PlanAssetRefOption[];
  models:PlanAssetRefOption[];
  environments:PlanAssetRefOption[];
}

const hex64Value=(v:unknown):v is string=>typeof v==="string"&&/^[a-f0-9]{64}$/.test(v);

function asFiveRef(raw:unknown,kind:string,projectId:string):RecordValue|null{
  if(!isObj(raw))return null;
  const refObj=isObj(raw.ref)?raw.ref:raw;
  const id=refObj.id??refObj.template_id??refObj.model_id;
  const revision=refObj.revision;
  const dg=refObj.digest;
  const refPid=refObj.project_id??projectId;
  if(typeof id!=="string"||!id||typeof revision!=="number"||!Number.isInteger(revision)||revision<1)return null;
  if(!hex64Value(dg)||refPid!==projectId)return null;
  return {project_id:projectId,kind,id,revision,digest:dg};
}

export function planAssetRefOptions(raw:unknown,kind:"template"|"model"|"environment",projectId:string):PlanAssetRefOption[]{
  const list=Array.isArray(raw)?raw:(isObj(raw)&&Array.isArray(raw.items)?raw.items:[]);
  const out:PlanAssetRefOption[]=[];
  const seen=new Set<string>();
  for(const item of list){
    const ref=asFiveRef(item,kind,projectId);
    if(!ref)continue;
    const key=String(ref.digest);
    if(seen.has(key))continue;
    seen.add(key);
    const id=String(ref.id);
    out.push({value:`${id}@${String(ref.revision)}:${key.slice(0,8)}`,label:`${id} (rev ${String(ref.revision)})`,ref});
  }
  return out;
}

export function objectiveRefFromRecord(raw:unknown,projectId:string):RecordValue|null{
  return asFiveRef(raw,"objective",projectId);
}

export function planTaskTypeFromBindings(bindings:RecordValue):PlanTaskType|undefined{
  const t=bindings.task_type;
  return typeof t==="string"&&(PLAN_TASK_TYPES as readonly string[]).includes(t)?t as PlanTaskType:undefined;
}

export interface RunPlanPreflightSectionProps {
  project:string;
  disabled?:boolean;
  client?:RunPreflightClient;
  fetcher?:typeof fetch;
}

export function planDraftForProject(prevProject:string,nextProject:string,currentDraft:string):string{
  return prevProject!==nextProject?"{}":currentDraft;
}

export function RunPlanPreflightSection({project,disabled=false,client,fetcher}:RunPlanPreflightSectionProps){
  const resolvedClient=useMemo(
    ()=>client??createRunPreflightClient(fetcher??fetch),
    [client,fetcher],
  );
  const [appliedBindings,setAppliedBindings]=useState<RecordValue>({});
  const [appliedTaskType,setAppliedTaskType]=useState<PlanTaskType>("fine_tuning");
  const [formEpoch,setFormEpoch]=useState(0);
  const [draftText,setDraftText]=useState("{}");
  const [draftError,setDraftError]=useState<string|null>(null);
  const [invalidatedNotice,setInvalidatedNotice]=useState<string|null>(null);
  const [catalog,setCatalog]=useState<PlanAssetCandidateCatalog|null>(null);
  const [assetLoading,setAssetLoading]=useState(false);
  const [assetError,setAssetError]=useState<string|null>(null);

  // P3: switching project resets host draft, applied bindings, asset candidates and
  // panel epoch synchronously before children render (never leaks A's bindings to B).
  const projectRef=useRef(project);
  projectRef.current=project;
  const [draftProject,setDraftProject]=useState(project);
  if(draftProject!==project){
    setDraftProject(project);
    setAppliedBindings({});
    setAppliedTaskType("fine_tuning");
    setFormEpoch(n=>n+1);
    setDraftText(planDraftForProject(draftProject,project,draftText));
    setDraftError(null);
    setInvalidatedNotice(null);
    setCatalog(null);
    setAssetLoading(false);
    setAssetError(null);
  }

  const readDraftObject=():RecordValue|null=>{
    let parsed:unknown;
    try{parsed=JSON.parse(draftText.trim()||"{}");}catch{
      setDraftError("当前 bindings 草稿不是合法 JSON，请先修正 JSON 语法");
      return null;
    }
    if(!isObj(parsed)){
      setDraftError("当前 bindings 草稿必须是 JSON 对象");
      return null;
    }
    return parsed;
  };

  const patchDraft=(key:string,value:unknown)=>{
    const obj=readDraftObject();
    if(obj===null)return;
    const next={...obj,[key]:value};
    setDraftText(JSON.stringify(next,null,2));
    setDraftError(null);
  };

  const loadAssets=async()=>{
    if(!project.trim()||assetLoading)return;
    setAssetLoading(true);
    setAssetError(null);
    const doFetch=fetcher??fetch;
    const enc=encodeURIComponent(project);
    const getJson=async(path:string,allowNotOk=false):Promise<unknown>=>{
      const res=await doFetch(path,{headers:{Accept:"application/json"}});
      if(!res.ok){
        if(allowNotOk)return null;
        throw Error(`HTTP ${res.status} 读取 ${path} 失败`);
      }
      return await res.json();
    };
    try{
      const [objRaw,tplRaw,modelRaw,envRaw]=await Promise.all([
        getJson(`/api/v1/projects/${enc}/objectives/default`,true),
        getJson(`/api/v1/projects/${enc}/templates?limit=20`),
        getJson(`/api/v1/projects/${enc}/models`),
        getJson(`/api/v1/projects/${enc}/environments?limit=20`),
      ]);
      if(projectRef.current!==project)return;
      setCatalog({
        objective:objectiveRefFromRecord(objRaw,project),
        templates:planAssetRefOptions(tplRaw,"template",project),
        models:planAssetRefOptions(modelRaw,"model",project),
        environments:planAssetRefOptions(envRaw,"environment",project),
      });
    }catch(err){
      setAssetError(err instanceof Error?err.message:String(err));
      setCatalog(null);
    }finally{
      setAssetLoading(false);
    }
  };

  const applyBindings=()=>{
    const obj=readDraftObject();
    if(obj===null)return;
    const hadPrior=formEpoch>0||Object.keys(appliedBindings).length>0;
    const tt=planTaskTypeFromBindings(obj)??"fine_tuning";
    setAppliedBindings({...obj});
    setAppliedTaskType(tt);
    setFormEpoch(n=>n+1);
    setDraftError(null);
    setInvalidatedNotice(hadPrior
      ?"宿主 bindings 已变更：旧预检、PlanConfirmation 与运行确认状态已全部作废，请重新运行计划预检并再次显式确认。"
      :null);
  };

  return <Space direction="vertical" size="middle" style={{display:"flex",marginBottom:16}} data-testid="plan-05c-section">
    <Card title="05C 正式计划实例化与预检 · compiler_for_service（plans 页正式入口）" size="small">
      <Alert type="info" showIcon
        message="bindings + overrides → PlanRevision + Preflight（CPU 预检，不探测/不驻留 CUDA，不授予训练权限）"
        description="流程：1) 运行计划预检（纯预览，未写入可信存储，未固定不可确认/运行）→ 2) 点击“固定当前计划版本”（POST /plans 校验 preview_digest 后固定）→ 3) 勾选显式确认（调用 /confirm 由服务端独立签发 confirmation_id 回执）→ 4) 提交计划运行（登记 202 HOLD 运行意向，不自动执行）→ 5) 点击“显式派发 06A 运行（CPU 工程）”进入显式 dispatch（仅 allowlisted CPU 工程 handler）。训练类计划若服务端已配置 FIT HMAC 准入，请在子面板“FIT 外部准入凭证”输入已签名凭证（或按 zh-my/my-zh 或 ViewRef digest 索引的凭证映射）：凭证仅在页面内存中用于各阶段实时复核，不写入计划/预检/确认/运行意向/日志/浏览器存储，刷新、中止、销毁或切换项目后自动清除并须重新提供；服务端密钥永不下发。切换项目会自动清空草稿、内存凭证与确认状态；training_authorized=false、autostart=false。"/>
      <div style={{marginTop:8}}>
        <Space wrap style={{marginBottom:8}}>
          <Button size="small" loading={assetLoading} disabled={disabled} onClick={()=>void loadAssets()}
            data-testid="plan-05c-load-assets">读取项目真实资产候选（只读）</Button>
          {catalog&&<Button size="small" disabled={disabled||!catalog.objective}
            onClick={()=>{if(catalog.objective)patchDraft("objective",catalog.objective);}}
            aria-label="05C 填入当前冻结目标引用">填入当前冻结目标引用</Button>}
          {catalog&&<Tag>已读取候选：模板 {catalog.templates.length} · 模型 {catalog.models.length} · 环境 {catalog.environments.length}{catalog.objective?" · 冻结目标可用":" · 目标未冻结"}</Tag>}
        </Space>
        {assetError&&<Alert type="error" showIcon style={{marginBottom:8}} message="读取项目资产候选失败（未伪造任何绑定）" description={assetError} data-testid="plan-05c-asset-error"/>}
        {catalog&&<Space wrap style={{marginBottom:8}}>
          <Select aria-label="05C 选择真实模板引用" placeholder="选择真实模板 ref 填入草稿" style={{minWidth:240}} value={undefined}
            virtual={false} disabled={disabled} options={catalog.templates}
            onChange={(_v,opt)=>{const o=opt as unknown as PlanAssetRefOption|undefined;if(o?.ref)patchDraft("template",o.ref);}}/>
          <Select aria-label="05C 选择真实模型引用" placeholder="选择真实模型 ref 填入草稿" style={{minWidth:240}} value={undefined}
            virtual={false} disabled={disabled} options={catalog.models}
            onChange={(_v,opt)=>{const o=opt as unknown as PlanAssetRefOption|undefined;if(o?.ref)patchDraft("model",o.ref);}}/>
          <Select aria-label="05C 选择真实环境引用" placeholder="选择真实环境 ref 填入草稿" style={{minWidth:240}} value={undefined}
            virtual={false} disabled={disabled} options={catalog.environments}
            onChange={(_v,opt)=>{const o=opt as unknown as PlanAssetRefOption|undefined;if(o?.ref)patchDraft("environment",o.ref);}}/>
        </Space>}
        <Typography.Text strong>05C bindings 草稿 JSON（应用后传入 RunPreflightPanel；改绑定须重新预检确认）</Typography.Text>
        <Input.TextArea aria-label="05C bindings JSON 草稿" rows={6} value={draftText} disabled={disabled}
          style={{marginTop:4,fontFamily:"monospace"}} onChange={e=>setDraftText(e.target.value)}/>
        <Space wrap style={{marginTop:8}}>
          <Button type="primary" disabled={disabled} onClick={applyBindings}
            data-testid="plan-05c-apply-bindings">应用绑定到 05C 预检表单</Button>
          <Typography.Text type="secondary">应用绑定后仍需点击子面板“运行计划预检”；未预检或变更后提交按钮保持禁用。</Typography.Text>
        </Space>
        {draftError&&<Alert type="error" showIcon style={{marginTop:8}} message={draftError} data-testid="plan-05c-bindings-error"/>}
        {invalidatedNotice&&<Alert type="warning" showIcon style={{marginTop:8}} message={invalidatedNotice}
          data-testid="plan-05c-bindings-invalidated"/>}
      </div>
    </Card>
    <RunPreflightPanel
      key={`${project}:${formEpoch}`}
      project={project}
      taskType={appliedTaskType}
      bindings={appliedBindings}
      client={resolvedClient}
      disabled={disabled}
    />
  </Space>;
}

// ===========================================================================
// R6 06B · 执行计划与任务详情（planId → DAG + task detail）
// Uses createDagExecutionClient over existing 05C/06A /runs /tasks /actions APIs.
// Pure reducer + controller for offline unit tests; real Chromium journeys in
// tests/ui/integration/r6_06b_browser.py verify refresh, log disconnect and deep links.
// ===========================================================================

export type DagViewMode="graph"|"list"|"stages";
export type DagLogScope="run"|"task";
export type DagLogStatus="idle"|"connecting"|"live"|"offline"|"paused"|"error";
export type DagCopyKind="deepLink"|"runId"|"task"|"logs"|"config";

export interface DagReconnectRecord{
  id:string;kind:"disconnect"|"reconnect";at:number;cursor:number;afterCursor?:number;detail:string;
}

export interface DagWorkbenchState{
  project:string;
  plans:DagPlanSummary[];plansNext:string|null;plansLoading:boolean;plansError:string|null;
  planId:string;planIdInput:string;runIdInput:string;
  planDetail:DagPlanDetail|null;planLoading:boolean;planError:string|null;
  runs:DagRunView[];runsNext:string|null;runsLoading:boolean;runsError:string|null;
  runId:string;run:DagRunView|null;runLoading:boolean;runPollError:string|null;
  lastRunUpdatedAt:number|null;
  selectedTaskId:string|null;selectedPlanNodeId:string|null;taskAttempt:number|null;
  taskDetail:DagTaskDetail|null;taskLoading:boolean;taskError:string|null;taskRequestId:number;
  logScope:DagLogScope;logPageSize:number;logStatus:DagLogStatus;
  logs:DagLogEntry[];logCursor:number;logHasMore:boolean;logLastSequence:number;
  logDuplicateCount:number;logError:string|null;lastLogUpdatedAt:number|null;
  reconnectAttempt:number;reconnectCount:number;nextRetryInMs:number|null;
  reconnectHistory:DagReconnectRecord[];historySeq:number;
  environmentId:string|null;environmentDetail:Record<string,unknown>|null;environmentError:string|null;
  chat:ChatView|null;chatLoading:boolean;chatError:string|null;chatSessionId:string;
  decisionText:string;
  busyAction:string|null;actionError:string|null;notice:string|null;
  lastCopied:{label:string;content:string;clipboardOk:boolean}|null;
  viewMode:DagViewMode;activeStageKeys:string[];
  epoch:number;logEpoch:number;initializing:boolean;
}

export type DagWorkbenchAction=
  |{type:"init/start"}|{type:"init/done"}
  |{type:"input/plan";value:string}|{type:"input/run";value:string}|{type:"decision/text";value:string}
  |{type:"plans/loading";append?:boolean}|{type:"plans/loaded";items:DagPlanSummary[];next:string|null;append?:boolean}
  |{type:"plans/error";message:string}
  |{type:"plan/clear"}
  |{type:"plan/start";epoch:number;planId:string;taskRequestId:number}
  |{type:"plan/detail";epoch:number;detail:DagPlanDetail|null;error:string|null}
  |{type:"plan/runs";epoch:number;runs:DagRunView[];next:string|null;append?:boolean;error?:string|null}
  |{type:"runs/loading";loading:boolean}
  |{type:"run/start";epoch:number;runId:string;taskId:string|null;attempt:number|null;taskRequestId:number}
  |{type:"run/loaded";epoch:number;run:DagRunView;planId:string;planDetail?:DagPlanDetail|null;
      runs?:DagRunView[];runsNext?:string|null;taskId:string|null;attempt:number|null;at:number;taskRequestId:number}
  |{type:"run/refresh";run:DagRunView;at:number}
  |{type:"run/refreshError";message:string}
  |{type:"run/error";epoch:number;runId:string;message:string}
  |{type:"task/loading";requestId:number;taskId:string|null;attempt:number|null}
  |{type:"task/loaded";requestId:number;detail:DagTaskDetail;at:number}
  |{type:"task/polled";runId:string;taskId:string;attempt:number|null;detail:DagTaskDetail;at:number}
  |{type:"task/error";requestId:number;message:string}
  |{type:"planNode/select";nodeId:string|null}
  |{type:"log/reset"}|{type:"log/scope";scope:DagLogScope;pageSize?:number}
  |{type:"log/page";logEpoch:number;runId:string;requestCursor:number;page:DagLogPage;at:number}
  |{type:"log/offline";attempt:number;retryInMs:number;message:string;at:number}
  |{type:"log/pause"}|{type:"log/resume"}|{type:"log/error";message:string}
  |{type:"chat/loading";sessionId:string}|{type:"chat/loaded";sessionId:string;chat:ChatView}
  |{type:"chat/error";sessionId:string;message:string}
  |{type:"env/loaded";environmentId:string;detail:Record<string,unknown>|null;error:string|null}
  |{type:"view/mode";mode:DagViewMode}|{type:"stage/keys";keys:string[]}
  |{type:"action/start";action:string}|{type:"action/end";error:string|null;notice?:string|null}
  |{type:"notice/set";message:string|null}
  |{type:"copy/set";label:string;content:string;clipboardOk:boolean};

export const DAG_MAX_LOG_BUFFER=2000;
const DAG_STAGE_STATUS:Record<string,string>={
  SUCCEEDED:"done",SKIPPED:"done",RUNNING:"running",FAILED:"failed",CANCELLED:"failed",BLOCKED:"failed",
};

function dagSessionFor(planId:string,runId:string,taskId:string|null):string{
  return diagnosticSessionId({planId:planId||null,runId:runId||null,taskId});
}
function stageKeysForTask(state:DagWorkbenchState,taskId:string|null):string[]{
  if(!taskId)return state.activeStageKeys;
  const model=buildDagModel({planGraph:state.planDetail?.graph??null,run:state.run});
  const n=model.nodes.find(x=>x.id===taskId);
  if(!n)return state.activeStageKeys;
  const key="stage-"+n.stageIndex;
  return state.activeStageKeys.includes(key)?state.activeStageKeys:[...state.activeStageKeys,key].sort();
}
function resetLogBuffer(state:DagWorkbenchState,status:DagLogStatus,keepLastTime=false):Pick<DagWorkbenchState,
  "logs"|"logCursor"|"logHasMore"|"logStatus"|"logError"|"lastLogUpdatedAt"|"reconnectAttempt"|"nextRetryInMs"|"logEpoch"|"logDuplicateCount">{
  return {
    logs:[],logCursor:0,logHasMore:false,logStatus:status,logError:null,
    lastLogUpdatedAt:keepLastTime?state.lastLogUpdatedAt:null,
    reconnectAttempt:0,nextRetryInMs:null,logEpoch:state.logEpoch+1,logDuplicateCount:0,
  };
}
function applySelectionChat(state:DagWorkbenchState,planId:string,runId:string,taskId:string|null):Partial<DagWorkbenchState>{
  const key=dagSessionFor(planId,runId,taskId);
  if(key===state.chatSessionId)return {};
  return {chatSessionId:key,chat:null,chatError:null,chatLoading:!!(planId||runId)};
}

export function dagWorkbenchInitialState(project:string):DagWorkbenchState{
  return {
    project,plans:[],plansNext:null,plansLoading:false,plansError:null,
    planId:"",planIdInput:"",runIdInput:"",
    planDetail:null,planLoading:false,planError:null,
    runs:[],runsNext:null,runsLoading:false,runsError:null,
    runId:"",run:null,runLoading:false,runPollError:null,lastRunUpdatedAt:null,
    selectedTaskId:null,selectedPlanNodeId:null,taskAttempt:null,
    taskDetail:null,taskLoading:false,taskError:null,taskRequestId:0,
    logScope:"run",logPageSize:50,logStatus:"idle",
    logs:[],logCursor:0,logHasMore:false,logLastSequence:0,
    logDuplicateCount:0,logError:null,lastLogUpdatedAt:null,
    reconnectAttempt:0,reconnectCount:0,nextRetryInMs:null,
    reconnectHistory:[],historySeq:0,
    environmentId:null,environmentDetail:null,environmentError:null,
    chat:null,chatLoading:false,chatError:null,chatSessionId:dagSessionFor("","",null),
    decisionText:'{"decision":"approved"}',
    busyAction:null,actionError:null,notice:null,lastCopied:null,
    viewMode:"graph",activeStageKeys:["stage-0"],epoch:0,logEpoch:0,initializing:false,
  };
}

function upsertDagRun(list:DagRunView[],run:DagRunView):DagRunView[]{
  const out=list.filter(x=>x.id!==run.id);
  out.push(run);
  return sortPlanRunsDesc(out);
}

export function dagWorkbenchReducer(state:DagWorkbenchState,action:DagWorkbenchAction):DagWorkbenchState{
  switch(action.type){
    case "init/start":return {...state,initializing:true,plansLoading:true,plansError:null};
    case "init/done":return {...state,initializing:false};
    case "input/plan":return {...state,planIdInput:action.value};
    case "input/run":return {...state,runIdInput:action.value};
    case "decision/text":return {...state,decisionText:action.value};
    case "plans/loading":return {...state,plansLoading:true,...(action.append?{}:{plansError:null})};
    case "plans/loaded":{
      const merged=action.append?[...state.plans.filter(p=>!action.items.some(n=>n.plan_id===p.plan_id)),...action.items]:action.items;
      const seen=new Set<string>();const dedup:DagPlanSummary[]=[];
      for(const p of merged){if(!seen.has(p.plan_id)){seen.add(p.plan_id);dedup.push(p);}}
      return {...state,plans:dedup,plansNext:action.next,plansLoading:false,plansError:null};
    }
    case "plans/error":return {...state,plansLoading:false,plansError:redactLogText(action.message)};
    case "plan/clear":{
      const logsReset=resetLogBuffer(state,"idle");
      return {...state,...logsReset,planId:"",planIdInput:"",runIdInput:"",planDetail:null,planError:null,
        runs:[],runsNext:null,runId:"",run:null,runPollError:null,lastRunUpdatedAt:null,
        selectedTaskId:null,selectedPlanNodeId:null,taskAttempt:null,taskDetail:null,taskError:null,taskLoading:false,
        reconnectHistory:[],environmentId:null,environmentDetail:null,environmentError:null,
        ...applySelectionChat(state,"","",null)};
    }
    case "plan/start":{
      const logsReset=resetLogBuffer(state,"idle");
      return {...state,...logsReset,planId:action.planId,planIdInput:action.planId,
        planLoading:true,planError:null,planDetail:state.planId===action.planId?state.planDetail:null,
        runs:state.planId===action.planId?state.runs:[],runsNext:state.planId===action.planId?state.runsNext:null,
        runId:"",run:null,runLoading:false,runPollError:null,lastRunUpdatedAt:null,
        selectedTaskId:null,selectedPlanNodeId:null,taskAttempt:null,taskDetail:null,taskError:null,taskLoading:false,
        taskRequestId:action.taskRequestId,
        reconnectHistory:[],environmentId:null,environmentDetail:null,environmentError:null,
        epoch:action.epoch,...applySelectionChat(state,action.planId,"",null)};
    }
    case "plan/detail":{
      if(action.epoch!==state.epoch)return state;
      if(action.detail){
        const levels=action.detail.graph?.levels.length??0;
        const defaultKeys=levels<=4?Array.from({length:levels},(_,i)=>"stage-"+i):["stage-0","stage-1"];
        return {...state,planDetail:action.detail,planId:action.detail.plan_id,planIdInput:action.detail.plan_id,
          planLoading:false,planError:null,environmentId:action.detail.environment.environmentId,environmentDetail:null,environmentError:null,
          activeStageKeys:state.activeStageKeys.length?state.activeStageKeys:defaultKeys};
      }
      return {...state,planDetail:null,planLoading:false,planError:action.error?redactLogText(action.error):null};
    }
    case "plan/runs":{
      if(action.epoch!==state.epoch)return state;
      const runs=action.append?sortPlanRunsDesc([...state.runs.filter(r=>!action.runs.some(n=>n.id===r.id)),...action.runs]):sortPlanRunsDesc(action.runs);
      return {...state,runs,runsNext:action.next,runsLoading:false,runsError:action.error?redactLogText(action.error):null};
    }
    case "runs/loading":return {...state,runsLoading:action.loading};
    case "run/start":{
      const changed=state.runId!==action.runId;
      const logsReset=changed?resetLogBuffer(state,action.runId?"connecting":"idle"):resetLogBuffer(state,"connecting");
      const base={...state,...logsReset,runId:action.runId,runIdInput:action.runId,
        run:changed?null:state.run,runLoading:true,runPollError:null,...(changed?{lastRunUpdatedAt:null}:{}),
        selectedTaskId:action.taskId,selectedPlanNodeId:null,taskAttempt:action.attempt,
        taskDetail:null,taskError:null,taskLoading:action.taskId!==null,
        taskRequestId:action.taskRequestId,
        ...(changed?{reconnectHistory:[]}:{})};
      return {...base,...applySelectionChat(base,base.planId,action.runId,action.taskId)};
    }
    case "run/loaded":{
      if(action.epoch!==state.epoch)return state;
      const runs=action.runs?upsertListWithRun(action.runs,action.run):upsertDagRun(state.runs,action.run);
      const nextPlanId=action.planId||state.planId;
      const base={...state,run:action.run,runId:action.run.id,runIdInput:action.run.id,runLoading:false,runPollError:null,
        lastRunUpdatedAt:action.at,runs,runsNext:action.runsNext!==undefined?action.runsNext:state.runsNext,
        planId:nextPlanId,planIdInput:nextPlanId,
        planDetail:action.planDetail!==undefined?action.planDetail:state.planDetail,
        selectedTaskId:action.taskId,selectedPlanNodeId:null,taskAttempt:action.attempt,
        taskDetail:null,taskLoading:action.taskId!==null,taskError:null,taskRequestId:action.taskRequestId,
        environmentId:action.planDetail?action.planDetail.environment.environmentId:state.environmentId};
      return {...base,...applySelectionChat(base,nextPlanId,action.run.id,action.taskId)};
    }
    case "run/refresh":{
      if(state.runId&&state.runId!==action.run.id)return state;
      return {...state,run:action.run,runs:upsertDagRun(state.runs,action.run),lastRunUpdatedAt:action.at,runPollError:null};
    }
    case "run/refreshError":return {...state,runPollError:redactLogText(action.message)};
    case "run/error":
      if(action.epoch!==state.epoch)return state;
      return {...state,runLoading:false,runPollError:redactLogText(action.message),
        run:state.runId===action.runId?state.run:null};
    case "task/loading":{
      const next={...state,selectedTaskId:action.taskId,selectedPlanNodeId:null,taskAttempt:action.attempt,
        taskLoading:action.taskId!==null,taskError:null,taskRequestId:action.requestId,
        taskDetail:(action.taskId&&action.taskId===state.selectedTaskId&&action.attempt===state.taskAttempt)?state.taskDetail:null};
      const chatPatch=applySelectionChat(next,next.planId,next.runId,action.taskId);
      return {...next,...chatPatch,activeStageKeys:stageKeysForTask(next,action.taskId)};
    }
    case "task/loaded":
      if(action.requestId!==state.taskRequestId||action.detail.task_id!==state.selectedTaskId||action.detail.run_id!==state.runId)return state;
      return {...state,taskDetail:action.detail,taskLoading:false,taskError:null,lastRunUpdatedAt:action.at};
    case "task/polled":
      if(action.detail.run_id!==action.runId||action.detail.task_id!==action.taskId)return state;
      if(state.runId!==action.runId||state.selectedTaskId!==action.taskId||state.taskAttempt!==action.attempt)return state;
      return {...state,taskDetail:action.detail,lastRunUpdatedAt:action.at};
    case "task/error":
      if(action.requestId!==state.taskRequestId)return state;
      return {...state,taskDetail:null,taskLoading:false,taskError:redactLogText(action.message)};
    case "planNode/select":{
      const base={...state,selectedPlanNodeId:action.nodeId,selectedTaskId:null,taskDetail:null,taskError:null,taskLoading:false};
      return {...base,...applySelectionChat(base,base.planId,"",null)};
    }
    case "log/reset":return {...state,...resetLogBuffer(state,state.runId?"connecting":"idle")};
    case "log/scope":return {...state,logScope:action.scope,logPageSize:action.pageSize??state.logPageSize,
      ...resetLogBuffer(state,state.runId?"connecting":"idle")};
    case "log/page":{
      if(action.logEpoch!==state.logEpoch||action.runId!==state.runId)return state;
      const seen=new Set(state.logs.map(l=>l.sequence));
      const added:DagLogEntry[]=[];
      let dups=0;
      for(const entry of action.page.logs){
        if(entry.sequence<=action.requestCursor||seen.has(entry.sequence)){dups++;continue;}
        seen.add(entry.sequence);added.push(entry);
      }
      let merged=[...state.logs,...added].sort((a,b)=>a.sequence-b.sequence);
      if(merged.length>DAG_MAX_LOG_BUFFER)merged=merged.slice(merged.length-DAG_MAX_LOG_BUFFER);
      const nextCursor=Math.max(state.logCursor,action.page.next_cursor,added.length?added[added.length-1]!.sequence:0);
      const recovered=state.logStatus==="offline";
      const nextHist=dagAppendHistory(state,"reconnect",action.at,state.logCursor,nextCursor,
        `游标 ${state.logCursor} → ${nextCursor}，补拉新增 ${added.length} 条日志（去重 ${dups} 条）`);
      return {...state,logs:merged,logCursor:nextCursor,logHasMore:action.page.has_more,
        logLastSequence:Math.max(state.logLastSequence,action.page.last_sequence),
        logDuplicateCount:state.logDuplicateCount+dups,
        logStatus:state.logStatus==="paused"?"paused":"live",logError:null,lastLogUpdatedAt:action.at,
        reconnectAttempt:0,nextRetryInMs:null,
        reconnectCount:state.reconnectCount+(recovered?1:0),
        ...(recovered?nextHist:{})};
    }
    case "log/offline":{
      const was=state.logStatus==="offline";
      const hist=dagAppendHistory(state,"disconnect",action.at,state.logCursor,undefined,
        `日志流中断：${redactLogText(action.message)}；保留游标 after=${state.logCursor} 与最后更新时间`);
      return {...state,logStatus:state.logStatus==="paused"?"paused":"offline",
        reconnectAttempt:action.attempt,nextRetryInMs:action.retryInMs,logError:redactLogText(action.message),
        ...(was?{}:hist)};
    }
    case "log/pause":return {...state,logStatus:"paused",nextRetryInMs:null};
    case "log/resume":return {...state,logStatus:state.runId?"connecting":"idle",logError:null};
    case "log/error":return {...state,logStatus:"error",logError:redactLogText(action.message),nextRetryInMs:null};
    case "chat/loading":
      return action.sessionId===state.chatSessionId?{...state,chatLoading:true,chatError:null}:state;
    case "chat/loaded":
      return action.sessionId===state.chatSessionId?{...state,chat:action.chat,chatLoading:false,chatError:null}:state;
    case "chat/error":
      return action.sessionId===state.chatSessionId?{...state,chatLoading:false,chatError:redactLogText(action.message)}:state;
    case "env/loaded":
      return action.environmentId===state.environmentId?{...state,environmentDetail:action.detail,environmentError:action.error}:state;
    case "view/mode":return {...state,viewMode:action.mode};
    case "stage/keys":return {...state,activeStageKeys:action.keys};
    case "action/start":return {...state,busyAction:action.action,actionError:null,notice:null};
    case "action/end":return {...state,busyAction:null,actionError:action.error?redactLogText(action.error):null,notice:action.notice??null};
    case "notice/set":return {...state,notice:action.message};
    case "copy/set":return {...state,lastCopied:{label:action.label,content:action.content,clipboardOk:action.clipboardOk}};
    default:return state;
  }
}

function dagAppendHistory(state:DagWorkbenchState,kind:DagReconnectRecord["kind"],at:number,cursor:number,afterCursor:number|undefined,detail:string):Pick<DagWorkbenchState,"reconnectHistory"|"historySeq">{
  const seq=state.historySeq+1;
  const rec:DagReconnectRecord={id:`rh-${seq}`,kind,at,cursor,afterCursor,detail:redactLogText(detail)};
  let out=[...state.reconnectHistory,rec];
  if(out.length>100)out=out.slice(out.length-100);
  return {reconnectHistory:out,historySeq:seq};
}
function upsertListWithRun(list:DagRunView[],run:DagRunView):DagRunView[]{
  return upsertDagRun(list.filter(x=>x.id!==run.id),run);
}

export function computeDagBackoffMs(attempt:number,jitter=0):number{
  const n=Math.max(1,Math.min(10,Math.floor(attempt)));
  const base=Math.min(8000,500*Math.pow(2,n-1));
  const j=Number.isFinite(jitter)?Math.max(0,Math.min(1,jitter)):0;
  return Math.round(base+Math.round(j*250));
}

export function dagActionGate(run:DagRunView|null,action:"pause"|"resume"|"cancel"|"retry"): {ok:boolean;reason:string|null}{
  if(!run)return {ok:false,reason:"请先选择并加载运行"};
  const avail=run.available_actions;
  if(avail.length||run.terminal||["QUEUED","RUNNING","PAUSED","INTERRUPTED","FAILED","CANCELLED","RECOVERY_REQUIRED","WAITING_EXTERNAL"].includes(run.state)){
    if(avail.includes(action))return {ok:true,reason:null};
    return {ok:false,reason:`当前状态 ${run.state} 服务端未开放 ${action}（available_actions=[${avail.join(", ")}]）`};
  }
  return {ok:false,reason:`当前状态 ${run.state} 不支持 ${action}`};
}

export function formatDagMs(ms:number|null|undefined):string{
  if(typeof ms!=="number"||!Number.isFinite(ms))return "—";
  return new Date(ms).toISOString().replace("T"," ").slice(0,19)+" UTC";
}
export function formatDagAnyTime(v:unknown):string{
  if(typeof v==="number"&&Number.isFinite(v)){
    const ms=v>1e11?v:v*1000;
    return formatDagMs(ms);
  }
  if(typeof v==="string"&&v.trim()){
    const t=Date.parse(v);
    if(Number.isFinite(t))return formatDagMs(t);
  }
  return "—";
}

// ----- DAG projection: merge plan graph nodes with 06A run task states, preserve cross-group edges -----

export interface DagModelNode{
  id:string;label:string;kind:string;capability:string|null;status:string;attempt:number;
  upstream:string[];downstream:string[];outputs:unknown;parameters:unknown;input_refs:unknown;bound_inputs:unknown;
  receipt_digest:string|null;handoff_id:string|null;human_gate:boolean;terminal:boolean;
  block_reason:string|null;wait_reason:string|null;skip_reason:string|null;position:number;
  stageIndex:number;attempts:DagTaskAttempt[];
}
export interface DagModel{
  nodes:DagModelNode[];edges:{from:string;to:string}[];levels:string[][];
  crossGroupEdges:{from:string;to:string;fromStage:number;toStage:number}[];
}

export function buildDagModel(input:{planGraph?:DagPlanDetail["graph"];run?:DagRunView|null}):DagModel{
  const planNodes=input.planGraph?.nodes??[];
  const runTasks=input.run?.tasks??[];
  const planMap=new Map(planNodes.map(n=>[n.id,n]));
  const runMap=new Map(runTasks.map(t=>[t.task_id,t]));
  const orderedIds:string[]=[];
  const pushId=(id:string)=>{if(id&&!orderedIds.includes(id))orderedIds.push(id);};
  if(runTasks.length){
    const sorted=[...runTasks].sort((a,b)=>a.position-b.position);
    for(const t of sorted)pushId(t.task_id);
  }
  for(const n of planNodes)pushId(n.id);
  for(const t of runTasks)pushId(t.task_id);
  const known=new Set(orderedIds);
  const nodes=new Map<string,DagModelNode>();
  orderedIds.forEach((id,index)=>{
    const pn=planMap.get(id),rt=runMap.get(id);
    const upstream=[...new Set([...(rt?rt.dependencies:[]),...(pn?pn.upstream:[])])].filter(u=>known.has(u)&&u!==id);
    const explicitDown=[...(rt?rt.dependents:[]),...(pn?pn.downstream:[])].filter(d=>known.has(d)&&d!==id);
    nodes.set(id,{
      id,label:pn?.label??id,kind:rt?.kind??pn?.kind??"capability",capability:rt?.capability??pn?.capability??null,
      status:rt?.status??"PENDING",attempt:rt?.attempt??0,
      upstream,downstream:[...new Set(explicitDown)],
      outputs:redactSecrets(rt?.outputs??null),parameters:redactSecrets(pn?.parameters??null),
      input_refs:redactSecrets(pn?.input_refs??null),bound_inputs:redactSecrets(pn?.bound_inputs??null),
      receipt_digest:rt?.receipt_digest??null,handoff_id:rt?.handoff_id??null,
      human_gate:rt?.human_gate??(pn?.raw.human_gate===true),terminal:rt?rt.terminal:false,
      block_reason:rt?.block_reason??null,wait_reason:rt?.wait_reason??null,skip_reason:rt?.skip_reason??null,
      position:rt?rt.position:index,stageIndex:0,
      attempts:rt?.attempts??[],
    });
  });
  // Symmetrize dependencies so cross-group edges survive even when only one side is present.
  for(const n of nodes.values()){
    for(const d of n.downstream){
      const target=nodes.get(d);
      if(target&&!target.upstream.includes(n.id)){target.upstream.push(n.id);target.upstream.sort();}
    }
    for(const u of n.upstream){
      const src=nodes.get(u);
      if(src&&!src.downstream.includes(n.id)){src.downstream.push(n.id);src.downstream.sort();}
    }
  }
  for(const n of nodes.values()){
    n.upstream.sort();n.downstream.sort();
  }
  // Kahn topological levels (cycle-safe fallback appends remaining in stable position order).
  const remaining=new Map<string,number>();
  for(const n of nodes.values())remaining.set(n.id,n.upstream.filter(u=>nodes.has(u)).length);
  const placed=new Set<string>();const levels:string[][]=[];
  while(placed.size<nodes.size){
    const layer:string[]=[];
    for(const id of orderedIds){
      if(placed.has(id))continue;
      if((remaining.get(id)??0)===0)layer.push(id);
    }
    if(!layer.length){
      for(const id of orderedIds)if(!placed.has(id)){layer.push(id);break;}
    }
    if(!layer.length)break;
    for(const id of layer)placed.add(id);
    levels.push(layer);
    for(const n of nodes.values()){
      if(placed.has(n.id))continue;
      const rem=n.upstream.filter(u=>layer.includes(u)).length;
      if(rem)remaining.set(n.id,Math.max(0,(remaining.get(n.id)??0)-rem));
    }
  }
  const stageIndex=new Map<string,number>();
  levels.forEach((lv,i)=>lv.forEach(id=>stageIndex.set(id,i)));
  const modelNodes=orderedIds.map(id=>{const n=nodes.get(id)!;n.stageIndex=stageIndex.get(id)??0;return n;});
  const edges:{from:string;to:string}[]=[];
  for(const n of modelNodes)for(const u of n.upstream)if(nodes.has(u))edges.push({from:u,to:n.id});
  const crossGroupEdges=edges.map(e=>({...e,fromStage:stageIndex.get(e.from)??0,toStage:stageIndex.get(e.to)??0}))
    .filter(e=>e.fromStage!==e.toStage).sort((a,b)=>a.fromStage-b.fromStage||a.toStage-b.toStage||a.from.localeCompare(b.from));
  return {nodes:modelNodes,edges,levels,crossGroupEdges};
}

// ----- Curves from real task outputs and real ledger events (never fabricated metrics) -----

export interface DagCurvePoint{x:number;y:number;label?:string}
export interface DagCurveSeries{key:string;label:string;kind:"metric"|"progress";points:DagCurvePoint[]}

export function buildDagCurves(input:{run?:DagRunView|null;taskDetail?:DagTaskDetail|null;logs?:DagLogEntry[]}):{
  metrics:DagCurveSeries[];progress:DagCurveSeries[];
}{
  const buckets=new Map<string,DagCurvePoint[]>();
  const addPoint=(name:string,p:DagCurvePoint)=>{
    if(!Number.isFinite(p.x)||!Number.isFinite(p.y))return;
    let arr=buckets.get(name);if(!arr){arr=[];buckets.set(name,arr);}
    arr.push(p);
  };
  const metricNameRe=/loss|(^|_)lr($|_)|learning_rate|chrf|bleu|score|accuracy|acc|ppl|perplexity|reward|margin|delta_corpus|ser$|wer$/i;
  const xKeys=new Set(["step","epoch","iteration","iter","seq","index","idx"]);
  const harvest=(objVal:unknown,taskLabel:string,defaultX:number)=>{
    if(!isObj(objVal))return;
    if(Array.isArray(objVal.metrics)){
      objVal.metrics.forEach((m,i)=>{
        if(!isObj(m))return;
        const xVal=m.step??m.epoch??m.iteration??m.seq??m.index;
        const x=typeof xVal==="number"&&Number.isFinite(xVal)?xVal:i;
        for(const [k,v] of Object.entries(m)){
          if(xKeys.has(k)||typeof v!=="number"||!Number.isFinite(v))continue;
          addPoint(k,{x,y:v,label:`${taskLabel} @${x}`});
        }
      });
    }
    const stepVal=objVal.step??objVal.epoch;
    const sx=typeof stepVal==="number"&&Number.isFinite(stepVal)?stepVal:defaultX;
    for(const [k,v] of Object.entries(objVal)){
      if(xKeys.has(k)||typeof v!=="number"||!Number.isFinite(v)||!metricNameRe.test(k))continue;
      addPoint(k,{x:sx,y:v,label:`${taskLabel} @${sx}`});
    }
  };
  const run=input.run??null;
  if(run){
    for(const t of [...run.tasks].sort((a,b)=>a.position-b.position)){
      const out=isObj(t.outputs)?t.outputs:(isObj(t.output)&&isObj(t.output.outputs)?t.output.outputs:null);
      harvest(out,t.task_id,t.position+1);
    }
  }
  if(input.taskDetail?.output&&isObj(input.taskDetail.output)){
    const out=isObj(input.taskDetail.output.outputs)?input.taskDetail.output.outputs:null;
    if(out)harvest(out,input.taskDetail.task_id,(input.taskDetail.attempt||1));
  }
  const metrics:DagCurveSeries[]=[];
  for(const [k,pts] of buckets.entries()){
    const dedup=new Map<string,DagCurvePoint>();
    for(const p of pts)dedup.set(`${p.x}|${p.label??""}`,p);
    const sorted=[...dedup.values()].sort((a,b)=>a.x-b.x).slice(0,500);
    if(sorted.length)metrics.push({key:"metric:"+k,label:k,kind:"metric",points:sorted});
  }
  metrics.sort((a,b)=>a.label.localeCompare(b.label));
  const progress: DagCurveSeries[]=[];
  const events=(input.logs&&input.logs.length?input.logs.map(l=>({sequence:l.sequence,kind:l.kind,detail:l.detail})):run?.events??[]);
  if(events.length){
    const sorted=[...events].sort((a,b)=>a.sequence-b.sequence);
    const committed=new Set<string>(),failed=new Set<string>();
    const committedPts:DagCurvePoint[]=[],failedPts:DagCurvePoint[]=[];
    sorted.forEach((e,i)=>{
      const tid=typeof e.detail.task_id==="string"?e.detail.task_id:typeof e.detail.stage_id==="string"?e.detail.stage_id:null;
      if((e.kind==="TASK_COMMITTED"||e.kind==="STAGE_COMMITTED")&&tid)committed.add(tid);
      if((e.kind==="TASK_FAILED"||e.kind==="STAGE_FAILED")&&tid)failed.add(tid);
      if(i%Math.max(1,Math.floor(sorted.length/150))===0||i===sorted.length-1){
        committedPts.push({x:e.sequence,y:committed.size,label:`seq ${e.sequence}`});
        failedPts.push({x:e.sequence,y:failed.size,label:`seq ${e.sequence}`});
      }
    });
    progress.push({key:"progress:committed",label:"已提交任务数（按账本事件 sequence）",kind:"progress",points:committedPts});
    progress.push({key:"progress:failed",label:"已记录失败任务数（按账本事件 sequence）",kind:"progress",points:failedPts});
  }
  return {metrics:metrics.slice(0,4),progress};
}

// ----- Controller: cursor log following with backoff reconnect, CAS actions, deep links -----

export const STORAGE_DAG_KEY=(project:string)=>"xmodel.r6.06b.selection."+project;

function dagErrMsg(e:unknown):string{return redactLogText(errMsg(e));}
function unrefTimer(t:ReturnType<typeof setTimeout>):void{
  const maybe=t as unknown as {unref?:()=>void};
  if(typeof maybe.unref==="function")maybe.unref();
}
function defaultMakeKey():string{
  return globalThis.crypto?.randomUUID?.()??("k-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,12));
}

export interface DagExecutionActions{
  refreshAll:()=>Promise<void>;
  refreshRunsList:()=>Promise<void>;
  loadMorePlans:()=>Promise<void>;
  loadMoreRuns:()=>Promise<void>;
  submitPlanInput:()=>Promise<boolean>;
  submitRunInput:()=>Promise<boolean>;
  selectPlan:(planId:string,opts?:{autoSelectRun?:boolean;runId?:string|null;taskId?:string|null;attempt?:number|null;syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean})=>Promise<boolean>;
  selectRun:(runId:string,opts?:{planId?:string;taskId?:string|null;attempt?:number|null;syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean;preserveTask?:boolean})=>Promise<boolean>;
  selectTask:(taskId:string,attempt?:number|null,opts?:{syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean})=>Promise<boolean>;
  selectPlanNode:(nodeId:string|null)=>void;
  setAttempt:(attempt:number|null)=>Promise<void>;
  setLogScope:(scope:DagLogScope)=>void;
  setLogPageSize:(size:number)=>void;
  pauseLogFollow:()=>void;
  resumeLogFollow:()=>void;
  retryNow:()=>Promise<void>;
  resetLogs:()=>Promise<void>;
  runAction:(action:"pause"|"resume"|"cancel"|"retry")=>Promise<boolean>;
  retryTask:(taskId?:string)=>Promise<boolean>;
  humanDecision:(taskId:string)=>Promise<boolean>;
  loadChat:()=>Promise<void>;
  sendDiagnostic:(text:string,signal?:AbortSignal)=>Promise<DeMessage[]>;
  copy:(kind:DagCopyKind)=>Promise<string|null>;
  setViewMode:(mode:DagViewMode)=>void;
  setStageKeys:(keys:string[])=>void;
  editPlanIdInput:(value:string)=>void;
  editRunIdInput:(value:string)=>void;
  editDecisionText:(value:string)=>void;
  clearSelection:()=>void;
}

export interface DagExecutionController extends DagExecutionActions{
  start:(opts?:{deepLink?:ExecutionDeepLink;storageFallback?:boolean})=>Promise<void>;
  dispose:()=>void;
  applyDeepLink:(dl:ExecutionDeepLink,opts?:{fromUrl?:boolean})=>Promise<boolean>;
  pullLogs:(opts?:{force?:boolean})=>Promise<void>;
  refreshRun:(opts?:{silent?:boolean})=>Promise<boolean>;
}

export interface DagExecutionControllerOptions{
  project:string;client:DagExecutionClient;
  getState:()=>DagWorkbenchState;dispatch:(a:DagWorkbenchAction)=>void;
  now?:()=>number;pollMs?:number;random?:()=>number;autoPoll?:boolean;
  basePath?:string;origin?:string;
  storage?:Pick<Storage,"getItem"|"setItem">|null;
  clipboard?:{writeText:(text:string)=>Promise<void>}|null;
  onNavigate?:(url:string,replace:boolean)=>void;
  makeKey?:()=>string;
}

export const RUN_WORKBENCH_EXTERNAL_QUERY_KEYS=["revision","plan_digest"] as const;

/**
 * Keep external exact-revision deep-link query values across workbench URL sync while
 * `buildExecutionDeepLink` still owns project/route/planId/runId/taskId selection.
 * Values are carried verbatim (never validated away or relaxed here): PlanRevisionDeepLinkCard
 * still performs the strict revision + plan_digest verification.
 */
export function mergeRunWorkbenchExternalQuery(
  targetUrl:string,
  current:{hash?:string;search?:string},
):string{
  const hi=targetUrl.indexOf("#");
  const beforeHash=hi>=0?targetUrl.slice(0,hi):targetUrl;
  const targetHash=hi>=0?targetUrl.slice(hi):"";
  const qi=beforeHash.indexOf("?");
  const basePath=qi>=0?beforeHash.slice(0,qi):beforeHash;
  const targetParams=new URLSearchParams(qi>=0?beforeHash.slice(qi+1):"");
  const outerParams=new URLSearchParams((current.search??"").replace(/^\?/,""));
  const curHash=current.hash??"";
  const hqi=curHash.indexOf("?");
  const hashParams=new URLSearchParams(hqi>=0?curHash.slice(hqi+1):"");
  for(const key of RUN_WORKBENCH_EXTERNAL_QUERY_KEYS){
    let value:string|null=null;
    for(const v of outerParams.getAll(key)){if(v!==""){value=v;break;}}
    if(value===null){for(const v of hashParams.getAll(key)){if(v!==""){value=v;break;}}}
    if(value!==null)targetParams.set(key,value);
  }
  const qs=targetParams.toString();
  return `${basePath}${qs?"?"+qs:""}${targetHash}`;
}

export function createDagExecutionController(opts:DagExecutionControllerOptions):DagExecutionController{
  const {project,client,getState,dispatch}=opts;
  const now=opts.now??(()=>Date.now());
  const pollMs=opts.pollMs??1500;
  const random=opts.random??Math.random;
  const autoPoll=opts.autoPoll??true;
  const makeKey=opts.makeKey??defaultMakeKey;
  const storage=opts.storage??null;
  let disposed=false,lifecycle=0,planSeq=0,taskSeq=0;
  let abortCtl=new AbortController();
  let tickTimer:ReturnType<typeof setTimeout>|null=null,tickRunning=false;
  let logInFlight:Promise<void>|null=null,runInFlight:Promise<boolean>|null=null;
  let listenersAttached=false;

  const alive=(life:number)=>!disposed&&life===lifecycle;
  const aliveEpoch=(seq:number,life:number)=>alive(life)&&seq===planSeq;
  const clearTick=()=>{if(tickTimer!==null){clearTimeout(tickTimer);tickTimer=null;}};

  const readSaved=():ExecutionDeepLink|null=>{
    if(!storage)return null;
    try{
      const raw=storage.getItem(STORAGE_DAG_KEY(project));
      if(!raw)return null;
      const p:unknown=JSON.parse(raw);
      if(!isObj(p))return null;
      const s=(k:string)=>typeof p[k]==="string"&&p[k].trim()?String(p[k]):null;
      return {projectId:project,planId:s("planId"),runId:s("runId"),taskId:s("taskId"),
        attempt:typeof p.attempt==="number"&&Number.isInteger(p.attempt)&&p.attempt>=1?p.attempt:null};
    }catch{return null;}
  };
  const persistSession=()=>{
    if(!storage)return;
    try{
      const s=getState();
      storage.setItem(STORAGE_DAG_KEY(project),JSON.stringify({
        planId:s.planId||null,runId:s.runId||null,taskId:s.selectedTaskId,attempt:s.taskAttempt}));
    }catch{/* quota / private mode */}
  };
  const isLegacyUrl=():boolean=>{
    if(typeof window==="undefined")return false;
    const h=window.location.hash;
    if(h.startsWith("#/runs/")||h.startsWith("#/legacy/runs"))return true;
    try{return new URLSearchParams(window.location.search).get("page")==="runs";}catch{return false;}
  };
  const currentDeepLinkUrl=():string=>{
    const s=getState();
    const basePath=opts.basePath??(typeof window!=="undefined"?window.location.pathname:"");
    return buildExecutionDeepLink({projectId:project,planId:s.planId||null,runId:s.runId||null,
      taskId:s.selectedPlanNodeId?null:s.selectedTaskId,attempt:s.taskAttempt},{basePath,legacy:isLegacyUrl()});
  };
  const syncUrl=(replace:boolean)=>{
    persistSession();
    const built=currentDeepLinkUrl();
    const url=typeof window!=="undefined"
      ?mergeRunWorkbenchExternalQuery(built,{hash:window.location.hash,search:window.location.search})
      :built;
    if(opts.onNavigate){opts.onNavigate(url,replace);return;}
    if(typeof window!=="undefined"){
      try{
        if(replace)window.history.replaceState(window.history.state,"",url);
        else window.history.pushState(window.history.state,"",url);
      }catch{/* sandboxed history */}
    }
  };

  function scheduleTick(){
    clearTick();
    if(disposed||!autoPoll)return;
    const s=getState();
    const delay=s.logStatus==="offline"?(s.nextRetryInMs??computeDagBackoffMs(Math.max(1,s.reconnectAttempt),random())):pollMs;
    tickTimer=setTimeout(()=>{tickTimer=null;void tick();},Math.max(10,delay));
    unrefTimer(tickTimer);
  }

  async function tick():Promise<void>{
    if(disposed||tickRunning)return;
    tickRunning=true;
    try{await Promise.all([refreshRun({silent:true}),pullLogs(),refreshTaskSilently()]);}
    finally{tickRunning=false;scheduleTick();}
  }

  async function loadEnvironment(environmentId:string):Promise<void>{
    const life=lifecycle;
    try{
      const detail=await client.dagEnvironment(project,environmentId,{signal:abortCtl.signal});
      if(!alive(life))return;
      dispatch({type:"env/loaded",environmentId,detail,error:null});
    }catch(e){
      if(!alive(life)||abortCtl.signal.aborted)return;
      dispatch({type:"env/loaded",environmentId,detail:null,error:dagErrMsg(e)});
    }
  }

  async function fetchTaskWithId(runId:string,taskId:string,attempt:number|null,requestId:number):Promise<boolean>{
    try{
      const detail=await client.dagTaskDetail(project,runId,taskId,{attempt,after:0,limit:50,signal:abortCtl.signal});
      if(disposed)return false;
      dispatch({type:"task/loaded",requestId,detail,at:now()});
      return getState().taskDetail===detail||getState().taskRequestId===requestId;
    }catch(e){
      if(disposed||abortCtl.signal.aborted||(e instanceof Error&&e.name==="AbortError"))return false;
      if(getState().taskRequestId!==requestId)return false;
      dispatch({type:"task/error",requestId,message:dagErrMsg(e)});
      return false;
    }
  }

  async function refreshTaskSilently():Promise<void>{
    const s=getState();
    if(!s.runId||!s.selectedTaskId||s.busyAction)return;
    const runId=s.runId,taskId=s.selectedTaskId,attempt=s.taskAttempt;
    try{
      const detail=await client.dagTaskDetail(project,runId,taskId,{attempt,after:0,limit:50,signal:abortCtl.signal});
      if(disposed)return;
      dispatch({type:"task/polled",runId,taskId,attempt,detail,at:now()});
    }catch{/* run/log channels report offline banner; silent task poll keeps last known detail */}
  }

  async function pullLogs(logOpts?:{force?:boolean}):Promise<void>{
    if(disposed)return;
    if(logInFlight)return logInFlight;
    const s0=getState(),rid=s0.runId;
    if(!rid)return;
    if(s0.logStatus==="paused"&&!logOpts?.force)return;
    if(s0.logStatus==="error"&&!logOpts?.force)return;
    const logEp=s0.logEpoch,life=lifecycle;
    const scopeTask=s0.logScope==="task"?s0.selectedTaskId:null;
    const scopeAttempt=s0.logScope==="task"?s0.taskAttempt:null;
    const valid=()=>alive(life)&&getState().logEpoch===logEp&&getState().runId===rid;
    logInFlight=(async()=>{
      try{
        let pages=0;
        while(pages<10&&valid()){
          const cur=getState();
          const cursor=cur.logCursor;
          const page=await client.dagRunLogs(project,rid,{after:cursor,limit:cur.logPageSize,
            taskId:scopeTask,attempt:scopeAttempt,signal:abortCtl.signal});
          if(!valid())return;
          dispatch({type:"log/page",logEpoch:logEp,runId:rid,requestCursor:cursor,page,at:now()});
          pages++;
          const after=getState();
          if(!after.logHasMore||after.logCursor<=cursor)break;
        }
      }catch(e){
        if(!valid()||abortCtl.signal.aborted||(e instanceof Error&&e.name==="AbortError"))return;
        if(isDagOfflineError(e)){
          const attempt=getState().reconnectAttempt+1;
          const retryInMs=computeDagBackoffMs(attempt,random());
          dispatch({type:"log/offline",attempt,retryInMs,message:dagErrMsg(e),at:now()});
        }else{
          dispatch({type:"log/error",message:dagErrMsg(e)});
        }
      }
    })().finally(()=>{logInFlight=null;});
    return logInFlight;
  }

  async function refreshRun(runOpts?:{silent?:boolean}):Promise<boolean>{
    if(disposed)return false;
    if(runInFlight)return runInFlight;
    const target=getState().runId.trim();
    if(!target)return false;
    const life=lifecycle;
    runInFlight=(async()=>{
      try{
        const r=await client.dagRun(project,target,{signal:abortCtl.signal});
        if(!alive(life))return false;
        dispatch({type:"run/refresh",run:r,at:now()});
        return true;
      }catch(e){
        if(!alive(life)||abortCtl.signal.aborted||(e instanceof Error&&e.name==="AbortError"))return false;
        if(runOpts?.silent)dispatch({type:"run/refreshError",message:dagErrMsg(e)});
        return false;
      }
    })().finally(()=>{runInFlight=null;});
    return runInFlight;
  }

  async function loadChat():Promise<void>{
    const s=getState();
    if(!s.planId&&!s.runId)return;
    const sessionId=s.chatSessionId,life=lifecycle;
    dispatch({type:"chat/loading",sessionId});
    try{
      const chat=await client.dagChatView(project,sessionId,{signal:abortCtl.signal});
      if(!alive(life))return;
      dispatch({type:"chat/loaded",sessionId,chat});
    }catch(e){
      if(!alive(life)||abortCtl.signal.aborted||(e instanceof Error&&e.name==="AbortError"))return;
      dispatch({type:"chat/error",sessionId,message:dagErrMsg(e)});
    }
  }

  interface LoadRunContext{
    seq:number;life:number;taskId?:string|null;attempt:number|null;
    planId?:string;planDetail?:DagPlanDetail|null;runs?:DagRunView[];runsNext?:string|null;
    syncUrl:boolean;replaceUrl:boolean;preserveTask?:boolean;
  }

  async function loadSelectedRun(runIdArg:string,ctx:LoadRunContext):Promise<boolean>{
    const runId=runIdArg.trim();
    if(!runId)return false;
    const provisionalTask=ctx.taskId===undefined?null:ctx.taskId;
    const tReqInit=++taskSeq;
    dispatch({type:"run/start",epoch:ctx.seq,runId,taskId:provisionalTask,attempt:ctx.attempt,taskRequestId:tReqInit});
    let run:DagRunView;
    try{run=await client.dagRun(project,runId,{signal:abortCtl.signal});}
    catch(e){
      if(!aliveEpoch(ctx.seq,ctx.life))return false;
      dispatch({type:"run/error",epoch:ctx.seq,runId,message:dagErrMsg(e)});
      if(ctx.syncUrl)syncUrl(ctx.replaceUrl);
      scheduleTick();
      return false;
    }
    if(!aliveEpoch(ctx.seq,ctx.life))return false;

    const effPlanId=(ctx.planId&&ctx.planId.trim())||run.plan_revision_id||getState().planId||run.plan_digest||"";
    let pd=ctx.planDetail!==undefined?ctx.planDetail:(getState().planDetail?.plan_id===effPlanId?getState().planDetail:null);
    let runsList=ctx.runs;
    let runsNext=ctx.runsNext;
    const needPlan=!pd||pd.plan_id!==effPlanId;
    const needRuns=!runsList;
    const [pdLoaded,runsLoaded]=await Promise.all([
      needPlan&&effPlanId?client.dagPlan(project,effPlanId,{signal:abortCtl.signal}).catch(()=>null):Promise.resolve(pd??null),
      needRuns&&effPlanId?client.dagPlanRuns(project,effPlanId,{limit:50,signal:abortCtl.signal}).catch(()=>null):Promise.resolve(null),
    ]);
    if(!aliveEpoch(ctx.seq,ctx.life))return false;
    if(pdLoaded)pd=pdLoaded;
    if(runsLoaded){runsList=sortPlanRunsDesc(runsLoaded.items);runsNext=runsLoaded.next;}
    else if(runsList&&runsNext===undefined)runsNext=getState().runsNext;

    let selTaskId:string|null;
    if(ctx.preserveTask&&ctx.taskId===undefined&&getState().selectedTaskId&&run.tasks.some(t=>t.task_id===getState().selectedTaskId))
      selTaskId=getState().selectedTaskId;
    else if(ctx.taskId!==undefined)selTaskId=ctx.taskId;
    else selTaskId=run.tasks[0]?.task_id??null;
    const attempt=ctx.attempt??null;
    const tReq=++taskSeq;

    dispatch({type:"run/loaded",epoch:ctx.seq,run,planId:effPlanId,planDetail:pd,
      ...(runsList?{runs:runsList,runsNext:runsNext??null}:{}),
      taskId:selTaskId,attempt,at:now(),taskRequestId:tReq});
    if(!aliveEpoch(ctx.seq,ctx.life))return false;

    const envId=getState().environmentId;
    if(envId&&envId!==lastEnvRequested){
      lastEnvRequested=envId;
      void loadEnvironment(envId);
    }

    if(ctx.syncUrl)syncUrl(ctx.replaceUrl);else persistSession();
    scheduleTick();
    const jobs:Promise<unknown>[]=[pullLogs({force:true}),loadChat()];
    if(selTaskId)jobs.push(fetchTaskWithId(run.id,selTaskId,attempt,tReq));
    await Promise.all(jobs);
    scheduleTick();
    return true;
  }

  let lastEnvRequested:string|null=null;

  async function selectPlan(planIdRaw:string,planOpts?:{
    autoSelectRun?:boolean;runId?:string|null;taskId?:string|null;attempt?:number|null;
    syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean;
  }):Promise<boolean>{
    const raw=planIdRaw.trim();
    const seq=++planSeq,life=lifecycle;
    ++taskSeq;
    if(!raw){
      dispatch({type:"plan/clear"});
      if(planOpts?.syncUrl!==false)syncUrl(!!planOpts?.replaceUrl);
      scheduleTick();
      return true;
    }
    dispatch({type:"plan/start",epoch:seq,planId:raw,taskRequestId:taskSeq});
    let detail:DagPlanDetail|null=null,planErr:string|null=null,runsKey=raw;
    try{
      detail=await client.dagPlan(project,raw,{signal:abortCtl.signal});
    }catch(e){
      if(!aliveEpoch(seq,life))return false;
      const known=statePlans().find(p=>p.plan_digest===raw)?.plan_id;
      if(known&&known!==raw){
        try{detail=await client.dagPlan(project,known,{signal:abortCtl.signal});}
        catch(e2){planErr=dagErrMsg(e2);}
      }else{
        planErr=dagErrMsg(e);
        // planId may be a 64-hex plan_digest not in first plan page: /plans/{key}/runs accepts plan_digest too.
        if(hex64(raw)){
          try{
            const rr=await client.dagPlanRuns(project,raw,{limit:5,signal:abortCtl.signal});
            const revId=rr.items[0]?.plan_revision_id;
            if(revId){detail=await client.dagPlan(project,revId,{signal:abortCtl.signal});planErr=null;}
          }catch{/* keep original planErr */}
        }
      }
    }
    if(detail)runsKey=detail.plan_id;
    if(!aliveEpoch(seq,life))return false;
    dispatch({type:"plan/detail",epoch:seq,detail,error:detail?null:planErr});
    if(detail?.environment.environmentId){
      lastEnvRequested=detail.environment.environmentId;
      void loadEnvironment(detail.environment.environmentId);
    }

    dispatch({type:"runs/loading",loading:true});
    let items:DagRunView[]=[],nextRuns:string|null=null,runsError:string|null=null;
    try{
      const rr=await client.dagPlanRuns(project,runsKey,{limit:50,signal:abortCtl.signal});
      items=sortPlanRunsDesc(rr.items);nextRuns=rr.next;
    }catch(e){runsError=dagErrMsg(e);}
    if(!aliveEpoch(seq,life))return false;
    dispatch({type:"plan/runs",epoch:seq,runs:items,next:nextRuns,error:runsError});

    const syncU=planOpts?.syncUrl!==false&&!planOpts?.fromUrl;
    const repU=!!planOpts?.replaceUrl;
    if(typeof planOpts?.runId==="string"&&planOpts.runId.trim()){
      return loadSelectedRun(planOpts.runId,{seq,life,taskId:planOpts.taskId,attempt:planOpts.attempt??null,
        planId:detail?.plan_id??runsKey,planDetail:detail,runs:items,runsNext:nextRuns,syncUrl:syncU,replaceUrl:repU});
    }
    if(planOpts?.autoSelectRun!==false&&items.length>0){
      return loadSelectedRun(items[0]!.id,{seq,life,taskId:planOpts?.taskId,attempt:planOpts?.attempt??null,
        planId:detail?.plan_id??runsKey,planDetail:detail,runs:items,runsNext:nextRuns,syncUrl:syncU,replaceUrl:true});
    }
    if(syncU)syncUrl(repU);else persistSession();
    scheduleTick();
    await loadChat();
    return detail!==null;
  }

  function statePlans():DagPlanSummary[]{return getState().plans;}

  async function selectRun(runIdRaw:string,runOpts?:{
    planId?:string;taskId?:string|null;attempt?:number|null;syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean;preserveTask?:boolean;
  }):Promise<boolean>{
    const runId=runIdRaw.trim();
    const seq=++planSeq,life=lifecycle;
    if(!runId){
      dispatch({type:"plan/clear"});
      if(runOpts?.syncUrl!==false)syncUrl(!!runOpts?.replaceUrl);
      return true;
    }
    const seqTask=++taskSeq;
    dispatch({type:"plan/start",epoch:seq,planId:runOpts?.planId??"",taskRequestId:seqTask});
    return loadSelectedRun(runId,{seq,life,taskId:runOpts?.taskId,attempt:runOpts?.attempt??null,
      planId:runOpts?.planId,syncUrl:runOpts?.syncUrl!==false&&!runOpts?.fromUrl,
      replaceUrl:!!runOpts?.replaceUrl,preserveTask:runOpts?.preserveTask});
  }

  async function selectTask(taskIdRaw:string,attempt:number|null=null,taskOpts?:{syncUrl?:boolean;replaceUrl?:boolean;fromUrl?:boolean}):Promise<boolean>{
    const tid=taskIdRaw.trim(),s=getState();
    const requestId=++taskSeq;
    if(!tid){
      dispatch({type:"task/loading",requestId,taskId:null,attempt:null});
      if(taskOpts?.syncUrl!==false&&!taskOpts?.fromUrl)syncUrl(!!taskOpts?.replaceUrl);
      else persistSession();
      void loadChat();
      return true;
    }
    if(!s.runId){
      const pn=(s.planDetail?.graph?.nodes??[]).find(n=>n.id===tid);
      if(pn){
        dispatch({type:"task/loading",requestId,taskId:null,attempt:null});
        dispatch({type:"planNode/select",nodeId:tid});
        const model=buildDagModel({planGraph:s.planDetail?.graph??null,run:null});
        const node=model.nodes.find(n=>n.id===tid);
        if(node){
          const key="stage-"+node.stageIndex;
          if(!s.activeStageKeys.includes(key))dispatch({type:"stage/keys",keys:[...s.activeStageKeys,key]});
        }
        return true;
      }
      dispatch({type:"task/loading",requestId,taskId:tid,attempt});
      dispatch({type:"task/error",requestId,message:`当前未选择运行（runId），无法加载任务 ${tid} 的执行详情`});
      return false;
    }
    dispatch({type:"task/loading",requestId,taskId:tid,attempt});
    if(taskOpts?.syncUrl!==false&&!taskOpts?.fromUrl)syncUrl(!!taskOpts?.replaceUrl);
    else persistSession();
    scheduleTick();
    const jobs:Promise<unknown>[]=[fetchTaskWithId(s.runId,tid,attempt,requestId),loadChat()];
    if(s.logScope==="task"){
      dispatch({type:"log/scope",scope:"task"});
      jobs.push(pullLogs({force:true}));
    }
    await Promise.all(jobs);
    scheduleTick();
    return getState().taskError===null;
  }

  function selectPlanNode(nodeId:string|null){
    if(!nodeId){++taskSeq;dispatch({type:"planNode/select",nodeId:null});return;}
    void selectTask(nodeId,null);
  }

  async function applyDeepLink(dl:ExecutionDeepLink,urlOpts?:{fromUrl?:boolean}):Promise<boolean>{
    if(dl.projectId&&dl.projectId!==project){
      dispatch({type:"notice/set",message:`深链项目 ${dl.projectId} 与当前项目 ${project} 不一致，已拒绝跨项目加载`});
      return false;
    }
    const s=getState(),fromUrl=urlOpts?.fromUrl===true;
    if(dl.runId){
      if(fromUrl&&s.runId===dl.runId&&(!dl.planId||s.planId===dl.planId)){
        const expectedTask=dl.taskId;
        if(s.selectedTaskId===expectedTask&&(dl.attempt??null)===s.taskAttempt)return true;
      }
      return selectRun(dl.runId,{planId:dl.planId??undefined,taskId:dl.taskId,attempt:dl.attempt,
        fromUrl,replaceUrl:false,syncUrl:!fromUrl});
    }
    if(dl.planId){
      if(fromUrl&&s.planId===dl.planId&&!s.runId&&!dl.taskId&&s.taskAttempt===null)return true;
      return selectPlan(dl.planId,{autoSelectRun:false,runId:null,taskId:undefined,attempt:dl.attempt,
        fromUrl,replaceUrl:false,syncUrl:!fromUrl});
    }
    if(fromUrl){
      // Back navigation to bare plans URL clears current selection without pushing new history.
      ++planSeq;++taskSeq;
      dispatch({type:"plan/clear"});
      return true;
    }
    return false;
  }

  async function start(startOpts?:{deepLink?:ExecutionDeepLink;storageFallback?:boolean}):Promise<void>{
    disposed=false;
    lifecycle+=1;
    const life=lifecycle;
    abortCtl=new AbortController();
    clearTick();
    attachWindowListeners();
    dispatch({type:"init/start"});
    try{
      try{
        const pl=await client.dagPlans(project,{limit:50,signal:abortCtl.signal});
        if(!alive(life))return;
        dispatch({type:"plans/loaded",items:pl.items,next:pl.next});
      }catch(e){
        if(!alive(life))return;
        dispatch({type:"plans/error",message:dagErrMsg(e)});
      }
      if(!alive(life))return;
      let dl:ExecutionDeepLink=startOpts?.deepLink??
        (typeof window!=="undefined"?parseExecutionDeepLink({hash:window.location.hash,search:window.location.search}):
          {projectId:null,planId:null,runId:null,taskId:null,attempt:null});
      if(dl.projectId&&dl.projectId!==project){
        dispatch({type:"notice/set",message:`深链项目 ${dl.projectId} 与当前项目 ${project} 不一致，已忽略跨项目参数`});
        dl={projectId:project,planId:null,runId:null,taskId:null,attempt:null};
      }
      const hasExplicit=!!(dl.planId||dl.runId);
      if(!hasExplicit&&startOpts?.storageFallback!==false){
        const saved=readSaved();
        if(saved&&(saved.planId||saved.runId))dl={...dl,planId:dl.planId??saved.planId,runId:dl.runId??saved.runId,
          taskId:dl.taskId??saved.taskId,attempt:dl.attempt??saved.attempt};
      }
      if(dl.runId){
        await selectRun(dl.runId,{planId:dl.planId??undefined,taskId:dl.taskId,attempt:dl.attempt,replaceUrl:true});
      }else if(dl.planId){
        await selectPlan(dl.planId,{autoSelectRun:false,runId:null,attempt:dl.attempt,replaceUrl:true});
      }else if(getState().plans.length){
        await selectPlan(getState().plans[0]!.plan_id,{autoSelectRun:true,replaceUrl:true});
      }else{
        dispatch({type:"notice/set",message:"本项目尚未发现固定计划；可在上方输入 planId 或 runId 深链加载，或使用下方 05C 面板实例化并派发计划。"});
      }
    }finally{
      if(alive(life)){dispatch({type:"init/done"});scheduleTick();}
    }
  }

  function handleOnline(){
    if(disposed)return;
    if(getState().logStatus==="offline")void retryNow();
  }
  function handleOffline(){
    if(disposed)return;
    const s=getState();
    if(s.runId&&s.logStatus!=="offline"&&s.logStatus!=="paused"){
      const retryInMs=computeDagBackoffMs(1,0);
      dispatch({type:"log/offline",attempt:Math.max(1,s.reconnectAttempt),retryInMs,
        message:"浏览器报告网络离线（navigator.onLine=false）；显示最后已同步数据与游标",at:now()});
      scheduleTick();
    }
  }
  function attachWindowListeners(){
    if(listenersAttached||typeof window==="undefined")return;
    window.addEventListener("online",handleOnline);
    window.addEventListener("offline",handleOffline);
    listenersAttached=true;
  }
  function detachWindowListeners(){
    if(!listenersAttached||typeof window==="undefined")return;
    window.removeEventListener("online",handleOnline);
    window.removeEventListener("offline",handleOffline);
    listenersAttached=false;
  }

  function clearSelection(syncU=true){
    ++planSeq;++taskSeq;
    dispatch({type:"plan/clear"});
    if(syncU)syncUrl(false);
    scheduleTick();
  }

  async function runLifecycleAction(action:"pause"|"resume"|"cancel"|"retry"):Promise<boolean>{
    const s=getState(),run=s.run;
    if(s.busyAction)return false;
    const gate=dagActionGate(run,action);
    if(!gate.ok){dispatch({type:"action/end",error:gate.reason,notice:null});return false;}
    if(!run)return false;
    dispatch({type:"action/start",action});
    try{
      const r=await client.dagRunAction(project,run.id,{action,expected_generation:run.generation,background:true},
        {signal:abortCtl.signal});
      dispatch({type:"run/refresh",run:r,at:now()});
      await refreshRun({silent:true});
      await pullLogs();
      const labels:Record<string,string>={pause:"暂停",resume:"恢复",cancel:"取消",retry:"重试"};
      dispatch({type:"action/end",error:null,
        notice:`${labels[action]}指令已由 06A /actions 受理（state=${r.state}，generation=${r.generation}）；training_authorized=false`});
      return true;
    }catch(e){
      if(e instanceof StudioHttpError&&e.status===409){
        await refreshRun({silent:true});
        dispatch({type:"action/end",error:`状态冲突（HTTP 409，expected_generation=${run.generation} 或状态已变）：${dagErrMsg(e)}；已重新同步服务端最新状态`,notice:null});
        return false;
      }
      await refreshRun({silent:true});
      dispatch({type:"action/end",error:dagErrMsg(e),notice:null});
      return false;
    }
  }

  async function retryTask(taskIdArg?:string):Promise<boolean>{
    const s=getState(),run=s.run,taskId=(taskIdArg??s.selectedTaskId??"").trim();
    if(s.busyAction)return false;
    if(!run||!taskId){dispatch({type:"action/end",error:"请先选择运行与要重试的任务",notice:null});return false;}
    dispatch({type:"action/start",action:"retry-task"});
    try{
      const r=await client.dagRunAction(project,run.id,{action:"retry",task_id:taskId,expected_generation:run.generation,background:true},
        {signal:abortCtl.signal});
      dispatch({type:"run/refresh",run:r,at:now()});
      await refreshRun({silent:true});
      await pullLogs();
      dispatch({type:"action/end",error:null,notice:`任务 ${taskId} 重试已由服务端裁决受理（state=${r.state}）`});
      return true;
    }catch(e){
      await refreshRun({silent:true});
      dispatch({type:"action/end",error:dagErrMsg(e),notice:null});
      return false;
    }
  }

  async function humanDecision(taskId:string):Promise<boolean>{
    const s=getState(),run=s.run;
    if(s.busyAction)return false;
    if(!run||!taskId){dispatch({type:"action/end",error:"请先选择运行与人工任务",notice:null});return false;}
    let decision:unknown;
    try{decision=JSON.parse(s.decisionText);}catch{dispatch({type:"action/end",error:"人工裁决 decision 不是合法 JSON",notice:null});return false;}
    dispatch({type:"action/start",action:"human_decision"});
    try{
      const r=await client.dagRunAction(project,run.id,
        {action:"human_decision",task_id:taskId,decision,expected_generation:run.generation,background:true},
        {signal:abortCtl.signal});
      dispatch({type:"run/refresh",run:r,at:now()});
      await refreshRun({silent:true});
      await pullLogs();
      dispatch({type:"action/end",error:null,notice:`人工裁决已提交（task=${taskId}，state=${r.state}）；未授予训练权限`});
      return true;
    }catch(e){
      await refreshRun({silent:true});
      dispatch({type:"action/end",error:dagErrMsg(e),notice:null});
      return false;
    }
  }

  async function writeClipboardText(content:string):Promise<boolean>{
    try{
      const clip=opts.clipboard!==undefined?opts.clipboard:
        (typeof navigator!=="undefined"&&navigator.clipboard?{writeText:(t:string)=>navigator.clipboard.writeText(t)}:null);
      if(clip){await clip.writeText(content);return true;}
    }catch{/* fall through to DOM execCommand */}
    if(typeof document!=="undefined"){
      try{
        const ta=document.createElement("textarea");
        ta.value=content;ta.setAttribute("readonly","");
        ta.style.position="fixed";ta.style.left="-9999px";
        document.body.appendChild(ta);ta.select();
        const ok=document.execCommand("copy");
        document.body.removeChild(ta);
        return ok;
      }catch{return false;}
    }
    return false;
  }

  async function copy(kind:DagCopyKind):Promise<string|null>{
    const s=getState();
    let label="",content="";
    if(kind==="deepLink"){
      label="深链";
      const rel=currentDeepLinkUrl();
      const origin=opts.origin??(typeof window!=="undefined"?window.location.origin:"");
      content=origin&&rel.startsWith("/")?origin.replace(/\/$/,"")+rel:rel;
    }else if(kind==="runId"){
      if(!s.runId){dispatch({type:"notice/set",message:"尚未选择运行，无法复制 runId"});return null;}
      label="运行 ID";content=s.runId;
    }else if(kind==="task"){
      if(!s.selectedTaskId){dispatch({type:"notice/set",message:"尚未选择任务，无法复制任务详情"});return null;}
      label="任务详情 JSON";
      const td=s.taskDetail&&s.taskDetail.task_id===s.selectedTaskId?s.taskDetail:null;
      const sum=s.run?.tasks.find(t=>t.task_id===s.selectedTaskId)??null;
      const mn=buildDagModel({planGraph:s.planDetail?.graph??null,run:s.run}).nodes.find(n=>n.id===s.selectedTaskId)??null;
      content=JSON.stringify(redactSecrets(td??{
        task_id:s.selectedTaskId,status:sum?.status,attempt:sum?.attempt,
        upstream:sum?.dependencies,downstream:sum?.dependents,outputs:sum?.outputs,parameters:mn?.parameters??null,
      }),null,2);
    }else if(kind==="logs"){
      if(!s.logs.length){dispatch({type:"notice/set",message:"当前日志缓冲为空，无可复制日志"});return null;}
      label="脱敏日志";
      content=s.logs.map(l=>`#${l.sequence} [${l.kind}]${l.task_id?` task=${l.task_id}`:""} ${redactLogText(JSON.stringify(l.detail))}`).join("\n");
    }else{
      if(!s.planDetail){dispatch({type:"notice/set",message:"尚未加载计划详情，无法复制配置"});return null;}
      label="计划参数与绑定 JSON";
      content=JSON.stringify(redactSecrets({plan_id:s.planDetail.plan_id,plan_digest:s.planDetail.plan_digest,
        parameters:s.planDetail.plan.parameters??null,overrides:s.planDetail.plan.overrides??null,
        bindings:s.planDetail.plan.bindings??null}),null,2);
    }
    const ok=await writeClipboardText(content);
    dispatch({type:"copy/set",label,content,clipboardOk:ok});
    dispatch({type:"notice/set",message:ok?`已复制${label}到剪贴板`:`已生成${label}（剪贴板权限受限，可在下方文本框全选复制）`});
    return content;
  }

  async function refreshAll():Promise<void>{
    dispatch({type:"notice/set",message:null});
    try{
      const pl=await client.dagPlans(project,{limit:50,signal:abortCtl.signal});
      dispatch({type:"plans/loaded",items:pl.items,next:pl.next});
    }catch(e){dispatch({type:"plans/error",message:dagErrMsg(e)});}
    const s=getState();
    if(s.planId){
      try{
        const detail=await client.dagPlan(project,s.planId,{signal:abortCtl.signal});
        dispatch({type:"plan/detail",epoch:getState().epoch,detail,error:null});
      }catch{/* keep existing planDetail */}
    }
    await refreshRunsList();
    await Promise.all([refreshRun({silent:true}),refreshTaskSilently(),pullLogs({force:true}),loadChat()]);
    scheduleTick();
  }

  async function refreshRunsList():Promise<void>{
    const planKey=getState().planId.trim();
    if(!planKey)return;
    dispatch({type:"runs/loading",loading:true});
    try{
      const rr=await client.dagPlanRuns(project,planKey,{limit:50,signal:abortCtl.signal});
      dispatch({type:"plan/runs",epoch:getState().epoch,runs:sortPlanRunsDesc(rr.items),next:rr.next});
    }catch(e){dispatch({type:"plan/runs",epoch:getState().epoch,runs:getState().runs,next:getState().runsNext,error:dagErrMsg(e)});}
  }

  async function loadMorePlans():Promise<void>{
    const cur=getState().plansNext;
    if(!cur||getState().plansLoading)return;
    dispatch({type:"plans/loading",append:true});
    try{
      const pl=await client.dagPlans(project,{limit:50,cursor:cur,signal:abortCtl.signal});
      dispatch({type:"plans/loaded",items:pl.items,next:pl.next,append:true});
    }catch(e){dispatch({type:"plans/error",message:dagErrMsg(e)});}
  }

  async function loadMoreRuns():Promise<void>{
    const s=getState(),cur=s.runsNext;
    if(!cur||!s.planId||s.runsLoading)return;
    dispatch({type:"runs/loading",loading:true});
    try{
      const rr=await client.dagPlanRuns(project,s.planId,{limit:50,cursor:cur,signal:abortCtl.signal});
      dispatch({type:"plan/runs",epoch:s.epoch,runs:sortPlanRunsDesc(rr.items),next:rr.next,append:true});
    }catch(e){dispatch({type:"plan/runs",epoch:s.epoch,runs:s.runs,next:s.runsNext,error:dagErrMsg(e)});}
  }

  async function sendDiagnostic(text:string,signal?:AbortSignal):Promise<DeMessage[]>{
    const s=getState();
    if(!s.planId&&!s.runId)throw Error("请先选择计划或运行后再发送诊断消息");
    const beforeIds=new Set((s.chat?.messages??[]).map(m=>m.id));
    const pd=s.planDetail;
    const refs:Record<string,unknown>[]=[];
    if(pd&&/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(pd.plan_id)&&pd.revision>=1&&hex64(pd.plan_digest)){
      refs.push({project_id:project,kind:"plan",id:pd.plan_id,revision:pd.revision,digest:pd.plan_digest});
    }
    try{
      const view=await client.dagChatSend(project,s.chatSessionId,
        {text:redactLogText(text),refs,request_key:makeKey()},{signal});
      dispatch({type:"chat/loaded",sessionId:s.chatSessionId,chat:view});
      const added=view.messages.filter(m=>!beforeIds.has(m.id));
      const batch=(added.length?added:view.messages.slice(-Math.min(2,view.messages.length))).map(m=>({id:m.id,role:m.role,text:m.text}));
      if(!batch.length)throw Error("服务端未返回诊断消息");
      return batch;
    }catch(e){
      if(!signal?.aborted)dispatch({type:"chat/error",sessionId:s.chatSessionId,message:dagErrMsg(e)});
      throw e;
    }
  }

  async function retryNow():Promise<void>{
    clearTick();
    const ls=getState().logStatus;
    if(ls==="paused"||ls==="error"||ls==="idle")dispatch({type:"log/resume"});
    await Promise.all([refreshRun({silent:true}),refreshTaskSilently(),pullLogs({force:true})]);
    scheduleTick();
  }

  function dispose():void{
    disposed=true;lifecycle+=1;planSeq+=1;taskSeq+=1;
    clearTick();detachWindowListeners();
    try{abortCtl.abort();}catch{/* ignore */}
  }

  const actions:DagExecutionController={
    start,dispose,applyDeepLink,pullLogs,refreshRun,
    refreshAll,refreshRunsList,loadMorePlans,loadMoreRuns,
    submitPlanInput:async()=>{
      const raw=getState().planIdInput.trim();
      if(!raw){dispatch({type:"notice/set",message:"请输入 planId（或 runId）后加载"});return false;}
      return selectPlan(raw,{autoSelectRun:true});
    },
    submitRunInput:async()=>{
      const raw=getState().runIdInput.trim();
      if(!raw){dispatch({type:"notice/set",message:"请输入 runId 后加载"});return false;}
      return selectRun(raw);
    },
    selectPlan,selectRun,selectTask,selectPlanNode,
    setAttempt:async attempt=>{
      const s=getState();
      if(!s.selectedTaskId){dispatch({type:"notice/set",message:"请先选择任务后再筛选尝试"});return;}
      await selectTask(s.selectedTaskId,attempt,{replaceUrl:false,syncUrl:true});
      if(getState().logScope==="task")await pullLogs({force:true});
    },
    setLogScope:scope=>{
      if(scope!==getState().logScope){dispatch({type:"log/scope",scope});void pullLogs({force:true}).then(scheduleTick);}
    },
    setLogPageSize:size=>{
      if(![5,10,20,50,100,200].includes(size))return;
      if(size!==getState().logPageSize){dispatch({type:"log/scope",scope:getState().logScope,pageSize:size});void pullLogs({force:true}).then(scheduleTick);}
    },
    pauseLogFollow:()=>{dispatch({type:"log/pause"});},
    resumeLogFollow:()=>{dispatch({type:"log/resume"});void pullLogs({force:true}).then(scheduleTick);},
    retryNow,
    resetLogs:async()=>{
      dispatch({type:"log/reset"});
      await pullLogs({force:true});
      scheduleTick();
    },
    runAction:runLifecycleAction,retryTask,humanDecision,
    loadChat,sendDiagnostic,copy,
    setViewMode:mode=>dispatch({type:"view/mode",mode}),
    setStageKeys:keys=>dispatch({type:"stage/keys",keys}),
    editPlanIdInput:value=>dispatch({type:"input/plan",value}),
    editRunIdInput:value=>dispatch({type:"input/run",value}),
    editDecisionText:value=>dispatch({type:"decision/text",value}),
    clearSelection:()=>clearSelection(true),
  };
  return actions;
}

// ----- Pure presentational view (no hooks: safe for SSR and direct tree inspection) -----

function dagPretty(value:unknown):string{
  try{return JSON.stringify(redactSecrets(value??null),null,2)??"null";}catch{return String(value);}
}
function dagCompact(value:unknown,max=600):string{
  const s=dagPretty(value).replace(/\n\s*/g," ");
  return s.length>max?s.slice(0,max)+"…（已截断，完整脱敏数据见任务 JSON）":s;
}
function dagStatusColor(st:string):string{
  if(st==="SUCCEEDED"||st==="COMPLETE"||st==="SKIPPED")return "blue";
  if(st==="FAILED"||st==="CANCELLED")return "red";
  if(st==="RUNNING")return "geekblue";
  if(st==="PAUSED"||st==="WAITING_EXTERNAL"||st==="RECOVERY_REQUIRED")return "orange";
  return "default";
}
function toDeTaskStatus(st:string):DeTask["status"]{
  if(st==="SUCCEEDED"||st==="SKIPPED")return "done";
  if(st==="RUNNING")return "running";
  if(st==="FAILED"||st==="CANCELLED"||st==="BLOCKED")return "failed";
  return "pending";
}

function DagCurveChart({series,testId,color}: {series:DagCurveSeries;testId:string;color:string}){
  const pts=series.points.filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y));
  if(!pts.length)return <div data-testid={testId}><Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无曲线点"/></div>;
  const W=360,H=176,L=48,R=14,T=14,B=30;
  const xs=pts.map(p=>p.x),ys=pts.map(p=>p.y);
  let minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  if(minX===maxX){minX-=1;maxX+=1;}
  if(minY===maxY){minY=minY-1;maxY=maxY+1;}else{const pad=(maxY-minY)*0.08;minY-=pad;maxY+=pad;}
  const px=(x:number)=>L+(x-minX)/(maxX-minX)*(W-L-R);
  const py=(y:number)=>T+(maxY-y)/(maxY-minY)*(H-T-B);
  const poly=pts.map(p=>`${px(p.x).toFixed(1)},${py(p.y).toFixed(1)}`).join(" ");
  const fmtTick=(v:number)=>Math.abs(v)<10?Number(v.toFixed(3)).toString():Number(v.toFixed(1)).toString();
  return <div data-testid={testId} style={{border:"1px solid #e5ecec",borderRadius:8,padding:8,minWidth:0}}>
    <Space wrap size={4} style={{marginBottom:4}}>
      <Typography.Text strong>{series.label}</Typography.Text>
      <Tag>{pts.length} 点</Tag>
      <Typography.Text type="secondary">min={fmtTick(Math.min(...ys))} max={fmtTick(Math.max(...ys))}</Typography.Text>
    </Space>
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`曲线 ${series.label}`} data-testid={testId+"-svg"}
      style={{width:"100%",maxWidth:"100%",height:"auto",display:"block"}}>
      <line x1={L} y1={T} x2={L} y2={H-B} stroke="#98a6a8" strokeWidth={1}/>
      <line x1={L} y1={H-B} x2={W-R} y2={H-B} stroke="#98a6a8" strokeWidth={1}/>
      <line x1={L} y1={py((minY+maxY)/2)} x2={W-R} y2={py((minY+maxY)/2)} stroke="#eef2f3" strokeDasharray="3 3"/>
      <text x={4} y={py(maxY)+4} fontSize={10} fill="#4e5d60">{fmtTick(maxY)}</text>
      <text x={4} y={py(minY)+4} fontSize={10} fill="#4e5d60">{fmtTick(minY)}</text>
      <text x={L} y={H-8} fontSize={10} fill="#4e5d60">{fmtTick(minX)}</text>
      <text x={W-R-34} y={H-8} fontSize={10} fill="#4e5d60">{fmtTick(maxX)}</text>
      <polyline points={poly} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round"/>
      {pts.slice(0,120).map((p,i)=><circle key={i} cx={px(p.x)} cy={py(p.y)} r={3} fill={color}>
        <title>{`${series.label}: x=${p.x}, y=${p.y}${p.label?" ("+p.label+")":""}`}</title>
      </circle>)}
    </svg>
  </div>;
}

const DAG_06B_CSS=`
.dag-06b-scope{min-width:0;max-width:100%;width:100%}
.dag-06b-scope .ant-space{max-width:100%}
.dag-06b-scope .ant-space-item{min-width:0;max-width:100%}
.dag-06b-scope .ant-tag{white-space:normal;height:auto;overflow-wrap:anywhere;line-height:1.5}
.dag-06b-scope code{overflow-wrap:anywhere;word-break:break-word}
.dag-06b-scope .ant-descriptions-item-content{overflow-wrap:anywhere;word-break:break-word;min-width:0}
`;

export function DagExecutionView({state,actions,disabled=false,generationClient}:{
  state:DagWorkbenchState;actions:DagExecutionActions;disabled?:boolean;
  generationClient?:GenerationReturnClient;
}){
  const run=state.run;
  const model=buildDagModel({planGraph:state.planDetail?.graph??null,run});
  const curves=buildDagCurves({run,taskDetail:state.taskDetail,logs:state.logs});
  const locked=disabled||state.busyAction!==null;
  const hasTaskDetail=!!state.taskDetail&&state.taskDetail.task_id===state.selectedTaskId&&state.taskDetail.run_id===state.runId;
  const td=hasTaskDetail?state.taskDetail:null;
  const selSummary=state.run?.tasks.find(t=>t.task_id===state.selectedTaskId)??null;
  const selModel=model.nodes.find(n=>n.id===state.selectedTaskId)??null;
  const planNodeOnly=!state.runId&&state.selectedPlanNodeId?model.nodes.find(n=>n.id===state.selectedPlanNodeId)??null:null;
  const upIds=td?td.upstream:selModel?selModel.upstream:planNodeOnly?planNodeOnly.upstream:[];
  const downIds=td?td.downstream:selModel?selModel.downstream:planNodeOnly?planNodeOnly.downstream:[];
  const paramsVal=td?td.parameters:(selModel?.parameters??planNodeOnly?.parameters??null);
  const inputsVal=td?td.input_refs:(selModel?.input_refs??planNodeOnly?.input_refs??null);
  const boundVal=td?td.bound_inputs:(selModel?.bound_inputs??planNodeOnly?.bound_inputs??null);
  const outputsVal=td?td.output:(selModel?.outputs??null);

  const attemptsMap=new Map<number,DagTaskAttempt>();
  for(const a of td?.attempts??[])attemptsMap.set(a.attempt,a);
  for(const a of selSummary?.attempts??[])attemptsMap.set(a.attempt,a);
  const attempts=[...attemptsMap.values()].sort((a,b)=>b.attempt-a.attempt);
  const attemptOpts=[{value:"all",label:`全部尝试（当前 attempt=${td?.attempt??selSummary?.attempt??0}）`},
    ...attempts.map(a=>({value:String(a.attempt),label:`attempt ${a.attempt} · ${a.status}`}))];
  const attemptSelectVal=state.taskAttempt===null?"all":String(state.taskAttempt);

  const pauseGate=dagActionGate(run,"pause"),cancelGate=dagActionGate(run,"cancel");
  const resumeGate=dagActionGate(run,"resume"),retryGate=dagActionGate(run,"retry");

  const deTasks:DeTask[]=model.nodes.map(n=>({
    id:n.id,label:n.label===n.id?n.id:n.label,status:toDeTaskStatus(n.status),dependsOn:n.upstream,
  }));
  const planOptions=state.plans.map(p=>({value:p.plan_id,label:`${p.plan_id} · rev${p.revision} · ${p.state}${p.task_type?" · "+p.task_type:""}`}));
  if(state.planId&&!planOptions.some(o=>o.value===state.planId))planOptions.unshift({value:state.planId,label:state.planId});
  const runOptions=state.runs.map(r=>({value:r.id,
    label:`${r.id.slice(0,12)}… · ${r.state}${runCreatedAtLabel(r)?" · "+runCreatedAtLabel(r):""}`}));
  if(state.runId&&!runOptions.some(o=>o.value===state.runId))runOptions.unshift({value:state.runId,label:state.runId});

  const preEnv=state.planDetail?.environment.preflight??null;
  const curAttemptBrief=attempts.find(a=>a.attempt===(td?.attempt??selSummary?.attempt))??attempts[0]??null;
  const shownLogs=state.logs.slice(-300);
  const relatedHandoffs=td?td.handoffs:(state.selectedTaskId?state.run?.handoffs.filter(h=>h.task_id===state.selectedTaskId)??[]:[]);
  const generationExchangeHandoffs:Record<string,unknown>[]=state.runId&&state.selectedTaskId&&(td||selSummary)
    ?relatedHandoffs.map(h=>h as Record<string,unknown>).filter(h=>isGeminiExchangeHandoff(h)&&typeof h.handoff_id==="string"&&h.handoff_id.length>0)
    :[];

  const jsonBlock=(testId:string,value:unknown)=>(
    <pre data-testid={testId} className="result-json" style={{maxHeight:240,fontSize:12,margin:"4px 0"}}>{dagPretty(value)}</pre>
  );

  return <div className="dag-06b-scope" data-testid="dag-06b-scope" style={{width:"100%",minWidth:0}}>
    <style>{DAG_06B_CSS}</style>
    <Space direction="vertical" size="middle" style={{display:"flex",width:"100%",maxWidth:"100%",minWidth:0,marginBottom:16}} data-testid="dag-06b-root">
    <Card title="06B 执行计划与任务详情 · planId → DAG + task detail" data-testid="dag-06b-panel">
      <Alert type="info" showIcon message="数据源：06A /plans、/plans/{id}/runs、/runs/{id}、/tasks/{task}、/logs 与 /actions（含 generation CAS）"
        description="仅呈现服务端持久化读模型与用户显式操作：不自动训练、不分配 GPU、不触发环境探针（training_authorized=false，runnable=false，gpu_allocated=false）。列表按 created_at DESC、ID DESC（时间相同稳定 ID 倒序）；日志按 sequence 游标去重跟随，断流/离线保留最后更新时间与游标并指数退避重连，日志与参数均经服务端+浏览器双重脱敏。"/>

      <Row gutter={[12,12]} style={{marginTop:12}}>
        <Col xs={24} lg={12}>
          <div style={{marginBottom:4}}><Typography.Text strong>选择固定计划（plans 列表）</Typography.Text></div>
          <Space direction="vertical" style={{width:"100%",marginTop:8}} size={4}>
            <Select aria-label="选择计划 planId" virtual={false} showSearch optionFilterProp="label"
              style={{width:"100%",maxWidth:"100%"}} placeholder="选择已固定计划 planId"
              value={state.planId||undefined} options={planOptions} loading={state.plansLoading}
              onChange={v=>void actions.selectPlan(String(v),{autoSelectRun:true})}/>
            {state.plansNext&&<Button size="small" style={{alignSelf:"flex-start"}} disabled={state.plansLoading} onClick={()=>void actions.loadMorePlans()}>更多计划</Button>}
          </Space>
        </Col>
        <Col xs={24} lg={12}>
          <div style={{marginBottom:4}}><Typography.Text strong>选择运行（按创建时间与 ID 倒序）</Typography.Text></div>
          <Select aria-label="选择运行 runId" virtual={false} showSearch optionFilterProp="label"
            style={{width:"100%",maxWidth:"100%"}} placeholder="选择当前计划的 06A 运行（created_at ↓ / ID ↓）"
            value={state.runId||undefined} options={runOptions} loading={state.runsLoading}
            onChange={v=>void actions.selectRun(String(v),{planId:state.planId||undefined})}/>
        </Col>
        <Col xs={24} md={12}>
          <Input aria-label="planId 输入" placeholder="输入 planId 或 plan_digest 加载深链"
            value={state.planIdInput} onChange={e=>actions.editPlanIdInput(e.target.value)}
            onPressEnter={()=>void actions.submitPlanInput()}/>
          <Button type="primary" style={{marginTop:6}} data-testid="dag-load-plan"
            aria-label="按 planId 加载计划" onClick={()=>void actions.submitPlanInput()}>加载 planId</Button>
        </Col>
        <Col xs={24} md={12}>
          <Input aria-label="runId 输入" placeholder="输入 runId 直接恢复运行深链（无需先选 plan）"
            value={state.runIdInput} onChange={e=>actions.editRunIdInput(e.target.value)}
            onPressEnter={()=>void actions.submitRunInput()}/>
          <Space wrap style={{marginTop:6}}>
            <Button data-testid="dag-load-run" aria-label="按 runId 加载运行" onClick={()=>void actions.submitRunInput()}>加载 runId</Button>
            <Button data-testid="dag-refresh-all" aria-label="06B 刷新计划运行与任务" loading={state.initializing}
              onClick={()=>void actions.refreshAll()}>刷新</Button>
            <Button onClick={()=>actions.clearSelection()}>清空选择</Button>
          </Space>
        </Col>
      </Row>

          <div style={{fontSize:12,marginTop:4}}><Typography.Text type="secondary">计划列表来自 GET /plans（按行倒序），运行列表来自 06A /plans/{"{id}"}/runs（服务端 keyset 游标 created_at DESC, run_id DESC）。</Typography.Text></div>

      {state.plansError&&<Alert style={{marginTop:8}} type="warning" showIcon message="计划列表读取失败（可直接输入 planId 深链尝试）" description={state.plansError} data-testid="dag-plans-error"/>}
      {state.planError&&<Alert style={{marginTop:8}} type="error" showIcon message={`计划 ${state.planId||state.planIdInput} 加载失败`} description={state.planError} data-testid="dag-plan-error"/>}
      {state.runsError&&<Alert style={{marginTop:8}} type="warning" showIcon message="计划运行列表读取失败" description={state.runsError} data-testid="dag-runs-error"/>}
      {state.runPollError&&<Alert style={{marginTop:8}} type={state.logStatus==="offline"?"warning":"error"} showIcon message="运行状态读取未通过（保留最后已加载状态与最后更新时间）" description={<span>{state.runPollError} · 最后更新时间 {formatDagMs(state.lastRunUpdatedAt)}</span>} data-testid="dag-run-error"/>}
      {state.actionError&&<Alert style={{marginTop:8}} type="error" showIcon closable message="操作未通过（未伪造成功状态）" description={state.actionError} data-testid="dag-action-error"/>}
      {state.notice&&<Alert style={{marginTop:8}} type="info" showIcon message={state.notice} data-testid="dag-notice"/>}

      <Space wrap style={{marginTop:10}}>
        <Tag color="blue">planId={state.planId||"—"}</Tag>
        <Tag data-testid="dag-plan-state">plan.state={state.planDetail?.state??"未加载"}</Tag>
        <Tag data-testid="dag-run-state">run.state={run?.state??"未选择"}</Tag>
        <Tag color="default">generation={run?.generation??"—"}</Tag>
        <Tag color="red">training_authorized=false</Tag>
        <Tag color="default">gpu_allocated={String(run?.gpu_allocated??false)}</Tag>
        <span data-testid="dag-plan-digest" style={{fontSize:12,wordBreak:"break-all"}}>plan_digest={state.planDetail?.plan_digest??"—"}</span>
      </Space>
    </Card>

    <Card title={`运行列表与 DAG（${model.nodes.length} 个任务 · ${model.edges.length} 条依赖边 · 跨阶段边 ${model.crossGroupEdges.length}）`} data-testid="dag-graph-card">
      <Row gutter={[12,12]}>
        <Col xs={24} xl={7}>
          <Typography.Text strong>运行列表（created_at ↓ / ID ↓，共 {state.runs.length}）</Typography.Text>
          {state.runs.length===0?<Empty image={Empty.PRESENTED_IMAGE_SIMPLE} style={{marginTop:8}}
            description="当前计划尚无已物化的 06A DAG 运行（05C HOLD 意向需显式 dispatch 后进入）"/>:(
            <ul data-testid="dag-runs-list" style={{listStyle:"none",margin:"8px 0 0",padding:0}}>
              {state.runs.map(r=><li key={r.id} data-testid="dag-run-item" data-run-id={r.id} data-state={r.state} style={{marginBottom:4}}>
                <Button block size="small" type={state.runId===r.id?"primary":"default"} aria-label={"选择运行 "+r.id}
                  onClick={()=>void actions.selectRun(r.id,{planId:state.planId||undefined})}>
                  <span style={{display:"flex",justifyContent:"space-between",gap:8,flexWrap:"wrap",width:"100%"}}>
                    <code>{r.id.slice(0,10)}…</code><span>{r.state}</span>
                  </span>
                </Button>
              </li>)}
            </ul>
          )}
          {state.runsNext&&<Button size="small" style={{marginTop:6}} data-testid="dag-runs-more" loading={state.runsLoading} onClick={()=>void actions.loadMoreRuns()}>加载更多运行</Button>}
        </Col>
        <Col xs={24} xl={17}>
          <Space wrap style={{marginBottom:8}} data-testid="dag-view-switcher">
            <Button size="small" type={state.viewMode==="graph"?"primary":"default"} data-testid="dag-view-graph" onClick={()=>actions.setViewMode("graph")}>DAG 图</Button>
            <Button size="small" type={state.viewMode==="list"?"primary":"default"} data-testid="dag-view-list" onClick={()=>actions.setViewMode("list")}>列表视图</Button>
            <Button size="small" type={state.viewMode==="stages"?"primary":"default"} data-testid="dag-view-stages" onClick={()=>actions.setViewMode("stages")}>按阶段折叠</Button>
          </Space>
          {model.nodes.length===0?<Empty description="暂无可绘制的计划图或运行任务：请输入 planId 加载固定计划，或加载已有 06A runId"/>:
            state.viewMode==="graph"?<div data-testid="dag-element-dag">
              <ElementDag key={`${state.planId}:${state.runId||"plan"}`} title="任务依赖图（Element DAG · 点击节点查看任务详情）"
                tasks={deTasks} onSelect={id=>{if(state.runId)void actions.selectTask(id);else actions.selectPlanNode(id);}}/>
              <Typography.Title level={5} style={{marginTop:10}}>键盘/按钮快速选点（与上方图同一数据）</Typography.Title>
              <Space wrap>
                {model.nodes.map(n=><Button key={n.id} size="small" type={state.selectedTaskId===n.id?"primary":"default"}
                  aria-label={"DAG 选择任务 "+n.id} data-testid={"dag-node-btn-"+n.id}
                  onClick={()=>{if(state.runId)void actions.selectTask(n.id);else actions.selectPlanNode(n.id);}}>
                  {n.id} · {n.status}
                </Button>)}
              </Space>
            </div>:
            state.viewMode==="list"?<div data-testid="dag-task-table-wrap">
              <Table size="small" rowKey="id" pagination={false} dataSource={model.nodes} scroll={{x:760}}
                columns={[
                  {title:"任务",dataIndex:"id",render:(v:string,r:DagModelNode)=><Button type="link" size="small" style={{padding:0}}
                    aria-label={"列表选择任务 "+v} onClick={()=>{if(state.runId)void actions.selectTask(v);else actions.selectPlanNode(v);}}>{v}</Button>},
                  {title:"状态",dataIndex:"status",render:(v:string)=><Tag color={dagStatusColor(v)}>{v}</Tag>},
                  {title:"尝试",dataIndex:"attempt"},
                  {title:"上游（跨组保留）",render:(_,r:DagModelNode)=>r.upstream.join(", ")||"—"},
                  {title:"下游（跨组保留）",render:(_,r:DagModelNode)=>r.downstream.join(", ")||"—"},
                  {title:"输出摘要",render:(_,r:DagModelNode)=><code style={{fontSize:11,wordBreak:"break-all"}}>{dagCompact(r.outputs,80)}</code>},
                ]}/>
            </div>:<div data-testid="dag-stages-view">
              <Typography.Paragraph type="secondary" style={{marginBottom:6}}>
                大图按拓扑阶段折叠；折叠时仍保留跨组依赖边与跳转（点击任一任务按钮即展开所在阶段并加载详情）。
              </Typography.Paragraph>
              <Collapse activeKey={state.activeStageKeys} onChange={keys=>actions.setStageKeys((Array.isArray(keys)?keys:[keys]).map(String))}
                items={model.levels.map((ids,idx)=>({
                  key:"stage-"+idx,
                  label:`阶段 ${idx+1} · ${ids.length} 个任务`,
                  children:<Space direction="vertical" size={6} style={{display:"flex"}}>
                    {ids.map(id=>{
                      const n=model.nodes.find(x=>x.id===id)!;
                      return <div key={id} data-testid={"dag-stage-task-"+id} style={{padding:"6px 0",borderBottom:"1px solid #f0f0f0"}}>
                        <Space wrap size={4}>
                          <strong>{id}</strong><Tag color={dagStatusColor(n.status)}>{n.status}</Tag><Tag>attempt={n.attempt}</Tag>
                          <Button size="small" aria-label={"阶段视图选择任务 "+id}
                            onClick={()=>{if(state.runId)void actions.selectTask(id);else actions.selectPlanNode(id);}}>查看任务</Button>
                        </Space>
                        <div style={{fontSize:12,color:"#555",overflowWrap:"anywhere"}}>
                          上游：{n.upstream.map(u=>`${u}（阶段${(model.nodes.find(x=>x.id===u)?.stageIndex??0)+1}${model.nodes.find(x=>x.id===u)?.stageIndex!==n.stageIndex?"·跨组":""}）`).join("、")||"无"}
                          ；下游：{n.downstream.map(d=>`${d}（阶段${(model.nodes.find(x=>x.id===d)?.stageIndex??0)+1}${model.nodes.find(x=>x.id===d)?.stageIndex!==n.stageIndex?"·跨组":""}）`).join("、")||"无"}
                        </div>
                      </div>;
                    })}
                  </Space>,
                }))}/>
            </div>}

          {model.crossGroupEdges.length>0&&<details style={{marginTop:10}} open={state.viewMode==="stages"}>
            <summary data-testid="dag-cross-edges-summary">跨阶段/跨组依赖边清单（{model.crossGroupEdges.length} 条，折叠不丢边）</summary>
            <ul data-testid="dag-cross-group-edges" style={{margin:"6px 0 0",paddingLeft:20}}>
              {model.crossGroupEdges.map(e=><li key={e.from+"->"+e.to} data-testid="dag-cross-edge">
                {e.from}（阶段 {e.fromStage+1}） → {e.to}（阶段 {e.toStage+1}）
              </li>)}
            </ul>
          </details>}
        </Col>
      </Row>
    </Card>

    <Card title="执行控制与复制（06A /actions + 深链/参数复制）" data-testid="dag-actions-card">
      <Space wrap>
        <Button danger={false} aria-label="暂停运行" data-testid="dag-action-pause" disabled={locked||!pauseGate.ok}
          loading={state.busyAction==="pause"} onClick={()=>void actions.runAction("pause")}>暂停</Button>
        <Button danger aria-label="取消运行" data-testid="dag-action-cancel" disabled={locked||!cancelGate.ok}
          loading={state.busyAction==="cancel"} onClick={()=>void actions.runAction("cancel")}>取消</Button>
        <Button aria-label="恢复运行" data-testid="dag-action-resume" disabled={locked||!resumeGate.ok}
          loading={state.busyAction==="resume"} onClick={()=>void actions.runAction("resume")}>恢复</Button>
        <Button aria-label="重试运行" data-testid="dag-action-retry" disabled={locked||!retryGate.ok}
          loading={state.busyAction==="retry"} onClick={()=>void actions.runAction("retry")}>重试</Button>
        <Button type="primary" aria-label="复制当前深链" data-testid="dag-action-copy" onClick={()=>void actions.copy("deepLink")}>复制</Button>
        <Button aria-label="复制运行 ID" data-testid="dag-action-copy-run" disabled={!run} onClick={()=>void actions.copy("runId")}>复制运行 ID</Button>
        <Button aria-label="复制任务详情" data-testid="dag-action-copy-task" disabled={!state.selectedTaskId} onClick={()=>void actions.copy("task")}>复制任务详情</Button>
        <Button aria-label="复制脱敏日志" data-testid="dag-action-copy-logs" disabled={!state.logs.length} onClick={()=>void actions.copy("logs")}>复制脱敏日志</Button>
      </Space>
      <div style={{marginTop:8}}>
        <Typography.Text type="secondary">
          available_actions=<span data-testid="dag-available-actions">[{run?run.available_actions.join(", "):""}]</span>
          ；CAS expected_generation={run?.generation??"—"}。状态冲突（409）时自动重读服务端状态、不盲目重放写操作。
        </Typography.Text>
      </div>
      {run&&run.available_actions.length>0&&<div style={{marginTop:6}}>
        {!pauseGate.ok&&<Typography.Text type="secondary" style={{fontSize:12,display:"block"}}>暂停：{pauseGate.reason}</Typography.Text>}
        {!resumeGate.ok&&<Typography.Text type="secondary" style={{fontSize:12,display:"block"}}>恢复：{resumeGate.reason}</Typography.Text>}
      </div>}
      {state.lastCopied&&<div style={{marginTop:10}} data-testid="dag-copy-result" data-clipboard-ok={String(state.lastCopied.clipboardOk)}>
        <Typography.Text type="secondary">复制内容（{state.lastCopied.label}{state.lastCopied.clipboardOk?" · 已写入剪贴板":" · 可手动全选复制"}）：</Typography.Text>
        <Input.TextArea aria-label="复制结果内容" data-testid="dag-copy-textarea" readOnly value={state.lastCopied.content}
          autoSize={{minRows:2,maxRows:8}} style={{marginTop:4,fontFamily:"monospace",fontSize:12}}/>
      </div>}
    </Card>

    <Card title="任务详情：输入 / 输出 / 参数 / 上下游 / 尝试 / 检查点" data-testid="dag-task-detail">
      <Space wrap style={{marginBottom:8}}>
        <Typography.Text strong>当前任务：</Typography.Text>
        <code data-testid="dag-selected-task-id">{state.selectedTaskId??planNodeOnly?.id??"未选择"}</code>
        {(selSummary||td)&&<Tag color={dagStatusColor(td?.status??selSummary?.status??"UNKNOWN")} data-testid="dag-task-status">{td?.status??selSummary?.status}</Tag>}
        <Select aria-label="筛选任务尝试 attempt" virtual={false} style={{minWidth:210}} value={attemptSelectVal}
          options={attemptOpts} disabled={!state.selectedTaskId} onChange={v=>void actions.setAttempt(v==="all"?null:Number(v))}/>
        {state.selectedTaskId&&<Button size="small" data-testid="dag-retry-task" disabled={locked}
          onClick={()=>void actions.retryTask(state.selectedTaskId!)}>重试选中任务</Button>}
        {state.runId&&state.selectedTaskId&&(td||selSummary)&&
          <Button size="small" href={independentEvalNodeHref(state.project,String(state.runId),String(state.selectedTaskId))}
            data-testid="dag-node-open-independent-eval">在该节点打开独立评测（08A）</Button>}
        {td?.task.human_gate?<Tag color="orange">human_gate=true</Tag>:null}
      </Space>

      {state.taskError&&<Alert type="error" showIcon style={{marginBottom:8}} message={`任务 ${state.selectedTaskId??""} 详情加载失败`}
        description={state.taskError} data-testid="dag-task-error"/>}
      {/* The request path carries an unbreakable "/runs/<32-hex>/tasks/" token wider than a 390px
          column (content extent 408px while this transient line is visible): let it wrap. */}
      {state.taskLoading&&!td&&<div data-testid="dag-task-loading" style={{margin:"8px 0",overflowWrap:"anywhere"}}>正在从 /runs/{state.runId}/tasks/{state.selectedTaskId} 读取任务详情…</div>}

      {!state.selectedTaskId&&!planNodeOnly&&<Empty image={Empty.PRESENTED_IMAGE_SIMPLE}
        description="尚未选择任务：点击 DAG 节点、快速选点按钮或阶段列表中的任务查看输入输出、参数、上下游、尝试与检查点。"/>}

      {(state.selectedTaskId||planNodeOnly)&&state.taskError&&!td&&(
        <div data-testid="dag-task-unavailable"><Empty image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={`任务 ${state.selectedTaskId??""} 详情不可用（未展示其他任务的数据；可检查深链或重试）`}/></div>
      )}
      {(state.selectedTaskId||planNodeOnly)&&!(state.taskError&&!td)&&<Space direction="vertical" size="small" style={{display:"flex"}}>
        {planNodeOnly&&<Alert type="info" message={`计划节点 ${planNodeOnly.id} 静态绑定视图（尚未选择 runId；选择运行后显示真实执行输入输出与尝试）`}/>}
        <Row gutter={[12,12]}>
          <Col xs={24} md={12}>
            <Typography.Text strong>输入引用（input_refs）</Typography.Text>{jsonBlock("dag-task-inputs",inputsVal)}
            <Typography.Text strong>绑定输入（bound_inputs）</Typography.Text>{jsonBlock("dag-task-bound-inputs",boundVal)}
            <Typography.Text strong>参数（parameters）</Typography.Text>{jsonBlock("dag-task-parameters",paramsVal)}
          </Col>
          <Col xs={24} md={12}>
            <Typography.Text strong>输出（output / outputs）</Typography.Text>{jsonBlock("dag-task-outputs",outputsVal)}
            <Descriptions size="small" column={1} bordered items={[
              {key:"rc",label:"receipt_digest",children:<code style={{overflowWrap:"anywhere"}}>{(td?.receipt_digest??selSummary?.receipt_digest??"—")}</code>},
              {key:"at",label:"当前 attempt / 筛选",children:`${td?.attempt??selSummary?.attempt??0} / ${state.taskAttempt===null?"全部":state.taskAttempt}`},
              {key:"bl",label:"block / wait / skip 原因",children:redactLogText(String(td?.task.block_reason??selSummary?.block_reason??"")||"—")+" / "+redactLogText(String(td?.task.wait_reason??selSummary?.wait_reason??"")||"—")+" / "+redactLogText(String(td?.task.skip_reason??selSummary?.skip_reason??"")||"—")},
            ]}/>
          </Col>
        </Row>

        <Row gutter={[12,12]}>
          <Col xs={24} md={12}>
            <div data-testid="dag-task-upstream">
              <Typography.Text strong>上游依赖（{upIds.length}，可点击跳转）：</Typography.Text>
              <div style={{marginTop:4}}>{upIds.length?upIds.map(u=><Button key={u} size="small" style={{margin:2}}
                aria-label={"上游任务 "+u} onClick={()=>void actions.selectTask(u)}>{u}</Button>):<span>无</span>}</div>
            </div>
          </Col>
          <Col xs={24} md={12}>
            <div data-testid="dag-task-downstream">
              <Typography.Text strong>下游依赖（{downIds.length}，可点击跳转）：</Typography.Text>
              <div style={{marginTop:4}}>{downIds.length?downIds.map(d=><Button key={d} size="small" style={{margin:2}}
                aria-label={"下游任务 "+d} onClick={()=>void actions.selectTask(d)}>{d}</Button>):<span>无</span>}</div>
            </div>
          </Col>
        </Row>

        {(selSummary?.human_gate||selModel?.human_gate)&&state.selectedTaskId&&<div style={{border:"1px dashed #d9c58a",padding:8,borderRadius:6}}>
          <Typography.Text strong>人工门禁裁决（POST /runs/{state.runId}/actions action=human_decision）</Typography.Text>
          <Input.TextArea aria-label="人工裁决 decision JSON" rows={2} value={state.decisionText} style={{marginTop:4,fontFamily:"monospace"}}
            onChange={e=>actions.editDecisionText(e.target.value)}/>
          <Button size="small" style={{marginTop:4}} data-testid="dag-human-decision-btn" disabled={locked}
            onClick={()=>void actions.humanDecision(state.selectedTaskId!)}>提交人工裁决</Button>
        </div>}
      </Space>}

      <Typography.Title level={5} style={{marginTop:12}}>尝试记录（全部历史尝试独立保留，重试不覆盖旧 attempt）</Typography.Title>
      <Table size="small" rowKey="attempt" pagination={false} dataSource={attempts} scroll={{x:820}}
        data-testid="dag-attempts-table" locale={{emptyText:"所选任务尚未开始尝试（attempt=0）"}}
        columns={[
          {title:"attempt",dataIndex:"attempt",render:(v:number)=>v===state.taskAttempt?<Tag color="blue">{v}（筛选）</Tag>:v},
          {title:"状态",dataIndex:"status",render:(v:string)=><Tag color={dagStatusColor(v)}>{v}</Tag>},
          {title:"资源/租约代",render:(_,a:DagTaskAttempt)=>`${a.resource_kind??"—"} / lease_gen=${a.lease_generation??"—"} / worker_gen=${a.worker_generation??"—"}`},
          {title:"开始",render:(_,a:DagTaskAttempt)=>formatDagAnyTime(a.started_at)},
          {title:"结束",render:(_,a:DagTaskAttempt)=>formatDagAnyTime(a.finished_at)},
          {title:"错误 / 回执摘要",render:(_,a:DagTaskAttempt)=><span style={{overflowWrap:"anywhere"}}>
            {a.error_type?<Tag color="red">{redactLogText(a.error_type)}</Tag>:null}
            {a.error_detail?redactLogText(a.error_detail)+" · ":""}<code>{(a.receipt_digest??a.output_digest??"—").slice(0,18)}</code>
          </span>},
        ]}/>

      <div data-testid="dag-checkpoints" style={{marginTop:14}}>
        <Typography.Title level={5} style={{marginBottom:6}}>检查点 / 封存游标 / 回执与外部交接</Typography.Title>
        {run?<>
          <Space wrap style={{marginBottom:6}}>
            {run.cursor?<Tag color="blue">run.cursor 已封存</Tag>:<Tag>run.cursor 未封存（空）</Tag>}
            <Tag>cursor_digest={run.cursor_digest?run.cursor_digest.slice(0,16)+"…":"—"}</Tag>
            <Tag>pause_requested={String(run.pause_requested)}</Tag>
            <Tag>recovery_required={String(run.recovery_required)}</Tag>
          </Space>
          {!run.cursor&&run.recovery_required&&<Alert type="warning" style={{marginBottom:6}}
            message="无可恢复游标快照：按 L2 合同此类中断明确只可重试（或按服务端 available_actions 裁决），不伪造恢复快照。"/>}
          <details open={!!run.cursor} style={{marginBottom:6}}>
            <summary>运行封存游标 cursor JSON</summary>
            {jsonBlock("dag-run-cursor",run.cursor)}
          </details>
        </>:<Typography.Text type="secondary">未选择运行，暂无运行级游标检查点。</Typography.Text>}

        <Typography.Text strong>已提交任务回执产物（{run?.stages.length??0} 个 stage 检查点证据）</Typography.Text>
        <ul data-testid="dag-checkpoint-receipts" style={{margin:"4px 0 8px",paddingLeft:20}}>
          {(run?.stages??[]).map(s=>{
            const art=isObj(s.receipt.artifact)?s.receipt.artifact:null;
            return <li key={s.stage_id} style={{overflowWrap:"anywhere",fontSize:12}}>
              <code>{s.stage_id}</code> · attempt={String(s.attempt??"—")} · output_digest={String(s.receipt.output_digest??"—").slice(0,16)}…
              {art?` · artifact=${String(art.path??"")} (${String(art.bytes??"?")}B, sha256=${String(art.sha256??"").slice(0,12)}…)`:""}
            </li>;
          })}
          {!run?.stages.length&&<li style={{fontSize:12,color:"#666"}}>尚无已提交任务回执产物（任务 SUCCEEDED 提交后由账本生成）。</li>}
        </ul>

        <Typography.Text strong>当前任务外部交接与游标封存（handoffs）</Typography.Text>
        <ul data-testid="dag-task-handoffs" style={{margin:"4px 0 0",paddingLeft:20}}>
          {relatedHandoffs.map((h,hi)=><li key={String(h.handoff_id??hi)} style={{fontSize:12,overflowWrap:"anywhere"}}>
            handoff_id={String(h.handoff_id??"—")} · state={String(h.state??"—")} · channel={String(h.channel??"—")}
            · {h.cursor?<Tag color="blue">handoff.cursor 已封存</Tag>:<Tag>无 handoff cursor</Tag>}
            · preview_digest={String(h.preview_digest??"—").slice(0,12)} · return_digest={String(h.return_digest??"—").slice(0,12)}
          </li>)}
          {!relatedHandoffs.length&&<li style={{fontSize:12,color:"#666"}}>当前任务无外部交接 handoff（仅 external 类型或外部等待任务产生）。</li>}
        </ul>
        {generationExchangeHandoffs.length>0&&state.runId&&state.selectedTaskId&&(
          <div data-testid="dag-gemini-exchange-section" style={{marginTop:10,minWidth:0,width:"100%"}}>
            {generationExchangeHandoffs.map(h=>{
              const dhid=String(h.handoff_id);
              return <div key={dhid} data-testid="dag-generation-return-mount" data-dag-handoff-id={dhid} style={{marginBottom:12,minWidth:0,width:"100%"}}>
                <GenerationReturnPanel
                  projectId={state.project}
                  client={generationClient??defaultGenerationReturnClient}
                  context={{runId:String(state.runId),taskId:String(state.selectedTaskId),dagHandoffId:dhid,planId:state.planId||null}}
                />
              </div>;
            })}
          </div>
        )}
      </div>

      {td&&state.runId&&td.project_id===state.project&&(
        <div data-testid="dag-resource-eta-mount" style={{marginTop:12,minWidth:0,width:"100%"}}>
          <ResourceEtaPanel
            projectId={state.project}
            taskDetail={td}
            run={state.run}
            environmentDetail={state.environmentDetail}
            title="资源监控与预计剩余时间（07C）"
          />
        </div>
      )}
    </Card>

    <Card title="指标曲线与真实执行进度曲线（来自任务输出与账本事件，未运行不补造）" data-testid="dag-curves-card">
      {curves.metrics.length?(
        <Row gutter={[12,12]}>
          {curves.metrics.map((s,i)=><Col xs={24} md={12} key={s.key}><DagCurveChart series={s} testId={`dag-curve-metric-${i}`} color="#176b63"/></Col>)}
        </Row>
      ):<Alert data-testid="dag-no-metric-curves" type="info" showIcon
        message="当前任务输出尚无 loss / lr 等数值指标序列"
        description="CPU 工程任务 emit 未包含数值指标时不伪造训练曲线；下方展示真实账本事件序列统计出的任务提交/失败进度曲线。"/>}
      <Row gutter={[12,12]} style={{marginTop:curves.metrics.length?12:0}}>
        {curves.progress.map((s,i)=><Col xs={24} md={12} key={s.key}><DagCurveChart series={s} testId={`dag-curve-progress-${i}`} color="#1769aa"/></Col>)}
      </Row>
    </Card>

    <Card title="脱敏日志与游标跟随 / 断流恢复记录" data-testid="dag-logs-card">
      <Space wrap style={{marginBottom:8}}>
        <Tag data-testid="dag-log-status">{state.logStatus}</Tag>
        <Typography.Text type="secondary">最后更新时间：</Typography.Text>
        <span data-testid="dag-log-last-updated">{formatDagMs(state.lastLogUpdatedAt)}</span>
        <Typography.Text type="secondary">· 运行最后同步：</Typography.Text>
        <span data-testid="dag-run-last-updated">{formatDagMs(state.lastRunUpdatedAt)}</span>
      </Space>
      <div data-testid="dag-log-cursor" style={{fontFamily:"monospace",fontSize:12,overflowWrap:"anywhere",marginBottom:6}}>
        after={state.logCursor} next_cursor={state.logCursor} has_more={String(state.logHasMore)} count={state.logs.length} dupSkipped={state.logDuplicateCount} logEpoch={state.logEpoch}
      </div>

      {state.logStatus==="offline"&&<Alert type="warning" showIcon style={{marginBottom:8}} data-testid="dag-offline-banner"
        message="离线 / 日志流中断：显示最后已同步数据（未清空、未伪造在线）"
        description={`最后更新时间：${formatDagMs(state.lastLogUpdatedAt)} · 日志游标保留 after=${state.logCursor}（恢复后从该游标继续拉取） · 连续失败 ${state.reconnectAttempt} 次，预计 ${state.nextRetryInMs??"—"}ms 后重试 · ${state.logError??""}`}/>}
      {state.logStatus!=="offline"&&state.logError&&state.logStatus==="error"&&
        <Alert type="error" showIcon style={{marginBottom:8}} data-testid="dag-log-error" message="日志读取失败（4xx 或非离线错误；游标与历史日志保留）" description={state.logError}/>}

      <Space wrap style={{marginBottom:8}}>
        <Button size="small" type={state.logScope==="run"?"primary":"default"} data-testid="dag-log-scope-run" onClick={()=>actions.setLogScope("run")}>运行日志</Button>
        <Button size="small" type={state.logScope==="task"?"primary":"default"} data-testid="dag-log-scope-task"
          disabled={!state.selectedTaskId} onClick={()=>actions.setLogScope("task")}>当前任务日志</Button>
        <Select size="small" aria-label="日志每页条数" virtual={false} style={{width:110}} value={state.logPageSize}
          options={[5,10,20,50,100].map(v=>({value:v,label:`limit=${v}`}))} onChange={v=>actions.setLogPageSize(Number(v))}/>
        <Button size="small" data-testid="dag-log-pause" disabled={state.logStatus==="paused"} onClick={actions.pauseLogFollow}>暂停跟随</Button>
        <Button size="small" data-testid="dag-log-resume" disabled={state.logStatus!=="paused"} onClick={actions.resumeLogFollow}>恢复跟随</Button>
        <Button size="small" type="primary" ghost data-testid="dag-log-retry" onClick={()=>void actions.retryNow()}>立即重连</Button>
        <Button size="small" data-testid="dag-log-reset" onClick={()=>void actions.resetLogs()}>重置游标从头读</Button>
      </Space>

      <div data-testid="dag-log-list" role="log" aria-label="脱敏任务日志"
        style={{border:"1px solid #e6eeee",borderRadius:6,padding:"0 8px",maxHeight:360,overflowY:"auto",overflowX:"hidden"}}>
        {shownLogs.length?shownLogs.map(l=><div key={l.sequence} data-testid="dag-log-entry" data-sequence={l.sequence} data-kind={l.kind}
          style={{borderBottom:"1px solid #f2f5f5",padding:"6px 0",overflowWrap:"anywhere"}}>
          <Space wrap size={4}>
            <code>#{l.sequence}</code><Tag>{l.kind}</Tag>{l.task_id&&<Tag color="blue">{l.task_id}</Tag>}
          </Space>
          <div style={{fontSize:12,color:"#556"}}>{redactLogText(l.text)}</div>
          <pre style={{margin:"3px 0 0",fontSize:12,whiteSpace:"pre-wrap",overflowWrap:"anywhere",wordBreak:"break-word"}}>{dagCompact(l.detail,600)}</pre>
        </div>):<Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="当前游标下暂无日志（不会伪造日志行）"/>}
      </div>
      {state.logs.length>shownLogs.length&&<Typography.Text type="secondary" style={{fontSize:12}}>仅渲染最近 {shownLogs.length} 条；游标追踪全部 {state.logs.length} 条（缓冲上限 {DAG_MAX_LOG_BUFFER}）。</Typography.Text>}

      <div data-testid="dag-reconnect-history" style={{marginTop:10}}>
        <Space wrap>
          <Typography.Text strong>断流 / 重连记录（重连成功 {state.reconnectCount} 次）</Typography.Text>
          <span data-testid="dag-reconnect-count" data-count={state.reconnectCount}>{state.reconnectCount}</span>
        </Space>
        {state.reconnectHistory.length?<ol style={{margin:"6px 0 0",paddingLeft:22}}>
          {state.reconnectHistory.map(h=><li key={h.id} data-testid="dag-reconnect-item" data-kind={h.kind}
            data-cursor={h.cursor} data-after-cursor={h.afterCursor??""} style={{fontSize:12,marginBottom:3,overflowWrap:"anywhere"}}>
            {formatDagMs(h.at)} · {h.kind==="disconnect"?"断流":"重连成功"} · cursor={h.cursor}{h.afterCursor!==undefined?`→${h.afterCursor}`:""} · {h.detail}
          </li>)}
        </ol>:<Typography.Text type="secondary" style={{fontSize:12}}>尚未发生日志断流；发生断流后会记录断流游标与重连恢复位置。</Typography.Text>}
      </div>
    </Card>

    <Card title="环境与资源租约（预检快照 + 只读环境引用，不触发探针）" data-testid="dag-environment-card">
      <Space wrap style={{marginBottom:6}}>
        <Tag>environment_id={state.environmentId??"未绑定"}</Tag>
        <Tag>cpu_engineering={String(run?.cpu_engineering??true)}</Tag>
        <Tag>gpu_allocated={String(run?.gpu_allocated??false)}</Tag>
        <Tag>environment_probe=NOT_CALLED</Tag>
      </Space>
      <Descriptions size="small" column={{xs:1,sm:1,md:2}} bordered items={[
        {key:"e1",label:"环境引用",children:state.planDetail?.environment.bindingRef?`${String(state.planDetail.environment.bindingRef.id??"—")}@rev${String(state.planDetail.environment.bindingRef.revision??"—")}`:"未绑定环境引用"},
        {key:"e2",label:"预检环境观测",children:preEnv?`reported_state=${String(preEnv.reported_state??"—")} · state=${String(preEnv.reported_status??"—")} · target=${String(preEnv.target_device_type??"—")} · fresh=${String(preEnv.fresh??"—")} · stale=${String(preEnv.stale??"—")}`:"无环境预检快照"},
        {key:"e3",label:"预检采样时间",children:preEnv?formatDagAnyTime(preEnv.sampled_at):"—"},
        {key:"e4",label:"只读注册环境",children:state.environmentDetail?`${String(state.environmentDetail.name??state.environmentDetail.id??"—")} · transport=${String(state.environmentDetail.transport??"—")} · rev=${String(state.environmentDetail.revision??"—")}`:(state.environmentError?`读取失败：${state.environmentError}`:"未加载或环境未注册")},
        {key:"e5",label:"运行执行模式",children:run?`${run.execution_mode??"—"} · namespace=${run.namespace??run.scope??"—"}`:"—"},
        {key:"e6",label:"当前任务租约",children:curAttemptBrief?`attempt=${curAttemptBrief.attempt} · resource=${curAttemptBrief.resource_kind??"—"} · lease_gen=${curAttemptBrief.lease_generation??"—"} · expires=${formatDagAnyTime(curAttemptBrief.expires_at)}`:"当前任务尚无租约尝试"},
      ]}/>
      <details style={{marginTop:6}}><summary>预检环境快照与 binding report JSON（脱敏）</summary>
        {jsonBlock("dag-environment-json",{preflight:preEnv,bindingRef:state.planDetail?.environment.bindingRef??null,bindingReport:state.planDetail?.environment.bindingReport??null})}
      </details>
    </Card>

    <Card title="诊断对话（项目级 /chats 持久化 · intent=diagnostic）" data-testid="dag-chat-card">
      <Space wrap style={{marginBottom:8}}>
        <Typography.Text type="secondary">会话 ID：</Typography.Text>
        <code data-testid="dag-chat-session">{state.chatSessionId}</code>
        {state.chatLoading&&<Tag>会话同步中…</Tag>}
        <Tag color="red">training_authorized=false</Tag>
      </Space>
      <Typography.Paragraph type="secondary" style={{fontSize:12,marginBottom:6}}>
        上下文绑定：plan={state.planId||"—"} · run={state.runId||"—"} · task={state.selectedTaskId??"—"}（execution_started=false · training_authorized=false）。对话写入服务端 /chats（intent=diagnostic）；消息发送前经浏览器脱敏，未配置本地 LLM 时服务端如实返回手工草案回执，不冒充模型诊断结论、不触发任何执行。
      </Typography.Paragraph>
      <div data-testid="dag-element-chat">
        <ElementChat key={state.chatSessionId} title="诊断对话"
          messages={(state.chat?.messages??[]).map(m=>({id:m.id,role:m.role,text:redactLogText(m.text)}))}
          onSend={state.planId||state.runId?(text,ctx)=>actions.sendDiagnostic(text,ctx.signal):undefined}/>
      </div>
      {state.chatError&&<Alert type="warning" showIcon style={{marginTop:8}} message="诊断对话请求未确认（可在恢复连接后重试）" description={state.chatError} data-testid="dag-chat-error"/>}
      <div style={{marginTop:8}} data-testid="dag-chat-draft">
        {state.chat?.draft?<Typography.Text type="secondary" style={{fontSize:12}}>
          当前草案 revision={state.chat.draft.revision} · state={state.chat.draft.state} · source={state.chat.draft.source} · proposal={dagCompact(state.chat.draft.proposal,300)}
        </Typography.Text>:<Typography.Text type="secondary" style={{fontSize:12}}>当前诊断会话暂无持久化草案。</Typography.Text>}
      </div>
    </Card>
    </Space>
  </div>;
}

function runCreatedAtLabel(r:DagRunView):string{
  return typeof r.created_at==="number"?formatDagAnyTime(r.created_at):"";
}

export function DagExecutionPanel({project,disabled=false,client,fetcher,hashRoute,search,generationClient}:{
  project:string;disabled?:boolean;client?:DagExecutionClient;fetcher?:typeof fetch;
  hashRoute?:string;search?:string;generationClient?:GenerationReturnClient;
}){
  const resolvedClient=useMemo(()=>client??createDagExecutionClient(fetcher),[client,fetcher]);
  const safeStorage=useMemo<Pick<Storage,"getItem"|"setItem">|null>(()=>{
    try{return typeof window!=="undefined"&&window.sessionStorage?window.sessionStorage:null;}catch{return null;}
  },[]);
  const [state,reactDispatch]=useReducer(dagWorkbenchReducer,project,p=>dagWorkbenchInitialState(p));
  const stateRef=useRef(state);stateRef.current=state;
  const dispatch=(a:DagWorkbenchAction)=>{stateRef.current=dagWorkbenchReducer(stateRef.current,a);reactDispatch(a);};
  const controller=useMemo(()=>createDagExecutionController({
    project,client:resolvedClient,getState:()=>stateRef.current,dispatch,storage:safeStorage,
  }),[project,resolvedClient,safeStorage]);

  useEffect(()=>{
    const explicit=hashRoute!==undefined||search!==undefined;
    const initialDl=explicit?parseExecutionDeepLink({hash:hashRoute??"",search:search??""}):undefined;
    void controller.start(initialDl?{deepLink:initialDl}:undefined);
    if(typeof window==="undefined")return()=>controller.dispose();
    const onPop=()=>{
      if(hashRoute!==undefined||search!==undefined)return;
      void controller.applyDeepLink(
        parseExecutionDeepLink({hash:window.location.hash,search:window.location.search}),{fromUrl:true});
    };
    window.addEventListener("popstate",onPop);
    window.addEventListener("hashchange",onPop);
    return()=>{
      window.removeEventListener("popstate",onPop);
      window.removeEventListener("hashchange",onPop);
      controller.dispose();
    };
  },[controller,hashRoute,search]);

  return <DagExecutionView state={state} actions={controller} disabled={disabled} generationClient={generationClient}/>;
}
