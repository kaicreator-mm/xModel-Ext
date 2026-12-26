import {useEffect,useMemo,useReducer,useRef,useState} from "react";import {Alert,Button,Card,Checkbox,Col,Descriptions,Empty,Input,InputNumber,Progress,Row,Select,Space,Table,Tag,Typography} from "antd";
import {StudioHttpError} from "./api.ts";
import type {
  PairAssessment,ProjectRun,QualityStatus,RunComparison,RunKind,RunPlanPreflight,
  RunArchiveRecord,ArtifactReloadResult,StudioFieldError,StudioTemplateSummary,ToolClient,
} from "./api.ts";
import {PLAN_TASK_TYPES,RunPreflightPanel,createRunPreflightClient} from "./RunPreflight.tsx";
import type {PlanTaskType,RunPreflightClient} from "./RunPreflight.tsx";

type RecordValue=Record<string,unknown>;
const isObj=(v:unknown):v is RecordValue=>!!v&&typeof v==="object"&&!Array.isArray(v);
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

export function RunWorkbenchPanel({project,tools,disabled=false,preflightClient,preflightFetcher}:{
  project:string;tools:RunWorkbenchTools;disabled?:boolean;
  preflightClient?:RunPreflightClient;preflightFetcher?:typeof fetch;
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
        description="流程：1) 运行计划预检（纯预览，未写入可信存储，未固定不可确认/运行）→ 2) 点击“固定当前计划版本”（POST /plans 校验 preview_digest 后固定）→ 3) 勾选显式确认（调用 /confirm 由服务端独立签发 confirmation_id 回执）→ 4) 提交计划运行（携带 confirmation_id，服务端复核有效确认与 live FIT/环境）。可从下方读取本项目真实模板/模型/环境引用填入草稿（只读列表，不触发探针），或直接编辑 bindings JSON（acceptance 推荐传 {protocol_digest, role} 引用服务端已存评价协议，避免完整 specification 经浏览器浮点序列化后摘要漂移）。切换项目会自动清空草稿与确认状态；05C 提交仅登记 HOLD 运行意向，不启动 GPU、不自动训练（runnable=false、training_authorized=false、autostart=false）。"/>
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
