export type Project = { id: string; name: string; domain: string };
export type Resource = { device: string; state: "AVAILABLE"|"BUSY"|"UNKNOWN"; detail: string };
export type Workspace = {
  projects: Project[];
  resources: Resource[];
  capabilities: Record<string, "SUPPORTED"|"CANDIDATE"|"PENDING"|"UNSUPPORTED">;
};
export type ProjectInput = { name: string; domain: string };
export type ObjectiveValue={languages:string[];domain:string;deployment:string;quality_priorities:string[];comparator:Record<string,unknown>|null};
export type ObjectiveRecord={project_id:string;kind:"objective";id:string;revision:number;digest:string|null;state:string;objective:ObjectiveValue};
export type ObjectiveInput=ObjectiveValue&{expected_revision?:number};
export type ChatDraft={project_id:string;id:string;session_id:string;revision:number;parent_digest:string|null;digest:string;intent:string;proposal:Record<string,unknown>;refs:Record<string,unknown>[];state:string;source:string;created_at:string};
export type ChatView={project_id:string;session_id:string;messages:{id:string;role:"user"|"assistant"|"system";text:string;created_at?:string}[];draft:ChatDraft|null;warning:string|null;execution_started:false;training_authorized:false;diff?:{before:Record<string,unknown>;after:Record<string,unknown>;changed:boolean}};
export interface WorkspaceClient {
  workspace(signal?: AbortSignal): Promise<Workspace>;
  createProject(input: ProjectInput): Promise<Project>;
  objective?(project:string,id?:string,signal?:AbortSignal):Promise<ObjectiveRecord>;
  saveObjective?(project:string,id:string,input:ObjectiveInput):Promise<ObjectiveRecord>;
  chatView?(project:string,session:string,signal?:AbortSignal):Promise<ChatView>;
  sendChat?(project:string,session:string,input:{intent:string;refs:Record<string,unknown>[];text:string;request_key:string},signal?:AbortSignal):Promise<ChatView>;
  editDraft?(project:string,session:string,input:{expected_revision:number;proposal:Record<string,unknown>}):Promise<ChatView>;
  confirmDraft?(project:string,session:string,input:{expected_revision:number}):Promise<ChatView>;
  cancelChat?(project:string,session:string,requestKey:string):Promise<ChatView>;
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
export function parseObjective(x:unknown):ObjectiveRecord{
  if(!obj(x)||!str(x.project_id)||x.kind!=="objective"||!str(x.id)||typeof x.revision!=="number"||
      !obj(x.objective)||!Array.isArray(x.objective.languages)||!x.objective.languages.every(str)||
      !str(x.objective.domain)||!str(x.objective.deployment)||!Array.isArray(x.objective.quality_priorities)||
      !x.objective.quality_priorities.every(str))throw Error("服务返回的目标格式不正确");
  return x as ObjectiveRecord;
}
export function parseChatView(x:unknown):ChatView{
  if(!obj(x)||!str(x.project_id)||!str(x.session_id)||!Array.isArray(x.messages)||x.execution_started!==false||x.training_authorized!==false)
    throw Error("服务返回的 Chat 格式不正确");
  if(!x.messages.every(m=>obj(m)&&str(m.id)&&["user","assistant","system"].includes(String(m.role))&&typeof m.text==="string"))
    throw Error("服务返回的消息格式不正确");
  if(x.draft!==null&&(!obj(x.draft)||typeof x.draft.revision!=="number"||!obj(x.draft.proposal)))throw Error("服务返回的草案格式不正确");
  return x as ChatView;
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
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)})),
    objective:async(project,id="default",signal)=>parseObjective(await request(`/projects/${encodeURIComponent(project)}/objectives/${encodeURIComponent(id)}`,{signal})),
    saveObjective:async(project,id,input)=>parseObjective(await request(`/projects/${encodeURIComponent(project)}/objectives/${encodeURIComponent(id)}`,{method:"PUT",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)})),
    chatView:async(project,session,signal)=>parseChatView(await request(`/projects/${encodeURIComponent(project)}/chats/${encodeURIComponent(session)}/messages`,{signal})),
    sendChat:async(project,session,input,signal)=>parseChatView(await request(`/projects/${encodeURIComponent(project)}/chats/${encodeURIComponent(session)}/messages`,{method:"POST",signal,
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)})),
    editDraft:async(project,session,input)=>parseChatView(await request(`/projects/${encodeURIComponent(project)}/drafts/${encodeURIComponent(session)}/edit`,{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)})),
    confirmDraft:async(project,session,input)=>parseChatView(await request(`/projects/${encodeURIComponent(project)}/drafts/${encodeURIComponent(session)}/confirm`,{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(input)})),
    cancelChat:async(project,session,requestKey)=>parseChatView(await request(`/projects/${encodeURIComponent(project)}/chats/${encodeURIComponent(session)}/requests/${encodeURIComponent(requestKey)}`,{method:"DELETE",
      headers:{"Content-Type":"application/json"},body:"{}"}))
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
export type StudioParameterAdviceInput={
  template_id?:string;version?:string;overrides?:Record<string,unknown>;base_overrides?:Record<string,unknown>;
  model_ref?:unknown;data_refs?:unknown;proposal?:Record<string,unknown>|null;run_id?:string|null;
  conditions?:Record<string,unknown>|null;model?:Record<string,unknown>|null;directions?:string[]|null;
  backend?:Record<string,unknown>|null;data_distribution?:Record<string,unknown>|null;budget?:Record<string,unknown>|null;
};
export type StudioParameterSuggestion={
  suggestion_id:string;field:string;parameter:string;value:number;suggested_value:number;current_value:unknown;preset_value:unknown;
  overrides:Record<string,unknown>;changes_current:true;state:"SUGGESTED";sample_count:number;seed_count:number;
  sources:Record<string,unknown>[];source:Record<string,unknown>;counterexamples:Record<string,unknown>[];counterexample_count:number;
  uncertainty:Record<string,unknown>;direction_evidence:Record<string,unknown>;explanation:string;reason_codes:string[];
  editable:true;runnable:false;training_authorized:false;requires_user_confirmation:true;requires_fresh_preflight:true;
  [key:string]:unknown;
};
export type StudioParameterAdviceReport={
  scope:"STUDIO_PARAMETER_ADVICE_T06B";project_id:string;template_id:string;state:"SUGGESTED"|"UNKNOWN";status:"SUGGESTED"|"UNKNOWN";
  suggestions:StudioParameterSuggestion[];parameter_assessments:Record<string,Record<string,unknown>>;
  conditions:Record<string,unknown>;conditions_digest:string;preset_overrides:Record<string,unknown>;effective_overrides:Record<string,unknown>;
  keep_preset:boolean;advice_digest:string;uncertainty:Record<string,unknown>;reason_codes:string[];
  counterexamples:Record<string,unknown>[];risk_notes:Record<string,unknown>[];sources:Record<string,unknown>[];sample_count:number;
  proposal_snapshot:Record<string,unknown>;advice_context:Record<string,unknown>;
  service_evidence:Record<string,unknown>&{contains_synthetic_persisted_receipts?:boolean;synthetic_persisted_record_count:number;rejected_receipt_count:number};
  evidence_disclosure:string;runnable:false;training_authorized:false;training_admission_granted:false;auto_apply:false;auto_execute:false;auto_executed:false;
  requires_user_confirmation:true;requires_fresh_preflight:true;proposal_mutated:false;original_proposal_preserved:true;
};
export type StudioParameterApplyInput={
  accepted:boolean;suggestion_ids?:string[];suggestion_id?:string;advice_digest?:string;advice?:Record<string,unknown>;
  advice_context?:Record<string,unknown>;edited_overrides?:Record<string,unknown>;prior_preflight_digest?:string|null;
  run_preflight?:boolean;
  proposal?:Record<string,unknown>|null;conditions?:Record<string,unknown>|null;template_id?:string;
  overrides?:Record<string,unknown>;version?:string;model_ref?:unknown;data_refs?:unknown;run_id?:string|null;
};
export type StudioParameterApplyResult={
  scope:"STUDIO_PARAMETER_SUGGESTION_APPLY_T06B";project_id:string;applied:true;accepted_by_user:true;
  applied_suggestion_ids:string[];applied_overrides:Record<string,unknown>;overrides:Record<string,unknown>;
  plan:Record<string,unknown>;snapshot:Record<string,unknown>;snapshot_digest:string;new_snapshot_digest:string;
  previous_snapshot_digest:string|null;previous_proposal_digest:string;advice_digest:string;applied_advice_digest:string;
  server_rederived_advice_digest:string;advice_digest_verified:true;user_edited_fields:string[];proposal_immutable_verified:true;
  original_proposal_preserved:true;original_proposal_sha256:string;
  preflight_request:{kwargs:Record<string,unknown>;studio_kwargs:Record<string,unknown>;fresh_preflight_required:true;[key:string]:unknown};
  preflight_instruction:string;fresh_preflight:Record<string,unknown>|null;fresh_preflight_check:Record<string,unknown>|null;
  fresh_preflight_required:true;requires_fresh_preflight:true;preflight_required:true;preflight_performed:false;prior_preflight_reused:false;
  prior_preflight_invalidated:true;prior_preflight_reusable:false;auto_executed:false;auto_execute:false;execution_started:false;training_started:false;
  runnable:false;training_authorized:false;training_admission_granted:false;requires_user_confirmation:true;
};
// R6 03D GenerationStudio bridge: candidate-only, offline-first, no paid remote by default.
export type GenerationStudioTeacherInfo={
  configured:boolean;kind:string|null;model_id:string|null;subject:string|null;
  route_digest:string|null;adapter_version?:string|null;reason_code:string|null;
};
export type GenerationStudioSourceCandidate={version_id:string;name:string;kind:string;rows:number;namespace:string};
export type GenerationStudioOverview={
  scope:"GENERATION_STUDIO_OVERVIEW";project_id:string;namespace:string;
  local_teacher:GenerationStudioTeacherInfo;
  remote:{allow_remote:false;configured:false;enabled:false;policy:string};
  execution:{status:string;planning_and_status:string;pilot_and_batch:string};
  default_teacher:Record<string,unknown>;source_candidates:GenerationStudioSourceCandidate[];
  training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioPlanInput={
  request_key:string;session_id?:string|null;expected_draft_revision?:number|null;expected_draft_digest?:string|null;
  proposal?:Record<string,unknown>|null;template_id?:string|null;title?:string|null;
  teacher?:Record<string,unknown>|null;pilot?:Record<string,unknown>|null;
  review?:Record<string,unknown>|null;batching?:Record<string,unknown>|null;
  dedup?:Record<string,unknown>|null;repair?:Record<string,unknown>|null;
  terminology?:Record<string,unknown>[]|null;source_version_id?:string|null;
};
export type GenerationStudioTemplateSummary={
  template_id:string;revision:number;title:string;kind:string;direction:string|null;
  total_count:number;batch_count:number;pilot:Record<string,unknown>;batching:Record<string,unknown>;
  teacher:{kind:string|null;provider:string|null;model:string|null;allow_remote:false;bound?:boolean};
  digest:string;template_digest:string;dag_digest:string;ref:Record<string,unknown>;
  created_at:string|null;source:Record<string,unknown>|null;
  training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioTemplateList={
  scope:"GENERATION_TEMPLATE_LIST";project_id:string;templates:GenerationStudioTemplateSummary[];
  total_revisions:number;training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioValidation={
  valid:boolean;validation_scope:"GENERATION_TEMPLATE_DAG";dag_digest:string;
  diagnostics:Record<string,unknown>[];errors:number;warnings:number;
  batch_count:number;pilot_batch_count:number;training_authorized:false;runnable:false;
};
export type GenerationStudioTemplateDetail={
  scope:"GENERATION_TEMPLATE_DETAIL";project_id:string;template_id:string;revision:number;
  digest:string;template_digest:string;dag_digest:string;
  template:Record<string,unknown>;summary:GenerationStudioTemplateSummary;
  validation:GenerationStudioValidation;preview:Record<string,unknown>;
  source:Record<string,unknown>|null;source_version_id:string|null;created_at:string|null;
  request_key?:string;reused_revision?:boolean;
  training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioValidateResult={
  scope:"GENERATION_TEMPLATE_VALIDATION";project_id:string;template_id:string;revision:number;
  digest:string;template_digest:string;dag_digest:string;valid:boolean;validation:GenerationStudioValidation;
  preview:Record<string,unknown>;training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioExecuteInput={
  template_id:string;expected_template_digest:string;run_key:string;request_key:string;
  mode:"pilot"|"batch";approved:boolean;allow_remote?:boolean;template_revision?:number|null;
  batch_ids?:string[]|null;instructions?:string|null;repair_mode?:string|null;source_version_id?:string|null;
};
export type GenerationStudioRunView={
  scope:"GENERATION_STUDIO_RUN";project_id:string;run_id:string|null;run_key:string;
  mode:string|null;state:string;studio_state:string|null;hold:boolean;paused_after_pilot?:boolean;
  executed:boolean;replayed:boolean;production_deferred:boolean;
  failed_stage?:string|null;failed_batches?:string[];cancel_reason?:string|null;
  template_id:string;template_revision:number;template_digest:string;dag_digest:string;
  attempt:number;pilot:Record<string,unknown>|null;batches:Array<Record<string,unknown>>;
  review:Record<string,unknown>|null;candidate:Record<string,unknown>|null;version_id:string|null;
  typed_ref:Record<string,unknown>|null;provenance:Record<string,unknown>|null;
  local_teacher:GenerationStudioTeacherInfo;attempts:Array<Record<string,unknown>>;
  batch_attempts:Array<Record<string,unknown>>;candidates:Array<Record<string,unknown>>;
  source_version_id?:string|null;reason_code?:string;hold_reason?:string;
  training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioRunList={
  scope:"GENERATION_STUDIO_RUN_LIST";project_id:string;runs:GenerationStudioRunView[];
  local_teacher:GenerationStudioTeacherInfo;training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioCandidateVersion={
  version_id:string;name:string;asset:Record<string,unknown>;tags:string[];
  scope:"TYPED_DATASET_VERSION";data_admission:"UNKNOWN";training_authorized:false;
  publication_state?:string;complete?:boolean;published?:boolean;orphaned?:boolean;in_registry?:boolean;
  attempt_refs?:Array<Record<string,unknown>>;journal_refs?:Array<Record<string,unknown>>;
  [key:string]:unknown;
};
export type GenerationStudioCandidateList={
  scope:"GENERATION_STUDIO_CANDIDATE_LIST";project_id:string;candidates:GenerationStudioCandidateVersion[];
  count:number;training_authorized:false;data_admission:"UNKNOWN";runnable:false;
};
export type GenerationStudioCandidateDetail=GenerationStudioCandidateVersion&{preview:Record<string,unknown>[]};
export type GenerationStudioCandidateExport={
  version_id:string;asset_id:string;kind:string;role:"FIT";view:string;rows:Record<string,unknown>[];
  jsonl:string;sha256:string;data_admission:"UNKNOWN";training_authorized:false;
};
export function parseGenerationStudioTeacherInfo(x:unknown):GenerationStudioTeacherInfo{
  if(!obj(x)||typeof x.configured!=="boolean"||(x.reason_code!==null&&typeof x.reason_code!=="string"))throw Error("生成教师状态无效");
  if(x.kind==="hosted"&&x.configured===true)throw Error("托管付费教师不得标记为本地可用");
  if(x.configured===true&&(!str(x.model_id)||x.kind!=="offline"))throw Error("本地教师身份无效");
  return x as unknown as GenerationStudioTeacherInfo;
}
export function parseGenerationStudioTemplateSummary(x:unknown):GenerationStudioTemplateSummary{
  if(!obj(x)||!str(x.template_id)||typeof x.revision!=="number"||!hex64(x.digest)||!hex64(x.template_digest)||
     !hex64(x.dag_digest)||x.digest!==x.template_digest||!obj(x.teacher)||x.teacher.allow_remote!==false||
     x.training_authorized!==false||x.data_admission!=="UNKNOWN"||x.runnable!==false)
    throw Error("生成模板摘要范围无效");
  return x as unknown as GenerationStudioTemplateSummary;
}
export function parseGenerationStudioTemplateDetail(x:unknown,projectId?:string,templateId?:string):GenerationStudioTemplateDetail{
  if(!obj(x)||x.scope!=="GENERATION_TEMPLATE_DETAIL"||!str(x.template_id)||typeof x.revision!=="number"||
     !hex64(x.digest)||x.template_digest!==x.digest||!hex64(x.dag_digest)||!obj(x.template)||
     !obj(x.template.teacher)||x.template.teacher.allow_remote!==false||
     x.template.digest!==x.digest||!obj(x.validation)||x.validation.dag_digest!==x.dag_digest||
     (projectId!==undefined&&x.project_id!==projectId)||(templateId!==undefined&&x.template_id!==templateId)||
     x.training_authorized!==false||x.data_admission!=="UNKNOWN"||x.runnable!==false)
    throw Error("生成模板详情范围或摘要不符");
  const v=x.validation;
  if(typeof v.valid!=="boolean"||typeof v.errors!=="number"||!Array.isArray(v.diagnostics))throw Error("生成模板校验报告无效");
  return {...x,summary:parseGenerationStudioTemplateSummary(x.summary)} as unknown as GenerationStudioTemplateDetail;
}
export function parseGenerationStudioRunView(x:unknown,projectId?:string,runId?:string):GenerationStudioRunView{
  if(!obj(x)||x.scope!=="GENERATION_STUDIO_RUN"||!str(x.run_key)||typeof x.state!=="string"||
     typeof x.hold!=="boolean"||typeof x.executed!=="boolean"||typeof x.production_deferred!=="boolean"||
     !hex64(x.template_digest)||!hex64(x.dag_digest)||!str(x.template_id)||!obj(x.local_teacher)||
     !Array.isArray(x.batches)||!Array.isArray(x.attempts)||!Array.isArray(x.batch_attempts)||!Array.isArray(x.candidates)||
     (projectId!==undefined&&x.project_id!==projectId)||(runId!==undefined&&x.run_id!==runId)||
     x.training_authorized!==false||x.data_admission!=="UNKNOWN"||x.runnable!==false)
    throw Error("生成运行状态范围无效");
  if((x.hold===true||x.state==="HOLD")&&(x.candidate!==null||x.version_id!==null||x.executed!==false))
    throw Error("HOLD 状态不得携带已生成候选");
  if(x.state==="PAUSED_AFTER_PILOT"&&x.production_deferred!==true)
    throw Error("试产暂停状态不得冒充生产完成");
  if(x.state==="COMPLETE"&&x.hold===true)throw Error("HOLD 状态不得标记为 COMPLETE");
  if(x.version_id!==null&&(!hex64(x.version_id)||!obj(x.candidate)||x.candidate.published!==true))
    throw Error("未发布候选不得携带 version_id");
  return {...x,local_teacher:parseGenerationStudioTeacherInfo(x.local_teacher)} as unknown as GenerationStudioRunView;
}
function parseGenerationStudioCandidateVersion(x:unknown):GenerationStudioCandidateVersion{
  if(!obj(x)||!hex64(x.version_id)||!str(x.name)||!obj(x.asset)||x.asset.role!=="FIT"||
     !Array.isArray(x.tags)||x.scope!=="TYPED_DATASET_VERSION"||x.data_admission!=="UNKNOWN"||x.training_authorized!==false)
    throw Error("生成候选版本范围无效");
  return x as unknown as GenerationStudioCandidateVersion;
}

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
  studioParameterAdvice(project:string,input:StudioParameterAdviceInput):Promise<StudioParameterAdviceReport>;
  studioApplyParameterSuggestion(project:string,input:StudioParameterApplyInput):Promise<StudioParameterApplyResult>;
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
  generationStudioChatView(project:string,sessionId:string):Promise<ChatView>;
  generationStudioOverview(project:string):Promise<GenerationStudioOverview>;
  generationStudioPlan(project:string,input:GenerationStudioPlanInput):Promise<GenerationStudioTemplateDetail>;
  generationStudioValidate(project:string,template:Record<string,unknown>):Promise<GenerationStudioValidateResult>;
  generationStudioTemplates(project:string):Promise<GenerationStudioTemplateList>;
  generationStudioTemplate(project:string,templateId:string,revision?:number):Promise<GenerationStudioTemplateDetail>;
  generationStudioExecute(project:string,input:GenerationStudioExecuteInput):Promise<GenerationStudioRunView>;
  generationStudioRuns(project:string):Promise<GenerationStudioRunList>;
  generationStudioRun(project:string,runId:string):Promise<GenerationStudioRunView>;
  generationStudioCandidates(project:string):Promise<GenerationStudioCandidateList>;
  generationStudioCandidate(project:string,versionId:string):Promise<GenerationStudioCandidateDetail>;
  generationStudioCandidateExport(project:string,versionId:string,view?:"FIT_SUPERVISION"|"FIT_PROMPTS_ONLY"):Promise<GenerationStudioCandidateExport>;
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
  runComparison(project:string,runId:string,opts?:{xLanguage?:string;contractVersion?:string;directions?:string[]}):Promise<RunComparison>;
  runArchives(project:string,runId:string):Promise<RunArchivesList>;
  runArchive(project:string,runId:string,input:RunArchiveInput):Promise<RunArchiveRecord>;
  artifactReload(project:string,input:ArtifactReloadInput):Promise<ArtifactReloadResult>;
  sixDirectionContract(project:string,input:{xLanguage?:string;languages?:string[];version?:string;directions?:string[]}):Promise<SixDirectionContractResolution>;
  sixDirectionPlan(project:string,input:SixDirectionPlanInput):Promise<SixDirectionPlanResult>;
  sixDirectionAdmissionVerify(project:string,input:SixDirectionAdmissionInput):Promise<SixDirectionAdmissionResult>;
  sixDirectionAdmissionReceipts(project:string):Promise<SixDirectionAdmissionReceipts>;
  sixDirectionComparison(project:string,input:SixDirectionCompareInput):Promise<SixDirectionComparisonResult>;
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
const isHex64=(v:unknown):v is string=>typeof v==="string"&&/^[0-9a-f]{64}$/.test(v);
function assertAdvisorNoAuthority(r:Record<string,unknown>,label:string){
  if(r.runnable!==false||r.training_authorized!==false||r.training_admission_granted!==false)
    throw Error(label+"安全范围无效：runnable、training_authorized、training_admission_granted 必须全部为 false");
  assertStudioProject(r,typeof r.project_id==="string"?r.project_id:undefined,label);
}
export function parseStudioParameterAdvice(x:unknown,projectId?:string):StudioParameterAdviceReport{
  const r=record(x);
  if(r.scope!=="STUDIO_PARAMETER_ADVICE_T06B")
    throw Error("参数建议范围无效（期望 scope=STUDIO_PARAMETER_ADVICE_T06B）");
  assertAdvisorNoAuthority(r,"参数建议");
  assertStudioProject(r,projectId,"参数建议",r.proposal_snapshot);
  if(r.project_id!==undefined&&(!str(projectId)||r.project_id!==projectId))
    throw Error("参数建议 project_id 与当前项目不符");
  if(r.auto_apply!==false||r.auto_execute!==false||r.auto_executed!==false||r.proposal_mutated!==false||
    r.original_proposal_preserved!==true||r.requires_user_confirmation!==true||r.requires_fresh_preflight!==true||
    r.keep_preset!==(r.state!=="SUGGESTED"))
    throw Error("参数建议包含伪造自动执行/自动采纳声明或缺少用户确认约束");
  if((r.state!=="SUGGESTED"&&r.state!=="UNKNOWN")||r.status!==r.state||!isHex64(r.advice_digest)||
    !obj(r.parameter_assessments)||!obj(r.conditions)||!obj(r.preset_overrides)||!obj(r.effective_overrides)||
    !obj(r.uncertainty)||!Array.isArray(r.reason_codes)||!Array.isArray(r.counterexamples)||!Array.isArray(r.risk_notes)||
    !Array.isArray(r.sources)||typeof r.sample_count!=="number"||
    !obj(r.proposal_snapshot)||!obj(r.advice_context)||!obj(r.service_evidence)||typeof r.evidence_disclosure!=="string"||
    typeof r.client_trusted_receipts_accepted!=="boolean"||r.client_trusted_receipts_accepted!==false||
    r.client_structured_records_accepted!==false)
    throw Error("参数建议格式无效或接受了客户端证据");
  if(!Array.isArray(r.suggestions))throw Error("参数建议 suggestions 必须是数组");
  if((r.state==="SUGGESTED")!==(r.suggestions.length>0))throw Error("参数建议 state 与 suggestions 非空状态不一致（UNKNOWN 必须保留预设）");
  for(const s of r.suggestions){
    if(!obj(s)||!isHex64(s.suggestion_id)||typeof s.field!=="string"||typeof s.value!=="number"||!Number.isFinite(s.value)||
      s.state!=="SUGGESTED"||s.changes_current!==true||typeof s.sample_count!=="number"||s.sample_count<1||
      !Array.isArray(s.sources)||s.sources.length<1||!Array.isArray(s.counterexamples)||!obj(s.uncertainty)||
      s.editable!==true||s.runnable!==false||s.training_authorized!==false||!obj(s.source)||s.source.origin!=="LOCAL")
      throw Error("参数建议项缺少有效来源/样本数/不确定性或携带伪造授权状态");
  }
  return r as unknown as StudioParameterAdviceReport;
}
export function parseStudioParameterApply(x:unknown,projectId?:string,input?:StudioParameterApplyInput):StudioParameterApplyResult{
  const r=record(x);
  if(r.scope!=="STUDIO_PARAMETER_SUGGESTION_APPLY_T06B")
    throw Error("参数建议应用范围无效（期望 scope=STUDIO_PARAMETER_SUGGESTION_APPLY_T06B）");
  assertAdvisorNoAuthority(r,"参数建议应用");
  assertStudioProject(r,projectId,"参数建议应用");
  if(r.project_id!==projectId)
    throw Error("参数建议应用 project_id 与当前项目不符");
  if(r.applied!==true||r.accepted_by_user!==true||r.original_proposal_preserved!==true||r.proposal_immutable_verified!==true||
    r.advice_digest_verified!==true||r.fresh_preflight_required!==true||r.requires_fresh_preflight!==true||
    r.prior_preflight_reused!==false||r.prior_preflight_invalidated!==true||r.prior_preflight_reusable!==false||
    r.auto_executed!==false||r.auto_execute!==false||r.execution_started!==false||r.training_started!==false||
    r.requires_user_confirmation!==true)
    throw Error("参数建议应用返回了伪造的执行/复用旧预检声明");
  if(!isHex64(r.snapshot_digest)||!obj(r.snapshot)||!obj(r.plan)||
    r.snapshot.snapshot_digest!==r.snapshot_digest||r.new_snapshot_digest!==r.snapshot_digest||
    r.previous_proposal_digest===r.snapshot_digest||
    (r.previous_snapshot_digest!==null&&r.previous_snapshot_digest===r.snapshot_digest)||
    !isHex64(r.advice_digest)||!isHex64(r.applied_advice_digest)||!isHex64(r.server_rederived_advice_digest)||
    !obj(r.preflight_request)||!Array.isArray(r.applied_suggestion_ids)||r.applied_suggestion_ids.length<1)
    throw Error("参数建议应用未返回绑定新参数的新快照摘要或缺少 preflight_request");
  if(input?.accepted!==undefined&&input.accepted!==true)throw Error("参数建议应用必须显式用户确认 accepted=true");
  return r as unknown as StudioParameterApplyResult;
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
    studioParameterAdvice:async(id,input={})=>{
      if(!str(id)||!obj(input))throw Error("参数建议请求无效");
      const forbidden=["trusted_receipts","structured_records","allow_synthetic_fixtures","runnable","training_authorized","training_admission_granted","run_authorized","execution_authorized","auto_execute","auto_apply"];
      if(forbidden.some(k=>k in (input as Record<string,unknown>)))throw Error("参数建议请求禁止携带客户端 trusted_receipts / structured_records / 权限或自动执行标志");
      return parseStudioParameterAdvice(await request(project(id)+"/studio/parameter-advice",input),id);
    },
    studioApplyParameterSuggestion:async(id,input)=>{
      if(!str(id)||!obj(input)||input.accepted!==true)throw Error("应用参数建议必须显式用户确认 accepted=true");
      const forbidden=["trusted_receipts","structured_records","allow_synthetic_fixtures","runnable","training_authorized","training_admission_granted","run_authorized","execution_authorized","auto_execute","auto_apply"];
      if(forbidden.some(k=>k in (input as Record<string,unknown>)))throw Error("参数建议应用禁止携带客户端证据或权限标志");
      return parseStudioParameterApply(await request(project(id)+"/studio/parameter-advice/apply",input),id,input);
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
    generationStudioChatView:async(id,sessionId)=>{
      if(!str(sessionId))throw Error("无效 Chat session_id");
      return parseChatView(await request(project(id)+"/chats/"+enc(sessionId)+"/messages"));
    },
    generationStudioOverview:async id=>{
      const r=record(await request(project(id)+"/generation-studio/overview"));
      if(r.scope!=="GENERATION_STUDIO_OVERVIEW"||r.project_id!==id||!obj(r.remote)||r.remote.allow_remote!==false||
         !Array.isArray(r.source_candidates)||r.training_authorized!==false||r.data_admission!=="UNKNOWN"||r.runnable!==false)
        throw Error("生成工作室总览范围无效");
      return {...r,local_teacher:parseGenerationStudioTeacherInfo(r.local_teacher)} as unknown as GenerationStudioOverview;
    },
    generationStudioPlan:async(id,input)=>{
      if(!str(input.request_key))throw Error("生成规划需要 request_key");
      if((input.session_id!=null)===(input.proposal!=null))throw Error("请选择 Chat 草案或表单 proposal 之一");
      const r=record(await request(project(id)+"/generation-studio/plan",input));
      return parseGenerationStudioTemplateDetail(r,id);
    },
    generationStudioValidate:async(id,template)=>{
      if(!obj(template))throw Error("生成模板必须为对象");
      const r=record(await request(project(id)+"/generation-studio/validate",{template}));
      if(r.scope!=="GENERATION_TEMPLATE_VALIDATION"||r.project_id!==id||typeof r.valid!=="boolean"||
         !hex64(r.template_digest)||!hex64(r.dag_digest)||
         !obj(r.validation)||r.validation.dag_digest!==r.dag_digest||
         r.training_authorized!==false||r.data_admission!=="UNKNOWN"||r.runnable!==false)
        throw Error("生成模板校验范围无效");
      return r as unknown as GenerationStudioValidateResult;
    },
    generationStudioTemplates:async id=>{
      const r=record(await request(project(id)+"/generation-studio/templates"));
      if(r.scope!=="GENERATION_TEMPLATE_LIST"||r.project_id!==id||!Array.isArray(r.templates)||
         r.training_authorized!==false||r.data_admission!=="UNKNOWN"||r.runnable!==false)
        throw Error("生成模板列表范围无效");
      return {...r,templates:r.templates.map(parseGenerationStudioTemplateSummary)} as unknown as GenerationStudioTemplateList;
    },
    generationStudioTemplate:async(id,templateId,revision)=>{
      if(!str(templateId))throw Error("无效模板 ID");
      const suffix=revision===undefined?"":"?revision="+enc(String(revision));
      const r=record(await request(project(id)+"/generation-studio/templates/"+enc(templateId)+suffix));
      return parseGenerationStudioTemplateDetail(r,id,templateId);
    },
    generationStudioExecute:async(id,input)=>{
      if(!str(input.template_id)||!hex64(input.expected_template_digest)||!str(input.run_key)||!str(input.request_key)||
         (input.mode!=="pilot"&&input.mode!=="batch"))throw Error("生成执行参数无效");
      const r=record(await request(project(id)+"/generation-studio/runs",input));
      return parseGenerationStudioRunView(r,id);
    },
    generationStudioRuns:async id=>{
      const r=record(await request(project(id)+"/generation-studio/runs"));
      if(r.scope!=="GENERATION_STUDIO_RUN_LIST"||r.project_id!==id||!Array.isArray(r.runs)||!obj(r.local_teacher)||
         r.training_authorized!==false||r.data_admission!=="UNKNOWN"||r.runnable!==false)
        throw Error("生成运行列表范围无效");
      return {...r,runs:r.runs.map(x=>parseGenerationStudioRunView(x,id)),local_teacher:parseGenerationStudioTeacherInfo(r.local_teacher)} as unknown as GenerationStudioRunList;
    },
    generationStudioRun:async(id,runId)=>{
      if(!str(runId))throw Error("无效生成运行 ID");
      const r=record(await request(project(id)+"/generation-studio/runs/"+enc(runId)));
      return parseGenerationStudioRunView(r,id,runId);
    },
    generationStudioCandidates:async id=>{
      const r=record(await request(project(id)+"/generation-studio/candidates"));
      if(r.scope!=="GENERATION_STUDIO_CANDIDATE_LIST"||r.project_id!==id||!Array.isArray(r.candidates)||
         r.training_authorized!==false||r.data_admission!=="UNKNOWN")
        throw Error("生成候选列表范围无效");
      return {...r,candidates:r.candidates.map(parseGenerationStudioCandidateVersion)} as unknown as GenerationStudioCandidateList;
    },
    generationStudioCandidate:async(id,versionId)=>{
      if(!hex64(versionId))throw Error("无效候选版本 ID");
      const r=record(await request(project(id)+"/generation-studio/candidates/"+enc(versionId)));
      const v=parseGenerationStudioCandidateVersion(r);
      if(!Array.isArray(r.preview))throw Error("生成候选预览无效");
      return {...v,preview:r.preview} as unknown as GenerationStudioCandidateDetail;
    },
    generationStudioCandidateExport:async(id,versionId,view="FIT_SUPERVISION")=>{
      if(!hex64(versionId)||(view!=="FIT_SUPERVISION"&&view!=="FIT_PROMPTS_ONLY"))throw Error("无效候选导出参数");
      const r=record(await request(project(id)+"/generation-studio/candidates/"+enc(versionId)+"/export?view="+enc(view)));
      if(r.version_id!==versionId||!hex64(r.asset_id)||r.role!=="FIT"||typeof r.jsonl!=="string"||!hex64(r.sha256)||
         !Array.isArray(r.rows)||r.data_admission!=="UNKNOWN"||r.training_authorized!==false)
        throw Error("生成候选导出范围无效");
      return r as unknown as GenerationStudioCandidateExport;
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
    runComparison:async(id,runId,opts)=>{
      if(!str(id)||!str(runId))throw Error("运行比较 project/runId 不能为空");
      let qs="";let expected:string[]|undefined;
      if(opts?.xLanguage){
        const params=["x_language="+enc(opts.xLanguage)];
        if(opts.contractVersion)params.push("direction_set_version="+enc(opts.contractVersion));
        if(opts.directions&&opts.directions.length)params.push("directions="+enc(opts.directions.join(",")));
        qs="?"+params.join("&");
        expected=opts.directions&&opts.directions.length?[...opts.directions].sort():sixDirectionsForX(opts.xLanguage);
      }
      return parseRunComparison(await request(project(id)+"/runs/"+enc(runId)+"/comparison"+qs),
        {projectId:id,runId,...(expected?{expectedDirections:expected}:{})});
    },
    sixDirectionContract:async(id,input)=>{
      if(!str(id))throw Error("项目 ID 不能为空");
      const body={x_language:input.xLanguage??null,languages:input.languages??null,
        version:input.version??"1.0.0",directions:input.directions??null};
      const res=parseSixDirectionContractResolution(await request(project(id)+"/six-direction/contract",body));
      if(input.xLanguage&&res.contract.x_language!==input.xLanguage)throw Error("返回契约 x_language 与请求不符");
      if(input.version&&res.contract.version!==input.version)throw Error("返回契约 version 与请求不符");
      if(input.directions){const want=[...input.directions].sort();if(!sameJson(res.contract.directions,want))throw Error("返回契约 directions 与请求不符");}
      return res;
    },
    sixDirectionPlan:async(id,input)=>{
      if(!str(id)||!obj(input)||!obj(input.direction_contract))throw Error("六方向计划请求无效");
      if(input.data_ref===undefined&&input.model_ref===undefined){/* planning without bound data is allowed and reports missing gaps */}
      const body={direction_contract:input.direction_contract,weights:input.weights??null,
        budget:input.budget??null,data_ref:input.data_ref??null,model_ref:input.model_ref??null,
        specialist_directions:input.specialist_directions??null,namespace:input.namespace??"engineering_fixture"};
      return parseSixDirectionPlan(await request(project(id)+"/six-direction/plan",body),
        {projectId:id,directionContractDigest:(input.direction_contract as DirectionContractManifest).contract_digest});
    },
    sixDirectionAdmissionVerify:async(id,input)=>{
      if(!str(id)||!obj(input)||!obj(input.direction_contract)||!str(input.data_ref))throw Error("六方向准入校验请求无效");
      const body={direction_contract:input.direction_contract,data_ref:input.data_ref,
        namespace:input.namespace??"engineering_fixture",record_ledger:input.record_ledger??true};
      return parseSixDirectionAdmission(await request(project(id)+"/six-direction/admission/verify",body),
        {projectId:id,directionContractDigest:(input.direction_contract as DirectionContractManifest).contract_digest});
    },
    sixDirectionAdmissionReceipts:async id=>{
      if(!str(id))throw Error("项目 ID 不能为空");
      return parseSixDirectionAdmissionReceipts(await request(project(id)+"/six-direction/admission/receipts"),{projectId:id});
    },
    sixDirectionComparison:async(id,input)=>{
      if(!str(id)||!obj(input)||!obj(input.direction_contract)||!str(input.data_ref))throw Error("六方向比较请求无效");
      const body={direction_contract:input.direction_contract,data_ref:input.data_ref,
        namespace:input.namespace??"engineering_fixture"};
      return parseSixDirectionComparison(await request(project(id)+"/six-direction/compare",body),
        {projectId:id,directionContractDigest:(input.direction_contract as DirectionContractManifest).contract_digest});
    },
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
  sentence_positive_corpus_negative:boolean|null;reasons:string[];in_expected_set?:boolean;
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
  direction_contract_digest?:string|null;expected_directions?:string[];direction_coverage_complete?:boolean;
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
    reasons:Array.isArray(d.reasons)?d.reasons.filter((x):x is string=>typeof x==="string"):[],
    ...(typeof d.in_expected_set==="boolean"?{in_expected_set:d.in_expected_set}:{})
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
export function parseRunComparison(x:unknown,opts?:{projectId?:string;runId?:string;expectedDirections?:string[];directionContractDigest?:string|null}):RunComparison{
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
  if(r.direction_contract_digest!==undefined&&r.direction_contract_digest!==null&&!hex64(r.direction_contract_digest))
    throw Error("运行比较 direction_contract_digest 格式无效");
  if(opts?.directionContractDigest!==undefined&&(r.direction_contract_digest??null)!==opts.directionContractDigest)
    throw Error("运行比较方向集契约摘要与所选契约不符");
  const serverExpected=Array.isArray(r.expected_directions)&&r.expected_directions.every(str)?r.expected_directions as string[]:null;
  const required=opts?.expectedDirections??(typeof r.direction_contract_digest==="string"&&serverExpected?serverExpected:["zh-my","my-zh"]);
  if(!required.length||!required.every(d=>typeof d==="string"&&d.trim()))
    throw Error("期望方向集合不能为空");
  for(const d of required)if(!Object.prototype.hasOwnProperty.call(r.directions,d))
    throw Error("运行比较缺少契约/双向期望方向槽位："+d);
  if(r.evaluation_status==="EVALUATED"&&((Array.isArray(r.missing_directions)&&r.missing_directions.length>0)||r.direction_coverage_complete===false))
    throw Error("方向覆盖不完整不得标为 EVALUATED");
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

// R4.5 T07B scoped zh/en/X six-direction controlled validation contracts.
// Candidate-only; never accepts runnable/training_authorized/real-training claims.
export function sixDirectionsForX(x:string):string[]{
  if(typeof x!=="string"||!/^[a-z]{2,3}$/.test(x)||x==="zh"||x==="en")
    throw Error("X 语言须为 zh/en 之外的 2-3 位小写字母代码");
  const langs=["zh","en",x];
  const out:string[]=[];
  for(const a of langs)for(const b of langs)if(a!==b)out.push(a+"-"+b);
  return out.sort();
}
export interface DirectionContractManifest{
  schema:"xmodel-ext-direction-set-contract-v1";schema_version:1;version:string;
  base_languages:string[];x_language:string;languages:string[];
  directions:string[];all_directions:string[];contract_digest:string;
  data_admission:"UNKNOWN";training_authorized:false;
}
export interface SixDirectionContractResolution{
  scope:"DIRECTION_SET_CONTRACT_RESOLUTION";contract:DirectionContractManifest;
  direction_contract_digest:string;contract_digest:string;directions:string[];all_directions:string[];
  languages:string[];x_language:string;version:string;excluded_directions:string[];
  full_six_declared:boolean;default_weights:Record<string,number>;comparison_arms:string[];
  default_budget:Record<string,number>;specialist_directions:string[];
  data_admission:"UNKNOWN";training_authorized:false;runnable:false;
}
export interface SixDirectionBlocker{code:string;reason:string;recovery?:string;[k:string]:unknown}
export interface SixDirectionPlanResult{
  schema:string;scope:"SIX_DIRECTION_PLAN";project_id:string;direction_contract_digest:string;
  contract:DirectionContractManifest;contract_version:string;x_language:string;languages:string[];
  expected_directions:string[];full_six_declared:boolean;excluded_directions:string[];
  weights:{declared:Record<string,number>;probabilities:Record<string,number>;source:string;declared_sum:number};
  budget:Record<string,unknown>;specialist_directions:string[];arms:Record<string,{by_direction?:Record<string,Record<string,unknown>>;[k:string]:unknown}>;
  planned_arm_token_gap:number|null;planned_arm_tokens_matched_within_tolerance:boolean|null;
  coverage:{
    complete:boolean;six_direction_complete:boolean;present_fit_directions:string[];
    missing_fit_directions:string[];missing_directions:string[];missing_count:number;
    by_direction:Record<string,{
      direction:string;status:string;available:boolean;rows:number;scenario_group_count:number;
      family_count:number;family_count_basis:string;mapping_family_id_count:number|null;
      text_candidate_supported:boolean;
      gap:{direction:string;reason:string;detail?:string;status_counts?:Record<string,number>}|null;
      [k:string]:unknown;
    }>;
    [k:string]:unknown;
  };
  role_partition:{status:string;role_isolation:string;[k:string]:unknown};
  role_coverage:Record<string,{complete:boolean;missing_directions:string[];[k:string]:unknown}>;
  token_accounting:Record<string,unknown>;
  training_balance_status:"BALANCED"|"UNBALANCED"|"MISSING_DIRECTION"|"UNKNOWN_TOKENS";
  training_balance:{state:string;reasons:string[];by_direction:Record<string,Record<string,unknown>>;[k:string]:unknown};
  admission:{admitted:boolean;data_admission:string;training_authorized:false;[k:string]:unknown};
  fields:Record<string,{field:string;state:string;reasons:string[];reason:string|null;correction:string|null}>;
  field_errors:StudioFieldError[];blocking_fields:string[];
  state:string;planning_status:string;plannable:boolean;plan_coherent:boolean;
  execution:{
    state:"BLOCKED";execution_blocked:true;runnable:false;training_authorized:false;
    blockers:SixDirectionBlocker[];blocker_codes:string[];recovery_entrypoint:Record<string,unknown>;
  };
  execution_state:"BLOCKED";execution_blocked:true;recovery_entrypoint:Record<string,unknown>;
  missing_directions:string[];plan_digest:string;
  data_admission:"UNKNOWN";training_authorized:false;runnable:false;real_training_evidence:false;
  synthetic_contract_only:true;sealed_independent_eval_read:false;
}
export interface SixDirectionAdmissionDirection{
  direction:string;admitted:boolean;reasons:string[];rows:number;
  asset_id:string|null;logical_digest:string|null;file_sha256:string|null;mapping_digest:string|null;
  snapshot_verified:boolean;parquet_verified:boolean;mapping_verified:boolean;hmac_verified:boolean;ledger_clean:boolean;
  gap:Record<string,unknown>|null;[k:string]:unknown;
}
export interface SixDirectionAdmissionResult{
  scope:"SCOPED_DIRECTIONAL_TRAINING_ADMISSION";project_id:string;direction_contract_digest:string;
  expected_directions:string[];admitted:boolean;decision:"ADMITTED"|"REJECTED";fit_data_admitted:boolean;
  data_admission:"ADMITTED"|"UNKNOWN";admitted_directions:string[];rejected_directions:string[];missing_directions:string[];
  by_direction:Record<string,SixDirectionAdmissionDirection>;reasons:string[];
  role_isolation:string;verifier_configured:boolean;ledger_recorded:boolean;receipt_digest:string;
  training_authorized:false;runnable:false;execution_blocked:true;execution_state:"BLOCKED";
}
export interface SixDirectionAdmissionReceipts{
  scope:"DIRECTIONAL_ADMISSION_RECEIPTS";project_id:string;records:SixDirectionAdmissionResult[];count:number;
  runnable:false;training_authorized:false;
}
export interface SixDirectionComparisonDirection{
  direction:string;state:"EVALUATED"|"MISSING"|"INCOMPARABLE";n:number|null;family_count:number|null;
  denominators:Record<string,number|null>;family_counts:Record<string,number|null>;
  chrfpp_strict_corpus:Record<string,number|null>;chrfpp_strict_sentence_mean:Record<string,number|null>;
  completion_rate:Record<string,number|null>;semantic_status:string|null;candidate_semantic_status:string|null;
  semantic_statuses:Record<string,string|null>;incomplete_markers:string[];
  regressed:boolean|null;outcome:string;regressed_vs_specialist:boolean|null;regressed_vs_base:boolean|null;
  delta_corpus_chrfpp:number|null;delta_sentence_chrfpp:number|null;
  delta_corpus_chrfpp_vs_base:number|null;delta_corpus_chrfpp_vs_specialist:number|null;
  delta_sentence_chrfpp_vs_base:number|null;delta_sentence_chrfpp_vs_specialist:number|null;
  resources:Record<string,Record<string,number|null>>;
  comparisons:Record<string,{state:string;outcome:string;delta_corpus_chrfpp:number|null;delta_sentence_chrfpp:number|null;regressed:boolean|null;reasons:string[];n:number|null;[k:string]:unknown}>;
  reasons:string[];[k:string]:unknown;
}
export interface SixDirectionComparisonResult{
  schema:string;scope:"SIX_DIRECTION_COMPARISON";project_id:string;direction_contract_digest:string;
  x_language:string;languages:string[];expected_directions:string[];excluded_directions:string[];
  directions:Record<string,SixDirectionComparisonDirection>;
  missing_directions:string[];incomparable_directions:string[];coverage_complete:boolean;direction_coverage_complete:boolean;
  quality_status:"UNEVALUATED"|"POSITIVE"|"NEGATIVE"|"MIXED"|"INCOMPARABLE";
  evaluation_status:"UNEVALUATED"|"PARTIAL"|"EVALUATED";
  regressed_directions:string[];regressed_directions_vs_base:string[];
  training_balance:Record<string,unknown>;training_balance_status:string;status_flags:string[];
  planned_schedule_balance?:Record<string,unknown>;planned_schedule_balance_status?:string;
  pairs:Record<string,{quality_status:string;coverage_complete:boolean;regressed_directions:string[];[k:string]:unknown}>;
  migration:{
    x_language:string;
    zh_x:{label:string;directions:string[];regressed_directions:string[];any_regression:boolean;[k:string]:unknown};
    en_x:{label:string;directions:string[];regressed_directions:string[];any_regression:boolean;[k:string]:unknown};
    zh_en:{label:string;directions:string[];regressed_directions:string[];any_regression:boolean;[k:string]:unknown};
    zh_my_regression:unknown;en_my_change:unknown;zh_en_retention:unknown;
  };
  resources_summary:Record<string,Record<string,unknown>>;
  retention:{state:string;[k:string]:unknown};
  unmeasured:string[];second_x:{status:string;extrapolated:boolean;[k:string]:unknown};
  arms:Record<string,{arm:string;present:boolean;model_digest:string|null;role_in_design:string;[k:string]:unknown}>;
  feedback:Record<string,unknown>;evidence_class:string;synthetic_contract_only:true;real_training_evidence:false;
  report_digest:string;plan_digest:string;
  training_authorized:false;runnable:false;adoption:"NOT_DETERMINED";scientific_adoption:"NOT_DETERMINED";
  adoption_status:"NOT_DETERMINED";sealed_independent_eval_read:false;execution_state:"BLOCKED";
  execution:{state:"BLOCKED";[k:string]:unknown};
  recovery_entrypoint:Record<string,unknown>;
}
export interface SixDirectionPlanInput{
  direction_contract:DirectionContractManifest;weights?:Record<string,number>|null;
  budget?:Record<string,unknown>|null;data_ref?:string|null;model_ref?:string|null;
  specialist_directions?:string[]|null;namespace?:string;
}
export interface SixDirectionAdmissionInput{
  direction_contract:DirectionContractManifest;data_ref:string;namespace?:string;record_ledger?:boolean;
}
export interface SixDirectionCompareInput{
  direction_contract:DirectionContractManifest;data_ref:string;namespace?:string;
}

export function parseDirectionContractManifest(x:unknown,expectedDigest?:string):DirectionContractManifest{
  const r=record(x);
  if(r.schema!=="xmodel-ext-direction-set-contract-v1"||r.schema_version!==1||
     r.data_admission!=="UNKNOWN"||r.training_authorized!==false||!hex64(r.contract_digest))
    throw Error("方向集契约 manifest 范围或摘要无效");
  if(!str(r.x_language)||!/^[a-z]{2,3}$/.test(r.x_language)||r.x_language==="zh"||r.x_language==="en")
    throw Error("方向集契约 x_language 无效");
  const all=sixDirectionsForX(r.x_language);
  if(!sameJson(r.base_languages,["zh","en"])||!sameJson(r.languages,["zh","en",r.x_language])||
     !sameJson(r.all_directions,all)||typeof r.version!=="string"||!r.version)
    throw Error("方向集契约语言/全向集合不一致");
  if(!Array.isArray(r.directions)||!r.directions.length||!r.directions.every(d=>typeof d==="string"&&all.includes(d as string)))
    throw Error("方向集契约 directions 超出显式六向或为空");
  const dirs=r.directions as string[];
  if(new Set(dirs).size!==dirs.length||!sameJson(dirs,[...dirs].sort()))
    throw Error("方向集契约 directions 含重复或未按规范排序");
  if(expectedDigest&&r.contract_digest!==expectedDigest)
    throw Error("方向集契约 contract_digest 与预期不符");
  return r as unknown as DirectionContractManifest;
}

export function parseSixDirectionContractResolution(x:unknown,opts?:{projectId?:string}):SixDirectionContractResolution{
  void opts;
  const r=record(x);
  if(r.scope!=="DIRECTION_SET_CONTRACT_RESOLUTION"||r.training_authorized!==false||r.runnable!==false||r.data_admission!=="UNKNOWN")
    throw Error("方向集解析范围无效");
  const c=parseDirectionContractManifest(r.contract);
  if(r.direction_contract_digest!==c.contract_digest||r.contract_digest!==c.contract_digest||
     !sameJson(r.directions,c.directions)||!sameJson(r.all_directions,c.all_directions))
    throw Error("方向集解析外层摘要与契约 manifest 不一致");
  return {...r,contract:c} as unknown as SixDirectionContractResolution;
}

export function parseSixDirectionPlan(x:unknown,opts?:{projectId?:string;directionContractDigest?:string}):SixDirectionPlanResult{
  const r=record(x);
  if(r.scope!=="SIX_DIRECTION_PLAN"||!hex64(r.plan_digest)||!hex64(r.direction_contract_digest))
    throw Error("六方向计划 scope 或摘要无效");
  if(r.training_authorized!==false||r.runnable!==false||r.data_admission!=="UNKNOWN"||
     r.real_training_evidence!==false||r.sealed_independent_eval_read!==false||r.execution_blocked!==true)
    throw Error("六方向计划包含伪造训练/运行授权（要求 training_authorized/runnable=false）");
  const c=parseDirectionContractManifest(r.contract,r.direction_contract_digest as string);
  if(opts?.directionContractDigest&&r.direction_contract_digest!==opts.directionContractDigest)
    throw Error("六方向计划 direction_contract_digest 与所选契约不符");
  if(opts?.projectId&&r.project_id!==opts.projectId)
    throw Error("六方向计划跨项目引用被拒绝");
  if(!sameJson(r.expected_directions,c.directions)||!Array.isArray(r.missing_directions))
    throw Error("六方向计划 expected_directions 与契约不符");
  if(!obj(r.coverage)||!obj(r.coverage.by_direction)||!Array.isArray(r.coverage.missing_fit_directions)||
     typeof r.coverage.complete!=="boolean")
    throw Error("六方向计划覆盖结构无效");
  const byD=r.coverage.by_direction as Record<string,unknown>;
  for(const d of c.directions){
    if(!Object.prototype.hasOwnProperty.call(byD,d))throw Error("六方向计划缺少契约方向槽位："+d);
    const row=byD[d];
    if(!obj(row)||typeof row.rows!=="number"||!Number.isInteger(row.rows)||row.rows<0||
       typeof row.available!=="boolean"||typeof row.family_count!=="number"||!str(row.family_count_basis))
      throw Error("六方向计划方向覆盖字段无效："+d);
    if(!row.available&&(!obj(row.gap)||!str(row.gap.reason)))
      throw Error("缺失/不可用方向必须携带精确 gap reason（禁止无原因缺失）："+d);
  }
  const tbStates=["BALANCED","UNBALANCED","MISSING_DIRECTION","UNKNOWN_TOKENS"];
  if(!tbStates.includes(String(r.training_balance_status))||!obj(r.training_balance)||
     r.training_balance.state!==r.training_balance_status)
    throw Error("六方向计划训练均衡状态无效或不一致");
  if(r.training_balance_status==="BALANCED"&&(r.coverage.missing_fit_directions as unknown[]).length>0)
    throw Error("存在缺失 FIT 方向时训练均衡状态不得为 BALANCED");
  if(!obj(r.training_balance.by_direction))throw Error("training_balance.by_direction 缺失");
  if(!obj(r.token_accounting)||!obj(r.fields)||!Array.isArray(r.field_errors)||
     typeof r.plan_coherent!=="boolean"||!str(r.state)||!obj(r.role_partition))
    throw Error("六方向计划字段状态或分词核算结构无效");
  const ex=r.execution;
  if(!obj(ex)||ex.state!=="BLOCKED"||ex.execution_blocked!==true||ex.runnable!==false||ex.training_authorized!==false||
     !Array.isArray(ex.blockers)||!ex.blockers.length||!ex.blockers.every(b=>obj(b)&&str(b.code)&&str(b.reason))||
     !obj(ex.recovery_entrypoint)||!obj(r.recovery_entrypoint))
    throw Error("六方向执行门控必须显式 BLOCKED 并附非空 blockers 与 recovery_entrypoint");
  if(!obj(r.admission)||r.admission.training_authorized!==false)
    throw Error("六方向计划 admission 摘要不得声明 training_authorized");
  return r as unknown as SixDirectionPlanResult;
}

export function parseSixDirectionAdmission(x:unknown,opts?:{projectId?:string;directionContractDigest?:string}):SixDirectionAdmissionResult{
  const r=record(x);
  if(r.scope!=="SCOPED_DIRECTIONAL_TRAINING_ADMISSION"||!hex64(r.receipt_digest)||!hex64(r.direction_contract_digest)||
     !Array.isArray(r.expected_directions)||!r.expected_directions.length||!r.expected_directions.every(str))
    throw Error("六方向准入回执 scope 或摘要无效");
  if(r.training_authorized!==false||r.runnable!==false||r.execution_blocked!==true||r.execution_state!=="BLOCKED"||
     r.sealed_independent_eval_read!==false)
    throw Error("六方向数据准入不得声明训练执行授权（training_authorized/runnable 必须为 false）");
  if(typeof r.admitted!=="boolean"||
     r.data_admission!==((r.admitted&&r.dry_run!==true)?"ADMITTED":"UNKNOWN")||r.decision!==(r.admitted?"ADMITTED":"REJECTED")||
     r.fit_data_admitted!==r.admitted)
    throw Error("六方向准入 admitted/decision/data_admission 标志自相矛盾");
  if(opts?.directionContractDigest&&r.direction_contract_digest!==opts.directionContractDigest)
    throw Error("六方向准入 direction_contract_digest 与所选契约不符");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("六方向准入跨项目引用被拒绝");
  if(!obj(r.by_direction)||!Array.isArray(r.admitted_directions)||!Array.isArray(r.rejected_directions)||!Array.isArray(r.reasons))
    throw Error("六方向准入逐向明细缺失");
  for(const d of r.expected_directions as string[]){
    const e=(r.by_direction as Record<string,unknown>)[d];
    if(!obj(e)||typeof e.admitted!=="boolean"||!Array.isArray(e.reasons)||!e.reasons.every(str))
      throw Error("六方向准入缺少契约方向明细："+d);
    if(e.admitted===false&&!e.reasons.length)
      throw Error("未通过准入的方向必须给出拒绝原因："+d);
    if(e.admitted===true&&!(e.snapshot_verified===true&&e.parquet_verified===true&&e.hmac_verified===true&&e.ledger_clean===true&&e.mapping_verified===true))
      throw Error("admitted=true 必须同时具备快照对齐、Parquet、HMAC 与角色分区账本核验通过标志："+d);
    if(r.admitted===true&&e.admitted!==true)throw Error("存在未通过方向时整体 admitted 不得为 true");
  }
  if(r.admitted===true&&r.rejected_directions.length>0)throw Error("admitted=true 时 rejected_directions 必须为空");
  return r as unknown as SixDirectionAdmissionResult;
}

export function parseSixDirectionAdmissionReceipts(x:unknown,opts?:{projectId?:string}):SixDirectionAdmissionReceipts{
  const r=record(x);
  if(r.scope!=="DIRECTIONAL_ADMISSION_RECEIPTS"||!Array.isArray(r.records)||
     r.runnable!==false||r.training_authorized!==false)
    throw Error("六方向准入回执列表范围无效");
  const pid=opts?.projectId??(typeof r.project_id==="string"?r.project_id:undefined);
  const records=r.records.map(rec=>parseSixDirectionAdmission(rec,{projectId:pid}));
  return {...r,records} as unknown as SixDirectionAdmissionReceipts;
}

export function parseSixDirectionComparison(x:unknown,opts?:{projectId?:string;directionContractDigest?:string}):SixDirectionComparisonResult{
  const r=record(x);
  if(r.scope!=="SIX_DIRECTION_COMPARISON"||!hex64(r.report_digest)||!hex64(r.direction_contract_digest))
    throw Error("六方向比较 scope 或摘要无效");
  if(r.training_authorized!==false||r.runnable!==false||r.adoption!=="NOT_DETERMINED"||
     r.scientific_adoption!=="NOT_DETERMINED"||r.adoption_status!=="NOT_DETERMINED"||
     r.sealed_independent_eval_read!==false||r.includes_reference_text!==false||
     r.real_training_evidence!==false||r.synthetic_contract_only!==true||
     r.execution_state!=="BLOCKED")
    throw Error("六方向比较必须保持候选契约证据范围（synthetic_contract_only=true、无训练/采纳授权、执行 BLOCKED）");
  if(opts?.directionContractDigest&&r.direction_contract_digest!==opts.directionContractDigest)
    throw Error("六方向比较 direction_contract_digest 与所选契约不符");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("六方向比较跨项目引用被拒绝");
  if(!Array.isArray(r.expected_directions)||!r.expected_directions.length||!r.expected_directions.every(str)||
     !Array.isArray(r.missing_directions)||!Array.isArray(r.incomparable_directions)||
     !Array.isArray(r.regressed_directions)||!Array.isArray(r.status_flags)||!Array.isArray(r.unmeasured))
    throw Error("六方向比较方向清单字段无效");
  if(!["UNEVALUATED","POSITIVE","NEGATIVE","MIXED","INCOMPARABLE"].includes(String(r.quality_status))||
     !["UNEVALUATED","PARTIAL","EVALUATED"].includes(String(r.evaluation_status))||
     typeof r.coverage_complete!=="boolean")
    throw Error("六方向比较状态枚举无效");
  if(!obj(r.directions)||!obj(r.pairs)||!obj(r.migration)||!obj(r.resources_summary)||
     !obj(r.retention)||!obj(r.second_x)||!obj(r.arms)||!obj(r.execution))
    throw Error("六方向比较结构不完整");
  if(!["BALANCED","UNBALANCED","MISSING_DIRECTION","UNKNOWN_TOKENS","NOT_ASSESSED"].includes(String(r.training_balance_status))||
     !obj(r.training_balance)||r.training_balance.state!==r.training_balance_status)
    throw Error("实际训练均衡状态必须显式且与 training_balance.state 一致（从未训练报告只能 NOT_ASSESSED）");
  if(r.synthetic_contract_only===true&&r.training_balance_status==="BALANCED")
    throw Error("契约/合成比较不得将实际训练混合标为 BALANCED（计划均衡须单独标注）");
  if(r.training_balance_status==="BALANCED"&&
     (typeof r.training_balance.basis!=="string"||!String(r.training_balance.basis).startsWith("ACTUAL_RECEIPT")))
    throw Error("actual training_balance=BALANCED 必须来自实际回执审计而非计划调度");
  for(const arm of ["base","zh_my_specialist","trilingual_candidate"]){
    const a=(r.arms as Record<string,unknown>)[arm];
    if(!obj(a)||typeof a.present!=="boolean"||(a.model_digest!==null&&!hex64(a.model_digest)))
      throw Error("六方向比较缺少臂信息或 model_digest 无效："+arm);
  }
  for(const d of r.expected_directions as string[]){
    const e=(r.directions as Record<string,unknown>)[d];
    if(!obj(e)||!["EVALUATED","MISSING","INCOMPARABLE"].includes(String(e.state))||
       !obj(e.denominators)||!obj(e.comparisons)||!obj(e.chrfpp_strict_corpus))
      throw Error("六方向比较缺少契约方向行或结构无效："+d);
    for(const arm of ["base","zh_my_specialist","trilingual_candidate"]){
      const dn=(e.denominators as Record<string,unknown>)[arm];
      if(dn!==null&&(typeof dn!=="number"||!Number.isInteger(dn)||dn<0))
        throw Error("方向分母必须为非负整数或 null："+d+"/"+arm);
    }
    const cvs=e.comparisons.candidate_vs_specialist;
    if(!obj(cvs))throw Error("缺少 candidate_vs_specialist 配对比较："+d);
    if(e.state!=="EVALUATED"){
      const cAll=e.comparisons as Record<string,unknown>;
      for(const ck of ["candidate_vs_specialist","candidate_vs_base","specialist_vs_base"]){
        const ce=cAll[ck];
        if(obj(ce)&&(ce.delta_corpus_chrfpp!==null||ce.delta_sentence_chrfpp!==null))
          throw Error("非 EVALUATED 配对不得携带 delta 分数（拒绝伪造指标）："+d+"/"+ck);
      }
      if(e.delta_corpus_chrfpp!==null||cvs.delta_corpus_chrfpp!==null||
         e.delta_corpus_chrfpp_vs_specialist!==null||e.delta_corpus_chrfpp_vs_base!==null||
         e.delta_sentence_chrfpp_vs_specialist!==null||e.delta_sentence_chrfpp_vs_base!==null)
        throw Error("非 EVALUATED 方向不得携带 delta 分数（拒绝伪造指标）："+d);
    }
    if(e.state==="MISSING"&&e.regressed!==null)
      throw Error("MISSING 方向 regressed 必须为 null（未知不等于未回退）："+d);
  }
  if(r.coverage_complete===true&&((r.missing_directions as unknown[]).length>0||(r.incomparable_directions as unknown[]).length>0))
    throw Error("coverage_complete=true 与缺失/不可比方向清单矛盾");
  if(r.evaluation_status==="EVALUATED"&&r.coverage_complete!==true)
    throw Error("方向覆盖不完整不得标 EVALUATED");
  if(r.quality_status==="POSITIVE"&&(r.coverage_complete!==true||(r.regressed_directions as unknown[]).length>0))
    throw Error("存在缺失方向或回退方向时 quality_status 不得为 POSITIVE");
  const mig=r.migration as Record<string,unknown>;
  for(const k of ["zh_x","en_x","zh_en"]){
    const g=mig[k];
    if(!obj(g)||!Array.isArray(g.directions)||!obj(g.by_direction)||!Array.isArray(g.regressed_directions))
      throw Error("迁移分组结构无效："+k);
  }
  if(r.second_x.status!=="NOT_TESTED"||r.second_x.extrapolated!==false)
    throw Error("第二种 X 未实测时不得声明支持或外推质量");
  if(!r.unmeasured.includes("SECOND_X_QUALITY_TRANSFER"))
    throw Error("未测项必须显式单列 second-X 质量迁移未测");
  if(!["UNEVALUATED","REPORTED_SEPARATELY"].includes(String(r.retention.state))||r.retention.merged_into_dev_quality!==false)
    throw Error("RETENTION 必须独立报告且不得并入 DEV 质量");
  if(r.execution.state!=="BLOCKED")throw Error("六方向比较 execution 必须 BLOCKED");
  return r as unknown as SixDirectionComparisonResult;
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

// ============================================================================
// R6 06B execution plan & task detail over existing 05C / 06A HTTP endpoints.
// Reuses GET /plans, /plans/{id}, /plans/{id}/runs, /runs/{id},
// /runs/{id}/tasks/{task}, /runs/{id}/logs and POST /runs/{id}/actions plus
// project-scoped diagnostic chats. Never calls environment probes, never grants
// training authority, and applies client redaction in addition to server redaction.
// ============================================================================

export const DAG_REDACTED="***REDACTED***";
const SENSITIVE_KEY_PARTS=[
  "password","passwd","secret","private_key","privatekey","passphrase","api_key","apikey",
  "credential","hmac","token","authorization","cookie","client_secret","access_key",
];
function sensitiveDagKey(key:string):boolean{
  const kl=key.toLowerCase();
  if(kl==="auth"||kl==="pwd"||kl==="bearer")return true;
  return SENSITIVE_KEY_PARTS.some(p=>kl.includes(p));
}
function safeTokenCountKey(key:string):boolean{
  return new Set(["supervised_tokens","max_tokens","token_count","tokens","n_tokens","num_tokens","tokens_used","total_tokens"]).has(key.toLowerCase());
}

/** Redact secrets inside arbitrary log/detail strings (key=value, JSON pairs, bearer, known prefixes, URL userinfo, PEM). */
export function redactLogText(text:string):string{
  let s=text;
  s=s.replace(/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,DAG_REDACTED);
  s=s.replace(/\b(Bearer)\s+[A-Za-z0-9._~+/=-]{4,}/gi,"$1 "+DAG_REDACTED);
  const keyPat="(?:password|passwd|pwd|secret|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|authorization|credential|client[_-]?secret|private[_-]?key|passphrase)";
  s=s.replace(new RegExp("((?:[\"']?)"+keyPat+"(?:[\"']?)\\s*[=:]\\s*)(?:[\"'])([^\"']*)(?:[\"'])","gi"),"$1\""+DAG_REDACTED+"\"");
  s=s.replace(new RegExp("((?:[\"']?)"+keyPat+"(?:[\"']?)\\s*[=:]\\s*)([^\"'\\s,;}&\\]]+)","gi"),"$1"+DAG_REDACTED);
  s=s.replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g,DAG_REDACTED);
  s=s.replace(/\bgh[pousr]_[A-Za-z0-9]{16,}\b/g,DAG_REDACTED);
  s=s.replace(/\bAKIA[0-9A-Z]{16}\b/g,DAG_REDACTED);
  s=s.replace(/\bxox[baprs]-[A-Za-z0-9-]{10,}\b/g,DAG_REDACTED);
  s=s.replace(/([a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^:/\s@]+:)[^@\s/]+(@)/g,"$1"+DAG_REDACTED+"$2");
  return s;
}

/** Deep clone with key-based and string-pattern redaction; never mutates input. */
export function redactSecrets(value:unknown,depth=0):unknown{
  if(depth>20)return null;
  if(typeof value==="string")return redactLogText(value);
  if(Array.isArray(value))return value.map(v=>redactSecrets(v,depth+1));
  if(obj(value)){
    const out:Record<string,unknown>={};
    for(const [k,v] of Object.entries(value)){
      if(sensitiveDagKey(k)&&!(safeTokenCountKey(k)&&(typeof v==="number"||v===null)))out[k]=DAG_REDACTED;
      else out[k]=redactSecrets(v,depth+1);
    }
    return out;
  }
  return value;
}

export interface DagTaskAttempt{
  attempt_id:string|null;attempt:number;task_id:string;status:string;
  worker_generation:number|null;lease_generation:number|null;resource_kind:string|null;
  input_digest:string|null;output_digest:string|null;receipt_digest:string|null;
  artifact_path:string|null;error_type:string|null;error_detail:string|null;
  started_at:number|null;finished_at:number|null;expires_at:number|null;
}
export interface DagTaskSummary{
  id:string;task_id:string;position:number;kind:string;capability:string|null;status:string;
  attempt:number;lease_generation:number|null;receipt_digest:string|null;
  outputs:unknown;output:Record<string,unknown>|null;code:string|null;
  policy_skip:boolean;succeeded:boolean;skip_reason:string|null;block_reason:string|null;wait_reason:string|null;
  handoff_id:string|null;human_gate:boolean;dependencies:string[];dependents:string[];
  required_parents:string[]|null;conditional_parents:string[]|null;
  terminal:boolean;attempts:DagTaskAttempt[];training_authorized:false;
}
export interface DagStageReceipt{stage_id:string;task_id?:string;attempt?:number;receipt:Record<string,unknown>}
export interface DagRunEvent{sequence:number;kind:string;detail:Record<string,unknown>}
export interface DagRunView{
  id:string;run_id:string;project_id:string;state:string;detail:string;plan_id:string;
  plan_digest:string;plan_revision_id:string|null;intent_run_id:string|null;preflight_digest:string|null;
  request_key:string;generation:number;terminal:boolean;recovery_required:boolean;cancel_requested:boolean;
  pause_requested:boolean;waiting_external:boolean;outcome:string|null;park_reason:string|null;
  cursor:unknown;cursor_digest:string|null;
  tasks:DagTaskSummary[];task_counts:Record<string,number>;stages:DagStageReceipt[];
  handoffs:Record<string,unknown>[];events:DagRunEvent[];available_actions:string[];
  progress:Record<string,unknown>|null;completed:number;total:number|null;next:string|null;
  execution_mode:string|null;cpu_engineering:boolean;gpu_allocated:boolean;
  owner:string|null;expires:number|null;created_at?:number;namespace:string|null;scope:string|null;
  training_authorized:false;runnable:false;action_result?:unknown;[key:string]:unknown;
}
export interface DagRunList{items:DagRunView[];next:string|null;project_id:string;plan_id:string}
export interface DagPlanSummary{
  plan_id:string;plan_digest:string;revision:number;state:string;task_type:string|null;project_id:string;
}
export interface DagPlanList{items:DagPlanSummary[];next:string|null;project_id:string}
export interface DagGraphNode{
  id:string;label:string;kind:string;capability:string|null;
  upstream:string[];downstream:string[];required_parents:string[]|null;conditional_parents:string[]|null;
  parameters:unknown;input_refs:unknown;bound_inputs:unknown;raw:Record<string,unknown>;
}
export interface DagPlanGraph{
  nodes:DagGraphNode[];dependencies:Record<string,string[]>;levels:string[][];
  edges:{from:string;to:string}[];parameters:Record<string,unknown>;raw:Record<string,unknown>;
}
export interface DagPlanDetail{
  project_id:string;plan_id:string;plan_digest:string;revision:number;state:string;task_type:string|null;
  plan:Record<string,unknown>;preflight:Record<string,unknown>|null;graph:DagPlanGraph|null;
  environment:{
    preflight:Record<string,unknown>|null;bindingRef:Record<string,unknown>|null;
    bindingReport:Record<string,unknown>|null;environmentId:string|null;
  };
}
export interface DagLogEntry{sequence:number;kind:string;task_id:string|null;text:string;detail:Record<string,unknown>}
export interface DagLogPage{
  run_id:string;project_id:string;items:DagRunEvent[];logs:DagLogEntry[];
  next:number;next_cursor:number;after:number;has_more:boolean;last_sequence:number;offline:boolean;redacted:boolean;
}
export interface DagTaskDetail{
  run_id:string;project_id:string;plan_digest:string;run_state:string;task_id:string;
  node:Record<string,unknown>;task:Record<string,unknown>;status:string;attempt:number;
  input_refs:unknown;bound_inputs:unknown;parameters:unknown;output:unknown;receipt_digest:string|null;
  upstream:string[];downstream:string[];attempts:DagTaskAttempt[];handoffs:Record<string,unknown>[];
  events:DagRunEvent[];logs:DagLogEntry[];next:number;next_cursor:number;has_more:boolean;after:number;last_sequence:number;
}
export type DagRunAction="pause"|"resume"|"retry"|"cancel"|"human_decision";
export interface DagRunActionInput{
  action:DagRunAction;expected_generation?:number|null;background?:boolean;
  task_id?:string|null;facts?:Record<string,unknown>|null;decision?:unknown;
}
export interface DagDispatchResult{runId:string;state:string;replayed:boolean;raw:Record<string,unknown>}
/** Request-memory-only explicit 06A dispatch input; optional `credential` is sent only in this POST body. */
export interface DagHoldDispatchInput{
  confirmed:boolean;credential?:Record<string,unknown>;background?:boolean;execution_mode?:string;
  facts?:Record<string,unknown>|null;handler_bindings?:Record<string,string>|null;
}
export interface DagDirectDispatchInput extends DagHoldDispatchInput{
  plan_digest:string;preflight_digest:string;confirmation_id:string;request_key:string;
}
export interface DagExecutionClient{
  dagPlans(project:string,opts?:{limit?:number;cursor?:string|null;signal?:AbortSignal}):Promise<DagPlanList>;
  dagPlan(project:string,planId:string,opts?:{revision?:number;signal?:AbortSignal}):Promise<DagPlanDetail>;
  dagPlanRuns(project:string,planId:string,opts?:{limit?:number;cursor?:string|null;signal?:AbortSignal}):Promise<DagRunList>;
  dagDispatchHold(project:string,planId:string,runId:string,input:DagHoldDispatchInput,opts?:{signal?:AbortSignal}):Promise<DagDispatchResult>;
  dagDispatchPlan(project:string,planId:string,input:DagDirectDispatchInput,opts?:{signal?:AbortSignal}):Promise<DagDispatchResult>;
  dagRun(project:string,runId:string,opts?:{signal?:AbortSignal}):Promise<DagRunView>;
  dagTaskDetail(project:string,runId:string,taskId:string,opts?:{attempt?:number|null;after?:number;limit?:number;signal?:AbortSignal}):Promise<DagTaskDetail>;
  dagRunLogs(project:string,runId:string,opts?:{after?:number;limit?:number;taskId?:string|null;attempt?:number|null;signal?:AbortSignal}):Promise<DagLogPage>;
  dagRunAction(project:string,runId:string,input:DagRunActionInput,opts?:{signal?:AbortSignal}):Promise<DagRunView>;
  dagEnvironment(project:string,environmentId:string,opts?:{signal?:AbortSignal}):Promise<Record<string,unknown>>;
  dagChatView(project:string,sessionId:string,opts?:{signal?:AbortSignal}):Promise<ChatView>;
  dagChatSend(project:string,sessionId:string,input:{text:string;refs?:Record<string,unknown>[];request_key?:string},opts?:{signal?:AbortSignal}):Promise<ChatView>;
}

function strList(x:unknown):string[]{
  if(!Array.isArray(x))return [];
  const out:string[]=[];
  for(const v of x){
    const s=typeof v==="string"?v:obj(v)&&typeof v.node==="string"?v.node:null;
    if(s&&!out.includes(s))out.push(s);
  }
  return out;
}
function strOrNull(x:unknown):string|null{return typeof x==="string"?x:null;}
function finiteOrNull(x:unknown):number|null{return typeof x==="number"&&Number.isFinite(x)?x:null;}
function intOr(x:unknown,fallback:number):number{return typeof x==="number"&&Number.isInteger(x)?x:fallback;}
function strMap(x:unknown):Record<string,unknown>{return obj(x)?(redactSecrets(x) as Record<string,unknown>):{};}
function recArray(x:unknown):Record<string,unknown>[]{
  return Array.isArray(x)?x.filter(obj).map(v=>redactSecrets(v) as Record<string,unknown>):[];
}

function parseDagAttempt(a:unknown):DagTaskAttempt{
  const r=obj(a)?a:{};
  return {
    attempt_id:strOrNull(r.attempt_id),attempt:Math.max(0,intOr(r.attempt,0)),task_id:strOrNull(r.task_id)??"",
    status:strOrNull(r.status)??"UNKNOWN",
    worker_generation:finiteOrNull(r.worker_generation),lease_generation:finiteOrNull(r.lease_generation),
    resource_kind:strOrNull(r.resource_kind),input_digest:strOrNull(r.input_digest),output_digest:strOrNull(r.output_digest),
    receipt_digest:strOrNull(r.receipt_digest),artifact_path:strOrNull(r.artifact_path),
    error_type:strOrNull(r.error_type),error_detail:typeof r.error_detail==="string"?redactLogText(r.error_detail):null,
    started_at:finiteOrNull(r.started_at),finished_at:finiteOrNull(r.finished_at),expires_at:finiteOrNull(r.expires_at),
  };
}

function parseDagTaskSummary(t:unknown,index:number):DagTaskSummary{
  if(!obj(t))throw Error("DAG 任务条目不是对象");
  const id=typeof t.task_id==="string"?t.task_id:typeof t.id==="string"?t.id:"";
  const status=typeof t.status==="string"?t.status:"";
  if(!id||!status)throw Error("DAG 任务缺少 task_id 或 status");
  const terminal=typeof t.terminal==="boolean"?t.terminal:["SUCCEEDED","SKIPPED","FAILED","CANCELLED","BLOCKED"].includes(status);
  return {
    id,task_id:id,position:intOr(t.position,index),kind:typeof t.kind==="string"?t.kind:"capability",
    capability:strOrNull(t.capability),status,attempt:Math.max(0,intOr(t.attempt,0)),
    lease_generation:finiteOrNull(t.lease_generation),receipt_digest:strOrNull(t.receipt_digest),
    outputs:redactSecrets(t.outputs??null),output:obj(t.output)?strMap(t.output):null,
    code:strOrNull(t.code),policy_skip:t.policy_skip===true,succeeded:t.succeeded===true||status==="SUCCEEDED",
    skip_reason:typeof t.skip_reason==="string"?redactLogText(t.skip_reason):null,
    block_reason:typeof t.block_reason==="string"?redactLogText(t.block_reason):null,
    wait_reason:typeof t.wait_reason==="string"?redactLogText(t.wait_reason):null,
    handoff_id:strOrNull(t.handoff_id),human_gate:t.human_gate===true,
    dependencies:strList(t.dependencies),dependents:strList(t.dependents),
    required_parents:t.required_parents===null?null:Array.isArray(t.required_parents)?strList(t.required_parents):null,
    conditional_parents:t.conditional_parents===null?null:Array.isArray(t.conditional_parents)?strList(t.conditional_parents):null,
    terminal,attempts:Array.isArray(t.attempts)?t.attempts.map(parseDagAttempt):[],training_authorized:false,
  };
}

function parseRunEvents(x:unknown):DagRunEvent[]{
  if(!Array.isArray(x))return [];
  const out:DagRunEvent[]=[];
  for(const e of x){
    if(!obj(e)||typeof e.sequence!=="number"||!Number.isFinite(e.sequence)||typeof e.kind!=="string")continue;
    out.push({sequence:e.sequence,kind:e.kind,detail:strMap(e.detail)});
  }
  return out.sort((a,b)=>a.sequence-b.sequence);
}

function parseDagLogsFrom(items:DagRunEvent[],rawLogs:unknown):DagLogEntry[]{
  const bySeq=new Map<number,Record<string,unknown>>();
  if(Array.isArray(rawLogs))for(const l of rawLogs)if(obj(l)&&typeof l.sequence==="number")bySeq.set(l.sequence,l);
  return items.map(e=>{
    const l=bySeq.get(e.sequence);
    const tid=obj(e.detail)&&(typeof e.detail.task_id==="string"||typeof e.detail.stage_id==="string")
      ?String(e.detail.task_id??e.detail.stage_id):(l&&typeof l.task_id==="string"?l.task_id:null);
    return {
      sequence:e.sequence,kind:e.kind,task_id:tid,
      text:l&&typeof l.text==="string"?redactLogText(l.text):e.kind,
      detail:e.detail,
    };
  });
}

export function parseDagRunView(x:unknown,opts?:{projectId?:string;runId?:string}):DagRunView{
  const r=record(redactSecrets(x));
  const id=typeof r.id==="string"?r.id:(typeof r.run_id==="string"?r.run_id:"");
  const runId=typeof r.run_id==="string"?r.run_id:id;
  if(!str(id)||!str(runId)||id!==runId)throw Error("DAG 运行 id/run_id 缺失或不一致");
  if(!str(r.project_id))throw Error("DAG 运行缺少 project_id");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("DAG 运行 project_id 与当前项目不符（跨项目拒绝）");
  if(opts?.runId&&id!==opts.runId)throw Error("DAG 运行 run_id 与请求不符");
  if(typeof r.state!=="string"||!r.state.trim())throw Error("DAG 运行 state 无效");
  if(r.training_authorized===true||r.runnable===true)throw Error("DAG 运行包含伪造训练/运行授权");
  if(!Array.isArray(r.tasks))throw Error("该运行不是 06A 持久 DAG 运行（缺少 tasks 数组）");
  const tasks=r.tasks.map((t,i)=>parseDagTaskSummary(t,i));
  const stages: DagStageReceipt[]=Array.isArray(r.stages)?r.stages.filter(s=>obj(s)&&typeof s.stage_id==="string"&&obj(s.receipt)).map(s=>({
    stage_id:String((s as Record<string,unknown>).stage_id),
    task_id:typeof (s as Record<string,unknown>).task_id==="string"?String((s as Record<string,unknown>).task_id):undefined,
    attempt:typeof (s as Record<string,unknown>).attempt==="number"?Number((s as Record<string,unknown>).attempt):undefined,
    receipt:strMap((s as Record<string,unknown>).receipt),
  })):[];
  const terminal=typeof r.terminal==="boolean"?r.terminal:["COMPLETE","FAILED","CANCELLED"].includes(String(r.state));
  const base:Record<string,unknown>={...r};
  return {
    ...base,
    id,run_id:runId,project_id:String(r.project_id),state:String(r.state),
    detail:typeof r.detail==="string"?redactLogText(r.detail):"",
    plan_id:typeof r.plan_id==="string"?r.plan_id:"",
    plan_digest:typeof r.plan_digest==="string"?r.plan_digest:(typeof r.expected_plan_digest==="string"?r.expected_plan_digest:""),
    plan_revision_id:strOrNull(r.plan_revision_id),intent_run_id:strOrNull(r.intent_run_id),
    preflight_digest:strOrNull(r.preflight_digest),request_key:typeof r.request_key==="string"?r.request_key:"",
    generation:Math.max(0,intOr(r.generation,0)),terminal,
    recovery_required:r.recovery_required===true,cancel_requested:r.cancel_requested===true||r.cancel_requested===1,
    pause_requested:r.pause_requested===true,waiting_external:r.waiting_external===true||r.state==="WAITING_EXTERNAL",
    outcome:strOrNull(r.outcome),park_reason:strOrNull(r.park_reason),
    cursor:r.cursor===undefined?null:r.cursor,cursor_digest:strOrNull(r.cursor_digest),
    tasks,task_counts:obj(r.task_counts)?r.task_counts as Record<string,number>:{},
    stages,handoffs:recArray(r.handoffs),events:parseRunEvents(r.events),
    available_actions:strList(r.available_actions),
    progress:obj(r.progress)?strMap(r.progress):null,
    completed:intOr(r.completed,0),total:finiteOrNull(r.total),next:strOrNull(r.next),
    execution_mode:strOrNull(r.execution_mode),cpu_engineering:r.cpu_engineering===true,
    gpu_allocated:r.gpu_allocated===true,owner:strOrNull(r.owner),expires:finiteOrNull(r.expires),
    ...(finiteOrNull(r.created_at)!==null?{created_at:finiteOrNull(r.created_at)!}:{}),
    namespace:strOrNull(r.namespace),scope:strOrNull(r.scope),
    training_authorized:false,runnable:false,
  } as DagRunView;
}

export function parseDagPlanList(x:unknown,projectId:string):DagPlanList{
  const r=record(redactSecrets(x));
  if(r.project_id!==undefined&&r.project_id!==projectId)throw Error("计划列表跨项目拒绝");
  if(!Array.isArray(r.items))throw Error("计划列表缺少 items 数组");
  const items:DagPlanSummary[]=r.items.map(v=>{
    if(!obj(v)||!str(v.plan_id)||!hex64(v.plan_digest))throw Error("计划摘要条目格式无效");
    if(typeof v.revision!=="number"||!Number.isInteger(v.revision)||v.revision<1)throw Error("计划 revision 无效");
    return {
      plan_id:v.plan_id,plan_digest:v.plan_digest,revision:v.revision,
      state:typeof v.state==="string"?v.state:"DRAFT",task_type:strOrNull(v.task_type),
      project_id:typeof v.project_id==="string"?v.project_id:projectId,
    };
  });
  return {items,next:strOrNull(r.next),project_id:projectId};
}

export function parseDagPlanDetail(x:unknown,opts?:{projectId?:string;planId?:string}):DagPlanDetail{
  const r=record(redactSecrets(x));
  if(!str(r.project_id)||!str(r.plan_id)||!hex64(r.plan_digest)||!obj(r.plan))throw Error("计划详情格式无效");
  if(opts?.projectId&&r.project_id!==opts.projectId)throw Error("计划详情跨项目拒绝");
  if(opts?.planId&&r.plan_id!==opts.planId)throw Error("计划详情 plan_id 与请求不符");
  const plan=strMap(r.plan);
  const preflight=obj(r.preflight)?strMap(r.preflight):null;
  let graph:DagPlanGraph|null=null;
  const g=obj(plan.graph)?plan.graph:null;
  if(g){
    const rawDeps=obj(g.dependencies)?g.dependencies:{};
    const rawNodes=Array.isArray(g.nodes)?g.nodes:[];
    const nodes:DagGraphNode[]=[];
    for(const n of rawNodes){
      if(!obj(n)||!str(n.id))continue;
      const deps=Array.isArray(rawDeps[n.id])?strList(rawDeps[n.id]):
        (n.depends_on?strList(n.depends_on):[...(strList(n.required_parents)),...(strList(n.conditional_parents))]);
      nodes.push({
        id:n.id,label:typeof n.title==="string"&&n.title.trim()?n.title:n.id,
        kind:typeof n.kind==="string"?n.kind:"capability",capability:strOrNull(n.capability),
        upstream:deps,downstream:strList(g.dependents&&obj(g.dependents)?(g.dependents as Record<string,unknown>)[n.id]:undefined),
        required_parents:Array.isArray(n.required_parents)?strList(n.required_parents):null,
        conditional_parents:Array.isArray(n.conditional_parents)?strList(n.conditional_parents):null,
        parameters:redactSecrets(n.parameters??null),input_refs:redactSecrets(n.input_refs??null),
        bound_inputs:redactSecrets(n.bound_inputs??n.inputs??null),raw:strMap(n),
      });
    }
    const depMap:Record<string,string[]>={...Object.fromEntries(Object.entries(rawDeps).map(([k,v])=>[k,strList(v)]))};
    for(const n of nodes)if(!depMap[n.id])depMap[n.id]=n.upstream;
    const levels=Array.isArray(g.levels)?g.levels.map(lv=>strList(lv)).filter(lv=>lv.length>0):[];
    graph={nodes,dependencies:depMap,levels,edges:[],parameters:obj(g.parameters)?strMap(g.parameters):{},raw:strMap(g)};
  }
  const planBindings=obj(plan.bindings)?plan.bindings:{};
  const envPre=obj(preflight?.environment)?preflight!.environment as Record<string,unknown>:null;
  const envReport=obj(preflight?.binding_report)&&obj((preflight!.binding_report as Record<string,unknown>).environment)
    ?(preflight!.binding_report as Record<string,unknown>).environment as Record<string,unknown>:null;
  const envRef=obj(planBindings.environment)?planBindings.environment as Record<string,unknown>:null;
  const envId=(envPre&&typeof envPre.environment_id==="string"?envPre.environment_id:null)
    ??(envRef&&typeof envRef.id==="string"?envRef.id:null);
  return {
    project_id:r.project_id,plan_id:r.plan_id,plan_digest:r.plan_digest,
    revision:intOr(plan.revision,1),state:typeof r.plan.state==="string"?String(r.plan.state):"UNKNOWN",
    task_type:strOrNull(plan.task_type),plan,preflight,graph,
    environment:{preflight:envPre?strMap(envPre):null,bindingRef:envRef?strMap(envRef):null,bindingReport:envReport,environmentId:envId},
  };
}

export function parseDagLogPage(x:unknown,opts:{projectId:string;runId:string;after?:number}):DagLogPage{
  const r=record(redactSecrets(x));
  if(r.project_id!==undefined&&r.project_id!==opts.projectId)throw Error("日志响应跨项目拒绝");
  if(r.run_id!==undefined&&r.run_id!==opts.runId)throw Error("日志响应 run_id 与请求不符");
  const rawItems=Array.isArray(r.items)?r.items:(Array.isArray(r.events)?r.events:[]);
  if(!Array.isArray(r.items)&&!Array.isArray(r.events))throw Error("日志响应缺少 items 数组");
  const items=parseRunEvents(rawItems);
  const logs=parseDagLogsFrom(items,r.logs);
  const after=Math.max(0,intOr(opts.after,0));
  const maxSeq=items.length?items[items.length-1]!.sequence:after;
  const nextRaw=finiteOrNull(r.next_cursor)??finiteOrNull(r.next)??maxSeq;
  const next=Math.max(after,nextRaw,maxSeq);
  const lastSeq=finiteOrNull(r.last_sequence)??next;
  return {
    run_id:opts.runId,project_id:opts.projectId,items,logs,
    next,next_cursor:next,after,has_more:r.has_more===true,last_sequence:lastSeq,
    offline:r.offline===true,redacted:r.redacted===true,
  };
}

export function parseDagTaskDetail(x:unknown,opts:{projectId:string;runId:string;taskId:string;after?:number}):DagTaskDetail{
  const r=record(redactSecrets(x));
  if(r.project_id!==undefined&&r.project_id!==opts.projectId)throw Error("任务详情跨项目拒绝");
  if(r.run_id!==undefined&&r.run_id!==opts.runId)throw Error("任务详情 run_id 与请求不符");
  if(r.task_id!==undefined&&r.task_id!==opts.taskId)throw Error("任务详情 task_id 与请求不符");
  if(!obj(r.task)||!obj(r.node)||typeof r.status!=="string")throw Error("任务详情缺少 task/node/status");
  const after=Math.max(0,intOr(opts.after,0));
  const events=parseRunEvents(r.events);
  const maxSeq=events.length?events[events.length-1]!.sequence:after;
  const nextRaw=finiteOrNull(r.next_cursor)??finiteOrNull(r.next)??maxSeq;
  const next=Math.max(after,nextRaw,maxSeq);
  const upstream=Array.isArray(r.upstream)?strList(r.upstream):strList(r.task.dependencies);
  const downstream=Array.isArray(r.downstream)?strList(r.downstream):strList(r.task.dependents);
  return {
    run_id:opts.runId,project_id:opts.projectId,plan_digest:typeof r.plan_digest==="string"?r.plan_digest:"",
    run_state:typeof r.run_state==="string"?r.run_state:"",task_id:opts.taskId,
    node:strMap(r.node),task:strMap(r.task),status:r.status,attempt:Math.max(0,intOr(r.attempt,0)),
    input_refs:redactSecrets(r.input_refs??null),bound_inputs:redactSecrets(r.bound_inputs??null),
    parameters:redactSecrets(r.parameters??null),output:redactSecrets(r.output??null),receipt_digest:strOrNull(r.receipt_digest),
    upstream,downstream,attempts:Array.isArray(r.attempts)?r.attempts.map(parseDagAttempt):[],handoffs:recArray(r.handoffs),
    events,logs:parseDagLogsFrom(events,r.logs),next,next_cursor:next,has_more:r.has_more===true,after,
    last_sequence:finiteOrNull(r.last_sequence)??next,
  };
}

// ----- Stable list ordering: created_at DESC, then ID DESC on ties -----

export function runCreatedAtValue(x:unknown):number|null{
  if(!obj(x))return null;
  const raw=x.created_at??x.createdAt;
  if(typeof raw==="number"&&Number.isFinite(raw))return raw;
  if(typeof raw==="string"&&raw.trim()){
    const n=Number(raw);
    if(Number.isFinite(n))return n;
    const t=Date.parse(raw);
    if(Number.isFinite(t))return t;
  }
  return null;
}
function runIdValue(x:unknown):string{
  if(!obj(x))return "";
  if(typeof x.id==="string")return x.id;
  if(typeof x.run_id==="string")return x.run_id;
  return "";
}
/** Pure comparator: created_at DESC; equal timestamps -> ID DESC (code-unit deterministic). */
export function compareCreatedAtThenIdDesc(a:unknown,b:unknown):number{
  const ta=runCreatedAtValue(a),tb=runCreatedAtValue(b);
  if(ta!==null&&tb!==null&&ta!==tb)return tb>ta?1:-1;
  const ia=runIdValue(a),ib=runIdValue(b);
  return ia>ib?-1:ia<ib?1:0;
}
/**
 * Sort runs by created_at DESC and ID DESC. When the server list omits created_at
 * (06A run summary view), preserve the authoritative server keyset order
 * (which is already ORDER BY created_at DESC, run_id DESC).
 */
export function sortPlanRunsDesc<T>(items:readonly T[]):T[]{
  return items.map((item,index)=>({item,index})).sort((a,b)=>{
    const ta=runCreatedAtValue(a.item),tb=runCreatedAtValue(b.item);
    if(ta!==null&&tb!==null){
      if(ta!==tb)return tb>ta?1:-1;
      const c=compareCreatedAtThenIdDesc(a.item,b.item);
      return c!==0?c:a.index-b.index;
    }
    return a.index-b.index;
  }).map(x=>x.item);
}

// ----- Deep links (compatible with parseStudioRoute: modern #/projects/{pid}/plans/... and legacy) -----

export interface ExecutionDeepLink{
  projectId:string|null;planId:string|null;runId:string|null;taskId:string|null;attempt:number|null;
}
function cleanLinkId(v:string|null|undefined):string|null{
  if(typeof v!=="string")return null;
  const s=v.trim();
  if(!s||s.length>200||/[\u0000-\u001f]/.test(s))return null;
  return s;
}
function positiveIntText(v:string|null|undefined):number|null{
  if(!v||!/^[0-9]+$/.test(v))return null;
  const n=Number(v);
  return Number.isSafeInteger(n)&&n>=1?n:null;
}
function safeDecode(s:string):string{try{return decodeURIComponent(s);}catch{return s;}}

export function parseExecutionDeepLink(input:{hash?:string;search?:string}|string):ExecutionDeepLink{
  let hash="",search="";
  if(typeof input==="string"){
    const raw=input.trim();
    if(raw.includes("://")){
      try{const u=new URL(raw);hash=u.hash;search=u.search;}catch{hash=raw;}
    }else if(raw.startsWith("#")){hash=raw;}
    else if(raw.startsWith("?")){search=raw;}
    else if(raw.includes("#")){
      const i=raw.indexOf("#");
      const before=raw.slice(0,i),qi=before.indexOf("?");
      search=qi>=0?before.slice(qi):"";hash=raw.slice(i);
    }else if(raw.includes("=")){search="?"+raw;}
    else{hash=raw;}
  }else{hash=input.hash??"";search=input.search??"";}

  const hi=hash.indexOf("?");
  const hashPath=hi>=0?hash.slice(0,hi):hash;
  const hashQuery=hi>=0?hash.slice(hi+1):"";
  const params=new URLSearchParams();
  const addParams=(s:string)=>{new URLSearchParams(s.replace(/^\?/,"")).forEach((v,k)=>{params.append(k,v);});};
  addParams(hashQuery);
  addParams(search);
  // Explicit URL search params take precedence over hash query params.
  const q=(keys:string[]):string|null=>{
    for(const k of keys){const vals=params.getAll(k);for(const v of vals)if(v.trim())return v;}
    return null;
  };

  const parts=hashPath.replace(/^#\/?/,"").split("/").filter(Boolean).map(safeDecode);
  let projectId:string|null=null,planId:string|null=null,runId:string|null=null,taskId:string|null=null,attempt:number|null=null;
  let rest:string[]=[];
  if(parts[0]==="projects"&&parts[2]==="plans"){
    projectId=cleanLinkId(parts[1]);rest=parts.slice(3);
  }else if(parts[0]==="runs"&&parts.length>=2){
    projectId=cleanLinkId(parts[1]);rest=parts.slice(2);
  }else if(parts[0]==="legacy"&&parts[1]==="runs"){
    projectId=cleanLinkId(parts[2]);rest=parts.slice(3);
  }
  let i=0,firstPlain=true;
  while(i<rest.length){
    const seg=rest[i]!;
    if(seg==="runs"&&rest[i+1]){runId=cleanLinkId(rest[i+1]);i+=2;continue;}
    if(seg==="tasks"&&rest[i+1]){taskId=cleanLinkId(rest[i+1]);i+=2;continue;}
    if(seg==="plan"&&rest[i+1]){planId=cleanLinkId(rest[i+1]);i+=2;continue;}
    if(seg==="plans"&&rest[i+1]){planId=cleanLinkId(rest[i+1]);i+=2;continue;}
    if(seg==="attempt"&&rest[i+1]){attempt=positiveIntText(rest[i+1]);i+=2;continue;}
    if(firstPlain){planId=cleanLinkId(seg);firstPlain=false;}
    i++;
  }

  projectId=cleanLinkId(q(["project","projectId","project_id"])??projectId);
  planId=cleanLinkId(q(["planId","plan_id","plan"])??planId);
  runId=cleanLinkId(q(["runId","run_id","run"])??runId);
  taskId=cleanLinkId(q(["taskId","task_id","task"])??taskId);
  const qa=q(["attempt"]);
  if(qa!==null)attempt=positiveIntText(qa);
  return {projectId,planId,runId,taskId,attempt};
}

export function buildExecutionDeepLink(
  target:{projectId:string;planId?:string|null;runId?:string|null;taskId?:string|null;attempt?:number|null},
  opts?:{basePath?:string;legacy?:boolean},
):string{
  const pid=encodeURIComponent(target.projectId);
  if(opts?.legacy){
    const p=new URLSearchParams();
    p.set("page","runs");p.set("project",target.projectId);
    if(target.planId)p.set("planId",target.planId);
    if(target.runId)p.set("runId",target.runId);
    if(target.taskId)p.set("taskId",target.taskId);
    if(typeof target.attempt==="number"&&target.attempt>=1)p.set("attempt",String(target.attempt));
    return `${opts.basePath??""}?${p.toString()}#/legacy/runs/${pid}`;
  }
  let hash=`#/projects/${pid}/plans`;
  if(target.planId)hash+=`/${encodeURIComponent(target.planId)}`;
  if(target.runId)hash+=`/runs/${encodeURIComponent(target.runId)}`;
  if(target.taskId)hash+=`/tasks/${encodeURIComponent(target.taskId)}`;
  if(typeof target.attempt==="number"&&Number.isInteger(target.attempt)&&target.attempt>=1)hash+=`/attempt/${target.attempt}`;
  const base=(opts?.basePath??"").split("?")[0]??"";
  return `${base}${hash}`;
}

/** Deterministic chat session id matching backend [A-Za-z][A-Za-z0-9_-]{0,63}. */
export function diagnosticSessionId(scope:{planId?:string|null;runId?:string|null;taskId?:string|null}):string{
  const seed=JSON.stringify([scope.planId??"",scope.runId??"",scope.taskId??""]);
  let h1=0x811c9dc5,h2=0x01000193;
  for(let i=0;i<seed.length;i++){
    const c=seed.charCodeAt(i);
    h1=Math.imul(h1^c,0x01000193)>>>0;
    h2=Math.imul(h2^((c+i)&0xff),0x85ebca6b)>>>0;
  }
  const raw=(scope.taskId||scope.runId||scope.planId||"plan").replace(/[^A-Za-z0-9_-]/g,"").slice(0,20);
  const prefix=raw&&/^[A-Za-z]/.test(raw)?raw:"s"+raw;
  return `diag-${prefix}-${(h1>>>0).toString(16).padStart(8,"0")}${(h2>>>0).toString(16).slice(0,4)}`.slice(0,64);
}

export function isDagOfflineError(e:unknown):boolean{
  if(e instanceof StudioHttpError)return e.status===0||e.status>=500;
  if(e instanceof Error&&e.name==="AbortError")return false;
  return true;
}

function validateDagDispatchModeAndBindings(input:{execution_mode?:string;handler_bindings?:Record<string,string>|null}):void{
  const mode=input.execution_mode??"cpu_engineering";
  if(mode!=="cpu_engineering"&&mode!=="native_hf")throw Error("execution_mode 仅允许 cpu_engineering 或 native_hf（gpu_training 拒绝）");
  if(input.handler_bindings===undefined||input.handler_bindings===null){
    if(mode==="native_hf")throw Error("native_hf 派发必须显式提供非空 handler_bindings");
    return;
  }
  if(typeof input.handler_bindings!=="object"||Array.isArray(input.handler_bindings))
    throw Error("handler_bindings 必须是字符串注册名映射");
  const entries=Object.entries(input.handler_bindings);
  if(mode==="native_hf"&&entries.length===0)throw Error("native_hf 派发必须显式提供非空 handler_bindings");
  const allowed=mode==="native_hf"
    ?["native_hf.train","r41.d1.mine_fit_errors","r41.d2.preference_pair"]
    :["engineering.pass","engineering.merge","engineering.cpu_scripted"];
  for(const [k,v] of entries){
    if(!k.trim()||k.length>200||k==="__proto__"||k==="constructor"||k==="prototype"||typeof v!=="string"||!allowed.includes(v))
      throw Error(`handler_bindings 与 execution_mode=${mode} 不匹配（仅允许 ${allowed.join("/")} 字符串注册名）`);
  }
}

export function createDagExecutionClient(fetcher?:typeof fetch):DagExecutionClient{
  const doFetch:typeof fetch=fetcher??((input,init)=>fetch(input,init));
  async function request(path:string,opts:{method?:"GET"|"POST";body?:unknown;signal?:AbortSignal}={}):Promise<unknown>{
    const method=opts.method??"GET";
    const init:RequestInit={method,headers:{Accept:"application/json",...(method==="POST"?{"Content-Type":"application/json"}:{})},
      ...(opts.signal?{signal:opts.signal}:{})};
    if(method==="POST")init.body=JSON.stringify(opts.body??{});
    let response:Response;
    try{response=await doFetch("/api/v1"+path,init);}
    catch(e){
      if(opts.signal?.aborted||(e instanceof Error&&e.name==="AbortError"))throw e;
      throw new StudioHttpError("网络连接中断（无法到达本地 API）："+redactLogText(e instanceof Error?e.message:String(e)),0);
    }
    const ct=response.headers.get("content-type")??"";
    if(!ct.includes("application/json")){
      throw new StudioHttpError("应用服务未返回 JSON（HTTP "+response.status+"，可能已离线或被代理断开）",
        response.ok?0:response.status);
    }
    const result:unknown=await response.json();
    if(!response.ok){
      const r=obj(result)?result:{};
      const detail=r.detail;
      let msg=typeof detail==="string"?redactLogText(detail):detail!==undefined?redactLogText(JSON.stringify(detail)):"请求未通过";
      const reasons=Array.isArray(r.reasons)?r.reasons:(obj(detail)&&Array.isArray(detail.reasons)?detail.reasons:[]);
      if(reasons.length)msg+=`（${reasons.map(String).map(redactLogText).join("；")}）`;
      throw new StudioHttpError("HTTP "+response.status+"："+msg,response.status,extractStudioFieldErrors(result));
    }
    return result;
  }
  const pb=(project:string)=>"/projects/"+enc(project);
  const rb=(project:string,runId:string)=>pb(project)+"/runs/"+enc(runId);
  const qs=(entries:Array<[string,string|number|null|undefined]>):string=>{
    const p=new URLSearchParams();
    for(const [k,v] of entries)if(v!==null&&v!==undefined&&v!=="")p.set(k,String(v));
    const s=p.toString();
    return s?"?"+s:"";
  };
  return {
    dagPlans:async(project,opts)=>{
      const r=await request(pb(project)+"/plans"+qs([["limit",opts?.limit??50],["cursor",opts?.cursor??null]]),{signal:opts?.signal});
      return parseDagPlanList(r,project);
    },
    dagPlan:async(project,planId,opts)=>{
      if(!str(planId))throw Error("planId 不能为空");
      const r=await request(pb(project)+"/plans/"+enc(planId)+qs([["revision",opts?.revision??null]]),{signal:opts?.signal});
      return parseDagPlanDetail(r,{projectId:project});
    },
    dagPlanRuns:async(project,planId,opts)=>{
      if(!str(planId))throw Error("planId 不能为空");
      const r=await request(pb(project)+"/plans/"+enc(planId)+"/runs"+qs([["limit",opts?.limit??50],["cursor",opts?.cursor??null]]),{signal:opts?.signal});
      const raw=record(redactSecrets(r));
      if(raw.project_id!==undefined&&raw.project_id!==project)throw Error("计划运行列表跨项目拒绝");
      if(!Array.isArray(raw.items))throw Error("计划运行列表缺少 items");
      const items=sortPlanRunsDesc(raw.items.map(v=>parseDagRunView(v,{projectId:project})));
      return {items,next:strOrNull(raw.next),project_id:project,plan_id:typeof raw.plan_id==="string"?raw.plan_id:planId};
    },
    dagDispatchHold:async(project,planId,runId,input,opts)=>{
      if(!str(project)||!str(planId)||!str(runId))throw Error("dispatch project/planId/runId 不能为空");
      validateDagDispatchModeAndBindings(input);
      const body:Record<string,unknown>={confirmed:input.confirmed===true};
      if(input.background!==undefined)body.background=input.background===true;
      if(input.execution_mode!==undefined)body.execution_mode=input.execution_mode;
      if(input.facts!==undefined&&input.facts!==null)body.facts=input.facts;
      if(input.handler_bindings)body.handler_bindings=input.handler_bindings;
      if(input.credential)body.credential=input.credential;
      const r=record(redactSecrets(await request(pb(project)+"/plans/"+enc(planId)+"/runs/"+enc(runId)+"/dispatch",{method:"POST",body,signal:opts?.signal})));
      const runIdOut=typeof r.run_id==="string"?r.run_id:(typeof r.id==="string"?r.id:"");
      if(!runIdOut)throw Error("显式 dispatch 响应缺少 run_id");
      return {runId:runIdOut,state:strOrNull(r.state)??"QUEUED",replayed:r.replayed===true,raw:r};
    },
    dagDispatchPlan:async(project,planId,input,opts)=>{
      if(!str(project)||!str(planId))throw Error("direct dispatch project/planId 不能为空");
      validateDagDispatchModeAndBindings(input);
      if(!str(input.plan_digest)||!str(input.preflight_digest)||!str(input.confirmation_id)||!str(input.request_key))
        throw Error("直接派发缺少必填摘要或 request_key/confirmation_id");
      const body:Record<string,unknown>={
        plan_digest:input.plan_digest,preflight_digest:input.preflight_digest,
        confirmation_id:input.confirmation_id,request_key:input.request_key,confirmed:input.confirmed===true};
      if(input.background!==undefined)body.background=input.background===true;
      if(input.execution_mode!==undefined)body.execution_mode=input.execution_mode;
      if(input.facts!==undefined&&input.facts!==null)body.facts=input.facts;
      if(input.handler_bindings)body.handler_bindings=input.handler_bindings;
      if(input.credential)body.credential=input.credential;
      const r=record(redactSecrets(await request(pb(project)+"/plans/"+enc(planId)+"/dispatch",{method:"POST",body,signal:opts?.signal})));
      const runIdOut=typeof r.run_id==="string"?r.run_id:(typeof r.id==="string"?r.id:"");
      if(!runIdOut)throw Error("直接 dispatch 响应缺少 run_id");
      return {runId:runIdOut,state:strOrNull(r.state)??"QUEUED",replayed:r.replayed===true,raw:r};
    },
    dagRun:async(project,runId,opts)=>{
      if(!str(runId))throw Error("runId 不能为空");
      const r=await request(rb(project,runId),{signal:opts?.signal});
      return parseDagRunView(r,{projectId:project,runId});
    },
    dagTaskDetail:async(project,runId,taskId,opts)=>{
      if(!str(runId)||!str(taskId))throw Error("runId/taskId 不能为空");
      const after=Math.max(0,intOr(opts?.after,0));
      const r=await request(rb(project,runId)+"/tasks/"+enc(taskId)+
        qs([["attempt",opts?.attempt??null],["after",after],["limit",opts?.limit??50]]),{signal:opts?.signal});
      return parseDagTaskDetail(r,{projectId:project,runId,taskId,after});
    },
    dagRunLogs:async(project,runId,opts)=>{
      if(!str(runId))throw Error("runId 不能为空");
      const after=Math.max(0,intOr(opts?.after,0));
      const r=await request(rb(project,runId)+"/logs"+
        qs([["after",after],["limit",opts?.limit??100],["task_id",opts?.taskId??null],["attempt",opts?.attempt??null]]),{signal:opts?.signal});
      return parseDagLogPage(r,{projectId:project,runId,after});
    },
    dagRunAction:async(project,runId,input,opts)=>{
      if(!str(runId)||!["pause","resume","retry","cancel","human_decision"].includes(input.action))throw Error("运行 action 参数无效");
      const body:Record<string,unknown>={action:input.action,background:input.background!==false};
      if(typeof input.expected_generation==="number")body.expected_generation=input.expected_generation;
      if(input.task_id)body.task_id=input.task_id;
      if(input.facts)body.facts=redactSecrets(input.facts);
      if(input.decision!==undefined)body.decision=redactSecrets(input.decision);
      const r=await request(rb(project,runId)+"/actions",{method:"POST",body,signal:opts?.signal});
      return parseDagRunView(r,{projectId:project,runId});
    },
    dagEnvironment:async(project,environmentId,opts)=>{
      if(!str(environmentId))throw Error("environment_id 不能为空");
      const r=record(redactSecrets(await request(pb(project)+"/environments/"+enc(environmentId),{signal:opts?.signal})));
      if(typeof r.project_id==="string"&&r.project_id!==project)throw Error("环境详情跨项目拒绝");
      return r;
    },
    dagChatView:async(project,sessionId,opts)=>{
      const r=redactSecrets(await request(pb(project)+"/chats/"+enc(sessionId)+"/messages",{signal:opts?.signal}));
      const v=parseChatView(r);
      if(v.project_id!==project||v.session_id!==sessionId)throw Error("诊断对话响应身份不符");
      return v;
    },
    dagChatSend:async(project,sessionId,input,opts)=>{
      const text=redactLogText(input.text??"").trim();
      if(!text)throw Error("诊断消息不能为空");
      const body={intent:"diagnostic",refs:input.refs??[],text,
        request_key:input.request_key||(globalThis.crypto?.randomUUID?.()??("diag-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,10)))};
      const r=redactSecrets(await request(pb(project)+"/chats/"+enc(sessionId)+"/messages",{method:"POST",body,signal:opts?.signal}));
      const v=parseChatView(r);
      if(v.project_id!==project||v.session_id!==sessionId)throw Error("诊断对话响应身份不符");
      return v;
    },
  };
}
