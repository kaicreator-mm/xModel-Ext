/**
 * R6 03D GenerationStudio dataset-page integration tests (frontend).
 *
 * Uses deterministic mocked fetch responses and static markup rendering only:
 * no live HTTP server, no paid network calls, no GPU. Verifies ToolClient route
 * mapping and candidate-only guards, Chat CONFIRMED planning precondition,
 * allSettled partial-refresh resilience, failure/complete labelling, and panel
 * integration on the formal DatasetRegistryPanel.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {
  StudioHttpError,parseGenerationStudioRunView,parseGenerationStudioTemplateDetail,toolClient,
} from "../../../apps/web/src/api.ts";
import type {ChatView,GenerationStudioRunView,ToolClient} from "../../../apps/web/src/api.ts";
import {
  DatasetRegistryPanel,buildGenerationProposal,canPlanFromChatDraft,candidatePublicationBadge,
  defaultGenerationForm,defaultGenerationRunKey,isCompletePublishedCandidate,settleStudioListSlices,
  shortStudioDigest,studioRunStateLabel,
} from "../../../apps/web/src/DatasetRegistryPanel.tsx";

const webRequire=createRequire(new URL("../../../apps/web/package.json",import.meta.url));
const React=webRequire("react") as typeof import("react");
const {renderToStaticMarkup}=webRequire("react-dom/server") as typeof import("react-dom/server");

const H1="a".repeat(64);
const H2="b".repeat(64);
const H3="c".repeat(64);
const PID="proj_03d";

function tplDetailPayload(overrides:Record<string,unknown>={}):Record<string,unknown>{
  const tpl={template_id:"clinicGen",digest:H1,kind:"translation",teacher:{allow_remote:false},
             batches:[{id:"b000",count:2}],pilot:{enabled:true},training_authorized:false};
  return {
    scope:"GENERATION_TEMPLATE_DETAIL",project_id:PID,template_id:"clinicGen",revision:1,
    digest:H1,template_digest:H1,dag_digest:H2,
    template:tpl,
    summary:{template_id:"clinicGen",revision:1,title:"clinicGen",kind:"translation",direction:"zh-my",
             total_count:4,batch_count:2,pilot:{enabled:true},batching:{},
             teacher:{kind:"hosted",provider:"deepseek",model:"deepseek-flash",allow_remote:false},
             digest:H1,template_digest:H1,dag_digest:H2,ref:{},created_at:"2026-12-26T00:00:00Z",source:null,
             training_authorized:false,data_admission:"UNKNOWN",runnable:false},
    validation:{valid:true,validation_scope:"GENERATION_TEMPLATE_DAG",dag_digest:H2,diagnostics:[],
                errors:0,warnings:0,batch_count:2,pilot_batch_count:1,training_authorized:false,runnable:false},
    preview:{},source:{kind:"FORM_PROPOSAL"},source_version_id:null,created_at:"2026-12-26T00:00:00Z",
    training_authorized:false,data_admission:"UNKNOWN",runnable:false,autostart:false,
    ...overrides,
  };
}

function runPayload(overrides:Record<string,unknown>={}):Record<string,unknown>{
  return {
    scope:"GENERATION_STUDIO_RUN",project_id:PID,run_id:H3,run_key:"run-a",mode:"batch",
    state:"COMPLETE",studio_state:"COMPLETE",hold:false,executed:true,replayed:false,
    production_deferred:false,failed_stage:null,failed_batches:[],cancel_reason:null,
    template_id:"clinicGen",template_revision:1,template_digest:H1,dag_digest:H2,
    attempt:1,pilot:{enabled:false,state:"DISABLED"},batches:[{id:"b000",state:"COMPLETE"}],
    review:{semantic_quality:"NOT_EVALUATED"},
    candidate:{complete:true,published:true,state:"COMPLETE",rows:4,target_rows:4},
    version_id:H3,typed_ref:{version_id:H3},provenance:{teacher:{kind:"offline"}},
    local_teacher:{configured:true,kind:"offline",model_id:"local-teacher",subject:H1,route_digest:H2,
                   adapter_version:"v1",reason_code:null},
    attempts:[{n:1,state:"COMPLETE",project_id:PID}],batch_attempts:[{batch_id:"b000"}],candidates:[{version_id:H3}],
    training_authorized:false,data_admission:"UNKNOWN",runnable:false,
    ...overrides,
  };
}

test("form proposal builder produces bounded non-authority generation proposal",()=>{
  const f=defaultGenerationForm();
  const p=buildGenerationProposal({...f,count:500,batchSize:99,pilotCount:99,maxNewTokens:99999});
  assert.equal(p.kind,"translation");
  assert.equal(p.direction,"zh-my");
  assert.equal(p.count,80);
  assert.deepEqual(p.batching,{batch_size:8,max_new_tokens:4096});
  const pilot=p.pilot as Record<string,unknown>;
  assert.equal(pilot.batch_size,8);
  assert.equal(pilot.include_in_candidate,false);
  for(const k of ["execute","autostart","run_id","training_authorized","runnable","api_key"])assert.equal(k in p,false);

  const inst=buildGenerationProposal({...f,kind:"instruction"});
  assert.equal("direction" in inst,false);
  assert.equal(defaultGenerationRunKey({template_id:"clinicGen",revision:3}),"clinicGen-r3");
  assert.equal(shortStudioDigest(H1,10),H1.slice(0,10));
});

test("run status labels clearly separate failure, pilot pause, hold and complete",()=>{
  const states=["COMPLETE","FAILED","PILOT_FAILED","PAUSED_AFTER_PILOT","HOLD","CANCELLED"].map(state=>
    studioRunStateLabel({state,production_deferred:state==="PAUSED_AFTER_PILOT"}));
  assert.equal(new Set(states).size,6,"each distinct state must have a distinct label");
  assert.match(studioRunStateLabel({state:"PAUSED_AFTER_PILOT",production_deferred:true}),/试产通过/);
  assert.match(studioRunStateLabel({state:"FAILED",production_deferred:false}),/失败/);
  assert.match(studioRunStateLabel({state:"HOLD",production_deferred:false}),/HOLD/);
  assert.doesNotMatch(studioRunStateLabel({state:"FAILED",production_deferred:false}),/完成/);
});

test("Chat CONFIRMED precondition helper gates only confirmed data/generation drafts",()=>{
  const base:ChatView={project_id:PID,session_id:"s1",messages:[],warning:null,execution_started:false,training_authorized:false,
    draft:{project_id:PID,id:"s1",session_id:"s1",revision:2,parent_digest:H2,digest:H1,intent:"data",
           proposal:{brief:"x"},refs:[],state:"DRAFT",source:"MANUAL",created_at:"t"}};
  assert.equal(canPlanFromChatDraft(base,"s1"),false);
  assert.equal(canPlanFromChatDraft({...base,draft:{...base.draft!,state:"CONFIRMED"}},"s1"),true);
  assert.equal(canPlanFromChatDraft({...base,draft:{...base.draft!,state:"CONFIRMED"}},"other"),false);
  assert.equal(canPlanFromChatDraft({...base,draft:{...base.draft!,state:"CONFIRMED",intent:"objective"}},"s1"),false);
  assert.equal(canPlanFromChatDraft({...base,draft:null},"s1"),false);
});

test("allSettled slice loader keeps healthy slices when one endpoint fails",async()=>{
  const stub={
    generationStudioOverview:async()=>({scope:"GENERATION_STUDIO_OVERVIEW"}) as never,
    generationStudioTemplates:async()=>{throw new Error("templates down 400");},
    generationStudioRuns:async()=>({runs:[{state:"COMPLETE"}]}) as never,
    generationStudioCandidates:async()=>({candidates:[{version_id:H3}]}) as never,
  };
  const r=await settleStudioListSlices(stub,"p");
  assert.equal(r.slices.overview!==undefined,true);
  assert.equal(r.slices.templates,undefined);
  assert.equal(r.slices.runs?.length,1);
  assert.equal(r.slices.candidates?.length,1);
  assert.equal(r.errors.length,1);
  assert.match(r.errors[0],/templates down 400/);
});

test("toolClient maps generation-studio endpoints and rejects forged authority/scope",async()=>{
  const seen:Array<[string,unknown]>=[];
  const c=toolClient(async(url,init)=>{
    seen.push([String(url),init?.body?JSON.parse(String(init.body)):undefined]);
    const u=String(url);
    if(u.endsWith("/messages"))return Response.json({project_id:PID,session_id:"s1",messages:[],draft:null,warning:null,execution_started:false,training_authorized:false});
    if(u.endsWith("/plan"))return Response.json(tplDetailPayload());
    if(u.endsWith("/runs"))return Response.json(runPayload());
    throw new Error("unexpected url "+u);
  });
  await assert.rejects(()=>c.generationStudioPlan(PID,{request_key:"k"}),/Chat 草案或表单/);
  await assert.rejects(()=>c.generationStudioPlan(PID,{request_key:"k",session_id:"s",proposal:{kind:"instruction"}}),/Chat 草案或表单/);

  const d=await c.generationStudioPlan(PID,{request_key:"k1",proposal:{kind:"translation",brief:"b",direction:"zh-my",count:4}});
  assert.equal(d.digest,H1);
  assert.equal(seen[0][0],`/api/v1/projects/${PID}/generation-studio/plan`);

  const cv=await c.generationStudioChatView(PID,"s1");
  assert.equal(cv.session_id,"s1");
  assert.equal(seen[1][0],`/api/v1/projects/${PID}/chats/s1/messages`);
  assert.equal(seen[1][1],undefined);

  const r=await c.generationStudioExecute(PID,{template_id:"clinicGen",expected_template_digest:H1,run_key:"run-a",
    request_key:"e1",mode:"batch",approved:true,allow_remote:false});
  assert.equal(r.state,"COMPLETE");
  assert.equal(seen[2][0],`/api/v1/projects/${PID}/generation-studio/runs`);

  const forgedAuthority=toolClient(async()=>Response.json(tplDetailPayload({training_authorized:true})));
  await assert.rejects(()=>forgedAuthority.generationStudioPlan(PID,{request_key:"k",proposal:{kind:"instruction",brief:"b"}}),/范围|摘要/);
  const wrongProject=toolClient(async()=>Response.json(tplDetailPayload({project_id:"other"})));
  await assert.rejects(()=>wrongProject.generationStudioPlan(PID,{request_key:"k",proposal:{kind:"instruction",brief:"b"}}),/范围|摘要/);
  const remoteEnabled=toolClient(async()=>{const p=tplDetailPayload();(p.template as Record<string,unknown>).teacher={allow_remote:true};
    return Response.json(p);});
  await assert.rejects(()=>remoteEnabled.generationStudioPlan(PID,{request_key:"k",proposal:{kind:"instruction",brief:"b"}}),/摘要/);
});

test("parseGenerationStudioRunView enforces HOLD and unpublished-candidate honesty invariants",()=>{
  assert.equal(parseGenerationStudioRunView(runPayload(),PID,H3).state,"COMPLETE");
  assert.equal(parseGenerationStudioTemplateDetail(tplDetailPayload(),PID,"clinicGen").digest,H1);
  // FAILED run with partial unpublished candidate is valid and never claims version_id.
  const failed=runPayload({state:"FAILED",studio_state:"FAILED",failed_stage:"generate",version_id:null,typed_ref:null,
    candidate:{complete:false,published:false,state:"PARTIAL",rows:2,target_rows:4}});
  assert.equal(parseGenerationStudioRunView(failed,PID,H3).state,"FAILED");

  const hold=runPayload({state:"HOLD",studio_state:null,hold:true,executed:false,version_id:null,typed_ref:null,candidate:null,run_id:null});
  assert.equal(parseGenerationStudioRunView(hold,PID).state,"HOLD");
  assert.throws(()=>parseGenerationStudioRunView({...hold,candidate:{complete:false}},PID),/HOLD/);
  assert.throws(()=>parseGenerationStudioRunView({...hold,version_id:H3},PID),/HOLD/);
  assert.throws(()=>parseGenerationStudioRunView(runPayload({version_id:H3,candidate:{published:false}}),PID),/未发布候选/);
  assert.throws(()=>parseGenerationStudioRunView(runPayload({state:"PAUSED_AFTER_PILOT",studio_state:"PAUSED_AFTER_PILOT",production_deferred:false}),PID),/试产暂停/);
  assert.throws(()=>parseGenerationStudioRunView(runPayload({training_authorized:true}),PID),/范围无效/);
});

test("DatasetRegistryPanel renders legacy version controls plus formal 03D studio workflow",()=>{
  const c=new Proxy({} as ToolClient,{get(){return async()=>{throw new Error("no effects in static render");};}});
  const html=renderToStaticMarkup(React.createElement(DatasetRegistryPanel,{
    project:PID,client:c,suggestedPath:"",disabled:false,onUse:()=>{}}));
  assert.match(html,/注册不可变候选版本/);
  assert.match(html,/加载 \/ 刷新数据版本/);
  assert.match(html,/03D 生成工作流/);
  assert.match(html,/离线规划并保存 GenerationTemplate 版本/);
  assert.match(html,/试产（仅 pilot 门禁，不跑生产批次）/);
  assert.match(html,/批次执行 \/ 续跑受影响批次/);
  assert.match(html,/定向重放选中批次/);
  assert.match(html,/PAID_REMOTE_DISABLED_BY_DEFAULT/);
  assert.match(html,/training_authorized=false/);
  assert.equal(typeof shortStudioDigest(H2),"string");
});

test("orphan candidate badge is always orange 孤立未关联版本 and only PUBLISHED links are green",()=>{
  const orphan={publication_state:"ORPHANED",complete:false,published:false,orphaned:true};
  assert.deepEqual(candidatePublicationBadge(orphan),{color:"orange",label:"孤立未关联版本"});
  assert.equal(isCompletePublishedCandidate(orphan),false);
  // Even if a stale/forged payload carries complete:true without PUBLISHED linkage, never green.
  assert.equal(candidatePublicationBadge({complete:true,orphaned:true}).color,"orange");
  assert.equal(candidatePublicationBadge({publication_state:"PENDING",complete:false}).color,"orange");
  assert.deepEqual(candidatePublicationBadge({publication_state:"PUBLISHED",complete:true,orphaned:false}),
    {color:"green",label:"COMPLETE 完整候选"});
});

test("toolClient preserves ORPHANED candidate metadata and surfaces consistent HTTP 500 detail",async()=>{
  const orphanItem={version_id:H3,name:"orph-a",asset:{role:"FIT",kind:"translation",rows:2},tags:["generation-studio"],
    scope:"TYPED_DATASET_VERSION",data_admission:"UNKNOWN",training_authorized:false,
    publication_state:"ORPHANED",complete:false,published:false,orphaned:true,in_registry:true,
    attempt_refs:[],journal_refs:[{run_id:H2,state:"ORPHANED"}]};
  let runCalls=0;
  const c=toolClient(async(url)=>{
    const u=String(url);
    if(u.endsWith("/candidates"))return Response.json({scope:"GENERATION_STUDIO_CANDIDATE_LIST",project_id:PID,candidates:[orphanItem],count:1,training_authorized:false,data_admission:"UNKNOWN",runnable:false});
    runCalls+=1;
    return Response.json({detail:"simulated readback outage after execution"},{status:500});
  });
  const list=await c.generationStudioCandidates(PID);
  assert.equal(list.count,1);
  assert.equal(list.candidates[0].publication_state,"ORPHANED");
  assert.equal(list.candidates[0].complete,false);
  assert.equal(list.candidates[0].published,false);
  assert.equal(candidatePublicationBadge(list.candidates[0]).label,"孤立未关联版本");

  let prev:unknown;
  for(let i=0;i<2;i++){
    try{
      await c.generationStudioExecute(PID,{template_id:"clinicGen",expected_template_digest:H1,run_key:"r",request_key:"k",mode:"batch",approved:true});
      assert.fail("expected HTTP 500 rejection");
    }catch(e){
      assert.ok(e instanceof StudioHttpError);
      assert.equal(e.status,500);
      if(prev!==undefined)assert.equal((e as Error).message,prev);
      prev=(e as Error).message;
      assert.match((e as Error).message,/HTTP 500.*simulated readback outage after execution/);
    }
  }
  assert.equal(runCalls,2);
});
