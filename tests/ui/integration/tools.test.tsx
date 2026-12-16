import test from "node:test";
import assert from "node:assert/strict";
import {toolClient} from "../../../apps/web/src/api.ts";
const plan={plan_id:"plan",namespace:"engineering_fixture",recipe_digest:"recipe",stages:["baseline"],parameters:{max_steps:4},state:"READY",application_runnable:false};
const run={id:"run",plan_id:"plan",state:"COMPLETE",detail:"fixture only",cancel_requested:0,stages:[{stage_id:"baseline",receipt:{sha256:"hash"}}],events:[{sequence:1,kind:"COMPLETE",detail:{}}]};
test("real service endpoint shapes: plan then explicit idempotent start",async()=>{
 const calls:any[]=[];
 const c=toolClient(async(url,init)=>{
  calls.push([url,init]);return Response.json(String(url).endsWith("/plan")?plan:run);
 });
 const input={overrides:{rank:4,max_steps:4}};
 assert.equal((await c.plan("p",input)).plan_id,"plan");
 assert.equal((await c.start("p",input,"key","plan")).state,"COMPLETE");
 assert.equal(calls[0][0],"/api/v1/projects/p/engineering-fixture/plan");
 assert.equal(calls[1][0],"/api/v1/projects/p/engineering-fixture");
 assert.deepEqual(JSON.parse(calls[1][1].body),{...input,request_key:"key",expected_plan_id:"plan"});
});
test("actual model/data/stage/cancel endpoint mapping",async()=>{
 const calls:any[]=[];
 const c=toolClient(async(url,init)=>{
  calls.push([url,init]);const u=String(url);
  return Response.json(u.includes("/stages/")?{stage_id:"baseline",receipt:{sha256:"hash"},result:{score:12}}:u.includes("/runs/")?run:{});
 });
 await c.scan("p","/allowed");
 await c.scan("p","/allowed/model",true);
 await c.preview("p","/allowed/data.jsonl","FIT");
 await c.status("run");await c.cancel("run");
 assert.deepEqual((await c.stage("run","baseline")).result,{score:12});
 assert.deepEqual(calls.map(c=>c[0]),["/api/v1/projects/p/models/scan","/api/v1/projects/p/models/inspect","/api/v1/projects/p/data/preview","/api/v1/runs/run","/api/v1/runs/run/cancel","/api/v1/runs/run/stages/baseline"]);
 assert.deepEqual(JSON.parse(calls[2][1].body),{path:"/allowed/data.jsonl",role:"FIT",limit:20});
});
test("unknown scope and server errors are never promoted",async()=>{
 const c=toolClient(async()=>Response.json({...plan,namespace:"application",application_runnable:true}));
 await assert.rejects(()=>c.plan("p",{}),/计划/);
 const unavailable=toolClient(async()=>Response.json({detail:"native CPU runtime unavailable"},{status:409}));
 await assert.rejects(()=>unavailable.plan("p",{}),/409.*native CPU runtime unavailable/);
 await assert.rejects(()=>toolClient(async()=>Response.json({...run,state:"FAKE"})).status("run"),/状态/);
});

test("selection evidence and explicit confirmed identity bind plan",async()=>{
 const calls:any[]=[];
 const assessment={assessment_digest:"assessment",namespace:"engineering_fixture",state:"PAIR_CONFIRMATION_REQUIRED",fixture_only:true,training_authorized:false,max_new_tokens:4,candidates_status:[],pairs:[],evidence:{}};
 const confirmation={selection_id:"sel",assessment_digest:"assessment",namespace:"engineering_fixture",application_runnable:false,receipt:{}};
 const c=toolClient(async(url,init)=>{
  calls.push([url,init]);return Response.json(String(url).endsWith("/evaluate")?assessment:String(url).endsWith("/confirm")?confirmation:{...plan,selection_id:"sel"});
 });
 assert.equal((await c.assessPair("p",4)).assessment_digest,"assessment");
 assert.equal((await c.confirmPair("p","assessment","t","s")).selection_id,"sel");
 assert.equal((await c.plan("p",{selection_id:"sel"})).selection_id,"sel");
 assert.deepEqual(JSON.parse(calls[1][1].body),{assessment_digest:"assessment",teacher_id:"t",student_id:"s",approved:true});
 assert.deepEqual(JSON.parse(calls[2][1].body),{selection_id:"sel"});
 await assert.rejects(()=>c.plan("p",{}),/选型绑定/);
 await assert.rejects(()=>toolClient(async()=>Response.json({...assessment,training_authorized:true})).assessPair("p",4),/范围/);
});

test("local preflight cannot imply loaded or runnable model",async()=>{
 const body={state:"READY_FOR_EXPLICIT_NATIVE_PROBE",model_id:"local",role:"student",registry_digest:"metadata",native_load:"NOT_RUN",runnable:false,training_authorized:false,estimated_load_bytes:1024,available_bytes:2048,metadata:{}};
 const c=toolClient(async(url,init)=>{
   assert.equal(url,"/api/v1/projects/p/models/preflight");
   assert.deepEqual(JSON.parse(String(init?.body)),{path:"/local",role:"student"});
   return Response.json(body);
 });
 assert.equal((await c.preflight("p","/local","student")).native_load,"NOT_RUN");
 await assert.rejects(()=>toolClient(async()=>Response.json({...body,runnable:true})).preflight("p","/local","student"),/预检/);
});

test("local DEV diagnostic is explicit and does not authorize application",async()=>{
 const input={teacher:"/teacher",student:"/student",dev:"/dev.jsonl",max_new_tokens:64};
 const p={state:"READY",plan_id:"local-plan",namespace:"engineering_fixture",scope:"EXPOSED_SYNTHETIC_DEV_ONLY",application_runnable:false,selection_authorized:false,training_authorized:false,dev_rows:24,teacher:{},student:{}};
 const calls:any[]=[];
 const c=toolClient(async(url,init)=>{
  calls.push([url,init]);return Response.json(String(url).endsWith("/plan")?p:{...run,plan_id:"local-plan"});
 });
 assert.equal((await c.localDevPlan("p",input)).dev_rows,24);
 assert.equal((await c.localDevRun("p",input,"local-plan","key")).state,"COMPLETE");
 assert.deepEqual(JSON.parse(calls[1][1].body),{...input,expected_plan_id:"local-plan",request_key:"key",approved:true});
 await assert.rejects(()=>toolClient(async()=>Response.json({...p,training_authorized:true})).localDevPlan("p",input),/范围/);
});

test("hosted DEV plan binds provider identity and explicit confirmation",async()=>{
 const input={teacher:"provider:deepseek-flash",student:"/student",dev:"/dev.jsonl",max_new_tokens:64};
 const teacher={provider:"deepseek",model_id:"deepseek-flash",live_request:"NOT_RUN",native_load:"NOT_APPLICABLE",training_authorized:false,runnable:false,remote_configured:true};
 const p={state:"READY",plan_id:"mixed-plan",namespace:"engineering_fixture",scope:"EXPOSED_SYNTHETIC_DEV_ONLY",application_runnable:false,selection_authorized:false,training_authorized:false,dev_rows:24,teacher_route:"hosted",teacher,student:{}};
 const calls:any[]=[];
 const c=toolClient(async(url,init)=>{calls.push([url,init]);return Response.json(String(url).endsWith("/plan")?p:{...run,plan_id:"mixed-plan"});});
 assert.equal((await c.localDevPlan("p",input)).teacher_route,"hosted");
 assert.equal(calls.length,1);
 assert.equal((await c.localDevRun("p",input,"mixed-plan","key")).state,"COMPLETE");
 assert.deepEqual(JSON.parse(calls[1][1].body),{...input,expected_plan_id:"mixed-plan",request_key:"key",approved:true});
 for(const wrong of [{...p,teacher:{...teacher,model_id:"deepseek-v4-pro"}},{...p,teacher_route:"local"},{...p,teacher:{...teacher,remote_configured:false}}])
  await assert.rejects(()=>toolClient(async()=>Response.json(wrong)).localDevPlan("p",input),/身份/);
});

test("FIT search only accepts explicit role and direction",async()=>{
 const body={role:"FIT",direction:"zh-my",data_admission:"UNKNOWN",training_authorized:false,results:[{id:"a",role:"FIT",direction:"zh-my"}]};
 const c=toolClient(async(url,init)=>{
  assert.equal(url,"/api/v1/projects/p/data/search");
  assert.deepEqual(JSON.parse(String(init?.body)),{path:"/fit.jsonl",query:"医院",direction:"zh-my",limit:5});
  return Response.json(body);
 });
 assert.deepEqual(await c.searchFit("p","/fit.jsonl","医院","zh-my"),body);
 await assert.rejects(()=>toolClient(async()=>Response.json({...body,results:[{role:"RETENTION",direction:"zh-my"}]})).searchFit("p","/fit.jsonl","医院","zh-my"),/范围/);
});

test("public dataset discovery is metadata only",async()=>{
 const r={provider:"opus",source:"zh",target:"my",scope:"PUBLIC_METADATA_ONLY",download_authorized:false,data_admission:"UNKNOWN",results:[{provider:"opus",import_plan:{download_authorized:false,training_authorized:false}}]};
 const c=toolClient(async(url,init)=>{
  assert.equal(url,"/api/v1/projects/p/data/discover");
  assert.deepEqual(JSON.parse(String(init?.body)),{provider:"opus",query:"",source:"zh",target:"my",limit:10});
  return Response.json(r);
 });
 assert.deepEqual(await c.discoverData("p","opus","","zh","my"),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,download_authorized:true})).discoverData("p","opus","","zh","my"),/范围/);
});

test("dataset generation is explicit FIT candidate only",async()=>{
 const r={plan_id:"p1",scope:"SYNTHETIC_FIT_CANDIDATE",data_admission:"UNKNOWN",training_authorized:false};
 const calls:any[]=[];const c=toolClient(async(url,init)=>{calls.push([url,init]);return Response.json(r)});
 await c.datasetPlan("p",{domain:"test",brief:"test"});
 await c.datasetAdvance("p","p1",0);
 assert.equal(calls[1][0],"/api/v1/projects/p/dataset-builder/p1/advance");
 assert.deepEqual(JSON.parse(calls[1][1].body),{index:0,approved:true});
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,training_authorized:true})).datasetStatus("p","p1"),/范围/);
});

test("demand factory and bounded batch window endpoint contracts",async()=>{
 const r={plan_id:"d1",scope:"SYNTHETIC_FIT_CANDIDATE",data_admission:"UNKNOWN",training_authorized:false};
 const calls:any[]=[];const c=toolClient(async(url,init)=>{calls.push([url,init]);return Response.json(r)});
 await c.datasetDemand("p",{recipe_ref:"sft",strata:[]});
 await c.datasetWindow("p","d1",2,3);
 assert.equal(calls[0][0],"/api/v1/projects/p/dataset-builder/demand");
 assert.equal(calls[1][0],"/api/v1/projects/p/dataset-builder/d1/window");
 assert.deepEqual(JSON.parse(calls[1][1].body),{start:2,max_batches:3,approved:true});
});

test("studio proposal is not executable",async()=>{
 const r={proposal_id:"p",state:"PROPOSAL_ONLY",runnable:false,training_authorized:false,steps:[{runnable:false}],data_requirements:[]};
 const c=toolClient(async(url,init)=>{assert.equal(url,"/api/v1/projects/p/studio/proposal");return Response.json(r)});
 assert.deepEqual(await c.studioProposal("p",{domain:"translation",goals:["domain_quality"]}),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,runnable:true})).studioProposal("p",{}),/范围/);
});

test("recipe-derived demand is not training authority",async()=>{
 const r={demand_id:"d",state:"DEMAND_ONLY",training_authorized:false,data_admission:"UNKNOWN",requirements:[],generation:null};
 const c=toolClient(async(url)=>{assert.equal(url,"/api/v1/projects/p/studio/derive-demand");return Response.json(r)});
 assert.deepEqual(await c.deriveDemand("p",{domain:"docs",preset:"instruction",directions:[null]}),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,training_authorized:true})).deriveDemand("p",{}),/范围/);
});

test("model inspector metadata never authorizes native execution",async()=>{
 const r={inspection_digest:"d",scope:"HEADER_METADATA_ONLY",native_load:"NOT_RUN",runnable:false,training_authorized:false,distribution:[],methods:[{runnable:false}]};
 const c=toolClient(async(url,init)=>{assert.equal(url,"/api/v1/projects/p/models/structure");return Response.json(r)});
 assert.deepEqual(await c.modelStructure("p","/models/m",null),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,methods:[{runnable:true}]})).modelStructure("p","/models/m",null),/范围/);
});

test("local mapping and knowledge routes retain candidate boundaries",async()=>{
 const r={scope:"LOCAL_FIT_CANDIDATE",source_sha256:"d",data_admission:"UNKNOWN",training_authorized:false,candidate_path:"/candidate.jsonl",candidate_sha256:"e"};
 const c=toolClient(async(url)=>{assert.equal(url,"/api/v1/projects/p/data/convert");return Response.json(r)});
 assert.deepEqual(await c.intake("p","convert",{}),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,training_authorized:true})).intake("p","map",{}),/范围/);
});

test("composed generation methods are explicit plan inputs",async()=>{
 const r={plan_id:"p",scope:"SYNTHETIC_FIT_CANDIDATE",state:"PENDING",data_admission:"UNKNOWN",training_authorized:false,spec:{},batches:[],preview:[],accepted:0,next_batch:null};
 const c=toolClient(async(url,init)=>{assert.equal(url,"/api/v1/projects/p/dataset-builder/demand");const b=JSON.parse(String(init?.body));assert.deepEqual(b.methods,["seed_expand","hard_cases"]);assert.equal(b.include_context,true);return Response.json(r)});
 await c.datasetDemand("p",{methods:["seed_expand","hard_cases"],include_context:true,seed_path:"/fit.jsonl"});
});

test("quality reports preserve candidate-only scope",async()=>{
 const r={scope:"FIT_QUALITY_CANDIDATE",report_id:"r",state:"SCREENED",training_authorized:false,data_admission:"UNKNOWN",semantic_quality:"NOT_EVALUATED",findings:[],review_preview:[]};
 const c=toolClient(async(url)=>{assert.equal(url,"/api/v1/projects/p/data/quality");return Response.json(r)});
 assert.deepEqual(await c.quality("p",{path:"/fit.jsonl",schema_type:"translation"}),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,semantic_quality:"PASS"})).quality("p",{}),/范围/);
});

test("iteration feedback and explicit continuation",async()=>{
 const r={scope:"FIT_GAP_ITERATION",parent_plan:"p1",feedback_id:"f",state:"NEXT_READY",coverage:[],data_admission:"UNKNOWN",training_authorized:false,committed:true};
 const c=toolClient(async(url,init)=>{assert.equal(url,"/api/v1/projects/p/dataset-builder/p1/refill");assert.equal(JSON.parse(String(init?.body)).expected_feedback,"f");return Response.json(r)});
 assert.deepEqual(await c.datasetFeedback("p","p1",{expected_feedback:"f"},true),r);
});

test("dataset registry remains candidate only",async()=>{
 const r={scope:"FIT_DATASET_REGISTRY",versions:[],data_admission:"UNKNOWN",training_authorized:false};
 const c=toolClient(async(url)=>{assert.equal(url,"/api/v1/projects/p/datasets");return Response.json(r)});
 assert.deepEqual(await c.datasetRegistry("p",""),r);
 await assert.rejects(()=>toolClient(async()=>Response.json({...r,training_authorized:true})).datasetRegistry("p",""),/范围/);
});
