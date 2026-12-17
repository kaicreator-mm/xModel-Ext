import test from "node:test";
import assert from "node:assert/strict";
import {factoryClient,FactoryHttpError,type FactorySettings} from "../../../apps/web/src/api.ts";

const A="a".repeat(64),B="b".repeat(64),C="c".repeat(64);
const version={version_id:A,version:"typed-dataset-registry-v2",name:"seed",tags:[],parent_versions:[],
  provenance:{kind:"IMPORT"},format:"parquet",file_sha256:B,row_provenance_status:"TRUSTED_INTERNAL_DECLARATION_NOT_ADMISSION",
  asset:{project:"p",namespace:"application",kind:"translation",role:"FIT",source_digest:C,parents:[],operation_digest:{}},
  scope:"TYPED_DATASET_VERSION",data_admission:"UNKNOWN",training_authorized:false};
const method={id:"response_distillation",output_kinds:["translation"],requires_seed:true,version:"typed-generation-v1",
  state:"SUPPORTED_CANDIDATE",instruction:"Respond to the given task."};
const settings:FactorySettings={method:"response_distillation",kind:"translation",brief:"需求",count:2,seed_ids:["a","b"],
  direction:"zh-my",include_seed_labels:false,max_new_tokens:512,row_budget:1,seed:7,weights:null,near_threshold:.85,
  check_language:false,limits:{rows:20,requests:20,attempts:20,attempts_per_request:2,input_bytes:65536,input_tokens:8192,
  output_tokens:2048,total_reserved_tokens:204800,wall_seconds:1800,call_seconds:120}};
const row={id:"run1",plan_id:A,state:"COMPLETE",detail:"ok",cancel_requested:0,
  stages:[{stage_id:"generate",receipt:{outputs:{candidate:{}}}}],events:[{sequence:1,kind:"COMPLETE",detail:{}}]};
const ref={project:"p",namespace:"application",version_id:A,asset_id:C,role:"FIT",view:"TYPED_FIT_CANDIDATE"};
const progress={completed:4,total:4,next:null};
const status={...row,progress,latest_candidate:ref,matched_control:{version_id:A,asset_id:C},
  operations:[{stage_id:"publish",state:"COMMITTED",receipt_digest:B,outputs:{candidate:ref}}],
  retry_available:false,training_authorized:false};
const plan={plan_id:A,recipe_id:B,generation_plan_id:C,order:["generate","screen","compose","publish"],
  teacher_subject:"teacher",source_version:A as string|null,planned_requests:2,remote_configured:true,
  requires_explicit_approval:true,training_authorized:false};

function client(respond:(url:string,init?:RequestInit)=>unknown|Response){
  let last:[string,RequestInit|undefined]|null=null;
  const fetcher=(async(url:unknown,init?:RequestInit)=>{
    last=[String(url),init];
    const value=respond(String(url),init);
    return value instanceof Response?value:Response.json(value);
  }) as typeof fetch;
  const c=factoryClient(fetcher);
  return {c,calls:()=>last};
}

test("methods catalog maps GET and rejects foreign scope or duplicates",async()=>{
  const {c,calls}=client(()=>({methods:[method,{...method,id:"seed_expand",output_kinds:["instruction"]}],
    scope:"CANDIDATE_ONLY",training_authorized:false}));
  const loaded=await c.methods("p");
  assert.equal(loaded.methods.length,2);
  assert.equal(loaded.scope,"CANDIDATE_ONLY");
  assert.equal(calls()![0],"/api/v1/projects/p/dataset-factory/methods");
  assert.equal(calls()![1]?.method,undefined);
  await assert.rejects(()=>client(()=>({methods:[method],scope:"CANDIDATE_ONLY",training_authorized:true})).c.methods("p"),/范围/);
  await assert.rejects(()=>client(()=>({methods:[method,{...method}],scope:"CANDIDATE_ONLY",training_authorized:false})).c.methods("p"),/重复/);
  await assert.rejects(()=>client(()=>({methods:[{...method,requires_seed:"yes"}],scope:"CANDIDATE_ONLY",training_authorized:false})).c.methods("p"),/条目/);
});

test("approved-path import sends explicit hash and optional mapping only",async()=>{
  const {c,calls}=client(()=>version);
  await c.importAsset("p",{path:"/approved/in.jsonl",name:"seed",kind:"translation",expected_sha256:B});
  const [url,init]=calls()!;
  assert.equal(url,"/api/v1/projects/p/dataset-factory/import");
  assert.equal(init?.method,"POST");
  const body=JSON.parse(String(init?.body));
  assert.deepEqual(body,{path:"/approved/in.jsonl",name:"seed",kind:"translation",expected_sha256:B});
  await c.importAsset("p",{path:"/approved/in.jsonl",name:"seed",kind:"translation",expected_sha256:B,
    mapping:{id:"id",group:"group",role:"role",origin:"origin",direction:"dir",source:"src",target:"tgt"}});
  assert.deepEqual(JSON.parse(String(calls()![1].body)).mapping,{id:"id",group:"group",role:"role",origin:"origin",direction:"dir",source:"src",target:"tgt"});
  await assert.rejects(()=>client(()=>({...version,scope:"FIT_DATASET_VERSION"})).c.importAsset("p",
    {path:"/x",name:"n",kind:"translation",expected_sha256:B}),/范围/);
});

test("assets list, detail and typed export are exact and FIT-scoped",async()=>{
  const {c,calls}=client(u=>String(u).includes("/export")?
    {version_id:A,asset_id:C,kind:"translation",role:"FIT",view:"FIT_SUPERVISION",rows:[{id:"r"}],view_digest:B,
     jsonl:"{}\n",sha256:B,data_admission:"UNKNOWN",training_authorized:false}:
    String(u).endsWith("/assets/"+A)?{...version,preview:[{id:"r1",source:"医院"}]}:[version,{...version,version_id:"d".repeat(64),name:"other"}]);
  assert.deepEqual(await c.assets("p"),[version,{...version,version_id:"d".repeat(64),name:"other"}]);
  assert.equal(calls()![0],"/api/v1/projects/p/dataset-factory/assets");
  const detail=await c.assetDetail("p",A);
  assert.deepEqual(detail.preview,[{id:"r1",source:"医院"}]);
  await assert.rejects(()=>c.assetDetail("p","nothex"),/无效数据版本/);
  const exported=await c.assetExport("p",A,"FIT_SUPERVISION");
  assert.equal(exported.view,"FIT_SUPERVISION");
  assert.ok(String(calls()![0]).endsWith("/export?view=FIT_SUPERVISION"));
  await assert.rejects(()=>client(u=>({version_id:"d".repeat(64),rows:[],jsonl:"",sha256:B})).c.assetExport("p",A,"FIT_SUPERVISION"),/范围/);
});

test("plan preview binds source and explicit approval without teacher call",async()=>{
  const {c,calls}=client(()=>plan);
  const preview=await c.plan("p",settings,A);
  assert.equal(preview.planned_requests,2);
  assert.equal(preview.requires_explicit_approval,true);
  const [url,init]=calls()!;
  assert.equal(url,"/api/v1/projects/p/dataset-factory/plan");
  assert.deepEqual(JSON.parse(String(init?.body)),{settings,source_version:A});
  await assert.rejects(()=>client(()=>({...plan,source_version:null})).c.plan("p",settings,A),/范围/);
  await assert.rejects(()=>client(()=>({...plan,requires_explicit_approval:false})).c.plan("p",settings,A),/范围/);
  await assert.rejects(()=>client(()=>({...plan,remote_configured:"yes"})).c.plan("p",settings,A),/范围/);
});

test("run accepts background acceptance or sync row and keeps approval explicit",async()=>{
  const {c,calls}=client(()=>({run:{...status},candidate:null,background:true,training_authorized:false}));
  const bg=await c.run("p",{settings,source_version:A,request_key:"k1",expected_plan_id:A,approved:true,background:true});
  assert.deepEqual(bg,{id:"run1",candidate:null,background:true,training_authorized:false});
  let body=JSON.parse(String(calls()![1].body));
  assert.equal(body.background,true);assert.equal(body.approved,true);assert.equal("retry" in body,false);
  const sync=client(()=>({run:row,candidate:ref,training_authorized:false}));
  const direct=await sync.c.run("p",{settings,source_version:null,request_key:"k2",expected_plan_id:A,approved:true});
  assert.deepEqual(direct,{id:"run1",candidate:ref,background:false,training_authorized:false});
  body=JSON.parse(String(sync.calls()![1].body));
  assert.equal(body.source_version,null);assert.equal("background" in body,false);
  await assert.rejects(()=>client(()=>({run:{...row,state:"FAKE"},candidate:null,training_authorized:false})).c.run("p",
    {settings,source_version:null,request_key:"k",expected_plan_id:A,approved:true}),/格式/);
  await assert.rejects(()=>client(()=>({run:status,candidate:ref,background:true,training_authorized:false})).c.run("p",
    {settings,source_version:null,request_key:"k",expected_plan_id:A,approved:true,background:true}),/后台/);
});

test("failed synchronous run surfaces run_id from the HTTP 400 body",async()=>{
  const fetcher=(async()=>Response.json({detail:"remote teacher not configured",run_id:"run9"},
    {status:400,headers:{"content-type":"application/json"}})) as typeof fetch;
  const error=await factoryClient(fetcher).run("p",{settings,source_version:null,request_key:"k",
    expected_plan_id:A,approved:true}).catch(e=>e);
  assert.ok(error instanceof FactoryHttpError);
  assert.match(error.message,/400.*remote teacher not configured/);
  assert.equal(error.runId,"run9");
  const plain=await factoryClient(async()=>Response.json({detail:"boom"},{status:400,headers:{"content-type":"application/json"}}))
    .plan("p",settings,null).catch(e=>e);
  assert.ok(plain instanceof FactoryHttpError);
  assert.equal(plain.runId,null);
});

test("status parsing keeps progress, operations and matched control honest",async()=>{
  const {c}=client(()=>status);
  const parsed=await c.status("p","run1");
  assert.deepEqual(parsed.progress,{completed:4,total:4,next:null});
  assert.deepEqual(parsed.operations[0].outputs?.candidate,ref);
  assert.deepEqual(parsed.matched_control,{version_id:A,asset_id:C});
  assert.equal(parsed.retry_available,false);
  await assert.rejects(()=>client(()=>({...status,training_authorized:true})).c.status("p","run1"),/范围/);
  await assert.rejects(()=>client(()=>({...status,progress:{...progress,completed:5}})).c.status("p","run1"),/范围/);
  await assert.rejects(()=>client(()=>({...status,operations:[{stage_id:"generate",state:"WEIRD"}]})).c.status("p","run1"),/范围/);
  const failed=client(()=>({...status,state:"FAILED",retry_available:true,
    operations:[{stage_id:"generate",state:"FAILED",evidence_digest:B,candidate:ref}]}));
  const bad=await failed.c.status("p","run1");
  assert.equal(bad.retry_available,true);
  assert.deepEqual(bad.operations[0].candidate,ref);
});

test("stage receipts and evidence are stage-bound and experience list filters",async()=>{
  const {c,calls}=client(u=>{
    if(String(u).includes("/stages/generate-failed"))return {stage_id:"generate-failed",state:"FAILED",evidence:{retry_request_ids:["r1"]},evidence_digest:B,training_authorized:false};
    if(String(u).includes("/stages/generate"))return {stage_id:"generate",state:"COMMITTED",receipt:{sha256:B},receipt_digest:B,training_authorized:false};
    if(String(u).includes("/experience"))return [{experience_id:B,project:"p",method:"self_instruct",outcome:"NEGATIVE",
      condition:"c",lesson:"l",evidence_digest:C,versions:[],runnable:false,training_authorized:false}];
    return row});
  const committed=await c.stage("p","run1","generate");
  assert.equal(committed.state,"COMMITTED");
  assert.deepEqual(committed.receipt,{sha256:B});
  const failed=await c.stage("p","run1","generate-failed");
  assert.equal(failed.state,"FAILED");
  assert.ok(String(calls()![0]).endsWith("/stages/generate-failed"));
  await assert.rejects(()=>c.stage("p","run1","other"),/范围/);
  const list=await c.experiences("p","self_instruct","NEGATIVE");
  assert.equal(list[0].outcome,"NEGATIVE");
  assert.ok(String(calls()![0]).endsWith("/experience?method=self_instruct&outcome=NEGATIVE"));
  await c.experiences("p");
  assert.ok(String(calls()![0]).endsWith("/experience"));
  await assert.rejects(()=>client(()=>[{...{experience_id:B,project:"p",method:"m",outcome:"SCOPED_SUCCESS",
    condition:"c",lesson:"l",evidence_digest:C,versions:[],runnable:false},training_authorized:true}]).c.experiences("p"),/范围/);
});

test("cancellation reuses the existing generic run endpoint",async()=>{
  const {c,calls}=client(()=>row);
  const cancelled=await c.cancel("run1");
  assert.equal(cancelled.id,"run1");
  const [url,init]=calls()!;
  assert.equal(url,"/api/v1/runs/run1/cancel");
  assert.equal(init?.method,"POST");
});
