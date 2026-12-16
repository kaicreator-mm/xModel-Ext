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
