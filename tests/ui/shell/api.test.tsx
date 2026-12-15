import test from "node:test";
import assert from "node:assert/strict";
import {httpClient,parseWorkspace} from "../../../apps/web/src/api.ts";
test("workspace empty and unknown resources are honest",()=>{
  assert.deepEqual(parseWorkspace({projects:[],resources:[],capabilities:{}}),{projects:[],resources:[],capabilities:{}});
  assert.throws(()=>parseWorkspace({projects:[],resources:[{device:"gpu",state:"RUNNING",detail:""}],capabilities:{}}));
});
test("same-origin explicit project creation",async()=>{
  const calls:any[]=[];
  const c=httpClient(async (url,init)=>{
    calls.push([url,init]);
    return Response.json(url==="/api/v1/workspace"?{projects:[],resources:[],capabilities:{}}:{id:"p1",name:"test",domain:"translation"});
  });
  await c.workspace();
  assert.equal((await c.createProject({name:"test",domain:"translation"})).id,"p1");
  assert.equal(calls[0][0],"/api/v1/workspace");
  assert.equal(calls[1][0],"/api/v1/projects");
  assert.equal(calls[1][1].method,"POST");
  assert.deepEqual(JSON.parse(calls[1][1].body),{name:"test",domain:"translation"});
});
test("offline, HTML and invalid response are not fallback data",async()=>{
  const c=httpClient(async()=>new Response("unavailable",{status:503}));
  await assert.rejects(()=>c.workspace(),/503/);
  await assert.rejects(()=>httpClient(async()=>new Response("<html>")).workspace(),/JSON/);
  await assert.rejects(()=>httpClient(async()=>Response.json({projects:[],resources:[],capabilities:{runs:"PASS"}})).workspace(),/能力/);
});
