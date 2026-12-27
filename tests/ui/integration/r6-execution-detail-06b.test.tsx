/**
 * R6 06B execution plan & task detail tests.
 *
 * Layers:
 *  A. Pure helpers, reducer, redaction, deep links, DAG/curves (offline, deterministic).
 *  B. View SSR / element-tree tests (offline) — never claim browser evidence.
 *  C. Controller logic against explicitly labeled TEST DOUBLES (marked in each test).
 *  D. REAL live FastAPI (uvicorn TCP on 127.0.0.1, real SQLite ledger, real 05C/06A routes)
 *     driven by real createDagExecutionClient + controller. Zero response mocks.
 *     Fault injection on a test fetch wrapper is explicitly labeled transport fault injection.
 *     Real Chromium 1280/390 journeys live in r6_06b_browser.py.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import type {ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync} from "node:fs";
import {mkdtemp,readFile,rm,writeFile,unlink} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";

import {
  StudioHttpError,toolClient,createDagExecutionClient,redactSecrets,redactLogText,
  sortPlanRunsDesc,compareCreatedAtThenIdDesc,parseExecutionDeepLink,buildExecutionDeepLink,
  diagnosticSessionId,parseDagRunView,parseDagPlanDetail,parseDagTaskDetail,parseDagLogPage,DAG_REDACTED,
} from "../../../apps/web/src/api.ts";
import type {DagExecutionClient,DagRunView,DagLogPage,DagPlanDetail,DagTaskDetail} from "../../../apps/web/src/api.ts";
import {
  DagExecutionView,dagWorkbenchInitialState,dagWorkbenchReducer,
  createDagExecutionController,buildDagModel,buildDagCurves,dagActionGate,computeDagBackoffMs,
  type DagExecutionActions,type DagWorkbenchState,type DagWorkbenchAction,
} from "../../../apps/web/src/RunWorkbench.tsx";
import {RunWorkbenchPanel} from "../../../apps/web/src/RunWorkbench.tsx";
import {parseStudioRoute} from "../../../apps/web/src/route.ts";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";

const webRequire=createRequire(new URL("../../../apps/web/package.json",import.meta.url));
const React=webRequire("react") as typeof import("react");
void React;
const {renderToStaticMarkup}=webRequire("react-dom/server") as typeof import("react-dom/server");

const P="proj-06b-test";
const PD="a".repeat(64);
const RID1="1".repeat(32),RID2="2".repeat(32),RID3="3".repeat(32);

type Dict=Record<string,unknown>;
type TreeEl={type:unknown;props:Record<string,any>};
function collect(node:unknown,out:TreeEl[]=[]):TreeEl[]{
  if(!node||typeof node!=="object")return out;
  if(Array.isArray(node)){for(const c of node)collect(c,out);return out;}
  const el=node as TreeEl;
  if(el.props&&typeof el.props==="object"){out.push(el);collect(el.props.children,out);}
  return out;
}
function byTestId(tree:unknown,id:string):TreeEl{
  const el=collect(tree).find(e=>e.props["data-testid"]===id);
  assert.ok(el,`data-testid="${id}" must exist`);
  return el!;
}
function hasTestId(tree:unknown,id:string):boolean{
  return collect(tree).some(e=>e.props["data-testid"]===id);
}
function byAria(tree:unknown,label:string):TreeEl{
  const el=collect(tree).find(e=>e.props["aria-label"]===label);
  assert.ok(el,`aria-label="${label}" must exist`);
  return el!;
}
function submitButtonDisabled(html:string,testId:string):boolean{
  const idx=html.indexOf(`data-testid="${testId}"`);
  assert.ok(idx>=0,`data-testid="${testId}" must exist in HTML`);
  const start=html.lastIndexOf("<button",idx);
  const end=html.indexOf(">",idx);
  assert.ok(start>=0&&end>start,`button tag for ${testId}`);
  const tag=html.slice(start,end+1);
  return /\sdisabled(=|\s|>)/.test(tag)||tag.includes('disabled=""');
}

function makeTaskRaw(tid:string,over:Dict={}):Dict{
  return {
    id:tid,task_id:tid,position:0,kind:"capability",capability:"engineering.cpu_scripted",status:"PENDING",
    attempt:0,lease_generation:0,receipt_digest:null,outputs:null,output:null,code:null,
    policy_skip:false,succeeded:false,skip_reason:null,block_reason:null,wait_reason:null,
    handoff_id:null,human_gate:false,dependencies:[],dependents:[],required_parents:[],conditional_parents:[],
    terminal:false,attempts:[],training_authorized:false,...over,
  };
}

function makeRunRaw(rid:string,over:Dict={}):Dict{
  const tasks=Array.isArray(over.tasks)?over.tasks:[
    makeTaskRaw("a",{dependencies:[],dependents:["b"]}),
    makeTaskRaw("b",{dependencies:["a"],dependents:[]}),
  ];
  return {
    id:rid,run_id:rid,project_id:P,state:"QUEUED",detail:"",plan_id:"b".repeat(64),plan_digest:PD,
    plan_revision_id:"plan-06b-1",intent_run_id:rid,preflight_digest:"c".repeat(64),request_key:"rk-"+rid.slice(0,4),
    generation:0,terminal:false,recovery_required:false,cancel_requested:false,pause_requested:false,
    waiting_external:false,outcome:null,park_reason:null,cursor:null,cursor_digest:null,
    tasks,task_counts:{PENDING:2},stages:[],handoffs:[],events:[],available_actions:["pause","cancel"],
    progress:{},completed:0,total:2,next:null,execution_mode:"cpu_engineering",cpu_engineering:true,
    gpu_allocated:false,owner:null,expires:null,namespace:"engineering_fixture",scope:"R6_06A_PLAN_DAG",
    training_authorized:false,runnable:false,...over,
  };
}

function makePlanDetail(over:Dict={}):DagPlanDetail{
  const graph={
    schema:"xmodel.template_dag.v1",nodes:[
      {id:"a",kind:"capability",capability:"engineering.cpu_scripted",title:"a",parameters:{emit:{loss:0.8}},depends_on:[]},
      {id:"b",kind:"capability",capability:"engineering.cpu_scripted",title:"b",parameters:{emit:{loss:0.4}},depends_on:["a"]},
      {id:"c",kind:"external",title:"c",parameters:{},depends_on:["a","b"]},
    ],
    dependencies:{a:[],b:["a"],c:["a","b"]},dependents:{a:["b","c"],b:["c"],c:[]},
    levels:[["a"],["b"],["c"]],parameters:{seed:0},
  };
  const body:Dict={
    project_id:P,plan_id:"plan-06b-1",plan_digest:PD,
    plan:{plan_id:"plan-06b-1",revision:1,state:"READY",task_type:"data",graph,parameters:{seed:0},overrides:{},bindings:{},
      runnable:false,training_authorized:false},
    preflight:{environment:{environment_id:null,present:false,fresh:false},binding_report:{}},
    runnable:false,training_authorized:false,autostart:false,...over,
  };
  // Parse through the real parser (redaction + graph normalization).
  return parseDagPlanDetail(body,{projectId:P});
}

// ---------------------------------------------------------------------------
// A. Pure helpers & reducer (offline, deterministic)
// ---------------------------------------------------------------------------

test("06B redactSecrets and redactLogText redact nested keys, inline passwords, bearer, prefixes, URLs and PEM without mutating input",()=>{
  const pem="-----BEGIN PRIVATE KEY-----\nMIIBsecretkeybytes\n-----END PRIVATE KEY-----";
  const input={
    password:"hunter2-secret",api_key:"sk-1234567890abcdef",note:"connect password=hunter2 token=sk-abcdef1234567890",
    auth:"Bearer abcdefghijk.123456",url:"postgres://alice:pwsecret99@127.0.0.1:5432/db",
    nested:[{secret:"s3cr3t",supervised_tokens:40,max_tokens:128,step:3}],pem,
    detail:"Authorization: Bearer tok-abcdef123456789 ghp_abcdefghijklmnopqrstuvwxyz012345",
  };
  const out=redactSecrets(input) as Record<string,unknown>;
  assert.equal(out.password,DAG_REDACTED);
  assert.equal(out.api_key,DAG_REDACTED);
  assert.equal(out.secret,undefined);
  const s=JSON.stringify(out);
  for(const bad of ["hunter2-secret","sk-1234567890abcdef","hunter2","sk-abcdef1234567890","pwsecret99","s3cr3t","MIIBsecretkeybytes","ghp_abcdef"]){
    assert.ok(!s.includes(bad),`redacted output must not contain ${bad}`);
  }
  assert.ok(s.includes(DAG_REDACTED));
  assert.equal((out.nested as Dict[])[0]!.supervised_tokens,40,"numeric supervised_tokens count is a metric, not a secret value");
  assert.equal((out.nested as Dict[])[0]!.max_tokens,128);
  assert.equal(input.password,"hunter2-secret","input object is never mutated");
  assert.equal(redactLogText("plain safe message"),"plain safe message");
  assert.ok(!redactLogText("api_key='sk-zzzzzzzzzz'").includes("sk-zzzzzzzzzz"));
});

test("06B sortPlanRunsDesc: created_at DESC, equal timestamp -> deterministic ID DESC, no mutation, server-order fallback",()=>{
  const items=[
    {id:"r1",created_at:100},{id:"r3",created_at:100},{id:"r2",created_at:100},
    {id:"r0",created_at:200},{id:"r9",created_at:50},
  ];
  const snapshot=JSON.stringify(items);
  const sorted=sortPlanRunsDesc(items).map(x=>x.id);
  assert.deepEqual(sorted,["r0","r3","r2","r1","r9"]);
  assert.equal(JSON.stringify(items),snapshot,"input array is not mutated");
  // code-unit ID ordering is deterministic (not locale dependent)
  assert.ok(compareCreatedAtThenIdDesc({id:"r-10",created_at:5},{id:"r-2",created_at:5})>0,"'r-10' < 'r-2' in code units, ID DESC puts r-2 first");
  assert.equal(sortPlanRunsDesc([{id:"r-10",created_at:5},{id:"r-2",created_at:5}]).map(x=>x.id).join(","),"r-2,r-10");
  assert.equal(sortPlanRunsDesc([{id:"b",created_at:"2026-01-01T00:00:00Z"},{id:"a",created_at:"2026-01-01T00:00:00Z"}]).map(x=>x.id).join(","),"b,a");
  // Missing timestamps (06A summary view): preserve authoritative server keyset order
  const serverOrder=[{id:"z-server-order"},{id:"a-server-order"},{id:"m-server-order"}];
  assert.deepEqual(sortPlanRunsDesc(serverOrder).map(x=>x.id),["z-server-order","a-server-order","m-server-order"]);
});

test("06B deep link parse/build round-trip and real parseStudioRoute compatibility (modern plans + legacy runs)",()=>{
  const rawHash="#/projects/P1/plans/plan-abc/runs/"+RID1+"/tasks/node%20A/attempt/2";
  const dl=parseExecutionDeepLink({hash:rawHash,search:""});
  assert.deepEqual(dl,{projectId:"P1",planId:"plan-abc",runId:RID1,taskId:"node A",attempt:2});

  const cases:Dict[]=[
    {hash:"#/projects/P1/plans/plan-abc",search:""},
    {hash:"#/projects/P1/plans/runs/"+RID1+"/tasks/t2",search:""},
    {hash:"",search:"?page=plans&project=P1&planId=plan-abc&runId="+RID1+"&taskId=t2&attempt=3"},
    {hash:"#/runs/P1",search:"?planId=plan-abc&runId="+RID1+"&taskId=t2"},
    {hash:"#/projects/P1/plans?planId=plan-abc&runId="+RID2,search:""},
    {hash:"",search:"?project=P1&run_id="+RID3+"&task_id=t9"},
  ];
  for(const c of cases){
    const parsed=parseExecutionDeepLink(c);
    const built=buildExecutionDeepLink({projectId:parsed.projectId!,planId:parsed.planId,runId:parsed.runId,taskId:parsed.taskId,attempt:parsed.attempt});
    const hashIdx=built.indexOf("#");
    const hash=hashIdx>=0?built.slice(hashIdx):"";
    const search=built.includes("?")?built.slice(built.indexOf("?"),hashIdx>=0?hashIdx:undefined):"";
    const round=parseExecutionDeepLink({hash,search});
    assert.deepEqual(round,{projectId:parsed.projectId,planId:parsed.planId,runId:parsed.runId,taskId:parsed.taskId,attempt:parsed.attempt});
    const route=parseStudioRoute(hash,search);
    const legacyInput=hash.startsWith("#/legacy/runs");
    if(legacyInput){assert.equal(route.page,"legacy");assert.equal(route.legacyPage,"runs");}
    else{assert.equal(route.page,"plans","modern deep link must route to modern plans page via parseStudioRoute");}
    assert.equal(route.project,parsed.projectId);
  }
  // Legacy builder also routes to a page hosting RunWorkbenchPanel (ToolWorkspace page="runs").
  const legUrl=buildExecutionDeepLink({projectId:"P1",planId:"plan-x",runId:RID1,taskId:"t1"},{legacy:true,basePath:"/"});
  const legRoute=parseStudioRoute(legUrl.slice(legUrl.indexOf("#")),legUrl.slice(legUrl.indexOf("?"),legUrl.indexOf("#")));
  assert.equal(legRoute.page,"legacy");
  assert.equal(legRoute.legacyPage,"runs");
  assert.equal(legRoute.project,"P1");

  assert.equal(parseExecutionDeepLink({hash:"#/projects/P1/plans/PLAN/attempt/abc",search:""}).attempt,null);
  assert.equal(parseExecutionDeepLink({hash:"",search:"?attempt=0"}).attempt,null);
});

test("06B diagnosticSessionId is valid for ChatStore, deterministic and distinct across many tasks",()=>{
  const re=/^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
  const seen=new Set<string>();
  for(let i=0;i<200;i++){
    const s=diagnosticSessionId({planId:"plan-1",runId:RID1,taskId:"task_"+i});
    assert.match(s,re);
    assert.ok(!seen.has(s),`session collision for task_${i}`);
    seen.add(s);
  }
  assert.equal(diagnosticSessionId({planId:"p",runId:RID1,taskId:"t"}),diagnosticSessionId({runId:RID1,taskId:"t",planId:"p"}));
});

test("06B buildDagModel preserves cross-group edges, topological levels and upstream/downstream symmetry",()=>{
  const pd=makePlanDetail();
  const model=buildDagModel({planGraph:pd.graph,run:null});
  assert.equal(model.nodes.length,3);
  assert.deepEqual(model.levels,[["a"],["b"],["c"]]);
  const skip=model.crossGroupEdges.find(e=>e.from==="a"&&e.to==="c");
  assert.ok(skip,"A -> C skip-layer cross-group edge must be preserved");
  assert.equal(skip!.fromStage,0);
  assert.equal(skip!.toStage,2);
  const c=model.nodes.find(n=>n.id==="c")!;
  assert.deepEqual(c.upstream,["a","b"]);
  const a=model.nodes.find(n=>n.id==="a")!;
  assert.ok(a.downstream.includes("c")&&a.downstream.includes("b"));

  // Overlay run task statuses and attempt counts on the same DAG
  const run=parseDagRunView(makeRunRaw(RID1,{tasks:[
    makeTaskRaw("a",{status:"SUCCEEDED",attempt:1,outputs:{loss:0.8,step:1},dependents:["c"],dependencies:[]}),
    makeTaskRaw("b",{status:"PENDING",attempt:0,dependencies:["a"],dependents:["c"]}),
    makeTaskRaw("c",{status:"WAITING_EXTERNAL",attempt:1,dependencies:["a","b"],dependents:[],terminal:false}),
  ]}),{projectId:P});
  const merged=buildDagModel({planGraph:pd.graph,run});
  assert.equal(merged.nodes.find(n=>n.id==="a")!.status,"SUCCEEDED");
  assert.equal(merged.nodes.find(n=>n.id==="c")!.status,"WAITING_EXTERNAL");
  assert.equal(merged.nodes.find(n=>n.id==="b")!.upstream.includes("a"),true);

  // Cycle safety: terminates and keeps every node
  const cyc=buildDagModel({planGraph:{nodes:[
    {id:"x",label:"x",kind:"capability",capability:null,upstream:["y"],downstream:["y"],required_parents:null,conditional_parents:null,parameters:null,input_refs:null,bound_inputs:null,raw:{}},
    {id:"y",label:"y",kind:"capability",capability:null,upstream:["x"],downstream:["x"],required_parents:null,conditional_parents:null,parameters:null,input_refs:null,bound_inputs:null,raw:{}},
  ],dependencies:{x:["y"],y:["x"]},levels:[],edges:[],parameters:{},raw:{}},run:null});
  assert.equal(cyc.nodes.length,2);
});

test("06B buildDagCurves extracts real emit metrics and ledger progress without fabricating loss",()=>{
  const run=parseDagRunView(makeRunRaw(RID1,{
    tasks:[
      makeTaskRaw("a",{status:"SUCCEEDED",outputs:{loss:0.8,step:1,metrics:[{step:1,loss:0.8},{step:2,loss:0.4}]},dependents:[]}),
      makeTaskRaw("b",{status:"SUCCEEDED",outputs:{loss:0.25,step:3},dependents:[]}),
    ],
    events:[
      {sequence:1,kind:"QUEUED",detail:{}},
      {sequence:2,kind:"TASK_COMMITTED",detail:{task_id:"a"}},
      {sequence:3,kind:"TASK_COMMITTED",detail:{task_id:"b"}},
    ],
  }),{projectId:P});
  const c=buildDagCurves({run,logs:[]});
  const loss=c.metrics.find(s=>s.label==="loss");
  assert.ok(loss,"loss series must be extracted from real outputs");
  assert.deepEqual(loss!.points.map(p=>[p.x,p.y]),[[1,0.8],[2,0.4],[3,0.25]]);
  assert.ok(c.progress.length>=1);
  const lastCommitted=c.progress.find(s=>s.key==="progress:committed")!.points.at(-1)!.y;
  assert.equal(lastCommitted,2);
  // Empty outputs -> zero fabricated metric series
  const bare=parseDagRunView(makeRunRaw(RID1),{projectId:P});
  assert.equal(buildDagCurves({run:bare,logs:[]}).metrics.length,0);
});

function logPageOf(seqs:number[],next:number,hasMore=false):DagLogPage{
  return parseDagLogPage({
    run_id:RID1,project_id:P,
    items:seqs.map(s=>({sequence:s,kind:"AUDIT_NOTE",detail:{seq:s}})),
    logs:seqs.map(s=>({sequence:s,kind:"AUDIT_NOTE",text:"AUDIT_NOTE x",detail:{seq:s}})),
    next,next_cursor:next,after:0,has_more:hasMore,last_sequence:next,offline:false,redacted:true,
  },{projectId:P,runId:RID1,after:0});
}

test("06B reducer: log cursor dedup, overlap after reconnect never duplicates, cursor never rewinds, offline keeps lastUpdatedAt",()=>{
  let s:DagWorkbenchState={...dagWorkbenchInitialState(P),runId:RID1,run:parseDagRunView(makeRunRaw(RID1),{projectId:P}),logStatus:"connecting"};
  s=dagWorkbenchReducer(s,{type:"log/page",logEpoch:s.logEpoch,runId:RID1,requestCursor:0,page:logPageOf([1,2,3],3),at:1000});
  assert.equal(s.logCursor,3);
  assert.deepEqual(s.logs.map(l=>l.sequence),[1,2,3]);
  const tOk=s.lastLogUpdatedAt;

  s=dagWorkbenchReducer(s,{type:"log/offline",attempt:1,retryInMs:600,message:"connection reset password=hunter2",at:1100});
  assert.equal(s.logStatus,"offline");
  assert.equal(s.logCursor,3);
  assert.equal(s.lastLogUpdatedAt,tOk,"offline must keep last successful update timestamp");
  assert.equal(s.logs.length,3);
  assert.ok(!JSON.stringify(s.reconnectHistory).includes("hunter2"));
  assert.equal(s.reconnectHistory.filter(h=>h.kind==="disconnect").length,1);
  // repeated failure while offline does not spam disconnect history
  s=dagWorkbenchReducer(s,{type:"log/offline",attempt:2,retryInMs:1200,message:"still down",at:1200});
  assert.equal(s.reconnectHistory.filter(h=>h.kind==="disconnect").length,1);
  assert.equal(s.reconnectAttempt,2);

  // Reconnect overlap replays seq 2,3 plus new 4,5 and a regressive next_cursor afterwards
  s=dagWorkbenchReducer(s,{type:"log/page",logEpoch:s.logEpoch,runId:RID1,requestCursor:3,page:logPageOf([2,3,4,5],5),at:2000});
  assert.deepEqual(s.logs.map(l=>l.sequence),[1,2,3,4,5]);
  assert.equal(s.logCursor,5);
  assert.equal(s.logStatus,"live");
  assert.equal(s.reconnectCount,1);
  assert.equal(s.reconnectHistory.filter(h=>h.kind==="reconnect").length,1);
  assert.ok(s.lastLogUpdatedAt!>tOk);

  // Stale epoch and regressive server cursor ignored / never rewind
  s=dagWorkbenchReducer(s,{type:"log/page",logEpoch:s.logEpoch+99,runId:RID1,requestCursor:0,page:logPageOf([99],99),at:2100});
  assert.equal(s.logs.length,5);
  s=dagWorkbenchReducer(s,{type:"log/page",logEpoch:s.logEpoch,runId:RID1,requestCursor:5,page:logPageOf([1,2],2),at:2200});
  assert.deepEqual(s.logs.map(l=>l.sequence),[1,2,3,4,5]);
  assert.equal(s.logCursor,5);
});

test("06B backoff and action gate are deterministic and bounded",()=>{
  assert.equal(computeDagBackoffMs(1,0),500);
  assert.equal(computeDagBackoffMs(2,0),1000);
  assert.equal(computeDagBackoffMs(3,0),2000);
  assert.equal(computeDagBackoffMs(20,0),8000);
  assert.equal(dagActionGate(null,"pause").ok,false);
  const queued=parseDagRunView(makeRunRaw(RID1),{projectId:P});
  assert.equal(dagActionGate(queued,"pause").ok,true);
  assert.equal(dagActionGate(queued,"resume").ok,false);
});

// ---------------------------------------------------------------------------
// B. View tree & SSR tests (offline; no server/GPU claims)
// ---------------------------------------------------------------------------

function noopActions(over:Partial<DagExecutionActions>={}):DagExecutionActions{
  return {
    refreshAll:async()=>{},refreshRunsList:async()=>{},loadMorePlans:async()=>{},loadMoreRuns:async()=>{},
    submitPlanInput:async()=>true,submitRunInput:async()=>true,
    selectPlan:async()=>true,selectRun:async()=>true,selectTask:async()=>true,selectPlanNode:()=>{},
    setAttempt:async()=>{},setLogScope:()=>{},setLogPageSize:()=>{},pauseLogFollow:()=>{},resumeLogFollow:()=>{},
    retryNow:async()=>{},resetLogs:async()=>{},runAction:async()=>true,retryTask:async()=>true,humanDecision:async()=>true,
    loadChat:async()=>{},sendDiagnostic:async()=>[],copy:async()=>"copied",setViewMode:()=>{},setStageKeys:()=>{},
    editPlanIdInput:()=>{},editRunIdInput:()=>{},editDecisionText:()=>{},clearSelection:()=>{},...over,
  };
}

function populatedState():DagWorkbenchState{
  const pd=makePlanDetail();
  const run=parseDagRunView(makeRunRaw(RID1,{
    state:"WAITING_EXTERNAL",generation:2,cursor:{task_states:{a:"SUCCEEDED",b:"PENDING"},seal:1},cursor_digest:"f".repeat(64),
    available_actions:["resume","cancel"],waiting_external:true,
    tasks:[
      makeTaskRaw("a",{status:"SUCCEEDED",attempt:1,outputs:{loss:0.8,metrics:[{step:1,loss:0.8},{step:2,loss:0.5}]},
        receipt_digest:"e".repeat(64),dependents:["b"],dependencies:[],
        attempts:[{attempt_id:"at1",attempt:1,task_id:"a",status:"SUCCEEDED",worker_generation:1,lease_generation:1,
          resource_kind:"cpu",input_digest:"1".repeat(64),output_digest:"2".repeat(64),receipt_digest:"e".repeat(64),
          artifact_path:"dag-artifacts/at1.json",error_type:null,error_detail:null,started_at:100,finished_at:101,expires_at:200}]}),
      makeTaskRaw("b",{status:"PENDING",dependencies:["a"],dependents:["c"]}),
      makeTaskRaw("c",{status:"WAITING_EXTERNAL",attempt:1,kind:"external",dependencies:["a","b"],dependents:[],handoff_id:"h1"}),
    ],
    stages:[{stage_id:"a",attempt:1,receipt:{stage_id:"a",attempt:1,output_digest:"2".repeat(64),artifact:{path:"dag-artifacts/at1.json",bytes:120,sha256:"3".repeat(64)}}}],
    handoffs:[{handoff_id:"h1",task_id:"c",state:"PENDING",channel:"local_folder",cursor:{seal:1}}],
  }),{projectId:P});
  const td: DagTaskDetail=parseDagTaskDetail({
    run_id:RID1,project_id:P,plan_digest:PD,run_state:"WAITING_EXTERNAL",task_id:"a",status:"SUCCEEDED",attempt:1,
    node:{id:"a",parameters:{emit:{loss:0.8}}},task:{task_id:"a",status:"SUCCEEDED",attempt:1},
    input_refs:{in0:"ref-in"},bound_inputs:{in0:{bound:true}},parameters:{emit:{loss:0.8,note:"password=hunter2-secret"}},
    output:{outputs:{loss:0.8}},receipt_digest:"e".repeat(64),upstream:[],downstream:["b","c"],
    attempts:run.tasks[0]!.attempts,handoffs:[],
    events:[{sequence:2,kind:"TASK_COMMITTED",detail:{task_id:"a"}}],
    logs:[{sequence:2,kind:"TASK_COMMITTED",text:"TASK_COMMITTED",detail:{task_id:"a"}}],
    next:2,next_cursor:2,has_more:false,after:0,last_sequence:2,
  },{projectId:P,runId:RID1,taskId:"a"});
  const s:DagWorkbenchState={
    ...dagWorkbenchInitialState(P),planId:"plan-06b-1",planIdInput:"plan-06b-1",planDetail:pd,
    runs:[run],runId:RID1,runIdInput:RID1,run,lastRunUpdatedAt:5000,
    selectedTaskId:"a",taskDetail:td,taskAttempt:null,
    logStatus:"offline",logs:[parseDagLogPage({run_id:RID1,project_id:P,items:[
      {sequence:1,kind:"AUDIT_NOTE",detail:{note:"hello password=hunter2-secret api_key=sk-123456789012"}},
    ],logs:[],next:1,has_more:false},{projectId:P,runId:RID1,after:0}).logs[0]!],
    logCursor:1,lastLogUpdatedAt:4000,reconnectAttempt:2,nextRetryInMs:1500,
    reconnectHistory:[{id:"rh-1",kind:"disconnect",at:3900,cursor:1,detail:"网络断开，保留游标"}],
  };
  return s;
}

test("06B DagExecutionView element tree exposes all required sections and gates actions",()=>{
  const st=populatedState();
  const tree=DagExecutionView({state:st,actions:noopActions()});
  for(const id of [
    "dag-06b-panel","dag-offline-banner","dag-log-cursor","dag-log-list","dag-reconnect-history",
    "dag-task-inputs","dag-task-bound-inputs","dag-task-parameters","dag-task-outputs",
    "dag-task-upstream","dag-task-downstream","dag-attempts-table","dag-checkpoints",
    "dag-curves-card","dag-environment-card","dag-chat-card",
    "dag-action-pause","dag-action-cancel","dag-action-resume","dag-action-copy",
  ])assert.ok(hasTestId(tree,id),`view must render ${id}`);

  // Cold state gates actions & renders no fake offline banner
  const cold=dagWorkbenchInitialState(P);
  const coldTree=DagExecutionView({state:cold,actions:noopActions()});
  for(const label of ["暂停运行","取消运行","恢复运行"])assert.equal(byAria(coldTree,label).props.disabled,true,label+" disabled when cold");
  assert.equal(hasTestId(coldTree,"dag-offline-banner"),false);
  // Populated offline state: pause disabled (available_actions resume/cancel), resume/cancel enabled, copy enabled
  assert.equal(byAria(tree,"恢复运行").props.disabled,false);
  assert.equal(byAria(tree,"取消运行").props.disabled,false);
  assert.equal(byAria(tree,"暂停运行").props.disabled,true);
  assert.equal(byAria(tree,"复制当前深链").props.disabled,undefined);
});

test("06B SSR: offline banner, redacted logs, curves, stages cross-group edges and official RunWorkbenchPanel mount",()=>{
  const st=populatedState();
  const html=renderToStaticMarkup(<DagExecutionView state={st} actions={noopActions()}/>);
  for(const bad of ["hunter2-secret","sk-123456789012"])assert.ok(!html.includes(bad),`SSR HTML must not leak ${bad}`);
  assert.ok(html.includes(DAG_REDACTED));
  assert.ok(html.includes('data-testid="dag-offline-banner"'));
  assert.ok(html.includes('data-testid="dag-log-last-updated"'));
  assert.ok(html.includes("<svg"),"curves SVG rendered");
  assert.ok(submitButtonDisabled(html,"dag-action-pause"),"pause disabled when not in available_actions");
  assert.ok(!submitButtonDisabled(html,"dag-action-resume"),"resume enabled when in available_actions");

  const stageHtml=renderToStaticMarkup(<DagExecutionView state={{...st,viewMode:"stages"}} actions={noopActions()}/>);
  assert.ok(stageHtml.includes('data-testid="dag-cross-edge"'),"cross-group edges listed in stages mode");
  const listHtml=renderToStaticMarkup(<DagExecutionView state={{...st,viewMode:"list"}} actions={noopActions()}/>);
  assert.ok(listHtml.includes('data-testid="dag-task-table-wrap"'));

  const g=globalThis as Record<string,unknown>;
  const prevSession=g.sessionStorage;
  g.sessionStorage={getItem:()=>null,setItem:()=>{},removeItem:()=>{}};
  try{
    const panelHtml=renderToStaticMarkup(
      <RunWorkbenchPanel project={P} tools={toolClient() as unknown as Parameters<typeof RunWorkbenchPanel>[0]["tools"]}/>);
    assert.match(panelHtml,/data-testid="dag-06b-panel"/);
    assert.match(panelHtml,/data-testid="plan-05c-section"/);
    assert.match(panelHtml,/data-testid="run-workbench"/);
    assert.match(panelHtml,/data-testid="dag-chat-session"/);

    const tools=toolClient() as unknown as Parameters<typeof ToolWorkspace>[0]["client"];
    const wsHtml=renderToStaticMarkup(<ToolWorkspace project={P} page="runs" client={tools} factory={{} as Parameters<typeof ToolWorkspace>[0]["factory"]}/>);
    assert.match(wsHtml,/data-testid="dag-06b-panel"/);
  }finally{
    if(prevSession===undefined)delete g.sessionStorage;else g.sessionStorage=prevSession;
  }
});

// ---------------------------------------------------------------------------
// C. Controller with explicitly labeled TEST DOUBLES
// ---------------------------------------------------------------------------

test("06B controller TEST DOUBLE: auto-reconnect resumes from exact cursor with backoff, zero duplicates, dispose stops timers",async()=>{
  // TEST DOUBLE client — explicitly synthetic in-memory state, NOT real server evidence.
  let seqCounter=12;
  const events:Dict[]=Array.from({length:12},(_,i)=>({sequence:i+1,kind:"NOTE",detail:{i:i+1}}));
  let cutStream=false;
  const afterCalls:number[]=[];
  const fakeClient={
    dagPlanRuns:async()=>({items:[parseDagRunView(makeRunRaw(RID1),{projectId:P})],next:null,project_id:P,plan_id:"plan-06b-1"}),
    dagPlan:async()=>makePlanDetail(),
    dagRun:async()=>parseDagRunView(makeRunRaw(RID1),{projectId:P}),
    dagTaskDetail:async()=>{throw new Error("no task selected in this test");},
    dagTaskDetailReal:0,
    dagPlans:async()=>({items:[{plan_id:"plan-06b-1",plan_digest:PD,revision:1,state:"READY",task_type:"data",project_id:P}],next:null,project_id:P}),
    dagChatView:async()=>({project_id:P,session_id:diagnosticSessionId({runId:RID1}),messages:[],draft:null,warning:null,execution_started:false,training_authorized:false}),
    dagRunLogs:async(_p:string,rid:string,opts?:{after?:number})=>{
      const after=opts?.after??0;
      afterCalls.push(after);
      if(cutStream)throw new StudioHttpError("injected socket hangup",0);
      const page=events.filter(e=>Number(e.sequence)>after);
      return {
        run_id:rid,project_id:P,
        items:page.map(e=>({sequence:Number(e.sequence),kind:String(e.kind),detail:e.detail as Dict})),
        logs:page.map(e=>({sequence:Number(e.sequence),kind:String(e.kind),task_id:null,text:String(e.kind),detail:e.detail as Dict})),
        next:page.length?page[page.length-1]!.sequence:0,next_cursor:page.length?page[page.length-1]!.sequence:after,
        after,has_more:false,last_sequence:events.length?Number(events[events.length-1]!.sequence):0,offline:false,redacted:true,
      } as DagLogPage;
    },
  } as unknown as DagExecutionClient;

  let state=dagWorkbenchInitialState(P);
  let nowMs=10000;
  const dispatch=(a:DagWorkbenchAction)=>{state=dagWorkbenchReducer(state,a);};
  const controller=createDagExecutionController({
    project:P,client:fakeClient,getState:()=>state,dispatch,autoPoll:true,pollMs:40,random:()=>0,now:()=>(nowMs+=50),
  });
  try{
    await controller.start({deepLink:{projectId:P,planId:"plan-06b-1",runId:RID1,taskId:null,attempt:null},storageFallback:false});
    assert.equal(state.logStatus,"live");
    assert.deepEqual(state.logs.map(l=>l.sequence),Array.from({length:12},(_,i)=>i+1));
    const cursorBefore=state.logCursor;
    const lastAtBefore=state.lastLogUpdatedAt;

    cutStream=true;
    await controller.pullLogs({force:true});
    assert.equal(state.logStatus,"offline");
    assert.equal(state.logCursor,cursorBefore);
    assert.equal(state.lastLogUpdatedAt,lastAtBefore);
    // Server continues producing real-style events while client is cut off
    for(let i=0;i<4;i++){
      seqCounter++;
      events.push({sequence:seqCounter,kind:"NOTE",detail:{i:seqCounter}});
    }
    cutStream=false;
    // Wait for automatic backoff reconnect (no manual retryNow call).
    const deadline=Date.now()+4000;
    while(Date.now()<deadline&&(state.logStatus!=="live"||state.logs.length<16)){
      await new Promise(r=>setTimeout(r,25));
    }
    assert.equal(state.logStatus,"live","auto-reconnect must restore live following");
    assert.equal(state.logs.length,16,"all 4 events produced during outage recovered");
    assert.equal(new Set(state.logs.map(l=>l.sequence)).size,16,"no duplicate sequences after reconnect");
    assert.equal(state.reconnectCount,1);
    assert.ok(state.reconnectHistory.some(h=>h.kind==="reconnect"));
    assert.ok(afterCalls.includes(cursorBefore),"reconnect queried with after=old cursor (not reset to 0)");
    assert.ok(afterCalls[afterCalls.length-1]!<16||afterCalls.includes(cursorBefore));

    controller.dispose();
    await new Promise(r=>setTimeout(r,80));
    const callsAfterDispose=afterCalls.length;
    await new Promise(r=>setTimeout(r,120));
    assert.equal(afterCalls.length,callsAfterDispose,"dispose() stops polling timers");
  }finally{controller.dispose();}
});

test("06B controller TEST DOUBLE: CAS expected_generation sent, 409 conflict re-syncs without fake success, copy redacts",async()=>{
  // TEST DOUBLE client — synthetic in-memory state, NOT real server evidence.
  let runState=parseDagRunView(makeRunRaw(RID1,{generation:3}),{projectId:P});
  const actionBodies:Dict[]=[];
  let runGetCount=0;
  let clipboardText="";
  const tdDetail=parseDagTaskDetail({
    run_id:RID1,project_id:P,task_id:"a",status:"RUNNING",attempt:1,node:{id:"a"},task:{task_id:"a"},
    input_refs:{},bound_inputs:{},parameters:{note:"token=sk-secretsecret9999"},output:null,
    upstream:[],downstream:["b"],attempts:[],handoffs:[],events:[],logs:[],next:0,has_more:false,after:0,
  },{projectId:P,runId:RID1,taskId:"a"});
  const fakeClient={
    dagRun:async()=>{runGetCount++;return runState;},
    dagTaskDetail:async()=>tdDetail,
    dagPlanRuns:async()=>({items:[runState],next:null,project_id:P,plan_id:"plan-06b-1"}),
    dagPlan:async()=>makePlanDetail(),
    dagRunLogs:async()=>logPageOf([],0),
    dagRunAction:async(_p:string,_r:string,input:Dict)=>{
      actionBodies.push(input);
      if(input.action==="cancel")throw new StudioHttpError("HTTP 409：generation conflict",409);
      runState=parseDagRunView(makeRunRaw(RID1,{state:"PAUSED",generation:4,available_actions:["resume","cancel"]}),{projectId:P});
      return runState;
    },
    dagChatView:async()=>({project_id:P,session_id:stateSession(),messages:[],draft:null,warning:null,execution_started:false,training_authorized:false}),
  } as unknown as DagExecutionClient;
  function stateSession(){return diagnosticSessionId({runId:RID1,taskId:"a"});}

  let state=dagWorkbenchInitialState(P);
  const dispatch=(a:DagWorkbenchAction)=>{state=dagWorkbenchReducer(state,a);};
  const controller=createDagExecutionController({
    project:P,client:fakeClient,getState:()=>state,dispatch,autoPoll:false,
    clipboard:{writeText:async t=>{clipboardText=t;}},origin:"http://127.0.0.1:4173",basePath:"/",
  });
  try{
    await controller.start({deepLink:{projectId:P,planId:null,runId:RID1,taskId:"a",attempt:null},storageFallback:false});
    assert.equal(state.selectedTaskId,"a");
    assert.equal(state.taskDetail?.task_id,"a");

    assert.equal(await controller.runAction("pause"),true);
    assert.equal(actionBodies[0]!.action,"pause");
    assert.equal(actionBodies[0]!.expected_generation,3,"CAS expected_generation passed");
    assert.equal(state.run?.state,"PAUSED");
    assert.equal(state.actionError,null);

    const getsBefore=runGetCount;
    assert.equal(await controller.runAction("cancel"),false);
    assert.ok(runGetCount>getsBefore,"409 conflict triggers fresh GET run state reconciliation");
    assert.ok(state.actionError?.includes("409"));
    assert.equal(state.actionError?.includes("成功"),false);

    const copiedLink=await controller.copy("deepLink");
    assert.ok(copiedLink!.includes("#/projects/"));
    assert.equal(clipboardText,copiedLink);
    const copiedTask=await controller.copy("task");
    assert.ok(!copiedTask!.includes("sk-secretsecret9999"),"copied task JSON is redacted");
    assert.ok(!clipboardText.includes("sk-secretsecret9999"));
  }finally{controller.dispose();}
});

// ---------------------------------------------------------------------------
// D. REAL live FastAPI over loopback TCP (no response mocks)
// ---------------------------------------------------------------------------

const LIVE_SERVER_PY=String.raw`
import asyncio, json, sys, time, importlib.util
from pathlib import Path
import uvicorn
from fastapi.testclient import TestClient

src_dir, work_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, src_dir)
spec = importlib.util.spec_from_file_location("dur06a", str(Path(src_dir).parent / "tests" / "api" / "test_r6_durable_engine_api.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.contracts.template_graph import TemplateRevision

root = Path(work_dir)
svc = ApplicationService(str(root / "app"), approved_roots=[work_dir])
def forbidden(*args, **kwargs):
    raise AssertionError("06B must never probe environments or GPU")
svc.environment_probe = forbidden
svc.environments.probe = forbidden
app = create_app(svc)
c = TestClient(app, base_url="http://127.0.0.1")
pid = svc.create_project("live-06b", "translation")["id"]
other_pid = svc.create_project("other-06b", "translation")["id"]
base = f"/api/v1/projects/{pid}"

def pin(nodes, template_id, tag):
    t = TemplateRevision(project_id=pid, template_id=template_id, revision=1, title="06B " + tag,
        slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
        nodes=nodes, parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}}, metadata={"task_type": "data"})
    td = t.to_dict()
    svc.template_save(pid, td)
    r = c.post(base + "/plans/preview", json={"bindings": {"template": td}, "overrides": {}})
    assert r.status_code == 200, r.text
    prev = r.json()
    assert prev["preflight"]["state"] == "READY", prev["preflight"].get("issues")
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    rp = c.post(base + "/plans", json={"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg})
    assert rp.status_code == 200, rp.text
    rc = c.post(base + f"/plans/{plan_id}/confirm", json={
        "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-" + tag})
    assert rc.status_code == 200, rc.text
    return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": rc.json()["confirmation_id"]}

def dispatch_run(info, key, background):
    rh = c.post(base + f"/plans/{info['plan_id']}/runs", json={
        "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
        "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
    assert rh.status_code == 202, rh.text
    rid = rh.json()["run_id"]
    rd = c.post(base + f"/plans/{info['plan_id']}/runs/{rid}/dispatch",
                json={"confirmed": True, "background": background})
    assert rd.status_code == 202, rd.text
    return rd.json()["run_id"]

main_info = pin([
    m.eng_node("a", params={"emit": {"loss": 0.8, "step": 1,
        "metrics": [{"step": 1, "loss": 0.8}, {"step": 2, "loss": 0.4}],
        "note": "endpoint password=hunter2-inline token=sk-abcdef1234567890"}}),
    m.eng_node("b", deps=["a"], params={"emit": {"loss": 0.4, "step": 2}}),
    m.external_node("ext", ["b"]),
], "live-06b-main-tpl", "06b-main")

ext_rid = dispatch_run(main_info, "rk-ext-parked", True)
deadline = time.monotonic() + 40.0
parked = None
while time.monotonic() < deadline:
    r = c.get(f"{base}/runs/{ext_rid}").json()
    emap = {t["task_id"]: t["status"] for t in r.get("tasks", [])}
    if r.get("state") == "WAITING_EXTERNAL" and emap.get("ext") == "WAITING_EXTERNAL" and emap.get("a") == "SUCCEEDED":
        parked = r
        break
    time.sleep(0.05)
assert parked is not None, "external run did not park on real WAITING_EXTERNAL"
svc.stop_run_supervisor(timeout=15.0)

# Real secret-bearing ledger event (server redacts password field; inline note string tests client redaction).
with svc.store._tx() as db:
    svc.store._event(db, ext_rid, "AUDIT_NOTE", {
        "task_id": "a", "password": "hunter2-secret", "api_key": "sk-test-123",
        "note": "visible audit line password=hunter2-inline token=sk-abcdef1234567890",
    })

# Four runs created with identical created_at clock -> server keyset order run_id DESC on ties.
orig_clock = svc.store.clock
fixed_created_at = 3000000000.0
svc.store.clock = lambda: fixed_created_at
tie_runs = [dispatch_run(main_info, f"rk-tie-06b-{i}", False) for i in range(4)]
svc.store.clock = orig_clock
tie_ids_desc = sorted(tie_runs, reverse=True)

# Action CAS run stays QUEUED because supervisor is stopped.
action_rid = dispatch_run(main_info, "rk-action-cas-06b", False)

simple_info = pin([
    m.eng_node("n1", params={"emit": {"loss": 0.9, "step": 1, "metrics": [{"step": 1, "loss": 0.9}, {"step": 2, "loss": 0.3}]}}),
    m.eng_node("n2", deps=["n1"], params={"emit": {"loss": 0.3, "step": 2}}),
], "live-06b-simple-tpl", "06b-simple")
comp_rid = dispatch_run(simple_info, "rk-complete-real", False)
svc.supervise_run(comp_rid)
comp_state = c.get(f"{base}/runs/{comp_rid}").json()
assert comp_state["state"] == "COMPLETE" and comp_state["outcome"] == "SUCCEEDED", comp_state["state"]

async def main():
    cfg = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", access_log=False, loop="asyncio")
    server = uvicorn.Server(cfg)
    task = asyncio.create_task(server.serve())
    for _ in range(400):
        if server.started and getattr(server, "servers", None):
            break
        await asyncio.sleep(0.05)
    if not server.started:
        raise RuntimeError("uvicorn did not start")
    port = server.servers[0].sockets[0].getsockname()[1]
    print(json.dumps({
        "port": port, "pid": pid, "otherPid": other_pid,
        "mainPlanId": main_info["plan_id"], "mainPlanDigest": main_info["plan_digest"],
        "simplePlanId": simple_info["plan_id"], "extRunId": ext_rid, "compRunId": comp_rid,
        "actionRunId": action_rid, "tieRunIdsDesc": tie_ids_desc, "fixedCreatedAt": fixed_created_at,
    }), flush=True)
    stopping = False
    while not stopping:
        for f in sorted(root.glob("cmd-*.json")):
            try:
                cmd = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            name = f.name[len("cmd-"):]
            try:
                op = cmd.get("op")
                if op == "event":
                    with svc.store._tx() as db:
                        seq = svc.store._event(db, cmd["run_id"], cmd.get("kind", "AUDIT_NOTE"), cmd["detail"])
                    result = {"ok": True, "event": seq}
                elif op == "marker":
                    # Create real run-dir marker file to release a scripted wait_marker task.
                    p = root / "app" / "runs" / cmd["run_id"] / cmd["marker"]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"release")
                    result = {"ok": True, "path": str(p)}
                elif op == "stop":
                    result = {"ok": True}
                    stopping = True
                else:
                    result = {"ok": False, "error": "unknown op"}
                (root / ("resp-" + name)).write_text(json.dumps(result), encoding="utf-8")
                f.unlink(missing_ok=True)
            except Exception as exc:
                (root / ("resp-" + name)).write_text(json.dumps({"ok": False, "error": str(exc)}), encoding="utf-8")
                f.unlink(missing_ok=True)
        await asyncio.sleep(0.05)
    server.should_exit = True
    await task
    svc.close()

asyncio.run(main())
`;

interface LiveInfo{
  port:number;pid:string;otherPid:string;mainPlanId:string;mainPlanDigest:string;
  simplePlanId:string;extRunId:string;compRunId:string;actionRunId:string;tieRunIdsDesc:string[];fixedCreatedAt:number;
}

async function startLiveServer(workDir:string):Promise<{info:LiveInfo;child:ChildProcessWithoutNullStreams;baseUrl:string}>{
  const rootDir=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..","..","..");
  const srcDir=path.join(rootDir,"src");
  const venvPy=path.join(rootDir,".venv","Scripts","python.exe");
  const pyExe=process.env["PYTHON"]??(existsSync(venvPy)?venvPy:"python");
  const child=spawn(pyExe,["-I","-u","-c",LIVE_SERVER_PY,srcDir,workDir],{cwd:rootDir,stdio:["ignore","pipe","pipe"]});
  let stderr="";
  child.stderr.on("data",d=>{stderr+=String(d);if(stderr.length>20000)stderr=stderr.slice(-20000);});
  const info=await new Promise<LiveInfo>((resolve,reject)=>{
    let out="";
    const timer=setTimeout(()=>reject(new Error("06B live server start timeout: "+stderr)),90000);
    child.stdout.on("data",chunk=>{
      out+=String(chunk);
      const nl=out.indexOf("\n");
      if(nl>=0){clearTimeout(timer);try{resolve(JSON.parse(out.slice(0,nl)) as LiveInfo);}catch(e){reject(e);}}
    });
    child.on("exit",code=>{clearTimeout(timer);reject(new Error(`live server exited early code=${code}: ${stderr}`));});
  });
  return {info,child,baseUrl:`http://127.0.0.1:${info.port}`};
}

async function stopLiveServer(child:ChildProcessWithoutNullStreams,workDir:string):Promise<void>{
  const exited=new Promise<boolean>(resolve=>{
    if(child.exitCode!==null)return resolve(true);
    child.once("exit",()=>resolve(true));
  });
  await sendLiveCmd(workDir,{op:"stop"},5000).catch(()=>undefined);
  let clean=await Promise.race([exited,new Promise<boolean>(r=>setTimeout(()=>r(false),8000))]);
  if(!clean&&child.exitCode===null){
    child.kill("SIGTERM");
    clean=await Promise.race([exited,new Promise<boolean>(r=>setTimeout(()=>r(false),4000))]);
  }
  if(!clean&&child.exitCode===null){
    try{child.kill("SIGKILL");}catch{/* ignore */}
  }
}

async function sendLiveCmd(workDir:string,cmd:Dict,timeoutMs=15000):Promise<Dict>{
  const id=`${Date.now()}-${Math.random().toString(36).slice(2,10)}`;
  const reqPath=path.join(workDir,`cmd-${id}.json`);
  const respPath=path.join(workDir,`resp-${id}.json`);
  await writeFile(reqPath,JSON.stringify(cmd),"utf8");
  const deadline=Date.now()+timeoutMs;
  while(Date.now()<deadline){
    try{
      const txt=await readFile(respPath,"utf8");
      await unlink(respPath).catch(()=>{});
      return JSON.parse(txt) as Dict;
    }catch{await new Promise(r=>setTimeout(r,40));}
  }
  throw Error("live command timeout: "+JSON.stringify(cmd));
}

test("06B REAL FastAPI live HTTP: plan->DAG, tie ordering across keyset pages, task detail, cursors, redaction, CAS actions, real disconnect recovery and diagnostic chat",async t=>{
  const workDir=await mkdtemp(path.join(os.tmpdir(),"r6-06b-live-"));
  let handle:{info:LiveInfo;child:ChildProcessWithoutNullStreams;baseUrl:string}|null=null;
  try{
    handle=await startLiveServer(workDir);
    const {info,baseUrl}=handle;
    // Patch global fetch base URL via a real fetcher wrapper that prefixes baseUrl and ONLY adds labeled transport fault injection on /logs when enabled.
    let cutLogs=false;
    const logRequestAfter:number[]=[];
    const fetcher:typeof fetch=async(input,init)=>{
      const raw=typeof input==="string"?input:input instanceof URL?input.href:input.url;
      const url=raw.startsWith("http")?raw:baseUrl+raw;
      if(cutLogs&&url.includes("/logs")&&!(init?.method&&init.method!=="GET")){
        const q=new URL(url).searchParams.get("after")??"0";
        logRequestAfter.push(Number(q));
        // Explicit transport fault injection (socket disconnect), NOT a mocked HTTP response.
        throw new TypeError("injected ECONNRESET transport disconnect (TEST FAULT INJECTION)");
      }
      return fetch(url,init);
    };
    const client=createDagExecutionClient(fetcher);
    const realClient=createDagExecutionClient((input,init)=>{
      const raw=typeof input==="string"?input:input instanceof URL?input.href:input.url;
      return fetch(raw.startsWith("http")?raw:baseUrl+raw,init);
    });

    await t.test("planId -> plan DAG + sorted runs list across keyset pages (equal created_at tie -> run_id DESC)",async()=>{
      const pl=await realClient.dagPlans(info.pid,{limit:20});
      assert.ok(pl.items.some(p=>p.plan_id===info.mainPlanId));
      const pd=await realClient.dagPlan(info.pid,info.mainPlanId);
      assert.equal(pd.plan_id,info.mainPlanId);
      assert.ok(pd.graph&&pd.graph.nodes.length===3,"plan graph loaded from real /plans/{id}");

      // Collect across small keyset pages (limit=2) using server cursor -> tests next cursor plumbing.
      const collected:string[]=[];
      let cursor:string|null=null;
      for(let page=0;page<20;page++){
        const r=await realClient.dagPlanRuns(info.pid,info.mainPlanId,{limit:2,cursor});
        for(const item of r.items)collected.push(item.id);
        if(!r.next)break;
        cursor=r.next;
      }
      assert.equal(new Set(collected).size,collected.length,"no duplicates across keyset pages");
      assert.deepEqual(collected.slice(0,4),info.tieRunIdsDesc,"equal created_at tie items ordered run_id DESC");

      const first=await realClient.dagPlanRuns(info.pid,info.mainPlanId,{limit:50});
      assert.deepEqual(sortPlanRunsDesc(first.items).map(x=>x.id).slice(0,4),info.tieRunIdsDesc);

      // Run-only lookup derives plan_revision_id and plan_digest correctly (no legacy parseProjectRun breakage).
      const extRun=await realClient.dagRun(info.pid,info.extRunId);
      assert.equal(extRun.state,"WAITING_EXTERNAL");
      assert.equal(extRun.plan_revision_id,info.mainPlanId);
      assert.equal(extRun.plan_digest,info.mainPlanDigest);
      assert.ok(extRun.available_actions.includes("resume")&&extRun.available_actions.includes("cancel"));
      // Cross-project read is rejected by backend.
      await assert.rejects(()=>realClient.dagRun(info.otherPid,info.extRunId),(e:unknown)=>e instanceof StudioHttpError&&e.status===404);
    });

    await t.test("task detail inputs/parameters/outputs/upstream/attempts/handoffs and double log redaction",async()=>{
      const extRun=await realClient.dagRun(info.pid,info.extRunId);
      const aTask=extRun.tasks.find(x=>x.task_id==="a")!;
      assert.equal(aTask.status,"SUCCEEDED");
      assert.ok(aTask.attempts.length>=1,"attempt briefs exposed on run task");

      const td=await realClient.dagTaskDetail(info.pid,info.extRunId,"a");
      assert.equal(td.status,"SUCCEEDED");
      assert.deepEqual(td.downstream,["b"]);
      assert.ok(td.parameters&&(td.parameters as Dict).emit,"parameters present");
      assert.ok(td.output,"output present");
      assert.ok(td.attempts.length>=1);
      assert.ok(td.node);

      const extTd=await realClient.dagTaskDetail(info.pid,info.extRunId,"ext");
      assert.equal(extTd.status,"WAITING_EXTERNAL");
      assert.deepEqual(extTd.upstream,["b"]);
      assert.ok(extTd.handoffs.length>=1,"external handoff listed on task detail");
      assert.ok(extTd.handoffs[0]!.cursor,"handoff sealed cursor present (checkpoint)");

      // Server is the first redaction layer for BOTH named keys and secrets embedded in
      // values (R4 review fix); the parsed client result must stay redacted through its own
      // second layer and keep the non-secret text.
      const rawResp=await fetch(`${baseUrl}/api/v1/projects/${info.pid}/runs/${info.extRunId}/logs?after=0&limit=500`);
      const rawText=await rawResp.text();
      assert.ok(!rawText.includes("hunter2-secret"),"server redacts password field");
      assert.ok(!rawText.includes("hunter2-inline"),"server redacts inline password string in note value");
      assert.ok(!rawText.includes("sk-abcdef1234567890"),"server redacts token value in note");
      assert.ok(rawText.includes("visible audit line"),"server keeps non-secret note text");
      assert.ok(rawText.includes("password=***REDACTED***"),"server value redaction is in-place, not destructive");

      const parsedLogs=await realClient.dagRunLogs(info.pid,info.extRunId,{after:0,limit:500});
      const clientJson=JSON.stringify(parsedLogs);
      assert.ok(!clientJson.includes("hunter2-inline"),"client parser keeps inline password string redacted");
      assert.ok(!clientJson.includes("sk-abcdef1234567890"),"client parser keeps sk- token redacted");
      assert.ok(!clientJson.includes("sk-test-123"),"client parser preserves server redaction of api_key");
      assert.ok(clientJson.includes("visible audit line"),"non-secret note text preserved");

      // Log cursor keyset pagination has no duplicates and terminates.
      const seenSeq:number[]=[];
      let after=0;
      for(let i=0;i<50;i++){
        const lp=await realClient.dagRunLogs(info.pid,info.extRunId,{after,limit:3});
        for(const item of lp.items)seenSeq.push(item.sequence);
        if(!lp.has_more)break;
        assert.ok(lp.next>after,"log cursor advances");
        after=lp.next;
      }
      assert.equal(new Set(seenSeq).size,seenSeq.length);
      assert.ok(seenSeq.length>=6);
    });

    await t.test("real checkpoints/metrics/environment & attempts on COMPLETE run (real CPU execution, not faked)",async()=>{
      const run=await realClient.dagRun(info.pid,info.compRunId);
      assert.equal(run.state,"COMPLETE");
      assert.equal(run.terminal,true);
      assert.equal(run.available_actions.length,0);
      assert.ok(run.stages.length===2,"two committed stage receipts persisted");
      const curvesRun=run;
      const curves=buildDagCurves({run:curvesRun,logs:[]});
      assert.ok(curves.metrics.some(s=>s.label==="loss"),"loss curve points from real task outputs");
      const td=await realClient.dagTaskDetail(info.pid,info.compRunId,"n1",{attempt:1});
      assert.equal(td.attempts.length,1,"attempt filter returns exact attempt");
      assert.equal(td.attempts[0]!.status,"SUCCEEDED");
    });

    await t.test("POST /runs/{id}/actions real CAS: pause, wrong-generation 409, resume, cancel, retry (no fake completion)",async()=>{
      let r=await realClient.dagRun(info.pid,info.actionRunId);
      assert.equal(r.state,"QUEUED");
      r=await realClient.dagRunAction(info.pid,r.id,{action:"pause",expected_generation:r.generation,background:false});
      assert.equal(r.state,"PAUSED");
      const gen=r.generation;
      await assert.rejects(
        ()=>realClient.dagRunAction(info.pid,r.id,{action:"resume",expected_generation:gen+999,background:false}),
        (e:unknown)=>e instanceof StudioHttpError&&e.status===409,
      );
      const afterBad=await realClient.dagRun(info.pid,r.id);
      assert.equal(afterBad.state,"PAUSED","failed CAS left run untouched");

      r=await realClient.dagRunAction(info.pid,afterBad.id,{action:"resume",expected_generation:afterBad.generation,background:false});
      assert.equal(r.state,"QUEUED");
      r=await realClient.dagRunAction(info.pid,r.id,{action:"cancel",expected_generation:r.generation,background:false});
      assert.equal(r.state,"CANCELLED");
      r=await realClient.dagRunAction(info.pid,r.id,{action:"retry",expected_generation:r.generation,background:false});
      assert.equal(r.state,"QUEUED","retry on CANCELLED via /actions returns real QUEUED state");
    });

    await t.test("diagnostic chat via real /chats persists redacted text with intent=diagnostic and never executes",async()=>{
      const session=diagnosticSessionId({planId:info.mainPlanId,runId:info.extRunId,taskId:"ext"});
      let view=await realClient.dagChatView(info.pid,session);
      assert.equal(view.messages.length,0);
      assert.equal(view.execution_started,false);
      assert.equal(view.training_authorized,false);
      view=await realClient.dagChatSend(info.pid,session,{text:"任务 ext 为什么等待？password=chatsecret123 token=sk-chatsecret999888",request_key:"diag-req-live-1"});
      assert.ok(view.messages.length>=2,"user + system messages persisted");
      assert.equal(view.execution_started,false);
      assert.equal(view.training_authorized,false);
      // Verify what server actually stored on disk-backed chat store: secret never reached server.
      const rawChat=await (await fetch(`${baseUrl}/api/v1/projects/${info.pid}/chats/${session}/messages`)).json() as Dict;
      const rawTxt=JSON.stringify(rawChat);
      assert.ok(!rawTxt.includes("chatsecret123"),"client redacted secret BEFORE POST /chats reached server");
      assert.ok(!rawTxt.includes("sk-chatsecret999888"));
      assert.ok(rawTxt.includes("任务 ext 为什么等待"));
      assert.equal(rawChat.training_authorized,false);
      // Idempotent replay with same request_key returns same committed messages without duplicates.
      const replay=await realClient.dagChatSend(info.pid,session,{text:"任务 ext 为什么等待？password=chatsecret123 token=sk-chatsecret999888",request_key:"diag-req-live-1"});
      assert.equal(replay.messages.length,view.messages.length);
    });

    await t.test("controller log cursor + transport disconnect recovery against REAL FastAPI ledger (zero dup, zero loss, redacted)",async()=>{
      let state=dagWorkbenchInitialState(info.pid);
      const dispatch=(a:DagWorkbenchAction)=>{state=dagWorkbenchReducer(state,a);};
      let nowTick=1000000;
      const controller=createDagExecutionController({
        project:info.pid,client,getState:()=>state,dispatch,
        autoPoll:false,now:()=>(nowTick+=100),random:()=>0,
      });
      try{
        await controller.start({deepLink:{projectId:info.pid,planId:info.mainPlanId,runId:info.extRunId,taskId:"a",attempt:null},storageFallback:false});
        assert.equal(state.planId,info.mainPlanId);
        assert.equal(state.selectedTaskId,"a");
        assert.equal(state.taskDetail?.task_id,"a");
        assert.equal(state.taskError,null);
        assert.ok(state.logs.length>=5,"initial logs pulled via real cursor pages");
        assert.equal(state.logStatus,"live");

        const cursorBefore=state.logCursor;
        const lastAtBefore=state.lastLogUpdatedAt;
        cutLogs=true;
        await controller.pullLogs({force:true});
        assert.equal(state.logStatus,"offline");
        assert.equal(state.logCursor,cursorBefore);
        assert.equal(state.lastLogUpdatedAt,lastAtBefore);

        // Emit REAL server ledger events while /logs transport is cut.
        for(let i=0;i<3;i++){
          const r=await sendLiveCmd(workDir,{op:"event",run_id:info.extRunId,kind:"AUDIT_NOTE",
            detail:{task_id:"a",offline_seq:i+1,note:`during-offline-${i+1} password=hunter2-during api_key=sk-during123456789`}});
          assert.equal(r.ok,true,JSON.stringify(r));
        }

        cutLogs=false;
        await controller.retryNow();
        assert.equal(state.logStatus,"live");
        assert.equal(state.logCursor>cursorBefore,true,"cursor advanced past new real server events");
        const seqs=state.logs.map(l=>l.sequence);
        assert.equal(new Set(seqs).size,seqs.length,"zero duplicate sequences after disconnect recovery");
        assert.deepEqual(seqs,[...seqs].sort((a,b)=>a-b),"strictly ascending sequences");
        assert.ok(seqs.every(s=>s>=1));
        const sJson=JSON.stringify(state.logs);
        assert.ok(sJson.includes("during-offline-3"),"events created during outage were recovered");
        assert.ok(!sJson.includes("hunter2-during"),"recovered logs redacted");
        assert.ok(!sJson.includes("sk-during123456789"),"recovered api_key value redacted");
        assert.equal(state.reconnectCount,1);
        assert.ok(state.reconnectHistory.some(h=>h.kind==="disconnect"));
        assert.ok(state.reconnectHistory.some(h=>h.kind==="reconnect"));
        assert.ok(logRequestAfter.includes(cursorBefore),"first failed pull after outage used exact last cursor");

        // Attempt deep link for nonexistent task: real 404 -> taskError set, taskDetail null (never another task's detail), URL run/task preserved.
        const okBad=await controller.selectTask("no-such-task-06b",null);
        assert.equal(okBad,false);
        assert.equal(state.selectedTaskId,"no-such-task-06b");
        assert.equal(state.taskDetail,null);
        assert.ok(state.taskError);

        // Deep link with wrong attempt filter on real task still works and filters attempts/events.
        await controller.selectTask("a",1);
        assert.equal(state.taskError,null);
        assert.equal(state.taskDetail?.task_id,"a");
        assert.equal(state.taskAttempt,1);
      }finally{controller.dispose();}
    });
  }finally{
    if(handle)await stopLiveServer(handle.child,workDir);
    await rm(workDir,{recursive:true,force:true}).catch(()=>{});
  }
},{timeout:240000});
