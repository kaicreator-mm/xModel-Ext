import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {App} from "../../../apps/web/src/App.tsx";
import {parseObjective} from "../../../apps/web/src/api.ts";
import {parseStudioRoute,studioHash} from "../../../apps/web/src/route.ts";
import {chatPage,dagPage,listPage} from "../../../apps/web/src/elements/vendor/index.mjs";

const webRequire=createRequire(new URL("../../../apps/web/package.json",import.meta.url));
const React=webRequire("react") as typeof import("react");
const {renderToStaticMarkup}=webRequire("react-dom/server") as typeof import("react-dom/server");
const root=new URL("../../../",import.meta.url);
const vendor=new URL("./apps/web/src/elements/vendor/",root);

test("R6 modern routes and old deep links retain project and return path",()=>{
  const modern=parseStudioRoute("#/projects/p1/datasets");
  assert.deepEqual(modern,{page:"datasets",project:"p1",legacyPage:"projects"});
  assert.equal(studioHash(modern),"#/projects/p1/datasets");
  assert.deepEqual(parseStudioRoute("#runs","?project=p1"),{page:"legacy",project:"p1",legacyPage:"runs"});
  assert.deepEqual(parseStudioRoute("","?page=evaluation&project=p1"),{page:"legacy",project:"p1",legacyPage:"evaluation"});
  assert.deepEqual(parseStudioRoute("#/legacy/artifacts/p2"),{page:"legacy",project:"p2",legacyPage:"artifacts"});
  assert.equal(parseStudioRoute("#/projects/new/home").project,null);
  assert.equal(parseStudioRoute("#/projects/%E0%A4%A/models").project,null);
});

test("de-ui snapshot matches pinned SHA-256 and real exports",()=>{
  const pin=JSON.parse(readFileSync(new URL("pin.json",vendor),"utf8"));
  assert.equal(pin.commit,"b0a047437a0cc9efb9d621861cffa2593d8a2e81");
  assert.equal(pin.license.status,"NOT_DECLARED_UPSTREAM");
  for(const [name,record] of Object.entries<{sha256:string}>(pin.files)){
    const bytes=readFileSync(new URL(name,vendor));
    assert.equal(createHash("sha256").update(bytes).digest("hex"),record.sha256,name);
  }
  assert.equal(typeof chatPage,"function");
  assert.equal(typeof dagPage,"function");
  assert.equal(typeof listPage,"function");
});

test("real de-ui pure views handle empty, filtering and dependencies",()=>{
  assert.deepEqual(listPage({rows:[],columns:["name"],page:1,size:10}).visible,[]);
  assert.equal(listPage({rows:[{id:"1",name:"Alpha"},{id:"2",name:"Beta"}],columns:["name"],query:"alp",page:1,size:10}).total,1);
  assert.deepEqual(dagPage([{id:"A",label:"A",status:"done",dependsOn:[]},{id:"B",label:"B",status:"pending",dependsOn:["A"]}]).ready,["B"]);
  assert.throws(()=>dagPage([{id:"A",label:"A",status:"pending",dependsOn:["A"]}]),/CYCLE/);
  assert.equal(chatPage({messages:[{id:"m1",role:"system",text:"本地草案"}],query:"本地"}).total,1);
});

test("objective parser rejects invalid or cross-shape responses",()=>{
  const value={project_id:"p1",kind:"objective",id:"default",revision:0,digest:null,state:"DRAFT",objective:{languages:["zh","my"],domain:"mobile",deployment:"offline",quality_priorities:["domain_quality"],comparator:null}};
  assert.equal(parseObjective(value).objective.languages.length,2);
  assert.throws(()=>parseObjective({...value,objective:{...value.objective,languages:"zh,my"}}));
});

test("formal shell renders home, five entries and settings without a demo server",()=>{
  const client={workspace:async()=>({projects:[],resources:[],capabilities:{}}),createProject:async()=>{throw Error("not used")}};
  const html=renderToStaticMarkup(<App client={client}/>);
  for(const label of ["工作台","模型库","数据集","训练模板","执行计划","训练环境","设置"])assert.match(html,new RegExp(label));
  assert.match(html,/从目标开始 · 可接续草案/);
});
