/* Actual loopback browser test for the DF14 Dataset Studio with a controlled
 * local provider: an isolated state root, a stubbed DeepSeek adapter inside
 * the service process (factory_browser_service.py) and no external request.
 * Usage:
 *   node factory_browser_smoke.mjs <playwright module path> <asset root>
 *       <evidence path> [url] [--mode positive|noteacher]
 * The caller starts the existing FastAPI service (factory_browser_service.py)
 * and the Vite dev/preview server; no mocks inside the browser.
 */
import assert from "node:assert/strict";
import {mkdir,writeFile} from "node:fs/promises";
import {resolve,join} from "node:path";
import {statSync} from "node:fs";
import {pathToFileURL} from "node:url";

const argv=process.argv.slice(2);
const modeArg=argv.indexOf("--mode");
const mode=modeArg>=0?argv.splice(modeArg,2)[1]:"positive";
const [modulePath,assetRoot,evidence,url="http://127.0.0.1:41782"]=argv;
assert(modulePath&&assetRoot&&evidence);
assert(["positive","noteacher"].includes(mode));
assert(["127.0.0.1","localhost"].includes(new URL(url).hostname));
const resolvedModule=resolve(modulePath);
let moduleUrl=pathToFileURL(resolvedModule);
try{if(statSync(resolvedModule).isDirectory())moduleUrl=pathToFileURL(join(resolvedModule,"index.js"))}catch{/* caller passed a file */}
const moduleNamespace=await import(moduleUrl);
const chromium=moduleNamespace.chromium??moduleNamespace.default?.chromium;
assert(chromium,"playwright module must export chromium");
await mkdir(evidence,{recursive:false});
const browser=await chromium.launch({headless:true});
const page=await browser.newPage({viewport:{width:1440,height:1000}});
page.setDefaultTimeout(30000);
const errors=[],responses=[],witness={};
page.on("pageerror",e=>errors.push(String(e)));
page.on("console",m=>{if(m.type()==="error")console.log("CONSOLE",m.text())});
const button=(name)=>page.getByRole("button",{name,exact:true});
async function menu(name){await page.getByRole("menuitem",{name,exact:true}).click();}
async function request(name,suffix,method="POST",status=200){
 const pending=page.waitForResponse(r=>new URL(r.url()).pathname.endsWith(suffix)&&r.request().method()===method,{timeout:120000});
 await button(name).click();
 const r=await pending;const body=await r.json();assert.equal(r.status(),status,JSON.stringify(body));
 responses.push({suffix,method,status});return body;
}
async function requestMatch(name,predicate,method="GET",status=200){
 const pending=page.waitForResponse(r=>predicate(r)&&r.request().method()===method,{timeout:120000});
 await button(name).click();
 const r=await pending;const body=await r.json();assert.equal(r.status(),status,JSON.stringify(body));
 responses.push({matched:r.url(),method,status});return body;
}
async function select(label,value){
 const control=page.getByRole("combobox",{name:label,exact:true});
 assert(await control.isEnabled(),"combobox "+label+" must be enabled");
 await control.focus();await control.press("ArrowDown");
 await page.getByRole("option",{name:value,exact:true}).click();
}
try{
 await page.goto(url);
 await page.getByText("服务已连接",{exact:true}).waitFor();
 await page.getByLabel("项目名称",{exact:true}).fill("R44-df14-studio");
 await page.getByLabel("特化领域",{exact:true}).fill("translation");
 witness.project=await request("创建项目","/projects","POST",201);
 await menu("教师生成");
 await page.getByText("未加载方法目录；启动、导入与资产浏览不依赖教师配置。",{exact:true}).waitFor();
 witness.methods=await request("加载方法目录","/dataset-factory/methods","GET");
 assert.equal(witness.methods.methods.length,9);
 assert.equal(witness.methods.scope,"CANDIDATE_ONLY");
 await page.getByText("方法目录（九种候选方法）",{exact:true}).waitFor();
 await select("工厂方法",mode==="positive"?"response_distillation · 种子":"seed_expand · 种子");
 await select("工厂输出类型","翻译");
 await page.getByLabel("工厂导入文件",{exact:true}).fill(join(assetRoot,"fit.jsonl"));
 witness.columns=await request("读取校验和与字段","/data/columns");
 assert.match(witness.columns.source_sha256,/^[a-f0-9]{64}$/);
 await page.getByLabel("工厂导入名称",{exact:true}).fill("smoke-fit");
 witness.imported=await request("导入为 FIT 候选版本","/dataset-factory/import");
 assert.equal(witness.imported.scope,"TYPED_DATASET_VERSION");
 assert.equal(witness.imported.data_admission,"UNKNOWN");
 assert.equal(witness.imported.asset.kind,"translation");
 witness.detail=await request("加载版本详情","/dataset-factory/assets/"+witness.imported.version_id,"GET");
 assert.equal(witness.detail.preview.length,2);
 await page.getByRole("row").filter({has:page.getByRole("cell",{name:"医院",exact:true})}).getByRole("checkbox").check();
 await page.getByRole("row").filter({has:page.getByRole("cell",{name:"车站",exact:true})}).getByRole("checkbox").check();
 if(mode==="noteacher"){
   await page.getByRole("checkbox",{name:"包含种子标签（该类方法必须）",exact:true}).check();
 }
 await page.getByLabel("工厂需求简介",{exact:true}).fill("旅游与客服领域的候选数据需求（数据性描述）");
 const count=page.getByLabel("工厂候选数",{exact:true});
 await count.fill("2");await count.press("Tab");
 const budget=page.getByLabel("工厂组合预算",{exact:true});
 await budget.fill("1");await budget.press("Tab");
 witness.plan=await request("生成精确计划预览","/dataset-factory/plan");
 assert.equal(witness.plan.planned_requests,2);
 assert.equal(witness.plan.requires_explicit_approval,true);
 witness.remoteConfigured=witness.plan.remote_configured;
 if(mode==="noteacher"){
   assert.equal(witness.remoteConfigured,false);
   await page.getByText("未配置：需在服务端配置教师路由后执行",{exact:true}).waitFor();
   await page.getByRole("checkbox",{name:/我确认按上述精确计划执行真实教师生成/}).check();
   assert.equal(await button("启动工厂运行").isEnabled(),false,"无教师路由时启动必须禁用");
   await page.screenshot({path:join(evidence,"noteacher.png"),fullPage:true});
   assert.deepEqual(errors,[]);
   console.log("BROWSER_FACTORY_NOTEACHER_PASS",browser.version(),witness.plan.plan_id);
 }else{
   assert.equal(witness.remoteConfigured,true);
   await page.getByRole("checkbox",{name:/我确认按上述精确计划执行真实教师生成/}).check();
   witness.accepted=await request("启动工厂运行","/dataset-factory/run");
   assert.equal(witness.accepted.background,true);
   witness.runId=witness.accepted.run.id;
   await page.getByText("已完成 4/4").waitFor({timeout:120000});
   await page.getByText("匹配对照版本（compose 基线）").waitFor();
   witness.experience=await request("查询工厂经验","/dataset-factory/experience","GET");
   assert.equal(witness.experience.length,1);
   assert.equal(witness.experience[0].outcome,"SCOPED_SUCCESS");
   witness.finalVersion=witness.experience[0].versions[0];
   witness.published=await requestMatch("查看发布候选详情",
     r=>new URL(r.url()).pathname.endsWith("/dataset-factory/assets/"+witness.finalVersion));
   assert.equal(witness.published.scope,"TYPED_DATASET_VERSION");
   assert.equal(witness.published.version_id,witness.finalVersion);
   assert.equal(witness.published.training_authorized,false);
   assert(witness.published.preview.some(r=>r.target==="ဆေးရုံ"));
   await page.getByText("实际数据贡献（来自持久化经验与资产）",{exact:true}).waitFor();
   await page.screenshot({path:join(evidence,"factory-complete.png"),fullPage:true});
   assert.deepEqual(errors,[]);
   console.log("BROWSER_FACTORY_PASS",browser.version(),witness.runId,witness.published.version_id.slice(0,12));
 }
}catch(e){await page.screenshot({path:join(evidence,"failure.png"),fullPage:true});await writeFile(join(evidence,"failure.txt"),await page.locator("body").innerText());throw e;}
finally{await writeFile(join(evidence,"receipt.json"),JSON.stringify({mode,browser:browser.version(),responses,errors,witness},null,2));await browser.close();}
