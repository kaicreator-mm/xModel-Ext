/* Actual loopback browser test with an isolated state root and synthetic assets.
 * Usage: node studio_browser_smoke.mjs <playwright module path> <asset root> <evidence path> [url]
 * The caller starts the existing FastAPI service and Vite preview; no mocks.
 */
import assert from "node:assert/strict";
import {mkdir,writeFile} from "node:fs/promises";
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
const [modulePath,assetRoot,evidence,url="http://127.0.0.1:41782"]=process.argv.slice(2);
assert(modulePath&&assetRoot&&evidence);
assert(["127.0.0.1","localhost"].includes(new URL(url).hostname));
const {chromium}=await import(pathToFileURL(resolve(modulePath)));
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
async function select(label,value){
 const control=page.getByRole("combobox",{name:label,exact:true});
 assert(await control.isEnabled());
 await control.focus();await control.press("ArrowDown");
 await page.getByRole("option",{name:value,exact:true}).click();
}
try{
 await page.goto(url);
 await page.getByText("服务已连接",{exact:true}).waitFor();
 await page.getByLabel("项目名称",{exact:true}).fill("R43-native-studio");
 await page.getByLabel("特化领域",{exact:true}).fill("translation");
 witness.project=await request("创建项目","/projects","POST",201);
 await menu("产物与经验");
 await page.getByLabel("资产根目录").fill(assetRoot);
 await page.getByLabel("资产模型目录").fill(join(assetRoot,"tiny-local"));
 witness.asset=(await request("注册模型资产","/studio/assets/register")).record;
 await page.getByRole("row").filter({hasText:"tiny-local"}).waitFor();
 witness.assetStatus=await request("校验资产与谱系","/studio/assets/status");
 assert.equal(witness.assetStatus.record.availability,"LOCAL_BYTES_VERIFIED");
 await button("用于模型结构规划").click();
 await select("经验结果筛选","NEGATIVE");
 witness.experience=await request("查询历史经验","/studio/experience","GET");
 assert.equal(witness.experience.experience.count,3);
 await menu("数据管理");
 await page.getByLabel("数据文件",{exact:true}).fill(join(assetRoot,"fit.jsonl"));
 witness.preview=await request("预览数据","/data/preview");
 assert.equal(witness.preview.preview.total,1);
 await page.getByPlaceholder("数据集名称",{exact:true}).fill("R43-fit");
 await button("使用当前文件").click();
 witness.dataset=await request("注册不可变候选版本","/register");
 assert.equal(witness.dataset.scope,"FIT_DATASET_VERSION");
 await menu("特化配方");
 await page.getByLabel("特化领域",{exact:true}).fill("translation");
 assert.equal(await page.getByLabel("规划模型目录").inputValue(),join(assetRoot,"tiny-local"));
 await page.getByRole("checkbox",{name:"减少参数量"}).check();
 await page.getByRole("checkbox",{name:"减少部署体积"}).check();
 witness.advice=await request("规划特化路线","/studio/experience-advice");
 assert.equal(witness.advice.inspection.state,"COMPLETE_METADATA");
 assert.equal(witness.advice.model_advice.runnable,false);
 assert(witness.advice.model_advice.steps.some(s=>s.candidate_route==="native_dense_depth"));
 assert(witness.advice.model_advice.steps.some(s=>s.candidate_route==="x86_dynamic_int8"));
 await page.getByText("相关历史经验（含负结果）",{exact:true}).waitFor();
 witness.demand=await request("派生数据建设需求","/studio/derive-demand");
 assert.equal(witness.demand.state,"DEMAND_ONLY");
 await page.screenshot({path:join(evidence,"studio.png"),fullPage:true});
 witness.methods=await request("加载特化方法目录","/studio/methods","GET");
 assert.equal(witness.methods.methods.length,46);
 witness.preflights=[];
 for(const [family,method] of [["蒸馏","response_kd"],["微调","lora_sft"],["剪枝","layer_prune"],["量化","int8_ptq"]]){
   await select("方法类别",family);await select("特化方法",method);
   const r=await request("预检候选方法","/studio/method-preflight");
   assert.equal(r.method.method_id,method);assert.equal(r.runnable,false);witness.preflights.push(r);
 }
 await button("查看默认教师辅助 LoRA").click();
 await page.getByText("实际配方校验结果",{exact:true}).waitFor();
 witness.plan=await request("生成运行计划","/engineering-fixture/plan");
 assert.equal(witness.plan.namespace,"engineering_fixture");assert.equal(witness.plan.stages.length,11);
 assert.equal(await button("启动工程验证").isEnabled(),false);
 await page.getByRole("checkbox",{name:"我确认执行微型合成 CPU 工程测试（不下载模型）",exact:true}).check();
 witness.run=await request("启动工程验证","/engineering-fixture");
 assert.equal(witness.run.state,"COMPLETE",JSON.stringify(witness.run));assert.equal(witness.run.stages.length,11);
 await menu("评价与对比");
 const compare=page.getByRole("row").filter({has:page.getByRole("cell",{name:"compare",exact:true})});
 let pending=page.waitForResponse(r=>r.url().endsWith("/stages/compare"));
 await compare.getByRole("button",{name:"查看实际结果",exact:true}).click();
 const comp=await pending;assert.equal(comp.status(),200);witness.compare=await comp.json();assert(witness.compare.result.receipt.comparable);
 await menu("产物与经验");
 const exportRow=page.getByRole("row").filter({has:page.getByRole("cell",{name:"export",exact:true})});
 pending=page.waitForResponse(r=>r.url().endsWith("/stages/export"));
 await exportRow.getByRole("button",{name:"查看实际结果",exact:true}).click();
 const ex=await pending;assert.equal(ex.status(),200);witness.export=await ex.json();assert(witness.export.result.report.finite);
 await page.screenshot({path:join(evidence,"export.png"),fullPage:true});
 assert.deepEqual(errors,[]);
 console.log("BROWSER_STUDIO_PASS",browser.version(),witness.run.id,witness.run.stages.length,"methods",witness.methods.methods.length,"preflights",witness.preflights.length);
}catch(e){await page.screenshot({path:join(evidence,"failure.png"),fullPage:true});await writeFile(join(evidence,"failure.txt"),await page.locator("body").innerText());throw e;}
finally{await writeFile(join(evidence,"receipt.json"),JSON.stringify({browser:browser.version(),responses,errors,witness},null,2));await browser.close();}
