import assert from "node:assert/strict";
import {mkdir,writeFile} from "node:fs/promises";
import {resolve,join} from "node:path";
import {statSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [modulePath,evidence,url]=process.argv.slice(2);
assert(modulePath&&evidence&&url);
let moduleUrl=pathToFileURL(resolve(modulePath));
if(statSync(moduleUrl.pathname).isDirectory())moduleUrl=pathToFileURL(join(moduleUrl.pathname,"index.js"));
const moduleNamespace=await import(moduleUrl.href);
const chromium=moduleNamespace.chromium??moduleNamespace.default?.chromium;
assert(chromium,"playwright module must export chromium");
await mkdir(evidence,{recursive:false});
const browser=await chromium.launch({headless:true});
const page=await browser.newPage({viewport:{width:1440,height:1100}});
page.setDefaultTimeout(30000);
const errors=[],responses=[];
page.on("pageerror",e=>errors.push(String(e)));
async function request(name,suffix){
 const pending=page.waitForResponse(r=>new URL(r.url()).pathname.endsWith(suffix)&&r.request().method()==="GET");
 await page.getByRole("button",{name,exact:true}).click();
 const response=await pending;assert.equal(response.status(),200);
 const body=await response.json();responses.push({suffix,status:200});return body;
}
try{
 await page.goto(url);
 await page.getByText("服务已连接",{exact:true}).waitFor();
 const project=page.getByRole("combobox",{name:"当前项目",exact:true});
 await project.focus();await project.press("ArrowDown");await project.press("Enter");
 await page.getByText("领域：translation",{exact:true}).waitFor();
 await page.getByRole("menuitem",{name:"教师生成",exact:true}).click();
 const assets=await request("加载 / 刷新资产","/dataset-factory/assets");
 assert.equal(assets.length,4);
 const experiences=await request("查询工厂经验","/dataset-factory/experience");
 const rich=experiences.filter(x=>x.evidence?.comparison);
 assert.equal(rich.length,1);
 const comparison=rich[0].evidence.comparison;
 assert.equal(comparison.report_id,"cb37a2e9da35cfb1ead5749f6c72eedb1d905c772f82a8c5947e852967bd32a9");
 assert.equal(comparison.includes_reference_text,false);
 assert.equal(comparison.adoption,"NOT_DETERMINED");
 await page.getByText(/dev\.my-zh\.delta_chrfpp: -3\.2039388970192135/).waitFor();
 await page.getByText(/dev\.zh-my\.delta_chrfpp: 0\.08358668374543976/).waitFor();
 await page.getByText(/retention\.my-zh\.delta_chrfpp: 0\.5132123741944614/).waitFor();
 await page.getByText(/retention\.zh-my\.delta_chrfpp: 1\.3716153837940361/).waitFor();
 const text=(await page.locator("pre.result-json").allTextContents()).join("\n");
 assert.match(text,/QUALITY_REGRESSION/);
 assert.match(text,/COMPLETION_GAP/);
 assert.match(text,/"observed_count": 12/);
 assert.match(text,/"observed_count": 3/);
 await page.screenshot({path:join(evidence,"actual-contribution.png"),fullPage:true});
 assert.deepEqual(errors,[]);
 await writeFile(join(evidence,"receipt.json"),JSON.stringify({state:"PASS",browser:browser.version(),responses,errors,
   report_id:comparison.report_id,experience_id:rich[0].experience_id,adoption:comparison.adoption,
   deltas:{dev:comparison.dev.metrics,retention:comparison.retention.metrics},demands:comparison.feedback.requests,
   includes_reference_text:comparison.includes_reference_text},null,2));
 console.log("BROWSER_ACTUAL_CONTRIBUTION_PASS",browser.version(),comparison.report_id);
}catch(e){await page.screenshot({path:join(evidence,"failure.png"),fullPage:true});await writeFile(join(evidence,"failure.txt"),await page.locator("body").innerText());throw e;}
finally{await browser.close();}
