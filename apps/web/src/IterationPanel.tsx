import {useState} from "react";
import {Alert,Button,Checkbox,Input,InputNumber,Select,Space,Table,Typography} from "antd";
import type {ToolClient} from "./api.ts";
type Repair={row:number;changes:Record<string,string>};
type Finding={row:number;reasons:string[];content?:Record<string,string>};
export function IterationPanel({project,client,plan,existingPath,disabled,onSaved,onNext}:{project:string;client:ToolClient;plan:Record<string,unknown>;existingPath:string;disabled:boolean;onSaved:(path:string)=>void;onNext:(r:Record<string,unknown>)=>void}){
 const spec=plan.spec as Record<string,unknown>;
 const requiresBase=!!spec.existing_file_sha256&&!spec.iteration_parent;
 const [path,setPath]=useState(requiresBase?existingPath:"");
 const [budget,setBudget]=useState(20);
 const [threshold,setThreshold]=useState(.85);
 const [language,setLanguage]=useState(true);
 const [report,setReport]=useState<Record<string,unknown>|null>(null);
 const [retry,setRetry]=useState(false);
 const [repairs,setRepairs]=useState<Repair[]>([]);
 const [sourceSha,setSourceSha]=useState<string|null>(null);
 const [selected,setSelected]=useState<number|null>(null);
 const [changes,setChanges]=useState<Record<string,string>>({});
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState("");
 const locked=disabled||busy;
 function reset(){setReport(null);setRetry(false);setRepairs([]);setSourceSha(null);setSelected(null);setChanges({})}
 const quality=report?.quality as Record<string,unknown>|undefined;
 const preview=(Array.isArray(quality?.review_preview)?quality.review_preview:[]) as Finding[];
 async function run(commit=false,stop=false,nextRepairs=repairs){
   setBusy(true);setError("");
   try{
     const input={existing_path:requiresBase?path.trim():null,budget,near_threshold:threshold,check_language:language,repairs:nextRepairs,...(sourceSha&&(commit||nextRepairs.length)?{expected_source:sourceSha}:{}),...(commit?{expected_feedback:report?.feedback_id,retry:stop?false:retry,stop}:{})};
     const r=await client.datasetFeedback(project,String(plan.plan_id),input,commit);
     setReport(r);setRepairs(nextRepairs);setSelected(null);setChanges({});setRetry(false);
     const q=r.quality as Record<string,unknown>|undefined;
     setSourceSha(typeof q?.source_sha256==="string"?q.source_sha256:null);
     if(typeof r.candidate_path==="string")onSaved(r.candidate_path);
   }catch(e){reset();setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}
 }
 async function next(){
   setBusy(true);setError("");
   try{onNext(await client.datasetStatus(project,String(report?.next_plan_id)))}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}
 }
 return <Space direction="vertical" style={{width:"100%",marginTop:12}}>
   <Alert type="info" message="多轮补缺：合并原有候选和本轮生成数据，重新筛选后计算有效覆盖。下一轮默认 Self-Instruct + 困难样本，不自动复用教师上下文或发送请求。"/>
   {error&&<Alert type="error" message={error}/>}
   {requiresBase&&<Input aria-label="原始 FIT 文件" value={path} disabled={locked} onChange={e=>{setPath(e.target.value);reset()}} placeholder="原始计划绑定的 FIT JSONL"/>}
   <Space wrap>下一轮新增上限 <InputNumber min={1} max={80} value={budget} disabled={locked} onChange={v=>{setBudget(v??20);reset()}}/>近似阈值 <InputNumber min={.7} max={1} step={.05} value={threshold} disabled={locked} onChange={v=>{setThreshold(v??.85);reset()}}/><Checkbox checked={language} disabled={locked} onChange={e=>{setLanguage(e.target.checked);reset()}}>语种脚本检查</Checkbox>
   <Button disabled={locked} onClick={()=>void run()}>复评 / 恢复已保存反馈</Button></Space>
   {report&&<>
     <Typography.Text>第 {String(report.round)} 轮 · 有效候选 {String(report.effective_rows)} 条 · 缺口 {String(report.before_gap)} → {String(report.remaining_gap)}</Typography.Text>
     <Table size="small" rowKey="id" pagination={false} dataSource={Array.isArray(report.coverage)?report.coverage:[]} columns={[{title:"需求",dataIndex:"id"},{title:"目标",dataIndex:"target_groups"},{title:"有效覆盖",dataIndex:"existing_groups"},{title:"缺口",dataIndex:"initial_gap"},{title:"下一轮新增",dataIndex:"planned"}]}/>
     <details><summary>筛选报告与回执</summary><pre className="result-json">{JSON.stringify(report.quality,null,2)}</pre></details>
     {report.committed!==true&&preview.length>0&&<><Select placeholder="选择需修正的合并样本" style={{width:"100%"}} value={selected??undefined} disabled={locked} onChange={v=>{setSelected(v);setChanges({...preview.find(r=>r.row===v)?.content})}} options={preview.map(r=>({label:"第 "+r.row+" 行 · "+r.reasons.join(", "),value:r.row}))}/>
       {selected!==null&&<>{Object.entries(changes).map(([k,v])=><div key={k}><Typography.Text>{k}</Typography.Text><Input.TextArea value={v} maxLength={4096} disabled={locked} onChange={e=>setChanges(x=>({...x,[k]:e.target.value}))}/></div>)}
       <Button disabled={locked} onClick={()=>void run(false,false,[...repairs.filter(r=>r.row!==selected),{row:selected,changes}])}>应用修正并重新计算覆盖</Button></>}
       {repairs.length>0&&<Button disabled={locked} onClick={()=>void run(false,false,[])}>清除修正并重新筛选</Button>}
     </>}
     {report.state==="STOPPED"&&<Alert type="warning" message="已明确停止，剩余缺口保留，不创建新计划。"/>}
     {report.state==="TARGET_MET"&&<Alert type="success" message="结构筛选后的覆盖目标已达到；停止生成，尚未取得语义或训练资格。"/>}
     {report.state==="RETRY_REQUIRED"&&report.committed!==true&&<Checkbox checked={retry} disabled={locked} onChange={e=>setRetry(e.target.checked)}>本轮未减少缺口，明确选择新一轮尝试（不重放原请求）</Checkbox>}
     <Space wrap><Button type="primary" disabled={locked||report.committed===true||selected!==null||(report.state==="RETRY_REQUIRED"&&!retry)} onClick={()=>void run(true)}>{report.state==="TARGET_MET"?"保存最终候选":"保存反馈并创建下一轮计划"}</Button>
     {report.committed!==true&&report.state!=="TARGET_MET"&&<Button disabled={locked||selected!==null} onClick={()=>void run(true,true)}>保存当前结果并停止</Button>}
     {report.committed===true&&typeof report.next_plan_id==="string"&&<Button disabled={locked} onClick={()=>void next()}>打开下一轮计划</Button>}</Space>
     {report.committed===true&&<Typography.Text>已保存迭代回执；如有新计划，仍需确认执行。</Typography.Text>}
     {typeof report.candidate_path==="string"&&<Typography.Text copyable>{report.candidate_path}</Typography.Text>}
   </>}
 </Space>
}

// R6 09B additive re-exports (original `IterationPanel` above unchanged).
export {ExperienceAdvisorPanel} from "./templates/ExperienceAdvisorPanel.tsx";
export type {ExperienceAdvisorPanelProps} from "./templates/ExperienceAdvisorPanel.tsx";
export {createExperienceAdvisorHttpClient, ExperienceAdvisorHttpError} from "./templates/experienceAdvisorClient.ts";
export type {ExperienceAdvisorClient} from "./templates/experienceAdvisorClient.ts";
