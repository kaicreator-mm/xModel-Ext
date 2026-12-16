import {useState} from "react";
import {Alert,Button,Checkbox,Input,InputNumber,Space,Table,Typography} from "antd";
import type {ToolClient} from "./api.ts";
export function IterationPanel({project,client,plan,existingPath,disabled,onSaved,onNext}:{project:string;client:ToolClient;plan:Record<string,unknown>;existingPath:string;disabled:boolean;onSaved:(path:string)=>void;onNext:(r:Record<string,unknown>)=>void}){
 const spec=plan.spec as Record<string,unknown>;
 const requiresBase=!!spec.existing_file_sha256&&!spec.iteration_parent;
 const [path,setPath]=useState(requiresBase?existingPath:"");
 const [budget,setBudget]=useState(20);
 const [threshold,setThreshold]=useState(.85);
 const [language,setLanguage]=useState(true);
 const [report,setReport]=useState<Record<string,unknown>|null>(null);
 const [retry,setRetry]=useState(false);
 const [busy,setBusy]=useState(false);
 const [error,setError]=useState("");
 const locked=disabled||busy;
 function reset(){setReport(null);setRetry(false)}
 async function run(commit=false){
   setBusy(true);setError("");
   try{
     const input={existing_path:requiresBase?path.trim():null,budget,near_threshold:threshold,check_language:language,...(commit?{expected_feedback:report?.feedback_id,retry}:{})};
     const r=await client.datasetFeedback(project,String(plan.plan_id),input,commit);
     setReport(r);
     if(commit&&typeof r.candidate_path==="string")onSaved(r.candidate_path);
   }catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}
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
   <Button disabled={locked||(requiresBase&&!path.trim())} onClick={()=>void run()}>复评并计算剩余缺口</Button></Space>
   {report&&<>
     <Typography.Text>第 {String(report.round)} 轮 · 有效候选 {String(report.effective_rows)} 条 · 缺口 {String(report.before_gap)} → {String(report.remaining_gap)}</Typography.Text>
     <Table size="small" rowKey="id" pagination={false} dataSource={Array.isArray(report.coverage)?report.coverage:[]} columns={[{title:"需求",dataIndex:"id"},{title:"目标",dataIndex:"target_groups"},{title:"有效覆盖",dataIndex:"existing_groups"},{title:"缺口",dataIndex:"initial_gap"},{title:"下一轮新增",dataIndex:"planned"}]}/>
     <details><summary>筛选报告与回执</summary><pre className="result-json">{JSON.stringify(report.quality,null,2)}</pre></details>
     {report.state==="TARGET_MET"&&<Alert type="success" message="结构筛选后的覆盖目标已达到；停止生成，尚未取得语义或训练资格。"/>}
     {report.state==="RETRY_REQUIRED"&&report.committed!==true&&<Checkbox checked={retry} disabled={locked} onChange={e=>setRetry(e.target.checked)}>本轮未减少缺口，明确选择新一轮尝试（不重放原请求）</Checkbox>}
     <Space wrap><Button type="primary" disabled={locked||report.committed===true||(report.state==="RETRY_REQUIRED"&&!retry)} onClick={()=>void run(true)}>{report.state==="TARGET_MET"?"保存最终候选":"保存反馈并创建下一轮计划"}</Button>
     {report.committed===true&&typeof report.next_plan_id==="string"&&<Button disabled={locked} onClick={()=>void next()}>打开下一轮计划</Button>}</Space>
     {report.committed===true&&<Typography.Text>已保存迭代回执；新计划仍需独立确认执行。</Typography.Text>}
   </>}
 </Space>
}
