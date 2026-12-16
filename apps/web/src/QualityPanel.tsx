import {useState} from "react";
import {Alert,Button,Checkbox,Input,InputNumber,Select,Space,Table,Typography} from "antd";
import type {ToolClient} from "./api.ts";
type Repair={row:number;changes:Record<string,string>};
type Finding={row:number;id:string|null;status:string;reasons:string[];content?:Record<string,string>};
export function QualityPanel({project,client,source,disabled,onSaved}:{project:string;client:ToolClient;source:Record<string,unknown>;disabled:boolean;onSaved:(path:string)=>void}){
  const [threshold,setThreshold]=useState(.85);
  const [language,setLanguage]=useState(true);
  const [report,setReport]=useState<Record<string,unknown>|null>(null);
  const [sourceSha,setSourceSha]=useState<string|null>(null);
  const [repairs,setRepairs]=useState<Repair[]>([]);
  const [selected,setSelected]=useState<number|null>(null);
  const [changes,setChanges]=useState<Record<string,string>>({});
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const locked=disabled||busy;
  const preview=(Array.isArray(report?.review_preview)?report.review_preview:[]) as Finding[];
  const findings=(Array.isArray(report?.findings)?report.findings:[]) as Finding[];
  async function run(save=false,next=repairs){
    setBusy(true);setError("");
    try{
      const r=await client.quality(project,{...source,near_threshold:threshold,check_language:language,repairs:next,...(sourceSha&&(save||next.length)?{expected_source:sourceSha}:{}),...(save?{expected_report:report?.report_id}:{})},save);
      setSourceSha(String(r.source_sha256));setReport(r);setSelected(null);setChanges({});setRepairs(next);
      if(save)onSaved(String(r.candidate_path));
    }catch(e){setReport(null);setSourceSha(null);setRepairs([]);setSelected(null);setChanges({});setError(e instanceof Error?e.message:String(e));}finally{setBusy(false)}
  }
  return <Space direction="vertical" style={{width:"100%",marginTop:12}}>
    <Alert type="info" message="规则质量筛选：精确重复排除，冲突及近似样本进入复核。未验证语义正确性；原始文件不改动。"/>
    {error&&<Alert type="error" message={error}/>}
    <Space wrap>近似匹配阈值 <InputNumber min={.7} max={1} step={.05} value={threshold} disabled={locked} onChange={v=>{setThreshold(v??.85);setReport(null)}}/>
      <Checkbox checked={language} disabled={locked} onChange={e=>{setLanguage(e.target.checked);setReport(null)}}>翻译语种脚本提示</Checkbox>
      <Button disabled={locked} loading={busy} onClick={()=>void run()}>筛选数据质量</Button>
      {repairs.length>0&&<Button disabled={locked} onClick={()=>void run(false,[])}>清除 {repairs.length} 项修正并重新筛选</Button>}
    </Space>
    {report&&<>
      <Typography.Text>共 {String(report.rows)} 条 · 可用候选 {String(report.accepted)} · 待复核 {String(report.review)} · 拒绝 {String(report.rejected)}</Typography.Text>
      {report.near_scan_truncated===true&&<Alert type="warning" message="近似扫描达到资源上限，可能有未发现的相似项。"/>}
      <Table size="small" rowKey="row" pagination={{pageSize:8}} dataSource={findings} columns={[{title:"行号（从0开始）",dataIndex:"row"},{title:"状态",dataIndex:"status"},{title:"原因",dataIndex:"reasons",render:v=>Array.isArray(v)?v.join(", "):String(v)}]}/>
      {preview.length>0&&<><Select placeholder="选择待修正样本" style={{width:"100%"}} value={selected??undefined} disabled={locked} onChange={v=>{setSelected(v);setChanges({...preview.find(r=>r.row===v)?.content})}} options={preview.map(r=>({label:"第 "+r.row+" 行 · "+r.reasons.join(", "),value:r.row}))}/>
        {selected!==null&&<>{Object.entries(changes).map(([k,v])=><div key={k}><Typography.Text>{k}</Typography.Text><Input.TextArea value={v} maxLength={4096} disabled={locked} onChange={e=>setChanges(x=>({...x,[k]:e.target.value}))}/></div>)}
          <Button disabled={locked} onClick={()=>void run(false,[...repairs.filter(r=>r.row!==selected),{row:selected,changes}])}>应用内容修正并重新筛选</Button></>}
      </>}
      <details><summary>质量统计、覆盖及候选预览</summary><pre className="result-json">{JSON.stringify({reason_counts:report.reason_counts,coverage:report.coverage,preview:report.preview,report_id:report.report_id},null,2)}</pre></details>
      <Button type="primary" disabled={locked||Number(report.accepted)<=0||report.state==="CANDIDATE_SAVED"||selected!==null} onClick={()=>void run(true)}>保存筛选后候选，供数据建设复用</Button>
      {report.state==="CANDIDATE_SAVED"&&<Typography.Text copyable>{String(report.candidate_path)}</Typography.Text>}
    </>}
  </Space>
}
