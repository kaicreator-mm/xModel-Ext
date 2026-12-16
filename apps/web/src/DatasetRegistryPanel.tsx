import {useState} from "react";
import {Alert,Button,Input,Select,Space,Table,Typography} from "antd";
import type {ToolClient} from "./api.ts";
type Version={version_id:string;name:string;schema:string;summary?:{rows:number};parents:string[];tags:string[]};
export function DatasetRegistryPanel({project,client,suggestedPath,disabled,onUse}:{project:string;client:ToolClient;suggestedPath:string;disabled:boolean;onUse:(p:string)=>void}){
 const [versions,setVersions]=useState<Version[]>([]);const [name,setName]=useState("");const [path,setPath]=useState("");const [plan,setPlan]=useState("");const [schema,setSchema]=useState("translation");const [tags,setTags]=useState("");const [parent,setParent]=useState<string|undefined>();const [left,setLeft]=useState<string|undefined>();const [right,setRight]=useState<string|undefined>();const [result,setResult]=useState<Record<string,unknown>|null>(null);const [view,setView]=useState("full");const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 const locked=disabled||busy;
 async function refresh(){const r=await client.datasetRegistry(project,"");setVersions((Array.isArray(r.versions)?r.versions:[]) as Version[])}
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const opts=versions.map(v=>({label:v.name+" · "+v.schema+" · "+v.version_id.slice(0,10),value:v.version_id}));
 const labels=()=>tags.split(",").map(x=>x.trim()).filter(Boolean);
 return <Space direction="vertical" style={{width:"100%"}}>
  <Alert type="info" message="仅管理 FIT 候选版本；注册、合并、导出不代表已通过语义评价或训练准入。原始文件不会覆盖。"/>
  {error&&<Alert type="error" message={error}/>}
  <Button disabled={locked} onClick={()=>void act(refresh)}>加载 / 刷新数据版本</Button>
  <Space wrap><Input placeholder="数据集名称" value={name} maxLength={120} disabled={locked} onChange={e=>setName(e.target.value)}/><Select value={schema} disabled={locked} onChange={setSchema} options={[{label:"翻译",value:"translation"},{label:"指令问答",value:"instruction"}]}/><Input placeholder="标签，逗号分隔" value={tags} disabled={locked} onChange={e=>setTags(e.target.value)}/></Space>
  <Space.Compact block><Input placeholder="FIT JSONL 路径" value={path} disabled={locked||!!plan} onChange={e=>setPath(e.target.value)}/><Button disabled={locked||!suggestedPath||!!plan} onClick={()=>setPath(suggestedPath)}>使用当前文件</Button></Space.Compact>
  <Input placeholder="或生成计划 ID（与文件二选一）" value={plan} disabled={locked||!!path} onChange={e=>setPlan(e.target.value)}/>
  <Select allowClear placeholder="可选父版本" style={{width:"100%"}} value={parent} disabled={locked} onChange={setParent} options={opts}/>
  <Button type="primary" disabled={locked||!name.trim()||!!path.trim()===!!plan.trim()} onClick={()=>void act(async()=>{setResult(await client.datasetRegistry(project,"/register",{name:name.trim(),schema_type:schema,path:path.trim()||null,plan_id:plan.trim()||null,tags:labels(),parents:parent?[parent]:[]}));await refresh()})}>注册不可变候选版本</Button>
  <Table size="small" rowKey="version_id" pagination={{pageSize:8}} dataSource={versions} columns={[{title:"数据集",dataIndex:"name"},{title:"模式",dataIndex:"schema"},{title:"条数",render:(_,v)=>v.summary?.rows},{title:"版本",render:(_,v)=>v.version_id.slice(0,12)},{title:"操作",render:(_,v)=><Button size="small" disabled={locked} onClick={()=>void act(async()=>setResult(await client.datasetRegistry(project,"/"+v.version_id)))}>预览</Button>}]}/>
  <Space wrap><Select placeholder="左版本" style={{width:240}} value={left} disabled={locked} onChange={setLeft} options={opts}/><Select placeholder="右版本" style={{width:240}} value={right} disabled={locked} onChange={setRight} options={opts}/><Button disabled={locked||!left||!right} onClick={()=>void act(async()=>setResult(await client.datasetRegistry(project,"/diff",{left,right})))}>比较差分</Button><Button disabled={locked||!left||!right||left===right} onClick={()=>void act(async()=>{setResult(await client.datasetRegistry(project,"/merge",{left,right,tags:labels()}));await refresh()})}>合并为新版本</Button></Space>
  {result&&<><details open><summary>版本信息 / 差分与预览</summary><pre className="result-json">{JSON.stringify(result,null,2)}</pre></details>
   {typeof result.candidate_path==="string"&&<Button disabled={locked} onClick={()=>onUse(String(result.candidate_path))}>选择为 Dataset Factory 现有候选</Button>}
   {result.scope==="FIT_DATASET_VERSION"&&<Space wrap><Select value={view} disabled={locked} onChange={setView} options={[{label:"完整血缘 JSONL",value:"full"},{label:"训练候选视图",value:"training"},{label:"仅输入校准视图",value:"calibration"}]}/><Button disabled={locked} onClick={()=>void act(async()=>{const r=await client.datasetRegistry(project,"/"+String(result.version_id)+"/export?view="+view);if(typeof r.jsonl!=="string")throw Error("无效导出");const u=URL.createObjectURL(new Blob([r.jsonl],{type:"application/x-ndjson"}));const a=document.createElement("a");a.href=u;a.download=String(result.version_id).slice(0,16)+"-"+view+".jsonl";a.click();URL.revokeObjectURL(u)})}>导出</Button></Space>}
  </>}
 </Space>
}
