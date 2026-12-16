import {useState} from "react";
import {Alert,Button,Card,Input,InputNumber,Select,Space,Table,Tag,Typography} from "antd";
import type {ToolClient} from "./api.ts";
type RecordValue=Record<string,unknown>;
const rows=(v:unknown):RecordValue[]=>Array.isArray(v)?v.filter(x=>!!x&&typeof x==="object"&&!Array.isArray(x)):[];
const text=(v:unknown)=>v==null?"—":typeof v==="string"?v:JSON.stringify(v);
const familyLabels:Record<string,string>={distillation:"蒸馏",fine_tuning:"微调",pruning:"剪枝",quantization:"量化"};
const Json=({value}:{value:unknown})=><pre className="result-json">{JSON.stringify(value,null,2)}</pre>;
export function ExperienceTable({records}:{records:RecordValue[]}){
 return <Table size="small" rowKey="experience_id" dataSource={records} pagination={{pageSize:5}} columns={[
  {title:"方法",render:(_,r)=>text(r.methods)},{title:"结果",render:(_,r)=><Tag>{text(r.outcome)}</Tag>},
  {title:"条件 / 经验",render:(_,r)=><><div>{text(r.condition)}</div><Typography.Text type="secondary">{text(r.lesson)}</Typography.Text></>},
  {title:"证据",render:(_,r)=><details><summary>来源</summary><Json value={{commit:r.source_commit,path:r.source_path,witness:r.witness_id,artifacts:r.artifact_digests}}/></details>}
 ]}/>;
}
export function MethodPanel({project,client,disabled}:{project:string;client:ToolClient;disabled:boolean}){
 const [methods,setMethods]=useState<RecordValue[]>([]);
 const [family,setFamily]=useState("distillation");
 const [method,setMethod]=useState<string|undefined>();
 const [architecture,setArchitecture]=useState("unknown");
 const [device,setDevice]=useState("cpu");
 const [teacher,setTeacher]=useState("none");
 const [purposes,setPurposes]=useState<string[]>([]);
 const [params,setParams]=useState<Record<string,number>>({});
 const [result,setResult]=useState<RecordValue|null>(null);
 const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 const locked=disabled||busy;
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 const selected=methods.find(m=>m.method_id===method);
 const schema=(selected?.parameter_schema??{}) as Record<string,{type:string;minimum:number;maximum:number;default:number}>;
 function selectMethod(v:string|undefined){setMethod(v);setParams({});setResult(null)}
 return <Card title="四类特化方法 · 参数模板与兼容预检">
 <Alert type="info" message="仅声明兼容性与候选参数；不将元数据或历史实验标记为可运行，不执行模型或教师请求。"/>
 {error&&<Alert type="error" message={error}/>}
 <Space direction="vertical" style={{width:"100%",marginTop:12}}>
 <Button disabled={locked} onClick={()=>void act(async()=>{setMethods(rows((await client.methodCatalog(project)).methods));selectMethod(undefined)})}>加载特化方法目录</Button>
 <Space wrap><Select aria-label="方法类别" virtual={false} value={family} disabled={locked} onChange={v=>{setFamily(v);selectMethod(undefined)}} options={Object.entries(familyLabels).map(([value,label])=>({value,label}))}/>
 <Select aria-label="特化方法" virtual={false} style={{minWidth:220}} value={method} disabled={locked||!methods.length} placeholder="选择方法" onChange={selectMethod} options={methods.filter(m=>m.family===family).map(m=>({value:String(m.method_id),label:String(m.method_id)}))}/></Space>
 {selected&&<>
 <Typography.Paragraph>后端：{text(selected.backend_candidate)} · 数据：{text(selected.data_purpose)} · 教师输出：{text(selected.teacher_output)}</Typography.Paragraph>
 <Space wrap>{Object.entries(schema).map(([k,v])=><label key={k}>{k} <InputNumber aria-label={"候选参数 "+k} disabled={locked} min={v.minimum} max={v.maximum} value={params[k]??v.default} onChange={x=>{setParams(old=>({...old,[k]:x??v.default}));setResult(null)}}/></label>)}</Space>
 <Space wrap><Select aria-label="方法架构" virtual={false} value={architecture} disabled={locked} onChange={v=>{setArchitecture(v);setResult(null)}} options={["unknown","dense","moe"].map(x=>({value:x,label:x}))}/>
 <Select aria-label="方法设备" virtual={false} value={device} disabled={locked} onChange={v=>{setDevice(v);setResult(null)}} options={["cpu","v100","other_gpu","unknown"].map(x=>({value:x,label:x}))}/>
 <Select aria-label="方法教师" virtual={false} value={teacher} disabled={locked} onChange={v=>{setTeacher(v);setResult(null)}} options={["none","deepseek-flash","local","other_hosted"].map(x=>({value:x,label:x}))}/></Space>
 <Select aria-label="已声明数据用途" mode="multiple" style={{width:"100%"}} value={purposes} disabled={locked} placeholder="声明现有数据用途（不代表准入）" onChange={v=>{setPurposes(v);setResult(null)}} options={["supervision","corpus_text","preference","reward_tasks","calibration"].map(x=>({value:x,label:x}))}/>
 <Button disabled={locked} onClick={()=>void act(async()=>setResult(await client.methodPreflight(project,{method_id:method,teacher,teacher_outputs:[],architecture,data_purposes:purposes,device,parameters:params})))}>预检候选方法</Button>
 {result&&<><Alert type="warning" message={"候选预检："+text(result.state)+" · 不可执行"} description={Array.isArray(result.reasons)?result.reasons.join("；"):""}/><details><summary>参数与预检证据</summary><Json value={result}/></details></>}
 </>}
 </Space></Card>
}
export function ArtifactPanel({project,client,disabled,onUse}:{project:string;client:ToolClient;disabled:boolean;onUse:(path:string)=>void}){
 const [root,setRoot]=useState("");const [path,setPath]=useState("");const [kind,setKind]=useState("BASE_MODEL");const [parent,setParent]=useState<string|undefined>();const [recipe,setRecipe]=useState("");
 const [records,setRecords]=useState<RecordValue[]>([]);const [result,setResult]=useState<RecordValue|null>(null);
 const [busy,setBusy]=useState(false);const [error,setError]=useState("");const locked=disabled||busy;
 async function act(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 async function refresh(){setRecords(rows((await client.artifactCatalog(project,root.trim())).records))}
 return <Card title="模型与产物索引">
 <Alert type="info" message="选定服务端授权根目录后注册实际文件，保存内容身份和声明谱系；不复制权重、不加载模型、不授予运行资格。"/>
 {error&&<Alert type="error" message={error}/>}
 <Space direction="vertical" style={{width:"100%",marginTop:12}}>
 <Input aria-label="资产根目录" value={root} disabled={locked} onChange={e=>{setRoot(e.target.value);setRecords([]);setResult(null);setParent(undefined)}} placeholder="授权根目录（模型位于其子目录）"/>
 <Button disabled={locked||!root.trim()} onClick={()=>void act(refresh)}>加载资产索引</Button>
 <Input aria-label="资产模型目录" value={path} disabled={locked} onChange={e=>setPath(e.target.value)} placeholder="完整模型或适配器目录"/>
 <Select aria-label="资产类型" virtual={false} value={kind} disabled={locked} onChange={v=>{setKind(v);setParent(undefined);setRecipe("")}} options={["BASE_MODEL","FULL_MODEL","PRUNED_MODEL","PEFT_ADAPTER","XMODEL_INT8"].map(x=>({value:x,label:x}))}/>
 {kind!=="BASE_MODEL"&&<><Select aria-label="父资产" style={{width:"100%"}} value={parent} disabled={locked} onChange={setParent} options={records.filter(r=>["BASE_MODEL","FULL_MODEL","PRUNED_MODEL"].includes(String(r.kind))).map(r=>({value:String(r.asset_id),label:text(r.path)}))}/>
 <Input aria-label="资产配方摘要" value={recipe} disabled={locked} onChange={e=>setRecipe(e.target.value)} placeholder="64 位 Recipe SHA256（声明关联）"/></>}
 <Button type="primary" disabled={locked||!root.trim()||!path.trim()||(kind!=="BASE_MODEL"&&(!parent||!/^[a-f0-9]{64}$/.test(recipe)))} onClick={()=>void act(async()=>{setResult(await client.artifactRegister(project,{root:root.trim(),path:path.trim(),kind,parent_id:kind==="BASE_MODEL"?null:parent,recipe_digest:kind==="BASE_MODEL"?null:recipe}));await refresh()})}>注册模型资产</Button>
 <Table size="small" rowKey="asset_id" pagination={{pageSize:8}} dataSource={records} columns={[{title:"目录",dataIndex:"path"},{title:"类型",dataIndex:"kind"},{title:"字节",dataIndex:"file_bytes"},{title:"操作",render:(_,r)=><Space wrap><Button size="small" disabled={locked} onClick={()=>void act(async()=>setResult(await client.artifactStatus(project,root.trim(),String(r.asset_id))))}>校验资产与谱系</Button>{["BASE_MODEL","FULL_MODEL","PRUNED_MODEL"].includes(String(r.kind))&&<Button size="small" disabled={locked} onClick={()=>onUse(String(r.path))}>用于模型结构规划</Button>}</Space>}]}/>
 {result&&<details open><summary>资产实际身份与状态</summary><Json value={result}/></details>}
 </Space></Card>
}
export function ExperiencePanel({project,client,disabled}:{project:string;client:ToolClient;disabled:boolean}){
 const [outcome,setOutcome]=useState<string|undefined>();const [value,setValue]=useState<RecordValue|null>(null);const [busy,setBusy]=useState(false);const [error,setError]=useState("");
 async function refresh(){setBusy(true);setError("");try{setValue(await client.experienceLibrary(project,outcome))}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 return <Card title="经验库与扩展 SDK"><Alert type="info" message="历史工程结果保留成功、失败与阻塞；不是模型执行资格。"/>{error&&<Alert type="error" message={error}/>}
 <Space wrap className="tool-input"><Select aria-label="经验结果筛选" virtual={false} allowClear placeholder="全部结果" value={outcome} disabled={busy||disabled} onChange={v=>{setOutcome(v);setValue(null)}} options={["SCOPED_SUCCESS","NEGATIVE","BLOCKED"].map(x=>({value:x,label:x}))}/><Button disabled={busy||disabled} onClick={()=>void refresh()}>查询历史经验</Button></Space>
 {value&&<><ExperienceTable records={rows((value.experience as RecordValue).records)}/><details><summary>扩展 SDK 元数据</summary><Json value={value.sdk}/></details></>}
 </Card>
}
