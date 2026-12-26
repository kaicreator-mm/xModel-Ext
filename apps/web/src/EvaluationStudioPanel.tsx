import {useState} from "react";
import {Alert,Button,Card,Input,Space,Table,Tag,Typography} from "antd";

type Dict=Record<string,any>;
async function call(project:string,path:string,body?:unknown){
  const response=await fetch(`/api/v1/projects/${encodeURIComponent(project)}/${path}`,body===undefined?{headers:{Accept:"application/json"}}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const value=await response.json();
  if(!response.ok)throw Error(typeof value?.detail==="string"?value.detail:`HTTP ${response.status}`);
  return value;
}

export function EvaluationStudioPanel({project}:{project:string}){
  const [source,setSource]=useState("chrF++；zh-my,my-zh；seed=0；保留基线 unless improved");
  const [draft,setDraft]=useState<Dict|null>(null);
  const [schema,setSchema]=useState<Dict|null>(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState<string|null>(null);
  const [saved,setSaved]=useState<Dict|null>(null);
  const [chatRevision,setChatRevision]=useState<number|null>(null);
  async function createDraft(){
    if(!source.trim()||busy)return;
    setBusy(true);setError(null);setDraft(null);setSchema(null);setSaved(null);setChatRevision(null);
    try{
      const result=await call(project,"studio/eval/source-draft",{source});
      setDraft(result);
      const compiled=await call(project,"studio/eval/schema",{eval_method:result,selection_policy:result});
      setSchema(compiled);
    }catch(e){setError(e instanceof Error?e.message:"评测草案创建失败")}
    finally{setBusy(false)}
  }
  async function persistChat(){
    if(!draft||busy)return;
    setBusy(true);setError(null);
    try{
      const body=draft.chat;
      const result=await call(project,`chats/${encodeURIComponent(body.session_id)}/import`,{intent:"evaluation",refs:body.refs,text:body.text,request_key:body.request_key,proposal:body.proposal});
      setChatRevision(result.draft.revision);
    }catch(e){setError(e instanceof Error?e.message:"Chat 保存失败")}
    finally{setBusy(false)}
  }
  async function saveProtocol(){
    if(!draft||busy)return;
    setBusy(true);setError(null);
    try{
      const result=await call(project,"studio/eval/protocols",{eval_method:draft,selection_policy:draft,title:draft.method_id});
      setSaved(result);
    }catch(e){setError(e instanceof Error?e.message:"协议保存失败")}
    finally{setBusy(false)}
  }
  const metrics=schema?.eval_method?.metrics??schema?.method?.metrics??schema?.metrics??[];
  const directions=schema?.eval_method?.directions??schema?.method?.directions??schema?.directions??[];
  const constraints=schema?.selection_policy?.hard_constraints??schema?.policy?.hard_constraints??schema?.hard_constraints??[];
  const protocolDigest=schema?.protocol_digest??draft?.protocol_digest;
  return <Card title="评测方式 · 协议与选择策略" extra={protocolDigest?<Tag>{String(protocolDigest).slice(0,16)}</Tag>:null}>
    <Space direction="vertical" className="page-stack">
      <Alert type="info" message="指标、人工采纳和部署是不同决定。缺方向、分母变化、未审语义或协议不匹配都不会自动晋级。"/>
      <Space.Compact block><Input.TextArea aria-label="评测来源与要求" rows={3} value={source} onChange={e=>setSource(e.target.value)}/>
        <Button type="primary" loading={busy} onClick={createDraft}>定义评测方式</Button>
        <Button disabled={!draft||busy} onClick={persistChat}>保存到 Chat</Button>
        <Button disabled={!draft||busy} onClick={saveProtocol}>保存独立协议版本</Button></Space.Compact>
      {error&&<Alert type="error" showIcon message={error}/>} 
      {chatRevision&&<Alert type="info" message={`评测草案 revision ${chatRevision} 已保存；未启动执行。`}/>} 
      {saved&&<Alert type="success" message={`协议 revision ${saved.revision} 已保存，digest ${saved.digest}；未替换任何模型。`}/>} 
      {schema&&<><Table size="small" rowKey={(row:Dict,index?:number)=>String(index)} pagination={false} dataSource={metrics} columns={[{title:"指标",dataIndex:"name"},{title:"方向",dataIndex:"direction"},{title:"配置",render:(_:unknown,row:Dict)=><pre>{JSON.stringify(row)}</pre>}]}/>
        <Typography.Text>必需方向：{directions.join("、")||"未声明"}</Typography.Text>
        <details open><summary>硬约束、排序、回退与协议摘要</summary><pre className="result-json">{JSON.stringify({constraints,ranking:schema?.selection_policy?.ranking??schema?.policy?.ranking,fallback:schema?.selection_policy?.fallback??schema?.policy?.fallback,protocolDigest},null,2)}</pre></details>
      </>}
    </Space>
  </Card>;
}
