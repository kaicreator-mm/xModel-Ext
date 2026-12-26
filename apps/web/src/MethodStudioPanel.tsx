import {useEffect,useMemo,useState} from "react";
import {Alert,Button,Card,Input,InputNumber,Select,Space,Spin,Switch,Table,Tabs,Tag,Typography} from "antd";
import type {ReactNode} from "react";

type Dict=Record<string,any>;
async function call(project:string,path:string,body?:unknown){
  const response=await fetch(`/api/v1/projects/${encodeURIComponent(project)}/${path}`,body===undefined?{headers:{Accept:"application/json"}}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const value=await response.json();
  if(!response.ok)throw Error(typeof value?.detail==="string"?value.detail:`HTTP ${response.status}`);
  return value;
}

export function MethodStudioPanel({project}:{project:string}){
  const [source,setSource]=useState("lora_sft");
  const [draft,setDraft]=useState<Dict|null>(null);
  const [schema,setSchema]=useState<Dict|null>(null);
  const [values,setValues]=useState<Dict>({});
  const [presets,setPresets]=useState<Dict[]>([]);
  const [preset,setPreset]=useState<string|undefined>();
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState<string|null>(null);
  const [chatRevision,setChatRevision]=useState<number|null>(null);
  const [backend,setBackend]=useState("transformers_trl");
  const [effective,setEffective]=useState<Dict|null>(null);
  const baseValues=useMemo(()=>schema?.all_values??{},[schema]);
  useEffect(()=>{if(schema)setValues({...schema.all_values,...schema.parameters})},[schema]);
  useEffect(()=>{
    if(!draft)return;
    const methodId=draft.catalog_method_id??draft.method_id;
    call(project,"studio/method-presets"+(methodId?`?method_id=${encodeURIComponent(methodId)}`:"")).then(result=>setPresets(result.items)).catch((e:unknown)=>setError(e instanceof Error?e.message:"预设读取失败"));
  },[draft,project]);
  async function compile(nextDraft=draft,nextPreset=preset,nextValues:Dict=values){
    if(!nextDraft)return;
    setBusy(true);setError(null);
    try{
      const overrides=Object.fromEntries(Object.entries(nextValues).filter(([key,value])=>key in baseValues&&JSON.stringify(baseValues[key])!==JSON.stringify(value)));
      const result=await call(project,"studio/methods/schema",{method_revision:nextDraft,...(nextPreset?{preset:nextPreset}:{}),overrides});
      setSchema(result);
    }catch(e){setError(e instanceof Error?e.message:"方法编译失败")}
    finally{setBusy(false)}
  }
  async function createDraft(){
    if(!source.trim()||busy)return;
    setBusy(true);setError(null);setSchema(null);setDraft(null);setPreset(undefined);setChatRevision(null);
    try{
      const result=await call(project,"studio/methods/source-draft",{source:source.trim(),session_id:"method-draft"});
      setDraft(result);
      const schemaResult=await call(project,"studio/methods/schema",{method_revision:result,overrides:{}});
      setSchema(schemaResult);
    }catch(e){setError(e instanceof Error?e.message:"来源草案创建失败")}
    finally{setBusy(false)}
  }
  async function compileBackend(){
    if(!draft||busy)return;
    setBusy(true);setError(null);setEffective(null);
    try{
      const overrides=Object.fromEntries(Object.entries(values).filter(([key,value])=>key in baseValues&&JSON.stringify(baseValues[key])!==JSON.stringify(value)));
      const result=await call(project,"studio/effective-config",{recipe:draft,device:{type:"cpu"},...(preset?{preset}:{}),backend,overrides,data_role:"FIT"});
      setEffective(result);
    }catch(e){setError(e instanceof Error?e.message:"后端配置编译失败")}
    finally{setBusy(false)}
  }
  async function persistChat(){
    if(!draft||busy)return;
    setBusy(true);setError(null);
    try{
      const body=draft.chat;
      const result=await call(project,`chats/${encodeURIComponent(body.session_id)}/import`,{intent:"method",refs:body.refs,text:body.text,request_key:body.request_key,proposal:body.proposal});
      setChatRevision(result.draft.revision);
    }catch(e){setError(e instanceof Error?e.message:"Chat 保存失败")}
    finally{setBusy(false)}
  }
  function fieldControl(field:Dict):ReactNode{
    const value=values[field.name];
    const common={id:`method-field-${field.name}`,disabled:busy||!field.editable,value,onChange:(next:unknown)=>setValues(old=>({...old,[field.name]:next}))};
    if(field.widget==="InputNumber")return <InputNumber {...common} min={field.range?.minimum??field.range?.exclusiveMinimum} max={field.range?.maximum} style={{width:"100%"}}/>;
    if(field.widget==="Select")return <Select {...common} style={{width:"100%"}} options={(field.options??[]).map((option:unknown)=>({value:option,label:field.option_labels?.[String(option)]??String(option)}))}/>;
    if(field.widget==="Switch")return <Switch {...common} checked={Boolean(value)} onChange={(checked:boolean)=>setValues(old=>({...old,[field.name]:checked}))}/>;
    return <Input {...common}/>;
  }
  const dimensionItems=(schema?.dimensions??[]).map((dimension:Dict)=>({key:dimension.key,label:dimension.label,children:<Space direction="vertical" className="page-stack">
    {dimension.fields.filter((field:Dict)=>field.visible).map((field:Dict)=><div key={field.name}><Typography.Text type="secondary">{field.label} · {field.parameter_source}</Typography.Text><div>{fieldControl(field)}</div>
      <Typography.Text type="secondary" style={{fontSize:12}}>{field.reason}</Typography.Text></div>)}
  </Space>}));
  dimensionItems.push({key:"presets",label:"预设",children:<Space direction="vertical" className="page-stack">
    <Select aria-label="方法预设" allowClear placeholder="选择预设" value={preset} onChange={value=>{setPreset(value);void compile(draft,value,values)}} options={presets.map(item=>({value:item.preset_id,label:item.title}))}/>
    <Button disabled={!draft||busy} onClick={()=>void compile()}>重新编译当前配置</Button>
    <Typography.Text type="secondary">预设只提供候选值；冲突、硬件能力与后端消费仍需逐项复核。</Typography.Text>
  </Space>});
  dimensionItems.push({key:"evidence",label:"来源与冲突",children:<Space direction="vertical" className="page-stack">
    {schema?.sources?.length?<Table size="small" rowKey="source_id" pagination={false} dataSource={schema.sources} columns={[{title:"来源",dataIndex:"locator"},{title:"类型",dataIndex:"kind"},{title:"核验",render:()=>"未抓取/未核验"}]}/>:<Typography.Text type="secondary">尚无来源记录</Typography.Text>}
    {schema?.conflicts?.length?<Alert type="error" message="当前配置存在冲突" description={<ul>{schema.conflicts.map((item:Dict)=><li key={item.code}>{item.code}：{item.reason}；{item.resolution}</li>)}</ul>}/>:null}
    {schema?.field_errors?.length?<Alert type="warning" message="字段错误" description={<ul>{schema.field_errors.map((item:Dict,index:number)=><li key={index}>{item.field}：{item.reason}（{item.code}）</li>)}</ul>}/>:null}
    {schema?.adaptation_requirements?.length?<Card size="small" title="适配需求（收录不等于可执行）"><ul>{schema.adaptation_requirements.map((item:Dict)=><li key={item.requirement_id}>{item.title}：{item.detail}</li>)}</ul></Card>:null}
    <details open><summary>实际参数、来源与未消费项</summary><pre className="result-json">{JSON.stringify({parameters:schema?.parameters,unconsumed:schema?.unconsumed_parameters,diff:schema?.diff},null,2)}</pre></details>
  </Space>});
  return <Card title="训练方式 · 有来源的方法与预设" extra={schema?<Tag color={schema.support?.color}>{schema.support?.label}</Tag>:null}>
    <Space direction="vertical" className="page-stack">
      <Alert type="info" message="论文、名称和 GitHub 仅形成有来源草案；未经适配与预检的方法不会获得执行资格。"/>
      <Space.Compact block><Input aria-label="方法来源" value={source} onChange={e=>setSource(e.target.value)} placeholder="lora_sft、论文/DOI 或 GitHub 仓库"/>
        <Button type="primary" loading={busy} disabled={!source.trim()} onClick={createDraft}>生成有来源草案</Button>
        <Button disabled={!draft||busy} onClick={persistChat}>保存到 Chat</Button></Space.Compact>
      {chatRevision&&<Alert type="success" message={`Chat 草案 revision ${chatRevision} 已持久化；确认不代表执行授权。`}/>} 
      {error&&<Alert type="error" showIcon message={error}/>} 
      {busy&&!schema?<Spin/>:null}
      {schema&&<><Alert type={schema.config_valid?"info":"warning"} message={schema.run_block_reason}/>
        <Card size="small" title="后端配置编译"><Space wrap>
          <Select aria-label="后端实现" value={backend} onChange={setBackend} options={["transformers_trl","peft_bitsandbytes","hymt_hf","native_trl_peft","llama_factory"].map(value=>({value,label:value}))}/>
          <Button disabled={!draft||busy} onClick={compileBackend}>编译 EffectiveConfig</Button>
        </Space>
        {effective&&<details open><summary>实际参数、trace 与资源范围 · {effective.identity}</summary><pre className="result-json">{JSON.stringify(effective,null,2)}</pre></details>}
        </Card>
        <Tabs items={dimensionItems}/></>}
    </Space>
  </Card>;
}
