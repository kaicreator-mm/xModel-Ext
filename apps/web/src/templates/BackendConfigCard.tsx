import {useState} from "react";
import {Alert,Button,Card,Select,Space} from "antd";

type Dict=Record<string,any>;

export function BackendConfigCard({draft,projectId,presetId,parameters}:{draft:Dict;projectId:string;presetId?:string;parameters:Dict}){
  const [backend,setBackend]=useState("transformers_trl");
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState<string|null>(null);
  const [effective,setEffective]=useState<Dict|null>(null);
  async function compile(){
    setBusy(true);setError(null);setEffective(null);
    try{
      const response=await fetch(`/api/v1/projects/${encodeURIComponent(projectId)}/studio/effective-config`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({recipe:{method_revision:draft},device:{type:"cpu"},...(presetId?{preset:presetId}:{}),backend,overrides:parameters,data_role:"FIT"})});
      const value=await response.json();
      if(!response.ok)throw Error(typeof value?.detail==="string"?value.detail:`HTTP ${response.status}`);
      setEffective(value);
    }catch(e){setError(e instanceof Error?e.message:"后端配置编译失败")}
    finally{setBusy(false)}
  }
  return <Card size="small" title="后端配置编译（EffectiveConfig）">
    <Space direction="vertical" style={{width:"100%"}}>
      <Space wrap><Select aria-label="后端实现" value={backend} onChange={setBackend} options={["transformers_trl","peft_bitsandbytes","hymt_hf","native_trl_peft","llama_factory"].map(value=>({value,label:value}))}/>
        <Button size="small" loading={busy} onClick={compile}>编译 EffectiveConfig</Button></Space>
      {error&&<Alert type="error" message={error}/>}
      {effective&&<details open><summary>实际参数、trace 与资源范围 · {effective.identity}</summary><pre className="result-json">{JSON.stringify(effective,null,2)}</pre></details>}
    </Space>
  </Card>;
}
