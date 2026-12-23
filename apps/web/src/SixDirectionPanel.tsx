import {useEffect,useMemo,useReducer,useRef} from "react";
import {Alert,Button,Card,Checkbox,Col,Descriptions,Empty,Input,Row,Select,Space,Table,Tag,Typography} from "antd";
import {StudioHttpError,sixDirectionsForX} from "./api.ts";
import type {
  DirectionContractManifest,SixDirectionAdmissionResult,SixDirectionComparisonResult,
  SixDirectionPlanResult,StudioFieldError,ToolClient,
} from "./api.ts";

type Dict=Record<string,unknown>;
const isObj=(v:unknown):v is Dict=>!!v&&typeof v==="object"&&!Array.isArray(v);
const text=(v:unknown)=>v==null||v===""?"—":typeof v==="string"?v:JSON.stringify(v);
const numText=(v:number|null|undefined,signed=false):string=>{
  if(v===null||v===undefined||!Number.isFinite(v))return "—";
  return (signed&&v>0?"+":"")+v.toFixed(3);
};

export const SIX_DIRECTION_BUTTONS={
  contract:"解析方向集契约",
  plan:"生成六方向计划与缺口",
  admission:"校验六向准入与角色分区",
  compare:"计算六向三臂比较",
  receipts:"刷新准入回执记录",
} as const;

export const SIX_DIRECTION_INVALIDATED_NOTICE="计划/比较输入已修改：旧计划、比较与准入结果已清除（输入值已保留），请重新执行。";
export const SIX_DIRECTION_CONTRACT_INVALIDATED_NOTICE="方向集契约选择已变更：旧契约、计划与比较结果已失效（输入值已保留），请重新解析方向集契约。";

export type SixDirectionTools=Pick<ToolClient,
  "sixDirectionContract"|"sixDirectionPlan"|"sixDirectionAdmissionVerify"|
  "sixDirectionAdmissionReceipts"|"sixDirectionComparison">;

export type SixDirectionBusy="contract"|"plan"|"admission"|"compare"|"receipts"|null;

export interface SixDirectionState{
  project:string;xLanguage:string;contractVersion:string;directionSetMode:"six"|"subset";subsetDirections:string[];
  dataRef:string;modelRef:string;weightsText:string;budgetText:string;
  contract:DirectionContractManifest|null;plan:SixDirectionPlanResult|null;
  admission:SixDirectionAdmissionResult|null;comparison:SixDirectionComparisonResult|null;
  admissionReceipts:SixDirectionAdmissionResult[];
  fieldErrors:StudioFieldError[];error:string|null;notice:string|null;busy:SixDirectionBusy;epoch:number;
}

export const DEFAULT_SD_BUDGET_TEXT=JSON.stringify({
  max_steps:120,gradient_accumulation_steps:1,seed:42,max_length:128,
  token_tolerance:64,update_tolerance:0,token_share_tolerance:0.15,min_direction_tokens:1,
});

export function equalWeightsText(dirs:string[]):string{
  return JSON.stringify(Object.fromEntries(dirs.map(d=>[d,1/dirs.length])));
}

function safeSixDirs(x:string):string[]{
  try{return sixDirectionsForX(x);}catch{return ["en-my","en-zh","my-en","my-zh","zh-en","zh-my"];}
}

export function sixDirectionInitialState(project:string,xLanguage="my"):SixDirectionState{
  const dirs=safeSixDirs(xLanguage);
  return {
    project,xLanguage,contractVersion:"1.0.0",directionSetMode:"six",subsetDirections:dirs,
    dataRef:"",modelRef:"",weightsText:equalWeightsText(dirs),budgetText:DEFAULT_SD_BUDGET_TEXT,
    contract:null,plan:null,admission:null,comparison:null,admissionReceipts:[],
    fieldErrors:[],error:null,notice:null,busy:null,epoch:0,
  };
}

export function expectedContractDirections(state:SixDirectionState):string[]{
  if(state.directionSetMode==="subset")return [...state.subsetDirections].sort();
  return safeSixDirs(state.xLanguage);
}

export function freshSixDirectionContract(state:SixDirectionState):boolean{
  const c=state.contract;
  return !!c&&c.x_language===state.xLanguage&&c.version===state.contractVersion&&
    JSON.stringify(c.directions)===JSON.stringify(expectedContractDirections(state));
}

export function sixDirectionSubmitGate(state:SixDirectionState):{ok:boolean;reason:string|null}{
  if(!freshSixDirectionContract(state))
    return {ok:false,reason:"请先点击“解析方向集契约”获取服务端签发的当前 zh/en/X 方向集契约（修改 X/版本/方向子集后须重新解析）"};
  return {ok:true,reason:null};
}

const FORBIDDEN_CLAIM_KEYS=["runnable","training_authorized","run_authorized","execution_authorized","verified_runnable","command","admission_key","verifier"];

function parseJsonObjectInput(raw:string,field:string,label:string,allowEmpty:boolean):
  {ok:true;value:Dict|null}|{ok:false;error:StudioFieldError}{
  const t=raw.trim();
  if(!t){if(allowEmpty)return {ok:true,value:null};return {ok:false,error:{field,code:"REQUIRED",reason:label+"不能为空"}};}
  let parsed:unknown;
  try{parsed=JSON.parse(t);}catch{return {ok:false,error:{field,code:"INVALID_JSON",reason:label+" JSON 无效（输入已保留）"}};}
  if(!isObj(parsed))return {ok:false,error:{field,code:"NOT_OBJECT",reason:label+" 必须是 JSON 对象（输入已保留）"}};
  for(const k of FORBIDDEN_CLAIM_KEYS)if(k in parsed)
    return {ok:false,error:{field,code:"FORGED_CLAIM",reason:label+" 不得声明权限/命令/密钥字段："+k}};
  return {ok:true,value:parsed};
}

export function buildSixDirectionPlanInput(state:SixDirectionState):
  {ok:true;input:{direction_contract:DirectionContractManifest;weights?:Record<string,number>|null;budget?:Dict|null;data_ref?:string|null;model_ref?:string|null}}|
  {ok:false;error:StudioFieldError}{
  const gate=sixDirectionSubmitGate(state);
  if(!gate.ok)return {ok:false,error:{field:"direction_contract",code:"CONTRACT_NOT_FRESH",reason:gate.reason!}};
  const w=parseJsonObjectInput(state.weightsText,"weights","方向权重",true);
  if(!w.ok)return w;
  if(w.value){
    for(const [k,v] of Object.entries(w.value))
      if(typeof v!=="number"||!Number.isFinite(v)||v<0)
        return {ok:false,error:{field:"weights."+k,code:"INVALID_WEIGHT",reason:"方向权重必须为非负有限数值："+k}};
  }
  const b=parseJsonObjectInput(state.budgetText,"budget","预算与容差",true);
  if(!b.ok)return b;
  return {ok:true,input:{
    direction_contract:state.contract!,
    weights:w.value as Record<string,number>|null,
    budget:b.value,
    data_ref:state.dataRef.trim()||null,
    model_ref:state.modelRef.trim()||null,
  }};
}

export type SixDirectionAction=
  |{type:"edit/field";field:"xLanguage"|"contractVersion"|"dataRef"|"modelRef"|"weightsText"|"budgetText";value:string}
  |{type:"edit/mode";mode:"six"|"subset"}
  |{type:"toggle/subset";direction:string}
  |{type:"request/start";busy:SixDirectionBusy}
  |{type:"contract/success";contract:DirectionContractManifest;epoch:number}
  |{type:"plan/success";plan:SixDirectionPlanResult;epoch:number}
  |{type:"admission/success";admission:SixDirectionAdmissionResult;epoch:number}
  |{type:"receipts/success";receipts:SixDirectionAdmissionResult[];epoch:number}
  |{type:"compare/success";comparison:SixDirectionComparisonResult;epoch:number}
  |{type:"failure";message:string;fieldErrors?:StudioFieldError[];epoch:number}
  |{type:"notice";message:string};

function touchPlanInputs(state:SixDirectionState,patch:Partial<SixDirectionState>,notice:string):SixDirectionState{
  return {...state,...patch,plan:null,comparison:null,admission:null,fieldErrors:[],error:null,
    notice:state.plan||state.comparison||state.admission?notice:state.notice,epoch:state.epoch+1};
}

function touchContractInputs(state:SixDirectionState,patch:Partial<SixDirectionState>):SixDirectionState{
  return {...state,...patch,contract:null,plan:null,comparison:null,admission:null,fieldErrors:[],error:null,
    notice:SIX_DIRECTION_CONTRACT_INVALIDATED_NOTICE,epoch:state.epoch+1};
}

export function sixDirectionReducer(state:SixDirectionState,action:SixDirectionAction):SixDirectionState{
  switch(action.type){
    case "edit/field":
      if(action.field==="xLanguage"||action.field==="contractVersion"){
        const patch:Partial<SixDirectionState>=action.field==="xLanguage"?{xLanguage:action.value}:{contractVersion:action.value};
        const nextX=action.field==="xLanguage"?action.value:state.xLanguage;
        const all=safeSixDirs(nextX);
        return touchContractInputs(state,{...patch,subsetDirections:state.directionSetMode==="six"?all:state.subsetDirections});
      }
      if(action.field==="weightsText"||action.field==="budgetText")
        return touchPlanInputs(state,{[action.field]:action.value},SIX_DIRECTION_INVALIDATED_NOTICE);
      return touchPlanInputs(state,{[action.field]:action.value},SIX_DIRECTION_INVALIDATED_NOTICE);
    case "edit/mode":{
      const nextSubset=action.mode==="subset"?safeSixDirs(state.xLanguage):state.subsetDirections;
      return touchContractInputs(state,{directionSetMode:action.mode,subsetDirections:nextSubset});
    }
    case "toggle/subset":{
      const set=new Set(state.subsetDirections);
      if(set.has(action.direction))set.delete(action.direction);else set.add(action.direction);
      return touchContractInputs(state,{subsetDirections:safeSixDirs(state.xLanguage).filter(d=>set.has(d))});
    }
    case "request/start":
      return {...state,busy:action.busy,error:null,fieldErrors:[],epoch:state.epoch+1};
    case "contract/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,contract:action.contract,weightsText:equalWeightsText(action.contract.directions),
        plan:null,comparison:null,admission:null,fieldErrors:[],error:null,notice:null,busy:null};
    case "plan/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,plan:action.plan,error:null,fieldErrors:[],busy:null,notice:null};
    case "admission/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,admission:action.admission,error:null,fieldErrors:[],busy:null,notice:null};
    case "receipts/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,admissionReceipts:action.receipts,busy:state.busy==="receipts"?null:state.busy};
    case "compare/success":
      if(action.epoch!==state.epoch)return state;
      return {...state,comparison:action.comparison,error:null,fieldErrors:[],busy:null,notice:null};
    case "failure":
      if(action.epoch!==state.epoch)return state;
      return {...state,error:action.message,fieldErrors:action.fieldErrors??[],busy:null};
    case "notice":
      return {...state,notice:action.message};
    default:
      return state;
  }
}

function errMsg(e:unknown):string{
  if(e instanceof StudioHttpError)return e.message;
  return e instanceof Error?e.message:String(e);
}

export interface SixDirectionActions{
  editField:(field:"xLanguage"|"contractVersion"|"dataRef"|"modelRef"|"weightsText"|"budgetText",value:string)=>void;
  editMode:(mode:"six"|"subset")=>void;
  toggleSubsetDirection:(direction:string)=>void;
  resolveContract:()=>Promise<boolean>;
  plan:()=>Promise<boolean>;
  verifyAdmission:(recordLedger?:boolean)=>Promise<boolean>;
  compare:()=>Promise<boolean>;
  refreshAdmissionReceipts:()=>Promise<void>;
}

export function createSixDirectionController({project,tools,getState,dispatch}:{
  project:string;tools:SixDirectionTools;getState:()=>SixDirectionState;dispatch:(a:SixDirectionAction)=>void;
}):SixDirectionActions{
  let gen=0;
  function editField(field:"xLanguage"|"contractVersion"|"dataRef"|"modelRef"|"weightsText"|"budgetText",value:string){
    gen++;dispatch({type:"edit/field",field,value});
  }
  async function resolveContract():Promise<boolean>{
    const s=getState();if(s.busy)return false;
    const localGen=++gen;
    dispatch({type:"request/start",busy:"contract"});
    const epoch=getState().epoch;
    try{
      const x=(s.xLanguage||"").trim();
      const res=await tools.sixDirectionContract(project,{
        xLanguage:x||undefined,version:s.contractVersion.trim()||"1.0.0",
        ...(s.directionSetMode==="subset"?{directions:[...s.subsetDirections].sort()}:{}),
      });
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"contract/success",contract:res.contract,epoch});
      return getState().contract?.contract_digest===res.contract.contract_digest;
    }catch(e){
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"failure",message:errMsg(e),epoch});
      return false;
    }
  }
  async function plan():Promise<boolean>{
    const s=getState();if(s.busy)return false;
    const built=buildSixDirectionPlanInput(s);
    if(!built.ok){
      dispatch({type:"failure",message:"字段 "+built.error.field+"："+built.error.reason,fieldErrors:[built.error],epoch:s.epoch});
      return false;
    }
    const localGen=++gen;
    dispatch({type:"request/start",busy:"plan"});
    const epoch=getState().epoch;
    try{
      const p=await tools.sixDirectionPlan(project,{...built.input,namespace:"engineering_fixture"});
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"plan/success",plan:p,epoch});
      return getState().plan?.plan_digest===p.plan_digest;
    }catch(e){
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"failure",message:errMsg(e),epoch});
      return false;
    }
  }
  async function verifyAdmission(recordLedger=true):Promise<boolean>{
    const s=getState();if(s.busy)return false;
    const gate=sixDirectionSubmitGate(s);
    if(!gate.ok||!s.dataRef.trim()){
      const msg=!gate.ok?gate.reason!:"请填写 approved_roots 内的六方向 bundle 目录（data_ref）";
      dispatch({type:"failure",message:msg,fieldErrors:[{field:"data_ref",code:"ADMISSION_INPUT_REQUIRED",reason:msg}],epoch:s.epoch});
      return false;
    }
    const localGen=++gen;
    dispatch({type:"request/start",busy:"admission"});
    const epoch=getState().epoch;
    try{
      const a=await tools.sixDirectionAdmissionVerify(project,{
        direction_contract:s.contract!,data_ref:s.dataRef.trim(),namespace:"engineering_fixture",record_ledger:recordLedger,
      });
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"admission/success",admission:a,epoch});
      await refreshAdmissionReceipts();
      return true;
    }catch(e){
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"failure",message:errMsg(e),epoch});
      return false;
    }
  }
  async function compare():Promise<boolean>{
    const s=getState();if(s.busy)return false;
    const gate=sixDirectionSubmitGate(s);
    if(!gate.ok||!s.dataRef.trim()){
      const msg=!gate.ok?gate.reason!:"请填写 approved_roots 内的六方向 bundle 目录（data_ref）后计算三臂比较";
      dispatch({type:"failure",message:msg,fieldErrors:[{field:"data_ref",code:"COMPARE_INPUT_REQUIRED",reason:msg}],epoch:s.epoch});
      return false;
    }
    const localGen=++gen;
    dispatch({type:"request/start",busy:"compare"});
    const epoch=getState().epoch;
    try{
      const c=await tools.sixDirectionComparison(project,{
        direction_contract:s.contract!,data_ref:s.dataRef.trim(),namespace:"engineering_fixture",
      });
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"compare/success",comparison:c,epoch});
      return getState().comparison?.report_digest===c.report_digest;
    }catch(e){
      if(localGen!==gen||getState().epoch!==epoch)return false;
      dispatch({type:"failure",message:errMsg(e),epoch});
      return false;
    }
  }
  async function refreshAdmissionReceipts():Promise<void>{
    if(getState().busy==="receipts")return;
    const epoch=getState().epoch;
    try{const list=await tools.sixDirectionAdmissionReceipts(project);dispatch({type:"receipts/success",receipts:list.records,epoch});}
    catch{/* non-fatal history refresh */}
  }
  return {
    editField,editMode:m=>{gen++;dispatch({type:"edit/mode",mode:m});},
    toggleSubsetDirection:d=>{gen++;dispatch({type:"toggle/subset",direction:d});},
    resolveContract,plan,verifyAdmission,compare,refreshAdmissionReceipts,
  };
}

function statusColor(st:string):string{
  if(st==="PASS"||st==="BALANCED"||st==="AVAILABLE"||st==="EVALUATED")return "blue";
  if(st==="HOLD"||st==="BLOCKED"||st==="MISSING_DIRECTION"||st==="UNBALANCED"||st==="MISSING"||st==="INCOMPARABLE"||st==="NEGATIVE")return "red";
  if(st==="UNKNOWN_TOKENS"||st==="PARTIAL"||st==="MIXED"||st==="SYNTHETIC_CONTRACT_ONLY")return "orange";
  return "default";
}

export function SixDirectionView({state,actions,disabled=false}:{state:SixDirectionState;actions:SixDirectionActions;disabled?:boolean}){
  const busy=state.busy!==null;
  const locked=disabled||busy;
  const c=state.contract;
  const gate=sixDirectionSubmitGate(state);
  const p=state.plan;
  const ad=state.admission;
  const comp=state.comparison;
  const planDirs=p?p.expected_directions:(c?c.directions:[]);
  const allDirs=safeSixDirs(state.xLanguage);
  const canRunAdmission=!!gate.ok&&!!state.dataRef.trim()&&!locked;

  const migGroup=(title:string,g:SixDirectionComparisonResult["migration"]["zh_x"]|null,tid:string)=>(
    <Card size="small" title={title} style={{marginBottom:8}} data-testid={tid}>
      {g?<>
        <Space wrap>
          <Tag color={g.any_regression?"red":"blue"}>回退方向：{g.regressed_directions.length?g.regressed_directions.join(", "):"无"}</Tag>
          <Tag>覆盖 {g.directions.join(", ")||"—"}</Tag>
          <Tag>逐向报告（不跨向平均）</Tag>
        </Space>
        <ul style={{margin:"6px 0 0",paddingLeft:20}}>
          {g.directions.map(d=>{
            const item=(g.by_direction as Record<string,Dict>)[d]??{};
            return <li key={d} data-direction={d}><strong>{d}</strong>：状态 {text(item.state)}；Δ语料(vs专项) {numText(item.delta_corpus_chrfpp_vs_specialist as number|null,true)}；Δ句均(vs专项) {numText(item.delta_sentence_chrfpp_vs_specialist as number|null,true)}；语义 {text(item.semantic_status)}</li>;
          })}
        </ul>
      </>:<Typography.Text type="secondary">该契约方向集未包含此组方向（子集契约）。</Typography.Text>}
    </Card>
  );

  return <Space direction="vertical" size="middle" style={{display:"flex"}}>
    <Card title="T07B 六方向受控验证 · zh/en/X 方向集契约 → 预登记权重/Token 计划 → 准入核验 → 三臂结果/缺口" data-testid="six-direction-panel">
      <Alert type="info" showIcon message="候选契约范围（training_authorized=false · runnable=false · 数据准入不等于执行授权）"
        description="本面板连接真实 /six-direction/* 服务接口。Real 六向 FIT 资产与 V100 GPU 训练入口在本候选服务中未开放：计划、准入与比较均可核验契约、覆盖缺口、监督 Token 与逐向状态，但原生训练执行始终显式 BLOCKED 并给出精确恢复入口。切换 X（如 vi）仅声明方向集契约，绝不外推第二语言质量支持。"/>
      {state.error&&<Alert type="error" showIcon closable style={{marginTop:12}} message="操作未通过（未产生成功结论）" description={state.error} data-testid="six-direction-error"/>}
      {state.notice&&<Alert type="info" showIcon style={{marginTop:12}} message={state.notice} data-testid="six-direction-notice"/>}

      <Typography.Title level={5} style={{marginTop:12}}>1. 语言组合 / 方向集契约选择与预登记权重、预算</Typography.Title>
      <Space wrap className="tool-input">
        <Select aria-label="预置 zh/en/X 语言组合" virtual={false} style={{minWidth:300}} value={state.xLanguage} disabled={locked}
          onChange={v=>actions.editField("xLanguage",String(v))}
          options={[{value:"my",label:"zh / en / my（中英缅主验证组合）"},{value:"vi",label:"zh / en / vi（第二 X 契约选择，未实测）"}]}/>
        <Input aria-label="方向集 X 语言代码" style={{width:120}} maxLength={3} placeholder="X 语言代码" value={state.xLanguage}
          disabled={locked} onChange={e=>actions.editField("xLanguage",e.target.value)}/>
        <Input aria-label="方向集契约版本" style={{width:140}} placeholder="契约版本" value={state.contractVersion}
          disabled={locked} onChange={e=>actions.editField("contractVersion",e.target.value)}/>
        <Select aria-label="方向集合模式" virtual={false} style={{minWidth:200}} value={state.directionSetMode} disabled={locked}
          onChange={v=>actions.editMode(v as "six"|"subset")}
          options={[{value:"six",label:"全部六个有向边"},{value:"subset",label:"显式方向子集（excluded 单列）"}]}/>
      </Space>
      {state.directionSetMode==="subset"&&<Space wrap style={{marginTop:8}}>
        {allDirs.map(d=><Checkbox key={d} aria-label={"子集方向 "+d} checked={state.subsetDirections.includes(d)} disabled={locked}
          onChange={()=>actions.toggleSubsetDirection(d)}>{d}</Checkbox>)}
      </Space>}
      <Row gutter={[12,12]} style={{marginTop:8}}>
        <Col xs={24} md={12}>
          <div>六向数据 bundle 目录（data_ref，服务端 approved_roots 内）</div>
          <Input aria-label="六向数据引用目录" placeholder="/path/to/approved/six-direction-bundle（含 manifest.json）" value={state.dataRef}
            disabled={locked} onChange={e=>actions.editField("dataRef",e.target.value)}/>
        </Col>
        <Col xs={24} md={12}>
          <div>本地分词器目录（model_ref 可选，离线 local_files_only；bundle 内 tokenizer_dir 亦可）</div>
          <Input aria-label="六向分词器模型目录" placeholder="可选：approved_roots 内本地 tokenizer/model 目录（用于精确监督 token 核算）" value={state.modelRef}
            disabled={locked} onChange={e=>actions.editField("modelRef",e.target.value)}/>
        </Col>
        <Col xs={24} md={12}>
          <div>预登记方向权重 JSON（键须恰好等于契约 directions；留空则用服务端默认等权）</div>
          <Input.TextArea aria-label="预登记方向权重 JSON" rows={3} value={state.weightsText} disabled={locked}
            onChange={e=>actions.editField("weightsText",e.target.value)}/>
        </Col>
        <Col xs={24} md={12}>
          <div>预登记预算与 token 容差 JSON（max_steps、token_share_tolerance、token_tolerance 等；未知字段拒绝）</div>
          <Input.TextArea aria-label="预登记预算与容差 JSON" rows={3} value={state.budgetText} disabled={locked}
            onChange={e=>actions.editField("budgetText",e.target.value)}/>
        </Col>
      </Row>

      <Space wrap className="tool-input" style={{marginTop:12}}>
        <Button type="primary" aria-label={SIX_DIRECTION_BUTTONS.contract} loading={state.busy==="contract"} disabled={locked}
          onClick={()=>void actions.resolveContract()}>{SIX_DIRECTION_BUTTONS.contract}</Button>
        <Button aria-label={SIX_DIRECTION_BUTTONS.plan} loading={state.busy==="plan"} disabled={!gate.ok||locked}
          onClick={()=>void actions.plan()}>{SIX_DIRECTION_BUTTONS.plan}</Button>
        <Tag color={c?"blue":"default"} data-testid="six-direction-contract-tag">{c?`contract_digest=${c.contract_digest.slice(0,16)}…`:"尚未解析服务端契约"}</Tag>
        <Tag color="red">training_authorized=false</Tag>
      </Space>
      {!gate.ok&&<div><Typography.Text type="secondary">计划/准入前置条件：{gate.reason}</Typography.Text></div>}
      {state.fieldErrors.length>0&&<ul aria-label="六方向字段错误" data-testid="six-direction-field-errors" style={{marginTop:8,color:"#cf1322"}}>
        {state.fieldErrors.map((e,i)=><li key={i} data-error-field={e.field}><strong>{e.field}</strong>：{e.reason}</li>)}
      </ul>}
      {c&&<Descriptions size="small" column={1} bordered style={{marginTop:8}} items={[
        {key:"cd",label:"direction_contract_digest",children:<code data-testid="six-direction-contract-digest">{c.contract_digest}</code>},
        {key:"dirs",label:"契约方向集 directions",children:c.directions.join(", ")},
        {key:"excl",label:"契约外未选方向 excluded_directions",children:c.directions.length===6?"无（全六向）":expectedContractDirections(state).length?allDirs.filter(d=>!c.directions.includes(d)).join(", "):"—"},
      ]}/>}
    </Card>

    <Card title="2. 六方向计划、监督 Token 核算、覆盖/角色缺口与执行 BLOCKED 门控" data-testid="six-direction-plan-card">
      {!p?<Empty description="尚未生成计划：解析契约后点击“生成六方向计划与缺口”。未绑定数据时也会列出全部缺失方向与族数（0），不补造数据。"/>:<Space direction="vertical" style={{width:"100%"}} size={8}>
        <Space wrap>
          <Tag color={statusColor(p.training_balance_status)} data-testid="six-direction-plan-balance">planned_balance={p.training_balance_status}</Tag>
          <Tag data-testid="six-direction-plan-state">state={p.state}</Tag>
          <Tag>plan_coherent={String(p.plan_coherent)}</Tag>
          <Tag color="red" data-testid="six-direction-execution-state-tag">execution.state={p.execution.state}</Tag>
          <Tag>token_source={text(p.token_accounting.source)}</Tag>
        </Space>
        <Typography.Text type="secondary">
          token_accounting: tokens_verified={String(p.token_accounting.tokens_verified)}；tokenizer_digest={text(p.token_accounting.tokenizer_digest)}；
          specialist vs trilingual 计划监督 token 差={text(p.planned_arm_token_gap)}（容差内匹配={text(p.planned_arm_tokens_matched_within_tolerance)}）；
          specialist_directions={p.specialist_directions.join(", ")}。
        </Typography.Text>
        <Table size="small" rowKey="direction" pagination={false} dataSource={planDirs.map(d=>({key:d,...p.coverage.by_direction[d]}))}
          data-testid="six-direction-coverage-table"
          columns={[
            {title:"方向",dataIndex:"direction",render:v=><strong>{v}</strong>},
            {title:"FIT 状态",render:(_,r)=><Tag color={statusColor(r.status)}>{r.status}</Tag>},
            {title:"行数",dataIndex:"rows"},
            {title:"场景族数",dataIndex:"scenario_group_count"},
            {title:"映射 family_id 数",render:(_,r)=>r.mapping_family_id_count===null?"—(未绑定映射)":String(r.mapping_family_id_count)},
            {title:"缺口原因",render:(_,r)=>r.gap?<code>{r.gap.reason}</code>:"—"},
            {title:"缺口说明",render:(_,r)=>r.gap?text(r.gap.detail):"—"},
          ]}/>
        <Table size="small" rowKey="direction" pagination={false}
          dataSource={planDirs.map(d=>({key:d,direction:d,arm:p.arms.trilingual_candidate.by_direction?.[d] as Dict|undefined,bal:p.training_balance.by_direction?.[d] as Dict|undefined}))}
          data-testid="six-direction-token-table"
          columns={[
            {title:"方向",dataIndex:"direction",render:v=><strong>{v}</strong>},
            {title:"预登记权重",render:(_,r)=>numText(p.weights.declared[r.direction]??null)},
            {title:"目标抽样微批",render:(_,r)=>text(r.arm?.target_draws)},
            {title:"可抽微批",render:(_,r)=>text(r.arm?.drawn_micro_batches)},
            {title:"未满足抽数",render:(_,r)=>text(r.arm?.unfilled_draws)},
            {title:"计划监督 Token",render:(_,r)=>r.arm&&r.arm.planned_supervised_tokens!==null?text(r.arm.planned_supervised_tokens):"UNKNOWN（未绑定分词器/计数）"},
            {title:"计划 Token 占比",render:(_,r)=>r.arm&&typeof r.arm.planned_token_share==="number"?((r.arm.planned_token_share as number)*100).toFixed(2)+"%":"UNKNOWN"},
            {title:"占比-权重偏差",render:(_,r)=>r.bal&&typeof r.bal.share_deviation==="number"?numText(r.bal.share_deviation as number):"—"},
          ]}/>
        <Table size="small" rowKey="role" pagination={false}
          dataSource={Object.values(p.role_coverage).map(rc=>({role:rc.role,rc}))}
          columns={[
            {title:"数据角色",dataIndex:"role"},
            {title:"覆盖完整",render:(_,r)=>String(r.rc.complete)},
            {title:"缺失方向",render:(_,r)=>r.rc.missing_directions.length?r.rc.missing_directions.join(", "):"无"},
          ]}/>
        <Space wrap>
          <Tag color={p.role_partition.role_isolation==="ENFORCED"?"blue":"red"}>role_isolation={p.role_partition.role_isolation}</Tag>
          <Tag>role_partition.status={p.role_partition.status}</Tag>
        </Space>
        <Table size="small" rowKey="field" pagination={false} dataSource={Object.values(p.fields)}
          columns={[
            {title:"检查项",dataIndex:"field"},{title:"状态",render:(_,f)=><Tag color={statusColor(f.state)}>{f.state}</Tag>},
            {title:"原因",render:(_,f)=>f.reason??"—"},{title:"纠正/说明",render:(_,f)=>f.correction??"—"},
          ]}/>
        <Alert type="error" showIcon data-testid="six-direction-execution-blocked"
          message={`执行显式 BLOCKED（execution.state=${p.execution.state}，runnable=false，training_authorized=false，gpu_allocated=false）`}
          description={<Space direction="vertical" size={4} style={{width:"100%"}}>
            {p.execution.blockers.map(b=><Typography.Text key={b.code}><strong>{b.code}</strong>：{b.reason}</Typography.Text>)}
            <Typography.Title level={5} style={{margin:"6px 0 0"}}>精确恢复入口与操作步骤</Typography.Title>
            <ol style={{margin:0,paddingLeft:20}} data-testid="six-direction-recovery-steps">
              {((p.execution.recovery_entrypoint.operator_steps as string[]|undefined)??[]).map((s,i)=><li key={i}>{s}</li>)}
            </ol>
            <Typography.Text type="secondary">
              gpu_launch_entrypoint_status={text(p.execution.recovery_entrypoint.gpu_launch_entrypoint_status)}；python 模块：{text(p.execution.recovery_entrypoint.python_module)}
            </Typography.Text>
          </Space>}/>
      </Space>}
    </Card>

    <Card title="3. 六方向训练数据准入与角色分区账本核验（外部 HMAC + 快照对齐 + Parquet + 账本）" data-testid="six-direction-admission-card">
      <Alert type="warning" showIcon style={{marginBottom:8}} message="数据准入 ≠ 训练/执行授权：即使 admitted=true，training_authorized=false、runnable=false、execution 仍为 BLOCKED。HTTP 从不接受准入密钥/验证器（启动期绑定）。"/>
      <Space wrap className="tool-input">
        <Button type="primary" aria-label={SIX_DIRECTION_BUTTONS.admission} loading={state.busy==="admission"}
          disabled={!canRunAdmission} onClick={()=>void actions.verifyAdmission(true)}>{SIX_DIRECTION_BUTTONS.admission}</Button>
        <Button aria-label={SIX_DIRECTION_BUTTONS.receipts} disabled={locked} onClick={()=>void actions.refreshAdmissionReceipts()}>{SIX_DIRECTION_BUTTONS.receipts}</Button>
        {ad&&<Tag color={ad.admitted?"blue":"red"} data-testid="six-direction-admitted">admitted={String(ad.admitted)}</Tag>}
        {ad&&<Tag>data_admission={ad.data_admission}</Tag>}
        {ad&&<Tag color={ad.verifier_configured?"blue":"orange"}>verifier_configured={String(ad.verifier_configured)}</Tag>}
        {ad&&<Tag>ledger_recorded={String(ad.ledger_recorded)}</Tag>}
      </Space>
      {!ad?<Typography.Text type="secondary" style={{display:"block",marginTop:8}}>尚未执行准入核验；默认未在启动时绑定外部准入验证器时服务端 fail-closed（admitted=false）。</Typography.Text>:
        <Space direction="vertical" style={{width:"100%",marginTop:8}} size={6}>
          {ad.reasons.length>0&&<Typography.Text type="secondary">顶层原因：{ad.reasons.join("；")}</Typography.Text>}
          <Table size="small" rowKey="direction" pagination={false}
            dataSource={ad.expected_directions.map(d=>({key:d,...ad.by_direction[d]}))}
            data-testid="six-direction-admission-table"
            columns={[
              {title:"方向",dataIndex:"direction",render:v=><strong>{v}</strong>},
              {title:"该向数据准入",render:(_,r)=><Tag color={r.admitted?"blue":"red"}>{r.admitted?"admitted=true":"admitted=false"}</Tag>},
              {title:"快照对齐核验",render:(_,r)=>String(r.snapshot_verified)},
              {title:"Parquet 重开",render:(_,r)=>String(r.parquet_verified)},
              {title:"HMAC 凭据",render:(_,r)=>String(r.hmac_verified)},
              {title:"角色分区账本",render:(_,r)=>String(r.ledger_clean)},
              {title:"原因 / 拒绝码",render:(_,r)=>r.reasons.length?r.reasons.join("；"):"—"},
            ]}/>
        </Space>}
      {state.admissionReceipts.length>0&&<Typography.Text type="secondary" style={{display:"block",marginTop:8}}>
        已持久化准入回执尝试记录：{state.admissionReceipts.length} 条（最近 decision={state.admissionReceipts[0].decision}，receipt_digest={state.admissionReceipts[0].receipt_digest.slice(0,16)}…）。
      </Typography.Text>}
    </Card>

    <Card title="4. 原模型（base/M0 只生成） vs 中缅专项（M1） vs 三语候选（M2）：六向结果、迁移与语义/资源状态" data-testid="six-direction-comparison-card">
      <Space wrap className="tool-input" style={{marginBottom:8}}>
        <Button type="primary" aria-label={SIX_DIRECTION_BUTTONS.compare} loading={state.busy==="compare"}
          disabled={!canRunAdmission} onClick={()=>void actions.compare()}>{SIX_DIRECTION_BUTTONS.compare}</Button>
        <Typography.Text type="secondary">服务端读取 bundle 参考与输出并运行 T07A score_directional（客户端不上传指标数值）。</Typography.Text>
      </Space>
      {!comp?<Empty description="尚未加载六向三臂比较。结果按逐向独立分母展示；缺失方向保留槽位且不显示伪造分数。"/>:<Space direction="vertical" style={{width:"100%"}} size={8}>
        <Space wrap>
          <Tag color="orange" data-testid="six-direction-evidence-class">{comp.evidence_class}</Tag>
          <Tag color={statusColor(comp.quality_status)} data-testid="six-direction-quality-status">quality_status={comp.quality_status}</Tag>
          <Tag data-testid="six-direction-evaluation-status">evaluation_status={comp.evaluation_status}</Tag>
          <Tag color={statusColor(comp.training_balance_status)} data-testid="six-direction-comparison-balance">actual_training_balance={comp.training_balance_status}</Tag>
          <Tag data-testid="six-direction-planned-schedule-balance">planned_schedule_balance={text(comp.planned_schedule_balance_status)}</Tag>
          <Tag>coverage_complete={String(comp.coverage_complete)}</Tag>
          <Tag color="red">execution=BLOCKED</Tag>
          <Tag>adoption=NOT_DETERMINED</Tag>
        </Space>
        <div data-testid="six-direction-status-flags"><Space wrap size={4}>
          {comp.status_flags.map(f=><Tag key={f} color={f==="DIRECTION_REGRESSION"||f==="MISSING_DIRECTION"||f==="UNBALANCED_TRAINING"?"red":"default"}>{f}</Tag>)}
        </Space></div>

        <Row gutter={[8,8]}>
          {(["base","zh_my_specialist","trilingual_candidate"] as const).map(arm=>{
            const a=comp.arms[arm];
            const label=arm==="base"?"原模型 base（M0 只生成）":arm==="zh_my_specialist"?"中缅专项 zh_my_specialist（M1 契约臂位）":"三语候选 trilingual_candidate（M2）";
            return <Col xs={24} md={8} key={arm}><Card size="small" title={label}>
              <div>present={String(a.present)} · role_in_design={a.role_in_design}</div>
              <div>model_digest：<code>{text(a.model_digest)}</code></div>
            </Card></Col>;
          })}
        </Row>

        <div data-testid="six-direction-migration">
          <Typography.Title level={5} style={{marginBottom:4}}>迁移对照（逐向列出，绝不跨向平均掩盖单方向回退）</Typography.Title>
          {migGroup(comp.migration.zh_x.label,comp.migration.zh_x,"migration-zh-x")}
          {migGroup(comp.migration.en_x.label,comp.migration.en_x,"migration-en-x")}
          {migGroup(comp.migration.zh_en.label,comp.migration.zh_en,"migration-zh-en")}
        </div>

        <Table size="small" rowKey="direction" pagination={false} scroll={{x:1400}}
          dataSource={comp.expected_directions.map(d=>({key:d,...comp.directions[d]}))}
          rowClassName={r=>"six-direction-row-"+r.direction}
          data-testid="six-direction-results-table"
          columns={[
            {title:"方向",dataIndex:"direction",render:v=><strong>{v}</strong>},
            {title:"方向状态",render:(_,r)=><Tag color={statusColor(r.state)} data-state={r.state}>{r.state}</Tag>},
            {title:"各向分母 (base/专项/候选)",render:(_,r)=>`${text(r.denominators.base)} / ${text(r.denominators.zh_my_specialist)} / ${text(r.denominators.trilingual_candidate)}`},
            {title:"候选分母 n / 族数",render:(_,r)=>`${text(r.n)} / ${text(r.family_count)}`},
            {title:"Δ语料(vs专项)",render:(_,r)=>r.state==="EVALUATED"?numText(r.delta_corpus_chrfpp_vs_specialist,true):"—"},
            {title:"Δ语料(vs基座)",render:(_,r)=>r.state==="EVALUATED"?numText(r.delta_corpus_chrfpp_vs_base,true):"—"},
            {title:"Δ句均(vs专项)",render:(_,r)=>r.state==="EVALUATED"?numText(r.delta_sentence_chrfpp_vs_specialist,true):"—"},
            {title:"回退(vs专项)",render:(_,r)=>r.regressed_vs_specialist===null?"未知":r.regressed_vs_specialist?"回退":"未回退"},
            {title:"语义状态 / 未完成标记",render:(_,r)=><span>{text(r.candidate_semantic_status)}{r.incomplete_markers.length?" ["+r.incomplete_markers.join(",")+"]":""}</span>},
            {title:"延迟 ms / 峰值显存",render:(_,r)=>{
              const res=r.resources.trilingual_candidate??{};
              return `${res.latency_ms_total===null||res.latency_ms_total===undefined?"—":String(res.latency_ms_total)} / ${res.peak_vram_bytes===null||res.peak_vram_bytes===undefined?"—":String(res.peak_vram_bytes)}`;
            }},
            {title:"原因/缺口",render:(_,r)=>r.reasons.length?r.reasons.join("；"):"—"},
          ]}/>

        <div data-testid="six-direction-retention">
          <Typography.Text type="secondary">
            RETENTION 独立报告：state={comp.retention.state}（merged_into_dev_quality=false，绝不并入 DEV 质量或反馈）；
            INDEPENDENT_EVAL 密封集未读取（sealed_independent_eval_read=false）。
          </Typography.Text>
        </div>
        <div data-testid="six-direction-unmeasured">
          <Space wrap size={4} align="center">
            <Typography.Text strong>未测项单列（single-list untested items）：</Typography.Text>
            {comp.unmeasured.map(u=><Tag key={u} color="default">{u}</Tag>)}
          </Space>
          <div><Typography.Text type="secondary">
            第二种 X：second_x.status={comp.second_x.status}（extrapolated=false，仅在具备相应资产时单独实测，不外推质量）。
            real_training_evidence=false · synthetic_contract_only=true · report_digest={comp.report_digest.slice(0,20)}…
          </Typography.Text></div>
        </div>
      </Space>}
    </Card>
  </Space>;
}

const STORAGE_SD_KEY=(project:string)=>"xmodel.t07b.selection."+project;

export function SixDirectionPanel({project,tools,disabled=false}:{project:string;tools:SixDirectionTools;disabled?:boolean}){
  const [state,reactDispatch]=useReducer(sixDirectionReducer,project,p=>{
    const init=sixDirectionInitialState(p);
    try{
      if(typeof window!=="undefined"&&window.sessionStorage){
        const raw=window.sessionStorage.getItem(STORAGE_SD_KEY(p));
        if(raw){
          const saved:unknown=JSON.parse(raw);
          if(isObj(saved)){
            const xl=typeof saved.xLanguage==="string"&&saved.xLanguage?saved.xLanguage:init.xLanguage;
            const dirs=safeSixDirs(xl);
            return {...init,xLanguage:xl,subsetDirections:dirs,
              weightsText:equalWeightsText(dirs),
              dataRef:typeof saved.dataRef==="string"?saved.dataRef:"",
              modelRef:typeof saved.modelRef==="string"?saved.modelRef:""};
          }
        }
      }
    }catch{/* storage unavailable */}
    return init;
  });
  const stateRef=useRef(state);stateRef.current=state;
  const dispatch=(a:SixDirectionAction)=>{stateRef.current=sixDirectionReducer(stateRef.current,a);reactDispatch(a);};
  const safeTools=useMemo(()=>tools,[tools]);
  const controller=useMemo(()=>createSixDirectionController({
    project,tools:safeTools,getState:()=>stateRef.current,dispatch,
  }),[project,safeTools]);

  const prevInputs=useRef({xLanguage:state.xLanguage,dataRef:state.dataRef,modelRef:state.modelRef});
  useEffect(()=>{
    const cur={xLanguage:state.xLanguage,dataRef:state.dataRef,modelRef:state.modelRef};
    if(cur.xLanguage===prevInputs.current.xLanguage&&cur.dataRef===prevInputs.current.dataRef&&cur.modelRef===prevInputs.current.modelRef)return;
    prevInputs.current=cur;
    try{
      if(typeof window!=="undefined"&&window.sessionStorage)
        window.sessionStorage.setItem(STORAGE_SD_KEY(project),JSON.stringify(cur));
    }catch{/* ignore */}
  },[state.xLanguage,state.dataRef,state.modelRef,project]);

  const loadedProject=useRef<string|null>(null);
  useEffect(()=>{
    if(loadedProject.current===project)return;
    loadedProject.current=project;
    void controller.refreshAdmissionReceipts();
  },[project,controller]);

  return <SixDirectionView state={state} actions={controller} disabled={disabled}/>;
}
