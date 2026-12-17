// Pure DF14 dataset-factory model and contracts shared by the studio panel and
// tests. No react import so the existing node:test layout can load it directly.
import type {FactoryMethod,FactorySettings,FactoryLimits,FactoryExperience,FactoryVersion} from "./api.ts";

export type RecordValue=Record<string,unknown>;

// ===== DF14 Dataset Studio（数据集工厂）=====
// Candidate-only typed generation over the existing dataset-factory endpoints.
// The teacher route is server-owned (default DeepSeek Flash); no secret input.
// Everything shown comes from actual persisted evidence; historical success is
// experience only and never implies training admission.
export const FACTORY_LABEL_METHODS=["seed_expand","paraphrase","evol_instruct"];
export const FACTORY_KIND_LABELS:Record<string,string>={translation:"翻译",instruction:"指令",response:"回复",corpus:"语料",preference:"偏好对",reward:"奖励任务"};
export const FACTORY_IMPORT_KINDS=Object.keys(FACTORY_KIND_LABELS);
export const FACTORY_META_FIELDS=["id","group","role","origin"];
export const FACTORY_KIND_FIELDS:Record<string,string[]>={
  translation:["direction","source","target"],instruction:["instruction","input","output"],
  response:["prompt","response"],corpus:["text"],preference:["prompt","chosen","rejected"],reward:["prompt","expected","verifier"]};
export const FACTORY_VIEWS_BY_KIND:Record<string,string[]>={
  translation:["FIT_SUPERVISION","FIT_PROMPTS_ONLY"],instruction:["FIT_SUPERVISION","FIT_PROMPTS_ONLY"],
  response:["FIT_SUPERVISION","FIT_PROMPTS_ONLY"],corpus:["FIT_CORPUS_TEXT"],
  calibration:["FIT_CALIBRATION_SOURCE_ONLY"],preference:["FIT_PREFERENCE"],reward:["FIT_REWARD_TASKS"]};
export const DEFAULT_FACTORY_LIMITS:FactoryLimits={rows:20,requests:20,attempts:20,attempts_per_request:2,
  input_bytes:65536,input_tokens:8192,output_tokens:2048,total_reserved_tokens:204800,wall_seconds:1800,call_seconds:120};
export const FACTORY_TERMINAL=new Set(["COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED","RECOVERY_REQUIRED"]);
export const FACTORY_ACTIVE=new Set(["QUEUED","RUNNING"]);
export const hex64=(x:unknown):x is string=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
export const stored=(key:string)=>{try{return globalThis.sessionStorage?.getItem(key)??""}catch{return ""}};
export const remember=(key:string,value:string)=>{try{globalThis.sessionStorage?.setItem(key,value)}catch{/* 隔离环境忽略 */}};
export function factorySourceKind(method:FactoryMethod|undefined,kind:string):string|null{
  if(!method?.requires_seed)return null;
  return method.id==="back_translation"?"corpus":kind;
}
export function buildFactorySettings(input:{method:FactoryMethod;kind:string;direction:string;brief:string;count:number;
  maxNewTokens:number;rowBudget:number;seed:number;threshold:number;checkLanguage:boolean;includeLabels:boolean;
  weightValue:number|null;seedIds:string[];limits:FactoryLimits}):FactorySettings{
  const m=input.method;
  const brief=input.brief.trim();
  if(!brief||brief.length>4096)throw Error("需求简介必填且不超过 4096 字");
  if(!(Number.isInteger(input.count)&&input.count>=1&&input.count<=80))throw Error("候选数量必须是 1..80");
  const seeded=m.requires_seed;
  const seeds=seeded?[...new Set(input.seedIds)]:[];
  if(seeded&&(!seeds.length||seeds.some(s=>!s)))throw Error("种子方法必须选择至少一个明确的种子 ID");
  if(seeded&&input.count<seeds.length)throw Error("候选数量必须覆盖已选种子数");
  const kind=m.output_kinds.includes(input.kind)?input.kind:m.output_kinds[0];
  const direction=kind==="translation"?input.direction:null;
  const includeLabels=FACTORY_LABEL_METHODS.includes(m.id)?input.includeLabels:false;
  const weights=kind==="translation"&&input.weightValue!==null&&input.weightValue>0?{[direction as string]:input.weightValue}:null;
  if(!Number.isInteger(input.maxNewTokens)||input.maxNewTokens<1||input.maxNewTokens>4096)throw Error("输出 Token 上限无效");
  if(!Number.isInteger(input.rowBudget)||input.rowBudget<1||input.rowBudget>input.count)throw Error("组合预算必须介于 1 和候选数量之间");
  if(!Number.isInteger(input.seed))throw Error("组合随机种子无效");
  if(!(typeof input.threshold==="number"&&isFinite(input.threshold)&&input.threshold>=.7&&input.threshold<=1))throw Error("近似阈值必须介于 0.7 和 1 之间");
  return {method:m.id,kind,brief,count:input.count,seed_ids:seeded?seeds:null,direction,
    include_seed_labels:includeLabels,max_new_tokens:input.maxNewTokens,row_budget:input.rowBudget,seed:input.seed,
    weights,near_threshold:input.threshold,check_language:input.checkLanguage,limits:input.limits};
}
export function factoryLimitsReason(limits:FactoryLimits,count:number,maxNewTokens:number,rowBudget:number=10):string|null{
  const checks:[boolean,string][]=[
    [!(Number.isInteger(limits.rows)&&limits.rows>=1&&limits.rows<=80),"行上限必须是 1..80"],
    [!(Number.isInteger(limits.requests)&&limits.requests>=1&&limits.requests<=80),"请求上限必须是 1..80"],
    [!(Number.isInteger(limits.attempts)&&limits.attempts>=1&&limits.attempts<=160),"尝试上限必须是 1..160"],
    [!(Number.isInteger(limits.input_tokens)&&limits.input_tokens>=1&&limits.input_tokens<=65536),"输入保留必须介于 1..65536"],
    [!(Number.isInteger(limits.output_tokens)&&limits.output_tokens>=1&&limits.output_tokens<=4096),"输出保留必须介于 1..4096"],
    [!(Number.isInteger(limits.total_reserved_tokens)&&limits.total_reserved_tokens>=1&&limits.total_reserved_tokens<=10000000),"总保留 Token 必须是 1..10000000"],
    [!(Number.isInteger(limits.wall_seconds)&&limits.wall_seconds>=1&&limits.wall_seconds<=3540),"墙钟上限必须是 1..3540 秒"],
    [!(Number.isInteger(limits.call_seconds)&&limits.call_seconds>=1&&limits.call_seconds<=600),"单次调用上限必须是 1..600 秒"],
    [limits.rows<count||limits.requests<count,"请求/行上限不能低于候选数量"],
    [limits.attempts<count,"尝试上限不能低于候选数量"],
    [count*(limits.input_tokens+maxNewTokens)>limits.total_reserved_tokens,"总保留 Token 必须覆盖 候选数×(输入+输出)"],
    [limits.output_tokens<maxNewTokens,"输出保留不能低于输出 Token 上限"],
    [rowBudget>count,"组合预算不能大于候选数量"]];
  return checks.find(([bad])=>bad)?.[1]??null;
}
export function factoryRunGate(input:{planKey:string|null;currentKey:string;approved:boolean;remoteConfigured:boolean|null;
  seedRequired:boolean;seedIds:string[];seedRows:RecordValue[];kind:string;direction:string;methodId:string;
  limitsReason:string|null}):string|null{
  if(input.limitsReason)return input.limitsReason;
  if(input.planKey===null)return "先生成精确计划预览";
  if(input.currentKey!==input.planKey)return "设置已变化；请重新生成计划";
  if(!input.approved)return "需要显式勾选批准";
  if(input.seedRequired&&!input.seedIds.length)return "种子方法需要选择来源版本与种子";
  if(input.remoteConfigured===false)return "服务端未配置教师路由；先在服务端配置后再执行";
  if(input.kind==="translation"&&input.methodId!=="back_translation"){
    const byId=new Map(input.seedRows.map(r=>[String(r.id),r]));
    const bad=input.seedIds.filter(id=>{const row=byId.get(id);return row&&row["direction"]!==input.direction});
    if(bad.length)return "已选种子的方向与生成方向不一致："+bad.join("、");
  }
  return null;
}
export function factoryContribution(experiences:FactoryExperience[]|null,assets:FactoryVersion[]|null):{versions:{version_id:string;name:string|null}[];reports:{digest:string|null;adoption:string|null;value:RecordValue;deltas:string[]}[];demands:{experience_id:string;requests:unknown[]}[]}{
  const versions:{version_id:string;name:string|null}[]=[];const seen=new Set<string>();
  for(const e of experiences??[])if(e.outcome==="SCOPED_SUCCESS")for(const v of e.versions)
    if(!seen.has(v)){seen.add(v);versions.push({version_id:v,name:assets?.find(a=>a.version_id===v)?.name??null})}
  const reports:{digest:string|null;adoption:string|null;value:RecordValue;deltas:string[]}[]=[];
  const reportKeys=["data_evolution_report","next_fit_demand","compare_report","evolution_report","data_evolution"];
  for(const a of assets??[])for(const key of reportKeys){
    const value=a.provenance?.[key];
    if(!!value&&typeof value==="object"&&!Array.isArray(value)){
      const record=value as RecordValue;
      reports.push({digest:typeof record.evidence_digest==="string"?record.evidence_digest:
        typeof record.digest==="string"?record.digest:null,
        adoption:typeof record.adoption==="string"?record.adoption:null,value:record,deltas:deltaLines(record)});
    }
  }
  const demands:{experience_id:string;requests:unknown[]}[]=[];
  for(const e of experiences??[]){
    const comparison=(e.evidence as RecordValue|undefined)?.comparison;
    if(!!comparison&&typeof comparison==="object"&&!Array.isArray(comparison)){
      const record=comparison as RecordValue;
      reports.push({digest:e.evidence_digest,adoption:typeof record.adoption==="string"?record.adoption:null,
        value:{comparison:record},deltas:deltaLines(record)});
      const feedback=record.feedback;
      const requests=!!feedback&&typeof feedback==="object"&&Array.isArray((feedback as RecordValue).requests)
        ?(feedback as RecordValue).requests as unknown[]:[];
      if(requests.length)demands.push({experience_id:e.experience_id,requests});
    }
  }
  return {versions,reports,demands};
}
function deltaLines(record:RecordValue):string[]{
  const lines=Object.entries(record).filter(([,v])=>typeof v==="number"&&isFinite(v))
    .map(([k,v])=>k+": "+String(v));
  for(const role of ["dev","retention"]){
    const metrics=(record[role] as RecordValue|undefined)?.metrics;
    if(!!metrics&&typeof metrics==="object"&&!Array.isArray(metrics))for(const [direction,value] of Object.entries(metrics)){
      const delta=(value as RecordValue)?.delta_chrfpp;
      if(typeof delta==="number"&&isFinite(delta))lines.push(role+"."+direction+".delta_chrfpp: "+String(delta));
    }
  }
  return lines;}
