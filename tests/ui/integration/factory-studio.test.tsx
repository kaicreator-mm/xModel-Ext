import test from "node:test";
import assert from "node:assert/strict";
import {DEFAULT_FACTORY_LIMITS,FACTORY_LABEL_METHODS,FACTORY_KIND_FIELDS,FACTORY_VIEWS_BY_KIND,
  buildFactorySettings,factoryLimitsReason,factoryRunGate,factoryContribution,factorySourceKind} from "../../../apps/web/src/factory-model.ts";
import type {ToolClient,FactoryClient,FactoryMethod,FactoryExperience,FactoryVersion} from "../../../apps/web/src/api.ts";

const A="a".repeat(64),C="c".repeat(64);
const seedMethod:FactoryMethod={id:"seed_expand",output_kinds:["translation"],requires_seed:true,version:"v",
  state:"SUPPORTED_CANDIDATE",instruction:"expand"};
const rootMethod:FactoryMethod={id:"self_instruct",output_kinds:["instruction","translation","response"],requires_seed:false,
  version:"v",state:"SUPPORTED_CANDIDATE",instruction:"instruct"};
const backMethod:FactoryMethod={id:"back_translation",output_kinds:["translation"],requires_seed:true,version:"v",
  state:"SUPPORTED_CANDIDATE",instruction:"back"};
const preferenceMethod:FactoryMethod={id:"preference",output_kinds:["preference"],requires_seed:false,version:"v",
  state:"SUPPORTED_CANDIDATE",instruction:"prefer"};
const base={method:seedMethod,kind:"translation",direction:"zh-my",brief:"旅游领域",count:4,maxNewTokens:512,rowBudget:2,
  seed:7,threshold:.85,checkLanguage:true,includeLabels:false,weightValue:null,seedIds:["s1","s2"],limits:DEFAULT_FACTORY_LIMITS};

test("settings builder follows method contract: seeds, labels, direction, weights",()=>{
  const seeded=buildFactorySettings(base);
  assert.deepEqual(seeded.seed_ids,["s1","s2"]);
  assert.equal(seeded.direction,"zh-my");
  assert.equal(seeded.include_seed_labels,false);
  assert.equal(seeded.weights,null);
  const labeled=buildFactorySettings({...base,includeLabels:true,method:{...seedMethod,id:"paraphrase"}});
  assert.equal(labeled.include_seed_labels,true);
  const distill=buildFactorySettings({...base,includeLabels:true,method:{...seedMethod,id:"response_distillation"}});
  assert.equal(distill.include_seed_labels,false,"非标签方法不能携带种子标签");
  const instructed=buildFactorySettings({...base,method:rootMethod,kind:"translation",seedIds:[]});
  assert.equal(instructed.method,"self_instruct");
  assert.equal(instructed.kind,"translation");
  assert.deepEqual(instructed.seed_ids,null);
  const instructedOnly=buildFactorySettings({...base,method:rootMethod,kind:"instruction",seedIds:[]});
  assert.equal(instructedOnly.kind,"instruction");
  assert.equal(instructedOnly.direction,null,"非翻译类型不携带方向");
  assert.equal(instructedOnly.weights,null);
  const weighted=buildFactorySettings({...base,weightValue:1.25});
  assert.deepEqual(weighted.weights,{"zh-my":1.25});
  const prefer=buildFactorySettings({...base,method:preferenceMethod,kind:"preference",seedIds:[]});
  assert.equal(prefer.kind,"preference");
  assert.equal(prefer.direction,null);
  const back=buildFactorySettings({...base,method:backMethod});
  assert.equal(back.method,"back_translation");
  assert.equal(back.direction,"zh-my");
  assert.throws(()=>buildFactorySettings({...base,seedIds:[]}),/种子/);
  assert.throws(()=>buildFactorySettings({...base,count:1}),/覆盖/);
  assert.throws(()=>buildFactorySettings({...base,brief:"  "}),/简介/);
  assert.throws(()=>buildFactorySettings({...base,rowBudget:9}),/组合预算/);
  assert.throws(()=>buildFactorySettings({...base,threshold:.5}),/近似阈值/);
});

test("finite limits gate with safe defaults and concrete reasons",()=>{
  assert.equal(factoryLimitsReason(DEFAULT_FACTORY_LIMITS,10,512),null);
  assert.equal(factoryLimitsReason(DEFAULT_FACTORY_LIMITS,10,512,10),null);
  assert.equal(factoryLimitsReason(DEFAULT_FACTORY_LIMITS,4,512,10),"组合预算不能大于候选数量");
  assert.equal(factoryLimitsReason(DEFAULT_FACTORY_LIMITS,80,512),"请求/行上限不能低于候选数量");
  assert.equal(factoryLimitsReason(DEFAULT_FACTORY_LIMITS,80,512,20),"请求/行上限不能低于候选数量");
  assert.equal(factoryLimitsReason({...DEFAULT_FACTORY_LIMITS,attempts:4},10,512),"尝试上限不能低于候选数量");
  assert.equal(factoryLimitsReason({...DEFAULT_FACTORY_LIMITS,output_tokens:256},10,512),"输出保留不能低于输出 Token 上限");
  assert.equal(factoryLimitsReason({...DEFAULT_FACTORY_LIMITS,total_reserved_tokens:5000},10,512),"总保留 Token 必须覆盖 候选数×(输入+输出)");
  assert.equal(factoryLimitsReason({...DEFAULT_FACTORY_LIMITS,wall_seconds:3600},10,512),"墙钟上限必须是 1..3540 秒");
});

test("run gate requires plan freshness, approval, teacher and consistent seeds",()=>{
  const good={planKey:"k",currentKey:"k",approved:true,remoteConfigured:true,seedRequired:true,seedIds:["s1"],
    seedRows:[{id:"s1",direction:"zh-my"}],kind:"translation",direction:"zh-my",methodId:"seed_expand",limitsReason:null};
  assert.equal(factoryRunGate(good),null);
  assert.equal(factoryRunGate({...good,planKey:null}),"先生成精确计划预览");
  assert.equal(factoryRunGate({...good,currentKey:"k2"}),"设置已变化；请重新生成计划");
  assert.equal(factoryRunGate({...good,approved:false}),"需要显式勾选批准");
  assert.equal(factoryRunGate({...good,remoteConfigured:false}),"服务端未配置教师路由；先在服务端配置后再执行");
  assert.equal(factoryRunGate({...good,seedIds:[]}),"种子方法需要选择来源版本与种子");
  assert.match(factoryRunGate({...good,seedRows:[{id:"s1",direction:"my-zh"}]})??"",/方向不一致/);
  assert.equal(factoryRunGate({...good,limitsReason:"上限无效"}),"上限无效");
});

test("source kind and contract tables match the typed catalog",()=>{
  assert.equal(factorySourceKind(undefined,"translation"),null);
  assert.equal(factorySourceKind(rootMethod,"instruction"),null);
  assert.equal(factorySourceKind(seedMethod,"instruction"),"instruction");
  assert.equal(factorySourceKind(backMethod,"translation"),"corpus");
  assert.deepEqual(FACTORY_KIND_FIELDS.translation,["direction","source","target"]);
  assert.deepEqual(FACTORY_VIEWS_BY_KIND.corpus,["FIT_CORPUS_TEXT"]);
  assert.deepEqual(FACTORY_LABEL_METHODS,["seed_expand","paraphrase","evol_instruct"]);
  assert.equal(DEFAULT_FACTORY_LIMITS.attempts_per_request,2);
});

test("contribution uses only persisted success versions and provenance reports",()=>{
  const exp=(outcome:FactoryExperience["outcome"],versions:string[]):FactoryExperience=>
    ({experience_id:C,project:"p",method:"self_instruct",outcome,condition:"c",lesson:"l",evidence_digest:A,
      versions,runnable:false,training_authorized:false});
  const asset=(provenance:Record<string,unknown>):FactoryVersion=>({version_id:A,version:"typed-dataset-registry-v2",
    name:"seed",tags:[],parent_versions:[],provenance,format:"parquet",file_sha256:A,
    row_provenance_status:"decl",asset:{project:"p",namespace:"application",kind:"translation",role:"FIT",
    source_digest:A,parents:[],operation_digest:{}},scope:"TYPED_DATASET_VERSION",data_admission:"UNKNOWN",
    training_authorized:false});
  const found=factoryContribution([exp("SCOPED_SUCCESS",[A]),exp("NEGATIVE",[A])],[asset({kind:"IMPORT"})]);
  assert.deepEqual(found.versions,[{version_id:A,name:"seed"}]);
  assert.deepEqual(found.reports,[]);
  const empty=factoryContribution(null,null);
  assert.deepEqual(empty,{versions:[],reports:[],demands:[]});
  const comparisonExp={...exp("SCOPED_SUCCESS",[]),evidence:{comparison:{adoption:"NOT_DETERMINED",
    includes_reference_text:false,dev:{metrics:{"my-zh":{delta_chrfpp:-3.203938897}}},
    retention:{metrics:{"zh-my":{delta_chrfpp:1.371615384}}},feedback:{requests:[{id:"next-fit"}]}}}} as FactoryExperience;
  const report=factoryContribution([exp("SCOPED_SUCCESS",[]),comparisonExp],[
    asset({kind:"IMPORT",data_evolution_report:{report:"matched",evidence_digest:"d".repeat(64),adoption:"NOT_DETERMINED"}}),
    asset({kind:"IMPORT",provenance_note:"not a report"})]);
  assert.equal(report.versions.length,0,"没有版本关联时不显示贡献版本");
  assert.equal(report.reports.length,2);
  assert.equal(report.reports[0].adoption,"NOT_DETERMINED");
  assert.match(report.reports[0].digest??"",/^d{64}$/);
  assert.equal(report.reports[1].adoption,"NOT_DETERMINED");
  assert.deepEqual(report.reports[1].deltas,["dev.my-zh.delta_chrfpp: -3.203938897","retention.zh-my.delta_chrfpp: 1.371615384"],"真实嵌套报告的正负差值必须原样显示");
  assert.deepEqual(report.demands,[{experience_id:C,requests:[{id:"next-fit"}]}]);
  const plain=factoryContribution([{...exp("SCOPED_SUCCESS",[A]),evidence:undefined}],[asset({kind:"IMPORT"})]);
  assert.deepEqual(plain.demands,[],"无 evidence 的经验不产生需求或报告");
});

