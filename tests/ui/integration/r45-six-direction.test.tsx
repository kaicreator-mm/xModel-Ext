/**
 * R4.5 T07B six-direction workflow/UI contract and rendering tests.
 *
 * Two evidence tiers, explicitly separated:
 * 1. REAL FastAPI TestClient responses recorded by
 *    tests/api/export_r45_six_direction_fixtures.py into
 *    tests/ui/fixtures/r45-six-direction-responses.json (real ApplicationService,
 *    real sacrebleu scoring, real Parquet reopen, real HMAC admission and durable
 *    ledger on synthetic contract-only fixtures). The mock fetcher here ONLY
 *    replays those recorded backend HTTP responses to the REAL toolClient and
 *    REAL parsers and asserts exact request URL/method/body parity. It never
 *    invents backend metric numbers.
 * 2. Strict tamper/forgery negatives and explicitly labelled synthetic negative
 *    transport responses (marked MOCKED RESPONSE / tamper of real response).
 *
 * NO browser, NO GPU, NO network is launched by this file. Synthetic fixture
 * evidence is contract-only and is never real six-direction training quality.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {
  toolClient,parseRunComparison,parseSixDirectionPlan,parseSixDirectionComparison,
  parseSixDirectionAdmission,parseDirectionContractManifest,StudioHttpError,sixDirectionsForX,
} from "../../../apps/web/src/api.ts";
import type {
  ToolClient,SixDirectionComparisonResult,SixDirectionPlanResult,DirectionContractManifest,
} from "../../../apps/web/src/api.ts";
import {
  SixDirectionPanel,SixDirectionView,sixDirectionInitialState,sixDirectionReducer,
  createSixDirectionController,sixDirectionSubmitGate,freshSixDirectionContract,
  buildSixDirectionPlanInput,SIX_DIRECTION_BUTTONS,
  type SixDirectionState,type SixDirectionAction,type SixDirectionActions,
} from "../../../apps/web/src/SixDirectionPanel.tsx";
import {
  RunWorkbenchView,runWorkbenchInitialState,runWorkbenchReducer,createRunWorkbenchController,
  type RunWorkbenchTools,
} from "../../../apps/web/src/RunWorkbench.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";

const webRequire=createRequire(new URL("../../../apps/web/package.json",import.meta.url));
const React=webRequire("react") as typeof import("react");
const {renderToStaticMarkup}=webRequire("react-dom/server") as typeof import("react-dom/server");

type Dict=Record<string,unknown>;
type FixtureCase={
  name:string;client_method:string;method:"GET"|"POST";url:string;
  input:Dict|null;body:Dict|null;enforce_body_match:boolean;status:number;content_type:string;
  response:Dict;
};
type FixtureFile={fixture_version:string;origin:string;project_id:string;run_project_id:string;contract_my:DirectionContractManifest;cases:FixtureCase[]};
const fixture=JSON.parse(readFileSync(new URL("../fixtures/r45-six-direction-responses.json",import.meta.url),"utf8")) as FixtureFile;
const byName=(name:string):FixtureCase=>{
  const c=fixture.cases.find(x=>x.name===name);
  assert.ok(c,`fixture case ${name} must exist`);
  return c!;
};

const PROJECT=fixture.project_id;
const clone=<T,>(v:T):T=>JSON.parse(JSON.stringify(v)) as T;

type TreeEl={type:unknown;props:Record<string,any>};
function collect(node:unknown,out:TreeEl[]=[]):TreeEl[]{
  if(!node||typeof node!=="object")return out;
  if(Array.isArray(node)){for(const c of node)collect(c,out);return out;}
  const el=node as TreeEl;
  if(el.props&&typeof el.props==="object"){out.push(el);collect(el.props.children,out);}
  return out;
}
function byAria(tree:unknown,label:string):TreeEl{
  const el=collect(tree).find(e=>e.props["aria-label"]===label);
  assert.ok(el,`element aria-label="${label}" must exist`);
  return el!;
}
function hasTestId(tree:unknown,id:string):boolean{
  return collect(tree).some(e=>e.props["data-testid"]===id);
}
function htmlText(html:string):string{
  return html.replace(/<[^>]+>/g," ").replace(/\s+/g," ");
}
function extractRowText(html:string,dir:string):string{
  // Scope to six-direction results table (admission table also lists <strong>dir</strong> earlier).
  const marker='data-testid="six-direction-results-table"';
  const start=html.indexOf(marker);
  assert.ok(start>=0,"six-direction-results-table must be present in HTML");
  const sub=html.slice(start);
  const re=new RegExp(`<tr[^>]*>(?:(?!</tr>)[\\s\\S])*?<strong>${dir}<\\/strong>(?:(?!</tr>)[\\s\\S])*?<\\/tr>`,"g");
  const m=re.exec(sub);
  assert.ok(m,`results row for direction ${dir} must exist in rendered HTML`);
  return htmlText(m![0]);
}

function replayFetcher(c:FixtureCase,spy?:{calls:{url:string;init?:RequestInit}[]}):typeof fetch{
  return (async(input:RequestInfo|URL,init?:RequestInit)=>{
    const url=String(input);
    spy?.calls.push({url,init});
    assert.equal(url,c.url,`request URL must match real FastAPI recorded URL for ${c.name}`);
    assert.equal(init?.method??"GET",c.method,`method must match for ${c.name}`);
    if(c.enforce_body_match){
      const parsed=init?.body?JSON.parse(String(init.body)):null;
      assert.deepEqual(parsed,c.body,`toolClient HTTP body must equal real FastAPI accepted body for ${c.name}`);
    }
    return new Response(JSON.stringify(c.response),{status:c.status,headers:{"content-type":c.content_type}});
  }) as typeof fetch;
}

async function invokeCase(client:ToolClient,c:FixtureCase):Promise<unknown>{
  const input=c.input as Dict|null;
  switch(c.client_method){
    case "sixDirectionContract":
      return client.sixDirectionContract(PROJECT,input as Parameters<ToolClient["sixDirectionContract"]>[1]);
    case "sixDirectionPlan":
      return client.sixDirectionPlan(PROJECT,input as unknown as Parameters<ToolClient["sixDirectionPlan"]>[1]);
    case "sixDirectionAdmissionVerify":
      return client.sixDirectionAdmissionVerify(PROJECT,input as unknown as Parameters<ToolClient["sixDirectionAdmissionVerify"]>[1]);
    case "sixDirectionAdmissionReceipts":
      return client.sixDirectionAdmissionReceipts(PROJECT);
    case "sixDirectionComparison":
      return client.sixDirectionComparison(PROJECT,input as unknown as Parameters<ToolClient["sixDirectionComparison"]>[1]);
    case "runComparison":
      return client.runComparison(fixture.run_project_id,String(input?.runId),
        (input?.opts as {xLanguage?:string}|null)??undefined);
    default:
      throw Error("unknown fixture client_method "+c.client_method);
  }
}

test("[REAL FastAPI responses] all 14 exported responses round-trip through real toolClient and exact request bodies",async()=>{
  assert.equal(fixture.cases.length,14);
  for(const c of fixture.cases){
    const client=toolClient(replayFetcher(c));
    if(c.status>=400){
      await assert.rejects(()=>invokeCase(client,c),(e:unknown)=>{
        assert.ok(e instanceof StudioHttpError,`${c.name} should throw StudioHttpError`);
        assert.equal((e as StudioHttpError).status,c.status);
        return true;
      });
      continue;
    }
    const out=await invokeCase(client,c);
    assert.ok(out&&typeof out==="object",c.name+" resolves to object");
    if(c.client_method.startsWith("sixDirection")){
      const o=out as Dict;
      assert.equal(o.training_authorized,false,`${c.name} training_authorized must be false`);
      assert.equal(o.runnable,false,`${c.name} runnable must be false`);
      if("authenticity_basis" in o)
        assert.equal(o.authenticity_basis,"DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED");
      if(c.client_method==="sixDirectionComparison"){
        // F1: actual never-trained comparison balance must be NOT_ASSESSED; planned schedule balance separate.
        assert.equal(o.training_balance_status,"NOT_ASSESSED",c.name+" actual training_balance_status NOT_ASSESSED");
        assert.equal((o.training_balance as Dict).state,"NOT_ASSESSED");
        assert.ok((o.status_flags as string[]).includes("ACTUAL_TRAINING_BALANCE_NOT_ASSESSED"));
        assert.equal(typeof o.planned_schedule_balance_status,"string",c.name+" separate planned_schedule_balance_status");
      }
    }
  }
  assert.equal(sixDirectionsForX("vi").length,6);
  assert.throws(()=>sixDirectionsForX("zh"));
  assert.throws(()=>sixDirectionsForX("my-toolong"));
});

test("[REAL FastAPI responses + tamper negatives] strict parsers reject forged authority, fake execution, missing gaps and second-X fabrication",()=>{
  const planOk=clone(byName("plan_complete_verified_tokens_blocked_execution").response);
  parseSixDirectionPlan(planOk,{projectId:PROJECT});

  const badAuth={...clone(planOk),training_authorized:true};
  assert.throws(()=>parseSixDirectionPlan(badAuth),/training_authorized|伪造/);

  const badExec=clone(planOk);
  (badExec.execution as Dict).state="READY";
  assert.throws(()=>parseSixDirectionPlan(badExec),/BLOCKED/);

  const missingSlot=clone(planOk);
  delete (missingSlot.coverage as Dict & {by_direction:Dict}).by_direction["en-my"];
  assert.throws(()=>parseSixDirectionPlan(missingSlot),/缺少契约方向槽位/);

  const gapless=clone(planOk);
  const gd=(gapless.coverage as Dict & {by_direction:Record<string,Dict>}).by_direction["en-my"]!;
  gd.available=false;gd.status="MISSING";gd.rows=0;gd.gap=null;
  assert.throws(()=>parseSixDirectionPlan(gapless),/gap reason/);

  const missingPlan=byName("plan_missing_en_my_gap_coverage").response;
  const fakeBalanced=clone(missingPlan);
  fakeBalanced.training_balance_status="BALANCED";
  (fakeBalanced.training_balance as Dict).state="BALANCED";
  assert.throws(()=>parseSixDirectionPlan(fakeBalanced),/BALANCED/);

  const admOk=byName("admission_committed_admitted_not_executable").response;
  parseSixDirectionAdmission(admOk,{projectId:PROJECT});
  const fakeDirAdm=clone(admOk);
  const fa=(fakeDirAdm.by_direction as Record<string,Dict>)["en-my"]!;
  fa.hmac_verified=false;
  assert.throws(()=>parseSixDirectionAdmission(fakeDirAdm),/admitted=true 必须同时具备/);

  const partialAdm=clone(admOk);
  (partialAdm.by_direction as Record<string,Dict>)["my-en"]!.admitted=false;
  (partialAdm.by_direction as Record<string,Dict>)["my-en"]!.reasons=["SYNTHETIC_TAMPER_REASON"];
  assert.throws(()=>parseSixDirectionAdmission(partialAdm),/整体 admitted 不得为 true/);

  const dryRunAdm=clone(byName("admission_unconfigured_fail_closed").response);
  dryRunAdm.admitted=true;dryRunAdm.decision="ADMITTED";dryRunAdm.fit_data_admitted=true;dryRunAdm.data_admission="ADMITTED";
  assert.throws(()=>parseSixDirectionAdmission(dryRunAdm),/自相矛盾|dry_run/);

  const cmpOk=clone(byName("compare_complete_synthetic_contract_only").response);
  parseSixDirectionComparison(cmpOk,{projectId:PROJECT});
  for(const patch of [
    {synthetic_contract_only:false},
    {real_training_evidence:true},
    {training_authorized:true},
    {execution_state:"RUNNING"},
    {adoption:"QUALIFIED"},
  ]){
    assert.throws(()=>parseSixDirectionComparison({...clone(cmpOk),...patch}));
  }
  const posWithReg=clone(cmpOk);
  posWithReg.regressed_directions=["en-my"];
  assert.throws(()=>parseSixDirectionComparison(posWithReg),/POSITIVE/);

  const covBad=clone(cmpOk);
  covBad.missing_directions=["en-my"];
  assert.throws(()=>parseSixDirectionComparison(covBad),/coverage_complete=true/);

  // F1 parser guards: planned balance never shown as actual BALANCED on never-trained comparison.
  assert.equal(typeof cmpOk.planned_schedule_balance_status,"string");
  assert.equal(cmpOk.training_balance_status,"NOT_ASSESSED");
  const plannedAsActual=clone(cmpOk);
  plannedAsActual.training_balance_status="BALANCED";
  plannedAsActual.training_balance={state:"BALANCED",basis:"PLANNED_DRAWABLE_SUPERVISED_TOKEN_SHARE"};
  assert.throws(()=>parseSixDirectionComparison(plannedAsActual),/BALANCED|计划调度/);
  const actualBasisOnSynthetic=clone(plannedAsActual);
  (actualBasisOnSynthetic.training_balance as Dict).basis="ACTUAL_RECEIPT_PER_DIRECTION_TOKENS_VS_PREDECLARED_PLAN";
  assert.throws(()=>parseSixDirectionComparison(actualBasisOnSynthetic),/BALANCED/);
  const mismatchTb=clone(cmpOk);
  (mismatchTb.training_balance as Dict).state="UNKNOWN_TOKENS";
  assert.throws(()=>parseSixDirectionComparison(mismatchTb),/一致/);

  // F4 UNKNOWN outcome with regressed=null on EVALUATED direction is honest and accepted by parser.
  const unkCmp=clone(cmpOk);
  const enZhEntry=(unkCmp.directions as Record<string,Dict>)["en-zh"]!;
  enZhEntry.outcome="UNKNOWN";enZhEntry.regressed=null;
  ((enZhEntry.comparisons as Record<string,Dict>).candidate_vs_specialist as Dict).regressed=null;
  assert.equal(parseSixDirectionComparison(unkCmp).directions["en-zh"]!.regressed,null);

  const secXBad=clone(cmpOk);
  (secXBad.second_x as Dict).status="SUPPORTED";(secXBad.second_x as Dict).extrapolated=true;
  assert.throws(()=>parseSixDirectionComparison(secXBad),/第二种 X/);

  const missCmp=byName("compare_missing_en_my_direction").response;
  const fakeMissingDelta=clone(missCmp);
  fakeMissingDelta.directions=(fakeMissingDelta.directions as Dict);
  (fakeMissingDelta.directions as Record<string,Dict>)["en-my"]!.delta_corpus_chrfpp_vs_specialist=3.5;
  assert.throws(()=>parseSixDirectionComparison(fakeMissingDelta),/delta 分数/);
  const fakeMissingReg=clone(missCmp);
  (fakeMissingReg.directions as Record<string,Dict>)["en-my"]!.regressed=false;
  assert.throws(()=>parseSixDirectionComparison(fakeMissingReg),/regressed 必须为 null/);

  // Legacy T05B comparison parser still demands zh-my/my-zh by default; scoped expects all six slots.
  const leg=clone(byName("t05b_run_comparison_legacy_default").response);
  const parsedLeg=parseRunComparison(leg);
  assert.ok(parsedLeg.directions["zh-my"]&&parsedLeg.directions["my-zh"]);
  const legNoSlot=clone(leg);
  delete (legNoSlot.directions as Dict)["zh-my"];
  assert.throws(()=>parseRunComparison(legNoSlot),/槽位/);

  const scoped=clone(byName("t05b_run_comparison_scoped_x_my_six_slots").response);
  const parsedScoped=parseRunComparison(scoped,{expectedDirections:sixDirectionsForX("my")});
  assert.equal(parsedScoped.evaluation_status,"PARTIAL");
  const scopedMissingSlot=clone(scoped);
  delete (scopedMissingSlot.directions as Dict)["en-my"];
  assert.throws(()=>parseRunComparison(scopedMissingSlot,{expectedDirections:sixDirectionsForX("my")}),/槽位/);
  const fakeScopedEval=clone(scoped);
  fakeScopedEval.evaluation_status="EVALUATED";
  assert.throws(()=>parseRunComparison(fakeScopedEval,{expectedDirections:sixDirectionsForX("my")}),/EVALUATED/);
});

function rowClasses(html:string,prefix:string):string[]{
  const out:string[]=[];
  const re=new RegExp(prefix+"([a-z]+-[a-z]+)","g");
  let m:RegExpExecArray|null;
  while((m=re.exec(html))!==null)if(!out.includes(m[1]!))out.push(m![1]!);
  return out;
}

test("[REAL FastAPI responses via transport replay] SixDirection controller flow, edit invalidation and six-direction rendering",async()=>{
  let currentCase:FixtureCase=byName("contract_my");
  const urls:string[]=[];
  const fetcher:typeof fetch=(async(input:RequestInfo|URL)=>{
    const url=String(input);urls.push(url);
    return new Response(JSON.stringify(currentCase.response),{status:currentCase.status,headers:{"content-type":"application/json"}});
  }) as typeof fetch;
  const tools=toolClient(fetcher);

  let s:SixDirectionState=sixDirectionInitialState(PROJECT);
  const dispatch=(a:SixDirectionAction)=>{s=sixDirectionReducer(s,a);};
  const controller=createSixDirectionController({project:PROJECT,tools,getState:()=>s,dispatch});
  const viewHtml=():string=>renderToStaticMarkup(<SixDirectionView state={s} actions={controller}/>);
  const viewTree=():unknown=>SixDirectionView({state:s,actions:controller});

  assert.equal(sixDirectionSubmitGate(s).ok,false);
  assert.equal(byAria(viewTree(),SIX_DIRECTION_BUTTONS.plan).props.disabled,true);
  assert.equal(byAria(viewTree(),SIX_DIRECTION_BUTTONS.admission).props.disabled,true);

  currentCase=byName("contract_my");
  assert.equal(await controller.resolveContract(),true);
  assert.equal(freshSixDirectionContract(s),true);
  assert.equal(s.contract!.contract_digest,fixture.contract_my.contract_digest);
  assert.equal(s.subsetDirections.length,6);

  controller.editField("dataRef","<DATA_REF_PLACEHOLDER>");
  assert.equal(freshSixDirectionContract(s),true,"data_ref edit must not invalidate direction-set contract");

  currentCase=byName("plan_complete_verified_tokens_blocked_execution");
  assert.equal(await controller.plan(),true);
  assert.ok(s.plan);
  assert.equal(s.plan!.coverage.missing_fit_directions.length,0);
  assert.equal(s.plan!.token_accounting.tokens_verified,true);
  assert.equal(s.plan!.admission.data_admission,"UNKNOWN","dry-run admission in plan stays UNKNOWN");
  assert.equal(s.plan!.admission.would_admit,true);
  assert.equal(s.plan!.execution.state,"BLOCKED");
  const planHtml=viewHtml();
  assert.match(htmlText(planHtml),/planned_balance=\s*[^\s]+/);
  assert.ok(planHtml.includes('data-testid="six-direction-execution-blocked"'));
  assert.ok(planHtml.includes("SCOPED_GPU_EXECUTION_DISABLED"));
  assert.ok(planHtml.includes("LEGACY_DF13_RUNNER_TWO_DIRECTION_ONLY"));
  assert.deepEqual(rowClasses(planHtml,"six-direction-row-"),[], "no comparison rows before comparison");
  for(const d of s.contract!.directions)assert.ok(planHtml.includes(d),"plan HTML includes direction "+d);
  // No enabled fake training launch button.
  for(const el of collect(viewTree())){
    const lbl=String(el.props["aria-label"]??"");
    assert.ok(!/启动训练|立即训练|执行GPU/.test(lbl),`no fake launch button: ${lbl}`);
  }

  // Weight edit invalidates plan (clears stale plan) but preserves weights input and fresh contract.
  const savedWeights=s.weightsText;
  controller.editField("weightsText",JSON.stringify({...s.plan!.weights.declared,"zh-my":2}));
  assert.equal(s.plan,null);
  assert.equal(s.comparison,null);
  assert.ok(s.weightsText.includes("\"zh-my\":2"));
  assert.equal(freshSixDirectionContract(s),true);
  controller.editField("weightsText",savedWeights);

  currentCase=byName("admission_committed_admitted_not_executable");
  assert.equal(await controller.verifyAdmission(true),true);
  assert.equal(s.admission!.admitted,true);
  assert.equal(s.admission!.training_authorized,false);
  const admHtml=viewHtml();
  assert.ok(admHtml.includes('data-testid="six-direction-admission-table"'));
  assert.ok(htmlText(admHtml).includes("admitted=true"));

  // Complete six-direction comparison rendering: all six rows, migration, semantic, unmeasured, synthetic banner.
  currentCase=byName("compare_complete_synthetic_contract_only");
  assert.equal(await controller.compare(),true);
  const cmpHtml=viewHtml();
  const dirs6=[...s.contract!.directions];
  assert.deepEqual(rowClasses(cmpHtml,"six-direction-row-"),dirs6,"all six contract directions rendered in order");
  assert.ok(cmpHtml.includes("SYNTHETIC_CONTRACT_ONLY"));
  assert.ok(cmpHtml.includes("migration-zh-x")&&cmpHtml.includes("migration-en-x")&&cmpHtml.includes("migration-zh-en"));
  assert.ok(cmpHtml.includes("SECOND_X_QUALITY_TRANSFER"));
  assert.ok(cmpHtml.includes("second_x.status=NOT_TESTED"));
  assert.match(htmlText(cmpHtml),/actual_training_balance=\s*NOT_ASSESSED/);
  assert.match(htmlText(cmpHtml),/planned_schedule_balance=\s*[^\s]+/);
  assert.ok(htmlText(cmpHtml).includes("ACTUAL_TRAINING_BALANCE_NOT_ASSESSED"));
  assert.ok(!htmlText(cmpHtml).includes("actual_training_balance=BALANCED"));
  for(const d of dirs6){
    const rt=extractRowText(cmpHtml,d);
    assert.ok(rt.includes("EVALUATED"),d+" EVALUATED in row: "+rt);
    assert.ok(rt.includes("REVIEWED")||rt.includes("PENDING_REVIEW"),d+" semantic status shown: "+rt);
  }

  // Missing-direction comparison: en-my row MISSING with unknown regression and '—' deltas; other five EVALUATED.
  controller.editField("dataRef","<DATA_REF_MISS_PLACEHOLDER>");
  currentCase=byName("compare_missing_en_my_direction");
  assert.equal(await controller.compare(),true);
  assert.equal(s.comparison!.coverage_complete,false);
  assert.ok(s.comparison!.missing_directions.includes("en-my"));
  const missHtml=viewHtml();
  assert.deepEqual(rowClasses(missHtml,"six-direction-row-"),dirs6,"missing direction still rendered as a row slot");
  const enMyText=extractRowText(missHtml,"en-my");
  assert.ok(enMyText.includes("MISSING"),enMyText);
  assert.ok(enMyText.includes("未知"),"missing direction regression must display unknown (未知), got: "+enMyText);
  assert.ok(!enMyText.includes("未回退"),"missing direction must never display 未回退: "+enMyText);
  const zhMyText=extractRowText(missHtml,"zh-my");
  assert.ok(zhMyText.includes("EVALUATED")&&zhMyText.includes("未回退"),zhMyText);
  assert.ok(htmlText(missHtml).includes("MISSING_DIRECTION"),"MISSING_DIRECTION status flag rendered for missing coverage");

  // One-direction regression: en-my regressed while other five not regressed, MIXED quality, never POSITIVE.
  controller.editField("dataRef","<DATA_REF_REG_PLACEHOLDER>");
  currentCase=byName("compare_one_direction_regression");
  assert.equal(await controller.compare(),true);
  assert.deepEqual(s.comparison!.regressed_directions,["en-my"]);
  assert.equal(s.comparison!.quality_status,"MIXED");
  const regHtml=viewHtml();
  assert.ok(htmlText(regHtml).includes("quality_status=MIXED"));
  assert.ok(htmlText(regHtml).includes("DIRECTION_REGRESSION"));
  const enMyRegRow=extractRowText(regHtml,"en-my");
  assert.ok(enMyRegRow.includes("回退")&&!enMyRegRow.includes("未回退"),enMyRegRow);
  const zhMyRegRow=extractRowText(regHtml,"zh-my");
  assert.ok(zhMyRegRow.includes("未回退"),zhMyRegRow);
  assert.ok(extractRowText(regHtml,"zh-en").includes("未回退"));

  // X=vi selection changes contract requirement and marks prior contract stale until re-resolved.
  controller.editField("xLanguage","vi");
  assert.equal(s.contract,null);
  assert.equal(s.comparison,null);
  currentCase=byName("contract_vi_second_x_selection_only");
  assert.equal(await controller.resolveContract(),true);
  assert.equal(s.contract!.x_language,"vi");
  assert.deepEqual(s.contract!.directions,sixDirectionsForX("vi"));
  const viWeights=(JSON.parse(s.weightsText) as Dict);
  assert.deepEqual(Object.keys(viWeights).sort(),[...sixDirectionsForX("vi")].sort());

  // Stale in-flight plan response after a newer input edit is dropped (MOCKED RESPONSE deferred transport).
  let resolveSlow:((v:unknown)=>void)|null=null;
  const slowFetcher:typeof fetch=(async()=>new Promise<Response>(res=>{
    resolveSlow=(v:unknown)=>res(new Response(JSON.stringify(v),{status:200,headers:{"content-type":"application/json"}}));
  })) as typeof fetch;
  const slowTools={...toolClient(fetcher),sixDirectionPlan:toolClient(slowFetcher).sixDirectionPlan};
  let s2:SixDirectionState=sixDirectionInitialState(PROJECT);
  s2={...s2,xLanguage:"vi",contract:null};
  const d2=(a:SixDirectionAction)=>{s2=sixDirectionReducer(s2,a);};
  // Set up vi contract directly from real response to isolate stale-plan test.
  s2=sixDirectionReducer(s2,{type:"contract/success",contract:s.contract!,epoch:s2.epoch});
  const c2=createSixDirectionController({project:PROJECT,tools:slowTools,getState:()=>s2,dispatch:d2});
  const pSlow=c2.plan();
  assert.ok(resolveSlow!==null,"slow transport must have received the plan request");
  // Edit while in-flight bumps epoch; slow response must be ignored when it arrives.
  c2.editField("dataRef","/other-bundle");
  resolveSlow!(byName("plan_complete_verified_tokens_blocked_execution").response);
  await pSlow;
  assert.equal(s2.plan,null,"stale in-flight plan response after edit must be dropped");
});

test("[REAL FastAPI responses] RunWorkbench parameterized direction-set selection keeps legacy default unchanged and renders six slots",async()=>{
  const cLeg=byName("t05b_run_comparison_legacy_default");
  const cSc=byName("t05b_run_comparison_scoped_x_my_six_slots");
  const seenUrls:string[]=[];
  const fetcher:typeof fetch=(async(input:RequestInfo|URL)=>{
    const url=String(input);seenUrls.push(url);
    const chosen=url.includes("x_language=my")?cSc:cLeg;
    return new Response(JSON.stringify(chosen.response),{status:chosen.status,headers:{"content-type":"application/json"}});
  }) as typeof fetch;
  const tc=toolClient(fetcher);
  const wbTools={runComparison:tc.runComparison} as unknown as RunWorkbenchTools;
  const runId=String(cLeg.input?.runId);

  const runProj=fixture.run_project_id;
  let s=runWorkbenchInitialState(runProj);
  const dispatch=(a:Parameters<typeof runWorkbenchReducer>[1])=>{s=runWorkbenchReducer(s,a);};
  s=runWorkbenchReducer(s,{type:"run/select",runId});
  const ctrl=createRunWorkbenchController({project:runProj,tools:wbTools,getState:()=>s,dispatch});
  const html=():string=>renderToStaticMarkup(<RunWorkbenchView state={s} actions={ctrl}/>);

  await ctrl.openComparison();
  assert.equal(s.error,null,"legacy openComparison must not error: "+String(s.error));
  assert.ok(s.comparison,"legacy comparison loaded");
  assert.equal(s.comparison!.direction_contract_digest??null,null);
  assert.deepEqual(rowClasses(html(),"run-direction-row-"),["zh-my","my-zh"]);
  assert.ok(html().includes("4. 三项独立状态与双向比较（zh-my / my-zh）"));
  assert.equal(seenUrls[0].includes("x_language="),false,"legacy comparison URL has no x_language query");

  // Switch to explicit zh/en/X contract -> stale legacy comparison cleared until reloaded.
  dispatch({type:"comparisonScope/change",scope:"contract",xLanguage:"my"});
  assert.equal(s.comparison,null);
  await ctrl.openComparison();
  assert.equal(s.error,null,"scoped openComparison must not error: "+String(s.error));
  assert.ok(seenUrls[seenUrls.length-1]!.includes("x_language=my"));
  const scopedHtml=html();
  const rDirs=rowClasses(scopedHtml,"run-direction-row-");
  assert.equal(rDirs.length,6,"six direction rows rendered from parameterized RunWorkbench comparison");
  assert.deepEqual(rDirs,listSixDirsForMy(s.comparison!.directions));
  assert.ok(scopedHtml.includes('data-testid="comparison-direction-contract-digest"'));
  assert.ok(htmlText(scopedHtml).includes("未覆盖方向"));
  assert.ok(htmlText(scopedHtml).includes("PARTIAL"));
});

function listSixDirsForMy(dirs:Record<string,unknown>):string[]{
  return sixDirectionsForX("my").filter(d=>d in dirs);
}

test("[MOCKED RESPONSE transport] cross-contract response digest mismatch rejected by real toolClient parsers",async()=>{
  // Replay complete plan (my contract digest) while caller selected vi contract -> must reject.
  const cPlan=byName("plan_complete_verified_tokens_blocked_execution");
  const client=toolClient(async()=>Response.json(cPlan.response,{status:200}));
  const cmVi=parseDirectionContractManifest(byName("contract_vi_second_x_selection_only").response.contract);
  await assert.rejects(()=>client.sixDirectionPlan(PROJECT,{
    direction_contract:cmVi,data_ref:"<DATA_REF_PLACEHOLDER>",
  }),/direction_contract_digest/);

  // Foreign project_id in response rejected.
  await assert.rejects(()=>client.sixDirectionPlan("other-project",{
    direction_contract:fixture.contract_my,data_ref:"<DATA_REF_PLACEHOLDER>",
  }),/跨项目/);
});

test("[SSR mount check] ToolWorkspace mounts SixDirectionPanel on runs and evaluation pages only",()=>{
  const prevSs=(globalThis as Record<string,unknown>).sessionStorage;
  (globalThis as Record<string,unknown>).sessionStorage={getItem:()=>null,setItem:()=>{}};
  try{
    const client=toolClient(async()=>Response.json({}));
    const factory={} as Parameters<typeof ToolWorkspace>[0]["factory"];
    const runsHtml=renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="runs" client={client} factory={factory}/>);
    const evalHtml=renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="evaluation" client={client} factory={factory}/>);
    const modelsHtml=renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="models" client={client} factory={factory}/>);
    assert.ok(runsHtml.includes('data-testid="six-direction-panel"'));
    assert.ok(runsHtml.includes('data-testid="run-workbench"'));
    assert.ok(evalHtml.includes('data-testid="six-direction-panel"'));
    assert.ok(!modelsHtml.includes('data-testid="six-direction-panel"'));

    const coldPanel=renderToStaticMarkup(<SixDirectionPanel project={PROJECT} tools={client}/>);
    assert.ok(coldPanel.includes('data-testid="six-direction-panel"'));
    assert.ok(coldPanel.includes("预登记方向权重 JSON"));
  }finally{
    if(prevSs===undefined)delete (globalThis as Record<string,unknown>).sessionStorage;
    else (globalThis as Record<string,unknown>).sessionStorage=prevSs;
  }
});
