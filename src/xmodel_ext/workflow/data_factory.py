"""Bounded DF11 native candidate integration preflight, not an application API.

Reuses the existing graph, store, teacher batch and registry. The caller is a
trusted internal fixture/service; no new external execution authority.
"""
from dataclasses import asdict
from math import isfinite
from ..contracts import canonical,loads,digest,require,RecipeDefinition
from ..contracts.data_factory import TypedDatasetRef,DataFactoryConfig
from ..data.generation.typed_methods import compile_plan,execute_plan,METHOD_POOL
from ..data.typed_quality import screen
from ..data.composition import compose
from ..teacher.batch import BatchLimits
from .engine import Value,StageResult,run_graph

CAPS=("data.factory_generate","data.factory_screen","data.factory_compose","data.factory_publish")
ROOT_CAP="data.factory_generate_root"
VERSION="factory-v4"

class _PreflightPaused(Exception):
    pass

class _FactoryStageFailed(ValueError):
    def __init__(self,stage_id,evidence):
        super().__init__("factory stage failed: "+stage_id)
        self.stage_id=stage_id
        self.evidence=evidence

def factory_recipe(*,seeded=True):
    stages=[]
    prev="input.source"
    caps=CAPS if seeded else (ROOT_CAP,*CAPS[1:])
    for name,cap in zip(("generate","screen","compose","publish"),caps):
        inputs={"config":"input.config"}
        if cap!=ROOT_CAP:inputs["source"]=prev
        stages.append({"id":name,"capability":cap,"tool_group":"DATA","inputs":inputs,"outputs":{"candidate":"TypedDatasetRef"}})
        prev="stage."+name+".candidate"
    return RecipeDefinition.from_json(canonical({
        "schema_version":1,"recipe_id":"typed-data-factory","revision":"0.1.0",
        "title":"Typed candidate data factory","objective":"domain_specialization","method_refs":[],
        "inputs":{**({"source":{"type":"TypedDatasetRef","role":"FIT","view":"TYPED_FIT_CANDIDATE"}} if seeded else {}),"config":{"type":"DataFactoryConfig"}},
        "parameters":{},"stages":stages,
        "execution":{"gpu_policy":"serial_resource_admission","acquisition_policy":"NEVER",
                     "on_error":"stop_affected_dependents","approval":"explicit_run","resume":"verified_stage_or_native_checkpoint"}
    }).decode())

def ref_for(project,registry,vid):
    asset=registry.load_typed(project,vid)
    require(asset.role=="FIT","FIT candidate required")
    return TypedDatasetRef(project,asset.namespace,vid,asset.identity)

def bind_factory(registry,executor,teacher,config,run_id,*,provider_for,authorize,token_bound,check=None,retry_ids=()):
    """Fixed handler binding with exact input records, no untrusted payloads."""
    require(isinstance(config,DataFactoryConfig) and teacher.subject==config.teacher_subject,"teacher config mismatch")
    settings=loads(config.settings_json)
    project=config.project
    def load(values):
        require(values["config"].record==config,"factory config drift")
        ref=values["source"].record
        require(isinstance(ref,TypedDatasetRef) and ref.project==project and ref.namespace==config.namespace,"factory source scope mismatch")
        asset=registry.load_typed(project,ref.version_id)
        require(asset.identity==ref.asset_id and asset.role=="FIT" and asset.namespace==ref.namespace,"source asset drift")
        return ref,asset
    def result(ref,report):
        return StageResult({"candidate":Value(ref)},report)
    def save(asset,parents,name,report,kind):
        m=registry.publish_typed(project,asset,name=name,parents=parents,
             provenance={"kind":kind,"operation":name,"receipt_digests":[digest(report)]})
        return ref_for(project,registry,m["version_id"])
    def generate(sid,values,params):
        require(values["config"].record==config,"factory config drift")
        src,asset=load(values) if "source" in values else (None,None)
        require(settings["method"] in METHOD_POOL and METHOD_POOL[settings["method"]][1]==(asset is not None),"factory seed requirement mismatch")
        plan=compile_factory_generation(config,teacher,asset)
        candidate,report=execute_plan(plan,executor,run_id+":"+sid,BatchLimits(**settings["limits"]),
             provider_for=provider_for,authorize=authorize,token_bound=token_bound,retry_ids=retry_ids)
        complete=candidate is not None and report["complete"]==report["planned"]
        ref=None
        if candidate is not None:
            ref=save(candidate,[src.version_id] if src else [],"generated" if complete else "generated-partial",
                     report,"DERIVED" if src else "IMPORT")
        evidence={**report,"candidate":asdict(ref) if ref else None}
        if not complete:
            retryable={"FAILED","BLOCKED","LENGTH","CANCELLED","UNKNOWN","NOT_SENT"}
            selected=tuple(x["request_id"] for x in report["outcomes"] if x["state"] in retryable)
            raise _FactoryStageFailed("generate",{**evidence,"retry_request_ids":selected})
        try:
            if check is not None:check()
        except Exception as exc:
            raise _FactoryStageFailed("generate",evidence) from exc
        return result(ref,report)
    def quality(sid,values,params):
        src,asset=load(values)
        candidate,report=screen(asset,near_threshold=settings["near_threshold"],check_language=settings["check_language"])
        require(report["asset_id"]==asset.identity and report["rows"]==len(asset.rows) and
                report["report_id"]==digest({k:v for k,v in report.items() if k not in {"report_id","candidate_id"}}) and
                report["candidate_id"]==(candidate.identity if candidate else None),
                "quality report binding mismatch")
        require(candidate is not None,"no quality candidate")
        return result(save(candidate,[src.version_id],"screened",report,"DERIVED"),report)
    def mixture(sid,values,params):
        src,asset=load(values)
        candidate,baseline,report=compose([asset],row_budget=settings["row_budget"],seed=settings["seed"],
            weights=settings["weights"],near_threshold=settings["near_threshold"],check_language=settings["check_language"])
        require(report["pool_id"]==asset.identity and report["report_id"]==digest({k:v for k,v in report.items() if k!="report_id"}) and
                report["candidate_id"]==(candidate.identity if candidate else None) and
                report["baseline_id"]==(baseline.identity if baseline else None),"composition report binding mismatch")
        require(candidate is not None and baseline is not None,"no composition candidate")
        matched=save(baseline,[src.version_id],"matched-control",report,"COMPOSE")
        report={**report,"baseline_version":matched.version_id}
        return result(save(candidate,[src.version_id],"composed",report,"COMPOSE"),report)
    def publish(sid,values,params):
        src,asset=load(values)
        # Identity-preserving final registry publication with same exact parents.
        prior=registry.get_typed(project,src.version_id,limit=0)
        report={"asset_id":asset.identity,"source_version":src.version_id,"scope":"FINAL_CANDIDATE","training_authorized":False}
        final=save(asset,prior["parent_versions"],"published",report,"COMPOSE")
        experience=registry.record_data_experience(project,method=settings["method"],outcome="SCOPED_SUCCESS",
            condition="candidate factory preflight",lesson="typed generated, screened and composed candidate; not semantic qualification",
            evidence_digest=digest(report),versions=[final.version_id])
        return result(final,{**report,"experience_id":experience["experience_id"]})
    return {**dict(zip(CAPS,(generate,quality,mixture,publish))),ROOT_CAP:generate}

def compile_factory_generation(config,teacher,asset):
    require(isinstance(config,DataFactoryConfig) and teacher.subject==config.teacher_subject,"teacher config mismatch")
    settings=loads(config.settings_json)
    limits=BatchLimits(**settings["limits"])
    require(type(settings["row_budget"]) is int and 1<=settings["row_budget"]<=settings["count"],
            "composition budget exceeds generated count")
    require(type(settings["seed"]) is int and type(settings["check_language"]) is bool,"invalid composition controls")
    threshold=settings["near_threshold"]
    require(type(threshold) in (int,float) and isfinite(threshold) and .7<=threshold<=1,"invalid quality threshold")
    weights=settings["weights"]
    if weights is not None:
        require(settings["kind"]=="translation" and type(weights) is dict and set(weights)=={settings["direction"]} and
                all(type(v) in (int,float) and isfinite(v) and v>0 for v in weights.values()),
                "weights must match generated translation direction; use default weights for other kinds")
    require(type(settings["count"]) is int and limits.attempts>=settings["count"],
            "attempt budget below planned generation count")
    require(type(settings["max_new_tokens"]) is int and
            settings["count"]*(limits.input_tokens+settings["max_new_tokens"])<=limits.total_reserved_tokens,
            "reservation budget below planned generation")
    keys=("method","kind","brief","count","seed_ids","direction","include_seed_labels","max_new_tokens")
    plan=compile_plan(config.project,config.namespace,teacher,parent=asset,**{k:settings[k] for k in keys})
    require(len(plan.requests)<=limits.rows and len(plan.requests)<=limits.requests,
            "planned generation exceeds workload")
    require(all(len(r.generation.prompt.encode("utf-8"))<=limits.input_bytes and
                r.generation.max_new_tokens<=limits.output_tokens for r in plan.requests),"planned per-call bounds exceeded")
    return plan

def build_factory_plan(source,config):
    settings=loads(config.settings_json)
    require(settings["method"] in METHOD_POOL,"unsupported factory method")
    seeded=METHOD_POOL[settings["method"]][1]
    require(seeded==(source is not None),"factory seed requirement mismatch")
    recipe=factory_recipe(seeded=seeded)
    records={"config":config}
    if seeded:records["source"]=source
    caps=CAPS if seeded else (ROOT_CAP,*CAPS[1:])
    plan=recipe.build_plan(config.project,config.namespace,records,{cap:VERSION for cap in caps},{})
    return recipe,records,plan

def preflight_run(store,registry,executor,teacher,source,config,request_key,*,provider_for,authorize,token_bound,pause_after=None,expected_plan_id=None,retry=False,on_start=None):
    """Internal fixture entry; actual StateStore receipts and replay, no API."""
    recipe,records,plan=build_factory_plan(source,config)
    require(expected_plan_id is None or plan.identity==expected_plan_id,"factory plan changed")
    require(teacher.subject==config.teacher_subject,"teacher config mismatch")
    store.save_plan(plan,executable=True)
    row=store.start(plan.identity,request_key);rid=row["id"]
    if on_start is not None:on_start(row)
    def verified(r):
        for s in r["stages"]:
            for raw in s["receipt"]["outputs"].values():
                ref=TypedDatasetRef(**raw)
                if ref_for(config.project,registry,ref.version_id)!=ref:return False
            if s["stage_id"]=="compose":
                evidence=s["receipt"]["evidence"]
                baseline=ref_for(config.project,registry,evidence["baseline_version"])
                if baseline.asset_id!=evidence["baseline_id"]:return False
        for event in r["events"]:
            if event["kind"]=="STAGE_FAILED" and event["detail"]["evidence"].get("candidate"):
                raw=event["detail"]["evidence"]["candidate"]
                if ref_for(config.project,registry,raw["version_id"])!=TypedDatasetRef(**raw):return False
        return True
    limits=BatchLimits(**loads(config.settings_json)["limits"])
    retry_ids=()
    if row["state"] in {"FAILED","CANCELLED"}:
        require(retry is True,"explicit retry required for failed or cancelled factory run")
        current=store.run(rid)
        failed=next((e for e in reversed(current["events"]) if e["kind"]=="STAGE_FAILED"),None)
        if failed is not None:
            evidence=failed["detail"]["evidence"]
            retry_ids=tuple(evidence.get("retry_request_ids",()))
            outcomes=evidence.get("outcomes",[])
            if outcomes:
                attempts=evidence.get("attempts",[])
                required=len(retry_ids)+sum(x["state"] in {"NOT_RUN","BLOCKED_CURRENT_ELIGIBILITY"} for x in outcomes)
                reason=None
                if evidence.get("stopped"):
                    reason="teacher batch is stopped; create a new explicit bounded run instead of retrying"
                elif len(attempts)+required>limits.attempts:
                    reason="explicit retry budget insufficient before dispatch; create a new explicit bounded run"
                elif any(max((a["n"] for a in attempts if a["request_id"]==request_id),default=0)>=limits.attempts_per_request
                         for request_id in retry_ids):
                    reason="explicit per-request retry budget exhausted; create a new explicit bounded run"
                if reason:
                    registry.record_data_experience(config.project,method=loads(config.settings_json)["method"],
                        outcome="BLOCKED",condition="explicit retry rejected before dispatch",lesson=reason,
                        evidence_digest=digest({"run":current,"reason":reason,"required_attempts":required}),versions=[])
                    error=ValueError(reason);error.factory_run_id=rid;raise error
        store.retry(rid,verify_checkpoint=verified)
    else:
        require(retry is False,"retry requires a failed or cancelled factory run")
    if row["state"]=="COMPLETE":
        complete=store.run(rid)
        last=next(s for s in complete["stages"] if s["stage_id"]=="publish")
        ref=TypedDatasetRef(**last["receipt"]["outputs"]["candidate"])
        require(verified(complete) and ref_for(config.project,registry,ref.version_id)==ref,"completed output drift")
        return complete,ref
    if row["state"] in {"PAUSED","INTERRUPTED"}:
        # Verify every previously committed output before re-queue; handlers
        # replay exact immutable stages and teacher same-run cache.
        store.resume(rid,verify_checkpoint=verified)
    owner="factory-preflight";lease=min(3600,max(120,limits.wall_seconds+60))
    generation=store.claim(rid,owner,ttl=lease)
    def check():
        store.heartbeat(rid,owner,generation,ttl=lease)
        require(not store.cancelled(rid,owner,generation),"factory cancelled")
    handlers=bind_factory(registry,executor,teacher,config,rid,provider_for=provider_for,authorize=authorize,
                          token_bound=token_bound,check=check,retry_ids=retry_ids)
    active={"stage":"dispatch"}
    def tracked(handler):
        def invoke(sid,values,params):
            active["stage"]=sid
            return handler(sid,values,params)
        return invoke
    handlers={cap:tracked(handler) for cap,handler in handlers.items()}
    def persist(sid,inputs,version,upstream,identities,result):
        outputs={k:asdict(v.record) for k,v in result.outputs.items()}
        rec={"input_digest":inputs,"adapter_version":version,"upstream":list(upstream),
             "identities":identities,"outputs":outputs,"evidence":result.evidence}
        def verify(r):
            return all(ref_for(config.project,registry,x["version_id"])==TypedDatasetRef(**x) for x in r["outputs"].values())
        store.stage(rid,owner,generation,sid,rec,verify_artifact=verify)
        if pause_after==sid:
            store.finish(rid,owner,generation,"PAUSED","preflight pause")
            raise _PreflightPaused("preflight pause")
        return digest(rec)
    try:
        result=run_graph(recipe,plan,{k:Value(v) for k,v in records.items()},handlers,check=check,persist=persist)
        store.finish(rid,owner,generation,"COMPLETE",legacy_fixture=True)
        return store.run(rid),result["publish"]["candidate"].record
    except _PreflightPaused:
        return store.run(rid),None
    except Exception as exc:
        # Preserve actual failure and avoid replacing it with a stale-lease
        # error if the supervisor must reconcile the worker.
        from .state import StateConflict
        try:
            evidence=exc.evidence if isinstance(exc,_FactoryStageFailed) else {"error_type":type(exc).__name__}
            store.record_failure(rid,owner,generation,active["stage"],evidence)
            state="CANCELLED" if store.cancelled(rid,owner,generation) else "FAILED"
            detail="factory stage "+active["stage"]+" failed: "+type(exc).__name__
            store.finish(rid,owner,generation,state,detail)
            candidate=evidence.get("candidate")
            blocked=state=="CANCELLED" or any(x["state"].startswith("BLOCKED") for x in evidence.get("outcomes",[]))
            registry.record_data_experience(config.project,method=loads(config.settings_json)["method"],
                outcome="BLOCKED" if blocked else "NEGATIVE",
                condition="factory stage failed or cancelled",lesson="preserve completed receipts; retry only with explicit approval",
                evidence_digest=digest(store.run(rid)),versions=[candidate["version_id"]] if candidate else [])
        except StateConflict:
            pass
        exc.factory_run_id=rid
        raise


# ---------------------------------------------------------------------------
# R6 03D internal generation studio bridge (dataset Chat draft -> GenerationTemplate
# -> candidate version). Kept separate from the DF11 preflight contract above; no
# new API authority is granted and paid remote calls are never implied.
# ---------------------------------------------------------------------------

from ..data.generation.studio import (  # noqa: E402
    GenerationStudio,
    GenerationTemplate,
    OfflineTeacherAdapter,
    build_generation_template,
    deepseek_teacher_config,
    offline_teacher_config,
    render_batch_prompt,
    data_factory_config_value_contract,
    teacher_spec_for,
)

STUDIO_VERSION="generation-studio-bridge-v1"


def generation_template_from_draft(draft, **kwargs):
    """Compile a dataset Chat draft (01D ChatStore draft or proposal) to GenerationTemplate."""
    return build_generation_template(draft, **kwargs)


def draft_from_factory_config(config):
    """Project a DF11 DataFactoryConfig into a plain non-Chat generation proposal.

    Preserves ``count`` (no silent clamp), ``namespace`` and ``teacher_subject``. Out-of-range
    counts fail loudly in ``build_generation_template`` instead of truncating 120 -> 80.
    Does not fabricate a CONFIRMED ChatStore row.
    """
    require(isinstance(config,DataFactoryConfig),"DataFactoryConfig required")
    s=loads(config.settings_json)
    require(type(s) is dict and isinstance(s.get("kind"),str) and isinstance(s.get("brief"),str),"invalid factory settings")
    kind=s["kind"]
    direction=s.get("direction") if kind=="translation" else None
    count=s.get("count")
    require(type(count) is int and count>=1,"factory count must be positive")
    teacher=deepseek_teacher_config(model="deepseek-flash",max_new_tokens=s.get("max_new_tokens",1024),
                                    teacher_subject=config.teacher_subject)
    teacher["bound"]=False
    return {
        "project_id":config.project,
        "template_id":f"factoryGen{kind[:1].upper()}{kind[1:]}",
        "title":f"{s.get('method','factory')} {kind} 生成模板"[:200],
        "kind":kind,
        "namespace":config.namespace,
        "brief":s["brief"],
        "direction":direction,
        "count":count,
        "scenarios":[{"id":"factoryDemand","description":s["brief"],"direction":direction,"count":count}],
        "batching":{"batch_size":min(4,count),"max_new_tokens":s.get("max_new_tokens",1024)},
        "review":{"near_threshold":s.get("near_threshold",.85),"check_language":s.get("check_language",True)},
        "pilot":{"enabled":True,"count":min(2,count),"batch_size":min(2,count)},
        "teacher":teacher,
        "teacher_subject":config.teacher_subject,
        "metadata":{"factory_settings_digest":digest(s),"teacher_subject":config.teacher_subject},
    }


def execute_generation_template(studio, template, run_key, *, provider=None, registry=None, **kwargs):
    """Run a GenerationTemplate on a GenerationStudio and verify any published TypedDatasetRef."""
    require(isinstance(studio,GenerationStudio),"GenerationStudio required")
    result=studio.run(template,run_key,provider=provider,registry=registry,**kwargs)
    reg=registry if registry is not None else studio.registry
    if result.get("typed_ref") is not None and reg is not None:
        ref=TypedDatasetRef(**result["typed_ref"])
        require(ref_for(ref.project,reg,ref.version_id)==ref,"published studio candidate ref drift")
    return result
