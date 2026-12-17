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
VERSION="factory-preflight-v3"

class _PreflightPaused(Exception):
    pass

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

def bind_factory(registry,executor,teacher,config,run_id,*,provider_for,authorize,token_bound):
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
             provider_for=provider_for,authorize=authorize,token_bound=token_bound)
        require(candidate is not None and report["complete"]==report["planned"],"incomplete generation; no dependent publication")
        return result(save(candidate,[src.version_id] if src else [],"generated",report,"DERIVED" if src else "IMPORT"),report)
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

def preflight_run(store,registry,executor,teacher,source,config,request_key,*,provider_for,authorize,token_bound,pause_after=None,expected_plan_id=None):
    """Internal fixture entry; actual StateStore receipts and replay, no API."""
    recipe,records,plan=build_factory_plan(source,config)
    require(expected_plan_id is None or plan.identity==expected_plan_id,"factory plan changed")
    require(teacher.subject==config.teacher_subject,"teacher config mismatch")
    store.save_plan(plan,executable=True)
    row=store.start(plan.identity,request_key);rid=row["id"]
    if row["state"]=="COMPLETE":
        complete=store.run(rid)
        last=next(s for s in complete["stages"] if s["stage_id"]=="publish")
        ref=TypedDatasetRef(**last["receipt"]["outputs"]["candidate"])
        require(ref_for(config.project,registry,ref.version_id)==ref,"completed output drift")
        return complete,ref
    if row["state"]=="PAUSED":
        # Verify every previously committed output before re-queue; handlers
        # replay exact immutable stages and teacher same-run cache.
        def verified(r):
            for s in r["stages"]:
                for raw in s["receipt"]["outputs"].values():
                    ref=TypedDatasetRef(**raw)
                    if ref_for(config.project,registry,ref.version_id)!=ref:return False
            return True
        store.resume(rid,verify_checkpoint=verified)
    handlers=bind_factory(registry,executor,teacher,config,rid,provider_for=provider_for,authorize=authorize,token_bound=token_bound)
    owner="factory-preflight";generation=store.claim(rid,owner,ttl=min(3600,max(120,BatchLimits(**loads(config.settings_json)["limits"]).wall_seconds+60)))
    def check():require(not store.cancelled(rid,owner,generation),"factory cancelled")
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
        store.finish(rid,owner,generation,"COMPLETE")
        return store.run(rid),result["publish"]["candidate"].record
    except _PreflightPaused:
        return store.run(rid),None
    except Exception:
        # Preserve actual failure and avoid replacing it with a stale-lease
        # error if the supervisor must reconcile the worker.
        from .state import StateConflict
        try:
            state="CANCELLED" if store.cancelled(rid,owner,generation) else "FAILED"
            store.finish(rid,owner,generation,state,"factory stage failed")
            registry.record_data_experience(config.project,method=loads(config.settings_json)["method"],
                outcome="NEGATIVE" if state=="FAILED" else "BLOCKED",
                condition="factory stage failed or cancelled",lesson="preserve completed receipts; do not promote partial output",
                evidence_digest=digest(store.run(rid)),versions=[])
        except StateConflict:
            pass
        raise
