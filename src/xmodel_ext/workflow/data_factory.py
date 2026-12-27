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


# ---------------------------------------------------------------------------
# R6 06E generation plan + return manifest integration bridge.
#
# External path: normalized GenerationPlan -> 05C pinned/preflighted DAG with a
# `kind="external"` node (channel gemini_exchange) -> real 06A durable run that
# parks in WAITING_EXTERNAL (run lease/owner released, zero GPU lease held) ->
# 03B prompt package export -> selected return directory preview -> field diff
# and user mapping revision / deterministic repair prompt -> confirmed 03B accept
# into a real 03A DatasetRevision -> 06A handoff preview+accept committing that
# DatasetRevision ref into the external task receipt (resume/COMPLETE).
#
# Internal path: real 03D GenerationStudio batch state machine via
# execute_generation_template (or service HOLD when no local teacher is bound),
# never disguised as a 05A/06A CPU node execution.
#
# Bindings persist in a small sidecar SQLite DB under service.root so a restarted
# ApplicationService + GenerationReturnBridge resumes from disk, not memory.
# Paid APIs, private seed rows in external prompts, and Drive uploads are never
# performed implicitly. Folder exchange without rclone reports NOT_SYNCED_NO_RCLONE.
# ---------------------------------------------------------------------------

import hashlib as _hashlib  # noqa: E402
import sqlite3 as _sqlite3  # noqa: E402
import time as _time  # noqa: E402
from contextlib import contextmanager as _contextmanager  # noqa: E402
from datetime import datetime as _datetime, timezone as _timezone  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from urllib.parse import quote as _urlquote  # noqa: E402

from ..data.handoff import (  # noqa: E402
    HandoffConflict as _HandoffConflict,
    HandoffDriftError as _HandoffDriftError,
    HandoffError as _HandoffError,
    RETURN_MANIFEST_SCHEMA as _RETURN_MANIFEST_SCHEMA,
    configure_prompt as _configure_prompt,
    generate_repair_prompt as _generate_repair_prompt,
    normalize_handoff_schema as _normalize_handoff_schema,
)
from ..data.processing import FIELDS as _PROCESSING_FIELDS  # noqa: E402
from .state import StateConflict as _StateConflict  # noqa: E402

GENERATION_RETURN_SCHEMA="xmodel.r6.generation-return.v1"
GENERATION_RETURN_VERSION="generation-return-bridge-v1"
GENERATION_TASK_OUTPUT_SCHEMA="xmodel.r6.generation-return-task-output.v1"
GENERATION_HANDOFF_CHANNEL="gemini_exchange"
GENERATION_BINDING_TAG_PREFIX="06E:"
DEFAULT_DRAFT_TTL_SECONDS=86400
_DEFAULT_EXT_TASK_ID="external_generate"
_DEFAULT_PREP_TASK_ID="prepare_generation"
_NODE_ID_RE=__import__("re").compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")


class GenerationReturnError(ValueError):
    """Machine-readable 06E gate/conflict error (host may expose exc.body + status_code)."""

    def __init__(self,message,*,code="GENERATION_RETURN_ERROR",status_code=400,details=None,repair_prompt=None):
        import json as _json
        super().__init__(str(message))
        self.code=str(code)
        self.status_code=int(status_code)
        self.details=_json.loads(_json.dumps(dict(details or {}),ensure_ascii=False,default=str))
        self.repair_prompt=repair_prompt if isinstance(repair_prompt,str) else None
        self.body={
            "detail":str(message),"code":self.code,"reasons":[self.code],
            "details":self.details,"repair_prompt":self.repair_prompt,
            "training_authorized":False,"runnable":False,"autostart":False,
        }


def _gr_error(exc):
    """Normalize 03B/05C/06A/domain errors into GenerationReturnError without losing codes."""
    if isinstance(exc,GenerationReturnError):
        return exc
    if isinstance(exc,(_HandoffConflict,_HandoffDriftError)):
        return GenerationReturnError(str(exc),code=getattr(exc,"code","HANDOFF_CONFLICT"),
            status_code=409,details=getattr(exc,"details",None),repair_prompt=getattr(exc,"repair_prompt",None))
    if isinstance(exc,_HandoffError):
        code=getattr(exc,"code","HANDOFF_ERROR")
        if code in ("CROSS_PROJECT_DENIED",):
            status=404
        elif code in ("HANDOFF_NOT_FOUND","MAPPING_DRAFT_NOT_FOUND"):
            status=404
        elif code in ("STALE_MAPPING_REVISION","REQUEST_KEY_CONFLICT","MANIFEST_DIGEST_MISMATCH",
                      "CONFIRMATION_REQUIRED") or "QUARANTIN" in code or "DRIFT" in code:
            status=409 if code!="CONFIRMATION_REQUIRED" else 400
        else:
            status=400
        return GenerationReturnError(str(exc),code=code,status_code=status,
            details=getattr(exc,"details",None),repair_prompt=getattr(exc,"repair_prompt",None))
    body=getattr(exc,"body",None)
    if isinstance(body,dict) and hasattr(exc,"status_code"):
        code=body.get("code") or ((body.get("reasons") or ["PLAN_GATE_REJECTED"])[0])
        return GenerationReturnError(body.get("detail") or str(exc),code=str(code),
            status_code=int(exc.status_code),details={"reasons":list(body.get("reasons") or [])})
    if isinstance(exc,_StateConflict):
        return GenerationReturnError(str(exc) or "状态冲突",code="STATE_CONFLICT",status_code=409)
    if isinstance(exc,KeyError):
        return GenerationReturnError("记录不存在或不属于该项目",code="NOT_FOUND",status_code=404)
    if isinstance(exc,ValueError):
        code=getattr(exc,"code",None)
        return GenerationReturnError(str(exc)[:400] or type(exc).__name__,
            code=str(code) if isinstance(code,str) and code else "INVALID_VALUE",
            status_code=400,details={"error_type":type(exc).__name__})
    # Never leak raw HandoffError/ContractError or other exception types past this envelope.
    return GenerationReturnError("桥接下游调用失败: "+(str(exc)[:300] or type(exc).__name__),
        code="BRIDGE_DOWNSTREAM_ERROR",status_code=500,details={"error_type":type(exc).__name__})


def _parse_iso_epoch(value):
    if not isinstance(value,str) or not value:
        return None
    try:
        dt=_datetime.fromisoformat(value.replace("Z","+00:00"))
        if dt.tzinfo is None:dt=dt.replace(tzinfo=_timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def evaluate_draft_acceptance_gate(draft,handoff_detail,*,project_id,handoff_id,now_epoch,
                                   draft_ttl_seconds,mapping_revision=None,draft_id=None,
                                   draft_digest=None,manifest_digest=None,target_schema=None):
    """Pure shared-semantics gate for accepting a 03B mapping draft (no I/O, no writes).

    Mirrors `evaluateDraftAcceptanceGate` in apps/web/src/exchange/generationTypes.ts.
    Decision order: binding/project/handoff -> current mapping_revision -> active draft
    identity (draft_id/draft_digest) -> TTL expiry -> manifest_digest -> program review state.
    """
    if not isinstance(draft,dict) or not isinstance(handoff_detail,dict):
        return {"ok":False,"code":"MAPPING_DRAFT_NOT_FOUND","status_code":404,
                "message":"尚无有效映射草案","repair_prompt":None,"expires_at_epoch":None,
                "current_mapping_revision":0}
    current_rev=int(handoff_detail.get("latest_mapping_revision") or 0)
    base={"expires_at_epoch":None,"current_mapping_revision":current_rev}
    if (handoff_detail.get("project_id")!=project_id or handoff_detail.get("handoff_id")!=handoff_id
            or draft.get("project_id")!=project_id or draft.get("handoff_id")!=handoff_id):
        return {"ok":False,"code":"HANDOFF_ID_MISMATCH","status_code":409,
                "message":"草案或交接详情的 project/handoff 与目标绑定不一致","repair_prompt":None,**base}
    mr=mapping_revision if mapping_revision is not None else draft.get("mapping_revision")
    if mr!=current_rev:
        return {"ok":False,"code":"STALE_MAPPING_REVISION","status_code":409,
                "message":f"mapping_revision={mr} 已过期，当前最新 mapping_revision={current_rev}",
                "repair_prompt":(handoff_detail.get("active_draft") or {}).get("repair_prompt"),**base}
    active=handoff_detail.get("active_draft") if isinstance(handoff_detail.get("active_draft"),dict) else None
    if active is None:
        return {"ok":False,"code":"MAPPING_DRAFT_NOT_FOUND","status_code":404,
                "message":"交接下尚无活动映射草案，请先预览回传目录","repair_prompt":None,**base}
    if active.get("project_id")!=project_id or active.get("handoff_id")!=handoff_id:
        return {"ok":False,"code":"HANDOFF_ID_MISMATCH","status_code":409,
                "message":"活动草案的 project/handoff 与目标不一致","repair_prompt":None,**base}
    want_did=draft_id if draft_id is not None else None
    if want_did is not None and active.get("draft_id")!=want_did:
        return {"ok":False,"code":"STALE_DRAFT","status_code":409,
                "message":"draft_id 不是当前活动草案（过期草案已拒绝）","repair_prompt":active.get("repair_prompt"),**base}
    want_ddg=draft_digest if draft_digest is not None else None
    if want_ddg is not None and active.get("draft_digest")!=want_ddg:
        return {"ok":False,"code":"STALE_DRAFT","status_code":409,
                "message":"draft_digest 与当前活动草案不一致（过期/被替换草案已拒绝）",
                "repair_prompt":active.get("repair_prompt"),**base}
    ce=_parse_iso_epoch(active.get("created_at"))
    ttl=int(draft_ttl_seconds)
    expires_at=(ce+ttl) if ce is not None else None
    base["expires_at_epoch"]=expires_at
    if ce is None or now_epoch-ce>ttl:
        rp=_generate_repair_prompt(project_id=project_id,handoff_id=handoff_id,code="DRAFT_EXPIRED",
            reason="映射草案已超过有效期，请重新选择回传目录预览生成新的 mapping_revision 后确认。",
            schema_norm=target_schema or {"name":"custom","fields":[],"required":[],"direction":None},
            drift={"draft_ttl_seconds":ttl,"created_at":active.get("created_at")},
            issues=[{"code":"DRAFT_EXPIRED","detail":"stale draft exceeded draft_ttl_seconds"}],
            observed_columns=active.get("observed_columns"))
        return {"ok":False,"code":"DRAFT_EXPIRED","status_code":409,
                "message":"映射草案已超过有效期（DRAFT_EXPIRED），请重新预览并确认最新草案",
                "repair_prompt":rp,**base}
    if manifest_digest is not None and active.get("manifest_digest")!=manifest_digest:
        return {"ok":False,"code":"MANIFEST_DIGEST_MISMATCH","status_code":409,
                "message":"manifest_digest 与当前活动草案不一致，请重新预览",
                "repair_prompt":active.get("repair_prompt"),**base}
    if active.get("state")!="READY_FOR_CONFIRMATION" or not (active.get("verification") or {}).get("ok"):
        qcode=(active.get("quarantine") or {}).get("code") or "MAPPING_NOT_VERIFIED"
        return {"ok":False,"code":qcode,"status_code":409,
                "message":"回传草案未通过程序复核，禁止接收",
                "repair_prompt":active.get("repair_prompt"),**base}
    return {"ok":True,"code":None,"status_code":200,"message":"草案复核与有效期检查通过",
            "repair_prompt":None,**base}


def _target_schema_for(kind,direction,target_schema=None):
    if isinstance(target_schema,dict):
        spec=dict(target_schema)
        spec.setdefault("name",kind)
        if direction is not None:spec["direction"]=direction
        return _normalize_handoff_schema(spec,direction)
    base=_PROCESSING_FIELDS.get(kind)
    if base is None:
        raise GenerationReturnError(f"不支持的生成 kind {kind}，请显式提供 target_schema",
            code="INVALID_GENERATION_KIND",status_code=400)
    fields=[f for f in base if f!="direction"]
    required=["instruction","output"] if kind=="instruction" else list(fields)
    return _normalize_handoff_schema({
        "name":kind,"fields":fields,"required":required,
        "optional":[f for f in fields if f not in required],"direction":direction,
    },direction)


def normalize_generation_plan(plan,*,project_id=None):
    """Normalize typed GenerationPlan, 03D GenerationTemplate, or plain dict/draft.

    External prompt text carries demand brief + target schema + protocol appendix ONLY;
    parent seed rows / private corpus prompts are deliberately excluded.
    """
    from ..data.generation.typed_methods import GenerationPlan as TypedGenerationPlan
    teacher_subject=None
    plan_id=None
    revision=1
    constraints=None
    prompt_template=None
    target_schema=None
    plan_digest=None
    if isinstance(plan,TypedGenerationPlan):
        plan_type="typed_generation_plan"
        spec=loads(plan.spec_json)
        proj=plan.project
        kind=plan.kind
        direction=spec.get("direction")
        brief=spec.get("brief")
        count=spec.get("count")
        method=plan.method
        ns=plan.namespace
        plan_digest=plan.identity
        plan_id="tg"+plan.identity[:22]
        teacher_subject=plan.requests[0].teacher.subject if plan.requests else None
    elif isinstance(plan,GenerationTemplate):
        plan_type="generation_template"
        proj=plan.project_id
        kind=plan.kind
        direction=plan.direction
        brief=plan.brief
        count=sum(int(s.get("count",0)) for s in plan.scenarios)
        method=str((plan.teacher or {}).get("kind") if isinstance(plan.teacher,dict) else "generation_studio") or "generation_studio"
        ns=plan.namespace
        plan_digest=plan.digest
        plan_id=plan.template_id
        revision=int(plan.revision)
        meta=plan.metadata if isinstance(plan.metadata,dict) else {}
        constraints=meta.get("constraints") if isinstance(meta.get("constraints"),list) else None
    elif isinstance(plan,dict):
        plan_type="plain_generation_plan"
        proj=plan.get("project_id") or plan.get("project")
        kind=plan.get("generation_kind") or plan.get("kind")
        direction=plan.get("direction")
        brief=plan.get("brief") or plan.get("task_description")
        scenarios=plan.get("scenarios") if isinstance(plan.get("scenarios"),list) else None
        count=plan.get("count")
        if count is None and scenarios:
            count=sum(int(s.get("count",1)) for s in scenarios if isinstance(s,dict))
        method=plan.get("method") or "external_generation"
        ns=plan.get("namespace") or "application"
        template_id=plan.get("template_id") or plan.get("plan_id")
        plan_id=str(template_id) if template_id else None
        revision=plan.get("revision") if type(plan.get("revision")) is int and plan.get("revision")>=1 else 1
        constraints=plan.get("constraints") if isinstance(plan.get("constraints"),list) else None
        prompt_template=plan.get("prompt_template") if isinstance(plan.get("prompt_template"),str) else None
        target_schema=plan.get("target_schema") if isinstance(plan.get("target_schema"),dict) else (
            plan.get("schema") if isinstance(plan.get("schema"),dict) else None)
        ts=_target_schema_for(kind,direction,target_schema) if isinstance(kind,str) and kind else None
        plan_digest=None
    else:
        raise GenerationReturnError("GenerationPlan 必须是 typed GenerationPlan、GenerationTemplate 或对象",
            code="INVALID_GENERATION_PLAN",status_code=400)

    if project_id is not None and proj!=project_id:
        raise GenerationReturnError("GenerationPlan 属于其他项目，已隔离拒绝",
            code="CROSS_PROJECT_PLAN",status_code=404,details={"expected_project_id":project_id})
    if not isinstance(proj,str) or not proj:
        raise GenerationReturnError("GenerationPlan 缺少 project_id",code="INVALID_GENERATION_PLAN",status_code=400)
    if not isinstance(kind,str) or not kind:
        raise GenerationReturnError("GenerationPlan 缺少有效 kind",code="INVALID_GENERATION_PLAN",status_code=400)
    if direction is not None and direction not in ("zh-my","my-zh"):
        raise GenerationReturnError("direction 必须为 zh-my、my-zh 或 null",code="INVALID_DIRECTION",status_code=400)
    if not isinstance(brief,str) or not brief.strip() or len(brief)>8192:
        raise GenerationReturnError("brief/task_description 必须为非空且不超过 8192 字符",
            code="INVALID_GENERATION_PLAN",status_code=400)
    if type(count) is not int or not (1<=count<=100000):
        raise GenerationReturnError("count 必须为 1..100000 的整数",code="INVALID_GENERATION_PLAN",status_code=400)
    if kind=="translation" and direction is None:
        raise GenerationReturnError("translation 生成必须指定 direction",code="INVALID_DIRECTION",status_code=400)

    ts=_target_schema_for(kind,direction,target_schema)
    method_text=f"[method={method}, kind={kind}, planned_count={count}]"
    task_description=f"{method_text} {brief.strip()}"[:8192]
    clean_constraints=[]
    for c in (constraints or [])[:8]:
        if isinstance(c,str) and c.strip() and len(c.strip())<=500:
            clean_constraints.append(c.strip())
    try:
        prompt_spec=_configure_prompt(ts,direction=direction,task_description=task_description,
            constraints=clean_constraints,prompt_template=prompt_template)
    except _HandoffError as exc:
        err=_gr_error(exc)
        if err is not None:raise err from exc
        raise
    if plan_digest is None or not (isinstance(plan_digest,str) and len(plan_digest)==64):
        plan_digest=digest({"scope":"r6-06e-generation-plan","project_id":proj,"generation_kind":kind,
                           "method":method,"brief":brief.strip(),"direction":direction,"count":count,
                           "target_schema":prompt_spec["target_schema"],"prompt_digest":prompt_spec["digest"]})
    if not plan_id:
        plan_id="gp"+plan_digest[:22]
    return {
        "schema":"xmodel.r6.normalized-generation-plan.v1",
        "plan_digest":plan_digest,"plan_id":str(plan_id)[:128],"revision":int(revision),
        "plan_type":plan_type,"project_id":proj,"namespace":ns,
        "generation_kind":kind,"method":str(method)[:120],"direction":direction,
        "count":int(count),"brief":brief.strip(),"target_schema":prompt_spec["target_schema"],
        "prompt_input":{"schema":prompt_spec["target_schema"],"direction":direction,
                        "task_description":task_description,"constraints":clean_constraints,
                        "prompt_template":prompt_template},
        "prompt_digest":prompt_spec["digest"],"teacher_subject":teacher_subject,
        "private_seed_embedded":False,
    }


def generation_exchange_dag_nodes(plan_view,*,task_id=_DEFAULT_EXT_TASK_ID,
                                  prepare_task_id=_DEFAULT_PREP_TASK_ID,
                                  include_prepare=True,draft_ttl_seconds=DEFAULT_DRAFT_TTL_SECONDS,
                                  downstream_nodes=None):
    """Build template DAG nodes for the external generation path on 06A/05C."""
    pv=plan_view if plan_view.get("schema")=="xmodel.r6.normalized-generation-plan.v1" else dict(plan_view)
    for nid in [task_id]+([prepare_task_id] if include_prepare else []):
        if not isinstance(nid,str) or not _NODE_ID_RE.fullmatch(nid):
            raise GenerationReturnError("无效的 DAG task_id: "+str(nid),code="INVALID_TASK_ID",status_code=400)
    if type(draft_ttl_seconds) is not int or not (60<=draft_ttl_seconds<=30*86400):
        raise GenerationReturnError("draft_ttl_seconds 必须在 60..2592000 秒之间",
            code="INVALID_DRAFT_TTL",status_code=400)
    ts=pv["target_schema"]
    contract={
        "channel":GENERATION_HANDOFF_CHANNEL,
        "schema_type":ts["name"],"direction":pv["direction"],"target_schema":ts,
        "generation_plan_digest":pv["plan_digest"],
        "generation_plan_type":pv.get("plan_type","plain_generation_plan"),
        "generation_kind":pv["generation_kind"],"method":pv.get("method","external_generation"),
        "prompt_digest":pv["prompt_digest"],"prompt_input":pv["prompt_input"],
        "draft_ttl_seconds":int(draft_ttl_seconds),"expected_role":"FIT",
        "binding_contract":"xmodel.r6.generation-exchange-binding.v1",
        "output_contract":"DatasetRevision",
    }
    nodes=[]
    if include_prepare:
        nodes.append({
            "id":prepare_task_id,"kind":"capability","capability":"engineering.cpu_scripted",
            "depends_on":[],"input_ports":{},"output_ports":{"out":{"type":"DatasetRevision"}},
            "inputs":{},"parameters":{"emit":{"generation_plan_digest":pv["plan_digest"],
                                               "execution_mode":"external_handoff"}},
        })
    ext_deps=[prepare_task_id] if include_prepare else []
    nodes.append({
        "id":task_id,"kind":"external","depends_on":list(ext_deps),
        "handoff":contract,"input_ports":{},
        "output_ports":{"dataset":{"type":"DatasetRevision"}},"inputs":{},
    })
    for dn in list(downstream_nodes or []):
        if not isinstance(dn,dict) or not isinstance(dn.get("id"),str):
            raise GenerationReturnError("downstream_nodes 元素必须是节点对象",code="INVALID_DAG_NODE",status_code=400)
        node=dict(dn)
        if "depends_on" not in node:
            node["depends_on"]=[task_id]
        nodes.append(node)
    return nodes


def _execution_links(project_id,plan_id,run_id,task_id,*,dag_handoff_id=None,
                     exchange_handoff_id=None,dataset_id=None,dataset_revision=None):
    q=lambda s:_urlquote(str(s),safe="")
    exec_hash=f"#/projects/{q(project_id)}/plans/{q(plan_id)}/runs/{q(run_id)}/tasks/{q(task_id)}"
    exec_query=f"/?page=plans&project={q(project_id)}&planId={q(plan_id)}&runId={q(run_id)}&taskId={q(task_id)}"
    links={
        "execution":exec_hash,"execution_deep_link":exec_hash,"execution_url":exec_query,
        "task_detail_api":f"/api/v1/projects/{q(project_id)}/runs/{q(run_id)}/tasks/{q(task_id)}",
        "run_api":f"/api/v1/projects/{q(project_id)}/runs/{q(run_id)}",
        "dataset_page":f"#/projects/{q(project_id)}/datasets",
    }
    if dag_handoff_id:
        links["dag_handoff_api"]=f"/api/v1/projects/{q(project_id)}/dag-handoffs/{q(dag_handoff_id)}"
    if exchange_handoff_id:
        links["exchange_handoff_api"]=f"/api/v1/projects/{q(project_id)}/handoffs/{q(exchange_handoff_id)}"
    if dataset_id is not None and dataset_revision is not None:
        links["dataset_api"]=f"/api/v1/projects/{q(project_id)}/datasets/{q(dataset_id)}?revision={dataset_revision}"
        links["dataset_url"]=f"/api/v1/projects/{q(project_id)}/datasets/{q(dataset_id)}?revision={dataset_revision}"
    return links


class GenerationReturnBridge:
    """Durable 06E orchestration over an ApplicationService (no new execution engine)."""

    def __init__(self,service,*,clock=_time.time,draft_ttl_seconds=DEFAULT_DRAFT_TTL_SECONDS):
        if not hasattr(service,"store") or not hasattr(service,"handoff_accept"):
            raise GenerationReturnError("GenerationReturnBridge 需要 ApplicationService 实例",
                code="INVALID_SERVICE",status_code=400)
        self.service=service
        self.root=_Path(service.root)
        self.clock=clock
        self.default_draft_ttl=int(draft_ttl_seconds)
        self.db_path=self.root/"generation-exchange"/"bridge.sqlite3"
        self.db_path.parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS generation_links(
              project_id TEXT NOT NULL,
              run_id TEXT NOT NULL,
              task_id TEXT NOT NULL,
              dag_handoff_id TEXT,
              exchange_handoff_id TEXT,
              plan_digest TEXT NOT NULL,
              plan_snapshot_json TEXT NOT NULL,
              prompt_digest TEXT NOT NULL,
              target_schema_json TEXT NOT NULL,
              direction TEXT,
              draft_ttl_seconds INTEGER NOT NULL,
              state TEXT NOT NULL,
              request_key TEXT NOT NULL,
              request_digest TEXT NOT NULL,
              last_accept_json TEXT,
              last_repair_json TEXT,
              history_json TEXT NOT NULL DEFAULT '[]',
              repair_count INTEGER NOT NULL DEFAULT 0,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL,
              PRIMARY KEY(project_id, run_id, task_id),
              UNIQUE(project_id, request_key)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS generation_links_dag_ho_idx
              ON generation_links(project_id, dag_handoff_id)
              WHERE dag_handoff_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS generation_links_exchange_ho_idx
              ON generation_links(project_id, exchange_handoff_id)
              WHERE exchange_handoff_id IS NOT NULL;
            CREATE TABLE IF NOT EXISTS internal_generation_runs(
              project_id TEXT NOT NULL,
              run_key TEXT NOT NULL,
              plan_digest TEXT NOT NULL,
              state TEXT NOT NULL,
              result_json TEXT NOT NULL,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL,
              PRIMARY KEY(project_id, run_key)
            );
            """)

    @_contextmanager
    def _connect(self,*,write=False):
        db=_sqlite3.connect(str(self.db_path),timeout=15,isolation_level=None)
        db.row_factory=_sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        try:
            if write:db.execute("BEGIN IMMEDIATE")
            yield db
            if write:db.commit()
        except BaseException:
            if write and db.in_transaction:db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def _svc_call(self,fn,*args,**kwargs):
        """Call downstream service method and ALWAYS normalize failures to GenerationReturnError."""
        try:
            return fn(*args,**kwargs)
        except Exception as exc:
            raise _gr_error(exc) from exc

    def _append_history(self,db,project_id,run_id,task_id,entry):
        row=db.execute("SELECT history_json FROM generation_links WHERE project_id=? AND run_id=? AND task_id=?",
                       (project_id,run_id,task_id)).fetchone()
        hist=loads(row["history_json"]) if row is not None else []
        hist=(list(hist)+[entry])[-50:]
        db.execute("UPDATE generation_links SET history_json=?,updated_at=? WHERE project_id=? AND run_id=? AND task_id=?",
                   (canonical(hist).decode(),self.clock(),project_id,run_id,task_id))

    def _assert_run_project(self,project_id,run_id):
        dr=self.service.store.dag_run(run_id,required=False)
        if dr is not None:
            if dr["project_id"]!=project_id:
                raise GenerationReturnError("跨项目运行已隔离，拒绝访问",code="CROSS_PROJECT_DENIED",
                    status_code=404,details={"expected_project_id":project_id})
            return dr
        with self.service.store._db() as db:
            row=db.execute("SELECT p.project_id AS pid FROM runs r JOIN plans p ON r.plan_id=p.id WHERE r.id=?",
                           (run_id,)).fetchone()
        if row is None:
            raise GenerationReturnError("运行不存在",code="RUN_NOT_FOUND",status_code=404)
        if row["pid"]!=project_id:
            raise GenerationReturnError("跨项目运行已隔离，拒绝访问",code="CROSS_PROJECT_DENIED",
                status_code=404,details={"expected_project_id":project_id})
        return None

    def _link_row(self,project_id,run_id,task_id,*,required=True):
        with self._connect() as db:
            row=db.execute("SELECT * FROM generation_links WHERE project_id=? AND run_id=? AND task_id=?",
                           (project_id,run_id,task_id)).fetchone()
        if row is None and required:
            self._assert_run_project(project_id,run_id)
            raise GenerationReturnError("该执行任务未通过 06E 桥接启动（无持久绑定记录）",
                code="GENERATION_LINK_NOT_FOUND",status_code=404)
        return row

    def _task_and_dag_handoff(self,project_id,run_id,task_id,dag_handoff_id=None):
        self._assert_run_project(project_id,run_id)
        tasks=self.service.store.dag_tasks(run_id)
        t=next((x for x in tasks if x["task_id"]==task_id),None)
        if t is None:
            raise GenerationReturnError("任务不属于该运行",code="TASK_NOT_FOUND",status_code=404)
        if t.get("kind")!="external" and not t.get("handoff_id"):
            raise GenerationReturnError("目标任务不是 06A 外部交接节点",code="TASK_NOT_EXTERNAL",status_code=409)
        actual_hid=t.get("handoff_id")
        if not actual_hid:
            raise GenerationReturnError("任务尚未进入外部等待（暂无 handoff_id）",
                code="HANDOFF_NOT_READY",status_code=409)
        if dag_handoff_id is not None and dag_handoff_id!=actual_hid:
            raise GenerationReturnError("交接 handoff_id 与该任务当前外部交接不匹配（错交接 ID 已隔离）",
                code="DAG_HANDOFF_ID_MISMATCH",status_code=409,
                details={"expected_handoff_id":actual_hid,"provided_handoff_id":dag_handoff_id})
        h=self.service.store.dag_handoff(actual_hid)
        if h is None or h["project_id"]!=project_id or h["run_id"]!=run_id or h["task_id"]!=task_id:
            raise GenerationReturnError("06A 外部交接记录与 run/task/project 不匹配",
                code="DAG_HANDOFF_SCOPE_MISMATCH",status_code=404)
        return t,h

    def start_external(self,plan,*,project_id,request_key,task_id=_DEFAULT_EXT_TASK_ID,
                       template_id=None,draft_ttl_seconds=None,include_prepare=True,
                       downstream_nodes=None,export_package=True,remote_key=None,lease_ttl=30):
        """Compile/pin/dispatch external generation DAG and park at WAITING_EXTERNAL."""
        from ..contracts.template_graph import TemplateRevision
        if not isinstance(request_key,str) or not request_key.strip() or request_key!=request_key.strip() or len(request_key)>128:
            raise GenerationReturnError("request_key 必须为 1..128 字符非空白字符串",
                code="INVALID_REQUEST_KEY",status_code=400)
        ttl=self.default_draft_ttl if draft_ttl_seconds is None else draft_ttl_seconds
        pv=normalize_generation_plan(plan,project_id=project_id)
        try:self.service.store.project(project_id)
        except Exception as exc:
            raise GenerationReturnError("项目不存在",code="PROJECT_NOT_FOUND",status_code=404) from exc
        req_digest=digest({"scope":"r6-06e-external-start","project_id":project_id,
                           "plan_digest":pv["plan_digest"],"task_id":task_id,
                           "template_id":template_id,"include_prepare":include_prepare,
                           "draft_ttl_seconds":ttl})
        with self._connect() as db:
            prior=db.execute("SELECT * FROM generation_links WHERE project_id=? AND request_key=?",
                             (project_id,request_key)).fetchone()
        nodes=generation_exchange_dag_nodes(pv,task_id=task_id,include_prepare=include_prepare,
            draft_ttl_seconds=ttl,downstream_nodes=downstream_nodes)
        if prior is not None:
            if prior["request_digest"]!=req_digest:
                raise GenerationReturnError("request_key 已绑定另一外部生成请求",
                    code="IDEMPOTENCY_KEY_CONFLICT",status_code=409)
            # Sidecar row exists (possibly partial dag_handoff_id=NULL): recover/adopt durable run.
            out=self.recover_binding(project_id,prior["run_id"],prior["task_id"],supervise=True,lease_ttl=lease_ttl)
            if export_package and not out.get("exchange_handoff_id"):
                self.export_prompt(project_id,out["run_id"],task_id,confirmed=True,remote_key=remote_key)
                out=self.status(project_id,out["run_id"],task_id)
            out["idempotent_replay"]=True
            out["recovered"]=True
            return out

        durable=self._dag_run_row_by_public_key(project_id,request_key)
        if durable is not None:
            # W1 crash window: 06A run committed on dispatch, before sidecar link INSERT.
            graph_raw=loads(durable["graph_json"]) if isinstance(durable.get("graph_json"),str) else {}
            dnodes=graph_raw.get("nodes") if isinstance(graph_raw,dict) else None
            dext=next((n for n in (dnodes or []) if isinstance(n,dict) and n.get("id")==task_id),None)
            dhandoff=(dext or {}).get("handoff") if isinstance(dext,dict) else None
            d_ok=(isinstance(dhandoff,dict) and dhandoff.get("generation_plan_digest")==pv["plan_digest"]
                  and dhandoff.get("draft_ttl_seconds")==int(ttl)
                  and dext.get("kind")=="external")
            if not d_ok:
                raise GenerationReturnError("public_request_key 对应的持久 06A run 与当前外部生成计划/参数不一致",
                    code="IDEMPOTENCY_KEY_CONFLICT",status_code=409)
            out=self.recover_binding(project_id,durable["run_id"],task_id,supervise=True,
                lease_ttl=lease_ttl,request_key=request_key,request_digest=req_digest)
            if export_package and not out.get("exchange_handoff_id"):
                self.export_prompt(project_id,out["run_id"],task_id,confirmed=True,remote_key=remote_key)
                out=self.status(project_id,out["run_id"],task_id)
            out["idempotent_replay"]=True
            return out

        tid=template_id or ("genExt"+digest({"p":pv["plan_digest"],"t":task_id,"k":request_key})[:20])
        try:
            tpl=TemplateRevision(project_id=project_id,template_id=tid,revision=1,
                title=("06E "+pv["generation_kind"]+" external generation")[:200],
                slots=[],nodes=nodes,parameters={},metadata={"task_type":"data"})
            td=tpl.to_dict()
            self.service.template_save(project_id,td)
            prev=self.service.plan_compiler_preview(project_id,{"template":td},{})
            if prev["preflight"]["state"]!="READY":
                raise GenerationReturnError("05C 外部生成计划预检未通过",
                    code="GENERATION_PLAN_PREFLIGHT_FAILED",status_code=409,
                    details={"issues":prev["preflight"].get("issues") or []})
            pdg,pfdg,plan_id=prev["plan_digest"],prev["preflight_digest"],prev["plan"]["plan_id"]
            self.service.plan_compiler_save(project_id,{"template":td},{},preview_digest=pdg)
            conf=self.service.plan_compiler_confirm(project_id,plan_id,plan_digest=pdg,
                preflight_digest=pfdg,confirmed=True,request_key="cf-06e-"+digest(request_key)[:28])
            hold=self.service.plan_compiler_run_submit(project_id,plan_id,plan_digest=pdg,
                preflight_digest=pfdg,confirmed=True,request_key=request_key,
                confirmation_id=conf["confirmation_id"])
            disp=self.service.plan_compiler_dispatch(project_id,plan_id,run_id=hold["run_id"],
                confirmed=True,background=False)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise
        run_id=disp["run_id"]
        now=self.clock()
        try:
            with self._connect(write=True) as db:
                db.execute("""INSERT INTO generation_links(
                    project_id,run_id,task_id,dag_handoff_id,plan_digest,plan_snapshot_json,
                    prompt_digest,target_schema_json,direction,draft_ttl_seconds,state,
                    request_key,request_digest,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (project_id,run_id,task_id,None,pv["plan_digest"],canonical(pv).decode(),
                     pv["prompt_digest"],canonical(pv["target_schema"]).decode(),pv["direction"],int(ttl),
                     "DISPATCHED",request_key,req_digest,now,now))
                self._append_history(db,project_id,run_id,task_id,
                    {"kind":"DISPATCHED","at":now,"plan_id":plan_id,"plan_digest":pdg})
        except _sqlite3.IntegrityError as exc:
            # Concurrent double-click winner already inserted this request_key.
            prior=self._link_row_by_request(project_id,request_key)
            if prior is not None and prior["request_digest"]==req_digest:
                out=self.status(project_id,prior["run_id"],prior["task_id"])
                out["idempotent_replay"]=True
                return out
            raise GenerationReturnError("并发创建外部生成绑定冲突",code="IDEMPOTENCY_KEY_CONFLICT",
                status_code=409) from exc

        cur=self.service.store.run(run_id)
        if cur["state"]=="QUEUED":
            view=self.service.supervise_dag_run(run_id,lease_ttl=lease_ttl)
        else:
            view=self.service.dag_run_status(project_id,run_id)
        t=next((x for x in self.service.store.dag_tasks(run_id) if x["task_id"]==task_id),None)
        if t is None or t["status"]!="WAITING_EXTERNAL" or not t.get("handoff_id"):
            raise GenerationReturnError("外部生成任务未进入 WAITING_EXTERNAL（state="+str(t["status"] if t else None)+"）",
                code="EXTERNAL_WAIT_NOT_ENTERED",status_code=409)
        dhid=t["handoff_id"]
        with self._connect(write=True) as db:
            db.execute("UPDATE generation_links SET dag_handoff_id=?,state='WAITING_EXTERNAL',updated_at=? "
                       "WHERE project_id=? AND run_id=? AND task_id=?",
                       (dhid,now,project_id,run_id,task_id))
            self._append_history(db,project_id,run_id,task_id,
                {"kind":"WAITING_EXTERNAL","at":self.clock(),"dag_handoff_id":dhid,
                 "lease_released":True,"gpu_allocated":False})
        if export_package:
            self.export_prompt(project_id,run_id,task_id,confirmed=True,remote_key=remote_key)
        out=self.status(project_id,run_id,task_id)
        out["idempotent_replay"]=bool(view.get("replayed",False))
        return out

    def _link_row_by_request(self,project_id,request_key):
        with self._connect() as db:
            return db.execute("SELECT * FROM generation_links WHERE project_id=? AND request_key=?",
                              (project_id,request_key)).fetchone()

    def _dag_run_row_by_public_key(self,project_id,request_key):
        with self.service.store._db() as db:
            r=db.execute("SELECT * FROM dag_runs WHERE project_id=? AND public_request_key=?",
                         (project_id,request_key)).fetchone()
        return dict(r) if r is not None else None

    @staticmethod
    def _plan_snapshot_from_contract(contract,project_id):
        pd=str(contract["generation_plan_digest"])
        return {
            "schema":"xmodel.r6.normalized-generation-plan.v1",
            "plan_digest":pd,"plan_id":"gp"+pd[:22],"revision":1,
            "plan_type":contract.get("generation_plan_type") or "recovered_generation_plan",
            "project_id":project_id,
            "namespace":contract.get("namespace") or "application",
            "generation_kind":contract.get("generation_kind") or contract["schema_type"],
            "method":contract.get("method") or "external_generation",
            "direction":contract.get("direction"),
            "count":contract.get("count"),
            "brief":(contract.get("prompt_input") or {}).get("task_description",""),
            "target_schema":contract["target_schema"],
            "prompt_input":contract["prompt_input"],
            "prompt_digest":contract["prompt_digest"],
            "teacher_subject":None,"private_seed_embedded":False,
        }

    def recover_binding(self,project_id,run_id,task_id,*,exchange_handoff_id=None,
                        dag_handoff_id=None,supervise=True,lease_ttl=30,
                        request_key=None,request_digest=None):
        """Rebuild or rebind a missing/partial sidecar link from durable 06A/03B facts.

        Covers crash windows after 06A dispatch commit:
          W1: sidecar row never inserted (run still QUEUED);
          W2: sidecar row inserted with dag_handoff_id=NULL, run not yet supervised;
          W3: run already WAITING_EXTERNAL with handoff_id, sidecar dag_handoff_id unset.
        Never fabricates run/handoff state; drives only QUEUED/INTERRUPTED runs via real 06A
        service methods (never auto-resumes user-paused PAUSED runs). Upsert preserves
        existing history, last_accept, repair_count and original request_digest.
        """
        try:
            self.service.store.project(project_id)
        except Exception as exc:
            raise GenerationReturnError("项目不存在",code="PROJECT_NOT_FOUND",status_code=404) from exc
        self._assert_run_project(project_id,run_id)
        existing=self._link_row(project_id,run_id,task_id,required=False)
        t0=next((x for x in self.service.store.dag_tasks(run_id) if x["task_id"]==task_id),None)
        if t0 is None:
            raise GenerationReturnError("任务不属于该运行",code="TASK_NOT_FOUND",status_code=404)
        if t0.get("kind")!="external" and not t0.get("handoff_id"):
            raise GenerationReturnError("目标任务不是 06A 外部交接节点",code="TASK_NOT_EXTERNAL",status_code=409)
        if not t0.get("handoff_id"):
            if not supervise:
                raise GenerationReturnError("任务尚未进入外部等待且 supervise=False，拒绝猜测绑定",
                    code="HANDOFF_NOT_READY",status_code=409,
                    details={"run_state":self.service.store.run(run_id)["state"]})
            rstate=self.service.store.run(run_id)["state"]
            if rstate=="QUEUED":
                self.service.supervise_dag_run(run_id,lease_ttl=lease_ttl)
            elif rstate in ("INTERRUPTED","RECOVERY_REQUIRED"):
                self.service.dag_run_action(project_id,run_id,"resume",background=False)
                if self.service.store.run(run_id)["state"]=="QUEUED":
                    self.service.supervise_dag_run(run_id,lease_ttl=lease_ttl)
            elif rstate=="PAUSED":
                raise GenerationReturnError("运行处于用户暂停 PAUSED，recover_binding 不擅自恢复",
                    code="RUN_PAUSED_REQUIRES_RESUME",status_code=409)
        t,h=self._task_and_dag_handoff(project_id,run_id,task_id,dag_handoff_id)
        dhid=h["handoff_id"]
        cursor=h.get("cursor") if isinstance(h.get("cursor"),dict) else {}
        contract=cursor.get("handoff_contract") if isinstance(cursor.get("handoff_contract"),dict) else {}
        if contract.get("channel")!=GENERATION_HANDOFF_CHANNEL or \
                not all(k in contract for k in ("generation_plan_digest","prompt_digest","target_schema","schema_type")):
            raise GenerationReturnError("目标 handoff 契约不是完整 gemini_exchange 契约，拒绝恢复为 06E 绑定",
                code="NOT_GENERATION_EXCHANGE_TASK",status_code=409)
        dr=self.service.store.dag_run(run_id,required=False)
        public_key=(dr or {}).get("public_request_key") or f"06e-recover-{dhid}"
        req_key=str(request_key or (existing["request_key"] if existing else public_key))[:128]
        ttl=int(contract.get("draft_ttl_seconds") or (existing["draft_ttl_seconds"] if existing else self.default_draft_ttl))
        pv=self._plan_snapshot_from_contract(contract,project_id)
        now=self.clock()
        state_now="ACCEPTED" if h["state"]=="ACCEPTED" else t["status"]
        req_dg=request_digest or digest({"scope":"r6-06e-recovered-binding","project_id":project_id,
            "run_id":run_id,"task_id":task_id,"plan_digest":contract["generation_plan_digest"],"request_key":req_key})
        try:
            with self._connect(write=True) as db:
                db.execute("""INSERT INTO generation_links(
                    project_id,run_id,task_id,dag_handoff_id,plan_digest,plan_snapshot_json,
                    prompt_digest,target_schema_json,direction,draft_ttl_seconds,state,
                    request_key,request_digest,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(project_id,run_id,task_id) DO UPDATE SET
                      dag_handoff_id=excluded.dag_handoff_id,
                      state=CASE WHEN state IN ('ACCEPTED','COMPLETE') THEN state ELSE excluded.state END,
                      updated_at=excluded.updated_at""",
                    (project_id,run_id,task_id,dhid,contract["generation_plan_digest"],canonical(pv).decode(),
                     contract["prompt_digest"],canonical(contract["target_schema"]).decode(),
                     contract.get("direction"),ttl,state_now,req_key,req_dg,now,now))
                self._append_history(db,project_id,run_id,task_id,{
                    "kind":"BINDING_RECOVERED","at":now,"dag_handoff_id":dhid,
                    "run_state":self.service.store.run(run_id)["state"]})
        except _sqlite3.IntegrityError as exc:
            raise GenerationReturnError("恢复绑定与既有唯一约束冲突（request_key 或 dag_handoff_id 已属其它任务）",
                code="RECOVER_BINDING_CONFLICT",status_code=409) from exc
        if exchange_handoff_id is not None:
            self.bind_exchange_handoff(project_id,run_id,task_id,exchange_handoff_id,dag_handoff_id=dhid)
        out=self.status(project_id,run_id,task_id)
        out["recovered"]=True
        return out

    def start_internal(self,plan,*,project_id,run_key,approved=False,provider=None,
                       pilot_only=False,allow_remote=False,registry=None):
        """Execute real 03D studio batch path (or truthful HOLD when provider/teacher unbound)."""
        if approved is not True:
            raise GenerationReturnError("内部生成执行需要显式 approved=True（仅表达意愿，不授予训练权限）",
                code="CONFIRMATION_REQUIRED",status_code=409)
        if allow_remote is not False:
            raise GenerationReturnError("06E 桥默认禁止远程付费生成（allow_remote 必须为 False）",
                code="REMOTE_EXECUTION_FORBIDDEN",status_code=400)
        pv=normalize_generation_plan(plan,project_id=project_id)
        self._enforce_studio_count(pv["count"])
        if isinstance(plan,dict) and isinstance(plan.get("scenarios"),list) and plan["scenarios"]:
            sc_sum=sum(int(s.get("count",s.get("target_count",1))) for s in plan["scenarios"] if isinstance(s,dict))
            self._enforce_studio_count(sc_sum)
        req_body={"project_id":project_id,"plan_digest":pv["plan_digest"],"pilot_only":bool(pilot_only),
                  "provider_identity":getattr(getattr(provider,"identity",None),"model_id",None)}
        req_digest=digest({"scope":"r6-06e-internal-start","body":req_body})
        with self._connect() as db:
            prior=db.execute("SELECT * FROM internal_generation_runs WHERE project_id=? AND run_key=?",
                             (project_id,run_key)).fetchone()
        if prior is not None:
            prev_rec=loads(prior["result_json"])
            if prev_rec.get("request_digest")!=req_digest or prior["plan_digest"]!=pv["plan_digest"]:
                raise GenerationReturnError("内部生成 run_key 已绑定另一 GenerationPlan",
                    code="RUN_KEY_CONFLICT",status_code=409)
            if prior["state"]=="COMPLETE":
                prev_rec["idempotent_replay"]=True
                return prev_rec

        try:
            if provider is None:
                # Real service HOLD path: persists template + ledger receipt, zero candidates fabricated.
                proposal=self._studio_proposal(plan,pv,project_id)
                saved=self.service.generation_studio_plan(project_id,
                    request_key="gsplan-06e-"+digest(run_key)[:24],proposal=proposal)
                template_id=saved.get("template_id") or (saved.get("template") or {}).get("template_id")
                t_digest=saved.get("template_digest") or (saved.get("template") or {}).get("digest")
                if template_id is None and isinstance(saved.get("template"),dict):
                    template_id=saved["template"].get("template_id")
                exec_view=self.service.generation_studio_execute(project_id,
                    template_id=template_id,expected_template_digest=t_digest,
                    run_key=run_key,request_key="gsexec-06e-"+digest(run_key)[:24],
                    mode="batch",approved=True,allow_remote=False)
                summary=self._internal_summary(project_id,run_key,pv,exec_view,
                    execution_mode="service_studio_hold_or_run",request_digest=req_digest)
            else:
                tpl=self._studio_template(plan,pv,project_id)
                if isinstance(tpl.teacher,dict) and tpl.teacher.get("allow_remote"):
                    raise GenerationReturnError("模板声明 allow_remote=True，已拒绝",
                        code="REMOTE_EXECUTION_FORBIDDEN",status_code=400)
                studio=self.service._generation_studio_instance(project_id)
                reg=registry or self.service._dataset_registry(project_id)
                result=execute_generation_template(studio,tpl,run_key,provider=provider,
                    registry=reg,approved=True,allow_remote=False,pilot_only=pilot_only)
                summary=self._internal_summary(project_id,run_key,pv,result,
                    execution_mode="offline_provider_studio_run",request_digest=req_digest,template=tpl)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise GenerationReturnError("内部生成执行失败: "+str(exc)[:300],
                code="INTERNAL_GENERATION_FAILED",status_code=409) from exc

        now=self.clock()
        with self._connect(write=True) as db:
            db.execute("""INSERT INTO internal_generation_runs
                (project_id,run_key,plan_digest,state,result_json,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(project_id,run_key) DO UPDATE SET state=excluded.state,
                result_json=excluded.result_json,updated_at=excluded.updated_at""",
                (project_id,run_key,pv["plan_digest"],summary["state"],canonical(summary).decode(),now,now))
        return summary

    @staticmethod
    def _enforce_studio_count(count):
        if type(count) is not int or not (1<=count<=80):
            code="COUNT_EXCEEDS_STUDIO_LIMIT" if isinstance(count,int) and count>80 else "INVALID_STUDIO_COUNT"
            raise GenerationReturnError("内部 03D studio 生成 count 必须在 1..80 之间，超限显式拒绝、不静默截断",
                code=code,status_code=400,details={"count":count,"max_count":80})

    def _studio_proposal(self,plan,pv,project_id):
        if isinstance(plan,dict) and isinstance(plan.get("scenarios"),list):
            prop=dict(plan)
            prop.setdefault("template_id",pv["plan_id"] if _NODE_ID_RE.fullmatch(pv["plan_id"]) else "genInt"+pv["plan_digest"][:20])
            prop.setdefault("title",("06E "+pv["generation_kind"]+" 生成")[:200])
            prop["project_id"]=project_id
            prop.setdefault("count",pv["count"])
            prop.setdefault("brief",pv["brief"])
            prop["kind"]=pv["generation_kind"]
            if pv["direction"] is not None:prop.setdefault("direction",pv["direction"])
            return prop
        kind=pv["generation_kind"]
        direction=pv["direction"] if kind=="translation" else None
        teacher=(dict(plan.teacher) if isinstance(plan,GenerationTemplate) and isinstance(plan.teacher,dict)
                 else {"kind":"offline","provider":"local","model":"local-teacher-unbound",
                       "max_new_tokens":1024,"bound":False,"allow_remote":False})
        teacher["allow_remote"]=False
        return {
            "project_id":project_id,
            "template_id":"genInt"+pv["plan_digest"][:20],
            "title":("06E "+kind+" 生成模板")[:200],
            "kind":kind,"brief":pv["brief"],"direction":direction,
            "count":pv["count"],
            "scenarios":[{"id":"main","description":pv["brief"][:1000],
                          "direction":direction,"count":pv["count"]}],
            "teacher":teacher,
        }

    def _studio_template(self,plan,pv,project_id):
        if isinstance(plan,GenerationTemplate):
            if plan.project_id!=project_id:
                raise GenerationReturnError("模板跨项目",code="CROSS_PROJECT_PLAN",status_code=404)
            return plan
        return build_generation_template(self._studio_proposal(plan,pv,project_id))

    def _internal_summary(self,project_id,run_key,pv,result,*,execution_mode,request_digest,template=None):
        version_id=result.get("version_id")
        typed_ref=result.get("typed_ref")
        cand=result.get("candidate")
        dataset_version=None
        if version_id is not None:
            typed_detail=self.service._dataset_registry(project_id).get_typed(project_id,version_id,limit=2)
            dataset_version={
                "version_id":version_id,"name":typed_detail.get("name"),
                "asset_id":typed_ref.get("asset_id") if isinstance(typed_ref,dict) else None,
                "typed_ref":typed_ref,"data_admission":typed_detail.get("data_admission"),
                "training_authorized":False,"kind":(typed_detail.get("asset") or {}).get("kind"),
                "preview_count":len(typed_detail.get("preview") or []),
            }
        state=result.get("state") or ("HOLD" if result.get("hold") else "UNKNOWN")
        summary={
            "schema":GENERATION_RETURN_SCHEMA,"version":GENERATION_RETURN_VERSION,
            "path":"internal","project_id":project_id,"run_key":run_key,
            "studio_run_id":result.get("run_id"),"execution_mode":execution_mode,
            "execution_engine":"generation_studio_batch_state_machine",
            "execution_disclaimer":"03D studio 批次状态机执行，非 05A/06A DAG CPU 节点直接执行",
            "generation_plan":{k:pv[k] for k in ("plan_digest","plan_id","plan_type","generation_kind","method","direction")},
            "template_digest":(template.digest if template is not None else (result.get("template_digest"))),
            "state":state,"studio_state":result.get("studio_state",result.get("state")),
            "hold":bool(result.get("hold") or state=="HOLD"),
            "hold_reason":result.get("reason_code") or result.get("hold_reason"),
            "pilot":result.get("pilot"),"candidate":cand,
            "version_id":version_id,"typed_ref":typed_ref,"candidate_version":dataset_version,
            "batches":result.get("batches") or [], "attempt":result.get("attempt"),
            "replayed":bool(result.get("replayed")), "idempotent_replay":bool(result.get("replayed")),
            "links":{
                "dataset_page":f"#/projects/{_urlquote(project_id,safe='')}/datasets",
                "studio_run_api":(f"/api/v1/projects/{_urlquote(project_id,safe='')}/generation-studio/runs/{_urlquote(result['run_id'],safe='')}"
                                  if result.get("run_id") else None),
                "studio_candidate_api":(f"/api/v1/projects/{_urlquote(project_id,safe='')}/generation-studio/candidates/{_urlquote(version_id,safe='')}"
                                        if version_id else None),
            },
            "data_admission":"UNKNOWN","training_authorized":False,"runnable":False,
            "request_digest":request_digest,
        }
        return summary

    def status_internal(self,project_id,run_key):
        self.service.store.project(project_id)
        with self._connect() as db:
            row=db.execute("SELECT * FROM internal_generation_runs WHERE project_id=? AND run_key=?",
                           (project_id,run_key)).fetchone()
        if row is None:
            raise GenerationReturnError("内部生成记录不存在",code="NOT_FOUND",status_code=404)
        return loads(row["result_json"])

    def _require_link_and_handoffs(self,project_id,run_id,task_id,*,exchange_handoff_id=None,
                                  dag_handoff_id=None,allow_export_on_demand=True):
        link=self._link_row(project_id,run_id,task_id,required=True)
        t,h=self._task_and_dag_handoff(project_id,run_id,task_id,dag_handoff_id)
        if link["dag_handoff_id"] is not None and link["dag_handoff_id"]!=h["handoff_id"]:
            raise GenerationReturnError("桥接记录 dag_handoff_id 与当前任务 handoff 不一致",
                code="DAG_HANDOFF_ID_MISMATCH",status_code=409)
        bound_exchange=link["exchange_handoff_id"]
        if exchange_handoff_id is not None:
            self.bind_exchange_handoff(project_id,run_id,task_id,exchange_handoff_id,
                                       dag_handoff_id=h["handoff_id"])
        elif bound_exchange is None and allow_export_on_demand:
            pass
        return self._link_row(project_id,run_id,task_id),t,h

    def bind_exchange_handoff(self,project_id,run_id,task_id,exchange_handoff_id,*,dag_handoff_id=None):
        """Bind a 03B handoff to a 06E external task with project/plan/prompt/uniqueness checks.

        Order of checks matters for non-confusion: first resolve the presented
        exchange_handoff_id under `project_id` (foreign-project IDs always surface
        CROSS_PROJECT_DENIED), then compare against any existing task binding.
        """
        if not isinstance(exchange_handoff_id,str) or not exchange_handoff_id:
            raise GenerationReturnError("exchange_handoff_id 必填",code="INVALID_HANDOFF_ID",status_code=400)
        link=self._link_row(project_id,run_id,task_id,required=True)
        t,h=self._task_and_dag_handoff(project_id,run_id,task_id,dag_handoff_id)
        dhid=h["handoff_id"]
        detail=self._svc_call(self.service.handoff_get,project_id,exchange_handoff_id)
        if detail.get("project_id")!=project_id:
            raise GenerationReturnError("跨项目交接不可绑定",code="CROSS_PROJECT_DENIED",status_code=404)
        if link["exchange_handoff_id"] is not None and link["exchange_handoff_id"]!=exchange_handoff_id:
            raise GenerationReturnError("该任务已绑定另一 exchange_handoff_id，拒绝换绑（错交接 ID）",
                code="HANDOFF_ID_MISMATCH",status_code=409)
        if detail.get("prompt_digest")!=link["prompt_digest"]:
            raise GenerationReturnError("03B 交接的 prompt_digest 与该 GenerationPlan 提示词不一致",
                code="EXCHANGE_HANDOFF_PROMPT_MISMATCH",status_code=409,
                details={"expected_prompt_digest":link["prompt_digest"],
                         "observed_prompt_digest":detail.get("prompt_digest")})
        if detail.get("schema_type")!=loads(link["target_schema_json"])["name"] or \
                detail.get("direction")!=link["direction"]:
            raise GenerationReturnError("03B 交接 schema/direction 与 GenerationPlan 不一致",
                code="EXCHANGE_HANDOFF_SCHEMA_MISMATCH",status_code=409)
        ex=detail.get("export") if isinstance(detail.get("export"),dict) else {}
        ex_name=ex.get("name") or ""
        expected_tag=GENERATION_BINDING_TAG_PREFIX+dhid
        if ex_name.startswith(GENERATION_BINDING_TAG_PREFIX) and ex_name!=expected_tag:
            raise GenerationReturnError("该 03B 交接包绑定标签属于另一执行任务",
                code="EXCHANGE_HANDOFF_TASK_MISMATCH",status_code=409,
                details={"expected_tag":expected_tag,"observed_name":ex_name})
        try:
            with self._connect(write=True) as db:
                db.execute("""UPDATE generation_links SET exchange_handoff_id=?,
                    state=CASE WHEN state IN ('ACCEPTED','COMPLETE') THEN state ELSE 'EXCHANGE_BOUND' END,
                    updated_at=? WHERE project_id=? AND run_id=? AND task_id=?""",
                    (exchange_handoff_id,self.clock(),project_id,run_id,task_id))
                self._append_history(db,project_id,run_id,task_id,
                    {"kind":"EXCHANGE_BOUND","at":self.clock(),"exchange_handoff_id":exchange_handoff_id})
        except _sqlite3.IntegrityError as exc:
            raise GenerationReturnError("该 03B 交接包已被同项目另一执行任务绑定，拒绝跨任务复用",
                code="EXCHANGE_HANDOFF_ALREADY_BOUND",status_code=409) from exc
        return self._svc_call(self.service.handoff_get,project_id,exchange_handoff_id)

    def export_prompt(self,project_id,run_id,task_id,*,confirmed=False,remote_key=None):
        """Export (or idempotently recover) the deterministic 03B prompt package for this task."""
        if confirmed is not True:
            raise GenerationReturnError("导出交接包需要显式确认 confirmed=True",
                code="CONFIRMATION_REQUIRED",status_code=400)
        link,t,h=self._require_link_and_handoffs(project_id,run_id,task_id,allow_export_on_demand=True)
        dhid=h["handoff_id"]
        pi=loads(link["plan_snapshot_json"])["prompt_input"]
        try:
            prompt_spec=self.service.handoff_prompt(project_id,"configure",pi["schema"],
                direction=pi.get("direction"),task_description=pi.get("task_description") or "",
                constraints=pi.get("constraints") or [],prompt_template=pi.get("prompt_template"))
            if prompt_spec["digest"]!=link["prompt_digest"]:
                raise GenerationReturnError("重算提示词摘要与持久绑定不一致",
                    code="PROMPT_DIGEST_MISMATCH",status_code=409)
            ex=self.service.handoff_export(project_id,prompt_spec,confirmed=True,
                request_key="exp-06e-"+dhid,
                name=GENERATION_BINDING_TAG_PREFIX+dhid,remote_key=remote_key,clock=self.clock)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise
        if ex.get("project_id")!=project_id or ex.get("name")!=GENERATION_BINDING_TAG_PREFIX+dhid:
            raise GenerationReturnError("导出回执的 project/name 绑定标签不匹配",
                code="EXCHANGE_HANDOFF_TASK_MISMATCH",status_code=409)
        self.bind_exchange_handoff(project_id,run_id,task_id,ex["handoff_id"],dag_handoff_id=dhid)
        prompt_file=self.download_prompt(project_id,run_id,task_id,file_name="PROMPT.md")
        notice=("文件夹交接包已导出；远程未同步（未配置 rclone 或未执行远程上传），可将 PROMPT.md 交给 Gemini 后回传目录。"
                if not ex.get("remote_synced") else ex.get("remote_sync_label"))
        return {"export":ex,"exchange_handoff_id":ex["handoff_id"],"handoff_id":ex["handoff_id"],
                "dag_handoff_id":dhid,"prompt_file":prompt_file,"remote_notice":notice,
                "paid_api_called":False,"private_seed_data_embedded":False}

    def download_prompt(self,project_id,run_id=None,task_id=None,*,exchange_handoff_id=None,file_name="PROMPT.md"):
        """Read an exported prompt package file and verify SHA-256 against export manifest."""
        if file_name not in ("PROMPT.md","schema.json","request-manifest.json"):
            raise GenerationReturnError("只允许下载交接包内的 PROMPT.md / schema.json / request-manifest.json",
                code="INVALID_DOWNLOAD_FILE",status_code=400)
        self.service.store.project(project_id)
        dhid=None
        if exchange_handoff_id is None:
            if run_id is None or task_id is None:
                raise GenerationReturnError("下载提示词需要 run_id+task_id 或 exchange_handoff_id",
                    code="INVALID_DOWNLOAD_INPUT",status_code=400)
            link=self._link_row(project_id,run_id,task_id)
            dhid=link["dag_handoff_id"]
            exchange_handoff_id=link["exchange_handoff_id"]
            if exchange_handoff_id is None and dhid is not None:
                return self._export_missing_download(project_id,run_id,task_id)
        detail=self._svc_call(self.service.handoff_get,project_id,exchange_handoff_id)
        if detail.get("project_id")!=project_id:
            raise GenerationReturnError("跨项目提示词不可下载",code="CROSS_PROJECT_DENIED",status_code=404)
        ex=detail.get("export") or {}
        entries={f["path"]:f for f in ex.get("files") or []}
        meta=entries.get(file_name)
        if meta is None:
            raise GenerationReturnError("交接包导出清单中无此文件",code="FILE_NOT_FOUND",status_code=404)
        path=self.root/"outbox"/project_id/exchange_handoff_id/file_name
        if not path.is_file() or path.is_symlink():
            raise GenerationReturnError("导出文件在磁盘上不存在或不是普通文件",
                code="PROMPT_FILE_MISSING",status_code=404)
        raw=path.read_bytes()
        sha=_hashlib.sha256(raw).hexdigest()
        if sha!=meta["sha256"] or len(raw)!=meta["bytes"]:
            raise GenerationReturnError("导出文件字节与清单 SHA-256 不符（可能被篡改）",
                code="PROMPT_FILE_DRIFT",status_code=409)
        return {"filename":file_name,"text":raw.decode("utf-8"),"bytes":len(raw),"sha256":sha,
                "sha256_verified":True,"handoff_id":exchange_handoff_id,"exchange_handoff_id":exchange_handoff_id,
                "dag_handoff_id":dhid,"relative_package_path":f"{project_id}/{exchange_handoff_id}/{file_name}",
                "remote_synced":bool(ex.get("remote_synced")),
                "remote_sync_state":ex.get("remote_sync_state"),"real_drive_verified":bool(ex.get("remote_sync",{}).get("real_drive_verified"))}

    def _export_missing_download(self,project_id,run_id,task_id):
        self.export_prompt(project_id,run_id,task_id,confirmed=True)
        return self.download_prompt(project_id,run_id,task_id,file_name="PROMPT.md")

    def preview_return(self,project_id,run_id,task_id,*,return_dir=None,source=None,selection=None,
                       note_text=None,readme_path=None,allow_bad_rows=False,exchange_handoff_id=None,
                       dag_handoff_id=None):
        """Preview selected return directory through 03B (never auto-accepts)."""
        link,t,h=self._require_link_and_handoffs(project_id,run_id,task_id,
            exchange_handoff_id=exchange_handoff_id,dag_handoff_id=dag_handoff_id)
        ehid=link["exchange_handoff_id"] or exchange_handoff_id
        if not ehid:
            raise GenerationReturnError("尚未导出/绑定 exchange_handoff_id",
                code="EXCHANGE_HANDOFF_NOT_BOUND",status_code=409)
        try:
            draft=self.service.handoff_preview(project_id,ehid,return_dir,
                source=source,selection=selection,note_text=note_text,
                readme_path=readme_path,allow_bad_rows=bool(allow_bad_rows),clock=self.clock)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise
        now=self.clock()
        with self._connect(write=True) as db:
            db.execute("UPDATE generation_links SET state=?,updated_at=? WHERE project_id=? AND run_id=? AND task_id=?",
                       ("RETURN_PREVIEWED" if draft.get("state")!="QUARANTINED" else "QUARANTINED",
                        now,project_id,run_id,task_id))
            self._append_history(db,project_id,run_id,task_id,{
                "kind":"RETURN_PREVIEWED","at":now,"exchange_handoff_id":ehid,
                "draft_id":draft.get("draft_id"),"mapping_revision":draft.get("mapping_revision"),
                "manifest_digest":draft.get("manifest_digest"),"draft_state":draft.get("state")})
        return draft

    def revise_mapping(self,project_id,run_id,task_id,*,mapping,expected_revision,
                       selection=None,allow_bad_rows=None,exchange_handoff_id=None,dag_handoff_id=None):
        link,t,h=self._require_link_and_handoffs(project_id,run_id,task_id,
            exchange_handoff_id=exchange_handoff_id,dag_handoff_id=dag_handoff_id)
        ehid=link["exchange_handoff_id"] or exchange_handoff_id
        if not ehid:
            raise GenerationReturnError("尚未绑定 exchange_handoff_id",
                code="EXCHANGE_HANDOFF_NOT_BOUND",status_code=409)
        try:
            draft=self.service.handoff_revise(project_id,ehid,mapping=mapping,
                expected_revision=expected_revision,selection=selection,allow_bad_rows=allow_bad_rows,
                clock=self.clock)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise
        now=self.clock()
        with self._connect(write=True) as db:
            db.execute("UPDATE generation_links SET state='MAPPING_REVISED',updated_at=? WHERE project_id=? AND run_id=? AND task_id=?",
                       (now,project_id,run_id,task_id))
            self._append_history(db,project_id,run_id,task_id,{
                "kind":"MAPPING_REVISED","at":now,"mapping_revision":draft.get("mapping_revision"),
                "draft_id":draft.get("draft_id"),"manifest_digest":draft.get("manifest_digest")})
        return draft

    def initiate_repair(self,project_id,run_id,task_id,*,code=None,reason=None,issues=None,
                        exchange_handoff_id=None,dag_handoff_id=None):
        """Generate deterministic Gemini repair prompt without auto-sending or leaving external wait."""
        link,t,h=self._require_link_and_handoffs(project_id,run_id,task_id,
            exchange_handoff_id=exchange_handoff_id,dag_handoff_id=dag_handoff_id)
        if t["status"]!="WAITING_EXTERNAL" or h["state"] not in ("PENDING",):
            raise GenerationReturnError("仅外部等待中的任务可发起本轮修复；已接收/终态任务需显式 retry 或新计划",
                code="TASK_NOT_WAITING_EXTERNAL",status_code=409,
                details={"task_status":t["status"],"handoff_state":h["state"]})
        ehid=link["exchange_handoff_id"] or exchange_handoff_id
        detail=self._svc_call(self.service.handoff_get,project_id,ehid) if ehid else None
        draft=detail.get("active_draft") if detail else None
        ts=loads(link["target_schema_json"])
        pv=loads(link["plan_snapshot_json"])
        observed=draft.get("observed_columns") if draft else []
        use_code=code or (draft.get("quarantine") or {}).get("code") or (
            "MAPPING_OR_FIELD_DIFF_REPAIR" if draft else "AWAITING_EXTERNAL_RETURN")
        if draft is not None and draft.get("repair_prompt") and not code and not reason and issues is None:
            use_reason=draft.get("verification",{}).get("issues",[{}])[0].get("detail") or "按当前映射复核失败项修复回传数据包"
        else:
            use_reason=reason or "外部回传字段/清单差异需要修复或尚未完成符合 schema 的回传，请在干净新目录重新交付。"
        use_issues=list(issues) if issues is not None else (
            (draft.get("verification") or {}).get("issues",[]) if draft else [
                {"code":"EXPECTED_REQUIRED_FIELDS","detail":"必填字段："+", ".join(ts["required"]),
                 "fields":list(ts["required"])}])
        drift={"task_id":task_id,"dag_handoff_id":h["handoff_id"],"mapping_revision":draft.get("mapping_revision") if draft else 0,
               "manifest_diff_state":(draft.get("manifest_diff") or {}).get("state") if draft else "NOT_PREVIEWED"}
        if draft and draft.get("repair_prompt") and not code and not reason and issues is None:
            repair_prompt=draft["repair_prompt"]
        else:
            repair_prompt=_generate_repair_prompt(project_id=project_id,handoff_id=ehid or link["plan_digest"][:18],
                code=use_code,reason=use_reason,schema_norm=ts,drift=drift,issues=use_issues,
                observed_columns=observed,previous_prompt=None)
        now=self.clock()
        run_row=self.service.store.run(run_id)
        current_t=next((x["status"] for x in self.service.store.dag_tasks(run_id) if x["task_id"]==task_id),None)
        repair_rec={
            "kind":"REPAIR_REQUESTED","at":now,"code":use_code,"reason":use_reason,
            "exchange_handoff_id":ehid,"dag_handoff_id":h["handoff_id"],
            "mapping_revision":draft.get("mapping_revision") if draft else 0,
            "run_state_observed":run_row["state"],
        }
        with self._connect(write=True) as db:
            cnt_row=db.execute("SELECT repair_count FROM generation_links WHERE project_id=? AND run_id=? AND task_id=?",
                               (project_id,run_id,task_id)).fetchone()
            cnt=int(cnt_row["repair_count"])+1
            db.execute("""UPDATE generation_links SET last_repair_json=?,repair_count=?,state='REPAIR_REQUESTED',
                          updated_at=? WHERE project_id=? AND run_id=? AND task_id=?""",
                       (canonical(repair_rec).decode(),cnt,now,project_id,run_id,task_id))
            self._append_history(db,project_id,run_id,task_id,repair_rec)
        return {
            "schema":GENERATION_RETURN_SCHEMA,"project_id":project_id,"run_id":run_id,"task_id":task_id,
            "dag_handoff_id":h["handoff_id"],"exchange_handoff_id":ehid,"handoff_id":ehid,
            "code":use_code,"reason":use_reason,"repair_prompt":repair_prompt,
            "filename":f"repair-{ehid or dhid_short(h['handoff_id'])}.md",
            "repair_count":cnt,"run_state":run_row["state"],
            "task_status":current_t,
            "external_wait_held":run_row["state"]=="WAITING_EXTERNAL",
            "execution_slot_released":run_row["owner"] is None,
            "gpu_lease_held":False,"auto_sent_to_gemini":False,"uploaded_to_drive":False,
            "paid_api_called":False,"training_authorized":False,
        }

    def _draft_expiry_and_staleness(self,project_id,link,ehid,*,mapping_revision,
                                   draft_digest=None,draft_id=None,manifest_digest=None,detail=None):
        detail=detail or self._svc_call(self.service.handoff_get,project_id,ehid)
        gate=evaluate_draft_acceptance_gate(
            (detail or {}).get("active_draft"),detail,project_id=project_id,handoff_id=ehid,
            now_epoch=self.clock(),draft_ttl_seconds=int(link["draft_ttl_seconds"]),
            mapping_revision=mapping_revision,draft_id=draft_id,draft_digest=draft_digest,
            manifest_digest=manifest_digest,target_schema=loads(link["target_schema_json"]))
        if not gate["ok"]:
            raise GenerationReturnError(gate["message"],code=gate["code"],
                status_code=gate["status_code"],repair_prompt=gate["repair_prompt"],
                details={"current_mapping_revision":gate["current_mapping_revision"],
                         "draft_ttl_seconds":int(link["draft_ttl_seconds"])})
        active=detail["active_draft"]
        return active,gate["expires_at_epoch"]

    def accept(self,project_id,run_id,task_id,return_manifest=None,*,confirmed=False,
               request_key=None,exchange_handoff_id=None,dag_handoff_id=None,return_dir=None,
               draft_digest=None,draft_id=None,mapping_revision=None,manifest_digest=None,
               name=None,license=None,background=False,supervise_remaining=True):
        """GenerationPlan + ReturnManifest -> 03A DatasetRevision + 06A external receipt commit.

        `return_manifest` may be:
          - a 03B MappingDraft dict (`xmodel.r6.mapping-draft.v1`), or
          - an explicit ref dict `{mapping_revision, manifest_digest, draft_id?, draft_digest?}`, or
          - a Gemini `manifest.json` object (`handoffId`, `files`, ...) with `return_dir` to preview, or omitted when `return_dir` is given.

        Always re-verifies binding, project, handoff IDs, latest mapping_revision,
        draft_digest/draft_id, draft TTL, and 03B live directory bytes before creating
        or reusing a DatasetRevision and committing it to the 06A external task.
        """
        if confirmed is not True:
            raise GenerationReturnError("接收回传必须显式 confirmed=True",
                code="CONFIRMATION_REQUIRED",status_code=400)
        link,t,h=self._require_link_and_handoffs(project_id,run_id,task_id,
            exchange_handoff_id=exchange_handoff_id,dag_handoff_id=dag_handoff_id)
        ehid=link["exchange_handoff_id"] or exchange_handoff_id
        rm=return_manifest if isinstance(return_manifest,dict) else {}

        # Wrong handoff IDs inside ReturnManifest are rejected before any accept write.
        rm_hid=rm.get("handoff_id") or rm.get("handoffId")
        if rm_hid is not None and (not ehid or rm_hid!=ehid):
            raise GenerationReturnError("ReturnManifest 的 handoffId 与任务绑定的 exchange_handoff_id 不一致（错交接 ID）",
                code="HANDOFF_ID_MISMATCH",status_code=409,
                details={"expected_handoff_id":ehid,"manifest_handoff_id":rm_hid})
        rm_pid=rm.get("projectId") or rm.get("project_id")
        if rm_pid is not None and rm_pid!=project_id:
            raise GenerationReturnError("ReturnManifest 的 projectId 属于其他项目，已隔离",
                code="CROSS_PROJECT_DENIED",status_code=404,
                details={"expected_project_id":project_id,"manifest_project_id":rm_pid})

        # Idempotent shortcut for an already-accepted 06A task: fall through to strict
        # checks only when caller supplied explicit refs or a fresh mapping draft.
        explicit_mr=rm.get("mapping_revision")
        if explicit_mr is None:explicit_mr=mapping_revision
        explicit_md=rm.get("manifest_digest")
        if explicit_md is None:explicit_md=manifest_digest
        explicit_did=rm.get("draft_id") if rm.get("draft_id") is not None else draft_id
        explicit_ddg=rm.get("draft_digest") if rm.get("draft_digest") is not None else draft_digest

        is_mapping_draft=rm.get("schema")=="xmodel.r6.mapping-draft.v1"
        if is_mapping_draft:
            if rm.get("project_id")!=project_id or rm.get("handoff_id")!=ehid:
                raise GenerationReturnError("MappingDraft 与 project/handoff 绑定不匹配",
                    code="HANDOFF_ID_MISMATCH",status_code=409)
            explicit_mr=rm.get("mapping_revision")
            explicit_md=rm.get("manifest_digest")
            explicit_did=rm.get("draft_id")
            explicit_ddg=rm.get("draft_digest")
        elif explicit_mr is None and explicit_md is None:
            # Raw ReturnManifest (`manifest.json` object) or return_dir: preview through 03B first.
            if not return_dir:
                raise GenerationReturnError("按原始 ReturnManifest 接收需要 return_dir（或先传入 MappingDraft/草案引用）",
                    code="RETURN_DIR_REQUIRED",status_code=400)
            draft=self.preview_return(project_id,run_id,task_id,return_dir=return_dir,
                                      exchange_handoff_id=ehid)
            explicit_mr=draft["mapping_revision"]
            explicit_md=draft["manifest_digest"]
            explicit_did=draft["draft_id"]
            explicit_ddg=draft["draft_digest"]

        link=self._link_row(project_id,run_id,task_id)
        detail=self._svc_call(self.service.handoff_get,project_id,ehid) if ehid else None
        if not ehid or detail is None:
            raise GenerationReturnError("未绑定 exchange_handoff_id",code="EXCHANGE_HANDOFF_NOT_BOUND",status_code=409)
        if type(explicit_mr) is not int or explicit_mr<1:
            raise GenerationReturnError("mapping_revision 必须为正整数",
                code="INVALID_MAPPING_REVISION",status_code=400)
        active,expires_at=self._draft_expiry_and_staleness(
            project_id,link,ehid,mapping_revision=explicit_mr,manifest_digest=explicit_md,
            draft_digest=explicit_ddg,draft_id=explicit_did,detail=detail)

        if request_key is None:
            request_key="06e-acc-"+digest({"project_id":project_id,"handoff_id":ehid,
                                           "draft_digest":active["draft_digest"]})[:40]
        acc=self._svc_call(self.service.handoff_accept,project_id,ehid,
            manifest_digest=active["manifest_digest"],mapping_revision=int(active["mapping_revision"]),
            confirmed=True,request_key=request_key,name=name,license=license,clock=self.clock)

        # Verify the immutable 03A DatasetRevision is durably readable by ID + revision.
        dataset_detail=self._svc_call(self.service.dataset_revision_detail,
            project_id,acc["dataset_id"],revision=acc["dataset_revision"])
        dref=acc["dataset_ref"]
        if dataset_detail.get("ref",{}).get("digest")!=dref.get("digest") or \
                dref.get("project_id")!=project_id or dref.get("revision")!=acc["dataset_revision"]:
            raise GenerationReturnError("03A DatasetRevision 持久读取与接收回执不一致",
                code="DATASET_REVISION_VERIFY_FAILED",status_code=409)

        payload={
            "schema":GENERATION_TASK_OUTPUT_SCHEMA,
            "dataset_ref":dref,"dataset_id":acc["dataset_id"],
            "dataset_revision":int(acc["dataset_revision"]),
            "acceptance_id":acc["acceptance_id"],"content_digest":acc["content_digest"],
            "rows":int(acc["dataset"]["rows"]),"valid_rows":int(acc["dataset"]["valid_rows"]),
            "bad_row_count":int(acc["dataset"]["bad_row_count"]),
            "data_admission":acc["data_admission"],"role":"FIT",
            "exchange_handoff_id":ehid,
            "return_manifest_digest":active["manifest_digest"],
            "mapping_revision":int(acc["mapping_revision"]),
            "draft_digest":active["draft_digest"],
            "generation_plan_digest":link["plan_digest"],
        }
        try:
            prev=self.service.dag_handoff_preview(project_id,run_id,task_id,
                manifest_digest=active["manifest_digest"],
                mapping_revision=int(acc["mapping_revision"]),payload=payload)
            dag_acc=self.service.dag_handoff_accept(project_id,run_id,task_id,
                preview_digest=prev["preview_digest"],manifest_digest=active["manifest_digest"],
                mapping_revision=int(acc["mapping_revision"]),payload=payload,background=bool(background))
            if dag_acc.get("state")=="QUEUED" and not background and supervise_remaining:
                self.service.supervise_dag_run(run_id)
        except Exception as exc:
            err=_gr_error(exc)
            if err is not None:raise err from exc
            raise

        final_run=self.service.dag_run_status(project_id,run_id)
        now=self.clock()
        with self._connect(write=True) as db:
            db.execute("""UPDATE generation_links SET last_accept_json=?,state=?,updated_at=?
                          WHERE project_id=? AND run_id=? AND task_id=?""",
                       (canonical(acc).decode(),"ACCEPTED",now,project_id,run_id,task_id))
            self._append_history(db,project_id,run_id,task_id,{
                "kind":"RETURN_ACCEPTED","at":now,"acceptance_id":acc["acceptance_id"],
                "dataset_id":acc["dataset_id"],"dataset_revision":acc["dataset_revision"],
                "dataset_digest":dref["digest"],"duplicate":bool(dag_acc.get("duplicate"))})

        plan_id=final_run.get("plan_revision_id") or final_run.get("plan_id")
        slots=self.slot_and_gpu_status(run_id)
        out={
            "schema":GENERATION_RETURN_SCHEMA,"version":GENERATION_RETURN_VERSION,
            "path":"external","project_id":project_id,"run_id":run_id,"task_id":task_id,
            "dag_handoff_id":h["handoff_id"],"exchange_handoff_id":ehid,"handoff_id":ehid,
            "generation_plan":{k:loads(link["plan_snapshot_json"])[k]
                               for k in ("plan_digest","plan_id","plan_type","generation_kind","method","direction")},
            "return_manifest":{
                "manifest_digest":active["manifest_digest"],
                "manifest_json_sha256":(active.get("manifest_diff") or {}).get("manifest_sha256"),
                "mapping_revision":int(acc["mapping_revision"]),
                "draft_id":active["draft_id"],"draft_digest":active["draft_digest"],
                "expires_at_epoch":expires_at,
            },
            "dataset_ref":dref,"dataset":acc["dataset"],
            "dataset_id":acc["dataset_id"],"dataset_revision":int(acc["dataset_revision"]),
            "dataset_detail_scope":dataset_detail.get("scope"),
            "acceptance":{"acceptance_id":acc["acceptance_id"],"content_digest":acc["content_digest"],
                          "idempotent_replay":bool(acc.get("idempotent_replay"))},
            "field_diff":acc.get("field_diff"),"mapping_diff":acc.get("mapping_diff"),
            "handoff_state":self.service.store.dag_handoff(h["handoff_id"])["state"],
            "run_state":final_run.get("state"),"run_state_after_accept":dag_acc.get("state"),
            "duplicate":bool(dag_acc.get("duplicate")),
            "committed":bool(dag_acc.get("committed")) and not bool(dag_acc.get("duplicate")),
            "idempotent_replay":bool(acc.get("idempotent_replay")) or bool(dag_acc.get("duplicate")),
            "links":_execution_links(project_id,plan_id,run_id,task_id,
                dag_handoff_id=h["handoff_id"],exchange_handoff_id=ehid,
                dataset_id=acc["dataset_id"],dataset_revision=acc["dataset_revision"]),
            "slot_and_gpu":slots,
            "remote_synced":bool(acc.get("remote_synced")),
            "remote_sync_state":acc.get("remote_sync_state"),
            "remote_sync_label":acc.get("remote_sync_label"),
            "real_drive_verified":bool((acc.get("remote_sync") or {}).get("real_drive_verified")),
            "data_admission":acc.get("data_admission"),"role":"FIT",
            "training_authorized":False,"runnable":False,"download_authorized":False,
        }
        return out

    def slot_and_gpu_status(self,run_id):
        """Live SQLite lease/run-slot facts for a DAG run (never touches CUDA)."""
        row=self.service.store.run(run_id)
        with self.service.store._db() as db:
            active_total=db.execute("SELECT COUNT(*) c FROM device_leases WHERE run_id=? AND state='ACTIVE'",
                                    (run_id,)).fetchone()["c"]
            active_gpu=db.execute("SELECT COUNT(*) c FROM device_leases WHERE run_id=? AND state='ACTIVE' AND resource_kind='gpu'",
                                  (run_id,)).fetchone()["c"]
            active_cpu=db.execute("SELECT COUNT(*) c FROM device_leases WHERE run_id=? AND state='ACTIVE' AND resource_kind='cpu'",
                                  (run_id,)).fetchone()["c"]
            running_jobs=db.execute("SELECT COUNT(*) c FROM job_queue WHERE run_id=? AND state='RUNNING'",
                                    (run_id,)).fetchone()["c"]
            active_external=db.execute("SELECT COUNT(*) c FROM dag_tasks WHERE run_id=? AND status='WAITING_EXTERNAL'",
                                       (run_id,)).fetchone()["c"]
        owner=row.get("owner")
        expires=row.get("expires")
        return {
            "run_state":row["state"],"run_owner":owner,"run_expires":expires,
            "active_lease_count":int(active_total),"active_cpu_lease_count":int(active_cpu),
            "active_gpu_lease_count":int(active_gpu),"running_job_count":int(running_jobs),
            "waiting_external_task_count":int(active_external),
            "execution_slot_released":owner is None and int(active_total)==0 and int(running_jobs)==0,
            "holds_gpu":int(active_gpu)>0,"gpu_allocated":False,"cuda_context_resident":False,
            "evidence_basis":"SQLite runs/job_queue/device_leases state (no CUDA probe)",
        }

    def status(self,project_id,run_id,task_id,*,exchange_handoff_id=None,recover=False):
        """Unified read model; recover=True or explicit exchange_handoff_id triggers real rebind."""
        self.service.store.project(project_id)
        link=self._link_row(project_id,run_id,task_id,required=False)
        if link is None and (recover or exchange_handoff_id is not None):
            self.recover_binding(project_id,run_id,task_id,exchange_handoff_id=exchange_handoff_id)
            link=self._link_row(project_id,run_id,task_id,required=True)
        elif link is not None and exchange_handoff_id is not None and link["exchange_handoff_id"] is None:
            self.bind_exchange_handoff(project_id,run_id,task_id,exchange_handoff_id)
            link=self._link_row(project_id,run_id,task_id,required=True)
        if link is None:
            self._assert_run_project(project_id,run_id)
            raise GenerationReturnError(
                "未找到 06E 生成回传绑定；dispatch 后崩溃窗口可调用 recover_binding(project_id, run_id, task_id) 恢复，"
                "或显式向 status 传 recover=True（有 exchange_handoff_id 时亦可一并传入完成核验绑定）",
                code="GENERATION_LINK_NOT_FOUND",status_code=404,
                details={"recovery_method":"recover_binding","recovery_arguments":["project_id","run_id","task_id"],
                         "recover_via_status_param":"recover=True"})
        run_row=self.service.store.run(run_id)
        dag_view=self.service.dag_run_status(project_id,run_id)
        tasks=self.service.store.dag_tasks(run_id)
        t=next((x for x in tasks if x["task_id"]==task_id),None)
        dhid=link["dag_handoff_id"] or (t.get("handoff_id") if t else None)
        dag_ho=None
        if dhid:
            raw_h=self.service.store.dag_handoff(dhid)
            if raw_h is not None and raw_h["project_id"]==project_id:
                dag_ho=self.service.dag_handoff_detail(project_id,dhid)
        ehid=exchange_handoff_id or link["exchange_handoff_id"]
        if exchange_handoff_id and link["exchange_handoff_id"] and exchange_handoff_id!=link["exchange_handoff_id"]:
            raise GenerationReturnError("传入 exchange_handoff_id 与持久绑定不符（错交接 ID）",
                code="HANDOFF_ID_MISMATCH",status_code=409)
        exchange_detail=None
        if ehid:
            exchange_detail=self._svc_call(self.service.handoff_get,project_id,ehid)
        plan_snapshot=loads(link["plan_snapshot_json"])
        ts=loads(link["target_schema_json"])
        active_draft=exchange_detail.get("active_draft") if exchange_detail else None
        repair_prompt=(active_draft.get("repair_prompt") if active_draft else None) or (
            exchange_detail.get("repair_prompt") if exchange_detail else None)
        last_repair=loads(link["last_repair_json"]) if link["last_repair_json"] else None
        last_accept=loads(link["last_accept_json"]) if link["last_accept_json"] else None
        plan_id=dag_view.get("plan_revision_id") or dag_view.get("plan_id")
        dataset_id=last_accept.get("dataset_id") if last_accept else (
            exchange_detail.get("dataset_ref",{}).get("id") if exchange_detail and exchange_detail.get("dataset_ref") else None)
        dataset_rev=last_accept.get("dataset_revision") if last_accept else (
            exchange_detail.get("dataset_ref",{}).get("revision") if exchange_detail and exchange_detail.get("dataset_ref") else None)
        slots=self.slot_and_gpu_status(run_id)
        expires_at=None
        if active_draft:
            ce=_parse_iso_epoch(active_draft.get("created_at"))
            if ce is not None:expires_at=ce+int(link["draft_ttl_seconds"])
        state_label=link["state"]
        if last_accept is not None or (dag_ho and dag_ho.get("state")=="ACCEPTED"):
            state_label="ACCEPTED"
        return {
            "schema":GENERATION_RETURN_SCHEMA,"version":GENERATION_RETURN_VERSION,
            "path":"external","project_id":project_id,"run_id":run_id,"task_id":task_id,
            "dag_handoff_id":dhid,"exchange_handoff_id":ehid,"handoff_id":ehid,
            "binding_state":state_label,
            "draft_ttl_seconds":int(link["draft_ttl_seconds"]),"draft_expires_at_epoch":expires_at,
            "repair_count":int(link["repair_count"]),"last_repair":last_repair,"last_accept":last_accept,
            "generation_plan":{k:plan_snapshot[k] for k in
                ("plan_digest","plan_id","plan_type","generation_kind","method","direction","count","namespace")},
            "target_schema":ts,"prompt_digest":link["prompt_digest"],
            "prompt_input":plan_snapshot["prompt_input"],
            "run":{"id":run_row["id"],"run_id":run_id,"project_id":project_id,"state":run_row["state"],
                   "plan_id":plan_id,"plan_digest":dag_view.get("plan_digest"),
                   "park_reason":dag_view.get("park_reason"),"terminal":dag_view.get("terminal")},
            "run_state":run_row["state"],"run_state_detail":run_row.get("detail"),
            "task_status":t["status"] if t else None,
            "external_waiting":t["status"]=="WAITING_EXTERNAL" if t else False,
            "dag_handoff":dag_ho,"exchange_handoff":exchange_detail,
            "active_draft":active_draft,"field_diff":active_draft.get("field_diff") if active_draft else None,
            "mapping_diff":active_draft.get("mapping_diff") if active_draft else None,
            "repair_prompt":repair_prompt,
            "dataset_ref":last_accept.get("dataset_ref") if last_accept else (
                exchange_detail.get("dataset_ref") if exchange_detail else None),
            "links":_execution_links(project_id,plan_id,run_id,task_id,dag_handoff_id=dhid,
                exchange_handoff_id=ehid,dataset_id=dataset_id,dataset_revision=dataset_rev),
            "slot_and_gpu":slots,"training_authorized":False,"runnable":False,"data_admission":"UNKNOWN",
        }


def dhid_short(dhid):
    return str(dhid)[:12]


def verify_exchange_binding_for_dag_handoff(*,project_id,dag_handoff,exchange_detail):
    """Pure binding guard linking one 06A external handoff to one 03B exchange handoff.

    Mirrors `verifyExchangeBindingForDagHandoff` in apps/web/src/exchange/generationTypes.ts.
    Browser HTTP flow uses `name == "06E:<dag_handoff_id>"` + prompt_digest + project/schema
    binding because it relies on stock 03B/06A HTTP routes (no bridge sidecar needed).
    """
    if not isinstance(dag_handoff,dict) or not isinstance(exchange_detail,dict):
        return {"ok":False,"code":"INVALID_BINDING_INPUT","message":"交接记录对象缺失"}
    if dag_handoff.get("project_id")!=project_id:
        return {"ok":False,"code":"CROSS_PROJECT_DENIED","message":"06A 交接不属于当前项目"}
    cursor=dag_handoff.get("cursor") if isinstance(dag_handoff.get("cursor"),dict) else {}
    contract=cursor.get("handoff_contract") if isinstance(cursor.get("handoff_contract"),dict) else {}
    channel=dag_handoff.get("channel") or contract.get("channel")
    if channel!=GENERATION_HANDOFF_CHANNEL or not contract:
        return {"ok":False,"code":"NOT_GENERATION_EXCHANGE_TASK",
                "message":"该任务不是 gemini_exchange 生成回传外部节点"}
    dhid=dag_handoff.get("handoff_id")
    if exchange_detail.get("project_id")!=project_id:
        return {"ok":False,"code":"CROSS_PROJECT_DENIED","message":"03B 交接属于其他项目，拒绝跨项目绑定"}
    if exchange_detail.get("prompt_digest")!=contract.get("prompt_digest"):
        return {"ok":False,"code":"EXCHANGE_HANDOFF_PROMPT_MISMATCH",
                "message":"03B 交接 prompt_digest 与该任务的 GenerationPlan 提示词不一致"}
    ex=exchange_detail.get("export") if isinstance(exchange_detail.get("export"),dict) else {}
    expected_name=GENERATION_BINDING_TAG_PREFIX+str(dhid)
    if ex.get("name")!=expected_name:
        return {"ok":False,"code":"EXCHANGE_HANDOFF_TASK_MISMATCH",
                "message":"该 03B 交接包不是为本 06A 外部任务导出的（绑定标签不匹配）"}
    if exchange_detail.get("schema_type")!=contract.get("schema_type") or \
            exchange_detail.get("direction")!=contract.get("direction"):
        return {"ok":False,"code":"EXCHANGE_HANDOFF_SCHEMA_MISMATCH",
                "message":"03B 交接 schema/direction 与任务契约不一致"}
    return {"ok":True,"code":None,"message":"绑定校验通过","contract":contract,
            "exchange_handoff_id":exchange_detail.get("handoff_id"),"dag_handoff_id":dhid}


def _sidecar_links_for_exchange(service, handoff_id):
    """Read-only sidecar generation_links lookup by exchange_handoff_id (no DB creation)."""
    bridge_db=_Path(service.root)/"generation-exchange"/"bridge.sqlite3"
    if not bridge_db.is_file():
        return []
    db=_sqlite3.connect(str(bridge_db),timeout=10)
    try:
        db.row_factory=_sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        try:
            rows=db.execute("SELECT * FROM generation_links WHERE exchange_handoff_id=?",
                            (handoff_id,)).fetchall()
        except _sqlite3.OperationalError:
            return []
        return [dict(r) for r in rows]
    finally:
        db.close()


def _sidecar_task_link(service, project_id, run_id, task_id):
    bridge_db=_Path(service.root)/"generation-exchange"/"bridge.sqlite3"
    if not bridge_db.is_file():
        return None
    db=_sqlite3.connect(str(bridge_db),timeout=10)
    try:
        db.row_factory=_sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        try:
            row=db.execute(
                "SELECT * FROM generation_links WHERE project_id=? AND run_id=? AND task_id=?",
                (project_id,run_id,task_id)).fetchone()
        except _sqlite3.OperationalError:
            return None
        return dict(row) if row is not None else None
    finally:
        db.close()


def _run_stock_draft_gate(detail, project_id, handoff_id, *, draft_ttl_seconds,
                          mapping_revision, manifest_digest, clock, target_schema=None):
    now_epoch=float(clock() if callable(clock) else _time.time())
    ttl=int(draft_ttl_seconds)
    gate=evaluate_draft_acceptance_gate(
        detail.get("active_draft"),detail,project_id=project_id,handoff_id=handoff_id,
        now_epoch=now_epoch,draft_ttl_seconds=ttl,mapping_revision=mapping_revision,
        manifest_digest=manifest_digest,target_schema=target_schema)
    if not gate["ok"]:
        raise GenerationReturnError(
            gate["message"],code=gate["code"],status_code=gate["status_code"],
            repair_prompt=gate["repair_prompt"],
            details={"current_mapping_revision":gate["current_mapping_revision"],
                     "draft_ttl_seconds":ttl,"expires_at_epoch":gate.get("expires_at_epoch")})


def _stock_prior_acceptance_matches(service, project_id, request_key, *,
                                    manifest_digest, mapping_revision, license, name):
    """True when (project_id, request_key) already committed with identical payload (03B replay)."""
    if not isinstance(request_key,str) or not request_key:
        return False
    ledger=_Path(service.root)/"handoff-ledger.sqlite3"
    if not ledger.is_file():
        return False
    expected=digest({"manifest_digest":manifest_digest,"mapping_revision":mapping_revision,
                     "license":license,"name":name})
    db=_sqlite3.connect(str(ledger),timeout=10)
    try:
        db.row_factory=_sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        try:
            row=db.execute("SELECT payload_digest FROM acceptances WHERE project_id=? AND request_key=? LIMIT 1",
                           (project_id,request_key)).fetchone()
        except _sqlite3.OperationalError:
            return False
        return row is not None and row["payload_digest"]==expected
    finally:
        db.close()


def enforce_stock_exchange_accept_gate(service, project_id, handoff_id, *,
                                       manifest_digest, mapping_revision,
                                       confirmed, clock=None, request_key=None,
                                       license=None, name=None):
    """Server-authoritative 06E TTL, `06E:` label-binding and project gate on stock 03B accept.

    Pure 03B handoffs (neither `06E:`-tagged nor recorded in sidecar generation_links)
    are untouched -> 03B behavior is fully preserved. Tagged or sidecar-bound 06E
    exchange handoffs cannot bypass TTL/binding/project checks by calling stock
    `/handoffs/accept` directly (or by binding via custom label and later renaming).
    Basic input-shape validation is delegated to accept_return so 03B validation
    ordering/envelopes for malformed requests stay unchanged.
    """
    if confirmed is not True or type(mapping_revision) is not int or mapping_revision<1:
        return
    if not isinstance(manifest_digest,str) or not _is_sha256_hex(manifest_digest):
        return

    # Raises HandoffError exactly like before when handoff is missing / cross-project
    # under path project_id (preserves existing 03B cross-project HTTP envelope).
    detail=service.handoff_get(project_id,handoff_id)
    ex=detail.get("export") if isinstance(detail.get("export"),dict) else {}
    ex_name=ex.get("name") if isinstance(ex.get("name"),str) else ""
    is_tagged=ex_name.startswith(GENERATION_BINDING_TAG_PREFIX)
    links=_sidecar_links_for_exchange(service,handoff_id)
    if not is_tagged and not links:
        return
    replay_of_committed=_stock_prior_acceptance_matches(
        service,project_id,request_key,manifest_digest=manifest_digest,
        mapping_revision=mapping_revision,license=license,name=name)

    if is_tagged:
        dhid=ex_name[len(GENERATION_BINDING_TAG_PREFIX):]
        dag_h=service.store.dag_handoff(dhid) if dhid else None
        if dag_h is None:
            raise GenerationReturnError(
                "06E 绑定标签对应的 06A 外部交接不存在，拒绝接收",
                code="EXCHANGE_HANDOFF_TASK_MISMATCH",status_code=409,
                details={"observed_name":ex_name})
        if dag_h.get("project_id")!=project_id:
            raise GenerationReturnError(
                "06E 绑定标签对应的任务属于其他项目，拒绝跨项目接收",
                code="CROSS_PROJECT_DENIED",status_code=404,
                details={"expected_project_id":project_id})
        check=verify_exchange_binding_for_dag_handoff(
            project_id=project_id,dag_handoff=dag_h,exchange_detail=detail)
        if not check["ok"]:
            code=check.get("code") or "EXCHANGE_HANDOFF_TASK_MISMATCH"
            raise GenerationReturnError(
                check.get("message") or "06E 交接绑定校验未通过",code=code,
                status_code=404 if code=="CROSS_PROJECT_DENIED" else 409,
                details={"dag_handoff_id":dhid,"exchange_handoff_id":handoff_id})
        for lk in links:
            if lk.get("project_id")!=project_id:
                raise GenerationReturnError(
                    "该 exchange 交接的侧车绑定属于其他项目",code="CROSS_PROJECT_DENIED",
                    status_code=404,details={"dag_handoff_id":dhid})
            if lk.get("dag_handoff_id") not in (None,dhid):
                raise GenerationReturnError(
                    "该 exchange 交接已绑定另一 06A 任务，拒绝跨任务复用",
                    code="EXCHANGE_HANDOFF_ALREADY_BOUND",status_code=409)
        task_link=_sidecar_task_link(service,project_id,dag_h.get("run_id"),dag_h.get("task_id"))
        if task_link is not None:
            if task_link.get("exchange_handoff_id") is not None and task_link["exchange_handoff_id"]!=handoff_id:
                raise GenerationReturnError(
                    "该任务已绑定另一 exchange_handoff_id，拒绝换绑（错交接 ID）",
                    code="HANDOFF_ID_MISMATCH",status_code=409)
            if task_link.get("dag_handoff_id") is not None and task_link["dag_handoff_id"]!=dhid:
                raise GenerationReturnError(
                    "侧车绑定 dag_handoff_id 与交接标签不一致",code="DAG_HANDOFF_ID_MISMATCH",status_code=409)
        contract=check["contract"]
        ttl_raw=contract.get("draft_ttl_seconds") or (task_link.get("draft_ttl_seconds") if task_link else None) or DEFAULT_DRAFT_TTL_SECONDS
        target_schema=None
        if task_link is not None:
            try: target_schema=loads(task_link["target_schema_json"])
            except Exception: target_schema=None
        if not replay_of_committed:
            _run_stock_draft_gate(
                detail,project_id,handoff_id,draft_ttl_seconds=int(ttl_raw),
                mapping_revision=mapping_revision,manifest_digest=manifest_digest,clock=clock,
                target_schema=target_schema if isinstance(target_schema,dict) else None)
        return

    # Custom-named handoff explicitly bound via sidecar bind_exchange_handoff:
    # non-06E: names are allowed there, but prompt/schema/direction/project/TTL are not.
    lk=links[0]
    if lk.get("project_id")!=project_id:
        raise GenerationReturnError("该 exchange 交接绑定属于其他项目，拒绝跨项目接收",
            code="CROSS_PROJECT_DENIED",status_code=404)
    dag_h=None
    if lk.get("dag_handoff_id"):
        dag_h=service.store.dag_handoff(lk["dag_handoff_id"])
    if dag_h is None and lk.get("run_id"):
        candidates=service.store.dag_handoffs(lk["run_id"],task_id=lk["task_id"])
        dag_h=next((h for h in candidates if h.get("project_id")==project_id),None)
    if dag_h is None or dag_h.get("project_id")!=project_id:
        raise GenerationReturnError("exchange 交接关联的 06A 外部任务不存在或不属于当前项目",
            code="HANDOFF_ID_MISMATCH",status_code=409)
    if detail.get("prompt_digest")!=lk.get("prompt_digest"):
        raise GenerationReturnError("03B 交接的 prompt_digest 与该 GenerationPlan 提示词不一致",
            code="EXCHANGE_HANDOFF_PROMPT_MISMATCH",status_code=409)
    ts=None
    try: ts=loads(lk["target_schema_json"])
    except Exception: ts=None
    if (isinstance(ts,dict) and detail.get("schema_type")!=ts.get("name")) or \
            detail.get("direction")!=lk.get("direction"):
        raise GenerationReturnError("03B 交接 schema/direction 与 GenerationPlan 不一致",
            code="EXCHANGE_HANDOFF_SCHEMA_MISMATCH",status_code=409)
    cursor=dag_h.get("cursor") if isinstance(dag_h.get("cursor"),dict) else {}
    contract=cursor.get("handoff_contract") if isinstance(cursor.get("handoff_contract"),dict) else {}
    ttl_raw=contract.get("draft_ttl_seconds") or lk.get("draft_ttl_seconds") or DEFAULT_DRAFT_TTL_SECONDS
    if not replay_of_committed:
        _run_stock_draft_gate(
            detail,project_id,handoff_id,draft_ttl_seconds=int(ttl_raw),
            mapping_revision=mapping_revision,manifest_digest=manifest_digest,clock=clock,
            target_schema=ts if isinstance(ts,dict) else None)


def _is_sha256_hex(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def release_generation_gpu_for_external_wait(lease_manager,job_id,owner,generation,*,cursor):
    """Seal cursor FIRST then release a 07B GPU/CPU lease into WAITING_EXTERNAL.

    Uses 07B DeviceLeaseManager.wait_external; never touches CUDA or kills processes.
    """
    if callable(cursor):
        seal_fn=cursor
    elif isinstance(cursor,(str,dict)) and (not isinstance(cursor,str) or cursor):
        seal_fn=lambda:cursor
    else:
        raise GenerationReturnError("外部等待必须提供非空 cursor 才能封存并释放租约",
            code="CURSOR_REQUIRED",status_code=400)
    before=lease_manager.get_active_lease(job_id=job_id)
    active_before=before is not None and before.get("state")=="ACTIVE" and before.get("generation")==generation
    if not active_before:
        raise GenerationReturnError("当前持有租约与 (owner, generation) 不匹配，拒绝释放",
            code="LEASE_FENCING_REJECTED",status_code=409)
    device_uuid=before.get("device_uuid")
    out=lease_manager.wait_external(job_id,owner,generation,seal_cursor=seal_fn)
    dev_idle=True
    if device_uuid is not None:
        dev_idle=bool(lease_manager.device_status(device_uuid).get("idle"))
    return {
        "job_id":job_id,"state":out.get("state"),"job_state":lease_manager.get_job(job_id)["state"],
        "lease_id":before.get("lease_id"),"device_uuid":device_uuid,
        "lease_generation":generation,"released":bool(out.get("released",True)),
        "resume_ref":out.get("resume_ref"),"cursor_sealed_before_release":True,
        "device_idle":dev_idle,"real_gpu_measured":False,
        "evidence_basis":"07B DeviceLeaseManager SQLite lease state machine",
    }


def resume_generation_external_lease_job(lease_manager,job_id,*,expected_cursor):
    """Resume a WAITING_EXTERNAL lease job only after verifying the sealed cursor."""
    row=lease_manager.resume(job_id,verify_cursor=lambda r:r.get("resume_ref")==expected_cursor)
    return {"job_id":job_id,"state":row.get("state"),"resume_ref_verified":True}
