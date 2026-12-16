"""Service-owned exposed DEV diagnostic using the existing durable CPU run lease."""
from pathlib import Path
import hashlib,os
from uuid import uuid4
from dataclasses import asdict
from ..contracts import RunSpec,StageReceipt,digest,canonical,require
from ..models.selection.local_runtime import preflight
from ..models.selection.local_evaluation import load_exposed_dev,compare_local_dev
from .state import StateConflict

VERSION="local-dev-diagnostic-v1"

def _prepare(service,project_id,teacher,student,dev,max_new_tokens):
    service.store.project(project_id)
    require(type(max_new_tokens) is int and 1<=max_new_tokens<=128,"bounded decoding required")
    t,s,p=(service.asset(v) for v in (teacher,student,dev))
    require(t!=s,"distinct local model directories required")
    require(p.is_file() and p.stat().st_size<=1024*1024,"bounded DEV file required")
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    view=load_exposed_dev(p,expected_file_sha256=h)
    tr=preflight(t,"teacher");sr=preflight(s,"student")
    ready=all(x["state"]=="READY_FOR_EXPLICIT_NATIVE_PROBE" for x in (tr,sr))
    params={"teacher":str(t),"student":str(s),"dev":str(p),"max_new_tokens":max_new_tokens,
            "scope":"EXPOSED_SYNTHETIC_DEV_ONLY"}
    plan=RunSpec.create(project_id,"engineering_fixture",digest({"method":VERSION}),
                       {"teacher_metadata":tr["registry_digest"],"student_metadata":sr["registry_digest"],
                        "dev_file":h,"dev_manifest":view.manifest.manifest_digest},
                       {"diagnostic":VERSION},params)
    result={"state":"READY" if ready else "HOLD","plan_id":plan.identity,
            "namespace":"engineering_fixture","scope":"EXPOSED_SYNTHETIC_DEV_ONLY",
            "application_runnable":False,"selection_authorized":False,"training_authorized":False,
            "identity_scope":"METADATA_INTENT_ONLY_ACTUAL_CONTENT_SEALED_DURING_RUN",
            "teacher":tr,"student":sr,"dev_file_sha256":h,
            "dev_rows":len(view.rows),"dev_groups":len({r["group"] for r in view.rows}),
            "manifest":asdict(view.manifest),"max_new_tokens":max_new_tokens}
    return plan,result,params

def prepare_local_dev(service,project_id,teacher,student,dev,max_new_tokens):
    _,result,_=_prepare(service,project_id,teacher,student,dev,max_new_tokens)
    return result

def execute_local_dev(service,project_id,teacher,student,dev,max_new_tokens,expected_plan_id,request_key,approved):
    require(approved is True,"explicit diagnostic execution confirmation required")
    plan,prepared,params=_prepare(service,project_id,teacher,student,dev,max_new_tokens)
    require(plan.identity==expected_plan_id,"diagnostic plan changed; prepare again")
    if prepared["state"]!="READY":raise StateConflict("local model preflight not ready")
    service._check_native_runtime()
    service.store.save_plan(plan,executable=True)
    run=service.store.start(plan.identity,request_key);rid=run["id"]
    if run["state"]!="QUEUED":return service.store.run(rid)
    owner=uuid4().hex
    generation=service.store.claim(rid,owner,ttl=3600)
    root=service.root/"runs"/rid
    def check():
        if service.store.cancelled(rid,owner,generation):raise StateConflict("cancel requested")
        service.store.heartbeat(rid,owner,generation,ttl=3600)
    try:
        root.mkdir(parents=True,exist_ok=False);(root/"stages").mkdir()
        result=compare_local_dev(params["teacher"],params["student"],params["dev"],
            teacher_registry_digest=prepared["teacher"]["registry_digest"],
            student_registry_digest=prepared["student"]["registry_digest"],
            expected_file_sha256=prepared["dev_file_sha256"],max_new_tokens=max_new_tokens,check=check)
        check()
        raw=canonical(result);path=root/"stages/local_dev_diagnostic.json"
        with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
        artifact=hashlib.sha256(raw).hexdigest()
        receipt=StageReceipt(plan.identity,plan.namespace,"local_dev_diagnostic",digest({"intent":plan.identity,
                             "actual_models":result["models"],"protocol":result["protocol"]}),
                             VERSION,(),(artifact,),"COMPLETE")
        stored={"path":str(path.relative_to(root)),"sha256":artifact,"bytes":len(raw),
                "stage_receipt":asdict(receipt),"receipt_digest":receipt.identity}
        def verify(x):
            p=(root/x["path"]).resolve(strict=True)
            return p.is_relative_to(root.resolve()) and p.stat().st_size==x["bytes"] and hashlib.sha256(p.read_bytes()).hexdigest()==x["sha256"]
        service.store.stage(rid,owner,generation,"local_dev_diagnostic",stored,verify_artifact=verify)
        service.store.finish(rid,owner,generation,"COMPLETE","exposed DEV diagnostic only; no selection or training qualification")
    except Exception as exc:
        try:
            cancelled=service.store.cancelled(rid,owner,generation)
            service.store.finish(rid,owner,generation,"CANCELLED" if cancelled else "FAILED",type(exc).__name__+": "+str(exc)[:500])
        except StateConflict:service.store.reconcile()
    return service.store.run(rid)
