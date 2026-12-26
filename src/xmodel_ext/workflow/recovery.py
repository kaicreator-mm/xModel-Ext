"""Server-owned native engineering handler for the typed prune/recovery Recipe.

No general HTTP exposure or caller-supplied handler registry. Existing run_graph
is the only graph executor; application admission remains a separate concern.
"""
from pathlib import Path
from ..contracts import ModelRef,RecipeDefinition,canonical,digest,loads,require
from ..contracts.identity import RecoveryReceipt
from ..data.inventory import DataView
from ..adapters.training import _files
from ..adapters.training.full_sft import FullSFTSpec,supervision_from_registry
from ..adapters.pruning.recovery import recover_depth_cpu
from .engine import StageResult,Value

CAP="pruning.depth_recovery"
VERSION="native-qwen3-depth-recovery-cpu-v1"

def recovery_recipe():
    return RecipeDefinition.from_json(canonical({
      "schema_version":1,"recipe_id":"dense-depth-recovery","revision":"1.0.0",
      "title":"Dense depth pruning and SFT recovery","objective":"domain_specialization","method_refs":[],
      "inputs":{"student":{"type":"ModelRef","role":"student"},
                "fit":{"type":"DatasetManifest","role":"FIT","view":"FIT_SOURCE_MANIFEST"},
                "dev":{"type":"DatasetManifest","role":"DEV_SELECTION","view":"DEV_CORPUS_TEXT"},
                "retention":{"type":"DatasetManifest","role":"RETENTION","view":"RETENTION_CORPUS_TEXT"}},
      "parameters":{"keep_layer":{"type":"integer","default":1,"minimum":0},
                    "max_steps":{"type":"integer","default":2,"minimum":1},
                    "learning_rate":{"type":"number","default":0.0001,"exclusiveMinimum":0},
                    "max_length":{"type":"integer","default":32,"minimum":8,"maximum":4096}},
      "stages":[{"id":"recovery","capability":CAP,"tool_group":"PRUNE",
                 "inputs":{k:"input."+k for k in ("student","fit","dev","retention")},
                 "outputs":{"receipt":"RecoveryReceipt"},
                 "parameters":{k:"param."+k for k in ("keep_layer","max_steps","learning_rate","max_length")}}],
      "execution":{"gpu_policy":"serial_resource_admission","acquisition_policy":"NEVER",
                   "on_error":"stop_affected_dependents","approval":"explicit_run","resume":"verified_stage_or_native_checkpoint"},
      "status":"CONTRACT_VALIDATED_NOT_EXECUTABLE"}).decode())

def sealed_fixture_ref(path):
    p=Path(path);files=_files(p)
    names={x["path"] for x in files}
    require({"config.json","model.safetensors","tokenizer.json","tokenizer_config.json"}<=names,"canonical local fixture required")
    require(not any(Path(n).suffix in {".py",".bin",".pt",".pth",".pkl",".so"} for n in names),"unsupported fixture file")
    tok=[x for x in files if x["path"].startswith("tokenizer") or x["path"] in {"special_tokens_map.json","added_tokens.json","vocab.json","merges.txt","chat_template.jinja"}]
    return ModelRef(p.name,digest(files),digest(tok),"student")

def recovery_fit_view(registry,project,version_id,namespace):
    data=supervision_from_registry(registry,project,version_id)
    return DataView.create(namespace,"FIT","FIT_SOURCE_MANIFEST",data.export_sha256,[loads(x) for x in data.rows_json])

def recovery_handler(*,base_path,registry,project,version_id,output_root,available_bytes):
    """Trusted local binding only; validate exact input and artifact content again."""
    root=Path(output_root)
    def execute(sid,values,params):
        from transformers import AutoModelForCausalLM,AutoTokenizer
        import torch
        require(sid=="recovery","unexpected recovery stage")
        student=values["student"].record
        require(student==sealed_fixture_ref(base_path),"model bytes changed")
        namespace=values["fit"].record.namespace
        fit=recovery_fit_view(registry,project,version_id,namespace)
        require(fit.manifest==values["fit"].record,"registry FIT identity changed")
        dev,ret=values["dev"].payload,values["retention"].payload
        for view,key in ((dev,"dev"),(ret,"retention")):
            require(isinstance(view,DataView) and view.manifest==values[key].record,"evaluation payload identity changed")
        tok=AutoTokenizer.from_pretrained(base_path,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(base_path,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).cpu()
        require(student==sealed_fixture_ref(base_path),"base changed during load")
        spec=FullSFTSpec(student,supervision_from_registry(registry,project,version_id),
                         learning_rate=params["learning_rate"],max_steps=params["max_steps"],max_length=params["max_length"])
        require(recovery_fit_view(registry,project,version_id,namespace).manifest==fit.manifest,"FIT changed during load")
        report=recover_depth_cpu(model,tok,(params["keep_layer"],),spec,dev,ret,root,
                 available_bytes=available_bytes,max_steps=params["max_steps"],max_length=params["max_length"])
        require(student==sealed_fixture_ref(base_path),"base changed during execution")
        receipt=RecoveryReceipt(namespace,student.content_digest,report["training"]["artifact_digest"],
                    fit.manifest.manifest_digest,dev.manifest.manifest_digest,ret.manifest.manifest_digest,
                    report["receipt_digest"],report["decision"])
        # Receipt only: the candidate is not a publishable downstream ModelArtifact.
        return StageResult({"receipt":Value(receipt,report)},{**report,"formal_recipe_handler":CAP})
    return execute


# ---------------------------------------------------------------------------
# R6 07B lease / queue recovery entry points (kept separate from depth recovery).
# Physical-card recovery verifies process liveness, GPU VRAM/processes and systemd
# unit identity before reclaiming; uncertain state waits and never kills processes.
# ---------------------------------------------------------------------------

def reconcile_device_leases(manager, *, now=None, auto_requeue=False, tracked_units=()):
    """Run one verified device-lease reconciliation pass (see DeviceLeaseManager.reconcile)."""
    from .leases import DeviceLeaseManager
    require(isinstance(manager,DeviceLeaseManager),"DeviceLeaseManager required")
    return manager.reconcile(now=now,auto_requeue=auto_requeue,tracked_units=tracked_units)


def resume_interrupted_lease_job(manager, job_id, *, verify_cursor=None, now=None):
    """Requeue an interrupted lease job from its sealed cursor; retry-only when no snapshot."""
    from .leases import DeviceLeaseManager
    require(isinstance(manager,DeviceLeaseManager),"DeviceLeaseManager required")
    return manager.resume(job_id,verify_cursor=verify_cursor,now=now)
