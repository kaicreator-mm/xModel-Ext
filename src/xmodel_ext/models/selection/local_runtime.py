"""Explicit local Transformers CPU route. No acquisition, custom code or GPU.

This bridge separates content sealing, conservative resource preflight and actual
native loading. It does not grant data admission or teacher quality qualification.
Use on the intended model host, not on a jump host.
"""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from importlib import metadata
import gc
import hashlib
import os

from ...contracts import ModelRef, digest, require, read_json, record_identity
from ..registry import register_local
from ..eligibility import probe_local, eligibility
from ...data.generation import GenerationRequest, TransformersAdapter


TOKENIZER_FILES={"tokenizer.json","tokenizer_config.json","special_tokens_map.json",
                 "added_tokens.json","vocab.json","merges.txt","tokenizer.model",
                 "spiece.model","sentencepiece.bpe.model","chat_template.jinja"}
MODEL_FILES={"config.json","generation_config.json","model.safetensors.index.json"}
RESERVE=512*1024**2


def _sha(path):
    before=path.stat()
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),"asset changed during hash")
    return {"bytes":after.st_size,"sha256":h.hexdigest()}


def _assets(path):
    root=Path(path).resolve(strict=True)
    require(root.is_dir(),"local model directory required")
    entries=list(root.iterdir())
    require(len(entries)<=4096,"asset directory limit")
    # Initial supported route is an ordinary local snapshot, not a symlinked HF
    # cache tree. Do not follow links outside the user's selected model root.
    for p in entries:
        require(not p.is_symlink(),"symlinked snapshot unsupported")
        require(p.is_file(),"nested asset directory unsupported")
        require(p.suffix not in {".py",".so",".bin",".pt",".pth",".pkl",".gguf"},
                "only native safetensors model assets supported")
    require((root/"config.json").is_file() and (root/"tokenizer.json").is_file(),
            "local config and tokenizer.json required")
    config=read_json(root/"config.json")
    require(not config.get("auto_map") and not config.get("quantization_config"),
            "custom code or quantized config unsupported")
    tc=root/"tokenizer_config.json"
    if tc.is_file():
        require(not read_json(tc).get("auto_map"),"custom tokenizer code unsupported")
    weights=sorted(p.name for p in entries if p.suffix==".safetensors")
    index=root/"model.safetensors.index.json"
    if index.is_file():
        mapping=read_json(index).get("weight_map")
        require(isinstance(mapping,dict) and mapping and
                set(mapping.values())==set(weights),"weight index/shard mismatch")
    else:
        require(weights==["model.safetensors"],"single canonical weight file required")
    selected=sorted(p for p in entries if p.name in TOKENIZER_FILES|MODEL_FILES or p.suffix==".safetensors")
    require(all(p.is_file() for p in selected),"missing selected asset")
    return root,selected,config


def available_cpu_bytes():
    """Host/cgroup available RAM; unknown is never treated as unlimited."""
    estimates=[]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):estimates.append(int(line.split()[1])*1024);break
    except (OSError,ValueError):pass
    # Honor the current process's cgroup-v2 hierarchy, including parent limits.
    try:
        rel=next(x.split(":",2)[2] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
        root=Path("/sys/fs/cgroup").resolve()
        current=(root/rel.lstrip("/")).resolve()
        if current.is_relative_to(root):
            for p in (current,*current.parents):
                if not p.is_relative_to(root):break
                cap=p/"memory.max";usage=p/"memory.current"
                if cap.is_file() and usage.is_file():
                    limit=cap.read_text().strip()
                    if limit!="max":estimates.append(max(0,int(limit)-int(usage.read_text())))
    except (OSError,ValueError,StopIteration):pass
    # Native Windows hosts can supply real OS available memory through psutil,
    # if already installed. Do not acquire anything on this path.
    if not estimates:
        try:
            import psutil
            estimates.append(int(psutil.virtual_memory().available))
        except (ImportError,OSError,ValueError):pass
    return min(estimates) if estimates else None


def preflight(path,role,*,available_bytes=None,excluded_ids=()):
    """Native metadata only; no actual weights hash or loaded/runnable claim."""
    root,_,config=_assets(path)
    record=register_local(root);probe=probe_local(root)
    available=available_cpu_bytes() if available_bytes is None else available_bytes
    require(available is None or type(available) is int and available>=0,"invalid memory observation")
    result=eligibility(record,role,backend="transformers",device="cpu",precision="fp32",
                       available_bytes=available,reserve_bytes=RESERVE,probe=probe,excluded_ids=excluded_ids)
    # Loading can temporarily retain a second full copy; this is deliberately
    # conservative. No claim that a weight estimate is measured peak RAM.
    weight=result["estimated_weight_bytes"]
    needed=2*weight+RESERVE if weight is not None else None
    ready=(result["state"]=="CONDITIONAL" and available is not None and needed is not None
           and needed<=available and probe["tokenizer"]["state"]=="VERIFIED_METADATA"
           and not probe["issues"])
    return {"state":"READY_FOR_EXPLICIT_NATIVE_PROBE" if ready else "HOLD",
            "model_id":record["model_id"],"role":role,"registry_digest":record["registry_digest"],
            "probe_digest":probe["probe_digest"],"metadata":result,
            "estimated_load_bytes":needed,"available_bytes":available,
            "native_load":"NOT_RUN","runnable":False,"training_authorized":False,
            "acquisition_policy":"NEVER","encoder_decoder":bool(config.get("is_encoder_decoder"))}


def seal_local(path,role,*,expected_registry_digest,excluded_ids=()):
    """Hash actual approved local files only after resource/metadata preflight."""
    check=preflight(path,role,excluded_ids=excluded_ids)
    require(check["registry_digest"]==expected_registry_digest,"local metadata changed")
    require(check["state"]=="READY_FOR_EXPLICIT_NATIVE_PROBE","local CPU route not preflight-ready")
    root,files,_=_assets(path)
    assets={p.name:_sha(p) for p in files}
    tokenizer={k:v for k,v in assets.items() if k in TOKENIZER_FILES}
    model={k:v for k,v in assets.items() if k not in TOKENIZER_FILES}
    ref=ModelRef(root.name,digest(model),digest(tokenizer),role)
    data={"path":str(root),"model":asdict(ref),"assets":assets,"registry_digest":expected_registry_digest}
    return {**data,"seal_digest":digest(data)}


def verify_seal(path,sealed):
    require(type(sealed) is dict and digest({k:v for k,v in sealed.items() if k!="seal_digest"})==sealed.get("seal_digest"),
            "invalid local model seal")
    root,files,_=_assets(path)
    require(str(root)==sealed["path"],"selected root changed")
    actual={p.name:_sha(p) for p in files}
    require(actual==sealed["assets"],"local model bytes changed")
    ref=ModelRef(**sealed["model"])
    require(ref==ModelRef(root.name,digest({k:v for k,v in actual.items() if k not in TOKENIZER_FILES}),
                          digest({k:v for k,v in actual.items() if k in TOKENIZER_FILES}),ref.role),"sealed model identity mismatch")
    return ref


@contextmanager
def loaded_cpu(path,sealed,*,excluded_ids=()):
    """Use explicit existing files with native safe loading; release on exit.

    Caller must run on the intended host and own the CPU resource. No service
    endpoint may accept a caller-authored seal as authoritative.
    """
    ref=verify_seal(path,sealed)
    check=preflight(path,ref.role,excluded_ids=excluded_ids)
    require(check["state"]=="READY_FOR_EXPLICIT_NATIVE_PROBE" and
            check["registry_digest"]==sealed["registry_digest"],"resource or metadata changed")
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
    root=str(Path(path).resolve(strict=True))
    config=AutoConfig.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_fast=True)
    require(tok.is_fast,"fast native tokenizer required")
    cls=AutoModelForSeq2SeqLM if config.is_encoder_decoder else AutoModelForCausalLM
    model=None;adapter=None
    try:
        model=cls.from_pretrained(root,config=config,local_files_only=True,
                                  trust_remote_code=False,use_safetensors=True,dtype=torch.float32)
        model.eval()
        require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
                "unexpected native model device or dtype")
        require(verify_seal(path,sealed)==ref,"asset changed during load")
        versions={k:metadata.version(k) for k in ("torch","transformers","tokenizers","safetensors")}
        route=digest({"model":record_identity(ref),"seal":sealed["seal_digest"],"device":"cpu",
                      "dtype":"fp32","versions":versions,"renderer":"explicit-prompt-v1"})
        adapter=TransformersAdapter(model,tok,ref,route)
        yield adapter
    finally:
        if adapter is not None:
            adapter.model=None;adapter.tokenizer=None
        del adapter,model,tok
        gc.collect()


def smoke_local(path,role,prompt,*,expected_registry_digest,max_new_tokens=8,excluded_ids=()):
    """One actual short native inference; never a domain score or training pass."""
    require(isinstance(prompt,str) and 0<len(prompt)<=512,"bounded smoke prompt required")
    require(type(max_new_tokens) is int and 1<=max_new_tokens<=16,"bounded generation required")
    sealed=seal_local(path,role,expected_registry_digest=expected_registry_digest,excluded_ids=excluded_ids)
    with loaded_cpu(path,sealed,excluded_ids=excluded_ids) as adapter:
        result=adapter.generate(GenerationRequest(adapter.identity,adapter.route_digest,"native-smoke",prompt,max_new_tokens))
        evidence={"model":asdict(adapter.identity),"route_digest":adapter.route_digest,"seal_digest":sealed["seal_digest"],
                  "result":result,"scope":"LOCAL_CPU_INFERENCE_SMOKE_ONLY","domain_quality":None,
                  "training_authorized":False,"acquisition_policy":"NEVER"}
    return {**evidence,"evidence_digest":digest(evidence)}
