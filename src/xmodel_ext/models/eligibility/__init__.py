"""Native metadata probes and conservative role/backend/resource filtering."""
from pathlib import Path
from math import prod
from datetime import date
import hashlib

from ...contracts import digest, read_json, require
from ..registry import register_local, _inspect, REVISION

MAX_TOKENIZER_BYTES = 64 * 1024 * 1024


def _asset(path, root):
    p = path.resolve(strict=True)
    require(p.is_relative_to(root) and p.is_file(), "asset outside approved root")
    return p


def probe_local(path, samples=(), *, cache_root=None):
    """Read metadata via native libraries; no model loading, weights hashing or download."""
    root = Path(path).resolve(strict=True)
    asset_root = root
    if cache_root is None:
        meta = register_local(root)
    else:
        cache = Path(cache_root).resolve(strict=True)
        require(root.is_relative_to(cache), "snapshot outside approved cache")
        parts = root.relative_to(cache).parts
        require(len(parts) == 3 and parts[0].startswith("models--") and
                parts[1] == "snapshots" and REVISION.fullmatch(parts[2]), "invalid HF snapshot path")
        asset_root = (cache / parts[0]).resolve(strict=True)
        require(asset_root.parent == cache, "cache repository outside approved root")
        meta = _inspect(root, asset_root, parts[2], parts[0].removeprefix("models--").replace("--", "/"))
    results, issues = [], []
    for w in meta["weights"]:
        p = _asset(root / w["name"], asset_root)
        try:
            if p.suffix == ".safetensors":
                from safetensors import safe_open
                with safe_open(str(p), framework="np") as f:
                    shapes = [(k, f.get_slice(k).get_shape(), f.get_slice(k).get_dtype()) for k in f.keys()]
                results.append({"name":p.name,"format":"safetensors","stored_elements":sum(prod(s) for _,s,_ in shapes),
                                "tensor_count":len(shapes),"dtypes":sorted({d for _,_,d in shapes}),
                                "state":"VERIFIED_METADATA"})
            elif p.suffix == ".gguf":
                from gguf import GGUFReader
                f = GGUFReader(p, mode="r")
                arch = f.get_field("general.architecture")
                results.append({"name":p.name,"format":"gguf","stored_elements":sum(int(t.n_elements) for t in f.tensors),
                                "tensor_count":len(f.tensors),"dtypes":sorted({t.tensor_type.name for t in f.tensors}),
                                "architecture":str(arch.contents()) if arch is not None else None,
                                "state":"VERIFIED_METADATA"})
                del f
            else:
                issues.append({"name":p.name,"state":"UNKNOWN","reason":"binary metadata not probed"})
        except Exception as exc:
            issues.append({"name":p.name,"state":"UNKNOWN" if isinstance(exc,ImportError) else "INCOMPATIBLE",
                           "reason":type(exc).__name__})
    config = read_json(root/"config.json") if (root/"config.json").is_file() else {}
    tokenizer = {"state":"UNKNOWN","reason":"no native tokenizer.json"}
    if (root/"tokenizer.json").is_file():
        try:
            from tokenizers import Tokenizer
            p = _asset(root/"tokenizer.json",asset_root)
            require(p.stat().st_size <= MAX_TOKENIZER_BYTES,"tokenizer too large")
            t = Tokenizer.from_file(str(p))
            require(len(samples)<=64 and all(isinstance(s,str) and len(s)<=4096 for s in samples),"sample limit")
            sample_stats=[]
            for s in samples:
                e=t.encode(s,add_special_tokens=False)
                sample_stats.append({"characters":len(s),"utf8_bytes":len(s.encode()),"tokens":len(e.ids),
                                     "roundtrip_equal":t.decode(e.ids,skip_special_tokens=False)==s})
            tokenizer={"state":"VERIFIED_METADATA","vocab_size":t.get_vocab_size(),
                       "tokenizer_digest":hashlib.sha256(p.read_bytes()).hexdigest(),"samples":sample_stats}
        except Exception as exc:
            tokenizer={"state":"UNKNOWN","reason":type(exc).__name__}
    def positive_int(name):
        n=config.get(name)
        return n if type(n) is int and n>0 else None
    summary={"registry_digest":meta["registry_digest"],"probe_files":results,"issues":issues,
             "stored_elements":sum(x["stored_elements"] for x in results) if results and not issues else None,
             "unique_parameters":None,"active_parameters":None,
             "configuration":{"architecture":meta["architectures"],"hidden_size":positive_int("hidden_size"),
                              "layers":positive_int("num_hidden_layers"),"experts":positive_int("num_experts"),
                              "experts_per_token":positive_int("num_experts_per_tok"),
                              "context":positive_int("max_position_embeddings"),
                              "remote_code_declared":bool(config.get("auto_map"))},
             "tokenizer":tokenizer,"native_load":"NOT_RUN","acquisition_policy":"NEVER"}
    return dict(summary,probe_digest=digest(summary))


def eligibility(record, role, *, backend, device, available_bytes=None, precision="fp16",
                reserve_bytes=0, compute_capability=None, probe=None, excluded_ids=()):
    require(role in {"student","teacher"} and backend in {"transformers","llama.cpp"} and
            device in {"cpu","cuda"} and precision in {"fp32","fp16","bf16","quantized"}, "invalid route")
    require(available_bytes is None or type(available_bytes) is int and available_bytes>=0,"invalid available bytes")
    require(type(reserve_bytes) is int and reserve_bytes>=0,"invalid reserve")
    hard, pending = [], []
    model_id=record.get("model_id")
    if model_id in excluded_ids: hard.append("EXCLUDED_BY_OWNER")
    formats=set(record.get("formats",[]))
    if record.get("availability") == "REMOTE_METADATA_ONLY" or not record.get("weights"):
        pending.append("LOCAL_ASSETS_UNVERIFIED")
    if str(record.get("capability","")).startswith("INCOMPATIBLE"): hard.append("LOCAL_ASSETS_INCOMPATIBLE")
    if role=="student" and (backend!="transformers" or formats=={"gguf"}): hard.append("STUDENT_TRAINING_ROUTE_UNSUPPORTED")
    if backend=="llama.cpp" and formats and "gguf" not in formats: hard.append("BACKEND_FORMAT_MISMATCH")
    if backend=="transformers" and formats=={"gguf"}: hard.append("BACKEND_FORMAT_MISMATCH")
    if "bin" in formats: pending.append("BIN_NATIVE_PROBE_UNKNOWN")
    if record.get("capability")=="CONDITIONAL_REMOTE_CODE_UNVERIFIED": hard.append("REMOTE_CODE_NOT_ALLOWED")
    if device=="cuda" and precision=="bf16":
        if compute_capability is None: pending.append("COMPUTE_CAPABILITY_UNKNOWN")
        elif compute_capability < (8,0): hard.append("BF16_DEVICE_UNSUPPORTED")
    bytes_on_disk=sum(w["bytes"] for w in record.get("weights",[])) or None
    # Disk size is not VRAM. Use actual probed stored elements only as a conservative
    # unquantized weight-size estimate; activations/optimizer/cache remain unmeasured.
    elements=None
    if probe is not None:
        require(probe.get("registry_digest")==record.get("registry_digest"),"probe subject mismatch")
        elements=probe.get("stored_elements")
        if any(x["state"]=="INCOMPATIBLE" for x in probe["issues"]): hard.append("NATIVE_METADATA_INVALID")
        if probe["tokenizer"]["state"]!="VERIFIED_METADATA" and backend=="transformers": pending.append("TOKENIZER_UNKNOWN")
    else: pending.append("NATIVE_METADATA_NOT_PROBED")
    weight_estimate=elements*{"fp32":4,"fp16":2,"bf16":2}[precision] if elements is not None and precision!="quantized" else None
    if available_bytes is not None and weight_estimate is not None and weight_estimate+reserve_bytes>available_bytes:
        hard.append("ESTIMATED_WEIGHT_BUDGET_EXCEEDED")
    elif available_bytes is None or weight_estimate is None: pending.append("RESOURCE_ESTIMATE_UNKNOWN")
    pending.append("ACTUAL_NATIVE_ROUTE_NOT_RUN")
    state="INCOMPATIBLE" if hard else "UNKNOWN" if "LOCAL_ASSETS_UNVERIFIED" in pending or probe is None else "CONDITIONAL"
    return {"model_id":model_id,"registry_digest":record.get("registry_digest"),"role":role,
            "backend":backend,"device":device,"precision":precision,"state":state,
            "reasons":hard+pending,"excluded": "EXCLUDED_BY_OWNER" in hard,
            "disk_bytes":bytes_on_disk,"estimated_weight_bytes":weight_estimate,
            "reserve_bytes":reserve_bytes,"available_bytes":available_bytes,
            "measured_peak_bytes":None,"runnable":False,"acquisition_policy":"NEVER"}


def shortlist(records, *, role, backend, device, as_of, probes=None, **options):
    """Discovery ordering only: conditional local candidates, known release recency.
    Never convert Hub last_modified to release or score domain competence.
    """
    today=date.fromisoformat(as_of)
    require(probes is None or isinstance(probes,dict),"invalid probe map")
    out=[]
    for record in records:
        selected = None if probes is None else probes.get(record.get("registry_digest"))
        result=eligibility(record,role,backend=backend,device=device,probe=selected,**options)
        raw=record.get("dates",{}).get("release_date")
        age=None
        if isinstance(raw,str):
            try:
                delta=(today-date.fromisoformat(raw)).days
                age=delta if delta>=0 else None
            except ValueError: pass
        result.update(release_age_days=age,domain_quality=None,
                      freshness="UNKNOWN" if age is None else "RECENT" if age<=180 else "OLDER")
        out.append(result)
    return sorted(out,key=lambda r:({"CONDITIONAL":0,"UNKNOWN":1,"INCOMPATIBLE":2}[r["state"]],
                                      r["release_age_days"] is None,
                                      r["release_age_days"] if r["release_age_days"] is not None else 10**9,
                                      r["model_id"] or ""))
