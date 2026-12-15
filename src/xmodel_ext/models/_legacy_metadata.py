"""Local metadata discovery; does not load or hash weight contents."""
from __future__ import annotations

from pathlib import Path
from ..contracts import read_json, digest, require

def inspect_local(root: Path):
    root = root.resolve(strict=True)
    require(root.is_dir(), "model path must be a local directory")
    files = sorted(p for p in root.iterdir() if p.is_file() and
                   p.suffix in {".safetensors", ".gguf", ".bin"})
    config_path = root / "config.json"
    config = read_json(config_path) if config_path.is_file() else {}
    require(isinstance(config, dict), "model config must be an object")
    weights = [{"name":p.name, "bytes":p.stat().st_size} for p in files]
    formats = sorted({p.suffix[1:] for p in files})
    index = root / "model.safetensors.index.json"
    missing = []
    index_status = "NOT_PRESENT"
    if index.is_file():
        m = read_json(index)
        mapping = m.get("weight_map") if isinstance(m, dict) else None
        require(isinstance(mapping, dict) and mapping, "invalid weight index")
        names = set()
        for name in mapping.values():
            require(isinstance(name, str) and Path(name).name == name and
                    name.endswith(".safetensors"), "unsafe shard name")
            names.add(name)
        missing = sorted(names - {p.name for p in files if p.stat().st_size>0})
        index_status = "MISSING_SHARDS" if missing else "NAMES_PRESENT"
    if not weights or missing or any(w["bytes"]==0 for w in weights):
        state = "INCOMPATIBLE_MISSING_ASSETS"
    elif config.get("auto_map"):
        state = "CONDITIONAL_REMOTE_CODE_UNVERIFIED"
    elif formats == ["gguf"]:
        state = "CONDITIONAL_INFERENCE_ONLY"
    elif "safetensors" in formats and config.get("architectures"):
        state = "CONDITIONAL_NATIVE_BACKEND_CHECK"
    else:
        state = "UNKNOWN"
    meta = {"path":str(root), "model_type":config.get("model_type"),
            "architectures":config.get("architectures", []),
            "dtype":config.get("dtype") or config.get("torch_dtype"),
            "release_date":None, "license":None, "weights":weights,
            "formats":formats, "index_status":index_status, "missing_shards":missing,
            "capability":state, "identity_verified":False,
            "acquisition_policy":"NEVER"}
    return dict(meta, metadata_digest=digest(meta))

def scan_local(root: Path):
    """Inspect root and direct child model directories, no recursive crawl."""
    root = root.resolve(strict=True)
    require(root.is_dir(), "scan root must be a directory")
    entries = [root] + sorted(p for p in root.iterdir() if p.is_dir()
                              and not p.is_symlink() and not p.name.startswith("."))
    require(len(entries)<=301, "scan limit exceeded; specify narrower root")
    results=[]
    for path in entries:
        if (path/"config.json").is_file() or any(p.is_file() and p.suffix in
                {".gguf",".safetensors",".bin"} for p in path.iterdir()):
            results.append(inspect_local(path))
    return results
