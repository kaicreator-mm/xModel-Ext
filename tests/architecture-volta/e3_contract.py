"""Small CPU-side contracts for the bounded native Volta E3. Not production code."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUIRED_STATE = {"adapter_model.safetensors", "adapter_config.json",
                  "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob(path: Path) -> str:
    h = hashlib.sha1()
    h.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plain_file(root: Path, name: str) -> Path:
    require(bool(name) and Path(name).name == name and name not in {".", ".."},
            "unsafe file name")
    p = root / name
    require(p.is_file() and not p.is_symlink(), f"missing or unsafe file: {name}")
    return p


def verify_assets(root: Path, model: dict) -> dict:
    """Verify pinned registry bytes before native model load. Never unpickle."""
    require(root.is_dir() and not root.is_symlink(), "unsafe asset directory")
    require(model["role"] in {"student", "teacher"}, "invalid model role")
    require(model["license"] == "apache-2.0", "unexpected license metadata")
    entries = model["files"]
    names = {x["path"] for x in entries}
    require(len(names) == len(entries), "duplicate file entries")
    require({"LICENSE", "config.json", "generation_config.json", "tokenizer.json",
             "tokenizer_config.json", "model.safetensors.index.json"} <= names,
            "incomplete asset manifest")
    out = {}
    for entry in entries:
        p = plain_file(root, entry["path"])
        require(p.stat().st_size == entry["size"], f"size mismatch: {p.name}")
        actual = sha256(p)
        if entry.get("lfs_sha256"):
            require(actual == entry["lfs_sha256"], f"SHA256 mismatch: {p.name}")
        else:
            require(git_blob(p) == entry["git_blob"], f"Git blob mismatch: {p.name}")
        out[p.name] = {"sha256": actual, "bytes": p.stat().st_size}
    require(sum(x["bytes"] for x in out.values()) == model["total_bytes"],
            "total asset bytes mismatch")
    config = json.loads((root / "config.json").read_text())
    tokenizer_config = json.loads((root / "tokenizer_config.json").read_text())
    require(config.get("model_type") == "qwen3" and
            config.get("architectures") == ["Qwen3ForCausalLM"] and
            not config.get("auto_map") and not tokenizer_config.get("auto_map"),
            "unsupported model/tokenizer implementation")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shard_names = {x for x in names if x.endswith(".safetensors")}
    require(bool(index["weight_map"]) and set(index["weight_map"].values()) == shard_names,
            "shard index/manifest mismatch")
    # Prevent unlisted alternative files from influencing native model resolution.
    for p in root.iterdir():
        require(p.name in names and p.is_file() and not p.is_symlink(),
                f"unexpected asset file: {p.name}")
    return {"role": model["role"], "repo": model["repo"], "revision": model["revision"],
            "files": out, "total_bytes": model["total_bytes"]}


def prompt_completion_ids(tokenizer, prompt: str, completion: str, max_length: int = 128):
    """Return expected native prompt-completion labels; reject, never truncate."""
    require(bool(prompt.strip()) and bool(completion.strip()), "empty text")
    eos = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    require(isinstance(eos, str) and bool(eos) and isinstance(eos_id, int), "missing EOS")
    require(eos not in prompt and eos not in completion, "embedded EOS")
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f = tokenizer(prompt + completion + eos, add_special_tokens=False)["input_ids"]
    require(bool(p) and f[:len(p)] == p, "prompt token prefix mismatch")
    require(len(f) > len(p) + 1 and len(f) <= max_length, "empty or overlength completion")
    require(f[-1] == eos_id and eos_id not in f[:-1], "invalid EOS boundary")
    return f, [-100] * len(p) + f[len(p):]


def check_native_labels(row: dict, expected_ids: list[int], expected_labels: list[int]):
    require(list(row["input_ids"]) == expected_ids, "native token ids differ")
    require(list(row["labels"]) == expected_labels, "native loss mask differs")


def checkpoint_manifest(root: Path, run_identity: str, step: int,
                        scaler_required: bool) -> dict:
    require(root.is_dir() and not root.is_symlink(), "unsafe checkpoint root")
    require(len(run_identity) == 64 and all(c in "0123456789abcdef" for c in run_identity),
            "invalid run identity")
    require(step in {2, 4}, "unexpected checkpoint step")
    required = REQUIRED_STATE | ({"scaler.pt"} if scaler_required else set())
    names = {p.name for p in root.iterdir() if p.name != "e3-checkpoint.json"}
    require(required <= names, "incomplete native checkpoint")
    files = {}
    for name in sorted(names):
        p = plain_file(root, name)
        require(p.stat().st_size > 0, f"empty checkpoint file: {name}")
        files[name] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    state = json.loads((root / "trainer_state.json").read_text())
    require(state.get("global_step") == step and state.get("max_steps") == 4,
            "checkpoint step/schedule mismatch")
    return {"run_identity": run_identity, "global_step": step,
            "max_steps": 4, "scaler_required": scaler_required, "files": files}


def seal_checkpoint(root: Path, run_identity: str, step: int, scaler_required: bool):
    manifest = checkpoint_manifest(root, run_identity, step, scaler_required)
    p = root / "e3-checkpoint.json"
    require(not p.exists(), "checkpoint already sealed")
    tmp = root.parent / (root.name + ".e3-checkpoint.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, sort_keys=True)
        f.write("\n")
    tmp.replace(p)
    return manifest


def verify_checkpoint(root: Path, run_identity: str, step: int, scaler_required: bool):
    receipt = json.loads(plain_file(root, "e3-checkpoint.json").read_text())
    actual = checkpoint_manifest(root, run_identity, step, scaler_required)
    require(receipt == actual, "checkpoint identity or content mismatch")
    return actual
