"""CPU-only acquisition of public pinned E3 files on the target host."""
from __future__ import annotations

import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
from urllib.parse import quote

from e3_contract import git_blob, require, sha256, verify_assets

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.prefix) / "e3-assets-r5"
FLOOR = 30 * 1024**3


def valid(path, item):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != item["size"]:
        return False
    return (sha256(path) == item["lfs_sha256"] if item.get("lfs_sha256")
            else git_blob(path) == item["git_blob"])


def main():
    require(Path(sys.prefix).name == "xmodel-ext-v010-volta", "wrong runtime")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU must be hidden")
    require(git_blob(HERE / "model-assets.json") == "21c322ba46560ddf9c6df899b770322763ba89d7", "manifest mismatch")
    models = json.loads((HERE / "model-assets.json").read_text())["models"]
    ROOT.mkdir(exist_ok=True)
    stage = ROOT / ".partial"
    stage.mkdir(exist_ok=True)
    identities = []
    for model in models:
        role = model["role"]
        require(role in {"student", "teacher"} and model["license"] == "apache-2.0",
                "unexpected model")
        dest = ROOT / role
        dest.mkdir(exist_ok=True)
        pending = stage / role
        pending.mkdir(exist_ok=True)
        for item in model["files"]:
            name = item["path"]
            require(Path(name).name == name and name not in {".", ".."}, "bad name")
            final = dest / name
            part = pending / (name + ".part")
            require(not final.is_symlink() and not part.is_symlink(), "unsafe symlink")
            if final.exists():
                require(valid(final, item), f"invalid existing final: {name}")
                print("REUSE", role, name, flush=True)
                continue
            remaining = item["size"] - (part.stat().st_size if part.exists() else 0)
            require(remaining >= 0 and shutil.disk_usage(ROOT).free > FLOOR + remaining,
                    "disk floor or invalid partial size")
            if remaining:
                url = (f"https://huggingface.co/{model['repo']}/resolve/"
                       f"{model['revision']}/{quote(name)}")
                print("FETCH", role, name, item["size"], flush=True)
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--proto", "=https", "--proto-redir", "=https",
                                "--connect-timeout", "20", "--retry", "3",
                                "--retry-delay", "3", "--speed-limit", "1024",
                                "--speed-time", "90", "--continue-at", "-",
                                "--output", str(part), url], check=True)
            require(valid(part, item), f"download identity mismatch: {role}/{name}")
            part.replace(final)
            print("VERIFIED", role, name, item["size"], flush=True)
        identities.append(verify_assets(dest, model))
    receipt = ROOT / "assets-terminal.json"
    require(not receipt.exists(), "terminal receipt already exists")
    temp = ROOT / "assets-terminal.tmp"
    with temp.open("x", encoding="utf-8") as f:
        json.dump({"status": "ASSETS_PASS", "models": identities}, f, sort_keys=True)
        f.write("\n")
    temp.replace(receipt)
    print("ASSETS_PASS", sum(x["total_bytes"] for x in identities), flush=True)


if __name__ == "__main__":
    main()
