"""Bounded CPU-only E3 dependency preparation. No model or GPU work."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(sys.prefix)
LOCK = ROOT / "requirements.lock"
EXPECTED_LOCK = "1f029fc63b5d7ecf81acf9d9276ad55aa663492e18b6f78fbf981ffd284b74d3"
WHEELS = ROOT / "wheelhouse-r3"
DISK_FLOOR = 30 * 1024**3


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def parse_lock() -> list[tuple[str, str, set[str]]]:
    require(digest(LOCK) == EXPECTED_LOCK, "lock hash mismatch")
    content = LOCK.read_text(encoding="ascii")
    entries = re.split(r"(?m)\n(?=[a-zA-Z0-9])", content.strip())
    result = []
    for entry in entries:
        name = re.match(r"([a-zA-Z0-9_.-]+)(?:==| @ )", entry)
        hashes = set(re.findall(r"sha256:([0-9a-f]{64})", entry))
        hashes.update(re.findall(r"#sha256=([0-9a-f]{64})", entry))
        require(name is not None and bool(hashes), "invalid lock entry")
        normalized = name.group(1).lower().replace("_", "-").replace(".", "-")
        result.append((normalized, entry + "\n", hashes))
    require(len(result) == 73 and len({x[0] for x in result}) == 73,
            "unexpected package count or duplicate")
    return result


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-B", "-m", "pip", *args], check=True)


def valid_wheel(path: Path, allowed: set[str]) -> str | None:
    if not path.is_file() or path.is_symlink() or path.suffix != ".whl":
        return None
    actual = digest(path)
    return actual if actual in allowed else None


def main() -> None:
    require(ROOT.name == "xmodel-ext-v010-volta" and sys.prefix != sys.base_prefix,
            "wrong isolated runtime")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU must remain hidden")
    entries = parse_lock()
    # Prioritize the largest direct wheel, then each dependency separately.
    entries.sort(key=lambda x: (x[0] != "torch", x[0]))
    WHEELS.mkdir(exist_ok=True)
    staging = WHEELS / ".staging"
    receipts = WHEELS / ".receipts"
    staging.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    verified = []
    for idx, (name, entry, hashes) in enumerate(entries, 1):
        require(shutil.disk_usage(ROOT).free > DISK_FLOOR, "disk reserve reached")
        # Check both durable wheelhouse and completed downloads in staging.
        package_dir = staging / name
        package_dir.mkdir(exist_ok=True)
        receipt_path = receipts / (name + ".json")
        matches = []
        if receipt_path.is_file():
            old = json.loads(receipt_path.read_text())
            filename = old["filename"]
            require(Path(filename).name == filename, "invalid receipt filename")
            p = WHEELS / filename
            h = valid_wheel(p, hashes)
            require(h is not None and h == old["sha256"], "invalid cached receipt")
            matches = [(p, h)]
        else:
            # Recover a wheel already moved into the durable root if the
            # previous process stopped between rename and receipt commit.
            wheel_prefix = name.replace("-", "_") + "-"
            for p in WHEELS.glob(wheel_prefix + "*.whl"):
                if h := valid_wheel(p, hashes):
                    matches.append((p, h))
            if not matches:
                for p in package_dir.glob("*.whl"):
                    if h := valid_wheel(p, hashes):
                        matches.append((p, h))
            if not matches:
                req = package_dir / "requirement.txt"
                atomic_text(req, entry)
                print(f"FETCH {idx}/73 {name}", flush=True)
                pip("download", "--index-url", "https://pypi.org/simple",
                    "--no-deps", "--require-hashes", "--only-binary=:all:",
                    "--no-cache-dir", "--retries", "3", "--resume-retries", "5",
                    "--timeout", "25", "--dest", str(package_dir), "-r", str(req))
                for p in package_dir.glob("*.whl"):
                    if h := valid_wheel(p, hashes):
                        matches.append((p, h))
        require(len(matches) == 1, f"expected one verified wheel for {name}")
        path, h = matches[0]
        dest = WHEELS / path.name
        if path != dest:
            if dest.exists():
                require(valid_wheel(dest, hashes) == h, "wheel collision")
                path.unlink()
            else:
                path.replace(dest)
        atomic_text(receipt_path, json.dumps({"name": name, "filename": dest.name,
                                              "sha256": h, "bytes": dest.stat().st_size},
                                             sort_keys=True) + "\n")
        verified.append((name, dest, h))
        print(f"VERIFIED {idx}/73 {name} {dest.stat().st_size} {h}", flush=True)
    require(len({x[1] for x in verified}) == 73, "duplicate wheels")
    # Local file references preserve original selected hashes and avoid fetching
    # the direct torch URL again during offline installation.
    offline = ROOT / "requirements-offline-r3.lock"
    atomic_text(offline, "".join(f"{name} @ {p.as_uri()} --hash=sha256:{h}\n"
                                 for name, p, h in verified))
    print("OFFLINE_LOCK", digest(offline), "WHEELS", len(verified), flush=True)
    require(shutil.disk_usage(ROOT).free > DISK_FLOOR, "disk reserve reached")
    pip("install", "--no-index", "--no-deps", "--require-hashes",
        "--only-binary=:all:", "-r", str(offline))
    pip("check")
    subprocess.run([sys.executable, "-B", "-c",
                    "import torch,trl,transformers,peft,accelerate,sacrebleu;"
                    "print('CPU_IMPORTS',torch.__version__,torch.version.cuda,"
                    "trl.__version__,transformers.__version__,peft.__version__,"
                    "accelerate.__version__,sacrebleu.__version__)"], check=True)
    atomic_text(ROOT / "wheelhouse-r3-terminal.json",
                json.dumps({"status": "CPU_INSTALL_PASS", "lock_sha256": EXPECTED_LOCK,
                            "wheel_count": len(verified), "offline_lock_sha256": digest(offline),
                            "cuda_runtime": "NOT_RUN"}, sort_keys=True) + "\n")
    print("CPU_INSTALL_PASS CUDA_RUNTIME_NOT_RUN", flush=True)


if __name__ == "__main__":
    main()
