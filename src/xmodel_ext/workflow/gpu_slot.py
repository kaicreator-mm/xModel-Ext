"""Local, single-device exclusion for the V100 worker. No GPU at import time."""
from contextlib import contextmanager
from functools import wraps
import os
import subprocess
import tempfile
from pathlib import Path

from ..contracts import require


def pressure(peek, minimum):
    free = peek.get("free_memory_bytes")
    require(type(free) is int and free >= minimum, "GPU_BUSY_OR_MEMORY_UNKNOWN")


@contextmanager
def slot(minimum):
    from filelock import FileLock
    from .df13_cuda import peek_cuda
    lock = Path(tempfile.gettempdir()) / "xmodel-ext-cuda.lock"
    with FileLock(str(lock), timeout=0):
        peek = peek_cuda()
        require(peek["device_count"] == 1, "select one visible CUDA device")
        pressure(peek, minimum)
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        require(all(p.strip() == str(os.getpid()) for p in apps.splitlines() if p.strip()),
                "GPU_BUSY: external compute job")
        yield peek


def guarded(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if kwargs.get("device", "cuda") == "cpu":
            return fn(*args, **kwargs)
        if fn.__name__ == "execute_native_bounded" and not kwargs.get("approve_gpu"):
            return fn(*args, **kwargs)  # preserve existing explicit refusal
        with slot(2 * 1024**3):
            return fn(*args, **kwargs)
    return wrapped
