"""R6 07B GPU lease execution guard (migrates #97 gpu_slot; no GPU at import time).

#97's slot() used a temp filelock + peek_cuda + nvidia-smi PID check and never trusted
persisted leases. 07B keeps pressure(), slot() and guarded() boundaries for legacy
callers while adding physical device-UUID leases via DeviceLeaseManager:

- Cross-project mutual exclusion per physical device UUID; CPU calls run directly.
- Explicit approval (approve_gpu) and optional 07A capability admission are required
  before a new GPU lease is granted; live process/VRAM/unit state is always re-checked.
- Attributable cleanup (#99): on normal exit, Python exception, KeyboardInterrupt or
  SIGTERM (opt-in handle_term), the guard seals the cursor first and releases ONLY the
  exact lease_id + leaseGeneration it owns -- never a newer owner's lease and never
  any external process.
"""
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading

from ..contracts import require
from .leases import (
    DEFAULT_MIN_FREE_MEMORY_BYTES,
    DeviceLeaseManager,
    LeaseGrant,
    LeaseUnavailable,
)

__all__ = [
    "DEFAULT_MINIMUM_FREE_BYTES", "pressure", "slot", "guarded", "gpu_lease",
    "LeaseExecution", "LeaseGrant", "LeaseUnavailable",
]

DEFAULT_MINIMUM_FREE_BYTES = DEFAULT_MIN_FREE_MEMORY_BYTES


def pressure(peek, minimum):
    require(isinstance(peek, dict), "CUDA observation mapping required")
    free = peek.get("free_memory_bytes")
    require(type(free) is int and free >= minimum, "GPU_BUSY_OR_MEMORY_UNKNOWN")


@contextmanager
def slot(minimum, *, lock_path=None, peek=None, runner=None):
    """Legacy single-visible-CUDA filelock slot (kept for non-store callers).

    External compute jobs on the device cause refusal; they are never killed.
    """
    from filelock import FileLock
    from .df13_cuda import peek_cuda
    lock = Path(lock_path) if lock_path is not None else Path(tempfile.gettempdir()) / "xmodel-ext-cuda.lock"
    with FileLock(str(lock), timeout=0):
        info = peek if peek is not None else peek_cuda()
        require(isinstance(info, dict) and info.get("device_count") == 1,
                "select one visible CUDA device")
        pressure(info, minimum)
        argv = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
        if runner is not None:
            proc = runner(argv, timeout=10)
            out = proc.get("stdout", b"") if isinstance(proc, dict) else getattr(proc, "stdout", b"")
            if isinstance(out, bytes):
                out = out.decode("utf-8", errors="replace")
        else:
            out = subprocess.check_output(argv, text=True, timeout=10, shell=False)
        apps = str(out or "")
        require(all(p.strip() == str(os.getpid()) for p in apps.splitlines() if p.strip()),
                "GPU_BUSY: external compute job")
        yield info


class LeaseExecution:
    """Handle yielded inside gpu_lease for committing, sealing and stopping cleanly."""

    def __init__(self, manager, grant, *, seal_cursor=None):
        self.manager = manager
        self.grant = grant
        self.seal_cursor = seal_cursor
        self.closed = False
        self.last_stop_reason = None

    @property
    def job_id(self):
        return self.grant.job_id

    @property
    def owner(self):
        return self.grant.owner

    @property
    def lease_generation(self):
        return self.grant.lease_generation

    @property
    def leaseGeneration(self):
        return self.grant.lease_generation

    @property
    def generation(self):
        return self.grant.lease_generation

    @property
    def lease_id(self):
        return self.grant.lease_id

    @property
    def device_uuid(self):
        return self.grant.device_uuid

    @property
    def resume_ref(self):
        return self.grant.resume_ref

    def attach_process(self, pid, *, unit_name=None):
        self._ensure_open()
        row = self.manager.attach_process(
            self.grant.job_id, self.grant.owner, self.grant.lease_generation, pid, unit_name=unit_name)
        self.grant = replace(self.grant, workload_pid=pid,
                             unit_name=unit_name or self.grant.unit_name)
        return row

    def heartbeat(self, ttl_seconds=None):
        self._ensure_open()
        return self.manager.heartbeat(self.grant.job_id, self.grant.owner, self.grant.lease_generation,
                                      ttl_seconds=ttl_seconds)

    def commit_stage(self, stage_id, receipt, *, verify_artifact, resume_ref=None):
        self._ensure_open()
        out = self.manager.commit_stage(
            self.grant.job_id, self.grant.owner, self.grant.lease_generation, stage_id, receipt,
            verify_artifact=verify_artifact, resume_ref=resume_ref, lease_id=self.grant.lease_id)
        if resume_ref is not None:
            self.grant = replace(self.grant, resume_ref=resume_ref)
        return out

    def should_stop(self, *, step=None, now=None, elapsed_seconds=None) -> bool:
        info = self.manager.should_stop(self.grant.job_id, step=step, now=now,
                                        elapsed_seconds=elapsed_seconds)
        self.last_stop_reason = info["reason"]
        return bool(info["should_stop"])

    def stop_info(self, *, step=None, now=None, elapsed_seconds=None) -> dict:
        info = self.manager.should_stop(self.grant.job_id, step=step, now=now,
                                        elapsed_seconds=elapsed_seconds)
        self.last_stop_reason = info["reason"]
        return info

    def _seal(self, explicit_ref=None):
        ref = explicit_ref if explicit_ref is not None else self.grant.resume_ref
        if self.seal_cursor is not None:
            cursor = self.seal_cursor()
            require(cursor is not None, "seal_cursor returned no resumable cursor")
            ref = cursor
        return ref

    def finish(self, state="SUCCEEDED", *, reason=None, detail=None, resume_ref=None,
               native_terminal=None, verify_artifact=None, require_native_terminal=False):
        """Explicitly finish current lease and release it (fenced by lease_id+generation)."""
        if self.closed:
            return self.manager.get_job(self.grant.job_id)
        if state in ("SUCCEEDED", "COMPLETE"):
            if native_terminal is not None:
                require(callable(verify_artifact) and verify_artifact(native_terminal) is True,
                        "native terminal verification failed")
            elif require_native_terminal:
                raise ValueError("native terminal receipt required for GPU job completion")
        eff_ref = resume_ref
        if eff_ref is None and state in ("PAUSED", "INTERRUPTED", "WAITING_EXTERNAL"):
            eff_ref = self._seal(None)
        out = self.manager.release(
            self.grant.job_id, self.grant.owner, self.grant.lease_generation, state=state,
            reason=reason or state, resume_ref=eff_ref, detail=detail,
            expected_lease_id=self.grant.lease_id)
        self.closed = True
        return out

    def pause(self, *, resume_ref=None):
        if self.closed:
            return self.manager.get_job(self.grant.job_id)
        eff_ref = self._seal(resume_ref)
        out = self.manager.pause(self.grant.job_id, self.grant.owner, self.grant.lease_generation,
                                 resume_ref=eff_ref)
        self.closed = True
        return out

    def wait_external(self, *, cursor_ref=None, resume_ref=None):
        if self.closed:
            return self.manager.get_job(self.grant.job_id)
        eff_ref = cursor_ref if cursor_ref is not None else self._seal(resume_ref)
        out = self.manager.wait_external(self.grant.job_id, self.grant.owner, self.grant.lease_generation,
                                         cursor_ref=eff_ref)
        self.closed = True
        return out

    def _cleanup_on_exit(self, exc):
        if self.closed:
            return
        manager = self.manager
        grant = self.grant
        # Only seal local cursor when we still own the live lease; release itself is
        # idempotent and fenced by lease_id + generation either way.
        eff_ref = grant.resume_ref
        if self.seal_cursor is not None and manager.can_commit(
                grant.job_id, grant.owner, grant.lease_generation, lease_id=grant.lease_id):
            try:
                cursor = self.seal_cursor()
                if cursor is not None:
                    eff_ref = cursor
            except Exception:
                eff_ref = grant.resume_ref  # best-effort cursor seal; still release lease

        if exc is None:
            # Clean exit without explicit finish() is NOT treated as verified SUCCEEDED.
            state, reason, detail = "INTERRUPTED", "CONTEXT_EXIT_WITHOUT_FINISH", (
                "gpu_lease context exited without explicit finish/commit")
        else:
            state = "INTERRUPTED"
            if isinstance(exc, KeyboardInterrupt):
                reason = "SIGTERM" if "SIGTERM" in str(exc) else "KEYBOARD_INTERRUPT"
                detail = str(exc) or "interrupted"
            else:
                reason = "EXCEPTION:" + type(exc).__name__
                detail = type(exc).__name__
        try:
            manager.release(grant.job_id, grant.owner, grant.lease_generation, state=state,
                            reason=reason, resume_ref=eff_ref, detail=detail,
                            expected_lease_id=grant.lease_id)
        except Exception:
            # Never mask the original exception or resurrect a superseded lease.
            pass
        self.closed = True

    def _ensure_open(self):
        if self.closed:
            raise ValueError("lease execution handle already closed")


@contextmanager
def gpu_lease(store_or_manager, job_id, owner, *, device_uuid=None, project_id=None,
              minimum=DEFAULT_MINIMUM_FREE_BYTES, ttl=60, approve_gpu=False,
              capability_snapshot=None, resume_ref=None, stop_after=None,
              inspector=None, runner=None, environment=None, server_timezone=None,
              unit_name=None, workload_pid=None, owner_pid=None, tracked_units=(),
              wait=False, timeout=None, poll_interval=5.0, on_wait=None,
              seal_cursor=None, handle_term=False, auto_heartbeat=True, now=None):
    """Context manager holding a verified GPU (or CPU kind) lease with heartbeat.

    Explicit work success must be committed via `yield`ed handle's `.finish(...)`
    (optionally verifying native_terminal via server callback); falling out of the
    block without finish() releases the lease as INTERRUPTED with sealed resume_ref.
    """
    manager = store_or_manager if isinstance(store_or_manager, DeviceLeaseManager) else DeviceLeaseManager(
        store_or_manager, inspector=inspector, runner=runner, environment=environment,
        server_timezone=server_timezone, min_free_memory_bytes=minimum)

    try:
        existing = manager.get_job(job_id)
    except KeyError:
        existing = None
    if existing is None:
        require(project_id is not None, "project_id required to auto-enqueue job_id")
        kind = "gpu" if device_uuid is not None else "cpu"
        manager.enqueue(job_id, project_id, kind=kind, device_uuid=device_uuid,
                        resume_ref=resume_ref, stop_after=stop_after, unit_name=unit_name,
                        tracked_units=tracked_units, confirmed=bool(approve_gpu), now=now)
    else:
        if device_uuid is None and existing["kind"] == "gpu":
            device_uuid = existing["device_uuid"]

    common = dict(ttl_seconds=ttl, approve_gpu=approve_gpu, capability_snapshot=capability_snapshot,
                  resume_ref=resume_ref, workload_pid=workload_pid, owner_pid=owner_pid,
                  unit_name=unit_name, min_free_memory_bytes=minimum, project_id=project_id,
                  tracked_units=tracked_units)
    if wait:
        grant = manager.wait_for_lease(
            job_id, owner, device_uuid=device_uuid,
            timeout=timeout if timeout is not None else 60.0, poll_interval=poll_interval,
            on_wait=on_wait, now=now, **common)
    else:
        grant = manager.acquire(job_id, device_uuid, owner=owner, now=now, **common)

    execution = LeaseExecution(manager, grant, seal_cursor=seal_cursor)
    hb = None
    if auto_heartbeat:
        interval = min(max(float(ttl) / 4.0, 0.05), 30.0)
        hb = manager.maintain_lease(job_id, owner, grant.lease_generation, ttl_seconds=ttl,
                                    interval=interval).start()

    previous_handler = None
    installed_signal = False

    def _term_handler(signum, frame):
        raise KeyboardInterrupt("SIGTERM received; sealing cursor and releasing lease")

    if handle_term and threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        previous_handler = signal.signal(signal.SIGTERM, _term_handler)
        installed_signal = True

    exc = None
    try:
        yield execution
    except BaseException as caught:
        exc = caught
        raise
    finally:
        if hb is not None:
            hb.stop()
        if installed_signal:
            try:
                signal.signal(signal.SIGTERM, previous_handler)
            except (ValueError, TypeError):
                pass
        execution._cleanup_on_exit(exc)


def guarded(fn=None, *, store=None, manager=None, device_uuid=None,
            minimum=DEFAULT_MINIMUM_FREE_BYTES, ttl=60, inspector=None, runner=None):
    """Decorator: CPU calls pass straight through; GPU calls use lease guard or slot().

    Supports bare ``@guarded`` (#97 signature) and parameterized ``@guarded(store=...)``.
    When store/manager is supplied (or passed as keyword ``lease_store``), physical
    device lease + heartbeat is used instead of the legacy temp filelock.
    """
    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            if kwargs.get("device", "cuda") == "cpu":
                return func(*args, **kwargs)
            if func.__name__ == "execute_native_bounded" and not kwargs.get("approve_gpu"):
                return func(*args, **kwargs)  # preserve existing explicit refusal
            call_kwargs = dict(kwargs)
            lease_kw = {}
            for key in ("lease_owner", "lease_job_id", "lease_store", "lease_device_uuid",
                        "lease_workload_pid"):
                if key in call_kwargs:
                    lease_kw[key] = call_kwargs.pop(key)
            mgr = manager or store or lease_kw.get("lease_store")
            if mgr is None:
                with slot(minimum):
                    return func(*args, **call_kwargs)
            job_id = lease_kw.get("lease_job_id") or kwargs.get("job_id") or kwargs.get("run_id")
            owner = lease_kw.get("lease_owner") or kwargs.get("owner")
            require(job_id is not None and owner is not None,
                    "leased GPU execution requires job_id/lease_job_id and owner/lease_owner")
            dev = device_uuid or lease_kw.get("lease_device_uuid") or kwargs.get("device_uuid")
            with gpu_lease(mgr, job_id, owner, device_uuid=dev, minimum=minimum, ttl=ttl,
                           approve_gpu=bool(kwargs.get("approve_gpu")), inspector=inspector,
                           runner=runner,
                           workload_pid=lease_kw.get("lease_workload_pid", kwargs.get("workload_pid")),
                           project_id=kwargs.get("project_id")) as execution:
                result = func(*args, **call_kwargs)
                execution.finish("SUCCEEDED", resume_ref=kwargs.get("resume_ref"))
                return result
        return wrapped

    if fn is not None:
        return decorate(fn)
    return decorate
