"""R6 07B device lease, dispatch queue and crash/lease recovery.

Contract: ``job + deviceUUID -> leaseGeneration``.

Invariants (L2 execution semantics 1-3, L3 07B, and issue #99 inputs):
- Physical GPU exclusivity is global by physical ``device_uuid`` across projects and
  processes (SQLite ``BEGIN IMMEDIATE`` plus partial unique index on ACTIVE gpu leases).
  CPU leases use ``resource_kind='cpu'`` and never contend on that GPU index, so CPU jobs
  run in parallel and never wait behind GPU jobs.
- Every lease grant carries a monotonic ``leaseGeneration`` (monotonic per device and
  per job). Commits, heartbeats, pauses and releases require the current ACTIVE lease
  generation, matching owner and ``expires_at > now``; old generations cannot commit
  or release a newer lease. Receipt rows are keyed by ``(job_id, attempt, stage_id)``
  so retries/new attempts never overwrite prior attempt history.
- Queue entries persist ``priority``, ``created_at``, ``deadline``, ``timezone``,
  ``depends_on``, ``resume_ref`` and ``stop_after``. ``deadline`` is a dispatch cutoff:
  once passed, new dispatch stops while running jobs are protected and report whether
  they may finish naturally (``allow_finish_after_deadline``, default True).
- Lease expiry or owner silence NEVER implies a device is free. Expired/orphaned leases
  are reclaimed only after live cross-checks of workload process liveness, GPU compute
  processes and free VRAM, and systemd unit identity/cgroup state. Uncertain states
  WAIT with an explicit wait reason and never grant an overlapping GPU lease.
- External or still-live processes are NEVER killed: this module never calls ``os.kill``
  and never runs ``systemctl kill``/``stop`` on live units. The only unit action is a
  re-verified ``systemctl stop`` on a unit proven to be ``active/exited`` with ``MainPID=0``,
  empty cgroup processes and clean exit status 0 (or ``reset-failed`` on an empty failed
  unit), directly addressing #99's ``systemd-run --remain-after-exit`` leftover.
- PAUSED and WAITING_EXTERNAL seal their cursor (``resume_ref`` / ``seal_cursor``) before
  releasing the device lease. A paused/interrupted job without any resumable snapshot is
  explicitly ``retry_only`` (``resume`` refuses; only ``retry`` can queue a fresh attempt).
- GPU jobs start only after explicit approval (``approve_gpu`` or recorded ``confirmed``),
  optional fresh 07A capability admission, and live device resource verification.
- All observations run in short ``python -I -`` children (local argv or 07A SSH argv)
  with ``shell=False`` and controlled argv lists. No torch import, no CUDA context in
  the API process, no raw SSH keys, no external lease shell scripts executed.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import inspect
import math
import re
import sqlite3
import sys
import threading
import time
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..contracts import canonical, digest, loads, require
from ..contracts.legacy import ContractError
from .state import StateConflict

# ---------------------------------------------------------------------------
# Constants and wait reason codes
# ---------------------------------------------------------------------------

DEFAULT_TTL_SECONDS = 60
DEFAULT_MIN_FREE_MEMORY_BYTES = 2 * 1024**3
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
MAX_TTL_SECONDS = 3600
CPU_DEVICE_KEY = "CPU"

JOB_TERMINAL_STATES = frozenset({"SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED"})
JOB_SUCCESS_STATES = frozenset({"SUCCEEDED", "COMPLETE"})
DEPENDENCY_FAILED_STATES = frozenset({"FAILED", "CANCELLED", "BLOCKED"})
RELEASE_NEXT_STATES = frozenset({
    "SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "PAUSED", "WAITING_EXTERNAL",
    "INTERRUPTED", "QUEUED",
})

# Machine-readable wait / block codes stored in job_queue.wait_reason.
DEPENDENCY_PENDING = "DEPENDENCY_PENDING"
DEPENDENCY_FAILED = "DEPENDENCY_FAILED"
DEADLINE_WINDOW_CLOSED = "DEADLINE_WINDOW_CLOSED"
STOP_AFTER_REACHED = "STOP_AFTER_REACHED"
JOB_NOT_QUEUED = "JOB_NOT_QUEUED"
APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
CAPABILITY_HOLD = "CAPABILITY_HOLD"
DEVICE_MISMATCH = "DEVICE_MISMATCH"
DEVICE_NOT_PRESENT = "DEVICE_NOT_PRESENT"
GPU_LEASE_ACTIVE = "GPU_LEASE_ACTIVE"
QUEUE_ORDER = "QUEUE_ORDER"
LIVE_RESOURCE_UNKNOWN = "LIVE_RESOURCE_UNKNOWN"
EXTERNAL_GPU_PROCESS = "EXTERNAL_GPU_PROCESS"
GPU_MEMORY_LOW = "GPU_MEMORY_LOW"
OLD_LEASE_PROCESS_ALIVE = "OLD_LEASE_PROCESS_ALIVE"
OLD_LEASE_UNIT_ACTIVE = "OLD_LEASE_UNIT_ACTIVE"
OLD_LEASE_UNCERTAIN = "OLD_LEASE_UNCERTAIN"

# Codes for which sleeping until timeout cannot change the outcome without an
# external action that raises/wakes on its own (deadline, approval, deps failure...).
NON_RETRYABLE_WAIT_CODES = frozenset({
    "JOB_TERMINAL", JOB_NOT_QUEUED, DEPENDENCY_FAILED, DEADLINE_WINDOW_CLOSED,
    STOP_AFTER_REACHED, APPROVAL_REQUIRED, CAPABILITY_HOLD, DEVICE_MISMATCH,
    DEVICE_NOT_PRESENT,
})

# Codes describing device-wide contention (used to explain idle devices to 07C).
DEVICE_BLOCK_CODES = frozenset({
    GPU_LEASE_ACTIVE, LIVE_RESOURCE_UNKNOWN, EXTERNAL_GPU_PROCESS, GPU_MEMORY_LOW,
    OLD_LEASE_PROCESS_ALIVE, OLD_LEASE_UNIT_ACTIVE, OLD_LEASE_UNCERTAIN,
    DEVICE_NOT_PRESENT,
})

UNIT_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,200}\.service\Z")
DEVICE_UUID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:_-]{0,127}\Z")
_JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")

_CONDITIONS_LOCK = threading.Lock()
_DB_CONDITIONS = {}


def _condition_for(path) -> threading.Condition:
    """Per-SQLite-file condition variable shared by managers in this process."""
    from pathlib import Path
    key = str(Path(path).resolve())
    with _CONDITIONS_LOCK:
        cond = _DB_CONDITIONS.get(key)
        if cond is None:
            cond = threading.Condition()
            _DB_CONDITIONS[key] = cond
        return cond


# ---------------------------------------------------------------------------
# Validation, timezone and server-time helpers
# ---------------------------------------------------------------------------


def _finite(value, label):
    require(isinstance(value, (int, float)) and type(value) is not bool and math.isfinite(value),
            label + " must be a finite number")
    return float(value)


def _device_uuid(value):
    require(isinstance(value, str) and DEVICE_UUID_RE.fullmatch(value) is not None,
            "invalid physical device UUID")
    return value


def _unit_name(value):
    require(isinstance(value, str) and UNIT_NAME_RE.fullmatch(value) is not None,
            "invalid systemd unit name")
    return value


def _job_id(value):
    require(isinstance(value, str) and _JOB_ID_RE.fullmatch(value) is not None, "invalid job_id")
    return value


def _owner_token(value):
    require(isinstance(value, str) and 0 < len(value) <= 128 and "\x00" not in value,
            "invalid owner token")
    return value


def parse_timezone(value, *, default=None):
    """Parse IANA zone name or fixed offset ('+08:00', '-0500', 'UTC+8') to tzinfo."""
    if value is None or value == "":
        if default is not None:
            return default if not isinstance(default, str) else parse_timezone(default)
        return datetime.now().astimezone().tzinfo
    if isinstance(value, timezone):
        return value
    if hasattr(value, "utcoffset") and not isinstance(value, str):
        return value
    require(isinstance(value, str), "timezone must be an IANA name or UTC offset string")
    text = value.strip()
    require(bool(text), "timezone string must not be empty")
    if text in ("UTC", "utc", "Z"):
        return timezone.utc
    m = re.fullmatch(r"(?:UTC)?([+-])(\d{1,2})(?::?(\d{2}))?", text, flags=re.I)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hours = int(m.group(2))
        minutes = int(m.group(3) or 0)
        require(hours < 24 and minutes < 60, "UTC offset out of range")
        delta = sign * timedelta(hours=hours, minutes=minutes)
        require(abs(delta) < timedelta(hours=24), "UTC offset out of range")
        return timezone(delta)
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError):
        raise ContractError("unknown timezone: " + text)


def _format_offset(dt) -> str:
    off = dt.utcoffset()
    if off is None:
        return ""
    total = int(off.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def timezone_label(tzinfo, reference_dt=None) -> str:
    key = getattr(tzinfo, "key", None)
    if isinstance(key, str) and key:
        return key
    if tzinfo is timezone.utc:
        return "UTC"
    ref = reference_dt or datetime.now(tzinfo)
    off = _format_offset(ref)
    if off:
        return off
    return ref.tzname() or "UTC"


def server_time_context(now, server_timezone=None) -> dict:
    """Server epoch time plus timezone label, UTC offset and local ISO timestamp."""
    now_f = _finite(now, "server_time")
    tz = parse_timezone(server_timezone)
    local_dt = datetime.fromtimestamp(now_f, tz)
    return {
        "server_time": now_f,
        "server_timezone": timezone_label(tz, local_dt),
        "server_utc_offset": _format_offset(local_dt),
        "server_time_local": local_dt.isoformat(),
    }


def parse_deadline(deadline, timezone_value=None, server_timezone=None) -> float | None:
    """Parse epoch seconds or ISO-8601 datetime into epoch seconds.

    Naive ISO datetimes are interpreted in ``timezone_value`` (or ``server_timezone``
    when omitted). Timezone-aware ISO strings keep their explicit offset. Nonexistent
    DST local times and non-finite values are rejected.
    """
    if deadline is None:
        return None
    if isinstance(deadline, (int, float)) and type(deadline) is not bool:
        val = _finite(deadline, "deadline")
        require(val > 0, "deadline epoch must be positive")
        return val
    require(isinstance(deadline, str) and bool(deadline.strip()), "deadline must be epoch or ISO-8601 string")
    text = deadline.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        raise ContractError("invalid ISO-8601 deadline: " + deadline)
    if dt.tzinfo is None:
        tz = parse_timezone(timezone_value if timezone_value is not None else server_timezone)
        candidate = dt.replace(tzinfo=tz)
        roundtrip = candidate.astimezone(timezone.utc).astimezone(tz).replace(tzinfo=None)
        require(roundtrip == dt, "nonexistent local deadline time in timezone (DST gap)")
        dt = candidate
    return dt.timestamp()


def _format_iso_at(epoch, timezone_value=None) -> str | None:
    if epoch is None:
        return None
    tz = parse_timezone(timezone_value)
    return datetime.fromtimestamp(epoch, tz).isoformat()


def _encode_ref(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        require(0 < len(value) <= 4096 and "\x00" not in value, "invalid resume_ref string")
        return value
    if isinstance(value, dict):
        return canonical(value).decode("utf-8")
    raise ContractError("resume_ref must be a string reference or mapping")


def _decode_ref(raw):
    if raw is None:
        return None
    if isinstance(raw, str) and raw.startswith("{"):
        try:
            parsed = loads(raw)
            if type(parsed) is dict:
                return parsed
        except Exception:
            pass
    return raw


def _normalize_stop_after(value):
    """Validate and canonicalize stop_after into an int or normalized dict."""
    if value is None:
        return None
    if isinstance(value, int) and type(value) is not bool:
        require(1 <= value <= 10**9, "stop_after step must be >= 1")
        return value
    require(type(value) is dict and bool(value), "stop_after must be positive int or non-empty dict")
    allowed = {"step", "max_steps", "seconds", "minutes", "at"}
    require(set(value) <= allowed, "unsupported stop_after fields")
    out = {}
    if "step" in value or "max_steps" in value:
        step = value.get("step", value.get("max_steps"))
        require(type(step) is int and 1 <= step <= 10**9, "stop_after.step must be integer >= 1")
        out["step"] = step
    if "seconds" in value:
        sec = _finite(value["seconds"], "stop_after.seconds")
        require(sec > 0, "stop_after.seconds must be > 0")
        out["seconds"] = sec
    if "minutes" in value:
        mins = _finite(value["minutes"], "stop_after.minutes")
        require(mins > 0, "stop_after.minutes must be > 0")
        out["seconds"] = mins * 60.0
    if "at" in value:
        out["at"] = parse_deadline(value["at"])
    require(bool(out), "stop_after must specify at least one condition")
    return out


def stop_after_reached(stop_after, *, step=None, now=None, started_at=None, elapsed_seconds=None) -> bool:
    """Deterministic cooperative stop check for a running job at a safe boundary."""
    if stop_after is None:
        return False
    cfg = _normalize_stop_after(stop_after)
    if isinstance(cfg, int):
        cfg = {"step": cfg}
    if "step" in cfg and step is not None:
        require(type(step) is int and step >= 0, "step must be non-negative int")
        if step >= cfg["step"]:
            return True
    if "seconds" in cfg:
        elapsed = elapsed_seconds
        if elapsed is None and now is not None and started_at is not None:
            elapsed = _finite(now, "now") - _finite(started_at, "started_at")
        if elapsed is not None and _finite(elapsed, "elapsed_seconds") >= cfg["seconds"]:
            return True
    if "at" in cfg and now is not None:
        if _finite(now, "now") >= cfg["at"]:
            return True
    return False


def format_retry_log(info: dict) -> str:
    """Single-line retry/wait log with server time, timezone, reason and duration (#99)."""
    local = info.get("server_time_local") or ""
    tz = info.get("server_timezone") or ""
    code = info.get("reason_code") or info.get("reason") or "UNKNOWN"
    waited = info.get("waiting_seconds", info.get("duration_seconds", 0.0))
    job = info.get("job_id") or "-"
    device = info.get("device_uuid") or "-"
    text = str(info.get("reason_detail") or info.get("detail") or "")
    return (f"{local} [{tz}] job={job} device={device} reason={code} "
            f"waited={float(waited):.3f}s {text}").strip()


# ---------------------------------------------------------------------------
# Self-contained probe/action functions (also embedded into `python -I -` scripts)
# These functions must not reference module globals beyond stdlib imported in prelude.
# ---------------------------------------------------------------------------


def _child_parse_int(text):
    if isinstance(text, int) and not isinstance(text, bool):
        return text
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s and (s.isdigit() or (s[0] == "-" and s[1:].isdigit())):
        return int(s)
    return None


def _child_parse_mib_bytes(text):
    import re as _re
    if not isinstance(text, str):
        return None
    s = text.strip()
    if _re.fullmatch(r"\d+(?:\.\d+)?", s):
        return int(float(s) * 1024 * 1024)
    return None


def _child_parse_compute_apps(text, device_uuid, has_gpu_uuid):
    """Parse nvidia-smi compute-apps CSV; never silently drop malformed process rows."""
    processes = []
    ok = True
    if not isinstance(text, str):
        return {"processes": processes, "ok": False}
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split(",")]
        if has_gpu_uuid:
            if len(cells) < 3:
                ok = False
                continue
            gpu_id, pid_raw, mem_raw = cells[0], cells[1], cells[2]
            unmapped = gpu_id in ("", "N/A", "[N/A]", "[Not Supported]")
            if gpu_id != device_uuid and not unmapped:
                continue  # another physical GPU's compute process
        else:
            if len(cells) < 2:
                ok = False
                continue
            pid_raw, mem_raw = cells[0], cells[1]
        pid = _child_parse_int(pid_raw)
        if type(pid) is not int or pid <= 0:
            ok = False
            continue
        processes.append({"pid": pid, "memory_bytes": _child_parse_mib_bytes(mem_raw)})
    processes.sort(key=lambda item: item["pid"])
    return {"processes": processes, "ok": ok}


def _child_parse_systemctl_show(text, fallback_name):
    """Parse `systemctl show` key=value output, splitting only on the first '='."""
    props = {}
    if isinstance(text, str):
        for line in text.splitlines():
            if "=" in line:
                key, val = line.split("=", 1)
                props[key.strip()] = val.strip()
    name = props.get("Id") or fallback_name
    load_state = props.get("LoadState")
    active_state = props.get("ActiveState")
    sub_state = props.get("SubState")
    main_pid = _child_parse_int(props.get("MainPID")) if "MainPID" in props else None
    control_group = (props.get("ControlGroup") or "") if "ControlGroup" in props else None
    exec_main_status = _child_parse_int(props.get("ExecMainStatus")) if "ExecMainStatus" in props else None
    exec_start = props.get("ExecStart") if "ExecStart" in props else None
    return {
        "name": name,
        "load_state": load_state,
        "active_state": active_state,
        "sub_state": sub_state,
        "main_pid": main_pid,
        "control_group": control_group,
        "exec_main_status": exec_main_status,
        "exec_start": exec_start,
    }


def _child_read_cgroup_pids(control_group):
    """Read cgroup.procs process ids; '' means no cgroup ([]), unreadable means None."""
    import os as _os
    if control_group == "":
        return []
    if not isinstance(control_group, str) or not control_group.startswith("/") or ".." in control_group:
        return None
    if not _os.path.isdir("/sys/fs/cgroup"):
        return None
    path = "/sys/fs/cgroup" + control_group.rstrip("/") + "/cgroup.procs"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
    except OSError:
        return None
    pids = []
    for token in raw.split():
        pid = _child_parse_int(token)
        if type(pid) is not int or pid <= 0:
            return None
        pids.append(pid)
    return sorted(set(pids))


def _child_pid_alive(pid):
    """Read-only process liveness via /proc (never signals a process). Zombies are dead."""
    import os as _os
    if type(pid) is not int or pid <= 0:
        return None
    if not _os.path.isdir("/proc"):
        return None
    proc_dir = "/proc/%d" % pid
    if not _os.path.isdir(proc_dir):
        return False
    try:
        with open(proc_dir + "/stat", "r", encoding="utf-8", errors="replace") as handle:
            data = handle.read()
        rparen = data.rfind(")")
        if rparen != -1 and rparen + 2 < len(data):
            if data[rparen + 2] in ("Z", "X"):
                return False
    except OSError:
        return not _os.path.isdir(proc_dir) if _os.path.isdir(proc_dir) else False
    return True


def _child_unit_probe(unit_name, systemctl):
    """Read-only systemctl show + cgroup.procs probe for one unit. Never stops units."""
    import re as _re
    import subprocess as _sp
    if not _re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,200}\.service", unit_name or ""):
        return {"name": unit_name, "unknown": True}
    argv = [systemctl, "show", unit_name, "--no-page",
            "-p", "Id", "-p", "LoadState", "-p", "ActiveState", "-p", "SubState",
            "-p", "MainPID", "-p", "ControlGroup", "-p", "ExecMainStatus", "-p", "ExecStart"]
    try:
        proc = _sp.run(argv, shell=False, stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=8)
    except Exception:
        return {"name": unit_name, "unknown": True}
    if proc.returncode != 0:
        return {"name": unit_name, "unknown": True, "returncode": int(proc.returncode)}
    unit = _child_parse_systemctl_show(proc.stdout.decode("utf-8", errors="replace"), unit_name)
    unit["cgroup_pids"] = _child_read_cgroup_pids(unit.get("control_group"))
    main_pid = unit.get("main_pid")
    if type(main_pid) is int and main_pid > 0:
        unit["main_pid_alive"] = _child_pid_alive(main_pid)
    else:
        unit["main_pid_alive"] = None
    return unit


def stale_unit_cleanup_decision(unit, action="stop"):
    """Pure #99 gate deciding whether a leftover systemd unit may be safely cleaned.

    Returns dict with actionable / absent / live_process / uncertain / reason.
    - absent=True: unit is not-found or inactive/dead; non-blocking, nothing to run.
    - actionable=True: only when MainPID==0 (exact int 0), cgroup explicitly empty
      (ControlGroup=='' or cgroup_pids==[]) AND (active/exited with exit status 0 for
      'stop', or failed for 'reset-failed'). Never kills or signals any PID.
    - live_process=True: unit has or may have live processes; blocks lease and must
      never be stopped by the lease reclaimer.
    - uncertain=True: state cannot be verified; blocks lease acquisition (wait).
    """
    if type(unit) is not dict or action not in ("stop", "reset-failed"):
        return {"actionable": False, "absent": False, "live_process": False, "uncertain": True,
                "action": None, "reason": "invalid unit record or action"}
    if unit.get("unknown") is True or unit.get("active_state") is None or unit.get("sub_state") is None:
        return {"actionable": False, "absent": False, "live_process": False, "uncertain": True,
                "action": None, "reason": "unit state unknown"}
    load_state = unit.get("load_state")
    active_state = unit.get("active_state")
    sub_state = unit.get("sub_state")
    if load_state == "not-found":
        return {"actionable": False, "absent": True, "live_process": False, "uncertain": False,
                "action": None, "reason": "unit not found"}
    if load_state is None:
        return {"actionable": False, "absent": False, "live_process": False, "uncertain": True,
                "action": None, "reason": "LoadState missing"}
    if active_state == "inactive" and sub_state == "dead":
        return {"actionable": False, "absent": True, "live_process": False, "uncertain": False,
                "action": None, "reason": "unit inactive/dead"}

    main_pid = unit.get("main_pid")
    main_pid_zero = type(main_pid) is int and main_pid == 0
    cg_pids = unit.get("cgroup_pids")
    # Explicit non-empty cgroup.procs always blocks; empty list confirms empty; None
    # is acceptable only when systemd explicitly reports no ControlGroup ('').
    cgroup_empty = (cg_pids == []) or (cg_pids is None and unit.get("control_group") == "")
    cgroup_live = isinstance(cg_pids, list) and len(cg_pids) > 0
    if not main_pid_zero or not cgroup_empty:
        live = (type(main_pid) is int and main_pid > 0) or cgroup_live
        # main_pid>0 might be a stale systemd field; still never reclaim while unconfirmed.
        return {"actionable": False, "absent": False, "live_process": True if live else False,
                "uncertain": not live, "action": None,
                "reason": "MainPID/cgroup not confirmed empty (MainPID=%r)" % (main_pid,)}

    if action == "stop":
        if active_state == "active" and sub_state == "exited":
            status = unit.get("exec_main_status")
            if type(status) is int and status == 0:
                return {"actionable": True, "absent": False, "live_process": False, "uncertain": False,
                        "action": "stop", "reason": "verified active/exited MainPID=0 empty cgroup exit 0"}
            return {"actionable": False, "absent": False, "live_process": False, "uncertain": True,
                    "action": None, "reason": "active/exited unit exit status not confirmed 0"}
        live = active_state in ("activating",) or sub_state in ("running", "activating") or active_state == "active"
        return {"actionable": False, "absent": False, "live_process": live, "uncertain": not live,
                "action": None, "reason": "unit state %s/%s is not active/exited" % (active_state, sub_state)}

    # action == 'reset-failed': only clear failed state on a unit already MainPID=0 + empty cgroup.
    if active_state == "failed":
        return {"actionable": True, "absent": False, "live_process": False, "uncertain": False,
                "action": "reset-failed", "reason": "verified failed unit with MainPID=0 and empty cgroup"}
    return {"actionable": False, "absent": False, "live_process": False, "uncertain": True,
            "action": None, "reason": "unit is not in failed state for reset-failed"}


def _child_lease_collect(config):
    """Collect GPU process/VRAM, unit and server-time facts on the target host (read-only)."""
    import datetime as _dt
    import os as _os
    import subprocess as _sp
    device_uuid = config["device_uuid"]
    unit_names = list(config.get("unit_names") or [])
    pids = list(config.get("pids") or [])
    nvidia_smi = config.get("nvidia_smi") or "nvidia-smi"
    systemctl = config.get("systemctl") or "systemctl"

    server_time = time.time()
    local_dt = _dt.datetime.now().astimezone()
    offset_raw = local_dt.strftime("%z")
    utc_offset = (offset_raw[:3] + ":" + offset_raw[3:]) if len(offset_raw) == 5 else (offset_raw or None)
    tz_label = None
    try:
        if _os.path.isfile("/etc/timezone"):
            with open("/etc/timezone", "r", encoding="utf-8", errors="replace") as fh:
                candidate = fh.read().strip()
            if candidate and len(candidate) <= 100 and "\n" not in candidate:
                tz_label = candidate
    except OSError:
        tz_label = None
    if not tz_label:
        tz_label = getattr(local_dt.tzinfo, "key", None) or local_dt.tzname() or utc_offset

    gpu_ok = False
    free_b = total_b = None
    device_present = False
    try:
        gpu_argv = [nvidia_smi, "--query-gpu=index,uuid,memory.total,memory.free",
                    "--format=csv,noheader,nounits"]
        gp = _sp.run(gpu_argv, shell=False, stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=8)
        if gp.returncode == 0:
            gpu_ok = True
            for line in gp.stdout.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                cells = [c.strip() for c in line.split(",")]
                if len(cells) >= 4 and cells[1] == device_uuid:
                    device_present = True
                    total_b = _child_parse_mib_bytes(cells[2])
                    free_b = _child_parse_mib_bytes(cells[3])
    except Exception:
        gpu_ok = False

    apps_ok = False
    processes = []
    try:
        app_argv = [nvidia_smi, "--query-compute-apps=gpu_uuid,pid,used_memory",
                    "--format=csv,noheader,nounits"]
        ap = _sp.run(app_argv, shell=False, stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=8)
        has_gpu_uuid = True
        if ap.returncode != 0:
            has_gpu_uuid = False
            app_argv = [nvidia_smi, "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits"]
            ap = _sp.run(app_argv, shell=False, stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=8)
        if ap.returncode == 0:
            parsed = _child_parse_compute_apps(ap.stdout.decode("utf-8", errors="replace"),
                                               device_uuid, has_gpu_uuid)
            apps_ok = bool(parsed["ok"])
            processes = parsed["processes"]
    except Exception:
        apps_ok = False
        processes = []

    alive_pids = {}
    for pid in pids:
        if type(pid) is int and pid > 0:
            alive_pids[str(pid)] = _child_pid_alive(pid)

    units = {}
    for uname in unit_names:
        if isinstance(uname, str):
            uinfo = _child_unit_probe(uname, systemctl)
            units[uname] = uinfo
            mp = uinfo.get("main_pid")
            if type(mp) is int and mp > 0 and str(mp) not in alive_pids:
                alive_pids[str(mp)] = _child_pid_alive(mp)

    observed = bool(gpu_ok and device_present and free_b is not None)
    return {
        "device_uuid": device_uuid,
        "observed": observed,
        "device_present": bool(device_present),
        "processes_observed": bool(apps_ok),
        "free_memory_bytes": free_b,
        "total_memory_bytes": total_b,
        "utilization_percent": None,
        "processes": processes,
        "alive_pids": alive_pids,
        "units": units,
        "server_time": server_time,
        "server_timezone": tz_label,
        "server_utc_offset": utc_offset,
        "detail": {"gpu_query_ok": gpu_ok},
    }


def _child_reclaim_unit(config):
    """Re-verify unit identity/state on target host and only then stop/reset-failed it."""
    import re as _re
    import subprocess as _sp
    unit_name = config.get("unit_name") or ""
    action = config.get("action") or "stop"
    systemctl = config.get("systemctl") or "systemctl"
    if not _re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,200}\.service", unit_name):
        return {"ok": False, "performed": False, "returncode": None, "reason": "invalid unit name",
                "before": None, "after": None}
    before = _child_unit_probe(unit_name, systemctl)
    decision = stale_unit_cleanup_decision(before, action)
    if not decision["actionable"]:
        return {"ok": bool(decision.get("absent")), "performed": False, "returncode": None,
                "reason": decision["reason"], "decision": decision, "before": before, "after": before}
    rc = None
    try:
        proc = _sp.run(["systemctl", action, unit_name], shell=False,
                       stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=15)
        rc = int(proc.returncode)
    except Exception:
        rc = None
    after = _child_unit_probe(unit_name, systemctl)
    clean_after = (
        isinstance(after, dict) and not after.get("unknown")
        and (after.get("load_state") == "not-found"
             or (after.get("active_state") == "inactive" and after.get("sub_state") == "dead"))
    )
    ok = (rc == 0 and clean_after)
    return {"ok": bool(ok), "performed": True, "returncode": rc,
            "reason": decision["reason"] if ok else "unit cleanup command did not reach verified clean state",
            "decision": decision, "before": before, "after": after}


# _PID_ONLY_SCRIPT kept simple: build_pid_probe_script builds self-contained source.


def build_lease_probe_script(config: dict) -> str:
    """Self-contained stdlib child script source for `python -I -` (read-only)."""
    require(type(config) is dict and isinstance(config.get("device_uuid"), str), "probe config required")
    encoded = canonical(config).decode("utf-8")
    parts = [
        "import json, sys, time\n",
        inspect.getsource(_child_parse_int), "\n",
        inspect.getsource(_child_parse_mib_bytes), "\n",
        inspect.getsource(_child_parse_compute_apps), "\n",
        inspect.getsource(_child_parse_systemctl_show), "\n",
        inspect.getsource(_child_read_cgroup_pids), "\n",
        inspect.getsource(_child_pid_alive), "\n",
        inspect.getsource(_child_unit_probe), "\n",
        inspect.getsource(_child_lease_collect), "\n",
        "_CFG = json.loads(" + repr(encoded) + ")\n",
        "sys.stdout.write(json.dumps(_child_lease_collect(_CFG), ensure_ascii=False, allow_nan=False))\n",
    ]
    return "".join(parts)


def build_lease_unit_action_script(unit_name: str, action: str = "stop", systemctl: str = "systemctl") -> str:
    """Self-contained child script that re-verifies then cleans one leftover unit."""
    _unit_name(unit_name)
    require(action in ("stop", "reset-failed"), "unsupported unit cleanup action")
    require(isinstance(systemctl, str) and re.fullmatch(r"[A-Za-z0-9_./\\-]+", systemctl) is not None
            and not systemctl.startswith("-"), "invalid systemctl reference")
    cfg = {"unit_name": unit_name, "action": action, "systemctl": systemctl}
    encoded = canonical(cfg).decode("utf-8")
    parts = [
        "import json, sys, time\n",
        inspect.getsource(_child_parse_int), "\n",
        inspect.getsource(_child_read_cgroup_pids), "\n",
        inspect.getsource(_child_pid_alive), "\n",
        inspect.getsource(_child_parse_systemctl_show), "\n",
        inspect.getsource(_child_unit_probe), "\n",
        inspect.getsource(stale_unit_cleanup_decision), "\n",
        inspect.getsource(_child_reclaim_unit), "\n",
        "_CFG = json.loads(" + repr(encoded) + ")\n",
        "sys.stdout.write(json.dumps(_child_reclaim_unit(_CFG), ensure_ascii=False, allow_nan=False))\n",
    ]
    return "".join(parts)


def build_pid_probe_script(pids) -> str:
    clean_pids = []
    for pid in pids:
        require(type(pid) is int and pid > 0, "pid must be positive integer")
        clean_pids.append(pid)
    encoded = canonical({"pids": clean_pids}).decode("utf-8")
    return (
        "import json, sys\n"
        + inspect.getsource(_child_pid_alive) + "\n"
        + "_CFG = json.loads(" + repr(encoded) + ")\n"
        + "sys.stdout.write(json.dumps({'alive': {str(p): _child_pid_alive(p) for p in _CFG['pids']}}))\n"
    )


# ---------------------------------------------------------------------------
# Observation data model and subprocess-based inspector (07A runner compatible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DeviceObservation:
    """Live observation of one physical GPU, related units and probed process PIDs."""

    device_uuid: str | None
    observed: bool = True
    device_present: bool = True
    processes_observed: bool = True
    free_memory_bytes: int | None = None
    total_memory_bytes: int | None = None
    utilization_percent: int | None = None
    processes: tuple = ()
    alive_pids: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    server_time: float | None = None
    server_timezone: str | None = None
    server_utc_offset: str | None = None
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.device_uuid is not None:
            _device_uuid(self.device_uuid)
        for name in ("observed", "device_present", "processes_observed"):
            require(type(getattr(self, name)) is bool, name + " must be bool")
        for name in ("free_memory_bytes", "total_memory_bytes", "utilization_percent"):
            val = getattr(self, name)
            require(val is None or (type(val) is int and val >= 0), name + " must be non-negative int or None")
        if self.server_time is not None:
            _finite(self.server_time, "server_time")
        procs = []
        for item in tuple(self.processes or ()):
            require(type(item) is dict and type(item.get("pid")) is int and item["pid"] > 0,
                    "observed process must have positive integer pid")
            mem = item.get("memory_bytes")
            require(mem is None or (type(mem) is int and mem >= 0), "process memory_bytes must be int or None")
            clean = {"pid": item["pid"], "memory_bytes": mem}
            if isinstance(item.get("name"), str):
                clean["name"] = item["name"]
            procs.append(clean)
        object.__setattr__(self, "processes", tuple(procs))
        alive = {}
        for key, val in dict(self.alive_pids or {}).items():
            ik = int(key) if isinstance(key, str) and key.isdigit() else key
            require(type(ik) is int and (val is None or type(val) is bool),
                    "alive_pids values must be True/False/None")
            alive[ik] = val
        object.__setattr__(self, "alive_pids", alive)
        units = {}
        for key, val in dict(self.units or {}).items():
            require(isinstance(key, str) and type(val) is dict, "units mapping invalid")
            u = dict(val)
            u.setdefault("name", key)
            units[key] = u
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "detail", dict(self.detail or {}))

    def to_dict(self) -> dict:
        return {
            "device_uuid": self.device_uuid, "observed": self.observed,
            "device_present": self.device_present, "processes_observed": self.processes_observed,
            "free_memory_bytes": self.free_memory_bytes, "total_memory_bytes": self.total_memory_bytes,
            "utilization_percent": self.utilization_percent,
            "processes": [dict(p) for p in self.processes],
            "alive_pids": {str(k): v for k, v in self.alive_pids.items()},
            "units": {k: dict(v) for k, v in self.units.items()},
            "server_time": self.server_time, "server_timezone": self.server_timezone,
            "server_utc_offset": self.server_utc_offset, "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, DeviceObservation):
            return value
        require(type(value) is dict, "device observation mapping required")
        allowed = set(cls.__dataclass_fields__)
        require(set(value) <= allowed, "unsupported device observation fields")
        return cls(**{k: value[k] for k in allowed if k in value})

    def __getitem__(self, key):
        return self.to_dict()[key]


class SubprocessLeaseInspector:
    """Live GPU/unit inspector over short `python -I -` children (local or SSH).

    Uses 07A EnvironmentSpec argv builders and default_probe_runner contract:
    ``runner(argv, *, input=bytes, timeout=float)`` returning a CompletedProcess-like
    object (or dict with returncode/stdout/stderr). Probe and cleanup scripts run with
    ``shell=False`` inside the target interpreter; no shell command strings, no torch.
    """

    def __init__(self, *, runner=None, environment=None, python_executable=None,
                 nvidia_smi="nvidia-smi", systemctl="systemctl", timeout=15.0):
        self.timeout = _finite(timeout, "probe timeout")
        require(self.timeout > 0, "probe timeout must be > 0")
        self.runner = runner  # None -> default_probe_runner from environments (lazy)
        self.environment = environment  # EnvironmentSpec or dict or None
        self.python_executable = python_executable
        for tool, label in ((nvidia_smi, "nvidia-smi"), (systemctl, "systemctl")):
            require(isinstance(tool, str) and re.fullmatch(r"[A-Za-z0-9_./\\-]+", tool) is not None
                    and not tool.startswith("-"), "invalid " + label + " reference")
        self.nvidia_smi = nvidia_smi
        self.systemctl = systemctl

    def _spec(self):
        from .environments import EnvironmentSpec
        if self.environment is None:
            return None
        if isinstance(self.environment, EnvironmentSpec):
            return self.environment
        return EnvironmentSpec.from_dict(self.environment)

    def _argv(self) -> list:
        from .environments import build_local_probe_argv, build_ssh_probe_argv
        spec = self._spec()
        if spec is None:
            exe = self.python_executable or sys.executable
            require(isinstance(exe, str) and bool(exe) and "\x00" not in exe, "invalid python executable")
            return [exe, "-I", "-"]
        if spec.transport == "local":
            return build_local_probe_argv(spec)
        return build_ssh_probe_argv(spec.ssh)

    @staticmethod
    def _proc_field(proc, name, default=None):
        if isinstance(proc, dict):
            return proc.get(name, default)
        return getattr(proc, name, default)

    def _run_script(self, script: str, timeout=None) -> tuple:
        from .environments import default_probe_runner
        runner = self.runner if self.runner is not None else default_probe_runner
        t = self.timeout if timeout is None else _finite(timeout, "timeout")
        argv = self._argv()
        try:
            proc = runner(list(argv), input=script.encode("utf-8"), timeout=t)
        except Exception as exc:
            return False, None, {"error_type": type(exc).__name__, "argv": argv}
        rc = self._proc_field(proc, "returncode", None)
        if rc != 0:
            return False, None, {"returncode": rc, "argv": argv}
        raw = self._proc_field(proc, "stdout", b"")
        try:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            payload = loads(text)
        except Exception:
            return False, None, {"error": "invalid JSON stdout", "argv": argv}
        if type(payload) is not dict:
            return False, None, {"error": "non-object JSON stdout", "argv": argv}
        return True, payload, {"returncode": 0, "argv": argv}

    def observe(self, device_uuid, *, unit_names=(), pids=(), now=None) -> DeviceObservation:
        _device_uuid(device_uuid)
        units_clean = sorted({_unit_name(u) for u in unit_names})
        pids_clean = sorted({int(p) for p in pids if type(p) is int and p > 0})
        cfg = {
            "device_uuid": device_uuid, "unit_names": units_clean, "pids": pids_clean,
            "nvidia_smi": self.nvidia_smi, "systemctl": self.systemctl,
        }
        ok, payload, meta = self._run_script(build_lease_probe_script(cfg))
        if not ok or payload is None:
            return DeviceObservation(device_uuid=device_uuid, observed=False, device_present=False,
                                     processes_observed=False, detail={"probe_failed": meta})
        payload.setdefault("device_uuid", device_uuid)
        if payload.get("device_uuid") != device_uuid:
            payload["device_uuid"] = device_uuid
            payload["observed"] = False
        return DeviceObservation.from_dict(payload)

    def process_alive(self, pid) -> bool | None:
        if type(pid) is not int or pid <= 0:
            return None
        ok, payload, _ = self._run_script(build_pid_probe_script([pid]), timeout=min(self.timeout, 10.0))
        if not ok or payload is None:
            return None
        val = payload.get("alive", {}).get(str(pid))
        return val if val is None or type(val) is bool else None

    def cleanup_unit(self, unit_name, *, action="stop") -> dict:
        _unit_name(unit_name)
        require(action in ("stop", "reset-failed"), "unsupported unit cleanup action")
        ok, payload, meta = self._run_script(
            build_lease_unit_action_script(unit_name, action, self.systemctl), timeout=max(self.timeout, 20.0))
        if not ok or payload is None:
            return {"ok": False, "performed": False, "returncode": None,
                    "reason": "unit cleanup probe failed: " + str(meta.get("error_type", meta))}
        return payload


# ---------------------------------------------------------------------------
# Lease grant and background heartbeat
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LeaseGrant:
    """Fenced device lease grant returned for ``job + deviceUUID``."""

    job_id: str
    device_uuid: str
    lease_generation: int
    lease_id: str
    project_id: str
    owner: str
    resource_kind: str
    acquired_at: float
    heartbeat_at: float
    expires_at: float
    ttl_seconds: float
    resume_ref: object = None
    attempt: int = 1
    server_time: float = 0.0
    server_timezone: str = ""
    server_time_local: str = ""
    unit_name: str | None = None
    workload_pid: int | None = None

    @property
    def generation(self) -> int:
        return self.lease_generation

    @property
    def leaseGeneration(self) -> int:
        return self.lease_generation

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id, "device_uuid": self.device_uuid,
            "lease_generation": self.lease_generation, "leaseGeneration": self.lease_generation,
            "generation": self.lease_generation, "lease_id": self.lease_id,
            "project_id": self.project_id, "owner": self.owner, "resource_kind": self.resource_kind,
            "acquired_at": self.acquired_at, "heartbeat_at": self.heartbeat_at,
            "expires_at": self.expires_at, "ttl_seconds": self.ttl_seconds,
            "resume_ref": self.resume_ref, "attempt": self.attempt,
            "server_time": self.server_time, "server_timezone": self.server_timezone,
            "server_time_local": self.server_time_local,
            "unit_name": self.unit_name, "workload_pid": self.workload_pid,
        }

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


class LeaseUnavailable(StateConflict):
    """Raised when a lease cannot be granted now; carries structured wait reason info."""

    def __init__(self, code, detail, info=None):
        self.code = code
        self.reason_code = code
        self.detail = detail
        self.info = dict(info or {})
        self.info.setdefault("reason_code", code)
        self.info.setdefault("reason", code)
        self.info.setdefault("reason_detail", detail)
        self.info.setdefault("detail", detail)
        self.info.setdefault("retryable", code not in NON_RETRYABLE_WAIT_CODES)
        self.info.setdefault("retry_log", format_retry_log(self.info))
        super().__init__(f"{code}: {detail}")


class DeviceLeaseHeartbeat:
    """Background heartbeat loop for a DeviceLeaseManager lease (never resurrects)."""

    def __init__(self, manager, job_id, owner, generation, *, ttl_seconds=None,
                 interval=None, on_beat=None, verify_process=True):
        require(isinstance(manager, DeviceLeaseManager), "DeviceLeaseManager required")
        ttl = manager.default_ttl if ttl_seconds is None else _finite(ttl_seconds, "ttl_seconds")
        require(1 <= ttl <= MAX_TTL_SECONDS, "invalid lease ttl_seconds")
        if interval is None:
            interval = min(max(ttl / 4.0, 0.05), 30.0)
        iv = _finite(interval, "interval")
        require(0.01 <= iv < ttl, "invalid heartbeat interval")
        require(on_beat is None or callable(on_beat), "on_beat must be callable")
        self.manager = manager
        self.job_id = job_id
        self.owner = owner
        self.generation = generation
        self.ttl_seconds = ttl
        self.interval = iv
        self.on_beat = on_beat
        self.verify_process = bool(verify_process)
        self.beats = 0
        self.lost = None
        self.stopped = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        require(self._thread is None and not self._stop.is_set(), "heartbeat already started or stopped")
        self.manager.heartbeat(self.job_id, self.owner, self.generation,
                               ttl_seconds=self.ttl_seconds, verify_process=self.verify_process)
        self.beats = 1
        if self.on_beat is not None:
            self.on_beat(self.beats)
        self._thread = threading.Thread(
            target=self._run, name="device-lease-hb-" + str(self.job_id)[:12], daemon=True)
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.wait(self.interval):
                try:
                    self.manager.heartbeat(self.job_id, self.owner, self.generation,
                                           ttl_seconds=self.ttl_seconds, verify_process=self.verify_process)
                except StateConflict as exc:
                    self.lost = exc
                    return
                self.beats += 1
                if self.on_beat is not None:
                    self.on_beat(self.beats)
        except Exception as exc:
            self.lost = exc
        finally:
            self.stopped.set()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=10.0)

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False


# ---------------------------------------------------------------------------
# DeviceLeaseManager: persistent queue + physical device leases
# ---------------------------------------------------------------------------


class DeviceLeaseManager:
    """SQLite-backed cross-project GPU lease arbiter and priority/deadline queue.

    State lives in the StateStore SQLite file (`device_leases`, `device_lease_counters`,
    `job_queue`, `job_receipts`, `lease_events`) and is mutated only inside short
    transactions via `store._tx()`. Live process/VRAM/unit probes run OUTSIDE write
    transactions, then grant/reclaim commits re-verify DB lease state inside BEGIN
    IMMEDIATE to close TOCTOU windows across processes.
    """

    def __init__(self, store, *, inspector=None, runner=None, environment=None, clock=None,
                 server_timezone=None, min_free_memory_bytes=DEFAULT_MIN_FREE_MEMORY_BYTES,
                 default_ttl=DEFAULT_TTL_SECONDS, probe_timeout=15.0):
        from .state import StateStore
        require(isinstance(store, StateStore), "StateStore required")
        self.store = store
        self.clock = clock if clock is not None else store.clock
        require(callable(self.clock), "clock must be callable")
        self.server_timezone = (
            timezone_label(parse_timezone(server_timezone)) if server_timezone is not None
            else timezone_label(parse_timezone(None))
        )
        # Keep a tzinfo object or original label for offset strings like '+08:00'.
        self._server_tz_arg = server_timezone if server_timezone is not None else self.server_timezone
        require(type(min_free_memory_bytes) is int and min_free_memory_bytes >= 0,
                "min_free_memory_bytes must be non-negative int")
        self.min_free_memory_bytes = min_free_memory_bytes
        ttl = _finite(default_ttl, "default_ttl")
        require(1 <= ttl <= MAX_TTL_SECONDS, "default_ttl out of range")
        self.default_ttl = ttl
        if inspector is not None and (runner is not None or environment is not None):
            require(False, "pass either inspector or runner/environment, not both")
        if inspector is not None:
            require(hasattr(inspector, "observe") and callable(inspector.observe),
                    "inspector must provide observe(device_uuid, ...)")
            self.inspector = inspector
        else:
            self.inspector = SubprocessLeaseInspector(
                runner=runner, environment=environment, timeout=probe_timeout)
        self._cond = _condition_for(store.path)

    # ----- low-level helpers -----

    def _now(self, now=None) -> float:
        return _finite(self.clock() if now is None else now, "now")

    def _time_info(self, now, obs: DeviceObservation | None = None) -> dict:
        tz = self._server_tz_arg
        if obs is not None:
            # Prefer target host's numeric UTC offset (unambiguous) for display labels.
            cand = obs.server_utc_offset or obs.server_timezone
            if cand:
                try:
                    parse_timezone(cand)
                    tz = cand
                except Exception:
                    pass
        return server_time_context(now, tz)

    def _wake_idle(self):
        with self._cond:
            self._cond.notify_all()

    def _latest_event_seq(self) -> int:
        with self.store._db() as db:
            row = db.execute("SELECT COALESCE(MAX(sequence),0) FROM lease_events").fetchone()
        return int(row[0])

    def _insert_event(self, db, kind, *, now, device_uuid=None, job_id=None, lease_id=None,
                      generation=None, detail=None, obs=None):
        info = self._time_info(now, obs)
        payload = dict(detail or {})
        payload.setdefault("server_timezone", info["server_timezone"])
        payload.setdefault("server_time_local", info["server_time_local"])
        db.execute(
            "INSERT INTO lease_events(device_uuid,job_id,lease_id,generation,kind,detail_json,"
            "server_time,server_timezone,server_time_local) VALUES(?,?,?,?,?,?,?,?,?)",
            (device_uuid, job_id, lease_id, generation, kind, canonical(payload).decode("utf-8"),
             info["server_time"], info["server_timezone"], info["server_time_local"]))

    @staticmethod
    def _job_row(db, job_id):
        row = db.execute("SELECT *, rowid AS _rowid FROM job_queue WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError("unknown queued job: " + str(job_id))
        return row

    def _decode_job_row(self, row) -> dict:
        d = dict(row)
        d.pop("_rowid", None)
        d["depends_on"] = loads(d["depends_on"])
        d["tracked_units"] = loads(d.get("tracked_units") or "[]")
        d["metadata"] = loads(d.get("metadata_json") or "{}")
        d.pop("metadata_json", None)
        d["resume_ref"] = _decode_ref(d.get("resume_ref"))
        d["stop_after"] = loads(d["stop_after"]) if d.get("stop_after") is not None else None
        d["allow_finish_after_deadline"] = bool(d["allow_finish_after_deadline"])
        d["confirmed"] = bool(d["confirmed"])
        d["cancel_requested"] = bool(d["cancel_requested"])
        return d

    def _lease_to_dict(self, row) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        d["metadata"] = loads(d.get("metadata_json") or "{}")
        d.pop("metadata_json", None)
        d["resume_ref"] = _decode_ref(d.get("resume_ref"))
        return d

    def _validate_ttl(self, ttl_seconds) -> float:
        ttl = self.default_ttl if ttl_seconds is None else _finite(ttl_seconds, "ttl_seconds")
        require(1 <= ttl <= MAX_TTL_SECONDS, "ttl_seconds must be between 1 and 3600")
        return ttl

    def _validate_min_free(self, min_free) -> int:
        val = self.min_free_memory_bytes if min_free is None else min_free
        require(type(val) is int and val >= 0, "min_free_memory_bytes must be non-negative int")
        return val

    def _check_dependencies(self, db, job_id, depends_on):
        failed, pending = [], []
        for dep in depends_on:
            qrow = db.execute("SELECT state FROM job_queue WHERE job_id=?", (dep,)).fetchone()
            if qrow is not None:
                st = qrow["state"]
                if st in JOB_SUCCESS_STATES:
                    continue
                if st in DEPENDENCY_FAILED_STATES:
                    failed.append(dep)
                else:
                    pending.append(dep)
                continue
            rrow = db.execute("SELECT state FROM runs WHERE id=?", (dep,)).fetchone()
            if rrow is not None:
                st = rrow["state"]
                if st in ("COMPLETE", "SUCCEEDED"):
                    continue
                if st in ("FAILED", "CANCELLED"):
                    failed.append(dep)
                else:
                    pending.append(dep)
            else:
                pending.append(dep)
        if failed:
            return "failed", failed, pending
        if pending:
            return "pending", failed, pending
        return "ok", failed, pending

    def _assert_no_cycle(self, db, job_id, depends_on):
        stack = list(depends_on)
        seen = set()
        while stack:
            cur = stack.pop()
            if cur == job_id:
                require(False, "depends_on cycle detected")
            if cur in seen:
                continue
            seen.add(cur)
            row = db.execute("SELECT depends_on FROM job_queue WHERE job_id=?", (cur,)).fetchone()
            if row is not None:
                stack.extend(loads(row["depends_on"]))

    def _active_device_lease(self, db, device_uuid):
        return db.execute(
            "SELECT * FROM device_leases WHERE device_uuid=? AND resource_kind='gpu' AND state='ACTIVE'",
            (device_uuid,)).fetchone()

    def _active_job_lease(self, db, job_id):
        return db.execute(
            "SELECT * FROM device_leases WHERE job_id=? AND state='ACTIVE' ORDER BY generation DESC LIMIT 1",
            (job_id,)).fetchone()

    # ----- enqueue / queue inspection -----

    def enqueue(self, job_id, project_id, *, kind=None, device_uuid=None, priority=0,
                created_at=None, deadline=None, timezone=None, depends_on=(),
                resume_ref=None, stop_after=None, allow_finish_after_deadline=True,
                confirmed=False, run_id=None, min_free_memory_bytes=None, unit_name=None,
                tracked_units=(), metadata=None, now=None) -> dict:
        """Insert (or idempotently verify) a durable queue entry for a project job."""
        _job_id(job_id)
        require(isinstance(project_id, str) and _PROJECT_ID_RE.fullmatch(project_id) is not None,
                "invalid project_id")
        if kind is None:
            kind = "gpu" if device_uuid is not None else "cpu"
        require(kind in ("gpu", "cpu"), "kind must be 'gpu' or 'cpu'")
        if kind == "gpu":
            _device_uuid(device_uuid)
        elif device_uuid is not None:
            require(isinstance(device_uuid, str) and 0 < len(device_uuid) <= 128, "invalid device_uuid")
        require(type(priority) is int and abs(priority) <= 10**6, "priority must be int in [-1e6, 1e6]")
        created = self._now(created_at) if created_at is not None else self._now(now)
        tz_label = None
        if timezone is not None:
            tz_obj = parse_timezone(timezone)
            tz_label = timezone_label(tz_obj, datetime.fromtimestamp(created, tz_obj))
        dl = parse_deadline(deadline, timezone_value=timezone, server_timezone=self._server_tz_arg)
        require(type(depends_on) in (list, tuple), "depends_on must be a sequence of job ids")
        deps = list(dict.fromkeys(depends_on))
        for dep in deps:
            require(isinstance(dep, str) and 0 < len(dep) <= 128, "invalid dependency job id")
        require(job_id not in deps, "job cannot depend on itself")
        enc_resume = _encode_ref(resume_ref)
        norm_stop = _normalize_stop_after(stop_after)
        stop_raw = None if norm_stop is None else canonical(norm_stop).decode("utf-8")
        require(type(allow_finish_after_deadline) is bool, "allow_finish_after_deadline must be bool")
        require(type(confirmed) is bool, "confirmed must be bool")
        if run_id is not None:
            require(isinstance(run_id, str) and 0 < len(run_id) <= 128, "invalid run_id")
        if min_free_memory_bytes is not None:
            require(type(min_free_memory_bytes) is int and min_free_memory_bytes >= 0,
                    "min_free_memory_bytes must be non-negative int")
        if unit_name is not None:
            _unit_name(unit_name)
        units = sorted({_unit_name(u) for u in tracked_units})
        if unit_name is not None and unit_name not in units:
            units.append(unit_name)
        require(type(metadata) in (type(None), dict), "metadata must be a dict")
        meta = dict(metadata or {})
        canonical(meta)  # ensure finite canonical JSON
        now_f = self._now(now)

        with self.store._tx() as db:
            self.store._one(db, "SELECT id FROM projects WHERE id=?", (project_id,))
            existing = db.execute("SELECT * FROM job_queue WHERE job_id=?", (job_id,)).fetchone()
            if existing is not None:
                require(existing["project_id"] == project_id, "job_id already bound to another project")
                require(existing["kind"] == kind and existing["device_uuid"] == device_uuid,
                        "job already enqueued with different resource target")
                require(existing["priority"] == priority and existing["deadline"] == dl
                        and existing["depends_on"] == canonical(deps).decode("utf-8"),
                        "job already enqueued with different queue parameters")
                return self._decode_job_row(existing)
            self._assert_no_cycle(db, job_id, deps)
            db.execute(
                "INSERT INTO job_queue(job_id,project_id,run_id,kind,device_uuid,state,priority,created_at,"
                "deadline,timezone,depends_on,resume_ref,stop_after,allow_finish_after_deadline,confirmed,"
                "min_free_memory_bytes,unit_name,tracked_units,metadata_json,lease_id,lease_generation,"
                "owner,heartbeat_at,expires_at,pid,attempt,cancel_requested,started_at,finished_at,"
                "wait_reason,wait_detail,wait_since,updated_at) VALUES("
                ":job_id,:project_id,:run_id,:kind,:device_uuid,'QUEUED',:priority,:created_at,"
                ":deadline,:timezone,:depends_on,:resume_ref,:stop_after,:allow_finish_after_deadline,"
                ":confirmed,:min_free_memory_bytes,:unit_name,:tracked_units,:metadata_json,NULL,0,"
                "NULL,NULL,NULL,NULL,0,0,NULL,NULL,NULL,NULL,NULL,:updated_at)",
                {
                    "job_id": job_id, "project_id": project_id, "run_id": run_id, "kind": kind,
                    "device_uuid": device_uuid, "priority": priority, "created_at": created,
                    "deadline": dl, "timezone": tz_label,
                    "depends_on": canonical(deps).decode("utf-8"),
                    "resume_ref": enc_resume, "stop_after": stop_raw,
                    "allow_finish_after_deadline": int(allow_finish_after_deadline),
                    "confirmed": int(confirmed), "min_free_memory_bytes": min_free_memory_bytes,
                    "unit_name": unit_name, "tracked_units": canonical(units).decode("utf-8"),
                    "metadata_json": canonical(meta).decode("utf-8"), "updated_at": now_f,
                })
            self._insert_event(db, "QUEUE_ENQUEUED", now=now_f, device_uuid=device_uuid,
                               job_id=job_id, generation=0,
                               detail={"project_id": project_id, "kind": kind, "priority": priority,
                                       "deadline": dl, "timezone": tz_label, "depends_on": deps,
                                       "stop_after": norm_stop})
        self._wake_idle()
        return self.evaluate(job_id, now=now_f)

    def get_job(self, job_id) -> dict:
        with self.store._db() as db:
            row = self._job_row(db, job_id)
        return self._decode_job_row(row)

    def _evaluate_row(self, db, row, now) -> dict:
        d = self._decode_job_row(row)
        tinfo = self._time_info(now)
        job_tz = d["timezone"] or tinfo["server_timezone"]
        d.update(tinfo)
        d["effective_timezone"] = job_tz
        d["deadline_local"] = _format_iso_at(d["deadline"], job_tz)
        d["deadline_passed"] = (now >= d["deadline"]) if d["deadline"] is not None else False
        d["leaseGeneration"] = d["lease_generation"]
        dep_status, failed_deps, pending_deps = self._check_dependencies(db, d["job_id"], d["depends_on"])
        d["depends_satisfied"] = dep_status == "ok"
        d["dependency_failed_ids"] = failed_deps
        d["dependency_pending_ids"] = pending_deps
        d["resumable"] = d["resume_ref"] is not None
        d["retry_only"] = d["state"] in ("PAUSED", "INTERRUPTED") and d["resume_ref"] is None
        if d["state"] == "RUNNING":
            d["allow_natural_finish"] = (not d["deadline_passed"]) or bool(d["allow_finish_after_deadline"])
        else:
            d["allow_natural_finish"] = bool(d["allow_finish_after_deadline"])

        active_lease = None
        if d["lease_id"]:
            lrow = db.execute("SELECT * FROM device_leases WHERE lease_id=?", (d["lease_id"],)).fetchone()
            if lrow is not None and lrow["state"] == "ACTIVE":
                active_lease = self._lease_to_dict(lrow)
        if active_lease is None and d["kind"] == "gpu" and d["state"] == "QUEUED" and d["device_uuid"]:
            other = self._active_device_lease(db, d["device_uuid"])
            if other is not None:
                d["blocking_job_id"] = other["job_id"]
                d["blocking_lease_generation"] = other["generation"]
        d["active_lease"] = active_lease

        # Non-probing queue eligibility (live GPU process/VRAM checks run at acquire).
        reason = None
        dispatchable = False
        if d["state"] == "QUEUED":
            if dep_status == "failed":
                reason = DEPENDENCY_FAILED
            elif dep_status == "pending":
                reason = DEPENDENCY_PENDING
            elif d["deadline"] is not None and now >= d["deadline"]:
                reason = DEADLINE_WINDOW_CLOSED
            elif d["cancel_requested"]:
                reason = "CANCEL_REQUESTED"
            else:
                dispatchable = True
                reason = None if d["wait_reason"] in (None, "READY") else d["wait_reason"]
        else:
            reason = d["wait_reason"]
        d["dispatchable"] = dispatchable
        d["effective_wait_reason"] = reason
        d["waiting_seconds"] = (max(0.0, now - d["wait_since"])
                                if d["wait_since"] is not None and d["state"] == "QUEUED" else 0.0)
        return d

    def evaluate(self, job_id, *, now=None) -> dict:
        now_f = self._now(now)
        with self.store._db() as db:
            row = self._job_row(db, job_id)
            return self._evaluate_row(db, row, now_f)

    def queue_snapshot(self, *, project_id=None, device_uuid=None, state=None, now=None) -> list:
        now_f = self._now(now)
        sql = "SELECT *, rowid AS _rowid FROM job_queue WHERE 1=1"
        args = []
        if project_id is not None:
            sql += " AND project_id=?"
            args.append(project_id)
        if device_uuid is not None:
            sql += " AND device_uuid=?"
            args.append(device_uuid)
        if state is not None:
            sql += " AND state=?"
            args.append(state)
        sql += " ORDER BY priority DESC, COALESCE(deadline, 1e30) ASC, created_at ASC, rowid ASC"
        with self.store._db() as db:
            rows = db.execute(sql, tuple(args)).fetchall()
            return [self._evaluate_row(db, r, now_f) for r in rows]

    def device_status(self, device_uuid, *, now=None) -> dict:
        """Device-centric view (used by 07C idle reason / queue explanation)."""
        _device_uuid(device_uuid)
        now_f = self._now(now)
        with self.store._db() as db:
            active = self._active_device_lease(db, device_uuid)
            items = [self._evaluate_row(db, r, now_f) for r in db.execute(
                "SELECT *, rowid AS _rowid FROM job_queue WHERE device_uuid=? AND kind='gpu' "
                "ORDER BY priority DESC, COALESCE(deadline, 1e30) ASC, created_at ASC, rowid ASC",
                (device_uuid,)).fetchall()]
        queued = [q for q in items if q["state"] == "QUEUED"]
        idle = active is None
        idle_reason = None
        if not idle:
            idle_reason = GPU_LEASE_ACTIVE
        else:
            device_blockers = [q["effective_wait_reason"] for q in queued
                               if q.get("effective_wait_reason") in DEVICE_BLOCK_CODES]
            if device_blockers:
                idle_reason = device_blockers[0]
            elif queued:
                idle_reason = queued[0].get("effective_wait_reason") or QUEUE_ORDER
            else:
                idle_reason = "NO_QUEUED_JOBS"
        return {
            "device_uuid": device_uuid, "idle": idle, "idle_reason": idle_reason,
            "active_lease": self._lease_to_dict(active) if active is not None else None,
            "queued_count": len(queued), "queue": items,
            **self._time_info(now_f),
        }

    def lease_history(self, *, job_id=None, device_uuid=None, limit=100) -> list:
        require(type(limit) is int and 1 <= limit <= 1000, "invalid limit")
        sql = "SELECT * FROM device_leases WHERE 1=1"
        args = []
        if job_id is not None:
            sql += " AND job_id=?"
            args.append(job_id)
        if device_uuid is not None:
            sql += " AND device_uuid=?"
            args.append(device_uuid)
        sql += " ORDER BY rowid DESC LIMIT ?"
        args.append(limit)
        with self.store._db() as db:
            return [self._lease_to_dict(r) for r in db.execute(sql, tuple(args)).fetchall()]

    def get_active_lease(self, *, device_uuid=None, job_id=None) -> dict | None:
        with self.store._db() as db:
            if device_uuid is not None:
                row = self._active_device_lease(db, device_uuid)
            elif job_id is not None:
                row = self._active_job_lease(db, job_id)
            else:
                raise ValueError("device_uuid or job_id required")
        return self._lease_to_dict(row)

    def events(self, *, job_id=None, device_uuid=None, after=0, limit=500) -> list:
        require(type(limit) is int and 1 <= limit <= 5000, "invalid limit")
        sql = "SELECT * FROM lease_events WHERE sequence>?"
        args = [after]
        if job_id is not None:
            sql += " AND job_id=?"
            args.append(job_id)
        if device_uuid is not None:
            sql += " AND device_uuid=?"
            args.append(device_uuid)
        sql += " ORDER BY sequence ASC LIMIT ?"
        args.append(limit)
        with self.store._db() as db:
            out = []
            for r in db.execute(sql, tuple(args)).fetchall():
                d = dict(r)
                d["detail"] = loads(d.pop("detail_json"))
                out.append(d)
            return out

    # ----- live observation and verification -----

    def _tracked_units_for(self, job_row_dict, extra_units=(), old_lease=None) -> list:
        names = set(job_row_dict.get("tracked_units") or [])
        names.update(u for u in extra_units if u)
        if job_row_dict.get("unit_name"):
            names.add(job_row_dict["unit_name"])
        if old_lease is not None and old_lease["unit_name"]:
            names.add(old_lease["unit_name"])
        # Also include recent unit names historically associated with this device so
        # a leftover active/exited unit survives even after its DB lease row was released.
        return sorted(names)

    def _known_device_units(self, device_uuid, limit=32) -> list:
        with self.store._db() as db:
            rows = db.execute(
                "SELECT DISTINCT unit_name FROM device_leases WHERE device_uuid=? AND unit_name IS NOT NULL "
                "ORDER BY rowid DESC LIMIT ?", (device_uuid, limit)).fetchall()
        return [r["unit_name"] for r in rows]

    def _observe(self, device_uuid, *, unit_names=(), pids=(), now=None, cache=None) -> DeviceObservation:
        units_key = tuple(sorted(set(unit_names)))
        pids_key = tuple(sorted(set(pids)))
        key = (device_uuid, units_key, pids_key)
        if cache is not None and key in cache:
            return cache[key]
        obs = self.inspector.observe(device_uuid, unit_names=units_key, pids=pids_key, now=now)
        obs = DeviceObservation.from_dict(obs)
        if cache is not None:
            cache[key] = obs
        return obs

    def _unit_block(self, obs: DeviceObservation, unit_names):
        """Evaluate tracked units. Returns (block_code, detail, cleanup_actions).

        cleanup_actions is a list of (unit_name, action) to run before granting;
        block_code is None when every unit is absent or safely reclaimable.
        """
        cleanups = []
        for uname in unit_names:
            u = obs.units.get(uname)
            if u is None:
                # Child script reports LoadState=not-found explicitly; missing entry from a
                # custom inspector is only absent when it did not report unknown overall.
                if not obs.observed and obs.detail.get("probe_failed"):
                    return OLD_LEASE_UNCERTAIN, "unit probe failed for " + uname, []
                continue
            # Check both stop and reset-failed gates (pure functions).
            stop_dec = stale_unit_cleanup_decision(u, "stop")
            reset_dec = stale_unit_cleanup_decision(u, "reset-failed") if not stop_dec["actionable"] and not stop_dec.get("absent") else None
            if stop_dec.get("absent"):
                continue
            if stop_dec["actionable"]:
                cleanups.append((uname, "stop"))
                continue
            if reset_dec and reset_dec["actionable"]:
                cleanups.append((uname, "reset-failed"))
                continue
            dec = reset_dec or stop_dec
            if dec.get("live_process"):
                return OLD_LEASE_PROCESS_ALIVE, (
                    f"unit {uname} has live or unconfirmed MainPID processes: {dec['reason']}"), []
            # Distinguish active/running units from uncertain active/exited ones.
            if u.get("active_state") == "active" and u.get("sub_state") != "exited":
                return OLD_LEASE_UNIT_ACTIVE, f"unit {uname} active ({u.get('sub_state')})", []
            return OLD_LEASE_UNCERTAIN, f"unit {uname} cannot be safely reclaimed: {dec['reason']}", []
        return None, None, cleanups

    def _verify_device_for_grant(self, *, device_uuid, job_row, min_free, now, old_lease=None,
                                 extra_units=(), cache=None):
        """Cross-check live processes, VRAM, leftover units and old lease before grant.

        Returns (ok, code, detail, extra_info, obs). Never kills processes or stops
        live units. Runs cleanup actions only for units that pass the strict #99 gate.
        """
        unit_names = sorted(set(self._tracked_units_for(job_row, extra_units, old_lease))
                            | set(self._known_device_units(device_uuid)))
        pids = []
        if old_lease is not None:
            if old_lease["workload_pid"]:
                pids.append(old_lease["workload_pid"])
            if old_lease["owner_pid"]:
                pids.append(old_lease["owner_pid"])

        all_reclaimed_units = []
        for _round in range(4):
            obs = self._observe(device_uuid, unit_names=unit_names, pids=pids, now=now, cache=cache)
            if not obs.observed:
                return False, LIVE_RESOURCE_UNKNOWN, "live GPU observation failed or incomplete", {}, obs
            if obs.device_uuid is not None and obs.device_uuid != device_uuid:
                return False, LIVE_RESOURCE_UNKNOWN, "observation device_uuid mismatch", {}, obs
            if not obs.device_present:
                return False, DEVICE_NOT_PRESENT, "device UUID not present on host", {}, obs
            if type(obs.free_memory_bytes) is not int:
                return False, LIVE_RESOURCE_UNKNOWN, "free VRAM unknown", {}, obs
            if not obs.processes_observed:
                return False, LIVE_RESOURCE_UNKNOWN, "GPU compute process list unknown", {}, obs

            if old_lease is not None and old_lease["state"] == "ACTIVE":
                if old_lease["expires_at"] > now and old_lease["job_id"] != job_row["job_id"]:
                    return False, GPU_LEASE_ACTIVE, (
                        f"device leased by active job {old_lease['job_id']} (generation "
                        f"{old_lease['generation']}) until {old_lease['expires_at']:.3f}"), {
                            "blocking_job_id": old_lease["job_id"],
                            "blocking_lease_id": old_lease["lease_id"],
                            "blocking_lease_generation": old_lease["generation"],
                        }, obs
                wl_pid = old_lease["workload_pid"]
                if wl_pid is not None:
                    alive = obs.alive_pids.get(wl_pid)
                    if alive is True:
                        return False, OLD_LEASE_PROCESS_ALIVE, (
                            f"old lease workload pid {wl_pid} still alive; never killing live process"), {
                                "blocking_pids": [wl_pid],
                                "expired_since": old_lease["expires_at"],
                                "expired_seconds": max(0.0, now - old_lease["expires_at"]),
                            }, obs
                    if alive is not False:
                        return False, OLD_LEASE_UNCERTAIN, (
                            f"workload pid {wl_pid} liveness unknown; waiting rather than reclaiming"), {
                                "workload_pid": wl_pid,
                            }, obs
                else:
                    owner_pid = old_lease["owner_pid"]
                    if owner_pid is not None and obs.alive_pids.get(owner_pid) is not False:
                        alive = obs.alive_pids.get(owner_pid)
                        code = OLD_LEASE_PROCESS_ALIVE if alive is True else OLD_LEASE_UNCERTAIN
                        return False, code, (
                            f"workload pid unbound and owner pid {owner_pid} liveness={alive}; waiting"), {
                                "blocking_pids": [owner_pid] if alive is True else [],
                            }, obs

            ucode, udetail, cleanups = self._unit_block(obs, unit_names)
            if ucode is not None:
                return False, ucode, udetail, {}, obs

            if obs.processes:
                pids_on_gpu = [p["pid"] for p in obs.processes]
                old_pid = old_lease["workload_pid"] if old_lease is not None else None
                if old_pid is not None and old_pid in pids_on_gpu:
                    code, msg = OLD_LEASE_PROCESS_ALIVE, "old lease compute processes still on GPU"
                else:
                    code, msg = EXTERNAL_GPU_PROCESS, "external compute process(es) present on GPU"
                return False, code, msg, {
                    "blocking_pids": pids_on_gpu,
                    "gpu_processes": [dict(p) for p in obs.processes],
                }, obs

            if obs.free_memory_bytes < min_free:
                return False, GPU_MEMORY_LOW, (
                    f"free VRAM {obs.free_memory_bytes} below required {min_free} bytes"), {
                        "free_memory_bytes": obs.free_memory_bytes,
                        "required_free_memory_bytes": min_free,
                    }, obs

            if cleanups:
                all_ok = True
                round_units = []
                for uname, action in cleanups:
                    cleaner = getattr(self.inspector, "cleanup_unit", None)
                    if not callable(cleaner):
                        return False, OLD_LEASE_UNCERTAIN, "inspector cannot clean verified stale unit", {}, obs
                    res = cleaner(uname, action=action)
                    if not isinstance(res, dict) or res.get("ok") is not True:
                        all_ok = False
                        break
                    round_units.append({"unit_name": uname, "action": action,
                                        "performed": bool(res.get("performed", True))})
                if not all_ok or not round_units:
                    return False, OLD_LEASE_UNCERTAIN, "stale unit cleanup failed verification", {}, obs
                all_reclaimed_units.extend(round_units)
                # Invalidate cached observation and loop to re-verify everything on fresh obs.
                if cache is not None:
                    for k in list(cache):
                        if k[0] == device_uuid:
                            cache.pop(k, None)
                continue

            return True, None, None, {"reclaimed_units": all_reclaimed_units}, obs

        return False, OLD_LEASE_UNCERTAIN, "device/unit state did not stabilize after cleanup", {}, obs

    # ----- admission and static queue gates -----

    def _check_admission_and_queue(self, db, row, job_dict, *, device_uuid, owner, approve_gpu,
                                   capability_snapshot, now):
        """Pure DB evaluation of non-device gates. Returns None or (code, detail, extra, mark_blocked)."""
        state = row["state"]
        if state == "BLOCKED":
            _, failed_deps, _ = self._check_dependencies(db, row["job_id"], job_dict["depends_on"])
            return (DEPENDENCY_FAILED, "job blocked by failed dependency",
                    {"job_state": state, "failed_dependencies": failed_deps}, False)
        if state != "QUEUED":
            code = "JOB_TERMINAL" if state in JOB_TERMINAL_STATES else JOB_NOT_QUEUED
            return (code, f"job state {state} is not QUEUED",
                    {"job_state": state, "resumable": job_dict["resume_ref"] is not None,
                     "retry_only": job_dict.get("retry_only", False)}, False)

        dep_status, failed_deps, pending_deps = self._check_dependencies(db, row["job_id"], job_dict["depends_on"])
        if dep_status == "failed":
            return (DEPENDENCY_FAILED, "dependency failed/cancelled: " + ",".join(failed_deps),
                    {"failed_dependencies": failed_deps}, True)
        if dep_status == "pending":
            return (DEPENDENCY_PENDING, "dependencies not completed: " + ",".join(pending_deps),
                    {"pending_dependencies": pending_deps}, False)

        if row["deadline"] is not None and now >= row["deadline"]:
            return (DEADLINE_WINDOW_CLOSED,
                    f"dispatch deadline passed ({row['deadline']:.3f}); running tasks unaffected",
                    {"deadline": row["deadline"],
                     "deadline_local": _format_iso_at(row["deadline"], job_dict["timezone"] or self.server_timezone)},
                    False)

        if row["cancel_requested"]:
            return JOB_NOT_QUEUED, "cancel requested for queued job", {}, False

        if row["kind"] == "gpu":
            if not (approve_gpu or row["confirmed"]):
                return (APPROVAL_REQUIRED,
                        "GPU lease requires explicit approval (approve_gpu=True or confirmed job)", {}, False)
            if capability_snapshot is not None:
                from .environments import require_fresh_capability, CapabilitySnapshot
                try:
                    require_fresh_capability(capability_snapshot, now=now)
                    cap = CapabilitySnapshot.from_dict(capability_snapshot)
                except Exception as exc:
                    return (CAPABILITY_HOLD, "07A capability snapshot HOLD/stale: " + str(exc)[:200], {}, False)
                cap_gpus = (cap.gpu or {}).get("devices") if isinstance(cap.gpu, dict) else []
                uuids = {g.get("uuid") for g in (cap_gpus or []) if isinstance(g, dict)}
                if cap.capability_contract and isinstance(cap.capability_contract.get("gpus"), list):
                    uuids |= {g.get("uuid") for g in cap.capability_contract["gpus"] if isinstance(g, dict)}
                if uuids and device_uuid not in uuids:
                    return (CAPABILITY_HOLD, "device UUID not in admitted capability snapshot",
                            {"snapshot_device_uuids": sorted(u for u in uuids if u)}, False)
        return None

    def _record_wait(self, job_id, code, detail, now, extra=None, mark_blocked=False, device_uuid=None):
        with self.store._tx() as db:
            row = db.execute("SELECT state, wait_reason, wait_since, lease_id FROM job_queue WHERE job_id=?",
                             (job_id,)).fetchone()
            if row is None:
                return now
            changed = row["wait_reason"] != code
            new_state = "BLOCKED" if mark_blocked and row["state"] == "QUEUED" else row["state"]
            wait_since = row["wait_since"] if (not changed and row["wait_since"] is not None) else now
            db.execute(
                "UPDATE job_queue SET state=?, wait_reason=?, wait_detail=?, wait_since=?, updated_at=? "
                "WHERE job_id=?",
                (new_state, code, detail, wait_since, now, job_id))
            if changed or mark_blocked:
                self._insert_event(db, "WAIT_REASON" if not mark_blocked else "JOB_BLOCKED",
                                   now=now, device_uuid=device_uuid, job_id=job_id,
                                   detail={"reason_code": code, "reason_detail": detail,
                                           "waiting_seconds": max(0.0, now - wait_since), **(extra or {})})
        return wait_since

    def _wait_exception(self, *, job_row_id, device_uuid, code, detail, now, extra=None, mark_blocked=False):
        extra = dict(extra or {})
        extra["job_id"] = job_row_id
        if device_uuid is not None:
            extra["device_uuid"] = device_uuid
        wait_since = self._record_wait(job_row_id, code, detail, now, extra=extra,
                                       mark_blocked=mark_blocked, device_uuid=device_uuid)
        with self.store._db() as db:
            jrow = db.execute("SELECT state, lease_id, lease_generation FROM job_queue WHERE job_id=?",
                              (job_row_id,)).fetchone()
        if jrow is not None:
            extra.setdefault("job_state", jrow["state"])
            extra.setdefault("lease_generation", jrow["lease_generation"])
        tinfo = self._time_info(now)
        info = {
            **tinfo, **extra, "reason_code": code, "reason": code, "reason_detail": detail,
            "waiting_since": wait_since,
            "waiting_seconds": max(0.0, now - (wait_since if wait_since is not None else now)),
            "duration_seconds": max(0.0, now - (wait_since if wait_since is not None else now)),
        }
        info["retry_log"] = format_retry_log(info)
        return LeaseUnavailable(code, detail, info)

    # ----- acquire / claim / dispatch -----

    def acquire(self, job_id, device_uuid=None, *, owner, ttl_seconds=None, approve_gpu=False,
                capability_snapshot=None, resume_ref=None, workload_pid=None, owner_pid=None,
                unit_name=None, min_free_memory_bytes=None, project_id=None, tracked_units=(),
                now=None) -> LeaseGrant:
        """Acquire ``job + deviceUUID`` lease or raise LeaseUnavailable with reason."""
        return self._acquire_impl(
            job_id, device_uuid, owner=owner, ttl_seconds=ttl_seconds, approve_gpu=approve_gpu,
            capability_snapshot=capability_snapshot, resume_ref=resume_ref,
            workload_pid=workload_pid, owner_pid=owner_pid, unit_name=unit_name,
            min_free_memory_bytes=min_free_memory_bytes, project_id=project_id,
            tracked_units=tracked_units, now=now, _cache=None)

    def _acquire_impl(self, job_id, device_uuid=None, *, owner, ttl_seconds=None, approve_gpu=False,
                      capability_snapshot=None, resume_ref=None, workload_pid=None, owner_pid=None,
                      unit_name=None, min_free_memory_bytes=None, project_id=None, tracked_units=(),
                      now=None, _cache=None) -> LeaseGrant:
        _job_id(job_id)
        _owner_token(owner)
        ttl = self._validate_ttl(ttl_seconds)
        require(type(approve_gpu) is bool, "approve_gpu must be bool")
        if workload_pid is not None:
            require(type(workload_pid) is int and workload_pid > 0, "workload_pid must be positive int")
        if owner_pid is not None:
            require(type(owner_pid) is int and owner_pid > 0, "owner_pid must be positive int")
        if unit_name is not None:
            _unit_name(unit_name)
        now_f = self._now(now)
        enc_resume = _encode_ref(resume_ref)

        # Read snapshot of job outside write tx.
        with self.store._db() as db:
            row = self._job_row(db, job_id)
            job_dict = self._evaluate_row(db, row, now_f)
        if project_id is not None and row["project_id"] != project_id:
            raise StateConflict("cross-project job lease access refused")
        if row["kind"] == "cpu":
            target_device = device_uuid or row["device_uuid"] or CPU_DEVICE_KEY
            lease_key = row["device_uuid"] or CPU_DEVICE_KEY
            resource_kind = "cpu"
        else:
            lease_key = row["device_uuid"]
            if device_uuid is not None:
                _device_uuid(device_uuid)
                if device_uuid != row["device_uuid"]:
                    raise self._wait_exception(
                        job_row_id=job_id, device_uuid=device_uuid, code=DEVICE_MISMATCH,
                        detail=f"job bound to {row['device_uuid']}, not {device_uuid}", now=now_f)
            target_device = lease_key
            resource_kind = "gpu"
        if resource_kind == "gpu":
            _device_uuid(target_device)
        min_free = self._validate_min_free(min_free_memory_bytes if min_free_memory_bytes is not None
                                           else row["min_free_memory_bytes"])

        # Optimistic loop around live probe + transactional grant (handles TOCTOU).
        for _attempt_loop in range(4):
            now_f = self._now(now)
            with self.store._db() as db:
                row = self._job_row(db, job_id)
                job_dict = self._evaluate_row(db, row, now_f)
                existing_job_lease = self._active_job_lease(db, job_id)
                old_dev_lease = self._active_device_lease(db, lease_key) if resource_kind == "gpu" else None

                # Non-device gates evaluated outside write transaction.
                gate = self._check_admission_and_queue(
                    db, row, job_dict, device_uuid=target_device, owner=owner,
                    approve_gpu=approve_gpu, capability_snapshot=capability_snapshot, now=now_f)

            # Idempotent same-owner active lease re-entry.
            if row["state"] == "RUNNING" and existing_job_lease is not None:
                if existing_job_lease["owner"] == owner and existing_job_lease["expires_at"] > now_f:
                    return self._grant_from_row(existing_job_lease, now_f, row["attempt"])
                raise self._wait_exception(
                    job_row_id=job_id, device_uuid=target_device,
                    code=GPU_LEASE_ACTIVE if resource_kind == "gpu" else JOB_NOT_QUEUED,
                    detail="job already RUNNING under another live owner or expired lease", now=now_f)

            if gate is not None:
                code, detail, g_extra, mark_blocked = gate
                raise self._wait_exception(
                    job_row_id=job_id, device_uuid=target_device, code=code, detail=detail,
                    now=now_f, extra=g_extra, mark_blocked=mark_blocked)

            if resource_kind == "gpu" and old_dev_lease is not None:
                if old_dev_lease["expires_at"] > now_f:
                    # Fast path: unexpired lease on device blocks dispatch without probing.
                    # (claim_next/dispatch/wait_for_lease run reconcile for dead-child checks.)
                    raise self._wait_exception(
                        job_row_id=job_id, device_uuid=target_device, code=GPU_LEASE_ACTIVE,
                        detail=f"device leased by job {old_dev_lease['job_id']} until {old_dev_lease['expires_at']:.3f}",
                        now=now_f, extra={
                            "blocking_job_id": old_dev_lease["job_id"],
                            "blocking_project_id": old_dev_lease["project_id"],
                            "blocking_lease_id": old_dev_lease["lease_id"],
                            "blocking_lease_generation": old_dev_lease["generation"],
                        })
                # Expired old lease: verify process/unit/VRAM and reclaim before retrying loop.
                ok, code, detail, extra, obs = self._verify_device_for_grant(
                    device_uuid=target_device, job_row=job_dict, min_free=min_free, now=now_f,
                    old_lease=old_dev_lease, extra_units=tracked_units, cache=_cache)
                if not ok:
                    raise self._wait_exception(
                        job_row_id=job_id, device_uuid=target_device, code=code, detail=detail,
                        now=now_f, extra=extra)
                self._reclaim_old_lease_record(
                    dict(old_dev_lease), now=now_f, reason="expired_lease_verified_idle_reclaim",
                    extra=extra, obs=obs, job_target_state="INTERRUPTED",
                    expected_heartbeat_at=old_dev_lease["heartbeat_at"])
                self._wake_idle()
                continue  # re-read DB and verify clean device with no old lease before granting

            if resource_kind == "gpu":
                unit_for_lease = unit_name or row["unit_name"]
                job_for_check = dict(job_dict)
                extra_units_all = list(tracked_units)
                if unit_name and unit_name not in job_for_check.get("tracked_units", []):
                    job_for_check["tracked_units"] = list(job_for_check.get("tracked_units") or []) + [unit_name]
                    extra_units_all.append(unit_name)
                ok, code, detail, extra, obs = self._verify_device_for_grant(
                    device_uuid=target_device, job_row=job_for_check, min_free=min_free, now=now_f,
                    old_lease=None, extra_units=extra_units_all, cache=_cache)
                if not ok:
                    raise self._wait_exception(
                        job_row_id=job_id, device_uuid=target_device, code=code, detail=detail,
                        now=now_f, extra=extra)
            else:
                obs = None
                extra = {"reclaimed_units": []}
                unit_for_lease = unit_name or row["unit_name"]

            try:
                grant = self._insert_new_lease_tx(
                    job_id=job_id, lease_key=lease_key, resource_kind=resource_kind,
                    target_device_for_event=target_device, owner=owner, ttl=ttl, now_f=now_f,
                    resume_ref=enc_resume, workload_pid=workload_pid,
                    owner_pid=owner_pid, unit_name=unit_for_lease, min_free=min_free,
                    expected_lease_generation=row["lease_generation"],
                    extra=extra, obs=obs)
            except _RaceRetry:
                continue
            self._wake_idle()
            return grant

        raise self._wait_exception(
            job_row_id=job_id, device_uuid=target_device, code=GPU_LEASE_ACTIVE,
            detail="concurrent lease grant won device race", now=self._now(now))

    def _grant_from_row(self, lease_row, now_f, attempt, *, tinfo=None) -> LeaseGrant:
        tinfo = tinfo or self._time_info(now_f)
        return LeaseGrant(
            job_id=lease_row["job_id"], device_uuid=lease_row["device_uuid"],
            lease_generation=int(lease_row["generation"]), lease_id=lease_row["lease_id"],
            project_id=lease_row["project_id"], owner=lease_row["owner"],
            resource_kind=lease_row["resource_kind"], acquired_at=float(lease_row["acquired_at"]),
            heartbeat_at=float(lease_row["heartbeat_at"]), expires_at=float(lease_row["expires_at"]),
            ttl_seconds=float(lease_row["ttl_seconds"]), resume_ref=_decode_ref(lease_row["resume_ref"]),
            attempt=int(attempt), server_time=tinfo["server_time"],
            server_timezone=tinfo["server_timezone"], server_time_local=tinfo["server_time_local"],
            unit_name=lease_row["unit_name"], workload_pid=lease_row["workload_pid"])

    def _insert_new_lease_tx(self, *, job_id, lease_key, resource_kind, target_device_for_event,
                             owner, ttl, now_f, resume_ref, workload_pid, owner_pid,
                             unit_name, min_free, expected_lease_generation, extra, obs):
        lease_id = uuid.uuid4().hex
        with self.store._tx() as db:
            job = self._job_row(db, job_id)
            if job["state"] != "QUEUED" or job["lease_generation"] != expected_lease_generation:
                raise _RaceRetry()
            if resource_kind == "gpu" and self._active_device_lease(db, lease_key) is not None:
                raise _RaceRetry()
            counter_key = lease_key if resource_kind == "gpu" else f"cpu:{job_id}"
            crow = db.execute("SELECT last_generation FROM device_lease_counters WHERE device_key=?",
                              (counter_key,)).fetchone()
            cnext = (int(crow["last_generation"]) if crow is not None else 0) + 1
            generation = max(cnext, int(job["lease_generation"]) + 1)
            db.execute(
                "INSERT INTO device_lease_counters(device_key,last_generation) VALUES(?,?) "
                "ON CONFLICT(device_key) DO UPDATE SET last_generation=excluded.last_generation",
                (counter_key, generation))

            eff_resume = resume_ref if resume_ref is not None else job["resume_ref"]
            expires = now_f + ttl
            new_attempt = int(job["attempt"]) + 1
            try:
                db.execute(
                    "INSERT INTO device_leases(lease_id,device_uuid,resource_kind,job_id,run_id,project_id,"
                    "owner,generation,state,acquired_at,heartbeat_at,expires_at,released_at,ttl_seconds,"
                    "workload_pid,owner_pid,unit_name,resume_ref,release_reason,min_free_memory_bytes,metadata_json)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (lease_id, lease_key, resource_kind, job_id, job["run_id"], job["project_id"],
                     owner, generation, "ACTIVE", now_f, now_f, expires, None, ttl, workload_pid, owner_pid,
                     unit_name, eff_resume, None, min_free, canonical(extra).decode("utf-8")))
            except sqlite3.IntegrityError as exc:
                raise _RaceRetry() from exc

            db.execute(
                "UPDATE job_queue SET state='RUNNING', lease_id=?, lease_generation=?, owner=?, "
                "heartbeat_at=?, expires_at=?, pid=COALESCE(?, pid), attempt=?, unit_name=?, "
                "wait_reason=NULL, wait_detail=NULL, wait_since=NULL, started_at=COALESCE(started_at, ?), "
                "finished_at=NULL, updated_at=? WHERE job_id=?",
                (lease_id, generation, owner, now_f, expires, workload_pid, new_attempt,
                 unit_name or job["unit_name"], now_f, now_f, job_id))
            for uinfo in extra.get("reclaimed_units") or []:
                self._insert_event(db, "STALE_UNIT_RECLAIMED", now=now_f, device_uuid=target_device_for_event,
                                   job_id=job_id, lease_id=lease_id, generation=generation,
                                   detail=dict(uinfo), obs=obs)
            self._insert_event(db, "LEASE_GRANTED", now=now_f, device_uuid=lease_key, job_id=job_id,
                               lease_id=lease_id, generation=generation, obs=obs,
                               detail={"owner": owner, "attempt": new_attempt, "resource_kind": resource_kind,
                                       "expires_at": expires, "ttl_seconds": ttl,
                                       "resume_ref": _decode_ref(eff_resume), "extra": extra})

            lrow = db.execute("SELECT * FROM device_leases WHERE lease_id=?", (lease_id,)).fetchone()
        return self._grant_from_row(lrow, now_f, new_attempt, tinfo=self._time_info(now_f, obs))

    def try_acquire(self, job_id, device_uuid=None, **kwargs) -> tuple:
        """Non-raising acquire variant returning ``(grant_or_None, info_or_None)``."""
        try:
            return self.acquire(job_id, device_uuid, **kwargs), None
        except LeaseUnavailable as exc:
            return None, dict(exc.info)

    def claim_next(self, owner, *, kind=None, device_uuid=None, project_id=None, ttl_seconds=None,
                   approve_gpu=False, capability_snapshot=None, min_free_memory_bytes=None, now=None):
        """Atomically claim highest-ranked dispatchable job, or None (reasons recorded)."""
        grants = self.dispatch(owner, kind=kind, device_uuid=device_uuid, project_id=project_id,
                               ttl_seconds=ttl_seconds, approve_gpu=approve_gpu,
                               capability_snapshot=capability_snapshot,
                               min_free_memory_bytes=min_free_memory_bytes, max_jobs=1, now=now)
        return grants[0] if grants else None

    def dispatch(self, owner, *, kind=None, device_uuid=None, project_id=None, ttl_seconds=None,
                 approve_gpu=False, capability_snapshot=None, min_free_memory_bytes=None,
                 max_jobs=None, now=None) -> list:
        """Claim up to max_jobs eligible jobs in priority/EDF/FIFO order (CPU runs in parallel)."""
        _owner_token(owner)
        if kind is not None:
            require(kind in ("gpu", "cpu"), "kind filter must be gpu or cpu")
        if max_jobs is not None:
            require(type(max_jobs) is int and max_jobs >= 1, "max_jobs must be positive int or None")
        now_f = self._now(now)
        self.reconcile(now=now_f, cache={})
        sql = "SELECT *, rowid AS _rowid FROM job_queue WHERE state='QUEUED'"
        args = []
        if kind is not None:
            sql += " AND kind=?"
            args.append(kind)
        if device_uuid is not None:
            sql += " AND device_uuid=?"
            args.append(device_uuid)
        if project_id is not None:
            sql += " AND project_id=?"
            args.append(project_id)
        with self.store._db() as db:
            rows = db.execute(sql, tuple(args)).fetchall()
        ordered = sorted(rows, key=lambda r: (-r["priority"],
                                              r["deadline"] if r["deadline"] is not None else float("inf"),
                                              r["created_at"], r["_rowid"]))
        self._propagate_dependency_failures(now=now_f)
        # Re-filter BLOCKED jobs propagated above.
        blocked_ids = set()
        with self.store._db() as db:
            for r in ordered:
                st = db.execute("SELECT state FROM job_queue WHERE job_id=?", (r["job_id"],)).fetchone()
                if st is None or st["state"] != "QUEUED":
                    blocked_ids.add(r["job_id"])
        ordered = [r for r in ordered if r["job_id"] not in blocked_ids]

        cache = {}
        grants = []
        unattempted = []
        for row in ordered:
            if max_jobs is not None and len(grants) >= max_jobs:
                unattempted.append(row)
                continue
            # Re-read fresh row state in case dependency propagation changed it.
            try:
                grant = self._acquire_impl(
                    row["job_id"], row["device_uuid"] if row["kind"] == "gpu" else None,
                    owner=owner, ttl_seconds=ttl_seconds, approve_gpu=approve_gpu,
                    capability_snapshot=capability_snapshot,
                    min_free_memory_bytes=min_free_memory_bytes, now=now_f, _cache=cache)
                grants.append(grant)
            except LeaseUnavailable:
                continue
            except StateConflict:
                continue

        if unattempted:
            with self.store._tx() as db:
                for row in unattempted:
                    cur = db.execute("SELECT state, wait_reason FROM job_queue WHERE job_id=?",
                                     (row["job_id"],)).fetchone()
                    if cur is not None and cur["state"] == "QUEUED" and cur["wait_reason"] is None:
                        db.execute("UPDATE job_queue SET wait_reason=? WHERE job_id=?",
                                   (QUEUE_ORDER, row["job_id"]))
        return grants

    def wait_for_lease(self, job_id, owner, *, device_uuid=None, timeout=60.0, poll_interval=DEFAULT_POLL_INTERVAL_SECONDS,
                       on_wait=None, now=None, **acquire_kwargs) -> LeaseGrant:
        """Block until lease acquired, non-retryable failure, or wall-clock timeout.

        Sleeps on the shared per-DB condition variable: lease release, reclaim, resume
        and dependency completion notify_all() and wake waiters immediately (idle
        wakeup). Bounded poll_interval plus lease_events sequence check also catches
        cross-process state changes. `on_wait(info)` receives server time, timezone,
        reason code and waiting duration (#99 retry log contract).
        """
        timeout_f = _finite(timeout, "timeout")
        require(timeout_f > 0, "timeout must be > 0")
        poll_f = _finite(poll_interval, "poll_interval")
        require(poll_f > 0, "poll_interval must be > 0")
        require(on_wait is None or callable(on_wait), "on_wait must be callable")
        deadline_mono = time.monotonic() + timeout_f
        start_mono = time.monotonic()
        last_info = None
        while True:
            try:
                return self.acquire(job_id, device_uuid, now=now, **acquire_kwargs, owner=owner)
            except LeaseUnavailable as exc:
                last_info = dict(exc.info)
                if last_info.get("reason_code") == GPU_LEASE_ACTIVE:
                    # Give dead-child / orphaned unit cross-check a chance to release GPU early.
                    self.reconcile(now=now)
                    try:
                        return self.acquire(job_id, device_uuid, now=now, **acquire_kwargs, owner=owner)
                    except LeaseUnavailable as exc2:
                        last_info = dict(exc2.info)
                if callable(on_wait):
                    on_wait(dict(last_info))
                if not last_info.get("retryable", True) or last_info.get("reason_code") in NON_RETRYABLE_WAIT_CODES:
                    raise
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0:
                break
            seen_seq = self._latest_event_seq()
            with self._cond:
                # Avoid missed wakeup: if lease events committed since last check, skip sleep.
                if self._latest_event_seq() <= seen_seq and (deadline_mono - time.monotonic()) > 0:
                    self._cond.wait(timeout=min(poll_f, max(0.0, deadline_mono - time.monotonic())))

        if last_info is not None:
            now_f = self._now(now)
            elapsed_wall = max(0.0, time.monotonic() - start_mono)
            info = {**last_info, **self._time_info(now_f),
                    "waiting_seconds": max(float(last_info.get("waiting_seconds", 0.0)), elapsed_wall),
                    "wait_timed_out": True}
            info["reason_detail"] = (last_info.get("reason_detail", "lease wait timed out")
                                     + f" (wait timed out after {timeout_f:.3f}s)")
            info["retry_log"] = format_retry_log(info)
            raise LeaseUnavailable(last_info["reason_code"], info["reason_detail"], info)
        raise LeaseUnavailable(LIVE_RESOURCE_UNKNOWN, "lease wait timed out")

    # ----- ownership fencing, heartbeat, process attach -----

    def _assert_current_lease(self, db, job_id, owner, generation, *, lease_id=None,
                              expected_lease_id=None, project_id=None, now) -> tuple:
        job = self._job_row(db, job_id)
        if project_id is not None and job["project_id"] != project_id:
            raise StateConflict("cross-project lease operation refused")
        if type(generation) is not int or generation < 1 or job["lease_generation"] != generation:
            raise StateConflict("stale lease generation")
        if job["state"] != "RUNNING" or job["owner"] != owner or job["lease_id"] is None:
            raise StateConflict("job not RUNNING under this lease owner")
        lrow = db.execute("SELECT * FROM device_leases WHERE lease_id=?", (job["lease_id"],)).fetchone()
        if lrow is None or lrow["state"] != "ACTIVE":
            raise StateConflict("lease not ACTIVE")
        if lrow["job_id"] != job_id or lrow["owner"] != owner or int(lrow["generation"]) != generation:
            raise StateConflict("stale lease ownership")
        if lrow["expires_at"] <= now:
            raise StateConflict("lease expired")
        if lease_id is not None and lrow["lease_id"] != lease_id:
            raise StateConflict("lease id mismatch")
        if expected_lease_id is not None and lrow["lease_id"] != expected_lease_id:
            raise StateConflict("lease id mismatch")
        return job, lrow

    def can_commit(self, job_id, owner, generation, *, lease_id=None, now=None) -> bool:
        now_f = self._now(now)
        try:
            with self.store._db() as db:
                self._assert_current_lease(db, job_id, owner, generation, lease_id=lease_id, now=now_f)
            return True
        except (StateConflict, KeyError):
            return False

    def assert_can_commit(self, job_id, owner, generation, *, lease_id=None, now=None):
        """Raise StateConflict unless (job_id, owner, generation) holds current live lease."""
        now_f = self._now(now)
        with self.store._db() as db:
            self._assert_current_lease(db, job_id, owner, generation, lease_id=lease_id, now=now_f)
        return True

    def attach_process(self, job_id, owner, generation, pid, *, unit_name=None, now=None) -> dict:
        require(type(pid) is int and pid > 0, "pid must be positive integer")
        if unit_name is not None:
            _unit_name(unit_name)
        now_f = self._now(now)
        with self.store._tx() as db:
            job, lrow = self._assert_current_lease(db, job_id, owner, generation, now=now_f)
            eff_unit = unit_name or lrow["unit_name"]
            db.execute("UPDATE device_leases SET workload_pid=?, unit_name=? WHERE lease_id=?",
                       (pid, eff_unit, lrow["lease_id"]))
            db.execute("UPDATE job_queue SET pid=?, unit_name=?, updated_at=? WHERE job_id=?",
                       (pid, eff_unit, now_f, job_id))
            self._insert_event(db, "PROCESS_ATTACHED", now=now_f, device_uuid=lrow["device_uuid"],
                               job_id=job_id, lease_id=lrow["lease_id"], generation=generation,
                               detail={"pid": pid, "unit_name": eff_unit})
        self._wake_idle()
        return self.evaluate(job_id, now=now_f)

    def heartbeat(self, job_id, owner, generation, *, ttl_seconds=None, workload_pid=None,
                  verify_process=True, now=None, project_id=None) -> dict:
        """Renew ACTIVE lease after fencing check and workload-process liveness cross-check.

        Expired leases or old generations are NEVER resurrected (StateConflict).
        A confirmed-dead workload process also fails the heartbeat without extending
        expiry; unknown liveness (transient probe failure) is recorded and does not
        falsely fail an active owner (reclaim still refuses when liveness is unknown).
        """
        _owner_token(owner)
        ttl = self._validate_ttl(ttl_seconds)
        now_f = self._now(now)
        with self.store._db() as db:
            _, lrow = self._assert_current_lease(db, job_id, owner, generation,
                                                 project_id=project_id, now=now_f)
            pid = workload_pid if workload_pid is not None else lrow["workload_pid"]
            device_uuid = lrow["device_uuid"]
            resource_kind = lrow["resource_kind"]
            lease_id = lrow["lease_id"]

        if workload_pid is not None:
            require(type(workload_pid) is int and workload_pid > 0, "workload_pid must be positive int")

        process_alive = None
        if verify_process and pid is not None:
            alive_map = self._query_pids_alive([pid], device_uuid=device_uuid)
            process_alive = alive_map.get(pid)
            if process_alive is False:
                # Cross-check GPU VRAM/processes: dead child means owner wrapper may still
                # be heartbeating; refuse to extend lease so reconciler can recover it.
                raise StateConflict("lease workload process is not alive")

        with self.store._tx() as db:
            _, lrow2 = self._assert_current_lease(db, job_id, owner, generation,
                                                  project_id=project_id, now=now_f)
            if lrow2["lease_id"] != lease_id or lrow2["expires_at"] <= now_f:
                raise StateConflict("lease changed or expired during process check")
            expires = now_f + ttl
            eff_pid = workload_pid if workload_pid is not None else lrow2["workload_pid"]
            db.execute("UPDATE device_leases SET heartbeat_at=?, expires_at=?, workload_pid=? WHERE lease_id=?",
                       (now_f, expires, eff_pid, lease_id))
            db.execute("UPDATE job_queue SET heartbeat_at=?, expires_at=?, pid=COALESCE(?, pid), updated_at=? "
                       "WHERE job_id=?", (now_f, expires, eff_pid, now_f, job_id))
        return {
            "job_id": job_id, "owner": owner, "generation": generation, "lease_generation": generation,
            "leaseGeneration": generation, "lease_id": lease_id, "device_uuid": device_uuid,
            "resource_kind": resource_kind, "heartbeat_at": now_f, "expires_at": expires,
            "workload_pid": eff_pid, "process_alive": process_alive, **self._time_info(now_f),
        }

    def _query_pids_alive(self, pids, device_uuid=None) -> dict:
        """Best-effort PID liveness via inspector (supports custom or subprocess inspector)."""
        pids = [p for p in pids if type(p) is int and p > 0]
        if not pids:
            return {}
        pa = getattr(self.inspector, "process_alive", None)
        if callable(pa) and len(pids) == 1:
            try:
                val = pa(pids[0])
                if val is not None:
                    return {pids[0]: val}
            except Exception:
                pass
        if isinstance(self.inspector, SubprocessLeaseInspector):
            try:
                ok, payload, _ = self.inspector._run_script(build_pid_probe_script(pids))
                if ok and payload and isinstance(payload.get("alive"), dict):
                    raw = payload["alive"]
                    out = {}
                    for p in pids:
                        v = raw.get(str(p), raw.get(p))
                        out[p] = v if v is None or type(v) is bool else None
                    return out
            except Exception:
                pass
        if callable(pa):
            out = {}
            for p in pids:
                try:
                    v = pa(p)
                except Exception:
                    v = None
                out[p] = v if v is None or type(v) is bool else None
            return out
        if device_uuid is not None and device_uuid != CPU_DEVICE_KEY:
            try:
                obs = self.inspector.observe(device_uuid, unit_names=(), pids=pids, now=self._now(None))
                obs = DeviceObservation.from_dict(obs)
                return {p: obs.alive_pids.get(p) for p in pids}
            except Exception:
                pass
        return {p: None for p in pids}

    def maintain_lease(self, job_id, owner, generation, *, ttl_seconds=None, interval=None,
                       on_beat=None, verify_process=True):
        return DeviceLeaseHeartbeat(self, job_id, owner, generation, ttl_seconds=ttl_seconds,
                                    interval=interval, on_beat=on_beat, verify_process=verify_process)

    # ----- commit fencing -----

    def commit_stage(self, job_id, owner, generation, stage_id, receipt, *, verify_artifact,
                     resume_ref=None, lease_id=None, project_id=None, now=None) -> dict:
        """Commit a stage receipt only under current live lease generation.

        Verifies artifact via mandatory server callback BEFORE opening write tx, then
        fences on (job_id, owner, generation, lease ACTIVE, expires_at > now) inside the
        same transaction that writes job_receipts + lease_events + resume_ref cursor.
        Old generations never commit and never update resume_ref.
        """
        require(isinstance(stage_id, str) and 0 < len(stage_id) <= 128, "invalid stage_id")
        require(type(receipt) is dict, "receipt must be dict")
        require(callable(verify_artifact), "verify_artifact server callback required")
        require(verify_artifact(receipt) is True, "artifact verification failed")
        encoded = canonical(receipt).decode("utf-8")
        receipt_digest = digest(receipt)
        now_f = self._now(now)
        enc_resume = _encode_ref(resume_ref) if resume_ref is not None else None

        with self.store._tx() as db:
            job, lrow = self._assert_current_lease(
                db, job_id, owner, generation, lease_id=lease_id, project_id=project_id, now=now_f)
            attempt = int(job["attempt"])
            prior = db.execute(
                "SELECT receipt_json FROM job_receipts WHERE job_id=? AND attempt=? AND stage_id=?",
                (job_id, attempt, stage_id)).fetchone()
            if prior is not None:
                if prior["receipt_json"] != encoded:
                    raise StateConflict("conflicting stage receipt for current attempt")
                return {"committed": False, "duplicate": True, "job_id": job_id, "stage_id": stage_id,
                        "attempt": attempt, "lease_generation": generation, "digest": receipt_digest}
            db.execute(
                "INSERT INTO job_receipts(job_id,attempt,stage_id,receipt_json,lease_generation,digest)"
                " VALUES(?,?,?,?,?,?)",
                (job_id, attempt, stage_id, encoded, generation, receipt_digest))
            if enc_resume is not None:
                db.execute("UPDATE job_queue SET resume_ref=?, updated_at=? WHERE job_id=?",
                           (enc_resume, now_f, job_id))
            self._insert_event(db, "STAGE_COMMITTED", now=now_f, device_uuid=lrow["device_uuid"],
                               job_id=job_id, lease_id=lrow["lease_id"], generation=generation,
                               detail={"stage_id": stage_id, "attempt": attempt,
                                       "receipt_digest": receipt_digest, "resume_ref": resume_ref})
        return {"committed": True, "duplicate": False, "job_id": job_id, "stage_id": stage_id,
                "attempt": attempt, "lease_generation": generation, "digest": receipt_digest}

    def job_receipts(self, job_id) -> list:
        with self.store._db() as db:
            rows = db.execute(
                "SELECT job_id, attempt, stage_id, receipt_json, lease_generation, digest FROM job_receipts "
                "WHERE job_id=? ORDER BY attempt ASC, rowid ASC", (job_id,)).fetchall()
        return [{"job_id": r["job_id"], "attempt": r["attempt"], "stage_id": r["stage_id"],
                 "receipt": loads(r["receipt_json"]), "lease_generation": r["lease_generation"],
                 "digest": r["digest"]} for r in rows]

    # ----- release / pause / external wait / resume / retry / cancel -----

    def _release_impl(self, job_id, owner, generation, *, state, reason, resume_ref, detail=None,
                      expected_lease_id=None, project_id=None, now=None) -> dict:
        require(state in RELEASE_NEXT_STATES, "invalid release target state")
        mapped_state = "SUCCEEDED" if state == "COMPLETE" else state
        _owner_token(owner)
        now_f = self._now(now)
        enc_resume = _encode_ref(resume_ref) if resume_ref is not None else None

        with self.store._tx() as db:
            job = self._job_row(db, job_id)
            if project_id is not None and job["project_id"] != project_id:
                raise StateConflict("cross-project lease release refused")
            try:
                job, lrow = self._assert_current_lease(
                    db, job_id, owner, generation, expected_lease_id=expected_lease_id, now=now_f)
            except StateConflict:
                # Idempotent attributable cleanup: if THIS exact generation was already
                # released (and never superseded by a running newer lease), no-op safely.
                prior_lease = db.execute(
                    "SELECT * FROM device_leases WHERE job_id=? AND generation=? AND owner=? "
                    "ORDER BY rowid DESC LIMIT 1", (job_id, generation, owner)).fetchone()
                if (prior_lease is not None and prior_lease["state"] in ("RELEASED", "RECLAIMED")
                        and (expected_lease_id is None or prior_lease["lease_id"] == expected_lease_id)
                        and job["state"] != "RUNNING"):
                    return {"job_id": job_id, "state": job["state"], "released": True,
                            "idempotent": True, "lease_generation": generation,
                            "resume_ref": _decode_ref(job["resume_ref"])}
                raise

            eff_resume = enc_resume if enc_resume is not None else job["resume_ref"]
            retry_only = mapped_state in ("PAUSED", "INTERRUPTED") and not eff_resume
            release_reason = reason or mapped_state
            db.execute(
                "UPDATE device_leases SET state='RELEASED', released_at=?, release_reason=?, resume_ref=? "
                "WHERE lease_id=?",
                (now_f, release_reason, eff_resume, lrow["lease_id"]))
            wait_reason = mapped_state if mapped_state in ("PAUSED", "WAITING_EXTERNAL", "INTERRUPTED") else None
            if reason == "STOP_AFTER_REACHED" and mapped_state == "PAUSED":
                wait_reason = STOP_AFTER_REACHED
            finished_at = now_f if mapped_state in JOB_TERMINAL_STATES else None
            db.execute(
                "UPDATE job_queue SET state=?, owner=NULL, lease_id=NULL, heartbeat_at=NULL, expires_at=NULL, "
                "pid=NULL, resume_ref=?, cancel_requested=CASE WHEN ?='CANCELLED' THEN 1 ELSE cancel_requested END, "
                "finished_at=?, wait_reason=?, wait_detail=?, wait_since=CASE WHEN ? IS NULL THEN NULL ELSE ? END, "
                "updated_at=? WHERE job_id=?",
                (mapped_state, eff_resume, mapped_state, finished_at, wait_reason, detail,
                 wait_reason, now_f if wait_reason is not None else None, now_f, job_id))
            self._insert_event(db, "LEASE_RELEASED", now=now_f, device_uuid=lrow["device_uuid"],
                               job_id=job_id, lease_id=lrow["lease_id"], generation=generation,
                               detail={"next_state": mapped_state, "release_reason": release_reason,
                                       "detail": detail, "resume_ref": _decode_ref(eff_resume),
                                       "retry_only": retry_only, "project_id": job["project_id"]})
        self._propagate_dependency_failures(now=now_f)
        self._wake_idle()
        out = self.evaluate(job_id, now=now_f)
        out["released"] = True
        out["idempotent"] = False
        return out

    def release(self, job_id, owner, generation, *, state="SUCCEEDED", reason="completed",
                resume_ref=None, detail=None, expected_lease_id=None, project_id=None, now=None) -> dict:
        return self._release_impl(job_id, owner, generation, state=state, reason=reason,
                                  resume_ref=resume_ref, detail=detail,
                                  expected_lease_id=expected_lease_id, project_id=project_id, now=now)

    def pause(self, job_id, owner, generation, *, resume_ref=None, seal_cursor=None, now=None) -> dict:
        """Seal cursor/checkpoint BEFORE releasing lease and enter PAUSED."""
        require(seal_cursor is None or callable(seal_cursor), "seal_cursor must be callable")
        sealed = resume_ref
        if seal_cursor is not None:
            cursor = seal_cursor()
            require(cursor is not None, "seal_cursor returned no resumable cursor")
            if isinstance(cursor, str) and cursor and resume_ref is None:
                sealed = cursor
            elif isinstance(resume_ref, dict) and isinstance(cursor, dict):
                sealed = {**resume_ref, "cursor": cursor}
            elif sealed is None:
                sealed = cursor
        return self._release_impl(job_id, owner, generation, state="PAUSED", reason="PAUSED",
                                  resume_ref=sealed, detail="paused with cursor seal before lease release",
                                  now=now)

    def wait_external(self, job_id, owner, generation, *, cursor_ref=None, resume_ref=None,
                      seal_cursor=None, now=None) -> dict:
        """Seal external handoff cursor and release lease entering WAITING_EXTERNAL."""
        require(seal_cursor is None or callable(seal_cursor), "seal_cursor must be callable")
        sealed = cursor_ref if cursor_ref is not None else resume_ref
        if seal_cursor is not None:
            cursor = seal_cursor()
            require(cursor is not None, "seal_cursor returned no external cursor")
            sealed = cursor
        return self._release_impl(job_id, owner, generation, state="WAITING_EXTERNAL",
                                  reason="WAITING_EXTERNAL", resume_ref=sealed,
                                  detail="external wait cursor sealed; lease released", now=now)

    def resume(self, job_id, *, resume_ref=None, verify_cursor=None, now=None) -> dict:
        """Requeue a PAUSED / INTERRUPTED / WAITING_EXTERNAL job from a verified cursor."""
        require(verify_cursor is None or callable(verify_cursor), "verify_cursor must be callable")
        row = self.get_job(job_id)
        if row["state"] == "QUEUED":
            return row
        if row["state"] not in ("PAUSED", "INTERRUPTED", "WAITING_EXTERNAL"):
            raise StateConflict("job state not resumable: " + row["state"])
        eff_ref = resume_ref if resume_ref is not None else row["resume_ref"]
        if eff_ref is None:
            raise StateConflict("no sealed checkpoint/cursor available; retry required (retry-only)")
        check_row = dict(row, resume_ref=_decode_ref(_encode_ref(eff_ref)))
        if verify_cursor is not None:
            require(verify_cursor(check_row) is True, "resume cursor verification failed")
        now_f = self._now(now)
        enc_ref = _encode_ref(eff_ref)
        with self.store._tx() as db:
            cur = self._job_row(db, job_id)
            if cur["state"] != row["state"] or cur["lease_generation"] != row["lease_generation"]:
                raise StateConflict("job changed during resume cursor verification")
            already_queued = cur["state"] == "QUEUED"
            if not already_queued:
                db.execute(
                    "UPDATE job_queue SET state='QUEUED', resume_ref=?, cancel_requested=0, owner=NULL, "
                    "lease_id=NULL, expires_at=NULL, heartbeat_at=NULL, finished_at=NULL, wait_reason=NULL, "
                    "wait_detail=NULL, wait_since=NULL, updated_at=? WHERE job_id=?",
                    (enc_ref, now_f, job_id))
                self._insert_event(db, "RESUME_QUEUED", now=now_f, device_uuid=cur["device_uuid"],
                                   job_id=job_id, generation=cur["lease_generation"],
                                   detail={"from_state": cur["state"], "resume_ref": _decode_ref(enc_ref)})
        self._wake_idle()
        return self.evaluate(job_id, now=now_f)

    def retry(self, job_id, *, resume_ref=None, now=None) -> dict:
        """Explicit new attempt from FAILED/CANCELLED/INTERRUPTED/PAUSED (fresh cursor by default)."""
        row = self.get_job(job_id)
        if row["state"] not in ("FAILED", "CANCELLED", "INTERRUPTED", "PAUSED"):
            raise StateConflict("job state not retryable: " + row["state"])
        now_f = self._now(now)
        enc_ref = _encode_ref(resume_ref) if resume_ref is not None else None
        with self.store._tx() as db:
            cur = self._job_row(db, job_id)
            if cur["state"] != row["state"]:
                raise StateConflict("job changed during retry")
            db.execute(
                "UPDATE job_queue SET state='QUEUED', resume_ref=?, cancel_requested=0, owner=NULL, "
                "lease_id=NULL, expires_at=NULL, heartbeat_at=NULL, finished_at=NULL, wait_reason=NULL, "
                "wait_detail=NULL, wait_since=NULL, updated_at=? WHERE job_id=?",
                (enc_ref, now_f, job_id))
            self._insert_event(db, "RETRY_QUEUED", now=now_f, device_uuid=cur["device_uuid"],
                               job_id=job_id, generation=cur["lease_generation"],
                               detail={"previous_state": cur["state"], "resume_ref": _decode_ref(enc_ref)})
        self._wake_idle()
        return self.evaluate(job_id, now=now_f)

    def request_cancel(self, job_id, *, now=None) -> dict:
        """Cooperative cancel request. Never kills processes; running owner acknowledges."""
        now_f = self._now(now)
        with self.store._tx() as db:
            cur = self._job_row(db, job_id)
            if cur["state"] not in JOB_TERMINAL_STATES:
                if cur["state"] in ("QUEUED", "BLOCKED"):
                    db.execute("UPDATE job_queue SET state='CANCELLED', cancel_requested=1, finished_at=?, "
                               "wait_reason='CANCELLED', updated_at=? WHERE job_id=?", (now_f, now_f, job_id))
                    self._insert_event(db, "CANCELLED", now=now_f, device_uuid=cur["device_uuid"],
                                       job_id=job_id, generation=cur["lease_generation"],
                                       detail={"from_state": cur["state"]})
                elif not cur["cancel_requested"]:
                    db.execute("UPDATE job_queue SET cancel_requested=1, updated_at=? WHERE job_id=?",
                               (now_f, job_id))
                    self._insert_event(db, "CANCEL_REQUESTED", now=now_f, device_uuid=cur["device_uuid"],
                                       job_id=job_id, generation=cur["lease_generation"], detail={})
        self._propagate_dependency_failures(now=now_f)
        self._wake_idle()
        return self.evaluate(job_id, now=now_f)

    def cancelled(self, job_id, owner, generation, *, now=None) -> bool:
        now_f = self._now(now)
        with self.store._db() as db:
            job, _ = self._assert_current_lease(db, job_id, owner, generation, now=now_f)
            return bool(job["cancel_requested"])

    def should_stop(self, job_id, *, step=None, now=None, elapsed_seconds=None) -> dict:
        """Evaluate cooperative stop signals for the RUNNING job (cancel/stop_after/deadline)."""
        now_f = self._now(now)
        row = self.evaluate(job_id, now=now_f)
        deadline_stop = (
            row["state"] == "RUNNING" and row["deadline_passed"] and not row["allow_finish_after_deadline"]
        )
        cfg = row["stop_after"]
        sa_reached = stop_after_reached(cfg, step=step, now=now_f, started_at=row["started_at"],
                                        elapsed_seconds=elapsed_seconds)
        stop = bool(row["cancel_requested"]) or sa_reached or deadline_stop
        reason = None
        if row["cancel_requested"]:
            reason = "CANCEL_REQUESTED"
        elif sa_reached:
            reason = STOP_AFTER_REACHED
        elif deadline_stop:
            reason = DEADLINE_WINDOW_CLOSED
        return {"job_id": job_id, "should_stop": stop, "reason": reason,
                "stop_after_reached": sa_reached, "cancel_requested": bool(row["cancel_requested"]),
                "deadline_passed": bool(row["deadline_passed"]),
                "allow_natural_finish": row["allow_natural_finish"]}

    def _propagate_dependency_failures(self, *, now=None):
        """Transition only failed-dependency transitive QUEUED jobs to BLOCKED."""
        now_f = self._now(now)
        changed_any = False
        with self.store._tx() as db:
            for _ in range(32):  # bounded transitive closure passes
                rows = db.execute("SELECT job_id, depends_on FROM job_queue WHERE state='QUEUED'").fetchall()
                batch = []
                for r in rows:
                    deps = loads(r["depends_on"])
                    if not deps:
                        continue
                    status, failed, _ = self._check_dependencies(db, r["job_id"], deps)
                    if status == "failed":
                        batch.append((r["job_id"], failed))
                if not batch:
                    break
                for jid, failed in batch:
                    cur = db.execute("SELECT state, wait_reason FROM job_queue WHERE job_id=?", (jid,)).fetchone()
                    if cur is None or cur["state"] != "QUEUED":
                        continue
                    db.execute("UPDATE job_queue SET state='BLOCKED', wait_reason=?, wait_detail=?, "
                               "wait_since=COALESCE(wait_since, ?), updated_at=? WHERE job_id=?",
                               (DEPENDENCY_FAILED, "dependency failed/blocked: " + ",".join(failed),
                                now_f, now_f, jid))
                    self._insert_event(db, "JOB_BLOCKED", now=now_f, job_id=jid, generation=0,
                                       detail={"reason_code": DEPENDENCY_FAILED, "failed_dependencies": failed})
                    changed_any = True
        if changed_any:
            self._wake_idle()

    # ----- reconciliation of expired / orphaned leases -----

    def _reclaim_old_lease_record(self, old_lease, *, now, reason, extra=None, obs=None,
                                  job_target_state="INTERRUPTED", expected_heartbeat_at=None):
        """Atomically mark an old ACTIVE lease RECLAIMED and reconcile its job state.

        When expected_heartbeat_at is given, refuses if the lease row was heartbeated
        or updated since the caller read it (TOCTOU guard against racing renewals).
        """
        extra = dict(extra or {})
        units_seen = extra.get("reclaimed_units") or []
        with self.store._tx() as db:
            cur = db.execute("SELECT * FROM device_leases WHERE lease_id=?", (old_lease["lease_id"],)).fetchone()
            if cur is None or cur["state"] != "ACTIVE":
                return False
            if expected_heartbeat_at is not None and cur["heartbeat_at"] != expected_heartbeat_at:
                return False
            db.execute("UPDATE device_leases SET state='RECLAIMED', released_at=?, release_reason=? WHERE lease_id=?",
                       (now, reason, cur["lease_id"]))
            self._insert_event(db, "LEASE_RECLAIMED", now=now, device_uuid=cur["device_uuid"],
                               job_id=cur["job_id"], lease_id=cur["lease_id"], generation=cur["generation"],
                               detail={"release_reason": reason, "expired_seconds": max(0.0, now - cur["expires_at"]),
                                       **extra}, obs=obs)
            for uinfo in units_seen:
                self._insert_event(db, "STALE_UNIT_RECLAIMED", now=now, device_uuid=cur["device_uuid"],
                                   job_id=cur["job_id"], lease_id=cur["lease_id"], generation=cur["generation"],
                                   detail=dict(uinfo), obs=obs)
            if job_target_state is not None:
                jrow = db.execute("SELECT state, lease_id, resume_ref FROM job_queue WHERE job_id=?",
                                  (cur["job_id"],)).fetchone()
                if jrow is not None and jrow["state"] == "RUNNING" and jrow["lease_id"] == cur["lease_id"]:
                    if job_target_state == "QUEUED":
                        db.execute("UPDATE job_queue SET state='QUEUED', owner=NULL, lease_id=NULL, expires_at=NULL, "
                                   "heartbeat_at=NULL, pid=NULL, wait_reason=NULL, wait_detail=NULL, wait_since=NULL, "
                                   "updated_at=? WHERE job_id=?", (now, cur["job_id"]))
                        self._insert_event(db, "RETRY_QUEUED", now=now, device_uuid=cur["device_uuid"],
                                           job_id=cur["job_id"], generation=cur["generation"],
                                           detail={"previous_state": "RUNNING", "reason": reason,
                                                   "resume_ref": _decode_ref(jrow["resume_ref"])})
                    else:
                        retry_only = jrow["resume_ref"] is None
                        db.execute("UPDATE job_queue SET state='INTERRUPTED', owner=NULL, lease_id=NULL, expires_at=NULL, "
                                   "heartbeat_at=NULL, pid=NULL, wait_reason='INTERRUPTED', wait_detail=?, "
                                   "wait_since=?, updated_at=? WHERE job_id=?",
                                   (reason, now, now, cur["job_id"]))
                        self._insert_event(db, "JOB_INTERRUPTED", now=now, device_uuid=cur["device_uuid"],
                                           job_id=cur["job_id"], lease_id=cur["lease_id"], generation=cur["generation"],
                                           detail={"reason": reason, "resume_ref": _decode_ref(jrow["resume_ref"]),
                                                   "retry_only": retry_only})
        return True

    def _reconcile_lease_row(self, lrow, *, now, auto_requeue=False, cache=None) -> dict:
        """Reconcile one ACTIVE lease row. Never reclaims unverified process/unit/VRAM."""
        d_lease = dict(lrow)
        resource_kind = d_lease["resource_kind"]
        expires_at = d_lease["expires_at"]
        expired = expires_at <= now

        if resource_kind == "cpu":
            if not expired:
                if d_lease["workload_pid"]:
                    alive_map = self._query_pids_alive([d_lease["workload_pid"]])
                    if alive_map.get(d_lease["workload_pid"]) is not False:
                        return {"lease_id": d_lease["lease_id"], "reclaimed": False, "reason": "CPU lease active"}
                else:
                    return {"lease_id": d_lease["lease_id"], "reclaimed": False, "reason": "CPU lease active"}
            target_state = "QUEUED" if (auto_requeue and d_lease["resume_ref"]) else "INTERRUPTED"
            ok = self._reclaim_old_lease_record(
                d_lease, now=now, reason="CPU lease expired and heartbeat stopped" if expired
                else "CPU workload process exited", job_target_state=target_state,
                expected_heartbeat_at=d_lease["heartbeat_at"])
            return {"lease_id": d_lease["lease_id"], "reclaimed": ok,
                    "reason": "reclaimed" if ok else "state changed"}

        # GPU lease: unexpired leases are protected first ("先保护运行中任务"), unless
        # their bound workload process is confirmed dead (heartbeat/process cross-check).
        with self.store._db() as db:
            jrow = db.execute("SELECT * FROM job_queue WHERE job_id=?", (d_lease["job_id"],)).fetchone()
        job_dict = self._decode_job_row(jrow) if jrow is not None else {
            "job_id": d_lease["job_id"], "tracked_units": [], "unit_name": d_lease["unit_name"]}

        unit_names = self._tracked_units_for(job_dict, (), d_lease)
        pids = [p for p in (d_lease["workload_pid"], d_lease["owner_pid"]) if type(p) is int and p > 0]
        obs = self._observe(d_lease["device_uuid"], unit_names=unit_names, pids=pids, now=now, cache=cache)

        if not expired:
            # Protected unexpired lease: only reclaim when bound workload process is confirmed dead
            # and device is verified free of its processes (and units clean).
            wl_pid = d_lease["workload_pid"]
            if wl_pid is None:
                return {"lease_id": d_lease["lease_id"], "reclaimed": False, "reason": "active unexpired lease protected"}
            alive = obs.alive_pids.get(wl_pid) if obs.alive_pids else None
            if alive is not False or not obs.observed:
                return {"lease_id": d_lease["lease_id"], "reclaimed": False, "reason": "active unexpired lease protected"}

        ok, code, detail, extra, obs_after = self._verify_device_for_grant(
            device_uuid=d_lease["device_uuid"], job_row=job_dict,
            min_free=(d_lease["min_free_memory_bytes"] if d_lease["min_free_memory_bytes"] is not None
                      else self.min_free_memory_bytes),
            now=now, old_lease=d_lease, cache=cache)

        if not ok:
            # Keep old lease row ACTIVE in DB so partial unique index still enforces exclusion;
            # record explicit wait reason on associated job / report it on this lease.
            if jrow is not None and jrow["state"] == "RUNNING" and jrow["lease_id"] == d_lease["lease_id"]:
                self._record_wait(d_lease["job_id"], code, detail, now, extra=extra,
                                  device_uuid=d_lease["device_uuid"])
            return {"lease_id": d_lease["lease_id"], "device_uuid": d_lease["device_uuid"],
                    "reclaimed": False, "reason_code": code, "reason": detail,
                    "expired": expired, **extra}

        has_resume = bool(d_lease["resume_ref"]) or bool(job_dict.get("resume_ref"))
        target_state = "QUEUED" if (auto_requeue and has_resume) else "INTERRUPTED"
        reason = ("expired lease verified idle (process exited, VRAM free, units clean)" if expired
                  else "workload process exited while owner still active; verified device free")
        reclaimed = self._reclaim_old_lease_record(
            d_lease, now=now, reason=reason, extra=extra, obs=obs_after, job_target_state=target_state,
            expected_heartbeat_at=d_lease["heartbeat_at"])
        self._propagate_dependency_failures(now=now)
        self._wake_idle()
        return {"lease_id": d_lease["lease_id"], "device_uuid": d_lease["device_uuid"],
                "reclaimed": reclaimed, "expired": expired, "job_target_state": target_state,
                "reason_code": (None if reclaimed else "LEASE_STATE_CHANGED"),
                **extra}

    def reconcile(self, *, now=None, auto_requeue=False, tracked_units=(), cache=None) -> dict:
        """Verify and reclaim orphaned/expired leases; never kill external/live processes.

        Also cleans verified `active/exited` leftover units passed in tracked_units even
        when no DB lease row references them (#99 orphaned systemd-run unit).
        """
        now_f = self._now(now)
        local_cache = cache if cache is not None else {}
        with self.store._db() as db:
            active_rows = db.execute(
                "SELECT * FROM device_leases WHERE state='ACTIVE' ORDER BY acquired_at ASC").fetchall()
        results = []
        reclaimed = 0
        for row in active_rows:
            res = self._reconcile_lease_row(row, now=now_f, auto_requeue=auto_requeue, cache=local_cache)
            results.append(res)
            if res.get("reclaimed"):
                reclaimed += 1

        # Orphan unit sweep for explicitly tracked units on idle devices with no ACTIVE lease.
        extra_units = sorted({_unit_name(u) for u in tracked_units})
        orphan_cleaned = []
        if extra_units:
            devices = set()
            for u in extra_units:
                with self.store._db() as db:
                    drows = db.execute(
                        "SELECT DISTINCT device_uuid FROM device_leases WHERE unit_name=?", (u,)).fetchall()
                for dr in drows:
                    devices.add(dr["device_uuid"])
            # Also sweep any device with queued jobs that has no ACTIVE lease.
            with self.store._db() as db:
                qdevs = db.execute("SELECT DISTINCT device_uuid FROM job_queue WHERE kind='gpu'").fetchall()
            devices.update(r["device_uuid"] for r in qdevs)
            for dev in sorted(devices):
                with self.store._db() as db:
                    if self._active_device_lease(db, dev) is not None:
                        continue
                dummy_job = {"job_id": "__orphan_unit_sweep__", "tracked_units": extra_units, "unit_name": None}
                ok, code, detail, extra, obs = self._verify_device_for_grant(
                    device_uuid=dev, job_row=dummy_job, min_free=self.min_free_memory_bytes,
                    now=now_f, old_lease=None, extra_units=extra_units, cache=local_cache)
                if ok and extra.get("reclaimed_units"):
                    with self.store._tx() as db:
                        for uinfo in extra["reclaimed_units"]:
                            self._insert_event(db, "STALE_UNIT_RECLAIMED", now=now_f, device_uuid=dev,
                                               detail={**uinfo, "source": "orphan_unit_sweep"})
                    orphan_cleaned.extend(extra["reclaimed_units"])
                    self._wake_idle()

        return {
            "checked": len(active_rows), "reclaimed": reclaimed, "results": results,
            "orphan_units_reclaimed": orphan_cleaned, "server_time": now_f,
            **self._time_info(now_f),
        }


class _RaceRetry(Exception):
    """Internal optimistic concurrency retry signal (never escapes manager methods)."""
