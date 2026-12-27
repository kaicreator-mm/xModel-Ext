"""R6 07A environment registration and isolated capability probing.

Contract: EnvironmentRef -> CapabilitySnapshot (L3 07A, L2 project-scoped refs).

Boundaries:
- EnvironmentRef carries project_id, kind='environment', id, revision, digest.
- EnvironmentSpec stores local settings or an SSH config reference (host alias /
  hostname, user, port, identity *file path*, config file path) -- never raw keys,
  passwords or passphrases. Unknown fields and secret-looking values are rejected.
- CPU/GPU/storage/cache/driver/framework probing runs in a short-lived child
  interpreter fed over stdin ([python, -I, -]) locally or over SSH
  ([ssh, -T, -o BatchMode=yes, ..., target, "<remote_python> -I -"]) with
  shell=False and controlled argv everywhere. The API process never imports torch
  and never holds a CUDA context; children exit and close all handles on return.
- Empty environment, unreachable/timeout probe, no CUDA and stale snapshots all
  evaluate to status='UNKNOWN' and state='HOLD' (runnable=False,
  training_authorized=False). Observation never authorizes execution; 07B leases
  and admission re-verify live resources and device UUIDs separately.
"""
from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from math import isfinite
import os
import re
import subprocess
import sys
import threading
import time

from ..contracts import canonical, digest, loads, require
from ..contracts.legacy import ContractError
from .df13_cuda import (
    NATIVE_DEPENDENCIES,
    _release_tuple,
    _version_at_least,
    nvidia_smi_query_argv,
    parse_nvidia_smi_csv,
    parse_nvidia_smi_header,
)
from .state import StateConflict

DEFAULT_TTL_SECONDS = 60.0
DEFAULT_PROBE_TIMEOUT_SECONDS = 30.0
SSH_CONNECT_TIMEOUT_SECONDS = 10
CLOCK_SKEW_TOLERANCE_SECONDS = 5.0
MAX_PROBE_OUTPUT_BYTES = 4 * 1024 * 1024
CAPABILITY_DOMAINS = ("cpu", "gpu", "storage", "cache", "driver", "framework")
SNAPSHOT_SCOPE = "ENVIRONMENT_CAPABILITY_SNAPSHOT"

_ENV_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_TOOL_REF_RE = re.compile(r"[A-Za-z0-9_./\\:-]+\Z")
_LOCAL_PYTHON_RE = re.compile(r"[A-Za-z0-9_./\\:+][A-Za-z0-9_ ./\\:+-]{0,4094}\Z")
_HOST_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HOSTNAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}\Z")
_USER_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}\Z")
_PROXY_JUMP_RE = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9._-]{0,63}@)?[A-Za-z0-9][A-Za-z0-9.-]{0,252}(?::[0-9]{1,5})?\Z")
_REMOTE_PYTHON_RE = re.compile(r"[A-Za-z0-9_./][A-Za-z0-9_./+-]{0,255}\Z")
_ITEM_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}\Z")

_SECRET_KEY_NAMES = frozenset({
    "password", "passwd", "passphrase", "privatekey", "privatekeytext", "keymaterial",
    "secret", "secretkey", "token", "accesstoken", "apikey", "credential", "credentials", "sshpass",
})
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_SECRET_ASSIGN_RE = re.compile(r"(?i)\b(?:password|passwd|passphrase|sshpass)\s*[:=]\s*\S+")


def _dedupe(items):
    return tuple(dict.fromkeys(items))


def _finite_number(value, label):
    require(type(value) in (int, float) and not isinstance(value, bool) and isfinite(float(value)),
            label + " must be a finite number")
    return float(value)


def _project_id(value):
    require(isinstance(value, str) and _PROJECT_ID_RE.fullmatch(value) is not None, "invalid project_id")
    return value


def _env_id(value):
    require(isinstance(value, str) and _ENV_ID_RE.fullmatch(value) is not None, "invalid environment id")
    return value


def _tool_reference(value, label):
    require(isinstance(value, str) and _TOOL_REF_RE.fullmatch(value) is not None and not value.startswith("-"),
            "invalid " + label + " reference")
    return value


def _local_python_reference(value):
    # Local python executable is argv[0] of a list-form subprocess with shell=False:
    # allow interior spaces (e.g. 'C:/Program Files/...') but reject leading '-' and
    # all shell/quotes/control metacharacters.
    require(isinstance(value, str) and _LOCAL_PYTHON_RE.fullmatch(value) is not None and " -" not in value,
            "invalid local python executable reference")
    return value


def _absolute_reference_path(value, label):
    require(isinstance(value, str) and 0 < len(value) <= 4096, label + " path required")
    require("\x00" not in value and "\r" not in value and "\n" not in value and not value.startswith("-"),
            label + " path contains forbidden characters")
    is_absolute = (value.startswith("/") or value.startswith("\\\\")
                   or re.match(r"^[A-Za-z]:[\\/]", value) is not None)
    require(is_absolute, label + " path must be an absolute path reference")
    segments = [seg for seg in re.split(r"[\\/]+", value) if seg]
    require(".." not in segments, label + " path must not contain parent traversal")
    return value


def _assert_no_secret_material(value):
    """Reject inline private keys, passwords and secret-valued fields recursively."""
    if isinstance(value, dict):
        for key, item in value.items():
            norm = re.sub(r"[_\-\s]", "", str(key)).lower()
            require(norm not in _SECRET_KEY_NAMES, "raw secret field is not allowed: " + str(key))
            _assert_no_secret_material(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_secret_material(item)
    elif isinstance(value, str):
        require(_PRIVATE_KEY_RE.search(value) is None, "inline private key material is not allowed")
        require(_SECRET_ASSIGN_RE.search(value) is None, "inline password/passphrase material is not allowed")


@dataclass(frozen=True, slots=True)
class EnvironmentRef:
    """Project-scoped immutable reference to an environment revision (L2 identity)."""
    project_id: str
    kind: str
    id: str
    revision: int
    digest: str

    def __post_init__(self):
        _project_id(self.project_id)
        require(self.kind == "environment", "environment ref kind must be 'environment'")
        _env_id(self.id)
        require(type(self.revision) is int and self.revision >= 1, "environment ref revision must be >= 1")
        require(isinstance(self.digest, str) and _SHA256_RE.fullmatch(self.digest) is not None,
                "environment ref digest must be sha256 hex")

    def to_dict(self):
        return {"project_id": self.project_id, "kind": self.kind, "id": self.id,
                "revision": self.revision, "digest": self.digest}

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, EnvironmentRef):
            return value
        if not isinstance(value, dict) and all(hasattr(value, k) for k in ("project_id", "kind", "id", "revision", "digest")):
            value = {k: getattr(value, k) for k in ("project_id", "kind", "id", "revision", "digest")}
        require(type(value) is dict, "environment ref mapping required")
        required = {"project_id", "kind", "id", "revision", "digest"}
        require(required <= set(value), "environment ref requires project_id, kind, id, revision, digest")
        return cls(value["project_id"], value["kind"], value["id"], value["revision"], value["digest"])


@dataclass(frozen=True, slots=True)
class SshConfigRef:
    """SSH connection reference: config alias or hostname plus path references only.

    No password, passphrase or inline private key field exists by design; BatchMode=yes
    and StrictHostKeyChecking=yes are mandatory so probes never prompt or hang on auth.
    """
    host_alias: str | None = None
    hostname: str | None = None
    user: str | None = None
    port: int | None = None
    identity_file: str | None = None
    config_file: str | None = None
    proxy_jump: str | None = None
    remote_python: str = "python3"

    def __post_init__(self):
        require((self.host_alias is not None) != (self.hostname is not None),
                "exactly one of host_alias or hostname is required")
        if self.host_alias is not None:
            require(isinstance(self.host_alias, str) and _HOST_ALIAS_RE.fullmatch(self.host_alias) is not None,
                    "invalid ssh host_alias")
        if self.hostname is not None:
            require(isinstance(self.hostname, str) and _HOSTNAME_RE.fullmatch(self.hostname) is not None
                    and ".." not in self.hostname and not self.hostname.endswith("."),
                    "invalid ssh hostname")
        if self.user is not None:
            require(isinstance(self.user, str) and _USER_RE.fullmatch(self.user) is not None, "invalid ssh user")
        if self.port is not None:
            require(type(self.port) is int and 1 <= self.port <= 65535, "invalid ssh port")
        for label, val in (("identity_file", self.identity_file), ("config_file", self.config_file)):
            if val is not None:
                _absolute_reference_path(val, label)
                require(_PRIVATE_KEY_RE.search(val) is None, label + " must be a path reference, not key content")
        if self.proxy_jump is not None:
            require(isinstance(self.proxy_jump, str) and _PROXY_JUMP_RE.fullmatch(self.proxy_jump) is not None,
                    "invalid ssh proxy_jump reference")
            if ":" in self.proxy_jump:
                p = int(self.proxy_jump.rsplit(":", 1)[1])
                require(1 <= p <= 65535, "invalid ssh proxy_jump port")
        require(isinstance(self.remote_python, str) and _REMOTE_PYTHON_RE.fullmatch(self.remote_python) is not None
                and not self.remote_python.startswith("-"), "invalid ssh remote_python")

    def destination(self):
        host = self.host_alias or self.hostname
        return (self.user + "@" + host) if self.user else host

    def to_ssh_argv(self, *, connect_timeout=SSH_CONNECT_TIMEOUT_SECONDS, ssh_binary="ssh"):
        require(type(connect_timeout) is int and 1 <= connect_timeout <= 120, "invalid ssh connect timeout")
        _tool_reference(ssh_binary, "ssh executable")
        argv = [
            ssh_binary, "-T",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", f"ConnectTimeout={connect_timeout}",
            "-o", "ForwardAgent=no",
            "-o", "ClearAllForwardings=yes",
            "-o", "PermitLocalCommand=no",
        ]
        if self.config_file is not None:
            argv.extend(["-F", self.config_file])
        if self.identity_file is not None:
            argv.extend(["-i", self.identity_file, "-o", "IdentitiesOnly=yes"])
        if self.port is not None:
            argv.extend(["-p", str(self.port)])
        if self.proxy_jump is not None:
            argv.extend(["-J", self.proxy_jump])
        # remote_python is strictly validated to contain zero shell metacharacters/spaces.
        argv.extend([self.destination(), self.remote_python + " -I -"])
        return argv

    def to_dict(self):
        return {
            "host_alias": self.host_alias, "hostname": self.hostname, "user": self.user,
            "port": self.port, "identity_file": self.identity_file, "config_file": self.config_file,
            "proxy_jump": self.proxy_jump, "remote_python": self.remote_python,
        }

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, SshConfigRef):
            return value
        require(type(value) is dict, "ssh config reference mapping required")
        _assert_no_secret_material(value)
        allowed = {"host_alias", "hostname", "user", "port", "identity_file", "config_file",
                   "proxy_jump", "remote_python"}
        require(set(value) <= allowed, "unsupported ssh reference fields (secret fields are not accepted)")
        return cls(**{k: value[k] for k in allowed if k in value})


@dataclass(frozen=True, slots=True)
class StorageLocation:
    role: str
    path: str

    def __post_init__(self):
        require(isinstance(self.role, str) and _ITEM_NAME_RE.fullmatch(self.role) is not None, "invalid storage role")
        _absolute_reference_path(self.path, "storage")

    def to_dict(self):
        return {"role": self.role, "path": self.path}


@dataclass(frozen=True, slots=True)
class CacheLocation:
    name: str
    path: str

    def __post_init__(self):
        require(isinstance(self.name, str) and _ITEM_NAME_RE.fullmatch(self.name) is not None, "invalid cache name")
        _absolute_reference_path(self.path, "cache")

    def to_dict(self):
        return {"name": self.name, "path": self.path}


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    """Registered environment configuration (local or SSH reference)."""
    project_id: str
    id: str
    name: str
    transport: str
    ssh: SshConfigRef | None = None
    python_executable: str | None = None
    storage_paths: tuple = ()
    cache_paths: tuple = ()

    def __post_init__(self):
        _project_id(self.project_id)
        _env_id(self.id)
        require(isinstance(self.name, str) and 0 < len(self.name.strip()) <= 80, "environment name required (<=80 chars)")
        require(self.transport in ("local", "ssh"), "environment transport must be 'local' or 'ssh'")
        if self.transport == "local":
            require(self.ssh is None, "local environment must not carry ssh config")
            if self.python_executable is not None:
                _local_python_reference(self.python_executable)
        else:
            require(isinstance(self.ssh, SshConfigRef), "ssh environment requires SshConfigRef")
            require(self.python_executable is None, "ssh environment uses ssh.remote_python, not python_executable")

        object.__setattr__(self, "storage_paths", tuple(
            s if isinstance(s, StorageLocation) else _storage_from_any(s) for s in self.storage_paths))
        object.__setattr__(self, "cache_paths", tuple(
            c if isinstance(c, CacheLocation) else _cache_from_any(c) for c in self.cache_paths))
        require(len({s.role for s in self.storage_paths}) == len(self.storage_paths), "duplicate storage role")
        require(len({c.name for c in self.cache_paths}) == len(self.cache_paths), "duplicate cache name")

    @classmethod
    def local(cls, project_id, id, name=None, *, python_executable=None, storage_paths=(), cache_paths=()):
        return cls(project_id=project_id, id=id, name=name if name is not None else id,
                   transport="local", python_executable=python_executable,
                   storage_paths=tuple(storage_paths), cache_paths=tuple(cache_paths))

    @classmethod
    def for_ssh(cls, project_id, id, name=None, ssh=None, *, storage_paths=(), cache_paths=()):
        ssh_ref = ssh if isinstance(ssh, SshConfigRef) else SshConfigRef.from_dict(ssh) if isinstance(ssh, dict) else None
        return cls(project_id=project_id, id=id, name=name if name is not None else id,
                   transport="ssh", ssh=ssh_ref,
                   storage_paths=tuple(storage_paths), cache_paths=tuple(cache_paths))

    def to_dict(self):
        return {
            "project_id": self.project_id, "id": self.id, "name": self.name, "transport": self.transport,
            "ssh": self.ssh.to_dict() if self.ssh is not None else None,
            "python_executable": self.python_executable,
            "storage_paths": [s.to_dict() for s in self.storage_paths],
            "cache_paths": [c.to_dict() for c in self.cache_paths],
        }

    @classmethod
    def from_dict(cls, value):
        return _spec_from_dict(cls, value)


# Path/role coercion helpers for EnvironmentSpec frozen tuples.
def _storage_from_any(value):
    if isinstance(value, StorageLocation):
        return value
    if isinstance(value, dict) and set(value) == {"role", "path"}:
        return StorageLocation(value["role"], value["path"])
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return StorageLocation(value[0], value[1])
    raise ContractError("invalid storage location")


def _cache_from_any(value):
    if isinstance(value, CacheLocation):
        return value
    if isinstance(value, dict) and set(value) == {"name", "path"}:
        return CacheLocation(value["name"], value["path"])
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return CacheLocation(value[0], value[1])
    raise ContractError("invalid cache location")


def _spec_from_dict(cls, value):
    if isinstance(value, EnvironmentSpec):
        return value
    require(type(value) is dict, "environment spec mapping required")
    _assert_no_secret_material(value)
    allowed = {"project_id", "id", "name", "transport", "ssh", "python_executable", "storage_paths", "cache_paths"}
    require(set(value) <= allowed, "unsupported environment spec fields (bare secrets are forbidden)")
    require({"project_id", "id", "transport"} <= set(value), "missing required environment spec fields")
    require(type(value.get("storage_paths", [])) is list and type(value.get("cache_paths", [])) is list,
            "storage_paths and cache_paths must be lists")
    ssh_value = value.get("ssh")
    ssh = SshConfigRef.from_dict(ssh_value) if ssh_value is not None else None
    storage = tuple(_storage_from_any(s) for s in (value.get("storage_paths") or ()))
    cache = tuple(_cache_from_any(c) for c in (value.get("cache_paths") or ()))
    return cls(project_id=value["project_id"], id=value["id"], name=value.get("name", value["id"]),
               transport=value["transport"], ssh=ssh, python_executable=value.get("python_executable"),
               storage_paths=storage, cache_paths=cache)


@dataclass(frozen=True, slots=True)
class EnvironmentRecord:
    ref: EnvironmentRef
    spec: EnvironmentSpec
    created_at: float

    def __post_init__(self):
        require(isinstance(self.ref, EnvironmentRef) and isinstance(self.spec, EnvironmentSpec),
                "typed environment ref and spec required")
        require(self.ref.project_id == self.spec.project_id and self.ref.id == self.spec.id,
                "environment record ref/spec identity mismatch")
        _finite_number(self.created_at, "created_at")

    def to_dict(self):
        return {
            "project_id": self.ref.project_id, "kind": "environment", "id": self.ref.id,
            "revision": self.ref.revision, "digest": self.ref.digest, "ref": self.ref.to_dict(),
            "name": self.spec.name, "transport": self.spec.transport,
            "connection": self.spec.to_dict(), "created_at": self.created_at,
        }

    def __getitem__(self, key):
        return self.to_dict()[key]


_SECTION_FIELDS = ("cpu", "gpu", "storage", "cache", "driver", "framework")


@dataclass(frozen=True, slots=True)
class CapabilitySnapshot:
    """Observed environment capability with sampling time, staleness and HOLD semantics."""
    project_id: str | None
    environment_id: str | None
    transport: str | None
    state: str
    status: str
    capability_level: str
    cuda_available: bool | None
    sampled_at: float | None
    ttl_seconds: float
    stale: bool
    age_seconds: float | None
    scope: str = SNAPSHOT_SCOPE
    ref: dict | None = None
    cpu: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    gpu: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    storage: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    cache: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    driver: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    framework: dict = field(default_factory=lambda: {"state": "UNKNOWN"})
    unverified: tuple = ()
    reasons: tuple = ()
    observed: dict = field(default_factory=dict)
    exit: dict | None = None
    capability_contract: dict | None = None
    capability_digest: str | None = None
    runnable: bool = False
    training_authorized: bool = False

    def __post_init__(self):
        require(self.scope == SNAPSHOT_SCOPE, "invalid capability snapshot scope")
        require(self.state in ("READY", "HOLD"), "invalid snapshot state")
        require(self.status in ("OBSERVED", "UNKNOWN"), "invalid snapshot status")
        require(self.capability_level in ("GPU_CUDA", "UNKNOWN"), "invalid snapshot capability_level")
        require(self.cuda_available is None or type(self.cuda_available) is bool, "cuda_available must be bool or None")
        require(type(self.stale) is bool, "stale must be bool")
        require(type(self.runnable) is bool and self.runnable is False, "observation never sets runnable=True")
        require(type(self.training_authorized) is bool and self.training_authorized is False,
                "observation never sets training_authorized=True")
        require(isfinite(_finite_number(self.ttl_seconds, "ttl_seconds")) and self.ttl_seconds > 0, "ttl_seconds must be > 0")
        if self.sampled_at is not None:
            _finite_number(self.sampled_at, "sampled_at")
        if self.age_seconds is not None:
            _finite_number(self.age_seconds, "age_seconds")
        if self.ref is not None:
            ref = EnvironmentRef.from_dict(self.ref)
            if self.project_id is not None:
                require(self.project_id == ref.project_id, "snapshot project_id/ref mismatch")
            if self.environment_id is not None:
                require(self.environment_id == ref.id, "snapshot environment_id/ref mismatch")
            object.__setattr__(self, "ref", ref.to_dict())

        if self.state == "READY":
            require(self.status == "OBSERVED" and self.stale is False and self.cuda_available is True
                    and self.sampled_at is not None and self.capability_level == "GPU_CUDA",
                    "READY snapshot requires fresh observed CUDA availability")
        if self.stale or self.status == "UNKNOWN":
            require(self.state == "HOLD", "stale or UNKNOWN snapshot must be HOLD")
        if self.capability_level == "GPU_CUDA":
            require(self.state == "READY" and self.cuda_available is True and not self.stale,
                    "GPU_CUDA capability_level requires non-stale READY state")
        if self.state != "READY":
            require(self.capability_digest is None and self.capability_contract is None,
                    "HOLD/UNKNOWN snapshots must not expose an executable capability contract")
        if self.capability_digest is not None:
            require(isinstance(self.capability_digest, str) and _SHA256_RE.fullmatch(self.capability_digest) is not None,
                    "invalid capability_digest")

        object.__setattr__(self, "unverified", tuple(u for u in self.unverified if isinstance(u, str) and u))
        object.__setattr__(self, "reasons", tuple(r for r in self.reasons if isinstance(r, str) and r))
        for name in _SECTION_FIELDS:
            value = getattr(self, name)
            object.__setattr__(self, name, dict(value) if isinstance(value, dict) else {"state": "UNKNOWN"})
        object.__setattr__(self, "observed", dict(self.observed) if isinstance(self.observed, dict) else {})
        if self.exit is not None:
            object.__setattr__(self, "exit", dict(self.exit))

    def to_dict(self):
        body = {
            "scope": self.scope, "ref": self.ref, "project_id": self.project_id,
            "environment_id": self.environment_id, "transport": self.transport,
            "state": self.state, "status": self.status, "capability_level": self.capability_level,
            "cuda_available": self.cuda_available, "sampled_at": self.sampled_at,
            "ttl_seconds": self.ttl_seconds, "stale": self.stale, "age_seconds": self.age_seconds,
            "unverified": list(self.unverified), "reasons": list(self.reasons),
            "observed": self.observed, "exit": self.exit,
            "capability_contract": self.capability_contract, "capability_digest": self.capability_digest,
            "runnable": self.runnable, "training_authorized": self.training_authorized,
        }
        for name in _SECTION_FIELDS:
            body[name] = getattr(self, name)
        return loads(canonical(body).decode("utf-8"))

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    def is_stale(self, now=None):
        return evaluate_capability_snapshot(self, now=now).stale

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, CapabilitySnapshot):
            return value
        require(type(value) is dict, "capability snapshot mapping required")
        required = {"project_id", "environment_id", "transport", "state", "status", "capability_level",
                    "cuda_available", "sampled_at", "ttl_seconds", "stale", "age_seconds"}
        allowed = required | {
            "scope", "ref", *_SECTION_FIELDS, "unverified", "reasons", "observed", "exit",
            "capability_contract", "capability_digest", "runnable", "training_authorized",
        }
        require(set(value) <= allowed and required <= set(value), "missing or unsupported capability snapshot fields")
        return cls(**{k: value[k] for k in allowed if k in value})


def _copy_snapshot(snapshot, **changes):
    data = snapshot.to_dict()
    data.update(changes)
    return CapabilitySnapshot.from_dict(data)


def _unknown_snapshot(*, reason, project_id=None, environment_id=None, transport=None, ref=None,
                      ttl_seconds=DEFAULT_TTL_SECONDS, extra_reasons=(), exit_info=None, now=None):
    ttl = _finite_number(ttl_seconds, "ttl_seconds")
    require(ttl > 0, "ttl_seconds must be > 0")
    current_now = time.time() if now is None else _finite_number(now, "now")
    reasons = _dedupe((reason,) + tuple(extra_reasons))
    sections = {name: {"state": "UNKNOWN"} for name in _SECTION_FIELDS}
    return CapabilitySnapshot(
        project_id=project_id, environment_id=environment_id, transport=transport,
        state="HOLD", status="UNKNOWN", capability_level="UNKNOWN",
        cuda_available=None, sampled_at=None, ttl_seconds=ttl, stale=True, age_seconds=None,
        ref=ref.to_dict() if isinstance(ref, EnvironmentRef) else ref,
        unverified=CAPABILITY_DOMAINS, reasons=reasons, observed={}, exit=exit_info,
        capability_contract=None, capability_digest=None,
        **sections,
    )


def evaluate_capability_snapshot(snapshot, *, now=None, ttl_seconds=None):
    """Evaluate freshness at `now` and return UNKNOWN/HOLD if stale or unprobed.

    Never mutates the stored snapshot: `observed`, `sampled_at` and `exit` audit
    evidence are preserved so callers can still inspect the last raw reading.
    """
    ttl = float(ttl_seconds) if ttl_seconds is not None else DEFAULT_TTL_SECONDS
    current_now = time.time() if now is None else _finite_number(now, "now")
    if snapshot is None:
        return _unknown_snapshot(reason="EMPTY_ENVIRONMENT", ttl_seconds=ttl, now=current_now)
    snap = CapabilitySnapshot.from_dict(snapshot)
    if ttl_seconds is None:
        ttl = snap.ttl_seconds
    _finite_number(ttl, "ttl_seconds")
    require(ttl > 0, "ttl_seconds must be > 0")

    if snap.sampled_at is None:
        reasons = snap.reasons or ("ENVIRONMENT_NOT_PROBED",)
        return _unknown_snapshot(
            reason=reasons[0], extra_reasons=reasons[1:], project_id=snap.project_id,
            environment_id=snap.environment_id, transport=snap.transport, ref=snap.ref,
            ttl_seconds=ttl, exit_info=snap.exit, now=current_now)

    age = current_now - snap.sampled_at
    stale = age > ttl or age < -CLOCK_SKEW_TOLERANCE_SECONDS
    if stale:
        return _stale_from_existing(snap, age, ttl)
    return _copy_snapshot(snap, stale=False, age_seconds=age, ttl_seconds=ttl)


def _stale_from_existing(snap, age, ttl):
    reasons = _dedupe(tuple(snap.reasons) + ("SNAPSHOT_STALE",))
    return CapabilitySnapshot(
        project_id=snap.project_id, environment_id=snap.environment_id, transport=snap.transport,
        state="HOLD", status="UNKNOWN", capability_level="UNKNOWN", cuda_available=None,
        sampled_at=snap.sampled_at, ttl_seconds=ttl, stale=True, age_seconds=age, ref=snap.ref,
        cpu={"state": "UNKNOWN"}, gpu={"state": "UNKNOWN"}, storage={"state": "UNKNOWN"},
        cache={"state": "UNKNOWN"}, driver={"state": "UNKNOWN"}, framework={"state": "UNKNOWN"},
        unverified=CAPABILITY_DOMAINS, reasons=reasons, observed=snap.observed, exit=snap.exit,
        capability_contract=None, capability_digest=None)


def snapshot_is_stale(snapshot, now=None, ttl_seconds=None):
    """Bool staleness check for a CapabilitySnapshot or its dict form."""
    return evaluate_capability_snapshot(snapshot, now=now, ttl_seconds=ttl_seconds).stale


def capability_contract(snapshot, *, now=None):
    """Stable capability contract (excludes time, free memory/disk and display names).

    Returns None unless the evaluated snapshot is non-stale READY.
    """
    if snapshot is None:
        return None
    snap = CapabilitySnapshot.from_dict(snapshot)
    if now is not None:
        snap = evaluate_capability_snapshot(snap, now=now)
    if snap.state != "READY" or snap.stale or snap.capability_digest is None:
        return None
    return dict(snap.capability_contract)


def require_fresh_capability(snapshot, *, now=None, ttl_seconds=None):
    """Gate for plan compilation / lease admission: raises StateConflict on HOLD/stale.

    Still returns an observation contract, never training authorization.
    """
    evaluated = evaluate_capability_snapshot(snapshot, now=now, ttl_seconds=ttl_seconds)
    if evaluated.state != "READY":
        raise StateConflict("environment capability HOLD: " + "|".join(evaluated.reasons))
    return {"ref": evaluated.ref, "capability_contract": evaluated.capability_contract,
            "capability_digest": evaluated.capability_digest, "sampled_at": evaluated.sampled_at,
            "ttl_seconds": evaluated.ttl_seconds, "training_authorized": False}


# ---------------------------------------------------------------------------
# Short child probe script: pure stdlib on the target host plus optional torch
# import inside the child only. Never imports xmodel_ext (works on bare remote SSH
# hosts). Functions below are embedded by source into build_environment_probe_script.
# ---------------------------------------------------------------------------

def _child_cpu():
    import os, platform, re
    logical = os.cpu_count()
    physical, model, cache_size = None, None, None
    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            pairs = set()
            phys_id, core_id = None, None
            for line in text.splitlines():
                if ":" not in line:
                    if phys_id is not None and core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id, core_id = None, None
                    continue
                key, val = line.split(":", 1)
                key, val = key.strip().lower(), val.strip()
                if key == "physical id":
                    phys_id = val
                elif key == "core id":
                    core_id = val
                elif key in ("model name", "hardware") and model is None:
                    model = val
                elif key == "cache size" and cache_size is None:
                    cache_size = val
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                physical = len(pairs)
        except OSError:
            pass
    model = model or (platform.processor() or None)
    affinity = None
    try:
        if hasattr(os, "sched_getaffinity"):
            affinity = len(os.sched_getaffinity(0))
    except Exception:
        affinity = None

    ram_total, ram_available = None, None
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    m = re.match(r"^(MemTotal|MemAvailable):\s+(\d+)\s+kB", line)
                    if m:
                        if m.group(1) == "MemTotal":
                            ram_total = int(m.group(2)) * 1024
                        else:
                            ram_available = int(m.group(2)) * 1024
        except OSError:
            pass
    if ram_total is None and hasattr(os, "sysconf"):
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            phys = os.sysconf("SC_PHYS_PAGES")
            avail = os.sysconf("SC_AVPHYS_PAGES")
            ram_total = int(page * phys) if page and phys else None
            ram_available = int(page * avail) if page and avail else ram_available
        except Exception:
            pass
    if ram_total is None and os.name == "nt":
        try:
            import ctypes
            class _MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram_total = int(st.ullTotalPhys)
                ram_available = int(st.ullAvailPhys)
        except Exception:
            pass
    return {"ok": logical is not None, "logical_cores": logical, "physical_cores": physical,
            "model": model, "machine": platform.machine() or None, "affinity_cores": affinity,
            "ram_total_bytes": ram_total, "ram_available_bytes": ram_available, "cache_size": cache_size}


def _child_storage(paths):
    import os, shutil
    items = list(paths) if paths else [{"role": "workspace", "path": os.getcwd()}]
    out = []
    for entry in items:
        role = str(entry.get("role", "workspace"))
        path = entry.get("path")
        row = {"role": role, "path": path, "exists": False, "is_dir": False, "writable": None,
               "total_bytes": None, "free_bytes": None, "used_bytes": None, "state": "UNKNOWN"}
        if isinstance(path, str) and path:
            try:
                row["exists"] = bool(os.path.exists(path))
                row["is_dir"] = bool(os.path.isdir(path))
                row["writable"] = bool(os.access(path, os.W_OK)) if row["exists"] else None
                usage = shutil.disk_usage(path) if row["exists"] else None
                if usage is not None:
                    row["total_bytes"] = int(usage.total)
                    row["free_bytes"] = int(usage.free)
                    row["used_bytes"] = int(usage.used)
                    row["state"] = "OBSERVED"
            except OSError:
                row["state"] = "UNKNOWN"
        out.append(row)
    return {"ok": all(r["state"] == "OBSERVED" for r in out), "items": out}


def _child_cache(paths):
    import os, shutil, time
    items = list(paths) if paths else [{"name": "hf_cache", "path": os.path.join(os.path.expanduser("~"), ".cache", "huggingface")}]
    out = []
    for entry in items:
        name = str(entry.get("name", "cache"))
        path = entry.get("path")
        row = {"name": name, "path": path, "exists": False, "writable": None, "free_bytes": None,
               "size_bytes": None, "size_complete": False, "entries_scanned": 0, "state": "UNKNOWN"}
        if isinstance(path, str) and path:
            try:
                row["exists"] = bool(os.path.isdir(path))
                row["writable"] = bool(os.access(path, os.W_OK)) if os.path.exists(path) else None
                probe_dir = path
                while not os.path.exists(probe_dir):
                    parent = os.path.dirname(probe_dir.rstrip("\\/"))
                    if not parent or parent == probe_dir:
                        probe_dir = None
                        break
                    probe_dir = parent
                if probe_dir:
                    row["free_bytes"] = int(shutil.disk_usage(probe_dir).free)
                row["size_bytes"] = 0 if row["exists"] else None
                row["size_complete"] = bool(row["exists"])
                row["state"] = "OBSERVED"
                if row["exists"]:
                    deadline = time.monotonic() + 0.3
                    stack = [path]
                    total = 0
                    scanned = 0
                    complete = True
                    while stack and complete:
                        current = stack.pop()
                        try:
                            with os.scandir(current) as it:
                                for child in it:
                                    if scanned >= 2000 or time.monotonic() > deadline:
                                        complete = False
                                        break
                                    scanned += 1
                                    try:
                                        if child.is_symlink():
                                            continue
                                        if child.is_dir(follow_symlinks=False):
                                            stack.append(child.path)
                                        elif child.is_file(follow_symlinks=False):
                                            total += int(child.stat(follow_symlinks=False).st_size)
                                    except OSError:
                                        continue
                        except OSError:
                            continue
                    row["size_bytes"] = total
                    row["entries_scanned"] = scanned
                    row["size_complete"] = complete
            except OSError:
                row["state"] = "UNKNOWN"
        out.append(row)
    return {"ok": all(r["state"] == "OBSERVED" for r in out), "items": out}


def _child_driver(header_argv):
    import platform, subprocess
    smi_available = False
    parsed = {"driver_version": None, "cuda_version": None}
    try:
        proc = subprocess.run(list(header_argv), shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=8)
        if proc.returncode == 0:
            smi_available = True
            parsed = parse_nvidia_smi_header(proc.stdout.decode("utf-8", errors="replace"))
    except Exception:
        smi_available = False
    return {"ok": smi_available, "nvidia_smi_available": smi_available,
            "nvidia_driver_version": parsed.get("driver_version"), "cuda_driver_version": parsed.get("cuda_version"),
            "os_system": platform.system() or None, "os_release": platform.release() or None}


def _child_gpu(query_cap_argv, query_plain_argv, driver, probe_torch=True):
    import importlib, subprocess
    smi_query_ok = False
    smi_rows = []
    try:
        proc = subprocess.run(list(query_cap_argv), shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=8)
        if proc.returncode != 0:
            proc = subprocess.run(list(query_plain_argv), shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=8)
        if proc.returncode == 0:
            smi_query_ok = True
            smi_rows = parse_nvidia_smi_csv(proc.stdout.decode("utf-8", errors="replace"))
    except Exception:
        smi_query_ok = False
    nvidia_smi_available = bool(driver.get("nvidia_smi_available") or smi_query_ok)
    driver_version = driver.get("nvidia_driver_version")

    torch_installed = False
    torch_version, torch_cuda_version = None, None
    torch_cuda_available = False
    torch_devices = []
    torch_error = None
    if probe_torch:
        try:
            torch_mod = importlib.import_module("torch")
            torch_installed = True
            torch_version = getattr(torch_mod, "__version__", None)
            torch_cuda_version = getattr(getattr(torch_mod, "version", None), "cuda", None)
            torch_cuda_available = bool(torch_mod.cuda.is_available())
            if torch_cuda_available:
                count = int(torch_mod.cuda.device_count())
                for i in range(count):
                    props = torch_mod.cuda.get_device_properties(i)
                    free_b = None
                    try:
                        free_b = int(torch_mod.cuda.mem_get_info(i)[0])
                    except Exception:
                        free_b = None
                    torch_devices.append({"index": i, "name": getattr(props, "name", None),
                                          "capability": [int(props.major), int(props.minor)],
                                          "total_memory_bytes": int(props.total_memory),
                                          "torch_free_memory_bytes": free_b})
        except Exception as exc:
            torch_error = type(exc).__name__
            torch_cuda_available = False

    merged = {}
    for row in smi_rows:
        cap = row["capability"]
        merged[row["index"]] = {
            "index": row["index"], "uuid": row["uuid"], "name": row["name"],
            "capability": cap, "compute_capability": row["compute_capability"] or (f"{cap[0]}.{cap[1]}" if cap else None),
            "driver_version": row["driver_version"] or driver_version,
            "total_memory_bytes": row["total_memory_bytes"], "free_memory_bytes": row["free_memory_bytes"],
            "torch_free_memory_bytes": None,
        }
    for row in torch_devices:
        entry = merged.get(row["index"])
        cap = row["capability"]
        if entry is None:
            entry = {"index": row["index"], "uuid": None, "name": row["name"], "capability": cap,
                     "compute_capability": f"{cap[0]}.{cap[1]}" if cap else None,
                     "driver_version": driver_version, "total_memory_bytes": row["total_memory_bytes"],
                     "free_memory_bytes": row["torch_free_memory_bytes"], "torch_free_memory_bytes": row["torch_free_memory_bytes"]}
            merged[row["index"]] = entry
        else:
            entry["capability"] = cap
            entry["compute_capability"] = f"{cap[0]}.{cap[1]}" if cap else entry["compute_capability"]
            entry["torch_free_memory_bytes"] = row["torch_free_memory_bytes"]
            if entry["name"] is None:
                entry["name"] = row["name"]
            if entry["total_memory_bytes"] is None:
                entry["total_memory_bytes"] = row["total_memory_bytes"]
            if entry["free_memory_bytes"] is None:
                entry["free_memory_bytes"] = row["torch_free_memory_bytes"]
    devices = [merged[k] for k in sorted(merged)]
    nvidia_smi_available = bool(nvidia_smi_available)
    return {"ok": bool(nvidia_smi_available or torch_installed), "nvidia_smi_available": nvidia_smi_available,
            "torch_installed": torch_installed, "torch_version": torch_version,
            "torch_cuda_version": torch_cuda_version, "torch_cuda_available": bool(torch_cuda_available),
            "cuda_available": bool(torch_cuda_available), "device_count": len(devices),
            "devices": devices, "torch_error": torch_error}


def _child_framework(dependencies):
    import importlib.metadata, importlib.util, platform, sys
    packages = {}
    missing = []
    all_ok = True
    for name in sorted(dependencies):
        spec = dependencies[name] or {}
        minimum = spec.get("minimum_version")
        required = bool(spec.get("required", True))
        reasons = []
        version_text = None
        try:
            version_text = importlib.metadata.version(name)
        except Exception:
            version_text = None
        try:
            importable = importlib.util.find_spec(name) is not None
        except Exception:
            importable = False
        installed = version_text is not None and importable
        version_ok = None
        if installed and minimum is not None:
            version_ok = _version_at_least(version_text, minimum)
            if version_ok is False:
                reasons.append("NATIVE_DEPENDENCY_VERSION_TOO_OLD")
            elif version_ok is None:
                reasons.append("NATIVE_DEPENDENCY_VERSION_UNPARSEABLE")
        if not installed:
            reasons.append("NATIVE_DEPENDENCY_MISSING" if required else "OPTIONAL_DEPENDENCY_NOT_INSTALLED")
        ok = bool(installed and importable and version_ok is not False) if minimum is not None else bool(installed and importable)
        if minimum is not None and version_ok is None:
            ok = False
        state = "PASS" if ok else ("HOLD" if required else "OPTIONAL_UNAVAILABLE")
        if required and not installed:
            missing.append(name)
        if required and not ok:
            all_ok = False
        packages[name] = {
            "package": name, "required": required, "installed": bool(installed), "importable": bool(importable),
            "version": version_text, "minimum_version": minimum, "version_ok": version_ok,
            "state": state, "ok": ok, "reasons": reasons,
        }
    return {"ok": True, "python_version": platform.python_version(), "implementation": platform.python_implementation(),
            "executable": sys.executable, "packages": packages, "all_required_ok": bool(all_ok),
            "required_missing": sorted(missing)}


def _child_collect(config):
    cpu = _child_cpu()
    storage = _child_storage(config.get("storage_paths") or [])
    cache = _child_cache(config.get("cache_paths") or [])
    driver = _child_driver(config["nvidia_smi_header_argv"])
    gpu = _child_gpu(config["nvidia_smi_query_cap_argv"], config["nvidia_smi_query_plain_argv"], driver,
                     bool(config.get("probe_torch", True)))
    framework = _child_framework(config.get("dependencies") or {})
    return {"cpu": cpu, "gpu": gpu, "storage": storage, "cache": cache, "driver": driver, "framework": framework}


def build_environment_probe_script(config):
    """Build the self-contained child Python source string (executed with `-I -`)."""
    require(isinstance(config, dict), "probe config dict required")
    encoded_config = json.dumps(config, ensure_ascii=False, sort_keys=True, allow_nan=False)
    parts = [
        "import csv, io, json, os, platform, re, shutil, subprocess, sys, time\n",
        "import importlib, importlib.metadata, importlib.util\n\n",
        inspect.getsource(nvidia_smi_query_argv), "\n",
        inspect.getsource(parse_nvidia_smi_csv), "\n",
        inspect.getsource(parse_nvidia_smi_header), "\n",
        inspect.getsource(_release_tuple), "\n",
        inspect.getsource(_version_at_least), "\n",
        inspect.getsource(_child_cpu), "\n",
        inspect.getsource(_child_storage), "\n",
        inspect.getsource(_child_cache), "\n",
        inspect.getsource(_child_driver), "\n",
        inspect.getsource(_child_gpu), "\n",
        inspect.getsource(_child_framework), "\n",
        inspect.getsource(_child_collect), "\n",
        "_CONFIG = json.loads(" + repr(encoded_config) + ")\n",
        "_RESULT = _child_collect(_CONFIG)\n",
        "sys.stdout.write(json.dumps(_RESULT, ensure_ascii=False, allow_nan=False))\n",
    ]
    return "".join(parts)


# ---------------------------------------------------------------------------
# Controlled local / SSH argv builders and short subprocess runner.
# ---------------------------------------------------------------------------

def _clean_child_env():
    """Minimal allowlisted environment (never forwards API tokens or PYTHONPATH)."""
    keep = ("PATH", "Path", "SystemRoot", "SYSTEMROOT", "windir", "TEMP", "TMP",
            "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "SSH_AUTH_SOCK", "LANG")
    env = {}
    seen = set()
    for key in keep:
        canonical_key = key.upper()
        if canonical_key in seen:
            continue
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
            seen.add(canonical_key)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def default_probe_runner(argv, *, input=None, timeout=DEFAULT_PROBE_TIMEOUT_SECONDS):
    """Default short-subprocess runner: list argv, shell=False, timeout, clean env."""
    require(isinstance(argv, list) and len(argv) > 0 and all(isinstance(x, str) and x for x in argv),
            "subprocess argv must be a non-empty string list")
    timeout_value = _finite_number(timeout, "probe timeout")
    require(timeout_value > 0, "probe timeout must be > 0")
    return subprocess.run(list(argv), input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout_value, shell=False, check=False, env=_clean_child_env())


def build_local_probe_argv(spec):
    require(isinstance(spec, EnvironmentSpec) and spec.transport == "local", "local environment spec required")
    exe = spec.python_executable if spec.python_executable is not None else _local_python_reference(sys.executable)
    _local_python_reference(exe)
    return [exe, "-I", "-"]


def build_ssh_probe_argv(ssh_ref, *, connect_timeout=SSH_CONNECT_TIMEOUT_SECONDS, ssh_binary="ssh"):
    require(isinstance(ssh_ref, SshConfigRef), "SshConfigRef required")
    return ssh_ref.to_ssh_argv(connect_timeout=connect_timeout, ssh_binary=ssh_binary)


def _proc_value(proc, name, default=None):
    if isinstance(proc, dict):
        return proc.get(name, default)
    return getattr(proc, name, default)


def _safe_stderr_tail(raw):
    if raw is None:
        return None
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = re.sub(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", "[REDACTED_KEY]", text, flags=re.S)
    text = "".join(ch if (ch.isprintable() and ch not in "\r\n\t") else " " for ch in text)
    return text[-300:]


def _capability_contract_from_sections(sections):
    cpu = sections["cpu"]
    gpu = sections["gpu"]
    driver = sections["driver"]
    framework = sections["framework"]
    packages = framework.get("packages") if isinstance(framework.get("packages"), dict) else {}
    devices = gpu.get("devices") if isinstance(gpu.get("devices"), list) else []
    contract_gpus = []
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        contract_gpus.append({
            "index": dev.get("index"), "uuid": dev.get("uuid"), "name": dev.get("name"),
            "capability": list(dev["capability"]) if isinstance(dev.get("capability"), (list, tuple)) else None,
            "total_memory_bytes": dev.get("total_memory_bytes"),
        })
    contract_gpus.sort(key=lambda d: (d["index"] if type(d["index"]) is int else 0))
    torch_pkg = packages.get("torch") if isinstance(packages.get("torch"), dict) else {}
    torch_version = gpu.get("torch_version") or torch_pkg.get("version")
    return {
        "schema": "environment-capability-contract-v1",
        "python_version": framework.get("python_version"),
        "torch_version": torch_version,
        "torch_cuda_version": gpu.get("torch_cuda_version"),
        "packages": {name: (pkg.get("version") if isinstance(pkg, dict) else None) for name, pkg in sorted(packages.items())},
        "driver_version": driver.get("nvidia_driver_version"),
        "cuda_driver_version": driver.get("cuda_driver_version"),
        "os": {"system": driver.get("os_system"), "release": driver.get("os_release"), "machine": cpu.get("machine")},
        "cpu": {"model": cpu.get("model"), "physical_cores": cpu.get("physical_cores"),
                "logical_cores": cpu.get("logical_cores")},
        "gpus": contract_gpus,
    }


def probe_environment(ref_or_none, registry, *, runner=None, clock=time.time, monotonic=time.monotonic,
                      ttl_seconds=DEFAULT_TTL_SECONDS, timeout=DEFAULT_PROBE_TIMEOUT_SECONDS,
                      project_id=None, now=None):
    """EnvironmentRef -> CapabilitySnapshot via a short isolated child process.

    Identity/security violations (bad ref shape, cross-project ref, digest or
    revision mismatch) raise ContractError/KeyError/StateConflict before any
    subprocess is spawned. Runtime probe failures return UNKNOWN/HOLD snapshots.
    """
    effective_runner = runner if runner is not None else default_probe_runner
    ttl = _finite_number(ttl_seconds, "ttl_seconds")
    require(ttl > 0, "ttl_seconds must be > 0")

    empty_ref = ref_or_none is None or ref_or_none == "" or ref_or_none == {} or ref_or_none == {"ref": {}}
    if empty_ref:
        return _unknown_snapshot(reason="EMPTY_ENVIRONMENT", project_id=project_id, ttl_seconds=ttl, now=now)

    if isinstance(ref_or_none, dict) and isinstance(ref_or_none.get("ref"), dict):
        ref_or_none = ref_or_none["ref"]
    rec = registry.resolve(ref_or_none)
    spec = rec.spec
    pid = rec.ref.project_id

    config = {
        "nvidia_smi_query_cap_argv": nvidia_smi_query_argv("nvidia-smi", with_compute_cap=True),
        "nvidia_smi_query_plain_argv": nvidia_smi_query_argv("nvidia-smi", with_compute_cap=False),
        "nvidia_smi_header_argv": ["nvidia-smi"],
        "storage_paths": [s.to_dict() for s in spec.storage_paths],
        "cache_paths": [c.to_dict() for c in spec.cache_paths],
        "dependencies": NATIVE_DEPENDENCIES,
        "probe_torch": True,
    }
    script_text = build_environment_probe_script(config)
    script_bytes = script_text.encode("utf-8")
    script_digest = hashlib.sha256(script_bytes).hexdigest()

    timeout_value = _finite_number(timeout, "probe timeout")
    require(timeout_value > 0, "probe timeout must be > 0")
    connect_timeout = max(1, min(SSH_CONNECT_TIMEOUT_SECONDS, int(timeout_value)))

    if spec.transport == "local":
        argv = build_local_probe_argv(spec)
    else:
        argv = build_ssh_probe_argv(spec.ssh, connect_timeout=connect_timeout)

    started_mono = float(monotonic())
    started_at = float(now) if now is not None else float(clock())
    exit_base = {
        "transport": spec.transport, "argv": list(argv), "script_digest": script_digest,
        "returncode": None, "timed_out": False, "started_at": started_at,
        "finished_at": None, "duration_ms": 0, "stderr_tail": None,
    }

    def finish_exit(returncode, timed_out, stderr_raw, duration_ms):
        info = dict(exit_base)
        info.update({"returncode": returncode, "timed_out": bool(timed_out),
                     "finished_at": float(clock()) if now is None else started_at,
                     "duration_ms": duration_ms, "stderr_tail": _safe_stderr_tail(stderr_raw)})
        return info

    try:
        proc = effective_runner(list(argv), input=script_bytes, timeout=timeout_value)
    except (subprocess.TimeoutExpired, TimeoutError):
        duration_ms = max(0, int(round((float(monotonic()) - started_mono) * 1000)))
        exit_info = finish_exit(None, True, None, duration_ms)
        return _unknown_snapshot(reason="PROBE_TIMEOUT", project_id=pid, environment_id=rec.ref.id,
                                 transport=spec.transport, ref=rec.ref, ttl_seconds=ttl, exit_info=exit_info)
    except Exception as exc:
        duration_ms = max(0, int(round((float(monotonic()) - started_mono) * 1000)))
        exit_info = finish_exit(None, False, type(exc).__name__, duration_ms)
        reasons = ("PROBE_EXEC_FAILED",)
        return _unknown_snapshot(reason=reasons[0], project_id=pid, environment_id=rec.ref.id,
                                 transport=spec.transport, ref=rec.ref, ttl_seconds=ttl, exit_info=exit_info)

    duration_ms = max(0, int(round((float(monotonic()) - started_mono) * 1000)))
    returncode = _proc_value(proc, "returncode", None)
    stderr_raw = _proc_value(proc, "stderr", None)
    exit_info = finish_exit(returncode if type(returncode) is int else None, False, stderr_raw, duration_ms)

    if returncode != 0:
        reasons = ["PROBE_EXIT_NONZERO"]
        if spec.transport == "ssh" and returncode == 255:
            reasons = ["SSH_UNREACHABLE", "PROBE_EXIT_NONZERO"]
        return _unknown_snapshot(reason=reasons[0], extra_reasons=reasons[1:], project_id=pid,
                                 environment_id=rec.ref.id, transport=spec.transport, ref=rec.ref,
                                 ttl_seconds=ttl, exit_info=exit_info)

    stdout_raw = _proc_value(proc, "stdout", b"")
    try:
        if isinstance(stdout_raw, bytes):
            require(len(stdout_raw) <= MAX_PROBE_OUTPUT_BYTES, "probe output exceeds size limit")
            stdout_text = stdout_raw.decode("utf-8")
        elif isinstance(stdout_raw, str):
            require(len(stdout_raw.encode("utf-8")) <= MAX_PROBE_OUTPUT_BYTES, "probe output exceeds size limit")
            stdout_text = stdout_raw
        else:
            raise ValueError("probe stdout is neither bytes nor str")
        payload = loads(stdout_text)
        require(isinstance(payload, dict) and isinstance(payload.get("gpu"), dict)
                and isinstance(payload.get("cpu"), dict), "probe payload shape invalid")
    except Exception:
        return _unknown_snapshot(reason="PROBE_OUTPUT_INVALID", project_id=pid, environment_id=rec.ref.id,
                                 transport=spec.transport, ref=rec.ref, ttl_seconds=ttl, exit_info=exit_info)

    sections = {}
    for name in CAPABILITY_DOMAINS:
        raw_sec = payload.get(name)
        sec = dict(raw_sec) if isinstance(raw_sec, dict) else {}
        sec_ok = bool(sec.get("ok", True)) if isinstance(raw_sec, dict) else False
        sec["state"] = "OBSERVED" if sec_ok else "UNKNOWN"
        sections[name] = sec
    sections["gpu"]["devices"] = sections["gpu"].get("devices") if isinstance(sections["gpu"].get("devices"), list) else []
    if type(sections["gpu"].get("device_count")) is not int:
        sections["gpu"]["device_count"] = len(sections["gpu"]["devices"])
    sections["storage"]["items"] = sections["storage"].get("items") if isinstance(sections["storage"].get("items"), list) else []
    sections["cache"]["items"] = sections["cache"].get("items") if isinstance(sections["cache"].get("items"), list) else []

    sampled_at = started_at if now is not None else float(clock())
    unverified = [name for name in CAPABILITY_DOMAINS if sections[name]["state"] != "OBSERVED"]
    cuda_available = sections["gpu"].get("cuda_available") is True

    if not cuda_available:
        reasons = ["NO_CUDA"]
        if not sections["gpu"].get("nvidia_smi_available"):
            reasons.append("NVIDIA_SMI_UNAVAILABLE")
        if not sections["gpu"].get("torch_installed"):
            reasons.append("TORCH_NOT_INSTALLED")
        return CapabilitySnapshot(
            project_id=pid, environment_id=rec.ref.id, transport=spec.transport, ref=rec.ref.to_dict(),
            state="HOLD", status="UNKNOWN", capability_level="UNKNOWN", cuda_available=False,
            sampled_at=sampled_at, ttl_seconds=ttl, stale=False,
            age_seconds=max(0.0, (float(clock()) - sampled_at) if now is None else 0.0),
            unverified=unverified, reasons=_dedupe(reasons), observed=payload, exit=exit_info,
            **sections)

    contract = _capability_contract_from_sections(sections)
    return CapabilitySnapshot(
        project_id=pid, environment_id=rec.ref.id, transport=spec.transport, ref=rec.ref.to_dict(),
        state="READY", status="OBSERVED", capability_level="GPU_CUDA", cuda_available=True,
        sampled_at=sampled_at, ttl_seconds=ttl, stale=False,
        age_seconds=max(0.0, (float(clock()) - sampled_at) if now is None else 0.0),
        unverified=unverified, reasons=(), observed=payload, exit=exit_info,
        capability_contract=contract, capability_digest=digest(contract), **sections)


def probe_capability_snapshot(ref, registry, **kwargs):
    """Alias of probe_environment matching L3 EnvironmentRef -> CapabilitySnapshot."""
    return probe_environment(ref, registry, **kwargs)


# ---------------------------------------------------------------------------
# Registry: append-only revisions, optimistic concurrency, project isolation.
# ---------------------------------------------------------------------------

def _encode_cursor(created_at, env_id):
    raw = canonical([float(created_at), env_id])
    return urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(cursor):
    require(isinstance(cursor, str) and 0 < len(cursor) <= 512
            and re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", cursor) is not None, "invalid environment list cursor")
    try:
        raw = urlsafe_b64decode(cursor.encode("ascii"))
        data = loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ContractError("invalid environment list cursor") from exc
    require(type(data) is list and len(data) == 2 and type(data[0]) in (int, float)
            and not isinstance(data[0], bool) and isfinite(float(data[0]))
            and isinstance(data[1], str), "invalid environment list cursor")
    ts = float(data[0])
    require(_encode_cursor(ts, data[1]) == cursor, "non-canonical environment list cursor")
    return ts, data[1]


class EnvironmentRegistry:
    """Thread-safe append-only environment revision registry with snapshot cache.

    In-memory domain registry so ApplicationService can own one instance and wire
    persistence or routes serially without this module touching state.py/service.py.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._current = {}
        self._revisions = {}
        self._snapshots = {}
        self._latest_snap = {}

    def register(self, spec, *, expected_revision=None, now=None):
        spec = EnvironmentSpec.from_dict(spec)
        if expected_revision is not None:
            require(type(expected_revision) is int and expected_revision >= 1, "invalid expected environment revision")
        created_at = _finite_number(time.time() if now is None else now, "created_at")
        key = (spec.project_id, spec.id)
        with self._lock:
            current_rev = self._current.get(key, 0)
            if expected_revision is None:
                if current_rev != 0:
                    raise StateConflict("expected environment revision required for existing environment")
            elif current_rev != expected_revision:
                raise StateConflict("environment revision conflict")
            revision = current_rev + 1
            body = {"project_id": spec.project_id, "kind": "environment", "id": spec.id,
                    "revision": revision, "spec": spec.to_dict()}
            ref = EnvironmentRef(spec.project_id, "environment", spec.id, revision, digest(body))
            rec = EnvironmentRecord(ref, spec, created_at)
            self._revisions.setdefault(key, {})[revision] = rec
            self._current[key] = revision
            return rec

    def get(self, project_id, environment_id, revision=None):
        key = (project_id, environment_id)
        with self._lock:
            if key not in self._current:
                raise KeyError("environment not found")
            rev = self._current[key] if revision is None else revision
            require(type(rev) is int and rev >= 1, "invalid environment revision")
            record = self._revisions[key].get(rev)
            if record is None:
                raise KeyError("environment revision not found")
            # Verify stored identity on read, like StateStore.objective.
            body = {"project_id": record.spec.project_id, "kind": "environment", "id": record.spec.id,
                    "revision": record.ref.revision, "spec": record.spec.to_dict()}
            require(digest(body) == record.ref.digest, "stored environment identity mismatch")
            return record

    def resolve(self, ref):
        ref = EnvironmentRef.from_dict(ref)
        key = (ref.project_id, ref.id)
        with self._lock:
            if key not in self._current:
                raise KeyError("environment not found in project")
            if ref.revision not in self._revisions[key]:
                raise StateConflict("environment ref revision is not an existing revision")
            record = self.get(ref.project_id, ref.id, revision=ref.revision)
            if record.ref.digest != ref.digest:
                raise StateConflict("environment ref digest mismatch")
            return record

    def ref(self, project_id, environment_id, revision=None):
        return self.get(project_id, environment_id, revision=revision).ref

    def _current_records(self, project_id):
        with self._lock:
            records = [self.get(project_id, env_id) for (pid, env_id) in list(self._current) if pid == project_id]
        records.sort(key=lambda r: r.ref.id, reverse=True)
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def list(self, project_id, *, cursor=None, limit=50, filter=None, transport=None):
        require(type(limit) is int and not isinstance(limit, bool) and 1 <= limit <= 200, "invalid environment list limit")
        require(transport is None or transport in ("local", "ssh"), "invalid environment transport filter")
        require(filter is None or isinstance(filter, str), "invalid environment filter")
        cursor_pos = _decode_cursor(cursor) if cursor is not None else None

        records = self._current_records(project_id)

        query = filter.strip().lower() if isinstance(filter, str) else None
        filtered = []
        for rec in records:
            if transport is not None and rec.spec.transport != transport:
                continue
            if query and query not in rec.spec.id.lower() and query not in rec.spec.name.lower():
                continue
            if cursor_pos is not None:
                cc, cid = cursor_pos
                # Items strictly after cursor in (created_at DESC, id DESC) order.
                if not (rec.created_at < cc or (rec.created_at == cc and rec.ref.id < cid)):
                    continue
            filtered.append(rec)

        page = filtered[:limit]
        next_cursor = _encode_cursor(page[-1].created_at, page[-1].ref.id) if len(filtered) > limit and page else None
        return {"items": [rec.to_dict() for rec in page], "next": next_cursor}

    def _cache_snapshot(self, snapshot):
        with self._lock:
            key = (snapshot.ref["project_id"], snapshot.ref["id"], snapshot.ref["digest"])
            self._snapshots[key] = snapshot
            self._latest_snap[(snapshot.ref["project_id"], snapshot.ref["id"])] = snapshot

    def _snapshot_for_ref(self, ref):
        with self._lock:
            return self._snapshots.get((ref.project_id, ref.id, ref.digest))

    def save_snapshot(self, snapshot):
        snap = CapabilitySnapshot.from_dict(snapshot)
        require(snap.ref is not None, "capability snapshot requires environment ref to be saved")
        self._cache_snapshot(snap)
        return snap


class EnvironmentManager:
    """Service-facing facade combining registry, isolated probing and freshness.

    Designed for ApplicationService composition (one instance per service):
        self.environments = EnvironmentManager()
    Methods return typed objects with `.to_dict()` / mapping access; FastAPI routes
    may return `.to_dict()` directly or return the objects (both serialize cleanly).
    """

    def __init__(self, registry=None, *, runner=None, clock=time.time, monotonic=time.monotonic,
                 ttl_seconds=DEFAULT_TTL_SECONDS, probe_timeout=DEFAULT_PROBE_TIMEOUT_SECONDS):
        self.registry = registry if registry is not None else EnvironmentRegistry()
        require(isinstance(self.registry, EnvironmentRegistry), "EnvironmentRegistry required")
        self._runner = runner
        self._clock = clock
        self._monotonic = monotonic
        self.ttl_seconds = _finite_number(ttl_seconds, "ttl_seconds")
        require(self.ttl_seconds > 0, "ttl_seconds must be > 0")
        self.probe_timeout = _finite_number(probe_timeout, "probe_timeout")
        require(0 < self.probe_timeout <= 120, "probe_timeout must be in (0, 120]")

    def register_environment(self, project_id, payload=None, *, expected_revision=None, now=None):
        if payload is None and isinstance(project_id, (EnvironmentSpec, dict)):
            payload = project_id
            project_id = payload.project_id if isinstance(payload, EnvironmentSpec) else payload.get("project_id")
        _project_id(project_id)
        spec = EnvironmentSpec.from_dict(payload)
        require(spec.project_id == project_id, "environment spec project_id must match route project_id")
        return self.registry.register(spec, expected_revision=expected_revision, now=now)

    def get_environment(self, project_id, environment_id, revision=None):
        return self.registry.get(project_id, environment_id, revision=revision)

    def list_environments(self, project_id, *, cursor=None, limit=50, filter=None, transport=None,
                          include_snapshots=True, now=None):
        result = self.registry.list(project_id, cursor=cursor, limit=limit, filter=filter, transport=transport)
        if include_snapshots:
            items = []
            for item in result["items"]:
                snap = self.get_snapshot_by_id(project_id, item["id"], now=now)
                enriched = dict(item)
                enriched["snapshot_state"] = snap.state
                enriched["capability_level"] = snap.capability_level
                enriched["stale"] = snap.stale
                enriched["latest_snapshot"] = snap.to_dict()
                items.append(enriched)
            return {"items": items, "next": result["next"]}
        return result

    def probe(self, ref_or_none, *, project_id=None, ttl_seconds=None, now=None):
        ttl = self.ttl_seconds if ttl_seconds is None else _finite_number(ttl_seconds, "ttl_seconds")
        effective_clock = (lambda: float(now)) if now is not None else self._clock
        snap = probe_environment(ref_or_none, self.registry,
                                 runner=self._runner if self._runner is not None else default_probe_runner,
                                 clock=effective_clock, monotonic=self._monotonic,
                                 ttl_seconds=ttl, timeout=self.probe_timeout, project_id=project_id, now=now)
        if snap.ref is not None and not (ref_or_none is None or ref_or_none == "" or ref_or_none == {}):
            self.registry.save_snapshot(snap)
        return snap

    def probe_for_route(self, project_id, environment_id, ref_payload=None, *, ttl_seconds=None, now=None):
        """Helper for `POST /projects/{pid}/environments/{eid}/probe`.

        `ref_payload` may be a full EnvironmentRef dict, {"ref": {...}}, or empty {}
        (empty body probes the current immutable revision of {pid, environment_id}).
        A non-empty ref must match route project_id and environment_id and pass
        digest verification before any subprocess is started.
        """
        if not isinstance(project_id, str) or not project_id or not isinstance(environment_id, str) or not environment_id:
            return _unknown_snapshot(reason="EMPTY_ENVIRONMENT", ttl_seconds=ttl_seconds or self.ttl_seconds, now=now)
        rec = self.registry.get(project_id, environment_id)
        if ref_payload is None or ref_payload == {}:
            ref = rec.ref
        else:
            payload = ref_payload["ref"] if isinstance(ref_payload, dict) and isinstance(ref_payload.get("ref"), dict) else ref_payload
            ref = EnvironmentRef.from_dict(payload)
            if ref.project_id != project_id or ref.id != environment_id:
                raise StateConflict("probe environment ref does not match route project/environment")
        return self.probe(ref, ttl_seconds=ttl_seconds, now=now)

    def get_snapshot(self, ref, *, now=None, ttl_seconds=None):
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        if ref is None or ref == "" or ref == {}:
            return _unknown_snapshot(reason="EMPTY_ENVIRONMENT", ttl_seconds=ttl, now=now)
        rec = self.registry.resolve(ref)
        snap = self.registry._snapshot_for_ref(rec.ref)
        if snap is None:
            return _unknown_snapshot(reason="ENVIRONMENT_NOT_PROBED", project_id=rec.ref.project_id,
                                     environment_id=rec.ref.id, transport=rec.spec.transport,
                                     ref=rec.ref, ttl_seconds=ttl, now=now)
        effective_now = self._clock() if now is None else now
        return evaluate_capability_snapshot(snap, now=effective_now, ttl_seconds=ttl)

    def get_snapshot_by_id(self, project_id, environment_id, *, revision=None, now=None, ttl_seconds=None):
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        if not project_id or not environment_id:
            return _unknown_snapshot(reason="EMPTY_ENVIRONMENT", project_id=project_id if isinstance(project_id, str) else None,
                                     environment_id=environment_id if isinstance(environment_id, str) else None,
                                     ttl_seconds=ttl, now=now)
        rec = self.registry.get(project_id, environment_id, revision=revision)
        snap = self.registry._snapshot_for_ref(rec.ref)
        if snap is None:
            return _unknown_snapshot(reason="ENVIRONMENT_NOT_PROBED", project_id=project_id,
                                     environment_id=environment_id, transport=rec.spec.transport,
                                     ref=rec.ref, ttl_seconds=ttl, now=now)
        effective_now = self._clock() if now is None else now
        return evaluate_capability_snapshot(snap, now=effective_now, ttl_seconds=ttl)

    def list_snapshots(self, project_id, *, now=None, ttl_seconds=None):
        records = self.registry._current_records(project_id)
        return [self.get_snapshot(r.ref, now=now, ttl_seconds=ttl_seconds) for r in records]

    # Concise aliases for service/route composition.
    register = register_environment
    list = list_environments


class PersistentEnvironmentRegistry(EnvironmentRegistry):
    """StateStore-backed environment revisions and capability snapshots."""

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _record(row):
        spec = EnvironmentSpec.from_dict(loads(row["spec_json"]))
        require(canonical(spec.to_dict()).decode() == row["spec_json"], "stored environment JSON is not canonical")
        body = {"project_id": spec.project_id, "kind": "environment", "id": spec.id,
                "revision": row["revision"], "spec": spec.to_dict()}
        ref = EnvironmentRef(spec.project_id, "environment", spec.id, row["revision"], digest(body))
        require(ref.digest == row["digest"], "stored environment identity mismatch")
        return EnvironmentRecord(ref, spec, row["created_at"])

    def register(self, spec, *, expected_revision=None, now=None):
        spec = EnvironmentSpec.from_dict(spec)
        if expected_revision is not None:
            require(type(expected_revision) is int and expected_revision >= 1, "invalid expected environment revision")
        created_at = _finite_number(time.time() if now is None else now, "created_at")
        with self.store._tx() as db:
            self.store._one(db, "SELECT id FROM projects WHERE id=?", (spec.project_id,))
            row = db.execute("SELECT revision FROM environment_current WHERE project_id=? AND id=?",
                             (spec.project_id, spec.id)).fetchone()
            current = row["revision"] if row is not None else 0
            if expected_revision is None:
                if current != 0: raise StateConflict("expected environment revision required for existing environment")
            elif current != expected_revision:
                raise StateConflict("environment revision conflict")
            revision = current + 1
            body = {"project_id": spec.project_id, "kind": "environment", "id": spec.id,
                    "revision": revision, "spec": spec.to_dict()}
            ref = EnvironmentRef(spec.project_id, "environment", spec.id, revision, digest(body))
            db.execute("INSERT INTO environment_revisions VALUES(?,?,?,?,?,?)",
                       (spec.project_id, spec.id, revision, canonical(spec.to_dict()).decode(), ref.digest, created_at))
            if current == 0:
                db.execute("INSERT INTO environment_current VALUES(?,?,?)", (spec.project_id, spec.id, revision))
            else:
                changed = db.execute("UPDATE environment_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                                     (revision, spec.project_id, spec.id, current)).rowcount
                if changed != 1: raise StateConflict("environment revision conflict")
            row = db.execute("SELECT * FROM environment_revisions WHERE project_id=? AND id=? AND revision=?",
                             (spec.project_id, spec.id, revision)).fetchone()
        return self._record(row)

    def get(self, project_id, environment_id, revision=None):
        with self.store._db() as db:
            self.store._one(db, "SELECT id FROM projects WHERE id=?", (project_id,))
            if revision is None:
                row = self.store._one(db, "SELECT revision FROM environment_current WHERE project_id=? AND id=?",
                                      (project_id, environment_id))
                revision = row["revision"]
            require(type(revision) is int and revision >= 1, "invalid environment revision")
            row = self.store._one(db, "SELECT * FROM environment_revisions WHERE project_id=? AND id=? AND revision=?",
                                  (project_id, environment_id, revision))
        return self._record(row)

    def resolve(self, ref):
        ref = EnvironmentRef.from_dict(ref)
        record = self.get(ref.project_id, ref.id, revision=ref.revision)
        if record.ref.digest != ref.digest:
            raise StateConflict("environment ref digest mismatch")
        return record

    def _current_records(self, project_id):
        self.store.project(project_id)
        with self.store._db() as db:
            rows = db.execute("SELECT r.* FROM environment_revisions r JOIN environment_current c ON c.project_id=r.project_id AND c.id=r.id AND c.revision=r.revision WHERE r.project_id=? ORDER BY r.created_at DESC,r.id DESC",
                              (project_id,)).fetchall()
        return [self._record(row) for row in rows]

    def _snapshot_for_ref(self, ref):
        with self.store._db() as db:
            row = db.execute("SELECT snapshot_json FROM environment_snapshots WHERE project_id=? AND id=? AND digest=?",
                             (ref.project_id, ref.id, ref.digest)).fetchone()
        if row is None:
            return None
        snap = CapabilitySnapshot.from_dict(loads(row["snapshot_json"]))
        require(canonical(snap.to_dict()).decode() == row["snapshot_json"],
                "stored environment snapshot JSON is not canonical")
        require(snap.ref == {"project_id": ref.project_id, "kind": ref.kind, "id": ref.id,
                             "revision": ref.revision, "digest": ref.digest},
                "stored environment snapshot identity mismatch")
        return snap

    def save_snapshot(self, snapshot):
        snap = CapabilitySnapshot.from_dict(snapshot)
        require(snap.ref is not None, "capability snapshot requires environment ref to be saved")
        self.store.project(snap.ref["project_id"])
        with self.store._tx() as db:
            db.execute("INSERT OR REPLACE INTO environment_snapshots VALUES(?,?,?,?,?)",
                       (snap.ref["project_id"], snap.ref["id"], snap.ref["digest"], canonical(snap.to_dict()).decode(), snap.sampled_at))
        return snap
