"""R6 07A environment registration & probe tests (EnvironmentRef -> CapabilitySnapshot).

All SSH, nvidia-smi and torch observations here use deterministic fake runners or
in-process script execution with patched subprocess/import calls. No real SSH,
GPU query, model training, GitHub call or network access is performed.
"""
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.workflow import df13_cuda
from xmodel_ext.workflow.environments import (
    CAPABILITY_DOMAINS,
    CapabilitySnapshot,
    EnvironmentManager,
    EnvironmentRef,
    EnvironmentRegistry,
    EnvironmentSpec,
    PersistentEnvironmentRegistry,
    SshConfigRef,
    build_environment_probe_script,
    build_local_probe_argv,
    build_ssh_probe_argv,
    capability_contract,
    default_probe_runner,
    evaluate_capability_snapshot,
    probe_environment,
    require_fresh_capability,
    snapshot_is_stale,
)
from xmodel_ext.workflow.state import StateConflict, StateStore

PROJECT = "p1"
OTHER_PROJECT = "p2"
SRC_ROOT = str(Path(__file__).resolve().parents[2] / "src")


def _ok_completed(argv, payload, stdout=None):
    raw = stdout if stdout is not None else json.dumps(payload, allow_nan=False).encode("utf-8")
    return subprocess.CompletedProcess(argv, 0, stdout=raw, stderr=b"")


def healthy_child_payload(*, free_vram=15 * 1024**3, free_disk=8 * 1024**4, torch_version="2.10.0"):
    packages = {}
    for name, spec in df13_cuda.NATIVE_DEPENDENCIES.items():
        version = torch_version if name == "torch" else (spec["minimum_version"] + ".0" if spec["minimum_version"] else None)
        if name == "bitsandbytes":
            version = None
        installed = version is not None
        packages[name] = {
            "package": name, "required": spec["required"], "installed": installed,
            "version": version, "minimum_version": spec["minimum_version"],
            "version_ok": True if installed else None, "state": "PASS" if (installed or not spec["required"]) else "HOLD",
        }
    return {
        "cpu": {
            "ok": True, "logical_cores": 32, "physical_cores": 16, "model": "Intel Xeon Gold",
            "machine": "x86_64", "affinity_cores": 32, "ram_total_bytes": 137438953472,
            "ram_available_bytes": 103079215104, "cache_size": "40960 KB",
        },
        "gpu": {
            "ok": True, "nvidia_smi_available": True, "torch_installed": True,
            "torch_version": torch_version, "torch_cuda_version": "12.6",
            "torch_cuda_available": True, "cuda_available": True, "device_count": 1,
            "devices": [{
                "index": 0, "uuid": "GPU-11112222-3333-4444-5555-666677778888",
                "name": "Tesla V100S-PCIE-16GB", "capability": [7, 0], "compute_capability": "7.0",
                "driver_version": "550.54.15", "total_memory_bytes": 17179869184,
                "free_memory_bytes": free_vram, "torch_free_memory_bytes": free_vram,
            }],
            "torch_error": None,
        },
        "storage": {
            "ok": True,
            "items": [{
                "role": "workspace", "path": "/srv/xmodel" if os.name != "nt" else "D:/xmodel",
                "exists": True, "is_dir": True, "writable": True, "state": "OBSERVED",
                "total_bytes": 10995116277760, "free_bytes": free_disk, "used_bytes": 10995116277760 - free_disk,
            }],
        },
        "cache": {
            "ok": True,
            "items": [{
                "name": "hf_cache", "path": "/srv/hf-cache" if os.name != "nt" else "D:/hf-cache",
                "exists": True, "writable": True, "free_bytes": free_disk, "size_bytes": 1073741824,
                "size_complete": True, "entries_scanned": 17, "state": "OBSERVED",
            }],
        },
        "driver": {
            "ok": True, "nvidia_smi_available": True, "nvidia_driver_version": "550.54.15",
            "cuda_driver_version": "12.4", "os_system": "Linux", "os_release": "5.15.0-100-generic",
        },
        "framework": {
            "ok": True, "python_version": "3.12.8", "implementation": "CPython",
            "executable": "/opt/venv/bin/python", "packages": packages,
            "all_required_ok": True, "required_missing": [],
        },
    }


def no_cuda_child_payload():
    payload = healthy_child_payload()
    payload["gpu"].update({
        "ok": False, "nvidia_smi_available": False, "torch_installed": True,
        "torch_cuda_available": False, "cuda_available": False, "device_count": 0,
        "devices": [], "torch_cuda_version": None, "torch_error": None,
    })
    payload["driver"].update({
        "ok": False, "nvidia_smi_available": False, "nvidia_driver_version": None, "cuda_driver_version": None,
    })
    return payload


class FakeClock:
    def __init__(self, value=1000.0):
        self.value = float(value)

    def __call__(self):
        return self.value


class RecordingRunner:
    """Controlled fake runner: records argv/input/timeout and returns queued outcomes."""

    def __init__(self, outcomes=()):
        self.outcomes = list(outcomes)
        self.calls = []

    def push(self, outcome):
        self.outcomes.append(outcome)

    def __call__(self, argv, *, input=None, timeout=None):
        assert isinstance(argv, list) and all(isinstance(x, str) for x in argv), argv
        self.calls.append({"argv": list(argv), "input": input, "timeout": timeout})
        if not self.outcomes:
            raise AssertionError("unexpected subprocess invocation: " + repr(argv[:4]))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return outcome(argv, input=input, timeout=timeout)
        return outcome


def local_spec(pid=PROJECT, env_id="local", **kwargs):
    storage = kwargs.pop("storage_paths", ())
    cache = kwargs.pop("cache_paths", ())
    return EnvironmentSpec.local(
        pid, env_id, kwargs.pop("name", "本机环境"),
        python_executable=kwargs.pop("python_executable", None),
        storage_paths=storage, cache_paths=cache, **kwargs)


def ssh_spec(pid=PROJECT, env_id="lan200", **kwargs):
    ssh = kwargs.pop("ssh", None) or SshConfigRef(host_alias="lan200", user="cc")
    return EnvironmentSpec.for_ssh(
        pid, env_id, kwargs.pop("name", "LAN200 V100"), ssh,
        storage_paths=kwargs.pop("storage_paths", ()),
        cache_paths=kwargs.pop("cache_paths", ()))


class EnvironmentRefAndSpecTests(unittest.TestCase):
    def test_environment_ref_shape_validation_and_roundtrip(self):
        ref = EnvironmentRef(PROJECT, "environment", "lan200", 1, "a" * 64)
        self.assertEqual(ref.to_dict(), {
            "project_id": PROJECT, "kind": "environment", "id": "lan200", "revision": 1, "digest": "a" * 64,
        })
        self.assertEqual(EnvironmentRef.from_dict(ref.to_dict()), ref)
        for bad in (
            {**ref.to_dict(), "kind": "model"},
            {**ref.to_dict(), "revision": 0},
            {**ref.to_dict(), "revision": True},
            {**ref.to_dict(), "digest": "xyz"},
            {**ref.to_dict(), "id": "bad id"},
            {**ref.to_dict(), "project_id": ""},
        ):
            with self.assertRaises(ContractError):
                EnvironmentRef.from_dict(bad)
        with self.assertRaises(ContractError):
            EnvironmentRef.from_dict({"project_id": PROJECT, "id": "lan200"})

    def test_ssh_config_reference_argv_and_injection_rejection(self):
        ssh = SshConfigRef(
            hostname="192.168.100.200", user="cc", port=2222,
            identity_file="/home/cc/.ssh/id_ed25519", config_file="/home/cc/.ssh/config",
            proxy_jump="jumpuser@aliyun-sg:22", remote_python="/opt/venv/bin/python",
        )
        argv = ssh.to_ssh_argv()
        self.assertIsInstance(argv, list)
        self.assertEqual(argv[0], "ssh")
        self.assertIn("-T", argv)
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertIn("ForwardAgent=no", argv)
        self.assertIn("ClearAllForwardings=yes", argv)
        self.assertIn("PermitLocalCommand=no", argv)
        self.assertIn("-i", argv)
        self.assertEqual(argv[argv.index("-i") + 1], "/home/cc/.ssh/id_ed25519")
        self.assertIn("IdentitiesOnly=yes", argv)
        self.assertEqual(argv[argv.index("-F") + 1], "/home/cc/.ssh/config")
        self.assertEqual(argv[argv.index("-p") + 1], "2222")
        self.assertEqual(argv[argv.index("-J") + 1], "jumpuser@aliyun-sg:22")
        self.assertEqual(argv[-2:], ["cc@192.168.100.200", "/opt/venv/bin/python -I -"])
        self.assertNotIn("sshpass", " ".join(argv))

        alias = SshConfigRef(host_alias="lan200")
        alias_argv = alias.to_ssh_argv()
        self.assertEqual(alias_argv[-2:], ["lan200", "python3 -I -"])
        probe_argv = build_ssh_probe_argv(alias)
        self.assertIsInstance(probe_argv, list)
        self.assertEqual(probe_argv[-2:], ["lan200", "python3 -I -"])

        bad_ssh = [
            dict(host_alias="-oProxyCommand=calc"),
            dict(host_alias="host; touch /tmp/pwn"),
            dict(hostname="host && id"),
            dict(hostname="host name"),
            dict(user="cc;id"),
            dict(user="-lroot"),
            dict(user="cc@other"),
            dict(port=0),
            dict(port=True),
            dict(port=65536),
            dict(identity_file="relative/key"),
            dict(identity_file="/keys/id\n-oProxyCommand=x"),
            dict(identity_file="-----BEGIN OPENSSH PRIVATE KEY-----\nabc"),
            dict(config_file="relative/config"),
            dict(proxy_jump="host;id"),
            dict(remote_python="python3; id"),
            dict(remote_python="python3 -c 'import os'"),
            dict(),  # neither host_alias nor hostname
        ]
        for kw in bad_ssh:
            with self.subTest(kw=kw):
                with self.assertRaises(ContractError):
                    SshConfigRef(**kw)
        with self.assertRaises(ContractError):
            SshConfigRef(host_alias="a", hostname="b")

    def test_raw_secret_rejection_and_never_persisted(self):
        bad_bodies = [
            {"password": "s3cret"},
            {"private_key": "-----BEGIN OPENSSH PRIVATE KEY-----\nxxxx\n-----END OPENSSH PRIVATE KEY-----"},
            {"privateKey": "abc"},
            {"passphrase": "pw"},
            {"name": "-----BEGIN RSA PRIVATE KEY-----"},
            {"name": "login with password=hunter2"},
            {"ssh": {"password": "pw"}},
            {"ssh": {"host_alias": "lan200", "private_key": "inline-key"}},
        ]
        for extra in bad_bodies:
            body = {"project_id": PROJECT, "id": "bad", "transport": "ssh",
                    "ssh": {"host_alias": "lan200"}}
            body.update(extra)
            with self.subTest(extra=extra):
                with self.assertRaises(ContractError):
                    EnvironmentSpec.from_dict(body)

        registry = EnvironmentRegistry()
        rec = registry.register(ssh_spec(), expected_revision=None)
        text = json.dumps(rec.to_dict(), ensure_ascii=False)
        self.assertNotIn("PRIVATE KEY", text)
        self.assertNotIn("password", text.lower())
        self.assertEqual(rec["kind"], "environment")
        self.assertEqual(rec["id"], "lan200")
        self.assertEqual(rec["revision"], 1)

    def test_environment_spec_local_and_ssh_paths_and_transport_rules(self):
        spec = EnvironmentSpec.local(
            PROJECT, "local", "本机",
            storage_paths=[{"role": "workspace", "path": "D:/xmodel" if os.name == "nt" else "/srv/xmodel"}],
            cache_paths=[{"name": "hf", "path": "D:/hf" if os.name == "nt" else "/srv/hf"}],
        )
        self.assertEqual(spec.transport, "local")
        self.assertIsNone(spec.ssh)
        self.assertEqual(spec.storage_paths[0].role, "workspace")
        rt = EnvironmentSpec.from_dict(spec.to_dict())
        self.assertEqual(rt, spec)
        with self.assertRaises(ContractError):
            EnvironmentSpec.from_dict({"project_id": PROJECT, "id": "s", "name": "s",
                                       "transport": "ssh", "ssh": None})
        with self.assertRaises(ContractError):
            EnvironmentSpec.from_dict({"project_id": PROJECT, "id": "l", "name": "l",
                                       "transport": "ftp"})
        with self.assertRaises(ContractError):
            EnvironmentSpec.from_dict({"project_id": PROJECT, "id": "l", "name": "l",
                                       "transport": "local", "storage_paths": [{"role": "w", "path": "relative/dir"}]})
        with self.assertRaises(ContractError):
            EnvironmentSpec.from_dict({"project_id": PROJECT, "id": "l", "name": "l",
                                       "transport": "local", "python_executable": "python; rm -rf /"})


class RegistryAndIdentityTests(unittest.TestCase):
    def setUp(self):
        self.registry = EnvironmentRegistry()

    def test_append_only_revisions_expected_revision_and_digest(self):
        first = self.registry.register(local_spec(), expected_revision=None, now=100.0)
        self.assertEqual(first.ref.revision, 1)
        with self.assertRaises(StateConflict):
            self.registry.register(local_spec(), expected_revision=None, now=101.0)
        with self.assertRaises(StateConflict):
            self.registry.register(local_spec(name="改名"), expected_revision=9, now=102.0)

        second = self.registry.register(local_spec(name="新名字"), expected_revision=1, now=103.0)
        self.assertEqual(second.ref.revision, 2)
        self.assertNotEqual(second.ref.digest, first.ref.digest)
        self.assertEqual(self.registry.get(PROJECT, "local").ref, second.ref)
        self.assertEqual(self.registry.get(PROJECT, "local", revision=1), first)
        expected_digest = digest({
            "project_id": PROJECT, "kind": "environment", "id": "local",
            "revision": 1, "spec": first.spec.to_dict(),
        })
        self.assertEqual(first.ref.digest, expected_digest)
        self.assertEqual(self.registry.resolve(first.ref), first)
        self.assertEqual(self.registry.resolve(second.ref.to_dict()), second)

    def test_cross_project_invisibility_and_ref_tamper_rejection(self):
        rec = self.registry.register(local_spec(), expected_revision=None, now=100.0)
        with self.assertRaises(KeyError):
            self.registry.get(OTHER_PROJECT, "local")
        with self.assertRaises(KeyError):
            self.registry.resolve(EnvironmentRef(OTHER_PROJECT, "environment", "local", rec.ref.revision, rec.ref.digest))
        with self.assertRaises(StateConflict):
            self.registry.resolve(EnvironmentRef(PROJECT, "environment", "local", rec.ref.revision, "b" * 64))
        with self.assertRaises(StateConflict):
            self.registry.resolve(EnvironmentRef(PROJECT, "environment", "local", 99, rec.ref.digest))

        runner = RecordingRunner([_ok_completed([], healthy_child_payload())])
        cross_ref = EnvironmentRef(OTHER_PROJECT, "environment", "local", rec.ref.revision, rec.ref.digest)
        with self.assertRaises(KeyError):
            probe_environment(cross_ref, self.registry, runner=runner)
        self.assertEqual(runner.calls, [])

    def test_list_sort_filter_and_cursor_pagination(self):
        specs = [
            (local_spec(env_id="alpha", name="Alpha 本机"), 10.0),
            (ssh_spec(env_id="beta", name="Beta GPU"), 10.0),
            (local_spec(env_id="gamma", name="Gamma 本机"), 30.0),
            (ssh_spec(env_id="delta", name="Delta 远端"), 20.0),
        ]
        for spec, ts in specs:
            self.registry.register(spec, expected_revision=None, now=ts)
        self.registry.register(local_spec(OTHER_PROJECT, "other-env"), expected_revision=None, now=99.0)

        page1 = self.registry.list(PROJECT, limit=2)
        self.assertEqual([i["id"] for i in page1["items"]], ["gamma", "delta"])
        self.assertIsNotNone(page1["next"])
        page2 = self.registry.list(PROJECT, limit=2, cursor=page1["next"])
        self.assertEqual([i["id"] for i in page2["items"]], ["beta", "alpha"])
        self.assertIsNone(page2["next"])
        self.assertTrue(all(i["project_id"] == PROJECT for i in page1["items"] + page2["items"]))

        only_ssh = self.registry.list(PROJECT, transport="ssh")
        self.assertEqual([i["id"] for i in only_ssh["items"]], ["delta", "beta"])
        filtered = self.registry.list(PROJECT, filter="本机")
        self.assertEqual([i["id"] for i in filtered["items"]], ["gamma", "alpha"])
        with self.assertRaises(ContractError):
            self.registry.list(PROJECT, cursor="not-a-valid-cursor!!")
        with self.assertRaises(ContractError):
            self.registry.list(PROJECT, limit=0)
        self.assertEqual(self.registry.list("never-registered"), {"items": [], "next": None})


class FourRequiredFailureModesTests(unittest.TestCase):
    """L3 07A 先测: 空环境、断连、无 CUDA、过期快照 -> UNKNOWN / HOLD."""

    def setUp(self):
        self.clock = FakeClock(1000.0)
        self.runner = RecordingRunner()
        self.registry = EnvironmentRegistry()
        self.manager = EnvironmentManager(self.registry, runner=self.runner, clock=self.clock)

    def assertUnknownHold(self, snap):
        self.assertEqual(snap.state, "HOLD")
        self.assertEqual(snap.status, "UNKNOWN")
        self.assertEqual(snap.capability_level, "UNKNOWN")
        self.assertFalse(snap.training_authorized)
        self.assertFalse(snap.runnable)

    def test_empty_environment_unknown_hold_and_no_subprocess(self):
        for empty_ref in (None, {}, ""):
            with self.subTest(empty_ref=empty_ref):
                snap = self.manager.probe(empty_ref, project_id=PROJECT)
                self.assertUnknownHold(snap)
                self.assertTrue(snap.stale)
                self.assertIsNone(snap.cuda_available)
                self.assertIsNone(snap.sampled_at)
                self.assertIn("EMPTY_ENVIRONMENT", snap.reasons)
                self.assertEqual(list(snap.unverified), list(CAPABILITY_DOMAINS))
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(evaluate_capability_snapshot(None).state, "HOLD")
        self.assertEqual(evaluate_capability_snapshot(None).status, "UNKNOWN")

        rec = self.manager.register_environment(PROJECT, local_spec().to_dict())
        never_probed = self.manager.get_snapshot(rec.ref, now=1000.0)
        self.assertUnknownHold(never_probed)
        self.assertTrue(never_probed.stale)
        self.assertIn("ENVIRONMENT_NOT_PROBED", never_probed.reasons)
        self.assertEqual(self.runner.calls, [])
        by_id = self.manager.get_snapshot_by_id(PROJECT, "local", now=1000.0)
        self.assertUnknownHold(by_id)

    def test_ssh_disconnect_timeout_and_exec_error_unknown_hold(self):
        rec = self.manager.register_environment(PROJECT, ssh_spec().to_dict())
        ref = rec.ref
        outcomes = [
            subprocess.CompletedProcess(["ssh"], 255, stdout=b"", stderr=b"ssh: connect to host: Connection timed out\n"),
            subprocess.TimeoutExpired(cmd=["ssh"], timeout=20),
            OSError("No such file or directory: 'ssh'"),
            subprocess.CompletedProcess(["ssh"], 127, stdout=b"", stderr=b"python3: command not found"),
        ]
        for outcome, expected_reason in zip(outcomes, ("SSH_UNREACHABLE", "PROBE_TIMEOUT", "PROBE_EXEC_FAILED", "PROBE_EXIT_NONZERO")):
            self.runner.push(outcome)
            snap = self.manager.probe(ref, now=1000.0)
            self.assertUnknownHold(snap)
            self.assertTrue(snap.stale)
            self.assertIsNone(snap.cuda_available)
            self.assertIsNone(snap.sampled_at)
            self.assertIn(expected_reason, snap.reasons)
            self.assertEqual(list(snap.unverified), list(CAPABILITY_DOMAINS))
            self.assertIsNotNone(snap.exit)
            self.assertEqual(snap.exit["transport"], "ssh")
            self.assertIsInstance(snap.exit["argv"], list)

        self.assertEqual(self.runner.calls[0]["argv"][0], "ssh")
        self.assertIn("BatchMode=yes", self.runner.calls[0]["argv"])
        self.assertEqual(self.runner.calls[0]["input"] and isinstance(self.runner.calls[0]["input"], bytes), True)
        self.assertLessEqual(self.runner.calls[1]["timeout"], 60)

    def test_no_cuda_fresh_sample_still_unknown_hold(self):
        rec = self.manager.register_environment(PROJECT, local_spec().to_dict())
        self.runner.push(_ok_completed([], no_cuda_child_payload()))
        snap = self.manager.probe(rec.ref, now=1000.0)
        self.assertUnknownHold(snap)
        self.assertIs(snap.cuda_available, False)
        self.assertIs(snap.stale, False)
        self.assertEqual(snap.sampled_at, 1000.0)
        self.assertIn("NO_CUDA", snap.reasons)
        self.assertEqual(snap.cpu["state"], "OBSERVED")
        self.assertEqual(snap.cpu["logical_cores"], 32)
        self.assertIn("driver", snap.unverified)
        self.assertIsNone(snap.capability_digest)
        self.assertIsNone(capability_contract(snap))

    def test_stale_snapshot_unknown_hold_dynamic_recheck_and_audit_retained(self):
        rec = self.manager.register_environment(PROJECT, local_spec().to_dict())
        self.runner.push(_ok_completed([], healthy_child_payload()))
        fresh = self.manager.probe(rec.ref, now=1000.0, ttl_seconds=60.0)
        self.assertEqual(fresh.state, "READY")
        self.assertEqual(fresh.status, "OBSERVED")
        self.assertEqual(fresh.capability_level, "GPU_CUDA")
        self.assertIs(fresh.cuda_available, True)
        self.assertIs(fresh.stale, False)
        self.assertEqual(fresh.sampled_at, 1000.0)

        boundary = evaluate_capability_snapshot(fresh, now=1060.0)
        self.assertIs(boundary.stale, False)
        self.assertEqual(boundary.state, "READY")

        stale = evaluate_capability_snapshot(fresh, now=1060.5)
        self.assertUnknownHold(stale)
        self.assertIs(stale.stale, True)
        self.assertIsNone(stale.cuda_available)
        self.assertIn("SNAPSHOT_STALE", stale.reasons)
        self.assertEqual(list(stale.unverified), list(CAPABILITY_DOMAINS))
        self.assertIsNone(stale.capability_digest)
        self.assertEqual(stale["gpu"]["state"], "UNKNOWN")
        self.assertEqual(stale.gpu["state"], "UNKNOWN")
        self.assertEqual(stale.cpu["state"], "UNKNOWN")
        self.assertEqual(stale.storage["state"], "UNKNOWN")
        # Audit raw observation and exit receipt are retained, not overwritten with fake numbers.
        self.assertEqual(stale.observed["cpu"]["logical_cores"], 32)
        self.assertEqual(stale.observed["gpu"]["devices"][0]["uuid"], "GPU-11112222-3333-4444-5555-666677778888")
        self.assertEqual(stale.exit["returncode"], 0)

        # Registry read path re-evaluates against current clock without mutating stored snapshot.
        self.clock.value = 2000.0
        read_stale = self.manager.get_snapshot(rec.ref)
        self.assertUnknownHold(read_stale)
        self.assertTrue(read_stale.stale)
        self.clock.value = 1005.0
        read_fresh_again = self.manager.get_snapshot(rec.ref)
        self.assertEqual(read_fresh_again.state, "READY")
        self.assertFalse(read_fresh_again.stale)
        self.assertTrue(snapshot_is_stale(read_fresh_again, now=5000.0))

        # Backwards clock jump beyond tolerance is also not trusted as fresh.
        skew = evaluate_capability_snapshot(fresh, now=0.0)
        self.assertTrue(skew.stale)
        self.assertEqual(skew.state, "HOLD")


class SnapshotInvariantsAndCapabilityContractTests(unittest.TestCase):
    def test_capability_snapshot_invariants_enforced(self):
        base = {
            "project_id": PROJECT, "environment_id": "local", "transport": "local",
            "state": "HOLD", "status": "UNKNOWN", "capability_level": "UNKNOWN",
            "cuda_available": None, "sampled_at": None, "ttl_seconds": 60.0, "stale": True, "age_seconds": None,
        }
        for bad in (
            {**base, "state": "READY"},
            {**base, "stale": False, "sampled_at": 100.0, "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA"},
            {**base, "training_authorized": True},
            {**base, "runnable": True},
            {**base, "ttl_seconds": 0},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ContractError):
                    CapabilitySnapshot(**bad)
        self.assertEqual(CapabilitySnapshot(**base).state, "HOLD")

    def test_capability_digest_excludes_transient_readings_time_display_and_credentials(self):
        reg = EnvironmentRegistry()
        reg.register(local_spec(name="显示名A", storage_paths=[{"role": "workspace", "path": "/srv/xmodel" if os.name != "nt" else "D:/xmodel"}]), expected_revision=None)
        runner1 = RecordingRunner([_ok_completed([], healthy_child_payload(free_vram=1, free_disk=2))])
        s1 = probe_environment(reg.get(PROJECT, "local").ref, reg, runner=runner1, clock=lambda: 1000.0)
        self.assertEqual(s1.state, "READY")
        self.assertEqual(len(s1.capability_digest), 64)

        reg.register(local_spec(name="完全不同显示名", storage_paths=[{"role": "workspace", "path": "/srv/xmodel" if os.name != "nt" else "D:/xmodel"}]), expected_revision=1)
        p2 = healthy_child_payload(free_vram=999999999, free_disk=12345)
        p2["cpu"]["ram_available_bytes"] = 123
        runner2 = RecordingRunner([_ok_completed([], p2)])
        s2 = probe_environment(reg.get(PROJECT, "local").ref, reg, runner=runner2, clock=lambda: 5555.0)
        self.assertEqual(s1.capability_digest, s2.capability_digest)

        runner3 = RecordingRunner([_ok_completed([], healthy_child_payload(torch_version="2.9.1"))])
        s3 = probe_environment(reg.get(PROJECT, "local").ref, reg, runner=runner3, clock=lambda: 6000.0)
        self.assertNotEqual(s1.capability_digest, s3.capability_digest)

        # Snapshot from old revision is not served as current capability after config revision bump.
        mgr = EnvironmentManager(reg, runner=RecordingRunner(), clock=lambda: 1001.0)
        current_view = mgr.get_snapshot(s2.ref)
        self.assertEqual(current_view.state, "HOLD")  # no snapshot cached for s2 via probe_environment directly
        # Now store s2 through manager and verify revision-specific caching.

    def test_manager_revision_change_invalidates_old_cached_snapshot(self):
        clock = FakeClock(1000.0)
        runner = RecordingRunner([_ok_completed([], healthy_child_payload())])
        mgr = EnvironmentManager(EnvironmentRegistry(), runner=runner, clock=clock)
        rec1 = mgr.register_environment(PROJECT, local_spec(name="v1").to_dict())
        s1 = mgr.probe(rec1.ref)
        self.assertEqual(s1.state, "READY")
        rec2 = mgr.register_environment(PROJECT, local_spec(name="v2").to_dict(), expected_revision=1)
        old_view = mgr.get_snapshot(rec1.ref)
        self.assertEqual(old_view.state, "READY")  # exact historical ref still addressable
        latest_current = mgr.get_snapshot_by_id(PROJECT, "local")
        self.assertEqual(latest_current.state, "HOLD")
        self.assertIn("ENVIRONMENT_NOT_PROBED", latest_current.reasons)
        # Config change requires a fresh probe of the new ref before READY for current.
        self.assertEqual(rec2.ref.revision, 2)

    def test_snapshot_dict_roundtrip_and_json_safety(self):
        reg = EnvironmentRegistry()
        rec = reg.register(local_spec(), expected_revision=None)
        runner = RecordingRunner([_ok_completed([], healthy_child_payload())])
        snap = probe_environment(rec.ref, reg, runner=runner, clock=lambda: 1234.5)
        d = snap.to_dict()
        encoded = canonical(d)
        self.assertEqual(CapabilitySnapshot.from_dict(loads(encoded.decode())), snap)
        self.assertEqual(d["ref"], rec.ref.to_dict())
        self.assertIs(d["training_authorized"], False)
        self.assertIs(d["runnable"], False)


class ProbeArgvAndSubprocessIsolationTests(unittest.TestCase):
    def test_local_probe_argv_and_runner_argv_no_shell(self):
        spec = local_spec(python_executable="/usr/bin/python3")
        argv = build_local_probe_argv(spec)
        self.assertEqual(argv, ["/usr/bin/python3", "-I", "-"])
        self.assertIsInstance(argv, list)

        runner = RecordingRunner([_ok_completed([], healthy_child_payload())])
        reg = EnvironmentRegistry()
        rec = reg.register(spec, expected_revision=None)
        probe_environment(rec.ref, reg, runner=runner, clock=lambda: 100.0)
        call = runner.calls[0]
        self.assertEqual(call["argv"], ["/usr/bin/python3", "-I", "-"])
        self.assertIsInstance(call["input"], bytes)
        self.assertIn(b"_child_collect", call["input"])

    def test_default_probe_runner_uses_shell_false_timeout_and_clean_env(self):
        fake_result = subprocess.CompletedProcess(["x"], 0, stdout=b"{}", stderr=b"")
        with patch("subprocess.run", return_value=fake_result) as run_mock:
            res = default_probe_runner(["python3", "-I", "-"], input=b"print(1)", timeout=12.5)
            self.assertIs(res, fake_result)
        self.assertEqual(run_mock.call_count, 1)
        args, kwargs = run_mock.call_args
        self.assertIsInstance(args[0], list)
        self.assertIs(kwargs.get("shell"), False)
        self.assertEqual(kwargs.get("timeout"), 12.5)
        self.assertEqual(kwargs.get("input"), b"print(1)")
        self.assertFalse(kwargs.get("check", True))
        env = kwargs.get("env")
        if env is not None:
            self.assertNotIn("PYTHONPATH", env)

    def test_default_runner_real_short_local_python_exits_without_gpu(self):
        # Local stdlib-only short process: no torch, no nvidia-smi, no SSH.
        script = b"import sys, json\nsys.stdout.write(json.dumps({'exit_proof': 'ok', 'isolated': sys.flags.isolated}))\n"
        proc = default_probe_runner([sys.executable, "-I", "-"], input=script, timeout=15)
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(data, {"exit_proof": "ok", "isolated": 1})

    def test_api_process_never_imports_torch_across_module_and_fake_probes(self):
        checker = r"""
import sys, json
sys.path.insert(0, sys.argv[1])
assert "torch" not in sys.modules, "torch already loaded before import"
from xmodel_ext.workflow import df13_cuda, environments as env
assert "torch" not in sys.modules, "torch imported by module import"
reg = env.EnvironmentRegistry()
rec = reg.register(env.EnvironmentSpec.local("p1", "local", "local"), expected_revision=None)
class Runner:
    def __init__(self): self.n = 0
    def __call__(self, argv, *, input=None, timeout=None):
        self.n += 1
        if self.n == 1:
            return {"returncode": 0, "stdout": b'{"cpu":{"ok":true,"logical_cores":4},"gpu":{"ok":true,"nvidia_smi_available":true,"torch_installed":true,"torch_cuda_available":true,"cuda_available":true,"device_count":0,"devices":[]},"storage":{"ok":true,"items":[]},"cache":{"ok":true,"items":[]},"driver":{"ok":true},"framework":{"ok":true,"packages":{},"all_required_ok":true}}', "stderr": b""}
        raise RuntimeError("boom")
import subprocess
def runner(argv, *, input=None, timeout=None):
    # Return CompletedProcess with minimal valid-ish child payload
    payload = {"cpu":{"ok":True,"logical_cores":4},"gpu":{"ok":True,"nvidia_smi_available":True,"torch_installed":True,"torch_cuda_available":True,"cuda_available":True,"device_count":0,"devices":[]},"storage":{"ok":True,"items":[]},"cache":{"ok":True,"items":[]},"driver":{"ok":True,"nvidia_smi_available":True},"framework":{"ok":True,"packages":{},"all_required_ok":True}}
    return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload).encode(), stderr=b"")
s1 = env.probe_environment(rec.ref, reg, runner=runner, clock=lambda: 10.0)
assert s1.state == "READY", s1.to_dict()
s2 = env.probe_environment(None, reg, runner=runner)
assert s2.state == "HOLD" and s2.status == "UNKNOWN"
df13_cuda.observe_cuda_subprocess(runner=runner)
assert "torch" not in sys.modules, "torch imported in API process during probes!"
print(json.dumps({"torch_in_sys_modules": "torch" in sys.modules, "s1": s1.state, "s2": s2.state}))
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-c", checker, SRC_ROOT],
            input=b"", stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, shell=False)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        result = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
        self.assertEqual(result, {"torch_in_sys_modules": False, "s1": "READY", "s2": "HOLD"})


class Df13CudaProbeHelperTests(unittest.TestCase):
    def test_nvidia_smi_argv_and_csv_parsing(self):
        argv = df13_cuda.nvidia_smi_query_argv()
        self.assertEqual(argv[0], "nvidia-smi")
        self.assertIn("compute_cap", argv[1])
        self.assertEqual(argv[-1], "--format=csv,noheader,nounits")
        argv_no_cap = df13_cuda.nvidia_smi_query_argv(with_compute_cap=False)
        self.assertNotIn("compute_cap", argv_no_cap[1])
        for bad_bin in ("-q", "nvidia-smi; id", "nvidia smi"):
            with self.assertRaises(ValueError):
                df13_cuda.nvidia_smi_query_argv(bad_bin)

        csv_text = (
            '0, GPU-aaaa-bbbb, Tesla V100S-PCIE-16GB, 550.54.15, 16384, 15000, 7.0\n'
            '1, GPU-cccc-dddd, NVIDIA RTX 3090, 550.54.15, 24576, [N/A], [N/A]\n'
        )
        rows = df13_cuda.parse_nvidia_smi_csv(csv_text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["index"], 0)
        self.assertEqual(rows[0]["uuid"], "GPU-aaaa-bbbb")
        self.assertEqual(rows[0]["total_memory_bytes"], 16384 * 1024 * 1024)
        self.assertEqual(rows[0]["free_memory_bytes"], 15000 * 1024 * 1024)
        self.assertEqual(rows[0]["capability"], [7, 0])
        self.assertEqual(rows[1]["name"], "NVIDIA RTX 3090")
        self.assertIsNone(rows[1]["free_memory_bytes"])
        self.assertIsNone(rows[1]["capability"])
        self.assertEqual(df13_cuda.parse_nvidia_smi_csv(""), [])

        header = df13_cuda.parse_nvidia_smi_header(
            "| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.4 |")
        self.assertEqual(header, {"driver_version": "550.54.15", "cuda_version": "12.4"})

    def test_df13_observe_cuda_subprocess_fake_runner_no_parent_torch(self):
        payload = {
            "nvidia_smi_available": True, "driver_version": "550.54.15", "cuda_driver_version": "12.4",
            "torch_installed": True, "torch_version": "2.10.0", "cuda_version": "12.6",
            "cuda_available": True, "device_count": 1,
            "devices": [{"index": 0, "uuid": "GPU-xyz", "name": "Tesla V100S-PCIE-16GB",
                         "capability": [7, 0], "total_memory_bytes": 17179869184, "free_memory_bytes": 15000000000}],
        }
        calls = []

        def fake_runner(argv, *, input=None, timeout=None):
            calls.append((argv, input, timeout))
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload).encode(), stderr=b"")

        before = "torch" in sys.modules
        out = df13_cuda.observe_cuda_subprocess(runner=fake_runner)
        self.assertEqual("torch" in sys.modules, before)
        self.assertIs(out["cuda_available"], True)
        self.assertEqual(out["devices"][0]["uuid"], "GPU-xyz")
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(calls[0][0][1:], ["-I", "-"])
        self.assertIsInstance(calls[0][1], bytes)


class ChildProbeScriptLogicTests(unittest.TestCase):
    """Execute the real generated child script in-process with fake smi/torch."""

    def _run_child_script(self, *, smi_csv=None, smi_header="", smi_rc=0, torch_module="missing"):
        config = {
            "nvidia_smi_query_cap_argv": df13_cuda.nvidia_smi_query_argv(),
            "nvidia_smi_query_plain_argv": df13_cuda.nvidia_smi_query_argv(with_compute_cap=False),
            "nvidia_smi_header_argv": ["nvidia-smi"],
            "storage_paths": [{"role": "workspace", "path": os.getcwd()}],
            "cache_paths": [],
            "dependencies": df13_cuda.NATIVE_DEPENDENCIES,
            "probe_torch": True,
        }
        script = build_environment_probe_script(config)
        smi_csv_bytes = (smi_csv or "").encode("utf-8")
        smi_header_bytes = (smi_header or "").encode("utf-8")

        def fake_run(argv, **kwargs):
            self.assertFalse(kwargs.get("shell", False))
            if "--query-gpu=" + ",".join(df13_cuda.NVIDIA_SMI_QUERY_FIELDS) in argv or any("compute_cap" in a for a in argv):
                return subprocess.CompletedProcess(argv, smi_rc, stdout=smi_csv_bytes, stderr=b"smi failed")
            return subprocess.CompletedProcess(argv, smi_rc, stdout=smi_header_bytes, stderr=b"smi failed")

        fake_props = type("Props", (), {"name": "Tesla V100S-PCIE-16GB", "major": 7, "minor": 0, "total_memory": 17179869184})

        class FakeCuda:
            @staticmethod
            def is_available():
                return torch_module != "cpu_only"

            @staticmethod
            def device_count():
                return 1 if torch_module != "cpu_only" else 0

            @staticmethod
            def get_device_properties(index):
                return fake_props()

            @staticmethod
            def mem_get_info(index):
                return (15000000000, 17179869184)

        class FakeTorch:
            __version__ = "2.10.0"
            version = type("V", (), {"cuda": "12.6"})()
            cuda = FakeCuda()

        real_import_module = __import__("importlib").import_module

        def fake_import_module(name, package=None):
            if name == "torch":
                if torch_module == "missing":
                    raise ImportError("no torch")
                if torch_module == "cpu_only":
                    mod = type("FakeCpuTorch", (), {"__version__": "2.10.0+cpu", "version": type("V", (), {"cuda": None})()})()
                    mod.cuda = type("C", (), {"is_available": staticmethod(lambda: False), "device_count": staticmethod(lambda: 0)})()
                    return mod
                return FakeTorch()
            return real_import_module(name, package)

        buf = io.StringIO()
        with patch("subprocess.run", side_effect=fake_run), \
             patch("importlib.import_module", side_effect=fake_import_module), \
             patch("importlib.metadata.version", side_effect=lambda name: (_ for _ in ()).throw(Exception("missing pkg"))), \
             redirect_stdout(buf):
            exec(script, {"__name__": "__r6_child_probe__"})
        return json.loads(buf.getvalue())

    def test_child_script_merges_nvidia_smi_uuid_and_torch_capability(self):
        result = self._run_child_script(
            smi_csv="0, GPU-real-uuid-1, Tesla V100S-PCIE-16GB, 550.54.15, 16384, 15000, 7.0\n",
            smi_header="| NVIDIA-SMI 550.54.15 Driver Version: 550.54.15 CUDA Version: 12.4 |",
            smi_rc=0, torch_module="gpu")
        self.assertTrue(result["gpu"]["cuda_available"])
        self.assertEqual(result["gpu"]["device_count"], 1)
        dev = result["gpu"]["devices"][0]
        self.assertEqual(dev["uuid"], "GPU-real-uuid-1")
        self.assertEqual(dev["capability"], [7, 0])
        self.assertEqual(dev["total_memory_bytes"], 16384 * 1024 * 1024)
        self.assertEqual(result["driver"]["cuda_driver_version"], "12.4")
        self.assertIsInstance(result["cpu"]["logical_cores"], int)
        self.assertTrue(result["storage"]["items"][0]["exists"])
        self.assertIn("torch", result["framework"]["packages"])

    def test_child_script_handles_missing_nvidia_smi_and_cpu_only_torch(self):
        result = self._run_child_script(smi_rc=1, smi_csv="", smi_header="", torch_module="cpu_only")
        self.assertFalse(result["gpu"]["cuda_available"])
        self.assertFalse(result["gpu"]["torch_cuda_available"])
        self.assertIsNone(result["driver"]["nvidia_driver_version"])


class RouteAndGateIntegrationTests(unittest.TestCase):
    def test_probe_for_route_body_shapes_and_project_binding(self):
        runner = RecordingRunner([
            _ok_completed([], healthy_child_payload()),
            _ok_completed([], healthy_child_payload()),
        ])
        mgr = EnvironmentManager(EnvironmentRegistry(), runner=runner, clock=FakeClock(1000.0))
        rec = mgr.register_environment(PROJECT, local_spec().to_dict())
        runner.calls.clear()
        runner.outcomes.clear()
        runner.push(_ok_completed([], healthy_child_payload()))
        s1 = mgr.probe_for_route(PROJECT, "local", {})  # empty body -> current ref
        self.assertEqual(s1.state, "READY")
        self.assertEqual(s1.ref, rec.ref.to_dict())
        runner.push(_ok_completed([], healthy_child_payload()))
        s2 = mgr.probe_for_route(PROJECT, "local", {"ref": rec.ref.to_dict()})
        self.assertEqual(s2.state, "READY")
        # {"ref": ...} wrapper also accepted on direct probe.
        runner.push(_ok_completed([], healthy_child_payload()))
        s3 = mgr.probe({"ref": rec.ref.to_dict()})
        self.assertEqual(s3.state, "READY")

        before = len(runner.calls)
        with self.assertRaises(StateConflict):
            mgr.probe_for_route(PROJECT, "local", {"ref": EnvironmentRef(OTHER_PROJECT, "environment", "local", 1, rec.ref.digest).to_dict()})
        with self.assertRaises(KeyError):
            mgr.probe_for_route(OTHER_PROJECT, "local", None)
        with self.assertRaises(KeyError):
            mgr.probe_for_route(PROJECT, "missing-env", {})
        self.assertEqual(len(runner.calls), before, "route/ref mismatch must fail before spawning subprocess")

    def test_require_fresh_capability_gate(self):
        mgr = EnvironmentManager(EnvironmentRegistry(), runner=RecordingRunner([_ok_completed([], healthy_child_payload())]), clock=FakeClock(100.0))
        rec = mgr.register_environment(PROJECT, local_spec().to_dict())
        fresh = mgr.probe(rec.ref, now=100.0, ttl_seconds=30.0)
        gate = require_fresh_capability(fresh, now=120.0)
        self.assertEqual(gate["capability_digest"], fresh.capability_digest)
        self.assertIs(gate["training_authorized"], False)
        with self.assertRaises(StateConflict):
            require_fresh_capability(fresh, now=131.0)
        with self.assertRaises(StateConflict):
            require_fresh_capability(None, now=100.0)

    def test_local_python_path_with_spaces_list_argv(self):
        spec = local_spec(python_executable="C:/Program Files/Python312/python.exe")
        self.assertEqual(build_local_probe_argv(spec), ["C:/Program Files/Python312/python.exe", "-I", "-"])
        for bad in ("-u", "python -c import_os", "python&&id"):
            with self.assertRaises(ContractError):
                local_spec(python_executable=bad)

    def test_df13_cuda_probe_script_end_to_end_with_fake_runner(self):
        import types
        smi_csv = b"0, GPU-abc-999, Tesla V100S-PCIE-16GB, 550.54.15, 16384, 15000, 7.0\n"
        smi_banner = b"| NVIDIA-SMI 550.54.15 Driver Version: 550.54.15 CUDA Version: 12.4 |"
        fake_props = types.SimpleNamespace(name="Tesla V100S-PCIE-16GB", major=7, minor=0, total_memory=17179869184)
        fake_torch = types.SimpleNamespace(
            __version__="2.10.0", version=types.SimpleNamespace(cuda="12.6"),
            cuda=types.SimpleNamespace(
                is_available=lambda: True, device_count=lambda: 1,
                get_device_properties=lambda i: fake_props, mem_get_info=lambda i: (15000000000, 17179869184)))

        def fake_run(argv, **kwargs):
            if any("--query-gpu" in str(a) for a in argv):
                return subprocess.CompletedProcess(argv, 0, stdout=smi_csv, stderr=b"")
            return subprocess.CompletedProcess(argv, 0, stdout=smi_banner, stderr=b"")

        def exec_runner(argv, *, input=None, timeout=None):
            buf = io.StringIO()
            with patch("subprocess.run", side_effect=fake_run), \
                 patch("importlib.import_module", side_effect=lambda name, p=None: fake_torch if name == "torch" else __import__(name)), \
                 redirect_stdout(buf):
                exec(input.decode("utf-8"), {"__name__": "__cuda_child__"})
            return subprocess.CompletedProcess(argv, 0, stdout=buf.getvalue().encode("utf-8"), stderr=b"")

        torch_before = "torch" in sys.modules
        out = df13_cuda.observe_cuda_subprocess(runner=exec_runner)
        self.assertEqual("torch" in sys.modules, torch_before)
        self.assertEqual(out["state"], "READY")
        self.assertIs(out["cuda_available"], True)
        self.assertIs(out["training_authorized"], False)
        self.assertEqual(out["driver_version"], "550.54.15")
        self.assertEqual(out["cuda_driver_version"], "12.4")
        self.assertEqual(out["devices"][0]["uuid"], "GPU-abc-999")
        self.assertEqual(out["devices"][0]["capability"], [7, 0])
        self.assertEqual(out["returncode"], 0)


class PersistentEnvironmentSnapshotIntegrityTests(unittest.TestCase):
    def test_snapshot_read_rejects_noncanonical_and_cross_identity_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "workspace.sqlite3")
            pid = store.create_project("Project", "translation")["id"]
            registry = PersistentEnvironmentRegistry(store)
            record = registry.register(local_spec(pid=pid))
            snap = CapabilitySnapshot(
                pid, "local", "local", "HOLD", "UNKNOWN", "UNKNOWN", None,
                1000.0, 60.0, True, None, ref=record.ref.to_dict(),
            )
            registry.save_snapshot(snap)
            self.assertEqual(registry._snapshot_for_ref(record.ref).to_dict(), snap.to_dict())
            path = store.path
            with closing(sqlite3.connect(path)) as db:
                changed = db.execute(
                    "UPDATE environment_snapshots SET snapshot_json=? WHERE project_id=? AND id=? AND digest=?",
                    (json.dumps(snap.to_dict(), ensure_ascii=False, indent=2),
                     pid, "local", record.ref.digest),
                )
                self.assertEqual(changed.rowcount, 1)
                db.commit()
            with self.assertRaises(ContractError):
                registry._snapshot_for_ref(record.ref)
            registry.save_snapshot(snap)
            with closing(sqlite3.connect(path)) as db:
                changed = {**snap.to_dict(), "ref": {**record.ref.to_dict(), "digest": "0" * 64}}
                db.execute(
                    "UPDATE environment_snapshots SET snapshot_json=? WHERE project_id=? AND id=? AND digest=?",
                    (canonical(changed).decode(), pid, "local", record.ref.digest),
                )
                db.commit()
            with self.assertRaises(ContractError):
                registry._snapshot_for_ref(record.ref)


if __name__ == "__main__":
    unittest.main()
