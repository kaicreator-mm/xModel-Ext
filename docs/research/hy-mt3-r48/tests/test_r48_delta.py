import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

import common as C  # noqa: E402
import handlers_r48 as H48  # noqa: E402
import scheduler as S  # noqa: E402
import recover as R  # noqa: E402


def _scheme_results():
    return {
        "causal": {"kind": "rank_selection", "seeds": [47, 83, 131], "shortlist_passes": True,
                   "per_seed": {str(s): {"zh_my_diff": 0.02} for s in (47, 83, 131)}},
        "circuit": {"kind": "rank_selection", "seeds": [47, 83, 131], "shortlist_passes": True,
                    "per_seed": {str(s): {"zh_my_diff": 0.02} for s in (47, 83, 131)}},
        "gradient": {"kind": "rank_selection", "seeds": [47, 83, 131], "shortlist_passes": True,
                     "per_seed": {str(s): {"zh_my_diff": 0.03} for s in (47, 83, 131)}},
        "uniform": {"kind": "simple_control", "seeds": [47, 83, 131], "shortlist_passes": False,
                    "per_seed": {str(s): {"zh_my_diff": 0.0} for s in (47, 83, 131)}},
        "random": {"kind": "simple_control", "seeds": [47, 83, 131], "shortlist_passes": False,
                   "per_seed": {str(s): {"zh_my_diff": 0.0} for s in (47, 83, 131)}},
        "language_mask": {"kind": "language_mask", "seeds": [47, 83, 131], "shortlist_passes": True,
                          "per_seed": {str(s): {"zh_my_diff": 0.02} for s in (47, 83, 131)}},
        "random_mask": {"kind": "simple_control", "seeds": [47, 83, 131], "shortlist_passes": False,
                        "per_seed": {str(s): {"zh_my_diff": 0.0} for s in (47, 83, 131)}},
    }


def _all_seeds(diff, lo=None):
    lo = diff - 0.01 if lo is None else lo
    return {str(s): {"diff": diff, "ci95": [lo, diff + 0.01]} for s in (47, 83, 131)}


class TestMechanismGainGate(unittest.TestCase):
    def test_gradient_win_does_not_count_as_mechanism_win(self):
        sr = _scheme_results()
        # causal/circuit beat uniform+random but NOT gradient; gradient beats both simple controls
        for arm in ("causal", "circuit"):
            sr[arm]["vs_controls"] = {
                "uniform": {"per_seed": _all_seeds(0.02)},
                "random": {"per_seed": _all_seeds(0.02)},
                "gradient": {"per_seed": _all_seeds(-0.01, -0.02)},
            }
        sr["gradient"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.03)},
            "random": {"per_seed": _all_seeds(0.03)},
        }
        sr["language_mask"]["vs_controls"] = {"random_mask": {"per_seed": _all_seeds(-0.01)}}
        v = H48.finalize_gate48_verdicts(sr)
        self.assertTrue(v["gradient_supported"])
        self.assertTrue(v["adaptive_rank_supported"])
        self.assertFalse(v["causal_supported"])
        self.assertFalse(v["circuit_supported"])
        self.assertFalse(v["mechanism_incremental_gain"])
        self.assertFalse(v["language_supported"])

    def test_missing_matched_control_seed_never_grants_mechanism_gain(self):
        sr = _scheme_results()
        partial = {str(s): {"diff": 0.02, "ci95": [0.01, 0.03]} for s in (47, 83)}
        for arm in ("causal", "circuit"):
            sr[arm]["vs_controls"] = {
                "uniform": {"per_seed": _all_seeds(0.02)},
                "random": {"per_seed": _all_seeds(0.02)},
                "gradient": {"per_seed": partial},  # seed 131 missing
            }
        sr["gradient"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.03)},
            "random": {"per_seed": _all_seeds(0.03)},
        }
        sr["language_mask"]["vs_controls"] = {"random_mask": {"per_seed": partial}}
        v = H48.finalize_gate48_verdicts(sr)
        self.assertFalse(v["causal_supported"])
        self.assertFalse(v["circuit_supported"])
        self.assertFalse(v["mechanism_incremental_gain"])
        self.assertFalse(v["language_supported"])
        self.assertEqual(sr["causal"]["vs_controls"]["gradient"]["missing_seeds"], [131])
        self.assertEqual(sr["causal"]["vs_controls"]["gradient"]["reason"], "missing_matched_three_seeds")
        self.assertEqual(sr["language_mask"]["vs_controls"]["random_mask"]["missing_seeds"], [131])

    def test_causal_beating_all_three_matched_controls_grants_mechanism_gain(self):
        sr = _scheme_results()
        sr["causal"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.02)},
            "random": {"per_seed": _all_seeds(0.015)},
            "gradient": {"per_seed": _all_seeds(0.005, 0.001)},
        }
        sr["gradient"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.03)},
            "random": {"per_seed": _all_seeds(0.03)},
        }
        sr["circuit"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.02)},
            "random": {"per_seed": _all_seeds(0.02)},
            "gradient": {"per_seed": _all_seeds(0.001, -0.001)},  # CI includes 0 -> not beat
        }
        sr["language_mask"]["vs_controls"] = {"random_mask": {"per_seed": _all_seeds(0.02)}}
        v = H48.finalize_gate48_verdicts(sr)
        self.assertTrue(v["causal_supported"])
        self.assertFalse(v["circuit_supported"])
        self.assertTrue(v["mechanism_incremental_gain"])
        self.assertTrue(v["adaptive_rank_supported"])
        self.assertTrue(v["gradient_supported"])
        self.assertTrue(v["language_supported"])

    def test_shortlist_failure_cannot_be_rescued_by_controls(self):
        sr = _scheme_results()
        sr["causal"]["shortlist_passes"] = False
        sr["causal"]["vs_controls"] = {
            "uniform": {"per_seed": _all_seeds(0.02)},
            "random": {"per_seed": _all_seeds(0.02)},
            "gradient": {"per_seed": _all_seeds(0.02)},
        }
        sr["gradient"]["vs_controls"] = {"uniform": {"per_seed": _all_seeds(0.0)},
                                         "random": {"per_seed": _all_seeds(0.0)}}
        sr["circuit"]["vs_controls"] = {}
        sr["language_mask"]["vs_controls"] = {}
        v = H48.finalize_gate48_verdicts(sr)
        self.assertFalse(v["causal_supported"])
        self.assertFalse(v["mechanism_incremental_gain"])
        self.assertFalse(v["gradient_supported"])


class TestG07SeedExpansion(unittest.TestCase):
    def _rec(self, zh, my=0.0, crit=0):
        return {"status": "DONE", "scores": {
            "zh-my": {"paired_diff_vs_base": {"mean": zh}, "new_critical_count": crit},
            "my-zh": {"paired_diff_vs_base": {"mean": my}},
        }}

    def test_causal_candidate_brings_uniform_random_gradient_controls(self):
        seed47 = {
            "causal": self._rec(0.02), "circuit": self._rec(-0.01),
            "gradient": self._rec(0.03), "uniform": self._rec(0.0),
            "random": self._rec(0.0), "language_mask": self._rec(0.02),
            "random_mask": self._rec(0.0),
        }
        candidates, extra = H48.select_extra_seed_arms(seed47)
        self.assertEqual(candidates, ["causal", "gradient", "language_mask"])
        for arm in ("causal", "uniform", "random", "gradient", "language_mask", "random_mask"):
            self.assertIn(arm, extra)
        self.assertNotIn("circuit", extra)

    def test_no_candidate_no_extra_runs(self):
        seed47 = {a: self._rec(-0.01) for a in
                  ("causal", "circuit", "gradient", "uniform", "random", "language_mask", "random_mask")}
        candidates, extra = H48.select_extra_seed_arms(seed47)
        self.assertEqual(candidates, [])
        self.assertEqual(extra, [])

    def test_nonpositive_other_direction_or_new_critical_excluded(self):
        seed47 = {a: self._rec(0.0) for a in
                  ("causal", "circuit", "gradient", "uniform", "random", "language_mask", "random_mask")}
        seed47["causal"] = self._rec(0.02, my=-0.006)
        seed47["circuit"] = self._rec(0.02, crit=1)
        candidates, extra = H48.select_extra_seed_arms(seed47)
        self.assertEqual(candidates, [])
        self.assertEqual(extra, [])


class TestInitIdentity(unittest.TestCase):
    def test_digest_reproducible_and_order_independent(self):
        items = [("b", (2, 2), "float32", b"2222"), ("a", (1, 3), "float32", b"111")]
        d1, n1, _ = C.lora_init_digest(items)
        d2, n2, _ = C.lora_init_digest(list(reversed(items)))
        self.assertEqual(d1, d2)
        self.assertEqual((n1, n2), (2, 2))
        d3, _, _ = C.lora_init_digest([("a", (1, 3), "float32", b"112"), items[0]])
        self.assertNotEqual(d1, d3)

    def test_validate_rejects_missing_or_unseeded_record(self):
        spec = H48.UNIFORM_SPEC
        self.assertFalse(C.validate_init_identity(None, 47, spec)["ok"])
        good = C.make_init_identity(47, spec, [("p", (2, 2), "float32", b"abcd")], total_params=8)
        self.assertTrue(C.validate_init_identity(good, 47, spec)["ok"])
        self.assertFalse(C.validate_init_identity(good, 83, spec)["ok"])
        bad = {**good, "seeded_before_lora": False}
        self.assertFalse(C.validate_init_identity(bad, 47, spec)["ok"])
        bad2 = {**good, "method": "seed after get_peft_model"}
        self.assertFalse(C.validate_init_identity(bad2, 47, spec)["ok"])

    def test_existing_uniform_adapter_without_identity_is_flagged_for_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            adir = Path(tmp) / "adapter"
            adir.mkdir()
            (adir / "adapter_model.safetensors").write_bytes(b"old-unseeded-adapter")
            audit = H48.audit_uniform_adapter_init(adir)
            self.assertFalse(audit["ok"])
            self.assertEqual(audit["affected_arm"], "uniform|seed47")
            self.assertIn("init_identity_missing", audit["problems"])
            rec = C.make_init_identity(47, H48.UNIFORM_SPEC, [("p", (2, 2), "float32", b"abcd")], total_params=8)
            C.write_json_atomic(adir / "init_identity.json", rec)
            audit2 = H48.audit_uniform_adapter_init(adir)
            self.assertTrue(audit2["ok"])
            self.assertIsNone(audit2["affected_arm"])

    def test_r48g06_g07_seed_before_lora_build_and_record_identity(self):
        for fn in (H48.task_R48G06, H48.task_R48G07):
            src = inspect.getsource(fn)
            self.assertIn("build_lora_model", src)
            self.assertIn("seed=", src)
            self.assertIn("init_identity", src)
        src6 = inspect.getsource(H48.task_R48G06)
        self.assertIn("T.seed_before_lora(seed)", src6)
        self.assertLess(src6.index("T.seed_before_lora(seed)"), src6.index("T.build_lora_model"))
        src7 = inspect.getsource(H48.task_R48G07)
        self.assertIn("torch.manual_seed(int(seed))", src7)
        self.assertLess(src7.index("torch.manual_seed(int(seed))"), src7.index("T.build_lora_model"))
        self.assertIn("validate_init_identity", src7)

    def test_build_lora_model_seeded_init_is_reproducible_with_fake_peft(self):
        events = []
        state = {"seed": 0}

        class FakeTensorData:
            def __init__(self, raw, shape):
                self.raw = raw
                self.shape = shape
                self.dtype = "float32"
            def float(self): return self
            def detach(self): return self
            def cpu(self): return self
            def contiguous(self): return self
            def numpy(self): return types.SimpleNamespace(tobytes=lambda: self.raw)
            def tobytes(self): return self.raw

        class FakeParam:
            def __init__(self, raw, shape):
                self.data = FakeTensorData(raw, shape)
                self.shape = shape
                self.dtype = "float32"
                self.requires_grad = False
            def requires_grad_(self, flag):
                self.requires_grad = bool(flag)
                return self
            def numel(self):
                return int(self.shape[0] * self.shape[1])
            def detach(self):
                return self.data

        def fake_stream(nbytes):
            st = state["seed"] or 12345
            out = bytearray()
            for _ in range(nbytes):
                st = (1103515245 * st + 12345) & 0x7FFFFFFF
                out.append(st & 0xFF)
            state["seed"] = st
            return bytes(out)

        class FakeBase:
            def __init__(self):
                self.config = types.SimpleNamespace(use_cache=True)
            def gradient_checkpointing_enable(self, **kw): pass
            def enable_input_require_grads(self): pass
            def requires_grad_(self, flag): pass

        class FakePeft:
            def __init__(self, base, lconf):
                self.config = base.config
                self.params = []
                for i, (key, rank) in enumerate(sorted(lconf.rank_pattern.items())):
                    name = f"base_model.model.{key}.lora_A.weight"
                    self.params.append((name, FakeParam(fake_stream(4), (int(rank), 2))))
            def named_parameters(self):
                return list(self.params)

        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = type("Module", (), {})
        nn_mod.Parameter = object
        F_mod = types.ModuleType("torch.nn.functional")
        nn_mod.functional = F_mod
        torch_mod.nn = nn_mod
        torch_mod.float16 = "float16"

        def manual_seed(s):
            state["seed"] = int(s)
            events.append(("manual_seed", int(s), len(events)))
            return s
        torch_mod.manual_seed = manual_seed
        torch_mod.cuda = types.SimpleNamespace(manual_seed_all=lambda s: events.append(("cuda_seed", int(s))))

        transformers = types.ModuleType("transformers")
        class AutoTokenizer:
            @staticmethod
            def from_pretrained(*a, **k):
                return object()
        class AutoModelForCausalLM:
            @staticmethod
            def from_pretrained(*a, **k):
                return FakeBase()
        transformers.AutoTokenizer = AutoTokenizer
        transformers.AutoModelForCausalLM = AutoModelForCausalLM

        peft = types.ModuleType("peft")
        class LoraConfig:
            def __init__(self, **kw):
                self.__dict__.update(kw)
        def get_peft_model(base, lconf):
            events.append(("get_peft_model", len(events)))
            return FakePeft(base, lconf)
        peft.LoraConfig = LoraConfig
        peft.get_peft_model = get_peft_model

        names = ["torch", "torch.nn", "torch.nn.functional", "transformers", "peft"]
        saved = {n: sys.modules.get(n) for n in names}
        saved_tl = sys.modules.get("trainlib")
        try:
            sys.modules["torch"] = torch_mod
            sys.modules["torch.nn"] = nn_mod
            sys.modules["torch.nn.functional"] = F_mod
            sys.modules["transformers"] = transformers
            sys.modules["peft"] = peft
            sys.modules.pop("trainlib", None)
            import trainlib as T
            events.clear()
            m1 = T.build_lora_model(H48.UNIFORM_SPEC, seed=47)
            m2 = T.build_lora_model(H48.UNIFORM_SPEC, seed=47)
            m3 = T.build_lora_model(H48.UNIFORM_SPEC, seed=83)
            m4 = T.build_lora_model(H48.UNIFORM_SPEC)
            id1, id2, id3, id4 = [m[3].get("init_identity") for m in (m1, m2, m3, m4)]
            self.assertEqual(id1["digest"], id2["digest"])
            self.assertEqual(id1["seed"], 47)
            self.assertTrue(C.validate_init_identity(id1, 47, H48.UNIFORM_SPEC)["ok"])
            self.assertNotEqual(id1["digest"], id3["digest"])
            self.assertIsNone(id4)
            # every seeded build fires manual_seed BEFORE get_peft_model
            seed_idx = [i for i, e in enumerate(events) if e[0] == "manual_seed"]
            peft_idx = [i for i, e in enumerate(events) if e[0] == "get_peft_model"]
            self.assertEqual(len(seed_idx), 3)
            self.assertEqual(len(peft_idx), 4)
            self.assertLess(seed_idx[0], peft_idx[0])
            self.assertLess(seed_idx[1], peft_idx[1])
            self.assertLess(seed_idx[2], peft_idx[2])
        finally:
            for n in names:
                if saved[n] is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = saved[n]
            if saved_tl is None:
                sys.modules.pop("trainlib", None)
            else:
                sys.modules["trainlib"] = saved_tl


class TestSchedulerRecoveryDelta(unittest.TestCase):
    def _write(self, root, rel, obj):
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def test_orphan_running_result_adopted_on_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps({"schema": 1, "queues": {"Q": ["R49G01"]},
                                       "tasks": [{"id": "R49G01", "queue": "GPU", "depends": [], "gate": "always"}]}))
            adir = root / "tasks" / "R49G01" / "attempt-2"
            self._write(root, "state.json", {
                "schema": S.SCHEMA, "root": str(root), "tasks": {
                    "R49G01": {"status": "RUNNING", "attempt": 2, "pid": 99999999,
                               "attempt_dir": str(adir), "updated": "x"}}})
            self._write(adir, "result.json", {
                "task": "R49G01", "status": "DONE", "attempt": 2, "note": "completed at boundary",
                "metrics": {"m": 1}, "artifacts": {"a": "b"}, "duration_s": 10.0, "pid": 99999999,
                "time_utc": "2027-01-01T20:00:00Z"})
            sch = S.Scheduler(root, dag, Path(tmp) / "runner.py")
            rec = sch.state["tasks"]["R49G01"]
            self.assertEqual(rec["status"], "DONE")
            self.assertTrue(rec.get("adopted_orphan_result"))
            self.assertEqual(rec["note"], "completed at boundary")
            rcpt = json.loads((root / "receipts" / "R49G01.json").read_text())
            self.assertEqual(rcpt["status"], "DONE")
            self.assertTrue(rcpt["adopted_orphan_result"])

    def test_reconcile_orphans_adopts_result_mid_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps({"schema": 1, "queues": {"Q": ["R49G01"]},
                                       "tasks": [{"id": "R49G01", "queue": "GPU", "depends": [], "gate": "always"}]}))
            adir = root / "tasks" / "R49G01" / "attempt-2"
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
            try:
                self._write(root, "state.json", {
                    "schema": S.SCHEMA, "root": str(root), "tasks": {
                        "R49G01": {"status": "RUNNING", "attempt": 2, "pid": child.pid,
                                   "attempt_dir": str(adir), "updated": "x"}}})
                sch = S.Scheduler(root, dag, Path(tmp) / "runner.py")
                self.assertEqual(sch.state["tasks"]["R49G01"]["status"], "RUNNING")
                child.wait(timeout=5)
                self._write(adir, "result.json", {
                    "task": "R49G01", "status": "DONE", "attempt": 2, "note": "orphan done",
                    "metrics": {}, "artifacts": {}, "duration_s": 5.0, "pid": child.pid,
                    "time_utc": "2027-01-01T20:30:00Z"})
                self.assertTrue(sch.reconcile_orphans())
                self.assertEqual(sch.state["tasks"]["R49G01"]["status"], "DONE")
                self.assertTrue((root / "receipts" / "R49G01.json").is_file())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_takeover_running_does_not_wait_for_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
            try:
                self._write(root, "state.json", {"schema": S.SCHEMA,
                                                 "tasks": {"T1": {"status": "RUNNING", "pid": child.pid}}})
                t0 = time.time()
                report = R.stop_scheduler_at_boundary(
                    0, root / "state.json", timeout_s=10, poll_s=0.05,
                    kill_fn=lambda pid, sig: None, alive_fn=lambda pid: pid == child.pid and child.poll() is None,
                    wait_children=False)
                self.assertLess(time.time() - t0, 1.5)
                self.assertIsNone(child.poll())
                self.assertEqual([e["event"] for e in report["events"]],
                                 ["takeover_while_running"])
                self.assertIn("T1", report["waited_children"])
            finally:
                child.kill()
                child.wait(timeout=5)

    def test_reset_tasks_multiple_archives_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            dag = Path(tmp) / "dag.json"
            tasks = [{"id": t, "queue": "CPU", "depends": [], "gate": "always"} for t in ("T1", "T2", "T3")]
            dag.write_text(json.dumps({"schema": 1, "queues": {"Q": ["T1", "T2", "T3"]}, "tasks": tasks}))
            self._write(root, "state.json", {"schema": S.SCHEMA, "root": str(root), "tasks": {
                "T1": {"status": "FAILED", "attempt": 1}, "T2": {"status": "FAILED", "attempt": 2},
                "T3": {"status": "DONE", "attempt": 1}}})
            for t, a in (("T1", 1), ("T2", 2)):
                self._write(root, f"receipts/{t}.json", {"task": t, "status": "FAILED", "attempt": a})
            rc = S.main(["--root", str(root), "--dag", str(dag), "--runner", str(Path(tmp) / "r.py"),
                         "--reset-tasks", "T1,T2"])
            self.assertEqual(rc, 0)
            st = json.loads((root / "state.json").read_text())["tasks"]
            self.assertEqual((st["T1"]["status"], st["T1"]["attempt"]), ("PENDING", 2))
            self.assertEqual((st["T2"]["status"], st["T2"]["attempt"]), ("PENDING", 3))
            self.assertTrue((root / "receipts" / "T1.before-reset-attempt-1.json").is_file())
            self.assertTrue((root / "receipts" / "T2.before-reset-attempt-2.json").is_file())
            self.assertFalse((root / "receipts" / "T1.json").exists())
            # terminal DONE is refused
            rc2 = S.main(["--root", str(root), "--dag", str(dag), "--runner", str(Path(tmp) / "r.py"),
                          "--reset-tasks", "T3"])
            self.assertEqual(rc2, 2)

    def test_manifest_gate_requires_structural_binding_not_boolean(self):
        manifest = {
            "schema": "hy-mt3-r48-a100-handoff-manifest-v1", "task": "A100",
            "r47_result_ref": "refs/heads/docs/hy-mt3-r47-results",
            "r47_result_sha": "a" * 40,
            "final_json": {"path": "/x/final.json", "sha256": "b" * 64, "git_blob_oid": "c" * 40},
            "remote": {"transport": "github-api-gh", "commit_sha": "a" * 40, "remote_sha": "a" * 40,
                       "commit_tree_sha": "d" * 40, "final_path": "docs/research/hy-mt3-r47-20/final.json",
                       "final_git_blob_oid": "c" * 40, "final_sha256": "b" * 64,
                       "final_git_blob_size": 10, "observed_at_utc": "2027-01-01T00:00:00Z"},
            "archives": [{"stage": s, "sha256": "e" * 64, "member_digests": {"p": "f" * 64}}
                         for s in ("a77_80", "a81_84", "a85_88", "a89_92", "a93_96", "a97_100")],
        }
        self.assertEqual(S.handoff_manifest_ready(manifest), (True, "manifest_binding_ok"))
        bad = {**manifest, "remote": {"ok": True}}
        self.assertFalse(S.handoff_manifest_ready(bad)[0])
        bad2 = json.loads(json.dumps(manifest)); bad2["archives"] = bad2["archives"][:5]
        self.assertFalse(S.handoff_manifest_ready(bad2)[0])

    def test_safe_boundary_waits_for_running_child_and_kills_old_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            self._write(root, "state.json", {"tasks": {"T1": {"status": "RUNNING", "pid": 0}},
                                             "schema": S.SCHEMA})
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.4)"])
            fake_sched = subprocess.Popen([sys.executable, "-c",
                                           "import os,sys,time; time.sleep(30) if 'scheduler.py' in ' '.join(sys.argv) else time.sleep(30)"])
            try:
                self._write(root, "state.json", {"tasks": {"T1": {"status": "RUNNING", "pid": child.pid}},
                                                 "schema": S.SCHEMA})

                def alive(pid):
                    if pid == child.pid:
                        return child.poll() is None
                    if pid == fake_sched.pid:
                        return fake_sched.poll() is None
                    return False

                def kill(pid, sig):
                    if pid == fake_sched.pid:
                        if R.SIGSTOP is not None and sig == R.SIGSTOP:
                            os.kill(pid, sig)
                        else:
                            fake_sched.kill()

                t0 = time.time()
                report = R.stop_scheduler_at_boundary(
                    fake_sched.pid, root / "state.json", timeout_s=10, poll_s=0.05,
                    kill_fn=kill, alive_fn=alive)
                elapsed = time.time() - t0
                self.assertGreaterEqual(elapsed, 0.25)
                child.wait(timeout=5)
                # fake_sched was SIGSTOPped then SIGKILLed (or killed on Windows)
                fake_sched.wait(timeout=5)
                self.assertIsNotNone(fake_sched.poll())
                self.assertIn("T1", report["waited_children"])
                events = [e["event"] for e in report["events"]]
                if R.SIGSTOP is not None:
                    self.assertEqual(events[:1], ["scheduler_sigstop"])
                else:
                    self.assertEqual(events[:1], ["scheduler_pause_not_supported"])
                self.assertIn("boundary_children_finished", events)
                self.assertIn("scheduler_killed_at_boundary", events)
            finally:
                for p in (child, fake_sched):
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
