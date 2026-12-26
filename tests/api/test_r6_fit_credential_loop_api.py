"""Focused API tests for request-scoped FIT credential closed loop (CPU-only, no GPU/training).

Complements 10D's `test_r6_10d_cpu_journey_api.py` (untouched here). Uses the REAL
DatasetRegistry + REAL `TrainingAdmissionVerifier` (ephemeral HMAC key held only in
this test process memory, bound to the registry as startup composition) + REAL FIT
parquet projections + REAL FastAPI HTTP routes for all six 05C/06A entry points.

Proves:
- Valid signed per-view credentials flow preview -> save -> confirm -> HOLD submit ->
  explicit 06A dispatch to COMPLETE using ONLY allowlisted CPU engineering handlers
  (`engineering.pass`), with native_training=False, training_authorized=False and zero
  GPU leases / GPU jobs / environment probes.
- Fail-closed at EVERY stage for missing, wrong-key (even with identical credential_id
  and authority), tampered, unpinned-authority, cross-view (swapped/partial/single dict
  covering only one of two FIT views) and cross-project credentials.
- Idempotent replay of HOLD submit and explicit dispatch (both intent-keyed and direct
  `/plans/{id}/dispatch`) never bypasses live admission via `request_digest`: replay with
  wrong/missing credential returns 409 while replay with valid credential succeeds.
- Request-scoped credential is memory-only: never cached on service or authority store,
  never remembered across ApplicationService restart, and credential HMAC signatures /
  server HMAC key bytes / sentinel secret strings never appear in any plan, preflight,
  confirmation, run intent, event, log, HTTP response, SQLite file or run directory file.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest
from xmodel_ext.contracts.builtin import builtin_r41_fixture, builtin_r41_template
from xmodel_ext.data.processing.multilingual import ViewRef
from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
from xmodel_ext.workflow.service import ApplicationService

TMP_PARENT = (
    Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
    if os.name == "nt" and Path(r"D:\xDev\_tmp").exists()
    else Path(os.environ.get("TMPDIR") or "/tmp")
)


def _load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class R6FitCredentialLoopApiTests(unittest.TestCase):
    AUTHORITY = "external-fit-review-board"

    @classmethod
    def setUpClass(cls):
        TMP_PARENT.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="fit-credential-pyloop-", dir=str(TMP_PARENT)))
        cls.hmac_key = os.urandom(32)
        cls.verifier = TrainingAdmissionVerifier(cls.hmac_key, authorities=[cls.AUTHORITY])
        cls.wrong_key = os.urandom(32)
        cls.wrong_verifier = TrainingAdmissionVerifier(cls.wrong_key, authorities=[cls.AUTHORITY])
        cls.rogue_verifier = TrainingAdmissionVerifier(cls.hmac_key, authorities=["rogue-unpinned-board"])

        cls.svc = ApplicationService(str(cls.root / "app"), approved_roots=[str(cls.root)])
        cls.probe_calls = []
        cls._apply_probe_guard(cls.svc)
        cls.app = create_app(cls.svc, allowed_hosts=("testserver",))
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

        try:
            cls.pid_a = cls._create_project("FIT loop project A")
            cls.pid_b = cls._create_project("FIT loop project B")
            cls.base_a = f"/api/v1/projects/{cls.pid_a}"
            cls.base_b = f"/api/v1/projects/{cls.pid_b}"

            cls.fixtures = {}
            for tag, pid, base in (("a", cls.pid_a, cls.base_a), ("b", cls.pid_b, cls.base_b)):
                cls.fixtures[tag] = cls._seed_project_fit_fixture(tag, pid, base)
        except Exception:
            cls.client.__exit__(None, None, None)
            cls.svc.stop_run_supervisor(timeout=10)
            cls.svc.close()
            raise

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.__exit__(None, None, None)
        except Exception:
            pass
        try:
            cls.svc.stop_run_supervisor(timeout=15.0)
        except Exception:
            pass
        try:
            cls.svc.close()
        except Exception:
            pass
        gc.collect()
        shutil.rmtree(cls.root, ignore_errors=True)

    @classmethod
    def _apply_probe_guard(cls, svc):
        def forbid_probe(*args, **kwargs):
            cls.probe_calls.append(("probe", args[:1]))
            raise AssertionError("FIT credential tests must never probe GPU environments or legacy preflight")

        svc.environment_probe = forbid_probe
        svc.plan_preflight = forbid_probe
        svc.environments.probe = forbid_probe

    @classmethod
    def _bind_registry_verifier(cls, svc, pid):
        reg = svc._dataset_registry(pid)
        configure_training_admission(reg, verifier=cls.verifier)
        return reg

    @classmethod
    def _create_project(cls, name):
        r = cls.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        assert r.status_code in (200, 201), r.text
        return r.json()["id"]

    @classmethod
    def _seed_project_fit_fixture(cls, tag, pid, base):
        try:
            from datasets import disable_progress_bars
            disable_progress_bars()
        except Exception:
            pass
        mlt = _load_module(f"_fc_mlt_{tag}", "tests/data/test_r6_multilingual_admission.py")
        r41t = _load_module(f"_fc_r41t_{tag}", "tests/workflow/test_r6_r41_boundary_replay.py")
        fx = _load_module(f"_fc_fx05_{tag}", "tests/workflow/test_r6_plan_compiler.py")

        mdir = r41t.make_tiny_model_dir(str(cls.root), f"j-model-{tag}")
        pv = cls.client.post(base + "/imports/preview", json={"kind": "model", "source": str(mdir)})
        assert pv.status_code == 200, pv.text
        mr = cls.client.post(base + "/imports/commit", json={
            "kind": "model", "preview_digest": pv.json()["preview_digest"], "request_key": f"fc-m-{tag}"})
        assert mr.status_code == 200, mr.text
        mrb = mr.json()
        mdetail = cls.svc.model_revision(pid, mrb["id"], mrb.get("revision", 1))
        man_dg = mdetail["card"]["identity"]["manifest_digest"]

        cls.svc.save_objective(pid, {
            "languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
            "quality_priorities": ["domain_quality"], "comparator": None,
        }, objective_id="obj-main")
        obj = cls.svc.objective(pid, "obj-main")
        draft = cls.client.post(base + "/studio/eval/source-draft",
                                json={"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"}).json()
        sp = cls.client.post(base + "/studio/eval/protocols", json={
            "eval_method": draft, "selection_policy": draft, "title": f"fc-eval-{tag}"})
        assert sp.status_code == 200, sp.text
        prow = cls.svc._evaluation_store().find_protocol_versions(pid, limit=5)
        assert prow

        path = cls.root / f"fit-master-{tag}.jsonl"
        path.write_bytes(mlt.raw_jsonl(mlt.six_train_units(3)))
        pv_d = cls.client.post(base + "/imports/preview", json={
            "kind": "dataset", "source": str(path), "role": "FIT", "license": "CC-BY-4.0"})
        assert pv_d.status_code == 200, pv_d.text
        rev_d = cls.client.post(base + "/imports/commit", json={
            "kind": "dataset", "preview_digest": pv_d.json()["preview_digest"], "request_key": f"fc-ds-{tag}"})
        assert rev_d.status_code == 200, rev_d.text
        pr = cls.client.post(base + "/datasets/multilingual/project", json={
            "dataset_rev": rev_d.json(), "projection": ["zh-my", "my-zh"], "role": "FIT"})
        assert pr.status_code == 200, pr.text
        vrefs = pr.json()["view_refs"]
        vzh, vmy = vrefs["zh-my"], vrefs["my-zh"]
        ds_dg = pr.json()["dataset_digest"]

        reg = cls._bind_registry_verifier(cls.svc, pid)
        creds = {}
        for vr in (vzh, vmy):
            cred = cls.verifier.issue(**reg.get_view_admission_subject(pid, vr),
                                      authority=cls.AUTHORITY,
                                      credential_id=f"fc-cred-{tag}-" + vr["direction"])
            creds[vr["direction"]] = cred
            adm = cls.client.post(base + "/datasets/multilingual/admission", json={
                "view_ref": vr, "credential": cred})
            assert adm.status_code == 200 and adm.json()["admitted"] is True, adm.text

        env_row = cls.svc.environment_register(pid, {
            "project_id": pid, "id": f"env-fc-{tag}", "name": f"env-fc-{tag}",
            "transport": "local", "python_executable": sys.executable})
        env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
        snap = fx.make_gpu_snapshot(pid=pid, env_id=env_ref["id"], sampled_at=time.time(), ttl=3600)
        sd = snap.to_dict()
        sd["ref"] = dict(env_ref)
        sd["environment_id"] = env_ref["id"]
        cls.svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))

        vdev = ViewRef.create(
            project_id=pid, id=f"view-dev-fc-{tag}", revision=1,
            dataset_id=vzh["dataset_id"], dataset_revision=vzh["dataset_revision"],
            dataset_digest=ds_dg, direction="zh-my", domain="translation",
            role="DEV_SELECTION", sampling={"limit": 100}, partition="dev",
            partition_digest=digest({"part": f"dev-{tag}"}),
            mapping_digest=digest({"mapping": f"zh-my-dev-{tag}"})).to_dict()

        rt = builtin_r41_template(project_id=pid)
        tr = cls.client.post(base + "/templates", json={"template": rt.to_dict(), "expected_revision": 0})
        assert tr.status_code in (200, 201), tr.text

        fixture = builtin_r41_fixture()
        bindings = {
            "objective": obj, "template": rt.to_dict(), "model": mdetail,
            "start_ref": {"label": "J", "step": 3200, "content_digest": man_dg,
                          "adapter": fixture["settings"]["adapter"]},
            "views": {"zh-my": vzh, "my-zh": vmy, "dev": vdev},
            "environment": env_ref,
            "acceptance": {"protocol_digest": prow[0]["protocol_digest"], "role": prow[0]["role"]},
            "task_type": "fine_tuning",
        }
        ov = {"seed": 0, "backend": "transformers_trl", "rank": 32, "alpha": 64,
              "learning_rate": 1e-5, "max_steps": 800, "warmup_steps": 40,
              "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "dropout": 0,
              "dtype": "float16", "adapter": fixture["settings"]["adapter"]}
        return {
            "vzh": vzh, "vmy": vmy, "reg": reg, "creds": creds, "bindings": bindings, "ov": ov,
        }

    # ------------------------------------------------------------------
    # Per-test helpers (shared class fixture, per-test unique seed/request keys)
    # ------------------------------------------------------------------

    def setUp(self):
        self.probe_calls_before = len(type(self).probe_calls)
        self._rk_counter = 0

    def tearDown(self):
        self.assertEqual(len(type(self).probe_calls), self.probe_calls_before,
                         f"environment/GPU probe called: {type(self).probe_calls}")

    def _unique_seed(self):
        return int(hashlib.sha256(self._testMethodName.encode()).hexdigest()[:6], 16)

    def _rk(self, label):
        self._rk_counter += 1
        return f"fc-{self._testMethodName}-{label}-{self._rk_counter}"[:128]

    def _plan_args(self, cred=None, tag="a", **extra):
        f = self.fixtures[tag]
        b = json.loads(json.dumps(f["bindings"]))
        ov = dict(f["ov"], seed=self._unique_seed())
        body = {"bindings": b, "overrides": ov}
        if cred is not None:
            body["credential"] = cred
        body.update(extra)
        return body

    def _creds_map(self, tag="a", key_style="digest", which=None):
        f = self.fixtures[tag]
        vmap = {"zh-my": f["vzh"], "my-zh": f["vmy"]}
        out = {}
        for d in ("zh-my", "my-zh"):
            if which is not None and d not in which:
                continue
            v = vmap[d]
            k = v["digest"] if key_style == "digest" else d
            out[k] = f["creds"][d]
        return out

    def _wrong_key_creds_map(self, tag="a", same_credential_id=False):
        f = self.fixtures[tag]
        pid = self.pid_a if tag == "a" else self.pid_b
        out = {}
        for d, vr in (("zh-my", f["vzh"]), ("my-zh", f["vmy"])):
            cid = f["creds"][d]["credential_id"] if same_credential_id else f"wrong-key-{tag}-{d}"
            out[vr["digest"]] = self.wrong_verifier.issue(
                **f["reg"].get_view_admission_subject(pid, vr),
                authority=self.AUTHORITY, credential_id=cid)
        return out

    def _post(self, base, suffix, body, expect=None):
        r = self.client.post(base + suffix, json=body)
        if expect is not None:
            self.assertEqual(r.status_code, expect, f"{suffix} -> {r.status_code}: {r.text[:800]}")
        return r

    def _pin_and_confirm(self, tag="a", cred=None):
        if cred is None:
            cred = self._creds_map(tag)
        base = f"/api/v1/projects/{self.pid_a if tag == 'a' else self.pid_b}"
        pv = self._post(base, "/plans/preview", self._plan_args(cred, tag), 200).json()
        self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("issues"))
        pdg, pfdg = pv["plan_digest"], pv["preflight_digest"]
        plan_id = pv["plan"]["plan_id"]
        self._post(base, "/plans", self._plan_args(cred, tag, preview_digest=pdg), 200)
        conf = self._post(base, f"/plans/{plan_id}/confirm", {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": self._rk("cf"), "credential": cred}, 200).json()
        return {
            "base": base, "plan_id": plan_id, "pdg": pdg, "pfdg": pfdg,
            "cid": conf["confirmation_id"], "pv": pv,
        }

    def _hold_body(self, info, key, cred=None):
        body = {
            "plan_digest": info["pdg"], "preflight_digest": info["pfdg"], "confirmed": True,
            "request_key": key, "confirmation_id": info["cid"],
        }
        if cred is not None:
            body["credential"] = cred
        return body

    def _cpu_dispatch_payload(self, pv, cred=None, facts=None, background=True):
        caps = sorted({n.get("capability") for n in pv["plan"]["graph"]["nodes"] if n.get("capability")})
        hb = {cap: "engineering.pass" for cap in caps}
        body = {"confirmed": True, "background": background, "handler_bindings": hb}
        if facts is not None:
            body["facts"] = facts
        if cred is not None:
            body["credential"] = cred
        return body

    def _wait_run(self, base, rid, states=("COMPLETE",), timeout=90.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            r = self.client.get(base + f"/runs/{rid}")
            self.assertEqual(r.status_code, 200, r.text)
            last = r.json()
            if last["state"] in states:
                return last
            time.sleep(0.1)
        raise AssertionError(f"run {rid} never reached {states}; last={last and last.get('state')}")

    def _assert_non_training(self, view):
        self.assertIs(view["training_authorized"], False)
        self.assertIs(view["native_training"], False)
        self.assertIs(view["gpu_allocated"], False)
        self.assertIs(view["cuda_allocated"], False)
        self.assertEqual(view["training_status"], "NOT_TRAINING_CPU_ENGINEERING")
        self.assertEqual(view["quality_status"], "UNEVALUATED")

    def _all_signatures(self):
        sigs = []
        for tag in ("a", "b"):
            for c in self.fixtures[tag]["creds"].values():
                sigs.append(c["signature"])
        return sigs

    def _assert_no_secret_bytes(self, label, data):
        if isinstance(data, str):
            raw = data.encode("utf-8")
            text = data
        else:
            raw = data
            text = None
        for sig in self._all_signatures():
            self.assertNotIn(sig.encode("utf-8"), raw, f"valid credential signature leaked in {label}")
            if text is not None:
                self.assertNotIn(sig, text)
        self.assertNotIn(self.hmac_key, raw, f"server HMAC key bytes leaked in {label}")
        self.assertNotIn(self.wrong_key, raw, f"wrong HMAC key bytes leaked in {label}")

    def _sweep_storage_for_secrets(self, extra_secrets=()):
        root = Path(self.root)
        self.assertTrue(Path(self.svc.root).is_relative_to(root), "svc root must be inside test tmp root")
        scanned = 0
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self._assert_no_secret_bytes(f"file {p.relative_to(root)}", raw)
            for s in extra_secrets:
                self.assertNotIn(s.encode("utf-8"), raw, f"sentinel secret leaked in {p}")
            scanned += 1
        self.assertGreater(scanned, 10, "storage sweep must scan real persisted files")

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_01_full_chain_direction_map_dispatch_complete_and_non_persistence(self):
        fa = self.fixtures["a"]
        base = self.base_a
        cred = self._creds_map("a", key_style="direction")

        # No credential preview: BLOCKED with exact FIT_CREDENTIAL_MISSING per FIT view.
        r0 = self._post(base, "/plans/preview", self._plan_args(None, "a"), 200)
        pf0 = r0.json()["preflight"]
        self.assertEqual(pf0["state"], "BLOCKED")
        self.assertEqual(pf0["blockers"], ["FIT_ADMISSION_REJECTED"])
        fit0 = [v for v in pf0["fit_admission"].values() if v.get("role") == "FIT"]
        self.assertEqual(len(fit0), 2)
        for fe in fit0:
            self.assertIs(fe["admitted"], False)
            self.assertIn("FIT_CREDENTIAL_MISSING", fe["reasons"])
        self._assert_no_secret_bytes("no-cred preview", r0.text)

        # Valid direction-keyed credential map -> READY; plan/preflight carry no signature.
        r1 = self._post(base, "/plans/preview", self._plan_args(cred, "a"), 200)
        self._assert_no_secret_bytes("valid preview response", r1.text)
        pv = r1.json()
        self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("issues"))
        self.assertEqual(pv["preflight"]["blockers"], [])
        self.assertNotIn("signature", json.dumps(pv["plan"], sort_keys=True))
        self.assertNotIn("signature", json.dumps(pv["preflight"], sort_keys=True))
        pdg, pfdg = pv["plan_digest"], pv["preflight_digest"]
        plan_id = pv["plan"]["plan_id"]

        # Pure preview wrote zero pinned plan rows.
        auth_store = self.svc.__dict__["_r6_05c_plan_authority"]
        with auth_store._db() as db:
            n = db.execute("SELECT COUNT(*) FROM plan_records WHERE project_id=? AND plan_digest=?",
                           (self.pid_a, pdg)).fetchone()[0]
        self.assertEqual(n, 0)

        # Save + confirm with per-view credentials -> 200 READY / confirmation.
        s1 = self._post(base, "/plans", self._plan_args(cred, "a", preview_digest=pdg), 200)
        self.assertEqual(s1.json()["preflight"]["state"], "READY")
        self.assertIs(s1.json()["pinned_revision"], True)
        self._assert_no_secret_bytes("save response", s1.text)
        c1 = self._post(base, f"/plans/{plan_id}/confirm", {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": self._rk("cf"), "credential": cred}, 200)
        self._assert_no_secret_bytes("confirm response", c1.text)
        cid = c1.json()["confirmation_id"]

        # HOLD submit -> 202 HOLD; intent body & DB row hold no credential/signature.
        rk_hold = self._rk("hold")
        hb = self._post(base, f"/plans/{plan_id}/runs", self._hold_body(
            {"pdg": pdg, "pfdg": pfdg, "cid": cid}, rk_hold, cred), 202)
        self._assert_no_secret_bytes("hold response", hb.text)
        hold = hb.json()
        self.assertEqual(hold["state"], "HOLD")
        self.assertIs(hold["training_authorized"], False)
        self.assertIs(hold["autostart"], False)
        rid = hold["run_id"]
        self.assertIsNone(self.svc.store.dag_run(rid, required=False))
        import sqlite3
        db = sqlite3.connect(str(Path(self.svc.root) / "plan-run-intents.sqlite3"))
        try:
            row = db.execute("SELECT request_digest, body_json FROM plan_run_intents "
                             "WHERE project_id=? AND request_key=?", (self.pid_a, rk_hold)).fetchone()
        finally:
            db.close()
        self.assertIsNotNone(row)
        self.assertRegex(row[0], r"^[0-9a-f]{64}$")
        self._assert_no_secret_bytes("run intent row", row[0] + row[1])

        # Explicit dispatch fail-closed without/with wrong credential; HOLD stays unmaterialized.
        facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                 "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
        d_no = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                          self._cpu_dispatch_payload(pv, None, facts, False), 409)
        self._assert_no_secret_bytes("dispatch no-cred 409", d_no.text)
        d_bad = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                           self._cpu_dispatch_payload(pv, self._wrong_key_creds_map(), facts, False), 409)
        self._assert_no_secret_bytes("dispatch wrong-cred 409", d_bad.text)
        self.assertIsNone(self.svc.store.dag_run(rid, required=False))

        # Positive dispatch -> CPU-only workers -> COMPLETE, non-training flags and zero GPU.
        d1 = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                        self._cpu_dispatch_payload(pv, cred, facts, True), 202)
        self._assert_no_secret_bytes("dispatch 202", d1.text)
        self.assertEqual(d1.json()["run_id"], rid)
        view = self._wait_run(base, rid, ("COMPLETE",), timeout=90.0)
        self.assertEqual(view["outcome"], "SUCCEEDED")
        self._assert_non_training(view)
        tmap = {t["task_id"]: t["status"] for t in view["tasks"]}
        self.assertEqual(tmap["C0"], "SUCCEEDED")
        self.assertEqual(tmap["C25"], "SUCCEEDED")
        self.assertEqual(tmap["C50"], "SUCCEEDED")
        self.assertEqual(tmap["D1"], "SKIPPED")
        self.assertEqual(tmap["D2"], "SKIPPED")
        self.assertEqual(tmap["E1"], "SUCCEEDED")
        with self.svc.store._db() as db2:
            gpu_leases = db2.execute(
                "SELECT COUNT(*) FROM device_leases WHERE resource_kind='gpu'").fetchone()[0]
            gpu_jobs = db2.execute(
                "SELECT COUNT(*) FROM job_queue WHERE kind='gpu'").fetchone()[0]
        self.assertEqual(gpu_leases, 0)
        self.assertEqual(gpu_jobs, 0)

        # Replay of ALREADY-materialized dispatch: missing or same-credential_id wrong-key
        # credential -> 409; valid credential -> 202 replayed=True, COMPLETE untouched.
        n_events_before = len(view["events"])
        d_rep_no = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                              self._cpu_dispatch_payload(pv, None, facts, True), 409)
        self._assert_no_secret_bytes("dispatch replay no-cred", d_rep_no.text)
        d_rep_bad = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                               self._cpu_dispatch_payload(
                                   pv, self._wrong_key_creds_map(same_credential_id=True), facts, True), 409)
        self._assert_no_secret_bytes("dispatch replay same-cid wrong-key", d_rep_bad.text)
        d_rep_ok = self._post(base, f"/plans/{plan_id}/runs/{rid}/dispatch",
                              self._cpu_dispatch_payload(pv, cred, facts, True), 202).json()
        self.assertIs(d_rep_ok["replayed"], True)
        self.assertEqual(d_rep_ok["run_id"], rid)
        self.assertEqual(len(d_rep_ok["events"]), n_events_before)
        self.assertEqual(self.client.get(base + f"/runs/{rid}").json()["state"], "COMPLETE")

        # Direct /plans/{id}/dispatch path: first valid -> 202, then same-request_key replay.
        rk_direct = self._rk("direct")
        facts_d = dict(facts, tag_note="fit-cred-direct")
        dd1 = self._post(base, f"/plans/{plan_id}/dispatch", {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": cid,
            "request_key": rk_direct, "confirmed": True, "background": False,
            "handler_bindings": {cap: "engineering.pass"
                                 for cap in sorted({n.get("capability") for n in pv["plan"]["graph"]["nodes"] if n.get("capability")})},
            "facts": facts_d, "credential": cred}, 202).json()
        # Poll HTTP until COMPLETE (the background supervisor started by the earlier
        # background=True dispatch may claim the QUEUED run concurrently — either way it runs to COMPLETE).
        direct_view = self._wait_run(base, dd1["run_id"], ("COMPLETE",), timeout=90.0)
        self.assertEqual(direct_view["state"], "COMPLETE")
        self._assert_non_training(direct_view)
        direct_body = {
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": cid,
            "request_key": rk_direct, "confirmed": True, "background": False,
            "handler_bindings": {cap: "engineering.pass"
                                 for cap in sorted({n.get("capability") for n in pv["plan"]["graph"]["nodes"] if n.get("capability")})},
            "facts": facts_d,
        }
        dd_rep_ok = self._post(base, f"/plans/{plan_id}/dispatch",
                               {**direct_body, "credential": cred}, 202).json()
        self.assertIs(dd_rep_ok["replayed"], True)
        self.assertEqual(dd_rep_ok["run_id"], dd1["run_id"])
        for bad in (None, self._wrong_key_creds_map(same_credential_id=True)):
            body = dict(direct_body)
            if bad is not None:
                body["credential"] = bad
            rr = self._post(base, f"/plans/{plan_id}/dispatch", body, 409)
            self._assert_no_secret_bytes("direct dispatch replay bad cred", rr.text)
        self.assertEqual(self.client.get(base + f"/runs/{dd1['run_id']}").json()["state"], "COMPLETE")

        # Read models / logs / experience endpoints never carry signature or authority.
        for pth in (f"/plans/{plan_id}", f"/runs/{rid}", f"/runs/{rid}/logs?limit=500",
                    f"/runs/{rid}/tasks/C50", "/studio/experience"):
            rr = self.client.get(base + pth)
            self.assertEqual(rr.status_code, 200, rr.text)
            self._assert_no_secret_bytes(f"GET {pth}", rr.text)
        for pth in (f"/plans/{plan_id}", f"/runs/{rid}", "/studio/experience"):
            self.assertIs(self.client.get(base + pth).json()["training_authorized"], False, pth)

        # Service/store objects themselves never cached the credential.
        auth_store = self.svc.__dict__["_r6_05c_plan_authority"]
        self.assertFalse(hasattr(auth_store, "credential"))
        for k, v in self.svc.__dict__.items():
            if k in ("store", "environments"):
                continue
            self._assert_no_secret_bytes(f"svc.__dict__[{k!r}]", repr(v))

        self._sweep_storage_for_secrets()

    def test_02_cross_view_cross_project_wrong_authority_tampered_fail_closed_every_stage(self):
        fa = self.fixtures["a"]
        fb = self.fixtures["b"]
        base = self.base_a
        vzh_d, vmy_d = fa["vzh"]["digest"], fa["vmy"]["digest"]
        cred_zh, cred_my = fa["creds"]["zh-my"], fa["creds"]["my-zh"]

        swapped = {vzh_d: cred_my, vmy_d: cred_zh}
        partial = {vzh_d: cred_zh}
        cross_proj = {vzh_d: fb["creds"]["zh-my"], vmy_d: cred_my}
        rogue_zh = self.rogue_verifier.issue(
            **fa["reg"].get_view_admission_subject(self.pid_a, fa["vzh"]),
            authority="rogue-unpinned-board", credential_id="rogue-1")
        rogue_map = {vzh_d: rogue_zh, vmy_d: cred_my}
        tampered_zh = dict(cred_zh, credential_id="tampered-credential-id")
        tampered_map = {vzh_d: tampered_zh, vmy_d: cred_my}
        wrong_map = self._wrong_key_creds_map("a")

        preview_cases = {
            "swapped_cross_view": (swapped, None, False),
            "single_dict_only_zh": (cred_zh, "zh_only", True),
            "partial_missing_my": (partial, "fit_missing_my", True),
            "cross_project": (cross_proj, None, True),
            "unpinned_authority": (rogue_map, "CREDENTIAL_AUTHORITY_UNPINNED", True),
            "tampered_signature_field": (tampered_map, "CREDENTIAL_SIGNATURE_MISMATCH", True),
            "wrong_hmac_key": (wrong_map, "CREDENTIAL_SIGNATURE_MISMATCH", False),
        }
        for label, (cval, expect_kind, my_valid) in preview_cases.items():
            with self.subTest(stage="preview", case=label):
                r = self._post(base, "/plans/preview", self._plan_args(cval, "a"), 200)
                self._assert_no_secret_bytes(f"preview {label}", r.text)
                pf = r.json()["preflight"]
                self.assertEqual(pf["state"], "BLOCKED", label)
                self.assertFalse(pf["plannable"])
                self.assertIn("FIT_ADMISSION_REJECTED", pf["blockers"])
                fit_map = pf["fit_admission"]
                zh_entry = fit_map[vzh_d]
                my_entry = fit_map[vmy_d]
                if expect_kind == "zh_only":
                    self.assertIs(zh_entry["admitted"], True, zh_entry)
                    self.assertIs(my_entry["admitted"], False)
                    self.assertTrue(any("BINDING" in x for x in my_entry["reasons"]), my_entry)
                elif expect_kind == "fit_missing_my":
                    self.assertIs(zh_entry["admitted"], True)
                    self.assertIs(my_entry["admitted"], False)
                    self.assertIn("FIT_CREDENTIAL_MISSING", my_entry["reasons"])
                else:
                    self.assertIs(zh_entry["admitted"], False, label)
                    # my_entry must reflect its OWN credential resolution, never borrow zh's.
                    self.assertIs(my_entry["admitted"], my_valid, f"{label}: {my_entry}")
                    if expect_kind:
                        self.assertIn(expect_kind, zh_entry["reasons"], f"{label}: {zh_entry}")

        # Pin a BLOCKED preflight (wrong credential at preview/save): it stays BLOCKED and
        # even supplying the VALID credential at confirm cannot confirm that BLOCKED digest.
        bad_prev = self._post(base, "/plans/preview", self._plan_args(wrong_map, "a"), 200).json()
        self.assertEqual(bad_prev["preflight"]["state"], "BLOCKED")
        bad_save = self._post(base, "/plans", self._plan_args(
            wrong_map, "a", preview_digest=bad_prev["plan_digest"]), 200).json()
        self.assertEqual(bad_save["preflight"]["state"], "BLOCKED")
        rc_badpf = self._post(base, f"/plans/{bad_prev['plan']['plan_id']}/confirm", {
            "plan_digest": bad_prev["plan_digest"], "preflight_digest": bad_prev["preflight_digest"],
            "confirmed": True, "request_key": self._rk("cf-badpf"), "credential": self._creds_map("a")}, 409)
        self._assert_no_secret_bytes("confirm BLOCKED preflight with good cred", rc_badpf.text)

        # A validly pinned & confirmed plan must refuse EVERY bad credential at confirm,
        # HOLD submit (fresh keys) and dispatch (both routes, never materializing a run).
        info = self._pin_and_confirm("a")
        bad_at_late_stages = [None, wrong_map, swapped, cross_proj, tampered_map, cred_zh]
        for i, bad in enumerate(bad_at_late_stages):
            label = f"bad#{i}"
            with self.subTest(stage="confirm/submit/dispatch", case=label):
                cbody = {"plan_digest": info["pdg"], "preflight_digest": info["pfdg"],
                         "confirmed": True, "request_key": self._rk(f"cneg-{i}")}
                if bad is not None:
                    cbody["credential"] = bad
                rc = self._post(base, f"/plans/{info['plan_id']}/confirm", cbody, 409)
                self._assert_no_secret_bytes(f"confirm 409 {label}", rc.text)

                rk_sub = self._rk(f"sneg-{i}")
                sub_body = self._hold_body(info, rk_sub, bad)
                rs = self._post(base, f"/plans/{info['plan_id']}/runs", sub_body, 409)
                self._assert_no_secret_bytes(f"submit 409 {label}", rs.text)

                # Valid HOLD first, then bad-credential explicit dispatch refused.
                h_ok = self._post(base, f"/plans/{info['plan_id']}/runs",
                                  self._hold_body(info, self._rk(f"vhold-{i}"), self._creds_map("a")), 202).json()
                rid = h_ok["run_id"]
                caps = sorted({n.get("capability") for n in info["pv"]["plan"]["graph"]["nodes"] if n.get("capability")})
                hb = {cap: "engineering.pass" for cap in caps}
                db_disp = {"confirmed": True, "background": False, "handler_bindings": hb}
                if bad is not None:
                    db_disp["credential"] = bad
                rd = self._post(base, f"/plans/{info['plan_id']}/runs/{rid}/dispatch", db_disp, 409)
                self._assert_no_secret_bytes(f"intent dispatch 409 {label}", rd.text)
                self.assertIsNone(self.svc.store.dag_run(rid, required=False))

                rd_direct = self._post(base, f"/plans/{info['plan_id']}/dispatch", {
                    "plan_digest": info["pdg"], "preflight_digest": info["pfdg"],
                    "confirmation_id": info["cid"], "request_key": self._rk(f"dneg-{i}"),
                    **db_disp}, 409)
                self._assert_no_secret_bytes(f"direct dispatch 409 {label}", rd_direct.text)

        # Cross-project plan/credential URL scope: project B cannot act on project A's plan.
        cred_b = self._creds_map("b")
        for method_suffix, body in (
            (f"/plans/{info['plan_id']}/confirm",
             {"plan_digest": info["pdg"], "preflight_digest": info["pfdg"], "confirmed": True,
              "credential": cred_b}),
            (f"/plans/{info['plan_id']}/runs",
             self._hold_body(info, self._rk("xproj-run"), cred_b)),
        ):
            r_x = self._post(self.base_b, method_suffix, body, 404)
            self._assert_no_secret_bytes("cross-project URL refusal", r_x.text)

    def test_03_reopen_forgets_credential_and_replay_requires_live_credential(self):
        cred = self._creds_map("a")
        info = self._pin_and_confirm("a", cred)
        rk_hold = self._rk("persist-hold")
        h = self._post(info["base"], f"/plans/{info['plan_id']}/runs",
                       self._hold_body(info, rk_hold, cred), 202).json()
        rid = h["run_id"]

        # Cleanly close HTTP client and service, then reopen on the exact same root.
        self.client.__exit__(None, None, None)
        self.svc.stop_run_supervisor(timeout=15.0)
        self.svc.close()
        gc.collect()

        cls = type(self)
        new_svc = ApplicationService(str(cls.root / "app"), approved_roots=[str(cls.root)])
        cls.svc = new_svc
        self.svc = new_svc
        self._apply_probe_guard(new_svc)
        # Startup composition re-binds ONLY the HMAC verifier key — never any request credential.
        configure_training_admission(new_svc._dataset_registry(cls.pid_a), cls.verifier)
        self.fixtures["a"]["reg"] = new_svc._dataset_registry(cls.pid_a)
        new_app = create_app(new_svc, allowed_hosts=("testserver",))
        new_client = TestClient(new_app)
        new_client.__enter__()
        cls.app = new_app
        cls.client = new_client
        self.app = new_app
        self.client = new_client

        base = info["base"]
        # 1. Server remembered neither credential nor a credential bypass across restart.
        d_mem = self._post(base, f"/plans/{info['plan_id']}/runs/{rid}/dispatch",
                           self._cpu_dispatch_payload(info["pv"], None, None, False), 409)
        self._assert_no_secret_bytes("post-reopen dispatch without cred", d_mem.text)
        self.assertIsNone(self.svc.store.dag_run(rid, required=False))

        # 2. HOLD intent idempotent replay after restart also requires live valid credential.
        r_rep_bad = self._post(base, f"/plans/{info['plan_id']}/runs",
                               self._hold_body(info, rk_hold, self._wrong_key_creds_map(same_credential_id=True)), 409)
        self._assert_no_secret_bytes("post-reopen HOLD replay wrong key", r_rep_bad.text)
        r_rep_ok = self._post(base, f"/plans/{info['plan_id']}/runs",
                              self._hold_body(info, rk_hold, cred), 202).json()
        self.assertIs(r_rep_ok["replayed"], True)
        self.assertEqual(r_rep_ok["run_id"], rid)

        # 3. Valid credential re-presented after restart -> HOLD dispatch -> COMPLETE CPU run.
        facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                 "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
        d_ok = self._post(base, f"/plans/{info['plan_id']}/runs/{rid}/dispatch",
                          self._cpu_dispatch_payload(info["pv"], cred, facts, True), 202)
        self.assertEqual(d_ok.json()["run_id"], rid)
        view = self._wait_run(base, rid, ("COMPLETE",), timeout=90.0)
        self.assertEqual(view["state"], "COMPLETE")
        self._assert_non_training(view)
        self._sweep_storage_for_secrets()

    def test_04_strict_body_shape_and_secret_sentinel_never_echoed_or_persisted(self):
        fa = self.fixtures["a"]
        info = self._pin_and_confirm("a")
        plan_id, pdg, pfdg, cid = info["plan_id"], info["pdg"], info["pfdg"], info["cid"]

        endpoints = [
            ("POST", "/plans/preview", self._plan_args(None, "a")),
            ("POST", "/plans", self._plan_args(None, "a", preview_digest=pdg)),
            ("POST", f"/plans/{plan_id}/confirm",
             {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True}),
            ("POST", f"/plans/{plan_id}/runs",
             {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
              "request_key": self._rk("shape"), "confirmation_id": cid}),
            ("POST", f"/plans/{plan_id}/runs/nonexistent-hold/dispatch", {"confirmed": True}),
            ("POST", f"/plans/{plan_id}/dispatch",
             {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
              "request_key": self._rk("shape-d"), "confirmation_id": cid}),
        ]
        for label, bad_val in (("string", "not-an-object"), ("list", [1, 2]), ("int", 123), ("bool", True)):
            for method, suffix, body in endpoints:
                r = self.client.request(method, self.base_a + suffix, json={**body, "credential": bad_val})
                self.assertEqual(r.status_code, 422, f"{label} {suffix}: {r.status_code} {r.text[:200]}")
                self._assert_no_secret_bytes(f"422 {label}", r.text)

        # StrictBody still forbids server-authority / key / verifier fields on every endpoint.
        for suffix_body in endpoints:
            method, suffix, body = suffix_body
            for extra in ({"hmac_key": "ab" * 32}, {"training_authorized": True}, {"runnable": True},
                          {"actor": "HUMAN"}, {"verifier": "custom"}):
                r = self.client.request(method, self.base_a + suffix, json={**body, **extra})
                self.assertEqual(r.status_code, 422, f"{extra} on {suffix} -> {r.status_code}")

        # Secret sentinels embedded inside malformed credentials must NEVER be echoed or stored.
        sentinels = [
            "SENTINEL_SIG_SECRET_a1b2c3d4e5f60718",
            "SENTINEL_EXTRA_SECRET_f00dbabe1234",
            "SENTINEL_MAP_SECRET_deadbeef99",
            "SENTINEL_BIG_SECRET_" + "q" * 4096,
        ]
        bad_creds = [
            dict(fa["creds"]["zh-my"], signature=sentinels[0]),
            dict(fa["creds"]["zh-my"], rogue_extra=sentinels[1]),
            {"zh-my": sentinels[2], "my-zh": fa["creds"]["my-zh"]},
            dict(fa["creds"]["zh-my"], pad=sentinels[3]),
        ]
        for i, bc in enumerate(bad_creds):
            with self.subTest(case=f"sentinel-{i}"):
                pv_r = self._post(self.base_a, "/plans/preview", self._plan_args(bc, "a"))
                self.assertIn(pv_r.status_code, (200, 400), pv_r.text[:300])
                for s in sentinels:
                    self.assertNotIn(s, pv_r.text)
                self._assert_no_secret_bytes("sentinel preview", pv_r.text)

                c_r = self._post(self.base_a, f"/plans/{plan_id}/confirm", {
                    "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                    "request_key": self._rk(f"sc-{i}"), "credential": bc})
                self.assertIn(c_r.status_code, (400, 409, 422), c_r.text[:300])
                for s in sentinels:
                    self.assertNotIn(s, c_r.text)
                self._assert_no_secret_bytes("sentinel confirm", c_r.text)

                s_r = self._post(self.base_a, f"/plans/{plan_id}/runs",
                                 self._hold_body(info, self._rk(f"ss-{i}"), bc))
                self.assertIn(s_r.status_code, (400, 409, 422), s_r.text[:300])
                for s in sentinels:
                    self.assertNotIn(s, s_r.text)
                self._assert_no_secret_bytes("sentinel submit", s_r.text)

                d_r = self._post(self.base_a, f"/plans/{plan_id}/runs/nonexistent/dispatch",
                                 {"confirmed": True, "credential": bc})
                self.assertIn(d_r.status_code, (400, 404, 409, 422), d_r.text[:300])
                for s in sentinels:
                    self.assertNotIn(s, d_r.text)
                self._assert_no_secret_bytes("sentinel dispatch", d_r.text)

        # Oversized credential body rejected with static 400 message and zero content echo.
        big = {"zh-my": fa["creds"]["zh-my"], "pad": "z" * 300000}
        r_big = self._post(self.base_a, "/plans/preview", self._plan_args(big, "a"), 400)
        self.assertIn("too large", r_big.text)
        self.assertNotIn("zzzzzzzz", r_big.text)

        self._sweep_storage_for_secrets(extra_secrets=sentinels)


if __name__ == "__main__":
    unittest.main()
