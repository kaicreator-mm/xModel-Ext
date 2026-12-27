"""R6 05C plan compiler HTTP API integration tests (CPU-only, offline, no GPU/CUDA).

Independent-confirm + pin-first authority flow:
  preview (pure compile_plan, writes nothing to PlanAuthorityStore)
    -> POST /plans (verifies preview_digest, then pins plan+preflight into store)
    -> POST /plans/{id}/confirm (confirmed=True, server actor, /confirm-only issuance)
    -> POST /plans/{id}/runs (explicit confirmation_id, NEVER mints confirmation;
       verifies current store confirmation + live FIT/environment -> 202 HOLD intent).

Covers fastapi.testclient.TestClient and a real uvicorn server over 127.0.0.1 TCP sockets.
"""
import http.client
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService


def _load_compiler_fixtures():
    import importlib.util
    path = ROOT / "tests" / "workflow" / "test_r6_plan_compiler.py"
    spec = importlib.util.spec_from_file_location("_r6_05c_test_fixtures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FX = _load_compiler_fixtures()


class _FitRegistryDouble:
    """TEST DOUBLE at service._dataset_registry boundary (live verifier still runs).

    Returns real contract Admission objects with admitted True/False so tests can
    simulate LIVE FIT revocation after preview/pin/confirmation.
    """

    def __init__(self, view):
        self.view = view
        self.admitted = True
        self.calls = []

    def verify_multilingual_training_admission(self, project_id, view_ref, credential=None):
        self.calls.append((project_id, view_ref.get("digest") if isinstance(view_ref, dict) else None,
                           credential))
        if self.admitted:
            return FX.make_fit_admission(self.view)
        return FX.make_fit_admission(self.view, admitted=False, reasons=["FIT_TEST_REVOKED"])


def _seed_service(svc, root, pid, *, now=1000.0, ttl=60.0):
    base_dir = FX.make_base_dir(root, "base-" + pid[-6:])
    pv = svc.import_preview(pid, "model", {"kind": "local", "locator": str(base_dir)})
    rev = svc.import_commit(pid, "model", pv["preview_digest"], id="SvcBase")
    detail = svc.model_revision(pid, rev["id"], rev["revision"])
    svc.save_objective(pid, {
        "languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
        "quality_priorities": ["domain_quality"], "comparator": None,
    }, objective_id="obj-main")
    obj = svc.objective(pid, "obj-main")
    t = FX.lora_template(project_id=pid)
    svc.template_save(pid, t.to_dict())
    env_row = svc.environment_register(pid, {
        "project_id": pid, "id": "env-gpu", "name": "env-gpu",
        "transport": "local", "python_executable": sys.executable,
    })
    env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    _store_snapshot(svc, pid, env_ref, now=now, ttl=ttl)
    v = FX.make_view(pid=pid)
    fit_reg = _FitRegistryDouble(v)
    svc._dataset_registry = lambda p: fit_reg
    pd = FX.make_protocol(pid=pid)
    acceptance = pd.to_dict() if hasattr(pd, "to_dict") else pd
    bindings = {
        "objective": json.loads(json.dumps(obj)),
        "template": json.loads(json.dumps(t.to_dict())),
        "model": json.loads(json.dumps(detail)),
        "views": {"fit": v.to_dict()},
        "environment": dict(env_ref),
        "acceptance": acceptance,
        "budget": asdict(FX.make_budget()),
    }
    return {"bindings": bindings, "view": v, "fit": fit_reg, "env_ref": env_ref}


def _store_snapshot(svc, pid, env_ref, *, now, ttl):
    snap = FX.make_gpu_snapshot(pid=pid, env_id=env_ref["id"], sampled_at=now, ttl=ttl)
    sd = snap.to_dict()
    sd["ref"] = dict(env_ref)
    sd["environment_id"] = env_ref["id"]
    svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))


def _plan_table_count(store, table, project_id):
    with store._db() as db:
        return db.execute(f"SELECT COUNT(*) FROM {table} WHERE project_id=?",
                          (project_id,)).fetchone()[0]


class PlanCompilerApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = [1000.0]
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self.svc.close)
        self.svc._r6_05c_clock = lambda: self.now[0]
        self.pid = self.svc.create_project("r6-05c-a", "translation")["id"]
        self.other_pid = self.svc.create_project("r6-05c-b", "translation")["id"]
        self.fx = _seed_service(self.svc, self.root, self.pid, now=1000.0, ttl=60.0)
        self.bindings = self.fx["bindings"]
        self.fit = self.fx["fit"]
        self.now[0] = 1005.0

        def forbidden(*args, **kwargs):
            raise AssertionError("05C plan API must not probe environments or run legacy preflight")

        self.svc.environment_probe = forbidden
        self.svc.plan_preflight = forbidden
        self.svc.environments.probe = forbidden
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))
        self.base = f"/api/v1/projects/{self.pid}"

    @property
    def store(self):
        return self.svc.__dict__["_r6_05c_plan_authority"]

    def _overrides(self, seed=0, rank=16):
        return {"seed": seed, "rank": rank, "backend": "transformers_trl"}

    def _preview(self, overrides=None, bindings=None, expected=200):
        r = self.client.post(self.base + "/plans/preview", json={
            "bindings": bindings if bindings is not None else self.bindings,
            "overrides": overrides if overrides is not None else self._overrides(),
        })
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def _pin(self, preview_body, bindings=None, overrides=None, expected=200):
        r = self.client.post(self.base + "/plans", json={
            "bindings": bindings if bindings is not None else self.bindings,
            "overrides": overrides if overrides is not None else self._overrides(),
            "preview_digest": preview_body["plan_digest"],
        })
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def _confirm(self, plan_id, pdg, pfdg, *, request_key=None, confirmed=True, expected=200, extra=None):
        body = {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": confirmed,
                **(extra or {})}
        if request_key is not None:
            body["request_key"] = request_key
        r = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json=body)
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def _run(self, plan_id, pdg, pfdg, cid, key, *, confirmed=True, expected=202, extra=None):
        r = self.client.post(f"{self.base}/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": confirmed,
            "request_key": key, "confirmation_id": cid, **(extra or {}),
        })
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def _run_intent_count(self, project_id=None):
        db = sqlite3.connect(str(self.svc.root / "plan-run-intents.sqlite3"))
        try:
            tbl = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='plan_run_intents'").fetchone()
            if tbl is None:
                return 0
            pid = project_id or self.pid
            return db.execute("SELECT COUNT(*) FROM plan_run_intents WHERE project_id=?",
                              (pid,)).fetchone()[0]
        finally:
            db.close()

    def _assert_no_authority(self, payload):
        for key in ("runnable", "training_authorized", "autostart"):
            self.assertIs(payload.get(key), False, key)

    def test_preview_is_pure_unpinned_and_cannot_confirm_or_run_until_saved(self):
        body = self._preview(self._overrides(0))
        plan, pf = body["plan"], body["preflight"]
        self.assertEqual(pf["state"], "READY", pf.get("issues"))
        self.assertEqual(plan["parameters"]["seed"], 0)
        self.assertEqual(plan["plan_digest"], pf["plan_digest"])
        self.assertEqual(body["plan_digest"], plan["plan_digest"])
        self.assertEqual(body["preflight_digest"], pf["preflight_digest"])
        self.assertIs(body["confirmation"], None)
        self.assertIs(body["confirmation_valid"], False)
        self.assertIs(pf["cuda_context_resident"], False)
        self.assertIs(pf["environment"]["stale"], False)
        self._assert_no_authority(plan)
        self._assert_no_authority(pf)
        self._assert_no_authority(body)
        self.assertIn("seed", pf["parameter_preview"])
        self.assertTrue(plan["graph"]["nodes"])

        # P2-2: preview must NOT write plan_records or preflight_records.
        self.assertEqual(_plan_table_count(self.store, "plan_records", self.pid), 0)
        self.assertEqual(_plan_table_count(self.store, "preflight_records", self.pid), 0)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 0)

        # Unpinned preview cannot be confirmed or run.
        r_conf = self.client.post(f"{self.base}/plans/{plan['plan_id']}/confirm", json={
            "plan_digest": plan["plan_digest"], "preflight_digest": pf["preflight_digest"],
            "confirmed": True})
        self.assertEqual(r_conf.status_code, 404, r_conf.text)
        self.assertIn("PLAN_NOT_FOUND_IN_STORE", r_conf.json()["reasons"])
        r_run = self.client.post(f"{self.base}/plans/{plan['plan_id']}/runs", json={
            "plan_digest": plan["plan_digest"], "preflight_digest": pf["preflight_digest"],
            "confirmed": True, "request_key": "rk-unpinned", "confirmation_id": "any-cid"})
        self.assertEqual(r_run.status_code, 404, r_run.text)

        # Deterministic pure re-preview yields identical digests and still writes nothing.
        again = self._preview(self._overrides(0))
        self.assertEqual(again["plan_digest"], body["plan_digest"])
        self.assertEqual(again["preflight_digest"], body["preflight_digest"])
        self.assertEqual(_plan_table_count(self.store, "plan_records", self.pid), 0)

        # POST /plans requires preview_digest and verifies it before persisting.
        r_no_dg = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings, "overrides": self._overrides(0)})
        self.assertEqual(r_no_dg.status_code, 422)
        bad_save = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings, "overrides": self._overrides(1),
            "preview_digest": body["plan_digest"]})
        self.assertEqual(bad_save.status_code, 409, bad_save.text)
        self.assertIn("PLAN_DIGEST_MISMATCH", bad_save.json()["reasons"])
        self.assertEqual(_plan_table_count(self.store, "plan_records", self.pid), 0,
                         "failed preview_digest check must persist nothing")

        pinned = self._pin(body, overrides=self._overrides(0))
        self.assertEqual(pinned["plan"]["plan_digest"], body["plan_digest"])
        self.assertEqual(_plan_table_count(self.store, "plan_records", self.pid), 1)
        # Re-pinning identical pinned content is idempotent (no revision/CAS conflict).
        self._pin(body, overrides=self._overrides(0))
        self.assertEqual(_plan_table_count(self.store, "plan_records", self.pid), 1)

        # After pinning, confirm works and issues server-actor store receipt.
        conf = self._confirm(plan["plan_id"], body["plan_digest"], pf["preflight_digest"],
                             request_key="cf-pin-1")
        self.assertIs(conf["confirmed"], True)
        self.assertIs(conf["confirmation_valid"], True)
        self.assertEqual(conf["actor"], "HUMAN")
        self.assertEqual(conf["confirmation"]["actor"], "HUMAN")
        self._assert_no_authority(conf)

    def test_prior_plan_same_lineage_only_and_no_cross_template_revision_conflict(self):
        pa = self._preview(self._overrides(0))
        self._pin(pa, overrides=self._overrides(0))

        # P1-1: seed change without explicit plan_id/prior_plan_digest must NOT inherit A's
        # lineage/revision; distinct content-derived plan_id at revision 1, no pin 409.
        pb = self._preview(self._overrides(1))
        self.assertNotEqual(pb["plan"]["plan_id"], pa["plan"]["plan_id"])
        self.assertEqual(pb["plan"]["revision"], 1)
        self.assertIsNone(pb["plan"]["parent"])
        self._pin(pb, overrides=self._overrides(1))

        # Explicit same plan_id lineage advances from pinned head and yields real seed diff.
        b_line = dict(self.bindings, plan_id="lineage-main")
        l1 = self._preview(self._overrides(0), bindings=b_line)
        self.assertEqual(l1["plan"]["plan_id"], "lineage-main")
        self.assertEqual(l1["plan"]["revision"], 1)
        self._pin(l1, bindings=b_line, overrides=self._overrides(0))

        b_line2 = dict(self.bindings, plan_id="lineage-main")
        l2 = self._preview(self._overrides(1), bindings=b_line2)
        self.assertEqual(l2["plan"]["plan_id"], "lineage-main")
        self.assertEqual(l2["plan"]["revision"], 2)
        seed_changes = [c for c in l2["changes"] if c.get("field") in ("parameters.seed", "overrides.seed")]
        self.assertTrue(seed_changes, l2["changes"])
        self.assertEqual((seed_changes[0]["before"], seed_changes[0]["after"]), (0, 1))
        self._pin(l2, bindings=b_line2, overrides=self._overrides(1))

        r_bad_prior = self.client.post(self.base + "/plans/preview", json={
            "bindings": b_line2, "overrides": self._overrides(1),
            "prior_plan_digest": pa["plan_digest"]})
        self.assertEqual(r_bad_prior.status_code, 400, r_bad_prior.text)

        b_other = dict(self.bindings, plan_id="lineage-other")
        other = self._preview(self._overrides(5), bindings=b_other)
        self.assertEqual(other["plan"]["plan_id"], "lineage-other")
        self.assertEqual(other["plan"]["revision"], 1)

        lst = self.client.get(self.base + "/plans")
        self.assertEqual(lst.status_code, 200)
        self.assertTrue(any(i["plan_digest"] == l2["plan_digest"] for i in lst.json()["items"]))
        got = self.client.get(f"{self.base}/plans/lineage-main")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["plan_digest"], l2["plan_digest"])
        self.assertEqual(got.json()["plan"]["state"], "READY")
        self._assert_no_authority(got.json())

    def test_strict_bodies_reject_confirmation_digest_and_missing_confirmation_id(self):
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]

        r_unconfirmed = self._confirm(pid, pdg, pfdg, confirmed=False, expected=400)
        self.assertTrue(r_unconfirmed["field_errors"])
        self._confirm(pid, pdg, pfdg, confirmed="true", expected=422)
        self._confirm(pid, pdg, pfdg, extra={"actor": "attacker"}, expected=422)

        conf = self._confirm(pid, pdg, pfdg, request_key="cf-strict")
        cid = conf["confirmation_id"]
        self.assertEqual(conf["actor"], "HUMAN")

        run_url = f"{self.base}/plans/{pid}/runs"
        base_run = {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                    "request_key": "rk-strict-body", "confirmation_id": cid}
        for extra in (
            {"plan": p["plan"]},
            {"preflight": p["preflight"]},
            {"actor": "attacker"},
            {"background": True},
            {"training_authorized": True},
            {"confirmation_digest": "a" * 64},  # P2-3: field removed -> StrictBody 422
        ):
            r_extra = self.client.post(run_url, json={**base_run, **extra})
            self.assertEqual(r_extra.status_code, 422, (list(extra.keys()), r_extra.text))

        r_missing_cid = self.client.post(run_url, json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-no-cid"})
        self.assertEqual(r_missing_cid.status_code, 422, r_missing_cid.text)

        self._run(pid, pdg, pfdg, cid, "rk-strict-body", confirmed=False, expected=409)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 1)
        self.assertEqual(self._run_intent_count(), 0)

    def test_runs_never_mints_confirmation_and_idempotency_binds_confirmation_id(self):
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]

        # /runs before any /confirm must fail and create ZERO confirmation rows.
        self._run(pid, pdg, pfdg, "made-up-cid", "rk-no-prior-confirm", expected=409)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 0)
        self.assertEqual(self._run_intent_count(), 0)

        conf = self._confirm(pid, pdg, pfdg, request_key="cf-only-1")
        cid = conf["confirmation_id"]
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 1)

        b1 = self._run(pid, pdg, pfdg, cid, "rk-idem-1")
        self.assertTrue(b1["run_id"])
        self.assertEqual(b1["run_id"], b1["id"])
        self.assertEqual(b1["state"], "HOLD")
        self.assertIs(b1["replayed"], False)
        self.assertIs(b1["execution_started"], False)
        self.assertEqual(b1["confirmation_id"], cid)
        self._assert_no_authority(b1)
        self.assertIs(b1["cuda_context_resident"], False)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 1,
                         "/runs must never mint confirmation rows")

        b_replay = self._run(pid, pdg, pfdg, cid, "rk-idem-1")
        self.assertEqual(b_replay["run_id"], b1["run_id"])
        self.assertIs(b_replay["replayed"], True)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 1)

        conf2 = self._confirm(pid, pdg, pfdg, request_key="cf-only-2")
        cid2 = conf2["confirmation_id"]
        self.assertNotEqual(cid2, cid)
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.pid), 2)
        r_diff_cid = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-idem-1", "confirmation_id": cid2})
        self.assertEqual(r_diff_cid.status_code, 409, r_diff_cid.text)
        self.assertIn("IDEMPOTENCY_KEY_CONFLICT", r_diff_cid.json()["reasons"])

        p1 = self._preview(self._overrides(1))
        self._pin(p1, overrides=self._overrides(1))
        r_diff_p = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True, "request_key": "rk-idem-1", "confirmation_id": cid})
        self.assertEqual(r_diff_p.status_code, 409)
        self.assertIn("IDEMPOTENCY_KEY_CONFLICT", r_diff_p.json()["reasons"])

        legacy = self.client.get(self.base + "/runs")
        self.assertEqual(legacy.status_code, 200)
        self.assertNotIn(b1["run_id"], {r.get("id") for r in legacy.json()})

    def test_revoked_confirmation_blocks_runs_and_request_key_replay_but_new_key_reconfirms(self):
        self.svc.environments.ttl_seconds = 10000.0
        _store_snapshot(self.svc, self.pid, self.fx["env_ref"], now=1000.0, ttl=10000.0)
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]

        conf = self._confirm(pid, pdg, pfdg, request_key="cf-rev-key-1")
        cid = conf["confirmation_id"]
        self._run(pid, pdg, pfdg, cid, "rk-pre-revoke")

        self.store.revoke_confirmation(self.pid, cid, actor="HUMAN", reason="user revoked",
                                       now=self.now[0])
        self.assertIsNone(self.store.find_confirmation(self.pid, cid))

        # P1-2: same request_key replay after revocation MUST be refused (never confirmation_valid=True).
        r_replay = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "cf-rev-key-1"})
        self.assertEqual(r_replay.status_code, 409, r_replay.text)
        self.assertIsNot(r_replay.json().get("confirmation_valid"), True)

        # P2-1: /runs with revoked confirmation_id is refused by default flow.
        r_run_rev = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-after-revoke", "confirmation_id": cid})
        self.assertEqual(r_run_rev.status_code, 409, r_run_rev.text)
        self.assertIn("CONFIRMATION_REQUIRED", r_run_rev.json()["reasons"])

        # Caller using a NEW request_key gets a fresh valid confirmation and can submit again.
        conf_new = self._confirm(pid, pdg, pfdg, request_key="cf-rev-key-2")
        cid_new = conf_new["confirmation_id"]
        self.assertNotEqual(cid_new, cid)
        self.assertIs(conf_new["confirmation_valid"], True)
        b_new = self._run(pid, pdg, pfdg, cid_new, "rk-after-revoke-2")
        self.assertEqual(b_new["confirmation_id"], cid_new)
        self.assertEqual(b_new["state"], "HOLD")

    def test_expired_confirmation_blocks_runs_and_request_key_replay_but_new_key_reconfirms(self):
        self.svc.environments.ttl_seconds = 10000.0
        _store_snapshot(self.svc, self.pid, self.fx["env_ref"], now=1000.0, ttl=10000.0)
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]

        conf = self._confirm(pid, pdg, pfdg, request_key="cf-exp-key-1")
        cid, expires_at = conf["confirmation_id"], conf["expires_at"]

        self.now[0] = expires_at + 2.0

        r_replay = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "cf-exp-key-1"})
        self.assertEqual(r_replay.status_code, 409, r_replay.text)
        self.assertIsNot(r_replay.json().get("confirmation_valid"), True)

        r_run = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-after-exp", "confirmation_id": cid})
        self.assertEqual(r_run.status_code, 409, r_run.text)
        self.assertIn("CONFIRMATION_REQUIRED", r_run.json()["reasons"])

        conf2 = self._confirm(pid, pdg, pfdg, request_key="cf-exp-key-2")
        self.assertNotEqual(conf2["confirmation_id"], cid)
        self._run(pid, pdg, pfdg, conf2["confirmation_id"], "rk-after-exp-2")

    def test_cross_project_isolation_and_foreign_binding_refs(self):
        p = self._preview()
        self._pin(p)
        plan_id = p["plan"]["plan_id"]
        conf = self._confirm(plan_id, p["plan_digest"], p["preflight_digest"])
        cid = conf["confirmation_id"]

        other_base = f"/api/v1/projects/{self.other_pid}"
        r_run_b = self.client.post(f"{other_base}/plans/{plan_id}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "request_key": "rk-cross-proj", "confirmation_id": cid})
        self.assertEqual(r_run_b.status_code, 404, r_run_b.text)
        r_conf_b = self.client.post(f"{other_base}/plans/{plan_id}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(r_conf_b.status_code, 404, r_conf_b.text)
        self.assertEqual(self.client.get(f"{other_base}/plans/{plan_id}").status_code, 404)
        lst_b = self.client.get(other_base + "/plans").json()["items"]
        self.assertFalse(any(i["plan_digest"] == p["plan_digest"] for i in lst_b))
        self.assertEqual(_plan_table_count(self.store, "confirmations", self.other_pid), 0)

        foreign_env = dict(self.fx["env_ref"], project_id=self.other_pid)
        b_foreign = dict(self.bindings, environment=foreign_env)
        r_fp = self.client.post(self.base + "/plans/preview", json={
            "bindings": b_foreign, "overrides": self._overrides(0)})
        self.assertEqual(r_fp.status_code, 200)
        pf = r_fp.json()["preflight"]
        self.assertEqual(pf["state"], "BLOCKED")
        self.assertIn("CROSS_PROJECT_REFERENCE", pf["blockers"])
        self.assertIs(pf["can_confirm"], False)

        self.assertEqual(self.client.post("/api/v1/projects/no-such-project/plans/preview",
                                          json={"bindings": {}, "overrides": {}}).status_code, 404)

    def test_digest_mismatch_tamper_and_wrong_plan_id_rejected(self):
        p0 = self._preview(self._overrides(0))
        p1 = self._preview(self._overrides(1))
        self._pin(p0, overrides=self._overrides(0))
        self._pin(p1, overrides=self._overrides(1))

        mix_run = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-mix-1", "confirmation_id": "x"})
        self.assertEqual(mix_run.status_code, 409, mix_run.text)
        self.assertTrue(any("MISMATCH" in r for r in mix_run.json()["reasons"]), mix_run.json())

        mix_conf = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/confirm", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True})
        self.assertGreaterEqual(mix_conf.status_code, 400)
        self.assertNotEqual(mix_conf.status_code, 200)

        wrong_id = self.client.post(f"{self.base}/plans/plan-wrong-id/runs", json={
            "plan_digest": p0["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-wrong-id", "confirmation_id": "x"})
        self.assertEqual(wrong_id.status_code, 409, wrong_id.text)

        fake_run = self.client.post(f"{self.base}/plans/{p0['plan']['plan_id']}/runs", json={
            "plan_digest": "0" * 64, "preflight_digest": "1" * 64,
            "confirmed": True, "request_key": "rk-fake-dg", "confirmation_id": "x"})
        self.assertIn(fake_run.status_code, (404, 409))
        self.assertNotEqual(fake_run.status_code, 202)

        raw = sqlite3.connect(str(self.store.path))
        try:
            raw.execute("DROP TRIGGER IF EXISTS plan_records_no_update")
            body = dict(self.store.get_plan(self.pid, p1["plan_digest"]))
            body["overrides"] = dict(body["overrides"], seed=424242)
            raw.execute("UPDATE plan_records SET body_json=? WHERE project_id=? AND plan_digest=?",
                        (json.dumps(body), self.pid, p1["plan_digest"]))
            raw.commit()
        finally:
            raw.close()
        tamp_run = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True, "request_key": "rk-tamper-1", "confirmation_id": "x"})
        self.assertEqual(tamp_run.status_code, 409, tamp_run.text)
        tamp_conf = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/confirm", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True})
        self.assertEqual(tamp_conf.status_code, 409, tamp_conf.text)

    def test_snapshot_expiry_invalidates_preflight_confirm_and_run(self):
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]
        cid = self._confirm(pid, pdg, pfdg)["confirmation_id"]

        self.now[0] = 1065.0
        re_preview = self._preview(self._overrides(0))
        self.assertEqual(re_preview["preflight"]["state"], "BLOCKED")
        self.assertIn("SNAPSHOT_STALE", re_preview["preflight"]["blockers"])

        self._confirm(pid, pdg, pfdg, request_key="cf-stale-after", expected=409)

        r_run_stale = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-after-stale", "confirmation_id": cid})
        self.assertEqual(r_run_stale.status_code, 409, r_run_stale.text)
        self.assertIn("SNAPSHOT_STALE", r_run_stale.json()["reasons"])
        self.assertEqual(self._run_intent_count(), 0)

    def test_live_fit_revocation_blocks_even_with_valid_stored_confirmation(self):
        p = self._preview(self._overrides(0))
        self._pin(p)
        pid, pdg, pfdg = p["plan"]["plan_id"], p["plan_digest"], p["preflight_digest"]
        cid = self._confirm(pid, pdg, pfdg)["confirmation_id"]

        self.fit.admitted = False
        calls_before = len(self.fit.calls)

        r_conf = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
        self.assertEqual(r_conf.status_code, 409, r_conf.text)

        r_run = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "rk-after-fit-revoke", "confirmation_id": cid})
        self.assertEqual(r_run.status_code, 409, r_run.text)
        self.assertTrue(r_run.json()["reasons"])
        self.assertGreater(len(self.fit.calls), calls_before,
                           "/runs must re-run live FIT verifier even with valid store confirmation")
        self.assertEqual(self._run_intent_count(), 0)

    def test_save_passthrough_prior_plan_digest_symmetric_preview_save_confirm_run(self):
        # Initial pinned revision 1 (default content-derived plan_id).
        p1 = self._preview(self._overrides(0))
        self._pin(p1, overrides=self._overrides(0))
        rev1_digest = p1["plan_digest"]
        self.assertEqual(p1["plan"]["revision"], 1)

        # Preview seed=1 with explicit prior_plan_digest -> revision 2 in rev1 lineage.
        r_prev2 = self.client.post(self.base + "/plans/preview", json={
            "bindings": self.bindings, "overrides": self._overrides(1),
            "prior_plan_digest": rev1_digest})
        self.assertEqual(r_prev2.status_code, 200, r_prev2.text)
        p2 = r_prev2.json()
        self.assertEqual(p2["plan"]["revision"], 2, p2["plan"])
        self.assertEqual(p2["plan"]["plan_id"], p1["plan"]["plan_id"])
        self.assertEqual(p2["plan"]["parent_digest"], rev1_digest)

        # Save WITHOUT matching prior_plan_digest mismatches context -> 409 (asymmetry guard).
        r_asym_save = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings, "overrides": self._overrides(1),
            "preview_digest": p2["plan_digest"]})
        self.assertEqual(r_asym_save.status_code, 409, r_asym_save.text)

        # Positive: PlanSaveInput prior_plan_digest symmetric pass-through pins exact rev2.
        r_save2 = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings, "overrides": self._overrides(1),
            "preview_digest": p2["plan_digest"], "prior_plan_digest": rev1_digest})
        self.assertEqual(r_save2.status_code, 200, r_save2.text)
        self.assertEqual(r_save2.json()["plan"]["plan_digest"], p2["plan_digest"])
        self.assertEqual(r_save2.json()["plan"]["revision"], 2)

        # Pinned rev2 can be explicitly confirmed and submitted by confirmation_id.
        conf = self._confirm(p2["plan"]["plan_id"], p2["plan_digest"], p2["preflight_digest"],
                             request_key="cf-sym-rev2")
        self.assertIs(conf["confirmation_valid"], True)
        b = self._run(p2["plan"]["plan_id"], p2["plan_digest"], p2["preflight_digest"],
                      conf["confirmation_id"], "rk-sym-rev2")
        self.assertEqual(b["state"], "HOLD")
        self.assertEqual(b["plan_digest"], p2["plan_digest"])

    def test_confirm_overrides_drift_rejected(self):
        p = self._preview(self._overrides(0))
        self._pin(p)
        r_drift = self.client.post(f"{self.base}/plans/{p['plan']['plan_id']}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "overrides": {"seed": 1}})
        self.assertGreaterEqual(r_drift.status_code, 400)
        self.assertNotEqual(r_drift.status_code, 200)


class PlanCompilerLiveUvicornHttpTests(unittest.TestCase):
    """Real HTTP over TCP sockets against a live uvicorn server (127.0.0.1, ephemeral port)."""

    def test_real_http_end_to_end_pin_confirm_runs_revoke_and_stale(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        now = [1000.0]
        svc = ApplicationService(str(root / "app"), approved_roots=[str(root)])
        self.addCleanup(svc.close)
        svc._r6_05c_clock = lambda: now[0]
        pid_a = svc.create_project("live-a", "translation")["id"]
        pid_b = svc.create_project("live-b", "translation")["id"]
        fx = _seed_service(svc, root, pid_a, now=1000.0, ttl=60.0)
        now[0] = 1002.0

        app = create_app(svc, allowed_hosts=("127.0.0.1",))
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                access_log=False, loop="asyncio")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 20.0
        while (not server.started or not getattr(server, "servers", None)) and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(server.started and server.servers, "uvicorn server failed to start in time")
        port = server.servers[0].sockets[0].getsockname()[1]

        def do_http(method, path, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            try:
                headers = {"Accept": "application/json"}
                payload = None
                if body is not None:
                    payload = json.dumps(body).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8"))
            finally:
                conn.close()

        try:
            base_a = f"/api/v1/projects/{pid_a}"
            st, prev = do_http("POST", base_a + "/plans/preview", {
                "bindings": fx["bindings"],
                "overrides": {"seed": 0, "rank": 16, "backend": "transformers_trl"},
            })
            self.assertEqual(st, 200, prev)
            self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
            self.assertIs(prev["plan"]["training_authorized"], False)
            self.assertIs(prev["preflight"]["cuda_context_resident"], False)
            pid = prev["plan"]["plan_id"]
            pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]

            st, c0 = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
            self.assertEqual(st, 404, c0)

            st, save = do_http("POST", base_a + "/plans", {
                "bindings": fx["bindings"],
                "overrides": {"seed": 0, "rank": 16, "backend": "transformers_trl"},
                "preview_digest": pdg,
            })
            self.assertEqual(st, 200, save)
            self.assertEqual(save["plan"]["plan_digest"], pdg)

            st, r0 = do_http("POST", f"{base_a}/plans/{pid}/runs", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "live-http-no-cf", "confirmation_id": "none"})
            self.assertEqual(st, 409, r0)

            st, conf = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "live-cf-key-1"})
            self.assertEqual(st, 200, conf)
            self.assertEqual(conf["actor"], "HUMAN")
            self.assertIs(conf["confirmation_valid"], True)
            cid = conf["confirmation_id"]

            run_body = {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                        "request_key": "live-http-rk-1", "confirmation_id": cid}
            st, r1 = do_http("POST", f"{base_a}/plans/{pid}/runs", run_body)
            self.assertEqual(st, 202, r1)
            self.assertTrue(r1["run_id"])
            self.assertEqual(r1["state"], "HOLD")
            self.assertIs(r1["replayed"], False)
            self.assertIs(r1["training_authorized"], False)
            self.assertIs(r1["runnable"], False)
            self.assertIs(r1["autostart"], False)

            st, r2 = do_http("POST", f"{base_a}/plans/{pid}/runs", run_body)
            self.assertEqual(st, 202, r2)
            self.assertEqual(r2["run_id"], r1["run_id"])
            self.assertIs(r2["replayed"], True)

            st, rc = do_http("POST", f"{base_a}/plans/{pid}/runs", {
                **run_body, "confirmation_digest": "a" * 64})
            self.assertEqual(st, 422, rc)

            st, cross = do_http("POST", f"/api/v1/projects/{pid_b}/plans/{pid}/runs", run_body)
            self.assertEqual(st, 404, cross)

            store = svc.__dict__["_r6_05c_plan_authority"]
            store.revoke_confirmation(pid_a, cid, actor="HUMAN", reason="live revoke", now=now[0])
            st, r_rev = do_http("POST", f"{base_a}/plans/{pid}/runs", {
                **run_body, "request_key": "live-http-after-revoke"})
            self.assertEqual(st, 409, r_rev)
            self.assertIn("CONFIRMATION_REQUIRED", r_rev.get("reasons", []))
            st, c_rev = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "live-cf-key-1"})
            self.assertEqual(st, 409, c_rev)

            st, conf2 = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "live-cf-key-2"})
            self.assertEqual(st, 200, conf2)
            cid2 = conf2["confirmation_id"]

            now[0] = 1100.0
            st, c2 = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "live-cf-key-3"})
            self.assertEqual(st, 409, c2)
            self.assertIn("SNAPSHOT_STALE", c2.get("reasons", []))

            st, r3 = do_http("POST", f"{base_a}/plans/{pid}/runs", {
                **run_body, "confirmation_id": cid2, "request_key": "live-http-rk-after-stale"})
            self.assertEqual(st, 409, r3)
            self.assertIn("SNAPSHOT_STALE", r3.get("reasons", []))

            st, p_stale = do_http("POST", base_a + "/plans/preview", {
                "bindings": fx["bindings"],
                "overrides": {"seed": 0, "rank": 16, "backend": "transformers_trl"}})
            self.assertEqual(st, 200, p_stale)
            self.assertEqual(p_stale["preflight"]["state"], "BLOCKED")
            self.assertIn("SNAPSHOT_STALE", p_stale["preflight"]["blockers"])

            st, legacy = do_http("GET", base_a + "/runs")
            self.assertEqual(st, 200, legacy)
        finally:
            server.should_exit = True
            thread.join(timeout=20.0)
        self.assertFalse(thread.is_alive(), "uvicorn thread did not stop cleanly")


if __name__ == "__main__":
    unittest.main()
