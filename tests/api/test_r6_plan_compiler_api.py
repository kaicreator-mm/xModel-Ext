"""R6 05C plan compiler HTTP API integration tests (CPU-only, offline, no GPU/CUDA).

Covers real FastAPI routing/middleware/Pydantic/ApplicationService/compiler_for_service/
shared PlanAuthorityStore through:
1) fastapi.testclient.TestClient (ASGI transport), and
2) a real uvicorn HTTP server bound to 127.0.0.1:<ephemeral> queried over real TCP sockets.

Server-side external dataset admission registry is replaced at the service's internal
registry seam by an explicitly labelled FIT test double so tests can also simulate LIVE
FIT revocation after preview. Models, objective, template, environment spec, stored
capability snapshot, protocol and stores are all real persisted ApplicationService data.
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
from xmodel_ext.workflow.plan_compiler import PlanCompiler  # noqa: F401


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

    Returns real signed-identity Admission contract objects with admitted True/False.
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
    snap = FX.make_gpu_snapshot(pid=pid, env_id="env-gpu", sampled_at=now, ttl=ttl)
    sd = snap.to_dict()
    sd["ref"] = dict(env_ref)
    sd["environment_id"] = env_ref["id"]
    svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))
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

        # Hard tripwires: 05C plan HTTP routes must never probe environments or call
        # legacy model-loading preflight routes.
        def forbidden(*args, **kwargs):
            raise AssertionError("05C plan API must not probe environments or run legacy preflight")

        self.svc.environment_probe = forbidden
        self.svc.plan_preflight = forbidden
        self.svc.environments.probe = forbidden
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))
        self.base = f"/api/v1/projects/{self.pid}"

    def _preview(self, overrides=None, bindings=None, expected=200):
        r = self.client.post(self.base + "/plans/preview", json={
            "bindings": bindings if bindings is not None else self.bindings,
            "overrides": overrides if overrides is not None else {"seed": 0, "rank": 16,
                                                                    "backend": "transformers_trl"},
        })
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def _assert_no_authority(self, payload):
        for key in ("runnable", "training_authorized", "autostart"):
            self.assertIsNot(payload.get(key), True, key)
            self.assertIs(payload.get(key), False, key)

    def test_preview_save_contract_and_prior_diff_cpu_only(self):
        body = self._preview({"seed": 0, "rank": 16, "backend": "transformers_trl"})
        plan, pf = body["plan"], body["preflight"]
        self.assertEqual(plan["project_id"], self.pid)
        self.assertEqual(pf["project_id"], self.pid)
        self.assertEqual(pf["state"], "READY", pf.get("issues"))
        self.assertEqual(plan["state"], "READY")
        self.assertEqual(plan["parameters"]["seed"], 0, "seed=0 must be preserved")
        self.assertEqual(plan["plan_digest"], pf["plan_digest"])
        self.assertEqual(body["plan_digest"], plan["plan_digest"])
        self.assertEqual(body["preflight_digest"], pf["preflight_digest"])
        self.assertIs(body["confirmation"], None)
        self.assertIs(body["confirmation_valid"], False)
        self.assertIs(pf["cuda_context_resident"], False)
        self.assertIs(pf["gpu_allocated"], False)
        self.assertIs(pf["environment"]["stale"], False)
        self._assert_no_authority(plan)
        self._assert_no_authority(pf)
        self._assert_no_authority(body)
        # Real parameter/graph/resource previews present for RunPreflightView.
        self.assertIn("seed", pf["parameter_preview"])
        self.assertTrue(plan["graph"]["nodes"])
        self.assertTrue(pf["resource_estimate"] or pf["cost_range"])
        self.assertTrue(self.fit.calls, "live FIT admission verifier called during preview")

        # Same content re-preview is idempotent in revision identity.
        again = self._preview({"seed": 0, "rank": 16, "backend": "transformers_trl"})
        self.assertEqual(again["plan_digest"], body["plan_digest"])
        self.assertEqual(again["preflight_digest"], body["preflight_digest"])

        # Edit seed 0 -> 1: new plan_digest and real prior diff, prior preview unchanged.
        p1 = self._preview({"seed": 1, "rank": 16, "backend": "transformers_trl"})
        self.assertNotEqual(p1["plan_digest"], body["plan_digest"])
        self.assertEqual(p1["plan"]["revision"], plan["revision"] + 1)
        self.assertEqual(p1["plan"]["parameters"]["seed"], 1)
        seed_changes = [c for c in p1["changes"] if c.get("field") in ("parameters.seed", "overrides.seed")]
        self.assertTrue(seed_changes, p1["changes"])
        self.assertEqual(seed_changes[0]["before"], 0)
        self.assertEqual(seed_changes[0]["after"], 1)

        # Pin/save verifies preview_digest against fresh server recompute.
        ok_save = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings,
            "overrides": {"seed": 1, "rank": 16, "backend": "transformers_trl"},
            "preview_digest": p1["plan_digest"],
        })
        self.assertEqual(ok_save.status_code, 200, ok_save.text)
        self.assertEqual(ok_save.json()["plan"]["plan_digest"], p1["plan_digest"])

        stale_save = self.client.post(self.base + "/plans", json={
            "bindings": self.bindings,
            "overrides": {"seed": 1, "rank": 16, "backend": "transformers_trl"},
            "preview_digest": body["plan_digest"],
        })
        self.assertEqual(stale_save.status_code, 409, stale_save.text)
        self.assertIn("PLAN_DIGEST_MISMATCH", stale_save.json()["reasons"])

        # L2 list / detail endpoints scoped to project.
        lst = self.client.get(self.base + "/plans")
        self.assertEqual(lst.status_code, 200)
        self.assertTrue(any(i["plan_digest"] == p1["plan_digest"] for i in lst.json()["items"]))
        got = self.client.get(f"{self.base}/plans/{p1['plan']['plan_id']}")
        self.assertEqual(got.status_code, 200, got.text)
        self.assertEqual(got.json()["plan_digest"], p1["plan_digest"])
        self.assertEqual(got.json()["plan"]["state"], "READY")
        self._assert_no_authority(got.json())

    def test_explicit_confirm_server_actor_and_strict_bodies(self):
        p = self._preview()
        pdg, pfdg, pid = p["plan_digest"], p["preflight_digest"], p["plan"]["plan_id"]

        r_unconfirmed = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": False})
        self.assertEqual(r_unconfirmed.status_code, 400, r_unconfirmed.text)

        for bad in (
            {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": "true"},
            {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "actor": "attacker"},
        ):
            r_bad = self.client.post(f"{self.base}/plans/{pid}/confirm", json=bad)
            self.assertEqual(r_bad.status_code, 422, r_bad.text)

        ok = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
        self.assertEqual(ok.status_code, 200, ok.text)
        conf = ok.json()
        self.assertIs(conf["confirmed"], True)
        self.assertEqual(conf["actor"], "HUMAN", "actor must come from server, never client")
        self.assertEqual(conf["confirmation"]["actor"], "HUMAN")
        self.assertTrue(conf["confirmation_id"])
        self.assertEqual(conf["plan_digest"], pdg)
        self.assertEqual(conf["preflight_digest"], pfdg)
        self._assert_no_authority(conf)
        stored = self.svc.__dict__["_r6_05c_plan_authority"].get_confirmation(
            self.pid, confirmation_id=conf["confirmation_id"])
        self.assertEqual(stored["actor"], "HUMAN")

        # Client-supplied plan/preflight bodies or authority/background flags are never accepted.
        run_url = f"{self.base}/plans/{pid}/runs"
        base_run = {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                    "request_key": "rk-strict-body"}
        for extra in (
            {"plan": dict(p["plan"], state="READY", overrides={"seed": 999})},
            {"preflight": dict(p["preflight"], state="READY", blockers=[])},
            {"actor": "attacker"},
            {"background": True},
            {"training_authorized": True},
        ):
            r_extra = self.client.post(run_url, json={**base_run, **extra})
            self.assertEqual(r_extra.status_code, 422, (extra.keys(), r_extra.text))

        r_false = self.client.post(run_url, json={**base_run, "confirmed": False})
        self.assertEqual(r_false.status_code, 409, r_false.text)
        self.assertIn("CONFIRMATION_REQUIRED", r_false.json()["reasons"])
        import sqlite3 as _s
        db = _s.connect(str(self.svc.root / "plan-run-intents.sqlite3"))
        try:
            cnt = db.execute("SELECT COUNT(*) FROM plan_run_intents WHERE request_key=?",
                             ("rk-strict-body",)).fetchone()[0]
        finally:
            db.close()
        self.assertEqual(cnt, 0, "rejected run submissions must persist no run intent")

    def test_run_submit_hold_idempotency_and_key_conflict(self):
        p0 = self._preview({"seed": 0, "rank": 16, "backend": "transformers_trl"})
        p1 = self._preview({"seed": 1, "rank": 16, "backend": "transformers_trl"})
        run_url = f"{self.base}/plans/{p0['plan']['plan_id']}/runs"

        r1 = self.client.post(run_url, json={
            "plan_digest": p0["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-idem-1"})
        self.assertEqual(r1.status_code, 202, r1.text)
        b1 = r1.json()
        self.assertTrue(b1["run_id"])
        self.assertEqual(b1["run_id"], b1["id"])
        self.assertEqual(b1["state"], "HOLD", "05C run intent must stay HOLD, never auto-run")
        self.assertIs(b1["replayed"], False)
        self.assertIs(b1["execution_started"], False)
        self.assertIs(b1["auto_executed"], False)
        self._assert_no_authority(b1)
        self.assertIs(b1["cuda_context_resident"], False)

        # Confirmation actually persisted server-side under shared PlanAuthorityStore.
        store = self.svc.__dict__["_r6_05c_plan_authority"]
        conf = store.get_confirmation(self.pid, confirmation_id=b1["confirmation_id"])
        self.assertEqual(conf["actor"], "HUMAN")
        self.assertEqual(conf["plan_digest"], p0["plan_digest"])

        # Same key + identical content -> existing run returned (replayed=True, same run_id).
        r_replay = self.client.post(run_url, json={
            "plan_digest": p0["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-idem-1"})
        self.assertEqual(r_replay.status_code, 202, r_replay.text)
        self.assertEqual(r_replay.json()["run_id"], b1["run_id"])
        self.assertIs(r_replay.json()["replayed"], True)
        self.assertEqual(r_replay.json()["confirmation_id"], b1["confirmation_id"])

        # Same key + different content -> 409 conflict.
        r_conflict = self.client.post(run_url, json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True, "request_key": "rk-idem-1"})
        self.assertEqual(r_conflict.status_code, 409, r_conflict.text)
        self.assertIn("IDEMPOTENCY_KEY_CONFLICT", r_conflict.json()["reasons"])

        # Same path plan_id with seed=1 plan_digest/preflight_digest: plan_id lineage is shared,
        # digests match each other so allowed only after its own fresh live verify; different request_key.
        r_new_key = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True, "request_key": "rk-idem-2"})
        self.assertEqual(r_new_key.status_code, 202, r_new_key.text)
        self.assertNotEqual(r_new_key.json()["run_id"], b1["run_id"])

        # Legacy /runs API remains compatible and is not polluted by 05C HOLD intents.
        legacy = self.client.get(self.base + "/runs")
        self.assertEqual(legacy.status_code, 200, legacy.text)
        legacy_ids = {row.get("id") for row in legacy.json()}
        self.assertNotIn(b1["run_id"], legacy_ids)

        # Supplied bogus confirmation_id hint is never honored as authority.
        r_bad_cid = self.client.post(f"{self.base}/plans/{p0['plan']['plan_id']}/runs", json={
            "plan_digest": p0["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-bad-cid", "confirmation_id": "nonexistent-cid"})
        self.assertEqual(r_bad_cid.status_code, 409, r_bad_cid.text)
        self.assertTrue(r_bad_cid.json()["reasons"])

    def test_cross_project_isolation_and_foreign_binding_refs(self):
        p = self._preview()
        plan_id = p["plan"]["plan_id"]
        confirm_a = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(confirm_a.status_code, 200, confirm_a.text)

        other_base = f"/api/v1/projects/{self.other_pid}"
        r_run_b = self.client.post(f"{other_base}/plans/{plan_id}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "request_key": "rk-cross-proj"})
        self.assertEqual(r_run_b.status_code, 404, r_run_b.text)
        self.assertIsNot(r_run_b.json().get("runnable"), True)

        r_conf_b = self.client.post(f"{other_base}/plans/{plan_id}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(r_conf_b.status_code, 404, r_conf_b.text)
        r_get_b = self.client.get(f"{other_base}/plans/{plan_id}")
        self.assertEqual(r_get_b.status_code, 404)
        lst_b = self.client.get(other_base + "/plans").json()["items"]
        self.assertFalse(any(i["plan_digest"] == p["plan_digest"] for i in lst_b))

        # Foreign project refs inside bindings are flagged CROSS_PROJECT_REFERENCE (BLOCKED).
        foreign_env = dict(self.fx["env_ref"], project_id=self.other_pid)
        b_foreign = dict(self.bindings, environment=foreign_env)
        r_fp = self.client.post(self.base + "/plans/preview", json={
            "bindings": b_foreign, "overrides": {"seed": 0, "backend": "transformers_trl"}})
        self.assertEqual(r_fp.status_code, 200, r_fp.text)
        pf = r_fp.json()["preflight"]
        self.assertEqual(pf["state"], "BLOCKED")
        self.assertIn("CROSS_PROJECT_REFERENCE", pf["blockers"])
        self.assertIs(pf["plannable"], False)
        self.assertIs(pf["can_confirm"], False)

        # Blocked preflight cannot be confirmed or submitted.
        r_conf_blocked = self.client.post(f"{self.base}/plans/{r_fp.json()['plan']['plan_id']}/confirm", json={
            "plan_digest": r_fp.json()["plan_digest"],
            "preflight_digest": r_fp.json()["preflight_digest"], "confirmed": True})
        self.assertGreaterEqual(r_conf_blocked.status_code, 400)
        self.assertNotEqual(r_conf_blocked.status_code, 200)

        # Unknown project in route is 404, never creates cross-project state.
        r_missing = self.client.post("/api/v1/projects/no-such-project/plans/preview",
                                     json={"bindings": {}, "overrides": {}})
        self.assertEqual(r_missing.status_code, 404)

    def test_digest_mismatch_tamper_and_wrong_plan_id_rejected(self):
        p0 = self._preview({"seed": 0, "rank": 16, "backend": "transformers_trl"})
        p1 = self._preview({"seed": 1, "rank": 16, "backend": "transformers_trl"})

        # Seed-1 plan_digest paired with seed-0 preflight_digest must never pass.
        mix_run = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-mix-1"})
        self.assertEqual(mix_run.status_code, 409, mix_run.text)
        self.assertTrue(any("MISMATCH" in r for r in mix_run.json()["reasons"]), mix_run.json())

        mix_conf = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/confirm", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True})
        self.assertGreaterEqual(mix_conf.status_code, 400)
        self.assertNotEqual(mix_conf.status_code, 200)

        # Path plan_id mismatch with stored plan_digest.
        wrong_id = self.client.post(f"{self.base}/plans/plan-wrong-id/runs", json={
            "plan_digest": p0["plan_digest"], "preflight_digest": p0["preflight_digest"],
            "confirmed": True, "request_key": "rk-wrong-id"})
        self.assertEqual(wrong_id.status_code, 409, wrong_id.text)

        # Unknown / fabricated digest (never previewed by server) rejected.
        fake_run = self.client.post(f"{self.base}/plans/{p0['plan']['plan_id']}/runs", json={
            "plan_digest": "0" * 64, "preflight_digest": "1" * 64,
            "confirmed": True, "request_key": "rk-fake-dg"})
        self.assertIn(fake_run.status_code, (404, 409))
        self.assertNotEqual(fake_run.status_code, 202)

        # Direct storage body tamper (bypassing SQL append-only trigger) is detected on read.
        store = self.svc.__dict__["_r6_05c_plan_authority"]
        db_path = store.path
        raw = sqlite3.connect(str(db_path))
        try:
            raw.execute("DROP TRIGGER IF EXISTS plan_records_no_update")
            body = dict(store.get_plan(self.pid, p1["plan_digest"]))
            body["overrides"] = dict(body["overrides"], seed=424242)
            raw.execute("UPDATE plan_records SET body_json=? WHERE project_id=? AND plan_digest=?",
                        (json.dumps(body), self.pid, p1["plan_digest"]))
            raw.commit()
        finally:
            raw.close()
        tamp_run = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/runs", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True, "request_key": "rk-tamper-1"})
        self.assertEqual(tamp_run.status_code, 409, tamp_run.text)
        tamp_conf = self.client.post(f"{self.base}/plans/{p1['plan']['plan_id']}/confirm", json={
            "plan_digest": p1["plan_digest"], "preflight_digest": p1["preflight_digest"],
            "confirmed": True})
        self.assertEqual(tamp_conf.status_code, 409, tamp_conf.text)

    def test_snapshot_expiry_invalidates_preflight_confirm_and_run(self):
        self.now[0] = 1005.0
        p = self._preview()
        self.assertEqual(p["preflight"]["state"], "READY")
        pid = p["plan"]["plan_id"]
        conf = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(conf.status_code, 200, conf.text)
        cid = conf.json()["confirmation_id"]

        # Advance past snapshot TTL (sampled_at=1000, ttl=60 -> stale after 1060).
        self.now[0] = 1065.0
        re_preview = self._preview()
        self.assertEqual(re_preview["preflight"]["state"], "BLOCKED")
        self.assertIn("SNAPSHOT_STALE", re_preview["preflight"]["blockers"])
        self.assertIs(re_preview["preflight"]["environment"]["stale"], True)
        self.assertIs(re_preview["preflight"]["can_confirm"], False)

        r_conf_old = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(r_conf_old.status_code, 409, r_conf_old.text)
        self.assertIn("SNAPSHOT_STALE", r_conf_old.json()["reasons"])

        r_run_stale = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "request_key": "rk-after-stale"})
        self.assertEqual(r_run_stale.status_code, 409, r_run_stale.text)
        self.assertIn("SNAPSHOT_STALE", r_run_stale.json()["reasons"])

        # Even an unexpired stored confirmation receipt cannot override stale snapshot.
        r_run_old_cid = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "confirmation_id": cid, "request_key": "rk-after-stale-cid"})
        self.assertEqual(r_run_old_cid.status_code, 409, r_run_old_cid.text)
        self.assertIn("SNAPSHOT_STALE", r_run_old_cid.json()["reasons"])

        db = sqlite3.connect(str(self.svc.root / "plan-run-intents.sqlite3"))
        try:
            cnt = db.execute("SELECT COUNT(*) FROM plan_run_intents WHERE request_key LIKE 'rk-after-stale%'") \
                .fetchone()[0]
        finally:
            db.close()
        self.assertEqual(cnt, 0, "stale snapshot run submissions must not persist run intents")

    def test_live_fit_revocation_after_preflight_blocks_confirm_and_run(self):
        self.now[0] = 1005.0
        p = self._preview()
        self.assertEqual(p["preflight"]["state"], "READY")
        pid = p["plan"]["plan_id"]
        calls_after_preview = len(self.fit.calls)

        # Revoke FIT admission in the server registry AFTER preflight was READY.
        self.fit.admitted = False
        r_conf = self.client.post(f"{self.base}/plans/{pid}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True})
        self.assertEqual(r_conf.status_code, 409, r_conf.text)
        self.assertTrue(r_conf.json()["reasons"])
        self.assertGreater(len(self.fit.calls), calls_after_preview,
                           "confirm must run live FIT verifier, not trust stored preflight")

        r_run = self.client.post(f"{self.base}/plans/{pid}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "request_key": "rk-after-fit-revoke"})
        self.assertEqual(r_run.status_code, 409, r_run.text)
        self.assertTrue(r_run.json()["reasons"])
        self.assertNotEqual(r_run.json().get("state"), "HOLD")

    def test_expired_confirmation_id_and_overrides_drift_rejected(self):
        # Long-lived snapshot so only confirmation expiry triggers the rejection.
        self.tmp_extra = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_extra.cleanup)
        svc = ApplicationService(str(Path(self.tmp_extra.name) / "app"),
                                 approved_roots=[self.tmp_extra.name])
        self.addCleanup(svc.close)
        now = [1000.0]
        svc._r6_05c_clock = lambda: now[0]
        pid = svc.create_project("exp-conf", "translation")["id"]
        fx = _seed_service(svc, Path(self.tmp_extra.name), pid, now=1000.0, ttl=10000.0)
        client = TestClient(create_app(svc, allowed_hosts=("testserver",)))
        base = f"/api/v1/projects/{pid}"
        r_p = client.post(base + "/plans/preview", json={
            "bindings": fx["bindings"], "overrides": {"seed": 0, "backend": "transformers_trl"}})
        self.assertEqual(r_p.status_code, 200, r_p.text)
        p = r_p.json()
        self.assertEqual(p["preflight"]["state"], "READY", p["preflight"]["issues"])

        c = client.post(f"{base}/plans/{p['plan']['plan_id']}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "request_key": "cf-exp-1"})
        self.assertEqual(c.status_code, 200, c.text)
        expires_at = c.json()["expires_at"]
        cid = c.json()["confirmation_id"]

        # Advance past confirmation expiry while snapshot is still fresh.
        now[0] = expires_at + 5.0
        r_run = client.post(f"{base}/plans/{p['plan']['plan_id']}/runs", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "confirmation_id": cid, "request_key": "rk-exp-conf-1"})
        self.assertEqual(r_run.status_code, 409, r_run.text)
        self.assertTrue(r_run.json()["reasons"])

        # Overrides drift supplied to confirm is rejected (seed=0 vs seed=1).
        r_drift = client.post(f"{base}/plans/{p['plan']['plan_id']}/confirm", json={
            "plan_digest": p["plan_digest"], "preflight_digest": p["preflight_digest"],
            "confirmed": True, "overrides": {"seed": 1}})
        self.assertGreaterEqual(r_drift.status_code, 400)
        self.assertNotEqual(r_drift.status_code, 200)


class PlanCompilerLiveUvicornHttpTests(unittest.TestCase):
    """Real HTTP over TCP sockets against a live uvicorn server (127.0.0.1, ephemeral port)."""

    def test_real_http_end_to_end_preview_confirm_runs_and_stale_rejection(self):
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
            self.assertEqual(prev["plan"]["project_id"], pid_a)
            self.assertIs(prev["plan"]["training_authorized"], False)
            self.assertIs(prev["preflight"]["cuda_context_resident"], False)
            pid = prev["plan"]["plan_id"]
            pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]

            st, save = do_http("POST", base_a + "/plans", {
                "bindings": fx["bindings"],
                "overrides": {"seed": 0, "rank": 16, "backend": "transformers_trl"},
                "preview_digest": pdg,
            })
            self.assertEqual(st, 200, save)
            self.assertEqual(save["plan"]["plan_digest"], pdg)

            st, conf = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
            self.assertEqual(st, 200, conf)
            self.assertEqual(conf["actor"], "HUMAN")
            self.assertIs(conf["confirmed"], True)

            run_body = {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                        "request_key": "live-http-rk-1"}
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
                **run_body, "confirmation_id": conf["confirmation_id"]})
            self.assertEqual(st, 409, rc)  # same key, different content -> 409

            # Cross-project run submit on live HTTP server is rejected.
            st, cross = do_http("POST", f"/api/v1/projects/{pid_b}/plans/{pid}/runs", run_body)
            self.assertEqual(st, 404, cross)

            # Expire snapshot and verify confirm + run + preview all fail closed over real HTTP.
            now[0] = 1100.0
            st, c2 = do_http("POST", f"{base_a}/plans/{pid}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
            self.assertEqual(st, 409, c2)
            self.assertIn("SNAPSHOT_STALE", c2.get("reasons", []))

            st, r3 = do_http("POST", f"{base_a}/plans/{pid}/runs", {
                **run_body, "request_key": "live-http-rk-after-stale"})
            self.assertEqual(st, 409, r3)
            self.assertIn("SNAPSHOT_STALE", r3.get("reasons", []))

            st, p_stale = do_http("POST", base_a + "/plans/preview", {
                "bindings": fx["bindings"],
                "overrides": {"seed": 0, "rank": 16, "backend": "transformers_trl"}})
            self.assertEqual(st, 200, p_stale)
            self.assertEqual(p_stale["preflight"]["state"], "BLOCKED")
            self.assertIn("SNAPSHOT_STALE", p_stale["preflight"]["blockers"])

            # Legacy runs endpoint remains healthy over the same live HTTP server.
            st, legacy = do_http("GET", base_a + "/runs")
            self.assertEqual(st, 200, legacy)
        finally:
            server.should_exit = True
            thread.join(timeout=20.0)
        self.assertFalse(thread.is_alive(), "uvicorn thread did not stop cleanly")


if __name__ == "__main__":
    unittest.main()
