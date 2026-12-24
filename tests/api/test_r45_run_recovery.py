"""R4.5 T03A project-scoped candidate run HTTP API tests.

Covers strict non-authority request bodies, server-issued preflight lookup (unknown,
tampered, cross-project, self-minted receipts rejected), idempotent submit replay and
summary conflict, project-scoped status/cancel/resume/retry codes, workspace
capabilities.runs reported CANDIDATE-only (T05B contract migration from T03A PENDING, never SUPPORTED), and one real background native fixture run through
the HTTP routes with a real supervised Popen worker.
"""
import importlib.util
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.service import RunSupervisor

HAS_NATIVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "trl", "peft", "datasets"))
TID = "teacher-assisted-lora"


class RunRecoveryAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.service = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self.client = TestClient(create_app(self.service), base_url="http://127.0.0.1")
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        try:
            self.service.stop_run_supervisor(timeout=15.0)
        except Exception:
            pass
        self.tmp.cleanup()

    def project(self, name="run-api"):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def base(self, pid):
        return f"/api/v1/projects/{pid}/runs"

    def pf_test(self, pid, shift=0):
        tb = {"stage_steps": {"stage_a": 2, "stage_b": 4, "stage_c": 6},
              "step_tokens": {str(i): t for i, t in enumerate([12, 14, 13, 15, 11, 16], start=1)},
              "overrides": {"tokens_a": 2 + shift}}
        return self.service.run_plan_preflight(pid, kind="test_worker", _test_binding=tb)

    def submit_test_direct(self, pid, key, shift=0, background=False):
        pf = self.pf_test(pid, shift)
        return self.service.submit_run(pid, key, pf["plan_digest"], pf["preflight_digest"],
                                       confirmed=True, background=background)

    def assert_no_authority(self, body):
        self.assertIsInstance(body, dict)
        self.assertIsNot(body.get("runnable"), True)
        self.assertIsNot(body.get("training_authorized"), True)
        self.assertIsNot(body.get("application_runnable"), True)
        for key in ("verified_runnable", "run_authorized", "execution_authorized"):
            self.assertIsNot(body.get(key), True)

    # ------------------------------------------------------------------

    def test_strict_bodies_forbid_authority_verifier_support_command_and_receipt_fields(self):
        pid = self.project()
        url = self.base(pid)
        base_submit = {
            "request_key": "strict-submit", "expected_plan_digest": "a" * 64,
            "expected_preflight_digest": "b" * 64, "confirmed": True, "background": False,
        }
        forbidden_submit = [
            {"runnable": True}, {"training_authorized": True}, {"run_authorized": True},
            {"verified_runnable": True}, {"supported": True}, {"support": "SUPPORTED"},
            {"support_state": "SUPPORTED"}, {"admission": "APPROVED"}, {"admitted": True},
            {"training_admission": "ALLOWED"}, {"authority": "ADMIN"}, {"verifier": "x"},
            {"verify_checkpoint": True}, {"verify_artifact": True}, {"command": "echo hi"},
            {"cmd": ["whoami"]}, {"argv": ["x"]}, {"script": "pass"}, {"shell": True},
            {"handler": "x"}, {"receipt": {"state": "PLANNABLE"}}, {"preflight": {"state": "PLANNABLE"}},
            {"approved": True}, {"kind": "test_worker"}, {"overrides": {"rank": 4}},
            {"model_ref": "/x"}, {"template_id": TID},
        ]
        for extra in forbidden_submit:
            with self.subTest(extra=list(extra)):
                r = self.client.post(url, json={**base_submit, **extra})
                self.assertIn(r.status_code, (400, 422), r.text)
                self.assert_no_authority(r.json())
        self.assertEqual(self.service.list_project_runs(pid), [])

        # Preflight HTTP route never accepts environment snapshots, commands, authority flags or test kinds.
        pf_url = url + "/plan-preflight"
        forbidden_pf = [
            {"environment": {"cuda": None}}, {"command": "python -c x"}, {"verifier": "cb"},
            {"runnable": True}, {"training_authorized": True}, {"supported": True},
            {"support": "SUPPORTED"}, {"admission": "ADMITTED"}, {"confirmed": True},
            {"receipt": {}}, {"preflight_digest": "a" * 64},
        ]
        for extra in forbidden_pf:
            r = self.client.post(pf_url, json={"kind": "fixture", "overrides": {"rank": 4}, **extra})
            self.assertIn(r.status_code, (400, 422), r.text)
            self.assert_no_authority(r.json())

        for bad_kind in ("test_worker", "python", "shell", "custom", ""):
            r = self.client.post(pf_url, json={"kind": bad_kind, "overrides": {}})
            self.assertIn(r.status_code, (400, 422), r.text)
        self.assertEqual(self.service.list_project_runs(pid), [])

        # Nested forged claims or cross-project fields inside model_ref/data_refs/overrides rejected.
        for mref in (
            {"path": str(self.assets), "training_authorized": True},
            {"path": str(self.assets), "admission": "APPROVED"},
            {"path": str(self.assets), "project_id": "other-project"},
        ):
            r = self.client.post(pf_url, json={"kind": "df13", "model_ref": mref, "data_refs": None})
            self.assertIn(r.status_code, (400, 422, 404), r.text)
            self.assert_no_authority(r.json())
        r_ov = self.client.post(pf_url, json={"kind": "fixture", "overrides": {"runnable": True}})
        self.assertIn(r_ov.status_code, (400, 422))

        # Cancel body only allows empty object.
        r = self.submit_test_direct(pid, "strict-cancel")
        r_c = self.client.post(f"{url}/{r['run_id']}/cancel", json={"force": True})
        self.assertIn(r_c.status_code, (400, 422))
        r_ok = self.client.post(f"{url}/{r['run_id']}/cancel", json={})
        self.assertEqual(r_ok.status_code, 200, r_ok.text)
        self.assertEqual(r_ok.json()["state"], "CANCELLED")

    # ------------------------------------------------------------------

    def test_host_origin_content_type_and_unknown_project_guards(self):
        pid = self.project()
        pf_url = self.base(pid) + "/plan-preflight"
        self.assertEqual(self.client.post(pf_url, json={"kind": "fixture"}, headers={"host": "evil.invalid"}).status_code, 403)
        self.assertEqual(self.client.post(pf_url, json={"kind": "fixture"}, headers={"origin": "http://evil.invalid"}).status_code, 403)
        self.assertEqual(self.client.post(pf_url, data="kind=fixture").status_code, 415)
        self.assertEqual(self.client.post(self.base("missing-project") + "/plan-preflight", json={"kind": "fixture"}).status_code, 404)
        self.assertEqual(self.client.post(self.base("missing-project"), json={
            "request_key": "x", "expected_plan_digest": "a" * 64,
            "expected_preflight_digest": "b" * 64, "confirmed": True,
        }).status_code, 404)
        self.assertEqual(self.client.get(self.base("missing-project") + "/" + "a" * 32).status_code, 404)
        self.assertEqual(self.client.get(self.base(pid)).json(), [])

    # ------------------------------------------------------------------

    def test_http_submit_replay_conflict_and_server_issued_preflight_negatives(self):
        # Use a fast fixture or test preflight in server DB; HTTP submit works from issuance lookup.
        # Build a server-issued test_worker preflight via Python for speed, submit via HTTP.
        pid_a = self.project("pa")
        pid_b = self.project("pb")
        pf = self.pf_test(pid_a, 0)
        url_a, url_b = self.base(pid_a), self.base(pid_b)
        body = {"request_key": "http-dup", "expected_plan_digest": pf["plan_digest"],
                "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": False}
        r1 = self.client.post(url_a, json=body)
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assert_no_authority(r1.json())
        self.assertEqual(r1.json()["state"], "QUEUED")
        self.assertIs(r1.json()["replayed"], False)
        self.assertEqual(r1.json()["request_key"], "http-dup")

        r2 = self.client.post(url_a, json=body)
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["run_id"], r1.json()["run_id"])
        self.assertIs(r2.json()["replayed"], True)

        # expected_plan_id alias accepted when equal to expected_plan_digest.
        r_alias = self.client.post(url_a, json={**body, "expected_plan_id": pf["plan_digest"]})
        self.assertEqual(r_alias.status_code, 200, r_alias.text)
        self.assertEqual(r_alias.json()["run_id"], r1.json()["run_id"])
        # Conflicting expected_plan_digest and expected_plan_id -> 400.
        r_conf = self.client.post(url_a, json={**body, "expected_plan_id": "c" * 64})
        self.assertEqual(r_conf.status_code, 400, r_conf.text)

        # Changed summary (different plan_digest) under same request_key -> 409.
        pf2 = self.pf_test(pid_a, shift=5)
        r_ch = self.client.post(url_a, json={**body, "expected_plan_digest": pf2["plan_digest"],
                                             "expected_preflight_digest": pf2["preflight_digest"]})
        self.assertEqual(r_ch.status_code, 409, r_ch.text)
        self.assert_no_authority(r_ch.json())

        # confirmed=False -> 400; missing expected_plan_digest -> 400; non-hex digests -> 400/422.
        self.assertEqual(self.client.post(url_a, json={**body, "request_key": "no-confirm", "confirmed": False}).status_code, 400)
        no_plan = {k: v for k, v in body.items() if k != "expected_plan_digest"}
        self.assertEqual(self.client.post(url_a, json={**no_plan, "request_key": "no-plan"}).status_code, 400)
        self.assertEqual(self.client.post(url_a, json={**body, "request_key": "bad-hex", "expected_plan_digest": "z" * 64}).status_code, 400)

        # Cross-project: preflight from A cannot be submitted under B; run A not visible/cancellable under B.
        r_cross = self.client.post(url_b, json={**body, "request_key": "cross-key"})
        self.assertEqual(r_cross.status_code, 409, r_cross.text)
        self.assertEqual(self.client.get(f"{url_b}/{r1.json()['run_id']}").status_code, 404)
        self.assertEqual(self.client.post(f"{url_b}/{r1.json()['run_id']}/cancel", json={}).status_code, 404)
        self.assertEqual(self.client.post(f"{url_b}/{r1.json()['run_id']}/resume",
                                          json={"expected_plan_digest": pf["plan_digest"], "background": False}).status_code, 404)
        self.assertEqual(self.client.get(f"{url_a}/{r1.json()['run_id']}").json()["state"], "QUEUED")

        # Unknown / self-minted preflight digest rejected even with PLANNABLE-shaped self-signed receipt.
        fake = {"state": "PLANNABLE", "plannable": True, "project_id": pid_a, "plan_digest": "d" * 64}
        fake["preflight_digest"] = digest(fake)
        r_fake = self.client.post(url_a, json={
            "request_key": "self-mint", "expected_plan_digest": "d" * 64,
            "expected_preflight_digest": fake["preflight_digest"], "confirmed": True, "background": False})
        self.assertEqual(r_fake.status_code, 409, r_fake.text)
        self.assertNotIn("run_id", r_fake.json())
        self.assertFalse(any(x["request_key"] == "self-mint" for x in self.client.get(url_a).json()))

        # Tampered server preflight DB receipt rejected.
        db_path = Path(self.service.root) / "run-preflights.sqlite3"
        db = sqlite3.connect(db_path)
        try:
            db.execute("UPDATE preflight_issuances SET plan_digest=? WHERE preflight_digest=?",
                       ("e" * 64, pf["preflight_digest"]))
            db.commit()
        finally:
            db.close()
        r_tam = self.client.post(url_a, json={**body, "request_key": "db-tampered"})
        self.assertIn(r_tam.status_code, (409, 400), r_tam.text)

    # ------------------------------------------------------------------

    def test_studio_plan_preflight_persisted_server_side_and_diagnostic_stateless(self):
        pid = self.project("studio-pf")
        # Stateless diagnostic service.plan_preflight leaves no issuance row in SQLite.
        diag = self.service.plan_preflight(template_id=TID, overrides={"rank": 4}, project_id=pid)
        db_path = Path(self.service.root) / "run-preflights.sqlite3"
        if db_path.is_file():
            db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                n_diag = (db.execute("SELECT COUNT(*) FROM preflight_issuances WHERE preflight_digest=?",
                                     (diag["preflight_digest"],)).fetchone()[0] if "preflight_issuances" in tables else 0)
            finally:
                db.close()
        else:
            n_diag = 0
        self.assertEqual(n_diag, 0, "service.plan_preflight must remain stateless for diagnostics")

        # HTTP Studio preflight persists its exact receipt under project_id server-side.
        res = self.client.post(f"/api/v1/projects/{pid}/studio/templates/resolve", json={"template_id": TID, "overrides": {"rank": 4}})
        snap = res.json()["snapshot_digest"]
        r = self.client.post(f"/api/v1/projects/{pid}/studio/plan-preflight",
                             json={"template_id": TID, "version": res.json()["version"], "overrides": {"rank": 4},
                                   "model_ref": None, "data_refs": None, "expected_snapshot_digest": snap})
        self.assertEqual(r.status_code, 200, r.text)
        pf = r.json()
        self.assertEqual(pf.get("preflight_version"), "r45-plan-preflight-v1")
        db = sqlite3.connect(db_path)
        try:
            row = db.execute("SELECT project_id, plan_digest, receipt_json FROM preflight_issuances WHERE preflight_digest=?",
                             (pf["preflight_digest"],)).fetchone()
        finally:
            db.close()
        self.assertIsNotNone(row, "studio_plan_preflight receipt was not persisted server-side")
        self.assertEqual(row[0], pid)
        self.assertEqual(row[1], pf["plan_digest"])
        self.assertEqual(loads(row[2]), pf)

        # Studio preflight on HOLD (no model on CPU) fails closed on submit; cross-project also fails.
        sub = self.client.post(self.base(pid), json={
            "request_key": "studio-hold", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": False})
        self.assertIn(sub.status_code, (400, 409), sub.text)
        cross = self.client.post(self.base(self.project("studio-other")), json={
            "request_key": "studio-cross", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": False})
        self.assertIn(cross.status_code, (400, 409), cross.text)

    # ------------------------------------------------------------------

    def test_http_status_resume_retry_and_plan_drift_codes(self):
        pid = self.project("http-lifecycle")
        url = self.base(pid)
        r = self.submit_test_direct(pid, "life-1", shift=2)
        self.service._set_test_faults(r["run_id"], {"kill_stage": "stage_b", "kill_step": 3})
        self.service.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        st = self.client.get(f"{url}/{r['run_id']}").json()
        self.assertEqual(st["state"], "INTERRUPTED")
        self.assertIs(st["recovery_required"], True)

        # Wrong expected_plan_digest on resume/retry -> 400 and state unchanged.
        wrong = self.client.post(f"{url}/{r['run_id']}/resume",
                                 json={"expected_plan_digest": "a" * 64, "background": False})
        self.assertEqual(wrong.status_code, 400, wrong.text)
        self.assertEqual(self.client.get(f"{url}/{r['run_id']}").json()["state"], "INTERRUPTED")
        # resume on CANCELLED/QUEUED etc. wrong state -> 409: resume on COMPLETE after finishing below.
        ok_resume = self.client.post(f"{url}/{r['run_id']}/resume",
                                     json={"expected_plan_digest": r["expected_plan_digest"], "background": False})
        self.assertEqual(ok_resume.status_code, 200, ok_resume.text)
        self.assertEqual(ok_resume.json()["state"], "QUEUED")
        self.service.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(self.client.get(f"{url}/{r['run_id']}").json()["state"], "COMPLETE")
        self.assertEqual(self.client.post(f"{url}/{r['run_id']}/resume",
                                          json={"expected_plan_digest": r["expected_plan_digest"], "background": False}).status_code, 409)

        # Never-started CANCELLED run has no complete checkpoint: retry fails closed (new request_key for fresh start).
        nq = self.submit_test_direct(pid, "life-never-started", shift=9)
        self.client.post(f"{url}/{nq['run_id']}/cancel", json={})
        nq_retry = self.client.post(f"{url}/{nq['run_id']}/retry",
                                    json={"expected_plan_digest": nq["expected_plan_digest"], "background": False})
        self.assertEqual(nq_retry.status_code, 400, nq_retry.text)
        self.assertEqual(self.client.get(f"{url}/{nq['run_id']}").json()["state"], "CANCELLED")

        # Cancelled-after-stage_a run HAS a verified checkpoint: HTTP retry -> QUEUED -> skips stage_a -> COMPLETE.
        c = self.submit_test_direct(pid, "life-cancel", shift=3)
        self.service._set_test_faults(c["run_id"], {"block_stage": "stage_b"})
        sup = RunSupervisor(self.service)
        self.addCleanup(sup.stop, 10.0)
        import threading
        t = threading.Thread(target=lambda: sup.supervise_run(c["run_id"], lease_ttl=30, timeout=90), daemon=True)
        t.start()
        rd_c = Path(self.service.root) / "runs" / c["run_id"]
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            row_c = self.service.store.run(c["run_id"])
            if (rd_c / "blocked-stage_b-gen-1.json").is_file() and any(s["stage_id"] == "stage_a" for s in row_c["stages"]):
                break
            time.sleep(0.03)
        rc_cancel = self.client.post(f"{url}/{c['run_id']}/cancel", json={})
        self.assertEqual(rc_cancel.status_code, 200, rc_cancel.text)
        t.join(timeout=60)
        self.assertEqual(self.client.get(f"{url}/{c['run_id']}").json()["state"], "CANCELLED")
        self.service._set_test_faults(c["run_id"], {})
        retry = self.client.post(f"{url}/{c['run_id']}/retry",
                                 json={"expected_plan_id": c["expected_plan_digest"], "background": False})
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual(retry.json()["state"], "QUEUED")
        fin = self.service.supervise_run(c["run_id"], expected_plan_id=c["plan_id"], timeout=60)
        self.assertEqual(fin["state"], "COMPLETE")
        self.assertEqual(sum(1 for e in fin["events"] if e["kind"] == "STAGE_COMMITTED"), 3)
        # Legacy GET /api/v1/runs/{run_id} and project list both expose it.
        self.assertEqual(self.client.get(f"/api/v1/runs/{c['run_id']}").status_code, 200)
        listed = self.client.get(url).json()
        self.assertTrue(any(x["run_id"] == c["run_id"] for x in listed))
        # T05B explicit contract migration: candidate-only runs capability, never SUPPORTED.
        caps = self.client.get("/api/v1/workspace").json()["capabilities"]
        self.assertEqual(caps["runs"], "CANDIDATE")
        self.assertNotEqual(caps["runs"], "SUPPORTED")
        self.assertEqual(caps["evaluation"], "PENDING")

    # ------------------------------------------------------------------

    @unittest.skipUnless(HAS_NATIVE, "native CPU training runtime not installed")
    def test_http_real_native_fixture_background_run_to_complete(self):
        pid = self.project("http-native-fixture")
        url = self.base(pid)
        r_pf = self.client.post(url + "/plan-preflight", json={
            "kind": "fixture", "template_id": TID, "overrides": {"rank": 4, "max_steps": 4, "learning_rate": 0.0001},
        })
        self.assertEqual(r_pf.status_code, 200, r_pf.text)
        pf = r_pf.json()
        self.assertEqual(pf["state"], "PLANNABLE", pf.get("blocking_fields"))
        self.assertIs(pf["training_authorized"], False)
        self.assertEqual(pf["environment"]["source"], "LIVE_OBSERVED")

        r_sub = self.client.post(url, json={
            "request_key": "http-e2e-native", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": True,
        })
        self.assertEqual(r_sub.status_code, 200, r_sub.text)
        sub = r_sub.json()
        run_id = sub["run_id"]
        self.assertIn(sub["state"], ("QUEUED", "RUNNING"))

        deadline = time.monotonic() + 120.0
        body = sub
        while time.monotonic() < deadline:
            g = self.client.get(f"{url}/{run_id}")
            self.assertEqual(g.status_code, 200, g.text)
            body = g.json()
            if body["terminal"]:
                break
            time.sleep(0.2)
        self.assertEqual(body["state"], "COMPLETE", body.get("detail"))
        self.assertEqual(body["progress"]["completed"], 11)
        self.assertEqual(body["completed"], 11)
        self.assertTrue(body.get("native_terminal_digest"))
        self.assertEqual(sum(1 for e in body["events"] if e["kind"] == "STAGE_COMMITTED"), 11)
        exits = [e["detail"] for e in body["events"] if e["kind"] == "WORKER_EXITED"]
        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0]["exit_code"], 0)
        self.assertIs(exits[0]["native_terminal_verified"], True)
        self.assertIsNone(body["owner"])

        ws = self.client.get("/api/v1/workspace").json()
        # T05B explicit contract migration: candidate-only runs capability, never SUPPORTED.
        self.assertEqual(ws["capabilities"]["runs"], "CANDIDATE")
        self.assertNotEqual(ws["capabilities"]["runs"], "SUPPORTED")
        self.assertEqual(ws["capabilities"]["evaluation"], "PENDING")
        self.assertEqual(ws["resources"][0]["state"], "AVAILABLE")
        self.assertFalse(self.service.store.busy())

        # HTTP Studio plan-preflight + fixture run cannot bypass live environment or self-minting.
        diag = self.service.plan_preflight(template_id=TID, overrides={"rank": 4}, project_id=pid)
        self.assertNotEqual(diag["preflight_digest"], pf["preflight_digest"])


if __name__ == "__main__":
    unittest.main()
