"""R4.5 T05A Studio backend HTTP integration tests (CPU, no teacher/network/GPU).

Owned by the T05A backend node; complements test_r45_studio_config.py (owned by the
config-panel test node) by pinning the exact apps/web/src/api.ts transport contract,
FieldError serialization compatibility, cross-project rejection and non-authority
invariants of the Studio template/resolve/plan-preflight routes.
"""
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest, studio
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.service import evaluate_preflight_freshness

TID = "teacher-assisted-lora"
VERSION = "1.1.0"


def has_foreign_project_ref(value, project_id, depth=0):
    """Mirror apps/web/src/api.ts hasForeignProjectRef."""
    if not project_id or value is None or depth > 8:
        return False
    if isinstance(value, list):
        return any(has_foreign_project_ref(v, project_id, depth + 1) for v in value)
    if not isinstance(value, dict):
        return False
    for key in ("project", "project_id"):
        if isinstance(value.get(key), str) and value[key] != project_id:
            return True
    for key in ("asset", "model", "dataset", "binding", "data_ref", "refs", "data_refs",
                "model_ref", "items", "bindings"):
        if key in value and has_foreign_project_ref(value[key], project_id, depth + 1):
            return True
    return False


class StudioBackendAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.service = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self.client = TestClient(create_app(self.service), base_url="http://127.0.0.1")

    def project(self, name="studio-backend"):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def base(self, pid):
        return f"/api/v1/projects/{pid}/studio"

    def resolve_body(self, overrides=None, **kw):
        body = {"template_id": TID, "version": VERSION,
                "overrides": {} if overrides is None else overrides,
                "model_ref": None, "data_refs": None}
        body.update(kw)
        return body

    def resolve_ok(self, pid, overrides=None, **kw):
        r = self.client.post(f"{self.base(pid)}/templates/resolve",
                             json=self.resolve_body(overrides, **kw))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        # Mirror parseStudioTemplateResolution in apps/web/src/api.ts.
        self.assertEqual(body["scope"], "STUDIO_TEMPLATE_RESOLUTION")
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIs(body["config_valid"], True)
        for key in ("template_id", "version", "snapshot_digest", "recipe_digest"):
            self.assertIsInstance(body[key], str)
            self.assertTrue(body[key])
        for key in ("parameters", "sources", "overrides", "read_only_parameters",
                    "native_editable_specs", "diff"):
            self.assertIsInstance(body[key], dict)
        self.assertIsInstance(body["diff"]["changes"], list)
        self.assertIsInstance(body["editable_parameters"], list)
        self.assertFalse(has_foreign_project_ref(body.get("resource_bindings"), pid))
        return body

    def preflight(self, pid, overrides=None, expected_snapshot_digest=None, **kw):
        body = self.resolve_body(overrides, **kw)
        body["expected_snapshot_digest"] = expected_snapshot_digest or "0" * 64
        return self.client.post(f"{self.base(pid)}/plan-preflight", json=body)

    def assert_preflight_client_shape(self, body, pid):
        self.assertEqual(body["scope"], "STUDIO_PLAN_PREFLIGHT")
        self.assertIs(body["runnable"], False)
        self.assertIs(body["verified_runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIn(body["state"], ("PLANNABLE", "HOLD"))
        self.assertIs(type(body["plannable"]), bool)
        self.assertIs(body["state"] == "PLANNABLE", body["plannable"])
        for key in ("plan_digest", "preflight_digest"):
            self.assertIsInstance(body[key], str)
            self.assertEqual(len(body[key]), 64)
        self.assertIsInstance(body["fields"], (dict, list))
        self.assertIsInstance(body["field_errors"], list)
        self.assertIsInstance(body["environment"], dict)
        self.assertIsInstance(body["resources"], dict)
        self.assertIsInstance(body["bindings"], dict)
        for e in body["field_errors"]:
            self.assertIsInstance(e.get("field"), str)
            self.assertTrue(e["field"])
            self.assertIsInstance(e.get("reason"), str)
        self.assertFalse(has_foreign_project_ref(body["bindings"], pid))

    def test_templates_catalog_matches_frontend_parser_and_project_scope(self):
        p1 = self.project("catalog-1")
        p2 = self.project("catalog-2")
        r1 = self.client.get(f"{self.base(p1)}/templates")
        self.assertEqual(r1.status_code, 200, r1.text)
        body = r1.json()
        self.assertEqual(body["scope"], "STUDIO_TEMPLATES")
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIsInstance(body["catalog_digest"], str)
        self.assertEqual(len(body["catalog_digest"]), 64)
        self.assertIsInstance(body["templates"], list)
        self.assertTrue(body["templates"])
        seen = set()
        t01 = {(s["template_id"], s["version"]): s for s in studio.list_templates()}
        for item in body["templates"]:
            self.assertIsInstance(item["template_id"], str)
            self.assertIsInstance(item["version"], str)
            self.assertIs(item["runnable"], False)
            self.assertIs(item["training_authorized"], False)
            key = (item["template_id"], item["version"])
            self.assertIn(key, t01)
            self.assertEqual(item["recipe_digest"], t01[key]["recipe_digest"])
            self.assertNotIn(key, seen)
            seen.add(key)
        # Deterministic, project-independent catalog digest.
        self.assertEqual(self.client.get(f"{self.base(p1)}/templates").json(), body)
        self.assertEqual(self.client.get(f"{self.base(p2)}/templates").json()["catalog_digest"],
                         body["catalog_digest"])
        # Unknown project is 404 on all three routes.
        self.assertEqual(self.client.get(f"{self.base('missing-project')}/templates").status_code, 404)
        self.assertEqual(self.client.post(f"{self.base('missing-project')}/templates/resolve",
                                          json=self.resolve_body()).status_code, 404)
        self.assertEqual(self.client.post(f"{self.base('missing-project')}/plan-preflight",
                                          json={**self.resolve_body(), "expected_snapshot_digest": "a" * 64}).status_code, 404)

    def test_resolve_snapshot_digest_diff_and_overrides_roundtrip(self):
        pid = self.project()
        ov = {"rank": 16, "learning_rate": 0.0002, "max_steps": 25}
        body = self.resolve_ok(pid, ov)
        expected = studio.resolve_template(TID, ov, version=VERSION)
        self.assertEqual(body["snapshot_digest"], expected.snapshot["snapshot_digest"])
        self.assertEqual(body["recipe_digest"], expected.recipe.identity)
        self.assertEqual(body["version"], VERSION)
        for k, v in ov.items():
            self.assertEqual(body["parameters"][k], v)
            self.assertEqual(body["sources"][k], "override")
        # Client sends version=null (optional omitted): resolves default pinned version.
        r_null = self.client.post(f"{self.base(pid)}/templates/resolve",
                                  json={"template_id": TID, "version": None, "overrides": {"rank": 12},
                                        "model_ref": None, "data_refs": None})
        self.assertEqual(r_null.status_code, 200, r_null.text)
        self.assertEqual(r_null.json()["version"], VERSION)
        # Alias lora_sft resolves to canonical template id allowed by TEMPLATE_ALIASES.
        r_alias = self.client.post(f"{self.base(pid)}/templates/resolve",
                                   json={"template_id": "lora_sft", "overrides": {"rank": 4}})
        self.assertEqual(r_alias.status_code, 200, r_alias.text)
        self.assertIn(r_alias.json()["template_id"], ("lora_sft", TID))

    def test_field_error_serialization_and_valueerror_compatibility(self):
        pid = self.project()
        r = self.client.post(f"{self.base(pid)}/templates/resolve",
                             json=self.resolve_body({"unknown_knob": 3, "rank": 999}))
        self.assertEqual(r.status_code, 400, r.text)
        body = r.json()
        # Existing ValueError detail behavior preserved (string detail, non-authority).
        self.assertIsInstance(body["detail"], str)
        self.assertIs(body["config_valid"], False)
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIsInstance(body["field_errors"], list)
        self.assertEqual({e["field"] for e in body["field_errors"]}, {"unknown_knob", "rank"})
        for e in body["field_errors"]:
            for key in ("field", "reason", "code", "range", "allowed"):
                self.assertIn(key, e)
            self.assertIsInstance(e["field"], str)
            self.assertIsInstance(e["reason"], str)
            self.assertIsInstance(e["code"], str)
            self.assertTrue(e["range"] is None or isinstance(e["range"], dict))

        # Non-FieldError ValueError keeps legacy {"detail": str} envelope untouched.
        legacy = self.client.post(f"{self.base(pid)}/models/scan",
                                  json={"path": str(self.root / "outside-approved-root")})
        self.assertIn(legacy.status_code, (400, 404))
        self.assertIsInstance(legacy.json().get("detail"), str)
        self.assertNotIn("field_errors", legacy.json())

    def test_strict_extra_forbid_and_cross_project_binding_rejection(self):
        pa = self.project("pa")
        pb = self.project("pb")
        forged_top = [{"runnable": True}, {"training_authorized": True}, {"supported": True},
                      {"admission": "APPROVED"}, {"scope": "RUN_AUTHORIZED"},
                      {"project_id": pb}, {"plan": {"project_id": pb}}, {"expected_plan_digest": "0" * 64}]
        for extra in forged_top:
            r_res = self.client.post(f"{self.base(pa)}/templates/resolve",
                                     json={**self.resolve_body(), **extra})
            self.assertIn(r_res.status_code, (400, 403, 422), r_res.text)
            self.assertIsNot(r_res.json().get("runnable"), True)
            self.assertIsNot(r_res.json().get("training_authorized"), True)

            r_pf = self.client.post(f"{self.base(pa)}/plan-preflight",
                                    json={**self.resolve_body(), "expected_snapshot_digest": "0" * 64, **extra})
            self.assertIn(r_pf.status_code, (400, 403, 422), r_pf.text)
            self.assertIsNot(r_pf.json().get("runnable"), True)
            self.assertIsNot(r_pf.json().get("training_authorized"), True)

        # Cross-project bindings rejected on resolve and fail-closed on preflight.
        snap = self.resolve_ok(pa)["snapshot_digest"]
        foreign_models = [{"path": str(self.assets), "project_id": pb},
                          {"asset": {"project": pb}}]
        foreign_data = [[{"version_id": "a" * 64, "project": pb}]]
        for mref in foreign_models:
            self.assertIn(self.client.post(f"{self.base(pa)}/templates/resolve",
                                           json=self.resolve_body(model_ref=mref)).status_code,
                          (400, 403, 422))
            r_pf = self.preflight(pa, model_ref=mref)
            self.assertNotEqual(r_pf.status_code, 404)
            if r_pf.status_code == 200:
                b = r_pf.json()
                self.assertEqual(b["state"], "HOLD")
                self.assertIs(b["plannable"], False)
            else:
                self.assertIn(r_pf.status_code, (400, 403, 422))
        for drefs in foreign_data:
            self.assertIn(self.client.post(f"{self.base(pa)}/templates/resolve",
                                           json=self.resolve_body(data_refs=drefs)).status_code,
                          (400, 403, 422))
            self.assertIn(self.preflight(pa, data_refs=drefs).status_code, (400, 403, 422))
        self.assertIsNot(self.preflight(pa, model_ref={"path": str(self.assets), "project_id": pb},
                                        expected_snapshot_digest=snap).status_code, 200)

        # Registered dataset version owned by pb cannot be used as pa data_ref.
        f = self.assets / "pb-fit.jsonl"
        f.write_text(json.dumps({"id": "r1", "group": "g", "role": "FIT", "direction": "zh-my",
                                 "source": "甲", "target": "က", "origin": "synthetic_fixture"}) + "\n",
                     encoding="utf-8")
        reg = self.client.post(f"/api/v1/projects/{pb}/datasets/register",
                               json={"name": "pb-fit", "schema_type": "translation", "path": str(f)})
        self.assertEqual(reg.status_code, 200, reg.text)
        vid = reg.json()["version_id"]
        self.assertEqual(self.client.post(f"{self.base(pa)}/templates/resolve",
                                          json=self.resolve_body(data_refs=[vid])).status_code, 400)
        r_cross_vid = self.preflight(pa, data_refs=[vid])
        self.assertIn(r_cross_vid.status_code, (400, 403, 409, 422))
        # Same version referenced inside its own project is not a cross-project violation.
        r_own = self.preflight(pb, data_refs=[vid], expected_snapshot_digest=None)
        # Digest mismatch for defaults may HOLD, but must never flag cross-project on own data.
        if r_own.status_code == 200:
            self.assertNotIn("CROSS_PROJECT_DATA_REFERENCE",
                             {e.get("code") for e in r_own.json()["field_errors"]})

    def test_preflight_stale_digest_freshness_and_no_run_authority(self):
        pid = self.project()
        ov1 = {"rank": 4, "max_steps": 6}
        ov2 = {"rank": 8, "max_steps": 6}
        snap1 = self.resolve_ok(pid, ov1)["snapshot_digest"]
        snap2 = self.resolve_ok(pid, ov2)["snapshot_digest"]

        r1 = self.preflight(pid, ov1, expected_snapshot_digest=snap1)
        self.assertEqual(r1.status_code, 200, r1.text)
        pf1 = r1.json()
        self.assert_preflight_client_shape(pf1, pid)
        self.assertEqual(pf1["snapshot_digest"], snap1)
        self.assertEqual(digest({k: v for k, v in pf1.items() if k != "preflight_digest"}),
                         pf1["preflight_digest"])

        fresh = evaluate_preflight_freshness(pf1, template_id=TID, overrides=ov1, project_id=pid)
        self.assertIs(fresh["receipt_digest_valid"], True)
        self.assertIs(fresh["plan_changed"], False)
        drift = evaluate_preflight_freshness(pf1, template_id=TID, overrides=ov2, project_id=pid)
        self.assertIs(drift["plan_changed"], True)
        self.assertIs(drift["fresh_preflight_required"], True)
        self.assertIs(drift["runnable"], False)
        self.assertIs(drift["training_authorized"], False)

        # Edit requires fresh preflight: old snapshot digest with new overrides rejected/fails closed.
        stale = self.preflight(pid, ov2, expected_snapshot_digest=snap1)
        if stale.status_code == 200:
            b = stale.json()
            self.assert_preflight_client_shape(b, pid)
            self.assertEqual(b["state"], "HOLD")
            self.assertIs(b["plannable"], False)
            self.assertTrue({e.get("code") for e in b["field_errors"]} &
                            {"EXPECTED_SNAPSHOT_DIGEST_MISMATCH", "PLAN_DIGEST_MISMATCH"})
        else:
            self.assertIn(stale.status_code, (400, 409, 422))

        r2 = self.preflight(pid, ov2, expected_snapshot_digest=snap2)
        self.assertEqual(r2.status_code, 200, r2.text)
        pf2 = r2.json()
        self.assert_preflight_client_shape(pf2, pid)
        self.assertNotEqual(pf2["plan_digest"], pf1["plan_digest"])

        # No Studio run/execute endpoints exist in this node.
        for suffix in ("/studio/run", "/studio/runs", "/studio/execute", "/studio/templates/run"):
            resp = self.client.post(f"{self.base(pid)}{suffix}",
                                    json={"template_id": TID, "overrides": ov1})
            self.assertIn(resp.status_code, (404, 405))
        self.assertFalse(self.service.store.busy())

    def test_plannable_receipt_remains_nonrunnable_unit_double(self):
        # Explicitly labeled unit-test double: synthesize a PLANNABLE preflight environment
        # receipt from a real T02B receipt (no real GPU/model claim) to prove the wrapper
        # and route pass PLANNABLE through without ever flipping authority flags.
        pid = self.project()
        snap = self.resolve_ok(pid, {"rank": 4})["snapshot_digest"]
        real = self.service.plan_preflight(template_id=TID, overrides={"rank": 4}, project_id=pid)
        synthetic = {k: v for k, v in real.items() if k != "preflight_digest"}
        synthetic.update({"state": "PLANNABLE", "plannable": True, "field_errors": [],
                          "fresh_preflight_required": False, "confirmation_required": True})
        synthetic["preflight_digest"] = digest(synthetic)
        with patch.object(self.service, "plan_preflight", return_value=dict(synthetic)) as mocked:
            r = self.client.post(f"{self.base(pid)}/plan-preflight",
                                 json={**self.resolve_body({"rank": 4}), "expected_snapshot_digest": snap})
        self.assertTrue(mocked.called)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assert_preflight_client_shape(body, pid)
        self.assertEqual(body["state"], "PLANNABLE")
        self.assertIs(body["plannable"], True)
        self.assertEqual(digest({k: v for k, v in body.items() if k != "preflight_digest"}),
                         body["preflight_digest"])
        self.assertFalse(self.service.store.busy())

    def test_cold_start_no_teacher_network_or_gpu_calls(self):
        pid = self.project("cold-start")
        real_connect = socket.socket.connect

        def loopback_only(sock, address):
            host = address[0] if isinstance(address, tuple) and address else None
            if host in ("127.0.0.1", "::1", "localhost", ""):
                return real_connect(sock, address)
            raise AssertionError(f"off-host network call attempted: {address!r}")

        with patch("xmodel_ext.data.generation.builder.configured_teacher",
                   side_effect=AssertionError("teacher must not be configured")), \
             patch("xmodel_ext.workflow.df13_cuda.train_cuda",
                   side_effect=AssertionError("GPU training must not run")), \
             patch("xmodel_ext.workflow.df13_arms.execute_run",
                   side_effect=AssertionError("run execution must not start")), \
             patch("socket.socket.connect", loopback_only):
            self.assertEqual(self.client.get(f"{self.base(pid)}/templates").status_code, 200)
            snap = self.resolve_ok(pid, {"rank": 4})["snapshot_digest"]
            r_pf = self.preflight(pid, {"rank": 4}, expected_snapshot_digest=snap)
            self.assertEqual(r_pf.status_code, 200, r_pf.text)
            pf = r_pf.json()
            self.assert_preflight_client_shape(pf, pid)
            self.assertEqual(pf["state"], "HOLD")
            self.assertIs(pf["training_authorized"], False)
        self.assertFalse(self.service.store.busy())
        # T05B explicit contract migration: runs capability is candidate-only (never SUPPORTED).
        caps = self.service.workspace()["capabilities"]
        self.assertEqual(caps["runs"], "CANDIDATE")
        self.assertNotEqual(caps["runs"], "SUPPORTED")
        self.assertEqual(caps["evaluation"], "PENDING")


if __name__ == "__main__":
    unittest.main()
