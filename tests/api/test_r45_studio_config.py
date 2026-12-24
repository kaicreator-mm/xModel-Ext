"""R4.5 T05A Studio configuration backend HTTP contract tests (CPU only).

Routes under test (backend implementation owned by the T05A backend agent):
  GET  /api/v1/projects/{project_id}/studio/templates
  POST /api/v1/projects/{project_id}/studio/templates/resolve
  POST /api/v1/projects/{project_id}/studio/plan-preflight

Grounded in the T01 snapshot contract (xmodel_ext.contracts.studio) and the T02B
preflight receipt / freshness contract (xmodel_ext.workflow.service) as visible in
current source, plus the strict project-scoped JSON API patterns in tests/api.
Never configures/calls a teacher, connects off-host, executes training backends,
allocates a GPU or authorizes a run. Client-side input preservation while editing
is covered by tests/ui/integration/r45-studio-config.test.tsx.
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
EDITABLE = ["rank", "learning_rate", "max_steps"]
HEX = frozenset("0123456789abcdef")


def is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX


def extract_field_errors(body):
    """Mirror strict client field-error extraction (top-level or detail.errors)."""
    if not isinstance(body, dict):
        return []
    lists = [body.get("field_errors"), body.get("errors")]
    detail = body.get("detail")
    if isinstance(detail, dict):
        lists.extend([detail.get("field_errors"), detail.get("errors")])
    for lst in lists:
        if isinstance(lst, list) and lst and all(isinstance(x, dict) for x in lst):
            return lst
    return []


def field_rows(fields):
    if isinstance(fields, dict):
        return list(fields.values())
    if isinstance(fields, list):
        return fields
    return []


def has_foreign_project_ref(value, project_id, depth=0):
    """Mirror strict client hasForeignProjectRef (apps/web/src/api.ts)."""
    if not project_id or not value or depth > 8:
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


class StudioConfigAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.service = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self.client = TestClient(create_app(self.service), base_url="http://127.0.0.1")

    # ----- fixtures / request helpers -----

    def project(self, name="studio-config"):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def base_url(self, pid):
        return f"/api/v1/projects/{pid}/studio"

    def resolve_body(self, overrides=None, **kw):
        body = {"template_id": TID, "version": VERSION, "overrides": {} if overrides is None else overrides,
                "model_ref": None, "data_refs": None}
        body.update(kw)
        return body

    def preflight_body(self, overrides=None, expected_snapshot_digest="0" * 64, **kw):
        body = self.resolve_body(overrides, **kw)
        body["expected_snapshot_digest"] = expected_snapshot_digest
        return body

    def do_resolve(self, pid, overrides=None, **kw):
        return self.client.post(f"{self.base_url(pid)}/templates/resolve",
                                json=self.resolve_body(overrides, **kw))

    def resolve_ok(self, pid, overrides=None, **kw):
        r = self.do_resolve(pid, overrides, **kw)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assert_resolution_contract(body, kw.get("template_id") or TID,
                                        kw.get("version") or VERSION, pid=pid)
        return body

    def preflight(self, pid, overrides=None, expected_snapshot_digest=None, **kw):
        if expected_snapshot_digest is None:
            snap = self.resolve_ok(pid, overrides, **kw)
            expected_snapshot_digest = snap["snapshot_digest"]
        return self.client.post(f"{self.base_url(pid)}/plan-preflight",
                                json=self.preflight_body(overrides, expected_snapshot_digest, **kw))

    # ----- contract assertion helpers -----

    def assert_no_authority(self, body):
        self.assertIsInstance(body, dict)
        self.assertIs(body.get("runnable", False), False)
        self.assertIs(body.get("training_authorized", False), False)
        for key in ("verified_runnable", "run_authorized", "execution_authorized",
                    "application_runnable", "training_admission_authorized"):
            if key in body:
                self.assertIs(body[key], False, f"{key} must never be True")

    def assert_structured_400(self, r, expected_fields):
        self.assertEqual(r.status_code, 400, r.text)
        body = r.json()
        self.assert_no_authority(body)
        self.assertIsNot(body.get("config_valid"), True)
        errors = extract_field_errors(body)
        self.assertTrue(errors, f"400 response lacks structured field_errors: {body}")
        by_field = {}
        for e in errors:
            self.assertIsInstance(e.get("field"), str, e)
            self.assertTrue(e["field"], e)
            self.assertIsInstance(e.get("reason"), str, e)
            self.assertTrue(e["reason"], e)
            self.assertIn("range", e, f"field error missing range key: {e}")
            self.assertTrue(e["range"] is None or isinstance(e["range"], dict), e)
            if "code" in e:
                self.assertIsInstance(e["code"], str)
            by_field.setdefault(e["field"], []).append(e)
        for field in expected_fields:
            self.assertIn(field, by_field, f"missing field error for {field!r}: {errors}")
        return by_field

    def assert_catalog_contract(self, body, pid):
        self.assertIsInstance(body, dict)
        self.assertEqual(body.get("scope"), "STUDIO_TEMPLATES")
        self.assert_no_authority(body)
        self.assertTrue(is_hex64(body.get("catalog_digest")), body.get("catalog_digest"))
        self.assertIsInstance(body.get("templates"), list)
        self.assertTrue(body["templates"])
        seen = set()
        for item in body["templates"]:
            self.assertIsInstance(item, dict)
            self.assertIsInstance(item.get("template_id"), str)
            self.assertTrue(item["template_id"])
            self.assertIsInstance(item.get("version"), str)
            self.assertTrue(item["version"])
            self.assertIs(item.get("runnable"), False)
            self.assertIs(item.get("training_authorized"), False)
            key = (item["template_id"], item["version"])
            self.assertNotIn(key, seen, "duplicate template version in catalog")
            seen.add(key)
        self.assertTrue(any(t["template_id"] == TID for t in body["templates"]))
        if "project_id" in body:
            self.assertEqual(body["project_id"], pid)
        if "project" in body:
            self.assertEqual(body["project"], pid)

    def assert_resolution_contract(self, body, template_id=TID, version=VERSION, pid=None):
        self.assertIsInstance(body, dict)
        self.assertEqual(body.get("scope"), "STUDIO_TEMPLATE_RESOLUTION")
        self.assert_no_authority(body)
        self.assertIs(body.get("config_valid"), True)
        self.assertEqual(extract_field_errors(body), [])
        self.assertIsInstance(body.get("template_id"), str)
        self.assertIn(body["template_id"], (template_id, "teacher-assisted-lora"))
        self.assertEqual(body.get("version"), version)
        self.assertTrue(is_hex64(body.get("snapshot_digest")), body.get("snapshot_digest"))
        self.assertTrue(is_hex64(body.get("recipe_digest")), body.get("recipe_digest"))
        self.assertEqual(body.get("training_objective"), "sft")
        self.assertEqual(body.get("adaptation_method"), "lora")
        self.assertIsInstance(body.get("editable_parameters"), list)
        self.assertEqual(set(body["editable_parameters"]), set(EDITABLE))
        self.assertEqual(len(body["editable_parameters"]), len(EDITABLE))
        for key in ("parameters", "resolved_parameters", "sources", "overrides", "diff",
                    "native_editable_specs", "read_only_parameters"):
            self.assertIsInstance(body.get(key), dict, f"missing/invalid {key}")
        self.assertIsInstance(body["diff"].get("changes"), list)
        self.assertIsInstance(body["diff"].get("by_field"), dict)
        self.assertIsInstance(body["diff"].get("changed_fields"), list)
        for field in EDITABLE:
            spec = body["native_editable_specs"][field]
            self.assertIsInstance(spec, dict)
            self.assertIs(spec.get("editable"), True)
            self.assertIs(spec.get("read_only"), False)
            self.assertIsInstance(spec.get("range"), dict)
            self.assertIsInstance(body["read_only_parameters"].get("max_new_tokens"), dict)
        self.assertIs(body["read_only_parameters"]["max_new_tokens"]["read_only"], True)
        self.assertIn("max_new_tokens", body["parameters"])
        for candidates in body.get("stage_candidates", {}).values():
            for c in candidates:
                self.assertIs(c.get("runnable"), False)
        if pid is not None:
            # Strict client rejects 200 responses echoing foreign project bindings.
            if "project_id" in body:
                self.assertEqual(body["project_id"], pid)
            if "project" in body:
                self.assertEqual(body["project"], pid)
            self.assertFalse(has_foreign_project_ref(body.get("resource_bindings"), pid))

    def assert_preflight_contract(self, body, pid, expected_snapshot_digest=None,
                                  template_id=TID, version=VERSION):
        """T02B receipt shape + strict client invariants (PLANNABLE != runnable)."""
        self.assertIsInstance(body, dict)
        if "scope" in body:
            self.assertIn(body["scope"], ("STUDIO_PLAN_PREFLIGHT", "STUDIO_PREFLIGHT",
                                          "STUDIO_CONFIG_PREFLIGHT"))
        self.assertIn(body.get("state"), ("PLANNABLE", "HOLD"))
        self.assertIs(type(body.get("plannable")), bool)
        self.assertIs(body["plannable"], body["state"] == "PLANNABLE")
        # Observation/preflight NEVER implies runnability or training admission.
        self.assertIs(body.get("runnable"), False)
        self.assertIs(body.get("verified_runnable"), False)
        self.assertIs(body.get("training_authorized"), False)
        for key in ("run_authorized", "execution_authorized", "gpu_validated", "gpu_allocated"):
            if key in body:
                self.assertIs(body[key], False)
        self.assertTrue(is_hex64(body.get("plan_digest")), body.get("plan_digest"))
        self.assertTrue(is_hex64(body.get("preflight_digest")), body.get("preflight_digest"))
        self.assertIsInstance(body.get("fields"), (dict, list))
        self.assertIsInstance(body.get("field_errors"), list)
        self.assertIsInstance(body.get("environment"), dict)
        self.assertIsInstance(body.get("resources"), dict)
        self.assertIsInstance(body.get("bindings"), dict)
        resources = body["resources"]
        self.assertIsInstance(resources.get("estimated"), dict)
        self.assertIsInstance(resources.get("measured"), dict)
        for e in body["field_errors"]:
            self.assertIsInstance(e.get("field"), str)
            self.assertTrue(e["field"])
            self.assertIsInstance(e.get("reason"), str)
            self.assertTrue(e["reason"])
            if "range" in e:
                self.assertTrue(e["range"] is None or isinstance(e["range"], dict))
        if body["state"] == "PLANNABLE":
            self.assertEqual(body["field_errors"], [])
        else:
            self.assertTrue(body["field_errors"], "HOLD preflight must explain blocking fields")
            hold_fields = [f for f in field_rows(body["fields"])
                           if isinstance(f, dict) and f.get("state") == "HOLD"]
            self.assertTrue(hold_fields or body["field_errors"])
            if "fresh_preflight_required" in body:
                self.assertIs(body["fresh_preflight_required"], True)
        if "editable" in body:
            self.assertIs(body["editable"], True)
        if "plan_preserved" in body:
            self.assertIs(body["plan_preserved"], True)
        if "project_id" in body and body["project_id"] is not None:
            self.assertEqual(body["project_id"], pid)
        if isinstance(body.get("template_id"), str):
            self.assertEqual(body["template_id"], template_id)
        if isinstance(body.get("version"), str):
            self.assertEqual(body["version"], version)
        if expected_snapshot_digest is not None and isinstance(body.get("snapshot_digest"), str):
            self.assertEqual(body["snapshot_digest"], expected_snapshot_digest)
        self.assertFalse(has_foreign_project_ref(body.get("bindings"), pid))
        return body

    def assert_fail_closed_rejection(self, r, pid=None, cross_project=False):
        """Rejected via 4xx or an explicit non-plannable, non-runnable HOLD receipt."""
        if r.status_code == 200:
            body = r.json()
            self.assertIsInstance(body, dict)
            self.assert_no_authority(body)
            self.assertIs(body.get("verified_runnable", False), False)
            self.assertIs(body.get("plannable"), False)
            self.assertEqual(body.get("state"), "HOLD")
            if pid is not None:
                self.assertIn(body.get("project_id"), (None, pid))
                self.assertIn(body.get("plan_project"), (None, pid))
            if cross_project:
                # Either flagged CROSS_PROJECT explicitly (T02B HOLD contract) or stripped
                # from echoed bindings; never silently accepted as a clean foreign-bound plan.
                text = json.dumps(body, ensure_ascii=False)
                bindings = body.get("bindings") or body.get("resource_bindings") or {}
                self.assertTrue("CROSS_PROJECT" in text or not has_foreign_project_ref(bindings, pid),
                                f"cross-project reference silently accepted: {text[:400]}")
        else:
            self.assertIn(r.status_code, (400, 403, 404, 409, 422), f"unexpected status {r.status_code}: {r.text}")
            self.assert_no_authority(r.json())

    # ----- tests -----

    def test_strict_http_boundaries_unknown_project_host_and_json(self):
        pid = self.project()
        base = self.base_url(pid)
        # Unknown project must be a 404 record lookup, never a crash or global fallback.
        self.assertEqual(self.client.get(f"{self.base_url('unknown-project')}/templates").status_code, 404)
        self.assertEqual(self.client.post(f"{self.base_url('unknown-project')}/templates/resolve",
                                          json=self.resolve_body()).status_code, 404)
        self.assertEqual(self.client.post(f"{self.base_url('unknown-project')}/plan-preflight",
                                          json=self.preflight_body()).status_code, 404)
        # Existing strict origin/content-type guards apply to Studio config routes too.
        self.assertEqual(self.client.post(base + "/templates/resolve", data="template_id=x").status_code, 415)
        self.assertEqual(self.client.post(base + "/plan-preflight", data="template_id=x").status_code, 415)
        self.assertEqual(self.client.get(base + "/templates", headers={"host": "evil.invalid"}).status_code, 403)
        self.assertEqual(self.client.post(base + "/templates/resolve", json=self.resolve_body(),
                                          headers={"origin": "http://evil.invalid"}).status_code, 403)
        # Wrong container types for overrides are rejected, never silently coerced or 500.
        for bad_overrides in ("rank=16", [16], 16):
            r = self.do_resolve(pid, bad_overrides)
            self.assertIn(r.status_code, (400, 422), r.text)
        # Overrides omitted or null is tolerated as empty overrides (defaults).
        r = self.client.post(base + "/templates/resolve", json={"template_id": TID})
        if r.status_code == 200:
            self.assert_resolution_contract(r.json(), TID)
        else:
            self.assertIn(r.status_code, (400, 422), r.text)

    def test_no_teacher_cold_start_templates_resolve_and_preflight(self):
        pid = self.project("cold-start")
        real_connect = socket.socket.connect

        def loopback_only_connect(sock, address):
            host = address[0] if isinstance(address, tuple) and address else None
            if host in ("127.0.0.1", "::1", "localhost", ""):
                return real_connect(sock, address)
            raise AssertionError(f"off-host network connect during cold start: {address!r}")

        with patch("xmodel_ext.data.generation.builder.configured_teacher",
                   side_effect=AssertionError("teacher configuration touched in cold start")), \
             patch("xmodel_ext.workflow.df13_cuda.train_cuda",
                   side_effect=AssertionError("train_cuda executed during config cold start")), \
             patch("xmodel_ext.workflow.df13_arms.execute_run",
                   side_effect=AssertionError("execute_run executed during config cold start")), \
             patch("socket.socket.connect", loopback_only_connect):
            r_cat = self.client.get(f"{self.base_url(pid)}/templates")
            self.assertEqual(r_cat.status_code, 200, r_cat.text)
            self.assert_catalog_contract(r_cat.json(), pid)

            r_res = self.client.post(f"{self.base_url(pid)}/templates/resolve",
                                     json={"template_id": TID, "overrides": {}})
            self.assertEqual(r_res.status_code, 200, r_res.text)
            res = r_res.json()
            self.assert_resolution_contract(res, TID)
            self.assertEqual(res["parameters"]["rank"], 8)
            self.assertEqual(res["parameters"]["learning_rate"], 0.0001)
            self.assertEqual(res["parameters"]["max_steps"], 100)
            self.assertEqual(res["parameters"]["max_new_tokens"], 4)

            r_pf = self.client.post(f"{self.base_url(pid)}/plan-preflight", json={
                "template_id": TID, "version": res["version"], "overrides": {},
                "model_ref": None, "data_refs": None,
                "expected_snapshot_digest": res["snapshot_digest"],
            })
            self.assertEqual(r_pf.status_code, 200, r_pf.text)
            pf = r_pf.json()
            self.assert_preflight_contract(pf, pid, res["snapshot_digest"])
            # Cold start on CPU without model/GPU must be an honest HOLD, never PLANNABLE.
            self.assertEqual(pf["state"], "HOLD")
            self.assertIs(pf["plannable"], False)
            self.assertTrue(pf["field_errors"])

        # Cold start neither starts nor queues a run nor mutates resources to BUSY.
        self.assertFalse(self.service.store.busy())
        self.assertEqual(self.service.workspace()["resources"][0]["state"], "AVAILABLE")

    def test_template_catalog_scope_digest_stability_and_t01_binding(self):
        p1, p2 = self.project("catalog-a"), self.project("catalog-b")
        url1 = f"{self.base_url(p1)}/templates"
        r1 = self.client.get(url1)
        r2 = self.client.get(url1)
        r3 = self.client.get(f"{self.base_url(p2)}/templates")
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json(), r2.json())
        self.assert_catalog_contract(r1.json(), p1)
        self.assert_catalog_contract(r3.json(), p2)
        self.assertEqual(r1.json()["catalog_digest"], r3.json()["catalog_digest"])
        self.assertNotEqual(r1.json()["catalog_digest"], "0" * 64)

        # Summaries stay bound to T01's template registry (not forged templates or versions).
        t01_summaries = {(s["template_id"], s["version"]): s for s in studio.list_templates()}
        for item in r1.json()["templates"]:
            key = (item["template_id"], item["version"])
            self.assertIn(key, t01_summaries)
            self.assertEqual(item.get("recipe_digest"), t01_summaries[key]["recipe_digest"])
            self.assertEqual(set(item.get("editable_parameters", [])), set(EDITABLE))

    def test_resolve_deterministic_rank_lr_max_steps_and_diff(self):
        pid = self.project()
        overrides = {"rank": 16, "learning_rate": 0.0002, "max_steps": 20}
        expected = studio.resolve_template(TID, overrides, version=VERSION)

        b1 = self.resolve_ok(pid, overrides)
        b2 = self.resolve_ok(pid, dict(reversed(list(overrides.items()))))
        b3 = self.resolve_ok(pid, overrides)
        self.assertEqual(b1, b2)
        self.assertEqual(b1, b3)
        self.assertEqual(b1["snapshot_digest"], expected.snapshot["snapshot_digest"])
        self.assertEqual(b1["recipe_digest"], expected.recipe.identity)
        self.assertEqual(b1["parameters"], expected.parameters)
        self.assertEqual(b1["parameters"]["rank"], 16)
        self.assertEqual(b1["parameters"]["learning_rate"], 0.0002)
        self.assertEqual(b1["parameters"]["max_steps"], 20)
        self.assertEqual(b1["parameters"]["max_new_tokens"], 4)

        for k in ("rank", "learning_rate", "max_steps"):
            self.assertEqual(b1["sources"][k], "override")
        self.assertNotEqual(b1["sources"]["max_new_tokens"], "override")
        self.assertEqual(b1["diff"]["by_field"], {
            "rank": {"before": 8, "after": 16},
            "learning_rate": {"before": 0.0001, "after": 0.0002},
            "max_steps": {"before": 100, "after": 20},
        })
        self.assertEqual(set(b1["diff"]["changed_fields"]), {"rank", "learning_rate", "max_steps"})
        self.assertEqual(b1["diff"]["removed"], {})
        self.assertIs(b1["diff"]["complete"], True)
        self.assertIn("max_new_tokens", b1["diff"]["preserved"])
        # Derived read-only alpha tracks resolved rank, never client-overridable.
        self.assertEqual(b1["unwired_parameters"]["alpha"]["value"], 32)
        self.assertIs(b1["unwired_parameters"]["alpha"]["read_only"], True)
        self.assertEqual(b1["native_editable_specs"]["rank"]["range"]["minimum"], 1)
        self.assertEqual(b1["native_editable_specs"]["rank"]["range"]["maximum"], 64)

        # Partial edit preserves untouched parameters with explicit provenance.
        partial = self.resolve_ok(pid, {"rank": 12})
        self.assertEqual(partial["parameters"]["rank"], 12)
        self.assertEqual(partial["parameters"]["learning_rate"], 0.0001)
        self.assertEqual(partial["parameters"]["max_steps"], 100)
        self.assertEqual(partial["diff"]["by_field"], {"rank": {"before": 8, "after": 12}})
        self.assertTrue({"learning_rate", "max_steps", "max_new_tokens"} <= set(partial["diff"]["preserved"]))

        # Optional version omitted/null also resolves the pinned default template version.
        r = self.client.post(f"{self.base_url(pid)}/templates/resolve",
                             json={"template_id": TID, "version": None, "overrides": {"rank": 12}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["version"], VERSION)
        self.assertEqual(r.json()["snapshot_digest"], partial["snapshot_digest"])

    def test_resolve_records_same_project_resource_bindings(self):
        pid = self.project()
        model_ref = str(self.assets / "student-provenance")
        data_refs = ["fit-version-a", "fit-version-b"]
        b = self.resolve_ok(pid, {"rank": 8}, model_ref=model_ref, data_refs=data_refs)
        rb = b.get("resource_bindings") or {}
        self.assertEqual(rb.get("model_ref"), model_ref)
        self.assertEqual(rb.get("data_refs"), data_refs)
        plain = self.resolve_ok(pid, {"rank": 8})
        self.assertNotEqual(b["snapshot_digest"], plain["snapshot_digest"])
        self.assertEqual(b["parameters"], plain["parameters"])

    def test_resolve_unknown_and_read_only_fields_structured_400(self):
        pid = self.project()
        by = self.assert_structured_400(self.do_resolve(pid, {"not_a_param": 1}), ["not_a_param"])
        err = by["not_a_param"][0]
        self.assertEqual(err.get("code"), "UNKNOWN_PARAMETER")
        self.assertTrue(set(EDITABLE) <= set(err.get("allowed") or []))

        # Multiple invalid fields are all reported in one structured 400 response.
        multi = self.do_resolve(pid, {"not_a_param": 1, "alpha": 32, "rank": 99})
        by_multi = self.assert_structured_400(multi, ["not_a_param", "alpha", "rank"])
        self.assertEqual(by_multi["alpha"][0].get("code"), "READ_ONLY_PARAMETER")
        self.assertEqual(by_multi["rank"][0]["range"]["minimum"], 1)
        self.assertEqual(by_multi["rank"][0]["range"]["maximum"], 64)

        for field in ("alpha", "target_modules", "max_new_tokens"):
            with self.subTest(read_only=field):
                by_ro = self.assert_structured_400(self.do_resolve(pid, {field: 8}), [field])
                self.assertEqual(by_ro[field][0].get("code"), "READ_ONLY_PARAMETER")
        self.assertEqual(by_ro["max_new_tokens"][0]["range"]["minimum"], 1)

        # Unknown template_id and unpinned/unknown version use T01 FieldError details.
        by_tid = self.assert_structured_400(self.do_resolve(pid, {}, template_id="no-such-template"),
                                           ["template_id"])
        self.assertEqual(by_tid["template_id"][0].get("code"), "UNKNOWN_TEMPLATE")
        self.assert_structured_400(self.do_resolve(pid, {}, version="9.9.9"), ["version"])

    def test_resolve_out_of_range_fields_structured_400_range_details(self):
        pid = self.project()
        cases = [
            ("rank", 0, "minimum", 1),
            ("rank", 65, "maximum", 64),
            ("learning_rate", 0, "exclusiveMinimum", 0),
            ("learning_rate", -0.001, "exclusiveMinimum", 0),
            ("learning_rate", 5.0, "maximum", 1.0),
            ("max_steps", 0, "minimum", 1),
        ]
        for field, bad, bound, expected in cases:
            with self.subTest(field=field, bad=bad):
                by = self.assert_structured_400(self.do_resolve(pid, {field: bad}), [field])
                rng = by[field][0]["range"]
                self.assertIsInstance(rng, dict)
                self.assertEqual(rng.get(bound), expected)
                spec_rng = studio.describe_template(TID)["native_editable_specs"][field]["range"]
                for key in ("minimum", "maximum", "exclusiveMinimum"):
                    if key in spec_rng:
                        self.assertEqual(rng.get(key), spec_rng[key])
                self.assertEqual(by[field][0].get("code"), "PARAMETER_OUT_OF_RANGE")

        # Booleans are not integers; wrong types carry field/range metadata, not 500.
        for field, bad in (("rank", True), ("max_steps", False), ("learning_rate", True)):
            with self.subTest(type_field=field):
                by = self.assert_structured_400(self.do_resolve(pid, {field: bad}), [field])
                self.assertIsInstance(by[field][0]["range"], dict)

    def test_values_remain_editable_client_side_and_stateless_on_server(self):
        # Browser/widget input preservation is covered by UI tests; here we assert the
        # backend exposes editable specs and never locks or persists user edits.
        pid = self.project()
        first = self.resolve_ok(pid, {"rank": 16, "learning_rate": 0.0002, "max_steps": 30})
        for field in EDITABLE:
            spec = first["native_editable_specs"][field]
            self.assertIs(spec["editable"], True)
            self.assertIs(spec["read_only"], False)
            self.assertIn("range", spec)
        # A rejected edit does not poison subsequent edits or mutate the global template.
        self.assert_structured_400(self.do_resolve(pid, {"rank": 999}), ["rank"])
        second = self.resolve_ok(pid, {"rank": 24, "learning_rate": 0.0003, "max_steps": 40})
        self.assertEqual(second["parameters"]["rank"], 24)
        self.assertEqual(second["parameters"]["learning_rate"], 0.0003)
        self.assertEqual(second["parameters"]["max_steps"], 40)
        self.assertEqual(studio.resolve_template(TID).parameters["rank"], 8)
        fresh_default = self.resolve_ok(pid, {})
        self.assertEqual(fresh_default["parameters"]["rank"], 8)

    def test_plan_digest_changes_require_fresh_preflight(self):
        pid = self.project()
        ov_a = {"rank": 8, "learning_rate": 0.0001, "max_steps": 10}
        ov_b = {"rank": 16, "learning_rate": 0.0001, "max_steps": 10}
        snap_a = self.resolve_ok(pid, ov_a)["snapshot_digest"]
        snap_b = self.resolve_ok(pid, ov_b)["snapshot_digest"]
        self.assertNotEqual(snap_a, snap_b)

        r_a = self.preflight(pid, ov_a, expected_snapshot_digest=snap_a)
        self.assertEqual(r_a.status_code, 200, r_a.text)
        pf_a = self.assert_preflight_contract(r_a.json(), pid, snap_a)
        self.assertEqual(pf_a.get("scope"), "STUDIO_PLAN_PREFLIGHT")

        # T02B receipt self-digest and stateless freshness contract survive HTTP transport.
        self.assertEqual(digest({k: v for k, v in pf_a.items() if k != "preflight_digest"}),
                         pf_a["preflight_digest"])
        fresh_a = evaluate_preflight_freshness(pf_a, template_id=TID, overrides=ov_a, project_id=pid)
        self.assertIs(fresh_a["receipt_digest_valid"], True)
        self.assertIs(fresh_a["plan_changed"], False)
        self.assertIs(fresh_a["training_authorized"], False)
        self.assertIs(fresh_a["runnable"], False)

        drift = evaluate_preflight_freshness(pf_a, template_id=TID, overrides=ov_b, project_id=pid)
        self.assertIs(drift["receipt_digest_valid"], True)
        self.assertIs(drift["plan_changed"], True)
        self.assertIs(drift["plan_drift"], True)
        self.assertIs(drift["fresh_preflight_required"], True)
        self.assertIs(drift["valid"], False)
        self.assertIn("PLAN_DIGEST_CHANGED", drift["reasons"])
        self.assertIs(drift["runnable"], False)
        self.assertIs(drift["training_authorized"], False)

        # Preflight on changed parameters produces a different plan_digest.
        r_b = self.preflight(pid, ov_b, expected_snapshot_digest=snap_b)
        self.assertEqual(r_b.status_code, 200, r_b.text)
        pf_b = self.assert_preflight_contract(r_b.json(), pid, snap_b)
        self.assertNotEqual(pf_b["plan_digest"], pf_a["plan_digest"])

        # Client presenting an old expected_snapshot_digest after editing parameters is rejected.
        stale = self.client.post(f"{self.base_url(pid)}/plan-preflight",
                                 json=self.preflight_body(ov_b, snap_a))
        if stale.status_code == 200:
            sb = stale.json()
            self.assert_preflight_contract(sb, pid, expected_snapshot_digest=None)
            self.assertEqual(sb["state"], "HOLD")
            self.assertIs(sb["plannable"], False)
            codes = {e.get("code") for e in sb["field_errors"]}
            self.assertTrue(codes & {"EXPECTED_SNAPSHOT_DIGEST_MISMATCH", "PLAN_DIGEST_MISMATCH"},
                            f"stale snapshot digest not flagged: {codes}")
        else:
            self.assertIn(stale.status_code, (400, 409, 422), stale.text)

    def test_cpu_missing_model_environment_returns_honest_hold(self):
        pid = self.project("cpu-hold")
        # 1. Cold config without model_ref on CPU -> 200 HOLD, never crash or PLANNABLE.
        r_none = self.preflight(pid, {"rank": 4, "learning_rate": 0.0001, "max_steps": 4},
                                model_ref=None)
        self.assertEqual(r_none.status_code, 200, r_none.text)
        b_none = r_none.json()
        self.assert_preflight_contract(b_none, pid)
        self.assertEqual(b_none["state"], "HOLD")
        self.assertIs(b_none["plannable"], False)
        self.assertTrue(b_none["reasons"] or b_none["field_errors"])

        # 2. Missing local model path (string and dict model_ref) -> honest 200 HOLD.
        missing = str(self.assets / "does-not-exist-student")
        for mref in (missing, {"path": missing}):
            with self.subTest(model_ref=mref):
                snap = self.resolve_ok(pid, {"rank": 4}, model_ref=mref)["snapshot_digest"]
                r = self.preflight(pid, {"rank": 4}, expected_snapshot_digest=snap, model_ref=mref)
                self.assertEqual(r.status_code, 200, r.text)
                body = self.assert_preflight_contract(r.json(), pid, snap)
                self.assertEqual(body["state"], "HOLD")
                self.assertIs(body["plannable"], False)
                self.assertIs(body["runnable"], False)
                self.assertIs(body["training_authorized"], False)
                # Model/tokenizer blocking reasons are surfaced explicitly.
                self.assertTrue(any("MODEL" in str(e.get("code", "")) or "TOKENIZER" in str(e.get("code", ""))
                                    or "MODEL" in str(e.get("field", "")) for e in body["field_errors"]),
                                f"no model/tokenizer blocking detail in HOLD: {body['field_errors']}")

        # 3. Missing native dependency environment (T02B dependency matrix contract) -> HOLD.
        svc_env = self.service.plan_preflight(template_id=TID, overrides={"rank": 4, "max_steps": 4},
                                             project_id=pid,
                                             environment={"cuda": None, "packages": {"trl": None}})
        self.assertEqual(svc_env["state"], "HOLD")
        self.assertIn("NATIVE_DEPENDENCY_MISSING", svc_env["fields"]["dependencies"]["reasons"])
        self.assertIs(svc_env["runnable"], False)

    def test_plannable_never_implies_runnable_across_configs(self):
        pid = self.project()
        for ov in ({"rank": 4, "max_steps": 4}, {"rank": 16, "learning_rate": 0.0002, "max_steps": 32},
                   {"learning_rate": 0.0005}):
            r = self.preflight(pid, ov)
            self.assertEqual(r.status_code, 200, r.text)
            body = self.assert_preflight_contract(r.json(), pid)
            # Even if a backend/environment combination yields PLANNABLE, authority stays False.
            self.assertIs(body["runnable"], False)
            self.assertIs(body["verified_runnable"], False)
            self.assertIs(body["training_authorized"], False)
            # T05B explicit contract migration: runs is candidate-only (never SUPPORTED).
            caps = self.service.workspace()["capabilities"]
            self.assertEqual(caps["runs"], "CANDIDATE")
            self.assertNotEqual(caps["runs"], "SUPPORTED")
            self.assertEqual(caps["evaluation"], "PENDING")
        self.assertFalse(self.service.store.busy())

    def test_client_forged_runnable_support_and_admission_fields_rejected(self):
        pid = self.project()
        forged_cases = [
            {"runnable": True}, {"training_authorized": True}, {"verified_runnable": True},
            {"plannable": True}, {"run_authorized": True}, {"application_runnable": True},
            {"supported": True}, {"support": "SUPPORTED"}, {"support_state": "SUPPORTED"},
            {"native_supported": True}, {"admission": "APPROVED"}, {"data_admission": "ADMITTED"},
            {"training_admission": "ALLOWED"}, {"admitted": True}, {"scope": "RUN_AUTHORIZED"},
        ]
        for extra in forged_cases:
            with self.subTest(forged=extra):
                r_res = self.client.post(f"{self.base_url(pid)}/templates/resolve",
                                         json={**self.resolve_body({"rank": 16}), **extra})
                self.assertIn(r_res.status_code, (400, 403, 422),
                              f"forged field accepted by resolve: {extra} -> {r_res.status_code} {r_res.text}")
                self.assert_no_authority(r_res.json())

                r_pf = self.client.post(f"{self.base_url(pid)}/plan-preflight",
                                        json={**self.preflight_body({"rank": 16}), **extra})
                self.assertIn(r_pf.status_code, (400, 403, 422),
                              f"forged field accepted by preflight: {extra} -> {r_pf.status_code} {r_pf.text}")
                self.assert_no_authority(r_pf.json())

        # Catalog endpoint never honors forged runnable/support/admission query params.
        r_cat = self.client.get(f"{self.base_url(pid)}/templates",
                                params={"runnable": "true", "training_authorized": "true",
                                        "support": "SUPPORTED", "admission": "APPROVED"})
        self.assertEqual(r_cat.status_code, 200, r_cat.text)
        self.assert_catalog_contract(r_cat.json(), pid)

        # Forged support/admission flags inside parameter overrides are unknown fields -> 400.
        bad_ov = {"runnable": True, "training_authorized": True, "supported": True,
                  "support_state": "SUPPORTED", "admission": "APPROVED", "data_admission": "ADMITTED"}
        by = self.assert_structured_400(self.do_resolve(pid, bad_ov), list(bad_ov))
        for key in bad_ov:
            self.assertEqual(by[key][0].get("code"), "UNKNOWN_PARAMETER")
        self.assertFalse(self.service.store.busy())

    def test_cross_project_resource_references_rejected(self):
        pid_a = self.project("project-a")
        pid_b = self.project("project-b")
        snap_default = self.resolve_ok(pid_a, {})["snapshot_digest"]

        foreign_model_refs = [
            {"path": str(self.assets), "project": pid_b},
            {"path": str(self.assets), "project_id": pid_b},
            {"asset": {"project_id": pid_b}},
        ]
        foreign_data_refs = [
            [{"version_id": "a" * 64, "project": pid_b}],
            [{"version_id": "a" * 64, "project_id": pid_b}],
        ]
        for mref in foreign_model_refs:
            with self.subTest(foreign_model_ref=mref):
                # Resolve must not return 200 echoing foreign project bindings (strict client rejects).
                r_res = self.do_resolve(pid_a, {}, model_ref=mref)
                self.assertIn(r_res.status_code, (400, 403, 404, 422), r_res.text)
                self.assert_no_authority(r_res.json())

                r_pf = self.preflight(pid_a, {}, expected_snapshot_digest=snap_default, model_ref=mref)
                self.assert_fail_closed_rejection(r_pf, pid=pid_a, cross_project=True)

        for drefs in foreign_data_refs:
            with self.subTest(foreign_data_refs=drefs):
                r_res = self.do_resolve(pid_a, {}, data_refs=drefs)
                self.assertIn(r_res.status_code, (400, 403, 404, 422), r_res.text)
                self.assert_no_authority(r_res.json())

                r_pf = self.preflight(pid_a, {}, expected_snapshot_digest=snap_default, data_refs=drefs)
                self.assert_fail_closed_rejection(r_pf, pid=pid_a, cross_project=True)

        # Real dataset version registered under project B referenced from project A.
        f = self.assets / "foreign-fit.jsonl"
        row = dict(id="1", group="g", role="FIT", direction="zh-my", source="甲", target="က",
                   origin="synthetic_fixture")
        f.write_text(json.dumps(row) + "\n", encoding="utf-8")
        reg = self.client.post(f"/api/v1/projects/{pid_b}/datasets/register",
                               json={"name": "foreign-fit", "schema_type": "translation", "path": str(f)})
        self.assertEqual(reg.status_code, 200, reg.text)
        foreign_vid = reg.json()["version_id"]
        r_pf_vid = self.preflight(pid_a, {}, expected_snapshot_digest=snap_default, data_refs=[foreign_vid])
        if r_pf_vid.status_code == 200:
            b = self.assert_preflight_contract(r_pf_vid.json(), pid_a)
            # A version owned by another project can never yield a PLANNABLE training preflight.
            self.assertIs(b["plannable"], False)
            self.assertEqual(b["state"], "HOLD")
        else:
            self.assertIn(r_pf_vid.status_code, (400, 403, 404, 409, 422), r_pf_vid.text)

    def test_cross_project_plan_references_and_project_spoofing_rejected(self):
        pid_a = self.project("plan-a")
        pid_b = self.project("plan-b")
        base_a = self.base_url(pid_a)
        snap_default = self.resolve_ok(pid_a, {})["snapshot_digest"]

        # Cross-project plan payloads / plan IDs in preflight body are rejected or fail closed on HOLD.
        cross_plan_payloads = [
            {"plan": {"project_id": pid_b, "project": pid_b, "template_id": TID,
                      "parameters": {"rank": 4, "max_steps": 4}}},
            {"plan": {"project": pid_b, "namespace": "application", "controls": {"rank": 4}}},
            {"plan_id": "b" * 64, "plan_project_id": pid_b},
            {"plan_digest": "c" * 64, "project_id": pid_b},
            {"project_id": pid_b},
            {"project": pid_b},
        ]
        for extra in cross_plan_payloads:
            with self.subTest(payload=extra):
                r = self.client.post(base_a + "/plan-preflight",
                                     json={**self.preflight_body({}, snap_default), **extra})
                self.assert_fail_closed_rejection(r, pid=pid_a, cross_project=True)
                if r.status_code == 200 and "project_id" in r.json():
                    self.assertEqual(r.json()["project_id"], pid_a)

        # Cross-project RunSpec built for project B passed via service preflight (T02B contract)
        # returns HOLD with CROSS_PROJECT_PLAN and never runnable.
        from xmodel_ext.contracts import (DatasetManifest, EvaluationProtocol, ModelRef,
                                          SelectionReceipt, loads, teacher_assisted_lora)
        h, t, ns = "a" * 64, "b" * 64, "application"
        inputs = {
            "teacher": ModelRef("t", t, h, "teacher"), "student": ModelRef("s", h, h, "student"),
            "fit": DatasetManifest(h, "FIT", "FIT_SOURCE_MANIFEST", ns),
            "dev": DatasetManifest(h, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", ns),
            "evaluation_protocol": EvaluationProtocol(h, "DEV_SELECTION"),
            "selection": SelectionReceipt(ns, t, h, h, h, h),
        }
        recipe = teacher_assisted_lora()
        adapters = {s["capability"]: "1" for s in loads(recipe.canonical_json)["stages"]}
        rs = recipe.build_plan(pid_b, ns, inputs, adapters,
                               {"rank": 4, "learning_rate": 0.0001, "max_steps": 4, "max_new_tokens": 4})
        r_cross = self.service.plan_preflight(rs, project_id=pid_a, model_path=str(self.assets / "missing"))
        self.assertEqual(r_cross["state"], "HOLD")
        self.assertIn("CROSS_PROJECT_PLAN", r_cross["fields"]["plan"]["reasons"])
        self.assertIs(r_cross["runnable"], False)
        self.assertIs(r_cross["training_authorized"], False)


if __name__ == "__main__":
    unittest.main()
