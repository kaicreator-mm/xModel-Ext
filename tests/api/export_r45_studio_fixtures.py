"""Export real FastAPI TestClient Studio responses to a cross-layer TS fixture.

Usage (from repository root, with PYTHONPATH=src or the script's built-in sys.path setup):
  python tests/api/export_r45_studio_fixtures.py            # regenerate JSON fixture
  python tests/api/export_r45_studio_fixtures.py --check    # compare only, never write
  python -m unittest tests.api.export_r45_studio_fixtures   # regression tests

The JSON file is consumed by tests/ui/integration/r45-studio-backend-contract.test.tsx,
which feeds every response through the REAL toolClient Studio methods and parsers in
apps/web/src/api.ts. Nothing here is a hand-written mock of the backend contract:
every recorded status/response body comes from xmodel_ext.api.create_app running on
a real ApplicationService. Only instantaneous host RAM/disk free readings and the
preflight_digest derived from them are masked for cross-run reproducibility (and the
unmasked self-digest is verified before masking).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FIXTURE_PATH = REPO_ROOT / "tests" / "ui" / "fixtures" / "r45-studio-responses.json"
FIXTURE_VERSION = "r45-studio-real-testclient-v1"
PROJECT_ID = "studio-fixture-project"
OTHER_PROJECT_ID = "studio-fixture-other-project"
TID = "teacher-assisted-lora"
VERSION = "1.1.0"

VOLATILE_MEASUREMENT_PLACEHOLDER = "<VOLATILE_INSTANTANEOUS_MEASUREMENT>"
VOLATILE_PREFLIGHT_DIGEST_PLACEHOLDER = "<VOLATILE_PREFLIGHT_DIGEST>"
MASKED_PREFLIGHT_FIELDS = (
    ("fields", "memory.ram", "available_ram_bytes"),
    ("fields", "storage.disk", "available_disk_bytes"),
    ("resources", "measured", "available_ram_bytes"),
    ("resources", "measured", "free_disk_bytes"),
)


def _toolclient_resolve_body(inp):
    """Exact body built by apps/web/src/api.ts studioResolveTemplate."""
    return {
        "template_id": inp["template_id"],
        "version": inp.get("version"),
        "overrides": inp["overrides"],
        "model_ref": inp.get("model_ref"),
        "data_refs": inp.get("data_refs"),
    }


def _toolclient_preflight_body(inp):
    """Exact body built by apps/web/src/api.ts studioPlanPreflight."""
    body = _toolclient_resolve_body(inp)
    body["expected_snapshot_digest"] = inp["expected_snapshot_digest"]
    return body


def _mask_preflight_response(response):
    masked = json.loads(json.dumps(response, ensure_ascii=False))
    if not isinstance(masked, dict) or masked.get("scope") != "STUDIO_PLAN_PREFLIGHT":
        return masked
    for path in MASKED_PREFLIGHT_FIELDS:
        node = masked
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = VOLATILE_MEASUREMENT_PLACEHOLDER
    masked["preflight_digest"] = VOLATILE_PREFLIGHT_DIGEST_PLACEHOLDER
    return masked


def _case_expectation(name, client_method, status, body, inp=None):
    inp = inp or {}
    if status == 200:
        # Mirror parseStudioPlanPreflight's expected_snapshot_digest echo guard.
        client_outcome = "resolves"
        if (client_method == "studioPlanPreflight" and inp.get("expected_snapshot_digest")
                and isinstance(body.get("snapshot_digest"), str)
                and body["snapshot_digest"] != inp["expected_snapshot_digest"]):
            client_outcome = "parser_error"
        out = {"kind": "ok", "client_outcome": client_outcome}
        if body.get("scope") == "STUDIO_PLAN_PREFLIGHT":
            out["state"] = body.get("state")
            out["plannable"] = body.get("plannable")
            out["field_error_count"] = len(body.get("field_errors") or [])
            out["field_error_codes"] = sorted({e.get("code") for e in body.get("field_errors", []) if e.get("code")})
        return out
    out = {"kind": "http_error", "client_outcome": "studio_http_error", "status": status}
    fes = body.get("field_errors") if isinstance(body, dict) else None
    if isinstance(fes, list) and fes:
        out["error_fields"] = sorted({e.get("field") for e in fes if isinstance(e, dict) and e.get("field")})
        out["error_codes"] = sorted({e.get("code") for e in fes if isinstance(e, dict) and e.get("code")})
    elif isinstance(body, dict) and isinstance(body.get("detail"), list):
        locs = [".".join(str(p) for p in item.get("loc", []) if p != "body")
                for item in body["detail"] if isinstance(item, dict)]
        out["error_fields"] = sorted(x for x in locs if x)
    return out


def build_fixture():
    """Run real TestClient calls and return the deterministic fixture dictionary."""
    from fastapi.testclient import TestClient
    from xmodel_ext.api import create_app
    from xmodel_ext.contracts import digest
    from xmodel_ext.workflow import ApplicationService

    tmp = tempfile.TemporaryDirectory()
    try:
        root = Path(tmp.name)
        assets = root / "assets"
        assets.mkdir()
        service = ApplicationService(root / "state", approved_roots=[assets])
        client = TestClient(create_app(service), base_url="http://127.0.0.1")

        # Create real projects through HTTP, then pin their random UUIDs to stable IDs
        # before any dependent records are written so fixture responses are reproducible.
        for label, stable_id in (("studio-fixture", PROJECT_ID), ("studio-fixture-other", OTHER_PROJECT_ID)):
            r = client.post("/api/v1/projects", json={"name": label, "domain": "translation"})
            assert r.status_code == 201, r.text
            db = sqlite3.connect(service.store.db_path if hasattr(service.store, "db_path") else service.root / "workspace.sqlite3")
            try:
                db.execute("UPDATE projects SET id=? WHERE id=?", (stable_id, r.json()["id"]))
                db.commit()
            finally:
                db.close()
        assert service.store.project(PROJECT_ID)["id"] == PROJECT_ID

        base = f"/api/v1/projects/{PROJECT_ID}/studio"

        def resolve_snap(overrides):
            body = _toolclient_resolve_body({"template_id": TID, "version": VERSION, "overrides": overrides})
            r = client.post(f"{base}/templates/resolve", json=body)
            assert r.status_code == 200, r.text
            return r.json()["snapshot_digest"]

        snap_rank4 = resolve_snap({"rank": 4})
        snap_rank4_steps4 = resolve_snap({"rank": 4, "max_steps": 4})
        snap_default = resolve_snap({})

        # (name, client_method, method, url, client_input, http_body, enforce_body_match)
        specs = [
            ("templates_ok", "studioTemplates", "GET",
             f"{base}/templates", None, None, False),

            ("resolve_defaults_ok", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {}}, None, True),

            ("resolve_overrides_ok", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION,
              "overrides": {"rank": 16, "learning_rate": 0.0002, "max_steps": 24}}, None, True),

            ("resolve_version_null_ok", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "overrides": {"rank": 12}}, None, True),

            ("resolve_resource_provenance_ok", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {"rank": 8},
              "model_ref": {"path": "/approved/models/student", "project_id": PROJECT_ID},
              "data_refs": [{"version_id": "a" * 64, "project": PROJECT_ID}]}, None, True),

            ("resolve_unknown_and_out_of_range_400", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION,
              "overrides": {"not_a_param": 1, "alpha": 32, "rank": 99}}, None, True),

            ("resolve_unknown_template_400", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": "no-such-template", "version": VERSION, "overrides": {}}, None, True),

            ("resolve_cross_project_model_ref_400", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {},
              "model_ref": {"path": "/approved/models/student", "project_id": OTHER_PROJECT_ID}}, None, True),

            ("resolve_cross_project_data_refs_400", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {},
              "data_refs": [{"version_id": "b" * 64, "project": OTHER_PROJECT_ID}]}, None, True),

            ("preflight_cold_start_hold_ok", "studioPlanPreflight", "POST",
             f"{base}/plan-preflight",
             {"template_id": TID, "version": VERSION, "overrides": {"rank": 4, "max_steps": 4},
              "expected_snapshot_digest": snap_rank4_steps4}, None, True),

            ("preflight_defaults_hold_ok", "studioPlanPreflight", "POST",
             f"{base}/plan-preflight",
             {"template_id": TID, "version": VERSION, "overrides": {},
              "expected_snapshot_digest": snap_default}, None, True),

            ("preflight_stale_snapshot_digest_hold", "studioPlanPreflight", "POST",
             f"{base}/plan-preflight",
             {"template_id": TID, "version": VERSION, "overrides": {"rank": 16},
              "expected_snapshot_digest": snap_rank4}, None, True),

            ("preflight_cross_project_model_ref_rejected", "studioPlanPreflight", "POST",
             f"{base}/plan-preflight",
             {"template_id": TID, "version": VERSION, "overrides": {},
              "model_ref": {"path": "/approved/models/student", "project_id": OTHER_PROJECT_ID},
              "expected_snapshot_digest": snap_default}, None, True),

            # Raw HTTP boundary cases: toolClient still issues the POST, and its real
            # non-OK StudioHttpError path must parse the recorded 422 / 404 body.
            ("preflight_extra_forbid_forged_runnable_422", "studioPlanPreflight", "POST",
             f"{base}/plan-preflight",
             {"template_id": TID, "version": VERSION, "overrides": {},
              "expected_snapshot_digest": snap_default},
             {**_toolclient_preflight_body({"template_id": TID, "version": VERSION, "overrides": {},
                                            "expected_snapshot_digest": snap_default}),
              "runnable": True, "training_authorized": True}, False),

            ("resolve_extra_forbid_forged_admission_422", "studioResolveTemplate", "POST",
             f"{base}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {}},
             {**_toolclient_resolve_body({"template_id": TID, "version": VERSION, "overrides": {}}),
              "data_admission": "ADMITTED"}, False),

            ("resolve_unknown_project_404", "studioResolveTemplate", "POST",
             f"{base.replace(PROJECT_ID, 'studio-fixture-unknown')}/templates/resolve",
             {"template_id": TID, "version": VERSION, "overrides": {}}, None, True),
        ]

        cases = []
        for name, client_method, method, url, inp, body_override, enforce in specs:
            if method == "GET":
                resp = client.request(method, url)
            else:
                if client_method == "studioResolveTemplate":
                    body = body_override if body_override is not None else _toolclient_resolve_body(inp)
                elif client_method == "studioPlanPreflight":
                    body = body_override if body_override is not None else _toolclient_preflight_body(inp)
                else:
                    body = body_override
                resp = client.request(method, url, json=body)
            status = resp.status_code
            content_type = resp.headers.get("content-type", "application/json")
            raw_body = resp.json()
            # Verify real unmasked preflight self-digest BEFORE masking volatile readings.
            if status == 200 and isinstance(raw_body, dict) and raw_body.get("scope") == "STUDIO_PLAN_PREFLIGHT":
                expected_digest = digest({k: v for k, v in raw_body.items() if k != "preflight_digest"})
                assert raw_body.get("preflight_digest") == expected_digest, f"{name}: broken preflight_digest"
                assert raw_body.get("runnable") is False
                assert raw_body.get("verified_runnable") is False
                assert raw_body.get("training_authorized") is False
            stored_response = _mask_preflight_response(raw_body)
            case = {
                "name": name,
                "client_method": client_method,
                "method": method,
                "url": url,
                "input": inp,
                "body": body_override,
                "enforce_body_match": enforce and body_override is None,
                "status": status,
                "content_type": content_type,
                "response": stored_response,
            }
            # Store exact expected toolClient request body (including non-enforced overrides).
            if method != "GET":
                case["body"] = body
            case["expect"] = _case_expectation(name, client_method, status, stored_response, inp)
            cases.append(case)

        # Never leak host temp paths or random per-run UUIDs into the fixture.
        serialized = json.dumps(cases, ensure_ascii=False)
        assert str(root) not in serialized, "temp root leaked into fixture"

        return {
            "fixture_version": FIXTURE_VERSION,
            "origin": ("REAL responses from fastapi.testclient.TestClient(create_app(ApplicationService(...))). "
                       "NOT hand-written mocks. See normalization for the only masked values."),
            "project_id": PROJECT_ID,
            "other_project_id": OTHER_PROJECT_ID,
            "template": {"template_id": TID, "version": VERSION,
                         "editable_parameters": ["rank", "learning_rate", "max_steps"]},
            "normalization": {
                "reason": ("Only instantaneous free RAM/disk byte counters and preflight_digest (computed over the "
                           "whole receipt including those counters) fluctuate between runs. Their values are replaced "
                           "by placeholders after verifying the real unmasked preflight_digest. Every other field "
                           "(plan_digest, snapshot_digest, recipe_digest, catalog_digest, fields, field_errors, "
                           "environment, bindings, state, flags) is the exact backend response."),
                "measurement_placeholder": VOLATILE_MEASUREMENT_PLACEHOLDER,
                "preflight_digest_placeholder": VOLATILE_PREFLIGHT_DIGEST_PLACEHOLDER,
                "masked_preflight_paths": [".".join(p) for p in MASKED_PREFLIGHT_FIELDS] + ["preflight_digest"],
            },
            "cases": cases,
        }
    finally:
        tmp.cleanup()


def write_fixture(path: Path = FIXTURE_PATH):
    data = build_fixture()
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return data


def load_committed_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class StudioFixtureRegressionTests(unittest.TestCase):
    def test_committed_fixture_matches_real_testclient_regeneration(self):
        self.assertTrue(FIXTURE_PATH.is_file(),
                        f"fixture missing: {FIXTURE_PATH}; run {Path(__file__).name}")
        committed = load_committed_fixture()
        regenerated = build_fixture()
        self.assertEqual(committed["fixture_version"], regenerated["fixture_version"])
        self.assertEqual([c["name"] for c in committed["cases"]], [c["name"] for c in regenerated["cases"]])
        if committed != regenerated:
            by_name = {c["name"]: c for c in committed["cases"]}
            diffs = [name for name, c in ((c["name"], c) for c in regenerated["cases"])
                     if by_name.get(name) != c]
            self.fail(f"committed Studio fixture is stale (cases differ: {diffs}); "
                      f"regenerate with: python tests/api/export_r45_studio_fixtures.py")

    def test_unmasked_live_routes_digest_freshness_and_non_authority(self):
        from fastapi.testclient import TestClient
        from xmodel_ext.api import create_app
        from xmodel_ext.contracts import digest
        from xmodel_ext.workflow import ApplicationService
        from xmodel_ext.workflow.service import evaluate_preflight_freshness

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "assets").mkdir()
        service = ApplicationService(root / "state", approved_roots=[root / "assets"])
        client = TestClient(create_app(service), base_url="http://127.0.0.1")
        pid = client.post("/api/v1/projects", json={"name": "live", "domain": "translation"}).json()["id"]
        base = f"/api/v1/projects/{pid}/studio"

        cat = client.get(f"{base}/templates")
        self.assertEqual(cat.status_code, 200, cat.text)
        self.assertEqual(cat.json()["scope"], "STUDIO_TEMPLATES")
        self.assertIs(cat.json()["runnable"], False)

        ov1 = {"rank": 4, "max_steps": 4}
        ov2 = {"rank": 12, "max_steps": 4}
        snap1 = client.post(f"{base}/templates/resolve",
                            json={"template_id": TID, "version": VERSION, "overrides": ov1}).json()["snapshot_digest"]
        snap2 = client.post(f"{base}/templates/resolve",
                            json={"template_id": TID, "version": VERSION, "overrides": ov2}).json()["snapshot_digest"]

        pf1 = client.post(f"{base}/plan-preflight",
                          json={"template_id": TID, "version": VERSION, "overrides": ov1,
                                "model_ref": None, "data_refs": None,
                                "expected_snapshot_digest": snap1})
        self.assertEqual(pf1.status_code, 200, pf1.text)
        b1 = pf1.json()
        self.assertEqual(b1["scope"], "STUDIO_PLAN_PREFLIGHT")
        self.assertEqual(digest({k: v for k, v in b1.items() if k != "preflight_digest"}),
                         b1["preflight_digest"])
        self.assertIs(b1["runnable"], False)
        self.assertIs(b1["training_authorized"], False)
        self.assertIs(b1["verified_runnable"], False)
        fresh = evaluate_preflight_freshness(b1, template_id=TID, overrides=ov1, project_id=pid)
        self.assertIs(fresh["receipt_digest_valid"], True)
        self.assertIs(fresh["plan_changed"], False)
        drift = evaluate_preflight_freshness(b1, template_id=TID, overrides=ov2, project_id=pid)
        self.assertIs(drift["plan_changed"], True)
        self.assertIs(drift["fresh_preflight_required"], True)
        self.assertIs(drift["runnable"], False)
        self.assertFalse(service.store.busy())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory and compare to committed fixture without writing")
    args = parser.parse_args(argv)
    if args.check:
        committed = load_committed_fixture()
        regenerated = build_fixture()
        if committed != regenerated:
            print("FIXTURE DRIFT: committed fixture differs from real TestClient responses", file=sys.stderr)
            return 1
        print(f"OK: fixture matches real TestClient ({len(regenerated['cases'])} cases)")
        return 0
    data = write_fixture()
    print(f"Wrote {FIXTURE_PATH} ({len(data['cases'])} real TestClient cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
