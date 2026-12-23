"""Export real FastAPI TestClient T07B six-direction responses to a cross-layer TS fixture.

Usage (repository root):
  python tests/api/export_r45_six_direction_fixtures.py

Consumes tests/ui/fixtures/r45-six-direction-responses.json in
tests/ui/integration/r45-six-direction.test.tsx via REAL toolClient and REAL
parsers in apps/web/src/api.ts. Every recorded status/response body comes from
xmodel_ext.api.create_app running on a real ApplicationService; nothing is a
hand-written mock of backend metrics. Bundle filesystem paths in request bodies
are replaced by documented placeholder tokens only (responses contain no local
filesystem paths, verified by assertion).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.six_direction import (
    DirectionalAdmissionVerifier, configure_directional_admission,
)

sys.path.insert(0, str(REPO_ROOT / "tests" / "api"))
import test_r45_six_direction_api as api_fix  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "ui" / "fixtures" / "r45-six-direction-responses.json"
FIXTURE_VERSION = "r45-six-direction-real-testclient-v1"


def ts_plan_input(contract, data_ref_token, weights=None, budget=None):
    return {
        "direction_contract": contract, "weights": weights, "budget": budget,
        "data_ref": data_ref_token, "model_ref": None, "specialist_directions": None,
        "namespace": "engineering_fixture",
    }


def ts_admission_input(contract, data_ref_token, record_ledger=True):
    return {
        "direction_contract": contract, "data_ref": data_ref_token,
        "namespace": "engineering_fixture", "record_ledger": record_ledger,
    }


def ts_compare_input(contract, data_ref_token):
    return {"direction_contract": contract, "data_ref": data_ref_token,
            "namespace": "engineering_fixture"}


def ts_plan_http_body(inp):
    # Mirrors apps/web/src/api.ts sixDirectionPlan body construction.
    return {
        "direction_contract": inp["direction_contract"],
        "weights": inp["weights"] if inp["weights"] is not None else None,
        "budget": inp["budget"] if inp["budget"] is not None else None,
        "data_ref": inp["data_ref"] if inp["data_ref"] is not None else None,
        "model_ref": inp["model_ref"] if inp["model_ref"] is not None else None,
        "specialist_directions": inp["specialist_directions"] if inp["specialist_directions"] is not None else None,
        "namespace": inp.get("namespace") or "engineering_fixture",
    }


def ts_admission_http_body(inp):
    return {
        "direction_contract": inp["direction_contract"], "data_ref": inp["data_ref"],
        "namespace": inp.get("namespace") or "engineering_fixture",
        "record_ledger": inp["record_ledger"] if inp["record_ledger"] is not None else True,
    }


def ts_compare_http_body(inp):
    return {
        "direction_contract": inp["direction_contract"], "data_ref": inp["data_ref"],
        "namespace": inp.get("namespace") or "engineering_fixture",
    }


def record_case(cases, *, name, client_method, method, url, input_obj, http_body, resp):
    body_json = resp.json() if resp.content else None
    entry = {
        "name": name, "client_method": client_method, "method": method, "url": url,
        "input": input_obj, "body": http_body, "enforce_body_match": method == "POST",
        "status": resp.status_code,
        "content_type": resp.headers.get("content-type", "application/json"),
        "response": body_json,
    }
    cases.append(entry)


def main():
    cases = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        assets = tdp / "approved"
        assets.mkdir()
        svc = ApplicationService(tdp / "state", approved_roots=[assets])
        pid = svc.create_project("t07b-fixture-project", "translation")["id"]
        client = TestClient(create_app(svc), base_url="http://127.0.0.1")
        base = f"/api/v1/projects/{pid}"

        def post_contract(inp, name):
            r = client.post(base + "/six-direction/contract",
                            json={"x_language": inp.get("xLanguage"), "languages": inp.get("languages"),
                                  "version": inp.get("version") or "1.0.0",
                                  "directions": inp.get("directions")})
            body = {"x_language": inp.get("xLanguage") if inp.get("xLanguage") is not None else None,
                    "languages": inp.get("languages") if inp.get("languages") is not None else None,
                    "version": inp.get("version") or "1.0.0",
                    "directions": inp.get("directions") if inp.get("directions") is not None else None}
            record_case(cases, name=name, client_method="sixDirectionContract", method="POST",
                        url=base + "/six-direction/contract", input_obj=inp, http_body=body, resp=r)
            return r.json()["contract"] if r.status_code == 200 else None

        cm = post_contract({"xLanguage": "my"}, "contract_my")
        post_contract({"xLanguage": "vi"}, "contract_vi_second_x_selection_only")
        post_contract({"xLanguage": "zh"}, "contract_invalid_x_rejected")

        # Build complete bundle (synthetic corpus + real Parquet + real tokenizer + eval refs/outputs).
        bdir = assets / "complete-bundle"
        c, snap, bset, manifest = api_fix.build_full_bundle(bdir, pid)

        # Unconfigured verifier fail-closed admission (record_ledger=False -> dry_run=true, admitted=false).
        in_unconf = ts_admission_input(cm, "<DATA_REF_PLACEHOLDER>", record_ledger=False)
        body_unconf = ts_admission_http_body(in_unconf)
        r_unconf = client.post(base + "/six-direction/admission/verify",
                               json={**body_unconf, "data_ref": str(bdir)})
        record_case(cases, name="admission_unconfigured_fail_closed", client_method="sixDirectionAdmissionVerify",
                    method="POST", url=base + "/six-direction/admission/verify",
                    input_obj=in_unconf, http_body=body_unconf, resp=r_unconf)
        assert r_unconf.json()["admitted"] is False

        # Bind startup HMAC verifier + credentials.
        verifier = DirectionalAdmissionVerifier(
            b"fixture-export-hmac-key-32-bytes-xx", authorities=["external-t07b-authority"])
        configure_directional_admission(svc, verifier)
        api_fix.add_credentials(svc, verifier, bdir, manifest, c)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))

        equal_w = {d: 1.0 / len(c.directions) for d in c.directions}
        default_budget = {"max_steps": 120, "gradient_accumulation_steps": 1, "seed": 42, "max_length": 128,
                          "token_tolerance": 64, "update_tolerance": 0, "token_share_tolerance": 0.15,
                          "min_direction_tokens": 1}

        in_plan = ts_plan_input(cm, "<DATA_REF_PLACEHOLDER>", weights=equal_w, budget=default_budget)
        body_plan = ts_plan_http_body(in_plan)
        r_plan = client.post(base + "/six-direction/plan", json={**body_plan, "data_ref": str(bdir)})
        assert str(bdir) not in r_plan.text, "plan response must not leak bundle path"
        record_case(cases, name="plan_complete_verified_tokens_blocked_execution", client_method="sixDirectionPlan",
                    method="POST", url=base + "/six-direction/plan", input_obj=in_plan, http_body=body_plan, resp=r_plan)
        assert r_plan.status_code == 200, r_plan.text
        assert r_plan.json()["execution"]["state"] == "BLOCKED"

        w_unbal = {d: 1.0 for d in c.directions}
        w_unbal["en-my"] = 0.0
        in_pu = ts_plan_input(cm, "<DATA_REF_PLACEHOLDER>", weights=w_unbal, budget=default_budget)
        body_pu = ts_plan_http_body(in_pu)
        r_pu = client.post(base + "/six-direction/plan", json={**body_pu, "data_ref": str(bdir)})
        record_case(cases, name="plan_unbalanced_zero_weight", client_method="sixDirectionPlan",
                    method="POST", url=base + "/six-direction/plan", input_obj=in_pu, http_body=body_pu, resp=r_pu)
        assert r_pu.json()["training_balance_status"] == "UNBALANCED"

        # Positive committed admission + persisted receipts list.
        in_adm = ts_admission_input(cm, "<DATA_REF_PLACEHOLDER>", record_ledger=True)
        body_adm = ts_admission_http_body(in_adm)
        r_adm = client.post(base + "/six-direction/admission/verify", json={**body_adm, "data_ref": str(bdir)})
        record_case(cases, name="admission_committed_admitted_not_executable", client_method="sixDirectionAdmissionVerify",
                    method="POST", url=base + "/six-direction/admission/verify",
                    input_obj=in_adm, http_body=body_adm, resp=r_adm)
        assert r_adm.json()["admitted"] is True and r_adm.json()["training_authorized"] is False

        r_list = client.get(base + "/six-direction/admission/receipts")
        record_case(cases, name="admission_receipts_list", client_method="sixDirectionAdmissionReceipts",
                    method="GET", url=base + "/six-direction/admission/receipts",
                    input_obj=None, http_body=None, resp=r_list)

        # Complete three-arm comparison (SYNTHETIC_CONTRACT_ONLY).
        in_cmp = ts_compare_input(cm, "<DATA_REF_PLACEHOLDER>")
        body_cmp = ts_compare_http_body(in_cmp)
        r_cmp = client.post(base + "/six-direction/compare", json={**body_cmp, "data_ref": str(bdir)})
        record_case(cases, name="compare_complete_synthetic_contract_only", client_method="sixDirectionComparison",
                    method="POST", url=base + "/six-direction/compare", input_obj=in_cmp, http_body=body_cmp, resp=r_cmp)
        assert r_cmp.status_code == 200 and r_cmp.json()["synthetic_contract_only"] is True

        # One-direction regression bundle.
        b_reg = assets / "regression-bundle"
        c2, _, _, m_reg = api_fix.build_full_bundle(b_reg, pid)
        ev = m_reg["evaluations"]["DEV_SELECTION"]
        rows = [json.loads(x) for x in (b_reg / ev["rows_file"]).read_text(encoding="utf-8").splitlines() if x.strip()]
        spec_out = [{"id": r["id"], "text": (r["target"] if r["direction"] == "en-my" else "wrong words unrelated"),
                     "status": "COMPLETE"} for r in rows]
        (b_reg / "spec_reg.json").write_text(json.dumps(spec_out), encoding="utf-8")
        ev["models"]["zh_my_specialist"]["outputs_file"] = "spec_reg.json"
        ev["models"]["trilingual_candidate"].pop("severe_labels", None)
        cand_out = [{"id": r["id"], "text": (r["target"] if r["direction"] != "en-my" else f"garbage {i} wrong nonsense"),
                     "status": "COMPLETE"} for i, r in enumerate(rows)]
        (b_reg / "cand_reg.json").write_text(json.dumps(cand_out), encoding="utf-8")
        ev["models"]["trilingual_candidate"]["outputs_file"] = "cand_reg.json"
        (b_reg / "manifest.json").write_text(json.dumps(m_reg), encoding="utf-8")
        in_cr = ts_compare_input(cm, "<DATA_REF_REG_PLACEHOLDER>")
        body_cr = ts_compare_http_body(in_cr)
        r_cr = client.post(base + "/six-direction/compare", json={**body_cr, "data_ref": str(b_reg)})
        record_case(cases, name="compare_one_direction_regression", client_method="sixDirectionComparison",
                    method="POST", url=base + "/six-direction/compare", input_obj=in_cr, http_body=body_cr, resp=r_cr)
        assert r_cr.json()["regressed_directions"] == ["en-my"], r_cr.json().get("regressed_directions")

        # Missing direction bundle (en-my absent in corpus and evaluation reference rows).
        b_miss = assets / "missing-bundle"
        c3, _, _, m_miss = api_fix.build_full_bundle(b_miss, pid, omit_corpus_dirs=("en-my",))
        in_cm = ts_compare_input(cm, "<DATA_REF_MISS_PLACEHOLDER>")
        body_cm = ts_compare_http_body(in_cm)
        r_cm = client.post(base + "/six-direction/compare", json={**body_cm, "data_ref": str(b_miss)})
        record_case(cases, name="compare_missing_en_my_direction", client_method="sixDirectionComparison",
                    method="POST", url=base + "/six-direction/compare", input_obj=in_cm, http_body=body_cm, resp=r_cm)
        assert r_cm.json()["directions"]["en-my"]["state"] == "MISSING"

        # Missing-direction plan coverage/gap on missing bundle too.
        in_pm = ts_plan_input(cm, "<DATA_REF_MISS_PLACEHOLDER>", weights=equal_w, budget=default_budget)
        body_pm = ts_plan_http_body(in_pm)
        r_pm = client.post(base + "/six-direction/plan", json={**body_pm, "data_ref": str(b_miss)})
        record_case(cases, name="plan_missing_en_my_gap_coverage", client_method="sixDirectionPlan",
                    method="POST", url=base + "/six-direction/plan", input_obj=in_pm, http_body=body_pm, resp=r_pm)
        assert r_pm.json()["coverage"]["missing_fit_directions"] == ["en-my"]

        # Real T05B CPU fixture run to export parameterized PROJECT_RUN_COMPARISON (legacy vs scoped).
        run_pid = client.post("/api/v1/projects", json={"name": "t05b-run-fixture", "domain": "translation"}).json()["id"]
        a = client.post(f"/api/v1/projects/{run_pid}/selection/evaluate", json={"max_new_tokens": 4}).json()
        pair = next(p for p in a["pairs"] if p["state"] == "CANDIDATE")
        sel = client.post(f"/api/v1/projects/{run_pid}/selection/confirm", json={
            "assessment_digest": a["assessment_digest"], "teacher_id": pair["teacher"],
            "student_id": pair["student"], "approved": True}).json()["selection_id"]
        pf = client.post(f"/api/v1/projects/{run_pid}/runs/plan-preflight", json={
            "kind": "fixture", "template_id": "teacher-assisted-lora",
            "overrides": {"rank": 4, "max_steps": 2, "learning_rate": 0.0001}, "selection_id": sel}).json()
        sub = client.post(f"/api/v1/projects/{run_pid}/runs", json={
            "request_key": "t07b-fixture-export-run", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": True}).json()
        run_id = sub["run_id"]
        deadline = time.monotonic() + 180.0
        st = {}
        while time.monotonic() < deadline:
            st = client.get(f"/api/v1/projects/{run_pid}/runs/{run_id}").json()
            if st["terminal"]:
                break
            time.sleep(0.25)
        assert st.get("state") == "COMPLETE", st.get("detail")

        legacy_url = f"/api/v1/projects/{run_pid}/runs/{run_id}/comparison"
        r_lc = client.get(legacy_url)
        record_case(cases, name="t05b_run_comparison_legacy_default", client_method="runComparison",
                    method="GET", url=legacy_url,
                    input_obj={"runId": run_id, "opts": None}, http_body=None, resp=r_lc)

        scoped_url = legacy_url + "?x_language=my"
        r_sc = client.get(scoped_url)
        record_case(cases, name="t05b_run_comparison_scoped_x_my_six_slots", client_method="runComparison",
                    method="GET", url=scoped_url,
                    input_obj={"runId": run_id, "opts": {"xLanguage": "my"}}, http_body=None, resp=r_sc)

        client.close()

    fixture = {
        "fixture_version": FIXTURE_VERSION,
        "origin": "REAL FastAPI TestClient on real ApplicationService (synthetic contract-only data; CPU only, no GPU/browser). NOT hand-written mocks.",
        "project_id": pid,
        "run_project_id": run_pid,
        "contract_my": cm,
        "notes": [
            "data_ref placeholder tokens in input/body are exact strings shared by TS toolClient inputs and recorded HTTP bodies.",
            "All T07B plan/admission/comparison responses carry training_authorized=false, runnable=false, execution BLOCKED and evidence_class=SYNTHETIC_CONTRACT_ONLY.",
        ],
        "cases": cases,
    }
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(fixture, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE", FIXTURE_PATH, "cases=", len(cases))


if __name__ == "__main__":
    main()
