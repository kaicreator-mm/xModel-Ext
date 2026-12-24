"""R4.5 T06B parameter advice & apply service/HTTP integration tests (CPU only).

FIXTURE DISCLOSURE:
Every persisted run/evaluation receipt written by this module is an explicitly
SYNTHETIC PERSISTED TEST RECEIPT (synthetic=True, fictional model_id
"SYNTHETIC-PERSISTED-MODEL", notes marked synthetic). They are NOT real model
measurements and NOT real model recommendations. They live in the service's own
persisted evidence directory so the service derives conditions, structured
records and matching trusted_receipts exclusively from persisted storage and
exercises the real T06B advise_parameters / apply_parameter_suggestion(s)
contracts. No GPU, teacher, network or training is ever started.
"""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.advisor import verify_applied_preflight
from xmodel_ext.contracts.experience import PROVENANCE_EXTERNAL_IMPORT, PROVENANCE_LOCAL_RUN
from xmodel_ext.contracts.studio import resolve_template
from xmodel_ext.workflow.service import (
    ApplicationService, build_parameter_evidence_receipt, _atomic_write_json,
)

TID = "teacher-assisted-lora"
PROTOCOL = digest({"synthetic_persisted_protocol": "t06b-api-tests-v1"})
DF13_EXPERIENCE_ID = "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d"
ROUTES_ADVICE = "/api/v1/projects/{pid}/studio/parameter-advice"
ROUTES_APPLY = "/api/v1/projects/{pid}/studio/parameter-advice/apply"


def conditions(**overrides):
    c = {
        "model": {"model_id": "SYNTHETIC-PERSISTED-MODEL", "version": "syn-rev-1"},
        "directions": ["zh-my", "my-zh"],
        "backend": {"route": "trl-peft-cuda-fp32-v1", "dtype": "float32"},
        "data_distribution": {
            "dataset_id": "synthetic-persisted-fit", "version": "syn-fit-v1", "role": "FIT",
            "direction_counts": {"zh-my": 36, "my-zh": 36}, "unique_rows": 72,
        },
        "budget": {"max_steps": 80, "token_budget": 4000, "token_tolerance": 50, "update_tolerance": 0},
    }
    c.update(overrides)
    return c


def dir_metrics(*, positive=True):
    if positive:
        return {
            "n": 12, "complete": 12, "missing_reference_count": 0,
            "delta_corpus_chrfpp": 1.6, "delta_sentence_chrfpp": 1.2,
            "candidate_semantic_status": "REVIEWED", "severe_count_delta": -1,
            "length_cap_increased": False, "disputed_count_delta": 0,
        }
    return {
        "n": 12, "complete": 9, "missing_reference_count": 1,
        "delta_corpus_chrfpp": -3.2, "delta_sentence_chrfpp": -2.4,
        "candidate_semantic_status": "DEGRADED", "severe_count_delta": 3,
        "length_cap_increased": True, "disputed_count_delta": 2,
    }


def persist_env(project_id, *, run_id, seed, parameters=None, kind="POSITIVE", origin="LOCAL",
                provenance=None, cond=None, synthetic=True, training_receipt_digest=None, notes=None):
    c = cond if cond is not None else conditions()
    parameters = parameters if parameters is not None else {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
    positive = kind == "POSITIVE"
    if kind == "FAILURE":
        execution = {"terminal_state": "FAILED", "training_completed": False, "actual_updates": 17,
                     "reload_ok": False, "actual_tokens": 900, "failure_code": "NONFINITE_GRADIENT"}
    elif kind == "BLOCKED":
        execution = {"terminal_state": "BLOCKED", "training_completed": False, "actual_updates": 0,
                     "reload_ok": False, "failure_code": "PREFLIGHT_BLOCKED"}
    else:
        execution = {
            "terminal_state": "COMPLETED", "training_completed": True,
            "actual_updates": c["budget"]["max_steps"], "reload_ok": positive,
            "actual_tokens": c["budget"].get("token_budget", 4000),
        }
    evaluation = {
        "role": "DEV_SELECTION", "protocol_digest": PROTOCOL,
        "budget_matched": kind != "BLOCKED", "comparable": kind != "BLOCKED",
        "directions": {d: dir_metrics(positive=positive) for d in c["directions"]},
        "retention_regressed": False if positive else True,
        "report_digest": digest({"synthetic_persisted_eval_report": run_id}),
    }
    default_prov = PROVENANCE_LOCAL_RUN if origin == "LOCAL" else PROVENANCE_EXTERNAL_IMPORT
    return build_parameter_evidence_receipt(
        project_id, run_id=run_id, seed=seed, parameters=parameters, execution=execution,
        evaluation=evaluation, outcome=kind, conditions=c, origin=origin,
        provenance=provenance or default_prov, synthetic=synthetic,
        training_receipt_digest=training_receipt_digest,
        notes=notes or "EXPLICITLY SYNTHETIC PERSISTED TEST RECEIPT (not a real model recommendation)",
    )


class ParameterAdviceAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ApplicationService(self.root / "state")
        self.client = TestClient(create_app(self.service), base_url="http://127.0.0.1")
        self.pid = self.client.post("/api/v1/projects", json={"name": "advice-p1", "domain": "translation"}).json()["id"]

    def persist(self, env, pid=None):
        return self.service.persist_parameter_evidence_receipt(pid or self.pid, env)

    def advice_url(self, pid=None):
        return ROUTES_ADVICE.format(pid=pid or self.pid)

    def apply_url(self, pid=None):
        return ROUTES_APPLY.format(pid=pid or self.pid)

    def post_advice(self, body, pid=None, expect=200):
        r = self.client.post(self.advice_url(pid), json=body)
        self.assertEqual(r.status_code, expect, r.text)
        return r.json()

    def assert_no_authority(self, body):
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIs(body["training_admission_granted"], False)
        self.assertIs(body["auto_executed"], False)

    def assert_never_suggests_values(self, report, values):
        for s in report["suggestions"]:
            self.assertNotIn(s["value"], values)
        self.assertEqual(report["suggestions"], [])


class R45AdviceScenarioAPITests(ParameterAdviceAPITests):
    def test_no_match_returns_unknown_and_keeps_preset(self):
        # Persisted matching-model family? No: all persisted envelopes mismatch model version/backend/budget.
        self.persist(persist_env(self.pid, run_id="syn-nm-1", seed=1,
                                 cond=conditions(model={"model_id": "SYNTHETIC-PERSISTED-MODEL", "version": "other-rev"})))
        self.persist(persist_env(self.pid, run_id="syn-nm-2", seed=2,
                                 cond=conditions(backend={"route": "trl-peft-cuda-fp16-v1", "dtype": "float16"})))
        self.persist(persist_env(self.pid, run_id="syn-nm-3", seed=3,
                                 cond=conditions(budget={"max_steps": 200, "token_budget": 4000, "token_tolerance": 50, "update_tolerance": 0})))
        overrides = {"rank": 12, "learning_rate": 0.00015, "max_steps": 40}
        rep = self.post_advice({"conditions": conditions(), "overrides": overrides})
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["status"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        self.assertIs(rep["keep_preset"], True)
        self.assertEqual(rep["preset_overrides"], overrides)
        self.assertEqual(rep["effective_overrides"], overrides)
        self.assertEqual(rep["uncertainty"]["level"], "UNKNOWN")
        self.assertIn("NO_MATCHING_STRUCTURED_RECORDS", rep["reason_codes"])
        self.assertEqual(rep["service_evidence"]["trusted_receipt_count"], 3)
        self.assertEqual(rep["filter_summary"]["excluded_count"], 3)
        self.assertEqual(rep["parameter_assessments"]["rank"]["value"], 12)
        self.assertEqual(rep["parameter_assessments"]["rank"]["suggested_value"], None)
        self.assertIs(rep["service_evidence"]["client_trusted_receipts_accepted"], False)
        self.assertIs(rep["service_evidence"]["client_structured_records_accepted"], False)
        self.assertIn("SYNTHETIC", rep["evidence_disclosure"])
        self.assert_no_authority(rep)

    def test_external_only_is_risk_context_never_numeric_source(self):
        self.persist(persist_env(self.pid, run_id="syn-ext-pos", seed=21, origin="EXTERNAL",
                                 parameters={"rank": 32, "learning_rate": 0.0009, "max_steps": 80}))
        self.persist(persist_env(self.pid, run_id="syn-ext-neg", seed=22, kind="NEGATIVE", origin="EXTERNAL",
                                 parameters={"rank": 64, "learning_rate": 0.0007, "max_steps": 80}))
        rep = self.post_advice({"conditions": conditions(), "overrides": {"learning_rate": 0.0001}})
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        self.assertIn("EXTERNAL_EVIDENCE_ONLY", rep["reason_codes"])
        self.assertIn("NO_COMPARABLE_LOCAL_POSITIVE", rep["reason_codes"])
        self.assertEqual(rep["sources"], [])
        self.assertEqual(rep["preset_overrides"], {"learning_rate": 0.0001})
        self.assertEqual(rep["parameter_assessments"]["learning_rate"]["value"], 0.0001)
        ext_notes = [n for n in rep["risk_notes"] if n.get("origin") == "EXTERNAL"]
        self.assertTrue(ext_notes)
        self.assertTrue(all(n["numeric_suggestion_allowed"] is False for n in ext_notes))
        self.assertTrue(all(x["numeric_suggestion_allowed"] is False for x in rep["counterexamples"]))
        self.assertEqual(rep["service_evidence"]["trusted_receipt_count"], 0,
                         "external persisted records never receive LOCAL_RUN trusted receipts")
        self.assert_no_authority(rep)

    def test_failures_only_keep_preset_and_failed_values_never_suggested(self):
        failed_lrs = {0.0005, 0.0007, 0.0009}
        for i, lr in enumerate(sorted(failed_lrs)):
            kind = ("FAILURE", "NEGATIVE", "BLOCKED")[i]
            self.persist(persist_env(self.pid, run_id=f"syn-fail-{i}", seed=30 + i, kind=kind,
                                     parameters={"rank": 24 + i * 8, "learning_rate": lr, "max_steps": 80}))
        rep = self.post_advice({"conditions": conditions(), "overrides": {"learning_rate": 0.00012, "rank": 10}})
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        self.assertIn("FAILURES_ONLY", rep["reason_codes"])
        self.assertEqual(rep["parameter_assessments"]["learning_rate"]["value"], 0.00012)
        self.assertEqual(rep["parameter_assessments"]["rank"]["value"], 10)
        self.assertEqual(rep["preset_overrides"], {"learning_rate": 0.00012, "rank": 10})
        structured_ce = [x for x in rep["counterexamples"] if x.get("evidence_kind") == "STRUCTURED"]
        self.assertEqual(len(structured_ce), 3)
        self.assertTrue(all(x["numeric_suggestion_allowed"] is False for x in rep["counterexamples"]))
        self.assert_no_authority(rep)

    def test_same_condition_conflict_and_parameter_disagreement_return_unknown(self):
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        self.persist(persist_env(self.pid, run_id="syn-cf-pos", seed=101, parameters=good, kind="POSITIVE"))
        self.persist(persist_env(self.pid, run_id="syn-cf-neg", seed=202,
                                 parameters={"rank": 16, "learning_rate": 0.0003, "max_steps": 80}, kind="NEGATIVE"))
        rep = self.post_advice({"conditions": conditions(), "overrides": {"learning_rate": 0.0001}})
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        self.assertIn("SAME_CONDITION_DIFFERENT_SEED_CONFLICT", rep["reason_codes"])
        self.assertIs(rep["conflicts"]["blocked"], True)
        self.assertIs(rep["keep_preset"], True)
        self.assertEqual(rep["parameter_assessments"]["learning_rate"]["value"], 0.0001)
        self.assertTrue(any(x.get("evidence_kind") == "STRUCTURED" for x in rep["counterexamples"]))
        self.assert_no_authority(rep)

        # Both positive on different seeds with disagreeing values also fail closed.
        pid2 = self.client.post("/api/v1/projects", json={"name": "advice-disagree", "domain": "translation"}).json()["id"]
        self.persist(persist_env(pid2, run_id="syn-d1", seed=11, parameters={"learning_rate": 0.0002}), pid=pid2)
        self.persist(persist_env(pid2, run_id="syn-d2", seed=22, parameters={"learning_rate": 0.0005}), pid=pid2)
        rep2 = self.post_advice({"conditions": conditions()}, pid=pid2)
        self.assertEqual(rep2["state"], "UNKNOWN")
        all_codes = [r for field in ("rank", "learning_rate", "max_steps")
                     for r in rep2["parameter_assessments"][field]["reason_codes"]]
        self.assertIn("PARAMETER_NOT_OBSERVED_IN_POSITIVE_EVIDENCE", all_codes)
        self.assertIn("SEED_PARAMETER_DISAGREEMENT", rep2["parameter_assessments"]["learning_rate"]["reason_codes"])

    def test_comparable_local_positive_from_persisted_receipts_verified_and_suggested(self):
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        for s in (11, 12):
            self.persist(persist_env(self.pid, run_id=f"syn-pos-{s}", seed=s, parameters=good))
        # Non-matching positive with tempting lr 0.0009 must be filtered out before explanation.
        self.persist(persist_env(self.pid, run_id="syn-other-model", seed=99,
                                 parameters={"rank": 16, "learning_rate": 0.0009, "max_steps": 80},
                                 cond=conditions(model={"model_id": "SYNTHETIC-PERSISTED-MODEL", "version": "wrong-rev"})))
        rep = self.post_advice({"conditions": conditions(), "overrides": {"rank": 8, "max_steps": 40}})
        self.assertEqual(rep["state"], "SUGGESTED")
        self.assertEqual({s["field"] for s in rep["suggestions"]}, {"rank", "learning_rate", "max_steps"})
        by_f = {s["field"]: s for s in rep["suggestions"]}
        self.assertEqual(by_f["learning_rate"]["value"], 0.0002)
        self.assertEqual(by_f["rank"]["value"], 16)
        for field, s in by_f.items():
            self.assertEqual(s["sample_count"], 2)
            self.assertEqual(s["seed_count"], 2)
            self.assertEqual(len(s["sources"]), 2)
            self.assertTrue(all(src["verified_source"] is True and src["verified_receipt_digest"] for src in s["sources"]))
            self.assertTrue(all(src["origin"] == "LOCAL" for src in s["sources"]))
            self.assertNotIn("syn-other-model", {src["run_id"] for src in s["sources"]})
            self.assertTrue(s["counterexamples"], "DF13 historical negative risk counterexamples must be attached")
            self.assertIn(s["uncertainty"]["level"], ("LOW", "MEDIUM", "HIGH"))
            self.assertEqual(s["overrides"], {field: s["value"]})
        self.assertIs(rep["service_evidence"]["contains_synthetic_persisted_receipts"], True)
        self.assertIn("SYNTHETIC persisted test receipt", rep["evidence_disclosure"])
        self.assertEqual(rep["effective_overrides"], rep["preset_overrides"])
        self.assert_no_authority(rep)

    def test_conditions_derived_from_persisted_run_id_receipt(self):
        c = conditions()
        self.persist(persist_env(self.pid, run_id="syn-derive-cond-run-a", seed=31, cond=c))
        self.persist(persist_env(self.pid, run_id="syn-derive-cond-run-b", seed=32, cond=c))
        rep = self.post_advice({"run_id": "syn-derive-cond-run-a", "overrides": {"max_steps": 40}})
        self.assertEqual(rep["conditions"]["model"], c["model"])
        self.assertEqual(rep["conditions"]["backend"], c["backend"])
        self.assertEqual(rep["conditions"]["data_distribution"]["dataset_id"], "synthetic-persisted-fit")
        self.assertEqual(rep["conditions"]["budget"]["token_budget"], 4000)
        self.assertEqual(rep["conditions"]["directions"], ["my-zh", "zh-my"])
        self.assertEqual(rep["state"], "SUGGESTED")
        self.assertEqual(rep["sample_count"], 2)
        # Unknown run_id never silently falls back to unrelated runs.
        self.post_advice({"run_id": "does-not-exist-in-project"}, expect=400)

    def test_project_isolation_and_native_df13_negative_ledger_risk_only(self):
        other = self.client.post("/api/v1/projects", json={"name": "other-proj", "domain": "translation"}).json()["id"]
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        for s in (1, 2):
            self.persist(persist_env(self.pid, run_id=f"p1-only-{s}", seed=s, parameters=good), pid=self.pid)
        rep_other = self.post_advice({"conditions": conditions()}, pid=other)
        self.assertEqual(rep_other["state"], "UNKNOWN")
        self.assertEqual(rep_other["service_evidence"]["accepted_record_count"], 0)
        self.assertIs(rep_other["keep_preset"], True)

        # Native persisted DF13 ledger under project runs: negative my-zh delta, risk/counterexample only.
        self.persist(persist_env(self.pid, run_id="df13-persisted-neg", seed=42,
                                 parameters={"rank": 8, "learning_rate": 0.0001, "max_steps": 80}, kind="NEGATIVE"))
        run_id = "0" * 31 + "a"
        with self.service.store._db() as db:
            db.execute("INSERT INTO plans(id,project_id,spec_json,executable) VALUES(?,?,?,0)",
                       ("plan-" + run_id, self.pid, "{}"))
            db.execute("INSERT INTO runs(id,plan_id,request_key,state) VALUES(?,?,?,?)",
                       (run_id, "plan-" + run_id, "req-" + run_id, "COMPLETE"))
        rdir = self.service.root / "runs" / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        comp_body = {
            "scope": "DATA_CONTRIBUTION_CANDIDATE", "comparable": True, "reasons": [],
            "dev": {"metrics": {"my-zh": {"n": 12, "candidate_minus_reference_chrfpp": -3.203939, "candidate_semantic_status": "REVIEWED"},
                                "zh-my": {"n": 12, "candidate_minus_reference_chrfpp": 0.083587, "candidate_semantic_status": "REVIEWED"}}},
        }
        comp = {**comp_body, "report_id": digest(comp_body)}
        ledger = {"scope": "DF13_MATCHED_ARMS_RUN", "plan_id": "df13-syn", "comparison": comp}
        _atomic_write_json(rdir / "ledger.json", ledger, exclusive=True)

        df13_cond = conditions(model={"model_id": "Qwen3-1.7B", "version": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
                               data_distribution={"dataset_id": "df13-persisted-neg-fit", "version": "v1", "role": "FIT",
                                                  "direction_counts": {"zh-my": 36, "my-zh": 36}, "unique_rows": 72})
        self.persist(persist_env(self.pid, run_id="df13-matching-neg-env", seed=43, kind="NEGATIVE",
                                 parameters={"rank": 8, "learning_rate": 0.0001, "max_steps": 80}, cond=df13_cond))
        rep = self.post_advice({"conditions": df13_cond})
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        df13_hist = [n for n in rep["risk_notes"] if n.get("experience_id") == DF13_EXPERIENCE_ID]
        self.assertTrue(df13_hist and df13_hist[0]["is_df13_negative"] and not df13_hist[0]["numeric_suggestion_allowed"])
        native_df13 = rep["service_evidence"]["df13_persisted_negative_risk"]
        self.assertEqual(len(native_df13), 1)
        self.assertEqual(native_df13[0]["run_id"], run_id)
        self.assertEqual(native_df13[0]["role"], "RISK_AND_COUNTEREXAMPLE_ONLY")
        self.assertIs(native_df13[0]["numeric_suggestion_allowed"], False)
        self.assertEqual(native_df13[0]["direction_deltas"]["my-zh"], -3.203939)
        self.assertTrue(all(s["value"] != 0.0001 for s in rep["suggestions"]))
        self.assert_no_authority(rep)

    def test_evidence_over_2000_files_fails_closed_instead_of_silent_truncation(self):
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        for s in (701, 702):
            self.persist(persist_env(self.pid, run_id=f"syn-cap-{s}", seed=s, parameters=good))
        ev_dir = self.service.root / "parameter-evidence" / self.pid
        # 1998 filler files named z-*.json sort AFTER every 64-hex envelope filename, so with
        # 2001 files total the old [:2000] slice deterministically dropped BOTH real envelopes
        # (silent evidence drift: SUGGESTED on 2 receipts -> UNKNOWN on 0 receipts).
        for i in range(1998):
            (ev_dir / f"z-filler-{i:04d}.json").write_bytes(b'{"filler":true}')

        # Boundary: exactly 2000 files still loads completely (all real receipts visible).
        rep_ok = self.post_advice({"conditions": conditions()}, expect=200)
        self.assertEqual(rep_ok["service_evidence"]["scanned_files"], 2000)
        self.assertEqual(rep_ok["service_evidence"]["accepted_record_count"], 2)
        self.assertEqual(rep_ok["state"], "SUGGESTED")

        # 2001st file: client gets a clear failure, never a silently truncated advice report.
        (ev_dir / "z-filler-1998.json").write_bytes(b'{"filler":true}')
        r = self.client.post(self.advice_url(), json={"conditions": conditions()})
        self.assertEqual(r.status_code, 400, r.text)
        detail = r.json().get("detail", "")
        self.assertIn("2000", detail)
        self.assertIn("evidence", detail.lower())
        self.assertNotIn("advice_digest", r.json())

        with self.assertRaises(ValueError) as ctx:
            self.service.studio_parameter_advice(self.pid, conditions=conditions())
        self.assertIn("2000", str(ctx.exception))

        # Apply path reuses the same evidence loader and must fail closed as well.
        r_apply = self.client.post(self.apply_url(), json={
            "accepted": True, "suggestion_ids": [rep_ok["suggestions"][0]["suggestion_id"]],
            "advice_digest": rep_ok["advice_digest"], "advice_context": rep_ok["advice_context"],
        })
        self.assertEqual(r_apply.status_code, 400, r_apply.text)
        self.assertIn("2000", r_apply.json().get("detail", ""))


class R45AdviceForgeryAndImmutabilityTests(ParameterAdviceAPITests):
    def setUp(self):
        super().setUp()
        self.preset_overrides = {"rank": 10, "learning_rate": 0.0001, "max_steps": 50}
        self.proposal = resolve_template(TID, self.preset_overrides).to_dict()
        self.conditions = conditions()
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        self.envs = [persist_env(self.pid, run_id=f"syn-trusted-{s}", seed=s, parameters=good) for s in (401, 402)]
        for e in self.envs:
            self.persist(e)
        self.advice = self.post_advice({"proposal": self.proposal, "conditions": self.conditions})
        self.assertEqual(self.advice["state"], "SUGGESTED")

    def apply_body(self, **overrides):
        lr_sid = next(s["suggestion_id"] for s in self.advice["suggestions"] if s["field"] == "learning_rate")
        body = {
            "accepted": True, "suggestion_ids": [lr_sid],
            "advice_digest": self.advice["advice_digest"], "advice_context": self.advice["advice_context"],
        }
        body.update(overrides)
        return body

    def test_client_trusted_receipts_raw_records_and_authority_flags_never_accepted(self):
        forged_tr = [{"run_id": "forged", "record": {}}]
        forbidden_bodies = [
            {"trusted_receipts": forged_tr},
            {"structured_records": [self.envs[0]["conditions"]]},
            {"allow_synthetic_fixtures": True},
            {"runnable": True},
            {"training_authorized": True},
            {"training_admission_granted": True},
            {"run_authorized": True},
            {"execution_authorized": True},
            {"authority": "admin"},
        ]
        for extra in forbidden_bodies:
            r = self.client.post(self.advice_url(), json={"conditions": self.conditions, **extra})
            self.assertEqual(r.status_code, 422, (extra, r.text))
            r2 = self.client.post(self.apply_url(), json=self.apply_body(**extra))
            self.assertEqual(r2.status_code, 422, (extra, r2.text))

        # Direct service calls also reject via Python kwargs guard.
        for kw in ({"trusted_receipts": forged_tr}, {"structured_records": []},
                   {"allow_synthetic_fixtures": True}, {"training_authorized": True},
                   {"runnable": True}, {"run_authorized": True}):
            with self.assertRaises(ValueError):
                self.service.studio_parameter_advice(self.pid, conditions=self.conditions, **kw)
            with self.assertRaises(ValueError):
                self.service.studio_parameter_suggestion_apply(self.pid, **self.apply_body(), **kw)
        self.assert_no_authority(self.advice)

    def test_tampered_and_authority_carrying_persisted_envelopes_rejected(self):
        from xmodel_ext.contracts.experience import validate_structured_experience
        ev_dir = self.service.root / "parameter-evidence" / self.pid
        e1 = self.envs[1]
        rec402 = validate_structured_experience({
            "origin": e1["origin"], "provenance": e1["provenance"], "method": e1["method"],
            "model": e1["conditions"]["model"], "directions": e1["conditions"]["directions"],
            "backend": e1["conditions"]["backend"], "data_distribution": e1["conditions"]["data_distribution"],
            "budget": e1["conditions"]["budget"], "seed": e1["seed"], "parameters": e1["parameters"],
            "execution": e1["execution"], "evaluation": e1["evaluation"], "outcome": e1["outcome"],
            "source": {"run_id": e1["run_id"]}, "notes": e1["notes"],
        }).record_digest

        # 1) Fresh project with ONLY a tampered persisted envelope: fails closed to UNKNOWN.
        p_only = self.client.post("/api/v1/projects", json={"name": "tamper-only", "domain": "translation"}).json()["id"]
        t_env = persist_env(p_only, run_id="only-tampered-run", seed=7)
        self.persist(t_env, pid=p_only)
        t_path = self.service.root / "parameter-evidence" / p_only / (t_env["evidence_receipt_digest"] + ".json")
        tampered_t = copy.deepcopy(t_env)
        tampered_t["parameters"]["learning_rate"] = 0.0009
        t_path.write_bytes(canonical(tampered_t))
        rep_only = self.post_advice({"conditions": self.conditions}, pid=p_only)
        self.assertEqual(rep_only["state"], "UNKNOWN")
        self.assertEqual(rep_only["service_evidence"]["accepted_record_count"], 0)
        self.assertEqual(rep_only["service_evidence"]["rejected_receipt_count"], 1)
        self.assert_no_authority(rep_only)

        # 2) In mixed project, tampered 401 is quarantined while valid 402 still verifies on its own.
        tampered = copy.deepcopy(self.envs[0])
        tampered["parameters"]["learning_rate"] = 0.0009
        (ev_dir / (tampered["evidence_receipt_digest"] + ".json")).write_bytes(canonical(tampered))

        # Envelope with extra authority flag sealed with a fresh digest still rejected.
        hostile_body = {k: v for k, v in self.envs[0].items() if k != "evidence_receipt_digest"}
        hostile_body["training_authorized"] = True
        hostile = {**hostile_body, "evidence_receipt_digest": digest(hostile_body)}
        (ev_dir / (hostile["evidence_receipt_digest"] + ".json")).write_bytes(canonical(hostile))

        # External provenance spoofing LOCAL_RUN.
        spoof = persist_env(self.pid, run_id="spoof-local-run", seed=9, origin="EXTERNAL",
                            provenance=PROVENANCE_LOCAL_RUN)
        (ev_dir / (spoof["evidence_receipt_digest"] + ".json")).write_bytes(canonical(spoof))

        rep2 = self.post_advice({"conditions": self.conditions})
        self.assertGreaterEqual(rep2["service_evidence"]["rejected_receipt_count"], 3)
        # Only the untampered 402 receipt can supply numeric values; tampered 0.0009 is never used.
        self.assertEqual(rep2["state"], "SUGGESTED")
        self.assertEqual(rep2["parameter_assessments"]["learning_rate"]["sample_count"], 1)
        by_f = {s["field"]: s for s in rep2["suggestions"]}
        self.assertEqual(by_f["learning_rate"]["value"], 0.0002)
        for s in rep2["suggestions"]:
            self.assertEqual({src["record_digest"] for src in s["sources"]}, {rec402})
            self.assertEqual(s["sample_count"], 1)
        self.assert_no_authority(rep2)

    def test_ambiguous_same_run_id_receipts_fail_closed_to_unknown(self):
        # Two distinct envelopes claiming the SAME run_id with different positive parameters:
        # service mints two distinct trusted receipts for one run_id -> AMBIGUOUS_TRUSTED_RECEIPT.
        p3 = self.client.post("/api/v1/projects", json={"name": "amb", "domain": "translation"}).json()["id"]
        self.persist(persist_env(p3, run_id="dup-ambiguous-run", seed=5, parameters={"learning_rate": 0.0004}), pid=p3)
        self.persist(persist_env(p3, run_id="dup-ambiguous-run", seed=5, parameters={"learning_rate": 0.0005}), pid=p3)
        rep = self.post_advice({"conditions": conditions()}, pid=p3)
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertIn("UNVERIFIED_LOCAL_SOURCE_EXCLUDED", rep["reason_codes"])
        unver = rep["filter_summary"]["unverified_excluded"]
        self.assertTrue(unver)
        self.assertTrue(any("AMBIGUOUS_TRUSTED_RECEIPT" in x["verification_reasons"] for x in unver))
        self.assertEqual(rep["sources"], [])
        self.assert_no_authority(rep)

    def test_apply_creates_new_snapshot_preserves_proposal_and_forces_fresh_preflight(self):
        old_pf = self.service.studio_plan_preflight(
            self.pid, TID, self.preset_overrides, version=self.proposal["source_template_version"],
            expected_snapshot_digest=self.proposal["snapshot_digest"])
        proposal_before = copy.deepcopy(self.proposal)
        proposal_bytes_before = canonical(self.proposal)
        body = self.apply_body(prior_preflight_digest=old_pf["preflight_digest"], run_preflight=True)

        r = self.client.post(self.apply_url(), json=body)
        self.assertEqual(r.status_code, 200, r.text)
        applied = r.json()
        self.assertIs(applied["applied"], True)
        self.assertIs(applied["accepted_by_user"], True)
        self.assertIs(applied["advice_digest_verified"], True)
        self.assertIs(applied["proposal_immutable_verified"], True)
        self.assertIs(applied["original_proposal_preserved"], True)
        self.assertEqual(applied["original_proposal_sha256"], hashlib.sha256(proposal_bytes_before).hexdigest())
        self.assertNotEqual(applied["snapshot_digest"], self.proposal["snapshot_digest"])
        self.assertEqual(applied["previous_snapshot_digest"], self.proposal["snapshot_digest"])
        self.assertEqual(applied["previous_proposal_digest"], self.proposal["snapshot_digest"])
        self.assertEqual(applied["snapshot"]["parameters"]["learning_rate"], 0.0002)
        self.assertEqual(applied["snapshot"]["parameters"]["rank"], 10)
        self.assertEqual(applied["snapshot"]["parameters"]["max_steps"], 50)

        # Pure inner applied receipt satisfies contract digest and preflight verifier.
        inner = applied["applied_result"]
        self.assertEqual(digest({k: v for k, v in inner.items() if k != "applied_digest"}), inner["applied_digest"])
        old_check = verify_applied_preflight(inner, old_pf)
        self.assertIs(old_check["bound_to_new_plan"], False)
        self.assertIs(applied["prior_preflight_reused"], False)
        self.assertIs(applied["prior_preflight_invalidated"], True)
        self.assertIs(applied["prior_preflight_reusable"], False)
        self.assertIs(applied["fresh_preflight_required"], True)
        self.assertIs(applied["preflight_performed"], False)

        fp = applied["fresh_preflight"]
        self.assertIsNotNone(fp)
        self.assertEqual(fp["scope"], "STUDIO_PLAN_PREFLIGHT")
        self.assertEqual(fp["snapshot_digest"], applied["snapshot_digest"])
        self.assertEqual(fp["project_id"], self.pid)
        self.assertIs(fp["runnable"], False)
        self.assertIs(fp["training_authorized"], False)
        self.assertIs(applied["fresh_preflight_check"]["bound_to_new_plan"], True)
        self.assertIs(applied["fresh_preflight_check"]["still_requires_user_run_confirmation"], True)
        self.assertIs(applied["fresh_preflight_check"]["training_authorized"], False)
        self.assert_no_authority(applied)

        # Old preflight on server still bound to original snapshot; preset resolution unchanged.
        again_old = self.service.plan_preflight(template_id=TID, overrides=self.preset_overrides,
                                               project_id=self.pid, version=self.proposal["source_template_version"],
                                               environment={"cuda": None})
        self.assertEqual(again_old.get("snapshot_digest"), self.proposal["snapshot_digest"])
        self.assertEqual(resolve_template(TID, self.preset_overrides).to_dict(), self.proposal)
        self.assertEqual(canonical(self.proposal), proposal_bytes_before)

    def test_apply_requires_explicit_acceptance_and_explicit_selection(self):
        for bad in (False, None):
            r = self.client.post(self.apply_url(), json=self.apply_body(accepted=bad))
            self.assertEqual(r.status_code, 422 if bad is None else 400, r.text)
        for bad in (1, "true", "false", "yes"):
            r = self.client.post(self.apply_url(), json=self.apply_body(accepted=bad))
            self.assertEqual(r.status_code, 422, (bad, r.text))
        with self.assertRaises(ValueError):
            self.service.studio_parameter_suggestion_apply(self.pid, **self.apply_body(accepted=1))

        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(suggestion_ids=[])).status_code, 422)
        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(suggestion_ids=None)).status_code, 400)
        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(suggestion_id="unknown-sid")).status_code, 400)
        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(advice_digest="0" * 64)).status_code, 409)
        # UNKNOWN advice can never be applied even with accepted=True.
        p_empty = self.client.post("/api/v1/projects", json={"name": "empty", "domain": "translation"}).json()["id"]
        unk = self.post_advice({"conditions": self.conditions}, pid=p_empty)
        self.assertEqual(unk["state"], "UNKNOWN")
        r_unk = self.client.post(self.apply_url(pid=p_empty), json={
            "accepted": True, "suggestion_ids": [self.advice["suggestions"][0]["suggestion_id"]],
            "advice_digest": unk["advice_digest"], "advice_context": unk["advice_context"],
        })
        self.assertEqual(r_unk.status_code, 400, r_unk.text)

    def test_forged_client_advice_payload_never_supplies_values_and_stale_digest_rejected(self):
        lr = next(s for s in self.advice["suggestions"] if s["field"] == "learning_rate")
        sid = lr["suggestion_id"]
        # Attacker tampers value/source flags in advice body, keeps the REAL advice_digest.
        forged_advice = copy.deepcopy(self.advice)
        for item in forged_advice["suggestions"]:
            item["value"] = 0.99
            item["overrides"] = {item["field"]: 0.99}
            item["source"]["synthetic_fixture"] = True
            for src in item["sources"]:
                src["verified_source"] = False
                src["verified_receipt_digest"] = None
        r = self.client.post(self.apply_url(), json=self.apply_body(advice=forged_advice))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        # Server re-derived advice is authoritative: applied value is the REAL 0.0002, never forged 0.99.
        self.assertEqual(body["snapshot"]["parameters"]["learning_rate"], 0.0002)
        self.assertEqual(body["advice_digest"], self.advice["advice_digest"])
        self.assertEqual(body["server_rederived_advice_digest"], self.advice["advice_digest"])

        # Attacker self-seals a completely fake advice report with its own recomputed digest: 409 conflict.
        self_sealed = copy.deepcopy(forged_advice)
        self_sealed.pop("advice", None)
        self_sealed["advice_digest"] = digest({k: v for k, v in self_sealed.items() if k != "advice_digest"})
        r2 = self.client.post(self.apply_url(), json=self.apply_body(
            advice=self_sealed, advice_digest=self_sealed["advice_digest"]))
        self.assertEqual(r2.status_code, 409, r2.text)
        self.assertIn("re-run parameter advice", r2.json()["detail"])

        # Tampered proposal parameters with stale snapshot_digest -> 400 canonical resolution rejection.
        bad_prop = copy.deepcopy(self.proposal)
        bad_prop["parameters"]["rank"] = 63
        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(proposal=bad_prop)).status_code, 400)
        foreign_prop = {**self.proposal, "project_id": "another-project"}
        self.assertEqual(self.client.post(self.apply_url(), json=self.apply_body(proposal=foreign_prop)).status_code, 400)

        # User edited values are honored only within T01 ranges/allowlist.
        ok_edit = self.client.post(self.apply_url(), json=self.apply_body(edited_overrides={"learning_rate": 0.00025}))
        self.assertEqual(ok_edit.status_code, 200, ok_edit.text)
        self.assertEqual(ok_edit.json()["snapshot"]["parameters"]["learning_rate"], 0.00025)
        self.assertEqual(ok_edit.json()["user_edited_fields"], ["learning_rate"])
        for bad_ed in ({"rank": 9999}, {"alpha": 32}, {"learning_rate": 0}, {"training_authorized": 1}):
            r_bad = self.client.post(self.apply_url(), json=self.apply_body(edited_overrides=bad_ed))
            self.assertEqual(r_bad.status_code, 400, (bad_ed, r_bad.text))
            body_bad = r_bad.json()
            self.assertNotIn("snapshot", body_bad)
            self.assertIn(body_bad.get("training_authorized"), (None, False))
            self.assertIn(body_bad.get("runnable"), (None, False))
        rank_sid = next(s["suggestion_id"] for s in self.advice["suggestions"] if s["field"] == "rank")
        r_rank_range = self.client.post(self.apply_url(), json=self.apply_body(
            suggestion_ids=[rank_sid], edited_overrides={"rank": 9999}))
        self.assertEqual(r_rank_range.status_code, 400, r_rank_range.text)
        self.assertIs(r_rank_range.json().get("training_authorized"), False)
        self.assertTrue(r_rank_range.json().get("field_errors"))

    def test_stale_advice_digest_after_persisted_evidence_changes_returns_409(self):
        old_digest = self.advice["advice_digest"]
        # Persist an additional matching positive receipt -> sample_count/sources change -> advice_digest changes.
        self.persist(persist_env(self.pid, run_id="syn-late-added", seed=999,
                                 parameters={"rank": 16, "learning_rate": 0.0002, "max_steps": 80}))
        r = self.client.post(self.apply_url(), json=self.apply_body(advice_digest=old_digest))
        self.assertEqual(r.status_code, 409, r.text)
        fresh = self.post_advice({"proposal": self.proposal, "conditions": self.conditions})
        self.assertNotEqual(fresh["advice_digest"], old_digest)
        self.assertEqual(fresh["parameter_assessments"]["learning_rate"]["sample_count"], 3)

    def test_direct_service_proposal_immutability_bytes(self):
        prop = resolve_template(TID, self.preset_overrides).to_dict()
        snap = copy.deepcopy(prop)
        raw_before = canonical(prop)
        lr_sid = next(s["suggestion_id"] for s in self.advice["suggestions"] if s["field"] == "learning_rate")
        applied = self.service.studio_parameter_suggestion_apply(
            self.pid, accepted=True, suggestion_id=lr_sid, advice_digest=self.advice["advice_digest"],
            advice_context=self.advice["advice_context"])
        # Compare with same proposal passed directly: server context proposal equals canonical resolution.
        self.assertEqual(canonical(prop), raw_before)
        self.assertEqual(prop, snap)
        self.assertIs(applied["original_proposal_preserved"], True)
        self.assertNotEqual(applied["snapshot_digest"], prop["snapshot_digest"])


if __name__ == "__main__":
    unittest.main()
