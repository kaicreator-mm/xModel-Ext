"""R4.5 T06B parameter advisor contract tests (CPU, no training, no execution grants).

IMPORTANT FIXTURE DISCLOSURE:
Every numeric structured record constructed by ``make_record`` in this module is a
SYNTHETIC UNIT FIXTURE with provenance="SYNTHETIC_UNIT_FIXTURE" and a fictional
model_id ("SYNTHETIC-FIXTURE-STUDENT" by default). It is NOT real model evidence
and NOT a real model recommendation. Positive fixture-based suggestions are only
produced when a test explicitly passes ``allow_synthetic_fixtures=True`` and are
labeled as synthetic fixture output. Real historical library records (including
actual DF13 negative evidence) are text risk context only and never produce
numeric parameter suggestions.
"""
import copy
import hashlib
import json
import unittest

from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.advisor import (
    advise_goal,
    advise_parameters,
    apply_parameter_suggestion,
    apply_parameter_suggestions,
    describe_parameter_advisor,
    verify_applied_preflight,
)
from xmodel_ext.contracts.experience import (
    LIBRARY,
    PROVENANCE_EXTERNAL_IMPORT,
    PROVENANCE_LOCAL_RUN,
    PROVENANCE_SYNTHETIC_FIXTURE,
    STRUCTURED_OUTCOMES,
    build_structured_library,
    build_trusted_receipt,
    filter_structured_experiences,
    match_structured_experience,
    positive_quality_assessment,
    resolve_experience,
    structured_experience_spec,
    validate_structured_experience,
    verify_structured_source,
)
from xmodel_ext.contracts.studio import describe_template, plan_goal, resolve_template

TID = "teacher-assisted-lora"
FIXTURE_PROTOCOL = digest({"synthetic_unit_fixture_protocol": "dev-v1"})
DF13_EXPERIENCE_ID = "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d"
DF13_CANONICAL_WITNESS = "xModel-Ext@ad9bce0928ad34c3f50aa5757f052661535c1f5a:R44-DF13"


def base_conditions(**overrides):
    c = {
        "model": {"model_id": "SYNTHETIC-FIXTURE-STUDENT", "version": "fixture-rev-1"},
        "directions": ["zh-my", "my-zh"],
        "backend": {"route": "trl-peft-cuda-fp32-v1", "dtype": "float32"},
        "data_distribution": {
            "dataset_id": "synthetic-fixture-fit",
            "version": "fixture-snap-v1",
            "role": "FIT",
            "direction_counts": {"zh-my": 40, "my-zh": 40},
            "unique_rows": 80,
        },
        "budget": {"max_steps": 60, "token_budget": 4000, "token_tolerance": 50, "update_tolerance": 0},
    }
    for k, v in overrides.items():
        c[k] = v
    return c


def positive_direction_metrics():
    return {
        "n": 12,
        "complete": 12,
        "missing_reference_count": 0,
        "delta_corpus_chrfpp": 1.5,
        "delta_sentence_chrfpp": 1.1,
        "candidate_semantic_status": "REVIEWED",
        "severe_count_delta": -1,
        "length_cap_increased": False,
        "disputed_count_delta": 0,
    }


def negative_direction_metrics():
    m = positive_direction_metrics()
    m.update(delta_corpus_chrfpp=-2.5, delta_sentence_chrfpp=-1.75,
             candidate_semantic_status="DEGRADED", severe_count_delta=2)
    return m


def make_record(*, parameters=None, seed=42, outcome="POSITIVE", origin="LOCAL",
                provenance=PROVENANCE_SYNTHETIC_FIXTURE, run_id=None, adoption=None, notes=None,
                model=None, directions=None, backend=None, data_distribution=None, budget=None,
                method="lora_sft", template_id=TID, dir_overrides=None, execution_overrides=None,
                evaluation_overrides=None, source_overrides=None, extra=None):
    # All defaults below belong to an explicitly labeled SYNTHETIC UNIT FIXTURE.
    c = base_conditions()
    model = copy.deepcopy(model if model is not None else c["model"])
    directions = list(directions if directions is not None else c["directions"])
    backend = copy.deepcopy(backend if backend is not None else c["backend"])
    data_distribution = copy.deepcopy(data_distribution if data_distribution is not None else c["data_distribution"])
    budget = copy.deepcopy(budget if budget is not None else c["budget"])
    parameters = dict(parameters if parameters is not None else {"rank": 16, "learning_rate": 0.0002, "max_steps": 80})

    if outcome == "POSITIVE":
        execution = {
            "terminal_state": "COMPLETED", "training_completed": True, "actual_updates": budget["max_steps"],
            "reload_ok": True, "actual_tokens": budget.get("token_budget", 4000),
        }
        dm = {d: positive_direction_metrics() for d in directions}
        budget_matched, comparable = True, True
    elif outcome == "FAILURE":
        execution = {
            "terminal_state": "FAILED", "training_completed": False, "actual_updates": 17,
            "reload_ok": False, "failure_code": "NONFINITE_GRADIENT",
        }
        dm = {d: negative_direction_metrics() for d in directions}
        budget_matched, comparable = True, False
    elif outcome == "BLOCKED":
        execution = {
            "terminal_state": "BLOCKED", "training_completed": False, "actual_updates": 0,
            "reload_ok": False, "failure_code": "PREFLIGHT_BLOCKED",
        }
        dm = {d: negative_direction_metrics() for d in directions}
        budget_matched, comparable = False, False
    else:
        execution = {
            "terminal_state": "COMPLETED", "training_completed": True, "actual_updates": budget["max_steps"],
            "reload_ok": True, "actual_tokens": budget.get("token_budget", 4000),
        }
        dm = {d: negative_direction_metrics() for d in directions}
        budget_matched, comparable = True, True

    if execution_overrides:
        execution.update(execution_overrides)
    evaluation = {
        "role": "DEV_SELECTION",
        "protocol_digest": FIXTURE_PROTOCOL,
        "budget_matched": budget_matched,
        "comparable": comparable,
        "directions": dm,
        "retention_regressed": False,
    }
    if evaluation_overrides:
        evaluation.update(evaluation_overrides)

    for d, patch in (dir_overrides or {}).items():
        if patch is None:
            evaluation["directions"].pop(d, None)
        else:
            evaluation["directions"].setdefault(d, {}).update(patch)

    if run_id is None:
        run_id = "synthetic-fixture-run-" + digest({
            "seed": seed, "parameters": parameters, "outcome": outcome, "origin": origin,
            "model": model, "directions": sorted(directions), "backend": backend,
            "data_distribution": data_distribution, "budget": budget,
            "execution": execution, "dir_overrides": dir_overrides or {},
        })[:16]

    source = {"run_id": run_id, "plan_digest": digest({"synthetic_fixture_plan": run_id})}
    if source_overrides:
        source.update(source_overrides)

    rec = {
        "schema_version": "structured-experience-v1",
        "origin": origin,
        "provenance": provenance,
        "method": method,
        "template_id": template_id,
        "model": model,
        "directions": directions,
        "backend": backend,
        "data_distribution": data_distribution,
        "budget": budget,
        "seed": seed,
        "parameters": parameters,
        "execution": execution,
        "evaluation": evaluation,
        "outcome": outcome,
        "source": source,
    }
    if adoption is not None:
        rec["adoption"] = adoption
    if notes is not None:
        rec["notes"] = notes
    if extra:
        rec.update(extra)
    return rec


class _T06BContractTestCase(unittest.TestCase):
    def assert_never_authorizes(self, body):
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIs(body["training_admission_granted"], False)
        self.assertIs(body["requires_user_confirmation"], True)
        self.assertIs(body["requires_fresh_preflight"], True)


class R45AdvisorScenarioTests(_T06BContractTestCase):

    def test_no_match_fails_closed_to_existing_preset_and_unknown(self):
        c = base_conditions()
        base_overrides = {"rank": 12, "max_steps": 45}
        recs = [
            make_record(seed=1, model={"model_id": "SYNTHETIC-FIXTURE-STUDENT", "version": "other-rev"}),
            make_record(seed=2, backend={"route": "trl-peft-cuda-fp16-v1", "dtype": "float16"}),
            make_record(seed=3, data_distribution={
                "dataset_id": "synthetic-fixture-fit", "version": "other-snap", "role": "FIT",
                "direction_counts": {"zh-my": 50, "my-zh": 50}, "unique_rows": 100}),
            make_record(seed=4, budget={"max_steps": 120, "token_budget": 8000, "token_tolerance": 50, "update_tolerance": 0}),
            make_record(seed=5, directions=["zh-my"], data_distribution={
                "dataset_id": "synthetic-fixture-fit", "version": "fixture-snap-v1", "role": "FIT",
                "direction_counts": {"zh-my": 40}, "unique_rows": 40}),
        ]
        snap = copy.deepcopy(recs)
        report = advise_parameters(c, base_overrides=base_overrides, structured_records=recs,
                                   allow_synthetic_fixtures=True)
        self.assertEqual(recs, snap, "advisor must not mutate input records")
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["suggestions"], [])
        self.assertEqual(report["matched_local_positive_count"], 0)
        self.assertEqual(report["filter_summary"]["matched_count"], 0)
        self.assertEqual(report["filter_summary"]["excluded_count"], 5)
        all_excl_codes = {code for x in report["filter_summary"]["excluded"] for code in x["reasons"]}
        for expected in ("MODEL_MISMATCH", "BACKEND_MISMATCH", "DATA_DISTRIBUTION_MISMATCH",
                         "BUDGET_MISMATCH", "DIRECTIONS_MISMATCH"):
            self.assertIn(expected, all_excl_codes)
        for p in ("rank", "learning_rate", "max_steps"):
            row = report["parameter_assessments"][p]
            self.assertEqual(row["state"], "UNKNOWN")
            self.assertIsNone(row["suggested_value"])
            self.assertEqual(row["value"], row["current_value"])
        self.assertEqual(report["parameter_assessments"]["rank"]["current_value"], 12)
        self.assertEqual(report["parameter_assessments"]["max_steps"]["current_value"], 45)
        self.assertEqual(report["preset_overrides"], base_overrides)
        self.assertEqual(report["effective_overrides"], base_overrides)
        self.assertIs(report["keep_preset"], True)
        self.assertEqual(report["uncertainty"]["level"], "UNKNOWN")
        self.assertIn("PRESET_RETAINED_UNKNOWN", report["reason_codes"])
        self.assert_never_authorizes(report)

    def test_external_only_never_produces_numeric_suggestion(self):
        c = base_conditions()
        ext_pos = make_record(seed=21, origin="EXTERNAL", provenance=PROVENANCE_EXTERNAL_IMPORT,
                              parameters={"rank": 32, "learning_rate": 0.0009, "max_steps": 150})
        ext_neg = make_record(seed=22, origin="EXTERNAL", provenance=PROVENANCE_EXTERNAL_IMPORT,
                              outcome="NEGATIVE", parameters={"rank": 64, "learning_rate": 0.001, "max_steps": 300})
        report = advise_parameters(c, structured_records=[ext_pos, ext_neg], allow_synthetic_fixtures=True)
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["suggestions"], [])
        self.assertEqual(report["sources"], [])
        self.assertIn("EXTERNAL_EVIDENCE_ONLY", report["reason_codes"])
        self.assertIn("NO_COMPARABLE_LOCAL_POSITIVE", report["reason_codes"])
        self.assertEqual(report["filter_summary"]["matched_external_count"], 2)
        self.assertGreaterEqual(len(report["risk_notes"]), 1)
        ext_notes = [n for n in report["risk_notes"] if n.get("origin") == "EXTERNAL"]
        self.assertTrue(ext_notes)
        self.assertTrue(all(n["numeric_suggestion_allowed"] is False for n in ext_notes))
        for p in ("rank", "learning_rate", "max_steps"):
            self.assertEqual(report["parameter_assessments"][p]["value"],
                             report["parameter_assessments"][p]["current_value"])
        self.assert_never_authorizes(report)

        # Provenance spoofing (external record claiming LOCAL_RUN) is rejected.
        spoof = make_record(origin="EXTERNAL", provenance=PROVENANCE_LOCAL_RUN)
        with self.assertRaises(ValueError):
            validate_structured_experience(spoof)

        # Even caller historical_records with external positive text never give numbers.
        p02 = resolve_experience("mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d1:P02")
        self.assertEqual(p02.outcome, "SCOPED_SUCCESS")
        self.assertEqual(p02.origin, "EXTERNAL")
        report2 = advise_parameters(c, structured_records=[], historical_records=[p02])
        self.assertEqual(report2["suggestions"], [])
        self.assertEqual(report2["state"], "UNKNOWN")
        self.assertTrue(any(n["experience_id"] == p02.identity for n in report2["risk_notes"]))

    def test_same_condition_different_seed_conflict(self):
        c = base_conditions()
        # Variant A: same conditions and parameters, different seeds, conflicting outcomes.
        for neg_outcome in ("NEGATIVE", "FAILURE"):
            for same_params in (True, False):
                p1 = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
                p2 = dict(p1) if same_params else {"rank": 16, "learning_rate": 0.0003, "max_steps": 80}
                pos = make_record(seed=11, outcome="POSITIVE", parameters=p1)
                neg = make_record(seed=22, outcome=neg_outcome, parameters=p2)
                report = advise_parameters(c, structured_records=[pos, neg], allow_synthetic_fixtures=True)
                self.assertEqual(report["state"], "UNKNOWN", (neg_outcome, same_params))
                self.assertEqual(report["suggestions"], [])
                self.assertIn("SAME_CONDITION_DIFFERENT_SEED_CONFLICT", report["reason_codes"])
                self.assertIn("SAME_CONDITION_DIFFERENT_SEED_CONFLICT", report["uncertainty"]["reasons"])
                neg_digests = [x["record_digest"] for x in report["counterexamples"]
                               if x.get("evidence_kind") == "STRUCTURED"]
                self.assertIn(validate_structured_experience(neg).record_digest, neg_digests)
                self.assertIs(report["keep_preset"], True)
                self.assert_never_authorizes(report)

        # Variant B: both positive on different seeds but different parameter values.
        r1 = make_record(seed=11, parameters={"learning_rate": 0.0002})
        r2 = make_record(seed=22, parameters={"learning_rate": 0.0005})
        report = advise_parameters(c, structured_records=[r1, r2], allow_synthetic_fixtures=True)
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["suggestions"], [])
        lr = report["parameter_assessments"]["learning_rate"]
        self.assertEqual(lr["state"], "UNKNOWN")
        self.assertIsNone(lr["suggested_value"])
        self.assertEqual(lr["value"], 0.0001)  # preset default kept
        self.assertIn("SEED_PARAMETER_DISAGREEMENT", lr["reason_codes"])
        values_seen = {x.get("observed_parameter_value") for x in lr["counterexamples"]
                       if x.get("counterexample_reason") == "DISAGREES_WITH_OTHER_RECORDS"}
        self.assertEqual(values_seen, {0.0002, 0.0005})
        self.assertIs(report["keep_preset"], True)

    def test_failures_only_keeps_preset_and_never_suggests_failed_parameters(self):
        c = base_conditions()
        failed_params = [
            {"rank": 32, "learning_rate": 0.0005, "max_steps": 150},
            {"rank": 48, "learning_rate": 0.0007, "max_steps": 180},
            {"rank": 64, "learning_rate": 0.0009, "max_steps": 220},
        ]
        recs = [
            make_record(seed=31, outcome="NEGATIVE", parameters=failed_params[0], notes="synthetic quality regression fixture"),
            make_record(seed=32, outcome="FAILURE", parameters=failed_params[1], notes="synthetic NaN gradient fixture"),
            make_record(seed=33, outcome="BLOCKED", parameters=failed_params[2], notes="synthetic blocked fixture"),
        ]
        report = advise_parameters(c, base_overrides={"learning_rate": 0.00015},
                                   structured_records=recs, allow_synthetic_fixtures=True)
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["suggestions"], [])
        self.assertIn("FAILURES_ONLY", report["reason_codes"])
        self.assertEqual(report["filter_summary"]["matched_local_nonpositive_count"], 3)
        self.assertEqual(report["parameter_assessments"]["learning_rate"]["current_value"], 0.00015)
        self.assertEqual(report["parameter_assessments"]["learning_rate"]["value"], 0.00015)
        structured_ce = [x for x in report["counterexamples"] if x.get("evidence_kind") == "STRUCTURED"]
        self.assertEqual(len(structured_ce), 3)
        expected_digests = {validate_structured_experience(r).record_digest for r in recs}
        self.assertEqual({x["record_digest"] for x in structured_ce}, expected_digests)
        self.assertTrue(all(x["numeric_suggestion_allowed"] is False for x in report["counterexamples"]))
        # Failed numeric values are visible only inside counterexample context, never as suggestions.
        self.assertFalse(any(s.get("value") in {0.0005, 0.0007, 0.0009} for s in report["suggestions"]))
        self.assert_never_authorizes(report)

    def test_comparable_local_positive_fixture_suggestions_are_traceable_and_labeled(self):
        c = base_conditions()
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        recs = [make_record(seed=s, parameters=good) for s in (101, 102, 103)]
        # Non-matching positive record with tempting lr must be filtered out before explanation.
        other = make_record(seed=999, parameters={"learning_rate": 0.0009},
                            model={"model_id": "SYNTHETIC-FIXTURE-STUDENT", "version": "fixture-rev-2"})
        report = advise_parameters(c, structured_records=recs + [other],
                                   allow_synthetic_fixtures=True)
        self.assertEqual(report["state"], "SUGGESTED")
        self.assertEqual(len(report["suggestions"]), 3)
        self.assertEqual({s["field"] for s in report["suggestions"]}, {"rank", "learning_rate", "max_steps"})
        by_field = {s["field"]: s for s in report["suggestions"]}
        for field, expected in (("rank", 16), ("learning_rate", 0.0002), ("max_steps", 80)):
            s = by_field[field]
            self.assertEqual(s["value"], expected)
            self.assertEqual(s["parameter"], field)
            self.assertEqual(s["sample_count"], 3)
            self.assertEqual(s["seed_count"], 3)
            self.assertEqual(s["source"]["origin"], "LOCAL")
            self.assertEqual(s["source"]["evidence_role"], "NUMERIC_SUPPORT")
            self.assertIs(s["source"]["synthetic_fixture"], True)
            self.assertEqual(len(s["sources"]), 3)
            expected_runs = {validate_structured_experience(r).to_dict()["source"]["run_id"] for r in recs}
            self.assertEqual({x["run_id"] for x in s["sources"]}, expected_runs)
            self.assertTrue(all(x["origin"] == "LOCAL" and x["record_digest"] for x in s["sources"]))
            self.assertTrue(len(s["counterexamples"]) >= 1)
            self.assertTrue(all(x["numeric_suggestion_allowed"] is False for x in s["counterexamples"]))
            self.assertIn(s["uncertainty"]["level"], ("LOW", "MEDIUM", "HIGH"))
            self.assertTrue(s["uncertainty"]["reasons"])
            self.assertTrue(any("SYNTHETIC" in r for r in s["uncertainty"]["reasons"]))
            self.assertEqual(set(s["direction_evidence"]), {"zh-my", "my-zh"})
            for d in ("zh-my", "my-zh"):
                de = s["direction_evidence"][d]
                self.assertEqual(de["semantic_statuses"], ["REVIEWED"])
                self.assertEqual(de["corpus_chrfpp_delta"]["min"], 1.5)
            self.assertIsInstance(s["explanation"], str) and self.assertTrue(s["explanation"])
            self.assertEqual(s["overrides"], {field: expected})
            self.assertIs(s["editable"], True)
            self.assertIs(s["runnable"], False)
            self.assertIs(s["training_authorized"], False)

        self.assertIs(report["synthetic_fixture_evidence"], True)
        self.assertIs(report["real_evidence_backed"], False)
        self.assertIn("SYNTHETIC UNIT FIXTURE", report["recommendation_notice"])
        # Suggestions are not auto-applied: effective/preset overrides stay unchanged.
        self.assertEqual(report["effective_overrides"], {})
        self.assertEqual(report["preset_overrides"], {})
        self.assert_never_authorizes(report)

        # Genuine LOCAL_RUN records require trusted receipt cross-verification by default.
        local_recs = [make_record(seed=s, parameters=good, provenance=PROVENANCE_LOCAL_RUN,
                                  run_id=f"local-run-{s}") for s in (201, 202)]
        raw_only = advise_parameters(c, structured_records=local_recs)
        self.assertEqual(raw_only["state"], "UNKNOWN")
        self.assertEqual(raw_only["suggestions"], [])
        self.assertIn("UNVERIFIED_LOCAL_SOURCE_EXCLUDED", raw_only["reason_codes"])
        self.assert_never_authorizes(raw_only)

        trusted = [build_trusted_receipt(r) for r in local_recs]
        real_report = advise_parameters(c, structured_records=local_recs, trusted_receipts=trusted)
        self.assertEqual(real_report["state"], "SUGGESTED")
        self.assertIs(real_report["synthetic_fixture_evidence"], False)
        self.assertIs(real_report["real_evidence_backed"], True)
        self.assertTrue(all(s["source"]["verified_local_receipt_count"] == 2 for s in real_report["suggestions"]))
        self.assert_never_authorizes(real_report)


class R45AdvisorHistoricalAndDF13Tests(_T06BContractTestCase):
    def test_real_historical_library_text_never_yields_numeric_suggestions(self):
        # Built-in library has local SCOPED_SUCCESS lora_sft smoke text and local DF13 NEGATIVE text.
        local_text_success = LIBRARY["ca78b36f5e792fb482c36000658ecbb39f1e874efc9bd562387208773189f1ee"]
        self.assertEqual(local_text_success.origin, "LOCAL")
        self.assertEqual(local_text_success.outcome, "SCOPED_SUCCESS")
        self.assertIn("lora_sft", local_text_success.methods)

        c = base_conditions()
        report = advise_parameters(c)  # default structured_records=None, real historical LIBRARY only
        self.assertEqual(report["suggestions"], [])
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["sources"], [])
        self.assertIs(report["synthetic_fixture_evidence"], False)
        self.assert_never_authorizes(report)
        ids_in_risk = {n.get("experience_id") for n in report["risk_notes"]}
        self.assertIn(local_text_success.identity, ids_in_risk)
        self.assertIn(DF13_EXPERIENCE_ID, ids_in_risk)
        self.assertTrue(all(n["numeric_suggestion_allowed"] is False for n in report["risk_notes"]))

        # Text Experience objects passed as structured_records are rejected, never mined for numbers.
        with self.assertRaises(ValueError):
            advise_parameters(c, structured_records=[local_text_success], allow_synthetic_fixtures=True)
        with self.assertRaises(ValueError):
            advise_parameters(c, structured_records=[local_text_success.public()],
                              allow_synthetic_fixtures=True)

    def test_actual_df13_negative_evidence_never_becomes_positive_suggestion(self):
        df13 = resolve_experience(DF13_CANONICAL_WITNESS)
        self.assertEqual(df13.identity, DF13_EXPERIENCE_ID)
        self.assertEqual(df13.origin, "LOCAL")
        self.assertEqual(df13.outcome, "NEGATIVE")

        # Actual DF13 documented tuple: Qwen3-1.7B rev 70d244..., zh-my/my-zh, CUDA FP32 route,
        # 72 FIT rows, 60 steps, lr 1e-4, rank 8. Query matches it; historical text must only warn.
        c = base_conditions(
            model={"model_id": "Qwen3-1.7B", "version": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
            data_distribution={"dataset_id": "df13-fit-candidate", "version": "72-fit-rows", "role": "FIT",
                               "direction_counts": {"zh-my": 36, "my-zh": 36}, "unique_rows": 72},
            budget={"max_steps": 60, "token_tolerance": 123, "update_tolerance": 0},
        )
        report = advise_parameters(c)
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertEqual(report["suggestions"], [])
        self.assertTrue(all(s["field"] != "max_steps" or s["value"] != 60 for s in report["suggestions"]))
        df13_risk = [n for n in report["risk_notes"] if n.get("experience_id") == DF13_EXPERIENCE_ID]
        self.assertEqual(len(df13_risk), 1)
        self.assertIs(df13_risk[0]["is_df13_negative"], True)
        self.assertIs(df13_risk[0]["numeric_suggestion_allowed"], False)
        self.assertEqual(df13_risk[0]["origin"], "LOCAL")
        self.assertIn("DF13", df13_risk[0]["lesson"] + df13_risk[0]["condition"])
        self.assertTrue(any(x.get("experience_id") == DF13_EXPERIENCE_ID for x in report["counterexamples"]))

        # Structured fixture built from documented DF13 metrics (negative), explicitly labeled fixture:
        df13_dirs = {
            "my-zh": {"n": 12, "complete": 12, "missing_reference_count": 0,
                      "delta_corpus_chrfpp": -3.203939, "delta_sentence_chrfpp": -2.9,
                      "candidate_semantic_status": "REVIEWED", "severe_count_delta": 0,
                      "length_cap_increased": False},
            "zh-my": {"n": 12, "complete": 9, "missing_reference_count": 0,
                      "delta_corpus_chrfpp": 0.083587, "delta_sentence_chrfpp": 0.4,
                      "candidate_semantic_status": "REVIEWED", "severe_count_delta": 0,
                      "length_cap_increased": False},
        }
        # Note: direction fixture keys here are dict patches; use a custom eval block directly.
        base_rec = make_record(seed=42, origin="LOCAL", provenance=PROVENANCE_SYNTHETIC_FIXTURE,
                               outcome="NEGATIVE", parameters={"rank": 8, "learning_rate": 0.0001, "max_steps": 60})
        df13_rec = copy.deepcopy(base_rec)
        df13_rec["model"] = copy.deepcopy(c["model"])
        df13_rec["data_distribution"] = copy.deepcopy(c["data_distribution"])
        df13_rec["budget"] = copy.deepcopy(c["budget"])
        df13_rec["adoption"] = "NOT_DETERMINED"
        df13_rec["evaluation"]["directions"] = copy.deepcopy(df13_dirs)
        df13_rec["evaluation"]["budget_matched"] = True
        df13_rec["evaluation"]["comparable"] = True

        assessed = positive_quality_assessment(df13_rec)
        self.assertIs(assessed["positive"], False)
        self.assertIn("CORPUS_CHRFPP_NOT_IMPROVED@my-zh", assessed["reasons"])

        r_neg = advise_parameters(c, structured_records=[df13_rec], allow_synthetic_fixtures=True)
        self.assertEqual(r_neg["suggestions"], [])
        self.assertEqual(r_neg["state"], "UNKNOWN")
        self.assertTrue(any(x.get("record_digest") == validate_structured_experience(df13_rec).record_digest
                            for x in r_neg["counterexamples"]))

        # Even if someone forges outcome="POSITIVE" on DF13's negative my-zh metric, gate fails closed.
        forged = copy.deepcopy(df13_rec)
        forged["outcome"] = "POSITIVE"
        self.assertIs(positive_quality_assessment(forged)["positive"], False)
        r_forged = advise_parameters(c, structured_records=[forged], allow_synthetic_fixtures=True)
        self.assertEqual(r_forged["suggestions"], [])
        self.assertEqual(r_forged["state"], "UNKNOWN")
        self.assert_never_authorizes(r_forged)


class R45AdvisorSchemaAndSafetyTests(_T06BContractTestCase):
    def test_structured_schema_rejects_authority_flags_non_editable_and_bad_roles(self):
        with self.assertRaises(ValueError):
            validate_structured_experience(make_record(extra={"training_authorized": True}))
        with self.assertRaises(ValueError):
            validate_structured_experience(make_record(extra={"runnable": True}))
        for bad_params in ({"alpha": 16}, {"lora_alpha": 32}, {"target_modules": ["q_proj"]},
                          {"dropout": 0.1}, {"max_length": 128}, {"batch_size": 4},
                          {"rank": 0}, {"rank": True}, {"rank": "16"}, {"rank": 65},
                          {"learning_rate": 0}, {"learning_rate": 2.0}, {"learning_rate": True},
                          {"max_steps": 0}, {"max_steps": 1.5}):
            with self.assertRaises(ValueError, msg=str(bad_params)):
                validate_structured_experience(make_record(parameters=bad_params))
        # Independent evaluation or non-FIT training data cannot feed parameter suggestions.
        bad_ev = make_record()
        bad_ev["evaluation"]["role"] = "INDEPENDENT_EVAL"
        with self.assertRaises(ValueError):
            validate_structured_experience(bad_ev)
        bad_dd = make_record()
        bad_dd["data_distribution"]["role"] = "DEV_SELECTION"
        with self.assertRaises(ValueError):
            validate_structured_experience(bad_dd)
        with self.assertRaises(ValueError):
            validate_structured_experience(make_record(source_overrides={"run_id": None}))
        nan_rec = make_record()
        nan_rec["evaluation"]["directions"]["zh-my"]["delta_corpus_chrfpp"] = float("nan")
        with self.assertRaises(ValueError):
            validate_structured_experience(nan_rec)
        with self.assertRaises(ValueError):
            bad_outcome = make_record()
            bad_outcome["outcome"] = "SCOPED_SUCCESS"  # historical text enum != structured outcome
            validate_structured_experience(bad_outcome)


class R45AdvisorQualityGateTests(_T06BContractTestCase):
    def test_self_declared_positive_must_pass_structured_gates(self):
        cases = []
        r = make_record(outcome="POSITIVE", evaluation_overrides={"budget_matched": False})
        cases.append((r, "BUDGET_MISMATCH"))
        r = make_record(outcome="POSITIVE", dir_overrides={"my-zh": {"candidate_semantic_status": "PENDING_REVIEW"}})
        cases.append((r, "SEMANTIC_PENDING_REVIEW@my-zh"))
        r = make_record(outcome="POSITIVE", dir_overrides={"my-zh": {"delta_sentence_chrfpp": None}})
        cases.append((r, "SENTENCE_MEAN_UNKNOWN@my-zh"))
        r = make_record(outcome="POSITIVE", adoption="NOT_DETERMINED")
        cases.append((r, "ADOPTION_NOT_POSITIVE"))
        r = make_record(outcome="POSITIVE", execution_overrides={"reload_ok": False})
        cases.append((r, "RELOAD_NOT_VERIFIED"))
        r = make_record(outcome="POSITIVE", execution_overrides={"actual_updates": 10})
        cases.append((r, "ACTUAL_UPDATES_OUTSIDE_BUDGET_TOLERANCE"))
        for rec, expected_code in cases:
            res = positive_quality_assessment(rec)
            self.assertIs(res["positive"], False)
            self.assertIn(expected_code, res["reasons"], expected_code)

    def test_duplicate_records_and_library_helpers(self):
        c = base_conditions()
        rec = make_record(seed=77)
        d = validate_structured_experience(rec)
        self.assertEqual(d.record_digest, d.identity)
        lib = build_structured_library([rec])
        self.assertEqual(len(lib), 1)
        with self.assertRaises(ValueError):
            build_structured_library([rec, rec])
        filt = filter_structured_experiences([rec], model=c["model"], directions=c["directions"],
                                             backend=c["backend"], data_distribution=c["data_distribution"],
                                             budget=c["budget"], method="lora_sft")
        self.assertEqual(filt["matched_count"], 1)
        m = match_structured_experience(rec, model=c["model"], directions=c["directions"],
                                        backend={**c["backend"], "dtype": "float16"},
                                        data_distribution=c["data_distribution"], budget=c["budget"])
        self.assertIs(m["matched"], False)
        self.assertEqual(m["reasons"], ["BACKEND_MISMATCH"])

    def test_multiple_arms_same_run_flagged_in_uncertainty(self):
        c = base_conditions()
        good = {"learning_rate": 0.0002}
        r1 = make_record(seed=1, parameters=good, run_id="shared-run-1")
        r2 = make_record(seed=2, parameters=good, run_id="shared-run-1")
        rep = advise_parameters(c, structured_records=[r1, r2], allow_synthetic_fixtures=True)
        self.assertEqual(rep["state"], "SUGGESTED")
        s = rep["suggestions"][0]
        self.assertEqual(s["sample_count"], 2)
        self.assertEqual(s["distinct_run_count"], 1)
        self.assertIn("MULTIPLE_RECORDS_SHARE_RUN_ID", s["uncertainty"]["reasons"])


class R45AdvisorApplyTests(_T06BContractTestCase):
    def setUp(self):
        self.conditions = base_conditions()
        self.orig_resolved = resolve_template(
            TID, {"max_steps": 50, "rank": 10},
            model_ref={"model_id": "student-local", "digest": "a" * 64},
            data_refs={"fit": {"version_id": "fit-v1"}},
        )
        self.proposal = self.orig_resolved.to_dict()
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        self.records = [make_record(seed=s, parameters=good, provenance=PROVENANCE_LOCAL_RUN,
                                    run_id=f"apply-trusted-run-{s}") for s in (301, 302, 303)]
        self.trusted_receipts = [build_trusted_receipt(r) for r in self.records]
        self.advice = advise_parameters(self.conditions, proposal=self.proposal,
                                        structured_records=self.records,
                                        trusted_receipts=self.trusted_receipts)
        self.assertEqual(self.advice["state"], "SUGGESTED")

    def test_apply_uses_t01_resolve_template_new_digest_fresh_preflight_and_preserves_bytes(self):
        by_field = {s["field"]: s for s in self.advice["suggestions"]}
        lr_sid = by_field["learning_rate"]["suggestion_id"]
        orig_copy = copy.deepcopy(self.proposal)
        orig_bytes = canonical(self.proposal)

        prior_pf = {"scope": "STUDIO_PLAN_PREFLIGHT", "plan_digest": "0" * 64,
                    "preflight_digest": "1" * 64, "plannable": True, "state": "PLANNABLE",
                    "training_authorized": True}  # hostile fake authority must never be copied
        applied = apply_parameter_suggestion(self.proposal, self.advice, lr_sid, accepted=True,
                                            prior_preflight=prior_pf)

        self.assertIs(applied["applied"], True)
        self.assertIs(applied["accepted_by_user"], True)
        self.assertEqual(self.proposal, orig_copy)
        self.assertEqual(canonical(self.proposal), orig_bytes)
        self.assertIs(applied["original_proposal_preserved"], True)
        self.assertEqual(applied["original_proposal_sha256"], hashlib.sha256(orig_bytes).hexdigest())

        snap = applied["snapshot"]
        self.assertEqual(snap["snapshot_digest"], applied["snapshot_digest"])
        self.assertNotEqual(snap["snapshot_digest"], self.proposal["snapshot_digest"])
        self.assertEqual(applied["previous_snapshot_digest"], self.proposal["snapshot_digest"])
        self.assertEqual(applied["plan"], snap)
        self.assertEqual(snap["parameters"]["learning_rate"], 0.0002)
        self.assertEqual(snap["parameters"]["rank"], 10)       # untouched original override preserved
        self.assertEqual(snap["parameters"]["max_steps"], 50)  # untouched original override preserved

        # Exact T01 resolve_template equivalence (same template/version/model_ref/data_refs).
        expected = resolve_template(
            TID, {"learning_rate": 0.0002, "max_steps": 50, "rank": 10},
            version=snap["source_template_version"],
            model_ref={"model_id": "student-local", "digest": "a" * 64},
            data_refs={"fit": {"version_id": "fit-v1"}},
        ).to_dict()
        self.assertEqual(snap, expected)

        self.assertIs(applied["requires_fresh_preflight"], True)
        self.assertIs(applied["fresh_preflight_required"], True)
        self.assertIs(applied["preflight_required"], True)
        self.assertIs(applied["preflight_performed"], False)
        self.assertIs(applied["prior_preflight_reusable"], False)
        self.assertIs(applied["prior_preflight_invalidated"], True)
        self.assertIs(applied["auto_executed"], False)
        self.assertIs(applied["execution_started"], False)
        self.assertIs(applied["training_started"], False)
        self.assertIs(applied["runnable"], False)
        self.assertIs(applied["training_authorized"], False)
        self.assertIs(applied["training_admission_granted"], False)
        self.assertIs(applied["requires_user_confirmation"], True)
        self.assertIn("expected_snapshot_digest", applied["preflight_request"]["kwargs"])

        # Bytes proposal input: exact bytes never mutated; new snapshot digest differs.
        raw = canonical(self.proposal)
        raw_copy = bytes(raw)
        a_bytes = apply_parameter_suggestion(raw, self.advice, lr_sid, accepted=True)
        self.assertEqual(raw, raw_copy)
        self.assertEqual(a_bytes["original_proposal_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(a_bytes["snapshot"], snap)

        # Apply two selected suggestions in one T01 resolution.
        sids = [by_field["learning_rate"]["suggestion_id"], by_field["rank"]["suggestion_id"]]
        a_multi = apply_parameter_suggestions(self.proposal, self.advice, suggestion_ids=sids, accepted=True)
        self.assertEqual(a_multi["snapshot"]["parameters"]["learning_rate"], 0.0002)
        self.assertEqual(a_multi["snapshot"]["parameters"]["rank"], 16)
        self.assertEqual(a_multi["snapshot"]["parameters"]["max_steps"], 50)
        self.assertNotEqual(a_multi["snapshot"]["snapshot_digest"], self.proposal["snapshot_digest"])

    def test_preflight_must_be_fresh_for_new_plan_and_never_grants_authority(self):
        from xmodel_ext.workflow.service import evaluate_plan_preflight, evaluate_preflight_freshness

        lr_sid = next(s for s in self.advice["suggestions"] if s["field"] == "learning_rate")["suggestion_id"]
        applied = apply_parameter_suggestion(self.proposal, self.advice, lr_sid, accepted=True)
        env = {"cuda": None, "available_ram_bytes": 64 * 1024**3, "free_disk_bytes": 100 * 1024**3}

        # Old preflight observation for the original plan (CPU observation only, no training).
        old_pf = evaluate_plan_preflight(plan=self.proposal, environment=env)
        self.assertIs(old_pf["training_authorized"], False)
        self.assertIs(old_pf["gpu_allocated"], False)

        # Fresh preflight via kwargs.plan_preflight using returned preflight_request.kwargs.
        new_pf = evaluate_plan_preflight(**applied["preflight_request"]["kwargs"], environment=env)
        self.assertEqual(new_pf["snapshot_digest"], applied["snapshot_digest"])
        self.assertIs(new_pf["training_authorized"], False)
        self.assertIs(new_pf["runnable"], False)
        self.assertIs(new_pf["gpu_allocated"], False)

        old_check = verify_applied_preflight(applied, old_pf)
        self.assertIs(old_check["bound_to_new_plan"], False)
        self.assertIs(old_check["fresh_preflight_for_new_plan"], False)
        self.assertIs(old_check["training_authorized"], False)

        new_check = verify_applied_preflight(applied, new_pf)
        self.assertIs(new_check["bound_to_new_plan"], True)
        self.assertIs(new_check["training_authorized"], False)
        self.assertIs(new_check["still_requires_user_run_confirmation"], True)

        # Also studio_plan_preflight style kwargs (template_id + overrides) reproduce snapshot digest.
        sk = dict(applied["preflight_request"]["studio_kwargs"])
        studio_pf = evaluate_plan_preflight(environment=env, **sk)
        self.assertEqual(studio_pf["snapshot_digest"], applied["snapshot_digest"])
        self.assertIs(verify_applied_preflight(applied, studio_pf)["bound_to_new_plan"], True)

        # T02B freshness checker rejects reusing the old preflight for the new plan.
        fresh = evaluate_preflight_freshness(old_pf, plan=applied["plan"], environment=env)
        self.assertIs(fresh["valid"], False)
        self.assertIs(fresh["fresh_preflight_required"], True)
        self.assertIn("PLAN_DIGEST_CHANGED", fresh["reasons"])

    def test_apply_rejects_privilege_escalation_tampering_stale_binding_and_noop(self):
        lr = next(s for s in self.advice["suggestions"] if s["field"] == "learning_rate")
        sid = lr["suggestion_id"]

        for bad_accept in (False, None, 1, "true"):
            with self.assertRaises(ValueError):
                apply_parameter_suggestion(self.proposal, self.advice, sid, accepted=bad_accept)

        # No explicit selection -> never auto-apply all suggestions.
        with self.assertRaises(ValueError):
            apply_parameter_suggestions(self.proposal, self.advice, accepted=True)
        with self.assertRaises(ValueError):
            apply_parameter_suggestions(self.proposal, self.advice, suggestion_ids=[], accepted=True)

        # Tampered advice body without digest update.
        tampered = copy.deepcopy(self.advice)
        tampered["suggestions"][0]["value"] = 0.5
        with self.assertRaises(ValueError):
            apply_parameter_suggestion(self.proposal, tampered, sid, accepted=True)

        # Even with recomputed advice_digest, non-editable fields or altered suggestion value fail.
        crafted = copy.deepcopy(self.advice)
        crafted["suggestions"].append({
            "suggestion_id": "s-alpha", "field": "alpha", "parameter": "alpha", "value": 32,
            "overrides": {"alpha": 32}, "state": "SUGGESTED", "sample_count": 5,
        })
        crafted["advice_digest"] = digest({k: v for k, v in crafted.items() if k != "advice_digest"})
        with self.assertRaises(ValueError):
            apply_parameter_suggestions(self.proposal, crafted, suggestions=[crafted["suggestions"][-1]],
                                        accepted=True)
        with self.assertRaises(ValueError):
            apply_parameter_suggestion(self.proposal, self.advice, dict(lr, value=0.9), accepted=True)

        # Extra overrides with read-only or authority keys are rejected by T01 resolve_template.
        for bad_extra in ({"alpha": 32}, {"lora_alpha": 32}, {"training_authorized": True},
                          {"runnable": True}, {"rank": 9999}):
            with self.assertRaises(ValueError):
                apply_parameter_suggestion(self.proposal, self.advice, sid, accepted=True,
                                           extra_overrides=bad_extra)

        # Stale proposal binding: proposal edited after advice generation is refused.
        edited_proposal = resolve_template(TID, {"max_steps": 50, "rank": 24}).to_dict()
        with self.assertRaises(ValueError):
            apply_parameter_suggestion(edited_proposal, self.advice, sid, accepted=True)
        other_proposal = plan_goal("translation", ["domain_quality"], available_bytes=10**9)
        self.assertIs(other_proposal["runnable"], False)
        with self.assertRaises(ValueError):
            apply_parameter_suggestion(other_proposal, self.advice, sid, accepted=True)

        # No-op / already-equal values are not emitted as suggestions (cannot fabricate digest change).
        same = {"learning_rate": 0.0003}
        already = resolve_template(TID, same).to_dict()
        adv_same = advise_parameters(self.conditions, proposal=already,
                                     structured_records=[make_record(seed=s, parameters=same) for s in (1, 2)],
                                     allow_synthetic_fixtures=True)
        self.assertEqual(adv_same["suggestions"], [])
        self.assertEqual(adv_same["parameter_assessments"]["learning_rate"]["state"], "SUGGESTED")
        self.assertEqual(adv_same["parameter_assessments"]["learning_rate"]["suggested_value"], 0.0003)
        self.assertIs(adv_same["parameter_assessments"]["learning_rate"]["changes_current"], False)

        # Applying a forged advice claiming LOCAL_RUN with unverified sources fails even if digest recomputed.
        forged_local_adv = copy.deepcopy(self.advice)
        for s in forged_local_adv["suggestions"]:
            s["source"]["synthetic_fixture"] = False
            s["sources"] = [dict(x, verified_source=False, verified_receipt_digest=None) for x in s["sources"]]
        forged_local_adv["advice_digest"] = digest(
            {k: v for k, v in forged_local_adv.items() if k != "advice_digest"})
        with self.assertRaises(ValueError):
            apply_parameter_suggestions(self.proposal, forged_local_adv, suggestion_ids=[sid], accepted=True)


class R45AdvisorDeterminismAndSpecTests(_T06BContractTestCase):
    def test_deterministic_and_json_serializable(self):
        c = base_conditions()
        recs = [make_record(seed=s, parameters={"learning_rate": 0.0002, "rank": 16}) for s in (5, 3, 8)]
        hist = list(LIBRARY.values())
        r1 = advise_parameters(c, structured_records=recs, historical_records=hist,
                               allow_synthetic_fixtures=True)
        r2 = advise_parameters(dict(reversed(list(c.items()))),
                               structured_records=list(reversed(recs)),
                               historical_records=list(reversed(hist)),
                               allow_synthetic_fixtures=True)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["advice_digest"], r2["advice_digest"])
        json.dumps(r1, allow_nan=False)

    def test_goal_advisor_and_template_contracts_untouched(self):
        p = plan_goal("translation", ["domain_quality"], available_bytes=10**9)
        p_before = canonical(p)
        report = advise_parameters(base_conditions(), proposal=p)
        self.assertEqual(canonical(p), p_before)
        self.assertEqual(report["proposal_digest"], p["proposal_id"])
        self.assertEqual(report["state"], "UNKNOWN")
        self.assertIs(report["runnable"], False)
        # advise_goal signature/behavior still intact.
        i = {"scope": "HEADER_METADATA_ONLY", "state": "COMPLETE_METADATA",
             "structure": {"model_type": "qwen3"}, "quantized_or_non_float": False, "issues": [],
             "lora_target_candidates": ["q_proj"], "estimated_weight_bytes": {"fp32": 1000}}
        i["inspection_digest"] = digest(i)
        g = advise_goal("translation", ["deployment_size"], inspection=i,
                        backend={"scope": "BACKEND_METADATA_ONLY", "cpu_engine": "x86"}, target_bytes=100)
        self.assertIs(g["runnable"], False)
        self.assertEqual(describe_template(TID)["editable_parameters"], ["rank", "learning_rate", "max_steps"])

    def test_describe_parameter_advisor_and_structured_spec_for_t05b(self):
        spec = describe_parameter_advisor()
        self.assertEqual(spec["template_id"], TID)
        self.assertEqual(spec["editable_parameters"], ["rank", "learning_rate", "max_steps"])
        self.assertEqual(set(spec["input_conditions"]),
                         {"model", "directions", "backend", "data_distribution", "budget"})
        self.assertIn("resolve_template", spec["apply_contract"]["resolver"])
        self.assertIs(spec["apply_contract"]["requires_fresh_preflight"], True)
        self.assertIs(spec["runnable"], False)
        self.assertIs(spec["training_authorized"], False)

        es = structured_experience_spec()
        self.assertIn(PROVENANCE_SYNTHETIC_FIXTURE, es["provenance_values"])
        self.assertEqual(set(STRUCTURED_OUTCOMES), set(es["outcomes"]))
        self.assertIn("positive_gate", es)


class R45AdvisorAuthenticityReviewTests(_T06BContractTestCase):
    def test_unverified_raw_local_run_dicts_are_risk_only_unknown(self):
        c = base_conditions()
        raw = [make_record(seed=s, provenance=PROVENANCE_LOCAL_RUN, run_id=f"unverified-run-{s}")
               for s in (11, 12)]
        ids = [validate_structured_experience(r).record_digest for r in raw]
        rep = advise_parameters(c, structured_records=raw)  # no trusted_receipts supplied
        self.assertEqual(rep["state"], "UNKNOWN")
        self.assertEqual(rep["suggestions"], [])
        self.assertEqual(rep["sources"], [])
        self.assertEqual(rep["sample_count"], 0)
        self.assertEqual(rep["matched_local_positive_count"], 0)
        self.assertIn("UNVERIFIED_LOCAL_SOURCE_EXCLUDED", rep["reason_codes"])
        self.assertIs(rep["keep_preset"], True)
        self.assertEqual(rep["filter_summary"]["unverified_excluded_count"], 2)
        unverified_notes = [n for n in rep["risk_notes"]
                            if n.get("source_kind") == "UNVERIFIED_STRUCTURED_RECORD"]
        self.assertEqual({n["record_digest"] for n in unverified_notes}, set(ids))
        self.assertTrue(all(n["numeric_suggestion_allowed"] is False for n in unverified_notes))
        # Unverified records are not treated as verified failures in counterexamples either.
        struct_ce = [x for x in rep["counterexamples"] if x.get("evidence_kind") == "STRUCTURED"]
        self.assertFalse({x["record_digest"] for x in struct_ce} & set(ids))
        self.assert_never_authorizes(rep)

        # Unverified forged negative LOCAL_RUN cannot block genuine verified local positives.
        good = {"rank": 16, "learning_rate": 0.0002, "max_steps": 80}
        verified_pos = [make_record(seed=s, parameters=good, provenance=PROVENANCE_LOCAL_RUN,
                                    run_id=f"real-run-{s}") for s in (21, 22)]
        trs = [build_trusted_receipt(r) for r in verified_pos]
        forged_neg = make_record(seed=999, outcome="FAILURE", parameters=good,
                                 provenance=PROVENANCE_LOCAL_RUN, run_id="real-run-21")  # reuses run_id unverified
        rep2 = advise_parameters(c, structured_records=verified_pos + [forged_neg],
                                 trusted_receipts=trs)
        self.assertEqual(rep2["state"], "SUGGESTED")
        self.assertIs(rep2["real_evidence_backed"], True)
        self.assertEqual(rep2["filter_summary"]["unverified_excluded_count"], 1)
        self.assertTrue(all(forged_neg_digest not in {x.get("record_digest") for x in s["sources"]}
                            for s in rep2["suggestions"] for forged_neg_digest in
                            [validate_structured_experience(forged_neg).record_digest]))

    def test_forged_sources_against_trusted_receipts_fail_closed(self):
        c = base_conditions()
        real = make_record(seed=42, provenance=PROVENANCE_LOCAL_RUN, run_id="trusted-run-42",
                           parameters={"rank": 16, "learning_rate": 0.0002, "max_steps": 80})
        tr = build_trusted_receipt(real)
        self.assertEqual(verify_structured_source(real, trusted_receipts=[tr])["verified"], True)
        self.assertEqual(verify_structured_source(real, trusted_receipts={tr["run_id"]: tr})["verified"], True)

        # Also binds underlying source.receipt_digest when declared on the record (no self-hash cycle).
        native_rcpt_sha = "a" * 64
        real_with_digest = make_record(
            seed=43, provenance=PROVENANCE_LOCAL_RUN, run_id="trusted-run-43",
            parameters={"learning_rate": 0.0002},
            source_overrides={"receipt_digest": native_rcpt_sha})
        tr43 = build_trusted_receipt(real_with_digest, training_receipt_digest=native_rcpt_sha)
        self.assertEqual(verify_structured_source(real_with_digest, trusted_receipts=[tr43])["verified"], True)
        self.assertEqual(
            verify_structured_source(real_with_digest, trusted_receipts={tr43["run_id"]: tr43})["verified"], True)
        # Without the matching training_receipt_digest binding it fails closed.
        self.assertEqual(verify_structured_source(real_with_digest, trusted_receipts=[tr])["verified"], False)

        # 1) Forged parameter values reusing a real trusted run_id -> RECEIPT_RECORD_MISMATCH.
        forged = copy.deepcopy(real)
        forged["parameters"]["learning_rate"] = 0.0009
        v1 = verify_structured_source(forged, trusted_receipts=[tr])
        self.assertIs(v1["verified"], False)
        self.assertIn("RECEIPT_RECORD_MISMATCH", v1["reasons"])
        r1 = advise_parameters(c, structured_records=[forged], trusted_receipts=[tr])
        self.assertEqual(r1["state"], "UNKNOWN")
        self.assertEqual(r1["suggestions"], [])

        # 2) Record claims wrong receipt_digest -> SOURCE_RECEIPT_DIGEST_MISMATCH.
        wrong_ref = make_record(seed=42, provenance=PROVENANCE_LOCAL_RUN, run_id="trusted-run-42",
                                source_overrides={"receipt_digest": "f" * 64},
                                parameters=real["parameters"])
        v2 = verify_structured_source(wrong_ref, trusted_receipts=[tr])
        self.assertIs(v2["verified"], False)
        self.assertIn("SOURCE_RECEIPT_DIGEST_MISMATCH", v2["reasons"])

        # 3) Tampered trusted receipt body with stale receipt_digest seal -> rejected/ignored.
        bad_tr = copy.deepcopy(tr)
        bad_tr["record"]["parameters"]["learning_rate"] = 0.0009
        v3 = verify_structured_source(real, trusted_receipts=[bad_tr])
        self.assertIs(v3["verified"], False)
        r3 = advise_parameters(c, structured_records=[real], trusted_receipts=[bad_tr])
        self.assertEqual(r3["suggestions"], [])
        self.assertEqual(r3["state"], "UNKNOWN")

        # 4) Ambiguous trusted receipts sharing run_id but sealing different records.
        other = make_record(seed=99, provenance=PROVENANCE_LOCAL_RUN, run_id="trusted-run-42",
                            parameters={"rank": 32, "learning_rate": 0.0002, "max_steps": 80})
        # other has run_id trusted-run-42 in source -> seal it explicitly with that run_id.
        tr_other = build_trusted_receipt(other, run_id="trusted-run-42")
        self.assertEqual(tr_other["run_id"], tr["run_id"])
        v4 = verify_structured_source(real, trusted_receipts=[tr, tr_other])
        self.assertIs(v4["verified"], False)
        self.assertIn("AMBIGUOUS_TRUSTED_RECEIPT", v4["reasons"])

        # 5) Missing run_id on LOCAL_RUN fails verification (never counted as a verified run).
        no_run = make_record(seed=5, provenance=PROVENANCE_LOCAL_RUN,
                             source_overrides={"run_id": None, "receipt_digest": "e" * 64})
        v5 = verify_structured_source(no_run, trusted_receipts=[tr])
        self.assertIs(v5["verified"], False)
        self.assertIn("SOURCE_RUN_ID_MISSING", v5["reasons"])

        # 6) Synthetic fixture provenance is not accepted as verified LOCAL_RUN.
        syn = make_record(seed=5, provenance=PROVENANCE_SYNTHETIC_FIXTURE, run_id="trusted-run-42")
        self.assertIs(verify_structured_source(syn, trusted_receipts=[tr])["verified"], False)

    def test_explicit_retention_and_disputed_required_for_positive(self):
        c = base_conditions()
        ok = make_record(seed=7, outcome="POSITIVE")
        self.assertIs(positive_quality_assessment(ok)["positive"], True)

        mutants = []
        r = copy.deepcopy(ok)
        del r["evaluation"]["retention_regressed"]
        mutants.append((r, "RETENTION_REGRESSED_UNKNOWN"))
        r = copy.deepcopy(ok)
        r["evaluation"]["retention_regressed"] = None
        mutants.append((r, "RETENTION_REGRESSED_UNKNOWN"))
        r = copy.deepcopy(ok)
        r["evaluation"]["retention_regressed"] = True
        mutants.append((r, "RETENTION_REGRESSED"))
        r = copy.deepcopy(ok)
        del r["evaluation"]["directions"]["my-zh"]["disputed_count_delta"]
        mutants.append((r, "DISPUTED_COUNT_DELTA_UNKNOWN@my-zh"))
        r = copy.deepcopy(ok)
        r["evaluation"]["directions"]["zh-my"]["disputed_count_delta"] = None
        mutants.append((r, "DISPUTED_COUNT_DELTA_UNKNOWN@zh-my"))
        r = copy.deepcopy(ok)
        r["evaluation"]["directions"]["my-zh"]["disputed_count_delta"] = 2
        mutants.append((r, "DISPUTED_INCREASED@my-zh"))

        for rec, code in mutants:
            res = positive_quality_assessment(rec)
            self.assertIs(res["positive"], False, code)
            self.assertIn(code, res["reasons"], code)
            rep = advise_parameters(c, structured_records=[rec], allow_synthetic_fixtures=True)
            self.assertEqual(rep["state"], "UNKNOWN", code)
            self.assertEqual(rep["suggestions"], [], code)

    def test_matched_external_negatives_appended_to_per_suggestion_counterexamples(self):
        c = base_conditions()
        good = {"rank": 16, "learning_rate": 0.0002}
        locals_ = [make_record(seed=s, parameters=good, provenance=PROVENANCE_LOCAL_RUN,
                               run_id=f"loc-pos-{s}") for s in (1, 2)]
        trs = [build_trusted_receipt(r) for r in locals_]
        ext_neg = make_record(seed=9, origin="EXTERNAL", provenance=PROVENANCE_EXTERNAL_IMPORT,
                              outcome="NEGATIVE", parameters={"rank": 32, "learning_rate": 0.0009})
        ext_digest = validate_structured_experience(ext_neg).record_digest

        rep = advise_parameters(c, structured_records=locals_ + [ext_neg], trusted_receipts=trs)
        self.assertEqual(rep["state"], "SUGGESTED")
        self.assertTrue(rep["suggestions"])
        for s in rep["suggestions"]:
            ext_ce = [x for x in s["counterexamples"]
                      if x.get("evidence_kind") == "STRUCTURED_EXTERNAL" and x.get("record_digest") == ext_digest]
            self.assertTrue(ext_ce, "matched external negative must appear in per-suggestion counterexamples")
            self.assertTrue(all(x["numeric_suggestion_allowed"] is False for x in ext_ce))
            self.assertNotIn(ext_digest, {x["record_digest"] for x in s["sources"]})
        for p in rep["editable_parameters"]:
            row = rep["parameter_assessments"][p]
            self.assertTrue(any(x.get("record_digest") == ext_digest for x in row["counterexamples"]))

    def test_missing_run_id_never_counted_as_distinct_run(self):
        c = base_conditions()
        r1 = make_record(seed=1, parameters={"learning_rate": 0.0002},
                         source_overrides={"run_id": None, "receipt_digest": "a" * 64})
        r2 = make_record(seed=2, parameters={"learning_rate": 0.0002},
                         source_overrides={"run_id": None, "receipt_digest": "b" * 64})
        rep = advise_parameters(c, structured_records=[r1, r2], allow_synthetic_fixtures=True)
        self.assertEqual(rep["state"], "SUGGESTED")
        s = rep["suggestions"][0]
        self.assertEqual(s["sample_count"], 2)
        self.assertEqual(s["distinct_run_count"], 0)
        self.assertIn("RUN_ID_MISSING_RUN_INDEPENDENCE_UNKNOWN", s["uncertainty"]["reasons"])
        self.assertTrue(all("run_id" not in src or src["run_id"] is None for src in s["sources"]))

    def test_plain_dict_proposal_id_digest_validated(self):
        p = plan_goal("translation", ["domain_quality"], available_bytes=10**9)
        rep = advise_parameters(base_conditions(), proposal=p)
        self.assertEqual(rep["proposal_digest"], p["proposal_id"])

        for bad in (dict(p, proposal_id="0" * 64), {**p, "domain": "other-domain"}):
            with self.assertRaises(ValueError):
                advise_parameters(base_conditions(), proposal=bad)

        # Also on apply path (with tampered proposal_id on an otherwise bound proposal).
        good = {"learning_rate": 0.0002}
        local_recs = [make_record(seed=s, parameters=good, provenance=PROVENANCE_LOCAL_RUN,
                                  run_id=f"pid-run-{s}") for s in (1, 2)]
        trs = [build_trusted_receipt(r) for r in local_recs]
        snap = resolve_template(TID).to_dict()
        adv = advise_parameters(base_conditions(), proposal=snap,
                                structured_records=local_recs, trusted_receipts=trs)
        sid = adv["suggestions"][0]["suggestion_id"]
        fake_with_pid = {**snap, "proposal_id": "0" * 64}
        with self.assertRaises(ValueError):
            apply_parameter_suggestion(fake_with_pid, adv, sid, accepted=True)


if __name__ == "__main__":
    unittest.main()
