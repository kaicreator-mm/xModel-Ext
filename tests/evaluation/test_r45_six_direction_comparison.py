"""T07B six-direction three-arm comparison contract tests (CPU, sacrebleu 2.6.0).

Synthetic strings and model digests exercise metric recomputation, per-direction
denominators and honest statuses only. Exact target hypotheses are metric plumbing
fixtures, NEVER real model quality or training evidence.
"""
import unittest

from xmodel_ext.contracts import DatasetManifest, canonical, digest, loads
from xmodel_ext.contracts.directional import DirectionSetContract
from xmodel_ext.evaluation.directional import score_directional, protocol_for, Scored
from xmodel_ext.evaluation.six_direction import (
    ARMS, compare_six_directions, verify_six_direction_comparison_integrity,
)
from xmodel_ext.data.processing import EVAL_VIEWS

NS = "engineering_fixture"
H = "a" * 64
M_BASE = "1" * 64
M_SPEC = "2" * 64
M_CAND = "3" * 64
CONTROLS = {"max_new_tokens": 32, "do_sample": False}
SPEC = {"metric": "chrfpp", "decoding": "greedy", "fixture": "t07b-comparison"}


def rows_for(directions, role="DEV_SELECTION", per_dir=2):
    out = []
    i = 0
    for d in directions:
        for k in range(per_dir):
            out.append({
                "id": f"ref-{role}-{i}", "group": f"{d}-fam-{k}", "role": role,
                "direction": d,
                "source": f"source sentence {d} number {i} for evaluation",
                "target": f"agreed payment deadline terms {d} item {i} confirmed",
            })
            i += 1
    return out


def outputs_for(rows, style="wrong"):
    outs = []
    for i, r in enumerate(rows):
        if style == "good":
            text = r["target"]
        elif style == "mix":
            # Mostly close to target with some overlap; distinct from reference exact in non-anchor dirs.
            text = r["target"] if r["direction"] in ("zh-my", "my-zh", "zh-en", "en-zh", "my-en") else "unrelated words here"
        else:
            text = f"wrong unrelated phrase {i} completely different tokens"
        outs.append({"id": r["id"], "text": text, "status": "COMPLETE"})
    return outs


def score_arm(rows, model_digest, contract, *, role="DEV_SELECTION", outputs=None,
              labels=None, blind_read=None, resamples=10):
    md = digest({"namespace": NS, "role": role, "view": EVAL_VIEWS[role],
                 "source": H, "rows": rows})
    manifest = DatasetManifest(md, role, EVAL_VIEWS[role], NS)
    return score_directional(
        manifest, rows, H, protocol_for(role, SPEC), model_digest,
        outputs if outputs is not None else outputs_for(rows),
        contract=contract, route_digest=H, controls=CONTROLS,
        severe_labels=labels if labels is not None else {r["id"]: "CLEAR" for r in rows},
        blind_read=blind_read, family_resamples=resamples)


class SixDirectionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.c = DirectionSetContract("my")
        self.dirs = list(self.c.directions)
        self.rows = rows_for(self.dirs)

    def complete_three(self, cand_over=None, labels=None):
        b_out = outputs_for(self.rows, "wrong")
        s_out = outputs_for(self.rows, "wrong")
        c_out = outputs_for(self.rows, "good")
        if cand_over is not None:
            c_out = cand_over
        return {
            "base": score_arm(self.rows, M_BASE, self.c, outputs=b_out),
            "zh_my_specialist": score_arm(self.rows, M_SPEC, self.c, outputs=s_out),
            "trilingual_candidate": score_arm(self.rows, M_CAND, self.c, outputs=c_out, labels=labels),
        }

    def test_complete_synthetic_contract_only_flow_all_improved_and_non_real_claims(self):
        scores = self.complete_three()
        rep = compare_six_directions(scores, contract=self.c)  # default budget_matched=False
        self.assertTrue(verify_six_direction_comparison_integrity(rep))
        self.assertEqual(rep["scope"], "SIX_DIRECTION_COMPARISON")
        self.assertEqual(set(rep["directions"]), set(self.dirs))
        self.assertTrue(rep["coverage_complete"])
        self.assertEqual(rep["missing_directions"], [])
        self.assertEqual(rep["quality_status"], "POSITIVE")  # measured metric direction only
        self.assertFalse(rep["budget_matched"])
        self.assertFalse(rep["development_gate_passed"] if "development_gate_passed" in rep
                         else rep["pairs"]["candidate_vs_specialist"]["development_gate"]["passed"])
        self.assertIn("TRAINING_BUDGET_NOT_VERIFIED_MATCHED", rep["status_flags"])
        self.assertIn("SYNTHETIC_CONTRACT_ONLY_NOT_REAL_TRAINING", rep["status_flags"])
        self.assertEqual(rep["training_balance_status"], "NOT_ASSESSED")
        self.assertEqual(rep["training_balance"]["state"], "NOT_ASSESSED")
        self.assertIn("ACTUAL_TRAINING_BALANCE_NOT_ASSESSED", rep["status_flags"])
        self.assertTrue(rep["synthetic_contract_only"])
        self.assertFalse(rep["real_training_evidence"])
        self.assertFalse(rep["training_authorized"])
        self.assertFalse(rep["runnable"])
        self.assertEqual(rep["adoption"], "NOT_DETERMINED")
        self.assertEqual(rep["scientific_adoption"], "NOT_DETERMINED")
        for d in self.dirs:
            row = rep["directions"][d]
            self.assertEqual(row["state"], "EVALUATED")
            self.assertFalse(row["regressed"])
            self.assertGreater(row["delta_corpus_chrfpp_vs_specialist"], 0)
            self.assertEqual(row["denominators"]["base"], row["n"])
            self.assertEqual(row["candidate_semantic_status"], "REVIEWED")
        # Serialization roundtrip is canonical-safe JSON.
        self.assertEqual(loads(canonical(rep).decode()), rep)

    def test_budget_verified_only_with_explicit_verified_budget_flag(self):
        scores = self.complete_three()
        rep_b = compare_six_directions(scores, contract=self.c, budget_matched=True)
        self.assertTrue(rep_b["training_budget_matched"])
        self.assertTrue(rep_b["pairs"]["candidate_vs_specialist"]["development_gate"]["passed"])
        self.assertEqual(rep_b["quality_status"], "POSITIVE")

    def test_one_direction_regression_never_averaged_into_positive(self):
        b_out = outputs_for(self.rows, "wrong")
        s_out = outputs_for(self.rows, "wrong")
        c_out = []
        for i, r in enumerate(self.rows):
            text = r["target"] if r["direction"] != "en-my" else f"very bad wrong output {i} unrelated"
            c_out.append({"id": r["id"], "text": text, "status": "COMPLETE"})
        scores = {
            "base": score_arm(self.rows, M_BASE, self.c, outputs=b_out),
            "zh_my_specialist": score_arm(self.rows, M_SPEC, self.c, outputs=s_out),
            "trilingual_candidate": score_arm(self.rows, M_CAND, self.c, outputs=c_out),
        }
        rep = compare_six_directions(scores, contract=self.c)
        self.assertTrue(rep["coverage_complete"])  # all evaluated, but one regressed
        self.assertEqual(rep["regressed_directions"], ["en-my"])
        self.assertEqual(rep["quality_status"], "MIXED")
        self.assertNotEqual(rep["quality_status"], "POSITIVE")
        self.assertIn("DIRECTION_REGRESSION", rep["status_flags"])
        en_my = rep["directions"]["en-my"]
        self.assertEqual(en_my["state"], "EVALUATED")
        self.assertEqual(en_my["outcome"], "REGRESSED")
        self.assertTrue(en_my["regressed"])
        self.assertTrue(en_my["regressed_vs_specialist"])
        self.assertLess(en_my["delta_corpus_chrfpp_vs_specialist"], 0)
        self.assertIn("CORPUS_CHRFPP_REGRESSED", en_my["reasons"])
        p = rep["pairs"]["candidate_vs_specialist"]
        self.assertTrue(p["one_direction_regression"])
        self.assertTrue(p["any_regression"])
        self.assertEqual(p["regressed_directions"], ["en-my"])
        self.assertFalse(p["all_directions_regressed"])
        # Even with budget_matched=True a regressed direction fails development gate.
        rep2 = compare_six_directions(scores, contract=self.c, budget_matched=True)
        self.assertFalse(rep2["pairs"]["candidate_vs_specialist"]["development_gate"]["passed"])
        self.assertEqual(rep2["quality_status"], "MIXED")

    def test_missing_direction_reference_rows_and_missing_arm(self):
        five_dirs = [d for d in self.dirs if d != "en-my"]
        rows5 = rows_for(five_dirs)
        scores = {
            "base": score_arm(rows5, M_BASE, self.c),
            "zh_my_specialist": score_arm(rows5, M_SPEC, self.c),
            "trilingual_candidate": score_arm(rows5, M_CAND, self.c),
        }
        rep = compare_six_directions(scores, contract=self.c)
        self.assertFalse(rep["coverage_complete"])
        self.assertIn("en-my", rep["missing_directions"])
        self.assertIn("MISSING_DIRECTION", rep["status_flags"])
        m = rep["directions"]["en-my"]
        self.assertEqual(m["state"], "MISSING")
        self.assertIsNone(m["regressed"])
        self.assertIsNone(m["delta_corpus_chrfpp_vs_specialist"])
        self.assertIsNone(m["regressed_vs_specialist"])
        self.assertNotEqual(rep["quality_status"], "POSITIVE")
        self.assertEqual(rep["quality_status"], "MIXED")
        self.assertEqual(rep["evaluation_status"], "PARTIAL")
        self.assertNotIn("en-my", [d for d in self.dirs if d != "en-my" and rep["directions"][d]["state"] != "EVALUATED"])
        # feedback must HOLD on incomplete coverage, never emit six-dir feedback requests.
        self.assertEqual(rep["feedback"]["state"], "HOLD")
        self.assertFalse(rep["feedback"]["training_authorized"])
        # Missing whole arm -> MISSING_ARM reason and per-direction MISSING, regressed None.
        rep2 = compare_six_directions({"base": scores["base"]}, contract=self.c)
        self.assertIn("trilingual_candidate", rep2["arms_missing"])
        for d in self.dirs:
            self.assertEqual(rep2["directions"][d]["state"], "MISSING")
            self.assertIsNone(rep2["directions"][d]["regressed"])
        self.assertEqual(rep2["quality_status"], "UNEVALUATED")
        self.assertEqual(rep2["evaluation_status"], "UNEVALUATED")

    def test_missing_outputs_stay_in_fixed_denominator(self):
        scores = self.complete_three()
        # Drop half of candidate en-my outputs: reference rows unchanged so n stays fixed.
        c_out = outputs_for(self.rows, "good")
        dropped = [o for o in c_out if not (self.rows[[r["id"] for r in self.rows].index(o["id"])]["direction"] == "en-my" and o["id"].endswith("0"))]
        # simpler explicit filter by row id set
        en_my_drop_id = next(r["id"] for r in self.rows if r["direction"] == "en-my")
        dropped = [o for o in c_out if o["id"] != en_my_drop_id]
        scores["trilingual_candidate"] = score_arm(self.rows, M_CAND, self.c, outputs=dropped)
        rep = compare_six_directions(scores, contract=self.c)
        m = rep["directions"]["en-my"]
        self.assertEqual(m["state"], "EVALUATED")  # reference denominator complete and matched
        self.assertEqual(m["n"], 2)  # fixed denominator n=2, missing output still counted
        self.assertEqual(m["denominators"]["trilingual_candidate"], 2)
        self.assertIn("OUTPUTS_INCOMPLETE", m["incomplete_markers"])
        self.assertIn("CANDIDATE_OUTPUTS_INCOMPLETE", m["comparisons"]["candidate_vs_specialist"]["development_gate"]["reasons"])
        self.assertFalse(m["comparisons"]["candidate_vs_specialist"]["development_gate"]["passed"])

    def test_independent_per_direction_denominators_mismatch_only_affects_that_direction(self):
        # Candidate report missing one reference row ONLY on en-my -> manifest_digest differs globally
        # and direction row set differs on en-my, while other 5 directions share exact denominators.
        rows_c = [r for r in self.rows
                  if not (r["direction"] == "en-my" and r["group"].endswith("-1"))]
        scores = {
            "base": score_arm(self.rows, M_BASE, self.c),
            "zh_my_specialist": score_arm(self.rows, M_SPEC, self.c),
            "trilingual_candidate": score_arm(rows_c, M_CAND, self.c),
        }
        rep = compare_six_directions(scores, contract=self.c)
        self.assertEqual(rep["directions"]["en-my"]["state"], "INCOMPARABLE")
        self.assertIsNone(rep["directions"]["en-my"]["delta_corpus_chrfpp_vs_specialist"])
        self.assertIsNone(rep["directions"]["en-my"]["regressed"])
        self.assertIn("en-my", rep["incomparable_directions"])
        self.assertIn("DENOMINATOR_OR_REFERENCE_MISMATCH",
                      rep["directions"]["en-my"]["comparisons"]["candidate_vs_specialist"]["reasons"])
        for d in self.dirs:
            if d != "en-my":
                self.assertEqual(rep["directions"][d]["state"], "EVALUATED", d)
                self.assertEqual(rep["directions"][d]["denominators"]["base"], 2)

    def test_semantic_statuses_pending_degraded_and_never_default_reviewed(self):
        # Unadjudicated labels -> UNKNOWN severity -> PENDING_REVIEW with ADJUDICATION_MISSING.
        good_out = outputs_for(self.rows, "good")
        sc_c = score_arm(self.rows, M_CAND, self.c, outputs=good_out, labels={}, blind_read=None)
        sc_b = score_arm(self.rows, M_BASE, self.c, outputs=outputs_for(self.rows, "wrong"),
                         labels={}, blind_read=None)
        sc_s = score_arm(self.rows, M_SPEC, self.c, outputs=outputs_for(self.rows, "wrong"),
                         labels={}, blind_read=None)
        rep = compare_six_directions(
            {"base": sc_b, "zh_my_specialist": sc_s, "trilingual_candidate": sc_c}, contract=self.c)
        for d in self.dirs:
            self.assertEqual(rep["directions"][d]["candidate_semantic_status"], "PENDING_REVIEW")
            self.assertIn("ADJUDICATION_MISSING", rep["directions"][d]["incomplete_markers"])
        self.assertIn("SEMANTIC_PENDING_REVIEW", rep["status_flags"])
        self.assertNotEqual(rep["quality_status"], "POSITIVE")
        self.assertEqual(rep["pairs"]["candidate_vs_specialist"]["semantic_status_counts"]["REVIEWED"], 0)

        # One direction marked SEVERE -> DEGRADED and regression flagged on that direction.
        sev_labels = {r["id"]: ("SEVERE" if r["direction"] == "my-zh" else "CLEAR") for r in self.rows}
        scores = self.complete_three(labels=sev_labels)
        rep2 = compare_six_directions(scores, contract=self.c)
        self.assertEqual(rep2["directions"]["my-zh"]["candidate_semantic_status"], "DEGRADED")
        self.assertTrue(rep2["directions"]["my-zh"]["regressed"])
        self.assertIn("SEMANTIC_DEGRADED", rep2["status_flags"])
        self.assertIn("SEMANTIC_DEGRADED", rep2["directions"]["my-zh"]["reasons"] + rep2["directions"]["my-zh"]["comparisons"]["candidate_vs_specialist"]["development_gate"]["reasons"])

    def test_retention_separate_and_contract_role_guards_fail_closed(self):
        scores = self.complete_three()
        ret_rows = rows_for(self.dirs, role="RETENTION", per_dir=2)
        ret_s = score_arm(ret_rows, M_SPEC, self.c, role="RETENTION", outputs=outputs_for(ret_rows, "good"))
        ret_out = outputs_for(ret_rows, "good")
        # Make one retention direction regressed on candidate vs specialist.
        ret_cand_out = [{"id": r["id"], "text": ("wrong ret text" if r["direction"] == "zh-en" else r["target"]),
                         "status": "COMPLETE"} for r in ret_rows]
        ret_c = score_arm(ret_rows, M_CAND, self.c, role="RETENTION", outputs=ret_cand_out)
        ret_b = score_arm(ret_rows, M_BASE, self.c, role="RETENTION", outputs=outputs_for(ret_rows, "wrong"))
        rep = compare_six_directions(scores, contract=self.c, retention_scores={
            "base": ret_b, "zh_my_specialist": ret_s, "trilingual_candidate": ret_c})
        self.assertEqual(rep["retention"]["state"], "REPORTED_SEPARATELY")
        self.assertIn("zh-en", rep["retention"]["regressed_directions_vs_specialist"])
        self.assertFalse(rep["retention"]["merged_into_dev_quality"])
        self.assertFalse(rep["retention"]["feeds_dev_feedback"])
        self.assertEqual(rep["quality_status"], "POSITIVE")  # unaffected by retention regression

        # Passing RETENTION Scored into DEV scores or legacy unbound Scored fails closed.
        from xmodel_ext.evaluation.directional import score, protocol_for as pf
        legacy_rows = rows_for(["zh-my", "my-zh"])
        md = digest({"namespace": NS, "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY",
                     "source": H, "rows": legacy_rows})
        legacy_sc = score(DatasetManifest(md, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", NS),
                          legacy_rows, H, pf("DEV_SELECTION", SPEC), M_BASE, outputs_for(legacy_rows, "wrong"),
                          route_digest=H, controls=CONTROLS)
        with self.assertRaisesRegex(ValueError, "direction_contract"):
            compare_six_directions({"base": legacy_sc}, contract=self.c)
        with self.assertRaisesRegex(ValueError, "role mismatch"):
            compare_six_directions({"base": ret_b}, contract=self.c)
        with self.assertRaisesRegex(ValueError, "contract digest"):
            compare_six_directions({"base": scores["base"]}, contract=DirectionSetContract("vi"))

    def test_second_x_never_extrapolated_and_labels_follow_x(self):
        c_vi = DirectionSetContract("vi")
        rows = rows_for(list(c_vi.directions))
        scores = {
            "base": score_arm(rows, M_BASE, c_vi),
            "zh_my_specialist": score_arm(rows, M_SPEC, c_vi),
            "trilingual_candidate": score_arm(rows, M_CAND, c_vi),
        }
        rep = compare_six_directions(scores, contract=c_vi)
        self.assertEqual(rep["second_x"]["status"], "NOT_TESTED")
        self.assertFalse(rep["second_x"]["extrapolated"])
        self.assertIn("SECOND_X_QUALITY_TRANSFER", rep["unmeasured"])
        self.assertIsNone(rep["migration"]["zh_my_regression"])
        self.assertNotIn("中缅", rep["migration"]["zh_x"]["label"])
        self.assertEqual(rep["migration"]["zh_en_retention"]["directions"], ["en-zh", "zh-en"])

    def test_unbalanced_training_balance_injected_into_status_flags(self):
        scores = self.complete_three()
        tb = {"state": "UNBALANCED", "reasons": ["TOKEN_SHARE_DEVIATION_EXCEEDS_TOLERANCE:en-my"]}
        rep = compare_six_directions(scores, contract=self.c, training_balance=tb)
        self.assertIn("UNBALANCED_TRAINING", rep["status_flags"])
        self.assertEqual(rep["training_balance_status"], "UNBALANCED")


class SixDirectionF4ComponentCompletenessTests(unittest.TestCase):
    def _patch_scored(self, sc, direction, **fields):
        from dataclasses import replace
        rep = loads(sc.report_json)
        rep["directions"][direction].update(fields)
        raw = canonical(rep).decode()
        rc = replace(sc.receipt, result_digest=digest(rep))
        return Scored(rc, raw)

    def test_missing_sentence_or_completion_component_marks_unknown_not_improved_or_flat(self):
        c = DirectionSetContract("my")
        dirs = list(c.directions)
        rows = rows_for(dirs)
        scores = {
            "base": score_arm(rows, M_BASE, c, outputs=outputs_for(rows, "wrong")),
            "zh_my_specialist": score_arm(rows, M_SPEC, c, outputs=outputs_for(rows, "wrong")),
            "trilingual_candidate": score_arm(rows, M_CAND, c, outputs=outputs_for(rows, "good")),
        }
        # 1. Missing sentence-mean on one direction: corpus improved but sentence unknown -> UNKNOWN, regressed None.
        s1 = dict(scores)
        s1["trilingual_candidate"] = self._patch_scored(
            scores["trilingual_candidate"], "en-zh", strict_chrfpp_sentence_mean=None)
        r1 = compare_six_directions(s1, contract=c, budget_matched=True)
        row1 = r1["directions"]["en-zh"]
        self.assertEqual(row1["outcome"], "UNKNOWN")
        self.assertIsNone(row1["regressed"])
        self.assertIsNone(row1["comparisons"]["candidate_vs_specialist"]["regressed"])
        self.assertIn("en-zh", r1["pairs"]["candidate_vs_specialist"]["unknown_directions"])
        self.assertNotEqual(r1["quality_status"], "POSITIVE")
        self.assertEqual(r1["quality_status"], "MIXED")
        self.assertFalse(r1["pairs"]["candidate_vs_specialist"]["development_gate"]["passed"])
        # Other directions remain unaffected.
        self.assertEqual(r1["directions"]["zh-my"]["outcome"], "IMPROVED")

        # 2. Missing completion component (completion_rate None): even dc == 0 must not mark FLAT.
        c_out = outputs_for(rows, "good")
        # Identical scores on baseline and candidate would give dc=0/ds=0, but completion None must still forbid FLAT.
        b_same = score_arm(rows, M_SPEC, c, outputs=c_out)  # identical corpus/sentence to candidate => dc=0, ds=0
        c_same = score_arm(rows, M_CAND, c, outputs=c_out)
        b_same = self._patch_scored(b_same, "zh-en", completion_rate=None)
        scores_flat = dict(scores)
        scores_flat["zh_my_specialist"] = b_same
        scores_flat["trilingual_candidate"] = self._patch_scored(c_same, "zh-en", completion_rate=None)
        r2 = compare_six_directions(scores_flat, contract=c, budget_matched=True)
        self.assertEqual(r2["directions"]["zh-en"]["comparisons"]["candidate_vs_specialist"]["outcome"], "UNKNOWN")
        self.assertIsNone(r2["directions"]["zh-en"]["comparisons"]["candidate_vs_specialist"]["regressed"])


if __name__ == "__main__":
    unittest.main()
