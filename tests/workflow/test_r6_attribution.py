"""R6 delta P1-03: traceable training-effect attribution behind the R41 selection.

Synthetic evaluation reports carry the real report shape (per-direction chrF++ summaries with
row denominators and reference coverage). Every case pins one acceptance requirement: data
gain needs C0, changing only C0 moves only the data gain, C0 never wins, incomparable
reports are refused, regressions become negative experience, and the selection itself never
grants training authority.
"""
import copy
import unittest

from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.builtin import builtin_r41_template
from xmodel_ext.contracts.experience import _quality_signals
from xmodel_ext.contracts.template_graph import compile_template, validate_template
from xmodel_ext.workflow.attribution import (arm_evidence, attribute_training_effect, comparability, decide,
                                            report_metric, with_report)

PROTO = "p" * 64
MANIFEST = "m" * 64
CONTROLS = "c" * 64
ROUTE = "r" * 64
N_PER_DIR = 40


def report(model_digest, *, zh_my, my_zh, protocol=PROTO, manifest=MANIFEST, controls=CONTROLS, namespace="hy-mt3",
           role="DEV_SELECTION", n=N_PER_DIR):
    """Evaluation report in the shape evaluation.directional.score produces."""
    directions, rows = {}, []
    for direction, value in (("my-zh", my_zh), ("zh-my", zh_my)):
        directions[direction] = {"raw_chrfpp": value, "strict_chrfpp": value - 0.5,
                                 "raw_chrfpp_sentence_mean": value - 0.2, "strict_chrfpp_sentence_mean": value - 0.7,
                                 "n": n, "reference_count": n, "missing_reference_count": 0, "complete": True}
        rows.extend({"id": f"{direction}-{i}", "group": f"fam{i % 5}", "direction": direction} for i in range(n))
    return {"schema": 1, "namespace": namespace, "role": role, "protocol_digest": protocol, "model_digest": model_digest,
            "manifest_digest": manifest, "controls_digest": controls, "route_digest": ROUTE,
            "direction_contract_digest": None, "directions": directions, "rows": rows}


def arm(node, value, *, condition, receipt=None, my_zh=None, **report_kw):
    model = digest({"arm": node, "value": value})[:64]
    rep = report(model, zh_my=value, my_zh=value + 0.3 if my_zh is None else my_zh, **report_kw)
    ev = arm_evidence(node, rep, receipt=receipt or {"seed": 0, "actual_updates": 4, "base_digest": "J",
                                                     "manifest_digest": "FIT", "budget_digest": "b"},
                      parameters={"rank": 32, "learning_rate": 1e-5, "max_steps": 4}, condition=condition)
    return with_report(ev, rep)


J = {"mobile_percent": None, "history_draws_per_direction": 6400, "adapter": "continue_J_weights_reset_optimizer"}
C0 = {"mobile_percent": 0, "history_draws_per_direction": 6400, "adapter": "continue_J_weights_reset_optimizer"}
C25 = {"mobile_percent": 25, "history_draws_per_direction": 4800, "adapter": "continue_J_weights_reset_optimizer"}
C50 = {"mobile_percent": 50, "history_draws_per_direction": 3200, "adapter": "continue_J_weights_reset_optimizer"}


def arms(j=40.0, c0=40.2, c25=41.0, c50=41.3, **kw):
    out = {"baseline": arm("A1", j, condition=J), "control": arm("C0", c0, condition=C0),
           "candidate": arm("C25", c25, condition=C25)}
    if c50 is not None:
        out["dose"] = arm("C50", c50, condition=C50)
    return out


class R6AttributionTests(unittest.TestCase):
    def test_report_metric_is_row_weighted_and_complete(self):
        m = report_metric(report("x", zh_my=40.0, my_zh=44.0))
        self.assertAlmostEqual(m["value"], 42.0)
        self.assertEqual(m["rows"], 2 * N_PER_DIR)
        incomplete = report("x", zh_my=40.0, my_zh=44.0)
        incomplete["directions"]["zh-my"]["raw_chrfpp"] = None
        self.assertIsNone(report_metric(incomplete))

    def test_three_attributions_computed_with_single_variable_data_gain(self):
        a = arms()
        rec = attribute_training_effect(**a)
        self.assertEqual(rec["data_gain"]["status"], "COMPUTED")
        self.assertEqual(rec["net_gain"]["status"], "COMPUTED")
        self.assertEqual(rec["dose_gain"]["status"], "COMPUTED")
        self.assertAlmostEqual(rec["data_gain"]["delta"], 0.8, places=6)      # C25 - C0
        self.assertAlmostEqual(rec["net_gain"]["delta"], 1.0, places=6)       # C25 - J
        self.assertAlmostEqual(rec["dose_gain"]["delta"], 0.3, places=6)      # C50 - C25
        # Only the data composition differs between C0 and C25 -> a data-increment claim is allowed.
        self.assertEqual(rec["data_gain"]["causal_strength"], "SINGLE_VARIABLE")
        self.assertEqual(rec["data_gain"]["changed_variables"], ["data_composition"])
        self.assertEqual([d["field"] for d in rec["data_gain"]["condition_differences"]],
                         ["history_draws_per_direction", "mobile_percent"])
        # Every comparison carries the evidence the acceptance list requires.
        for entry in (rec["data_gain"], rec["net_gain"], rec["dose_gain"]):
            self.assertIn("model_digest", entry["candidate_report"])
            self.assertIn("manifest_digest", entry["candidate_report"])
            self.assertIn("protocol_digest", entry["candidate_report"])
            self.assertIn("seed", entry["candidate_training"])
            self.assertIn("parameters", entry["candidate_training"])
            self.assertEqual(len(entry["evidence_refs"]), 2)
            self.assertIn("zh-my", entry["language_directions"])
            self.assertIn("zh-my", entry["per_direction_delta"])
            self.assertEqual(entry["metric"]["version"], "sacrebleu==2.6.0 chrF++")
        self.assertEqual(len(rec["evidence_refs"]), 4)
        self.assertIn("C25−C0", rec["conclusion"])
        self.assertEqual(rec["attribution_digest"], digest({k: v for k, v in rec.items() if k != "attribution_digest"}))

    def test_changing_only_c0_changes_only_the_data_gain(self):
        before = attribute_training_effect(**arms())
        after = attribute_training_effect(**arms(c0=39.0))
        self.assertNotEqual(before["data_gain"]["delta"], after["data_gain"]["delta"])
        self.assertEqual(before["net_gain"]["delta"], after["net_gain"]["delta"])
        self.assertEqual(before["dose_gain"]["delta"], after["dose_gain"]["delta"])
        self.assertEqual(before["net_gain"]["raw_metrics"], after["net_gain"]["raw_metrics"])

    def test_missing_c0_produces_no_data_gain_attribution(self):
        a = arms()
        a["control"] = None
        rec = attribute_training_effect(**a)
        self.assertEqual(rec["data_gain"]["status"], "NOT_COMPUTABLE")
        self.assertEqual(rec["data_gain"]["reasons"], ["CONTROL_MISSING"])
        self.assertNotIn("delta", rec["data_gain"])
        self.assertEqual(rec["net_gain"]["status"], "COMPUTED")
        self.assertIn("CONTROL_MISSING", rec["conclusion"])
        # A control that was policy-skipped is just as unusable for attribution.
        skipped = {k: v for k, v in arms().items()}
        skipped["control"] = {**skipped["control"], "status": "POLICY_SKIPPED"}
        self.assertEqual(attribute_training_effect(**skipped)["data_gain"]["status"], "NOT_COMPUTABLE")

    def test_c0_never_wins_even_when_it_scores_best(self):
        a = arms(j=40.0, c0=45.0, c25=41.0, c50=None)
        d = decide(selection="C_select", candidates=[a["candidate"]], baseline=a["baseline"], control=a["control"])
        self.assertIn(d["winner"], ("C25", "J@3200"))
        self.assertEqual(d["comparison_only"], ["C0"])
        self.assertNotIn("C0", d["candidates_considered"])
        with self.assertRaises(ValueError):
            decide(selection="C_select", candidates=[a["control"]], baseline=a["baseline"], control=a["control"])

    def test_winner_selection_follows_j_or_safe_winner_rule(self):
        a = arms()
        d = decide(selection="C_select", candidates=[a["candidate"], a["dose"]], baseline=a["baseline"], control=a["control"])
        self.assertEqual(d["winner"], "C50")
        self.assertEqual(d["reason"], "CANDIDATE_WINS")
        self.assertIs(d["negative_result"], False)
        self.assertEqual(d["evaluation"]["quality_status"], "POSITIVE")
        self.assertIs(d["training_authorized"], False)
        self.assertIs(d["auto_promote"], False)
        self.assertEqual(d["adoption"], "HUMAN_DECISION_ONLY")
        self.assertEqual(d["decision_digest"], digest({k: v for k, v in d.items() if k != "decision_digest"}))
        canonical(d)  # JSON-serializable, no raw rows leaked
        self.assertFalse(any(k == "_report" for k in d["attribution"]["net_gain"]))

    def test_direction_regression_is_not_safe_even_with_positive_mean(self):
        a = arms()
        # Mean goes up (41.0 vs 40.15) but zh-my regresses by 1.0: not a safe winner.
        a["candidate"] = arm("C25", 39.0, my_zh=43.0, condition=C25)
        d = decide(selection="C_select", candidates=[a["candidate"]], baseline=a["baseline"], control=a["control"])
        cmp = d["candidate_comparisons"][0]
        self.assertGreater(cmp["delta"], 0)
        self.assertAlmostEqual(cmp["min_direction_delta"], -1.0)
        self.assertEqual(d["winner"], "J@3200")
        self.assertEqual(d["reason"], "REGRESSION_RETAIN_J")
        self.assertIs(d["negative_result"], True)

    def test_mismatched_control_report_refuses_comparison(self):
        a = arms()
        rep = a["control"]["_report"]
        rep["controls_digest"] = "d" * 64       # different decoding controls
        rec = attribute_training_effect(**a)
        self.assertEqual(rec["data_gain"]["status"], "REFUSED")
        self.assertIn("DECODING_CONTROLS_MISMATCH", rec["data_gain"]["reasons"])
        self.assertNotIn("delta", rec["data_gain"])
        self.assertEqual(rec["net_gain"]["status"], "COMPUTED")

    def test_different_evaluation_sets_are_never_compared(self):
        a = arms()
        rep = report(a["candidate"]["report"]["model_digest"], zh_my=41.0, my_zh=41.3, manifest="e" * 64)
        a["candidate"] = with_report(arm_evidence("C25", rep, condition=C25), rep)
        d = decide(selection="C_select", candidates=[a["candidate"]], baseline=a["baseline"], control=a["control"])
        self.assertEqual(d["candidate_comparisons"][0]["status"], "REFUSED")
        self.assertIn("REFERENCE_SET_MISMATCH", d["candidate_comparisons"][0]["reasons"])
        self.assertIn("EVAL_SET_MISMATCH", d["candidate_comparisons"][0]["reasons"])
        self.assertEqual(d["reason"], "NOT_COMPARABLE_RETAIN_J")
        self.assertEqual(d["winner"], "J@3200")
        self.assertFalse(comparability(report("a", zh_my=1, my_zh=1), report("b", zh_my=1, my_zh=1, manifest="e" * 64))["comparable"])

    def test_regression_becomes_negative_experience_and_no_gain_stays_neutral(self):
        a = arms(c25=39.0, c50=39.5)
        d = decide(selection="C_select", candidates=[a["candidate"], a["dose"]], baseline=a["baseline"], control=a["control"])
        self.assertEqual(d["reason"], "REGRESSION_RETAIN_J")
        self.assertIs(d["evaluation"]["negative_result"], True)
        self.assertAlmostEqual(d["evaluation"]["delta_corpus_chrfpp"], -0.5)
        self.assertIn("负经验", d["attribution"]["conclusion"])
        # The 09A experience ledger reads exactly these keys from a task's outputs.
        outcome, negative, reasons = _quality_signals(None, d, None)
        self.assertIs(negative, True)
        self.assertIn("EXPLICIT_NEGATIVE_FLAG", reasons)
        flat = arms(c25=40.0, c50=None)
        n = decide(selection="C_select", candidates=[flat["candidate"]], baseline=flat["baseline"], control=flat["control"])
        self.assertEqual(n["reason"], "NO_GAIN_RETAIN_J")
        self.assertIs(n["evaluation"]["negative_result"], False)
        self.assertEqual(n["evaluation"]["quality_status"], "NEUTRAL")

    def test_several_changed_conditions_are_recorded_as_observational(self):
        a = arms()
        rep = a["candidate"]["_report"]
        a["candidate"] = with_report(arm_evidence(
            "C25", rep, receipt={"seed": 7, "actual_updates": 8, "base_digest": "J", "manifest_digest": "FIT"},
            parameters={"rank": 64, "learning_rate": 2e-5, "max_steps": 8}, condition=C25), rep)
        rec = attribute_training_effect(**a)
        dg = rec["data_gain"]
        self.assertEqual(dg["status"], "COMPUTED")
        self.assertEqual(dg["causal_strength"], "MULTI_VARIABLE_OBSERVATIONAL")
        fields = {d["field"] for d in dg["condition_differences"]}
        self.assertTrue({"training.seed", "training.actual_updates", "param.rank", "param.max_steps"} <= fields)
        self.assertNotIn("增量来自数据组成", rec["conclusion"])

    def test_template_wires_c0_as_comparison_only_control(self):
        t = builtin_r41_template("p1")
        by_id = {n["id"]: n for n in t.nodes}
        self.assertEqual(by_id["C_select"]["inputs"]["control"], "C0.report")
        self.assertIn("C0", [d if isinstance(d, str) else d["node"] for d in by_id["C_select"]["depends_on"]])
        self.assertEqual(list(by_id["C_select"]["candidates"]), ["C25", "C50"])
        self.assertEqual(by_id["C_select"]["metadata"]["comparison_only"], ["C0"])
        self.assertEqual(t.metadata["selection_semantics"]["c_select"]["control_inputs"], ["C0.report"])
        self.assertIn("A1", [d if isinstance(d, str) else d["node"] for d in by_id["C_select"]["depends_on"]])
        compiled = compile_template(t)
        self.assertTrue(compiled.valid, compiled.diagnostics)
        sel = next(n for n in compiled.dag["nodes"] if n["id"] == "C_select")
        self.assertEqual(sel["required_parents"], ["A1", "C0", "C25"])
        self.assertEqual(sel["conditional_parents"], ["C50"])
        self.assertEqual(sel["metadata"]["comparison_only"], ["C0"])

    def test_template_rejects_control_that_is_candidate_or_not_upstream(self):
        base = builtin_r41_template("p1").to_dict()
        as_candidate = copy.deepcopy(base)
        for n in as_candidate["nodes"]:
            if n["id"] == "C_select":
                n["candidates"] = ["C25", "C50", "C0"]
        codes = {d["code"] for d in validate_template(as_candidate)["diagnostics"]}
        self.assertIn("COMPARISON_ONLY_IS_CANDIDATE", codes)
        not_upstream = copy.deepcopy(base)
        for n in not_upstream["nodes"]:
            if n["id"] == "C_select":
                n["depends_on"] = [d for d in n["depends_on"] if (d if isinstance(d, str) else d["node"]) != "C0"]
                n["inputs"].pop("control")
        codes2 = {d["code"] for d in validate_template(not_upstream)["diagnostics"]}
        self.assertIn("COMPARISON_ONLY_NOT_UPSTREAM", codes2)


if __name__ == "__main__":
    unittest.main()
