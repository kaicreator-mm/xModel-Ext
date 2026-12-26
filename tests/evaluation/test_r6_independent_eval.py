"""R6 08A independent evaluation and selection tests (CPU only, offline).

All rows, outputs, labels and COMET stand-ins are explicitly labeled controlled
fixtures or synthetic contract fixtures. Real COMET and real GPU are NOT_RUN.
"""
import json
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts import DatasetManifest, digest, require
from xmodel_ext.evaluation.directional import (
    generate_batched, score, protocol_for,
)
from xmodel_ext.evaluation.independent import (
    IndependentEvaluationService, evaluate_model_refs, fixture_bundle, make_eval_protocol,
    make_dataset_bundle, resolve_protocol, scenario_catalog, verify_scorecard_digest,
)
from xmodel_ext.evaluation.protocol import (
    EvaluationProtocolStore, human_adoption_decision,
)

PID = "proj-08a-unit"
NS = "engineering_fixture"
H = "9" * 64


def scenario(sid, project_id=PID):
    return next(s for s in scenario_catalog(project_id) if s["id"] == sid)


def s_protocol(sid, decoding=None, project_id=PID):
    raw = json.loads(json.dumps(scenario(sid, project_id)["protocol"]))
    if decoding is not None:
        raw["eval_method"]["decoding"] = decoding
    return resolve_protocol(raw, project_id=project_id)


def run_scenario(sid, **kw):
    s = scenario(sid)
    opts = dict(
        dataset=s["dataset"], benchmark=bool(s["benchmark"]),
        fixture_comet=s.get("fixture_comet"), project_id=PID,
    )
    opts.update(kw)
    return evaluate_model_refs(s["model_refs"], s["protocol"], **opts)


def score_with_pd(pd, bundle, md, outputs, labels=None, comet_scores=None, comet_info=None):
    return score(
        bundle["manifest"], bundle["rows"], bundle["source_digest"], pd, md, outputs,
        route_digest=H, controls=pd.controls, severe_labels=labels or {},
        family_resamples=0, extended=True, comet_scores=comet_scores, comet_info=comet_info,
    )


def assert_no_text_leak(testcase, payload, bundle):
    blob = json.dumps(payload, ensure_ascii=False)
    for r in bundle["rows"]:
        testcase.assertNotIn(r["target"], blob)
        testcase.assertNotIn(r["source"], blob)
    testcase.assertIs(payload["includes_reference_text"], False)
    testcase.assertIs(payload["includes_output_text"], False)


class IndependentPureContractTests(unittest.TestCase):
    def test_single_direction_improve_metric_recommend_not_adoption(self):
        r = run_scenario("single_direction")
        d = r["decision"]
        self.assertEqual(d["outcome"], "IMPROVED")
        self.assertEqual(d["decision"], "RECOMMEND_CANDIDATE")
        self.assertTrue(d["metric_recommended"])
        self.assertEqual(d["adoption"], "NOT_DETERMINED")
        self.assertIs(d["auto_promote"], False)
        self.assertIs(d["model_replaced"], False)
        self.assertIs(d["human_adoption_required"], True)
        self.assertEqual(r["boundaries"]["real_comet"], "NOT_RUN")
        self.assertEqual(r["boundaries"]["real_gpu"], "NOT_RUN")
        cand = r["scorecards"][1]
        self.assertFalse(cand["is_baseline"])
        z = cand["directions"]["zh-my"]
        self.assertAlmostEqual(z["chrfpp"], 100.0)
        self.assertIsNotNone(z["comet"])
        self.assertEqual(z["comet_provenance"], "CONTROLLED_FIXTURE_COMET")
        self.assertIs(z["real_local_comet"], False)
        self.assertEqual(z["semantic"]["status"], "REVIEWED")
        self.assertEqual(z["performance"]["eos_rate"], 1.0)
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        assert_no_text_leak(self, r, b)
        # Digest self-consistency
        for sc in r["scorecards"]:
            self.assertTrue(verify_scorecard_digest(sc))
        self.assertEqual(d["decision_digest"], digest({k: v for k, v in d.items() if k != "decision_digest"}))

    def test_single_model_without_baseline_hold(self):
        r = run_scenario("single_model_only")
        self.assertEqual(len(r["scorecards"]), 1)
        d = r["decision"]
        self.assertTrue(d["single_model"])
        self.assertEqual(d["outcome"], "SINGLE_MODEL_ONLY")
        self.assertEqual(d["decision"], "HOLD")
        self.assertIsNone(d["recommended_model_digest"])
        self.assertIsNone(d["comparable"])
        self.assertIn("SINGLE_MODEL_NO_BASELINE_COMPARATOR", d["reasons"])
        self.assertEqual(d["adoption"], "NOT_DETERMINED")

    def test_bidirectional_opposite_retains_baseline(self):
        r = run_scenario("bidirectional_opposite")
        d = r["decision"]
        self.assertEqual(d["outcome"], "PARTIAL_IMPROVEMENT")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        self.assertEqual(d["retained_model_digest"], r["baseline_model_digest"])
        self.assertIsNone(d["recommended_model_digest"])
        self.assertTrue(d["comparable"])
        pv = r["comparisons"][0]
        self.assertGreater(pv["directions"]["zh-my"]["deltas"]["chrfpp"], 0)
        self.assertLess(pv["directions"]["my-zh"]["deltas"]["chrfpp"], 0)
        self.assertIn("DIRECTION_MIXED_OUTCOME:chrfpp", d["reasons"])
        # Domains also carry deltas and never average away regression.
        for dname in ("medical", "general"):
            self.assertIn(dname, pv["domains"]["zh-my"])

    def test_missing_comet_never_zero_and_policy_variants(self):
        r = run_scenario("missing_comet")
        self.assertEqual(r["decision"]["outcome"], "MISSING_METRIC")
        self.assertEqual(r["decision"]["decision"], "RETAIN_BASELINE")
        self.assertIn("MISSING_METRIC:comet", r["decision"]["reasons"])
        self.assertIn("COMET_NOT_MEASURED", r["decision"]["reasons"])
        for sc in r["scorecards"]:
            for d in ("zh-my", "my-zh"):
                self.assertIsNone(sc["directions"][d]["comet"])
                self.assertEqual(sc["directions"][d]["comet_status"], "NOT_MEASURED")
                self.assertIn("comet", sc["directions"][d]["missing_metrics"])
                for dom in ("medical", "general"):
                    self.assertIsNone(sc["domains"][d][dom]["comet"])

        # Policy fallback HOLD is honored for missing metric.
        s = scenario("missing_comet")
        s["protocol"]["selection_policy"]["fallback"] = {"on_missing_metric": "HOLD"}
        rh = evaluate_model_refs(s["model_refs"], s["protocol"], dataset=s["dataset"],
                                 fixture_comet=False, project_id=PID)
        self.assertEqual(rh["decision"]["outcome"], "MISSING_METRIC")
        self.assertEqual(rh["decision"]["decision"], "HOLD")

        # Optional reported-only COMET missing stays None and is separated from chrfpp metric recommendation.
        ro = run_scenario("missing_comet_report_only")
        self.assertEqual(ro["decision"]["decision"], "RECOMMEND_CANDIDATE")
        self.assertEqual(ro["decision"]["adoption"], "NOT_DETERMINED")
        for sc in ro["scorecards"]:
            self.assertIsNone(sc["directions"]["zh-my"]["comet"])
        self.assertIsNone(ro["comparisons"][0]["directions"]["zh-my"]["deltas"]["comet"])
        self.assertIsNotNone(ro["comparisons"][0]["directions"]["zh-my"]["deltas"]["chrfpp"])

    def test_partial_comet_slice_is_none_not_partial_mean(self):
        s = scenario("single_direction")
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        r = evaluate_model_refs(
            [{
                "kind": "fixture_model", "model_digest": "a" * 64,
                "predictions": [dict(id=x["id"], text=x["target"], status="EOS", eos_reached=True)
                                for x in b["rows"]],
                "comet_scores": {b["rows"][0]["id"]: 0.9},
                "severe_labels": {x["id"]: "CLEAR" for x in b["rows"]},
            }],
            s["protocol"], dataset=s["dataset"], project_id=PID)
        sc = r["scorecards"][0]
        self.assertIsNone(sc["directions"]["zh-my"]["comet"])
        self.assertEqual(sc["directions"]["zh-my"]["comet_status"], "PARTIAL")
        self.assertEqual(sc["directions"]["zh-my"]["comet_observed_n"], 1)

    def test_truncation_and_eos_gate(self):
        r = run_scenario("truncated")
        d = r["decision"]
        self.assertEqual(d["outcome"], "HARD_CONSTRAINT_FAILED")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        pv = r["comparisons"][0]
        for direction in ("zh-my", "my-zh"):
            self.assertGreater(pv["directions"][direction]["candidate_metrics"]["length_cap_rate"], 0)
            self.assertLess(pv["directions"][direction]["candidate_metrics"]["eos_rate"], 1.0)

    def test_pending_semantics_never_adopted_even_with_higher_chrfpp(self):
        r = run_scenario("pending_semantics")
        d = r["decision"]
        self.assertEqual(d["outcome"], "PENDING_REVIEW")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        self.assertIn("SEMANTIC_PENDING_REVIEW", d["reasons"])
        self.assertEqual(d["adoption"], "NOT_DETERMINED")
        pv = r["comparisons"][0]
        self.assertGreater(pv["directions"]["zh-my"]["deltas"]["chrfpp"], 0)
        self.assertEqual(pv["directions"]["zh-my"]["candidate_semantic_status"], "PENDING_REVIEW")
        self.assertIs(d["semantic_review_complete"] if "semantic_review_complete" in d else d["gates"]["semantic_review_complete"], False)
        # 04C human adoption gate also refuses to adopt unreviewed comparisons:
        # verify via protocol-level fixed comparison receipt.
        from xmodel_ext.evaluation.lab import compare_with_protocol
        from xmodel_ext.evaluation.independent import make_fixture_runner
        pd = s_protocol("pending_semantics")
        b = fixture_bundle("std-pending_semantics")
        gen_b = make_fixture_runner("baseline")
        gen_c = make_fixture_runner("candidate_improved")
        ob = gen_b(b["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
        oc = gen_c(b["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
        labels_c = {x["id"]: "CLEAR" for x in b["rows"][:4]}
        sb = score_with_pd(pd, b, "a" * 64, ob, {x["id"]: "CLEAR" for x in b["rows"]})
        sc = score_with_pd(pd, b, "b" * 64, oc, labels_c)
        pair = compare_with_protocol(sb, sc, pd)
        self.assertFalse(pair["gate"]["passed"])
        with self.assertRaises(ValueError):
            human_adoption_decision(pair, choice="ADOPT_CANDIDATE", actor="human-reviewer", confirmed=True)

    def test_no_gain_retains_baseline(self):
        r = run_scenario("no_gain")
        d = r["decision"]
        self.assertEqual(d["outcome"], "NO_GAIN")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        self.assertEqual(d["retained_model_digest"], r["baseline_model_digest"])
        self.assertIsNone(d["recommended_model_digest"])
        # Measured zero delta is real 0.0, while unmeasured COMET elsewhere is None (distinct semantics).
        self.assertEqual(r["comparisons"][0]["directions"]["zh-my"]["deltas"]["chrfpp"], 0.0)

    def test_protocol_mismatch_incomparable_null_deltas_precomputed_and_override(self):
        r = run_scenario("protocol_mismatch")
        d = r["decision"]
        self.assertFalse(d["comparable"])
        self.assertEqual(d["outcome"], "INCOMPARABLE")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        self.assertIn("PROTOCOL_MISMATCH", d["reasons"])
        self.assertIn("DECODING_CONTROLS_MISMATCH", d["reasons"])
        self.assertIsNone(d["recommended_model_digest"])
        self.assertNotEqual(r["scorecards"][1]["protocol_digest"], r["protocol_digest"])
        self.assertFalse(r["scorecards"][1]["protocol_matches_request"])
        for dcell in r["comparisons"][0]["directions"].values():
            self.assertTrue(all(v is None for v in dcell["deltas"].values()))
        for dom_map in r["comparisons"][0]["domains"].values():
            for cell in dom_map.values():
                self.assertTrue(all(v is None for v in cell["deltas"].values()))

        # True precomputed Scored objects under two distinct protocols.
        pd1 = resolve_protocol(s_protocol("single_direction"))
        pd2 = resolve_protocol(s_protocol("single_direction", decoding={"batch_size": 8, "max_new_tokens": 64, "do_sample": False}))
        self.assertNotEqual(pd1.protocol_digest, pd2.protocol_digest)
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        outs_b = [dict(id=x["id"], text=x["target"][:-3] + " 略", status="EOS", eos_reached=True) for x in b["rows"]]
        outs_c = [dict(id=x["id"], text=x["target"], status="EOS", eos_reached=True) for x in b["rows"]]
        labels = {x["id"]: "CLEAR" for x in b["rows"]}
        s_b = score_with_pd(pd1, b, "a" * 64, outs_b, labels)
        s_c = score_with_pd(pd2, b, "b" * 64, outs_c, labels)
        rp = evaluate_model_refs([s_b, s_c], pd1, project_id=PID)
        self.assertEqual(rp["decision"]["outcome"], "INCOMPARABLE")
        self.assertFalse(rp["decision"]["comparable"])
        self.assertIn("PROTOCOL_MISMATCH", rp["decision"]["reasons"])
        self.assertTrue(all(v is None for v in rp["comparisons"][0]["directions"]["zh-my"]["deltas"].values()))

    def test_controls_tamper_and_comet_asset_mismatch(self):
        s = scenario("single_direction")
        pd = resolve_protocol(s["protocol"])
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        labels = {x["id"]: "CLEAR" for x in b["rows"]}
        outs_b = [dict(id=x["id"], text=x["target"][:-3] + " 略", status="EOS", eos_reached=True) for x in b["rows"]]
        outs_c = [dict(id=x["id"], text=x["target"], status="EOS", eos_reached=True) for x in b["rows"]]
        rb = score_with_pd(pd, b, "a" * 64, outs_b, labels).report
        rc = score_with_pd(pd, b, "b" * 64, outs_c, labels).report
        # Forged report claims same protocol_digest but different controls_digest.
        rc_tamper = json.loads(json.dumps(rc))
        rc_tamper["controls_digest"] = "0" * 64
        rt = evaluate_model_refs([{"score_report": rb}, {"score_report": rc_tamper}], pd, project_id=PID)
        self.assertFalse(rt["decision"]["comparable"])
        self.assertIn("DECODING_CONTROLS_MISMATCH", rt["decision"]["reasons"])

        # COMET measured with two different checkpoints (through actual score inputs) -> COMET_ASSET_MISMATCH.
        cs_b = {x["id"]: 0.7 for x in b["rows"]}
        cs_c = {x["id"]: 0.8 for x in b["rows"]}
        cb = score_with_pd(pd, b, "a" * 64, outs_b, labels, cs_b,
                           {"provenance": "LOCAL_COMET_OFFLINE", "asset_digest": "1" * 64, "model": "m1"}).report
        cc = score_with_pd(pd, b, "b" * 64, outs_c, labels, cs_c,
                           {"provenance": "LOCAL_COMET_OFFLINE", "asset_digest": "2" * 64, "model": "m2"}).report
        # Force provenance real_local_comet through direct score (evaluator-style inputs):
        rc2 = evaluate_model_refs([{"score_report": cb}, {"score_report": cc}], pd, project_id=PID)
        self.assertIn("COMET_ASSET_MISMATCH", rc2["decision"]["reasons"])
        self.assertFalse(rc2["decision"]["comparable"])
        self.assertIsNone(rc2["comparisons"][0]["directions"]["zh-my"]["deltas"]["comet"])

    def test_missing_predictions_stay_in_fixed_denominator_and_n_lie_incomparable(self):
        s = scenario("single_direction")
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        pd = s_protocol("single_direction")
        full_outs = [dict(id=x["id"], text=x["target"], status="EOS", eos_reached=True) for x in b["rows"]]
        missing_half = full_outs[::2]
        r = evaluate_model_refs(
            [
                {"model_digest": "a" * 64, "predictions": full_outs, "severe_labels": {x["id"]: "CLEAR" for x in b["rows"]}},
                {"model_digest": "b" * 64, "predictions": missing_half},
            ],
            pd, dataset=s["dataset"], project_id=PID)
        # Missing outputs still occupy fixed n=8 denominator (not skipped/cherry-picked).
        self.assertTrue(r["denominators"]["zh-my"]["consistent_n"])
        self.assertEqual(r["denominators"]["zh-my"]["expected_n"], len(b["rows"]))
        cand_dir = r["scorecards"][1]["directions"]["zh-my"]
        self.assertEqual(cand_dir["n"], len(b["rows"]))
        self.assertLess(cand_dir["semantic"]["completion_rate"], 1.0)
        self.assertEqual(r["decision"]["decision"], "RETAIN_BASELINE")

        # Precomputed report claiming smaller n and fewer rows -> DENOMINATOR_MISMATCH.
        sc_b = score_with_pd(pd, b, "a" * 64, full_outs, {x["id"]: "CLEAR" for x in b["rows"]}).report
        sc_c = score_with_pd(pd, b, "b" * 64, full_outs, {x["id"]: "CLEAR" for x in b["rows"]}).report
        half_ids = {x["id"] for x in b["rows"][::2]}
        sc_c["rows"] = [row for row in sc_c["rows"] if row["id"] in half_ids]
        sc_c["directions"]["zh-my"] = dict(sc_c["directions"]["zh-my"], n=len(half_ids))
        rn = evaluate_model_refs([sc_b, sc_c], pd, project_id=PID)
        self.assertEqual(rn["decision"]["outcome"], "INCOMPARABLE")
        self.assertIn("DENOMINATOR_MISMATCH", rn["decision"]["reasons"])
        self.assertTrue(all(v is None for v in rn["comparisons"][0]["directions"]["zh-my"]["deltas"].values()))

    def test_missing_required_direction_and_role_report_only(self):
        # Protocol requires both directions, dataset only zh-my -> MISSING_DIRECTION, non-promoting.
        s_one = scenario("single_direction")
        b_one = fixture_bundle("std-single_direction", directions=("zh-my",))
        from xmodel_ext.evaluation.independent import make_eval_protocol
        pd_req2 = make_eval_protocol(PID, directions=("zh-my", "my-zh"), references={})
        rows_one = b_one["rows"]
        from xmodel_ext.evaluation.independent import make_dataset_bundle
        rb = make_dataset_bundle(rows_one, role="DEV_SELECTION", namespace=NS)
        r = evaluate_model_refs(
            [{"profile": "baseline", "model_digest": "a" * 64}, {"profile": "candidate_improved", "model_digest": "b" * 64}],
            pd_req2, dataset={"rows": rows_one, "role": "DEV_SELECTION", "namespace": NS}, project_id=PID)
        self.assertEqual(r["decision"]["outcome"], "MISSING_DIRECTION")
        self.assertEqual(r["decision"]["decision"], "RETAIN_BASELINE")

        # INDEPENDENT_EVAL and RETENTION roles never emit candidate recommendation.
        for role in ("INDEPENDENT_EVAL", "RETENTION"):
            pd_role = make_eval_protocol(PID, role=role, directions=("zh-my",), references={})
            b_role = fixture_bundle("role-" + role, role=role, directions=("zh-my",))
            br = evaluate_model_refs(
                [{"profile": "baseline", "model_digest": "a" * 64},
                 {"profile": "candidate_improved", "model_digest": "b" * 64}],
                pd_role, dataset={"fixture": "role-" + role, "role": role, "directions": ["zh-my"]},
                fixture_comet=True, project_id=PID)
            self.assertEqual(br["decision"]["role"], role)
            self.assertIs(br["decision"]["selection_permitted"], False)
            self.assertNotEqual(br["decision"]["decision"], "RECOMMEND_CANDIDATE")
            self.assertEqual(br["decision"]["decision"], "RETAIN_BASELINE")
            self.assertIn(role + "_REPORT_ONLY", br["decision"]["reasons"])
            self.assertEqual(br["boundaries"]["real_gpu"], "NOT_RUN")

    def test_fit_holdout_test_and_application_pin_and_lineage_rejected(self):
        pd = s_protocol("single_direction")
        # 1) FIT role dataset rejected before scoring.
        with self.assertRaises(ValueError):
            evaluate_model_refs(
                [{"profile": "baseline"}, {"profile": "candidate_improved"}], pd,
                dataset={"fixture": "fit-try", "role": "FIT", "directions": ["zh-my"]}, project_id=PID)
        # 2) split=holdout / split=test rows rejected.
        for sp in ("holdout", "test", "TEST"):
            with self.assertRaises(ValueError):
                make_dataset_bundle(
                    [{"id": "r1", "group": "g1", "role": "DEV_SELECTION", "split": sp,
                      "direction": "zh-my", "source": "s", "target": "t"}], role="DEV_SELECTION")
        # 3) holdout/test file path rejected BEFORE calling path_loader.
        for bad_name in ("holdout.jsonl", "dev_holdout_2026.jsonl", "test.jsonl", "unit-test-01.jsonl"):
            called = []
            with self.assertRaises(ValueError):
                evaluate_model_refs(
                    [{"profile": "baseline"}, {"profile": "candidate_improved"}], pd,
                    dataset={"path": "/approved/" + bad_name},
                    path_loader=lambda p: called.append(p) or [], project_id=PID)
            self.assertEqual(called, [], bad_name)
        # 4) FIT lineage overlap fails closed.
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        with self.assertRaises(ValueError) as cm:
            evaluate_model_refs(
                [{"profile": "baseline"}, {"profile": "candidate_improved"}], pd,
                dataset={"fixture": "std-single_direction", "directions": ["zh-my"]},
                fit_lineage={"group_ids": [b["rows"][0]["group"]]}, project_id=PID)
        self.assertEqual(getattr(cm.exception, "code", None), "FIT_EVAL_OVERLAP")
        # 5) Application namespace without pinned references rejected.
        with self.assertRaises(ValueError):
            evaluate_model_refs(
                [{"profile": "baseline"}, {"profile": "candidate_improved"}],
                make_eval_protocol(PID, directions=("zh-my",), references={}),
                dataset={"fixture": "app-unpinned", "role": "DEV_SELECTION", "namespace": "application",
                         "directions": ["zh-my"]}, project_id=PID)
        # 6) Role mismatch dataset vs protocol preflight -> REJECTED scorecards, INCOMPARABLE, no scoring.
        pd_ind = make_eval_protocol(PID, role="INDEPENDENT_EVAL", directions=("zh-my",), references={})
        rr = evaluate_model_refs(
            [{"profile": "baseline", "model_digest": "a" * 64}, {"profile": "candidate_improved", "model_digest": "b" * 64}],
            pd_ind, dataset={"fixture": "ds-dev", "role": "DEV_SELECTION", "directions": ["zh-my"]},
            project_id=PID)
        self.assertEqual(rr["decision"]["outcome"], "INCOMPARABLE")
        self.assertIn("ROLE_MISMATCH", rr["decision"]["reasons"])
        for sc in rr["scorecards"]:
            self.assertEqual(sc["status"], "REJECTED")
            self.assertIsNone(sc["directions"]["zh-my"]["chrfpp"])

    def test_role_mismatch_protocol_across_arms_and_domain_slices(self):
        r = run_scenario("bidirectional_improve")
        self.assertTrue(r["scorecards"][0]["domains"]["zh-my"])
        for d in ("zh-my", "my-zh"):
            ds = r["scorecards"][0]["domains"][d]
            self.assertGreaterEqual(sum(cell["n"] for cell in ds.values()), ds.get("medical", {}).get("n", 0))
            for dom, cell in ds.items():
                self.assertIn("chrfpp", cell)
                self.assertIn("comet", cell)
                self.assertIn("semantic", cell)
                self.assertIn("performance", cell)
                self.assertIsNotNone(cell["row_ids_digest"])

    def test_offline_comet_evaluator_and_static_spoof_guard(self):
        s = scenario("single_direction")
        b = fixture_bundle("std-single_direction", directions=("zh-my",))

        def fake_local_comet(srcs, hyps, refs, spec):
            self.assertEqual(len(srcs), len(refs))
            return {"scores": [0.6 + 0.3 * (h == r) for h, r in zip(hyps, refs)],
                    "model": "offline-test-comet", "asset_digest": "3" * 64, "version": "1",
                    "provenance": "LOCAL_COMET_OFFLINE", "real_local_comet": True}

        r = evaluate_model_refs(s["model_refs"], s["protocol"], dataset=s["dataset"],
                                comet_evaluator=fake_local_comet, project_id=PID)
        self.assertEqual(r["boundaries"]["real_comet"], "EXECUTED_LOCAL_OFFLINE")
        self.assertEqual(r["scorecards"][1]["directions"]["zh-my"]["comet_provenance"], "LOCAL_COMET_OFFLINE")
        self.assertIs(r["scorecards"][1]["directions"]["zh-my"]["real_local_comet"], True)

        # Static caller map spoofing LOCAL_COMET_OFFLINE provenance is downgraded.
        rs = evaluate_model_refs(
            [{"profile": "baseline", "model_digest": "a" * 64},
             {"profile": "candidate_improved", "model_digest": "b" * 64,
              "comet_scores": {x["id"]: 0.9 for x in b["rows"]},
              "comet_info": {"provenance": "LOCAL_COMET_OFFLINE"}}],
            s["protocol"], dataset=s["dataset"], project_id=PID)
        self.assertEqual(rs["boundaries"]["real_comet"], "NOT_RUN")
        self.assertIs(rs["scorecards"][1]["directions"]["zh-my"]["real_local_comet"], False)


class BatchAndServiceTests(unittest.TestCase):
    def test_batch_1_4_8_eos_controls_comet_facts_and_item_results(self):
        r = run_scenario("batch_parity")
        self.assertEqual(r["decision"]["decision"], "RECOMMEND_CANDIDATE")
        for sc in r["scorecards"]:
            bb = sc["batch_benchmark"]
            self.assertIsNotNone(bb)
            self.assertEqual(bb["tested_batch_sizes"], [1, 4, 8])
            self.assertEqual(bb["selected_batch_size"], 4)
            self.assertIs(bb["fallback_applied"], False)
            self.assertIs(bb["batch_anomaly"], False)
            self.assertEqual(bb["protocol_batch_resolution"]["batch_size"], 4)
            for run in bb["runs"]:
                self.assertEqual(run["eos_count"], run["n"])
                self.assertEqual(run["eos_rate"], 1.0)
                self.assertEqual(run["length_cap_count"], 0)
                self.assertIs(run["performance"]["real_gpu"], False)
                self.assertIsNone(run["performance"]["peak_vram_bytes"])
                for phase in ("load_ms", "generation_ms", "persist_ms", "score_ms", "end_to_end_ms"):
                    self.assertIn(phase, run["performance"])
                self.assertIsNotNone(run["performance"]["sentences_per_s"])
                self.assertEqual(len(run["item_results"]), run["n"])
                self.assertTrue(all(len(x["output_sha256"]) == 64 and "text" not in x for x in run["item_results"]))
                comp = run["comparison_vs_batch1"]
                if run["batch_size"] == 1:
                    self.assertIsNone(comp)
                else:
                    self.assertTrue(comp["equivalent"], comp["reasons"])
                    self.assertIs(comp["eos"]["match"], True)
                    self.assertIs(comp["truncation"]["match"], True)
                    self.assertIs(comp["repetition_penalty"]["match"], True)
                    self.assertEqual(comp["repetition_penalty"]["baseline"], 1.0)
                    self.assertIs(comp["chrfpp"]["match"], True)
                    self.assertIs(comp["facts"]["match"], True)
                    self.assertIs(comp["comet"]["match"], True)
        # Explicit 16 opt-in tested when requested (#100: 16 only if explicitly included).
        r16 = run_scenario("batch_parity", batch_sizes=[1, 4, 8, 16])
        self.assertEqual(r16["scorecards"][0]["batch_benchmark"]["tested_batch_sizes"], [1, 4, 8, 16])

    def test_batch_anomaly_fallback_to_1_and_baseline_unaffected(self):
        r = run_scenario("batch_anomaly")
        b_sc, c_sc = r["scorecards"][0], r["scorecards"][1]
        self.assertIs(b_sc["batch_benchmark"]["fallback_applied"], False)
        self.assertEqual(b_sc["batch_benchmark"]["selected_batch_size"], 4)
        bb = c_sc["batch_benchmark"]
        self.assertIs(bb["batch_anomaly"], True)
        self.assertIs(bb["fallback_applied"], True)
        self.assertEqual(bb["selected_batch_size"], 1)
        self.assertEqual(bb["effective_batch_size"], 1)
        self.assertEqual(bb["fallback_batch_size"], 1)
        self.assertEqual(bb["fallback_reason"], "BATCH_ANOMALY_FALLBACK_TO_1")
        self.assertEqual(bb["protocol_batch_resolution"]["batch_size"], 1)
        self.assertEqual(c_sc["batch_execution"]["selected_batch_size"], 1)
        self.assertIs(c_sc["batch_execution"]["batch_fallback_applied"], True)
        for run in bb["runs"]:
            if run["batch_size"] > 1:
                self.assertIs(run["comparison_vs_batch1"]["equivalent"], False)
                self.assertIn("BATCH_EOS_DIFF", run["comparison_vs_batch1"]["reasons"])
                self.assertIn("BATCH_TRUNCATION_DIFF", run["comparison_vs_batch1"]["reasons"])
        # Batch-1 fallback chosen run still has full EOS and n denominator.
        self.assertEqual(c_sc["directions"]["zh-my"]["performance"]["eos_rate"], 1.0)
        self.assertIn("BATCH_EOS_DIFF", bb["reasons"])

    def test_batch_runtime_exception_recovers_at_1_and_budget_controls(self):
        s = scenario("batch_parity")
        refs = [dict(s["model_refs"][0]),
                {"kind": "fixture_model", "profile": "candidate_batch_runtime_error", "label": "批量抛错候选"}]
        r = evaluate_model_refs(refs, s["protocol"], dataset=s["dataset"], benchmark=True,
                                fixture_comet=True, project_id=PID)
        cbb = r["scorecards"][1]["batch_benchmark"]
        self.assertIs(cbb["batch_anomaly"], True)
        self.assertIs(cbb["fallback_applied"], True)
        self.assertEqual(cbb["selected_batch_size"], 1)
        # Final scored outputs come from clean batch 1 (all complete, reviewed).
        self.assertEqual(r["scorecards"][1]["directions"]["zh-my"]["performance"]["completion_rate"], 1.0)
        self.assertTrue(any(
            "BATCH_EXCEPTION:RuntimeError" in (e["reasons"] or [])
            for run in cbb["runs"] for e in run["execution"]["batch_anomalies"]
        ))

        # Non-benchmark single run also re-runs full batch 1 when chunk fallback fired.
        r_single = evaluate_model_refs(refs, s["protocol"], dataset=s["dataset"], benchmark=False,
                                       fixture_comet=False, project_id=PID)
        be = r_single["scorecards"][1]["batch_execution"]
        self.assertIs(be["batch_fallback_applied"], True)
        self.assertEqual(be["effective_batch_size"], 1)
        self.assertEqual(r_single["scorecards"][1]["directions"]["zh-my"]["performance"]["completion_rate"], 1.0)

    def test_repetition_penalty_drift_and_budget_violation_detected(self):
        b = fixture_bundle("batch-ctrl", directions=("zh-my",), per_dir=8)
        controls = {"max_new_tokens": 8, "do_sample": False, "repetition_penalty": 1.0, "eos_token_id": 2}

        def bad_penalty(chunk, ctx):
            items = [{"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True,
                      "generated_tokens": 4} for r in chunk]
            ac = {"max_new_tokens": ctx["max_new_tokens"], "do_sample": False, "repetition_penalty": 3.0}
            return {"items": items, "actual_controls": ac}

        out = generate_batched(b["rows"], 4, bad_penalty, controls=controls)
        self.assertIs(out["execution"]["actual_controls_match"], False)
        self.assertTrue(any("DECODING_CONTROL_DRIFT" in a["reasons"] for a in out["execution"]["batch_anomalies"]))

        # Budget overrun (> max_new_tokens) at batch>1 is treated as batch anomaly and retried at 1.
        def over_budget(chunk, ctx):
            gt = ctx["max_new_tokens"] + 5 if ctx["batch_size"] > 1 else 4
            return [{"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True,
                     "generated_tokens": gt} for r in chunk]

        ob = generate_batched(b["rows"], 4, over_budget, controls=controls)
        self.assertIs(ob["execution"]["fallback_applied"], True)
        self.assertTrue(any("BATCH_BUDGET_EXCEEDED" in a["reasons"] for a in ob["execution"]["batch_anomalies"]))

    def test_generate_batched_resume_and_per_item_persistence(self):
        b = fixture_bundle("resume-fix", directions=("zh-my",), per_dir=8)
        controls = {"max_new_tokens": 16, "do_sample": False, "repetition_penalty": 1.0}
        calls = []

        def partial_fail(chunk, ctx):
            calls.append([r["id"] for r in chunk])
            if ctx["batch_size"] > 1:
                raise RuntimeError("kill batch worker")
            return [{"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True,
                     "generated_tokens": 5} for r in chunk]

        full1 = generate_batched(b["rows"], 1, lambda ch, cx: [
            {"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True, "generated_tokens": 5}
            for r in ch], controls=controls)
        half_ckpt = dict(list(full1["checkpoint"].items())[:len(b["rows"]) // 2])
        calls.clear()
        resumed = generate_batched(b["rows"], 4, partial_fail, controls=controls, checkpoint=half_ckpt)
        self.assertEqual(resumed["execution"]["resumed_item_count"], len(half_ckpt))
        seen_ids = sorted(x for batch_ids in calls for x in batch_ids)
        # Batch-4 attempts only remaining ids; resumed half never regenerated.
        resumed_ids = set(half_ckpt)
        self.assertTrue(resumed_ids.isdisjoint(seen_ids))

        # Service-level SQLite per-item checkpoint persistence and cross-request resume.
        td = tempfile.mkdtemp(prefix="08a-ckpt-test-")
        ps = None
        try:
            import shutil
            ps = EvaluationProtocolStore(str(Path(td) / "p.sqlite3"))
            svc = IndependentEvaluationService(str(Path(td) / "eval"), protocol_store=ps)
            s = scenario("batch_parity")
            r1 = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                              dataset=s["dataset"], benchmark=True, fixture_comet=True)
            self.assertGreater(svc.count_persisted_batch_items(PID), 0)
            r2 = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                              dataset=s["dataset"], benchmark=True, fixture_comet=True)
            for sc in r2["scorecards"]:
                bb = sc["batch_benchmark"]
                for run in bb["runs"]:
                    self.assertEqual(run["execution"]["resumed_item_count"], run["n"])
                    self.assertEqual(run["execution"]["attempted_item_count"], 0)
            # Pure metrics and selection decision are identical across resumed run (timing excluded from decision).
            self.assertEqual(r1["decision"]["decision_digest"], r2["decision"]["decision_digest"])
            self.assertEqual(r1["scorecards"][1]["directions"]["zh-my"]["chrfpp"],
                             r2["scorecards"][1]["directions"]["zh-my"]["chrfpp"])
        finally:
            if ps is not None:
                ps.close()
            import shutil
            shutil.rmtree(td, ignore_errors=True)
        self.assertFalse(Path(td).exists())

    def test_service_pure_model_library_and_node_instance_sharing(self):
        td = tempfile.mkdtemp(prefix="08a-share-test-")
        try:
            svc = IndependentEvaluationService(str(Path(td) / "eval"))
            s = scenario("bidirectional_improve")
            a = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                             dataset=s["dataset"], fixture_comet=True, persist=False)
            b = svc.evaluate(PID, modelRefs=s["model_refs"], protocol=s["protocol"],
                             dataset=s["dataset"], fixture_comet=True, persist=False)
            self.assertEqual(a["decision"]["decision_digest"], b["decision"]["decision_digest"])
            self.assertEqual([x["scorecard_digest"] for x in a["scorecards"]],
                             [x["scorecard_digest"] for x in b["scorecards"]])
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)

    def test_data_evolution_bridge_no_fit_feedback_and_lineage(self):
        from xmodel_ext.contracts import MatchedBudgetPlan, TrainingReceipt
        from xmodel_ext.evaluation.data_evolution import select_data_evolution_models
        from xmodel_ext.evaluation.independent import fixture_default_protocol
        pd = fixture_default_protocol(PID)
        b = fixture_bundle("std", role="DEV_SELECTION")
        s = scenario("bidirectional_improve")
        controls = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "b" * 64, "c" * 64, "d" * 64, "e" * 64, digest(controls))
        from xmodel_ext.contracts import record_identity
        bid = record_identity(budget)
        j_ref, c_ref = "1" * 64, "2" * 64
        tr_j = TrainingReceipt(NS, bid, "b" * 64, "3" * 64, j_ref, 4, 128, 7)
        tr_c = TrainingReceipt(NS, bid, "b" * 64, "4" * 64, c_ref, 4, 128, 7)
        # Build arms on J/C profiles using the std bundle from fixture_default_protocol.
        arms = [
            {"arm_id": "J", "label": "J", "profile": "baseline", "training": tr_j},
            {"arm_id": "C25", "label": "C25", "profile": "candidate_improved", "training": tr_c},
        ]
        out = select_data_evolution_models(
            arms, pd, baseline="J", dataset={"fixture": "std", "role": "DEV_SELECTION"}, project_id=PID)
        self.assertEqual(out["feedback"]["state"], "HOLD")
        self.assertEqual(out["feedback"]["requests"], [])
        self.assertIs(out["training_authorized"], False)
        self.assertEqual(out["decision"]["decision"], "RECOMMEND_CANDIDATE")
        self.assertEqual(out["decision"]["adoption"], "NOT_DETERMINED")
        self.assertEqual(out["scorecards"][0]["model_digest"], j_ref)
        self.assertEqual(out["scorecards"][1]["model_digest"], c_ref)

        # Wrong explicit model_digest against TrainingReceipt -> lineage fail-closed.
        bad_arms = [
            dict(arms[0]),
            {**arms[1], "model_digest": "5" * 64},
        ]
        bad = select_data_evolution_models(
            bad_arms, pd, baseline="J", dataset={"fixture": "std", "role": "DEV_SELECTION"}, project_id=PID)
        self.assertEqual(bad["decision"]["outcome"], "INCOMPARABLE")
        self.assertEqual(bad["decision"]["decision"], "RETAIN_BASELINE")
        self.assertFalse(bad["decision"]["metric_recommended"])


    def test_extra_prediction_ids_outside_reference_set_rejected_not_intersected(self):
        pd = s_protocol("single_direction")
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        outs = [dict(id=x["id"], text=x["target"], status="EOS", eos_reached=True) for x in b["rows"]]
        outs.append(dict(id="foreign-row-not-in-reference", text="foreign", status="EOS", eos_reached=True))
        with self.assertRaises(ValueError):
            evaluate_model_refs(
                [{"model_digest": "a" * 64, "predictions": outs}],
                pd, dataset={"fixture": "std-single_direction", "directions": ["zh-my"]}, project_id=PID)


    def test_benchmark_grid_restricted_to_1_4_8_plus_explicit_16(self):
        s = scenario("batch_parity")
        for bad in ([3], [7], [512], [2], [1, 5], [1, "4"], [True]):
            with self.subTest(grid=bad):
                with self.assertRaises(ValueError) as cm:
                    evaluate_model_refs(s["model_refs"], s["protocol"], dataset=s["dataset"],
                                        benchmark=True, batch_sizes=bad, project_id=PID)
                self.assertEqual(getattr(cm.exception, "code", None), "INVALID_BATCH_SIZE")
        # Grid rejects 2, but protocol decoding.batch_size=2 is a distinct configured reference evaluated explicitly.
        pd2 = s_protocol("batch_parity", decoding={
            "batch_size": 2, "max_new_tokens": 64, "do_sample": False, "repetition_penalty": 1.0})
        r2 = evaluate_model_refs(s["model_refs"], pd2, dataset=s["dataset"], benchmark=True, project_id=PID)
        self.assertEqual(r2["scorecards"][0]["batch_benchmark"]["tested_batch_sizes"], [1, 2, 4, 8])

    def test_checkpoint_output_schema_validated_before_resume(self):
        b = fixture_bundle("ckpt-schema", directions=("zh-my",), per_dir=8)
        controls = {"max_new_tokens": 16, "do_sample": False, "repetition_penalty": 1.0}

        def clean(chunk, ctx):
            return [{"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True,
                     "generated_tokens": 5} for r in chunk]

        base = generate_batched(b["rows"], 1, clean, controls=controls)["checkpoint"]
        items = list(base.items())
        corrupt_variants = [
            {}, {"id": items[0][0], "text": 123, "status": "EOS"},
            {"id": "wrong-id", "text": "x", "status": "EOS"},
            {"id": items[1][0], "text": "x", "status": "NOT_A_STATUS"},
        ]
        bad_ckpt = {}
        for i, (rid, entry) in enumerate(items):
            row_digest = entry["row_digest"]
            if i < 4:
                bad_ckpt[rid] = {"row_digest": row_digest, "output": corrupt_variants[i]}
            elif i == 4:
                bad_ckpt[rid] = {"row_digest": row_digest, "output": "not-a-dict"}
            else:
                bad_ckpt[rid] = entry  # 11 valid entries remain resumable
        # Also include 2 valid entries only on rows 5,6 -> compute exact expected resumed count dynamically.
        bad_ckpt = {rid: e for rid, e in bad_ckpt.items()}
        expected_resumed = len(items) - 5
        seen_chunk_sizes = []

        def counting(chunk, ctx):
            seen_chunk_sizes.append([r["id"] for r in chunk])
            return clean(chunk, ctx)

        out = generate_batched(b["rows"], 1, counting, controls=controls, checkpoint=bad_ckpt)
        self.assertEqual(out["execution"]["resumed_item_count"], expected_resumed)
        executed_ids = {i for batch in seen_chunk_sizes for i in batch}
        self.assertEqual(len(executed_ids), len(b["rows"]) - expected_resumed)
        for o in out["outputs"]:
            self.assertIsInstance(o["text"], str)
            self.assertTrue(o["text"].strip())
            self.assertEqual(o["status"], "EOS")

    def test_request_key_integrity_race_maps_to_conflict_or_replay_not_500(self):
        import json as _json
        import sqlite3 as _sqlite3
        from xmodel_ext.evaluation.independent import (
            IndependentEvaluationService as _S, _fingerprintable,
        )
        from xmodel_ext.workflow.state import StateConflict

        s = scenario("single_direction")
        with tempfile.TemporaryDirectory() as td:
            svc = _S(str(Path(td) / "eval"))
            db_path_str = str(svc.db_path)

            def run_case(rk, mode):
                def inject_row(r, o):
                    if not getattr(inject_row, "_done", False):
                        inject_row._done = True
                        # Exact kwargs captured by **options in svc.evaluate:
                        options_dict = {"dataset": s["dataset"],
                                        "domain_rules": {"race_injector": inject_row}}
                        fp = digest(_fingerprintable({
                            "project_id": PID, "model_refs": s["model_refs"],
                            "protocol": s["protocol"], "options": options_dict,
                        }))
                        from contextlib import closing as _closing
                        with _closing(_sqlite3.connect(db_path_str, timeout=30.0)) as db, db:
                            db.execute(
                                "INSERT INTO independent_eval_runs"
                                "(evaluation_id, project_id, created_at, protocol_digest, request_key, request_digest, "
                                "result_json, decision_digest, outcome, decision) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                ("ie-race-winner-" + mode, PID, "2026-12-26T00:00:00+00:00", "e" * 64, rk,
                                 fp if mode == "same" else ("0" * 64),
                                 _json.dumps({"evaluation_id": "ie-race-winner-" + mode}), "d" * 64,
                                 "NO_GAIN", "RETAIN_BASELINE"))
                    return False

                try:
                    res = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                                       dataset=s["dataset"], domain_rules={"race_injector": inject_row},
                                       request_key=rk)
                except StateConflict as exc:
                    return ("CONFLICT", type(exc).__name__)
                return ("OK", res.get("evaluation_id"), res.get("replayed"))

            # Same digest concurrent insert hits sqlite IntegrityError then replays winner (no 500).
            r_same = run_case("rk-race-same", "same")
            self.assertEqual(r_same, ("OK", "ie-race-winner-same", True))
            # Divergent concurrent insert -> StateConflict (HTTP 409 via existing handler), never IntegrityError/500.
            r_diff = run_case("rk-race-diff", "diff")
            self.assertEqual(r_diff, ("CONFLICT", "StateConflict"))

    def test_request_key_fingerprint_callable_and_fail_closed_no_write(self):
        from unittest import mock
        from xmodel_ext.contracts.recipe import FieldError
        from xmodel_ext.workflow.state import StateConflict
        from xmodel_ext.evaluation.independent import IndependentEvaluationService as _S

        with tempfile.TemporaryDirectory() as td:
            svc = _S(str(Path(td) / "eval"))
            s = scenario("single_direction")
            fn_a = lambda r, o: False  # noqa: E731

            r1 = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                              dataset=s["dataset"], domain_rules={"custom_rule": fn_a},
                              request_key="rk-fp-callable")
            r2 = svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                              dataset=s["dataset"], domain_rules={"custom_rule": fn_a},
                              request_key="rk-fp-callable")
            self.assertIs(r2["replayed"], True)
            self.assertEqual(r1["evaluation_id"], r2["evaluation_id"])
            with self.assertRaises(StateConflict):
                svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                             dataset=s["dataset"], domain_rules={"custom_rule2": lambda r, o: True},
                             request_key="rk-fp-callable")

            before = len(svc.list_runs(PID, limit=100)["items"])
            with mock.patch("xmodel_ext.evaluation.independent._fingerprintable",
                            side_effect=RuntimeError("forced fingerprint failure")):
                with self.assertRaises(FieldError) as cm:
                    svc.evaluate(PID, model_refs=s["model_refs"], protocol=s["protocol"],
                                 dataset=s["dataset"], request_key="rk-fp-forced-fail")
            self.assertEqual(cm.exception.code, "REQUEST_FINGERPRINT_FAILED")
            after = len(svc.list_runs(PID, limit=100)["items"])
            self.assertEqual(before, after, "fingerprint failure must never write a partial row")

    def test_semantic_degraded_scenario_blocks_candidate_despite_chrfpp_gain(self):
        from xmodel_ext.evaluation.independent import scenario_catalog as _cat
        self.assertEqual(len(_cat(PID)), 13)
        r = run_scenario("semantic_degraded")
        d = r["decision"]
        self.assertEqual(d["outcome"], "HARD_CONSTRAINT_FAILED")
        self.assertEqual(d["decision"], "RETAIN_BASELINE")
        self.assertIn("SEMANTIC_DEGRADED", d["reasons"])
        self.assertIsNone(d["recommended_model_digest"])
        pv = r["comparisons"][0]
        self.assertGreater(pv["directions"]["zh-my"]["deltas"]["chrfpp"], 0)
        self.assertEqual(pv["directions"]["zh-my"]["candidate_semantic_status"], "DEGRADED")
