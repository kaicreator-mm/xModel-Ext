"""T07A six-direction scoped evaluation contract tests.

Pure CPU metric/plumbing checks on declared synthetic reference strings. Exact
reference hypotheses are used only to verify metric recomputation and denominators,
never as quality evidence or model capability claims.
"""
import hashlib
import unittest

from xmodel_ext.contracts import (
    DatasetManifest, EvaluationReport, MatchedBudgetPlan, TrainingReceipt,
    canonical, digest, loads, record_identity,
)
from xmodel_ext.contracts.directional import DirectionSetContract
from xmodel_ext.evaluation.directional import (
    Scored, _comparable, compare, protocol_for, reference_complete, score,
    score_directional,
)
from xmodel_ext.evaluation.data_evolution import compare_data_arms
from xmodel_ext.evaluation.lab import compare_pair, feedback_requests, next_candidate_version_request

NS = "engineering_fixture"
H = "a" * 64
B = "b" * 64
C = "c" * 64
T_TEACHER = "f" * 64
REF_ART = "d" * 64
CAND_ART = "e" * 64
VIEWS = {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
         "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
         "RETENTION": "RETENTION_ONLY"}
PROTO_SPEC = {"metric": "chrfpp", "decoding": "greedy", "fixture": "t07a-six-direction"}
CONTROLS = {"max_new_tokens": 32, "do_sample": False}
TRAIN_CONTROLS = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}


def make_rows(directions, role="DEV_SELECTION", per_dir=2, prefix="r"):
    rows = []
    i = 0
    for d in directions:
        for k in range(per_dir):
            rows.append({"id": f"{prefix}-{i}", "group": f"{d}-fam-{k % 2}",
                         "role": role, "direction": d,
                         "source": f"{d} source {i} 中文文本",
                         "target": f"{d} reference {i} မြန်မာ"})
            i += 1
    return rows


def manifest_for(rows, source_digest=H):
    role = rows[0]["role"]
    md = digest({"namespace": NS, "role": role, "view": VIEWS[role],
                 "source": source_digest, "rows": rows})
    return DatasetManifest(md, role, VIEWS[role], NS)


def complete_outputs(rows, texts=None):
    return [{"id": r["id"], "text": (texts[i] if texts is not None else r["target"]),
             "status": "COMPLETE"} for i, r in enumerate(rows)]


def clear_labels(rows):
    return {r["id"]: "CLEAR" for r in rows}


def run_scoped(rows, outputs, model, contract, *, role=None, labels=None, resamples=40):
    manifest = manifest_for(rows)
    role = role or rows[0]["role"]
    protocol = protocol_for(role, PROTO_SPEC)
    return score(manifest, rows, H, protocol, model, outputs, route_digest=H,
                 controls=CONTROLS, severe_labels=labels if labels is not None else clear_labels(rows),
                 family_resamples=resamples, direction_contract=contract)


def run_directional(rows, outputs, model, contract, *, role=None):
    role = role or rows[0]["role"]
    return score_directional(manifest_for(rows), rows, H, protocol_for(role, PROTO_SPEC),
                             model, outputs, contract=contract, route_digest=H,
                             controls=CONTROLS, severe_labels=clear_labels(rows),
                             family_resamples=40)


def run_legacy(rows, model=B):
    protocol = protocol_for("DEV_SELECTION", PROTO_SPEC)
    return score(manifest_for(rows), rows, H, protocol, model, complete_outputs(rows),
                 route_digest=H, controls=CONTROLS, severe_labels=clear_labels(rows),
                 family_resamples=40)


def resign_score(scored, mutate):
    report = loads(scored.report_json)
    mutate(report)
    raw = canonical(report).decode()
    rc = scored.receipt
    receipt = EvaluationReport(rc.namespace, rc.role, rc.protocol_digest, rc.model_digest,
                               rc.manifest_digest, digest(report))
    return Scored(receipt, raw)


class DirectionalSixScoreTests(unittest.TestCase):
    def setUp(self):
        self.c = DirectionSetContract("my")
        self.dirs = list(self.c.directions)

    def test_all_six_directions_scored_under_explicit_contract(self):
        rows = make_rows(self.dirs, per_dir=2)
        s = run_scoped(rows, complete_outputs(rows), B, self.c)
        self.assertEqual(set(s.report["directions"]), set(self.dirs))
        self.assertEqual(s.report["direction_contract_digest"], self.c.contract_digest)
        self.assertEqual(s.report["missing_directions"], [])
        self.assertTrue(s.report["direction_coverage_complete"])
        self.assertFalse(s.report["training_authorized"])
        for d in self.dirs:
            m = s.report["directions"][d]
            self.assertEqual(m["n"], 2)
            self.assertEqual(m["family_count"], 2)
            self.assertAlmostEqual(m["strict_chrfpp"], 100.0)
            self.assertTrue(reference_complete(m))
        # Direct score(..., direction_contract=...) and score_directional agree.
        s2 = run_directional(rows, complete_outputs(rows), B, self.c)
        self.assertEqual(s.report, s2.report)

    def test_legacy_score_rejects_non_legacy_directions_and_stays_unchanged(self):
        legacy_rows = make_rows(["zh-my", "my-zh"], per_dir=2)
        s_default = run_legacy(legacy_rows)
        manifest = manifest_for(legacy_rows)
        protocol = protocol_for("DEV_SELECTION", PROTO_SPEC)
        s_none = score(manifest, legacy_rows, H, protocol, B, complete_outputs(legacy_rows),
                       route_digest=H, controls=CONTROLS, severe_labels=clear_labels(legacy_rows),
                       family_resamples=40, direction_contract=None)
        self.assertEqual(s_default.report, s_none.report)
        self.assertEqual(s_default.receipt.result_digest, s_none.receipt.result_digest)
        self.assertNotIn("direction_contract_digest", s_none.report)

        non_legacy_rows = make_rows(["zh-en", "en-zh"], per_dir=1)
        with self.assertRaises(ValueError):
            score(manifest_for(non_legacy_rows), non_legacy_rows, H, protocol, B,
                  complete_outputs(non_legacy_rows), route_digest=H, controls=CONTROLS)

    def test_missing_outputs_and_missing_eval_direction_gaps(self):
        c = DirectionSetContract("vi")
        rows = make_rows(c.directions, per_dir=2)
        omit_id = next(r["id"] for r in rows if r["direction"] == "en-vi")
        outs = [o for o in complete_outputs(rows) if o["id"] != omit_id]
        s = run_scoped(rows, outs, B, c)
        self.assertEqual(s.report["directions"]["en-vi"]["n"], 2)
        self.assertEqual(s.report["directions"]["en-vi"]["complete"], 1)
        self.assertEqual(s.report["directions"]["en-vi"]["status_counts"].get("MISSING"), 1)
        self.assertLess(s.report["directions"]["en-vi"]["strict_chrfpp"], 100.0)
        self.assertAlmostEqual(s.report["directions"]["zh-vi"]["strict_chrfpp"], 100.0)

        partial_rows = [r for r in rows if r["direction"] != "en-vi"]
        s_partial = run_scoped(partial_rows, complete_outputs(partial_rows), B, c)
        self.assertEqual(s_partial.report["missing_directions"], ["en-vi"])
        self.assertFalse(s_partial.report["direction_coverage_complete"])
        self.assertNotIn("en-vi", s_partial.report["directions"])

        wrong_c = DirectionSetContract("th")
        with self.assertRaises(ValueError):
            run_scoped(rows[:2], complete_outputs(rows[:2]), B, wrong_c)

    def test_comparability_binds_contract_and_full_direction_set(self):
        rows = make_rows(self.dirs, per_dir=2)
        b = run_scoped(rows, complete_outputs(rows, [t + "尾" for t in [r["target"] for r in rows]]),
                       B, self.c)
        cand = run_scoped(rows, complete_outputs(rows), C, self.c)
        pair = compare_pair(b, cand, baseline_asset={"model_digest": B},
                            candidate_asset={"model_digest": C})
        self.assertEqual(set(pair["metrics"]), set(self.dirs))
        self.assertFalse(pair["training_budget_matched"])
        self.assertFalse(pair["development_gate"]["passed"])
        self.assertEqual(pair["scientific_adoption"], "NOT_DETERMINED")

        # Same rows/manifest/directions, but one legacy-scored and one contract-scored:
        # contract identity mismatch must fail closed.
        two_rows = make_rows(["zh-my", "my-zh"], per_dir=2)
        narrow_c = DirectionSetContract("my", directions=("zh-my", "my-zh"))
        legacy_same = run_legacy(two_rows, model=B)
        c_scoped_c = run_scoped(two_rows, complete_outputs(two_rows), C, narrow_c)
        legacy_c = run_legacy(two_rows, model=C)
        self.assertEqual(legacy_same.report["manifest_digest"], legacy_c.report["manifest_digest"])
        self.assertEqual(c_scoped_c.report["manifest_digest"], legacy_c.report["manifest_digest"])
        with self.assertRaisesRegex(ValueError, "contract"):
            _comparable(legacy_same, c_scoped_c)

        # Different direction sets (X=my vs X=vi full contracts) cannot be compared.
        c_vi = DirectionSetContract("vi")
        vi_rows = make_rows(c_vi.directions, per_dir=2)
        s_vi = run_scoped(vi_rows, complete_outputs(vi_rows), C, c_vi)
        with self.assertRaises(ValueError):
            _comparable(c_scoped_c, s_vi)

        # Missing one direction in candidate report breaks fixed denominator comparison.
        def drop_dir(rep):
            rep["directions"] = {k: v for k, v in rep["directions"].items() if k != "en-my"}
            rep["rows"] = [r for r in rep["rows"] if r["direction"] != "en-my"]
        cand_missing = resign_score(cand, drop_dir)
        with self.assertRaises(ValueError):
            _comparable(b, cand_missing)

    def test_feedback_and_next_candidate_request_require_contract_for_six_directions(self):
        rows = make_rows(self.dirs, per_dir=3)
        texts = ["完全错误的候选输出 " + str(i) if r["direction"] not in ("zh-my", "my-zh") else r["target"]
                 for i, r in enumerate(rows)]
        outs = complete_outputs(rows, texts)
        outs[0]["status"] = "FAILED"
        outs[0]["text"] = ""
        b = run_scoped(rows, complete_outputs(rows), B, self.c)
        cand = run_scoped(rows, outs, C, self.c)
        pair = compare_pair(b, cand, baseline_asset={"model_digest": B},
                            candidate_asset={"model_digest": C})
        fb = feedback_requests(pair)
        self.assertEqual(fb["state"], "CANDIDATE_REQUESTS")
        self.assertFalse(fb["training_authorized"])
        fb_dirs = {q["direction"] for q in fb["requests"]}
        self.assertTrue(any(d not in ("zh-my", "my-zh") for d in fb_dirs))

        snap_digest = hashlib.sha256(b"synthetic base snapshot lineage\n").hexdigest()
        with self.assertRaises(ValueError):
            next_candidate_version_request(pair, base_snapshot_digest=snap_digest)
        req = next_candidate_version_request(pair, base_snapshot_digest=snap_digest,
                                             direction_contract=self.c)
        self.assertEqual(req["direction_contract_digest"], self.c.contract_digest)
        self.assertFalse(req["training_authorized"])
        self.assertEqual(req["data_admission"], "UNKNOWN")
        self.assertTrue(req["original_snapshot_preserved"])
        self.assertTrue(set(req["aggregate_gaps"]) <= set(self.c.directions))
        self.assertFalse(req["includes_reference_text"])
        self.assertFalse(req["includes_row_data"])
        self.assertNotIn("完全错误的候选输出", canonical(req).decode())

        req_fb = next_candidate_version_request(fb, base_snapshot_digest=snap_digest,
                                                direction_contract=self.c)
        self.assertTrue(req_fb["requests"])
        for item in req_fb["requests"]:
            self.assertIn(item["direction"], self.c.directions)

        # RETENTION pairs remain refused even with explicit contract.
        ret_rows = make_rows(self.dirs, role="RETENTION", per_dir=2)
        rb = run_scoped(ret_rows, complete_outputs(ret_rows), B, self.c, role="RETENTION")
        rc = run_scoped(ret_rows, complete_outputs(ret_rows), C, self.c, role="RETENTION")
        ret_pair = compare_pair(rb, rc, baseline_asset={"model_digest": B},
                                candidate_asset={"model_digest": C})
        with self.assertRaises(ValueError):
            next_candidate_version_request(ret_pair, base_snapshot_digest=snap_digest,
                                           direction_contract=self.c)

    def test_e01_compare_six_directions(self):
        rows = make_rows(self.dirs, per_dir=2)
        common_manifest = manifest_for(rows)
        protocol = protocol_for("DEV_SELECTION", PROTO_SPEC)

        def sc(model, texts):
            return score(common_manifest, rows, H, protocol, model, complete_outputs(rows, texts),
                         route_digest=H, controls=CONTROLS, severe_labels=clear_labels(rows),
                         family_resamples=40, direction_contract=self.c)

        base = sc(B, [t + "尾" for t in [r["target"] for r in rows]])
        teacher = sc(T_TEACHER, None)
        ref = sc(REF_ART, [t + "尾" for t in [r["target"] for r in rows]])
        cand = sc(CAND_ART, None)
        ref_man, cand_man = "6" * 64, "7" * 64
        budget = MatchedBudgetPlan(NS, H, ref_man, cand_man, B, H, digest(TRAIN_CONTROLS))
        bid = record_identity(budget)
        rt = TrainingReceipt(NS, bid, B, ref_man, REF_ART, 4, 128, 7)
        ct = TrainingReceipt(NS, bid, B, cand_man, CAND_ART, 4, 128, 7)
        receipt, report = compare(base, teacher, ref, cand, rt, ct, budget, TRAIN_CONTROLS,
                                  reference_actual_controls=TRAIN_CONTROLS,
                                  candidate_actual_controls=TRAIN_CONTROLS)
        self.assertTrue(receipt.comparable)
        self.assertEqual(set(report["metrics"]), set(self.dirs))
        self.assertEqual(report["scientific_adoption"], "NOT_DETERMINED")
        self.assertTrue(all(m["candidate_minus_reference_chrfpp"] > 0
                            for m in report["metrics"].values()))

    def test_t04a_compare_data_arms_six_directions(self):
        c_vi = DirectionSetContract("vi")
        dirs = list(c_vi.directions)
        dev_rows = make_rows(dirs, role="DEV_SELECTION", per_dir=2)
        ret_rows = make_rows(dirs, role="RETENTION", per_dir=2)
        ref_man, cand_man = "6" * 64, "7" * 64
        budget = MatchedBudgetPlan(NS, H, ref_man, cand_man, B, H, digest(TRAIN_CONTROLS))
        bid = record_identity(budget)
        rt = TrainingReceipt(NS, bid, B, ref_man, REF_ART, 4, 128, 7)
        ct = TrainingReceipt(NS, bid, B, cand_man, CAND_ART, 4, 128, 7)

        bdev = run_scoped(dev_rows, complete_outputs(dev_rows), REF_ART, c_vi, role="DEV_SELECTION")
        # Candidate dev perfect on half and degraded on non-legacy half -> DEV-only feedback requests.
        bad_texts = [r["target"] if i % 2 == 0 else "完全错误的候选翻译 " + str(i)
                     for i, r in enumerate(dev_rows)]
        cdev = run_scoped(dev_rows, complete_outputs(dev_rows, bad_texts), CAND_ART, c_vi,
                          role="DEV_SELECTION")
        bret = run_scoped(ret_rows, complete_outputs(ret_rows), REF_ART, c_vi, role="RETENTION")
        cret = run_scoped(ret_rows, complete_outputs(ret_rows), CAND_ART, c_vi, role="RETENTION")

        res = compare_data_arms(budget, rt, ct, bdev, cdev, bret, cret,
                                controls=TRAIN_CONTROLS, baseline_actual_controls=TRAIN_CONTROLS,
                                candidate_actual_controls=TRAIN_CONTROLS, direction_contract=c_vi)
        self.assertTrue(res["comparable"])
        self.assertEqual(res["adoption"], "NOT_DETERMINED")
        self.assertFalse(res["training_authorized"])
        self.assertEqual(res["direction_contract_digest"], c_vi.contract_digest)
        self.assertIsNotNone(res["next_candidate_version"])
        self.assertEqual(res["next_candidate_version"]["direction_contract_digest"],
                         c_vi.contract_digest)
        self.assertTrue(set(res["next_candidate_version"]["aggregate_gaps"]) <= set(c_vi.directions))
        for q in res["feedback"]["requests"]:
            self.assertIn(q["direction"], c_vi.directions)

        # Without explicit direction_contract, non-legacy DEV feedback requests fail closed.
        with self.assertRaises(ValueError):
            compare_data_arms(budget, rt, ct, bdev, cdev, bret, cret,
                              controls=TRAIN_CONTROLS, baseline_actual_controls=TRAIN_CONTROLS,
                              candidate_actual_controls=TRAIN_CONTROLS)

    def test_compare_data_arms_binds_all_four_reports_including_retention_to_contract(self):
        c = DirectionSetContract("my")
        c_other_ver = DirectionSetContract("my", version="2.0.0")
        self.assertNotEqual(c.contract_digest, c_other_ver.contract_digest)
        dirs = list(c.directions)
        dev_rows = make_rows(dirs, role="DEV_SELECTION", per_dir=2, prefix="dev")
        ret_rows = [dict(r, group="ret-" + r["group"])
                    for r in make_rows(dirs, role="RETENTION", per_dir=2, prefix="ret")]

        ref_man, cand_man = "6" * 64, "7" * 64
        budget = MatchedBudgetPlan(NS, H, ref_man, cand_man, B, H, digest(TRAIN_CONTROLS))
        bid = record_identity(budget)
        rt = TrainingReceipt(NS, bid, B, ref_man, REF_ART, 4, 128, 7)
        ct = TrainingReceipt(NS, bid, B, cand_man, CAND_ART, 4, 128, 7)

        def call(bdev, cdev, bret, cret):
            return compare_data_arms(
                budget, rt, ct, bdev, cdev, bret, cret, controls=TRAIN_CONTROLS,
                baseline_actual_controls=TRAIN_CONTROLS,
                candidate_actual_controls=TRAIN_CONTROLS, direction_contract=c)

        bdev = run_scoped(dev_rows, complete_outputs(dev_rows), REF_ART, c, role="DEV_SELECTION")
        cdev = run_scoped(dev_rows, complete_outputs(dev_rows, [t + "尾" for t in [r["target"] for r in dev_rows]]),
                          CAND_ART, c, role="DEV_SELECTION")
        bret = run_scoped(ret_rows, complete_outputs(ret_rows), REF_ART, c, role="RETENTION")
        cret = run_scoped(ret_rows, complete_outputs(ret_rows), CAND_ART, c, role="RETENTION")
        ok = call(bdev, cdev, bret, cret)
        self.assertTrue(ok["comparable"])

        # RETENTION pair scored under a DIFFERENT contract (different version/digest) but same
        # directions/rows: retention-internal _comparable passes, so outer binding must reject.
        bret_other = run_scoped(ret_rows, complete_outputs(ret_rows), REF_ART, c_other_ver, role="RETENTION")
        cret_other = run_scoped(ret_rows, complete_outputs(ret_rows), CAND_ART, c_other_ver, role="RETENTION")
        self.assertEqual(bret_other.receipt.manifest_digest, bret.receipt.manifest_digest)
        with self.assertRaisesRegex(ValueError, "direction contract mismatch"):
            call(bdev, cdev, bret_other, cret_other)
        # Each single position independently mismatched (DEV or RETENTION, baseline or candidate).
        def retag(scored, digest_val):
            def m(rep):
                rep["direction_contract_digest"] = digest_val
            return resign_score(scored, m)

        other_dig = c_other_ver.contract_digest
        for label, args in [
                ("baseline_dev", (retag(bdev, other_dig), cdev, bret, cret)),
                ("candidate_dev", (bdev, retag(cdev, other_dig), bret, cret)),
                ("baseline_retention", (bdev, cdev, retag(bret, other_dig), cret)),
                ("candidate_retention", (bdev, cdev, bret, retag(cret, other_dig)))]:
            with self.subTest(pos=label), self.assertRaisesRegex(ValueError, "direction contract mismatch"):
                call(*args)

        # Legacy-unbound RETENTION scores (direction_contract_digest absent) on zh-my/my-zh
        # rows must also be refused when direction_contract is required.
        ret_legacy_rows = [r for r in ret_rows if r["direction"] in ("zh-my", "my-zh")]
        protocol_ret = protocol_for("RETENTION", PROTO_SPEC)

        def legacy_ret(model):
            return score(manifest_for(ret_legacy_rows), ret_legacy_rows, H, protocol_ret, model,
                         complete_outputs(ret_legacy_rows), route_digest=H, controls=CONTROLS,
                         severe_labels=clear_labels(ret_legacy_rows), family_resamples=40)

        bret_leg, cret_leg = legacy_ret(REF_ART), legacy_ret(CAND_ART)
        self.assertNotIn("direction_contract_digest", bret_leg.report)
        # Binding check runs before pair comparison; both-sides and single-sided legacy
        # retention reports must all be rejected.
        with self.assertRaisesRegex(ValueError, "direction contract mismatch"):
            call(bdev, cdev, bret_leg, cret_leg)
        with self.assertRaisesRegex(ValueError, "direction contract mismatch"):
            call(bdev, cdev, bret_leg, cret)
        with self.assertRaisesRegex(ValueError, "direction contract mismatch"):
            call(bdev, cdev, bret, cret_leg)


if __name__ == "__main__":
    unittest.main()
