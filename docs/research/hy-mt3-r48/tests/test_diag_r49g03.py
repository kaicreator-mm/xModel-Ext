"""Pure unit tests for diag_r49g03 (no torch/transformers/GPU required)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import diag_r49g03 as D  # noqa: E402


def _rows():
    return [
        {"id": "a", "direction": "zh-my", "prompt_ids": [1, 2],
         "response_ids": [D.ORIG_VOCAB + 0, D.ORIG_VOCAB + 1, 9]},
        {"id": "b", "direction": "zh-my", "prompt_ids": [1],
         "response_ids": [D.ORIG_VOCAB + 0, 8, 9]},
        {"id": "c", "direction": "my-zh", "prompt_ids": [D.ORIG_VOCAB + 1, D.ORIG_VOCAB + 2],
         "response_ids": [7]},
    ]


class TestCoverage(unittest.TestCase):
    def test_classify_token_occurrence(self):
        p = [D.ORIG_VOCAB + 0, D.ORIG_VOCAB + 2]
        r = [D.ORIG_VOCAB + 0, D.ORIG_VOCAB + 1]
        self.assertEqual(D.classify_token_occurrence(p, r),
                         {0: "both", 1: "response_only", 2: "prompt_only"})

    def test_new_token_coverage_and_classes(self):
        cov = D.new_token_coverage(_rows(), n_new=5)
        self.assertEqual(cov["overall"]["rows"], 3)
        self.assertEqual(cov["overall"]["prompt_new_tokens"], 2)
        self.assertEqual(cov["overall"]["response_new_tokens"], 3)
        self.assertEqual(cov["overall"]["first_response_new_rows"], 2)
        self.assertEqual(cov["distinct"]["prompt"], 2)
        self.assertEqual(cov["distinct"]["response"], 2)
        self.assertEqual(cov["distinct"]["both"], 1)
        self.assertEqual(cov["distinct"]["prompt_only"], 1)
        self.assertEqual(cov["distinct"]["response_only"], 1)
        self.assertEqual(cov["occurrence_classes"],
                         {"both": 1, "prompt_only": 1, "response_only": 1, "neither": 2})
        self.assertEqual(cov["occurrence_token_ids"]["neither"], [3, 4])

    def test_schedule_coverage_flags_repeat_and_missing(self):
        rows = _rows()
        sched = [["a", "b"], ["a", "missing"]]
        cov = D.schedule_coverage(rows, sched)
        self.assertEqual(cov["steps"], 2)
        self.assertEqual(cov["total_slots"], 4)
        self.assertEqual(cov["unique_ids"], 3)
        self.assertEqual(cov["max_occurrences"], 2)
        self.assertEqual(cov["repeated_ids"], ["a"])
        self.assertEqual(cov["missing_ids"], ["missing"])
        self.assertEqual(cov["steps_over_tok_limit"], 0)


class TestSummaries(unittest.TestCase):
    def test_summarize_numbers(self):
        s = D.summarize_numbers([1, 2, 3, 4, 5])
        self.assertEqual(s["n"], 5)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["median"], 3.0)
        self.assertEqual(s["mean"], 3.0)
        self.assertEqual(s["max"], 5.0)
        self.assertEqual(D.summarize_numbers([])["n"], 0)

    def test_free_generation_summary(self):
        recs = [
            {"direction": "zh-my", "translation": "နိုး", "new_ids": 2, "new_token_ids": [120818, 120819],
             "capped": False, "generated": 4},
            {"direction": "zh-my", "translation": "abc", "new_ids": 0, "new_token_ids": [],
             "capped": True, "generated": 3},
            {"direction": "my-zh", "translation": "你好", "new_ids": 0, "new_token_ids": [],
             "capped": False, "generated": 2},
        ]
        s = D.free_generation_summary(recs)
        self.assertEqual(s["rows"], 3)
        self.assertEqual(s["new_rows_total"], 1)
        self.assertEqual(s["new_ids_total"], 2)
        self.assertEqual(s["distinct_new_token_ids"], [120818, 120819])
        self.assertEqual(s["directions"]["zh-my"]["new_rows"], 1)
        self.assertEqual(s["directions"]["zh-my"]["capped_rows"], 1)
        self.assertEqual(s["directions"]["zh-my"]["myanmar_rows"], 1)
        self.assertEqual(s["directions"]["my-zh"]["cjk_rows"], 1)
        self.assertEqual(len(s["directions"]["zh-my"]["translation_sha256"]), 64)

    def test_dynamic_ntp_grad_ratios(self):
        ntp = [
            {"step": 1, "loss": 7.4, "grad_norm": 10.0, "ntp_weight": 1.0, "td_loss": 0.0},
            {"step": 2, "loss": 5.0, "grad_norm": 4.0, "ntp_weight": 1.0, "td_loss": 0.0},
        ]
        dyn = [
            {"step": 1, "loss": 7.4, "grad_norm": 10.0, "ntp_weight": 1.0, "td_loss": 0.0007},
            {"step": 2, "loss": 5.0 * 0.5 + 0.0007, "grad_norm": 4.0 * 0.5, "ntp_weight": 0.5, "td_loss": 0.0007},
        ]
        out = D.dynamic_ntp_grad_ratios(ntp, dyn)
        self.assertAlmostEqual(out["grad_ratio_min"], 1.0, places=5)
        self.assertAlmostEqual(out["grad_ratio_max"], 1.0, places=5)
        self.assertAlmostEqual(out["ntp_loss_implied_max_abs_diff"], 0.0007, places=5)


class TestReceiptAndManifest(unittest.TestCase):
    def test_resolve_attempt_uses_receipt_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tasks" / "R49G01" / "attempt-1").mkdir(parents=True)
            (root / "tasks" / "R49G01" / "attempt-2").mkdir(parents=True)
            receipt = root / "receipts" / "R49G01.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(json.dumps({
                "attempt": 2,
                "attempt_dir": str(root / "tasks" / "R49G01" / "attempt-2"),
                "status": "DONE",
                "artifacts": {"a": "x"},
            }), encoding="utf-8")
            out = D.resolve_attempt_from_receipt(receipt, root / "tasks" / "R49G01")
            self.assertEqual(out["attempt"], 2)
            self.assertEqual(Path(out["attempt_dir"]).name, "attempt-2")
            self.assertEqual(out["status"], "DONE")

    def test_manifest_contains_input_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "receipts").mkdir()
            (root / "receipts" / "R49G01.json").write_text(json.dumps({
                "attempt": 2,
                "attempt_dir": str(root / "tasks" / "R49G01" / "attempt-2"),
                "status": "DONE", "artifacts": {},
            }), encoding="utf-8")
            (root / "tasks" / "R49G01" / "attempt-2").mkdir(parents=True)
            (root / "tasks" / "R49G03" / "attempt-1").mkdir(parents=True)
            (root / "tasks" / "R49G03" / "attempt-1" / "td.json").write_text("{}", encoding="utf-8")
            roots = D.resolve_roots(str(root), str(root / "cache"))
            manifest = D.collect_input_manifest(roots, {"runs": {}})
            self.assertIn("r49g03_td_json", manifest["sha256"])
            self.assertEqual(len(manifest["sha256"]["r49g03_td_json"]), 64)
            self.assertEqual(manifest["r49g01_receipt_attempt"], 2)


class TestVerdictAndReport(unittest.TestCase):
    def _binding(self, ok=True):
        return {"ntp_mean|seed47": {"binding_ok": ok}, "pure_td|seed47": {"binding_ok": ok}}

    def _free(self, new_rows=0, new_ids=0):
        return {
            "ntp_mean|seed47": {
                "source_task": "R49G03",
                "directions": {"zh-my": {"new_rows": new_rows, "new_ids": new_ids},
                               "my-zh": {"myanmar_rows": 379}},
            },
            "pure_td|seed47": {
                "source_task": "R49G03",
                "directions": {"zh-my": {"new_rows": 0, "new_ids": 0},
                               "my-zh": {"myanmar_rows": 37}},
            },
        }

    def _teacher(self, top1=0):
        return {"ntp_mean|seed47": {
            "aggregates": {"new_token_targets": {"n": 100, "top1_count": top1}},
            "binding": {"rows_parameter": True},
        }}

    def test_effectiveness_false_when_no_new_tokens(self):
        v = D.compute_verdict(self._binding(), {"finite": True}, self._free(0, 0), self._teacher(0))
        self.assertTrue(v["binding_ok"])
        self.assertTrue(v["stability_ok"])
        self.assertFalse(v["effectiveness_ok"])
        self.assertIn("g03_zh_my_new_token_rows_total==0", v["effectiveness_reasons"])

    def test_effectiveness_requires_both_generation_and_teacher(self):
        v0 = D.compute_verdict(self._binding(), {"finite": True}, self._free(0, 0), self._teacher(5))
        self.assertFalse(v0["effectiveness_ok"])
        v1 = D.compute_verdict(self._binding(), {"finite": True}, self._free(15, 22), self._teacher(0))
        self.assertFalse(v1["effectiveness_ok"])
        v2 = D.compute_verdict(self._binding(), {"finite": True}, self._free(15, 22), self._teacher(5))
        self.assertTrue(v2["effectiveness_ok"])

    def test_independent_gates(self):
        v = D.compute_verdict(self._binding(False), {"finite": False}, self._free(0, 0), self._teacher(0))
        self.assertFalse(v["binding_ok"])
        self.assertFalse(v["stability_ok"])
        self.assertFalse(v["effectiveness_ok"])
        v2 = D.compute_verdict(self._binding(True), {"finite": True}, self._free(0, 0), self._teacher(0))
        self.assertTrue(v2["binding_ok"])
        self.assertTrue(v2["stability_ok"])
        self.assertFalse(v2["effectiveness_ok"])

    def test_runs_index_has_all_three_fields(self):
        idx = D.build_runs_index(
            {"ntp_mean|seed47": {"binding_ok": True, "checks": {"a": True}}},
            {"ntp_mean|seed47": {"rows": 450, "aggregates": {"new_token_targets": {"n": 1, "top1_count": 0}},
                                 "binding": {"rows_parameter": True}}},
            self._free(0, 0),
        )
        self.assertIn("ntp_mean|seed47", idx)
        entry = idx["ntp_mean|seed47"]
        self.assertEqual(entry["binding"]["status"], "checked")
        self.assertTrue(entry["binding"]["binding_ok"])
        self.assertTrue(entry["teacher_forcing"]["present"])
        self.assertTrue(entry["free_generation"]["present"])
        self.assertIn("pure_td|seed47", idx)

    def test_compose_report_schema(self):
        parts = {
            "cpu": {
                "inputs": {"sha256": {"x": "a" * 64}, "files": {"x": {"sha256": "a" * 64}},
                           "r49g01_receipt_attempt": 2},
                "free_generation": self._free(0, 0),
                "stability_checks": {"finite": True},
                "cpu": {"dynamic_ntp_equivalence": {"likely_duplicate": True,
                                                    "grad_ratio_vs_ntp_times_weight": {"mean": 1.0}}},
                "generated_at": "2027-01-02T00:00:00Z",
            },
            "binding": {"binding": self._binding(True)},
            "teacher": {"teacher_forcing": self._teacher(0)},
            "grad": {"gradient_attribution": {"ntp_mean|seed47": {"init": {}, "final": {}}}},
        }
        report = D.compose_report(parts)
        self.assertEqual(D.validate_report_schema(report), [])
        self.assertEqual(report["schema"], D.SCHEMA)
        self.assertTrue(report["verdict"]["binding_ok"])
        self.assertTrue(report["verdict"]["stability_ok"])
        self.assertFalse(report["verdict"]["effectiveness_ok"])
        self.assertEqual(report["inputs"]["sha256"]["x"], "a" * 64)
        self.assertEqual(report["inputs"]["r49g01_receipt_attempt"], 2)
        for entry in report["runs"].values():
            self.assertIn("binding", entry)
            self.assertIn("teacher_forcing", entry)
            self.assertIn("free_generation", entry)

    def test_validate_report_schema_detects_missing(self):
        self.assertIn("schema", D.validate_report_schema({}))
        self.assertIn("verdict.effectiveness_ok",
                      D.validate_report_schema({"schema": D.SCHEMA, "verdict": {"binding_ok": True}}))

    def test_g04_g05_recommendations(self):
        parts = {
            "cpu": {
                "inputs": {"sha256": {"x": "a" * 64}},
                "free_generation": {
                    **self._free(0, 0),
                    "g01_orig1024|seed47": {
                        "source_task": "R49G01", "directions": {"zh-my": {"new_rows": 450, "new_ids": 7210}},
                        "metrics": {"comet": {"zh-my": 0.56, "my-zh": 0.67}},
                    },
                    "base18": {
                        "source_task": "R48G01", "directions": {"zh-my": {"new_rows": 0, "new_ids": 0}},
                        "metrics": {"comet": {"zh-my": 0.846, "my-zh": 0.846}},
                    },
                },
                "stability_checks": {"finite": True},
                "cpu": {"dynamic_ntp_equivalence": {"likely_duplicate": True,
                                                    "grad_ratio_vs_ntp_times_weight": {"mean": 0.999998},
                                                    "rows_delta_relative_norm": 0.007},
                        "controls": {"g01_attempt_dir": "x"}},
            },
            "binding": {"binding": self._binding(True)},
            "teacher": {"teacher_forcing": self._teacher(0)},
            "grad": {"gradient_attribution": {}},
        }
        report = D.compose_report(parts)
        rec = report["g04_g05_recommendations"]
        self.assertTrue(rec["g04"]["should_adjust"])
        self.assertTrue(rec["g04"]["evidence"]["dynamic_ntp_likely_duplicate_of_ntp_mean"])
        self.assertTrue(rec["g05"]["should_adjust"])
        self.assertEqual(rec["g05"]["evidence"]["g01_orig1024_positive_control_new_tokens_zh_my"], 7210)
        self.assertEqual(rec["g05"]["evidence"]["g01_orig1024_metrics"]["zh_my_comet"], 0.56)
        self.assertEqual(rec["g05"]["evidence"]["base18_metrics"]["my_zh_comet"], 0.846)
