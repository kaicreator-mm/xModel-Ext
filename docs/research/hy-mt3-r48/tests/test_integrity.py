import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (check_offset_roundtrip, old_rows_unchanged, fixed_denominator_summary,
                    paired_bootstrap_family, difference_bootstrap_by_family, critical_error,
                    extract_facts, verify_artifacts)  # noqa: E402


class TestIntegrity(unittest.TestCase):
    def test_offset_roundtrip_ok(self):
        src = "abc def"
        old_ids, old_off = [0, 1], [(0, 3), (3, 7)]
        new_ids, new_off = [10, 11, 12], [(0, 3), (3, 4), (4, 7)]
        r = check_offset_roundtrip(src, old_ids, old_off, new_ids, new_off,
                                   decode_old=lambda ids: "abc def", decode_new=lambda ids: "abc def")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["coverage"], 1.0)

    def test_offset_mismatch_detected(self):
        src = "abc def"
        r = check_offset_roundtrip(src, [0], [(0, 3)], [1], [(0, 7)],
                                   decode_old=lambda ids: "abc def", decode_new=lambda ids: "different")
        self.assertFalse(r["ok"])
        self.assertIn("new_roundtrip_mismatch", r["problems"])
        r2 = check_offset_roundtrip(src, [0, 1, 2], [(0, 5), (4, 6), (2, 7)], [1], [(0, 7)],
                                    decode_old=lambda ids: "abc def", decode_new=lambda ids: "abc def")
        self.assertIn("old_offsets_non_monotonic", r2["problems"])

    def test_old_rows_freeze(self):
        ok, info = old_rows_unchanged("aa", "aa")
        self.assertTrue(ok)
        ok2, info2 = old_rows_unchanged([1.0, 2.0], [1.0, 2.0001])
        self.assertFalse(ok2)
        self.assertAlmostEqual(info2["max_abs_delta"], 0.0001, places=6)
        ok3, _ = old_rows_unchanged([1.0], [1.0, 2.0])
        self.assertFalse(ok3)

    def test_bidirectional_fixed_denominator(self):
        items = {
            "a": {"direction": "zh-my", "comet": 0.9, "chrf": 50.0},
            "b": {"direction": "zh-my", "comet": 0.8, "truncated": True, "chrf": 40.0},
        }
        s = fixed_denominator_summary(items, expected_n=4, direction="zh-my")
        self.assertEqual(s["expected"], 4)
        self.assertEqual(s["present"], 2)
        self.assertEqual(s["missing"], 2)
        self.assertEqual(s["truncated"], 1)
        self.assertEqual(s["scored"], 1)
        # fixed denominator 4: only one scored comet 0.9 -> 0.225, not 0.9/1 or 0.85/2
        self.assertAlmostEqual(s["comet_fixed_denominator_mean"], 0.9 / 4)
        both = fixed_denominator_summary({
            **items,
            "c": {"direction": "my-zh", "comet": 0.85, "chrf": 45.0},
        }, expected_n=4)
        self.assertEqual(set(both["directions"]), {"zh-my", "my-zh"})
        self.assertAlmostEqual(both["directions"]["my-zh"]["comet_fixed_denominator_mean"], 0.85 / 4)
        self.assertAlmostEqual(both["directions"]["zh-my"]["comet_fixed_denominator_mean"], 0.9 / 4)
        # overall is mean of per-direction fixed-denominator means (balanced directions)
        self.assertAlmostEqual(both["comet_fixed_denominator_mean"], (0.9 / 4 + 0.85 / 4) / 2)

    def test_paired_family_bootstrap(self):
        d = {f"fam{i}": [0.01] for i in range(20)}
        r = paired_bootstrap_family(d, n_boot=200, seed=47)
        self.assertEqual(r["n_families"], 20)
        self.assertAlmostEqual(r["mean"], 0.01)
        self.assertAlmostEqual(r["lo"], 0.01)
        self.assertAlmostEqual(r["hi"], 0.01)
        cand = [{"id": "1", "family": "f1", "comet": 0.9}, {"id": "2", "family": "f2", "comet": 0.8}]
        ref = [{"id": "1", "family": "f1", "comet": 0.85}, {"id": "2", "family": "f2", "comet": 0.82}]
        dd = difference_bootstrap_by_family(cand, ref, n_boot=100, seed=1)
        self.assertAlmostEqual(dd["mean"], (0.05 + -0.02) / 2)

    def test_critical_facts_rule(self):
        f = extract_facts("支付 263 缅元 3 分钟", "zh")
        self.assertEqual(f["numbers"], ["263", "3"])
        self.assertIn("缅元", f["currencies"])
        self.assertIn("分钟", f["units"])
        ce = critical_error("支付263缅元", "支付263缅元", "my-zh")
        self.assertFalse(ce["critical"])
        ce2 = critical_error("支付263缅元", "支付362缅元", "my-zh")
        self.assertTrue(ce2["critical"])
        self.assertIn("numbers", ce2["issues"])
        ce3 = critical_error("支付263缅元", "支付263缅元", "my-zh", truncated=True)
        self.assertTrue(ce3["critical"])

    def test_verify_artifacts(self):
        import tempfile, hashlib
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"
            p.write_text("hello")
            h = hashlib.sha256(b"hello").hexdigest()
            ok, bad = verify_artifacts({"a.txt": h}, d)
            self.assertTrue(ok)
            ok2, bad2 = verify_artifacts({"a.txt": "0" * 64, "missing": "x"}, d)
            self.assertFalse(ok2)
            reasons = {b["file"]: b["reason"] for b in bad2}
            self.assertEqual(reasons["a.txt"], "sha256_mismatch")
            self.assertEqual(reasons["missing"], "missing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
