import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

import common as C  # noqa: E402
import handlers_r49 as H49  # noqa: E402
import postprocess_r49g01 as PP  # noqa: E402


def make_lock(n_boot=200, seed=47):
    return {
        "scoring": {"bootstrap": {"n_boot": n_boot, "seed": seed, "unit": "semantic_family"}},
        "thresholds_frozen": {"target_direction": "zh-my", "other_direction": "my-zh"},
    }


def make_dev(n_per_dir=4):
    rows = []
    for d in ("zh-my", "my-zh"):
        for i in range(n_per_dir):
            rows.append({
                "id": f"{d}-{i}",
                "direction": d,
                "reference": f"{10 + i} {20 + i}",
                "source": f"src {d} {i} a b",
                "semantic_family": f"fam-{d}-{i}",
            })
    return rows


class FakeTok:
    """Deterministic whitespace tokenizer with configurable 2-token merges."""

    def __init__(self, merges=(), zero=False):
        self.merges = set(merges)
        self.zero = zero
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        if self.zero:
            return []
        toks = text.split()
        out = []
        i = 0
        while i < len(toks):
            if i + 1 < len(toks) and (toks[i], toks[i + 1]) in self.merges:
                out.append((toks[i], toks[i + 1]))
                i += 2
            else:
                out.append(toks[i])
                i += 1
        if add_special_tokens:
            out.extend(["<BOS>", "<EOS>"])
        return out


class TestPairedCI(unittest.TestCase):
    def test_constant_and_deterministic_and_sign(self):
        pairs = [(f"f{i}", 0.05) for i in range(8)]
        r1 = PP.paired_diff_ci(pairs, C, 300, 47)
        r2 = PP.paired_diff_ci(pairs, C, 300, 47)
        self.assertTrue(r1["computable"])
        self.assertAlmostEqual(r1["diff"], 0.05, places=12)
        self.assertAlmostEqual(r1["ci95"][0], 0.05, places=12)
        self.assertAlmostEqual(r1["ci95"][1], 0.05, places=12)
        self.assertEqual(r1, r2)

        pairs_var = [(f"f{i}", (-1) ** i * (i + 1) * 0.01) for i in range(10)]
        pos = PP.paired_diff_ci(pairs_var, C, 200, 47)
        neg = PP.paired_diff_ci([(f, -v) for f, v in pairs_var], C, 200, 47)
        self.assertAlmostEqual(pos["diff"], -neg["diff"], places=12)
        self.assertAlmostEqual(pos["boot_mean"], -neg["boot_mean"], places=12)
        self.assertLessEqual(pos["ci95"][0], pos["ci95"][1])
        # exact bootstrap replicate order-statistic reversal under negation
        self.assertEqual(len(pos["ci95"]), 2)
        self.assertEqual(pos["n_boot"], 200)

    def test_empty_pairs_not_computable(self):
        r = PP.paired_diff_ci([], C, 100, 47)
        self.assertFalse(r["computable"])
        self.assertEqual(r["ci95"], [None, None])


class TestArmDirectionStats(unittest.TestCase):
    def setUp(self):
        self.dev_full = make_dev(4)
        self.dev_d = [r for r in self.dev_full if r["direction"] == "zh-my"]
        # row0 clean match; row1 truncated only; row2 truncated+number error; row3 ambiguous ref + number
        self.dev_d[3]["reference"] = "hello no facts"
        self.outs = []
        hyps = ["10 20", "11 21", "99 22", "55"]
        caps = [False, True, True, False]
        for i, (h, c) in enumerate(zip(hyps, caps)):
            self.outs.append({
                "id": f"zh-my-{i}", "direction": "zh-my", "translation": h,
                "capped": c, "generated": 10 + i, "arm": "q04",
            })
        self.scs = [{"id": f"zh-my-{i}", "direction": "zh-my", "comet": 0.5 + 0.1 * i, "chrfpp": 20.0 + i}
                    for i in range(4)]
        # make capped row1 carry high comet to test FD vs raw distinction
        self.scs[1]["comet"] = 0.95

    def test_truncation_and_fact_only_separation(self):
        st = PP.arm_direction_stats(self.outs, self.scs, self.dev_d, "zh-my", 4, C, expected_total=4)
        self.assertTrue(st["complete"], st)
        self.assertEqual(st["capped_count"], 2)
        self.assertEqual(st["truncation_rate"], 0.5)
        # screen critical: row1(trunc), row2(trunc+numbers), row3(ambiguous numbers) = 3
        self.assertEqual(st["screen_critical_count"], 3)
        self.assertEqual(st["screen_critical_ambiguous_count"], 1)
        self.assertEqual(st["screen_critical_non_ambiguous_count"], 2)
        # fact-only (truncated=False): row2, row3 = 2 (row1 facts match)
        self.assertEqual(st["fact_only_critical_count"], 2)
        self.assertEqual(st["fact_only_critical_rate"], 0.5)
        self.assertEqual(st["fact_only_critical_non_ambiguous_count"], 1)
        self.assertEqual(st["fact_only_critical_ambiguous_count"], 1)
        self.assertEqual(st["issue_counts_screen_incl_trunc"]["truncated"], 2)
        self.assertNotIn("truncated", st["fact_only_issue_counts"])
        self.assertAlmostEqual(st["comet_raw_mean"], (0.5 + 0.95 + 0.7 + 0.8) / 4, places=12)
        self.assertEqual(st["non_bool_capped_field_count"], 0)

    def test_recorded_metrics_cross_check(self):
        rec = {
            "capped": 2, "critical_count": 3,
            "comet_mean": (0.5 + 0.95 + 0.7 + 0.8) / 4, "chrfpp_mean": 21.5,
        }
        st = PP.arm_direction_stats(self.outs, self.scs, self.dev_d, "zh-my", 4, C,
                                    recorded_metrics=rec, expected_total=8)
        self.assertTrue(st["recorded_metrics_cross_check"]["all_match"])
        rec_bad = dict(rec, capped=1)
        st_bad = PP.arm_direction_stats(self.outs, self.scs, self.dev_d, "zh-my", 4, C,
                                        recorded_metrics=rec_bad, expected_total=8)
        self.assertFalse(st_bad["recorded_metrics_cross_check"]["all_match"])

    def test_fixed_denominator_and_negative_inputs(self):
        # missing row: capped count stays over denominator 4
        missing_out = self.outs[:3]
        st = PP.arm_direction_stats(missing_out, self.scs[:3], self.dev_d, "zh-my", 4, C, expected_total=8)
        self.assertFalse(st["complete"])
        self.assertEqual(st["missing_id_count"], 1)
        self.assertEqual(st["capped_count"], 2)
        self.assertEqual(st["truncation_rate"], 2 / 4)

        # non-bool capped rejected
        outs_str = copy.deepcopy(self.outs)
        outs_str[0]["capped"] = "False"
        st_str = PP.arm_direction_stats(outs_str, self.scs, self.dev_d, "zh-my", 4, C, expected_total=8)
        self.assertFalse(st_str["complete"])
        self.assertEqual(st_str["non_bool_capped_field_count"], 1)

        # duplicate id / extra id / NaN comet
        dup = self.outs + [self.outs[0]]
        st_dup = PP.arm_direction_stats(dup, self.scs, self.dev_d, "zh-my", 4, C, expected_total=9)
        self.assertFalse(st_dup["complete"])
        sc_nan = copy.deepcopy(self.scs)
        sc_nan[0]["comet"] = float("nan")
        st_nan = PP.arm_direction_stats(self.outs, sc_nan, self.dev_d, "zh-my", 4, C, expected_total=8)
        self.assertFalse(st_nan["complete"])
        self.assertIsNone(st_nan["comet_raw_mean"])


class TestComparePairSeed(unittest.TestCase):
    def _write_jsonl(self, path, rows):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def test_fd_vs_raw_and_supplementary_cis_on_real_files(self):
        dev = make_dev(4)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            runs = {}
            # make clean baseline values per arm so math is checkable
            for arm, base_shift in (("rep256", 0.05), ("freq256", 0.0)):
                outs, scs = [], []
                for i, r in enumerate(dev):
                    hyp = r["reference"] if (i % 2 == 0) else f"bad {i}"
                    cap = (i == 1 and arm == "rep256" and r["direction"] == "zh-my")
                    outs.append({"id": r["id"], "direction": r["direction"], "translation": hyp, "capped": cap})
                    # capped row gets high comet 0.95; uncapped cand gets +0.05 on even items and -0.01 on odd
                    com = 0.95 if cap else (0.7 + base_shift if i % 2 == 0 else 0.6 - (0.01 if arm == "rep256" else 0.0))
                    scs.append({"id": r["id"], "direction": r["direction"], "comet": com, "chrfpp": 20.0 + i + (1.0 if arm == "rep256" else 0.0)})
                op = tdir / f"{arm}_outputs.jsonl"
                sp = tdir / f"{arm}_scores.jsonl"
                self._write_jsonl(op, outs)
                self._write_jsonl(sp, scs)
                runs[arm] = {"outputs_path": str(op), "scores_path": str(sp), "arm": arm}

            cmp_s = PP.compare_pair_seed(runs["rep256"], runs["freq256"], dev, make_lock(200, 47),
                                         C=C, H49=H49)
            self.assertTrue(cmp_s["complete"])
            d = cmp_s["directions"]["zh-my"]
            # item index 1 in dev is capped in cand (comet=0.95); FD sets cand score to 0 on that item
            # zh-my indices 0,1,2,3: idx0 com 0.75 both? compute expected directly from written scores
            cs = {x["id"]: x for x in C.read_jsonl(runs["rep256"]["scores_path"])}
            rs = {x["id"]: x for x in C.read_jsonl(runs["freq256"]["scores_path"])}
            zh_ids = [r["id"] for r in dev if r["direction"] == "zh-my"]
            exp_c_fd = sum(0.0 if (i == 1) else cs[rid]["comet"] for i, rid in enumerate(zh_ids)) / 4
            exp_c_raw = sum(cs[rid]["comet"] for rid in zh_ids) / 4
            self.assertAlmostEqual(d["fd_comet"]["cand_mean"], exp_c_fd, places=12)
            self.assertAlmostEqual(d["raw_comet"]["cand_mean"], exp_c_raw, places=12)
            self.assertAlmostEqual(d["fd_comet"]["diff"], cmp_s["frozen_compare"]["directions"]["zh-my"]["comet_diff"], places=12)
            self.assertEqual(d["fd_comet"]["ci95"], cmp_s["frozen_compare"]["directions"]["zh-my"]["ci95"])
            self.assertNotAlmostEqual(d["fd_comet"]["diff"], d["raw_comet"]["diff"], places=6)
            for k in ("fd_chrfpp", "raw_chrfpp", "truncation_rate_diff", "fact_only_critical_diff"):
                self.assertTrue(d[k]["computable"], k)
                self.assertEqual(len(d[k]["ci95"]), 2)
            self.assertEqual(d["truncation_rate_diff"]["cand_count"], 1)
            self.assertAlmostEqual(d["truncation_rate_diff"]["diff"], 0.25, places=12)

            # cross-check fact_only counts with arm_direction_stats
            st_c = PP.arm_direction_stats(C.read_jsonl(runs["rep256"]["outputs_path"]),
                                          C.read_jsonl(runs["rep256"]["scores_path"]),
                                          [r for r in dev if r["direction"] == "zh-my"], "zh-my", 4, C, expected_total=8)
            self.assertEqual(d["fact_only_critical_diff"]["cand_count"], st_c["fact_only_critical_count"])

    def test_missing_score_row_marks_incomplete_and_no_raw_ci(self):
        dev = make_dev(4)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            runs = {}
            for arm in ("rep256", "freq256"):
                outs = [{"id": r["id"], "direction": r["direction"], "translation": r["reference"], "capped": False} for r in dev]
                scs = [{"id": r["id"], "direction": r["direction"], "comet": 0.5, "chrfpp": 10.0} for r in dev]
                if arm == "rep256":
                    scs = scs[:-1]  # drop one score line
                op = tdir / f"{arm}_o.jsonl"
                sp = tdir / f"{arm}_s.jsonl"
                self._write_jsonl(op, outs)
                self._write_jsonl(sp, scs)
                runs[arm] = {"outputs_path": str(op), "scores_path": str(sp)}
            cmp_s = PP.compare_pair_seed(runs["rep256"], runs["freq256"], dev, make_lock(50, 47), C=C, H49=H49)
            self.assertFalse(cmp_s["complete"])
            bad_d = "zh-my" if dev[-1]["direction"] == "zh-my" else "my-zh"
            self.assertFalse(cmp_s["directions"][bad_d]["raw_comet"]["computable"])
            self.assertIsNone(cmp_s["directions"][bad_d]["raw_comet"]["diff"])


class TestTokenCompression(unittest.TestCase):
    def test_intrinsic_math_kwargs_and_zero_denominator(self):
        dev = [
            {"direction": "zh-my", "source": "中 文", "reference": "a b c"},
            {"direction": "zh-my", "source": "中 文 字", "reference": "a b d"},
            {"direction": "my-zh", "source": "a b e", "reference": "中 文"},
            {"direction": "my-zh", "source": "a b f", "reference": "中"},
        ]
        base = FakeTok()
        orig = FakeTok([("a", "b"), ("中", "文"), ("文", "字")])
        rep = FakeTok([("a", "b")])
        freq = FakeTok([("a", "b")])
        # make freq slightly worse than rep on source_plus_reference via extra merge on a longer string
        freq = FakeTok([("a", "b")])
        toks = {"base18": base, "orig1024": orig, "rep256": rep, "freq256": freq}
        res = PP.compute_intrinsic_token_compression(dev, toks, ("zh-my", "my-zh"))
        for t in toks.values():
            self.assertTrue(t.calls)
            self.assertTrue(all(kw is False for _, kw in t.calls), "encode must use add_special_tokens=False")

        zh = res["directions"]["zh-my"]
        # zh source has no a-b -> base18=5 tokens, rep=5, orig also merges Chinese 中 文 / 文 字
        self.assertEqual(zh["source"]["token_counts"]["base18"], 5)
        self.assertEqual(zh["source"]["token_counts"]["rep256"], 5)
        self.assertEqual(zh["source"]["compression_rate_vs_base18"]["rep256"], 0.0)
        # zh reference: base=3+3=6, rep merges a b in both -> 2+2=4 -> 1 - 4/6 = 1/3
        self.assertEqual(zh["reference"]["token_counts"]["base18"], 6)
        self.assertEqual(zh["reference"]["token_counts"]["rep256"], 4)
        self.assertAlmostEqual(zh["reference"]["compression_rate_vs_base18"]["rep256"], 1 / 3, places=12)
        # source_plus_reference uses pooled sums (1 - (5+4)/(5+6) = 2/11), not mean of rates
        comb = zh["source_plus_reference"]
        self.assertEqual(comb["token_counts"]["rep256"], 9)
        self.assertAlmostEqual(comb["compression_rate_vs_base18"]["rep256"], 1 - 9 / 11, places=12)
        self.assertAlmostEqual(comb["compression_rate_vs_orig1024"]["base18"], 1 - comb["token_counts"]["base18"] / comb["token_counts"]["orig1024"], places=12)

        zero_toks = {"base18": FakeTok(zero=True), "orig1024": FakeTok(zero=True)}
        zres = PP.compute_intrinsic_token_compression(dev, zero_toks, ("zh-my",), base_name="base18", ctrl_name="orig1024")
        self.assertIsNone(zres["directions"]["zh-my"]["source"]["compression_rate_vs_base18"]["orig1024"])

    def test_realized_generated_uses_generated_field(self):
        dev = [{"direction": "zh-my", "id": "z0"}, {"direction": "zh-my", "id": "z1"}]
        outs_by = {
            "orig1024": {"47": [{"id": "z0", "generated": 20, "capped": False, "translation": "x"},
                                 {"id": "z1", "generated": 30, "capped": True, "translation": "y"},
                                 {"id": "other", "generated": 999, "direction": "zh-my"}]},
            "rep256": {"47": [{"id": "z0", "generated": 12, "capped": False, "translation": "a b c d e f"},
                               {"id": "z1", "generated": 18, "capped": True, "new_ids": 99, "new_token_ids": [1]}]},
        }
        # direction field present on all expected rows
        for arm in outs_by:
            for o in outs_by[arm]["47"][:2]:
                o["direction"] = "zh-my"
        res = PP.compute_realized_generated(outs_by, dev, ("zh-my",), {"zh-my": 2})
        # filter expected ids only -> orig1024 sum = 20+30=50 (other row not in dev excluded by expected ids)
        self.assertEqual(res["per_arm_per_seed"]["orig1024"]["47"]["zh-my"]["generated_tokens_sum"], 50)
        self.assertEqual(res["per_arm_per_seed"]["rep256"]["47"]["zh-my"]["generated_tokens_sum"], 30)
        self.assertAlmostEqual(res["generated_reduction_vs_orig1024_same_seed"]["values"]["rep256"]["47"]["directions"]["zh-my"], 0.4, places=12)
        self.assertEqual(res["per_arm_per_seed"]["rep256"]["47"]["zh-my"]["capped_count"], 1)


class TestRankReplayAndCandidates(unittest.TestCase):
    def _fixture(self, pool_size=800, tie_at_boundary=False):
        orig_vocab = 120818
        universe = list(range(orig_vocab, orig_vocab + 1024))
        pool = universe[:pool_size]
        # Build synthetic words each mapping to a specific token; add a second word to test mean over occurrences
        words = [f"w{i}" for i in range(12)]
        word_best = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0]
        mapping = {}
        for i, w in enumerate(words):
            # first 8 words map to pool[i], word8/9 share pool[0] to test averaging & multiplicity
            if i < 8:
                mapping[w] = [pool[i]]
            elif i == 8:
                mapping[w] = [pool[0], pool[0]]  # duplicate inside one word preserved by original loop
            else:
                mapping[w] = [pool[i]]
        # word0(0.9) + word8(0.0 twice) -> pool[0] rep_score = (0.9+0+0)/3 = 0.3; word1=0.8 -> pool[1] highest
        ftable = {pool[i]: (5000 - i * 3) for i in range(pool_size)}
        # add tie group at boundary with equal rep_score and different freq if requested
        if tie_at_boundary:
            for t in pool[20:25]:
                ftable[t] = 999  # same freq tie -> final tie-break token id
        encode_fn = lambda w: mapping[w]
        replay = PP.replay_rep_rank(words, word_best, ftable, encode_fn, orig_vocab=orig_vocab)
        rep_rank = replay["rep_rank"]
        freq_rank = replay["freq_rank"]
        tokens_json = {
            "locked_probe_words": list(words),
            "new_token_selection": {
                "rep256": rep_rank[:256], "freq256": freq_rank[:256],
                "rep_score_rank_sha256": C.sha256_obj(rep_rank),
                "freq_rank_sha256": C.sha256_obj(freq_rank),
            },
        }
        return words, replay, tokens_json, orig_vocab

    def test_replay_math_and_verified_candidate_lists(self):
        words, replay, tokens_json, ov = self._fixture(pool_size=800)
        # exact check on averaging/multiplicity
        # word0(0.9) + word8(0.1) appended twice (duplicate token in one word) -> (0.9 + 2*0.1)/3, not 2-value mean
        self.assertAlmostEqual(replay["rep_scores"][120818], (0.9 + 2 * 0.1) / 3, places=12)
        self.assertNotAlmostEqual(replay["rep_scores"][120818], (0.9 + 0.1) / 2, places=6)
        self.assertAlmostEqual(replay["rep_scores"][120819], 0.8, places=12)
        # top of rep_rank should be token 120819 (0.8) then next etc.
        self.assertEqual(replay["rep_rank"][0], 120819)

        out = PP.build_candidate_outputs(tokens_json, replay, lambda i: f"TOK_{i}", C, orig_vocab=ov, n_new_universe=1024)
        self.assertTrue(out["replay_verified"], out["replay_verification"])
        self.assertTrue(out["candidate_only"] and out["formal_recipe_unchanged"])
        r512 = out["rep512"]
        self.assertTrue(r512["candidate_only"] and r512["formal_recipe_unchanged"])
        self.assertEqual(r512["size_actual"], 512)
        self.assertTrue(r512["complete_size"])
        self.assertEqual(r512["sha256_obj"], C.sha256_obj(r512["q04_token_ids"]))
        self.assertTrue(r512["contains_entire_rep256"])
        for it in r512["items"]:
            self.assertEqual(it["q04_row_index"], it["q04_token_id"] - ov)
            self.assertFalse(it["is_extension_tail"])
            self.assertEqual(it["replay_rank_index"], it["candidate_index"])
            self.assertEqual(it["string"], f"TOK_{it['q04_token_id']}")

        r1024 = out["rep1024"]
        self.assertEqual(r1024["size_actual"], 1024)
        self.assertTrue(r1024["complete_size"])
        self.assertEqual(r1024["replay_rank_length"], 800)
        self.assertEqual(r1024["extension_count"], 224)
        self.assertTrue(r1024["extension_all_zero_freq"])
        self.assertTrue(r1024["set_equals_full_q04_new_universe"])
        self.assertEqual(set(r1024["q04_token_ids"]), set(range(ov, ov + 1024)))
        for i, it in enumerate(r1024["items"]):
            if i < 800:
                self.assertFalse(it["is_extension_tail"])
                self.assertEqual(it["replay_rank_index"], i)
            else:
                self.assertTrue(it["is_extension_tail"])
                self.assertIsNone(it["replay_rank_index"])
                self.assertEqual(it["rep_score"], 0.0)
        ext_ids = r1024["q04_token_ids"][800:]
        self.assertEqual(ext_ids, sorted(ext_ids))

    def test_pool_under_512_reports_incomplete_size(self):
        _, replay, tokens_json, ov = self._fixture(pool_size=300)
        out = PP.build_candidate_outputs(tokens_json, replay, lambda i: f"T{i}", C, orig_vocab=ov, n_new_universe=1024)
        self.assertTrue(out["replay_verified"])
        self.assertEqual(out["rep512"]["size_actual"], 300)
        self.assertFalse(out["rep512"]["complete_size"])

    def test_corrupted_sha_or_prefix_fails_closed_no_candidates(self):
        _, replay, tokens_json, ov = self._fixture(pool_size=800)
        bad_sha = copy.deepcopy(tokens_json)
        bad_sha["new_token_selection"]["rep_score_rank_sha256"] = "0" * 64
        out = PP.build_candidate_outputs(bad_sha, replay, lambda i: f"T{i}", C, orig_vocab=ov)
        self.assertFalse(out["replay_verified"])
        self.assertIsNone(out["rep512"])
        self.assertIsNone(out["rep1024"])
        self.assertTrue(out["candidate_only"] and out["formal_recipe_unchanged"])

        bad_prefix = copy.deepcopy(tokens_json)
        p = bad_prefix["new_token_selection"]["rep256"]
        p[0], p[1] = p[1], p[0]
        out2 = PP.build_candidate_outputs(bad_prefix, replay, lambda i: f"T{i}", C, orig_vocab=ov)
        self.assertFalse(out2["replay_verified"])
        self.assertFalse(out2["replay_verification"]["rep256_prefix_match"])
        self.assertIsNone(out2["rep512"])


class TestOutputAndReceiptGuards(unittest.TestCase):
    def test_out_path_never_inside_attempt_or_receipts_or_protected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adir = (root / "tasks/R49G01/attempt-2").resolve()
            adir.mkdir(parents=True)
            rdir = (root / "receipts").resolve()
            rdir.mkdir()
            sel = adir / "selection.json"
            sel.write_text("{}", encoding="utf-8")
            ctx = {"attempt_dir": adir, "input_hashes": {"sel": {"path": str(sel), "sha256": "x"}}}
            for bad in (adir / "post.json", rdir / "x.json", sel):
                with self.assertRaises(ValueError):
                    PP._validate_out_path(bad, root, ctx)
            ok = PP._validate_out_path(root / "analysis/R49G01/attempt-2/postprocess-v1.json", root, ctx)
            self.assertEqual(ok, (root / "analysis/R49G01/attempt-2/postprocess-v1.json").resolve())

    def test_receipt_resolution_strict(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "receipts").mkdir()
            hashes = {}
            rp = root / "receipts/R49G01.json"
            rp.write_text(json.dumps({"status": "RUNNING", "attempt": 2, "attempt_dir": str(root / "tasks/R49G01/attempt-2")}), encoding="utf-8")
            with self.assertRaises(PP.InputVerificationError):
                PP._receipt_attempt_dir(root, "R49G01", C, hashes, "R49G01")
            # receipt points to attempt-1 dir via traversal or mismatched path -> rejected
            (root / "tasks/R49G01/attempt-2").mkdir(parents=True)
            rp.write_text(json.dumps({"status": "DONE", "attempt": 2, "attempt_dir": str(root / "tasks/R49G01/attempt-1")}), encoding="utf-8")
            with self.assertRaises(PP.InputVerificationError):
                PP._receipt_attempt_dir(root, "R49G01", C, hashes, "R49G01")


if __name__ == "__main__":
    unittest.main()
