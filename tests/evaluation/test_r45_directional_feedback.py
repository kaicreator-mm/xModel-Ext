"""R4.5 T04A directional evaluation, family intervals and DEV feedback isolation.

Pure CPU deterministic fixtures; never a scientific adoption or training grant.
"""
import hashlib
import random
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock
import sacrebleu
from sacrebleu.metrics import CHRF
from xmodel_ext.contracts import (DatasetManifest, EvaluationReport, MatchedBudgetPlan,
                                  TrainingReceipt, canonical, digest, loads, record_identity)
from xmodel_ext.evaluation.directional import (PINNED_SACREBLEU_VERSION, Scored, compare,
                                               development_gate, paired_family_intervals,
                                               protocol_for, reference_complete, score)
from xmodel_ext.evaluation.lab import (bind_budget_gate, compare_pair, evaluation_summary,
                                       feedback_requests, next_candidate_version_request)
from xmodel_ext.evaluation.data_evolution import compare_data_arms
from xmodel_ext.workflow.df13_arms import redact_score

NS = "engineering_fixture"
H = "a" * 64
B = "b" * 64
C = "c" * 64
R_REF = "d" * 64
T_TEACHER = "e" * 64
VIEWS = {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
         "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
         "RETENTION": "RETENTION_ONLY"}
PROTO_SPEC = {"metric": "chrfpp", "decoding": "greedy", "fixture": "t04a"}
CONTROLS = {"max_new_tokens": 32, "do_sample": False}

# R39-R2 style case (#87 evidence): short sentences improve unweighted mean while
# a long sentence degrades enough pooled n-gram statistics to drop corpus chrF++.
LONG_REF = ("တစ်ရက်မှာ နေခြည် ပျောက်သွားပါက ကျွန်ုပ်တို့သည် အပြင်ဘက် ဆင်းသွားမည် မဟုတ်ပါဘူး။ "
            "လေဝင်ပေါက် သုံးခုကို ခေတ္တ ပိတ်ထားပါ။ အပြင်မှာ မိုးရွာနေပါသဖြင့် အိမ်ထဲတွင်သာ နေထိုင်ကြပါ။")
DIV_REFS = [LONG_REF,
            "မနက်ဖြန် မနက် ရှစ်နာရီ ခွဲတွင် ကျွန် ကျောင်းသို့ သွားမည်။",
            "ဒီမီးသီးကို အရေးပေါ် အခြေအနေတွင် သုံးနိုင်သည်။",
            "အစားအသောက်ကို အအေးခန်း ထဲတွင် သိမ်းထားပါ။"]
DIV_BASE = [LONG_REF, "မနက် ရှစ်နာရီ", "မီးသီး အရေးပေါ်", "အစားအသောက် အအေး"]
DIV_CAND = ["ကျွန်ုပ်တို့သည် အပြင်ဘက် ဆင်းသွားမည်။ မိုးရွာနေပါသည်။",
            DIV_REFS[1], DIV_REFS[2], DIV_REFS[3]]


def chrfpp():
    return CHRF(char_order=6, word_order=2, beta=2, lowercase=False)


def make_rows(pairs, role="DEV_SELECTION"):
    """pairs: sequence of (direction, group, source, target) -> canonical rows."""
    return [{"id": "%s-%03d" % (role[:2], i), "group": g, "role": role,
             "direction": d, "source": s, "target": t}
            for i, (d, g, s, t) in enumerate(pairs)]


def complete_outputs(rows, texts=None):
    out = []
    for i, r in enumerate(rows):
        text = texts[i] if texts is not None else r["target"]
        out.append({"id": r["id"], "text": text, "status": "COMPLETE"})
    return out


def manifest_for(rows, source_digest=H):
    role = rows[0]["role"]
    md = digest({"namespace": NS, "role": role, "view": VIEWS[role],
                 "source": source_digest, "rows": rows})
    return DatasetManifest(md, role, VIEWS[role], NS)


def run_score(rows, outputs, model=C, *, labels=None, blind_read=None,
              resamples=150, seed=41, domain_rules=None, role=None, controls=None):
    role = role or rows[0]["role"]
    manifest = manifest_for(rows)
    protocol = protocol_for(role, PROTO_SPEC)
    return score(manifest, rows, H, protocol, model, outputs, route_digest=H,
                 controls=controls or CONTROLS, severe_labels=labels,
                 domain_rules=domain_rules, blind_read=blind_read,
                 family_resamples=resamples, family_seed=seed)


def pair_scores(a, b, **sizes):
    return compare_pair(a, b, **{
        "baseline_asset": {"model_digest": B, "file_bytes": 100, "parameters": 80},
        "candidate_asset": {"model_digest": C, "file_bytes": 50, "parameters": 40},
        **sizes})


def resign_score(scored, mutate):
    """Build a digest-valid Scored from a modified declared report (tamper fixture)."""
    report = loads(scored.report_json)
    mutate(report)
    raw = canonical(report).decode()
    rc = scored.receipt
    receipt = EvaluationReport(rc.namespace, rc.role, rc.protocol_digest, rc.model_digest,
                               rc.manifest_digest, digest(report))
    return Scored(receipt, raw)


class DirectionalScoreTests(unittest.TestCase):
    def test_score_recomputation_and_canonical_digest(self):
        pairs = [
            ("zh-my", "f1", "source one", "မြန်မာ ဘာသာပြန်ချက် ပထမ"),
            ("zh-my", "f1", "source-2", "ဒုတိယ ဘာသာပြန်ချက်"),
            ("zh-my", "f2", "source-3", "တတိယ ဘာသာပြန်ချက် အသစ်"),
            ("my-zh", "f3", "ကျောင်းသို့ သွားမည်", "要去学校"),
            ("my-zh", "f4", "မီးသီး", "灯"),
        ]
        rows = make_rows(pairs)
        outs = complete_outputs(rows, [
            "မြန်မာ ဘာသာပြန်ချက် ပထမ", rows[1]["target"][:4], "omitted target text",
            "wrong", "灯"])
        outs[1]["status"] = "LENGTH"
        outs[3]["status"] = "FAILED"
        outs[4]["text"] = ""  # EMPTY (complete status, blank text)
        outs = [o for o in outs if o["id"] != rows[2]["id"]]  # omit a zh-my row -> MISSING
        labels = {r["id"]: "CLEAR" for r in rows}
        s = run_score(rows, outs, labels=labels)
        self.assertEqual(s.report_json, run_score(rows, outs, labels=labels).report_json)
        self.assertEqual(digest(s.report), s.receipt.result_digest)
        self.assertEqual(canonical(s.report).decode(), s.report_json)
        self.assertEqual(set(s.report["directions"]), {"zh-my", "my-zh"})
        self.assertLessEqual(set(s.report["directions"]), {"zh-my", "my-zh"})

        m = chrfpp()
        char = CHRF(char_order=6, word_order=0, beta=2, lowercase=False)
        for direction, gd in s.report["directions"].items():
            group = [r for r in rows if r["direction"] == direction]
            by_id = {o["id"]: o for o in outs}
            raw_h = [by_id[r["id"]]["text"] if r["id"] in by_id else "" for r in group]
            strict_h = [t if r["id"] in by_id and by_id[r["id"]]["status"] in ("COMPLETE", "EOS")
                        and by_id[r["id"]]["text"].strip() else "" for r, t in zip(group, raw_h)]
            refs = [r["target"] for r in group]
            n = len(group)
            self.assertEqual(gd["n"], n)
            self.assertAlmostEqual(gd["raw_chrfpp"], m.corpus_score(raw_h, [refs]).score, places=9)
            self.assertAlmostEqual(gd["strict_chrfpp"], m.corpus_score(strict_h, [refs]).score, places=9)
            self.assertAlmostEqual(gd["strict_chrf"], char.corpus_score(strict_h, [refs]).score, places=9)
            raw_sm = sum(m.sentence_score(h, [t]).score for h, t in zip(raw_h, refs)) / n
            strict_sm = sum(m.sentence_score(h, [t]).score for h, t in zip(strict_h, refs)) / n
            self.assertAlmostEqual(gd["raw_chrfpp_sentence_mean"], raw_sm, places=9)
            self.assertAlmostEqual(gd["strict_chrfpp_sentence_mean"], strict_sm, places=9)
            self.assertEqual(gd["intervals"]["strict_chrfpp"]["point"], gd["strict_chrfpp"])
            self.assertEqual(gd["intervals"]["strict_chrfpp_sentence_mean"]["point"],
                             gd["strict_chrfpp_sentence_mean"])

        # Missing outputs stay in denominator and score 0 under strict sentence mean.
        d = s.report["directions"]["zh-my"]
        self.assertEqual((d["n"], d["complete"]), (3, 1))
        self.assertEqual(d["status_counts"], {"COMPLETE": 1, "LENGTH": 1, "MISSING": 1})
        self.assertGreater(d["raw_chrfpp_sentence_mean"], d["strict_chrfpp_sentence_mean"])

        with self.assertRaises(ValueError):
            Scored(replace(s.receipt, result_digest=H), s.report_json)
        # Digest-bound receipt rejects modified report JSON.
        bad = loads(s.report_json)
        bad["directions"]["zh-my"]["strict_chrfpp"] = 99.0
        with self.assertRaises(ValueError):
            Scored(s.receipt, canonical(bad).decode())

    def test_sentence_positive_corpus_negative_divergence_blocks_win(self):
        pairs = [("zh-my", "f%d" % (i // 2), "src%d" % i, ref) for i, ref in enumerate(DIV_REFS)]
        rows = make_rows(pairs)
        labels = {r["id"]: "CLEAR" for r in rows}
        base = run_score(rows, complete_outputs(rows, DIV_BASE), model=B, labels=labels)
        cand = run_score(rows, complete_outputs(rows, DIV_CAND), model=C, labels=labels)

        bd = base.report["directions"]["zh-my"]
        cd = cand.report["directions"]["zh-my"]
        self.assertGreater(cd["strict_chrfpp_sentence_mean"], bd["strict_chrfpp_sentence_mean"])
        self.assertLess(cd["strict_chrfpp"], bd["strict_chrfpp"])

        # Recompute deltas independently from raw inputs with sacrebleu.
        m = chrfpp()
        bc = m.corpus_score(DIV_BASE, [DIV_REFS]).score
        cc = m.corpus_score(DIV_CAND, [DIV_REFS]).score
        bs = sum(m.sentence_score(h, [t]).score for h, t in zip(DIV_BASE, DIV_REFS)) / 4
        cs = sum(m.sentence_score(h, [t]).score for h, t in zip(DIV_CAND, DIV_REFS)) / 4
        self.assertAlmostEqual(cc - bc, cd["strict_chrfpp"] - bd["strict_chrfpp"], places=9)
        self.assertAlmostEqual(cs - bs, cd["strict_chrfpp_sentence_mean"] - bd["strict_chrfpp_sentence_mean"],
                               places=9)

        pair = pair_scores(base, cand)
        self.assertEqual(pair["role"], "DEV_SELECTION")
        m_dir = pair["metrics"]["zh-my"]
        self.assertGreater(m_dir["delta_sentence_chrfpp"], 0)
        self.assertLess(m_dir["delta_corpus_chrfpp"], 0)
        self.assertLess(m_dir["delta_chrfpp"], 0)
        self.assertTrue(m_dir["sentence_positive_corpus_negative"])
        self.assertTrue(m_dir["sentence_corpus_divergent"])
        self.assertFalse(m_dir["development_gate"]["passed"])
        self.assertIn("SENTENCE_POSITIVE_CORPUS_NEGATIVE", m_dir["development_gate"]["reasons"])
        self.assertFalse(pair["development_gate"]["passed"])
        self.assertEqual(pair["scientific_adoption"], "NOT_DETERMINED")
        kinds = [r["kind"] for r in feedback_requests(pair)["requests"]]
        self.assertIn("QUALITY_REGRESSION", kinds)
        self.assertIn("METRIC_DIVERGENCE_GAP", kinds)

        # Even when corpus chrF++ alone improves, unadjudicated semantics block a win.
        base2 = run_score(rows, complete_outputs(rows, ["x"] * 4), model=B)
        cand2 = run_score(rows, complete_outputs(rows, DIV_REFS), model=C)
        p2 = pair_scores(base2, cand2)
        self.assertGreater(p2["metrics"]["zh-my"]["delta_corpus_chrfpp"], 0)
        self.assertGreater(p2["metrics"]["zh-my"]["delta_sentence_chrfpp"], 0)
        self.assertEqual(p2["metrics"]["zh-my"]["candidate_semantic_status"], "PENDING_REVIEW")
        self.assertFalse(p2["development_gate"]["passed"])
        self.assertIn("SEMANTIC_PENDING_REVIEW", p2["metrics"]["zh-my"]["development_gate"]["reasons"])

    def test_length_cap_and_semantic_status_counts(self):
        pairs = [("zh-my", "g1", "s1", "မင်္ဂလာပါ ဆိုပါသည်"), ("zh-my", "g2", "s2", "ဒုတိယ ဝယ်ယူရေး"),
                 ("zh-my", "g3", "s3", "တတိယ ဈေး")]
        rows = make_rows(pairs)
        outs = complete_outputs(rows, ["မင်္ဂလာပါ ဆို", "", "တတိယ ဈေး"])
        outs[0]["status"] = "LENGTH"   # length cap, non-empty but not complete
        outs[1]["status"] = "FAILED"
        # Drop third output: MISSING (not a length cap).
        outs = outs[:2]
        s_none = run_score(rows, outs)
        d = s_none.report["directions"]["zh-my"]
        self.assertEqual(d["length_cap_count"], 1)
        self.assertAlmostEqual(d["length_cap_rate"], 1 / 3)
        self.assertEqual(d["complete"], 0)
        self.assertEqual(d["status_counts"], {"LENGTH": 1, "FAILED": 1, "MISSING": 1})
        self.assertEqual(d["semantic_status"], "PENDING_REVIEW")
        self.assertEqual(d["severe_count"], 0)
        self.assertIsNone(d["severe_rate"])
        self.assertIn("ADJUDICATION_MISSING", d["incomplete_markers"])
        self.assertIn("OUTPUTS_INCOMPLETE", d["incomplete_markers"])

        partial = run_score(rows, outs, labels={rows[0]["id"]: "CLEAR"})
        dp = partial.report["directions"]["zh-my"]
        self.assertEqual((dp["adjudicated"], dp["unadjudicated_count"]), (1, 2))
        self.assertEqual(dp["semantic_status"], "PENDING_REVIEW")
        self.assertIn("ADJUDICATION_INCOMPLETE", dp["incomplete_markers"])
        self.assertFalse(dp["adjudication_complete"])

        # Explicit UNKNOWN labels are still unadjudicated.
        unk = run_score(rows, outs, labels={r["id"]: "UNKNOWN" for r in rows})
        self.assertEqual(unk.report["directions"]["zh-my"]["semantic_status"], "PENDING_REVIEW")
        self.assertIn("ADJUDICATION_MISSING", unk.report["directions"]["zh-my"]["incomplete_markers"])

        # Severe with complete adjudication -> DEGRADED.
        sev_labels = {rows[0]["id"]: "SEVERE", rows[1]["id"]: "CLEAR", rows[2]["id"]: "CLEAR"}
        sev = run_score(rows, complete_outputs(rows, [r["target"] for r in rows]), labels=sev_labels)
        ds = sev.report["directions"]["zh-my"]
        self.assertEqual((ds["severe_count"], ds["semantic_status"]), (1, "DEGRADED"))
        self.assertEqual(ds["disputed_count"], 0)
        self.assertAlmostEqual(ds["severe_rate"], 1 / 3)
        self.assertEqual(ds["incomplete_markers"], [])
        self.assertTrue(ds["adjudication_complete"])

        # Disputed counts are explicit and leave semantic status pending review.
        dis_labels = {rows[0]["id"]: "DISPUTED", rows[1]["id"]: "CLEAR", rows[2]["id"]: "CLEAR"}
        dis = run_score(rows, complete_outputs(rows), labels=dis_labels)
        dd = dis.report["directions"]["zh-my"]
        self.assertEqual((dd["disputed_count"], dd["severe_count"]), (1, 0))
        self.assertAlmostEqual(dd["disputed_rate"], 1 / 3)
        self.assertEqual(dd["semantic_status"], "PENDING_REVIEW")
        self.assertIn("ADJUDICATION_DISPUTED", dd["incomplete_markers"])
        self.assertNotIn("ADJUDICATION_INCOMPLETE", dd["incomplete_markers"])

        clear = run_score(rows, complete_outputs(rows),
                          labels={r["id"]: "CLEAR" for r in rows})
        dc = clear.report["directions"]["zh-my"]
        self.assertEqual((dc["semantic_status"], dc["severe_rate"], dc["disputed_rate"]),
                         ("REVIEWED", 0, 0))
        self.assertEqual(dc["incomplete_markers"], [])

        for bad in ({"1": "MAYBE"}, "not-a-dict"):
            with self.assertRaises(ValueError):
                run_score(rows, outs, labels=bad)
        with self.assertRaises(ValueError):
            run_score(rows, outs, labels={}, blind_read={"source": "RAW REVIEWER COMMENT", "blinded": True})
        with self.assertRaises(ValueError):
            run_score(rows, outs, labels={}, blind_read={"source": "HUMAN_BLIND"})

    def test_blind_read_provenance_and_incomplete_markers_survive_redaction(self):
        rows = make_rows([("zh-my", "f1", "private-src-A", "private-tgt-A"),
                          ("my-zh", "f2", "private-src-B", "private-tgt-B")])
        outs = complete_outputs(rows, [rows[0]["target"], ""])
        labels = {rows[0]["id"]: "CLEAR"}  # incomplete

        agent = run_score(rows, outs, labels=labels,
                          blind_read={"source": "READER_AGENT_BLIND", "blinded": True})
        br = agent.report["blind_read"]
        self.assertEqual(br["source"], "READER_AGENT_BLIND")
        self.assertTrue(br["blinded"])
        self.assertFalse(br["independent_human_reader"])
        self.assertFalse(br["independent_human_certification"])
        self.assertIn("NOT_INDEPENDENT_HUMAN_CERTIFICATION", br["limitation"])
        self.assertEqual(agent.report["directions"]["zh-my"]["blind_read"], br)

        human = run_score(rows, outs, labels={r["id"]: "CLEAR" for r in rows},
                          blind_read={"source": "HUMAN_BLIND", "blinded": True})
        self.assertTrue(human.report["blind_read"]["independent_human_reader"])
        self.assertFalse(human.report["blind_read"]["independent_human_certification"])

        self_review = run_score(rows, outs, labels={r["id"]: "CLEAR" for r in rows},
                                blind_read={"source": "TEACHER_SELF_REVIEW", "blinded": False})
        self.assertIn("TEACHER_SELF_REVIEW", self_review.report["blind_read"]["limitation"])
        self.assertFalse(self_review.report["blind_read"]["independent_human_reader"])

        undeclared = run_score(rows, outs, labels=labels)
        self.assertEqual(undeclared.report["blind_read"]["source"], "UNDECLARED")
        self.assertEqual(run_score(rows, outs).report["blind_read"]["source"], "NONE")

        # Persisted redaction form retains aggregate intervals, family counts,
        # provenance and incomplete markers, and strips all text / stats arrays.
        red = redact_score(agent)
        self.assertEqual(red["directions"], agent.report["directions"])
        for d in red["directions"].values():
            self.assertIn("blind_read", d)
            self.assertIn("semantic_status", d)
            self.assertIn("incomplete_markers", d)
            self.assertIn("intervals", d)
            self.assertIn("family_count", d)
            self.assertIn("length_cap_count", d)
        raw = canonical(red).decode()
        for secret in ("private-src-A", "private-tgt-A", "private-src-B", "private-tgt-B"):
            self.assertNotIn(secret, raw)
        self.assertNotIn("chrfpp_stats", raw)
        self.assertNotIn("includes_output_text\",true", raw.replace(" ", ""))


class FamilyIntervalTests(unittest.TestCase):
    def setUp(self):
        # Unequal family sizes: zh-my 4 families (1,2,3,4 rows), my-zh 2 families (3,2 rows).
        pairs = []
        spec = [("zh-my", "fa", 1), ("zh-my", "fb", 2), ("zh-my", "fc", 3), ("zh-my", "fd", 4),
                ("my-zh", "ga", 3), ("my-zh", "gb", 2)]
        for d, g, count in spec:
            for j in range(count):
                pairs.append((d, g, "source-%s-%d" % (g, j),
                              "ဘာသာပြန်ရှည်ကြောင်း %s %d အသစ်ပါ။" % (g, j) if d == "zh-my"
                              else "参考译文家族 %s %d 号句子" % (g, j)))
        self.rows = make_rows(pairs)
        texts = []
        for i, r in enumerate(self.rows):
            texts.append(r["target"] if i % 3 else r["target"][:max(1, len(r["target"]) // 2)])
        self.base_outs = complete_outputs(self.rows, [r["target"] for r in self.rows])
        self.cand_outs = complete_outputs(self.rows, texts)
        # Candidate misses row 1 and length-caps row 4.
        self.cand_outs = [dict(o) for o in self.cand_outs if o["id"] != self.rows[1]["id"]]
        self.cand_outs[3]["status"] = "LENGTH"

    def test_family_counts_and_deterministic_intervals(self):
        labels = {r["id"]: "CLEAR" for r in self.rows}
        s1 = run_score(self.rows, self.cand_outs, resamples=200, seed=123, labels=labels)
        s2 = run_score(self.rows, self.cand_outs, resamples=200, seed=123, labels=labels)
        self.assertEqual(s1.report_json, s2.report_json)

        d = s1.report["directions"]
        self.assertEqual((d["zh-my"]["family_count"], d["zh-my"]["groups"]), (4, 4))
        self.assertEqual((d["my-zh"]["family_count"], d["my-zh"]["groups"]), (2, 2))
        self.assertEqual((d["zh-my"]["n"], d["my-zh"]["n"]), (10, 5))
        self.assertEqual(d["zh-my"]["complete"], 8)  # missing + length not complete
        for name, fc in (("zh-my", 4), ("my-zh", 2)):
            iv = d[name]["intervals"]
            self.assertEqual(iv["method"], "FAMILY_CLUSTER_BOOTSTRAP_PERCENTILE")
            self.assertEqual((iv["family_count"], iv["n"]), (fc, d[name]["n"]))
            self.assertEqual((iv["resamples"], iv["seed"]), (200, 123))
            for key in ("raw_chrfpp", "strict_chrfpp",
                        "raw_chrfpp_sentence_mean", "strict_chrfpp_sentence_mean"):
                blk = iv[key]
                self.assertEqual(set(blk), {"point", "low", "high"})
                self.assertLessEqual(blk["low"], blk["high"])
                self.assertTrue(0.0 <= blk["low"] <= blk["high"] <= 100.0)

        # Permuting input rows and outputs leaves all direction aggregates/intervals identical.
        perm = list(range(len(self.rows)))
        random.Random(7).shuffle(perm)
        rows_shuf = [self.rows[i] for i in perm]
        outs_shuf = [self.cand_outs[i] for i in range(len(self.cand_outs))]
        random.Random(9).shuffle(outs_shuf)
        s3 = run_score(rows_shuf, outs_shuf, resamples=200, seed=123, labels=labels)
        self.assertEqual(s3.report["directions"], s1.report["directions"])

        # Different seed produces different intervals on non-degenerate distribution.
        s4 = run_score(self.rows, self.cand_outs, resamples=200, seed=999, labels=labels)
        iv1 = d["zh-my"]["intervals"]
        iv4 = s4.report["directions"]["zh-my"]["intervals"]
        self.assertNotEqual(iv1["strict_chrfpp_sentence_mean"], iv4["strict_chrfpp_sentence_mean"])

        # Zero resamples disables intervals but keeps point metrics and family counts.
        s0 = run_score(self.rows, self.cand_outs, resamples=0, labels=labels)
        self.assertIsNone(s0.report["directions"]["zh-my"]["intervals"])
        self.assertEqual(s0.report["directions"]["zh-my"]["family_count"], 4)
        self.assertIn("strict_chrfpp_sentence_mean", s0.report["directions"]["zh-my"])

    def test_independent_interval_recomputation(self):
        # Independently re-run family bootstrap on zh-my using public sacrebleu API.
        labels = {r["id"]: "CLEAR" for r in self.rows}
        s = run_score(self.rows, self.cand_outs, resamples=120, seed=77, labels=labels)
        group = [r for r in self.rows if r["direction"] == "zh-my"]
        by_id = {o["id"]: o for o in self.cand_outs}
        fams = sorted({r["group"] for r in group})
        fmap = {g: sorted([r for r in group if r["group"] == g], key=lambda r: r["id"]) for g in fams}
        rng = random.Random(77)
        strict_c, strict_sm = [], []
        m = chrfpp()
        for _ in range(120):
            draws = [rng.randrange(len(fams)) for _ in range(len(fams))]
            hyps, refs = [], []
            for fi in draws:
                for r in fmap[fams[fi]]:
                    o = by_id.get(r["id"])
                    valid = o is not None and o["status"] in ("COMPLETE", "EOS") and o["text"].strip()
                    hyps.append(o["text"] if valid else "")
                    refs.append(r["target"])
            strict_c.append(m.corpus_score(hyps, [refs]).score)
            strict_sm.append(sum(m.sentence_score(h, [t]).score for h, t in zip(hyps, refs)) / len(hyps))
        strict_c.sort()
        strict_sm.sort()
        tail = (1.0 - 0.95) / 2.0

        def pct(vals, q):
            pos = (len(vals) - 1) * q
            lo = int(pos)
            hi = min(lo + 1, len(vals) - 1)
            return vals[lo] * (1.0 - (pos - lo)) + vals[hi] * (pos - lo)

        iv = s.report["directions"]["zh-my"]["intervals"]
        self.assertAlmostEqual(iv["strict_chrfpp"]["low"], pct(strict_c, tail), places=6)
        self.assertAlmostEqual(iv["strict_chrfpp"]["high"], pct(strict_c, 1 - tail), places=6)
        self.assertAlmostEqual(iv["strict_chrfpp_sentence_mean"]["low"], pct(strict_sm, tail), places=6)
        self.assertAlmostEqual(iv["strict_chrfpp_sentence_mean"]["high"], pct(strict_sm, 1 - tail), places=6)

    def test_paired_delta_intervals_aggregate_only_and_deterministic(self):
        labels = {r["id"]: "CLEAR" for r in self.rows}
        base = run_score(self.rows, self.base_outs, model=B, resamples=100, seed=5, labels=labels)
        cand = run_score(self.rows, self.cand_outs, model=C, resamples=100, seed=5, labels=labels)
        p1 = pair_scores(base, cand)
        p2 = pair_scores(base, cand)
        self.assertEqual(p1["comparison_digest"], p2["comparison_digest"])
        for direction, fc in (("zh-my", 4), ("my-zh", 2)):
            m = p1["metrics"][direction]
            div = m["delta_intervals"]
            self.assertIsNotNone(div)
            self.assertEqual(div["method"], "PAIRED_FAMILY_CLUSTER_BOOTSTRAP_PERCENTILE")
            self.assertEqual(div["family_count"], fc)
            self.assertEqual(div["n"], m["n"])
            self.assertAlmostEqual(div["delta_chrfpp"]["point"], m["delta_corpus_chrfpp"], places=9)
            self.assertAlmostEqual(div["delta_sentence_chrfpp"]["point"], m["delta_sentence_chrfpp"],
                                   places=9)
            for key in ("delta_chrfpp", "delta_sentence_chrfpp"):
                self.assertLessEqual(div[key]["low"], div[key]["high"])


class MissingReferenceAndBudgetTests(unittest.TestCase):
    def _fixture_scores(self, role="DEV_SELECTION", rows_n=4):
        view_role = role
        pairs = []
        for i in range(rows_n):
            d = "zh-my" if i % 2 == 0 else "my-zh"
            tgt = "参考目标译文-%d-句" % i if d == "my-zh" else "မူရင်းဘာသာပြန်ချက်-%d" % i
            pairs.append((d, "fam%d" % i, "原文来源-%d" % i if d == "my-zh" else "source-%d" % i, tgt))
        rows = make_rows(pairs, role=view_role)
        clear = {r["id"]: "CLEAR" for r in rows}
        base = run_score(rows, complete_outputs(rows, [r["target"][:-2] + "改" for r in rows]),
                         model=B, labels=clear)
        cand = run_score(rows, complete_outputs(rows), model=C, labels=clear)
        return rows, base, cand

    def test_missing_outputs_stay_in_denominator_and_block_win(self):
        rows, base, _ = self._fixture_scores()
        # Candidate answers half the rows perfectly (missing rest), still beating weak baseline.
        half = complete_outputs(rows[:2])
        clear = {r["id"]: "CLEAR" for r in rows}
        cand = run_score(rows, half, model=C, labels=clear)
        for d, gd in cand.report["directions"].items():
            self.assertEqual(gd["n"], sum(1 for r in rows if r["direction"] == d))
            self.assertEqual(gd["complete"], 1)
            self.assertIn("OUTPUTS_INCOMPLETE", gd["incomplete_markers"])
        p = pair_scores(base, cand)
        self.assertFalse(p["development_gate"]["passed"])
        for d, m in p["metrics"].items():
            self.assertIn("CANDIDATE_OUTPUTS_INCOMPLETE", m["development_gate"]["reasons"])

    def test_missing_reference_rejected_in_score_and_comparison(self):
        rows, base, cand = self._fixture_scores()
        bad_rows = [dict(r) for r in rows]
        bad_rows[0]["target"] = "   "
        with self.assertRaises(ValueError):
            run_score(bad_rows, complete_outputs(rows))
        no_target = [dict(r) for r in rows]
        del no_target[0]["target"]
        # Rebuild manifest matching malformed rows so only reference validation can reject.
        m_bad = DatasetManifest(digest({"namespace": NS, "role": "DEV_SELECTION",
                                        "view": VIEWS["DEV_SELECTION"], "source": H, "rows": no_target}),
                                "DEV_SELECTION", VIEWS["DEV_SELECTION"], NS)
        with self.assertRaises(ValueError):
            score(m_bad, no_target, H, protocol_for("DEV_SELECTION", PROTO_SPEC), C, [],
                  route_digest=H, controls=CONTROLS)

        # Synthetic declared report carrying missing_reference_count cannot declare a win.
        target_dir = next(iter(cand.report["directions"]))
        cand_missing_ref = resign_score(cand, lambda rep: (
            rep["directions"][target_dir].update(missing_reference_count=1, reference_count=0)))
        p = pair_scores(base, cand_missing_ref)
        self.assertFalse(p["development_gate"]["passed"])
        self.assertIn("MISSING_REFERENCE", p["metrics"][target_dir]["development_gate"]["reasons"])
        self.assertEqual(p["scientific_adoption"], "NOT_DETERMINED")
        self.assertFalse(development_gate(base.report["directions"][target_dir],
                                          cand.report["directions"][target_dir],
                                          budget_matched=False)["passed"])

        # Missing reference inside compare_data_arms also blocks comparison/feedback.
        result = self._compare_data_arms(candidate_dev=cand_missing_ref)
        self.assertFalse(result["comparable"])
        self.assertIn("MISSING_REFERENCE", result["reasons"])
        self.assertIsNone(result["dev"])
        self.assertIsNone(result["next_candidate_version"])
        self.assertEqual(result["feedback"]["state"], "HOLD")

    def _training_pair(self, c_updates=4, c_tokens=128, c_kwargs=None):
        controls = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "3" * 64, "4" * 64, B, "5" * 64, digest(controls))
        bid = record_identity(budget)
        r = TrainingReceipt(NS, bid, B, "3" * 64, B, 4, 128, 7)
        c = TrainingReceipt(NS, bid, B, "4" * 64, C, c_updates, c_tokens, 7)
        if c_kwargs:
            c = replace(c, **c_kwargs)
        return budget, r, c, controls

    def _score_role(self, role, model, good=True):
        rows = self._score_rows(role)
        labels = {r["id"]: "CLEAR" for r in rows}
        texts = [r["target"] for r in rows] if good else ["wrong translation text" for r in rows]
        return run_score(rows, complete_outputs(rows, texts), model=model, labels=labels, role=role)

    @staticmethod
    def _score_rows(role):
        pairs = [("zh-my", "famA", "private-src-A-%d" % i, "私隐参考译文甲%d" % i) for i in range(3)]
        pairs += [("my-zh", "famB", "private-src-B-%d" % i, "私隐参考译文乙%d" % i) for i in range(2)]
        return make_rows(pairs, role=role)

    def _compare_data_arms(self, *, r=None, c=None, candidate_dev=None):
        budget, r0, c0, controls = self._training_pair()
        r, c = r or r0, c or c0
        bdev, cdev = self._score_role("DEV_SELECTION", B, False), self._score_role("DEV_SELECTION", C, True)
        bret, cret = self._score_role("RETENTION", B, True), self._score_role("RETENTION", C, False)
        return compare_data_arms(
            budget, r, c, bdev, candidate_dev or cdev, bret, cret, controls=controls,
            baseline_actual_controls=controls, candidate_actual_controls=controls)

    def test_budget_mismatch_and_hold_cannot_win_or_request_version(self):
        # directional.compare rejects token mismatch without metrics.
        controls = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0,
                    "trainable_parameters_digest": H, "rank": 8, "learning_rate": 0.001}
        budget = MatchedBudgetPlan(NS, H, "3" * 64, "4" * 64, B, H, digest(controls))
        bid = record_identity(budget)
        r = TrainingReceipt(NS, bid, B, "3" * 64, R_REF, 4, 128, 7)
        c_bad = TrainingReceipt(NS, bid, B, "4" * 64, C, 4, 999, 7)
        rows = self._score_rows("DEV_SELECTION")
        b = run_score(rows, complete_outputs(rows), model=B)
        t = run_score(rows, complete_outputs(rows), model=T_TEACHER)
        ref = run_score(rows, complete_outputs(rows), model=R_REF)
        cand = run_score(rows, complete_outputs(rows), model=C)
        receipt, report = compare(b, t, ref, cand, r, c_bad, budget, controls,
                                  reference_actual_controls=controls, candidate_actual_controls=controls)
        self.assertFalse(receipt.comparable)
        self.assertEqual(report["reasons"], ["TOKENS"])
        self.assertEqual(report["metrics"], {})
        self.assertEqual(report["scientific_adoption"], "NOT_DETERMINED")

        # compare_data_arms holds feedback and next-candidate-version on budget mismatch.
        result = self._compare_data_arms(c=self._training_pair(c_updates=2)[2])
        self.assertFalse(result["comparable"])
        self.assertIn("UPDATES", result["reasons"])
        self.assertEqual(result["feedback"], {"state": "HOLD", "requests": []})
        self.assertIsNone(result["dev"])
        self.assertIsNone(result["next_candidate_version"])
        self.assertFalse(result["training_authorized"])

        snap_digest = H
        for hold_src in (result["feedback"], {"state": "HOLD", "requests": [], "role": "DEV_SELECTION"}):
            with self.assertRaises(ValueError):
                next_candidate_version_request(hold_src, base_snapshot_digest=snap_digest)

    def test_directional_compare_missing_reference_and_divergence_metrics(self):
        budget, r, c, tc = self._training_pair()
        tc = dict(tc, trainable_parameters_digest=H, rank=8, learning_rate=0.001)
        budget = replace(budget, parameters_digest=digest(tc))
        r = replace(r, budget_digest=record_identity(budget), artifact_digest=R_REF,
                    manifest_digest=budget.reference_manifest_digest)
        c = replace(c, budget_digest=record_identity(budget), artifact_digest=C,
                    manifest_digest=budget.teacher_manifest_digest)
        rows = self._score_rows("DEV_SELECTION")
        b = run_score(rows, complete_outputs(rows), model=B)
        t = run_score(rows, complete_outputs(rows), model=T_TEACHER)
        ref = run_score(rows, complete_outputs(rows, ["x"] * len(rows)), model=R_REF)
        cand = run_score(rows, complete_outputs(rows), model=C)
        _, ok_rep = compare(b, t, ref, cand, r, c, budget, tc,
                            reference_actual_controls=tc, candidate_actual_controls=tc)
        self.assertIn("candidate_minus_reference_sentence_chrfpp", ok_rep["metrics"]["zh-my"])
        self.assertIn("sentence_corpus_divergent", ok_rep["metrics"]["zh-my"])
        ref_bad = resign_score(ref, lambda rep: (
            rep["directions"]["zh-my"].update(missing_reference_count=1)))
        receipt, bad_rep = compare(b, t, ref_bad, cand, r, c, budget, tc,
                                   reference_actual_controls=tc, candidate_actual_controls=tc)
        self.assertFalse(receipt.comparable)
        self.assertIn("MISSING_REFERENCE", bad_rep["reasons"])
        self.assertEqual(bad_rep["metrics"], {})


class FeedbackAndRoleIsolationTests(unittest.TestCase):
    SECRET_TGT = "ZXQ_TARGET_SECRET_771"
    SECRET_SRC = "ZXQ_SOURCE_SECRET_882"
    SECRET_OUT = "ZXQ_OUTPUT_SECRET_993"

    def setUp(self):
        pairs = [
            ("zh-my", "f1", self.SECRET_SRC + "-1", self.SECRET_TGT + "-1 你好"),
            ("zh-my", "f2", self.SECRET_SRC + "-2", "မင်္ဂလာပါ ဒုတိယ"),
            ("my-zh", "f3", self.SECRET_SRC + "-3", self.SECRET_TGT + "-3 中文"),
            ("my-zh", "f4", self.SECRET_SRC + "-4", "你好世界朋友"),
        ]
        self.rows = make_rows(pairs, role="DEV_SELECTION")
        # Candidate: one perfect, one wrong, one length-capped, one missing.
        outs = complete_outputs(self.rows, [self.rows[0]["target"], "完全错误的输出 " + self.SECRET_OUT,
                                            "截断", "unused"])
        outs[2]["status"] = "LENGTH"
        self.cand_outs = outs[:3]
        self.labels_c = {rows_id: "CLEAR" for rows_id in
                         [r["id"] for r in self.rows]} | {self.rows[0]["id"]: "SEVERE"}

    def _pair(self, role="DEV_SELECTION"):
        role_rows = [dict(r, role=role) for r in self.rows]
        labels_b = {r["id"]: "CLEAR" for r in role_rows}
        b = run_score(role_rows, complete_outputs(role_rows), model=B, labels=labels_b,
                      blind_read={"source": "HUMAN_BLIND", "blinded": True})
        c_labels = dict(self.labels_c) if role != "DEV_SELECTION" else self.labels_c
        c = run_score(role_rows, self.cand_outs, model=C, labels=c_labels,
                      blind_read={"source": "READER_AGENT_BLIND", "blinded": True})
        return pair_scores(b, c)

    def test_feedback_redaction_and_integrity(self):
        pair = self._pair("DEV_SELECTION")
        feedback = feedback_requests(pair)
        self.assertEqual(feedback["state"], "CANDIDATE_REQUESTS")
        self.assertEqual(feedback["role"], "DEV_SELECTION")
        self.assertFalse(feedback["includes_reference_text"])
        self.assertFalse(feedback["includes_output_text"])

        snap = b'{"base":"candidate-snapshot"}\n'
        snap_digest = hashlib.sha256(snap).hexdigest()
        req = next_candidate_version_request(pair, base_snapshot_digest=snap_digest,
                                             base_snapshot=snap)
        req_from_fb = next_candidate_version_request(feedback, base_snapshot_digest=snap_digest)
        self.assertEqual(req_from_fb["state"], "CANDIDATE_VERSION_REQUEST")
        self.assertTrue(req_from_fb["requests"])

        for artifact in (pair, feedback, req, req_from_fb):
            blob = canonical(artifact).decode() + str(artifact)
            for secret in (self.SECRET_TGT, self.SECRET_SRC, self.SECRET_OUT, "完全错误的输出"):
                self.assertNotIn(secret, blob)
            self.assertNotIn("chrfpp_stats", blob)

        # Integrity and request allowlist enforcement.
        bad_pair = loads(canonical(pair).decode())
        bad_pair["metrics"]["zh-my"]["delta_chrfpp"] = -999.0
        with self.assertRaises(ValueError):
            feedback_requests(bad_pair)
        with self.assertRaises(ValueError):
            next_candidate_version_request(bad_pair, base_snapshot_digest=snap_digest)

        forged_fb = dict(feedback, requests=list(feedback["requests"]) + [
            {"direction": "zh-my", "kind": self.SECRET_OUT, "observed_count": 1}])
        with self.assertRaises(ValueError):
            next_candidate_version_request(forged_fb, base_snapshot_digest=snap_digest)

        forged_rule = dict(feedback, requests=[
            {"direction": "zh-my", "kind": "DOMAIN_RULE_GAP",
             "rule": self.SECRET_OUT + " raw sentence text", "observed_count": 1}])
        with self.assertRaises(ValueError):
            next_candidate_version_request(forged_rule, base_snapshot_digest=snap_digest)
        ok_rule = dict(feedback, requests=[
            {"direction": "zh-my", "kind": "DOMAIN_RULE_GAP", "rule": "empty", "observed_count": 2}])
        ok_req = next_candidate_version_request(ok_rule, base_snapshot_digest=snap_digest)
        self.assertEqual(ok_req["requests"], [
            {"direction": "zh-my", "kind": "DOMAIN_RULE_GAP", "rule": "empty", "observed_count": 2}])

        forged_ns = dict(feedback, namespace=self.SECRET_SRC)
        with self.assertRaises(ValueError):
            next_candidate_version_request(forged_ns, base_snapshot_digest=snap_digest)

    def test_next_candidate_version_request_fields_and_snapshot_preservation(self):
        pair = self._pair("DEV_SELECTION")
        before_pair = canonical(pair)
        snap = b'original-snapshot-line-1\noriginal-snapshot-line-2\n'
        snap_digest = hashlib.sha256(snap).hexdigest()

        req = next_candidate_version_request(pair, base_snapshot_digest=snap_digest,
                                             base_snapshot=snap)
        self.assertEqual(req["request_digest"], digest({k: v for k, v in req.items() if k != "request_digest"}))
        self.assertEqual(req["scope"], "NEXT_CANDIDATE_VERSION_REQUEST")
        self.assertEqual(req["role"], "DEV_SELECTION")
        self.assertEqual(req["target_role"], "FIT")
        self.assertEqual(req["base_snapshot_digest"], snap_digest)
        self.assertEqual(req["parent_snapshot_digest"], snap_digest)
        self.assertTrue(req["original_snapshot_preserved"])
        self.assertFalse(req["overwrite_base_snapshot"])
        self.assertFalse(req["training_authorized"])
        self.assertEqual(req["data_admission"], "UNKNOWN")
        self.assertEqual(req["scientific_adoption"], "NOT_DETERMINED")
        self.assertFalse(req["includes_reference_text"])
        self.assertFalse(req["includes_output_text"])

        zg = req["aggregate_gaps"]["zh-my"]
        self.assertEqual(zg["n"], 2)
        self.assertEqual(zg["family_count"], 2)
        self.assertEqual(zg["completion_gap_count"], 0)
        self.assertEqual(zg["length_cap_count"], 0)
        mg = req["aggregate_gaps"]["my-zh"]
        self.assertEqual(mg["completion_gap_count"], 2)  # 1 length-capped + 1 missing
        self.assertEqual(mg["length_cap_count"], 1)

        all_gaps = req["aggregate_gaps"]
        self.assertEqual(sum(g["n"] for g in all_gaps.values()), len(self.rows))
        self.assertEqual(sum(g["length_cap_count"] for g in all_gaps.values()), 1)
        self.assertTrue(all(g["semantic_status"] in ("PENDING_REVIEW", "DEGRADED", "REVIEWED")
                            for g in all_gaps.values()))

        kinds = {r["kind"] for r in req["requests"]}
        self.assertIn("COMPLETION_GAP", kinds)
        self.assertIn("LENGTH_CAP_GAP", kinds)
        self.assertIn("SEVERE_SEMANTIC_GAP", kinds)
        self.assertIn("QUALITY_REGRESSION", kinds)

        # Original snapshot bytes and input pair are untouched.
        self.assertEqual(hashlib.sha256(snap).hexdigest(), snap_digest)
        self.assertEqual(canonical(pair), before_pair)

        # Invalid or mismatched snapshot binding is refused.
        with self.assertRaises(ValueError):
            next_candidate_version_request(pair, base_snapshot_digest=H, base_snapshot=snap)
        with self.assertRaises(ValueError):
            next_candidate_version_request(pair, base_snapshot_digest="not-sha256")
        with self.assertRaises(ValueError):
            next_candidate_version_request(pair, base_snapshot_digest=snap_digest,
                                           base_snapshot=snap.decode())

    def test_role_isolation_and_hold_refusal(self):
        snap_digest = "f" * 64
        for role in ("INDEPENDENT_EVAL", "RETENTION"):
            pair = self._pair(role)
            fb = feedback_requests(pair)
            self.assertEqual(fb["state"], "HOLD")
            self.assertEqual(fb["requests"], [])
            with self.assertRaises(ValueError):
                next_candidate_version_request(pair, base_snapshot_digest=snap_digest)
            with self.assertRaises(ValueError):
                next_candidate_version_request(fb, base_snapshot_digest=snap_digest)

    def test_compare_data_arms_dev_only_feedback_and_isolation(self):
        controls = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "6" * 64, "7" * 64, B, "8" * 64, digest(controls))
        bid = record_identity(budget)
        r = TrainingReceipt(NS, bid, B, "6" * 64, B, 4, 128, 7)
        c = TrainingReceipt(NS, bid, B, "7" * 64, C, 4, 128, 7)

        # DEV uses 4 rows (clean improvement), RETENTION uses 7 rows (severe regression).
        dev_rows = make_rows([("zh-my", "d%d" % i, "dev-src-%d" % i, "dev-target-%d" % i) for i in range(4)],
                             role="DEV_SELECTION")
        ret_rows = make_rows([("zh-my", "r%d" % i, "ret-src-%d" % i, "ret-target-%d" % i) for i in range(7)],
                             role="RETENTION")

        def sc(rows, model, texts):
            labels = {row["id"]: "CLEAR" for row in rows}
            return run_score(rows, complete_outputs(rows, texts), model=model, labels=labels)

        bdev = sc(dev_rows, B, [t + "尾" for t in [x["target"] for x in dev_rows]])
        cdev = sc(dev_rows, C, [x["target"] for x in dev_rows])  # perfect DEV
        bret = sc(ret_rows, B, [x["target"] for x in ret_rows])
        cret = sc(ret_rows, C, ["全错" + x["id"] for x in ret_rows])  # bad RETENTION

        result = compare_data_arms(budget, r, c, bdev, cdev, bret, cret, controls=controls,
                                   baseline_actual_controls=controls, candidate_actual_controls=controls)
        self.assertTrue(result["comparable"])
        self.assertEqual(result["feedback"]["requests"], [])
        self.assertTrue(result["retention_capability"]["regressed"])
        req = result["next_candidate_version"]
        self.assertIsNotNone(req)
        self.assertEqual(req["base_snapshot_digest"], budget.common_fit_digest)
        self.assertEqual(req["role"], "DEV_SELECTION")
        self.assertEqual(req["requests"], [])
        self.assertFalse(req["has_gaps"])
        self.assertEqual(result["retention"]["role"], "RETENTION")
        self.assertEqual(result["adoption"], "NOT_DETERMINED")
        self.assertFalse(result["training_authorized"])

        # Now swap: DEV regresses while RETENTION is perfect -> next-candidate-version
        # carries ONLY DEV aggregate gaps (DEV n=4, never RETENTION n=7).
        bdev2 = sc(dev_rows, B, [x["target"] for x in dev_rows])
        cdev2 = sc(dev_rows, C, ["差" + str(i) for i in range(len(dev_rows))])
        cret2 = sc(ret_rows, C, [x["target"] for x in ret_rows])
        result2 = compare_data_arms(budget, r, c, bdev2, cdev2, bret, cret2, controls=controls,
                                    baseline_actual_controls=controls, candidate_actual_controls=controls)
        self.assertTrue(result2["comparable"])
        self.assertFalse(result2["retention_capability"]["regressed"])
        req2 = result2["next_candidate_version"]
        self.assertEqual(req2["role"], "DEV_SELECTION")
        self.assertEqual(req2["base_snapshot_digest"], budget.common_fit_digest)
        self.assertEqual(sum(g["n"] for g in req2["aggregate_gaps"].values()), 4)
        self.assertTrue(all(g["n"] == 4 for g in req2["aggregate_gaps"].values()))
        self.assertIn("QUALITY_REGRESSION", {q["kind"] for q in req2["requests"]})
        # Retention identifiers/groups never appear in DEV feedback.
        blob = (canonical(result2["feedback"]) + canonical(req2)).decode()
        self.assertNotIn("ret-src", blob)
        self.assertNotIn("ret-target", blob)
        self.assertNotIn("famR", blob)


class ReviewerPreReviewRegressionTests(unittest.TestCase):
    """Negative regressions for independent T04A pre-review findings."""

    def _rows(self, role="DEV_SELECTION", n=4):
        return make_rows([("zh-my", "f%d" % (i % 2), "源文本%d" % i, "မူရင်းဘာသာပြန်%d" % i)
                          for i in range(n)], role=role)

    def test_missing_reference_key_absence_is_unknown_and_fails_closed(self):
        rows = self._rows()
        labels = {r["id"]: "CLEAR" for r in rows}
        base = run_score(rows, complete_outputs(rows, [r["target"] + "尾" for r in rows]),
                         model=B, labels=labels)
        cand = run_score(rows, complete_outputs(rows), model=C, labels=labels)
        tdir = "zh-my"
        self.assertTrue(reference_complete(base.report["directions"][tdir]))
        self.assertTrue(reference_complete(cand.report["directions"][tdir]))
        # Positive control: explicit reference fields and verified budget can pass.
        self.assertTrue(development_gate(base.report["directions"][tdir],
                                         cand.report["directions"][tdir],
                                         budget_matched=True)["passed"])

        def pop_key(key, on_candidate=True):
            target = cand if on_candidate else base
            def m(rep):
                rep["directions"][tdir].pop(key, None)
            return resign_score(target, m)

        cases = [
            ("cand missing missing_reference_count", base, pop_key("missing_reference_count")),
            ("cand missing reference_count", base, pop_key("reference_count")),
            ("base missing missing_reference_count", pop_key("missing_reference_count", False), cand),
            ("base missing reference_count", pop_key("reference_count", False), cand),
        ]
        for name, b_s, c_s in cases:
            with self.subTest(case=name):
                p = pair_scores(b_s, c_s)
                m = p["metrics"][tdir]
                self.assertFalse(m["development_gate"]["passed"])
                self.assertIn("MISSING_REFERENCE", m["development_gate"]["reasons"])
                self.assertFalse(p["development_gate"]["passed"])
                self.assertIn("MISSING_REFERENCE", p["development_gate"]["reasons"])
                b_dir = loads(b_s.report_json)["directions"][tdir]
                c_dir = loads(c_s.report_json)["directions"][tdir]
                if "missing_reference_count" not in b_dir:
                    self.assertIsNone(m["baseline_missing_reference_count"])
                if "missing_reference_count" not in c_dir:
                    self.assertIsNone(m["candidate_missing_reference_count"])
                if "reference_count" not in b_dir:
                    self.assertIsNone(m["baseline_reference_count"])
                if "reference_count" not in c_dir:
                    self.assertIsNone(m["candidate_reference_count"])
                # compare_data_arms refuses to compare or emit DEV feedback/version.
                res = self._data_arms_override(
                    baseline_dev=b_s if b_s is not base else None,
                    candidate_dev=c_s if c_s is not cand else None)
                self.assertFalse(res["comparable"])
                self.assertIn("MISSING_REFERENCE", res["reasons"])
                self.assertIsNone(res["dev"])
                self.assertEqual(res["feedback"]["state"], "HOLD")
                self.assertIsNone(res["next_candidate_version"])

        # Unknown / wrong-typed values also fail closed without TypeError.
        for bad in (None, "0", False, True, -1, 1):
            c_bad = resign_score(cand, lambda rep, v=bad: rep["directions"][tdir].update(
                missing_reference_count=v))
            gate = development_gate(base.report["directions"][tdir],
                                    c_bad.report["directions"][tdir], budget_matched=True)
            self.assertFalse(gate["passed"])
            self.assertIn("MISSING_REFERENCE", gate["reasons"])
            self.assertFalse(reference_complete(c_bad.report["directions"][tdir]))
        for bad_n in (None, "4", 0, 3):
            c_bad = resign_score(cand, lambda rep, v=bad_n: rep["directions"][tdir].update(
                reference_count=v))
            self.assertFalse(reference_complete(c_bad.report["directions"][tdir]))
            self.assertIn("MISSING_REFERENCE",
                          development_gate(base.report["directions"][tdir],
                                           c_bad.report["directions"][tdir],
                                           budget_matched=True)["reasons"])

        # directional.compare also fails closed on key absence.
        tc = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "3" * 64, "4" * 64, B, H, digest(tc))
        bid = record_identity(budget)
        r = TrainingReceipt(NS, bid, B, "3" * 64, R_REF, 4, 128, 7)
        c = TrainingReceipt(NS, bid, B, "4" * 64, C, 4, 128, 7)
        cand_absent = pop_key("reference_count")
        b0 = run_score(rows, complete_outputs(rows), model=B, labels=labels)
        t0 = run_score(rows, complete_outputs(rows), model=T_TEACHER, labels=labels)
        r0 = run_score(rows, complete_outputs(rows), model=R_REF, labels=labels)
        receipt, report = compare(b0, t0, r0, cand_absent, r, c, budget, tc,
                                  reference_actual_controls=tc, candidate_actual_controls=tc)
        self.assertFalse(receipt.comparable)
        self.assertIn("MISSING_REFERENCE", report["reasons"])
        self.assertEqual(report["metrics"], {})

    def _data_arms_override(self, baseline_dev=None, candidate_dev=None, c_tokens=128):
        controls = {"seed": 7, "max_steps": 4, "token_tolerance": 0, "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "6" * 64, "7" * 64, B, H, digest(controls))
        bid = record_identity(budget)
        r = TrainingReceipt(NS, bid, B, "6" * 64, B, 4, 128, 7)
        c = TrainingReceipt(NS, bid, B, "7" * 64, C, 4, c_tokens, 7)
        labels_dev = {row["id"]: "CLEAR" for row in self._rows()}
        rows_dev = self._rows()
        bdev = baseline_dev or run_score(rows_dev, complete_outputs(rows_dev, [
            x["target"][:-2] + "改" for x in rows_dev]), model=B, labels=labels_dev)
        cdev = candidate_dev or run_score(rows_dev, complete_outputs(rows_dev), model=C, labels=labels_dev)
        rows_ret = self._rows("RETENTION")
        labels_ret = {row["id"]: "CLEAR" for row in rows_ret}
        bret = run_score(rows_ret, complete_outputs(rows_ret), model=B, labels=labels_ret)
        cret = run_score(rows_ret, complete_outputs(rows_ret), model=C, labels=labels_ret)
        return compare_data_arms(budget, r, c, bdev, cdev, bret, cret, controls=controls,
                                 baseline_actual_controls=controls, candidate_actual_controls=controls)

    def test_pair_gate_budget_false_and_only_outer_verified_budget_true(self):
        res = self._data_arms_override()
        self.assertTrue(res["comparable"])
        # Bare compare_pair (training_budget_matched=False) must gate with budget_matched=False.
        rows_dev = self._rows()
        labels = {r["id"]: "CLEAR" for r in rows_dev}
        bdev = run_score(rows_dev, complete_outputs(rows_dev, [
            x["target"][:-2] + "改" for x in rows_dev]), model=B, labels=labels)
        cdev = run_score(rows_dev, complete_outputs(rows_dev), model=C, labels=labels)
        bare = pair_scores(bdev, cdev)
        self.assertFalse(bare["training_budget_matched"])
        self.assertFalse(bare["development_gate"]["passed"])
        self.assertEqual(bare["development_gate"]["reasons"], ["BUDGET_MISMATCH"])
        for m in bare["metrics"].values():
            self.assertFalse(m["development_gate"]["passed"])
            self.assertEqual(m["development_gate"]["reasons"], ["BUDGET_MISMATCH"])
        # development_gate default is also unverified (False), never implicit True.
        bd = bdev.report["directions"]["zh-my"]
        cd = cdev.report["directions"]["zh-my"]
        self.assertEqual(development_gate(bd, cd), development_gate(bd, cd, budget_matched=False))
        self.assertEqual(development_gate(bd, cd)["reasons"], ["BUDGET_MISMATCH"])

        # Outer compare_data_arms binds ONLY its verified budget result (True on verified,
        # digests rebound consistently, summary/feedback/source_comparison all match).
        self.assertTrue(res["dev"]["training_budget_matched"])
        self.assertTrue(res["retention"]["training_budget_matched"])
        self.assertTrue(res["dev"]["development_gate"]["passed"])
        self.assertEqual(res["dev"]["development_gate"]["reasons"], [])
        for m in res["dev"]["metrics"].values():
            self.assertEqual(m["development_gate"], {"passed": True, "reasons": []})
        self.assertEqual(res["dev"]["comparison_digest"],
                         digest({k: v for k, v in res["dev"].items() if k != "comparison_digest"}))
        self.assertEqual(res["retention"]["comparison_digest"],
                         digest({k: v for k, v in res["retention"].items() if k != "comparison_digest"}))
        self.assertEqual(evaluation_summary(res["dev"], res["retention"])["summary_digest"],
                         res["summary_digest"])
        self.assertEqual(res["next_candidate_version"]["source_comparison"],
                         res["dev"]["comparison_digest"])
        # Budget mismatch in outer arms yields no gate/budget binding at all.
        bad_c = self._data_arms_override(c_tokens=999)
        self.assertFalse(bad_c["comparable"])
        self.assertIsNone(bad_c["dev"])
        self.assertIsNone(bad_c["next_candidate_version"])

        # bind_budget_gate never mutates input and validates identity/bool/digest.
        before = canonical(bare)
        bound = bind_budget_gate(bare, bdev, cdev, budget_matched=True)
        self.assertEqual(canonical(bare), before)
        self.assertTrue(bound["development_gate"]["passed"])
        with self.assertRaises(ValueError):
            bind_budget_gate(bare, bdev, cdev, budget_matched="yes")
        with self.assertRaises(ValueError):
            bind_budget_gate(bare, cdev, cdev, budget_matched=True)
        bad_pair = loads(before.decode())
        bad_pair["development_gate"]["passed"] = True
        with self.assertRaises(ValueError):
            bind_budget_gate(bad_pair, bdev, cdev, budget_matched=True)

    def test_sacrebleu_private_api_pinned_version_and_capability_guard(self):
        self.assertEqual(sacrebleu.__version__, PINNED_SACREBLEU_VERSION)
        rows = self._rows()
        s = run_score(rows, complete_outputs(rows), model=C)
        base_items = [{"id": r["id"], "group": r["group"], "chrfpp_stats": r["chrfpp_stats"]}
                      for r in s.report["rows"]]
        cand_items = [dict(x) for x in base_items]
        kw = dict(point_corpus=1.0, point_sentence=1.0, resamples=10, seed=3)
        # Positive control: pinned version + valid private API works before and after patches.
        self.assertIn("delta_chrfpp", paired_family_intervals(base_items, cand_items, **kw))

        def assert_all_fail_closed():
            with self.assertRaises(ValueError):
                run_score(rows, complete_outputs(rows), model=C)
            with self.assertRaises(ValueError):
                paired_family_intervals(base_items, cand_items, **kw)

        # 1. Version drift / missing version attribute fails closed (not cached).
        for bad_v in ("2.5.1", "2.7.0", "2.6.0 ", None):
            with self.subTest(version=bad_v):
                with mock.patch.object(sacrebleu, "__version__", bad_v, create=True):
                    assert_all_fail_closed()
        saved_version = sacrebleu.__dict__.pop("__version__", None)
        try:
            assert_all_fail_closed()
        finally:
            if saved_version is not None:
                sacrebleu.__dict__["__version__"] = saved_version

        # 2. Missing / non-callable private methods fail closed.
        for name in ("_extract_corpus_statistics", "_compute_score_from_stats"):
            with self.subTest(method=name):
                with mock.patch.object(CHRF, name, None):
                    assert_all_fail_closed()
        # Swapping exported CHRF class with one lacking private APIs also fails closed.
        fake_cls = type("FakeCHRF", (), {"corpus_score": lambda self, h, r: None})
        with mock.patch("sacrebleu.metrics.CHRF", fake_cls):
            assert_all_fail_closed()

        # 3. Behavioral capability probe catches same-version internal semantic drift.
        with mock.patch.object(CHRF, "_compute_score_from_stats",
                               lambda self, st: SimpleNamespace(score=999.0)):
            assert_all_fail_closed()
        with mock.patch.object(CHRF, "_compute_score_from_stats",
                               lambda self, st: SimpleNamespace(score=float("nan"))):
            assert_all_fail_closed()
        with mock.patch.object(CHRF, "_compute_score_from_stats",
                               lambda self, st: SimpleNamespace(score=100.0)):
            # Returns 100 even for the empty-hypothesis probe row (expected 0.0).
            assert_all_fail_closed()
        with mock.patch.object(CHRF, "_extract_corpus_statistics",
                               lambda self, h, r: [[0, 1], [2, 3]]):
            assert_all_fail_closed()
        def boom(*args, **kwargs):
            raise RuntimeError("internal sacrebleu change")
        # Guard wraps internal exceptions into ContractError (ValueError), never leaks RuntimeError.
        with mock.patch.object(CHRF, "_extract_corpus_statistics", boom):
            with self.assertRaises(ValueError):
                run_score(rows, complete_outputs(rows), model=C)

        # Guard is not permanently cached: normal scoring works once state is restored.
        self.assertEqual(sacrebleu.__version__, PINNED_SACREBLEU_VERSION)
        self.assertIsNotNone(run_score(rows, complete_outputs(rows), model=C).report["directions"]["zh-my"]["intervals"])


if __name__ == "__main__":
    unittest.main()
