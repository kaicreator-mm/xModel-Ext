"""R6 06D preference data contracts: FIT admission, blind review, negative cases.

Pure CPU data/provenance tests (no GPU, no network, no paid API, no holdout/Test).
Covers pseudo-negatives, equivalent translations, homologous cross-set leakage,
preference reversal (优劣反转), insufficient-budget anti-padding, and sequence KD
projection, plus real HMAC registry FIT admission verification.
"""
from __future__ import annotations

import ast
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from xmodel_ext.contracts import canonical, digest
from xmodel_ext.data.processing import import_rows
from xmodel_ext.data.processing.multilingual import text_commitment
from xmodel_ext.data.processing.preference import (
    BLIND_VERDICTS,
    PRIORITY_ERROR_TYPES,
    BlindReviewPolicy,
    PreferenceContractError,
    PreferenceView,
    SequenceKDProjection,
    mine_fit_errors,
    norm_text,
    project_sequence_kd,
)

PROJECT = "proj-06d-pref"
NS = "engineering_fixture"
LOCAL_TMP_ROOT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")


def _tmpdir(prefix):
    parent = str(LOCAL_TMP_ROOT) if LOCAL_TMP_ROOT.is_dir() else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)


def _hex(tag):
    return digest({"fixture_tag": tag})


def _fit_rows(n_per_dir=8, *, prefix="fit"):
    rows = []
    for d, tag in (("zh-my", "z"), ("my-zh", "m")):
        for i in range(n_per_dir):
            rows.append({
                "id": f"{prefix}-{tag}-{i}",
                "group": f"{prefix}-fam-{tag}-{i}",
                "role": "FIT",
                "origin": "synthetic_fit_fixture",
                "direction": d,
                "source": f"{'中文源句' if d == 'zh-my' else 'myanmar source'} {prefix} {i} number {i + 100}",
                "target": f"参考译文 {d} {prefix} {i} alpha beta gamma {i + 100}",
            })
    return rows


def _text_asset(rows, *, namespace=NS, source_tag="src"):
    clean = [{k: r[k] for k in ("id", "group", "role", "origin", "direction", "source", "target")}
             for r in rows]
    return import_rows(PROJECT, namespace, "translation", "FIT", _hex(source_tag), clean)


def _student_map(rows, *, fn=None):
    out = {}
    for i, r in enumerate(rows):
        tag = digest(r["id"])[:8]
        out[r["id"]] = fn(r, i) if fn else f"学生错误译文 {r['direction']} {tag} wrong delta"
    return out


def _candidates_for(rows, smap, *, model_digest=None, status="COMPLETE"):
    out = []
    for r in rows:
        item = {"id": r["id"], "text": smap[r["id"]], "status": status, "finish_reason": "COMPLETE"}
        if model_digest is not None:
            item["model_digest"] = model_digest
        out.append(item)
    return out


def _blind_reviewer(ref_by_source, *, seen=None, override=None, reviewer_id="reader-blind-01"):
    """Fixture blind reader: sees ONLY the 7 blind packet fields, never origin/chosen."""
    def review(packet):
        assert isinstance(packet, dict)
        if seen is not None:
            seen.append(dict(packet))
        if override is not None:
            custom = override(packet)
            if isinstance(custom, dict):
                return custom
            return {"packet_digest": packet["packet_digest"], "verdict": custom,
                    "reviewer_id": reviewer_id}
        ref = ref_by_source[packet["source"]]
        if packet["option_a"] == ref and packet["option_b"] != ref:
            v = "A_BETTER"
        elif packet["option_b"] == ref and packet["option_a"] != ref:
            v = "B_BETTER"
        else:
            v = "EQUIVALENT"
        return {"packet_digest": packet["packet_digest"], "verdict": v,
                "reviewer_id": reviewer_id, "error_types": ["number_amount"]}
    return review


class PreferenceDataTests(unittest.TestCase):
    def _mine_ready(self, rows=None, *, target=4, max_fit=20, policy=None, **kw):
        rows = rows if rows is not None else _fit_rows(8)
        smap = _student_map(rows)
        refs = {r["source"]: r["target"] for r in rows}
        seen = []
        reviewer = kw.pop("reviewer", _blind_reviewer(refs, seen=seen))
        res = mine_fit_errors(
            project_id=PROJECT,
            fit_rows=rows,
            allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, smap),
            student_model_digest=_hex("frozen-student-j"),
            reviewer=reviewer,
            policy=policy or BlindReviewPolicy(seed=0),
            target_pairs_per_direction=target,
            max_fit_per_direction=max_fit,
            **kw,
        )
        return res, seen

    def test_module_import_does_not_load_torch_and_no_assert_statements(self):
        # Source modules must never rely on Python `assert` (stripped under `python -O`).
        for rel in ("src/xmodel_ext/data/processing/preference.py",
                    "src/xmodel_ext/adapters/training/preference_trl.py"):
            tree = ast.parse((Path(__file__).resolve().parents[3] / rel).read_text(encoding="utf-8"))
            self.assertFalse(any(isinstance(n, ast.Assert) for n in ast.walk(tree)), rel)
        import ast as _ast  # local import is fine; module-level ast added below too
        code = (
            "import sys; import xmodel_ext.data.processing.preference as p; "
            "assert 'torch' not in sys.modules, 'preference data module imported torch'; "
            "assert p.PreferenceView and p.mine_fit_errors and p.project_sequence_kd"
        )
        subprocess.run([sys.executable, "-c", code], check=True, cwd=str(Path(__file__).resolve().parents[3]))

    def test_ready_provenance_blindness_uniform_chosen_and_order(self):
        rows = _fit_rows(8)
        sel = {"type": "SelectionDecision", "project_id": PROJECT, "decision": "retain_or_select", "winner": "J@3200"}
        res, seen = self._mine_ready(rows, target=4, max_fit=20, selection_decision=sel)
        self.assertEqual(res.status, "READY", res.excluded_by_reason)
        self.assertTrue(res.training_ready)
        view = res.view
        self.assertIsInstance(view, PreferenceView)
        self.assertEqual(view.role, "FIT")
        self.assertEqual(view.view, "FIT_PREFERENCE")
        self.assertEqual(view.kind, "PreferenceView")
        self.assertEqual(view.port_type, "PreferenceView")
        self.assertEqual(view.counts_by_direction, {"my-zh": 4, "zh-my": 4})
        self.assertEqual(len(view.rows), 8)
        self.assertEqual(len({r["fit_row_id"] for r in view.rows}), 8)
        self.assertEqual(len(view.digest), 64)

        ref_by_source = {r["source"]: r["target"] for r in rows}
        smap = _student_map(rows)
        for r in view.rows:
            self.assertEqual(r["chosen"], ref_by_source[r["source"]], "chosen must always be preferred")
            self.assertEqual(r["rejected"], smap[[x for x in rows if x["source"] == r["source"]][0]["id"]])
            self.assertNotEqual(norm_text(r["chosen"]), norm_text(r["rejected"]))
            self.assertTrue(r["error_types"])
            self.assertTrue(r["ancestor_families"])
            self.assertEqual(r["role"], "FIT")
            self.assertEqual(r["chosen_kind"], "fit_reference")
            self.assertEqual(r["rejected_kind"], "student_error")
        # Interleaved deterministic sample order: adjacent directions differ and prefix imbalance <= 1.
        dirs = [next(x["direction"] for x in view.rows if x["pair_id"] == pid) for pid in view.sample_order]
        self.assertTrue(all(dirs[i] != dirs[i + 1] for i in range(len(dirs) - 1)), dirs)
        self.assertEqual(len(view.sample_order), len(set(view.sample_order)))
        self.assertEqual(view.sample_order_digest, digest(list(view.sample_order)))
        self.assertEqual(view.selection_digest, digest(sel))
        self.assertEqual(view.selection_binding_kind, "R6_SelectionDecision_tagged_dict")

        # Blind packet schema is minimal and never leaks labels/origins; A/B positions both occur.
        allowed = {"schema", "packet_id", "direction", "source", "option_a", "option_b", "packet_digest"}
        for p in seen:
            self.assertEqual(set(p.keys()), allowed)
            self.assertEqual(p["packet_digest"], digest({k: v for k, v in p.items() if k != "packet_digest"}))
        a_is_ref = sum(1 for p in seen if p["option_a"] == ref_by_source[p["source"]])
        b_is_ref = sum(1 for p in seen if p["option_b"] == ref_by_source[p["source"]])
        self.assertGreater(a_is_ref, 0)
        self.assertGreater(b_is_ref, 0)
        self.assertEqual(a_is_ref + b_is_ref, len(seen))

        # Consumer view + text asset bridge keep role, port and non-authority flags honest.
        cv = view.to_consumer_view()
        self.assertEqual(cv["port_type"], "PreferenceView")
        self.assertEqual(cv["view"], "FIT_PREFERENCE")
        self.assertEqual(cv["data_admission"], "UNKNOWN")  # CPU fixture is never ADMITTED
        self.assertFalse(cv["training_authorized"])
        cap_out = res.to_capability_outputs({"type": "DatasetManifest", "role": "FIT"})
        self.assertEqual(set(cap_out), {"fit", "pairs"})
        self.assertEqual(cap_out["pairs"]["view_digest"], view.digest)
        self.assertEqual(cap_out["pairs"]["port_type"], "PreferenceView")
        ta = view.to_text_asset()
        self.assertEqual(ta.kind, "preference")
        self.assertEqual(ta.role, "FIT")
        self.assertEqual(len(ta.rows), 8)

        # Input order invariance.
        shuffled = list(rows)
        random.Random(77).shuffle(shuffled)
        res2, _ = self._mine_ready(shuffled, target=4, max_fit=20, selection_decision=sel)
        self.assertEqual(res2.view.digest, view.digest)
        self.assertEqual(res2.view.sample_order, view.sample_order)

        # Round-trip and tamper refusal.
        rt = PreferenceView.from_dict(view.to_dict())
        self.assertEqual(rt.digest, view.digest)
        bad = view.to_dict()
        bad["digest"] = "0" * 64
        with self.assertRaises(PreferenceContractError):
            PreferenceView.from_dict(bad)
        tampered_rows = view.rows
        tampered_rows[0]["chosen"] = tampered_rows[0]["rejected"]  # identical chosen/rejected
        with self.assertRaises(PreferenceContractError):
            PreferenceView.create(
                project_id=view.project_id, namespace=view.namespace, rows=tampered_rows,
                sample_order=view.sample_order, fit_source_digest=view.fit_source_digest,
                fit_admission_digest=view.fit_admission_digest, admission_mode=view.admission_mode,
                verified_admission=view.verified_admission, student_model_digest=view.student_model_digest,
                generation_digest=view.generation_digest, review_policy_digest=view.review_policy_digest,
                review_bundle_digest=view.review_bundle_digest,
            )
        # Repeating one pair id in sample_order to pad is refused.
        dup_order = (view.sample_order[0],) + tuple(view.sample_order[:-1])
        with self.assertRaises(PreferenceContractError):
            PreferenceView.create(
                project_id=view.project_id, namespace=view.namespace, rows=view.rows,
                sample_order=dup_order, fit_source_digest=view.fit_source_digest,
                fit_admission_digest=view.fit_admission_digest, admission_mode=view.admission_mode,
                verified_admission=view.verified_admission, student_model_digest=view.student_model_digest,
                generation_digest=view.generation_digest, review_policy_digest=view.review_policy_digest,
                review_bundle_digest=view.review_bundle_digest,
            )

    def test_pseudo_negative_equivalent_tie_and_near_similar_number(self):
        rows = _fit_rows(10)
        refs = {r["id"]: r["target"] for r in rows}
        # Identify specific rows to exercise distinct pseudo-negative branches.
        r_norm, r_alt, r_eq, r_tie, r_num = rows[0], rows[1], rows[2], rows[3], rows[4]
        smap = _student_map(rows)
        smap[r_norm["id"]] = r_norm["target"].replace(" ", "  ")  # normalized-identical spacing
        alt_good = f"另一合法参考译文 {r_alt['id']} gamma delta epsilon"
        smap[r_alt["id"]] = alt_good
        smap[r_eq["id"]] = f"等价改写译文 {r_eq['id']} beta gamma"  # blind reviewer judges EQUIVALENT
        smap[r_tie["id"]] = f"语气歧义译文 {r_tie['id']} theta"  # blind reviewer judges UNCLEAR
        smap[r_num["id"]] = refs[r_num["id"]].rsplit(" ", 1)[0] + " 99999"  # high similarity BUT number differs!

        seen_ids = []

        def override(packet):
            src = packet["source"]
            if src == r_eq["source"]:
                return "EQUIVALENT"
            if src == r_tie["source"]:
                return "UNCLEAR"
            return None

        inner = _blind_reviewer({r["source"]: r["target"] for r in rows})

        def reviewer(packet):
            seen_ids.append(packet["source"])
            custom = override(packet)
            if custom is not None:
                return {"packet_digest": packet["packet_digest"], "verdict": custom, "reviewer_id": "r"}
            return inner(packet)

        # Request target 3 per direction: zh-my loses 4 rows above, only 6 remain (10-4=6 >= 3 -> READY
        # with 3 kept from the clean 6 and zero pseudo-negatives).
        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, smap),
            student_model_digest=_hex("student"), reviewer=reviewer,
            target_pairs_per_direction=3, max_fit_per_direction=1000,
            extra_references={r_alt["id"]: [alt_good]},
            policy=BlindReviewPolicy(seed=0, use_chrf_prefilter=True),
            directions=("zh-my",),
        )
        # directions=("zh-my",) draws from zh-my rows only.
        zh_rows = [r for r in rows if r["direction"] == "zh-my"]
        self.assertEqual(res.status, "READY", res.excluded_by_reason)
        reasons = res.excluded_by_reason
        self.assertGreaterEqual(reasons.get("PSEUDO_NEGATIVE_NORMALIZED_IDENTICAL", 0), 1)
        self.assertGreaterEqual(reasons.get("PSEUDO_NEGATIVE_VALID_ALT_REFERENCE", 0), 1)
        self.assertGreaterEqual(reasons.get("BLIND_EQUIVALENT", 0), 1)
        self.assertGreaterEqual(reasons.get("BLIND_UNCLEAR", 0), 1)
        # Pre-filtered rows never even reach the blind reviewer.
        self.assertNotIn(r_norm["source"], seen_ids)
        self.assertNotIn(r_alt["source"], seen_ids)
        # High-chrF string with number change is NOT wrongly prefiltered as pseudo-negative and is reviewed.
        self.assertIn(r_num["source"], seen_ids)
        for pr in res.view.rows:
            self.assertNotIn(pr["fit_row_id"], {r_norm["id"], r_alt["id"], r_eq["id"], r_tie["id"]})
            self.assertNotEqual(norm_text(pr["chosen"]), norm_text(pr["rejected"]))

    def test_high_chrf_equivalence_prefilter_with_matching_constraints(self):
        # Same numbers and negation, only whitespace/punctuation-level near-identity -> prefilter catches,
        # while pure blind gate also catches paraphrase when prefilter disabled.
        rows = _fit_rows(6)
        target_r = rows[0]
        paraphrase = target_r["target"] + "!"  # chrF very high (>99), same numbers/negation
        smap = _student_map(rows)
        smap[target_r["id"]] = paraphrase
        seen = []
        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, smap),
            student_model_digest=_hex("student"), reviewer=_blind_reviewer({r["source"]: r["target"] for r in rows}, seen=seen),
            target_pairs_per_direction=1, max_fit_per_direction=20, directions=("zh-my",),
            policy=BlindReviewPolicy(seed=0, use_chrf_prefilter=True, equivalence_chrf_threshold=95.0),
        )
        self.assertEqual(res.excluded_by_reason.get("PSEUDO_NEGATIVE_HIGH_SIMILARITY", 0), 1)
        self.assertNotIn(target_r["source"], [p["source"] for p in seen])

    def test_preference_reversal_and_verdict_tamper(self):
        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}

        # Case 1: reviewer says student beats reference (优劣反转) -> never pair, never auto-swap.
        def rev_student(packet):
            ref = refs[packet["source"]]
            # Pick the option that is NOT the reference (i.e. student output).
            return {
                "packet_digest": packet["packet_digest"],
                "verdict": "A_BETTER" if packet["option_a"] != ref else "B_BETTER",
                "reviewer_id": "reader-reverse",
            }

        res_rev = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, _student_map(rows)),
            student_model_digest=_hex("student"), reviewer=rev_student,
            target_pairs_per_direction=2, max_fit_per_direction=20,
        )
        self.assertEqual(res_rev.status, "INSUFFICIENT_PAIRS")
        self.assertIsNone(res_rev.view)
        self.assertFalse(res_rev.training_ready)
        self.assertGreaterEqual(res_rev.reversal_count, 4)
        self.assertEqual(res_rev.copied_or_padded_rows, 0)
        self.assertEqual(res_rev.excluded_by_reason.get("BLIND_REFERENCE_WORSE_THAN_STUDENT", 0), res_rev.reversal_count)
        # Mixed batch: some reversed rows never sneak in with chosen=reference.
        half_rev_sources = {r["source"] for r in rows[:3]}

        def rev_mixed(packet):
            ref = refs[packet["source"]]
            prefer_ref = packet["source"] not in half_rev_sources
            if prefer_ref:
                return {"packet_digest": packet["packet_digest"],
                        "verdict": "A_BETTER" if packet["option_a"] == ref else "B_BETTER",
                        "reviewer_id": "reader-mixed"}
            return {"packet_digest": packet["packet_digest"],
                    "verdict": "A_BETTER" if packet["option_a"] != ref else "B_BETTER",
                    "reviewer_id": "reader-mixed"}

        res_mix = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, _student_map(rows)),
            student_model_digest=_hex("student"), reviewer=rev_mixed,
            target_pairs_per_direction=1, max_fit_per_direction=20,
        )
        self.assertEqual(res_mix.status, "READY")
        for pr in res_mix.view.rows:
            self.assertNotIn(pr["source"], half_rev_sources)

        # Case 2: verdict replay / wrong packet_digest -> fail closed.
        def bad_digest_rev(packet):
            return {"packet_digest": _hex("other-packet"), "verdict": "A_BETTER", "reviewer_id": "r"}

        with self.assertRaises(PreferenceContractError):
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows[:2] + rows[6:8], allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows[:2] + rows[6:8], _student_map(rows[:2] + rows[6:8])),
                student_model_digest=_hex("student"), reviewer=bad_digest_rev,
                target_pairs_per_direction=1, max_fit_per_direction=10,
            )

        # Unknown verdict or missing reviewer_id refused.
        def bad_verdict(packet):
            return {"packet_digest": packet["packet_digest"], "verdict": "MAYBE", "reviewer_id": "r"}

        with self.assertRaises(PreferenceContractError):
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model_digest=_hex("student"), reviewer=bad_verdict,
                target_pairs_per_direction=1, max_fit_per_direction=10,
            )

        # Self-review is never blind review.
        with self.assertRaises(PreferenceContractError):
            BlindReviewPolicy(reviewer_source="TEACHER_SELF_REVIEW")
        self.assertTrue(BLIND_VERDICTS)

    def test_homologous_cross_set_and_non_fit_refusal(self):
        rows = _fit_rows(8)
        refs = {r["source"]: r["target"] for r in rows}
        target_z0 = next(r for r in rows if r["id"] == "fit-z-0")
        target_z1 = next(r for r in rows if r["id"] == "fit-z-1")
        target_z2 = next(r for r in rows if r["id"] == "fit-z-2")

        # C pool overlaps:
        # (a) exact group/family in same direction
        # (b) opposite direction C row with SAME group as zh-my row -> cross-direction family leak
        # (c) different group/id, but C row's target equals D1 source -> reverse source-target text overlap
        c_pool = [
            {"id": "c-other-1", "group": target_z0["group"], "role": "FIT", "direction": "zh-my",
             "source": "c unrelated 1", "target": "c tgt 1"},
            {"id": "c-other-2", "group": target_z1["group"], "role": "FIT", "direction": "my-zh",
             "source": "myanmar c unrelated 2", "target": "中文 c target 2"},
            {"id": "c-other-3", "group": "c-fam-unrelated-3", "role": "FIT", "direction": "my-zh",
             "source": "myanmar c unrelated 3", "target": target_z2["source"]},
        ]
        leaked_ids = {target_z0["id"], target_z1["id"], target_z2["id"]}

        # Protected commitment overlap (e.g. DEV/holdout source hash only, no plaintext body).
        secret_dev_source = rows[3]["source"]
        prot_commitments = {
            "kind": "commitments",
            "text_commitments": [text_commitment(secret_dev_source)],
            "groups": ["dev-protected-group"],
        }

        generated_prompt_ids = []

        def gen(prompt_items):
            for it in prompt_items:
                generated_prompt_ids.append(it["id"])
            return [{"id": it["id"], "text": f"错误翻译 {it['id']} wrong", "status": "COMPLETE"}
                    for it in prompt_items]

        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_generator=gen,
            student_model_digest=_hex("student"), reviewer=_blind_reviewer(refs),
            c_fit_exclusions=[c_pool], other_exclusions=[prot_commitments],
            target_pairs_per_direction=1, max_fit_per_direction=20,
            policy=BlindReviewPolicy(seed=0),
        )
        # Direction zh-my lost 4 rows (z0,z1,z2,z3) out of 8 -> 4 eligible left, still enough for target=1.
        self.assertEqual(res.status, "READY", res.excluded_by_reason)
        self.assertTrue(leaked_ids.isdisjoint(set(generated_prompt_ids)), "leaked FIT rows reached student generation")
        self.assertTrue(leaked_ids.isdisjoint({r["fit_row_id"] for r in res.view.rows}))
        self.assertNotIn(rows[3]["id"], {r["fit_row_id"] for r in res.view.rows})
        reasons = res.excluded_by_reason
        self.assertGreaterEqual(reasons.get("HOMOLOGOUS_GROUP_OVERLAP_C_FIT", 0), 2)
        self.assertGreaterEqual(reasons.get("HOMOLOGOUS_TEXT_OVERLAP_C_FIT", 0), 1)
        self.assertGreaterEqual(reasons.get("PROTECTED_COMMITMENT_OVERLAP", 0), 1)
        self.assertEqual(res.accounting["cross_set_excluded"] + res.accounting["fit_selected_for_mining"], len(rows))

        # Non-FIT mining rows hard-refused before any generation/review.
        for bad_row in (
            {**rows[0], "role": "DEV_SELECTION"},
            {**rows[0], "role": "INDEPENDENT_EVAL"},
            {**rows[0], "split": "test"},
        ):
            with self.assertRaises(PreferenceContractError):
                mine_fit_errors(
                    project_id=PROJECT, fit_rows=[bad_row, rows[8]], allow_cpu_fixture=True,
                    student_candidates=[], student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                )

        # Raw non-FIT plaintext bodies in exclusions refused (commitments required for protected pools).
        with self.assertRaises(PreferenceContractError) as ctx:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=[], student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                other_exclusions=[[{"id": "dev1", "role": "DEV_SELECTION", "source": "secret dev body",
                                   "target": "secret target", "group": "g", "direction": "zh-my"}]],
            )
        self.assertIn("PROTECTED", str(ctx.exception.code))

        # Raw holdout / INDEPENDENT_EVAL exclusion bodies refused as well.
        with self.assertRaises(PreferenceContractError):
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=[], student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                other_exclusions=[[{"id": "h1", "role": "INDEPENDENT_EVAL", "source": "holdout body"}]],
            )

    def test_insufficient_pairs_never_padded_and_budget_bounds(self):
        rows = _fit_rows(4)  # only 4 per direction available
        refs = {r["source"]: r["target"] for r in rows}
        # Only 1 row per direction gets a clear REF preference; others EQUIVALENT.
        keep_sources = {rows[0]["source"], rows[4]["source"]}

        def reviewer(packet):
            v = "A_BETTER" if (packet["source"] in keep_sources and packet["option_a"] == refs[packet["source"]]) else (
                "B_BETTER" if (packet["source"] in keep_sources and packet["option_b"] == refs[packet["source"]])
                else "EQUIVALENT")
            return {"packet_digest": packet["packet_digest"], "verdict": v, "reviewer_id": "r"}

        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, _student_map(rows)),
            student_model_digest=_hex("s"), reviewer=reviewer,
            target_pairs_per_direction=3, max_fit_per_direction=1000,
        )
        self.assertEqual(res.status, "INSUFFICIENT_PAIRS")
        self.assertIsNone(res.view)
        self.assertFalse(res.training_ready)
        self.assertEqual(res.shortfall_by_direction, {"zh-my": 2, "my-zh": 2})
        self.assertEqual(res.copied_or_padded_rows, 0)
        self.assertEqual(res.counts_by_direction, {"zh-my": 1, "my-zh": 1})
        self.assertEqual(res.fit_drawn_by_direction, {"zh-my": 4, "my-zh": 4})  # max_fit 1000 never fabricates draws
        self.assertEqual(res.accounting["selected_fit_total"], res.accounting["accepted"] + res.accounting["excluded_after_fit_draw"] + res.accounting["surplus_qualified_not_selected"])

        # max_fit_per_direction hard cap is 1000 (R41 D1).
        with self.assertRaises(PreferenceContractError):
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=[], student_model_digest=_hex("s"), reviewer=reviewer,
                max_fit_per_direction=1001, target_pairs_per_direction=1,
            )
        # Unadmitted in-memory FIT without explicit allow_cpu_fixture refused.
        with self.assertRaises(PreferenceContractError) as ctx:
            mine_fit_errors(
                project_id=PROJECT, fit_asset=_text_asset(rows), student_candidates=[],
                student_model_digest=_hex("s"), reviewer=reviewer, target_pairs_per_direction=1,
            )
        self.assertEqual(ctx.exception.code, "FIT_ADMISSION_REQUIRED")

    def test_student_candidate_identity_and_incomplete_denominator(self):
        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}
        cands = _candidates_for(rows, _student_map(rows), model_digest=_hex("frozen-student"))
        # One candidate is from a DIFFERENT model -> provenance substitution refused.
        cands[0]["model_digest"] = _hex("teacher-model")
        with self.assertRaises(PreferenceContractError) as ctx:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=cands, student_model_digest=_hex("frozen-student"),
                reviewer=_blind_reviewer(refs), target_pairs_per_direction=1,
            )
        self.assertEqual(ctx.exception.code, "STUDENT_CANDIDATE_MODEL_MISMATCH")

        # Incomplete student generation is excluded with reason and reconciled in denominator.
        good_cands = _candidates_for(rows, _student_map(rows))
        good_cands[1]["status"] = "FAILED"
        good_cands[1]["text"] = ""
        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=good_cands, student_model_digest=_hex("s"),
            reviewer=_blind_reviewer(refs), target_pairs_per_direction=1,
        )
        self.assertEqual(res.status, "READY")
        self.assertEqual(res.excluded_by_reason.get("STUDENT_GENERATION_NOT_COMPLETE", 0), 1)
        self.assertEqual(res.accounting["selected_fit_total"], res.accounting["accepted"] + res.accounting["excluded_after_fit_draw"] + res.accounting["surplus_qualified_not_selected"])

    def test_sequence_kd_projection_and_cross_tokenizer_text_targets(self):
        res, _ = self._mine_ready(target=3, max_fit=20)
        view = res.view
        proj = project_sequence_kd(view)
        self.assertIsInstance(proj, SequenceKDProjection)
        self.assertEqual(proj.preference_view_digest, view.digest)
        self.assertEqual(proj.sample_order, view.sample_order)
        self.assertEqual(proj.sample_order_digest, view.sample_order_digest)
        self.assertEqual(proj.method, "sequence_kd")
        self.assertFalse(proj.training_authorized)
        by_pid = {r["pair_id"]: r for r in view.rows}
        for pr in proj.rows:
            vr = by_pid[pr["pair_id"]]
            self.assertEqual(pr["target"], vr["chosen"])
            self.assertNotEqual(pr["target"], vr["rejected"])
            self.assertEqual(pr["source"], vr["source"])
            self.assertEqual(pr["direction"], vr["direction"])
            self.assertEqual(pr["fit_row_id"], vr["fit_row_id"])
        # Supervision rows match FullSFT/SupervisionInput translation schema keys.
        srows = proj.supervision_rows()
        self.assertEqual(len(srows), len(view.rows))
        for sr in srows:
            self.assertEqual(set(sr), {"id", "group", "role", "direction", "source", "target"})
            self.assertEqual(sr["role"], "FIT")
        # Training examples follow exact sample_order with prompt=view prompt, completion=chosen.
        tex = proj.training_examples()
        ordered = view.ordered_rows()
        for ex, vr in zip(tex, ordered):
            self.assertEqual(ex["prompt"], vr["prompt"])
            self.assertEqual(ex["completion"], vr["chosen"])
            self.assertEqual(ex["pair_id"], vr["pair_id"])
        # Round-trip & tamper refusal.
        self.assertEqual(SequenceKDProjection.from_dict(proj.to_dict()).digest, proj.digest)
        bad = proj.to_dict()
        bad["digest"] = "f" * 64
        with self.assertRaises(PreferenceContractError):
            SequenceKDProjection.from_dict(bad)
        # `teacher_generated` is False when chosen came from FIT reference (no false teacher KD claim).
        self.assertFalse(proj.to_dict()["teacher_generated"])


def _mine_once(rows, refs):
    seen = []
    res = mine_fit_errors(
        project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
        student_candidates=_candidates_for(rows, _student_map(rows)),
        student_model_digest=_hex("s"),
        reviewer=_blind_reviewer(refs, seen=seen), target_pairs_per_direction=3,
        policy=BlindReviewPolicy(use_chrf_prefilter=False),
    )
    return res.view, seen


class AdditionalProvenanceBoundaryTests(unittest.TestCase):
    def test_reviewer_packet_mutation_isolated_and_cross_project_refused(self):
        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}
        expected_view, _ = _mine_once(rows, refs)

        def mut2(packet):
            v = "A_BETTER" if packet["option_a"] == refs[packet["source"]] else "B_BETTER"
            orig_d = packet["packet_digest"]
            packet["source"] = "MUTATED SOURCE"
            packet["option_a"] = "MUTATED A"
            return {"packet_digest": orig_d, "verdict": v, "reviewer_id": "mut2"}

        res = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, _student_map(rows)),
            student_model_digest=_hex("s"), reviewer=mut2,
            target_pairs_per_direction=3, policy=BlindReviewPolicy(use_chrf_prefilter=False),
        )
        self.assertEqual(res.status, "READY")
        sem_expected = [(r["source"], r["chosen"], r["rejected"], r["pair_id"]) for r in expected_view.ordered_rows()]
        sem_actual = [(r["source"], r["chosen"], r["rejected"], r["pair_id"]) for r in res.view.ordered_rows()]
        self.assertEqual(sem_actual, sem_expected, "mutating callback copy must not alter view content")

        with self.assertRaises(PreferenceContractError) as ctx:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                selection_decision={"type": "SelectionDecision", "project_id": "other-project"},
                target_pairs_per_direction=1,
            )
        self.assertEqual(ctx.exception.code, "CROSS_PROJECT_SELECTION")

        # Untyped plain dict without SelectionDecision marker refused.
        with self.assertRaises(PreferenceContractError) as ctx_u:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                selection_decision={"project_id": PROJECT, "decision": "untyped"},
                target_pairs_per_direction=1,
            )
        self.assertEqual(ctx_u.exception.code, "SELECTION_DECISION_UNTYPED")

        from xmodel_ext.contracts.studio import StartRef
        sr_other = StartRef(project_id="other-project", label="J", step=4, content_digest=_hex("ad"))
        with self.assertRaises(PreferenceContractError):
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                start_ref=sr_other, target_pairs_per_direction=1,
            )

    def test_typed_vid_non_corpus_unverified_fails_closed(self):
        from xmodel_ext.data.registry import DatasetRegistry
        with _tmpdir("06d-typed-") as tmp:
            reg = DatasetRegistry(Path(tmp) / "db.sqlite", Path(tmp) / "data")
            asset = _text_asset(_fit_rows(4))
            pub = reg.publish_typed(asset.project, asset, name="plain-fit", provenance={"kind": "IMPORT"})
            with self.assertRaises(PreferenceContractError) as ctx:
                mine_fit_errors(
                    project_id=asset.project, registry=reg,
                    fit_credentials=[{"vid": pub["version_id"], "credential": {"fake": True}}],
                    student_candidates=[], student_model_digest=_hex("s"),
                    reviewer=_blind_reviewer({}), target_pairs_per_direction=1,
                )
            self.assertEqual(ctx.exception.code, "FIT_ADMISSION_REFUSED")


    def test_selection_receipt_typed_binding_and_candidate_origin_honesty(self):
        from xmodel_ext.contracts import SelectionReceipt, record_identity

        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}
        sr = SelectionReceipt(NS, _hex("teacher"), _hex("student"), _hex("proto"), _hex("route"), _hex("devm"))

        res_sr = mine_fit_errors(
            project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=_candidates_for(rows, _student_map(rows)),
            student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
            selection_decision=sr, target_pairs_per_direction=2,
            policy=BlindReviewPolicy(use_chrf_prefilter=False),
        )
        self.assertEqual(res_sr.status, "READY")
        v = res_sr.view
        self.assertEqual(v.selection_digest, record_identity(sr))
        self.assertEqual(v.selection_binding_kind, "contracts.SelectionReceipt")
        self.assertEqual(PreferenceView.from_dict(v.to_dict()).digest, v.digest)

        # Pre-generated candidates never claim in-process weight verification.
        self.assertFalse(res_sr.provenance["weights_verified_during_mining"])
        self.assertFalse(res_sr.provenance["candidate_weights_verified"])
        self.assertIsNone(res_sr.provenance["model_weights_unchanged_verified"])
        self.assertEqual(res_sr.provenance["student_candidate_source"], "CALLER_PRE_GENERATED_CANDIDATES")

        # Namespace mismatch on SelectionReceipt refused.
        sr_bad_ns = SelectionReceipt("application", _hex("t"), _hex("s"), _hex("p"), _hex("r"), _hex("d"))
        with self.assertRaises(PreferenceContractError) as ctx_ns:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                selection_decision=sr_bad_ns, target_pairs_per_direction=1,
            )
        self.assertEqual(ctx_ns.exception.code, "SELECTION_NAMESPACE_MISMATCH")

        # Passing student_candidates together with student_model refused as ambiguous origin.
        with self.assertRaises(PreferenceContractError) as ctx_mix:
            mine_fit_errors(
                project_id=PROJECT, fit_rows=rows, allow_cpu_fixture=True,
                student_candidates=_candidates_for(rows, _student_map(rows)),
                student_model=object(), student_model_digest=_hex("s"), reviewer=_blind_reviewer(refs),
                target_pairs_per_direction=1,
            )
        self.assertEqual(ctx_mix.exception.code, "AMBIGUOUS_STUDENT_INPUT")


class MultilingualRegistryAdmissionTests(unittest.TestCase):
    """Real startup-bound HMAC multilingual FIT admission via TypedRegistry."""

    def test_registry_multilingual_fit_admission_gate(self):
        import importlib.util
        from xmodel_ext.data.registry import DatasetImportRegistry
        from xmodel_ext.data.typed_registry import (
            IsolationCredentialVerifier,
            TrainingAdmissionVerifier,
            configure_multilingual_admission,
        )

        spec = importlib.util.spec_from_file_location(
            "tadm_helper", str(Path(__file__).resolve().parents[3] / "tests/data/test_r6_multilingual_admission.py"))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)

        with _tmpdir("06d-reg-") as tmp:
            base = Path(tmp)
            reg = DatasetImportRegistry(base / "reg", approved_roots=[base])
            fv = TrainingAdmissionVerifier(helper.FIT_KEY, authorities=[helper.FIT_AUTHORITY])
            iv = IsolationCredentialVerifier(helper.ISO_KEY, authorities=[helper.ISO_AUTHORITY])
            configure_multilingual_admission(reg, fit_verifier=fv, isolation_verifier=iv)

            units = [helper.make_unit(f"u{i}", f"uf{i}", helper.clean_texts(i), split="train")
                     for i in range(1, 41)]
            rev = reg.register_multilingual_master(helper.PROJECT, helper.raw_jsonl(units), dataset_id="mld1", name="D1 master")
            res = reg.project_multilingual_view(helper.PROJECT, rev, ["zh-my", "my-zh"], "FIT",
                                                family_namespace=helper.FAMILY_NS, domain="business")
            creds = []
            for d, vr in res.view_refs.items():
                subj = reg.get_view_admission_subject(helper.PROJECT, vr)
                cred = fv.issue(**subj, authority=helper.FIT_AUTHORITY, credential_id=f"fc-{d}")
                creds.append({"view_ref": vr, "credential": cred})

            # Deterministic offline reviewer preferring option equal to FIT reference target for source.
            ref_map = {}
            for entry in creds:
                out = reg.load_multilingual_for_training(helper.PROJECT, entry["view_ref"], credential=entry["credential"])
                for r in out["rows"]:
                    ref_map[r["source"]] = r["target"]

            fit_policy = BlindReviewPolicy(seed=3, use_chrf_prefilter=False)
            mined = mine_fit_errors(
                project_id=helper.PROJECT, registry=reg, fit_credentials=creds,
                student_candidates=[
                    {"id": r["id"], "text": r["target"] + " wrong-error-suffix", "status": "COMPLETE"}
                    for r in [row for entry in creds for row in reg.load_multilingual_for_training(
                        helper.PROJECT, entry["view_ref"], credential=entry["credential"])["rows"]]
                ],
                student_model_digest=_hex("registry-student"),
                reviewer=_blind_reviewer(ref_map),
                policy=fit_policy, target_pairs_per_direction=4, max_fit_per_direction=30,
                directions=("zh-my", "my-zh"),
            )
            self.assertEqual(mined.status, "READY", mined.excluded_by_reason)
            self.assertTrue(mined.view.verified_admission)
            self.assertEqual(mined.view.admission_mode, "MULTILINGUAL_VIEW_REGISTRY")
            self.assertEqual(mined.view.to_consumer_view()["data_admission"], "ADMITTED")
            self.assertFalse(mined.view.to_consumer_view()["training_authorized"])

            # Missing/tampered credential is refused by registry verification (never downgraded).
            bad_creds = [{"view_ref": e["view_ref"], "credential": None} for e in creds]
            with self.assertRaises(Exception):
                mine_fit_errors(
                    project_id=helper.PROJECT, registry=reg, fit_credentials=bad_creds,
                    student_candidates=[], student_model_digest=_hex("s"),
                    reviewer=_blind_reviewer(ref_map), target_pairs_per_direction=1,
                    allow_cpu_fixture=True,  # even True must not bypass explicit registry admission failure
                )

            # Non-FIT ViewRef refused.
            from xmodel_ext.data.processing.multilingual import ViewRef, ml_partition_digest
            fit_vr = next(iter(res.view_refs.values()))
            b = dict(fit_vr.body())
            b["role"] = "DEV_SELECTION"
            b["partition"] = "dev"
            b["partition_digest"] = ml_partition_digest("DEV_SELECTION", "dev")
            dev_vr = ViewRef.create(**b)
            with self.assertRaises(Exception):
                mine_fit_errors(
                    project_id=helper.PROJECT, registry=reg, view_ref=dev_vr, fit_credential=None,
                    student_candidates=[], student_model_digest=_hex("s"),
                    reviewer=_blind_reviewer(ref_map), target_pairs_per_direction=1,
                )


if __name__ == "__main__":
    unittest.main()
