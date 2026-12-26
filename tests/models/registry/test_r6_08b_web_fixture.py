"""Cross-language fixture integrity test for R6 08B Python -> TypeScript web contract.

Reads only the committed fixture JSON (no temp workspace or other test module
imports), verifying canonical Python digests, ModelRevision invariants, receipt
seals and trial/adopt/export separation facts that the TS tests parse and render.
"""
import json
import unittest
from pathlib import Path

from xmodel_ext.contracts import digest
from xmodel_ext.contracts.studio import RevisionRef
from xmodel_ext.models.registry import ModelRevision

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "r6_08b_web_fixtures.json"


def _seal_ok(d, key):
    return digest({k: v for k, v in d.items() if k != key}) == d[key]


class WebFixtureIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_model_revisions_and_canonical_digests_valid(self):
        fx = self.fx
        for key in ("detailInitial", "detailLifecycle", "detailAdoptedTarget"):
            d = fx[key]
            s = d["model_revision"]
            mr = ModelRevision(RevisionRef(s["project_id"], "model", s["id"], s["revision"], s["digest"]), s)
            self.assertEqual(mr.digest, s["digest"])
            self.assertTrue(_seal_ok(d, "detail_digest"))
            md = d["model_detail"]
            self.assertTrue(_seal_ok(md, "detail_digest"))
            self.assertTrue(_seal_ok(md["card"], "card_digest"))
            self.assertTrue(_seal_ok(md["lineage"], "lineage_digest"))
            self.assertTrue(_seal_ok(d["lineage"], "lineage_digest"))
        tr = fx["transformResult"]
        self.assertTrue(_seal_ok(tr["receipt"], "receipt_digest"))
        self.assertTrue(_seal_ok(tr["lineage"], "lineage_digest"))
        s = tr["revision"]
        ModelRevision(RevisionRef(s["project_id"], "model", s["id"], s["revision"], s["digest"]), s)

    def test_receipts_and_failure_digests_valid(self):
        fx = self.fx
        for k in ("failureMerge", "failureMissingParent"):
            rec = fx[k]["receipt"]
            self.assertEqual(rec["status"], "FAILED")
            self.assertTrue(rec["base_unchanged"])
            self.assertFalse(rec["base_replaced"])
            self.assertEqual(rec["model_revisions_published"], 0)
            self.assertTrue(_seal_ok(rec, "receipt_digest"))
        self.assertEqual(fx["failureMerge"]["code"], "MERGE_NOT_EQUIVALENT")
        for r in fx["overview"]["recent_runs"]:
            self.assertTrue(_seal_ok(r["receipt"], "receipt_digest"))
            self.assertEqual(r["receipt_digest"], r["receipt"]["receipt_digest"])

    def test_separation_facts_recorded_in_fixture(self):
        fx = self.fx
        init = fx["detailInitial"]
        life = fx["detailLifecycle"]
        adopted_target = fx["detailAdoptedTarget"]
        ls = fx["lifecycleSummary"]
        self.assertEqual(init["model_detail"]["trial"]["state"], "NO_VERIFIED_RECEIPT")
        self.assertEqual(init["exports"], [])
        self.assertIsNone(init["adoption"]["adopted_ref"])

        self.assertEqual(life["model_detail"]["trial"]["state"], "VERIFIED_RECEIPT")
        self.assertEqual(len(life["exports"]), 1)
        self.assertEqual(life["adoption"]["adopted_ref"]["digest"], ls["adoptedDigest"])
        self.assertNotEqual(life["adoption"]["adopted_ref"]["digest"], ls["q4Digest"])
        self.assertEqual(adopted_target["ref"]["digest"], ls["adoptedDigest"])
        # Adopting FP16 created zero exports on FP16.
        self.assertEqual(adopted_target["exports"], [])
        self.assertTrue(all(e["mobile_usable"] is False for e in life["exports"]))
        self.assertFalse(life["mobile_usable"])
        self.assertFalse(life["quality_qualified"])

    def test_preflight_fixtures_valid_and_non_qwen3_options_explicit(self):
        fx = self.fx
        pq = fx["preflightQwen3"]
        pl = fx["preflightNonQwen3"]
        ple = fx["preflightNonQwen3ExplicitQ8"]
        for pf in (pq, pl, ple):
            self.assertTrue(_seal_ok(pf, "preflight_digest"))
            self.assertFalse(pf["weights_loaded"])
            self.assertFalse(pf["staging_written"])
        self.assertEqual(pq["supported_precisions"], ["FP16", "Q8", "Q4"])
        self.assertTrue(pl["ok"])
        self.assertEqual(pl["supported_precisions"], ["FP16", "Q4"])
        self.assertEqual(pl["recommended_default_precisions"], ["FP16", "Q4"])
        self.assertEqual(pl["unsupported_precisions"]["Q8"]["code"], "Q8_ARCH_UNSUPPORTED")
        self.assertFalse(ple["ok"])
        self.assertEqual(ple["error_code"], "PRECISION_UNSUPPORTED")
        self.assertEqual(ple["supported_precisions"], ["FP16", "Q4"])


if __name__ == "__main__":
    unittest.main()
