import hashlib
import unittest
from pathlib import Path

from xmodel_ext.contracts.experience import LIBRARY, query_experiences


class V100PracticeExperienceTests(unittest.TestCase):
    def test_transfer_records_are_source_bound_and_advisory(self):
        path = "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md"
        records = [r for r in LIBRARY.values() if r.source_path == path]
        self.assertEqual(len(records), 6)
        self.assertEqual({r.outcome for r in records}, {"SCOPED_SUCCESS", "NEGATIVE"})
        self.assertEqual(len({r.witness_id for r in records}), 6)
        expected = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for record in records:
            self.assertEqual(record.source_sha256, expected)
            self.assertEqual(record.source_commit, "d447ca4dbe52f7e6749430ed04ea715d92a48f79")
            self.assertFalse(record.public()["runnable"])
            self.assertFalse(record.public()["selected_model_qualified"])

    def test_queries_keep_external_results_advisory(self):
        result = query_experiences(method="qlora", outcome="SCOPED_SUCCESS")
        self.assertFalse(result["runnable"])
        self.assertFalse(result["training_authorized"])
        self.assertTrue(any("External MT-Pruning" in r["condition"] for r in result["records"]))
        self.assertTrue(all(not r["runnable"] for r in result["records"]))
        negatives = query_experiences(method="lora_sft", outcome="NEGATIVE")
        self.assertTrue(any("DF13" in r["condition"] for r in negatives["records"]))


if __name__ == "__main__":
    unittest.main()
