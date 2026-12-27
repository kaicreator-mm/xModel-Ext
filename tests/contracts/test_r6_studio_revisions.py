import math
import unittest

from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.contracts.studio import Objective, RevisionRef, new_objective_revision


PID = "a" * 32
OTHER = "b" * 32


def objective(**changes):
    values = {
        "languages": ("zh", "my"),
        "domain": "mobile translation",
        "deployment": "offline-mobile",
        "quality_priorities": ("severe_errors", "domain_quality"),
        "comparator": None,
    }
    values.update(changes)
    return Objective(**values)


class ObjectiveRevisionTests(unittest.TestCase):
    def test_revision_is_typed_stable_and_json_safe(self):
        comparator = RevisionRef(PID, "model", "J", 3200, "c" * 64)
        first = new_objective_revision(PID, "mobile", 1, objective(comparator=comparator))
        again = new_objective_revision(PID, "mobile", 1, objective(comparator=comparator))
        self.assertEqual(first, again)
        self.assertEqual(first.ref.kind, "objective")
        self.assertEqual(first.ref.revision, 1)
        self.assertEqual(len(first.ref.digest), 64)
        self.assertEqual(first.to_dict()["objective"]["languages"], ["zh", "my"])
        self.assertEqual(first.to_dict()["objective"]["comparator"]["id"], "J")

    def test_revision_and_project_change_identity(self):
        base = new_objective_revision(PID, "mobile", 1, objective())
        self.assertNotEqual(base.ref.digest, new_objective_revision(PID, "mobile", 2, objective()).ref.digest)
        self.assertNotEqual(base.ref.digest, new_objective_revision(OTHER, "mobile", 1, objective()).ref.digest)

    def test_invalid_objective_fields_are_rejected(self):
        cases = [
            {"languages": ()},
            {"languages": ("zh", "zh")},
            {"languages": ("not a language",)},
            {"domain": ""},
            {"deployment": ""},
            {"quality_priorities": ()},
            {"quality_priorities": ("domain_quality", "domain_quality")},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                objective(**changes)

    def test_cross_project_comparator_is_rejected(self):
        comparator = RevisionRef(OTHER, "model", "J", 1, "c" * 64)
        with self.assertRaises(ContractError):
            new_objective_revision(PID, "mobile", 1, objective(comparator=comparator))

    def test_unknown_and_nonfinite_values_fail_closed(self):
        with self.assertRaises(ContractError):
            RevisionRef(PID, "model", "J", 0, "c" * 64)
        with self.assertRaises(ContractError):
            RevisionRef(PID, "model", "J", 1, "not-a-digest")
        with self.assertRaises(ContractError):
            Objective.from_dict({
                "languages": ["zh", "my"], "domain": "mobile", "deployment": "offline",
                "quality_priorities": ["domain_quality"], "comparator": None,
                "estimated_cost": math.nan,
            })


if __name__ == "__main__":
    unittest.main()
