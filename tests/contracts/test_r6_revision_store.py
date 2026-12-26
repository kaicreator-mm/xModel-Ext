import json
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts.methods import new_method_revision, new_preset
from xmodel_ext.contracts.revisions import RevisionStore
from xmodel_ext.contracts.template_graph import template_from_r41
from xmodel_ext.workflow.state import StateConflict


class R6RevisionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "revisions.sqlite3"
        self.store = RevisionStore(self.path)
        fixture = json.loads((Path(__file__).parents[2] / "docs" / "implementation" / "0.1.0" / "R6" / "r41.json").read_text())
        self.template = template_from_r41(fixture).to_dict()
        self.template["project_id"] = "p1"

    def test_template_revision_reopen_replay_and_cas(self):
        saved = self.store.save("template", "p1", self.template, expected_revision=0)
        self.assertEqual(saved.revision, 1)
        self.assertEqual(self.store.save("template", "p1", self.template, expected_revision=1).digest, saved.digest)
        self.template["revision"] = 2
        self.template["parent_digest"] = saved.digest
        second = self.store.save("template", "p1", self.template, expected_revision=1)
        self.assertEqual(second.revision, 2)
        with self.assertRaises(StateConflict):
            self.store.save("template", "p1", self.template, expected_revision=0)
        reopened = RevisionStore(self.path)
        self.assertEqual(reopened.get("template", "p1", self.template["id"])["digest"], second.digest)
        self.assertEqual(len(reopened.list("template", "p1")["items"]), 1)

    def test_method_preset_and_cross_project(self):
        method = new_method_revision("p1", "lora_sft", 1).to_dict()
        preset = new_preset("p1", "base", "lora_sft", 1, parameters={"seed": 0}).to_dict()
        self.store.save("method", "p1", method, expected_revision=0)
        self.store.save("preset", "p1", preset, expected_revision=0)
        self.assertEqual(self.store.get("method", "p1", "lora_sft")["digest"], method["digest"])
        self.assertEqual(self.store.get("preset", "p1", "base")["parameters"]["seed"], 0)
        with self.assertRaises(ValueError):
            self.store.save("method", "p2", method, expected_revision=0)
        with self.assertRaises(ValueError):
            self.store.save("preset", "p2", preset, expected_revision=0)


if __name__ == "__main__":
    unittest.main()
