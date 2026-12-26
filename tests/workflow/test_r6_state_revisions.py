import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from xmodel_ext.contracts import canonical
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.contracts.studio import Objective
from xmodel_ext.workflow.state import StateConflict, StateStore


class R6StateRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL)")
            db.execute("INSERT INTO projects VALUES (?, ?, ?)", ("legacy", "Legacy", "translation"))
            db.execute("INSERT INTO projects VALUES (?, ?, ?)", ("other", "Other", "other-domain"))
            db.commit()
        self.backup = self.path.with_name(self.path.name + ".pre-r6")
        self.store = StateStore(self.path)
        self.objective = Objective(("zh", "my"), "mobile", "offline", ("domain_quality",), None)

    def test_old_database_double_upgrade_and_append_only_revisions(self):
        snapshot_hash = hashlib.sha256(self.backup.read_bytes()).hexdigest()
        self.assertEqual(StateStore(self.path).project("legacy")["name"], "Legacy")
        self.assertEqual(hashlib.sha256(self.backup.read_bytes()).hexdigest(), snapshot_hash)
        first = self.store.save_objective("legacy", "mobile", self.objective)
        second = self.store.save_objective("legacy", "mobile", self.objective, expected_revision=1)
        self.assertEqual((first.ref.revision, second.ref.revision), (1, 2))
        self.assertEqual(self.store.objective("legacy", "mobile"), second)
        self.assertEqual(len(self.store.objective_revisions("legacy", "mobile")), 2)
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store._tx() as db:
                db.execute("UPDATE objective_revisions SET objective_json='{}' WHERE project_id='legacy'")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store._tx() as db:
                db.execute("DELETE FROM objective_revisions WHERE project_id='legacy'")

    def test_cross_project_reads_and_writes_are_isolated(self):
        self.store.save_objective("legacy", "mobile", self.objective)
        with self.assertRaises(KeyError):
            self.store.objective("other", "mobile")
        with self.assertRaises(KeyError):
            self.store.objective("legacy", "missing")
        with self.assertRaises(KeyError):
            self.store.save_objective("missing", "mobile", self.objective)

    def test_expected_revision_conflict_preserves_current(self):
        first = self.store.save_objective("legacy", "mobile", self.objective)
        with self.assertRaises(StateConflict):
            self.store.save_objective("legacy", "mobile", self.objective, expected_revision=9)
        with self.assertRaises(StateConflict):
            self.store.save_objective("legacy", "mobile", self.objective)
        self.assertEqual(self.store.objective("legacy", "mobile"), first)
        self.assertEqual(len(self.store.objective_revisions("legacy", "mobile")), 1)

    def test_transaction_failure_rolls_back_revision_and_pointer(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TRIGGER reject_r6_objective BEFORE INSERT ON objective_revisions BEGIN SELECT RAISE(ABORT, 'injected'); END")
            db.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save_objective("legacy", "mobile", self.objective)
        self.assertEqual(self.store.objective_revisions("legacy", "mobile"), [])
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DROP TRIGGER reject_r6_objective")
            db.commit()
        self.assertEqual(self.store.save_objective("legacy", "mobile", self.objective).ref.revision, 1)

    def test_read_rejects_stored_identity_mismatch(self):
        raw = canonical(self.objective.to_dict()).decode()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO objective_revisions VALUES ('legacy','mobile',1,?,?)", (raw, "0" * 64))
            db.commit()
        with self.assertRaises(ContractError):
            self.store.objective_revisions("legacy", "mobile")

    def test_interrupted_schema_upgrade_rolls_back_and_keeps_snapshot(self):
        path = Path(self.tmp.name) / "interrupted.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL)")
            db.execute("INSERT INTO projects VALUES ('legacy','Legacy','translation')")
            db.execute("CREATE VIEW objective_revisions AS SELECT 'legacy' AS project_id")
            db.commit()
        with self.assertRaises(sqlite3.OperationalError):
            StateStore(path)
        backup = path.with_name(path.name + ".pre-r6")
        self.assertTrue(backup.is_file())
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT name FROM projects WHERE id='legacy'").fetchone()[0], "Legacy")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='objective_current'").fetchone()[0], 0)
        with closing(sqlite3.connect(backup)) as db:
            self.assertEqual(db.execute("SELECT name FROM projects WHERE id='legacy'").fetchone()[0], "Legacy")

    def test_old_program_can_reopen_unmigrated_backup(self):
        self.store.save_objective("legacy", "mobile", self.objective)
        with closing(sqlite3.connect(self.backup)) as old_db:
            self.assertEqual(old_db.execute("SELECT name FROM projects WHERE id='legacy'").fetchone()[0], "Legacy")
            self.assertEqual(old_db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='objective_revisions'").fetchone()[0], 0)
        with closing(sqlite3.connect(self.path)) as old_db:
            self.assertEqual(old_db.execute("SELECT id, name, domain FROM projects WHERE id='legacy'").fetchone(), ("legacy", "Legacy", "translation"))

    def test_create_project_preserves_unknown_legacy_columns(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("ALTER TABLE projects ADD COLUMN future_metadata TEXT")
            db.execute("UPDATE projects SET future_metadata='preserve-me' WHERE id='legacy'")
            db.commit()
        created = self.store.create_project("New project", "translation")
        self.assertEqual(created["name"], "New project")
        self.assertEqual(self.store.project("legacy")["domain"], "translation")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT future_metadata FROM projects WHERE id='legacy'").fetchone()[0], "preserve-me")


if __name__ == "__main__":
    unittest.main()
