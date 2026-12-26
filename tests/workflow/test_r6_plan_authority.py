"""R6 05C PlanAuthorityStore storage-trust tests (CPU-only, offline, stdlib)."""
from contextlib import closing
import inspect
import sqlite3
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts.legacy import ContractError, canonical, digest
from xmodel_ext.workflow.plan_authority import PlanAuthorityStore
from xmodel_ext.workflow.state import StateConflict


class _ToDictBody:
    def __init__(self, body):
        self._body = body

    def to_dict(self):
        return self._body


class PlanAuthorityStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "plan-authority.sqlite3"
        self.now = [1000.0]
        self.store = PlanAuthorityStore(self.path, clock=lambda: self.now[0],
                                       confirmation_ttl=60.0)

    def _plan_body(self, project_id="p1", plan_id="plan-1", revision=1, seed=0, **extra):
        body = {
            "project_id": project_id, "plan_id": plan_id, "id": plan_id,
            "revision": revision, "state": "READY", "task_type": "fine_tuning",
            "parameters": {"seed": seed, "max_steps": 10},
            # Deliberately not SHA-256 of full body: business digest is contract-owned.
            "plan_digest": f"business-plan-{project_id}-{plan_id}-{seed}",
        }
        body.update(extra)
        return body

    def _pf_body(self, project_id="p1", plan_id="plan-1", plan_digest=None,
                 pf_digest="business-pf-1", state="READY", blockers=(), **extra):
        if plan_digest is None:
            plan_digest = f"business-plan-{project_id}-{plan_id}-0"
        body = {
            "project_id": project_id, "plan_id": plan_id, "plan_digest": plan_digest,
            "preflight_digest": pf_digest, "state": state,
            "blockers": list(blockers), "confirmed": False, "confirmation_valid": False,
        }
        body.update(extra)
        return body

    def _save_pair(self, project_id="p1", plan_id="plan-1", plan_digest=None,
                   pf_digest="business-pf-1"):
        plan = self._plan_body(project_id, plan_id)
        if plan_digest is not None:
            plan["plan_digest"] = plan_digest
        self.store.save_plan(project_id, plan)
        pf = self._pf_body(project_id, plan_id, plan["plan_digest"], pf_digest)
        self.store.save_preflight(
            project_id, pf, state="READY", blockers=[],
            verifier_evidence={"live_fit": "server-checked", "registry_revision": 7})
        return plan, pf

    def _sql(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(sql, args).fetchall()
            db.commit()
            return rows

    def _drop_triggers(self, table):
        rows = self._sql(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (table,))
        with closing(sqlite3.connect(self.path)) as db:
            for (name,) in rows:
                db.execute(f'DROP TRIGGER "{name}"')
            db.commit()

    def _count(self, table):
        return self._sql(f"SELECT COUNT(*) FROM {table}")[0][0]

    # ------------------------------------------------------------------

    def test_business_digest_is_not_assumed_to_be_full_body_sha(self):
        plan = self._plan_body()
        self.assertNotEqual(digest(plan), plan["plan_digest"])
        returned = self.store.save_plan("p1", _ToDictBody(plan))
        self.assertEqual(returned, plan)
        self.assertEqual(self.store.get_plan("p1", plan["plan_digest"]), plan)
        rec = self.store.get_plan_record("p1", plan["plan_digest"])
        self.assertEqual(rec["storage_digest"], digest(plan))
        self.assertEqual(rec["body"], plan)

        pf = self._pf_body()
        self.store.save_preflight("p1", pf, verifier_evidence={"verdict": "ok"})
        pf_rec = self.store.get_preflight_record("p1", pf["preflight_digest"])
        self.assertEqual(pf_rec["storage_digest"], digest(pf))
        self.assertEqual(pf_rec["state"], "READY")
        self.assertEqual(pf_rec["blockers"], [])
        self.assertEqual(pf_rec["verifier_evidence"], {"verdict": "ok"})

    def test_cross_project_isolation_everywhere(self):
        plan, pf = self._save_pair("p1")
        p2_plan = self._plan_body("p2", "plan-1", seed=9)
        p2_plan["plan_digest"] = "p2-plan-digest"
        self.store.save_plan("p2", p2_plan)
        self.store.save_preflight(
            "p2", self._pf_body("p2", "plan-1", "p2-plan-digest", "p2-pf-digest"))

        for read in (
            lambda: self.store.get_plan("p2", plan["plan_digest"]),
            lambda: self.store.get_preflight("p2", pf["preflight_digest"]),
            lambda: self.store.get_plan_record("p2", plan["plan_digest"]),
            lambda: self.store.get_preflight_record("p2", pf["preflight_digest"]),
        ):
            with self.assertRaises(KeyError):
                read()

        with self.assertRaises(ContractError):
            self.store.save_plan("p2", plan)  # embedded project_id p1
        with self.assertRaises(ContractError):
            self.store.save_preflight("p2", pf)  # embedded project_id p1

        # p1 confirmation cannot bind a p2 preflight digest or be read from p2.
        p2_pf = self.store.get_preflight("p2", "p2-pf-digest")
        with self.assertRaises((KeyError, StateConflict)):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], p2_pf["preflight_digest"], actor="user-1")
        conf = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="user-1")
        with self.assertRaises(KeyError):
            self.store.get_confirmation("p2", conf["confirmation_id"])
        self.assertIsNone(self.store.find_confirmation("p2", conf["confirmation_id"]))
        with self.assertRaises(KeyError):
            self.store.revoke_confirmation("p2", conf["confirmation_id"], actor="user-2")
        self.assertEqual(self._count("confirmation_revocations"), 0)

        # Even with identical digest text, a confirmation is bound to its project/plan/pf.
        with self.assertRaises(KeyError):
            self.store.get_confirmation("p1", plan_digest="p2-plan-digest",
                                        preflight_digest="p2-pf-digest")

    def test_body_and_metadata_tamper_detected_on_every_read(self):
        plan, pf = self._save_pair()
        # 1) Semantic body edit with trigger dropped.
        self._drop_triggers("plan_records")
        tampered = dict(plan, parameters={"seed": 999, "max_steps": 10})
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE plan_records SET body_json=? WHERE project_id='p1'",
                       (canonical(tampered).decode(),))
            db.commit()
        with self.assertRaises(ContractError):
            self.store.get_plan("p1", plan["plan_digest"])
        # Even non-confirming lookups through a fresh instance fail closed.
        with self.assertRaises(ContractError):
            PlanAuthorityStore(self.path).get_plan("p1", plan["plan_digest"])

        # 2) Non-canonical JSON reformatting alone is rejected.
        self._drop_triggers("preflight_records")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT body_json FROM preflight_records").fetchone()
            spaced = "{ " + row[0][1:] + " "
            db.execute("UPDATE preflight_records SET body_json=?", (spaced,))
            db.commit()
        with self.assertRaises(ContractError):
            self.store.get_preflight("p1", pf["preflight_digest"])

    def test_metadata_tamper_and_post_issuance_tamper_block_confirmation_reads(self):
        plan, pf = self._save_pair()
        conf = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="trusted-user")
        cid = conf["confirmation_id"]
        self.assertEqual(self.store.get_confirmation("p1", cid)["actor"], "trusted-user")

        # Direct metadata column tamper on preflight verifier_evidence is caught.
        self._drop_triggers("preflight_records")
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE preflight_records SET verifier_evidence_json='{}'")
            db.commit()
        with self.assertRaises(ContractError):
            self.store.get_preflight_record("p1", pf["preflight_digest"])
        with self.assertRaises(ContractError):
            self.store.get_confirmation("p1", cid)

        # Fresh valid setup: tampering referenced plan AFTER confirmation blocks read.
        path2 = Path(self.tmp.name) / "second.sqlite3"
        s2 = PlanAuthorityStore(path2)
        p2 = self._plan_body("p1", "plan-2", plan_digest="pd-2")
        f2 = self._pf_body("p1", "plan-2", "pd-2", "pf-2")
        s2.save_plan("p1", p2)
        s2.save_preflight("p1", f2)
        c2 = s2.issue_confirmation("p1", "pd-2", "pf-2", actor="trusted-user")
        with closing(sqlite3.connect(path2)) as db:
            for trig in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='plan_records'"
            ).fetchall():
                db.execute(f'DROP TRIGGER "{trig[0]}"')
            bad_body = dict(p2, parameters={"seed": 12345})
            db.execute("UPDATE plan_records SET body_json=?", (canonical(bad_body).decode(),))
            db.commit()
        with self.assertRaises(ContractError):
            s2.get_confirmation("p1", c2["confirmation_id"])

        # Tampering confirmation columns (actor / expiry / plan binding) fails integrity check.
        path3 = Path(self.tmp.name) / "third.sqlite3"
        s3 = PlanAuthorityStore(path3)
        s3.save_plan("p1", p2)
        s3.save_preflight("p1", f2)
        c3 = s3.issue_confirmation("p1", "pd-2", "pf-2", actor="trusted-user")
        with closing(sqlite3.connect(path3)) as db:
            db.execute("DROP TRIGGER confirmations_no_update")
            db.execute("UPDATE confirmations SET actor='mallory', expires_at=9999999999")
            db.commit()
        with self.assertRaises(ContractError):
            s3.get_confirmation("p1", c3["confirmation_id"])

    def test_blocked_cannot_be_flipped_to_ready_without_new_record(self):
        plan = self._plan_body(state="BLOCKED")
        self.store.save_plan("p1", plan)
        blocked = self._pf_body(
            "p1", "plan-1", plan["plan_digest"], "pf-blocked",
            state="BLOCKED", blockers=["MODEL_MISSING"], confirmed=True,
            confirmation_valid=True, plannable=True)
        self.store.save_preflight(
            "p1", blocked, state="BLOCKED", blockers=["MODEL_MISSING"],
            verifier_evidence={"source": "server"})

        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], "pf-blocked", actor="user-1")
        self.assertEqual(self._count("confirmations"), 0)

        # Client strips/changes fields to READY while reusing the old digest.
        forged = dict(blocked, state="READY", blockers=[], reasons=[], confirmed=True,
                      plannable=True)
        with self.assertRaises(StateConflict):
            self.store.save_preflight("p1", forged, plan_digest=plan["plan_digest"])
        # Also passing explicit server-looking state args cannot override stored body.
        with self.assertRaises((ContractError, StateConflict)):
            self.store.save_preflight(
                "p1", blocked, state="READY", blockers=[], preflight_digest="pf-blocked",
                plan_digest=plan["plan_digest"])

        self.assertEqual(self._count("preflight_records"), 1)
        self.assertEqual(self._count("confirmations"), 0)
        still = self.store.get_preflight_record("p1", "pf-blocked")
        self.assertEqual(still["state"], "BLOCKED")
        self.assertEqual(still["blockers"], ["MODEL_MISSING"])
        self.assertEqual(still["body"]["state"], "BLOCKED")
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation("p1", plan["plan_digest"], "pf-blocked", actor="user-1")

        # Fresh save: READY must have empty blockers.
        with self.assertRaises(ContractError):
            self.store.save_preflight(
                "p1", self._pf_body(pf_digest="pf-bad", state="READY", blockers=["B1"]))
        self.assertEqual(self._count("preflight_records"), 1)

    def test_confirmation_expiry_and_append_only_revocation_events(self):
        plan, pf = self._save_pair()
        conf = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="alice", ttl_seconds=30)
        cid = conf["confirmation_id"]
        self.assertEqual(conf["expires_at"], 1030.0)
        self.assertEqual(self.store.get_confirmation("p1", cid)["confirmation_id"], cid)
        # Lookup by binding (service run path) also works.
        by_binding = self.store.get_confirmation(
            "p1", plan_digest=plan["plan_digest"], preflight_digest=pf["preflight_digest"])
        self.assertEqual(by_binding["confirmation_id"], cid)

        # Revoke appends a separate event and leaves confirmation row byte-identical.
        before = self._sql("SELECT * FROM confirmations")[0]
        rev1 = self.store.revoke_confirmation(
            "p1", cid, actor="alice", reason="user cancelled", now=self.now[0])
        after = self._sql("SELECT * FROM confirmations")[0]
        self.assertEqual(before, after)
        self.assertEqual(self._count("confirmation_revocations"), 1)
        rev_replay = self.store.revoke_confirmation(
            "p1", cid, actor="alice", reason="user cancelled", now=self.now[0] + 5)
        self.assertEqual(rev_replay["revocation_id"], rev1["revocation_id"])
        self.assertEqual(self._count("confirmation_revocations"), 1)
        with self.assertRaises(StateConflict):
            self.store.revoke_confirmation("p1", cid, actor="mallory", reason="other")
        with self.assertRaises(KeyError):
            self.store.get_confirmation("p1", cid)
        self.assertIsNone(self.store.find_confirmation("p1", cid))

        # Expiry boundary: issued_at <= now < expires_at.
        self.now[0] = 2000.0
        conf2 = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="bob", ttl_seconds=10)
        self.now[0] = 2009.999
        self.assertIsNotNone(self.store.get_confirmation("p1", conf2["confirmation_id"]))
        self.now[0] = 2010.0  # exact expiry instant is expired
        with self.assertRaises(KeyError):
            self.store.get_confirmation("p1", conf2["confirmation_id"])
        # A lookup scoped to a different digest cannot return another binding's confirmation.
        with self.assertRaises(KeyError):
            self.store.get_confirmation(
                "p1", plan_digest="other-plan", preflight_digest=pf["preflight_digest"])
        self.assertTrue(any(r["revocation_id"] == rev1["revocation_id"]
                            for r in [rev_replay]))

    def test_idempotent_replay_and_different_body_conflict(self):
        plan = self._plan_body()
        first = self.store.save_plan("p1", plan, request_key="compile-1")
        again = self.store.save_plan("p1", _ToDictBody(plan), request_key="compile-1")
        by_digest = self.store.save_plan("p1", plan)
        self.assertEqual(first, again)
        self.assertEqual(first, by_digest)
        self.assertEqual(self._count("plan_records"), 1)

        different = dict(plan, parameters={"seed": 42, "max_steps": 10})
        with self.assertRaises(StateConflict):
            self.store.save_plan("p1", different)  # same plan_digest, changed seed in body
        with self.assertRaises(StateConflict):
            self.store.save_plan("p1", self._plan_body(seed=77), request_key="compile-1")
        self.assertEqual(self._count("plan_records"), 1)
        self.assertEqual(self.store.get_plan("p1", plan["plan_digest"]), plan)

        pf = self._pf_body(plan_digest=plan["plan_digest"])
        self.store.save_preflight("p1", pf, verifier_evidence={"v": 1}, request_key="pre-1")
        self.store.save_preflight("p1", pf, verifier_evidence={"v": 1}, request_key="pre-1")
        self.assertEqual(self._count("preflight_records"), 1)
        # Same preflight_digest with changed verifier evidence is a conflict.
        with self.assertRaises(StateConflict):
            self.store.save_preflight("p1", pf, verifier_evidence={"v": 2})
        # Same preflight_digest with changed non-business body field is a conflict.
        with self.assertRaises(StateConflict):
            self.store.save_preflight(
                "p1", dict(pf, evaluated_at=123.0), verifier_evidence={"v": 1})
        # request_key bound to another preflight_digest is a conflict.
        with self.assertRaises(StateConflict):
            self.store.save_preflight(
                "p1", dict(pf, preflight_digest="pf-other"), verifier_evidence={"v": 1},
                request_key="pre-1")
        self.assertEqual(self._count("preflight_records"), 1)

        # Confirmation request_key idempotency + conflict.
        c1 = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="alice",
            ttl_seconds=45, request_key="confirm-req-1", now=1000.0)
        self.now[0] = 1005.0  # replay at a later time still returns original issuance
        c2 = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="alice",
            ttl_seconds=45, request_key="confirm-req-1", now=self.now[0])
        self.assertEqual(c1, c2)
        self.assertEqual(c2["issued_at"], 1000.0)
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], pf["preflight_digest"], actor="mallory",
                ttl_seconds=45, request_key="confirm-req-1")
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], pf["preflight_digest"], actor="alice",
                ttl_seconds=50, request_key="confirm-req-1")
        self.assertEqual(self._count("confirmations"), 1)

    def test_expected_digest_cas(self):
        p1 = self._plan_body(seed=1, revision=1)
        self.store.save_plan("p1", p1, expected_digest=None)  # expect empty head
        # Stale expected head on new body conflicts.
        p2 = self._plan_body(seed=2, revision=2)
        with self.assertRaises(StateConflict):
            self.store.save_plan("p1", p2, expected_digest="stale-digest")
        with self.assertRaises(StateConflict):
            self.store.save_plan("p1", p2, expected_digest=None)  # head no longer empty
        self.assertEqual(self._count("plan_records"), 1)

        self.store.save_plan("p1", p2, expected_digest=p1["plan_digest"])
        p3 = self._plan_body(seed=3, revision=3)
        with self.assertRaises(StateConflict):
            self.store.save_plan("p1", p3, expected_digest=p1["plan_digest"])
        self.store.save_plan("p1", p3, expected_digest=p2["plan_digest"])
        # Self-digest guard also accepted.
        p4 = self._plan_body(seed=4, revision=4)
        self.store.save_plan("p1", p4, expected_digest=p4["plan_digest"])
        self.assertEqual(self._count("plan_records"), 4)

        pf1 = self._pf_body(plan_digest=p1["plan_digest"], pf_digest="pf-cas-1")
        self.store.save_preflight(
            "p1", pf1, expected_digest=None, expected_plan_digest=p1["plan_digest"])
        with self.assertRaises(StateConflict):
            self.store.save_preflight(
                "p1", pf1, expected_plan_digest="wrong-plan")
        pf2 = self._pf_body(plan_digest=p1["plan_digest"], pf_digest="pf-cas-2")
        with self.assertRaises(StateConflict):
            self.store.save_preflight("p1", pf2, expected_digest="wrong-head")
        self.store.save_preflight("p1", pf2, expected_digest=pf1["preflight_digest"])
        self.assertEqual(self._count("preflight_records"), 2)

        # Confirmation-time CAS guards.
        p5 = self._plan_body(seed=5, revision=5)
        self.store.save_plan("p1", p5)
        pf5 = self._pf_body(pf_digest="pf-cas-5")
        pf5["plan_digest"] = p5["plan_digest"]
        self.store.save_preflight("p1", pf5)
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", p5["plan_digest"], "pf-cas-5", actor="u",
                expected_plan_digest=p1["plan_digest"])
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", p5["plan_digest"], "pf-cas-5", actor="u",
                expected_preflight_digest="old-pf")
        self.assertEqual(self._count("confirmations"), 0)

    def test_append_only_triggers_block_update_delete_and_replace(self):
        plan, pf = self._save_pair()
        conf = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="u", request_key="c-req")
        self.store.revoke_confirmation(
            "p1", conf["confirmation_id"], actor="u", request_key="r-req")
        self.store.save_plan("p1", self._plan_body(plan_id="plan-2"), request_key="pl-req")
        self.store.save_preflight(
            "p1", self._pf_body("p1", "plan-2",
                                self._plan_body(plan_id="plan-2")["plan_digest"], "pf-keyed"),
            request_key="pf-req")

        for table in ("plan_records", "preflight_records", "confirmations",
                      "confirmation_revocations"):
            with self.subTest(table=table), closing(sqlite3.connect(self.path)) as db:
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(f"UPDATE {table} SET rowid=rowid")
                db.rollback()
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(f"DELETE FROM {table}")
                db.rollback()

        # External raw connections default to recursive_triggers=OFF: REPLACE must still
        # be blocked by schema-level BEFORE INSERT anti-REPLACE triggers on every table.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA recursive_triggers").fetchone()[0], 0)
            for table, pk_col, alt_unique_col in (
                ("plan_records", "plan_digest", "request_key"),
                ("preflight_records", "preflight_digest", "request_key"),
                ("confirmations", "confirmation_id", "request_key"),
                ("confirmation_revocations", "revocation_id", "confirmation_id"),
            ):
                before = db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                self.assertGreater(len(before), 0)
                cols = [r[1] for r in db.execute(f"PRAGMA table_info({table})").fetchall()]
                col_list = ",".join(cols)
                placeholders = ",".join("?" for _ in cols)
                for row in before:
                    for verb in ("INSERT OR REPLACE INTO", "REPLACE INTO"):
                        with self.subTest(table=table, verb=verb):
                            with self.assertRaises(sqlite3.IntegrityError):
                                db.execute(
                                    f"{verb} {table}({col_list}) VALUES({placeholders})",
                                    tuple(row))
                            db.rollback()
                    if row[cols.index(alt_unique_col)] is not None:
                        mutated = list(row)
                        # Keep the existing UNIQUE value while changing the PK.
                        mutated[cols.index(pk_col)] = row[cols.index(pk_col)] + "-other"
                        with self.subTest(table=table, collision=alt_unique_col):
                            with self.assertRaises(sqlite3.IntegrityError):
                                db.execute(
                                    f"INSERT OR REPLACE INTO {table}({col_list}) "
                                    f"VALUES({placeholders})", tuple(mutated))
                            db.rollback()
                after = db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                self.assertEqual(before, after)

        # Explicit request_key UNIQUE collisions through INSERT OR REPLACE also fail.
        keyed_plan = self._plan_body(plan_id="plan-keyed", plan_digest="pd-keyed")
        self.store.save_plan("p1", keyed_plan, request_key="unique-req-key")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT * FROM plan_records WHERE request_key='unique-req-key'").fetchone()
            cols = [r[1] for r in db.execute("PRAGMA table_info(plan_records)").fetchall()]
            vals = list(row)
            vals[cols.index("plan_digest")] = "pd-keyed-other"
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    f"INSERT OR REPLACE INTO plan_records({','.join(cols)}) "
                    f"VALUES({','.join('?' for _ in cols)})", tuple(vals))
            db.rollback()
        with self.assertRaises(KeyError):
            self.store.get_plan("p1", "pd-keyed-other")
        self.assertEqual(self._count("plan_records"), 3)

        # Store connections also refuse same-PK INSERT OR REPLACE.
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store._db(write=True) as db:
                row = db.execute("SELECT * FROM plan_records").fetchone()
                db.execute(
                    "INSERT OR REPLACE INTO plan_records VALUES(?,?,?,?,?,?,?,?,?)",
                    (row["project_id"], row["plan_digest"], row["plan_id"], row["revision"],
                     row["body_json"], row["storage_digest"], row["record_digest"],
                     row["request_key"], 123.0))
        self.assertEqual(self._count("plan_records"), 3)

    def test_restart_recovery_and_cross_instance_visibility(self):
        plan, pf = self._save_pair()
        conf = self.store.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="restart-user",
            request_key="rk-restart")

        reopened = PlanAuthorityStore(self.path, clock=lambda: self.now[0], confirmation_ttl=60.0)
        self.assertEqual(reopened.get_plan("p1", plan["plan_digest"]), plan)
        self.assertEqual(reopened.get_preflight("p1", pf["preflight_digest"]), pf)
        got = reopened.get_confirmation("p1", conf["confirmation_id"])
        self.assertEqual(got["confirmation_id"], conf["confirmation_id"])
        self.assertEqual(got["actor"], "restart-user")

        # Idempotent replay across instances after restart.
        self.assertEqual(reopened.save_plan("p1", plan), plan)
        self.assertEqual(reopened.save_preflight(
            "p1", pf, verifier_evidence={"live_fit": "server-checked", "registry_revision": 7}), pf)
        replay_conf = reopened.issue_confirmation(
            "p1", plan["plan_digest"], pf["preflight_digest"], actor="restart-user",
            request_key="rk-restart")
        self.assertEqual(replay_conf["confirmation_id"], conf["confirmation_id"])
        self.assertEqual(self._count("plan_records"), 1)
        self.assertEqual(self._count("preflight_records"), 1)
        self.assertEqual(self._count("confirmations"), 1)

        # Revocation from another instance is immediately enforced here.
        reopened.revoke_confirmation("p1", conf["confirmation_id"], actor="restart-user")
        with self.assertRaises(KeyError):
            self.store.get_confirmation("p1", conf["confirmation_id"])
        third = PlanAuthorityStore(self.path)
        self.assertIsNone(third.find_confirmation("p1", conf["confirmation_id"]))
        self.assertEqual(third.list_confirmations("p1"), [])

    def test_client_style_actor_and_confirmed_injection_is_not_http_input(self):
        for method in (self.store.issue_confirmation, self.store.confirm):
            params = inspect.signature(method).parameters
            self.assertIn("actor", params)
            self.assertEqual(params["actor"].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(params["actor"].default, inspect.Parameter.empty)
            self.assertNotIn("confirmed", params)
            self.assertFalse(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()))

        plan = self._plan_body()
        self.store.save_plan("p1", plan)
        spoofed_pf = self._pf_body(
            plan_digest=plan["plan_digest"], pf_digest="pf-spoof", actor="http-attacker",
            confirmed=True, confirmation_valid=True, state="READY", blockers=[])
        self.store.save_preflight("p1", spoofed_pf, verifier_evidence={"server": True})

        # Client dict carrying actor/confirmed cannot be passed as positional binding or flag.
        client_body = {"plan_digest": plan["plan_digest"], "preflight_digest": "pf-spoof",
                       "actor": "http-attacker", "confirmed": True}
        with self.assertRaises((TypeError, ContractError)):
            self.store.issue_confirmation("p1", client_body, actor="trusted-principal")
        with self.assertRaises(TypeError):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], "pf-spoof", actor="trusted-principal", confirmed=True)
        # Omitting explicit trusted actor fails even though body contains actor/confirmed=True.
        with self.assertRaises(TypeError):
            self.store.issue_confirmation("p1", plan["plan_digest"], "pf-spoof")

        receipt = self.store.issue_confirmation(
            "p1", plan["plan_digest"], "pf-spoof", actor="trusted-principal")
        self.assertEqual(receipt["actor"], "trusted-principal")
        self.assertNotEqual(receipt["actor"], spoofed_pf["actor"])
        self.assertFalse(receipt["training_authorized"])
        self.assertFalse(receipt["runnable"])

        fields = self.store.plan_confirmation_fields(receipt)
        self.assertEqual(set(fields), {"project_id", "plan_id", "plan_digest",
                                      "preflight_digest", "confirmed", "actor"})
        self.assertEqual(fields["actor"], "trusted-principal")

        # Pre-existing caller-supplied confirmation body cannot be inserted via store.
        self.assertFalse(hasattr(self.store, "save_confirmation"))

    def test_in_memory_shared_cache_database_works_across_operations(self):
        mem = PlanAuthorityStore(":memory:")
        self.addCleanup(mem.close)
        with mem:
            plan = self._plan_body(project_id="mem")
            pf = self._pf_body("mem", "plan-1", plan["plan_digest"], "pf-mem")
            mem.save_plan("mem", plan)
            mem.save_preflight("mem", pf)
            conf = mem.issue_confirmation("mem", plan["plan_digest"], "pf-mem", actor="u")
            self.assertEqual(mem.get_confirmation("mem", conf["confirmation_id"]), conf)
            self.assertEqual(mem.plan_confirmation_fields(conf)["actor"], "u")

    def test_transaction_rollback_on_insert_failure(self):
        plan, pf = self._save_pair()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "CREATE TRIGGER reject_confirmation_insert BEFORE INSERT ON confirmations "
                "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
            db.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.issue_confirmation(
                "p1", plan["plan_digest"], pf["preflight_digest"], actor="u")
        self.assertEqual(self._count("confirmations"), 0)
        self.assertEqual(self.store.get_preflight("p1", pf["preflight_digest"]), pf)

    def test_plan_preflight_binding_mismatch_and_missing_records(self):
        plan_a = self._plan_body(plan_id="plan-a")
        plan_b = self._plan_body(plan_id="plan-b")
        self.store.save_plan("p1", plan_a)
        self.store.save_plan("p1", plan_b)
        # Preflight references plan_b but caller claims plan_a at confirmation.
        pf_for_b = self._pf_body("p1", "plan-b", plan_b["plan_digest"], "pf-for-b")
        self.store.save_preflight("p1", pf_for_b)
        with self.assertRaises(StateConflict):
            self.store.issue_confirmation(
                "p1", plan_a["plan_digest"], "pf-for-b", actor="u")
        # Embedded body plan_digest mismatch is rejected at save.
        with self.assertRaises(ContractError):
            self.store.save_preflight(
                "p1", pf_for_b, preflight_digest="pf-other", plan_digest=plan_a["plan_digest"])
        # Missing plan or preflight fails closed (KeyError), no confirmation row.
        with self.assertRaises(KeyError):
            self.store.issue_confirmation("p1", "missing-plan", "pf-for-b", actor="u")
        with self.assertRaises(KeyError):
            self.store.issue_confirmation("p1", plan_a["plan_digest"], "missing-pf", actor="u")
        self.assertEqual(self._count("confirmations"), 0)


if __name__ == "__main__":
    unittest.main()
