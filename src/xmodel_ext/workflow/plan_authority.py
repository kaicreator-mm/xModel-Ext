"""Server-side append-only authority storage for R6 05C plan artifacts.

Trust boundary
--------------
This store is an internal service dependency, never an HTTP request model.  The
calling service must pass only server-compiled plan/preflight objects (or their
full dict bodies) plus server-side state/blockers/verifier evidence.  Business
``plan_digest`` / ``preflight_digest`` derivation and verification belong to the
plan contracts; this module deliberately never equates them with a SHA-256 of
the full serialized body.

Instead, every stored body also carries a canonical ``storage_digest`` and a
full-row ``record_digest``.  Every read re-parses with duplicate-key/non-finite
rejection, re-canonicalizes, compares the exact stored JSON and both digests, and
cross-checks metadata columns against body fields.  Confirmation issuance takes
a required keyword-only ``actor`` from trusted service context (never ``confirmed``
and never an actor embedded in a client body).  Reading a confirmation joins the
same-project plan and preflight rows and filters out expired, revoked, or non-READY
records.  Revocation appends a new immutable event row; history is never updated.

This module does NOT decide run authorization, re-verify live registries/FIT, or
recompute compiler bindings.  Those decisions remain in the calling service.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Mapping
import math
from pathlib import Path
import sqlite3
import time
import uuid

from ..contracts.legacy import ContractError, canonical, digest, loads, require
from .state import StateConflict


class _Unset:
    def __repr__(self):
        return "UNSET"


_UNSET = _Unset()
_DEFAULT_CONFIRMATION_TTL = 300.0

_DDL = """
CREATE TABLE IF NOT EXISTS plan_records(
 project_id TEXT NOT NULL,
 plan_digest TEXT NOT NULL,
 plan_id TEXT,
 revision INTEGER,
 body_json TEXT NOT NULL,
 storage_digest TEXT NOT NULL,
 record_digest TEXT NOT NULL,
 request_key TEXT,
 created_at REAL NOT NULL,
 PRIMARY KEY(project_id, plan_digest),
 UNIQUE(project_id, request_key)
);
CREATE INDEX IF NOT EXISTS plan_records_plan_id_idx
 ON plan_records(project_id, plan_id);
CREATE UNIQUE INDEX IF NOT EXISTS plan_records_plan_rev_uniq
 ON plan_records(project_id, plan_id, revision)
 WHERE plan_id IS NOT NULL AND revision IS NOT NULL;

CREATE TABLE IF NOT EXISTS preflight_records(
 project_id TEXT NOT NULL,
 preflight_digest TEXT NOT NULL,
 plan_digest TEXT NOT NULL,
 plan_id TEXT,
 state TEXT NOT NULL,
 blockers_json TEXT NOT NULL,
 verifier_evidence_json TEXT NOT NULL,
 body_json TEXT NOT NULL,
 storage_digest TEXT NOT NULL,
 record_digest TEXT NOT NULL,
 request_key TEXT,
 created_at REAL NOT NULL,
 PRIMARY KEY(project_id, preflight_digest),
 UNIQUE(project_id, preflight_digest, plan_digest),
 UNIQUE(project_id, request_key)
);
CREATE INDEX IF NOT EXISTS preflight_records_plan_digest_idx
 ON preflight_records(project_id, plan_digest);

CREATE TABLE IF NOT EXISTS confirmations(
 project_id TEXT NOT NULL,
 confirmation_id TEXT NOT NULL,
 plan_id TEXT,
 plan_digest TEXT NOT NULL,
 preflight_digest TEXT NOT NULL,
 actor TEXT NOT NULL,
 issued_at REAL NOT NULL,
 expires_at REAL NOT NULL,
 body_json TEXT NOT NULL,
 storage_digest TEXT NOT NULL,
 record_digest TEXT NOT NULL,
 request_key TEXT,
 PRIMARY KEY(project_id, confirmation_id),
 UNIQUE(project_id, request_key),
 FOREIGN KEY(project_id, plan_digest)
  REFERENCES plan_records(project_id, plan_digest),
 FOREIGN KEY(project_id, preflight_digest, plan_digest)
  REFERENCES preflight_records(project_id, preflight_digest, plan_digest)
);
CREATE INDEX IF NOT EXISTS confirmations_binding_idx
 ON confirmations(project_id, plan_digest, preflight_digest);

CREATE TABLE IF NOT EXISTS confirmation_revocations(
 project_id TEXT NOT NULL,
 revocation_id TEXT NOT NULL,
 confirmation_id TEXT NOT NULL,
 revoked_at REAL NOT NULL,
 actor TEXT NOT NULL,
 reason TEXT NOT NULL,
 body_json TEXT NOT NULL,
 storage_digest TEXT NOT NULL,
 record_digest TEXT NOT NULL,
 request_key TEXT,
 PRIMARY KEY(project_id, revocation_id),
 UNIQUE(project_id, confirmation_id),
 UNIQUE(project_id, request_key),
 FOREIGN KEY(project_id, confirmation_id)
  REFERENCES confirmations(project_id, confirmation_id)
);

CREATE TRIGGER IF NOT EXISTS plan_records_no_update BEFORE UPDATE ON plan_records
BEGIN SELECT RAISE(ABORT,'plan_records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS plan_records_no_delete BEFORE DELETE ON plan_records
BEGIN SELECT RAISE(ABORT,'plan_records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS preflight_records_no_update BEFORE UPDATE ON preflight_records
BEGIN SELECT RAISE(ABORT,'preflight_records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS preflight_records_no_delete BEFORE DELETE ON preflight_records
BEGIN SELECT RAISE(ABORT,'preflight_records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS confirmations_no_update BEFORE UPDATE ON confirmations
BEGIN SELECT RAISE(ABORT,'confirmations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS confirmations_no_delete BEFORE DELETE ON confirmations
BEGIN SELECT RAISE(ABORT,'confirmations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS confirmation_revocations_no_update BEFORE UPDATE ON confirmation_revocations
BEGIN SELECT RAISE(ABORT,'confirmation_revocations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS confirmation_revocations_no_delete BEFORE DELETE ON confirmation_revocations
BEGIN SELECT RAISE(ABORT,'confirmation_revocations are append-only'); END;

-- BEFORE INSERT fires before SQLite REPLACE conflict resolution, blocking the
-- implicit DELETE even on connections with recursive_triggers=OFF (default).
CREATE TRIGGER IF NOT EXISTS plan_records_no_replace BEFORE INSERT ON plan_records
BEGIN SELECT RAISE(ABORT,'plan_records are append-only') WHERE
 (EXISTS(SELECT 1 FROM plan_records WHERE project_id=NEW.project_id AND plan_digest=NEW.plan_digest))
 OR (NEW.request_key IS NOT NULL AND EXISTS(SELECT 1 FROM plan_records WHERE project_id=NEW.project_id AND request_key=NEW.request_key));
END;
CREATE TRIGGER IF NOT EXISTS preflight_records_no_replace BEFORE INSERT ON preflight_records
BEGIN SELECT RAISE(ABORT,'preflight_records are append-only') WHERE
 (EXISTS(SELECT 1 FROM preflight_records WHERE project_id=NEW.project_id AND preflight_digest=NEW.preflight_digest))
 OR (NEW.request_key IS NOT NULL AND EXISTS(SELECT 1 FROM preflight_records WHERE project_id=NEW.project_id AND request_key=NEW.request_key));
END;
CREATE TRIGGER IF NOT EXISTS confirmations_no_replace BEFORE INSERT ON confirmations
BEGIN SELECT RAISE(ABORT,'confirmations are append-only') WHERE
 (EXISTS(SELECT 1 FROM confirmations WHERE project_id=NEW.project_id AND confirmation_id=NEW.confirmation_id))
 OR (NEW.request_key IS NOT NULL AND EXISTS(SELECT 1 FROM confirmations WHERE project_id=NEW.project_id AND request_key=NEW.request_key));
END;
CREATE TRIGGER IF NOT EXISTS confirmation_revocations_no_replace BEFORE INSERT ON confirmation_revocations
BEGIN SELECT RAISE(ABORT,'confirmation_revocations are append-only') WHERE
 (EXISTS(SELECT 1 FROM confirmation_revocations WHERE project_id=NEW.project_id AND revocation_id=NEW.revocation_id))
 OR (EXISTS(SELECT 1 FROM confirmation_revocations WHERE project_id=NEW.project_id AND confirmation_id=NEW.confirmation_id))
 OR (NEW.request_key IS NOT NULL AND EXISTS(SELECT 1 FROM confirmation_revocations WHERE project_id=NEW.project_id AND request_key=NEW.request_key));
END;
"""


def _identifier(value, name):
    require(isinstance(value, str) and bool(value.strip()) and len(value) <= 256,
            f"{name} must be a non-empty string")
    return value


def _actor(value):
    require(isinstance(value, str) and 0 < len(value.strip()) <= 128,
            "trusted server actor required")
    return value


def _finite_number(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _request_key(value):
    if value is None:
        return None
    require(isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip(),
            "invalid request_key")
    return value


def _body_dict(value, label):
    if isinstance(value, Mapping):
        raw = dict(value)
    elif callable(getattr(value, "to_dict", None)):
        raw = value.to_dict()
    else:
        raw = None
    require(isinstance(raw, dict), f"{label} body must be a dict or expose to_dict()")
    try:
        raw_bytes = canonical(raw)
        parsed = loads(raw_bytes.decode("utf-8"))
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"{label} body is not canonical JSON: {exc}") from None
    require(type(parsed) is dict, f"{label} body must be a JSON object")
    return parsed, raw_bytes.decode("utf-8")


def _attr_or_key(obj, body, *names):
    for name in names:
        val = getattr(obj, name, None)
        if isinstance(val, str) and val:
            return val
    for name in names:
        val = body.get(name)
        if isinstance(val, str) and val:
            return val
    return None


class PlanAuthorityStore:
    """SQLite single-file append-only store for server plan authority facts.

    Each operation uses a short-lived SQLite connection, ``foreign_keys=ON``,
    ``recursive_triggers=ON`` and a transaction (``BEGIN IMMEDIATE`` for writes).
    Multiple store instances may share the same database file safely.
    """

    def __init__(self, path, *, clock=time.time, confirmation_ttl=_DEFAULT_CONFIRMATION_TTL,
                 ttl_seconds=None):
        require(callable(clock), "clock must be callable")
        if ttl_seconds is not None:
            confirmation_ttl = ttl_seconds
        ttl = _finite_number(confirmation_ttl, "confirmation_ttl")
        require(ttl > 0, "confirmation_ttl must be positive")
        self.path = Path(path)
        self._anchor = None
        if str(path) == ":memory:":
            # Per-operation connections need one shared-cache database anchored by
            # a connection kept open for the lifetime of this store instance.
            self._dsn = f"file:plan-authority-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._uri = True
            self._anchor = self._connect()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._dsn = str(self.path)
            self._uri = False
        self.clock = clock
        self.confirmation_ttl = ttl
        with self._db() as db:
            try:
                db.executescript("BEGIN IMMEDIATE;\n" + _DDL + "\nCOMMIT;")
            except BaseException:
                try:
                    db.rollback()
                except sqlite3.Error:
                    pass
                raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return None

    def close(self):
        """Close the optional ``:memory:`` anchor connection (file DBs are per-op)."""
        if self._anchor is not None:
            anchor, self._anchor = self._anchor, None
            anchor.close()

    def _connect(self):
        db = sqlite3.connect(self._dsn, timeout=10, isolation_level=None, uri=self._uri)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        # Make INSERT OR REPLACE fire the BEFORE DELETE append-only triggers.
        db.execute("PRAGMA recursive_triggers=ON")
        return db

    @contextmanager
    def _db(self, *, write=False):
        db = self._connect()
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                try:
                    db.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            db.close()

    @contextmanager
    def _read_tx(self):
        db = self._connect()
        try:
            db.execute("BEGIN")
            yield db
            db.commit()
        except BaseException:
            try:
                db.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            db.close()

    def _now(self, now=None):
        value = self.clock() if now is None else now
        return _finite_number(value, "now")

    @staticmethod
    def _one(db, sql, args, message="record not found"):
        row = db.execute(sql, args).fetchone()
        if row is None:
            raise KeyError(message)
        return row

    @staticmethod
    def _json_load(text, label):
        try:
            return loads(text)
        except Exception as exc:
            raise ContractError(f"stored {label} is not valid canonical JSON: {exc}") from None

    # ------------------------------------------------------------------
    # Decode + tamper verification (every read path uses these helpers)
    # ------------------------------------------------------------------

    @staticmethod
    def _check_body_envelope(row, label):
        body = PlanAuthorityStore._json_load(row["body_json"], f"{label} body")
        require(type(body) is dict, f"stored {label} body must be an object")
        try:
            raw = canonical(body).decode("utf-8")
        except Exception:
            raise ContractError(f"stored {label} body is not canonical JSON") from None
        require(raw == row["body_json"], f"stored {label} body JSON is not canonical (tampered)")
        require(digest(body) == row["storage_digest"],
                f"stored {label} storage_digest mismatch (tampered)")
        if body.get("project_id") is not None:
            require(body["project_id"] == row["project_id"],
                    f"stored {label} project_id mismatch")
        return body

    @staticmethod
    def _plan_record_digest(row):
        envelope = {
            "kind": "plan_record", "project_id": row["project_id"],
            "plan_digest": row["plan_digest"], "plan_id": row["plan_id"],
            "revision": row["revision"], "body_json": row["body_json"],
            "storage_digest": row["storage_digest"],
            "request_key": row["request_key"], "created_at": row["created_at"],
        }
        return digest(envelope)

    def _decode_plan_row(self, row):
        body = self._check_body_envelope(row, "plan")
        if body.get("plan_digest") is not None:
            require(body["plan_digest"] == row["plan_digest"],
                    "stored plan plan_digest column mismatch")
        body_plan_id = body.get("plan_id") if body.get("plan_id") is not None else body.get("id")
        if body_plan_id is not None:
            require(body_plan_id == row["plan_id"], "stored plan plan_id column mismatch")
        if body.get("revision") is not None:
            require(body["revision"] == row["revision"], "stored plan revision mismatch")
        require(self._plan_record_digest(row) == row["record_digest"],
                "stored plan record_digest mismatch (metadata tampered)")
        return body

    @staticmethod
    def _preflight_record_digest(row):
        envelope = {
            "kind": "preflight_record", "project_id": row["project_id"],
            "preflight_digest": row["preflight_digest"], "plan_digest": row["plan_digest"],
            "plan_id": row["plan_id"], "state": row["state"],
            "blockers_json": row["blockers_json"],
            "verifier_evidence_json": row["verifier_evidence_json"],
            "body_json": row["body_json"], "storage_digest": row["storage_digest"],
            "request_key": row["request_key"], "created_at": row["created_at"],
        }
        return digest(envelope)

    def _decode_preflight_row(self, row):
        body = self._check_body_envelope(row, "preflight")
        if body.get("preflight_digest") is not None:
            require(body["preflight_digest"] == row["preflight_digest"],
                    "stored preflight preflight_digest column mismatch")
        if body.get("plan_digest") is not None:
            require(body["plan_digest"] == row["plan_digest"],
                    "stored preflight plan_digest column mismatch")
        if body.get("plan_id") is not None:
            require(body["plan_id"] == row["plan_id"], "stored preflight plan_id mismatch")
        if body.get("state") is not None:
            require(body["state"] == row["state"], "stored preflight state column mismatch")
        blockers = self._json_load(row["blockers_json"], "preflight blockers")
        require(type(blockers) is list and all(isinstance(x, str) for x in blockers),
                "stored preflight blockers malformed")
        evidence = self._json_load(row["verifier_evidence_json"], "preflight verifier_evidence")
        require(type(evidence) is dict, "stored preflight verifier_evidence must be an object")
        require(canonical(blockers).decode("utf-8") == row["blockers_json"],
                "stored preflight blockers_json is not canonical")
        require(canonical(evidence).decode("utf-8") == row["verifier_evidence_json"],
                "stored preflight verifier_evidence_json is not canonical")
        if "blockers" in body:
            require(isinstance(body["blockers"], list)
                    and canonical(body["blockers"]) == canonical(blockers),
                    "stored preflight blockers column mismatch")
        if row["state"] == "READY":
            require(not blockers, "stored READY preflight has non-empty blockers")
        require(self._preflight_record_digest(row) == row["record_digest"],
                "stored preflight record_digest mismatch (metadata tampered)")
        meta = {
            "project_id": row["project_id"], "preflight_digest": row["preflight_digest"],
            "plan_digest": row["plan_digest"], "plan_id": row["plan_id"],
            "state": row["state"], "blockers": list(blockers),
            "verifier_evidence": dict(evidence), "storage_digest": row["storage_digest"],
            "created_at": row["created_at"],
        }
        return body, meta

    @staticmethod
    def _confirmation_receipt(row):
        return {
            "schema": "xmodel.r6.stored-plan-confirmation.v1",
            "confirmation_id": row["confirmation_id"], "project_id": row["project_id"],
            "plan_id": row["plan_id"], "plan_digest": row["plan_digest"],
            "preflight_digest": row["preflight_digest"], "actor": row["actor"],
            "issued_at": row["issued_at"], "expires_at": row["expires_at"],
            "confirmed": True, "revoked": False,
            "runnable": False, "training_authorized": False, "autostart": False,
        }

    def _decode_confirmation_row(self, row):
        receipt = self._confirmation_receipt(row)
        raw = canonical(receipt).decode("utf-8")
        require(raw == row["body_json"], "stored confirmation body JSON mismatch (tampered)")
        require(digest(receipt) == row["storage_digest"],
                "stored confirmation storage_digest mismatch (tampered)")
        envelope = {"kind": "confirmation_record", "receipt": receipt,
                    "request_key": row["request_key"]}
        require(digest(envelope) == row["record_digest"],
                "stored confirmation record_digest mismatch (metadata tampered)")
        require(isinstance(row["actor"], str) and bool(row["actor"].strip()),
                "stored confirmation actor invalid")
        require(math.isfinite(row["issued_at"]) and math.isfinite(row["expires_at"])
                and row["expires_at"] > row["issued_at"],
                "stored confirmation validity window invalid")
        return receipt

    @staticmethod
    def _revocation_receipt(row):
        return {
            "schema": "xmodel.r6.confirmation-revocation.v1",
            "revocation_id": row["revocation_id"], "project_id": row["project_id"],
            "confirmation_id": row["confirmation_id"], "revoked_at": row["revoked_at"],
            "actor": row["actor"], "reason": row["reason"], "revoked": True,
        }

    def _decode_revocation_row(self, row):
        receipt = self._revocation_receipt(row)
        raw = canonical(receipt).decode("utf-8")
        require(raw == row["body_json"], "stored revocation body JSON mismatch (tampered)")
        require(digest(receipt) == row["storage_digest"],
                "stored revocation storage_digest mismatch (tampered)")
        envelope = {"kind": "revocation_record", "receipt": receipt,
                    "request_key": row["request_key"]}
        require(digest(envelope) == row["record_digest"],
                "stored revocation record_digest mismatch (metadata tampered)")
        return receipt

    # ------------------------------------------------------------------
    # Plans
    # ------------------------------------------------------------------

    def save_plan(self, project_id, plan, *, plan_digest=None, expected_digest=_UNSET,
                  expected_plan_digest=None, request_key=None):
        """Persist a server-compiled full plan body; return its stored dict body.

        Idempotent on exact ``(project_id, plan_digest)`` + identical full body (or
        identical ``request_key``).  Same identity/request_key with a different
        full body raises ``StateConflict`` and inserts nothing.

        ``expected_plan_digest`` (if non-None) is a digest guard.  ``expected_digest``
        (default omitted = unchecked) additionally supports optimistic head CAS:
        it may equal the new ``plan_digest`` itself, or the current latest stored
        plan_digest for ``(project_id, plan_id)`` (``None`` expects no prior head).
        """
        project_id = _identifier(project_id, "project_id")
        request_key = _request_key(request_key)
        body, body_json = _body_dict(plan, "plan")
        if body.get("project_id") is not None:
            require(body["project_id"] == project_id, "cross-project plan save")
        if plan_digest is None:
            plan_digest = _attr_or_key(plan, body, "plan_digest", "digest")
        plan_digest = _identifier(plan_digest, "plan_digest")
        if body.get("plan_digest") is not None:
            require(body["plan_digest"] == plan_digest,
                    "explicit plan_digest differs from body plan_digest")
        if expected_plan_digest is not None:
            _identifier(expected_plan_digest, "expected_plan_digest")
            if expected_plan_digest != plan_digest:
                raise StateConflict("expected_plan_digest does not match plan_digest")

        plan_id = body.get("plan_id") if body.get("plan_id") is not None else body.get("id")
        if plan_id is not None:
            plan_id = _identifier(plan_id, "plan_id")
        revision = body.get("revision")
        if revision is not None:
            require(type(revision) is int and revision >= 1, "invalid plan revision")
        storage_digest = digest(body)
        now = self._now()

        with self._db(write=True) as db:
            if request_key is not None:
                prior_req = db.execute(
                    "SELECT * FROM plan_records WHERE project_id=? AND request_key=?",
                    (project_id, request_key)).fetchone()
                if prior_req is not None:
                    prior_body = self._decode_plan_row(prior_req)
                    if prior_body != body or prior_req["plan_digest"] != plan_digest:
                        raise StateConflict("plan request_key bound to a different body")
                    self._check_plan_head_cas(db, project_id, plan_id, plan_digest,
                                              expected_digest, replay=True)
                    return prior_body

            target = db.execute(
                "SELECT * FROM plan_records WHERE project_id=? AND plan_digest=?",
                (project_id, plan_digest)).fetchone()
            if target is not None:
                prior_body = self._decode_plan_row(target)
                if target["body_json"] != body_json or prior_body != body:
                    raise StateConflict("plan_digest already stored with a different plan body")
                self._check_plan_head_cas(db, project_id, plan_id, plan_digest,
                                          expected_digest, replay=True)
                return prior_body

            if plan_id is not None and revision is not None:
                dup_rev = db.execute(
                    "SELECT plan_digest FROM plan_records WHERE project_id=? AND plan_id=? AND revision=?",
                    (project_id, plan_id, revision)).fetchone()
                if dup_rev is not None and dup_rev["plan_digest"] != plan_digest:
                    raise StateConflict(
                        "plan_id+revision already bound to a different plan_digest")
            self._check_plan_head_cas(db, project_id, plan_id, plan_digest,
                                      expected_digest, replay=False)
            record_digest = digest({
                "kind": "plan_record", "project_id": project_id,
                "plan_digest": plan_digest, "plan_id": plan_id, "revision": revision,
                "body_json": body_json, "storage_digest": storage_digest,
                "request_key": request_key, "created_at": now,
            })
            try:
                db.execute(
                    "INSERT INTO plan_records(project_id,plan_digest,plan_id,revision,body_json,"
                    "storage_digest,record_digest,request_key,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (project_id, plan_digest, plan_id, revision, body_json, storage_digest,
                     record_digest, request_key, now))
            except sqlite3.IntegrityError as exc:
                raise StateConflict("plan identity uniqueness constraint conflict") from exc
            return loads(body_json)

    @staticmethod
    def _check_plan_head_cas(db, project_id, plan_id, plan_digest, expected_digest, *, replay):
        if expected_digest is _UNSET:
            return
        if expected_digest is not None:
            _identifier(expected_digest, "expected_digest")
        if expected_digest in (None, plan_digest) and replay:
            return
        if expected_digest == plan_digest and not replay:
            return
        if plan_id is None:
            # Target row was already checked absent by caller; explicit None means
            # "expect no current head" and is satisfied for an insert here.
            return
        row = db.execute(
            "SELECT plan_digest FROM plan_records WHERE project_id=? AND plan_id=? "
            "ORDER BY rowid DESC LIMIT 1", (project_id, plan_id)).fetchone()
        current_head = row["plan_digest"] if row is not None else None
        if current_head != expected_digest:
            raise StateConflict(
                f"plan expected_digest CAS conflict: expected {expected_digest!r}, current {current_head!r}")

    def get_plan(self, project_id, plan_digest, *, expected_digest=None):
        """Return the stored full plan body; raise KeyError on cross-project/missing."""
        project_id = _identifier(project_id, "project_id")
        plan_digest = _identifier(plan_digest, "plan_digest")
        with self._read_tx() as db:
            row = self._one(db, "SELECT * FROM plan_records WHERE project_id=? AND plan_digest=?",
                            (project_id, plan_digest), "plan record not found")
            body = self._decode_plan_row(row)
        if expected_digest is not None and expected_digest != row["plan_digest"]:
            raise StateConflict("expected plan digest mismatch")
        return body

    load_plan = get_plan

    def get_plan_record(self, project_id, plan_digest):
        """Return metadata envelope plus ``body`` and ``storage_digest``."""
        project_id = _identifier(project_id, "project_id")
        plan_digest = _identifier(plan_digest, "plan_digest")
        with self._read_tx() as db:
            row = self._one(db, "SELECT * FROM plan_records WHERE project_id=? AND plan_digest=?",
                            (project_id, plan_digest), "plan record not found")
            body = self._decode_plan_row(row)
        return {
            "project_id": row["project_id"], "plan_digest": row["plan_digest"],
            "plan_id": row["plan_id"], "revision": row["revision"], "body": body,
            "storage_digest": row["storage_digest"], "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Preflights
    # ------------------------------------------------------------------

    def save_preflight(self, project_id, preflight, *, preflight_digest=None, plan_digest=None,
                       state=None, blockers=None, verifier_evidence=None, expected_digest=_UNSET,
                       expected_plan_digest=None, expected_preflight_digest=None, request_key=None):
        """Persist a server preflight body and authoritative state/blockers/evidence.

        ``state``/``blockers`` default to the body fields when omitted, but if both
        explicit server values and body fields exist they must agree.  ``state``
        ``READY`` requires empty blockers.  Exact replay is idempotent; same
        ``preflight_digest`` or ``request_key`` with any different body, state,
        blockers, plan binding, or verifier evidence raises ``StateConflict``.
        ``expected_digest`` (default omitted) is an optional head-CAS check against
        the latest preflight stored for ``(project_id, plan_digest)``.
        """
        project_id = _identifier(project_id, "project_id")
        request_key = _request_key(request_key)
        body, body_json = _body_dict(preflight, "preflight")
        if body.get("project_id") is not None:
            require(body["project_id"] == project_id, "cross-project preflight save")

        body_pf_digest = body.get("preflight_digest")
        if preflight_digest is None:
            preflight_digest = _attr_or_key(preflight, body, "preflight_digest", "digest")
        preflight_digest = _identifier(preflight_digest, "preflight_digest")
        if body_pf_digest is not None:
            require(body_pf_digest == preflight_digest,
                    "explicit preflight_digest differs from body preflight_digest")

        resolved_plan = plan_digest if plan_digest is not None else body.get("plan_digest")
        plan_digest = _identifier(resolved_plan, "plan_digest")
        if body.get("plan_digest") is not None:
            require(body["plan_digest"] == plan_digest,
                    "preflight plan_digest differs from explicit plan_digest")

        resolved_state = state if state is not None else body.get("state")
        state = _identifier(resolved_state, "state")
        if "state" in body:
            require(body["state"] == state, "explicit server state differs from preflight body state")

        if blockers is None:
            if "blockers" in body:
                blockers = body["blockers"]
            else:
                blockers = ()
        require(isinstance(blockers, (list, tuple))
                and all(isinstance(x, str) for x in blockers),
                "blockers must be a sequence of strings")
        blocker_list = list(blockers)
        if "blockers" in body:
            require(isinstance(body["blockers"], list)
                    and canonical(body["blockers"]) == canonical(blocker_list),
                    "explicit server blockers differ from preflight body blockers")
        if state == "READY":
            require(not blocker_list, "READY preflight must have empty blockers")

        if verifier_evidence is None:
            verifier_evidence = {}
        require(isinstance(verifier_evidence, dict), "verifier_evidence must be a dict")
        try:
            evidence_json = canonical(verifier_evidence).decode("utf-8")
        except Exception as exc:
            raise ContractError(f"verifier_evidence is not canonical JSON: {exc}") from None
        blockers_json = canonical(blocker_list).decode("utf-8")

        if expected_plan_digest is not None:
            _identifier(expected_plan_digest, "expected_plan_digest")
            if expected_plan_digest != plan_digest:
                raise StateConflict("expected_plan_digest does not match preflight plan_digest")
        if expected_preflight_digest is not None:
            _identifier(expected_preflight_digest, "expected_preflight_digest")
            if expected_preflight_digest != preflight_digest:
                raise StateConflict("expected_preflight_digest does not match preflight_digest")

        plan_id = body.get("plan_id")
        if plan_id is not None:
            plan_id = _identifier(plan_id, "plan_id")
        storage_digest = digest(body)
        now = self._now()

        with self._db(write=True) as db:
            if request_key is not None:
                prior_req = db.execute(
                    "SELECT * FROM preflight_records WHERE project_id=? AND request_key=?",
                    (project_id, request_key)).fetchone()
                if prior_req is not None:
                    self._assert_same_preflight(prior_req, body, plan_digest, state,
                                                blockers_json, evidence_json)
                    return self._decode_preflight_row(prior_req)[0]

            target = db.execute(
                "SELECT * FROM preflight_records WHERE project_id=? AND preflight_digest=?",
                (project_id, preflight_digest)).fetchone()
            if target is not None:
                self._assert_same_preflight(target, body, plan_digest, state,
                                            blockers_json, evidence_json)
                return self._decode_preflight_row(target)[0]

            self._check_preflight_head_cas(db, project_id, plan_digest, preflight_digest,
                                           expected_digest)
            record_digest = digest({
                "kind": "preflight_record", "project_id": project_id,
                "preflight_digest": preflight_digest, "plan_digest": plan_digest,
                "plan_id": plan_id, "state": state, "blockers_json": blockers_json,
                "verifier_evidence_json": evidence_json, "body_json": body_json,
                "storage_digest": storage_digest, "request_key": request_key,
                "created_at": now,
            })
            db.execute(
                "INSERT INTO preflight_records(project_id,preflight_digest,plan_digest,plan_id,"
                "state,blockers_json,verifier_evidence_json,body_json,storage_digest,record_digest,"
                "request_key,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (project_id, preflight_digest, plan_digest, plan_id, state, blockers_json,
                 evidence_json, body_json, storage_digest, record_digest, request_key, now))
            return loads(body_json)

    @staticmethod
    def _assert_same_preflight(row, body, plan_digest, state, blockers_json, evidence_json):
        if (row["plan_digest"] != plan_digest or row["state"] != state
                or row["blockers_json"] != blockers_json
                or row["verifier_evidence_json"] != evidence_json
                or row["body_json"] != canonical(body).decode("utf-8")):
            raise StateConflict(
                "preflight identity already stored with different body/state/blockers/evidence")

    @staticmethod
    def _check_preflight_head_cas(db, project_id, plan_digest, preflight_digest, expected_digest):
        if expected_digest is _UNSET or expected_digest == preflight_digest:
            return
        if expected_digest is not None:
            _identifier(expected_digest, "expected_digest")
        row = db.execute(
            "SELECT preflight_digest FROM preflight_records WHERE project_id=? AND plan_digest=? "
            "ORDER BY rowid DESC LIMIT 1", (project_id, plan_digest)).fetchone()
        current_head = row["preflight_digest"] if row is not None else None
        if current_head != expected_digest:
            raise StateConflict(
                f"preflight expected_digest CAS conflict: expected {expected_digest!r}, current {current_head!r}")

    def get_preflight(self, project_id, preflight_digest, *, expected_plan_digest=None):
        """Return stored full preflight body; raise KeyError on cross-project/missing."""
        body, _ = self._get_preflight_with_meta(
            project_id, preflight_digest, expected_plan_digest=expected_plan_digest)
        return body

    load_preflight = get_preflight

    def get_preflight_record(self, project_id, preflight_digest, *, expected_plan_digest=None):
        """Return ``body`` plus authoritative ``state``, ``blockers``, ``verifier_evidence``."""
        body, meta = self._get_preflight_with_meta(
            project_id, preflight_digest, expected_plan_digest=expected_plan_digest)
        return {**meta, "body": body}

    def _get_preflight_with_meta(self, project_id, preflight_digest, *, expected_plan_digest=None):
        project_id = _identifier(project_id, "project_id")
        preflight_digest = _identifier(preflight_digest, "preflight_digest")
        with self._read_tx() as db:
            row = self._one(
                db, "SELECT * FROM preflight_records WHERE project_id=? AND preflight_digest=?",
                (project_id, preflight_digest), "preflight record not found")
            body, meta = self._decode_preflight_row(row)
        if expected_plan_digest is not None and meta["plan_digest"] != expected_plan_digest:
            raise StateConflict("expected_plan_digest does not match stored preflight")
        return body, meta

    # ------------------------------------------------------------------
    # Confirmations (server-only issuance, append-only revocation events)
    # ------------------------------------------------------------------

    def issue_confirmation(self, project_id, plan_digest, preflight_digest, *, actor,
                           ttl_seconds=None, expires_at=None, expected_plan_digest=None,
                           expected_preflight_digest=None, request_key=None, now=None):
        """Issue a server confirmation receipt bound to exact plan+preflight digests.

        ``actor`` is mandatory keyword-only trusted caller context.  There is
        intentionally no ``confirmed`` parameter: confirmation is the server's
        decision after checking stored READY/blocker-free preflight and matching
        plan, never a client flag.  ``expected_plan_digest`` /
        ``expected_preflight_digest`` act as CAS guards on the referenced records.
        """
        project_id = _identifier(project_id, "project_id")
        plan_digest = _identifier(plan_digest, "plan_digest")
        preflight_digest = _identifier(preflight_digest, "preflight_digest")
        actor = _actor(actor)
        request_key = _request_key(request_key)
        if expected_plan_digest is not None:
            _identifier(expected_plan_digest, "expected_plan_digest")
            if expected_plan_digest != plan_digest:
                raise StateConflict("expected_plan_digest mismatch at confirmation")
        if expected_preflight_digest is not None:
            _identifier(expected_preflight_digest, "expected_preflight_digest")
            if expected_preflight_digest != preflight_digest:
                raise StateConflict("expected_preflight_digest mismatch at confirmation")

        issued_at = self._now(now)
        ttl = self.confirmation_ttl if ttl_seconds is None else _finite_number(
            ttl_seconds, "ttl_seconds")
        require(ttl > 0, "ttl_seconds must be positive")
        absolute_expiry = expires_at is not None
        if absolute_expiry:
            expires_at = _finite_number(expires_at, "expires_at")
            require(expires_at > issued_at, "expires_at must be after issued_at")
            if ttl_seconds is not None:
                require(math.isclose(expires_at - issued_at, ttl, rel_tol=0.0, abs_tol=1e-9),
                        "expires_at conflicts with ttl_seconds")
        else:
            expires_at = issued_at + ttl

        with self._db(write=True) as db:
            plan_row, _, pf_meta = self._load_bound_plan_preflight(
                db, project_id, plan_digest, preflight_digest)
            if pf_meta["state"] != "READY" or pf_meta["blockers"]:
                raise StateConflict("cannot confirm non-READY or blocked preflight")

            if request_key is not None:
                prior_req = db.execute(
                    "SELECT * FROM confirmations WHERE project_id=? AND request_key=?",
                    (project_id, request_key)).fetchone()
                if prior_req is not None:
                    receipt = self._decode_confirmation_row(prior_req)
                    same_expiry = (
                        math.isclose(receipt["expires_at"], expires_at, rel_tol=0.0, abs_tol=1e-9)
                        if absolute_expiry else
                        math.isclose(receipt["expires_at"] - receipt["issued_at"], ttl,
                                     rel_tol=0.0, abs_tol=1e-9)
                    )
                    if (receipt["plan_digest"] != plan_digest
                            or receipt["preflight_digest"] != preflight_digest
                            or receipt["actor"] != actor or not same_expiry):
                        raise StateConflict("confirmation request_key bound to different inputs")
                    return receipt

            confirmation_id = uuid.uuid4().hex
            plan_id = pf_meta["plan_id"] if pf_meta["plan_id"] is not None else plan_row["plan_id"]
            receipt = {
                "schema": "xmodel.r6.stored-plan-confirmation.v1",
                "confirmation_id": confirmation_id, "project_id": project_id,
                "plan_id": plan_id, "plan_digest": plan_digest,
                "preflight_digest": preflight_digest, "actor": actor,
                "issued_at": issued_at, "expires_at": expires_at,
                "confirmed": True, "revoked": False,
                "runnable": False, "training_authorized": False, "autostart": False,
            }
            body_json = canonical(receipt).decode("utf-8")
            storage_digest = digest(receipt)
            record_digest = digest({"kind": "confirmation_record", "receipt": receipt,
                                    "request_key": request_key})
            db.execute(
                "INSERT INTO confirmations(project_id,confirmation_id,plan_id,plan_digest,"
                "preflight_digest,actor,issued_at,expires_at,body_json,storage_digest,"
                "record_digest,request_key) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (project_id, confirmation_id, plan_id, plan_digest, preflight_digest, actor,
                 issued_at, expires_at, body_json, storage_digest, record_digest, request_key))
            return dict(receipt)

    def confirm(self, project_id, plan_digest, preflight_digest, *, actor,
                ttl_seconds=None, expires_at=None, expected_plan_digest=None,
                expected_preflight_digest=None, request_key=None, now=None):
        """Alias of :meth:`issue_confirmation` with identical trusted signature."""
        return self.issue_confirmation(
            project_id, plan_digest, preflight_digest, actor=actor, ttl_seconds=ttl_seconds,
            expires_at=expires_at, expected_plan_digest=expected_plan_digest,
            expected_preflight_digest=expected_preflight_digest, request_key=request_key, now=now)

    issue_plan_confirmation = issue_confirmation

    @staticmethod
    def plan_confirmation_fields(receipt):
        """Project a store receipt onto the six classic PlanConfirmation fields."""
        require(isinstance(receipt, dict), "confirmation receipt dict required")
        return {
            "project_id": receipt["project_id"], "plan_id": receipt["plan_id"],
            "plan_digest": receipt["plan_digest"],
            "preflight_digest": receipt["preflight_digest"],
            "confirmed": receipt["confirmed"], "actor": receipt["actor"],
        }

    def _load_bound_plan_preflight(self, db, project_id, plan_digest, preflight_digest):
        plan_row = self._one(
            db, "SELECT * FROM plan_records WHERE project_id=? AND plan_digest=?",
            (project_id, plan_digest), "plan record not found for confirmation")
        pf_row = self._one(
            db, "SELECT * FROM preflight_records WHERE project_id=? AND preflight_digest=?",
            (project_id, preflight_digest), "preflight record not found for confirmation")
        self._decode_plan_row(plan_row)
        _, pf_meta = self._decode_preflight_row(pf_row)
        if pf_meta["plan_digest"] != plan_digest:
            raise StateConflict("preflight is not bound to the referenced plan_digest")
        return plan_row, pf_row, pf_meta

    def get_confirmation(self, project_id, confirmation_id=None, *, plan_digest=None,
                         preflight_digest=None, actor=None, expected_plan_digest=None,
                         expected_preflight_digest=None, now=None):
        """Read a currently valid confirmation via same-project plan/preflight joins.

        Only unexpired (``issued_at <= now < expires_at``), unrevoked confirmations
        whose joined plan and preflight exist, pass storage integrity checks, and
        reference a READY/blocker-free preflight for the exact plan are returned.
        Raises ``KeyError`` on missing/cross-project/expired/revoked/mismatch, and
        ``ContractError`` if any underlying stored body/row was tampered with.
        Use :meth:`find_confirmation` for a ``None``-returning variant.
        """
        row = self._query_valid_confirmation(
            project_id, confirmation_id, plan_digest=plan_digest,
            preflight_digest=preflight_digest, actor=actor,
            expected_plan_digest=expected_plan_digest,
            expected_preflight_digest=expected_preflight_digest, now=now)
        return row

    require_confirmation = get_confirmation

    def find_confirmation(self, project_id, confirmation_id=None, *, plan_digest=None,
                          preflight_digest=None, actor=None, expected_plan_digest=None,
                          expected_preflight_digest=None, now=None):
        """Like :meth:`get_confirmation`, but returns ``None`` instead of ``KeyError``."""
        try:
            return self.get_confirmation(
                project_id, confirmation_id, plan_digest=plan_digest,
                preflight_digest=preflight_digest, actor=actor,
                expected_plan_digest=expected_plan_digest,
                expected_preflight_digest=expected_preflight_digest, now=now)
        except KeyError:
            return None

    def _query_valid_confirmation(self, project_id, confirmation_id, *, plan_digest,
                                  preflight_digest, actor, expected_plan_digest,
                                  expected_preflight_digest, now):
        project_id = _identifier(project_id, "project_id")
        if confirmation_id is not None:
            confirmation_id = _identifier(confirmation_id, "confirmation_id")
        for name, value in (("plan_digest", plan_digest),
                            ("preflight_digest", preflight_digest),
                            ("expected_plan_digest", expected_plan_digest),
                            ("expected_preflight_digest", expected_preflight_digest)):
            if value is not None:
                _identifier(value, name)
        if expected_plan_digest is not None:
            if plan_digest is not None and plan_digest != expected_plan_digest:
                raise StateConflict("expected_plan_digest does not match requested plan_digest")
            plan_digest = expected_plan_digest
        if expected_preflight_digest is not None:
            if preflight_digest is not None and preflight_digest != expected_preflight_digest:
                raise StateConflict("expected_preflight_digest mismatch")
            preflight_digest = expected_preflight_digest
        if actor is not None:
            _actor(actor)
        require(confirmation_id is not None or plan_digest is not None
                or preflight_digest is not None, "a confirmation selector is required")
        current_now = self._now(now)

        sql = (
            "SELECT c.* FROM confirmations c "
            "JOIN plan_records p ON p.project_id=c.project_id AND p.plan_digest=c.plan_digest "
            "JOIN preflight_records pf ON pf.project_id=c.project_id "
            " AND pf.preflight_digest=c.preflight_digest AND pf.plan_digest=c.plan_digest "
            "LEFT JOIN confirmation_revocations r ON r.project_id=c.project_id "
            " AND r.confirmation_id=c.confirmation_id "
            "WHERE c.project_id=? AND r.confirmation_id IS NULL "
            " AND c.issued_at<=? AND c.expires_at>? "
            " AND pf.state='READY' AND pf.blockers_json='[]'"
        )
        args = [project_id, current_now, current_now]
        if confirmation_id is not None:
            sql += " AND c.confirmation_id=?"
            args.append(confirmation_id)
        if plan_digest is not None:
            sql += " AND c.plan_digest=?"
            args.append(plan_digest)
        if preflight_digest is not None:
            sql += " AND c.preflight_digest=?"
            args.append(preflight_digest)
        if actor is not None:
            sql += " AND c.actor=?"
            args.append(actor)
        sql += " ORDER BY c.issued_at DESC, c.rowid DESC LIMIT 1"

        with self._read_tx() as db:
            row = db.execute(sql, tuple(args)).fetchone()
            if row is None:
                raise KeyError("confirmation not found, expired, revoked, or not bound")
            receipt = self._decode_confirmation_row(row)
            self._load_bound_plan_preflight(
                db, project_id, row["plan_digest"], row["preflight_digest"])
            return receipt

    def revoke_confirmation(self, project_id, confirmation_id, *, actor="SERVICE",
                            reason="", request_key=None, now=None):
        """Append an immutable revocation event; never update ``confirmations``."""
        project_id = _identifier(project_id, "project_id")
        confirmation_id = _identifier(confirmation_id, "confirmation_id")
        actor = _actor(actor)
        require(isinstance(reason, str) and len(reason) <= 1024, "invalid revocation reason")
        request_key = _request_key(request_key)
        revoked_at = self._now(now)

        with self._db(write=True) as db:
            conf_row = self._one(
                db, "SELECT * FROM confirmations WHERE project_id=? AND confirmation_id=?",
                (project_id, confirmation_id), "confirmation not found")
            self._decode_confirmation_row(conf_row)

            prior = db.execute(
                "SELECT * FROM confirmation_revocations WHERE project_id=? AND confirmation_id=?",
                (project_id, confirmation_id)).fetchone()
            if prior is not None:
                receipt = self._decode_revocation_row(prior)
                if (receipt["actor"] != actor or receipt["reason"] != reason
                        or prior["request_key"] != request_key):
                    raise StateConflict("confirmation already revoked with different event body")
                return receipt

            if request_key is not None:
                prior_key = db.execute(
                    "SELECT * FROM confirmation_revocations WHERE project_id=? AND request_key=?",
                    (project_id, request_key)).fetchone()
                if prior_key is not None:
                    raise StateConflict("revocation request_key already bound")

            revocation_id = uuid.uuid4().hex
            receipt = {
                "schema": "xmodel.r6.confirmation-revocation.v1",
                "revocation_id": revocation_id, "project_id": project_id,
                "confirmation_id": confirmation_id, "revoked_at": revoked_at,
                "actor": actor, "reason": reason, "revoked": True,
            }
            body_json = canonical(receipt).decode("utf-8")
            storage_digest = digest(receipt)
            record_digest = digest({"kind": "revocation_record", "receipt": receipt,
                                    "request_key": request_key})
            db.execute(
                "INSERT INTO confirmation_revocations(project_id,revocation_id,confirmation_id,"
                "revoked_at,actor,reason,body_json,storage_digest,record_digest,request_key) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (project_id, revocation_id, confirmation_id, revoked_at, actor, reason,
                 body_json, storage_digest, record_digest, request_key))
            return receipt

    def list_confirmations(self, project_id, *, plan_digest=None, preflight_digest=None,
                           include_invalid=False, now=None):
        """List integrity-verified confirmations (valid-only by default, for audit/tests)."""
        project_id = _identifier(project_id, "project_id")
        current_now = self._now(now)
        sql = ("SELECT c.* FROM confirmations c WHERE c.project_id=?")
        args = [project_id]
        if plan_digest is not None:
            sql += " AND c.plan_digest=?"
            args.append(plan_digest)
        if preflight_digest is not None:
            sql += " AND c.preflight_digest=?"
            args.append(preflight_digest)
        sql += " ORDER BY c.issued_at, c.rowid"
        out = []
        with self._read_tx() as db:
            rows = db.execute(sql, tuple(args)).fetchall()
            for row in rows:
                receipt = self._decode_confirmation_row(row)
                rev = db.execute(
                    "SELECT * FROM confirmation_revocations WHERE project_id=? AND confirmation_id=?",
                    (project_id, row["confirmation_id"])).fetchone()
                revoked = rev is not None
                if revoked:
                    self._decode_revocation_row(rev)
                expired = not (row["issued_at"] <= current_now < row["expires_at"])
                try:
                    _, _, pf_meta = self._load_bound_plan_preflight(
                        db, project_id, row["plan_digest"], row["preflight_digest"])
                    bound_ready = pf_meta["state"] == "READY" and not pf_meta["blockers"]
                except (KeyError, StateConflict):
                    bound_ready = False
                valid = not revoked and not expired and bound_ready
                if include_invalid or valid:
                    item = dict(receipt)
                    item["revoked"] = revoked
                    item["confirmed"] = valid
                    item["valid"] = valid
                    out.append(item)
        return out
