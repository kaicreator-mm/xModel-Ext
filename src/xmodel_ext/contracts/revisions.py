"""Project-scoped append-only template, method and preset revision store."""
from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3

from .legacy import canonical, digest, loads, require
from .template_graph import TemplateRevision
from .methods import MethodRevision, Preset
from ..workflow.state import StateConflict


_DDL = """
CREATE TABLE IF NOT EXISTS template_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,digest TEXT NOT NULL,
 body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,id,digest)
);
CREATE TABLE IF NOT EXISTS template_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,id,revision) REFERENCES template_revisions(project_id,id,revision)
);
CREATE TABLE IF NOT EXISTS method_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,digest TEXT NOT NULL,
 body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,id,digest)
);
CREATE TABLE IF NOT EXISTS method_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,id,revision) REFERENCES method_revisions(project_id,id,revision)
);
CREATE TABLE IF NOT EXISTS preset_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,digest TEXT NOT NULL,
 body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,id,digest)
);
CREATE TABLE IF NOT EXISTS preset_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,id,revision) REFERENCES preset_revisions(project_id,id,revision)
);
CREATE TRIGGER IF NOT EXISTS template_revisions_no_update BEFORE UPDATE ON template_revisions
BEGIN SELECT RAISE(ABORT,'template revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS template_revisions_no_delete BEFORE DELETE ON template_revisions
BEGIN SELECT RAISE(ABORT,'template revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS method_revisions_no_update BEFORE UPDATE ON method_revisions
BEGIN SELECT RAISE(ABORT,'method revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS method_revisions_no_delete BEFORE DELETE ON method_revisions
BEGIN SELECT RAISE(ABORT,'method revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS preset_revisions_no_update BEFORE UPDATE ON preset_revisions
BEGIN SELECT RAISE(ABORT,'preset revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS preset_revisions_no_delete BEFORE DELETE ON preset_revisions
BEGIN SELECT RAISE(ABORT,'preset revisions are immutable'); END;
"""

_KINDS = {
    "template": ("template_revisions", "template_current", TemplateRevision, "template_id"),
    "method": ("method_revisions", "method_current", MethodRevision, "method_id"),
    "preset": ("preset_revisions", "preset_current", Preset, "preset_id"),
}


def _cursor(created_at, ident):
    # Independent review (R4 05B P3-3) follow-up: the opaque cursor is the base64 of the
    # canonical JSON BYTES. Decoding to str first made every second page raise TypeError.
    return urlsafe_b64encode(canonical([created_at, ident])).decode()


def _decode_cursor(value):
    try:
        pad = "=" * (-len(value) % 4)
        parsed = loads(urlsafe_b64decode((value + pad).encode("ascii")).decode())
    except Exception as exc:
        raise ValueError("invalid revision cursor") from exc
    require(type(parsed) is list and len(parsed) == 2 and all(isinstance(x, str) for x in parsed),
            "invalid revision cursor")
    return parsed


class RevisionStore:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db(write=True) as db:
            db.executescript(_DDL)

    @contextmanager
    def _db(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write: db.execute("BEGIN IMMEDIATE")
            yield db
            if write: db.commit()
        except BaseException:
            if write: db.rollback()
            raise
        finally:
            db.close()

    def save(self, kind, project_id, value, *, expected_revision=None):
        revisions, current, record_type, id_field = _KINDS[kind]
        obj = record_type.from_dict(value)
        require(obj.project_id == project_id, "cross-project revision save")
        revision = obj.revision
        require(type(expected_revision) is int or expected_revision is None, "invalid expected_revision")
        now = datetime.now(timezone.utc).isoformat()
        with self._db(write=True) as db:
            row = db.execute(f"SELECT revision FROM {current} WHERE project_id=? AND id=?",
                             (project_id, getattr(obj, id_field))).fetchone()
            current_revision = row["revision"] if row is not None else 0
            if current_revision == 0:
                require(expected_revision in (None, 0), "expected_revision must be zero for new object")
            elif expected_revision != current_revision:
                raise StateConflict("revision conflict")
            if current_revision:
                prior = db.execute(f"SELECT digest FROM {revisions} WHERE project_id=? AND id=? AND revision=?",
                                   (project_id, getattr(obj, id_field), current_revision)).fetchone()
                if prior is not None and prior["digest"] == obj.digest and revision == current_revision:
                    return obj
            require(revision == current_revision + 1, "revision must advance exactly once")
            body = obj.to_dict()
            raw = canonical(body).decode()
            db.execute(f"INSERT INTO {revisions} VALUES(?,?,?,?,?,?)",
                       (project_id, getattr(obj, id_field), revision, obj.digest, raw, now))
            if current_revision == 0:
                db.execute(f"INSERT INTO {current} VALUES(?,?,?)", (project_id, getattr(obj, id_field), revision))
            else:
                changed = db.execute(f"UPDATE {current} SET revision=? WHERE project_id=? AND id=? AND revision=?",
                                     (revision, project_id, getattr(obj, id_field), current_revision)).rowcount
                if changed != 1: raise StateConflict("revision conflict")
        return obj

    def get(self, kind, project_id, ident, revision=None):
        revisions, current, record_type, id_field = _KINDS[kind]
        with self._db() as db:
            if revision is None:
                row = self._one(db, f"SELECT revision FROM {current} WHERE project_id=? AND id=?",
                                (project_id, ident))
                revision = row["revision"]
            row = self._one(db, f"SELECT * FROM {revisions} WHERE project_id=? AND id=? AND revision=?",
                            (project_id, ident, revision))
        obj = record_type.from_dict(loads(row["body_json"]))
        require(obj.digest == row["digest"], "stored revision identity mismatch")
        return {**obj.to_dict(), "created_at": row["created_at"]}

    def list(self, kind, project_id, *, cursor=None, limit=50, filter=None):
        revisions, current, record_type, id_field = _KINDS[kind]
        require(type(limit) is int and 1 <= limit <= 200, "invalid list limit")
        position = _decode_cursor(cursor) if cursor is not None else None
        with self._db() as db:
            rows = db.execute(f"SELECT r.*, r.id AS entity_id FROM {revisions} r JOIN {current} c ON c.project_id=r.project_id AND c.id=r.id AND c.revision=r.revision WHERE r.project_id=? ORDER BY r.created_at DESC,r.id DESC",
                              (project_id,)).fetchall()
        items = []
        for row in rows:
            obj = self.get(kind, project_id, row["entity_id"], row["revision"])
            if filter and filter.lower() not in row["entity_id"].lower() and filter.lower() not in str(obj.get("title", "")).lower():
                continue
            if position is not None and not (row["created_at"] < position[0] or
                    (row["created_at"] == position[0] and row["entity_id"] < position[1])):
                continue
            items.append(obj)
        page = items[:limit]
        next_cursor = _cursor(page[-1]["created_at"], page[-1][id_field]) if len(items) > limit and page else None
        return {"items": page, "next": next_cursor}

    @staticmethod
    def _one(db, sql, args):
        row = db.execute(sql, args).fetchone()
        if row is None: raise KeyError("revision not found")
        return row
