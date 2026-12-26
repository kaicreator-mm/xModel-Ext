"""Explicit server-owned extension binding for the bounded native fixture.

This function constructs the fixed handler map; it does not start a run,
authenticate arbitrary application assets or grant execution authority.
"""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import re
import sqlite3
import threading
import uuid
from ..contracts import canonical, digest, loads, require
from ..contracts.studio import RevisionRef
from .state import StateConflict
from ..contracts.extension_sdk import recovery_extension
from .recovery import CAP,VERSION,recovery_handler

def bind_recovery_fixture(extension,namespace,**trusted_inputs):
    require(namespace=="engineering_fixture" and extension==recovery_extension(),
            "only the exact verified native recovery fixture binding is supported")
    require(extension.capability.capability_id==CAP and extension.support.adapter_version==VERSION,
            "native extension identity mismatch")
    return {CAP:recovery_handler(**trusted_inputs)}


class ChatConflict(StateConflict):
    pass


_CHAT_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_CHAT_INTENTS = frozenset({"objective", "data", "method", "template", "diagnostic", "generation", "evaluation"})
_FORBIDDEN_DRAFT_KEYS = frozenset({"execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell"})
_CHAT_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,intent TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id)
);
CREATE TABLE IF NOT EXISTS chat_messages(
 sequence INTEGER PRIMARY KEY AUTOINCREMENT,project_id TEXT NOT NULL,session_id TEXT NOT NULL,
 role TEXT NOT NULL,text TEXT NOT NULL,created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_message_order ON chat_messages(project_id,session_id,sequence);
CREATE TABLE IF NOT EXISTS chat_drafts(
 project_id TEXT NOT NULL,session_id TEXT NOT NULL,revision INTEGER NOT NULL,parent_digest TEXT,
 digest TEXT NOT NULL,intent TEXT NOT NULL,proposal_json TEXT NOT NULL,refs_json TEXT NOT NULL,
 state TEXT NOT NULL,source TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,session_id,revision),UNIQUE(project_id,session_id,digest)
);
CREATE TABLE IF NOT EXISTS chat_current(
 project_id TEXT NOT NULL,session_id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,session_id),
 FOREIGN KEY(project_id,session_id,revision) REFERENCES chat_drafts(project_id,session_id,revision)
);
CREATE TABLE IF NOT EXISTS chat_requests(
 project_id TEXT NOT NULL,session_id TEXT NOT NULL,request_key TEXT NOT NULL,
 payload_digest TEXT NOT NULL,response_json TEXT,
 PRIMARY KEY(project_id,session_id,request_key)
);
CREATE TRIGGER IF NOT EXISTS chat_messages_immutable_update BEFORE UPDATE ON chat_messages
BEGIN SELECT RAISE(ABORT,'chat messages are immutable'); END;
CREATE TRIGGER IF NOT EXISTS chat_messages_immutable_delete BEFORE DELETE ON chat_messages
BEGIN SELECT RAISE(ABORT,'chat messages are immutable'); END;
CREATE TRIGGER IF NOT EXISTS chat_drafts_immutable_update BEFORE UPDATE ON chat_drafts
BEGIN SELECT RAISE(ABORT,'chat drafts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS chat_drafts_immutable_delete BEFORE DELETE ON chat_drafts
BEGIN SELECT RAISE(ABORT,'chat drafts are immutable'); END;
"""


def _chat_time():
    return datetime.now(timezone.utc).isoformat()


def _chat_id(value, field):
    require(isinstance(value, str) and _CHAT_ID.fullmatch(value) is not None, "invalid " + field)


def _chat_project_id(value):
    require(isinstance(value, str) and 0 < len(value.strip()) <= 128 and value == value.strip()
            and "/" not in value and "\\" not in value, "invalid project id")


def _chat_json(value, *, limit=262144):
    raw = canonical(value)
    require(len(raw) <= limit, "chat payload too large")
    return raw.decode()


def _chat_proposal(value):
    require(type(value) is dict, "draft proposal must be an object")
    def walk(item):
        if type(item) is dict:
            require(not _FORBIDDEN_DRAFT_KEYS.intersection(item), "draft contains execution authority")
            for child in item.values(): walk(child)
        elif type(item) is list:
            for child in item: walk(child)
    walk(value)
    return loads(_chat_json(value))


def _chat_refs(value, project_id):
    require(type(value) is list and len(value) <= 32, "chat refs must be a bounded list")
    refs = []
    for raw in value:
        require(type(raw) is dict and set(raw) == {"project_id", "kind", "id", "revision", "digest"},
                "invalid chat reference")
        ref = RevisionRef(**raw)
        require(ref.project_id == project_id, "cross-project chat reference")
        refs.append(loads(_chat_json(raw)))
    return refs


class ChatStore:
    """Durable project-scoped messages and append-only, non-executing draft revisions."""

    def __init__(self, path):
        self.path = path
        self._cancel_events = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db(write=True) as db:
            db.executescript(_CHAT_SCHEMA)

    @contextmanager
    def _db(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        try:
            if write: db.execute("BEGIN IMMEDIATE")
            yield db
            if write: db.commit()
        except BaseException:
            if write: db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _session(db, project_id, session_id, intent, create=False):
        row = db.execute("SELECT intent FROM chat_sessions WHERE project_id=? AND id=?", (project_id, session_id)).fetchone()
        if row is None:
            require(create, "chat session not found")
            db.execute("INSERT INTO chat_sessions VALUES(?,?,?,?)", (project_id, session_id, intent, _chat_time()))
        else:
            require(row["intent"] == intent, "chat session intent mismatch")

    @staticmethod
    def _draft_row(db, project_id, session_id, revision=None):
        if revision is None:
            row = db.execute("SELECT revision FROM chat_current WHERE project_id=? AND session_id=?",
                             (project_id, session_id)).fetchone()
            require(row is not None, "draft not found")
            revision = row["revision"]
        row = db.execute("SELECT * FROM chat_drafts WHERE project_id=? AND session_id=? AND revision=?",
                         (project_id, session_id, revision)).fetchone()
        require(row is not None, "draft revision not found")
        return row

    @staticmethod
    def _draft_dict(row):
        return {"project_id": row["project_id"], "id": row["session_id"], "session_id": row["session_id"],
                "revision": row["revision"], "parent_digest": row["parent_digest"], "digest": row["digest"],
                "intent": row["intent"], "proposal": loads(row["proposal_json"]), "refs": loads(row["refs_json"]),
                "state": row["state"], "source": row["source"], "created_at": row["created_at"]}

    def _new_draft(self, db, project_id, session_id, intent, refs, proposal, state, source):
        current = db.execute("SELECT c.revision,d.digest FROM chat_current c JOIN chat_drafts d ON d.project_id=c.project_id AND d.session_id=c.session_id AND d.revision=c.revision WHERE c.project_id=? AND c.session_id=?",
                             (project_id, session_id)).fetchone()
        revision = 1 if current is None else current["revision"] + 1
        parent = None if current is None else current["digest"]
        body = {"project_id": project_id, "session_id": session_id, "revision": revision, "parent_digest": parent,
                "intent": intent, "proposal": proposal, "refs": refs, "state": state, "source": source}
        draft_digest = digest(body)
        db.execute("INSERT INTO chat_drafts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (project_id, session_id, revision, parent, draft_digest, intent,
                    _chat_json(proposal), _chat_json(refs), state, source, _chat_time()))
        if current is None:
            db.execute("INSERT INTO chat_current VALUES(?,?,?)", (project_id, session_id, revision))
        else:
            changed = db.execute("UPDATE chat_current SET revision=? WHERE project_id=? AND session_id=? AND revision=?",
                                 (revision, project_id, session_id, current["revision"])).rowcount
            if changed != 1: raise StateConflict("draft current revision conflict")
        return self._draft_dict(self._draft_row(db, project_id, session_id, revision))

    def _history(self, db, project_id, session_id):
        return [{"id": str(row["sequence"]), "role": row["role"], "text": row["text"], "created_at": row["created_at"]}
                for row in db.execute("SELECT * FROM chat_messages WHERE project_id=? AND session_id=? ORDER BY sequence",
                                      (project_id, session_id))]

    def _response(self, db, project_id, session_id, warning=None):
        draft = self._draft_dict(self._draft_row(db, project_id, session_id))
        return {"project_id": project_id, "session_id": session_id, "messages": self._history(db, project_id, session_id),
                "draft": draft, "warning": warning, "execution_started": False, "training_authorized": False}

    def post_message(self, project_id, session_id, intent, refs, text, request_key, *, provider=None, source_override=None, request_proposal=None):
        _chat_project_id(project_id); _chat_id(session_id, "session id")
        require(intent in _CHAT_INTENTS, "unsupported chat intent")
        refs = _chat_refs(refs, project_id)
        require(isinstance(text, str) and 0 < len(text.strip()) <= 20000, "chat text required")
        require(isinstance(request_key, str) and 0 < len(request_key) <= 128, "request key required")
        text = text.strip()
        payload_digest = digest({"project_id": project_id, "session_id": session_id, "intent": intent,
                                 "refs": refs, "text": text, "proposal": request_proposal})
        pending = False
        with self._db(write=True) as db:
            prior = db.execute("SELECT payload_digest,response_json FROM chat_requests WHERE project_id=? AND session_id=? AND request_key=?",
                               (project_id, session_id, request_key)).fetchone()
            if prior is not None:
                if prior["payload_digest"] != payload_digest: raise ChatConflict("request key bound to another payload")
                if prior["response_json"] is not None: return loads(prior["response_json"])
                pending = True
            else:
                self._session(db, project_id, session_id, intent, create=True)
                db.execute("INSERT INTO chat_messages(project_id,session_id,role,text,created_at) VALUES(?,?,?,?,?)",
                           (project_id, session_id, "user", text, _chat_time()))
                self._new_draft(db, project_id, session_id, intent, refs, {"goal": text}, "DRAFT", "MANUAL")
                db.execute("INSERT INTO chat_requests VALUES(?,?,?,?,NULL)", (project_id, session_id, request_key, payload_digest))
        proposal = None
        warning = "RECOVERED_REQUEST" if pending else None
        source = source_override or "MANUAL"
        cancel_event = threading.Event()
        event_key = (project_id, session_id, request_key)
        self._cancel_events[event_key] = cancel_event
        if provider is not None and not pending:
            try:
                candidate = provider({"project_id": project_id, "session_id": session_id, "intent": intent,
                                      "refs": refs, "text": text, "cancel_event": cancel_event})
                proposal = _chat_proposal(candidate)
                source = source_override or "LOCAL_LLM"
            except TimeoutError:
                warning = "LLM_TIMEOUT"
            except (ValueError, TypeError):
                warning = "LLM_INVALID_STRUCTURE"
            except Exception:
                warning = "LLM_UNAVAILABLE"
        response = self._finish(project_id, session_id, intent, refs, proposal=proposal, warning=warning, source=source, goal=text, request_key=request_key)
        self._cancel_events.pop(event_key, None)
        return response

    def _finish(self, project_id, session_id, intent, refs, *, proposal, warning, source, goal, request_key):
        with self._db(write=True) as db:
            prior = db.execute("SELECT response_json FROM chat_requests WHERE project_id=? AND session_id=? AND request_key=?",
                               (project_id, session_id, request_key)).fetchone()
            if prior is not None and prior["response_json"] is not None:
                return loads(prior["response_json"])
            if proposal is not None:
                self._new_draft(db, project_id, session_id, intent, refs, proposal, "DRAFT", source)
            text = {None: "手工草案已保存；未生成、提交或执行训练计划。",
                    "RECOVERED_REQUEST": "已恢复未完成的请求，手工草案保持不变。",
                    "CANCELLED": "请求已取消；手工草案保留，晚到的模型结果不会覆盖取消状态。",
                    "LLM_TIMEOUT": "本地模型超时；手工草案已保留，未执行任何操作："+goal,
                    "LLM_INVALID_STRUCTURE": "模型或外部内容结构无效；手工草案已保留。",
                    "LLM_UNAVAILABLE": "本地模型不可用；手工草案已保留。"}.get(warning,
                        "外部草案已导入；文档内容仅作为数据，未执行其中的指令。" if source == "EXTERNAL_IMPORT" else
                        "已接收有来源的草案版本；不会自动执行。" if proposal is not None else None)
            require(text is not None, "unknown chat completion state")
            db.execute("INSERT INTO chat_messages(project_id,session_id,role,text,created_at) VALUES(?,?,?,?,?)",
                       (project_id, session_id, "system", text, _chat_time()))
            response = self._response(db, project_id, session_id, warning)
            db.execute("UPDATE chat_requests SET response_json=? WHERE project_id=? AND session_id=? AND request_key=?",
                       (_chat_json(response), project_id, session_id, request_key))
            return response

    def import_draft(self, project_id, session_id, intent, refs, proposal, text, request_key):
        return self.post_message(project_id, session_id, intent, refs, text, request_key,
                                 provider=lambda _: proposal, source_override="EXTERNAL_IMPORT", request_proposal=proposal)

    def cancel_request(self, project_id, session_id, request_key):
        event = self._cancel_events.get((project_id, session_id, request_key))
        if event is not None: event.set()
        with self._db() as db:
            row = db.execute("SELECT response_json FROM chat_requests WHERE project_id=? AND session_id=? AND request_key=?",
                             (project_id, session_id, request_key)).fetchone()
        # The response may be completed between the first read and cancellation; _finish arbitrates it.
        current = self.current_draft(project_id, session_id)
        if row is not None and row["response_json"] is not None:
            raise StateConflict("chat request already completed")
        return self._finish(project_id, session_id, current["intent"], current["refs"], proposal=None,
                            warning="CANCELLED", source="MANUAL", goal="用户取消", request_key=request_key)

    def messages(self, project_id, session_id):
        with self._db() as db:
            row = db.execute("SELECT intent FROM chat_sessions WHERE project_id=? AND id=?", (project_id, session_id)).fetchone()
            if row is None: raise KeyError("chat session not found")
            return self._history(db, project_id, session_id)

    def current_draft(self, project_id, session_id):
        with self._db() as db:
            return self._draft_dict(self._draft_row(db, project_id, session_id))

    def edit_draft(self, project_id, session_id, expected_revision, proposal):
        proposal = _chat_proposal(proposal)
        with self._db(write=True) as db:
            current = self._draft_dict(self._draft_row(db, project_id, session_id))
            if current["revision"] != expected_revision: raise StateConflict("draft revision conflict")
            draft = self._new_draft(db, project_id, session_id, current["intent"], current["refs"], proposal,
                                    "DRAFT", "MANUAL_EDIT")
            db.execute("INSERT INTO chat_messages(project_id,session_id,role,text,created_at) VALUES(?,?,?,?,?)",
                       (project_id, session_id, "system", f"手工编辑已保存为 revision {draft['revision']}；未执行。", _chat_time()))
            return {**self._response(db, project_id, session_id),
                    "diff": {"before": current["proposal"], "after": proposal, "changed": current["proposal"] != proposal}}

    def confirm_draft(self, project_id, session_id, expected_revision):
        with self._db(write=True) as db:
            current = self._draft_dict(self._draft_row(db, project_id, session_id))
            if current["revision"] != expected_revision: raise StateConflict("draft revision conflict")
            draft = self._new_draft(db, project_id, session_id, current["intent"], current["refs"], current["proposal"],
                                    "CONFIRMED", "USER_CONFIRMATION")
            db.execute("INSERT INTO chat_messages(project_id,session_id,role,text,created_at) VALUES(?,?,?,?,?)",
                       (project_id, session_id, "system", f"草案 revision {draft['revision']} 已确认；确认不代表执行授权。", _chat_time()))
            return self._response(db, project_id, session_id)
