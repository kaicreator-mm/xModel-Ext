"""Explicit server-owned extension binding for the bounded native fixture.

This function constructs the fixed handler map; it does not start a run,
authenticate arbitrary application assets or grant execution authority.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field as dc_field
from datetime import datetime, timezone
from math import isfinite
import re
import sqlite3
import threading
import unicodedata
import uuid
from typing import Protocol, runtime_checkable
from ..contracts import canonical, digest, loads, require
from ..contracts.recipe import FieldError
from ..contracts.studio import EffectiveConfig, RevisionRef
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
    def forbidden(key):
        # Deny-list folding: "RunNable", "EXECUTE" or full-width "ｅｘｅｃｕｔｅ" carry the
        # same execution authority as the lowercase key and must be refused alike.
        return unicodedata.normalize("NFKD", str(key)).casefold() in _FORBIDDEN_DRAFT_KEYS
    def walk(item):
        if type(item) is dict:
            require(not any(forbidden(key) for key in item), "draft contains execution authority")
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
        if row is None: raise KeyError("chat request not found")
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


# ---------------------------------------------------------------------------
# R6 04B backend consumption verification SDK (EffectiveConfig -> witness).
#
# Compile-time projection (EffectiveConfig.config / trace.target_values) proves
# where parameters were placed, never that a backend actually consumed them.
# verify_backend_consumption checks worker/backend readback evidence against the
# exact EffectiveConfig identity and emits consumed_overrides ONLY for overrides
# proven consumed. Failures raise ConsumptionVerificationError (a FieldError /
# ContractError) with .consumption_report attached and never grant run authority.
# ---------------------------------------------------------------------------

BACKEND_CONSUMPTION_SCHEMA = "xmodel.r6.backend-consumption.v1"
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")


class ConsumptionVerificationError(FieldError):
    """FieldError raised when backend consumption proof fails; carries report."""


@dataclass(frozen=True, slots=True)
class BackendConsumptionSpec:
    """Declarative witness-key mapping for a backend route (not runtime proof)."""
    backend: str
    parameter_keys: dict = dc_field(default_factory=dict)
    description: str = ""

    def __post_init__(self):
        require(isinstance(self.backend, str) and bool(self.backend.strip()),
                "BackendConsumptionSpec backend required")
        require(type(self.parameter_keys) is dict, "parameter_keys must be a dict")
        norm = {}
        for name, keys in self.parameter_keys.items():
            require(isinstance(name, str) and name, "parameter_keys names must be strings")
            if isinstance(keys, str):
                keys = [keys]
            require(type(keys) in (list, tuple) and len(keys) >= 1
                    and all(isinstance(k, str) and k for k in keys),
                    "parameter_keys values must be non-empty string lists")
            norm[name] = list(dict.fromkeys(keys))
        object.__setattr__(self, "parameter_keys", loads(canonical(norm).decode("utf-8")))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict and set(value) <= {"backend", "parameter_keys", "description"},
                "invalid BackendConsumptionSpec dict")
        return cls(**value)


@runtime_checkable
class EffectiveConfigConsumer(Protocol):
    """Worker-side backend hook reporting actual consumed parameter values.

    Implementations run inside the isolated worker/backend adapter (which owns
    native Trainer/Spec construction or CLI config readback) and return either a
    flat witness mapping or an envelope with ``consumed_parameters`` and optional
    ``native_config``, ``config_digest`` and ``adapter_version``.
    """

    def inspect_consumption(self, effective_config: EffectiveConfig) -> dict:
        ...


def _consumption_values_equal(expected, observed):
    """Type-strict value equality (bool is never int, NaN/inf never pass)."""
    try:
        canonical(observed)
    except (TypeError, ValueError):
        return False
    if type(expected) is bool or type(observed) is bool:
        return type(expected) is type(observed) and expected == observed
    if type(expected) is int:
        return type(observed) is int and observed == expected
    if type(expected) is float:
        if type(observed) not in (int, float) or not isfinite(observed):
            return False
        return float(observed) == expected
    try:
        return canonical(expected) == canonical(observed)
    except (TypeError, ValueError):
        return False


def _lookup_native_path(mapping, dotted):
    """Find dotted path in native config dict (supports literal dotted keys first)."""
    if not isinstance(mapping, dict):
        return False, None
    if dotted in mapping:
        return True, mapping[dotted]
    cur = mapping
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


@dataclass(frozen=True, slots=True)
class BackendConsumptionReceipt:
    """Verified backend consumption witness bound to one EffectiveConfig identity.

    Always observation/consumption evidence only: runnable and training_authorized
    remain False (leases, data admission, preflight and explicit user run still
    required). ``consumed_overrides`` contains only overrides verified consumed.
    """
    backend: str
    config_digest: str
    consumed_parameters: dict
    consumed_overrides: dict
    all_consumed: bool = True
    consumption_verified: bool = True
    adapter_version: str | None = None
    evidence_digest: str | None = None
    consumed_non_training_parameters: dict = dc_field(default_factory=dict)
    mismatches: list = dc_field(default_factory=list)
    schema: str = BACKEND_CONSUMPTION_SCHEMA
    runnable: bool = False
    training_authorized: bool = False

    def __post_init__(self):
        require(self.schema == BACKEND_CONSUMPTION_SCHEMA, "invalid consumption receipt schema")
        require(self.all_consumed is True and self.consumption_verified is True,
                "BackendConsumptionReceipt only represents verified consumption")
        require(self.runnable is False and self.training_authorized is False,
                "consumption receipt never grants run authority")
        require(type(self.mismatches) is list and self.mismatches == [],
                "verified consumption receipt cannot carry mismatches")
        require(isinstance(self.backend, str) and bool(self.backend), "receipt backend required")
        require(isinstance(self.config_digest, str) and _HEX64_RE.fullmatch(self.config_digest) is not None,
                "invalid receipt config_digest")
        require(self.adapter_version is None or (isinstance(self.adapter_version, str)
                and bool(self.adapter_version.strip())), "invalid adapter_version")
        for attr in ("consumed_parameters", "consumed_overrides", "consumed_non_training_parameters"):
            val = loads(canonical(getattr(self, attr)).decode("utf-8"))
            require(type(val) is dict, attr + " must be an object")
            object.__setattr__(self, attr, val)
        if self.evidence_digest is None:
            body = {"config_digest": self.config_digest, "backend": self.backend,
                    "consumed_parameters": self.consumed_parameters,
                    "consumed_non_training_parameters": self.consumed_non_training_parameters,
                    "adapter_version": self.adapter_version}
            object.__setattr__(self, "evidence_digest", digest(body))
        else:
            require(isinstance(self.evidence_digest, str)
                    and _HEX64_RE.fullmatch(self.evidence_digest) is not None,
                    "invalid evidence_digest")

    @property
    def receipt_digest(self):
        body = asdict(self)
        body["evidence_digest"] = self.evidence_digest
        return digest(body)

    @property
    def identity(self):
        return self.receipt_digest

    def to_dict(self):
        d = asdict(self)
        d["receipt_digest"] = self.receipt_digest
        return loads(canonical(d).decode("utf-8"))

    def __getitem__(self, key):
        if key == "receipt_digest":
            return self.receipt_digest
        return self.to_dict()[key]

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "BackendConsumptionReceipt dict required")
        allowed = set(cls.__dataclass_fields__) | {"receipt_digest"}
        require(set(value) <= allowed, "unsupported consumption receipt fields")
        kwargs = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        obj = cls(**kwargs)
        if value.get("receipt_digest") is not None and value["receipt_digest"] != obj.receipt_digest:
            raise ConsumptionVerificationError("receipt_digest", "consumption receipt digest mismatch",
                                               None, code="DIGEST_MISMATCH")
        return obj


def _raise_consumption(code, message, *, field_name="config", report=None):
    err = ConsumptionVerificationError(field_name, message, None, code=code)
    exc_report = report or {
        "config_digest": None, "consumed_parameters": {}, "consumed_overrides": {},
        "unconsumed": {}, "all_consumed": False, "consumption_verified": False,
        "runnable": False, "training_authorized": False,
    }
    exc_report.setdefault("code", code)
    err.consumption_report = exc_report
    raise err


def _call_consumer(consumer, eff):
    if hasattr(consumer, "inspect_consumption") and callable(consumer.inspect_consumption):
        raw = consumer.inspect_consumption(eff)
    elif hasattr(consumer, "verify_consumption") and callable(consumer.verify_consumption):
        raw = consumer.verify_consumption(eff)
    elif callable(consumer):
        raw = consumer(eff)
    else:
        raise TypeError("consumer must be callable or implement inspect_consumption")
    if isinstance(raw, BackendConsumptionReceipt):
        return {
            "consumed_parameters": raw.consumed_parameters,
            "config_digest": raw.config_digest,
            "adapter_version": raw.adapter_version,
            "evidence_digest": raw.evidence_digest,
        }
    if not isinstance(raw, dict):
        raise TypeError("consumer consumption hook must return a mapping or BackendConsumptionReceipt")
    return raw


def verify_backend_consumption(effective_config, witness=None, *, native_config=None,
                               consumer=None, config_digest=None, adapter_version=None,
                               evidence_digest=None, strict=True):
    """Verify that a backend actually consumed every EffectiveConfig parameter.

    Evidence channels (at least one required; combined evidence is cross-checked):
    - ``native_config``: backend native config readback (e.g. SFTConfig/LoraConfig
      readback, constructed native dict, parsed LLaMA-Factory YAML). Every trace
      target path in ``target_values`` and every ``fixed_targets`` entry must be
      present and type-strictly equal. Unrelated extra native defaults are allowed.
    - ``witness`` (or ``consumer`` hook result): explicit consumption report keyed
      by parameter name and/or declared ``parameter_keys`` aliases. Missing params
      raise ``PARAMETER_NOT_CONSUMED``; wrong values ``PARAMETER_CONSUMPTION_MISMATCH``;
      unknown claimed params ``UNKNOWN_PARAMETER`` (when ``strict``).
    - ``config_digest`` / envelope digest: anti-replay binding to ``eff.identity``.

    Returns ``BackendConsumptionReceipt`` (runnable=False) on full verification.
    """
    eff = EffectiveConfig.from_dict(effective_config)
    raw_witness = witness

    if consumer is not None:
        try:
            c_out = _call_consumer(consumer, eff)
        except ConsumptionVerificationError:
            raise
        except Exception as exc:
            raise ConsumptionVerificationError(
                "consumer", "consumer hook failed: " + type(exc).__name__, None,
                code="CONSUMER_HOOK_FAILED") from exc
        if raw_witness is None:
            raw_witness = c_out
        elif isinstance(c_out, dict):
            if isinstance(raw_witness, dict) and ("consumed_parameters" in c_out or "consumed" in c_out):
                merged = dict(raw_witness)
                for k, v in c_out.items():
                    if k in merged and canonical(merged[k]) != canonical(v):
                        _raise_consumption("AMBIGUOUS_WITNESS", "consumer and witness conflict on " + k,
                                           field_name=k)
                    merged[k] = v
                raw_witness = merged
            else:
                _raise_consumption("AMBIGUOUS_WITNESS",
                                   "pass either witness or consumer hook, or matching envelopes")

    explicit_map = None
    envelope_ncfgs = []
    reported_consumed_overrides = None
    envelope_evidence_digest = None

    if raw_witness is not None:
        if isinstance(raw_witness, BackendConsumptionReceipt):
            raw_witness = raw_witness.to_dict()
        if not isinstance(raw_witness, dict):
            _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "witness must be a mapping")
        envelope_keys = {"consumed_parameters", "consumed", "native_config", "config_digest",
                         "identity", "adapter_version", "evidence_digest", "consumed_overrides"}
        is_envelope = bool(set(raw_witness) & {"consumed_parameters", "consumed", "native_config"})
        if is_envelope:
            if strict and (set(raw_witness) - envelope_keys):
                extra = sorted(set(raw_witness) - envelope_keys)
                _raise_consumption("UNKNOWN_PARAMETER", "unknown witness envelope keys: " + ", ".join(extra))
            if "consumed_parameters" in raw_witness and "consumed" in raw_witness:
                if canonical(raw_witness["consumed_parameters"]) != canonical(raw_witness["consumed"]):
                    _raise_consumption("AMBIGUOUS_WITNESS", "conflicting consumed and consumed_parameters")
            explicit_map = raw_witness.get("consumed_parameters", raw_witness.get("consumed"))
            if explicit_map is not None and not isinstance(explicit_map, dict):
                _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "consumed_parameters must be an object")
            if isinstance(raw_witness.get("native_config"), dict):
                envelope_ncfgs.append(raw_witness["native_config"])
            elif raw_witness.get("native_config") is not None:
                _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "native_config must be an object")
            env_digest = raw_witness.get("config_digest") or raw_witness.get("identity")
            if env_digest is not None:
                if config_digest is not None and config_digest != env_digest:
                    _raise_consumption("CONSUMPTION_IDENTITY_MISMATCH", "conflicting witness digests")
                config_digest = env_digest
            if adapter_version is None and isinstance(raw_witness.get("adapter_version"), str):
                adapter_version = raw_witness["adapter_version"]
            if isinstance(raw_witness.get("evidence_digest"), str):
                envelope_evidence_digest = raw_witness["evidence_digest"]
            if raw_witness.get("consumed_overrides") is not None:
                reported_consumed_overrides = raw_witness["consumed_overrides"]
                if not isinstance(reported_consumed_overrides, dict):
                    _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "consumed_overrides must be an object")
        else:
            explicit_map = raw_witness

    native_targets = []
    if native_config is not None:
        if not isinstance(native_config, dict):
            _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "native_config must be an object")
        native_targets.append(native_config)
    native_targets.extend(envelope_ncfgs)

    if explicit_map is None and not native_targets:
        _raise_consumption("CONSUMPTION_EVIDENCE_REQUIRED",
                           "at least one consumption witness or native_config readback is required")
    if config_digest is not None and config_digest != eff.identity:
        _raise_consumption("CONSUMPTION_IDENTITY_MISMATCH",
                           "consumption witness belongs to a different EffectiveConfig digest",
                           report={"config_digest": config_digest, "expected_config_digest": eff.identity,
                                   "consumed_parameters": {}, "consumed_overrides": {},
                                   "unconsumed": dict(eff.parameters), "all_consumed": False,
                                   "consumption_verified": False})

    contract = eff.consumption_contract or {}
    parameter_keys = contract.get("parameter_keys") or {}
    errors = []
    unconsumed = {}
    mismatches = []
    explicit_ok = set()
    verified_non_training = {}
    native_ok = {name: True for name in eff.parameters}

    if explicit_map is not None:
        allowed_keys = set(eff.parameters) | set(eff.non_training_parameters)
        for name in eff.parameters:
            keys = parameter_keys.get(name, [])
            if isinstance(keys, str):
                keys = [keys]
            allowed_keys.update(keys)
        if strict:
            for k in sorted(set(explicit_map) - allowed_keys):
                errors.append(FieldError(k, "consumption report claims unknown parameter",
                                         None, code="UNKNOWN_PARAMETER",
                                         allowed=sorted(eff.parameters)))

        for name in sorted(eff.parameters):
            expected = eff.parameters[name]
            keys = parameter_keys.get(name, [])
            if isinstance(keys, str):
                keys = [keys]
            candidates = [name] + [k for k in keys if k != name]
            found = [(k, explicit_map[k]) for k in candidates if k in explicit_map]
            if not found:
                errors.append(FieldError(name, "parameter missing from backend consumption report",
                                         None, code="PARAMETER_NOT_CONSUMED"))
                unconsumed[name] = {"expected": expected, "reason": "missing_from_witness"}
                continue
            bad = [(k, obs) for k, obs in found if not _consumption_values_equal(expected, obs)]
            if bad:
                k0, obs0 = bad[0]
                errors.append(FieldError(
                    name, f"backend consumed {obs0!r} under {k0!r}, expected {expected!r}",
                    None, code="PARAMETER_CONSUMPTION_MISMATCH"))
                mismatches.append({"parameter": name, "expected": expected, "observed": obs0, "key": k0})
                unconsumed[name] = {"expected": expected, "observed": obs0, "reason": "value_mismatch"}
            else:
                explicit_ok.add(name)

        for name in sorted(eff.non_training_parameters):
            if name not in explicit_map:
                continue
            expected = eff.non_training_parameters[name]
            obs = explicit_map[name]
            if _consumption_values_equal(expected, obs):
                verified_non_training[name] = expected
            else:
                errors.append(FieldError(name, "non-training parameter consumption mismatch",
                                         None, code="PARAMETER_CONSUMPTION_MISMATCH"))

    for ncfg in native_targets:
        native_ok_this = {}
        for name in sorted(eff.parameters):
            expected_map = eff.trace[name].get("target_values") or {}
            ok_all = True
            if not expected_map:
                errors.append(FieldError(name, "parameter has no declared native target paths",
                                         None, code="PARAMETER_NOT_CONSUMED"))
                unconsumed.setdefault(name, {"reason": "no_target_paths"})
                ok_all = False
            for path, exp_val in expected_map.items():
                found, obs = _lookup_native_path(ncfg, path)
                if not found:
                    errors.append(FieldError(
                        name, f"native config missing target {path} for parameter (dropped)",
                        None, code="PARAMETER_NOT_CONSUMED"))
                    unconsumed.setdefault(name, {"expected": exp_val, "path": path,
                                                 "reason": "missing_native_target"})
                    ok_all = False
                elif not _consumption_values_equal(exp_val, obs):
                    errors.append(FieldError(
                        name, f"native target {path} has {obs!r}, expected {exp_val!r}",
                        None, code="PARAMETER_CONSUMPTION_MISMATCH"))
                    mismatches.append({"parameter": name, "path": path, "expected": exp_val, "observed": obs})
                    unconsumed.setdefault(name, {"expected": exp_val, "observed": obs,
                                                 "path": path, "reason": "native_target_mismatch"})
                    ok_all = False
            native_ok_this[name] = native_ok_this.get(name, True) and ok_all
        for path, exp_val in (contract.get("fixed_targets") or {}).items():
            found, obs = _lookup_native_path(ncfg, path)
            if not found:
                errors.append(FieldError(path, f"native config missing fixed target {path}",
                                         None, code="PARAMETER_NOT_CONSUMED"))
            elif not _consumption_values_equal(exp_val, obs):
                errors.append(FieldError(path, f"native fixed target {path} has {obs!r}, expected {exp_val!r}",
                                         None, code="PARAMETER_CONSUMPTION_MISMATCH"))

        for name in eff.parameters:
            native_ok[name] = native_ok.get(name, True) and native_ok_this.get(name, False)

    verified_names = []
    for name in sorted(eff.parameters):
        ok_explicit = (name in explicit_ok) if explicit_map is not None else True
        ok_native = native_ok.get(name, True) if native_targets else True
        if ok_explicit and ok_native:
            verified_names.append(name)

    consumed_parameters = {name: eff.parameters[name] for name in verified_names}
    consumed_overrides = {k: consumed_parameters[k] for k in sorted(eff.overrides)
                          if k in consumed_parameters}
    for k in sorted(eff.overrides):
        if k in verified_non_training:
            consumed_overrides[k] = verified_non_training[k]

    if reported_consumed_overrides is not None:
        for k, v in reported_consumed_overrides.items():
            if k not in consumed_overrides or not _consumption_values_equal(consumed_overrides[k], v):
                errors.append(FieldError(k, "backend claimed consumed_overrides without matching verification",
                                         None, code="UNCONSUMED_PARAMETER"))

    if errors:
        report = {
            "schema": BACKEND_CONSUMPTION_SCHEMA, "backend": eff.backend,
            "config_digest": eff.identity,
            "consumed_parameters": {k: consumed_parameters[k] for k in sorted(consumed_parameters)},
            "consumed_overrides": {}, "unconsumed": unconsumed,
            "mismatches": mismatches, "all_consumed": False,
            "consumption_verified": False, "runnable": False, "training_authorized": False,
        }
        exc = ConsumptionVerificationError.from_errors(errors)
        exc.consumption_report = report
        raise exc

    if adapter_version is not None and (not isinstance(adapter_version, str) or not adapter_version.strip()):
        _raise_consumption("INVALID_CONSUMPTION_EVIDENCE", "adapter_version must be a non-empty string")

    return BackendConsumptionReceipt(
        backend=eff.backend, config_digest=eff.identity,
        consumed_parameters=consumed_parameters, consumed_overrides=consumed_overrides,
        consumed_non_training_parameters=verified_non_training,
        adapter_version=adapter_version, evidence_digest=evidence_digest or envelope_evidence_digest,
        all_consumed=True, consumption_verified=True,
    )


# Convenience aliases for callers using check/verify naming.
verify_effective_config_consumption = verify_backend_consumption
check_backend_consumption = verify_backend_consumption
verify_consumption = verify_backend_consumption


# ---------------------------------------------------------------------------
# R6 06F isolated LLaMA-Factory backend SDK (EffectiveConfig -> argv+YAML -> Receipt).
#
# These bindings only re-export the isolated adapter in
# ``adapters.training.llama_factory``. Importing them never starts training, never
# probes GPUs/CLIs and never registers handlers into the 06A CPU engineering map.
# compile is pure; preflight runs read-only offline probes and never trains; execute
# requires literal ``allow_launch=True`` and controlled child process execution.
# ---------------------------------------------------------------------------

from ..adapters.training.llama_factory import (  # noqa: E402
    IsolatedBackendError,
    IsolatedBackendReceipt,
    IsolatedCommandPlan,
    IsolatedLLaMAFactoryAdapter,
    IsolatedRuntime,
    LLaMAFactoryBindings,
    LLAMA_FACTORY_ADAPTER_VERSION,
    compile_isolated_plan,
    execute_isolated_backend,
    execute_isolated_plan,
    execute_isolated_worker_request,
    hy_mt_native_reference,
    isolated_backend_support_catalog,
    isolated_failure_mapping,
    load_isolated_receipt,
    preflight_isolated_backend,
    preflight_isolated_plan,
    read_isolated_logs,
)

# Explicit SDK naming aliases (same single implementation, no second code path).
compile_isolated_backend_plan = compile_isolated_plan
compile_llama_factory_plan = compile_isolated_plan
preflight_isolated_backend_plan = preflight_isolated_plan
execute_isolated_backend_plan = execute_isolated_plan
load_isolated_backend_receipt = load_isolated_receipt
read_isolated_backend_logs = read_isolated_logs
