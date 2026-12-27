"""R6 09B service, append-only rejection ledger and mountable FastAPI router.

Consumes 09A Fact/RunExperience read-only interfaces, 08A persisted Scorecards/Decision
(read-only verified), 01D ChatStore (non-executing drafts/messages) and 05A/05B template
validation & revision stores. Does not modify `service.py`, `api/__init__.py`, `state.py`,
`App.tsx` or `api.ts`; integrator mounts `create_experience_advisor_router(...)` on the
FastAPI app and optionally uses `get_experience_advisor_service(app_service)`.

Real external LLM, paid APIs and GPU are NEVER called (`real_llm="NOT_RUN"`). An optional
caller-injected local `narrative_provider` only supplies auxiliary prose; its output is
redacted, never changes numeric suggestions/refs and never grants authority.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from pathlib import Path
import math
import re
import sqlite3
import threading
import time
from typing import Any, Callable

from ..contracts import canonical, digest, loads
from ..contracts.advisor_r6 import (
    ADVICE_STATES, MIN_DISTINCT_RUNS_DEFAULT, R6_ADVICE_SCOPE, R6_ADVICE_VERSION,
    advise_from_objective_facts, build_advice_chat_content, build_template_draft_from_run,
    diff_advice, normalize_advisor_filters, normalize_objective, redact_text_secrets_and_paths,
    retrieve_facts, sanitize_chat_session_id, session_for_template_entity, verify_advice_digest,
    is_valid_chat_ref as is_valid_chat_ref_local,
)
from ..contracts.legacy import ContractError
from ..contracts.recipe import FieldError
from ..contracts.template_graph import validate_template
from .state import StateConflict

ADVISOR_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS advisor_decisions (
 project_id TEXT NOT NULL, decision_id TEXT NOT NULL, request_key TEXT NOT NULL,
 request_digest TEXT NOT NULL, decision TEXT NOT NULL, scope_digest TEXT NOT NULL,
 suggestion_key TEXT, suggestion_id TEXT, suppressed_keys_json TEXT NOT NULL,
 suppressed_ids_json TEXT NOT NULL, advice_digest TEXT NOT NULL, reason TEXT NOT NULL,
 record_digest TEXT NOT NULL, created_at REAL NOT NULL, response_json TEXT NOT NULL,
 PRIMARY KEY(project_id, decision_id), UNIQUE(project_id, request_key)
);
CREATE INDEX IF NOT EXISTS advisor_decisions_project_time
 ON advisor_decisions(project_id, created_at DESC, decision_id DESC);
CREATE TRIGGER IF NOT EXISTS advisor_decisions_no_update BEFORE UPDATE ON advisor_decisions
BEGIN SELECT RAISE(ABORT, 'advisor decisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS advisor_decisions_no_delete BEFORE DELETE ON advisor_decisions
BEGIN SELECT RAISE(ABORT, 'advisor decisions are immutable'); END;
CREATE TABLE IF NOT EXISTS advice_snapshots (
 project_id TEXT NOT NULL, advice_digest TEXT NOT NULL, advice_json TEXT NOT NULL,
 issued_at REAL NOT NULL, PRIMARY KEY(project_id, advice_digest)
);
CREATE TRIGGER IF NOT EXISTS advice_snapshots_no_update BEFORE UPDATE ON advice_snapshots
BEGIN SELECT RAISE(ABORT, 'advice snapshots are immutable'); END;
CREATE TRIGGER IF NOT EXISTS advice_snapshots_no_delete BEFORE DELETE ON advice_snapshots
BEGIN SELECT RAISE(ABORT, 'advice snapshots are immutable'); END;
CREATE TABLE IF NOT EXISTS extraction_requests (
 project_id TEXT NOT NULL, request_key TEXT NOT NULL, request_digest TEXT NOT NULL,
 status TEXT NOT NULL, target_revision INTEGER, expected_revision INTEGER,
 result_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
 PRIMARY KEY(project_id, request_key)
);
CREATE TRIGGER IF NOT EXISTS extraction_requests_guard BEFORE UPDATE ON extraction_requests
BEGIN SELECT RAISE(ABORT, 'completed extraction result is immutable')
 WHERE OLD.result_json IS NOT NULL OR OLD.request_digest <> NEW.request_digest; END;
CREATE TRIGGER IF NOT EXISTS extraction_requests_no_delete BEFORE DELETE ON extraction_requests
BEGIN SELECT RAISE(ABORT, 'extraction requests are append-only'); END;
CREATE TABLE IF NOT EXISTS chat_request_index (
 project_id TEXT NOT NULL, session_id TEXT NOT NULL, request_key TEXT NOT NULL,
 basis_digest TEXT NOT NULL, PRIMARY KEY(project_id, session_id, request_key)
);
CREATE TRIGGER IF NOT EXISTS chat_request_index_no_update BEFORE UPDATE ON chat_request_index
BEGIN SELECT RAISE(ABORT, 'chat request index is immutable'); END;
CREATE TRIGGER IF NOT EXISTS chat_request_index_no_delete BEFORE DELETE ON chat_request_index
BEGIN SELECT RAISE(ABORT, 'chat request index is immutable'); END;
"""

_CHAT_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")


class ExperienceAdvisorError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: dict | None = None):
        self.status_code = int(status_code)
        self.code = str(code)
        self.details = dict(details or {})
        super().__init__(message)


def _default_llm_descriptor():
    return {
        "mode": "DETERMINISTIC_OFFLINE", "real_llm": "NOT_RUN", "llm_called": False,
        "external_llm_called": False, "paid_api_called": False,
        "provider_label": "deterministic-offline-rules",
    }


class ExperienceAdvisorService:
    """Project-isolated retrieval/advice/rejection/template-draft service.

    All SQLite reads of 05C (`plan-authority.sqlite3`) and 08A
    (`independent-evaluations.sqlite3`) use `mode=ro` short-lived connections.
    The sidecar `experience-advisor.sqlite3` holds ONLY append-only user rejection
    decisions (never 09A facts, never weights/corpus, never run authority).
    """

    def __init__(self, app_service=None, *, store=None, root=None, chat_store=None,
                 clock: Callable[[], float] | None = None,
                 min_distinct_runs: int = MIN_DISTINCT_RUNS_DEFAULT,
                 default_ttl_seconds: float = 60.0,
                 narrative_provider: Callable[[dict], Any] | None = None,
                 provider_label: str | None = None):
        if app_service is None and (store is None or root is None):
            raise ValueError("ExperienceAdvisorService requires app_service or (store, root)")
        self.app_service = app_service
        self.store = store if store is not None else app_service.store
        self.root = Path(root if root is not None else app_service.root)
        self.db_path = self.root / "experience-advisor.sqlite3"
        self._chat_store = chat_store
        self._clock = clock if callable(clock) else time.time
        if type(min_distinct_runs) is not int or min_distinct_runs < 1:
            raise ValueError("min_distinct_runs must be int >= 1")
        self.min_distinct_runs = min_distinct_runs
        if not (type(default_ttl_seconds) in (int, float) and default_ttl_seconds > 0):
            raise ValueError("default_ttl_seconds must be > 0")
        self.default_ttl_seconds = float(default_ttl_seconds)
        if narrative_provider is not None and not callable(narrative_provider):
            raise ValueError("narrative_provider must be callable or None")
        self.narrative_provider = narrative_provider
        self.provider_label = provider_label
        self._lock = threading.RLock()
        self._closed = False

    def close(self):
        # Short-lived connections are closed on every call; nothing persistent to release.
        self._closed = True

    # ------------------------------------------------------------------
    # Scoping & DB helpers
    # ------------------------------------------------------------------

    def _authorize_project(self, project_id):
        if not isinstance(project_id, str) or not project_id.strip() or len(project_id) > 128 \
                or "/" in project_id or "\\" in project_id or project_id != project_id.strip():
            raise ExperienceAdvisorError(400, "INVALID_PROJECT_ID", "invalid project id")
        try:
            return self.store.project(project_id)
        except KeyError as exc:
            raise ExperienceAdvisorError(404, "PROJECT_NOT_FOUND", "project not found") from exc

    def _authorize(self, project_id):
        self._authorize_project(project_id)

    @contextmanager
    def _db(self, *, write=False):
        self.root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write:
                conn.commit()
        except BaseException:
            if write:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            conn.close()

    def _ensure_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path, timeout=15)) as conn:
            conn.executescript(ADVISOR_LEDGER_DDL)

    def _chat(self):
        if self._chat_store is not None:
            return self._chat_store
        if self.app_service is not None:
            self._chat_store = self.app_service._chat_store()
            return self._chat_store
        from .extension_sdk import ChatStore
        cs = self.__dict__.get("_owned_chat_store")
        if cs is None:
            cs = ChatStore(self.root / "chat.sqlite3")
            self.__dict__["_owned_chat_store"] = cs
        return cs

    def _plan_records_readonly(self, project_id):
        pa = self.root / "plan-authority.sqlite3"
        if not pa.is_file():
            return []
        out = []
        try:
            with closing(sqlite3.connect(pa.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT plan_digest, plan_id, revision, body_json, storage_digest "
                    "FROM plan_records WHERE project_id=? ORDER BY created_at DESC, plan_digest DESC",
                    (project_id,),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        for r in rows:
            try:
                body = loads(r["body_json"])
            except Exception:
                continue
            if not isinstance(body, dict) or digest(body) != r["storage_digest"]:
                continue
            if body.get("project_id") not in (None, project_id):
                continue
            out.append({"plan_digest": r["plan_digest"], "plan_id": r["plan_id"],
                        "revision": r["revision"], "body": body})
        return out

    def _dag_runs_readonly(self, project_id):
        out = {}
        with self.store._db() as db:
            rows = db.execute(
                "SELECT run_id, project_id, plan_digest, plan_id, graph_digest, graph_json, "
                "options_json, execution_mode FROM dag_runs WHERE project_id=? ORDER BY run_id",
                (project_id,),
            ).fetchall()
            for r in rows:
                try:
                    g = loads(r["graph_json"])
                    opts = loads(r["options_json"] or "{}")
                except Exception:
                    continue
                out[r["run_id"]] = {
                    "run_id": r["run_id"], "project_id": r["project_id"],
                    "plan_digest": r["plan_digest"], "plan_id": r["plan_id"],
                    "graph_digest": r["graph_digest"], "graph": g if isinstance(g, dict) else {},
                    "options": opts if isinstance(opts, dict) else {},
                    "execution_mode": r["execution_mode"],
                }
        return out

    def _default_objective_record(self, project_id):
        try:
            return self.store.objective(project_id, "default").to_dict()
        except KeyError:
            if self.app_service is not None:
                try:
                    return self.app_service.objective(project_id, "default")
                except Exception:
                    pass
            proj = self.store.project(project_id)
            return {"project_id": project_id, "kind": "objective", "id": "default", "revision": 0,
                    "digest": None, "objective": {"languages": [], "domain": proj.get("domain", ""),
                                                  "deployment": "", "quality_priorities": [],
                                                  "comparator": None}}

    def _resolve_objective(self, project_id, objective=None, objective_id="default"):
        if objective is None:
            if objective_id != "default":
                try:
                    objective = self.store.objective(project_id, objective_id).to_dict()
                except KeyError as exc:
                    raise ExperienceAdvisorError(404, "OBJECTIVE_NOT_FOUND", "objective not found") from exc
            else:
                objective = self._default_objective_record(project_id)
        return normalize_objective(objective, project_id=project_id)

    def _plan_lookup(self, project_id):
        plans = self._plan_records_readonly(project_id)
        dags = self._dag_runs_readonly(project_id)
        by_digest, by_plan_id = {}, {}
        for p in plans:
            by_digest[p["plan_digest"]] = p
            by_plan_id.setdefault(p["plan_id"], []).append(p)
        for d in dags.values():
            by_plan_id.setdefault(d["plan_id"], [])
            if d["plan_digest"] not in by_digest:
                # Minimal synthetic plan descriptor from dag_runs (plan_id/digest verified from DB).
                by_digest[d["plan_digest"]] = {
                    "plan_digest": d["plan_digest"], "plan_id": d["plan_id"],
                    "revision": None, "body": {"project_id": project_id, "plan_id": d["plan_id"],
                                               "plan_digest": d["plan_digest"]},
                    "from_dag_only": True,
                }
        # Map dag plan_digest -> dag plan_id for cross lookup.
        dag_dig_to_pid = {}
        for d in dags.values():
            dag_dig_to_pid.setdefault(d["plan_digest"], d["plan_id"])
            pid_key = d["plan_id"]
            # Ensure plan_digest entries for this plan_id exist for scope resolution.
            existing_digs = {x["plan_digest"] for x in by_plan_id.get(pid_key, [])}
            if d["plan_digest"] not in existing_digs:
                by_plan_id[pid_key].append(by_digest[d["plan_digest"]])
        return {"by_digest": by_digest, "by_plan_id": by_plan_id,
                "dag_by_run": dags, "dag_dig_to_pid": dag_dig_to_pid, "plans": plans}

    def _resolve_plan_scope(self, project_id, *, scope, plan_id, plan_index=None):
        if scope not in ("global", "plan"):
            raise ExperienceAdvisorError(400, "INVALID_VIEW_SCOPE", "scope must be global or plan")
        if scope == "global":
            return None, None
        if not isinstance(plan_id, str) or not plan_id.strip():
            raise ExperienceAdvisorError(400, "PLAN_SCOPE_REQUIRED", "plan scope requires plan_id")
        pi = plan_index or self._plan_lookup(project_id)
        pid = plan_id.strip()
        entries = pi["by_plan_id"].get(pid)
        canonical_pid = pid
        if not entries and re.fullmatch(r"[0-9a-f]{64}", pid) and pid in pi["by_digest"]:
            rec = pi["by_digest"][pid]
            canonical_pid = rec["plan_id"]
            entries = pi["by_plan_id"].get(canonical_pid) or [rec]
        if not entries:
            raise ExperienceAdvisorError(404, "PLAN_NOT_FOUND", "plan not found in project")
        digests = sorted({e["plan_digest"] for e in entries if e.get("plan_digest")})
        if not digests:
            raise ExperienceAdvisorError(404, "PLAN_NOT_FOUND", "plan not found in project")
        return canonical_pid, digests

    @staticmethod
    def _collect_ref_fields(obj, keys, out):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, str) and v.strip():
                    out.add(v.strip())
                elif isinstance(v, (dict, list)):
                    ExperienceAdvisorService._collect_ref_fields(v, keys, out)
        elif isinstance(obj, list):
            for x in obj[:32]:
                ExperienceAdvisorService._collect_ref_fields(x, keys, out)

    def _build_run_contexts(self, project_id, plan_index=None, default_obj_record=None):
        pi = plan_index or self._plan_lookup(project_id)
        dobj = default_obj_record if default_obj_record is not None else self._default_objective_record(project_id)
        dobj_inner = dobj.get("objective") if isinstance(dobj.get("objective"), dict) else dobj
        rcs = {}

        def ctx_for(run_id, dag_info, plan_rec):
            key = (dag_info or {}).get("plan_digest") or (plan_rec or {}).get("plan_digest")
            pbody = (plan_rec or {}).get("body") if isinstance((plan_rec or {}).get("body"), dict) else {}
            bindings = pbody.get("bindings") if isinstance(pbody.get("bindings"), dict) else {}
            params = pbody.get("parameters") if isinstance(pbody.get("parameters"), dict) else {}
            ob = bindings.get("objective_value") if isinstance(bindings.get("objective_value"), dict) else None
            if ob is None and isinstance(bindings.get("objective"), dict) and "domain" in bindings["objective"]:
                ob = bindings["objective"]
            ob_src = ob or dobj_inner

            models = set()
            for bk, bv in bindings.items():
                if "model" in str(bk).lower():
                    self._collect_ref_fields(bv, ("id", "model_id", "digest", "artifact_digest", "name"), models)
                    if isinstance(bv, str):
                        models.add(bv)
            g = (dag_info or {}).get("graph") if isinstance((dag_info or {}).get("graph"), dict) else {}
            for node in g.get("nodes") or []:
                if isinstance(node, dict):
                    ins = node.get("inputs")
                    if isinstance(ins, dict):
                        for iv in ins.values():
                            if isinstance(iv, dict) and iv.get("kind") == "model" and isinstance(iv.get("id"), str):
                                models.add(iv["id"])

            langs_raw = params.get("languages") if isinstance(params.get("languages"), list) else (
                ob_src.get("languages") if isinstance(ob_src.get("languages"), list) else [])
            dirs_raw = params.get("directions") if isinstance(params.get("directions"), list) else (
                bindings.get("view_directions") if isinstance(bindings.get("view_directions"), list) else
                (ob_src.get("directions") if isinstance(ob_src.get("directions"), list) else []))

            hw = []
            snap_b = bindings.get("snapshot")
            if isinstance(snap_b, dict) and isinstance(snap_b.get("gpu"), dict):
                for d in snap_b["gpu"].get("devices") or []:
                    if isinstance(d, dict) and isinstance(d.get("name"), str):
                        hw.append(d["name"])

            plan_pid = (plan_rec or {}).get("plan_id") or (dag_info or {}).get("plan_id")
            plan_dg = key
            rrefs = []
            if isinstance(plan_pid, str) and type((plan_rec or {}).get("revision")) is int and (
                    plan_rec or {}).get("plan_digest"):
                rrefs.append({"project_id": project_id, "kind": "plan", "id": plan_pid,
                              "revision": plan_rec["revision"], "digest": plan_rec["plan_digest"]})
            env_ref = bindings.get("environment")
            if isinstance(env_ref, dict):
                rrefs.append(env_ref)
            obj_ref = bindings.get("objective")
            if isinstance(obj_ref, dict) and obj_ref.get("kind") == "objective" and obj_ref.get("digest"):
                rrefs.append(obj_ref)
            elif dobj.get("digest") and dobj.get("revision", 0) and dobj["revision"] >= 1:
                rrefs.append({"project_id": project_id, "kind": "objective", "id": dobj.get("id", "default"),
                              "revision": dobj["revision"], "digest": dobj["digest"]})
            tbind = bindings.get("template")
            if isinstance(tbind, dict) and tbind.get("digest") and type(tbind.get("revision")) is int:
                rrefs.append(tbind)
            if (dag_info or {}).get("options", {}).get("environment"):
                rrefs.append(dag_info["options"]["environment"])

            rcs[run_id] = {
                "plan_id": plan_pid, "plan_digest": plan_dg,
                "models": sorted(models), "languages": langs_raw, "directions": dirs_raw,
                "domain": params.get("domain") if isinstance(params.get("domain"), str) else (
                    ob_src.get("domain") if isinstance(ob_src.get("domain"), str) else dobj_inner.get("domain", "")),
                "deployment": params.get("deployment") if isinstance(params.get("deployment"), str) else (
                    ob_src.get("deployment") if isinstance(ob_src.get("deployment"), str) else ""),
                "objective_languages": ob_src.get("languages") if isinstance(ob_src.get("languages"), list) else [],
                "objective_domain": ob_src.get("domain") if isinstance(ob_src.get("domain"), str) else "",
                "objective_deployment": ob_src.get("deployment") if isinstance(ob_src.get("deployment"), str) else "",
                "hardware": hw,
                "template_id": g.get("template_id") or (tbind.get("id") if isinstance(tbind, dict) else None),
                "revision_refs": rrefs,
            }

        # Populate for every DAG run in project and map to best plan_record.
        for run_id, dinfo in pi["dag_by_run"].items():
            prec = pi["by_digest"].get(dinfo["plan_digest"])
            if prec is None:
                cand = pi["by_plan_id"].get(dinfo["plan_id"]) or []
                prec = cand[0] if cand else None
            ctx_for(run_id, dinfo, prec)
        for prec in pi["plans"]:
            pid_key = prec["plan_id"]
            # Associate facts by plan_digest even if dag_runs map lacked entry.
            for run_id, dinfo in pi["dag_by_run"].items():
                if dinfo["plan_digest"] == prec["plan_digest"] and run_id not in rcs:
                    ctx_for(run_id, dinfo, prec)
        return rcs, pi

    def _evaluations_readonly(self, project_id):
        ie = self.root / "independent-evaluations.sqlite3"
        if not ie.is_file():
            return []
        out = []
        try:
            with closing(sqlite3.connect(ie.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT result_json, decision_digest, project_id FROM independent_eval_runs "
                    "WHERE project_id=? ORDER BY created_at DESC, evaluation_id DESC LIMIT 50",
                    (project_id,),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        for r in rows:
            try:
                b = loads(r["result_json"])
            except Exception as exc:
                raise ExperienceAdvisorError(409, "EVALUATION_LEDGER_INTEGRITY_ERROR",
                                             "stored 08A evaluation result_json unreadable") from exc
            if not isinstance(b, dict) or r["project_id"] != project_id or b.get("project_id") != project_id:
                raise ExperienceAdvisorError(409, "EVALUATION_LEDGER_INTEGRITY_ERROR",
                                             "stored 08A evaluation project_id mismatch")
            dec = b.get("decision") if isinstance(b.get("decision"), dict) else {}
            if not dec.get("decision_digest") or dec.get("decision_digest") != r["decision_digest"]:
                raise ExperienceAdvisorError(409, "EVALUATION_LEDGER_INTEGRITY_ERROR",
                                             "stored 08A decision_digest column/body mismatch")
            b["project_id"] = project_id
            out.append(b)
        return out

    # ------------------------------------------------------------------
    # Capabilities & search
    # ------------------------------------------------------------------

    def capabilities(self, project_id=None):
        if project_id is not None:
            self._authorize_project(project_id)
        return {
            "scope": "R6_09B_EXPERIENCE_ADVISOR_SERVICE", "advice_scope": R6_ADVICE_SCOPE,
            "advice_version": R6_ADVICE_VERSION, "project_id": project_id,
            "min_distinct_runs": self.min_distinct_runs, "single_observation_promotes": False,
            "filter_fields": ["model", "language", "domain", "hardware", "deployment"],
            "filter_aliases": {"model": "model/model_id", "language": "language/languages/direction",
                               "domain": "domain", "hardware": "hardware/GPU name/resource_kind",
                               "deployment": "deployment", "q": "query (free text)"},
            "states": list(ADVICE_STATES), "view_scopes": ["plan", "global"],
            "promotion_rule": "至少 2 个不同 run_id 的新鲜硬件正向质量 Fact 支持同一取值，且无同取值负向反例、无用户拒绝、未被严格语义门禁拦截；单次观察仅列 hypotheses，不直升推荐。",
            "rejection_policy": {
                "append_only": True, "persisted_table": "advisor_decisions (experience-advisor.sqlite3)",
                "confirmation_required": True, "scope": "project_id + objective core (languages/directions/domain/deployment)",
                "specific_value_scoped": True, "facts_mutated": False,
            },
            "chat_policy": {
                "store": "01D ChatStore (project chat.sqlite3)", "non_executing": True,
                "citations": ["positive_examples", "counterexamples", "fact_id/fact_digest in text"],
                "refs_contract": "RevisionRef-compatible subset (project, kind, id, revision, digest)",
            },
            "template_extraction_policy": {
                "input": "run (06A DAG run) -> draft (TemplateRevision dict + ChatStore proposal)",
                "removes": ["absolute_paths", "secret keys and inline tokens", "runtime state",
                            "script/command fields", "sample bodies", "auto-promote/authority flags"],
                "validation": "05A validate_template + 05B TemplateRevision",
                "template_store": "05B RevisionStore via service.template_save (optional explicit save)",
            },
            "boundaries": {
                "real_llm": "NOT_RUN", "real_external_llm": "NOT_RUN", "paid_api": "NOT_RUN",
                "real_gpu": "NOT_RUN", "external_network_calls": False,
                "default_mode": "DETERMINISTIC_OFFLINE",
                "narrative_provider_configured": self.narrative_provider is not None,
                "narrative_provider_label": self.provider_label,
            },
            "runnable": False, "training_authorized": False, "autostart": False,
            "adoption": "NOT_DETERMINED",
        }

    def search(self, project_id, *, scope="global", plan_id=None, filters=None, limit=50,
               cursor=None, now=None, include_evaluations=True):
        self._authorize_project(project_id)
        if type(limit) is not int or not (1 <= limit <= 200):
            raise ExperienceAdvisorError(400, "INVALID_LIMIT", "limit must be int in [1, 200]")
        offset = 0
        if cursor not in (None, ""):
            if not isinstance(cursor, str) or not cursor.isdigit():
                raise ExperienceAdvisorError(400, "INVALID_CURSOR", "cursor must be an offset integer string")
            offset = int(cursor)
            if offset > 1_000_000:
                raise ExperienceAdvisorError(400, "INVALID_CURSOR", "cursor out of range")
        nf = normalize_advisor_filters(filters)
        dobj = self._default_objective_record(project_id)
        rcs, pi = self._build_run_contexts(project_id)
        canonical_pid, plan_digests = self._resolve_plan_scope(project_id, scope=scope, plan_id=plan_id,
                                                               plan_index=pi)
        facts = self.store.experience_facts(project_id)
        eff_now = self._clock() if now is None else now
        retr = retrieve_facts(
            dobj, facts, project_id=project_id, filters=nf, scope=scope,
            plan_id=canonical_pid, plan_digests=plan_digests, run_contexts=rcs, now=eff_now,
            default_ttl_seconds=self.default_ttl_seconds,
        )
        all_items = retr["items"]
        # Enrich fact items with their linked 09A RunExperience identity.
        exps = self.store.run_experiences(project_id, limit=1000)
        exp_by_run = {}
        for e in exps:
            exp_by_run.setdefault(e["run_id"], e)
        enriched = []
        for it in all_items:
            d = dict(it)
            e = exp_by_run.get(it["run_id"])
            if e is not None:
                d["experience_id"] = e["experience_id"]
                d["experience_digest"] = e["experience_digest"]
                d["run_outcome"] = e.get("outcome")
                d["run_status"] = e.get("status")
            enriched.append(d)

        page = enriched[offset:offset + limit]
        more = (offset + limit) < len(enriched)
        nxt = str(offset + limit) if more else None
        matched_run_ids = {i["run_id"] for i in all_items}

        # Related RunExperience summaries for the matched run set (plan/filters consistent).
        run_exps_out = []
        for e in sorted(exps, key=lambda x: (-(x.get("recorded_at") or 0), x["experience_id"])):
            if e["run_id"] not in matched_run_ids:
                continue
            if len(run_exps_out) >= 200:
                break
            run_exps_out.append({
                "kind": "run_experience", "experience_id": e["experience_id"],
                "experience_digest": e["experience_digest"], "project_id": project_id,
                "run_id": e["run_id"], "plan_digest": e.get("plan_digest"),
                "status": e.get("status"), "outcome": e.get("outcome"),
                "quality_status": (e.get("metrics") or {}).get("quality_status"),
                "has_negative_result": (e.get("metrics") or {}).get("has_negative_result"),
                "negative_result_count": len((e.get("metrics") or {}).get("negative_results") or []),
                "fact_count": len(e.get("fact_ids") or []), "recorded_at": e.get("recorded_at"),
            })

        # Related verified 08A Scorecards/Decision summaries (project-scoped, model filter only).
        scorecards_out = []
        if include_evaluations:
            from ..contracts.advisor_r6 import _verify_and_normalize_evaluations
            evs = _verify_and_normalize_evaluations(self._evaluations_readonly(project_id), project_id)
            obj_inner = dobj.get("objective") if isinstance(dobj.get("objective"), dict) else {}
            mfilter = nf.get("model") or obj_inner.get("model") or dobj.get("model") or ""
            for en in evs:
                if mfilter and not any(mfilter.lower() in h for h in en["model_hay"]):
                    continue
                if len(scorecards_out) >= 50:
                    break
                scorecards_out.append({
                    "kind": "scorecard_decision", "evaluation_id": en["evaluation_id"],
                    "decision_digest": en["decision_digest"], "outcome": en["outcome"],
                    "decision": en["decision_action"], "comparable": en["comparable"],
                    "adoption": "NOT_DETERMINED", "polarity": en["polarity"],
                    "scorecards": [{
                        "scorecard_digest": sc["scorecard_digest"],
                        "model_digest": sc.get("model_digest"), "label": sc.get("label"),
                        "status": sc.get("status"),
                    } for sc in en["scorecards"][:16]],
                })

        notice = retr["notice"]
        return {
            "scope": "R6_09B_EXPERIENCE_SEARCH", "project_id": project_id,
            "view_scope": scope, "plan_id": canonical_pid, "filters": nf,
            "items": page, "next": nxt, "limit": limit, "offset": offset,
            "matched_total": len(enriched), "similar_count": len(enriched),
            "no_similar_experience": len(enriched) == 0, "notice": notice,
            "scanned_fact_count": retr["scanned_fact_count"],
            "in_scope_fact_count": retr["in_scope_fact_count"],
            "excluded_count": retr["excluded_count"],
            "exclusion_reason_counts": retr["exclusion_reason_counts"],
            "stale_matched_count": retr["stale_matched_count"],
            "run_experiences": run_exps_out, "scorecards": scorecards_out,
            "real_llm": "NOT_RUN", "runnable": False, "training_authorized": False,
            "adoption": "NOT_DETERMINED",
        }

    # ------------------------------------------------------------------
    # Advice computation and ChatStore persistence
    # ------------------------------------------------------------------

    def _compute_advice(self, project_id, *, objective=None, objective_id="default", filters=None,
                        scope="global", plan_id=None, include_evaluations=True, now=None,
                        require_semantic_complete=False, baseline_parameters=None,
                        current_parameters=None, llm_descriptor=None, rejections_override=None,
                        chat_session_id=None, chat_intent=None, allow_domain_fallback=False):
        self._authorize_project(project_id)
        obj_norm = self._resolve_objective(project_id, objective, objective_id)
        pi = self._plan_lookup(project_id)
        canonical_pid, plan_digests = self._resolve_plan_scope(project_id, scope=scope, plan_id=plan_id,
                                                               plan_index=pi)
        facts = self.store.experience_facts(project_id)
        run_experiences = self.store.run_experiences(project_id, limit=1000)
        rcs, _ = self._build_run_contexts(project_id, plan_index=pi)
        evals = self._evaluations_readonly(project_id) if include_evaluations else []
        rejs = rejections_override if rejections_override is not None else self._rejections_readonly(project_id)
        eff_now = self._clock() if now is None else now
        if eff_now is not None and not (type(eff_now) in (int, float) and math.isfinite(eff_now)):
            raise ExperienceAdvisorError(400, "INVALID_NOW", "now must be a finite timestamp")
        advice = advise_from_objective_facts(
            obj_norm, facts, project_id=project_id, filters=filters, scope=scope,
            plan_id=canonical_pid if scope == "plan" else None, plan_digests=plan_digests,
            run_experiences=run_experiences, evaluations=evals, rejections=rejs,
            run_contexts=rcs,
            baseline_parameters=(baseline_parameters if baseline_parameters is not None
                                 else self._template_preset_defaults(project_id, facts, pi)),
            current_parameters=current_parameters, now=eff_now,
            min_distinct_runs=self.min_distinct_runs, default_ttl_seconds=self.default_ttl_seconds,
            require_semantic_complete=require_semantic_complete, llm_descriptor=llm_descriptor,
            include_evaluations=include_evaluations, chat_session_id=chat_session_id,
            chat_intent=chat_intent, allow_domain_fallback=allow_domain_fallback,
        )
        self._persist_advice_snapshot(project_id, advice)
        return advice, facts

    def _template_preset_defaults(self, project_id, facts, pi):
        """Derive preset parameter defaults from stored source TemplateRevision when available.

        Preset defaults (not the last run's plan override) represent `current_value` unless
        caller explicitly supplies `baseline_parameters`/`current_parameters`.
        """
        defaults = {}
        try:
            rs = self._revision_store_obj()
        except Exception:
            return defaults
        seen_t = set()
        for f in facts or ():
            v = f.get("versions") or {}
            tid, trev = v.get("template_id"), v.get("template_revision")
            key = (tid, trev)
            if key in seen_t or not isinstance(tid, str) or type(trev) is not int:
                continue
            seen_t.add(key)
            try:
                rec = rs.get("template", project_id, tid, revision=trev)
            except Exception:
                continue
            for k, spec in (rec.get("parameters") or {}).items():
                if isinstance(spec, dict) and "default" in spec and k not in defaults:
                    defaults[k] = spec["default"]
        return defaults

    def _persist_advice_snapshot(self, project_id, advice):
        """Persist server-issued advice snapshot (immutable, content-addressed).

        Rejection requires a snapshot issued by this service; persistence errors fail closed.
        """
        self._ensure_db()
        raw = canonical(advice).decode("utf-8")
        with self._db(write=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO advice_snapshots(project_id, advice_digest, advice_json, issued_at) "
                "VALUES(?,?,?,?)",
                (project_id, advice["advice_digest"], raw, float(self._clock())),
            )

    def _load_advice_snapshot(self, project_id, advice_digest):
        if not isinstance(advice_digest, str) or not self.db_path.is_file():
            return None
        with self._db(write=False) as conn:
            row = conn.execute(
                "SELECT advice_json FROM advice_snapshots WHERE project_id=? AND advice_digest=?",
                (project_id, advice_digest),
            ).fetchone()
        if row is None:
            return None
        a = loads(row["advice_json"])
        if not verify_advice_digest(a):
            raise ExperienceAdvisorError(409, "ADVICE_SNAPSHOT_INTEGRITY_ERROR",
                                         "stored advice snapshot failed full-body digest verification")
        return a

    def _revision_store_obj(self):
        if self.app_service is not None:
            return self.app_service._revision_store()
        from ..contracts.revisions import RevisionStore
        return RevisionStore(self.root / "r6-revisions.sqlite3")

    def _resolvable_revision_refs(self, project_id, candidates, *, priority_first=(), limit=32):
        """Return ONLY real RevisionRefs verified against their authoritative stores/registries.

        Supported kinds (all valid studio RevisionRef kinds): `template` via RevisionStore,
        `plan` via verified plan-authority records, `objective` via StateStore objective records,
        `environment` via PersistentEnvironmentRegistry ref digest/revision verification.
        Never fabricates dangling refs; unresolvable candidates are dropped.
        """
        rs = self._revision_store_obj()
        plan_records = None
        env_registry = None
        ordered = []
        seen = set()
        for pool in (list(priority_first or ()), list(candidates or ())):
            for raw in pool:
                if not isinstance(raw, dict):
                    continue
                item = {k: raw.get(k) for k in ("project_id", "kind", "id", "revision", "digest")}
                ikey = (item.get("kind"), item.get("id"), item.get("revision"), item.get("digest"))
                if ikey in seen:
                    continue
                if not is_valid_chat_ref_local(item, project_id):
                    continue
                kind = item["kind"]
                ok = False
                try:
                    if kind == "template":
                        rec = rs.get("template", project_id, item["id"], revision=item["revision"])
                        ok = isinstance(rec, dict) and rec.get("digest") == item["digest"] and (
                            rec.get("project_id") == project_id or rec.get("project_id") is None)
                    elif kind == "plan":
                        if plan_records is None:
                            plan_records = self._plan_records_readonly(project_id)
                        ok = any(
                            pr.get("revision") is not None and pr.get("revision") == item["revision"]
                            and pr.get("plan_digest") == item["digest"]
                            and item["id"] in (pr.get("plan_id"), pr.get("plan_digest"))
                            for pr in plan_records
                        )
                    elif kind == "objective":
                        rec = self.store.objective(project_id, item["id"]).to_dict()
                        ok = (isinstance(rec, dict) and rec.get("project_id") == project_id
                              and rec.get("digest") == item["digest"]
                              and rec.get("revision") == item["revision"])
                    elif kind == "environment":
                        if env_registry is None:
                            if self.app_service is not None:
                                env_registry = self.app_service.environments.registry
                            else:
                                from .environments import PersistentEnvironmentRegistry
                                env_registry = PersistentEnvironmentRegistry(self.store)
                        rec_obj = env_registry.get(project_id, item["id"], revision=item["revision"])
                        ref_d = rec_obj.ref.to_dict()
                        ok = (ref_d.get("project_id") == project_id
                              and ref_d.get("digest") == item["digest"]
                              and ref_d.get("revision") == item["revision"])
                except Exception:
                    ok = False
                if not ok:
                    continue
                seen.add(ikey)
                ordered.append(item)
                if len(ordered) >= limit:
                    return ordered
        return ordered

    @staticmethod
    def _chat_payload_digest(project_id, session_id, intent, refs, text, proposal):
        from .extension_sdk import _chat_refs, _chat_proposal
        refs_norm = _chat_refs(refs, project_id)
        _chat_proposal(proposal)
        return digest({
            "project_id": project_id, "session_id": session_id, "intent": intent,
            "refs": refs_norm, "text": text.strip(), "proposal": proposal,
        }), refs_norm

    @staticmethod
    def _advice_semantic_basis_digest(advice):
        """Unified semantic basis digest == canonical L2 `advice_digest` (no second digest)."""
        from ..contracts.advisor_r6 import _advice_digest_of
        return _advice_digest_of(advice)

    def _index_basis_get(self, project_id, session_id, request_key):
        if not self.db_path.is_file():
            return None
        with self._db(write=False) as conn:
            row = conn.execute(
                "SELECT basis_digest FROM chat_request_index WHERE project_id=? AND session_id=? AND request_key=?",
                (project_id, session_id, request_key),
            ).fetchone()
        return row["basis_digest"] if row is not None else None

    def _index_basis_put(self, project_id, session_id, request_key, basis_digest):
        self._ensure_db()
        with self._db(write=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO chat_request_index(project_id, session_id, request_key, basis_digest) "
                "VALUES(?,?,?,?)", (project_id, session_id, request_key, basis_digest),
            )

    def _post_chat_recoverable(self, project_id, session_id, intent, refs, proposal, text,
                               request_key, source_label, basis_digest=None):
        """Persist deterministic proposal via ChatStore with canonical semantic idempotency.

        - Completed same `request_key` + same `basis_digest` (== advice_digest) -> replay stored response.
        - Completed same `request_key` + different `basis_digest` -> 409 REQUEST_KEY_CONFLICT.
        - Interrupted PENDING `chat_requests` row (`response_json IS NULL`): first compare the
          stored original `payload_digest` with recomputed `pdg`; mismatch -> 409 WITHOUT any
          UPDATE of `payload_digest`; match -> re-run deterministic proposal via `ChatStore._finish`.
        """
        cs = self._chat()
        pdg, refs_norm = self._chat_payload_digest(project_id, session_id, intent, refs, text, proposal)
        text_clean = text.strip()
        basis = basis_digest or digest(proposal)
        with cs._db() as db:
            row = db.execute(
                "SELECT payload_digest, response_json FROM chat_requests "
                "WHERE project_id=? AND session_id=? AND request_key=?",
                (project_id, session_id, request_key),
            ).fetchone()

        if row is not None and row["response_json"] is not None:
            stored_basis = self._index_basis_get(project_id, session_id, request_key)
            stored_resp = loads(row["response_json"])
            if stored_basis is not None:
                if stored_basis != basis:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "chat request_key already bound to a different semantic request")
                return stored_resp
            if canonical(stored_resp["draft"]["proposal"]) == canonical(proposal):
                self._index_basis_put(project_id, session_id, request_key, basis)
                return stored_resp
            raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                         "chat request_key already completed with different proposal")

        try:
            if row is not None and row["response_json"] is None:
                if row["payload_digest"] != pdg:
                    raise ExperienceAdvisorError(
                        409, "REQUEST_KEY_CONFLICT",
                        "chat request_key pending on a different payload_digest (refusing to rewrite original)")
                stored_basis = self._index_basis_get(project_id, session_id, request_key)
                if stored_basis is not None and stored_basis != basis:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "chat request_key pending on different semantic request")
                resp = cs._finish(project_id, session_id, intent, refs_norm, proposal=proposal,
                                  warning=None, source=source_label, goal=text_clean,
                                  request_key=request_key)
            else:
                resp = cs.post_message(
                    project_id, session_id, intent, refs_norm, text_clean, request_key,
                    provider=lambda _ctx: proposal, source_override=source_label,
                    request_proposal=proposal,
                )
        except StateConflict as exc:
            raise ExperienceAdvisorError(409, "CHAT_CONFLICT", str(exc)) from exc
        except ContractError as exc:
            raise ExperienceAdvisorError(400, "CHAT_PROPOSAL_INVALID", str(exc)) from exc
        if resp.get("execution_started") is not False or resp.get("training_authorized") is not False:
            raise RuntimeError("ChatStore violated non-execution invariant")
        self._index_basis_put(project_id, session_id, request_key, basis)
        return resp

    @staticmethod
    def _chat_info_from_resp(resp, *, sid, intent, rk, text, extra=None):
        info = {
            "session_id": sid, "intent": intent, "request_key": rk,
            "revision": resp["draft"]["revision"], "digest": resp["draft"]["digest"],
            "state": resp["draft"]["state"], "source": resp["draft"]["source"],
            "draft": resp["draft"], "messages": resp["messages"],
            "warning": resp.get("warning"), "text": text,
            "execution_started": False, "training_authorized": False, "real_llm": "NOT_RUN",
        }
        info.update(extra or {})
        return info

    def advice(self, project_id, *, objective=None, objective_id="default", filters=None,
               scope="global", plan_id=None, include_evaluations=True, now=None,
               require_semantic_complete=False, baseline_parameters=None, current_parameters=None,
               allow_domain_fallback=False):
        advice, _ = self._compute_advice(
            project_id, objective=objective, objective_id=objective_id, filters=filters,
            scope=scope, plan_id=plan_id, include_evaluations=include_evaluations, now=now,
            require_semantic_complete=require_semantic_complete,
            baseline_parameters=baseline_parameters, current_parameters=current_parameters,
            allow_domain_fallback=allow_domain_fallback,
        )
        return advice

    def _invoke_narrative_provider(self, advice):
        """Bounded provider call returning (narrative_text, warning_code, llm_descriptor)."""
        if self.narrative_provider is None:
            return None, None, _default_llm_descriptor()
        ctx = {
            "project_id": advice.get("project_id"), "objective": advice.get("objective"),
            "state": advice.get("state"), "advice_digest": advice.get("advice_digest"),
            "suggestions_summary": [
                {"field": s.get("field"), "value": s.get("value"),
                 "distinct_run_count": s.get("distinct_run_count")}
                for s in (advice.get("suggestions") or [])[:8]
            ],
            "positive_example_count": len(advice.get("positive_refs") or []),
            "negative_example_count": len(advice.get("negative_refs") or []),
            "counterexamples_summary": [
                {"outcome": c.get("quality_outcome") or c.get("outcome"),
                 "polarity_kind": c.get("polarity_kind")}
                for c in (advice.get("counterexamples") or [])[:8] if isinstance(c, dict)
            ],
            "instruction": "仅给出简短阅读辅助说明；不要给出新参数数值或执行命令，参数与引用由程序确定。",
        }
        llm = {
            "mode": "INJECTED_LOCAL_PROVIDER", "real_llm": "NOT_RUN", "llm_called": False,
            "external_llm_called": False, "paid_api_called": False,
            "provider_label": self.provider_label or "injected-local-provider",
        }
        try:
            out = self.narrative_provider(ctx)
        except TimeoutError:
            llm["provider_warning"] = "LLM_TIMEOUT_FACTS_PRESERVED"
            return None, "LLM_TIMEOUT_FACTS_PRESERVED", llm
        except Exception:
            llm["provider_warning"] = "PROVIDER_ERROR_FACTS_PRESERVED"
            return None, "PROVIDER_ERROR_FACTS_PRESERVED", llm
        text = None
        if isinstance(out, str):
            text = out
        elif isinstance(out, dict):
            for k in ("text", "summary", "note"):
                if isinstance(out.get(k), str) and out[k].strip():
                    text = out[k]
                    break
        llm["llm_called"] = text is not None
        llm["provider_completed"] = True
        return text, None, llm

    def advice_with_chat(self, project_id, *, objective=None, objective_id="default",
                         filters=None, scope="global", plan_id=None, persist_chat=True,
                         session_id=None, chat_intent="diagnostic", request_key=None,
                         include_evaluations=True, now=None, require_semantic_complete=False,
                         baseline_parameters=None, current_parameters=None,
                         allow_domain_fallback=False):
        if chat_intent not in ("diagnostic", "objective", "template"):
            raise ExperienceAdvisorError(400, "INVALID_CHAT_INTENT",
                                         "chat_intent must be diagnostic, objective or template")
        sid = session_id or "experience-advisor"
        if persist_chat:
            if not isinstance(sid, str) or not _CHAT_ID_RE.fullmatch(sid):
                raise ExperienceAdvisorError(400, "INVALID_SESSION_ID",
                                             "session_id must match [A-Za-z][A-Za-z0-9_-]{0,63}")
            self._precheck_chat_session(project_id, sid, chat_intent)
        kwargs = dict(
            objective=objective, objective_id=objective_id, filters=filters, scope=scope,
            plan_id=plan_id, include_evaluations=include_evaluations,
            require_semantic_complete=require_semantic_complete,
            baseline_parameters=baseline_parameters, current_parameters=current_parameters,
            chat_session_id=(sid if persist_chat else None),
            chat_intent=(chat_intent if persist_chat else None),
            allow_domain_fallback=allow_domain_fallback,
        )
        advice0, _ = self._compute_advice(project_id, now=now, **kwargs)
        eff_now = advice0.get("evaluated_at")
        narrative_text, prov_warn, llm_desc = self._invoke_narrative_provider(advice0)
        if self.narrative_provider is not None:
            advice, _ = self._compute_advice(project_id, now=eff_now, llm_descriptor=llm_desc, **kwargs)
        else:
            advice = advice0

        chat_info = None
        content = build_advice_chat_content(advice, narrative_text=narrative_text)
        text_for_chat = content["text"]
        if persist_chat:
            basis_dg = self._advice_semantic_basis_digest(advice)
            rk = request_key or ("adv-" + basis_dg[:32])
            if not isinstance(rk, str) or not (1 <= len(rk) <= 128):
                raise ExperienceAdvisorError(400, "INVALID_REQUEST_KEY", "request_key must be 1..128 chars")
            chat_refs = self._resolvable_revision_refs(project_id, content["refs"])
            final_proposal = {**content["proposal"], "revision_refs": chat_refs}
            source_label = "DETERMINISTIC_ADVISOR" if self.narrative_provider is None else "INJECTED_ADVISOR_PROVIDER"
            resp = self._post_chat_recoverable(project_id, sid, chat_intent, chat_refs,
                                              final_proposal, content["text"], rk, source_label,
                                              basis_digest=basis_dg)
            chat_info = self._chat_info_from_resp(
                resp, sid=sid, intent=chat_intent, rk=rk, text=content["text"],
                extra={"provider_warning": prov_warn, "semantic_basis_digest": basis_dg})
        return {"advice": advice, "chat": chat_info, "text": text_for_chat}

    def _precheck_chat_session(self, project_id, session_id, expected_intent):
        cs = self._chat()
        with cs._db() as db:
            row = db.execute(
                "SELECT intent FROM chat_sessions WHERE project_id=? AND id=?",
                (project_id, session_id),
            ).fetchone()
        if row is not None and row["intent"] != expected_intent:
            raise ExperienceAdvisorError(409, "CHAT_SESSION_INTENT_MISMATCH",
                                         f"chat session {session_id} already bound to intent {row['intent']}, not {expected_intent}")

    # ------------------------------------------------------------------
    # Rejection ledger (append-only, idempotent, before/after diff)
    # ------------------------------------------------------------------

    def _decision_core_digest(self, row_dict):
        core = {k: row_dict[k] for k in (
            "project_id", "decision_id", "request_key", "request_digest", "decision",
            "scope_digest", "suggestion_key", "suggestion_id", "suppressed_keys",
            "suppressed_ids", "advice_digest", "reason", "created_at",
        )}
        return digest(core)

    def _row_to_decision_public(self, row):
        sk = loads(row["suppressed_keys_json"])
        si = loads(row["suppressed_ids_json"])
        pub = {
            "project_id": row["project_id"], "decision_id": row["decision_id"],
            "request_key": row["request_key"], "request_digest": row["request_digest"],
            "decision": row["decision"], "scope_digest": row["scope_digest"],
            "suggestion_key": row["suggestion_key"], "suggestion_id": row["suggestion_id"],
            "suppressed_keys": sk, "suppressed_ids": si,
            "advice_digest": row["advice_digest"], "reason": row["reason"],
            "created_at": row["created_at"],
        }
        rec_dg = self._decision_core_digest(pub)
        if rec_dg != row["record_digest"]:
            raise ExperienceAdvisorError(409, "DECISION_LEDGER_INTEGRITY_ERROR",
                                         "advisor decision ledger digest mismatch")
        pub["record_digest"] = rec_dg
        pub["decision_digest"] = rec_dg
        return pub, sk, si

    def _rejections_readonly(self, project_id):
        if not self.db_path.is_file():
            return []
        out = []
        with self._db(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM advisor_decisions WHERE project_id=? ORDER BY created_at, decision_id",
                (project_id,),
            ).fetchall()
        for r in rows:
            pub, sk, si = self._row_to_decision_public(r)
            out.append({
                "project_id": pub["project_id"], "decision": pub["decision"],
                "decision_id": pub["decision_id"], "decision_digest": pub["decision_digest"],
                "scope_digest": pub["scope_digest"], "suggestion_key": pub["suggestion_key"],
                "suggestion_id": pub["suggestion_id"], "suppressed_keys": sk,
                "suppressed_ids": si, "reason": pub["reason"], "created_at": pub["created_at"],
            })
        return out

    def reject_advice(self, project_id, *, advice=None, advice_digest=None,
                      suggestion_id=None, suggestion_key=None, reason, confirmed,
                      request_key, session_id=None):
        self._authorize_project(project_id)
        if confirmed is not True:
            raise ExperienceAdvisorError(400, "EXPLICIT_CONFIRMATION_REQUIRED",
                                         "explicit confirmed=true is required to reject advice")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 2000:
            raise ExperienceAdvisorError(400, "INVALID_REASON", "non-empty reason (<=2000 chars) required")
        clean_reason = redact_text_secrets_and_paths(reason.strip(), max_len=1000)
        if not isinstance(request_key, str) or not (1 <= len(request_key.strip()) <= 128):
            raise ExperienceAdvisorError(400, "INVALID_REQUEST_KEY", "request_key must be 1..128 chars")
        request_key = request_key.strip()
        if suggestion_key is not None and (not isinstance(suggestion_key, str) or len(suggestion_key) > 512):
            raise ExperienceAdvisorError(400, "INVALID_SUGGESTION_KEY", "invalid suggestion_key")
        if suggestion_id is not None and (not isinstance(suggestion_id, str) or len(suggestion_id) > 128):
            raise ExperienceAdvisorError(400, "INVALID_SUGGESTION_ID", "invalid suggestion_id")

        target_dg = None
        if advice is not None:
            if not isinstance(advice, dict):
                raise ExperienceAdvisorError(400, "ADVICE_DIGEST_MISMATCH", "advice must be a dict")
            target_dg = advice.get("advice_digest")
            if not isinstance(target_dg, str) or len(target_dg) != 64:
                raise ExperienceAdvisorError(400, "ADVICE_DIGEST_MISMATCH", "advice_digest must be hex64")
            if advice.get("project_id") != project_id:
                raise ExperienceAdvisorError(400, "CROSS_PROJECT_ADVICE",
                                             "advice belongs to another project")
            if advice_digest is not None and advice_digest != target_dg:
                raise ExperienceAdvisorError(400, "ADVICE_DIGEST_MISMATCH",
                                             "advice_digest differs from advice body")
            if not verify_advice_digest(advice):
                raise ExperienceAdvisorError(400, "ADVICE_DIGEST_MISMATCH",
                                             "advice full-body digest verification failed (tampered advice)")
        else:
            if not isinstance(advice_digest, str) or len(advice_digest) != 64:
                raise ExperienceAdvisorError(400, "ADVICE_REQUIRED",
                                             "advice object or 64-hex advice_digest is required")
            target_dg = advice_digest
        if session_id is not None and (not isinstance(session_id, str) or not _CHAT_ID_RE.fullmatch(session_id)):
            raise ExperienceAdvisorError(400, "INVALID_SESSION_ID", "invalid session_id")

        # Bind rejection to a SERVER-ISSUED snapshot only (unissued/self-hashed advice rejected).
        server_snap = self._load_advice_snapshot(project_id, target_dg)
        if server_snap is None:
            raise ExperienceAdvisorError(404, "ADVICE_NOT_ISSUED",
                                         "advice_digest was not issued by this service; rejection requires a server-issued snapshot")

        req_digest = digest({
            "project_id": project_id, "advice_digest": target_dg, "suggestion_id": suggestion_id,
            "suggestion_key": suggestion_key, "reason": clean_reason, "decision": "REJECTED",
            "session_id": session_id,
        })

        self._ensure_db()
        with self._lock:
            with self._db(write=False) as conn:
                prior = conn.execute(
                    "SELECT * FROM advisor_decisions WHERE project_id=? AND request_key=?",
                    (project_id, request_key),
                ).fetchone()
            if prior is not None:
                if prior["request_digest"] != req_digest:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "request_key already bound to different rejection payload")
                r_out = loads(prior["response_json"])
                # Ledger-first replayable projection: ensure Chat projection matches persisted ledger after.
                sync_intent = self._rejection_sync_intent(r_out["before"])
                chat_info = self._project_rejection_chat(
                    project_id, r_out["after"], r_out["decision"]["decision_id"],
                    r_out["decision"]["reason"], r_out["chat_session_id"], sync_intent,
                )
                r_out["chat"] = chat_info
                r_out["replayed"] = True
                return r_out

            before = server_snap
            active = list(before.get("suggestions") or [])
            if suggestion_key is not None or suggestion_id is not None:
                matched = None
                for s in active:
                    if suggestion_key is not None and s.get("suggestion_key") == suggestion_key:
                        matched = s
                        break
                    if suggestion_id is not None and s.get("suggestion_id") == suggestion_id:
                        matched = s
                        break
                if matched is None:
                    raise ExperienceAdvisorError(404, "SUGGESTION_NOT_FOUND",
                                                 "suggestion not found among active suggestions of this advice")
                if suggestion_id is not None and matched.get("suggestion_id") != suggestion_id:
                    raise ExperienceAdvisorError(400, "SUGGESTION_MISMATCH",
                                                 "suggestion_id and suggestion_key identify different suggestions")
                suppressed_keys = [matched["suggestion_key"]]
                suppressed_ids = [matched["suggestion_id"]]
                col_skey, col_sid = matched["suggestion_key"], matched["suggestion_id"]
            else:
                if not active:
                    raise ExperienceAdvisorError(400, "NO_ACTIVE_SUGGESTIONS_TO_REJECT",
                                                 "advice has no active suggestions to reject")
                suppressed_keys = sorted({s["suggestion_key"] for s in active})
                suppressed_ids = sorted({s["suggestion_id"] for s in active})
                col_skey, col_sid = None, None

            all_rejs_before = self._rejections_readonly(project_id)
            facts_before_map = {f["fact_id"]: f["fact_digest"]
                                for f in self.store.experience_facts(project_id)}
            created_at = float(self._clock())
            decision_id = "dec-" + digest({
                "project_id": project_id, "request_key": request_key, "request_digest": req_digest,
            })[:24]
            pub_row = {
                "project_id": project_id, "decision_id": decision_id, "request_key": request_key,
                "request_digest": req_digest, "decision": "REJECTED",
                "scope_digest": before["rejection_scope_digest"],
                "suggestion_key": col_skey, "suggestion_id": col_sid,
                "suppressed_keys": suppressed_keys, "suppressed_ids": suppressed_ids,
                "advice_digest": before["advice_digest"], "reason": clean_reason,
                "created_at": created_at,
            }
            rec_dg = self._decision_core_digest(pub_row)
            pub_row["record_digest"] = rec_dg
            pub_row["decision_digest"] = rec_dg

            # Temporary rejection record carries the EXACT decision_digest that _rejections_readonly will emit.
            new_rej_for_pure = {
                "project_id": pub_row["project_id"], "decision": pub_row["decision"],
                "decision_id": pub_row["decision_id"], "decision_digest": rec_dg,
                "scope_digest": pub_row["scope_digest"], "suggestion_key": pub_row["suggestion_key"],
                "suggestion_id": pub_row["suggestion_id"], "suppressed_keys": list(suppressed_keys),
                "suppressed_ids": list(suppressed_ids), "reason": pub_row["reason"],
                "created_at": pub_row["created_at"],
            }
            rejs_for_pure = sorted(
                list(all_rejs_before) + [new_rej_for_pure],
                key=lambda r: (r.get("created_at") or 0, r.get("decision_id") or ""),
            )

            sync_sid = session_id or before.get("chat_session_id") or "experience-advisor"
            sync_intent = self._rejection_sync_intent(before)
            self._precheck_chat_session(project_id, sync_sid, sync_intent)

            after, _ = self._compute_advice(
                project_id, objective=before.get("objective"), filters=before.get("filters"),
                scope=before.get("view_scope") or "global",
                plan_id=before.get("plan_id") if before.get("view_scope") == "plan" else None,
                now=before.get("evaluated_at"),
                include_evaluations=before.get("include_evaluations", True),
                require_semantic_complete=before.get("require_semantic_complete", False),
                baseline_parameters=before.get("baseline_parameters_input"),
                current_parameters=before.get("current_parameters_input"),
                rejections_override=rejs_for_pure,
                chat_session_id=before.get("chat_session_id"),
                chat_intent=before.get("chat_intent"),
                allow_domain_fallback=before.get("allow_domain_fallback", False),
            )
            facts_after_map = {f["fact_id"]: f["fact_digest"] for f in self.store.experience_facts(project_id)}
            facts_unchanged = (facts_before_map == facts_after_map)
            dff = diff_advice(before, after)

            resp_core = {
                "scope": "R6_09B_REJECT_ADVICE", "project_id": project_id,
                "decision": pub_row, "before": before, "after": after, "diff": dff,
                "chat": None, "chat_session_id": sync_sid,
                "facts_unchanged": facts_unchanged, "replayed": False,
                "execution_started": False, "training_authorized": False, "auto_executed": False,
                "runnable": False, "adoption": "NOT_DETERMINED",
            }
            resp_json = canonical(resp_core).decode("utf-8")

            # STEP 1: Commit authoritative rejection ledger decision FIRST (Chat never leads ledger).
            try:
                with self._db(write=True) as conn:
                    conn.execute(
                        "INSERT INTO advisor_decisions("
                        "project_id,decision_id,request_key,request_digest,decision,scope_digest,"
                        "suggestion_key,suggestion_id,suppressed_keys_json,suppressed_ids_json,"
                        "advice_digest,reason,record_digest,created_at,response_json"
                        ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (project_id, decision_id, request_key, req_digest, "REJECTED",
                         pub_row["scope_digest"], col_skey, col_sid,
                         canonical(suppressed_keys).decode("utf-8"),
                         canonical(suppressed_ids).decode("utf-8"),
                         before["advice_digest"], clean_reason, rec_dg, created_at, resp_json),
                    )
            except sqlite3.IntegrityError:
                with self._db(write=False) as conn:
                    race = conn.execute(
                        "SELECT request_digest, response_json FROM advisor_decisions "
                        "WHERE project_id=? AND request_key=?", (project_id, request_key),
                    ).fetchone()
                if race is not None and race["request_digest"] == req_digest:
                    r_out = loads(race["response_json"])
                    chat_info = self._project_rejection_chat(
                        project_id, r_out["after"], r_out["decision"]["decision_id"],
                        r_out["decision"]["reason"], r_out["chat_session_id"], sync_intent,
                    )
                    r_out["chat"] = chat_info
                    r_out["replayed"] = True
                    return r_out
                raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                             "concurrent decision conflict on request_key")

            # STEP 2: Replayable Chat projection AFTER ledger commit.
            chat_info = self._project_rejection_chat(
                project_id, after, decision_id, clean_reason, sync_sid, sync_intent,
            )
            resp_body = dict(resp_core)
            resp_body["chat"] = chat_info
            return resp_body

    @staticmethod
    def _rejection_sync_intent(before):
        bi = before.get("chat_intent")
        return bi if bi in ("diagnostic", "objective", "template") else "diagnostic"

    def _project_rejection_chat(self, project_id, after, decision_id, reason, sync_sid, sync_intent):
        """Idempotent Chat projection of a persisted rejection (replayable by content-addressed key)."""
        content = build_advice_chat_content(after)
        sync_text = (f"【09B 用户拒绝建议已生效】decision={decision_id}，原因：{reason}。"
                     "以下为拒绝后的最新建议与正反证据引用：\n" + content["text"])[:19000]
        sync_refs = self._resolvable_revision_refs(project_id, content["refs"])
        sync_proposal = {**content["proposal"], "revision_refs": sync_refs,
                         "last_rejection_decision_id": decision_id}
        basis_dg = after["advice_digest"]
        # Content-addressed Chat request_key shared with default advice_with_chat on same advice_digest:
        # subsequent identical advice_with_chat replays this exact draft without extra Chat revisions.
        ck = "adv-" + basis_dg[:32]
        cresp = self._post_chat_recoverable(project_id, sync_sid, sync_intent, sync_refs,
                                           sync_proposal, sync_text, ck, "DETERMINISTIC_ADVISOR",
                                           basis_digest=basis_dg)
        return self._chat_info_from_resp(cresp, sid=sync_sid, intent=sync_intent, rk=ck,
                                         text=sync_text, extra={"rejection_synced": True})

    def list_decisions(self, project_id, *, limit=50, cursor=None):
        self._authorize_project(project_id)
        if type(limit) is not int or not (1 <= limit <= 200):
            raise ExperienceAdvisorError(400, "INVALID_LIMIT", "limit must be int in [1, 200]")
        offset = 0
        if cursor not in (None, ""):
            if not isinstance(cursor, str) or not cursor.isdigit():
                raise ExperienceAdvisorError(400, "INVALID_CURSOR", "invalid cursor")
            offset = int(cursor)
        if not self.db_path.is_file():
            return {"items": [], "next": None, "limit": limit, "offset": offset}
        with self._db(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM advisor_decisions WHERE project_id=? "
                "ORDER BY created_at DESC, decision_id DESC LIMIT ? OFFSET ?",
                (project_id, limit + 1, offset),
            ).fetchall()
        more = len(rows) > limit
        items = [self._row_to_decision_public(r)[0] for r in rows[:limit]]
        return {"items": items, "next": str(offset + limit) if more else None,
                "limit": limit, "offset": offset}

    # ------------------------------------------------------------------
    # run -> draft via ChatStore + optional 05B template version store
    # ------------------------------------------------------------------

    def _extraction_row(self, project_id, ik):
        if not self.db_path.is_file():
            return None
        with self._db(write=False) as conn:
            return conn.execute(
                "SELECT * FROM extraction_requests WHERE project_id=? AND request_key=?",
                (project_id, ik),
            ).fetchone()

    def draft_from_run(self, project_id, run_id, *, template_id=None, title=None,
                       session_id=None, persist_chat=True, chat_request_key=None,
                       save_template=False, expected_revision=None, plan_id=None,
                       revision=None, request_key=None):
        self._authorize_project(project_id)
        if not isinstance(run_id, str) or not run_id.strip():
            raise ExperienceAdvisorError(400, "INVALID_RUN_ID", "run_id required")
        run_id = run_id.strip()
        dag_row = self.store.dag_run(run_id, required=False)
        if dag_row is None or dag_row.get("project_id") != project_id:
            raise ExperienceAdvisorError(404, "RUN_NOT_FOUND", "run not found in project")
        if plan_id is not None:
            _, plan_digests = self._resolve_plan_scope(project_id, scope="plan", plan_id=plan_id)
            if dag_row.get("plan_digest") not in plan_digests:
                raise ExperienceAdvisorError(404, "RUN_NOT_IN_PLAN", "run does not belong to this plan")

        # Validate raw scalar inputs before ANY persistence.
        if template_id is not None and not isinstance(template_id, str):
            raise ExperienceAdvisorError(400, "INVALID_TEMPLATE_ID", "template_id must be string")
        if title is not None and not isinstance(title, str):
            raise ExperienceAdvisorError(400, "INVALID_TITLE", "title must be string")
        if save_template and expected_revision is not None:
            if type(expected_revision) is not int or expected_revision < 0:
                raise ExperienceAdvisorError(400, "INVALID_EXPECTED_REVISION",
                                             "expected_revision must be non-negative int or null")
        pc = bool(persist_chat)
        st = bool(save_template)
        req_rev = revision if (type(revision) is int and revision >= 1) else None
        explicit_ik = chat_request_key if chat_request_key is not None else request_key
        if explicit_ik is not None and (not isinstance(explicit_ik, str) or not (1 <= len(explicit_ik.strip()) <= 128)):
            raise ExperienceAdvisorError(400, "INVALID_REQUEST_KEY", "invalid chat_request_key/request_key")
        explicit_ik = explicit_ik.strip() if isinstance(explicit_ik, str) else None

        pi = self._plan_lookup(project_id)
        plan_rec = pi["by_digest"].get(dag_row.get("plan_digest"))
        plan_body = plan_rec["body"] if plan_rec is not None else None
        facts = self.store.experience_facts(project_id, run_id=run_id)

        # Candidate template_id derived independent of target revision for session normalization.
        out_tmp0 = build_template_draft_from_run(
            self._run_payload_for_draft(run_id, dag_row), project_id=project_id,
            template_id=template_id, title=title, graph=dag_row.get("graph"),
            facts=facts, plan_body=plan_body, revision=req_rev if req_rev is not None else 1)
        tid_resolved0 = out_tmp0["template"]["template_id"]

        if session_id is not None and (
                not isinstance(session_id, str)
                or (session_id.strip() and not _CHAT_ID_RE.fullmatch(session_id.strip()))):
            raise ExperienceAdvisorError(400, "INVALID_SESSION_ID", "invalid Chat session_id")
        sid = (session_id.strip() if isinstance(session_id, str) and session_id.strip()
               else session_for_template_entity(tid_resolved0))

        if not (st or pc):
            # Non-persisted preview still honors explicit idempotency key conflict detection:
            # an explicit chat_request_key already bound to another request_digest -> 409.
            if explicit_ik is not None:
                self._ensure_db()
                ex_prev = self._extraction_row(project_id, explicit_ik)
                if ex_prev is not None:
                    base_prev = {
                        "project_id": project_id, "run_id": run_id, "template_id": template_id or "",
                        "title": title or "", "save_template": st, "persist_chat": pc,
                        "session_id": sid, "expected_revision": expected_revision, "plan_id": plan_id,
                        "requested_revision": req_rev,
                    }
                    cand_prev_dg = digest({**base_prev, "revision": ex_prev["target_revision"]})
                    if ex_prev["request_digest"] != cand_prev_dg:
                        raise ExperienceAdvisorError(
                            409, "REQUEST_KEY_CONFLICT",
                            "extraction chat_request_key already bound to different request_digest")
            return {**out_tmp0, "chat": None, "saved_template": None, "template_ref": None,
                    "plan_id": plan_id or dag_row.get("plan_id"), "replayed": False}

        base_logical = {
            "project_id": project_id, "run_id": run_id, "template_id": template_id or "",
            "title": title or "", "save_template": st, "persist_chat": pc,
            "session_id": sid, "expected_revision": expected_revision, "plan_id": plan_id,
            "requested_revision": req_rev,
        }
        base_dg = digest(base_logical)
        ik = explicit_ik or ("x-" + base_dg[:40])

        self._ensure_db()
        with self._lock:
            ex = self._extraction_row(project_id, ik)
            if ex is not None:
                candidate_dg = digest({**base_logical, "revision": ex["target_revision"]})
                if ex["request_digest"] != candidate_dg:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "extraction idempotency key bound to different request")
                if ex["result_json"] is not None:
                    r_out = loads(ex["result_json"])
                    # Never replay another session's handle: session_id is part of request_digest.
                    if pc and r_out.get("chat") and r_out["chat"].get("session_id") != sid:
                        raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                     "stored extraction session differs from requested session")
                    r_out["replayed"] = True
                    return r_out
                target_rev = ex["target_revision"]
                exp_rev = ex["expected_revision"]
                request_dg = ex["request_digest"]
            else:
                if st:
                    exp_rev = expected_revision
                    if exp_rev is None:
                        try:
                            exp_rev = self._template_get(project_id, tid_resolved0)["revision"]
                        except KeyError:
                            exp_rev = 0
                    target_rev = exp_rev + 1
                else:
                    exp_rev = None
                    target_rev = req_rev if req_rev is not None else 1
                request_dg = digest({**base_logical, "revision": target_rev})

            # Build candidate draft at resolved target revision and run ALL pre-validation BEFORE reservation insert.
            out = build_template_draft_from_run(
                self._run_payload_for_draft(run_id, dag_row), project_id=project_id,
                template_id=template_id, title=title, graph=dag_row.get("graph"),
                facts=facts, plan_body=plan_body, revision=target_rev)
            tid_resolved = out["template"]["template_id"]

            if pc:
                self._precheck_chat_session(project_id, sid, "template")
            if st and not out["valid"]:
                raise ExperienceAdvisorError(
                    400, "TEMPLATE_VALIDATION_FAILED", "extracted template failed validate_template",
                    details={"field_errors": out["validation"].get("field_errors", [])[:20]})

            chat_text = None
            chat_refs_det = []
            if pc:
                tref_raw = out["template"]["ref"]
                tref_dict = {k: tref_raw[k] for k in ("project_id", "kind", "id", "revision", "digest")}
                priority_refs = [tref_dict] if st else []
                other_refs = self._resolvable_revision_refs(project_id, out["revision_refs"])
                chat_refs_det = self._dedupe_ref_list(priority_refs + other_refs)[:32]
                cats = out["redaction_summary"]["counts_by_category"]
                chat_text = (
                    f"09B run→draft 已提取去绑定脱敏模板草案：template_id={tid_resolved}（状态 TEMPLATE_DRAFT，"
                    f"节点 {len(out['template']['nodes'])} 个、槽位 {len(out['template']['slots'])} 个）。\n"
                    f"清理统计：密钥字段/内容 {cats.get('secret', 0)} 处、路径 {cats.get('path', 0)} 处、"
                    f"运行态 {cats.get('runtime', 0)} 处、脚本 {cats.get('script', 0)} 处、样本正文 {cats.get('sample', 0)} 处；"
                    "移除的值本身不入库。\n"
                    f"需在计划绑定时重新提供的路径/密钥字段：{', '.join(out['unbound_fields'][:16]) or '无'}。\n"
                    f"服务端校验 valid={str(out['valid']).lower()}。在模板设计器「Chat 会话 ID」输入 {sid} 即可打开本共享草案；"
                    "草案确认不等于执行授权，不会启动训练或运行。"
                )
                pdg_pre, _ = self._chat_payload_digest(project_id, sid, "template", chat_refs_det, chat_text, out["chat_proposal"])
                cs = self._chat()
                with cs._db() as db:
                    crow = db.execute(
                        "SELECT payload_digest, response_json FROM chat_requests WHERE project_id=? AND session_id=? AND request_key=?",
                        (project_id, sid, ik),
                    ).fetchone()
                # Precheck Chat payload_digest conflict (completed OR pending) BEFORE side effects / reservation.
                if crow is not None and crow["payload_digest"] != pdg_pre:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "chat_request_key already bound to a different Chat payload")

            if ex is None:
                now_ts = float(self._clock())
                with self._db(write=True) as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO extraction_requests("
                        "project_id,request_key,request_digest,status,target_revision,expected_revision,"
                        "result_json,created_at,updated_at) VALUES(?,?,?,'IN_PROGRESS',?,?,NULL,?,?)",
                        (project_id, ik, request_dg, target_rev, exp_rev, now_ts, now_ts),
                    )
                ex = self._extraction_row(project_id, ik)
                if ex is None:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT", "extraction reservation race")
                if ex["request_digest"] != request_dg:
                    raise ExperienceAdvisorError(409, "REQUEST_KEY_CONFLICT",
                                                 "concurrent extraction key conflict")
                if ex["result_json"] is not None:
                    r_out = loads(ex["result_json"])
                    r_out["replayed"] = True
                    return r_out

            # Execute template save (idempotent skip if already saved with exact reserved body/digest).
            saved_template, template_ref = None, None
            if st:
                try:
                    cur = self._template_get(project_id, tid_resolved)
                except KeyError:
                    cur = None
                if cur is not None and cur["revision"] == target_rev and cur["digest"] == out["template"]["digest"]:
                    saved_template = cur
                else:
                    try:
                        if self.app_service is not None:
                            saved_template = self.app_service.template_save(
                                project_id, out["template"], expected_revision=exp_rev)
                        else:
                            from ..contracts.revisions import RevisionStore
                            rs = RevisionStore(self.root / "r6-revisions.sqlite3")
                            saved_template = rs.save("template", project_id, out["template"],
                                                     expected_revision=exp_rev).to_dict()
                    except StateConflict as exc:
                        raise ExperienceAdvisorError(409, "REVISION_CONFLICT", str(exc)) from exc
                    if hasattr(saved_template, "to_dict"):
                        saved_template = saved_template.to_dict()
                template_ref = saved_template.get("ref") if isinstance(saved_template, dict) else None

            # Execute Chat write (crash-recoverable; refs verified against real stores).
            chat_info = None
            if pc:
                chat_refs = self._resolvable_revision_refs(project_id, chat_refs_det)
                if chat_refs != chat_refs_det:
                    raise ExperienceAdvisorError(500, "CHAT_REFS_UNRESOLVABLE",
                                                 "Chat refs failed post-save RevisionStore resolution")
                cresp = self._post_chat_recoverable(
                    project_id, sid, "template", chat_refs, out["chat_proposal"], chat_text,
                    ik, "DETERMINISTIC_ADVISOR")
                chat_info = self._chat_info_from_resp(
                    cresp, sid=sid, intent="template", rk=ik, text=chat_text,
                    extra={"template_designer_session_id": sid})

            result = {
                **out, "chat": chat_info, "saved_template": saved_template,
                "template_ref": template_ref, "plan_id": plan_id or dag_row.get("plan_id"),
                "replayed": False,
            }
            result_json = canonical(result).decode("utf-8")
            with self._db(write=True) as conn:
                conn.execute(
                    "UPDATE extraction_requests SET status='DONE', result_json=?, updated_at=? "
                    "WHERE project_id=? AND request_key=? AND result_json IS NULL",
                    (result_json, float(self._clock()), project_id, ik),
                )
            return result

    @staticmethod
    def _dedupe_ref_list(items):
        out, seen = [], set()
        for r in items:
            key = (r.get("kind"), r.get("id"), r.get("revision"), r.get("digest"))
            if key not in seen:
                seen.add(key)
                out.append({k: r[k] for k in ("project_id", "kind", "id", "revision", "digest")})
        return out

    @staticmethod
    def _run_payload_for_draft(run_id, dag_row):
        return {
            "run_id": run_id, "id": run_id, "project_id": dag_row.get("project_id"),
            "plan_digest": dag_row.get("plan_digest"), "plan_id": dag_row.get("plan_id"),
            "graph": dag_row.get("graph"), "graph_digest": dag_row.get("graph_digest"),
            "template_digest": (dag_row.get("graph") or {}).get("template_digest"),
        }

    def _template_get(self, project_id, template_id):
        if self.app_service is not None:
            return self.app_service.template_get(project_id, template_id)
        from ..contracts.revisions import RevisionStore
        return RevisionStore(self.root / "r6-revisions.sqlite3").get(
            "template", project_id, template_id)


def get_experience_advisor_service(app_service, **overrides):
    """Shared singleton on ApplicationService (same instance across HTTP & callers)."""
    if overrides:
        return ExperienceAdvisorService(app_service=app_service, **overrides)
    cached = app_service.__dict__.get("_r6_experience_advisor_service")
    if cached is not None and cached.root == Path(app_service.root):
        return cached
    svc = ExperienceAdvisorService(app_service=app_service)
    app_service.__dict__["_r6_experience_advisor_service"] = svc
    return svc


def create_experience_advisor_router(service: ExperienceAdvisorService, *,
                                     authorize_project: Callable | None = None,
                                     prefix="/api/v1/projects"):
    """Build mountable FastAPI router without editing api/__init__.py or service.py.

    Mounts both `/experience-advisor/...` namespace and the L2-named non-conflicting
    `GET /experiences`, `GET /plans/{plan_id}/experiences`, `POST /plans/{plan_id}/derive-template`.
    """
    from fastapi import APIRouter, Body, HTTPException, Query

    router = APIRouter()
    pbase = prefix.rstrip("/") + "/{project_id}"
    base = pbase + "/experience-advisor"

    def _guard(project_id):
        try:
            service._authorize_project(project_id)
            if authorize_project is not None:
                ok = authorize_project(project_id)
                if ok is False:
                    raise HTTPException(status_code=404, detail={
                        "code": "PROJECT_FORBIDDEN", "message": "project not found"})
        except ExperienceAdvisorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={
                "code": exc.code, "message": str(exc), **exc.details}) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail={
                "code": "PROJECT_NOT_FOUND", "message": "project not found"}) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=404, detail={
                "code": "PROJECT_FORBIDDEN", "message": "project not found"}) from exc

    def _run(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ExperienceAdvisorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={
                "code": exc.code, "message": str(exc), **exc.details}) from exc
        except StateConflict as exc:
            raise HTTPException(status_code=409, detail={
                "code": "CONFLICT", "message": str(exc)}) from exc
        except FieldError as exc:
            raise HTTPException(status_code=400, detail={
                "code": exc.code or "FIELD_ERROR", "message": exc.reason,
                "field_errors": exc.field_errors}) from exc
        except ContractError as exc:
            raise HTTPException(status_code=400, detail={
                "code": getattr(exc, "code", None) or "CONTRACT_ERROR", "message": str(exc)}) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail={
                "code": "NOT_FOUND", "message": "record not found"}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={
                "code": "INVALID_VALUE", "message": str(exc)[:300]}) from exc

    def _check_body(body, allowed, required=(), project_id=None):
        if body is None:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail={"code": "INVALID_BODY", "message": "JSON object required"})
        extra = sorted(str(k) for k in set(body) - set(allowed))
        if extra:
            raise HTTPException(status_code=400, detail={
                "code": "UNSUPPORTED_REQUEST_FIELD", "message": "unsupported fields: " + ", ".join(extra)})
        missing = [k for k in required if k not in body]
        if missing:
            raise HTTPException(status_code=400, detail={
                "code": "MISSING_REQUEST_FIELD", "message": "missing fields: " + ", ".join(missing)})
        if project_id is not None and body.get("project_id") is not None and body["project_id"] != project_id:
            raise HTTPException(status_code=400, detail={
                "code": "CROSS_PROJECT_BODY_PROJECT_ID", "message": "body project_id differs from path project_id"})
        return body

    _ADVICE_ALLOWED = {
        "objective", "objective_id", "filters", "scope", "plan_id", "include_evaluations",
        "now", "require_semantic_complete", "baseline_parameters", "current_parameters",
        "persist_chat", "session_id", "chat_intent", "request_key", "allow_domain_fallback",
    }
    _EXTRACT_ALLOWED = {
        "template_id", "title", "session_id", "persist_chat", "chat_request_key",
        "save_template", "expected_revision", "plan_id", "request_key",
    }

    def _filters_from_query(model, language, domain, hardware, deployment, outcome, method,
                            template_id, q):
        out = {}
        for k, v in (("model", model), ("language", language), ("domain", domain),
                     ("hardware", hardware), ("deployment", deployment), ("outcome", outcome),
                     ("method", method), ("template_id", template_id), ("query", q)):
            if v is not None and str(v).strip() != "":
                out[k] = v
        return out

    @router.get(base + "/capabilities")
    def get_capabilities(project_id: str):
        _guard(project_id)
        return _run(service.capabilities, project_id)

    def _search_impl(project_id, scope, plan_id, model, language, domain, hardware, deployment,
                     outcome, method, template_id, q, limit, cursor):
        _guard(project_id)
        filters = _filters_from_query(model, language, domain, hardware, deployment, outcome,
                                      method, template_id, q)
        return _run(service.search, project_id, scope=scope, plan_id=plan_id, filters=filters,
                    limit=limit, cursor=cursor)

    @router.get(base + "/experiences")
    def get_experiences(project_id: str, scope: str = "global", plan_id: str | None = None,
                        model: str | None = None, language: str | None = None,
                        domain: str | None = None, hardware: str | None = None,
                        deployment: str | None = None, outcome: str | None = None,
                        method: str | None = None, template_id: str | None = None,
                        q: str | None = None, limit: int = Query(50, ge=1, le=200),
                        cursor: str | None = None):
        return _search_impl(project_id, scope, plan_id, model, language, domain, hardware,
                            deployment, outcome, method, template_id, q, limit, cursor)

    @router.get(base + "/plans/{plan_id}/experiences")
    def get_plan_experiences(project_id: str, plan_id: str, model: str | None = None,
                             language: str | None = None, domain: str | None = None,
                             hardware: str | None = None, deployment: str | None = None,
                             outcome: str | None = None, q: str | None = None,
                             limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
        return _search_impl(project_id, "plan", plan_id, model, language, domain, hardware,
                            deployment, outcome, None, None, q, limit, cursor)

    def _post_advice_http(project_id, b, *, force_chat=False):
        b = dict(b)
        now_supplied = "now" in b
        # HTTP clients cannot override server evaluation clock; `now` is always stripped.
        b.pop("now", None)
        if force_chat:
            b["persist_chat"] = True
        out = _run(service.advice_with_chat, project_id, **b)
        out["client_now_ignored"] = now_supplied
        return out

    @router.post(base + "/advice")
    def post_advice(project_id: str, body: dict | None = Body(None)):
        _guard(project_id)
        b = _check_body(body, _ADVICE_ALLOWED, project_id=project_id)
        return _post_advice_http(project_id, b)

    @router.post(base + "/chat")
    def post_chat(project_id: str, body: dict | None = Body(None)):
        _guard(project_id)
        b = _check_body(body, _ADVICE_ALLOWED, project_id=project_id)
        return _post_advice_http(project_id, b, force_chat=True)

    @router.post(base + "/reject")
    def post_reject(project_id: str, body: dict = Body(...)):
        _guard(project_id)
        b = _check_body(
            body,
            {"advice", "advice_digest", "suggestion_id", "suggestion_key", "reason",
             "confirmed", "request_key", "session_id"},
            required=("reason", "confirmed", "request_key"), project_id=project_id,
        )
        return _run(service.reject_advice, project_id, **b)

    @router.get(base + "/decisions")
    def get_decisions(project_id: str, limit: int = Query(50, ge=1, le=200),
                      cursor: str | None = None):
        _guard(project_id)
        return _run(service.list_decisions, project_id, limit=limit, cursor=cursor)

    @router.post(base + "/runs/{run_id}/extract-template")
    def post_extract_template(project_id: str, run_id: str, body: dict | None = Body(None)):
        _guard(project_id)
        b = _check_body(body, _EXTRACT_ALLOWED, project_id=project_id)
        return _run(service.draft_from_run, project_id, run_id, **b)

    # L2-named routes (`GET experiences`, `GET plans/{id}/experiences`, `POST plans/{id}/derive-template`).
    @router.get(pbase + "/experiences")
    def l2_experiences(project_id: str, scope: str = "global", plan_id: str | None = None,
                       model: str | None = None, language: str | None = None,
                       domain: str | None = None, hardware: str | None = None,
                       deployment: str | None = None, outcome: str | None = None,
                       q: str | None = None, limit: int = Query(50, ge=1, le=200),
                       cursor: str | None = None):
        if scope == "plan" and plan_id is not None:
            _guard(project_id)
            return _run(service.search, project_id, scope="plan", plan_id=plan_id,
                        filters=_filters_from_query(model, language, domain, hardware,
                                                    deployment, outcome, None, None, q),
                        limit=limit, cursor=cursor)
        return _search_impl(project_id, scope, plan_id, model, language, domain, hardware,
                            deployment, outcome, None, None, q, limit, cursor)

    @router.get(pbase + "/plans/{plan_id}/experiences")
    def l2_plan_experiences(project_id: str, plan_id: str, model: str | None = None,
                            language: str | None = None, domain: str | None = None,
                            hardware: str | None = None, deployment: str | None = None,
                            outcome: str | None = None, q: str | None = None,
                            limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
        _guard(project_id)
        return _run(service.search, project_id, scope="plan", plan_id=plan_id,
                    filters=_filters_from_query(model, language, domain, hardware,
                                                deployment, outcome, None, None, q),
                    limit=limit, cursor=cursor)

    @router.post(pbase + "/plans/{plan_id}/derive-template")
    def l2_derive_template(project_id: str, plan_id: str, body: dict = Body(...)):
        _guard(project_id)
        b = _check_body(body, _EXTRACT_ALLOWED | {"run_id"}, required=("run_id",),
                        project_id=project_id)
        run_id = b.pop("run_id")
        return _run(service.draft_from_run, project_id, run_id, plan_id=plan_id, **b)

    return router
