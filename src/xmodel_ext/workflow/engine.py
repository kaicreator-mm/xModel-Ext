"""Finite Recipe execution using server-owned, typed native handlers.

The graph never imports a plugin, executes a script, or trusts a caller-supplied
receipt. The application service supplies authenticated inputs and handlers.
"""
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping
from pathlib import Path
import hashlib
import os
import time

from ..contracts import RecipeDefinition, RunSpec, CAPABILITIES, loads, canonical, digest, require, record_identity
from ..contracts.identity import sha256
from .state import StateConflict, verify_task_receipt_artifact
from ..contracts.recipe import Port, compatible, parse_port
from ..contracts.template_graph import (
    ALL_SUCCESS,
    DAG_SCHEMA,
    SUCCESS_OR_EXPLICIT_POLICY_SKIP,
    evaluate_condition as evaluate_template_condition,
    evaluate_task_gate,
    is_policy_skip,
    policy_skip_receipt,
    resolve_join,
    topological_levels,
)


@dataclass(frozen=True, slots=True)
class Value:
    record: Any
    payload: Any = None

    def check(self, port, namespace):
        typ=type(self.record).__name__
        actual=Port((typ,),getattr(self.record,"role",None),getattr(self.record,"view",None))
        require(compatible(actual,port),"runtime port type/role/view mismatch")
        require(getattr(self.record,"namespace",namespace)==namespace,"runtime namespace mismatch")
        # Ensure it is an immutable typed contract, not merely a dict with a claimed type.
        return record_identity(self.record)


@dataclass(frozen=True, slots=True)
class StageResult:
    outputs: dict[str,Value]
    evidence: dict


@dataclass(frozen=True, slots=True)
class CompletedStage:
    """Restored prior stage binding used to skip verified stages on resume.

    input_digest must equal the freshly recomputed stage input digest and
    receipt_digest is the prior persist() receipt identity bound to upstream.
    """
    input_digest: str
    receipt_digest: str
    result: StageResult

    def __post_init__(self):
        sha256(self.input_digest)
        sha256(self.receipt_digest)
        require(isinstance(self.result,StageResult),"completed stage result required")


def _prior_entries(completed):
    if completed is None:
        return {}
    require(isinstance(completed,Mapping),"completed must be a mapping of stage_id to prior entry")
    return dict(completed)


def run_graph(recipe,plan,inputs,handlers,*,check,persist,
              completed=None,verify_completed=None,restore=None,expected_plan_id=None):
    """Execute the validated DAG, resolve exact ports and bind actual output identities.

    persist is the service-owned durable write/receipt commit callback. Failed stages
    never publish outputs to dependents; prior actual results remain available.

    Optional resume: when completed maps stage_id to prior receipt entries, each
    candidate is verified by the mandatory verify_completed(stage_id, entry)
    server callback and restored by restore(stage_id, entry) (or directly if the
    entry is a CompletedStage) into a CompletedStage. Its input_digest must match
    the freshly computed input digest (plan, stage, input identities, parameters
    and upstream receipt digests) and its outputs must pass port/identity checks.
    Skipped stages never invoke handlers or persist, so receipts are never
    duplicate-written. Any verification or binding failure fails closed (raises).
    """
    require(isinstance(recipe,RecipeDefinition) and isinstance(plan,RunSpec) and
            recipe.identity==plan.recipe_digest,"plan/recipe mismatch")
    if expected_plan_id is not None:
        require(isinstance(expected_plan_id,str) and expected_plan_id==plan.identity,
                "expected plan digest mismatch")
    require(callable(check) and callable(persist),"check and persist callbacks required")
    prior=_prior_entries(completed)
    raw=loads(recipe.canonical_json);params=loads(plan.parameters_json)
    require(recipe.resolve_parameters(params)==params,"plan parameters mismatch")
    identity_map=loads(plan.input_identities_json)
    require(set(inputs)==set(raw["inputs"])==set(identity_map),"runtime input set mismatch")
    for key,port in raw["inputs"].items():
        v=inputs[key]
        require(isinstance(v,Value) and v.check(parse_port(port),plan.namespace)==identity_map[key],
                "runtime input identity mismatch")
    stages={s["id"]:s for s in raw["stages"]}
    require(set(prior)<=set(stages),"unknown completed stage")
    if prior:
        require(callable(verify_completed),"verify_completed server callback required to skip completed stages")
        if restore is not None:
            require(callable(restore),"restore must be callable")
    versions=loads(plan.adapter_versions_json)
    caps={s["capability"] for s in stages.values()}
    require(set(versions)==caps and caps<=set(handlers),"native capability unavailable")
    output_values={};receipt_ids={}
    for sid in recipe.order:
        check()
        stage=stages[sid];cap=CAPABILITIES[stage["capability"]]
        resolved={};actual={}
        upstream=[]
        for name,ref in stage["inputs"].items():
            parts=ref.split(".")
            if parts[0]=="input":v=inputs[parts[1]]
            else:
                v=output_values[parts[1]][parts[2]]
                upstream.append(receipt_ids[parts[1]])
            actual[name]=v.check(dict(cap.inputs)[name],plan.namespace)
            resolved[name]=v
        native={k:params[v[6:]] for k,v in stage.get("parameters",{}).items()}
        input_digest=digest({"plan":plan.identity,"stage":stage,"inputs":actual,
                             "parameters":native,"upstream":upstream})
        if sid in prior:
            entry=prior[sid]
            require(verify_completed(sid,entry) is True,"completed stage verification failed")
            restored=restore(sid,entry) if restore is not None else entry
            require(isinstance(restored,CompletedStage),"restore must return CompletedStage")
            require(restored.input_digest==input_digest,"completed stage input digest mismatch")
            sha256(restored.receipt_digest)
            require(type(restored.result.outputs) is dict and
                    set(restored.result.outputs)==set(dict(cap.outputs)),
                    "completed stage output mismatch")
            for name,port in cap.outputs:
                v=restored.result.outputs[name]
                require(isinstance(v,Value),"typed restored output required")
                v.check(port,plan.namespace)
            receipt_ids[sid]=restored.receipt_digest
            output_values[sid]=restored.result.outputs
            continue
        result=handlers[stage["capability"]](sid,resolved,native)
        require(isinstance(result,StageResult) and type(result.evidence) is dict and
                type(result.outputs) is dict and set(result.outputs)==set(dict(cap.outputs)),
                "native output contract mismatch")
        identities={}
        for name,port in cap.outputs:
            v=result.outputs[name]
            require(isinstance(v,Value),"typed native output required")
            identities[name]=v.check(port,plan.namespace)
        check()
        receipt_ids[sid]=persist(sid,input_digest,versions[stage["capability"]],tuple(upstream),identities,result)
        sha256(receipt_ids[sid])
        output_values[sid]=result.outputs
    return output_values


# ---------------------------------------------------------------------------
# R6 template DAG barrier / scheduling primitives (pure views; never grant run admission)
# ---------------------------------------------------------------------------

resolve_template_join = resolve_join


def schedule_template_tasks(dag, states, *, facts=None):
    """Compute next gate actions for expanded template DAG nodes given known states.

    Pure scheduler view for durable execution callers (06A): it never invokes
    handlers or mutates ``states``. Human tasks await human action (``AWAIT_HUMAN`` /
    PAUSED), external tasks enter handoff / ``WAITING_EXTERNAL`` and release leases,
    and only capability/selection tasks appear in ``ready`` (still requiring
    explicit plan approval and preflight at the service layer).
    """
    require(isinstance(dag, Mapping) and dag.get("schema") == DAG_SCHEMA,
            "compiled template DAG required")
    require(isinstance(states, Mapping), "states must be a mapping of node_id to state/outcome")
    facts = {} if facts is None else facts
    tasks = {}
    ready, human_pending, external_waiting, policy_skipped, blocked = [], [], [], [], []
    dependencies = dag.get("dependencies", {})
    for node in dag.get("nodes", []):
        nid = node["id"]
        cur = states.get(nid)
        cur_st, _ = _template_state_status(cur)
        if cur_st in {"SUCCEEDED", "FAILED", "CANCELLED", "SKIPPED"}:
            ps = is_policy_skip(cur)
            dec = {"node": nid, "action": "TERMINAL", "status": cur_st, "ready": False,
                   "policy_skip": ps, "code": "ALREADY_TERMINAL", "reason": "node already terminal in supplied states"}
        elif cur_st in {"RUNNING", "WAITING_EXTERNAL", "READY"}:
            dec = {"node": nid, "action": "IN_FLIGHT", "status": cur_st, "ready": False,
                   "policy_skip": False, "code": "ALREADY_IN_FLIGHT", "reason": "node already active in supplied states"}
        else:
            up = {p: states[p] for p in dependencies.get(nid, []) if p in states}
            gate = evaluate_task_gate(node, up, facts, skippable=node.get("conditional_parents", ()))
            kind = node.get("kind")
            if gate["action"] == "READY":
                if kind == "human":
                    dec = {"node": nid, "action": "AWAIT_HUMAN", "status": "PAUSED",
                           "next_status": "PAUSED", "ready": False, "policy_skip": False,
                           "human_gate": True, "auto_execute": False, "release_lease": True,
                           "seal_cursor": True, "code": "AWAITING_HUMAN",
                           "reason": "human task requires explicit human decision receipt"}
                elif kind == "external":
                    dec = {"node": nid, "action": "EXTERNAL_HANDOFF", "status": "WAITING_EXTERNAL",
                           "next_status": "WAITING_EXTERNAL", "ready": False, "policy_skip": False,
                           "auto_execute": False, "waits_external": True, "auto_accept": False,
                           "release_lease": True, "seal_cursor": True, "code": "EXTERNAL_WAIT",
                           "reason": "publish handoff and wait for external return preview/accept"}
                else:
                    dec = dict(gate)
                    dec.update({"requires_plan_approval": True, "policy_skip": False})
            else:
                dec = gate
        tasks[nid] = dec
        act = dec.get("action")
        if act == "READY" and node.get("kind") not in {"human", "external"}:
            ready.append(nid)
        if act == "AWAIT_HUMAN":
            human_pending.append(nid)
        if dec.get("status") == "WAITING_EXTERNAL" or act == "EXTERNAL_HANDOFF":
            external_waiting.append(nid)
        if dec.get("policy_skip") or is_policy_skip(dec):
            policy_skipped.append(nid)
        if act == "BLOCKED" or dec.get("status") == "BLOCKED":
            blocked.append(nid)
    order = [nid for nid in dag.get("order", []) if nid in tasks]
    for nid in sorted(tasks):
        if nid not in order:
            order.append(nid)
    return {
        "tasks": tasks, "ready": sorted(set(ready)),
        "human_pending": sorted(set(human_pending)),
        "external_waiting": sorted(set(external_waiting)),
        "policy_skipped": sorted(set(policy_skipped)),
        "blocked": sorted(set(blocked)),
        "order": order,
    }


def _template_state_status(value):
    if isinstance(value, str):
        return value.upper(), ""
    if isinstance(value, Mapping):
        return str(value.get("status", "")).upper(), str(value.get("code") or "").upper()
    return "", ""


# ---------------------------------------------------------------------------
# R6 06A durable DAG execution (runs under StateStore/RunSupervisor ownership
# and 07B per-task CPU lease_generation fencing; never starts training or GPU).
# ---------------------------------------------------------------------------

DAG_TASK_TERMINAL_STATES = frozenset({"SUCCEEDED", "SKIPPED", "FAILED", "CANCELLED", "BLOCKED"})
DAG_RUN_TERMINAL_STATES = frozenset({"COMPLETE", "FAILED", "CANCELLED"})


class DagEngineError(RuntimeError):
    pass


class DagRunCancelled(DagEngineError):
    pass


class DagRunPaused(DagEngineError):
    pass


class DagTaskFailed(DagEngineError):
    pass


@dataclass(frozen=True, slots=True)
class TaskContext:
    run_id: str
    task_id: str
    node: dict
    parameters: dict
    inputs: dict
    upstream: dict
    facts: dict
    attempt: int
    plan_digest: str
    run_dir: str
    check: Any


def _scripted_handler(ctx):
    """Declarative CPU engineering handler (pure Python; no code/shell/network/GPU)."""
    p = ctx.parameters
    cfg = p.get("scripted") if isinstance(p.get("scripted"), Mapping) else p
    wait_marker = cfg.get("wait_marker")
    if wait_marker is not None:
        require(isinstance(wait_marker, str) and wait_marker and "/" not in wait_marker and
                "\\" not in wait_marker and ".." not in wait_marker, "invalid wait_marker filename")
        marker = Path(ctx.run_dir) / ("dag-waiting-%s-%d.json" % (ctx.task_id, ctx.attempt))
        marker.write_bytes(canonical({"task_id": ctx.task_id, "attempt": ctx.attempt,
                                     "pid": os.getpid(), "wait_marker": wait_marker}))
        timeout = cfg.get("wait_timeout_seconds", 60.0)
        timeout = float(timeout) if type(timeout) in (int, float) and 0.1 <= float(timeout) <= 600.0 else 60.0
        deadline = time.monotonic() + timeout
        while not (Path(ctx.run_dir) / wait_marker).exists():
            ctx.check()
            if time.monotonic() > deadline:
                raise DagTaskFailed("wait_marker_timeout:" + wait_marker)
            time.sleep(0.02)
    sleep_s = cfg.get("sleep_seconds", 0)
    if type(sleep_s) in (int, float) and sleep_s > 0:
        require(0 < sleep_s <= 30, "sleep_seconds out of bounds")
        end = time.monotonic() + float(sleep_s)
        while time.monotonic() < end:
            ctx.check()
            time.sleep(min(0.02, max(0.001, end - time.monotonic())))
    fail_with = cfg.get("fail_with")
    if fail_with is not None and fail_with is not False:
        label = str(fail_with or "scripted_failure")[:200]
        raise DagTaskFailed(label)
    emit = cfg.get("emit", {})
    require(isinstance(emit, dict), "cpu_scripted emit must be a dict")
    return dict(emit)


def _pass_handler(ctx):
    value = ctx.parameters.get("emit", ctx.parameters.get("value", {"ok": True}))
    return {"value": value, "task_id": ctx.task_id, "upstream_count": len(ctx.upstream)}


def _merge_handler(ctx):
    merged = {}
    for p, u in sorted(ctx.upstream.items()):
        st = str(u.get("status", "")).upper()
        merged[p] = dict(u.get("outputs") or {}) if st == "SUCCEEDED" else {
            "status": st, "policy_skip": bool(u.get("policy_skip", False)),
        }
    return {"merged": merged, "upstream_count": len(merged), "tag": ctx.parameters.get("tag")}


def default_cpu_engineering_handlers():
    """Server-owned allowlisted CPU engineering handlers (no training, no GPU)."""
    return {
        "engineering.pass": _pass_handler,
        "engineering.merge": _merge_handler,
        "engineering.cpu_scripted": _scripted_handler,
    }


def prepare_dag_graph(graph):
    """Validate and normalize a compiled/template DAG view for durable scheduling."""
    require(isinstance(graph, Mapping), "compiled template DAG required")
    if graph.get("schema") is not None:
        require(graph.get("schema") == DAG_SCHEMA, "unsupported compiled DAG schema")
    raw_nodes = graph.get("nodes")
    require(type(raw_nodes) is list and bool(raw_nodes), "DAG nodes required")
    node_map = {}
    for n in raw_nodes:
        require(isinstance(n, Mapping) and isinstance(n.get("id"), str) and bool(n["id"]),
                "DAG node id required")
        require(n["id"] not in node_map, "duplicate DAG node id: " + n["id"])
        node_map[n["id"]] = dict(n)
    raw_deps = graph.get("dependencies")
    deps = {}
    for nid, n in node_map.items():
        if isinstance(raw_deps, Mapping) and nid in raw_deps:
            vals = raw_deps.get(nid) or []
        elif n.get("required_parents") is not None or n.get("conditional_parents") is not None:
            vals = list(n.get("required_parents") or ()) + list(n.get("conditional_parents") or ())
        else:
            vals = n.get("depends_on") or ()
        parsed = []
        cond_from_deps = set()
        for raw_list in (vals, n.get("depends_on") or ()):
            for v in raw_list:
                if isinstance(v, Mapping) and v.get("conditional") is True and \
                        isinstance(v.get("node"), str):
                    cond_from_deps.add(v["node"])
        for v in vals:
            pid = v.get("node") if isinstance(v, Mapping) else v
            require(isinstance(pid, str) and pid in node_map, "dangling DAG dependency: " + str(pid))
            if pid not in parsed:
                parsed.append(pid)
        require(nid not in parsed, "self dependency not allowed: " + nid)
        deps[nid] = sorted(parsed)
        cond_from_deps = sorted(set(cond_from_deps) & set(deps[nid]))
        if n.get("conditional_parents") is None and n.get("required_parents") is None:
            n["conditional_parents"] = sorted(cond_from_deps)
            n["required_parents"] = sorted(set(deps[nid]) - set(cond_from_deps))
        elif n.get("conditional_parents") is None:
            n["conditional_parents"] = sorted(set(deps[nid]) - set(n.get("required_parents") or ()))
        elif n.get("required_parents") is None:
            n["required_parents"] = sorted(set(deps[nid]) - set(n.get("conditional_parents") or ()))
    order, _ = topological_levels(sorted(node_map), deps)
    g_digest = digest({
        "schema": DAG_SCHEMA,
        "nodes": [node_map[nid] for nid in sorted(node_map)],
        "dependencies": deps,
        "edges": list(graph.get("edges") or []),
    })
    return {
        "schema": DAG_SCHEMA, "nodes": [node_map[nid] for nid in order],
        "node_map": node_map, "dependencies": deps, "order": order,
        "graph_digest": g_digest,
    }


def dag_task_job_id(run_id, task_id, attempt=1):
    require(type(attempt) is int and attempt >= 1, "invalid attempt number for job id")
    return "dj" + digest({"r6-06a-task-job": True, "run_id": run_id,
                          "task_id": task_id, "attempt": int(attempt)})[:40]


def dag_task_input_digest(prepared, task_id, outcomes):
    deps = prepared["dependencies"].get(task_id, [])
    up = []
    for p in deps:
        o = outcomes.get(p) or {}
        up.append({"parent": p, "receipt_digest": o.get("receipt_digest"),
                   "policy_skip": bool(o.get("policy_skip"))})
    return digest({"graph_digest": prepared["graph_digest"], "task_id": task_id, "upstream": up})


def _receipt_verifier(run_dir, run_id, plan_id, task_id):
    def verify(receipt):
        return verify_dag_task_receipt(run_dir, run_id, plan_id, task_id, receipt)
    return verify


def verify_dag_task_receipt(run_dir, run_id, plan_id, task_id, receipt):
    return verify_task_receipt_artifact(run_dir, run_id, plan_id, task_id, receipt)


def build_external_task_receipt(*, run_id, plan_id, plan_digest, graph_digest, task_id,
                                input_digest, upstream_receipt_digests, outputs, source,
                                handoff_id=None, manifest_digest=None, actor=None,
                                worker_generation=None):
    require(source in ("external_return", "human_decision"), "invalid external source")
    require(isinstance(outputs, dict), "external outputs must be a dict")
    canonical(outputs)
    art = {"return_digest": digest(outputs)}
    if manifest_digest is not None:
        sha256(manifest_digest)
        art["manifest_digest"] = manifest_digest
    if handoff_id is not None:
        art["handoff_id"] = handoff_id
    return {
        "format": "r6-06a-task-receipt-v1", "run_id": run_id, "plan_id": plan_id,
        "plan_digest": plan_digest, "graph_digest": graph_digest,
        "task_id": task_id, "stage_id": task_id, "status": "SUCCEEDED",
        "source": source, "handler": "external_return" if source == "external_return" else "human_decision",
        "input_digest": input_digest,
        "upstream_receipt_digests": list(upstream_receipt_digests or ()),
        "outputs": outputs, "output_digest": digest(outputs),
        "worker_generation": worker_generation, "actor": actor,
        "artifact": art, "cpu_engineering": False, "native_training": False,
        "training_authorized": False, "candidate_only": True,
    }


def _deep_merge(base, extra):
    out = dict(base or {})
    for k, v in (extra or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _outcomes_from_tasks(tasks_list):
    outcomes = {}
    for t in tasks_list:
        tid = t["task_id"]
        st = t.get("status") or "PENDING"
        if st == "SKIPPED":
            raw = t.get("output")
            if isinstance(raw, Mapping) and is_policy_skip(raw):
                d = dict(raw)
            else:
                d = policy_skip_receipt(tid, t.get("skip_reason") or "policy_skip")
            d["receipt_digest"] = t.get("receipt_digest") or digest(d)
            outcomes[tid] = d
        elif st == "SUCCEEDED":
            raw = t.get("output")
            outputs = raw.get("outputs") if isinstance(raw, Mapping) else None
            outcomes[tid] = {"status": "SUCCEEDED", "receipt_digest": t.get("receipt_digest"),
                             "outputs": outputs if isinstance(outputs, dict) else {}}
        elif st == "BLOCKED":
            raw = t.get("output")
            code = raw.get("code") if isinstance(raw, Mapping) else None
            outcomes[tid] = {"status": "BLOCKED", "code": code or "BLOCKED"}
        else:
            outcomes[tid] = {"status": st, "code": t.get("wait_reason") or ""}
    return outcomes


def _resolve_task_handler(node, handlers, handler_bindings):
    cap = node.get("capability")
    hb = handler_bindings or {}
    name = hb.get(node["id"]) or (hb.get(cap) if cap is not None else None)
    if name is None and cap in handlers:
        name = cap
    if name is None:
        return None, None
    fn = handlers.get(name)
    return str(name), (fn if callable(fn) else None)


def _safe_lease_release(lm, job_id, owner, generation, state, reason, resume_ref=None):
    try:
        lm.release(job_id, owner, generation, state=state, reason=reason, resume_ref=resume_ref)
    except Exception:
        pass


def _acquire_task_cpu_lease(store, job_id, project_id, run_id, owner, ttl_seconds, resume_ref):
    """Acquire a 07B CPU lease, retiring orphaned leases from prior attempts of this run.

    Returns (grant, None) on success or (None, exc) when temporarily unavailable
    (LeaseUnavailable or StateConflict race). Never raises NameError and never
    releases an unrecorded external live holder's lease. Never touches GPU.
    """
    from .leases import LeaseUnavailable
    from .state import StateConflict
    lm = store.leases

    def _read_row():
        with store._db() as db:
            r = db.execute("SELECT state,owner,lease_generation,lease_id,expires_at "
                           "FROM job_queue WHERE job_id=?", (job_id,)).fetchone()
            return dict(r) if r is not None else None

    row = _read_row()
    if row is None:
        lm.enqueue(job_id, project_id, kind="cpu", device_uuid=None, priority=0, depends_on=(),
                   run_id=run_id, confirmed=False,
                   metadata={"dag_run_id": run_id, "job_kind": "dag_task"})
        row = _read_row()

    if row is not None and row["state"] == "RUNNING":
        live = False
        if row.get("lease_id") is not None and row.get("expires_at") is not None:
            with store._db() as db:
                lr = db.execute("SELECT state,expires_at FROM device_leases WHERE lease_id=?",
                                (row["lease_id"],)).fetchone()
            live = (lr is not None and lr["state"] == "ACTIVE" and
                    lr["expires_at"] > store.clock())
        # Is this lease owned by a recorded attempt of THIS DAG run (an orphaned prior
        # attempt after crash/cancel/retry), or by an external holder outside task_attempts?
        att_row = None
        if row.get("lease_generation"):
            with store._db() as db:
                att_row = db.execute(
                    "SELECT status,worker_generation FROM task_attempts "
                    "WHERE run_id=? AND job_id=? AND lease_generation=? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (run_id, job_id, row["lease_generation"])).fetchone()
        if live and att_row is None:
            # External live holder of this job lease: never steal or release it.
            return None, LeaseUnavailable("TASK_LEASE_BUSY",
                                          "task 07B lease held by external live owner",
                                          {"job_id": job_id, "holder_owner": row["owner"]})
        if live and att_row is not None:
            # Prior attempt's orphaned lease of this same DAG run: our worker already
            # holds current runs _owned generation, so this lease cannot commit DAG
            # receipts; retire it cleanly so the new attempt gets a fresh lease.
            try:
                lm.release(job_id, row["owner"], row["lease_generation"],
                           state="INTERRUPTED", reason="prior_attempt_lease_retired")
            except StateConflict:
                try:
                    lm.reconcile()
                except StateConflict:
                    pass
        else:
            try:
                lm.reconcile()
            except StateConflict:
                pass
        row = _read_row()
        if row is not None and row["state"] == "RUNNING":
            return None, LeaseUnavailable("TASK_LEASE_BUSY",
                                          "task 07B lease still RUNNING after reconcile",
                                          {"job_id": job_id})

    st = row["state"] if row is not None else None
    if st in ("INTERRUPTED", "PAUSED", "FAILED", "CANCELLED"):
        try:
            lm.retry(job_id, resume_ref=resume_ref)
        except StateConflict:
            pass
    try:
        grant = lm.acquire(job_id, owner=owner, ttl_seconds=ttl_seconds,
                           approve_gpu=False, resume_ref=resume_ref)
        return grant, None
    except (LeaseUnavailable, StateConflict) as exc:
        return None, exc


def run_dag_graph(graph, *, store, run_id, owner, generation, run_dir,
                  handlers=None, handler_bindings=None, facts=None,
                  expected_plan_id=None, lease_ttl=60, check=None, fault_hook=None,
                  active=None, max_passes=None):
    """Execute a durable DAG under existing StateStore worker ownership.

    - Committed SUCCEEDED/SKIPPED tasks are restored from durable receipts and never
      re-executed (verified against run_dir files and policy_skip receipts).
    - Branch independence: task failure/skip/external wait updates only that task's
      downstream gate; independent branches continue in the same or later passes.
    - Cancel/pause/stale fencing: cancel_requested wins task commits transactionally;
      parks/finishes release run lease and seal cursor; external return acceptance or
      human decision can complete a parked run atomically.
    - handlers maps server-owned handler names to callables(ctx)->dict outputs.
      handler_bindings maps task_id or capability to an allowlisted handler name.
    """
    from .state import StateConflict
    from .leases import LeaseUnavailable

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    require(type(lease_ttl) is int and 1 <= lease_ttl <= 3600, "invalid lease ttl")
    dag_meta = store.dag_run(run_id)
    plan_digest = dag_meta["plan_digest"]
    prepared = prepare_dag_graph(graph if graph is not None else dag_meta["graph"])
    require(prepared["graph_digest"] == dag_meta["graph_digest"],
            "DAG graph digest mismatch with persisted dag_run")
    rrow = store.run(run_id)
    runs_plan_id = expected_plan_id or rrow["plan_id"]
    project_id = dag_meta["project_id"]
    handlers = default_cpu_engineering_handlers() if handlers is None else handlers
    hb = dict(handler_bindings if handler_bindings is not None
              else (dag_meta.get("options") or {}).get("handler_bindings") or {})
    param_defaults = {}
    raw_gparams = (dag_meta.get("graph") or {}).get("parameters")
    if isinstance(raw_gparams, Mapping):
        for k, v in raw_gparams.items():
            if type(v) in (int, float, str, bool):
                param_defaults[k] = v
    facts_base = _deep_merge({"param": param_defaults}, dag_meta.get("facts") or {})
    facts_base = _deep_merge(facts_base, facts or {})
    node_total = len(prepared["nodes"])
    if max_passes is None:
        max_passes = max(200, node_total * node_total + 50)
    lm = store.leases
    lease_loss_counts = {}

    def _control_check():
        if store.cancelled(run_id, owner, generation):
            raise DagRunCancelled("cancel requested")
        if store.dag_pause_requested(run_id):
            raise DagRunPaused("pause requested")
        if check is not None:
            check()

    def _facts(outcomes):
        f = _deep_merge(facts_base, {})
        f.setdefault("upstream", {tid: {"status": o.get("status"),
                                        "policy_skip": bool(o.get("policy_skip"))}
                                  for tid, o in outcomes.items()})
        return f

    def _cursor(tasks_list, extra=None):
        c = {"run_id": run_id, "plan_digest": plan_digest,
             "graph_digest": prepared["graph_digest"], "generation": int(generation),
             "task_states": {t["task_id"]: t["status"] for t in tasks_list}}
        if extra:
            c.update(extra)
        return c

    def _summary(state, detail=""):
        tasks_list = store.dag_tasks(run_id)
        counts = {}
        for t in tasks_list:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
        dr = store.dag_run(run_id)
        cur = dr.get("cursor")
        if cur is None:
            cur = _cursor(tasks_list)
        return {
            "run_id": run_id, "plan_digest": plan_digest, "graph_digest": prepared["graph_digest"],
            "state": state, "outcome": dr.get("outcome"),
            "terminal": state in DAG_RUN_TERMINAL_STATES,
            "parked": state in ("PAUSED", "WAITING_EXTERNAL"),
            "tasks": {t["task_id"]: t["status"] for t in tasks_list},
            "counts": counts, "cursor": cur, "detail": detail,
            "training_authorized": False, "gpu_allocated": False,
        }

    def _still_owned():
        try:
            r = store.run(run_id)
        except Exception:
            return False
        return (r["state"] == "RUNNING" and r["owner"] == owner and
                r["generation"] == generation and r["expires"] is not None and
                r["expires"] > store.clock())

    def _run_one_attempt(node, outcomes, next_attempt):
        tid = node["id"]
        hname, hfn = _resolve_task_handler(node, handlers, hb)
        if hfn is None:
            return "held", None
        deps = prepared["dependencies"].get(tid, [])
        input_digest = dag_task_input_digest(prepared, tid, outcomes)
        # Base candidate is deterministic per (run, task, next_attempt). A live RUNNING
        # holder on that slot means real contention -> use it and WAIT (never hop around
        # a busy queue). Only terminal SUCCEEDED rows left by non-attempt external holders
        # are skipped so a fresh lease can still be granted cleanly.
        job_id = None
        for offset in range(1000):
            cand = dag_task_job_id(run_id, tid, int(next_attempt) + offset)
            with store._db() as db:
                existing = db.execute("SELECT state FROM job_queue WHERE job_id=?",
                                      (cand,)).fetchone()
            if existing is None or existing["state"] not in ("SUCCEEDED", "COMPLETE"):
                job_id = cand
                break
            with store._db() as db:
                own_att = db.execute("SELECT 1 FROM task_attempts WHERE job_id=? LIMIT 1",
                                     (cand,)).fetchone()
            if own_att is None:
                continue
            job_id = cand
            break
        if job_id is None:
            raise StateConflict("unable to allocate fresh 07B task job id")
        resume_ref = {"dag_task": tid, "run_id": run_id, "input_digest": input_digest}
        grant, lerr = _acquire_task_cpu_lease(store, job_id, project_id, run_id, owner,
                                              lease_ttl, resume_ref)
        if grant is None:
            code = getattr(lerr, "code", None) or "TASK_LEASE_UNAVAILABLE"
            store.note_dag_task_wait(run_id, owner, generation, tid, str(code)[:80],
                                     str(lerr)[:200], expected_plan_id=runs_plan_id)
            return "held", None

        att = store.begin_dag_attempt(
            run_id, owner, generation, tid, job_id=job_id, lease_generation=grant.generation,
            lease_id=grant.lease_id, lease_owner=owner, input_digest=input_digest,
            expires_at=grant.expires_at, resource_kind="cpu", expected_plan_id=runs_plan_id)
        attempt_id = att["attempt_id"]
        attempt_no = int(att["attempt"])
        if isinstance(active, dict):
            active["stage"] = tid

        def ctx_check():
            if hb_loop.lost is not None:
                raise StateConflict("07B task lease heartbeat lost")
            _control_check()

        try:
            with lm.maintain_lease(job_id, owner, grant.generation, ttl_seconds=lease_ttl,
                                   verify_process=False) as hb_loop:
                ctx = TaskContext(
                    run_id=run_id, task_id=tid, node=dict(node),
                    parameters=dict(node.get("parameters") or {}),
                    inputs=dict(node.get("inputs") or node.get("bound_inputs") or {}),
                    upstream={p: dict(outcomes.get(p) or {"status": "PENDING"}) for p in deps},
                    facts=_facts(outcomes), attempt=attempt_no, plan_digest=plan_digest,
                    run_dir=str(run_dir), check=ctx_check)
                line = canonical({"task_id": tid, "attempt": attempt_no, "handler": hname,
                                  "pid": os.getpid(), "input_digest": input_digest}) + b"\n"
                with (run_dir / "dag-handler-calls.jsonl").open("ab") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
                if fault_hook is not None:
                    fault_hook("in_handler", {"task_id": tid, "attempt": attempt_no, "ctx": ctx})
                outputs = hfn(ctx)
                require(isinstance(outputs, dict), "CPU handler must return a dict output object")
                canonical(outputs)
                ctx_check()
        except DagRunCancelled:
            try:
                store.abort_dag_attempt(run_id, owner, generation, attempt_id,
                                        attempt_status="CANCELLED", task_status="CANCELLED",
                                        detail="cancel requested")
            except StateConflict:
                pass
            _safe_lease_release(lm, job_id, owner, grant.generation, "CANCELLED", "cancelled")
            raise
        except DagRunPaused:
            try:
                store.abort_dag_attempt(run_id, owner, generation, attempt_id,
                                        attempt_status="INTERRUPTED", task_status="PAUSED",
                                        detail="pause requested")
            except StateConflict:
                pass
            _safe_lease_release(lm, job_id, owner, grant.generation, "PAUSED",
                                "pause_requested", resume_ref=resume_ref)
            raise
        except StateConflict:
            if _still_owned():
                # 07B task lease lost/expired while runs lease is still held: never write
                # FAILED/CANCELLED via worker self-report; clean only provably stale leases
                # via the lease-verifying reconciler and retry in a new attempt next pass.
                store.reconcile_dag_attempts(run_id)
                _safe_lease_release(lm, job_id, owner, grant.generation, "INTERRUPTED",
                                    "task_lease_lost")
                return "lease_lost", None
            _safe_lease_release(lm, job_id, owner, grant.generation, "INTERRUPTED",
                                "worker_ownership_lost")
            raise
        except Exception as exc:
            try:
                store.fail_dag_task(run_id, owner, generation, tid, attempt_id,
                                    type(exc).__name__, str(exc) or type(exc).__name__,
                                    expected_plan_id=runs_plan_id)
            except StateConflict:
                _control_check()
                if _still_owned():
                    store.reconcile_dag_attempts(run_id)
                    t_now = next((x for x in store.dag_tasks(run_id) if x["task_id"] == tid), None)
                    if t_now is None or t_now["status"] != "RUNNING":
                        lease_loss_counts[tid] = lease_loss_counts.get(tid, 0) + 1
                        return ("lease_lost", None) if lease_loss_counts[tid] < 3 else ("held", None)
                raise
            _safe_lease_release(lm, job_id, owner, grant.generation, "FAILED", "task_failed")
            return "failed", {"error_type": type(exc).__name__, "reason": str(exc)[:300]}

        try:
            up_receipts = [outcomes[p]["receipt_digest"] for p in deps
                           if (outcomes.get(p) or {}).get("receipt_digest")]
            art_dir = run_dir / "dag-artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            staging = run_dir / "staging"
            staging.mkdir(parents=True, exist_ok=True)
            art_body = {
                "format": "r6-06a-dag-task-artifact-v1", "run_id": run_id, "plan_id": runs_plan_id,
                "plan_digest": plan_digest, "graph_digest": prepared["graph_digest"],
                "task_id": tid, "attempt": attempt_no, "handler": hname,
                "original_capability": node.get("capability"), "input_digest": input_digest,
                "upstream_receipt_digests": up_receipts, "outputs": outputs,
                "cpu_engineering": True, "native_training": False, "training_authorized": False,
            }
            art_raw = canonical(art_body)
            tmp_path = staging / (attempt_id + ".tmp")
            with tmp_path.open("xb") as f:
                f.write(art_raw)
                f.flush()
                os.fsync(f.fileno())
            art_path = art_dir / (attempt_id + ".json")
            os.rename(tmp_path, art_path)
            rel_art = art_path.relative_to(run_dir).as_posix()
            receipt = {
                "format": "r6-06a-task-receipt-v1", "run_id": run_id, "plan_id": runs_plan_id,
                "plan_digest": plan_digest, "graph_digest": prepared["graph_digest"],
                "task_id": tid, "stage_id": tid, "attempt": attempt_no, "status": "SUCCEEDED",
                "source": "cpu_handler", "handler": hname, "capability": node.get("capability"),
                "input_digest": input_digest, "upstream_receipt_digests": up_receipts,
                "outputs": outputs, "output_digest": digest(outputs),
                "lease_generation": grant.generation, "worker_generation": int(generation),
                "artifact": {"path": rel_art, "sha256": hashlib.sha256(art_raw).hexdigest(),
                             "bytes": len(art_raw)},
                "cpu_engineering": True, "native_training": False, "training_authorized": False,
            }
            verify_fn = _receipt_verifier(run_dir, run_id, runs_plan_id, tid)
            if fault_hook is not None:
                fault_hook("before_lease_commit", {"task_id": tid, "attempt": attempt_no,
                                                  "receipt": receipt})
            try:
                lm.commit_stage(job_id, owner, grant.generation, tid, receipt,
                                verify_artifact=verify_fn, resume_ref=resume_ref)
            except StateConflict:
                if _still_owned():
                    store.reconcile_dag_attempts(run_id)
                    _safe_lease_release(lm, job_id, owner, grant.generation, "INTERRUPTED",
                                        "task_lease_lost")
                    return "lease_lost", None
                raise
            if fault_hook is not None:
                fault_hook("before_commit", {"task_id": tid, "attempt": attempt_no,
                                            "receipt": receipt})
            try:
                res = store.commit_dag_task(run_id, owner, generation, tid, receipt,
                                            attempt_id=attempt_id, verify_artifact=verify_fn,
                                            expected_plan_id=runs_plan_id)
            except StateConflict:
                _safe_lease_release(lm, job_id, owner, grant.generation, "CANCELLED",
                                    "commit_refused")
                _control_check()
                raise
            if fault_hook is not None:
                fault_hook("after_commit", {"task_id": tid, "attempt": attempt_no,
                                           "receipt_digest": res["receipt_digest"]})
            _safe_lease_release(lm, job_id, owner, grant.generation, "SUCCEEDED",
                                "task_committed",
                                resume_ref={"dag_task": tid, "receipt_digest": res["receipt_digest"]})
            return "succeeded", {**res, "outputs": outputs}
        except (DagRunCancelled, DagRunPaused):
            raise
        except StateConflict:
            _control_check()
            raise

    settled_ids_skip = {"SUCCEEDED", "SKIPPED", "FAILED", "CANCELLED", "BLOCKED"}
    try:
        # Verify every SUCCEEDED task's committed receipt AND on-disk artifact via
        # verify_dag_task_receipt before treating it as restorable. Missing/tampered
        # artifacts are failed closed (never silently skipped into COMPLETE).
        prior_receipts = store.dag_stage_receipts(run_id)
        for t in store.dag_tasks(run_id):
            if t["status"] != "SUCCEEDED":
                continue
            tid = t["task_id"]
            rc = prior_receipts.get(tid)
            ok = (rc is not None and t.get("receipt_digest") is not None and
                  digest(rc) == t["receipt_digest"] and
                  verify_dag_task_receipt(run_dir, run_id, runs_plan_id, tid, rc))
            if not ok:
                store.mark_dag_receipt_invalid(
                    run_id, owner, generation, tid,
                    "committed task artifact missing/corrupt or receipt digest mismatch",
                    expected_plan_id=runs_plan_id)

        for _pass in range(max_passes):
            store.reconcile_dag_attempts(run_id, include_live=True)
            tasks_list = store.dag_tasks(run_id)
            by_id = {t["task_id"]: t for t in tasks_list}
            outcomes = _outcomes_from_tasks(tasks_list)
            changed = False
            for node in prepared["nodes"]:
                _control_check()
                nid = node["id"]
                cur_st = by_id[nid]["status"]
                if cur_st in settled_ids_skip or cur_st in ("RUNNING", "WAITING_EXTERNAL", "PAUSED"):
                    continue
                deps = prepared["dependencies"].get(nid, [])
                up = {p: outcomes.get(p, {"status": "PENDING"}) for p in deps}
                try:
                    gate = evaluate_task_gate(node, up, _facts(outcomes),
                                              skippable=node.get("conditional_parents") or ())
                except (StateConflict, DagRunCancelled, DagRunPaused):
                    raise
                except Exception as exc:
                    # Isolate condition/type evaluation errors to the affected task only:
                    # mark task FAILED with an auditable event (no fake attempt), let its
                    # own downstream BLOCK via normal gate events, keep unrelated branches
                    # running, and allow explicit retry after fixing facts.
                    store.fail_dag_gate_error(
                        run_id, owner, generation, nid, type(exc).__name__,
                        str(exc) or type(exc).__name__, expected_plan_id=runs_plan_id)
                    by_id[nid].update({"status": "FAILED"})
                    outcomes[nid] = {"status": "FAILED"}
                    changed = True
                    continue
                blocked_parents = sorted(p for p in deps if (outcomes.get(p) or {}).get("status") == "BLOCKED")
                if blocked_parents and (gate.get("action") == "POLICY_SKIP" or
                                        gate.get("action") == "READY" or
                                        gate.get("action") == "BLOCKED"):
                    # Transitive upstream block is never masked as a local policy skip
                    # or bypassed to READY by an unrelated node predicate.
                    gate = {"node": nid, "action": "BLOCKED", "status": "BLOCKED", "ready": False,
                            "policy_skip": False, "code": "UPSTREAM_BLOCKED",
                            "reason": "upstream branch blocked: " + ",".join(blocked_parents)}
                act = gate.get("action")
                if act == "POLICY_SKIP" or (gate.get("status") == "SKIPPED" and is_policy_skip(gate)):
                    sr = policy_skip_receipt(nid, gate.get("reason") or "policy_skip",
                                             policy_digest=prepared["graph_digest"])
                    sr["input_digest"] = dag_task_input_digest(prepared, nid, outcomes)
                    sr["plan_digest"] = plan_digest
                    rd = digest(sr)
                    store.skip_dag_task(run_id, owner, generation, nid, sr,
                                        expected_plan_id=runs_plan_id)
                    by_id[nid].update({"status": "SKIPPED", "receipt_digest": rd, "output": sr})
                    outcomes[nid] = {**sr, "receipt_digest": rd}
                    changed = True
                elif act == "BLOCKED" or gate.get("status") == "BLOCKED":
                    code = str(gate.get("code") or "BLOCKED")[:80]
                    reason = str(gate.get("reason") or "upstream dependency not satisfied")[:300]
                    store.block_dag_task(run_id, owner, generation, nid, code, reason,
                                         expected_plan_id=runs_plan_id)
                    by_id[nid].update({"status": "BLOCKED"})
                    outcomes[nid] = {"status": "BLOCKED", "code": code}
                    changed = True
                elif act == "WAIT" or not gate.get("ready"):
                    code = gate.get("code") or "UPSTREAM_PENDING"
                    store.note_dag_task_wait(run_id, owner, generation, nid, code,
                                             gate.get("reason"), expected_plan_id=runs_plan_id)
                    outcomes[nid] = {"status": "PENDING", "code": code}
                else:
                    kind = node.get("kind") or "capability"
                    if kind == "external" or node.get("executor") == "external" or \
                            node.get("task_mode") == "external_handoff":
                        handoff_id = digest({"r6-06a-handoff-id": True, "run_id": run_id,
                                             "task_id": nid,
                                             "attempt": int(by_id[nid]["attempt"]) + 1})[:32]
                        hcursor = _cursor(tasks_list, {
                            "task_id": nid, "handoff_id": handoff_id,
                            "input_refs": node.get("input_refs") if node.get("input_refs") is not None
                                else node.get("inputs"),
                            "handoff_contract": node.get("handoff"),
                            "upstream_receipts": {p: outcomes[p]["receipt_digest"] for p in deps
                                                  if (outcomes.get(p) or {}).get("receipt_digest")},
                        })
                        store.enter_dag_external_wait(run_id, owner, generation, nid,
                                                      handoff_id=handoff_id, cursor=hcursor,
                                                      expected_plan_id=runs_plan_id)
                        by_id[nid].update({"status": "WAITING_EXTERNAL", "handoff_id": handoff_id})
                        outcomes[nid] = {"status": "WAITING_EXTERNAL"}
                        changed = True
                    elif kind == "human" or node.get("human_gate") is True or \
                            node.get("task_mode") == "human_gate":
                        store.enter_dag_human_pause(run_id, owner, generation, nid,
                                                    cursor=_cursor(tasks_list),
                                                    expected_plan_id=runs_plan_id)
                        by_id[nid].update({"status": "PAUSED", "human_gate": 1})
                        outcomes[nid] = {"status": "PAUSED"}
                        changed = True
                    else:
                        hname, hfn = _resolve_task_handler(node, handlers, hb)
                        if hfn is None:
                            # P1-02: a ready task without any bound handler fails fast with an
                            # auditable event; its dependents BLOCK through the normal gate and
                            # the run ends FAILED instead of parking forever in NO_CPU_HANDLER.
                            store.fail_dag_gate_error(
                                run_id, owner, generation, nid, "NoHandlerBound",
                                "NO_CPU_HANDLER: no server handler bound for capability " +
                                str(node.get("capability") or nid) + "; training/GPU not auto-started",
                                expected_plan_id=runs_plan_id, code="NO_CPU_HANDLER", origin="handler")
                            by_id[nid].update({"status": "FAILED"})
                            outcomes[nid] = {"status": "FAILED", "code": "NO_CPU_HANDLER"}
                            changed = True
                            continue
                        if lease_loss_counts.get(nid, 0) >= 3:
                            store.note_dag_task_wait(run_id, owner, generation, nid,
                                                     "TASK_LEASE_UNSTABLE",
                                                     "task lease repeatedly lost; held for resume",
                                                     expected_plan_id=runs_plan_id)
                            outcomes[nid] = {"status": "PENDING", "code": "TASK_LEASE_UNSTABLE"}
                            continue
                        status, info = _run_one_attempt(node, outcomes, int(by_id[nid]["attempt"]) + 1)
                        if status == "succeeded":
                            rd = info["receipt_digest"]
                            by_id[nid].update({"status": "SUCCEEDED", "receipt_digest": rd,
                                               "output": {"outputs": info["outputs"]}})
                            outcomes[nid] = {"status": "SUCCEEDED", "receipt_digest": rd,
                                             "outputs": info["outputs"]}
                            changed = True
                        elif status == "failed":
                            by_id[nid].update({"status": "FAILED"})
                            outcomes[nid] = {"status": "FAILED"}
                            changed = True
                        elif status == "lease_lost":
                            lease_loss_counts[nid] = lease_loss_counts.get(nid, 0) + 1
                            changed = True
                        else:
                            outcomes[nid] = {"status": "PENDING"}
            if not changed:
                break

        _control_check()
        tasks_list = store.dag_tasks(run_id)
        non_settled = [t for t in tasks_list if t["status"] not in settled_ids_skip]
        counts = {}
        for t in tasks_list:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
        cursor = _cursor(tasks_list)
        if not non_settled:
            if store.cancelled(run_id, owner, generation):
                row = store.cancel_owned_dag_run(run_id, owner, generation,
                                                 detail="cancel acknowledged", cursor=cursor)
                return _summary(row["state"], "cancel acknowledged")
            if all(t["status"] in ("SUCCEEDED", "SKIPPED") for t in tasks_list):
                nt = store.build_dag_native_terminal(run_id, generation, run_dir)
                verify_nt = lambda x: store.verify_dag_native_terminal(run_dir, x)
                detail = "DAG complete: %d succeeded, %d policy skipped" % (
                    counts.get("SUCCEEDED", 0), counts.get("SKIPPED", 0))
                row = store.finish_dag_run(run_id, owner, generation, "COMPLETE", detail,
                                           native_terminal=nt, verify_artifact=verify_nt,
                                           expected_plan_id=runs_plan_id, cursor=cursor,
                                           run_dir=run_dir)
                return _summary(row["state"], row.get("detail") or detail)
            detail = "DAG failed: %d failed, %d blocked of %d tasks" % (
                counts.get("FAILED", 0), counts.get("BLOCKED", 0), len(tasks_list))
            row = store.finish_dag_run(run_id, owner, generation, "FAILED", detail,
                                       expected_plan_id=runs_plan_id, cursor=cursor,
                                       run_dir=run_dir)
            return _summary(row["state"], row.get("detail") or detail)

        if counts.get("WAITING_EXTERNAL"):
            target, reason = "WAITING_EXTERNAL", "EXTERNAL_HANDOFF"
            detail = "waiting for external handoff returns"
        else:
            target = "PAUSED"
            human_paused = any(t["status"] == "PAUSED" and t.get("human_gate") for t in tasks_list)
            reason = "HUMAN_GATE" if human_paused else (
                "CONDITION_FACT_MISSING" if any(t.get("wait_reason") == "CONDITION_FACT_MISSING"
                                                for t in tasks_list) else "TASKS_HELD")
            detail = "run parked with held or paused tasks"
        try:
            row = store.park_dag_run(run_id, owner, generation, target, detail,
                                     cursor=cursor, park_reason=reason,
                                     expected_plan_id=runs_plan_id)
            return _summary(row["state"], detail)
        except StateConflict:
            cur = store.run(run_id)
            if cur["state"] == "RUNNING" and cur["owner"] == owner and \
                    cur["generation"] == generation:
                if cur["cancel_requested"]:
                    raise DagRunCancelled("cancel requested")
                raise
            return _summary(cur["state"], "run state advanced concurrently")
    except DagRunCancelled:
        cursor = _cursor(store.dag_tasks(run_id))
        try:
            row = store.cancel_owned_dag_run(run_id, owner, generation,
                                             detail="cancel acknowledged", cursor=cursor)
        except StateConflict:
            row = store.run(run_id)
        return _summary(row["state"], row.get("detail") or "cancel acknowledged")
    except DagRunPaused:
        cursor = _cursor(store.dag_tasks(run_id))
        try:
            row = store.park_dag_run(run_id, owner, generation, "PAUSED",
                                     "pause acknowledged", cursor=cursor,
                                     park_reason="PAUSE_REQUESTED")
        except StateConflict:
            if store.run(run_id)["cancel_requested"]:
                try:
                    row = store.cancel_owned_dag_run(run_id, owner, generation,
                                                     detail="cancel acknowledged", cursor=cursor)
                except StateConflict:
                    row = store.run(run_id)
            else:
                store.reconcile_dag_attempts(run_id, include_live=True)
                try:
                    row = store.park_dag_run(run_id, owner, generation, "PAUSED",
                                             "pause acknowledged", cursor=cursor,
                                             park_reason="PAUSE_REQUESTED")
                except StateConflict:
                    row = store.run(run_id)
        return _summary(row["state"], row.get("detail") or "pause acknowledged")
    except StateConflict:
        # Concurrent external completion / handoff requeue / newer owner claim: if this
        # worker no longer holds live runs ownership, never escalate to worker failure.
        cur = store.run(run_id)
        if _still_owned():
            raise
        return _summary(cur["state"], "run state advanced concurrently")
