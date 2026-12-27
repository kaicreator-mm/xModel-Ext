"""R6 delta P1-02: execution-path coverage over a plan's whole required subgraph.

A template declares what it needs (capabilities, input ports, conditions); the plan
compiler binds concrete model / dataset / protocol / environment; the server catalog
declares which handler implements which capability and on which backend. ``coverage``
walks the mandatory subgraph and reports, per node, whether a handler exists, whether
its I/O contract matches the declaration, whether its resources are in place and what
to do about it. One matching handler never makes a plan executable: every required
node on the path must be covered.

Nothing here knows R41, Hy-MT3 or a particular GPU. The catalog is keyed by the
capability ids of ``contracts.template_graph.TEMPLATE_CAPABILITIES`` and new
capabilities are added by registering a handler spec, not by editing this walk.
"""
from dataclasses import dataclass

from ..contracts.legacy import ContractError, digest

COVERAGE_SCHEMA = "xmodel.r6.execution-coverage.v1"
READY = "READY"
WAITING_RESOURCE = "WAITING_RESOURCE"
MISSING_IMPLEMENTATION = "MISSING_IMPLEMENTATION"
POLICY_SKIP_EXPECTED = "POLICY_SKIP_EXPECTED"
COVERAGE_STATUSES = frozenset({READY, WAITING_RESOURCE, MISSING_IMPLEMENTATION, POLICY_SKIP_EXPECTED})

REAL = "real"
PLACEHOLDER = "engineering_placeholder"
CPU_ENGINEERING = "cpu_engineering"
NATIVE_HF = "native_hf"
_PLACEHOLDER_PREFIX = "engineering."


@dataclass(frozen=True)
class HandlerSpec:
    """Server-owned declaration of one handler: what it implements and what it needs."""

    capability: str
    handler: str
    backend: str
    kind: str = REAL
    inputs: tuple = ()
    outputs: tuple = ()
    needs_gpu: bool = False
    modes: tuple = (NATIVE_HF,)
    title: str = ""

    def to_dict(self):
        return {"capability": self.capability, "handler": self.handler, "backend": self.backend,
                "kind": self.kind, "inputs": list(self.inputs), "outputs": list(self.outputs),
                "needs_gpu": self.needs_gpu, "modes": list(self.modes), "title": self.title}


def _spec(capability, handler, backend, *, inputs=(), outputs=(), needs_gpu=False, kind=REAL,
          modes=(NATIVE_HF,), title=""):
    return HandlerSpec(capability, handler, backend, kind, tuple(inputs), tuple(outputs),
                       needs_gpu, tuple(modes), title)


def engineering_specs():
    """The three pre-existing CPU engineering placeholders (fixed outputs, never real work)."""
    return (
        _spec("engineering.pass", "engineering.pass", "cpu", kind=PLACEHOLDER, modes=(CPU_ENGINEERING,),
              title="工程占位：原样返回声明值"),
        _spec("engineering.merge", "engineering.merge", "cpu", kind=PLACEHOLDER, modes=(CPU_ENGINEERING,),
              outputs=("merged",), title="工程占位：合并上游输出"),
        _spec("engineering.cpu_scripted", "engineering.cpu_scripted", "cpu", kind=PLACEHOLDER,
              modes=(CPU_ENGINEERING,), outputs=(), title="工程占位：脚本化等待/失败/输出"),
    )


# Server catalog: handler name -> real implementation. Ports are the template contract ports.
HANDLER_CATALOG = {}
for _s in (
    _spec("data.admit_fit", "data.admit_fit", "cpu", inputs=("data",), outputs=("fit", "receipt"),
          title="FIT 训练准入复核（实时校验凭据/分区账本/物理文件）"),
    _spec("model.batch_equivalence", "model.batch_equivalence", "cpu",
          inputs=("model", "data", "protocol"), outputs=("report",),
          title="基线批等价检查（批1 vs 批N 真实生成）并产出基线评测报告"),
    _spec("evaluation.score_candidates", "evaluation.score_candidates", "cpu",
          inputs=("model", "data", "protocol"), outputs=("report",),
          title="候选评测（真实生成 + chrF++）"),
    _spec("model.reload_smoke", "model.reload_smoke", "cpu", inputs=("model", "fit"),
          outputs=("model", "receipt"), title="训练冒烟（隔离输出的真实优化步 + 重载/续训校验）"),
    _spec("training.j_continue", "training.j_continue", "native_hf", inputs=("model", "fit"),
          outputs=("model", "receipt", "report"), needs_gpu=True,
          title="续训 J（真实优化步，续训后评测）"),
    _spec("data.mine_fit_errors", "r41.d1.mine_fit_errors", "cpu", inputs=("fit", "selection"),
          outputs=("fit", "pairs"), title="挖掘 FIT 错误并构造偏好对"),
    _spec("training.preference_pair", "r41.d2.preference_pair", "cpu", inputs=("data", "model"),
          outputs=("model", "report"), title="偏好对训练（CPO/SimPO）"),
    _spec("selection.winner", "selection.winner", "cpu", inputs=("reference", "candidate", "protocol"),
          outputs=("decision",), title="候选选择（可追溯归因：数据增益/净收益/剂量）"),
    _spec("model.merge_quantize", "model.merge_quantize", "cpu", inputs=("selection",),
          outputs=("artifact", "receipt"), title="合并/量化胜出候选并做回归验证、登记模型"),
):
    HANDLER_CATALOG[_s.handler] = _s
for _s in engineering_specs():
    HANDLER_CATALOG[_s.handler] = _s

# Capability -> default real handler (the handler named after its capability).
DEFAULT_HANDLERS = {s.capability: s.handler for s in HANDLER_CATALOG.values() if s.kind == REAL}
GPU_CAPABILITIES = {s.capability for s in HANDLER_CATALOG.values() if s.needs_gpu}


def handler_names_for_mode(execution_mode, registered_native=()):
    """Handler names a worker really holds in ``execution_mode`` (mirrors the worker build)."""
    if execution_mode == NATIVE_HF:
        return frozenset(registered_native) | frozenset(DEFAULT_HANDLERS.values())
    return frozenset(s.handler for s in engineering_specs())


def spec_for(handler):
    """Catalog spec for a handler name, or a generic real spec for server-registered extras."""
    if handler is None:
        return None
    spec = HANDLER_CATALOG.get(handler)
    if spec is not None:
        return spec
    placeholder = isinstance(handler, str) and handler.startswith(_PLACEHOLDER_PREFIX)
    return HandlerSpec(handler, handler, "cpu" if placeholder else NATIVE_HF,
                       PLACEHOLDER if placeholder else REAL, title="服务端注册的扩展 handler")


def register_handler_spec(spec):
    """Server-side extension point: declare a new real handler for a capability."""
    if not isinstance(spec, HandlerSpec) or not spec.capability or not spec.handler:
        raise ValueError("HandlerSpec with capability and handler required")
    if spec.kind == REAL and not spec.outputs:
        raise ValueError("real handlers must declare their outputs (I/O contract cannot be verified otherwise)")
    HANDLER_CATALOG[spec.handler] = spec
    if spec.kind == REAL:
        DEFAULT_HANDLERS[spec.capability] = spec.handler
        if spec.needs_gpu:
            GPU_CAPABILITIES.add(spec.capability)
    return spec


def _node_parents(node):
    out = []
    for v in (node.get("depends_on") or node.get("required_parents") or ()):
        pid = v.get("node") if isinstance(v, dict) else v
        if isinstance(pid, str) and pid not in out:
            out.append(pid)
    for pid in (node.get("conditional_parents") or ()):
        if pid not in out:
            out.append(pid)
    return out


def _conditional_parents(node):
    cond = set(node.get("conditional_parents") or ())
    for v in node.get("depends_on") or ():
        if isinstance(v, dict) and v.get("conditional") is True and isinstance(v.get("node"), str):
            cond.add(v["node"])
    return cond


def required_subgraph(nodes):
    """Split node ids into the mandatory closure and the optional (conditional-only) rest.

    The mandatory closure starts from the graph's sink nodes and walks parents over
    non-conditional edges only. A node reachable only through a
    conditional edge (an optional dose arm, a fact-gated branch feeding a tolerant
    join) is optional: a missing handler there must not block the plan, but is reported.
    """
    node_map = {n["id"]: n for n in nodes}
    cond_edges = {(n["id"], p) for n in nodes for p in _conditional_parents(n)}
    dependents = {nid: [] for nid in node_map}
    for n in nodes:
        for p in _node_parents(n):
            if p in node_map:
                dependents[p].append(n["id"])
    mandatory = set()
    stack = [nid for nid, deps in dependents.items() if not deps]
    while stack:
        nid = stack.pop()
        if nid in mandatory:
            continue
        mandatory.add(nid)
        for p in _node_parents(node_map[nid]):
            if p in node_map and (nid, p) not in cond_edges:
                stack.append(p)
    return sorted(mandatory), sorted(set(node_map) - mandatory)


def _condition_state(node, facts):
    """``(state, missing_facts)``: True / False when the node condition is decidable from
    ``facts``; ``(None, [...])`` with the facts the condition needs when it is not."""
    cond = node.get("condition")
    if not cond:
        return None, []
    from ..contracts.template_graph import ConditionFactMissing, evaluate_condition
    try:
        return bool(evaluate_condition(cond, facts or {})), []
    except ConditionFactMissing as exc:
        return None, [str(getattr(exc, "fact", exc))]
    except (ContractError, ValueError, KeyError, TypeError):
        return None, ["?"]


def _port_types(node, port):
    spec = (node.get("input_ports") or {}).get(port)
    if isinstance(spec, dict):
        t = spec.get("type", spec.get("types"))
        return {t} if isinstance(t, str) else set(t or ())
    return set()


def _issue(code, message, resolution):
    return {"code": code, "message": message, "resolution": resolution}


_RES = {
    "NO_HANDLER": "能力 {capability} 没有可用的服务端 handler：请在服务端注册/启用该能力的 handler，或改用只声明已支持能力的模板。",
    "HANDLER_NOT_AVAILABLE": "handler {handler} 在 {mode} 模式不可用：切换到提供该 handler 的执行模式，或显式绑定工程 handler 做工程回放（不代表真实执行）。",
    "IO_CONTRACT_INPUT_MISSING": "handler {handler} 需要输入端口 {ports}，但模板未声明：更新模板端口声明或 handler。",
    "IO_CONTRACT_OUTPUT_MISSING": "模板声明输出端口 {ports}，但 handler {handler} 不产出：更新 handler 或模板端口声明。",
    "UPSTREAM_OUTPUT_UNAVAILABLE": "上游节点 {parent} 的 handler 不产出 {port}：修正上游 handler 或输入引用。",
    "MODEL_UNBOUND": "为输入槽 {slot} 绑定一个已登记的模型。",
    "DATASET_UNBOUND": "为输入槽 {slot} 绑定数据集视图。",
    "PROTOCOL_UNBOUND": "为输入槽 {slot} 绑定评测协议。",
    "FIT_NOT_ADMITTED": "FIT 视图未完成训练准入（{reasons}）：完成外部准入并在派发时提供凭据。",
    "ENVIRONMENT_SNAPSHOT_STALE": "环境能力快照缺失或过期：重新探测并绑定环境。",
    "CONDITION_FACT_MISSING": "条件分支需要事实 {facts} 才能判定本次是否执行：派发时在 facts 中提供"
                              "（引擎对缺失事实只会等待，不会跳过），或为模板条件设置默认值。",
    "ENVIRONMENT_MISMATCH": "该节点需要 GPU 环境，当前环境没有可用 CUDA 设备：绑定具备 GPU 的环境，或由服务端显式启用 CPU 工程模式。",
    "TRAINING_DEVICE_NOT_GRANTED": "服务端尚未授予训练设备（GPU 审批或 CPU 工程模式）：配置 native handler 的 approve_gpu/queue_idle_probe 或 allow_cpu_fixture。",
    "WORKER_OFFLINE": "执行 worker 不可用（{detail}）：恢复 worker 后重试。",
    "EXTERNAL_HANDOFF": "该节点等待外部交接；计划可以启动，并在此节点进入 WAITING_EXTERNAL。",
    "HUMAN_GATE": "该节点需要人工决策；计划可以启动，并在此节点暂停等待。",
    "PLACEHOLDER_HANDLER": "该节点绑定的是工程占位 handler（固定返回，不执行真实工作）：仅可用于工程回放。",
}


def _resource_issues(node, preflight, policy, worker):
    """Model / dataset / protocol / admission / environment / worker state for one plan-bound node."""
    issues = []
    bindings = node.get("input_bindings")
    if bindings:
        for port, b in sorted(bindings.items()):
            if b.get("bound"):
                continue
            types = _port_types(node, port)
            slot = b.get("slot") or (b.get("slots") or [port])[0]
            if types & {"ModelRef", "ModelArtifact", "StartRef", "CheckpointRef"}:
                code = "MODEL_UNBOUND"
            elif types & {"EvaluationProtocol", "ProtocolDigest"}:
                code = "PROTOCOL_UNBOUND"
            else:
                code = "DATASET_UNBOUND"
            issues.append((code, {"slot": slot}))
    pf = preflight or {}
    adm = pf.get("fit_admission") or {}
    fit_value = None
    for port, spec in sorted((node.get("input_ports") or {}).items()):
        if isinstance(spec, dict) and (spec.get("role") == "FIT" or
                                       (isinstance(spec.get("view"), str) and spec["view"].startswith("FIT"))):
            v = (node.get("inputs") or {}).get(port)
            if isinstance(v, dict):
                fit_value = v
    if fit_value is not None and adm:
        digests = {x.get("digest") for x in (fit_value.get("view_refs") or []) if isinstance(x, dict)}
        if fit_value.get("view_ref"):
            digests.add(fit_value["view_ref"].get("digest"))
        digests.discard(None)
        for key, row in sorted(adm.items(), key=lambda kv: str(kv[0])):
            if not isinstance(row, dict) or row.get("role", "FIT") != "FIT":
                continue
            row_views = set(row.get("view_digests") or ())
            if digests and not (row_views & digests) and key not in digests and row.get("view_digest") not in digests:
                continue
            if row.get("admitted") is not True:
                reasons = ",".join(row.get("reasons") or ["NOT_ADMITTED"])
                issues.append(("FIT_NOT_ADMITTED", {"reasons": reasons}))
    return issues


def coverage(graph, *, execution_mode=NATIVE_HF, handler_bindings=None, available_handlers=(),
             preflight=None, facts=None, policy=None, worker=None, template_savable=True,
             require_decidable_conditions=False):
    """Full execution-path preflight for one plan/template graph.

    ``graph`` is a compiled template DAG or a plan-bound graph (nodes carry
    ``input_ports``/``output_ports``, raw or bound ``inputs``). ``available_handlers`` is
    the exact handler-name set the worker holds in ``execution_mode``. ``preflight`` is
    the 05C preflight dict (fit_admission, environment, state); when absent the graph is
    treated as an unbound template and only handler/I-O coverage is evaluated.
    ``policy`` is server training policy ``{"cpu_fixture": bool, "approve_gpu": bool}``;
    ``worker`` is ``{"state": "ONLINE"|"OFFLINE", "detail": str}`` or None (unknown).
    A conditional node whose facts are absent is reported with ``CONDITION_FACT_MISSING``:
    informational at preview time (facts are supplied at dispatch), but blocking
    (``WAITING_RESOURCE``) when ``require_decidable_conditions`` is set, because the engine
    only waits on a missing fact - a dispatch that would park must be refused up front.
    """
    from ..contracts.template_graph import DAG_SCHEMA
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not graph["nodes"]:
        raise ValueError("compiled graph with nodes required")
    if execution_mode not in (CPU_ENGINEERING, NATIVE_HF):
        raise ValueError("unsupported execution_mode")
    if graph.get("schema") is not None and graph["schema"] != DAG_SCHEMA:
        raise ValueError("unsupported graph schema")
    nodes = [n for n in graph["nodes"] if isinstance(n, dict)]
    node_map = {n["id"]: n for n in nodes}
    hb = dict(handler_bindings or {})
    avail = frozenset(available_handlers)
    policy = dict(policy or {})
    facts = facts if isinstance(facts, dict) else {}
    pf = preflight if isinstance(preflight, dict) else None
    mandatory, optional = required_subgraph(nodes)
    rows, missing, waiting, placeholders = [], [], [], []
    for node in nodes:
        nid = node["id"]
        cap = node.get("capability")
        kind = node.get("kind") or "capability"
        reasons = []
        cond_state, missing_facts = _condition_state(node, facts)
        expected = "POLICY_SKIP" if cond_state is False else ("UNDECIDED" if missing_facts else "RUN")
        is_optional = (nid in optional and cond_state is not True) or expected == "POLICY_SKIP"
        handler = spec = None
        waits_outside = False
        if kind == "external" or node.get("executor") == "external" or node.get("task_mode") == "external_handoff":
            status, waits_outside = WAITING_RESOURCE, True
            reasons.append(_issue("EXTERNAL_HANDOFF", "等待外部交接返回", _RES["EXTERNAL_HANDOFF"]))
        elif kind == "human" or node.get("human_gate") is True or node.get("task_mode") == "human_gate":
            status, waits_outside = WAITING_RESOURCE, True
            reasons.append(_issue("HUMAN_GATE", "等待人工决策", _RES["HUMAN_GATE"]))
        else:
            name = hb.get(nid) or (hb.get(cap) if cap is not None else None)
            if name is None and cap in avail:
                name = cap
            if name is None and cap in DEFAULT_HANDLERS and DEFAULT_HANDLERS[cap] in avail:
                name = DEFAULT_HANDLERS[cap]
            if name is None:
                status = MISSING_IMPLEMENTATION
                default = DEFAULT_HANDLERS.get(cap)
                if default:
                    code = "HANDLER_NOT_AVAILABLE"
                    msg = "能力 %s 的 handler %s 在 %s 模式不可用" % (cap, default, execution_mode)
                else:
                    code = "NO_HANDLER"
                    msg = "能力 %s 没有任何已注册的服务端 handler" % (cap,)
                reasons.append(_issue(code, msg, _RES[code].format(
                    capability=cap, handler=default or "", mode=execution_mode)))
                handler, spec = default, HANDLER_CATALOG.get(default)
            elif name not in avail:
                status = MISSING_IMPLEMENTATION
                reasons.append(_issue("HANDLER_NOT_AVAILABLE",
                                      "handler %s 不在 %s 模式的可用集合中" % (name, execution_mode),
                                      _RES["HANDLER_NOT_AVAILABLE"].format(handler=name, mode=execution_mode)))
                handler, spec = name, spec_for(name)
            else:
                handler, spec = name, spec_for(name)
                status = READY
                in_ports = set(node.get("input_ports") or node.get("inputs") or {})
                lacking_in = [p for p in spec.inputs if p not in in_ports]
                if lacking_in:
                    status = MISSING_IMPLEMENTATION
                    reasons.append(_issue("IO_CONTRACT_INPUT_MISSING",
                                          "handler %s 需要输入端口 %s" % (handler, ",".join(lacking_in)),
                                          _RES["IO_CONTRACT_INPUT_MISSING"].format(handler=handler, ports=",".join(lacking_in))))
                declared_out = set(node.get("output_ports") or node.get("outputs") or {})
                lacking_out = [p for p in sorted(declared_out) if p not in spec.outputs]
                if lacking_out and spec.kind == REAL and spec.outputs:
                    status = MISSING_IMPLEMENTATION
                    reasons.append(_issue("IO_CONTRACT_OUTPUT_MISSING",
                                          "handler %s 不产出模板声明的输出 %s" % (handler, ",".join(lacking_out)),
                                          _RES["IO_CONTRACT_OUTPUT_MISSING"].format(handler=handler, ports=",".join(lacking_out))))
                if spec.kind == PLACEHOLDER:
                    placeholders.append(nid)
                    reasons.append(_issue("PLACEHOLDER_HANDLER", "工程占位 handler，不执行真实工作",
                                          _RES["PLACEHOLDER_HANDLER"]))
                refs = node.get("input_refs") if node.get("input_refs") is not None else node.get("inputs") or {}
                for port, ref in sorted((refs or {}).items()):
                    targets = [x for x in ref if isinstance(x, str)] if isinstance(ref, list) else \
                              ([ref] if isinstance(ref, str) else [])
                    for t in targets:
                        if "." not in t or t.startswith("input."):
                            continue
                        parent, pport = t.split(".", 1)
                        pn = node_map.get(parent)
                        if pn is None:
                            continue
                        pname = hb.get(parent) or DEFAULT_HANDLERS.get(pn.get("capability")) or pn.get("capability")
                        pspec = spec_for(pname) if pname in avail or pname in DEFAULT_HANDLERS.values() else None
                        if pspec is not None and pspec.kind == REAL and pspec.outputs and pport not in pspec.outputs:
                            status = MISSING_IMPLEMENTATION
                            reasons.append(_issue("UPSTREAM_OUTPUT_UNAVAILABLE",
                                                  "上游 %s 的 handler 不产出 %s" % (parent, pport),
                                                  _RES["UPSTREAM_OUTPUT_UNAVAILABLE"].format(parent=parent, port=pport)))
                if status is READY and pf is not None:
                    res = _resource_issues(node, pf, policy, worker)
                    if res:
                        status = WAITING_RESOURCE
                        for code, kw in res:
                            reasons.append(_issue(code, code, _RES[code].format(**kw)))
                if status is READY and cap in GPU_CAPABILITIES and spec.kind == REAL:
                    env = (pf or {}).get("environment") or {}
                    if not (policy.get("cpu_fixture") or policy.get("approve_gpu")):
                        status = WAITING_RESOURCE
                        reasons.append(_issue("TRAINING_DEVICE_NOT_GRANTED", "服务端未授予训练设备",
                                              _RES["TRAINING_DEVICE_NOT_GRANTED"]))
                    elif policy.get("approve_gpu") and not policy.get("cpu_fixture") and pf is not None:
                        if not env or env.get("stale") or env.get("state") not in (None, "READY"):
                            status = WAITING_RESOURCE
                            reasons.append(_issue("ENVIRONMENT_SNAPSHOT_STALE", "环境快照缺失/过期",
                                                  _RES["ENVIRONMENT_SNAPSHOT_STALE"]))
                        elif not env.get("cuda_available"):
                            status = WAITING_RESOURCE
                            reasons.append(_issue("ENVIRONMENT_MISMATCH", "环境无可用 CUDA 设备",
                                                  _RES["ENVIRONMENT_MISMATCH"]))
                if status is READY and (worker or {}).get("state") == "OFFLINE":
                    status = WAITING_RESOURCE
                    reasons.append(_issue("WORKER_OFFLINE", (worker or {}).get("detail") or "worker 离线",
                                          _RES["WORKER_OFFLINE"].format(detail=(worker or {}).get("detail") or "")))
        if expected == "POLICY_SKIP":
            status = POLICY_SKIP_EXPECTED
        if missing_facts:
            if require_decidable_conditions:
                status = WAITING_RESOURCE
            reasons.append(_issue("CONDITION_FACT_MISSING",
                                  "条件缺少事实 %s，无法判定该节点本次是否执行" % ",".join(missing_facts),
                                  _RES["CONDITION_FACT_MISSING"].format(facts=",".join(missing_facts))))
        rows.append({"node_id": nid, "capability": cap, "kind": kind, "handler": handler,
                     "backend": spec.backend if spec else None,
                     "implementation": spec.kind if spec else None, "optional": is_optional,
                     "expected": expected, "status": status, "reasons": reasons,
                     "dependencies": _node_parents(node),
                     "required_parents": list(node.get("required_parents") or ()),
                     "conditional_parents": sorted(_conditional_parents(node)),
                     "inputs": node.get("input_refs") if node.get("input_refs") is not None else (node.get("inputs") or {}),
                     "outputs": sorted(node.get("output_ports") or node.get("outputs") or {})})
        if (is_optional or expected == "POLICY_SKIP") and not (require_decidable_conditions and missing_facts):
            continue
        if status == MISSING_IMPLEMENTATION:
            missing.append({"node_id": nid, "capability": cap, "handler": handler,
                            "resolution": [r["resolution"] for r in reasons]})
        elif status == WAITING_RESOURCE and not waits_outside:
            waiting.append({"node_id": nid, "reasons": [r["code"] for r in reasons]})
    status = MISSING_IMPLEMENTATION if missing else (WAITING_RESOURCE if waiting else READY)
    body = {
        "schema": COVERAGE_SCHEMA, "execution_mode": execution_mode, "status": status,
        "startable": status == READY, "template_savable": bool(template_savable),
        "plan_creatable": None if pf is None else pf.get("state") != "BLOCKED",
        "plan_startable": status == READY,
        "required": mandatory, "optional": optional,
        "nodes": rows, "missing": missing, "waiting": waiting,
        "placeholder_nodes": sorted(placeholders),
        "training_authorized": False, "gpu_allocated": False,
    }
    return {**body, "coverage_digest": digest(body)}


def coverage_matrix(graph, *, executed=None):
    """Full-node capability coverage matrix.

    Columns: node_id, required_capability, handler, backend, dependencies, inputs, outputs,
    implementation_status, verification_status. ``executed`` maps node_id ->
    ``{"status": "SUCCEEDED", "evidence": str}`` from a real run; handlers that ran there
    are reported as verified, everything else as implemented-but-not-executed.
    """
    cov = coverage(graph)
    by_id = {r["node_id"]: r for r in cov["nodes"]}
    out = []
    for n in graph["nodes"]:
        r = by_id[n["id"]]
        ran = (executed or {}).get(n["id"])
        implementation = ("IMPLEMENTED" if r["implementation"] == REAL else
                          "ENGINEERING_PLACEHOLDER" if r["implementation"] else "MISSING")
        verification = ("EXECUTED_REAL: " + str(ran["evidence"])
                        if ran and ran.get("status") == "SUCCEEDED" else "IMPLEMENTED_NOT_EXECUTED")
        out.append({"node_id": n["id"], "required_capability": r["capability"], "handler": r["handler"],
                    "backend": r["backend"], "dependencies": r["dependencies"], "inputs": r["inputs"],
                    "outputs": r["outputs"], "implementation_status": implementation,
                    "verification_status": verification})
    return {"schema": "xmodel.r6.handler-coverage-matrix.v1",
            "coverage": {k: v for k, v in cov.items() if k != "nodes"}, "matrix": out}
