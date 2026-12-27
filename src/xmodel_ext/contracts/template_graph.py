"""R6 05A template graph compiler: TemplateRevision -> expanded DAG + diagnostics.

Pure CPU contracts and graph algorithms. No filesystem, network, subprocess, eval,
plugin loading or CUDA work. Compiling or validating a template NEVER grants run
admission: runnable / training_authorized / autostart stay False on every output.

Contract surface:
- ``TemplateRevision`` (typed slots, typed nodes/edges, parameter space, method /
  preset / eval protocol pins, named conditions, finite matrices, retry bounds).
- ``compile_template`` -> ``CompiledTemplate`` (raises ``TemplateCompileError``
  carrying ``node/field/code/reason`` diagnostics when ``strict=True`` and invalid).
- ``validate_template`` -> non-raising ``DAG + diagnostics`` dict view for
  ``POST templates/validate`` style callers.
- Allowlisted structured condition DSL (``validate_condition`` / ``evaluate_condition``),
  join barriers (``resolve_join`` / ``evaluate_task_gate`` / ``policy_skip_receipt``)
  shared with ``workflow.engine`` for later durable execution tasks.
"""
from __future__ import annotations

from collections.abc import Mapping
import itertools
from dataclasses import dataclass, field as dc_field
from math import isfinite, prod
from types import MappingProxyType
import json
import re

from .legacy import ContractError, require, canonical, digest, loads
from .recipe import (
    CAPABILITIES,
    FieldError,
    Port,
    cap,
    compatible,
    native_parameter,
    numeric,
    parse_template_port,
    port,
    template_port_dict,
)


TEMPLATE_SCHEMA = "xmodel.r6.template.v1"
TEMPLATE_SCHEMA_VERSION = 1
DAG_SCHEMA = "xmodel.r6.compiled-dag.v1"

NODE_KINDS = frozenset({"capability", "human", "external", "selection"})
ALL_SUCCESS = "all_success"
SUCCESS_OR_EXPLICIT_POLICY_SKIP = "success_or_explicit_policy_skip"
JOIN_MODES = frozenset({ALL_SUCCESS, SUCCESS_OR_EXPLICIT_POLICY_SKIP})

CONDITION_OPS = frozenset({"eq", "ne", "lt", "lte", "gt", "gte", "in", "not_in"})
CONDITION_FACT_ROOTS = frozenset({
    "capacity", "signal", "metric", "metrics", "quality", "upstream", "input", "slot",
    "param", "budget", "policy", "review", "env", "arm", "gate", "fit", "protocol",
    "resource", "lease", "candidate",
})
_OP_ALIASES = MappingProxyType({
    "==": "eq", "!=": "ne", "<": "lt", "<=": "lte", ">": "gt", ">=": "gte",
})
_COMBINATORS = MappingProxyType({"all": "all", "and": "all", "any": "any", "or": "any"})
_EXPR_KEYS = frozenset({
    "expr", "expression", "eval", "exec", "python", "code", "script", "lambda",
    "sql", "formula", "__import__",
})

MAX_MATRIX_AXES = 8
MAX_AXIS_VALUES = 64
MAX_MATRIX_CELLS = 256
MAX_TEMPLATE_NODES = 128
MAX_EXPANDED_NODES = 512
MAX_EXPANDED_EDGES = 4096
MAX_SLOTS = 64
MAX_PARAMS = 64
MAX_RETRY_ATTEMPTS = 16
MAX_RETRY_BACKOFF_SECONDS = 3600.0

EXTERNAL_CHANNELS = frozenset({
    "drive_exchange", "gemini_exchange", "external_job", "manual_import",
    "local_folder", "remote_queue", "http_manifest",
})

DEFAULT_EXECUTION = MappingProxyType({
    "approval": "explicit_run",
    "autostart": False,
    "acquisition_policy": "NEVER",
    "on_error": "stop_affected_dependents",
    "adoption_policy": "HUMAN_DECISION_ONLY",
})

ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_CONCRETE_ID_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9_-]{0,63}(\[[A-Za-z][A-Za-z0-9_]{0,31}=[A-Za-z0-9_.-]{1,32}(,[A-Za-z][A-Za-z0-9_]{0,31}=[A-Za-z0-9_.-]{1,32})*\])?\Z"
)
_PORT_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_CAP_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,127}\Z")
_FACT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}(\.[A-Za-z0-9_]{1,32}){0,4}\Z")
_CELL_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_NODE_SEL_RE = re.compile(r"([A-Za-z][A-Za-z0-9_-]{0,63})(?:\[([^\[\]]+)\])?\Z")
_MATRIX_STR_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,31}\Z")
_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|~/|/[A-Za-z_][A-Za-z0-9_.-]*(?:/|$))")
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")

_SECRET_KEYS = frozenset({
    "api_key", "apikey", "password", "passwd", "secret", "access_token",
    "refresh_token", "auth_token", "private_key", "credentials", "credential",
    "authorization", "cookie",
})
_SCRIPT_KEYS = frozenset({"command", "shell", "script", "argv", "executable", "subprocess", "exec_cmd"})
_RUNTIME_KEYS = frozenset({
    "run_id", "run_state", "runtime_status", "attempt_id", "worker_pid", "lease_id",
    "started_at", "finished_at", "attempt_status",
})
_SAMPLE_KEYS = frozenset({"sample_text", "sample_rows", "sample_content"})
_AUTO_PROMOTE_KEYS = frozenset({
    "auto_promote", "auto_adopt", "auto_replace", "autopromote", "autoapply", "replace_baseline",
})
_AUTHORITY_BOOL_KEYS = frozenset({"autostart", "auto_start", "execute", "training_authorized", "runnable"})

# R6 stage capabilities beyond Recipe v1's CAPABILITIES; explicit typed ports only.
TEMPLATE_CAPABILITIES = MappingProxyType({x.capability_id: x for x in (
    cap("selection.winner", "EV01", {
        "reference": port(("EvaluationReport", "SelectionDecision", "ComparisonReport")),
        "candidate": port(("EvaluationReport", "SelectionDecision", "ComparisonReport")),
        # Comparison-only controls (e.g. the R41 C0 matched-history arm): they feed the
        # attribution record and can never be selected.
        "control": port("EvaluationReport"),
        "protocol": port("EvaluationProtocol"),
    }, {"decision": port("SelectionDecision")}),
    cap("model.batch_equivalence", "T01", {
        "model": port("ModelRef", "student"),
        "data": port("DatasetManifest", "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY"),
        "protocol": port("EvaluationProtocol"),
    }, {"report": port("EvaluationReport")}),
    cap("evaluation.score_candidates", "E01", {
        "model": port(("ModelRef", "ModelArtifact")),
        "data": port("DatasetManifest", "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY"),
        "protocol": port("EvaluationProtocol"),
    }, {"report": port("EvaluationReport")}),
    cap("data.admit_fit", "D01", {
        "data": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
    }, {
        "fit": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
        "receipt": port("AdmissionReceipt"),
    }),
    cap("model.reload_smoke", "T01", {
        "model": port("ModelRef", "student"),
        "fit": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
    }, {
        "model": port("ModelRef", "student"),
        "receipt": port("SmokeReceipt"),
    }),
    cap("training.j_continue", "T01", {
        "model": port("ModelRef", "student"),
        "fit": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
    }, {
        "model": port("ModelRef", "student"),
        "report": port("EvaluationReport"),
        "receipt": port("TrainingReceipt"),
    }, {"rank": "integer", "max_steps": "integer", "learning_rate": "number"}),
    cap("data.mine_fit_errors", "D01", {
        "fit": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
        "selection": port("SelectionDecision"),
    }, {
        "fit": port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST"),
        "pairs": port("PreferenceView"),
    }),
    cap("training.preference_pair", "T01", {
        "data": port("PreferenceView"),
        "model": port("ModelRef", "student"),
    }, {
        "report": port("ComparisonReport"),
        "model": port("ModelRef", "student"),
    }),
    cap("model.merge_quantize", "T01", {
        "selection": port("SelectionDecision"),
    }, {
        "artifact": port("ModelArtifact"),
        "receipt": port("QuantizationReceipt"),
    }),
)})

_NODE_KEYS = frozenset({
    "id", "kind", "capability", "title", "scope", "inputs", "input_ports", "output_ports",
    "parameters", "depends_on", "condition", "join", "matrix", "retry", "method",
    "method_ref", "preset", "preset_ref", "protocol", "protocol_digest", "human", "handoff",
    "candidates", "min_candidates", "conditional", "allow_policy_skip", "auto_execute",
    "adoption_policy", "auto_promote", "auto_adopt", "auto_replace", "autopromote",
    "autoapply", "replace_baseline", "metadata",
})
_EDGE_KEYS = frozenset({"source", "target", "from", "to", "kind", "conditional", "allow_policy_skip"})
_TEMPLATE_INPUT_KEYS = frozenset({
    "schema", "schema_version", "project_id", "template_id", "id", "kind", "revision",
    "title", "parent", "slots", "inputs", "nodes", "edges", "parameters", "conditions",
    "protocol", "eval_method", "selection_policy", "execution", "status", "notes",
    "metadata", "digest", "ref", "runnable", "training_authorized", "autostart",
})


# ---------------------------------------------------------------------------
# Small pure helpers and diagnostics
# ---------------------------------------------------------------------------

def _diag(code, reason, *, node=None, field="template", severity="error", **extra):
    d = {"node": node, "field": str(field), "code": str(code),
         "reason": str(reason), "severity": str(severity)}
    for k, v in extra.items():
        if v is not None:
            d[k] = v
    return d


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _is_scalar(v):
    if v is None or type(v) in (bool, int):
        return True
    if type(v) is float:
        return isfinite(v)
    return type(v) is str and len(v) <= 256


def _val_eq(a, b):
    if type(a) is not type(b):
        # int and float compare numerically only when both are non-bool numeric
        if type(a) in (int, float) and type(b) in (int, float) and type(a) is not bool and type(b) is not bool:
            return a == b
        return False
    return a == b


def _check_json_finite(value, label="value", depth=0):
    if depth > 24:
        raise FieldError(label, "nesting too deep", None, code="INVALID_JSON")
    if value is None or type(value) in (bool, int, str):
        if type(value) is str and len(value) > 20000:
            raise FieldError(label, "string too long", None, code="INVALID_JSON")
        return
    if type(value) is float:
        if not isfinite(value):
            raise FieldError(label, "non-finite JSON number rejected", None, code="INVALID_JSON")
        return
    if type(value) in (list, tuple):
        if len(value) > 4096:
            raise FieldError(label, "list too long", None, code="INVALID_JSON")
        for item in value:
            _check_json_finite(item, label, depth + 1)
        return
    if type(value) is dict:
        if len(value) > 1024:
            raise FieldError(label, "dict too large", None, code="INVALID_JSON")
        for k, item in value.items():
            if type(k) is not str:
                raise FieldError(label, "JSON object keys must be strings", None, code="INVALID_JSON")
            _check_json_finite(item, label, depth + 1)
        return
    raise FieldError(label, f"unsupported non-JSON value type {type(value).__name__}", None, code="INVALID_JSON")


def _json_copy(value, label="value"):
    _check_json_finite(value, label)
    return loads(canonical(value).decode("utf-8"))


def _norm_ref_input(value):
    if value is None:
        return None
    if hasattr(value, "ref") and isinstance(getattr(value, "ref"), Mapping):
        return _json_copy(dict(value.ref), "ref")
    return _json_copy(value, "ref")


def _norm_protocol_input(value):
    if value is None:
        return None
    if hasattr(value, "protocol_digest"):
        body = {"protocol_digest": getattr(value, "protocol_digest")}
        role = getattr(value, "role", None)
        if role is not None:
            body["role"] = role
        return body
    if isinstance(value, str):
        return {"protocol_digest": value}
    if type(value) is dict:
        body = {}
        if "protocol_digest" in value:
            body["protocol_digest"] = value["protocol_digest"]
        if "role" in value:
            body["role"] = value["role"]
        # Preserve unexpected keys so compiler can flag them rather than dropping silently.
        for k, v in value.items():
            if k not in body:
                body[k] = _json_copy(v, "protocol")
        return body
    return _json_copy(value, "protocol")


def _fmt_val(v):
    if type(v) is bool:
        return "true" if v else "false"
    if type(v) is int:
        return str(v)
    if type(v) is float:
        return json.dumps(v, allow_nan=False)
    return str(v)


def matrix_node_id(base_id, cell):
    """Deterministic expanded node id for a matrix cell assignment."""
    return f"{base_id}[" + ",".join(f"{k}={_fmt_val(cell[k])}" for k in sorted(cell)) + "]"


def _node_sel_str(node, matrix_sel=None):
    base = str(node).strip()
    if matrix_sel is not None:
        if type(matrix_sel) is not dict or not matrix_sel:
            return base
        return matrix_node_id(base, {str(k): v for k, v in matrix_sel.items()})
    return base


def _canon_ref_str(s):
    s = s.strip()
    if s.startswith("stage."):
        s = s[len("stage."):]
    if s.startswith("slot."):
        return "input." + s[len("slot."):]
    return s


def _norm_binding(v):
    if isinstance(v, str):
        return _canon_ref_str(v)
    if type(v) in (list, tuple):
        items = [_norm_binding(x) for x in v]
        return sorted(items, key=lambda x: canonical(x))
    if type(v) is dict:
        if "ref" in v and isinstance(v["ref"], str):
            target = _canon_ref_str(v["ref"])
            if "conditional" in v:
                return {"ref": target, "conditional": v["conditional"]}
            return target
        if "node" not in v and ("slot" in v or "input" in v):
            key = v.get("slot", v.get("input"))
            return "input." + str(key)
        if "node" in v:
            sel = _node_sel_str(v["node"], v.get("matrix"))
            if v.get("port") is not None:
                sel = f"{sel}.{v['port']}"
            if "conditional" in v:
                return {"ref": sel, "conditional": v["conditional"]}
            return sel
    return _json_copy(v, "binding")


def _norm_dep(d):
    if isinstance(d, str):
        return _canon_ref_str(d)
    if type(d) is dict:
        sel = _node_sel_str(d.get("node", ""), d.get("matrix"))
        cond = d.get("conditional", d.get("allow_policy_skip"))
        inp, prt = d.get("input"), d.get("port")
        if cond is None and inp is None and prt is None:
            return sel
        out = {"node": sel}
        if cond is not None:
            out["conditional"] = cond
        if inp is not None:
            out["input"] = inp
        if prt is not None:
            out["port"] = prt
        return out
    return _json_copy(d, "depends_on")


def _norm_slot_input(item, default_name=None):
    if isinstance(item, InputSlot):
        d = item.to_dict()
    elif type(item) is dict:
        d = {k: _json_copy(v, "slot") for k, v in item.items()}
    else:
        return _json_copy(item, "slot")
    if "name" not in d and default_name is not None:
        d["name"] = default_name
    if "port" not in d and "type" in d:
        port_spec = {k: d.pop(k) for k in ("type", "role", "view") if k in d}
        d["port"] = port_spec
    d.setdefault("required", True)
    return d


def _endpoint_str_safe(ep):
    if isinstance(ep, str):
        return _canon_ref_str(ep)
    if type(ep) is dict:
        if "ref" in ep:
            return _endpoint_str_safe(ep["ref"])
        if "node" not in ep and ("slot" in ep or "input" in ep):
            return "input." + str(ep.get("slot", ep.get("input")))
        if "node" in ep:
            s = _node_sel_str(ep["node"], ep.get("matrix"))
            if ep.get("port") is not None:
                s += "." + str(ep["port"])
            return s
    return _json_copy(ep, "edge endpoint")


def _norm_edge_input(e):
    if isinstance(e, TemplateEdge):
        return e.to_dict()
    if type(e) is not dict:
        return _json_copy(e, "edge")
    out = {}
    if "source" in e or "from" in e:
        out["source"] = _endpoint_str_safe(e.get("source", e.get("from")))
    if "target" in e or "to" in e:
        out["target"] = _endpoint_str_safe(e.get("target", e.get("to")))
    if "kind" in e:
        out["kind"] = e["kind"]
    if "conditional" in e:
        out["conditional"] = e["conditional"]
    elif "allow_policy_skip" in e:
        out["conditional"] = e["allow_policy_skip"]
    for k, v in e.items():
        if k not in _EDGE_KEYS and k not in out:
            out[k] = _json_copy(v, "edge")
    return out


def _norm_node_input(n):
    if isinstance(n, TemplateNode):
        n = n.to_dict()
    if type(n) is not dict:
        return _json_copy(n, "node")
    d = {k: _json_copy(v, "node") for k, v in n.items()
         if k not in ("method", "method_ref", "preset", "preset_ref", "outputs", "protocol")}
    if "method" not in n and "method_ref" in n:
        d["method"] = _norm_ref_input(n["method_ref"])
    elif "method" in n:
        d["method"] = _norm_ref_input(n["method"])
    if "preset" not in n and "preset_ref" in n:
        d["preset"] = _norm_ref_input(n["preset_ref"])
    elif "preset" in n:
        d["preset"] = _norm_ref_input(n["preset"])
    if "protocol" in n:
        if hasattr(n["protocol"], "protocol_digest"):
            d["protocol"] = _norm_protocol_input(n["protocol"])
        else:
            d["protocol"] = _json_copy(n["protocol"], "node.protocol")
    if "output_ports" not in n and "outputs" in n:
        raw_o = n["outputs"]
        if type(raw_o) is dict:
            d["output_ports"] = {k: ({"type": v} if isinstance(v, str) else _json_copy(v)) for k, v in raw_o.items()}
        else:
            d["output_ports"] = _json_copy(raw_o, "outputs")
    if "inputs" in d and type(d["inputs"]) is dict:
        d["inputs"] = {k: _norm_binding(v) for k, v in d["inputs"].items()}
    if "depends_on" in d and type(d["depends_on"]) in (list, tuple):
        deps = [_norm_dep(x) for x in d["depends_on"]]
        d["depends_on"] = tuple(sorted(deps, key=lambda x: canonical(x)))
    else:
        d["depends_on"] = tuple(d.get("depends_on", ())) if type(d.get("depends_on")) is tuple else d.get("depends_on", ())
    if "candidates" in d and type(d["candidates"]) in (list, tuple):
        d["candidates"] = tuple(sorted(d["candidates"], key=lambda x: str(x)))
    if "matrix" in d and type(d["matrix"]) is dict and set(d["matrix"]) == {"axes"} and type(d["matrix"]["axes"]) is dict:
        d["matrix"] = _json_copy(d["matrix"]["axes"])
    return d


# ---------------------------------------------------------------------------
# Typed immutable builder / contract records
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class InputSlot:
    """Typed template input slot bound later at plan instantiation (05C)."""

    name: str
    port: Port | dict | str
    required: bool = True
    label: str = ""

    def __post_init__(self):
        p = self.port
        if isinstance(p, str):
            p = {"type": p}
        parsed = parse_template_port(p, field=f"slots.{self.name}")
        object.__setattr__(self, "port", parsed)
        require(type(self.required) is bool, "slot required must be bool")

    def to_dict(self):
        return {"name": self.name, "port": template_port_dict(self.port),
                "required": self.required, "label": self.label}

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "slot dict required")
        return cls(value.get("name"), value.get("port", value), value.get("required", True),
                   value.get("label", ""))


@dataclass(frozen=True, slots=True)
class TemplateNode:
    """Typed template node builder (capability, human, external or selection)."""

    id: str
    kind: str = "capability"
    capability: str | None = None
    inputs: dict = dc_field(default_factory=dict)
    input_ports: dict = dc_field(default_factory=dict)
    output_ports: dict = dc_field(default_factory=dict)
    parameters: dict = dc_field(default_factory=dict)
    depends_on: tuple = ()
    condition: object = None
    join: str = ALL_SUCCESS
    matrix: object = None
    retry: object = None
    method: object = None
    preset: object = None
    protocol: object = None
    human: dict | None = None
    handoff: dict | None = None
    candidates: tuple = ()
    min_candidates: int | None = None
    scope: str = ""
    title: str = ""
    metadata: dict = dc_field(default_factory=dict)

    def __post_init__(self):
        for k in ("inputs", "input_ports", "output_ports", "parameters", "metadata"):
            v = getattr(self, k)
            object.__setattr__(self, k, {} if v is None else _json_copy(v, k))
        object.__setattr__(self, "depends_on", tuple(_norm_dep(x) for x in (self.depends_on or ())))
        object.__setattr__(self, "candidates", tuple(self.candidates or ()))

    def to_dict(self):
        return _norm_node_input({
            "id": self.id, "kind": self.kind, "capability": self.capability,
            "inputs": self.inputs, "input_ports": self.input_ports,
            "output_ports": self.output_ports, "parameters": self.parameters,
            "depends_on": list(self.depends_on), "condition": self.condition,
            "join": self.join, "matrix": self.matrix, "retry": self.retry,
            "method": self.method, "preset": self.preset, "protocol": self.protocol,
            "human": self.human, "handoff": self.handoff,
            "candidates": list(self.candidates), "min_candidates": self.min_candidates,
            "scope": self.scope, "title": self.title, "metadata": self.metadata,
        })

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "TemplateNode dict required")
        kw = {k: value[k] for k in (
            "id", "kind", "capability", "inputs", "input_ports", "output_ports",
            "parameters", "depends_on", "condition", "join", "matrix", "retry",
            "method", "preset", "protocol", "human", "handoff", "candidates",
            "min_candidates", "scope", "title", "metadata") if k in value}
        return cls(**kw)


@dataclass(frozen=True, slots=True)
class TemplateEdge:
    """Typed edge between slot/node output and node input (or control edge)."""

    source: object
    target: object
    kind: str | None = None
    conditional: bool | None = None

    def to_dict(self):
        d = {"source": _endpoint_str_safe(self.source), "target": _endpoint_str_safe(self.target)}
        if self.kind is not None:
            d["kind"] = self.kind
        if self.conditional is not None:
            d["conditional"] = self.conditional
        return d

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "TemplateEdge dict required")
        return cls(value.get("source", value.get("from")), value.get("target", value.get("to")),
                   value.get("kind"), value.get("conditional", value.get("allow_policy_skip")))


def _slots_tuple(value):
    if value is None:
        return ()
    if type(value) is dict:
        items = [_norm_slot_input(v, default_name=k) for k, v in value.items()]
    elif type(value) in (list, tuple):
        items = [_norm_slot_input(v) for v in value]
    else:
        return value
    return tuple(sorted(items, key=lambda x: str(x.get("name")) if type(x) is dict else ""))


@dataclass(frozen=True, slots=True)
class TemplateRevision:
    """Immutable, canonical-JSON template revision (slots/nodes/edges/params/policy).

    Construction normalizes JSON shapes only. Full graph validation runs in
    ``compile_template`` / ``validate_template`` so bad graphs return complete
    localized diagnostics instead of raising on the first node.
    """
    project_id: str
    template_id: str
    revision: int = 1
    title: str = ""
    parent: object = None
    slots: object = ()
    nodes: object = ()
    edges: object = ()
    parameters: dict | None = None
    conditions: dict | None = None
    protocol: object = None
    eval_method: object = None
    selection_policy: object = None
    execution: dict | None = None
    status: str = "TEMPLATE_DRAFT"
    notes: tuple = ()
    schema: object = TEMPLATE_SCHEMA
    schema_version: object = TEMPLATE_SCHEMA_VERSION
    metadata: dict = dc_field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "slots", _slots_tuple(self.slots))
        if type(self.nodes) in (list, tuple):
            nodes = [_norm_node_input(n) for n in self.nodes]
            object.__setattr__(self, "nodes", tuple(sorted(
                nodes, key=lambda n: str(n.get("id")) if type(n) is dict else "")))
        else:
            object.__setattr__(self, "nodes", self.nodes)
        if type(self.edges) in (list, tuple):
            edges = [_norm_edge_input(e) for e in self.edges]
            object.__setattr__(self, "edges", tuple(sorted(
                edges, key=lambda e: (str(e.get("source")) if type(e) is dict else "",
                                      str(e.get("target")) if type(e) is dict else ""))))
        else:
            object.__setattr__(self, "edges", self.edges)
        object.__setattr__(self, "parent", _norm_ref_input(self.parent))
        object.__setattr__(self, "parameters", _json_copy(self.parameters or {}, "parameters"))
        object.__setattr__(self, "conditions", _json_copy(self.conditions or {}, "conditions"))
        object.__setattr__(self, "protocol", _norm_protocol_input(self.protocol))
        object.__setattr__(self, "eval_method", _norm_ref_input(self.eval_method))
        object.__setattr__(self, "selection_policy", _norm_ref_input(self.selection_policy))
        ex = dict(DEFAULT_EXECUTION)
        if self.execution is not None:
            if type(self.execution) is not dict:
                raise FieldError("execution", "execution policy must be an object", None, code="INVALID_FIELD")
            ex.update(_json_copy(self.execution, "execution"))
        object.__setattr__(self, "execution", ex)
        object.__setattr__(self, "notes", tuple(_json_copy(list(self.notes or ()), "notes")))
        object.__setattr__(self, "metadata", _json_copy(self.metadata or {}, "metadata"))
        _check_json_finite({
            "project_id": self.project_id, "template_id": self.template_id,
            "revision": self.revision, "title": self.title, "status": self.status,
            "schema": self.schema, "schema_version": self.schema_version,
        }, "template")

    def _identity_body(self):
        return {
            "schema": self.schema, "schema_version": self.schema_version,
            "kind": "template", "project_id": self.project_id, "id": self.template_id,
            "revision": self.revision, "title": self.title, "status": self.status,
            "parent": self.parent,
            "slots": list(self.slots) if type(self.slots) is tuple else self.slots,
            "nodes": list(self.nodes) if type(self.nodes) is tuple else self.nodes,
            "edges": list(self.edges) if type(self.edges) is tuple else self.edges,
            "parameters": self.parameters, "conditions": self.conditions,
            "protocol": self.protocol, "eval_method": self.eval_method,
            "selection_policy": self.selection_policy, "execution": self.execution,
            "notes": list(self.notes), "metadata": self.metadata,
        }

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def identity(self):
        return self.digest

    @property
    def ref(self):
        return {"project_id": self.project_id, "kind": "template", "id": self.template_id,
                "revision": self.revision, "digest": self.digest}

    def to_dict(self):
        return {
            **self._identity_body(), "template_id": self.template_id,
            "digest": self.digest, "ref": self.ref,
            "runnable": False, "training_authorized": False, "autostart": False,
        }

    def to_json(self):
        return canonical(self.to_dict()).decode("utf-8")

    @property
    def canonical_json(self):
        return self.to_json()

    def clone(self, revision, *, parent=None):
        body = self.to_dict()
        body.pop("digest", None)
        body.pop("ref", None)
        body["revision"] = revision
        body["parent"] = parent.ref if isinstance(parent, TemplateRevision) else (
            parent if parent is not None else self.ref)
        return TemplateRevision.from_dict(body)

    def sanitized(self, revision=None):
        body = sanitize_template(self.to_dict())
        body["revision"] = self.revision + 1 if revision is None else revision
        body["parent"] = self.ref
        return TemplateRevision.from_dict(body)

    def compile(self, **kwargs):
        return compile_template(self, **kwargs)

    @classmethod
    def from_json(cls, text):
        require(isinstance(text, str) and len(text.encode("utf-8")) <= 4 * 1024 * 1024,
                "template JSON size limit")
        return cls.from_dict(loads(text), verify_digest=True)

    @classmethod
    def from_dict(cls, value, *, verify_digest=False):
        if type(value) is not dict:
            raise FieldError("template", "TemplateRevision must be a dict", None, code="INVALID_FIELD")
        tid = value["template_id"] if "template_id" in value else value.get("id")
        slots = value.get("slots")
        if slots is None and type(value.get("inputs")) is dict:
            slots = value["inputs"]
        metadata = dict(_json_copy(value.get("metadata") or {}, "metadata"))
        for k, v in value.items():
            if k not in _TEMPLATE_INPUT_KEYS:
                metadata[k] = _json_copy(v, "template field")
        obj = cls(
            project_id=value.get("project_id"), template_id=tid, revision=value.get("revision", 1),
            title=value.get("title", ""), parent=value.get("parent"), slots=slots or (),
            nodes=value.get("nodes") or (), edges=value.get("edges") or (),
            parameters=value.get("parameters") or {}, conditions=value.get("conditions") or {},
            protocol=value.get("protocol"), eval_method=value.get("eval_method"),
            selection_policy=value.get("selection_policy"), execution=value.get("execution"),
            status=value.get("status", "TEMPLATE_DRAFT"), notes=value.get("notes") or (),
            schema=value.get("schema", TEMPLATE_SCHEMA),
            schema_version=value.get("schema_version", TEMPLATE_SCHEMA_VERSION),
            metadata=metadata,
        )
        if verify_digest and value.get("digest") is not None and value["digest"] != obj.digest:
            raise FieldError("digest", "template digest does not match canonical body", None,
                             code="DIGEST_MISMATCH")
        return obj


@dataclass(frozen=True, slots=True)
class CompiledTemplate:
    """Result of template compilation: expanded ``dag`` plus ``diagnostics``."""

    template: object
    dag: dict | None
    diagnostics: tuple = ()

    @property
    def errors(self):
        return [dict(d) for d in self.diagnostics if d.get("severity", "error") == "error"]

    @property
    def warnings(self):
        return [dict(d) for d in self.diagnostics if d.get("severity") == "warning"]

    @property
    def valid(self):
        return self.dag is not None and not self.errors

    @property
    def ok(self):
        return self.valid

    @property
    def order(self):
        return tuple(self.dag["order"]) if self.dag else ()

    @property
    def levels(self):
        return tuple(tuple(lv) for lv in self.dag["levels"]) if self.dag else ()

    @property
    def dag_digest(self):
        return self.dag["digest"] if self.dag else None

    @property
    def graph_digest(self):
        return self.dag["graph_digest"] if self.dag else None

    def node(self, node_id):
        if not self.dag:
            return None
        for n in self.dag["nodes"]:
            if n["id"] == node_id:
                return n
        return None

    def to_dict(self):
        return {
            "valid": self.valid, "diagnostics": [dict(d) for d in self.diagnostics],
            "dag": self.dag, "order": list(self.order), "levels": [list(x) for x in self.levels],
            "template_digest": self.template.digest if isinstance(self.template, TemplateRevision) else None,
            "template_ref": self.template.ref if isinstance(self.template, TemplateRevision) else None,
            "dag_digest": self.dag_digest, "graph_digest": self.graph_digest,
            "runnable": False, "training_authorized": False, "autostart": False,
        }


class TemplateCompileError(ContractError):
    """Raised by strict compilation; carries every node/field/code/reason diagnostic."""

    def __init__(self, diagnostics):
        self.diagnostics = [dict(d) for d in diagnostics]
        self.errors = [d for d in self.diagnostics if d.get("severity", "error") == "error"]
        self.warnings = [d for d in self.diagnostics if d.get("severity") == "warning"]
        first = (self.errors or self.diagnostics or [{}])[0]
        self.node = first.get("node")
        self.field = first.get("field", "template")
        self.code = first.get("code", "INVALID_TEMPLATE")
        self.reason = first.get("reason", "template compilation failed")
        super().__init__(f"{self.field}: {self.reason}" + (f" ({len(self.errors)} errors)" if len(self.errors) > 1 else ""))

    @property
    def field_errors(self):
        return [{**d, "range": d.get("range")} for d in self.errors]

    def to_dict(self):
        return {
            "valid": False, "config_valid": False, "ok": False,
            "diagnostics": [dict(d) for d in self.diagnostics],
            "errors": [dict(d) for d in self.errors],
            "field_errors": self.field_errors,
            "runnable": False, "training_authorized": False, "autostart": False,
        }


# ---------------------------------------------------------------------------
# Allowlisted condition DSL (structured predicates; zero expression execution)
# ---------------------------------------------------------------------------

class ConditionFactMissing(ContractError):
    def __init__(self, fact):
        self.fact = fact
        super().__init__(f"condition fact missing: {fact}")


def _cond_fail(code, reason, field):
    raise FieldError(field, reason, None, code=code)


def _is_num_scalar(v):
    return type(v) in (int, float) and isfinite(v)


def _cond_norm(cond, named, allowed_facts, field, depth, seen_refs, budget, check_roots):
    budget[0] += 1
    if budget[0] > 128 or depth > 6:
        _cond_fail("CONDITION_INVALID", "condition is too deep or too large", field)
    if isinstance(cond, str):
        if not ID_RE.fullmatch(cond):
            _cond_fail("ARBITRARY_EXPRESSION",
                       "expression strings are forbidden; declare a named condition or structured predicate", field)
        if cond not in named:
            _cond_fail("CONDITION_NOT_WHITELISTED",
                       f"named condition {cond!r} is not in the template condition whitelist", field)
        if cond in seen_refs:
            _cond_fail("CONDITION_INVALID", f"named condition cycle involving {cond!r}", field)
        return _cond_norm(named[cond], named, allowed_facts, field, depth + 1,
                          seen_refs | {cond}, budget, check_roots)
    if type(cond) is not dict or not cond:
        _cond_fail("CONDITION_INVALID", "condition must be a predicate object", field)
    keys = set(cond)
    if keys & _EXPR_KEYS:
        bad = sorted(keys & _EXPR_KEYS)[0]
        _cond_fail("ARBITRARY_EXPRESSION", f"arbitrary expression field {bad!r} is forbidden", field)
    if keys == {"ref"}:
        rname = cond["ref"]
        if not (isinstance(rname, str) and rname in named):
            _cond_fail("CONDITION_NOT_WHITELISTED", f"named condition {rname!r} is not whitelisted", field)
        if rname in seen_refs:
            _cond_fail("CONDITION_INVALID", f"named condition cycle involving {rname!r}", field)
        return _cond_norm(named[rname], named, allowed_facts, field, depth + 1,
                          seen_refs | {rname}, budget, check_roots)
    if len(cond) == 1:
        k = next(iter(cond))
        if k in _COMBINATORS:
            target = _COMBINATORS[k]
            items = cond[k]
            if type(items) not in (list, tuple) or not (1 <= len(items) <= 32):
                _cond_fail("CONDITION_INVALID", f"{target} requires 1..32 child predicates", field)
            return {target: [_cond_norm(c, named, allowed_facts, f"{field}.{target}[{i}]",
                                        depth + 1, seen_refs, budget, check_roots)
                             for i, c in enumerate(items)]}
        if k == "not":
            child = cond["not"]
            if type(child) not in (dict, str):
                _cond_fail("CONDITION_INVALID", "not requires a predicate child", field)
            return {"not": _cond_norm(child, named, allowed_facts, f"{field}.not",
                                      depth + 1, seen_refs, budget, check_roots)}
    if keys != {"fact", "op", "value"}:
        _cond_fail("CONDITION_INVALID",
                   "predicate must be {fact,op,value} or a single all/any/not combinator", field)
    fact, op, val = cond["fact"], cond["op"], cond["value"]
    if not (isinstance(fact, str) and _FACT_RE.fullmatch(fact)):
        _cond_fail("CONDITION_FACT_NOT_ALLOWED", f"invalid fact key {fact!r}", field)
    if check_roots and fact.split(".")[0] not in CONDITION_FACT_ROOTS and fact not in allowed_facts:
        _cond_fail("CONDITION_FACT_NOT_ALLOWED",
                   f"fact {fact!r} root is outside the condition fact whitelist", field)
    if not isinstance(op, str):
        _cond_fail("CONDITION_OP_NOT_ALLOWED", "condition op must be a string", field)
    op_norm = _OP_ALIASES.get(op, op)
    if op_norm not in CONDITION_OPS:
        _cond_fail("CONDITION_OP_NOT_ALLOWED", f"operator {op!r} is not in the condition whitelist", field)
    if op_norm in {"lt", "lte", "gt", "gte"}:
        if not _is_num_scalar(val):
            _cond_fail("CONDITION_INVALID", f"{op_norm} requires a finite numeric value", field)
    elif op_norm in {"in", "not_in"}:
        if type(val) not in (list, tuple) or not (1 <= len(val) <= 32) or not all(_is_scalar(v) for v in val):
            _cond_fail("CONDITION_INVALID", f"{op_norm} requires a list of 1..32 scalar values", field)
        uniq = {}
        for v in val:
            uniq[canonical(v)] = v
        if len(uniq) != len(val):
            _cond_fail("CONDITION_INVALID", f"{op_norm} values must be unique", field)
        val = [uniq[k] for k in sorted(uniq)]
    else:
        if not _is_scalar(val):
            _cond_fail("CONDITION_INVALID", f"{op_norm} requires a scalar value", field)
    return {"fact": fact, "op": op_norm, "value": val}


def validate_condition(condition, *, named_conditions=None, allowed_facts=None, field="condition"):
    """Validate a condition against the whitelist and return its canonical predicate dict."""
    return _cond_norm(condition, dict(named_conditions or {}), set(allowed_facts or ()),
                      field, 0, set(), [0], True)


def _lookup_fact(facts, fact):
    if fact in facts:
        return True, facts[fact]
    cur = facts
    for seg in fact.split("."):
        if not isinstance(cur, Mapping) or seg not in cur:
            return False, None
        cur = cur[seg]
    return True, cur


def evaluate_condition(condition, facts, *, missing="error"):
    """Evaluate an allowlisted condition over an explicit Mapping of facts.

    Missing facts raise ``ConditionFactMissing`` (a ContractError) by default —
    never silently true/false — or return False with ``missing='false'``.
    """
    require(missing in {"error", "false"}, "missing must be 'error' or 'false'")
    require(isinstance(facts, Mapping), "facts must be a mapping")
    canon = _cond_norm(condition, {}, set(), "condition", 0, set(), [0], False)

    def ev(c):
        if "all" in c:
            for child in c["all"]:
                if not ev(child):
                    return False
            return True
        if "any" in c:
            for child in c["any"]:
                if ev(child):
                    return True
            return False
        if "not" in c:
            return not ev(c["not"])
        found, val = _lookup_fact(facts, c["fact"])
        if not found:
            if missing == "false":
                return False
            raise ConditionFactMissing(c["fact"])
        op, ref = c["op"], c["value"]
        if op == "eq":
            return _val_eq(val, ref)
        if op == "ne":
            return not _val_eq(val, ref)
        if op == "in":
            return any(_val_eq(val, x) for x in ref)
        if op == "not_in":
            return not any(_val_eq(val, x) for x in ref)
        if not _is_num_scalar(val):
            raise ContractError(f"non-numeric fact value for {c['fact']}: {c['op']}")
        if op == "lt":
            return val < ref
        if op == "lte":
            return val <= ref
        if op == "gt":
            return val > ref
        return val >= ref

    return bool(ev(canon))


# ---------------------------------------------------------------------------
# Join barriers and policy-skip receipts
# ---------------------------------------------------------------------------

def policy_skip_receipt(node_id, reason, *, policy_digest=None, receipt_digest=None):
    require(isinstance(node_id, str) and bool(node_id), "policy skip node id required")
    require(isinstance(reason, str) and bool(reason.strip()), "policy skip requires a non-empty reason")
    out = {
        "node": node_id, "status": "SKIPPED", "policy_skip": True, "reason": reason,
        "action": "POLICY_SKIP", "code": "POLICY_SKIP", "ready": False, "succeeded": False,
    }
    if policy_digest is not None:
        require(_is_hex64(policy_digest), "policy_digest must be sha256 hex64")
        out["policy_digest"] = policy_digest
    if receipt_digest is not None:
        require(_is_hex64(receipt_digest), "receipt_digest must be sha256 hex64")
        out["receipt_digest"] = receipt_digest
    return out


def is_policy_skip(outcome):
    """True only for an explicit SKIPPED outcome carrying policy_skip evidence and reason."""
    if not isinstance(outcome, Mapping):
        return False
    if str(outcome.get("status", "")).upper() != "SKIPPED":
        return False
    ps = outcome.get("policy_skip")
    if ps is True:
        flag_ok = True
    elif isinstance(ps, Mapping):
        flag_ok = ps.get("kind", "POLICY_SKIP") in {"POLICY_SKIP", "EXPLICIT_POLICY_SKIP"}
    else:
        flag_ok = False
    reason = outcome.get("reason") or outcome.get("skip_reason") or (
        ps.get("reason") if isinstance(ps, Mapping) else None)
    return bool(flag_ok and isinstance(reason, str) and bool(reason.strip()))


def _status_of(outcome):
    if isinstance(outcome, str):
        return outcome.upper(), ""
    if isinstance(outcome, Mapping):
        return str(outcome.get("status", "")).upper(), str(
            outcome.get("code") or outcome.get("reason_code") or "").upper()
    return "", ""


def _is_resource_wait(st, code, outcome):
    if st in {"RESOURCE_WAIT", "WAITING_RESOURCE"}:
        return True
    if st == "BLOCKED":
        if "RESOURCE" in code:
            return True
        if isinstance(outcome, Mapping):
            reason = str(outcome.get("reason") or "").lower()
            if "resource" in reason or "gpu" in reason or "显存" in reason or "资源" in reason:
                return True
            if outcome.get("resource_wait") is True:
                return True
    return False


def resolve_join(join, upstreams, *, skippable=(), parents=None):
    """Evaluate a DAG join barrier over upstream outcomes (pure, no side effects).

    Actions:
      READY            all parents satisfied (SUCCEEDED, plus allowed reasoned policy skips)
      WAIT             some parent pending/running/waiting/paused/interrupted/resource-wait
      UPSTREAM_SKIPPED (all_success only) an upstream had a valid policy skip
      BLOCKED          failure/cancel/invalid skip/unknown status on relevant parents

    Waiting, failure, cancellation, resource shortage and bare/unexplained SKIPPED
    NEVER satisfy ``success_or_explicit_policy_skip`` on a skippable parent.
    """
    require(join in JOIN_MODES, f"unsupported join mode: {join!r}")
    require(isinstance(upstreams, Mapping), "upstreams must be a mapping")
    skippable_set = set(skippable or ())
    if parents is not None:
        expected = set(parents)
    else:
        expected = set(upstreams) | skippable_set
    skippable_set &= expected

    satisfied, accepted_skips, rejected = [], [], []
    pending, failed, unknown = [], [], []
    for p in sorted(expected):
        if p not in upstreams:
            pending.append(p)
            continue
        o = upstreams[p]
        st, code = _status_of(o)
        if st == "SUCCEEDED":
            satisfied.append(p)
        elif st in {"FAILED", "CANCELLED"}:
            failed.append(p)
        elif _is_resource_wait(st, code, o):
            pending.append(p)
        elif st in {"PENDING", "READY", "RUNNING", "PAUSED", "INTERRUPTED",
                    "WAITING_EXTERNAL", "WAITING_HUMAN", "DISPATCHED", "CREATED", ""}:
            if st == "":
                unknown.append(p)
            else:
                pending.append(p)
        elif st == "SKIPPED":
            if join == SUCCESS_OR_EXPLICIT_POLICY_SKIP and p in skippable_set and is_policy_skip(o):
                satisfied.append(p)
                accepted_skips.append(p)
            else:
                rejected.append(p)
        else:
            unknown.append(p)

    def decision(action, code_, reason, ready):
        return {
            "join": join, "action": action, "ready": ready, "code": code_, "reason": reason,
            "parents": sorted(expected), "satisfied_parents": sorted(satisfied),
            "policy_skipped_parents": sorted(accepted_skips),
            "pending_parents": sorted(set(pending)), "failed_parents": sorted(failed),
            "rejected_parents": sorted(rejected),
        }

    if failed:
        return decision("BLOCKED", "UPSTREAM_FAILED",
                        f"upstream failed or cancelled: {', '.join(failed)}", False)
    if unknown:
        return decision("BLOCKED", "UNKNOWN_UPSTREAM_STATUS",
                        f"unknown upstream status for: {', '.join(unknown)}", False)

    if join == ALL_SUCCESS:
        if rejected:
            has_policy = any(is_policy_skip(upstreams[p]) for p in rejected)
            if not has_policy:
                return decision("BLOCKED", "UNEXPLAINED_SKIP",
                                "upstream SKIPPED lacks an explicit policy-skip receipt/reason", False)
            return decision("UPSTREAM_SKIPPED", "UPSTREAM_POLICY_SKIPPED",
                            f"upstream policy-skipped under all_success: {', '.join(rejected)}", False)
        if pending:
            return decision("WAIT", "UPSTREAM_PENDING",
                            f"waiting for upstream: {', '.join(sorted(set(pending)))}", False)
        return decision("READY", "JOIN_SATISFIED", "all parents SUCCEEDED", True)

    # success_or_explicit_policy_skip: required parents must SUCCEED; policy skip only
    # satisfies parents on declared conditional/skippable edges.
    if rejected:
        has_required_skip = any(p not in skippable_set for p in rejected)
        if has_required_skip:
            return decision("BLOCKED", "REQUIRED_PARENT_NOT_SUCCEEDED",
                            f"required parent not SUCCEEDED (skipped): {', '.join(rejected)}", False)
        return decision("BLOCKED", "INVALID_POLICY_SKIP",
                        "SKIPPED outcome lacks explicit policy-skip receipt and reason", False)
    if pending:
        return decision("WAIT", "UPSTREAM_PENDING",
                        f"waiting for upstream: {', '.join(sorted(set(pending)))}", False)
    return decision("READY", "JOIN_SATISFIED",
                    "all required parents SUCCEEDED and conditional parents satisfied", True)


def evaluate_task_gate(node, upstreams, facts=None, *, skippable=None, conditional_node=None):
    """Combine node condition, retry-independent failure propagation and join barrier.

    POLICY_SKIP results carry a reasoned explicit policy-skip receipt and can be fed
    directly as an upstream outcome to dependent gates. Upstream FAILED/CANCELLED is
    evaluated before node conditions so failures can never be masked as policy skips.
    """
    require(isinstance(node, Mapping), "node must be a mapping")
    facts = {} if facts is None else facts
    nid = str(node.get("id", ""))
    join = node.get("join", ALL_SUCCESS)
    skippable_list = (list(skippable) if skippable is not None
                      else list(node.get("conditional_parents") or node.get("conditional_depends_on") or ()))
    req_p = node.get("required_parents")
    cond_p = node.get("conditional_parents")
    if req_p is not None or cond_p is not None:
        expected = sorted((set(req_p or ()) | set(cond_p or ()) | set(skippable_list)))
        parents_arg = expected
        check_ids = set(expected)
    else:
        parents_arg = None
        check_ids = set(upstreams)

    def finish(d, action, status, ready, ps):
        out = dict(d)
        out.update({"node": nid, "action": action, "status": status, "ready": ready,
                    "policy_skip": ps})
        if ps:
            out["succeeded"] = False
        return out

    for p in sorted(check_ids):
        if p in upstreams:
            st, _ = _status_of(upstreams[p])
            if st in {"FAILED", "CANCELLED"}:
                jr = resolve_join(join, upstreams, skippable=skippable_list, parents=parents_arg)
                return finish(jr, "BLOCKED", "BLOCKED", False, False)

    if node.get("condition") is not None:
        try:
            ok = evaluate_condition(node["condition"], facts)
        except ConditionFactMissing as exc:
            return {
                "node": nid, "action": "WAIT", "status": "PENDING", "ready": False,
                "policy_skip": False, "code": "CONDITION_FACT_MISSING",
                "reason": str(exc), "missing_facts": [exc.fact],
            }
        if not ok:
            label = node.get("condition_name") or "predicate"
            r = policy_skip_receipt(nid, f"condition_not_satisfied:{label}")
            r["reason_detail"] = "node condition evaluated to False"
            return r

    jr = resolve_join(join, upstreams, skippable=skippable_list, parents=parents_arg)
    if jr["action"] == "READY":
        out = finish(jr, "READY", "READY", True, False)
        out["next_status"] = "READY"
        return out
    if jr["action"] == "UPSTREAM_SKIPPED":
        is_cond = (conditional_node if conditional_node is not None
                   else (node.get("condition") is not None or node.get("conditional") is True))
        if is_cond:
            skipped_from = jr.get("rejected_parents") or jr.get("policy_skipped_parents") or ["upstream"]
            return policy_skip_receipt(nid, "upstream_policy_skipped:" + ",".join(skipped_from))
        return finish(jr, "BLOCKED", "BLOCKED", False, False)
    if jr["action"] == "WAIT":
        return finish(jr, "WAIT", "PENDING", False, False)
    return finish(jr, "BLOCKED", "BLOCKED", False, False)


# ---------------------------------------------------------------------------
# Topological check (Kahn levels + Tarjan SCC cycle localization)
# ---------------------------------------------------------------------------

def _scc_cycles(ids, deps):
    """Tarjan SCCs -> deterministic cycle descriptors for cyclic SCCs."""
    idset = set(ids)
    index_of = {}
    low = {}
    stack = []
    on_stack = set()
    sccs = []
    counter = [0]
    # Iterative Tarjan to stay safe at max expanded node count.
    for root in sorted(idset):
        if root in index_of:
            continue
        work = [(root, iter(sorted(p for p in deps.get(root, ()) if p in idset)))]
        index_of[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index_of:
                    index_of[nxt] = low[nxt] = counter[0]
                    counter[0] += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(p for p in deps.get(nxt, ()) if p in idset))))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index_of[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index_of[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                sccs.append(sorted(comp))
    cycles = []
    for comp in sorted(sccs):
        comp_set = set(comp)
        cyclic = len(comp) > 1 or any(comp[0] in deps.get(comp[0], ()) for _ in (0,))
        if not cyclic:
            continue
        # Concrete closed walk inside the SCC starting at comp[0].
        walk = [comp[0]]
        seen_pos = {comp[0]: 0}
        cur = comp[0]
        while True:
            nxts = sorted(p for p in deps.get(cur, ()) if p in comp_set)
            nxt = nxts[0]
            if nxt in seen_pos:
                start = seen_pos[nxt]
                closed = walk[start:] + [nxt]
                break
            seen_pos[nxt] = len(walk)
            walk.append(nxt)
            cur = nxt
        cycles.append({"nodes": comp, "cycle": closed})
    cycles.sort(key=lambda c: c["nodes"])
    return cycles


def _topo_core(node_ids, dependencies):
    ids = sorted(set(node_ids))
    idset = set(ids)
    deps = {}
    for n in ids:
        parents = sorted(set(dependencies.get(n, ())))
        bad = [p for p in parents if p not in idset]
        if bad:
            raise ContractError(f"unknown dependency {bad[0]!r} for node {n!r}")
        deps[n] = parents
    children = {n: set() for n in ids}
    indeg = {n: 0 for n in ids}
    for n in ids:
        for p in set(deps[n]):
            if n not in children[p]:
                children[p].add(n)
                indeg[n] += 1
    ready = sorted(n for n in ids if indeg[n] == 0)
    order = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in sorted(children[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()
    cycles = []
    if len(order) != len(ids):
        emitted = set(order)
        rem = idset - emitted
        rem_deps = {n: [p for p in deps[n] if p in rem] for n in sorted(rem)}
        cycles = _scc_cycles(sorted(rem), rem_deps)
    level_of = {}
    for n in order:
        level_of[n] = 0 if not deps[n] else 1 + max(level_of[p] for p in deps[n])
    levels = []
    if order:
        levels = [[] for _ in range(max(level_of.values()) + 1)]
        for n in sorted(order):
            levels[level_of[n]].append(n)
    return order, levels, cycles


def topological_levels(node_ids, dependencies):
    """Return ``(order, levels)`` in deterministic topological order; raise on cycle/dangling."""
    order, levels, cycles = _topo_core(node_ids, dependencies)
    if cycles:
        cyc = cycles[0]["cycle"]
        exc = ContractError("dependency cycle detected: " + " -> ".join(cyc))
        exc.cycle = list(cyc)
        raise exc
    return order, levels


# ---------------------------------------------------------------------------
# Matrix validation
# ---------------------------------------------------------------------------

def _validate_matrix_spec(spec, node_id, diags):
    """Validate finite matrix axes -> dict[axis, tuple(sorted values)] or None."""
    if spec is None:
        return {}
    if type(spec) is not dict or not spec:
        diags.append(_diag("MATRIX_NOT_FINITE", "matrix must be a non-empty axes object", node=node_id, field="matrix"))
        return None
    if "axes" in spec:
        if set(spec) != {"axes"} or type(spec["axes"]) is not dict:
            diags.append(_diag("MATRIX_NOT_FINITE", "matrix axes must be a dict of finite lists", node=node_id, field="matrix"))
            return None
        axes = spec["axes"]
    else:
        axes = spec
    if not axes or len(axes) > MAX_MATRIX_AXES:
        diags.append(_diag("MATRIX_NOT_FINITE", f"matrix requires 1..{MAX_MATRIX_AXES} axes", node=node_id, field="matrix"))
        return None
    out = {}
    failed = False
    for axis in sorted(axes, key=str):
        vals = axes[axis]
        if not (isinstance(axis, str) and _CELL_KEY_RE.fullmatch(axis)):
            diags.append(_diag("MATRIX_NOT_FINITE", f"invalid matrix axis name {axis!r}",
                              node=node_id, field="matrix", axis=str(axis)))
            failed = True
            continue
        if type(vals) not in (list, tuple):
            diags.append(_diag("MATRIX_NOT_FINITE", f"axis {axis!r} must be an explicit finite list (no ranges/expressions)",
                              node=node_id, field="matrix", axis=axis))
            failed = True
            continue
        if len(vals) == 0:
            diags.append(_diag("MATRIX_NOT_FINITE", f"axis {axis!r} has no values", node=node_id, field="matrix", axis=axis))
            failed = True
            continue
        if len(vals) > MAX_AXIS_VALUES:
            diags.append(_diag("MATRIX_TOO_LARGE", f"axis {axis!r} has {len(vals)} values > {MAX_AXIS_VALUES}",
                              node=node_id, field="matrix", axis=axis, limit=MAX_AXIS_VALUES))
            failed = True
            continue
        kinds = {type(v) for v in vals}
        ok_type = False
        if kinds == {int}:
            ok_type = True
        elif kinds == {float} and all(isfinite(v) for v in vals):
            ok_type = True
        elif kinds == {bool}:
            ok_type = True
        elif kinds == {str} and all(_MATRIX_STR_RE.fullmatch(v) and v not in {"true", "false", "null"} for v in vals):
            ok_type = True
        if not ok_type:
            diags.append(_diag("MATRIX_NOT_FINITE", f"axis {axis!r} values must be homogeneous safe finite scalars",
                              node=node_id, field="matrix", axis=axis))
            failed = True
            continue
        if len(set(vals)) != len(vals):
            diags.append(_diag("MATRIX_NOT_FINITE", f"axis {axis!r} values contain duplicates",
                              node=node_id, field="matrix", axis=axis))
            failed = True
            continue
        out[axis] = tuple(sorted(vals))
    if failed:
        return None
    cells = prod(len(v) for v in out.values())
    if cells > MAX_MATRIX_CELLS:
        diags.append(_diag("MATRIX_TOO_LARGE", f"matrix expands to {cells} cells > limit {MAX_MATRIX_CELLS}",
                          node=node_id, field="matrix", cells=cells, limit=MAX_MATRIX_CELLS))
        return None
    return out


def _cells_for(base_id, axes_dict):
    if not axes_dict:
        return [({}, base_id)]
    keys = sorted(axes_dict)
    out = []
    for combo in itertools.product(*(axes_dict[k] for k in keys)):
        cell = dict(zip(keys, combo))
        out.append((cell, matrix_node_id(base_id, cell)))
    return out


# ---------------------------------------------------------------------------
# Selector parsing / cell resolution
# ---------------------------------------------------------------------------

def _split_port_ref(s):
    s = s.strip()
    if s.startswith("stage."):
        s = s[len("stage."):]
    start = s.rfind("]") + 1
    dot = s.rfind(".", start)
    if dot == -1:
        return s, None
    return s[:dot], s[dot + 1:]


def _parse_cell_token(token):
    if token in {"true", "false", "null"} or _NUM_TOKEN_RE.fullmatch(token):
        try:
            return json.loads(token)
        except ValueError:
            return token
    return token


def _parse_node_selector(sel):
    if not isinstance(sel, str) or not sel or any(ch.isspace() for ch in sel):
        return None, None, f"invalid node selector {sel!r}"
    m = _NODE_SEL_RE.fullmatch(sel)
    if not m:
        return None, None, f"invalid node selector {sel!r}"
    base, inner = m.group(1), m.group(2)
    if inner is None:
        return base, None, None
    explicit = {}
    for part in inner.split(","):
        if "=" not in part:
            return None, None, f"malformed matrix cell coordinate {part!r}"
        k, v = part.split("=", 1)
        if not _CELL_KEY_RE.fullmatch(k) or not v or k in explicit:
            return None, None, f"malformed matrix axis assignment {part!r}"
        explicit[k] = _parse_cell_token(v)
    return base, explicit, None


def _resolve_ref_cells(base_id, explicit, ctx, base_axes, cells_by_base, *, node_label, field, diags):
    if base_id not in base_axes:
        diags.append(_diag("DANGLING_DEPENDENCY", f"dependency references unknown node {base_id!r}",
                          node=node_label, field=field, target_node=base_id))
        return []
    axes = base_axes[base_id]
    if not axes:
        if explicit is not None:
            diags.append(_diag("INVALID_MATRIX_REFERENCE",
                              f"cell selector used on non-matrix node {base_id!r}",
                              node=node_label, field=field, target_node=base_id))
            return []
        return [base_id]
    if explicit is not None:
        if set(explicit) != set(axes):
            diags.append(_diag("INVALID_MATRIX_REFERENCE",
                              f"matrix selector axes {sorted(explicit)} do not match {base_id} axes {sorted(axes)}",
                              node=node_label, field=field, target_node=base_id, allowed=sorted(axes)))
            return []
        for k, v in explicit.items():
            if not any(_val_eq(v, av) for av in axes[k]):
                diags.append(_diag("DANGLING_DEPENDENCY",
                                  f"referenced matrix cell does not exist on {base_id}: {k}={v!r}",
                                  node=node_label, field=field, target_node=base_id, axis=k))
                return []
        return [matrix_node_id(base_id, explicit)]
    shared = sorted(set(axes) & set(ctx))
    matched = []
    for assignment, eid in cells_by_base[base_id]:
        if all(_val_eq(assignment[k], ctx[k]) for k in shared):
            matched.append(eid)
    return matched


# ---------------------------------------------------------------------------
# Hygiene / sanitization (L2: templates strip absolute paths, secrets, run state)
# ---------------------------------------------------------------------------

def _hygiene_scan(obj, *, node_id, prefix, diags, flagged, skip_node_keys=False):
    def walk(val, path, top_key):
        if type(val) is dict:
            for k, v in val.items():
                if type(k) is not str:
                    continue
                kn = k.lower().replace("-", "_")
                sub = f"{path}.{k}" if path else k
                flagged_here = None
                if kn in _SECRET_KEYS:
                    diags.append(_diag("SECRET_FIELD_FORBIDDEN", f"credential field {k!r} is forbidden in templates",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn in _SCRIPT_KEYS:
                    diags.append(_diag("SCRIPT_FORBIDDEN", f"executable/script field {k!r} is forbidden in declarative templates",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn in _RUNTIME_KEYS:
                    diags.append(_diag("RUNTIME_STATE_FORBIDDEN", f"runtime state field {k!r} must not be saved in templates",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn in _SAMPLE_KEYS:
                    diags.append(_diag("SAMPLE_CONTENT_FORBIDDEN", f"sample body field {k!r} must not be saved in templates",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn in _AUTHORITY_BOOL_KEYS and v is not False:
                    diags.append(_diag("EXECUTION_AUTHORITY_FORBIDDEN", f"{k!r} claims execution authority; templates are non-executing",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn in _AUTO_PROMOTE_KEYS and v:
                    diags.append(_diag("AUTO_PROMOTION_FORBIDDEN", f"{k!r} auto-promotion/auto-adoption is forbidden",
                                      node=node_id, field=sub))
                    flagged_here = True
                elif kn == "adoption_policy" and v != "HUMAN_DECISION_ONLY":
                    diags.append(_diag("AUTO_PROMOTION_FORBIDDEN", "adoption_policy must remain HUMAN_DECISION_ONLY",
                                      node=node_id, field=sub))
                    flagged_here = True
                if flagged_here:
                    if node_id is not None:
                        flagged.add((node_id, top_key if top_key is not None else k))
                    continue
                walk(v, sub, top_key if top_key is not None else k)
        elif type(val) in (list, tuple):
            for i, item in enumerate(val):
                sub = f"{path}[{i}]"
                if isinstance(item, str) and _ABS_PATH_RE.match(item):
                    diags.append(_diag("ABSOLUTE_PATH_FORBIDDEN", "absolute paths must be bound at plan time, not stored in templates",
                                      node=node_id, field=sub))
                    if node_id is not None and top_key is not None:
                        flagged.add((node_id, top_key))
                else:
                    walk(item, sub, top_key if top_key is not None else path)
        elif isinstance(val, str) and _ABS_PATH_RE.match(val):
            diags.append(_diag("ABSOLUTE_PATH_FORBIDDEN", f"absolute path value at {path} is forbidden in templates",
                              node=node_id, field=path))
            if node_id is not None and top_key is not None:
                flagged.add((node_id, top_key))

    walk(obj, prefix, None)


def sanitize_template(value):
    """Return a deep-cleaned template dict with secrets, absolute paths, run state and
    authority/auto-promotion flags removed. Does not mutate input."""
    require(type(value) is dict, "template dict required")

    def clean(v, in_execution=False):
        if type(v) is dict:
            out = {}
            for k, item in v.items():
                kn = str(k).lower().replace("-", "_")
                if kn in (_SECRET_KEYS | _SCRIPT_KEYS | _RUNTIME_KEYS | _SAMPLE_KEYS | _AUTO_PROMOTE_KEYS):
                    continue
                if kn == "adoption_policy":
                    out[k] = "HUMAN_DECISION_ONLY"
                    continue
                if kn in _AUTHORITY_BOOL_KEYS:
                    if in_execution and kn == "autostart":
                        out[k] = False
                    continue
                if isinstance(item, str) and _ABS_PATH_RE.match(item):
                    continue
                out[k] = clean(item, in_execution or kn == "execution")
            if in_execution or ("approval" in v and "autostart" in v):
                out["approval"] = "explicit_run"
                out["autostart"] = False
            return out
        if type(v) in (list, tuple):
            return [clean(x) for x in v if not (isinstance(x, str) and _ABS_PATH_RE.match(x))]
        return _json_copy(v)

    return clean(value)


# ---------------------------------------------------------------------------
# Capability / parameter / retry helpers
# ---------------------------------------------------------------------------

def _capability_registry(extra_caps=None):
    reg = dict(CAPABILITIES)
    reg.update(TEMPLATE_CAPABILITIES)
    if extra_caps:
        require(isinstance(extra_caps, Mapping), "capabilities must be a mapping")
        for k, v in extra_caps.items():
            if isinstance(v, dict) and "inputs" in v:
                ins = {pn: (pv if isinstance(pv, Port) else parse_template_port(pv)) for pn, pv in v["inputs"].items()}
                outs = {pn: (pv if isinstance(pv, Port) else parse_template_port(pv)) for pn, pv in v.get("outputs", {}).items()}
                params = tuple(v.get("params", {}).items()) if isinstance(v.get("params", {}), dict) else tuple(v.get("params", ()))
                reg[k] = cap(k, v.get("owner", "CUSTOM"), ins, outs, dict(params))
            else:
                reg[k] = v
    return reg


def _def_parts(defn):
    if isinstance(defn, Mapping):
        ins = {pn: (pv if isinstance(pv, Port) else parse_template_port(pv)) for pn, pv in defn["inputs"].items()}
        outs = {pn: (pv if isinstance(pv, Port) else parse_template_port(pv)) for pn, pv in defn.get("outputs", {}).items()}
        prm = defn.get("params", {})
        params = tuple(prm.items()) if type(prm) is dict else tuple(prm)
        return ins, outs, params
    return dict(defn.inputs), dict(defn.outputs), tuple(defn.params)


def _norm_retry(retry, node_id, diags):
    if retry is None or retry is False:
        return {"max_attempts": 1}
    if retry is True or isinstance(retry, str) or type(retry) is not dict:
        diags.append(_diag("INFINITE_RETRY_FORBIDDEN",
                          "retry must be an explicit bounded object {max_attempts: N}; unbounded/infinite retry is forbidden",
                          node=node_id, field="retry"))
        return {"max_attempts": 1}
    unknown = set(retry) - {"max_attempts", "max_retries", "backoff_seconds", "max_backoff_seconds", "infinite", "forever", "on"}
    if unknown:
        diags.append(_diag("INVALID_RETRY", f"unsupported retry fields: {sorted(unknown)}", node=node_id, field="retry"))
        return {"max_attempts": 1}
    if retry.get("infinite") is True or retry.get("forever") is True:
        diags.append(_diag("INFINITE_RETRY_FORBIDDEN", "infinite/forever retry flag is forbidden", node=node_id, field="retry"))
        return {"max_attempts": 1}
    if "max_attempts" in retry:
        ma = retry["max_attempts"]
    elif "max_retries" in retry:
        mr = retry["max_retries"]
        ma = mr + 1 if type(mr) is int and mr >= 0 else mr
    else:
        ma = None
    if type(ma) is not int:
        diags.append(_diag("INFINITE_RETRY_FORBIDDEN", "retry max_attempts must be a finite positive integer",
                          node=node_id, field="retry"))
        return {"max_attempts": 1}
    if ma <= 0:
        diags.append(_diag("INFINITE_RETRY_FORBIDDEN", f"max_attempts={ma} denotes unbounded/infinite retry; require 1..{MAX_RETRY_ATTEMPTS}",
                          node=node_id, field="retry"))
        return {"max_attempts": 1}
    if ma > MAX_RETRY_ATTEMPTS:
        diags.append(_diag("RETRY_LIMIT_EXCEEDED", f"max_attempts {ma} exceeds maximum {MAX_RETRY_ATTEMPTS}",
                          node=node_id, field="retry", limit=MAX_RETRY_ATTEMPTS))
        return {"max_attempts": MAX_RETRY_ATTEMPTS}
    out = {"max_attempts": ma}
    for bkey in ("backoff_seconds", "max_backoff_seconds"):
        if bkey in retry:
            bv = retry[bkey]
            if not numeric(bv, "number") or not (0 <= bv <= MAX_RETRY_BACKOFF_SECONDS):
                diags.append(_diag("INVALID_RETRY", f"{bkey} must be a finite number in 0..{int(MAX_RETRY_BACKOFF_SECONDS)}",
                                  node=node_id, field="retry"))
            else:
                out[bkey] = bv
    if "on" in retry:
        allowed_on = {"TRANSIENT_ERROR", "WORKER_LOST", "TIMEOUT"}
        onv = retry["on"]
        if type(onv) not in (list, tuple) or not onv or not all(isinstance(x, str) and x in allowed_on for x in onv):
            diags.append(_diag("INVALID_RETRY", f"retry.on must be a subset of {sorted(allowed_on)}",
                              node=node_id, field="retry", allowed=sorted(allowed_on)))
        else:
            out["on"] = sorted(set(onv))
    return out


def _check_param_spec_value(v, spec):
    t = spec.get("type")
    if t == "integer" and type(v) is not int:
        return False
    if t == "number" and not numeric(v, "number"):
        return False
    if t == "boolean" and type(v) is not bool:
        return False
    if t == "string" and type(v) is not str:
        return False
    if t in ("integer", "number"):
        if "minimum" in spec and v < spec["minimum"]:
            return False
        if "maximum" in spec and v > spec["maximum"]:
            return False
        if "exclusiveMinimum" in spec and v <= spec["exclusiveMinimum"]:
            return False
    vals = spec.get("enum", spec.get("values"))
    if vals is not None and not any(_val_eq(v, x) for x in vals):
        return False
    return True


def _validate_param_specs(params, diags):
    valid_specs = {}
    if type(params) is not dict:
        diags.append(_diag("INVALID_PARAMETER", "parameters must be an object", node=None, field="parameters"))
        return valid_specs
    if len(params) > MAX_PARAMS:
        diags.append(_diag("INVALID_PARAMETER", f"too many parameters (>{MAX_PARAMS})", node=None, field="parameters"))
    for name in sorted(params, key=str):
        spec = params[name]
        field = f"parameters.{name}"
        if not (isinstance(name, str) and ID_RE.fullmatch(name)):
            diags.append(_diag("INVALID_PARAMETER", f"invalid parameter name {name!r}", node=None, field=field))
            continue
        if type(spec) is not dict or spec.get("type") not in {"integer", "number", "boolean", "string"}:
            diags.append(_diag("INVALID_PARAMETER", f"parameter {name} needs type in integer/number/boolean/string",
                              node=None, field=field))
            continue
        allowed_keys = {"type", "default", "required", "minimum", "maximum", "exclusiveMinimum",
                        "enum", "values", "description"}
        if set(spec) - allowed_keys:
            diags.append(_diag("INVALID_PARAMETER", f"unsupported parameter spec keys {sorted(set(spec) - allowed_keys)}",
                              node=None, field=field))
            continue
        if "required" in spec and type(spec["required"]) is not bool:
            diags.append(_diag("INVALID_PARAMETER", "parameter required must be bool", node=None, field=field))
            continue
        t = spec["type"]
        bounds_ok = True
        if t in ("integer", "number"):
            for bk in ("minimum", "maximum", "exclusiveMinimum"):
                if bk in spec and not numeric(spec[bk], t):
                    bounds_ok = False
            if bounds_ok and "minimum" in spec and "maximum" in spec and spec["minimum"] > spec["maximum"]:
                bounds_ok = False
            if bounds_ok and "exclusiveMinimum" in spec and "maximum" in spec and spec["exclusiveMinimum"] >= spec["maximum"]:
                bounds_ok = False
        elif any(bk in spec for bk in ("minimum", "maximum", "exclusiveMinimum")):
            bounds_ok = False
        vals = spec.get("enum", spec.get("values"))
        if vals is not None:
            if type(vals) not in (list, tuple) or not (1 <= len(vals) <= 64):
                bounds_ok = False
        if not bounds_ok:
            diags.append(_diag("INVALID_PARAMETER", f"invalid bounds/enum for parameter {name}", node=None, field=field))
            continue
        # Build clean spec without enum/values on numeric checks for default check
        if "default" in spec:
            dflt = spec["default"]
            check_spec = dict(spec)
            if "enum" in check_spec and "values" in check_spec:
                check_spec.pop("values", None)
            if not _check_param_spec_value(dflt, check_spec):
                diags.append(_diag("INVALID_PARAMETER", f"default value for {name} violates type/range",
                                  node=None, field=field))
                continue
        valid_specs[name] = _json_copy(spec, "parameter spec")
    return valid_specs


# ---------------------------------------------------------------------------
# Cross-version / cross-project reference resolution
# ---------------------------------------------------------------------------

def _catalog_candidates(catalog):
    if catalog is None:
        return None
    items = []
    if isinstance(catalog, Mapping):
        for v in catalog.values():
            if type(v) in (list, tuple, set):
                items.extend(v)
            else:
                items.append(v)
    elif type(catalog) in (list, tuple, set):
        items = list(catalog)
    else:
        items = [catalog]
    norm = []
    for obj in items:
        if obj is None:
            continue
        ref = None
        if hasattr(obj, "ref") and isinstance(getattr(obj, "ref"), Mapping):
            ref = dict(obj.ref)
        elif type(obj) is dict and type(obj.get("ref")) is dict:
            ref = dict(obj["ref"])
        elif type(obj) is dict and "digest" in obj and "revision" in obj:
            rid = obj.get("id") or obj.get("method_id") or obj.get("preset_id") or obj.get("policy_id")
            ref = {"project_id": obj.get("project_id"), "kind": obj.get("kind"),
                   "id": rid, "revision": obj.get("revision"), "digest": obj.get("digest")}
        norm.append((ref, obj))
    return norm


def _validate_ref(ref, expected_kind, *, project_id, field, node, diags, catalog=None):
    ref = _norm_ref_input(ref)
    if type(ref) is not dict or set(ref) != {"project_id", "kind", "id", "revision", "digest"}:
        diags.append(_diag("INVALID_REF", f"{field} must be an exact ref with project_id/kind/id/revision/digest",
                          node=node, field=field, expected_kind=expected_kind))
        return None
    if ref["kind"] != expected_kind:
        diags.append(_diag("INVALID_REF", f"{field} kind must be {expected_kind!r}, got {ref['kind']!r}",
                          node=node, field=field))
        return None
    pid_ok = isinstance(ref["project_id"], str) and 0 < len(ref["project_id"].strip()) <= 128 and "/" not in ref["project_id"]
    id_ok = isinstance(ref["id"], str) and ID_RE.fullmatch(ref["id"]) is not None
    rev_ok = type(ref["revision"]) is int and ref["revision"] >= 1
    dg_ok = _is_hex64(ref["digest"])
    if not (pid_ok and id_ok and rev_ok and dg_ok):
        diags.append(_diag("INVALID_REF", f"{field} has invalid project_id/id/revision/digest fields",
                          node=node, field=field))
        return None
    if ref["project_id"] != project_id:
        diags.append(_diag("CROSS_PROJECT_REFERENCE",
                          f"{field} belongs to project {ref['project_id']!r}; cross-project reuse requires explicit import",
                          node=node, field=field, ref_project_id=ref["project_id"], project_id=project_id))
        return None
    cands = _catalog_candidates(catalog)
    if cands is not None:
        exact = None
        same_id = []
        for c_ref, c_obj in cands:
            if c_ref is None:
                continue
            if c_ref.get("id") == ref["id"]:
                same_id.append(c_ref)
                if (c_ref.get("revision") == ref["revision"] and c_ref.get("digest") == ref["digest"]
                        and c_ref.get("project_id") == ref["project_id"]):
                    exact = c_obj
        if exact is None:
            if same_id:
                first = same_id[0]
                diags.append(_diag("CROSS_VERSION_REFERENCE",
                                  f"{field} pins revision {ref['revision']} digest {ref['digest'][:12]}… "
                                  f"but resolved object has revision {first.get('revision')} digest {str(first.get('digest'))[:12]}…",
                                  node=node, field=field,
                                  expected_revision=ref["revision"], actual_revision=first.get("revision"),
                                  expected_digest=ref["digest"], actual_digest=first.get("digest")))
            else:
                diags.append(_diag("UNRESOLVED_REFERENCE",
                                  f"{field} id {ref['id']!r} not found in supplied catalog",
                                  node=node, field=field, ref_id=ref["id"]))
            return None
        return exact
    return None


# ---------------------------------------------------------------------------
# Graph identity / digest helpers
# ---------------------------------------------------------------------------

def _graph_identity(dag):
    node_proj = []
    for n in sorted(dag["nodes"], key=lambda x: x["id"]):
        node_proj.append({
            k: n[k] for k in (
                "id", "kind", "capability", "inputs", "input_ports", "output_ports",
                "parameters", "join", "condition", "retry",
                "method_ref", "preset_ref", "protocol_digest", "depends_on",
                "conditional_parents", "required_parents",
            ) if k in n
        })
    edge_proj = [
        {k: e.get(k) for k in ("source_node", "source_slot", "target_node", "source_port",
                               "target_port", "kind", "conditional")}
        for e in sorted(dag["edges"], key=lambda x: canonical(
            {k: x.get(k) for k in ("source_node", "source_slot", "target_node", "source_port",
                                   "target_port", "kind", "conditional")}))
    ]
    return {
        "schema": DAG_SCHEMA, "project_id": dag["project_id"], "template_id": dag["template_id"],
        "nodes": node_proj, "edges": edge_proj, "dependencies": dag["dependencies"],
        "dependents": dag["dependents"], "joins": dag["joins"], "order": dag["order"],
        "levels": dag["levels"], "slots": dag["slots"], "parameters": dag["parameters"],
        "protocol": dag["protocol"],
    }


# ---------------------------------------------------------------------------
# Main compiler
# ---------------------------------------------------------------------------

def _validate_slots(t_slots, extra_types, diags):
    # Slots validation.
    slot_ports = {}   # name -> Port
    slot_specs_out = {}
    raw_slots = t_slots if type(t_slots) in (tuple, list) else None
    if raw_slots is None or len(raw_slots) > MAX_SLOTS:
        diags.append(_diag("INVALID_FIELD", "slots must be a list/dict of <=64 slots", node=None, field="slots"))
        raw_slots = []
    for i, s in enumerate(raw_slots):
        if type(s) is not dict:
            diags.append(_diag("INVALID_FIELD", "slot entry must be an object", node=None, field=f"slots[{i}]"))
            continue
        sname = s.get("name")
        if not (isinstance(sname, str) and ID_RE.fullmatch(sname)):
            diags.append(_diag("INVALID_IDENTIFIER", f"invalid slot name {sname!r}", node=None, field=f"slots[{i}].name"))
            continue
        req = s.get("required", True)
        if type(req) is not bool:
            diags.append(_diag("INVALID_FIELD", "slot required must be bool", node=None, field=f"slots[{i}].required"))
            continue
        if sname in slot_ports:
            diags.append(_diag("DUPLICATE_SLOT", f"duplicate input slot {sname!r}", node=None, field=f"slots.{sname}"))
            continue
        try:
            p = parse_template_port(s.get("port"), extra_types=extra_types, field=f"slots.{sname}")
        except FieldError as exc:
            diags.append(_diag(exc.code, f"slot {sname}: {exc.reason}", node=None, field=f"slots.{sname}", slot=sname))
            continue
        slot_ports[sname] = p
        slot_specs_out[sname] = {**template_port_dict(p), "required": req}

    return slot_ports, slot_specs_out


def _resolve_base_ports_and_params(t, base_nodes, base_kind, base_cap, base_in, base_out,
                                  base_axes, base_meta_flags, cap_reg, extra_types, param_specs, diags):
    # Resolve input/output port specs per base node.
    for nid, raw in base_nodes.items():
        cap_id = base_cap[nid]
        kind = base_kind[nid]
        defn_in, defn_out, defn_params = ({}, {}, ())
        known_cap = cap_id in cap_reg
        if known_cap:
            try:
                defn_in, defn_out, defn_params = _def_parts(cap_reg[cap_id])
            except FieldError as exc:
                diags.append(_diag(exc.code, exc.reason, node=nid, field="capability"))
                known_cap = False
        base_meta_flags[nid]["defn_params"] = dict(defn_params)
        base_meta_flags[nid]["known_cap"] = known_cap

        in_ports = {}
        for pn, p in defn_in.items():
            in_ports[pn] = (p, True, False)
        raw_ip = raw.get("input_ports")
        if raw_ip is not None and type(raw_ip) is not dict:
            diags.append(_diag("INVALID_PORT", "input_ports must be an object", node=nid, field="input_ports"))
            raw_ip = {}
        for pn, pspec in (raw_ip or {}).items():
            f = f"input_ports.{pn}"
            if not (isinstance(pn, str) and _PORT_NAME_RE.fullmatch(pn)):
                diags.append(_diag("INVALID_PORT", f"invalid input port name {pn!r}", node=nid, field=f))
                continue
            try:
                p = parse_template_port(pspec, extra_types=extra_types, field=f)
            except FieldError as exc:
                diags.append(_diag(exc.code, exc.reason, node=nid, field=f))
                continue
            req = pspec.get("required", True) if type(pspec) is dict else True
            mult = pspec.get("multiple", False) if type(pspec) is dict else False
            if type(req) is not bool or type(mult) is not bool:
                diags.append(_diag("INVALID_PORT", f"port {pn} required/multiple must be bool", node=nid, field=f))
                continue
            if known_cap and pn not in defn_in:
                diags.append(_diag("INVALID_PORT", f"port {pn!r} is not declared by capability {cap_id}",
                                  node=nid, field=f, port=pn, allowed=sorted(defn_in)))
                continue
            if known_cap and not compatible(p, defn_in[pn]):
                diags.append(_diag("INVALID_PORT", f"declared port {pn!r} is incompatible with capability input port",
                                  node=nid, field=f, port=pn))
                continue
            in_ports[pn] = (p, req, mult)

        out_ports = {}
        for pn, p in defn_out.items():
            out_ports[pn] = p
        raw_op = raw.get("output_ports")
        if raw_op is not None and type(raw_op) is not dict:
            diags.append(_diag("INVALID_PORT", "output_ports must be an object", node=nid, field="output_ports"))
            raw_op = {}
        for pn, pspec in (raw_op or {}).items():
            f = f"output_ports.{pn}"
            if not (isinstance(pn, str) and _PORT_NAME_RE.fullmatch(pn)):
                diags.append(_diag("INVALID_PORT", f"invalid output port name {pn!r}", node=nid, field=f))
                continue
            try:
                p = parse_template_port(pspec, extra_types=extra_types, field=f)
            except FieldError as exc:
                diags.append(_diag(exc.code, exc.reason, node=nid, field=f))
                continue
            if known_cap and pn not in defn_out:
                diags.append(_diag("INVALID_PORT", f"output port {pn!r} is not declared by capability {cap_id}",
                                  node=nid, field=f, port=pn, allowed=sorted(defn_out)))
                continue
            if known_cap and not compatible(p, defn_out[pn]):
                diags.append(_diag("INVALID_PORT", f"declared output port {pn!r} is incompatible with capability output",
                                  node=nid, field=f, port=pn))
                continue
            out_ports[pn] = p

        # Infer undeclared input ports from bindings only when capability is generic/unknown and no explicit declaration.
        if not in_ports and not known_cap and base_meta_flags[nid]["raw_inputs"]:
            for pn in base_meta_flags[nid]["raw_inputs"]:
                if isinstance(pn, str):
                    # Provisional permissive placeholder resolved to source port later; explicit slot default if possible.
                    in_ports[pn] = (None, True, False)

        if kind == "human" and not out_ports:
            diags.append(_diag("HUMAN_OUTPUT_REQUIRED", "human task must declare typed output receipt ports",
                              node=nid, field="output_ports"))
        if kind == "external" and not out_ports:
            diags.append(_diag("EXTERNAL_OUTPUT_REQUIRED", "external task must declare typed output manifest/receipt ports",
                              node=nid, field="output_ports"))

        base_in[nid] = in_ports
        base_out[nid] = out_ports

    # Validate node parameters against specs / capability param types (pre-matrix substitution check).
    for nid, raw in base_nodes.items():
        nparams = raw.get("parameters", {})
        if nparams is None:
            nparams = {}
        if type(nparams) is not dict:
            diags.append(_diag("INVALID_PARAMETER", "node parameters must be an object", node=nid, field="parameters"))
            continue
        dparams = base_meta_flags[nid]["defn_params"]
        for pk in sorted(nparams, key=str):
            f = f"parameters.{pk}"
            pv = nparams[pk]
            if dparams and pk not in dparams:
                diags.append(_diag("INVALID_PARAMETER", f"parameter {pk!r} is not declared for capability {base_cap[nid]}",
                                  node=nid, field=f, allowed=sorted(dparams)))
                continue
            if isinstance(pv, str) and pv.startswith("param."):
                pname = pv[6:]
                if pname not in t.parameters or pname not in param_specs:
                    diags.append(_diag("INVALID_PARAMETER", f"unknown template parameter reference {pv!r}",
                                      node=nid, field=f))
                elif pk in dparams and param_specs[pname].get("type") != dparams[pk]:
                    diags.append(_diag("INVALID_PARAMETER", f"parameter {pname} type mismatches {pk} ({dparams[pk]})",
                                      node=nid, field=f))
            elif type(pv) is dict and set(pv) == {"matrix"}:
                if pv["matrix"] not in base_axes[nid]:
                    diags.append(_diag("INVALID_MATRIX_REFERENCE", f"parameter references undeclared matrix axis {pv['matrix']!r}",
                                      node=nid, field=f))
            elif type(pv) is dict and set(pv) == {"param"} and isinstance(pv["param"], str):
                if pv["param"] not in param_specs:
                    diags.append(_diag("INVALID_PARAMETER", f"unknown template parameter reference param.{pv['param']}",
                                      node=nid, field=f))
            else:
                if pk in dparams and dparams[pk] in ("integer", "number") and not numeric(pv, dparams[pk]):
                    diags.append(_diag("INVALID_PARAMETER", f"parameter {pk} expects {dparams[pk]} literal",
                                      node=nid, field=f))
                elif pk in dparams and dparams[pk] == "integer" and isinstance(pv, str) and not pv.startswith("param."):
                    diags.append(_diag("INVALID_PARAMETER", f"parameter {pk} expects integer", node=nid, field=f))


def _collect_expanded_edges(base_nodes, base_in, base_meta_flags, cells_by_base, base_axes,
                           slot_ports, base_out, exp_base, exp_cell, edge_list, diags):
    # Collect expanded data edges and control dependencies.
    # data_cands: list of dicts {src_kind ('slot'|'node'), src_id (slot name or src eid), src_port, dst_eid, dst_port, cond, field, node_base}
    data_cands = []
    ctrl_cands = []  # {src_eid, dst_eid, cond, field, node_base}

    def resolve_selector_cells(sel_str, ctx, node_label, field):
        if sel_str in base_axes and not base_axes[sel_str]:
            return [sel_str]
        base_id, explicit, err = _parse_node_selector(sel_str)
        if err:
            diags.append(_diag("DANGLING_DEPENDENCY", err, node=node_label, field=field,
                              target_node=base_id or sel_str))
            return []
        return _resolve_ref_cells(base_id, explicit, ctx, base_axes, cells_by_base,
                                  node_label=node_label, field=field, diags=diags)

    for nid in sorted(base_nodes):
        raw = base_nodes[nid]
        in_ports = base_in[nid]
        raw_inputs = base_meta_flags[nid]["raw_inputs"]
        if base_meta_flags[nid]["raw_inputs_bad"]:
            diags.append(_diag("INVALID_PORT", "node inputs must be an object", node=nid, field="inputs"))

        for assignment, eid in cells_by_base[nid]:
            for in_port in sorted(raw_inputs, key=str):
                val = raw_inputs[in_port]
                f = f"inputs.{in_port}"
                # Bindings may be a list only for multiple ports; otherwise single value.
                is_mult = isinstance(in_port, str) and in_ports.get(in_port, (None, True, False))[2]
                if type(val) in (list, tuple):
                    if not is_mult:
                        diags.append(_diag("PORT_MULTIPLE_BINDINGS", f"input port {in_port} is not multiple=True",
                                          node=nid, field=f, port=in_port))
                        continue
                    items = list(val)
                else:
                    items = [val]
                for item in items:
                    cond_override = None
                    if type(item) is dict and "ref" in item:
                        cond_override = item.get("conditional")
                        ref_str = item["ref"] if isinstance(item["ref"], str) else ""
                        if cond_override is not None and type(cond_override) is not bool:
                            diags.append(_diag("INVALID_PORT", "binding conditional must be bool", node=nid, field=f))
                            cond_override = False
                    elif isinstance(item, str):
                        ref_str = _canon_ref_str(item)
                    else:
                        diags.append(_diag("INVALID_PORT", f"invalid input binding for {in_port!r}", node=nid, field=f))
                        continue
                    if not isinstance(in_port, str) or in_port not in in_ports:
                        diags.append(_diag("INVALID_PORT", f"unknown input port {in_port!r} on node {nid}",
                                          node=nid, field=f, port=str(in_port), allowed=sorted(in_ports)))
                        continue
                    if ref_str.startswith("input.") or ref_str.startswith("slot."):
                        sname = ref_str.split(".", 1)[1]
                        if sname not in slot_ports:
                            diags.append(_diag("DANGLING_DEPENDENCY", f"binding references unknown input slot {sname!r}",
                                              node=nid, field=f, slot=sname))
                            continue
                        cond_flag = cond_override if cond_override is not None else (not in_ports[in_port][1])
                        data_cands.append({
                            "src_kind": "slot", "src_id": sname, "src_port": None,
                            "dst_eid": eid, "dst_port": in_port, "cond": cond_flag,
                            "field": f, "node_base": nid, "dst_port_obj": in_ports[in_port][0],
                        })
                        continue
                    node_sel, out_port = _split_port_ref(ref_str)
                    if out_port is None or not out_port:
                        diags.append(_diag("INVALID_PORT", f"input binding {ref_str!r} must reference 'node.out_port' or 'input.slot'",
                                          node=nid, field=f, port=in_port))
                        continue
                    # Source node existence check without duplicate dangling per cell: resolve once per base? Resolve per cell context.
                    src_eids = resolve_selector_cells(node_sel, assignment, nid, f)
                    # Determine source base from selector (if base missing resolve_selector_cells already emitted diagnostic)
                    src_base, _, _ = _parse_node_selector(node_sel)
                    if src_base in base_nodes and out_port not in base_out[src_base]:
                        # Report once per (nid, in_port, out_port, src_base)
                        data_cands.append({
                            "__invalid_port__": True, "src_base": src_base, "out_port": out_port,
                            "node_base": nid, "field": f, "dst_port": in_port,
                        })
                        continue
                    cond_flag = cond_override if cond_override is not None else (not in_ports[in_port][1])
                    for seid in src_eids:
                        data_cands.append({
                            "src_kind": "node", "src_id": seid, "src_port": out_port,
                            "dst_eid": eid, "dst_port": in_port, "cond": cond_flag,
                            "field": f, "node_base": nid, "dst_port_obj": in_ports[in_port][0],
                        })

        # depends_on entries
        for idx, dep in enumerate(base_meta_flags[nid]["raw_deps"]):
            f = f"depends_on[{idx}]"
            cond_flag = False
            tport = sport = None
            if isinstance(dep, str):
                node_sel, p_suffix = _split_port_ref(dep)
                if p_suffix is not None or dep.startswith(("input.", "slot.")):
                    diags.append(_diag("DANGLING_DEPENDENCY",
                                      f"depends_on expects node ids (port bindings belong in inputs/edges), got {dep!r}",
                                      node=nid, field=f, target_node=dep))
                    continue
            elif type(dep) is dict:
                sel_raw = dep.get("node")
                if not isinstance(sel_raw, str):
                    diags.append(_diag("DANGLING_DEPENDENCY", "depends_on object requires string node",
                                      node=nid, field=f))
                    continue
                node_sel = _node_sel_str(sel_raw, dep.get("matrix")) if dep.get("matrix") is not None else sel_raw
                cond_flag = dep.get("conditional", dep.get("allow_policy_skip", False))
                if type(cond_flag) is not bool:
                    diags.append(_diag("INVALID_DEPENDENCY", "dependency conditional must be bool", node=nid, field=f))
                    cond_flag = False
                tport, sport = dep.get("input"), dep.get("port")
                if (tport is None) != (sport is None):
                    diags.append(_diag("INVALID_DEPENDENCY", "depends_on with port binding requires both input and port",
                                      node=nid, field=f))
                    tport = sport = None
            else:
                diags.append(_diag("DANGLING_DEPENDENCY", f"invalid depends_on entry {dep!r}", node=nid, field=f))
                continue

            for assignment, eid in cells_by_base[nid]:
                src_eids = resolve_selector_cells(node_sel, assignment, nid, f)
                for seid in src_eids:
                    ctrl_cands.append({"src_eid": seid, "dst_eid": eid, "cond": cond_flag,
                                       "field": f, "node_base": nid})
                    if tport is not None and sport is not None:
                        if tport not in in_ports or sport not in base_out[exp_base[seid]]:
                            diags.append(_diag("INVALID_PORT", f"depends_on port binding {sport}->{tport} invalid",
                                              node=nid, field=f, port=tport))
                        else:
                            data_cands.append({
                                "src_kind": "node", "src_id": seid, "src_port": sport,
                                "dst_eid": eid, "dst_port": tport, "cond": cond_flag,
                                "field": f, "node_base": nid, "dst_port_obj": in_ports[tport][0],
                            })

    # Top-level edges.
    for i, e in enumerate(edge_list):
        fbase = f"edges[{i}]"
        if type(e) is not dict:
            diags.append(_diag("INVALID_EDGE", "edge entry must be an object", node=None, field=fbase))
            continue
        for k in e:
            if k not in _EDGE_KEYS:
                diags.append(_diag("UNKNOWN_FIELD", f"unsupported edge field {k!r}", node=None, field=f"{fbase}.{k}"))
        cond_raw = e.get("conditional", e.get("allow_policy_skip", False))
        if type(cond_raw) is not bool:
            diags.append(_diag("INVALID_EDGE", "edge conditional must be bool", node=None, field=f"{fbase}.conditional"))
            cond_raw = False
        src_s = e.get("source")
        tgt_s = e.get("target")
        if not isinstance(src_s, str) or not isinstance(tgt_s, str):
            diags.append(_diag("INVALID_EDGE", "edge source and target must be strings", node=None, field=fbase))
            continue

        # Resolve target options: list of (dst_eid, dst_base, in_port) (None port = control target)
        if tgt_s.startswith(("input.", "slot.")):
            diags.append(_diag("INVALID_EDGE", "edge target cannot be an input slot", node=None, field=f"{fbase}.target"))
            continue
        tgt_node_sel, tgt_port = _split_port_ref(tgt_s)
        if tgt_node_sel in base_axes and not base_axes[tgt_node_sel]:
            tgt_base_id, tgt_explicit = tgt_node_sel, None
            tgt_err = None
        else:
            tgt_base_id, tgt_explicit, tgt_err = _parse_node_selector(tgt_node_sel)
        if tgt_err or tgt_base_id not in base_nodes:
            diags.append(_diag("DANGLING_DEPENDENCY", f"edge targets unknown or invalid node {tgt_base_id or tgt_node_sel!r}",
                              node=None, field=f"{fbase}.target", target_node=tgt_base_id or tgt_node_sel))
            continue
        tgt_cells = []
        for assignment, teid in cells_by_base[tgt_base_id]:
            # Filter by explicit matrix selector if given.
            if tgt_explicit is not None:
                # Match exact cell via matrix_node_id comparison after key check
                t_axes = base_axes[tgt_base_id]
                if set(tgt_explicit) != set(t_axes):
                    diags.append(_diag("INVALID_MATRIX_REFERENCE", f"target matrix axes mismatch on {tgt_base_id}",
                                      node=tgt_base_id, field=f"{fbase}.target"))
                    tgt_cells = None
                    break
                target_eid = matrix_node_id(tgt_base_id, tgt_explicit)
                if teid != target_eid:
                    continue
            tgt_cells.append((teid, tgt_base_id))
        if tgt_cells is None:
            continue
        if tgt_explicit is not None and not tgt_cells:
            diags.append(_diag("DANGLING_DEPENDENCY", f"edge targets non-existent matrix cell {tgt_node_sel!r}",
                              node=tgt_base_id, field=f"{fbase}.target", target_node=tgt_node_sel))
            continue

        is_slot_src = src_s.startswith(("input.", "slot."))
        src_slot_name = src_s.split(".", 1)[1] if is_slot_src else None
        src_base_id = src_out_port = None
        src_options = []  # (src_eid_or_None, src_base_or_None)
        if is_slot_src:
            if src_slot_name not in slot_ports:
                diags.append(_diag("DANGLING_DEPENDENCY", f"edge source references unknown input slot {src_slot_name!r}",
                                  node=tgt_base_id, field=f"{fbase}.source", slot=src_slot_name))
                continue
            src_options = [(None, None)]
        else:
            src_node_sel, src_out_port = _split_port_ref(src_s)
            if src_node_sel in base_axes and not base_axes[src_node_sel]:
                src_base_id, src_explicit, s_err = src_node_sel, None, None
            else:
                src_base_id, src_explicit, s_err = _parse_node_selector(src_node_sel)
            if s_err or src_base_id not in base_nodes:
                diags.append(_diag("DANGLING_DEPENDENCY", f"edge source references unknown node {src_base_id or src_node_sel!r}",
                                  node=tgt_base_id, field=f"{fbase}.source", target_node=src_base_id or src_node_sel))
                continue
            if src_explicit is not None:
                t_axes = base_axes[src_base_id]
                if set(src_explicit) != set(t_axes):
                    diags.append(_diag("INVALID_MATRIX_REFERENCE", f"source matrix axes mismatch on {src_base_id}",
                                      node=tgt_base_id, field=f"{fbase}.source"))
                    continue
                target_sid = matrix_node_id(src_base_id, src_explicit)
                src_eids_all = [sid for _, sid in cells_by_base[src_base_id] if sid == target_sid]
                if not src_eids_all:
                    diags.append(_diag("DANGLING_DEPENDENCY", f"edge source cell {src_node_sel!r} does not exist",
                                      node=tgt_base_id, field=f"{fbase}.source", target_node=src_base_id))
                    continue
            else:
                src_eids_all = [sid for _, sid in cells_by_base[src_base_id]]
            src_options = [(sid, src_base_id) for sid in src_eids_all]

        # Pair source and target respecting shared matrix axes (or explicit selectors).
        for sid, sb in src_options:
            s_assign = exp_cell.get(sid, {}) if sid is not None else {}
            for teid, tb in tgt_cells:
                t_assign = exp_cell.get(teid, {})
                shared_axes = (set(base_axes[sb]) & set(base_axes[tb])) if (sb is not None and tb is not None) else set()
                if any(not _val_eq(s_assign[k], t_assign[k]) for k in shared_axes):
                    continue
                if src_out_port is not None and tgt_port is None:
                    diags.append(_diag("TARGET_PORT_REQUIRED", "data-carrying edge must target a specific input port (node.port)",
                                      node=tb, field=f"{fbase}.target", source=src_s))
                    continue
                if is_slot_src and tgt_port is None:
                    diags.append(_diag("TARGET_PORT_REQUIRED", "input slot binding must target a specific input port (node.port)",
                                      node=tb, field=f"{fbase}.target"))
                    continue
                if src_out_port is None and not is_slot_src and tgt_port is not None:
                    diags.append(_diag("INVALID_PORT", "control-only source cannot bind typed input port",
                                      node=tb, field=f"{fbase}.source", port=tgt_port))
                    continue
                if tgt_port is not None and tgt_port not in base_in[tb]:
                    # Infer if generic unknown input port
                    diags.append(_diag("INVALID_PORT", f"unknown input port {tgt_port!r} on node {tb}",
                                      node=tb, field=f"{fbase}.target", port=tgt_port, allowed=sorted(base_in[tb])))
                    continue
                if src_out_port is not None and src_out_port not in base_out[sb]:
                    diags.append(_diag("INVALID_PORT", f"unknown output port {src_out_port!r} on node {sb}",
                                      node=tb, field=f"{fbase}.source", port=src_out_port, allowed=sorted(base_out[sb])))
                    continue
                if tgt_port is None:
                    ctrl_cands.append({"src_eid": sid, "dst_eid": teid, "cond": cond_raw,
                                       "field": fbase, "node_base": tb})
                else:
                    if is_slot_src:
                        data_cands.append({
                            "src_kind": "slot", "src_id": src_slot_name, "src_port": None,
                            "dst_eid": teid, "dst_port": tgt_port, "cond": cond_raw,
                            "field": f"{fbase}.target", "node_base": tb, "dst_port_obj": base_in[tb][tgt_port][0],
                        })
                    else:
                        data_cands.append({
                            "src_kind": "node", "src_id": sid, "src_port": src_out_port,
                            "dst_eid": teid, "dst_port": tgt_port, "cond": cond_raw,
                            "field": f"{fbase}.target", "node_base": tb, "dst_port_obj": base_in[tb][tgt_port][0],
                        })

    # Filter __invalid_port__ markers into diagnostics (deduped by tuple).
    seen_src_port_err = set()
    filtered_data = []
    for c in data_cands:
        if c.get("__invalid_port__"):
            key = (c["node_base"], c["dst_port"], c["src_base"], c["out_port"])
            if key not in seen_src_port_err:
                seen_src_port_err.add(key)
                diags.append(_diag("INVALID_PORT",
                                  f"unknown output port {c['out_port']!r} on source node {c['src_base']}",
                                  node=c["node_base"], field=c["field"], port=c["out_port"],
                                  source_node=c["src_base"], allowed=sorted(base_out[c["src_base"]])))
            continue
        filtered_data.append(c)
    data_cands = filtered_data

    # Infer port types for provisional undeclared ports on generic nodes.
    for nid in base_nodes:
        for pn, (pobj, req, mult) in list(base_in[nid].items()):
            if pobj is None:
                # Find first candidate data edge into (any eid of nid, pn)
                target_eids = {eid for assignment, eid in cells_by_base[nid]}
                src_c = next((c for c in data_cands if c["dst_eid"] in target_eids and c["dst_port"] == pn), None)
                if src_c is not None:
                    actual = slot_ports[src_c["src_id"]] if src_c["src_kind"] == "slot" else base_out[exp_base[src_c["src_id"]]][src_c["src_port"]]
                    base_in[nid][pn] = (actual, req, mult)

    return data_cands, ctrl_cands


def _build_pair_graph_and_checks(exp_nodes, exp_base, data_cands, ctrl_cands, base_in, base_out,
                                base_kind, base_cap, base_human, base_handoff, base_nodes, cells_by_base,
                                base_meta_flags, slot_ports, base_protocol_digest,
                                proto_pin_digest, effective_proto_digest, diags):
    # Pair dependencies (node-to-node): cond_pair[(src_eid, dst_eid)] accumulates AND of cond flags.
    pair_conds = {}
    for c in data_cands:
        if c["src_kind"] != "node":
            continue
        key = (c["src_id"], c["dst_eid"])
        pair_conds[key] = pair_conds.get(key, True) and bool(c["cond"])
    for c in ctrl_cands:
        key = (c["src_eid"], c["dst_eid"])
        pair_conds[key] = pair_conds.get(key, True) and bool(c["cond"])

    dependencies = {eid: set() for eid in exp_nodes}
    dependents = {eid: set() for eid in exp_nodes}
    for (src, dst) in pair_conds:
        dependencies[dst].add(src)
        dependents[src].add(dst)

    # Multiple binding & port type compatibility & conditional-required-port checks.
    bindings_by_target = {}
    for c in data_cands:
        key = (c["dst_eid"], c["dst_port"], c["src_kind"], c["src_id"], c["src_port"])
        bindings_by_target.setdefault(key, c)  # dedupe identical bindings

    port_bindings = {}
    for key, c in bindings_by_target.items():
        port_bindings.setdefault((c["dst_eid"], c["dst_port"]), []).append(c)

    reported_multi = set()
    reported_cond_req = set()
    for (dst_eid, in_port), cands in sorted(port_bindings.items()):
        tb = exp_base[dst_eid]
        pobj, req, mult = base_in[tb][in_port]
        src_keys = sorted({(c["src_kind"], c["src_id"], c["src_port"]) for c in cands}, key=str)
        if len(src_keys) > 1 and not mult and (tb, in_port) not in reported_multi:
            reported_multi.add((tb, in_port))
            diags.append(_diag("PORT_MULTIPLE_BINDINGS",
                              f"input port {in_port!r} on node {tb} receives {len(src_keys)} sources but multiple=False",
                              node=tb, field=f"inputs.{in_port}", port=in_port, sources=len(src_keys)))
        if pobj is not None:
            for c in cands:
                actual = slot_ports[c["src_id"]] if c["src_kind"] == "slot" else base_out[exp_base[c["src_id"]]][c["src_port"]]
                if not compatible(actual, pobj):
                    diags.append(_diag("PORT_MISMATCH",
                                      f"input port {in_port} on node {tb} expects {template_port_dict(pobj)} but got {template_port_dict(actual)}",
                                      node=tb, field=c["field"], port=in_port,
                                      expected=template_port_dict(pobj), actual=template_port_dict(actual)))
        for c in cands:
            if c["cond"] and req and (tb, in_port) not in reported_cond_req:
                reported_cond_req.add((tb, in_port))
                diags.append(_diag("CONDITIONAL_REQUIRED_PORT",
                                  f"input port {in_port!r} on node {tb} is required but bound to a policy-skippable conditional source; use a control dependency or optional port",
                                  node=tb, field=c["field"], port=in_port))

    # Required input bindings per base node (aggregating affected expanded ids).
    missing_req = {}
    for nid in sorted(base_nodes):
        for in_port, (pobj, req, mult) in base_in[nid].items():
            if req:
                missing_eids = []
                for assignment, eid in cells_by_base[nid]:
                    if not any(c["dst_port"] == in_port for c in data_cands if c["dst_eid"] == eid):
                        missing_eids.append(eid)
                if missing_eids:
                    diags.append(_diag("MISSING_REQUIRED_INPUT",
                                      f"required input port {in_port!r} on node {nid} is not bound",
                                      node=nid, field=f"inputs.{in_port}", port=in_port,
                                      expanded_nodes=missing_eids[:16]))

    # Topological check AFTER expansion.
    dep_lists = {eid: sorted(dependencies[eid]) for eid in exp_nodes}
    try:
        order, levels, cycles = _topo_core(list(exp_nodes), dep_lists)
    except ContractError as exc:
        diags.append(_diag("DANGLING_DEPENDENCY", str(exc), node=None, field="dependencies"))
        order, levels, cycles = [], [], []
    if cycles:
        for cyc in cycles:
            cyc_nodes = cyc["cycle"]
            cyc_bases = sorted({exp_base.get(x, x) for x in cyc_nodes[:-1]})
            first_exp = cyc_nodes[0]
            diags.append(_diag("DEPENDENCY_CYCLE",
                              "dependency cycle detected after expansion: " + " -> ".join(cyc_nodes),
                              node=exp_base.get(first_exp, first_exp), field="depends_on",
                              cycle=cyc_nodes, expanded_cycle=cyc_nodes, nodes=cyc_bases))

    # Ancestor base ids per expanded node for candidate-completeness checks.
    ancestors_cache = {}

    def ancestors_of(eid):
        if eid in ancestors_cache:
            return ancestors_cache[eid]
        seen = set()
        stack = list(dep_lists.get(eid, ()))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(dep_lists.get(cur, ()))
        ancestors_cache[eid] = seen
        return seen

    reported_static = set()

    def static_once(key, fn):
        if key not in reported_static:
            reported_static.add(key)
            fn()

    for eid in sorted(exp_nodes):
        n = exp_nodes[eid]
        nid = n["base_id"]
        kind = n["kind"]
        join = n["join"]
        parents = dep_lists[eid]
        cond_parents = sorted(p for p in parents if pair_conds.get((p, eid), False))
        req_parents = sorted(set(parents) - set(cond_parents))
        n["depends_on"] = list(parents)
        n["conditional_parents"] = cond_parents
        n["required_parents"] = req_parents

        # Input port binding view on node.
        port_in = base_in[nid]
        in_view = {}
        for pn in sorted(port_in):
            pobj, req, mult = port_in[pn]
            entries = [c for (d_eid, d_port), cs in port_bindings.items() if d_eid == eid and d_port == pn for c in cs]
            # dedupe & sort deterministically
            uniq = {}
            for c in entries:
                label = f"input.{c['src_id']}" if c["src_kind"] == "slot" else f"{c['src_id']}.{c['src_port']}"
                uniq[label] = label
            labels = sorted(uniq)
            in_view[pn] = labels if mult else (labels[0] if labels else None)
        n["inputs"] = {k: v for k, v in in_view.items() if v is not None}
        # Also include explicit port declarations on ports view.
        n["input_ports"] = {
            pn: {**(template_port_dict(port_in[pn][0]) if port_in[pn][0] is not None else {"type": None}),
                 "required": port_in[pn][1], "multiple": port_in[pn][2]}
            for pn in sorted(port_in)
        }
        n["output_ports"] = {pn: template_port_dict(p) for pn, p in sorted(base_out[nid].items())}
        n["outputs"] = {pn: (d["type"] if isinstance(d["type"], str) else d["type"]) for pn, d in n["output_ports"].items()}

        if kind == "human":
            n["executor"] = "human"
            n["task_mode"] = "human_gate"
            n["auto_execute"] = False
            n["human_gate"] = True
            n["mandatory_human_gate"] = base_meta_flags[nid]["mandatory_human_gate"]
            n["waits_external"] = False
            n["release_lease_on_wait"] = True
            n["seal_cursor_on_wait"] = True
            n["human"] = base_human[nid]
            n["handoff"] = None
        elif kind == "external":
            n["executor"] = "external"
            n["task_mode"] = "external_handoff"
            n["auto_execute"] = False
            n["human_gate"] = False
            n["mandatory_human_gate"] = False
            n["waits_external"] = True
            n["release_lease_on_wait"] = True
            n["seal_cursor_on_wait"] = True
            n["initial_wait_status"] = "WAITING_EXTERNAL"
            n["handoff"] = base_handoff[nid]
            n["human"] = None
        elif kind == "selection":
            n["executor"] = "native"
            n["task_mode"] = "selection"
            n["auto_execute"] = False
            n["human_gate"] = False
            n["mandatory_human_gate"] = False
            n["waits_external"] = False
            n["release_lease_on_wait"] = True
            n["seal_cursor_on_wait"] = True
            n["adoption_policy"] = "HUMAN_DECISION_ONLY"
            n["handoff"] = None
            n["human"] = None
        else:
            n["executor"] = "native"
            n["task_mode"] = "compute"
            n["auto_execute"] = False
            n["human_gate"] = False
            n["mandatory_human_gate"] = False
            n["waits_external"] = False
            n["release_lease_on_wait"] = False
            n["seal_cursor_on_wait"] = False
            n["handoff"] = None
            n["human"] = None
        n["adaptation_required"] = base_cap[nid] not in CAPABILITIES

        # Effective protocol digest on selection nodes.
        p_dg = base_protocol_digest[nid] or (effective_proto_digest if kind == "selection" else None)
        if base_protocol_digest[nid] and proto_pin_digest and base_protocol_digest[nid] != proto_pin_digest and kind == "selection":
            static_once((nid, "proto_mismatch"), lambda nid=nid: diags.append(_diag(
                "PROTOCOL_MISMATCH", "node protocol_digest differs from template pinned protocol",
                node=nid, field="protocol_digest")))
        n["protocol_digest"] = p_dg

        # Join mode & barrier checks (deduped per base node / issue).
        if join not in JOIN_MODES:
            if kind == "selection":
                static_once((nid, "join_premature"), lambda nid=nid, join=join: diags.append(_diag(
                    "PREMATURE_SELECTION", f"selection join {join!r} is non-blocking/unsupported; must wait for all declared parents",
                    node=nid, field="join")))
            else:
                static_once((nid, "join_invalid"), lambda nid=nid, join=join: diags.append(_diag(
                    "INVALID_JOIN_MODE", f"unsupported join mode {join!r}; allowed {sorted(JOIN_MODES)}",
                    node=nid, field="join", allowed=sorted(JOIN_MODES))))

        if join == SUCCESS_OR_EXPLICIT_POLICY_SKIP and not cond_parents:
            static_once((nid, "barrier_no_cond"), lambda nid=nid: diags.append(_diag(
                "BARRIER_NO_CONDITIONAL_PARENT",
                "success_or_explicit_policy_skip join requires at least one dependency marked conditional: true",
                node=nid, field="join")))

        for cp in cond_parents:
            if join == ALL_SUCCESS and join in JOIN_MODES:
                static_once((nid, "cond_edge_all_success"), lambda nid=nid: diags.append(_diag(
                    "JOIN_MODE_MISMATCH",
                    "conditional dependency allows policy skip but node join is all_success; use success_or_explicit_policy_skip",
                    node=nid, field="join")))
            cp_base = exp_base[cp]
            if base_meta_flags[cp_base].get("mandatory_human_gate"):
                static_once((nid, cp_base, "human_gate_skippable"), lambda nid=nid, cp_base=cp_base: diags.append(_diag(
                    "HUMAN_GATE_SKIPPABLE", f"mandatory human gate {cp_base} cannot be satisfied by policy skip",
                    node=nid, field="join", gate_node=cp_base)))
            if kind == "selection" and base_kind[cp_base] == "human":
                static_once((nid, cp_base, "human_skip_in_sel"), lambda nid=nid, cp_base=cp_base: diags.append(_diag(
                    "PREMATURE_SELECTION", f"selection cannot policy-skip human review node {cp_base}; human review must succeed",
                    node=nid, field="join", gate_node=cp_base)))

        if kind == "selection":
            # Protocol pin or bound protocol input required.
            has_proto_input = False
            for pn, (pobj, req, mult) in port_in.items():
                if pobj is not None and (set(pobj.types) & {"EvaluationProtocol", "ProtocolDigest"}):
                    bound_labels = in_view.get(pn)
                    if bound_labels:
                        has_proto_input = True
            if not has_proto_input and not n.get("protocol_digest"):
                static_once((nid, "sel_no_proto"), lambda nid=nid: diags.append(_diag(
                    "PREMATURE_SELECTION", "selection requires a pinned protocol_digest or bound EvaluationProtocol/ProtocolDigest input",
                    node=nid, field="protocol")))
            if not parents:
                static_once((nid, "sel_no_parents"), lambda nid=nid: diags.append(_diag(
                    "PREMATURE_SELECTION", "selection has no upstream candidate/evaluation dependencies",
                    node=nid, field="depends_on")))
            if cond_parents and join in JOIN_MODES and join != SUCCESS_OR_EXPLICIT_POLICY_SKIP:
                static_once((nid, "sel_cond_join"), lambda nid=nid: diags.append(_diag(
                    "PREMATURE_SELECTION",
                    "selection over conditional branches requires success_or_explicit_policy_skip barrier join",
                    node=nid, field="join")))

            cands = base_meta_flags[nid]["candidates"]
            if cands is not None:
                if type(cands) not in (list, tuple) or not all(isinstance(x, str) for x in cands):
                    static_once((nid, "sel_cands_bad"), lambda nid=nid: diags.append(_diag(
                        "PREMATURE_SELECTION", "candidates must be a list of template node ids",
                        node=nid, field="candidates")))
                else:
                    anc_bases = {exp_base[a] for a in ancestors_of(eid)}
                    missing_c = sorted({c for c in cands if c not in base_nodes or c not in anc_bases})
                    if missing_c:
                        static_once((nid, "sel_cands_missing", tuple(missing_c)), lambda nid=nid, mc=missing_c: diags.append(_diag(
                            "PREMATURE_SELECTION",
                            f"selection omits declared candidate arms from upstream dependencies: {', '.join(mc)}",
                            node=nid, field="candidates", missing_candidates=mc)))
            min_c = base_meta_flags[nid]["min_candidates"]
            if min_c is not None:
                if type(min_c) is not int or min_c < 1:
                    static_once((nid, "sel_min_bad"), lambda nid=nid: diags.append(_diag(
                        "PREMATURE_SELECTION", "min_candidates must be a positive integer", node=nid, field="min_candidates")))
                else:
                    # Count non-protocol data parent nodes.
                    non_proto_parents = set()
                    for (d_eid, d_port), cs in port_bindings.items():
                        if d_eid != eid:
                            continue
                        pobj = port_in[d_port][0]
                        if pobj is not None and set(pobj.types) & {"EvaluationProtocol", "ProtocolDigest"}:
                            continue
                        for c in cs:
                            if c["src_kind"] == "node":
                                non_proto_parents.add(c["src_id"])
                    if len(non_proto_parents) < min_c:
                        static_once((nid, "sel_min_short", len(non_proto_parents)), lambda nid=nid: diags.append(_diag(
                            "PREMATURE_SELECTION", f"selection has {len(non_proto_parents)} candidate inputs < min_candidates {min_c}",
                            node=nid, field="min_candidates")))
            n["candidates"] = list(cands) if type(cands) in (list, tuple) else cands
            # Comparison-only controls (P1-03): listed in node metadata, must be upstream
            # ancestors, and must never also be declared as candidates.
            base_raw = base_nodes.get(exp_base[nid]) if isinstance(base_nodes, dict) else None
            meta_n = n.get("metadata") if isinstance(n.get("metadata"), dict) else None
            if meta_n is None and isinstance(base_raw, dict):
                meta_n = base_raw.get("metadata") if isinstance(base_raw.get("metadata"), dict) else None
            comp_only = meta_n.get("comparison_only") if isinstance(meta_n, dict) else None
            if comp_only is not None:
                if type(comp_only) not in (list, tuple) or not all(isinstance(x, str) for x in comp_only):
                    static_once((nid, "comparison_only_bad"), lambda nid=nid: diags.append(_diag(
                        "COMPARISON_ONLY_INVALID", "metadata.comparison_only must be a list of template node ids",
                        node=nid, field="metadata.comparison_only")))
                else:
                    # Controls must be DIRECT dependencies: only direct parents reach the node's
                    # runtime inputs. (An indirect ancestor such as C0 -> C25 -> C_select is not enough.)
                    direct_bases_c = {exp_base[p] for p in parents if p in exp_base}
                    missing_co = sorted({c for c in comp_only if c not in base_nodes or c not in direct_bases_c})
                    if missing_co:
                        static_once((nid, "comparison_only_missing", tuple(missing_co)), lambda nid=nid, mc=missing_co: diags.append(_diag(
                            "COMPARISON_ONLY_NOT_UPSTREAM",
                            f"comparison-only controls must be upstream dependencies of the selection: {', '.join(mc)}",
                            node=nid, field="metadata.comparison_only", missing_controls=mc)))
                    overlap = sorted(set(comp_only) & set(cands or ()))
                    if overlap:
                        static_once((nid, "comparison_only_candidate", tuple(overlap)), lambda nid=nid, ov=overlap: diags.append(_diag(
                            "COMPARISON_ONLY_IS_CANDIDATE",
                            f"comparison-only controls can never be candidates: {', '.join(ov)}",
                            node=nid, field="metadata.comparison_only", overlapping=ov)))
                    n["metadata"] = {**(meta_n or {}), "comparison_only": [str(x) for x in comp_only]}

    # Build graph adjacency outputs and edge list.
    dep_out = {eid: sorted(dependencies[eid]) for eid in sorted(exp_nodes)}
    dependent_out = {eid: sorted(dependents[eid]) for eid in sorted(exp_nodes)}

    edge_dicts = []
    data_pair_keys = set()
    emitted_data = set()
    for (dst_eid, in_port), cands in sorted(port_bindings.items()):
        tb = exp_base[dst_eid]
        for c in sorted(cands, key=lambda c: (c["src_kind"], str(c["src_id"]), str(c["src_port"]))):
            ekey = (c["src_kind"], c["src_id"], c["src_port"], dst_eid, in_port)
            if ekey in emitted_data:
                continue
            emitted_data.add(ekey)
            pair_all_cond = pair_conds.get((c["src_id"], dst_eid), False) if c["src_kind"] == "node" else False
            # For multiple ports, pair-cond for a specific data edge stays edge cond; dependencies skippability is pair-level.
            if c["src_kind"] == "slot":
                edge_dicts.append({
                    "source": f"input.{c['src_id']}", "target": f"{dst_eid}.{in_port}",
                    "source_node": None, "source_slot": c["src_id"], "target_node": dst_eid,
                    "source_port": None, "target_port": in_port, "kind": "data",
                    "conditional": bool(c["cond"]), "allow_policy_skip": bool(c["cond"]),
                })
            else:
                data_pair_keys.add((c["src_id"], dst_eid))
                edge_dicts.append({
                    "source": f"{c['src_id']}.{c['src_port']}", "target": f"{dst_eid}.{in_port}",
                    "source_node": c["src_id"], "source_slot": None, "target_node": dst_eid,
                    "source_port": c["src_port"], "target_port": in_port, "kind": "data",
                    "conditional": bool(c["cond"]), "allow_policy_skip": bool(pair_all_cond and c["cond"]),
                })
    for (src_eid, dst_eid), pc in sorted(pair_conds.items()):
        if (src_eid, dst_eid) not in data_pair_keys:
            edge_dicts.append({
                "source": src_eid, "target": dst_eid, "source_node": src_eid, "source_slot": None,
                "target_node": dst_eid, "source_port": None, "target_port": None, "kind": "control",
                "conditional": bool(pc), "allow_policy_skip": bool(pc),
            })
    edge_dicts.sort(key=lambda e: (e["kind"], e["source"], e["target"], e["target_port"] or ""))

    if len(edge_dicts) > MAX_EXPANDED_EDGES:
        diags.append(_diag("GRAPH_TOO_LARGE", f"expanded edge count {len(edge_dicts)} exceeds {MAX_EXPANDED_EDGES}",
                          node=None, field="edges"))

    return order, levels, dep_out, dependent_out, edge_dicts


def _compile_impl(template, *, methods=None, presets=None, protocol=None, protocols=None,
                  eval_method=None, selection_policy=None, parent_template=None,
                  capabilities=None, port_types=None, named_conditions=None, allowed_facts=None):
    """Return ``(TemplateRevision|None, dag|None, tuple[diagnostics])``; never raises."""
    diags = []

    def collect_fatal(exc):
        code = getattr(exc, "code", None) or "INVALID_TEMPLATE"
        field = getattr(exc, "field", None) or "template"
        reason = getattr(exc, "reason", None) or str(exc)
        diags.append(_diag(code, reason, node=None, field=field))
        return None, None, tuple(diags)

    try:
        t = template if isinstance(template, TemplateRevision) else TemplateRevision.from_dict(template)
    except FieldError as exc:
        return collect_fatal(exc)
    except ContractError as exc:
        return collect_fatal(FieldError("template", str(exc), None, code="INVALID_TEMPLATE"))
    except (TypeError, ValueError, KeyError) as exc:
        return collect_fatal(FieldError("template", str(exc), None, code="INVALID_TEMPLATE"))

    if t.schema not in (TEMPLATE_SCHEMA, 1) or t.schema_version != TEMPLATE_SCHEMA_VERSION:
        diags.append(_diag("INVALID_TEMPLATE_SCHEMA",
                          f"unsupported template schema {t.schema!r} / version {t.schema_version!r}",
                          node=None, field="schema"))

    project_id = t.project_id
    if not (isinstance(project_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", project_id)):
        diags.append(_diag("INVALID_PROJECT_ID", "project_id must match [A-Za-z0-9_-]{1,128}",
                          node=None, field="project_id"))
        project_id = project_id if isinstance(project_id, str) else "default"

    template_id = t.template_id
    if not (isinstance(template_id, str) and ID_RE.fullmatch(template_id)):
        diags.append(_diag("INVALID_IDENTIFIER", "template_id must match [A-Za-z][A-Za-z0-9_-]{0,63}",
                          node=None, field="template_id"))
        template_id = template_id if isinstance(template_id, str) else "template"
    if type(t.revision) is not int or t.revision < 1:
        diags.append(_diag("INVALID_REVISION", "revision must be an integer >= 1", node=None, field="revision"))
    if not isinstance(t.title, str) or len(t.title) > 200:
        diags.append(_diag("INVALID_FIELD", "title must be a string of <=200 chars", node=None, field="title"))

    # Execution policy checks (never autostart / auto approval).
    ex = t.execution
    if ex.get("autostart") is not False or ex.get("approval") != "explicit_run":
        diags.append(_diag("EXECUTION_AUTHORITY_FORBIDDEN",
                          "execution policy must keep approval='explicit_run' and autostart=False",
                          node=None, field="execution"))
    for k in ex:
        if k not in DEFAULT_EXECUTION:
            diags.append(_diag("UNKNOWN_FIELD", f"unknown execution policy field {k!r}",
                              node=None, field=f"execution.{k}"))
    if ex.get("acquisition_policy") != "NEVER" or ex.get("on_error") != "stop_affected_dependents":
        diags.append(_diag("EXECUTION_AUTHORITY_FORBIDDEN",
                          "execution acquisition_policy/on_error must remain NEVER / stop_affected_dependents",
                          node=None, field="execution"))
    if ex.get("adoption_policy") != "HUMAN_DECISION_ONLY":
        diags.append(_diag("EXECUTION_AUTHORITY_FORBIDDEN",
                          "execution adoption_policy must remain HUMAN_DECISION_ONLY",
                          node=None, field="execution.adoption_policy"))
    for n_item in t.notes:
        if not isinstance(n_item, str):
            diags.append(_diag("INVALID_FIELD", "notes entries must be strings", node=None, field="notes"))
    _hygiene_scan({"metadata": t.metadata, "title": t.title, "notes": list(t.notes),
                   "slots": list(t.slots) if type(t.slots) is tuple else [],
                   "conditions": t.conditions, "parameters": t.parameters},
                  node_id=None, prefix="", diags=diags, flagged=set())

    # Parent lineage and template-level protocol / eval method / policy pins.
    if t.parent is not None:
        _validate_ref(t.parent, "template", project_id=t.project_id, field="parent",
                      node=None, diags=diags)
        pref = _norm_ref_input(t.parent)
        if type(pref) is dict and set(pref) == {"project_id", "kind", "id", "revision", "digest"}:
            if pref["id"] != t.template_id:
                diags.append(_diag("CROSS_VERSION_REFERENCE", "parent template id differs from template_id lineage",
                                  node=None, field="parent"))
            if type(t.revision) is int and type(pref["revision"]) is int and pref["revision"] >= t.revision:
                diags.append(_diag("CROSS_VERSION_REFERENCE", "parent revision must precede derived template revision",
                                  node=None, field="parent", parent_revision=pref["revision"], revision=t.revision))
            if parent_template is not None:
                p_ref = parent_template.ref if isinstance(parent_template, TemplateRevision) else (
                    _norm_ref_input(parent_template))
                if type(p_ref) is dict and (p_ref.get("digest") != pref["digest"] or p_ref.get("revision") != pref["revision"]):
                    diags.append(_diag("CROSS_VERSION_REFERENCE",
                                      "parent ref does not match supplied parent TemplateRevision (stale or cross-version parent)",
                                      node=None, field="parent", expected_digest=pref["digest"],
                                      actual_digest=p_ref.get("digest")))
    elif parent_template is not None and not isinstance(parent_template, TemplateRevision):
        diags.append(_diag("INVALID_REF", "parent_template must be a TemplateRevision", node=None, field="parent"))

    eval_method_obj = _validate_ref(t.eval_method, "eval_method", project_id=t.project_id,
                                    field="eval_method", node=None, diags=diags,
                                    catalog=eval_method) if t.eval_method is not None else None
    if t.eval_method is None and eval_method is not None and not isinstance(eval_method, (list, tuple, set, Mapping)):
        em_norm = eval_method
        if hasattr(em_norm, "project_id") and em_norm.project_id != t.project_id:
            diags.append(_diag("CROSS_PROJECT_REFERENCE", "EvalMethod belongs to another project",
                              node=None, field="eval_method"))
        eval_method_obj = em_norm
    policy_obj = _validate_ref(t.selection_policy, "selection_policy", project_id=t.project_id,
                               field="selection_policy", node=None, diags=diags,
                               catalog=selection_policy) if t.selection_policy is not None else None
    if t.selection_policy is None and selection_policy is not None and not isinstance(selection_policy, (list, tuple, set, Mapping)):
        policy_obj = selection_policy
    if isinstance(selection_policy, Mapping) and selection_policy.get("auto_promote"):
        diags.append(_diag("AUTO_PROMOTION_FORBIDDEN", "selection policy cannot enable auto_promote",
                          node=None, field="selection_policy"))

    proto_pin = _norm_protocol_input(t.protocol)
    proto_kw = _norm_protocol_input(protocol)
    proto_digest_kw = None
    if proto_kw is not None:
        if type(proto_kw) is dict and _is_hex64(proto_kw.get("protocol_digest")):
            proto_digest_kw = proto_kw["protocol_digest"]
        else:
            diags.append(_diag("INVALID_DIGEST", "compiler protocol argument must carry a hex64 protocol_digest",
                              node=None, field="protocol"))
    proto_pin_digest = None
    if proto_pin is not None:
        if type(proto_pin) is not dict or not _is_hex64(proto_pin.get("protocol_digest")):
            diags.append(_diag("INVALID_DIGEST", "template protocol requires a hex64 protocol_digest",
                              node=None, field="protocol"))
            proto_pin_digest = None
        else:
            proto_pin_digest = proto_pin["protocol_digest"]
    if proto_pin_digest and proto_digest_kw and proto_pin_digest != proto_digest_kw:
        diags.append(_diag("PROTOCOL_MISMATCH", "bound protocol digest differs from template pinned protocol_digest",
                          node=None, field="protocol.protocol_digest",
                          expected_digest=proto_pin_digest, actual_digest=proto_digest_kw))
    effective_proto_digest = proto_pin_digest or proto_digest_kw
    pin_role = proto_pin.get("role") if type(proto_pin) is dict else None
    kw_role = proto_kw.get("role") if type(proto_kw) is dict else None
    effective_proto_role = pin_role or kw_role

    # Verify pinned protocol_digest against 04C compile_protocol(eval_method, selection_policy).
    if eval_method_obj is not None and policy_obj is not None and effective_proto_digest:
        try:
            from ..evaluation.protocol import compile_protocol
            calc = compile_protocol(eval_method_obj, policy_obj, project_id=t.project_id)
            if calc.protocol_digest != effective_proto_digest:
                diags.append(_diag("PROTOCOL_MISMATCH",
                                  "pinned protocol_digest does not match compile_protocol(EvalMethod, SelectionPolicy)",
                                  node=None, field="protocol.protocol_digest",
                                  expected_digest=effective_proto_digest, actual_digest=calc.protocol_digest))
            else:
                effective_proto_role = calc.role
        except ContractError as exc:
            diags.append(_diag("PROTOCOL_MISMATCH", f"EvalMethod/SelectionPolicy invalid: {exc}",
                              node=None, field="protocol"))

    if protocols is not None and effective_proto_digest:
        # Optional list of ProtocolDigest objects may authenticate known protocol digest existence.
        known = {p.protocol_digest for p in protocols if hasattr(p, "protocol_digest")}
        if known and effective_proto_digest not in known:
            diags.append(_diag("PROTOCOL_MISMATCH", "template protocol_digest is not among supplied ProtocolDigests",
                              node=None, field="protocol"))

    dag_protocol = None
    if effective_proto_digest:
        dag_protocol = {"protocol_digest": effective_proto_digest}
        if effective_proto_role:
            dag_protocol["role"] = effective_proto_role

    # Named condition whitelist = template-declared + caller-supplied named conditions.
    named_all = dict(named_conditions or {})
    if type(t.conditions) is dict:
        for k, v in t.conditions.items():
            if k in named_all and named_all[k] != v:
                diags.append(_diag("CONDITION_INVALID", f"named condition {k!r} conflicts with external whitelist",
                                  node=None, field="conditions"))
            named_all[k] = v
        for k, v in t.conditions.items():
            try:
                _cond_norm({"ref": k} if isinstance(v, str) else v, named_all, set(allowed_facts or ()),
                           f"conditions.{k}", 0, set(), [0], True)
            except FieldError as exc:
                diags.append(_diag(exc.code, f"named condition {k!r}: {exc.reason}",
                                  node=None, field=f"conditions.{k}"))
    else:
        diags.append(_diag("CONDITION_INVALID", "conditions must be an object", node=None, field="conditions"))
    allowed_facts_set = set(allowed_facts or ())

    extra_types = set(port_types or ())
    slot_ports, slot_specs_out = _validate_slots(t.slots, extra_types, diags)
    param_specs = _validate_param_specs(t.parameters, diags)
    cap_reg = _capability_registry(capabilities)

    # Unexpanded nodes structure checks and per-base port spec resolution.
    if type(t.nodes) not in (tuple, list) or not t.nodes or len(t.nodes) > MAX_TEMPLATE_NODES:
        diags.append(_diag("GRAPH_TOO_LARGE", f"nodes must contain 1..{MAX_TEMPLATE_NODES} template nodes",
                          node=None, field="nodes"))
        base_list = []
    else:
        base_list = list(t.nodes)
    if type(t.edges) not in (tuple, list) or len(t.edges) > 2048:
        diags.append(_diag("GRAPH_TOO_LARGE", "edges must be a list of <=2048 edges", node=None, field="edges"))
        edge_list = []
    else:
        edge_list = list(t.edges)

    base_nodes = {}
    base_kind = {}
    base_cap = {}
    base_in = {}     # base_id -> {port: (Port, required, multiple)}
    base_out = {}    # base_id -> {port: Port}
    base_axes = {}
    cells_by_base = {}
    base_cond = {}   # canonical structured condition or None
    base_cond_name = {}
    base_retry = {}
    base_join = {}
    base_method_ref = {}
    base_preset_ref = {}
    base_protocol_digest = {}
    base_human = {}
    base_handoff = {}
    base_meta_flags = {}
    flagged_fields = set()

    for idx, raw in enumerate(base_list):
        if type(raw) is not dict:
            diags.append(_diag("INVALID_NODE", f"node entry {idx} must be an object", node=None, field=f"nodes[{idx}]"))
            continue
        nid = raw.get("id")
        node_label = nid if isinstance(nid, str) else str(nid)
        id_ok = isinstance(nid, str) and (
            ID_RE.fullmatch(nid) or (raw.get("matrix") is None and _CONCRETE_ID_RE.fullmatch(nid))
        )
        if not id_ok:
            diags.append(_diag("INVALID_NODE_ID", f"invalid base node id {nid!r}", node=node_label, field="id"))
            continue
        if nid in base_nodes:
            diags.append(_diag("DUPLICATE_NODE_ID", f"duplicate node id {nid!r}", node=nid, field="id"))
            continue
        base_nodes[nid] = raw

        # Unknown fields & hygiene.
        for k in sorted(raw.keys()):
            if k not in _NODE_KEYS:
                diags.append(_diag("UNKNOWN_FIELD", f"unsupported node field {k!r}", node=nid, field=k))
        _hygiene_scan(raw, node_id=nid, prefix="", diags=diags, flagged=flagged_fields)
        # Remove duplicates from unknown fields that hygiene already reported:
        # (handled below via filtered dedupe at end)

        kind = raw.get("kind", "capability")
        if kind not in NODE_KINDS:
            diags.append(_diag("INVALID_NODE_KIND", f"node kind {kind!r} must be in {sorted(NODE_KINDS)}",
                              node=nid, field="kind"))
            kind = "capability"
        base_kind[nid] = kind

        cap_id = raw.get("capability")
        if kind == "capability":
            if cap_id is None:
                # Generic typed node allowed only with explicit port/bindings declarations.
                if not (raw.get("input_ports") or raw.get("inputs") or raw.get("output_ports")):
                    diags.append(_diag("INVALID_CAPABILITY", "capability node requires capability id or typed ports",
                                      node=nid, field="capability"))
            elif not (isinstance(cap_id, str) and _CAP_ID_RE.fullmatch(cap_id)):
                diags.append(_diag("INVALID_CAPABILITY", f"invalid capability id {cap_id!r}", node=nid, field="capability"))
                cap_id = None
        elif cap_id is not None and not isinstance(cap_id, str):
            diags.append(_diag("INVALID_CAPABILITY", "capability must be a string", node=nid, field="capability"))
            cap_id = None
        base_cap[nid] = cap_id

        # Matrix spec (before parameters so matrix param refs can be checked).
        m_axes = _validate_matrix_spec(raw.get("matrix"), nid, diags)
        if m_axes is None:
            m_axes = {}
        base_axes[nid] = m_axes
        cells_by_base[nid] = _cells_for(nid, m_axes)

        # Condition whitelist.
        cond_raw = raw.get("condition")
        cond_norm = None
        cond_name = None
        if cond_raw is not None:
            try:
                cond_norm = validate_condition(cond_raw, named_conditions=named_all,
                                               allowed_facts=allowed_facts_set, field="condition")
                if isinstance(cond_raw, str):
                    cond_name = cond_raw
                elif type(cond_raw) is dict and set(cond_raw) == {"ref"} and isinstance(cond_raw["ref"], str):
                    cond_name = cond_raw["ref"]
            except FieldError as exc:
                diags.append(_diag(exc.code, exc.reason, node=nid, field="condition"))
        base_cond[nid] = cond_norm
        base_cond_name[nid] = cond_name

        # Retry bounds.
        base_retry[nid] = _norm_retry(raw.get("retry"), nid, diags)

        # Join mode (value checked later on expanded graph too; pre-validate here for base join value).
        join = raw.get("join", ALL_SUCCESS)
        base_join[nid] = join if isinstance(join, str) else ""

        # Method / preset refs (04A).
        m_ref = raw.get("method")
        p_ref = raw.get("preset")
        m_obj = _validate_ref(m_ref, "method", project_id=t.project_id, field="method",
                              node=nid, diags=diags, catalog=methods) if m_ref is not None else None
        p_obj = _validate_ref(p_ref, "preset", project_id=t.project_id, field="preset",
                              node=nid, diags=diags, catalog=presets) if p_ref is not None else None
        base_method_ref[nid] = _norm_ref_input(m_ref) if m_ref is not None and _is_valid_ref_dict(m_ref) else None
        base_preset_ref[nid] = _norm_ref_input(p_ref) if p_ref is not None and _is_valid_ref_dict(p_ref) else None
        if m_obj is not None and p_obj is not None:
            if getattr(p_obj, "method_id", None) is not None and p_obj.method_id != getattr(m_obj, "method_id", None):
                diags.append(_diag("METHOD_PRESET_MISMATCH", "Preset method_id differs from node MethodRevision method_id",
                                  node=nid, field="preset"))
            pm_rev = getattr(p_obj, "method_revision", None)
            if pm_rev is not None and pm_rev != getattr(m_obj, "revision", None):
                diags.append(_diag("CROSS_VERSION_REFERENCE",
                                  f"Preset is pinned to method revision {pm_rev} but node binds method revision {getattr(m_obj, 'revision', None)}",
                                  node=nid, field="preset", expected_revision=pm_rev, actual_revision=getattr(m_obj, "revision", None)))
            pm_dg = getattr(p_obj, "method_digest", None)
            if pm_dg is not None and pm_dg != getattr(m_obj, "digest", None):
                diags.append(_diag("CROSS_VERSION_REFERENCE",
                                  "Preset method_digest pin does not match node MethodRevision digest",
                                  node=nid, field="preset"))

        # Node protocol digest (hex or dict with protocol_digest).
        p_digest = raw.get("protocol_digest")
        praw = raw.get("protocol")
        if p_digest is None and praw is not None:
            if isinstance(praw, str) and _is_hex64(praw):
                p_digest = praw
            elif type(praw) is dict and "protocol_digest" in praw:
                p_digest = praw.get("protocol_digest")
        if p_digest is not None and not _is_hex64(p_digest):
            diags.append(_diag("INVALID_DIGEST", "node protocol_digest must be a 64-char sha256 hex string",
                              node=nid, field="protocol_digest"))
            p_digest = None
        base_protocol_digest[nid] = p_digest

        # Human / external configs (structural parts; outputs checked after port resolution).
        human_cfg = None
        mandatory_gate = False
        if kind == "human":
            h = raw.get("human") or {}
            if type(h) is not dict:
                diags.append(_diag("INVALID_FIELD", "human config must be an object", node=nid, field="human"))
                h = {}
            if h.get("requires_confirmation") is False or h.get("auto_approve") is True or h.get("auto_complete") is True:
                diags.append(_diag("HUMAN_CONFIRMATION_REQUIRED",
                                  "human task cannot disable confirmation or enable auto-approval",
                                  node=nid, field="human"))
            rk = h.get("review_kind") or raw.get("scope") or "manual_review"
            if not isinstance(rk, str) or not rk.strip():
                rk = "manual_review"
            gate = h.get("gate", False)
            if type(gate) is not bool:
                gate = False
            mandatory_gate = bool(gate or h.get("review_kind") in {"adoption_gate", "promotion_gate"})
            human_cfg = {"review_kind": rk, "gate": gate, "requires_confirmation": True}

        handoff_cfg = None
        if kind == "external":
            ho = raw.get("handoff")
            if type(ho) is not dict or not ho:
                diags.append(_diag("EXTERNAL_HANDOFF_REQUIRED",
                                  "external task requires a handoff contract object",
                                  node=nid, field="handoff"))
                ho = {}
            channel = ho.get("channel") or ho.get("kind")
            if not (isinstance(channel, str) and channel in EXTERNAL_CHANNELS):
                diags.append(_diag("EXTERNAL_CHANNEL_FORBIDDEN",
                                  f"external channel {channel!r} is not allowlisted",
                                  node=nid, field="handoff", allowed=sorted(EXTERNAL_CHANNELS)))
                channel = "manual_import" if isinstance(channel, str) else "manual_import"
            if ho.get("auto_accept") is True or raw.get("auto_accept") is True:
                diags.append(_diag("EXTERNAL_AUTO_ACCEPT_FORBIDDEN",
                                  "external handoffs must be previewed and explicitly accepted; auto_accept is forbidden",
                                  node=nid, field="handoff"))
            clean_ho = {k: _json_copy(v) for k, v in ho.items() if k not in {"kind", "auto_accept"}}
            handoff_cfg = {**clean_ho, "channel": channel, "auto_accept": False, "preview_required": True}
        base_human[nid] = human_cfg
        base_handoff[nid] = handoff_cfg
        base_meta_flags[nid] = {
            "mandatory_human_gate": mandatory_gate,
            "min_candidates": raw.get("min_candidates"),
            "candidates": list(raw.get("candidates")) if type(raw.get("candidates")) in (list, tuple) else raw.get("candidates"),
            "raw_inputs": raw.get("inputs") if type(raw.get("inputs")) is dict else {},
            "raw_inputs_bad": "inputs" in raw and type(raw.get("inputs")) is not dict,
            "raw_dep_bad": "depends_on" in raw and type(raw.get("depends_on")) not in (tuple, list),
            "raw_deps": raw.get("depends_on") if type(raw.get("depends_on")) in (tuple, list) else (),
            "depends_field_offset": 0,
        }

    _resolve_base_ports_and_params(t, base_nodes, base_kind, base_cap, base_in, base_out,
                                  base_axes, base_meta_flags, cap_reg, extra_types, param_specs, diags)
    # Helper to expand total node count bound before full graph construction.
    total_expanded = sum(len(cells_by_base[nid]) for nid in base_nodes)
    if total_expanded > MAX_EXPANDED_NODES:
        diags.append(_diag("MATRIX_TOO_LARGE",
                          f"expanded node count {total_expanded} exceeds limit {MAX_EXPANDED_NODES}",
                          node=None, field="matrix", cells=total_expanded, limit=MAX_EXPANDED_NODES))
        return t, None, _dedupe_diags(diags)

    # Build expanded node shells.
    exp_base = {}      # eid -> base_id
    exp_cell = {}      # eid -> assignment dict
    exp_nodes = {}     # eid -> node dict (assembled progressively)
    for nid in sorted(base_nodes):
        raw = base_nodes[nid]
        for assignment, eid in cells_by_base[nid]:
            exp_base[eid] = nid
            exp_cell[eid] = assignment
            raw_params = raw.get("parameters") or {}
            resolved_params = {}
            for pk, pv in raw_params.items():
                if isinstance(pv, str) and pv.startswith("param."):
                    resolved_params[pk] = pv
                elif type(pv) is dict and set(pv) == {"param"}:
                    resolved_params[pk] = "param." + pv["param"]
                elif type(pv) is dict and set(pv) == {"matrix"}:
                    ax = pv["matrix"]
                    resolved_params[pk] = assignment[ax] if ax in assignment else None
                else:
                    resolved_params[pk] = _json_copy(pv)
            # Native literal check post-matrix substitution (e.g. matrix values mapped into native params)
            dparams = base_meta_flags[nid]["defn_params"]
            for pk, val in resolved_params.items():
                if pk in dparams and isinstance(val, (int, float)) and not isinstance(val, bool):
                    try:
                        if pk in {"rank", "learning_rate", "keep_layer", "max_length", "max_steps", "max_new_tokens"}:
                            native_parameter(pk, val)
                    except ContractError as exc:
                        diags.append(_diag("INVALID_PARAMETER", f"{exc}", node=nid, field=f"parameters.{pk}"))
            exp_nodes[eid] = {
                "id": eid, "base_id": nid, "kind": base_kind[nid], "capability": base_cap[nid],
                "title": raw.get("title", "") if isinstance(raw.get("title", ""), str) else "",
                "scope": raw.get("scope", "") if isinstance(raw.get("scope", ""), str) else "",
                "parameters": resolved_params, "matrix": dict(assignment) if assignment else None,
                "condition": base_cond[nid], "condition_name": base_cond_name[nid],
                "join": base_join[nid], "retry": base_retry[nid],
                "method_ref": base_method_ref[nid], "preset_ref": base_preset_ref[nid],
            }

    data_cands, ctrl_cands = _collect_expanded_edges(
        base_nodes, base_in, base_meta_flags, cells_by_base, base_axes,
        slot_ports, base_out, exp_base, exp_cell, edge_list, diags)
    order, levels, dep_out, dependent_out, edge_dicts = _build_pair_graph_and_checks(
        exp_nodes, exp_base, data_cands, ctrl_cands, base_in, base_out, base_kind, base_cap,
        base_human, base_handoff, base_nodes, cells_by_base, base_meta_flags, slot_ports,
        base_protocol_digest, proto_pin_digest, effective_proto_digest, diags)
    # Remove duplicate / spurious UNKNOWN_FIELD already flagged by hygiene scan.
    diags = _dedupe_diags(diags, flagged_fields)
    has_errors = any(d.get("severity", "error") == "error" for d in diags)
    if has_errors:
        return t, None, tuple(diags)

    nodes_list = [exp_nodes[eid] for eid in sorted(exp_nodes)]
    joins_map = {
        n["id"]: {
            "mode": n["join"],
            "required_parents": list(n.get("required_parents", ())),
            "conditional_parents": list(n.get("conditional_parents", ())),
            "parents": list(n.get("depends_on", ())),
        }
        for n in nodes_list
    }
    slots_dag = {}
    for sname, sp in sorted(slot_specs_out.items()):
        consumers = []
        for n in nodes_list:
            for pn, val in n["inputs"].items():
                vals = val if isinstance(val, list) else ([val] if val is not None else [])
                if f"input.{sname}" in vals:
                    consumers.append(f"{n['id']}.{pn}")
        slots_dag[sname] = {**sp, "consumers": sorted(consumers)}

    dag = {
        "schema": DAG_SCHEMA, "schema_version": 1,
        "project_id": t.project_id, "template_id": t.template_id, "revision": t.revision,
        "template_digest": t.digest,
        "nodes": nodes_list, "edges": edge_dicts,
        "dependencies": dep_out, "dependents": dependent_out, "joins": joins_map,
        "order": list(order), "levels": [list(lv) for lv in levels],
        "slots": slots_dag, "parameters": _json_copy(param_specs),
        "protocol": dag_protocol,
        "matrix": {
            "base_nodes": len(base_nodes), "expanded_nodes": len(nodes_list),
            "max_matrix_cells": MAX_MATRIX_CELLS, "max_expanded_nodes": MAX_EXPANDED_NODES,
        },
        "execution": _json_copy(ex),
        "runnable": False, "training_authorized": False, "autostart": False,
    }
    dag["graph_digest"] = digest(_graph_identity(dag))
    dag["digest"] = digest(dag)
    return t, dag, tuple(diags)


def _is_valid_ref_dict(ref):
    r = _norm_ref_input(ref)
    return type(r) is dict and set(r) == {"project_id", "kind", "id", "revision", "digest"}


def _dedupe_diags(diags, flagged_fields=None):
    flagged_fields = flagged_fields or set()
    out = []
    seen = set()
    for d in diags:
        # Skip UNKNOWN_FIELD for top-level keys already reported as secret/script/authority errors.
        if d["code"] == "UNKNOWN_FIELD" and (d.get("node"), d["field"].split(".")[0]) in flagged_fields:
            continue
        key = (d.get("severity", "error"), d.get("node"), d["field"], d["code"], d["reason"],
               canonical(d.get("missing_candidates")) if "missing_candidates" in d else None)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def compile_template(template, *, methods=None, presets=None, protocol=None, protocols=None,
                     eval_method=None, selection_policy=None, parent_template=None,
                     capabilities=None, port_types=None, named_conditions=None,
                     allowed_facts=None, strict=True):
    """Compile ``TemplateRevision`` -> ``CompiledTemplate`` (``dag`` + ``diagnostics``).

    Raises ``TemplateCompileError`` (a ``ContractError``) carrying full diagnostics
    when ``strict=True`` and compilation has error diagnostics.
    """
    t, dag, diags = _compile_impl(
        template, methods=methods, presets=presets, protocol=protocol, protocols=protocols,
        eval_method=eval_method, selection_policy=selection_policy, parent_template=parent_template,
        capabilities=capabilities, port_types=port_types, named_conditions=named_conditions,
        allowed_facts=allowed_facts,
    )
    c = CompiledTemplate(template=t, dag=dag, diagnostics=tuple(diags))
    if strict and not c.valid:
        raise TemplateCompileError(c.diagnostics)
    return c


def validate_template(template, **kwargs):
    """Non-raising validation view for ``POST templates/validate`` style endpoints."""
    kwargs["strict"] = False
    try:
        c = compile_template(template, **kwargs)
    except TemplateCompileError as exc:
        diags = exc.diagnostics
        return {
            "valid": False, "ok": False, "config_valid": False,
            "diagnostics": diags, "errors": list(exc.errors), "warnings": list(exc.warnings),
            "field_errors": exc.field_errors, "dag": None, "order": [], "levels": [],
            "template_digest": None, "template_ref": None, "dag_digest": None, "graph_digest": None,
            "runnable": False, "training_authorized": False, "autostart": False,
        }
    except Exception as exc:
        code = getattr(exc, "code", None) or "INVALID_TEMPLATE"
        field = getattr(exc, "field", None) or "template"
        d = _diag(code, getattr(exc, "reason", None) or str(exc), node=None, field=field)
        return {
            "valid": False, "ok": False, "config_valid": False,
            "diagnostics": [d], "errors": [d], "warnings": [], "field_errors": [{**d, "range": None}],
            "dag": None, "order": [], "levels": [], "template_digest": None, "template_ref": None,
            "dag_digest": None, "graph_digest": None,
            "runnable": False, "training_authorized": False, "autostart": False,
        }
    t = c.template if isinstance(c.template, TemplateRevision) else None
    errs = c.errors
    return {
        "valid": c.valid, "ok": c.valid, "config_valid": c.valid,
        "diagnostics": [dict(d) for d in c.diagnostics], "errors": errs, "warnings": c.warnings,
        "field_errors": [{**d, "range": d.get("range")} for d in errs],
        "dag": c.dag, "order": list(c.order), "levels": [list(x) for x in c.levels],
        "template_digest": t.digest if t else None, "template_ref": t.ref if t else None,
        "dag_digest": c.dag_digest, "graph_digest": c.graph_digest,
        "runnable": False, "training_authorized": False, "autostart": False,
    }


# ---------------------------------------------------------------------------
# DAG -> TemplateRevision reconstruction (graph roundtrip)
# ---------------------------------------------------------------------------

def dag_to_template(dag, *, revision=None, template_id=None, title=None):
    """Reconstruct a concrete ``TemplateRevision`` from a compiled DAG dict.

    Roundtrip preserves expanded topology, typed ports, conditional flags, join
    barriers and topological order/levels. TemplateRevision->DAG provenance
    (matrix base ids) is not re-inferred; expanded node ids are kept verbatim.
    """
    require(type(dag) is dict and dag.get("schema") == DAG_SCHEMA, "compiled DAG dict required")
    edges_by_target = {}
    data_pairs = set()
    for e in dag.get("edges", []):
        if e.get("kind") == "data":
            edges_by_target.setdefault((e["target_node"], e["target_port"]), []).append(e)
            data_pairs.add((e["source_node"], e["target_node"]))

    nodes_out = []
    for n in dag.get("nodes", []):
        nid = n["id"]
        inputs = {}
        for pn in n.get("input_ports", {}):
            cands = edges_by_target.get((nid, pn), [])
            items = []
            for c in sorted(cands, key=lambda x: (x["source"], x["target"])):
                cond = bool(c.get("conditional"))
                if c.get("source_slot") is not None:
                    ref_s = f"input.{c['source_slot']}"
                    req_default = not n["input_ports"][pn].get("required", True)
                    items.append({"ref": ref_s, "conditional": cond} if cond != req_default else ref_s)
                else:
                    sel = f"{c['source_node']}.{c['source_port']}"
                    req_default = not n["input_ports"][pn].get("required", True)
                    items.append({"ref": sel, "conditional": cond} if cond != req_default else sel)
            if not items:
                continue
            if n["input_ports"][pn].get("multiple"):
                inputs[pn] = items
            else:
                inputs[pn] = items[0]
        depends_on = []
        # Comparison-only controls stay required across the roundtrip: they reach the node
        # through a data binding (control port), which would otherwise be rebuilt as conditional.
        control_ids = set((n.get("metadata") or {}).get("comparison_only") or []) if isinstance(n.get("metadata"), dict) else set()
        for p in dag.get("dependencies", {}).get(nid, []):
            if (p, nid) not in data_pairs or p in control_ids:
                is_cond = p in n.get("conditional_parents", []) and p not in control_ids
                depends_on.append({"node": p, "conditional": True} if is_cond else p)
        nd = {
            "id": nid, "kind": n["kind"], "inputs": inputs,
            "input_ports": n.get("input_ports", {}), "output_ports": n.get("output_ports", {}),
            "parameters": n.get("parameters", {}), "depends_on": depends_on,
            "condition": n.get("condition"), "join": n.get("join", ALL_SUCCESS),
            "retry": n.get("retry"), "method": n.get("method_ref"), "preset": n.get("preset_ref"),
        }
        if isinstance(n.get("metadata"), dict) and n["metadata"]:
            nd["metadata"] = dict(n["metadata"])
        if n.get("capability") is not None:
            nd["capability"] = n["capability"]
        if n.get("human") is not None:
            nd["human"] = n["human"]
        if n.get("handoff") is not None:
            nd["handoff"] = n["handoff"]
        if n.get("candidates"):
            nd["candidates"] = n["candidates"]
        if n.get("protocol_digest") and not n.get("inputs", {}).get("protocol"):
            nd["protocol_digest"] = n["protocol_digest"]
        nodes_out.append(nd)

    # Convert dict condition_name back to named ref? Keep inline structured condition.
    slots_in = []
    for sname, sp in dag.get("slots", {}).items():
        slots_in.append({
            "name": sname,
            "port": {"type": sp.get("type"), "role": sp.get("role"), "view": sp.get("view")},
            "required": sp.get("required", True),
        })
    ex = dict(dag.get("execution") or DEFAULT_EXECUTION)
    proto = dag.get("protocol")
    return TemplateRevision(
        project_id=dag["project_id"],
        template_id=template_id or dag.get("template_id") or "template",
        revision=revision if revision is not None else dag.get("revision", 1),
        title=title if title is not None else "Roundtrip DAG template",
        slots=slots_in, nodes=nodes_out, edges=[], parameters=dag.get("parameters") or {},
        conditions={}, protocol=proto, execution=ex, status="TEMPLATE_DRAFT",
    )


# ---------------------------------------------------------------------------
# R41.1 frozen fixture -> TemplateRevision (compile/test only; never admitted)
# ---------------------------------------------------------------------------

def template_from_r41(r41, *, project_id="default", title=None, method_ref=None, protocol=None, parent=None):
    """Map the frozen ``r41.json`` twelve-node fixture into a TemplateRevision.

    Preserves ``depends_on`` and ``join`` verbatim (comparison/barrier order), makes
    the C50->C_select and D2->E1 policy-skip conditional edges explicit (required
    parents stay required), and keeps status ``PLANNING_FIXTURE_ONLY`` with
    autostart/runnable False. Per L2 R41.1, C0/C25/C50 read J weights (``input.base``)
    independently rather than chaining C_smoke/C0/C25 weights, C_select wires both
    C25 and conditional C50 reports into its candidate port, and D1/D2 L2 budget
    bounds are bound to template parameters.

    P1-03 delta: L2 R41.1 states "C25 对照 C0 估计数据增益，对照 J 判断净收益". The
    frozen fixture only orders C0 before C25, so this mapping additionally feeds
    ``C0.report`` into C_select as a comparison-only ``control`` (C0 is never a
    candidate). Without that edge no data-gain attribution can be produced at all.
    """
    require(type(r41) is dict, "r41 dict required")
    raw_tid = str(r41.get("id") or "R41")
    tid = re.sub(r"[^A-Za-z0-9_-]", "-", raw_tid)
    tid = re.sub(r"-+", "-", tid).strip("-")
    if not tid or not tid[0].isalpha():
        tid = "R41-" + tid
    tid = tid[:64]

    settings = r41.get("settings") if type(r41.get("settings")) is dict else {}
    parameters = {
        "rank": {"type": "integer", "default": settings.get("rank", 32), "minimum": 1, "maximum": 64},
        "learning_rate": {"type": "number", "default": settings.get("peak_lr", 1e-5), "exclusiveMinimum": 0},
        "max_steps": {"type": "integer", "default": settings.get("steps", 800), "minimum": 1},
        "d1_max_fit_per_direction": {"type": "integer", "default": 1000, "minimum": 1, "maximum": 1000},
        "d1_target_pairs_per_direction": {"type": "integer", "default": 256, "minimum": 1},
        "d2_effective_batch_size": {"type": "integer", "default": 8, "minimum": 1},
        "d2_preference_steps": {"type": "integer", "default": 64, "minimum": 1},
    }
    conditions = {
        "B1_and_C_smoke": {"fact": "capacity.min_mobile_rows_per_direction", "op": "gte", "value": 800},
        "C25_safe_and_capacity_sufficient": {
            "all": [
                {"fact": "capacity.min_mobile_rows_per_direction", "op": "gte", "value": 1600},
                {"fact": "quality.c25_no_significant_regression", "op": "eq", "value": True},
            ]
        },
        "D_branch_triggered": {"fact": "arm.d_branch_enabled", "op": "eq", "value": True},
    }
    slots = [
        {"name": "base", "port": {"type": "ModelRef", "role": "student"}, "required": True},
        {"name": "fit", "port": {"type": "DatasetManifest", "role": "FIT", "view": "FIT_SOURCE_MANIFEST"}, "required": True},
        {"name": "dev", "port": {"type": "DatasetManifest", "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY"}, "required": True},
        {"name": "protocol", "port": {"type": "EvaluationProtocol"}, "required": True},
    ]

    j_params = {"rank": "param.rank", "learning_rate": "param.learning_rate", "max_steps": "param.max_steps"}
    layouts = {
        "A1": ("model.batch_equivalence", "capability",
               {"model": "input.base", "data": "input.dev", "protocol": "input.protocol"}, None),
        "A2": ("evaluation.score_candidates", "capability",
               {"model": "input.base", "data": "input.dev", "protocol": "input.protocol"}, None),
        "B1": ("data.admit_fit", "capability", {"data": "input.fit"}, None),
        "C_smoke": ("model.reload_smoke", "capability", {"model": "input.base", "fit": "B1.fit"}, None),
        "C0": ("training.j_continue", "capability", {"model": "input.base", "fit": "input.fit"}, "B1_and_C_smoke"),
        "C25": ("training.j_continue", "capability", {"model": "input.base", "fit": "input.fit"}, "B1_and_C_smoke"),
        "C50": ("training.j_continue", "capability", {"model": "input.base", "fit": "input.fit"}, "C25_safe_and_capacity_sufficient"),
        "C_select": ("selection.winner", "selection",
                     {"reference": "A1.report",
                      "candidate": [{"ref": "C25.report", "conditional": False},
                                    {"ref": "C50.report", "conditional": True}],
                      "control": "C0.report",
                      "protocol": "input.protocol"}, None),
        "D1": ("data.mine_fit_errors", "capability",
               {"selection": "C_select.decision", "fit": "input.fit"}, "D_branch_triggered"),
        "D2": ("training.preference_pair", "capability",
               {"data": "D1.pairs", "model": "input.base"}, "D_branch_triggered"),
        "E1": ("selection.winner", "selection",
               {"reference": "C_select.decision", "candidate": "D2.report", "protocol": "input.protocol"}, None),
        "E2": ("model.merge_quantize", "capability", {"selection": "E1.decision"}, None),
    }
    skippable_deps = {"C_select": {"C50"}, "E1": {"D2"}}
    candidates_map = {"C_select": ["C25", "C50"], "E1": ["D2"]}
    # Comparison-only arms: their reports feed attribution, never the candidate port.
    comparison_only = {"C_select": ["C0"]}
    # Extra required edges the mapping adds on top of the fixture's depends_on.
    added_deps = {"C_select": ["C0"]}
    budget_params = {
        "D1": {"max_fit_per_direction": "param.d1_max_fit_per_direction",
               "target_pairs_per_direction": "param.d1_target_pairs_per_direction"},
        "D2": {"effective_batch_size": "param.d2_effective_batch_size",
               "preference_steps": "param.d2_preference_steps"},
    }

    nodes_out = []
    for rn in r41.get("nodes", []):
        rid = rn["id"]
        if rid not in layouts:
            raise FieldError("nodes", f"unsupported r41 node id {rid!r}", None, code="INVALID_REF")
        cap_id, kind, inputs, cond = layouts[rid]
        deps = []
        for d in rn.get("depends_on", []):
            if d in skippable_deps.get(rid, ()):
                deps.append({"node": d, "conditional": True})
            else:
                deps.append(d)
        # C0 shares C25's condition, so whenever C25 ran C0 did too: a required, non-skippable edge.
        for d in added_deps.get(rid, ()):
            if d not in deps and d not in {x["node"] if isinstance(x, dict) else x for x in deps}:
                deps.append(d)
        nd = {
            "id": rid, "kind": kind, "capability": cap_id, "scope": rn.get("scope", ""),
            "inputs": inputs, "depends_on": deps, "condition": cond,
            "join": rn.get("join", ALL_SUCCESS),
        }
        if kind == "capability":
            nd["parameters"] = dict(j_params) if cap_id == "training.j_continue" else dict(budget_params.get(rid, {}))
        if rid == "C_select":
            nd["input_ports"] = {
                "candidate": {"type": ["EvaluationReport", "SelectionDecision", "ComparisonReport"],
                              "required": False, "multiple": True},
                "control": {"type": ["EvaluationReport"], "required": False},
            }
        if rid == "E1":
            nd["input_ports"] = {
                "candidate": {"type": ["EvaluationReport", "SelectionDecision", "ComparisonReport"], "required": False},
                "control": {"type": ["EvaluationReport"], "required": False},
            }
        if rid in candidates_map:
            nd["candidates"] = candidates_map[rid]
        if rid in comparison_only:
            nd["metadata"] = {"comparison_only": list(comparison_only[rid])}
        if method_ref is not None and cap_id in {"training.j_continue", "training.preference_pair"}:
            nd["method"] = method_ref
        nodes_out.append(nd)

    return TemplateRevision(
        project_id=project_id or "default", template_id=tid, revision=1,
        title=title or raw_tid, slots=slots, nodes=nodes_out, edges=[],
        parameters=parameters, conditions=conditions, protocol=protocol,
        execution=dict(DEFAULT_EXECUTION), status="PLANNING_FIXTURE_ONLY",
        notes=[
            "Compiled from frozen r41.json fixture for graph compilation and boundary tests only.",
            "Not admitted for research queue submission; autostart=false; training_admitted=false.",
            f"source_commit={r41.get('source_commit', '')}",
        ],
        metadata={"source_fixture_id": raw_tid, "excluded": list(r41.get("excluded") or [])},
        parent=parent,
    )
