"""R6 05A template graph compiler contract tests (CPU-only, offline, non-executing)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from xmodel_ext.contracts.legacy import ContractError, canonical, loads
from xmodel_ext.contracts.recipe import (
    CAPABILITIES,
    Port,
    parse_template_port,
    template_port_dict,
)
from xmodel_ext.contracts.methods import new_method_revision, new_preset
from xmodel_ext.evaluation.protocol import (
    new_eval_method,
    new_selection_policy,
    compile_protocol,
)
from xmodel_ext.contracts.template_graph import (
    DAG_SCHEMA,
    JOIN_MODES,
    NODE_KINDS,
    SUCCESS_OR_EXPLICIT_POLICY_SKIP,
    ALL_SUCCESS,
    TEMPLATE_SCHEMA,
    TemplateCompileError,
    TemplateRevision,
    TemplateNode,
    TemplateEdge,
    InputSlot,
    compile_template,
    validate_template,
    validate_condition,
    evaluate_condition,
    policy_skip_receipt,
    is_policy_skip,
    resolve_join,
    evaluate_task_gate,
    topological_levels,
    matrix_node_id,
    dag_to_template,
    sanitize_template,
    template_from_r41,
)
from xmodel_ext.workflow.engine import (
    schedule_template_tasks,
    resolve_template_join,
    run_graph,
)


ROOT = Path(__file__).resolve().parents[2]
R41_PATH = ROOT / "docs" / "implementation" / "0.1.0" / "R6" / "r41.json"


def slot(name, type_, role=None, view=None, required=True):
    port = {"type": type_}
    if role is not None:
        port["role"] = role
    if view is not None:
        port["view"] = view
    return {"name": name, "port": port, "required": required}


def base_template():
    """Small valid typed DAG: baseline + arm_a -> select, with typed slots and param space."""
    return {
        "schema": TEMPLATE_SCHEMA,
        "project_id": "default",
        "template_id": "arm-study",
        "revision": 1,
        "title": "Typed arm study",
        "slots": [
            slot("student", "ModelRef", role="student"),
            slot("fit", "DatasetManifest", role="FIT", view="FIT_SOURCE_MANIFEST"),
            slot("dev", "DatasetManifest", role="DEV_SELECTION", view="DEV_SELECTION_EVAL_ONLY"),
            slot("protocol", "EvaluationProtocol"),
        ],
        "parameters": {
            "max_new_tokens": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
            "rank": {"type": "integer", "default": 16, "minimum": 1, "maximum": 64},
        },
        "nodes": [
            {
                "id": "baseline",
                "kind": "capability",
                "capability": "evaluation.generate_score",
                "inputs": {
                    "model": "input.student",
                    "data": "input.dev",
                    "protocol": "input.protocol",
                },
                "parameters": {"max_new_tokens": "param.max_new_tokens"},
            },
            {
                "id": "arm_a",
                "kind": "capability",
                "capability": "evaluation.generate_score",
                "inputs": {
                    "model": "input.student",
                    "data": "input.dev",
                    "protocol": "input.protocol",
                },
                "parameters": {"max_new_tokens": 4},
            },
            {
                "id": "select",
                "kind": "selection",
                "input_ports": {
                    "reference": {"type": "EvaluationReport"},
                    "candidate": {"type": "EvaluationReport"},
                    "protocol": {"type": "EvaluationProtocol"},
                },
                "output_ports": {"decision": {"type": "SelectionDecision"}},
                "inputs": {
                    "reference": "baseline.report",
                    "candidate": "arm_a.report",
                    "protocol": "input.protocol",
                },
                "join": ALL_SUCCESS,
            },
        ],
        "edges": [],
    }


def matrix_template():
    axes = {"dose": [0, 25, 50], "direction": ["zh-my", "my-zh"]}
    train_in = {
        "student": {"type": "ModelRef", "role": "student"},
        "data": {"type": "DatasetManifest", "role": "FIT"},
    }
    return {
        "project_id": "default",
        "template_id": "matrix-study",
        "revision": 3,
        "title": "Finite matrix study",
        "slots": [
            slot("student", "ModelRef", role="student"),
            slot("fit", "DatasetManifest", role="FIT", view="FIT_SOURCE_MANIFEST"),
            slot("protocol", "EvaluationProtocol"),
        ],
        "nodes": [
            {
                "id": "train",
                "kind": "capability",
                "capability": "custom.matrix_train",
                "matrix": axes,
                "input_ports": train_in,
                "output_ports": {"model": {"type": "ModelArtifact"}},
                "inputs": {"student": "input.student", "data": "input.fit"},
                "parameters": {"mobile_percent": {"matrix": "dose"}},
            },
            {
                "id": "score",
                "kind": "capability",
                "capability": "custom.matrix_score",
                "matrix": axes,
                "input_ports": {"model": {"type": "ModelArtifact"}},
                "output_ports": {"report": {"type": "EvaluationReport"}},
                "inputs": {"model": "train.model"},
            },
            {
                "id": "summary",
                "kind": "selection",
                "input_ports": {
                    "reports": {"type": "EvaluationReport", "multiple": True},
                    "protocol": {"type": "EvaluationProtocol"},
                },
                "output_ports": {"decision": {"type": "SelectionDecision"}},
                "inputs": {"reports": "score.report", "protocol": "input.protocol"},
                "join": ALL_SUCCESS,
            },
        ],
    }


def barrier_template():
    """R41-like conditional barrier: required C25/A1, conditional C50 -> select."""
    t = base_template()
    t["nodes"] = [
        {
            "id": "A1",
            "kind": "capability",
            "capability": "evaluation.generate_score",
            "inputs": {"model": "input.student", "data": "input.dev", "protocol": "input.protocol"},
            "parameters": {"max_new_tokens": 4},
        },
        {
            "id": "C25",
            "kind": "capability",
            "capability": "evaluation.generate_score",
            "inputs": {"model": "input.student", "data": "input.dev", "protocol": "input.protocol"},
            "parameters": {"max_new_tokens": 4},
        },
        {
            "id": "C50",
            "kind": "capability",
            "capability": "evaluation.generate_score",
            "condition": {
                "all": [
                    {"fact": "capacity.min_mobile_rows_per_direction", "op": "gte", "value": 1600},
                    {"fact": "quality.c25_safe", "op": "eq", "value": True},
                ]
            },
            "inputs": {"model": "input.student", "data": "input.dev", "protocol": "input.protocol"},
            "parameters": {"max_new_tokens": 4},
        },
        {
            "id": "C_select",
            "kind": "selection",
            "input_ports": {
                "reference": {"type": "EvaluationReport"},
                "candidate": {"type": "EvaluationReport"},
                "protocol": {"type": "EvaluationProtocol"},
            },
            "output_ports": {"decision": {"type": "SelectionDecision"}},
            "inputs": {
                "reference": "A1.report",
                "candidate": "C25.report",
                "protocol": "input.protocol",
            },
            "depends_on": ["C25", "A1", {"node": "C50", "conditional": True}],
            "join": SUCCESS_OR_EXPLICIT_POLICY_SKIP,
            "candidates": ["C25", "C50"],
        },
    ]
    t["conditions"] = {}
    return t


def codes(result):
    return [d["code"] for d in result["diagnostics"] if d.get("severity", "error") == "error"]


def err_diags(result):
    return [d for d in result["diagnostics"] if d.get("severity", "error") == "error"]


class TemplateRoundtripTests(unittest.TestCase):
    def test_valid_compiles_dag_and_empty_diagnostics(self):
        t = TemplateRevision.from_dict(base_template())
        c = compile_template(t)
        self.assertTrue(c.valid)
        self.assertEqual(c.diagnostics, ())
        self.assertEqual(c.dag["schema"], DAG_SCHEMA)
        self.assertEqual(c.dag["nodes"][0].keys() >= {"id", "kind", "inputs", "input_ports", "output_ports", "join"}, True)
        self.assertEqual(c.levels, (("arm_a", "baseline"), ("select",)))
        self.assertEqual(list(c.order), ["arm_a", "baseline", "select"])
        self.assertEqual(c.dag["dependencies"]["select"], ["arm_a", "baseline"])
        self.assertFalse(c.dag["runnable"])
        self.assertFalse(c.dag["training_authorized"])
        self.assertFalse(c.dag["autostart"])
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["baseline"]["parameters"]["max_new_tokens"], "param.max_new_tokens")
        self.assertEqual(by_id["baseline"]["input_ports"]["data"]["type"], "DatasetManifest")
        self.assertEqual(by_id["select"]["kind"], "selection")
        self.assertEqual(by_id["select"]["adoption_policy"], "HUMAN_DECISION_ONLY")

    def test_template_json_dict_roundtrip_and_order_independence(self):
        raw = base_template()
        t1 = TemplateRevision.from_dict(raw)
        self.assertEqual(TemplateRevision.from_json(t1.canonical_json), t1)
        self.assertEqual(TemplateRevision.from_dict(t1.to_dict()), t1)
        self.assertEqual(TemplateRevision.from_json(t1.to_json()).digest, t1.digest)
        self.assertEqual(t1.ref["kind"], "template")
        self.assertEqual(t1.ref["digest"], t1.digest)
        self.assertEqual(len(t1.ref["digest"]), 64)

        reordered = copy.deepcopy(raw)
        reordered["nodes"] = list(reversed(reordered["nodes"]))
        t2 = TemplateRevision.from_dict(reordered)
        self.assertEqual(t1.digest, t2.digest)
        self.assertEqual(compile_template(t1).dag, compile_template(t2).dag)

    def test_compiled_dag_roundtrip_preserves_expanded_graph(self):
        t = TemplateRevision.from_dict(matrix_template())
        c1 = compile_template(t)
        rebuilt = dag_to_template(c1.dag)
        self.assertIsInstance(rebuilt, TemplateRevision)
        c2 = compile_template(rebuilt)
        self.assertEqual(c1.dag["graph_digest"], c2.dag["graph_digest"])
        self.assertEqual(c1.dag["order"], c2.dag["order"])
        self.assertEqual(c1.dag["levels"], c2.dag["levels"])
        self.assertEqual(c1.dag["joins"], c2.dag["joins"])
        self.assertEqual(c1.dag["dependencies"], c2.dag["dependencies"])

    def test_unknown_node_field_located_with_node_field_code_reason(self):
        raw = base_template()
        raw["nodes"][1]["mystery_option"] = 123
        r = validate_template(raw)
        self.assertFalse(r["valid"])
        matches = [d for d in err_diags(r) if d["code"] == "UNKNOWN_FIELD"]
        self.assertEqual(len(matches), 1)
        d = matches[0]
        self.assertEqual(d["node"], "arm_a")
        self.assertEqual(d["field"], "mystery_option")
        self.assertTrue(d["reason"])
        with self.assertRaises(TemplateCompileError) as ctx:
            compile_template(raw)
        self.assertEqual(ctx.exception.diagnostics, r["diagnostics"])
        self.assertEqual(ctx.exception.to_dict()["valid"], False)

    def test_validate_never_raises_on_hostile_shapes(self):
        for bad in (None, 42, "not a template", {"nodes": "nope"}, {"nodes": [{"id": 123}]},
                    {"project_id": "default", "template_id": "x", "nodes": [{"id": "a", "depends_on": [None]}]}):
            with self.subTest(bad=bad):
                r = validate_template(bad)
                self.assertFalse(r["valid"])
                for d in r["diagnostics"]:
                    self.assertIn("node", d)
                    self.assertIsInstance(d["field"], str)
                    self.assertIsInstance(d["code"], str)
                    self.assertTrue(d["reason"])
                with self.assertRaises(ContractError):
                    compile_template(bad)

    def test_top_level_schema_and_duplicate_ids_rejected(self):
        raw = base_template()
        raw["schema"] = "evil.schema.v9"
        raw["nodes"].append(copy.deepcopy(raw["nodes"][0]))
        r = validate_template(raw)
        self.assertIn("INVALID_TEMPLATE_SCHEMA", codes(r))
        self.assertIn("DUPLICATE_NODE_ID", codes(r))
        self.assertEqual(JOIN_MODES, {"all_success", "success_or_explicit_policy_skip"})
        self.assertEqual(NODE_KINDS, {"capability", "human", "external", "selection"})


class TypedPortAndSlotTests(unittest.TestCase):
    def test_parse_template_port_variants(self):
        p = parse_template_port({"type": "ModelRef", "role": "student"})
        self.assertEqual(p, Port(("ModelRef",), "student", None))
        u = parse_template_port({"type": ["ModelRef", "ModelArtifact"], "required": False})
        self.assertEqual(set(u.types), {"ModelRef", "ModelArtifact"})
        self.assertEqual(template_port_dict(p)["type"], "ModelRef")
        with self.assertRaises(ContractError):
            parse_template_port({"type": "NotAType"})
        with self.assertRaises(ContractError):
            parse_template_port({"type": "ModelRef", "role": "bogus"})

    def test_wrong_port_type_role_and_view_mismatch(self):
        # Dataset view mismatch: DEV slot into FIT input on data.match_supervision? Use explicit custom node.
        raw = base_template()
        raw["nodes"].append({
            "id": "train",
            "kind": "capability",
            "capability": "training.lora_sft",
            "inputs": {
                "student": "input.student",
                "data": "input.dev",  # DEV_SELECTION into FIT port
                "budget": "arm_a.report",  # EvaluationReport into MatchedBudgetPlan
            },
            "parameters": {},
        })
        # remove budget error noise? Keep both wrong ports and assert each localized.
        r = validate_template(raw)
        pm = [d for d in err_diags(r) if d["code"] == "PORT_MISMATCH"]
        self.assertGreaterEqual(len(pm), 2)
        data_d = next(d for d in pm if d["port"] == "data")
        self.assertEqual(data_d["node"], "train")
        self.assertEqual(data_d["field"], "inputs.data")
        self.assertIn("actual", data_d)
        self.assertIn("expected", data_d)

        # role mismatch: teacher ModelRef into student ModelRef port
        raw2 = base_template()
        raw2["slots"].append(slot("teacher", "ModelRef", role="teacher"))
        raw2["nodes"].append({
            "id": "student_consumer", "kind": "capability", "capability": "custom.student_consumer",
            "input_ports": {"model": {"type": "ModelRef", "role": "student"}},
            "output_ports": {"report": {"type": "EvaluationReport"}},
            "inputs": {"model": "input.teacher"},
        })
        r2 = validate_template(raw2)
        pm2 = [d for d in err_diags(r2) if d["code"] == "PORT_MISMATCH"]
        self.assertTrue(any(d["node"] == "student_consumer" and d["port"] == "model" for d in pm2), pm2)

    def test_unknown_ports_and_missing_required_input(self):
        raw = base_template()
        raw["nodes"][0]["inputs"]["stuudent"] = "input.student"  # typo port on target
        r = validate_template(raw)
        ip = [d for d in err_diags(r) if d["code"] == "INVALID_PORT"]
        self.assertTrue(any(d["node"] == "baseline" and d["field"] == "inputs.stuudent" for d in ip))

        raw2 = base_template()
        raw2["nodes"][2]["inputs"]["reference"] = "baseline.modle"  # unknown output port on source
        r2 = validate_template(raw2)
        self.assertTrue(any(d["code"] == "INVALID_PORT" and d["node"] == "select" for d in err_diags(r2)))

        raw3 = base_template()
        del raw3["nodes"][2]["inputs"]["protocol"]  # required input unbound
        r3 = validate_template(raw3)
        self.assertTrue(any(
            d["code"] == "MISSING_REQUIRED_INPUT" and d["node"] == "select" and d["port"] == "protocol"
            for d in err_diags(r3)
        ))

    def test_dangling_slot_node_edge_and_multiple_bindings(self):
        raw = base_template()
        raw["nodes"][0]["inputs"]["model"] = "input.nonexistent"
        raw["nodes"][1]["depends_on"] = ["ghost_node"]
        raw["edges"] = [{"source": "arm_a.report", "target": "missing_target.data"}]
        r = validate_template(raw)
        dangling = [d for d in err_diags(r) if d["code"] == "DANGLING_DEPENDENCY"]
        self.assertGreaterEqual(len(dangling), 3)
        self.assertTrue(any(d.get("slot") == "nonexistent" for d in dangling))
        self.assertTrue(any(d.get("target_node") == "ghost_node" for d in dangling))
        self.assertTrue(any(d.get("target_node") == "missing_target" for d in dangling))

        raw2 = base_template()
        raw2["nodes"][2]["inputs"]["reference"] = "arm_a.report"  # same as candidate, still unique per port
        # Bind two distinct producers to same single port via edges
        raw2["edges"] = [{"source": "baseline.report", "target": "select.reference"}]
        r2 = validate_template(raw2)
        self.assertIn("PORT_MULTIPLE_BINDINGS", codes(r2))

        raw3 = base_template()
        raw3["edges"] = [{"source": "baseline.report", "target": "select"}]  # no target port for data source
        r3 = validate_template(raw3)
        self.assertIn("TARGET_PORT_REQUIRED", codes(r3))

    def test_recipe_ports_and_value_compatibility_unchanged(self):
        self.assertIn("evaluation.generate_score", CAPABILITIES)
        # Recipe v1 strict parser unchanged: ModelRef role required in recipe input slots.
        with self.assertRaises(ContractError):
            from xmodel_ext.contracts.recipe import parse_port
            parse_port({"type": "ModelRef"})


class CycleTopologyTests(unittest.TestCase):
    def test_cycle_and_self_loop_localized(self):
        raw = base_template()
        raw["nodes"][0]["depends_on"] = ["arm_a"]
        raw["nodes"][1]["depends_on"] = ["select"]
        raw["nodes"][2]["depends_on"] = ["baseline"]  # baseline -> arm_a? edges already baseline->select
        # Make explicit clean cycle via depends_on only on custom nodes
        raw = base_template()
        raw["nodes"] = [
            {"id": "A", "kind": "capability", "capability": "custom.noop",
             "input_ports": {}, "output_ports": {"out": {"type": "EvaluationReport"}},
             "depends_on": ["C"]},
            {"id": "B", "kind": "capability", "capability": "custom.noop",
             "input_ports": {}, "output_ports": {}, "depends_on": ["A"]},
            {"id": "C", "kind": "capability", "capability": "custom.noop",
             "input_ports": {}, "output_ports": {}, "depends_on": ["B"]},
        ]
        raw["edges"] = []
        r = validate_template(raw)
        cyc = [d for d in err_diags(r) if d["code"] == "DEPENDENCY_CYCLE"]
        self.assertTrue(cyc)
        self.assertTrue(any(set(d["nodes"]) == {"A", "B", "C"} for d in cyc))
        for d in cyc:
            self.assertEqual(d["cycle"][0], d["cycle"][-1])
            self.assertGreaterEqual(len(d["cycle"]), 3)

        raw_self = copy.deepcopy(raw)
        raw_self["nodes"] = [dict(raw_self["nodes"][0], depends_on=["A"])]
        r2 = validate_template(raw_self)
        cyc2 = [d for d in err_diags(r2) if d["code"] == "DEPENDENCY_CYCLE"]
        self.assertTrue(cyc2 and cyc2[0]["cycle"] == ["A", "A"])
        with self.assertRaises(ContractError):
            topological_levels(["A"], {"A": ["A"]})

    def test_cycle_through_port_edges_detected(self):
        raw = base_template()
        raw["nodes"][0]["inputs"]["model"] = "arm_a.model_out"  # arm_a has no model_out -> port err
        # Use custom typed loop nodes to test port-edge cycle
        raw["nodes"] = [
            {"id": "n1", "input_ports": {"in": {"type": "EvaluationReport"}},
             "output_ports": {"out": {"type": "EvaluationReport"}},
             "inputs": {"in": "n2.out"}},
            {"id": "n2", "input_ports": {"in": {"type": "EvaluationReport"}},
             "output_ports": {"out": {"type": "EvaluationReport"}},
             "inputs": {"in": "n1.out"}},
        ]
        raw["edges"] = []
        r = validate_template(raw)
        self.assertIn("DEPENDENCY_CYCLE", codes(r))


class ConditionWhitelistTests(unittest.TestCase):
    def test_valid_structured_and_named_conditions(self):
        raw = base_template()
        raw["conditions"] = {
            "B1_and_C_smoke": {
                "all": [
                    {"fact": "capacity.min_mobile_rows_per_direction", "op": "gte", "value": 800},
                    {"any": [
                        {"fact": "upstream.b1_admitted", "op": "eq", "value": True},
                        {"not": {"fact": "upstream.b1_blocked", "op": "eq", "value": True}},
                    ]},
                ]
            }
        }
        raw["nodes"][1]["condition"] = "B1_and_C_smoke"
        raw["nodes"][2]["condition"] = {"ref": "B1_and_C_smoke"}
        # note: select has condition -> conditional_node runtime; keep join all_success
        c = compile_template(raw)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertIsInstance(by_id["arm_a"]["condition"], dict)
        self.assertEqual(by_id["arm_a"]["condition"], by_id["select"]["condition"])
        self.assertEqual(by_id["arm_a"]["condition_name"], "B1_and_C_smoke")

        facts = {
            "capacity": {"min_mobile_rows_per_direction": 900},
            "upstream": {"b1_admitted": True, "b1_blocked": False},
        }
        self.assertTrue(evaluate_condition(by_id["arm_a"]["condition"], facts))
        facts["capacity"]["min_mobile_rows_per_direction"] = 799
        self.assertFalse(evaluate_condition(by_id["arm_a"]["condition"], facts))

    def test_arbitrary_expressions_rejected_with_location(self):
        bad_conditions = [
            ("capacity >= 1600 and C25 > 0", "ARBITRARY_EXPRESSION"),
            ("__import__('os').system('echo pwned')", "ARBITRARY_EXPRESSION"),
            ("lambda: True", "ARBITRARY_EXPRESSION"),
            ("eval('1+1')", "ARBITRARY_EXPRESSION"),
            ("B1_and_C_smoke", "CONDITION_NOT_WHITELISTED"),  # undeclared name is not whitelisted
            ({"expr": "a > 1"}, "ARBITRARY_EXPRESSION"),
            ({"expression": "__import__('os')"}, "ARBITRARY_EXPRESSION"),
            ({"fact": "capacity.rows", "op": "exec", "value": 1}, "CONDITION_OP_NOT_ALLOWED"),
            ({"fact": "os.environ", "op": "eq", "value": "PATH"}, "CONDITION_FACT_NOT_ALLOWED"),
            ({"fact": "capacity.rows", "op": "gt", "value": "not a number"}, "CONDITION_INVALID"),
            (True, "CONDITION_INVALID"),
            ({"unknown_key": [1]}, "CONDITION_INVALID"),
        ]
        for cond, expected_code in bad_conditions:
            with self.subTest(cond=cond):
                raw = base_template()
                raw["nodes"][1]["condition"] = cond
                r = validate_template(raw)
                self.assertFalse(r["valid"])
                matches = [d for d in err_diags(r) if d["code"] == expected_code]
                self.assertTrue(matches, f"expected {expected_code}, got {codes(r)}")
                self.assertEqual(matches[0]["node"], "arm_a")
                self.assertEqual(matches[0]["field"], "condition")

    def test_condition_runtime_missing_fact_fails_closed(self):
        cond = validate_condition({"fact": "capacity.min_rows", "op": "gte", "value": 10})
        with self.assertRaises(ContractError):
            evaluate_condition(cond, {})
        self.assertFalse(evaluate_condition(cond, {}, missing="false"))
        # Runtime gate treats missing condition fact as WAIT, never skip or run.
        node = {"id": "n", "kind": "capability", "condition": cond, "join": ALL_SUCCESS}
        g = evaluate_task_gate(node, {}, {})
        self.assertEqual(g["action"], "WAIT")
        self.assertFalse(g["policy_skip"])


class FiniteMatrixTests(unittest.TestCase):
    def test_finite_matrix_expands_pairwise_and_broadcast(self):
        t = TemplateRevision.from_dict(matrix_template())
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        nodes = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(len(c.dag["nodes"]), 6 + 6 + 1)
        id0 = matrix_node_id("train", {"dose": 0, "direction": "zh-my"})
        self.assertIn(id0, nodes)
        self.assertEqual(nodes[id0]["parameters"]["mobile_percent"], 0)
        self.assertEqual(nodes[id0]["matrix"], {"dose": 0, "direction": "zh-my"})

        # Pairwise: score cell only depends on matching train cell (plus slot bindings)
        score_cell = matrix_node_id("score", {"dose": 25, "direction": "my-zh"})
        deps = c.dag["dependencies"][score_cell]
        expected_train = matrix_node_id("train", {"dose": 25, "direction": "my-zh"})
        self.assertEqual(deps, [expected_train])

        # Summary multiple port collects all 6 score reports and waits for all 6 cells
        self.assertEqual(len(c.dag["dependencies"]["summary"]), 6)
        self.assertIsInstance(nodes["summary"]["inputs"]["reports"], list)
        self.assertEqual(len(nodes["summary"]["inputs"]["reports"]), 6)
        # summary is last level
        self.assertEqual(c.dag["levels"][-1], ["summary"])
        self.assertEqual(len(c.dag["levels"][0]), 6)  # 6 train cells in level 0

    def test_explicit_cell_reference_and_dangling_cell(self):
        raw = matrix_template()
        raw["nodes"][2]["inputs"] = {"reports": "score.report", "protocol": "input.protocol"}
        raw["edges"] = [
            {"source": "score[dose=25,direction=zh-my].report", "target": "summary.reports"}
        ]
        # Replace multiple binding from all cells by removing summary.inputs.reports
        del raw["nodes"][2]["inputs"]["reports"]
        c = compile_template(raw)
        self.assertTrue(c.valid, c.diagnostics)
        target_cell = matrix_node_id("score", {"dose": 25, "direction": "zh-my"})
        self.assertEqual(c.dag["dependencies"]["summary"], [target_cell])

        bad = copy.deepcopy(raw)
        bad["edges"] = [
            {"source": "score[dose=75,direction=zh-my].report", "target": "summary.reports"}
        ]
        r = validate_template(bad)
        self.assertTrue(any(d["code"] == "DANGLING_DEPENDENCY" for d in err_diags(r)), codes(r))

        bad_axis = copy.deepcopy(raw)
        bad_axis["edges"] = [
            {"source": "score[rate=1,direction=zh-my].report", "target": "summary.reports"}
        ]
        r2 = validate_template(bad_axis)
        self.assertIn("INVALID_MATRIX_REFERENCE", codes(r2))

    def test_unbounded_and_oversized_matrices_rejected(self):
        for m, expected in [
            ({"dose": "range(0,100000)"}, "MATRIX_NOT_FINITE"),
            ({"dose": {"start": 0, "stop": 10, "step": 1}}, "MATRIX_NOT_FINITE"),
            ({"dose": list(range(100))}, "MATRIX_TOO_LARGE"),
            ({"a": list(range(16)), "b": list(range(16)), "c": list(range(16))}, "MATRIX_TOO_LARGE"),
            ({"dose": [0, 0]}, "MATRIX_NOT_FINITE"),  # duplicate values ambiguous
            ({"dose": []}, "MATRIX_NOT_FINITE"),
        ]:
            with self.subTest(m=m):
                raw = matrix_template()
                raw["nodes"][0]["matrix"] = m
                r = validate_template(raw)
                self.assertIn(expected, codes(r))
                d = next(x for x in err_diags(r) if x["code"] == expected)
                self.assertEqual(d["node"], "train")
                self.assertEqual(d["field"], "matrix")


class RetryAndHygieneTests(unittest.TestCase):
    def test_infinite_and_unbounded_retry_rejected(self):
        bad_retries = [
            ({"max_attempts": -1}, "INFINITE_RETRY_FORBIDDEN"),
            ({"max_attempts": 0}, "INFINITE_RETRY_FORBIDDEN"),
            ({"max_attempts": "infinite"}, "INFINITE_RETRY_FORBIDDEN"),
            ({"max_attempts": None}, "INFINITE_RETRY_FORBIDDEN"),
            ({"infinite": True, "max_attempts": 3}, "INFINITE_RETRY_FORBIDDEN"),
            ("always", "INFINITE_RETRY_FORBIDDEN"),
            (True, "INFINITE_RETRY_FORBIDDEN"),
            ({"max_attempts": 1000}, "RETRY_LIMIT_EXCEEDED"),
        ]
        for retry, expected in bad_retries:
            with self.subTest(retry=retry):
                raw = base_template()
                raw["nodes"][0]["retry"] = retry
                r = validate_template(raw)
                self.assertIn(expected, codes(r))
                d = next(x for x in err_diags(r) if x["code"] == expected)
                self.assertEqual(d["node"], "baseline")
                self.assertEqual(d["field"], "retry")

        raw_ok = base_template()
        raw_ok["nodes"][0]["retry"] = {"max_attempts": 3, "backoff_seconds": 1.5}
        c = compile_template(raw_ok)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["baseline"]["retry"]["max_attempts"], 3)
        self.assertEqual(by_id["arm_a"]["retry"]["max_attempts"], 1)

    def test_secret_absolute_path_runtime_and_authority_rejected(self):
        raw = base_template()
        raw["nodes"][0]["api_key"] = "sk-live-123"
        raw["nodes"][1]["checkpoint"] = "/home/cc/weights/ckpt"
        raw["nodes"][1]["run_id"] = "run-123"
        raw["autostart"] = True  # unknown top-level or authority
        raw["execution"] = {"approval": "auto", "autostart": True}
        r = validate_template(raw)
        cs = codes(r)
        self.assertIn("SECRET_FIELD_FORBIDDEN", cs)
        self.assertIn("ABSOLUTE_PATH_FORBIDDEN", cs)
        self.assertIn("RUNTIME_STATE_FORBIDDEN", cs)
        self.assertIn("EXECUTION_AUTHORITY_FORBIDDEN", cs)

        raw_script = base_template()
        raw_script["nodes"][0]["command"] = "python train.py"
        r2 = validate_template(raw_script)
        self.assertIn("SCRIPT_FORBIDDEN", codes(r2))

    def test_sanitize_template_strips_forbidden_content_and_derives_new_revision(self):
        raw = base_template()
        raw["revision"] = 4
        raw["title"] = "Good title"
        raw["nodes"][0]["api_key"] = "secret-token"
        raw["nodes"][0]["local_dir"] = "C:\\Users\\cc\\ckpt"
        raw["nodes"][1]["sample_text"] = "private corpus row body"
        clean = sanitize_template(raw)
        self.assertEqual(clean["title"], "Good title")
        self.assertNotIn("api_key", json.dumps(clean))
        self.assertNotIn("C:", json.dumps(clean))
        self.assertNotIn("private corpus row body", json.dumps(clean))
        t_clean = TemplateRevision.from_dict(clean)
        self.assertTrue(validate_template(clean)["valid"])
        with self.assertRaises(Exception):
            t_clean.title = "mutate"  # frozen dataclass


class HumanExternalSelectionTests(unittest.TestCase):
    def _human_node(self):
        return {
            "id": "review",
            "kind": "human",
            "human": {"review_kind": "blind_preference_review", "gate": True},
            "input_ports": {"pairs": {"type": "EvaluationReport"}},
            "output_ports": {"receipt": {"type": "ReviewReceipt"}},
            "inputs": {"pairs": "baseline.report"},
        }

    def test_human_and_external_tasks_compile_and_never_auto_execute(self):
        raw = base_template()
        raw["nodes"].append(self._human_node())
        raw["nodes"].append({
            "id": "external_gen",
            "kind": "external",
            "handoff": {"channel": "drive_exchange", "purpose": "external_teacher_generation"},
            "input_ports": {"request": {"type": "EvaluationReport"}},
            "output_ports": {"manifest": {"type": "HandoffManifest"}},
            "inputs": {"request": "baseline.report"},
            "depends_on": ["review"],
        })
        c = compile_template(raw)
        self.assertTrue(c.valid, c.diagnostics)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        h = by_id["review"]
        self.assertEqual(h["executor"], "human")
        self.assertFalse(h["auto_execute"])
        self.assertTrue(h["human_gate"])
        self.assertTrue(h["release_lease_on_wait"])
        e = by_id["external_gen"]
        self.assertEqual(e["executor"], "external")
        self.assertTrue(e["waits_external"])
        self.assertTrue(e["release_lease_on_wait"])
        self.assertFalse(e["handoff"]["auto_accept"])
        self.assertFalse(e["auto_execute"])

        sched = schedule_template_tasks(c.dag, {"baseline": "SUCCEEDED", "arm_a": "SUCCEEDED"})
        self.assertEqual(sched["tasks"]["review"]["action"], "AWAIT_HUMAN")
        self.assertEqual(sched["tasks"]["review"]["status"], "PAUSED")
        self.assertNotIn("review", sched["ready"])
        # review not yet SUCCEEDED -> external_gen waits
        self.assertNotIn("external_gen", sched["ready"])

        # Once review human receipt SUCCEEDED -> external task enters handoff / WAITING_EXTERNAL, not native run
        sched2 = schedule_template_tasks(c.dag, {"baseline": "SUCCEEDED", "review": "SUCCEEDED"})
        self.assertEqual(sched2["tasks"]["external_gen"]["next_status"], "WAITING_EXTERNAL")
        self.assertNotIn("external_gen", sched2["ready"])

    def test_human_and_external_invalid_configs_rejected(self):
        raw = base_template()
        h = self._human_node()
        h["human"] = {"review_kind": "blind", "requires_confirmation": False}
        raw["nodes"].append(h)
        self.assertIn("HUMAN_CONFIRMATION_REQUIRED", codes(validate_template(raw)))

        raw2 = base_template()
        h2 = self._human_node()
        h2["output_ports"] = {}
        raw2["nodes"].append(h2)
        self.assertIn("HUMAN_OUTPUT_REQUIRED", codes(validate_template(raw2)))

        raw3 = base_template()
        raw3["nodes"].append({
            "id": "ext", "kind": "external", "output_ports": {"manifest": {"type": "HandoffManifest"}},
        })
        self.assertIn("EXTERNAL_HANDOFF_REQUIRED", codes(validate_template(raw3)))

        raw4 = base_template()
        raw4["nodes"].append({
            "id": "ext", "kind": "external",
            "handoff": {"channel": "shell"}, "output_ports": {"manifest": {"type": "HandoffManifest"}},
        })
        self.assertIn("EXTERNAL_CHANNEL_FORBIDDEN", codes(validate_template(raw4)))

        raw5 = base_template()
        raw5["nodes"].append({
            "id": "ext", "kind": "external",
            "handoff": {"channel": "drive_exchange", "auto_accept": True},
            "output_ports": {"manifest": {"type": "HandoffManifest"}},
        })
        self.assertIn("EXTERNAL_AUTO_ACCEPT_FORBIDDEN", codes(validate_template(raw5)))

    def test_premature_selection_variants_rejected(self):
        # 1. non-blocking join any_success
        raw = base_template()
        raw["nodes"][2]["join"] = "any_success"
        r = validate_template(raw)
        self.assertIn("PREMATURE_SELECTION", codes(r))

        # 2. auto promotion flag
        raw2 = base_template()
        raw2["nodes"][2]["auto_promote"] = True
        r2 = validate_template(raw2)
        self.assertIn("AUTO_PROMOTION_FORBIDDEN", codes(r2))
        raw2b = base_template()
        raw2b["nodes"][2]["adoption_policy"] = "AUTO_REPLACE"
        self.assertIn("AUTO_PROMOTION_FORBIDDEN", codes(validate_template(raw2b)))

        # 3. missing protocol on selection node
        raw3 = base_template()
        del raw3["nodes"][2]["inputs"]["protocol"]
        r3 = validate_template(raw3)
        self.assertIn("PREMATURE_SELECTION", codes(r3))

        # 4. declared candidate omitted from dependencies (early selection before comparing all arms)
        b = barrier_template()
        b["nodes"][3]["depends_on"] = ["C25", "A1"]  # omits C50 while candidates declares C50
        r4 = validate_template(b)
        prem = [d for d in err_diags(r4) if d["code"] == "PREMATURE_SELECTION"]
        self.assertTrue(prem)
        self.assertTrue(any("C50" in d.get("missing_candidates", []) for d in prem), prem)

        # 5. conditional parent on selection with join all_success (not success_or_explicit_policy_skip)
        b2 = barrier_template()
        b2["nodes"][3]["join"] = ALL_SUCCESS
        r5 = validate_template(b2)
        self.assertIn("PREMATURE_SELECTION", codes(r5))

        # 6. human review made policy-skippable into selection
        b3 = barrier_template()
        b3["nodes"].append({
            "id": "human_gate", "kind": "human",
            "human": {"review_kind": "adoption_gate", "gate": True},
            "input_ports": {}, "output_ports": {"receipt": {"type": "ReviewReceipt"}},
        })
        # selection without candidate edges but with human gate skipped -> also human gate skippable error
        b3["nodes"][3]["depends_on"] = ["C25", "A1", "C50", {"node": "human_gate", "conditional": True}]
        r6 = validate_template(b3)
        self.assertIn("HUMAN_GATE_SKIPPABLE", codes(r6))

    def test_valid_selection_with_policy_skip_barrier_passes(self):
        c = compile_template(barrier_template())
        self.assertTrue(c.valid, c.diagnostics)
        j = c.dag["joins"]["C_select"]
        self.assertEqual(j["mode"], SUCCESS_OR_EXPLICIT_POLICY_SKIP)
        self.assertEqual(j["conditional_parents"], ["C50"])
        self.assertEqual(j["required_parents"], ["A1", "C25"])


class BarrierRuntimeAndStaticTests(unittest.TestCase):
    def test_static_barrier_misconfigurations(self):
        # success_or_explicit_policy_skip without any conditional parent
        raw = barrier_template()
        raw["nodes"][3]["depends_on"] = ["C25", "A1", "C50"]  # none marked conditional
        raw["nodes"][3]["candidates"] = []
        r = validate_template(raw)
        self.assertIn("BARRIER_NO_CONDITIONAL_PARENT", codes(r))

        # conditional edge into all_success node
        raw2 = base_template()
        raw2["nodes"][0]["depends_on"] = [{"node": "arm_a", "conditional": True}]
        r2 = validate_template(raw2)
        self.assertIn("JOIN_MODE_MISMATCH", codes(r2))

        # conditional data edge into required input port
        raw3 = barrier_template()
        raw3["edges"] = [{
            "source": "C50.report", "target": "C_select.candidate", "conditional": True,
        }]
        r3 = validate_template(raw3)
        self.assertIn("CONDITIONAL_REQUIRED_PORT", codes(r3))

    def test_resolve_join_and_policy_skip_rules(self):
        self.assertTrue(is_policy_skip(policy_skip_receipt("C50", "capacity_below_1600")))
        self.assertFalse(is_policy_skip({"status": "SKIPPED"}))
        self.assertFalse(is_policy_skip({"status": "SKIPPED", "policy_skip": True, "reason": ""}))
        self.assertFalse(is_policy_skip({"status": "FAILED", "policy_skip": True, "reason": "x"}))
        self.assertFalse(is_policy_skip({"status": "CANCELLED"}))

        base_up = {"C25": "SUCCEEDED", "A1": "SUCCEEDED"}
        # C50 running / waiting_external / paused / missing -> WAIT (never ready)
        for st in ("PENDING", "READY", "RUNNING", "WAITING_EXTERNAL", "PAUSED", "INTERRUPTED"):
            d = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP, {**base_up, "C50": st}, skippable=["C50"])
            self.assertEqual(d["action"], "WAIT", st)
            self.assertFalse(d["ready"])
        d_miss = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP, dict(base_up), skippable=["C50"])
        self.assertEqual(d_miss["action"], "WAIT")

        # Resource insufficient / resource-blocked -> WAIT (never policy skip, never run)
        for res_out in ("RESOURCE_WAIT", {"status": "BLOCKED", "reason": "GPU resource insufficient"},
                        {"status": "BLOCKED", "code": "RESOURCE_INSUFFICIENT"}):
            d = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP, {**base_up, "C50": res_out}, skippable=["C50"])
            self.assertEqual(d["action"], "WAIT", res_out)

        # Valid reasoned policy skip on conditional edge -> READY
        ok = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP, {**base_up, "C50": policy_skip_receipt("C50", "below_1600")},
                          skippable=["C50"])
        self.assertEqual(ok["action"], "READY")
        self.assertTrue(ok["ready"])
        self.assertEqual(ok["policy_skipped_parents"], ["C50"])

        # Failure / cancel / bare skip / unexplained skip / required parent skip -> never READY
        for bad in ("FAILED", "CANCELLED", {"status": "SKIPPED"},
                    {"status": "SKIPPED", "policy_skip": True, "reason": ""}):
            d = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP, {**base_up, "C50": bad}, skippable=["C50"])
            self.assertEqual(d["action"], "BLOCKED", bad)
            self.assertFalse(d["ready"])

        req_skip = resolve_join(SUCCESS_OR_EXPLICIT_POLICY_SKIP,
                                {"C25": policy_skip_receipt("C25", "no_rows"), "A1": "SUCCEEDED",
                                 "C50": policy_skip_receipt("C50", "no_rows")},
                                skippable=["C50"])
        self.assertNotEqual(req_skip["action"], "READY")
        self.assertFalse(req_skip["ready"])

        # all_success never accepts policy skip
        a = resolve_join(ALL_SUCCESS, {**base_up, "C50": policy_skip_receipt("C50", "below_1600")})
        self.assertNotEqual(a["action"], "READY")

        # Invalid join mode fails closed
        with self.assertRaises(ContractError):
            resolve_join("any_success", base_up)

    def test_task_gate_cascade_and_r41_d_branch_barriers(self):
        d1_cond = {"fact": "arm.d_branch_enabled", "op": "eq", "value": True}
        d1 = {"id": "D1", "kind": "capability", "condition": d1_cond, "join": ALL_SUCCESS,
              "conditional_parents": [], "required_parents": ["C_select"]}
        g1 = evaluate_task_gate(d1, {"C_select": "SUCCEEDED"}, {"arm": {"d_branch_enabled": False}})
        self.assertEqual(g1["action"], "POLICY_SKIP")
        self.assertEqual(g1["status"], "SKIPPED")
        self.assertTrue(is_policy_skip(g1))
        self.assertTrue(g1["reason"])

        # D2 depends on D1 (all_success) and own condition false -> policy skip receipt
        d2 = {"id": "D2", "kind": "capability", "condition": d1_cond, "join": ALL_SUCCESS,
              "conditional_parents": [], "required_parents": ["D1"]}
        g2 = evaluate_task_gate(d2, {"D1": g1}, {"arm": {"d_branch_enabled": False}})
        self.assertTrue(is_policy_skip(g2))

        # E1 barrier: C_select SUCCEEDED, D2 explicit policy skip -> E1 ready
        e1 = {"id": "E1", "kind": "selection", "condition": None, "join": SUCCESS_OR_EXPLICIT_POLICY_SKIP,
              "conditional_parents": ["D2"], "required_parents": ["C_select"]}
        ge = evaluate_task_gate(e1, {"C_select": "SUCCEEDED", "D2": g2}, {})
        self.assertEqual(ge["action"], "READY")
        self.assertTrue(ge["ready"])

        # D2 FAILED -> E1 must NOT run (failure never masquerades as policy skip)
        ge_fail = evaluate_task_gate(e1, {"C_select": "SUCCEEDED", "D2": "FAILED"}, {})
        self.assertEqual(ge_fail["action"], "BLOCKED")
        self.assertFalse(ge_fail["ready"])

        # D2 still WAITING_EXTERNAL -> E1 waits
        ge_wait = evaluate_task_gate(e1, {"C_select": "SUCCEEDED", "D2": "WAITING_EXTERNAL"}, {})
        self.assertEqual(ge_wait["action"], "WAIT")

        # Upstream failure dominates node condition false (never hide failure with policy skip)
        g_hide = evaluate_task_gate(d1, {"C_select": "FAILED"}, {"arm": {"d_branch_enabled": False}})
        self.assertEqual(g_hide["action"], "BLOCKED")


class R41AndCrossVersionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r41 = loads(R41_PATH.read_text(encoding="utf-8"))

    def test_r41_fixture_compiles_preserving_joins_and_boundaries(self):
        t = template_from_r41(self.r41)
        self.assertEqual(t.status, "PLANNING_FIXTURE_ONLY")
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        self.assertEqual(len(c.dag["nodes"]), 12)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["C_select"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(by_id["C_select"]["conditional_parents"], ["C50"])
        self.assertEqual(by_id["C_select"]["required_parents"], sorted(["C25", "A1", "C0"]))
        self.assertEqual(by_id["E1"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(by_id["E1"]["conditional_parents"], ["D2"])
        self.assertEqual(by_id["E1"]["required_parents"], ["C_select"])
        # P1-03: + the comparison-only C0 control (required edge added by the mapping).
        self.assertEqual(c.dag["dependencies"]["C_select"], sorted(["C25", "A1", "C50", "C0"]))
        self.assertEqual(c.dag["dependencies"]["E1"], sorted(["C_select", "D2"]))
        self.assertFalse(c.dag["runnable"])
        self.assertFalse(c.dag["training_authorized"])
        self.assertFalse(c.dag["autostart"])

        # Four frozen capacity boundary cases from r41.json
        for case in self.r41["cases"]:
            m = case["min_per_direction"]
            facts = {
                "capacity": {"min_mobile_rows_per_direction": m},
                "quality": {"c25_no_significant_regression": True, "c25_safe": True},
                "arm": {"d_branch_enabled": False},
            }
            ran_arms = []
            states = {}
            # Simulate gate-only evaluation in topological levels (no training executed).
            for lvl in c.dag["levels"]:
                for nid in lvl:
                    node = by_id[nid]
                    up = {p: states[p] for p in c.dag["dependencies"][nid] if p in states}
                    dec = evaluate_task_gate(node, up, facts)
                    if dec["action"] == "READY":
                        states[nid] = "SUCCEEDED"
                        if nid in {"C0", "C25", "C50"}:
                            ran_arms.append(nid)
                    elif dec["action"] == "POLICY_SKIP":
                        states[nid] = dec
                    else:
                        states[nid] = {"status": "BLOCKED", "code": dec.get("code", dec["action"])}
            self.assertEqual(sorted(ran_arms), sorted(case["arms"]), f"capacity {m}")

    def test_r41_premature_selection_and_barrier_mutations_rejected(self):
        base = template_from_r41(self.r41).to_dict()
        # C_select join downgraded to all_success (would block or break barrier semantics)
        mut = copy.deepcopy(base)
        for n in mut["nodes"]:
            if n["id"] == "C_select":
                n["join"] = ALL_SUCCESS
        r = validate_template(mut)
        self.assertTrue(any(d["code"] in {"PREMATURE_SELECTION", "JOIN_MODE_MISMATCH"} for d in err_diags(r)))

        # C_select drops C50 dependency and candidate input -> premature selection before C50 resolved
        mut2 = copy.deepcopy(base)
        for n in mut2["nodes"]:
            if n["id"] == "C_select":
                n["depends_on"] = ["C25", "A1"]
                n["inputs"]["candidate"] = [{"ref": "C25.report", "conditional": False}]
        r2 = validate_template(mut2)
        self.assertIn("PREMATURE_SELECTION", codes(r2))

        # Dropping only depends_on while keeping the C50 candidate input still keeps C50 as a
        # conditional data dependency (cannot silently bypass C50 by editing depends_on alone).
        mut2_dep_only = copy.deepcopy(base)
        for n in mut2_dep_only["nodes"]:
            if n["id"] == "C_select":
                n["depends_on"] = ["C25", "A1"]
        c_dep_only = compile_template(mut2_dep_only)
        self.assertTrue(c_dep_only.valid, c_dep_only.diagnostics)
        self.assertIn("C50", c_dep_only.dag["dependencies"]["C_select"])
        by_id_dep = {n["id"]: n for n in c_dep_only.dag["nodes"]}
        # P1-03: C0 reaches C_select through the control binding too, so editing depends_on
        # alone can bypass neither C50 nor the C0 control (both remain data dependencies).
        self.assertEqual(by_id_dep["C_select"]["conditional_parents"], ["C0", "C50"])

        # E1 drops D2 dependency and binding -> premature winner confirmation without D2 barrier
        mut3 = copy.deepcopy(base)
        for n in mut3["nodes"]:
            if n["id"] == "E1":
                n["depends_on"] = ["C_select"]
                n["inputs"].pop("candidate", None)
        r3 = validate_template(mut3)
        self.assertIn("PREMATURE_SELECTION", codes(r3))

    def test_04A_04C_refs_and_cross_version_rejection(self):
        m1 = new_method_revision("default", "lora_sft", 1, parameters={"rank": 16})
        m2 = new_method_revision("default", "lora_sft", 2, parameters={"rank": 32})
        p1 = new_preset("default", "p_lora", "lora_sft", 1, parameters={"rank": 16},
                        method_revision=m1.revision, method_digest=m1.digest)
        em = new_eval_method("default", "eval_zh_my")
        sp = new_selection_policy("default", "sp_zh_my")
        pd = compile_protocol(em, sp, project_id="default")

        raw = base_template()
        raw["protocol"] = pd
        raw["eval_method"] = em
        raw["selection_policy"] = sp
        raw["nodes"][1]["method"] = m1
        raw["nodes"][1]["preset"] = p1
        t = TemplateRevision.from_dict(raw)
        c = compile_template(t, methods=[m1, m2], presets=[p1], eval_method=em,
                             selection_policy=sp, protocol=pd)
        self.assertTrue(c.valid, c.diagnostics)
        self.assertEqual(c.dag["protocol"]["protocol_digest"], pd.protocol_digest)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["arm_a"]["method_ref"]["revision"], 1)

        # Cross-version: node pins method revision 2 while catalog maps id to revision 1
        raw_mv = copy.deepcopy(raw)
        raw_mv["nodes"][1]["method"] = m2.ref
        r_mv = validate_template(raw_mv, methods={m1.method_id: m1}, presets={p1.preset_id: p1},
                                 eval_method=em, selection_policy=sp, protocol=pd)
        self.assertIn("CROSS_VERSION_REFERENCE", codes(r_mv))
        # Directly pin m2 ref while preset still pinned to m1 revision/digest
        raw_bad_preset = copy.deepcopy(raw)
        raw_bad_preset["nodes"][1]["method"] = m2.ref
        r_pv = validate_template(raw_bad_preset, methods=[m1, m2], presets=[p1])
        self.assertIn("CROSS_VERSION_REFERENCE", codes(r_pv))

        # Cross-version: method ref digest tampered
        raw_bad_digest = copy.deepcopy(raw)
        raw_bad_digest["nodes"][1]["method"] = {**m1.ref, "digest": "0" * 64}
        r_dg = validate_template(raw_bad_digest, methods=[m1])
        self.assertIn("CROSS_VERSION_REFERENCE", codes(r_dg))

        # Cross-project reference requires explicit import first
        raw_xp = copy.deepcopy(raw)
        raw_xp["nodes"][1]["method"] = {**m1.ref, "project_id": "other_project"}
        r_xp = validate_template(raw_xp, methods=[m1])
        self.assertIn("CROSS_PROJECT_REFERENCE", codes(r_xp))

        # Parent revision lineage checks
        parent_t = TemplateRevision.from_dict({**raw, "revision": 1})
        child = TemplateRevision.from_dict({**raw, "revision": 2, "parent": parent_t.ref})
        self.assertTrue(validate_template(child, parent_template=parent_t)["valid"])
        child_stale = TemplateRevision.from_dict({
            **raw, "revision": 2, "parent": {**parent_t.ref, "digest": "1" * 64},
        })
        r_st = validate_template(child_stale, parent_template=parent_t)
        self.assertIn("CROSS_VERSION_REFERENCE", codes(r_st))
        child_backward = TemplateRevision.from_dict({
            **raw, "revision": 1, "parent": parent_t.ref,
        })
        self.assertIn("CROSS_VERSION_REFERENCE", codes(validate_template(child_backward)))

        # Protocol digest mismatch against 04C compile_protocol output
        em_other = new_eval_method("default", em.method_id, revision=2)
        r_proto = validate_template(raw, eval_method=em_other, selection_policy=sp)
        self.assertTrue(any(c_ in codes(r_proto) for c_ in ("CROSS_VERSION_REFERENCE", "PROTOCOL_MISMATCH")))

    def test_parameter_refs_and_specs_validated(self):
        raw = base_template()
        raw["nodes"][0]["parameters"]["max_new_tokens"] = "param.missing_param"
        r = validate_template(raw)
        self.assertIn("INVALID_PARAMETER", codes(r))

        raw2 = base_template()
        raw2["parameters"]["rank"]["default"] = 500  # outside maximum 64
        self.assertIn("INVALID_PARAMETER", codes(validate_template(raw2)))

        raw3 = base_template()
        raw3["parameters"]["lr"] = {"type": "number", "default": float("nan")}
        r3 = validate_template(raw3)
        self.assertFalse(r3["valid"])


class EngineIntegrationTests(unittest.TestCase):
    def test_engine_helpers_and_recipe_run_graph_untouched(self):
        self.assertIs(resolve_template_join, resolve_join)
        # Existing recipe run_graph smoke still works (import check + topological helper).
        order, levels = topological_levels(["b", "a", "c"], {"a": [], "b": ["a"], "c": ["a"]})
        self.assertEqual(order[0], "a")
        self.assertEqual(levels[0], ["a"])
        from xmodel_ext.contracts import teacher_assisted_lora
        from xmodel_ext.workflow.engine import run_graph as rg
        self.assertIs(rg, run_graph)
        self.assertIsNotNone(teacher_assisted_lora())


class AdditionalContractTests(unittest.TestCase):
    def test_typed_builder_dataclasses_and_sanitized_method(self):
        s = InputSlot("student", {"type": "ModelRef", "role": "student"})
        n1 = TemplateNode(
            id="n1", kind="capability", capability="custom.producer",
            input_ports={"m": {"type": "ModelRef", "role": "student"}},
            output_ports={"r": {"type": "EvaluationReport"}},
            inputs={"m": "input.student"},
        )
        n2 = TemplateNode(
            id="n2", kind="capability", capability="custom.consumer",
            input_ports={"in": {"type": "EvaluationReport"}},
            output_ports={"out": {"type": "ComparisonReport"}},
        )
        e = TemplateEdge("n1.r", "n2.in")
        t = TemplateRevision(
            project_id="default", template_id="builder-t", revision=1, title="Builder template",
            slots=[s], nodes=[n1, n2], edges=[e],
        )
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["n2"]["inputs"]["in"], "n1.r")
        self.assertIn("n1", c.dag["dependencies"]["n2"])

        dirty = t.to_dict()
        dirty["nodes"][0]["api_key"] = "should-not-persist"
        dirty["nodes"][0]["password"] = "pw"
        rev2 = t.sanitized(revision=5)
        self.assertEqual(rev2.revision, 5)
        self.assertEqual(rev2.parent["digest"], t.digest)
        self.assertNotIn("password", json.dumps(rev2.to_dict()))
        self.assertTrue(validate_template(rev2)["valid"])

    def test_r41_dag_roundtrip_preserves_joins_and_order(self):
        r41 = loads(R41_PATH.read_text(encoding="utf-8"))
        c1 = compile_template(template_from_r41(r41))
        c2 = compile_template(dag_to_template(c1.dag))
        self.assertEqual(c1.dag["graph_digest"], c2.dag["graph_digest"])
        self.assertEqual(c1.dag["joins"], c2.dag["joins"])
        self.assertEqual(c1.dag["order"], c2.dag["order"])
        self.assertEqual(c1.dag["levels"], c2.dag["levels"])
        self.assertEqual(c1.dag["edges"], c2.dag["edges"])
        self.assertEqual(c1.dag["dependencies"], c2.dag["dependencies"])

    def test_scheduler_view_barriers_for_c50_delay_failure_and_skip(self):
        dag = compile_template(barrier_template()).dag
        base_states = {"A1": "SUCCEEDED", "C25": "SUCCEEDED"}

        # C50 delayed / running -> C_select NOT ready
        s1 = schedule_template_tasks(dag, {**base_states, "C50": "RUNNING"})
        self.assertNotIn("C_select", s1["ready"])
        self.assertEqual(s1["tasks"]["C_select"]["action"], "WAIT")

        # C50 waiting external -> still waiting, never policy skip
        s2 = schedule_template_tasks(dag, {**base_states, "C50": "WAITING_EXTERNAL"})
        self.assertNotIn("C_select", s2["ready"])
        self.assertEqual(s2["tasks"]["C_select"]["action"], "WAIT")

        # C50 explicit reasoned policy skip -> C_select READY
        s3 = schedule_template_tasks(dag, {**base_states, "C50": policy_skip_receipt("C50", "capacity_800")})
        self.assertIn("C_select", s3["ready"])

        # C50 failure -> C_select BLOCKED, never READY and never policy_skipped
        s4 = schedule_template_tasks(dag, {**base_states, "C50": "FAILED"})
        self.assertNotIn("C_select", s4["ready"])
        self.assertEqual(s4["tasks"]["C_select"]["action"], "BLOCKED")
        self.assertNotIn("C_select", s4["policy_skipped"])

        # Required parent C25 failed -> C_select BLOCKED even when C50 policy skipped
        s5 = schedule_template_tasks(dag, {"A1": "SUCCEEDED", "C25": "FAILED",
                                           "C50": policy_skip_receipt("C50", "below")})
        self.assertNotIn("C_select", s5["ready"])
        self.assertEqual(s5["tasks"]["C_select"]["action"], "BLOCKED")

    def test_expanded_cell_specific_cycle_localized(self):
        raw = matrix_template()
        raw["nodes"] = [
            {
                "id": "train", "kind": "capability", "capability": "custom.m",
                "matrix": {"i": [1, 2]}, "input_ports": {}, "output_ports": {},
                "inputs": {},
            },
            {
                "id": "gate", "kind": "capability", "capability": "custom.g",
                "input_ports": {}, "output_ports": {}, "depends_on": ["train[i=1]"],
            },
        ]
        raw["edges"] = [{"source": "gate", "target": "train[i=1]"}]
        r = validate_template(raw)
        cyc = [d for d in err_diags(r) if d["code"] == "DEPENDENCY_CYCLE"]
        self.assertTrue(cyc)
        id1 = matrix_node_id("train", {"i": 1})
        id2 = matrix_node_id("train", {"i": 2})
        joined_cycles = [c for d in cyc for c in d["cycle"]]
        self.assertIn(id1, joined_cycles)
        self.assertIn("gate", joined_cycles)
        self.assertNotIn(id2, joined_cycles)

    def test_validate_template_fuzz_malformed_nested_shapes(self):
        base = base_template()
        variants = []
        for bad_val in ({"x": 1}, [1, 2], -1.5, {"a": 1}):
            raw = copy.deepcopy(base)
            raw["nodes"][0]["condition"] = bad_val
            variants.append(raw)
        raw = base_template()
        raw["nodes"][0]["input_ports"] = {"model": {"type": "ModelRef", "role": ["student"]}}
        variants.append(raw)
        raw = base_template()
        raw["nodes"][0]["matrix"] = {"axis": [object()]}
        variants.append(raw)
        raw = base_template()
        raw["nodes"][0]["method"] = {"project_id": "default", "kind": "method"}
        variants.append(raw)
        raw = base_template()
        raw["nodes"][0]["retry"] = {"max_attempts": [3]}
        variants.append(raw)
        raw = base_template()
        raw["edges"] = [None, 123, {"source": 1, "target": []}]
        variants.append(raw)
        raw = base_template()
        raw["slots"] = [None, {"name": "bad", "port": 42}, {"name": "s", "port": {"type": "ModelRef", "role": {}}}]
        variants.append(raw)
        raw = base_template()
        raw["nodes"][0]["depends_on"] = [{"node": []}, ["nested"], {"conditional": "yes"}]
        variants.append(raw)

        for i, v in enumerate(variants):
            with self.subTest(i=i):
                r = validate_template(v)
                self.assertFalse(r["valid"])
                self.assertTrue(r["diagnostics"])
                for d in r["diagnostics"]:
                    self.assertIn("node", d)
                    self.assertIsInstance(d["field"], str)
                    self.assertIsInstance(d["code"], str)
                    self.assertIsInstance(d["reason"], str) and self.assertTrue(d["reason"])

    def test_condition_in_operator_and_limits(self):
        cond = validate_condition({"fact": "arm.id", "op": "in", "value": ["C0", "C25"]})
        self.assertTrue(evaluate_condition(cond, {"arm": {"id": "C25"}}))
        self.assertFalse(evaluate_condition(cond, {"arm": {"id": "C50"}}))

        deep = {"fact": "arm.id", "op": "eq", "value": "C0"}
        for _ in range(10):
            deep = {"not": deep}
        r = validate_template({**base_template(), "nodes": [
            dict(base_template()["nodes"][0], condition=deep)]})
        self.assertIn("CONDITION_INVALID", codes(r))

        bool_cmp = {"fact": "capacity.rows", "op": "gt", "value": True}
        r2 = validate_template({**base_template(), "nodes": [
            dict(base_template()["nodes"][0], condition=bool_cmp)]})
        self.assertIn("CONDITION_INVALID", codes(r2))

    def test_selection_human_review_cannot_be_policy_skipped(self):
        b = barrier_template()
        b["nodes"].append({
            "id": "reviewer", "kind": "human",
            "human": {"review_kind": "quality_review", "gate": False},
            "input_ports": {}, "output_ports": {"receipt": {"type": "ReviewReceipt"}},
        })
        b["nodes"][3]["depends_on"] = [
            "C25", "A1", {"node": "C50", "conditional": True},
            {"node": "reviewer", "conditional": True},
        ]
        r = validate_template(b)
        self.assertIn("PREMATURE_SELECTION", codes(r))

    def test_catalog_and_ref_shape_errors_and_total_matrix_limit(self):
        m1 = new_method_revision("default", "lora_sft", 1, parameters={"rank": 16})
        raw = base_template()
        raw["nodes"][0]["method"] = {**m1.ref, "id": "not_in_catalog"}
        r = validate_template(raw, methods=[m1])
        self.assertIn("UNRESOLVED_REFERENCE", codes(r))

        raw2 = base_template()
        raw2["nodes"][0]["method"] = {**m1.ref, "kind": "model"}
        self.assertIn("INVALID_REF", codes(validate_template(raw2)))

        # Global expanded-node cap across several bounded matrices
        big = matrix_template()
        big["nodes"] = []
        for idx in range(3):
            big["nodes"].append({
                "id": f"m{idx}", "kind": "capability", "capability": "custom.big",
                "matrix": {"a": list(range(16)), "b": list(range(16))},
                "input_ports": {}, "output_ports": {}, "inputs": {},
            })
        r3 = validate_template(big)
        self.assertIn("MATRIX_TOO_LARGE", codes(r3))


if __name__ == "__main__":
    unittest.main()
