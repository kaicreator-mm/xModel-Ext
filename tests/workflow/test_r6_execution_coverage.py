"""R6 delta P1-02: execution-path coverage over the whole required subgraph.

Pure tests over the compiled R41 template and small synthetic graphs. One matching
handler never makes a plan executable: the mandatory path is walked node by node and
every missing handler, contract gap or unavailable resource is reported with a
resolution. Acceptance scenarios: all handlers exist, a single handler is missing, an
optional branch is not needed, environment mismatch, data not admitted, waiting for a
GPU and an offline worker.
"""
import unittest

from xmodel_ext.contracts.builtin import builtin_r41_template
from xmodel_ext.contracts.template_graph import compile_template
from xmodel_ext.workflow.coverage import (CPU_ENGINEERING, HANDLER_CATALOG, MISSING_IMPLEMENTATION, NATIVE_HF,
                                          READY, WAITING_RESOURCE, coverage, coverage_matrix,
                                          handler_names_for_mode, required_subgraph)

NATIVE = handler_names_for_mode(NATIVE_HF, {"native_hf.train", "r41.d1.mine_fit_errors",
                                            "r41.d2.preference_pair"})
CPU_POLICY = {"cpu_fixture": True}


def r41_graph():
    return compile_template(builtin_r41_template("p1")).dag


def node(nid, *, capability="engineering.cpu_scripted", deps=(), conditional=(), kind="capability",
         inputs=None, outputs=None, **extra):
    """Synthetic node whose ports match the catalog contract of ``capability`` unless given."""
    spec = next((s for s in HANDLER_CATALOG.values() if s.capability == capability and s.kind == "real"), None)
    ports = list(inputs if inputs is not None else (spec.inputs if spec else ()))
    outs = list(outputs if outputs is not None else (spec.outputs if spec else ()))
    n = {"id": nid, "kind": kind, "capability": capability,
         "input_ports": {p: {"type": "DatasetManifest", "required": False} for p in ports},
         "output_ports": {p: {"type": "EvaluationReport"} for p in outs}, "inputs": {}, "depends_on": list(deps)}
    if conditional:
        n["depends_on"] = list(deps) + [{"node": c, "conditional": True} for c in conditional]
    n.update(extra)
    return n


def cov(graph, **kw):
    kw.setdefault("execution_mode", NATIVE_HF)
    kw.setdefault("available_handlers", NATIVE)
    kw.setdefault("policy", CPU_POLICY)
    return coverage(graph, **kw)


def by_id(result):
    return {r["node_id"]: r for r in result["nodes"]}


class R41CoverageTests(unittest.TestCase):
    def test_all_handlers_exist_and_every_mandatory_node_is_ready(self):
        result = cov(r41_graph())
        self.assertEqual(result["status"], READY)
        self.assertIs(result["startable"], True)
        self.assertIs(result["plan_startable"], True)
        self.assertIs(result["training_authorized"], False)
        rows = by_id(result)
        expected = {"A1": "model.batch_equivalence", "A2": "evaluation.score_candidates", "B1": "data.admit_fit",
                    "C_smoke": "model.reload_smoke", "C0": "training.j_continue", "C25": "training.j_continue",
                    "C50": "training.j_continue", "C_select": "selection.winner", "D1": "r41.d1.mine_fit_errors",
                    "D2": "r41.d2.preference_pair", "E1": "selection.winner", "E2": "model.merge_quantize"}
        for nid, handler in expected.items():
            self.assertEqual(rows[nid]["handler"], handler, nid)
            self.assertEqual(rows[nid]["status"], READY, (nid, rows[nid]["reasons"]))
            self.assertEqual(rows[nid]["implementation"], "real", nid)
        self.assertEqual(result["required"], ["A1", "A2", "B1", "C0", "C25", "C_select", "C_smoke", "E1", "E2"])
        self.assertEqual(result["optional"], ["C50", "D1", "D2"], "conditional dose arm and D branch are optional")
        self.assertEqual(result["coverage_digest"], result["coverage_digest"])
        self.assertEqual(len(result["coverage_digest"]), 64)

    def test_missing_single_handler_blocks_the_whole_plan_and_names_the_node(self):
        result = cov(r41_graph(), available_handlers=NATIVE - {"selection.winner"})
        self.assertEqual(result["status"], MISSING_IMPLEMENTATION)
        self.assertIs(result["startable"], False)
        self.assertEqual([m["node_id"] for m in result["missing"]], ["C_select", "E1"])
        rows = by_id(result)
        self.assertEqual(rows["C_select"]["status"], MISSING_IMPLEMENTATION)
        self.assertEqual(rows["C_select"]["reasons"][0]["code"], "HANDLER_NOT_AVAILABLE")
        self.assertTrue(rows["C_select"]["reasons"][0]["resolution"])
        # One matching handler elsewhere never makes the plan executable.
        self.assertEqual(rows["A1"]["status"], READY)

    def test_cpu_engineering_mode_reports_every_real_capability_as_missing(self):
        result = cov(r41_graph(), execution_mode=CPU_ENGINEERING, available_handlers=handler_names_for_mode(CPU_ENGINEERING))
        self.assertEqual(result["status"], MISSING_IMPLEMENTATION)
        self.assertEqual(len(result["missing"]), 9, "all mandatory real nodes lack a handler in CPU engineering mode")
        self.assertEqual(by_id(result)["C0"]["reasons"][0]["code"], "HANDLER_NOT_AVAILABLE")

    def test_explicit_engineering_binding_is_labelled_placeholder_not_real(self):
        caps = {n["capability"] for n in r41_graph()["nodes"]}
        result = cov(r41_graph(), execution_mode=CPU_ENGINEERING,
                     available_handlers=handler_names_for_mode(CPU_ENGINEERING),
                     handler_bindings={c: "engineering.pass" for c in caps})
        self.assertEqual(result["status"], READY)
        self.assertEqual(len(result["placeholder_nodes"]), 12)
        self.assertTrue(all(r["implementation"] == "engineering_placeholder" for r in result["nodes"]))
        self.assertTrue(all(any(x["code"] == "PLACEHOLDER_HANDLER" for x in r["reasons"]) for r in result["nodes"]))

    def test_optional_branch_without_handler_does_not_block(self):
        graph = {"nodes": [node("core", capability="data.admit_fit"),
                           node("tail", capability="selection.winner", deps=["core"], conditional=["opt"]),
                           node("opt", capability="no.such_capability", deps=["core"])]}
        result = cov(graph)
        self.assertEqual(result["status"], READY, "optional branch handler gap is reported but not blocking")
        self.assertEqual(result["optional"], ["opt"])
        self.assertEqual(by_id(result)["opt"]["status"], MISSING_IMPLEMENTATION)
        self.assertEqual(result["missing"], [])

    def test_fact_gated_branch_counts_as_required_only_when_switched_on(self):
        graph = {"nodes": [node("core", capability="data.admit_fit"),
                           node("gate", capability="selection.winner", deps=["core"], conditional=["d"]),
                           node("d", capability="r41.d1.mine_fit_errors", deps=["core"], condition={"fact": "arm.on", "op": "eq", "value": True})]}
        off = cov(graph, available_handlers=NATIVE - {"r41.d1.mine_fit_errors"}, facts={"arm": {"on": False}})
        self.assertEqual(off["status"], READY)
        self.assertEqual(by_id(off)["d"]["status"], "POLICY_SKIP_EXPECTED")
        on = cov(graph, available_handlers=NATIVE - {"r41.d1.mine_fit_errors"}, facts={"arm": {"on": True}})
        self.assertEqual(on["status"], MISSING_IMPLEMENTATION)
        self.assertEqual([m["node_id"] for m in on["missing"]], ["d"])

    def test_binding_a_handler_whose_contract_does_not_match_is_missing_implementation(self):
        result = cov(r41_graph(), handler_bindings={"C_select": "training.j_continue"})
        row = by_id(result)["C_select"]
        self.assertEqual(row["status"], MISSING_IMPLEMENTATION)
        codes = [r["code"] for r in row["reasons"]]
        self.assertIn("IO_CONTRACT_INPUT_MISSING", codes)
        self.assertIn("IO_CONTRACT_OUTPUT_MISSING", codes)

    def test_environment_mismatch_is_waiting_resource(self):
        pf = {"state": "READY", "environment": {"state": "READY", "stale": False, "cuda_available": False}}
        result = cov(r41_graph(), policy={"approve_gpu": True}, preflight=pf)
        self.assertEqual(result["status"], WAITING_RESOURCE)
        waiting = {w["node_id"] for w in result["waiting"]}
        self.assertEqual(waiting, {"C0", "C25"}, "mandatory arms wait; the optional C50 arm is reported but not blocking")
        self.assertEqual(by_id(result)["C50"]["status"], WAITING_RESOURCE)
        self.assertTrue(all("ENVIRONMENT_MISMATCH" in w["reasons"] for w in result["waiting"]))

    def test_gpu_environment_ready_is_startable(self):
        pf = {"state": "READY", "environment": {"state": "READY", "stale": False, "cuda_available": True}}
        result = cov(r41_graph(), policy={"approve_gpu": True}, preflight=pf)
        self.assertEqual(result["status"], READY)

    def test_device_not_granted_is_waiting_resource(self):
        result = cov(r41_graph(), policy={"cpu_fixture": False, "approve_gpu": False})
        self.assertEqual(result["status"], WAITING_RESOURCE)
        self.assertIn("TRAINING_DEVICE_NOT_GRANTED", result["waiting"][0]["reasons"])

    def test_data_not_admitted_is_waiting_resource(self):
        g = r41_graph()
        n = next(x for x in g["nodes"] if x["id"] == "C0")
        fit_value = {"view_refs": [{"digest": "v" * 64, "direction": "zh-my"}]}
        n["input_bindings"] = {"fit": {"bound": True, "slot": "fit"}, "model": {"bound": True, "slot": "base"}}
        n["inputs"] = {"fit": fit_value, "model": {"model_id": "m", "content_digest": "a" * 64}}
        pf = {"state": "BLOCKED", "fit_admission": {"v" * 64: {"role": "FIT", "admitted": False,
                                                                 "reasons": ["FIT_CREDENTIAL_MISSING"]}}}
        result = cov(g, preflight=pf)
        self.assertEqual(by_id(result)["C0"]["status"], WAITING_RESOURCE)
        self.assertIn("FIT_NOT_ADMITTED", [r["code"] for r in by_id(result)["C0"]["reasons"]])
        self.assertIs(result["plan_creatable"], False)

    def test_worker_offline_is_waiting_resource_for_compute_nodes(self):
        result = cov(r41_graph(), worker={"state": "OFFLINE", "detail": "supervisor stopped"})
        self.assertEqual(result["status"], WAITING_RESOURCE)
        rows = by_id(result)
        self.assertEqual(rows["B1"]["status"], WAITING_RESOURCE)
        self.assertIn("WORKER_OFFLINE", [r["code"] for r in rows["B1"]["reasons"]])

    def test_external_and_human_nodes_wait_outside_but_do_not_block(self):
        graph = {"nodes": [node("core", capability="data.admit_fit"),
                           node("ext", deps=["core"], kind="external", capability=None)]}
        result = cov(graph)
        self.assertEqual(result["status"], READY)
        ext = by_id(result)["ext"]
        self.assertEqual(ext["status"], WAITING_RESOURCE)
        self.assertEqual(ext["reasons"][0]["code"], "EXTERNAL_HANDOFF")
        self.assertEqual(result["waiting"], [])

    def test_upstream_handler_must_produce_consumed_port(self):
        graph = {"nodes": [node("core", capability="data.admit_fit"),
                           node("sel", capability="selection.winner", deps=["core"],
                                input_refs={"reference": "core.report", "candidate": "core.report"})]}
        result = cov(graph)
        self.assertEqual(by_id(result)["sel"]["status"], MISSING_IMPLEMENTATION)
        self.assertIn("UPSTREAM_OUTPUT_UNAVAILABLE", [r["code"] for r in by_id(result)["sel"]["reasons"]])

    def test_undecidable_condition_is_informational_at_preview_but_blocks_dispatch(self):
        # The engine only WAITs on a missing fact (CONDITION_FACT_MISSING); coverage must not
        # call such a node "not needed" at dispatch time, or the run would park there.
        graph = {"nodes": [node("core", capability="data.admit_fit"),
                           node("gate", capability="selection.winner", deps=["core"], conditional=["d"]),
                           node("d", capability="r41.d1.mine_fit_errors", deps=["core"],
                                condition={"fact": "arm.on", "op": "eq", "value": True})]}
        preview = cov(graph)
        self.assertEqual(preview["status"], READY, "preview stays startable: facts are supplied at dispatch")
        row = by_id(preview)["d"]
        self.assertEqual(row["expected"], "UNDECIDED")
        self.assertEqual(row["optional"], True)
        self.assertIn("CONDITION_FACT_MISSING", [r["code"] for r in row["reasons"]])
        self.assertTrue(any(r["code"] == "CONDITION_FACT_MISSING" and "arm.on" in r["resolution"] for r in row["reasons"]))
        gate = coverage(graph, execution_mode=NATIVE_HF, available_handlers=NATIVE, policy=CPU_POLICY,
                        require_decidable_conditions=True)
        self.assertEqual(gate["status"], WAITING_RESOURCE)
        self.assertIs(gate["plan_startable"], False)
        self.assertEqual([w["node_id"] for w in gate["waiting"]], ["d"])
        self.assertEqual(by_id(gate)["d"]["status"], WAITING_RESOURCE)
        supplied = coverage(graph, execution_mode=NATIVE_HF, available_handlers=NATIVE, policy=CPU_POLICY,
                            facts={"arm": {"on": False}}, require_decidable_conditions=True)
        self.assertEqual(supplied["status"], READY, "once the fact is supplied the branch is decided (skipped)")

    def test_real_handler_spec_must_declare_outputs(self):
        from xmodel_ext.workflow.coverage import register_handler_spec, _spec
        with self.assertRaises(ValueError):
            register_handler_spec(_spec("custom.noout", "custom.noout", "cpu", inputs=("data",)))
        self.assertNotIn("custom.noout", HANDLER_CATALOG)

    def test_required_subgraph_split(self):
        g = r41_graph()
        mandatory, optional = required_subgraph(g["nodes"])
        self.assertIn("E2", mandatory)
        self.assertIn("C_select", mandatory)
        self.assertEqual(optional, ["C50", "D1", "D2"])

    def test_coverage_matrix_has_required_columns(self):
        result = coverage_matrix(r41_graph(), executed={"B1": {"status": "SUCCEEDED", "evidence": "run-x"}})
        self.assertEqual(result["schema"], "xmodel.r6.handler-coverage-matrix.v1")
        self.assertEqual(len(result["matrix"]), 12)
        columns = {"node_id", "required_capability", "handler", "backend", "dependencies", "inputs", "outputs",
                   "implementation_status", "verification_status"}
        for row in result["matrix"]:
            self.assertTrue(columns <= set(row), row)
            self.assertEqual(row["implementation_status"], "IMPLEMENTED")
        b1 = next(r for r in result["matrix"] if r["node_id"] == "B1")
        self.assertEqual(b1["verification_status"], "EXECUTED_REAL: run-x")
        a1 = next(r for r in result["matrix"] if r["node_id"] == "A1")
        self.assertEqual(a1["verification_status"], "IMPLEMENTED_NOT_EXECUTED")

    def test_server_can_extend_the_catalog_without_touching_the_walk(self):
        from xmodel_ext.workflow.coverage import register_handler_spec, _spec
        name = "custom.eval.step"
        try:
            register_handler_spec(_spec("custom.eval", name, "cpu", inputs=("data",), outputs=("report",)))
            graph = {"nodes": [node("c", capability="custom.eval")]}
            result = cov(graph, available_handlers=NATIVE | {name})
            self.assertEqual(by_id(result)["c"]["status"], READY)
            self.assertEqual(by_id(result)["c"]["handler"], name)
        finally:
            HANDLER_CATALOG.pop(name, None)
            from xmodel_ext.workflow import coverage as module
            module.DEFAULT_HANDLERS.pop("custom.eval", None)


if __name__ == "__main__":
    unittest.main()
