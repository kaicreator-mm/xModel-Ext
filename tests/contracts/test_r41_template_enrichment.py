"""R41 builtin/template production parameter & provenance enrichment tests (pure CPU).

Never trains, never touches CUDA, never starts autostart or external queues.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from xmodel_ext.contracts import canonical
from xmodel_ext.contracts.builtin import builtin_r41_fixture, builtin_r41_template
from xmodel_ext.contracts.studio import EffectiveConfig
from xmodel_ext.contracts.template_graph import (
    TemplateRevision,
    compile_template,
    template_from_r41 as raw_template_from_r41,
)
from xmodel_ext.workflow import r41_preference


ROOT = Path(__file__).resolve().parents[2]


def _load_boundary_helper():
    path = ROOT / "tests" / "workflow" / "test_r6_r41_boundary_replay.py"
    spec = importlib.util.spec_from_file_location("_r41_boundary_helper", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestR41TemplateEnrichment(unittest.TestCase):
    def test_default_template_keeps_frozen_topology_but_uses_small_engineering_budget(self):
        fixture = builtin_r41_fixture()
        raw = raw_template_from_r41(fixture, project_id="p-r41")
        t = builtin_r41_template(project_id="p-r41")

        self.assertIsInstance(t, TemplateRevision)
        self.assertEqual(t.status, "PLANNING_FIXTURE_ONLY")
        self.assertEqual(t.slots, raw.slots, "frozen slot declarations must stay intact")
        self.assertEqual(t.conditions, raw.conditions)
        self.assertEqual(t.execution, raw.execution)
        self.assertEqual({n["id"] for n in t.nodes}, {n["id"] for n in raw.nodes})
        for rn in fixture["nodes"]:
            node = next(n for n in t.nodes if n["id"] == rn["id"])
            # P1-03: C_select additionally depends on the comparison-only C0 control.
            expected_deps = sorted(list(rn["depends_on"]) + (["C0"] if rn["id"] == "C_select" else []))
            self.assertEqual(
                sorted(d["node"] if isinstance(d, dict) else d for d in node["depends_on"]),
                expected_deps, rn["id"])
            self.assertEqual(node["join"], rn["join"], rn["id"])
            self.assertIs(node.get("auto_execute", False), False, rn["id"])

        by_id = {n["id"]: n for n in t.nodes}
        # Frozen C50/D2 conditional joins and core port bindings are untouched.
        self.assertEqual(by_id["C50"]["inputs"]["model"], "input.base")
        self.assertEqual(by_id["D1"]["inputs"]["fit"], "input.fit")
        self.assertEqual(by_id["D1"]["inputs"]["selection"], "C_select.decision")
        self.assertEqual(by_id["D2"]["inputs"]["data"], "D1.pairs")
        self.assertEqual(by_id["D2"]["inputs"]["model"], "input.base")
        self.assertEqual(by_id["C_select"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(by_id["E1"]["join"], "success_or_explicit_policy_skip")

        # Official path never defaults to the 800-step research budget.
        self.assertLessEqual(t.parameters["max_steps"]["default"], 8)
        self.assertGreater(t.parameters["max_steps"]["default"], 0)
        self.assertLess(t.parameters["warmup_steps"]["default"], t.parameters["max_steps"]["default"])
        self.assertEqual(t.metadata["budget_mode"], "engineering_preview")
        self.assertEqual(t.metadata["frozen_research_budget"]["steps"], 800)
        self.assertIs(t.metadata["auto_execute"], False)
        self.assertIs(t.metadata["training_admitted"], False)

        # J / settings / snapshots / adapter are explicit and machine-readable.
        self.assertEqual(t.metadata["base"], "J@3200")
        self.assertEqual(t.metadata["settings"], fixture["settings"])
        self.assertEqual(t.metadata["adapter"], fixture["settings"]["adapter"])
        self.assertEqual(t.metadata["non_training_parameters"]["snapshots"], fixture["settings"]["snapshots"])
        self.assertEqual(t.metadata["non_training_parameters"]["adapter"], fixture["settings"]["adapter"])
        self.assertEqual(t.parameters["adapter"]["default"], fixture["settings"]["adapter"])
        for cid in ("C0", "C25", "C50"):
            cm = by_id[cid]["metadata"]
            self.assertEqual(cm["adapter"], fixture["settings"]["adapter"])
            self.assertEqual(cm["snapshots"], fixture["settings"]["snapshots"])
            self.assertIn("parameter_refs", cm)

        # C nodes still only map capability-declared parameters (compile_template default registry).
        for cid in ("C0", "C25", "C50"):
            self.assertEqual(
                by_id[cid]["parameters"],
                {"rank": "param.rank", "learning_rate": "param.learning_rate", "max_steps": "param.max_steps"})
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        self.assertFalse(c.dag["runnable"])
        self.assertFalse(c.dag["training_authorized"])
        self.assertFalse(c.dag["autostart"])
        for n in c.dag["nodes"]:
            self.assertIs(n["auto_execute"], False)

        # D2 maps and consumes full preference hyperparameters through template refs.
        d2p = by_id["D2"]["parameters"]
        for key in ("learning_rate", "warmup_steps", "max_length", "lr_scheduler_type",
                    "max_grad_norm", "weight_decay", "rank", "alpha", "dropout", "seed",
                    "effective_batch_size", "preference_steps"):
            self.assertIn(key, d2p, key)
            self.assertIsInstance(d2p[key], str, key)
            self.assertTrue(d2p[key].startswith("param."), (key, d2p[key]))
        self.assertIn("device", d2p)

    def test_explicit_frozen_research_budget_preview_still_never_autostarts(self):
        fixture = builtin_r41_fixture()
        t = r41_preference.template_from_r41(
            fixture, project_id="p-r41-research", budget_mode="frozen_research_preview")
        self.assertEqual(t.parameters["max_steps"]["default"], 800)
        self.assertEqual(t.parameters["warmup_steps"]["default"], fixture["settings"]["warmup_steps"])
        self.assertEqual(t.metadata["budget_mode"], "frozen_research_preview")
        self.assertIs(t.metadata["research_budget_preview_only"], True)
        self.assertEqual(t.status, "PLANNING_FIXTURE_ONLY")
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        self.assertFalse(c.dag["autostart"])
        self.assertFalse(c.dag["training_authorized"])
        for n in c.dag["nodes"]:
            self.assertIs(n["auto_execute"], False)
        with self.assertRaises(Exception):
            r41_preference.template_from_r41(fixture, budget_mode="surprise_long_run")

    def test_compile_r41_effective_config_carries_consumed_and_non_training_settings(self):
        fixture = builtin_r41_fixture()
        eff = r41_preference.compile_r41_effective_config(
            fixture, device={"device_type": "cpu", "compute_capability": None},
            budget_mode="frozen_research_preview", project_id="p-r41")
        self.assertIsInstance(eff, EffectiveConfig)
        d = eff.to_dict()
        for key in ("rank", "alpha", "learning_rate", "max_steps", "warmup_steps",
                    "lr_scheduler_type", "max_grad_norm", "weight_decay", "dropout",
                    "seed", "max_length"):
            self.assertIn(key, d["parameters"], key)
        self.assertEqual(d["parameters"]["max_steps"], 800)
        self.assertEqual(d["parameters"]["learning_rate"], fixture["settings"]["peak_lr"])
        self.assertEqual(d["parameters"]["lr_scheduler_type"], fixture["settings"]["decay"])
        self.assertEqual(d["non_training_parameters"]["snapshots"], fixture["settings"]["snapshots"])
        self.assertEqual(d["non_training_parameters"]["adapter"], fixture["settings"]["adapter"])
        self.assertIs(d["runnable"], False)
        self.assertIs(d["training_authorized"], False)
        self.assertIs(d["consumption_verified"], False)
        rt = EffectiveConfig.from_dict(d)
        self.assertEqual(rt.identity, eff.identity)

        # Small engineering budget override never mutates frozen settings source.
        eff_small = r41_preference.compile_r41_effective_config(
            fixture["settings"], device="cpu", max_steps=4, warmup_steps=1)
        self.assertEqual(eff_small.parameters["max_steps"], 4)
        self.assertEqual(eff_small.parameters["warmup_steps"], 1)
        self.assertEqual(eff_small.non_training_parameters["snapshots"], fixture["settings"]["snapshots"])

    def test_enriched_builtin_template_passes_05c_preflight_without_parameter_mismatch(self):
        mod = _load_boundary_helper()
        inst = mod.R41PlanCompilerInstantiationTests(
            "test_05c_instantiation_replay_graph_declarations_and_stable_digests")
        inst.setUp()
        try:
            t = builtin_r41_template(project_id=mod.PID)
            inst.t = t
            # Explicit overrides as used by frozen callers still take precedence and match nodes.
            comp = inst.compile()
            self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
            self.assertEqual(comp.preflight.blockers, ())
            gnodes = {n["id"]: n for n in comp.plan.graph["nodes"]}
            self.assertEqual(len(gnodes), 12)
            self.assertEqual(comp.plan.parameters["max_steps"], 800)
            self.assertEqual(gnodes["D2"]["parameters"]["preference_steps"], 64)
            self.assertEqual(gnodes["D2"]["parameters"]["learning_rate"],
                             comp.plan.effective_config["parameters"]["learning_rate"])
            self.assertEqual(gnodes["D2"]["parameters"]["warmup_steps"],
                             comp.plan.effective_config["parameters"]["warmup_steps"])
            self.assertEqual(gnodes["D2"]["parameters"]["max_length"],
                             comp.plan.effective_config["parameters"]["max_length"])
            # Without explicit 800 override, official template defaults are small.
            comp_small = inst.compile(overrides={
                "seed": 0, "backend": "transformers_trl", "dtype": "float16",
            })
            self.assertEqual(comp_small.preflight.state, "READY", comp_small.preflight.issues)
            self.assertLessEqual(comp_small.plan.parameters["max_steps"], 8)
            self.assertIs(comp_small.plan.to_dict()["runnable"], False)
            self.assertIs(comp_small.plan.to_dict()["training_authorized"], False)
            canonical(comp_small.plan.to_dict())
        finally:
            inst.doCleanups()


if __name__ == "__main__":
    unittest.main()
