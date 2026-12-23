"""R4.5 T01 template and algorithm configuration contract tests (CPU, no execution)."""
import json
from pathlib import Path
import unittest

from xmodel_ext.contracts import (
    DatasetManifest,
    EvaluationProtocol,
    ModelRef,
    RecipeDefinition,
    SelectionReceipt,
    loads,
    teacher_assisted_lora,
)
from xmodel_ext.contracts import method_pool, recipe as recipe_mod, studio

ROOT = Path(__file__).resolve().parents[2]
NS = "engineering_fixture"
TID = "teacher-assisted-lora"


def plan_inputs():
    h, t = "a" * 64, "b" * 64
    return {
        "teacher": ModelRef("t", t, h, "teacher"),
        "student": ModelRef("s", h, h, "student"),
        "fit": DatasetManifest(h, "FIT", "FIT_SOURCE_MANIFEST", NS),
        "dev": DatasetManifest(h, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", NS),
        "evaluation_protocol": EvaluationProtocol(h, "DEV_SELECTION"),
        "selection": SelectionReceipt(NS, t, h, h, h, h),
    }


def plan_adapters(recipe):
    return {s["capability"]: "1" for s in loads(recipe.canonical_json)["stages"]}


class R45TemplateContracts(unittest.TestCase):
    def test_repeated_resolve_deterministic_and_pure(self):
        d1 = studio.describe_template(TID)
        d2 = studio.describe_template(TID)
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1["description_digest"]), 64)
        overrides = {"rank": 16, "max_steps": 20}
        snapshot_input = json.loads(json.dumps(overrides))
        r1 = studio.resolve_template(TID, overrides)
        r2 = studio.resolve_template(TID, {"max_steps": 20, "rank": 16})
        self.assertEqual(overrides, snapshot_input)
        self.assertEqual(r1.parameters, r2.parameters)
        self.assertEqual(r1.diff, r2.diff)
        self.assertEqual(r1.snapshot, r2.snapshot)
        self.assertEqual(r1["parameters"], r1.parameters)
        self.assertEqual(len(r1.snapshot["snapshot_digest"]), 64)
        bound = studio.resolve_template(TID, {"rank": 16},
                                        model_ref={"model_id": "student-local", "digest": "a" * 64},
                                        data_refs={"fit": {"version_id": "v1"}})
        self.assertEqual(bound.snapshot["resource_bindings"]["model_ref"]["model_id"], "student-local")
        self.assertEqual(bound.snapshot["resource_bindings"]["data_refs"]["fit"]["version_id"], "v1")
        bound.parameters["rank"] = 32
        self.assertEqual(bound.snapshot["parameters"]["rank"], 16)

        original = teacher_assisted_lora()
        raw = json.loads(original.canonical_json)
        self.assertEqual(raw["schema_version"], 1)
        self.assertEqual(raw["parameters"]["rank"]["default"], 8)
        self.assertNotIn("default", raw["parameters"]["max_steps"])
        self.assertEqual(original.canonical_json, r1.snapshot["base_recipe_json"])

    def test_native_editable_specs_and_read_only_unwired_sources(self):
        d = studio.describe_template(TID)
        self.assertEqual(d["schema_version"], 1)
        self.assertEqual(d["version"], "1.1.0")
        self.assertEqual(d["training_objective"], "sft")
        self.assertEqual(d["adaptation_method"], "lora")
        self.assertEqual(d["editable_parameters"], ["rank", "learning_rate", "max_steps"])
        specs = d["native_editable_specs"]
        self.assertEqual(set(specs), {"rank", "learning_rate", "max_steps"})
        self.assertEqual(set(d["parameter_schema"]), set(specs))

        rank = specs["rank"]
        self.assertEqual(rank["default"], 8)
        self.assertEqual((rank["range"]["minimum"], rank["range"]["maximum"]), (1, 64))
        self.assertEqual((rank["minimum"], rank["maximum"]), (1, 64))
        self.assertTrue(rank["editable"] and not rank["read_only"] and rank["native_wired"])
        self.assertTrue(rank["source"])

        lr = specs["learning_rate"]
        self.assertEqual(lr["default"], 0.0001)
        self.assertEqual(lr["range"]["exclusiveMinimum"], 0)
        self.assertEqual(lr["range"]["maximum"], 1.0)

        steps = specs["max_steps"]
        self.assertEqual(steps["default"], 100)
        self.assertEqual(steps["recipe_default"], None)
        self.assertIn("method_pool", steps["default_source"])
        self.assertEqual(steps["range"]["minimum"], 1)

        self.assertTrue(d["read_only_parameters"]["max_new_tokens"]["read_only"])
        self.assertTrue(d["read_only_parameters"]["max_new_tokens"]["native_wired"])
        unwired = d["unwired_parameters"]
        for key in ("alpha", "target_modules", "dtype"):
            self.assertIn(key, unwired)
        for item in unwired.values():
            self.assertTrue(item["read_only"])
            self.assertFalse(item["editable"])
            self.assertFalse(item["recipe_wired"])
            self.assertTrue(item["source"])
            self.assertTrue(item["reason"])
        self.assertIn("q_proj", unwired["target_modules"]["default"])

        candidates = d["stage_candidates"]
        self.assertTrue(candidates["distillation"])
        self.assertTrue(candidates["quantization"])
        for family in ("distillation", "quantization"):
            for item in candidates[family]:
                self.assertEqual(item["family"], family)
                self.assertFalse(item["runnable"])
        full_sft = next(x for x in candidates["fine_tuning"] if x["method_id"] == "full_sft")
        self.assertEqual(full_sft["adaptation_method"], "full")
        self.assertEqual(full_sft["training_objective"], "sft")
        self.assertNotIn("rank", full_sft["parameter_schema"])

    def test_rank_edit_diff_and_no_silent_drop(self):
        res = studio.resolve_template(TID, {"rank": 16})
        self.assertEqual(res.parameters["rank"], 16)
        self.assertEqual(res.parameters["max_steps"], 100)
        self.assertEqual(res.parameters["max_new_tokens"], 4)
        self.assertEqual(set(res.parameters), set(recipe_mod.loads(res.recipe.canonical_json)["parameters"]))
        self.assertEqual(res.diff["by_field"]["rank"], {"before": 8, "after": 16})
        self.assertEqual(res.diff["removed"], {})
        self.assertTrue(res.diff["complete"])
        self.assertIn("learning_rate", res.diff["preserved"])
        self.assertEqual(res.recipe.resolve_parameters(res.parameters), res.parameters)
        alpha = res.snapshot["unwired_parameters"]["alpha"]
        self.assertEqual(alpha["value"], 32)
        self.assertTrue(alpha["read_only"])

    def test_unknown_field_structured_error_and_disabled_run_result(self):
        with self.assertRaises(ValueError) as ctx:
            studio.resolve_template(TID, {"not_a_param": 1})
        err = ctx.exception
        self.assertIsInstance(err, recipe_mod.FieldError)
        self.assertEqual(err.field, "not_a_param")
        self.assertIsInstance(err.reason, str)
        self.assertTrue(err.reason)
        self.assertFalse(err.runnable)
        self.assertIn("range", err.to_dict())

        report = studio.validate_template(TID, {"not_a_param": 1, "rank": 99})
        self.assertFalse(report["config_valid"])
        self.assertFalse(report["runnable"])
        errors = {e["field"]: e for e in report["field_errors"]}
        self.assertEqual(set(errors), {"not_a_param", "rank"})
        self.assertEqual(errors["rank"]["range"]["minimum"], 1)
        self.assertEqual(errors["rank"]["range"]["maximum"], 64)
        self.assertIn("reason", errors["rank"])

    def test_out_of_range_field_metadata(self):
        cases = [
            ("rank", 0, "minimum", 1),
            ("rank", 65, "maximum", 64),
            ("rank", True, "minimum", 1),
            ("learning_rate", 0, "exclusiveMinimum", 0),
            ("learning_rate", -0.001, "exclusiveMinimum", 0),
            ("max_steps", 0, "minimum", 1),
        ]
        for field, bad, bound, expected in cases:
            with self.subTest(field=field, bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    studio.resolve_template(TID, {field: bad})
                err = ctx.exception
                self.assertIsInstance(err, recipe_mod.FieldError)
                self.assertEqual(err.field, field)
                self.assertTrue(err.reason)
                self.assertIsInstance(err.range, dict)
                self.assertEqual(err.range.get(bound), expected)
                self.assertIn(field, str(err))

        builtin = teacher_assisted_lora()
        with self.assertRaises(ValueError) as ctx:
            builtin.resolve_parameters({"rank": 65, "max_steps": 4, "max_new_tokens": 8})
        self.assertEqual(ctx.exception.field, "rank")
        self.assertEqual(ctx.exception.range["maximum"], 64)

    def test_read_only_override_rejected_not_dropped(self):
        for field in ("alpha", "max_new_tokens", "target_modules"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as ctx:
                    studio.resolve_template(TID, {field: 8})
                self.assertIsInstance(ctx.exception, recipe_mod.FieldError)
                self.assertEqual(ctx.exception.field, field)
                self.assertEqual(ctx.exception.code, "READ_ONLY_PARAMETER")

    def test_clone_preservation_and_base_overrides(self):
        original = teacher_assisted_lora()
        original_json = original.canonical_json
        clone = original.clone("1.2.0", {"rank": 16})
        self.assertEqual(original.canonical_json, original_json)
        self.assertEqual(original.identity, teacher_assisted_lora().identity)
        raw = json.loads(clone.canonical_json)
        self.assertEqual(raw["schema_version"], 1)
        self.assertEqual(raw["revision"], "1.2.0")
        self.assertEqual(raw["stages"], json.loads(original_json)["stages"])
        self.assertEqual(raw["parameters"]["learning_rate"], json.loads(original_json)["parameters"]["learning_rate"])
        self.assertEqual(clone.resolve_parameters({"max_steps": 4, "max_new_tokens": 16})["rank"], 16)
        with self.assertRaises(ValueError) as ctx:
            original.clone("1.2.2", {"missing_field": 3})
        self.assertEqual(getattr(ctx.exception, "field", None), "missing_field")

        cd = original.clone_with_diff("1.2.1", {"rank": 16})
        self.assertEqual(cd["diff"]["removed"], {})
        self.assertEqual(cd["diff"]["by_field"]["rank"], {"before": 8, "after": 16})
        self.assertEqual(json.loads(cd["recipe"].canonical_json)["revision"], "1.2.1")

        ct = studio.clone_template(TID, "1.2.0", {"rank": 16, "max_steps": 30}, change_note="rank preset")
        self.assertEqual(json.loads(ct.recipe.canonical_json)["revision"], "1.2.0")
        self.assertEqual(ct.recipe.resolve_parameters({}), ct.parameters)
        self.assertEqual(ct.parameters["rank"], 16)
        self.assertEqual(ct.parameters["max_steps"], 30)
        self.assertEqual(ct.parameters["learning_rate"], 0.0001)
        self.assertEqual(ct.snapshot["version"], "1.2.0")
        self.assertEqual(ct.snapshot["parent_version"], "1.1.0")
        self.assertEqual(ct.snapshot["base_recipe_revision"], "1.1.0")
        self.assertEqual(ct.snapshot["base_recipe_digest"], original.identity)
        self.assertEqual(ct.snapshot["change_note"], "rank preset")
        self.assertEqual(studio.resolve_template(TID).parameters["rank"], 8)

        chained = studio.resolve_template(TID, {"max_steps": 40}, base_overrides={"rank": 16, "max_steps": 20})
        self.assertEqual(chained.parameters["rank"], 16)
        self.assertEqual(chained.parameters["max_steps"], 40)
        self.assertEqual(chained.diff["by_field"]["max_steps"], {"before": 20, "after": 40})
        self.assertIn("rank", chained.diff["preserved"])

    def test_old_recipe_load_and_schema_v1_regression(self):
        asset = ROOT / "docs" / "architecture" / "0.1.0" / "teacher-assisted-lora-r4.1.recipe.json"
        old = RecipeDefinition.from_json(asset.read_text(encoding="utf-8"))
        self.assertEqual(old.identity, teacher_assisted_lora().identity)
        self.assertEqual(json.loads(old.canonical_json)["revision"], "1.1.0")
        self.assertEqual(old.resolve_parameters({"max_steps": 4, "max_new_tokens": 8})["rank"], 8)

        legacy = RecipeDefinition.from_json(old.clone("1.0.0", {}).canonical_json)
        self.assertEqual(json.loads(legacy.canonical_json)["revision"], "1.0.0")
        self.assertEqual(RecipeDefinition.from_json(legacy.canonical_json).canonical_json, legacy.canonical_json)
        d = studio.describe_template(recipe=legacy)
        self.assertEqual(d["version"], "1.0.0")
        self.assertIn("rank", d["native_editable_specs"])

        diffed = legacy.resolve_with_diff({"rank": 12}, base_overrides={"max_steps": 10, "max_new_tokens": 8})
        self.assertEqual(diffed["diff"]["by_field"]["rank"], {"before": 8, "after": 12})
        self.assertEqual(diffed["parameters"]["max_steps"], 10)
        self.assertEqual(legacy.resolve_parameters(diffed["parameters"]), diffed["parameters"])

    def test_build_plan_consumes_template_parameters(self):
        inputs = plan_inputs()
        base = teacher_assisted_lora()
        adapters = plan_adapters(base)
        res = studio.resolve_template(TID, {"rank": 16, "learning_rate": 0.0002, "max_steps": 5})
        plan = res.build_plan("p", NS, inputs, adapters)
        direct = res.recipe.build_plan("p", NS, inputs, adapters, res.parameters)
        self.assertEqual(plan.identity, direct.identity)
        self.assertEqual(plan.recipe_digest, res.recipe.identity)
        self.assertEqual(loads(plan.parameters_json), res.parameters)
        self.assertEqual(loads(plan.parameters_json)["rank"], 16)

        ct = studio.clone_template(TID, "1.2.0", {"rank": 24})
        plan2 = ct.build_plan("p", NS, inputs, adapters)
        self.assertEqual(plan2.recipe_digest, ct.recipe.identity)
        self.assertNotEqual(plan2.recipe_digest, plan.recipe_digest)
        self.assertEqual(loads(plan2.parameters_json)["rank"], 24)

        with self.assertRaises(ValueError) as ctx:
            res.recipe.build_plan("p", NS, inputs, adapters, {**res.parameters, "rank": 0})
        self.assertEqual(getattr(ctx.exception, "field", None), "rank")

    def test_method_pool_reuse_and_structured_errors(self):
        resolved = method_pool.resolve_parameters("lora_sft", {"rank": 16})
        self.assertEqual(resolved["rank"], 16)
        self.assertIn("learning_rate", resolved)
        for params, field in (({"unknown": 1}, "unknown"), ({"rank": 65}, "rank"), ({"rank": True}, "rank")):
            with self.subTest(params=params):
                with self.assertRaises(ValueError) as ctx:
                    method_pool.resolve_parameters("lora_sft", params)
                self.assertIsInstance(ctx.exception, recipe_mod.FieldError)
                self.assertEqual(ctx.exception.field, field)
        with self.assertRaises(ValueError):
            method_pool.resolve_parameters("unknown_method", {})

        native_ranges = method_pool.native_training_ranges()
        self.assertEqual(native_ranges["rank"]["maximum"], 64)
        self.assertEqual(native_ranges["learning_rate"]["maximum"], 1.0)
        unwired = method_pool.lora_unwired_parameters()
        unwired["alpha"]["reason"] = "mutated"
        self.assertNotEqual(method_pool.lora_unwired_parameters()["alpha"]["reason"], "mutated")

    def test_catalog_version_pinning_and_missing_required_fields(self):
        catalog = studio.template_catalog()
        self.assertEqual(catalog, studio.template_catalog())
        self.assertEqual(len(catalog["catalog_digest"]), 64)
        self.assertFalse(catalog["runnable"])
        self.assertTrue(studio.list_templates())
        self.assertEqual(studio.describe_template("lora_sft")["template_id"], TID)
        self.assertEqual(studio.resolve_template(TID, version="1.1.0").snapshot["version"], "1.1.0")
        with self.assertRaises(ValueError) as ctx:
            studio.resolve_template(TID, version="9.9.9")
        self.assertEqual(ctx.exception.field, "version")

        builtin = teacher_assisted_lora()
        with self.assertRaises(ValueError) as ctx:
            builtin.resolve_parameters({"rank": 16})
        missing = {e["field"] for e in ctx.exception.field_errors}
        self.assertIn("max_steps", missing)
        self.assertIn("max_new_tokens", missing)

    def test_base_overrides_restricted_to_editable_allowlist(self):
        allowed = ["rank", "learning_rate", "max_steps"]
        for field, value, code in (
            ("max_new_tokens", 8, "READ_ONLY_PARAMETER"),
            ("alpha", 32, "READ_ONLY_PARAMETER"),
            ("target_modules", ["q_proj"], "READ_ONLY_PARAMETER"),
            ("not_a_param", 1, "UNKNOWN_PARAMETER"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as ctx:
                    studio.resolve_template(TID, {"rank": 16}, base_overrides={field: value})
                err = ctx.exception
                self.assertIsInstance(err, recipe_mod.FieldError)
                self.assertEqual(err.field, field)
                self.assertEqual(err.code, code)
                self.assertFalse(err.runnable)
                self.assertEqual(err.allowed, allowed)
                if field == "max_new_tokens":
                    self.assertEqual(err.range["minimum"], 1)
                with self.assertRaises(ValueError):
                    studio.clone_template(TID, "1.2.0", {"rank": 16}, base_overrides={field: value})

        report = studio.validate_template(TID, {}, base_overrides={"max_new_tokens": 8})
        self.assertFalse(report["config_valid"])
        self.assertFalse(report["runnable"])
        self.assertEqual(report["field_errors"][0]["field"], "max_new_tokens")
        self.assertEqual(report["field_errors"][0]["range"]["minimum"], 1)

        # Editable base overrides must also obey template native ranges (not just Recipe bounds).
        with self.assertRaises(ValueError) as ctx:
            studio.resolve_template(TID, {}, base_overrides={"learning_rate": 5.0})
        self.assertEqual(ctx.exception.field, "learning_rate")
        self.assertEqual(ctx.exception.range["maximum"], 1.0)

        # Editable base overrides still compose, while required non-editable defaults
        # are supplied internally via RecipeDefinition.resolve_parameters.
        res = studio.resolve_template(TID, {"max_steps": 30}, base_overrides={"rank": 16, "max_steps": 20})
        self.assertEqual(res.parameters["rank"], 16)
        self.assertEqual(res.parameters["max_steps"], 30)
        self.assertEqual(res.parameters["max_new_tokens"], 4)
        direct = res.recipe.resolve_parameters({"rank": 16, "max_steps": 30, "max_new_tokens": 8})
        self.assertEqual(direct["max_new_tokens"], 8)


if __name__ == "__main__":
    unittest.main()
