"""R6 04A MethodRevision + Preset -> config schema contracts (CPU, offline, non-executing)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts import method_pool
from xmodel_ext.contracts.builtin import teacher_assisted_lora
from xmodel_ext.contracts.legacy import canonical
from xmodel_ext.contracts.methods import (
    DIMENSIONS,
    DIMENSION_LABELS,
    SUPPORT_LEVELS,
    MethodRevision,
    builtin_presets,
    draft_method_from_source,
    form_contract,
    import_method_revision,
    import_preset,
    method_revision_from_draft,
    method_schema,
    new_method_revision,
    new_preset,
    persist_chat_draft,
    preset_from_draft,
    validate_method_config,
)
from xmodel_ext.workflow.extension_sdk import ChatStore


PID = "a" * 32
OTHER = "b" * 32


class MethodRevisionAndPresetTests(unittest.TestCase):
    def test_revision_immutable_digest_ref_and_roundtrip(self):
        dims = {"update": {"rank": 16}}
        srcs = [{"kind": "name", "locator": "LoRA SFT", "title": "manual input"}]
        mr = new_method_revision(PID, "lora_sft", 2, dimensions=dims, sources=srcs, title="LoRA")
        original_digest = mr.digest
        dims["update"]["rank"] = 64
        srcs[0]["locator"] = "mutated"
        self.assertEqual(mr.dimensions["update"]["rank"], 16)
        self.assertEqual(mr.sources[0]["locator"], "LoRA SFT")
        self.assertEqual(mr.digest, original_digest)
        self.assertEqual(mr.ref["kind"], "method")
        self.assertEqual(mr.ref["project_id"], PID)
        self.assertEqual(mr.ref["id"], "lora_sft")
        self.assertEqual(mr.ref["revision"], 2)
        self.assertEqual(mr.ref["digest"], mr.digest)

        d = mr.to_dict()
        self.assertEqual(d["support_level"], mr.support_level)
        self.assertFalse(d["runnable"])
        self.assertFalse(d["training_authorized"])
        again = MethodRevision.from_dict(json.loads(json.dumps(d)))
        self.assertEqual(again, mr)
        self.assertEqual(again.digest, mr.digest)

        tampered = d | {"title": "tampered"}
        with self.assertRaises(ValueError):
            MethodRevision.from_dict(tampered)
        forged = mr.to_dict()
        forged["support_level"] = "NATIVE_RECIPE_MAPPED"
        forged["runnable"] = True
        with self.assertRaises(ValueError):
            MethodRevision.from_dict(forged)
        forged2 = mr.to_dict()
        forged2["support_level"] = "NATIVE_ADAPTER_UNMAPPED"
        with self.assertRaises(ValueError):
            MethodRevision.from_dict(forged2)

    def test_invalid_revision_identity_and_nonfinite_rejected(self):
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                new_method_revision(PID, "lora_sft", bad)
        for bad_id in ("", "9bad", "bad space", "x" * 65):
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                new_method_revision(PID, bad_id)
        with self.assertRaises(ValueError):
            new_method_revision(PID, "lora_sft", dimensions={"unknown_dim": {"rank": 8}})
        with self.assertRaises(ValueError):
            new_preset(PID, "p1", "lora_sft", parameters={"learning_rate": float("nan")})
        with self.assertRaises(ValueError):
            new_preset(PID, "p1", "lora_sft", parameters={"learning_rate": float("inf")})
        with self.assertRaises(ValueError):
            new_method_revision("p1", "lora_sft", sources=[{"kind": "paper", "locator": "x"}] * 33)

    def test_preset_schema_ranges_precedence_diff_and_immutability(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        preset = new_preset(PID, "preset-a", "lora_sft", parameters={"rank": 16, "learning_rate": 1e-4},
                            method_revision=mr.revision, method_digest=mr.digest)
        overrides = {"rank": 32, "seed": 0}
        snap = copy.deepcopy(overrides)
        preset_snap = copy.deepcopy(preset.parameters)
        schema = method_schema(mr, preset, overrides=overrides, project_id=PID)
        self.assertEqual(overrides, snap)
        self.assertEqual(preset.parameters, preset_snap)

        self.assertEqual(schema["scope"], "METHOD_CONFIG_SCHEMA")
        self.assertEqual([d["key"] for d in schema["dimensions"]], list(DIMENSIONS))
        self.assertEqual([d["label"] for d in schema["dimensions"]],
                         ["目标", "更新", "加载", "优化", "调度", "采样", "压缩", "后端"])
        spec_map = {f["name"]: f for d in schema["dimensions"] for f in d["fields"]}
        for d in schema["dimensions"]:
            self.assertEqual(d["label"], DIMENSION_LABELS[d["key"]])
            self.assertTrue(d["fields"])
            for f in d["fields"]:
                self.assertEqual(f["dimension"], d["key"])
                self.assertEqual(spec_map[f["name"]]["dimension"], d["key"])

        params = schema["parameters"]
        self.assertEqual(params["rank"], 32)
        self.assertEqual(params["learning_rate"], 1e-4)
        self.assertEqual(params["seed"], 0)  # seed=0 must never fall back to default 42
        self.assertEqual(params["alpha"], 64)  # derived 2 * rank
        self.assertEqual(schema["parameter_schema"]["rank"]["default"], 8)
        self.assertEqual(schema["parameter_schema"]["rank"]["value"], 32)
        self.assertEqual(schema["parameter_schema"]["rank"]["range"]["minimum"], 1)
        self.assertEqual(schema["parameter_schema"]["rank"]["maximum"], 64)
        self.assertEqual(schema["parameter_schema"]["rank"]["minimum"], 1)
        self.assertEqual(schema["parameter_schema"]["rank"]["widget"], "InputNumber")
        self.assertIn("rank", schema["editable_parameters"])
        self.assertNotIn("alpha", schema["parameter_schema"])
        self.assertIn("alpha", schema["read_only_parameters"])
        self.assertFalse(schema["read_only_parameters"]["alpha"]["editable"])
        self.assertIn("dtype", schema["unwired_parameters"])

        self.assertEqual(schema["parameter_sources"]["seed"], "override")
        self.assertIn("preset-a", schema["parameter_sources"]["learning_rate"])
        diff_fields = {c["field"]: c for c in schema["diff"]["changes"]}
        self.assertEqual(diff_fields["rank"]["after"], 32)
        self.assertEqual(schema["parameter_sources"]["rank"], "override")
        self.assertEqual(schema["base_overrides"]["rank"], 16)
        self.assertEqual(schema["value_sources"]["rank"], "override")
        self.assertEqual(schema["value_sources"]["learning_rate"], "preset")
        self.assertTrue(schema["config_valid"])
        self.assertEqual(schema["state"], "SCHEMA_VALID_NOT_EXECUTABLE")
        self.assertFalse(schema["runnable"])
        self.assertFalse(schema["training_authorized"])
        self.assertFalse(schema["execution_started"])
        self.assertTrue(schema["run_block_reason"])
        self.assertEqual(schema["schema_digest"], method_schema(mr, preset, overrides={"seed": 0, "rank": 32})["schema_digest"])
        self.assertEqual(schema, method_schema(mr.to_dict(), preset.to_dict(), overrides={"seed": 0, "rank": 32}))
        json.dumps(schema, ensure_ascii=False, allow_nan=False)

    def test_preset_binding_and_project_boundaries(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        other_method = new_method_revision(PID, "full_sft", 1)
        with self.assertRaises(ValueError):
            method_schema(mr, new_preset(PID, "p", "full_sft"))
        with self.assertRaises(ValueError) as ctx:
            method_schema(mr, new_preset(PID, "p", "lora_sft", method_digest="0" * 64))
        self.assertEqual(getattr(ctx.exception, "code", None), "PRESET_METHOD_DIGEST_MISMATCH")
        with self.assertRaises(ValueError) as ctx:
            method_schema(mr, new_preset(PID, "p", "lora_sft", method_revision=mr.revision + 1))
        self.assertEqual(getattr(ctx.exception, "code", None), "PRESET_METHOD_REVISION_MISMATCH")

        foreign_preset = new_preset(OTHER, "p", "lora_sft")
        with self.assertRaises(ValueError):
            method_schema(mr, foreign_preset)
        with self.assertRaises(ValueError):
            method_schema(mr, project_id=OTHER)

        imported_mr = import_method_revision(OTHER, mr)
        imported_preset = import_preset(OTHER, new_preset(PID, "p", "lora_sft", parameters={"rank": 24}, method_digest=mr.digest),
                                        method=imported_mr)
        self.assertEqual(imported_mr.project_id, OTHER)
        self.assertEqual(imported_mr.imported_from["project_id"], PID)
        self.assertEqual(imported_preset.imported_from["project_id"], PID)
        cross_schema = method_schema(imported_mr, imported_preset, project_id=OTHER)
        self.assertEqual(cross_schema["parameters"]["rank"], 24)
        self.assertTrue(cross_schema["config_valid"])
        self.assertEqual(mr.project_id, PID)

        # Preset -> plain ad-hoc overrides dict also works without mutating preset.
        adhoc = method_schema(mr, {"rank": 12})
        self.assertEqual(adhoc["parameters"]["rank"], 12)
        report = validate_method_config(mr, {"rank": 0})
        self.assertFalse(report["config_valid"])
        self.assertFalse(report["runnable"])


class ParameterRangeAndConflictTests(unittest.TestCase):
    def test_field_level_errors_preserve_rejected_values(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        preset = new_preset(PID, "bad", "lora_sft",
                            parameters={"rank": 65, "learning_rate": -0.1, "mystery": 7, "alpha": 999})
        schema = method_schema(mr, preset, overrides={"max_steps": "many"})
        self.assertFalse(schema["config_valid"])
        self.assertFalse(schema["valid"])
        self.assertEqual(schema["state"], "CONFLICT")
        by_field = {}
        for e in schema["field_errors"]:
            by_field.setdefault(e["field"], e)
            self.assertIn("reason", e)
            self.assertIn("code", e)
        self.assertEqual(by_field["rank"]["code"], "PARAMETER_OUT_OF_RANGE")
        self.assertEqual(by_field["learning_rate"]["code"], "PARAMETER_OUT_OF_RANGE")
        self.assertEqual(by_field["mystery"]["code"], "UNKNOWN_PARAMETER")
        self.assertIn("rank", by_field["mystery"]["allowed"])
        self.assertEqual(by_field["alpha"]["code"], "READ_ONLY_PARAMETER")
        self.assertEqual(by_field["max_steps"]["code"], "INVALID_PARAMETER_TYPE")
        self.assertEqual(schema["unconsumed_parameters"]["rank"]["value"], 65)
        self.assertEqual(schema["unconsumed_parameters"]["mystery"]["value"], 7)
        self.assertEqual(schema["unconsumed_parameters"]["alpha"]["value"], 999)
        # Resolved parameters only contain in-range, applicable values.
        self.assertNotIn("mystery", schema["parameters"])
        self.assertTrue(1 <= schema["parameters"]["rank"] <= 64)
        self.assertEqual(schema["parameters"]["alpha"], 2 * schema["parameters"]["rank"])
        self.assertFalse(schema["runnable"])

        self.assertIn(schema["field_errors"][0]["code"],
                      {"PARAMETER_OUT_OF_RANGE", "INVALID_PARAMETER_TYPE"})
        bool_schema = method_schema(mr, {"rank": True})
        self.assertEqual(bool_schema["field_errors"][0]["code"], "INVALID_PARAMETER_TYPE")
        with self.assertRaises(ValueError):
            method_schema(mr, overrides={"learning_rate": float("nan")})

    def test_read_only_equal_value_accepted(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        schema = method_schema(mr, {"alpha": 16, "dropout": 0.0, "rank": 8})
        self.assertTrue(schema["config_valid"], schema["field_errors"])
        self.assertEqual(schema["parameters"]["alpha"], 16)

    def test_inapplicable_parameter_never_silently_dropped(self):
        mr = new_method_revision(PID, "full_sft", 1)
        clean = method_schema(mr)
        self.assertNotIn("rank", clean["parameter_schema"])
        self.assertNotIn("rank", clean["parameters"])
        self.assertTrue(clean["config_valid"], clean["field_errors"])
        schema = method_schema(mr, {"rank": 16, "prune_fraction": 0.3})
        self.assertFalse(schema["config_valid"])
        codes = {e["field"]: e["code"] for e in schema["field_errors"]}
        self.assertEqual(codes["rank"], "INAPPLICABLE_PARAMETER")
        self.assertEqual(codes["prune_fraction"], "INAPPLICABLE_PARAMETER")
        self.assertEqual(schema["unconsumed_parameters"]["rank"]["value"], 16)
        self.assertFalse(schema["runnable"])

    def test_warmup_and_backend_cross_dimension_conflicts(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        warm = method_schema(mr, {"warmup_ratio": 0.1, "warmup_steps": 20})
        self.assertFalse(warm["config_valid"])
        codes = {c["code"] for c in warm["conflicts"]}
        self.assertIn("WARMUP_RATIO_STEPS_CONFLICT", codes)
        rule = next(c for c in warm["conflicts"] if c["code"] == "WARMUP_RATIO_STEPS_CONFLICT")
        self.assertEqual(set(rule["fields"]), {"warmup_ratio", "warmup_steps"})
        self.assertEqual(rule["dimensions"], ["schedule"])
        self.assertTrue(any(r["code"] == "WARMUP_RATIO_STEPS_CONFLICT" and r["triggered"]
                            for r in warm["conflict_rules"]))

        full_mr = new_method_revision(PID, "full_sft", 1)
        qload = method_schema(full_mr, {"load_quantization": "nf4"})
        qcodes = {c["code"] for c in qload["conflicts"]}
        self.assertIn("FULL_UPDATE_WITH_QUANTIZED_LOAD", qcodes)
        self.assertIn("NF4_BACKEND_MISMATCH", qcodes)
        self.assertFalse(qload["config_valid"])

        qlora_mr = new_method_revision(PID, "qlora", 1)
        q_default = method_schema(qlora_mr)
        self.assertTrue(q_default["config_valid"], q_default["field_errors"])
        q_bad_load = method_schema(qlora_mr, {"load_quantization": "none"})
        self.assertIn("QLORA_LOAD_MODE_CONFLICT", {c["code"] for c in q_bad_load["conflicts"]})
        q_bits = method_schema(qlora_mr, {"weight_bits": 8})
        self.assertIn("NF4_WEIGHT_BITS_MISMATCH", {c["code"] for c in q_bits["conflicts"]})

    def test_hardware_bf16_sm70_and_compute_capability(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        bf16_v100 = method_schema(
            mr, {"backend": "transformers_trl", "device": "cuda", "dtype": "bfloat16"},
            context={"compute_capability": (7, 0)},
        )
        self.assertIn("BF16_UNSUPPORTED_ON_SM70", {c["code"] for c in bf16_v100["conflicts"]})
        self.assertFalse(bf16_v100["config_valid"])

        fp16_v100 = method_schema(
            mr, {"backend": "transformers_trl", "device": "cuda", "dtype": "float16"},
            context={"compute_capability": "7.0"},
        )
        self.assertTrue(fp16_v100["config_valid"], fp16_v100["field_errors"] + fp16_v100["conflicts"])
        self.assertFalse(fp16_v100["runnable"])

        cpu_fp16 = method_schema(mr, {"dtype": "float16", "device": "cpu"})
        self.assertIn("DTYPE_DEVICE_MISMATCH", {c["code"] for c in cpu_fp16["conflicts"]})
        self.assertFalse(cpu_fp16["config_valid"])

        qlora_mr = new_method_revision(PID, "qlora", 1)
        sm50 = method_schema(qlora_mr, context={"compute_capability": (5, 0)})
        self.assertIn("NF4_HARDWARE_BASELINE_NOT_MET", {c["code"] for c in sm50["conflicts"]})

    def test_method_specific_native_conflicts_and_context_checks(self):
        gkd_mr = new_method_revision(PID, "gkd", 1)
        self.assertTrue(method_schema(gkd_mr)["config_valid"])
        gkd_bad = method_schema(gkd_mr, {"kd_weight": 0.5})
        self.assertIn("GKD_PURE_KD_WEIGHT_REQUIRED", {c["code"] for c in gkd_bad["conflicts"]})

        kd_mr = new_method_revision(PID, "logits_kd", 1)
        hosted = method_schema(kd_mr, {"teacher_source": "deepseek-flash"})
        self.assertIn("HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT", {c["code"] for c in hosted["conflicts"]})
        no_teacher = method_schema(kd_mr, {"teacher_source": "none"})
        self.assertIn("TEACHER_REQUIRED", {c["code"] for c in no_teacher["conflicts"]})

        fmt = method_schema("gptq", {"weight_bits": 3, "target_format": "gguf"})
        self.assertIn("COMPRESSION_FORMAT_BITS_CONFLICT", {c["code"] for c in fmt["conflicts"]})
        self.assertFalse(fmt["config_valid"])

        expert = method_schema("expert_prune", context={"architecture": "dense"})
        self.assertIn("MOE_STRUCTURE_REQUIRED", {c["code"] for c in expert["conflicts"]})
        moe = method_schema("expert_prune", context={"architecture": "moe"})
        self.assertNotIn("MOE_STRUCTURE_REQUIRED", {c["code"] for c in moe["conflicts"]})
        self.assertFalse(moe["runnable"])


class SupportAndCatalogTests(unittest.TestCase):
    def test_all_46_catalog_methods_have_consistent_support_and_non_execution(self):
        self.assertEqual(len(method_pool.METHODS), 46)
        self.assertFalse(method_pool.catalog()["runnable"])
        for method_id, definition in method_pool.METHODS.items():
            with self.subTest(method=method_id):
                schema = method_schema(new_method_revision(PID, method_id, 1))
                self.assertTrue(schema["config_valid"], (method_id, schema["field_errors"], schema["conflicts"]))
                self.assertIn(schema["support_level"], SUPPORT_LEVELS)
                self.assertEqual(schema["support"]["support_level"], schema["support_level"])
                self.assertFalse(schema["runnable"])
                self.assertFalse(schema["training_authorized"])
                self.assertFalse(schema["native_verified"])
                self.assertTrue(schema["run_block_reason"])
                self.assertEqual(schema["method"]["method_id"], method_id)
                self.assertEqual(schema["method"]["owner"], definition.owner)
                if schema["support_level"] != "NATIVE_RECIPE_MAPPED":
                    self.assertTrue(schema["adaptation_requirements"], method_id)
                    self.assertTrue(schema["adaptation_needed"])
                    self.assertEqual(schema["state"], "ADAPTATION_REQUIRED")
                self.assertEqual(schema, method_schema(new_method_revision(PID, method_id, 1)))

    def test_support_levels_adaptation_requirements_and_recipe_projection(self):
        lora = method_schema("lora_sft")
        self.assertEqual(lora["support_level"], "NATIVE_RECIPE_MAPPED")
        self.assertEqual(lora["recipe_projection"]["capability_id"], "training.lora_sft")
        lora_specs = {f["name"]: f for d in lora["dimensions"] for f in d["fields"]}
        self.assertTrue(lora_specs["rank"]["recipe_wired"])
        self.assertFalse(lora_specs["dtype"]["recipe_wired"])
        self.assertIn("dtype", lora["recipe_projection"]["unmapped_parameters"])
        self.assertEqual(lora["state"], "SCHEMA_VALID_NOT_EXECUTABLE")
        self.assertFalse(lora["runnable"])

        full = method_schema("full_sft")
        self.assertEqual(full["support_level"], "NATIVE_ADAPTER_UNMAPPED")
        self.assertTrue(full["adaptation_requirements"])

        for mid in ("dora", "gkd", "qat"):
            self.assertEqual(method_schema(mid)["support_level"], "NATIVE_PROBE_ONLY")

        qlora = method_schema("qlora")
        self.assertEqual(qlora["support_level"], "BACKEND_ADAPTER_REQUIRED")
        self.assertIn("bitsandbytes", json.dumps(qlora["adaptation_requirements"]))

        grpo = method_schema("grpo")
        self.assertEqual(grpo["support_level"], "RESEARCH_CONDITION")
        self.assertTrue(any(r["kind"] == "research_evidence" for r in grpo["adaptation_requirements"]))

        expl = method_schema("explanation_kd")
        self.assertIn("INDEPENDENT_EXPLANATION_VERIFIER_NOT_AVAILABLE", json.dumps(expl["adaptation_requirements"]))

        # Selecting an alternative backend for a native method is a proposal requiring backend adaptation.
        alt_backend = method_schema("lora_sft", {"backend": "transformers_trl"})
        self.assertEqual(alt_backend["support"]["method_support_level"], "NATIVE_RECIPE_MAPPED")
        self.assertEqual(alt_backend["support_level"], "BACKEND_ADAPTER_REQUIRED")

    def test_form_contract_and_builtin_presets(self):
        fc = form_contract()
        self.assertEqual(fc["dimension_keys"], list(DIMENSIONS))
        self.assertEqual(len(fc["support_levels"]), len(SUPPORT_LEVELS))
        self.assertIn("native_trl_peft", fc["backends"])
        self.assertIn("peft_bitsandbytes", fc["backends"])
        self.assertFalse(fc["runnable"])
        self.assertFalse(fc["training_authorized"])

        presets = builtin_presets(PID)
        self.assertTrue(presets)
        for p in presets:
            mr = new_method_revision(PID, p.method_id, 1)
            schema = method_schema(mr, p)
            self.assertTrue(schema["config_valid"], (p.preset_id, schema["field_errors"], schema["conflicts"]))

    def test_string_preset_lookup_and_applicable_when_consistency(self):
        schema = method_schema("lora_sft", "lora_sft_cosine_warmup")
        self.assertEqual(schema["parameters"]["rank"], 16)
        self.assertEqual(schema["parameters"]["lr_scheduler_type"], "cosine")
        with self.assertRaises(ValueError) as ctx:
            method_schema("lora_sft", "no-such-preset")
        self.assertEqual(getattr(ctx.exception, "code", None), "UNKNOWN_PRESET")

        # Frontend reactive applicable_when evaluation must agree with backend visible flag.
        for method_id in ("lora_sft", "full_sft", "qlora", "gptq", "prune_recovery", "logits_kd"):
            base = new_method_revision(PID, method_id, 1)
            for adapt, device in (("lora", "cpu"), ("full", "cpu"), ("qlora", "cuda"), ("none", "cpu")):
                s = method_schema(base, overrides={"adaptation_method": adapt, "device": device})
                vals = s["all_values"]
                for spec in (f for d in s["dimensions"] for f in d["fields"]):
                    key = spec["name"]
                    expected_vis = bool(spec["in_method_space"]) and _rule_eval(spec["applicable_when"], vals)
                    self.assertEqual(spec["visible"], expected_vis, (method_id, adapt, key))

    def test_method_revision_to_proposal_chat_roundtrip(self):
        mr = new_method_revision(PID, "lora_sft", 1, parameters={"rank": 20, "seed": 0})
        prop = mr.to_proposal()
        self.assertEqual(mr_to_roundtrip(prop, PID), {k: mr.parameters[k] for k in mr.explicit_parameters})


def _rule_eval(rule, values):
    if rule is None:
        return True
    if "all" in rule:
        return all(_rule_eval(r, values) for r in rule["all"])
    if "any" in rule:
        return any(_rule_eval(r, values) for r in rule["any"])
    v = values[rule["field"]]
    if "eq" in rule:
        return v == rule["eq"]
    if "ne" in rule:
        return v != rule["ne"]
    return v in rule["in"]


def mr_to_roundtrip(proposal, project_id):
    out = method_revision_from_draft(proposal, project_id=project_id)
    return {k: out.parameters[k] for k in out.explicit_parameters}


class SourceDraftAndChatTests(unittest.TestCase):
    def test_paper_url_and_text_hints_have_sources_without_fetch(self):
        draft = draft_method_from_source(
            "https://arxiv.org/abs/2402.12345",
            project_id=PID,
            text="QLoRA fine-tuning with LoRA rank r=16 and learning rate 2e-4 on 4-bit NF4 base",
            title="User supplied QLoRA paper",
        )
        self.assertEqual(draft["intent"], "method")
        self.assertEqual(draft["state"], "DRAFT")
        self.assertFalse(draft["execution_started"])
        self.assertFalse(draft["training_authorized"])
        paper_sources = [s for s in draft["sources"] if s["kind"] == "paper"]
        self.assertTrue(paper_sources)
        ps = paper_sources[0]
        self.assertEqual(ps["identifier"], "2402.12345")
        self.assertEqual(ps["url"], "https://arxiv.org/abs/2402.12345")
        self.assertFalse(ps["retrieved"])
        self.assertFalse(ps["content_verified"])
        self.assertEqual(len(ps["digest"]), 64)
        self.assertEqual(draft["proposal"]["method_id"], "qlora")
        self.assertEqual(draft["proposal"]["parameters"]["rank"], 16)
        self.assertIn("sources", draft["proposal"])
        for forbidden in ("execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell"):
            self.assertNotIn(forbidden, canonical(draft["proposal"]).decode())

        mr = method_revision_from_draft(draft)
        schema = method_schema(mr)
        self.assertEqual(schema["parameters"]["rank"], 16)
        self.assertIn("paper", {s["kind"] for s in schema["sources"]})
        self.assertEqual(schema["field_sources"]["rank"]["origin"], "TEXT_EXTRACTION")
        self.assertFalse(schema["field_sources"]["rank"]["verified"])
        self.assertFalse(schema["runnable"])

    def test_paper_claim_outside_platform_range_is_surfaced_not_applied(self):
        draft = draft_method_from_source("arXiv:2305.12345", project_id=PID,
                                        title="paper", text="LoRA rank r=512 was reported")
        self.assertEqual(draft["proposal"]["parameters"]["rank"], 512)
        schema = method_schema(method_revision_from_draft(draft))
        self.assertFalse(schema["config_valid"])
        self.assertEqual(schema["unconsumed_parameters"]["rank"]["value"], 512)
        self.assertIn("PARAMETER_OUT_OF_RANGE", {e["code"] for e in schema["field_errors"]})

    def test_doi_dict_name_and_ambiguous_inputs(self):
        doi_draft = draft_method_from_source({"kind": "paper", "doi": "10.18653/v1/2023.acl-long.123",
                                              "title": "Some cited paper"}, project_id=PID)
        s = next(x for x in doi_draft["sources"] if x["kind"] == "paper")
        self.assertEqual(s["identifier"], "10.18653/v1/2023.acl-long.123")
        self.assertEqual(s["url"], "https://doi.org/10.18653/v1/2023.acl-long.123")

        name_draft = draft_method_from_source("GPTQ", project_id=PID)
        self.assertEqual(name_draft["proposal"]["method_id"], "gptq")
        self.assertTrue(any(x["kind"] == "name" for x in name_draft["sources"]))
        self.assertEqual(method_schema(method_revision_from_draft(name_draft))["support_level"],
                         "BACKEND_ADAPTER_REQUIRED")

        zh_draft = draft_method_from_source("全参数微调", project_id=PID)
        self.assertEqual(zh_draft["proposal"]["method_id"], "full_sft")

        ambiguous = draft_method_from_source("蒸馏方法", project_id=PID)
        self.assertGreaterEqual(len(ambiguous["candidate_method_ids"]), 2)
        self.assertTrue(ambiguous["resolution_hint"])


class GithubSourceTests(unittest.TestCase):
    def test_github_input_repo_only_and_external_adaptation(self):
        draft = draft_method_from_source("https://github.com/acme-lab/novel-pruner/tree/0123456789abcdef0123456789abcdef01234567",
                                         project_id=PID)
        gs = next(s for s in draft["sources"] if s["kind"] == "github")
        self.assertEqual(gs["repository"], "acme-lab/novel-pruner")
        self.assertEqual(gs["ref"], "0123456789abcdef0123456789abcdef01234567")
        self.assertFalse(gs["retrieved"])
        self.assertTrue(gs["code_repository_only"])
        mr = method_revision_from_draft(draft)
        schema = method_schema(mr)
        self.assertEqual(schema["support_level"], "ADAPTATION_REQUIRED")
        self.assertTrue(schema["adaptation_requirements"])
        self.assertEqual(schema["state"], "ADAPTATION_REQUIRED")
        self.assertFalse(schema["runnable"])

        shorthand = draft_method_from_source("github.com/microsoft/qlora", project_id=PID)
        gs2 = next(s for s in shorthand["sources"] if s["kind"] == "github")
        self.assertEqual(gs2["repository"], "microsoft/qlora")
        self.assertEqual(gs2["url"], "https://github.com/microsoft/qlora")


class ChatDraftReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ChatStore(Path(self.tmp.name) / "chat.sqlite3")
        self.refs = [{"project_id": PID, "kind": "objective", "id": "default", "revision": 1, "digest": "a" * 64}]

    def test_chat_draft_persist_edit_confirm_and_never_execute(self):
        sourced = draft_method_from_source("QLoRA rank r=16", project_id=PID, refs=self.refs)
        imported = persist_chat_draft(self.store, sourced, session_id="method-s1", request_key="req-m1")
        self.assertFalse(imported["execution_started"])
        self.assertFalse(imported["training_authorized"])
        self.assertEqual(imported["draft"]["intent"], "method")
        self.assertEqual(imported["draft"]["state"], "DRAFT")

        mr = method_revision_from_draft(imported)  # accepts full ChatStore response wrapper too
        self.assertEqual(mr.project_id, PID)
        self.assertEqual(mr.origin["session_id"], "method-s1")
        self.assertEqual(mr.origin["draft_digest"], imported["draft"]["digest"])
        schema = method_schema(mr)
        self.assertEqual(schema["parameters"]["rank"], 16)
        self.assertEqual(schema["chat_state"], "DRAFT")
        self.assertFalse(schema["chat_confirmed"])

        proposal = copy.deepcopy(imported["draft"]["proposal"])
        proposal["parameters"] = {**proposal["parameters"], "rank": 32, "seed": 0}
        current_rev = imported["draft"]["revision"]
        from xmodel_ext.workflow.state import StateConflict
        with self.assertRaises(StateConflict):
            self.store.edit_draft(PID, "method-s1", current_rev + 99, proposal)
        edited = self.store.edit_draft(PID, "method-s1", current_rev, proposal)
        mr2 = method_revision_from_draft(edited["draft"])
        self.assertEqual(mr2.parameters["rank"], 32)
        self.assertEqual(mr2.parameters["seed"], 0)
        self.assertEqual(mr2.revision, edited["draft"]["revision"])
        self.assertTrue(method_schema(mr2)["config_valid"])

        confirmed = self.store.confirm_draft(PID, "method-s1", edited["draft"]["revision"])
        self.assertEqual(confirmed["draft"]["state"], "CONFIRMED")
        self.assertFalse(confirmed["execution_started"])
        self.assertFalse(confirmed["training_authorized"])
        cmr = method_revision_from_draft(confirmed["draft"])
        cschema = method_schema(cmr)
        self.assertEqual(cschema["chat_state"], "CONFIRMED")
        self.assertTrue(cschema["chat_confirmed"])
        self.assertFalse(cschema["confirmation_grants_execution"])
        self.assertFalse(cschema["runnable"])
        self.assertFalse(cschema["training_authorized"])
        self.assertFalse(cschema["execution_started"])
        self.assertFalse(cschema["auto_execute"])
        self.assertTrue(cschema["requires_user_confirmation"])
        # Confirming did not mutate the method revision payload.
        self.assertEqual(cmr.dimensions, mr2.dimensions)

    def test_llm_or_import_proposal_shapes_and_authority_rejection(self):
        # LLM/manual proposal using top-level field keys (like ChatStore manual edit tests).
        draft = {"project_id": PID, "session_id": "s2", "revision": 1, "digest": "b" * 64,
                 "intent": "method", "state": "DRAFT", "source": "LLM",
                 "proposal": {"method_id": "lora_sft", "goal": "LoRA", "rank": 32, "seed": 0,
                              "citation": "https://arxiv.org/abs/2301.00001"},
                 "refs": self.refs}
        mr = method_revision_from_draft(draft)
        self.assertEqual(mr.parameters["rank"], 32)
        self.assertEqual(mr.parameters["seed"], 0)
        self.assertTrue(mr.sources)

        for bad in ({"execute": True}, {"autostart": True}, {"command": "run.sh"}, {"runnable": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                method_revision_from_draft({**draft, "proposal": {"method_id": "lora_sft", **bad}})

        with self.assertRaises(ValueError):
            method_revision_from_draft({**draft, "intent": "objective"})
        with self.assertRaises(ValueError):
            method_revision_from_draft({**draft, "refs": [{**self.refs[0], "project_id": OTHER}]})
        with self.assertRaises(ValueError):
            method_revision_from_draft({**draft, "project_id": OTHER}, project_id=PID)

    def test_preset_from_chat_draft_reused_in_schema(self):
        draft = {"project_id": PID, "session_id": "ps1", "revision": 3, "digest": "c" * 64,
                 "intent": "method", "state": "DRAFT", "source": "MANUAL_EDIT",
                 "proposal": {"proposal_type": "preset", "preset_id": "chat-preset", "method_id": "lora_sft",
                              "title": "Chat 预设", "overrides": {"rank": 12, "max_steps": 64}},
                 "refs": self.refs}
        preset = preset_from_draft(draft)
        self.assertEqual(preset.preset_id, "chat-preset")
        self.assertEqual(preset.revision, 3)
        self.assertEqual(preset.parameters, {"rank": 12, "max_steps": 64})
        mr = new_method_revision(PID, "lora_sft", 1)
        schema = method_schema(mr, preset)
        self.assertTrue(schema["config_valid"], schema["field_errors"])
        self.assertEqual(schema["parameters"]["rank"], 12)
        self.assertEqual(schema["parameters"]["max_steps"], 64)
        self.assertEqual(schema["preset"]["preset_id"], "chat-preset")
        self.assertFalse(schema["runnable"])


class RecipeAndPoolIntegrationTests(unittest.TestCase):
    def test_method_pool_delegates_preserve_existing_catalog(self):
        schema = method_pool.method_schema("lora_sft", {"rank": 16})
        self.assertEqual(schema["parameters"]["rank"], 16)
        d = method_pool.method_draft_from_source("GPTQ", project_id=PID)
        self.assertEqual(d["proposal"]["method_id"], "gptq")
        mr = method_pool.method_revision_from_draft(d)
        self.assertEqual(mr.method_id, "gptq")
        self.assertEqual(len(method_pool.catalog()["methods"]), 46)

    def test_recipe_map_method_parameters_rejects_unwired_and_binds_wired(self):
        from xmodel_ext.contracts.recipe import recipe_parameter_bindings
        self.assertEqual(set(recipe_parameter_bindings(["training.lora_sft"])),
                         {"rank", "learning_rate", "max_steps"})

        recipe = teacher_assisted_lora()
        schema = method_schema("lora_sft", {"rank": 16, "max_steps": 20})
        strict = recipe.map_method_parameters(schema["parameters"], base_overrides={"max_new_tokens": 4})
        self.assertFalse(strict["config_valid"])
        self.assertFalse(strict["runnable"])
        self.assertTrue(strict["unwired_parameters"])
        self.assertTrue(all(e["code"] == "UNWIRED_PARAMETER" for e in strict["field_errors"]))

        wired_only = {k: v for k, v in schema["parameters"].items() if k in schema["recipe_projection"]["supported_parameters"]}
        mapped = recipe.map_method_parameters(wired_only, base_overrides={"max_new_tokens": 4})
        self.assertTrue(mapped["config_valid"], mapped["field_errors"])
        self.assertEqual(mapped["parameters"]["rank"], 16)
        self.assertEqual(mapped["parameters"]["max_steps"], 20)
        self.assertFalse(mapped["runnable"])
        self.assertFalse(mapped["training_authorized"])


if __name__ == "__main__":
    unittest.main()
