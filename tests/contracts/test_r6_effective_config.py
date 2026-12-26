"""R6 04B recipe + device -> EffectiveConfig + trace contracts (CPU, offline, no CUDA/torch).

Absorbs PR105 preview intent into production contracts without treating the
standalone preview as production. Uses deterministic CapabilitySnapshot fixtures
and static backend config readbacks only; never probes GPUs or launches training.
"""
import copy
import json
import sys
import unittest

from xmodel_ext.contracts import ContractError, loads
from xmodel_ext.contracts.builtin import teacher_assisted_lora
from xmodel_ext.contracts.methods import new_method_revision, new_preset
from xmodel_ext.contracts.recipe import RecipeDefinition
from xmodel_ext.contracts.studio import (
    EffectiveConfig,
    compile_effective_config,
    resolve_template,
)
from xmodel_ext.adapters.training.config import (
    BACKEND_ALIASES,
    TRAINING_BACKENDS,
    backend_catalog,
    estimate_training_resources,
    validate_effective_config,
)
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.extension_sdk import (
    BackendConsumptionReceipt,
    ConsumptionVerificationError,
    verify_backend_consumption,
)

PID = "proj-r6-04b"
OTHER_PID = "proj-other"
GIB = 1024 ** 3


def get_path(mapping, dotted):
    cur = mapping
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise AssertionError(f"missing target path {dotted} at {part}")
        cur = cur[part]
    return cur


def make_gpu_snapshot(*, pid=PID, cc=(7, 0), total=16 * GIB, free=15 * GIB,
                      sampled_at=1000.0, ttl=60.0, gpu_name="Tesla V100S"):
    contract = {
        "schema": "environment-capability-contract-v1",
        "torch_version": "2.10.0",
        "gpus": [{"index": 0, "uuid": "GPU-abc", "capability": list(cc),
                  "total_memory_bytes": total}],
        "packages": {"torch": "2.10.0", "transformers": "5.24.1", "trl": "1.18.0", "peft": "0.21.2"},
    }
    from xmodel_ext.contracts import digest
    body = {
        "scope": "ENVIRONMENT_CAPABILITY_SNAPSHOT",
        "ref": {"project_id": pid, "kind": "environment", "id": "env-gpu", "revision": 1,
                "digest": digest({"env": pid})},
        "project_id": pid, "environment_id": "env-gpu", "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": sampled_at, "ttl_seconds": ttl,
        "stale": False, "age_seconds": 0.0,
        "cpu": {"state": "OBSERVED", "ram_total_bytes": 64 * GIB, "ram_available_bytes": 48 * GIB,
                "logical_cores": 16},
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "uuid": "GPU-abc", "name": gpu_name,
                             "capability": list(cc), "compute_capability": f"{cc[0]}.{cc[1]}",
                             "total_memory_bytes": total, "free_memory_bytes": free}]},
        "framework": {"state": "OBSERVED", "packages": {
            name: {"package": name, "installed": True, "version": ver, "ok": True}
            for name, ver in (("torch", "2.10.0"), ("transformers", "5.24.1"),
                              ("trl", "1.18.0"), ("peft", "0.21.2"))
        }},
        "storage": {"state": "OBSERVED", "items": []},
        "capability_contract": contract,
        "capability_digest": digest(contract),
        "runnable": False, "training_authorized": False,
    }
    return CapabilitySnapshot.from_dict(body)


def make_no_cuda_snapshot(*, pid=PID):
    body = make_gpu_snapshot(pid=pid).to_dict()
    body.update(state="HOLD", status="UNKNOWN", capability_level="UNKNOWN", cuda_available=False)
    body["gpu"] = {"state": "UNKNOWN", "cuda_available": False, "devices": [], "device_count": 0}
    body["capability_contract"] = None
    body["capability_digest"] = None
    return CapabilitySnapshot.from_dict(body)


def assert_trace_targets_resolve(testcase, eff):
    """Every emitted target path resolves in config and equals target_values."""
    for name, row in eff.trace.items():
        testcase.assertIsInstance(row["targets"], list)
        for path in row["targets"]:
            expected = row["target_values"][path]
            actual = get_path(eff.config, path)
            testcase.assertEqual(actual, expected, f"{name} -> {path}")
        for path in row.get("fixed_target_paths", []):
            testcase.assertEqual(get_path(eff.config, path), row["fixed_targets"][path])


class EffectiveConfigContractTests(unittest.TestCase):
    def test_no_torch_or_preview_import_on_compile(self):
        # Pure CPU compiler must not initialize torch/CUDA or depend on PR105 preview module.
        self.assertNotIn("xmodel_ext.adapters.training_preview", sys.modules)

    def test_default_method_preset_override_layers_and_seed_zero(self):
        mr = new_method_revision(PID, "lora_sft", 1, parameters={"rank": 4, "learning_rate": 3e-4})
        preset = new_preset(PID, "p-main", "lora_sft", parameters={
            "rank": 16, "learning_rate": 1e-4, "max_steps": 50, "seed": 42, "max_length": 256,
        })
        overrides = {"rank": 32, "seed": 0, "max_steps": 12}
        preset_before = copy.deepcopy(preset.parameters)
        overrides_before = copy.deepcopy(overrides)

        eff = compile_effective_config(
            mr, "cpu", preset=preset, overrides=overrides,
            backend="native_trl_peft", now=1000.0,
        )
        self.assertIsInstance(eff, EffectiveConfig)
        self.assertEqual(preset.parameters, preset_before)
        self.assertEqual(overrides, overrides_before)

        rank = eff.trace["rank"]
        self.assertEqual(rank["default"], 8)
        self.assertEqual(rank["method"], 4)
        self.assertEqual(rank["preset"], 16)
        self.assertEqual(rank["override"], 32)
        self.assertEqual(rank["actual"], 32)
        self.assertEqual(rank["value"], 32)
        self.assertEqual(rank["source"], "override")
        self.assertEqual(eff.parameters["rank"], 32)
        self.assertEqual(eff.config["LoraConfig"]["r"], 32)
        self.assertEqual(eff.config["LoraConfig"]["lora_alpha"], 64)

        lr = eff.trace["learning_rate"]
        self.assertEqual(lr["preset"], 1e-4)
        self.assertEqual(lr["actual"], 1e-4)
        self.assertEqual(lr["source"], "preset")
        self.assertIsNone(lr["override"])

        seed = eff.trace["seed"]
        self.assertEqual(seed["default"], 42)
        self.assertEqual(seed["preset"], 42)
        self.assertEqual(seed["override"], 0)
        self.assertEqual(seed["actual"], 0)
        self.assertEqual(seed["source"], "override")
        self.assertEqual(eff.parameters["seed"], 0)
        self.assertEqual(eff.config["SFTConfig"]["seed"], 0)
        self.assertEqual(eff.config["SFTConfig"]["data_seed"], 0)

        alpha = eff.trace["alpha"]
        self.assertTrue(alpha["derived"])
        self.assertEqual(alpha["derived_from"], "rank")
        self.assertEqual(alpha["actual"], 64)
        self.assertEqual(eff.parameters["alpha"], 64)

        self.assertEqual(eff.overrides, overrides)
        self.assertEqual(eff.preset_values["rank"], 16)
        self.assertTrue(eff.config_valid)
        self.assertFalse(eff.runnable)
        self.assertFalse(eff.training_authorized)
        self.assertFalse(eff.consumption_verified)
        self.assertNotIn("consumed_overrides", eff.to_dict())
        self.assert_trace_targets_resolve(eff)

        d = eff.to_dict()
        self.assertEqual(EffectiveConfig.from_dict(d), eff)
        self.assertEqual(EffectiveConfig.from_dict(json.loads(json.dumps(d))).identity, eff.identity)
        self.assertEqual(d["estimate"], d["resource_estimate"])
        self.assertEqual(d["mapped_parameters"]["seed"]["source"], "override")
        # Dataclass/dict-like ergonomics for downstream 05C/06C/06F consumers.
        self.assertEqual(eff["identity"], eff.identity)
        self.assertEqual(eff["parameters"]["seed"], 0)

    def test_method_designer_draft_envelope_compiles_as_method_not_parameter_dict(self):
        draft = {
            "proposal_type": "method", "method_id": "lora_sft", "catalog_method_id": "lora_sft",
            "parameters": {"rank": 16, "learning_rate": 1e-4, "max_steps": 4},
            "sources": [], "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
        }
        eff = compile_effective_config(
            {"method_revision": draft}, {"type": "cpu"}, project_id=PID,
            backend="transformers_trl", overrides=draft["parameters"], data_role="FIT")
        self.assertEqual(eff.parameters["rank"], 16)
        self.assertEqual(eff.config["LoraConfig"]["r"], 16)
        self.assertEqual(eff.config["SFTConfig"]["max_steps"], 4)
        self.assertFalse(eff.runnable)
        self.assertFalse(eff.training_authorized)

    def assert_trace_targets_resolve(self, eff):
        assert_trace_targets_resolve(self, eff)

    def test_seed_zero_from_preset_and_default_and_never_falsy_replaced(self):
        eff_p = compile_effective_config(
            "lora_sft", "cpu", preset={"rank": 8, "learning_rate": 1e-4, "max_steps": 3, "seed": 0},
            overrides={}, backend="native_trl_peft", project_id=PID)
        self.assertEqual(eff_p.parameters["seed"], 0)
        self.assertEqual(eff_p.config["SFTConfig"]["seed"], 0)
        self.assertEqual(eff_p.trace["seed"]["source"], "preset")

        eff_d = compile_effective_config(
            {"rank": 8, "learning_rate": 1e-4, "max_steps": 3}, "cpu",
            overrides={"seed": 0}, backend="transformers_trl")
        self.assertEqual(eff_d.parameters["seed"], 0)
        self.assertEqual(eff_d.config["SFTConfig"]["data_seed"], 0)

        with self.assertRaises(ContractError):
            compile_effective_config("lora_sft", "cpu", project_id=PID,
                                     overrides={"seed": -1}, backend="transformers_trl")
        with self.assertRaises(ContractError):
            compile_effective_config("lora_sft", "cpu", project_id=PID,
                                     overrides={"seed": True}, backend="transformers_trl")

    def test_identity_stable_for_equal_values_and_excludes_trace_sources_and_free_vram(self):
        dev_a = {"device_type": "cuda", "index": 0, "compute_capability": "7.0",
                 "total_memory_bytes": 16 * GIB, "free_memory_bytes": 15 * GIB, "name": "Card A"}
        dev_b = {"free_memory_bytes": 3 * GIB, "name": "Renamed card",
                 "total_memory_bytes": 16 * GIB, "compute_capability": (7, 0), "index": 0,
                 "device_type": "cuda"}
        a = compile_effective_config(
            "lora_sft", dev_a, backend="transformers_trl", project_id=PID,
            preset={"rank": 8, "learning_rate": 1e-4, "max_steps": 4, "dtype": "float16", "seed": 0})
        b = compile_effective_config(
            "lora_sft", dev_b, backend="trl", project_id=PID,  # alias normalizes to transformers_trl
            preset={"seed": 0, "dtype": "float16", "max_steps": 4, "learning_rate": 1e-4, "rank": 8},
            overrides={"rank": 8})
        self.assertEqual(a.identity, b.identity)
        self.assertEqual(a.trace["rank"]["source"], "preset")
        self.assertEqual(b.trace["rank"]["source"], "override")
        self.assertNotEqual(a.to_dict(), b.to_dict())

        for change in ({"seed": 1}, {"learning_rate": 2e-4}, {"rank": 9}, {"max_steps": 5}):
            other = compile_effective_config(
                "lora_sft", dev_a, backend="transformers_trl", project_id=PID,
                preset={"rank": 8, "learning_rate": 1e-4, "max_steps": 4, "dtype": "float16", "seed": 0},
                overrides=change)
            self.assertNotEqual(a.identity, other.identity)

    def test_tampered_dict_and_nonfinite_rejected(self):
        eff = compile_effective_config({"rank": 8, "learning_rate": 1e-4, "max_steps": 2}, "cpu",
                                       overrides={"seed": 0})
        raw = eff.to_dict()
        raw["parameters"]["rank"] = 99
        with self.assertRaises(ContractError):
            EffectiveConfig.from_dict(raw)

        for bad in (float("nan"), float("inf"), True, "0.001"):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                compile_effective_config({"rank": 8, "max_steps": 2}, "cpu",
                                         overrides={"learning_rate": bad})

    def test_studio_wrapper_and_dict_like_access(self):
        import xmodel_ext.adapters.training.config as cfg_mod
        import xmodel_ext.contracts.studio as studio_mod
        self.assertIs(cfg_mod.compile_training_config, cfg_mod.compile_effective_config)
        self.assertIs(studio_mod.compile_training_config, studio_mod.compile_effective_config)
        eff = studio_mod.compile_training_config({"rank": 8, "learning_rate": 1e-4, "max_steps": 2, "seed": 0}, "cpu")
        self.assertEqual(eff.config["SFTConfig"]["seed"], 0)


class BackendDifferenceAndRejectionTests(unittest.TestCase):
    def test_hf_training_arguments_vs_trl_sft_config_projection(self):
        ov = {"learning_rate": 2e-4, "max_steps": 7, "seed": 0, "max_length": 256}
        hf = compile_effective_config(
            {"learning_rate": 2e-4, "max_steps": 7, "max_length": 256}, "cpu",
            overrides=ov, backend="native_hf")
        trl = compile_effective_config(
            {"learning_rate": 2e-4, "max_steps": 7, "max_length": 256, "rank": 12}, "cpu",
            overrides=ov, backend="transformers_trl")

        self.assertIn("TrainingArguments", hf.config)
        self.assertNotIn("SFTConfig", hf.config)
        self.assertNotIn("LoraConfig", hf.config)
        self.assertEqual(hf.config["TrainingArguments"]["learning_rate"], 2e-4)
        self.assertEqual(hf.config["TrainingArguments"]["max_steps"], 7)
        self.assertEqual(hf.config["TrainingArguments"]["seed"], 0)
        self.assertEqual(hf.config["TrainingArguments"]["data_seed"], 0)
        self.assertEqual(hf.trace["learning_rate"]["targets"], ["TrainingArguments.learning_rate"])

        self.assertIn("SFTConfig", trl.config)
        self.assertIn("LoraConfig", trl.config)
        self.assertNotIn("TrainingArguments", trl.config)
        self.assertEqual(trl.trace["learning_rate"]["targets"], ["SFTConfig.learning_rate"])
        self.assertEqual(trl.config["LoraConfig"]["r"], 12)
        self.assertEqual(trl.config["SFTConfig"]["max_length"], 256)
        self.assert_trace_ok(hf)
        self.assert_trace_ok(trl)

        # Same override consumed by TRL LoraConfig is rejected on plain HF Trainer (no silent LoRA drop).
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config(
                {"learning_rate": 1e-4, "max_steps": 4}, "cpu",
                overrides={"rank": 16}, backend="native_hf")
        self.assertIn("UNCONSUMED_PARAMETER", [e["code"] for e in ctx.exception.field_errors])

    def assert_trace_ok(self, eff):
        assert_trace_targets_resolve(self, eff)

    def test_fixed_native_invariants_and_unconsumed_parameter_rejection(self):
        # native_trl_peft run_bounded_native hardcodes lora_dropout=0, lr_scheduler linear, warmup 0, adamw_torch.
        for field, val in (("lr_scheduler_type", "cosine"), ("warmup_ratio", 0.05),
                           ("dropout", 0.1), ("optimizer", "adamw_8bit"), ("target_modules", ["q_proj"])):
            with self.subTest(field=field), self.assertRaises(ContractError) as ctx:
                compile_effective_config(
                    "lora_sft", "cpu", backend="native_trl_peft",
                    overrides={field: val}, project_id=PID)
            codes = [e["code"] for e in ctx.exception.field_errors]
            self.assertTrue("UNCONSUMED_PARAMETER" in codes or "OPTIMIZER_BACKEND_MISMATCH" in codes, codes)

        # Setting an override equal to the fixed native value is consumed explicitly, not dropped.
        ok = compile_effective_config(
            "lora_sft", "cpu", backend="native_trl_peft",
            overrides={"lr_scheduler_type": "linear", "dropout": 0.0}, project_id=PID)
        self.assertEqual(ok.config["SFTConfig"]["lr_scheduler_type"], "linear")
        self.assertEqual(ok.config["LoraConfig"]["lora_dropout"], 0.0)

        # Generic TRL backend consumes lr_scheduler/warmup/dropout through SFTConfig/LoraConfig.
        generic = compile_effective_config(
            {"rank": 8, "learning_rate": 1e-4, "max_steps": 5}, "cpu",
            backend="transformers_trl",
            overrides={"lr_scheduler_type": "cosine", "warmup_ratio": 0.05, "warmup_steps": 0, "dropout": 0.05})
        self.assertEqual(generic.config["SFTConfig"]["lr_scheduler_type"], "cosine")
        self.assertEqual(generic.config["SFTConfig"]["warmup_ratio"], 0.05)
        self.assertEqual(generic.config["LoraConfig"]["lora_dropout"], 0.05)

        # native_transformers hardcodes gradient_accumulation_steps=1 and ignores top_p in TokenKDSpec.
        with self.assertRaises(ContractError) as c1:
            compile_effective_config("logits_kd", "cpu", overrides={"top_p": 0.9}, project_id=PID)
        self.assertIn("UNCONSUMED_PARAMETER", [e["code"] for e in c1.exception.field_errors])
        with self.assertRaises(ContractError):
            compile_effective_config("logits_kd", "cpu",
                                     overrides={"gradient_accumulation_steps": 4}, project_id=PID)
        kd = compile_effective_config("logits_kd", "cpu", project_id=PID)
        self.assertIn("TrainingArguments", kd.config)
        self.assertEqual(kd.config["TrainingArguments"]["gradient_accumulation_steps"], 1)

    def test_unknown_parameter_and_read_only_and_inapplicable_rejected(self):
        for ov, expected_code in (
            ({"mystery_param": 1}, "UNKNOWN_PARAMETER"),
            ({"alpha": 999}, "READ_ONLY_PARAMETER"),
            ({"temperature": 1.5}, "INAPPLICABLE_PARAMETER"),
            ({"learning_rate": 0}, "PARAMETER_OUT_OF_RANGE"),
            ({"rank": True}, "INVALID_PARAMETER_TYPE"),
        ):
            with self.subTest(ov=ov), self.assertRaises(ContractError) as ctx:
                compile_effective_config("lora_sft", "cpu", overrides=ov, project_id=PID,
                                         backend="transformers_trl")
            self.assertIn(expected_code, [e["code"] for e in ctx.exception.field_errors])

        # Alpha is derived on TRL native routes even for plain dict inputs.
        with self.assertRaises(ContractError):
            compile_effective_config({"rank": 8, "alpha": 20, "max_steps": 2}, "cpu",
                                     backend="transformers_trl")

    def test_unknown_backend_never_falls_back_and_backend_aliases(self):
        self.assertEqual(BACKEND_ALIASES["trl"], "transformers_trl")
        self.assertEqual(BACKEND_ALIASES["hf"], "native_hf")
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config({"max_steps": 2}, "cpu", backend="mystery-engine")
        self.assertEqual(ctx.exception.code, "UNSUPPORTED_TRAINING_BACKEND")
        cat = backend_catalog()
        self.assertFalse(cat["runnable"])
        for key in ("transformers_trl", "native_hf", "native_trl_peft", "native_transformers",
                    "peft_bitsandbytes", "trl_distillation", "hymt_hf", "llama_factory"):
            self.assertIn(key, cat["backends"])
            self.assertIn(key, TRAINING_BACKENDS)
            self.assertFalse(cat["backends"][key]["runnable"])

    def test_warmup_and_quantization_and_data_role_conflicts(self):
        with self.assertRaises(ContractError) as c1:
            compile_effective_config({"max_steps": 2}, "cpu",
                                     overrides={"warmup_ratio": 0.1, "warmup_steps": 3})
        self.assertIn("WARMUP_RATIO_STEPS_CONFLICT", [e["code"] for e in c1.exception.field_errors])

        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 2, "load_quantization": "nf4"}, "cpu",
                                     backend="peft_bitsandbytes")
        with self.assertRaises(ContractError) as c3:
            compile_effective_config(
                "lora_sft", "cuda",
                overrides={"load_quantization": "nf4", "adaptation_method": "full"},
                project_id=PID)
        self.assertTrue(c3.exception.field_errors)

        for role in ("DEV_SELECTION", "RETENTION", "INDEPENDENT_EVAL"):
            with self.subTest(role=role), self.assertRaises(ContractError) as c4:
                compile_effective_config({"max_steps": 2}, "cpu", data_role=role)
            self.assertEqual(c4.exception.code, "DATA_ROLE_NOT_TRAINABLE")
        ok = compile_effective_config({"max_steps": 2}, "cpu", data_role="FIT")
        self.assertEqual(ok.data_role, "FIT")


class HardwareAndEnvironmentTests(unittest.TestCase):
    def test_sm70_bf16_rejected_from_dict_v100_label_and_07a_snapshot(self):
        for dev in ({"device_type": "cuda", "compute_capability": "7.0"},
                    {"device_type": "cuda", "compute_capability": [7, 0]}, "V100"):
            with self.subTest(dev=dev), self.assertRaises(ContractError) as ctx:
                compile_effective_config(
                    {"max_steps": 4}, dev, backend="transformers_trl",
                    overrides={"dtype": "bfloat16"})
            self.assertIn("BF16_UNSUPPORTED_ON_SM70", [e["code"] for e in ctx.exception.field_errors])

        snap = make_gpu_snapshot(cc=(7, 0))
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config(
                {"max_steps": 4}, "cuda", backend="transformers_trl",
                environment=snap, now=1005.0, overrides={"dtype": "bfloat16"})
        self.assertIn("BF16_UNSUPPORTED_ON_SM70", [e["code"] for e in ctx.exception.field_errors])

        # Non-raising validator surfaces field error and never fabricates an fp16 fallback config.
        v = validate_effective_config(
            {"max_steps": 4}, "V100", backend="transformers_trl", overrides={"dtype": "bfloat16"})
        self.assertFalse(v["config_valid"])
        self.assertIsNone(v["effective_config"])
        self.assertIn("BF16_UNSUPPORTED_ON_SM70", [e["code"] for e in v["field_errors"]])

        # QLoRA on SM70 also rejects BF16 (V100 QLoRA uses FP16).
        with self.assertRaises(ContractError) as qctx:
            compile_effective_config(
                "qlora", "cuda", backend="peft_bitsandbytes",
                environment=snap, now=1005.0,
                overrides={"dtype": "bfloat16"}, project_id=PID)
        self.assertIn("BF16_UNSUPPORTED_ON_SM70", [e["code"] for e in qctx.exception.field_errors])

    def test_bf16_unknown_capability_rejected_and_sm80_accepted(self):
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config({"max_steps": 4}, "cuda", backend="transformers_trl",
                                     overrides={"dtype": "bfloat16"})
        self.assertIn("BF16_HARDWARE_UNVERIFIED", [e["code"] for e in ctx.exception.field_errors])

        ok = compile_effective_config(
            {"max_steps": 4}, {"device_type": "cuda", "compute_capability": "8.0"},
            backend="transformers_trl", overrides={"dtype": "bfloat16", "seed": 0})
        self.assertIs(ok.config["SFTConfig"]["bf16"], True)
        self.assertIs(ok.config["SFTConfig"]["fp16"], False)
        self.assertEqual(ok.config["ModelLoading"]["dtype"], "bfloat16")

        v100_fp16 = compile_effective_config(
            {"max_steps": 4}, "V100", backend="transformers_trl", overrides={"dtype": "float16"})
        self.assertIs(v100_fp16.config["SFTConfig"]["fp16"], True)
        self.assertIs(v100_fp16.config["SFTConfig"]["bf16"], False)

    def test_cc_cannot_be_overridden_to_spoof_device_capability(self):
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config(
                {"max_steps": 4}, {"device_type": "cuda", "compute_capability": "7.0"},
                backend="transformers_trl",
                overrides={"dtype": "bfloat16", "compute_capability": "8.0"})
        self.assertIn(ctx.exception.code, ("COMPUTE_CAPABILITY_MISMATCH", "BF16_UNSUPPORTED_ON_SM70"))
        self.assertTrue(ctx.exception.field_errors)

    def test_cpu_dtype_mismatch_and_device_mismatch_no_silent_downgrade(self):
        for dt in ("float16", "bfloat16"):
            with self.subTest(dt=dt), self.assertRaises(ContractError) as ctx:
                compile_effective_config({"max_steps": 2}, "cpu",
                                         overrides={"dtype": dt}, backend="transformers_trl")
            self.assertIn("DTYPE_DEVICE_MISMATCH", [e["code"] for e in ctx.exception.field_errors])

        # CPU-only native backend requested on CUDA must reject, not switch backend or device.
        with self.assertRaises(ContractError) as bctx:
            compile_effective_config("lora_sft", "cuda", backend="native_trl_peft",
                                     overrides={"dtype": "float16"}, project_id=PID)
        self.assertTrue(bctx.exception.field_errors)
        # Non-quantized CUDA backend requested on CPU is fine; peft_bitsandbytes on CPU rejects.
        with self.assertRaises(ContractError):
            compile_effective_config("qlora", "cpu", backend="peft_bitsandbytes",
                                     overrides={"dtype": "float32", "load_quantization": "nf4",
                                                "adaptation_method": "qlora"},
                                     project_id=PID)

    def test_07a_snapshot_staleness_no_cuda_and_cross_project(self):
        # Fresh no-CUDA environment still compiles CPU config (HOLD is about execution, not CPU config invalidity).
        cpu_snap = make_no_cuda_snapshot()
        eff_cpu = compile_effective_config(
            {"max_steps": 2}, "cpu", backend="native_trl_peft", environment=cpu_snap, now=1005.0)
        self.assertEqual(eff_cpu.device["device_type"], "cpu")
        self.assertFalse(eff_cpu.runnable)

        # Explicit CUDA on observed no-CUDA environment rejects; never silently uses CPU.
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config({"max_steps": 2}, "cuda", backend="transformers_trl",
                                     environment=cpu_snap, now=1005.0)
        self.assertEqual(ctx.exception.code, "CUDA_DEVICE_UNAVAILABLE")

        # Stale snapshot: capability marked HOLD/stale blocker, stale GPU rows not trusted.
        snap = make_gpu_snapshot(cc=(8, 0))
        eff_stale = compile_effective_config(
            {"max_steps": 2, "dtype": "float16"}, "cuda", backend="transformers_trl",
            environment=snap, now=5000.0)
        self.assertIn("SNAPSHOT_STALE", eff_stale.blockers)
        self.assertFalse(eff_stale.environment["fresh"])
        self.assertFalse(eff_stale.runnable)

        with self.assertRaises(ContractError) as bf:
            compile_effective_config(
                {"max_steps": 2, "dtype": "bfloat16"}, "cuda", backend="transformers_trl",
                environment=snap, now=5000.0)
        self.assertIn("BF16_HARDWARE_UNVERIFIED", [e["code"] for e in bf.exception.field_errors])

        other = make_gpu_snapshot(pid=OTHER_PID)
        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 2}, "cuda", backend="transformers_trl",
                                     environment=other, project_id=PID, now=1005.0)


class RecipeDefinitionAndDropTests(unittest.TestCase):
    def test_builtin_recipe_required_params_and_non_training_max_new_tokens_accounted(self):
        recipe = teacher_assisted_lora()
        # max_steps / max_new_tokens have no schema default: never silently invent PR105's 256.
        with self.assertRaises(ContractError) as miss:
            compile_effective_config(recipe, "cpu", overrides={"max_steps": 4})
        self.assertIn("MISSING_REQUIRED_PARAMETER", [e["code"] for e in miss.exception.field_errors])
        with self.assertRaises(ContractError) as miss2:
            compile_effective_config(recipe, "cpu", overrides={"max_new_tokens": 32})
        self.assertIn("MISSING_REQUIRED_PARAMETER", [e["code"] for e in miss2.exception.field_errors])

        eff = compile_effective_config(
            recipe, "cpu", backend="transformers_trl",
            preset={"max_steps": 6, "max_new_tokens": 64},
            overrides={"rank": 12, "max_new_tokens": 128, "seed": 0})
        self.assertEqual(eff.parameters["rank"], 12)
        self.assertEqual(eff.parameters["max_steps"], 6)
        self.assertEqual(eff.parameters["seed"], 0)
        self.assertNotIn("max_new_tokens", eff.parameters)
        self.assertNotIn("max_new_tokens", eff.config.get("SFTConfig", {}))
        self.assertEqual(eff.non_training_parameters["max_new_tokens"], 128)
        self.assertEqual(eff.recipe_parameters["max_new_tokens"], 128)
        row = eff.trace["max_new_tokens"]
        self.assertEqual(row["actual"], 128)
        self.assertEqual(row["source"], "override")
        self.assertEqual(row["disposition"], "recipe_stage")
        self.assertTrue(row["stage_targets"])
        self.assertTrue(any("stage.generate" in t or "stage.score" in t for t in row["stage_targets"]))
        # seed=0 is bound in identity and non-training decode budget is bound too.
        eff_other = compile_effective_config(
            recipe, "cpu", backend="transformers_trl",
            preset={"max_steps": 6, "max_new_tokens": 64},
            overrides={"rank": 12, "max_new_tokens": 129, "seed": 0})
        self.assertNotEqual(eff.identity, eff_other.identity)
        self.assert_trace_ok(eff)

    def assert_trace_ok(self, eff):
        assert_trace_targets_resolve(self, eff)

    def test_unwired_recipe_parameter_and_unknown_override_rejected(self):
        base = loads(teacher_assisted_lora().canonical_json)
        base["parameters"]["orphan_knob"] = {"type": "integer", "default": 5, "minimum": 1}
        custom = RecipeDefinition.from_json(json.dumps(base, ensure_ascii=False, sort_keys=True,
                                                       separators=(",", ":")))
        with self.assertRaises(ContractError) as ctx:
            compile_effective_config(custom, "cpu", backend="transformers_trl",
                                     overrides={"max_steps": 3, "max_new_tokens": 16})
        codes = [e["code"] for e in ctx.exception.field_errors]
        self.assertTrue("UNCONSUMED_PARAMETER" in codes or "UNWIRED_PARAMETER" in codes, codes)

        with self.assertRaises(ContractError) as ctx2:
            compile_effective_config(teacher_assisted_lora(), "cpu",
                                     overrides={"max_steps": 3, "max_new_tokens": 16, "ghost": 1})
        self.assertIn("UNKNOWN_PARAMETER", [e["code"] for e in ctx2.exception.field_errors])

    def test_resolved_template_input_preserves_overrides_and_seed(self):
        rt = resolve_template("teacher-assisted-lora", {"rank": 16, "learning_rate": 2e-4, "max_steps": 9})
        eff = compile_effective_config(rt, "cpu", backend="native_trl_peft",
                                       overrides={"seed": 0, "rank": 24, "max_new_tokens": 96})
        self.assertEqual(eff.parameters["rank"], 24)
        self.assertEqual(eff.parameters["learning_rate"], 2e-4)
        self.assertEqual(eff.parameters["max_steps"], 9)
        self.assertEqual(eff.parameters["seed"], 0)
        self.assertEqual(eff.non_training_parameters["max_new_tokens"], 96)

    def test_forbidden_authority_fields_and_cross_project_rejected(self):
        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 2}, "cpu", overrides={"runnable": True})
        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 2}, "cpu", overrides={"execute": True})


class ResourceEstimateAndSpecialBackendTests(unittest.TestCase):
    def test_resource_estimate_memory_disk_steps_and_unknown_time(self):
        dev = {"device_type": "cuda", "compute_capability": "7.0",
               "total_memory_bytes": 16 * GIB, "free_memory_bytes": 14 * GIB}
        eff = compile_effective_config(
            {"rank": 16, "max_steps": 10, "max_length": 512, "gradient_accumulation_steps": 2,
             "dtype": "float16"}, dev, backend="transformers_trl",
            model={"parameter_count": 1_800_000_000, "hidden_size": 2048, "num_hidden_layers": 28,
                   "intermediate_size": 5504})
        est = eff.resource_estimate
        self.assertEqual(est["parameter_count"], 1_800_000_000)
        self.assertEqual(est["trainable_parameters_basis"], "shape_estimate")
        self.assertGreater(est["trainable_parameters"], 0)
        self.assertLess(est["trainable_parameters"], est["parameter_count"])
        self.assertEqual(est["memory_range_bytes"][0] <= est["memory_range_bytes"][1], True)
        self.assertGreater(est["weights_bytes"], 3 * GIB)
        self.assertEqual(est["planned_optimizer_steps"], 10)
        self.assertEqual(est["planned_micro_batches"], 20)
        self.assertTrue(est["estimate_not_peak_bound"])
        self.assertIsNone(est["time_seconds"])
        self.assertIsNone(est["time_range_seconds"])
        self.assertIn("basis", est)
        self.assertIs(est["fits_memory"], True)
        self.assertGreater(est["checkpoint_bytes"][0], 0)

        # Throughput never invented, but caller-supplied measured throughput yields a finite range.
        est_t = estimate_training_resources(
            eff.parameters, dev, model={"parameter_count": 1_800_000_000},
            throughput={"tokens_per_second_low": 1000, "tokens_per_second_high": 2000,
                        "source": "historical_receipt"})
        self.assertIsNotNone(est_t["time_range_seconds"])
        lo, hi = est_t["time_range_seconds"]
        self.assertTrue(0 < lo <= hi)

    def test_nf4_memory_lower_than_fp16_and_unverified_kernel_blocker(self):
        model = {"parameter_count": 7_000_000_000}
        fp16_eff = compile_effective_config(
            {"rank": 16, "max_steps": 4, "dtype": "float16"}, "V100", backend="transformers_trl",
            model=model)
        nf4_eff = compile_effective_config(
            "qlora", "V100", backend="peft_bitsandbytes", model=model, project_id=PID)
        self.assertEqual(nf4_eff.parameters["load_quantization"], "nf4")
        self.assertEqual(nf4_eff.config["ModelLoading"]["load_in_4bit"], True)
        self.assertLess(nf4_eff.resource_estimate["weights_bytes"],
                        fp16_eff.resource_estimate["weights_bytes"])
        self.assertTrue(any("4BIT" in b or "NF4" in b or "BITSANDBYTES" in b for b in nf4_eff.blockers))
        self.assertFalse(nf4_eff.runnable)

    def test_insufficient_memory_blocks_without_auto_quantizing_or_downcasting(self):
        tiny_dev = {"device_type": "cuda", "compute_capability": "7.0",
                    "total_memory_bytes": 4 * GIB, "free_memory_bytes": 2 * GIB}
        eff = compile_effective_config(
            {"rank": 16, "max_steps": 4, "dtype": "float16"}, tiny_dev,
            backend="transformers_trl", model={"parameter_count": 7_000_000_000})
        self.assertIs(eff.resource_estimate["fits_memory"], False)
        self.assertTrue(any("MEMORY" in b or "VRAM" in b for b in eff.blockers))
        # Never silently switched dtype or quantization to make it fit.
        self.assertEqual(eff.parameters["dtype"], "float16")
        self.assertEqual(eff.config["ModelLoading"]["quantization"], "none")

        full = compile_effective_config(
            {"learning_rate": 1e-4, "max_steps": 4}, "cpu",
            backend="transformers_trl", overrides={"adaptation_method": "full"},
            model={"parameter_count": 1_000_000})
        self.assertGreaterEqual(full.resource_estimate["memory_range_bytes"][0], 24 * 1_000_000)

    def test_hymt_native_profile_alpha_accumulation_and_seed_bounds(self):
        eff = compile_effective_config(
            {"rank": 16, "max_steps": 4, "profile": "1.8b", "targets": "attention"}, "V100",
            backend="hymt_hf", overrides={"learning_rate": 5e-5, "alpha": 40})
        self.assertEqual(eff.config["profile"], "1.8b")
        self.assertEqual(eff.config["rank"], 16)
        self.assertEqual(eff.config["alpha"], 40)
        self.assertEqual(eff.config["lr"], 5e-5)
        self.assertEqual(eff.config["steps"], 4)
        self.assertEqual(eff.config["accumulation"], 4)
        self.assertEqual(eff.config["targets"], "attention")
        self.assertEqual(eff.trace["learning_rate"]["targets"], ["lr"])
        assert_trace_targets_resolve(self, eff)

        # Derived alpha follows rank when alpha not explicit.
        derived = compile_effective_config(
            {"rank": 24, "max_steps": 4, "profile": "1.8b"}, "V100", backend="hymt_hf")
        self.assertEqual(derived.config["alpha"], 48)

        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 4, "profile": "1.8b",
                                      "gradient_accumulation_steps": 3}, "V100", backend="hymt_hf")
        # R6 06C Native HF loop preserves seed=0 (R41 fixed seed=0); negative seed still rejected.
        s0 = compile_effective_config({"max_steps": 4, "profile": "1.8b", "seed": 0}, "V100",
                                      backend="hymt_hf")
        self.assertEqual(s0.parameters["seed"], 0)
        self.assertEqual(s0.config["seed"], 0)
        with self.assertRaises(ContractError) as sctx:
            compile_effective_config({"max_steps": 4, "profile": "1.8b", "seed": -1}, "V100",
                                     backend="hymt_hf")
        self.assertIn("PARAMETER_OUT_OF_RANGE", [e["code"] for e in sctx.exception.field_errors])
        with self.assertRaises(ContractError):
            compile_effective_config({"max_steps": 4}, "V100", backend="hymt_hf")  # missing profile

    def test_hymt_r6_j_warm_start_extended_parameters_and_7b_nf4(self):
        from xmodel_ext.workflow.extension_sdk import verify_backend_consumption
        from xmodel_ext.workflow.hymt import parse_r41_hymt_settings
        import json
        from pathlib import Path

        r41 = json.loads(Path("docs/implementation/0.1.0/R6/r41.json").read_text(encoding="utf-8"))
        parsed = parse_r41_hymt_settings(r41["settings"], profile="1.8b", device="V100",
                                         project_id=PID)
        eff = parsed["effective_config"]
        self.assertEqual(eff.parameters["rank"], 32)
        self.assertEqual(eff.parameters["alpha"], 64)
        self.assertEqual(eff.parameters["seed"], 0)
        self.assertEqual(eff.parameters["targets"], "all")
        self.assertEqual(eff.parameters["per_direction_per_step"], 8)
        self.assertEqual(eff.parameters["gradient_accumulation_steps"], 16)
        self.assertEqual(eff.parameters["loss_weights"], {"zh-my": 0.75, "my-zh": 0.25})
        self.assertEqual(eff.parameters["warmup_steps"], 40)
        self.assertEqual(eff.parameters["end_lr"], 1e-6)
        self.assertEqual(eff.parameters["lr_scheduler_type"], "cosine")
        self.assertEqual(eff.parameters["max_grad_norm"], 1)
        self.assertEqual(eff.parameters["dropout"], 0.0)
        self.assertEqual(eff.parameters["weight_decay"], 0.0)
        self.assertEqual(parsed["adapter_mode"], "continue_J_weights_reset_optimizer")
        self.assertEqual(parsed["snapshot_steps"], [400, 800])
        self.assertFalse(eff.runnable)
        self.assertFalse(eff.training_authorized)
        assert_trace_targets_resolve(self, eff)
        rcpt = verify_backend_consumption(eff, native_config=eff.config)
        self.assertTrue(rcpt.consumption_verified)

        seven = compile_effective_config(
            {"rank": 32, "alpha": 64, "max_steps": 4, "profile": "1.8b"}, "V100",
            backend="hymt_hf", overrides={"target_modules": list(eff.config.get("target_modules") or
                                                                        ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                         "gate_proj", "up_proj", "down_proj"])})
        self.assertEqual(len(seven.parameters["target_modules"]), 7)
        self.assertNotIn("targets", seven.parameters)
        assert_trace_targets_resolve(self, seven)

        p7 = compile_effective_config({"profile": "7b", "max_steps": 2}, "V100", backend="hymt_hf")
        self.assertEqual(p7.route, "nf4-double-fp16-qlora")
        self.assertEqual(p7.parameters["load_quantization"], "nf4")
        self.assertEqual(p7.config["model_loading"]["load_quantization"], "nf4")
        self.assertFalse(p7.runnable)
        with self.assertRaises(ContractError):
            compile_effective_config({"profile": "7b", "max_steps": 2, "load_quantization": "none"},
                                     "V100", backend="hymt_hf")

        for bad in (
            {"max_steps": 4, "profile": "1.8b", "warmup_steps": 4},
            {"max_steps": 4, "profile": "1.8b", "loss_weights": {"zh-my": 1.5, "my-zh": -0.5}},
            {"max_steps": 4, "profile": "1.8b", "loss_weights": {"zh-my": 1.0}},
            {"max_steps": 4, "profile": "1.8b", "lr_scheduler_type": "constant", "end_lr": 1e-6},
            {"max_steps": 4, "profile": "1.8b", "per_direction_per_step": 4,
             "gradient_accumulation_steps": 6},
        ):
            with self.assertRaises(ContractError):
                compile_effective_config(bad, "V100", backend="hymt_hf")

    def test_hymt_aliases_and_extras_scoped_only_to_hymt_hf(self):
        scoped = {
            "peak_lr": 2e-5, "clip": 1, "decay": "cosine", "weight_decay": 0.01,
            "end_lr": 1e-6, "loss_weights": {"zh-my": 0.75, "my-zh": 0.25},
            "loss_weighting": "mean_of_sentence_means", "per_direction_per_step": 4,
            "micro_batch_size": 2, "max_supervised_tokens_per_microbatch": 128,
        }
        for key, val in scoped.items():
            for mode in ("plain", "overrides", "method"):
                with self.subTest(key=key, mode=mode):
                    if mode == "plain":
                        call = lambda: compile_effective_config(
                            {"max_steps": 4, key: val}, "cpu", backend="transformers_trl")
                    elif mode == "overrides":
                        call = lambda: compile_effective_config(
                            {"max_steps": 4}, "cpu", backend="transformers_trl",
                            overrides={key: val})
                    else:
                        call = lambda: compile_effective_config(
                            "lora_sft", "cpu", backend="transformers_trl", overrides={key: val})
                    with self.assertRaises(ContractError) as ctx:
                        call()
                    self.assertIn("UNKNOWN_PARAMETER",
                                  [e["code"] for e in ctx.exception.field_errors])
            # llama_factory must also remain UNKNOWN_PARAMETER (not silently consumed/mapped).
            with self.assertRaises(ContractError) as lctx:
                compile_effective_config({"max_steps": 4}, "cpu", backend="llama_factory",
                                         overrides={key: val})
            self.assertIn("UNKNOWN_PARAMETER", [e["code"] for e in lctx.exception.field_errors])

        # hymt_hf consumes the scoped aliases/extras in plain, method and envelope forms.
        eff = compile_effective_config(
            {"profile": "1.8b", "max_steps": 4, "peak_lr": 2e-5, "clip": 1, "decay": "cosine",
             "weight_decay": 0, "end_lr": 1e-6}, "V100", backend="hymt_hf")
        self.assertEqual(eff.parameters["learning_rate"], 2e-5)
        self.assertEqual(eff.parameters["max_grad_norm"], 1)
        self.assertEqual(eff.parameters["lr_scheduler_type"], "cosine")
        self.assertEqual(eff.parameters["weight_decay"], 0)

        eff_m = compile_effective_config(
            "lora_sft", "V100", backend="hymt_hf",
            overrides={"profile": "1.8b", "max_steps": 4, "peak_lr": 2e-5,
                       "weight_decay": 0, "warmup_steps": 1})
        self.assertEqual(eff_m.parameters["learning_rate"], 2e-5)
        self.assertEqual(eff_m.parameters["weight_decay"], 0)
        self.assertEqual(eff_m.parameters["warmup_steps"], 1)

        eff_e = compile_effective_config(
            {"recipe": {"profile": "1.8b", "max_steps": 4},
             "overrides": {"peak_lr": 3e-5, "clip": 2}}, "V100", backend="hymt_hf")
        self.assertEqual(eff_e.parameters["learning_rate"], 3e-5)
        self.assertEqual(eff_e.parameters["max_grad_norm"], 2)

        with self.assertRaises(ContractError) as cc:
            compile_effective_config(
                {"profile": "1.8b", "max_steps": 4, "learning_rate": 1e-4, "peak_lr": 2e-5},
                "V100", backend="hymt_hf")
        self.assertIn("AMBIGUOUS_PARAMETER", [e["code"] for e in cc.exception.field_errors])

    def test_llama_factory_yaml_projection_and_consumption(self):
        eff = compile_effective_config(
            {"rank": 16, "learning_rate": 1e-4, "max_steps": 8, "max_length": 512}, "V100",
            backend="llama_factory", overrides={"seed": 0, "dropout": 0.1})
        self.assertEqual(eff.config["stage"], "sft")
        self.assertEqual(eff.config["lora_rank"], 16)
        self.assertEqual(eff.config["cutoff_len"], 512)
        self.assertEqual(eff.config["seed"], 0)
        self.assertEqual(eff.config["fp16"], True)
        self.assertEqual(eff.config["bf16"], False)
        self.assertFalse(eff.runnable)
        self.assertTrue(eff.blockers)

        yaml_readback = json.loads(json.dumps(eff.config))
        rcpt = verify_backend_consumption(eff, native_config=yaml_readback, adapter_version="lf-test-1")
        self.assertTrue(rcpt.consumption_verified)
        self.assertEqual(rcpt.consumed_overrides["seed"], 0)
        self.assertEqual(rcpt.consumed_overrides["dropout"], 0.1)


class BackendConsumptionInterfaceTests(unittest.TestCase):
    def make_eff(self):
        return compile_effective_config(
            {"rank": 8, "learning_rate": 1e-4, "max_steps": 5}, "cpu",
            backend="transformers_trl", overrides={"rank": 16, "seed": 0, "learning_rate": 2e-4})

    def test_compile_does_not_claim_consumption_and_matching_readback_passes(self):
        eff = self.make_eff()
        self.assertFalse(eff.consumption_verified)
        self.assertNotIn("consumed_overrides", eff.to_dict())

        # Realistic SFTConfig readback contains extra native defaults: allowed, targets must match.
        native_cfg = {
            "SFTConfig": {**eff.config["SFTConfig"], "per_device_train_batch_size": 1, "report_to": []},
            "LoraConfig": {**eff.config["LoraConfig"], "task_type": "CAUSAL_LM"},
            "ModelLoading": dict(eff.config["ModelLoading"]),
        }
        rcpt = verify_backend_consumption(eff, native_config=native_cfg, adapter_version="trl-adapter-1")
        self.assertIsInstance(rcpt, BackendConsumptionReceipt)
        self.assertTrue(rcpt.all_consumed)
        self.assertTrue(rcpt.consumption_verified)
        self.assertEqual(rcpt.config_digest, eff.identity)
        self.assertEqual(rcpt.consumed_parameters["rank"], 16)
        self.assertEqual(rcpt.consumed_parameters["seed"], 0)
        self.assertEqual(rcpt.consumed_parameters["alpha"], 32)
        # Only verified explicit overrides appear in consumed_overrides; seed=0 kept.
        self.assertEqual(set(rcpt.consumed_overrides), {"rank", "seed", "learning_rate"})
        self.assertEqual(rcpt.consumed_overrides["seed"], 0)
        self.assertFalse(rcpt.runnable)
        self.assertFalse(rcpt.training_authorized)
        self.assertEqual(BackendConsumptionReceipt.from_dict(rcpt.to_dict()), rcpt)
        self.assertEqual(rcpt["consumed_overrides"]["seed"], 0)

    def test_dropped_or_mismatched_or_replayed_consumption_rejected(self):
        eff = self.make_eff()

        # Consumer drops an override (uses default learning_rate).
        bad_lr = copy.deepcopy(eff.config)
        bad_lr["SFTConfig"]["learning_rate"] = 1e-4
        with self.assertRaises(ConsumptionVerificationError) as c1:
            verify_backend_consumption(eff, native_config=bad_lr)
        self.assertIn("PARAMETER_CONSUMPTION_MISMATCH", [e["code"] for e in c1.exception.field_errors])
        self.assertIn("learning_rate", c1.exception.consumption_report["unconsumed"])

        # Consumer drops seed=0 / data_seed field entirely.
        missing_seed = copy.deepcopy(eff.config)
        del missing_seed["SFTConfig"]["data_seed"]
        with self.assertRaises(ConsumptionVerificationError) as c2:
            verify_backend_consumption(eff, native_config=missing_seed)
        self.assertIn("PARAMETER_NOT_CONSUMED", [e["code"] for e in c2.exception.field_errors])

        # Derived lora_alpha altered by backend is caught.
        bad_alpha = copy.deepcopy(eff.config)
        bad_alpha["LoraConfig"]["lora_alpha"] = 16
        with self.assertRaises(ConsumptionVerificationError):
            verify_backend_consumption(eff, native_config=bad_alpha)

        # Explicit consumed report missing one param -> PARAMETER_NOT_CONSUMED.
        flat = {name: val for name, val in eff.parameters.items()}
        del flat["max_steps"]
        with self.assertRaises(ConsumptionVerificationError) as c3:
            verify_backend_consumption(eff, witness=flat)
        self.assertIn("PARAMETER_NOT_CONSUMED", [e["code"] for e in c3.exception.field_errors])

        # Explicit report with unknown claimed parameter -> UNKNOWN_PARAMETER.
        with self.assertRaises(ConsumptionVerificationError) as c4:
            verify_backend_consumption(eff, witness={**eff.parameters, "surprise": 1})
        self.assertIn("UNKNOWN_PARAMETER", [e["code"] for e in c4.exception.field_errors])

        # Anti-replay: receipt/witness from another EffectiveConfig rejected.
        other = compile_effective_config({"rank": 32, "max_steps": 9}, "cpu",
                                         backend="transformers_trl")
        with self.assertRaises(ConsumptionVerificationError) as c5:
            verify_backend_consumption(eff, native_config=other.config, config_digest=other.identity)
        self.assertEqual(c5.exception.code, "CONSUMPTION_IDENTITY_MISMATCH")

        # Empty evidence never proves consumption.
        with self.assertRaises(ConsumptionVerificationError) as c6:
            verify_backend_consumption(eff)
        self.assertEqual(c6.exception.code, "CONSUMPTION_EVIDENCE_REQUIRED")

        # Non-finite witness value rejected rather than compared loosely.
        with self.assertRaises(ConsumptionVerificationError):
            verify_backend_consumption(eff, witness={**eff.parameters, "learning_rate": float("nan")})

    def test_consumer_hook_interface_and_adapter_key_mapping(self):
        eff = compile_effective_config(
            {"rank": 16, "max_steps": 5, "profile": "1.8b"}, "V100", backend="hymt_hf",
            overrides={"seed": 7, "learning_rate": 5e-5})

        class FakeHymtAdapter:
            backend = "hymt_hf"

            def inspect_consumption(self, effective_config):
                # Simulates native loop reading plan parameters into its local variables.
                assert effective_config.identity == eff.identity
                return {
                    "consumed_parameters": {
                        "rank": effective_config.parameters["rank"],
                        "alpha": effective_config.parameters["alpha"],
                        "lr": effective_config.parameters["learning_rate"],
                        "steps": effective_config.parameters["max_steps"],
                        "seed": effective_config.parameters["seed"],
                        "accumulation": effective_config.parameters["gradient_accumulation_steps"],
                        "max_length": effective_config.parameters["max_length"],
                        "targets": effective_config.parameters["targets"],
                        "dtype": effective_config.parameters["dtype"],
                        "load_quantization": effective_config.parameters["load_quantization"],
                    },
                    "config_digest": effective_config.identity,
                    "adapter_version": "fake-hymt-readback-v1",
                }

        rcpt = verify_backend_consumption(eff, consumer=FakeHymtAdapter())
        self.assertTrue(rcpt.consumption_verified)
        self.assertEqual(rcpt.adapter_version, "fake-hymt-readback-v1")
        self.assertEqual(rcpt.consumed_parameters["learning_rate"], 5e-5)
        self.assertEqual(rcpt.consumed_parameters["max_steps"], 5)


class EffectiveConfigHardeningTests(unittest.TestCase):
    def test_conflicting_keyword_and_override_device_backend_rejected(self):
        with self.assertRaises(ContractError) as c1:
            compile_effective_config({"max_steps": 2}, "cpu", backend="transformers_trl",
                                     overrides={"device": "cuda"})
        self.assertIn("DEVICE_MISMATCH", [e["code"] for e in c1.exception.field_errors])

        with self.assertRaises(ContractError) as c2:
            compile_effective_config({"max_steps": 2}, "cpu", backend="transformers_trl",
                                     overrides={"backend": "native_hf"})
        self.assertEqual(c2.exception.code, "AMBIGUOUS_PARAMETER")

    def test_environment_capability_digest_and_model_bind_identity_display_name_excluded(self):
        s1 = make_gpu_snapshot(cc=(7, 0), gpu_name="V100 slot A")
        s2 = make_gpu_snapshot(cc=(7, 0), gpu_name="Renamed label B")
        s80 = make_gpu_snapshot(cc=(8, 0), gpu_name="A100 slot")
        kw = dict(backend="transformers_trl", now=1005.0, overrides={"dtype": "float16", "seed": 0},
                  preset={"max_steps": 3})
        e1 = compile_effective_config({"max_steps": 3}, "cuda", environment=s1, **kw)
        e2 = compile_effective_config({"max_steps": 3}, "cuda", environment=s2, **kw)
        e80 = compile_effective_config({"max_steps": 3}, "cuda", environment=s80, **kw)
        self.assertEqual(e1.identity, e2.identity)  # display names excluded (L2)
        self.assertNotEqual(e1.identity, e80.identity)  # environment capability contract bound (L2)

        m1 = compile_effective_config({"max_steps": 3}, "cuda", environment=s1, **kw,
                                      model={"parameter_count": 1_800_000_000, "content_digest": "c" * 64})
        m2 = compile_effective_config({"max_steps": 3}, "cuda", environment=s1, **kw,
                                      model={"parameter_count": 1_800_000_000, "content_digest": "d" * 64})
        self.assertNotEqual(m1.identity, m2.identity)

    def test_forged_authority_or_consumption_flags_rejected_on_roundtrip(self):
        eff = compile_effective_config({"max_steps": 2}, "cpu", overrides={"seed": 0})
        for field, val in (("runnable", True), ("training_authorized", True),
                           ("consumption_verified", True), ("config_valid", False)):
            with self.subTest(field=field), self.assertRaises(ContractError):
                EffectiveConfig.from_dict({**eff.to_dict(), field: val})

    def test_envelope_method_dict_and_backend_options_inputs(self):
        mr = new_method_revision(PID, "lora_sft", 1)
        direct = compile_effective_config(mr, "cpu", preset={"rank": 16}, overrides={"seed": 0})
        via_env = compile_effective_config({
            "method_revision": mr.to_dict(), "preset": {"rank": 16}, "overrides": {"seed": 0},
        }, "cpu")
        self.assertEqual(direct.identity, via_env.identity)
        self.assertEqual(direct.overrides, {"seed": 0})

        hymt = compile_effective_config({"max_steps": 4}, "V100", backend="hymt_hf",
                                        backend_options={"profile": "1.8b"})
        self.assertEqual(hymt.config["profile"], "1.8b")
        self.assertIn("profile", hymt.trace)

    def test_forged_consumed_overrides_and_data_seed_mismatch_rejected(self):
        eff = compile_effective_config({"rank": 8, "max_steps": 4}, "cpu",
                                       backend="transformers_trl", overrides={"seed": 0})
        # Witness honestly reports consumed params, but tries to claim extra consumed_overrides not verified.
        bad_env = {
            "consumed_parameters": dict(eff.parameters),
            "consumed_overrides": {"rank": 8},  # rank was NOT an explicit override
            "config_digest": eff.identity,
        }
        with self.assertRaises(ConsumptionVerificationError) as ctx:
            verify_backend_consumption(eff, witness=bad_env)
        self.assertIn("UNCONSUMED_PARAMETER", [e["code"] for e in ctx.exception.field_errors])

        altered_ds = copy.deepcopy(eff.config)
        altered_ds["SFTConfig"]["data_seed"] = 99
        with self.assertRaises(ConsumptionVerificationError) as c2:
            verify_backend_consumption(eff, native_config=altered_ds)
        self.assertIn("PARAMETER_CONSUMPTION_MISMATCH", [e["code"] for e in c2.exception.field_errors])

    def test_multi_target_dtype_verified_in_native_config_and_witness(self):
        eff = compile_effective_config({"max_steps": 4}, "V100", backend="transformers_trl",
                                       overrides={"dtype": "float16", "seed": 0})
        self.assertEqual(set(eff.trace["dtype"]["targets"]),
                         {"ModelLoading.dtype", "SFTConfig.fp16", "SFTConfig.bf16"})
        rcpt = verify_backend_consumption(eff, native_config=eff.config)
        self.assertTrue(rcpt.all_consumed)
        self.assertIn("dtype", rcpt.consumed_parameters)

        bad_loading = copy.deepcopy(eff.config)
        bad_loading["ModelLoading"]["dtype"] = "bfloat16"
        with self.assertRaises(ConsumptionVerificationError):
            verify_backend_consumption(eff, native_config=bad_loading)

    def test_backend_consumption_spec_and_protocol(self):
        from xmodel_ext.workflow.extension_sdk import BackendConsumptionSpec, EffectiveConfigConsumer
        spec = BackendConsumptionSpec("demo", {"learning_rate": "lr"})
        self.assertEqual(BackendConsumptionSpec.from_dict(spec.to_dict()), spec)
        self.assertEqual(spec.parameter_keys["learning_rate"], ["lr"])

        class C:
            def inspect_consumption(self, effective_config):
                return dict(effective_config.parameters)

        self.assertIsInstance(C(), EffectiveConfigConsumer)

    def test_method_default_routes_and_preset_backend_fit(self):
        # full_sft default route compiles to TRL SFTConfig without LoraConfig and verifies consumption.
        full = compile_effective_config("full_sft", "cpu", project_id=PID)
        self.assertNotIn("LoraConfig", full.config)
        self.assertEqual(full.route, "trl-full-sft-cpu-fp32-v1")
        self.assertTrue(verify_backend_consumption(full, native_config=full.config).all_consumed)

        # cosine/warmup preset is rejected on fixed-schedule native_trl_peft, compiles on generic TRL.
        with self.assertRaises(ContractError) as w:
            compile_effective_config("lora_sft", "cpu", preset="lora_sft_cosine_warmup", project_id=PID)
        self.assertIn("UNCONSUMED_PARAMETER", [e["code"] for e in w.exception.field_errors])
        cos = compile_effective_config("lora_sft", "cpu", preset="lora_sft_cosine_warmup",
                                       backend="transformers_trl", project_id=PID)
        self.assertEqual(cos.config["SFTConfig"]["lr_scheduler_type"], "cosine")
        self.assertEqual(cos.config["SFTConfig"]["warmup_ratio"], 0.03)

        # QLoRA preset consumes weight_bits=4 explicitly and rejects weight_bits=8 under NF4.
        q = compile_effective_config("qlora", "V100", preset="qlora_nf4_candidate", project_id=PID)
        self.assertEqual(q.config["ModelLoading"]["weight_bits"], 4)
        self.assertEqual(q.parameters["weight_bits"], 4)
        self.assertFalse(q.runnable)
        with self.assertRaises(ContractError) as qe:
            compile_effective_config("qlora", "V100", preset="qlora_nf4_candidate",
                                     overrides={"weight_bits": 8}, project_id=PID)
        self.assertIn("NF4_WEIGHT_BITS_MISMATCH", [e["code"] for e in qe.exception.field_errors])

        # GKD native defaults consume kd_weight=1.0 / top_p=1.0 / top_k=0; override rejected.
        g = compile_effective_config("gkd", "cpu", project_id=PID)
        self.assertEqual(g.config["Spec"]["kd_weight"], 1.0)
        self.assertEqual(g.config["DistillationConfig"]["top_p"], 1.0)
        self.assertTrue(verify_backend_consumption(g, native_config=g.config).all_consumed)
        with self.assertRaises(ContractError):
            compile_effective_config("gkd", "cpu", overrides={"kd_weight": 0.5}, project_id=PID)


if __name__ == "__main__":
    unittest.main()
