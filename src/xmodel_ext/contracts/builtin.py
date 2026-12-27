from dataclasses import replace

from .legacy import digest, loads
from .recipe import RecipeDefinition


def template_from_r41(r41, *, project_id="default", title=None, method_ref=None,
                      protocol=None, parent=None, budget_mode=None):
    """Enriched R41 template mapping (frozen topology + full params/J/snapshots metadata).

    Delegates to ``workflow.r41_preference.template_from_r41`` lazily to avoid module
    cycles while keeping installed-package callers independent of repository docs/.
    """
    from ..workflow.r41_preference import template_from_r41 as _enriched_template_from_r41
    kw = {}
    if budget_mode is not None:
        kw["budget_mode"] = budget_mode
    return _enriched_template_from_r41(
        r41, project_id=project_id, title=title, method_ref=method_ref,
        protocol=protocol, parent=parent, **kw)

# Exact frozen design witness; validated contracts are not execution admission.
BUILTIN_TEACHER_LORA_JSON = "{\n  \"schema_version\": 1,\n  \"recipe_id\": \"teacher-assisted-lora\",\n  \"revision\": \"1.1.0\",\n  \"status\": \"DESIGN_EXAMPLE_NOT_EXECUTABLE\",\n  \"title\": \"教师辅助领域 LoRA 特化\",\n  \"objective\": \"domain_specialization\",\n  \"method_refs\": [\n    \"R01\",\n    \"R02\"\n  ],\n  \"inputs\": {\n    \"teacher\": {\n      \"type\": \"ModelRef\",\n      \"role\": \"teacher\"\n    },\n    \"student\": {\n      \"type\": \"ModelRef\",\n      \"role\": \"student\"\n    },\n    \"fit\": {\n      \"type\": \"DatasetManifest\",\n      \"role\": \"FIT\",\n      \"view\": \"FIT_SOURCE_MANIFEST\"\n    },\n    \"dev\": {\n      \"type\": \"DatasetManifest\",\n      \"role\": \"DEV_SELECTION\",\n      \"view\": \"DEV_SELECTION_EVAL_ONLY\"\n    },\n    \"evaluation_protocol\": {\n      \"type\": \"EvaluationProtocol\"\n    },\n    \"selection\": {\n      \"type\": \"SelectionReceipt\"\n    }\n  },\n  \"parameters\": {\n    \"rank\": {\n      \"type\": \"integer\",\n      \"default\": 8,\n      \"minimum\": 1,\n      \"maximum\": 64\n    },\n    \"learning_rate\": {\n      \"type\": \"number\",\n      \"default\": 0.0001,\n      \"exclusiveMinimum\": 0\n    },\n    \"max_steps\": {\n      \"type\": \"integer\",\n      \"minimum\": 1,\n      \"required\": true\n    },\n    \"max_new_tokens\": {\n      \"type\": \"integer\",\n      \"minimum\": 1,\n      \"required\": true\n    }\n  },\n  \"stages\": [\n    {\n      \"id\": \"baseline\",\n      \"capability\": \"evaluation.generate_score\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"model\": \"input.student\",\n        \"data\": \"input.dev\",\n        \"protocol\": \"input.evaluation_protocol\"\n      },\n      \"outputs\": {\n        \"report\": \"EvaluationReport\"\n      },\n      \"parameters\": {\n        \"max_new_tokens\": \"param.max_new_tokens\"\n      }\n    },\n    {\n      \"id\": \"teacher_baseline\",\n      \"capability\": \"evaluation.generate_score\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"model\": \"input.teacher\",\n        \"data\": \"input.dev\",\n        \"protocol\": \"input.evaluation_protocol\"\n      },\n      \"outputs\": {\n        \"report\": \"EvaluationReport\"\n      },\n      \"parameters\": {\n        \"max_new_tokens\": \"param.max_new_tokens\"\n      }\n    },\n    {\n      \"id\": \"teacher_qualify\",\n      \"capability\": \"evaluation.teacher_qualification\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"teacher\": \"stage.teacher_baseline.report\",\n        \"baseline\": \"stage.baseline.report\",\n        \"protocol\": \"input.evaluation_protocol\",\n        \"selection\": \"input.selection\"\n      },\n      \"outputs\": {\n        \"qualification\": \"TeacherQualificationReceipt\"\n      }\n    },\n    {\n      \"id\": \"generate\",\n      \"capability\": \"generation.teacher_response\",\n      \"tool_group\": \"GEN\",\n      \"inputs\": {\n        \"teacher\": \"input.teacher\",\n        \"fit\": \"input.fit\",\n        \"qualification\": \"stage.teacher_qualify.qualification\"\n      },\n      \"outputs\": {\n        \"raw\": \"GeneratedDataset\"\n      },\n      \"parameters\": {\n        \"max_new_tokens\": \"param.max_new_tokens\"\n      },\n      \"input_view\": {\n        \"fit\": \"FIT_PROMPTS_ONLY\"\n      }\n    },\n    {\n      \"id\": \"match\",\n      \"capability\": \"data.match_supervision\",\n      \"tool_group\": \"DATA\",\n      \"inputs\": {\n        \"raw\": \"stage.generate.raw\",\n        \"fit\": \"input.fit\",\n        \"protocol\": \"input.evaluation_protocol\"\n      },\n      \"outputs\": {\n        \"reference\": \"DatasetManifest\",\n        \"teacher\": \"DatasetManifest\",\n        \"budget\": \"MatchedBudgetPlan\"\n      }\n    },\n    {\n      \"id\": \"reference_sft\",\n      \"capability\": \"training.lora_sft\",\n      \"tool_group\": \"SFT\",\n      \"inputs\": {\n        \"student\": \"input.student\",\n        \"data\": \"stage.match.reference\",\n        \"budget\": \"stage.match.budget\"\n      },\n      \"outputs\": {\n        \"model\": \"ModelArtifact\",\n        \"receipt\": \"TrainingReceipt\"\n      },\n      \"parameters\": {\n        \"rank\": \"param.rank\",\n        \"learning_rate\": \"param.learning_rate\",\n        \"max_steps\": \"param.max_steps\"\n      }\n    },\n    {\n      \"id\": \"teacher_sft\",\n      \"capability\": \"training.lora_sft\",\n      \"tool_group\": \"SFT\",\n      \"inputs\": {\n        \"student\": \"input.student\",\n        \"data\": \"stage.match.teacher\",\n        \"budget\": \"stage.match.budget\"\n      },\n      \"outputs\": {\n        \"model\": \"ModelArtifact\",\n        \"receipt\": \"TrainingReceipt\"\n      },\n      \"parameters\": {\n        \"rank\": \"param.rank\",\n        \"learning_rate\": \"param.learning_rate\",\n        \"max_steps\": \"param.max_steps\"\n      }\n    },\n    {\n      \"id\": \"score_reference\",\n      \"capability\": \"evaluation.generate_score\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"model\": \"stage.reference_sft.model\",\n        \"data\": \"input.dev\",\n        \"protocol\": \"input.evaluation_protocol\"\n      },\n      \"outputs\": {\n        \"report\": \"EvaluationReport\"\n      },\n      \"parameters\": {\n        \"max_new_tokens\": \"param.max_new_tokens\"\n      }\n    },\n    {\n      \"id\": \"score_teacher\",\n      \"capability\": \"evaluation.generate_score\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"model\": \"stage.teacher_sft.model\",\n        \"data\": \"input.dev\",\n        \"protocol\": \"input.evaluation_protocol\"\n      },\n      \"outputs\": {\n        \"report\": \"EvaluationReport\"\n      },\n      \"parameters\": {\n        \"max_new_tokens\": \"param.max_new_tokens\"\n      }\n    },\n    {\n      \"id\": \"compare\",\n      \"capability\": \"evaluation.compare\",\n      \"tool_group\": \"METRIC\",\n      \"inputs\": {\n        \"base\": \"stage.baseline.report\",\n        \"teacher\": \"stage.teacher_baseline.report\",\n        \"reference\": \"stage.score_reference.report\",\n        \"candidate\": \"stage.score_teacher.report\",\n        \"reference_training\": \"stage.reference_sft.receipt\",\n        \"candidate_training\": \"stage.teacher_sft.receipt\",\n        \"budget\": \"stage.match.budget\"\n      },\n      \"outputs\": {\n        \"report\": \"ComparisonReport\"\n      }\n    },\n    {\n      \"id\": \"export\",\n      \"capability\": \"model.export_reload\",\n      \"tool_group\": \"SFT\",\n      \"inputs\": {\n        \"model\": \"stage.teacher_sft.model\",\n        \"comparison\": \"stage.compare.report\"\n      },\n      \"outputs\": {\n        \"artifact\": \"ModelArtifact\",\n        \"receipt\": \"ExportReceipt\"\n      }\n    }\n  ],\n  \"execution\": {\n    \"gpu_policy\": \"serial_resource_admission\",\n    \"acquisition_policy\": \"NEVER\",\n    \"on_error\": \"stop_affected_dependents\",\n    \"approval\": \"explicit_run\",\n    \"resume\": \"verified_stage_or_native_checkpoint\"\n  },\n  \"notes\": [\n    \"Design only, capability IDs/port schemas proposed. Qualification receipt and FIT prompt view are enforced at runtime, not caller-supplied claims. Model evaluation accepts ModelRef or ModelArtifact.\",\n    \"Matched FIT source groups and budgets before either arm; teacher qualification gates generation. Final independent EVAL/RETENTION outside DEV recipe.\",\n    \"Export research candidate, not release or adoption.\"\n  ]\n}\n"

def teacher_assisted_lora():
    return RecipeDefinition.from_json(BUILTIN_TEACHER_LORA_JSON)


# Frozen R41.1 planning fixture (canonical JSON of docs/implementation/0.1.0/R6/r41.json).
# Embedded so installed packages do not need the repository docs/ tree at replay time.
# PLANNING_FIXTURE_ONLY: compile and CPU gate replay only, never training admission.
BUILTIN_R41_JSON = "{\"arms\":[{\"condition\":\"B1_and_C_smoke\",\"history_draws_per_direction\":6400,\"id\":\"C0\",\"min_mobile_rows_per_direction\":800,\"mobile_draws_per_direction\":0,\"mobile_percent\":0},{\"condition\":\"B1_and_C_smoke\",\"history_draws_per_direction\":4800,\"id\":\"C25\",\"min_mobile_rows_per_direction\":800,\"mobile_draws_per_direction\":1600,\"mobile_percent\":25},{\"condition\":\"C25_safe_and_capacity_sufficient\",\"history_draws_per_direction\":3200,\"id\":\"C50\",\"min_mobile_rows_per_direction\":1600,\"mobile_draws_per_direction\":3200,\"mobile_percent\":50}],\"autostart\":false,\"base\":\"J@3200\",\"case_assumptions\":\"B1 verified, sufficient history, C25 safe when executed, repeat cap 2\",\"cases\":[{\"arms\":[],\"min_per_direction\":799},{\"arms\":[\"C0\",\"C25\"],\"min_per_direction\":800},{\"arms\":[\"C0\",\"C25\"],\"min_per_direction\":1599},{\"arms\":[\"C0\",\"C25\",\"C50\"],\"min_per_direction\":1600}],\"excluded\":[\"holdout\",\"test\",\"paid_api\",\"7B_bulk_teacher\",\"30B_bulk_teacher\",\"reasoning_traces\",\"logits_kd\"],\"hardware\":\"V100-16GB\",\"id\":\"Hy-MT3-1.8B-R41.1\",\"max_concurrent_gpu_jobs\":1,\"nodes\":[{\"depends_on\":[],\"id\":\"A1\",\"join\":\"all_success\",\"scope\":\"batch_equivalence\"},{\"depends_on\":[\"A1\"],\"id\":\"A2\",\"join\":\"all_success\",\"scope\":\"7t_mobile_dev_only\"},{\"depends_on\":[],\"id\":\"B1\",\"join\":\"all_success\",\"scope\":\"independently_admitted_fit\"},{\"depends_on\":[\"B1\"],\"id\":\"C_smoke\",\"join\":\"all_success\",\"scope\":\"verify_J_reload_masks_and_resume\"},{\"depends_on\":[\"C_smoke\"],\"id\":\"C0\",\"join\":\"all_success\",\"scope\":\"matched_history_control\"},{\"depends_on\":[\"C0\"],\"id\":\"C25\",\"join\":\"all_success\",\"scope\":\"matched_mobile_mix\"},{\"depends_on\":[\"C25\"],\"id\":\"C50\",\"join\":\"all_success\",\"scope\":\"conditional_dose\"},{\"depends_on\":[\"C25\",\"A1\",\"C50\"],\"id\":\"C_select\",\"join\":\"success_or_explicit_policy_skip\",\"scope\":\"J_or_safe_winner_include_C50_if_run\"},{\"depends_on\":[\"C_select\"],\"id\":\"D1\",\"join\":\"all_success\",\"scope\":\"mine_fit_only_and_review\"},{\"depends_on\":[\"D1\"],\"id\":\"D2\",\"join\":\"all_success\",\"scope\":\"chosen_only_SFT_vs_CPO_then_optional_SimPO\"},{\"depends_on\":[\"C_select\",\"D2\"],\"id\":\"E1\",\"join\":\"success_or_explicit_policy_skip\",\"scope\":\"confirm_winner_include_D2_if_eligible\"},{\"depends_on\":[\"E1\"],\"id\":\"E2\",\"join\":\"all_success\",\"scope\":\"merge_and_q4_regression\"}],\"paused\":[\"LR2@200/3200\"],\"settings\":{\"adapter\":\"continue_J_weights_reset_optimizer\",\"alpha\":64,\"clip\":1,\"decay\":\"cosine\",\"dropout\":0,\"dtype\":\"fp16\",\"end_lr\":1e-06,\"loss_weights\":{\"my-zh\":0.25,\"zh-my\":0.75},\"peak_lr\":1e-05,\"per_direction_per_step\":8,\"projections\":7,\"rank\":32,\"seed\":0,\"snapshots\":[400,800],\"steps\":800,\"warmup_steps\":40,\"weight_decay\":0},\"source_commit\":\"893e3f88085fa8cdd45cc47e070bcea706508cb7\",\"status\":\"PLANNING_FIXTURE_ONLY\",\"training_admitted\":false}"


def builtin_r41_fixture():
    """Return a fresh canonical R41.1 fixture dict identical to frozen docs r41.json.

    Each call parses the embedded canonical JSON anew, so callers can never mutate
    the shared builtin constant or another caller's fixture.
    """
    return loads(BUILTIN_R41_JSON)


def builtin_r41_template(project_id="default", *, title=None, method_ref=None, protocol=None, parent=None,
                         budget_mode="engineering_preview"):
    """Build the non-admitted R41 TemplateRevision from the builtin canonical fixture.

    Frozen topology (12 nodes, slots, depends_on, C50/C_select and D2/E1 joins,
    conditions and execution policy) and status come verbatim from R41. Parameters
    and node mappings add full R41/D2 hyperparameter refs, snapshots/adapter
    non-training declarations and J@3200/settings metadata via enriched
    ``template_from_r41``. Default official path uses small engineering C budget
    (max_steps=4, warmup_steps=1) and never auto-executes; ``budget_mode=
    'frozen_research_preview'`` explicitly previews the 800-step research budget
    with autostart/runnable/training_authorized still False.
    """
    fixture = builtin_r41_fixture()
    base = template_from_r41(
        fixture, project_id=project_id, title=title,
        method_ref=method_ref, protocol=protocol, parent=parent,
        budget_mode=budget_mode,
    )
    settings = fixture["settings"]
    steps = settings["steps"]
    per_step = settings["per_direction_per_step"]
    d2_base_node = next(n for n in base.nodes if n["id"] == "D2")
    d2_param_refs = {
        k: v[6:] for k, v in d2_base_node["parameters"].items()
        if isinstance(v, str) and v.startswith("param.")
    }
    metadata = {
        **base.metadata,
        "fixture_digest": digest(fixture),
        "base": fixture["base"],
        "adapter": settings["adapter"],
        "paused": list(fixture["paused"]),
        "auto_resume_paused": False,
        "training_admitted": False,
        "hardware": fixture["hardware"],
        "max_concurrent_gpu_jobs": fixture["max_concurrent_gpu_jobs"],
        "source_commit": fixture["source_commit"],
        "settings": dict(settings),
        "arms": [dict(a) for a in fixture["arms"]],
        "cases": [dict(c) for c in fixture["cases"]],
        "case_assumptions": fixture["case_assumptions"],
        "sampling_pool": {
            "per_direction_per_step": per_step,
            "steps": steps,
            "total_draws_per_direction": steps * per_step,
            "snapshots": list(settings["snapshots"]),
            "loss_weights": dict(settings["loss_weights"]),
            "snapshot_400_rule": "severe_regression_only",
            "batch_equivalence_samples": 100,
            "c_smoke_steps": 4,
            "c_smoke_isolated_output": True,
            "c_smoke_in_selection": False,
            "independent_fit_admission": True,
            "history_pool_mutex": True,
            "scenario_family_isolation": True,
            "repeat_cap_per_item_per_arm": 2,
            "capacity_rule": "min_qualified_mobile_rows_across_two_directions",
            "zero_update_control_from_j": True,
            "arms_independent_from_j": True,
            "retain_j_on_no_gain": True,
            "auto_extend_steps": False,
        },
        "selection_semantics": {
            "c_select": {
                "reference_input": "A1.report",
                "candidate_inputs": ["C25.report", "C50.report"],
                "conditional_candidates": ["C50"],
                # P1-03: C0 is the matched history-only control (L2 R41.1 "C25 对照 C0 估计数据增益").
                # It is consumed for attribution only and is never a candidate.
                "control_inputs": ["C0.report"],
                "comparison_only": ["C0"],
                "retained_baseline": "J@3200",
                "rule": "J_or_safe_winner_include_C50_if_run",
                "attributions": [
                    {"label": "data_gain", "candidate": "C25", "control": "C0",
                     "meaning": "data-increment gain of the mobile mix over the matched history-only control"},
                    {"label": "net_gain", "candidate": "C25", "baseline": "J@3200",
                     "meaning": "net gain against the retained J baseline evaluated by A1"},
                    {"label": "dose_gain", "candidate": "C50", "control": "C25",
                     "meaning": "conditional further-training gain, only when C50 ran"},
                ],
            },
            "e1": {
                "reference_input": "C_select.decision",
                "candidate_input": "D2.report",
                "conditional_candidates": ["D2"],
                "rule": "confirm_winner_include_D2_if_eligible",
            },
        },
        "error_samples": {
            "d1": {
                "node": "D1",
                "scope": "mine_fit_only_and_review",
                "source_role": "FIT",
                "separate_fit_only": True,
                "dev_replay_forbidden": True,
                "fit_max_per_direction": 1000,
                "blind_review_required": True,
                "target_pairs_per_direction": 256,
                "pair_port_type": "PreferenceView",
                "parameter_refs": {
                    "max_fit_per_direction": "d1_max_fit_per_direction",
                    "target_pairs_per_direction": "d1_target_pairs_per_direction",
                },
            },
            "d2": {
                "node": "D2",
                "scope": "chosen_only_SFT_vs_CPO_then_optional_SimPO",
                "methods": ["chosen_only_sft", "cpo"],
                "optional_simpo": True,
                "same_sample_order": True,
                "effective_batch_size": 8,
                "steps": 64,
                "model_input": "input.base",
                "parameter_refs": d2_param_refs,
                "additional_parameter_refs": {
                    k: v for k, v in d2_param_refs.items()
                    if k not in ("effective_batch_size", "preference_steps")
                },
            },
        },
        "q4": {
            "node": "E2",
            "scope": "merge_and_q4_regression",
            "format": "Q4",
            "independent_regression": True,
            "upstream_selection_node": "E1",
            "receipt_type": "QuantizationReceipt",
            "artifact_type": "ModelArtifact",
            "evidence_class": "engineering_regression_only",
            "is_ac09_product_support": False,
            "adoption_policy": "HUMAN_DECISION_ONLY",
        },
    }
    metadata["non_training_parameters"] = {
        "snapshots": list(settings["snapshots"]), "adapter": settings["adapter"],
    }
    return replace(base, metadata=metadata)
