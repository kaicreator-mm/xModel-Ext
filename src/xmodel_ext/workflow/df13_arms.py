"""DF13 bounded native matched-arms experiment harness: plan, ledger, CLI.

Two arms share one student, tokenizer, seed and training controls under
matched actual token/update budgets:

- reference arm: the original FIT rows in canonical file order;
- teacher arm: a registered deterministic quality screen plus family-aware
  composition over the SAME fit source only (whole-scenario row subset).

Arm construction never reads DEV_SELECTION, RETENTION or the sealed
INDEPENDENT_EVAL file and never dispatches a teacher. Scoring keeps DEV and
RETENTION separate; persisted artifacts strip raw reference/output text.
Engineering candidates only: no blind-scientific claim, adoption stays
NOT_DETERMINED, negative and incomparable results are retained.

DF14 consumption link (optional, actual runs only): after a real
compare_data_arms result, `run` may publish identity-preserving registry
aliases of the two trained arm datasets plus the composition control
(existing DatasetRegistry typed FIT versions; content-addressed parquet;
pool/baseline/candidate/control share exact parent ancestry) and record ONE
data experience. Exact schema consumed by the UI:

- typed_versions rows: pool name "df13-fit-pool" (provenance IMPORT,
  receipt_digests = [fit source digest, composition report id, comparison
  report id, next-fit demand digest]), children "df13-baseline-arm",
  "df13-candidate-arm", "df13-composition-control" (provenance DERIVED,
  parent = pool version, receipt_digests = [comparison report id,
  next-fit demand digest]); tags ["df13", "arm:<reference|teacher|
  composition-control>", "<plan id>"].
- typed_experiences row: {experience_id, project, method="df13_matched_arms",
  outcome "SCOPED_SUCCESS" if comparable else "NEGATIVE", condition
  (embeds baseline_adapter=<artifact digest>, candidate_adapter=<artifact
  digest>, plan=<plan id>), lesson, evidence_digest = comparison report id,
  versions = [pool, baseline, candidate, control], runnable=false,
  training_authorized=false}.

The link is produced only by an actual approved run on real receipts;
preflight and dry-run never create it and never touch the GPU.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import argparse
import hashlib
import os
import sys
import uuid

from ..contracts import (DIRECTIONS, ModelRef, MatchedBudgetPlan, canonical,
                         digest, require, record_identity)
from ..contracts.legacy import read_json
from ..data.inventory import DataView, import_jsonl, role_view
from ..data.processing import import_rows, select
from ..data.registry import DatasetRegistry
from .gpu_slot import guarded
from ..adapters.training import TrainingSpec, prompt_completion_ids, _files, trainable_layout_digest
from ..evaluation.directional import protocol_for, score
from ..evaluation.data_evolution import compare_data_arms
from ..evaluation.lab import evaluation_summary

VERSION = "df13-matched-arms-v1"
RENDERER = "plain-supervision-v1"
SEALED_ROLE = "INDEPENDENT_EVAL"
SEALED_FILE = "independent_eval.candidate.jsonl"
PILOT_FILES = {"FIT": "fit.candidate.jsonl", "DEV_SELECTION": "dev_selection.candidate.jsonl",
               "RETENTION": "retention.candidate.jsonl"}
FIT_FIELDS = ("id", "group", "role", "origin", "direction", "source", "target")
LORA_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ARM_VIEWS = {"reference": "FIT_MATCHED_REFERENCE", "teacher": "FIT_MATCHED_TEACHER"}
ROUTE_SUFFIX = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}


def train_route(dtype):
    require(dtype in ROUTE_SUFFIX, "unsupported dtype")
    return "trl-peft-cuda-" + ROUTE_SUFFIX[dtype] + "-v1"


def render_prompt(row):
    """Plain-supervision renderer shared by planning, training and scoring."""
    require(row["direction"] in DIRECTIONS, "unsupported direction")
    return "[" + row["direction"] + "] " + row["source"] + "\n"


def student_ref(student_dir):
    """Exact local student identity; content digest covers every file byte."""
    root = Path(student_dir)
    files = _files(root)
    names = {x["path"] for x in files}
    require({"config.json", "tokenizer.json", "tokenizer_config.json"} <= names,
            "canonical local student required")
    require(any(n.endswith(".safetensors") for n in names), "student weights required")
    require(not any(n.endswith((".py", ".bin", ".pt", ".pth", ".pkl", ".so")) for n in names),
            "unsupported student file")
    tok = [x for x in files if x["path"].startswith("tokenizer") or x["path"] in
           {"special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
            "chat_template.jinja"}]
    require(bool(tok), "tokenizer files required")
    return ModelRef(root.name, digest(files), digest(tok), "student")


def load_pilot(pilot_dir, *, namespace_id="engineering_fixture"):
    """Role-pure views with exact source digests; the sealed file is never opened."""
    root = Path(pilot_dir)
    manifest = read_json(root / "manifest.json")
    counts = manifest.get("row_counts")
    require(type(counts) is dict and all(type(counts.get(k)) is int for k in PILOT_FILES),
            "pilot manifest row counts required")
    views, digests, manifests = {}, {}, {}
    for role, name in PILOT_FILES.items():
        path = root / name
        require(path.is_file(), "missing pilot file: " + name)
        inventory = import_jsonl(path, namespace_id)
        require(inventory["report"]["structural_status"] == "PASS_STRUCTURAL",
                "pilot structural review: " + name)
        view = role_view(inventory, role)
        require(len(view.rows) == counts[role], "pilot row count mismatch: " + role)
        require(all(r["direction"] in DIRECTIONS for r in view.rows),
                "pilot direction mismatch: " + role)
        views[role] = view
        digests[role] = view.source_digest
        manifests[role] = view.manifest.manifest_digest
    sealed = root / SEALED_FILE
    require(sealed.is_file(), "sealed independent_eval file must stay present")
    return {"namespace": namespace_id, "row_counts": {k: counts[k] for k in PILOT_FILES},
            "views": views, "source_digests": digests, "manifest_digests": manifests,
            "sealed": {"path": SEALED_FILE, "role": SEALED_ROLE, "exists": True,
                       "read_by_harness": False,
                       "policy": "SEALED_NOT_READ_BY_TRAINING_GENERATION_OR_SELECTION"}}


def composition_arm(fit_view, *, project, row_budget, seed, token_count, tokenizer_digest,
                    near_threshold=.85, check_language=True):
    """Registered deterministic screen+composition over the fit source only.

    Whole scenario families (both directions), strata fixed to one pool label;
    deterministic under the declared seed and double-checked by re-composition.
    """
    rows = fit_view.rows
    require(type(row_budget) is int and 2 <= row_budget < len(rows) and row_budget % 2 == 0,
            "even candidate row budget strictly below baseline required")
    projected = [{k: r[k] for k in FIT_FIELDS} for r in rows]
    pool = import_rows(project, fit_view.manifest.namespace, "translation", "FIT",
                       fit_view.source_digest, projected)
    require({r["id"] for r in pool.rows} == {r["id"] for r in rows}, "projection id drift")
    kwargs = dict(row_budget=row_budget, seed=seed,
                  strata={r["id"]: "scenario_pool" for r in projected},
                  token_count=token_count, tokenizer_digest=tokenizer_digest,
                  near_threshold=near_threshold, check_language=check_language)
    from ..data.composition import compose
    candidate, control, report = compose([pool], **kwargs)
    repeat, repeat_control, repeat_report = compose([pool], **kwargs)
    require(report == repeat_report and repeat.rows == candidate.rows, "composition must be deterministic")
    require(candidate is not None and report["counts"]["scenario_pool"]["shortfall"] == 0,
            "composition shortfall")
    by_id = {r["id"]: r for r in rows}
    selected = [by_id[i] for i in report["selected_ids"]]
    require(len(selected) == row_budget and len(set(report["selected_ids"])) == row_budget,
            "composition denominator mismatch")
    require(set(report["selected_ids"]) != {r["id"] for r in rows},
            "candidate arm must differ from baseline")
    index = {r["id"]: i for i, r in enumerate(pool.rows)}
    baseline_asset = select(pool, list(range(len(pool.rows))))
    candidate_asset = select(pool, [index[i] for i in report["selected_ids"]])
    return {"pool": pool, "baseline": baseline_asset, "candidate": candidate_asset,
            "control": control, "selected_rows": selected, "report": report}


def planned_supervised_tokens(rows, tokenizer, *, max_length, max_steps):
    """Exact supervised positions for sequential presentation (cycle over rows)."""
    require(type(max_steps) is int and max_steps > 0, "invalid steps")
    counts = []
    for r in rows:
        ids, labels = prompt_completion_ids(tokenizer, render_prompt(r), r["target"], max_length)
        counts.append(sum(1 for x in labels if x != -100))
    require(all(counts), "empty supervision row")
    return sum(counts[i % len(counts)] for i in range(max_steps)), counts


def meta_layout(student_dir, *, rank):
    """Planned LoRA layout from a meta-device model; no weights are loaded."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    require(type(rank) is int and 1 <= rank <= 64, "invalid rank")
    config = AutoConfig.from_pretrained(str(student_dir), local_files_only=True,
                                        trust_remote_code=False)
    require(not getattr(config, "is_encoder_decoder", False), "causal LM required")
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    modules = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = tuple(sorted({n.rsplit(".", 1)[-1] for n in modules
                            if n.rsplit(".", 1)[-1] in LORA_SUFFIXES}))
    require(bool(targets), "no supported LoRA target modules")
    wrapped = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
        bias="none", target_modules=list(targets), task_type="CAUSAL_LM"))
    digest_value = trainable_layout_digest(wrapped)
    trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    require(trainable > 0, "empty planned layout")
    return targets, digest_value, trainable


def build_plan(student_dir, pilot_dir, *, project, namespace_id, seed, rank, learning_rate,
               max_steps, max_length, row_budget, near_threshold, check_language, dtype,
               tokenizer=None, layout_fn=None, token_count=None):
    """Full CPU plan construction; the GPU is never touched. Deterministic."""
    student = student_ref(student_dir)
    pilot = load_pilot(pilot_dir, namespace_id=namespace_id)
    fit = pilot["views"]["FIT"]
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(student_dir), local_files_only=True,
                                                  trust_remote_code=False)
    if token_count is None:
        token_count = lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])
    layout_fn = meta_layout if layout_fn is None else layout_fn
    targets, layout_digest, trainable = layout_fn(str(student_dir), rank=rank)
    arms = composition_arm(fit, project=project, row_budget=row_budget, seed=seed,
        token_count=token_count, tokenizer_digest=student.tokenizer_digest,
        near_threshold=near_threshold, check_language=check_language)
    common = digest({"version": VERSION, "fit_source_manifest": fit.manifest.manifest_digest,
                     "composition_report": arms["report"]["report_id"],
                     "selected_ids": [r["id"] for r in arms["selected_rows"]],
                     "renderer": RENDERER})
    arm_rows = {"reference": fit.rows, "teacher": arms["selected_rows"]}
    views = {arm: DataView.create(namespace_id, "FIT", ARM_VIEWS[arm], common, rows)
             for arm, rows in arm_rows.items()}
    planned = {arm: planned_supervised_tokens(rows, tokenizer, max_length=max_length,
               max_steps=max_steps)[0] for arm, rows in arm_rows.items()}
    controls = {"seed": seed, "rank": rank, "learning_rate": learning_rate,
                "max_steps": max_steps, "trainable_parameters_digest": layout_digest,
                "token_tolerance": abs(planned["reference"] - planned["teacher"]),
                "update_tolerance": 0}
    controls_json = canonical(controls).decode()
    budget = MatchedBudgetPlan(namespace_id, common,
        views["reference"].manifest.manifest_digest, views["teacher"].manifest.manifest_digest,
        student.content_digest, student.tokenizer_digest, digest(controls))
    specs = {arm: TrainingSpec(student, budget, view, arm, controls_json, tuple(targets),
             max_length, route=train_route(dtype)) for arm, view in views.items()}
    plan = {"scope": "DF13_MATCHED_ARMS_PLAN", "version": VERSION, "project": project,
            "namespace": namespace_id, "student": record_identity(student),
            "student_dir": str(student_dir),
            "pilot": {"row_counts": pilot["row_counts"], "source_digests": pilot["source_digests"],
                      "manifest_digests": pilot["manifest_digests"], "sealed": pilot["sealed"]},
            "composition": arms["report"],
            "typed_assets": {k: arms[k].identity for k in ("pool", "baseline", "candidate", "control")},
            "arms": {arm: {"view": ARM_VIEWS[arm],
                           "manifest_digest": views[arm].manifest.manifest_digest,
                           "rows": len(arm_rows[arm]), "row_ids": [r["id"] for r in arm_rows[arm]],
                           "planned_supervised_tokens": planned[arm]} for arm in ARM_VIEWS},
            "controls": controls, "trainable_parameters": trainable,
            "budget": record_identity(budget), "budget_fields": asdict(budget),
            "specs": {arm: spec.identity for arm, spec in specs.items()},
            "route": train_route(dtype), "dtype": dtype, "renderer": RENDERER,
            "presentation": "SEQUENTIAL_DATASET_ORDER",
            "token_measure": "SUPERVISED_NEXT_TOKEN_POSITIONS",
            "independent_eval_read": False, "includes_reference_text": False,
            "training_authorized": False}
    return {"plan": plan, "plan_id": digest(plan), "student": student, "pilot": pilot,
            "budget": budget, "specs": specs, "views": views, "controls": controls,
            "composition": arms["report"], "arm_rows": arm_rows, "planned": planned,
            "tokenizer": tokenizer, "selected_rows": arms["selected_rows"],
            "control_rows": arms["control"], "typed_assets": arms}


def prepare_out(out_dir):
    out = Path(out_dir)
    require(not out.exists(), "output directory must not exist")
    out.mkdir(parents=True)
    return out


def write_artifact(out, name, payload):
    require(Path(out).is_dir(), "output directory required")
    require(not (Path(out) / name).exists(), "artifact exists: " + name)
    raw = canonical(payload) + b"\n"
    path = Path(out) / name
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return {"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def redact_score(scored):
    """Direction aggregates and row outcomes only; never reference/output text."""
    report = scored.report
    require(canonical(report).decode() == scored.report_json, "score report drift")
    return {"scope": "DF13_REDACTED_SCORE", "namespace": report["namespace"],
            "role": report["role"], "protocol_digest": report["protocol_digest"],
            "model_digest": report["model_digest"], "manifest_digest": report["manifest_digest"],
            "route_digest": report["route_digest"], "controls_digest": report["controls_digest"],
            "result_digest": scored.receipt.result_digest, "receipt": record_identity(scored.receipt),
            "directions": report["directions"],
            "row_outcomes": [{k: row[k] for k in ("id", "group", "direction", "status",
                             "severity", "flags")} for row in report["rows"]],
            "includes_reference_text": False, "includes_output_text": False,
            "full_report_retained": False}


def link_comparison(registry, project, built, comparison, training):
    """DF14 evidence link; only the actual approved run path may call this.

    Publishes identity-preserving aliases of both trained arm datasets plus the
    composition control (content copies; training bytes are never touched) and
    records one experience whose evidence_digest is the real comparison report.
    """
    require(isinstance(registry, DatasetRegistry), "dataset registry required")
    require(type(comparison) is dict and comparison.get("scope") == "DATA_CONTRIBUTION_CANDIDATE",
            "actual comparison result required")
    require(comparison["report_id"] ==
            digest({k: v for k, v in comparison.items() if k != "report_id"}),
            "comparison report digest mismatch")
    namespace_id = built["plan"]["namespace"]
    receipts = [built["pilot"]["source_digests"]["FIT"], built["composition"]["report_id"],
                comparison["report_id"], digest(comparison["feedback"])]
    pool_vid = registry.publish_typed(project, built["typed_assets"]["pool"], name="df13-fit-pool",
        provenance={"kind": "IMPORT", "receipt_digests": receipts,
                    "operation": "df13:fit-pool-import"},
        tags=["df13", built["plan_id"]])["version_id"]
    arms = {}
    for vid, asset, name, tag in (
            (None, built["typed_assets"]["baseline"], "df13-baseline-arm", "reference"),
            (None, built["typed_assets"]["candidate"], "df13-candidate-arm", "teacher"),
            (None, built["typed_assets"]["control"], "df13-composition-control", "composition-control")):
        arms[tag] = registry.publish_typed(project, asset, name=name, parents=(pool_vid,),
            provenance={"kind": "DERIVED", "receipt_digests": [comparison["report_id"],
                        digest(comparison["feedback"])], "operation": "df13:" + tag + "-arm-alias"},
            tags=["df13", "arm:" + tag, built["plan_id"]])["version_id"]
    adapters = {arm: training[arm]["result"]["artifact_digest"] for arm in ARM_VIEWS}
    experience = registry.record_data_experience(project, method="df13_matched_arms",
        outcome="SCOPED_SUCCESS" if comparison["comparable"] else "NEGATIVE",
        condition="actual matched-budget two-arm comparison; baseline_adapter=" +
                  adapters["reference"] + "; candidate_adapter=" + adapters["teacher"] +
                  "; plan=" + built["plan_id"],
        lesson="engineering candidate comparison only; DEV-only next-FIT demand; "
               "no adoption, export or training authorization",
        evidence_digest=comparison["report_id"],
        versions=(pool_vid, arms["reference"], arms["teacher"], arms["composition-control"]),
        evidence={"comparison": comparison})
    return {"state": "LINKED", "scope": "DF14_EVALUATED_CANDIDATE_ALIAS", "project": project,
            "versions": {"fit_pool": pool_vid, "baseline": arms["reference"],
                         "candidate": arms["teacher"], "composition_control": arms["composition-control"]},
            "experience": experience, "comparison_report": comparison["report_id"],
            "next_fit_demand_digest": digest(comparison["feedback"]),
            "includes_reference_text": False, "training_authorized": False}


@guarded
def execute_run(built, out, *, dtype, max_new_tokens, registry=None, registry_project=None):
    """Actual two-arm run on a real CUDA device; caller owns explicit approval."""
    import torch
    from . import df13_cuda
    stage = {"stage": "plan"}
    out = Path(out)
    check = None
    training = {}
    scores = {arm: {} for arm in ARM_VIEWS}
    try:
        stage["stage"] = "cuda_preflight"
        check = df13_cuda.cuda_preflight(df13_cuda.peek_cuda(), dtype=dtype)
        require(check["state"] == "READY_FOR_EXPLICIT_GPU_RUN",
                "cuda preflight blocked: " + "|".join(check["reasons"]))
        write_artifact(out, "cuda_preflight.json", check)
        controls = built["controls"]
        route_digest = digest({"version": VERSION, "route": built["plan"]["route"],
                               "renderer": RENDERER, "generation": "greedy",
                               "max_new_tokens": max_new_tokens})
        protocol_spec = {"renderer": RENDERER, "decoding": "greedy",
                         "max_new_tokens": max_new_tokens, "dtype": dtype}
        decoding = {"max_new_tokens": max_new_tokens, "decoding": "greedy",
                    "seed": controls["seed"]}
        for arm in ("reference", "teacher"):
            spec = built["specs"][arm]
            stage["stage"] = "train:" + arm
            base = df13_cuda.load_base_cuda(built["plan"]["student_dir"], dtype)
            result = df13_cuda.train_cuda(spec, base, built["tokenizer"], str(out / "runs" / arm))
            del base
            torch.cuda.empty_cache()
            stage["stage"] = "reload:" + arm
            eval_base = df13_cuda.load_base_cuda(built["plan"]["student_dir"], dtype)
            export_receipt, reload_evidence = df13_cuda.reload_cuda(spec, eval_base,
                built["tokenizer"], result["export"], result["artifact_digest"],
                render_prompt(built["arm_rows"][arm][0]))
            stage["stage"] = "generate:" + arm
            model = df13_cuda.attach_adapter(eval_base, result["export"])
            for role in ("DEV_SELECTION", "RETENTION"):
                view = built["pilot"]["views"][role]
                outputs = df13_cuda.generate_outputs(model, built["tokenizer"], view.rows,
                                                     max_new_tokens=max_new_tokens)
                stage["stage"] = "score:" + arm + ":" + role
                scores[arm][role] = score(view.manifest, view.rows, view.source_digest,
                    protocol_for(role, protocol_spec), result["artifact_digest"], outputs,
                    route_digest=route_digest, controls=decoding)
            del model, eval_base
            torch.cuda.empty_cache()
            training[arm] = {"result": result, "receipt": result["training_receipt"],
                             "reload_evidence": reload_evidence, "export_receipt": export_receipt}
        stage["stage"] = "compare"
        comparison = compare_data_arms(built["budget"], training["reference"]["receipt"],
            training["teacher"]["receipt"], scores["reference"]["DEV_SELECTION"],
            scores["teacher"]["DEV_SELECTION"], scores["reference"]["RETENTION"],
            scores["teacher"]["RETENTION"], controls=controls,
            baseline_actual_controls=controls, candidate_actual_controls=controls)
        summary = (evaluation_summary(comparison["dev"], comparison["retention"])
                   if comparison["comparable"] else None)
        registry_link = None
        if registry is not None:
            stage["stage"] = "registry"
            try:
                registry_link = link_comparison(registry, registry_project or
                                                built["plan"]["project"], built, comparison, training)
            except Exception as exc:
                registry_link = {"state": "FAILED", "scope": "DF14_EVALUATED_CANDIDATE_ALIAS",
                                 "error": type(exc).__name__, "detail": str(exc)[:300]}
        stage["stage"] = "ledger"
        ledger = {"scope": "DF13_MATCHED_ARMS_RUN", "version": VERSION,
                  "plan_id": built["plan_id"], "plan": built["plan"],
                  "student": record_identity(built["student"]),
                  "cuda": check,
                  "training": {arm: {
                      "receipt": asdict(training[arm]["receipt"]),
                      "receipt_identity": record_identity(training[arm]["receipt"]),
                      "steps": training[arm]["result"]["step"],
                      "actual_tokens": training[arm]["result"]["actual_tokens"],
                      "updates": training[arm]["result"]["updates"],
                      "wall_seconds": training[arm]["result"]["wall_seconds"],
                      "peak_allocated_bytes": training[arm]["result"]["peak_allocated_bytes"],
                      "checkpoint_digest": training[arm]["result"]["checkpoint_digest"],
                      "artifact_digest": training[arm]["result"]["artifact_digest"],
                      "export": training[arm]["result"]["export"],
                      "reload": {"evidence": training[arm]["reload_evidence"],
                                 "export_receipt": asdict(training[arm]["export_receipt"])}}
                      for arm in ARM_VIEWS},
                  "scores": {arm: {role: redact_score(scores[arm][role]) for role in scores[arm]}
                             for arm in ARM_VIEWS},
                  "comparison": comparison, "summary": summary,
                  "next_fit_demand": comparison["feedback"],
                  "registry_link": registry_link,
                  "authenticity": "DECLARED_NOT_AUTHENTICATED",
                  "scientific_adoption": "NOT_DETERMINED", "data_admission": "UNKNOWN",
                  "training_authorized": False, "includes_reference_text": False,
                  "negative_results_retained": True}
        written = [write_artifact(out, "ledger.json", ledger)]
        written.append(write_artifact(out, "index.json", {
            "scope": "DF13_LEDGER_INDEX", "version": VERSION, "plan_id": built["plan_id"],
            "files": _files(out)}))
        return {"scope": "DF13_RUN", "state": "COMPLETE", "out": str(out),
                "plan_id": built["plan_id"], "comparable": comparison["comparable"],
                "reasons": comparison["reasons"], "ledger_files": written,
                "registry_link_state": (registry_link or {}).get("state")}
    except BaseException as exc:
        failure = {"scope": "DF13_RUN_FAILURE", "version": VERSION, "stage": stage.get("stage"),
                   "error": type(exc).__name__, "detail": str(exc)[:500],
                   "negative_result_retained": True}
        try:
            if out.is_dir():
                write_artifact(out, "failure.json", failure)
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# R4.5 T03B native bounded-update support: target-layout assessment, preflight,
# single-arm bounded execution and NEW_ATTEMPT_ONLY recovery/verification.
# Nothing here downloads, edits service/API, weakens token tolerance or reads
# the sealed INDEPENDENT_EVAL file. Existing DF13 engine and FP32 route stay intact.
# ---------------------------------------------------------------------------

NATIVE_VERSION = "df13-native-bounded-v1"
ATTENTION_LORA_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
SUPPORTED_TARGET_FAMILIES = {
    "hunyuan_v1_dense": {"family": "HUNYUAN_DENSE_V1", "support_role": "PRIMARY_DENSE_CANDIDATE",
                         "architectures": ("HunYuanDenseV1ForCausalLM",)},
    "qwen3": {"family": "QWEN3", "support_role": "LIMITED_ALTERNATIVE",
              "architectures": ("Qwen3ForCausalLM",)},
}
TARGET_LAYOUT_CORRECTION = (
    "use a local unquantized safetensors causal LM with model_type 'hunyuan_v1_dense' "
    "(HunYuanDenseV1 / Hy-MT3-1.8B dense) or 'qwen3' (Qwen3 limited alternative), without "
    "auto_map remote code, and choose target_modules from available linear suffixes")


def assess_target_layout(student_dir, *, rank=8, target_modules=None):
    """CPU/meta-device target-layout assessment for Qwen3 and HunYuanDenseV1 (Hy-MT3 1.8B).

    Uses the existing transformers AutoModelForCausalLM + PEFT LoraConfig meta layout
    (same single TRL/PEFT engine; no second engine). MoE HunYuan, remote-code models,
    encoder-decoders and unknown model families fail with precise unsupported reasons.
    Meta layout support is NOT GPU/V100 training evidence.
    """
    root = Path(student_dir)
    base = {"scope": "DF13_TARGET_LAYOUT_ASSESSMENT", "model_dir": str(root),
            "rank": rank, "engine": "trl-peft-sfttrainer (existing TRL/PEFT engine)",
            "engine_change_required": False, "gpu_allocated": False,
            "training_authorized": False, "verified_gpu_runnable": False,
            "correction": TARGET_LAYOUT_CORRECTION,
            "evidence_basis": "meta-device AutoModelForCausalLM + PEFT layout inspection only; "
                              "external P02 1.8B V100 LoRA smoke (attention q/k/v/o, r=16, 128 modules, "
                              "5802 MiB peak) is historical external evidence, not this project's GPU proof"}
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        reasons = ["MODEL_CONFIG_MISSING: config.json not found for supported families "
                   "hunyuan_v1_dense, qwen3"]
        return {**base, "supported": False, "state": "HOLD", "model_type": None, "family": "UNKNOWN",
                "support_role": "UNSUPPORTED", "architectures": [], "model_type_supported": False,
                "reasons": reasons, "unsupported_reason": " | ".join(reasons),
                "target_modules": list(target_modules) if target_modules else [],
                "attention_targets": [], "matched_by_target": {}, "matched_modules": [],
                "matched_module_count": 0, "unmatched_targets": [],
                "available_linear_suffixes": [], "trainable_parameters": None,
                "trainable_parameters_digest": None, "hy_mt3_1_8b_geometry_match": None,
                "meta_error": None}
    try:
        cfg = read_json(cfg_path)
        require(type(cfg) is dict, "config.json must be a JSON object")
    except Exception as exc:
        reasons = ["MODEL_CONFIG_UNREADABLE: " + type(exc).__name__]
        return {**base, "supported": False, "state": "HOLD", "model_type": None, "family": "UNKNOWN",
                "support_role": "UNSUPPORTED", "architectures": [], "model_type_supported": False,
                "reasons": reasons, "unsupported_reason": " | ".join(reasons),
                "target_modules": [], "attention_targets": [], "matched_by_target": {},
                "matched_modules": [], "matched_module_count": 0, "unmatched_targets": [],
                "available_linear_suffixes": [], "trainable_parameters": None,
                "trainable_parameters_digest": None, "hy_mt3_1_8b_geometry_match": None,
                "meta_error": type(exc).__name__}

    model_type = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None
    archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
    is_moe = (isinstance(model_type, str) and "moe" in model_type.lower()) or \
        type(cfg.get("num_local_experts")) is int and cfg.get("num_local_experts") > 0
    reasons = []
    if cfg.get("auto_map"):
        reasons.append("REMOTE_CODE_DECLARED_UNSUPPORTED: auto_map requires trust_remote_code "
                       "which this native route forbids")
    if cfg.get("is_encoder_decoder"):
        reasons.append("ENCODER_DECODER_UNSUPPORTED: DF13 LoRA SFT requires a causal LM decoder")
    model_type_supported = model_type in SUPPORTED_TARGET_FAMILIES
    if not model_type_supported:
        if is_moe or model_type == "hunyuan_v1_moe":
            reasons.append(f"UNSUPPORTED_MOE_TARGET_LAYOUT: model_type={model_type} MoE routed-expert "
                           "target layout unsupported; supported dense model_type families are "
                           "hunyuan_v1_dense and qwen3")
        else:
            reasons.append(f"UNSUPPORTED_MODEL_TYPE: model_type={model_type!r} not in supported dense "
                           "families ['hunyuan_v1_dense', 'qwen3']")

    linear_names, available_suffixes, meta_error = [], [], None
    try:
        import torch
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        m_cfg = AutoConfig.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
        require(not getattr(m_cfg, "is_encoder_decoder", False), "causal LM required")
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(m_cfg, trust_remote_code=False)
        linear_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
        available_suffixes = sorted({n.rsplit(".", 1)[-1] for n in linear_names})
        del model
    except Exception as exc:
        meta_error = type(exc).__name__ + ": " + str(exc)[:200]

    target_source = "explicit" if target_modules is not None else "family_default"
    if target_modules is not None:
        if isinstance(target_modules, (list, tuple)) and target_modules and \
                all(isinstance(t, str) and t.isidentifier() for t in target_modules) and \
                len(set(target_modules)) == len(target_modules):
            targets = sorted(set(target_modules))
        else:
            targets = []
            reasons.append("INVALID_TARGET_MODULES: target_modules must be unique identifier strings")
    else:
        targets = sorted({s for s in LORA_SUFFIXES if s in available_suffixes})

    matched_by = {t: sorted(n for n in linear_names if n == t or n.endswith("." + t)) for t in targets}
    unmatched = sorted(t for t, ns in matched_by.items() if not ns)
    matched_modules = sorted({n for ns in matched_by.values() for n in ns})
    attention_targets = sorted(s for s in ATTENTION_LORA_SUFFIXES if s in available_suffixes)
    trainable, layout_digest = None, None

    if meta_error is not None:
        if model_type_supported or target_modules is not None:
            reasons.append("MODEL_LAYOUT_META_FAILED: " + meta_error)
    else:
        if not targets and not reasons:
            reasons.append("NO_LORA_TARGET_SUFFIXES_MATCHED: available linear suffixes " +
                           str(available_suffixes[:20]))
        if unmatched:
            reasons.append("LORA_TARGET_ZERO_MATCH: unmatched target suffixes " + str(unmatched) +
                           "; available linear suffixes: " + str(available_suffixes[:30]))
        if targets and not unmatched and type(rank) is int and not isinstance(rank, bool) and 1 <= rank <= 64:
            try:
                from peft import LoraConfig, get_peft_model
                from accelerate import init_empty_weights
                from transformers import AutoConfig, AutoModelForCausalLM
                m_cfg = AutoConfig.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
                with init_empty_weights():
                    m2 = AutoModelForCausalLM.from_config(m_cfg, trust_remote_code=False)
                wrapped = get_peft_model(m2, LoraConfig(
                    r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                    target_modules=list(targets), task_type="CAUSAL_LM"))
                trainable = int(sum(p.numel() for p in wrapped.parameters() if p.requires_grad))
                layout_digest = trainable_layout_digest(wrapped)
                del wrapped, m2
            except Exception as exc:
                reasons.append("PEFT_LAYOUT_BUILD_FAILED: " + type(exc).__name__ + ": " + str(exc)[:160])
        elif targets and (type(rank) is not int or isinstance(rank, bool) or not 1 <= rank <= 64):
            reasons.append("RANK_OUT_OF_RANGE: rank must be integer in 1..64")

    if trainable is not None and trainable <= 0:
        reasons.append("NO_TRAINABLE_PARAMETERS")
    reasons = list(dict.fromkeys(reasons))
    supported = not reasons
    info = SUPPORTED_TARGET_FAMILIES.get(model_type, {})
    hy18_geom = (cfg.get("num_hidden_layers") == 32 and cfg.get("hidden_size") == 2048 and
                 cfg.get("intermediate_size") == 6144) if model_type == "hunyuan_v1_dense" else None
    return {**base, "supported": bool(supported), "state": "SUPPORTED" if supported else "HOLD",
            "model_type": model_type, "family": info.get("family") or ("HUNYUAN_MOE_UNSUPPORTED" if is_moe else "UNSUPPORTED"),
            "support_role": info.get("support_role") or "UNSUPPORTED",
            "architectures": [a for a in archs if isinstance(a, str)],
            "model_type_supported": model_type_supported,
            "reasons": reasons, "unsupported_reason": None if supported else " | ".join(reasons),
            "target_modules": targets, "target_modules_source": target_source,
            "attention_targets": attention_targets,
            "matched_by_target": matched_by,
            "target_match_counts": {t: len(ns) for t, ns in matched_by.items()},
            "matched_modules": matched_modules, "matched_module_count": len(matched_modules),
            "unmatched_targets": unmatched, "available_linear_suffixes": available_suffixes,
            "trainable_parameters": trainable, "trainable_parameters_digest": layout_digest,
            "hy_mt3_1_8b_geometry_match": hy18_geom, "meta_error": meta_error,
            "limited_alternative": "qwen3 (Qwen3 limited alternative)"}


def native_preflight(student_dir, pilot_dir=None, *, dtype="float32", rank=8, max_steps=60,
                     max_length=128, gradient_accumulation_steps=1, target_modules=None,
                     environment=None, device="cuda", namespace_id="engineering_fixture"):
    """T03B CPU-only preflight: target layout, pilot/sealed policy, label masks and env.

    Observation only: gpu_allocated=False, training_authorized=False, runnable=False.
    environment may be a declared snapshot for diagnostics, but run_confirmation_allowed
    in the environment block is always False for CALLER_SUPPLIED_SNAPSHOT.
    """
    from . import df13_cuda
    from ..adapters.training import label_mask_regression
    from ..adapters.training.native import RECOVERY_POLICY
    require(device in ("cuda", "cpu"), "invalid target device")
    reasons = []
    assess = assess_target_layout(student_dir, rank=rank, target_modules=target_modules)
    reasons.extend(assess["reasons"])
    route = None
    cuda_check = None
    if dtype not in ROUTE_SUFFIX:
        reasons.append("UNSUPPORTED_DTYPE: " + str(dtype))
    else:
        route = train_route(dtype)
    env_block, measured = df13_cuda.observe_preflight_environment(
        environment=environment, route=route, dtype=dtype, renderer=RENDERER,
        disk_path=Path(student_dir).parent)
    if device == "cuda" and cuda_check is None and dtype in ROUTE_SUFFIX:
        peek = env_block.get("device") if isinstance(env_block.get("device"), dict) else None
        cuda_check = df13_cuda.cuda_preflight(peek, dtype=dtype)
        if cuda_check["state"] != "READY_FOR_EXPLICIT_GPU_RUN":
            reasons.extend(cuda_check["reasons"])

    sealed_info = {"path": SEALED_FILE, "role": SEALED_ROLE, "read_by_harness": False,
                   "policy": "SEALED_NOT_READ_BY_TRAINING_GENERATION_OR_SELECTION"}
    label_rep = None
    pilot_summary = None
    if pilot_dir is not None:
        try:
            pilot = load_pilot(pilot_dir, namespace_id=namespace_id)
            sealed_info = pilot["sealed"]
            pilot_summary = {"row_counts": pilot["row_counts"], "source_digests": pilot["source_digests"]}
            if assess["supported"] and dtype in ROUTE_SUFFIX:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(str(student_dir), local_files_only=True,
                                                    trust_remote_code=False)
                fit_rows = pilot["views"]["FIT"].rows
                sample = fit_rows if len(fit_rows) <= 64 else fit_rows[:64]
                try:
                    label_rep = label_mask_regression(tok, sample, max_length=max_length,
                                                      render_prompt=render_prompt)
                except Exception as exc:
                    reasons.append("LABEL_MASK_PREFLIGHT_FAILED: " + str(exc)[:200])
        except Exception as exc:
            reasons.append("PILOT_PREFLIGHT_FAILED: " + str(exc)[:200])

    if type(gradient_accumulation_steps) is not int or not 1 <= gradient_accumulation_steps <= 64:
        reasons.append("INVALID_GRADIENT_ACCUMULATION_STEPS")
    reasons = list(dict.fromkeys(reasons))
    state = ("HOLD" if reasons else ("READY_FOR_EXPLICIT_GPU_RUN" if device == "cuda" else "CPU_CONTRACT_VALID"))
    try:
        model_digest = student_ref(student_dir).content_digest
    except Exception:
        model_digest = None
    return {
        "scope": "DF13_NATIVE_T03B_PREFLIGHT", "version": NATIVE_VERSION, "state": state,
        "preflight_passed": not reasons, "device_target": device, "dtype": dtype, "route": route,
        "target_layout": assess, "cuda_preflight": cuda_check, "reasons": reasons,
        "unsupported_reason": None if not reasons else (assess["unsupported_reason"] or " | ".join(reasons)),
        "recovery_policy": RECOVERY_POLICY, "checkpoint_resume_supported": False,
        "models": {"M0": {"mode": "GENERATION_ONLY", "trained": False, "model_digest": model_digest},
                   "M1": {"mode": "LORA_SFT_BOUNDED", "arm": "reference", "view": ARM_VIEWS["reference"]},
                   "M2": {"mode": "LORA_SFT_BOUNDED", "arm": "teacher", "view": ARM_VIEWS["teacher"]}},
        "independent_eval_read": False, "sealed": sealed_info, "pilot": pilot_summary,
        "label_mask_regression": label_rep, "environment": env_block, "measured_environment": measured,
        "token_tolerance_policy": "UNCHANGED_PLAN_DECLARED_ABS_DIFF_NO_RELAXATION",
        "update_tolerance": 0, "gradient_accumulation_steps": gradient_accumulation_steps,
        "v100_dtype_advisory": "prefer dtype=float32 (route trl-peft-cuda-fp32-v1) on V100 for DF13 "
                               "matched runs: R4.4 Qwen3-1.7B FP16 runs failed with Inf/NaN gradients; "
                               "Hy-MT3 1.8B FP32 adapter-scale route remains unverified on V100 here",
        "gpu_allocated": False, "training_authorized": False, "runnable": False,
    }


def _fresh_cpu_base_from_dir(student_dir):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(student_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).to("cpu").eval()
    model.config.use_cache = False
    return model


@guarded
def execute_native_bounded(built, arm, *, run_id, root, plan_id=None, device="cuda", dtype=None,
                           gradient_accumulation_steps=1, model=None, tokenizer=None,
                           base_loader=None, extra_callbacks=(), stop_at=None, max_grad_norm=1.0,
                           probe_prompt=None, approve_gpu=False, reload_fn=None):
    """Run one matched arm (reference M1 or teacher M2) on a DF13 plan via native runner.

    Target-layout preflight gates before root creation or model load. GPU execution
    requires explicit approve_gpu AND LIVE_OBSERVED admission (never a snapshot).
    Returns the execute_native_attempt result dict (exit_code 0 iff COMPLETE).
    """
    from . import df13_cuda
    from ..adapters.training.native import execute_native_attempt
    require(isinstance(built, dict) and "specs" in built and arm in ARM_VIEWS, "valid built plan and arm required")
    spec = built["specs"][arm]
    student_dir = built["plan"]["student_dir"]
    assess = assess_target_layout(student_dir, rank=spec.controls["rank"],
                                  target_modules=list(spec.target_modules))
    require(assess["supported"], "target layout preflight HOLD: " + str(assess["unsupported_reason"]))
    if device == "cuda":
        dtype_eff = dtype or built["plan"]["dtype"]
        require(spec.route == train_route(dtype_eff), "arm spec route does not match requested CUDA dtype")
        require(approve_gpu, "explicit approve_gpu required for native CUDA run")
        # Live-only admission; never accepts caller-supplied environment snapshots.
        df13_cuda.require_live_gpu_admission(dtype_eff)
        if model is None:
            model = df13_cuda.load_base_cuda(student_dir, dtype_eff)
        actual_route = spec.route
        loader = base_loader or (lambda: df13_cuda.load_base_cuda(student_dir, dtype_eff))
    else:
        require(device == "cpu", "unsupported device")
        require(dtype in (None, "float32"), "CPU bounded native route requires float32")
        dtype_eff = "float32"
        if model is None:
            model = _fresh_cpu_base_from_dir(student_dir)
        actual_route = "trl-peft-cpu-v1"
        loader = base_loader or (lambda: _fresh_cpu_base_from_dir(student_dir))
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(student_dir, local_files_only=True,
                                                  trust_remote_code=False)
    return execute_native_attempt(
        spec, model, tokenizer, root, run_id=run_id, plan_id=plan_id or built["plan_id"],
        df13_plan_id=built["plan_id"], render_prompt=render_prompt, device=device,
        dtype=dtype_eff, route=actual_route, gradient_accumulation_steps=gradient_accumulation_steps,
        student_dir=student_dir, base_loader=loader, extra_callbacks=extra_callbacks,
        stop_at=stop_at, max_grad_norm=max_grad_norm, probe_prompt=probe_prompt, reload_fn=reload_fn)


def _run_steps(dtype, max_steps, route, registry_configured):
    steps = ["cuda_capability_peek", "cuda_preflight(dtype=" + dtype + ")",
             "load_base_cuda(reference)", "train:reference(max_steps=" + str(max_steps) +
             ",route=" + route + ",sequential)", "reload:reference",
             "generate:reference:DEV_SELECTION", "generate:reference:RETENTION",
             "load_base_cuda(teacher)", "train:teacher", "reload:teacher",
             "generate:teacher:DEV_SELECTION", "generate:teacher:RETENTION",
             "compare_data_arms", "redact_and_write_ledger"]
    if registry_configured:
        steps.append("df14_registry_link(registry aliases + experience)")
    return steps


def open_registry(root, db_path=None):
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return DatasetRegistry(db_path or str(path / "registry.db"), path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m xmodel_ext.workflow.df13_arms",
        description="DF13 matched-arms harness: deterministic plan, GPU-free preflight/"
                    "dry-run, and an explicitly approved native CUDA run. Sealed "
                    "independent_eval is never read; outputs stay outside Git.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--student", required=True, help="local student model directory")
    common.add_argument("--pilot", required=True, help="pilot-v1 data-roles directory")
    common.add_argument("--out", required=True, help="output directory (must not exist)")
    common.add_argument("--project", default="df13")
    common.add_argument("--namespace", dest="namespace_id", default="engineering_fixture")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--rank", type=int, default=8)
    common.add_argument("--learning-rate", type=float, default=1e-4)
    common.add_argument("--max-steps", type=int, default=60)
    common.add_argument("--max-length", type=int, default=128)
    common.add_argument("--row-budget", type=int, default=60,
                        help="candidate arm row budget (even, strictly below the FIT pool)")
    common.add_argument("--near-threshold", type=float, default=0.85)
    common.add_argument("--no-language-check", action="store_true")
    common.add_argument("--max-new-tokens", type=int, default=96,
                        help="bounded greedy generation budget for scoring")
    common.add_argument("--dtype", choices=tuple(ROUTE_SUFFIX), default="float16",
                        help="V100 supports float32/float16; bfloat16 needs sm_80+")
    subs = parser.add_subparsers(dest="cmd", required=True)
    subs.add_parser("preflight", parents=[common],
                    help="validate assets and build the plan on CPU only")
    run = subs.add_parser("run", parents=[common],
                          help="plan, then train both arms and compare (GPU requires approval)")
    run.add_argument("--dry-run", action="store_true",
                     help="CPU-only plan validation; prints the would-be execution and exits")
    run.add_argument("--approve-gpu", action="store_true",
                     help="explicit approval to allocate the GPU and train")
    run.add_argument("--registry-root", default=None,
                     help="optional DatasetRegistry root for the DF14 comparison link")
    run.add_argument("--registry-db", default=None,
                     help="registry sqlite path (default <registry-root>/registry.db)")
    run.add_argument("--registry-project", default=None)
    np_cmd = subs.add_parser("native-preflight", parents=[common],
                             help="T03B CPU-only native target-layout/preflight check")
    np_cmd.add_argument("--gradient-accumulation-steps", type=int, default=1)
    np_cmd.add_argument("--target-modules", default=None, help="comma-separated suffixes")
    np_cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    np_cmd.set_defaults(dtype="float32")
    nr_cmd = subs.add_parser("native-run", parents=[common],
                             help="T03B bounded single-arm zero-start native update (CPU or approved live GPU)")
    nr_cmd.add_argument("--arm", choices=tuple(ARM_VIEWS), default="reference")
    nr_cmd.add_argument("--run-id", default=None)
    nr_cmd.add_argument("--plan-id", default=None)
    nr_cmd.add_argument("--gradient-accumulation-steps", type=int, default=1)
    nr_cmd.add_argument("--max-grad-norm", type=float, default=1.0)
    nr_cmd.add_argument("--stop-at", type=int, default=None,
                        help="diagnostic partial stop below max_steps; emits non-COMPLETE PAUSED receipt")
    nr_cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    nr_cmd.add_argument("--dry-run", action="store_true")
    nr_cmd.add_argument("--approve-gpu", action="store_true")
    nr_cmd.set_defaults(dtype="float32")
    nv_cmd = subs.add_parser("native-verify", help="CPU verification of a native terminal receipt and artifacts")
    nv_cmd.add_argument("--attempt-root", required=True)
    nv_cmd.add_argument("--run-id", default=None)
    nv_cmd.add_argument("--plan-id", default=None)
    nrec_cmd = subs.add_parser("native-recovery", help="CPU NEW_ATTEMPT_ONLY recovery inspection of an attempt root")
    nrec_cmd.add_argument("--attempt-root", required=True)
    nrec_cmd.add_argument("--plan-id", default=None)
    nrec_cmd.add_argument("--expected-run-id", default=None)
    args = parser.parse_args(argv)

    if args.cmd in ("native-verify", "native-recovery"):
        from ..adapters.training.native import (inspect_df13_recovery,
                                                load_native_terminal_receipt,
                                                make_native_terminal_verifier)
        if args.cmd == "native-verify":
            handle = load_native_terminal_receipt(args.attempt_root)
            verify = make_native_terminal_verifier(args.attempt_root, expected_run_id=args.run_id,
                                                   expected_plan_id=args.plan_id)
            ok = bool(handle is not None and verify(handle))
            print(canonical({"scope": "DF13_NATIVE_VERIFY", "valid": ok,
                             "attempt_root": args.attempt_root,
                             "run_id": handle.get("run_id") if handle else None,
                             "plan_id": handle.get("plan_id") if handle else None,
                             "status": handle.get("status") if handle else None,
                             "training_authorized": False}).decode())
            return 0 if ok else 1
        rec = inspect_df13_recovery(args.attempt_root, expected_plan_id=args.plan_id,
                                    expected_run_id=args.expected_run_id)
        print(canonical(rec).decode())
        return 0

    if args.cmd == "run" and args.dry_run and args.approve_gpu:
        parser.error("--dry-run and --approve-gpu are mutually exclusive")
    if args.cmd == "run" and not args.dry_run and not args.approve_gpu:
        parser.error("refusing implicit GPU training: pass --dry-run or --approve-gpu")
    if args.cmd == "native-run" and args.dry_run and args.approve_gpu:
        parser.error("--dry-run and --approve-gpu are mutually exclusive")
    if args.cmd == "native-run" and not args.dry_run and args.device == "cuda" and not args.approve_gpu:
        parser.error("refusing implicit GPU training: pass --dry-run or --approve-gpu")
    kwargs = dict(project=args.project, namespace_id=args.namespace_id, seed=args.seed,
                  rank=args.rank, learning_rate=args.learning_rate, max_steps=args.max_steps,
                  max_length=args.max_length, row_budget=args.row_budget,
                  near_threshold=args.near_threshold, check_language=not args.no_language_check,
                  dtype=args.dtype)
    try:
        if args.cmd == "native-preflight":
            from ..adapters.training.native import RECOVERY_POLICY, planned_accumulation_schedule
            out = prepare_out(args.out)
            targets = [t.strip() for t in args.target_modules.split(",") if t.strip()] \
                if args.target_modules else None
            pf = native_preflight(args.student, args.pilot, dtype=args.dtype, rank=args.rank,
                                  max_steps=args.max_steps, max_length=args.max_length,
                                  gradient_accumulation_steps=args.gradient_accumulation_steps,
                                  target_modules=targets, environment=None, device=args.device,
                                  namespace_id=args.namespace_id)
            plan_id = None
            if pf["target_layout"]["supported"]:
                try:
                    built = build_plan(args.student, args.pilot, **kwargs)
                    plan_id = built["plan_id"]
                    write_artifact(out, "plan.json", {"plan_id": plan_id, "plan": built["plan"]})
                    pf["plan_id"] = plan_id
                    pf["planned_accumulation"] = {
                        arm: planned_accumulation_schedule(
                            built["specs"][arm].data.rows, built["tokenizer"],
                            max_length=built["specs"][arm].max_length, max_steps=args.max_steps,
                            gradient_accumulation_steps=args.gradient_accumulation_steps,
                            render_prompt=render_prompt)["total_supervised_tokens"]
                        for arm in ARM_VIEWS}
                    pf["token_tolerance"] = built["controls"]["token_tolerance"]
                except Exception as exc:
                    pf["reasons"].append("PLAN_BUILD_FAILED: " + str(exc)[:200])
                    pf["state"] = "HOLD"
                    pf["preflight_passed"] = False
                    pf["unsupported_reason"] = " | ".join(pf["reasons"])
            else:
                pf["plan_id"] = None
                pf["planned_accumulation"] = None
            pf["recovery_policy"] = RECOVERY_POLICY
            detail = write_artifact(out, "native_preflight.json", pf)
            print(canonical({"scope": "DF13_NATIVE_PREFLIGHT_CLI", "state": pf["state"],
                             "preflight_passed": pf["preflight_passed"], "plan_id": plan_id,
                             "reasons": pf["reasons"], "unsupported_reason": pf["unsupported_reason"],
                             "out": str(out), "artifact": detail}).decode())
            return 0 if pf["preflight_passed"] else 2

        if args.cmd == "native-run":
            from ..adapters.training.native import (RECOVERY_POLICY,
                                                    label_mask_regression,
                                                    planned_accumulation_schedule)
            targets_args = dict(kwargs)
            targets_args["dtype"] = args.dtype if args.device == "cuda" else "float32"
            assess = assess_target_layout(args.student, rank=args.rank)
            if args.dry_run:
                out = prepare_out(args.out)
                built = build_plan(args.student, args.pilot, **targets_args) if assess["supported"] else None
                plan_id = built["plan_id"] if built else None
                if built is not None:
                    write_artifact(out, "plan.json", {"plan_id": plan_id, "plan": built["plan"]})
                    spec = built["specs"][args.arm]
                    sched = planned_accumulation_schedule(
                        spec.data.rows, built["tokenizer"], max_length=spec.max_length,
                        max_steps=args.max_steps,
                        gradient_accumulation_steps=args.gradient_accumulation_steps,
                        render_prompt=render_prompt)
                    lm_reg = label_mask_regression(
                        built["tokenizer"], spec.data.rows, max_length=spec.max_length,
                        render_prompt=render_prompt)
                else:
                    sched, lm_reg = None, None
                dry = {"scope": "DF13_NATIVE_DRY_RUN", "version": NATIVE_VERSION,
                       "state": "DRY_RUN_NO_GPU", "plan_id": plan_id, "arm": args.arm,
                       "route": train_route(args.dtype) if args.device == "cuda" else "trl-peft-cpu-v1",
                       "device": args.device, "gradient_accumulation_steps": args.gradient_accumulation_steps,
                       "planned_accumulation": sched, "label_mask_regression": lm_reg,
                       "target_layout": assess, "recovery_policy": RECOVERY_POLICY,
                       "checkpoint_resume_supported": False, "independent_eval_read": False,
                       "would_execute": ["live_gpu_admission" if args.device == "cuda" else "cpu_base_load",
                                         "target_layout_preflight",
                                         "bounded_zero_start_native_sft(" + args.arm + ")",
                                         "seal_native_checkpoint_and_state_evidence",
                                         "fresh_base_reload_finite_reproduction",
                                         "atomic_exclusive_native_terminal_receipt"],
                       "gpu_allocated": False, "training_authorized": False}
                detail = write_artifact(out, "native_dry_run.json", dry)
                print(canonical({"scope": "DF13_NATIVE_DRY_RUN", "state": dry["state"],
                                 "plan_id": plan_id, "out": str(out), "dry_run": detail}).decode())
                return 0 if built is not None else 2
            # Actual bounded native run: --out IS the fresh attempt root.
            require(assess["supported"], "target layout preflight HOLD: " + str(assess["unsupported_reason"]))
            built = build_plan(args.student, args.pilot, **targets_args)
            run_id = args.run_id or uuid.uuid4().hex
            res = execute_native_bounded(
                built, args.arm, run_id=run_id, root=Path(args.out), plan_id=args.plan_id,
                device=args.device, dtype=targets_args["dtype"],
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                stop_at=args.stop_at, max_grad_norm=args.max_grad_norm, approve_gpu=args.approve_gpu)
            write_artifact(res["root"], "plan.json", {"plan_id": built["plan_id"], "plan": built["plan"]})
            handle = res["native_terminal"]
            print(canonical({"scope": "DF13_NATIVE_RUN_CLI", "state": res["status"],
                             "exit_code": res["exit_code"], "out": res["root"],
                             "run_id": handle["run_id"], "plan_id": handle["plan_id"],
                             "native_terminal_sha256": handle["sha256"],
                             "updates": handle["updates"], "supervised_tokens": handle["supervised_tokens"],
                             "failure": res["failure"]}).decode())
            return int(res["exit_code"])

        built = build_plan(args.student, args.pilot, **kwargs)
        out = prepare_out(args.out)
        write_artifact(out, "plan.json", {"plan_id": built["plan_id"], "plan": built["plan"]})
        if args.cmd == "preflight":
            detail = write_artifact(out, "preflight.json", {
                "scope": "DF13_PREFLIGHT", "version": VERSION, "state": "PLAN_VALID_CPU_ONLY",
                "plan_id": built["plan_id"], "budget": built["plan"]["budget"],
                "arms": {a: {"rows": built["plan"]["arms"][a]["rows"],
                             "planned_supervised_tokens": built["planned"][a]}
                         for a in ARM_VIEWS},
                "controls": built["controls"], "sealed_independent_eval": built["pilot"]["sealed"],
                "gpu_allocated": False, "training_authorized": False})
            print(canonical({"scope": "DF13_PREFLIGHT", "state": "PLAN_VALID_CPU_ONLY",
                             "plan_id": built["plan_id"], "out": str(out),
                             "preflight": detail}).decode())
            return 0
        if args.dry_run:
            detail = write_artifact(out, "dry_run.json", {
                "scope": "DF13_DRY_RUN", "version": VERSION, "state": "PLAN_VALID_NO_GPU",
                "plan_id": built["plan_id"], "route": built["plan"]["route"],
                "would_execute": _run_steps(args.dtype, args.max_steps, built["plan"]["route"],
                                            args.registry_root is not None),
                "registry": "configured" if args.registry_root else "not_configured",
                "gpu_allocated": False, "training_authorized": False})
            print(canonical({"scope": "DF13_DRY_RUN", "state": "PLAN_VALID_NO_GPU",
                             "plan_id": built["plan_id"], "out": str(out),
                             "dry_run": detail}).decode())
            return 0
        registry = None
        if args.registry_root is not None:
            registry = open_registry(args.registry_root, args.registry_db)
        result = execute_run(built, out, dtype=args.dtype, max_new_tokens=args.max_new_tokens,
                             registry=registry, registry_project=args.registry_project)
        print(canonical(result).decode())
        return 0
    except Exception as exc:
        print(canonical({"scope": "DF13_CLI_ERROR", "error": type(exc).__name__,
                         "detail": str(exc)[:500]}).decode())
        return 2


if __name__ == "__main__":
    sys.exit(main())
