"""Local JSONL inventory and matched supervision. No corpus acquisition/admission."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from ...contracts import (DatasetManifest, EvaluationProtocol, GeneratedDataset,
                          MatchedBudgetPlan, ModelRef, canonical, digest, loads,
                          require, ROLES, record_identity)
from ...contracts.identity import namespace, sha256
from .._legacy_jsonl import read_rows, check_data, normalized

ROLE_VIEWS = {"FIT": "FIT_SOURCE_MANIFEST",
              "DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
              "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
              "RETENTION": "RETENTION_ONLY"}
STATUSES = {"COMPLETE", "FAILED", "CANCELLED", "BLOCKED", "UNKNOWN"}


@dataclass(frozen=True, slots=True)
class DataView:
    manifest: DatasetManifest
    source_digest: str
    records_json: tuple[str, ...]

    @classmethod
    def create(cls, namespace_id, role, view, source_digest, rows):
        data = tuple(canonical(r).decode() for r in rows)
        identity = digest({"namespace": namespace_id, "role": role, "view": view,
                           "source": source_digest, "rows": [loads(r) for r in data]})
        return cls(DatasetManifest(identity, role, view, namespace_id), source_digest, data)

    def __post_init__(self):
        sha256(self.source_digest)
        require(type(self.records_json) is tuple, "immutable rows required")
        rows = [loads(r) for r in self.records_json]
        require(all(isinstance(r, dict) and r.get("role") == self.manifest.role
                    for r in rows), "role mismatch")
        require(all(canonical(r).decode() == raw for r, raw in zip(rows, self.records_json)),
                "noncanonical row")
        expected = digest({"namespace": self.manifest.namespace, "role": self.manifest.role,
                           "view": self.manifest.view, "source": self.source_digest, "rows": rows})
        require(expected == self.manifest.manifest_digest, "view digest mismatch")
        if self.manifest.view == "FIT_PROMPTS_ONLY":
            require(all(set(r) == {"id", "group", "role", "direction", "source"} for r in rows),
                    "prompt view includes supervision")

    @property
    def rows(self):
        return [loads(r) for r in self.records_json]


def import_jsonl(path, namespace_id="engineering_fixture"):
    """Validate locally, then construct a native in-memory HF Dataset."""
    namespace(namespace_id)
    from datasets import Dataset, Features, Value
    rows = read_rows(Path(path))
    checked = check_data(rows)
    # Keep canonical source records, including extra fields; use explicit index columns.
    dataset = Dataset.from_list(
        [{"id": r["id"], "group": r["group"], "role": r["role"], "direction": r["direction"],
          "record_json": canonical(r).decode()} for r in rows],
        features=Features({k: Value("string") for k in ("id", "group", "role", "direction", "record_json")}))
    require(len(dataset) == len(rows), "native import denominator mismatch")
    seen, duplicates = {}, []
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["id"])
        key = (r["role"], r["direction"], normalized(r["source"]), normalized(r["target"]))
        if key in seen:
            duplicates.append({"id": r["id"], "first_id": seen[key], "role": r["role"],
                               "group": r["group"]})
        else:
            seen[key] = r["id"]
    return {"dataset": dataset, "namespace": namespace_id, "report": checked,
            "groups": dict(groups), "duplicates": duplicates,
            "source_digest": checked["records_digest"], "data_admission": "UNKNOWN",
            "acquisition_policy": "NEVER"}


def preview(inventory, role=None, limit=20):
    require(type(limit) is int and 0 <= limit <= 100, "invalid preview limit")
    require(role is None or role in ROLES, "invalid role")
    ds = inventory["dataset"]
    if role is not None:
        ds = ds.filter(lambda row: row["role"] == role, load_from_cache_file=False)
    return {"total": len(ds), "rows": [loads(r["record_json"]) for r in ds.select(range(min(limit, len(ds))))],
            "data_admission": "UNKNOWN"}


def role_view(inventory, role, *, deduplicate=False):
    require(role in ROLES and type(deduplicate) is bool, "invalid view policy")
    require(inventory["report"]["structural_status"] == "PASS_STRUCTURAL",
            "cross-role overlap requires resolution before worker view")
    ds = inventory["dataset"]
    all_rows = [loads(r["record_json"]) for r in ds]
    require(digest(all_rows) == inventory["source_digest"], "inventory drift")
    selected = ds.filter(lambda row: row["role"] == role, load_from_cache_file=False)
    rows = [loads(r["record_json"]) for r in selected]
    # Explicit opt-in; do not silently change the evaluation denominator.
    if deduplicate:
        require(role == "FIT", "evaluation denominator cannot be deduplicated implicitly")
        seen, result = set(), []
        for r in rows:
            key = (r["direction"], normalized(r["source"]), normalized(r["target"]))
            if key not in seen:
                result.append(r)
                seen.add(key)
        rows = result
    return DataView.create(inventory["namespace"], role, ROLE_VIEWS[role],
                           inventory["source_digest"], rows)


def fit_prompts(fit):
    require(isinstance(fit, DataView) and fit.manifest.view == "FIT_SOURCE_MANIFEST",
            "FIT source view required")
    rows = [{k: r[k] for k in ("id", "group", "role", "direction", "source")} for r in fit.rows]
    return DataView.create(fit.manifest.namespace, "FIT", "FIT_PROMPTS_ONLY",
                           fit.manifest.manifest_digest, rows)


def _controls(controls):
    keys = {"seed", "rank", "learning_rate", "max_steps", "trainable_parameters_digest",
            "token_tolerance", "update_tolerance"}
    require(type(controls) is dict and set(controls) == keys, "matched controls required")
    require(type(controls["seed"]) is int, "invalid seed")
    require(type(controls["rank"]) is int and 1 <= controls["rank"] <= 64, "invalid rank")
    require(type(controls["max_steps"]) is int and controls["max_steps"] > 0, "invalid max_steps")
    lr = controls["learning_rate"]
    require(type(lr) in (int, float) and isfinite(lr) and lr > 0, "invalid learning rate")
    for k in ("token_tolerance", "update_tolerance"):
        require(type(controls[k]) is int and controls[k] >= 0, "invalid tolerance")
    sha256(controls["trainable_parameters_digest"])


def match_supervision(fit, generated, raw_rows, protocol, student, controls):
    """Construct matched views before training; actual receipt comparability remains E01/W01.

    G01 output rows: id, status, text. The declared GeneratedDataset binds the exact
    raw list and prompt view. W01 authenticates its service-issued producer receipt.
    """
    prompts = fit_prompts(fit)
    ns = fit.manifest.namespace
    require(isinstance(generated, GeneratedDataset) and generated.namespace == ns,
            "generated dataset namespace mismatch")
    require(generated.fit_prompt_digest == prompts.manifest.manifest_digest,
            "generated prompt view mismatch")
    require(isinstance(protocol, EvaluationProtocol) and protocol.role == "DEV_SELECTION",
            "DEV comparison protocol required")
    require(isinstance(student, ModelRef) and student.role == "student", "student required")
    _controls(controls)
    require(type(raw_rows) is list and generated.artifact_digest == digest(raw_rows),
            "generated artifact digest mismatch")
    source = fit.rows
    require(all(r.get("origin") != "selected_teacher" for r in source),
            "reference FIT cannot contain selected-teacher supervision")
    ids = {r["id"] for r in source}
    require(len(ids) == len(source), "duplicate FIT identity")
    by_id = {}
    for r in raw_rows:
        require(type(r) is dict and {"id", "status", "text"} <= set(r), "invalid generated row")
        key, status, text = r["id"], r["status"], r["text"]
        require(isinstance(key, str) and key in ids and key not in by_id,
                "unexpected or duplicate generation id")
        require(isinstance(status, str) and status in STATUSES, "invalid generation status")
        require(isinstance(text, str), "generated text must be string")
        by_id[key] = r
    failures, bad_groups = {}, set()
    for r in source:
        g = by_id.get(r["id"])
        reason = ("MISSING_GENERATION" if g is None else
                  g["status"] if g["status"] != "COMPLETE" else
                  "EMPTY_GENERATION" if not g["text"].strip() else None)
        if reason is not None:
            failures[r["id"]] = reason
            bad_groups.add(r["group"])
    retained = [r for r in source if r["group"] not in bad_groups]
    exclusions = [{"id": r["id"], "group": r["group"],
                   "reason": failures.get(r["id"], "SCENARIO_FAMILY_EXCLUDED")}
                  for r in source if r["group"] in bad_groups]
    report = {"original_rows": len(source), "matched_rows": len(retained),
              "original_groups": len({r["group"] for r in source}),
              "matched_groups": len({r["group"] for r in retained}),
              "exclusions": exclusions, "data_admission": "UNKNOWN",
              "qualification": "DECLARED_NOT_AUTHENTICATED",
              "protocol_digest": protocol.protocol_digest,
              "generated_receipt_digest": record_identity(generated),
              "controls": loads(canonical(controls).decode())}
    if not retained:
        return {"state": "INCOMPARABLE", "report": report, "budget": None,
                "reference": None, "teacher": None}
    common = digest({"fit": fit.manifest.manifest_digest, "generated": record_identity(generated),
                     "protocol": protocol.protocol_digest, "ids": [r["id"] for r in retained],
                     "exclusions": exclusions})
    reference = DataView.create(ns, "FIT", "FIT_MATCHED_REFERENCE", common, retained)
    teacher_rows = [dict(r, target=by_id[r["id"]]["text"], origin="selected_teacher") for r in retained]
    teacher = DataView.create(ns, "FIT", "FIT_MATCHED_TEACHER", common, teacher_rows)
    budget = MatchedBudgetPlan(ns, common, reference.manifest.manifest_digest,
                               teacher.manifest.manifest_digest, student.content_digest,
                               student.tokenizer_digest, digest(controls))
    return {"state": "MATCHED_PLAN", "report": report, "budget": budget,
            "reference": reference, "teacher": teacher}
