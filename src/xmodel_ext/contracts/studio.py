"""Pure goal-to-method planning and versioned Recipe template descriptions.

No execution, downloads or qualification claims. Templates are versioned presets
and metadata over RecipeDefinition; parameter resolution delegates to
RecipeDefinition.resolve_parameters and plans delegate to build_plan.
"""
from dataclasses import asdict, dataclass, field as dc_field, is_dataclass
from types import MappingProxyType
import re
from .legacy import ContractError, require, digest, loads, canonical
from . import method_pool
from .recipe import RecipeDefinition, FieldError, intersect_ranges, numeric, parameter_diff

VERSION = "studio-goal-v1"
GOALS = ("domain_quality", "parameter_reduction", "deployment_size")

_REVISION_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[A-Za-z]{4})?\Z")
_PRIORITY = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
_REVISION_KINDS = frozenset({"objective", "model", "dataset", "template", "plan", "environment", "run"})


def _revision_id(value, field):
    require(isinstance(value, str) and _REVISION_ID.fullmatch(value) is not None, "invalid " + field)


@dataclass(frozen=True, slots=True)
class RevisionRef:
    """Project-scoped immutable reference shared by R6 domain records."""
    project_id: str
    kind: str
    id: str
    revision: int
    digest: str

    def __post_init__(self):
        require(isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128, "project_id required")
        require(self.kind in _REVISION_KINDS, "unsupported revision kind")
        _revision_id(self.id, "revision id")
        require(type(self.revision) is int and self.revision >= 1, "invalid revision")
        require(isinstance(self.digest, str) and re.fullmatch(r"[0-9a-f]{64}", self.digest) is not None,
                "invalid revision digest")


@dataclass(frozen=True, slots=True)
class Objective:
    languages: tuple[str, ...]
    domain: str
    deployment: str
    quality_priorities: tuple[str, ...]
    comparator: RevisionRef | None = None

    def __post_init__(self):
        require(type(self.languages) is tuple and 1 <= len(self.languages) <= 16 and
                all(isinstance(x, str) and _LANGUAGE.fullmatch(x) is not None for x in self.languages) and
                len(set(self.languages)) == len(self.languages), "invalid objective languages")
        require(isinstance(self.domain, str) and 0 < len(self.domain.strip()) <= 120, "objective domain required")
        require(isinstance(self.deployment, str) and 0 < len(self.deployment.strip()) <= 120,
                "objective deployment required")
        require(type(self.quality_priorities) is tuple and 1 <= len(self.quality_priorities) <= 8 and
                all(isinstance(x, str) and _PRIORITY.fullmatch(x) is not None for x in self.quality_priorities) and
                len(set(self.quality_priorities)) == len(self.quality_priorities), "invalid quality priorities")
        require(self.comparator is None or isinstance(self.comparator, RevisionRef), "invalid objective comparator")

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict and set(value) <= {"languages", "domain", "deployment", "quality_priorities", "comparator"},
                "missing or unsupported objective fields")
        require(set(value) == {"languages", "domain", "deployment", "quality_priorities", "comparator"},
                "missing or unsupported objective fields")
        comparator = value["comparator"]
        if comparator is not None:
            require(type(comparator) is dict and set(comparator) == {"project_id", "kind", "id", "revision", "digest"},
                    "invalid comparator reference")
            comparator = RevisionRef(**comparator)
        require(type(value["languages"]) is list and type(value["quality_priorities"]) is list,
                "objective lists required")
        return cls(tuple(value["languages"]), value["domain"], value["deployment"],
                   tuple(value["quality_priorities"]), comparator)

    def to_dict(self):
        return loads(canonical(asdict(self)).decode())


@dataclass(frozen=True, slots=True)
class ObjectiveRevision:
    ref: RevisionRef
    objective: Objective

    def to_dict(self):
        return {"project_id": self.ref.project_id, "kind": self.ref.kind, "id": self.ref.id,
                "revision": self.ref.revision, "digest": self.ref.digest,
                "objective": self.objective.to_dict()}


def new_objective_revision(project_id, objective_id, revision, objective):
    require(isinstance(objective, Objective), "typed objective required")
    require(objective.comparator is None or objective.comparator.project_id == project_id,
            "cross-project objective comparator")
    body = {"project_id": project_id, "kind": "objective", "id": objective_id, "revision": revision,
            "objective": objective.to_dict()}
    _revision_id(objective_id, "objective id")
    require(type(revision) is int and revision >= 1, "invalid objective revision")
    ref = RevisionRef(project_id, "objective", objective_id, revision, digest(body))
    return ObjectiveRevision(ref, objective)

METHODS = {
 "response_kd":{"family":"distillation","owner":"ST01","data":[{"role":"FIT","purpose":"teacher_supervision","schema":"instruction_or_translation"}]},
 "lora_sft":{"family":"fine_tuning","owner":"ST02","data":[{"role":"FIT","purpose":"domain_supervision","schema":"instruction_or_translation"}]},
 "structured_prune":{"family":"pruning","owner":"ST03","data":[{"role":"FIT","purpose":"pruning_calibration","schema":"representative_inputs"}]},
 "ptq":{"family":"quantization","owner":"ST04","data":[{"role":"FIT","purpose":"quantization_calibration","schema":"representative_inputs"}]},
 "evaluate":{"family":"evaluation","owner":"EV01","data":[{"role":"DEV_SELECTION","purpose":"development_comparison","schema":"task_reference"},{"role":"RETENTION","purpose":"retention","schema":"task_reference"}]}
}

def _int(value,name):
    require(value is None or type(value) is int and value>0,"invalid "+name)
    return value

def plan_goal(domain,goals,*,teacher="deepseek-flash",base_parameters=None,target_parameters=None,
              target_bytes=None,available_bytes=None):
    require(isinstance(domain,str) and 0<len(domain.strip())<=120,"domain required")
    require(type(goals) is list and 1<=len(goals)<=3 and all(isinstance(g,str) and g in GOALS for g in goals)
            and len(set(goals))==len(goals),"invalid goals")
    require(teacher in {"deepseek-flash","local","none"},"unsupported teacher choice")
    base_parameters=_int(base_parameters,"base parameters")
    target_parameters=_int(target_parameters,"target parameters")
    target_bytes=_int(target_bytes,"target bytes")
    available_bytes=_int(available_bytes,"available bytes")
    goals=[g for g in GOALS if g in goals]
    blockers=[]
    if "parameter_reduction" in goals:
        if base_parameters is None or target_parameters is None: blockers.append("PARAMETER_TARGET_UNVERIFIED")
        elif target_parameters>=base_parameters: blockers.append("TARGET_NOT_SMALLER_THAN_BASE")
    if "deployment_size" in goals and target_bytes is None: blockers.append("DEPLOYMENT_TARGET_UNSPECIFIED")
    if available_bytes is None:blockers.append("RESOURCE_BUDGET_UNKNOWN")
    steps=["evaluate"]
    if "parameter_reduction" in goals:steps.append("structured_prune")
    if "domain_quality" in goals or "parameter_reduction" in goals:
        if teacher!="none":steps.append("response_kd")
        steps.append("lora_sft")
    if "deployment_size" in goals:steps.append("ptq")
    steps.append("evaluate")
    rows=[];requirements=[]
    for i,key in enumerate(steps):
        method=METHODS[key]
        rows.append({"index":i,"method":key,"family":method["family"],"owner":method["owner"],
                     "state":"UNVERIFIED","runnable":False,"reason":"Native route and selected assets must be qualified"})
        for d in method["data"]:
            if d not in requirements:requirements.append(dict(d))
    spec={"version":VERSION,"domain":domain.strip(),"goals":goals,"teacher":teacher,
          "base_parameters":base_parameters,"target_parameters":target_parameters,"target_bytes":target_bytes,
          "available_bytes":available_bytes,"steps":rows,"data_requirements":requirements,
          "blockers":blockers,"state":"PROPOSAL_ONLY","runnable":False,"training_authorized":False}
    return dict(spec,proposal_id=digest(spec))


TEMPLATE_VERSION = "studio-templates-v1"
TEMPLATE_EDITABLE_PARAMETERS = ("rank", "learning_rate", "max_steps")

_PRESETS = MappingProxyType({
    "teacher-assisted-lora": MappingProxyType({
        "template_id": "teacher-assisted-lora",
        "version": "1.1.0",
        "title": "教师辅助领域 LoRA 特化",
        "method_id": "lora_sft",
        # Required by the Recipe graph but intentionally not in T01's editable set.
        "defaults": MappingProxyType({"max_new_tokens": 4}),
    }),
})
_ALIASES = MappingProxyType({"lora_sft": "teacher-assisted-lora"})


def _canonical_template_id(template_id):
    if not isinstance(template_id, str):
        raise FieldError("template_id", "template_id must be a string", None, code="UNKNOWN_TEMPLATE")
    key = _ALIASES.get(template_id, template_id)
    if key not in _PRESETS:
        raise FieldError("template_id", "unknown template", None, code="UNKNOWN_TEMPLATE",
                         allowed=sorted(_PRESETS))
    return key


def _builtin_recipe():
    from .builtin import teacher_assisted_lora
    return teacher_assisted_lora()


def _json_copy(value):
    return loads(canonical(value).decode())


def _binding_copy(value):
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return _json_copy(asdict(value))
    try:
        return _json_copy(value)
    except (TypeError, ValueError) as exc:
        raise FieldError("resource_binding", "resource binding must be JSON-serializable",
                         None, code="INVALID_RESOURCE_BINDING") from exc


def _infer_method_id(raw):
    caps = {s["capability"] for s in raw["stages"]}
    bound = {ref[6:] for s in raw["stages"] if s["capability"] == "training.lora_sft"
             for ref in s.get("parameters", {}).values()}
    if "training.lora_sft" in caps and "rank" in bound:
        return "lora_sft"
    if "pruning.depth_recovery" in caps:
        return "prune_recovery"
    return None


def _method_profile(method_id, raw):
    if method_id == "lora_sft":
        return {"method_id": "lora_sft", "method_family": "fine_tuning",
                "training_objective": "sft", "adaptation_method": "lora"}
    if method_id == "full_sft":
        return {"method_id": "full_sft", "method_family": "fine_tuning",
                "training_objective": "sft", "adaptation_method": "full"}
    family = method_pool.METHODS[method_id].family if method_id in method_pool.METHODS else None
    if family == "fine_tuning" and method_id in {"qlora", "selective_training", "dapt", "tapt"}:
        objective = "sft"
    elif family in {"distillation", "pruning", "quantization"}:
        objective = family
    else:
        objective = None
    adaptation = "lora" if method_id in {"qlora", "dora", "adalora"} else None
    return {"method_id": method_id, "method_family": family,
            "training_objective": objective, "adaptation_method": adaptation}


def _preset_for(tid, raw):
    if tid in _PRESETS:
        return _PRESETS[tid]
    profile = _method_profile(_infer_method_id(raw), raw)
    return {"template_id": tid, "version": raw["revision"], "title": raw["title"],
            "method_id": profile["method_id"], "defaults": {}}


def _candidate_stage_entry(method_id):
    m = method_pool.METHODS[method_id]
    profile = _method_profile(method_id, {})
    return {
        "method_id": method_id, "family": m.family, "owner": m.owner,
        "training_objective": profile["training_objective"],
        "adaptation_method": profile["adaptation_method"],
        "parameter_schema": method_pool.parameter_spec(method_id),
        "parameter_scope": "ADVISORY_NOT_NATIVE_MAPPING",
        "stage_role": "sft_training" if profile["training_objective"] == "sft" else m.family,
        "source": f"method_pool.METHODS[{method_id!r}] / parameter_spec",
        "state": "CANDIDATE_ONLY", "runnable": False, "native_verified": False,
    }


def _stage_candidates():
    groups = {
        "fine_tuning": ("full_sft", "lora_sft"),
        "distillation": ("response_kd", "logits_kd"),
        "pruning": ("layer_prune", "ffn_prune"),
        "quantization": ("rtn", "gptq"),
    }
    return {family: [_candidate_stage_entry(mid) for mid in ids] for family, ids in groups.items()}


def _stage_role(capability):
    if capability == "training.lora_sft":
        return "sft_training_lora"
    if capability == "generation.teacher_response":
        return "teacher_text_supervision_generation"
    if capability.startswith("data."):
        return "data"
    if capability.startswith("evaluation."):
        return "evaluation"
    if capability.startswith("model."):
        return "export"
    return "other"


def describe_template(template_id=None, *, recipe=None):
    """Deterministic static description of a versioned Recipe template.

    Native editable specs are limited to Recipe-wired rank/learning_rate/max_steps.
    Other Recipe parameters and unwired LoRA settings are explicitly read-only and
    carry default/range sources. No parameter here modifies the Recipe v1 schema.
    """
    if recipe is not None and not isinstance(recipe, RecipeDefinition):
        raise FieldError("recipe", "recipe must be a validated RecipeDefinition", None, code="INVALID_RECIPE")
    if recipe is None:
        tid = _canonical_template_id(template_id or "teacher-assisted-lora")
        base_recipe = _builtin_recipe()
        custom_recipe = False
    else:
        raw_id = loads(recipe.canonical_json)["recipe_id"]
        if template_id is None:
            tid = _ALIASES.get(raw_id, raw_id)
        elif isinstance(template_id, str):
            tid = _ALIASES.get(template_id, template_id)
        else:
            raise FieldError("template_id", "template_id must be a string", None, code="UNKNOWN_TEMPLATE")
        base_recipe = recipe
        custom_recipe = True
    raw = loads(base_recipe.canonical_json)
    preset = _preset_for(tid, raw)
    method_id = preset.get("method_id") or _infer_method_id(raw)
    profile = _method_profile(method_id, raw)
    preset_defaults = dict(preset.get("defaults", {}))

    recipe_specs = base_recipe.describe_parameters()
    native_ranges = method_pool.native_training_ranges()
    advisory = method_pool.parameter_spec(method_id) if method_id in method_pool.METHODS else {}

    recipe_parameters = {}
    for key, spec in recipe_specs.items():
        info = _json_copy(spec)
        editable = (key in TEMPLATE_EDITABLE_PARAMETERS and info["native_wired"]
                    and bool(info["bindings"])
                    and all(b["parameter"] == key for b in info["bindings"]))
        if info["has_default"]:
            default, default_source = spec["default"], f"recipe.parameters.{key}.default"
        elif key in advisory:
            default = advisory[key]["default"]
            default_source = f"method_pool.parameter_spec({method_id!r}).{key}.default"
        elif key in preset_defaults:
            default, default_source = preset_defaults[key], f"template.preset.defaults.{key}"
        else:
            default, default_source = None, None

        rng = info["range"]
        range_sources = list(info["sources"]["range"])
        if editable and key in native_ranges:
            rng = intersect_ranges(rng, native_ranges[key])
            range_sources.append("native_training_spec(FullSFTSpec/native_parameter)")
        reason = (info["reason"] if editable else
                  "unwired_in_recipe_no_native_stage_binding" if not info["native_wired"]
                  else "native_wired_but_outside_t01_editable_allowlist")
        info.update({
            "default": default, "value": default, "default_source": default_source,
            "range": rng, "editable": editable, "read_only": not editable, "reason": reason,
            "source": default_source or info["source"],
            "schema_source": f"recipe.parameters.{key}",
            "sources": {"default": default_source, "range": range_sources,
                        "schema": f"recipe.parameters.{key}"},
            "advisory_default": advisory[key]["default"] if key in advisory else None,
            "advisory_range": ({k: advisory[key][k] for k in ("type", "minimum", "maximum")}
                               if key in advisory else None),
        })
        info.pop("minimum", None)
        info.pop("maximum", None)
        info.pop("exclusiveMinimum", None)
        for bound in ("minimum", "maximum", "exclusiveMinimum"):
            if bound in rng:
                info[bound] = rng[bound]
        recipe_parameters[key] = info

    editable_names = [k for k in TEMPLATE_EDITABLE_PARAMETERS
                      if k in recipe_parameters and recipe_parameters[k]["editable"]]
    native_editable_specs = {k: recipe_parameters[k] for k in editable_names}
    read_only_parameters = {k: v for k, v in recipe_parameters.items() if v["read_only"]}

    unwired = {}
    if profile["adaptation_method"] == "lora":
        unwired.update(method_pool.lora_unwired_parameters())
    for key, item in advisory.items():
        if key not in recipe_parameters and key not in unwired:
            rng = {k: item[k] for k in ("type", "minimum", "maximum")}
            unwired[key] = {
                "name": key, "field": key, "type": item["type"], "default": item["default"],
                "value": item["default"], "range": rng, "minimum": item["minimum"],
                "maximum": item["maximum"], "read_only": True, "editable": False,
                "native_wired": False, "recipe_wired": False, "in_recipe_schema": False,
                "source": f"method_pool.parameter_spec({method_id!r}).{key}",
                "default_source": f"method_pool.parameter_spec({method_id!r}).{key}.default",
                "reason": "advisory_method_pool_parameter_not_bound_to_recipe_native_stage",
            }
    for key, info in recipe_parameters.items():
        if not info["native_wired"] and key not in unwired:
            unwired[key] = _json_copy(info)

    for item in unwired.values():
        item.setdefault("in_recipe_schema", False)
        if item.get("value_rule") == "2 * rank" and "rank" in native_editable_specs:
            rank_spec = native_editable_specs["rank"]
            rank_default = rank_spec["default"]
            item["default"] = 2 * rank_default if type(rank_default) is int else None
            item["value"] = item["default"]
            rr = rank_spec["range"]
            alpha_range = {"type": "integer"}
            if "minimum" in rr:
                alpha_range["minimum"] = 2 * rr["minimum"]
            if "maximum" in rr:
                alpha_range["maximum"] = 2 * rr["maximum"]
            item["range"] = alpha_range

    read_only_parameters.update({k: v for k, v in unwired.items() if k not in read_only_parameters})
    stages = [{"id": s["id"], "capability": s["capability"], "tool_group": s["tool_group"],
               "stage_role": _stage_role(s["capability"]),
               "parameters": dict(s.get("parameters", {}))} for s in raw["stages"]]
    body = {
        "template_format_version": TEMPLATE_VERSION, "template_id": tid,
        "version": raw["revision"] if custom_recipe else preset["version"],
        "source_template_version": preset["version"],
        "title": preset.get("title") or raw["title"], "schema_version": raw["schema_version"],
        "recipe_id": raw["recipe_id"], "recipe_revision": raw["revision"],
        "recipe_digest": base_recipe.identity,
        "objective": raw["objective"], "training_objective": profile["training_objective"],
        "adaptation_method": profile["adaptation_method"], "method_id": method_id,
        "method_family": profile["method_family"], "method_refs": list(raw["method_refs"]),
        "status": raw.get("status"), "inputs": _json_copy(raw["inputs"]), "stages": stages,
        "editable_parameters": editable_names, "parameter_schema": native_editable_specs,
        "native_editable_specs": native_editable_specs, "recipe_parameters": recipe_parameters,
        "read_only_parameters": read_only_parameters, "unwired_parameters": unwired,
        "stage_candidates": _stage_candidates(),
        "notes": [
            "SFT training objective and LoRA adaptation method are separate descriptors.",
            "Only Recipe-wired rank, learning_rate and max_steps are editable template overrides in T01.",
            "Unwired parameters are read-only; native values such as lora_alpha=2*rank derive inside the native adapter.",
            "Distillation and quantization are listed as separate non-runnable candidate stages, never merged into LoRA parameters.",
        ],
        "execution_contract": "RecipeDefinition", "runnable": False, "training_authorized": False,
    }
    return {**body, "description_digest": digest(body)}


def list_templates():
    """Return deterministic summaries of registered built-in template presets."""
    rows = []
    for tid in sorted(_PRESETS):
        d = describe_template(tid)
        rows.append({k: _json_copy(d[k]) if isinstance(d[k], (dict, list)) else d[k] for k in (
            "template_id", "version", "title", "recipe_id", "recipe_revision", "recipe_digest",
            "method_id", "training_objective", "adaptation_method", "editable_parameters",
            "runnable", "training_authorized")})
    return rows


def template_catalog():
    body = {"version": TEMPLATE_VERSION, "scope": "TEMPLATE_CONTRACT_ONLY",
            "templates": [describe_template(tid) for tid in sorted(_PRESETS)],
            "algorithm_stages": _stage_candidates(), "execution_contract": "RecipeDefinition",
            "runnable": False, "training_authorized": False}
    return {**body, "catalog_digest": digest(body)}


@dataclass(frozen=True)
class ResolvedTemplate:
    """Resolved Recipe plus parameters, diff and JSON-safe snapshot."""

    recipe: RecipeDefinition
    parameters: dict
    diff: dict
    snapshot: dict
    overrides: dict
    base_overrides: dict

    def __getitem__(self, key):
        if key in ("recipe", "parameters", "diff", "snapshot", "overrides", "base_overrides"):
            return getattr(self, key)
        return self.snapshot[key]

    def to_dict(self):
        return _json_copy(self.snapshot)

    def build_plan(self, project_id, namespace, inputs, adapters):
        """Consume through RecipeDefinition.build_plan with no dropped overrides."""
        return self.recipe.build_plan(project_id, namespace, inputs, adapters, self.parameters)


def _range_value_error(field, value, rng):
    if not numeric(value, rng.get("type")):
        return FieldError(field, "wrong parameter type", rng, code="INVALID_PARAMETER_TYPE")
    checks = (("minimum", lambda x, b: x >= b), ("maximum", lambda x, b: x <= b),
              ("exclusiveMinimum", lambda x, b: x > b))
    for bound, ok in checks:
        if bound in rng and not ok(value, rng[bound]):
            return FieldError(field, "parameter out of range", rng, code="PARAMETER_OUT_OF_RANGE")
    return None


def _resolve_impl(tid, recipe, overrides, *, version=None, model_ref=None, data_refs=None,
                  base_overrides=None, revision=None, change_note=None):
    raw = loads(recipe.canonical_json)
    preset = _preset_for(tid, raw)
    if version is not None and version != preset["version"]:
        raise FieldError("version", "template version mismatch", None,
                         code="TEMPLATE_VERSION_MISMATCH", allowed=[preset["version"]])
    desc = describe_template(tid, recipe=recipe)
    recipe_parameters = desc["recipe_parameters"]
    unwired = desc["unwired_parameters"]
    editable_names = desc["editable_parameters"]
    all_known = sorted(set(recipe_parameters) | set(unwired))

    overrides = {} if overrides is None else overrides
    base_overrides = {} if base_overrides is None else base_overrides
    if type(overrides) is not dict:
        raise FieldError("overrides", "parameter overrides must be a dict", None, code="INVALID_OVERRIDES")
    if type(base_overrides) is not dict:
        raise FieldError("base_overrides", "base parameter overrides must be a dict", None,
                         code="INVALID_OVERRIDES")

    errors = []
    for key in sorted(overrides, key=lambda k: str(k)):
        if key not in all_known:
            errors.append(FieldError(key, "unknown parameter override", None,
                                     code="UNKNOWN_PARAMETER", allowed=editable_names))
        elif key not in editable_names:
            info = recipe_parameters.get(key) or unwired.get(key) or {}
            errors.append(FieldError(key, "parameter is read-only for template overrides",
                                     info.get("range"), code="READ_ONLY_PARAMETER",
                                     allowed=editable_names))
        else:
            err = _range_value_error(key, overrides[key], desc["native_editable_specs"][key]["range"])
            if err is not None:
                errors.append(err)
    for key in sorted(base_overrides, key=lambda k: str(k)):
        if key not in all_known:
            errors.append(FieldError(key, "unknown base parameter field", None,
                                     code="UNKNOWN_PARAMETER", allowed=editable_names))
        elif key not in editable_names:
            info = recipe_parameters.get(key) or unwired.get(key) or {}
            errors.append(FieldError(key, "base parameter is read-only for template overrides",
                                     info.get("range"), code="READ_ONLY_PARAMETER",
                                     allowed=editable_names))
        else:
            err = _range_value_error(key, base_overrides[key],
                                     desc["native_editable_specs"][key]["range"])
            if err is not None:
                errors.append(err)
    if errors:
        raise FieldError.from_errors(errors)

    defaults_fill = {k: info["default"] for k, info in recipe_parameters.items()
                     if not info["has_default"] and info["default"] is not None}
    base_input = {**defaults_fill, **base_overrides}
    for key, spec in raw["parameters"].items():
        if key not in base_input and "default" not in spec and key in overrides:
            base_input[key] = overrides[key]
    effective = {**defaults_fill, **base_overrides, **overrides}
    before = recipe.resolve_parameters(base_input)
    parameters = recipe.resolve_parameters(effective)
    if set(parameters) != set(raw["parameters"]) or any(parameters[k] != overrides[k] for k in overrides):
        raise FieldError("overrides", "override was not consumed by Recipe resolution", None,
                         code="PARAMETER_DROPPED")

    sources = {k: ("override" if k in overrides else "base_override" if k in base_overrides
                   else recipe_parameters[k]["default_source"] or "recipe.default") for k in parameters}
    diff = parameter_diff(before, parameters, sources=sources)

    if revision is not None:
        # Bake the complete resolved defaults so the cloned preset never drops base values.
        target_recipe = recipe.clone(revision, parameters)
        if target_recipe.resolve_parameters({}) != parameters:
            raise FieldError("revision", "cloned defaults do not reproduce resolved parameters",
                             None, code="CLONE_PARAMETER_MISMATCH")
    else:
        target_recipe = recipe
    target_raw = loads(target_recipe.canonical_json)

    snapshot_ro = _json_copy(desc["read_only_parameters"])
    for key, info in snapshot_ro.items():
        info["value"] = parameters[key] if key in parameters else info.get("default")
    snapshot_unwired = _json_copy(unwired)
    for key, info in snapshot_unwired.items():
        info["value"] = (2 * parameters["rank"] if key == "alpha" and type(parameters.get("rank")) is int
                         else info.get("default"))

    snapshot_body = {
        "snapshot_version": TEMPLATE_VERSION, "template_format_version": TEMPLATE_VERSION,
        "template_id": tid, "base_template_id": tid,
        "version": target_raw["revision"], "source_template_version": preset["version"],
        "parent_version": raw["revision"] if revision is not None else None,
        "parent_recipe_digest": recipe.identity if revision is not None else None,
        "change_note": change_note or "",
        "title": preset.get("title") or raw["title"], "schema_version": target_raw["schema_version"],
        "recipe_id": target_raw["recipe_id"], "recipe_revision": target_raw["revision"],
        "revision": target_raw["revision"], "recipe_digest": target_recipe.identity,
        "recipe_json": target_recipe.canonical_json, "order": list(target_recipe.order),
        "base_recipe_id": raw["recipe_id"], "base_recipe_revision": raw["revision"],
        "base_recipe_digest": recipe.identity, "base_recipe_json": recipe.canonical_json,
        "objective": target_raw["objective"], "training_objective": desc["training_objective"],
        "adaptation_method": desc["adaptation_method"], "method_id": desc["method_id"],
        "method_family": desc["method_family"], "inputs": desc["inputs"],
        "editable_parameters": desc["editable_parameters"],
        "native_editable_specs": desc["native_editable_specs"],
        "read_only_parameters": snapshot_ro, "unwired_parameters": snapshot_unwired,
        "stage_candidates": desc["stage_candidates"],
        "resource_bindings": {"model_ref": _binding_copy(model_ref), "data_refs": _binding_copy(data_refs)},
        "parameters": _json_copy(parameters), "resolved_parameters": _json_copy(parameters),
        "overrides": _json_copy(overrides), "base_overrides": _json_copy(base_overrides),
        "sources": _json_copy(sources), "diff": _json_copy(diff), "description_digest": desc["description_digest"],
        "config_valid": True, "execution_contract": "RecipeDefinition",
        "runnable": False, "training_authorized": False,
        "run_block_reason": "PREFLIGHT_AND_EXECUTION_ADMISSION_REQUIRED",
    }
    snapshot = {**snapshot_body, "snapshot_digest": digest(snapshot_body)}
    return ResolvedTemplate(recipe=target_recipe, parameters=parameters, diff=diff,
                            snapshot=snapshot, overrides=dict(overrides),
                            base_overrides=dict(base_overrides))


def resolve_template(template_id="teacher-assisted-lora", overrides=None, *, version=None,
                     model_ref=None, data_refs=None, base_overrides=None, revision=None,
                     change_note=None):
    """Resolve template overrides through RecipeDefinition.resolve_parameters.

    Returns a ResolvedTemplate whose .recipe is a RecipeDefinition, .parameters is
    the exact full Recipe parameter mapping, and .diff reports before/after values.
    Optional model_ref/data_refs record resource provenance only; typed inputs are
    still validated by RecipeDefinition.build_plan. Both overrides and base_overrides
    accept only editable allowlist fields; non-editable required Recipe defaults are
    filled internally through RecipeDefinition.resolve_parameters. Unknown,
    read-only and out-of-range values raise FieldError (a ValueError).
    """
    tid = _canonical_template_id(template_id)
    return _resolve_impl(tid, _builtin_recipe(), overrides, version=version, model_ref=model_ref,
                         data_refs=data_refs, base_overrides=base_overrides, revision=revision,
                         change_note=change_note)


def clone_template(template_id, revision, overrides=None, *, change_note=None, base_overrides=None,
                   model_ref=None, data_refs=None):
    """Clone a template preset into a new revision preserving parent version and values."""
    return resolve_template(template_id, overrides, base_overrides=base_overrides,
                            model_ref=model_ref, data_refs=data_refs,
                            revision=revision, change_note=change_note)


def template_snapshot(template_id="teacher-assisted-lora", overrides=None, *, version=None,
                      model_ref=None, data_refs=None, base_overrides=None, revision=None,
                      change_note=None):
    """Deterministic JSON-serializable snapshot of the resolved template preset."""
    return resolve_template(template_id, overrides, version=version, model_ref=model_ref,
                            data_refs=data_refs, base_overrides=base_overrides,
                            revision=revision, change_note=change_note).snapshot


def validate_template(template_id="teacher-assisted-lora", overrides=None, **options):
    """Non-raising validation: field errors carry range metadata and disable run."""
    try:
        resolved = resolve_template(template_id, overrides, **options)
    except FieldError as exc:
        return {"config_valid": False, "valid": False, "field_errors": exc.field_errors,
                "error": exc.to_dict(), "parameters": None, "diff": None,
                "runnable": False, "training_authorized": False}
    except ContractError as exc:
        return {"config_valid": False, "valid": False,
                "field_errors": [{"field": None, "reason": str(exc), "range": None,
                                  "code": "PARAMETER_RELATIONSHIP"}],
                "parameters": None, "diff": None, "runnable": False, "training_authorized": False}
    return {"config_valid": True, "valid": True, "field_errors": [],
            "parameters": resolved.parameters, "diff": resolved.diff,
            "recipe_digest": resolved.recipe.identity, "runnable": False,
            "training_authorized": False}


# ---------------------------------------------------------------------------
# R6 04B EffectiveConfig: compiled recipe+device parameter/backend projection.
# Pure contract data; never execution authority or runtime consumption proof.
# ---------------------------------------------------------------------------

EFFECTIVE_CONFIG_SCHEMA = "xmodel.r6.effective-config.v1"
EFFECTIVE_CONFIG_VERSION = "effective-config-v1"
EFFECTIVE_CONFIG_SCOPE = "EFFECTIVE_CONFIG"
_EFFECTIVE_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _eff_json(value):
    """Canonical JSON round-trip copy; rejects NaN/Infinity and non-string keys."""
    try:
        return loads(canonical(value).decode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ContractError("effective config values must be finite canonical JSON") from exc


@dataclass(frozen=True, slots=True)
class EffectiveConfig:
    """Immutable compiled backend configuration plus source trace and estimate.

    - ``parameters`` are the backend-consumed training parameters (``seed=0`` kept).
    - ``non_training_parameters`` / ``recipe_parameters`` keep recipe-stage values
      (e.g. decode ``max_new_tokens``) explicitly accounted for, never dropped.
    - ``trace`` distinguishes defaults, method layer, preset, override and actual
      values, native target paths and derived values. Compile-time mapping is
      never runtime consumption proof (``consumption_verified`` is always False).
    - ``identity`` / ``digest`` bind project, method/recipe identity, data role,
      backend, route, static device capability, parameters (incl. seed) and native
      config. They exclude trace source labels, display names, timestamps and
      transient free memory/disk observations (L2 digest rules).
    """

    backend: str = ""
    route: str = ""
    device: dict = dc_field(default_factory=dict)
    config: dict = dc_field(default_factory=dict)
    parameters: dict = dc_field(default_factory=dict)
    trace: dict = dc_field(default_factory=dict)
    defaults: dict = dc_field(default_factory=dict)
    preset_values: dict = dc_field(default_factory=dict)
    method_values: dict = dc_field(default_factory=dict)
    overrides: dict = dc_field(default_factory=dict)
    non_training_parameters: dict = dc_field(default_factory=dict)
    recipe_parameters: dict = dc_field(default_factory=dict)
    non_applied_defaults: dict = dc_field(default_factory=dict)
    resource_estimate: dict = dc_field(default_factory=dict)
    recipe_identity: str | None = None
    project_id: str | None = None
    data_role: str | None = None
    method_ref: dict | None = None
    preset_ref: dict | None = None
    recipe_ref: dict | None = None
    environment: dict | None = None
    model: dict | None = None
    route_details: dict = dc_field(default_factory=dict)
    consumption_contract: dict = dc_field(default_factory=dict)
    support: dict = dc_field(default_factory=dict)
    blockers: tuple = ()
    warnings: tuple = ()
    adaptation_requirements: list = dc_field(default_factory=list)
    config_valid: bool = True
    scope: str = EFFECTIVE_CONFIG_SCOPE
    schema: str = EFFECTIVE_CONFIG_SCHEMA
    version: str = EFFECTIVE_CONFIG_VERSION
    runnable: bool = False
    training_authorized: bool = False
    consumption_verified: bool = False

    def __post_init__(self):
        require(self.scope == EFFECTIVE_CONFIG_SCOPE, "invalid EffectiveConfig scope")
        require(self.schema == EFFECTIVE_CONFIG_SCHEMA and self.version == EFFECTIVE_CONFIG_VERSION,
                "unsupported EffectiveConfig schema/version")
        require(type(self.config_valid) is bool and self.config_valid is True,
                "invalid EffectiveConfig cannot be constructed (use validate_effective_config)")
        require(type(self.runnable) is bool and self.runnable is False,
                "EffectiveConfig never grants runnable=True")
        require(type(self.training_authorized) is bool and self.training_authorized is False,
                "EffectiveConfig never grants training_authorized=True")
        require(type(self.consumption_verified) is bool and self.consumption_verified is False,
                "compiled EffectiveConfig is never runtime-consumption verified")

        for name in ("device", "config", "parameters", "trace", "defaults", "preset_values",
                     "method_values", "overrides", "non_training_parameters", "recipe_parameters",
                     "non_applied_defaults", "resource_estimate", "route_details",
                     "consumption_contract", "support"):
            val = _eff_json(getattr(self, name))
            require(type(val) is dict, name + " must be a JSON object")
            object.__setattr__(self, name, val)
        for name in ("method_ref", "preset_ref", "recipe_ref", "environment", "model"):
            val = getattr(self, name)
            if val is not None:
                val = _eff_json(val)
                require(type(val) is dict, name + " must be a JSON object or None")
                object.__setattr__(self, name, val)

        object.__setattr__(self, "blockers", tuple(x for x in _eff_json(list(self.blockers)) if isinstance(x, str)))
        object.__setattr__(self, "warnings", tuple(x for x in _eff_json(list(self.warnings)) if isinstance(x, str)))
        adaptation = _eff_json(list(self.adaptation_requirements))
        require(all(type(x) is dict for x in adaptation), "adaptation_requirements entries must be objects")
        object.__setattr__(self, "adaptation_requirements", adaptation)

        require(isinstance(self.backend, str) and 0 < len(self.backend) <= 128, "EffectiveConfig backend required")
        require(isinstance(self.route, str) and 0 < len(self.route) <= 200, "EffectiveConfig route required")
        require(self.project_id is None or (isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128),
                "invalid EffectiveConfig project_id")
        require(self.data_role is None or self.data_role == "FIT",
                "training EffectiveConfig only accepts data_role='FIT'")
        require(self.recipe_identity is None or (isinstance(self.recipe_identity, str)
                and _EFFECTIVE_HEX64.fullmatch(self.recipe_identity) is not None),
                "invalid recipe_identity digest")

        require(self.device.get("device_type") in ("cpu", "cuda"), "device.device_type must be cpu or cuda")
        cc = self.device.get("compute_capability")
        require(cc is None or (type(cc) is list and len(cc) == 2
                               and all(type(x) is int and x >= 0 for x in cc)),
                "device.compute_capability must be [major, minor] or null")

        for name, value in self.parameters.items():
            require(isinstance(name, str) and name in self.trace, "parameter missing from trace: " + str(name))
            row = self.trace[name]
            require(type(row.get("targets")) is list and len(row["targets"]) >= 1,
                    "backend parameter has no native target path: " + name)
            require(row.get("actual") == value or canonical(row.get("actual")) == canonical(value),
                    "trace actual value disagrees with parameter: " + name)

    @property
    def parameter_trace(self):
        return self.trace

    @property
    def estimate(self):
        return self.resource_estimate

    @property
    def identity(self):
        return digest(self._identity_body())

    @property
    def digest(self):
        return self.identity

    def _identity_body(self):
        dev = self.device
        env_digest = (self.environment or {}).get("capability_digest")
        model_identity = None
        if self.model:
            model_identity = (self.model.get("content_digest") or self.model.get("digest")
                              or self.model.get("revision_digest"))
        return {
            "schema": self.schema, "version": self.version,
            "project_id": self.project_id, "data_role": self.data_role,
            "recipe_identity": self.recipe_identity,
            "backend": self.backend, "route": self.route,
            "device": {"device_type": dev.get("device_type"), "index": dev.get("index"),
                       "compute_capability": dev.get("compute_capability")},
            "environment_capability_digest": env_digest if isinstance(env_digest, str) else None,
            "model_identity": model_identity if isinstance(model_identity, str) else None,
            "parameters": self.parameters,
            "non_training_parameters": self.non_training_parameters,
            "recipe_parameters": self.recipe_parameters,
            "config": self.config,
        }

    def to_dict(self):
        body = asdict(self)
        body["blockers"] = list(self.blockers)
        body["warnings"] = list(self.warnings)
        body["adaptation_requirements"] = _eff_json(self.adaptation_requirements)
        mapped = {}
        for name, row in self.trace.items():
            mapped[name] = {
                "source": row.get("source"), "value": _eff_json(row.get("actual")),
                "actual": _eff_json(row.get("actual")), "default": _eff_json(row.get("default")),
                "preset": _eff_json(row.get("preset")), "override": _eff_json(row.get("override")),
                "targets": list(row.get("targets") or []),
                "target_values": _eff_json(row.get("target_values") or {}),
                "stage_targets": list(row.get("stage_targets") or []),
                "disposition": row.get("disposition"),
                "mapping_verified": True, "runtime_consumed": False,
            }
        body.update({
            "identity": self.identity, "digest": self.identity,
            "mapped_parameters": mapped, "estimate": _eff_json(self.resource_estimate),
        })
        return _eff_json(body)

    def __getitem__(self, key):
        if key == "parameter_trace":
            return self.trace
        return self.to_dict()[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, EffectiveConfig):
            return value
        require(type(value) is dict, "EffectiveConfig dict required")
        allowed = set(cls.__dataclass_fields__) | {
            "identity", "digest", "estimate", "mapped_parameters", "parameter_trace", "preset_parameters",
        }
        unknown = sorted(set(value) - allowed)
        require(not unknown, "unsupported EffectiveConfig fields: " + ", ".join(unknown))
        kwargs = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        if "trace" not in kwargs and "parameter_trace" in value:
            kwargs["trace"] = value["parameter_trace"]
        if "preset_values" not in kwargs and "preset_parameters" in value:
            kwargs["preset_values"] = value["preset_parameters"]
        if "resource_estimate" not in kwargs and "estimate" in value:
            kwargs["resource_estimate"] = value["estimate"]
        obj = cls(**kwargs)
        for key in ("identity", "digest"):
            claimed = value.get(key)
            if claimed is not None and claimed != obj.identity:
                raise FieldError(key, "EffectiveConfig digest mismatch (tampered or stale config)",
                                 None, code="DIGEST_MISMATCH")
        return obj


def compile_effective_config(recipe, device, **kwargs):
    """Compile recipe + device -> EffectiveConfig (lazy import avoids module cycle)."""
    from ..adapters.training.config import compile_effective_config as _compile
    return _compile(recipe, device, **kwargs)


compile_training_config = compile_effective_config


def validate_effective_config(recipe, device, **kwargs):
    """Non-raising EffectiveConfig compile check (never grants run authority)."""
    from ..adapters.training.config import validate_effective_config as _validate
    return _validate(recipe, device, **kwargs)


# ---------------------------------------------------------------------------
# R6 05C PlanRevision / Preflight / PlanConfirmation / StartRef value contracts.
#
# Pure immutable data. A plan preflight or local flag NEVER grants runnable,
# training_authorized, autostart or confirmation authority: confirmation only
# exists as a PlanConfirmation verified via a trusted server store or HMAC
# authority_key (`workflow.plan_compiler.verify_confirmation`).
# Canonical digests cover complete semantic bodies (graph nodes/edges/slots and
# EffectiveConfig identity recomputed from its canonical config/parameters, plus
# PlanRevision.state and Preflight blockers/environment freshness inputs) and
# exclude timestamps, display labels and caller diff context so identical inputs
# reproduce identical digests while any tamper is detected.
# ---------------------------------------------------------------------------

PLAN_SCHEMA = "xmodel.r6.plan.v1"
PLAN_VERSION = "plan-revision-v1"
PREFLIGHT_SCHEMA = "xmodel.r6.plan-preflight.v1"
PREFLIGHT_VERSION = "plan-preflight-v1"
CONFIRMATION_SCHEMA = "xmodel.r6.plan-confirmation.v1"
CONFIRMATION_VERSION = "plan-confirmation-v1"

PLAN_STATES = frozenset({"DRAFT", "BLOCKED", "READY", "FIXED"})
PREFLIGHT_STATES = frozenset({"BLOCKED", "READY"})
TASK_TYPES = frozenset({
    "fine_tuning", "from_scratch", "distillation", "compression",
    "evaluation", "data", "general",
})
TRAINING_TASK_TYPES = frozenset({"fine_tuning", "from_scratch", "distillation", "compression"})
PLAN_BINDING_NAMES = ("objective", "template", "model", "view", "environment", "acceptance")

TASK_TYPE_ALIASES = MappingProxyType({
    "fine_tuning": "fine_tuning", "fine_tune": "fine_tuning", "finetune": "fine_tuning",
    "fine-tuning": "fine_tuning", "sft": "fine_tuning", "lora_sft": "fine_tuning",
    "lora": "fine_tuning", "qlora": "fine_tuning", "full_sft": "fine_tuning",
    "full_fine_tuning": "fine_tuning", "微调": "fine_tuning",
    "from_scratch": "from_scratch", "from-scratch": "from_scratch", "scratch": "from_scratch",
    "pretrain": "from_scratch", "pretraining": "from_scratch", "从零训练": "from_scratch",
    "distillation": "distillation", "distill": "distillation", "kd": "distillation", "蒸馏": "distillation",
    "compression": "compression", "compress": "compression", "pruning": "compression",
    "quantization": "compression", "prune": "compression", "quantize": "compression", "压缩": "compression",
    "evaluation": "evaluation", "evaluate": "evaluation", "eval": "evaluation",
    "comparison": "evaluation", "compare": "evaluation", "评测": "evaluation",
    "data": "data", "dataset": "data", "data_generation": "data", "generation": "data",
    "data_factory": "data", "data_task": "data", "数据": "data", "数据任务": "data",
    "general": "general", "": "general",
})

# Required bindings by plan/task type ("按类型绑定目标、模板、模型、视图、环境、验收").
BINDING_REQUIREMENTS = MappingProxyType({
    "fine_tuning": MappingProxyType({
        "objective": True, "template": True, "model": True, "view": True,
        "environment": True, "acceptance": True}),
    "from_scratch": MappingProxyType({
        "objective": True, "template": True, "model": False, "view": True,
        "environment": True, "acceptance": True}),
    "distillation": MappingProxyType({
        "objective": True, "template": True, "model": True, "view": True,
        "environment": True, "acceptance": True}),
    "compression": MappingProxyType({
        "objective": True, "template": True, "model": True, "view": True,
        "environment": True, "acceptance": True}),
    "evaluation": MappingProxyType({
        "objective": False, "template": True, "model": True, "view": True,
        "environment": False, "acceptance": True}),
    "data": MappingProxyType({
        "objective": False, "template": True, "model": False, "view": False,
        "environment": False, "acceptance": False}),
    "general": MappingProxyType({
        "objective": False, "template": True, "model": False, "view": False,
        "environment": False, "acceptance": False}),
})

_PLAN_FALSE_FLAGS = ("runnable", "training_authorized", "autostart", "run_authorized",
                     "execution_authorized", "verified_runnable")


def normalize_task_type(value):
    """Normalize a task/plan type alias; unknown values raise FieldError."""
    require(isinstance(value, str), "task_type must be a string")
    key = value.strip().lower()
    if key in TASK_TYPE_ALIASES:
        return TASK_TYPE_ALIASES[key]
    if value.strip() in TASK_TYPE_ALIASES:
        return TASK_TYPE_ALIASES[value.strip()]
    raise FieldError("task_type", "unsupported task_type " + repr(value), None,
                     code="INVALID_TASK_TYPE", allowed=sorted(TASK_TYPES))


def binding_requirements(task_type):
    """Return a mutable copy of the six-binding requirement matrix for ``task_type``."""
    tt = normalize_task_type(task_type)
    return dict(BINDING_REQUIREMENTS[tt])


def _is_hex64_local(v):
    return isinstance(v, str) and _EFFECTIVE_HEX64.fullmatch(v) is not None


def _plan_json(value):
    try:
        return loads(canonical(value).decode("utf-8"))
    except (TypeError, ValueError, ContractError) as exc:
        raise ContractError("plan contract values must be finite canonical JSON") from exc


def _plan_dict(value, name):
    v = _plan_json(value)
    require(type(v) is dict, name + " must be a JSON object")
    return v


def _plan_dict_or_none(value, name):
    if value is None:
        return None
    return _plan_dict(value, name)


def _check_false_flags(value, label):
    for flag in _PLAN_FALSE_FLAGS:
        require(value.get(flag) is not True, label + " cannot claim " + flag)


def _recompute_bound_graph_digest(graph, task_type):
    """Recompute bound graph digest from canonical body (never trust stored digest string)."""
    if not isinstance(graph, dict):
        raise ContractError("plan graph must be a mapping")
    nodes = graph.get("nodes") or []
    require(type(nodes) is list, "graph.nodes must be a list")
    node_proj = []
    for n in nodes:
        require(type(n) is dict, "graph.nodes entries must be objects")
        # Exclude display title labels from graph identity; bind every semantic field.
        node_proj.append({k: _plan_json(v) for k, v in sorted(n.items())
                          if k not in ("title", "bound_digest")})
    node_proj.sort(key=lambda d: str(d.get("id", "")))
    slots_in = graph.get("slots") if isinstance(graph.get("slots"), dict) else {}
    slots_proj = {}
    for k in sorted(slots_in):
        s = slots_in[k]
        if isinstance(s, dict):
            slots_proj[k] = {sk: _plan_json(sv) for sk, sv in sorted(s.items())
                             if sk not in ("label", "title", "actual_port_label")}
        else:
            slots_proj[k] = _plan_json(s)
    body = {
        "project_id": graph.get("project_id"), "task_type": graph.get("task_type", task_type),
        "template_digest": graph.get("template_digest"),
        "nodes": node_proj, "edges": _plan_json(graph.get("edges") or []),
        "dependencies": _plan_json(graph.get("dependencies") or {}),
        "joins": _plan_json(graph.get("joins") or {}),
        "levels": _plan_json(graph.get("levels") or []),
        "slots": slots_proj,
        "parameters": _plan_json(graph.get("parameters") or {}),
    }
    return digest(body)


class StartRef:
    """Typed warm-start / checkpoint reference (e.g. Hy-MT ``J@3200``)."""

    __slots__ = ("project_id", "label", "step", "content_digest", "model_ref",
                 "base_digest", "tokenizer_digest", "adapter", "kind")

    _BODY_FIELDS = ("project_id", "kind", "label", "step", "content_digest",
                    "model_ref", "base_digest", "tokenizer_digest", "adapter")

    def __init__(self, project_id, label, step=None, content_digest=None, model_ref=None,
                 base_digest=None, tokenizer_digest=None, adapter=None, kind="checkpoint"):
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "content_digest", content_digest)
        object.__setattr__(self, "model_ref", model_ref)
        object.__setattr__(self, "base_digest", base_digest)
        object.__setattr__(self, "tokenizer_digest", tokenizer_digest)
        object.__setattr__(self, "adapter", adapter)
        object.__setattr__(self, "kind", kind)
        self.__post_init__()

    def __post_init__(self):
        require(isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128,
                "StartRef project_id required")
        require(self.kind in ("checkpoint", "model"), "invalid StartRef kind")
        require(isinstance(self.label, str) and bool(self.label.strip()) and len(self.label) <= 128,
                "StartRef label required")
        lbl = self.label.strip()
        m = re.fullmatch(r"([^@\s]+)@(\d+)", lbl)
        step = self.step
        if m is not None:
            lbl = m.group(1)
            embedded = int(m.group(2))
            require(step is None or (type(step) is int and step == embedded),
                    "StartRef label step and step field disagree")
            step = embedded
        require(step is None or (type(step) is int and step >= 0), "invalid StartRef step")
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "step", step)
        for name in ("content_digest", "base_digest", "tokenizer_digest"):
            v = getattr(self, name)
            require(v is None or (isinstance(v, str) and _is_hex64_local(v)), "invalid StartRef " + name)
        if self.model_ref is not None:
            mr = self.model_ref
            require(type(mr) is dict and set(mr) == {"project_id", "kind", "id", "revision", "digest"},
                    "StartRef model_ref must be an exact model revision ref")
            rr = RevisionRef(mr["project_id"], mr["kind"], mr["id"], mr["revision"], mr["digest"])
            require(rr.kind == "model" and rr.project_id == self.project_id,
                    "StartRef model_ref must be a same-project model ref")
            object.__setattr__(self, "model_ref", asdict(rr))
        require(self.adapter is None or (isinstance(self.adapter, str) and 0 < len(self.adapter) <= 128),
                "invalid StartRef adapter")

    @property
    def id(self):
        return f"{self.label}@{self.step}" if self.step is not None else self.label

    def body(self):
        return {k: _plan_json(getattr(self, k)) for k in self._BODY_FIELDS}

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def to_dict(self):
        return {**self.body(), "id": self.id, "digest": self.digest}

    @classmethod
    def from_dict(cls, value, *, project_id=None):
        if isinstance(value, StartRef):
            if project_id is not None:
                require(value.project_id == project_id, "cross-project StartRef")
            return value
        require(type(value) is dict, "StartRef dict required")
        allowed = set(cls._BODY_FIELDS) | {"id", "digest"}
        require(set(value) <= allowed, "unknown StartRef fields")
        pid = value.get("project_id", project_id)
        require(pid is not None and (project_id is None or pid == project_id), "StartRef project_id mismatch")
        label = value.get("label") or value.get("id")
        obj = cls(project_id=pid, label=label, step=value.get("step"),
                  content_digest=value.get("content_digest"), model_ref=value.get("model_ref"),
                  base_digest=value.get("base_digest"), tokenizer_digest=value.get("tokenizer_digest"),
                  adapter=value.get("adapter"), kind=value.get("kind", "checkpoint"))
        if value.get("id") is not None and "label" in value:
            require(value["id"] == obj.id, "StartRef id disagrees with label/step")
        if value.get("digest") is not None and value["digest"] != obj.digest:
            raise FieldError("digest", "StartRef digest mismatch", None, code="DIGEST_MISMATCH")
        return obj

    @classmethod
    def parse(cls, value, *, project_id=None):
        """Coerce user input (StartRef, 'J@3200' string, or field dict) into a StartRef."""
        if isinstance(value, StartRef):
            return cls.from_dict(value, project_id=project_id)
        if isinstance(value, str):
            require(project_id is not None, "StartRef project_id required")
            return cls(project_id=project_id, label=value)
        require(type(value) is dict, "StartRef input must be a StartRef, string or dict")
        if "content_digest" in value or value.get("digest") is None:
            return cls.from_dict(value, project_id=project_id)
        kwargs = {k: value[k] for k in cls._BODY_FIELDS if k in value}
        kwargs["project_id"] = value.get("project_id", project_id)
        kwargs["label"] = value.get("label") or value.get("id")
        trial = cls(**kwargs)
        if value.get("digest") != trial.digest and value.get("content_digest") is None:
            kwargs["content_digest"] = value["digest"]
            return cls(**kwargs)
        return trial

    def __eq__(self, other):
        return isinstance(other, StartRef) and self.body() == other.body()

    def __hash__(self):
        return hash(self.digest)

    def __getitem__(self, key):
        return self.to_dict()[key]


@dataclass(frozen=True, slots=True)
class PlanRevision:
    """Immutable project-scoped plan revision content (`bindings + overrides` fixed).

    ``digest`` (``plan_digest``) covers full semantic plan content:
    ``bindings`` (pinned refs, content hashes, sorted ViewRefs, tokenizer,
    structure digest, environment capability contract key, acceptance protocol
    digest, method/preset refs), ``overrides`` (incl. ``seed=0``), ``parameters``,
    recomputed bound graph digest (from full graph body, never a stored string)
    and EffectiveConfig identity re-verified via ``EffectiveConfig.from_dict``.
    Any tamper with plan.parameters, graph nodes/slots or effective_config config
    fails construction/from_dict or changes plan_digest. ``state`` is a non-authority
    display mirror of the last preflight outcome (excluded from plan_digest and
    storage body so FIT outcome flips never create two plan digests at one revision);
    authoritative preflight state lives in Preflight.state/preflight_digest and store
    preflight metadata columns.
    """
    project_id: str
    plan_id: str
    revision: int
    task_type: str
    state: str = "DRAFT"
    bindings: dict = dc_field(default_factory=dict)
    overrides: dict = dc_field(default_factory=dict)
    parameters: dict = dc_field(default_factory=dict)
    graph: dict | None = None
    effective_config: dict | None = None
    non_training_parameters: dict = dc_field(default_factory=dict)
    resource_estimate: dict = dc_field(default_factory=dict)
    cost_range: dict = dc_field(default_factory=dict)
    diff: dict = dc_field(default_factory=dict)
    parent: dict | None = None
    parent_digest: str | None = None
    notes: tuple = ()

    def __post_init__(self):
        require(isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128, "plan project_id required")
        _revision_id(self.plan_id, "plan_id")
        require(type(self.revision) is int and self.revision >= 1, "invalid plan revision")
        require(self.task_type in TASK_TYPES, "invalid plan task_type")
        require(self.state in PLAN_STATES, "invalid plan state")
        for name in ("bindings", "overrides", "parameters", "non_training_parameters",
                     "resource_estimate", "cost_range", "diff"):
            object.__setattr__(self, name, _plan_dict(getattr(self, name), name))
        notes = tuple(x for x in self.notes if isinstance(x, str))
        object.__setattr__(self, "notes", tuple(sorted(set(notes))))

        eff = self.effective_config
        if eff is not None:
            eff_dict = _plan_dict(eff, "effective_config")
            eff_obj = EffectiveConfig.from_dict(eff_dict)  # raises DIGEST_MISMATCH on inner tamper
            for k in set(self.parameters) & set(eff_obj.parameters):
                require(canonical(self.parameters[k]) == canonical(eff_obj.parameters[k]),
                        "plan parameters disagree with EffectiveConfig parameters: " + str(k))
            object.__setattr__(self, "effective_config", eff_obj.to_dict())

        g = _plan_dict_or_none(self.graph, "graph")
        if g is not None:
            gp = g.get("parameters")
            if gp is not None and isinstance(gp, dict):
                require(canonical(gp) == canonical(self.parameters),
                        "graph parameters disagree with plan parameters")
            bg = _recompute_bound_graph_digest(g, self.task_type)
            g = dict(g)
            g["bound_digest"] = bg
            g["digest"] = bg
        object.__setattr__(self, "graph", g)

        par = _plan_dict_or_none(self.parent, "parent")
        pd = self.parent_digest
        if par is not None:
            require(set(par) >= {"project_id", "kind", "id", "revision", "digest"}, "invalid parent plan ref")
            require(par["kind"] == "plan" and par["project_id"] == self.project_id and par["id"] == self.plan_id,
                    "parent plan must belong to same project and plan_id lineage")
            require(type(par["revision"]) is int and 1 <= par["revision"] < self.revision,
                    "parent plan revision must precede derived revision")
            require(_is_hex64_local(par["digest"]), "invalid parent plan digest")
            pd = par["digest"] if pd is None else pd
            require(pd == par["digest"], "parent_digest disagrees with parent ref digest")
        elif pd is not None:
            raise ContractError("parent_digest present without parent ref")
        object.__setattr__(self, "parent", par)
        object.__setattr__(self, "parent_digest", pd)

    @property
    def id(self):
        return self.plan_id

    @property
    def fixed(self):
        return self.state == "FIXED"

    @property
    def runnable(self):
        return False

    @property
    def training_authorized(self):
        return False

    @property
    def autostart(self):
        return False

    def _identity_body(self):
        eff_id = None
        if self.effective_config is not None:
            eff_id = EffectiveConfig.from_dict(self.effective_config).identity
        bg_id = _recompute_bound_graph_digest(self.graph, self.task_type) if self.graph is not None else None
        return {
            "schema": PLAN_SCHEMA, "version": PLAN_VERSION, "kind": "plan",
            "project_id": self.project_id, "plan_id": self.plan_id, "revision": self.revision,
            "task_type": self.task_type,
            "bindings": self.bindings, "overrides": self.overrides,
            "parameters": self.parameters, "non_training_parameters": self.non_training_parameters,
            "effective_config_identity": eff_id, "bound_graph_digest": bg_id,
            "parent_digest": self.parent_digest,
        }

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def plan_digest(self):
        return self.digest

    @property
    def identity(self):
        return self.digest

    @property
    def ref(self):
        return {"project_id": self.project_id, "kind": "plan", "id": self.plan_id,
                "revision": self.revision, "digest": self.digest}

    @property
    def revision_ref(self):
        return RevisionRef(self.project_id, "plan", self.plan_id, self.revision, self.digest)

    def to_dict(self):
        return {
            "schema": PLAN_SCHEMA, "version": PLAN_VERSION, "kind": "plan",
            "project_id": self.project_id, "plan_id": self.plan_id, "id": self.plan_id,
            "revision": self.revision, "task_type": self.task_type, "state": self.state,
            "fixed": self.fixed, "bindings": _plan_json(self.bindings),
            "overrides": _plan_json(self.overrides), "parameters": _plan_json(self.parameters),
            "graph": _plan_json(self.graph), "effective_config": _plan_json(self.effective_config),
            "non_training_parameters": _plan_json(self.non_training_parameters),
            "resource_estimate": _plan_json(self.resource_estimate),
            "cost_range": _plan_json(self.cost_range), "diff": _plan_json(self.diff),
            "parent": _plan_json(self.parent), "parent_digest": self.parent_digest,
            "notes": list(self.notes), "digest": self.digest, "plan_digest": self.digest,
            "identity": self.digest, "ref": self.ref,
            "runnable": False, "training_authorized": False, "autostart": False,
        }

    def to_storage_dict(self):
        """Canonical append-only store body: byte-identical for identical plan_digest.

        Excludes caller diff context and transient resource-estimate observations
        (EffectiveConfig identity re-verifies without resource_estimate on load).
        """
        d = self.to_dict()
        for k in ("diff", "resource_estimate", "cost_range", "notes", "state", "fixed"):
            d.pop(k, None)
        if isinstance(d.get("effective_config"), dict):
            eff = dict(d["effective_config"])
            eff.pop("resource_estimate", None)
            eff.pop("estimate", None)
            d["effective_config"] = eff
        return d

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, PlanRevision):
            # Re-verify invariants and inner bodies by roundtrip.
            value = value.to_dict()
        require(type(value) is dict, "PlanRevision dict required")
        _check_false_flags(value, "PlanRevision")
        allowed = set(cls.__dataclass_fields__) | {
            "schema", "version", "kind", "id", "fixed", "digest", "plan_digest", "identity",
            "ref", "runnable", "training_authorized", "autostart",
        }
        unknown = sorted(set(value) - allowed)
        require(not unknown, "unknown PlanRevision fields: " + ", ".join(unknown))
        if "schema" in value:
            require(value["schema"] == PLAN_SCHEMA, "unsupported PlanRevision schema")
        if "version" in value:
            require(value["version"] == PLAN_VERSION, "unsupported PlanRevision version")
        # Digest fields are MANDATORY on deserialization: omitting them never bypasses verification.
        require(_is_hex64_local(value.get("digest")), "PlanRevision digest field required on load")
        require(_is_hex64_local(value.get("plan_digest")), "PlanRevision plan_digest field required on load")
        require(value["digest"] == value["plan_digest"], "PlanRevision digest/plan_digest disagree")
        if value.get("identity") is not None:
            require(value["identity"] == value["digest"], "PlanRevision identity digest disagrees")
        kw = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        if "plan_id" not in kw:
            kw["plan_id"] = value.get("id")
        obj = cls(**kw)
        if value["digest"] != obj.digest:
            raise FieldError("digest", "PlanRevision digest mismatch (tampered or stale plan)", None,
                             code="DIGEST_MISMATCH")
        return obj

    def __getitem__(self, key):
        if key == "plan_digest":
            return self.digest
        return self.to_dict()[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True, slots=True)
class Preflight:
    """Preflight evaluation report bound to one ``plan_digest``.

    Pure observation report: never carries confirmation authority.
    ``confirmation_valid`` and ``confirmed`` are always False properties and
    deserialization rejects any dict claiming True for them. ``preflight_digest``
    covers semantic results, sorted blockers/issues/field_errors, environment
    freshness inputs (incl. ``sampled_at`` and ``ttl_seconds`` so they cannot be
    tampered) and binding report, excluding timestamps and diff context.
    """
    project_id: str
    plan_id: str
    plan_revision: int
    plan_digest: str
    task_type: str
    state: str
    blockers: tuple = ()
    issues: tuple = ()
    field_errors: tuple = ()
    warnings: tuple = ()
    binding_report: dict = dc_field(default_factory=dict)
    model_exempt: bool = False
    parameters: dict = dc_field(default_factory=dict)
    parameter_preview: dict = dc_field(default_factory=dict)
    effective_config_digest: str | None = None
    graph_digest: str | None = None
    resource_estimate: dict = dc_field(default_factory=dict)
    cost_range: dict = dc_field(default_factory=dict)
    environment: dict = dc_field(default_factory=dict)
    fit_admission: dict = dc_field(default_factory=dict)
    confirmation_required: bool = True
    requires_recompute: bool = False
    prior_plan_digest: str | None = None
    prior_preflight_digest: str | None = None
    changes: tuple = ()
    diff: dict = dc_field(default_factory=dict)
    input_context: dict = dc_field(default_factory=dict)
    evaluated_at: float | None = None

    def __post_init__(self):
        require(isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128, "preflight project_id required")
        _revision_id(self.plan_id, "plan_id")
        require(type(self.plan_revision) is int and self.plan_revision >= 1, "invalid plan_revision")
        require(_is_hex64_local(self.plan_digest), "invalid preflight plan_digest")
        require(self.task_type in TASK_TYPES, "invalid preflight task_type")
        require(self.state in PREFLIGHT_STATES, "invalid preflight state")

        for name in ("blockers", "warnings"):
            vals = tuple(getattr(self, name))
            require(all(isinstance(x, str) and bool(x) for x in vals), name + " entries must be strings")
            object.__setattr__(self, name, tuple(sorted(set(vals))))
        for name in ("issues", "field_errors", "changes"):
            vals = tuple(_plan_dict(x, name) for x in getattr(self, name))
            object.__setattr__(self, name, vals)
        for name in ("binding_report", "parameters", "parameter_preview", "resource_estimate",
                     "cost_range", "environment", "fit_admission", "diff", "input_context"):
            object.__setattr__(self, name, _plan_dict(getattr(self, name), name))
        for name in ("model_exempt", "confirmation_required", "requires_recompute"):
            require(type(getattr(self, name)) is bool, name + " must be bool")
        require(self.confirmation_required is True, "preflight confirmation_required must always be True")
        require((self.state == "READY") == (not self.blockers), "preflight READY iff blockers is empty")
        if self.state == "READY":
            for k, row in self.binding_report.items():
                if isinstance(row, dict) and row.get("required") is True:
                    require(row.get("ok") is True and row.get("bound") is True,
                            "READY preflight requires every required binding_report row bound and ok: " + str(k))
        for name in ("effective_config_digest", "graph_digest", "prior_plan_digest", "prior_preflight_digest"):
            v = getattr(self, name)
            require(v is None or _is_hex64_local(v), "invalid " + name)
        if self.evaluated_at is not None:
            import math
            require(isinstance(self.evaluated_at, (int, float)) and not isinstance(self.evaluated_at, bool)
                    and math.isfinite(self.evaluated_at), "evaluated_at must be finite")

    @property
    def plannable(self):
        return self.state == "READY" and not self.blockers

    @property
    def can_confirm(self):
        return self.plannable

    @property
    def confirmation_valid(self):
        # Never stored or trusted on preflight; see PlanConfirmation verification.
        return False

    @property
    def confirmed(self):
        return False

    def _identity_body(self):
        br_norm = {}
        for k in sorted(self.binding_report):
            row = self.binding_report[k]
            if isinstance(row, dict):
                r = dict(row)
                if isinstance(r.get("reasons"), (list, tuple)):
                    r["reasons"] = sorted(set(r["reasons"]))
                br_norm[k] = r
            else:
                br_norm[k] = row
        issues_sorted = sorted(_plan_json(list(self.issues)), key=lambda d: canonical(d).decode("utf-8"))
        fes_sorted = sorted(_plan_json(list(self.field_errors)), key=lambda d: canonical(d).decode("utf-8"))
        return {
            "schema": PREFLIGHT_SCHEMA, "version": PREFLIGHT_VERSION,
            "project_id": self.project_id, "plan_id": self.plan_id,
            "plan_revision": self.plan_revision, "plan_digest": self.plan_digest,
            "task_type": self.task_type, "state": self.state,
            "blockers": sorted(self.blockers), "issues": issues_sorted,
            "field_errors": fes_sorted, "warnings": sorted(self.warnings),
            "binding_report": br_norm, "model_exempt": self.model_exempt,
            "parameters": self.parameters, "effective_config_digest": self.effective_config_digest,
            "graph_digest": self.graph_digest, "environment": self.environment,
            "fit_admission": self.fit_admission, "confirmation_required": True,
        }

    @property
    def preflight_digest(self):
        return digest(self._identity_body())

    @property
    def digest(self):
        return self.preflight_digest

    @property
    def identity(self):
        return self.preflight_digest

    def to_dict(self):
        return {
            "schema": PREFLIGHT_SCHEMA, "version": PREFLIGHT_VERSION,
            "project_id": self.project_id, "plan_id": self.plan_id,
            "plan_revision": self.plan_revision, "plan_digest": self.plan_digest,
            "task_type": self.task_type, "state": self.state,
            "plannable": self.plannable, "can_confirm": self.can_confirm, "confirmed": False,
            "confirmation_valid": False,
            "blockers": list(self.blockers), "reasons": list(self.blockers),
            "issues": _plan_json(list(self.issues)),
            "blocker_details": _plan_json([i for i in self.issues if i.get("severity") != "warning"]),
            "field_errors": _plan_json(list(self.field_errors)), "warnings": list(self.warnings),
            "binding_report": _plan_json(self.binding_report), "model_exempt": self.model_exempt,
            "model_required_by_type": bool((self.binding_report.get("model") or {}).get("required")),
            "parameters": _plan_json(self.parameters),
            "parameter_preview": _plan_json(self.parameter_preview),
            "effective_config_digest": self.effective_config_digest,
            "graph_digest": self.graph_digest, "resource_estimate": _plan_json(self.resource_estimate),
            "cost_range": _plan_json(self.cost_range), "environment": _plan_json(self.environment),
            "fit_admission": _plan_json(self.fit_admission),
            "confirmation_required": True, "requires_confirmation": True,
            "requires_recompute": self.requires_recompute,
            "prior_plan_digest": self.prior_plan_digest, "prior_preflight_digest": self.prior_preflight_digest,
            "changes": _plan_json(list(self.changes)), "diff": _plan_json(self.diff),
            "input_context": _plan_json(self.input_context),
            "evaluated_at": self.evaluated_at,
            "preflight_digest": self.preflight_digest, "digest": self.preflight_digest,
            "identity": self.preflight_digest,
            "runnable": False, "training_authorized": False, "autostart": False,
            "run_authorized": False, "execution_authorized": False, "verified_runnable": False,
            "gpu_allocated": False, "cuda_allocated": False, "cuda_context_resident": False,
        }

    def to_storage_dict(self):
        """Canonical store body bound by preflight_digest plus canonical input_context.

        Every non-input_context field is part of `_identity_body()` (hence hashed by
        `preflight_digest`); `input_context` is canonicalized by `compile_plan` and
        transitively bound by live recompute equality on plan/preflight digests.
        """
        d = self._identity_body()
        d["input_context"] = _plan_json(self.input_context)
        d["preflight_digest"] = self.preflight_digest
        d["digest"] = self.preflight_digest
        for flag in ("runnable", "training_authorized", "autostart", "run_authorized",
                     "execution_authorized", "verified_runnable", "gpu_allocated",
                     "cuda_allocated", "cuda_context_resident", "confirmed", "confirmation_valid"):
            d[flag] = False
        return d

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, Preflight):
            value = value.to_dict()
        require(type(value) is dict, "Preflight dict required")
        _check_false_flags(value, "Preflight")
        for flag in ("gpu_allocated", "cuda_allocated", "cuda_context_resident",
                     "confirmation_valid", "confirmed"):
            require(value.get(flag) is not True, "Preflight cannot claim " + flag)
        allowed = set(cls.__dataclass_fields__) | {
            "schema", "version", "plannable", "can_confirm", "confirmed", "confirmation_valid",
            "reasons", "blocker_details", "model_required_by_type", "requires_confirmation",
            "preflight_digest", "digest", "identity", "runnable", "training_authorized", "autostart",
            "run_authorized", "execution_authorized", "verified_runnable", "gpu_allocated",
            "cuda_allocated", "cuda_context_resident",
        }
        unknown = sorted(set(value) - allowed)
        require(not unknown, "unknown Preflight fields: " + ", ".join(unknown))
        if "schema" in value:
            require(value["schema"] == PREFLIGHT_SCHEMA, "unsupported Preflight schema")
        if "version" in value:
            require(value["version"] == PREFLIGHT_VERSION, "unsupported Preflight version")
        # Mandatory digests: stripping digest fields to flip BLOCKED -> READY always fails.
        require(_is_hex64_local(value.get("preflight_digest")), "preflight_digest field required on load")
        require(_is_hex64_local(value.get("digest")), "Preflight digest field required on load")
        require(value["preflight_digest"] == value["digest"], "Preflight digest fields disagree")
        if value.get("identity") is not None:
            require(value["identity"] == value["preflight_digest"], "Preflight identity digest disagrees")
        kw = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        if "blockers" not in kw and "reasons" in value:
            kw["blockers"] = value["reasons"]
        obj = cls(**kw)
        if value["preflight_digest"] != obj.preflight_digest:
            raise FieldError("preflight_digest", "Preflight digest mismatch (tampered preflight)", None,
                             code="DIGEST_MISMATCH")
        return obj

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True, slots=True)
class PlanConfirmation:
    """Server-issued explicit confirmation record (stored by trusted authority/store).

    Immutable representation only: constructing locally never proves authority.
    Verifiers ONLY trust records loaded from a caller-supplied trusted store or
    ``confirmation_loader`` plus live environment and FIT admission checks.
    Never grants training_authorized, runnable or autostart.
    """
    project_id: str
    plan_id: str
    plan_digest: str
    preflight_digest: str
    confirmed: bool = True
    actor: str = "HUMAN"

    def __post_init__(self):
        require(isinstance(self.project_id, str) and 0 < len(self.project_id) <= 128, "confirmation project_id required")
        _revision_id(self.plan_id, "plan_id")
        require(_is_hex64_local(self.plan_digest) and _is_hex64_local(self.preflight_digest),
                "confirmation digests must be sha256 hex64")
        require(type(self.confirmed) is bool and self.confirmed is True,
                "PlanConfirmation requires confirmed=True")
        require(isinstance(self.actor, str) and 0 < len(self.actor.strip()) <= 128, "confirmation actor required")

    def body(self):
        return {
            "schema": CONFIRMATION_SCHEMA, "version": CONFIRMATION_VERSION,
            "project_id": self.project_id, "plan_id": self.plan_id,
            "plan_digest": self.plan_digest, "preflight_digest": self.preflight_digest,
            "confirmed": True, "actor": self.actor,
        }

    @property
    def confirmation_digest(self):
        return digest(self.body())

    @property
    def digest(self):
        return self.confirmation_digest

    @property
    def identity(self):
        return self.confirmation_digest

    @property
    def runnable(self):
        return False

    @property
    def training_authorized(self):
        return False

    @property
    def autostart(self):
        return False

    def to_dict(self):
        return {
            **self.body(), "confirmation_digest": self.confirmation_digest,
            "digest": self.digest, "training_authorized": False, "runnable": False, "autostart": False,
        }

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, PlanConfirmation):
            value = value.to_dict()
        require(type(value) is dict, "PlanConfirmation dict required")
        _check_false_flags(value, "PlanConfirmation")
        allowed = set(cls.__dataclass_fields__) | {
            "schema", "version", "confirmation_digest", "digest",
            "training_authorized", "runnable", "autostart",
        }
        require(set(value) <= allowed, "unknown PlanConfirmation fields")
        require(_is_hex64_local(value.get("confirmation_digest")), "confirmation_digest field required on load")
        if value.get("digest") is not None:
            require(value["digest"] == value["confirmation_digest"], "confirmation digest fields disagree")
        obj = cls(project_id=value.get("project_id"), plan_id=value.get("plan_id"),
                  plan_digest=value.get("plan_digest"), preflight_digest=value.get("preflight_digest"),
                  confirmed=value.get("confirmed", True), actor=value.get("actor", "HUMAN"))
        if value["confirmation_digest"] != obj.confirmation_digest:
            raise FieldError("confirmation_digest", "PlanConfirmation digest mismatch", None,
                             code="DIGEST_MISMATCH")
        return obj

    def __getitem__(self, key):
        return self.to_dict()[key]
