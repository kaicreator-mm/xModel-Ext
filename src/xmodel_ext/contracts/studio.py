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
