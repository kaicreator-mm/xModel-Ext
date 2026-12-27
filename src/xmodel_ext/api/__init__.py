"""Local same-origin API, with no network-exposed execution by default."""
from pathlib import Path
from typing import Any
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from urllib.parse import urlsplit
from ..workflow import ApplicationService, StateConflict
from ..workflow.service import GenerationStudioRequestError
from ..contracts.recipe import FieldError


class StrictBody(BaseModel):
    model_config=ConfigDict(extra="forbid")


class ProjectInput(StrictBody):
    name:str=Field(min_length=1,max_length=80)
    domain:str=Field(min_length=1,max_length=120)


class ObjectiveInput(StrictBody):
    languages:list[str]=Field(min_length=1,max_length=16)
    domain:str=Field(min_length=1,max_length=120)
    deployment:str=Field(min_length=1,max_length=120)
    quality_priorities:list[str]=Field(min_length=1,max_length=8)
    comparator:dict[str,Any]|None=None
    expected_revision:int|None=Field(default=None,ge=1,strict=True)


class ChatMessageInput(StrictBody):
    intent:str=Field(min_length=1,max_length=32)
    refs:list[dict[str,Any]]=Field(default_factory=list,max_length=32)
    text:str=Field(min_length=1,max_length=20000)
    request_key:str=Field(min_length=1,max_length=128)


class ChatImportInput(ChatMessageInput):
    proposal:dict[str,Any]


class DraftEditInput(StrictBody):
    expected_revision:int=Field(ge=1,strict=True)
    proposal:dict[str,Any]


class DraftConfirmInput(StrictBody):
    expected_revision:int=Field(ge=1,strict=True)


class EnvironmentInput(StrictBody):
    project_id:str=Field(min_length=1,max_length=128)
    id:str=Field(min_length=1,max_length=64)
    name:str|None=Field(default=None,max_length=80)
    transport:str
    ssh:dict[str,Any]|None=None
    python_executable:str|None=Field(default=None,max_length=4096)
    storage_paths:list[dict[str,Any]]=Field(default_factory=list)
    cache_paths:list[dict[str,Any]]=Field(default_factory=list)
    expected_revision:int|None=Field(default=None,ge=1,strict=True)


class EnvironmentProbeInput(StrictBody):
    ref:dict[str,Any]|None=None


class ImportPreviewInput(StrictBody):
    kind:str="dataset"
    source:Any
    revision:str|None=Field(default=None,max_length=256)
    selection:dict[str,Any]|None=None
    license:str|None=Field(default=None,max_length=128)
    path:str|None=Field(default=None,max_length=4096)
    description:str|None=Field(default=None,max_length=4096)
    prompt:str|None=Field(default=None,max_length=8192)
    mapping:dict[str,Any]|None=None
    metadata:dict[str,Any]|None=None
    name:str|None=Field(default=None,max_length=120)
    role:str="FIT"
    schema_type:str|None=Field(default=None,max_length=64)
    dataset_id:str|None=Field(default=None,max_length=64)
    artifact_kind:str|None=None
    persist:bool=True


class ImportCommitInput(StrictBody):
    kind:str="dataset"
    preview_digest:str=Field(min_length=64,max_length=64)
    selection:dict[str,Any]|None=None
    request_key:str|None=Field(default=None,max_length=200)
    expected_revision:int|None=Field(default=None,ge=0,strict=True)
    dataset_id:str|None=Field(default=None,max_length=64)
    name:str|None=Field(default=None,max_length=120)
    license:str|None=Field(default=None,max_length=128)
    metadata:dict[str,Any]|None=None
    description:str|None=Field(default=None,max_length=4096)
    prompt:str|None=Field(default=None,max_length=8192)
    mapping:dict[str,Any]|None=None


class ImportAcquireInput(StrictBody):
    # P1-01: explicit, confirmed acquisition of a persisted metadata preview.
    kind:str="dataset"
    preview_digest:str=Field(min_length=64,max_length=64)
    confirm:bool=Field(default=False,strict=True)
    request_key:str=Field(min_length=1,max_length=200)


class DatasetViewInput(StrictBody):
    dataset_rev:Any
    projection:Any
    role:str


class ViewAdmissionInput(StrictBody):
    view_ref:Any
    credential:dict[str,Any]|None=None
    isolation_credential:dict[str,Any]|None=None
    mapping:dict[str,Any]|None=None


class HandoffPromptInput(StrictBody):
    mode:str
    schema_value:Any=Field(alias="schema")
    direction:str|None=None
    task_description:str=Field(default="",max_length=8192)
    constraints:list[str]=Field(default_factory=list,max_length=32)
    prompt_template:str|None=Field(default=None,max_length=65536)
    prompt_text:str|None=Field(default=None,max_length=65536)


class HandoffExportInput(StrictBody):
    prompt_spec:dict[str,Any]
    confirmed:bool
    request_key:str|None=Field(default=None,max_length=200)
    remote_key:str|None=Field(default=None,max_length=64)
    name:str|None=Field(default=None,max_length=120)
    direction:str|None=None


class HandoffPreviewInput(StrictBody):
    handoff_id:str=Field(min_length=1,max_length=64)
    return_dir:str|None=Field(default=None,max_length=4096)
    source:dict[str,Any]|None=None
    selection:dict[str,Any]|None=None
    note_text:str|None=Field(default=None,max_length=16384)
    readme_path:str|None=Field(default=None,max_length=1024)
    allow_bad_rows:bool=False


class MappingReviseInput(StrictBody):
    mapping:dict[str,str]
    expected_revision:int=Field(ge=1,strict=True)
    selection:dict[str,Any]|None=None
    allow_bad_rows:bool|None=None
    request_key:str|None=Field(default=None,max_length=200)


class HandoffAcceptInput(StrictBody):
    handoff_id:str=Field(min_length=1,max_length=64)
    manifest_digest:str=Field(min_length=64,max_length=64)
    mapping_revision:int=Field(ge=1,strict=True)
    confirmed:bool
    request_key:str=Field(min_length=1,max_length=200)
    license:str|None=Field(default=None,max_length=128)
    name:str|None=Field(default=None,max_length=120)
    dataset_id:str|None=Field(default=None,max_length=64)


class MethodSchemaInput(StrictBody):
    method_revision:Any
    preset:Any=None
    overrides:dict[str,Any]|None=None
    context:dict[str,Any]|None=None


class MethodSourceInput(StrictBody):
    source:str=Field(min_length=1,max_length=20000)
    session_id:str="method-draft"
    method_id:str|None=None
    catalog_method_id:str|None=None
    title:str|None=Field(default=None,max_length=256)
    parameters:dict[str,Any]|None=None
    dimensions:dict[str,Any]|None=None
    refs:list[dict[str,Any]]=Field(default_factory=list,max_length=32)
    request_key:str|None=Field(default=None,max_length=128)
    text:str|None=Field(default=None,max_length=20000)
    source_kind:str|None=None


class EffectiveConfigInput(StrictBody):
    recipe:Any
    device:Any
    preset:Any=None
    overrides:dict[str,Any]|None=None
    backend:str|None=None
    environment:dict[str,Any]|None=None
    model:dict[str,Any]|None=None
    data_role:str|None=None
    context:dict[str,Any]|None=None
    backend_options:dict[str,Any]|None=None


class TemplateValidateInput(StrictBody):
    template:Any
    strict:bool=True


class TemplateSaveInput(StrictBody):
    template:Any
    expected_revision:int|None=Field(default=None,ge=0,strict=True)


class MethodSaveInput(StrictBody):
    method_revision:Any
    expected_revision:int|None=Field(default=None,ge=0,strict=True)


class PresetSaveInput(StrictBody):
    preset:Any
    expected_revision:int|None=Field(default=None,ge=0,strict=True)


class EvalSchemaInput(StrictBody):
    eval_method:Any
    selection_policy:Any=None


class EvalSourceInput(StrictBody):
    source:Any=None
    session_id:str="eval-draft"
    method_id:str|None=None
    policy_id:str|None=None
    title:str|None=Field(default=None,max_length=200)
    role:str="DEV_SELECTION"
    metrics:list[Any]|None=None
    references:dict[str,Any]|None=None
    decoding:dict[str,Any]|None=None
    domains:list[str]|None=None
    directions:list[str]|None=None
    hard_constraints:dict[str,Any]|None=None
    ranking:dict[str,Any]|None=None
    fallback:dict[str,Any]|None=None
    direction_contract:dict[str,Any]|None=None
    parameters:dict[str,Any]|None=None
    refs:list[dict[str,Any]]=Field(default_factory=list,max_length=32)
    request_key:str|None=Field(default=None,max_length=128)
    text:str|None=Field(default=None,max_length=20000)


class ProtocolSaveInput(StrictBody):
    eval_method:Any
    selection_policy:Any=None
    protocol_id:str|None=None
    revision:int|None=Field(default=None,ge=1,strict=True)
    expected_revision:int|None=Field(default=None,ge=0,strict=True)
    title:str|None=Field(default=None,max_length=200)


class IndependentEvalCompareInput(StrictBody):
    modelRefs:list[Any]|None=None
    model_refs:list[Any]|None=None
    protocol:Any=None
    selection_policy:Any=None
    baseline:Any=None
    dataset:Any=None
    dataset_path:str|None=None
    scenario:str|None=None
    benchmark:bool|None=None
    batch_sizes:list[int]|None=None
    prefer_throughput:bool=False
    fixture_comet:bool|None=None
    severe_labels:dict|None=None
    fit_lineage:Any=None
    family_resamples:int=Field(default=0,ge=0,le=1000,strict=True)
    request_key:str|None=Field(default=None,min_length=1,max_length=128)
    persist:bool=True


class LocalPath(StrictBody):
    path:str=Field(min_length=1,max_length=4096)


class ModelStructure(LocalPath):
    available_bytes:int|None=Field(default=None,gt=0)


class ModelPreflight(LocalPath):
    role:str


class FactoryLimits(StrictBody):
    rows:int=Field(default=20,ge=1,le=80,strict=True)
    requests:int=Field(default=20,ge=1,le=80,strict=True)
    attempts:int=Field(default=20,ge=1,le=160,strict=True)
    attempts_per_request:int=Field(default=2,ge=1,le=3,strict=True)
    input_bytes:int=Field(default=65536,ge=1,le=65536,strict=True)
    input_tokens:int=Field(default=8192,ge=1,le=65536,strict=True)
    output_tokens:int=Field(default=2048,ge=1,le=4096,strict=True)
    total_reserved_tokens:int=Field(default=204800,ge=1,le=10000000,strict=True)
    wall_seconds:int=Field(default=1800,ge=1,le=3540,strict=True)
    call_seconds:int=Field(default=120,ge=1,le=600,strict=True)

class FactorySettings(StrictBody):
    method:str=Field(min_length=1,max_length=64)
    kind:str=Field(min_length=1,max_length=64)
    brief:str=Field(min_length=1,max_length=4096)
    count:int=Field(default=10,ge=1,le=80,strict=True)
    seed_ids:list[str]|None=Field(default=None,max_length=80)
    direction:str|None=None
    include_seed_labels:bool=Field(default=False,strict=True)
    max_new_tokens:int=Field(default=512,ge=1,le=4096,strict=True)
    row_budget:int=Field(default=10,ge=1,le=80,strict=True)
    seed:int=Field(default=7,strict=True)
    weights:dict[str,float]|None=None
    near_threshold:float=Field(default=.85,ge=.7,le=1)
    check_language:bool=Field(default=True,strict=True)
    limits:FactoryLimits=Field(default_factory=FactoryLimits)

class FactoryPlanInput(StrictBody):
    settings:FactorySettings
    source_version:str|None=Field(default=None,min_length=64,max_length=64)

class FactoryRunInput(FactoryPlanInput):
    request_key:str=Field(min_length=1,max_length=128)
    expected_plan_id:str=Field(min_length=64,max_length=64)
    approved:bool=Field(strict=True)
    retry:bool=Field(default=False,strict=True)
    background:bool=Field(default=False,strict=True)

class FactoryImportInput(LocalPath):
    name:str=Field(min_length=1,max_length=120)
    kind:str=Field(min_length=1,max_length=64)
    expected_sha256:str=Field(min_length=64,max_length=64)
    mapping:dict[str,str]|None=None


class DatasetRegister(StrictBody):
    name:str=Field(min_length=1,max_length=120)
    schema_type:str
    path:str|None=Field(default=None,max_length=4096)
    plan_id:str|None=Field(default=None,max_length=64)
    tags:list[str]=Field(default_factory=list,max_length=20)
    parents:list[str]=Field(default_factory=list,max_length=2)


class DatasetPair(StrictBody):
    left:str=Field(min_length=64,max_length=64)
    right:str=Field(min_length=64,max_length=64)


class DatasetMerge(DatasetPair):
    tags:list[str]=Field(default_factory=list,max_length=20)


class GenerationStudioPlanInput(StrictBody):
    request_key:str=Field(min_length=1,max_length=128)
    session_id:str|None=Field(default=None,min_length=1,max_length=128)
    expected_draft_revision:int|None=Field(default=None,ge=1,strict=True)
    expected_draft_digest:str|None=Field(default=None,min_length=64,max_length=64)
    proposal:dict[str,Any]|None=None
    template_id:str|None=Field(default=None,min_length=1,max_length=64)
    title:str|None=Field(default=None,max_length=200)
    teacher:dict[str,Any]|None=None
    pilot:dict[str,Any]|None=None
    review:dict[str,Any]|None=None
    batching:dict[str,Any]|None=None
    dedup:dict[str,Any]|None=None
    repair:dict[str,Any]|None=None
    terminology:list[dict[str,Any]]|None=Field(default=None,max_length=200)
    source_version_id:str|None=Field(default=None,min_length=64,max_length=64)


class GenerationStudioValidateInput(StrictBody):
    template:dict[str,Any]


class GenerationStudioExecuteInput(StrictBody):
    template_id:str=Field(min_length=1,max_length=64)
    expected_template_digest:str=Field(min_length=64,max_length=64)
    run_key:str=Field(min_length=1,max_length=128)
    request_key:str=Field(min_length=1,max_length=128)
    mode:str=Field(min_length=1,max_length=16)
    approved:bool=Field(default=False,strict=True)
    allow_remote:bool=Field(default=False,strict=True)
    template_revision:int|None=Field(default=None,ge=1,strict=True)
    batch_ids:list[str]|None=Field(default=None,min_length=1,max_length=80)
    instructions:str|None=Field(default=None,max_length=2000)
    repair_mode:str|None=Field(default=None,max_length=32)
    source_version_id:str|None=Field(default=None,min_length=64,max_length=64)


class DataMap(LocalPath):
    schema_type:str
    mapping:dict[str,str]
    direction:str|None=None
    group_field:str|None=None
    stratum_field:str|None=None
    expected_source:str|None=None


class DataConvert(DataMap):
    expected_source:str
    expected_mapping:str


class KnowledgeSearch(LocalPath):
    query:str=Field(min_length=1,max_length=4096)
    limit:int=Field(default=5,ge=1,le=20)


class DataQuality(StrictBody):
    schema_type:str
    path:str|None=Field(default=None,max_length=4096)
    plan_id:str|None=Field(default=None,max_length=64)
    near_threshold:float=Field(default=.85,ge=.7,le=1)
    check_language:bool=True
    repairs:list[dict]|None=Field(default=None,max_length=100)
    expected_source:str|None=Field(default=None,min_length=64,max_length=64)


class DataQualitySave(DataQuality):
    expected_report:str=Field(min_length=64,max_length=64)


class DataPreview(LocalPath):
    role:str|None=None
    limit:int=Field(default=20,ge=0,le=100)


class DatasetPlan(StrictBody):
    domain:str=Field(min_length=1,max_length=120)
    brief:str=Field(min_length=1,max_length=3000)
    schema_type:str
    direction:str|None=None
    count:int=Field(default=10,ge=1,le=80)
    batch_size:int=Field(default=4,ge=1,le=8)
    max_tokens:int=Field(default=2048,ge=256,le=4096)


class DatasetDemand(StrictBody):
    domain:str=Field(min_length=1,max_length=120)
    brief:str=Field(min_length=1,max_length=3000)
    schema_type:str
    recipe_ref:str=Field(min_length=1,max_length=128)
    strata:list[dict]=Field(min_length=1,max_length=20)
    budget:int=Field(default=80,ge=1,le=80)
    batch_size:int=Field(default=4,ge=1,le=8)
    max_tokens:int=Field(default=2048,ge=256,le=4096)
    existing_path:str|None=Field(default=None,max_length=4096)
    methods:list[str]|None=Field(default=None,min_length=1,max_length=5)
    seed_path:str|None=Field(default=None,max_length=4096)
    knowledge_path:str|None=Field(default=None,max_length=4096)
    knowledge_query:str|None=Field(default=None,max_length=4096)
    include_context:bool=False


class DatasetFeedback(StrictBody):
    existing_path:str|None=Field(default=None,max_length=4096)
    budget:int=Field(default=20,ge=1,le=80)
    near_threshold:float=Field(default=.85,ge=.7,le=1)
    check_language:bool=True
    repairs:list[dict]|None=Field(default=None,max_length=100)
    expected_source:str|None=Field(default=None,min_length=64,max_length=64)


class DatasetRefill(DatasetFeedback):
    expected_feedback:str=Field(min_length=64,max_length=64)
    retry:bool=False
    stop:bool=False


class DatasetWindow(StrictBody):
    start:int=Field(ge=0)
    max_batches:int=Field(ge=1,le=4)
    approved:bool=False


class DatasetAdvance(StrictBody):
    index:int=Field(ge=0)
    approved:bool=False


class SourceDiscovery(StrictBody):
    provider:str
    query:str=Field(default="",max_length=128)
    source:str=Field(default="zh",max_length=8)
    target:str=Field(default="my",max_length=8)
    limit:int=Field(default=10,ge=1,le=20)


class DataSearch(LocalPath):
    query:str=Field(min_length=1,max_length=4096)
    direction:str
    limit:int=Field(default=5,ge=1,le=20)
    exclude_group:str|None=Field(default=None,max_length=256)


class FixturePlan(StrictBody):
    raw:str|None=Field(default=None,max_length=1048576)
    overrides:dict|None=None
    selection_id:str|None=Field(default=None,max_length=64)


class FixtureRun(FixturePlan):
    request_key:str=Field(min_length=1,max_length=128)
    expected_plan_id:str|None=None


class LocalDevPlan(StrictBody):
    teacher:str=Field(min_length=1,max_length=4096)
    student:str=Field(min_length=1,max_length=4096)
    dev:str=Field(min_length=1,max_length=4096)
    max_new_tokens:int=Field(default=64,ge=1,le=128)


class LocalDevRun(LocalDevPlan):
    expected_plan_id:str=Field(min_length=64,max_length=64)
    request_key:str=Field(min_length=1,max_length=128)
    approved:bool=False


class FixtureAssessment(StrictBody):
    max_new_tokens:int=Field(default=4,ge=2,le=8)


class PairConfirmation(StrictBody):
    assessment_digest:str=Field(min_length=64,max_length=64)
    teacher_id:str=Field(min_length=64,max_length=64)
    student_id:str=Field(min_length=64,max_length=64)
    approved:bool=False


class DemandDerive(StrictBody):
    domain:str=Field(min_length=1,max_length=120)
    preset:str
    directions:list[str|None]=Field(min_length=1,max_length=2)
    scale:int=Field(default=1,ge=1,le=100)
    brief:str|None=Field(default=None,max_length=3000)
    proposal:dict|None=None
    recipe_raw:str|None=Field(default=None,max_length=1048576)


class MethodPreflight(StrictBody):
    method_id:str=Field(min_length=1,max_length=64)
    teacher:str="none"
    teacher_outputs:list[str]=Field(default_factory=list,max_length=4)
    architecture:str="unknown"
    data_purposes:list[str]=Field(default_factory=list,max_length=5)
    device:str="unknown"
    parameters:dict=Field(default_factory=dict)


class StudioGoal(StrictBody):
    domain:str=Field(min_length=1,max_length=120)
    goals:list[str]=Field(min_length=1,max_length=3)
    teacher:str="deepseek-flash"
    base_parameters:int|None=None
    target_parameters:int|None=None
    target_bytes:int|None=None
    available_bytes:int|None=None


class StudioExperienceGoal(StudioGoal):
    model_path:str|None=Field(default=None,min_length=1,max_length=4096)


class ArtifactRegister(StrictBody):
    root:str=Field(min_length=1,max_length=4096)
    path:str=Field(min_length=1,max_length=4096)
    kind:str=Field(min_length=1,max_length=32)
    parent_id:str|None=Field(default=None,min_length=64,max_length=64)
    recipe_digest:str|None=Field(default=None,min_length=64,max_length=64)
    dataset_digest:str|None=Field(default=None,min_length=64,max_length=64)
    evaluation_digest:str|None=Field(default=None,min_length=64,max_length=64)


class ArtifactStatus(StrictBody):
    root:str=Field(min_length=1,max_length=4096)
    asset_id:str=Field(min_length=64,max_length=64)


class RecipeInput(StrictBody):
    raw:str|None=None
    revision:str|None=None
    overrides:dict|None=None


class StudioTemplateResolveInput(StrictBody):
    template_id:str=Field(min_length=1,max_length=128)
    version:str|None=Field(default=None,min_length=1,max_length=64)
    overrides:dict[str,Any]|None=None
    model_ref:Any=None
    data_refs:Any=None


class StudioPlanPreflightInput(StudioTemplateResolveInput):
    expected_snapshot_digest:str=Field(min_length=64,max_length=64)


class StudioParameterAdviceInput(StrictBody):
    # Conditions/proposal/baseline context only. StrictBody forbids client trusted_receipts,
    # structured_records, allow_synthetic_fixtures and all authority flags (HTTP 422).
    template_id:str=Field(default="teacher-assisted-lora",min_length=1,max_length=128)
    version:str|None=Field(default=None,min_length=1,max_length=64)
    overrides:dict[str,Any]|None=None
    base_overrides:dict[str,Any]|None=None
    model_ref:Any=None
    data_refs:Any=None
    proposal:dict[str,Any]|None=None
    run_id:str|None=Field(default=None,min_length=1,max_length=128)
    conditions:dict[str,Any]|None=None
    model:dict[str,Any]|None=None
    directions:list[str]|None=Field(default=None,min_length=1,max_length=8)
    backend:dict[str,Any]|None=None
    data_distribution:dict[str,Any]|None=None
    budget:dict[str,Any]|None=None


class StudioParameterAdviceApplyInput(StrictBody):
    accepted:bool=Field(default=False,strict=True)
    suggestion_ids:list[str]|None=Field(default=None,min_length=1,max_length=3)
    suggestion_id:str|None=Field(default=None,min_length=1,max_length=64)
    advice_digest:str|None=Field(default=None,min_length=64,max_length=64)
    advice:dict[str,Any]|None=None
    advice_context:dict[str,Any]|None=None
    edited_overrides:dict[str,Any]|None=None
    prior_preflight_digest:str|None=Field(default=None,min_length=64,max_length=64)
    run_preflight:bool=Field(default=False,strict=True)
    # Same replay context fields so callers without advice_context can still bind re-derivation.
    template_id:str=Field(default="teacher-assisted-lora",min_length=1,max_length=128)
    version:str|None=Field(default=None,min_length=1,max_length=64)
    overrides:dict[str,Any]|None=None
    base_overrides:dict[str,Any]|None=None
    model_ref:Any=None
    data_refs:Any=None
    proposal:dict[str,Any]|None=None
    run_id:str|None=Field(default=None,min_length=1,max_length=128)
    conditions:dict[str,Any]|None=None
    model:dict[str,Any]|None=None
    directions:list[str]|None=Field(default=None,min_length=1,max_length=8)
    backend:dict[str,Any]|None=None
    data_distribution:dict[str,Any]|None=None
    budget:dict[str,Any]|None=None


class RunPlanPreflightInput(StrictBody):
    kind:str=Field(default="fixture",min_length=1,max_length=32)
    template_id:str=Field(default="teacher-assisted-lora",min_length=1,max_length=128)
    version:str|None=Field(default=None,min_length=1,max_length=64)
    overrides:dict[str,Any]|None=None
    model_ref:Any=None
    data_refs:Any=None
    selection_id:str|None=Field(default=None,min_length=64,max_length=64)
    expected_plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    expected_preflight_digest:str|None=Field(default=None,min_length=64,max_length=64)


class RunSubmitInput(StrictBody):
    request_key:str=Field(min_length=1,max_length=128)
    expected_plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    expected_plan_id:str|None=Field(default=None,min_length=64,max_length=64)
    expected_preflight_digest:str=Field(min_length=64,max_length=64)
    confirmed:bool=Field(default=False,strict=True)
    background:bool=Field(default=True,strict=True)


class RunRecoveryInput(StrictBody):
    expected_plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    expected_plan_id:str|None=Field(default=None,min_length=64,max_length=64)
    background:bool=Field(default=True,strict=True)


class RunArchiveInput(StrictBody):
    root:str=Field(min_length=1,max_length=4096)
    arm:str=Field(default="teacher",min_length=1,max_length=32)
    expected_artifact_digest:str=Field(min_length=64,max_length=64)
    expected_plan_digest:str=Field(min_length=64,max_length=64)
    confirmed:bool=Field(default=False,strict=True)
    note:str|None=Field(default=None,max_length=500)


class ArtifactReloadInput(StrictBody):
    root:str=Field(min_length=1,max_length=4096)
    asset_id:str=Field(min_length=64,max_length=64)
    prompt:str=Field(min_length=1,max_length=512)
    mode:str=Field(default="new_process",min_length=1,max_length=32)
    expected_artifact_digest:str|None=Field(default=None,min_length=64,max_length=64)


class SixDirectionContractInput(StrictBody):
    x_language:str|None=Field(default=None,min_length=2,max_length=3)
    languages:list[str]|None=Field(default=None,min_length=3,max_length=3)
    version:str=Field(default="1.0.0",min_length=1,max_length=32)
    directions:list[str]|None=Field(default=None,min_length=1,max_length=6)


class SixDirectionPlanInput(StrictBody):
    direction_contract:dict[str,Any]
    weights:dict[str,float]|None=None
    budget:dict[str,Any]|None=None
    data_ref:str|None=Field(default=None,max_length=4096)
    model_ref:str|None=Field(default=None,max_length=4096)
    specialist_directions:list[str]|None=Field(default=None,min_length=1,max_length=6)
    namespace:str=Field(default="engineering_fixture",min_length=1,max_length=64)


class SixDirectionAdmissionInput(StrictBody):
    direction_contract:dict[str,Any]
    data_ref:str=Field(min_length=1,max_length=4096)
    namespace:str=Field(default="engineering_fixture",min_length=1,max_length=64)
    record_ledger:bool=Field(default=True,strict=True)


class SixDirectionCompareInput(StrictBody):
    direction_contract:dict[str,Any]
    data_ref:str=Field(min_length=1,max_length=4096)
    namespace:str=Field(default="engineering_fixture",min_length=1,max_length=64)


# R6 05C plan compiler L2 request models (strict extra=forbid; no client plan/preflight/actor authority).
# Optional `credential` is a request-memory-only external signed FIT credential (single dict or
# {view_digest|direction|view_id: credential} map); never stored, never logged, never a server key.
class PlanPreviewInput(StrictBody):
    bindings:dict[str,Any]=Field(default_factory=dict)
    overrides:dict[str,Any]=Field(default_factory=dict)
    prior_plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    credential:dict[str,Any]|None=None


class PlanSaveInput(StrictBody):
    bindings:dict[str,Any]=Field(default_factory=dict)
    overrides:dict[str,Any]=Field(default_factory=dict)
    preview_digest:str=Field(min_length=64,max_length=64)
    prior_plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    credential:dict[str,Any]|None=None


class PlanConfirmInput(StrictBody):
    plan_digest:str=Field(min_length=64,max_length=64)
    preflight_digest:str=Field(min_length=64,max_length=64)
    confirmed:bool=Field(default=False,strict=True)
    overrides:dict[str,Any]|None=None
    request_key:str|None=Field(default=None,min_length=1,max_length=128)
    credential:dict[str,Any]|None=None


class PlanRunSubmitInput(StrictBody):
    plan_digest:str=Field(min_length=64,max_length=64)
    preflight_digest:str=Field(min_length=64,max_length=64)
    confirmed:bool=Field(default=False,strict=True)
    request_key:str=Field(min_length=1,max_length=128)
    confirmation_id:str=Field(min_length=1,max_length=128)
    credential:dict[str,Any]|None=None


# R6 06A durable execution engine request models (strict; no authority overrides).
class PlanDagDispatchInput(StrictBody):
    plan_digest:str|None=Field(default=None,min_length=64,max_length=64)
    preflight_digest:str|None=Field(default=None,min_length=64,max_length=64)
    confirmation_id:str|None=Field(default=None,min_length=1,max_length=128)
    request_key:str|None=Field(default=None,min_length=1,max_length=128)
    confirmed:bool=Field(default=False,strict=True)
    execution_mode:str=Field(default="cpu_engineering",min_length=1,max_length=32)
    background:bool=Field(default=False,strict=True)
    facts:dict[str,Any]|None=None
    handler_bindings:dict[str,str]|None=None
    credential:dict[str,Any]|None=None


class PlanDagDirectDispatchInput(StrictBody):
    plan_digest:str=Field(min_length=64,max_length=64)
    preflight_digest:str=Field(min_length=64,max_length=64)
    confirmation_id:str=Field(min_length=1,max_length=128)
    request_key:str=Field(min_length=1,max_length=128)
    confirmed:bool=Field(default=False,strict=True)
    execution_mode:str=Field(default="cpu_engineering",min_length=1,max_length=32)
    background:bool=Field(default=False,strict=True)
    facts:dict[str,Any]|None=None
    handler_bindings:dict[str,str]|None=None
    credential:dict[str,Any]|None=None


class RunDagActionInput(StrictBody):
    action:str=Field(min_length=1,max_length=32)
    expected_generation:int|None=Field(default=None,ge=0,strict=True)
    background:bool=Field(default=True,strict=True)
    task_id:str|None=Field(default=None,min_length=1,max_length=128)
    facts:dict[str,Any]|None=None
    decision:Any=None


class DagHandoffPreviewInput(StrictBody):
    manifest_digest:str=Field(min_length=64,max_length=64)
    mapping_revision:str|int|None=None
    payload:dict[str,Any]|None=None


class DagHandoffAcceptInput(StrictBody):
    preview_digest:str|None=Field(default=None,min_length=64,max_length=64)
    manifest_digest:str|None=Field(default=None,min_length=64,max_length=64)
    mapping_revision:str|int|None=None
    payload:dict[str,Any]|None=None
    background:bool=Field(default=True,strict=True)


def create_app(service:ApplicationService, *, allowed_hosts=("127.0.0.1","localhost","[::1]")):
    app=FastAPI(title="xModel-Ext local API",docs_url=None,redoc_url=None,openapi_url=None)

    @app.middleware("http")
    async def origin_guard(request:Request,call_next):
        host=request.headers.get("host","")
        try: hostname=urlsplit("//"+host).hostname
        except ValueError: return JSONResponse({"detail":"host not allowed"},status_code=403)
        normalized="[::1]" if hostname=="::1" else hostname
        if normalized not in allowed_hosts:
            return JSONResponse({"detail":"host not allowed"},status_code=403)
        origin=request.headers.get("origin")
        if origin is not None:
            try:
                parsed=urlsplit(origin)
                valid=parsed.scheme in {"http","https"} and parsed.netloc==host and not parsed.path and not parsed.query and not parsed.fragment
            except ValueError: valid=False
            if not valid:return JSONResponse({"detail":"origin not allowed"},status_code=403)
        if request.method not in {"GET","HEAD","OPTIONS"} and request.url.path.startswith("/api/"):
            if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
                return JSONResponse({"detail":"JSON content type required"},status_code=415)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def invalid(request,exc):
        body={"detail":str(exc)}
        run_id=getattr(exc,"factory_run_id",None)
        if run_id is not None:body["run_id"]=run_id
        request_key=getattr(exc,"factory_request_key",None)
        if request_key is not None:body["request_key"]=request_key
        return JSONResponse(body,status_code=400)
    @app.exception_handler(FieldError)
    async def invalid_studio_field(request,exc):
        field_errors=[{"field":item.get("field") or exc.field or "overrides",
                       "reason":item.get("reason") or exc.reason or str(exc),
                       "code":item.get("code") or exc.code,
                       "range":item.get("range"),
                       "allowed":list(item["allowed"]) if isinstance(item.get("allowed"),(list,tuple)) else None}
                      for item in exc.field_errors]
        return JSONResponse({"detail":str(exc),"field_errors":field_errors,
                             "config_valid":False,"runnable":False,"training_authorized":False},status_code=400)
    @app.exception_handler(KeyError)
    async def unknown(request,exc):
        return JSONResponse({"detail":"record not found"},status_code=404)
    @app.exception_handler(FileNotFoundError)
    async def missing(request,exc):
        return JSONResponse({"detail":"local asset not found"},status_code=404)
    @app.exception_handler(StateConflict)
    async def conflict(request,exc):
        return JSONResponse({"detail":str(exc)},status_code=409)
    @app.exception_handler(GenerationStudioRequestError)
    async def generation_studio_failed(request,exc):
        return JSONResponse(exc.body,status_code=exc.status_code)
    from ..data.handoff import HandoffConflict, HandoffDriftError
    @app.exception_handler(HandoffConflict)
    @app.exception_handler(HandoffDriftError)
    async def handoff_conflict(request,exc):
        body={"detail":str(exc),"code":getattr(exc,"code",None),"details":getattr(exc,"details",None),
              "repair_prompt":getattr(exc,"repair_prompt",None)}
        return JSONResponse(body,status_code=409)
    from ..data.acquisition import AcquisitionBlocked, AcquisitionConflict
    @app.exception_handler(AcquisitionBlocked)
    @app.exception_handler(AcquisitionConflict)
    async def acquisition_refused(request,exc):
        return JSONResponse({"detail":str(exc),"code":getattr(exc,"code",None),
                             "training_authorized":False},status_code=409)

    @app.get("/api/v1/workspace")
    def workspace(): return service.workspace()
    @app.post("/api/v1/projects",status_code=201)
    def create(body:ProjectInput):return service.create_project(body.name,body.domain)
    @app.get("/api/v1/projects/{project_id}/objectives/{objective_id}")
    def objective(project_id:str,objective_id:str):return service.objective(project_id,objective_id)
    @app.put("/api/v1/projects/{project_id}/objectives/{objective_id}")
    def save_objective(project_id:str,objective_id:str,body:ObjectiveInput):
        payload=body.model_dump(exclude={"expected_revision"})
        return service.save_objective(project_id,payload,objective_id=objective_id,expected_revision=body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/objectives/{objective_id}/revisions")
    def objective_revisions(project_id:str,objective_id:str):return service.objective_revisions(project_id,objective_id)
    @app.post("/api/v1/projects/{project_id}/imports/preview")
    def import_preview(project_id:str,body:ImportPreviewInput):
        data=body.model_dump(exclude={"kind","source"})
        if body.kind=="model":
            allowed={"revision","selection","license","path","artifact_kind","persist"}
            data={k:v for k,v in data.items() if k in allowed}
        else:
            data.pop("artifact_kind",None)
        return service.import_preview(project_id,body.kind,body.source,**data)
    @app.post("/api/v1/projects/{project_id}/imports/commit")
    def import_commit(project_id:str,body:ImportCommitInput):
        data=body.model_dump(exclude={"kind","preview_digest"})
        if body.kind=="model":
            data={"selection":data["selection"],"request_key":data["request_key"],
                  "expected_revision":data["expected_revision"],"id":data["dataset_id"],"license":data["license"]}
        else:
            if data.get("dataset_id") is None:data.pop("dataset_id",None)
        return service.import_commit(project_id,body.kind,body.preview_digest,**data)
    @app.post("/api/v1/projects/{project_id}/imports/acquire",status_code=202)
    def import_acquire(project_id:str,body:ImportAcquireInput):
        return service.import_acquire(project_id,body.kind,body.preview_digest,
                                      confirm=body.confirm,request_key=body.request_key)
    @app.get("/api/v1/projects/{project_id}/imports/acquisitions")
    def import_acquisitions(project_id:str,limit:int=50):
        return service.import_acquisitions(project_id,limit=max(1,min(limit,200)))
    @app.get("/api/v1/projects/{project_id}/imports/acquisitions/{acquisition_id}")
    def import_acquisition(project_id:str,acquisition_id:str):
        return service.import_acquisition(project_id,acquisition_id)
    @app.post("/api/v1/projects/{project_id}/handoffs/prompts")
    def handoff_prompt(project_id:str,body:HandoffPromptInput):
        options=body.model_dump(exclude={"mode","schema_value"},by_alias=True)
        if body.mode=="configure":options.pop("prompt_text",None)
        return service.handoff_prompt(project_id,body.mode,body.schema_value,**options)
    @app.post("/api/v1/projects/{project_id}/handoffs/export")
    def handoff_export(project_id:str,body:HandoffExportInput):
        return service.handoff_export(project_id,body.prompt_spec,**body.model_dump(exclude={"prompt_spec"}))
    @app.post("/api/v1/projects/{project_id}/handoffs/preview")
    def handoff_preview(project_id:str,body:HandoffPreviewInput):
        return service.handoff_preview(project_id,body.handoff_id,body.return_dir,**body.model_dump(exclude={"handoff_id","return_dir"}))
    @app.post("/api/v1/projects/{project_id}/handoffs/{handoff_id}/mapping-drafts")
    def handoff_revise(project_id:str,handoff_id:str,body:MappingReviseInput):
        options=body.model_dump()
        options.pop("request_key",None)
        return service.handoff_revise(project_id,handoff_id,**options)
    @app.post("/api/v1/projects/{project_id}/handoffs/accept")
    def handoff_accept(project_id:str,body:HandoffAcceptInput):
        return service.handoff_accept(project_id,body.handoff_id,**body.model_dump(exclude={"handoff_id"}))
    @app.get("/api/v1/projects/{project_id}/handoffs/{handoff_id}")
    def handoff_get(project_id:str,handoff_id:str):return service.handoff_get(project_id,handoff_id)
    @app.get("/api/v1/projects/{project_id}/handoffs")
    def handoff_list(project_id:str,limit:int=50):return service.handoff_list(project_id,limit)
    @app.get("/api/v1/projects/{project_id}/chats/{session_id}/messages")
    def chat_messages(project_id:str,session_id:str):return service.chat_view(project_id,session_id)
    @app.post("/api/v1/projects/{project_id}/chats/{session_id}/messages")
    def chat_post(project_id:str,session_id:str,body:ChatMessageInput):
        return service.chat_post(project_id,session_id,body.intent,body.refs,body.text,body.request_key)
    @app.post("/api/v1/projects/{project_id}/chats/{session_id}/import")
    def chat_import(project_id:str,session_id:str,body:ChatImportInput):
        return service.chat_import(project_id,session_id,body.intent,body.refs,body.proposal,body.text,body.request_key)
    @app.delete("/api/v1/projects/{project_id}/chats/{session_id}/requests/{request_key}")
    def chat_cancel(project_id:str,session_id:str,request_key:str):return service.chat_cancel(project_id,session_id,request_key)
    @app.post("/api/v1/projects/{project_id}/drafts/{session_id}/edit")
    def chat_edit(project_id:str,session_id:str,body:DraftEditInput):
        return service.chat_edit(project_id,session_id,body.expected_revision,body.proposal)
    @app.post("/api/v1/projects/{project_id}/drafts/{session_id}/confirm")
    def chat_confirm(project_id:str,session_id:str,body:DraftConfirmInput):
        return service.chat_confirm(project_id,session_id,body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/environments")
    def environments(project_id:str,cursor:str|None=None,limit:int=50,filter:str|None=None,transport:str|None=None):
        return service.environment_list(project_id,cursor=cursor,limit=limit,filter=filter,transport=transport)
    @app.post("/api/v1/projects/{project_id}/environments")
    def environment_register(project_id:str,body:EnvironmentInput):
        return service.environment_register(project_id,body.model_dump(exclude={"expected_revision"}),expected_revision=body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/environments/{environment_id}")
    def environment_get(project_id:str,environment_id:str,revision:int|None=None):
        return service.environment_get(project_id,environment_id,revision=revision)
    @app.post("/api/v1/projects/{project_id}/environments/{environment_id}/probe")
    def environment_probe(project_id:str,environment_id:str,body:EnvironmentProbeInput):
        return service.environment_probe(project_id,environment_id,body.ref)
    @app.get("/api/v1/projects/{project_id}/environments/{environment_id}/snapshot")
    def environment_snapshot(project_id:str,environment_id:str,revision:int|None=None):
        return service.environment_snapshot(project_id,environment_id,revision=revision)
    @app.post("/api/v1/projects/{project_id}/models/scan")
    def scan(project_id:str,body:LocalPath):return service.model_scan(project_id,body.path)
    @app.post("/api/v1/projects/{project_id}/models/inspect")
    def inspect(project_id:str,body:LocalPath):return service.model_inspect(project_id,body.path)
    @app.post("/api/v1/projects/{project_id}/models/structure")
    def model_structure(project_id:str,body:ModelStructure):
        return service.model_structure(project_id,body.path,body.available_bytes)
    @app.post("/api/v1/projects/{project_id}/models/preflight")
    def model_preflight(project_id:str,body:ModelPreflight):return service.model_preflight(project_id,body.path,body.role)
    @app.get("/api/v1/projects/{project_id}/models")
    def models(project_id:str):return {"items":service.model_revisions(project_id)}
    @app.get("/api/v1/projects/{project_id}/models/{model_id}")
    def model_revision(project_id:str,model_id:str,revision:int|None=None,digest:str|None=None):
        return service.model_revision(project_id,model_id,revision=revision,digest=digest)
    @app.get("/api/v1/projects/{project_id}/datasets")
    def dataset_versions(project_id:str,studio:bool=False,cursor:str|None=None,limit:int=50,filter:str|None=None):
        if studio:return service.dataset_revision_list(project_id,cursor=cursor,limit=limit,filter=filter)
        return service._dataset_registry(project_id).list(project_id)
    @app.post("/api/v1/projects/{project_id}/datasets/multilingual/project")
    def multilingual_project(project_id:str,body:DatasetViewInput):
        return service.multilingual_project(project_id,body.dataset_rev,body.projection,body.role)
    @app.post("/api/v1/projects/{project_id}/datasets/multilingual/admission")
    def multilingual_admission(project_id:str,body:ViewAdmissionInput):
        return service.multilingual_admission(project_id,body.view_ref,**body.model_dump(exclude={"view_ref"}))
    @app.get("/api/v1/projects/{project_id}/datasets/{dataset_id}/files/{file_id}")
    def dataset_file(project_id:str,dataset_id:str,file_id:str,request:Request,revision:int|None=None,offset:int=0,limit:int=50):
        if "path" in request.query_params:raise ValueError("file preview accepts IDs, not paths")
        return service.dataset_file_preview(project_id,dataset_id,file_id,revision=revision,offset=offset,limit=limit)
    @app.post("/api/v1/projects/{project_id}/datasets/register")
    def dataset_register(project_id:str,body:DatasetRegister):
        return service.dataset_register(project_id,body.name,body.schema_type,path=body.path,plan_id=body.plan_id,tags=body.tags,parents=body.parents)
    @app.post("/api/v1/projects/{project_id}/datasets/diff")
    def dataset_diff(project_id:str,body:DatasetPair):
        return service._dataset_registry(project_id).diff(project_id,body.left,body.right)
    @app.post("/api/v1/projects/{project_id}/datasets/merge")
    def dataset_merge(project_id:str,body:DatasetMerge):
        return service._dataset_registry(project_id).merge(project_id,body.left,body.right,tags=body.tags)
    @app.get("/api/v1/projects/{project_id}/datasets/{version_id}")
    def dataset_version(project_id:str,version_id:str,revision:int|None=None):
        try:return service.dataset_revision_detail(project_id,version_id,revision=revision)
        except KeyError:return service._dataset_registry(project_id).get(project_id,version_id)
    @app.get("/api/v1/projects/{project_id}/datasets/{version_id}/export")
    def dataset_version_export(project_id:str,version_id:str,view:str="full"):
        return service._dataset_registry(project_id).export(project_id,version_id,view)
    @app.post("/api/v1/projects/{project_id}/data/columns")
    def data_columns(project_id:str,body:LocalPath):return service.data_columns(project_id,body.path)
    @app.post("/api/v1/projects/{project_id}/data/map")
    def data_map(project_id:str,body:DataMap):
        return service.data_map(project_id,body.path,schema=body.schema_type,mapping=body.mapping,direction=body.direction,group_field=body.group_field,stratum_field=body.stratum_field,expected_source=body.expected_source)
    @app.post("/api/v1/projects/{project_id}/data/convert")
    def data_convert(project_id:str,body:DataConvert):
        return service.data_convert(project_id,body.path,schema=body.schema_type,mapping=body.mapping,direction=body.direction,group_field=body.group_field,stratum_field=body.stratum_field,expected_source=body.expected_source,expected_mapping=body.expected_mapping)
    @app.post("/api/v1/projects/{project_id}/data/knowledge-search")
    def knowledge_search(project_id:str,body:KnowledgeSearch):
        return service.knowledge_search(project_id,body.path,body.query,body.limit)
    @app.post("/api/v1/projects/{project_id}/data/quality")
    def data_quality(project_id:str,body:DataQuality):
        return service.data_quality(project_id,body.schema_type,path=body.path,plan_id=body.plan_id,near_threshold=body.near_threshold,check_language=body.check_language,repairs=body.repairs,expected_source=body.expected_source)
    @app.post("/api/v1/projects/{project_id}/data/quality-save")
    def data_quality_save(project_id:str,body:DataQualitySave):
        return service.data_quality(project_id,body.schema_type,path=body.path,plan_id=body.plan_id,near_threshold=body.near_threshold,check_language=body.check_language,repairs=body.repairs,expected_report=body.expected_report,expected_source=body.expected_source)
    @app.post("/api/v1/projects/{project_id}/data/preview")
    def data(project_id:str,body:DataPreview):return service.data_preview(project_id,body.path,body.role,body.limit)
    @app.get("/api/v1/projects/{project_id}/studio/experience")
    def experience_library(project_id:str,method:str|None=None,outcome:str|None=None):
        return service.experience_library(project_id,method,outcome)
    @app.post("/api/v1/projects/{project_id}/studio/experience-advice")
    def experience_advice(project_id:str,body:StudioExperienceGoal):
        return service.studio_experience(project_id,**body.model_dump())
    @app.get("/api/v1/projects/{project_id}/studio/assets")
    def artifact_catalog(project_id:str,root:str):
        return service.artifact_catalog(project_id,root)
    @app.post("/api/v1/projects/{project_id}/studio/assets/register")
    def artifact_register(project_id:str,body:ArtifactRegister):
        return service.artifact_register(project_id,**body.model_dump())
    @app.post("/api/v1/projects/{project_id}/studio/assets/status")
    def artifact_status(project_id:str,body:ArtifactStatus):
        return service.artifact_status(project_id,**body.model_dump())
    @app.post("/api/v1/projects/{project_id}/studio/assets/reload")
    def artifact_reload(project_id:str,body:ArtifactReloadInput):
        if body.mode not in ("new_process","in_process"):
            raise ValueError("reload mode must be new_process or in_process")
        return service.artifact_reload_probe(project_id,body.root,body.asset_id,body.prompt,
                                             mode=body.mode,expected_artifact_digest=body.expected_artifact_digest)
    @app.get("/api/v1/projects/{project_id}/studio/methods")
    def method_catalog(project_id:str):return service.method_catalog(project_id)
    @app.get("/api/v1/projects/{project_id}/studio/method-form-contract")
    def method_form_contract(project_id:str):return service.method_form_contract(project_id)
    @app.get("/api/v1/projects/{project_id}/studio/method-presets")
    def method_presets(project_id:str,method_id:str|None=None):return service.method_presets(project_id,method_id)
    @app.post("/api/v1/projects/{project_id}/studio/methods/schema")
    def method_schema(project_id:str,body:MethodSchemaInput):
        return service.method_schema(project_id,body.method_revision,body.preset,body.overrides,body.context)
    @app.post("/api/v1/projects/{project_id}/studio/effective-config")
    def effective_config(project_id:str,body:EffectiveConfigInput):
        options=body.model_dump(exclude={"recipe","device"})
        return service.effective_config(project_id,body.recipe,body.device,**options)
    @app.post("/api/v1/projects/{project_id}/templates/validate")
    def template_validate(project_id:str,body:TemplateValidateInput):return service.template_validate(project_id,body.template,body.strict)
    @app.get("/api/v1/projects/{project_id}/templates/r41-preview")
    def r41_template_preview(project_id:str):return service.r41_template_preview(project_id)
    @app.get("/api/v1/projects/{project_id}/templates")
    def templates(project_id:str,cursor:str|None=None,limit:int=50,filter:str|None=None):return service.template_list(project_id,cursor,limit,filter)
    @app.post("/api/v1/projects/{project_id}/templates")
    def template_save(project_id:str,body:TemplateSaveInput):return service.template_save(project_id,body.template,body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/templates/{template_id}")
    def template_get(project_id:str,template_id:str,revision:int|None=None):return service.template_get(project_id,template_id,revision)
    @app.get("/api/v1/projects/{project_id}/methods")
    def methods(project_id:str,cursor:str|None=None,limit:int=50,filter:str|None=None):return service.method_list(project_id,cursor,limit,filter)
    @app.post("/api/v1/projects/{project_id}/methods")
    def method_save(project_id:str,body:MethodSaveInput):return service.method_save(project_id,body.method_revision,body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/methods/{method_id}")
    def method_get(project_id:str,method_id:str,revision:int|None=None):return service.method_get(project_id,method_id,revision)
    @app.get("/api/v1/projects/{project_id}/presets")
    def presets(project_id:str,cursor:str|None=None,limit:int=50,filter:str|None=None):return service.preset_list(project_id,cursor,limit,filter)
    @app.post("/api/v1/projects/{project_id}/presets")
    def preset_save(project_id:str,body:PresetSaveInput):return service.preset_save(project_id,body.preset,body.expected_revision)
    @app.get("/api/v1/projects/{project_id}/presets/{preset_id}")
    def preset_get(project_id:str,preset_id:str,revision:int|None=None):return service.preset_get(project_id,preset_id,revision)
    @app.get("/api/v1/projects/{project_id}/studio/eval-form-contract")
    def eval_form_contract(project_id:str):return service.eval_form_contract(project_id)
    @app.post("/api/v1/projects/{project_id}/studio/eval/schema")
    def eval_schema(project_id:str,body:EvalSchemaInput):return service.eval_schema(project_id,body.eval_method,body.selection_policy)
    @app.post("/api/v1/projects/{project_id}/studio/eval/source-draft")
    def eval_source_draft(project_id:str,body:EvalSourceInput):
        return service.eval_source_draft(project_id,body.source,**body.model_dump(exclude={"source"}))
    @app.post("/api/v1/projects/{project_id}/studio/eval/protocols")
    def eval_save_protocol(project_id:str,body:ProtocolSaveInput):
        options=body.model_dump(exclude={"eval_method","selection_policy"})
        return service.eval_save_protocol(project_id,body.eval_method,body.selection_policy,**options)
    @app.get("/api/v1/projects/{project_id}/studio/eval/protocols")
    def eval_protocols(project_id:str,cursor:str|None=None,limit:int=50):return service.eval_protocols(project_id,cursor,limit)
    @app.post("/api/v1/projects/{project_id}/studio/methods/source-draft")
    def method_source_draft(project_id:str,body:MethodSourceInput):
        return service.method_source_draft(project_id,body.source,**body.model_dump(exclude={"source"}))
    @app.post("/api/v1/projects/{project_id}/studio/method-preflight")
    def method_preflight(project_id:str,body:MethodPreflight):
        return service.method_preflight(project_id,**body.model_dump())
    @app.get("/api/v1/projects/{project_id}/studio/demand-templates")
    def demand_templates(project_id:str):return service.demand_templates(project_id)
    @app.post("/api/v1/projects/{project_id}/studio/derive-demand")
    def derive_demand(project_id:str,body:DemandDerive):
        return service.derive_demand(project_id,body.domain,body.preset,body.directions,body.scale,body.brief,body.proposal,body.recipe_raw)
    @app.post("/api/v1/projects/{project_id}/studio/proposal")
    def studio_proposal(project_id:str,body:StudioGoal):
        return service.studio_proposal(project_id,body.domain,body.goals,teacher=body.teacher,base_parameters=body.base_parameters,target_parameters=body.target_parameters,target_bytes=body.target_bytes,available_bytes=body.available_bytes)
    @app.get("/api/v1/projects/{project_id}/studio/templates")
    def studio_templates(project_id:str):return service.studio_templates(project_id)
    @app.post("/api/v1/projects/{project_id}/studio/templates/resolve")
    def studio_resolve_template(project_id:str,body:StudioTemplateResolveInput):
        return service.studio_resolve_template(project_id,body.template_id,body.overrides,
                                               version=body.version,model_ref=body.model_ref,data_refs=body.data_refs)
    @app.post("/api/v1/projects/{project_id}/studio/plan-preflight")
    def studio_plan_preflight(project_id:str,body:StudioPlanPreflightInput):
        return service.studio_plan_preflight(project_id,body.template_id,body.overrides,
                                             version=body.version,model_ref=body.model_ref,data_refs=body.data_refs,
                                             expected_snapshot_digest=body.expected_snapshot_digest)

    # R4.5 T06B evidence-bounded parameter advice & explicit-acceptance apply.
    # Project-scoped; evidence and trusted_receipts come only from server persisted receipts.
    @app.post("/api/v1/projects/{project_id}/studio/parameter-advice")
    def studio_parameter_advice(project_id:str,body:StudioParameterAdviceInput):
        return service.studio_parameter_advice(project_id,**body.model_dump())

    @app.post("/api/v1/projects/{project_id}/studio/parameter-advice/apply")
    def studio_parameter_advice_apply(project_id:str,body:StudioParameterAdviceApplyInput):
        return service.studio_parameter_suggestion_apply(project_id,**body.model_dump())
    @app.get("/api/v1/projects/{project_id}/dataset-factory/methods")
    def factory_methods(project_id:str):return service.data_factory_methods(project_id)
    @app.post("/api/v1/projects/{project_id}/dataset-factory/import")
    def factory_import(project_id:str,body:FactoryImportInput):return service.data_factory_import(project_id,**body.model_dump())
    @app.get("/api/v1/projects/{project_id}/dataset-factory/assets")
    def factory_assets(project_id:str):return service.data_factory_assets(project_id)
    @app.get("/api/v1/projects/{project_id}/dataset-factory/assets/{version_id}")
    def factory_asset(project_id:str,version_id:str):return service.data_factory_asset(project_id,version_id)
    @app.get("/api/v1/projects/{project_id}/dataset-factory/assets/{version_id}/export")
    def factory_export(project_id:str,version_id:str,view:str="FIT_PROMPTS_ONLY"):
        return service.data_factory_asset(project_id,version_id,view_name=view)
    @app.post("/api/v1/projects/{project_id}/dataset-factory/plan")
    def factory_plan(project_id:str,body:FactoryPlanInput):
        return service.data_factory_plan(project_id,body.settings.model_dump(),source_version=body.source_version)
    @app.post("/api/v1/projects/{project_id}/dataset-factory/run")
    def factory_run(project_id:str,body:FactoryRunInput):
        return service.data_factory_run(project_id,body.settings.model_dump(),body.request_key,source_version=body.source_version,
                                        expected_plan_id=body.expected_plan_id,approved=body.approved,retry=body.retry,
                                        background=body.background)
    @app.get("/api/v1/projects/{project_id}/dataset-factory/runs/{run_id}")
    def factory_status(project_id:str,run_id:str):return service.data_factory_status(project_id,run_id)
    @app.get("/api/v1/projects/{project_id}/dataset-factory/runs/{run_id}/stages/{stage_id}")
    def factory_stage(project_id:str,run_id:str,stage_id:str):return service.data_factory_status(project_id,run_id,stage_id)
    @app.get("/api/v1/projects/{project_id}/dataset-factory/experience")
    def factory_experience(project_id:str,method:str|None=None,outcome:str|None=None):
        return service.data_factory_experiences(project_id,method,outcome)

    # R6 03D GenerationStudio: candidate-only, offline-first, project-scoped.
    # Explicit plan/validate/pilot/batch/status; paid remote stays disabled.
    @app.get("/api/v1/projects/{project_id}/generation-studio/overview")
    def generation_studio_overview(project_id:str):return service.generation_studio_overview(project_id)
    @app.post("/api/v1/projects/{project_id}/generation-studio/plan")
    def generation_studio_plan(project_id:str,body:GenerationStudioPlanInput):
        return service.generation_studio_plan(project_id,**body.model_dump())
    @app.post("/api/v1/projects/{project_id}/generation-studio/validate")
    def generation_studio_validate(project_id:str,body:GenerationStudioValidateInput):
        return service.generation_studio_validate(project_id,body.template)
    @app.get("/api/v1/projects/{project_id}/generation-studio/templates")
    def generation_studio_templates(project_id:str,limit:int=50):
        return service.generation_studio_templates(project_id,limit=limit)
    @app.get("/api/v1/projects/{project_id}/generation-studio/templates/{template_id}")
    def generation_studio_template(project_id:str,template_id:str,revision:int|None=None):
        return service.generation_studio_template(project_id,template_id,revision=revision)
    @app.get("/api/v1/projects/{project_id}/generation-studio/runs")
    def generation_studio_runs(project_id:str,limit:int=20):
        return service.generation_studio_runs(project_id,limit=limit)
    @app.post("/api/v1/projects/{project_id}/generation-studio/runs")
    def generation_studio_execute(project_id:str,body:GenerationStudioExecuteInput):
        return service.generation_studio_execute(project_id,**body.model_dump())
    @app.get("/api/v1/projects/{project_id}/generation-studio/runs/{run_id}")
    def generation_studio_run_detail(project_id:str,run_id:str):
        return service.generation_studio_run_detail(project_id,run_id)
    @app.get("/api/v1/projects/{project_id}/generation-studio/candidates")
    def generation_studio_candidates(project_id:str):return service.generation_studio_candidates(project_id)
    @app.get("/api/v1/projects/{project_id}/generation-studio/candidates/{version_id}")
    def generation_studio_candidate(project_id:str,version_id:str):
        return service.generation_studio_candidate(project_id,version_id)
    @app.get("/api/v1/projects/{project_id}/generation-studio/candidates/{version_id}/export")
    def generation_studio_candidate_export(project_id:str,version_id:str,view:str="FIT_SUPERVISION"):
        return service.generation_studio_candidate_export(project_id,version_id,view=view)

    @app.post("/api/v1/projects/{project_id}/dataset-builder/plan")
    def dataset_plan(project_id:str,body:DatasetPlan):
        return service.dataset_plan(project_id,body.domain,body.brief,body.schema_type,body.direction,body.count,body.batch_size,body.max_tokens)
    @app.post("/api/v1/projects/{project_id}/dataset-builder/demand")
    def dataset_demand(project_id:str,body:DatasetDemand):
        return service.dataset_demand_plan(project_id,body.domain,body.brief,body.schema_type,body.recipe_ref,body.strata,body.budget,body.batch_size,body.max_tokens,body.existing_path,methods=body.methods,seed_path=body.seed_path,knowledge_path=body.knowledge_path,knowledge_query=body.knowledge_query,include_context=body.include_context)
    @app.post("/api/v1/projects/{project_id}/dataset-builder/{plan_id}/feedback")
    def dataset_feedback(project_id:str,plan_id:str,body:DatasetFeedback):
        return service.dataset_feedback(project_id,plan_id,**body.model_dump())
    @app.post("/api/v1/projects/{project_id}/dataset-builder/{plan_id}/refill")
    def dataset_refill(project_id:str,plan_id:str,body:DatasetRefill):
        return service.dataset_feedback(project_id,plan_id,**body.model_dump())
    @app.post("/api/v1/projects/{project_id}/dataset-builder/{plan_id}/window")
    def dataset_window(project_id:str,plan_id:str,body:DatasetWindow):
        return service.dataset_window(project_id,plan_id,body.start,body.max_batches,body.approved)
    @app.get("/api/v1/projects/{project_id}/dataset-builder/{plan_id}")
    def dataset_status(project_id:str,plan_id:str):return service.dataset_status(project_id,plan_id)
    @app.post("/api/v1/projects/{project_id}/dataset-builder/{plan_id}/advance")
    def dataset_advance(project_id:str,plan_id:str,body:DatasetAdvance):
        return service.dataset_advance(project_id,plan_id,body.index,body.approved)
    @app.get("/api/v1/projects/{project_id}/dataset-builder/{plan_id}/export")
    def dataset_export(project_id:str,plan_id:str):return service.dataset_export(project_id,plan_id)
    @app.post("/api/v1/projects/{project_id}/data/discover")
    def discover_data(project_id:str,body:SourceDiscovery):
        return service.discover_data_sources(project_id,body.provider,body.query,body.source,body.target,body.limit)
    @app.post("/api/v1/projects/{project_id}/data/search")
    def data_search(project_id:str,body:DataSearch):
        return service.data_search(project_id,body.path,body.query,body.direction,body.limit,body.exclude_group)
    @app.get("/api/v1/recipes/default")
    def default_recipe():return service.recipe()
    @app.post("/api/v1/recipes/validate")
    def validate_recipe(body:RecipeInput):return service.recipe(body.raw,revision=body.revision,overrides=body.overrides)

    @app.post("/api/v1/projects/{project_id}/local-dev/plan")
    def local_dev_plan(project_id:str,body:LocalDevPlan):
        return service.local_dev_plan(project_id,body.teacher,body.student,body.dev,body.max_new_tokens)
    @app.post("/api/v1/projects/{project_id}/local-dev/run")
    def local_dev_run(project_id:str,body:LocalDevRun):
        return service.run_local_dev(project_id,body.teacher,body.student,body.dev,body.max_new_tokens,
                                     body.expected_plan_id,body.request_key,body.approved)
    @app.post("/api/v1/projects/{project_id}/selection/evaluate")
    def evaluate_candidates(project_id:str,body:FixtureAssessment):
        return service.evaluate_fixture_candidates(project_id,body.max_new_tokens)
    @app.post("/api/v1/projects/{project_id}/selection/confirm")
    def confirm_pair(project_id:str,body:PairConfirmation):
        return service.confirm_fixture_pair(project_id,body.assessment_digest,body.teacher_id,body.student_id,body.approved)

    @app.post("/api/v1/projects/{project_id}/engineering-fixture/plan")
    def fixture_plan(project_id:str,body:FixturePlan):return service.fixture_plan(project_id,body.raw,body.overrides,body.selection_id)
    @app.post("/api/v1/projects/{project_id}/engineering-fixture")
    def run_fixture(project_id:str,body:FixtureRun):
        return service.run_fixture(project_id,body.request_key,body.raw,body.overrides,body.expected_plan_id,body.selection_id)
    @app.get("/api/v1/runs/{run_id}")
    def run_status(run_id:str):return service.run_status(run_id)
    @app.get("/api/v1/runs/{run_id}/stages/{stage_id}")
    def stage_result(run_id:str,stage_id:str):return service.stage_result(run_id,stage_id)
    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel(run_id:str,body:StrictBody):return service.cancel_run(run_id)

    # R4.5 T03A candidate run routes (additive; workspace runs capability stays PENDING).
    # Project-scoped; never accept command/verifier/authority/support flags or receipt bodies.
    @app.post("/api/v1/projects/{project_id}/runs/plan-preflight")
    def run_plan_preflight(project_id:str,body:RunPlanPreflightInput):
        if body.kind not in ("fixture","df13"):
            raise ValueError("unsupported HTTP run kind: "+body.kind)
        return service.run_plan_preflight(project_id,body.kind,template_id=body.template_id,
                                          overrides=body.overrides,version=body.version,
                                          model_ref=body.model_ref,data_refs=body.data_refs,
                                          expected_plan_digest=body.expected_plan_digest,
                                          expected_preflight_digest=body.expected_preflight_digest,
                                          selection_id=body.selection_id)

    @app.post("/api/v1/projects/{project_id}/runs")
    def submit_project_run(project_id:str,body:RunSubmitInput):
        return service.submit_run(project_id,body.request_key,expected_plan_digest=body.expected_plan_digest,
                                  expected_plan_id=body.expected_plan_id,
                                  expected_preflight_digest=body.expected_preflight_digest,
                                  confirmed=body.confirmed,background=body.background)

    @app.get("/api/v1/projects/{project_id}/runs")
    def list_project_runs(project_id:str):
        return service.list_project_runs(project_id)

    @app.get("/api/v1/projects/{project_id}/runs/{run_id}")
    def project_run_status(project_id:str,run_id:str):
        return service.project_run_status(project_id,run_id)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/cancel")
    def cancel_project_run(project_id:str,run_id:str,body:StrictBody):
        return service.cancel_project_run(project_id,run_id)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/resume")
    def resume_project_run(project_id:str,run_id:str,body:RunRecoveryInput):
        return service.resume_project_run(project_id,run_id,expected_plan_id=body.expected_plan_id,
                                          expected_plan_digest=body.expected_plan_digest,
                                          background=body.background)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/retry")
    def retry_project_run(project_id:str,run_id:str,body:RunRecoveryInput):
        return service.retry_project_run(project_id,run_id,expected_plan_id=body.expected_plan_id,
                                         expected_plan_digest=body.expected_plan_digest,
                                         background=body.background)

    # R4.5 T05B workbench delivery routes (candidate-only; reuses T03A/DF13 receipts).
    # Application-studio execution stays fail-closed and never routes here.
    # T07B: optional explicit zh/en/X direction-set selection parameterizes the
    # expected comparison slots; default query (no x_language) stays legacy two-direction.
    @app.get("/api/v1/projects/{project_id}/runs/{run_id}/comparison")
    def project_run_comparison(project_id:str,run_id:str,x_language:str|None=None,
                               direction_set_version:str="1.0.0",directions:str|None=None):
        if x_language is None:
            return service.project_run_comparison(project_id,run_id)
        from ..contracts.directional import DirectionSetContract
        dirs=tuple(x.strip() for x in directions.split(",") if x.strip()) if directions is not None else None
        contract=DirectionSetContract(x_language,version=direction_set_version,directions=dirs)
        return service.project_run_comparison(project_id,run_id,direction_contract=contract)

    # R4.5 T07B scoped six-direction controlled validation routes (CPU, candidate-only).
    # Never launch GPU or training; never accept HMAC keys/verifiers in request bodies.
    @app.post("/api/v1/projects/{project_id}/six-direction/contract")
    def six_direction_contract(project_id:str,body:SixDirectionContractInput):
        return service.six_direction_contract(project_id,x_language=body.x_language,
            version=body.version,directions=body.directions,languages=body.languages)

    @app.post("/api/v1/projects/{project_id}/six-direction/plan")
    def six_direction_plan(project_id:str,body:SixDirectionPlanInput):
        return service.six_direction_plan(project_id,direction_contract=body.direction_contract,
            weights=body.weights,budget=body.budget,data_ref=body.data_ref,model_ref=body.model_ref,
            specialist_directions=body.specialist_directions,namespace=body.namespace)

    @app.post("/api/v1/projects/{project_id}/six-direction/admission/verify")
    def six_direction_admission_verify(project_id:str,body:SixDirectionAdmissionInput):
        return service.six_direction_admission(project_id,direction_contract=body.direction_contract,
            data_ref=body.data_ref,namespace=body.namespace,record_ledger=body.record_ledger)

    @app.get("/api/v1/projects/{project_id}/six-direction/admission/receipts")
    def six_direction_admission_receipts(project_id:str):
        return service.six_direction_admission_receipts(project_id)

    @app.post("/api/v1/projects/{project_id}/six-direction/compare")
    def six_direction_compare(project_id:str,body:SixDirectionCompareInput):
        return service.six_direction_comparison(project_id,direction_contract=body.direction_contract,
            data_ref=body.data_ref,namespace=body.namespace)

    @app.get("/api/v1/projects/{project_id}/runs/{run_id}/archives")
    def project_run_archives(project_id:str,run_id:str):
        return service.project_run_archives(project_id,run_id)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/archive")
    def archive_project_run(project_id:str,run_id:str,body:RunArchiveInput):
        return service.archive_project_run_artifact(
            project_id,run_id,root=body.root,arm=body.arm,
            expected_artifact_digest=body.expected_artifact_digest,
            expected_plan_digest=body.expected_plan_digest,
            confirmed=body.confirmed,note=body.note)

    # R6 05C plan compiler routes (L2 /plans surface; legacy /runs routes above unchanged).
    # Pure unpinned preview; pin via POST /plans(preview_digest); independent prior confirm
    # via POST /plans/{id}/confirm; POST /runs never mints confirmation, never probes CUDA,
    # never starts training or background supervisor (run intents stay HOLD).
    from ..workflow.service import PlanCompilerGateError

    @app.exception_handler(PlanCompilerGateError)
    async def plan_compiler_gate_failed(request,exc):
        return JSONResponse(exc.body,status_code=exc.status_code)

    @app.post("/api/v1/projects/{project_id}/plans/preview")
    def plan_compiler_preview(project_id:str,body:PlanPreviewInput):
        return service.plan_compiler_preview(project_id,body.bindings,body.overrides,
                                             prior_plan_digest=body.prior_plan_digest,
                                             credential=body.credential)

    @app.post("/api/v1/projects/{project_id}/plans")
    def plan_compiler_save(project_id:str,body:PlanSaveInput):
        return service.plan_compiler_save(project_id,body.bindings,body.overrides,
                                          preview_digest=body.preview_digest,
                                          prior_plan_digest=body.prior_plan_digest,
                                          credential=body.credential)

    @app.get("/api/v1/projects/{project_id}/plans")
    def plan_compiler_list(project_id:str,limit:int=50,cursor:str|None=None):
        return service.plan_compiler_list(project_id,limit=limit,cursor=cursor)

    @app.get("/api/v1/projects/{project_id}/plans/{plan_id}")
    def plan_compiler_get(project_id:str,plan_id:str,revision:int|None=None):
        return service.plan_compiler_get(project_id,plan_id,revision=revision)

    @app.post("/api/v1/projects/{project_id}/plans/{plan_id}/confirm")
    def plan_compiler_confirm(project_id:str,plan_id:str,body:PlanConfirmInput):
        return service.plan_compiler_confirm(project_id,plan_id,plan_digest=body.plan_digest,
            preflight_digest=body.preflight_digest,confirmed=body.confirmed,
            overrides=body.overrides,request_key=body.request_key,credential=body.credential)

    @app.post("/api/v1/projects/{project_id}/plans/{plan_id}/runs",status_code=202)
    def plan_compiler_run_submit(project_id:str,plan_id:str,body:PlanRunSubmitInput):
        return service.plan_compiler_run_submit(project_id,plan_id,plan_digest=body.plan_digest,
            preflight_digest=body.preflight_digest,confirmed=body.confirmed,
            request_key=body.request_key,confirmation_id=body.confirmation_id,
            credential=body.credential)

    # R6 06A durable execution engine routes (explicit dispatch of 05C HOLD intents or
    # direct plan+request_key; CPU engineering only, never auto training/GPU).
    # Legacy /runs and 05C HOLD routes above stay unchanged.
    @app.post("/api/v1/projects/{project_id}/plans/{plan_id}/runs/{run_id}/dispatch",status_code=202)
    def plan_dag_dispatch_intent(project_id:str,plan_id:str,run_id:str,body:PlanDagDispatchInput):
        return service.plan_compiler_dispatch(project_id,plan_id,plan_digest=body.plan_digest,
            preflight_digest=body.preflight_digest,confirmation_id=body.confirmation_id,
            confirmed=body.confirmed,request_key=body.request_key,run_id=run_id,
            execution_mode=body.execution_mode,background=body.background,
            facts=body.facts,handler_bindings=body.handler_bindings,credential=body.credential)

    @app.post("/api/v1/projects/{project_id}/plans/{plan_id}/dispatch",status_code=202)
    def plan_dag_direct_dispatch(project_id:str,plan_id:str,body:PlanDagDirectDispatchInput):
        return service.plan_compiler_dispatch(project_id,plan_id,plan_digest=body.plan_digest,
            preflight_digest=body.preflight_digest,confirmation_id=body.confirmation_id,
            confirmed=body.confirmed,request_key=body.request_key,
            execution_mode=body.execution_mode,background=body.background,
            facts=body.facts,handler_bindings=body.handler_bindings,credential=body.credential)

    @app.get("/api/v1/projects/{project_id}/plans/{plan_id}/runs")
    def plan_dag_list_runs(project_id:str,plan_id:str,limit:int=50,cursor:str|None=None):
        return service.plan_dag_list(project_id,plan_id=plan_id,limit=limit,cursor=cursor)

    @app.get("/api/v1/projects/{project_id}/runs/{run_id}/tasks/{task_id}")
    def dag_run_task_detail(project_id:str,run_id:str,task_id:str,attempt:int|None=None,
                            after:int=0,limit:int=50):
        return service.dag_run_task_detail(project_id,run_id,task_id,attempt=attempt,
                                           after=after,limit=limit)

    @app.get("/api/v1/projects/{project_id}/runs/{run_id}/logs")
    def dag_run_logs(project_id:str,run_id:str,after:int=0,limit:int=100,
                     task_id:str|None=None,attempt:int|None=None):
        return service.dag_run_logs(project_id,run_id,after=after,limit=limit,
                                    task_id=task_id,attempt=attempt)

    @app.get("/api/v1/projects/{project_id}/runs/{run_id}/events")
    def dag_run_events(project_id:str,run_id:str,after:int=0,limit:int=100,
                       task_id:str|None=None,attempt:int|None=None):
        return service.dag_run_logs(project_id,run_id,after=after,limit=limit,
                                    task_id=task_id,attempt=attempt)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/actions")
    def dag_run_actions(project_id:str,run_id:str,body:RunDagActionInput):
        return service.dag_run_action(project_id,run_id,body.action,
            expected_generation=body.expected_generation,background=body.background,
            task_id=body.task_id,facts=body.facts,decision=body.decision)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/tasks/{task_id}/handoff/preview")
    def dag_handoff_preview(project_id:str,run_id:str,task_id:str,body:DagHandoffPreviewInput):
        return service.dag_handoff_preview(project_id,run_id,task_id,
            manifest_digest=body.manifest_digest,mapping_revision=body.mapping_revision,
            payload=body.payload)

    @app.post("/api/v1/projects/{project_id}/runs/{run_id}/tasks/{task_id}/handoff/accept")
    def dag_handoff_accept(project_id:str,run_id:str,task_id:str,body:DagHandoffAcceptInput):
        return service.dag_handoff_accept(project_id,run_id,task_id,
            preview_digest=body.preview_digest,manifest_digest=body.manifest_digest,
            mapping_revision=body.mapping_revision,payload=body.payload,
            background=body.background)

    @app.get("/api/v1/projects/{project_id}/dag-handoffs/{handoff_id}")
    def dag_handoff_detail(project_id:str,handoff_id:str):
        return service.dag_handoff_detail(project_id,handoff_id)

    # R6 08A independent evaluation & selection (shared by model library and nodes).
    # Append-only routes; both paths below delegate to the exact same shared service instance.
    from ..evaluation.independent import (
        get_independent_evaluation_service as _get_08a_service,
        capabilities_payload as _cap_08a, scenario_catalog as _scen_08a,
    )
    from ..contracts.recipe import FieldError as _FieldError08A

    def _indep_eval_08a(project_id:str):
        return _get_08a_service(service)

    @app.get("/api/v1/projects/{project_id}/evaluation/capabilities")
    def independent_eval_capabilities(project_id:str):
        return _cap_08a(_indep_eval_08a(project_id),project_id)

    @app.post("/api/v1/projects/{project_id}/evaluation/compare")
    @app.post("/api/v1/projects/{project_id}/models/compare-evaluation")
    def independent_eval_compare(project_id:str,body:IndependentEvalCompareInput):
        svc=_indep_eval_08a(project_id)
        mrefs=body.modelRefs
        if mrefs is not None and body.model_refs is not None and mrefs!=body.model_refs:
            raise _FieldError08A("modelRefs","supply only one of modelRefs or model_refs")
        if mrefs is None:
            mrefs=body.model_refs
        protocol=body.protocol
        dataset=body.dataset
        benchmark=body.benchmark
        fixture_comet=body.fixture_comet
        if body.scenario is not None:
            catalog={s["id"]:s for s in _scen_08a(project_id)}
            scen=catalog.get(body.scenario)
            if scen is None:
                raise _FieldError08A("scenario","unknown 08A scenario",None,
                                     code="UNKNOWN_SCENARIO",allowed=sorted(catalog))
            if mrefs is None:mrefs=scen["model_refs"]
            if protocol is None:protocol=scen["protocol"]
            if dataset is None and body.dataset_path is None:dataset=scen["dataset"]
            if benchmark is None:benchmark=bool(scen["benchmark"])
            if fixture_comet is None and scen.get("fixture_comet") is not None:
                fixture_comet=scen["fixture_comet"]
        if mrefs is None:
            raise _FieldError08A("modelRefs","modelRefs is required",None,code="MISSING_MODEL_REFS")
        if protocol is None:
            raise _FieldError08A("protocol","protocol is required",None,code="MISSING_PROTOCOL")
        is_fixture_ds=isinstance(dataset,dict) and bool(
            dataset.get("fixture") or dataset.get("fixture_id")
            or dataset.get("namespace")=="engineering_fixture")
        if body.severe_labels is not None and not is_fixture_ds:
            raise _FieldError08A("severe_labels",
                "client-supplied semantic labels are only accepted on engineering_fixture datasets; "
                "application semantic review requires server-side adjudication provenance",
                None,code="CLIENT_SEMANTIC_LABELS_FORBIDDEN")
        options={"family_resamples":body.family_resamples,"prefer_throughput":body.prefer_throughput,
                 "benchmark":bool(benchmark) if benchmark is not None else False}
        for k,v in (("selection_policy",body.selection_policy),("baseline",body.baseline),
                    ("dataset",dataset),("dataset_path",body.dataset_path),
                    ("batch_sizes",body.batch_sizes),("fixture_comet",fixture_comet),
                    ("severe_labels",body.severe_labels),("fit_lineage",body.fit_lineage)):
            if v is not None:options[k]=v
        return svc.evaluate(project_id,model_refs=mrefs,protocol=protocol,
                            request_key=body.request_key,persist=body.persist,**options)

    @app.get("/api/v1/projects/{project_id}/evaluation/runs")
    def independent_eval_runs(project_id:str,cursor:str|None=None,limit:int=50):
        svc=_indep_eval_08a(project_id)
        if svc.project_validator is not None:svc.project_validator(project_id)
        return svc.list_runs(project_id,cursor=cursor,limit=limit)

    @app.get("/api/v1/projects/{project_id}/evaluation/runs/{evaluation_id}")
    def independent_eval_run_detail(project_id:str,evaluation_id:str):
        svc=_indep_eval_08a(project_id)
        if svc.project_validator is not None:svc.project_validator(project_id)
        return svc.get_run(project_id,evaluation_id)

    # R6 08B candidate registration, merge, quantization, trial/adopt/export separation.
    # Reuses the exact 02A/02B ModelImportRegistry (model-imports.sqlite3) and project store.
    from ..models.registry.candidates import (
        CandidateModelService as _CandidateModelService,
        CandidateTransformError as _CandidateTransformError,
        create_candidate_router as _create_candidate_router,
    )

    @app.exception_handler(_CandidateTransformError)
    async def candidate_transform_failed(request,exc):
        status=(409 if exc.code in ("DUPLICATE_MODEL_NAME","ENTITY_NAME_CONFLICT","REQUEST_KEY_CONFLICT",
                                    "REVISION_CONFLICT","ADOPTION_CONFLICT","EXPORT_TARGET_CONFLICT",
                                    "IMMUTABLE_TARGET_CONFLICT","EXPORT_BYTES_CHANGED","TRANSFORM_RUN_CONFLICT",
                                    "PUBLISH_INTEGRITY_CONFLICT","REVOKE_TARGET_MISMATCH","META_INTEGRITY",
                                    "ORPHAN_REVISION_MISSING_META")
                else 504 if exc.code=="TRIAL_TIMEOUT"
                else 404 if exc.code in ("MODEL_REVISION_NOT_FOUND","EXPORT_NOT_FOUND",
                                         "EXPORT_FILE_NOT_ALLOWED","PROJECT_FORBIDDEN")
                else 400)
        return JSONResponse({"detail":{"code":exc.code,"message":str(exc),"reasons":exc.reasons,
                                      "details":exc.details,"receipt":exc.receipt,"replayed":exc.replayed}},
                            status_code=status)

    def _candidate_project_ok(project_id:str)->bool:
        try:
            service.store.project(project_id)
        except KeyError:
            return False
        return True

    candidate_service=service.__dict__.get("_candidate_model_service_08b")
    if candidate_service is None:
        registry=service._model_import_registry()
        approved=tuple(Path(p).resolve() for p in registry.approved_roots)+tuple(
            Path(p).resolve() for p in registry.cache_roots)
        default_output=(Path(service.root)/"candidate-assets").resolve()
        if approved and not any(default_output.is_relative_to(root) for root in approved):
            output_root=Path(approved[0])/"candidate-assets"
        else:
            output_root=default_output
        candidate_service=_CandidateModelService(
            registry,output_root,authorize_project=_candidate_project_ok)
        service.__dict__["_candidate_model_service_08b"]=candidate_service
    app.include_router(_create_candidate_router(
        candidate_service,authorize_project=_candidate_project_ok))

    # R6 06E authoritative error envelope (exact status_code, code, repair_prompt)
    # for stock handoff accept gates and 06E bridge calls surfaced over HTTP.
    from ..workflow.data_factory import GenerationReturnError as _GenerationReturnError

    @app.exception_handler(_GenerationReturnError)
    async def generation_return_failed(request,exc):
        return JSONResponse(exc.body,status_code=exc.status_code)

    # R6 07C read-only resource monitoring & ETA routes backed by recovery.py
    # collectors over the real StateStore / DeviceLeaseManager telemetry.
    # Cross-project or unknown project/job/device -> 404 (never leak other-project
    # job existence); pure estimate route never touches queue or GPU.
    from ..workflow.recovery import (
        collect_job_resource_eta as _collect_job_resource_eta,
        collect_device_resource_monitor as _collect_device_resource_monitor,
        estimate_resource_eta as _estimate_resource_eta,
    )
    from ..contracts.recipe import FieldError as _EtaFieldError

    def _07c_require_project(project_id:str)->None:
        service.store.project(project_id)  # KeyError -> existing 404 handler

    @app.get("/api/v1/projects/{project_id}/jobs/{job_id}/resource-eta")
    def job_resource_eta_07c(project_id:str,job_id:str):
        _07c_require_project(project_id)
        try:
            job=service.store.leases.get_job(job_id)
        except KeyError:
            raise KeyError("job not found in project")
        if job.get("project_id")!=project_id:
            raise KeyError("job not found in project")
        return _collect_job_resource_eta(service.store,job_id,project_id=project_id)

    @app.get("/api/v1/projects/{project_id}/resource-devices/{device_uuid}/monitor")
    def resource_device_monitor_07c(project_id:str,device_uuid:str):
        _07c_require_project(project_id)
        return _collect_device_resource_monitor(service.store,device_uuid,project_id=project_id)

    @app.post("/api/v1/projects/{project_id}/resource-eta/estimate")
    def resource_eta_estimate_07c(project_id:str,body:dict[str,Any]=Body(...)):
        _07c_require_project(project_id)
        tel=dict(body)
        j=dict(tel.get("job")) if isinstance(tel.get("job"),dict) else {}
        for label, val in (("job.project_id", j.get("project_id")), ("project_id", tel.get("project_id"))):
            if isinstance(val,str) and val.strip() and val!=project_id:
                raise _EtaFieldError(label,"telemetry project_id differs from path project_id",
                                     None,code="CROSS_PROJECT_DENIED")
        if j.get("project_id") is None:
            j["project_id"]=project_id
        tel["job"]=j
        return _estimate_resource_eta(tel)

    # R6 09B experience retrieval, advice and run->template extraction routes (built-in mount).
    from ..workflow.experience_advisor import (
        create_experience_advisor_router as _create_exp_adv_router,
        get_experience_advisor_service as _get_exp_adv_service,
    )
    app.include_router(_create_exp_adv_router(_get_exp_adv_service(service)))

    return app
