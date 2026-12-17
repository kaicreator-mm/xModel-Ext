"""Finite declarative recipe validation. No execution, filesystem or plugin loading."""
from dataclasses import dataclass
from types import MappingProxyType
from math import isfinite
import re
from .legacy import require, canonical, loads, digest
from .identity import (VIEWS, sha256, ModelRef, ProviderModelRef, model_subject_digest, DatasetManifest, EvaluationProtocol,
                       SelectionReceipt, RunSpec, record_identity)

from .data_factory import TypedDatasetRef,DataFactoryConfig

ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
def identifier(x):
    require(isinstance(x, str) and ID.fullmatch(x) is not None, "invalid identifier")

def fields(obj, required, optional=()):
    require(type(obj) is dict and set(required) <= obj.keys() <= set(required)|set(optional), "missing or unsupported fields")

@dataclass(frozen=True, slots=True)
class Port:
    types: tuple[str, ...]
    role: str | None = None
    view: str | None = None

@dataclass(frozen=True, slots=True)
class CapabilityDefinition:
    capability_id: str
    version: str
    owner: str
    inputs: tuple[tuple[str, Port], ...]
    outputs: tuple[tuple[str, Port], ...]
    params: tuple[tuple[str, str], ...] = ()
    input_views: tuple[tuple[str, str], ...] = ()

def port(t, role=None, view=None):
    return Port((t,) if isinstance(t, str) else t, role, view)

MODEL = port("ModelRef")
STUDENT = port("ModelRef", "student")
TEACHER = port(("ModelRef","ProviderModelRef"), "teacher")
ARTIFACT = port("ModelArtifact")
FIT = port("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST")
DEV = port("DatasetManifest", "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY")
MATCH_REF = port("DatasetManifest", "FIT", "FIT_MATCHED_REFERENCE")
MATCH_TEACH = port("DatasetManifest", "FIT", "FIT_MATCHED_TEACHER")
PROTOCOL = port("EvaluationProtocol")
REPORT = port("EvaluationReport")
BUDGET = port("MatchedBudgetPlan")
TRAIN = port("TrainingReceipt")
COMP = port("ComparisonReport")
TYPED_FIT = port("TypedDatasetRef","FIT","TYPED_FIT_CANDIDATE")
FACTORY_CONFIG = port("DataFactoryConfig")

def cap(name, owner, inputs, outputs, params=None, views=None):
    return CapabilityDefinition(name, "1", owner, tuple(inputs.items()), tuple(outputs.items()),
                                tuple((params or {}).items()), tuple((views or {}).items()))

CAPABILITIES = MappingProxyType({x.capability_id:x for x in (
    cap("evaluation.generate_score", "E01", {"model":port(("ModelRef","ProviderModelRef","ModelArtifact")), "data":DEV,"protocol":PROTOCOL}, {"report":REPORT}, {"max_new_tokens":"integer"}),
    cap("evaluation.teacher_qualification", "E01", {"teacher":REPORT,"baseline":REPORT,"protocol":PROTOCOL,"selection":port("SelectionReceipt")},{"qualification":port("TeacherQualificationReceipt")}),
    cap("generation.teacher_response", "G01", {"teacher":TEACHER,"fit":FIT,"qualification":port("TeacherQualificationReceipt")},{"raw":port("GeneratedDataset")},{"max_new_tokens":"integer"},{"fit":"FIT_PROMPTS_ONLY"}),
    cap("data.match_supervision","D01",{"raw":port("GeneratedDataset"),"fit":FIT,"protocol":PROTOCOL},{"reference":MATCH_REF,"teacher":MATCH_TEACH,"budget":BUDGET}),
    cap("training.lora_sft","T01",{"student":STUDENT,"data":port("DatasetManifest","FIT"),"budget":BUDGET},{"model":ARTIFACT,"receipt":TRAIN},{"rank":"integer","learning_rate":"number","max_steps":"integer"}),
    cap("evaluation.compare","E01",{"base":REPORT,"teacher":REPORT,"reference":REPORT,"candidate":REPORT,"reference_training":TRAIN,"candidate_training":TRAIN,"budget":BUDGET},{"report":COMP}),
    cap("pruning.depth_recovery","ST03.4",{"student":STUDENT,"fit":FIT,"dev":port("DatasetManifest","DEV_SELECTION","DEV_CORPUS_TEXT"),"retention":port("DatasetManifest","RETENTION","RETENTION_CORPUS_TEXT")},{"receipt":port("RecoveryReceipt")},{"keep_layer":"integer","max_steps":"integer","learning_rate":"number","max_length":"integer"}),
    cap("model.export_reload","T01",{"model":ARTIFACT,"comparison":COMP},{"artifact":ARTIFACT,"receipt":port("ExportReceipt")}),
    cap("data.factory_generate","DF11",{"source":TYPED_FIT,"config":FACTORY_CONFIG},{"candidate":TYPED_FIT}),
    cap("data.factory_generate_root","DF11",{"config":FACTORY_CONFIG},{"candidate":TYPED_FIT}),
    cap("data.factory_screen","DF11",{"source":TYPED_FIT,"config":FACTORY_CONFIG},{"candidate":TYPED_FIT}),
    cap("data.factory_compose","DF11",{"source":TYPED_FIT,"config":FACTORY_CONFIG},{"candidate":TYPED_FIT}),
    cap("data.factory_publish","DF11",{"source":TYPED_FIT,"config":FACTORY_CONFIG},{"candidate":TYPED_FIT}),
)})
GROUP = MappingProxyType({"evaluation":"METRIC","generation":"GEN","data":"DATA","training":"SFT","model":"SFT","pruning":"PRUNE"})
INPUT_TYPES = {"ModelRef","ProviderModelRef", "DatasetManifest", "EvaluationProtocol", "SelectionReceipt","TypedDatasetRef","DataFactoryConfig"}
@dataclass(frozen=True, slots=True)
class AdapterSupport:
    capability_id: str
    adapter_version: str | None = None
    evidence_digest: str | None = None
    state: str = "UNQUALIFIED"
    def __post_init__(self):
        require(self.capability_id in CAPABILITIES, "unknown capability")
        require(self.state in {"UNQUALIFIED","DISABLED","VERIFIED"}, "invalid support state")
        if self.state == "VERIFIED":
            require(isinstance(self.adapter_version, str) and bool(self.adapter_version.strip()), "version required")
            sha256(self.evidence_digest)
    @property
    def has_evidence(self):
        # Metadata alone is not an execution grant; W01 must resolve and authenticate evidence.
        return self.state == "VERIFIED"

def effective_registry():
    return {"schema_version":1,
            "capabilities":{k:{"definition_version":v.version,"owner":v.owner,"support":"UNQUALIFIED","runnable":False}
                            for k,v in CAPABILITIES.items()},
            "sources":{"local_jsonl":"REQUIRED_UNQUALIFIED","hub_metadata":"METADATA_ONLY_UNQUALIFIED",
                       "json":"DISABLED","csv":"DISABLED","parquet":"DISABLED","hub_import":"DISABLED","synthesis":"DISABLED"},
            "acquisition_policy":"NEVER"}

def parse_port(value):
    fields(value, ("type",), ("role","view"))
    t,r,v=value["type"],value.get("role"),value.get("view")
    require(isinstance(t,str) and t in INPUT_TYPES, "unsupported input type")
    if t=="ModelRef":
        require(isinstance(r,str) and r in {"student","teacher"} and v is None, "model role required")
    elif t=="ProviderModelRef":
        require(r=="teacher" and v is None,"provider teacher role required")
    elif t=="TypedDatasetRef":
        require(r=="FIT" and v=="TYPED_FIT_CANDIDATE","typed FIT candidate port required")
    elif t=="DatasetManifest":
        require(isinstance(r,str) and isinstance(v,str) and r in VIEWS and v in VIEWS[r], "dataset role/view required")
    else:
        require(r is None and v is None, "unexpected role/view")
    return port(t,r,v)

def compatible(actual, expected):
    return (set(actual.types)<=set(expected.types) and
            (expected.role is None or actual.role==expected.role) and
            (expected.view is None or actual.view==expected.view))

def numeric(value, kind):
    return (type(value) is int if kind=="integer" else
            type(value) in (int,float) and (type(value) is int or isfinite(value)))

def check_value(value, spec):
    require(numeric(value,spec["type"]), "wrong parameter type")
    for key,ok in (("minimum",lambda x:value>=x),("maximum",lambda x:value<=x),
                   ("exclusiveMinimum",lambda x:value>x)):
        if key in spec:
            require(ok(spec[key]), "parameter bound violation")

def check_param(spec):
    fields(spec,("type",),("default","required","minimum","maximum","exclusiveMinimum"))
    require(isinstance(spec["type"],str) and spec["type"] in {"integer","number"}, "unsupported parameter type")
    require(type(spec.get("required",False)) is bool, "invalid required")
    require("default" in spec or spec.get("required") is True, "parameter needs default or required")
    for key in ("minimum","maximum","exclusiveMinimum"):
        if key in spec:
            require(numeric(spec[key],spec["type"]), "invalid parameter bound")
    if "minimum" in spec and "maximum" in spec:
        require(spec["minimum"]<=spec["maximum"], "inconsistent bounds")
    if "exclusiveMinimum" in spec and "maximum" in spec:
        require(spec["exclusiveMinimum"]<spec["maximum"], "inconsistent exclusive bound")
    if "default" in spec:
        check_value(spec["default"],spec)

def native_parameter(name,value):
    # Allowlisted native controls with invariant bounds, independent of imported preset schema.
    if name=="rank":
        require(type(value) is int and 1<=value<=64, "rank out of range")
    elif name=="learning_rate":
        require(numeric(value,"number") and value>0, "learning rate must be positive")
    elif name=="keep_layer":
        require(type(value) is int and 0<=value<=4095,"layer index out of range")
    elif name=="max_length":
        require(type(value) is int and 8<=value<=4096,"length out of range")
    elif name in {"max_steps","max_new_tokens"}:
        require(type(value) is int and value>=1, "positive integer required")
    else:
        require(False,"unregistered parameter")

def validate_relationships(value, resolved=None, records=None):
    """Resolve semantic lineage through typed edges, never caller-chosen IDs.

    This is a static/plan check, not authentication of actual worker receipts.
    """
    stages = {s["id"]: s for s in value["stages"]}
    ports = value["inputs"]

    def producer(ref, capability, output):
        kind, sid, name = ref.split(".")
        require(kind == "stage" and name == output and
                stages[sid]["capability"] == capability, "unexpected lineage producer")
        return stages[sid]

    def external(ref, expected):
        parts = ref.split(".")
        require(len(parts) == 2 and parts[0] == "input" and
                compatible(parse_port(ports[parts[1]]), expected),
                "unresolved or ambiguous external lineage")
        return parts[1]

    def score(ref):
        return producer(ref, "evaluation.generate_score", "report")

    def controls_equal(a, b):
        if resolved is not None:
            aa = {k: resolved[v[6:]] for k, v in a.get("parameters", {}).items()}
            bb = {k: resolved[v[6:]] for k, v in b.get("parameters", {}).items()}
            require(aa == bb, "mismatched resolved controls")

    def eval_equal(a, b):
        require(a["inputs"]["data"] == b["inputs"]["data"] and
                a["inputs"]["protocol"] == b["inputs"]["protocol"],
                "mismatched evaluation manifest/protocol")
        controls_equal(a, b)

    def qualification(q):
        qi = q["inputs"]
        teacher, baseline = score(qi["teacher"]), score(qi["baseline"])
        ti, bi = teacher["inputs"], baseline["inputs"]
        teacher_key = external(ti["model"], TEACHER)
        student_key = external(bi["model"], STUDENT)
        dev_key = external(ti["data"], DEV)
        protocol_key = external(qi["protocol"], PROTOCOL)
        selection_key = external(qi["selection"], port("SelectionReceipt"))
        eval_equal(teacher, baseline)
        require(ti["protocol"] == qi["protocol"], "qualification protocol mismatch")
        if records is not None:
            s = records[selection_key]
            require(s.teacher_digest == model_subject_digest(records[teacher_key]) and
                    s.student_digest == records[student_key].content_digest and
                    s.dev_manifest_digest == records[dev_key].manifest_digest and
                    s.protocol_digest == records[protocol_key].protocol_digest,
                    "selection identity mismatch")
        return teacher, baseline

    def generation(g):
        gi = g["inputs"]
        q = producer(gi["qualification"], "evaluation.teacher_qualification", "qualification")
        teacher, baseline = qualification(q)
        require(gi["teacher"] == teacher["inputs"]["model"],
                "generation teacher differs from qualified teacher")
        return teacher, baseline

    def match(m):
        mi = m["inputs"]
        g = producer(mi["raw"], "generation.teacher_response", "raw")
        teacher, baseline = generation(g)
        require(mi["fit"] == g["inputs"]["fit"] and
                mi["protocol"] == baseline["inputs"]["protocol"],
                "matched FIT/protocol lineage mismatch")
        return teacher, baseline

    for stage in stages.values():
        cap_id = stage["capability"]
        si = stage["inputs"]
        if cap_id.startswith("data.factory_"):
            config=external(si["config"],FACTORY_CONFIG)
            if cap_id=="data.factory_generate":
                external(si["source"],TYPED_FIT)
            elif cap_id=="data.factory_generate_root":
                pass
            else:
                predecessor={"data.factory_screen":"data.factory_generate",
                             "data.factory_compose":"data.factory_screen",
                             "data.factory_publish":"data.factory_compose"}[cap_id]
                if cap_id=="data.factory_screen" and si["source"].startswith("stage."):
                    parts=si["source"].split(".")
                    if len(parts)==3 and parts[1] in stages and stages[parts[1]]["capability"]=="data.factory_generate_root":
                        predecessor="data.factory_generate_root"
                upstream=producer(si["source"],predecessor,"candidate")
                require(upstream["inputs"]["config"]==si["config"],"factory config lineage mismatch")
        elif cap_id == "evaluation.teacher_qualification":
            qualification(stage)
        elif cap_id == "generation.teacher_response":
            generation(stage)
        elif cap_id == "data.match_supervision":
            match(stage)
        elif cap_id == "evaluation.compare":
            reference = producer(si["reference_training"], "training.lora_sft", "receipt")
            candidate = producer(si["candidate_training"], "training.lora_sft", "receipt")
            ri, ci = reference["inputs"], candidate["inputs"]
            require(reference["id"] != candidate["id"], "comparison requires distinct training arms")
            budget = producer(si["budget"], "data.match_supervision", "budget")
            prefix = "stage." + budget["id"] + "."
            require(ri["budget"] == ci["budget"] == si["budget"] and
                    ri["data"] == prefix + "reference" and ci["data"] == prefix + "teacher",
                    "comparison arms must consume the same matched budget and correct FIT views")
            require(ri["student"] == ci["student"], "comparison student/base mismatch")
            controls_equal(reference, candidate)
            teacher, baseline = match(budget)
            require(si["teacher"] == "stage." + teacher["id"] + ".report" and
                    si["base"] == "stage." + baseline["id"] + ".report" and
                    ri["student"] == baseline["inputs"]["model"],
                    "comparison baseline/teacher selection lineage mismatch")
            for arm, score_port in ((reference, "reference"), (candidate, "candidate")):
                report = score(si[score_port])
                require(report["inputs"]["model"] == "stage." + arm["id"] + ".model",
                        "comparison score-to-training lineage mismatch")
                eval_equal(baseline, report)

def validate_graph(value):
    fields(value,("schema_version","recipe_id","revision","title","objective","method_refs","inputs","parameters","stages","execution"),
           ("status","notes"))
    require(type(value["schema_version"]) is int and value["schema_version"]==1, "unsupported schema")
    identifier(value["recipe_id"])
    require(isinstance(value["revision"],str) and re.fullmatch(r"\d+\.\d+\.\d+",value["revision"]), "invalid revision")
    require(isinstance(value["title"],str) and bool(value["title"].strip()),"title required")
    require(value["objective"]=="domain_specialization","unsupported objective")
    require(type(value["method_refs"]) is list and all(isinstance(x,str) and re.fullmatch(r"R\d{2}",x) for x in value["method_refs"]), "invalid method refs")
    require(type(value["inputs"]) is dict and type(value["parameters"]) is dict, "invalid inputs/params")
    require(len(value["inputs"])<=64 and len(value["parameters"])<=64, "input/parameter limit")
    for k in (*value["inputs"],*value["parameters"]): identifier(k)
    inputs={k:parse_port(v) for k,v in value["inputs"].items()}
    params=value["parameters"]
    for spec in params.values(): check_param(spec)
    expected_execution={"gpu_policy":"serial_resource_admission","acquisition_policy":"NEVER","on_error":"stop_affected_dependents","approval":"explicit_run","resume":"verified_stage_or_native_checkpoint"}
    require(value["execution"]==expected_execution,"unsupported execution policy")
    require(value.get("status","DESIGN_EXAMPLE_NOT_EXECUTABLE") in {"DESIGN_EXAMPLE_NOT_EXECUTABLE","CONTRACT_VALIDATED_NOT_EXECUTABLE"},"unsupported recipe status")
    require(type(value.get("notes",[])) is list and all(isinstance(x,str) for x in value.get("notes",[])),"invalid notes")
    require(type(value["stages"]) is list and 0<len(value["stages"])<=128,"invalid stage count")
    stages={}
    for stage in value["stages"]:
        fields(stage,("id","capability","tool_group","inputs","outputs"),("parameters","input_view"))
        identifier(stage["id"])
        require(stage["id"] not in stages,"duplicate stage id")
        require(isinstance(stage["capability"],str) and stage["capability"] in CAPABILITIES,"unknown capability")
        definition=CAPABILITIES[stage["capability"]]
        require(stage["tool_group"]==GROUP[stage["capability"].split(".")[0]],"wrong tool group")
        require(stage["outputs"]=={k:v.types[0] for k,v in definition.outputs},"output port mismatch")
        require(stage.get("input_view",{})==dict(definition.input_views),"required role-filter view mismatch")
        stages[stage["id"]]=(stage,definition)
    edges={k:set() for k in stages}
    def resolve(ref, target):
        require(isinstance(ref,str),"reference must be string")
        parts=ref.split(".")
        if len(parts)==2 and parts[0]=="input":
            require(parts[1] in inputs,"missing input")
            return inputs[parts[1]]
        require(len(parts)==3 and parts[0]=="stage" and parts[1] in stages,"missing stage")
        outputs=dict(stages[parts[1]][1].outputs)
        require(parts[2] in outputs,"missing stage output")
        edges[target].add(parts[1])
        return outputs[parts[2]]
    for sid,(stage,definition) in stages.items():
        required=dict(definition.inputs)
        fields(stage["inputs"],required)
        for name,ref in stage["inputs"].items():
            actual=resolve(ref,sid)
            require(compatible(actual,required[name]),"port type/role/view mismatch")
            if definition.capability_id=="training.lora_sft" and name=="data":
                require(actual.view in {"FIT_MATCHED_REFERENCE","FIT_MATCHED_TEACHER"},"training requires matched FIT")
        if definition.capability_id=="training.lora_sft":
            data_ref=stage["inputs"]["data"].split(".")
            budget_ref=stage["inputs"]["budget"].split(".")
            require(len(data_ref)==3 and len(budget_ref)==3 and data_ref[1]==budget_ref[1], "matched data and budget must share producer")
        pmap=stage.get("parameters",{})
        fields(pmap,dict(definition.params))
        for name,ref in pmap.items():
            require(isinstance(ref,str) and ref.startswith("param.") and ref[6:] in params,"missing parameter reference")
            spec=params[ref[6:]]
            require(spec["type"]==dict(definition.params)[name],"parameter type mismatch")
            if "default" in spec: native_parameter(name,spec["default"])
    pending={k:set(v) for k,v in edges.items()}
    order=[]
    while pending:
        ready=sorted(k for k,v in pending.items() if not v)
        require(bool(ready),"recipe cycle")
        order.extend(ready)
        for k in ready: del pending[k]
        for v in pending.values(): v.difference_update(ready)
    validate_relationships(value)
    return tuple(order)

@dataclass(frozen=True, slots=True)
class RecipeDefinition:
    canonical_json: str
    def __post_init__(self):
        require(isinstance(self.canonical_json,str),"canonical recipe required")
        value=loads(self.canonical_json)
        require(canonical(value).decode()==self.canonical_json,"recipe not canonical")
        validate_graph(value)
    @classmethod
    def from_json(cls,text):
        require(isinstance(text,str) and len(text.encode())<=1024*1024,"recipe import size")
        return cls(canonical(loads(text)).decode())
    @property
    def identity(self):
        return digest(loads(self.canonical_json))
    @property
    def order(self):
        return validate_graph(loads(self.canonical_json))
    def resolve_parameters(self, overrides):
        value=loads(self.canonical_json)
        specs=value["parameters"]
        require(type(overrides) is dict and set(overrides)<=specs.keys(),"unsupported parameter override")
        result={}
        for key,spec in specs.items():
            require(key in overrides or "default" in spec,"missing required parameter")
            v=overrides[key] if key in overrides else spec["default"]
            check_value(v,spec)
            result[key]=v
        for stage in value["stages"]:
            for name,ref in stage.get("parameters",{}).items(): native_parameter(name,result[ref[6:]])
        validate_relationships(value, resolved=result)
        return result
    def clone(self, revision, overrides):
        value=loads(self.canonical_json)
        require(revision!=value["revision"],"clone requires new revision")
        require(type(overrides) is dict and set(overrides)<=value["parameters"].keys(),"unsupported override")
        for key,v in overrides.items():
            check_value(v,value["parameters"][key])
            value["parameters"][key]["default"]=v
        value["revision"]=revision
        return RecipeDefinition.from_json(canonical(value).decode())

    def build_plan(self, project_id, namespace, inputs, adapters, overrides):
        """Build a typed immutable plan; W01 separately checks actual route and authority."""
        value=loads(self.canonical_json)
        fields(inputs,value["inputs"])
        required_caps={stage["capability"] for stage in value["stages"]}
        fields(adapters,required_caps)
        classes={"ModelRef":ModelRef,"ProviderModelRef":ProviderModelRef,"DatasetManifest":DatasetManifest,
                 "EvaluationProtocol":EvaluationProtocol,"SelectionReceipt":SelectionReceipt,
                 "TypedDatasetRef":TypedDatasetRef,"DataFactoryConfig":DataFactoryConfig}
        identities={}
        for key,raw in value["inputs"].items():
            expected=parse_port(raw)
            actual=inputs[key]
            require(type(actual) is classes[expected.types[0]],"wrong input record type")
            require(expected.role is None or actual.role==expected.role,"wrong input role")
            require(expected.view is None or actual.view==expected.view,"wrong input view")
            require(getattr(actual,"namespace",namespace)==namespace,"cross-namespace plan input")
            if isinstance(actual,(TypedDatasetRef,DataFactoryConfig)):
                require(actual.project==project_id,"cross-project factory plan")
            if isinstance(actual, EvaluationProtocol):
                require(actual.role=="DEV_SELECTION","research recipe requires DEV protocol")
            identities[key]=record_identity(actual)
        parameters = self.resolve_parameters(overrides)
        validate_relationships(value, resolved=parameters, records=inputs)
        return RunSpec.create(project_id,namespace,self.identity,identities,adapters,parameters)
