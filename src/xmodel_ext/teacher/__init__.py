"""Provider-independent teacher task boundary; execution/admission is service-owned.

No implicit network, retries, secret acquisition or durable cache in this layer.
DF08.2 owns the durable executor, DF08.3 owns prompts and method schemas.
"""
from dataclasses import dataclass
from typing import Protocol
from ..contracts import ModelRef,ProviderModelRef,canonical,digest,loads,record_identity,require
from ..contracts.identity import namespace,nonempty,sha256
from ..data.generation import GenerationRequest

CAPABILITIES=frozenset({"text_generation","structured_generation","token_logits","hidden_states"})
STATUSES=frozenset({"COMPLETE","LENGTH","FAILED","CANCELLED","BLOCKED","UNKNOWN"})
class TeacherProvider(Protocol):
    identity:ModelRef|ProviderModelRef
    route_digest:str
    def effective_request_digest(self,request:GenerationRequest)->str: ...
    def generate(self,request:GenerationRequest)->dict: ...

@dataclass(frozen=True,slots=True)
class TeacherSpec:
    identity:ModelRef|ProviderModelRef
    route_digest:str
    adapter_version:str
    capabilities:tuple[str,...]
    def __post_init__(self):
        require(isinstance(self.identity,(ModelRef,ProviderModelRef)) and self.identity.role=="teacher","teacher identity required")
        sha256(self.route_digest);nonempty(self.adapter_version)
        require(type(self.capabilities) is tuple and self.capabilities==tuple(sorted(set(self.capabilities)))
                and set(self.capabilities)<=CAPABILITIES,"invalid capability declaration")
    def supports(self,capability):
        require(capability in self.capabilities,"unsupported teacher capability")
    @property
    def subject(self):return digest({"model":record_identity(self.identity),"route":self.route_digest,
                                    "adapter":self.adapter_version,"capabilities":self.capabilities})

@dataclass(frozen=True,slots=True)
class TeacherTaskRequest:
    project:str
    namespace:str
    source_view_digest:str
    source_role:str
    task:str
    task_version:str
    prompt_version:str
    output_schema_digest:str
    capability:str
    teacher:TeacherSpec
    generation:GenerationRequest
    def __post_init__(self):
        for s in (self.project,self.task,self.task_version,self.prompt_version):nonempty(s)
        namespace(self.namespace);sha256(self.source_view_digest);sha256(self.output_schema_digest)
        require(self.source_role=="FIT","teacher tasks consume FIT inputs only")
        require(isinstance(self.teacher,TeacherSpec) and isinstance(self.generation,GenerationRequest),"typed teacher request")
        self.teacher.supports(self.capability)
        require(self.capability in {"text_generation","structured_generation"},"native optional capability requires separate interface")
        require(self.generation.model==self.teacher.identity and self.generation.route_digest==self.teacher.route_digest,"teacher request route mismatch")
    @property
    def identity(self):
        return digest({"project":self.project,"namespace":self.namespace,"source_view":self.source_view_digest,
                       "source_role":self.source_role,"task":self.task,"task_version":self.task_version,
                       "prompt_version":self.prompt_version,"schema":self.output_schema_digest,
                       "capability":self.capability,"teacher":self.teacher.subject,"generation":self.generation.identity})

@dataclass(frozen=True,slots=True)
class TeacherTaskResult:
    request_id:str
    attempt_id:str
    teacher_subject:str
    status:str
    provider_evidence_json:str
    output_json:str|None
    def __post_init__(self):
        for v in (self.request_id,self.attempt_id,self.teacher_subject):sha256(v)
        require(self.status in STATUSES,"invalid result status")
        evidence=loads(self.provider_evidence_json)
        require(type(evidence) is dict and canonical(evidence).decode()==self.provider_evidence_json,"noncanonical provider evidence")
        require((self.status=="COMPLETE")== (self.output_json is not None),"invalid output state")
        if self.output_json is not None:require(canonical(loads(self.output_json)).decode()==self.output_json,"noncanonical output")
    @property
    def identity(self):
        return digest({"request":self.request_id,"attempt":self.attempt_id,"teacher":self.teacher_subject,
                       "status":self.status,"provider":loads(self.provider_evidence_json),
                       "output":None if self.output_json is None else loads(self.output_json)})
    @property
    def output(self):return None if self.output_json is None else loads(self.output_json)

def validate_binding(spec,provider):
    require(isinstance(spec,TeacherSpec) and getattr(provider,"identity",None)==spec.identity and
            getattr(provider,"route_digest",None)==spec.route_digest and callable(getattr(provider,"generate",None))
            and callable(getattr(provider,"effective_request_digest",None)),"provider binding mismatch")
    return provider

@dataclass(frozen=True,slots=True)
class InvocationReceipt:
    """Internal service-owned invocation receipt; never deserialize client input.

    Attests the actual adapter invocation, not a provider-signed network receipt.
    DF08.2 owns durable attempt reservation and replay fencing.
    """
    request_id:str
    attempt_id:str
    teacher_subject:str
    effective_request_digest:str
    raw_json:str
    def __post_init__(self):
        for x in (self.request_id,self.attempt_id,self.teacher_subject,self.effective_request_digest):sha256(x)
        raw=loads(self.raw_json)
        require(type(raw) is dict and canonical(raw).decode()==self.raw_json,"noncanonical invocation")
        require(raw.get("request_digest")==self.effective_request_digest,"effective request mismatch")

def invoke_provider(request,attempt_id,provider):
    """Call a trusted bound adapter after service-owned admission/reservation."""
    require(isinstance(request,TeacherTaskRequest),"typed task required");sha256(attempt_id)
    validate_binding(request.teacher,provider)
    expected=provider.effective_request_digest(request.generation);sha256(expected)
    raw=provider.generate(request.generation)
    require(type(raw) is dict and raw.get("request_digest")==expected,"effective request mismatch")
    return InvocationReceipt(request.identity,attempt_id,request.teacher.subject,expected,canonical(raw).decode())

def normalize_result(request,attempt_id,invocation,*,validate_output):
    """Normalize one observed response; never grant access or dispatch a request.

    Caller supplies trusted task-schema validator (DF08.3). Uncertain transport
    is UNKNOWN, even when the old adapter returns FAILED. Hosted response
    identity must match configured provider and model; alias-only is unverified.
    """
    sha256(attempt_id)
    require(isinstance(request,TeacherTaskRequest) and isinstance(invocation,InvocationReceipt)
            and invocation.request_id==request.identity and invocation.attempt_id==attempt_id
            and invocation.teacher_subject==request.teacher.subject,"invocation binding mismatch")
    raw=loads(invocation.raw_json)
    require(raw.get("request_digest")==invocation.effective_request_digest,"effective request mismatch")
    require(type(raw) is dict and
            raw.get("id")==request.generation.row_id and raw.get("status") in STATUSES
            and isinstance(raw.get("text"),str),"invalid provider receipt")
    status=raw["status"];model=request.teacher.identity
    err=raw.get("error")
    if isinstance(model,ProviderModelRef):
        require(raw.get("provider")==model.provider and raw.get("requested_model")==model.model_id and
                raw.get("provider_subject_digest")==record_identity(model) and
                raw.get("route_digest")==request.teacher.route_digest,"provider subject mismatch")
        if err=="TRANSPORT_ERROR" or (isinstance(err,str) and (err.startswith("HTTP_5") or err in {"HTTP_408","HTTP_429"})):
            status="UNKNOWN"
        if status=="COMPLETE":
            require(raw.get("returned_model")==model.model_id and isinstance(raw.get("response_id"),str) and raw["response_id"].strip(),"provider identity drift")
            fp=raw.get("system_fingerprint")
            require(fp is None or isinstance(fp,str) and fp.strip(),"invalid fingerprint")
            require(model.expected_fingerprint is None or fp==model.expected_fingerprint,"provider fingerprint drift")
            require(raw.get("version_evidence")==("FINGERPRINT_OBSERVED" if fp else "ALIAS_ONLY_VERSION_UNVERIFIED"),"version evidence mismatch")
    usage=raw.get("usage")
    if usage is not None:require(type(usage) is dict and all(type(v) is int and v>=0 for v in usage.values()),"invalid usage")
    tokens=raw.get("generated_tokens")
    require(tokens is None or type(tokens) is int and tokens>=0,"invalid token count")
    if status=="COMPLETE" and tokens is not None and tokens>request.generation.max_new_tokens:status="FAILED"
    output=None
    if status=="COMPLETE":
        try:
            require(bool(raw["text"].strip()),"empty completion")
            output=canonical(validate_output(raw["text"])).decode()
            require(loads(output) is not None,"empty task output")
        except (ValueError,TypeError,KeyError):status="FAILED";output=None
    # Store evidence only from supported receipt fields, not arbitrary response
    # fields or exceptions; content is retained only through validated task output.
    keys=("provider","requested_model","returned_model","documented_deployment","provider_subject_digest",
          "route_digest","request_digest","response_id","system_fingerprint","version_evidence","usage",
          "finish_reason","response_digest","generated_tokens","error")
    evidence={k:raw[k] for k in keys if k in raw}
    evidence["invocation_digest"]=digest({"request":invocation.request_id,"attempt":invocation.attempt_id,"teacher":invocation.teacher_subject,"effective_request":invocation.effective_request_digest,"raw":digest(raw)})
    evidence["observed_status"]=raw["status"]
    evidence["content_digest"]=digest(raw["text"])
    return TeacherTaskResult(request.identity,attempt_id,request.teacher.subject,status,
                             canonical(evidence).decode(),output)
