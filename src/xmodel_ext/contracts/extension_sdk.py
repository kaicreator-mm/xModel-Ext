"""Python extension metadata; trusted service owns handlers and admission.

Extensions reuse registered CapabilityDefinition and AdapterSupport. No dynamic
imports from user data, no second graph engine, no generic execution grants.
"""
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import require,digest
from .method_pool import METHODS,MethodDefinition
from .recipe import CAPABILITIES,CapabilityDefinition,AdapterSupport
from .experience import LIBRARY,Experience,resolve_experience

# Extension method/capability -> historical evidence method(s). Catalog methods
# default to their own method_id; native_depth_recovery explicitly reuses the
# bounded native prune_recovery evidence.
METHOD_EVIDENCE_METHODS=MappingProxyType({
    "native_depth_recovery":("prune_recovery",),
})
CAPABILITY_EVIDENCE_METHODS=MappingProxyType({
    "pruning.depth_recovery":("prune_recovery",),
})
# Path validation proves the bounded recovery path (its verified result is
# ROLLBACK_TO_BASELINE), never candidate/model quality. All other VERIFIED
# bindings require local SCOPED_SUCCESS evidence.
PATH_PROOF_OUTCOMES=MappingProxyType({
    ("native_depth_recovery","pruning.depth_recovery","prune_recovery"):frozenset({"NEGATIVE"}),
})

def evidence_methods_for_method(method_id):
    if method_id in METHOD_EVIDENCE_METHODS:return METHOD_EVIDENCE_METHODS[method_id]
    return (method_id,) if method_id in METHODS else ()

def evidence_methods_for_capability(capability_id):
    if capability_id in CAPABILITY_EVIDENCE_METHODS:return CAPABILITY_EVIDENCE_METHODS[capability_id]
    return tuple(m.method_id for m in METHODS.values() if capability_id in m.existing_capabilities)

def check_evidence_support(record,method_id,capability_id):
    """Validate local extension support binding; return (evidence_method, evidence_use)."""
    require(isinstance(record,Experience) and LIBRARY.get(record.identity)==record,"library experience required")
    require(isinstance(method_id,str) and (method_id in METHODS or method_id in METHOD_EVIDENCE_METHODS),"unmapped extension method")
    require(capability_id in CAPABILITIES,"unknown extension capability")
    require(record.locally_bindable and not record.external,"external experience cannot prove local extension support")
    allowed_methods=set(evidence_methods_for_method(method_id))
    allowed_caps=set(evidence_methods_for_capability(capability_id))
    matched=[m for m in record.methods if m in allowed_methods and m in allowed_caps]
    require(bool(matched),"method/capability does not correspond to evidence methods")
    for m in matched:
        if record.outcome=="SCOPED_SUCCESS":return m,"SCOPED_SUCCESS"
        if record.outcome in PATH_PROOF_OUTCOMES.get((method_id,capability_id,m),frozenset()):
            return m,"PATH_VALIDATION"
    require(False,"negative or blocked outcome cannot prove local extension support")

def can_bind_evidence(record,method_id,capability_id):
    try:check_evidence_support(record,method_id,capability_id)
    except ValueError:return False
    return True

@dataclass(frozen=True,slots=True)
class ExtensionDefinition:
    method:MethodDefinition
    capability:CapabilityDefinition
    support:AdapterSupport
    experience_id:str|None=None
    def __post_init__(self):
        require(isinstance(self.method,MethodDefinition) and isinstance(self.capability,CapabilityDefinition)
                and isinstance(self.support,AdapterSupport),"typed extension required")
        cid=self.capability.capability_id
        require(CAPABILITIES.get(cid)==self.capability and cid in self.method.existing_capabilities
                and self.support.capability_id==cid,"extension capability mismatch")
        require(self.method.owner==self.capability.owner,"extension owner mismatch")
        if self.support.has_evidence:
            require(isinstance(self.experience_id,str) and bool(self.experience_id),"historical evidence required")
            e=resolve_experience(self.experience_id)
            object.__setattr__(self,"experience_id",e.identity)
            require(self.support.evidence_digest==e.source_sha256,"evidence mismatch")
            check_evidence_support(e,self.method.method_id,cid)
        else:require(self.experience_id is None,"unverified extension cannot bind evidence")
    def public(self):
        body={"method":self.method.public(),"capability":asdict(self.capability),
              "support":asdict(self.support),"experience_id":self.experience_id,
              "scope":"EXTENSION_METADATA_ONLY","runnable":False,"training_authorized":False,
              "quality_proven":False,"selected_model_qualified":False}
        if self.experience_id is not None:
            e=LIBRARY[self.experience_id]
            em,use=check_evidence_support(e,self.method.method_id,self.capability.capability_id)
            body.update({"evidence_method":em,"evidence_use":use,"evidence_outcome":e.outcome,
                         "evidence_origin":e.origin,"canonical_witness_id":e.canonical_witness_id,
                         "path_verified":True})
        else:
            body.update({"evidence_method":None,"evidence_use":None,"evidence_outcome":None,
                         "evidence_origin":None,"canonical_witness_id":None,"path_verified":False})
        return {**body,"extension_digest":digest(body)}

def build_extensions(definitions):
    by_method={};seen=set()
    for x in definitions:
        require(isinstance(x,ExtensionDefinition) and x.method.method_id not in by_method
                and x.capability.capability_id not in seen,"duplicate or invalid extension")
        by_method[x.method.method_id]=x;seen.add(x.capability.capability_id)
    return MappingProxyType(by_method)

def recovery_extension():
    cap=CAPABILITIES["pruning.depth_recovery"]
    method=MethodDefinition("native_depth_recovery","ST03.4","P0","none","supervision",
                            "native Qwen3 depth prune / TRL SFT", (cap.capability_id,))
    exp=next(e for e in LIBRARY.values() if e.locally_bindable and "prune_recovery" in e.methods
             and e.outcome=="NEGATIVE")
    return ExtensionDefinition(method,cap,AdapterSupport(cap.capability_id,
              "native-qwen3-depth-recovery-cpu-v1",exp.source_sha256,"VERIFIED"),exp.identity)

def extension_catalog():
    rows=[e.public() for e in build_extensions([recovery_extension()]).values()]
    body={"scope":"METHOD_ADAPTER_SDK","extensions":rows,"runnable":False,
          "execution_contract":"RecipeDefinition","training_authorized":False}
    return {**body,"catalog_digest":digest(body)}
