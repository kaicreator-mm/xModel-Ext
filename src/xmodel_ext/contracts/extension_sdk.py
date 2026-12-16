"""Python extension metadata; trusted service owns handlers and admission.

Extensions reuse registered CapabilityDefinition and AdapterSupport. No dynamic
imports from user data, no second graph engine, no generic execution grants.
"""
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import require,digest
from .method_pool import MethodDefinition
from .recipe import CAPABILITIES,CapabilityDefinition,AdapterSupport
from .experience import LIBRARY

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
            require(self.experience_id in LIBRARY,"historical evidence required")
            e=LIBRARY[self.experience_id]
            require(self.support.evidence_digest==e.source_sha256 and e.outcome!="BLOCKED","evidence mismatch")
        else:require(self.experience_id is None,"unverified extension cannot bind evidence")
    def public(self):
        body={"method":self.method.public(),"capability":asdict(self.capability),
              "support":asdict(self.support),"experience_id":self.experience_id,
              "scope":"EXTENSION_METADATA_ONLY","runnable":False,"training_authorized":False}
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
    exp=next(e for e in LIBRARY.values() if "prune_recovery" in e.methods)
    return ExtensionDefinition(method,cap,AdapterSupport(cap.capability_id,
              "native-qwen3-depth-recovery-cpu-v1",exp.source_sha256,"VERIFIED"),exp.identity)

def extension_catalog():
    rows=[e.public() for e in build_extensions([recovery_extension()]).values()]
    body={"scope":"METHOD_ADAPTER_SDK","extensions":rows,"runnable":False,
          "execution_contract":"RecipeDefinition","training_authorized":False}
    return {**body,"catalog_digest":digest(body)}
