"""Immutable, queryable R4.3 engineering experience. Not execution admission."""
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import digest,require,loads
from .identity import sha256
from .method_pool import METHODS
from .experience_seed import SEED_JSON

OUTCOMES=frozenset({"SCOPED_SUCCESS","NEGATIVE","BLOCKED"})

@dataclass(frozen=True,slots=True)
class Experience:
    methods:tuple[str,...]
    outcome:str
    condition:str
    lesson:str
    source_commit:str
    source_path:str
    source_sha256:str
    artifact_digests:tuple[str,...]
    witness_id:str
    def __post_init__(self):
        require(type(self.methods) is tuple and bool(self.methods) and len(set(self.methods))==len(self.methods)
                and all(x in METHODS for x in self.methods),"invalid experience methods")
        require(self.outcome in OUTCOMES,"invalid outcome")
        require(all(isinstance(x,str) and x.strip() for x in (self.condition,self.lesson,self.witness_id)),"missing experience context")
        require(len(self.source_commit)==40 and all(c in "0123456789abcdef" for c in self.source_commit),"invalid source commit")
        require(self.source_path.startswith("docs/evidence/v010/specialization/") and self.source_path.endswith(".md")
                and ".." not in self.source_path.split("/"),"invalid evidence path")
        sha256(self.source_sha256)
        require(type(self.artifact_digests) is tuple and len(set(self.artifact_digests))==len(self.artifact_digests),"invalid asset identities")
        for x in self.artifact_digests:sha256(x)
    @property
    def identity(self):return digest(asdict(self))
    def public(self):
        return {**asdict(self),"experience_id":self.identity,"scope":"HISTORICAL_ENGINEERING_EVIDENCE",
                "assets_available":None,"runnable":False,"selected_model_qualified":False}

def build_library(records):
    result={}
    for record in records:
        require(isinstance(record,Experience) and record.identity not in result,"invalid or duplicate experience")
        result[record.identity]=record
    return MappingProxyType(result)

def _seed():
    records=[]
    for r in loads(SEED_JSON):
        r["methods"]=tuple(r["methods"]);r["artifact_digests"]=tuple(r["artifact_digests"])
        records.append(Experience(**r))
    return build_library(records)

LIBRARY=_seed()

def query_experiences(*,method=None,outcome=None):
    require(method is None or method in METHODS,"unknown experience method")
    require(outcome is None or outcome in OUTCOMES,"unknown experience outcome")
    rows=[r.public() for r in LIBRARY.values() if (method is None or method in r.methods)
          and (outcome is None or outcome==r.outcome)]
    body={"scope":"EXPERIENCE_LIBRARY","records":rows,"count":len(rows),
          "method":method,"outcome":outcome,"runnable":False,"training_authorized":False}
    return {**body,"library_digest":digest(body)}

def experiences_for_proposal(proposal):
    # Keep the original proposal unchanged for strict demand recomputation.
    aliases={"structured_prune":("layer_prune","expert_prune","prune_recovery"),
             "ptq":("int8_ptq","mixed_precision"),"response_kd":("response_kd","explanation_kd"),
             "lora_sft":("lora_sft","qlora"),"evaluate":()}
    require(type(proposal) is dict and proposal.get("runnable") is False,"advisory proposal required")
    methods={m for s in proposal["steps"] for m in aliases.get(s["method"],())}
    rows=[r.public() for r in LIBRARY.values() if methods.intersection(r.methods)]
    body={"scope":"ADVISORY_EXPERIENCE","proposal_id":proposal["proposal_id"],"records":rows,
          "runnable":False,"training_authorized":False}
    return {**body,"experience_digest":digest(body)}
