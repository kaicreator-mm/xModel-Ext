"""Immutable, queryable R4.3 engineering experience. Not execution admission."""
import re
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import digest,require,loads
from .identity import sha256
from .method_pool import METHODS
from .experience_seed import SEED_JSON,WITNESS_MAP_JSON,HISTORICAL_EXPERIENCE_IDS

OUTCOMES=frozenset({"SCOPED_SUCCESS","NEGATIVE","BLOCKED"})
ORIGINS=frozenset({"LOCAL","EXTERNAL"})
LOCAL="LOCAL"
EXTERNAL="EXTERNAL"
_REPO_BLOB="https://github.com/kaicreator-mm/xModel-Ext/blob/"
_COMMIT_WITNESS=re.compile(r"([^@]+)@([0-9a-f]+):(.+)")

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
    @property
    def meta(self):return CANONICAL_WITNESSES[self.identity]
    @property
    def canonical_witness_id(self):return self.meta["canonical_witness_id"]
    @property
    def canonical_reference(self):return f"{self.canonical_witness_id}#{self.methods[0]}"
    @property
    def witness_commit(self):return self.meta["witness_commit"]
    @property
    def witness_ref(self):return self.meta["witness_ref"]
    @property
    def witness_path(self):return self.meta["witness_path"]
    @property
    def witness_url(self):return self.meta["witness_url"]
    @property
    def origin(self):return self.meta["origin"]
    @property
    def origin_repo(self):return self.meta["origin_repo"]
    @property
    def external(self):return self.origin==EXTERNAL
    @property
    def locally_bindable(self):return self.origin==LOCAL
    @property
    def source_url(self):return f"{_REPO_BLOB}{self.source_commit}/{self.source_path}"
    def public(self):
        return {**asdict(self),"experience_id":self.identity,
                "canonical_witness_id":self.canonical_witness_id,"canonical_reference":self.canonical_reference,
                "witness_commit":self.witness_commit,
                "witness_ref":self.witness_ref,"witness_path":self.witness_path,"witness_url":self.witness_url,
                "origin":self.origin,"origin_repo":self.origin_repo,"locally_bindable":self.locally_bindable,
                "external":self.external,"source_url":self.source_url,"scope":"HISTORICAL_ENGINEERING_EVIDENCE",
                "assets_available":None,"runnable":False,"training_authorized":False,"selected_model_qualified":False}

def build_library(records):
    result={}
    for record in records:
        require(isinstance(record,Experience) and record.identity not in result,"invalid or duplicate experience")
        result[record.identity]=record
    return MappingProxyType(result)

def _is_commit(value):
    return isinstance(value,str) and len(value)==40 and all(c in "0123456789abcdef" for c in value)

def _validate_meta(record,m):
    require(isinstance(m,dict) and m.get("experience_id")==record.identity,"historical experience_id drift")
    require(m.get("witness_id")==record.witness_id,"witness mapping mismatch")
    require(m.get("origin") in ORIGINS,"invalid witness origin")
    require(isinstance(m.get("origin_repo"),str) and "/" in m["origin_repo"],"invalid origin repo")
    require(isinstance(m.get("canonical_witness_id"),str) and bool(m["canonical_witness_id"].strip()),"missing canonical witness")
    for key in ("witness_ref","witness_path","witness_url"):
        require(m.get(key) is None or (isinstance(m[key],str) and bool(m[key].strip())),f"invalid {key}")
    wc=m.get("witness_commit")
    if wc is not None:
        require(_is_commit(wc) and wc in m["canonical_witness_id"],"witness commit not in canonical witness")
        match=_COMMIT_WITNESS.fullmatch(record.witness_id)
        if match:require(wc.startswith(match.group(2)),"witness commit does not complete witness prefix")
    else:
        # Local native job witnesses are bound by job ID plus pinned local evidence;
        # external witnesses without a pinned commit need a traceable permalink.
        require(m["origin"]==LOCAL or (m["witness_url"] or "").startswith("https://"),"external witness lacks traceable reference")

def _init():
    records=[]
    for r in loads(SEED_JSON):
        r["methods"]=tuple(r["methods"]);r["artifact_digests"]=tuple(r["artifact_digests"])
        records.append(Experience(**r))
    lib=build_library(records)
    meta_rows=loads(WITNESS_MAP_JSON)
    require(len(records)==len(meta_rows)==len(HISTORICAL_EXPERIENCE_IDS),"incomplete witness mapping")
    meta={};refs={};seen_crefs=set()
    def add(key,eid):
        if isinstance(key,str) and key:
            refs.setdefault(key,[])
            if eid not in refs[key]:refs[key].append(eid)
    legacy={}
    for record,m,eid in zip(records,meta_rows,HISTORICAL_EXPERIENCE_IDS):
        _validate_meta(record,m)
        require(m["experience_id"]==eid,"historical experience_id list mismatch")
        eid=record.identity
        # Preserve the exact historical experience_id; old IDs alias to it.
        legacy[eid]=eid
        frozen=MappingProxyType(dict(m));meta[eid]=frozen
    for old,new in legacy.items():
        if old in lib:add(old,new)
    for record in lib.values():
        eid=record.identity;m=meta[eid]
        add(eid,record.identity);add(m["experience_id"],eid)
        add(record.witness_id,eid);add(m["canonical_witness_id"],eid)
        cref=f"{m['canonical_witness_id']}#{record.methods[0]}"
        require(cref not in seen_crefs,"duplicate canonical reference")
        seen_crefs.add(cref);add(cref,eid)
        add(m["witness_url"],eid);add(m["witness_ref"],eid)
        add(record.source_path,eid);add(record.source_url,eid)
        wc=m["witness_commit"]
        if wc:
            add(wc,eid)
            if "@" in m["canonical_witness_id"]:
                ns=m["canonical_witness_id"].split("@",1)[0]
                add(f"{ns}@{wc}",eid)
        match=_COMMIT_WITNESS.fullmatch(record.witness_id)
        if match:
            add(f"{match.group(1)}@{match.group(2)}",eid)
    return (lib,MappingProxyType(meta),MappingProxyType(legacy),
            MappingProxyType({k:tuple(v) for k,v in refs.items()}))

LIBRARY,CANONICAL_WITNESSES,LEGACY_ID_MAP,_REF_INDEX=_init()

def resolve_experiences(ref):
    """Resolve an experience_id, legacy ID, witness ID/ref/URL or commit to all matching records."""
    require(isinstance(ref,str) and bool(ref),"invalid experience reference")
    ids=_REF_INDEX.get(ref,())
    require(bool(ids),"unknown experience reference")
    return tuple(LIBRARY[i] for i in ids)

def resolve_experience(ref):
    """Resolve a reference that must identify exactly one historical record."""
    rows=resolve_experiences(ref)
    require(len(rows)==1,"ambiguous experience reference; use resolve_experiences")
    return rows[0]

def resolve_experience_id(ref):
    return resolve_experience(ref).identity

def resolve_witness(witness_id):
    """Return all historical records carrying this witness (historical or canonical form)."""
    return resolve_experiences(witness_id)

def resolve_legacy_experience_id(experience_id):
    require(isinstance(experience_id,str) and experience_id in LEGACY_ID_MAP,"unknown legacy experience_id")
    return LEGACY_ID_MAP[experience_id]

def query_experiences(*,method=None,outcome=None,origin=None):
    require(method is None or method in METHODS,"unknown experience method")
    require(outcome is None or outcome in OUTCOMES,"unknown experience outcome")
    require(origin is None or origin in ORIGINS,"unknown experience origin")
    rows=[r.public() for r in LIBRARY.values() if (method is None or method in r.methods)
          and (outcome is None or outcome==r.outcome) and (origin is None or origin==r.origin)]
    body={"scope":"EXPERIENCE_LIBRARY","records":rows,"count":len(rows),
          "method":method,"outcome":outcome,"origin":origin,"runnable":False,"training_authorized":False}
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
