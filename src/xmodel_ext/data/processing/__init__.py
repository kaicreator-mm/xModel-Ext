"""Typed text data processing on native HF Datasets; candidate data, not admission.

Registry persistence/project partition ledger belong to DF12. All operations
return a new immutable logical asset, with source and parent identities.
"""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from hashlib import sha256 as hash_bytes
import unicodedata
from ...contracts import canonical,digest,loads,require,ROLES,DIRECTIONS
from ...contracts.identity import sha256,namespace,nonempty

FIELDS=MappingProxyType({
    "translation":("direction","source","target"),
    "instruction":("instruction","input","output"),
    "response":("prompt","response"),
    "corpus":("text",),
    "calibration":("source",),
    "evaluation":("prompt","reference"),
    "preference":("prompt","chosen","rejected"),
    "reward":("prompt","expected","verifier"),
})
VIEWS=MappingProxyType({
    "translation":("FIT_SUPERVISION","FIT_PROMPTS_ONLY"),
    "instruction":("FIT_SUPERVISION","FIT_PROMPTS_ONLY"),
    "response":("FIT_SUPERVISION","FIT_PROMPTS_ONLY"),
    "corpus":("FIT_CORPUS_TEXT",),
    "calibration":("FIT_CALIBRATION_SOURCE_ONLY",),
    "preference":("FIT_PREFERENCE",),
    "reward":("FIT_REWARD_TASKS",),
    "evaluation":(),
})
EVAL_VIEWS={"DEV_SELECTION":"DEV_SELECTION_EVAL_ONLY","INDEPENDENT_EVAL":"INDEPENDENT_EVAL_ONLY","RETENTION":"RETENTION_ONLY"}
INPUTS={"translation":("source",),"instruction":("instruction","input"),"response":("prompt",),
        "corpus":("text",),"calibration":("source",),"evaluation":("prompt",),
        "preference":("prompt",),"reward":("prompt",)}
META=("id","group","role","origin")
MAX_ROWS=100000
MAX_TEXT_BYTES=65536

def features(kind):
    from datasets import Features,Value,Sequence
    require(kind in FIELDS,"unknown data kind")
    return Features({**{k:Value("string") for k in (*META,*FIELDS[kind])},
                     "ancestor_families":Sequence(Value("string"))})

def _validate(kind,role,rows):
    require(kind in FIELDS and role in ROLES,"invalid kind/role")
    require(role=="FIT" if kind in {"calibration","preference","reward"} else
            role!="FIT" if kind=="evaluation" else
            role in {"FIT","DEV_SELECTION","RETENTION"} if kind=="corpus" else True,"invalid data role")
    require(0<len(rows)<=MAX_ROWS,"bounded nonempty asset required")
    ids=set()
    for r in rows:
        require(type(r) is dict and set(r)==set((*META,*FIELDS[kind],"ancestor_families")),"row schema mismatch")
        require(r["role"]==role,"role mismatch")
        for k in (*META,*FIELDS[kind]):
            v=r[k]
            require(isinstance(v,str) and len(v.encode("utf-8"))<=MAX_TEXT_BYTES and
                    (k=="input" or bool(v.strip())),"invalid "+k)
        require(kind!="translation" or r["direction"] in DIRECTIONS,"invalid translation direction")
        require(r["id"]==r["id"].strip() and r["id"] not in ids,"duplicate or noncanonical row id")
        ids.add(r["id"])
        if kind=="preference":require(r["chosen"]!=r["rejected"],"identical preference")
        families=r["ancestor_families"]
        require(type(families) is list and families and families==sorted(set(families)),"invalid ancestry")
        for f in families:sha256(f)
    return rows

def _native(kind,rows):
    from datasets import Dataset
    return Dataset.from_list(rows,features=features(kind))

def _norm(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())

def _keys(kind,r):
    # Exact normalized individual input fields plus combined instruction context.
    vals=[_norm(r[k]) for k in INPUTS[kind]]
    return {v for v in vals+[" ".join(vals)] if v}

@dataclass(frozen=True,slots=True)
class TextAsset:
    project:str
    namespace:str
    kind:str
    role:str
    source_digest:str
    parent_ids:tuple[str,...]
    operation_digest:str
    records_json:tuple[str,...]
    def __post_init__(self):
        nonempty(self.project);namespace(self.namespace);sha256(self.source_digest);sha256(self.operation_digest)
        require(type(self.parent_ids) is tuple and len(set(self.parent_ids))==len(self.parent_ids),"invalid parents")
        for p in self.parent_ids:sha256(p)
        require(type(self.records_json) is tuple,"immutable records required")
        rows=self.rows
        _validate(self.kind,self.role,rows)
        require(tuple(canonical(r).decode() for r in rows)==self.records_json,"noncanonical records")
    @property
    def rows(self):return [loads(r) for r in self.records_json]
    @property
    def schema_digest(self):return digest({"version":2,"kind":self.kind,"features":features(self.kind).to_dict()})
    @property
    def logical_digest(self):return digest({"schema":self.schema_digest,"ordered_rows":self.rows})
    @property
    def identity(self):
        return digest({"version":2,"project":self.project,"namespace":self.namespace,"kind":self.kind,
                       "role":self.role,"source":self.source_digest,"parents":self.parent_ids,
                       "operation":self.operation_digest,"logical":self.logical_digest})
    def native(self):return _native(self.kind,self.rows)
    def metadata(self):
        return {"schema_version":2,"asset_id":self.identity,"schema_digest":self.schema_digest,
                "logical_digest":self.logical_digest,"project":self.project,"namespace":self.namespace,
                "kind":self.kind,"role":self.role,"source_digest":self.source_digest,
                "parents":list(self.parent_ids),"operation_digest":self.operation_digest,
                "rows":len(self.records_json),"data_admission":"UNKNOWN","training_authorized":False}

def _asset(project,ns,kind,role,source,parents,operation,rows):
    return TextAsset(project,ns,kind,role,source,tuple(parents),digest(operation),
                     tuple(canonical(r).decode() for r in rows))

def import_rows(project,ns,kind,role,source_digest,rows):
    """Trusted import boundary; callers verify source bytes and authority.
    Root family identities deterministic within declared source. Do not accept
    child ancestry from import or pretend provenance was independently verified.
    """
    sha256(source_digest)
    require(kind in FIELDS and type(rows) is list,"invalid import")
    out=[]
    for r in rows:
        require(type(r) is dict and set(r)==set((*META,*FIELDS[kind])),"root fields required")
        family=digest({"project":project,"namespace":ns,"source":source_digest,"group":r["group"]})
        out.append({**r,"ancestor_families":[family]})
    ds=_native(kind,_validate(kind,role,out))
    return _asset(project,ns,kind,role,source_digest,(),{"method":"root_import_v2"},list(ds))

def check_partitions(assets):
    require(bool(assets) and all(isinstance(a,TextAsset) for a in assets),"typed assets required")
    scope={(a.project,a.namespace) for a in assets};require(len(scope)==1,"cross-project/namespace")
    families={};ids={};texts={}
    for a in assets:
        for r in a.rows:
            for m,keys in ((families,r["ancestor_families"]),(ids,[r["id"]]),(texts,_keys(a.kind,r))):
                for key in keys:require(m.setdefault(key,a.role)==a.role,"cross-role overlap")
    return True

def derive(parent,kind,rows,*,operation,operation_receipt):
    """Derive rows using actual trusted parent records, never child-supplied ancestry.

    Each row must name one or more actual parent IDs. New unseeded generation
    uses a separate import with its own durable generation source in DF08.3.
    """
    require(isinstance(parent,TextAsset) and kind in FIELDS,"typed parent required")
    sha256(operation_receipt);nonempty(operation)
    by_id={r["id"]:r for r in parent.rows};out=[]
    for item in rows:
        require(type(item) is dict and set(item)=={"row","parent_ids"},"derivation input")
        r=item["row"];pids=item["parent_ids"]
        require(type(r) is dict and set(r)==set((*META,*FIELDS[kind])),"child schema")
        require(r["role"]==parent.role and parent.role=="FIT","FIT-only derivation")
        require(type(pids) is list and pids and len(set(pids))==len(pids) and all(p in by_id for p in pids),"unknown parent row")
        families=sorted({f for p in pids for f in by_id[p]["ancestor_families"]}|
                        {digest({"project":parent.project,"namespace":parent.namespace,"source":parent.source_digest,"group":r["group"]})})
        out.append({**r,"ancestor_families":families})
    ds=_native(kind,_validate(kind,parent.role,out))
    return _asset(parent.project,parent.namespace,kind,parent.role,parent.source_digest,(parent.identity,),
                  {"method":operation,"receipt":operation_receipt,"parents":[x["parent_ids"] for x in rows]},list(ds))

def select(asset,indices):
    require(asset.role=="FIT","evaluation denominator immutable")
    require(type(indices) is list and indices and all(type(i) is int and 0<=i<len(asset.records_json) for i in indices)
            and len(set(indices))==len(indices),"invalid indices")
    ds=asset.native().select(indices)
    return _asset(asset.project,asset.namespace,asset.kind,asset.role,asset.source_digest,(asset.identity,),
                  {"method":"select","indices":indices},list(ds))

def filter_rows(asset,predicate,*,rule_digest):
    require(asset.role=="FIT","evaluation denominator immutable");sha256(rule_digest)
    ds=asset.native().filter(predicate,load_from_cache_file=False)
    return _asset(asset.project,asset.namespace,asset.kind,asset.role,asset.source_digest,(asset.identity,),
                  {"method":"filter","rule":rule_digest},list(ds))

def combine(assets,*,seed=None,probabilities=None):
    from datasets import concatenate_datasets,interleave_datasets
    require(bool(assets),"assets required");check_partitions(assets)
    a=assets[0]
    require(a.role=="FIT" and all((x.kind,x.role)==(a.kind,a.role) for x in assets),"FIT same schema required")
    if probabilities is None:ds=concatenate_datasets([x.native() for x in assets])
    else:
        require(type(seed) is int and len(probabilities)==len(assets) and all(isinstance(p,(int,float)) and p>0 for p in probabilities)
                and abs(sum(probabilities)-1)<1e-9,"invalid mixing controls")
        ds=interleave_datasets([x.native() for x in assets],probabilities=probabilities,seed=seed,stopping_strategy="first_exhausted")
    return _asset(a.project,a.namespace,a.kind,a.role,digest([x.source_digest for x in assets]),
                  tuple(x.identity for x in assets),{"method":"mix","seed":seed,"probabilities":probabilities},list(ds))

def family_components(asset):
    """Connected ancestry components as index lists, not role assignment."""
    parent=list(range(len(asset.records_json)));owners={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(asset.rows):
        for key in r["ancestor_families"]:
            j=owners.setdefault(key,i);parent[find(i)]=find(j)
    groups={}
    for i in range(len(parent)):groups.setdefault(find(i),[]).append(i)
    return list(groups.values())

def view(asset,name):
    allowed=VIEWS[asset.kind] if asset.role=="FIT" else (
        ("DEV_CORPUS_TEXT",) if asset.kind=="corpus" and asset.role=="DEV_SELECTION" else
        ("RETENTION_CORPUS_TEXT",) if asset.kind=="corpus" and asset.role=="RETENTION" else
        (EVAL_VIEWS[asset.role],))
    require(name in allowed,"incompatible consumer view")
    # Language direction is task conditioning, not a training label.
    # Keep normalized collision keys independent of prompt projection.
    fields=(("direction","source") if asset.kind=="translation" else INPUTS[asset.kind]) if name in {"FIT_PROMPTS_ONLY","FIT_CALIBRATION_SOURCE_ONLY"} else FIELDS[asset.kind]
    ds=asset.native().select_columns([*META,*fields,"ancestor_families"])
    rows=list(ds)
    return {"asset_id":asset.identity,"kind":asset.kind,"role":asset.role,"view":name,
            "rows":rows,"view_digest":digest({"asset":asset.identity,"view":name,"rows":rows}),
            "data_admission":"UNKNOWN","training_authorized":False}

def write_parquet(asset,path):
    """Caller owns isolated staging path. Never overwrite an existing artifact."""
    path=Path(path);require(not path.exists() and not path.is_symlink() and path.suffix==".parquet","new parquet path required")
    asset.native().to_parquet(path)
    return {**asset.metadata(),"format":"parquet","file_sha256":hash_bytes(path.read_bytes()).hexdigest()}
def read_parquet(asset,path,receipt):
    from datasets import Dataset
    path=Path(path)
    require(receipt=={**asset.metadata(),"format":"parquet","file_sha256":hash_bytes(path.read_bytes()).hexdigest()},"file/manifest drift")
    ds=Dataset.from_parquet(str(path))
    require(ds.features.to_dict()==features(asset.kind).to_dict() and list(ds)==asset.rows,"logical content drift")
    return ds

def split_families(asset,*,fraction,seed):
    """Deterministic FIT partitions for sampling, not assignment of evaluation roles."""
    import random
    require(asset.role=="FIT" and type(seed) is int and type(fraction) in (float,int)
            and 0<fraction<1,"invalid split controls")
    components=family_components(asset)
    require(len(components)>=2,"at least two disjoint families required")
    random.Random(seed).shuffle(components)
    n=max(1,min(len(components)-1,round(len(components)*fraction)))
    return tuple(select(asset,sorted(i for c in side for i in c)) for side in (components[:n],components[n:]))

def _file_hashes(root):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink(),"arrow directory required")
    result={}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(),"symlink in arrow asset")
        if p.is_file():result[p.relative_to(root).as_posix()]=hash_bytes(p.read_bytes()).hexdigest()
    require(bool(result),"empty arrow asset")
    return result

def write_arrow(asset,path):
    path=Path(path);require(not path.exists() and not path.is_symlink(),"new arrow path required")
    asset.native().save_to_disk(str(path))
    return {**asset.metadata(),"format":"arrow","file_hashes":_file_hashes(path)}

def read_arrow(asset,path,receipt):
    from datasets import load_from_disk
    require(receipt=={**asset.metadata(),"format":"arrow","file_hashes":_file_hashes(path)},"file/manifest drift")
    ds=load_from_disk(str(path))
    require(ds.features.to_dict()==features(asset.kind).to_dict() and list(ds)==asset.rows,"logical content drift")
    return ds

def load_local(project,ns,kind,role,path,*,expected_sha256,mapping=None):
    """Load approved local flat text data using native HF builders; no Hub scripts.
    Source permission is owned by service. Optional mapping is output->input
    field name, never executable user code.
    """
    from datasets import load_dataset
    path=Path(path);sha256(expected_sha256)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=64*1024*1024,"bounded local file required")
    require(hash_bytes(path.read_bytes()).hexdigest()==expected_sha256,"source drift")
    builder={".json":"json",".jsonl":"json",".csv":"csv",".parquet":"parquet"}.get(path.suffix.lower())
    require(builder is not None and kind in FIELDS,"unsupported local source")
    fields=(*META,*FIELDS[kind])
    mapping={k:k for k in fields} if mapping is None else mapping
    require(type(mapping) is dict and set(mapping)==set(fields) and
            all(isinstance(v,str) and v for v in mapping.values()),"invalid field mapping")
    ds=load_dataset(builder,data_files=str(path),split="train")
    require(0<len(ds)<=MAX_ROWS and set(mapping.values())<=set(ds.column_names),"unsupported source schema/size")
    require(hash_bytes(path.read_bytes()).hexdigest()==expected_sha256,"source drift")
    rows=[{k:r[v] for k,v in mapping.items()} for r in ds]
    return import_rows(project,ns,kind,role,expected_sha256,rows)


# Scoped T07A directional candidate/processing API. Imported last so all legacy
# symbols above are bound; legacy TextAsset/_validate/DIRECTIONS stay unchanged.
from .directional import (  # noqa: E402
    DIRECTIONAL_ASSET_SCOPE, DirectionalRoleBinding, DirectionalTextAsset,
    bind_directional_roles, check_directional_partitions, combine_directional,
    directional_view, import_directional_rows, read_directional_arrow,
    read_directional_parquet, reopen_directional_arrow, reopen_directional_parquet,
    write_directional_arrow, write_directional_parquet,
)

# R6 03C multilingual view value objects and quality checks (pure; no admission grant).
from .multilingual import (  # noqa: E402
    ADMISSION_SCHEMA, DEFAULT_ROLE_SPLITS, PROTECTED_ROLES, QUALITY_POLICY_VERSION,
    VIEW_KIND, Admission, MultilingualViewResult, ProjectionSpec, ViewRef,
    canonicalize_currency, check_pair_quality, check_translation_quality,
    coerce_projection_spec, family_commitment, has_negation, ml_partition_digest,
    semantic_commitment, text_commitment,
)
