"""Local immutable FIT candidate versions and R6 03A dataset revisions/imports; no qualification or role relabeling."""
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import contextmanager
import hashlib,sqlite3,tempfile
from ..contracts import canonical,digest,loads,require,DIRECTIONS
from .intake import FIELDS,MAX_BYTES,MAX_ROWS,publish_rows,candidate_asset
from .quality import parse_fit
from .generation.factory import input_digest
from .typed_registry import (
    TypedRegistryMixin,DatasetImportMixin,
    DatasetImportError,DatasetImportConflict,DatasetImportPreview,
    DatasetRevision,FileRef,
    DATASET_IMPORT_VERSION,DATASET_PREVIEW_SCHEMA,DATASET_REVISION_SCHEMA,
)

VERSION="fit-dataset-registry-v1"

def _text(x,n):
    require(isinstance(x,str) and 0<len(x.strip())<=n,"invalid registry text")
    return x.strip()

def _payload(rows):
    require(0<len(rows)<=MAX_ROWS,"invalid dataset row count")
    raw=b"".join(canonical(r)+b"\n" for r in rows)
    require(len(raw)<=MAX_BYTES,"dataset byte limit")
    return raw

def _validate(rows,schema):
    require(schema in FIELDS,"unknown schema")
    ids=set()
    for r in rows:
        require(type(r) is dict and r.get("role")=="FIT","FIT-only registry")
        rid=_text(r.get("id"),256);_text(r.get("group"),256);_text(r.get("origin"),256)
        require(rid==r["id"] and rid not in ids,"duplicate or noncanonical row ID");ids.add(rid)
        direction=r.get("direction")
        require(direction in DIRECTIONS if schema=="translation" and isinstance(direction,str) else direction is None and schema=="instruction","invalid direction")
        for k in FIELDS[schema]:
            v=r.get(k);require(isinstance(v,str) and len(v)<=4096 and (k=="input" or bool(v.strip())),"invalid "+k)
        for k in ("factory_stratum","generation_plan","provider_receipt_digest","source_sha256"):
            require(k not in r or isinstance(r[k],str) and len(r[k])<=256,"invalid provenance field "+k)
    return rows

def _summary(rows):
    counts=Counter(r["origin"] for r in rows);groups={r["group"] for r in rows}
    strata=Counter((r.get("factory_stratum",""),r.get("direction")) for r in rows)
    sources={k:sorted({r[k] for r in rows if k in r}) for k in ("source_sha256","generation_plan","provider_receipt_digest")}
    return {"rows":len(rows),"groups":len(groups),"role_counts":{"FIT":len(rows)},"origins":dict(sorted(counts.items())),
            "strata":[{"stratum":k[0],"direction":k[1],"rows":v} for k,v in sorted(strata.items(),key=lambda x:(x[0][0],str(x[0][1])))],
            "row_provenance_status":"ROW_DECLARED_NOT_AUTHENTICATED",
            "row_provenance":{k:{"count":len(v),"digest":digest(v),"sample":v[:10]} for k,v in sources.items()}}

class DatasetRegistry(TypedRegistryMixin,DatasetImportMixin):
    def __init__(self,db_path,root,*,approved_roots=None,cache_roots=None,remote_cache_roots=None,provider=None,
                github_provider=None,max_acquire_bytes=None):
        self.db_path=Path(db_path);self.root=Path(root)
        self.approved_roots=tuple(Path(p).expanduser().resolve() for p in (approved_roots or ()))
        self.cache_roots=tuple(Path(p).expanduser().resolve() for p in (cache_roots or ()))
        self.remote_cache_roots=tuple(Path(p).expanduser().resolve() for p in (remote_cache_roots or ()))
        self.provider=provider
        self.github_provider=github_provider
        # Server-owned byte budget shown on previews; the acquisition itself re-checks it.
        from .acquisition import DEFAULT_MAX_ACQUIRE_BYTES
        self.max_acquire_bytes=(max_acquire_bytes if type(max_acquire_bytes) is int and max_acquire_bytes>0
                                else DEFAULT_MAX_ACQUIRE_BYTES)
        self.root.mkdir(parents=True,exist_ok=True)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,project TEXT NOT NULL,manifest TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS dataset_versions_project ON versions(project)")
            self._init_typed(db)
            self._init_dataset_import(db)
    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.db_path,timeout=10);db.row_factory=sqlite3.Row
        try:yield db;db.commit()
        except BaseException:db.rollback();raise
        finally:db.close()
    def _manifest(self,db,project,vid):
        row=db.execute("SELECT manifest FROM versions WHERE project=? AND id=?",(project,vid)).fetchone()
        if row is None:
            if db.execute("SELECT 1 FROM typed_versions WHERE project=? AND id=?",(project,vid)).fetchone():
                raise ValueError("v2 asset requires explicit typed consumer projection")
            raise KeyError("dataset version not found")
        m=loads(row["manifest"]);require(digest(m)==vid and m["project"]==project,"dataset manifest drift")
        return m
    def _asset(self,project,m):
        p=candidate_asset(self.root/project/(m["content_sha256"]+".jsonl"))
        raw=p.read_bytes();require(hashlib.sha256(raw).hexdigest()==m["content_sha256"],"dataset content drift")
        rows=_validate(parse_fit(raw),m["schema"])
        require(_summary(rows)==m["summary"],"dataset summary drift")
        return p,rows,raw
    def _public(self,vid,m):
        return {"version_id":vid,**m,"scope":"FIT_DATASET_VERSION","data_admission":"UNKNOWN","training_authorized":False}
    def register(self,project,rows,*,name,schema,tags=None,parents=None,source):
        rows=_validate(rows,schema);raw=_payload(rows);name=_text(name,120)
        tags=[] if tags is None else tags;parents=[] if parents is None else parents
        require(type(tags) is list and len(tags)<=20 and all(isinstance(t,str) for t in tags),"invalid tags")
        tags=sorted(set(_text(t,64) for t in tags))
        require(type(parents) is list and len(parents)<=2 and all(isinstance(p,str) for p in parents) and len(set(parents))==len(parents),"invalid parents")
        require(type(source) is dict and source.get("kind") in {"LOCAL_FILE","GENERATION_PLAN","MERGE"},"invalid source")
        m={"version":VERSION,"project":project,"name":name,"schema":schema,"role":"FIT","tags":tags,"parents":parents,
           "source":source,"content_sha256":hashlib.sha256(raw).hexdigest(),"summary":_summary(rows)}
        vid=digest(m)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for p in parents:
                pm=self._manifest(db,project,p);require(pm["schema"]==schema and pm["name"]==name,"parent dataset name/schema mismatch");self._asset(project,pm)
            self._legacy_partition(db,project,rows,schema)
            dest,sha=publish_rows(rows,self.root/project);require(sha==m["content_sha256"],"publication drift")
            db.execute("INSERT OR IGNORE INTO versions VALUES(?,?,?)",(vid,project,canonical(m).decode()))
            require(self._manifest(db,project,vid)==m,"version identity collision")
        return {**self._public(vid,m),"candidate_path":str(dest)}
    def register_file(self,project,path,**opts):
        p=Path(path);require(p.is_file() and p.suffix.lower()==".jsonl" and p.stat().st_size<=MAX_BYTES,"select bounded FIT JSONL")
        raw=p.read_bytes()
        return self.register(project,parse_fit(raw),source={"kind":"LOCAL_FILE","source_sha256":hashlib.sha256(raw).hexdigest()},**opts)
    def list(self,project,limit=100):
        require(type(limit) is int and 1<=limit<=100,"invalid version limit")
        with self._db() as db:
            ids=[r["id"] for r in db.execute("SELECT id FROM versions WHERE project=? ORDER BY rowid DESC LIMIT ?",(project,limit))]
            return {"scope":"FIT_DATASET_REGISTRY","versions":[self._public(i,self._manifest(db,project,i)) for i in ids],"training_authorized":False,"data_admission":"UNKNOWN"}
    def get(self,project,vid,limit=10):
        require(type(limit) is int and 0<=limit<=100,"invalid preview limit")
        with self._db() as db:m=self._manifest(db,project,vid)
        p,rows,_=self._asset(project,m)
        return {**self._public(vid,m),"candidate_path":str(p),"preview":rows[:limit]}
    def diff(self,project,left,right):
        with self._db() as db:a=self._manifest(db,project,left);b=self._manifest(db,project,right)
        require(a["schema"]==b["schema"],"schema mismatch")
        _,ra,_=self._asset(project,a);_,rb,_=self._asset(project,b)
        x={r["id"]:digest(r) for r in ra};y={r["id"]:digest(r) for r in rb}
        added=sorted(y.keys()-x.keys());removed=sorted(x.keys()-y.keys());changed=sorted(k for k in x.keys()&y.keys() if x[k]!=y[k])
        return {"scope":"FIT_DATASET_DIFF","left":left,"right":right,"counts":{"added":len(added),"removed":len(removed),"changed":len(changed),"unchanged":len(x.keys()&y.keys())-len(changed)},
                "added":added[:100],"removed":removed[:100],"changed":changed[:100],"truncated":max(len(added),len(removed),len(changed))>100,"data_admission":"UNKNOWN","training_authorized":False}
    def merge(self,project,left,right,*,tags=None):
        require(left!=right,"choose distinct versions")
        with self._db() as db:a=self._manifest(db,project,left);b=self._manifest(db,project,right)
        require(a["name"]==b["name"] and a["schema"]==b["schema"],"merge requires same dataset and schema")
        _,ra,_=self._asset(project,a);_,rb,_=self._asset(project,b)
        ids={};inputs={};rows=[];schema=a["schema"]
        for r in ra+rb:
            rid=r["id"]
            if rid in ids:
                require(ids[rid]==r,"row ID conflict; repair explicitly before merging");continue
            k=input_digest(schema,r.get("direction"),r)
            if k in inputs:
                other=inputs[k]
                require(all(other.get(t)==r.get(t) for t in (*FIELDS[schema],"direction")),"input conflict; repair explicitly before merging")
                # Identical supervision with distinct identities remains visible for
                # DF04 screening, preserving both provenance and group identities.
            ids[rid]=r;inputs[k]=r;rows.append(r)
        return self.register(project,rows,name=a["name"],schema=schema,tags=tags,parents=[left,right],source={"kind":"MERGE","parents":[left,right]})
    def export(self,project,vid,view="full"):
        with self._db() as db:m=self._manifest(db,project,vid)
        _,rows,raw=self._asset(project,m)
        require(view in {"full","training","calibration"},"invalid export view")
        if view!="full":
            fields=FIELDS[m["schema"]]
            selected=fields if view=="training" else fields[:-1]
            out=[];seen=set()
            for r in rows:
                x={k:r[k] for k in selected};x.update(id=r["id"],group=r["group"],role="FIT")
                if m["schema"]=="translation":x["direction"]=r["direction"]
                if view=="calibration":
                    k=input_digest(m["schema"],r.get("direction"),r)
                    if k in seen:continue
                    seen.add(k)
                out.append(x)
            raw=_payload(out);count=len(out)
        else:count=len(rows)
        return {"scope":"FIT_DATASET_EXPORT","version_id":vid,"view":view,"schema":m["schema"],"rows":count,"sha256":hashlib.sha256(raw).hexdigest(),"jsonl":raw.decode(),"data_admission":"UNKNOWN","training_authorized":False}


class DatasetImportRegistry(DatasetRegistry):
    """R6 03A registry facade sharing DatasetRegistry storage and tables.

    Mirrors ModelImportRegistry(root, ...) layout: SQLite at root/dataset-imports.sqlite3,
    raw/row-index blobs under root/blobs (content-addressed), staging and receipts under
    root/staging and root/revisions.
    """
    def __init__(self,root,*,db_path=None,approved_roots=(),cache_roots=(),remote_cache_roots=(),provider=None):
        root_p=Path(root).expanduser().resolve();root_p.mkdir(parents=True,exist_ok=True)
        db=Path(db_path).expanduser().resolve() if db_path is not None else root_p/"dataset-imports.sqlite3"
        super().__init__(db,root_p,approved_roots=approved_roots,cache_roots=cache_roots,
                         remote_cache_roots=remote_cache_roots,provider=provider)


_DEFAULT_DATASET_IMPORT_ROOT=None

def _default_dataset_import_root():
    global _DEFAULT_DATASET_IMPORT_ROOT
    if _DEFAULT_DATASET_IMPORT_ROOT is None:
        _DEFAULT_DATASET_IMPORT_ROOT=tempfile.mkdtemp(prefix="xmodel-ext-dataset-import-")
    return _DEFAULT_DATASET_IMPORT_ROOT

def _coerce_dataset_registry(registry=None,registry_root=None,*,db_path=None,approved_roots=None,
                             cache_roots=None,remote_cache_roots=None,provider=None):
    if registry is not None:
        require(isinstance(registry,DatasetRegistry),"DatasetRegistry instance required")
        return registry
    if db_path is not None:
        asset_root=registry_root or str(Path(db_path).expanduser().resolve().parent/"assets")
        return DatasetRegistry(db_path,asset_root,approved_roots=approved_roots or (),
                               cache_roots=cache_roots or (),remote_cache_roots=remote_cache_roots or (),
                               provider=provider)
    return DatasetImportRegistry(registry_root or _default_dataset_import_root(),
                                 approved_roots=approved_roots or (),cache_roots=cache_roots or (),
                                 remote_cache_roots=remote_cache_roots or (),provider=provider)


def preview_dataset_import(source=None,*,project_id="default",kind="dataset",revision=None,
                           selection=None,license=None,cache_roots=None,remote_cache_roots=None,
                           approved_roots=None,provider=None,path=None,staging_dir=None,
                           description=None,prompt=None,mapping=None,metadata=None,name=None,
                           role="FIT",schema_type=None,dataset_id=None,registry=None,
                           registry_root=None,db_path=None,persist=True):
    """Module-level SourceSpec -> DatasetImportPreview for service imports/preview."""
    reg=_coerce_dataset_registry(registry,registry_root,db_path=db_path,approved_roots=approved_roots,
                                 cache_roots=cache_roots,remote_cache_roots=remote_cache_roots,provider=provider)
    return reg.preview(source,project_id=project_id,kind=kind,revision=revision,selection=selection,
                       license=license,cache_roots=cache_roots,remote_cache_roots=remote_cache_roots,
                       approved_roots=approved_roots,provider=provider,path=path,staging_dir=staging_dir,
                       description=description,prompt=prompt,mapping=mapping,metadata=metadata,name=name,
                       role=role,schema_type=schema_type,dataset_id=dataset_id,persist=persist)


def commit_dataset_import(preview=None,project_id=None,*,preview_digest=None,kind="dataset",
                          selection=None,request_key=None,expected_revision=None,dataset_id=None,id=None,
                          name=None,license=None,provider=None,path=None,staging_dir=None,
                          approved_roots=None,cache_roots=None,remote_cache_roots=None,
                          metadata=None,description=None,prompt=None,mapping=None,registry=None,
                          registry_root=None,db_path=None):
    """Module-level Preview -> DatasetRevision for service imports/commit."""
    reg=_coerce_dataset_registry(registry,registry_root,db_path=db_path,approved_roots=approved_roots,
                                 cache_roots=cache_roots,remote_cache_roots=remote_cache_roots,provider=provider)
    return reg.commit(preview,project_id=project_id,preview_digest=preview_digest,kind=kind,
                      selection=selection,request_key=request_key,expected_revision=expected_revision,
                      dataset_id=dataset_id,id=id,name=name,license=license,provider=provider,path=path,
                      staging_dir=staging_dir,approved_roots=approved_roots,cache_roots=cache_roots,
                      remote_cache_roots=remote_cache_roots,metadata=metadata,description=description,
                      prompt=prompt,mapping=mapping)


def preview_dataset_file(project_id,dataset_id=None,file_id=None,*,revision=None,offset=0,limit=50,id=None,
                         registry=None,registry_root=None,db_path=None):
    """Module-level bounded file preview by file_id+revision+offset+limit (no path argument)."""
    reg=_coerce_dataset_registry(registry,registry_root,db_path=db_path)
    return reg.preview_file(project_id,dataset_id,file_id,revision=revision,offset=offset,limit=limit,id=id)


preview_import=preview_dataset_import
commit_import=commit_dataset_import
DatasetRevisionRegistry=DatasetImportRegistry
