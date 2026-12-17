"""Local immutable FIT candidate versions; no qualification or role relabeling."""
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import contextmanager
import hashlib,sqlite3
from ..contracts import canonical,digest,loads,require,DIRECTIONS
from .intake import FIELDS,MAX_BYTES,MAX_ROWS,publish_rows,candidate_asset
from .quality import parse_fit
from .generation.factory import input_digest
from .typed_registry import TypedRegistryMixin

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

class DatasetRegistry(TypedRegistryMixin):
    def __init__(self,db_path,root):
        self.db_path=Path(db_path);self.root=Path(root)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,project TEXT NOT NULL,manifest TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS dataset_versions_project ON versions(project)")
            self._init_typed(db)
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
