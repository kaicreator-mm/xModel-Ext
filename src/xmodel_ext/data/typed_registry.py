"""DF12 v2 extension of the existing DatasetRegistry, same database/root.

Only trusted internal services supply assets and provenance receipts. Version
publication is candidate storage, not data admission or training permission.
"""
from hashlib import sha256 as hash_bytes
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from ..contracts import canonical,digest,loads,require
from ..contracts.identity import sha256,nonempty
from .processing import TextAsset,FIELDS,META,INPUTS,_keys,import_rows,combine,view,write_parquet
from .quality import _key

VERSION="typed-dataset-registry-v2"
EXPERIENCE_OUTCOMES={"SCOPED_SUCCESS","NEGATIVE","BLOCKED"}
MAX_BYTES=128*1024*1024

def _scope(project):
    nonempty(project)
    require(len(project)<=128 and project not in {".",".."} and
            all(c.isalnum() or c in "_-" for c in project),"invalid project path")

def _public(vid,m):
    return {"version_id":vid,**m,"scope":"TYPED_DATASET_VERSION",
            "data_admission":"UNKNOWN","training_authorized":False}

def _keys_for(asset):
    keys=set()
    for row in asset.rows:
        keys.add(("ROW",digest([asset.namespace,row["id"]])))
        keys.update(("FAMILY",f) for f in row["ancestor_families"])
        keys.update(("TEXT",digest(v)) for v in _keys(asset.kind,row))
    return sorted(keys)

class TypedRegistryMixin:
    def _init_typed(self,db):
        db.executescript("""
        CREATE TABLE IF NOT EXISTS typed_versions(
          id TEXT PRIMARY KEY, project TEXT NOT NULL, asset_id TEXT NOT NULL, manifest TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS typed_versions_project_asset ON typed_versions(project,asset_id);
        CREATE TABLE IF NOT EXISTS typed_partitions(
          project TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL, role TEXT NOT NULL,
          PRIMARY KEY(project,kind,key));
        CREATE TABLE IF NOT EXISTS typed_experiences(
          id TEXT PRIMARY KEY, project TEXT NOT NULL, record TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS typed_experiences_project ON typed_experiences(project);
        """)
    def _typed_manifest(self,db,project,vid):
        sha256(vid);_scope(project)
        row=db.execute("SELECT manifest FROM typed_versions WHERE project=? AND id=?",(project,vid)).fetchone()
        if row is None:raise KeyError("typed version not found")
        m=loads(row["manifest"])
        require(digest(m)==vid and m["version"]==VERSION and m["asset"]["project"]==project,"typed manifest drift")
        return m
    def _typed_path(self,project,file_hash):
        _scope(project);sha256(file_hash)
        root=self.root.resolve();base=root/project/"v2"
        require(not (root/project).is_symlink() and not base.is_symlink() and base.resolve().is_relative_to(root),"invalid registry asset root")
        p=base/(file_hash+".parquet")
        require(not p.is_symlink(),"invalid registry asset path")
        return p
    def _typed_load(self,project,m):
        from datasets import Dataset
        p=self._typed_path(project,m["file_sha256"])
        require(p.is_file() and p.stat().st_size<=MAX_BYTES,"typed content missing or too large")
        require(hash_bytes(p.read_bytes()).hexdigest()==m["file_sha256"],"typed content drift")
        ds=Dataset.from_parquet(str(p))
        a=m["asset"]
        asset=TextAsset(a["project"],a["namespace"],a["kind"],a["role"],a["source_digest"],
                        tuple(a["parents"]),a["operation_digest"],tuple(canonical(r).decode() for r in ds))
        require(asset.metadata()==a and ds.features.to_dict()==asset.native().features.to_dict(),"typed logical/schema drift")
        return asset,p
    def _partition(self,db,project,keys,role):
        for kind,key in keys:
            row=db.execute("SELECT role FROM typed_partitions WHERE project=? AND kind=? AND key=?",(project,kind,key)).fetchone()
            require(row is None or row["role"]==role,"cross-role partition conflict")
        db.executemany("INSERT OR IGNORE INTO typed_partitions VALUES(?,?,?,?)",[(project,k,v,role) for k,v in keys])
    def _legacy_text_keys(self,rows,schema):
        # Same conservative normalization as typed processing, across schemas.
        return sorted({("TEXT",digest(v)) for r in rows for v in _keys(schema,r)})
    def _legacy_partition(self,db,project,rows,schema):
        # New v1 writes remain byte-identical; cannot conflict with existing v2 held-out roles.
        self._partition(db,project,self._legacy_text_keys(rows,schema),"FIT")
    def publish_typed(self,project,asset,*,name,parents=(),provenance=None,tags=()):
        _scope(project);nonempty(name)
        require(len(name)<=120 and isinstance(asset,TextAsset) and asset.project==project,"typed project asset required")
        require(type(parents) in (list,tuple) and len(set(parents))==len(parents) and len(parents)<=100,"invalid parent versions")
        require(type(tags) in (list,tuple) and len(tags)<=20 and all(isinstance(t,str) and 0<len(t.strip())<=64 for t in tags),"invalid tags")
        require(type(provenance) is dict and set(provenance)<={"kind","receipt_digests","legacy_version","operation"} and
                provenance.get("kind") in {"IMPORT","DERIVED","COMPOSE","LEGACY_MIGRATION"},"explicit provenance required")
        receipts=provenance.get("receipt_digests",[])
        require(type(receipts) is list and len(receipts)<=10000 and len(set(receipts))==len(receipts),"invalid provenance receipts")
        for x in receipts:sha256(x)
        require("operation" not in provenance or isinstance(provenance["operation"],str) and 0<len(provenance["operation"])<=120,"invalid operation")
        require(bool(parents)==bool(asset.parent_ids),"parent versions required")
        if parents:require(provenance["kind"] in {"DERIVED","COMPOSE"} and bool(receipts),"derived receipt required")
        elif provenance["kind"]=="LEGACY_MIGRATION":require("legacy_version" in provenance,"legacy version required")
        else:require(provenance["kind"]=="IMPORT","root provenance mismatch")
        require(sum(len(r.encode()) for r in asset.records_json)<=MAX_BYTES,"typed content limit")
        # Stage actual native Parquet; publish by content digest, no overwrite.
        dest_root=self._typed_path(project,"0"*64).parent
        dest_root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix=".stage-",dir=dest_root) as tmp:
            staged=Path(tmp)/"data.parquet";storage=write_parquet(asset,staged)
            require(staged.stat().st_size<=MAX_BYTES,"typed parquet limit")
            path=self._typed_path(project,storage["file_sha256"])
            m={"version":VERSION,"asset":asset.metadata(),"name":name,"tags":sorted(set(tags)),
               "parent_versions":list(parents),"provenance":provenance,"format":"parquet",
               "file_sha256":storage["file_sha256"],"row_provenance_status":"TRUSTED_INTERNAL_DECLARATION_NOT_ADMISSION"}
            vid=digest(m)
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                actual_parents=[]
                for p in parents:
                    pm=self._typed_manifest(db,project,p)
                    pa,_=self._typed_load(project,pm)
                    require(pa.namespace==asset.namespace and pa.role==asset.role,"parent scope/role mismatch")
                    actual_parents.append(pa)
                require(tuple(a.identity for a in actual_parents)==asset.parent_ids,"exact parent asset mismatch")
                if actual_parents:
                    families={f for a in actual_parents for r in a.rows for f in r["ancestor_families"]}
                    require(all(families.intersection(r["ancestor_families"]) for r in asset.rows),"missing parent ancestry")
                if provenance["kind"]=="LEGACY_MIGRATION":
                    old=self._manifest(db,project,provenance["legacy_version"])
                    _,old_rows,_=self._asset(project,old)
                    projected=[{k:r[k] for k in (*META,*FIELDS[old["schema"]])} for r in old_rows]
                    expected=import_rows(project,asset.namespace,old["schema"],"FIT",old["content_sha256"],projected)
                    require(expected.identity==asset.identity,"legacy migration drift")
                # Backfill legacy FIT keys only when publishing a held-out view;
                # all later legacy writes run the same ledger hook.
                if asset.role!="FIT":
                    for row in db.execute("SELECT id FROM versions WHERE project=?",(project,)).fetchall():
                        old=self._manifest(db,project,row["id"]);_,old_rows,_=self._asset(project,old)
                        self._legacy_partition(db,project,old_rows,old["schema"])
                self._partition(db,project,_keys_for(asset),asset.role)
                if path.exists():require(hash_bytes(path.read_bytes()).hexdigest()==m["file_sha256"],"existing content drift")
                else:
                    with staged.open("rb") as f:os.fsync(f.fileno())
                    os.link(staged,path)
                self._typed_load(project,m)
                db.execute("INSERT OR IGNORE INTO typed_versions VALUES(?,?,?,?)",(vid,project,asset.identity,canonical(m).decode()))
                require(self._typed_manifest(db,project,vid)==m,"typed version collision")
        return _public(vid,m)
    def load_typed(self,project,vid):
        with self._db() as db:m=self._typed_manifest(db,project,vid)
        return self._typed_load(project,m)[0]
    def get_typed(self,project,vid,limit=10):
        require(type(limit) is int and 0<=limit<=100,"invalid preview limit")
        with self._db() as db:m=self._typed_manifest(db,project,vid)
        asset,_=self._typed_load(project,m)
        return {**_public(vid,m),"preview":asset.rows[:limit]}
    def list_typed(self,project,limit=100):
        _scope(project);require(type(limit) is int and 1<=limit<=100,"invalid limit")
        with self._db() as db:
            ids=[r["id"] for r in db.execute("SELECT id FROM typed_versions WHERE project=? ORDER BY rowid DESC LIMIT ?",(project,limit))]
            return [_public(i,self._typed_manifest(db,project,i)) for i in ids]
    def export_typed(self,project,vid,view_name):
        asset=self.load_typed(project,vid)
        selected=view(asset,view_name)
        raw=b"".join(canonical(r)+b"\n" for r in selected["rows"])
        require(len(raw)<=MAX_BYTES,"export limit")
        return {"version_id":vid,**selected,"jsonl":raw.decode(),"sha256":hash_bytes(raw).hexdigest()}
    def legacy_typed_view(self,project,vid,view_name):
        """Explicit compatible legacy view; never automatic admission.

        Only translation source/prompt and FIT corpus have an inherited
        compatible consumer shape. Other types must use typed consumers.
        """
        from .inventory import DataView
        with self._db() as db:m=self._typed_manifest(db,project,vid)
        asset,_=self._typed_load(project,m)
        require(asset.role=="FIT","legacy projection requires FIT")
        if asset.kind=="translation" and view_name=="FIT_SOURCE_MANIFEST":
            # A generic generated v2 candidate is not a legacy reference FIT
            # source. Only exact migration has an original compatible v1 record.
            require(m["provenance"]["kind"]=="LEGACY_MIGRATION","legacy source projection requires exact v1 migration")
            rows=asset.rows
        elif asset.kind=="translation" and view_name=="FIT_PROMPTS_ONLY":
            rows=[{k:r[k] for k in ("id","group","role","direction","source")} for r in asset.rows]
        elif asset.kind=="corpus" and view_name=="FIT_CORPUS_TEXT":
            rows=asset.rows
        else:raise ValueError("incompatible legacy consumer view")
        return DataView.create(asset.namespace,"FIT",view_name,vid,rows)
    def diff_typed(self,project,left,right):
        a,b=(self.load_typed(project,v) for v in (left,right))
        require((a.kind,a.role,a.namespace)==(b.kind,b.role,b.namespace),"incompatible diff")
        x={r["id"]:digest(r) for r in a.rows};y={r["id"]:digest(r) for r in b.rows}
        added=sorted(y.keys()-x.keys());removed=sorted(x.keys()-y.keys());changed=sorted(k for k in x.keys()&y.keys() if x[k]!=y[k])
        return {"left":left,"right":right,"added":added,"removed":removed,"changed":changed,
                "unchanged":len(x.keys()&y.keys())-len(changed),"data_admission":"UNKNOWN","training_authorized":False}
    def merge_typed(self,project,left,right,*,name):
        require(left!=right,"distinct parents required")
        a,b=(self.load_typed(project,v) for v in (left,right))
        require(a.role==b.role=="FIT" and (a.kind,a.namespace)==(b.kind,b.namespace),"compatible FIT versions required")
        ids=set();inputs={}
        for row in a.rows+b.rows:
            require(row["id"] not in ids,"duplicate row ID; compose explicit distinct versions")
            ids.add(row["id"])
            key=(row.get("direction"),tuple(_key(row[k]) for k in FIELDS[a.kind] if k in INPUTS[a.kind]))
            content=tuple(row[k] for k in FIELDS[a.kind])
            require(inputs.setdefault(key,content)==content,"conflicting input; repair before merge")
        merged=combine([a,b])
        return self.publish_typed(project,merged,name=name,parents=(left,right),
                                  provenance={"kind":"COMPOSE","receipt_digests":[merged.operation_digest],"operation":"merge"})
    def migrate_v1(self,project,vid,namespace,*,name):
        with self._db() as db:m=self._manifest(db,project,vid)
        _,rows,_=self._asset(project,m)
        fields=(*META,*FIELDS[m["schema"]])
        a=import_rows(project,namespace,m["schema"],"FIT",m["content_sha256"],
                      [{k:r[k] for k in fields} for r in rows])
        return self.publish_typed(project,a,name=name,provenance={"kind":"LEGACY_MIGRATION","legacy_version":vid})
    def record_data_experience(self,project,*,method,outcome,condition,lesson,evidence_digest,versions=(),evidence=None):
        _scope(project);sha256(evidence_digest)
        require(outcome in EXPERIENCE_OUTCOMES and all(isinstance(x,str) and 0<len(x.strip())<=4096 for x in (method,condition,lesson)),"invalid experience")
        require(type(versions) in (tuple,list) and len(set(versions))==len(versions) and len(versions)<=100,"invalid experience versions")
        require(evidence is None or type(evidence) is dict and len(canonical(evidence))<=1048576,"bounded experience evidence required")
        rec={"project":project,"method":method,"outcome":outcome,"condition":condition,"lesson":lesson,
             "evidence_digest":evidence_digest,"versions":list(versions),"runnable":False,"training_authorized":False}
        if evidence is not None:rec["evidence"]=evidence
        eid=digest(rec)
        with self._db() as db:
            for v in versions:self._typed_manifest(db,project,v)
            db.execute("INSERT OR IGNORE INTO typed_experiences VALUES(?,?,?)",(eid,project,canonical(rec).decode()))
        return {"experience_id":eid,**rec}
    def query_data_experiences(self,project,*,method=None,outcome=None):
        _scope(project);require(outcome is None or outcome in EXPERIENCE_OUTCOMES,"invalid outcome")
        with self._db() as db:
            rows=db.execute("SELECT id,record FROM typed_experiences WHERE project=? ORDER BY rowid",(project,)).fetchall()
        result=[]
        for row in rows:
            r=loads(row["record"]);require(digest(r)==row["id"] and r["project"]==project,"experience drift")
            if (method is None or r["method"]==method) and (outcome is None or r["outcome"]==outcome):
                result.append({"experience_id":row["id"],**r})
        return result
