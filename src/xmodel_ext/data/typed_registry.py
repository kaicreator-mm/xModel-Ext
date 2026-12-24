"""DF12 v2 extension of the existing DatasetRegistry, same database/root.

Only trusted internal services supply assets and provenance receipts. Version
publication is candidate storage, not data admission or training permission.

Training admission key custody: the HMAC key is a server-side secret loaded once
at startup from a process environment variable or restricted local key file by
server bootstrap code (never from HTTP/API payloads, client arguments, Git, logs
or receipts). Server bootstrap binds the configured TrainingAdmissionVerifier to
each DatasetRegistry instance via configure_training_admission. Training-entry
verification never accepts a per-call verifier and fails closed if unconfigured.
"""
from hashlib import sha256 as hash_bytes
from pathlib import Path
from tempfile import TemporaryDirectory
import hmac
import os
import re
import sqlite3
from ..contracts import canonical,digest,loads,require,ContractError,DIRECTIONS
from ..contracts.identity import sha256,nonempty
from .processing import TextAsset,FIELDS,META,INPUTS,_keys,import_rows,combine,view,write_parquet
from .quality import _key

VERSION="typed-dataset-registry-v2"
EXPERIENCE_OUTCOMES={"SCOPED_SUCCESS","NEGATIVE","BLOCKED"}
MAX_BYTES=128*1024*1024
CREDENTIAL_SCHEMA="xmodel-ext-training-admission-v1"
_CRED_REQUIRED={"schema","decision","project","role","version_id","manifest_sha256","asset_id",
                "logical_digest","file_sha256","mapping_digest","authority","credential_id","key_id"}
_CORPUS_PROV_REQUIRED={"projection_id","snapshot_sha256","mapping_digest","family_namespace"}
GROUP_LEDGER_VERSION=1
ENV_ADMISSION_KEY_HEX="XMODEL_EXT_TRAINING_ADMISSION_KEY_HEX"
ENV_ADMISSION_KEY_FILE="XMODEL_EXT_TRAINING_ADMISSION_KEY_FILE"
ENV_ADMISSION_AUTHORITIES="XMODEL_EXT_TRAINING_ADMISSION_AUTHORITIES"
_SHA256_HEX=re.compile(r"[0-9a-f]{64}")
_HEX_KEY=re.compile(r"[0-9a-fA-F]+")
_NS_ID=re.compile(r"[a-zA-Z0-9_.:-]{1,128}")

def _scope(project):
    nonempty(project)
    require(len(project)<=128 and project not in {".",".."} and
            all(c.isalnum() or c in "_-" for c in project),"invalid project path")

def _is_sha256(x):
    return isinstance(x,str) and _SHA256_HEX.fullmatch(x) is not None

def _canonical_pairs(pairs):
    require(type(pairs) in (list,tuple) and bool(pairs),"pair whitelist must be nonempty list")
    out=set()
    for p in pairs:
        require(type(p) in (list,tuple) and len(p)==3 and all(isinstance(x,str) and x.strip() for x in p),
                "pair entry must be (semantic_id, src, tgt)")
        out.add(tuple(p))
    return [list(t) for t in sorted(out)]

def _pinned_authorities(authorities):
    require(type(authorities) in (list,tuple,set,frozenset) and bool(authorities),
            "nonempty pinned authority allowlist required")
    pinned=set()
    for a in authorities:
        require(isinstance(a,str) and a==a.strip() and 0<len(a)<=128 and a not in {"*","ALL"},
                "invalid pinned authority identity")
        pinned.add(a)
    require(bool(pinned),"nonempty pinned authority allowlist required")
    return frozenset(pinned)

def _decode_hex_key(value):
    require(isinstance(value,str) and bool(value.strip()),"hex admission key required")
    text=value.strip()
    require(len(text)%2==0 and _HEX_KEY.fullmatch(text) is not None,"admission key must be hex encoded")
    key=bytes.fromhex(text)
    require(32<=len(key)<=1024,"admission key must be 32..1024 bytes")
    return key

class TrainingAdmissionVerifier:
    """Pinned external FIT admission verifier with explicit issuer allowlist.

    Both issue and verify enforce membership in `authorities`; a caller holding
    the key (or constructing its own verifier) cannot mint or verify credentials
    for an unpinned authority. key_id binds the exact key fingerprint.

    Key custody: the key must be supplied once by trusted server startup code
    (directly or via load_startup_training_admission_from_env from environment /
    restricted key file). It is never accepted from a credential, never exposed
    in repr/receipts/logs, and never rotated or supplied per API request.
    """
    def __init__(self,key,*,authorities):
        require(type(key) is bytes and 32<=len(key)<=1024,"admission key must be 32..1024 bytes")
        self._key=key
        self.authorities=_pinned_authorities(authorities)
        self.key_id=hash_bytes(key).hexdigest()
    def __repr__(self):
        return f"TrainingAdmissionVerifier(key_id={self.key_id!r}, authorities={sorted(self.authorities)!r})"
    def _sign(self,body):
        try:
            return hmac.new(self._key,canonical(body),hash_bytes).hexdigest()
        except (TypeError,ValueError) as exc:
            raise ContractError("credential is not canonical JSON") from exc
    def issue(self,*,project,version_id,asset_id,logical_digest,file_sha256,mapping_digest,
              authority,credential_id,role="FIT",pairs=None):
        _scope(project)
        for x in (version_id,asset_id,logical_digest,file_sha256,mapping_digest):sha256(x)
        require(role=="FIT","external admission role must be FIT")
        require(isinstance(authority,str) and authority in self.authorities,
                "issuer authority is not in pinned allowlist")
        require(isinstance(credential_id,str) and 0<len(credential_id.strip())<=128 and credential_id==credential_id.strip(),
                "invalid credential id")
        body={"schema":CREDENTIAL_SCHEMA,"decision":"APPROVED","project":project,"role":role,
              "version_id":version_id,"manifest_sha256":version_id,"asset_id":asset_id,
              "logical_digest":logical_digest,"file_sha256":file_sha256,
              "mapping_digest":mapping_digest,"authority":authority,"credential_id":credential_id,
              "key_id":self.key_id}
        if pairs is not None:body["pairs"]=_canonical_pairs(pairs)
        return {**body,"signature":self._sign(body)}
    def verify(self,credential,*,expected):
        require(type(credential) is dict and _is_sha256(credential.get("signature")),
                "external credential signature required")
        sig=credential["signature"]
        body={k:v for k,v in credential.items() if k!="signature"}
        require(hmac.compare_digest(sig,self._sign(body)),"credential signature mismatch")
        require(set(body)==_CRED_REQUIRED or set(body)==_CRED_REQUIRED|{"pairs"},
                "credential fields mismatch")
        require(body["schema"]==CREDENTIAL_SCHEMA and body["decision"]=="APPROVED"
                and body["role"]=="FIT","credential decision or FIT role mismatch")
        require(isinstance(body["authority"],str) and body["authority"] in self.authorities,
                "credential issuer authority is not in pinned allowlist")
        require(body["key_id"]==self.key_id,"credential key identity mismatch")
        require(isinstance(body["credential_id"],str) and 0<len(body["credential_id"].strip())<=128
                and body["credential_id"]==body["credential_id"].strip(),"invalid credential id")
        for k in ("version_id","manifest_sha256","asset_id","logical_digest","file_sha256","mapping_digest"):
            require(_is_sha256(body[k]),"invalid credential digest binding")
        if "pairs" in body:require(body["pairs"]==_canonical_pairs(body["pairs"]),"noncanonical credential pairs")
        require(type(expected) is dict,"credential expected bindings required")
        for k,v in expected.items():
            require(body.get(k)==v,"credential binding mismatch: "+k)
        return body

def configure_training_admission(registry,verifier):
    """Bind a startup-configured verifier to a registry instance (server startup path).

    This is server composition-root configuration, not an API parameter. Per-call
    admission verification never accepts a verifier object.
    """
    require(isinstance(registry,TypedRegistryMixin),"typed registry instance required")
    require(isinstance(verifier,TrainingAdmissionVerifier),"pinned training admission verifier required")
    registry._admission_verifier=verifier
    return registry

def load_startup_training_admission_from_env(registry,*,env=None):
    """Load admission key + pinned authorities from startup env/key file and bind.

    Reads exactly one of ENV_ADMISSION_KEY_HEX (hex key) or ENV_ADMISSION_KEY_FILE
    (file containing hex key, non-symlink, <=4096 bytes) and
    ENV_ADMISSION_AUTHORITIES (comma-separated non-wildcard issuer allowlist).
    Intended for server process startup only; never called from API handlers with
    request-supplied values. Returns verifier (never exposes key bytes).
    """
    require(isinstance(registry,TypedRegistryMixin),"typed registry instance required")
    e=os.environ if env is None else env
    require(hasattr(e,"get"),"environment mapping required")
    key_hex, key_file = e.get(ENV_ADMISSION_KEY_HEX), e.get(ENV_ADMISSION_KEY_FILE)
    require(bool(key_hex)!=bool(key_file),"exactly one admission key source (hex or key file) required")
    if key_hex is not None and key_hex!="":
        key=_decode_hex_key(key_hex)
    else:
        p=Path(key_file)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<=4096,"invalid admission key file")
        try:text=p.read_text(encoding="ascii")
        except UnicodeError as exc:raise ContractError("admission key file must contain ASCII hex") from exc
        key=_decode_hex_key(text)
    authorities_raw=e.get(ENV_ADMISSION_AUTHORITIES)
    require(isinstance(authorities_raw,str) and bool(authorities_raw.strip()),"pinned authorities config required")
    authorities=[a.strip() for a in authorities_raw.split(",")]
    require(all(authorities),"empty authority entry in pinned authorities config")
    verifier=TrainingAdmissionVerifier(key,authorities=authorities)
    configure_training_admission(registry,verifier)
    return verifier

def _public(vid,m):
    return {"version_id":vid,**m,"scope":"TYPED_DATASET_VERSION",
            "data_admission":"UNKNOWN","training_authorized":False}

def _keys_for(asset):
    keys=set()
    for row in asset.rows:
        keys.add(("ROW",digest([asset.namespace,row["id"]])))
        # Scenario group is namespace-stable, catching cross-namespace group role reuse.
        keys.add(("GROUP",row["group"]))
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
        CREATE TABLE IF NOT EXISTS typed_ledger_backfill(
          project TEXT PRIMARY KEY, group_version INTEGER NOT NULL);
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
        # New v1 writes remain byte-identical; ledger keys stay role-checked and never overwrite.
        keys=set(self._legacy_text_keys(rows,schema))
        keys.update(("GROUP",r["group"]) for r in rows if isinstance(r.get("group"),str) and r["group"])
        self._partition(db,project,sorted(keys),"FIT")
    def _group_ledger_ready(self,db,project):
        try:
            row=db.execute("SELECT group_version FROM typed_ledger_backfill WHERE project=?",(project,)).fetchone()
        except sqlite3.OperationalError:
            return False
        return row is not None and row["group_version"]>=GROUP_LEDGER_VERSION
    def _backfill_group_ledger(self,db,project,*,force=False):
        """Caller owns an open write transaction (BEGIN IMMEDIATE).

        Uses db.execute only (never executescript, which would commit implicitly).
        Rebuilds missing partition keys from verified stored manifests/parquet;
        never overwrites existing roles and raises cross-role conflict atomically.
        """
        if not force and self._group_ledger_ready(db,project):return False
        db.execute("CREATE TABLE IF NOT EXISTS typed_ledger_backfill(project TEXT PRIMARY KEY, group_version INTEGER NOT NULL)")
        for row in db.execute("SELECT id FROM typed_versions WHERE project=? ORDER BY rowid",(project,)).fetchall():
            m=self._typed_manifest(db,project,row["id"])
            asset,_=self._typed_load(project,m)
            try:self._partition(db,project,_keys_for(asset),asset.role)
            except ContractError as exc:
                raise ContractError("cross-role partition conflict during GROUP ledger backfill: "+row["id"]) from exc
        # Legacy v1 rows are FIT-only; close the legacy GROUP ledger blind spot too.
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='versions'").fetchone() is not None:
            for row in db.execute("SELECT id FROM versions WHERE project=? ORDER BY rowid",(project,)).fetchall():
                old=self._manifest(db,project,row["id"]);_,old_rows,_=self._asset(project,old)
                self._legacy_partition(db,project,old_rows,old["schema"])
        db.execute("INSERT OR REPLACE INTO typed_ledger_backfill VALUES(?,?)",(project,GROUP_LEDGER_VERSION))
        return True
    def backfill_typed_partitions(self,project,*,force=False):
        """Operator/startup safe migration for pre-change missing GROUP ledger keys."""
        _scope(project);require(type(force) is bool,"invalid backfill force flag")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            changed=self._backfill_group_ledger(db,project,force=force)
            require(self._group_ledger_ready(db,project),"GROUP ledger backfill incomplete")
            n=db.execute("SELECT COUNT(*) AS n FROM typed_partitions WHERE project=? AND kind='GROUP'",(project,)).fetchone()["n"]
        return {"scope":"TYPED_GROUP_LEDGER_BACKFILL","project":project,
                "status":"BACKFILLED" if changed else "ALREADY_CURRENT","group_entries":n,
                "training_authorized":False}
    def publish_typed(self,project,asset,*,name,parents=(),provenance=None,tags=()):
        _scope(project);nonempty(name)
        require(len(name)<=120 and isinstance(asset,TextAsset) and asset.project==project,"typed project asset required")
        require(type(parents) in (list,tuple) and len(set(parents))==len(parents) and len(parents)<=100,"invalid parent versions")
        require(type(tags) in (list,tuple) and len(tags)<=20 and all(isinstance(t,str) and 0<len(t.strip())<=64 for t in tags),"invalid tags")
        require(type(provenance) is dict and set(provenance)<={"kind","receipt_digests","legacy_version","operation",
                "projection_id","snapshot_sha256","mapping_digest","family_namespace"} and
                provenance.get("kind") in {"IMPORT","DERIVED","COMPOSE","LEGACY_MIGRATION"},"explicit provenance required")
        receipts=provenance.get("receipt_digests",[])
        require(type(receipts) is list and len(receipts)<=10000 and len(set(receipts))==len(receipts),"invalid provenance receipts")
        for x in receipts:sha256(x)
        for k in ("projection_id","snapshot_sha256","mapping_digest"):
            if k in provenance:sha256(provenance[k])
        if "family_namespace" in provenance:
            require(isinstance(provenance["family_namespace"],str) and
                    _NS_ID.fullmatch(provenance["family_namespace"]) is not None,"invalid family namespace")
        require("operation" not in provenance or isinstance(provenance["operation"],str) and 0<len(provenance["operation"])<=120,"invalid operation")
        require(bool(parents)==bool(asset.parent_ids),"parent versions required")
        if parents:require(provenance["kind"] in {"DERIVED","COMPOSE"} and bool(receipts),"derived receipt required")
        elif provenance["kind"]=="LEGACY_MIGRATION":require("legacy_version" in provenance,"legacy version required")
        else:require(provenance["kind"]=="IMPORT","root provenance mismatch")
        if asset.kind=="translation" and any(r["origin"].startswith("mt-corpus-v1:") for r in asset.rows):
            require(asset.role=="FIT" and all(r["origin"]=="mt-corpus-v1:"+asset.source_digest for r in asset.rows),
                    "corpus candidate must be single-snapshot FIT")
            require(provenance["kind"]=="IMPORT" and provenance.get("operation")=="mt_corpus_v1_projection"
                    and _CORPUS_PROV_REQUIRED<=set(provenance)
                    and provenance["snapshot_sha256"]==asset.source_digest,
                    "corpus projection/mapping provenance required")
            require(asset.operation_digest==digest({"method":"mt_corpus_v1_projection",
                                                    "projection_id":provenance["projection_id"]}),
                    "corpus operation provenance mismatch")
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
                # Reconcile pre-change missing GROUP keys from verified stored versions before new keys.
                self._backfill_group_ledger(db,project)
                # Backfill legacy FIT keys only when publishing a held-out view;
                # all later legacy writes run the same ledger hook.
                if asset.role!="FIT":
                    for row in db.execute("SELECT id FROM versions WHERE project=?",(project,)).fetchall():
                        old=self._manifest(db,project,row["id"]);_,old_rows,_=self._asset(project,old)
                        self._legacy_partition(db,project,old_rows,old["schema"])
                self._partition(db,project,_keys_for(asset),asset.role)
                if path.exists():require(hash_bytes(path.read_bytes()).hexdigest()==m["file_sha256"],"existing content drift")
                else:
                    # Windows _commit/fsync requires a writable fd; r+b never truncates staged bytes.
                    with staged.open("r+b") as f:
                        f.flush()
                        os.fsync(f.fileno())
                    # Exclusive hard-link publish: atomic, never overwrites an existing path.
                    try:os.link(staged,path)
                    except FileExistsError:
                        require(path.is_file() and hash_bytes(path.read_bytes()).hexdigest()==m["file_sha256"],"existing content drift")
                self._typed_load(project,m)
                db.execute("INSERT OR IGNORE INTO typed_versions VALUES(?,?,?,?)",(vid,project,asset.identity,canonical(m).decode()))
                require(self._typed_manifest(db,project,vid)==m,"typed version collision")
        return _public(vid,m)
    def load_typed(self,project,vid):
        with self._db() as db:m=self._typed_manifest(db,project,vid)
        return self._typed_load(project,m)[0]
    def verify_training_admission(self,project,vid,*,credential=None,mapping=None,projection=None):
        """Verify external FIT admission at the training entry; never self-declared.

        Verifier trust comes only from startup binding (configure_training_admission
        or load_startup_training_admission_from_env), never a per-call argument.
        Requires pinned issuer authority + HMAC credential bound to project, FIT
        role, manifest/version digest and mapping, physical Parquet integrity,
        exact mapping/ancestry bijection, and complete conflict-free GROUP ledger.
        Candidate publication and legacy export/view APIs remain unauthorized.
        """
        from .translation_corpus import CandidateProjection,_validate_mapping,mapping_digest

        _scope(project);sha256(vid)
        verifier=getattr(self,"_admission_verifier",None)
        require(isinstance(verifier,TrainingAdmissionVerifier),"training admission verifier is not configured at startup")
        with self._db() as db:
            try:m=self._typed_manifest(db,project,vid)
            except KeyError:require(False,"typed version not found for training admission")
            require(digest(m)==vid and m["version"]==VERSION and m["asset"]["project"]==project,
                    "typed manifest digest mismatch")
            require(m["asset"]["role"]=="FIT","training admission requires FIT role")
            prov=m["provenance"]
            require(prov.get("kind")=="IMPORT" and prov.get("operation")=="mt_corpus_v1_projection",
                    "corpus projection provenance required (missing mapping provenance)")
            require(_CORPUS_PROV_REQUIRED<=set(prov),"missing mapping provenance")
            sha256(prov["projection_id"]);sha256(prov["snapshot_sha256"]);sha256(prov["mapping_digest"])
            require(isinstance(prov["family_namespace"],str) and
                    _NS_ID.fullmatch(prov["family_namespace"]) is not None,"invalid provenance family namespace")
            expected={"project":project,"version_id":vid,"manifest_sha256":vid,
                      "asset_id":m["asset"]["asset_id"],"logical_digest":m["asset"]["logical_digest"],
                      "file_sha256":m["file_sha256"],"mapping_digest":prov["mapping_digest"]}
            cred_body=verifier.verify(credential,expected=expected)
            # Physical Parquet hash, size, schema and logical metadata verification.
            asset,_=self._typed_load(project,m)
            require(asset.project==project and asset.role=="FIT" and asset.source_digest==prov["snapshot_sha256"],
                    "asset project/role/snapshot binding mismatch")
            require(asset.operation_digest==digest({"method":"mt_corpus_v1_projection",
                                                    "projection_id":prov["projection_id"]}),
                    "asset operation/projection binding mismatch")
            expected_direction=None
            if projection is not None:
                require(isinstance(projection,CandidateProjection),"candidate projection required")
                pm=projection.manifest
                require(pm["projection_id"]==prov["projection_id"] and
                        projection.snapshot_sha256==prov["snapshot_sha256"] and
                        projection.family_namespace==prov["family_namespace"],"projection identity mismatch")
                if mapping is None:mapping=[loads(x) for x in projection.mapping_json]
                plain_rows=[{k:v for k,v in r.items() if k!="ancestor_families"} for r in asset.rows]
                require(plain_rows==projection.rows and digest(projection.rows)==pm["rows_digest"],
                        "projection rows do not match published asset")
                expected_direction=projection.source_language+"-"+projection.target_language
            require(type(mapping) in (list,tuple) and len(mapping)>0,
                    "mapping required for corpus training admission")
            mapping_list=[loads(x) if isinstance(x,(str,bytes)) else x for x in mapping]
            require(mapping_digest(mapping_list)==prov["mapping_digest"],"mapping digest mismatch")
            if expected_direction is None:
                directions={r["direction"] for r in asset.rows}
                require(len(directions)==1 and next(iter(directions)) in DIRECTIONS,"unsupported or mixed direction")
                expected_direction=next(iter(directions))
            require(expected_direction in DIRECTIONS,"direction unsupported by training entry")
            by_id=_validate_mapping(asset.rows,mapping_list,family_namespace=prov["family_namespace"],
                                    source_language=projection.source_language if projection is not None else None,
                                    target_language=projection.target_language if projection is not None else None)
            for r in asset.rows:
                entry=by_id[r["id"]]
                require(r["direction"]==expected_direction,"row direction mismatch")
                require(entry["kind"]=="text" and not entry["source_speakers"] and not entry["target_speakers"],
                        "dialogue or speaker mapping requires a role-aware consumer")
                require(r["ancestor_families"]==[digest({"project":project,"namespace":asset.namespace,
                                                         "mt_family":r["group"]})],"ancestor family binding mismatch")
            if "pairs" in cred_body:
                approved={tuple(p) for p in cred_body["pairs"]}
                require(all((e["semantic_id"],e["src"],e["tgt"]) in approved for e in by_id.values()),
                        "pair not in external admission whitelist")
            # Durable cross-role ledger (row, scenario group, family ancestry, normalized text).
            require(self._group_ledger_ready(db,project),
                    "missing GROUP partition ledger backfill (run backfill_typed_partitions)")
            for kind,key in _keys_for(asset):
                row=db.execute("SELECT role FROM typed_partitions WHERE project=? AND kind=? AND key=?",
                               (project,kind,key)).fetchone()
                if row is None:
                    require(False,"missing GROUP partition ledger entry (backfill required)" if kind=="GROUP"
                            else "missing partition ledger entry: "+kind)
                require(row["role"]=="FIT","cross-role partition conflict: ledger role is "+str(row["role"]))
        receipt_body={"schema":"xmodel-ext-training-admission-receipt-v1","scope":"TYPED_FIT_TRAINING_ENTRY",
                      "project":project,"version_id":vid,"manifest_sha256":vid,"role":"FIT",
                      "asset_id":asset.identity,"logical_digest":asset.logical_digest,
                      "file_sha256":m["file_sha256"],"projection_id":prov["projection_id"],
                      "snapshot_sha256":prov["snapshot_sha256"],"mapping_digest":prov["mapping_digest"],
                      "family_namespace":prov["family_namespace"],"rows":len(asset.rows),
                      "authority":cred_body["authority"],"credential_id":cred_body["credential_id"],
                      "credential_sha256":digest(credential),
                      "admitted":True,"data_admission":"ADMITTED","training_authorized":True}
        return {**receipt_body,"receipt_digest":digest(receipt_body)}
    def load_typed_for_training(self,project,vid,*,credential=None,mapping=None,projection=None):
        """Load a FIT typed candidate only after full training-entry admission verification."""
        self.verify_training_admission(project,vid,credential=credential,
                                       mapping=mapping,projection=projection)
        return self.load_typed(project,vid)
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
