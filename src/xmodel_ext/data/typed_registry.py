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
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import base64
import hashlib
import hmac
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from ..contracts import canonical,digest,loads,require,ContractError,DIRECTIONS,ROLES
from ..contracts.identity import sha256,nonempty,namespace as _identity_namespace
from ..contracts.studio import RevisionRef
from .sources import SourceSpec,normalize_source
from .intake import IMPORT_SUFFIXES,MAX_IMPORT_FILE_BYTES,parse_import_data
from .processing import TextAsset,FIELDS,META,INPUTS,_keys,import_rows,combine,view,write_parquet
from .processing.directional import DirectionalTextAsset
from .processing.multilingual import (
    ADMISSION_SCHEMA,DEFAULT_ROLE_SPLITS,PROTECTED_ROLES,QUALITY_POLICY_VERSION,
    Admission,MultilingualViewResult,ProjectionSpec,ViewRef,coerce_projection_spec,
    family_commitment,ml_partition_digest,semantic_commitment,text_commitment,
    valid_pair_code,
)
from .quality import _key
from .translation_corpus import mapping_digest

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


# ---------------------------------------------------------------------------
# R6 03C protected-set isolation credentials and startup verifier custody.
# ---------------------------------------------------------------------------

ISOLATION_CREDENTIAL_SCHEMA="xmodel-ext-protected-isolation-credential-v1"
ISOLATION_CREDENTIAL_DECISION="APPROVED"
ENV_ISOLATION_KEY_HEX="XMODEL_EXT_ISOLATION_KEY_HEX"
ENV_ISOLATION_KEY_FILE="XMODEL_EXT_ISOLATION_KEY_FILE"
ENV_ISOLATION_AUTHORITIES="XMODEL_EXT_ISOLATION_AUTHORITIES"
_ISOL_CRED_REQUIRED={"schema","decision","project","role","direction","domain",
                     "dataset_digest","partition","mapping_digest","semantic_digests",
                     "family_digests","language_text_digests","direction_text_digests",
                     "row_count","view_digest","authority","credential_id","key_id"}
_ML_PROJ_ID_RE=re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_ML_MANIFEST_SCHEMA="xmodel-ext-multilingual-view-manifest-v1"
_ML_UNSET=object()


def _sorted_unique_hashes(values,label):
    require(type(values) in (list,tuple,set,frozenset),label+" must be sequence")
    out=sorted(set(values))
    require(all(_is_sha256(x) for x in out),label+" entries must be sha256 hex")
    return out


def _canonical_direction_text_digests(value):
    require(type(value) is dict,"direction_text_digests must be mapping")
    out={}
    for d,sides in value.items():
        require(valid_pair_code(d) and type(sides) is dict and set(sides)<={"src","tgt"},
                "direction_text_digests entry invalid")
        out[d]={"src":_sorted_unique_hashes(sides.get("src",[]),"direction src digests"),
                "tgt":_sorted_unique_hashes(sides.get("tgt",[]),"direction tgt digests")}
    return {d:out[d] for d in sorted(out)}


class IsolationCredentialVerifier:
    """Pinned external protected-set isolation credential verifier (HMAC-SHA256).

    Verifies signed commitments over semantic_ids, family_ids, normalized-text
    hashes and partition/mapping identities. Never issues FIT credentials and
    never carries protected sentence text. Key is bound once at server startup
    (never from HTTP payloads or per-call arguments).
    """
    def __init__(self,key,*,authorities):
        require(type(key) is bytes and 32<=len(key)<=1024,"isolation key must be 32..1024 bytes")
        self._key=key
        self.authorities=_pinned_authorities(authorities)
        self.key_id=hash_bytes(key).hexdigest()
    def __repr__(self):
        return f"IsolationCredentialVerifier(key_id={self.key_id!r}, authorities={sorted(self.authorities)!r})"
    def _sign(self,body):
        try:
            return hmac.new(self._key,canonical(body),hash_bytes).hexdigest()
        except (TypeError,ValueError) as exc:
            raise ContractError("credential is not canonical JSON") from exc
    def issue(self,*,project,role,direction,dataset_digest,mapping_digest,partition,domain="*",
              semantic_ids=None,family_ids=None,language_texts=None,direction_texts=None,
              semantic_digests=None,family_digests=None,language_text_digests=None,
              direction_text_digests=None,row_count=None,view_digest=None,authority,credential_id,
              decision=ISOLATION_CREDENTIAL_DECISION):
        _scope(project)
        require(role in PROTECTED_ROLES,"protected isolation role must be non-FIT")
        require(valid_pair_code(direction),"invalid isolation direction")
        for x in (dataset_digest,mapping_digest):sha256(x)
        if view_digest is not None:sha256(view_digest)
        require(isinstance(partition,str) and 0<len(partition.strip())<=256,"invalid partition label")
        require(isinstance(domain,str) and 0<len(domain.strip())<=120,"invalid domain")
        require(decision==ISOLATION_CREDENTIAL_DECISION,"isolation decision must be APPROVED")
        require(isinstance(authority,str) and authority in self.authorities,
                "issuer authority is not in pinned allowlist")
        require(isinstance(credential_id,str) and 0<len(credential_id.strip())<=128
                and credential_id==credential_id.strip(),"invalid credential id")

        if semantic_digests is None:
            semantic_digests=[semantic_commitment(s) for s in (semantic_ids or ())]
        if family_digests is None:
            family_digests=[family_commitment(f) for f in (family_ids or ())]
        sem_d=_sorted_unique_hashes(semantic_digests,"semantic_digests")
        fam_d=_sorted_unique_hashes(family_digests,"family_digests")

        if language_text_digests is None:
            require(language_texts is None or type(language_texts) is dict,
                    "language_texts must be mapping")
            lt={}
            for lang,texts in (language_texts or {}).items():
                require(isinstance(lang,str) and lang and type(texts) in (list,tuple),"invalid language_texts")
                lt[lang]=_sorted_unique_hashes([text_commitment(t) for t in texts],"language text digests")
            language_text_digests=lt
        else:
            require(type(language_text_digests) is dict,"language_text_digests must be mapping")
            language_text_digests={k:_sorted_unique_hashes(v,"language text digests")
                                  for k,v in language_text_digests.items()}

        if direction_text_digests is None:
            dt={}
            for pd,sides in (direction_texts or {}).items():
                require(valid_pair_code(pd) and type(sides) is dict,"invalid direction_texts entry")
                s_list=sides.get("src",sides.get("source",[]))
                t_list=sides.get("tgt",sides.get("target",[]))
                dt[pd]={"src":_sorted_unique_hashes([text_commitment(t) for t in s_list],"src text digests"),
                        "tgt":_sorted_unique_hashes([text_commitment(t) for t in t_list],"tgt text digests")}
            direction_text_digests=dt
        direction_text_digests=_canonical_direction_text_digests(direction_text_digests)

        if row_count is None:row_count=len(sem_d)
        require(type(row_count) is int and row_count>=0,"row_count must be non-negative int")
        body={"schema":ISOLATION_CREDENTIAL_SCHEMA,"decision":decision,"project":project,
              "role":role,"direction":direction,"domain":domain,"dataset_digest":dataset_digest,
              "partition":partition,"mapping_digest":mapping_digest,"semantic_digests":sem_d,
              "family_digests":fam_d,"language_text_digests":language_text_digests,
              "direction_text_digests":direction_text_digests,"row_count":row_count,
              "view_digest":view_digest,"authority":authority,"credential_id":credential_id,
              "key_id":self.key_id}
        return {**body,"signature":self._sign(body)}
    def verify(self,credential,*,expected):
        require(type(credential) is dict and _is_sha256(credential.get("signature")),
                "external credential signature required")
        sig=credential["signature"]
        body={k:v for k,v in credential.items() if k!="signature"}
        require(hmac.compare_digest(sig,self._sign(body)),"credential signature mismatch")
        require(set(body)==_ISOL_CRED_REQUIRED,"credential fields mismatch")
        require(body["schema"]==ISOLATION_CREDENTIAL_SCHEMA
                and body["decision"]==ISOLATION_CREDENTIAL_DECISION,
                "credential schema or decision mismatch")
        require(isinstance(body["role"],str) and body["role"] in PROTECTED_ROLES,
                "isolation credential role must be protected")
        require(isinstance(body["authority"],str) and body["authority"] in self.authorities,
                "credential issuer authority is not in pinned allowlist")
        require(body["key_id"]==self.key_id,"credential key identity mismatch")
        require(isinstance(body["credential_id"],str) and 0<len(body["credential_id"].strip())<=128
                and body["credential_id"]==body["credential_id"].strip(),"invalid credential id")
        for k in ("dataset_digest","mapping_digest"):require(_is_sha256(body[k]),"invalid credential digest")
        require(body["view_digest"] is None or _is_sha256(body["view_digest"]),"invalid view_digest")
        require(valid_pair_code(body["direction"]),"invalid credential direction")
        require(isinstance(body["partition"],str) and bool(body["partition"])
                and isinstance(body["domain"],str) and bool(body["domain"]),"invalid partition/domain")
        require(body["semantic_digests"]==_sorted_unique_hashes(body["semantic_digests"],"sem")
                and body["family_digests"]==_sorted_unique_hashes(body["family_digests"],"fam"),
                "noncanonical commitment lists")
        require(type(body["language_text_digests"]) is dict
                and all(isinstance(k,str) and v==_sorted_unique_hashes(v,"lang") for k,v in body["language_text_digests"].items()),
                "noncanonical language_text_digests")
        require(body["direction_text_digests"]==_canonical_direction_text_digests(body["direction_text_digests"]),
                "noncanonical direction_text_digests")
        require(type(body["row_count"]) is int and body["row_count"]>=0,"invalid row_count")
        require(type(expected) is dict,"credential expected bindings required")
        for k,v in expected.items():
            require(body.get(k)==v,"credential binding mismatch: "+k)
        return body


def configure_isolation_admission(registry,verifier):
    """Bind startup-configured protected isolation verifier (server composition root only)."""
    require(isinstance(registry,TypedRegistryMixin),"typed registry instance required")
    require(isinstance(verifier,IsolationCredentialVerifier),"pinned isolation verifier required")
    registry._isolation_verifier=verifier
    return registry


def load_startup_isolation_admission_from_env(registry,*,env=None):
    """Load protected isolation key + pinned authorities from startup env/key file only."""
    require(isinstance(registry,TypedRegistryMixin),"typed registry instance required")
    e=os.environ if env is None else env
    require(hasattr(e,"get"),"environment mapping required")
    key_hex, key_file = e.get(ENV_ISOLATION_KEY_HEX), e.get(ENV_ISOLATION_KEY_FILE)
    require(bool(key_hex)!=bool(key_file),"exactly one isolation key source (hex or key file) required")
    if key_hex is not None and key_hex!="":
        key=_decode_hex_key(key_hex)
    else:
        p=Path(key_file)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<=4096,"invalid isolation key file")
        try:text=p.read_text(encoding="ascii")
        except UnicodeError as exc:raise ContractError("isolation key file must contain ASCII hex") from exc
        key=_decode_hex_key(text)
    authorities_raw=e.get(ENV_ISOLATION_AUTHORITIES)
    require(isinstance(authorities_raw,str) and bool(authorities_raw.strip()),"pinned isolation authorities required")
    authorities=[a.strip() for a in authorities_raw.split(",")]
    require(all(authorities),"empty isolation authority entry")
    verifier=IsolationCredentialVerifier(key,authorities=authorities)
    configure_isolation_admission(registry,verifier)
    return verifier


def configure_multilingual_admission(registry,*,fit_verifier=None,isolation_verifier=None):
    """Bind startup-configured FIT and/or protected-isolation verifiers to a registry.

    Composition-root helper only; training/protected verification entry points
    never accept per-call verifier objects.
    """
    require(fit_verifier is not None or isolation_verifier is not None,
            "at least one verifier required")
    if fit_verifier is not None:configure_training_admission(registry,fit_verifier)
    if isolation_verifier is not None:configure_isolation_admission(registry,isolation_verifier)
    return registry


class MultilingualAdmissionError(ContractError):
    """Raised by require/load training gates when admission is refused."""
    def __init__(self,message,*,admission=None,reasons=None):
        super().__init__(message)
        self.admission=admission
        self.reasons=list(reasons if reasons is not None else (admission.reasons if admission is not None else ()))


def _map_credential_error(exc,*,unconfigured_code):
    msg=str(exc)
    if "signature" in msg:
        return "CREDENTIAL_SIGNATURE_MISMATCH",msg[:160]
    if "not in pinned allowlist" in msg:
        return "CREDENTIAL_AUTHORITY_UNPINNED",msg[:160]
    if "key identity mismatch" in msg:
        return "CREDENTIAL_KEY_MISMATCH",msg[:160]
    if "binding mismatch" in msg:
        return "CREDENTIAL_BINDING_MISMATCH",msg[:160]
    if "not configured" in msg:
        return unconfigured_code,msg[:160]
    if any(s in msg for s in ("fields mismatch","schema or decision","role mismatch","decision",
                              "canonical","whitelist","pair entry","digest","row_count")):
        return "CREDENTIAL_FIELDS_INVALID",msg[:160]
    return "CREDENTIAL_REJECTED",msg[:160]


def _ml_iso_commitments_digest(cred_body):
    return digest({"semantic_digests":cred_body["semantic_digests"],
                   "family_digests":cred_body["family_digests"],
                   "language_text_digests":cred_body["language_text_digests"],
                   "direction_text_digests":cred_body["direction_text_digests"],
                   "row_count":cred_body["row_count"]})


def _ml_subject_from_manifest(m):
    body={k:v for k,v in m.items() if k!="version_id"}
    vid=m.get("version_id") or digest(body)
    require(digest(body)==vid,"view manifest digest mismatch")
    require(m.get("role")=="FIT" and isinstance(m.get("asset"),dict),"FIT view manifest required")
    return {"project":m["project_id"],"version_id":vid,"asset_id":m["asset"]["asset_id"],
            "logical_digest":m["asset"]["logical_digest"],"file_sha256":m["file_sha256"],
            "mapping_digest":m["mapping_digest"],"role":"FIT"}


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
        CREATE TABLE IF NOT EXISTS ml_views(
          project_id TEXT NOT NULL, view_id TEXT NOT NULL, view_revision INTEGER NOT NULL,
          dataset_digest TEXT NOT NULL, role TEXT NOT NULL, direction TEXT NOT NULL,
          view_digest TEXT NOT NULL, version_id TEXT NOT NULL, view_json TEXT NOT NULL,
          manifest_json TEXT NOT NULL, created_at TEXT NOT NULL,
          PRIMARY KEY(project_id, view_id, view_revision),
          UNIQUE(project_id, view_digest), UNIQUE(project_id, version_id),
          CHECK(view_revision>=1));
        CREATE INDEX IF NOT EXISTS ml_views_project_dataset ON ml_views(project_id,dataset_digest);
        CREATE TRIGGER IF NOT EXISTS ml_views_no_update BEFORE UPDATE ON ml_views
          BEGIN SELECT RAISE(ABORT, 'ml_views is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS ml_views_no_delete BEFORE DELETE ON ml_views
          BEGIN SELECT RAISE(ABORT, 'ml_views is immutable'); END;
        CREATE TABLE IF NOT EXISTS ml_partition_ledger(
          project TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL, role TEXT NOT NULL,
          view_digest TEXT NOT NULL, PRIMARY KEY(project,kind,key));
        CREATE INDEX IF NOT EXISTS ml_partition_ledger_role ON ml_partition_ledger(project,role);
        CREATE TRIGGER IF NOT EXISTS ml_partition_ledger_no_update BEFORE UPDATE ON ml_partition_ledger
          BEGIN SELECT RAISE(ABORT, 'ml_partition_ledger is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS ml_partition_ledger_no_delete BEFORE DELETE ON ml_partition_ledger
          BEGIN SELECT RAISE(ABORT, 'ml_partition_ledger is immutable'); END;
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

    # ------------------------------------------------------------------
    # R6 03C multilingual master revisions, views, isolation and admission.
    # Candidate publication never grants admission; FIT training entry and
    # protected isolation entry always re-verify against startup verifiers.
    # ------------------------------------------------------------------

    def _ml_resolve_dataset_rev(self,project_id,dataset_rev):
        _check_project_scope(project_id)
        if isinstance(dataset_rev,DatasetRevision):
            require(dataset_rev.project_id==project_id,"dataset revision project mismatch")
            uid,rnum,dg=dataset_rev.id,dataset_rev.revision,dataset_rev.digest
        elif isinstance(dataset_rev,RevisionRef):
            require(dataset_rev.kind=="dataset" and dataset_rev.project_id==project_id,
                    "dataset RevisionRef project/kind mismatch")
            uid,rnum,dg=dataset_rev.id,dataset_rev.revision,dataset_rev.digest
        elif isinstance(dataset_rev,str):
            require(bool(dataset_rev),"dataset id required")
            return self.get_dataset(project_id,dataset_rev)
        elif type(dataset_rev) is dict:
            d=dataset_rev.get("ref") if type(dataset_rev.get("ref")) is dict else dataset_rev
            require(d.get("kind","dataset")=="dataset","reference kind must be dataset")
            require(d.get("project_id")==project_id,"dataset reference project mismatch")
            uid,rnum,dg=d.get("id"),d.get("revision"),d.get("digest")
            require(isinstance(uid,str) and bool(uid) and type(rnum) is int and _is_sha256(dg),
                    "invalid dataset reference fields")
        else:
            raise ContractError("unsupported datasetRev reference type")
        rev=self.get_dataset(project_id,uid,revision=rnum)
        require(rev.digest==dg,"dataset revision digest mismatch with supplied reference")
        return rev

    def _ml_read_sidecar_records(self,project_id,rev):
        require(isinstance(rev,DatasetRevision) and rev["bad_row_count"]==0,
                "master dataset revision contains bad/unparseable rows")
        files=sorted(rev["files"],key=lambda f:(f.get("shard_index",0),f["file_id"]))
        require(bool(files),"master dataset revision has no files")
        records=[]
        for f in files:
            raw_p=self._blob_path(f["sha256"],".bin")
            require(raw_p.is_file() and not raw_p.is_symlink(),"master raw blob missing")
            require(_sha256_file(raw_p,max_bytes=MAX_BYTES)==f["sha256"],"master raw blob drift")
            side_p=self._blob_path(f["index_sha256"],".rows.jsonl")
            require(side_p.is_file() and not side_p.is_symlink(),"master sidecar missing")
            require(side_p.stat().st_size==f["index_bytes"]
                    and _sha256_file(side_p,max_bytes=MAX_BYTES)==f["index_sha256"],
                    "master sidecar drift")
            with side_p.open("rb") as stream:
                for line in stream:
                    if not line.strip():continue
                    it=loads(line.decode("utf-8"))
                    require(isinstance(it,dict) and it.get("valid") is True and isinstance(it.get("record"),dict),
                            "master sidecar record invalid")
                    records.append(it["record"])
        return records

    def _ml_load_master_units(self,project_id,rev):
        from .translation_corpus import _validate_unit
        records=self._ml_read_sidecar_records(project_id,rev)
        units,seen=[],set()
        for r in records:
            _validate_unit(r)
            sid=r["semantic_id"]
            require(sid not in seen,"duplicate semantic_id in master dataset")
            seen.add(sid)
            units.append(loads(canonical(r).decode()))
        units.sort(key=lambda u:u["semantic_id"])
        return units,digest(units)

    def get_master_units(self,project_id,dataset_rev):
        """Load validated MT-Corpus master units from a DatasetRevision (not FIT admission)."""
        rev=self._ml_resolve_dataset_rev(project_id,dataset_rev)
        units,_=self._ml_load_master_units(project_id,rev)
        return units

    def register_multilingual_master(self,project_id,source,*,dataset_id=None,name="Multilingual master",
                                     license=None,expected_revision=0,request_key=None,metadata=None,
                                     description=None):
        """Register a validated MT-Corpus snapshot as a 03A DatasetRevision.

        Master rows always remain non-admitted (training_admitted False,
        training_authorized False); only derived ViewRefs may seek FIT admission.
        """
        from .translation_corpus import CorpusSnapshot,read_snapshot
        _check_project_scope(project_id)
        def snapshot_units(raw):
            # Independent review (R2 03C P3): malformed user input is a contract error,
            # never an unhandled json/unicode decoder error surfacing as HTTP 500.
            try:
                return read_snapshot(raw).units
            except ContractError:
                raise
            except ValueError as exc:  # json.JSONDecodeError / UnicodeDecodeError
                raise ContractError("malformed master snapshot: "+type(exc).__name__) from exc
        if isinstance(source,CorpusSnapshot):
            units=[loads(x) for x in source.records_json]
        elif isinstance(source,bytes):
            units=snapshot_units(source)
        elif isinstance(source,(str,Path)):
            p=Path(source)
            require(p.is_file() and not p.is_symlink() and p.stat().st_size<=MAX_BYTES,
                    "bounded master JSONL file required")
            units=snapshot_units(p.read_bytes())
        elif type(source) in (list,tuple):
            units=list(source)
        else:
            raise ContractError("unsupported master source type")
        return self._ml_commit_master_revision(
            project_id,units,dataset_id=dataset_id,name=name,license=license,
            expected_revision=expected_revision,request_key=request_key,metadata=metadata,
            description=description,derivation_extra={"derivation_method":"ROOT_IMPORT"})

    def derive_multilingual_master(self,project_id,dataset_rev,additions,*,new_units=(),
                                   rejected_edges=None,expected_revision=_ML_UNSET,request_key=None,
                                   dataset_id=None,name=None,metadata=None,
                                   producer="multilingual-master-derivation",origin="imported",
                                   verifier=None):
        """Derive a new immutable master DatasetRevision adding language fields.

        Old revision rows and previously issued ViewRefs remain byte-identical.
        """
        from .translation_corpus import derive_multilingual_units
        require(verifier is None,"per-call verifier is never accepted")
        base_rev=self._ml_resolve_dataset_rev(project_id,dataset_rev)
        units,_=self._ml_load_master_units(project_id,base_rev)
        derived=derive_multilingual_units(units,additions,new_units=new_units,
                                          rejected_edges=rejected_edges,producer=producer,origin=origin)
        exp=base_rev.revision if expected_revision is _ML_UNSET else expected_revision
        old_lang_map={u["semantic_id"]:set(u["expressions"]) for u in units}
        added_langs=Counter()
        modified=0
        for u in derived:
            delta=set(u["expressions"])-old_lang_map.get(u["semantic_id"],set())
            if delta:modified+=1
            for l in delta:added_langs[l]+=1
        extra={"derivation_method":"ADD_LANGUAGE_FIELDS","base_dataset_digest":base_rev.digest,
               "base_dataset_revision":base_rev.revision,"added_languages":sorted(added_langs),
               "added_language_unit_counts":dict(sorted(added_langs.items())),
               "modified_unit_count":modified}
        return self._ml_commit_master_revision(
            project_id,derived,dataset_id=dataset_id or base_rev.id,name=name or base_rev["name"],
            license=base_rev.get("license"),expected_revision=exp,request_key=request_key,
            metadata=metadata if metadata is not None else base_rev.get("metadata"),
            description=base_rev.get("description"),source_override=base_rev.get("source"),
            derivation_extra=extra)

    append_master_language=derive_multilingual_master
    revise_multilingual_master=derive_multilingual_master

    def _ml_commit_master_revision(self,project_id,units,*,dataset_id=None,name="Master",license=None,
                                   expected_revision=None,request_key=None,metadata=None,
                                   description=None,source_override=None,derivation_extra=None):
        from .translation_corpus import read_snapshot
        _check_project_scope(project_id)
        require(type(units) is list and units,"master units must be a nonempty list")
        units_sorted=sorted(units,key=lambda u:u["semantic_id"])
        payload=b"".join(canonical(u)+b"\n" for u in units_sorted)
        snap=read_snapshot(payload)
        units_valid=snap.units
        master_digest=digest(units_valid)
        uid=dataset_id or ("ml-"+master_digest[:12])
        require(isinstance(uid,str) and _DATASET_UID_RE.fullmatch(uid) is not None,"invalid dataset_id")
        require(isinstance(name,str) and 0<len(name.strip())<=120,"invalid master name")
        if license is not None:
            require(isinstance(license,str) and 0<len(license.strip())<=128,"invalid license")
            license=license.strip()
        if request_key is not None:
            require(isinstance(request_key,str) and request_key==request_key.strip()
                    and 0<len(request_key)<=200,"invalid request_key")
        if expected_revision is not None:
            require(type(expected_revision) is int and expected_revision>=0,"invalid expected_revision")
        meta=_safe_metadata(metadata)

        sha=hashlib.sha256(payload).hexdigest()
        side_items=[{"line":i+1,"line_number":i+1,"index":i,"valid":True,"record":u,"error":None}
                    for i,u in enumerate(units_valid)]
        side_payload=b"".join(canonical(it)+b"\n" for it in side_items)
        index_sha=hashlib.sha256(side_payload).hexdigest()
        self._write_blob(sha,payload,".bin")
        self._write_blob(index_sha,side_payload,".rows.jsonl")

        content_key=digest({"scope":"ML_MASTER_CONTENT","master_digest":master_digest})
        req_payload_digest=digest({"content_key":content_key,"expected_revision":expected_revision,
                                   "dataset_id":uid,"name":name,"metadata":meta})
        languages=sorted({lang for u in units_valid for lang in u["expressions"]})
        field_names=sorted({k for u in units_valid for k in u})
        fields=[{"name":k,"present":sum(1 for u in units_valid if k in u),
                 "string_values":sum(1 for u in units_valid if isinstance(u.get(k),str)),"types":{}}
                for k in field_names]
        dist={"rows":len(units_valid),"valid_rows":len(units_valid),"bad_rows":0,"skipped_blank_lines":0,
              "directions":{},"roles":{},"origins":{},"categorical":{},"lengths":{}}
        master_meta={"schema_version":"1.0.0","master_digest":master_digest,
                     "snapshot_sha256":snap.file_sha256,"unit_count":len(units_valid),
                     "languages":languages,"candidate_only":True,"training_admitted":False,
                     "admission_status":"PENDING_VERIFICATION"}
        if derivation_extra:master_meta.update(derivation_extra)
        source_info=source_override if isinstance(source_override,dict) else {
            "kind":"local","locator":"multilingual-master:"+master_digest,"revision":None}

        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            replay=self._lookup_request(db,project_id,request_key,req_payload_digest)
            if replay is not None:return replay
            dup=db.execute("SELECT record_json FROM dataset_revisions WHERE project_id=? AND id=? "
                           "AND content_key=? ORDER BY revision DESC LIMIT 1",
                           (project_id,uid,content_key)).fetchone()
            if dup is not None:
                existing=_dataset_revision_from_record(loads(dup["record_json"]))
                if request_key is not None:
                    db.execute("INSERT OR IGNORE INTO dataset_requests(project_id,request_key,payload_digest,record_json)"
                               " VALUES(?,?,?,?)",(project_id,request_key,req_payload_digest,
                                                   canonical(existing.to_dict()).decode()))
                return existing
            cur=db.execute("SELECT revision FROM dataset_current WHERE project_id=? AND id=?",
                           (project_id,uid)).fetchone()
            current=cur["revision"] if cur is not None else 0
            if expected_revision is not None and current!=expected_revision:
                raise DatasetImportConflict("dataset current revision does not match expected_revision")
            next_rev=current+1
            prev_digest=None
            if current>0:
                prow=db.execute("SELECT digest FROM dataset_revisions WHERE project_id=? AND id=? AND revision=?",
                                (project_id,uid,current)).fetchone()
                prev_digest=prow["digest"] if prow else None
            rel_name="units.jsonl"
            fid=_file_id_for(rel_name,sha)
            entry={"file_id":fid,"path":rel_name,"format":"jsonl","bytes":len(payload),"sha256":sha,
                   "role":"data","preview_type":"jsonl","previewable":True,
                   "source":{"kind":"local","locator":"multilingual-master","path":rel_name},
                   "row_count":len(units_valid),"valid_rows":len(units_valid),"bad_row_count":0,
                   "shard_index":0}
            fd=FileRef.build(project_id,uid,next_rev,entry).to_dict()
            fd["index_sha256"]=index_sha;fd["index_bytes"]=len(side_payload);fd["fields"]=fields
            blockers=["MULTILINGUAL_MASTER_REQUIRES_VIEW_ADMISSION"]
            manifest_digest=digest({"scope":"DATASET_FILE_MANIFEST","master_digest":master_digest,
                                    "files":[{"path":rel_name,"sha256":sha,"index_sha256":index_sha}]})
            body={
                "schema":DATASET_REVISION_SCHEMA,"record_type":"DATASET_REVISION",
                "project_id":project_id,"kind":"dataset","id":uid,"revision":next_rev,
                "name":name.strip(),"description":description if isinstance(description,str) else None,
                "role":"FIT","schema_type":"multilingual_master",
                "source":source_info,"source_kind":"MULTILINGUAL_MASTER","commit":None,
                "source_revision":None,"requested_revision":None,"preview_digest":None,
                "manifest_digest":manifest_digest,"license":license,
                "license_source":"CALLER_DECLARED" if license else None,
                "license_info":{"value":license,"source":"CALLER_DECLARED" if license else None,"files":[]},
                "license_files":[],"files":[fd],"file_count":1,"total_bytes":len(payload),
                "formats":["jsonl"],"shards":[rel_name],"shard_count":1,"selection":{},
                "rows":len(units_valid),"row_count":len(units_valid),"valid_rows":len(units_valid),
                "valid_row_count":len(units_valid),"bad_row_count":0,"bad_rows":[],"skipped_blank_lines":0,
                "fields":fields,"field_names":field_names,"distribution":dist,"distributions":dist,
                "generation_models":{},"models":[],"prompts":[],"prompt_counts":{},"prompt":None,
                "prompt_version":None,"mapping":{},"metadata":meta,"quality":{"state":"MASTER_CANDIDATE"},
                "base_revision":current if current else None,"previous_digest":prev_digest,
                "state":"REGISTERED","usable":True,"trainable":False,"training_eligible":False,
                "training_blockers":blockers,"data_admission":"BLOCKED","training_authorized":False,
                "runnable":False,"download_authorized":False,"acquisition_policy":"NEVER",
                "multilingual_master":master_meta,
            }
            rev_digest=digest(body)
            ref_dict={"project_id":project_id,"kind":"dataset","id":uid,"revision":next_rev,"digest":rev_digest}
            record={**body,"digest":rev_digest,"ref":ref_dict}
            obj=DatasetRevision(RevisionRef(project_id,"dataset",uid,next_rev,rev_digest),record)
            record_json=canonical(obj.to_dict()).decode()
            created_at=datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO dataset_revisions(project_id,id,revision,name,content_key,digest,record_json,created_at)"
                       " VALUES(?,?,?,?,?,?,?,?)",
                       (project_id,uid,next_rev,obj["name"],content_key,rev_digest,record_json,created_at))
            if current==0:
                db.execute("INSERT INTO dataset_current(project_id,id,revision) VALUES(?,?,?)",
                           (project_id,uid,next_rev))
            else:
                changed=db.execute("UPDATE dataset_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                                   (next_rev,project_id,uid,current)).rowcount
                require(changed==1,"concurrent dataset current pointer update")
            if request_key is not None:
                db.execute("INSERT INTO dataset_requests(project_id,request_key,payload_digest,record_json)"
                           " VALUES(?,?,?,?)",(project_id,request_key,req_payload_digest,record_json))
        rev_dir=Path(self.root)/"revisions"/project_id/f"{uid}-r{next_rev}-{uuid.uuid4().hex[:12]}"
        rev_dir.mkdir(parents=True,exist_ok=False)
        (rev_dir/"revision.json").write_bytes(record_json.encode("utf-8"))
        return obj

    # ---------------- Parquet and ledger internals for ml_views ----------------

    def _ml_write_fit_parquet(self,project_id,asset):
        dest_dir=Path(self.root)/"ml_views"/project_id
        require(not dest_dir.is_symlink(),"invalid ml_views directory")
        dest_dir.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix=".ml-stage-",dir=str(dest_dir)) as tmp:
            staged=Path(tmp)/"data.parquet"
            rec=write_parquet(asset,staged)
            file_sha=rec["file_sha256"]
            require(staged.stat().st_size<=MAX_BYTES,"ml view parquet exceeds size limit")
            final=dest_dir/(file_sha+".parquet")
            require(final.resolve().is_relative_to(Path(self.root).resolve()) and not final.is_symlink(),
                    "invalid parquet destination")
            with staged.open("r+b") as f:
                f.flush();os.fsync(f.fileno())
            try:os.link(staged,final)
            except FileExistsError:
                require(final.is_file() and hash_bytes(final.read_bytes()).hexdigest()==file_sha,
                        "existing parquet content drift")
        rel=final.relative_to(Path(self.root)).as_posix()
        return file_sha,rel

    def _ml_load_fit_asset(self,m):
        from datasets import Dataset
        require(isinstance(m,dict) and m.get("storage")=="PARQUET"
                and isinstance(m.get("parquet_relpath"),str),"FIT parquet manifest required")
        root=Path(self.root).resolve()
        p=root/m["parquet_relpath"]
        require(p.resolve().is_relative_to(root) and not p.is_symlink(),"invalid ml view parquet path")
        require(p.is_file() and p.stat().st_size<=MAX_BYTES,"ml view parquet missing or too large")
        require(hash_bytes(p.read_bytes()).hexdigest()==m["file_sha256"],"ml view parquet file hash drift")
        ds=Dataset.from_parquet(str(p))
        a=m["asset"]
        asset=DirectionalTextAsset(a["project"],a["namespace"],a["kind"],a["role"],a["source_digest"],
                                   tuple(a["parents"]),a["operation_digest"],
                                   tuple(canonical(r).decode() for r in ds))
        require(asset.metadata()==a and ds.features.to_dict()==asset.native().features.to_dict(),
                "ml view parquet logical/schema drift")
        return asset

    @staticmethod
    def _ml_ledger_map(db,project_id):
        return {(r["kind"],r["key"]):r["role"] for r in
                db.execute("SELECT kind,key,role FROM ml_partition_ledger WHERE project=?",
                           (project_id,)).fetchall()}

    @staticmethod
    def _ml_fit_ledger_keys(rows,mapping):
        keys=set()
        for m in mapping:
            keys.add(("SEM",semantic_commitment(m["semantic_id"])))
            keys.add(("FAM",family_commitment(m["family_id"])))
        for r in rows:
            keys.add(("TXT",text_commitment(r["source"])))
            keys.add(("TXT",text_commitment(r["target"])))
        return keys

    @staticmethod
    def _ml_iso_ledger_keys(cred_body):
        keys=set()
        for h in cred_body["semantic_digests"]:keys.add(("SEM",h))
        for h in cred_body["family_digests"]:keys.add(("FAM",h))
        for vals in cred_body["language_text_digests"].values():
            for h in vals:keys.add(("TXT",h))
        for sides in cred_body["direction_text_digests"].values():
            for h in sides["src"]:keys.add(("TXT",h))
            for h in sides["tgt"]:keys.add(("TXT",h))
        return keys

    @staticmethod
    def _ml_ledger_insert(db,project_id,role,keys,view_digest):
        for kind,key in sorted(keys):
            row=db.execute("SELECT role FROM ml_partition_ledger WHERE project=? AND kind=? AND key=?",
                           (project_id,kind,key)).fetchone()
            require(row is None or row["role"]==role,"cross-role partition conflict on ledger insert")
        db.executemany("INSERT OR IGNORE INTO ml_partition_ledger(project,kind,key,role,view_digest)"
                       " VALUES(?,?,?,?,?)",[(project_id,k,v,role,view_digest) for k,v in sorted(keys)])

    def _ml_view_row(self,db,project_id,view_id,revision=None):
        if revision is None:
            return db.execute("SELECT view_json,manifest_json,version_id FROM ml_views "
                              "WHERE project_id=? AND view_id=? ORDER BY view_revision DESC LIMIT 1",
                              (project_id,view_id)).fetchone()
        return db.execute("SELECT view_json,manifest_json,version_id FROM ml_views "
                          "WHERE project_id=? AND view_id=? AND view_revision=?",
                          (project_id,view_id,revision)).fetchone()

    def _ml_find_matching_view(self,db,project_id,view_id,vf):
        rows=db.execute("SELECT view_json,manifest_json,version_id FROM ml_views "
                        "WHERE project_id=? AND view_id=? ORDER BY view_revision",
                        (project_id,view_id)).fetchall()
        for row in rows:
            vr=ViewRef.from_dict(loads(row["view_json"]))
            b=vr.body();b.pop("revision",None)
            c=dict(vf);c.pop("revision",None)
            if b==c:
                m=loads(row["manifest_json"])
                require(digest(m)==row["version_id"],"stored view manifest digest drift")
                return vr,m,row["version_id"]
        return None

    def _ml_insert_view_row(self,db,project_id,vr,m,version_id):
        require(digest(m)==version_id,"manifest digest mismatch on insert")
        created_at=datetime.now(timezone.utc).isoformat()
        db.execute("INSERT INTO ml_views(project_id,view_id,view_revision,dataset_digest,role,direction,"
                   "view_digest,version_id,view_json,manifest_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (project_id,vr.id,vr.revision,vr.dataset_digest,vr.role,vr.direction,vr.digest,
                    version_id,canonical(vr.to_dict()).decode(),canonical(m).decode(),created_at))

    def _ml_manifest_base(self,vr,mapping_digest_value,spec,master_digest,view_name,namespace_value,
                          history_summary=None):
        return {
            "schema":_ML_MANIFEST_SCHEMA,"version":"ml-view-manifest-v1",
            "project_id":vr.project_id,"view_id":vr.id,"view_revision":vr.revision,
            "view_ref":vr.to_dict(),"view_digest":vr.digest,
            "dataset_id":vr.dataset_id,"dataset_revision":vr.dataset_revision,
            "dataset_digest":vr.dataset_digest,"role":vr.role,"direction":vr.direction,
            "domain":vr.domain,"sampling":_json_copy(vr.sampling),"partition":vr.partition,
            "partition_digest":vr.partition_digest,"mapping_digest":mapping_digest_value,
            "family_namespace":spec.family_namespace,"namespace":namespace_value,"view_name":view_name,
            "projection_spec":spec.canonical_dict(),"spec_digest":spec.spec_digest,
            "master_digest":master_digest,"quality_policy_version":QUALITY_POLICY_VERSION,
            "cross_snapshot_history":history_summary,
            "training_authorized":False,"data_admission":"UNKNOWN",
        }

    # ---------------- Public 03C projection, verification, loading API ----------------

    @staticmethod
    def _ml_pick_dir_cred(single,per_dir,direction,*,multi):
        if per_dir is not None:
            if type(per_dir) is dict:
                if "signature" in per_dir:
                    return per_dir
                return per_dir.get(direction)
            if type(per_dir) in (list,tuple):
                for item in per_dir:
                    if isinstance(item,dict) and item.get("direction")==direction:
                        return item
                return None
            raise ContractError("credentials must be mapping or sequence")
        if single is None:return None
        require(type(single) is dict,"credential must be mapping")
        if "signature" in single:
            if not multi or single.get("direction") in (None,direction):return single
            if single.get("schema")!=ISOLATION_CREDENTIAL_SCHEMA:return single
            return None

    @staticmethod
    def _ml_default_view_id(seed_obj):
        return "v"+digest(seed_obj)[:23]

    def project_multilingual_view(self,project_id,dataset_rev,projection,role,*,
                                  credential=None,credentials=None,
                                  isolation_credential=None,protected_credentials=None,
                                  view_id=None,view_name=None,sampling=None,domain=None,
                                  partition=None,family_namespace=None,role_splits=None,
                                  semantic_ids=None,allow_loanwords=None,
                                  namespace="engineering_fixture",history=None,persist=True,
                                  verifier=None):
        """Project ``datasetRev + projection + role`` into ``ViewRef(s) + Admission``.

        - Isolates by semantic_id, family_id and cross-role text commitments BEFORE
          directional projection; never infers reverse or pivot edges.
        - FIT views persist candidate Parquet + mapping metadata (candidate-only)
          and are admitted only by startup-verified external FIT HMAC credentials.
          Without credentials Admission is PENDING/REJECTED with reasons.
        - Protected roles never read sidecars, parquet or master body text here:
          they only verify signed isolation credentials and commitment ledgers.
        - Never accepts a per-call ``verifier``.
        """
        require(verifier is None,"per-call admission verifier is never accepted; bind at startup")
        _check_project_scope(project_id)
        require(role in ROLES,"invalid role")
        require(type(persist) is bool,"persist must be bool")
        _identity_namespace(namespace)
        require(view_id is None or (isinstance(view_id,str) and _ML_PROJ_ID_RE.fullmatch(view_id)),
                "invalid view_id")

        spec=coerce_projection_spec(projection,role=role,domain=domain,sampling=sampling,
                                    partition=partition,view_name=view_name,role_splits=role_splits,
                                    semantic_ids=semantic_ids,family_namespace=family_namespace,
                                    allow_loanwords=allow_loanwords,history=history)
        require(view_id is None or len(spec.directions)==1,
                "explicit view_id is only supported for single-direction projection")
        rev=self._ml_resolve_dataset_rev(project_id,dataset_rev)
        multi=len(spec.directions)>1
        view_refs,admissions,gaps,manifests={},{},{},{}
        direction_rows,direction_mappings={},{}
        all_q_rej=[]
        quality_by_d={}

        if role in PROTECTED_ROLES:
            # NEVER load master sidecars, raw blobs or parquet for protected roles.
            for d in spec.directions:
                cred_d=self._ml_pick_dir_cred(isolation_credential,None,d,multi=multi)
                default_part=",".join((spec.role_splits or DEFAULT_ROLE_SPLITS)[role])
                part_label=spec.partition or (
                    cred_d.get("partition") if isinstance(cred_d,dict) and isinstance(cred_d.get("partition"),str)
                    and cred_d.get("partition").strip() else default_part)
                dom_label=(spec.domain if spec.domain!="*" else (
                    cred_d.get("domain") if isinstance(cred_d,dict) and isinstance(cred_d.get("domain"),str)
                    and cred_d.get("domain").strip() else "*"))
                part_digest=ml_partition_digest(role,part_label)
                md_cand=(cred_d.get("mapping_digest") if isinstance(cred_d,dict)
                         and _is_sha256(cred_d.get("mapping_digest")) else digest("invalid-iso-mapping"))
                vf={"project_id":project_id,"kind":"dataset_view","id":None,"dataset_id":rev.id,
                    "dataset_revision":rev.revision,"dataset_digest":rev.digest,"direction":d,
                    "domain":dom_label,"role":role,"sampling":spec.sampling,"partition":part_label,
                    "partition_digest":part_digest,"mapping_digest":md_cand}
                vid_str=view_id or self._ml_default_view_id({**{k:v for k,v in vf.items() if k!="id"},
                                                             "family_namespace":spec.family_namespace})
                vf["id"]=vid_str
                expected={"project":project_id,"role":role,"direction":d,"dataset_digest":rev.digest,
                          "mapping_digest":md_cand,"partition":part_label,"domain":dom_label}
                pre_adm,cred_body=self._ml_evaluate_protected(
                    project_id,role=role,direction=d,dataset_digest=rev.digest,projection_digest=spec.spec_digest,
                    expected=expected,cred=cred_d)
                if not pre_adm.admitted or not isinstance(cred_body,dict):
                    codes=list(pre_adm.reasons) or ["ISOLATION_REJECTED"]
                    if not codes:codes=["ISOLATION_REJECTED"]
                    pre_adm=_ml_quick_admission(project_id,role,dataset_digest=rev.digest,
                                                projection_digest=spec.spec_digest,directions=(d,),
                                                reasons=codes)
                    admissions[d]=pre_adm
                    gaps[d]={"direction":d,"reason":codes[0],"reasons":codes,"missing_languages":[],
                             "detail":"protected isolation credential verification failed; body not read"}
                    continue
                if not persist:
                    vr=ViewRef.create(**vf,revision=1)
                    m_tmp=self._ml_manifest_base(vr,md_cand,spec,None,spec.view_name,namespace)
                    m_tmp.update(self._ml_protected_manifest_fields(cred_body))
                    manifests[d]={**m_tmp,"version_id":digest(m_tmp)}
                    view_refs[d]=vr
                    admissions[d]=Admission.create(
                        project_id=project_id,role=role,dataset_digest=rev.digest,
                        projection_digest=spec.spec_digest,directions=(d,),view_digests=(vr.digest,),
                        admitted=True,checks={**pre_adm.checks,"persisted":False})
                    continue
                with self._db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    found=self._ml_find_matching_view(db,project_id,vid_str,vf)
                    if found is not None:
                        vr,m,version_id=found
                    else:
                        row=db.execute("SELECT COALESCE(MAX(view_revision),0) AS m FROM ml_views "
                                       "WHERE project_id=? AND view_id=?",(project_id,vid_str)).fetchone()
                        vr=ViewRef.create(**vf,revision=row["m"]+1)
                        m=self._ml_manifest_base(vr,md_cand,spec,None,spec.view_name,namespace)
                        m.update(self._ml_protected_manifest_fields(cred_body))
                        version_id=digest(m)
                        self._ml_insert_view_row(db,project_id,vr,m,version_id)
                    self._ml_ledger_insert(db,project_id,role,self._ml_iso_ledger_keys(cred_body),vr.digest)
                adm_d=self.verify_view_admission(project_id,vr,isolation_credential=cred_d)
                if not adm_d.admitted:
                    view_refs.pop(d,None)
                    admissions[d]=adm_d
                    manifests[d]={**m,"version_id":version_id}
                    gaps[d]={"direction":d,"reason":(adm_d.reasons[0] if adm_d.reasons else "ISOLATION_REJECTED"),
                             "reasons":list(adm_d.reasons),
                             "missing_languages":[],"detail":"protected isolation failed at commit"}
                    continue
                view_refs[d]=vr
                admissions[d]=adm_d
                manifests[d]={**m,"version_id":version_id}
            isolation_summary={
                "mode":"PROTECTED_COMMITMENTS_ONLY_NO_BODY_READ",
                "expected_directions":list(spec.directions),
                "verified_directions":[d for d in spec.directions if d in view_refs],
                "excluded_count":len(spec.directions)-len(view_refs),
                "sealed_body_read":False,"includes_reference_text":False,"includes_row_data":False,
                "training_authorized":False,
            }
            return self._ml_assemble_result(
                project_id,role,rev,spec,view_refs,admissions,gaps,manifests,
                direction_rows,direction_mappings,[],isolation_summary,quality_by_d)

        # FIT branch: master body load is permitted (candidate master records).
        from .translation_corpus import project_multilingual_units
        units,master_digest=self._ml_load_master_units(project_id,rev)
        out=project_multilingual_units(units,spec=spec,role="FIT",project=project_id,
                                       namespace=namespace,master_digest=master_digest)
        with self._db() as db:
            ledger_map=self._ml_ledger_map(db,project_id)
        ledger_excluded_total=0
        for d,dir_out in out["directions"].items():
            rows,plain_rows,mapping_list=dir_out["rows"],dir_out["plain_rows"],dir_out["mapping"]
            if not rows:continue
            keep=[]
            for idx,(r,m_entry) in enumerate(zip(rows,mapping_list)):
                keys={("SEM",semantic_commitment(m_entry["semantic_id"])),
                      ("FAM",family_commitment(m_entry["family_id"])),
                      ("TXT",text_commitment(r["source"])),("TXT",text_commitment(r["target"]))}
                if not any(k in ledger_map and ledger_map[k]!="FIT" for k in keys):
                    keep.append(idx)
            ledger_excluded_total+=len(rows)-len(keep)
            if len(keep)!=len(rows):
                dir_out["rows"]=[rows[i] for i in keep]
                dir_out["plain_rows"]=[plain_rows[i] for i in keep]
                dir_out["mapping"]=[mapping_list[i] for i in keep]
                mapping_list=dir_out["mapping"]
                diag=dir_out["diag"]
                diag["rows_count"]=len(keep)
                diag["mapping_digest"]=mapping_digest(mapping_list) if mapping_list else digest([])
                diag["semantic_count"]=len({m["semantic_id"] for m in mapping_list})
                diag["family_count"]=len({m["family_id"] for m in mapping_list})
                diag["mapping_family_id_count"]=diag["family_count"]
                diag["scenario_group_count"]=len({r["group"] for r in dir_out["plain_rows"]})
                diag["available"]=bool(keep)
                diag["status"]="AVAILABLE" if keep else "MISSING"
                diag["text_candidate_supported"]=bool(keep)
                if not keep:
                    diag["gap"]={"direction":d,"reason":"CROSS_ROLE_ISOLATION_EXCLUDED",
                                 "missing_languages":[],
                                 "detail":"all candidates overlap non-FIT durable partition ledger"}
        iso_summary=dict(out["isolation_summary"])
        iso_summary["durable_ledger_excluded_count"]=ledger_excluded_total
        all_q_rej=list(out["quality_rejections"])
        global_fit_reasons=list(out["global_reasons"])

        for d in spec.directions:
            dir_out=out["directions"][d]
            diag=dir_out["diag"]
            quality_by_d[d]=diag["quality_rejected_count"]
            rows,mapping_list=dir_out["rows"],dir_out["mapping"]
            if not diag["available"] or not rows:
                gap=diag["gap"] or {"direction":d,"reason":"MISSING_ALIGNMENT","missing_languages":[],
                                    "detail":"direction unavailable after isolation and quality checks"}
                reasons=list(dict.fromkeys([gap["reason"],*gap.get("quality_reasons",[]),*global_fit_reasons]))
                adm_d=_ml_quick_admission(project_id,role,dataset_digest=rev.digest,
                                          projection_digest=spec.spec_digest,directions=(d,),
                                          reasons=reasons,decision="REJECTED")
                admissions[d]=adm_d
                gaps[d]=gap
                continue

            asset=self._ml_build_directional_asset(project_id,namespace,master_digest,d,spec,rows,mapping_list)
            md=mapping_digest(mapping_list)
            part_label=out["partition"];part_digest=out["partition_digest"]
            vf={"project_id":project_id,"kind":"dataset_view","id":None,"dataset_id":rev.id,
                "dataset_revision":rev.revision,"dataset_digest":rev.digest,"direction":d,
                "domain":spec.domain,"role":"FIT","sampling":spec.sampling,"partition":part_label,
                "partition_digest":part_digest,"mapping_digest":md}
            vid_str=view_id or self._ml_default_view_id({**{k:v for k,v in vf.items() if k!="id"},
                                                         "family_namespace":spec.family_namespace,
                                                         "view_name":spec.view_name})
            vf["id"]=vid_str
            if not persist:
                vr=ViewRef.create(**vf,revision=1)
                m_tmp=self._ml_manifest_base(vr,md,spec,master_digest,spec.view_name,namespace,
                                             history_summary=out["history_summary"])
                m_tmp.update(self._ml_fit_manifest_fields(asset,mapping_list,rows,diag,None,None,"MEMORY_PREVIEW"))
                m_tmp["mapping_digest"]=md
                manifests[d]={**m_tmp,"version_id":digest(m_tmp)}
                view_refs[d]=vr
                reasons=list(dict.fromkeys(["VIEW_NOT_PERSISTED",*(["FIT_CREDENTIAL_MISSING"] if credential is None and credentials is None else [])]))
                admissions[d]=_ml_quick_admission(project_id,role,dataset_digest=rev.digest,
                                                  projection_digest=spec.spec_digest,directions=(d,),
                                                  reasons=reasons,view_digests=(vr.digest,),
                                                  decision="PENDING" if reasons==["FIT_CREDENTIAL_MISSING"] else "REJECTED")
                direction_rows[d]=rows
                direction_mappings[d]=mapping_list
                continue
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                found=self._ml_find_matching_view(db,project_id,vid_str,vf)
                if found is not None:
                    vr,m,version_id=found
                else:
                    row=db.execute("SELECT COALESCE(MAX(view_revision),0) AS m FROM ml_views "
                                   "WHERE project_id=? AND view_id=?",(project_id,vid_str)).fetchone()
                    vr=ViewRef.create(**vf,revision=row["m"]+1)
                    file_sha,pq_rel=self._ml_write_fit_parquet(project_id,asset)
                    m=self._ml_manifest_base(vr,md,spec,master_digest,spec.view_name,namespace,
                                             history_summary=out["history_summary"])
                    m.update(self._ml_fit_manifest_fields(asset,mapping_list,rows,diag,file_sha,pq_rel,"PARQUET"))
                    m["mapping_digest"]=md
                    version_id=digest(m)
                    self._ml_insert_view_row(db,project_id,vr,m,version_id)
                self._ml_ledger_insert(db,project_id,"FIT",
                                       self._ml_fit_ledger_keys(asset.rows,m["mapping"]),
                                       vr.digest)
            # Re-load exact stored rows so result reflects committed candidate rows.
            stored_asset=self._ml_load_fit_asset(m)
            cred_d=self._ml_pick_dir_cred(credential,credentials,d,multi=multi)
            adm_d=self.verify_multilingual_training_admission(
                project_id,vr,credential=cred_d,protected_credentials=protected_credentials)
            view_refs[d]=vr
            admissions[d]=adm_d
            manifests[d]={**m,"version_id":version_id}
            direction_rows[d]=stored_asset.rows
            direction_mappings[d]=m["mapping"]

        return self._ml_assemble_result(
            project_id,role,rev,spec,view_refs,admissions,gaps,manifests,
            direction_rows,direction_mappings,all_q_rej,iso_summary,quality_by_d)

    project_view=project_multilingual_view
    build_multilingual_view=project_multilingual_view

    @staticmethod
    def _ml_protected_manifest_fields(cred_body):
        return {"storage":"METADATA_ONLY","row_count":cred_body["row_count"],
                "isolation_commitments_digest":_ml_iso_commitments_digest(cred_body),
                "semantic_commitment_count":len(cred_body["semantic_digests"]),
                "family_commitment_count":len(cred_body["family_digests"]),
                "asset":None,"asset_id":None,"file_sha256":None,"mapping":None,
                "includes_reference_text":False,"includes_row_data":False,"sealed_body_read":False}

    def _ml_build_directional_asset(self,project_id,namespace_value,master_digest,d,spec,rows,mapping_list):
        op_digest=digest({"method":"ml_multilingual_view_projection_v1","spec_digest":spec.spec_digest,
                          "direction":d,"master_digest":master_digest,
                          "mapping_digest":mapping_digest(mapping_list)})
        return DirectionalTextAsset(project_id,namespace_value,"translation","FIT",master_digest,(),
                                    op_digest,tuple(canonical(r).decode() for r in rows))

    @staticmethod
    def _ml_fit_manifest_fields(asset,mapping_list,rows,diag,file_sha,pq_rel,storage):
        out={"storage":storage,"asset":asset.metadata(),"file_sha256":file_sha,
             "mapping":mapping_list,"rows_digest":digest(rows),
             "plain_rows_digest":digest([{k:v for k,v in r.items() if k!="ancestor_families"} for r in rows]),
             "projection_id":diag.get("projection_id"),"row_count":len(rows),
             "quality_rejected_count":diag.get("quality_rejected_count",0),
             "quality_rejection_codes":list(diag.get("quality_rejection_codes",[])),
             "sealed_body_read":False,"fit_master_body_read":True}
        if pq_rel is not None:out["parquet_relpath"]=pq_rel
        return out

    def _ml_assemble_result(self,project_id,role,rev,spec,view_refs,admissions,gaps,manifests,
                            direction_rows,direction_mappings,quality_rejections,
                            isolation_summary,quality_by_d):
        from .translation_corpus import ML_COVERAGE_SCHEMA
        by_d={}
        for d in spec.directions:
            if d in view_refs:
                vr=view_refs[d]
                m=manifests[d]
                maps=direction_mappings.get(d,[])
                by_d[d]={"direction":d,"status":("AVAILABLE" if role=="FIT" else "ISOLATION_VERIFIED"),
                         "available":True,"rows":m.get("row_count",0),"rows_count":m.get("row_count",0),
                         "semantic_count":len({x["semantic_id"] for x in maps}) if maps else None,
                         "family_count":len({x["family_id"] for x in maps}) if maps else None,
                         "mapping_digest":vr.mapping_digest,
                         "quality_rejected_count":quality_by_d.get(d,0),
                         "projection_id":m.get("projection_id"),"view_digest":vr.digest,
                         "gap":None}
            else:
                by_d[d]={"direction":d,"status":"MISSING","available":False,"rows":0,"rows_count":0,
                         "semantic_count":0,"family_count":0,
                         "mapping_digest":digest([]),"quality_rejected_count":quality_by_d.get(d,0),
                         "projection_id":None,"view_digest":None,"gap":gaps.get(d)}
        present=[d for d in spec.directions if d in view_refs]
        missing=[d for d in spec.directions if d not in view_refs]
        sem_all={x["semantic_id"] for mp in direction_mappings.values() for x in mp}
        fam_all={x["family_id"] for mp in direction_mappings.values() for x in mp}
        cov_body={"schema":ML_COVERAGE_SCHEMA,"project_id":project_id,"dataset_digest":rev.digest,
                  "role":role,"family_namespace":spec.family_namespace,
                  "expected_directions":list(spec.directions),"present_directions":present,
                  "missing_directions":missing,"present_count":len(present),
                  "missing_count":len(missing),"complete":not missing,"by_direction":by_d,
                  "totals":{"rows":sum(by_d[d]["rows_count"] for d in spec.directions),
                            "distinct_semantic_ids":(len(sem_all) if role=="FIT" else None),
                            "distinct_family_ids":(len(fam_all) if role=="FIT" else None),
                            "quality_rejected":len(quality_rejections)},
                  "data_admission":"UNKNOWN","training_authorized":False}
        coverage={**cov_body,"coverage_digest":digest(cov_body)}
        if len(spec.directions)==1:
            agg_adm=admissions[spec.directions[0]]
        else:
            all_ok=bool(spec.directions) and all(admissions[d].admitted for d in spec.directions)
            reasons=[]
            if not all_ok:
                for d in spec.directions:
                    for r in admissions[d].reasons:
                        if r not in reasons:reasons.append(r)
            vds=tuple(view_refs[d].digest for d in spec.directions if d in view_refs)
            agg_adm=Admission.create(
                project_id=project_id,role=role,dataset_digest=rev.digest,
                projection_digest=spec.spec_digest,directions=spec.directions,view_digests=vds,
                admitted=all_ok,reasons=reasons,
                reason_details=[{"code":c,"detail":"aggregate per-direction admission reason"} for c in reasons],
                checks={"direction_count":len(spec.directions),"admitted_direction_count":sum(
                    1 for d in spec.directions if admissions[d].admitted),
                        "sealed_body_read":False,"training_authorized":False})
        return MultilingualViewResult(
            project_id=project_id,role=role,dataset_digest=rev.digest,directions=spec.directions,
            view_refs=view_refs,admissions=admissions,admission=agg_adm,gaps=gaps,coverage=coverage,
            quality_rejections=tuple(quality_rejections),isolation_summary=isolation_summary,
            manifests=manifests,direction_rows=direction_rows,direction_mappings=direction_mappings)

    def get_view_ref(self,project_id,view_id,revision=None,*,required=True):
        _check_project_scope(project_id)
        require(isinstance(view_id,str) and bool(view_id),"view_id required")
        if revision is not None:require(type(revision) is int and revision>=1,"invalid view revision")
        with self._db() as db:
            row=self._ml_view_row(db,project_id,view_id,revision)
        if row is None:
            if required:raise KeyError("ml view not found")
            return None
        return ViewRef.from_dict(loads(row["view_json"]))

    def _ml_lookup_stored_view(self,project_id,vr):
        with self._db() as db:
            row=self._ml_view_row(db,project_id,vr.id,vr.revision)
        if row is None:return None,None,"VIEW_NOT_FOUND"
        m=loads(row["manifest_json"])
        if digest(m)!=row["version_id"]:return None,None,"VIEW_MANIFEST_DRIFT"
        if m.get("view_digest")!=vr.digest or loads(row["view_json"])!=vr.to_dict():
            return m,row["version_id"],"VIEW_DIGEST_MISMATCH"
        return m,row["version_id"],None

    def get_view_manifest(self,project_id,view_ref_or_id,revision=None):
        _check_project_scope(project_id)
        expected_vd=None
        if isinstance(view_ref_or_id,ViewRef):
            view_id,rev_num=view_ref_or_id.id,view_ref_or_id.revision
            expected_vd=view_ref_or_id.digest
        elif type(view_ref_or_id) is dict:
            view_id=view_ref_or_id.get("id") or view_ref_or_id.get("view_id")
            rev_num=view_ref_or_id.get("revision",revision)
            if _is_sha256(view_ref_or_id.get("digest")):
                expected_vd=view_ref_or_id["digest"]
        else:
            view_id,rev_num=view_ref_or_id,revision
        require(isinstance(view_id,str) and bool(view_id),"view_id required")
        with self._db() as db:
            row=self._ml_view_row(db,project_id,view_id,rev_num)
        require(row is not None,"ml view not found")
        m=loads(row["manifest_json"])
        require(digest(m)==row["version_id"],"ml view manifest drift")
        if expected_vd is not None:
            require(m.get("view_digest")==expected_vd and loads(row["view_json"])["digest"]==expected_vd,
                    "view digest mismatch")
        return {**m,"version_id":row["version_id"]}

    def _ml_resolve_view_ref_input(self,project_id,view_ref):
        """Accept ViewRef, full ViewRef dict, RevisionRef or 5-field ref dict.

        Returns ``(stored_or_given_vr_or_None, error_code_or_None)``. Never reads
        sidecar/parquet bodies (only SQLite ml_views metadata rows).
        """
        if isinstance(view_ref,ViewRef):
            return view_ref,None
        if isinstance(view_ref,RevisionRef):
            require(view_ref.kind in ("dataset_view","view"),"reference kind is not a view")
            if view_ref.project_id!=project_id:return None,"PROJECT_SCOPE_MISMATCH"
            vd,vid,rnum=view_ref.digest,view_ref.id,view_ref.revision
        elif type(view_ref) is dict:
            if "sampling" in view_ref:
                return ViewRef.from_dict(view_ref),None
            if not {"id","revision","digest"}<=set(view_ref):
                raise ContractError("invalid view reference dict fields")
            if view_ref.get("kind") is not None:
                require(view_ref.get("kind") in ("dataset_view","view"),"reference kind is not a view")
            if view_ref.get("project_id") is not None and view_ref["project_id"]!=project_id:
                return None,"PROJECT_SCOPE_MISMATCH"
            vid,rnum,vd=view_ref["id"],view_ref["revision"],view_ref["digest"]
            require(isinstance(vid,str) and type(rnum) is int and _is_sha256(vd),"invalid view ref fields")
        else:
            raise ContractError("ViewRef, ViewRef dict or view RevisionRef required")
        with self._db() as db:
            row=self._ml_view_row(db,project_id,vid,rnum)
        if row is None:return None,"VIEW_NOT_FOUND"
        stored=ViewRef.from_dict(loads(row["view_json"]))
        if stored.digest!=vd:return stored,"VIEW_DIGEST_MISMATCH"
        return stored,None

    def get_view_admission_subject(self,project_id,view_ref_or_id,revision=None):
        """Return exact ``TrainingAdmissionVerifier.issue`` kwargs for an external signer."""
        m=self.get_view_manifest(project_id,view_ref_or_id,revision)
        return _ml_subject_from_manifest(m)

    view_admission_subject=get_view_admission_subject

    def _ml_verify_fit_core(self,project_id,vr,m,version_id,*,credential=None,mapping=None,
                            protected_credentials=None):
        from .translation_corpus import check_multilingual_candidate,mapping_digest
        codes,details=[],[]

        def add(code,detail,**extra):
            if code not in codes:codes.append(code)
            e={"code":code,"detail":detail,"direction":vr.direction}
            e.update(extra);details.append(e)

        checks={"hmac_verified":False,"parquet_verified":False,"mapping_verified":False,
                "master_verified":False,"quality_verified":False,"ledger_clean":False,
                "isolation_checked":False,"sealed_body_read":False,"training_authorized":False}

        def finish():
            admitted=not codes
            return Admission.create(
                project_id=project_id,role="FIT",dataset_digest=vr.dataset_digest,
                projection_digest=m["spec_digest"],directions=(vr.direction,),
                view_digests=(vr.digest,),admitted=admitted,reasons=codes,reason_details=details,
                checks=checks,authority=(cred_body["authority"] if cred_body else None),
                credential_id=(cred_body["credential_id"] if cred_body else None))

        cred_body=None
        if m.get("quality_policy_version")!=QUALITY_POLICY_VERSION:
            add("QUALITY_POLICY_CHANGED","view quality policy version differs from verifier policy")
        verifier=getattr(self,"_admission_verifier",None)
        if not isinstance(verifier,TrainingAdmissionVerifier):
            add("FIT_VERIFIER_NOT_CONFIGURED","startup training admission verifier is not configured")
            return finish()
        if credential is None:
            add("FIT_CREDENTIAL_MISSING","external FIT admission credential required")
        else:
            expected={"project":project_id,"role":"FIT","version_id":version_id,
                      "manifest_sha256":version_id,"asset_id":m["asset"]["asset_id"],
                      "logical_digest":m["asset"]["logical_digest"],
                      "file_sha256":m["file_sha256"],"mapping_digest":m["mapping_digest"]}
            try:
                cred_body=verifier.verify(credential,expected=expected)
                checks["hmac_verified"]=True
            except ContractError as exc:
                code,msg=_map_credential_error(exc,unconfigured_code="FIT_VERIFIER_NOT_CONFIGURED")
                add(code,msg)

        asset=None
        try:
            asset=self._ml_load_fit_asset(m)
            checks["parquet_verified"]=True
        except Exception as exc:
            pq_rel=m.get("parquet_relpath") or ""
            missing=not (Path(self.root)/pq_rel).is_file() if pq_rel else True
            detail=(str(exc)[:140] if isinstance(exc,ContractError) else type(exc).__name__)
            add("PHYSICAL_PARQUET_MISSING" if missing else "PHYSICAL_PARQUET_DRIFT",
                "physical FIT parquet verification failed: "+detail)

        mapping_list=m.get("mapping")
        md_ok=True
        try:
            stored_md=mapping_digest(mapping_list)
            if stored_md!=m["mapping_digest"] or stored_md!=vr.mapping_digest:
                md_ok=False
        except Exception:
            md_ok=False
        if mapping is not None:
            try:
                caller_md=mapping_digest(mapping)
            except Exception:
                caller_md=None
            if caller_md!=m["mapping_digest"] or caller_md is None:
                add("MAPPING_DIGEST_MISMATCH","caller-supplied mapping digest mismatch")
                md_ok=False
            elif mapping!=mapping_list:
                add("MAPPING_DIGEST_MISMATCH","caller-supplied mapping entries mismatch stored manifest")
                md_ok=False
        if not md_ok:
            add("MAPPING_DIGEST_MISMATCH","stored mapping digest mismatch")
        else:
            checks["mapping_verified"]=True

        units=None;master_digest=m.get("master_digest")
        try:
            rev=self.get_dataset(project_id,vr.dataset_id,revision=vr.dataset_revision)
            require(rev.digest==vr.dataset_digest,"dataset revision digest mismatch")
            units,loaded_md=self._ml_load_master_units(project_id,rev)
            require(loaded_md==master_digest,"master content digest mismatch with view manifest")
            mm=rev.get("multilingual_master") or {}
            if isinstance(mm,dict) and mm.get("master_digest") is not None:
                require(mm["master_digest"]==master_digest,"dataset revision master metadata mismatch")
            checks["master_verified"]=True
        except Exception as exc:
            detail=(str(exc)[:140] if isinstance(exc,ContractError) else type(exc).__name__)
            add("MASTER_OR_DATASET_BINDING_MISMATCH","bound master dataset re-verification failed: "+detail)

        try:
            spec=ProjectionSpec.from_canonical_dict(m["projection_spec"])
            require(spec.spec_digest==m["spec_digest"],"projection spec digest mismatch")
        except ContractError as exc:
            add("PROJECTION_SPEC_DRIFT",str(exc)[:140])
            return finish()

        h_info=m.get("cross_snapshot_history")
        if not isinstance(h_info,dict) or h_info.get("status")=="CONFLICT":
            add("CROSS_SNAPSHOT_HISTORY_CONFLICT","cross-snapshot history conflict recorded on view")
        elif h_info.get("status")=="CONSISTENT" and checks["master_verified"]:
            hs=set(h_info.get("snapshot_sha256") or [])
            cur_raw=b"".join(canonical(u)+b"\n" for u in units)
            if not set(spec.history_sha256)<=hs or hash_bytes(cur_raw).hexdigest() not in hs:
                add("CROSS_SNAPSHOT_HISTORY_CONFLICT","history snapshot hashes do not match bound master/history")

        if asset is not None and checks["master_verified"] and isinstance(mapping_list,list):
            try:
                rcodes,rdetails,exp=check_multilingual_candidate(
                    asset.rows,mapping_list,units=units,spec=spec,direction=vr.direction,
                    project=project_id,namespace=m["namespace"],master_digest=master_digest,role="FIT")
                for c in rcodes:
                    if c not in codes:codes.append(c)
                details.extend(rdetails)
                if exp is not None and asset.rows==exp["rows"] and "QUALITY_CHECK_FAILED" not in rcodes:
                    checks["quality_verified"]=True
                checks["mapping_verified"]=checks["mapping_verified"] and not any(
                    c.startswith("MAPPING") for c in rcodes)
            except ContractError as exc:
                add("PROJECTION_SPEC_DRIFT",str(exc)[:140])

        if cred_body is not None and "pairs" in cred_body:
            approved={tuple(p) for p in cred_body["pairs"]}
            if not isinstance(mapping_list,list) or not mapping_list or not all(
                    (x["semantic_id"],x["src"],x["tgt"]) in approved for x in mapping_list):
                add("PAIR_NOT_IN_CREDENTIAL_WHITELIST","projected pair not covered by credential whitelist")

        if cred_body is not None:
            auth_cf=cred_body["authority"].strip().casefold()
            gen_producers=set()
            if units:
                gen_producers={e["producer"].strip().casefold() for u in units
                               for exprs in u["expressions"].values() for e in exprs}
            if auth_cf in gen_producers or auth_cf in {"self","candidate","self-signed","self_sign"}:
                add("SELF_SIGNED_ADMISSION_FORBIDDEN","admission issuer matches candidate generator or self label")

        if asset is not None:
            keys=self._ml_fit_ledger_keys(asset.rows,mapping_list if isinstance(mapping_list,list) else [])
            with self._db() as db:
                ledger_map=self._ml_ledger_map(db,project_id)
            missing_k=[k for k in keys if k not in ledger_map]
            conflict_k=[(k,ledger_map[k]) for k in keys if k in ledger_map and ledger_map[k]!="FIT"]
            if missing_k:
                add("MISSING_PARTITION_LEDGER_ENTRY","FIT keys absent from durable partition ledger",count=len(missing_k))
            if conflict_k:
                add("CROSS_ROLE_LEDGER_CONFLICT","FIT keys owned by another role in durable ledger",count=len(conflict_k))
                kinds={k[0] for k,_ in conflict_k}
                if "SEM" in kinds:add("CROSS_ROLE_SEMANTIC_CONFLICT","semantic_id shared with non-FIT role")
                if "FAM" in kinds:add("CROSS_ROLE_FAMILY_CONFLICT","family_id shared with non-FIT role")
                if "TXT" in kinds:add("CROSS_ROLE_TEXT_LEAKAGE","normalized text shared with non-FIT role")
            checks["ledger_clean"]=not missing_k and not conflict_k

        if protected_credentials is not None:
            pcs=[protected_credentials] if type(protected_credentials) is dict else protected_credentials
            if type(pcs) not in (list,tuple):
                add("CREDENTIAL_FIELDS_INVALID","protected_credentials must be sequence of credentials")
            else:
                iso_v=getattr(self,"_isolation_verifier",None)
                if not isinstance(iso_v,IsolationCredentialVerifier):
                    add("ISOLATION_VERIFIER_NOT_CONFIGURED","protected isolation verifier not configured")
                elif asset is not None:
                    fit_sem_d={semantic_commitment(x["semantic_id"]) for x in (mapping_list or [])}
                    fit_fam_d={family_commitment(x["family_id"]) for x in (mapping_list or [])}
                    fit_src_texts={text_commitment(r["source"]) for r in asset.rows}
                    fit_tgt_texts={text_commitment(r["target"]) for r in asset.rows}
                    fit_all_text=fit_src_texts|fit_tgt_texts
                    checks["isolation_checked"]=True
                    for pc in pcs:
                        try:
                            pc_body=iso_v.verify(pc,expected={"project":project_id})
                        except ContractError as exc:
                            code,msg=_map_credential_error(exc,unconfigured_code="ISOLATION_VERIFIER_NOT_CONFIGURED")
                            add(code,"protected isolation credential rejected: "+msg)
                            continue
                        if pc_body["semantic_digests"]:
                            n=len(fit_sem_d & set(pc_body["semantic_digests"]))
                            if n:add("CROSS_ROLE_SEMANTIC_CONFLICT","semantic overlap with protected credential",count=n)
                        n=len(fit_fam_d & set(pc_body["family_digests"]))
                        if n:add("CROSS_ROLE_FAMILY_CONFLICT","family overlap with protected credential",count=n)
                        lang_hit=any(fit_all_text & set(hs) for hs in pc_body["language_text_digests"].values())
                        if lang_hit:add("CROSS_ROLE_TEXT_LEAKAGE","normalized text overlap with protected credential")
                        dt=pc_body["direction_text_digests"]
                        d=vr.direction;src,tgt=d.split("-",1);rev_d=tgt+"-"+src
                        if d in dt:
                            fd=dt[d]
                            if fit_src_texts & set(fd["src"]) or fit_tgt_texts & set(fd["tgt"]):
                                add("CROSS_ROLE_TEXT_LEAKAGE","same-direction text overlap with protected set")
                        if rev_d in dt:
                            rd=dt[rev_d]
                            if fit_src_texts & set(rd["tgt"]) or fit_tgt_texts & set(rd["src"]):
                                add("REVERSE_LEAKAGE","reversed-direction text overlap with protected set")

        return finish()

    def _ml_evaluate_protected(self,project_id,*,role,direction,dataset_digest,projection_digest,
                               expected,cred,vr=None,view_digest_target=None,
                               commitment_digest_target=None,row_count_target=None):
        iso_v=getattr(self,"_isolation_verifier",None)
        reasons,details=[],[]

        def add(code,detail,**extra):
            if code not in reasons:reasons.append(code)
            e={"code":code,"detail":detail}
            e.update(extra);details.append(e)

        checks={"hmac_verified":False,"ledger_clean":False,"isolation_verified":False,
                "mapping_commitment_verified":False,"sealed_body_read":False,"training_authorized":False}
        cred_body=None
        if not isinstance(iso_v,IsolationCredentialVerifier):
            add("ISOLATION_VERIFIER_NOT_CONFIGURED","startup protected isolation verifier is not configured")
        elif cred is None:
            add("ISOLATION_CREDENTIAL_REQUIRED","protected role admission requires an isolation credential")
        else:
            try:
                cred_body=iso_v.verify(cred,expected=expected)
                checks["hmac_verified"]=True
            except ContractError as exc:
                code,msg=_map_credential_error(exc,unconfigured_code="ISOLATION_VERIFIER_NOT_CONFIGURED")
                add(code,msg)
            if cred_body is not None:
                checks["mapping_commitment_verified"]=True
                if view_digest_target is not None and cred_body["view_digest"] is not None \
                        and cred_body["view_digest"]!=view_digest_target:
                    add("CREDENTIAL_BINDING_MISMATCH","credential view_digest does not match ViewRef")
                if commitment_digest_target is not None and \
                        _ml_iso_commitments_digest(cred_body)!=commitment_digest_target:
                    add("CREDENTIAL_BINDING_MISMATCH","credential commitments differ from registered view")
                if row_count_target is not None and cred_body["row_count"]!=row_count_target:
                    add("CREDENTIAL_BINDING_MISMATCH","credential row_count differs from registered view")
                keys=self._ml_iso_ledger_keys(cred_body)
                with self._db() as db:
                    ledger_map=self._ml_ledger_map(db,project_id)
                conflicts=[(k,ledger_map[k]) for k in keys if k in ledger_map and ledger_map[k]!=role]
                if conflicts:
                    add("CROSS_ROLE_LEDGER_CONFLICT","commitment overlaps another role in durable ledger",
                        count=len(conflicts))
                    kinds={k[0] for k,_ in conflicts}
                    if "SEM" in kinds:add("CROSS_ROLE_SEMANTIC_CONFLICT","semantic_id overlaps another role")
                    if "FAM" in kinds:add("CROSS_ROLE_FAMILY_CONFLICT","family_id overlaps another role")
                    if "TXT" in kinds:add("CROSS_ROLE_TEXT_LEAKAGE","text commitment overlaps another role")
                checks["ledger_clean"]=not conflicts
        admitted=not reasons
        checks["isolation_verified"]=admitted
        view_digests=(vr.digest,) if vr is not None else (
            (cred_body["view_digest"],) if cred_body and cred_body["view_digest"] else ())
        adm=Admission.create(
            project_id=project_id,role=role,dataset_digest=dataset_digest,
            projection_digest=projection_digest,directions=(direction,),view_digests=view_digests,
            admitted=admitted,reasons=reasons,reason_details=details,checks=checks,
            authority=(cred_body["authority"] if cred_body else None),
            credential_id=(cred_body["credential_id"] if cred_body else None))
        return adm,cred_body

    def verify_view_admission(self,project_id,view_ref,*,credential=None,isolation_credential=None,
                              mapping=None,protected_credentials=None,verifier=None):
        """Verify a persisted ViewRef's admission without granting execution authority.

        FIT views run full training-entry FIT verification. Protected roles verify
        only the isolation credential and commitment ledger, never body files.
        """
        require(verifier is None,"per-call verifier is never accepted")
        _check_project_scope(project_id)
        vr,ref_err=self._ml_resolve_view_ref_input(project_id,view_ref)
        if ref_err is not None:
            return _ml_ref_error_admission(project_id,vr,ref_err)
        if vr.role=="FIT":
            return self.verify_multilingual_training_admission(
                project_id,vr,credential=credential,mapping=mapping,
                protected_credentials=protected_credentials)
        iso_cred=isolation_credential if isolation_credential is not None else credential
        return self.verify_protected_isolation(project_id,vr,
                                               isolation_credential=iso_cred)

    verify_multilingual_admission=verify_view_admission

    def verify_multilingual_training_admission(self,project_id,view_ref,*,credential=None,mapping=None,
                                               protected_credentials=None,verifier=None):
        """Training-entry FIT re-verification (fail-closed Admission receipt).

        Re-checks startup HMAC credential + pinned authority + exact ViewRef and
        manifest digest, physical parquet hash/schema/logical identity, mapping
        bijection and exact clean canonical master projection, amount/time/
        negation/loanword checks, pair whitelist, anti self-signing, durable role
        partition ledger, and optional protected isolation credentials. Never
        reads protected view bodies (non-FIT role is refused before any read).
        """
        require(verifier is None,"per-call verifier is never accepted; bind at startup")
        _check_project_scope(project_id)
        vr,ref_err=self._ml_resolve_view_ref_input(project_id,view_ref)
        if ref_err is not None:
            return _ml_ref_error_admission(project_id,vr,ref_err)
        if vr.project_id!=project_id:
            return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                                       projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                       reasons=["PROJECT_SCOPE_MISMATCH"],view_digests=(vr.digest,))
        if vr.role!="FIT":
            return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                                       projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                       reasons=["ROLE_NOT_FIT_FOR_TRAINING"],view_digests=(vr.digest,))
        m,version_id,err=self._ml_lookup_stored_view(project_id,vr)
        if err is not None:
            return _ml_quick_admission(project_id,"FIT",dataset_digest=vr.dataset_digest,
                                       projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                       reasons=[err],view_digests=(vr.digest,))
        return self._ml_verify_fit_core(project_id,vr,m,version_id,credential=credential,
                                        mapping=mapping,protected_credentials=protected_credentials)

    def verify_protected_isolation(self,project_id,view_ref=None,*,isolation_credential=None,
                                   credential=None,verifier=None):
        """Verify protected-set isolation using ONLY signed isolation credentials + ledger.

        Never opens master sidecars, raw blobs or parquet files and never emits
        reference text or row bodies. Also supports ``view_ref=None`` to verify an
        external protected set's isolation credential against the ledger.
        """
        require(verifier is None,"per-call verifier is never accepted")
        _check_project_scope(project_id)
        if isolation_credential is None and credential is not None:
            isolation_credential=credential
        vr,ref_err=self._ml_resolve_view_ref_input(project_id,view_ref) if view_ref is not None else (None,None)
        if ref_err is not None:
            return _ml_ref_error_admission(project_id,vr,ref_err)
        if vr is not None:
            if vr.project_id!=project_id:
                return _ml_quick_admission(project_id,vr.role if vr.role in ROLES else "DEV_SELECTION",
                                           dataset_digest=vr.dataset_digest,
                                           projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                           reasons=["PROJECT_SCOPE_MISMATCH"],view_digests=(vr.digest,))
            if vr.role not in PROTECTED_ROLES:
                return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                                           projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                           reasons=["ISOLATION_ROLE_REQUIRED"],view_digests=(vr.digest,))
            m,version_id,err=self._ml_lookup_stored_view(project_id,vr)
            if err is not None:
                return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                                           projection_digest=digest(vr.to_dict()),directions=vr.directions,
                                           reasons=[err],view_digests=(vr.digest,))
            if m.get("storage")!="METADATA_ONLY":
                return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                                           projection_digest=m["spec_digest"],directions=vr.directions,
                                           reasons=["VIEW_STORAGE_INVALID"],view_digests=(vr.digest,))
            expected={"project":project_id,"role":vr.role,"direction":vr.direction,
                      "dataset_digest":vr.dataset_digest,"mapping_digest":vr.mapping_digest,
                      "partition":vr.partition,"domain":vr.domain}
            adm,_=self._ml_evaluate_protected(
                project_id,role=vr.role,direction=vr.direction,dataset_digest=vr.dataset_digest,
                projection_digest=m["spec_digest"],expected=expected,cred=isolation_credential,
                vr=vr,view_digest_target=vr.digest,
                commitment_digest_target=m.get("isolation_commitments_digest"),
                row_count_target=m.get("row_count"))
            return adm

        cred=isolation_credential if isinstance(isolation_credential,dict) else {}
        d=cred.get("direction") if valid_pair_code(cred.get("direction")) else None
        role=cred.get("role") if cred.get("role") in PROTECTED_ROLES else "INDEPENDENT_EVAL"
        ds_digest=cred.get("dataset_digest") if _is_sha256(cred.get("dataset_digest")) else digest("no-dataset")
        proj_digest=digest({"external_isolation":True,"direction":d,"mapping_digest":cred.get("mapping_digest")})
        directions=(d,) if d is not None else ("zh-my",)
        if isolation_credential is None:
            return _ml_quick_admission(project_id,role,dataset_digest=ds_digest,
                                       projection_digest=proj_digest,directions=directions,
                                       reasons=["ISOLATION_CREDENTIAL_REQUIRED"])
        if d is None:
            return _ml_quick_admission(project_id,role,dataset_digest=ds_digest,
                                       projection_digest=proj_digest,directions=directions,
                                       reasons=["CREDENTIAL_FIELDS_INVALID"])
        expected={"project":project_id}
        adm,_=self._ml_evaluate_protected(
            project_id,role=cred["role"] if cred.get("role") in PROTECTED_ROLES else role,
            direction=d,dataset_digest=ds_digest,projection_digest=proj_digest,
            expected=expected,cred=isolation_credential)
        return adm

    def require_view_admission(self,project_id,view_ref,*,credential=None,isolation_credential=None,
                               mapping=None,protected_credentials=None,verifier=None):
        """Raise ContractError (MultilingualAdmissionError) unless view admission passes."""
        adm=self.verify_view_admission(project_id,view_ref,credential=credential,
                                       isolation_credential=isolation_credential,mapping=mapping,
                                       protected_credentials=protected_credentials,verifier=verifier)
        if not adm.admitted:
            raise MultilingualAdmissionError("view admission refused: "+", ".join(adm.reasons),admission=adm)
        return adm

    def load_multilingual_for_training(self,project_id,view_ref,*,credential=None,mapping=None,
                                       protected_credentials=None,verifier=None):
        """Load a FIT view for training only after full training-entry FIT re-verification."""
        require(verifier is None,"per-call verifier is never accepted")
        adm=self.verify_multilingual_training_admission(
            project_id,view_ref,credential=credential,mapping=mapping,
            protected_credentials=protected_credentials)
        if not adm.admitted:
            raise MultilingualAdmissionError("FIT view refused at training entry: "+", ".join(adm.reasons),
                                             admission=adm)
        vr,ref_err=self._ml_resolve_view_ref_input(project_id,view_ref)
        require(ref_err is None and vr is not None,"view ref changed during training verification")
        m,version_id,err=self._ml_lookup_stored_view(project_id,vr)
        require(err is None,"view disappeared during training verification")
        asset=self._ml_load_fit_asset(m)
        vn=m.get("view_name") or "FIT_SUPERVISION"
        if vn=="FIT_PROMPTS_ONLY":
            consumer=[{k:r[k] for k in ("id","group","role","origin","direction","source")}
                      for r in asset.rows]
        else:
            consumer=asset.rows
        return {"asset":asset,"rows":asset.rows,"consumer_rows":consumer,"view_name":vn,
                "view_ref":vr,"admission":adm.to_dict(),
                "version_id":version_id,"data_admission":"ADMITTED","training_authorized":False}

    load_view_for_training=load_multilingual_for_training


def _ml_ref_error_admission(project_id,vr,err):
    if vr is None:
        return _ml_quick_admission(project_id,"FIT",dataset_digest=digest("unresolved-view"),
                                   projection_digest=digest("unresolved-view"),
                                   directions=("zh-my",),reasons=[err],decision="REJECTED")
    return _ml_quick_admission(project_id,vr.role,dataset_digest=vr.dataset_digest,
                               projection_digest=digest(vr.to_dict()),directions=vr.directions,
                               reasons=[err],view_digests=(vr.digest,),decision="REJECTED")


def _ml_quick_admission(project_id,role,*,dataset_digest,projection_digest,directions,reasons,
                        reason_details=None,view_digests=(),decision=None,checks=None):
    codes=list(dict.fromkeys(r for r in reasons if isinstance(r,str) and r.strip()))
    if not codes:codes=["ADMISSION_REJECTED"]
    if decision is None:
        decision=("PENDING" if role=="FIT" and codes==["FIT_CREDENTIAL_MISSING"] else "REJECTED")
    details=reason_details if reason_details is not None else [
        {"code":c,"detail":"admission gate rejected: "+c} for c in codes]
    c={"sealed_body_read":False,"training_authorized":False}
    if checks:c.update(checks)
    c["training_authorized"]=False
    return Admission.create(project_id=project_id,role=role,dataset_digest=dataset_digest,
                            projection_digest=projection_digest,directions=directions,
                            view_digests=view_digests,admitted=False,decision=decision,
                            data_admission="UNKNOWN",reasons=codes,reason_details=details,
                            checks=c)


# ---------------------------------------------------------------------------
# R6 03A dataset import: SourceSpec -> Preview -> DatasetRevision + FileRefs.
# Appends revision rows into the existing DatasetRegistry database; never grants
# training admission, never downloads and never accepts paths on file preview.
# ---------------------------------------------------------------------------

DATASET_IMPORT_VERSION = "dataset-import-v1"
DATASET_PREVIEW_SCHEMA = "xmodel-ext-dataset-preview-v1"
DATASET_REVISION_SCHEMA = "xmodel-ext-dataset-revision-v1"
PREVIEW_NON_DIGEST_KEYS = frozenset({"preview_digest", "path"})
_HEX40 = re.compile(r"[0-9a-fA-F]{40}\Z")
_DATASET_UID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_FILE_ID_RE = re.compile(r"f[0-9a-f]{24}\Z")
_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<num>\d+)-of-(?P<total>\d+)(?P<ext>\.[A-Za-z]+)$")
_META_TXT_NAMES = frozenset({"license.txt", "licence.txt", "readme.txt", "requirements.txt", "notice.txt"})
_MAX_DATA_FILES = 512
_MAX_TOTAL_IMPORT_BYTES = 256 * 1024 * 1024
_MAX_FILE_PREVIEW_LIMIT = 100
_SECRET_KEY_HINTS = ("token", "secret", "password", "credential", "api_key", "apikey", "private_key")


class DatasetImportError(ContractError):
    """Import refused as a usable dataset (missing shards, remote-only, empty, drift)."""
    def __init__(self, message, *, reasons=None):
        super().__init__(message)
        self.reasons = list(reasons or [])


class DatasetImportConflict(ContractError):
    """Stale preview_digest, moved ref, byte/license drift or request_key conflict."""


def _json_copy(value):
    return loads(canonical(value).decode())


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _clean_license(value):
    if isinstance(value, str):
        v = value.strip()
        return v[:128] if v else None
    if isinstance(value, list):
        vals = sorted({x.strip() for x in value if isinstance(x, str) and x.strip()})
        if vals:
            return vals[0][:128] if len(vals) == 1 else " OR ".join(vals)[:128]
    return None


def _check_project_scope(project_id):
    _scope(project_id)
    return project_id


def _safe_rel_name(name):
    return (isinstance(name, str) and 0 < len(name) <= 512 and "\\" not in name
            and not name.startswith("/") and all(p not in ("", ".", "..") for p in name.split("/")))


def _canonical_dataset_selection(selection):
    if selection is None:
        return {}
    if type(selection) is list:
        selection = {"files": selection}
    require(type(selection) is dict and set(selection) <= {"files"}, "unsupported selection fields")
    out = {}
    if "files" in selection:
        raw = selection["files"]
        require(type(raw) is list and len(raw) <= 10000 and all(isinstance(x, str) for x in raw),
                "selection.files must be a list of relative paths")
        cleaned = set()
        for item in raw:
            require(_safe_rel_name(item), "unsafe selection file path")
            require(Path(item).suffix.lower() in IMPORT_SUFFIXES, "selection file is not JSONL/CSV/Parquet/TXT")
            cleaned.add(item)
        out["files"] = sorted(cleaned)
    return out


def _dataset_uid(hint, spec):
    base = hint or (spec.locator.split("/")[-1] if spec.kind != "local" else Path(spec.locator).name)
    base = re.sub(r"\.(jsonl|csv|parquet|txt)$", "", str(base), flags=re.I)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-_")
    if not slug:
        slug = "dataset"
    if not slug[0].isalpha():
        slug = "d-" + slug
    suffix = digest({"kind": spec.kind, "locator": spec.locator})[:12]
    return f"{slug[:50]}-{suffix}"


def _file_id_for(rel_name, sha_hex):
    return "f" + digest({"name": rel_name, "sha256": sha_hex})[:24]


def _sha256_file(path, max_bytes=None):
    h = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            total += len(block)
            if max_bytes is not None:
                require(total <= max_bytes, "file exceeds read byte limit")
            h.update(block)
    return h.hexdigest()


def _safe_metadata(metadata):
    if metadata is None:
        return {}
    require(type(metadata) is dict, "metadata must be a mapping")
    for k in metadata:
        require(isinstance(k, str) and 0 < len(k) <= 64, "invalid metadata key")
        require(not any(h in k.lower() for h in _SECRET_KEY_HINTS), "credential-like metadata keys are not allowed")
    try:
        raw = canonical(metadata)
    except (TypeError, ValueError) as exc:
        raise ContractError("metadata must be canonical JSON with finite numbers") from exc
    require(len(raw) <= 16384, "metadata exceeds size limit")
    return _json_copy(metadata)


def _safe_mapping(mapping):
    if mapping is None:
        return {}
    require(type(mapping) is dict and len(mapping) <= 64, "mapping must be a bounded mapping")
    out = {}
    for k, v in mapping.items():
        require(isinstance(k, str) and 0 < len(k) <= 128 and isinstance(v, str) and 0 < len(v) <= 128,
                "mapping entries must be short strings")
        out[k] = v
    return out


def _read_card_text(card_dir):
    info = {"license": None, "description": None, "title": None}
    try:
        p = Path(card_dir) / "README.md"
        if not p.is_file() or p.is_symlink() or p.stat().st_size > 65536:
            return info
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    body = text
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[3:end]
            m = re.search(r"^license:\s*['\"]?([A-Za-z0-9_.+-]+)['\"]?\s*$", fm, re.M)
            if m:
                info["license"] = m.group(1)
            body = text[end + 4:]
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("<!--"):
            continue
        if s.startswith("#"):
            if info["title"] is None:
                info["title"] = s.lstrip("#").strip()[:120] or None
            continue
        if s.startswith(("!", "[", "|", "- ", "* ")):
            continue
        info["description"] = s[:500]
        break
    return info


def _read_cache_ref(repo_root, ref_name):
    if not ref_name or not isinstance(ref_name, str) or not all(p not in ("", ".", "..") for p in ref_name.split("/")):
        return None
    try:
        refs_root = (Path(repo_root) / "refs").resolve()
        p = (Path(repo_root) / "refs" / ref_name).resolve(strict=True)
        if not p.is_relative_to(refs_root) or not p.is_file():
            return None
        value = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value.lower() if _HEX40.fullmatch(value) else None


def _cache_snapshot_dirs(repo_root, commit=None):
    snaps = Path(repo_root) / "snapshots"
    if not snaps.is_dir() or snaps.is_symlink():
        return []
    out = []
    for p in sorted(snaps.iterdir()):
        if _HEX40.fullmatch(p.name) and not p.is_symlink() and p.is_dir():
            if commit is None or p.name.lower() == commit.lower():
                out.append(p)
    return out


def _hf_snapshot_layout(local_dir):
    p = Path(local_dir)
    if p.parent.name == "snapshots" and _HEX40.fullmatch(p.name) and not p.is_symlink():
        repo = p.parent.parent
        if (repo.name.startswith("datasets--") or repo.name.startswith("models--")) and not repo.is_symlink():
            return repo.resolve(), p.name.lower()
    return None, None


def _hf_dataset_folder(locator):
    return "datasets--" + locator.replace("/", "--")


def _query_hf_dataset_meta(provider, locator, revision):
    if provider is None or not callable(provider):
        return None
    try:
        try:
            info = provider(locator, revision=revision, files_metadata=True)
        except TypeError:
            info = provider(locator, revision=revision)
    except Exception as exc:
        from .hub import RemoteSourceError
        if isinstance(exc, RemoteSourceError):
            return {"error": exc.code, "commit": None, "license": None, "files": [], "restricted": False,
                    "http_status": exc.http_status, "reason": exc.code}
        return {"error": type(exc).__name__, "commit": None, "license": None, "files": [], "restricted": False,
                "http_status": None, "reason": None}
    sha = _field(info, "sha")
    commit = sha.lower() if isinstance(sha, str) and _HEX40.fullmatch(sha) else None
    card = _field(info, "card_data") or _field(info, "cardData")
    lic = _clean_license(_field(card, "license") if card is not None else None)
    tags = _field(info, "tags")
    if lic is None and isinstance(tags, list):
        lics = [t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")]
        lic = _clean_license(lics)
    raw_sibs = _field(info, "siblings")
    files = []
    if isinstance(raw_sibs, list):
        for s in raw_sibs[:20000]:
            name = _field(s, "rfilename") or _field(s, "filename") or _field(s, "path")
            if not _safe_rel_name(name) or Path(name).suffix.lower() not in IMPORT_SUFFIXES:
                continue
            lfs = _field(s, "lfs")
            size = _field(s, "size")
            if type(size) is not int or size < 0:
                size = _field(lfs, "size")
            size = size if type(size) is int and size >= 0 else None
            # Hub JSON names the LFS digest "oid"; the huggingface_hub object names it "sha256".
            oid = _field(lfs, "oid") or _field(lfs, "sha256")
            fsha = oid.lower() if isinstance(oid, str) and _SHA256_HEX.fullmatch(oid.lower()) else None
            blob = _field(s, "blob_id") or _field(s, "blobId")
            blob = blob.lower() if isinstance(blob, str) and _HEX40.fullmatch(blob.lower()) else None
            files.append({"path": name, "bytes": size, "sha256": fsha, "blob_sha1": blob})
        files.sort(key=lambda x: x["path"])
    restricted = bool(_field(info, "gated")) or bool(_field(info, "private"))
    return {"commit": commit, "license": lic, "files": files, "restricted": restricted, "error": None,
            "http_status": None, "reason": None}


_REMOTE_ERROR_CODES = {404: "REMOTE_NOT_FOUND", 401: "REMOTE_NOT_FOUND_OR_PRIVATE", 403: "REMOTE_RESTRICTED"}


def _remote_status(meta, provider="huggingface"):
    if meta is None:
        return {"provider": None, "reachable": None, "http_status": None, "restricted": None,
                "error": "PROVIDER_NOT_CONFIGURED", "reason": "METADATA_PROVIDER_NOT_CONFIGURED"}
    error = meta.get("error")
    return {"provider": provider, "reachable": error is None, "http_status": meta.get("http_status"),
            "restricted": bool(meta.get("restricted")), "error": error,
            "reason": meta.get("reason") or (None if error is None else "REMOTE_METADATA_UNAVAILABLE")}


def _remote_error_code(meta):
    if meta is None or meta.get("error") is None:
        return None
    reason = meta.get("reason")
    if reason in ("REMOTE_NOT_FOUND", "REMOTE_RESTRICTED"):
        return reason
    return _REMOTE_ERROR_CODES.get(meta.get("http_status"), "REMOTE_UNAVAILABLE")


def _acquisition_options(state, usable, commit, files, total_bytes, budget, expected_files=None):
    from .hub import acquisition_options
    return acquisition_options(state, usable, commit, files, total_bytes, budget, expected_files)


@dataclass(frozen=True, slots=True)
class FileRef:
    """Logical, project-scoped immutable file reference; no server blob path."""
    project_id: str
    dataset_id: str
    revision: int
    file_id: str
    digest: str
    name: str
    format: str
    bytes: int
    sha256: str
    role: str = "data"
    preview_type: str = "text"
    previewable: bool = True
    source: dict = field(default_factory=dict)
    row_count: int = 0
    valid_rows: int = 0
    bad_row_count: int = 0
    shard_index: int = 0

    def _body(self):
        return {k: getattr(self, k) for k in (
            "project_id", "dataset_id", "revision", "file_id", "name", "format", "bytes",
            "sha256", "role", "preview_type", "previewable", "source", "row_count",
            "valid_rows", "bad_row_count", "shard_index")}

    def __post_init__(self):
        _check_project_scope(self.project_id)
        require(isinstance(self.dataset_id, str) and _DATASET_UID_RE.fullmatch(self.dataset_id) is not None,
                "invalid dataset_id in FileRef")
        require(type(self.revision) is int and self.revision >= 1, "invalid FileRef revision")
        require(isinstance(self.file_id, str) and _FILE_ID_RE.fullmatch(self.file_id) is not None,
                "invalid file_id")
        require(isinstance(self.digest, str) and _SHA256_HEX.fullmatch(self.digest) is not None,
                "invalid FileRef digest")
        require(_safe_rel_name(self.name), "invalid logical file name")
        require(self.format in {"jsonl", "csv", "parquet", "txt", "json"}, "unsupported file format")
        require(type(self.bytes) is int and self.bytes >= 0, "invalid file bytes")
        require(_is_sha256(self.sha256), "invalid file sha256")
        require(type(self.previewable) is bool, "invalid previewable flag")
        require(type(self.row_count) is int and self.row_count >= 0, "invalid row_count")
        require(type(self.valid_rows) is int and self.valid_rows >= 0
                and type(self.bad_row_count) is int and self.bad_row_count >= 0, "invalid row counts")
        require(type(self.shard_index) is int and self.shard_index >= 0, "invalid shard_index")
        require(isinstance(self.source, dict), "FileRef source must be mapping")
        require(digest(self._body()) == self.digest, "FileRef digest mismatch")

    @property
    def kind(self):
        return "file"

    @property
    def id(self):
        return self.file_id

    @property
    def path(self):
        return self.name

    @classmethod
    def build(cls, project_id, dataset_id, revision, entry):
        vals = {
            "project_id": project_id, "dataset_id": dataset_id, "revision": revision,
            "file_id": entry["file_id"], "name": entry["path"], "format": entry["format"],
            "bytes": entry["bytes"], "sha256": entry["sha256"], "role": entry.get("role", "data"),
            "preview_type": entry.get("preview_type", entry["format"]),
            "previewable": entry.get("previewable", True),
            "source": _json_copy(entry.get("source") or {}),
            "row_count": entry.get("row_count", entry.get("rows", 0)),
            "valid_rows": entry.get("valid_rows", 0), "bad_row_count": entry.get("bad_row_count", 0),
            "shard_index": entry.get("shard_index", 0),
        }
        d = digest(vals)
        return cls(digest=d, **vals)

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "FileRef dict required")
        d = cls.build(value["project_id"], value["dataset_id"], value["revision"], {
            "file_id": value["file_id"], "path": value["name"], "format": value["format"],
            "bytes": value["bytes"], "sha256": value["sha256"], "role": value.get("role", "data"),
            "preview_type": value.get("preview_type", value["format"]),
            "previewable": value.get("previewable", True), "source": value.get("source") or {},
            "row_count": value.get("row_count", value.get("rows", 0)),
            "valid_rows": value.get("valid_rows", 0), "bad_row_count": value.get("bad_row_count", 0),
            "shard_index": value.get("shard_index", 0),
        })
        if "digest" in value:
            require(d.digest == value["digest"], "stored FileRef digest mismatch")
        return d

    def to_dict(self):
        return {**_json_copy(self._body()), "digest": self.digest, "kind": "file",
                "id": self.file_id, "path": self.name, "rows": self.row_count}

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


@dataclass(frozen=True, slots=True)
class DatasetImportPreview:
    """Immutable preview snapshot; preview_digest binds manifest, license and metadata."""
    snapshot: dict
    context: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        require(type(self.snapshot) is dict and isinstance(self.snapshot.get("preview_digest"), str),
                "invalid dataset preview")
        body = {k: v for k, v in self.snapshot.items() if k not in PREVIEW_NON_DIGEST_KEYS}
        require(digest(body) == self.snapshot["preview_digest"], "dataset preview digest mismatch")

    @property
    def preview_digest(self):
        return self.snapshot["preview_digest"]

    def to_dict(self):
        return _json_copy(self.snapshot)

    def __getitem__(self, key):
        return self.snapshot[key]

    def get(self, key, default=None):
        return self.snapshot.get(key, default)

    def __contains__(self, key):
        return key in self.snapshot

    def keys(self):
        return self.snapshot.keys()

    def items(self):
        return self.snapshot.items()

    def values(self):
        return self.snapshot.values()

    @classmethod
    def from_dict(cls, value, context=None):
        require(type(value) is dict, "preview dict required")
        return cls(_json_copy(value), dict(context or {}))


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    """Immutable project-scoped dataset revision; candidate only, never admission."""
    ref: RevisionRef
    snapshot: dict

    def __post_init__(self):
        require(isinstance(self.ref, RevisionRef) and self.ref.kind == "dataset", "dataset revision ref required")
        s = self.snapshot
        require(type(s) is dict and s.get("project_id") == self.ref.project_id
                and s.get("kind") == "dataset" and s.get("id") == self.ref.id
                and s.get("revision") == self.ref.revision and s.get("digest") == self.ref.digest,
                "dataset revision ref mismatch")
        body = {k: v for k, v in s.items() if k not in ("digest", "ref")}
        require(digest(body) == self.ref.digest, "dataset revision digest mismatch")
        if "ref" in s:
            require(s["ref"] == {"project_id": self.ref.project_id, "kind": "dataset", "id": self.ref.id,
                                 "revision": self.ref.revision, "digest": self.ref.digest},
                    "dataset revision embedded ref mismatch")

    @property
    def digest(self):
        return self.ref.digest

    @property
    def file_refs(self):
        return tuple(FileRef.from_dict(f) for f in self.snapshot["files"])

    @property
    def id(self):
        return self.ref.id

    @property
    def revision(self):
        return self.ref.revision

    @property
    def project_id(self):
        return self.ref.project_id

    def to_dict(self):
        return _json_copy(self.snapshot)

    def __getitem__(self, key):
        return self.snapshot[key]

    def get(self, key, default=None):
        return self.snapshot.get(key, default)

    def __contains__(self, key):
        return key in self.snapshot

    def keys(self):
        return self.snapshot.keys()

    def items(self):
        return self.snapshot.items()

    def values(self):
        return self.snapshot.values()


def _dataset_revision_from_record(record):
    ref = RevisionRef(record["project_id"], "dataset", record["id"],
                      record["revision"], record["digest"])
    return DatasetRevision(ref, record)


def _merge_counter_dicts(dicts, top_n):
    c = Counter()
    for d in dicts:
        for k, v in d.items():
            c[k] += v
    return {k: v for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]}


def _merge_fields(field_lists):
    acc = {}
    for fl in field_lists:
        for f in fl:
            st = acc.setdefault(f["name"], {"present": 0, "string_values": 0, "types": Counter()})
            st["present"] += f["present"]
            st["string_values"] += f["string_values"]
            for t, n in f.get("types", {}).items():
                st["types"][t] += n
    return [{"name": k, "present": v["present"], "string_values": v["string_values"],
             "types": dict(sorted(v["types"].items()))} for k, v in sorted(acc.items())][:128]


def _merge_distributions(dists):
    length_acc = {}
    for d in dists:
        for k, lv in d.get("lengths", {}).items():
            cnt = lv.get("count", 0)
            arr = length_acc.setdefault(k, [0, lv["min"], lv["max"], 0.0, 0, 0, 0, 0])
            if arr[0] == 0:
                arr[1], arr[2] = lv["min"], lv["max"]
            arr[0] += cnt
            arr[1] = min(arr[1], lv["min"])
            arr[2] = max(arr[2], lv["max"])
            arr[3] += lv["mean"] * cnt
            arr[4] += lv["buckets"]["lt_64"]
            arr[5] += lv["buckets"]["64_255"]
            arr[6] += lv["buckets"]["256_1023"]
            arr[7] += lv["buckets"]["gte_1024"]
    lengths = {}
    for k, arr in sorted(length_acc.items()):
        cnt = arr[0]
        lengths[k] = {"count": cnt, "min": arr[1], "max": arr[2],
                      "mean": round(arr[3] / cnt, 4) if cnt else 0.0,
                      "buckets": {"lt_64": arr[4], "64_255": arr[5], "256_1023": arr[6], "gte_1024": arr[7]}}
    cats = {}
    for d in dists:
        for f, vals in d.get("categorical", {}).items():
            c = cats.setdefault(f, Counter())
            for v, n in vals.items():
                if len(c) < 64 or v in c:
                    c[v] += n
    categorical = {f: {k: n for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:20]}
                   for f, c in sorted(cats.items()) if len(c) <= 32}
    return {
        "rows": sum(d["rows"] for d in dists),
        "valid_rows": sum(d["valid_rows"] for d in dists),
        "bad_rows": sum(d["bad_rows"] for d in dists),
        "skipped_blank_lines": sum(d["skipped_blank_lines"] for d in dists),
        "directions": _merge_counter_dicts([d["directions"] for d in dists], 32),
        "roles": _merge_counter_dicts([d["roles"] for d in dists], 16),
        "origins": _merge_counter_dicts([d["origins"] for d in dists], 20),
        "categorical": categorical, "lengths": lengths,
    }


class DatasetImportMixin:
    """Project-scoped SourceSpec -> DatasetRevision + FileRefs on DatasetRegistry."""

    def _init_dataset_import(self, db):
        db.executescript("""
        CREATE TABLE IF NOT EXISTS dataset_import_previews(
          project_id TEXT NOT NULL, preview_digest TEXT NOT NULL,
          record_json TEXT NOT NULL, context_json TEXT NOT NULL,
          PRIMARY KEY(project_id, preview_digest));
        CREATE TABLE IF NOT EXISTS dataset_revisions(
          project_id TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
          name TEXT NOT NULL, content_key TEXT NOT NULL, digest TEXT NOT NULL,
          record_json TEXT NOT NULL, created_at TEXT NOT NULL,
          PRIMARY KEY(project_id, id, revision), UNIQUE(project_id, id, digest),
          CHECK(revision>=1));
        CREATE INDEX IF NOT EXISTS dataset_revisions_order
          ON dataset_revisions(project_id, id, revision DESC);
        CREATE INDEX IF NOT EXISTS dataset_revisions_created
          ON dataset_revisions(project_id, created_at DESC, id DESC);
        CREATE TABLE IF NOT EXISTS dataset_current(
          project_id TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
          PRIMARY KEY(project_id, id));
        CREATE TABLE IF NOT EXISTS dataset_requests(
          project_id TEXT NOT NULL, request_key TEXT NOT NULL,
          payload_digest TEXT NOT NULL, record_json TEXT NOT NULL,
          PRIMARY KEY(project_id, request_key));
        CREATE TABLE IF NOT EXISTS dataset_usage(
          id TEXT NOT NULL, project_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
          revision INTEGER NOT NULL, record_json TEXT NOT NULL, created_at TEXT NOT NULL,
          PRIMARY KEY(project_id, id));
        CREATE INDEX IF NOT EXISTS dataset_usage_lookup
          ON dataset_usage(project_id, dataset_id, revision);
        CREATE TABLE IF NOT EXISTS dataset_repairs(
          id TEXT NOT NULL, project_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
          revision INTEGER NOT NULL, record_json TEXT NOT NULL, created_at TEXT NOT NULL,
          PRIMARY KEY(project_id, id));
        CREATE INDEX IF NOT EXISTS dataset_repairs_lookup
          ON dataset_repairs(project_id, dataset_id, revision);
        CREATE TRIGGER IF NOT EXISTS dataset_revisions_no_update
          BEFORE UPDATE ON dataset_revisions
          BEGIN SELECT RAISE(ABORT, 'dataset_revisions is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS dataset_revisions_no_delete
          BEFORE DELETE ON dataset_revisions
          BEGIN SELECT RAISE(ABORT, 'dataset_revisions is immutable'); END;
        """)

    # ------------------------------------------------------------------
    # Content-addressed controlled storage; paths derive only from sha256 hex.
    # ------------------------------------------------------------------

    def _blob_path(self, sha_hex, suffix=".bin"):
        require(_is_sha256(sha_hex), "invalid blob sha256")
        require(suffix in (".bin", ".rows.jsonl"), "invalid blob suffix")
        return Path(self.root) / "blobs" / (sha_hex + suffix)

    def _write_blob(self, sha_hex, payload, suffix=".bin"):
        require(hashlib.sha256(payload).hexdigest() == sha_hex, "blob content digest mismatch")
        dest = self._blob_path(sha_hex, suffix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            require(not dest.is_symlink() and dest.is_file(), "invalid existing blob")
            require(_sha256_file(dest) == sha_hex, "existing blob drift")
            return dest
        fd, tmp = tempfile.mkstemp(prefix=".tmp-blob-", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(tmp, dest)
            except FileExistsError:
                require(dest.is_file() and not dest.is_symlink() and _sha256_file(dest) == sha_hex,
                        "existing blob drift")
            except OSError:
                with open(dest, "xb") as out:
                    out.write(payload)
                    out.flush()
                    os.fsync(out.fileno())
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return dest

    # ------------------------------------------------------------------
    # Source scanning and parsing (local files/dirs, HF cache, GitHub checkout,
    # HF remote metadata-only, GitHub remote without checkout).
    # ------------------------------------------------------------------

    def _check_approved_local(self, resolved_path, approved_list, cache_list, remote_cache_list, extra_roots=()):
        if not approved_list:
            return
        allowed = tuple(approved_list) + tuple(cache_list) + tuple(remote_cache_list) + tuple(
            Path(r).expanduser().resolve() for r in extra_roots)
        rp = Path(resolved_path).resolve()
        require(any(rp.is_relative_to(a) for a in allowed), "dataset source path outside approved roots")

    def _inspect_data_tree(self, scan_root, allowed_real_root, *, spec, commit_sha, sel_norm,
                           expected_remote_files, role, license_arg, fallback_license=None,
                           collect_blobs=False, remote_subdir=None, extra_link_roots=()):
        scan_root = Path(scan_root)
        # Cache symlinks may point into allowed_real_root or the Hub cache's shared blobs/ store.
        link_roots = (Path(allowed_real_root).resolve(),) + tuple(
            Path(r).resolve() for r in extra_link_roots if r is not None)
        is_single_file = scan_root.is_file()
        incomplete = set()
        found = {}
        if is_single_file:
            suffix = scan_root.suffix.lower()
            require(suffix in IMPORT_SUFFIXES, "supported dataset formats: JSONL, CSV, Parquet, TXT")
            found[scan_root.name] = scan_root.resolve()
            base_dir = scan_root.parent
        else:
            require(scan_root.is_dir(), "dataset directory or data file required")
            base_dir = scan_root
            for dirpath, dirnames, filenames in os.walk(str(scan_root), topdown=True, followlinks=False):
                rel_dir = Path(dirpath).relative_to(scan_root)
                depth = len(rel_dir.parts)
                dirnames[:] = sorted(
                    d for d in dirnames
                    if not d.startswith(".") and not (Path(dirpath) / d).is_symlink() and depth < 4)
                for fn in sorted(filenames):
                    lower = fn.lower()
                    if lower.startswith(".") or lower in _META_TXT_NAMES:
                        continue
                    fp = Path(dirpath) / fn
                    rel = fp.relative_to(scan_root).as_posix()
                    if lower.endswith((".incomplete", ".partial")):
                        if Path(lower.rsplit(".", 1)[0]).suffix.lower() in IMPORT_SUFFIXES:
                            incomplete.add(rel)
                        continue
                    if fp.suffix.lower() not in IMPORT_SUFFIXES:
                        continue
                    try:
                        real = fp.resolve(strict=True)
                    except OSError:
                        incomplete.add(rel)
                        continue
                    if not any(real.is_relative_to(r) for r in link_roots) or not real.is_file():
                        incomplete.add(rel)
                        continue
                    found[rel] = real
                    require(len(found) <= _MAX_DATA_FILES, "dataset shard/file count limit exceeded")

        card = _read_card_text(base_dir)
        lic_arg_clean = license_arg.strip() if isinstance(license_arg, str) and license_arg.strip() else None
        if lic_arg_clean is not None:
            lic = _clean_license(lic_arg_clean)
            lic_src = "CALLER_DECLARED"
        elif fallback_license is not None:
            lic = _clean_license(fallback_license)
            lic_src = "HF_CARD" if lic is not None else None
        else:
            lic = card["license"]
            lic_src = "DATASET_CARD" if lic is not None else None
        license_files = sorted(
            name for name in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt")
            if (Path(base_dir) / name).is_file())

        has_sel = "files" in sel_norm
        sel_set = set(sel_norm.get("files", []))
        found_names = sorted(found)
        missing_files = sorted(f for f in sel_set if f not in found) if has_sel else []
        target_names = sorted(n for n in found_names if not has_sel or n in sel_set)
        target_set = set(target_names)

        # Numbered shard completeness over directory shards (and selected subset).
        missing_shards = set()
        families = {}
        for rel in found_names:
            m = _SHARD_RE.match(rel.split("/")[-1])
            if not m:
                continue
            parent_rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
            key = (parent_rel, m["prefix"], m["ext"], m["total"])
            fam = families.setdefault(key, {"nums": set(), "width": len(m["num"])})
            fam["nums"].add(int(m["num"]))
        for (parent_rel, prefix, ext, total_str), fam in sorted(families.items()):
            total = int(total_str)
            start = 0 if 0 in fam["nums"] else 1
            for num in range(start, start + total):
                fname = f"{prefix}-{str(num).zfill(fam['width'])}-of-{total_str}{ext}"
                rel = f"{parent_rel}/{fname}" if parent_rel else fname
                if rel not in target_set:
                    missing_shards.add(fname)

        hash_mismatch = []
        missing_remote = []
        if expected_remote_files:
            # ``remote_subdir`` re-bases repository-relative remote paths onto a narrowed scan root.
            prefix = ((remote_subdir or "").strip("/") + "/") if isinstance(remote_subdir, str) and remote_subdir.strip("/") else ""
            remote_by_path = {}
            for rf in expected_remote_files:
                if not (isinstance(rf, dict) and isinstance(rf.get("path"), str)):
                    continue
                rpath = rf["path"]
                if prefix:
                    if not rpath.startswith(prefix):
                        continue
                    rpath = rpath[len(prefix):]
                remote_by_path[rpath] = rf
            # R6 P2: selection must NOT skip remote LFS sha256/size verification for
            # selected remote-expected files (unselected remote files stay out of scope).
            scope_names = (sorted(remote_by_path) if not has_sel
                           else sorted(n for n in sel_set if n in remote_by_path))
            from .hub import git_blob_sha1_file
            for rname in scope_names:
                rf = remote_by_path[rname]
                if rname not in found:
                    if not has_sel:
                        missing_remote.append(rname)
                        if _SHARD_RE.match(rname.split("/")[-1]):
                            missing_shards.add(rname.split("/")[-1])
                    # Selected missing local files are already recorded in missing_files.
                    continue
                rp = found[rname]
                if rp.stat().st_size <= MAX_IMPORT_FILE_BYTES:
                    rsha = _sha256_file(rp)
                    if rf.get("bytes") is not None and rp.stat().st_size != rf["bytes"]:
                        hash_mismatch.append(rname)
                    elif rf.get("sha256") and rsha != rf["sha256"]:
                        hash_mismatch.append(rname)
                    elif (not rf.get("sha256")) and isinstance(rf.get("blob_sha1"), str) and len(rf["blob_sha1"]) == 40:
                        # Non-LFS small file: its git blob id is the upstream integrity proof.
                        if git_blob_sha1_file(rp) != rf["blob_sha1"].lower():
                            hash_mismatch.append(rname)

        files = []
        raw_blobs = {}
        side_blobs = {}
        field_lists = []
        dist_list = []
        model_dicts = []
        prompt_dicts = []
        bad_rows_top = []
        role_violation = False
        parse_error_files = {}
        total_bytes = 0
        for shard_idx, rel in enumerate(target_names):
            rp = found[rel]
            size = rp.stat().st_size
            total_bytes += size
            require(total_bytes <= _MAX_TOTAL_IMPORT_BYTES, "total dataset import byte limit exceeded")
            fmt = Path(rel).suffix.lower().lstrip(".")
            p_fields = []
            p_dist = {}
            p_bad_samples = []
            p_skipped = 0
            if size == 0:
                raw_bytes = b""
                sha = hashlib.sha256(raw_bytes).hexdigest()
                p_err = "empty data file"
                valid_cnt = bad_cnt = row_count = 0
            elif size > MAX_IMPORT_FILE_BYTES:
                raw_bytes = None
                sha = _sha256_file(rp)
                p_err = "data file exceeds byte limit"
                valid_cnt = bad_cnt = row_count = 0
            else:
                raw_bytes = rp.read_bytes()
                require(len(raw_bytes) == size, "data file changed during scan")
                sha = hashlib.sha256(raw_bytes).hexdigest()
                parsed = parse_import_data(raw_bytes, fmt=fmt)
                p_err = parsed["parse_error"]
                items = parsed["items"]
                p_fields = parsed["fields"]
                p_dist = parsed["distribution"]
                p_bad_samples = parsed["bad_rows"][:20]
                p_skipped = parsed["skipped_blank_lines"]
                valid_cnt = parsed["valid_row_count"]
                bad_cnt = parsed["bad_row_count"]
                row_count = parsed["row_count"]
                field_lists.append(p_fields)
                dist_list.append(p_dist)
                model_dicts.append(parsed["generation_models"])
                prompt_dicts.append(parsed["prompt_counts"])
                role_violation = role_violation or parsed["role_violation"]
                fid_tmp = _file_id_for(rel, sha)
                for sample in parsed["bad_rows"]:
                    if len(bad_rows_top) < 100:
                        bad_rows_top.append({"file_id": fid_tmp, "path": rel, "name": rel, **sample})
            if p_err is not None:
                parse_error_files[rel] = p_err
            index_payload = b"".join(canonical(it) + b"\n" for it in items)
            index_sha = hashlib.sha256(index_payload).hexdigest()
            fid = _file_id_for(rel, sha)
            entry = {
                "file_id": fid, "id": fid, "name": rel, "path": rel,
                "format": fmt, "preview_type": fmt, "previewable": True,
                "bytes": size, "sha256": sha, "role": "data",
                "shard_index": shard_idx, "shard_count": len(target_names),
                "row_count": row_count, "rows": row_count,
                "valid_rows": valid_cnt, "bad_row_count": bad_cnt,
                "skipped_blank_lines": p_skipped, "fields": p_fields, "distribution": p_dist,
                "bad_row_samples": p_bad_samples, "parse_error": p_err,
                "index_sha256": index_sha, "index_bytes": len(index_payload),
                "source": {"kind": spec.kind, "locator": spec.locator,
                           "revision": commit_sha or spec.revision, "path": rel},
            }
            files.append(entry)
            if collect_blobs and raw_bytes is not None:
                raw_blobs[sha] = raw_bytes
                side_blobs[index_sha] = index_payload

        rows_total = sum(f["row_count"] for f in files)
        valid_total = sum(f["valid_rows"] for f in files)
        bad_total = sum(f["bad_row_count"] for f in files)
        skipped_total = sum(f["skipped_blank_lines"] for f in files)
        dists = [f["distribution"] for f in files if f["distribution"]] or [
            {"rows": 0, "valid_rows": 0, "bad_rows": 0, "skipped_blank_lines": 0,
             "directions": {}, "roles": {}, "origins": {}, "categorical": {}, "lengths": {}}]
        merged_dist = _merge_distributions(dists)
        merged_dist["skipped_blank_lines"] = skipped_total
        merged_dist["rows"] = rows_total
        merged_dist["valid_rows"] = valid_total
        merged_dist["bad_rows"] = bad_total

        incomplete_list = sorted(incomplete if not has_sel else (incomplete & sel_set))
        missing_shards_l = sorted(missing_shards)
        missing_files_l = sorted(set(missing_files) | set(missing_remote))
        errors = set()
        if not files:
            errors.add("NO_DATA_FILES")
        if missing_shards_l:
            errors.add("MISSING_SHARDS")
        if missing_files_l:
            errors.add("MISSING_FILES")
        if incomplete_list:
            errors.add("INCOMPLETE_TRANSFER_FILES")
        if hash_mismatch:
            errors.add("REMOTE_FILE_MISMATCH")
        if parse_error_files:
            errors.add("FILE_PARSE_ERROR")
        if files and rows_total == 0:
            errors.add("EMPTY_DATASET")
        errors_l = sorted(errors)

        blockers = []
        if bad_total:
            blockers.append("BAD_ROWS_PRESENT")
        if role_violation:
            blockers.append("NON_FIT_ROLE_PRESENT")
        if role != "FIT":
            blockers.append("ROLE_NOT_FIT")
        if valid_total == 0:
            blockers.append("NO_VALID_ROWS")
        if parse_error_files:
            blockers.append("FILE_PARSE_ERROR")

        usable = not errors_l
        trainable = bool(usable and not blockers)
        quality = {
            "state": "UNUSABLE" if not usable else ("QUARANTINED" if blockers else "CLEAN_CANDIDATE"),
            "rows": rows_total, "valid_rows": valid_total, "bad_row_count": bad_total,
            "bad_row_ratio": round(bad_total / rows_total, 6) if rows_total else 0.0,
            "training_blockers": blockers,
            "parse_errors": dict(sorted(parse_error_files.items())),
        }
        warnings = set()
        if bad_total:
            warnings.add("BAD_ROWS_PRESENT")
        if role_violation:
            warnings.add("NON_FIT_ROLE_QUARANTINED")
        if lic is None:
            warnings.add("LICENSE_UNDECLARED")
        if missing_shards_l or missing_files_l:
            warnings.add("INCOMPLETE_SHARD_SET")

        manifest_digest = digest({
            "scope": "DATASET_FILE_MANIFEST", "commit": commit_sha,
            "files": [{"path": f["path"], "sha256": f["sha256"], "bytes": f["bytes"],
                       "index_sha256": f["index_sha256"]} for f in files],
            "missing_shards": missing_shards_l, "missing_files": missing_files_l,
            "incomplete_files": incomplete_list, "hash_mismatch": sorted(hash_mismatch),
            "license": lic, "role": role, "selection": sel_norm,
        })
        report = {
            "source_kind": None, "commit": commit_sha,
            "license": lic, "license_source": lic_src,
            "license_info": {"value": lic, "source": lic_src, "files": license_files},
            "license_files": license_files, "card_description": card["description"],
            "files": files, "total_bytes": total_bytes, "formats": sorted({f["format"] for f in files}),
            "shards": [f["path"] for f in files], "shard_count": len(files),
            "missing_shards": missing_shards_l, "missing_files": missing_files_l,
            "incomplete_files": incomplete_list,
            "rows": rows_total, "valid_rows": valid_total, "bad_row_count": bad_total,
            "bad_rows": bad_rows_top[:100], "skipped_blank_lines": skipped_total,
            "fields": _merge_fields(field_lists), "distribution": merged_dist,
            "generation_models": _merge_counter_dicts(model_dicts, 50),
            "models": sorted({m for md in model_dicts for m in md.keys()})[:50],
            "prompts": list(_merge_counter_dicts(prompt_dicts, 20).keys()),
            "prompt_counts": _merge_counter_dicts(prompt_dicts, 20),
            "role_violation": role_violation, "manifest_digest": manifest_digest,
            "usable": usable, "trainable": trainable, "training_blockers": blockers,
            "quality": quality, "errors": errors_l, "warnings": sorted(warnings),
            "state": "PREVIEW_READY" if usable else "PREVIEW_BLOCKED",
            "availability": "LOCAL_FILES_VERIFIED" if usable else "INCOMPLETE_OR_UNUSABLE",
        }
        # Exact generation model counts from per-file dicts (sorted keys).
        rep_models = {}
        for md in model_dicts:
            for k, v in md.items():
                rep_models[k] = rep_models.get(k, 0) + v
        report["generation_models"] = {k: rep_models[k] for k in sorted(rep_models)}
        return report, raw_blobs, side_blobs

    def _scan_dataset(self, spec, project_id, *, sel_norm, license_name, role, override_path,
                      from_staging=False, cache_roots, remote_cache_roots, approved_roots, provider,
                      collect_blobs=False, locked_hf_license=None):
        approved_list = tuple(Path(p).expanduser().resolve() for p in (
            approved_roots if approved_roots is not None else getattr(self, "approved_roots", ())) or ())
        cache_list = tuple(Path(p).expanduser().resolve() for p in (
            cache_roots if cache_roots is not None else getattr(self, "cache_roots", ())) or ())
        remote_cache_list = tuple(Path(p).expanduser().resolve() for p in (
            remote_cache_roots if remote_cache_roots is not None
            else getattr(self, "remote_cache_roots", ())) or ())
        prov = provider if provider is not None else getattr(self, "provider", None)

        ctx = {"resolved_path": None, "override_path": override_path, "scanned": False,
               "cache_repo_root": None, "moving_ref": False, "ref_name": None,
               "ref_file_sha": None, "license_arg": license_name, "expected_remote_files": None,
               "locked_hf_license": None}

        if spec.kind == "huggingface" and override_path is None:
            search_caches = [(p, "HF_CACHE") for p in cache_list] + [
                (p, "REMOTE_CACHE") for p in remote_cache_list]
            meta = _query_hf_dataset_meta(prov, spec.locator, spec.revision) if prov is not None else None
            meta_commit = meta["commit"] if meta else None
            meta_license = meta["license"] if meta else None
            req_rev = spec.revision
            target_commit = None
            moving_ref = False
            ref_name = None
            if req_rev and _HEX40.fullmatch(req_rev):
                target_commit = req_rev.lower()
            elif meta_commit is not None:
                target_commit = meta_commit
                moving_ref = True
                ref_name = req_rev or "main"
            else:
                ref_name = req_rev or "main"
                for cr, _label in search_caches:
                    rc = _read_cache_ref(cr / _hf_dataset_folder(spec.locator), ref_name)
                    if rc is not None:
                        target_commit = rc
                        moving_ref = True
                        break
                if target_commit is None and req_rev is None:
                    all_shas = set()
                    for cr, _label in search_caches:
                        for snap in _cache_snapshot_dirs(cr / _hf_dataset_folder(spec.locator)):
                            all_shas.add(snap.name.lower())
                    if len(all_shas) == 1:
                        target_commit = next(iter(all_shas))
                        ref_name = None
                    elif len(all_shas) > 1:
                        require(False, "multiple cached commits found; specify exact revision")

            locations = []
            if target_commit is not None:
                for cr, label in search_caches:
                    repo_dir = cr / _hf_dataset_folder(spec.locator)
                    snap = repo_dir / "snapshots" / target_commit
                    if snap.is_dir() and not snap.is_symlink():
                        locations.append((repo_dir.resolve(), snap.resolve(), label, cr.resolve()))

            fallback_lic = meta_license if meta_license is not None else locked_hf_license
            remote_files = meta["files"] if meta and meta["files"] else None
            if remote_files is None and target_commit is not None:
                # Remote unreachable: verify against the manifest an earlier acquisition pinned.
                from .hub import load_expected_manifest
                for cr, _label in search_caches:
                    remote_files = load_expected_manifest(cr, _hf_dataset_folder(spec.locator), target_commit)
                    if remote_files:
                        break
            if locations:
                repo_root, snap_path, label, cache_root = locations[0]
                scan_root = snap_path
                if spec.subdir:
                    scan_root = (snap_path / spec.subdir).resolve()
                    require(scan_root.is_dir() and scan_root.is_relative_to(snap_path),
                            "source subdirectory not found in the cached revision")
                self._check_approved_local(snap_path, approved_list, cache_list, remote_cache_list,
                                          extra_roots=[repo_root])
                rep, raw_blobs, side_blobs = self._inspect_data_tree(
                    scan_root, repo_root, spec=spec, commit_sha=target_commit, sel_norm=sel_norm,
                    expected_remote_files=remote_files, role=role, license_arg=license_name,
                    fallback_license=fallback_lic, collect_blobs=collect_blobs, remote_subdir=spec.subdir,
                    extra_link_roots=[cache_root / "blobs"])
                extra_w = {"GATED_OR_RESTRICTED_ACCESS"} if meta and meta.get("restricted") else set()
                rep["warnings"] = sorted(set(rep["warnings"]) | extra_w)
                rep["source_kind"] = label
                ctx["locked_hf_license"] = rep["license"] if rep["license_source"] == "HF_CARD" else None
                ctx.update({"resolved_path": str(scan_root), "scanned": True,
                            "cache_repo_root": str(repo_root), "moving_ref": moving_ref,
                            "ref_name": ref_name,
                            "ref_file_sha": _read_cache_ref(repo_root, ref_name) if (moving_ref and ref_name) else None,
                            "license_arg": license_name, "expected_remote_files": remote_files,
                            "remote": _remote_status(meta)})
                return rep, ctx, raw_blobs, side_blobs

            # Not in local cache: metadata-only preview, never downloads.
            remote_meta_files = (meta["files"] if meta else []) or []
            if "files" in sel_norm:
                sel_set = set(sel_norm["files"])
                remote_meta_files = [f for f in remote_meta_files if f["path"] in sel_set]
            files = []
            for i, rf in enumerate(remote_meta_files):
                fmt = Path(rf["path"]).suffix.lower().lstrip(".")
                files.append({
                    "file_id": "f" + digest({"remote": rf["path"], "commit": target_commit})[:24],
                    "id": "f" + digest({"remote": rf["path"], "commit": target_commit})[:24],
                    "name": rf["path"], "path": rf["path"], "format": fmt, "preview_type": fmt,
                    "previewable": True, "bytes": rf["bytes"] or 0, "sha256": rf["sha256"],
                    "role": "data", "shard_index": i, "shard_count": len(remote_meta_files),
                    "row_count": 0, "rows": 0, "valid_rows": 0, "bad_row_count": 0,
                    "cached": False, "parse_error": None,
                    "source": {"kind": spec.kind, "locator": spec.locator,
                               "revision": target_commit, "path": rf["path"]},
                })
            lic = _clean_license(license_name) if license_name is not None else meta_license
            lic_src = ("CALLER_DECLARED" if license_name is not None else
                       "HF_CARD" if meta_license is not None else None)
            warnings = {"REMOTE_FILES_NOT_CACHED"}
            if lic is None:
                warnings.add("LICENSE_UNDECLARED")
            if meta and meta.get("error"):
                warnings.add("REMOTE_METADATA_UNAVAILABLE")
            if meta and meta.get("restricted"):
                warnings.add("GATED_OR_RESTRICTED_ACCESS")
            commit_sha = target_commit
            manifest_digest = digest({"scope": "DATASET_REMOTE_MANIFEST", "commit": commit_sha,
                                      "files": [{"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
                                                for f in files], "license": lic, "role": role,
                                      "selection": sel_norm})
            blockers = ["REMOTE_FILES_NOT_LOCAL"]
            remote_error = _remote_error_code(meta)
            report = {
                "source_kind": "HF_METADATA" if remote_meta_files or (meta and meta.get("error") is None) else "HF_CACHE_MISS",
                "commit": commit_sha,
                "license": lic, "license_source": lic_src,
                "license_info": {"value": lic, "source": lic_src, "files": []},
                "license_files": [], "card_description": None,
                "files": files, "total_bytes": sum(f["bytes"] for f in files),
                "formats": sorted({f["format"] for f in files}),
                "shards": [f["path"] for f in files], "shard_count": len(files),
                "missing_shards": [], "missing_files": [], "incomplete_files": [],
                "rows": 0, "valid_rows": 0, "bad_row_count": 0, "bad_rows": [],
                "skipped_blank_lines": 0, "fields": [],
                "distribution": {"rows": 0, "valid_rows": 0, "bad_rows": 0, "skipped_blank_lines": 0,
                                 "directions": {}, "roles": {}, "origins": {}, "categorical": {}, "lengths": {}},
                "generation_models": {}, "models": [], "prompts": [], "prompt_counts": {},
                "role_violation": False, "manifest_digest": manifest_digest,
                "usable": False, "trainable": False, "training_blockers": blockers,
                "quality": {"state": "UNUSABLE", "rows": 0, "valid_rows": 0, "bad_row_count": 0,
                            "bad_row_ratio": 0.0, "training_blockers": blockers, "parse_errors": {}},
                "errors": ["DATA_FILES_NOT_LOCAL"] + ([remote_error] if remote_error else []),
                "warnings": sorted(warnings),
                "state": "REMOTE_METADATA_ONLY", "availability": "REMOTE_METADATA_ONLY",
            }
            ctx.update({"moving_ref": moving_ref, "ref_name": ref_name, "license_arg": license_name,
                        "expected_remote_files": (meta["files"] if meta and meta["files"] else None),
                        "remote": _remote_status(meta)})
            return report, ctx, {}, {}

        if spec.kind == "github" and override_path is None:
            from .hub import github_cache_folder, load_expected_manifest, query_github_meta
            gh_prov = provider if provider is not None else getattr(self, "github_provider", None)
            meta = query_github_meta(gh_prov, spec.locator, spec.revision, suffixes={s.lstrip(".") for s in IMPORT_SUFFIXES})
            is_release = bool(meta and meta.get("release"))
            commit_sha = (meta.get("commit") if meta else None) or (
                spec.revision.lower() if spec.revision and _HEX40.fullmatch(spec.revision) else None)
            search_caches = [(p, "GITHUB_CACHE") for p in cache_list] + [(p, "REMOTE_CACHE") for p in remote_cache_list]
            lic = _clean_license(license_name) if license_name is not None else (_clean_license(meta["license"]) if meta else None)
            lic_src = ("CALLER_DECLARED" if license_name is not None else
                       ("REPO_LICENSE" if lic is not None else None))

            # Files acquired earlier for this exact commit: scan them like any local dataset.
            if commit_sha is not None:
                for cr, label in search_caches:
                    snap = cr / github_cache_folder(spec.locator) / ("releases" if is_release else "snapshots") / commit_sha
                    if not (snap.is_dir() and not snap.is_symlink()):
                        continue
                    self._check_approved_local(snap, approved_list, cache_list, remote_cache_list, extra_roots=[snap])
                    remote_files = meta["files"] if meta and meta["files"] else load_expected_manifest(
                        cr, github_cache_folder(spec.locator), commit_sha, release=is_release)
                    rep, raw_blobs, side_blobs = self._inspect_data_tree(
                        snap, snap, spec=spec, commit_sha=commit_sha, sel_norm=sel_norm,
                        expected_remote_files=remote_files, role=role, license_arg=license_name,
                        fallback_license=lic, collect_blobs=collect_blobs)
                    rep["source_kind"] = "GITHUB_RELEASE_CACHE" if is_release else "GITHUB_CACHE"
                    ctx.update({"resolved_path": str(snap), "scanned": True, "cache_repo_root": str(snap),
                                "license_arg": license_name, "expected_remote_files": remote_files,
                                "remote": _remote_status(meta, "github")})
                    return rep, ctx, raw_blobs, side_blobs

            remote_files = (meta["files"] if meta and meta["files"] else [])
            if remote_files:
                # Metadata is known but no byte is local: list the importable files so the user
                # can confirm acquisition. Never downloads here.
                sel_set = set(sel_norm.get("files") or ())
                if sel_set:
                    remote_files = [f for f in remote_files if f["path"] in sel_set]
                files = []
                for i, rf in enumerate(remote_files):
                    fmt = Path(rf["path"]).suffix.lower().lstrip(".")
                    fid = "f" + digest({"remote": rf["path"], "commit": commit_sha})[:24]
                    files.append({"file_id": fid, "id": fid, "name": rf["path"], "path": rf["path"],
                                  "format": fmt, "preview_type": fmt, "previewable": True,
                                  "bytes": rf["bytes"] or 0, "sha256": rf["sha256"], "role": "data",
                                  "shard_index": i, "shard_count": len(remote_files), "row_count": 0, "rows": 0,
                                  "valid_rows": 0, "bad_row_count": 0, "cached": False, "parse_error": None,
                                  "source": {"kind": spec.kind, "locator": spec.locator,
                                             "revision": commit_sha, "path": rf["path"]}})
                blockers = ["REMOTE_FILES_NOT_LOCAL"]
                report = {
                    "source_kind": "GITHUB_RELEASE_METADATA" if is_release else "GITHUB_METADATA",
                    "commit": commit_sha, "license": lic, "license_source": lic_src,
                    "license_info": {"value": lic, "source": lic_src, "files": []},
                    "license_files": [], "card_description": None,
                    "files": files, "total_bytes": sum(f["bytes"] for f in files),
                    "formats": sorted({f["format"] for f in files}),
                    "shards": [f["path"] for f in files], "shard_count": len(files),
                    "missing_shards": [], "missing_files": [], "incomplete_files": [],
                    "rows": 0, "valid_rows": 0, "bad_row_count": 0, "bad_rows": [],
                    "skipped_blank_lines": 0, "fields": [],
                    "distribution": {"rows": 0, "valid_rows": 0, "bad_rows": 0, "skipped_blank_lines": 0,
                                     "directions": {}, "roles": {}, "origins": {}, "categorical": {}, "lengths": {}},
                    "generation_models": {}, "models": [], "prompts": [], "prompt_counts": {},
                    "role_violation": False,
                    "manifest_digest": digest({"scope": "DATASET_REMOTE_MANIFEST", "commit": commit_sha,
                                               "files": [{"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
                                                         for f in files], "license": lic, "role": role,
                                               "selection": sel_norm, "release": is_release}),
                    "usable": False, "trainable": False, "training_blockers": blockers,
                    "quality": {"state": "UNUSABLE", "rows": 0, "valid_rows": 0, "bad_row_count": 0,
                                "bad_row_ratio": 0.0, "training_blockers": blockers, "parse_errors": {}},
                    "errors": ["DATA_FILES_NOT_LOCAL"], "warnings": sorted({"REMOTE_FILES_NOT_CACHED"} | (set() if lic else {"LICENSE_UNDECLARED"})),
                    "state": "REMOTE_METADATA_ONLY", "availability": "REMOTE_METADATA_ONLY",
                }
                ctx.update({"license_arg": license_name, "expected_remote_files": remote_files,
                            "remote": {**_remote_status(meta, "github"), "release": (meta or {}).get("release"),
                                       "truncated": bool((meta or {}).get("truncated"))}})
                return report, ctx, {}, {}

            blockers = ["SOURCE_BYTES_NOT_LOCAL"]
            report = {
                "source_kind": "GITHUB_REMOTE", "commit": commit_sha,
                "license": lic, "license_source": lic_src,
                "license_info": {"value": lic, "source": lic_src, "files": []},
                "license_files": [], "card_description": None, "files": [],
                "total_bytes": 0, "formats": [], "shards": [], "shard_count": 0,
                "missing_shards": [], "missing_files": [], "incomplete_files": [],
                "rows": 0, "valid_rows": 0, "bad_row_count": 0, "bad_rows": [],
                "skipped_blank_lines": 0, "fields": [],
                "distribution": {"rows": 0, "valid_rows": 0, "bad_rows": 0, "skipped_blank_lines": 0,
                                 "directions": {}, "roles": {}, "origins": {}, "categorical": {}, "lengths": {}},
                "generation_models": {}, "models": [], "prompts": [], "prompt_counts": {},
                "role_violation": False,
                "manifest_digest": digest({"scope": "GITHUB_REMOTE_NO_BYTES", "source": spec.to_dict(),
                                           "commit": commit_sha, "license": lic}),
                "usable": False, "trainable": False, "training_blockers": blockers,
                "quality": {"state": "UNUSABLE", "rows": 0, "valid_rows": 0, "bad_row_count": 0,
                            "bad_row_ratio": 0.0, "training_blockers": blockers, "parse_errors": {}},
                "errors": ["DATA_FILES_NOT_LOCAL"] + ([_remote_error_code(meta)] if _remote_error_code(meta) else []),
                "warnings": sorted({"REMOTE_FILES_NOT_CACHED"} | (set() if lic else {"LICENSE_UNDECLARED"})),
                "state": "SOURCE_NOT_LOCAL", "availability": "SOURCE_BYTES_NOT_LOCAL",
            }
            ctx.update({"license_arg": license_name, "remote": _remote_status(meta, "github"),
                        "expected_remote_files": None})
            return report, ctx, {}, {}

        raw_target = override_path if override_path is not None else spec.locator
        try:
            local_p = Path(raw_target).expanduser().resolve(strict=True)
        except OSError as exc:
            raise DatasetImportError("dataset source path not found: " + str(exc)[:120]) from exc
        repo_root, snap_sha = _hf_snapshot_layout(local_p) if local_p.is_dir() else (None, None)
        allowed_real_root = repo_root if repo_root is not None else (local_p if local_p.is_dir() else local_p.parent)
        self._check_approved_local(local_p, approved_list, cache_list, remote_cache_list)
        commit_sha = spec.revision.lower() if spec.revision and _HEX40.fullmatch(spec.revision) else snap_sha
        label = ("HF_CACHE" if repo_root is not None else
                 "GITHUB_CHECKOUT" if spec.kind == "github"
                 else "HF_LOCAL_SCAN" if spec.kind == "huggingface"
                 else "STAGING" if from_staging
                 else "LOCAL")
        rep, raw_blobs, side_blobs = self._inspect_data_tree(
            local_p, allowed_real_root, spec=spec, commit_sha=commit_sha, sel_norm=sel_norm,
            expected_remote_files=None, role=role, license_arg=license_name,
            collect_blobs=collect_blobs)
        rep["source_kind"] = label
        ctx.update({"resolved_path": str(local_p), "scanned": True,
                    "cache_repo_root": str(repo_root) if repo_root is not None else None})
        ctx["locked_hf_license"] = rep["license"] if rep["license_source"] == "HF_CARD" else None
        return rep, ctx, raw_blobs, side_blobs

    # ------------------------------------------------------------------
    # Preview construction, persistence and commit.
    # ------------------------------------------------------------------

    def _build_preview(self, spec, project_id, *, sel_norm, license_name, role, override_path,
                       from_staging=False, cache_roots=None, remote_cache_roots=None,
                       approved_roots=None, provider=None, description=None, prompt=None,
                       mapping=None, metadata=None, name=None, schema_type=None,
                       dataset_id=None, collect_blobs=False, persist=False,
                       locked_hf_license=None):
        rep, ctx, raw_blobs, side_blobs = self._scan_dataset(
            spec, project_id, sel_norm=sel_norm, license_name=license_name, role=role,
            override_path=override_path, from_staging=from_staging, cache_roots=cache_roots,
            remote_cache_roots=remote_cache_roots, approved_roots=approved_roots,
            provider=provider, collect_blobs=collect_blobs, locked_hf_license=locked_hf_license)
        uid = dataset_id if dataset_id is not None else _dataset_uid(name, spec)
        if dataset_id is not None:
            require(isinstance(dataset_id, str) and _DATASET_UID_RE.fullmatch(dataset_id) is not None,
                    "invalid dataset_id")
        default_name = Path(spec.locator).name if spec.kind == "local" else spec.locator.split("/")[-1]
        display_name = (name.strip() if isinstance(name, str) and name.strip() else default_name)[:120]
        desc = description if description is not None else (rep.get("card_description") or "")
        meta_clean = _safe_metadata(metadata)
        map_clean = _safe_mapping(mapping)
        prompt_version = meta_clean.get("prompt_version") if isinstance(meta_clean.get("prompt_version"), str) else None
        blockers = rep["training_blockers"]
        trainable = bool(rep["trainable"])
        body = {
            "schema": DATASET_PREVIEW_SCHEMA, "version": DATASET_IMPORT_VERSION,
            "project_id": project_id, "kind": "dataset",
            "dataset_id": uid, "name": display_name,
            "source": spec.to_dict(), "source_kind": rep["source_kind"],
            "commit": rep["commit"], "source_revision": rep["commit"],
            "requested_revision": spec.revision,
            "license": rep["license"], "license_source": rep["license_source"],
            "license_info": rep["license_info"],
            "files": rep["files"], "file_count": len(rep["files"]), "total_bytes": rep["total_bytes"],
            "formats": rep["formats"], "shards": rep["shards"], "shard_count": rep["shard_count"],
            "missing_shards": rep["missing_shards"], "missing_files": rep["missing_files"],
            "incomplete_files": rep["incomplete_files"],
            "rows": rep["rows"], "row_count": rep["rows"],
            "valid_rows": rep["valid_rows"], "valid_row_count": rep["valid_rows"],
            "bad_row_count": rep["bad_row_count"], "bad_rows": rep["bad_rows"],
            "skipped_blank_lines": rep["skipped_blank_lines"],
            "fields": rep["fields"], "field_names": [f["name"] for f in rep["fields"]],
            "distribution": rep["distribution"], "distributions": rep["distribution"],
            "generation_models": rep["generation_models"], "models": rep["models"],
            "prompts": rep["prompts"], "prompt_counts": rep["prompt_counts"],
            "prompt": prompt, "prompt_version": prompt_version,
            "description": desc, "mapping": map_clean, "metadata": meta_clean,
            "role": role, "schema_type": schema_type, "selection": sel_norm,
            "quality": rep["quality"], "manifest_digest": rep["manifest_digest"],
            "clue_only": False, "usable": bool(rep["usable"]),
            "trainable": trainable, "training_eligible": trainable,
            "training_blockers": list(blockers),
            "state": rep["state"], "availability": rep["availability"],
            "errors": rep["errors"], "warnings": rep["warnings"],
            # What the remote answered and whether the user may explicitly acquire this
            # asset. A preview still downloads nothing and grants no runnable authority.
            "remote": ctx.get("remote"),
            "acquisition": _acquisition_options(rep["state"], bool(rep["usable"]), rep.get("commit"),
                                                rep["files"], rep["total_bytes"],
                                                getattr(self, "max_acquire_bytes", None), ctx.get("expected_remote_files")),
            "missing": list(rep.get("missing") or []),
            "next_actions": list(rep.get("next_actions") or []),
            "runnable": False, "training_authorized": False,
            "data_admission": "BLOCKED" if blockers else "UNKNOWN",
            "download_authorized": False, "acquisition_policy": "NEVER",
        }
        snapshot = {**body, "path": ctx.get("resolved_path"), "preview_digest": digest(body)}
        pv = DatasetImportPreview(snapshot, dict(ctx))
        if persist:
            self._save_preview(pv)
        return pv, raw_blobs, side_blobs

    def preview(self, source=None, project_id="default", *, kind="dataset", revision=None,
                selection=None, license=None, cache_roots=None, remote_cache_roots=None,
                approved_roots=None, provider=None, path=None, staging_dir=None,
                description=None, prompt=None, mapping=None, metadata=None,
                name=None, role="FIT", schema_type=None, dataset_id=None, persist=True):
        _check_project_scope(project_id)
        if kind in (None, "dataset"):
            source_kind_hint = None
        elif kind in ("huggingface", "hf", "github", "local"):
            source_kind_hint = kind
        else:
            require(False, "unsupported import entity kind: " + str(kind))
        require(license is None or (isinstance(license, str) and license == license.strip()
                                    and 0 < len(license) <= 128), "invalid license")
        require(description is None or (isinstance(description, str) and len(description) <= 4096),
                "invalid description")
        require(prompt is None or (isinstance(prompt, str) and len(prompt) <= 8192), "invalid prompt")
        require(name is None or (isinstance(name, str) and 0 < len(name.strip()) <= 120), "invalid name")
        require(schema_type is None or (isinstance(schema_type, str) and 0 < len(schema_type) <= 64),
                "invalid schema_type")
        require(role in ROLES, "invalid dataset role")
        override_path = staging_dir if staging_dir is not None else path
        from_staging = staging_dir is not None
        if isinstance(source, dict) and override_path is None and source.get("kind") != "local":
            if isinstance(source.get("path"), str):
                override_path = source["path"]
        spec = normalize_source(source, kind=source_kind_hint, revision=revision, asset_type="dataset")
        sel_norm = _canonical_dataset_selection(selection)
        pv, _, _ = self._build_preview(
            spec, project_id, sel_norm=sel_norm, license_name=license, role=role,
            override_path=override_path, from_staging=from_staging, cache_roots=cache_roots,
            remote_cache_roots=remote_cache_roots, approved_roots=approved_roots, provider=provider,
            description=description, prompt=prompt, mapping=mapping, metadata=metadata,
            name=name, schema_type=schema_type, dataset_id=dataset_id, persist=persist)
        return pv

    def _save_preview(self, pv):
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO dataset_import_previews(project_id,preview_digest,record_json,context_json)"
                " VALUES(?,?,?,?)",
                (pv["project_id"], pv.preview_digest, canonical(pv.to_dict()).decode(),
                 canonical(pv.context).decode()))

    def _load_preview(self, preview, preview_digest, project_id):
        pv = None
        if isinstance(preview, DatasetImportPreview):
            pv = preview
            if preview_digest is not None:
                require(preview_digest == pv.preview_digest, "preview_digest mismatch with preview")
        elif isinstance(preview, dict):
            pv = DatasetImportPreview(_json_copy(preview), {})
            if preview_digest is not None:
                require(preview_digest == pv.preview_digest, "preview_digest mismatch with preview")
        elif isinstance(preview, str) and preview_digest is None:
            preview_digest = preview
        require(pv is not None or (isinstance(preview_digest, str) and _is_sha256(preview_digest)),
                "preview or 64-hex preview_digest required")
        if pv is None:
            with self._db() as db:
                if project_id is not None:
                    _check_project_scope(project_id)
                    row = db.execute(
                        "SELECT project_id,record_json,context_json FROM dataset_import_previews"
                        " WHERE project_id=? AND preview_digest=?",
                        (project_id, preview_digest)).fetchone()
                    if row is None:
                        # Distinguish unknown from cross-project preview without leaking content.
                        raise DatasetImportConflict("unknown preview_digest for project")
                else:
                    rows = db.execute(
                        "SELECT project_id,record_json,context_json FROM dataset_import_previews"
                        " WHERE preview_digest=?",
                        (preview_digest,)).fetchall()
                    require(len(rows) <= 1, "ambiguous preview_digest across projects; pass project_id")
                    row = rows[0] if rows else None
            require(row is not None, "unknown preview_digest; preview first")
            pv = DatasetImportPreview(loads(row[1]), loads(row[2]))
            if project_id is not None:
                require(pv["project_id"] == project_id, "preview belongs to a different project")
            return pv

        pid = project_id if project_id is not None else pv["project_id"]
        _check_project_scope(pid)
        require(pid == pv["project_id"], "preview belongs to a different project")
        if not pv.context:
            with self._db() as db:
                row = db.execute(
                    "SELECT context_json FROM dataset_import_previews WHERE project_id=? AND preview_digest=?",
                    (pid, pv.preview_digest)).fetchone()
            if row is not None:
                ctx = loads(row[0])
            else:
                spec_kind = pv["source"].get("kind")
                ctx = {"resolved_path": pv.get("path"),
                       "override_path": pv.get("path") if spec_kind == "local" else None,
                       "scanned": pv.get("path") is not None, "cache_repo_root": None,
                       "moving_ref": False, "ref_name": None, "ref_file_sha": None,
                       "license_arg": pv.get("license") if pv.get("license_source") == "CALLER_DECLARED" else None,
                       "expected_remote_files": None, "locked_hf_license": None}
            pv = DatasetImportPreview(pv.snapshot, ctx)
        return pv

    def _lookup_request(self, db, pid, request_key, payload_digest):
        if request_key is None:
            return None
        row = db.execute(
            "SELECT payload_digest,record_json FROM dataset_requests WHERE project_id=? AND request_key=?",
            (pid, request_key)).fetchone()
        if row is None:
            return None
        if row["payload_digest"] != payload_digest:
            raise DatasetImportConflict("request_key already used with different payload")
        return _dataset_revision_from_record(loads(row["record_json"]))

    def commit(self, preview=None, project_id=None, *, preview_digest=None, kind="dataset",
               selection=None, request_key=None, expected_revision=None, dataset_id=None,
               id=None, name=None, license=None, provider=None, path=None, staging_dir=None,
               cache_roots=None, remote_cache_roots=None, approved_roots=None,
               metadata=None, description=None, prompt=None, mapping=None):
        require(kind in (None, "dataset"), "unsupported import entity kind")
        if request_key is not None:
            require(isinstance(request_key, str) and request_key == request_key.strip()
                    and 0 < len(request_key) <= 200, "invalid request_key")
        if expected_revision is not None:
            require(type(expected_revision) is int and expected_revision >= 0, "invalid expected_revision")
        uid_override = dataset_id if dataset_id is not None else id
        if dataset_id is not None and id is not None:
            require(dataset_id == id, "conflicting dataset_id and id")
        if uid_override is not None:
            require(isinstance(uid_override, str) and _DATASET_UID_RE.fullmatch(uid_override) is not None,
                    "invalid explicit dataset id")

        pv = self._load_preview(preview, preview_digest, project_id)
        pid = pv["project_id"]
        payload_digest = digest({
            "preview_digest": pv.preview_digest, "selection": pv["selection"],
            "requested_selection": _canonical_dataset_selection(selection) if selection is not None else None,
            "expected_revision": expected_revision, "dataset_id": uid_override, "name": name,
            "license": license, "metadata": _safe_metadata(metadata) if metadata is not None else None,
            "description": description, "prompt": prompt, "mapping": mapping,
        })
        with self._db() as db:
            replay = self._lookup_request(db, pid, request_key, payload_digest)
        if replay is not None:
            return replay

        if selection is not None and _canonical_dataset_selection(selection) != pv["selection"]:
            raise DatasetImportConflict("selection differs from preview; re-preview required")
        if license is not None and license != pv["license"]:
            raise DatasetImportConflict("license differs from preview; re-preview required")
        if metadata is not None and _safe_metadata(metadata) != pv["metadata"]:
            raise DatasetImportConflict("metadata differs from preview; re-preview required")
        if description is not None and description != pv["description"]:
            raise DatasetImportConflict("description differs from preview; re-preview required")
        if prompt is not None and prompt != pv["prompt"]:
            raise DatasetImportConflict("prompt differs from preview; re-preview required")
        if mapping is not None and _safe_mapping(mapping) != pv["mapping"]:
            raise DatasetImportConflict("mapping differs from preview; re-preview required")
        if not pv["usable"]:
            raise DatasetImportError("dataset preview is not usable for registration", reasons=pv["errors"])
        if not pv.context.get("scanned"):
            raise DatasetImportError("dataset files are not present in local storage or cache")

        # Live re-inspection from controlled source (with sidecar/raw payloads for publication).
        ctx = pv.context
        live_override = ctx.get("override_path")
        spec = SourceSpec.from_dict(pv["source"])
        prov = provider if provider is not None else getattr(self, "provider", None)
        live_pv, raw_blobs, side_blobs = self._build_preview(
            spec, pid, sel_norm=pv["selection"], license_name=ctx.get("license_arg"), role=pv["role"],
            override_path=live_override, from_staging=False, cache_roots=cache_roots,
            remote_cache_roots=remote_cache_roots, approved_roots=approved_roots, provider=prov,
            description=pv["description"], prompt=pv["prompt"],
            mapping=pv["mapping"], metadata=pv["metadata"], name=pv["name"],
            schema_type=pv.get("schema_type"), dataset_id=pv["dataset_id"],
            collect_blobs=True, persist=False, locked_hf_license=ctx.get("locked_hf_license"))
        if (live_pv["manifest_digest"] != pv["manifest_digest"]
                or live_pv["files"] != pv["files"]
                or live_pv["license"] != pv["license"]
                or live_pv["license_source"] != pv["license_source"]
                or live_pv["usable"] != pv["usable"]
                or live_pv["commit"] != pv["commit"]
                or live_pv["description"] != pv["description"]):
            raise DatasetImportConflict("dataset files, shards or license changed since preview; re-preview required")
        if ctx.get("moving_ref") and ctx.get("ref_name") and ctx.get("cache_repo_root") and ctx.get("ref_file_sha"):
            if _read_cache_ref(Path(ctx["cache_repo_root"]), ctx["ref_name"]) != ctx["ref_file_sha"]:
                raise DatasetImportConflict("source revision ref moved since preview; re-preview required")
        if not live_pv["usable"]:
            raise DatasetImportError("dataset preview is not usable for registration", reasons=live_pv["errors"])

        # Publish immutable raw blobs and derived row-index sidecars by content digest.
        for sha_hex, payload in sorted(raw_blobs.items()):
            self._write_blob(sha_hex, payload, ".bin")
        for sha_hex, payload in sorted(side_blobs.items()):
            self._write_blob(sha_hex, payload, ".rows.jsonl")

        uid = uid_override or pv["dataset_id"]
        display_name = (name.strip() if isinstance(name, str) and name.strip() else pv["name"])[:120]
        content_key = digest({"source_kind": pv["source"]["kind"], "source_locator": pv["source"]["locator"],
                              "commit": pv["commit"], "manifest_digest": pv["manifest_digest"],
                              "role": pv["role"]})
        # Fast pre-check before staging creation (re-checked atomically inside write tx).
        with self._db() as db:
            replay = self._lookup_request(db, pid, request_key, payload_digest)
            if replay is not None:
                return replay
            dup_row = db.execute(
                "SELECT record_json FROM dataset_revisions WHERE project_id=? AND id=? AND content_key=?"
                " ORDER BY revision DESC LIMIT 1", (pid, uid, content_key)).fetchone()
        if dup_row is not None and request_key is None:
            return _dataset_revision_from_record(loads(dup_row["record_json"]))

        staging_root = Path(self.root) / "staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".staging-" + uid[:20] + "-", dir=str(staging_root)))
        published_dir = None
        committed = False
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                replay = self._lookup_request(db, pid, request_key, payload_digest)
                if replay is not None:
                    return replay
                dup = db.execute(
                    "SELECT record_json FROM dataset_revisions WHERE project_id=? AND id=? AND content_key=?"
                    " ORDER BY revision DESC LIMIT 1", (pid, uid, content_key)).fetchone()
                if dup is not None:
                    existing = _dataset_revision_from_record(loads(dup["record_json"]))
                    if request_key is not None:
                        db.execute("INSERT INTO dataset_requests(project_id,request_key,payload_digest,record_json)"
                                   " VALUES(?,?,?,?)",
                                   (pid, request_key, payload_digest, canonical(existing.to_dict()).decode()))
                    return existing

                cur = db.execute("SELECT revision FROM dataset_current WHERE project_id=? AND id=?",
                                 (pid, uid)).fetchone()
                current = cur["revision"] if cur is not None else 0
                if expected_revision is not None and current != expected_revision:
                    raise DatasetImportConflict("dataset current revision does not match expected_revision")
                next_rev = current + 1
                prev_digest = None
                if current > 0:
                    prow = db.execute("SELECT digest FROM dataset_revisions WHERE project_id=? AND id=? AND revision=?",
                                      (pid, uid, current)).fetchone()
                    prev_digest = prow["digest"] if prow else None

                file_dicts = []
                for f in live_pv["files"]:
                    fd = FileRef.build(pid, uid, next_rev, f).to_dict()
                    fd["index_sha256"] = f["index_sha256"]
                    fd["index_bytes"] = f["index_bytes"]
                    fd["fields"] = f.get("fields", [])
                    file_dicts.append(fd)
                blockers = list(live_pv["training_blockers"])
                body = {
                    "schema": DATASET_REVISION_SCHEMA, "record_type": "DATASET_REVISION",
                    "project_id": pid, "kind": "dataset", "id": uid, "revision": next_rev,
                    "name": display_name, "description": pv["description"], "role": pv["role"],
                    "schema_type": pv.get("schema_type"),
                    "source": pv["source"], "source_kind": pv["source_kind"], "commit": pv["commit"],
                    "source_revision": pv["commit"], "requested_revision": pv["requested_revision"],
                    "preview_digest": pv.preview_digest, "manifest_digest": pv["manifest_digest"],
                    "license": pv["license"], "license_source": pv["license_source"],
                    "license_info": pv["license_info"],
                    "license_files": pv["license_info"].get("files", []),
                    "files": file_dicts, "file_count": len(file_dicts), "total_bytes": pv["total_bytes"],
                    "formats": pv["formats"], "shards": pv["shards"], "shard_count": pv["shard_count"],
                    "selection": pv["selection"],
                    "rows": pv["rows"], "row_count": pv["rows"],
                    "valid_rows": pv["valid_rows"], "valid_row_count": pv["valid_rows"],
                    "bad_row_count": pv["bad_row_count"], "bad_rows": pv["bad_rows"],
                    "skipped_blank_lines": pv["skipped_blank_lines"],
                    "fields": pv["fields"], "field_names": pv["field_names"],
                    "distribution": pv["distribution"], "distributions": pv["distribution"],
                    "generation_models": pv["generation_models"], "models": pv["models"],
                    "prompts": pv["prompts"], "prompt_counts": pv["prompt_counts"],
                    "prompt": pv["prompt"], "prompt_version": pv.get("prompt_version"),
                    "mapping": pv["mapping"], "metadata": pv["metadata"], "quality": pv["quality"],
                    "base_revision": current if current else None, "previous_digest": prev_digest,
                    "state": "REGISTERED", "usable": True,
                    "trainable": bool(live_pv["trainable"]), "training_eligible": bool(live_pv["trainable"]),
                    "training_blockers": blockers,
                    "data_admission": "BLOCKED" if blockers else "UNKNOWN",
                    "training_authorized": False, "runnable": False, "download_authorized": False,
                    "acquisition_policy": "NEVER",
                }
                rev_digest = digest(body)
                ref_dict = {"project_id": pid, "kind": "dataset", "id": uid,
                            "revision": next_rev, "digest": rev_digest}
                record = {**body, "digest": rev_digest, "ref": ref_dict}
                obj = DatasetRevision(RevisionRef(pid, "dataset", uid, next_rev, rev_digest), record)
                record_json = canonical(obj.to_dict()).decode()

                (stage_dir / "revision.json").write_bytes(record_json.encode("utf-8"))
                pub_root = Path(self.root) / "revisions" / pid
                pub_root.mkdir(parents=True, exist_ok=True)
                published_dir = pub_root / f"{uid}-r{next_rev}-{uuid.uuid4().hex[:12]}"
                # Windows AV/indexer handles can briefly lock the freshly written tree
                # (WinError 5): retry the atomic publish rename with bounded backoff, as the
                # checkpoint and 08B candidate publishes do. Other errors never retry.
                for attempt in range(6):
                    try:
                        os.rename(str(stage_dir), str(published_dir))
                        break
                    except PermissionError:
                        if attempt == 5 or not stage_dir.exists():
                            raise
                        time.sleep(0.05 * (attempt + 1))

                created_at = datetime.now(timezone.utc).isoformat()
                db.execute(
                    "INSERT INTO dataset_revisions(project_id,id,revision,name,content_key,digest,record_json,created_at)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (pid, uid, next_rev, display_name, content_key, rev_digest, record_json, created_at))
                if current == 0:
                    db.execute("INSERT INTO dataset_current(project_id,id,revision) VALUES(?,?,?)",
                               (pid, uid, next_rev))
                else:
                    changed = db.execute(
                        "UPDATE dataset_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                        (next_rev, pid, uid, current)).rowcount
                    if changed != 1:
                        raise DatasetImportConflict("concurrent dataset current pointer update")
                if request_key is not None:
                    db.execute("INSERT INTO dataset_requests(project_id,request_key,payload_digest,record_json)"
                               " VALUES(?,?,?,?)", (pid, request_key, payload_digest, record_json))
            committed = True
            return obj
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            if not committed and published_dir is not None and published_dir.exists():
                shutil.rmtree(published_dir, ignore_errors=True)

    # Method aliases matching module-level/service naming conventions.
    def preview_import(self, *args, **kwargs):
        return self.preview(*args, **kwargs)

    def preview_dataset(self, *args, **kwargs):
        return self.preview(*args, **kwargs)

    def commit_import(self, *args, **kwargs):
        return self.commit(*args, **kwargs)

    def commit_dataset(self, *args, **kwargs):
        return self.commit(*args, **kwargs)

    # ------------------------------------------------------------------
    # Reads, detail history and bounded file preview (always project-scoped).
    # ------------------------------------------------------------------

    def get_dataset(self, project_id, dataset_id, revision=None):
        _check_project_scope(project_id)
        require(isinstance(dataset_id, str) and bool(dataset_id), "dataset id required")
        if revision is not None:
            require(type(revision) is int and revision >= 1, "invalid dataset revision")
        with self._db() as db:
            for col in ("id", "digest"):
                if col == "digest" and not _is_sha256(dataset_id):
                    continue
                sql = f"SELECT r.record_json FROM dataset_revisions r WHERE r.project_id=? AND r.{col}=?"
                params = [project_id, dataset_id]
                if revision is None:
                    sql += (" AND EXISTS(SELECT 1 FROM dataset_current c WHERE c.project_id=r.project_id"
                            " AND c.id=r.id AND c.revision=r.revision)")
                else:
                    sql += " AND r.revision=?"
                    params.append(revision)
                sql += " ORDER BY r.revision DESC LIMIT 1"
                row = db.execute(sql, params).fetchone()
                if row is not None:
                    return _dataset_revision_from_record(loads(row["record_json"]))
        raise KeyError("dataset revision not found")

    def list_datasets(self, project_id, limit=50, *, cursor=None, filter=None):
        _check_project_scope(project_id)
        require(type(limit) is int and 1 <= limit <= 100, "invalid dataset list limit")
        require(filter is None or (isinstance(filter, str) and len(filter) <= 128), "invalid dataset filter")
        cur_pair = None
        if cursor is not None:
            require(isinstance(cursor, str) and 0 < len(cursor) <= 512, "invalid cursor")
            try:
                obj = loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
            except Exception as exc:
                raise ContractError("invalid cursor encoding") from exc
            require(type(obj) is dict and set(obj) == {"created_at", "id"}
                    and isinstance(obj["created_at"], str) and isinstance(obj["id"], str),
                    "cursor must carry created_at and id")
            cur_pair = (obj["created_at"], obj["id"])

        sql = ("SELECT r.record_json, r.created_at, r.id FROM dataset_revisions r "
               "JOIN dataset_current c ON c.project_id=r.project_id AND c.id=r.id AND c.revision=r.revision "
               "WHERE r.project_id=?")
        params = [project_id]
        if filter:
            esc = filter.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += " AND (r.name LIKE ? ESCAPE '\\' OR r.id LIKE ? ESCAPE '\\')"
            params.extend(["%" + esc + "%", "%" + esc + "%"])
        if cur_pair is not None:
            sql += " AND (r.created_at < ? OR (r.created_at = ? AND r.id < ?))"
            params.extend([cur_pair[0], cur_pair[0], cur_pair[1]])
        sql += " ORDER BY r.created_at DESC, r.id DESC LIMIT ?"
        params.append(limit + 1)
        with self._db() as db:
            rows = db.execute(sql, params).fetchall()
        has_more = len(rows) > limit
        kept = rows[:limit]
        items = [_dataset_revision_from_record(loads(r["record_json"])).to_dict() for r in kept]
        next_cursor = None
        if has_more and kept:
            last = kept[-1]
            next_cursor = base64.urlsafe_b64encode(
                canonical({"created_at": last["created_at"], "id": last["id"]})).decode("ascii")
        return {"scope": "DATASET_REVISION_LIST", "project_id": project_id, "items": items,
                "returned": len(items), "next": next_cursor, "next_cursor": next_cursor,
                "training_authorized": False}

    def dataset_revisions(self, project_id, dataset_id):
        _check_project_scope(project_id)
        require(isinstance(dataset_id, str) and bool(dataset_id), "dataset id required")
        with self._db() as db:
            rows = db.execute(
                "SELECT record_json FROM dataset_revisions WHERE project_id=? AND id=? ORDER BY revision DESC",
                (project_id, dataset_id)).fetchall()
        return [_dataset_revision_from_record(loads(r["record_json"])) for r in rows]

    def list_dataset_revisions(self, project_id, dataset_id):
        return self.dataset_revisions(project_id, dataset_id)

    def get_dataset_detail(self, project_id, dataset_id, revision=None):
        rev = self.get_dataset(project_id, dataset_id, revision=revision)
        pid, uid, rnum = rev.ref.project_id, rev.ref.id, rev.ref.revision
        with self._db() as db:
            urows = db.execute(
                "SELECT record_json FROM dataset_usage WHERE project_id=? AND dataset_id=? AND revision=?"
                " ORDER BY created_at DESC, id DESC", (pid, uid, rnum)).fetchall()
            rrows = db.execute(
                "SELECT record_json FROM dataset_repairs WHERE project_id=? AND dataset_id=? AND revision=?"
                " ORDER BY created_at DESC, id DESC", (pid, uid, rnum)).fetchall()
            vrows = db.execute(
                "SELECT revision, digest, created_at, record_json FROM dataset_revisions"
                " WHERE project_id=? AND id=? ORDER BY revision DESC", (pid, uid)).fetchall()
            crows = db.execute("SELECT revision FROM dataset_current WHERE project_id=? AND id=?",
                               (pid, uid)).fetchone()
        usage = [loads(r["record_json"]) for r in urows]
        repairs = [loads(r["record_json"]) for r in rrows]
        versions = []
        for vr in vrows:
            rec = loads(vr["record_json"])
            versions.append({"revision": rec["revision"], "digest": rec["digest"],
                             "created_at": vr["created_at"], "row_count": rec["row_count"],
                             "trainable": rec["trainable"], "base_revision": rec.get("base_revision")})
        return {**rev.to_dict(), "scope": "DATASET_REVISION_DETAIL",
                "usage_history": usage, "repair_history": repairs, "versions": versions,
                "version_count": len(versions),
                "current_revision": crows["revision"] if crows else rnum}

    def dataset_detail(self, *args, **kwargs):
        return self.get_dataset_detail(*args, **kwargs)

    def preview_file(self, project_id, dataset_id=None, file_id=None, *, revision=None,
                     offset=0, limit=50, id=None):
        _check_project_scope(project_id)
        dsid = dataset_id if dataset_id is not None else id
        require(isinstance(dsid, str) and _DATASET_UID_RE.fullmatch(dsid) is not None, "invalid dataset_id")
        require(isinstance(file_id, str) and _FILE_ID_RE.fullmatch(file_id) is not None, "invalid file_id")
        require(type(offset) is int and offset >= 0, "invalid preview offset")
        require(type(limit) is int and 1 <= limit <= _MAX_FILE_PREVIEW_LIMIT, "invalid preview limit")
        if revision is not None:
            require(type(revision) is int and revision >= 1, "invalid dataset revision")

        rev = self.get_dataset(project_id, dsid, revision=revision)
        entry = next((f for f in rev["files"] if f["file_id"] == file_id), None)
        if entry is None:
            raise KeyError("file not found in dataset revision")

        sidecar = self._blob_path(entry["index_sha256"], ".rows.jsonl")
        require(sidecar.is_file() and not sidecar.is_symlink(), "dataset preview index missing")
        require(sidecar.stat().st_size == entry["index_bytes"]
                and _sha256_file(sidecar, max_bytes=MAX_BYTES) == entry["index_sha256"],
                "dataset preview index drift")

        items = []
        has_more = False
        skipped = 0
        with sidecar.open("rb") as stream:
            for raw_line in stream:
                if not raw_line.strip():
                    continue
                if skipped < offset:
                    skipped += 1
                    continue
                if len(items) < limit:
                    it = loads(raw_line.decode("utf-8"))
                    rec = it.get("record")
                    if isinstance(rec, dict) and isinstance(rec.get("text"), str):
                        it["text"] = rec["text"]
                    items.append(it)
                else:
                    has_more = True
                    break
        next_off = offset + len(items) if has_more else None
        file_source = {**entry.get("source", {}), "path": entry["path"], "sha256": entry["sha256"]}
        return {
            "scope": "DATASET_FILE_PREVIEW", "project_id": project_id,
            "dataset_id": dsid, "id": dsid, "revision": rev.ref.revision,
            "dataset_digest": rev.ref.digest, "file_id": file_id,
            "file": entry, "format": entry["format"], "preview_type": entry["preview_type"],
            "previewable": entry["previewable"], "fields": entry.get("fields", []),
            "source": rev["source"], "file_source": file_source,
            "offset": offset, "limit": limit, "total": entry["row_count"],
            "total_rows": entry["row_count"], "returned": len(items),
            "items": items, "rows": items, "records": items,
            "next": next_off, "next_offset": next_off, "has_more": has_more,
            "bad_row_count": entry["bad_row_count"],
            "training_authorized": False, "training_authorized_note": "preview only; never training admission",
            "download_authorized": False,
        }

    def preview_dataset_file(self, *args, **kwargs):
        return self.preview_file(*args, **kwargs)

    def file_preview(self, *args, **kwargs):
        return self.preview_file(*args, **kwargs)

    # ------------------------------------------------------------------
    # Usage / repair history and fail-closed training eligibility gate.
    # ------------------------------------------------------------------

    def record_dataset_usage(self, project_id, dataset_id, *, kind="TRAIN_RUN", revision=None,
                             run_id=None, plan_id=None, ref=None, note=None, metadata=None):
        _check_project_scope(project_id)
        require(isinstance(kind, str) and re.fullmatch(r"[A-Za-z0-9_:-]{1,64}", kind) is not None,
                "invalid usage kind")
        for label, val in (("run_id", run_id), ("plan_id", plan_id), ("ref", ref)):
            require(val is None or (isinstance(val, str) and 0 < len(val) <= 256), "invalid " + label)
        require(note is None or (isinstance(note, str) and len(note) <= 4096), "invalid usage note")
        rev = self.get_dataset(project_id, dataset_id, revision=revision)
        body = {"schema": "xmodel-ext-dataset-usage-v1", "project_id": project_id,
                "dataset_id": rev.ref.id, "revision": rev.ref.revision, "kind": kind,
                "run_id": run_id, "plan_id": plan_id, "ref": ref, "note": note,
                "metadata": _safe_metadata(metadata), "training_authorized": False}
        created_at = datetime.now(timezone.utc).isoformat()
        full = {**body, "created_at": created_at}
        uid_digest = digest(full)
        rec = {**body, "usage_id": uid_digest, "created_at": created_at}
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO dataset_usage(id,project_id,dataset_id,revision,record_json,created_at)"
                       " VALUES(?,?,?,?,?,?)",
                       (uid_digest, project_id, rev.ref.id, rev.ref.revision,
                        canonical(rec).decode(), created_at))
        return rec

    def record_usage(self, *args, **kwargs):
        return self.record_dataset_usage(*args, **kwargs)

    def record_dataset_repair(self, project_id, dataset_id, *, note, revision=None, mapping=None, metadata=None):
        _check_project_scope(project_id)
        require(isinstance(note, str) and 0 < len(note.strip()) <= 4096, "repair note required")
        rev = self.get_dataset(project_id, dataset_id, revision=revision)
        body = {"schema": "xmodel-ext-dataset-repair-v1", "project_id": project_id,
                "dataset_id": rev.ref.id, "revision": rev.ref.revision, "note": note.strip(),
                "mapping": _safe_mapping(mapping), "metadata": _safe_metadata(metadata),
                "training_authorized": False}
        created_at = datetime.now(timezone.utc).isoformat()
        rid = digest({**body, "created_at": created_at})
        rec = {**body, "repair_id": rid, "created_at": created_at}
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO dataset_repairs(id,project_id,dataset_id,revision,record_json,created_at)"
                       " VALUES(?,?,?,?,?,?)",
                       (rid, project_id, rev.ref.id, rev.ref.revision,
                        canonical(rec).decode(), created_at))
        return rec

    def record_repair(self, *args, **kwargs):
        return self.record_dataset_repair(*args, **kwargs)

    def require_training_eligible(self, project_id, dataset_id, revision=None):
        """Refuse bad/quarantined candidates; never substitutes external admission."""
        rev = self.get_dataset(project_id, dataset_id, revision=revision)
        if rev["training_blockers"] or not rev["trainable"]:
            raise DatasetImportError("dataset revision is quarantined from training",
                                     reasons=rev["training_blockers"])
        return {"project_id": project_id, "dataset_id": rev.ref.id, "revision": rev.ref.revision,
                "digest": rev.ref.digest, "quality_gate": "PASS_CANDIDATE_ONLY",
                "training_blockers": [], "training_authorized": False,
                "data_admission": rev["data_admission"],
                "note": "Quality-clean candidate only; external FIT admission still required"}

    def assert_trainable(self, project_id, dataset_id, revision=None):
        return self.require_training_eligible(project_id, dataset_id, revision=revision)
