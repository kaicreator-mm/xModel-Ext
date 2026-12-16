"""AR01 immutable local asset index. No weight copies or automatic acquisition.

SQLite stores content/lineage metadata. All actual reloads are format-specific
and check current bytes; a registration alone is never runnable qualification.
"""
from pathlib import Path
import sqlite3
from contextlib import contextmanager
from ...contracts import canonical,digest,loads,require
from ...contracts.identity import sha256
from ...adapters.training import _files

KINDS={"BASE_MODEL","FULL_MODEL","PRUNED_MODEL","PEFT_ADAPTER","XMODEL_INT8"}

class ArtifactRegistry:
    def __init__(self,database,asset_root):
        self.root=Path(asset_root).resolve(strict=True)
        require(self.root.is_dir(),"asset root required")
        self.db=Path(database).resolve()
        require(not self.db.is_relative_to(self.root),"registry database must be outside weight root")
        with self._connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS artifacts (project TEXT NOT NULL, id TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY(project,id))")

    @contextmanager
    def _connect(self):
        connection=sqlite3.connect(self.db)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _path(self,path):
        p=Path(path)
        require(not p.is_symlink(),"symlink asset root unsupported")
        p=p.resolve(strict=True)
        require(p.is_dir() and p.is_relative_to(self.root) and p!=self.root,"asset outside selected root")
        return p

    def _record(self,project,asset_id):
        sha256(asset_id)
        with self._connect() as c:
            row=c.execute("SELECT record FROM artifacts WHERE project=? AND id=?",(project,asset_id)).fetchone()
        if row is None:raise KeyError(asset_id)
        r=loads(row[0])
        require(digest({k:v for k,v in r.items() if k!="asset_id"})==asset_id,"registry record changed")
        return r

    def register(self,project,path,kind,*,parent_id=None,recipe_digest=None,dataset_digest=None,evaluation_digest=None):
        require(isinstance(project,str) and bool(project.strip()) and kind in KINDS,"invalid artifact identity")
        p=self._path(path);entries=_files(p);names={x["path"] for x in entries}
        require(not any(Path(n).suffix in {".py",".so",".bin",".pt",".pkl",".pth"} for n in names),"unsafe or unsupported artifact format")
        if kind=="PEFT_ADAPTER":
            require({"adapter_config.json","adapter_model.safetensors"}<=names,"adapter files required")
        elif kind=="XMODEL_INT8":
            require({"config.json","packed.safetensors","quantization.json","tokenizer.json"}<=names,"packed files required")
        else:
            require({"config.json","model.safetensors","tokenizer.json"}<=names,"native model files required")
        if kind=="BASE_MODEL":
            require(parent_id is None,"base cannot have parent")
        else:
            require(parent_id is not None and recipe_digest is not None,"derived asset lineage required")
            parent=self.verify(project,parent_id)
            require(parent["kind"] in {"BASE_MODEL","FULL_MODEL","PRUNED_MODEL"},"incompatible parent format")
            require(parent["path"]!=str(p),"parent and child path identical")
        for v in (recipe_digest,dataset_digest,evaluation_digest):
            if v is not None:sha256(v)
        body={"project":project,"kind":kind,"path":str(p),"artifact_digest":digest(entries),
              "file_bytes":sum(x["bytes"] for x in entries),"files":entries,"parent_id":parent_id,
              "recipe_digest":recipe_digest,"dataset_digest":dataset_digest,"evaluation_digest":evaluation_digest}
        r={**body,"asset_id":digest(body)}
        with self._connect() as c:
            c.execute("INSERT OR IGNORE INTO artifacts(project,id,record) VALUES(?,?,?)",
                      (project,r["asset_id"],canonical(r).decode()))
        return r

    def catalog(self,project):
        """Metadata-only listing; verify individual bytes explicitly on demand."""
        with self._connect() as c:
            ids=[r[0] for r in c.execute("SELECT id FROM artifacts WHERE project=? ORDER BY rowid",(project,))]
        records=[]
        for aid in ids:
            r=self._record(project,aid)
            # Do not disclose assets registered in another approved root.
            if Path(r["path"]).is_relative_to(self.root):
                records.append({**r,"availability":"NOT_RECHECKED","runnable":False})
        return {"scope":"ARTIFACT_CATALOG","records":records,"runnable":False}

    def verify(self,project,asset_id):
        r=self._record(project,asset_id)
        p=self._path(r["path"])
        require(_files(p)==r["files"],"artifact missing or changed")
        return r

    def status(self,project,asset_id):
        r=self._record(project,asset_id)
        try:self.verify(project,asset_id)
        except (OSError,ValueError):return {**r,"availability":"MISSING_OR_CHANGED","runnable":False}
        return {**r,"availability":"LOCAL_BYTES_VERIFIED","runnable":False}

    def lineage(self,project,asset_id):
        result=[];seen=set()
        while asset_id is not None:
            require(asset_id not in seen,"lineage cycle")
            seen.add(asset_id);r=self._record(project,asset_id);result.append(r)
            asset_id=r["parent_id"]
        return result

    def reload_probe(self,project,asset_id,prompt):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        require(isinstance(prompt,str) and 0<len(prompt.strip())<=512,"bounded prompt required")
        r=self.verify(project,asset_id);p=Path(r["path"])
        if r["kind"]=="XMODEL_INT8":
            from ...adapters.quantization.ptq import reload_int8_cpu
            model,tok=reload_int8_cpu(p,r["artifact_digest"])
        else:
            base=self.verify(project,r["parent_id"]) if r["kind"]=="PEFT_ADAPTER" else r
            require(base["kind"] in {"BASE_MODEL","FULL_MODEL","PRUNED_MODEL"},"native base required")
            path=Path(base["path"])
            model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).cpu().eval()
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
            if r["kind"]=="PEFT_ADAPTER":
                from peft import PeftModel
                model=PeftModel.from_pretrained(model,str(p),is_trainable=False,local_files_only=True).eval()
                # Adapter tokenizer is an optional explicit export, otherwise use base.
                if (p/"tokenizer.json").is_file():
                    tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
                self.verify(project,base["asset_id"])
        with torch.inference_mode():
            logits=model(**tok(prompt,return_tensors="pt")).logits
        require(torch.isfinite(logits).all().item(),"nonfinite reload")
        self.verify(project,asset_id)
        body={"scope":"ARTIFACT_NATIVE_RELOAD","asset_id":asset_id,"artifact_digest":r["artifact_digest"],
              "format":r["kind"],"finite":True,"logits_shape":list(logits.shape),
              "selected_model_qualified":False}
        return {**body,"receipt_digest":digest(body)}
