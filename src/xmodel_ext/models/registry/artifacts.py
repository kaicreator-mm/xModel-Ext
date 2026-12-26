"""AR01 immutable local asset index. No weight copies or automatic acquisition.

SQLite stores content/lineage metadata. All actual reloads are format-specific
and check current bytes; a registration alone is never runnable qualification.
"""
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from ...contracts import canonical,digest,loads,require
from ...contracts.identity import sha256
from ...adapters.training import _files

KINDS={"BASE_MODEL","FULL_MODEL","PRUNED_MODEL","PEFT_ADAPTER","XMODEL_INT8"}

# The new-process reload probe gets an ALLOW-LISTED environment: OS basics needed to
# start the interpreter plus runtime tuning prefixes; secret-like names are dropped even
# inside allowed prefixes (e.g. HF_TOKEN). Tool tokens and session metadata stay in the
# parent (base review P3).
_RELOAD_PROBE_ENV_EXACT=frozenset({
    "PATH","PATHEXT","SYSTEMROOT","WINDIR","COMSPEC","SYSTEMDRIVE","TEMP","TMP","TMPDIR",
    "USERPROFILE","HOME","APPDATA","LOCALAPPDATA","PROGRAMDATA","PROGRAMFILES","PROGRAMFILES(X86)",
    "PROGRAMW6432","COMMONPROGRAMFILES","COMMONPROGRAMFILES(X86)","COMMONPROGRAMW6432","ALLUSERSPROFILE",
    "HOMEDRIVE","HOMEPATH","USERNAME","USERDOMAIN","USER","LOGONSERVER","SESSIONNAME","OS",
    "PROCESSOR_ARCHITECTURE","NUMBER_OF_PROCESSORS","SHELL","LANG","TZ",
})
_RELOAD_PROBE_ENV_PREFIXES=("LC_","PYTHON","CUDA","NVIDIA","LD_LIBRARY_PATH","DYLD_","SSL_CERT",
                            "REQUESTS_CA","CURL_CA","VIRTUAL_ENV","CONDA","OMP_","MKL_","KMP_",
                            "TORCH","XDG_","HF_","TRANSFORMERS_")
_RELOAD_PROBE_SECRET_ENV_HINTS=("TOKEN","SECRET","PASSWORD","PASSPHRASE","PASS","API_KEY","APIKEY",
                                 "PRIVATE_KEY","CREDENTIAL","AUTH","COOKIE")


def _reload_probe_child_env(pkg_root):
    env={}
    for name,value in os.environ.items():
        upper=name.upper()
        allowed=(upper in _RELOAD_PROBE_ENV_EXACT
                 or any(upper.startswith(prefix) for prefix in _RELOAD_PROBE_ENV_PREFIXES))
        if allowed and not any(hint in upper for hint in _RELOAD_PROBE_SECRET_ENV_HINTS):
            env[name]=value
    env["PYTHONPATH"]=pkg_root
    env["PYTHONUTF8"]="1";env["PYTHONIOENCODING"]="utf-8";env["PYTHONDONTWRITEBYTECODE"]="1"
    env["HF_HUB_OFFLINE"]="1";env["TRANSFORMERS_OFFLINE"]="1"
    return env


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

    def reload_probe_checked(self,project,asset_id,prompt,*,expected_artifact_digest=None):
        r=self.verify(project,asset_id)
        if expected_artifact_digest is not None:
            require(isinstance(expected_artifact_digest,str) and len(expected_artifact_digest)==64,
                    "expected_artifact_digest must be 64-hex")
            require(r["artifact_digest"]==expected_artifact_digest,"artifact digest does not match expected digest")
        probe=self.reload_probe(project,asset_id,prompt)
        require(probe["artifact_digest"]==r["artifact_digest"] and probe["asset_id"]==asset_id,
                "reload probe identity mismatch")
        return probe

    def reload_probe_checked_mode(self,project,asset_id,prompt,*,mode="new_process",expected_artifact_digest=None,timeout=300):
        require(mode in ("new_process","in_process"),"reload mode must be new_process or in_process")
        require(type(timeout) in (int,float) and not isinstance(timeout,bool) and 1<=timeout<=1800,
                "invalid reload timeout")
        r=self.verify(project,asset_id)
        if expected_artifact_digest is not None:
            require(isinstance(expected_artifact_digest,str) and len(expected_artifact_digest)==64,
                    "expected_artifact_digest must be 64-hex")
            require(r["artifact_digest"]==expected_artifact_digest,"artifact digest does not match expected digest")
        if mode=="in_process":
            probe=self.reload_probe_checked(project,asset_id,prompt,
                                            expected_artifact_digest=expected_artifact_digest)
            return {"scope":"ARTIFACT_NATIVE_RELOAD_MODE","mode":"in_process","process_isolated":False,
                    "server_pid":os.getpid(),"child_pid":None,"exit_code":0,"receipt":probe,
                    "asset_id":asset_id,"artifact_digest":probe["artifact_digest"],
                    "selected_model_qualified":False,"runnable":False,"training_authorized":False}
        return self.reload_probe_new_process(project,asset_id,prompt,
                                             expected_artifact_digest=expected_artifact_digest,timeout=timeout)

    def reload_probe_new_process(self,project,asset_id,prompt,*,expected_artifact_digest=None,timeout=300):
        """Run reload_probe in a fresh Python subprocess with fixed module argv.

        Verifies bytes before and after the child runs, never trusts caller
        receipts and requires the child PID to differ from this process PID.
        """
        r=self.verify(project,asset_id)
        if expected_artifact_digest is not None:
            require(isinstance(expected_artifact_digest,str) and len(expected_artifact_digest)==64,
                    "expected_artifact_digest must be 64-hex")
            require(r["artifact_digest"]==expected_artifact_digest,"artifact digest does not match expected digest")
        require(isinstance(prompt,str) and 0<len(prompt.strip())<=512,"bounded prompt required")
        pkg_root=str(Path(__file__).resolve().parents[3])
        spec={"version":"artifact-reload-probe-v1","database":str(self.db),"asset_root":str(self.root),
              "project":project,"asset_id":asset_id,"prompt":prompt,
              "expected_artifact_digest":expected_artifact_digest}
        env=_reload_probe_child_env(pkg_root)
        with tempfile.TemporaryDirectory(prefix="xmodel-reload-probe-") as tmp:
            spec_path=Path(tmp)/"probe-spec.json"
            spec_path.write_bytes(canonical(spec))
            proc=subprocess.run(
                [sys.executable,"-P","-m","xmodel_ext.models.registry.artifacts","--reload-probe",str(spec_path)],
                capture_output=True,text=True,encoding="utf-8",errors="replace",
                timeout=timeout,check=False,shell=False,env=env,cwd=tmp)
        if proc.returncode!=0:
            lines=[ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
            tail=lines[-1][:300] if lines else ("exit code "+str(proc.returncode))
            raise ValueError("new-process reload probe failed: "+tail)
        payload=None
        for line in reversed((proc.stdout or "").splitlines()):
            line=line.strip()
            if not line:continue
            try: candidate=loads(line)
            except Exception: continue
            if isinstance(candidate,dict) and "receipt" in candidate:
                payload=candidate;break
        require(type(payload) is dict and type(payload.get("child_pid")) is int and payload["child_pid"]>0,
                "new-process reload probe returned invalid envelope")
        child_pid=payload["child_pid"]
        require(child_pid!=os.getpid(),"reload probe child_pid must differ from server pid")
        probe=payload.get("receipt")
        require(type(probe) is dict and probe.get("scope")=="ARTIFACT_NATIVE_RELOAD",
                "new-process reload probe scope invalid")
        body={k:v for k,v in probe.items() if k!="receipt_digest"}
        require(probe.get("receipt_digest")==digest(body),"new-process reload receipt digest mismatch")
        require(probe.get("asset_id")==asset_id and probe.get("artifact_digest")==r["artifact_digest"],
                "new-process reload artifact identity mismatch")
        require(probe.get("finite") is True and probe.get("selected_model_qualified") is False,
                "new-process reload probe returned non-finite or qualified claim")
        # Re-verify current bytes after child exit so swapped files cannot pass.
        self.verify(project,asset_id)
        return {"scope":"ARTIFACT_NATIVE_RELOAD_MODE","mode":"new_process","process_isolated":True,
                "server_pid":os.getpid(),"child_pid":child_pid,"exit_code":0,"receipt":probe,
                "asset_id":asset_id,"artifact_digest":probe["artifact_digest"],
                "selected_model_qualified":False,"runnable":False,"training_authorized":False}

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


def _reload_probe_child(argv):
    import json
    if len(argv)!=2 or argv[0]!="--reload-probe":
        return 64
    p=Path(argv[1])
    if not p.is_absolute() or not p.is_file() or p.is_symlink():
        return 64
    try:
        spec=loads(p.read_bytes().decode("utf-8"))
        expected={"version","database","asset_root","project","asset_id","prompt","expected_artifact_digest"}
        if not isinstance(spec,dict) or set(spec)!=expected or spec["version"]!="artifact-reload-probe-v1":
            return 64
        reg=ArtifactRegistry(spec["database"],spec["asset_root"])
        if str(reg.root)!=str(Path(spec["asset_root"]).resolve()) or reg.db!=Path(spec["database"]).resolve():
            return 66
        probe=reg.reload_probe_checked(spec["project"],spec["asset_id"],spec["prompt"],
                                       expected_artifact_digest=spec["expected_artifact_digest"])
        sys.stdout.write(json.dumps({"child_pid":os.getpid(),"receipt":probe},ensure_ascii=False)+"\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stderr.write(type(exc).__name__+": "+str(exc)[:300]+"\n")
        sys.stderr.flush()
        return 1


if __name__=="__main__":
    raise SystemExit(_reload_probe_child(sys.argv[1:]))
