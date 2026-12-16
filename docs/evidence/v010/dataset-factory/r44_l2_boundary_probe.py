"""R4.4 L2 focused architecture witness; not a production implementation.
Run on the pinned inherited checkout with PYTHONPATH=src:tests/adapters.
No external provider call, weights download, or actual admission.
"""
import json, os, sqlite3, subprocess, sys, tempfile, unittest
from pathlib import Path
from contextlib import closing
from hashlib import sha256
from datasets import Dataset, Features, Value, Sequence, load_from_disk, load_dataset, concatenate_datasets
from xmodel_ext.contracts import canonical,digest,require,ModelRef,ProviderModelRef,DatasetManifest,record_identity
from xmodel_ext.data.inventory import DataView,fit_prompts
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.generation import GenerationRequest,TransformersAdapter
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
from test_physical_ptq import fixture

H="a"*64
FIELDS={"translation":("source","target"),"instruction":("instruction","input","output"),
        "corpus":("text",),"calibration":("source",)}
def dataset(kind,rows):
    features=Features({**{k:Value("string") for k in ("id","group","role","origin",*FIELDS[kind])},
                       "ancestor_families":Sequence(Value("string"))})
    for r in rows:
        require(set(r)==set(features),"schema mismatch")
        require(r["role"] in {"FIT","DEV_SELECTION","INDEPENDENT_EVAL","RETENTION"},"role")
        require(bool(r["ancestor_families"]) and r["group"] in r["ancestor_families"],"ancestry missing")
        require(kind!="calibration" or r["role"]=="FIT","calibration must be FIT")
    return Dataset.from_list(rows,features=features)
def check_partitions(datasets):
    ids={};families={};texts={}
    for ds in datasets:
        for r in ds:
            role=r["role"];require(r["id"] not in ids,"row duplicate")
            ids[r["id"]]=role
            for family in r["ancestor_families"]:
                require(families.setdefault(family,role)==role,"cross-role ancestry")
            # Conservative exact-normalized input/text overlap across roles.
            inp=r.get("source",r.get("text",r.get("instruction","")))
            key=" ".join(inp.casefold().split())
            require(texts.setdefault(key,role)==role,"cross-role text")
def identity(kind,ds):
    return digest({"schema_version":2,"kind":kind,"features":ds.features.to_dict(),"rows":list(ds)})
def training(ds,kind):
    require(kind in {"translation","instruction","corpus"} and all(r["role"]=="FIT" for r in ds),"not training view")
    return list(ds)
def row(id,group,role,source,target):
    return dict(id=id,group=group,role=role,origin="synthetic",ancestor_families=[group],source=source,target=target)

# Minimal SQLite reservation witness. No scheduling implementation or network idempotency claim.
def connect(path):
    c=sqlite3.connect(path,timeout=10,isolation_level=None)
    c.execute("PRAGMA synchronous=FULL")
    c.execute("CREATE TABLE IF NOT EXISTS attempts(run TEXT,request TEXT,n INTEGER,state TEXT,reserved INTEGER,result TEXT,PRIMARY KEY(run,request,n))")
    return c
def reserve(c,run,key,tokens,*,retry=False):
    c.execute("BEGIN IMMEDIATE")
    try:
        rows=c.execute("SELECT n,state FROM attempts WHERE run=? AND request=? ORDER BY n",(run,key)).fetchall()
        if rows:
            require(retry and rows[-1][1] in {"UNKNOWN","NOT_SENT"},"explicit retry decision required")
        count,total=c.execute("SELECT COUNT(*),COALESCE(SUM(reserved),0) FROM attempts WHERE run=?",(run,)).fetchone()
        require(count<3 and total+tokens<=30 and len(rows)<2,"attempt or token budget exhausted")
        n=len(rows)+1;c.execute("INSERT INTO attempts VALUES(?,?,?,'RESERVED',?,NULL)",(run,key,n,tokens));c.commit();return n
    except BaseException:c.rollback();raise
def transition(c,run,key,n,old,new,result=None):
    cur=c.execute("UPDATE attempts SET state=?,result=? WHERE run=? AND request=? AND n=? AND state=?",
                  (new,result,run,key,n,old))
    require(cur.rowcount==1,"invalid state transition")
def recover(c):
    # Single local executor, no other live worker in this witness.
    c.execute("UPDATE attempts SET state='NOT_SENT' WHERE state='RESERVED'")
    c.execute("UPDATE attempts SET state='UNKNOWN' WHERE state='IN_FLIGHT'")
def task_key(project,source,request):
    return digest({"project":project,"namespace":"engineering_fixture","source":source,
                   "task":"structured-translation-v1","schema":"translation-v2",
                   "prompt_version":"p1","request":request.identity})
def execute(provider,request):
    require(provider.identity==request.model and provider.route_digest==request.route_digest,"route mismatch")
    result=provider.generate(request)
    require(result["id"]==request.row_id and result["status"] in {"COMPLETE","LENGTH","UNKNOWN","FAILED","BLOCKED","CANCELLED"},"result mismatch")
    return result

def crash_child(db,mark,mode):
    c=connect(db);key="request-"+mode
    n=reserve(c,"r",key,10)
    if mode=="before_send":os._exit(17)
    transition(c,"r",key,n,"RESERVED","IN_FLIGHT")
    # Controlled transport records one accepted request, then process dies.
    with open(mark,"a") as f:f.write(key+"\n");f.flush();os.fsync(f.fileno())
    os._exit(18)

class L2Witness(unittest.TestCase):
    def test_native_arrow_parquet_and_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fit=dataset("translation",[row("f","fam-f","FIT","hello","world")])
            dev=dataset("translation",[row("d","fam-d","DEV_SELECTION","other","reference")])
            check_partitions([fit,dev])
            for kind,ds in (("translation",fit),("instruction",dataset("instruction",[dict(id="i",group="fam-i",role="FIT",origin="synthetic",ancestor_families=["fam-i"],instruction="explain",input="",output="answer")]))):
                x=root/(kind+"-arrow");ds.save_to_disk(x);a=load_from_disk(x)
                p=root/(kind+".parquet");ds.to_parquet(p)
                b=load_dataset("parquet",data_files=str(p),split="train",cache_dir=str(root/"cache"))
                self.assertEqual(identity(kind,ds),identity(kind,a))
                self.assertEqual(identity(kind,ds),identity(kind,b))
                print("ROUNDTRIP",kind,identity(kind,ds),sha256(p.read_bytes()).hexdigest())
            derived=fit.map(lambda r:{**r,"id":"f-repair","target":"repaired"},load_from_cache_file=False)
            combined=concatenate_datasets([fit,derived])
            self.assertEqual(len(combined.filter(lambda r:r["role"]=="FIT")),2)
            self.assertEqual(derived[0]["ancestor_families"],fit[0]["ancestor_families"])
            leak=dataset("translation",[{**row("new","new-family","RETENTION","paraphrased","held"),"ancestor_families":["new-family","fam-f"]}])
            with self.assertRaises(ValueError):check_partitions([fit,leak])
            overlap=dataset("translation",[row("new2","fam-other","DEV_SELECTION"," HELLO ","held")])
            with self.assertRaises(ValueError):check_partitions([fit,overlap])
            with self.assertRaises(ValueError):training(dev,"translation")
            cal=dataset("calibration",[dict(id="c",group="c",role="FIT",origin="synthetic",ancestor_families=["c"],source="prompt")])
            self.assertNotIn("target",cal.column_names)
            with self.assertRaises(ValueError):training(cal,"calibration")
            ret=DataView.create("engineering_fixture","RETENTION","RETENTION_CORPUS_TEXT",H,[dict(id="r",group="r",role="RETENTION",text="hold")])
            with self.assertRaises(ValueError):fit_prompts(ret)
            with self.assertRaises(ValueError):DatasetManifest(H,"FIT","RETENTION_CORPUS_TEXT","engineering_fixture")
            # Actual inherited v1 registry is still usable; do not silently pass v2 calibration to it.
            reg=DatasetRegistry(root/"v1.sqlite",root/"assets")
            v1=reg.register("p",[dict(id="old",group="old",role="FIT",origin="synthetic",direction="zh-my",source="hello",target="world")],name="legacy",schema="translation",source={"kind":"LOCAL_FILE"})
            self.assertEqual(reg.export("p",v1["version_id"],"training")["rows"],1)
            self.assertNotIn("target",json.loads(reg.export("p",v1["version_id"],"calibration")["jsonl"]))
            with self.assertRaises(ValueError):reg.register("p",list(cal),name="bad",schema="calibration",source={"kind":"LOCAL_FILE"})
            print("ROLE_NEGATIVES",7,"V1_VERSION",v1["version_id"])
    def test_provider_substitution_and_transport_uncertainty(self):
        calls=[]
        def send(key,body,timeout):
            calls.append(body);return {"model":body["model"],"id":"controlled-1","system_fingerprint":"test-fp",
                "choices":[{"message":{"role":"assistant","content":"world"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}
        remote=DeepSeekAdapter(api_key="fixture-only-not-real",allow_remote=True,send=send)
        req=GenerationRequest(remote.identity,remote.route_digest,"r","hello",4)
        r=execute(remote,req);self.assertEqual(r["status"],"COMPLETE");self.assertEqual(r["system_fingerprint"],"test-fp")
        m,t=fixture();local=TransformersAdapter(m,t,ModelRef("local",H,H,"teacher"),"b"*64)
        lreq=GenerationRequest(local.identity,local.route_digest,"r","hello",4)
        l=execute(local,lreq);self.assertIn(l["status"],{"COMPLETE","LENGTH","UNKNOWN","FAILED"})
        with self.assertRaises(ValueError):execute(local,req)
        self.assertFalse(hasattr(remote,"get_logits"))
        self.assertNotEqual(task_key("p",H,req),task_key("q",H,req))
        self.assertNotEqual(task_key("p",H,req),task_key("p",H,lreq))
        def lost(*args):raise TimeoutError("controlled response lost")
        failed=DeepSeekAdapter(api_key="fixture-only-not-real",allow_remote=True,send=lost).generate(req)
        self.assertEqual(failed["error"],"TRANSPORT_ERROR")
        # Mapping must distinguish legacy FAILED from ambiguous post-send UNKNOWN.
        mapped="UNKNOWN" if failed.get("error")=="TRANSPORT_ERROR" else failed["status"]
        self.assertEqual(mapped,"UNKNOWN")
        print("PROVIDER_SUBSTITUTION",r["status"],l["status"],"LOSS",failed["status"],"->",mapped,"CONTROLLED_CALLS",len(calls))
    def test_process_crash_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/"attempt.sqlite";mark=Path(tmp)/"accepted"
            for mode,code in (("before_send",17),("after_send",18)):
                child=subprocess.run([sys.executable,__file__,"child",str(db),str(mark),mode])
                self.assertEqual(child.returncode,code)
            with closing(connect(db)) as c:
                recover(c)
                self.assertEqual(c.execute("SELECT request,state FROM attempts ORDER BY request").fetchall(),
                                 [("request-after_send","UNKNOWN"),("request-before_send","NOT_SENT")])
                self.assertEqual(mark.read_text().splitlines(),["request-after_send"])
                with self.assertRaises(ValueError):reserve(c,"r","request-after_send",10)
                n=reserve(c,"r","request-after_send",10,retry=True)
                self.assertEqual(n,2)
                transition(c,"r","request-after_send",2,"RESERVED","IN_FLIGHT")
                transition(c,"r","request-after_send",2,"IN_FLIGHT","COMPLETE","controlled-result")
                with self.assertRaises(ValueError):reserve(c,"r","new",1)
                with self.assertRaises(ValueError):transition(c,"r","request-after_send",2,"IN_FLIGHT","COMPLETE")
                self.assertEqual(c.execute("SELECT COUNT(*),SUM(reserved) FROM attempts").fetchone(),(3,30))
            with closing(connect(db)) as c:
                recover(c)
                self.assertEqual(c.execute("SELECT state,result FROM attempts WHERE n=2").fetchone(),("COMPLETE","controlled-result"))
                self.assertEqual(mark.read_text().splitlines(),["request-after_send"])
            print("CRASH_RECOVERY","NOT_SENT","UNKNOWN","EXPLICIT_RETRY","3 attempts/30 reserved tokens","no auto resend")

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="child":crash_child(*sys.argv[2:])
    else:unittest.main(verbosity=2)
