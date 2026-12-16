"""Public dataset metadata discovery. No credentials, corpus downloads or import authority."""
import json
import re
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import URLError
from ..contracts import digest, require

MAX_RESPONSE=2*1024*1024
HF="https://huggingface.co/api/datasets"
OPUS="https://opus.nlpl.eu/opusapi/"
LANG=re.compile(r"[a-z]{2,3}(?:_[A-Za-z]{4})?\Z")
REV=re.compile(r"[0-9a-f]{40}\Z")
REPO=re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?\Z")

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def _fetch(url):
    try:
        opener=build_opener(_NoRedirect())
        request=Request(url,headers={"Accept":"application/json","User-Agent":"xModel-Ext/0.1 metadata"})
        with opener.open(request,timeout=12) as response:
            raw=response.read(MAX_RESPONSE+1)
        require(len(raw)<=MAX_RESPONSE,"metadata response too large")
        return json.loads(raw)
    except (URLError,TimeoutError,OSError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError("public dataset metadata unavailable: "+type(exc).__name__) from exc

def _str(value,limit=256):
    return value if isinstance(value,str) and 0<len(value)<=limit else None

def _count(value):
    return value if type(value) is int and value>=0 else None

def _plan(candidate):
    missing=["explicit_config_split_and_role","content_and_overlap_checks"]
    if not candidate["revision"]:missing.append("exact_revision")
    if not candidate["license_tags"]:missing.append("corpus_license")
    if candidate["access"]!="PUBLIC":missing.append("access_review")
    return {"state":"METADATA_ONLY","missing":missing,"download_authorized":False,
            "data_admission":"UNKNOWN","training_authorized":False,
            "candidate_digest":digest(candidate)}

def discover(provider,query="",source="zh",target="my",limit=10):
    require(provider in ("huggingface","opus"),"unknown source provider")
    require(isinstance(query,str) and len(query)<=128,"bounded dataset query required")
    require(isinstance(source,str) and LANG.fullmatch(source) and isinstance(target,str) and LANG.fullmatch(target) and source!=target,"invalid language pair")
    require(type(limit) is int and 1<=limit<=20,"invalid metadata limit")
    q=query.strip()
    if provider=="huggingface":
        require(bool(q),"dataset search term required")
        url=HF+"?"+urlencode({"search":q,"limit":limit,"full":"true"})
        rows=_fetch(url)
        require(isinstance(rows,list),"invalid Hub metadata response")
    else:
        params={"source":source,"target":target,"preprocessing":"moses"}
        if q:params["corpus"]=q
        url=OPUS+"?"+urlencode(params)
        result=_fetch(url)
        require(isinstance(result,dict) and isinstance(result.get("corpora"),list),"invalid OPUS metadata response")
        rows=result["corpora"]
    candidates=[]
    for r in rows:
        if not isinstance(r,dict):continue
        if provider=="huggingface":
            name=_str(r.get("id"))
            if not name or not REPO.fullmatch(name) or r.get("private") is not False or r.get("disabled") is True:continue
            sha=_str(r.get("sha"))
            tags=r.get("tags")
            tags=[t for t in tags if isinstance(t,str) and len(t)<=256] if isinstance(tags,list) else []
            langs=sorted({t[9:] for t in tags if t.startswith("language:")})
            licenses=sorted({t[8:] for t in tags if t.startswith("license:")})
            pair="BOTH_TAGGED" if source in langs and target in langs else "UNVERIFIED"
            c={"provider":provider,"id":name,"revision":sha if sha and REV.fullmatch(sha) else None,
               "license_tags":licenses,"access":"PUBLIC" if r.get("gated") is False else "GATED_OR_UNKNOWN",
               "language_pair":pair,"languages":langs[:256],"pair_count":None,
               "downloads":_count(r.get("downloads"))}
        else:
            name=_str(r.get("corpus"));version=_str(r.get("version"))
            a,b=_str(r.get("source")),_str(r.get("target"))
            if not name or {a,b}!={source,target} or r.get("preprocessing")!="moses":continue
            c={"provider":provider,"id":name,"revision":version,"license_tags":[],
               "access":"UNVERIFIED","language_pair":"PAIR_LISTED","languages":sorted([a,b]),
               "pair_count":_count(r.get("alignment_pairs")),"format":"moses",
               "bytes":_count(r.get("size"))}
        c["import_plan"]=_plan(c)
        candidates.append(c)
        if len(candidates)==limit:break
    return {"provider":provider,"query":q,"source":source,"target":target,
            "scope":"PUBLIC_METADATA_ONLY","returned":len(candidates),"results":candidates,
            "download_authorized":False,"data_admission":"UNKNOWN"}
