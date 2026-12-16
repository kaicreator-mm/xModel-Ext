"""Bounded text knowledge retrieval; no teacher transmission or document execution."""
from pathlib import Path
from collections import Counter
import hashlib
from math import log1p
from ..contracts import require,digest
from .retrieval import terms
MAX_BYTES=2*1024*1024

def search_document(path,query,limit=5,chunk_chars=800):
    require(isinstance(query,str) and 0<len(query.strip())<=4096,"invalid query")
    require(type(limit) is int and 1<=limit<=20 and type(chunk_chars) is int and 200<=chunk_chars<=2000,"invalid retrieval parameters")
    p=Path(path);require(p.is_file() and p.suffix.lower() in {".txt",".md"} and p.stat().st_size<=MAX_BYTES,"select bounded UTF-8 TXT/Markdown document")
    raw=p.read_bytes();require(len(raw)<=MAX_BYTES,"document too large")
    doc=raw.decode("utf-8-sig")
    require(bool(doc.strip()),"empty document")
    sha=hashlib.sha256(raw).hexdigest();q=set(terms(query));require(bool(q),"no searchable query terms")
    chunks=[(start,doc[start:start+chunk_chars]) for start in range(0,len(doc),chunk_chars-100)]
    hits=[];counts=[];df=Counter()
    for start,part in chunks:
        c=Counter(terms(part));counts.append(c);df.update(set(c)&q)
    avg=sum(sum(c.values()) for c in counts)/len(counts)
    if avg:
        for (start,part),c in zip(chunks,counts):
            score=sum(log1p((len(chunks)-df[t]+.5)/(df[t]+.5))*c[t]*2.2/(c[t]+1.2*(.25+.75*sum(c.values())/avg)) for t in sorted(q&c.keys()))
            if score>0:hits.append({"chunk_id":digest({"source":sha,"start":start,"end":start+len(part)}),"start":start,"end":start+len(part),"text":part,"score":round(score,8)})
    hits.sort(key=lambda r:(-r["score"],r["start"]))
    return {"scope":"LOCAL_KNOWLEDGE_CANDIDATE","source_sha256":sha,"chunks":len(chunks),"matched":len(hits),"results":hits[:limit],
            "search_digest":digest({"source":sha,"query":query,"limit":limit,"chunk_chars":chunk_chars}),
            "data_admission":"UNKNOWN","training_authorized":False}
