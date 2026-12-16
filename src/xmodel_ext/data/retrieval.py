"""CPU-only lexical retrieval of explicitly selected, FIT-only bilingual examples.

No embedding models, network, automatic prompt injection, or admission claims.
"""
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path
import unicodedata

from ..contracts import DIRECTIONS, digest, require
from ._legacy_jsonl import check_data, read_rows

METHOD = "unicode-char-bm25-v1"
MAX_ROWS = 10000
MAX_BYTES = 16 * 1024 * 1024
MAX_CHARS = 4096
MAX_TOTAL_SOURCE_CHARS = 1000000

def terms(text):
    """NFC/casefold character unigrams and bigrams within letter/mark/number runs."""
    previous = None
    for ch in unicodedata.normalize("NFC", text.casefold()):
        if unicodedata.category(ch)[0] not in "LMN":
            previous = None
            continue
        yield "1:" + ch
        if previous is not None:
            yield "2:" + previous + ch
        previous = ch

def search_fit(path, query, direction, *, limit=5, exclude_group=None):
    require(isinstance(query, str) and 0 < len(query.strip()) <= MAX_CHARS and len(query) <= MAX_CHARS,
            "bounded nonempty query required")
    require(isinstance(direction, str) and direction in DIRECTIONS, "invalid retrieval direction")
    require(type(limit) is int and 1 <= limit <= 20, "invalid retrieval limit")
    require(exclude_group is None or isinstance(exclude_group, str) and 0 < len(exclude_group) <= 256,
            "invalid excluded scenario group")
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= MAX_BYTES, "FIT retrieval file missing or oversized")
    rows = read_rows(path, max_rows=MAX_ROWS)
    require(all(r["role"] == "FIT" for r in rows), "retrieval requires a FIT-only file; export FIT separately")
    report = check_data(rows)
    require(all(len(r["source"]) <= MAX_CHARS and len(r["target"]) <= MAX_CHARS for r in rows),
            "FIT retrieval row too long")
    require(sum(len(r["source"]) for r in rows) <= MAX_TOTAL_SOURCE_CHARS,
            "FIT retrieval source text limit exceeded")
    query_terms = set(terms(query))
    require(bool(query_terms), "query has no searchable characters")
    docs = [r for r in rows if r["direction"] == direction and r["group"] != exclude_group]
    postings = defaultdict(list)
    lengths = []
    for i, row in enumerate(docs):
        counts = Counter(terms(row["source"]))
        lengths.append(sum(counts.values()))
        for term, count in counts.items():
            if term in query_terms:
                postings[term].append((i, count))
    avg = sum(lengths) / len(lengths) if lengths else 0
    scores = defaultdict(float)
    if avg:
        for term in sorted(postings):
            hits = postings[term]
            idf = log1p((len(docs)-len(hits)+0.5)/(len(hits)+0.5))
            for i, tf in hits:
                # BM25 k1=1.2, b=0.75; deterministic accumulation order.
                scores[i] += idf * tf * 2.2 / (tf + 1.2*(0.25+0.75*lengths[i]/avg))
    ranked = sorted(scores, key=lambda i: (-scores[i], docs[i]["id"]))
    results, groups = [], set()
    for i in ranked:
        r = docs[i]
        if r["group"] in groups:
            continue
        groups.add(r["group"])
        results.append({k:r[k] for k in ("id","group","role","direction","source","target","origin")}
                       | {"score": round(scores[i], 8)})
        if len(results) == limit:
            break
    identity = {"method":METHOD,"source_digest":report["records_digest"],"query":query,
                "direction":direction,"limit":limit,"exclude_group":exclude_group}
    return {"method":METHOD,"role":"FIT","direction":direction,"source_digest":report["records_digest"],
            "search_digest":digest(identity),"eligible_rows":len(docs),"matched_rows":len(scores),
            "results":results,"data_admission":"UNKNOWN","training_authorized":False}
