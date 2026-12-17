"""DF10 deterministic, family-aware candidate composition.

Native HF operations; DEITA-inspired ranking (not a reproduction). Structural
quality and teacher candidate scores do not imply semantic qualification.
"""
from collections import Counter, defaultdict
from math import isfinite, log1p
from random import Random
from ...contracts import digest,require
from ..processing import TextAsset,FIELDS,INPUTS,combine,select,family_components
from ..typed_quality import screen
from ..quality import _grams

VERSION="typed-composition-v1"

def _stats(asset,indices,token_count):
    rows=asset.rows
    texts=["\n".join(rows[i][k] for k in FIELDS[asset.kind]) for i in indices]
    result={"rows":len(indices),"utf8_bytes":sum(len(s.encode("utf-8")) for s in texts)}
    if token_count is not None:
        values=[token_count(s) for s in texts]
        require(all(type(n) is int and n>=0 for n in values),"invalid token count")
        result.update(tokens=sum(values),token_status="CALLER_TOKENIZER")
    else:result.update(tokens=None,token_status="NOT_MEASURED")
    return result

def compose(assets,*,row_budget,seed,weights=None,strata=None,token_count=None,tokenizer_digest=None,
            near_threshold=.85,check_language=True):
    """Select whole ancestry components; compare same-size, same-stratum baseline.

    weights: positive relative quotas for explicit strata (default translation
    direction or source asset identity). strata: exact row-id -> stratum map.
    A mixed-stratum ancestry component is quarantined, not split. No row-level
    role change, hidden token estimator or automatic admission.
    """
    require(type(assets) in (tuple,list) and assets and all(isinstance(a,TextAsset) and a.role=="FIT" for a in assets),"FIT assets required")
    require(type(row_budget) is int and 1<=row_budget<=100000 and type(seed) is int,"invalid sampling controls")
    require((token_count is None)==(tokenizer_digest is None),"tokenizer identity required with counter")
    if token_count is not None:
        from ...contracts.identity import sha256
        sha256(tokenizer_digest);require(callable(token_count),"token counter required")
    pool=assets[0] if len(assets)==1 else combine(assets)
    rows=pool.rows
    require(row_budget<=len(rows),"budget exceeds pool")
    if strata is None:
        if pool.kind=="translation":strata={r["id"]:r["direction"] for r in rows}
        else:strata={r["id"]:a.identity for a in assets for r in a.rows}
    require(type(strata) is dict and set(strata)=={r["id"] for r in rows} and all(isinstance(v,str) and v for v in strata.values()),"exact stratum map required")
    _,quality=screen(pool,near_threshold=near_threshold,check_language=check_language)
    accepted={x["id"] for x in quality["decisions"] if x["status"]=="ACCEPT_CANDIDATE"}
    eligible=defaultdict(list);excluded=[]
    for group in family_components(pool):
        labels={strata[rows[i]["id"]] for i in group}
        if len(labels)!=1 or not all(rows[i]["id"] in accepted for i in group):
            excluded.append({"ids":[rows[i]["id"] for i in group],"reason":"MIXED_STRATUM" if len(labels)!=1 else "QUALITY_FAMILY"})
            continue
        texts=["\n".join(rows[i][k] for k in INPUTS[pool.kind]) for i in group]
        grams=set().union(*(_grams(t) for t in texts))
        complexity=sum(log1p(len(t)) for t in texts)/len(texts)
        key=digest([rows[i]["id"] for i in group])
        eligible[next(iter(labels))].append((group,key,complexity,grams))
    labels=sorted(set(strata.values()))
    weights={k:1 for k in labels} if weights is None else weights
    require(type(weights) is dict and set(weights)==set(labels) and all(type(v) in (int,float) and isfinite(v) and v>0 for v in weights.values()),"invalid stratum weights")
    total=sum(weights.values());require(isfinite(total) and total>0,"invalid total weight")
    exact={k:row_budget*(weights[k]/total) for k in labels}
    quota={k:int(exact[k]) for k in labels}
    for k in sorted(labels,key=lambda k:(-(exact[k]-quota[k]),k))[:row_budget-sum(quota.values())]:quota[k]+=1
    selected=[];baseline=[];counts={};selected_families=[];baseline_families=[]
    rng=Random(seed)
    for label in labels:
        candidates=eligible[label]
        # Bounded one-pass novelty from already selected signatures; static
        # complexity/rarity ranking avoids an O(N^2) semantic search.
        frequency=Counter(g for _,_,_,gs in candidates for g in gs)
        def rank(x):
            group,key,complexity,grams=x
            rarity=sum(1/frequency[g] for g in sorted(grams))/max(1,len(grams))
            return (-round(complexity+rarity,12),digest({"seed":seed,"family":key}))
        ordered=sorted(candidates,key=rank)
        remaining=quota[label];chosen=[]
        for x in ordered:
            if len(x[0])<=remaining:
                chosen.append(x);remaining-=len(x[0])
            if not remaining:break
        # Greedy ranking can leave an avoidable gap. Repair cardinality with
        # reachable row counts (bitset, each sum recorded at most once).
        # Retain quality ranking on the common exact-greedy path.
        if remaining and ordered:
            cap=quota[label];mask=(1<<(cap+1))-1
            reachable=1;prev={}
            for j,x in enumerate(ordered):
                size=len(x[0])
                if size>cap:continue
                new=((reachable<<size)&mask)&~reachable
                reachable|=new
                while new:
                    bit=new&-new;v=bit.bit_length()-1
                    prev[v]=(v-size,j);new^=bit
                if reachable&(1<<cap):break
            best=reachable.bit_length()-1
            if best>cap-remaining:
                chosen=[];v=best
                while v:
                    v,j=prev[v];chosen.append(ordered[j])
                remaining=cap-best
        sizes=Counter(len(x[0]) for x in chosen)
        shuffled=list(candidates);rng.shuffle(shuffled)
        control=[]
        for x in shuffled:
            size=len(x[0])
            if sizes[size]>0:
                control.append(x);sizes[size]-=1
        require(not any(sizes.values()),"matched baseline infeasible")
        selected.extend(i for x in chosen for i in x[0]);baseline.extend(i for x in control for i in x[0])
        selected_families.extend(x[1] for x in chosen);baseline_families.extend(x[1] for x in control)
        counts[label]={"quota":quota[label],"selected":quota[label]-remaining,"shortfall":remaining,
                       "eligible_rows":sum(len(x[0]) for x in candidates)}
    selected.sort();baseline.sort()
    require(len(selected)==len(baseline),"baseline denominator mismatch")
    candidate=select(pool,selected) if selected else None
    control=select(pool,baseline) if baseline else None
    report={"version":VERSION,"pool_id":pool.identity,"source_assets":[a.identity for a in assets],
            "quality_report_id":quality["report_id"],"seed":seed,"row_budget":row_budget,
            "weights":weights,"strata_digest":digest(strata),"counts":counts,
            "excluded_families":excluded,"quality_near_scan_truncated":quality["near_scan_truncated"],
            "selected_ids":[rows[i]["id"] for i in selected],"baseline_ids":[rows[i]["id"] for i in baseline],
            "selected_families":selected_families,"baseline_families":baseline_families,
            "candidate_id":candidate.identity if candidate else None,"baseline_id":control.identity if control else None,
            "candidate_stats":_stats(pool,selected,token_count),"baseline_stats":_stats(pool,baseline,token_count),
            "tokenizer_digest":tokenizer_digest,"algorithm":"STRUCTURAL_QUALITY_COMPLEXITY_LEXICAL_RARITY_WITH_QUOTA_REPAIR",
            "ifd":"NOT_EVALUATED","data_admission":"UNKNOWN","training_authorized":False}
    report["report_id"]=digest(report)
    return candidate,control,report
