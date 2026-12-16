"""Demand compiler: explicit strata, existing FIT coverage, bounded generation allocation.

Structural counts are not semantic qualification. Existing text never goes to the teacher.
"""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import re
from ...contracts import digest,loads,require,DIRECTIONS
from .._legacy_jsonl import normalized

METHOD="dataset-demand-v1"
STRATUM=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
RECIPE=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,127}\Z")

def text(x,n,empty=False):
    require(isinstance(x,str) and len(x)<=n and (empty or bool(x.strip())),"invalid demand text")
    return x.strip()

def input_digest(schema,direction,row):
    fields=("source",) if schema=="translation" else ("instruction","input")
    return digest({"schema":schema,"direction":direction,
                   "input":[normalized(row[k]).casefold() for k in fields]})

def demand_spec(project,domain,brief,schema,recipe,strata,budget,batch_size,max_tokens,adapter,existing=None,*,methods=None,seed_path=None,knowledge_path=None,knowledge_query=None,include_context=False):
    domain=text(domain,120);brief=text(brief,3000)
    require(schema in {"translation","instruction"},"unknown dataset schema")
    require(isinstance(recipe,str) and RECIPE.fullmatch(recipe),"invalid recipe reference")
    require(type(strata) is list and 1<=len(strata)<=20,"1..20 demand strata required")
    require(type(budget) is int and 1<=budget<=80,"generation budget must be 1..80")
    require(type(batch_size) is int and 1<=batch_size<=8,"batch size must be 1..8")
    require(type(max_tokens) is int and 256<=max_tokens<=4096,"invalid token limit")
    demands={}
    for raw in strata:
        require(type(raw) is dict and set(raw)=={"id","description","direction","target_groups"},"invalid demand stratum")
        sid=raw["id"]
        require(isinstance(sid,str) and STRATUM.fullmatch(sid) and sid not in demands,"invalid or duplicate stratum id")
        direction=raw["direction"]
        require(direction in DIRECTIONS if schema=="translation" and isinstance(direction,str) else direction is None and schema=="instruction","invalid stratum direction")
        n=raw["target_groups"]
        require(type(n) is int and 1<=n<=100000,"invalid target group count")
        demands[sid]={"id":sid,"description":text(raw["description"],500),"direction":direction,"target_groups":n}
    groups=defaultdict(set);group_owners={};keys=set();ids=set();row_count=0;source_digest=None
    if existing is not None:
        path=Path(existing)
        require(path.is_file() and path.stat().st_size<=16*1024*1024,"existing FIT file missing or oversized")
        raw=path.read_bytes()
        require(len(raw)<=16*1024*1024,"existing FIT file oversized")
        import hashlib
        source_digest=hashlib.sha256(raw).hexdigest()
        fields=("source","target") if schema=="translation" else ("instruction","input","output")
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():continue
            row_count+=1;require(row_count<=10000,"existing row limit")
            row=loads(line)
            require(type(row) is dict and row.get("role")=="FIT","existing corpus must be FIT-only")
            rid=text(row.get("id"),256);group=text(row.get("group"),256)
            require(rid not in ids,"duplicate existing row id");ids.add(rid)
            clean={k:text(row.get(k),4096,empty=k=="input") for k in fields}
            direction=row.get("direction")
            require(direction in DIRECTIONS if schema=="translation" and isinstance(direction,str) else direction is None and schema=="instruction","invalid existing direction")
            sid=row.get("factory_stratum")
            require(sid is None or isinstance(sid,str),"invalid existing stratum")
            if sid in demands:
                require(direction==demands[sid]["direction"],"existing stratum direction mismatch")
                owner=group_owners.setdefault((group,direction),sid)
                require(owner==sid,"scenario group crosses demand strata")
            key=input_digest(schema,direction,clean)
            # Repeated inputs are not independent coverage witnesses.
            if key not in keys and sid in demands:groups[sid].add(group)
            keys.add(key)
    method_meta=None;contexts={}
    if methods is not None:
        from .methods import compile_methods
        method_meta,contexts,seeds=compile_methods(methods,schema,list(dict.fromkeys(d["direction"] for d in demands.values())),seed_path=seed_path,knowledge_path=knowledge_path,knowledge_query=knowledge_query,include_context=include_context)
        keys.update(input_digest(schema,d,row) for d,row in seeds)
    else:
        require(not seed_path and not knowledge_path and not knowledge_query and include_context is False,"explicit method selection required")
    coverage=[]
    for sid,d in demands.items():
        existing_count=len(groups[sid]);gap=max(0,d["target_groups"]-existing_count)
        coverage.append({**d,"existing_groups":existing_count,"initial_gap":gap,"planned":0})
    # Allocate one slot per stratum per round to prevent a large first quota starving others.
    left=budget
    while left:
        active=[d for d in coverage if d["planned"]<d["initial_gap"]]
        if not active:break
        for d in active:
            if not left:break
            d["planned"]+=1;left-=1
    batches=[]
    for d in coverage:
        d["unplanned_gap"]=d["initial_gap"]-d["planned"]
        for start in range(0,d["planned"],batch_size):
            n=min(batch_size,d["planned"]-start)
            fields='{"source":"...","target":"..."}' if schema=="translation" else '{"instruction":"...","input":"...","output":"..."}'
            prompt=("Generate fictional synthetic FIT candidates. Do not reproduce personal records or evaluation data. "
                    "Return only a JSON array of exactly "+str(n)+" objects shaped "+fields+". No markdown or extra fields. "
                    "Domain: "+domain+". Task: "+brief+". Coverage stratum: "+d["id"]+". "
                    "Requirement: "+d["description"]+". Direction: "+str(d["direction"])+". "
                    "Use diverse independent scenarios, slots "+str(d["existing_groups"]+start+1)+" to "+str(d["existing_groups"]+start+n)+".")
            batch={"index":len(batches),"count":n,"prompt":prompt,"stratum":d["id"],"direction":d["direction"]}
            if method_meta is not None:
                from .methods import extend_prompt
                batch["prompt"]=extend_prompt(prompt,method_meta,contexts[d["direction"]])
                batch["context_digest"]=digest(contexts[d["direction"]])
            batches.append(batch)
    spec={"method":METHOD,"project_id":project,"domain":domain,"brief":brief,"schema":schema,"direction":None,
          "recipe_ref":recipe,"count":sum(d["planned"] for d in coverage),"generation_budget":budget,
          "batch_size":batch_size,"max_tokens":max_tokens,"teacher":asdict(adapter.identity),"route_digest":adapter.route_digest,
          "coverage":coverage,"existing_file_sha256":source_digest,"existing_rows":row_count,
          "existing_input_digests":sorted(keys),"batches":batches}
    if method_meta is not None:
        spec["method_pool"]=method_meta
        if method_meta["includes_selected_context"]:
            spec["method_contexts"]=[{"direction":d,"context":ctx} for d,ctx in contexts.items()]
    return digest(spec),spec

def coverage_status(spec,records):
    generated=defaultdict(int)
    for b in records:
        for row in b:
            generated[row["factory_stratum"]]+=1
    return [{**d,"generated_candidates":generated[d["id"]],
             "remaining_gap":max(0,d["initial_gap"]-generated[d["id"]])} for d in spec["coverage"]]
