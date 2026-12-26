"""Explicit local candidate import, field mapping and content-bound reuse.

FIT only; no implicit evaluation role, admission, download or training.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,io,os,re,tempfile
from ..contracts import canonical,digest,loads,require,DIRECTIONS

MAX_BYTES=16*1024*1024
MAX_ROWS=10000
FIELDS={"translation":("source","target"),"instruction":("instruction","input","output")}

def read_table(path):
    path=Path(path);require(path.is_file() and path.stat().st_size<=MAX_BYTES,"missing or oversized data file")
    raw=path.read_bytes();require(len(raw)<=MAX_BYTES,"data file too large")
    suffix=path.suffix.lower()
    if suffix==".jsonl":
        rows=[]
        for line in raw.decode("utf-8-sig").splitlines():
            if line.strip():
                require(len(rows)<MAX_ROWS,"row limit exceeded")
                rows.append(loads(line))
    elif suffix==".json":rows=loads(raw.decode("utf-8-sig"))
    elif suffix==".csv":
        reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames) and all(reader.fieldnames),"invalid CSV headers")
        rows=[]
        for r in reader:
            require(len(rows)<MAX_ROWS and None not in r and None not in r.values(),"invalid CSV row or row limit")
            rows.append(r)
    elif suffix==".parquet":
        try:import pyarrow.parquet as pq
        except ImportError as e:raise ValueError("Parquet backend unavailable; install configured datasets dependency") from e
        file=pq.ParquetFile(io.BytesIO(raw))
        require(file.metadata.num_rows<=MAX_ROWS and sum(file.metadata.row_group(i).total_byte_size for i in range(file.metadata.num_row_groups))<=MAX_BYTES,"Parquet decoded size or row limit exceeded")
        require(len(set(file.schema_arrow.names))==len(file.schema_arrow.names),"duplicate parquet columns")
        rows=file.read().to_pylist()
    else:raise ValueError("supported formats: JSONL, JSON array, CSV, Parquet")
    require(type(rows) is list and 0<len(rows)<=MAX_ROWS and all(type(r) is dict for r in rows),"nonempty table of objects required")
    # Do not permit mixing or relabeling held-out rows.
    require(all("role" not in r or r["role"]=="FIT" for r in rows),"source must be FIT-only or unlabeled")
    return hashlib.sha256(raw).hexdigest(),rows

def describe(path):
    source,rows=read_table(path)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    require(len(fields)<=128,"column limit exceeded")
    return {"scope":"LOCAL_FIT_CANDIDATE","source_sha256":source,"rows":len(rows),
            "fields":[{"name":k,"present":sum(k in r for r in rows),"string_values":sum(isinstance(r.get(k),str) for r in rows)} for k in fields],
            "training_authorized":False,"data_admission":"UNKNOWN"}

def mapped(path,schema,mapping,direction=None,group_field=None,stratum_field=None,expected_source=None):
    require(schema in FIELDS,"unknown data schema")
    required=set(FIELDS[schema])-({"input"} if schema=="instruction" else set())
    require(type(mapping) is dict and required<=set(mapping)<=set(FIELDS[schema]) and all(isinstance(v,str) and v for v in mapping.values()),"invalid field mapping")
    require(len(set(mapping.values()))==len(mapping),"mapping must use distinct columns")
    require(direction in DIRECTIONS if schema=="translation" else direction is None,"invalid direction")
    source,raw=read_table(path)
    require(expected_source is None or expected_source==source,"source changed since preview")
    require(group_field is None or isinstance(group_field,str) and group_field,"invalid group field")
    require(stratum_field is None or isinstance(stratum_field,str) and stratum_field,"invalid stratum field")
    for col in list(mapping.values())+[v for v in (group_field,stratum_field) if v]:
        require(any(col in r for r in raw),"unknown mapped column: "+col)
    identity={"source":source,"schema":schema,"mapping":mapping,"direction":direction,"group_field":group_field,"stratum_field":stratum_field}
    mid=digest(identity);accepted=[];rejected=[]
    for i,row in enumerate(raw):
        try:
            require(row.get("direction",direction)==direction,"source direction mismatch")
            out={}
            for k in FIELDS[schema]:
                v=row.get(mapping[k]) if k in mapping else ""
                require(isinstance(v,str) and len(v)<=4096 and (k=="input" or bool(v.strip())),"invalid "+k)
                out[k]=v.strip()
            g=row.get(group_field) if group_field else str(i)
            require(isinstance(g,str) and 0<len(g.strip())<=256,"invalid group")
            rid=mid[:20]+"-"+str(i)
            out.update(id=rid,group=mid[:20]+"-"+digest(g.strip())[:20],role="FIT",origin="local_import_candidate",source_sha256=source,source_row=i)
            if schema=="translation":out["direction"]=direction
            if stratum_field:
                label=row.get(stratum_field)
                require(isinstance(label,str) and 0<len(label.strip())<=64,"invalid stratum")
                out["factory_stratum"]=label.strip()
            accepted.append(out)
        except (ValueError,TypeError) as exc:rejected.append({"row":i,"reason":str(exc)})
    return {"scope":"LOCAL_FIT_CANDIDATE","mapping_id":mid,"source_sha256":source,"rows":len(raw),"accepted":len(accepted),
            "rejected":rejected,"preview":accepted[:5],"data_admission":"UNKNOWN","training_authorized":False},accepted

def candidate_asset(path):
    p=Path(path)
    require(p.is_file() and not p.is_symlink() and p.suffix==".jsonl" and re.fullmatch(r"[0-9a-f]{64}",p.stem) and p.stat().st_size<=MAX_BYTES,"invalid candidate asset")
    require(hashlib.sha256(p.read_bytes()).hexdigest()==p.stem,"candidate asset drift")
    return p

def publish_rows(rows,output_root):
    require(bool(rows),"no candidate rows")
    payload=b"".join(canonical(r)+b"\n" for r in rows)
    require(len(payload)<=MAX_BYTES,"converted data too large")
    sha=hashlib.sha256(payload).hexdigest()
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    dest=root/(sha+".jsonl")
    # Publish complete immutable content, never leave a partially written hash path.
    fd,tmp=tempfile.mkstemp(prefix=".candidate-",dir=root)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:os.link(tmp,dest)
        except FileExistsError:candidate_asset(dest)
    finally:os.unlink(tmp)
    return dest,sha

def convert(path,output_root,*,schema,mapping,direction=None,group_field=None,stratum_field=None,expected_source,expected_mapping):
    report,rows=mapped(path,schema,mapping,direction,group_field,stratum_field,expected_source)
    require(report["mapping_id"]==expected_mapping,"mapping changed since preview")
    dest,sha=publish_rows(rows,output_root)
    return {**report,"candidate_path":str(dest),"candidate_sha256":sha,"schema":schema,"state":"CANDIDATE_SAVED"}


# ---------------------------------------------------------------------------
# R6 03A multi-format import parser: keeps original bytes, physical line numbers
# and quarantines bad rows with reasons. Registration is not training admission.
# ---------------------------------------------------------------------------

IMPORT_SUFFIXES = frozenset({".jsonl", ".csv", ".parquet", ".txt"})
MAX_IMPORT_FILE_BYTES = 64 * 1024 * 1024
MAX_IMPORT_ROWS = 200000
MAX_IMPORT_FIELDS = 128
MAX_BAD_SAMPLES = 100

_TEXTISH_FIELDS = frozenset({
    "text", "source", "target", "input", "output", "instruction",
    "response", "completion", "prompt", "answer", "question",
})
_MODEL_KEYS = ("generation_model", "generator_model", "teacher_model", "teacher",
               "model", "model_id", "generator")
_PROMPT_KEYS = ("prompt_template", "prompt", "instruction_template")


def _type_name(value):
    if value is None:
        return "null"
    if type(value) is bool:
        return "bool"
    if type(value) is int:
        return "int"
    if type(value) is float:
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return "other"


def _json_safe(value, depth=0):
    import datetime as _dt
    import math
    from decimal import Decimal
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        require(math.isfinite(value), "non-finite float value")
        return value
    require(depth < 16, "row nesting depth exceeded")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value[:8192]).hex()
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        try:
            f = float(value)
        except (ValueError, OverflowError):
            return str(value)[:1000]
        require(math.isfinite(f), "non-finite decimal value")
        return f
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = k if isinstance(k, str) else str(k)
            out[key] = _json_safe(v, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(x, depth + 1) for x in value[:10000]]
    return str(value)[:1000]


def _bounded_raw(value, limit=1000):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[:limit]
    if isinstance(value, str):
        return value[:limit]
    try:
        s = canonical(value).decode("utf-8")
    except (TypeError, ValueError):
        s = repr(value)
    return s[:limit]


def _split_physical_lines(raw):
    parts = raw.split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    return [p[:-1] if p.endswith(b"\r") else p for p in parts]


def parse_import_data(source, *, fmt=None, name=None, max_rows=MAX_IMPORT_ROWS,
                      max_bytes=MAX_IMPORT_FILE_BYTES):
    """Parse JSONL/CSV/Parquet/TXT with physical line numbers and bad-row quarantine.

    Row-level defects (invalid JSON, non-object rows, non-finite floats, wrong CSV
    width, invalid UTF-8 line, non-FIT role labels) become invalid items carrying
    line_number, reason and raw text preview. Structural failures (bad CSV header,
    corrupt Parquet, row/field limit abort) set `parse_error` for fail-closed gating.
    """
    import hashlib
    if isinstance(source, (str, os.PathLike, Path)):
        p = Path(source)
        require(p.is_file(), "dataset file not found")
        require(p.stat().st_size <= max_bytes, "data file too large")
        raw = p.read_bytes()
        if fmt is None:
            fmt = p.suffix.lower().lstrip(".")
    else:
        require(isinstance(source, (bytes, bytearray)), "bytes or file path required")
        raw = bytes(source)
        require(len(raw) <= max_bytes, "data file too large")
        if fmt is None and name:
            fmt = Path(name).suffix.lower().lstrip(".")
    require(isinstance(fmt, str) and bool(fmt), "dataset file format required")
    fmt = fmt.strip().lower().lstrip(".")
    require(fmt in {"jsonl", "csv", "parquet", "txt", "json"},
            "supported import formats: JSONL, CSV, Parquet, TXT")

    sha_hex = hashlib.sha256(raw).hexdigest()
    items = []
    bad_samples = []
    valid_count = 0
    bad_count = 0
    skipped_blank = 0
    role_violation = False
    parse_error = None
    state = {"stop": False}

    field_stats = {}
    dir_counter = Counter()
    role_counter = Counter()
    origin_counter = Counter()
    cat_counters = {}
    lengths = {}
    gen_counter = Counter()
    prompt_counter = Counter()

    def _top(counter, n):
        return sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[:n]

    def _stop(msg):
        nonlocal parse_error
        if parse_error is None:
            parse_error = msg
        state["stop"] = True

    def _observe(rec):
        for k, v in rec.items():
            st = field_stats.setdefault(k, {"present": 0, "string_values": 0, "types": Counter()})
            st["present"] += 1
            if isinstance(v, str):
                st["string_values"] += 1
            st["types"][_type_name(v)] += 1
        d = rec.get("direction")
        if isinstance(d, str) and 0 < len(d) <= 64:
            dir_counter[d] += 1
        rv = rec.get("role")
        role_counter[rv if isinstance(rv, str) and rv else "UNLABELED"] += 1
        og = rec.get("origin")
        if isinstance(og, str) and 0 < len(og) <= 128:
            origin_counter[og] += 1
        for k, v in rec.items():
            if isinstance(v, str) and k not in _TEXTISH_FIELDS and k != "id" and 0 < len(v.strip()) <= 64:
                c = cat_counters.setdefault(k, Counter())
                if len(c) < 64 or v in c:
                    c[v] += 1
            if isinstance(v, str) and k in _TEXTISH_FIELDS:
                n = len(v)
                bucket = 0 if n < 64 else 1 if n < 256 else 2 if n < 1024 else 3
                arr = lengths.setdefault(k, [0, n, n, 0, 0, 0, 0, 0])
                arr[0] += 1
                arr[1] = min(arr[1], n)
                arr[2] = max(arr[2], n)
                arr[3] += n
                arr[4 + bucket] += 1
        for mk in _MODEL_KEYS:
            mv = rec.get(mk)
            if isinstance(mv, str) and 0 < len(mv.strip()) <= 200:
                mv = mv.strip()
                if len(gen_counter) < 128 or mv in gen_counter:
                    gen_counter[mv] += 1
        for nk in ("generation", "provenance"):
            nd = rec.get(nk)
            if isinstance(nd, dict):
                for mk in ("model", "model_id", "generator", "teacher", "generation_model"):
                    mv = nd.get(mk)
                    if isinstance(mv, str) and 0 < len(mv.strip()) <= 200:
                        mv = mv.strip()
                        if len(gen_counter) < 128 or mv in gen_counter:
                            gen_counter[mv] += 1
        for pk in _PROMPT_KEYS:
            pv = rec.get(pk)
            if isinstance(pv, str) and 0 < len(pv.strip()) <= 2000:
                pv = pv.strip()
                if len(prompt_counter) < 64 or pv in prompt_counter:
                    prompt_counter[pv] += 1

    def emit(ln, rec, raw_value=None, err=None):
        nonlocal valid_count, bad_count, role_violation
        if state["stop"]:
            return False
        row_idx = valid_count + bad_count
        if row_idx >= max_rows:
            _stop("row limit exceeded")
            return False
        clean_rec = None
        if err is None:
            try:
                require(type(rec) is dict, "row must be an object")
                clean_rec = _json_safe(rec)
                require(all(isinstance(k, str) and k != "" for k in clean_rec),
                        "row keys must be non-empty strings")
                require(len(clean_rec) <= MAX_IMPORT_FIELDS, "row field count exceeds limit")
                if len(field_stats) + sum(1 for k in clean_rec if k not in field_stats) > MAX_IMPORT_FIELDS:
                    _stop("column limit exceeded")
                    return False
                canonical(clean_rec)
                rv = clean_rec.get("role")
                if "role" in clean_rec and rv is not None and rv != "FIT":
                    role_violation = True
                    raise ValueError("non-FIT role label quarantined: " + str(rv)[:40])
            except (ValueError, TypeError) as exc:
                err = str(exc)[:240]
                clean_rec = None
        if err is not None:
            bad_count += 1
            if len(bad_samples) < MAX_BAD_SAMPLES:
                bad_samples.append({"line": ln, "line_number": ln, "index": row_idx, "reason": err})
            items.append({"line": ln, "line_number": ln, "index": row_idx, "valid": False,
                          "record": None, "error": err, "raw": _bounded_raw(raw_value)})
        else:
            valid_count += 1
            _observe(clean_rec)
            items.append({"line": ln, "line_number": ln, "index": row_idx, "valid": True,
                          "record": clean_rec, "error": None})
        return True

    if fmt == "jsonl":
        for ln0, bline in enumerate(_split_physical_lines(raw)):
            ln = ln0 + 1
            if not bline.strip():
                skipped_blank += 1
                continue
            try:
                s = bline.decode("utf-8-sig" if ln == 1 else "utf-8")
            except UnicodeDecodeError:
                if not emit(ln, None, raw_value=bline, err="invalid UTF-8 encoding"):
                    break
                continue
            try:
                obj = loads(s)
            except (ValueError, TypeError) as exc:
                if not emit(ln, None, raw_value=s, err="invalid JSON: " + str(exc)[:140]):
                    break
                continue
            if type(obj) is not dict:
                if not emit(ln, None, raw_value=s, err="JSONL row must be a JSON object"):
                    break
                continue
            if not emit(ln, obj, raw_value=s):
                break
    elif fmt == "txt":
        for ln0, bline in enumerate(_split_physical_lines(raw)):
            ln = ln0 + 1
            if not bline.strip():
                skipped_blank += 1
                continue
            try:
                s = bline.decode("utf-8-sig" if ln == 1 else "utf-8")
            except UnicodeDecodeError:
                if not emit(ln, None, raw_value=bline, err="invalid UTF-8 encoding"):
                    break
                continue
            if not emit(ln, {"text": s}):
                break
    elif fmt == "csv":
        text = None
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            _stop("CSV is not valid UTF-8")
        if text is not None:
            reader = csv.reader(io.StringIO(text, newline=""), strict=True)
            header = None
            try:
                header = next(reader, None)
            except csv.Error as exc:
                _stop("invalid CSV header: " + str(exc)[:120])
            if header is not None and (not header or len(header) > MAX_IMPORT_FIELDS
                    or any(not isinstance(h, str) or not h.strip() for h in header)
                    or len(set(header)) != len(header)):
                _stop("invalid CSV headers")
                header = None
            while header is not None and not state["stop"]:
                try:
                    row = next(reader, None)
                except csv.Error as exc:
                    _stop("CSV parse error near line %d: %s" % (reader.line_num, str(exc)[:120]))
                    break
                if row is None:
                    break
                ln = reader.line_num
                if row == []:
                    skipped_blank += 1
                    continue
                if len(row) != len(header):
                    err = "CSV column count mismatch (expected %d, got %d)" % (len(header), len(row))
                    if not emit(ln, None, raw_value=",".join(row), err=err):
                        break
                else:
                    if not emit(ln, dict(zip(header, row))):
                        break
    elif fmt == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ValueError("Parquet backend unavailable; install configured datasets dependency") from e
        try:
            pf = pq.ParquetFile(io.BytesIO(raw))
            names = list(pf.schema_arrow.names)
            if (not names or len(names) > MAX_IMPORT_FIELDS or len(set(names)) != len(names)
                    or any(not isinstance(n, str) or not n for n in names)):
                _stop("invalid parquet columns")
            else:
                row_index = 0
                for batch in pf.iter_batches(batch_size=1024):
                    rows = batch.to_pylist()
                    for rec in rows:
                        row_index += 1
                        if not emit(row_index, rec):
                            break
                    if state["stop"]:
                        break
        except Exception as exc:
            if not state["stop"]:
                _stop("Parquet decode error: " + type(exc).__name__ + ": " + str(exc)[:120])
    else:
        try:
            obj = loads(raw.decode("utf-8-sig"))
            seq = obj if type(obj) is list else [obj]
            for i, rec in enumerate(seq):
                if not emit(i + 1, rec):
                    break
        except (ValueError, TypeError) as exc:
            _stop("invalid JSON document: " + str(exc)[:140])

    fields = [
        {"name": k, "present": v["present"], "string_values": v["string_values"],
         "types": dict(sorted(v["types"].items()))}
        for k, v in sorted(field_stats.items())
    ]
    length_summary = {}
    for k, arr in sorted(lengths.items()):
        cnt, mn, mx, total = arr[0], arr[1], arr[2], arr[3]
        length_summary[k] = {
            "count": cnt, "min": mn, "max": mx, "mean": round(total / cnt, 4) if cnt else 0.0,
            "buckets": {"lt_64": arr[4], "64_255": arr[5], "256_1023": arr[6], "gte_1024": arr[7]},
        }
    categorical = {}
    for k, c in sorted(cat_counters.items()):
        if len(c) <= 32:
            categorical[k] = {str(v): n for v, n in _top(c, 20)}
    total_rows = valid_count + bad_count
    dist = {
        "rows": total_rows, "valid_rows": valid_count, "bad_rows": bad_count,
        "skipped_blank_lines": skipped_blank,
        "directions": {k: n for k, n in _top(dir_counter, 32)},
        "roles": {k: n for k, n in _top(role_counter, 16)},
        "origins": {k: n for k, n in _top(origin_counter, 20)},
        "categorical": categorical,
        "lengths": length_summary,
    }
    top_prompts = _top(prompt_counter, 20)
    top_models = _top(gen_counter, 50)
    errors = (["FILE_PARSE_ERROR"] if parse_error else [])
    warnings = (["BAD_ROWS_PRESENT"] if bad_count else []) + (
        ["NON_FIT_ROLE_QUARANTINED"] if role_violation else [])
    return {
        "format": fmt, "sha256": sha_hex, "bytes": len(raw),
        "rows": total_rows, "row_count": total_rows,
        "valid_rows": valid_count, "valid_row_count": valid_count,
        "bad_row_count": bad_count, "bad_rows": bad_samples,
        "skipped_blank_lines": skipped_blank, "items": items,
        "fields": fields, "distribution": dist,
        "generation_models": {k: n for k, n in sorted(top_models)},
        "models": sorted(k for k, _ in top_models),
        "prompts": [p for p, _ in top_prompts],
        "prompt_counts": {p: n for p, n in top_prompts},
        "role_violation": role_violation, "parse_error": parse_error,
        "errors": errors, "warnings": warnings,
    }
