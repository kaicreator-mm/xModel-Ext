"""Immutable, queryable R4.3 engineering experience. Not execution admission."""
import math
import re
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import digest,require,loads,canonical
from .identity import sha256
from .method_pool import METHODS
from .experience_seed import SEED_JSON,WITNESS_MAP_JSON,HISTORICAL_EXPERIENCE_IDS

OUTCOMES=frozenset({"SCOPED_SUCCESS","NEGATIVE","BLOCKED"})
ORIGINS=frozenset({"LOCAL","EXTERNAL"})
LOCAL="LOCAL"
EXTERNAL="EXTERNAL"
_REPO_BLOB="https://github.com/kaicreator-mm/xModel-Ext/blob/"
_COMMIT_WITNESS=re.compile(r"([^@]+)@([0-9a-f]+):(.+)")

@dataclass(frozen=True,slots=True)
class Experience:
    methods:tuple[str,...]
    outcome:str
    condition:str
    lesson:str
    source_commit:str
    source_path:str
    source_sha256:str
    artifact_digests:tuple[str,...]
    witness_id:str
    def __post_init__(self):
        require(type(self.methods) is tuple and bool(self.methods) and len(set(self.methods))==len(self.methods)
                and all(x in METHODS for x in self.methods),"invalid experience methods")
        require(self.outcome in OUTCOMES,"invalid outcome")
        require(all(isinstance(x,str) and x.strip() for x in (self.condition,self.lesson,self.witness_id)),"missing experience context")
        require(len(self.source_commit)==40 and all(c in "0123456789abcdef" for c in self.source_commit),"invalid source commit")
        require(self.source_path.startswith("docs/evidence/v010/specialization/") and self.source_path.endswith(".md")
                and ".." not in self.source_path.split("/"),"invalid evidence path")
        sha256(self.source_sha256)
        require(type(self.artifact_digests) is tuple and len(set(self.artifact_digests))==len(self.artifact_digests),"invalid asset identities")
        for x in self.artifact_digests:sha256(x)
    @property
    def identity(self):return digest(asdict(self))
    @property
    def meta(self):return CANONICAL_WITNESSES[self.identity]
    @property
    def canonical_witness_id(self):return self.meta["canonical_witness_id"]
    @property
    def canonical_reference(self):return f"{self.canonical_witness_id}#{self.methods[0]}"
    @property
    def witness_commit(self):return self.meta["witness_commit"]
    @property
    def witness_ref(self):return self.meta["witness_ref"]
    @property
    def witness_path(self):return self.meta["witness_path"]
    @property
    def witness_url(self):return self.meta["witness_url"]
    @property
    def origin(self):return self.meta["origin"]
    @property
    def origin_repo(self):return self.meta["origin_repo"]
    @property
    def external(self):return self.origin==EXTERNAL
    @property
    def locally_bindable(self):return self.origin==LOCAL
    @property
    def source_url(self):return f"{_REPO_BLOB}{self.source_commit}/{self.source_path}"
    def public(self):
        return {**asdict(self),"experience_id":self.identity,
                "canonical_witness_id":self.canonical_witness_id,"canonical_reference":self.canonical_reference,
                "witness_commit":self.witness_commit,
                "witness_ref":self.witness_ref,"witness_path":self.witness_path,"witness_url":self.witness_url,
                "origin":self.origin,"origin_repo":self.origin_repo,"locally_bindable":self.locally_bindable,
                "external":self.external,"source_url":self.source_url,"scope":"HISTORICAL_ENGINEERING_EVIDENCE",
                "assets_available":None,"runnable":False,"training_authorized":False,"selected_model_qualified":False}

def build_library(records):
    result={}
    for record in records:
        require(isinstance(record,Experience) and record.identity not in result,"invalid or duplicate experience")
        result[record.identity]=record
    return MappingProxyType(result)

def _is_commit(value):
    return isinstance(value,str) and len(value)==40 and all(c in "0123456789abcdef" for c in value)

def _validate_meta(record,m):
    require(isinstance(m,dict) and m.get("experience_id")==record.identity,"historical experience_id drift")
    require(m.get("witness_id")==record.witness_id,"witness mapping mismatch")
    require(m.get("origin") in ORIGINS,"invalid witness origin")
    require(isinstance(m.get("origin_repo"),str) and "/" in m["origin_repo"],"invalid origin repo")
    require(isinstance(m.get("canonical_witness_id"),str) and bool(m["canonical_witness_id"].strip()),"missing canonical witness")
    for key in ("witness_ref","witness_path","witness_url"):
        require(m.get(key) is None or (isinstance(m[key],str) and bool(m[key].strip())),f"invalid {key}")
    wc=m.get("witness_commit")
    if wc is not None:
        require(_is_commit(wc) and wc in m["canonical_witness_id"],"witness commit not in canonical witness")
        match=_COMMIT_WITNESS.fullmatch(record.witness_id)
        if match:require(wc.startswith(match.group(2)),"witness commit does not complete witness prefix")
    else:
        # Local native job witnesses are bound by job ID plus pinned local evidence;
        # external witnesses without a pinned commit need a traceable permalink.
        require(m["origin"]==LOCAL or (m["witness_url"] or "").startswith("https://"),"external witness lacks traceable reference")

def _init():
    records=[]
    for r in loads(SEED_JSON):
        r["methods"]=tuple(r["methods"]);r["artifact_digests"]=tuple(r["artifact_digests"])
        records.append(Experience(**r))
    lib=build_library(records)
    meta_rows=loads(WITNESS_MAP_JSON)
    require(len(records)==len(meta_rows)==len(HISTORICAL_EXPERIENCE_IDS),"incomplete witness mapping")
    meta={};refs={};seen_crefs=set()
    def add(key,eid):
        if isinstance(key,str) and key:
            refs.setdefault(key,[])
            if eid not in refs[key]:refs[key].append(eid)
    legacy={}
    for record,m,eid in zip(records,meta_rows,HISTORICAL_EXPERIENCE_IDS):
        _validate_meta(record,m)
        require(m["experience_id"]==eid,"historical experience_id list mismatch")
        eid=record.identity
        # Preserve the exact historical experience_id; old IDs alias to it.
        legacy[eid]=eid
        frozen=MappingProxyType(dict(m));meta[eid]=frozen
    for old,new in legacy.items():
        if old in lib:add(old,new)
    for record in lib.values():
        eid=record.identity;m=meta[eid]
        add(eid,record.identity);add(m["experience_id"],eid)
        add(record.witness_id,eid);add(m["canonical_witness_id"],eid)
        cref=f"{m['canonical_witness_id']}#{record.methods[0]}"
        require(cref not in seen_crefs,"duplicate canonical reference")
        seen_crefs.add(cref);add(cref,eid)
        add(m["witness_url"],eid);add(m["witness_ref"],eid)
        add(record.source_path,eid);add(record.source_url,eid)
        wc=m["witness_commit"]
        if wc:
            add(wc,eid)
            if "@" in m["canonical_witness_id"]:
                ns=m["canonical_witness_id"].split("@",1)[0]
                add(f"{ns}@{wc}",eid)
        match=_COMMIT_WITNESS.fullmatch(record.witness_id)
        if match:
            add(f"{match.group(1)}@{match.group(2)}",eid)
    return (lib,MappingProxyType(meta),MappingProxyType(legacy),
            MappingProxyType({k:tuple(v) for k,v in refs.items()}))

LIBRARY,CANONICAL_WITNESSES,LEGACY_ID_MAP,_REF_INDEX=_init()

def resolve_experiences(ref):
    """Resolve an experience_id, legacy ID, witness ID/ref/URL or commit to all matching records."""
    require(isinstance(ref,str) and bool(ref),"invalid experience reference")
    ids=_REF_INDEX.get(ref,())
    require(bool(ids),"unknown experience reference")
    return tuple(LIBRARY[i] for i in ids)

def resolve_experience(ref):
    """Resolve a reference that must identify exactly one historical record."""
    rows=resolve_experiences(ref)
    require(len(rows)==1,"ambiguous experience reference; use resolve_experiences")
    return rows[0]

def resolve_experience_id(ref):
    return resolve_experience(ref).identity

def resolve_witness(witness_id):
    """Return all historical records carrying this witness (historical or canonical form)."""
    return resolve_experiences(witness_id)

def resolve_legacy_experience_id(experience_id):
    require(isinstance(experience_id,str) and experience_id in LEGACY_ID_MAP,"unknown legacy experience_id")
    return LEGACY_ID_MAP[experience_id]

def query_experiences(*,method=None,outcome=None,origin=None):
    require(method is None or method in METHODS,"unknown experience method")
    require(outcome is None or outcome in OUTCOMES,"unknown experience outcome")
    require(origin is None or origin in ORIGINS,"unknown experience origin")
    rows=[r.public() for r in LIBRARY.values() if (method is None or method in r.methods)
          and (outcome is None or outcome==r.outcome) and (origin is None or origin==r.origin)]
    body={"scope":"EXPERIENCE_LIBRARY","records":rows,"count":len(rows),
          "method":method,"outcome":outcome,"origin":origin,"runnable":False,"training_authorized":False}
    return {**body,"library_digest":digest(body)}

def experiences_for_proposal(proposal):
    # Keep the original proposal unchanged for strict demand recomputation.
    aliases={"structured_prune":("layer_prune","expert_prune","prune_recovery"),
             "ptq":("int8_ptq","mixed_precision"),"response_kd":("response_kd","explanation_kd"),
             "lora_sft":("lora_sft","qlora"),"evaluate":()}
    require(type(proposal) is dict and proposal.get("runnable") is False,"advisory proposal required")
    methods={m for s in proposal["steps"] for m in aliases.get(s["method"],())}
    rows=[r.public() for r in LIBRARY.values() if methods.intersection(r.methods)]
    body={"scope":"ADVISORY_EXPERIENCE","proposal_id":proposal["proposal_id"],"records":rows,
          "runnable":False,"training_authorized":False}
    return {**body,"experience_digest":digest(body)}


# ---------------------------------------------------------------------------
# R4.5 T06B structured local evidence contract (additive, observation-only).
#
# Historical Experience rows above carry free-text condition/lesson fields and are
# NEVER numeric parameter evidence (even when origin=LOCAL and SCOPED_SUCCESS).
# Numeric parameter suggestions require structured comparable LOCAL positive
# records validated here. Validation never grants training/run admission.
# ---------------------------------------------------------------------------

STRUCTURED_SCHEMA_VERSION = "structured-experience-v1"
STRUCTURED_OUTCOMES = frozenset({"POSITIVE", "NEGATIVE", "FAILURE", "BLOCKED"})
PROVENANCE_LOCAL_RUN = "LOCAL_RUN"
PROVENANCE_EXTERNAL_IMPORT = "EXTERNAL_IMPORT"
PROVENANCE_SYNTHETIC_FIXTURE = "SYNTHETIC_UNIT_FIXTURE"
EVIDENCE_PROVENANCES = frozenset({PROVENANCE_LOCAL_RUN, PROVENANCE_EXTERNAL_IMPORT, PROVENANCE_SYNTHETIC_FIXTURE})
SEMANTIC_STATUSES = frozenset({"REVIEWED", "PENDING_REVIEW", "DEGRADED"})
TERMINAL_STATES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED", "BLOCKED"})
STRUCTURED_EDITABLE_PARAMETERS = ("rank", "learning_rate", "max_steps")
POSITIVE_ADOPTIONS = frozenset({"POSITIVE", "CANDIDATE_POSITIVE", "SUPPORTED"})


def _s_text(v, name):
    require(isinstance(v, str) and bool(v.strip()), f"{name} must be a non-empty string")
    return v.strip()


def _s_int(v, name, minimum=None, maximum=None):
    require(type(v) is int, f"{name} must be an integer")
    if minimum is not None:
        require(v >= minimum, f"{name} below minimum {minimum}")
    if maximum is not None:
        require(v <= maximum, f"{name} above maximum {maximum}")
    return v


def _s_num(v, name):
    require(type(v) in (int, float) and math.isfinite(v),
            f"{name} must be a finite number")
    return float(v)


def _s_bool(v, name):
    require(type(v) is bool, f"{name} must be a bool")
    return v


def _s_sha(v, name):
    require(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v),
            f"{name} must be a lowercase 64-hex sha256")
    return v


def _strict(obj, allowed, required, name):
    require(isinstance(obj, dict), f"{name} must be an object")
    extra = sorted((str(k) for k in set(obj) - set(allowed)))
    require(not extra, f"{name} has unknown fields: {', '.join(extra)}")
    missing = [k for k in required if k not in obj]
    require(not missing, f"{name} missing required fields: {', '.join(missing)}")


def _put_opt(dst, src, key, normalizer):
    if src.get(key) is not None:
        dst[key] = normalizer(src[key])


def _norm_model(obj):
    _strict(obj, {"model_id", "version", "content_digest", "tokenizer_digest"},
            ["model_id", "version"], "model")
    out = {"model_id": _s_text(obj["model_id"], "model_id"), "version": _s_text(obj["version"], "model.version")}
    for k in ("content_digest", "tokenizer_digest"):
        if obj.get(k) is not None:
            out[k] = _s_sha(obj[k], f"model.{k}")
    return out


def _norm_directions(value):
    require(isinstance(value, (list, tuple)) and len(value) > 0, "directions must be a non-empty list")
    items = [_s_text(d, "direction") for d in value]
    return sorted(set(items))


def _norm_backend(obj):
    _strict(obj, {"route", "dtype", "device", "backend_id"}, ["route", "dtype"], "backend")
    out = {"route": _s_text(obj["route"], "backend.route"), "dtype": _s_text(obj["dtype"], "backend.dtype")}
    for k in ("device", "backend_id"):
        if obj.get(k) is not None:
            out[k] = _s_text(obj[k], f"backend.{k}")
    return out


def _norm_data_distribution(obj, dirs):
    allowed = {"dataset_id", "version", "role", "direction_counts", "unique_rows",
               "supervised_tokens", "family_mix_digest"}
    _strict(obj, allowed, ["dataset_id", "version", "role", "direction_counts", "unique_rows"],
            "data_distribution")
    require(obj["role"] == "FIT", "data_distribution.role must be FIT (non-FIT data cannot train or suggest)")
    dc = obj["direction_counts"]
    require(isinstance(dc, dict) and set(dc.keys()) == set(dirs) and bool(dc),
            "direction_counts keys must exactly cover directions")
    out_dc = {d: _s_int(dc[d], f"direction_counts.{d}", 1) for d in sorted(dirs)}
    out = {
        "dataset_id": _s_text(obj["dataset_id"], "data_distribution.dataset_id"),
        "version": _s_text(obj["version"], "data_distribution.version"),
        "role": "FIT",
        "direction_counts": out_dc,
        "unique_rows": _s_int(obj["unique_rows"], "unique_rows", 1),
    }
    if obj.get("supervised_tokens") is not None:
        out["supervised_tokens"] = _s_int(obj["supervised_tokens"], "data_distribution.supervised_tokens", 1)
    if obj.get("family_mix_digest") is not None:
        out["family_mix_digest"] = _s_sha(obj["family_mix_digest"], "data_distribution.family_mix_digest")
    return out


def _norm_budget(obj):
    if isinstance(obj, dict) and "supervised_tokens" in obj:
        obj = dict(obj)
        alias = obj.pop("supervised_tokens")
        if "token_budget" in obj and obj["token_budget"] is not None and alias is not None:
            require(obj["token_budget"] == alias, "token_budget and supervised_tokens alias disagree")
        if alias is not None:
            obj["token_budget"] = alias
    _strict(obj, {"max_steps", "token_budget", "token_tolerance", "update_tolerance"},
            ["max_steps"], "budget")
    out = {"max_steps": _s_int(obj["max_steps"], "budget.max_steps", 1)}
    if obj.get("token_budget") is not None:
        out["token_budget"] = _s_int(obj["token_budget"], "budget.token_budget", 1)
    out["token_tolerance"] = _s_int(obj.get("token_tolerance", 0), "budget.token_tolerance", 0)
    out["update_tolerance"] = _s_int(obj.get("update_tolerance", 0), "budget.update_tolerance", 0)
    return out


def _norm_parameters(obj):
    require(isinstance(obj, dict) and bool(obj), "parameters must be a non-empty object")
    extra = sorted(str(k) for k in set(obj) - set(STRUCTURED_EDITABLE_PARAMETERS))
    require(not extra, "parameters contain non-T01-editable fields: " + ", ".join(extra))
    out = {}
    for k, v in obj.items():
        if k == "rank":
            out[k] = _s_int(v, "parameters.rank", 1, 64)
        elif k == "max_steps":
            out[k] = _s_int(v, "parameters.max_steps", 1, 1000000)
        else:
            lr = _s_num(v, "parameters.learning_rate")
            require(0 < lr <= 1.0, "parameters.learning_rate must be in (0, 1.0]")
            out[k] = lr
    return out


def _norm_execution(obj):
    allowed = {"terminal_state", "training_completed", "actual_updates", "reload_ok", "actual_tokens",
               "failure_code", "training_receipt_digest", "artifact_digest", "base_digest"}
    _strict(obj, allowed, ["terminal_state", "training_completed", "actual_updates", "reload_ok"], "execution")
    require(obj["terminal_state"] in TERMINAL_STATES, "invalid execution.terminal_state")
    out = {
        "terminal_state": obj["terminal_state"],
        "training_completed": _s_bool(obj["training_completed"], "execution.training_completed"),
        "actual_updates": _s_int(obj["actual_updates"], "execution.actual_updates", 0),
        "reload_ok": _s_bool(obj["reload_ok"], "execution.reload_ok"),
    }
    if obj.get("actual_tokens") is not None:
        out["actual_tokens"] = _s_int(obj["actual_tokens"], "execution.actual_tokens", 0)
    if obj.get("failure_code") is not None:
        out["failure_code"] = _s_text(obj["failure_code"], "execution.failure_code")
    for k in ("training_receipt_digest", "artifact_digest", "base_digest"):
        if obj.get(k) is not None:
            out[k] = _s_sha(obj[k], f"execution.{k}")
    return out


def _norm_dir_metric(obj):
    allowed = {"n", "complete", "missing_reference_count", "delta_corpus_chrfpp",
               "delta_sentence_chrfpp", "candidate_semantic_status", "severe_count_delta",
               "length_cap_increased", "disputed_count_delta", "corpus_delta_interval"}
    required = ["n", "complete", "missing_reference_count", "delta_corpus_chrfpp",
                "delta_sentence_chrfpp", "candidate_semantic_status", "severe_count_delta",
                "length_cap_increased"]
    _strict(obj, allowed, required, "direction metrics")
    n = _s_int(obj["n"], "n", 1)
    complete = _s_int(obj["complete"], "complete", 0, n)
    out = {
        "n": n,
        "complete": complete,
        "missing_reference_count": _s_int(obj["missing_reference_count"], "missing_reference_count", 0, n),
        "delta_corpus_chrfpp": _s_num(obj["delta_corpus_chrfpp"], "delta_corpus_chrfpp"),
        "delta_sentence_chrfpp": (None if obj["delta_sentence_chrfpp"] is None
                                  else _s_num(obj["delta_sentence_chrfpp"], "delta_sentence_chrfpp")),
        "candidate_semantic_status": obj["candidate_semantic_status"],
        "severe_count_delta": _s_int(obj["severe_count_delta"], "severe_count_delta"),
        "length_cap_increased": _s_bool(obj["length_cap_increased"], "length_cap_increased"),
        "disputed_count_delta": (None if obj.get("disputed_count_delta") is None
                                 else _s_int(obj["disputed_count_delta"], "disputed_count_delta")),
    }
    require(out["candidate_semantic_status"] in SEMANTIC_STATUSES, "invalid candidate_semantic_status")
    if obj.get("corpus_delta_interval") is not None:
        iv = obj["corpus_delta_interval"]
        _strict(iv, {"low", "high"}, ["low", "high"], "corpus_delta_interval")
        low, high = _s_num(iv["low"], "interval.low"), _s_num(iv["high"], "interval.high")
        require(low <= high, "interval.low must not exceed interval.high")
        out["corpus_delta_interval"] = {"low": low, "high": high}
    return out


def _norm_evaluation(obj, dirs):
    allowed = {"role", "protocol_digest", "budget_matched", "comparable", "directions",
               "retention_regressed", "report_digest"}
    _strict(obj, allowed, ["role", "protocol_digest", "budget_matched", "comparable", "directions"],
            "evaluation")
    require(obj["role"] == "DEV_SELECTION",
            "evaluation.role must be DEV_SELECTION (independent evaluation is never used for selection)")
    dm = obj["directions"]
    require(isinstance(dm, dict) and set(dm.keys()) == set(dirs),
            "evaluation.directions must exactly cover record directions")
    out = {
        "role": "DEV_SELECTION",
        "protocol_digest": _s_sha(obj["protocol_digest"], "evaluation.protocol_digest"),
        "budget_matched": _s_bool(obj["budget_matched"], "evaluation.budget_matched"),
        "comparable": _s_bool(obj["comparable"], "evaluation.comparable"),
        "directions": {d: _norm_dir_metric(dm[d]) for d in sorted(dirs)},
        # Explicit bool required for positive eligibility; absent/None stays UNKNOWN and fails closed.
        "retention_regressed": (None if obj.get("retention_regressed") is None
                                else _s_bool(obj["retention_regressed"], "evaluation.retention_regressed")),
    }
    if obj.get("report_digest") is not None:
        out["report_digest"] = _s_sha(obj["report_digest"], "evaluation.report_digest")
    return out


def _norm_source(obj):
    allowed = {"run_id", "receipt_digest", "source_id", "witness_id", "plan_digest",
               "snapshot_digest", "source_commit", "source_path", "source_url",
               "comparison_report_digest"}
    _strict(obj, allowed, [], "source")
    for key in ("run_id", "receipt_digest", "source_id", "witness_id"):
        if obj.get(key) is not None:
            break
    else:
        require(False, "source requires at least one of run_id, receipt_digest, source_id, witness_id")
    out = {}
    for k in ("run_id", "source_id", "witness_id"):
        _put_opt(out, obj, k, lambda v: _s_text(v, f"source.{k}"))
    for k in ("receipt_digest", "plan_digest", "snapshot_digest", "comparison_report_digest"):
        _put_opt(out, obj, k, lambda v: _s_sha(v, f"source.{k}"))
    if obj.get("source_commit") is not None:
        _s_commit = obj["source_commit"]
        require(isinstance(_s_commit, str) and len(_s_commit) == 40
                and all(c in "0123456789abcdef" for c in _s_commit), "invalid source.source_commit")
        out["source_commit"] = _s_commit
    if obj.get("source_path") is not None:
        sp = _s_text(obj["source_path"], "source.source_path")
        require(".." not in sp.split("/") and not sp.startswith(("/", "\\")) and ":" not in sp,
                "source.source_path must be a relative path without traversal")
        out["source_path"] = sp
    if obj.get("source_url") is not None:
        su = _s_text(obj["source_url"], "source.source_url")
        require(su.startswith("https://"), "source.source_url must use https://")
        out["source_url"] = su
    return out


def _normalize_structured_body(obj):
    _strict(obj, {
        "schema_version", "origin", "provenance", "method", "template_id", "model",
        "directions", "backend", "data_distribution", "budget", "seed", "parameters",
        "execution", "evaluation", "outcome", "source", "adoption", "notes",
    }, ["origin", "provenance", "method", "model", "directions", "backend",
        "data_distribution", "budget", "seed", "parameters", "execution",
        "evaluation", "outcome", "source"], "structured_experience")
    require(obj.get("schema_version", STRUCTURED_SCHEMA_VERSION) == STRUCTURED_SCHEMA_VERSION,
            "unsupported structured experience schema_version")
    require(obj["origin"] in ORIGINS, "structured experience origin must be LOCAL or EXTERNAL")
    require(obj["provenance"] in EVIDENCE_PROVENANCES, "invalid structured experience provenance")
    if obj["origin"] == LOCAL:
        require(obj["provenance"] in (PROVENANCE_LOCAL_RUN, PROVENANCE_SYNTHETIC_FIXTURE),
                "origin LOCAL requires provenance LOCAL_RUN or SYNTHETIC_UNIT_FIXTURE")
    else:
        require(obj["provenance"] in (PROVENANCE_EXTERNAL_IMPORT, PROVENANCE_SYNTHETIC_FIXTURE),
                "origin EXTERNAL cannot claim provenance LOCAL_RUN")
    require(isinstance(obj["method"], str) and obj["method"] in METHODS, "unknown structured experience method")
    require(obj["outcome"] in STRUCTURED_OUTCOMES, "invalid structured outcome")
    dirs = _norm_directions(obj["directions"])
    body = {
        "schema_version": STRUCTURED_SCHEMA_VERSION,
        "origin": obj["origin"],
        "provenance": obj["provenance"],
        "method": obj["method"],
        "model": _norm_model(obj["model"]),
        "directions": dirs,
        "backend": _norm_backend(obj["backend"]),
        "data_distribution": _norm_data_distribution(obj["data_distribution"], dirs),
        "budget": _norm_budget(obj["budget"]),
        "seed": _s_int(obj["seed"], "seed", 0, 2**32 - 1),
        "parameters": _norm_parameters(obj["parameters"]),
        "execution": _norm_execution(obj["execution"]),
        "evaluation": _norm_evaluation(obj["evaluation"], dirs),
        "outcome": obj["outcome"],
        "source": _norm_source(obj["source"]),
    }
    if obj.get("template_id") is not None:
        body["template_id"] = _s_text(obj["template_id"], "template_id")
    if obj.get("adoption") is not None:
        body["adoption"] = _s_text(obj["adoption"], "adoption")
    if obj.get("notes") is not None:
        notes = obj["notes"]
        require(isinstance(notes, str) and len(notes) <= 2000, "notes must be a string of at most 2000 chars")
        body["notes"] = notes
    return body


@dataclass(frozen=True, slots=True, init=False)
class StructuredExperience:
    """Immutable validated structured evidence record; never execution admission."""

    _body_json: str

    def __init__(self, record):
        if isinstance(record, StructuredExperience):
            body_json = record._body_json
        else:
            require(isinstance(record, dict), "structured experience must be a dict or StructuredExperience")
            try:
                obj = loads(canonical(record).decode("utf-8"))
            except Exception as exc:
                require(False, f"structured experience must be finite JSON data: {exc}")
            claimed = obj.pop("record_digest", None)
            if claimed is not None:
                _s_sha(claimed, "record_digest")
            body = _normalize_structured_body(obj)
            if claimed is not None:
                require(claimed == digest(body), "structured experience record_digest mismatch")
            body_json = canonical(body).decode("utf-8")
        object.__setattr__(self, "_body_json", body_json)

    @property
    def identity(self):
        return digest(loads(self._body_json))

    @property
    def record_digest(self):
        return self.identity

    @property
    def data(self):
        return loads(self._body_json)

    @property
    def origin(self):
        return self.data["origin"]

    @property
    def provenance(self):
        return self.data["provenance"]

    @property
    def outcome(self):
        return self.data["outcome"]

    @property
    def method(self):
        return self.data["method"]

    @property
    def parameters(self):
        return self.data["parameters"]

    @property
    def seed(self):
        return self.data["seed"]

    @property
    def conditions(self):
        d = self.data
        return {k: d[k] for k in ("model", "directions", "backend", "data_distribution", "budget")}

    @property
    def positive(self):
        return positive_quality_assessment(self)["positive"]

    def to_dict(self):
        return {**self.data, "record_digest": self.identity}


def validate_structured_experience(record):
    """Validate and return an immutable StructuredExperience (never an admission grant)."""
    return record if isinstance(record, StructuredExperience) else StructuredExperience(record)


def build_structured_library(records):
    """Build an immutable digest->record map; duplicate identities are rejected."""
    result = {}
    for record in records:
        row = validate_structured_experience(record)
        require(row.record_digest not in result, "duplicate structured experience identity")
        result[row.record_digest] = row
    return MappingProxyType(result)


def positive_quality_assessment(record):
    """Compute structured local positive eligibility from metrics/execution, never a claim.

    Mirrors directional.development_gate plus execution/reload and outer budget
    verification so a self-declared POSITIVE label or completed run with negative
    DEV/semantic results (e.g. DF13) cannot become positive numeric support.
    """
    body = validate_structured_experience(record).data
    reasons = []
    if body["origin"] != LOCAL:
        reasons.append("ORIGIN_NOT_LOCAL")
    if body["outcome"] != "POSITIVE":
        reasons.append("DECLARED_OUTCOME_NOT_POSITIVE")
    if body.get("adoption") is not None and body["adoption"] not in POSITIVE_ADOPTIONS:
        reasons.append("ADOPTION_NOT_POSITIVE")

    ex = body["execution"]
    b = body["budget"]
    if not ex["training_completed"] or ex["terminal_state"] != "COMPLETED":
        reasons.append("EXECUTION_NOT_COMPLETED")
    if ex["actual_updates"] <= 0:
        reasons.append("NO_ACTUAL_UPDATES")
    elif abs(ex["actual_updates"] - b["max_steps"]) > b["update_tolerance"]:
        reasons.append("ACTUAL_UPDATES_OUTSIDE_BUDGET_TOLERANCE")
    if not ex["reload_ok"]:
        reasons.append("RELOAD_NOT_VERIFIED")
    if b.get("token_budget") is not None:
        if ex.get("actual_tokens") is None:
            reasons.append("ACTUAL_TOKENS_UNKNOWN")
        elif abs(ex["actual_tokens"] - b["token_budget"]) > b["token_tolerance"]:
            reasons.append("ACTUAL_TOKENS_OUTSIDE_BUDGET_TOLERANCE")

    ev = body["evaluation"]
    if not ev["budget_matched"]:
        reasons.append("BUDGET_MISMATCH")
    if not ev["comparable"]:
        reasons.append("NOT_COMPARABLE")
    if ev["retention_regressed"] is None:
        reasons.append("RETENTION_REGRESSED_UNKNOWN")
    elif ev["retention_regressed"]:
        reasons.append("RETENTION_REGRESSED")

    direction_reasons = {}
    for d in sorted(body["directions"]):
        m = ev["directions"][d]
        drs = []
        if m["complete"] != m["n"]:
            drs.append("CANDIDATE_OUTPUTS_INCOMPLETE")
        if m["missing_reference_count"] != 0:
            drs.append("MISSING_REFERENCE")
        dc, ds = m["delta_corpus_chrfpp"], m["delta_sentence_chrfpp"]
        if ds is not None and ds > 0 and dc < 0:
            drs.append("SENTENCE_POSITIVE_CORPUS_NEGATIVE")
        if dc <= 0:
            drs.append("CORPUS_CHRFPP_NOT_IMPROVED")
        if ds is None:
            drs.append("SENTENCE_MEAN_UNKNOWN")
        elif ds <= 0:
            drs.append("SENTENCE_MEAN_NOT_IMPROVED")
        sem = m["candidate_semantic_status"]
        if sem == "DEGRADED":
            drs.append("SEMANTIC_DEGRADED")
        elif sem != "REVIEWED":
            drs.append("SEMANTIC_PENDING_REVIEW")
        if m["severe_count_delta"] > 0:
            drs.append("SEVERE_COUNT_INCREASED")
        if m["length_cap_increased"]:
            drs.append("LENGTH_CAP_INCREASED")
        if m["disputed_count_delta"] is None:
            drs.append("DISPUTED_COUNT_DELTA_UNKNOWN")
        elif m["disputed_count_delta"] > 0:
            drs.append("DISPUTED_INCREASED")
        direction_reasons[d] = drs
        reasons.extend(f"{code}@{d}" for code in drs)

    positive = not reasons
    return {
        "positive": positive,
        "declared_outcome": body["outcome"],
        "effective_outcome": ("POSITIVE" if positive else
                              "NEGATIVE" if body["outcome"] == "POSITIVE" else body["outcome"]),
        "origin": body["origin"],
        "provenance": body["provenance"],
        "reasons": reasons,
        "direction_reasons": direction_reasons,
    }


def normalize_advisor_conditions(*, model, directions, backend, data_distribution, budget):
    """Canonicalize the five structured filter inputs (identical normalizers as records)."""
    dirs = _norm_directions(directions)
    return {
        "model": _norm_model(model),
        "directions": dirs,
        "backend": _norm_backend(backend),
        "data_distribution": _norm_data_distribution(data_distribution, dirs),
        "budget": _norm_budget(budget),
    }


def _subset_mismatch(qd, rd):
    return any(k not in rd or rd[k] != v for k, v in qd.items())


def match_structured_experience(record, *, model, directions, backend, data_distribution, budget,
                                method=None, template_id=None):
    """Structured condition match (pre-explanation filter); seed is intentionally not a filter."""
    row = validate_structured_experience(record)
    r = row.data
    q = normalize_advisor_conditions(model=model, directions=directions, backend=backend,
                                     data_distribution=data_distribution, budget=budget)
    reasons, details = [], {}

    def fail(code, field, expected, observed):
        reasons.append(code)
        details[code] = {"field": field, "expected": expected, "observed": observed}

    if method is not None and r["method"] != method:
        fail("METHOD_MISMATCH", "method", method, r["method"])
    if template_id is not None and r.get("template_id") is not None and r["template_id"] != template_id:
        fail("TEMPLATE_MISMATCH", "template_id", template_id, r.get("template_id"))
    if _subset_mismatch(q["model"], r["model"]):
        fail("MODEL_MISMATCH", "model", q["model"], r["model"])
    if r["directions"] != q["directions"]:
        fail("DIRECTIONS_MISMATCH", "directions", q["directions"], r["directions"])
    if _subset_mismatch(q["backend"], r["backend"]):
        fail("BACKEND_MISMATCH", "backend", q["backend"], r["backend"])
    if _subset_mismatch(q["data_distribution"], r["data_distribution"]):
        fail("DATA_DISTRIBUTION_MISMATCH", "data_distribution", q["data_distribution"], r["data_distribution"])
    if _subset_mismatch(q["budget"], r["budget"]):
        fail("BUDGET_MISMATCH", "budget", q["budget"], r["budget"])
    return {"record_digest": row.record_digest, "matched": not reasons,
            "reasons": reasons, "details": details}


def filter_structured_experiences(records, *, model, directions, backend, data_distribution, budget,
                                  method=None, template_id=None):
    """Filter structured records by exact structured conditions; deterministic order."""
    by_id = {}
    for item in records:
        row = validate_structured_experience(item)
        by_id[row.record_digest] = row
    matched, excluded = [], []
    for rid in sorted(by_id):
        row = by_id[rid]
        m = match_structured_experience(row, model=model, directions=directions, backend=backend,
                                        data_distribution=data_distribution, budget=budget,
                                        method=method, template_id=template_id)
        if m["matched"]:
            matched.append(row.to_dict())
        else:
            excluded.append({"record_digest": rid, "reasons": m["reasons"], "details": m["details"],
                             "origin": row.origin, "provenance": row.provenance})
    return {"matched": matched, "excluded": excluded, "total": len(by_id),
            "matched_count": len(matched), "excluded_count": len(excluded)}


def structured_experience_spec():
    """JSON-safe schema/rule summary for Studio service and UI integrators."""
    return {
        "schema_version": STRUCTURED_SCHEMA_VERSION,
        "origin_values": sorted(ORIGINS),
        "provenance_values": sorted(EVIDENCE_PROVENANCES),
        "provenance_rules": {
            "LOCAL": [PROVENANCE_LOCAL_RUN, PROVENANCE_SYNTHETIC_FIXTURE],
            "EXTERNAL": [PROVENANCE_EXTERNAL_IMPORT, PROVENANCE_SYNTHETIC_FIXTURE],
        },
        "outcomes": sorted(STRUCTURED_OUTCOMES),
        "semantic_statuses": sorted(SEMANTIC_STATUSES),
        "terminal_states": sorted(TERMINAL_STATES),
        "editable_parameters": list(STRUCTURED_EDITABLE_PARAMETERS),
        "parameter_ranges": {
            "rank": {"type": "integer", "minimum": 1, "maximum": 64},
            "learning_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.0},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 1000000},
        },
        "condition_fields": ["model", "directions", "backend", "data_distribution", "budget"],
        "condition_shapes": {
            "model": {"required": ["model_id", "version"], "optional": ["content_digest", "tokenizer_digest"]},
            "backend": {"required": ["route", "dtype"], "optional": ["device", "backend_id"]},
            "data_distribution": {
                "required": ["dataset_id", "version", "role=FIT", "direction_counts", "unique_rows"],
                "optional": ["supervised_tokens", "family_mix_digest"],
            },
            "budget": {"required": ["max_steps"], "optional": ["token_budget", "token_tolerance", "update_tolerance"]},
        },
        "positive_gate": {
            "origin": "LOCAL", "outcome": "POSITIVE",
            "source_authenticity": "provenance=LOCAL_RUN requires verify_structured_source(record, trusted_receipts=...) == verified against a persisted trusted receipt (exact run_id and canonical record_digest); unverified records are risk-only and never numeric support",
            "execution": "terminal_state=COMPLETED, training_completed=True, actual_updates>0 within budget tolerance, reload_ok=True",
            "evaluation": "role=DEV_SELECTION, budget_matched=True, comparable=True, retention_regressed explicitly present and False (None/absent fails closed); every direction has n=complete>0, missing_reference_count=0, delta_corpus_chrfpp>0, delta_sentence_chrfpp>0, candidate_semantic_status=REVIEWED, severe_count_delta<=0, length_cap_increased=False, disputed_count_delta explicitly present and <=0 (None/absent fails closed)",
            "adoption": "if present, must be one of " + ", ".join(sorted(POSITIVE_ADOPTIONS)),
        },
        "runnable": False,
        "training_authorized": False,
        "training_admission_granted": False,
    }


TRUSTED_RECEIPT_SCHEMA_VERSION = "trusted-local-receipt-v1"
TRUSTED_RECEIPT_SOURCE_KINDS = frozenset({"PERSISTED_LOCAL_RECEIPT"})


def _trusted_receipt_body(receipt):
    """Canonicalize and integrity-check a trusted receipt envelope (raises ContractError)."""
    require(isinstance(receipt, dict), "trusted_receipt must be an object")
    if "evidence" in receipt and "record" not in receipt:
        receipt = dict(receipt)
        receipt["record"] = receipt.pop("evidence")
    _strict(receipt, {"schema_version", "run_id", "receipt_digest", "source_kind", "record",
                      "training_receipt_digest"},
            ["run_id", "record"], "trusted_receipt")
    if receipt.get("schema_version") is not None:
        require(receipt["schema_version"] == TRUSTED_RECEIPT_SCHEMA_VERSION,
                "unsupported trusted receipt schema_version")
    run_id = _s_text(receipt["run_id"], "trusted_receipt.run_id")
    source_kind = receipt.get("source_kind") or "PERSISTED_LOCAL_RECEIPT"
    require(source_kind in TRUSTED_RECEIPT_SOURCE_KINDS, "invalid trusted_receipt.source_kind")
    rec_row = validate_structured_experience(receipt["record"])
    require(rec_row.origin == LOCAL, "trusted local receipt must embed an origin=LOCAL record")
    rec_dict = rec_row.to_dict()
    inner_run_id = rec_dict["source"].get("run_id")
    require(inner_run_id is None or inner_run_id == run_id,
            "trusted receipt run_id differs from embedded record source.run_id")
    body = {
        "schema_version": TRUSTED_RECEIPT_SCHEMA_VERSION,
        "run_id": run_id,
        "source_kind": source_kind,
        "record": rec_dict,
    }
    if receipt.get("training_receipt_digest") is not None:
        body["training_receipt_digest"] = _s_sha(receipt["training_receipt_digest"],
                                                "trusted_receipt.training_receipt_digest")
    computed = digest(body)
    if receipt.get("receipt_digest") is not None:
        supplied = _s_sha(receipt["receipt_digest"], "trusted_receipt.receipt_digest")
        require(supplied == computed, "trusted receipt_digest does not match canonical receipt body")
    return body, computed


def build_trusted_receipt(record, *, run_id=None, source_kind="PERSISTED_LOCAL_RECEIPT",
                          training_receipt_digest=None):
    """Seal a validated LOCAL structured record into a digest-bound trusted receipt.

    For unit tests and for the future T05B persisted-receipt store. This function
    only formats and seals the canonical envelope: trust comes from the trusted
    CALLER PATH (future T05B service loading persisted run receipts from its own
    store and passing them via trusted_receipts), never from user-supplied dicts
    self-sealing with this helper.
    """
    row = validate_structured_experience(record)
    require(row.origin == LOCAL, "trusted receipts only bind origin=LOCAL records")
    rid = run_id if run_id is not None else row.data["source"].get("run_id")
    require(rid is not None, "build_trusted_receipt requires a run_id")
    body = {
        "schema_version": TRUSTED_RECEIPT_SCHEMA_VERSION,
        "run_id": _s_text(rid, "run_id"),
        "source_kind": source_kind,
        "record": row.to_dict(),
    }
    if training_receipt_digest is not None:
        body["training_receipt_digest"] = _s_sha(training_receipt_digest, "training_receipt_digest")
    _trusted_receipt_body(body)
    return {**body, "receipt_digest": digest(body)}


def verify_structured_source(record, *, trusted_receipts=None):
    """Cross-verify a structured LOCAL_RUN record against trusted receipts.

    Boundary contract: raw caller dicts with origin=LOCAL and provenance=LOCAL_RUN
    are NOT trusted by themselves. Numeric LOCAL_RUN support requires a unique,
    digest-intact trusted receipt resolved by exact run_id (and receipt_digest when
    declared in record.source), whose sealed canonical record_digest equals this
    record's canonical record_digest. Unverified records must be treated as
    risk-only context, never as positive support or verified failures. This check
    never grants training or run admission.
    """
    row = validate_structured_experience(record)
    d = row.data
    reasons = []
    if d["origin"] != LOCAL:
        reasons.append("ORIGIN_NOT_LOCAL")
    if d["provenance"] != PROVENANCE_LOCAL_RUN:
        reasons.append("PROVENANCE_NOT_LOCAL_RUN")

    run_id = d["source"].get("run_id")
    ref_digest = d["source"].get("receipt_digest")
    if run_id is None and ref_digest is None:
        reasons.append("SOURCE_RECEIPT_REFERENCE_MISSING")
    if d["provenance"] == PROVENANCE_LOCAL_RUN and not run_id:
        reasons.append("SOURCE_RUN_ID_MISSING")

    if trusted_receipts is None:
        items = []
    elif isinstance(trusted_receipts, dict) or isinstance(trusted_receipts, MappingProxyType):
        items = list(trusted_receipts.values())
    elif isinstance(trusted_receipts, (list, tuple)):
        items = list(trusted_receipts)
    else:
        require(False, "trusted_receipts must be a sequence or mapping of trusted receipts")

    candidates, invalid_receipts = [], 0
    for item in items:
        try:
            body, computed = _trusted_receipt_body(item)
        except ValueError:
            invalid_receipts += 1
            continue
        candidates.append((body, computed))

    by_lookup = []
    for body, computed in candidates:
        if run_id is not None and body["run_id"] != run_id:
            continue
        if run_id is None and ref_digest is not None:
            if computed != ref_digest and body.get("training_receipt_digest") != ref_digest:
                continue
        by_lookup.append((body, computed))

    ref_mismatch = False
    matched = []
    if ref_digest is not None:
        for body, computed in by_lookup:
            if computed == ref_digest or body.get("training_receipt_digest") == ref_digest:
                matched.append((body, computed))
        if by_lookup and not matched:
            ref_mismatch = True
    else:
        matched = by_lookup

    if not reasons:
        if ref_mismatch:
            reasons.append("SOURCE_RECEIPT_DIGEST_MISMATCH")
        uniq_map = {computed: body for body, computed in matched}
        uniq = [(uniq_map[k], k) for k in sorted(uniq_map)]
        verified_receipt_digest = None
        if len(uniq) == 0:
            if "SOURCE_RECEIPT_DIGEST_MISMATCH" not in reasons:
                reasons.append("TRUSTED_RECEIPT_NOT_FOUND")
        elif len(uniq) > 1:
            reasons.append("AMBIGUOUS_TRUSTED_RECEIPT")
        else:
            body, computed = uniq[0]
            verified_receipt_digest = computed
            embedded = validate_structured_experience(body["record"])
            if embedded.record_digest != row.record_digest:
                reasons.append("RECEIPT_RECORD_MISMATCH")
    else:
        verified_receipt_digest = None

    return {
        "verified": not reasons,
        "verified_source": not reasons,
        "record_digest": row.record_digest,
        "run_id": run_id,
        "receipt_digest": verified_receipt_digest if verified_receipt_digest is not None else ref_digest,
        "reasons": reasons,
        "invalid_trusted_receipts_ignored": invalid_receipts,
        "runnable": False,
        "training_authorized": False,
    }
