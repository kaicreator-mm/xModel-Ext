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


# ---------------------------------------------------------------------------
# R6 09A durable experience ledger contracts (additive, observation-only).
#
# attemptEvent -> Fact; runTerminal -> Experience (RunExperience run-terminal record
# linked by exact fact_ids/fact_digests of immutable append-only Fact versions and by
# exact 06A event sequences). Distinct from historical seed `Experience` above and
# from `StructuredExperience`. Pure deterministic derivation from persisted 06A
# sources: missing environment/metrics/versions/recovery/timestamp fields stay
# None/UNKNOWN and are listed in `unknown_fields` (never inferred from current machine,
# sibling attempts, mutable current task pointers, or backfill clock). Nothing here
# grants run/training/adoption authority.
# ---------------------------------------------------------------------------

FACT_SCHEMA_VERSION = "xmodel.r6.experience-fact.v1"
RUN_EXPERIENCE_SCHEMA_VERSION = "xmodel.r6.run-experience.v1"

RUN_TERMINAL_EVENT_KINDS = frozenset({"COMPLETE", "FAILED", "CANCELLED"})
RUN_OUTCOME_MAP = {"COMPLETE": "SUCCEEDED", "FAILED": "FAILED", "CANCELLED": "CANCELLED"}
ATTEMPT_FACT_EVENT_KINDS = frozenset({
    "TASK_ATTEMPT_STARTED", "TASK_COMMITTED", "TASK_FAILED", "TASK_SKIPPED",
    "TASK_CANCELLED", "TASK_INTERRUPTED", "TASK_BLOCKED", "TASK_RECEIPT_INVALID",
    "TASK_PAUSED",
})
NON_ATTEMPT_TASK_KINDS = frozenset({"TASK_SKIPPED", "TASK_BLOCKED"})
FACT_STATUSES = frozenset({
    "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "SKIPPED", "INTERRUPTED", "BLOCKED",
})
SETTLED_FACT_STATUSES = frozenset({
    "SUCCEEDED", "FAILED", "CANCELLED", "SKIPPED", "INTERRUPTED", "BLOCKED",
})

_NEGATIVE_OUTCOME_LABELS = frozenset({
    "NEGATIVE", "NEGATIVE_RESULT", "REGRESSED", "REJECTED", "NO_GAIN",
    "NO_IMPROVEMENT", "ROLLBACK_TO_BASELINE",
})
_POSITIVE_OUTCOME_LABELS = frozenset({"POSITIVE", "IMPROVED"})
_NEGATIVE_ADOPTIONS = frozenset({"REJECTED", "REJECT", "NOT_ADOPTED", "ROLLBACK_TO_BASELINE"})
_NEGATIVE_DECISIONS = frozenset({"ROLLBACK_TO_BASELINE", "REJECT", "REJECTED", "NO_ADOPTION"})

_RESOURCE_USAGE_KEYS = (
    "peak_memory_bytes", "gpu_peak_memory_bytes", "peak_gpu_memory_bytes",
    "memory_peak_bytes", "vram_peak_bytes", "actual_tokens", "supervised_tokens",
    "actual_updates", "total_tokens", "elapsed_seconds", "step_time_seconds",
    "tokens_per_second",
)
_ADDITIVE_USAGE_KEYS = ("actual_tokens", "supervised_tokens", "actual_updates")


def _f_text_opt(v):
    return v.strip() if isinstance(v, str) and v.strip() else None


def _f_dict_opt(v):
    return loads(canonical(v).decode("utf-8")) if isinstance(v, dict) else None


def _f_num_opt(v):
    return float(v) if type(v) in (int, float) and math.isfinite(v) else None


def _f_int_opt(v):
    return v if type(v) is int else None


def _num_opt_first(*values):
    for v in values:
        n = _f_num_opt(v)
        if n is not None:
            return n
    return None


def _f_json_value(value, label):
    try:
        return loads(canonical(value).decode("utf-8"))
    except Exception as exc:
        require(False, f"{label} must be finite canonical JSON: {exc}")


def _f_str_list(value, label):
    require(isinstance(value, (list, tuple)), f"{label} must be a list of strings")
    out = []
    for item in value:
        require(isinstance(item, str) and bool(item.strip()), f"{label} item must be a non-empty string")
        out.append(item)
    return sorted(set(out))


def _f_int_list(value, label):
    require(isinstance(value, (list, tuple)), f"{label} must be a list of integers")
    out = []
    for item in value:
        require(type(item) is int and item >= 0, f"{label} item must be a non-negative integer")
        out.append(item)
    return sorted(set(out))


def _f_map_of_str(value, label):
    require(isinstance(value, dict), f"{label} must be an object")
    out = {}
    for k, v in value.items():
        require(isinstance(k, str) and bool(k) and isinstance(v, str) and bool(v),
                f"{label} entries must map non-empty strings to non-empty strings")
        out[k] = v
    return out


def _f_map_of_int(value, label):
    require(isinstance(value, dict), f"{label} must be an object")
    out = {}
    for k, v in value.items():
        require(isinstance(k, str) and bool(k) and type(v) is int and v >= 0,
                f"{label} entries must map non-negative integers")
        out[k] = v
    return out


def _f_decode_resume(value):
    if isinstance(value, str) and value.startswith("{"):
        try:
            parsed = loads(value)
            if type(parsed) is dict:
                return parsed
        except Exception:
            pass
    return value


def _f_parse_map_field(container, key):
    if not isinstance(container, dict):
        return None
    raw = container.get(key)
    if isinstance(raw, dict):
        return _f_json_value(raw, key)
    if isinstance(raw, str):
        try:
            obj = loads(raw)
        except Exception:
            return None
        return _f_json_value(obj, key) if type(obj) is dict else None
    return None


def _f_is_policy_skip(obj):
    from .template_graph import is_policy_skip
    return is_policy_skip(obj)


def _f_find_node(graph, task_id):
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        for n in graph["nodes"]:
            if isinstance(n, dict) and n.get("id") == task_id:
                return n
    return None


def _f_graph_template_revision(graph):
    if not isinstance(graph, dict):
        return None
    v = graph.get("template_revision")
    if type(v) is int:
        return v
    return _f_int_opt(graph.get("revision"))


def _f_graph_env_ref(graph, options, project_id):
    g = graph if isinstance(graph, dict) else {}
    o = options if isinstance(options, dict) else {}
    for cand in (g.get("environment"), o.get("environment"), o.get("environment_ref")):
        if isinstance(cand, dict):
            if cand.get("project_id") not in (None, project_id):
                return None
            return _f_dict_opt(cand)
    return None


def _f_snap_from_arg(environment_snapshot):
    if not isinstance(environment_snapshot, dict):
        return None
    snap = environment_snapshot.get("snapshot")
    if snap is None and isinstance(environment_snapshot.get("snapshot_json"), str):
        try:
            snap = loads(environment_snapshot["snapshot_json"])
        except Exception:
            snap = None
    return _f_dict_opt(snap)


def attempt_event_subject_key(task_id, *, kind, attempt_id=None, attempt=0, anchor_sequence=None):
    """Logical aggregation subject key for one attempt or one task-level observation.

    Attempt events group by exact `attempt:<attempt_id>` (multiple append-only Fact
    versions of one attempt share `subject_key` and differ in content-addressed
    `fact_id` and `version_index`). Non-attempt task observations (policy skip, block,
    condition gate failure, unstarted-task cancel) group by `(task_id, category,
    observation anchor event sequence)` so a new epoch's observation (after requeue)
    gets a NEW Fact rather than reusing/overwriting an earlier epoch's Fact, while
    exact duplicate deliveries inside one observation group share the same Fact.
    """
    _s_text(task_id, "task_id")
    require(isinstance(kind, str) and kind in ATTEMPT_FACT_EVENT_KINDS,
            "unsupported attempt fact event kind")
    aid = _f_text_opt(attempt_id)
    ano = attempt if type(attempt) is int and attempt >= 0 else 0
    if kind in ("TASK_ATTEMPT_STARTED", "TASK_COMMITTED", "TASK_PAUSED"):
        require(aid is not None, f"{kind} requires attempt_id")
    anchor = anchor_sequence if type(anchor_sequence) is int and anchor_sequence >= 0 else ano
    if kind in NON_ATTEMPT_TASK_KINDS:
        cat = "SKIPPED" if kind == "TASK_SKIPPED" else "BLOCKED"
        return (f"task:{task_id}:{cat}:s{anchor}", "TASK", None, ano, cat)
    if aid is not None:
        return ("attempt:" + aid, "ATTEMPT", aid, max(1, ano), "ATTEMPT")
    cat = {
        "TASK_FAILED": "FAILED", "TASK_CANCELLED": "CANCELLED",
        "TASK_INTERRUPTED": "INTERRUPTED", "TASK_PAUSED": "INTERRUPTED",
        "TASK_RECEIPT_INVALID": "RECEIPT_INVALID",
    }[kind]
    return (f"task:{task_id}:{cat}:s{anchor}", "TASK", None, ano, cat)


def run_experience_record_id(project_id, run_id, terminal_event_sequence):
    require(type(terminal_event_sequence) is int and terminal_event_sequence >= 0,
            "terminal_event_sequence must be a non-negative integer")
    return digest({
        "schema": RUN_EXPERIENCE_SCHEMA_VERSION, "project_id": project_id,
        "run_id": run_id, "terminal_event_sequence": terminal_event_sequence,
    })


def _norm_failure(obj):
    if obj is None:
        return None
    _strict(obj, {"code", "type", "detail", "origin"}, [], "failure")
    out = {}
    for k in ("code", "type", "detail", "origin"):
        v = obj.get(k)
        require(v is None or (isinstance(v, str) and bool(v.strip())),
                f"failure.{k} must be a non-empty string or null")
        out[k] = _f_text_opt(v)
    require(out["code"] is not None, "failure.code required")
    return out


def _norm_quality_section(obj):
    _strict(obj, {
        "status", "values", "evaluation", "outputs", "quality_outcome",
        "quality_status", "negative_result", "negative_reasons",
    }, ["status", "values", "quality_status", "negative_result", "negative_reasons"], "metrics")
    require(obj["status"] in ("OBSERVED", "UNKNOWN", "NOT_APPLICABLE"), "invalid metrics.status")
    require(obj["quality_status"] in ("POSITIVE", "NEGATIVE", "UNKNOWN", "NOT_APPLICABLE"),
            "invalid metrics.quality_status")
    require(obj["negative_result"] is None or type(obj["negative_result"]) is bool,
            "metrics.negative_result must be bool or null")
    vals = _f_json_value(obj["values"], "metrics.values")
    require(isinstance(vals, dict), "metrics.values must be an object")
    return {
        "status": obj["status"],
        "values": vals,
        "evaluation": _f_dict_opt(obj.get("evaluation")),
        "outputs": _f_dict_opt(obj.get("outputs")),
        "quality_outcome": _f_text_opt(obj.get("quality_outcome")),
        "quality_status": obj["quality_status"],
        "negative_result": obj["negative_result"],
        "negative_reasons": sorted(set(_f_str_list(obj["negative_reasons"], "metrics.negative_reasons"))),
    }


_FACT_BODY_KEYS = (
    "schema_version", "fact_id", "project_id", "run_id", "task_id", "attempt",
    "attempt_id", "subject_kind", "subject_key", "status", "settled", "policy_skip",
    "skip_reason", "reason", "invalidated", "failure", "versions", "parameters",
    "environment", "resources", "metrics", "recovery", "source_event_sequences",
    "unknown_fields",
)


def _normalize_fact_body(obj):
    _strict(obj, set(_FACT_BODY_KEYS), sorted(set(_FACT_BODY_KEYS) - {"schema_version", "fact_id"}), "fact")
    require(obj.get("schema_version", FACT_SCHEMA_VERSION) == FACT_SCHEMA_VERSION,
            "unsupported fact schema_version")
    project_id = _s_text(obj["project_id"], "fact.project_id")
    run_id = _s_text(obj["run_id"], "fact.run_id")
    task_id = _s_text(obj["task_id"], "fact.task_id")
    aid = obj.get("attempt_id")
    if aid is not None:
        aid = _s_text(aid, "fact.attempt_id")
    require(obj["subject_kind"] in ("ATTEMPT", "TASK"), "invalid fact.subject_kind")
    require((obj["subject_kind"] == "ATTEMPT") == (aid is not None),
            "fact.subject_kind and attempt_id disagree")
    attempt = _s_int(obj["attempt"], "fact.attempt", 0)
    if aid is not None:
        require(attempt >= 1, "attempt-bound fact requires attempt >= 1")
    subject_key = _s_text(obj["subject_key"], "fact.subject_key")
    if aid is not None:
        require(subject_key == "attempt:" + aid, "attempt fact subject_key mismatch")
    status = obj["status"]
    require(status in FACT_STATUSES, "invalid fact.status")
    settled = _s_bool(obj["settled"], "fact.settled")
    require(settled == (status in SETTLED_FACT_STATUSES), "fact.settled disagrees with status")
    policy_skip = _s_bool(obj["policy_skip"], "fact.policy_skip")
    require(policy_skip is False or status == "SKIPPED",
            "policy_skip cannot be claimed for non-SKIPPED status")

    v = obj["versions"]
    _strict(v, {
        "plan_digest", "plan_revision_id", "run_spec_digest", "graph_digest",
        "template_id", "template_revision", "template_digest", "protocol_digest",
        "capability", "method_ref", "preset_ref", "handler", "adapter_versions",
        "input_digest", "output_digest", "receipt_digest", "receipt_format", "receipt_source",
        "receipt_integrity",
    }, [], "versions")
    versions = {}
    for k in v:
        if k in ("method_ref", "preset_ref", "adapter_versions"):
            versions[k] = _f_dict_opt(v[k])
        elif k == "template_revision":
            tr = _f_int_opt(v[k])
            versions[k] = tr if (tr is None or tr >= 1) else None
        elif k == "receipt_integrity":
            ri = _f_text_opt(v[k])
            versions[k] = ri if ri in ("VERIFIED", "ABSENT", "UNVERIFIED", "MISMATCH") else "ABSENT"
        else:
            versions[k] = _f_text_opt(v[k])

    p = obj["parameters"]
    _strict(p, {"node", "plan", "effective", "inputs", "matrix", "seed"}, [], "parameters")
    parameters = {
        "node": _f_dict_opt(p.get("node")),
        "plan": _f_dict_opt(p.get("plan")),
        "effective": _f_dict_opt(p.get("effective")),
        "inputs": _f_dict_opt(p.get("inputs")),
        "matrix": _f_dict_opt(p.get("matrix")),
        "seed": _f_int_opt(p.get("seed")),
    }

    e = obj["environment"]
    _strict(e, {
        "status", "execution_mode", "resource_kind", "device_uuid", "native_training",
        "ref", "revision_digest", "snapshot_digest", "snapshot", "sampled_at",
    }, ["status"], "environment")
    require(e["status"] in ("OBSERVED", "PARTIAL", "UNKNOWN"), "invalid environment.status")
    env = {
        "status": e["status"],
        "execution_mode": _f_text_opt(e.get("execution_mode")),
        "resource_kind": _f_text_opt(e.get("resource_kind")),
        "device_uuid": _f_text_opt(e.get("device_uuid")),
        "native_training": e.get("native_training") if type(e.get("native_training")) is bool else None,
        "ref": _f_dict_opt(e.get("ref")),
        "revision_digest": _f_text_opt(e.get("revision_digest")),
        "snapshot_digest": _f_text_opt(e.get("snapshot_digest")),
        "snapshot": _f_dict_opt(e.get("snapshot")),
        "sampled_at": _f_num_opt(e.get("sampled_at")),
    }

    r = obj["resources"]
    _strict(r, {
        "job_id", "lease_id", "lease_generation", "worker_generation", "device_uuid",
        "started_at", "finished_at", "duration_seconds", "usage",
    }, [], "resources")
    lg, wg = _f_int_opt(r.get("lease_generation")), _f_int_opt(r.get("worker_generation"))
    dur = _f_num_opt(r.get("duration_seconds"))
    require(dur is None or dur >= 0, "resources.duration_seconds must be non-negative")
    resources = {
        "job_id": _f_text_opt(r.get("job_id")),
        "lease_id": _f_text_opt(r.get("lease_id")),
        "lease_generation": lg if (lg is None or lg >= 0) else None,
        "worker_generation": wg if (wg is None or wg >= 0) else None,
        "device_uuid": _f_text_opt(r.get("device_uuid")),
        "started_at": _f_num_opt(r.get("started_at")),
        "finished_at": _f_num_opt(r.get("finished_at")),
        "duration_seconds": dur,
        "usage": _f_dict_opt(r.get("usage")) or {},
    }
    m = _norm_quality_section(obj["metrics"])

    rec = obj["recovery"]
    _strict(rec, {
        "resume_ref", "resume_ref_source", "artifact_path", "checkpoint", "cursor",
        "input_digest", "output_digest", "receipt_digest", "lease_generation",
        "worker_generation", "first_event_sequence", "last_event_sequence",
    }, ["first_event_sequence", "last_event_sequence"], "recovery")
    fseq = _s_int(rec["first_event_sequence"], "recovery.first_event_sequence", 0)
    lseq = _s_int(rec["last_event_sequence"], "recovery.last_event_sequence", fseq)
    require(lseq >= fseq, "recovery.last_event_sequence must be >= first_event_sequence")
    recovery = {
        "resume_ref": _f_json_value(rec["resume_ref"], "recovery.resume_ref")
            if rec.get("resume_ref") is not None else None,
        "resume_ref_source": _f_text_opt(rec.get("resume_ref_source")),
        "artifact_path": _f_text_opt(rec.get("artifact_path")),
        "checkpoint": _f_json_value(rec["checkpoint"], "recovery.checkpoint")
            if rec.get("checkpoint") is not None else None,
        "cursor": _f_dict_opt(rec.get("cursor")),
        "input_digest": _f_text_opt(rec.get("input_digest")),
        "output_digest": _f_text_opt(rec.get("output_digest")),
        "receipt_digest": _f_text_opt(rec.get("receipt_digest")),
        "lease_generation": lg if (lg is None or lg >= 0) else None,
        "worker_generation": wg if (wg is None or wg >= 0) else None,
        "first_event_sequence": fseq,
        "last_event_sequence": lseq,
    }

    raw_src = obj["source_event_sequences"]
    require(isinstance(raw_src, list) and len(raw_src) > 0, "source_event_sequences must be a non-empty list")
    src_seqs = _f_int_list(raw_src, "source_event_sequences")
    require(raw_src == src_seqs, "source_event_sequences must be sorted unique integers")
    require(src_seqs[0] == fseq and src_seqs[-1] == lseq,
            "recovery first/last event sequence must equal min/max source_event_sequences")
    norm = {
        "schema_version": FACT_SCHEMA_VERSION,
        "project_id": project_id, "run_id": run_id, "task_id": task_id,
        "attempt": attempt, "attempt_id": aid, "subject_kind": obj["subject_kind"],
        "subject_key": subject_key, "status": status, "settled": settled,
        "policy_skip": policy_skip, "skip_reason": _f_text_opt(obj.get("skip_reason")),
        "reason": _f_text_opt(obj.get("reason")), "invalidated": _s_bool(obj["invalidated"], "fact.invalidated"),
        "failure": _norm_failure(obj.get("failure")),
        "versions": versions, "parameters": parameters, "environment": env,
        "resources": resources, "metrics": m, "recovery": recovery,
        "source_event_sequences": src_seqs,
        "unknown_fields": _f_str_list(obj["unknown_fields"], "unknown_fields"),
    }
    expected_id = digest(norm)
    fact_id = _s_sha(obj["fact_id"], "fact.fact_id")
    require(fact_id == expected_id, "fact_id is not content address of factual body")
    norm["fact_id"] = fact_id
    return {k: norm[k] for k in _FACT_BODY_KEYS}


@dataclass(frozen=True, slots=True, init=False)
class Fact:
    """Content-addressed immutable Fact version (`attemptEvent→Fact`).

    `fact_id` is sha256 of the normalized factual core and `fact_digest` is
    `digest(full canonical body)` (never excludes instance IDs). Body includes
    `source_event_sequences` (this logical slice's canonical event sequences) and
    `recovery.first/last_event_sequence` equal to `min/max(source_event_sequences)`.
    """

    _body_json: str

    def __init__(self, record):
        if isinstance(record, Fact):
            body_json = record._body_json
        else:
            require(isinstance(record, dict), "fact must be a dict or Fact")
            try:
                obj = loads(canonical(record).decode("utf-8"))
            except Exception as exc:
                require(False, f"fact must be finite JSON data: {exc}")
            claimed = obj.pop("fact_digest", None)
            for meta_key in ("version_index", "supersedes_fact_id", "created_at"):
                obj.pop(meta_key, None)
            for flag in ("runnable", "training_authorized", "adoption_authorized"):
                if flag in obj:
                    require(obj.pop(flag) is False, f"{flag} must be False on facts")
            body = _normalize_fact_body(obj)
            if claimed is not None:
                _s_sha(claimed, "fact_digest")
                require(claimed == digest(body), "fact fact_digest mismatch")
            body_json = canonical(body).decode("utf-8")
        object.__setattr__(self, "_body_json", body_json)

    @property
    def body(self):
        return loads(self._body_json)

    @property
    def data(self):
        return loads(self._body_json)

    @property
    def source_event_sequences(self):
        return list(self.data["source_event_sequences"])

    @property
    def fact_id(self):
        return self.data["fact_id"]

    @property
    def fact_digest(self):
        return digest(loads(self._body_json))

    @property
    def identity(self):
        return self.fact_digest

    @property
    def project_id(self):
        return self.data["project_id"]

    @property
    def run_id(self):
        return self.data["run_id"]

    @property
    def task_id(self):
        return self.data["task_id"]

    @property
    def attempt(self):
        return self.data["attempt"]

    @property
    def attempt_id(self):
        return self.data["attempt_id"]

    @property
    def subject_kind(self):
        return self.data["subject_kind"]

    @property
    def status(self):
        return self.data["status"]

    @property
    def settled(self):
        return self.data["settled"]

    @property
    def policy_skip(self):
        return self.data["policy_skip"]

    @property
    def versions(self):
        return self.data["versions"]

    @property
    def parameters(self):
        return self.data["parameters"]

    @property
    def environment(self):
        return self.data["environment"]

    @property
    def resources(self):
        return self.data["resources"]

    @property
    def metrics(self):
        return self.data["metrics"]

    @property
    def recovery(self):
        return self.data["recovery"]

    @property
    def unknown_fields(self):
        return self.data["unknown_fields"]

    @property
    def negative_result(self):
        return self.data["metrics"]["negative_result"]

    def to_dict(self):
        return {
            **self.data, "fact_digest": self.fact_digest,
            "runnable": False, "training_authorized": False, "adoption_authorized": False,
        }


def validate_fact(record):
    return record if isinstance(record, Fact) else Fact(record)


def _quality_signals(receipt, outputs, values):
    """Conservative quality/negative outcome extraction; absent -> None (UNKNOWN)."""
    scopes = []
    for s in (values, outputs, receipt):
        if isinstance(s, dict):
            scopes.append(s)
            for sub in ("quality", "evaluation"):
                if isinstance(s.get(sub), dict):
                    scopes.append(s[sub])
    reasons = []
    quality_outcome = None
    for s in scopes:
        if quality_outcome is None:
            for k in ("quality_outcome", "outcome"):
                v = _f_text_opt(s.get(k))
                if v is not None:
                    quality_outcome = v
                    break

    def first_present(keys):
        for s in scopes:
            for k in keys:
                if k in s and s[k] is not None:
                    return s[k]
        return None

    if quality_outcome is not None and quality_outcome.upper() in _NEGATIVE_OUTCOME_LABELS:
        reasons.append("OUTCOME:" + quality_outcome.upper())
    if first_present(("negative_result", "negative")) is True:
        reasons.append("EXPLICIT_NEGATIVE_FLAG")
    if first_present(("regressed", "regression")) is True:
        reasons.append("EXPLICIT_REGRESSION_FLAG")
    if first_present(("improved",)) is False:
        reasons.append("IMPROVED_FALSE")
    if first_present(("quality_gate_passed", "gate_passed")) is False:
        reasons.append("QUALITY_GATE_FAILED")
    decision = _f_text_opt(first_present(("decision",)))
    if decision and decision.upper() in _NEGATIVE_DECISIONS:
        reasons.append("DECISION:" + decision.upper())
    adoption = _f_text_opt(first_present(("adoption", "adoption_status")))
    if adoption and adoption.upper() in _NEGATIVE_ADOPTIONS:
        reasons.append("ADOPTION:" + adoption.upper())
    reasons = sorted(set(reasons))
    negative = None
    if reasons:
        negative = True
    else:
        improved = first_present(("improved",))
        if improved is True:
            negative = False
        elif quality_outcome is not None and quality_outcome.upper() in _POSITIVE_OUTCOME_LABELS:
            negative = False
    return quality_outcome, negative, reasons


def _is_gate_condition_event(ev_kind, evd):
    return ev_kind == "TASK_FAILED" and (
        evd.get("origin") == "condition" or evd.get("condition_error") is True or
        evd.get("code") == "CONDITION_EVALUATION_ERROR")


def _is_receipt_invalidation_event(ev_kind, evd):
    return ev_kind == "TASK_RECEIPT_INVALID" or (
        ev_kind == "TASK_FAILED" and (evd.get("origin") == "receipt_verification" or
                                     evd.get("code") == "RECEIPT_VERIFICATION_FAILED"))


def evidence_status_for_attempt_event(kind, detail, attempt_id, attempt_no):
    """Disposition evidenced by an event row itself (pure, never reads task_attempts).

    Returns SUCCEEDED/FAILED/CANCELLED/INTERRUPTED only when the event explicitly
    evidences that attempt's settlement; TASK_ATTEMPT_STARTED returns None.
    """
    d = detail if isinstance(detail, dict) else {}
    if kind == "TASK_COMMITTED" and d.get("attempt_id") == attempt_id:
        return "SUCCEEDED"
    if kind == "TASK_FAILED" and not _is_gate_condition_event(kind, d) and not _is_receipt_invalidation_event(kind, d):
        if d.get("attempt_id") == attempt_id:
            return "FAILED"
        if not isinstance(d.get("attempt_id"), str) and type(d.get("attempt")) is int and d["attempt"] == attempt_no:
            return "FAILED"
    if kind in ("TASK_CANCELLED", "TASK_INTERRUPTED", "TASK_PAUSED") and d.get("attempt_id") == attempt_id:
        as_ = d.get("attempt_status")
        if as_ in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return as_
        return "CANCELLED" if kind == "TASK_CANCELLED" else "INTERRUPTED"
    return None


def event_belongs_to_attempt_subject(kind, detail, attempt_id, attempt_no):
    """Pure predicate whether an event row belongs to attempt:<attempt_id> subject."""
    d = detail if isinstance(detail, dict) else {}
    if kind in NON_ATTEMPT_TASK_KINDS or kind in ("TASK_PAUSED",):
        if kind == "TASK_PAUSED" and isinstance(d.get("attempt_id"), str) and d["attempt_id"] == attempt_id:
            return True
        return False
    ev_aid = d.get("attempt_id") if isinstance(d.get("attempt_id"), str) and d["attempt_id"] else None
    if ev_aid is not None:
        return ev_aid == attempt_id
    if kind == "TASK_RECEIPT_INVALID":
        return type(d.get("previous_attempt")) is int and d["previous_attempt"] == attempt_no
    if kind == "TASK_FAILED" and not _is_gate_condition_event(kind, d):
        return type(d.get("attempt")) is int and d["attempt"] == attempt_no
    return False


def compute_attempt_logical_slices(task_attempt, events_for_attempt, task_id, attempt_id, attempt_no):
    """Pure deterministic logical Fact slices for one attempt from canonical events.

    Duplicate deliveries are canonicalized by (kind, canonical detail) keeping the
    minimum sequence in each attempt subject. Slices never depend on outbox PENDING
    state or projection time:
      - Requires `task_attempt` non-RUNNING AND a settlement evidence event in canonical
        events whose evidenced disposition equals `task_attempt.status` (no fallback to
        task_attempt.status without event evidence).
      - Slice 1 source sequences = canonical event sequences <= b1; later invalidation
        slices cover canonical sequences in (prev_b, b_k] (strictly increasing slices).
    Returns list of {boundary_seq, source_event_sequences, state_event_sequences}.
    """
    att = task_attempt if isinstance(task_attempt, dict) else None
    if att is None or att.get("status") == "RUNNING" or att.get("status") not in SETTLED_FACT_STATUSES:
        return []
    raw = []
    for ev in events_for_attempt or ():
        if not isinstance(ev, dict):
            continue
        evk = ev.get("kind")
        if evk not in ATTEMPT_FACT_EVENT_KINDS:
            continue
        evd = ev.get("detail") if isinstance(ev.get("detail"), dict) else ev
        if not event_belongs_to_attempt_subject(evk, evd, attempt_id, attempt_no):
            continue
        s = ev.get("sequence")
        s = s if type(s) is int and s >= 0 else 0
        raw.append((s, evk, _f_json_value(evd, "event.detail")))
    raw.sort(key=lambda x: (x[0], x[1]))
    canon = []
    seen_c = set()
    for item in raw:
        ck = (item[1], canonical(item[2]).decode("utf-8"))
        if ck in seen_c:
            continue
        seen_c.add(ck)
        canon.append(item)
    att_status = att["status"]
    b1 = None
    for s, k, d in canon:
        if evidence_status_for_attempt_event(k, d, attempt_id, attempt_no) == att_status:
            b1 = s
            break
    if b1 is None:
        # No settlement evidence event in events -> no Fact slice may be fabricated.
        return []
    inv_fail_seqs = {s for s, k, d in canon
                     if k == "TASK_FAILED" and _is_receipt_invalidation_event(k, d)}
    bounds = [b1]
    for s, k, d in canon:
        if s <= b1:
            continue
        if k == "TASK_FAILED" and _is_receipt_invalidation_event(k, d):
            if s not in bounds:
                bounds.append(s)
        elif k == "TASK_RECEIPT_INVALID" and (s + 1) not in inv_fail_seqs:
            if s not in bounds:
                bounds.append(s)
    bounds = sorted(set(bounds))
    slices = []
    prev_b = None
    for b_k in bounds:
        if prev_b is None:
            src = [s for s, _, _ in canon if s <= b_k]
        else:
            src = [s for s, _, _ in canon if prev_b < s <= b_k]
        require(bool(src), "logical attempt slice must have non-empty source sequences")
        prefix = [s for s, _, _ in canon if s <= b_k]
        slices.append({"boundary_seq": b_k, "source_event_sequences": src,
                       "state_event_sequences": prefix})
        prev_b = b_k
    return slices


def compute_task_observation_logical_slice(events_for_group, task_id):
    """Canonical one-slice projection for a non-attempt task observation group."""
    raw = []
    for ev in events_for_group or ():
        if not isinstance(ev, dict):
            continue
        evk = ev.get("kind")
        if evk not in ATTEMPT_FACT_EVENT_KINDS:
            continue
        evd = ev.get("detail") if isinstance(ev.get("detail"), dict) else ev
        if isinstance(evd.get("attempt_id"), str) and evd["attempt_id"]:
            continue
        if evk in ("TASK_ATTEMPT_STARTED", "TASK_COMMITTED", "TASK_PAUSED"):
            continue
        s = ev.get("sequence")
        s = s if type(s) is int and s >= 0 else 0
        raw.append((s, evk, _f_json_value(evd, "event.detail")))
    raw.sort(key=lambda x: (x[0], x[1]))
    canon = []
    seen_c = set()
    for item in raw:
        ck = (item[1], canonical(item[2]).decode("utf-8"))
        if ck in seen_c:
            continue
        seen_c.add(ck)
        canon.append(item)
    if not canon:
        return None
    src = [s for s, _, _ in canon]
    return {"boundary_seq": src[-1], "source_event_sequences": src,
            "state_event_sequences": src}


def fact_from_attempt_event(event, *, task_attempt=None, node=None, graph=None, dag_run=None,
                            plan_spec=None, project_id=None, run_id=None, attempt_id=None,
                            attempt=None, lease=None, environment_ref=None,
                            environment_revision=None, environment_snapshot=None,
                            task_row=None, events=None, max_sequence=None, subject_key=None,
                            run=None, plan_parameters=None, plan_effective_config=None,
                            slice_event_sequences=None):
    """Pure `attemptEvent→Fact` mapping (`attempt_event_to_fact` alias).

    Content-addressed Fact version: `fact_id`/`fact_digest` cover only factual content
    (canonical deduplicated events, never duplicate sequence counts). For an ATTEMPT
    subject only events bound to that exact `attempt_id` (or explicit receipt
    invalidation for that attempt number) are admitted; `aid`-less gate failures or
    other attempts can never contaminate it. Foreign-project leases/refs are rejected
    and recorded in `unknown_fields`. Missing persisted fields stay None + unknown.
    """
    require(isinstance(event, dict), "attempt event must be an object")
    kind = event.get("kind")
    require(isinstance(kind, str) and kind in ATTEMPT_FACT_EVENT_KINDS,
            "unsupported attempt event kind for Fact")
    raw_detail = event.get("detail") if isinstance(event.get("detail"), dict) else {
        k: v for k, v in event.items() if k not in ("sequence", "kind")
    }

    att = dict(task_attempt) if isinstance(task_attempt, dict) else None
    att_id = _f_text_opt(attempt_id) or _f_text_opt(raw_detail.get("attempt_id"))
    task_id = _f_text_opt(raw_detail.get("task_id")) or _f_text_opt(raw_detail.get("stage_id"))
    if task_id is None and att is not None:
        task_id = _f_text_opt(att.get("task_id"))
    task_id = _s_text(task_id, "task_id")
    if att is not None and _f_text_opt(att.get("task_id")) is not None:
        require(att["task_id"] == task_id, "task_attempt task_id differs from event task_id")

    receipt_invalidation = _is_receipt_invalidation_event(kind, raw_detail)
    if kind in ("TASK_ATTEMPT_STARTED", "TASK_COMMITTED", "TASK_PAUSED") or receipt_invalidation:
        if att_id is None and att is not None:
            att_id = _f_text_opt(att.get("attempt_id"))

    ano = _f_int_opt(attempt)
    if ano is None:
        ano = _f_int_opt(raw_detail.get("attempt"))
    if kind == "TASK_RECEIPT_INVALID" and ano is None and type(raw_detail.get("previous_attempt")) is int:
        ano = raw_detail["previous_attempt"]
    if ano is None and att is not None:
        ano = _f_int_opt(att.get("attempt"))
    if ano is None:
        ano = 0

    if subject_key is not None:
        computed_skey = _s_text(subject_key, "subject_key")
        if computed_skey.startswith("attempt:"):
            sub_aid = computed_skey.split(":", 1)[1]
            require(bool(sub_aid) and (att_id is None or att_id == sub_aid),
                    "explicit subject_key conflicts with attempt_id")
            aid = sub_aid
            subject_kind = "ATTEMPT"
            if att is not None and type(att.get("attempt")) is int:
                ano = att["attempt"]
            elif type(attempt) is int and attempt >= 1:
                ano = attempt
            else:
                ano = max(1, ano)
        else:
            aid = None
            subject_kind = "TASK"
    else:
        computed_skey, subject_kind, aid, ano, _cat = attempt_event_subject_key(
            task_id, kind=kind, attempt_id=att_id, attempt=ano,
            anchor_sequence=(event.get("sequence") if type(event.get("sequence")) is int else None))

    # Filter and canonically dedupe contributing events by observation content.
    raw_events = list(events) if isinstance(events, (list, tuple)) and events else [event]
    norm_events = []
    seen_content = set()
    for ev in raw_events:
        require(isinstance(ev, dict) and isinstance(ev.get("kind"), str),
                "contributing event must be an event dict")
        evk = ev["kind"]
        require(evk in ATTEMPT_FACT_EVENT_KINDS, "contributing event is not an attempt event")
        evd = ev.get("detail") if isinstance(ev.get("detail"), dict) else {
            k: v for k, v in ev.items() if k not in ("sequence", "kind")
        }
        ev_seq = ev.get("sequence")
        ev_seq = ev_seq if type(ev_seq) is int and ev_seq >= 0 else 0
        if max_sequence is not None and ev_seq > max_sequence:
            continue
        ev_tid = _f_text_opt(evd.get("task_id")) or _f_text_opt(evd.get("stage_id"))
        if ev_tid != task_id:
            continue
        ev_aid = _f_text_opt(evd.get("attempt_id"))
        if subject_kind == "ATTEMPT":
            if evk in NON_ATTEMPT_TASK_KINDS:
                continue
            admitted = False
            if ev_aid is not None:
                admitted = (ev_aid == aid)
            elif evk == "TASK_RECEIPT_INVALID":
                admitted = (type(evd.get("previous_attempt")) is int and
                            evd["previous_attempt"] == ano)
            elif _is_receipt_invalidation_event(evk, evd):
                admitted = (type(evd.get("attempt")) is int and evd["attempt"] == ano)
            elif evk == "TASK_FAILED" and not _is_gate_condition_event(evk, evd):
                admitted = (type(evd.get("attempt")) is int and evd["attempt"] == ano)
            if not admitted:
                continue
        else:
            if evk in ("TASK_ATTEMPT_STARTED", "TASK_COMMITTED", "TASK_PAUSED") or ev_aid is not None:
                continue
        content_key = (evk, canonical(evd).decode("utf-8"))
        if content_key in seen_content:
            continue
        seen_content.add(content_key)
        norm_events.append((ev_seq, evk, _f_json_value(evd, "event.detail")))
    norm_events.sort(key=lambda x: (x[0], x[1]))
    require(bool(norm_events), "at least one event for this subject is required for a Fact")

    if project_id is None:
        project_id = (dag_run.get("project_id") if isinstance(dag_run, dict) else None) or \
            (raw_detail.get("project_id"))
    if run_id is None:
        run_id = (att.get("run_id") if att is not None else None) or \
            (dag_run.get("run_id") if isinstance(dag_run, dict) else None) or raw_detail.get("run_id")
    project_id = _s_text(project_id, "project_id")
    run_id = _s_text(run_id, "run_id")
    if isinstance(dag_run, dict):
        if dag_run.get("project_id") is not None:
            require(dag_run["project_id"] == project_id, "dag_run project differs from fact project")
        if dag_run.get("run_id") is not None:
            require(dag_run["run_id"] == run_id, "dag_run run_id differs from fact run_id")
    if att is not None:
        if att.get("run_id") is not None:
            require(att["run_id"] == run_id, "task_attempt run_id differs from fact run_id")
        if aid is not None and att.get("attempt_id") is not None:
            require(att["attempt_id"] == aid, "task_attempt attempt_id differs from subject attempt_id")

    unknown = set()

    receipt = None
    receipt_integrity = "ABSENT"
    receipt_digest = None
    if att is not None:
        receipt_digest = _f_text_opt(att.get("receipt_digest"))
        rj = att.get("receipt_json")
        if isinstance(rj, (dict, str)):
            try:
                parsed = loads(rj) if isinstance(rj, str) else _f_json_value(rj, "receipt_json")
                require(isinstance(parsed, dict), "receipt_json must be object")
                rd = digest(parsed)
                if receipt_digest is None:
                    receipt_integrity = "UNVERIFIED"
                elif rd != receipt_digest:
                    receipt_integrity = "MISMATCH"
                elif parsed.get("run_id") not in (None, run_id) or \
                        parsed.get("task_id", parsed.get("stage_id", task_id)) != task_id or \
                        (type(parsed.get("attempt")) is int and parsed["attempt"] != att.get("attempt")):
                    receipt_integrity = "MISMATCH"
                else:
                    receipt = parsed
                    receipt_integrity = "VERIFIED"
            except Exception:
                receipt_integrity = "MISMATCH"
        if receipt is None and att.get("status") == "SUCCEEDED":
            unknown.update({"receipt", "metrics.values"})
    else:
        for _, _, evd in norm_events:
            if isinstance(evd.get("receipt_digest"), str):
                receipt_digest = evd["receipt_digest"]
        # Never read mutable task_row (current dag_tasks output/receipt) for historical
        # or deferred task observations: only slice events above may supply digests.

    outputs = _f_dict_opt(receipt.get("outputs")) if isinstance(receipt, dict) else None

    att_status = att.get("status") if att is not None and isinstance(att.get("status"), str) else None
    ev_default_status = {
        "TASK_ATTEMPT_STARTED": "RUNNING", "TASK_COMMITTED": "SUCCEEDED",
        "TASK_FAILED": "FAILED", "TASK_SKIPPED": "SKIPPED", "TASK_CANCELLED": "CANCELLED",
        "TASK_INTERRUPTED": "INTERRUPTED", "TASK_BLOCKED": "BLOCKED",
        "TASK_RECEIPT_INVALID": "FAILED", "TASK_PAUSED": "INTERRUPTED",
    }[kind]
    invalidated = False
    last_failed_detail = None
    last_evidence_status = None
    for _, evk, evd in norm_events:
        if _is_receipt_invalidation_event(evk, evd):
            invalidated = True
        elif evk == "TASK_FAILED" and not _is_gate_condition_event(evk, evd):
            if subject_kind == "ATTEMPT":
                last_failed_detail = evd
        if subject_kind == "ATTEMPT":
            ev_st = evidence_status_for_attempt_event(evk, evd, aid, ano)
            if ev_st is not None and not _is_receipt_invalidation_event(evk, evd):
                last_evidence_status = ev_st
    if subject_kind == "ATTEMPT":
        # Status must be supported by an evidence event inside this slice; START-only
        # slices are RUNNING/unsettled and never copy later task_attempts terminal status.
        status = last_evidence_status or "RUNNING"
    else:
        status = ev_default_status
    if invalidated:
        status = "FAILED"
    settled = status in SETTLED_FACT_STATUSES

    canon_detail = norm_events[0][2]
    failure = None
    reason = None
    if status == "FAILED":
        f_att_type = _f_text_opt(att.get("error_type")) if att else None
        f_att_detail = _f_text_opt(att.get("error_detail")) if att else None
        src_d = last_failed_detail or canon_detail
        code = src_d.get("code") or src_d.get("error_type") or f_att_type or (
            "RECEIPT_VERIFICATION_FAILED" if invalidated else None) or "FAILED"
        failure = {
            "code": str(code)[:120],
            "type": _f_text_opt(src_d.get("error_type")) or f_att_type,
            "detail": (_f_text_opt(src_d.get("reason")) or _f_text_opt(src_d.get("detail")) or
                       f_att_detail),
            "origin": _f_text_opt(src_d.get("origin")) or (
                "receipt_verification" if invalidated else
                ("condition" if _is_gate_condition_event("TASK_FAILED", src_d) else "task")),
        }
        reason = failure["detail"]
        if failure["type"] is None and failure["detail"] is None:
            unknown.add("failure.detail")
        if not src_d.get("code") and not src_d.get("error_type") and f_att_type is None and not invalidated:
            unknown.add("failure.code")
    elif status in ("SKIPPED", "BLOCKED", "CANCELLED", "INTERRUPTED"):
        reason = (_f_text_opt(canon_detail.get("reason")) or
                  (_f_text_opt(att.get("error_detail")) if subject_kind == "ATTEMPT" and att else None))

    skip_reason = reason if status == "SKIPPED" else None
    policy_skip = False
    if status == "SKIPPED":
        if isinstance(receipt, dict) and _f_is_policy_skip(receipt):
            policy_skip = True
        elif canon_detail.get("policy_skip") is True and skip_reason is not None:
            policy_skip = True

    graph_d = graph if isinstance(graph, dict) else (
        dag_run.get("graph") if isinstance(dag_run, dict) and isinstance(dag_run.get("graph"), dict) else None)
    options_d = dag_run.get("options") if isinstance(dag_run, dict) and isinstance(dag_run.get("options"), dict) else {}
    if node is None:
        node = _f_find_node(graph_d, task_id)
    node_d = node if isinstance(node, dict) else {}

    method_ref = node_d.get("method_ref") if isinstance(node_d.get("method_ref"), dict) else (
        node_d.get("method") if isinstance(node_d.get("method"), dict) else None)
    preset_ref = node_d.get("preset_ref") if isinstance(node_d.get("preset_ref"), dict) else (
        node_d.get("preset") if isinstance(node_d.get("preset"), dict) else None)
    protocol_digest = _f_text_opt(node_d.get("protocol_digest")) or _f_text_opt(
        graph_d.get("protocol_digest") if isinstance(graph_d, dict) else None)
    adapter_versions = _f_parse_map_field(plan_spec, "adapter_versions_json")
    if node is None:
        unknown.add("parameters.node")

    input_digest = _f_text_opt(att.get("input_digest")) if att else None
    if input_digest is None:
        input_digest = _f_text_opt(canon_detail.get("input_digest"))
    output_digest = (_f_text_opt(att.get("output_digest")) if att else None) or \
        (_f_text_opt(receipt.get("output_digest")) if receipt else None)
    versions = {
        "plan_digest": _f_text_opt(dag_run.get("plan_digest")) if isinstance(dag_run, dict) else None,
        "plan_revision_id": _f_text_opt(dag_run.get("plan_id")) if isinstance(dag_run, dict) else None,
        "run_spec_digest": _f_text_opt(run.get("plan_id")) if isinstance(run, dict) else None,
        "graph_digest": (_f_text_opt(dag_run.get("graph_digest")) if isinstance(dag_run, dict) else None) or
            (_f_text_opt(graph_d.get("graph_digest")) if isinstance(graph_d, dict) else None),
        "template_id": _f_text_opt(graph_d.get("template_id")) if isinstance(graph_d, dict) else None,
        "template_revision": _f_graph_template_revision(graph_d),
        "template_digest": _f_text_opt(graph_d.get("template_digest")) if isinstance(graph_d, dict) else None,
        "protocol_digest": protocol_digest,
        "capability": _f_text_opt(node_d.get("capability")) or
            (_f_text_opt(receipt.get("capability")) if receipt else None),
        "method_ref": _f_dict_opt(method_ref),
        "preset_ref": _f_dict_opt(preset_ref),
        "handler": _f_text_opt(receipt.get("handler")) if receipt else None,
        "adapter_versions": adapter_versions,
        "input_digest": input_digest,
        "output_digest": output_digest,
        "receipt_digest": receipt_digest,
        "receipt_format": _f_text_opt(receipt.get("format")) if receipt else None,
        "receipt_source": _f_text_opt(receipt.get("source")) if receipt else (
            "skip_receipt" if receipt_integrity == "VERIFIED" and status == "SKIPPED" else None),
        "receipt_integrity": receipt_integrity if receipt_integrity in (
            "VERIFIED", "ABSENT", "UNVERIFIED", "MISMATCH") else "ABSENT",
    }
    for k in ("plan_digest", "plan_revision_id", "graph_digest", "template_revision", "template_digest"):
        if versions[k] is None:
            unknown.add("versions." + k)

    node_params = _f_dict_opt(node_d.get("parameters"))
    plan_params = plan_parameters if isinstance(plan_parameters, dict) else _f_parse_map_field(
        plan_spec, "parameters_json")
    eff_params = _f_dict_opt(receipt.get("parameters")) if receipt else None
    if eff_params is None and receipt and isinstance(receipt.get("effective_config"), dict):
        eff_params = _f_dict_opt(receipt["effective_config"].get("parameters"))
    if eff_params is None and subject_kind == "ATTEMPT" and node_params is not None and (
            receipt is not None or att is not None):
        # 06A engine passes TaskContext(parameters=dict(node["parameters"])) to the
        # attempt handler; bound node parameters ARE the executed attempt parameters.
        eff_params = _f_dict_opt(node_params)
    if eff_params is None and isinstance(plan_effective_config, dict) and isinstance(
            plan_effective_config.get("parameters"), dict):
        eff_params = _f_dict_opt(plan_effective_config["parameters"])
    seed = None
    for scope in (eff_params, node_params, plan_params):
        if isinstance(scope, dict) and type(scope.get("seed")) is int:
            seed = scope["seed"]
            break
    if eff_params is None:
        unknown.add("parameters.effective")
    parameters = {
        "node": node_params,
        "plan": _f_dict_opt(plan_params) if isinstance(plan_params, dict) else None,
        "effective": eff_params,
        "inputs": _f_dict_opt(node_d.get("inputs")) or _f_dict_opt(node_d.get("bound_inputs")),
        "matrix": _f_dict_opt(node_d.get("matrix")),
        "seed": seed,
    }

    resource_kind = (_f_text_opt(att.get("resource_kind")) if att else None) or \
        _f_text_opt(canon_detail.get("resource_kind"))
    lease_ok = None
    if isinstance(lease, dict):
        lease_pid = lease.get("project_id")
        lease_lid = _f_text_opt(lease.get("lease_id"))
        att_lid = _f_text_opt(att.get("lease_id")) if att else None
        if lease_pid in (None, project_id) and (lease_lid is None or att_lid is None or lease_lid == att_lid):
            lease_ok = lease
        else:
            unknown.add("environment.lease")
    device_uuid = _f_text_opt(lease_ok.get("device_uuid")) if lease_ok is not None else None

    env_ref = environment_ref if isinstance(environment_ref, dict) else _f_graph_env_ref(
        graph_d, options_d, project_id)
    if env_ref is not None and env_ref.get("project_id") not in (None, project_id):
        env_ref = None
        unknown.add("environment.ref")
    if env_ref is None:
        unknown.add("environment.ref")

    env_snap = _f_snap_from_arg(environment_snapshot)
    snapshot_digest = _f_text_opt(environment_snapshot.get("digest")) if isinstance(environment_snapshot, dict) else None
    if snapshot_digest is None and env_ref:
        snapshot_digest = _f_text_opt(env_ref.get("snapshot_digest"))
    revision_digest = _f_text_opt(environment_revision.get("digest")) if isinstance(environment_revision, dict) else None
    if revision_digest is None and env_ref:
        revision_digest = _f_text_opt(env_ref.get("digest"))
    sampled_at = _f_num_opt(environment_snapshot.get("sampled_at")) if isinstance(environment_snapshot, dict) else None
    native_training = None
    if receipt and type(receipt.get("native_training")) is bool:
        native_training = receipt["native_training"]
    elif type(options_d.get("native_training")) is bool:
        native_training = options_d["native_training"]
    execution_mode = _f_text_opt(dag_run.get("execution_mode")) if isinstance(dag_run, dict) else None
    env_status = "OBSERVED" if env_snap is not None else (
        "PARTIAL" if (device_uuid is not None or env_ref is not None or execution_mode is not None) else "UNKNOWN")
    if env_snap is None:
        unknown.add("environment.snapshot")
    if device_uuid is None and resource_kind in (None, "cpu", "gpu"):
        unknown.add("environment.device_uuid")
    environment = {
        "status": env_status, "execution_mode": execution_mode, "resource_kind": resource_kind,
        "device_uuid": device_uuid, "native_training": native_training,
        "ref": _f_dict_opt(env_ref), "revision_digest": revision_digest,
        "snapshot_digest": snapshot_digest, "snapshot": env_snap, "sampled_at": sampled_at,
    }

    lease_gen = _f_int_opt(att.get("lease_generation")) if att else None
    if lease_gen is None:
        lease_gen = _f_int_opt(canon_detail.get("lease_generation"))
    worker_gen = _f_int_opt(att.get("worker_generation")) if att else None
    if worker_gen is None:
        worker_gen = _f_int_opt(canon_detail.get("generation"))
    started_at = _num_opt_first(att.get("started_at") if att else None, canon_detail.get("started_at"))
    finished_at = _num_opt_first(att.get("finished_at") if att else None, canon_detail.get("finished_at"))
    duration = (float(finished_at - started_at)
                if started_at is not None and finished_at is not None and finished_at >= started_at else None)
    if att is not None and settled and duration is None:
        unknown.add("resources.duration_seconds")
    usage = {}
    for src in (receipt.get("resource_usage") if receipt else None,
                receipt.get("resources") if receipt else None):
        if isinstance(src, dict):
            for k, v in _f_json_value(src, "resource_usage").items():
                usage[k] = v
    metrics_direct = _f_dict_opt(receipt.get("metrics")) if receipt else None
    output_metrics = _f_dict_opt(outputs.get("metrics")) if outputs else None
    values = {}
    if metrics_direct:
        values.update(metrics_direct)
    if output_metrics:
        values.update(output_metrics)
    for src in (values, outputs, receipt):
        if isinstance(src, dict):
            for k in _RESOURCE_USAGE_KEYS:
                if _f_num_opt(src.get(k)) is not None:
                    usage[k] = src[k]
    resources = {
        "job_id": (_f_text_opt(att.get("job_id")) if att else None) or _f_text_opt(canon_detail.get("job_id")),
        "lease_id": _f_text_opt(att.get("lease_id")) if att else None,
        "lease_generation": lease_gen, "worker_generation": worker_gen,
        "device_uuid": device_uuid, "started_at": started_at, "finished_at": finished_at,
        "duration_seconds": duration, "usage": usage,
    }

    evaluation = (_f_dict_opt(outputs.get("evaluation")) if outputs else None) or \
        (_f_dict_opt(receipt.get("evaluation")) if receipt else None)
    quality_outcome, negative_result, negative_reasons = _quality_signals(receipt, outputs, values)
    if status == "SKIPPED" and not values and quality_outcome is None:
        m_status, q_status = "NOT_APPLICABLE", "NOT_APPLICABLE"
        negative_result = None
    else:
        m_status = "OBSERVED" if (values or evaluation is not None or quality_outcome is not None) else "UNKNOWN"
        q_status = ("NEGATIVE" if negative_result is True else
                    ("POSITIVE" if negative_result is False else "UNKNOWN"))
    if m_status == "UNKNOWN" and status == "SUCCEEDED":
        unknown.add("metrics.values")
    metrics_sec = {
        "status": m_status, "values": values, "evaluation": evaluation, "outputs": outputs,
        "quality_outcome": quality_outcome, "quality_status": q_status,
        "negative_result": negative_result, "negative_reasons": negative_reasons,
    }

    resume_ref = None
    resume_src = None
    if att and att.get("resume_ref") is not None:
        resume_ref, resume_src = _f_decode_resume(att["resume_ref"]), "task_attempts"
    elif receipt and receipt.get("resume_ref") is not None:
        resume_ref, resume_src = _f_decode_resume(receipt["resume_ref"]), "receipt"
    checkpoint = None
    for cand in ((receipt or {}).get("checkpoint"), (outputs or {}).get("checkpoint"),
                 resume_ref.get("checkpoint") if isinstance(resume_ref, dict) else None):
        if cand is not None:
            checkpoint = _f_json_value(cand, "checkpoint")
            break
    cur_in_resume = resume_ref.get("cursor") if isinstance(resume_ref, dict) else None
    if not isinstance(cur_in_resume, dict):
        cur_in_resume = None
    if resume_ref is None:
        unknown.add("recovery.resume_ref")
    if cur_in_resume is None:
        unknown.add("recovery.cursor")
    artifact_path = (_f_text_opt(att.get("artifact_path")) if att else None) or (
        _f_text_opt(receipt.get("artifact", {}).get("path"))
        if receipt and isinstance(receipt.get("artifact"), dict) else None)
    seqs = [s for s, _, _ in norm_events]
    canon_seq_set = set(seqs)
    if slice_event_sequences is not None:
        src_list = _f_int_list(slice_event_sequences, "slice_event_sequences")
        require(src_list and isinstance(slice_event_sequences, list) and
                list(slice_event_sequences) == src_list, "slice_event_sequences must be sorted unique list")
        require(all(s in canon_seq_set for s in src_list),
                "slice_event_sequences must be canonical sequences of slice events")
    else:
        src_list = sorted(set(seqs))
    span_f, span_l = src_list[0], src_list[-1]
    recovery = {
        "resume_ref": resume_ref, "resume_ref_source": resume_src,
        "artifact_path": artifact_path, "checkpoint": checkpoint,
        "cursor": _f_dict_opt(cur_in_resume),
        "input_digest": input_digest, "output_digest": output_digest,
        "receipt_digest": receipt_digest, "lease_generation": lease_gen,
        "worker_generation": worker_gen,
        "first_event_sequence": span_f, "last_event_sequence": span_l,
    }

    core = {
        "schema_version": FACT_SCHEMA_VERSION,
        "project_id": project_id, "run_id": run_id, "task_id": task_id,
        "attempt": ano, "attempt_id": aid, "subject_kind": subject_kind,
        "subject_key": computed_skey, "status": status, "settled": settled,
        "policy_skip": policy_skip, "skip_reason": skip_reason, "reason": reason,
        "invalidated": invalidated, "failure": failure,
        "versions": versions, "parameters": parameters, "environment": environment,
        "resources": resources, "metrics": metrics_sec, "recovery": recovery,
        "source_event_sequences": src_list, "unknown_fields": sorted(unknown),
    }
    core["fact_id"] = digest(core)
    body = {k: core[k] for k in _FACT_BODY_KEYS}
    return Fact(body)


attempt_event_to_fact = fact_from_attempt_event


# ---------------------------------------------------------------------------
# runTerminal -> Experience (run-level immutable factual ledger record)
# ---------------------------------------------------------------------------

_RUN_TASK_ATTEMPT_SUMMARY_KEYS = (
    "fact_id", "fact_digest", "attempt", "attempt_id", "status", "policy_skip",
    "negative_result", "failure_code", "receipt_digest", "metrics",
)
_RUN_TASK_OBS_SUMMARY_KEYS = (
    "fact_id", "fact_digest", "status", "policy_skip", "reason", "failure_code",
)
_RUN_TASK_SUMMARY_KEYS = (
    "task_id", "position", "kind", "capability", "method_ref", "final_status",
    "policy_skip", "skip_reason", "block_reason", "receipt_digest", "fact_ids",
    "attempt_count", "attempts", "observations",
)
_RUN_NEGATIVE_ITEM_KEYS = (
    "task_id", "attempt", "attempt_id", "fact_id", "quality_outcome", "reasons",
)


def _norm_run_task_summary(item):
    _strict(item, _RUN_TASK_SUMMARY_KEYS, list(_RUN_TASK_SUMMARY_KEYS), "run task summary")
    tid = _s_text(item["task_id"], "task.task_id")
    pos = _f_int_opt(item.get("position"))
    require(isinstance(item["attempts"], list) and isinstance(item["observations"], list),
            "task attempts/observations must be lists")
    attempts = []
    for a in item["attempts"]:
        _strict(a, _RUN_TASK_ATTEMPT_SUMMARY_KEYS, list(_RUN_TASK_ATTEMPT_SUMMARY_KEYS), "task attempt summary")
        require(a["status"] in FACT_STATUSES, "invalid attempt summary status")
        attempts.append({
            "fact_id": _s_sha(a["fact_id"], "attempt.fact_id"),
            "fact_digest": _s_sha(a["fact_digest"], "attempt.fact_digest"),
            "attempt": _s_int(a["attempt"], "attempt.attempt", 1),
            "attempt_id": a["attempt_id"] if a["attempt_id"] is None else _s_text(a["attempt_id"], "attempt_id"),
            "status": a["status"],
            "policy_skip": _s_bool(a["policy_skip"], "attempt.policy_skip"),
            "negative_result": a["negative_result"] if type(a["negative_result"]) is bool else None,
            "failure_code": _f_text_opt(a.get("failure_code")),
            "receipt_digest": _f_text_opt(a.get("receipt_digest")),
            "metrics": _norm_quality_section(a["metrics"]),
        })
    attempts.sort(key=lambda x: (x["attempt"], x["fact_id"]))
    require(_s_int(item["attempt_count"], "task.attempt_count", 0) == len(attempts),
            "task attempt_count must equal len(attempts)")
    obs = []
    for o in item["observations"]:
        _strict(o, _RUN_TASK_OBS_SUMMARY_KEYS, list(_RUN_TASK_OBS_SUMMARY_KEYS), "task observation summary")
        require(o["status"] in FACT_STATUSES, "invalid observation status")
        obs.append({
            "fact_id": _s_sha(o["fact_id"], "obs.fact_id"),
            "fact_digest": _s_sha(o["fact_digest"], "obs.fact_digest"),
            "status": o["status"], "policy_skip": _s_bool(o["policy_skip"], "obs.policy_skip"),
            "reason": _f_text_opt(o.get("reason")), "failure_code": _f_text_opt(o.get("failure_code")),
        })
    obs.sort(key=lambda x: x["fact_id"])
    final_status = item.get("final_status")
    require(final_status is None or isinstance(final_status, str), "invalid final_status")
    policy_skip = _s_bool(item["policy_skip"], "task.policy_skip")
    require(policy_skip is False or final_status == "SKIPPED", "task policy_skip requires SKIPPED final_status")
    return {
        "task_id": tid, "position": pos,
        "kind": _f_text_opt(item.get("kind")), "capability": _f_text_opt(item.get("capability")),
        "method_ref": _f_dict_opt(item.get("method_ref")), "final_status": final_status,
        "policy_skip": policy_skip, "skip_reason": _f_text_opt(item.get("skip_reason")),
        "block_reason": _f_text_opt(item.get("block_reason")),
        "receipt_digest": _f_text_opt(item.get("receipt_digest")),
        "fact_ids": _f_str_list(item["fact_ids"], "task.fact_ids"),
        "attempt_count": len(attempts), "attempts": attempts, "observations": obs,
    }


def _normalize_run_experience_body(obj):
    allowed = {
        "schema_version", "experience_id", "project_id", "run_id", "plan_digest",
        "plan_revision_id", "run_spec_digest", "graph_digest", "status", "outcome",
        "detail", "generation", "recorded_at", "terminal_event_sequence", "versions",
        "parameters", "environment", "resources", "metrics", "tasks", "fact_ids",
        "fact_digests", "recovery", "unknown_fields",
    }
    _strict(obj, allowed, sorted(set(allowed) - {"schema_version"}), "run_experience")
    require(obj.get("schema_version", RUN_EXPERIENCE_SCHEMA_VERSION) == RUN_EXPERIENCE_SCHEMA_VERSION,
            "unsupported run experience schema_version")
    project_id = _s_text(obj["project_id"], "project_id")
    run_id = _s_text(obj["run_id"], "run_id")
    tseq = _s_int(obj["terminal_event_sequence"], "terminal_event_sequence", 0)
    experience_id = _s_sha(obj["experience_id"], "experience_id")
    require(experience_id == run_experience_record_id(project_id, run_id, tseq),
            "experience_id does not match canonical run terminal identity")
    status = obj["status"]
    require(status in RUN_TERMINAL_EVENT_KINDS, "invalid run terminal status")
    require(obj["outcome"] == RUN_OUTCOME_MAP[status], "run outcome disagrees with terminal status")
    gen = _f_int_opt(obj.get("generation"))
    require(gen is None or gen >= 0, "invalid generation")

    v = obj["versions"]
    _strict(v, {
        "plan_digest", "plan_revision_id", "run_spec_digest", "graph_digest",
        "template_id", "template_revision", "template_digest", "protocol_digest",
        "adapter_versions", "native_terminal_digest", "method_refs",
    }, [], "run versions")
    mrefs = v.get("method_refs") or []
    require(isinstance(mrefs, list) and all(isinstance(x, dict) for x in mrefs), "method_refs must be list of dicts")
    mref_dedup = {canonical(x).decode("utf-8"): _f_json_value(x, "method_ref") for x in mrefs}
    versions = {
        "plan_digest": _f_text_opt(v.get("plan_digest")),
        "plan_revision_id": _f_text_opt(v.get("plan_revision_id")),
        "run_spec_digest": _f_text_opt(v.get("run_spec_digest")),
        "graph_digest": _f_text_opt(v.get("graph_digest")),
        "template_id": _f_text_opt(v.get("template_id")),
        "template_revision": _f_int_opt(v.get("template_revision")),
        "template_digest": _f_text_opt(v.get("template_digest")),
        "protocol_digest": _f_text_opt(v.get("protocol_digest")),
        "adapter_versions": _f_dict_opt(v.get("adapter_versions")),
        "native_terminal_digest": _f_text_opt(v.get("native_terminal_digest")),
        "method_refs": [mref_dedup[k] for k in sorted(mref_dedup)],
    }

    p = obj["parameters"]
    _strict(p, {"plan", "run_facts", "effective_config"}, [], "run parameters")
    parameters = {
        "plan": _f_dict_opt(p.get("plan")), "run_facts": _f_dict_opt(p.get("run_facts")),
        "effective_config": _f_dict_opt(p.get("effective_config")),
    }

    e = obj["environment"]
    _strict(e, {
        "status", "execution_mode", "device_uuids", "resource_kinds", "ref",
        "revision_digest", "snapshot", "snapshot_digest", "sampled_at", "native_training",
    }, ["status"], "run environment")
    require(e["status"] in ("OBSERVED", "PARTIAL", "UNKNOWN"), "invalid run environment.status")
    env = {
        "status": e["status"], "execution_mode": _f_text_opt(e.get("execution_mode")),
        "device_uuids": _f_str_list(e.get("device_uuids") or [], "device_uuids"),
        "resource_kinds": _f_str_list(e.get("resource_kinds") or [], "resource_kinds"),
        "ref": _f_dict_opt(e.get("ref")),
        "revision_digest": _f_text_opt(e.get("revision_digest")),
        "snapshot": _f_dict_opt(e.get("snapshot")),
        "snapshot_digest": _f_text_opt(e.get("snapshot_digest")),
        "sampled_at": _f_num_opt(e.get("sampled_at")),
        "native_training": e.get("native_training") if type(e.get("native_training")) is bool else None,
    }

    r = obj["resources"]
    _strict(r, {
        "task_counts", "attempt_fact_count", "task_observation_fact_count",
        "attempts_by_status", "facts_by_status", "known_attempt_duration_seconds",
        "duration_unknown_attempts", "first_attempt_started_at", "last_attempt_finished_at",
        "usage_totals", "usage_partial",
    }, [], "run resources")
    usage_totals = {}
    for k, val in (r.get("usage_totals") or {}).items():
        require(k in _ADDITIVE_USAGE_KEYS and _f_num_opt(val) is not None and val >= 0,
                "invalid usage_totals entry")
        usage_totals[k] = val
    usage_partial = {}
    for k, val in (r.get("usage_partial") or {}).items():
        require(k in _ADDITIVE_USAGE_KEYS and type(val) is bool, "invalid usage_partial entry")
        usage_partial[k] = val
    resources = {
        "task_counts": _f_map_of_int(r.get("task_counts") or {}, "task_counts"),
        "attempt_fact_count": _s_int(r["attempt_fact_count"], "attempt_fact_count", 0),
        "task_observation_fact_count": _s_int(r["task_observation_fact_count"], "task_observation_fact_count", 0),
        "attempts_by_status": _f_map_of_int(r.get("attempts_by_status") or {}, "attempts_by_status"),
        "facts_by_status": _f_map_of_int(r.get("facts_by_status") or {}, "facts_by_status"),
        "known_attempt_duration_seconds": _f_num_opt(r.get("known_attempt_duration_seconds")) or 0.0,
        "duration_unknown_attempts": _s_int(r["duration_unknown_attempts"], "duration_unknown_attempts", 0),
        "first_attempt_started_at": _f_num_opt(r.get("first_attempt_started_at")),
        "last_attempt_finished_at": _f_num_opt(r.get("last_attempt_finished_at")),
        "usage_totals": usage_totals, "usage_partial": usage_partial,
    }

    m = obj["metrics"]
    _strict(m, {
        "status", "values", "quality_status", "evaluation_status", "adoption_status",
        "has_negative_result", "negative_results",
    }, ["status", "quality_status", "evaluation_status", "adoption_status",
        "has_negative_result", "negative_results"], "run metrics")
    require(m["status"] in ("UNEVALUATED", "OBSERVED"), "invalid run metrics.status")
    require(m["quality_status"] in ("UNEVALUATED", "POSITIVE", "NEGATIVE", "UNKNOWN"),
            "invalid run quality_status")
    require(m["evaluation_status"] == "UNEVALUATED", "evaluation_status must be UNEVALUATED in factual ledger")
    require(m["adoption_status"] == "NOT_DETERMINED", "adoption_status must be NOT_DETERMINED in factual ledger")
    nresults = []
    for item in m["negative_results"]:
        _strict(item, _RUN_NEGATIVE_ITEM_KEYS, list(_RUN_NEGATIVE_ITEM_KEYS), "negative result item")
        nresults.append({
            "task_id": _s_text(item["task_id"], "nr.task_id"),
            "attempt": _s_int(item["attempt"], "nr.attempt", 0),
            "attempt_id": item["attempt_id"] if item["attempt_id"] is None else _s_text(item["attempt_id"], "nr.attempt_id"),
            "fact_id": _s_sha(item["fact_id"], "nr.fact_id"),
            "quality_outcome": _f_text_opt(item.get("quality_outcome")),
            "reasons": _f_str_list(item["reasons"], "nr.reasons"),
        })
    nresults.sort(key=lambda x: (x["task_id"], x["attempt"], x["fact_id"]))
    has_neg = _s_bool(m["has_negative_result"], "has_negative_result")
    require(has_neg == bool(nresults), "has_negative_result must equal non-empty negative_results")
    metrics = {
        "status": m["status"], "values": _f_dict_opt(m.get("values")) or {},
        "quality_status": m["quality_status"], "evaluation_status": "UNEVALUATED",
        "adoption_status": "NOT_DETERMINED", "has_negative_result": has_neg,
        "negative_results": nresults,
    }

    require(isinstance(obj["tasks"], list), "tasks must be a list")
    tasks = [_norm_run_task_summary(t) for t in obj["tasks"]]
    seen_tids = [t["task_id"] for t in tasks]
    require(len(seen_tids) == len(set(seen_tids)), "duplicate task_id in run experience tasks")
    fact_ids = _f_str_list(obj["fact_ids"], "fact_ids")
    for fid in fact_ids:
        _s_sha(fid, "fact_ids item")
    fact_digests = _f_map_of_str(obj["fact_digests"], "fact_digests")
    require(set(fact_digests.keys()) == set(fact_ids), "fact_digests keys must equal fact_ids")

    rec = obj["recovery"]
    _strict(rec, {
        "cursor", "cursor_digest", "committed_receipts", "native_terminal_digest",
        "native_terminal_path", "last_event_sequence", "task_event_sequences",
    }, ["last_event_sequence"], "run recovery")
    cursor = _f_dict_opt(rec.get("cursor"))
    recovery = {
        "cursor": cursor,
        "cursor_digest": digest(cursor) if cursor is not None else None,
        "committed_receipts": _f_map_of_str(rec.get("committed_receipts") or {}, "committed_receipts"),
        "native_terminal_digest": _f_text_opt(rec.get("native_terminal_digest")),
        "native_terminal_path": _f_text_opt(rec.get("native_terminal_path")),
        "last_event_sequence": _s_int(rec["last_event_sequence"], "recovery.last_event_sequence", 0),
        "task_event_sequences": _f_int_list(rec.get("task_event_sequences") or [], "task_event_sequences"),
    }

    return {
        "schema_version": RUN_EXPERIENCE_SCHEMA_VERSION, "experience_id": experience_id,
        "project_id": project_id, "run_id": run_id,
        "plan_digest": _f_text_opt(obj.get("plan_digest")),
        "plan_revision_id": _f_text_opt(obj.get("plan_revision_id")),
        "run_spec_digest": _f_text_opt(obj.get("run_spec_digest")),
        "graph_digest": _f_text_opt(obj.get("graph_digest")),
        "status": status, "outcome": RUN_OUTCOME_MAP[status],
        "detail": obj.get("detail") if isinstance(obj.get("detail"), str) else "",
        "generation": gen, "recorded_at": _f_num_opt(obj.get("recorded_at")),
        "terminal_event_sequence": tseq, "versions": versions, "parameters": parameters,
        "environment": env, "resources": resources, "metrics": metrics, "tasks": tasks,
        "fact_ids": fact_ids, "fact_digests": fact_digests, "recovery": recovery,
        "unknown_fields": _f_str_list(obj["unknown_fields"], "unknown_fields"),
    }


@dataclass(frozen=True, slots=True, init=False)
class RunExperience:
    """Immutable run-terminal experience record (`runTerminal→Experience`).

    Factual core only; asynchronous/LLM analysis is stored separately by the store and
    never alters `body_json`/`experience_digest`. Links exact immutable Fact versions.
    """

    _body_json: str

    def __init__(self, record):
        if isinstance(record, RunExperience):
            body_json = record._body_json
        else:
            require(isinstance(record, dict), "run experience must be a dict or RunExperience")
            try:
                obj = loads(canonical(record).decode("utf-8"))
            except Exception as exc:
                require(False, f"run experience must be finite JSON data: {exc}")
            claimed = obj.pop("experience_digest", None)
            for k in ("analysis_status", "analysis", "analysis_error", "analysis_updated_at"):
                obj.pop(k, None)
            for flag in ("runnable", "training_authorized", "training_admission_granted",
                         "adoption_authorized", "adoption_granted"):
                if flag in obj:
                    require(obj.pop(flag) is False, f"{flag} must be False on run experiences")
            if "scope" in obj:
                require(obj.pop("scope") == "RUN_TERMINAL_FACTUAL_EXPERIENCE", "invalid scope")
            body = _normalize_run_experience_body(obj)
            if claimed is not None:
                _s_sha(claimed, "experience_digest")
                require(claimed == digest(body), "run experience_digest mismatch")
            body_json = canonical(body).decode("utf-8")
        object.__setattr__(self, "_body_json", body_json)

    @property
    def data(self):
        return loads(self._body_json)

    @property
    def experience_id(self):
        return self.data["experience_id"]

    @property
    def experience_digest(self):
        return digest(self.data)

    @property
    def identity(self):
        return self.experience_digest

    @property
    def project_id(self):
        return self.data["project_id"]

    @property
    def run_id(self):
        return self.data["run_id"]

    @property
    def status(self):
        return self.data["status"]

    @property
    def outcome(self):
        return self.data["outcome"]

    @property
    def fact_ids(self):
        return self.data["fact_ids"]

    @property
    def negative_results(self):
        return self.data["metrics"]["negative_results"]

    def to_dict(self):
        return {
            **self.data, "experience_digest": self.experience_digest,
            "scope": "RUN_TERMINAL_FACTUAL_EXPERIENCE",
            "runnable": False, "training_authorized": False, "training_admission_granted": False,
            "adoption_authorized": False, "adoption_granted": False,
        }


def validate_run_experience(record):
    return record if isinstance(record, RunExperience) else RunExperience(record)


def experience_from_run_terminal(event, *, facts=(), run=None, dag_run=None, plan_spec=None,
                                 graph=None, project_id=None, run_id=None, status=None,
                                 outcome=None, task_snapshot=None, cursor=None,
                                 run_facts=None, recorded_at=None, generation=None,
                                 metrics=None, quality_status="UNEVALUATED",
                                 environment_ref=None, environment_revision=None,
                                 environment_snapshot=None, effective_config=None,
                                 native_terminal_path=None, plan_parameters=None):
    """Pure `runTerminal→Experience` mapping from an 06A run terminal event and Facts.

    Links exact `fact_ids` and `fact_digests` of the supplied Fact versions, exact
    `terminal_event_sequence`, sealed cursor and committed receipts. Environment ref /
    snapshot fall back to bound graph ref and commonly observed child Fact snapshot;
    missing fields are explicitly listed in `unknown_fields` (never invented).
    """
    require(isinstance(event, dict), "run terminal event must be an object")
    ev_kind = event.get("kind")
    require(isinstance(ev_kind, str) and ev_kind in RUN_TERMINAL_EVENT_KINDS,
            "event kind is not a runTerminal event")
    raw_detail = event.get("detail") if isinstance(event.get("detail"), dict) else {
        k: v for k, v in event.items() if k not in ("sequence", "kind")
    }
    seq = event.get("sequence")
    seq = seq if type(seq) is int and seq >= 0 else 0
    st = status if status is not None else ev_kind
    require(st == ev_kind and st in RUN_TERMINAL_EVENT_KINDS,
            "run status must equal runTerminal event kind")
    oc = outcome if outcome is not None else RUN_OUTCOME_MAP[st]
    require(oc == RUN_OUTCOME_MAP[st], "outcome disagrees with run terminal status")

    dr = dag_run if isinstance(dag_run, dict) else {}
    graph_d = graph if isinstance(graph, dict) else (
        dr.get("graph") if isinstance(dr.get("graph"), dict) else None)
    options_d = dr.get("options") if isinstance(dr.get("options"), dict) else {}
    pid = project_id or dr.get("project_id") or (run or {}).get("project_id")
    rid = run_id or dr.get("run_id") or (run or {}).get("id") or raw_detail.get("run_id")
    if dr.get("project_id") is not None and project_id is not None:
        require(dr["project_id"] == project_id, "dag_run project differs from run terminal project")
    if dr.get("run_id") is not None and run_id is not None:
        require(dr["run_id"] == run_id, "dag_run run_id differs from run terminal run_id")
    pid = _s_text(pid, "project_id")
    rid = _s_text(rid, "run_id")
    if isinstance(run, dict) and run.get("id") is not None:
        require(run["id"] == rid, "run row id differs from run terminal run_id")

    by_fid = {}
    for f in [validate_fact(x) for x in facts]:
        require(f.project_id == pid and f.run_id == rid,
                "fact project/run does not belong to this run terminal")
        by_fid[f.fact_id] = f
    selected_facts = [by_fid[k] for k in sorted(by_fid)]
    selected_ids = sorted(by_fid)
    selected_digests = {fid: by_fid[fid].fact_digest for fid in selected_ids}

    attempt_by_task, obs_by_task = {}, {}
    device_uuids, resource_kinds = set(), set()
    neg_items, nat_flags = [], []
    attempt_durations, started_vals, finished_vals = [], [], []
    duration_unknown = 0
    usage_acc = {k: [] for k in _ADDITIVE_USAGE_KEYS}
    all_task_event_seqs = set()
    att_status_counts, fact_status_counts = {}, {}
    child_snap_canon = set()

    for f in selected_facts:
        fd = f.data
        fact_status_counts[fd["status"]] = fact_status_counts.get(fd["status"], 0) + 1
        seq_list = [s for s in f.source_event_sequences if s <= seq]
        if not seq_list and fd["recovery"]["last_event_sequence"] <= seq:
            seq_list = [fd["recovery"]["first_event_sequence"], fd["recovery"]["last_event_sequence"]]
        all_task_event_seqs.update(s for s in seq_list if s <= seq)
        ed = fd["environment"]
        if ed.get("snapshot") is not None:
            child_snap_canon.add((canonical(ed["snapshot"]).decode("utf-8"), ed.get("snapshot_digest")))
        if _f_text_opt(ed.get("device_uuid")):
            device_uuids.add(ed["device_uuid"])
        if _f_text_opt(ed.get("resource_kind")):
            resource_kinds.add(ed["resource_kind"])
        if type(ed.get("native_training")) is bool:
            nat_flags.append(ed["native_training"])
        if fd["subject_kind"] == "ATTEMPT":
            att_status_counts[fd["status"]] = att_status_counts.get(fd["status"], 0) + 1
            attempt_by_task.setdefault(fd["task_id"], []).append({
                "fact_id": f.fact_id, "fact_digest": f.fact_digest, "attempt": fd["attempt"],
                "attempt_id": fd["attempt_id"], "status": fd["status"],
                "policy_skip": fd["policy_skip"], "negative_result": fd["metrics"]["negative_result"],
                "failure_code": (fd["failure"] or {}).get("code") if isinstance(fd["failure"], dict) else None,
                "receipt_digest": fd["versions"]["receipt_digest"], "metrics": fd["metrics"],
            })
            dur = fd["resources"]["duration_seconds"]
            if dur is not None:
                attempt_durations.append(dur)
            else:
                duration_unknown += 1
            if fd["resources"]["started_at"] is not None:
                started_vals.append(fd["resources"]["started_at"])
            if fd["resources"]["finished_at"] is not None:
                finished_vals.append(fd["resources"]["finished_at"])
            usage_d = fd["resources"]["usage"]
            for k in _ADDITIVE_USAGE_KEYS:
                if _f_num_opt(usage_d.get(k)) is not None:
                    usage_acc[k].append(usage_d[k])
            if fd["metrics"]["negative_result"] is True:
                neg_items.append({
                    "task_id": fd["task_id"], "attempt": fd["attempt"],
                    "attempt_id": fd["attempt_id"], "fact_id": f.fact_id,
                    "quality_outcome": fd["metrics"]["quality_outcome"],
                    "reasons": fd["metrics"]["negative_reasons"],
                })
        else:
            obs_by_task.setdefault(fd["task_id"], []).append({
                "fact_id": f.fact_id, "fact_digest": f.fact_digest, "status": fd["status"],
                "policy_skip": fd["policy_skip"], "reason": fd["reason"],
                "failure_code": (fd["failure"] or {}).get("code") if isinstance(fd["failure"], dict) else None,
            })

    snap_list = task_snapshot if isinstance(task_snapshot, (list, tuple)) else None
    snap_by_id = {}
    if snap_list is not None:
        for t in snap_list:
            if isinstance(t, dict) and isinstance(t.get("task_id"), str):
                snap_by_id[t["task_id"]] = t
    known_tids = set(snap_by_id) | set(attempt_by_task) | set(obs_by_task)
    order_hint = []
    if isinstance(graph_d, dict):
        if isinstance(graph_d.get("order"), list):
            order_hint.extend(x for x in graph_d["order"] if isinstance(x, str))
        elif isinstance(graph_d.get("nodes"), list):
            order_hint.extend(n["id"] for n in graph_d["nodes"] if isinstance(n, dict) and isinstance(n.get("id"), str))
        for n in graph_d.get("nodes") or []:
            if isinstance(n, dict) and isinstance(n.get("id"), str):
                known_tids.add(n["id"])
    for f in selected_facts:
        known_tids.add(f.task_id)
    rank = {tid: i for i, tid in enumerate(dict.fromkeys(order_hint))}
    ordered_tids = sorted(known_tids, key=lambda x: (rank.get(x, len(rank)), x))

    tasks_out, task_counts = [], {}
    unknown = set()
    for tid in ordered_tids:
        snap = snap_by_id.get(tid) or {}
        node = _f_find_node(graph_d, tid) or {}
        atts = attempt_by_task.get(tid, [])
        obs = obs_by_task.get(tid, [])
        final_status = _f_text_opt(snap.get("status"))
        if final_status is None:
            final_status = atts[-1]["status"] if atts else (obs[-1]["status"] if obs else None)
        if final_status is not None:
            task_counts[final_status] = task_counts.get(final_status, 0) + 1
        policy_skip = (final_status == "SKIPPED" and
                       (any(o["policy_skip"] for o in obs) or snap.get("status") == "SKIPPED"))
        skip_reason = _f_text_opt(snap.get("skip_reason"))
        if skip_reason is None and final_status == "SKIPPED":
            skip_reason = next((o["reason"] for o in reversed(obs) if o["policy_skip"]), None)
        block_reason = _f_text_opt(snap.get("block_reason"))
        if block_reason is None and final_status == "BLOCKED":
            block_reason = next((o["reason"] for o in reversed(obs) if o["status"] == "BLOCKED"), None)
        tfids = sorted({a["fact_id"] for a in atts} | {o["fact_id"] for o in obs})
        if not tfids and (snap_list is not None or isinstance(graph_d, dict)):
            unknown.add(f"tasks.{tid}.facts")
        tpos = _f_int_opt(snap.get("position"))
        if tpos is None and tid in rank:
            tpos = rank[tid]
        tasks_out.append({
            "task_id": tid, "position": tpos, "kind": _f_text_opt(snap.get("kind")) or _f_text_opt(node.get("kind")),
            "capability": _f_text_opt(node.get("capability")), "method_ref": _f_dict_opt(node.get("method_ref")),
            "final_status": final_status, "policy_skip": bool(policy_skip),
            "skip_reason": skip_reason, "block_reason": block_reason,
            "receipt_digest": _f_text_opt(snap.get("receipt_digest")),
            "fact_ids": tfids, "attempt_count": len(atts),
            "attempts": atts, "observations": obs,
        })
    task_counts["total"] = len(tasks_out)

    adapter_versions = _f_parse_map_field(plan_spec, "adapter_versions_json")
    method_refs, seen_m = [], set()
    for t in tasks_out:
        mr = t["method_ref"]
        if isinstance(mr, dict):
            key = canonical(mr).decode("utf-8")
            if key not in seen_m:
                seen_m.add(key)
                method_refs.append(mr)
    nt_digest = _f_text_opt(raw_detail.get("native_terminal_digest"))
    graph_digest_val = _f_text_opt(dr.get("graph_digest")) or _f_text_opt(
        graph_d.get("graph_digest") if isinstance(graph_d, dict) else None)
    versions = {
        "plan_digest": _f_text_opt(dr.get("plan_digest")),
        "plan_revision_id": _f_text_opt(dr.get("plan_id")),
        "run_spec_digest": _f_text_opt((run or {}).get("plan_id")) if isinstance(run, dict) else None,
        "graph_digest": graph_digest_val,
        "template_id": _f_text_opt(graph_d.get("template_id")) if isinstance(graph_d, dict) else None,
        "template_revision": _f_graph_template_revision(graph_d),
        "template_digest": _f_text_opt(graph_d.get("template_digest")) if isinstance(graph_d, dict) else None,
        "protocol_digest": _f_text_opt(graph_d.get("protocol_digest")) if isinstance(graph_d, dict) else None,
        "adapter_versions": adapter_versions,
        "native_terminal_digest": nt_digest,
        "method_refs": method_refs,
    }
    for k in ("plan_digest", "plan_revision_id", "graph_digest", "template_revision", "template_digest"):
        if versions[k] is None:
            unknown.add("versions." + k)

    plan_params = _f_dict_opt(plan_parameters) if isinstance(plan_parameters, dict) else None
    if plan_params is None:
        plan_params = _f_parse_map_field(plan_spec, "parameters_json")
    rf = run_facts if isinstance(run_facts, dict) else (dr.get("facts") if isinstance(dr.get("facts"), dict) else None)
    eff_config = _f_dict_opt(effective_config)
    if eff_config is None:
        unknown.add("parameters.effective_config")
    parameters = {
        "plan": plan_params, "run_facts": _f_dict_opt(rf), "effective_config": eff_config,
    }

    env_ref = environment_ref if isinstance(environment_ref, dict) else _f_graph_env_ref(
        graph_d, options_d, pid)
    if env_ref is not None and env_ref.get("project_id") not in (None, pid):
        env_ref = None
    if env_ref is None:
        unknown.add("environment.ref")
    env_snap = _f_snap_from_arg(environment_snapshot)
    env_snap_digest = _f_text_opt(environment_snapshot.get("digest")) if isinstance(environment_snapshot, dict) else None
    if env_snap is None and selected_facts and len(child_snap_canon) == 1 and len(child_snap_canon) > 0:
        # Only inherit child snapshot when EVERY selected Fact observed the exact same snapshot.
        if all(f.environment.get("snapshot") is not None for f in selected_facts):
            raw_s = next(iter(child_snap_canon))[0]
            env_snap = loads(raw_s)
            env_snap_digest = env_snap_digest or next(iter(child_snap_canon))[1]
    if env_snap_digest is None and env_ref:
        env_snap_digest = _f_text_opt(env_ref.get("snapshot_digest"))
    rev_digest = _f_text_opt(environment_revision.get("digest")) if isinstance(environment_revision, dict) else None
    if rev_digest is None and env_ref:
        rev_digest = _f_text_opt(env_ref.get("digest"))
    sampled = _f_num_opt(environment_snapshot.get("sampled_at")) if isinstance(environment_snapshot, dict) else None
    if env_snap is None:
        unknown.add("environment.snapshot")
    execution_mode = _f_text_opt(dr.get("execution_mode"))
    native_training = None
    if nat_flags and all(nat_flags):
        native_training = True
    elif nat_flags and not any(nat_flags):
        native_training = False
    elif execution_mode == "cpu_engineering":
        native_training = False
    environment = {
        "status": "OBSERVED" if env_snap is not None else (
            "PARTIAL" if (device_uuids or env_ref or execution_mode) else "UNKNOWN"),
        "execution_mode": execution_mode, "device_uuids": sorted(device_uuids),
        "resource_kinds": sorted(resource_kinds), "ref": _f_dict_opt(env_ref),
        "revision_digest": rev_digest, "snapshot": env_snap,
        "snapshot_digest": env_snap_digest, "sampled_at": sampled,
        "native_training": native_training,
    }

    attempt_fact_count = sum(t["attempt_count"] for t in tasks_out)
    obs_fact_count = sum(len(t["observations"]) for t in tasks_out)
    usage_totals, usage_partial = {}, {}
    for k in _ADDITIVE_USAGE_KEYS:
        vals = usage_acc[k]
        if vals:
            usage_totals[k] = sum(vals)
            usage_partial[k] = len(vals) < attempt_fact_count
    resources = {
        "task_counts": task_counts, "attempt_fact_count": attempt_fact_count,
        "task_observation_fact_count": obs_fact_count,
        "attempts_by_status": att_status_counts, "facts_by_status": fact_status_counts,
        "known_attempt_duration_seconds": float(sum(attempt_durations)),
        "duration_unknown_attempts": duration_unknown,
        "first_attempt_started_at": min(started_vals) if started_vals else None,
        "last_attempt_finished_at": max(finished_vals) if finished_vals else None,
        "usage_totals": usage_totals, "usage_partial": usage_partial,
    }

    m_in = metrics if isinstance(metrics, dict) else {}
    q_status = quality_status if quality_status in ("UNEVALUATED", "POSITIVE", "NEGATIVE", "UNKNOWN") else "UNEVALUATED"
    run_metrics = {
        "status": "OBSERVED" if m_in else "UNEVALUATED", "values": _f_dict_opt(m_in) or {},
        "quality_status": q_status, "evaluation_status": "UNEVALUATED",
        "adoption_status": "NOT_DETERMINED", "has_negative_result": bool(neg_items),
        "negative_results": neg_items,
    }

    cur = cursor if isinstance(cursor, dict) else (dr.get("cursor") if isinstance(dr.get("cursor"), dict) else None)
    if cur is None:
        unknown.add("recovery.cursor")
    rec_at = _f_num_opt(recorded_at)
    if rec_at is None:
        unknown.add("recorded_at")
    committed_receipts = {}
    if cur and isinstance(cur.get("committed_receipts"), dict):
        committed_receipts = {k: v for k, v in cur["committed_receipts"].items()
                              if isinstance(k, str) and isinstance(v, str)}
    else:
        committed_receipts = {t["task_id"]: t["receipt_digest"] for t in tasks_out
                              if t["final_status"] == "SUCCEEDED" and t["receipt_digest"]}
    recovery = {
        "cursor": _f_dict_opt(cur), "cursor_digest": digest(cur) if cur is not None else None,
        "committed_receipts": committed_receipts, "native_terminal_digest": nt_digest,
        "native_terminal_path": _f_text_opt(native_terminal_path),
        "last_event_sequence": seq, "task_event_sequences": sorted(all_task_event_seqs),
    }

    exp_id = run_experience_record_id(pid, rid, seq)
    body = {
        "schema_version": RUN_EXPERIENCE_SCHEMA_VERSION, "experience_id": exp_id,
        "project_id": pid, "run_id": rid,
        "plan_digest": versions["plan_digest"], "plan_revision_id": versions["plan_revision_id"],
        "run_spec_digest": versions["run_spec_digest"], "graph_digest": versions["graph_digest"],
        "status": st, "outcome": RUN_OUTCOME_MAP[st],
        "detail": raw_detail.get("detail") if isinstance(raw_detail.get("detail"), str) else "",
        "generation": _f_int_opt(generation) if generation is not None else _f_int_opt(
            (run or {}).get("generation") if isinstance(run, dict) else None),
        "recorded_at": rec_at, "terminal_event_sequence": seq,
        "versions": versions, "parameters": parameters, "environment": environment,
        "resources": resources, "metrics": run_metrics, "tasks": tasks_out,
        "fact_ids": selected_ids, "fact_digests": selected_digests, "recovery": recovery,
        "unknown_fields": sorted(unknown),
    }
    return RunExperience(body)


run_terminal_to_experience = experience_from_run_terminal
