"""Public dataset metadata discovery and source spec normalization.

No credentials, corpus/weight downloads or import authority. SourceSpec and
normalize_source are pure local normalizers shared by model/dataset intake.
"""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import URLError
from ..contracts import digest, require

MAX_RESPONSE=2*1024*1024
HF="https://huggingface.co/api/datasets"
OPUS="https://opus.nlpl.eu/opusapi"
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


# ---------------------------------------------------------------------------
# R6 02A shared SourceSpec normalization (pure, offline, canonical).
# ---------------------------------------------------------------------------

SOURCE_KINDS = frozenset({"huggingface", "github", "local"})
_PART_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")
_KIND_ALIASES = {
    "hf": "huggingface", "huggingface": "huggingface", "huggingface_hub": "huggingface",
    "gh": "github", "github": "github",
    "local": "local", "path": "local", "dir": "local", "directory": "local",
    "staging": "local", "upload": "local",
}
_NON_KIND_HINTS = frozenset({"model", "dataset", "adapter", "file"})
_HF_URL_HOSTS = frozenset({"huggingface.co", "www.huggingface.co"})
_GH_URL_HOSTS = frozenset({"github.com", "www.github.com"})
_SSH_GH_RE = re.compile(r"^(?:ssh://git@github\.com/|git@github\.com:)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$")


def _kind_hint(kind):
    if kind is None:
        return None
    require(isinstance(kind, str), "source kind hint must be string")
    key = kind.strip().lower()
    if key in _NON_KIND_HINTS or not key:
        return None
    require(key in _KIND_ALIASES, "unsupported source kind: " + kind)
    return _KIND_ALIASES[key]


def _check_part(part):
    require(isinstance(part, str) and _PART_RE.fullmatch(part) is not None
            and not part.endswith(".") and not part.endswith(".git"),
            "invalid repository name segment")


def _check_hf_locator(locator):
    parts = locator.split("/")
    require(len(parts) in (1, 2), "expected model or namespace/model")
    for p in parts:
        _check_part(p)


def _check_repo_pair(locator, label):
    parts = locator.split("/")
    require(len(parts) == 2, "expected owner/repo for " + label)
    for p in parts:
        _check_part(p)


def _check_revision(rev):
    if rev is None:
        return
    require(isinstance(rev, str) and rev == rev.strip() and 0 < len(rev) <= 256,
            "invalid source revision")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", rev) is not None,
            "invalid source revision characters")
    require(".." not in rev and "//" not in rev and "@{" not in rev
            and not rev.endswith(("/", ".", ".lock")), "invalid source revision")


def _looks_local_path(text):
    # Relative ./ or ../ paths require explicit kind="local" so bare IDs never
    # depend on the current working directory.
    return (os.path.isabs(text) or text.startswith(("~", "~\\"))
            or re.match(r"^[A-Za-z]:[\\/]", text) is not None or "\\" in text)


def _clean_url_segments(path):
    segs = [unquote(s) for s in path.split("/") if s]
    for s in segs:
        require("/" not in s and "\\" not in s and s not in (".", "..")
                and not any(c.isspace() or ord(c) < 32 for c in s), "unsafe URL path segment")
    return segs


ASSET_TYPES = frozenset({"model", "dataset"})
_HF_URL_TYPE_PREFIX = {"datasets": "dataset"}   # https://huggingface.co/datasets/<id>
_HF_URL_UNSUPPORTED = ("spaces", "collections")


def _check_subdir(subdir):
    require(isinstance(subdir, str) and subdir and len(subdir) <= 512, "invalid source subdirectory")
    for part in subdir.split("/"):
        _check_part(part)


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Canonical source identity: kind in {huggingface, github, local}, locator, revision.

    Never carries credentials or query strings. Construct via normalize_source
    for raw HF IDs, URLs and paths; from_dict accepts SourceSpec dicts and raw maps.
    ``subdir`` narrows a remote repository source to one directory (the path part of a
    ``/tree/<rev>/<dir>`` URL). It is omitted from ``to_dict`` while None so every
    source that predates it keeps its exact digest.
    """
    kind: str
    locator: str
    revision: str | None = None
    subdir: str | None = None

    def __post_init__(self):
        require(self.kind in SOURCE_KINDS, "unsupported source kind")
        require(isinstance(self.locator, str) and bool(self.locator), "source locator required")
        if self.kind == "local":
            require(Path(self.locator).is_absolute(), "local source locator must be absolute")
            require(self.subdir is None, "local source cannot carry a subdirectory")
        elif self.kind == "huggingface":
            _check_hf_locator(self.locator)
        else:
            _check_repo_pair(self.locator, "github")
        if self.subdir is not None:
            _check_subdir(self.subdir)
        _check_revision(self.revision)

    @property
    def provider(self):
        return self.kind

    @property
    def url(self):
        if self.kind == "huggingface":
            return "https://huggingface.co/" + self.locator
        if self.kind == "github":
            return "https://github.com/" + self.locator
        return self.locator

    def to_dict(self):
        body = {"kind": self.kind, "locator": self.locator, "revision": self.revision}
        if self.subdir is not None:
            body["subdir"] = self.subdir
        return body

    @classmethod
    def from_dict(cls, value):
        return normalize_source(value)


def _remote_revision(segments):
    """Split refs/... revisions from the optional file path in a repository URL."""
    if len(segments) >= 4 and segments[1] == "refs":
        return "/".join(segments[1:4])
    return segments[1]


def _parse_remote_url(text, kind_hint, asset_type=None):
    parts = urlsplit(text)
    require(parts.scheme.lower() in ("http", "https"), "only http(s) remote URLs supported")
    require(parts.username is None and parts.password is None, "credentials in source URL not allowed")
    host = (parts.hostname or "").lower()
    segs = _clean_url_segments(parts.path)
    if host in _HF_URL_HOSTS:
        url_kind = "huggingface"
    elif host in _GH_URL_HOSTS:
        url_kind = "github"
    else:
        url_kind = None
    require(url_kind is not None, "unsupported source URL host")
    require(kind_hint is None or kind_hint == url_kind, "source kind conflicts with URL host")

    url_rev = None
    subdir = None
    if url_kind == "huggingface":
        # The URL path declares the asset type: /datasets/<id> is a dataset and a bare
        # /<id> is a model. The registry knows which it imports, so the two must agree;
        # a dataset URL handed to the model import (or vice versa) is a type mismatch.
        require(segs and segs[0] not in _HF_URL_UNSUPPORTED,
                "HF spaces and collections are not importable " + (asset_type or "asset") + "s")
        if segs and segs[0] in _HF_URL_TYPE_PREFIX:
            url_asset = _HF_URL_TYPE_PREFIX[segs[0]]
            segs = segs[1:]
        else:
            url_asset = "model"
        require(asset_type is None or asset_type == url_asset,
                "expected HF " + (asset_type or url_asset) + " repository URL, got a " + url_asset + " URL")
        require(segs, "expected HF " + url_asset + " repository URL")
        first = segs[0][:-4] if segs[0].endswith(".git") else segs[0]
        if len(segs) >= 2 and segs[1] not in ("tree", "resolve", "blob", "raw"):
            second = segs[1][:-4] if segs[1].endswith(".git") else segs[1]
            locator = first + "/" + second
            rem = segs[2:]
        else:
            # Single-segment repository (no namespace): the next segment, if any, is a subpath.
            locator = first
            rem = segs[1:]
        _check_hf_locator(locator)
        if rem:
            require(rem[0] in ("tree", "resolve", "blob", "raw"), "unsupported HF URL subpath")
            require(len(rem) >= 2, "missing revision in HF URL")
            url_rev = _remote_revision(rem)
            tail = rem[3:] if (len(rem) >= 4 and rem[1] == "refs") else rem[2:]
            if rem[0] == "tree":
                subdir = "/".join(tail) or None
            else:
                # resolve/blob/raw address one file; the importable unit is its folder.
                subdir = "/".join(tail[:-1]) or None
    else:
        require(len(segs) >= 2 and segs[0] not in ("topics", "features", "orgs", "settings", "marketplace"),
                "expected GitHub repository URL")
        name = segs[1][:-4] if segs[1].endswith(".git") else segs[1]
        locator = segs[0] + "/" + name
        _check_repo_pair(locator, "github")
        rem = segs[2:]
        if rem:
            if rem[0] in ("tree", "commit", "commits", "blob", "raw"):
                require(len(rem) >= 2, "missing revision in GitHub URL")
                url_rev = _remote_revision(rem)
                tail = rem[3:] if (len(rem) >= 4 and rem[1] == "refs") else rem[2:]
                subdir = ("/".join(tail) or None) if rem[0] == "tree" else ("/".join(tail[:-1]) or None)
            elif rem[0] == "releases" and len(rem) >= 3 and rem[1] == "tag":
                url_rev = rem[2]
            else:
                require(False, "unsupported GitHub URL subpath")
    _check_revision(url_rev)
    if subdir is not None:
        _check_subdir(subdir)
    return SourceSpec(url_kind, locator, url_rev, subdir)


def _single_revision(candidates):
    present = [r for r in candidates if r is not None]
    for r in present:
        _check_revision(r)
    require(len(set(present)) <= 1, "conflicting source revisions")
    return present[0] if present else None


def _asset_type_hint(asset_type, declared=None):
    """Resolve the imported asset type from the caller and an optional source-map declaration."""
    if isinstance(declared, str):
        declared = declared.strip().lower()
        if declared not in ASSET_TYPES:
            declared = None
    elif declared is not None:
        declared = None
    if declared is not None:
        require(asset_type is None or asset_type == declared,
                "asset_type conflicts with the type declared by the source")
        asset_type = declared
    if asset_type is None:
        return None
    require(isinstance(asset_type, str) and asset_type.strip().lower() in ASSET_TYPES,
            "asset_type must be model or dataset")
    return asset_type.strip().lower()


def normalize_source(source, *, kind=None, revision=None, asset_type=None):
    """Normalize HF ID, HF/GitHub URL, local path or SourceSpec/dict to SourceSpec.

    Explicit kind="model"/"dataset" (L2 entity kind) is ignored as a provider hint.
    ``asset_type`` ("model" | "dataset") is the asset the caller imports: it is checked
    against the type a Hugging Face URL declares (/datasets/ prefix or bare path).
    Explicit revision must agree with any revision embedded in the source URL.
    """
    kind_hint = _kind_hint(kind)
    _check_revision(revision)
    asset_type = _asset_type_hint(asset_type)
    extra_revs = []

    if isinstance(source, SourceSpec):
        if kind_hint is not None:
            require(source.kind == kind_hint, "source kind override conflicts with SourceSpec")
        return SourceSpec(source.kind, source.locator,
                          _single_revision([source.revision, revision]), source.subdir)

    if isinstance(source, dict):
        value = source
        dict_kind = value.get("kind") if value.get("kind") is not None else value.get("provider")
        if dict_kind is None:
            dict_kind = value.get("type")
        # {"type": "dataset", "url": ...} names the imported asset, not the provider.
        declared_asset = value.get("asset_type")
        if declared_asset is None and dict_kind in ASSET_TYPES:
            declared_asset = dict_kind
            dict_kind = None
        asset_type = _asset_type_hint(asset_type, declared_asset)
        dk = _kind_hint(dict_kind)
        if kind_hint is not None and dk is not None:
            require(kind_hint == dk, "source kind conflicts with dict kind")
        kind_hint = kind_hint or dk
        raw = next((value[k] for k in ("locator", "url", "model_id", "repo", "id", "source", "path")
                    if isinstance(value.get(k), (str, os.PathLike, dict, SourceSpec))), None)
        require(raw is not None, "source locator missing")
        for k in ("revision", "ref", "commit"):
            if value.get(k) is not None:
                extra_revs.append(value[k])
                break
        dict_sub = value.get("subdir") if value.get("subdir") is not None else value.get("subpath")
        if isinstance(raw, dict) or isinstance(raw, SourceSpec):
            nested = normalize_source(raw, kind=kind_hint, asset_type=asset_type)
            return SourceSpec(nested.kind, nested.locator,
                              _single_revision([nested.revision, revision, *extra_revs]),
                              nested.subdir if dict_sub is None else dict_sub)
        source = raw
        if dict_sub is not None:
            extra_sub = dict_sub
        else:
            extra_sub = None
    else:
        extra_sub = None

    if isinstance(source, os.PathLike):
        text = os.fspath(source)
        if kind_hint is None:
            kind_hint = "local"
        source = text
    require(isinstance(source, str), "source must be a string, Path, mapping or SourceSpec")
    text = source.strip()
    require(bool(text), "source must not be empty")

    ssh = _SSH_GH_RE.fullmatch(text)
    if ssh is not None:
        require(kind_hint in (None, "github"), "source kind conflicts with GitHub SSH URL")
        locator = ssh.group(1)
        _check_repo_pair(locator, "github")
        return SourceSpec("github", locator, _single_revision([revision, *extra_revs]))

    if text.lower().startswith("file://"):
        require(kind_hint in (None, "local"), "file URL requires local source kind")
        parts = urlsplit(text)
        require(parts.hostname in (None, "", "localhost") and parts.username is None,
                "unsupported file URL host")
        fpath = unquote(parts.path)
        if re.match(r"^/[A-Za-z]:/", fpath):
            fpath = fpath[1:]
        locator = str(Path(fpath).resolve())
        return SourceSpec("local", locator, _single_revision([revision, *extra_revs]))

    if text.lower().startswith(("http://", "https://")):
        spec = _parse_remote_url(text, kind_hint, asset_type)
        if extra_sub is not None:
            require(spec.subdir is None or spec.subdir == extra_sub, "conflicting source subdirectories")
        return SourceSpec(spec.kind, spec.locator,
                          _single_revision([spec.revision, revision, *extra_revs]),
                          spec.subdir if extra_sub is None else extra_sub)

    resolved_kind = kind_hint
    if resolved_kind is None:
        resolved_kind = "local" if _looks_local_path(text) else "huggingface"
    if resolved_kind == "local":
        locator = str(Path(text).expanduser().resolve())
        return SourceSpec("local", locator, _single_revision([revision, *extra_revs]))

    body = text.strip("/")
    at_rev = None
    if "@" in body:
        body, at_rev = body.rsplit("@", 1)
        require("@" not in body, "multiple @ separators in source")
        _check_revision(at_rev)
    parts = body.split("/")
    if resolved_kind == "github":
        require(len(parts) == 2, "expected owner/repo for GitHub source")
    else:
        require(len(parts) in (1, 2), "expected model or namespace/model for HF source")
    if parts[-1].endswith(".git"):
        parts[-1] = parts[-1][:-4]
    locator = "/".join(parts)
    if resolved_kind == "huggingface":
        _check_hf_locator(locator)
    else:
        _check_repo_pair(locator, "github")
    if extra_sub is not None:
        _check_subdir(extra_sub)
    return SourceSpec(resolved_kind, locator, _single_revision([at_rev, revision, *extra_revs]), extra_sub)


parse_source = normalize_source
