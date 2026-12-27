"""Remote asset metadata discovery and controlled fetch (Hugging Face Hub and GitHub).

Two responsibilities, kept strictly apart on purpose:

* **Metadata** providers answer "what is there" (revision, files, sizes, digests, license,
  access). They are read-only, bounded and never write to disk. Registries call them while
  building a preview, so a preview still downloads nothing.
* **Fetchers** move bytes into the application-owned cache. They are only ever invoked by
  ``data.acquisition.AssetAcquirer`` after an explicit user confirmation, against a pinned
  immutable revision, under a server-owned byte budget. Downloads reuse ``huggingface_hub``
  (resume of ``.incomplete`` files and LFS digest verification) instead of a bespoke stack.

No credential is accepted from HTTP bodies or persisted here; a Hugging Face token is read
from the process environment by ``huggingface_hub`` itself, a GitHub token from
``GITHUB_TOKEN``/``GH_TOKEN`` only when the operator exported it.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener

from ..contracts import require

MAX_METADATA_RESPONSE = 4 * 1024 * 1024
DEFAULT_TIMEOUT = 12.0
GITHUB_API = "https://api.github.com"
GITHUB_RAW = "https://raw.githubusercontent.com"
GITHUB_HOSTS = frozenset({"github.com", "www.github.com", "api.github.com", "raw.githubusercontent.com",
                          "objects.githubusercontent.com", "release-assets.githubusercontent.com"})
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,254}\Z|\.[A-Za-z0-9_][A-Za-z0-9._-]{0,253}\Z")


class RemoteSourceError(ValueError):
    """A remote metadata lookup or transfer failed.

    ``code`` is one of REMOTE_NOT_FOUND, REMOTE_RESTRICTED, REMOTE_UNAVAILABLE,
    REMOTE_INVALID, BUDGET_EXCEEDED, TRANSFER_FAILED. ``http_status`` is the remote HTTP
    status when the server answered. Never carries response bodies or credentials.
    """

    def __init__(self, code, message, http_status=None):
        self.code = str(code)
        self.http_status = http_status
        super().__init__(message)


def safe_repo_rel(name):
    """True for a plain repository-relative POSIX path: non-empty segments of safe
    characters, no '..', no absolute or backslash, no control characters."""
    if not isinstance(name, str) or not name or len(name) > 1024 or "\\" in name or name.startswith("/"):
        return False
    return all(_SAFE_SEGMENT.fullmatch(part) for part in name.split("/"))


def sha256_file(path, *, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def git_blob_sha1_file(path, *, chunk=1 << 20):
    """Git blob object id (sha1 of ``b"blob <size>\\0" + content``) for non-LFS Hub files."""
    size = os.path.getsize(path)
    h = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def hf_cache_folder(asset_type, locator):
    require(asset_type in ("model", "dataset"), "asset_type must be model or dataset")
    return ("models--" if asset_type == "model" else "datasets--") + locator.replace("/", "--")


def github_cache_folder(locator):
    return "github--" + locator.replace("/", "--")


def expected_manifest_path(cache_root, folder, commit, *, release=False):
    return Path(cache_root) / folder / "xmodel-expected" / (str(commit) + (".release" if release else "") + ".json")


def acquisition_options(state, usable, commit, files, total_bytes, budget_bytes, expected_files=None):
    """Preview-body block: may the user explicitly acquire this asset, and what limits apply.

    ``available`` is True for any remote preview whose exact revision is known and whose
    bytes are not yet fully local and verified (metadata-only, or a partial / corrupted
    cache that a fresh acquisition would repair). It describes a *permission to ask*;
    the acquisition itself is a separate confirmed request.
    """
    files = files or []
    if state == "PREVIEW_READY" and usable:
        return {"available": False, "reason": "ALREADY_LOCAL", "file_count": len(files), "total_bytes": total_bytes}
    if state == "CODE_CLUE_ONLY":
        # A source with nothing importable can never become an asset by downloading it.
        return {"available": False, "reason": "NO_IMPORTABLE_FILES", "file_count": len(files), "total_bytes": total_bytes}
    if not (isinstance(commit, str) and _HEX40.fullmatch(commit)):
        return {"available": False, "reason": "REVISION_UNRESOLVED", "file_count": len(files),
                "total_bytes": total_bytes}
    listed = sorted({f["path"] for f in files if safe_repo_rel(f.get("path"))
                     and not str(f.get("path", "")).endswith((".incomplete", ".partial"))})
    if not listed and expected_files:
        listed = sorted({f["path"] for f in expected_files if safe_repo_rel(f.get("path"))})
    sizes = [f.get("bytes") for f in files if type(f.get("bytes")) is int]
    total = total_bytes if type(total_bytes) is int and total_bytes >= 0 else sum(sizes)
    budget = budget_bytes if type(budget_bytes) is int and budget_bytes > 0 else DEFAULT_ACQUIRE_BUDGET
    return {"available": True, "reason": None, "file_count": len(listed), "total_bytes": total,
            "budget_bytes": budget, "within_budget": total <= budget,
            "sizes_known": len(sizes) == len(listed) and bool(listed),
            "repair": state != "REMOTE_METADATA_ONLY"}


DEFAULT_ACQUIRE_BUDGET = 2 * 1024 ** 3


def query_github_meta(provider, locator, revision, *, suffixes=None):
    """Normalize a GitHub provider answer (or its failure) into the registry metadata shape.

    ``files`` carries ``path/bytes/sha256/blob_sha1`` for repository files at the resolved
    commit, or for release assets when ``revision`` names a release tag. ``suffixes``
    restricts repository files by extension (datasets only import data formats).
    """
    if provider is None or not callable(provider):
        return None
    try:
        info = provider(locator, revision=revision)
    except RemoteSourceError as exc:
        return {"error": exc.code, "commit": None, "license": None, "files": [], "restricted": False,
                "http_status": exc.http_status, "reason": exc.code, "release": None, "truncated": False}
    except Exception as exc:
        return {"error": type(exc).__name__, "commit": None, "license": None, "files": [], "restricted": False,
                "http_status": None, "reason": None, "release": None, "truncated": False}

    def field(obj, name, default=None):
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

    sha = field(info, "sha")
    commit = sha.lower() if isinstance(sha, str) and _HEX40.fullmatch(sha.lower()) else None
    card = field(info, "card_data") or {}
    lic = field(card, "license") if card is not None else None
    lic = lic.strip() if isinstance(lic, str) and lic.strip() else None
    if lic is None:
        lic = field(info, "license")
        lic = lic.strip() if isinstance(lic, str) and lic.strip() else None
    release = field(info, "release")
    if isinstance(release, dict) and release.get("assets") is not None:
        assets = [a for a in release["assets"] if isinstance(a, dict) and safe_repo_rel(a.get("name"))]
        files = []
        for a in assets:
            dg = a.get("digest")
            files.append({"path": a["name"], "bytes": a.get("size") if type(a.get("size")) is int else None,
                          "sha256": dg.split(":", 1)[1].lower() if isinstance(dg, str) and dg.startswith("sha256:") else None,
                          "blob_sha1": None})
        release = {"tag": release.get("tag"), "name": release.get("name"), "draft": bool(release.get("draft")),
                   "prerelease": bool(release.get("prerelease")),
                   "assets": [{"name": a["name"], "bytes": a.get("size"), "url": a.get("url"),
                               "digest": a.get("digest")} for a in assets]}
    else:
        release = None
        files = []
        for s in (field(info, "siblings") or [])[:20000]:
            name = field(s, "rfilename")
            if not safe_repo_rel(name):
                continue
            if suffixes is not None and name.rsplit(".", 1)[-1].lower() not in suffixes:
                continue
            files.append({"path": name, "bytes": field(s, "size") if type(field(s, "size")) is int else None,
                          "sha256": None,
                          "blob_sha1": (field(s, "blob_id") or "").lower() or None
                          if isinstance(field(s, "blob_id"), str) and _HEX40.fullmatch(field(s, "blob_id").lower()) else None})
    files.sort(key=lambda x: x["path"])
    return {"commit": commit, "license": lic, "files": files, "restricted": bool(field(info, "private")),
            "error": None, "http_status": None, "reason": None, "release": release,
            "truncated": bool(field(info, "truncated"))}


def load_expected_manifest(cache_root, folder, commit, *, release=False):
    """Return the pinned remote manifest an earlier acquisition stored beside the cache,
    or ``None`` when this revision was never acquired (or the marker is unreadable)."""
    path = expected_manifest_path(cache_root, folder, commit, release=release)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = body.get("files") if isinstance(body, dict) else None
    if not isinstance(files, list):
        return None
    out = []
    for entry in files:
        if isinstance(entry, dict) and safe_repo_rel(entry.get("path")):
            out.append({"path": entry["path"], "bytes": entry.get("bytes"), "sha256": entry.get("sha256"),
                        "blob_sha1": entry.get("blob_sha1"), "role": entry.get("role")})
    return out or None


def _token_from_env(*names):
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


# ---------------------------------------------------------------------------
# Hugging Face metadata
# ---------------------------------------------------------------------------

def hf_metadata_provider(asset_type, *, timeout=DEFAULT_TIMEOUT, endpoint=None):
    """Build the ``provider(locator, revision=..., files_metadata=True)`` callable used by
    the import registries, backed by ``huggingface_hub.HfApi``."""
    require(asset_type in ("model", "dataset"), "asset_type must be model or dataset")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError
    api = HfApi(endpoint=endpoint) if endpoint else HfApi()
    info_fn = api.model_info if asset_type == "model" else api.dataset_info

    def provider(locator, revision=None, files_metadata=True):
        try:
            return info_fn(locator, revision=revision or None, files_metadata=bool(files_metadata),
                           timeout=timeout)
        except RepositoryNotFoundError as exc:
            # The Hub answers 404 for unknown ids and 401 for private ones; either way the
            # caller cannot see a dataset/model under this id.
            raise RemoteSourceError("REMOTE_NOT_FOUND", "Hugging Face has no public "
                                   + asset_type + " named " + str(locator), _status(exc)) from exc
        except RevisionNotFoundError as exc:
            raise RemoteSourceError("REMOTE_NOT_FOUND", "revision not found on Hugging Face: "
                                   + str(revision), _status(exc)) from exc
        except GatedRepoError as exc:
            raise RemoteSourceError("REMOTE_RESTRICTED", "Hugging Face repository is gated; "
                                   "accept the license on the Hub and provide HF_TOKEN",
                                   _status(exc)) from exc
        except HfHubHTTPError as exc:
            code = "REMOTE_RESTRICTED" if _status(exc) in (401, 403) else "REMOTE_UNAVAILABLE"
            raise RemoteSourceError(code, "Hugging Face request failed (HTTP " + str(_status(exc)) + ")",
                                   _status(exc)) from exc
        except Exception as exc:  # network down, DNS, TLS, timeout, malformed response
            raise RemoteSourceError("REMOTE_UNAVAILABLE", "Hugging Face unreachable: " + type(exc).__name__) from exc

    return provider


def _status(exc):
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


# ---------------------------------------------------------------------------
# GitHub metadata
# ---------------------------------------------------------------------------

class _NoRedirect:
    def redirect_request(self, *args, **kwargs):
        return None


def _github_json(url, *, token=None, timeout=DEFAULT_TIMEOUT):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "xModel-Ext/0.1 asset metadata",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request(url, headers=headers)
    try:
        with build_opener(_NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read(MAX_METADATA_RESPONSE + 1)
    except HTTPError as exc:
        code = {404: "REMOTE_NOT_FOUND", 401: "REMOTE_RESTRICTED", 403: "REMOTE_RESTRICTED"}.get(exc.code, "REMOTE_UNAVAILABLE")
        raise RemoteSourceError(code, "GitHub request failed (HTTP " + str(exc.code) + ")", exc.code) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RemoteSourceError("REMOTE_UNAVAILABLE", "GitHub unreachable: " + type(exc).__name__) from exc
    require(len(raw) <= MAX_METADATA_RESPONSE, "metadata response too large")
    try:
        return json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RemoteSourceError("REMOTE_INVALID", "GitHub returned invalid metadata") from exc


def _github_owner_repo(locator):
    parts = str(locator).split("/")
    require(len(parts) == 2 and all(parts), "expected owner/repo for GitHub source")
    return quote(parts[0], safe=""), quote(parts[1], safe="")


def github_metadata_provider(*, timeout=DEFAULT_TIMEOUT):
    """``provider(locator, revision=None)`` describing a GitHub repository for a preview.

    Returns an attribute-style record compatible with the registry parsers: ``sha`` is the
    commit the revision resolves to, ``siblings`` lists repository files (``rfilename``,
    ``size``, ``blob_id``), ``card_data.license`` the detected SPDX license and ``release``
    describes release assets when ``revision`` names a release tag.
    """
    from types import SimpleNamespace

    def provider(locator, revision=None, files_metadata=False):
        owner, repo = _github_owner_repo(locator)
        base = GITHUB_API + "/repos/" + owner + "/" + repo
        token = _token_from_env("GITHUB_TOKEN", "GH_TOKEN")
        try:
            repo_info = _github_json(base, token=token, timeout=timeout)
            head = repo_info.get("default_branch") or "main"
            ref = revision or head
            if str(ref).startswith("releases/"):
                tag = str(ref)[len("releases/"):]
                rel = _github_json(base + "/releases/tags/" + quote(tag, safe=""), token=token, timeout=timeout)
                commit = (rel.get("target_commitish") or head)
                commit_info = _github_json(base + "/commits/" + quote(commit, safe=""), token=token, timeout=timeout)
                tree_sha = commit_info.get("commit", {}).get("tree", {}).get("sha")
                tree = _github_json(base + "/git/trees/" + quote(tree_sha or commit, safe="") + "?recursive=1",
                                    token=token, timeout=timeout) if tree_sha else {"tree": []}
                release = {"tag": tag, "name": rel.get("name"), "draft": bool(rel.get("draft")),
                           "prerelease": bool(rel.get("prerelease")),
                           "assets": [{"name": a.get("name"), "bytes": a.get("size"), "url": a.get("browser_download_url"),
                                       "digest": a.get("digest")} for a in (rel.get("assets") or [])]}
            else:
                commit_info = _github_json(base + "/commits/" + quote(str(ref), safe=""), token=token, timeout=timeout)
                commit = commit_info.get("sha")
                tree = _github_json(base + "/git/trees/" + quote(str(commit), safe="") + "?recursive=1",
                                    token=token, timeout=timeout)
                release = None
        except RemoteSourceError:
            raise
        except Exception as exc:
            raise RemoteSourceError("REMOTE_INVALID", "GitHub returned invalid metadata: " + type(exc).__name__) from exc
        siblings = []
        for entry in (tree.get("tree") or [])[:20000]:
            if entry.get("type") != "blob":
                continue
            path = entry.get("path")
            if not safe_repo_rel(path):
                continue
            siblings.append(SimpleNamespace(rfilename=path, size=entry.get("size"), blob_id=entry.get("sha"),
                                            lfs=None))
        siblings.sort(key=lambda s: s.rfilename)
        license_info = repo_info.get("license") or {}
        return SimpleNamespace(
            sha=commit if isinstance(commit, str) and _HEX40.fullmatch(commit) else None,
            siblings=siblings, gated=False, private=bool(repo_info.get("private")),
            card_data={"license": license_info.get("spdx_id")} if license_info.get("spdx_id") else {},
            tags=[], release=release, truncated=bool(tree.get("truncated")))

    return provider


# ---------------------------------------------------------------------------
# Fetchers (invoked only by AssetAcquirer after explicit confirmation)
# ---------------------------------------------------------------------------

class HfSnapshotFetcher:
    """Download the listed files of one pinned Hugging Face revision into ``cache_root``.

    Uses ``huggingface_hub.hf_hub_download`` file by file: exact paths (no glob patterns),
    a byte budget enforced before every file, and resume of ``.incomplete`` files and LFS
    digest verification provided by the Hub library. The result lands in the standard Hub
    layout (``<cache>/models--org--repo/snapshots/<sha>``), which the import registries
    already recognise as a local cache, so acquisition and the pre-existing "found in
    cache" preview path share one directory contract.
    """

    kind = "huggingface"

    def __init__(self, *, max_bytes, endpoint=None, token=None):
        require(type(max_bytes) is int and max_bytes > 0, "max_bytes must be a positive integer")
        self.max_bytes = max_bytes
        self.endpoint = endpoint
        # None lets the hub read HF_TOKEN from the environment when present and stay
        # anonymous otherwise (token=True would *require* a token in huggingface_hub 2.x).
        self.token = token

    def __call__(self, *, asset_type, locator, commit, cache_root, paths=None, expected=None, progress=None):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
        require(_HEX40.fullmatch(str(commit)), "fetch requires an exact 40-hex revision")
        folder = Path(cache_root) / hf_cache_folder(asset_type, locator)
        exp = {e.get("path"): e for e in (expected or [])}
        budget = self.max_bytes
        done = 0
        transferred = 0
        snapshot = folder / "snapshots" / commit
        try:
            for rel in paths or []:
                require(safe_repo_rel(rel), "unsafe repository path")
                size = (exp.get(rel) or {}).get("bytes")
                if type(size) is int:
                    budget -= size
                    if budget < 0:
                        raise RemoteSourceError("BUDGET_EXCEEDED", "files exceed the acquisition budget")
                # A file already present in this exact snapshot is a cache hit: the Hub client
                # skips the network and it is not counted as transferred.
                cache_hit = (snapshot / rel).exists()
                got = Path(hf_hub_download(locator, rel, repo_type=asset_type, revision=commit,
                                           cache_dir=str(cache_root), endpoint=self.endpoint, token=self.token,
                                           etag_timeout=15))
                done += 1
                if not cache_hit:
                    transferred += got.stat().st_size
                if progress is not None:
                    progress(done, transferred)
        except GatedRepoError as exc:
            raise RemoteSourceError("REMOTE_RESTRICTED", "Hugging Face repository is gated", _status(exc)) from exc
        except RepositoryNotFoundError as exc:
            raise RemoteSourceError("REMOTE_NOT_FOUND", "Hugging Face repository or file not found", _status(exc)) from exc
        except RemoteSourceError:
            raise
        except HfHubHTTPError as exc:
            raise RemoteSourceError("REMOTE_UNAVAILABLE", "Hugging Face transfer failed (HTTP "
                                   + str(_status(exc)) + ")", _status(exc)) from exc
        except Exception as exc:
            raise RemoteSourceError("TRANSFER_FAILED", "Hugging Face transfer failed: " + type(exc).__name__) from exc
        snapshot = snapshot.resolve()
        require(snapshot.is_dir(), "Hugging Face client did not produce the expected snapshot directory")
        return {"snapshot_path": str(snapshot), "bytes_transferred": transferred,
                "tree_bytes": _tree_bytes(folder), "files_downloaded": done}


class _BudgetRedirect:  # keep build_opener signature stable; redirects are followed only on GitHub hosts
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        from urllib.parse import urlsplit
        host = (urlsplit(newurl).hostname or "").lower()
        if host not in GITHUB_HOSTS:
            raise RemoteSourceError("TRANSFER_FAILED", "redirect left GitHub hosts")
        return Request(newurl, headers=req.headers)


def _download_to(url, dest, *, budget, token=None, timeout=30.0, expected_bytes=None):
    """Stream one HTTP object into ``dest`` atomically; never exceed ``budget`` remaining bytes."""
    headers = {"User-Agent": "xModel-Ext/0.1 asset fetch"}
    if token:
        headers["Authorization"] = "Bearer " + token
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".incomplete")
    h = hashlib.sha256()
    written = 0
    request = Request(url, headers=headers)
    try:
        with build_opener(_BudgetRedirect).open(request, timeout=timeout) as response, open(partial, "wb") as out:
            length = response.headers.get("Content-Length")
            if expected_bytes is None and length and length.isdigit():
                expected_bytes = int(length)
            if expected_bytes is not None and expected_bytes > budget:
                raise RemoteSourceError("BUDGET_EXCEEDED", "file exceeds the remaining acquisition budget")
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                written += len(block)
                if written > budget:
                    raise RemoteSourceError("BUDGET_EXCEEDED", "file exceeds the remaining acquisition budget")
                h.update(block)
                out.write(block)
    except RemoteSourceError:
        _discard(partial)
        raise
    except HTTPError as exc:
        _discard(partial)
        raise RemoteSourceError("TRANSFER_FAILED", "download failed (HTTP " + str(exc.code) + ")", exc.code) from exc
    except (URLError, TimeoutError, OSError) as exc:
        # A partial body stays as .incomplete so the registry flags INCOMPLETE_TRANSFER and
        # a later acquisition can replace it; nothing half-written is ever published.
        raise RemoteSourceError("TRANSFER_FAILED", "download interrupted: " + type(exc).__name__) from exc
    if expected_bytes is not None and written != expected_bytes:
        _discard(partial)
        raise RemoteSourceError("TRANSFER_FAILED", "transfer truncated: got " + str(written) + " of "
                               + str(expected_bytes) + " bytes")
    os.replace(partial, dest)
    return {"bytes": written, "sha256": h.hexdigest()}


def _discard(path):
    try:
        path.unlink()
    except OSError:
        pass


def _tree_bytes(folder):
    total = 0
    if not Path(folder).is_dir():
        return 0
    for dirpath, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


class GithubFetcher:
    """Fetch repository files or release assets of one pinned GitHub commit into ``cache_root``.

    Layout: ``<cache>/github--owner--repo/snapshots/<commit>/<path>`` for repository files
    and ``<cache>/github--owner--repo/releases/<commit>/<asset>`` for release assets.
    """

    kind = "github"

    def __init__(self, *, max_bytes, timeout=30.0):
        require(type(max_bytes) is int and max_bytes > 0, "max_bytes must be a positive integer")
        self.max_bytes = max_bytes
        self.timeout = timeout

    def __call__(self, *, locator, commit, cache_root, paths=None, release=None, expected=None):
        require(_HEX40.fullmatch(str(commit)), "fetch requires an exact 40-hex commit")
        owner, repo = _github_owner_repo(locator)
        folder = cache_root / github_cache_folder(locator)
        token = _token_from_env("GITHUB_TOKEN", "GH_TOKEN")
        expected = {e["path"]: e for e in (expected or [])}
        budget = self.max_bytes
        files = []
        if release:
            target = folder / "releases" / commit
            base = "https://github.com/" + owner + "/" + repo
            for asset in (release.get("assets") or []):
                name = asset.get("name")
                require(safe_repo_rel(name), "unsafe release asset name")
                url = asset.get("url") or base + "/releases/download/" + quote(release["tag"], safe="") + "/" + quote(name, safe="")
                require(str(url).startswith(("https://github.com/", "https://release-assets.githubusercontent.com/")),
                        "release asset URL left GitHub")
                exp = expected.get(name)
                budget -= asset.get("bytes") or 0
                if budget < 0:
                    raise RemoteSourceError("BUDGET_EXCEEDED", "release assets exceed the acquisition budget")
                got = _download_to(url, target / name, budget=budget, token=token, timeout=self.timeout,
                                   expected_bytes=asset.get("bytes"))
                budget -= got["bytes"] - (asset.get("bytes") or 0)
                files.append({"path": name, "bytes": got["bytes"], "sha256": got["sha256"],
                              "blob_sha1": (exp or {}).get("blob_sha1"), "source": "release"})
            return {"snapshot_path": str((target / files[0]["path"]).parent if files else target),
                    "bytes_transferred": sum(f["bytes"] for f in files), "tree_bytes": _tree_bytes(folder), "files": files}
        target = folder / "snapshots" / commit
        for rel in paths or []:
            require(safe_repo_rel(rel), "unsafe repository path")
            exp = expected.get(rel) or {}
            size = exp.get("bytes")
            if type(size) is int:
                budget -= size
                if budget < 0:
                    raise RemoteSourceError("BUDGET_EXCEEDED", "repository files exceed the acquisition budget")
            url = GITHUB_RAW + "/" + owner + "/" + repo + "/" + commit + "/" + quote(rel, safe="/")
            got = _download_to(url, target / rel, budget=budget, token=token, timeout=self.timeout,
                               expected_bytes=size)
            budget -= got["bytes"] - (size if type(size) is int else 0)
            files.append({"path": rel, "bytes": got["bytes"], "sha256": got["sha256"],
                          "blob_sha1": exp.get("blob_sha1"), "source": "repository"})
        return {"snapshot_path": str(target), "bytes_transferred": sum(f["bytes"] for f in files),
                "tree_bytes": _tree_bytes(folder), "files": files}
