#!/usr/bin/env python3
"""Strict R47 A100 handoff validation for R48C01.

Two artifact generations are supported:

* legacy synthetic handoff documents (`schema` absent) used by early unit
  fixtures: final.json carries its own status/result-SHA and structured skip
  records;
* the real R47.20 artifacts (A97-A100).  Those historical files are read-only:
  final.json has no top-level status/result SHA and A97-A99 carry only
  status+note.  A restricted adapter derives structured skip evidence from the
  original final.json, the real G19 decision in a93_96/selection.json and the
  digests of the members inside the six stage ZIPs.  The result commit is bound
  by an independent handoff manifest (never by editing final.json, which would
  create a commit-SHA self-reference cycle).

Remote verification always uses real GitHub reads (git ls-remote / GitHub API
through `gh api`).  A boolean "remote_ok" proof is rejected.  When the GPU host
cannot reach GitHub directly, the orchestrator-side manifest carries concrete
GitHub evidence: branch head SHA, commit/tree SHA, final.json git blob OID,
final.json SHA-256 and archive digests, all cross-checked against the local
bytes.  Any network failure on the checker still keeps an unbound handoff
BLOCKED; it never fails open.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import common as C

EXPECTED_TASKS = [f"A{i}" for i in range(77, 101)]
EXPECTED_STAGES = ("a77_80", "a81_84", "a85_88", "a89_92", "a93_96", "a97_100")
LEGAL_SKIPS = {**{f"A{i}": "G16" for i in range(85, 89)},
               **{f"A{i}": "G19" for i in range(97, 100)}}
DEFAULT_RESULT_REF = "refs/heads/docs/hy-mt3-r47-results"
DEFAULT_REPO = "kaicreator-mm/xModel-Ext"
DEFAULT_FINAL_REL_PATH = "docs/research/hy-mt3-r47-20/final.json"
MANIFEST_SCHEMA = "hy-mt3-r48-a100-handoff-manifest-v1"
GITHUB_API_TRANSPORT = "github-api-gh"

# Closed G19 decision strings observed in real R47 artifacts (structured field
# `G19.decision` in a93_96/selection.json).  Note text in final.json is never
# sufficient to authorise a skip.
G19_CLOSED_DECISIONS = {
    "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED",
    "NO_QUALIFIED_CANDIDATE",
    "NO_DEPLOYMENT",
    "G19_CLOSED",
    "CLOSED",
    "NOT_PASSED",
}


# --------------------------------------------------------------------------- hashing / helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    """Git object id for a blob with these exact bytes (SHA-1 repository format)."""
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- remote checks
def verify_remote_result_sha(sha, ref=DEFAULT_RESULT_REF):
    """Legacy git ls-remote verification; network failure is never a pass."""
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "https://github.com/kaicreator-mm/xModel-Ext.git", ref],
            capture_output=True, text=True, timeout=45)
        fields = proc.stdout.strip().split()
        remote_sha = fields[0] if fields else None
        return {"ok": proc.returncode == 0 and remote_sha == sha, "remote_sha": remote_sha,
                "ref": ref, "transport": "git-ls-remote",
                "error": None if proc.returncode == 0 else (proc.stderr[-500:] or f"ls-remote exit {proc.returncode}")}
    except Exception as exc:
        return {"ok": False, "remote_sha": None, "ref": ref, "transport": "git-ls-remote",
                "error": str(exc)}


def _gh_binary():
    return shutil.which("gh") or ("/usr/local/bin/gh" if Path("/usr/local/bin/gh").is_file() else None)


def gh_api_get(api_path, timeout=45, attempts=3):
    """Real GitHub API read via gh CLI with bounded transport retries."""
    gh = _gh_binary()
    if not gh:
        return False, None, "gh-not-found", b""
    last_err = None
    for attempt in range(max(1, attempts)):
        try:
            proc = subprocess.run([gh, "api", api_path], capture_output=True, timeout=timeout)
        except Exception as exc:
            last_err = str(exc)
        else:
            if proc.returncode == 0:
                raw = proc.stdout or b""
                try:
                    return True, json.loads(raw.decode("utf-8")), None, raw
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    last_err = f"invalid gh api json: {exc}"
            else:
                last_err = (proc.stderr or proc.stdout or b"").decode("utf-8", "replace")[-600:]
                if not last_err:
                    last_err = f"gh api exit {proc.returncode}"
        if attempt + 1 < attempts:
            time.sleep(0.5 * (attempt + 1))
    return False, None, last_err, b""


def verify_remote_via_github_api(repo, ref, sha, final_rel_path, local_final_sha256,
                                 local_size, local_git_blob_oid, *, gh_get=None):
    """Verify branch head, commit/tree, final.json blob content via real GitHub reads.

    Returns concrete evidence fields (no boolean-only proof).  `mismatch` is True
    only when GitHub answered but disagreed with the expected binding; transport
    failures have `mismatch=False` and a non-empty `error`.
    """
    getter = gh_get or gh_api_get
    branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
    base = {"transport": GITHUB_API_TRANSPORT, "repo": repo, "ref": ref, "expected_sha": sha,
            "final_path": final_rel_path, "observed_at_utc": C.now_utc()}
    ok, ref_doc, err, _ = getter(f"repos/{repo}/git/ref/heads/{branch}")
    if not ok:
        return {**base, "ok": False, "mismatch": False, "error": "git-ref: " + str(err)}
    head_sha = None
    if isinstance(ref_doc, dict):
        obj = ref_doc.get("object")
        if isinstance(obj, dict):
            head_sha = obj.get("sha")
    if head_sha != sha:
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "error": f"branch head {head_sha} != expected {sha}"}
    ok, commit_doc, err, _ = getter(f"repos/{repo}/git/commits/{sha}")
    if not ok:
        return {**base, "ok": False, "mismatch": False, "remote_sha": head_sha,
                "error": "commit: " + str(err)}
    tree_sha = (((commit_doc or {}).get("tree") or {}).get("sha"))
    if not isinstance(tree_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", tree_sha):
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "error": "commit tree sha missing"}
    ok, tree_doc, err, _ = getter(f"repos/{repo}/git/trees/{tree_sha}?recursive=1")
    if not ok:
        return {**base, "ok": False, "mismatch": False, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha, "error": "tree: " + str(err)}
    entry = None
    for item in (tree_doc or {}).get("tree", []) or []:
        if isinstance(item, dict) and item.get("path") == final_rel_path:
            entry = item
            break
    if not isinstance(entry, dict) or entry.get("type") != "blob":
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha,
                "error": f"final path {final_rel_path} missing from commit tree"}
    blob_oid = entry.get("sha")
    blob_size = entry.get("size")
    if blob_oid != local_git_blob_oid:
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha,
                "final_git_blob_oid": blob_oid, "final_git_blob_size": blob_size,
                "error": f"remote final.json blob {blob_oid} != local git blob {local_git_blob_oid}"}
    ok, blob_doc, err, _ = getter(f"repos/{repo}/git/blobs/{blob_oid}")
    if not ok:
        return {**base, "ok": False, "mismatch": False, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha,
                "final_git_blob_oid": blob_oid, "final_git_blob_size": blob_size,
                "error": "blob: " + str(err)}
    try:
        content = base64.b64decode((blob_doc or {}).get("content", ""), validate=False)
    except Exception as exc:
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha,
                "final_git_blob_oid": blob_oid, "error": f"blob decode: {exc}"}
    remote_sha256 = sha256_bytes(content)
    commit_info = commit_doc or {}
    commit_meta = commit_info.get("commit") or commit_info
    date = ((commit_meta.get("author") or {}).get("date")
            if isinstance(commit_meta, dict) else None) or commit_info.get("author_date")
    message = commit_meta.get("message") if isinstance(commit_meta, dict) else None
    if remote_sha256 != local_final_sha256 or len(content) != local_size:
        return {**base, "ok": False, "mismatch": True, "remote_sha": head_sha,
                "commit_sha": sha, "commit_tree_sha": tree_sha,
                "final_git_blob_oid": blob_oid, "final_git_blob_size": blob_size,
                "final_sha256": remote_sha256,
                "error": f"remote final.json sha256 {remote_sha256} != local {local_final_sha256}"}
    return {
        **base, "ok": True, "mismatch": False, "error": None,
        "remote_sha": head_sha, "commit_sha": sha, "commit_tree_sha": tree_sha,
        "commit_date": date, "commit_message_sha256": sha256_bytes(str(message or "").encode("utf-8")),
        "final_path": final_rel_path, "final_git_blob_oid": blob_oid,
        "final_git_blob_size": blob_size, "final_sha256": remote_sha256,
    }


# --------------------------------------------------------------------------- final / skip parsing
def _nodes(final, problems):
    raw = final.get("nodes", final.get("node_statuses"))
    out = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("task") in EXPECTED_TASKS:
                task = item["task"]
                if task in out:
                    problems.append(task + ":duplicate_in_final")
                out[task] = item
    elif isinstance(raw, dict):
        for task, item in raw.items():
            if task not in EXPECTED_TASKS:
                continue
            if isinstance(item, str):
                out[task] = {"task": task, "status": item}
            elif isinstance(item, dict):
                out[task] = {"task": task, **item}
    return out


def _g19_closed_flags(doc):
    """Return (closed, detail) from structured G19 fields (ignoring free-text note)."""
    if not isinstance(doc, dict):
        return False, "invalid_document"
    g19 = doc.get("G19")
    if isinstance(g19, dict):
        for key in ("passes", "qualified", "deploy", "allowed"):
            if key in g19 and g19[key] is not False:
                return False, f"G19_{key}_not_false"
    elif isinstance(g19, list):
        if any(not isinstance(x, dict) or x.get("passes") is not False for x in g19):
            return False, "G19_passes_not_false"
    deployment = doc.get("deployment")
    if isinstance(deployment, dict) and "allowed" in deployment and deployment["allowed"] is not False:
        return False, "deployment_allowed_not_false"
    candidates = doc.get("candidates")
    if isinstance(candidates, list) and candidates:
        return False, "candidates_not_empty"
    for key in ("selected_candidate", "qualified_candidates", "candidate"):
        if key in doc and doc.get(key) not in (None, [], {}):
            return False, f"{key}_present"
    decision = doc.get("decision")
    if isinstance(decision, str) and decision.strip():
        if decision.strip() in G19_CLOSED_DECISIONS or decision.strip().upper().startswith("NO_"):
            return True, decision.strip()
        return False, "decision_not_closed"
    if isinstance(g19, dict) and any(k in g19 for k in ("passes", "qualified", "deploy", "allowed")):
        return True, "structured_G19_closed"
    return False, "decision_missing"


def _structured_real_g19_closed(doc):
    """Strict reader for the real R47.19 selection.json shape.

    Requires the structured `gate` and `decision` fields and an explicit empty
    `candidates` list; note prose is never consulted.
    """
    if not isinstance(doc, dict):
        return False, "invalid_document"
    if doc.get("gate") != "G19":
        return False, "gate_field_mismatch"
    decision = doc.get("decision")
    if not isinstance(decision, str):
        return False, "decision_missing"
    decision = decision.strip()
    if not (decision in G19_CLOSED_DECISIONS or decision.upper().startswith("NO_")):
        return False, "decision_not_closed"
    if "candidates" not in doc or not isinstance(doc.get("candidates"), list):
        return False, "candidates_missing"
    if doc["candidates"]:
        return False, "candidates_not_empty"
    if "frozen_candidate_source" in doc:
        fcs = str(doc.get("frozen_candidate_source") or "").upper()
        if "NONE" not in fcs:
            return False, "frozen_candidate_source_not_none"
    closed, detail = _g19_closed_flags(doc)
    if not closed:
        return False, detail
    return True, decision


def _gate_allows_skip(gate, doc):
    if gate == "G16":
        if not isinstance(doc, dict):
            return False
        selected = doc.get("selected")
        decisions = doc.get("G16")
        if isinstance(decisions, list) and decisions:
            if any(isinstance(x, dict) and x.get("passes") is not False for x in decisions):
                return False
        elif isinstance(decisions, dict) and decisions:
            for key in ("passes", "qualified", "deploy", "allowed"):
                if key in decisions and decisions[key] is not False:
                    return False
        if selected not in (None, []):
            return False
        if str(doc.get("decision", "")).upper() in {"SITE_FOUND", "INTERVENTION_FOUND", "PASS"}:
            return False
        return True
    if gate == "G19":
        return _g19_closed_flags(doc)[0]
    return False


def _find_member(member_digests, filename):
    matches = [(name, digest) for name, digest in (member_digests or {}).items()
               if name == filename or name.endswith("/" + filename)]
    return matches[0] if len(matches) == 1 else None


def _zip_member_digests(zip_path):
    """Return {member_path: sha256} after CRC/duplicate checks."""
    with zipfile.ZipFile(zip_path) as zf:
        if zf.testzip() is not None:
            raise ValueError("zip_crc_error")
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate_zip_member")
        digests = {}
        for name in names:
            if name.endswith("/"):
                continue
            digests[name] = sha256_bytes(zf.read(name))
    return digests


def _derive_skip_evidence(task, root, final, archives_by_stage, problems):
    """Restricted R47 real-artifact adapter for SKIPPED nodes lacking gate/evidence.

    Only A97-A99 (G19) are derived from real artifacts: the original
    a93_96/selection.json must carry the structured closed decision, the local
    file must match the verified ZIP member digest, and final.json's top-level
    gates/verdict must agree.  The original files are never modified.
    """
    gate = LEGAL_SKIPS.get(task)
    if gate != "G19":
        problems.append(f"{task}:illegal_skip_gate:{gate}")
        return None
    selection_path = Path(root) / "a93_96" / "selection.json"
    archive = archives_by_stage.get("a93_96") or {}
    member_digests = archive.get("member_digests") or {}
    member = _find_member(member_digests, "selection.json")
    if member is None:
        problems.append(f"{task}:skip_evidence_artifact_missing")
        return None
    member_name, member_sha = member
    if not selection_path.is_file():
        problems.append(f"{task}:skip_evidence_artifact_missing")
        return None
    local_sha = _sha256_file(selection_path)
    if local_sha != member_sha:
        problems.append(f"{task}:skip_evidence_sha_mismatch")
        return None
    try:
        doc = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        problems.append(f"{task}:skip_evidence_invalid_json")
        return None
    closed, detail = _structured_real_g19_closed(doc)
    if not closed:
        problems.append(f"{task}:skip_gate_decision_mismatch")
        return None
    decision = detail
    # Cross-check the structured final.json fields (not the per-node note).
    gates = final.get("gates")
    if isinstance(gates, dict) and "G19" in gates:
        g19_final = gates.get("G19")
        if isinstance(g19_final, str):
            if g19_final.strip() != decision:
                problems.append(f"{task}:skip_gate_decision_mismatch")
                return None
        elif isinstance(g19_final, dict):
            if not _g19_closed_flags({"G19": g19_final})[0]:
                problems.append(f"{task}:skip_gate_decision_mismatch")
                return None
    verdict = final.get("verdict")
    if isinstance(verdict, dict):
        product = verdict.get("product")
        if isinstance(product, str) and product.strip() and product.strip() != decision:
            problems.append(f"{task}:skip_gate_decision_mismatch")
            return None
    reason = f"G19 structured decision: {decision}"
    return {
        "task": task, "status": "SKIPPED", "gate": "G19", "reason": reason,
        "evidence": {
            "artifact": str(selection_path), "sha256": member_sha,
            "source": "r47_real_artifact_adapter",
            "decision_field": "G19.decision", "decision": decision,
            "zip_member": member_name, "zip_member_sha256": member_sha,
        },
        "derived_by_adapter": True,
    }


def _validate_skip(task, record, root, archives_by_stage, problems):
    gate = LEGAL_SKIPS.get(task)
    if record.get("gate") != gate:
        problems.append(f"{task}:illegal_skip_gate:{record.get('gate')}")
        return
    if not str(record.get("reason", "")).strip():
        problems.append(f"{task}:skip_reason_missing")
    evidence = record.get("evidence")
    if not isinstance(evidence, dict):
        problems.append(f"{task}:skip_evidence_missing")
        return
    stage, filename = ("a81_84", "sites.json") if gate == "G16" else ("a93_96", "selection.json")
    expected_path = Path(root) / stage / filename
    artifact = evidence.get("artifact")
    expected_sha = evidence.get("sha256")
    if not isinstance(artifact, (str, Path)) or Path(artifact).resolve() != expected_path.resolve():
        problems.append(f"{task}:skip_evidence_path_mismatch")
        return
    if not re.fullmatch(r"[0-9a-f]{64}", str(expected_sha or "")):
        problems.append(f"{task}:skip_evidence_missing")
        return
    if not expected_path.is_file():
        problems.append(f"{task}:skip_evidence_artifact_missing")
        return
    if _sha256_file(expected_path) != expected_sha:
        problems.append(f"{task}:skip_evidence_sha_mismatch")
        return
    try:
        doc = json.loads(expected_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        problems.append(f"{task}:skip_evidence_invalid_json")
        return
    if evidence.get("source") == "r47_real_artifact_adapter":
        closed, _ = _structured_real_g19_closed(doc)
        if not closed:
            problems.append(f"{task}:skip_gate_decision_mismatch")
            return
    elif not _gate_allows_skip(gate, doc):
        problems.append(f"{task}:skip_gate_decision_mismatch")
        return
    archive = archives_by_stage.get(stage) or {}
    archive_path = archive.get("path")
    if not archive.get("zip_readback_ok") or not isinstance(archive_path, (str, Path)):
        problems.append(f"{task}:skip_archive_missing")
        return
    ap = Path(archive_path)
    if not ap.is_absolute():
        ap = Path(root) / ap
    try:
        with zipfile.ZipFile(ap) as zf:
            members = [n for n in zf.namelist() if n.endswith("/" + filename)]
            if len(members) != 1 or sha256_bytes(zf.read(members[0])) != expected_sha:
                problems.append(f"{task}:skip_archive_member_mismatch")
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        problems.append(f"{task}:skip_archive_read_error:{exc}")


def _receipt_conflicts(root, nodes):
    conflicts = []
    for stage in EXPECTED_STAGES:
        path = Path(root) / stage / "progress.jsonl"
        if not path.is_file():
            continue
        latest = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("task") in EXPECTED_TASKS and rec.get("status"):
                latest[rec["task"]] = rec["status"]
        for task, status in latest.items():
            if task in nodes and nodes[task].get("status") != status:
                conflicts.append(f"{task}:receipt_mismatch:{status}")
    return conflicts


def _verify_archive(record, root, final_path, problems, *, manifest_members=None):
    stage = record.get("stage")
    raw_path = record.get("path")
    if isinstance(raw_path, (str, Path)) and raw_path:
        _raw = Path(raw_path)
        path = _raw if _raw.is_absolute() else (Path(root) / _raw)
    else:
        path = Path("<invalid>")
    out = {"stage": stage, "path": str(raw_path), "exists": path.is_file(),
           "sha256": record.get("sha256"), "zip_readback_ok": False}
    prefix = f"archive:{stage}"
    if not isinstance(raw_path, (str, Path)) or not raw_path:
        problems.append(prefix + ":invalid_path")
        return out
    if stage not in EXPECTED_STAGES:
        problems.append(prefix + ":unknown_stage")
        return out
    if not path.is_file():
        problems.append(prefix + ":missing")
        return out
    try:
        path.resolve().relative_to((Path(root) / stage).resolve())
    except ValueError:
        problems.append(prefix + ":path_outside_stage")
        return out
    actual_sha = _sha256_file(path)
    out["actual_sha256"] = actual_sha
    if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256") or "")):
        problems.append(prefix + ":sha256_missing")
        return out
    if actual_sha != record["sha256"]:
        problems.append(prefix + ":archive_sha256_mismatch")
        return out
    if record.get("size") is not None and int(record["size"]) != path.stat().st_size:
        problems.append(prefix + ":archive_size_mismatch")
        return out
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                problems.append(prefix + ":zip_crc_error")
                return out
            names = zf.namelist()
            if len(names) != len(set(names)):
                problems.append(prefix + ":duplicate_zip_member")
                return out
            sums_names = [n for n in names if n.endswith("/SHA256SUMS")]
            if len(sums_names) != 1:
                problems.append(prefix + ":SHA256SUMS_missing")
                return out
            sums_name = sums_names[0]
            base = sums_name[:-len("/SHA256SUMS")]
            checked = 0
            listed_members = set()
            for line in zf.read(sums_name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                digest, name = line.split(None, 1)
                name = name.strip().lstrip("./")
                member = f"{base}/{name}"
                if member not in names or sha256_bytes(zf.read(member)) != digest:
                    problems.append(prefix + ":member_sha256_mismatch:" + name)
                    return out
                listed_members.add(member)
                checked += 1
            if not checked:
                problems.append(prefix + ":empty_checksum_manifest")
                return out
            archive_members = {n for n in names if not n.endswith("/")}
            if archive_members != listed_members | {sums_name}:
                problems.append(prefix + ":checksum_coverage_mismatch")
                return out
            member_digests = {n: sha256_bytes(zf.read(n)) for n in sorted(archive_members)}
            out["member_digests"] = member_digests
            out["members_verified"] = checked
            if manifest_members is not None:
                recorded = dict(manifest_members)
                # The manifest must bind every non-directory member; missing or
                # extra entries are rejected (no unbound payload).
                if set(recorded) != set(member_digests):
                    problems.append(prefix + ":member_manifest_coverage_mismatch")
                    return out
                for name, digest in sorted(recorded.items()):
                    if str(digest) != member_digests[name]:
                        problems.append(prefix + ":member_digest_mismatch:" + name)
                        return out
            if stage == "a97_100":
                final_members = [n for n in names if n.endswith("/final.json")]
                if len(final_members) != 1:
                    problems.append(prefix + ":final_json_not_archived")
                    return out
                if sha256_bytes(zf.read(final_members[0])) != _sha256_file(final_path):
                    problems.append(prefix + ":archive_final_sha256_mismatch")
                    return out
                out["final_member"] = final_members[0]
            out["zip_readback_ok"] = True
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        problems.append(prefix + ":zip_readback_error:" + str(exc))
    return out


# --------------------------------------------------------------------------- legacy validator
def _validate_legacy_handoff(ready, root, remote_verifier=None):
    root = Path(root)
    problems = []
    final_path = root / "a97_100" / "final.json"
    final = None
    nodes = {}
    skip_records = {}
    archives_out = []
    remote = {"ok": False}
    ready_ok = isinstance(ready, dict) and ready.get("status") == "DONE"
    if not ready_ok:
        problems.append("ready_not_done")
    ready = ready if isinstance(ready, dict) else {}
    sha = ready.get("r47_result_sha")
    result_ref = ready.get("r47_result_ref", DEFAULT_RESULT_REF)
    if result_ref != DEFAULT_RESULT_REF:
        problems.append("remote_ref_mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(sha or "")):
        problems.append("remote_sha_missing")
    else:
        remote = (remote_verifier(sha, result_ref) if remote_verifier is not None
                  else verify_remote_result_sha(sha, result_ref))
        if not remote.get("ok"):
            problems.append("remote_sha_mismatch")
    raw_final_path = ready.get("final_json_path", str(final_path))
    if not isinstance(raw_final_path, (str, Path)):
        problems.append("final_json_path_invalid")
        raw_final_path = str(final_path)
    supplied_final = Path(raw_final_path)
    if supplied_final.resolve() != final_path.resolve():
        problems.append("final_json_path_mismatch")
    if not final_path.is_file():
        problems.append("final_json_missing")
    else:
        try:
            final = json.loads(final_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            problems.append("final_json_invalid")
        expected_final_sha = ready.get("final_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(expected_final_sha or "")):
            problems.append("final_sha256_missing")
        elif _sha256_file(final_path) != expected_final_sha:
            problems.append("final_sha256_mismatch")
    if isinstance(final, dict):
        if final.get("status") != "DONE":
            problems.append("final_not_done")
        if final.get("r47_result_sha", final.get("result_commit")) != sha:
            problems.append("final_result_sha_mismatch")
        nodes = _nodes(final, problems)
        for task in EXPECTED_TASKS:
            record = nodes.get(task)
            if record is None:
                problems.append(task + ":missing_from_final")
                continue
            status = record.get("status")
            if status == "SKIPPED":
                skip_records[task] = record
            elif status != "DONE":
                problems.append(f"{task}:non_terminal:{status}")
        if nodes.get("A100", {}).get("status") != "DONE":
            problems.append("A100:not_done")
        problems.extend(_receipt_conflicts(root, nodes))
    archives = ready.get("archives")
    if not isinstance(archives, list) or not archives:
        problems.append("archives_missing")
        archives = []
    by_stage = {}
    for record in archives:
        if not isinstance(record, dict):
            problems.append("archive_record_invalid")
            continue
        stage = record.get("stage")
        if stage in by_stage:
            problems.append(f"archive:{stage}:duplicate")
            continue
        by_stage[stage] = record
        archives_out.append(_verify_archive(record, root, final_path, problems))
    for stage in EXPECTED_STAGES:
        if stage not in by_stage:
            problems.append(f"archive:{stage}:missing")
    archive_results_by_stage = {a["stage"]: a for a in archives_out}
    for task, record in skip_records.items():
        _validate_skip(task, record, root, archive_results_by_stage, problems)
    reconciled = sum(nodes.get(t, {}).get("status") in {"DONE", "SKIPPED"} for t in EXPECTED_TASKS)
    transient_remote_failure = bool(remote.get("error") and not remote.get("ok"))
    status = ("BLOCKED" if not ready_ok or transient_remote_failure else
              "DONE" if not problems and reconciled == 24 else
              "BLOCKED" if final is None else "FAILED")
    return {
        "schema": "hy-mt3-r48-handoff-v2", "task": "R48C01", "status": status,
        "r47_result_sha": sha, "r47_result_ref": result_ref,
        "remote_verification": remote, "final_json": str(final_path),
        "final_sha256": _sha256_file(final_path) if final_path.is_file() else None,
        "nodes_expected": 24, "nodes_reconciled": reconciled,
        "node_statuses": {t: nodes.get(t, {}).get("status") for t in EXPECTED_TASKS},
        "archives": archives_out,
        "archive_summary_sha256": C.sha256_obj([{"stage": a["stage"], "sha256": a["sha256"]} for a in archives_out]),
        "problems": problems, "time_utc": C.now_utc(),
    }


# --------------------------------------------------------------------------- real-artifact adapter + manifest validator
def adapt_real_r47_final(final, root, archives_by_stage, problems):
    """Adapt the real R47.20 final.json shape without modifying the source file.

    Returns a normalized copy where A97-A99 carry derived structured skip
    records (gate/reason/evidence) when the original omitted them.  The raw
    node note is never used as evidence.
    """
    if not isinstance(final, dict):
        problems.append("final_json_invalid")
        return None, {}
    if final.get("task") != "A100":
        problems.append("final_task_mismatch")
    if not str(final.get("round", "")).startswith("R47"):
        problems.append("final_round_missing")
    nodes = _nodes(final, problems)
    normalized = {}
    derived = []
    for task in EXPECTED_TASKS:
        record = nodes.get(task)
        if record is None:
            problems.append(task + ":missing_from_final")
            continue
        rec = dict(record)
        status = rec.get("status")
        if status == "SKIPPED":
            if not rec.get("gate") or not isinstance(rec.get("evidence"), dict):
                derived_rec = _derive_skip_evidence(task, root, final, archives_by_stage, problems)
                if derived_rec is None:
                    rec.setdefault("gate", LEGAL_SKIPS.get(task))
                else:
                    rec = derived_rec
                    derived.append(task)
            elif rec.get("gate") != LEGAL_SKIPS.get(task):
                problems.append(f"{task}:illegal_skip_gate:{rec.get('gate')}")
        elif status != "DONE":
            problems.append(f"{task}:non_terminal:{status}")
        normalized[task] = rec
    if normalized.get("A100", {}).get("status") != "DONE":
        problems.append("A100:not_done")
    problems.extend(_receipt_conflicts(root, normalized))
    for task, rec in normalized.items():
        if rec.get("status") == "SKIPPED":
            _validate_skip(task, rec, root, archives_by_stage, problems)
    view = dict(final)
    view["nodes"] = normalized
    view["adapter"] = {
        "mode": "r47-real-artifact-v1",
        "raw_final_task": final.get("task"), "raw_final_round": final.get("round"),
        "derived_skips": sorted(derived),
        "source_files_modified": False,
        "note_policy": "final.json per-node note is never used as skip evidence",
    }
    return view, normalized


def _manifest_problems(manifest, final_path, final_bytes):
    problems = []
    if manifest.get("task") != "A100":
        problems.append("manifest_task_mismatch")
    ref = manifest.get("r47_result_ref")
    if ref != DEFAULT_RESULT_REF:
        problems.append("remote_ref_mismatch")
    sha = manifest.get("r47_result_sha")
    if not re.fullmatch(r"[0-9a-f]{40}", str(sha or "")):
        problems.append("remote_sha_missing")
    final_info = manifest.get("final_json")
    if not isinstance(final_info, dict):
        problems.append("manifest_final_json_missing")
        final_info = {}
    raw_path = final_info.get("path")
    if not isinstance(raw_path, (str, Path)) or not raw_path:
        problems.append("final_json_path_invalid")
    else:
        _p = Path(raw_path)
        resolved = _p.resolve() if _p.is_absolute() else (final_path.parent.parent / _p).resolve()
        if resolved != final_path.resolve():
            problems.append("final_json_path_mismatch")
    expected_sha = str(final_info.get("sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        problems.append("final_sha256_missing")
    elif final_bytes is not None and sha256_bytes(final_bytes) != expected_sha:
        problems.append("final_sha256_mismatch")
    if final_bytes is not None:
        if final_info.get("size") is not None and int(final_info["size"]) != len(final_bytes):
            problems.append("final_size_mismatch")
        blob_oid = str(final_info.get("git_blob_oid") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", blob_oid):
            problems.append("final_git_blob_oid_missing")
        elif git_blob_sha1(final_bytes) != blob_oid:
            problems.append("final_git_blob_oid_mismatch")
    remote = manifest.get("remote")
    if not isinstance(remote, dict):
        problems.append("remote_evidence_missing")
        remote = {}
    # Reject a bare self-signed boolean proof; require concrete GitHub evidence.
    required_remote = ("transport", "commit_sha", "commit_tree_sha", "final_path",
                       "final_git_blob_oid", "final_sha256", "final_git_blob_size",
                       "remote_sha", "observed_at_utc")
    missing = [k for k in required_remote if remote.get(k) in (None, "")]
    if missing:
        problems.append("remote_evidence_insufficient:" + ",".join(missing))
    else:
        if remote.get("commit_sha") != sha or remote.get("remote_sha") != sha:
            problems.append("manifest_remote_sha_mismatch")
        if not re.fullmatch(r"[0-9a-f]{40}", str(remote.get("commit_tree_sha") or "")):
            problems.append("remote_tree_sha_invalid")
        if str(remote.get("final_sha256")) != expected_sha:
            problems.append("manifest_remote_final_sha_mismatch")
        if str(remote.get("final_git_blob_oid")) != str(final_info.get("git_blob_oid")):
            problems.append("manifest_remote_blob_mismatch")
        if final_bytes is not None and remote.get("final_git_blob_size") is not None \
                and int(remote["final_git_blob_size"]) != len(final_bytes):
            problems.append("manifest_remote_final_size_mismatch")
    return problems


def _validate_manifest_handoff(manifest, root, remote_verifier=None, gh_get=None):
    root = Path(root)
    problems = []
    final_path = root / "a97_100" / "final.json"
    final_bytes = final_path.read_bytes() if final_path.is_file() else None
    if final_bytes is None:
        problems.append("final_json_missing")
    problems.extend(_manifest_problems(manifest, final_path, final_bytes))
    sha = manifest.get("r47_result_sha")
    ref = manifest.get("r47_result_ref", DEFAULT_RESULT_REF)
    final = None
    nodes = {}
    skip_records = {}
    archives_out = []
    if final_bytes is not None:
        try:
            final = json.loads(final_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            problems.append("final_json_invalid")
    archives = manifest.get("archives")
    if not isinstance(archives, list) or not archives:
        problems.append("archives_missing")
        archives = []
    by_stage = {}
    for record in archives:
        if not isinstance(record, dict):
            problems.append("archive_record_invalid")
            continue
        stage = record.get("stage")
        if stage in by_stage:
            problems.append(f"archive:{stage}:duplicate")
            continue
        if not isinstance(record.get("member_digests"), dict) or not record.get("member_digests"):
            problems.append(f"archive:{stage}:member_digests_missing")
        by_stage[stage] = record
        archives_out.append(_verify_archive(record, root, final_path, problems,
                                            manifest_members=record.get("member_digests")))
    for stage in EXPECTED_STAGES:
        if stage not in by_stage:
            problems.append(f"archive:{stage}:missing")
    archive_results_by_stage = {a["stage"]: a for a in archives_out}
    # Require the manifest to bind the key evidence members inside the archives.
    for stage, key in (("a81_84", "sites.json"), ("a93_96", "selection.json"), ("a97_100", "final.json")):
        rec = by_stage.get(stage) or {}
        if _find_member(rec.get("member_digests") or {}, key) is None:
            problems.append(f"archive:{stage}:key_member_missing:{key}")
    adapter_view = {"mode": "r47-real-artifact-v1"}
    if isinstance(final, dict):
        view, nodes = adapt_real_r47_final(final, root, archive_results_by_stage, problems)
        if isinstance(view, dict):
            adapter_view = view.get("adapter", adapter_view)
        for task in EXPECTED_TASKS:
            record = nodes.get(task)
            if record and record.get("status") == "SKIPPED":
                skip_records[task] = record
    reconciled = sum(nodes.get(t, {}).get("status") in {"DONE", "SKIPPED"} for t in EXPECTED_TASKS)
    # ---- remote binding
    remote = manifest.get("remote") if isinstance(manifest.get("remote"), dict) else {}
    remote_result = {"ok": False}
    transient_remote_failure = False
    if remote_verifier is not None:
        remote_result = remote_verifier(sha, ref)
        if not remote_result.get("ok"):
            if remote_result.get("error") and not remote_result.get("mismatch"):
                transient_remote_failure = True
            problems.append("remote_sha_mismatch")
    else:
        repo = remote.get("repo") or DEFAULT_REPO
        rel_path = remote.get("final_path") or DEFAULT_FINAL_REL_PATH
        if final_bytes is not None and re.fullmatch(r"[0-9a-f]{40}", str(sha or "")):
            live_getter = gh_get or (lambda path: gh_api_get(path, timeout=20, attempts=2))
            live = verify_remote_via_github_api(
                repo, ref, sha, rel_path, sha256_bytes(final_bytes), len(final_bytes),
                git_blob_sha1(final_bytes), gh_get=live_getter)
        else:
            live = {"ok": False, "mismatch": False, "error": "missing_final_or_sha"}
        if live.get("ok"):
            remote_result = live
            for field in ("commit_sha", "commit_tree_sha", "final_git_blob_oid",
                          "final_sha256", "final_git_blob_size", "final_path"):
                if field in remote and remote.get(field) != live.get(field):
                    problems.append("remote_manifest_field_mismatch:" + field)
        elif live.get("mismatch"):
            remote_result = live
            problems.append("remote_sha_mismatch")
        else:
            # Transport unavailable on this host (e.g. V100 host cannot reach
            # GitHub directly).  Fall back to the orchestrator manifest only if
            # its concrete GitHub evidence is complete and cryptographically
            # bound to the local bytes; a bare boolean is never accepted.
            bound = not _manifest_problems(manifest, final_path, final_bytes)
            if bound and final_bytes is not None:
                remote_result = {
                    "ok": True, "transport": "orchestrator-github-evidence",
                    "live_transport_error": live.get("error"),
                    "manifest_remote": remote,
                    "binding": "branch_sha==commit_sha; final_sha256==sha256(local); "
                               "final_git_blob_oid==git_blob_sha1(local)",
                    "verified_live": False,
                }
            else:
                transient_remote_failure = True
                remote_result = live
                if "remote_sha_mismatch" not in problems:
                    problems.append("remote_sha_mismatch")
    status = ("BLOCKED" if final_bytes is None or transient_remote_failure else
              "DONE" if not problems and reconciled == 24 else "FAILED")
    return {
        "schema": "hy-mt3-r48-handoff-v2", "task": "R48C01", "status": status,
        "r47_result_sha": sha, "r47_result_ref": ref,
        "remote_verification": remote_result, "final_json": str(final_path),
        "final_sha256": sha256_bytes(final_bytes) if final_bytes is not None else None,
        "final_git_blob_oid": git_blob_sha1(final_bytes) if final_bytes is not None else None,
        "nodes_expected": 24, "nodes_reconciled": reconciled,
        "node_statuses": {t: nodes.get(t, {}).get("status") for t in EXPECTED_TASKS},
        "archives": archives_out,
        "archive_summary_sha256": C.sha256_obj([{"stage": a["stage"], "sha256": a["sha256"]} for a in archives_out]),
        "adapter": adapter_view,
        "manifest_schema": manifest.get("schema"),
        "skip_evidence": {t: {"gate": r.get("gate"), "reason": r.get("reason"),
                              "derived": bool(r.get("derived_by_adapter")),
                              "evidence": r.get("evidence")} for t, r in skip_records.items()},
        "problems": problems, "time_utc": C.now_utc(),
    }


def validate_a100_handoff(ready, r47_root, *, remote_verifier=None, gh_get=None):
    root = Path(r47_root)
    if isinstance(ready, dict) and ready.get("schema") == MANIFEST_SCHEMA:
        return _validate_manifest_handoff(ready, root, remote_verifier=remote_verifier, gh_get=gh_get)
    return _validate_legacy_handoff(ready, root, remote_verifier=remote_verifier)


# --------------------------------------------------------------------------- manifest builder (orchestrator)
def _archive_record(root, stage):
    stage_dir = Path(root) / stage
    zips = sorted(stage_dir.glob("R47*.zip"))
    if len(zips) != 1:
        raise RuntimeError(f"{stage}: expected exactly one R47*.zip, found {len(zips)}")
    zp = zips[0]
    digests = _zip_member_digests(zp)
    return {"stage": stage, "filename": zp.name, "path": f"{stage}/{zp.name}",
            "sha256": _sha256_file(zp), "size": zp.stat().st_size,
            "member_digests": digests}


def build_r47_handoff_manifest(r47_root, result_sha, *, result_ref=DEFAULT_RESULT_REF,
                               repo=DEFAULT_REPO, final_rel_path=DEFAULT_FINAL_REL_PATH,
                               remote_verifier=None, gh_get=None):
    """Build the independent handoff manifest from real artifacts and GitHub reads.

    Fails closed: any missing/tampered artifact or mismatching remote binding
    raises instead of emitting a manifest.
    """
    root = Path(r47_root)
    if not re.fullmatch(r"[0-9a-f]{40}", str(result_sha or "")):
        raise ValueError("result_sha must be a 40-hex commit SHA")
    final_path = root / "a97_100" / "final.json"
    if not final_path.is_file():
        raise RuntimeError("a97_100/final.json missing")
    final_bytes = final_path.read_bytes()
    final_sha = sha256_bytes(final_bytes)
    blob_oid = git_blob_sha1(final_bytes)
    archives = [_archive_record(root, stage) for stage in EXPECTED_STAGES]
    by_stage = {a["stage"]: a for a in archives}
    # Archive completeness: the final stage must contain the exact current final.json.
    fm = _find_member(by_stage["a97_100"]["member_digests"], "final.json")
    if fm is None or fm[1] != final_sha:
        raise RuntimeError("a97_100 ZIP does not contain the current final.json digest")
    sm = _find_member(by_stage["a93_96"]["member_digests"], "selection.json")
    if sm is None:
        raise RuntimeError("a93_96 ZIP missing selection.json")
    if _find_member(by_stage["a81_84"]["member_digests"], "sites.json") is None:
        raise RuntimeError("a81_84 ZIP missing sites.json")
    if remote_verifier is not None:
        remote = remote_verifier(result_sha, result_ref)
        if not remote.get("ok"):
            raise RuntimeError("remote verification failed: " + str(remote.get("error") or remote))
        if not remote.get("commit_tree_sha"):
            raise RuntimeError("remote verifier must return concrete commit/tree/blob evidence")
    else:
        remote = verify_remote_via_github_api(
            repo, result_ref, result_sha, final_rel_path, final_sha, len(final_bytes),
            blob_oid, gh_get=gh_get)
        if not remote.get("ok"):
            raise RuntimeError("real GitHub verification failed: " + str(remote.get("error")))
    if remote.get("final_sha256") != final_sha or remote.get("final_git_blob_oid") != blob_oid:
        raise RuntimeError("GitHub final.json binding does not match local artifact")
    if remote.get("commit_sha") != result_sha or remote.get("remote_sha") != result_sha:
        raise RuntimeError("GitHub branch/commit SHA does not match expected result SHA")
    if remote.get("final_path") != final_rel_path:
        raise RuntimeError("GitHub final path mismatch")
    remote_ev = {k: v for k, v in remote.items() if k != "ok"}
    remote_ev.update({"repo": repo, "ref": result_ref, "verified_via": "real-github-read"})
    manifest = {
        "schema": MANIFEST_SCHEMA, "task": "A100",
        "created_at_utc": C.now_utc(),
        "r47_result_ref": result_ref, "r47_result_sha": result_sha,
        "remote": remote_ev,
        "final_json": {"path": "a97_100/final.json", "sha256": final_sha,
                       "size": len(final_bytes), "git_blob_oid": blob_oid},
        "archives": archives,
    }
    # Self-check with the same strict validator; never emit an invalid manifest.
    # Reuse the already-verified concrete remote evidence so the builder does not
    # need a second network round trip.
    def _verified(sha_arg, ref_arg):
        if sha_arg != result_sha or ref_arg != result_ref:
            return {"ok": False, "transport": "builder-verified", "mismatch": True,
                    "error": "unexpected sha/ref"}
        return {**remote_ev, "ok": True}
    check = validate_a100_handoff(manifest, root, remote_verifier=_verified)
    if check["status"] != "DONE":
        raise RuntimeError("built manifest failed validation: " + "; ".join(check["problems"][:12]))
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description="Build/validate the independent R47 A100 handoff manifest")
    p.add_argument("--r47-root", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--result-ref", default=DEFAULT_RESULT_REF)
    p.add_argument("--result-sha", required=True)
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--final-rel-path", default=DEFAULT_FINAL_REL_PATH)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args(argv)
    if a.verify_only:
        manifest = C.read_json(a.out, None)
        if not isinstance(manifest, dict):
            raise SystemExit("manifest missing/invalid: " + str(a.out))
        result = validate_a100_handoff(manifest, a.r47_root)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0 if result["status"] == "DONE" else 1
    manifest = build_r47_handoff_manifest(
        a.r47_root, a.result_sha, result_ref=a.result_ref, repo=a.repo,
        final_rel_path=a.final_rel_path)
    out = Path(a.out) if a.out else Path(a.r47_root).parent / "handoff" / "A100_READY.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json_atomic(out, manifest)
    print(json.dumps({"status": "WRITTEN", "out": str(out),
                      "manifest_sha256": _sha256_file(out),
                      "r47_result_sha": manifest["r47_result_sha"],
                      "final_sha256": manifest["final_json"]["sha256"],
                      "archives": len(manifest["archives"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
