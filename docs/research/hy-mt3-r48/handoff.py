#!/usr/bin/env python3
"""Strict R47 A100 handoff validation for R48C01."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

import common as C

EXPECTED_TASKS = [f"A{i}" for i in range(77, 101)]
EXPECTED_STAGES = ("a77_80", "a81_84", "a85_88", "a89_92", "a93_96", "a97_100")
LEGAL_SKIPS = {**{f"A{i}": "G16" for i in range(85, 89)},
               **{f"A{i}": "G19" for i in range(97, 100)}}
DEFAULT_RESULT_REF = "refs/heads/docs/hy-mt3-r47-results"


def verify_remote_result_sha(sha, ref=DEFAULT_RESULT_REF):
    """Verify the exact live remote result branch head; network failure is never a pass."""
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


def _gate_allows_skip(gate, doc):
    if gate == "G16":
        selected = doc.get("selected")
        decisions = doc.get("G16")
        if selected not in (None, []):
            return False
        if isinstance(decisions, list) and decisions:
            return all(isinstance(x, dict) and x.get("passes") is False for x in decisions)
        return str(doc.get("decision", "")).upper() in {
            "NO_QUALIFIED_SITE", "NO_QUALIFIED_INTERVENTION", "NO_SITE", "READOUT_ONLY"}
    gate_doc = doc.get("G19")
    if isinstance(gate_doc, dict):
        values = [gate_doc.get(key) for key in ("passes", "qualified", "deploy", "allowed") if key in gate_doc]
        if values:
            return all(v is False for v in values)
    deployment = doc.get("deployment")
    if isinstance(deployment, dict) and "allowed" in deployment:
        return deployment["allowed"] is False
    return str(doc.get("decision", "")).upper() in {
        "NO_QUALIFIED_CANDIDATE", "NO_DEPLOYMENT", "G19_CLOSED", "CLOSED", "NOT_PASSED"}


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
    if C.sha256_file(expected_path) != expected_sha:
        problems.append(f"{task}:skip_evidence_sha_mismatch")
        return
    try:
        doc = json.loads(expected_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        problems.append(f"{task}:skip_evidence_invalid_json")
        return
    if not _gate_allows_skip(gate, doc):
        problems.append(f"{task}:skip_gate_decision_mismatch")
    archive = archives_by_stage.get(stage) or {}
    archive_path = archive.get("path")
    if not archive.get("zip_readback_ok") or not isinstance(archive_path, (str, Path)):
        problems.append(f"{task}:skip_archive_missing")
        return
    try:
        with zipfile.ZipFile(archive_path) as zf:
            members = [n for n in zf.namelist() if n.endswith("/" + filename)]
            if len(members) != 1 or hashlib.sha256(zf.read(members[0])).hexdigest() != expected_sha:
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


def _verify_archive(record, root, final_path, problems):
    stage = record.get("stage")
    raw_path = record.get("path")
    path = Path(raw_path) if isinstance(raw_path, (str, Path)) else Path("<invalid>")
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
    actual_sha = C.sha256_file(path)
    out["actual_sha256"] = actual_sha
    if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256") or "")):
        problems.append(prefix + ":sha256_missing")
        return out
    if actual_sha != record["sha256"]:
        problems.append(prefix + ":archive_sha256_mismatch")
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
                if member not in names or hashlib.sha256(zf.read(member)).hexdigest() != digest:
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
            out["members_verified"] = checked
            if stage == "a97_100":
                final_members = [n for n in names if n.endswith("/final.json")]
                if len(final_members) != 1:
                    problems.append(prefix + ":final_json_not_archived")
                    return out
                if hashlib.sha256(zf.read(final_members[0])).hexdigest() != C.sha256_file(final_path):
                    problems.append(prefix + ":archive_final_sha256_mismatch")
                    return out
            out["zip_readback_ok"] = True
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        problems.append(prefix + ":zip_readback_error:" + str(exc))
    return out


def validate_a100_handoff(ready, r47_root, *, remote_verifier=None):
    root = Path(r47_root)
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
    final_path = root / "a97_100" / "final.json"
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
        elif C.sha256_file(final_path) != expected_final_sha:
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
        "final_sha256": C.sha256_file(final_path) if final_path.is_file() else None,
        "nodes_expected": 24, "nodes_reconciled": reconciled,
        "node_statuses": {t: nodes.get(t, {}).get("status") for t in EXPECTED_TASKS},
        "archives": archives_out,
        "archive_summary_sha256": C.sha256_obj([{"stage": a["stage"], "sha256": a["sha256"]} for a in archives_out]),
        "problems": problems, "time_utc": C.now_utc(),
    }
