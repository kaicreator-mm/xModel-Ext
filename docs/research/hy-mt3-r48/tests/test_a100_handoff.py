import hashlib
import json
import sys
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from handoff import (adapt_real_r47_final, build_r47_handoff_manifest, git_blob_sha1,
                     validate_a100_handoff, verify_remote_result_sha)  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestA100Handoff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a100-handoff-")
        self.root = Path(self.tmp.name) / "r47-nnp"
        self.root.mkdir()
        self.stages = ("a77_80", "a81_84", "a85_88", "a89_92", "a93_96", "a97_100")
        self.final_path = self.root / "a97_100" / "final.json"
        self.final_path.parent.mkdir()
        self.nodes = {f"A{i}": {"task": f"A{i}", "status": "DONE"} for i in range(77, 101)}
        self.final = {
            "schema": "hy-mt3-r47-final-v1", "task": "A100", "status": "DONE",
            "r47_result_sha": "a" * 40, "nodes": self.nodes,
        }
        self.write_final()
        self.archives = []
        for stage in self.stages:
            self.archives.append(self.make_archive(stage))
        self.ready = {
            "status": "DONE", "r47_result_sha": "a" * 40,
            "r47_result_ref": "refs/heads/docs/hy-mt3-r47-results",
            "final_json_path": str(self.final_path), "final_sha256": sha(self.final_path),
            "archives": self.archives,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def write_final(self):
        self.final_path.write_text(json.dumps(self.final), encoding="utf-8")
        if hasattr(self, "ready"):
            self.ready["final_sha256"] = sha(self.final_path)

    def make_archive(self, stage):
        stage_dir = self.root / stage
        stage_dir.mkdir(exist_ok=True)
        evidence = stage_dir / "evidence.json"
        evidence.write_text(json.dumps({"stage": stage}), encoding="utf-8")
        zip_path = stage_dir / f"R47-HyMT3-{stage}.zip"
        prefix = f"R47-HyMT3-{stage}"
        members = {"evidence.json": evidence.read_bytes()}
        if stage == "a97_100":
            members["final.json"] = self.final_path.read_bytes()
        for evidence_stage, filename in (("a81_84", "sites.json"), ("a93_96", "selection.json")):
            evidence_path = self.root / evidence_stage / filename
            if stage == evidence_stage and evidence_path.is_file():
                members[filename] = evidence_path.read_bytes()
        sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(members.items()))
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name, data in members.items():
                zf.writestr(f"{prefix}/{name}", data)
            zf.writestr(f"{prefix}/SHA256SUMS", sums)
        return {"stage": stage, "path": str(zip_path), "sha256": sha(zip_path)}

    def validate(self):
        return validate_a100_handoff(
            self.ready, self.root,
            remote_verifier=lambda sha, ref: {"ok": sha == "a" * 40 and ref.endswith("r47-results"), "remote_sha": sha})

    def refresh_archives(self):
        for archive in self.archives:
            archive["sha256"] = sha(archive["path"])

    def test_actual_r48c01_handler_blocks_missing_handoff(self):
        import handlers_r48 as H48
        class Ctx:
            def __init__(self, root):
                self.root = Path(root)
                self.written = {}
            def write_json(self, name, value):
                self.written[name] = value
        ctx = Ctx(self.root)
        with unittest.mock.patch.object(H48, "R47_NNP", self.root):
            result = H48.task_R48C01(ctx)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(ctx.written["handoff.json"]["status"], "BLOCKED")
        self.assertIn("ready_not_done", ctx.written["handoff.json"]["problems"])

    def test_valid_handoff_reads_24_nodes_and_six_archives(self):
        result = self.validate()
        self.assertEqual(result["status"], "DONE", result["problems"])
        self.assertEqual(result["nodes_reconciled"], 24)
        self.assertEqual(len(result["archives"]), 6)
        self.assertTrue(all(a["zip_readback_ok"] for a in result["archives"]))
        self.assertEqual(result["r47_result_sha"], "a" * 40)

    def test_missing_or_unverified_remote_sha_rejected(self):
        del self.ready["r47_result_sha"]
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("remote_sha_missing", result["problems"])

        self.ready["r47_result_sha"] = "b" * 40
        self.final["r47_result_sha"] = "b" * 40
        self.write_final()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("remote_sha_mismatch", result["problems"])

    def test_final_must_bind_sha_and_contain_all_terminal_nodes(self):
        self.final["r47_result_sha"] = "c" * 40
        self.final["nodes"]["A99"]["status"] = "RUNNING"
        self.write_final()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("final_result_sha_mismatch", result["problems"])
        self.assertIn("A99:non_terminal:RUNNING", result["problems"])

    def test_duplicate_final_node_rejected(self):
        self.final["nodes"] = [*self.nodes.values(), {"task": "A99", "status": "DONE"}]
        self.write_final()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("A99:duplicate_in_final", result["problems"])

    def test_illegal_or_unjustified_skip_rejected(self):
        self.final["nodes"]["A97"] = {"task": "A97", "status": "SKIPPED", "gate": "G18", "reason": "not needed"}
        self.write_final()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("A97:illegal_skip_gate:G18", result["problems"])

        self.final["nodes"]["A97"] = {"task": "A97", "status": "SKIPPED", "gate": "G19", "reason": "closed"}
        self.write_final()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("A97:skip_evidence_missing", result["problems"])

    def test_legal_skip_requires_verifiable_gate_artifact(self):
        selection = self.root / "a93_96" / "selection.json"
        selection.parent.mkdir(exist_ok=True)
        selection.write_text(json.dumps({"G19": {"passes": False}, "reason": "no qualified candidate"}), encoding="utf-8")
        for task in ("A97", "A98", "A99"):
            self.final["nodes"][task] = {
                "task": task, "status": "SKIPPED", "gate": "G19", "reason": "no qualified candidate",
                "evidence": {"artifact": str(selection), "sha256": sha(selection)},
            }
        self.write_final()
        self.archives = []
        for stage in self.stages:
            self.archives.append(self.make_archive(stage))
        self.ready["archives"] = self.archives
        result = self.validate()
        self.assertEqual(result["status"], "DONE", result["problems"])
        self.assertEqual(result["nodes_reconciled"], 24)

        selection.write_text(json.dumps({"G19": {"passes": True}}), encoding="utf-8")
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertTrue(any("skip_evidence_sha_mismatch" in p for p in result["problems"]))

    def test_self_selected_skip_predicate_cannot_override_real_gate(self):
        sites = self.root / "a81_84" / "sites.json"
        sites.parent.mkdir(exist_ok=True)
        sites.write_text(json.dumps({"task": "A84", "decision": "SITE_FOUND",
                                     "selected": [{"layer": 23}], "G16": [{"passes": True}]}), encoding="utf-8")
        self.final["nodes"]["A85"] = {
            "task": "A85", "status": "SKIPPED", "gate": "G16", "reason": "claimed no site",
            "evidence": {"artifact": str(sites), "sha256": sha(sites), "field": "task", "expected": "A84"},
        }
        self.write_final()
        self.archives = [self.make_archive(stage) for stage in self.stages]
        self.ready["archives"] = self.archives
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("A85:skip_gate_decision_mismatch", result["problems"])

    def test_structured_gate_pass_overrides_conflicting_decision_string(self):
        sites = self.root / "a81_84" / "sites.json"
        sites.parent.mkdir(exist_ok=True)
        sites.write_text(json.dumps({"decision": "NO_QUALIFIED_SITE", "selected": [],
                                     "G16": [{"passes": True, "readout_only": False}]}), encoding="utf-8")
        self.final["nodes"]["A85"] = {
            "task": "A85", "status": "SKIPPED", "gate": "G16", "reason": "conflicting claim",
            "evidence": {"artifact": str(sites), "sha256": sha(sites)},
        }
        self.write_final()
        self.archives = [self.make_archive(stage) for stage in self.stages]
        self.ready["archives"] = self.archives
        result = self.validate()
        self.assertIn("A85:skip_gate_decision_mismatch", result["problems"])

        for task in ("A85", "A97"):
            self.final["nodes"][task] = {"task": task, "status": "DONE"}
        selection = self.root / "a93_96" / "selection.json"
        selection.parent.mkdir(exist_ok=True)
        selection.write_text(json.dumps({"decision": "CLOSED", "G19": {"passes": True}}), encoding="utf-8")
        self.final["nodes"]["A97"] = {
            "task": "A97", "status": "SKIPPED", "gate": "G19", "reason": "conflicting claim",
            "evidence": {"artifact": str(selection), "sha256": sha(selection)},
        }
        self.write_final()
        self.archives = [self.make_archive(stage) for stage in self.stages]
        self.ready["archives"] = self.archives
        result = self.validate()
        self.assertIn("A97:skip_gate_decision_mismatch", result["problems"])

    def test_empty_network_error_still_records_failure_reason(self):
        import types
        completed = types.SimpleNamespace(returncode=1, stdout="", stderr="")
        with unittest.mock.patch("subprocess.run", return_value=completed):
            remote = verify_remote_result_sha("a" * 40)
        self.assertFalse(remote["ok"])
        self.assertTrue(remote["error"])

    def test_network_failure_is_blocked_not_failed(self):
        result = validate_a100_handoff(
            self.ready, self.root,
            remote_verifier=lambda sha, ref: {"ok": False, "remote_sha": None, "error": "connection reset"})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIn("remote_sha_mismatch", result["problems"])

    def test_legal_g16_skip_is_accepted_with_sites_evidence(self):
        sites = self.root / "a81_84" / "sites.json"
        sites.parent.mkdir(exist_ok=True)
        sites.write_text(json.dumps({"decision": "NO_QUALIFIED_SITE", "selected": []}), encoding="utf-8")
        for task in ("A85", "A86", "A87", "A88"):
            self.final["nodes"][task] = {
                "task": task, "status": "SKIPPED", "gate": "G16", "reason": "no qualified site",
                "evidence": {"artifact": str(sites), "sha256": sha(sites)},
            }
        self.write_final()
        self.archives = [self.make_archive(stage) for stage in self.stages]
        self.ready["archives"] = self.archives
        result = self.validate()
        self.assertEqual(result["status"], "DONE", result["problems"])
        self.assertEqual(sum(v == "SKIPPED" for v in result["node_statuses"].values()), 4)

    def test_missing_archive_or_checksum_tamper_rejected(self):
        self.ready["archives"] = []
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("archives_missing", result["problems"])

        self.ready["archives"] = self.archives
        with zipfile.ZipFile(self.archives[0]["path"], "a") as zf:
            zf.writestr("R47-HyMT3-a77_80/evidence.json", b"tampered")
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertTrue(any("archive_sha256_mismatch" in p for p in result["problems"]))
    def test_unlisted_zip_member_and_malformed_archive_path_rejected(self):
        with zipfile.ZipFile(self.archives[0]["path"], "a") as zf:
            zf.writestr("R47-HyMT3-a77_80/unlisted.txt", b"not in checksums")
        self.refresh_archives()
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertTrue(any("checksum_coverage_mismatch" in p for p in result["problems"]))

        self.ready["archives"][0]["path"] = None
        result = self.validate()
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("archive:a77_80:invalid_path", result["problems"])


REAL_STAGES = {
    "a77_80": "R47-HyMT3-A77-A80",
    "a81_84": "R47-HyMT3-A81-A84",
    "a85_88": "R47-HyMT3-A85-A88",
    "a89_92": "R47-HyMT3-A89-A92",
    "a93_96": "R47-HyMT3-A93-A96",
    "a97_100": "R47-HyMT3-A97-A100",
}
REAL_SHA = "94d3b17a9dc215cd6937dbcbbd397402cc057c30"
REAL_FINAL_REL = "docs/research/hy-mt3-r47-20/final.json"


class TestRealR47HandoffAdapter(unittest.TestCase):
    """Regression for the actual R47.20 artifact shape (no status/result_sha in final.json)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="real-r47-")
        self.root = Path(self.tmp.name) / "r47-nnp"
        self.root.mkdir()
        self.selection_doc = {
            "task": "A96", "round": "R47.19", "gate": "G19",
            "systems": ["base", "retrieval", "lora_retrieval_native"],
            "candidates": [], "G19": {},
            "frozen_candidate_source": "NONE (G18 NO_QUALIFIED_INTERVENTION)",
            "decision": "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED",
            "next_step": "A97-A99 SKIPPED by G19; A100 closes with the negative conclusion",
        }
        self.sites_doc = {"task": "A84", "decision": "SITE_FOUND", "selected": [{"layer": 23}],
                          "G16": [{"passes": True}]}
        nodes = {f"A{i}": {"status": "DONE", "note": f"R47.{i}"} for i in range(77, 97)}
        for i in range(97, 100):
            nodes[f"A{i}"] = {"status": "SKIPPED",
                              "note": "G19 negative (NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED): skip_on_negative per hy-mt3-r47-dag.json"}
        nodes["A100"] = {"status": "DONE", "note": "this file"}
        self.final = {
            "task": "A100", "round": "R47.20", "base_sha": "20a80d9",
            "planning_sha": "b6899a75c5e09e018a637cdda03f8992cfb1303c", "pr": 143,
            "branch": "docs/hy-mt3-r47-results", "nodes": nodes,
            "gates": {"G16": "SITE_FOUND", "G19": "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED", "G20": "SKIPPED"},
            "verdict": {"product": "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED"},
            "evidence_index": {}, "files": {}, "not_proven": [],
        }
        self.write_tree()

    def tearDown(self):
        self.tmp.cleanup()

    def _write_zip(self, stage, extra_files):
        prefix = REAL_STAGES[stage]
        stage_dir = self.root / stage
        stage_dir.mkdir(exist_ok=True)
        members = {name: data for name, data in extra_files.items()}
        sums = "".join(f"{hashlib.sha256(data).hexdigest()}  ./{name}\n"
                       for name, data in sorted(members.items()))
        zp = stage_dir / f"{prefix}.zip"
        if zp.exists():
            zp.unlink()
        with zipfile.ZipFile(zp, "w") as zf:
            for name, data in members.items():
                zf.writestr(f"{prefix}/{name}", data)
            zf.writestr(f"{prefix}/SHA256SUMS", sums)

    def write_tree(self):
        final_path = self.root / "a97_100" / "final.json"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        final_path.write_text(json.dumps(self.final, ensure_ascii=False, indent=1), encoding="utf-8")
        (self.root / "a93_96").mkdir(exist_ok=True)
        (self.root / "a93_96" / "selection.json").write_text(
            json.dumps(self.selection_doc, ensure_ascii=False, indent=1), encoding="utf-8")
        (self.root / "a81_84").mkdir(exist_ok=True)
        (self.root / "a81_84" / "sites.json").write_text(
            json.dumps(self.sites_doc, ensure_ascii=False), encoding="utf-8")
        for stage in REAL_STAGES:
            if stage == "a77_80":
                files = {"progress.jsonl": b"{}\n"}
            elif stage == "a81_84":
                files = {"sites.json": (self.root / "a81_84" / "sites.json").read_bytes(),
                         "progress.jsonl": b"{}\n"}
            elif stage == "a93_96":
                files = {"selection.json": (self.root / "a93_96" / "selection.json").read_bytes(),
                         "progress.jsonl": b"{}\n"}
            elif stage == "a97_100":
                files = {"final.json": final_path.read_bytes(), "progress.jsonl": b"{}\n"}
            else:
                files = {"progress.jsonl": b"{}\n"}
            self._write_zip(stage, files)

    def manifest(self, root=None):
        root = root or self.root
        return build_r47_handoff_manifest(root, REAL_SHA, final_rel_path=REAL_FINAL_REL,
                                          remote_verifier=self.remote_verifier)

    def remote_verifier(self, sha, ref):
        final_bytes = (self.root / "a97_100" / "final.json").read_bytes()
        return {
            "ok": True, "transport": "github-api-gh", "repo": "kaicreator-mm/xModel-Ext",
            "ref": ref, "remote_sha": sha, "commit_sha": sha, "commit_tree_sha": "b" * 40,
            "commit_date": "2027-01-01T19:51:08Z", "commit_message_sha256": "c" * 64,
            "final_path": REAL_FINAL_REL,
            "final_git_blob_oid": git_blob_sha1(final_bytes),
            "final_git_blob_size": len(final_bytes),
            "final_sha256": hashlib.sha256(final_bytes).hexdigest(),
            "observed_at_utc": "2027-01-02T00:00:00Z",
        }

    def test_real_format_has_no_status_or_result_sha_and_adapter_derives_g19_skip(self):
        self.assertNotIn("status", self.final)
        self.assertNotIn("r47_result_sha", self.final)
        self.assertEqual(self.final["nodes"]["A97"]["status"], "SKIPPED")
        self.assertNotIn("gate", self.final["nodes"]["A97"])
        before = hashlib.sha256((self.root / "a97_100" / "final.json").read_bytes()).hexdigest()
        manifest = self.manifest()
        result = validate_a100_handoff(manifest, self.root,
                                       remote_verifier=lambda sha, ref: {**self.remote_verifier(sha, ref), "ok": True})
        self.assertEqual(result["status"], "DONE", result["problems"])
        self.assertEqual(result["nodes_reconciled"], 24)
        self.assertEqual(result["adapter"]["mode"], "r47-real-artifact-v1")
        self.assertEqual(result["adapter"]["derived_skips"], ["A97", "A98", "A99"])
        for task in ("A97", "A98", "A99"):
            self.assertEqual(result["node_statuses"][task], "SKIPPED")
            ev = result["skip_evidence"][task]
            self.assertTrue(ev["derived"])
            self.assertEqual(ev["gate"], "G19")
            self.assertEqual(ev["evidence"]["decision"], "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED")
            self.assertEqual(ev["evidence"]["source"], "r47_real_artifact_adapter")
        # original historical result file is never modified
        after = hashlib.sha256((self.root / "a97_100" / "final.json").read_bytes()).hexdigest()
        self.assertEqual(before, after)

    def test_note_only_or_nonempty_candidates_cannot_authorise_skip(self):
        # Keep the per-node note claiming G19 negative, but make a structured candidate exist.
        self.selection_doc["candidates"] = [{"system": "lora_retrieval_native"}]
        self.selection_doc["decision"] = "CANDIDATE_SELECTED"
        self.write_tree()
        problems = []
        archives = {}
        for stage in REAL_STAGES:
            zp = self.root / stage / f"{REAL_STAGES[stage]}.zip"
            archives[stage] = {"stage": stage, "path": str(zp), "sha256": sha(zp),
                               "zip_readback_ok": True,
                               "member_digests": {
                                   f"{REAL_STAGES[stage]}/selection.json":
                                       hashlib.sha256((self.root / "a93_96" / "selection.json").read_bytes()).hexdigest()
                               } if stage == "a93_96" else {}}
        view, nodes = adapt_real_r47_final(self.final, self.root, archives, problems)
        self.assertIn("A97:skip_gate_decision_mismatch", problems)
        self.assertNotIn("A97", (view or {}).get("adapter", {}).get("derived_skips", []))
        with self.assertRaises(RuntimeError):
            self.manifest()

    def test_selection_decision_pass_is_rejected_even_with_negative_note(self):
        self.selection_doc["decision"] = "NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED"
        self.selection_doc["G19"] = {"passes": True}
        self.write_tree()
        with self.assertRaises(RuntimeError):
            self.manifest()

    def test_manifest_defeats_boolean_only_remote_proof(self):
        manifest = self.manifest()
        manifest["remote"] = {"ok": True}
        result = validate_a100_handoff(manifest, self.root,
                                       gh_get=lambda path: (False, None, "network down", b""))
        self.assertNotEqual(result["status"], "DONE")
        self.assertTrue(any(p.startswith("remote_evidence_insufficient") for p in result["problems"]))

    def test_manifest_binds_local_bytes_when_live_github_unreachable(self):
        manifest = self.manifest()
        down = lambda path: (False, None, "Connection reset by peer", b"")
        result = validate_a100_handoff(manifest, self.root, gh_get=down)
        self.assertEqual(result["status"], "DONE", result["problems"])
        self.assertEqual(result["remote_verification"]["transport"], "orchestrator-github-evidence")
        self.assertFalse(result["remote_verification"]["verified_live"])
        # tampering final.json bytes or manifest archive digest fails closed
        self.final["nodes"]["A77"]["note"] = "tampered"
        self.write_tree()
        result2 = validate_a100_handoff(manifest, self.root, gh_get=down)
        self.assertNotEqual(result2["status"], "DONE")
        self.assertTrue(any("final_sha256_mismatch" in p or "final_git_blob_oid_mismatch" in p
                            for p in result2["problems"]))

    def test_live_github_mismatch_fails(self):
        manifest = self.manifest()

        def fake_gh(path):
            if "/git/ref/heads/" in path:
                return True, {"object": {"sha": "f" * 40}}, None, b"{}"
            return False, None, "unexpected", b""
        result = validate_a100_handoff(manifest, self.root, gh_get=fake_gh)
        self.assertNotEqual(result["status"], "DONE")
        self.assertIn("remote_sha_mismatch", result["problems"])

    def test_manifest_archive_and_member_digest_tamper_rejected(self):
        manifest = self.manifest()
        seed = self.remote_verifier(REAL_SHA, "refs/heads/docs/hy-mt3-r47-results")
        # archive digest tamper
        bad = json.loads(json.dumps(manifest))
        bad["archives"][0]["sha256"] = "0" * 64
        r = validate_a100_handoff(bad, self.root, remote_verifier=lambda s, f: seed)
        self.assertNotEqual(r["status"], "DONE")
        self.assertTrue(any("archive_sha256_mismatch" in p for p in r["problems"]))
        # member digest tamper
        bad2 = json.loads(json.dumps(manifest))
        stage = next(a for a in bad2["archives"] if a["stage"] == "a93_96")
        key = next(k for k in stage["member_digests"] if k.endswith("/selection.json"))
        stage["member_digests"][key] = "0" * 64
        r2 = validate_a100_handoff(bad2, self.root, remote_verifier=lambda s, f: seed)
        self.assertNotEqual(r2["status"], "DONE")
        self.assertTrue(any("member_digest_mismatch" in p for p in r2["problems"]))

    def test_final_archive_must_contain_current_final_json(self):
        final_path = self.root / "a97_100" / "final.json"
        final_path.write_text(json.dumps({**self.final, "not_proven": ["changed"]}, ensure_ascii=False),
                              encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self.manifest()

    def test_selection_zip_member_must_match_local_selection_digest(self):
        manifest = self.manifest()
        sel_path = self.root / "a93_96" / "selection.json"
        sel_path.write_text(json.dumps({**self.selection_doc, "next_step": "changed"}), encoding="utf-8")
        result = validate_a100_handoff(manifest, self.root,
                                       remote_verifier=lambda sha, ref: self.remote_verifier(sha, ref))
        self.assertNotEqual(result["status"], "DONE")
        self.assertTrue(any("skip_evidence_sha_mismatch" in p for p in result["problems"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
