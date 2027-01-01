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

from handoff import validate_a100_handoff, verify_remote_result_sha  # noqa: E402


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
