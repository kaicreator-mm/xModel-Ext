"""A77 audit tests: blocked-by-default honesty, package checks, tamper, leakage."""
import json
import sys
import zipfile
from pathlib import Path

import pytest

import audit
import d15
from common import sha256_file

ROUND = Path(__file__).resolve().parents[1]
FIXTURES = ROUND / "fixtures"
sys.path.insert(0, str(FIXTURES))

import make_synthetic_package as msp  # noqa: E402

LEDGER_LINE = {
    "round": "R47.14", "first": 73, "last": 76,
    "sha256": "f" * 64,
}


@pytest.fixture()
def pkg(tmp_path):
    return msp.build_package(tmp_path / "pkg")


@pytest.fixture()
def train_ref():
    return str(FIXTURES / "train_ref_synthetic.json")


def write_ledger(path: Path, sha: str) -> Path:
    rec = dict(LEDGER_LINE, sha256=sha)
    path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_without_package_is_blocked(tmp_path):
    rc = audit.main(["--out-dir", str(tmp_path),
                     "--d15", str(tmp_path / "absent.json")])
    assert rc == 1
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert a["status"] == "BLOCKED"
    assert any(b.startswith("private_package") for b in a["blocked_on"])
    assert a["leakage"]["status"] == "NOT_RUN"
    lk = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    assert lk["status"] == "PARTIAL"
    assert any("training_cache" in b for b in lk["blocked_on"])
    assert any(b.startswith("d15:") for b in lk["blocked_on"])


def test_lock_freezes_scoring_and_policy(tmp_path):
    audit.main(["--out-dir", str(tmp_path),
                "--d15", str(tmp_path / "absent.json")])
    lk = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    fr = lk["frozen_before_generation"]
    assert fr["seeds"] == [47, 83, 131]
    assert fr["arm_count"] == 11
    assert fr["expected_cells"] == 1584
    assert fr["scorers"]["offline_strict_v3"]["sha256"] == sha256_file(ROUND / "scorer.py")
    assert fr["policy"]["sha256"] == sha256_file(ROUND.parent / "hy-mt3-r47-dag.md")
    assert fr["dag"]["sha256"] == sha256_file(ROUND.parent / "hy-mt3-r47-dag.json")
    assert fr["training"]["readout"].startswith("W_out B A h")
    assert fr["training"]["lora_params_each"] == 16384


def test_package_recompute_matches_fixture_expectations(pkg, train_ref, tmp_path):
    rc = audit.main(["--package", str(pkg), "--train-ref", train_ref,
                     "--out-dir", str(tmp_path),
                     "--d15", str(tmp_path / "absent.json")])
    assert rc == 1  # lock stays PARTIAL: training cache + d15 missing
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert a["package"]["available"] is True
    assert a["package"]["sha256sums"]["present"] is True
    assert a["package"]["sha256sums"]["checked"] == 4
    assert a["package"]["sha256sums"]["ok"] == 4
    assert a["package"]["manifest"]["mismatch"] == []
    r = a["recompute"]
    assert r["items"] == 9 and r["cells"] == 27
    assert r["truncated_total"] == 0
    assert r["pending_cells"] == 0
    assert r["per_method"]["base"]["strict"] == 6
    assert r["per_method"]["base"]["v3"] == 6
    assert r["per_method"]["sum"]["strict"] == 9
    assert r["per_method"]["sum"]["v3"] == 9
    assert r["per_method"]["r2"]["strict"] == 3
    assert r["per_method"]["r2"]["v3"] == 9
    assert a["leakage"]["status"] == "PASS"
    assert not any(b.startswith("sha256sums") for b in a["blocked_on"])
    assert not any(b.startswith("training_leakage") for b in a["blocked_on"])
    acc = a["a77_acceptance"]
    assert acc["recompute_executed"] and acc["leakage_zero"]
    assert not acc["lock_fully_frozen"]
    assert acc["verdict"] == "NOT_PASS", "A77 must not PASS while the training cache is missing"


def test_tampered_output_detected(pkg, train_ref, tmp_path):
    with open(pkg / "batch0.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    rc = audit.main(["--package", str(pkg), "--train-ref", train_ref,
                     "--out-dir", str(tmp_path),
                     "--d15", str(tmp_path / "absent.json")])
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert rc == 1
    assert "sha256sums_verification_failed" in a["blocked_on"]
    assert a["package"]["sha256sums"]["mismatch"] == ["batch0.jsonl"]


def test_ledger_sha_mismatch_blocks(pkg, train_ref, tmp_path):
    zpath = tmp_path / "R47-HyMT3-A73-A76.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in sorted(pkg.iterdir()):
            zf.write(f, f.name)
    ledger = write_ledger(tmp_path / "ledger.jsonl", "0" * 64)
    audit.main(["--package", str(zpath), "--train-ref", train_ref,
                "--ledger", str(ledger), "--out-dir", str(tmp_path),
                "--d15", str(tmp_path / "absent.json")])
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert a["package"]["ledger_match"] is False
    assert "ledger_sha_mismatch" in a["blocked_on"]


def test_ledger_sha_match_recorded(pkg, train_ref, tmp_path):
    zpath = tmp_path / "R47-HyMT3-A73-A76.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in sorted(pkg.iterdir()):
            zf.write(f, f.name)
    ledger = write_ledger(tmp_path / "ledger.jsonl", sha256_file(zpath))
    audit.main(["--package", str(zpath), "--train-ref", train_ref,
                "--ledger", str(ledger), "--out-dir", str(tmp_path),
                "--d15", str(tmp_path / "absent.json")])
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert a["package"]["mode"] == "zip_readonly_extract"
    assert a["package"]["ledger_match"] is True
    assert "ledger_sha_mismatch" not in a["blocked_on"]
    assert a["package"]["sha256sums"]["ok"] == 4


def test_leakage_fail_blocks(pkg, train_ref, tmp_path):
    items = json.loads((pkg / "inputs.json").read_text(encoding="utf-8"))["items"]
    leaky = str(tmp_path / "leaky.json")
    Path(leaky).write_text(
        json.dumps([items[0]["src"]], ensure_ascii=False), encoding="utf-8")
    audit.main(["--package", str(pkg), "--train-ref", leaky,
                "--out-dir", str(tmp_path),
                "--d15", str(tmp_path / "absent.json")])
    a = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert a["leakage"]["status"] == "FAIL"
    assert a["leakage"]["hits"] == 1
    assert "training_leakage_detected" in a["blocked_on"]


def test_audit_records_test_log(tmp_path, pkg):
    log = tmp_path / "test_report.txt"
    log.write_text("39 passed in 0.84s\n", encoding="utf-8")
    audit.main(["--package", str(pkg), "--out-dir", str(tmp_path / "o"),
                "--test-log", str(log),
                "--d15", str(tmp_path / "absent.json")])
    a = json.loads((tmp_path / "o" / "audit.json").read_text(encoding="utf-8"))
    assert a["offline_tests"]["status"] == "PASS"
    bad = tmp_path / "bad.txt"
    bad.write_text("2 failed, 37 passed in 1.0s\n", encoding="utf-8")
    audit.main(["--package", str(pkg), "--out-dir", str(tmp_path / "o2"),
                "--test-log", str(bad),
                "--d15", str(tmp_path / "absent.json")])
    a2 = json.loads((tmp_path / "o2" / "audit.json").read_text(encoding="utf-8"))
    assert a2["offline_tests"]["status"] == "FAIL"
    assert "offline_tests_failed" in a2["blocked_on"]
