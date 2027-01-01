"""D15 constructor tests: counts, isolation, leakage, status honesty."""
import json
from pathlib import Path

import pytest

import d15

ROUND = Path(__file__).resolve().parents[1]
FIXTURES = ROUND / "fixtures"


@pytest.fixture()
def cfg():
    return json.loads((FIXTURES / "d15_config_synthetic.json").read_text(encoding="utf-8"))


@pytest.fixture()
def train_ref():
    return json.loads((FIXTURES / "train_ref_synthetic.json").read_text(encoding="utf-8"))


def test_full_structure_144_with_synthetic(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    counts = res["checks"]["counts"]
    assert counts == d15.EXPECTED
    assert res["checks"]["total"] == 144
    assert res["checks"]["ids_unique"] and res["checks"]["sources_unique"]
    assert res["checks"]["leakage_count"] == 0
    assert res["checks"]["value_overlap_train"] == []
    assert res["checks"]["value_overlap_prior_rounds"] == []
    assert res["status"] == "PARTIAL"  # fixture can never be LOCKED
    assert any("fixture config" in r for r in res["reasons"])
    assert any("naturalness" in r for r in res["reasons"])
    assert any("synthetic" in r for r in res["reasons"])


def test_family_covers_all_four_units(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    cov = res["checks"]["family_unit_coverage"]
    assert len(cov) == 4
    for units in cov.values():
        assert set(units) == {"分钟", "小时", "天", "年"}
    assert res["checks"]["family_covers_all_units"]


def test_pair_shares_predicate_and_order_varies(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    assert res["checks"]["shared_predicate_within_pair"]
    items = {it["id"]: it for it in res["items"]}
    a, b = items["m000"], items["m001"]
    assert a["order"] != b["order"]
    assert a["pair"] == b["pair"]
    assert a["template_family"] == b["template_family"]
    assert a["src"] != b["src"]
    assert "ကို" in b["src"] and "ကို" not in a["src"]


def test_leakage_detected(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    leaked = res["items"][0]["src"]
    res2 = d15.build(cfg, allow_synthetic=True,
                     train_ref=train_ref + [leaked])
    assert res2["checks"]["leakage_count"] == 1
    assert any("training leakage" in r for r in res2["reasons"])
    assert res2["status"] == "PARTIAL"


def test_real_shortfall_reports_actual_counts(cfg):
    res = d15.build(cfg, allow_synthetic=False, train_ref=[])
    counts = res["checks"]["counts"]
    assert counts["action"] == 0, "R47.10 action sources are private"
    assert counts["dev"] == 0, "real dev pool only; synthetic dev forbidden"
    assert counts["retain"] == 12, "reference retains only"
    assert counts["correction"] == 12
    assert counts["main"] == 64 and counts["diagnostic"] == 16
    assert res["status"] == "PARTIAL"
    assert res["checks"]["total"] == 64 + 16 + 12 + 12
    assert any("action sources" in n for n in res["notes"])
    assert any("real dev" in n for n in res["notes"])


def test_cross_lock_isolation(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    other = [{"id": "z", "src": res["items"][0]["src"]}]
    res2 = d15.build(cfg, allow_synthetic=True, train_ref=train_ref,
                     other_locks={"D17": other})
    assert res2["checks"]["cross_lock_shared_sources"]["D17"]
    assert any("cross-lock" in r for r in res2["reasons"])


def test_regression_and_homograph_bookkeeping(cfg, train_ref):
    res = d15.build(cfg, allow_synthetic=True, train_ref=train_ref)
    ch = res["checks"]
    assert ch["regression_items"] == 12 + 16 + 16
    assert ch["homograph_candidates"] >= 4
    assert ch["homograph_verified"] == 0, "homographs need native review"


def test_evaluate_status_logic():
    green = dict(counts=d15.EXPECTED, all_real=True, natural=True,
                 predicate_ok=True, family_coverage_ok=True,
                 value_overlap_prior=[], extra_fails=[], fixture=False)
    assert d15.evaluate_status(**green) == ("LOCKED", [])
    assert d15.evaluate_status(**{**green, "fixture": True})[0] == "PARTIAL"
    assert d15.evaluate_status(**{**green, "natural": False})[0] == "PARTIAL"
    assert d15.evaluate_status(**{**green, "all_real": False})[0] == "PARTIAL"
    bad = d15.evaluate_status(**{**green, "extra_fails": ["training leakage 1"]})
    assert bad[0] == "PARTIAL" and "training leakage 1" in bad[1]


def test_prior_value_overlap_blocks_lock(cfg, train_ref):
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["values"] = [[17, 17], [17, 263]]
    res = d15.build(cfg2, allow_synthetic=True, train_ref=train_ref)
    assert res["checks"]["value_overlap_prior_rounds"] == [17, 263]
    assert any("prior-round value overlap" in r for r in res["reasons"])
