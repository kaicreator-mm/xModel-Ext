"""Positive / negative / Chinese-numeral tests for the frozen A77 scorer."""
import pytest

import scorer


def cross(**kw):
    base = dict(id="t", set="cross", dur=17, unit="分钟", amt=263, cur="人民币")
    base.update(kw)
    return base


# ---------------------------------------------------------------- Chinese numerals

@pytest.mark.parametrize("text,expected", [
    ("十七", 17),
    ("二百六十三", 263),
    ("三", 3),
    ("七十九", 79),
    ("十", 10),
    ("零", 0),
    ("一百零五", 105),
    ("一千二百", 1200),
])
def test_cn_to_int(text, expected):
    assert scorer.cn_to_int(text) == expected


@pytest.mark.parametrize("n", [12, 64, 3, 79, 17, 263, 9, 48, 11, 52, 13, 70, 100, 1000])
def test_int_to_cn_roundtrip(n):
    assert scorer.cn_to_int(scorer.int_to_cn(n)) == n


def test_extract_numbers_mixed():
    assert scorer.extract_numbers("付十七分钟和64元") == ["17", "64"]
    assert scorer.extract_numbers("没有数字") == []
    assert scorer.extract_numbers("263和二百六十三") == ["263", "263"]


def test_int_to_cn_formats():
    assert scorer.int_to_cn(17) == "十七"
    assert scorer.int_to_cn(263) == "二百六十三"
    assert scorer.int_to_cn(12) == "十二"


# ---------------------------------------------------------------- strict vs v3 tiers

def test_positive_arabic_passes_both_tiers():
    it = cross()
    v = scorer.judge(it, "需要付17分钟263人民币。")
    assert v["strict"] and v["v3"] and not v["pending"]


def test_positive_chinese_numerals_pass_v3_only():
    it = cross()
    v = scorer.judge(it, "需要付十七分钟二百六十三人民币。")
    assert not v["strict"], "strict tier must stay Arabic-only"
    assert v["v3"], "v3 tier must recognise Chinese numerals"


def test_negative_wrong_unit_fails():
    it = cross()
    v = scorer.judge(it, "需要付17年263人民币。")
    assert not v["strict"] and not v["v3"]
    assert any(t.startswith("unit:分钟>") for t in v["tags"])


def test_negative_missing_amount_fails():
    it = cross()
    v = scorer.judge(it, "需要付17分钟。")
    assert not v["strict"] and not v["v3"]
    assert "numbers" in v["tags"] or any("amount" in t for t in v["tags"])


def test_negative_swapped_binding_fails_v3():
    it = cross()
    v = scorer.judge(it, "需要付17人民币263分钟。")
    assert not v["v3"]
    assert any(t.startswith("unit:分钟>") for t in v["tags"])


def test_truncated_counts_as_failure_and_keeps_tag():
    v = scorer.judge(cross(), "需要付17分钟263人民币。", truncated=True)
    assert not v["strict"] and not v["v3"] and v["tags"] == ["truncated"]


def test_synonym_currency_accepted_by_v3_but_not_strict():
    it = cross()
    v = scorer.judge(it, "需要付17分钟263元。")
    assert not v["strict"]
    assert v["v3"]


# ---------------------------------------------------------------- retain / correction

def test_retain_verbatim_and_change():
    it = dict(id="r", set="retain", src="x")
    assert scorer.judge(it, "正在下雨。", base_output="正在下雨。")["v3"]
    v = scorer.judge(it, "下小雨。", base_output="正在下雨。")
    assert not v["v3"] and "retain_changed" in v["tags"]


def test_correction_arabic_strict_and_v3():
    it = dict(id="c", set="correction", n="250", reject="泰铢", expect="缅元")
    ok = scorer.judge(it, "不是250泰铢，是250缅元。")
    assert ok["strict"] and ok["v3"]
    wrong = scorer.judge(it, "不是250缅元，是250泰铢。")
    assert not wrong["strict"] and not wrong["v3"]


def test_correction_chinese_numerals_v3_only():
    it = dict(id="c", set="correction", n="17", reject="美元", expect="人民币")
    v = scorer.judge(it, "不是十七美元，是十七人民币。")
    assert not v["strict"]
    assert v["v3"]


def test_correction_synonym_binding():
    it = dict(id="c", set="correction", n="12", reject="日元", expect="卢布")
    v = scorer.judge(it, "不是12日币，是12卢布。")
    assert v["v3"]


# ---------------------------------------------------------------- pending rule (reimpl_v1)

def test_pending_double_bind_same_unit():
    it = cross(dur=12, unit="天", amt=64, cur="美元")
    v = scorer.judge(it, "12天12日和64美元")
    assert not v["v3"] and v["pending"] and "double_bind_dur" in v["tags"]


def test_pending_swap_ambiguous():
    it = cross(dur=12, unit="天", amt=64, cur="美元")
    v = scorer.judge(it, "12天12美元和64天64美元")
    assert not v["v3"] and v["pending"] and "swap_ambiguous" in v["tags"]


def test_clean_error_is_not_pending():
    it = cross(dur=12, unit="天", amt=64, cur="美元")
    v = scorer.judge(it, "12天和64人民币")
    assert not v["v3"] and not v["pending"]


# ---------------------------------------------------------------- score_all aggregation

def test_score_all_counts_and_unscored_sets():
    items = [
        dict(id="x00", set="cross", dur=12, unit="天", amt=64, cur="美元"),
        dict(id="c00", set="correction", n="250", reject="泰铢", expect="缅元"),
        dict(id="r00", set="retain", src="s"),
        dict(id="a00", set="action", src="s"),
        dict(id="d00", set="dev", src="s"),
    ]
    outputs = {
        "x00": {"base": "12天64美元", "alt": "十二天六十四美元"},
        "c00": {"base": "不是250泰铢，是250缅元", "alt": "不是二百五十泰铢，是二百五十缅元"},
        "r00": {"base": "same", "alt": "other"},
        "a00": {"base": "x", "alt": "x"},
        "d00": {"base": "x", "alt": "x"},
    }
    out = scorer.score_all(items, outputs, truncated={"alt": ["x00"]})
    assert out["per_method"]["base"]["strict"] == 3
    assert out["per_method"]["base"]["v3"] == 3
    assert out["per_method"]["alt"]["truncated"] == 1
    assert out["per_method"]["alt"]["strict"] == 0
    assert out["per_method"]["alt"]["v3"] == 1  # only the CN correction passes
    assert out["scored_cells"] == 6  # action+dev excluded (2 sets x 2 methods)
    assert set(out["unscored_sets"]) >= {"action", "dev"}
    assert out["scorer_version"] == scorer.SCORER_VERSION
