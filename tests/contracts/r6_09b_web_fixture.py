"""Generate deterministic Python fixtures for 09B TS parser/SSR tests.

Usage:
  PYTHONPATH=src;. python tests/contracts/r6_09b_web_fixture.py [out_json]

Default output: tests/contracts/fixtures/r6_09b_web_fixtures.json
Pure functions only (fixed `now`, fixed run ids) -> byte-identical on re-run.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.contracts import digest
from xmodel_ext.contracts.advisor_r6 import (
    advise_from_objective_facts, diff_advice, retrieve_facts, build_template_draft_from_run,
)
from tests.contracts.test_r6_experience_advisor import PID, TemplateExtractionPureTests, make_fact, _hex


def build_fixture():
    obj = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}
    pos = [
        make_fact(run_id="run-pos-1", learning_rate=0.002, seq_base=100, improved=True, plan_id="plan-pos"),
        make_fact(run_id="run-pos-2", learning_rate=0.002, seq_base=200, improved=True, plan_id="plan-pos"),
    ]
    neg = [
        make_fact(run_id="run-neg-1", learning_rate=0.05, seq_base=300, improved=False,
                  quality_outcome="REGRESSED", decision="RETAIN_BASELINE", plan_id="plan-neg"),
    ]
    facts = pos + neg

    def wrap_search(retr):
        return {
            "scope": "R6_09B_EXPERIENCE_SEARCH", "project_id": PID,
            "view_scope": retr["view_scope"], "plan_id": retr["plan_id"], "filters": retr["filters"],
            "items": retr["items"], "next": None, "limit": 50, "offset": 0,
            "matched_total": retr["matched_count"], "similar_count": retr["similar_count"],
            "no_similar_experience": retr["no_similar_experience"], "notice": retr["notice"],
            "scanned_fact_count": retr["scanned_fact_count"], "excluded_count": retr["excluded_count"],
            "exclusion_reason_counts": retr["exclusion_reason_counts"],
            "stale_matched_count": retr["stale_matched_count"],
            "run_experiences": [], "scorecards": [],
            "real_llm": "NOT_RUN", "runnable": False, "training_authorized": False, "adoption": "NOT_DETERMINED",
        }

    search_global = wrap_search(retrieve_facts(obj, facts, project_id=PID, now=1100.0))
    search_plan = wrap_search(retrieve_facts(obj, facts, project_id=PID, scope="plan",
                                             plan_id="plan-pos", now=1100.0))
    search_none = wrap_search(retrieve_facts(obj, facts, project_id=PID,
                                             filters={"hardware": "NO_SUCH_GPU_999"}, now=1100.0))

    single = advise_from_objective_facts(obj, pos[:1], project_id=PID, now=1100.0)
    before = advise_from_objective_facts(obj, facts, project_id=PID, now=1100.0,
                                         baseline_parameters={"learning_rate": 0.0005})
    lr_sug = next(s for s in before["suggestions"] if s["field"] == "learning_rate")
    rej = {
        "project_id": PID, "decision": "REJECTED", "decision_id": "dec-fixture-rej-1",
        "scope_digest": before["rejection_scope_digest"],
        "suggestion_key": lr_sug["suggestion_key"], "suggestion_id": lr_sug["suggestion_id"],
        "suppressed_keys": [lr_sug["suggestion_key"]], "suppressed_ids": [lr_sug["suggestion_id"]],
        "reason": "fixture 用户拒绝：学习率需重新验证", "created_at": 12345.0,
    }
    after = advise_from_objective_facts(obj, facts, project_id=PID, now=1100.0,
                                        baseline_parameters={"learning_rate": 0.0005}, rejections=[rej])
    reject_result = {
        "scope": "R6_09B_REJECT_ADVICE", "project_id": PID,
        "decision": {**rej, "decision_digest": digest(rej)},
        "before": before, "after": after, "diff": diff_advice(before, after),
        "facts_unchanged": True, "replayed": False, "execution_started": False,
        "training_authorized": False,
    }
    no_similar = advise_from_objective_facts(
        obj, facts, project_id=PID, filters={"hardware": "NO_SUCH_GPU_999"}, now=1100.0)

    graph = TemplateExtractionPureTests()._dirty_graph()
    run = {"id": "run-dirty-999", "run_id": "run-dirty-999", "project_id": PID, "state": "COMPLETE"}
    ext = build_template_draft_from_run(run, project_id=PID, template_id="tpl-09b-fixture",
                                        graph=graph, facts=[])
    extract_result = {**ext, "chat": None, "saved_template": None, "template_ref": None}

    forbidden_needles = [
        "D:/models/hy-mt/base.safetensors", "/mnt/data/runs/run-secret-01/output",
        "sk-live-ABCDEFGHIJKLMNOP123456", "hf_QWERTYUIOPASDFGH123456", "my-super-secret-password-999",
        "样本正文必须删除XYZ", "译文样本正文ABC", "tok-secret-1234567890",
    ]
    return {
        "schema": "r6-09b-web-fixtures-v1", "project_id": PID, "objective": obj,
        "search_global": search_global, "search_plan": search_plan, "search_none": search_none,
        "advice_suggested": before, "advice_single_observation": single,
        "advice_no_similar": no_similar, "reject_result": reject_result,
        "extract_result": extract_result, "forbidden_needles": forbidden_needles,
    }


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "tests" / "contracts" / "fixtures" / "r6_09b_web_fixtures.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(build_fixture(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    out.write_text(raw, encoding="utf-8")
    print(str(out))


if __name__ == "__main__":
    main()
