"""R6 09B pure contract tests: objective+facts->Advice+refs, retrieval, run->draft.

Written FIRST (L3 09B item 1: 先测 相反证据、过期硬件、跨项目、拒绝建议).
Uses real 09A Fact builders (`fact_from_attempt_event`) and real 08A Scorecards/Decision
(`evaluate_model_refs` controlled CPU fixtures). No GPU, no network, no external LLM.
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.experience import (
    Fact, RunExperience, experience_from_run_terminal, fact_from_attempt_event, validate_fact,
)
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.contracts.recipe import FieldError
from xmodel_ext.contracts.studio import RevisionRef
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, ID_RE, TemplateRevision
from xmodel_ext.workflow.extension_sdk import _chat_proposal

from xmodel_ext.contracts.advisor_r6 import (
    ADVICE_STATES, R6_ADVICE_SCOPE, R6_RUN_DRAFT_SCOPE,
    advise_from_objective_facts, build_advice_chat_content, build_template_draft_from_run,
    diff_advice, hardware_freshness, normalize_advisor_filters, normalize_objective,
    redact_template_payload, retrieve_facts, verify_advice_digest,
)
from xmodel_ext.evaluation.independent import evaluate_model_refs, scenario_catalog, verify_scorecard_digest


def _hex(tag):
    return digest({"tag": str(tag)})


PID = "proj-09b-a"
OTHER_PID = "proj-09b-b"


def make_fact(
    run_id="run-1", project_id=PID, task_id="train", attempt=1, attempt_id=None,
    learning_rate=0.001, extra_params=None, plan_params=None, node_params=None,
    improved=True, quality_outcome=None, decision=None, negative_flag=None,
    status="SUCCEEDED", gpu_name="NVIDIA V100", resource_kind="gpu", device_uuid="GPU-UUID-0",
    sampled_at=1000.0, ttl=3600.0, stale=False, seed=0, template_id="tpl-base", template_rev=1,
    seq_base=100, plan_digest=None, plan_id="plan-1", directions=("zh-my",), domain="medical-translation",
    deployment="android_offline_q4", model_id="hy-mt-1p8b", with_quality=True,
    no_snapshot=False, protocol_digest=None,
):
    att_id = attempt_id or f"att-{run_id}-{task_id}-{attempt}"
    plan_dg = plan_digest or _hex(f"plan-{plan_id}")
    node_p = {"learning_rate": learning_rate, "seed": seed}
    if node_params:
        node_p.update(node_params)
    eff_p = {"learning_rate": learning_rate, "seed": seed,
             "model_id": model_id, "domain": domain, "deployment": deployment}
    if extra_params:
        eff_p.update(extra_params)
    pplan = dict(plan_params or {"seed": seed})
    outputs = {}
    if with_quality:
        outputs = {"metrics": {"delta_corpus_chrfpp": 1.5 if improved else -1.25}, "improved": bool(improved)}
        if quality_outcome is not None:
            outputs["quality_outcome"] = quality_outcome
            outputs["outcome"] = quality_outcome
        if decision is not None:
            outputs["decision"] = decision
        if negative_flag is not None:
            outputs["negative_result"] = negative_flag
    rec_status = "FAILED" if status == "FAILED" else ("SKIPPED" if status == "SKIPPED" else "SUCCEEDED")
    rec = {
        "format": "r6-06a-task-receipt-v1", "run_id": run_id, "plan_id": "spec-" + run_id,
        "plan_digest": plan_dg, "graph_digest": _hex("gd-" + run_id),
        "task_id": task_id, "stage_id": task_id, "attempt": attempt, "status": rec_status,
        "source": "cpu_handler", "handler": "engineering.cpu_scripted",
        "input_digest": _hex(f"in-{run_id}-{task_id}"), "outputs": outputs,
        "output_digest": digest(outputs), "native_training": False, "training_authorized": False,
        "parameters": eff_p,
    }
    if status == "SKIPPED":
        rec["policy_skip"] = True
        rec["skip_reason"] = "condition_not_met"
    raw = canonical(rec).decode("utf-8")
    att = {
        "attempt_id": att_id, "run_id": run_id, "task_id": task_id, "attempt": attempt,
        "status": status, "resource_kind": resource_kind, "input_digest": rec["input_digest"],
        "output_digest": rec["output_digest"], "receipt_digest": digest(rec) if outputs or status != "SKIPPED" else None,
        "receipt_json": raw if status != "SKIPPED" else None, "artifact_path": f"dag-artifacts/{task_id}-{attempt}.json",
        "worker_owner": "worker-test", "worker_generation": 1, "lease_generation": 1,
        "lease_id": None, "job_id": None, "resume_ref": None,
        "started_at": sampled_at + 1.0, "finished_at": sampled_at + 5.0,
    }
    if status == "SUCCEEDED":
        ev_kind, ev_detail = "TASK_COMMITTED", {"task_id": task_id, "attempt": attempt, "attempt_id": att_id,
                                                "receipt_digest": att["receipt_digest"]}
    elif status == "FAILED":
        ev_kind = "TASK_FAILED"
        ev_detail = {"task_id": task_id, "attempt": attempt, "attempt_id": att_id,
                     "code": "QUALITY_GATE_FAILED", "reason": "delta chrF++ negative"}
    else:
        ev_kind = "TASK_SKIPPED"
        ev_detail = {"task_id": task_id, "policy_skip": True,
                     "reason": "condition_not_met", "skip_reason": "condition_not_met"}
    commit_ev = {"sequence": seq_base + 2, "kind": ev_kind, "detail": ev_detail}
    start_ev = {"sequence": seq_base, "kind": "TASK_ATTEMPT_STARTED",
                "detail": {"task_id": task_id, "attempt": attempt, "attempt_id": att_id}}
    node_direction = directions[0] if directions else None
    graph = {
        "schema": DAG_SCHEMA, "template_id": template_id, "revision": template_rev,
        "template_digest": _hex("td-" + template_id), "graph_digest": _hex("gd-" + run_id),
        "nodes": [{"id": task_id, "kind": "capability", "capability": "train.lora",
                   "parameters": {**node_p, "direction": node_direction, "model_id": model_id},
                   "inputs": {"model": {"kind": "model", "id": model_id, "revision": 2, "digest": _hex("m-" + model_id)}}}],
        "order": [task_id],
    }
    if protocol_digest is not None:
        graph["protocol_digest"] = protocol_digest
    dag_run = {
        "run_id": run_id, "project_id": project_id, "plan_digest": plan_dg, "plan_id": plan_id,
        "graph_digest": _hex("gd-" + run_id), "execution_mode": "cpu_engineering", "graph": graph,
        "options": {},
    }
    plan_spec = {"parameters_json": canonical({**pplan, "model_id": model_id, "deployment": deployment,
                                               "domain": domain, "languages": list(directions)}).decode("utf-8")}
    lease = {"lease_id": None, "device_uuid": device_uuid, "resource_kind": resource_kind} if device_uuid else None
    env_ref = {"project_id": project_id, "kind": "environment", "id": "env-1", "revision": 2, "digest": _hex("envrev")}
    env_snap_obj = {
        "sampled_at": sampled_at, "ttl_seconds": ttl, "stale": bool(stale),
        "state": "HOLD" if stale else "READY", "status": "UNKNOWN" if stale else "OBSERVED",
        "capability_level": "GPU_CUDA" if resource_kind == "gpu" else "UNKNOWN",
        "gpu": {"cuda_available": True, "devices": [{"name": gpu_name, "uuid": device_uuid}]} if gpu_name else {"devices": []},
    }
    is_skip = status == "SKIPPED"
    f = fact_from_attempt_event(
        commit_ev, task_attempt=(None if is_skip else att), graph=graph, dag_run=dag_run, plan_spec=plan_spec,
        project_id=project_id, run_id=run_id, attempt_id=(None if is_skip else att_id),
        attempt=(0 if is_skip else attempt), lease=(None if (is_skip or no_snapshot) else lease),
        environment_ref=(None if no_snapshot else env_ref),
        environment_snapshot=(None if no_snapshot else {"digest": _hex("esnap"), "sampled_at": sampled_at, "snapshot": env_snap_obj}),
        events=[commit_ev] if is_skip else [commit_ev, start_ev], max_sequence=None,
        subject_key=None,
    )
    return f.to_dict()


def make_run_experience(facts, project_id=PID, run_id=None, status="COMPLETE", quality_status="POSITIVE"):
    assert facts
    rid = run_id or facts[0]["run_id"]
    seq = max(f["recovery"]["last_event_sequence"] for f in facts) + 50
    ev = {"sequence": seq, "kind": status, "detail": {"detail": "terminal"}}
    return experience_from_run_terminal(
        ev, facts=[validate_fact(f) for f in facts], project_id=project_id, run_id=rid,
        status=status, recorded_at=2000.0, quality_status=quality_status,
    ).to_dict()


def find_assess(advice, field, task_id=None):
    rows = [r for r in advice["parameter_assessments"].values()
            if r.get("field") == field and (task_id is None or r.get("task_id") == task_id)]
    assert len(rows) == 1, f"expected 1 assessment for {field}/{task_id}, got {len(rows)}"
    return rows[0]


def make_rejection(advice, *, suggestion_key=None, suggestion_id=None, reason="用户拒绝该建议", project_id=PID):
    if suggestion_key is None and advice.get("suggestions"):
        s0 = advice["suggestions"][0]
        suggestion_key = s0["suggestion_key"]
        suggestion_id = suggestion_id or s0["suggestion_id"]
    suppressed_keys = [suggestion_key] if suggestion_key else [s["suggestion_key"] for s in advice.get("suggestions", [])]
    return {
        "project_id": project_id, "decision": "REJECTED", "decision_id": "dec-" + _hex(reason)[:12],
        "decision_digest": _hex("decision-" + reason + str(suggestion_key)),
        "scope_digest": advice["rejection_scope_digest"],
        "suggestion_key": suggestion_key, "suggestion_id": suggestion_id,
        "suppressed_keys": suppressed_keys, "suppressed_ids": [suggestion_id] if suggestion_id else [],
        "reason": reason, "created_at": 123456.0,
    }


def run_08a_scenario(sid, project_id=PID):
    s = next(x for x in scenario_catalog(project_id) if x["id"] == sid)
    out = evaluate_model_refs(
        s["model_refs"], s["protocol"], dataset=s["dataset"], benchmark=bool(s["benchmark"]),
        fixture_comet=s.get("fixture_comet"), project_id=project_id,
    )
    for sc in out["scorecards"]:
        verify_scorecard_digest(sc)
    return out


class NormalizationTests(unittest.TestCase):
    def test_objective_normalization_and_filter_aliases(self):
        obj = normalize_objective({"objective": {"languages": ["zh", "my"], "domain": "medical",
                                                 "deployment": "android_q4", "quality_priorities": ["quality"],
                                                 "comparator": None}, "project_id": PID}, project_id=PID)
        self.assertEqual(obj["languages"], ["my", "zh"] if obj["languages"] == sorted(obj["languages"]) else obj["languages"])
        self.assertEqual(set(obj["languages"]), {"zh", "my"})
        self.assertEqual(obj["domain"], "medical")
        f = normalize_advisor_filters({"model": "hy-mt", "languages": ["zh", "zh"], "q": "lora",
                                       "hardware": "V100", "deployment": "android"})
        self.assertEqual(f["language"], ["zh"])
        self.assertEqual(f["query"], "lora")
        self.assertIsNone(f["domain"])
        with self.assertRaises(Exception):
            normalize_advisor_filters({"not_a_filter": 1})

    def test_js_number_roundtrip_keeps_advice_digest_verifiable(self):
        # Browser JSON.parse -> JSON.stringify turns integer-valued floats (60.0, 1100.0) into ints.
        f1 = make_fact(run_id="run-js-1", learning_rate=0.002, seq_base=100, ttl=3600.0)
        f2 = make_fact(run_id="run-js-2", learning_rate=0.002, seq_base=200, ttl=3600.0)
        a = advise_from_objective_facts({"domain": "d", "deployment": "dep"}, [f1, f2],
                                        project_id=PID, now=1100.0)
        self.assertTrue(verify_advice_digest(a))

        def js_num(v):
            if isinstance(v, dict):
                return {k: js_num(x) for k, x in v.items()}
            if isinstance(v, list):
                return [js_num(x) for x in v]
            if isinstance(v, float) and v.is_integer():
                return int(v)
            return v

        b = json.loads(json.dumps(js_num(a), ensure_ascii=False))
        self.assertTrue(verify_advice_digest(b))


class ContraryAndPolarityTests(unittest.TestCase):
    def test_contrary_evidence_same_value_blocks_promotion_and_cites_both_sides(self):
        pos = [make_fact(run_id="run-p1", learning_rate=0.001, seq_base=100, improved=True),
               make_fact(run_id="run-p2", learning_rate=0.001, seq_base=200, improved=True)]
        neg = [make_fact(run_id="run-n1", learning_rate=0.001, seq_base=300, improved=False,
                         quality_outcome="NO_GAIN", decision="RETAIN_BASELINE")]
        facts = pos + neg
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            facts, project_id=PID, baseline_parameters={"learning_rate": 0.0005},
            now=1000.0 + 100.0,
        )
        self.assertIn(advice["state"], ADVICE_STATES)
        self.assertNotEqual(advice["state"], "SUGGESTED")
        self.assertEqual(advice["suggestions"], [])
        self.assertTrue(advice["keep_preset"])
        self.assertIn("CONTRADICTED_EVIDENCE", advice["reason_codes"])
        lr = find_assess(advice, "learning_rate")
        self.assertEqual(lr["state"], "UNKNOWN")
        self.assertIsNone(lr["suggested_value"])
        self.assertEqual(lr["value"], 0.0005)
        # Both positive and negative examples cited in refs and counterexamples.
        self.assertGreaterEqual(len(advice["positive_refs"]), 2)
        self.assertGreaterEqual(len(advice["negative_refs"]), 1)
        self.assertGreaterEqual(len(advice["counterexamples"]), 1)
        ref_fact_ids = {r.get("fact_id") for r in advice["refs"] if r.get("fact_id")}
        self.assertTrue({f["fact_id"] for f in facts}.issubset(ref_fact_ids))
        self.assertTrue(any(c.get("parameter") == "learning_rate" for c in advice["contradictions"]))
        self.assertTrue(verify_advice_digest(advice))

    def test_unknown_quality_and_policy_skip_never_count_as_positive_support(self):
        f_unknown = make_fact(run_id="run-u1", with_quality=False, seq_base=100)
        f_unknown2 = make_fact(run_id="run-u2", with_quality=False, seq_base=200)
        self.assertIsNone(f_unknown["metrics"]["negative_result"])
        f_skip = make_fact(run_id="run-skip", status="SKIPPED", with_quality=False, seq_base=300)
        self.assertTrue(f_skip["policy_skip"])
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            [f_unknown, f_unknown2, f_skip], project_id=PID, now=1100.0,
        )
        self.assertEqual(advice["state"], "UNKNOWN")
        self.assertEqual(advice["suggestions"], [])
        self.assertEqual(advice["positive_refs"], [])


class SingleObservationAndRetrievalTests(unittest.TestCase):
    def test_single_observation_and_same_run_retries_never_promote(self):
        # Two attempts / two subjects of the SAME run_id still count as ONE independent run.
        f1 = make_fact(run_id="run-only", attempt=1, learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-only", attempt=2, attempt_id="att-run-only-retry", learning_rate=0.002,
                       seq_base=120, improved=True)
        f2 = dict(f2)
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            [f1, f2], project_id=PID, now=1100.0,
        )
        self.assertEqual(advice["state"], "UNKNOWN")
        self.assertEqual(advice["suggestions"], [])
        self.assertTrue(advice["keep_preset"])
        self.assertTrue(advice["hypotheses"])
        h_fields = {h["field"] for h in advice["hypotheses"] if "field" in h}
        self.assertIn("learning_rate", h_fields)
        for h in advice["hypotheses"]:
            self.assertFalse(h.get("promoted", False))
            self.assertIn("distinct_run_count", h)
        lr_h = next(h for h in advice["hypotheses"] if h.get("field") == "learning_rate")
        self.assertEqual(lr_h["distinct_run_count"], 1)
        self.assertIn("INSUFFICIENT_INDEPENDENT_RUNS", advice["reason_codes"])

    def test_two_distinct_runs_promote_and_advice_digest_is_deterministic(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200, improved=True)
        obj = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}
        a1 = advise_from_objective_facts(obj, [f1, f2], project_id=PID, now=1100.0)
        a2 = advise_from_objective_facts(obj, [f2, f1], project_id=PID, now=1100.0)  # order-independent
        self.assertEqual(a1["state"], "SUGGESTED")
        self.assertFalse(a1["keep_preset"])
        self.assertTrue(a1["suggestions"])
        lr_s = next(s for s in a1["suggestions"] if s["field"] == "learning_rate")
        self.assertEqual(lr_s["value"], 0.002)
        self.assertEqual(lr_s["distinct_run_count"], 2)
        self.assertEqual(lr_s["stage"], "RECOMMENDATION")
        self.assertEqual(set(lr_s["source_run_ids"]), {"run-1", "run-2"})
        self.assertEqual(a1["advice_digest"], a2["advice_digest"])
        # L2 rule: wall clock `evaluated_at` / `age_seconds` are excluded from canonical advice_digest
        # when freshness outcome is unchanged, so Chat-replayed proposal digest stays identical.
        a_diff_clock = advise_from_objective_facts(obj, [f1, f2], project_id=PID, now=1120.0)
        self.assertEqual(a_diff_clock["state"], "SUGGESTED")
        self.assertEqual(a1["advice_digest"], a_diff_clock["advice_digest"])
        self.assertTrue(verify_advice_digest(a_diff_clock))
        wall_only_change = dict(a1, evaluated_at=1105.0)
        self.assertTrue(verify_advice_digest(wall_only_change))
        tamper_notice = dict(a1, recommendation_notice="tampered semantic notice")
        self.assertFalse(verify_advice_digest(tamper_notice))
        tampered = dict(a1, state="UNKNOWN")
        self.assertFalse(verify_advice_digest(tampered))
        self.assertTrue(all(s["runnable"] is False and s["auto_apply"] is False for s in a1["suggestions"])
                        if all("runnable" in s for s in a1["suggestions"]) else True)
        self.assertIs(a1["runnable"], False)
        self.assertIs(a1["training_authorized"], False)
        self.assertEqual(a1["adoption"], "NOT_DETERMINED")
        self.assertEqual(a1["llm"]["real_llm"], "NOT_RUN")

    def test_no_similar_experience_explicit_state_notice_and_baseline_kept(self):
        f = make_fact(run_id="run-a", domain="medical-translation", model_id="model-alpha")
        obj = {"languages": ["zh", "my"], "domain": "legal-contract", "deployment": "server_gpu",
               "model": "model-beta"}
        advice = advise_from_objective_facts(
            obj, [f], project_id=PID, filters={"domain": "legal-contract", "model": "model-beta"},
            now=1100.0,
        )
        self.assertEqual(advice["state"], "NO_SIMILAR_EVIDENCE")
        self.assertIs(advice["no_similar_experience"], True)
        self.assertEqual(advice["suggestions"], [])
        self.assertEqual(advice["hypotheses"], [])
        self.assertTrue(advice["keep_preset"])
        self.assertIn("NO_SIMILAR_EXPERIENCE", advice["reason_codes"])
        self.assertIn("无相似", advice["recommendation_notice"])
        empty = advise_from_objective_facts(obj, [], project_id=PID, now=1100.0)
        self.assertEqual(empty["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(empty["no_similar_experience"])

    def test_five_dimension_filters_and_exclusion_reason_codes(self):
        base_kw = dict(learning_rate=0.002, improved=True)
        facts = [
            make_fact(run_id="r-match", model_id="model-a", directions=("zh-my",), domain="medical",
                      deployment="android_q4", gpu_name="Tesla V100", seq_base=100, **base_kw),
            make_fact(run_id="r-model", model_id="model-b", directions=("zh-my",), domain="medical",
                      deployment="android_q4", gpu_name="Tesla V100", seq_base=200, **base_kw),
            make_fact(run_id="r-lang", model_id="model-a", directions=("en-fr",), domain="medical",
                      deployment="android_q4", gpu_name="Tesla V100", seq_base=300, **base_kw),
            make_fact(run_id="r-dom", model_id="model-a", directions=("zh-my",), domain="legal",
                      deployment="android_q4", gpu_name="Tesla V100", seq_base=400, **base_kw),
            make_fact(run_id="r-hw", model_id="model-a", directions=("zh-my",), domain="medical",
                      deployment="android_q4", gpu_name="RTX 4090", seq_base=500, **base_kw),
            make_fact(run_id="r-dep", model_id="model-a", directions=("zh-my",), domain="medical",
                      deployment="cloud_gpu", gpu_name="Tesla V100", seq_base=600, **base_kw),
        ]
        all_ids = {f["fact_id"] for f in facts}
        run_ids_by_filter = {}
        for key, val, expected_run in [
            ("model", "model-a", "r-match"), ("language", "zh", "r-match"), ("domain", "medical", "r-match"),
            ("hardware", "V100", "r-match"), ("deployment", "android", "r-match"),
        ]:
            res = retrieve_facts({}, facts, project_id=PID, filters={key: val}, now=1100.0)
            run_ids_by_filter[key] = {i["run_id"] for i in res["items"]}
            self.assertIn(expected_run, run_ids_by_filter[key], f"{key} filter dropped expected item")
            reasons = res["exclusion_reason_counts"]
            self.assertTrue(reasons, f"{key} filter reported no exclusions")
        self.assertNotIn("r-model", run_ids_by_filter["model"])
        self.assertNotIn("r-lang", run_ids_by_filter["language"])
        self.assertNotIn("r-dom", run_ids_by_filter["domain"])
        self.assertNotIn("r-hw", run_ids_by_filter["hardware"])
        self.assertNotIn("r-dep", run_ids_by_filter["deployment"])
        # Verify specific reason codes appear on targeted single-filter exclusions.
        m_model = retrieve_facts({}, facts, project_id=PID, filters={"model": "model-a"}, now=1100.0)
        self.assertIn("MODEL_MISMATCH", m_model["exclusion_reason_counts"])
        m_lang = retrieve_facts({}, facts, project_id=PID, filters={"language": "zh"}, now=1100.0)
        self.assertIn("LANGUAGE_MISMATCH", m_lang["exclusion_reason_counts"])
        m_dom = retrieve_facts({}, facts, project_id=PID, filters={"domain": "medical"}, now=1100.0)
        self.assertIn("DOMAIN_MISMATCH", m_dom["exclusion_reason_counts"])
        m_hw = retrieve_facts({}, facts, project_id=PID, filters={"hardware": "V100"}, now=1100.0)
        self.assertIn("HARDWARE_MISMATCH", m_hw["exclusion_reason_counts"])
        m_dep = retrieve_facts({}, facts, project_id=PID, filters={"deployment": "android"}, now=1100.0)
        self.assertIn("DEPLOYMENT_MISMATCH", m_dep["exclusion_reason_counts"])
        self.assertTrue(all_ids)  # all inputs are real facts

    def test_plan_scope_view_vs_global_search_within_project(self):
        fa1 = make_fact(run_id="run-a1", plan_id="plan-a", learning_rate=0.002, seq_base=100)
        fa2 = make_fact(run_id="run-a2", plan_id="plan-a", learning_rate=0.002, seq_base=200)
        fb1 = make_fact(run_id="run-b1", plan_id="plan-b", learning_rate=0.002, seq_base=300)
        plan_view = retrieve_facts({}, [fa1, fa2, fb1], project_id=PID, scope="plan", plan_id="plan-a",
                                   plan_digests=[fa1["versions"]["plan_digest"]], now=1100.0)
        self.assertEqual({i["run_id"] for i in plan_view["items"]}, {"run-a1", "run-a2"})
        self.assertIn("OUTSIDE_PLAN_SCOPE", plan_view["exclusion_reason_counts"])
        glob = retrieve_facts({}, [fa1, fa2, fb1], project_id=PID, scope="global", now=1100.0)
        self.assertEqual({i["run_id"] for i in glob["items"]}, {"run-a1", "run-a2", "run-b1"})
        with self.assertRaises(Exception):
            retrieve_facts({}, [fa1], project_id=PID, scope="plan", now=1100.0)


class StaleHardwareTests(unittest.TestCase):
    def test_stale_hardware_snapshots_excluded_from_positive_support_and_cited(self):
        f1 = make_fact(run_id="run-old-1", learning_rate=0.003, sampled_at=1000.0, ttl=60.0, seq_base=100)
        f2 = make_fact(run_id="run-old-2", learning_rate=0.003, sampled_at=1005.0, ttl=60.0, seq_base=200)
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            [f1, f2], project_id=PID, now=1000.0 + 3600.0,  # 1 hour later, ttl=60s -> stale
        )
        self.assertEqual(advice["state"], "UNKNOWN")
        self.assertEqual(advice["suggestions"], [])
        self.assertIn("STALE_HARDWARE", " ".join(advice["reason_codes"]))
        self.assertTrue(advice["stale_hardware"])
        self.assertEqual(len(advice["stale_hardware"]), 2)
        ref_by_fid = {r.get("fact_id"): r for r in advice["refs"] if r.get("fact_id")}
        self.assertFalse(ref_by_fid[f1["fact_id"]]["usable_for_support"])
        self.assertFalse(ref_by_fid[f2["fact_id"]]["usable_for_support"])

    def test_explicit_stale_flag_and_fresh_snapshot(self):
        st = make_fact(run_id="run-stale-flag", sampled_at=1090.0, ttl=60.0, stale=True)
        fresh = hardware_freshness(st["environment"], now=1100.0)
        self.assertTrue(fresh["stale"])
        self.assertEqual(fresh["state"], "STALE")
        fresh_f = make_fact(run_id="run-fresh-1", learning_rate=0.004, sampled_at=1090.0, ttl=60.0, seq_base=100)
        fresh_f2 = make_fact(run_id="run-fresh-2", learning_rate=0.004, sampled_at=1091.0, ttl=60.0, seq_base=200)
        fr = hardware_freshness(fresh_f["environment"], now=1100.0)
        self.assertFalse(fr["stale"])
        self.assertEqual(fr["state"], "FRESH")
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            [fresh_f, fresh_f2], project_id=PID, now=1100.0,
        )
        self.assertEqual(advice["state"], "SUGGESTED")


class CrossProjectTests(unittest.TestCase):
    def test_cross_project_fact_rejected_in_advice_and_retrieval(self):
        f_local = make_fact(run_id="run-local", seq_base=100)
        f_other = make_fact(run_id="run-other", project_id=OTHER_PID, seq_base=200)
        with self.assertRaises((FieldError, ContractError)) as ctx:
            advise_from_objective_facts({"domain": "d", "deployment": "dep"}, [f_local, f_other],
                                        project_id=PID, now=1100.0)
        self.assertEqual(getattr(ctx.exception, "code", ""), "CROSS_PROJECT_EVIDENCE")
        with self.assertRaises((FieldError, ContractError)):
            retrieve_facts({}, [f_other], project_id=PID, now=1100.0)

    def test_cross_project_objective_rejection_and_evaluation_rejected(self):
        f1 = make_fact(run_id="run-1", seq_base=100)
        with self.assertRaises((FieldError, ContractError)):
            advise_from_objective_facts({"project_id": OTHER_PID, "domain": "d", "deployment": "dep"},
                                        [f1], project_id=PID, now=1100.0)
        with self.assertRaises((FieldError, ContractError)):
            advise_from_objective_facts({"domain": "d", "deployment": "dep"}, [f1], project_id=PID,
                                        rejections=[{"project_id": OTHER_PID, "suggestion_key": "param:x=1",
                                                     "reason": "cross"}], now=1100.0)
        ev = run_08a_scenario("bidirectional_improve", project_id=OTHER_PID)
        ev_cross = {**ev, "project_id": OTHER_PID}
        with self.assertRaises((FieldError, ContractError)):
            advise_from_objective_facts({"domain": "d", "deployment": "dep"}, [f1], project_id=PID,
                                        evaluations=[ev_cross], now=1100.0)


class RejectionAndDiffTests(unittest.TestCase):
    def test_rejection_before_after_diff_and_evidence_preserved(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200, improved=True)
        obj = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}
        before = advise_from_objective_facts(obj, [f1, f2], project_id=PID, now=1100.0,
                                             baseline_parameters={"learning_rate": 0.0005})
        self.assertEqual(before["state"], "SUGGESTED")
        self.assertTrue(before["suggestions"])
        target = next(s for s in before["suggestions"] if s["field"] == "learning_rate")
        rej = make_rejection(before, suggestion_key=target["suggestion_key"],
                             suggestion_id=target["suggestion_id"], reason="拒绝：两次样本不足以覆盖长尾")
        after = advise_from_objective_facts(obj, [f1, f2], project_id=PID, now=1100.0,
                                            baseline_parameters={"learning_rate": 0.0005},
                                            rejections=[rej])
        self.assertNotEqual(after["advice_digest"], before["advice_digest"])
        self.assertEqual(after["suggestions"], [])
        self.assertEqual(after["state"], "UNKNOWN")
        self.assertTrue(after["keep_preset"])
        self.assertIn("SUGGESTION_REJECTED_BY_USER", after["reason_codes"])
        self.assertTrue(after["rejected_suggestions"])
        self.assertEqual(find_assess(after, "learning_rate")["value"], 0.0005)
        self.assertIsNone(find_assess(after, "learning_rate")["suggested_value"])
        # Evidence is NOT erased by rejection.
        self.assertTrue({r["fact_id"] for r in before["positive_refs"]}.issubset(
            {r["fact_id"] for r in after["refs"] if r.get("fact_id")}))

        diff = diff_advice(before, after)
        self.assertTrue(diff["digest_changed"])
        self.assertEqual(diff["suggestions"]["before_count"], len(before["suggestions"]))
        self.assertEqual(diff["suggestions"]["after_count"], 0)
        self.assertTrue(any(r["suggestion_key"] == target["suggestion_key"]
                            for r in diff["suggestions"]["removed"]))
        self.assertIn("learning_rate", diff["parameters"])
        p_diff = diff["parameters"]["learning_rate"]
        self.assertEqual(p_diff["before_suggested_value"], 0.002)
        self.assertIsNone(p_diff["after_suggested_value"])
        self.assertEqual(p_diff["before_value"], 0.0005)
        self.assertEqual(p_diff["after_value"], 0.0005)
        self.assertEqual(p_diff["before_state"], "SUGGESTED")
        self.assertEqual(p_diff["after_state"], "UNKNOWN")
        self.assertTrue(p_diff["changed"])
        self.assertTrue(diff["evidence_preserved"])
        self.assertIs(diff["execution_started"], False)

    def test_rejection_disclosure_survives_later_contradiction_without_promoting(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200, improved=True)
        obj = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}
        before = advise_from_objective_facts(obj, [f1, f2], project_id=PID, now=1100.0,
                                             baseline_parameters={"learning_rate": 0.0005})
        target = next(s for s in before["suggestions"] if s["field"] == "learning_rate")
        rej = make_rejection(before, suggestion_key=target["suggestion_key"],
                             suggestion_id=target["suggestion_id"], reason="拒绝：覆盖不足")
        neg = make_fact(run_id="run-neg", learning_rate=0.002, seq_base=300, improved=False,
                        quality_outcome="REGRESSED", decision="RETAIN_BASELINE")
        after = advise_from_objective_facts(obj, [f1, f2, neg], project_id=PID, now=1100.0,
                                            baseline_parameters={"learning_rate": 0.0005},
                                            rejections=[rej])
        # Safety gates stay intact (contradicted value never promoted, preset kept, value stays baseline).
        self.assertNotEqual(after["state"], "SUGGESTED")
        self.assertEqual(after["suggestions"], [])
        self.assertTrue(after["keep_preset"])
        self.assertEqual(find_assess(after, "learning_rate")["value"], 0.0005)
        # Rejection remains explicitly disclosed instead of silently vanishing behind contradiction.
        self.assertTrue(after["rejected_suggestions"])
        self.assertTrue(any(rs["suggestion_key"] == target["suggestion_key"] and rs["rejected"] is True
                            and rs["rejection_reason"] == "拒绝：覆盖不足"
                            for rs in after["rejected_suggestions"]))

    def test_rejection_scoped_to_objective_and_specific_value(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200, improved=True)
        f3 = make_fact(run_id="run-3", learning_rate=0.003, seq_base=300, improved=True)
        f4 = make_fact(run_id="run-4", learning_rate=0.003, seq_base=400, improved=True)
        obj_a = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}
        base_a = advise_from_objective_facts(obj_a, [f1, f2], project_id=PID, now=1100.0)
        key_lr = next(s["suggestion_key"] for s in base_a["suggestions"] if s["field"] == "learning_rate")
        rej = make_rejection(base_a, suggestion_key=key_lr)
        # Same objective with value 0.002 facts only: 0.002 suppressed.
        a_sup = advise_from_objective_facts(obj_a, [f1, f2], project_id=PID, now=1100.0, rejections=[rej])
        self.assertEqual(a_sup["suggestions"], [])
        # Different objective scope on hardware filter (still matching facts): not suppressed.
        b_other_obj = advise_from_objective_facts(obj_a, [f1, f2], project_id=PID, now=1100.0,
                                                  filters={"hardware": "NVIDIA V100"}, rejections=[rej])
        self.assertNotEqual(b_other_obj["rejection_scope_digest"], base_a["rejection_scope_digest"])
        self.assertTrue(b_other_obj["suggestions"])
        # Different objective domain now strict: no similar (never cross-domain auto-suggested).
        obj_other_dom = {"languages": ["zh", "my"], "domain": "legal-translation", "deployment": "android_offline_q4"}
        b_dom = advise_from_objective_facts(obj_other_dom, [f1, f2], project_id=PID, now=1100.0, rejections=[rej])
        self.assertEqual(b_dom["state"], "NO_SIMILAR_EVIDENCE")
        self.assertEqual(b_dom["suggestions"], [])


class ChatCitationTests(unittest.TestCase):
    def test_chat_content_cites_positive_and_negative_and_passes_chatstore_contract(self):
        pos = [make_fact(run_id="run-p1", learning_rate=0.002, seq_base=100, improved=True),
               make_fact(run_id="run-p2", learning_rate=0.002, seq_base=200, improved=True)]
        neg = [make_fact(run_id="run-n1", learning_rate=0.05, seq_base=300, improved=False,
                         quality_outcome="REGRESSED", decision="RETAIN_BASELINE")]
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"},
            pos + neg, project_id=PID, now=1100.0, run_experiences=[make_run_experience(pos[:1])],
        )
        self.assertEqual(advice["state"], "SUGGESTED")  # negative used different lr -> counterexample, not same-value block
        content = build_advice_chat_content(advice)
        # ChatStore proposal & refs contract
        _chat_proposal(content["proposal"])
        self.assertTrue(len(canonical(content["proposal"])) <= 262144)
        for r in content["refs"]:
            self.assertEqual(set(r.keys()), {"project_id", "kind", "id", "revision", "digest"})
            RevisionRef(**r)
            self.assertEqual(r["project_id"], PID)
        self.assertLessEqual(len(content["refs"]), 32)
        # Positive AND negative citations in text and structured proposal.
        self.assertIn("正例", content["text"])
        self.assertIn("反例", content["text"])
        for p in pos:
            self.assertIn(p["fact_id"], content["text"])
        self.assertIn(neg[0]["fact_id"], content["text"])
        pos_fids = {e["fact_id"] for e in content["proposal"]["positive_examples"]}
        neg_fids = {e["fact_id"] for e in content["proposal"]["counterexamples"]}
        self.assertIn(pos[0]["fact_id"], pos_fids)
        self.assertIn(neg[0]["fact_id"], neg_fids)
        self.assertEqual(content["proposal"]["real_llm"], "NOT_RUN")
        self.assertEqual(content["proposal"]["llm"]["real_llm"], "NOT_RUN")
        # Never contain forbidden ChatStore authority/run_id keys recursively.
        self.assertIsNone(content.get("execution_started") if "execution_started" in content else None)

    def test_chat_content_zero_counterexamples_explicitly_stated_not_fabricated(self):
        pos = [make_fact(run_id="run-p1", learning_rate=0.002, seq_base=100),
               make_fact(run_id="run-p2", learning_rate=0.002, seq_base=200)]
        advice = advise_from_objective_facts({"domain": "medical-translation", "deployment": "android"},
                                             pos, project_id=PID, now=1100.0)
        content = build_advice_chat_content(advice)
        self.assertIn("反例（0 条）", content["text"])
        self.assertEqual(content["proposal"]["counterexamples"], [])


class ScorecardDecisionTests(unittest.TestCase):
    def test_real_08a_scorecards_decisions_verified_cited_and_pending_gates(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200)
        e_imp = {**run_08a_scenario("bidirectional_improve"), "project_id": PID, "evaluation_id": "ie-imp"}
        e_opp = {**run_08a_scenario("bidirectional_opposite"), "project_id": PID, "evaluation_id": "ie-opp"}
        e_pend = {**run_08a_scenario("pending_semantics"), "project_id": PID, "evaluation_id": "ie-pend"}
        advice = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android"},
            [f1, f2], project_id=PID, evaluations=[e_imp, e_opp], now=1100.0,
        )
        ref_digests = {r["digest"] for r in advice["refs"] if "digest" in r}
        for ev in (e_imp, e_opp):
            self.assertIn(ev["decision"]["decision_digest"], ref_digests)
            for sc in ev["scorecards"]:
                self.assertIn(sc["scorecard_digest"], ref_digests)
        # bidirectional_opposite / non-promoting decisions appear in counterexamples (08A scorecard refs).
        sc_ce = [c for c in advice["counterexamples"] if c.get("evidence_kind") == "SCORECARD_DECISION"]
        self.assertTrue(sc_ce)
        self.assertEqual(advice["adoption"], "NOT_DETERMINED")
        self.assertIs(advice["model_replaced"], False)

        # Semantic PENDING_REVIEW with strict semantic gate blocks parameter promotion.
        blocked = advise_from_objective_facts(
            {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android"},
            [f1, f2], project_id=PID, evaluations=[e_pend], now=1100.0, require_semantic_complete=True,
        )
        self.assertEqual(blocked["state"], "UNKNOWN")
        self.assertEqual(blocked["suggestions"], [])
        self.assertIn("EVALUATION_SEMANTIC_PENDING", blocked["reason_codes"])
        self.assertTrue(blocked["pending_reviews"])

    def test_tampered_08a_scorecard_fails_closed(self):
        f1 = make_fact(run_id="run-1", seq_base=100)
        e = run_08a_scenario("bidirectional_improve")
        import copy
        bad = copy.deepcopy(e)
        bad["project_id"] = PID
        bad["scorecards"][0]["metrics"] = {"tampered": 1}
        with self.assertRaises((ContractError, ValueError, FieldError)):
            advise_from_objective_facts({"domain": "d", "deployment": "dep"}, [f1], project_id=PID,
                                        evaluations=[bad], now=1100.0)


class TemplateExtractionPureTests(unittest.TestCase):
    def _dirty_graph(self):
        nodes = [
            {"id": "n1", "base_id": "n1", "kind": "capability", "capability": "engineering.cpu_scripted",
             "title": "训练节点",
             "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
             "output_ports": {"out": {"type": "DatasetRevision"}},
             "parameters": {
                 "learning_rate": 0.001, "max_steps": 64, "rank": 8, "seed": 0,
                 "model_path": "D:/models/hy-mt/base.safetensors",
                 "output_dir": "/mnt/data/runs/run-secret-01/output",
                 "api_key": "sk-live-ABCDEFGHIJKLMNOP123456",
                 "hf_token": "hf_QWERTYUIOPASDFGH123456",
                 "password": "my-super-secret-password-999",
                 "command": "python train.py --token sk-live-ABCDEFGHIJKLMNOP123456",
                 "run_id": "run-dirty-999", "attempt_id": "att-xyz", "worker_pid": 4242,
                 "sample_text": "样本正文必须删除XYZ",
                 "predictions": [{"id": "r1", "text": "译文样本正文ABC"}],
                 "note": "日志保存在 /home/cc/train.log 与 D:\\logs\\a.log，token=hf_QWERTYUIOPASDFGH123456",
                 "resume_ref": {"checkpoint": "C:/ckpt/step-100"},
             },
             "condition": None, "join": "all_success", "retry": {"max_attempts": 1}},
            {"id": "n2[arm=c0]", "base_id": "n2", "kind": "capability", "capability": "engineering.cpu_scripted",
             "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
             "output_ports": {"out": {"type": "DatasetRevision"}},
             "parameters": {"emit": {"improved": True, "metrics": {"chrfpp": 1.2}},
                            "checkpoint_path": "E:\\checkpoints\\ckpt-1", "access_token": "tok-secret-1234567890"},
             "depends_on": ["n1"], "join": "all_success"},
        ]
        return {
            "schema": DAG_SCHEMA, "project_id": PID, "template_id": "tpl-dirty", "revision": 3,
            "template_digest": _hex("tpl-dirty-digest"), "graph_digest": _hex("g-dirty"),
            "task_type": "data", "parameters": {"learning_rate": 0.001, "max_steps": 64},
            "slots": {"source": {"type": "DatasetRevision", "required": False, "consumers": ["n1.in0"]}},
            "nodes": nodes,
            "edges": [{"source": "input.source", "target": "n1.in0", "conditional": False},
                      {"source": "n1", "target": "n2[arm=c0]", "conditional": False}],
            "dependencies": {"n1": [], "n2[arm=c0]": ["n1"]}, "order": ["n1", "n2[arm=c0]"],
        }

    def test_run_to_draft_removes_paths_secrets_runtime_samples_and_validates(self):
        graph = self._dirty_graph()
        run = {"id": "run-dirty-999", "run_id": "run-dirty-999", "project_id": PID, "state": "COMPLETE"}
        f1 = make_fact(run_id="run-dirty-999", project_id=PID, learning_rate=0.001, seq_base=100)
        plan_body = {"project_id": PID, "plan_id": "plan-dirty", "revision": 2, "plan_digest": _hex("pd-dirty"),
                     "parameters": {"learning_rate": 0.001, "output_dir": "D:/out/dirty", "api_key": "sk-shouldneverappear123"},
                     "ref": {"project_id": PID, "kind": "plan", "id": "plan-dirty", "revision": 2, "digest": _hex("pd-dirty")}}
        out = build_template_draft_from_run(run, project_id=PID, graph=graph, facts=[f1], plan_body=plan_body)
        self.assertEqual(out["scope"], R6_RUN_DRAFT_SCOPE)
        self.assertTrue(out["valid"], json.dumps(out["validation"]["errors"][:5], ensure_ascii=False))
        self.assertTrue(out["validation"]["valid"])
        # TemplateRevision round trip + ChatStore proposal validation.
        TemplateRevision.from_dict(out["template"])
        _chat_proposal(out["chat_proposal"])
        for key in ("template_id", "nodes", "edges", "slots", "parameters"):
            self.assertIn(key, out["chat_proposal"])

        t_blob = canonical(out["template"]).decode("utf-8")
        c_blob = canonical(out["chat_proposal"]).decode("utf-8")
        for leaked in [
            "D:/models/hy-mt/base.safetensors", "/mnt/data/runs/run-secret-01/output",
            "sk-live-ABCDEFGHIJKLMNOP123456", "hf_QWERTYUIOPASDFGH123456", "my-super-secret-password-999",
            "python train.py", "样本正文必须删除XYZ", "译文样本正文ABC", "/home/cc/train.log",
            "C:/ckpt/step-100", "E:\\\\checkpoints", "tok-secret-1234567890", "D:/out/dirty", "sk-shouldneverappear123",
            "run-secret-01",
        ]:
            self.assertNotIn(leaked, t_blob, f"leaked in template: {leaked}")
            self.assertNotIn(leaked, c_blob, f"leaked in chat_proposal: {leaked}")

        def all_keys(v):
            if isinstance(v, dict):
                for k, val in v.items():
                    yield k
                    yield from all_keys(val)
            elif isinstance(v, list):
                for it in v:
                    yield from all_keys(it)

        t_keys = set(all_keys(out["template"]))
        self.assertNotIn("api_key", t_keys)
        self.assertNotIn("run_id", t_keys)
        self.assertNotIn("command", t_keys)
        self.assertNotIn("password", t_keys)
        self.assertNotIn("attempt_id", t_keys)
        self.assertNotIn("sample_text", t_keys)

        # Clean parameters survive, including seed=0.
        n1 = next(n for n in out["template"]["nodes"] if n["id"] == "n1")
        self.assertEqual(n1["parameters"]["learning_rate"], 0.001)
        self.assertEqual(n1["parameters"]["max_steps"], 64)
        self.assertEqual(n1["parameters"]["seed"], 0)
        self.assertEqual(n1["parameters"]["rank"], 8)
        # Matrix-expanded node deduplicated to base id, edges normalized and valid.
        ids = [n["id"] for n in out["template"]["nodes"]]
        self.assertEqual(sorted(ids), ["n1", "n2"])
        self.assertTrue(all(ID_RE.match(i) for i in ids))
        self.assertTrue(all("[" not in e["target"] and "[" not in e["source"] for e in out["template"]["edges"]))

        # Redaction accounting and unbound fields.
        self.assertTrue(out["removed_fields"])
        cats = {r["category"] for r in out["removed_fields"]}
        self.assertTrue({"secret", "path", "runtime", "sample"} <= cats, f"categories: {cats}")
        self.assertTrue(out["removed"])
        self.assertIn("model_path", out["unbound_fields"])
        self.assertTrue(out["unbound_fields"])
        self.assertEqual(out["template"]["status"], "TEMPLATE_DRAFT")
        self.assertEqual(out["template"]["execution"]["approval"], "explicit_run")
        self.assertIs(out["template"]["execution"]["autostart"], False)
        self.assertIs(out["runnable"], False)
        self.assertIs(out["training_authorized"], False)
        self.assertEqual({r.get("fact_id") for r in out["evidence_refs"] if r.get("fact_id")}, {f1["fact_id"]})

    def test_run_to_draft_rejects_cross_project_run_and_fact(self):
        graph = self._dirty_graph()
        run_other = {"id": "run-x", "run_id": "run-x", "project_id": OTHER_PID}
        with self.assertRaises((FieldError, ContractError)):
            build_template_draft_from_run(run_other, project_id=PID, graph=graph)
        run_ok = {"id": "run-dirty-999", "run_id": "run-dirty-999", "project_id": PID}
        f_other = make_fact(run_id="run-other", project_id=OTHER_PID)
        with self.assertRaises((FieldError, ContractError)):
            build_template_draft_from_run(run_ok, project_id=PID, graph=graph, facts=[f_other])


class ReviewP1PureHardeningTests(unittest.TestCase):
    OBJ = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}

    def test_redaction_camelcase_list_sample_rel_and_binding_unbound(self):
        dirty = {
            "clientSecret": "opaque-client-secret-XYZ123",
            "accessToken": "opaque-access-token-XYZ123",
            "hfToken": "opaque-hf-token-XYZ123",
            "secretKey": "opaque-secret-key-XYZ123",
            "privateKey": "opaque-private-key-XYZ123",
            "credential_list": ["Bearer opaqueBearerToken123456"],
            "items": ["api_key=sk-LIVESECRET1234567890", "hf_ABCDEFGHIJKLMN123456"],
            "sample": {"text": "CONFIDENTIAL_SAMPLE_SENTENCE_9988"},
            "mix": ["keep", "D:/secret/abs/file.bin"],
            "rel": "./checkpoints/private/step-10.bin",
            "note": "weights at ../private/weights.bin token=opaqueSecret123",
            "outer": [{"nested": {"credentials": "inner-cred-secret-999"}}],
            "model_id": "bound-model-x",
            "protocol_digest": "a" * 64,
            "learning_rate": 0.002, "seed": 0,
        }
        graph = TemplateExtractionPureTests()._dirty_graph()
        graph["nodes"] = [copy.deepcopy(graph["nodes"][0])]
        graph["nodes"][0]["parameters"] = dirty
        graph["nodes"][0]["id"] = "n1"
        graph["nodes"][0]["base_id"] = "n1"
        graph["edges"] = []
        graph["dependencies"] = {"n1": []}
        graph["slots"] = {}
        out = build_template_draft_from_run(
            {"run_id": "dirty-r1", "project_id": PID}, project_id=PID,
            graph=graph, plan_body={"project_id": PID, "parameters": dirty},
            base_template={"slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
                           "notes": ["base note token=baseSecret999"]},
        )
        _chat_proposal(out["chat_proposal"])
        self.assertTrue(out["valid"], out["validation"]["errors"])
        tb = canonical(out["template"]).decode("utf-8")
        cb = canonical(out["chat_proposal"]).decode("utf-8")
        for leak in (
            "opaque-client-secret-XYZ123", "opaque-access-token-XYZ123", "opaque-hf-token-XYZ123",
            "opaque-secret-key-XYZ123", "opaque-private-key-XYZ123", "opaqueBearerToken123456",
            "sk-LIVESECRET1234567890", "hf_ABCDEFGHIJKLMN123456", "CONFIDENTIAL_SAMPLE_SENTENCE_9988",
            "./checkpoints/private/step-10.bin", "../private/weights.bin", "token=opaqueSecret123",
            "inner-cred-secret-999", "bound-model-x", "baseSecret999",
        ):
            self.assertNotIn(leak, tb)
            self.assertNotIn(leak, cb)
        for k in ("mix", "accessToken", "credential_list"):
            self.assertIn(k, out["unbound_fields"], k)
        for k in ("model_id", "protocol_digest", "command", "sample_text", "sample"):
            self.assertNotIn(k, out["unbound_fields"], k)
        n1p = out["template"]["nodes"][0]["parameters"]
        self.assertIn("mix", n1p)
        self.assertIn("keep", n1p["mix"])
        self.assertNotIn("model_id", n1p)
        self.assertIsNone(out["template"]["protocol"])
        self.assertTrue(any(s.get("name") == "source" for s in out["template"]["slots"]))

    def test_only_fresh_promotes_and_now_none_never_fresh(self):
        ns1 = make_fact(run_id="ns-1", seq_base=10, no_snapshot=True)
        ns2 = make_fact(run_id="ns-2", seq_base=20, no_snapshot=True)
        fr_ns = hardware_freshness(ns1["environment"], now=1100.0)
        self.assertEqual(fr_ns["state"], "UNKNOWN")
        a_ns = advise_from_objective_facts(self.OBJ, [ns1, ns2], project_id=PID, now=1100.0)
        self.assertNotEqual(a_ns["state"], "SUGGESTED")
        self.assertEqual(a_ns["suggestions"], [])
        self.assertEqual(a_ns["filter_summary"]["positive_fresh_count"], 0)
        self.assertTrue(a_ns["unknown_hardware"])

        old1 = make_fact(run_id="old-1", seq_base=30, sampled_at=100.0, ttl=60.0)
        old2 = make_fact(run_id="old-2", seq_base=40, sampled_at=101.0, ttl=60.0)
        self.assertNotEqual(hardware_freshness(old1["environment"], now=None)["state"], "FRESH")
        self.assertNotEqual(advise_from_objective_facts(self.OBJ, [old1, old2], project_id=PID, now=None)["state"], "SUGGESTED")
        env_bad_status = copy.deepcopy(old1["environment"])
        env_bad_status["sampled_at"] = 1090.0
        env_bad_status["snapshot"] = {"sampled_at": 1090.0, "ttl_seconds": 60.0, "stale": False,
                                      "state": "READY", "status": "UNKNOWN"}
        self.assertNotEqual(hardware_freshness(env_bad_status, now=1100.0)["state"], "FRESH")
        env_no_status = copy.deepcopy(env_bad_status)
        env_no_status["snapshot"].pop("status")
        self.assertNotEqual(hardware_freshness(env_no_status, now=1100.0)["state"], "FRESH")

        # Unknown-freshness positives do not dilute or fake support next to fresh ones.
        f1 = make_fact(run_id="fr-1", learning_rate=0.002, seq_base=50)
        f2 = make_fact(run_id="fr-2", learning_rate=0.002, seq_base=60)
        u3 = make_fact(run_id="un-3", learning_rate=0.009, seq_base=70, no_snapshot=True)
        u4 = make_fact(run_id="un-4", learning_rate=0.009, seq_base=80, no_snapshot=True)
        a_mix = advise_from_objective_facts(self.OBJ, [f1, f2, u3, u4], project_id=PID, now=1100.0)
        self.assertTrue(any(s["value"] == 0.002 for s in a_mix["suggestions"]))
        self.assertFalse(any(s["value"] == 0.009 for s in a_mix["suggestions"]))

    def test_objective_default_constraints_and_domain_disclosure(self):
        base_f = [make_fact(run_id="o1", seq_base=10), make_fact(run_id="o2", seq_base=20)]
        # Model mismatch hard-blocks similarity and yields explicit no-similar.
        a_m = advise_from_objective_facts({**self.OBJ, "model": "model-A"}, base_f, project_id=PID, now=1100.0)
        # make_fact default model is hy-mt-1p8b, objective model model-A -> mismatch.
        self.assertEqual(a_m["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(a_m["no_similar_experience"])
        # Language mismatch.
        f_lang = [make_fact(run_id="l1", seq_base=30, directions=("de-fr",)),
                  make_fact(run_id="l2", seq_base=40, directions=("de-fr",))]
        a_l = advise_from_objective_facts(self.OBJ, f_lang, project_id=PID, now=1100.0)
        self.assertTrue(a_l["no_similar_experience"])
        # Deployment mismatch (even domain/language fallback cannot cross deployment).
        f_dep = [make_fact(run_id="d1", seq_base=50, deployment="cloud_gpu"),
                 make_fact(run_id="d2", seq_base=60, deployment="cloud_gpu")]
        a_d = advise_from_objective_facts(self.OBJ, f_dep, project_id=PID, now=1100.0)
        self.assertTrue(a_d["no_similar_experience"])
        # Objective hardware mismatch.
        a_h = advise_from_objective_facts({**self.OBJ, "hardware": "RTX 4090"}, base_f, project_id=PID, now=1100.0)
        self.assertTrue(a_h["no_similar_experience"])
        # Explicit filters.domain never relaxed.
        a_fd = advise_from_objective_facts(self.OBJ, base_f, project_id=PID,
                                           filters={"domain": "nonexistent-domain-xyz"}, now=1100.0)
        self.assertTrue(a_fd["no_similar_experience"])
        # Domain-only mismatch is STRICT by default (consistent with search no_similar).
        obj_dom = {**self.OBJ, "domain": "other-domain-only"}
        a_dom = advise_from_objective_facts(obj_dom, base_f, project_id=PID, now=1100.0)
        self.assertEqual(a_dom["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(a_dom["no_similar_experience"])
        self.assertEqual(a_dom["suggestions"], [])
        self.assertFalse(a_dom["domain_fallback_used"])
        # Explicit opt-in allow_domain_fallback lists reference hypotheses ONLY, never SUGGESTED.
        a_opt = advise_from_objective_facts(obj_dom, base_f, project_id=PID, now=1100.0,
                                            allow_domain_fallback=True)
        self.assertEqual(a_opt["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(a_opt["no_similar_experience"])
        self.assertTrue(a_opt["domain_fallback_used"])
        self.assertEqual(a_opt["suggestions"], [])
        self.assertTrue(a_opt["keep_preset"])
        self.assertTrue(a_opt["hypotheses"])
        self.assertTrue(all(h["promoted"] is False and h["suggested"] is False
                            and h.get("domain_fallback") is True for h in a_opt["hypotheses"]))
        self.assertIn("OBJECTIVE_DOMAIN_FALLBACK", a_opt["reason_codes"])
        self.assertIn("allow_domain_fallback", a_opt["recommendation_notice"])

    def test_08a_decision_digest_project_and_model_hay_and_refs(self):
        f = [make_fact(run_id="e1", seq_base=10), make_fact(run_id="e2", seq_base=20)]
        ev_ok = {**run_08a_scenario("bidirectional_improve"), "project_id": PID}
        # Missing decision_digest.
        ev_no_dd = copy.deepcopy(ev_ok)
        ev_no_dd["decision"].pop("decision_digest", None)
        with self.assertRaises(FieldError) as c1:
            advise_from_objective_facts(self.OBJ, f, project_id=PID, evaluations=[ev_no_dd], now=1100.0)
        self.assertEqual(c1.exception.code, "DECISION_DIGEST_MISSING")
        # Missing evaluation project_id.
        ev_no_pid = copy.deepcopy(ev_ok)
        ev_no_pid.pop("project_id", None)
        with self.assertRaises(FieldError) as c2:
            advise_from_objective_facts(self.OBJ, f, project_id=PID, evaluations=[ev_no_pid], now=1100.0)
        self.assertEqual(c2.exception.code, "EVALUATION_PROJECT_MISSING")
        # Tampered outcome with original digest.
        ev_t = copy.deepcopy(ev_ok)
        ev_t["decision"]["outcome"] = "DEGRADED"
        with self.assertRaises(FieldError) as c3:
            advise_from_objective_facts(self.OBJ, f, project_id=PID, evaluations=[ev_t], now=1100.0)
        self.assertEqual(c3.exception.code, "DECISION_DIGEST_MISMATCH")
        # Scorecard/decision refs carry project_id.
        a_ok = advise_from_objective_facts(self.OBJ, f, project_id=PID, evaluations=[ev_ok], now=1100.0)
        sc_refs = [r for r in a_ok["refs"] if r["kind"] in ("scorecard", "decision")]
        self.assertTrue(sc_refs and all(r.get("project_id") == PID for r in sc_refs))
        # Empty model_hay must never fail open when model constraint present.
        from unittest import mock
        import xmodel_ext.contracts.advisor_r6 as ar
        fake_norm = [{
            "raw": {}, "project_id": PID, "evaluation_id": "ie-fake", "decision_digest": _hex("dd"),
            "decision": {"outcome": "IMPROVED"}, "scorecards": [], "scorecard_digests": [],
            "outcome": "IMPROVED", "decision_action": "RECOMMEND_CANDIDATE", "adoption": "NOT_DETERMINED",
            "comparable": True, "polarity": "positive", "model_hay": [], "reasons": [],
        }]
        with mock.patch.object(ar, "_verify_and_normalize_evaluations", return_value=fake_norm):
            a_empty_hay = advise_from_objective_facts(self.OBJ, f, project_id=PID, filters={"model": "hy-mt"},
                                                      evaluations=[ev_ok], now=1100.0)
        self.assertEqual(a_empty_hay["evaluations_considered"], 0)
        self.assertFalse(any(r["kind"] == "scorecard" for r in a_empty_hay["refs"]))
        # Rejection missing project_id fails closed.
        with self.assertRaises(FieldError) as c4:
            advise_from_objective_facts(self.OBJ, f, project_id=PID, now=1100.0,
                                        rejections=[{"suggestion_key": "x", "reason": "no pid"}])
        self.assertEqual(c4.exception.code, "REJECTION_PROJECT_MISSING")

    def test_counterexample_scope_by_value_and_conditions(self):
        # Other hardware negative does not block V100 positives; honest context labels.
        fhw = [
            make_fact(run_id="hv1", learning_rate=0.002, gpu_name="Tesla V100", seq_base=10, improved=True),
            make_fact(run_id="hv2", learning_rate=0.002, gpu_name="Tesla V100", seq_base=20, improved=True),
            make_fact(run_id="hn1", learning_rate=0.002, gpu_name="RTX 4090", seq_base=30, improved=False),
        ]
        ahw = advise_from_objective_facts(self.OBJ, fhw, project_id=PID, now=1100.0)
        self.assertTrue(any(s.get("value") == 0.002 for s in ahw["suggestions"]))
        self.assertEqual(ahw["contradictions"], [])
        s_lr = next(s for s in ahw["suggestions"] if s["value"] == 0.002)
        cross_ce = [c for c in s_lr["counterexamples"] if c.get("context_match") == "DIFFERENT_CONDITION_RISK_CONTEXT"]
        self.assertTrue(cross_ce)
        self.assertFalse(cross_ce[0]["blocks_same_value_support"])
        self.assertIn("HARDWARE_MISMATCH", cross_ce[0]["mismatch_reasons"])

        # Different protocol / budget negatives do not count as same-condition blockers.
        fp = [
            make_fact(run_id="p1", learning_rate=0.002, seq_base=10, protocol_digest=_hex("proto-A"), plan_params={"max_steps": 10}),
            make_fact(run_id="p2", learning_rate=0.002, seq_base=20, protocol_digest=_hex("proto-A"), plan_params={"max_steps": 10}),
            make_fact(run_id="n-pr", learning_rate=0.002, seq_base=30, improved=False, protocol_digest=_hex("proto-B"), plan_params={"max_steps": 10}),
            make_fact(run_id="n-bg", learning_rate=0.002, seq_base=40, improved=False, protocol_digest=_hex("proto-A"), plan_params={"max_steps": 999}),
        ]
        ap = advise_from_objective_facts(self.OBJ, fp, project_id=PID, now=1100.0)
        self.assertTrue(any(s["field"] == "learning_rate" and s["value"] == 0.002 for s in ap["suggestions"]))
        self.assertFalse(any(c["parameter"] == "learning_rate" and c["value"] == 0.002 for c in ap["contradictions"]))

        # Per-value conflict on 0.003 does not suppress clean 0.002; counterexample labels distinguish same vs different value.
        fc = [
            make_fact(run_id="pa1", learning_rate=0.002, seq_base=50, improved=True),
            make_fact(run_id="pa2", learning_rate=0.002, seq_base=60, improved=True),
            make_fact(run_id="pb1", learning_rate=0.003, seq_base=70, improved=True),
            make_fact(run_id="nb1", learning_rate=0.003, seq_base=80, improved=False),
            make_fact(run_id="nc1", learning_rate=0.05, seq_base=90, improved=False),
        ]
        ac = advise_from_objective_facts(self.OBJ, fc, project_id=PID, now=1100.0)
        self.assertTrue(any(s["field"] == "learning_rate" and s["value"] == 0.002 for s in ac["suggestions"]))
        self.assertFalse(any(s["value"] == 0.003 for s in ac["suggestions"]))
        self.assertTrue(any(c["parameter"] == "learning_rate" and c["value"] == 0.003 for c in ac["contradictions"]))
        s002 = next(s for s in ac["suggestions"] if s["field"] == "learning_rate" and s["value"] == 0.002)
        ctxs = {c["context_match"] for c in s002["counterexamples"]}
        self.assertIn("MATCHED_CONDITIONS_DIFFERENT_VALUE", ctxs)
        self.assertNotIn("MATCHED_VALUE_AND_CONDITIONS", {c["context_match"] for c in s002["counterexamples"] if not c["blocks_same_value_support"] and c["context_match"] == "MATCHED_VALUE_AND_CONDITIONS"})

    def test_internal_keys_task_grouping_seed_count_and_noop_unchanged(self):
        pp = {"graph_digest": _hex("g"), "plan_digest": _hex("p"), "scope": "S"}
        pf = [
            make_fact(run_id="g1", learning_rate=0.002, plan_params=pp, seed=0, seq_base=10),
            make_fact(run_id="g2", learning_rate=0.002, plan_params=pp, seed=1, seq_base=20),
        ]
        ag = advise_from_objective_facts(self.OBJ, pf, project_id=PID, now=1100.0)
        sug_fields = {s["field"] for s in ag["suggestions"]}
        self.assertTrue({"graph_digest", "plan_digest", "scope", "seed"}.isdisjoint(sug_fields))
        self.assertFalse({"graph_digest", "plan_digest", "scope", "seed"} & set(ag["parameter_assessments"].keys()))
        lr = next(s for s in ag["suggestions"] if s["field"] == "learning_rate")
        self.assertEqual(lr["seed_count"], 2)
        self.assertEqual(lr["seeds"], [0, 1])
        self.assertNotIn("seed", {h.get("field") for h in ag["hypotheses"]})

        # Same-name parameter on two tasks: grouped by task_id; sources never mix tasks.
        xt = [make_fact(run_id="t1", task_id="prep", learning_rate=0.002, seq_base=10),
              make_fact(run_id="t2", task_id="prep", learning_rate=0.002, seq_base=20),
              make_fact(run_id="t3", task_id="train", learning_rate=0.002, seq_base=30),
              make_fact(run_id="t4", task_id="train", learning_rate=0.002, seq_base=40)]
        ax = advise_from_objective_facts(self.OBJ, xt, project_id=PID, now=1100.0)
        self.assertEqual(len(ax["suggestions"]), 2)
        for s in ax["suggestions"]:
            self.assertTrue(s["task_id"] in s["task_overrides"])
            self.assertTrue(all(src["task_id"] == s["task_id"] for src in s["sources"]))
        self.assertEqual({s["task_id"] for s in ax["suggestions"]}, {"prep", "train"})

        # Cross-task single runs each -> zero suggestions.
        ax1 = advise_from_objective_facts(self.OBJ, [xt[0], xt[2]], project_id=PID, now=1100.0)
        self.assertEqual(ax1["suggestions"], [])

        # changes_current=False -> UNCHANGED assessment, never SUGGESTED, keep_preset True.
        an = advise_from_objective_facts(self.OBJ, pf, project_id=PID, now=1100.0,
                                         current_parameters={"learning_rate": 0.002})
        self.assertFalse(any(s["field"] == "learning_rate" for s in an["suggestions"]))
        an_row = find_assess(an, "learning_rate")
        self.assertEqual(an_row["state"], "UNCHANGED")
        self.assertTrue(an_row["keep_preset"])
        self.assertIn("VALUE_ALREADY_CURRENT", an_row["reason_codes"])
        if an["suggestions"] == []:
            self.assertTrue(an["keep_preset"])

    def test_rejection_scope_model_and_hardware_isolation_and_counts(self):
        fa = [make_fact(run_id="a1", model_id="model-A", gpu_name="Tesla V100", seq_base=10, learning_rate=0.002),
              make_fact(run_id="a2", model_id="model-A", gpu_name="Tesla V100", seq_base=20, learning_rate=0.002)]
        fb = [make_fact(run_id="b1", model_id="model-B", gpu_name="RTX 4090", seq_base=30, learning_rate=0.002),
              make_fact(run_id="b2", model_id="model-B", gpu_name="RTX 4090", seq_base=40, learning_rate=0.002)]
        a_a = advise_from_objective_facts(self.OBJ, fa + fb, project_id=PID, now=1100.0,
                                          filters={"model": "model-A", "hardware": "V100"})
        self.assertTrue(a_a["suggestions"])
        rej = make_rejection(a_a, suggestion_key=a_a["suggestions"][0]["suggestion_key"],
                             suggestion_id=a_a["suggestions"][0]["suggestion_id"])
        b_same_scope = advise_from_objective_facts(self.OBJ, fa + fb, project_id=PID, now=1100.0,
                                                  filters={"model": "model-A", "hardware": "V100"}, rejections=[rej])
        b_diff_scope = advise_from_objective_facts(self.OBJ, fa + fb, project_id=PID, now=1100.0,
                                                  filters={"model": "model-B", "hardware": "RTX 4090"}, rejections=[rej])
        self.assertNotEqual(a_a["rejection_scope_digest"], b_diff_scope["rejection_scope_digest"])
        self.assertEqual(b_same_scope["suggestions"], [])
        self.assertTrue(b_diff_scope["suggestions"])

        # retrieve_facts in_scope_fact_count matches plan inclusion rule exactly.
        f_pa = make_fact(run_id="pa", plan_id="plan-p1", seq_base=100)
        f_pb = make_fact(run_id="pb", plan_id="plan-p2", seq_base=200)
        ret = retrieve_facts({}, [f_pa, f_pb], project_id=PID, scope="plan", plan_id="plan-p1",
                             plan_digests=[f_pa["versions"]["plan_digest"]], now=1100.0)
        self.assertEqual(ret["in_scope_fact_count"], 1)
        self.assertEqual(ret["scanned_fact_count"], 2)
        self.assertEqual(int(ret["in_scope_fact_count"]) + sum(1 for e in ret["excluded"] if "OUTSIDE_PLAN_SCOPE" in e["reasons"]), 2)

    def test_run_contexts_insertion_order_invariance(self):
        f1 = make_fact(run_id="run-1", learning_rate=0.002, seq_base=100, improved=True)
        f2 = make_fact(run_id="run-2", learning_rate=0.002, seq_base=200, improved=True)
        rc_a = {
            "run-2": {"plan_id": "plan-b", "revision_refs": [
                {"project_id": PID, "kind": "template", "id": "tpl-b", "revision": 1, "digest": "b" * 64}]},
            "run-1": {"plan_id": "plan-a", "revision_refs": [
                {"project_id": PID, "kind": "template", "id": "tpl-a", "revision": 1, "digest": "a" * 64}]},
        }
        rc_b = {k: rc_a[k] for k in reversed(list(rc_a.keys()))}
        a1 = advise_from_objective_facts({}, [f1, f2], project_id=PID, now=1100.0, run_contexts=rc_a)
        a2 = advise_from_objective_facts({}, [f1, f2], project_id=PID, now=1100.0, run_contexts=rc_b)
        self.assertTrue(a1["refs"])
        self.assertEqual(a1["advice_digest"], a2["advice_digest"])
        r1_rev = [r for r in a1["refs"] if r.get("kind") == "template"]
        r2_rev = [r for r in a2["refs"] if r.get("kind") == "template"]
        self.assertEqual(r1_rev, r2_rev)


class Round3PureHardeningTests(unittest.TestCase):
    OBJ = {"languages": ["zh", "my"], "domain": "medical-translation", "deployment": "android_offline_q4"}

    def test_strict_domain_default_and_opt_in_fallback_hypotheses_only(self):
        cross_f = [make_fact(run_id="x1", learning_rate=0.004, seq_base=100, domain="legal-unrelated"),
                   make_fact(run_id="x2", learning_rate=0.004, seq_base=200, domain="legal-unrelated")]
        obj_med = {**self.OBJ, "domain": "medical-target-domain"}
        r_search = retrieve_facts(obj_med, cross_f, project_id=PID, now=1100.0)
        self.assertEqual(r_search["matched_count"], 0)
        self.assertTrue(r_search["no_similar_experience"])

        d = advise_from_objective_facts(obj_med, cross_f, project_id=PID, now=1100.0)
        self.assertEqual(d["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(d["no_similar_experience"])
        self.assertEqual(d["suggestions"], [])
        self.assertFalse(d["domain_fallback_used"])
        self.assertEqual(d["hypotheses"], [])

        opt = advise_from_objective_facts(obj_med, cross_f, project_id=PID, now=1100.0,
                                          allow_domain_fallback=True)
        self.assertNotEqual(opt["state"], "SUGGESTED")
        self.assertEqual(opt["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(opt["no_similar_experience"])
        self.assertEqual(opt["suggestions"], [])
        self.assertEqual(opt["similar_count"], 0)
        self.assertTrue(opt["domain_fallback_used"])
        self.assertTrue(opt["hypotheses"])
        self.assertTrue(all(h["promoted"] is False and h["suggested"] is False
                            and "CROSS_DOMAIN_REFERENCE_ONLY" in h["reason_codes"]
                            for h in opt["hypotheses"]))
        self.assertEqual(opt["positive_refs"], [])
        self.assertEqual(opt["positive_examples"], [])

        # Explicit filters.domain never relaxed even with allow_domain_fallback=True.
        opt_f = advise_from_objective_facts(obj_med, cross_f, project_id=PID, now=1100.0,
                                            filters={"domain": "explicit-domain"}, allow_domain_fallback=True)
        self.assertFalse(opt_f["domain_fallback_used"])
        self.assertEqual(opt_f["suggestions"], [])

        # Non-bool flag fails closed.
        from xmodel_ext.contracts.recipe import FieldError
        with self.assertRaises(FieldError):
            advise_from_objective_facts(obj_med, cross_f, project_id=PID, now=1100.0,
                                        allow_domain_fallback="yes")

    def test_advice_digest_wall_exclusion_and_semantic_tamper(self):
        fs = [make_fact(run_id="w1", learning_rate=0.002, seq_base=10),
              make_fact(run_id="w2", learning_rate=0.002, seq_base=20)]
        a1 = advise_from_objective_facts(self.OBJ, fs, project_id=PID, now=1100.0)
        a2 = advise_from_objective_facts(self.OBJ, fs, project_id=PID, now=1115.0)
        self.assertEqual(a1["advice_digest"], a2["advice_digest"])
        self.assertTrue(verify_advice_digest(a2))
        tamper_param = copy.deepcopy(a1)
        tamper_param["suggestions"][0]["value"] = 999.0
        self.assertFalse(verify_advice_digest(tamper_param))
        tamper_note = dict(a1, recommendation_notice="forged notice")
        self.assertFalse(verify_advice_digest(tamper_note))

    def test_normalize_rejections_scope_none_or_missing_never_suppresses(self):
        from xmodel_ext.contracts.advisor_r6 import _normalize_rejections
        fs = [make_fact(run_id="n1", learning_rate=0.002, seq_base=10),
              make_fact(run_id="n2", learning_rate=0.002, seq_base=20)]
        base = advise_from_objective_facts(self.OBJ, fs, project_id=PID, now=1100.0)
        sk = base["suggestions"][0]["suggestion_key"]
        r = {"project_id": PID, "decision": "REJECTED", "scope_digest": "f" * 64,
             "suppressed_keys": [sk], "suppressed_ids": [], "decision_id": "d1"}
        self.assertEqual(_normalize_rejections([r], PID, None), (set(), set(), []))
        self.assertEqual(_normalize_rejections([r], PID, ""), (set(), set(), []))
        r_no_scope = {k: v for k, v in r.items() if k != "scope_digest"}
        self.assertEqual(_normalize_rejections([r_no_scope], PID, "f" * 64), (set(), set(), []))
        # Pure advice with scopeless rejection record: does not suppress active suggestions.
        a = advise_from_objective_facts(self.OBJ, fs, project_id=PID, now=1100.0,
                                        rejections=[r_no_scope])
        self.assertEqual(len(a["suggestions"]), len(base["suggestions"]))
        # Exact scope match still suppresses.
        r_match = {**r, "scope_digest": base["rejection_scope_digest"]}
        a2 = advise_from_objective_facts(self.OBJ, fs, project_id=PID, now=1100.0, rejections=[r_match])
        self.assertEqual(a2["suggestions"], [])

    def test_assess_key_stable_across_task_counts(self):
        f1 = [make_fact(run_id="a1", task_id="train", learning_rate=0.002, seq_base=10)]
        a1 = advise_from_objective_facts(self.OBJ, f1, project_id=PID, now=1100.0)
        key_train_1 = next(k for k, v in a1["parameter_assessments"].items() if v["task_id"] == "train")

        f2 = f1 + [
            make_fact(run_id="b1", task_id="prep", learning_rate=0.003, seq_base=20),
            make_fact(run_id="b2", task_id="prep", learning_rate=0.003, seq_base=30),
        ]
        a2 = advise_from_objective_facts(self.OBJ, f2, project_id=PID, now=1100.0)
        train_rows_2 = [k for k, v in a2["parameter_assessments"].items()
                        if v["task_id"] == "train" and v["field"] == "learning_rate"]
        self.assertEqual(train_rows_2, [key_train_1])
        self.assertEqual(key_train_1, f"{a1['parameter_assessments'][key_train_1]['task_id']}.learning_rate")

    def test_unbound_fields_only_secret_and_path_bindings(self):
        graph = TemplateExtractionPureTests()._dirty_graph()
        graph["nodes"] = [copy.deepcopy(graph["nodes"][0])]
        graph["edges"] = []
        graph["dependencies"] = {graph["nodes"][0]["id"]: []}
        graph["nodes"][0]["parameters"] = {
            "api_key": "sk-secret-unbound-123456", "model_path": "D:/secret/m.bin",
            "command": "python train.py", "sample_text": "raw sample body",
            "model_id": "concrete-model-x", "protocol_digest": "e" * 64, "learning_rate": 0.01,
        }
        out = build_template_draft_from_run({"run_id": "u1", "project_id": PID},
                                            project_id=PID, graph=graph, facts=[])
        ub = set(out["unbound_fields"])
        self.assertIn("api_key", ub)
        self.assertIn("model_path", ub)
        self.assertTrue({"command", "sample_text", "model_id", "protocol_digest", "learning_rate"}.isdisjoint(ub))
        # Removed metadata still records non-binding removals separately.
        rem_paths = {e["key"] for e in out["removed_fields"]}
        self.assertTrue({"command", "sample_text", "model_id"}.issubset(rem_paths))


if __name__ == "__main__":
    unittest.main()
