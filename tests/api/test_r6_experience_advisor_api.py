"""R6 09B HTTP/service integration tests on real ApplicationService + SQLite.

Mounts `create_experience_advisor_router` onto real `create_app(svc)` (no edit to
`api/__init__.py`, `service.py`, `state.py`). Uses real 05C plan pin/confirm/run,
real 06A engine execution, real 09A Fact/RunExperience projection, real 08A
IndependentEvaluationService persistence, real 01D ChatStore and real 05B
template validation/revision stores. CPU only; real external LLM and GPU NOT_RUN.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import RunSpec, canonical, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, TemplateRevision
from xmodel_ext.evaluation.independent import get_independent_evaluation_service, scenario_catalog
from xmodel_ext.workflow.engine import prepare_dag_graph, run_dag_graph
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.experience_advisor import (
    ExperienceAdvisorService, create_experience_advisor_router, get_experience_advisor_service, ExperienceAdvisorError,
)
from xmodel_ext.workflow.service import ApplicationService


def _emit_node(nid, emit, params=None, deps=()):
    p = {"emit": emit}
    if params:
        p.update(params)
    return {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": p, "depends_on": list(deps),
    }


def _http_post(hc, path, body, expected=None):
    r = hc.post(path, json=body)
    assert r.status_code < 400, f"{path} -> {r.status_code}: {r.text[:1200]}"
    if expected is not None:
        assert r.status_code == expected, f"{path} expected {expected} got {r.status_code}"
    return r.json()


def _wait_run_terminal(hc, pid, run_id, *, want="COMPLETE", timeout=40.0):
    pb = f"/api/v1/projects/{pid}"
    deadline = time.monotonic() + timeout
    resumes = 0
    last = None
    while time.monotonic() < deadline:
        st = hc.get(f"{pb}/runs/{run_id}")
        assert st.status_code == 200, st.text
        last = st.json()
        if last["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
            assert last["state"] == want, f"run {run_id} state {last['state']} != {want}: {str(last)[:400]}"
            return last
        tasks = last.get("tasks") or []
        if last["state"] == "INTERRUPTED" and resumes < 3 and tasks and all(t.get("status") == "PENDING" for t in tasks):
            rb = {"action": "resume", "background": True}
            if isinstance(last.get("generation"), int):
                rb["expected_generation"] = last["generation"]
            rr = hc.post(f"{pb}/runs/{run_id}/actions", json=rb)
            assert rr.status_code in (200, 409), rr.text
            resumes += 1
            time.sleep(0.2)
            continue
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} did not reach {want}: {str(last)[:400]}")


class ExperienceAdvisorApiTests(unittest.TestCase):
    def setUp(self):
        tmp_parent = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
        try:
            tmp_parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            tmp_parent = None
        self.tmp = tempfile.TemporaryDirectory(
            prefix="09b-apitest-", dir=str(tmp_parent) if tmp_parent is not None else None,
            ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        (self.root / "approved").mkdir()
        self.svc = ApplicationService(self.root / "state", approved_roots=(self.root / "approved",))
        # Use stock create_app(svc) WITHOUT manual include_router (verifies P1-10 built-in wiring).
        self.app = create_app(self.svc)
        self.advisor = get_experience_advisor_service(self.svc)
        self.hc = TestClient(self.app, base_url="http://127.0.0.1")
        self.pid = _http_post(self.hc, "/api/v1/projects", {"name": "09B主项目", "domain": "translation"})["id"]
        self.other_pid = _http_post(self.hc, "/api/v1/projects", {"name": "09B隔离项目", "domain": "translation"})["id"]
        self.pb = f"/api/v1/projects/{self.pid}"
        self.eb = f"{self.pb}/experience-advisor"
        obj_put = self.hc.put(self.pb + "/objectives/default", json={
            "languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4",
            "quality_priorities": ["quality"],
        })
        self.assertEqual(obj_put.status_code, 200, obj_put.text)
        obj_res = self.hc.get(self.pb + "/objectives/default")
        assert obj_res.status_code == 200, obj_res.text
        self.objective_record = obj_res.json()

    def tearDown(self):
        for key in ("_r6_05c_plan_authority",):
            obj = self.svc.__dict__.get(key)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        self.advisor.close()
        self.svc.close()
        self.tmp.cleanup()

    # ---- real 05C/06A plan helpers ----

    def _fresh_env_ref(self, pid, eid="env-fresh", sampled_at=None):
        cache = self.__dict__.setdefault("_fresh_envs", {})
        key = (pid, eid)
        if key in cache:
            return cache[key]
        self.svc.environment_register(pid, {"project_id": pid, "id": eid, "name": f"fresh-{eid}", "transport": "local"})
        env_ref = self.svc.environments.get_environment(pid, eid).ref.to_dict()
        sa = float(time.time()) if sampled_at is None else float(sampled_at)
        snap = CapabilitySnapshot.from_dict({
            "project_id": pid, "environment_id": eid, "transport": "local",
            "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
            "cuda_available": True, "sampled_at": sa, "ttl_seconds": 3600.0, "stale": False,
            "age_seconds": 0.0, "ref": env_ref,
            "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                    "devices": [{"index": 0, "name": "NVIDIA V100", "uuid": f"GPU-{pid[:6]}-{eid}"}]},
            "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
            "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
        })
        self.svc.environments.registry.save_snapshot(snap)
        cache[key] = env_ref
        return env_ref

    def _assert_chat_refs_resolvable(self, project_id, draft):
        rs = self.svc._revision_store()
        self.assertLessEqual(len(draft["refs"]), 32)
        kinds_seen = set()
        for r in draft["refs"]:
            self.assertEqual(r["project_id"], project_id)
            self.assertIn(r["kind"], ("template", "plan", "objective", "environment"))
            kinds_seen.add(r["kind"])
            if r["kind"] == "template":
                rec = rs.get("template", project_id, r["id"], revision=r["revision"])
                self.assertEqual(rec["digest"], r["digest"])
            elif r["kind"] == "plan":
                plans = self.advisor._plan_records_readonly(project_id)
                self.assertTrue(any(pr.get("revision") == r["revision"]
                                    and pr.get("plan_digest") == r["digest"]
                                    and r["id"] in (pr.get("plan_id"), pr.get("plan_digest"))
                                    for pr in plans), f"plan ref not resolvable: {r}")
            elif r["kind"] == "objective":
                rec = self.svc.store.objective(project_id, r["id"]).to_dict()
                self.assertEqual(rec["digest"], r["digest"])
                self.assertEqual(rec["revision"], r["revision"])
            elif r["kind"] == "environment":
                rec_obj = self.svc.environments.registry.get(project_id, r["id"], revision=r["revision"])
                self.assertEqual(rec_obj.ref.to_dict()["digest"], r["digest"])
        return kinds_seen

    def _make_plan(self, template_id, emit, default_lr=0.002, title="09B计划模板"):
        env_ref = self._fresh_env_ref(self.pid)
        td = {
            "project_id": self.pid, "template_id": template_id, "revision": 1, "title": title,
            "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            "nodes": [{
                "id": "train-node", "kind": "capability", "capability": "engineering.cpu_scripted",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}},
                "inputs": {},
                "parameters": {"emit": emit, "learning_rate": "param.learning_rate", "seed": "param.seed",
                               "direction": "zh-my", "model_id": "hy-mt-1p8b"},
                "depends_on": [],
            }],
            "parameters": {
                "learning_rate": {"type": "number", "default": 0.0005, "minimum": 0.0, "maximum": 1.0},
                "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 1000000},
            },
            "metadata": {"task_type": "data"},
        }
        trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
        td_clean = trev.to_dict()
        saved = self.svc.template_save(self.pid, td_clean)
        bindings = {"template": td_clean, "environment": env_ref}
        ov = {"learning_rate": default_lr}
        prev = _http_post(self.hc, self.pb + "/plans/preview", {"bindings": bindings, "overrides": ov})
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("blockers"))
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        _http_post(self.hc, self.pb + "/plans", {"bindings": bindings, "overrides": ov, "preview_digest": pdg})
        conf = _http_post(self.hc, f"{self.pb}/plans/{plan_id}/confirm",
                          {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                           "request_key": "cf-" + template_id})
        return {
            "template_id": template_id, "td": td_clean, "plan_id": plan_id,
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": conf["confirmation_id"],
        }

    def _replay_plan(self, plan, tag, want="COMPLETE"):
        hold = _http_post(self.hc, f"{self.pb}/plans/{plan['plan_id']}/runs", {
            "plan_digest": plan["plan_digest"], "preflight_digest": plan["preflight_digest"],
            "confirmed": True, "request_key": f"rk-{plan['template_id']}-{tag}",
            "confirmation_id": plan["confirmation_id"],
        }, expected=202)
        self.assertEqual(hold["state"], "HOLD")
        rid = hold["run_id"]
        _http_post(self.hc, f"{self.pb}/plans/{plan['plan_id']}/runs/{rid}/dispatch",
                   {"confirmed": True, "background": True}, expected=202)
        body = _wait_run_terminal(self.hc, self.pid, rid, want=want)
        return rid, body

    def test_two_real_plan_replays_rejection_diff_chat_and_cross_project(self):
        pos_emit = {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.5}}
        plan = self._make_plan("t-09b-pos", pos_emit, default_lr=0.002)

        # Replay #1: one independent run -> positive observation exists, but never promoted.
        run1_id, _ = self._replay_plan(plan, "replay-1")
        facts_r1 = self.svc.store.experience_facts(self.pid)
        self.assertTrue(any(f["run_id"] == run1_id and f["metrics"]["negative_result"] is False for f in facts_r1))

        r = self.hc.post(self.eb + "/advice", json={"persist_chat": False})
        self.assertEqual(r.status_code, 200, r.text)
        adv1 = r.json()["advice"]
        self.assertEqual(adv1["state"], "UNKNOWN")
        self.assertEqual(adv1["suggestions"], [])
        self.assertTrue(adv1["hypotheses"])
        self.assertIs(adv1["no_similar_experience"], False)

        # Replay #2: second run of the exact same pinned plan -> reverified promotion.
        run2_id, _ = self._replay_plan(plan, "replay-2")
        self.assertNotEqual(run1_id, run2_id)
        r2 = self.hc.post(self.eb + "/advice", json={"objective": self.objective_record, "persist_chat": False})
        self.assertEqual(r2.status_code, 200, r2.text)
        adv2 = r2.json()["advice"]
        self.assertEqual(adv2["state"], "SUGGESTED", adv2.get("recommendation_notice"))
        self.assertTrue(adv2["suggestions"])
        lr_sug = next(s for s in adv2["suggestions"] if s["field"] == "learning_rate")
        self.assertEqual(lr_sug["value"], 0.002)
        self.assertEqual(lr_sug["distinct_run_count"], 2)
        self.assertEqual(set(lr_sug["source_run_ids"]), {run1_id, run2_id})
        self.assertTrue(all(src["freshness_state"] == "FRESH" for src in lr_sug["sources"]))
        self.assertTrue(all(src["hardware_label"] == "NVIDIA V100" for src in lr_sug["sources"]))
        self.assertTrue(lr_sug["changes_current"] or "current_value" in lr_sug)
        adv2_fact_ids = {x.get("fact_id") for x in adv2["refs"] if x.get("fact_id")}
        run1_fids = {f["fact_id"] for f in facts_r1}
        self.assertTrue(run1_fids.issubset(adv2_fact_ids))

        # Negative plan on different learning rate: real negative counterexamples cited alongside positives.
        neg_emit = {"improved": False, "outcome": "NO_GAIN", "decision": "RETAIN_BASELINE",
                    "metrics": {"delta_corpus_chrfpp": -0.8}}
        neg_plan = self._make_plan("t-09b-neg", neg_emit, default_lr=0.0002, title="09B负例模板")
        neg_run_id, _ = self._replay_plan(neg_plan, "neg-1")

        rc = self.hc.post(self.eb + "/advice", json={
            "objective": self.objective_record, "persist_chat": True, "session_id": "advisor-chat-1",
            "chat_intent": "diagnostic", "request_key": "chat-adv-1",
        })
        self.assertEqual(rc.status_code, 200, rc.text)
        chat_env = rc.json()
        self.assertIsNotNone(chat_env["chat"])
        self.assertIs(chat_env["chat"]["execution_started"], False)
        self.assertEqual(chat_env["chat"]["session_id"], "advisor-chat-1")
        adv_c = chat_env["advice"]
        self.assertTrue(adv_c["positive_refs"], "expected positive fact refs")
        self.assertTrue(adv_c["negative_refs"], "expected negative fact refs")
        self.assertTrue(adv_c["counterexamples"])

        # Existing 01D HTTP route serves the exact same ChatStore session, draft and citations.
        cr = self.hc.get(self.pb + "/chats/advisor-chat-1/messages")
        self.assertEqual(cr.status_code, 200, cr.text)
        cbody = cr.json()
        self.assertIs(cbody["execution_started"], False)
        self.assertIs(cbody["training_authorized"], False)
        self.assertEqual(cbody["draft"]["intent"], "diagnostic")
        self.assertEqual(cbody["draft"]["state"], "DRAFT")
        self.assertEqual(cbody["draft"]["source"], "DETERMINISTIC_ADVISOR")
        self._assert_chat_refs_resolvable(self.pid, cbody["draft"])
        pos_fids_chat = {e["fact_id"] for e in cbody["draft"]["proposal"]["positive_examples"]}
        neg_fids_chat = {e["fact_id"] for e in cbody["draft"]["proposal"]["counterexamples"]}
        self.assertTrue(run1_fids & pos_fids_chat)
        neg_run_facts = [f for f in self.svc.store.experience_facts(self.pid, run_id=neg_run_id)]
        self.assertTrue({f["fact_id"] for f in neg_run_facts} & neg_fids_chat)
        user_texts = [m["text"] for m in cbody["messages"] if m["role"] == "user"]
        joined = "\n".join(user_texts)
        self.assertIn("正例", joined)
        self.assertIn("反例", joined)

        # Idempotent replay of chat request_key returns same stored ChatStore response.
        rc_again = self.hc.post(self.eb + "/advice", json={
            "objective": self.objective_record, "persist_chat": True, "session_id": "advisor-chat-1",
            "chat_intent": "diagnostic", "request_key": "chat-adv-1",
        })
        self.assertEqual(rc_again.status_code, 200)
        self.assertEqual(rc_again.json()["chat"]["revision"], chat_env["chat"]["revision"])

        # Reject lr suggestion (bound to adv2) -> before/after diff, facts untouched, persisted across fresh advice.
        facts_before_rej = {f["fact_id"]: f["fact_digest"] for f in self.svc.store.experience_facts(self.pid)}
        rej_payload = {
            "advice": adv2, "suggestion_key": lr_sug["suggestion_key"],
            "reason": "人工拒绝该学习率：设备条件未完全覆盖", "confirmed": True, "request_key": "reject-lr-1",
        }
        rr = self.hc.post(self.eb + "/reject", json=rej_payload)
        self.assertEqual(rr.status_code, 200, rr.text)
        rb = rr.json()
        self.assertTrue(rb["facts_unchanged"])
        self.assertIs(rb["replayed"], False)
        self.assertEqual(rb["before"]["advice_digest"], adv2["advice_digest"])
        self.assertTrue(rb["before"]["suggestions"])
        self.assertEqual(rb["after"]["suggestions"], [])
        self.assertEqual(rb["after"]["state"], "UNKNOWN")
        self.assertTrue(rb["after"]["keep_preset"])
        self.assertIn("SUGGESTION_REJECTED_BY_USER", rb["after"]["reason_codes"])
        self.assertTrue(rb["diff"]["evidence_preserved"])
        self.assertIn("learning_rate", rb["diff"]["changed_fields"])
        self.assertTrue(any(x["suggestion_key"] == lr_sug["suggestion_key"] for x in rb["diff"]["suggestions"]["removed"]))
        decision_id = rb["decision"]["decision_id"]

        # Fresh HTTP advice loads rejection from durable sidecar DB.
        rafter = self.hc.post(self.eb + "/advice", json={"persist_chat": False})
        self.assertEqual(rafter.status_code, 200)
        adv_after_http = rafter.json()["advice"]
        self.assertFalse(any(s.get("suggestion_key") == lr_sug["suggestion_key"] for s in adv_after_http["suggestions"]))
        self.assertTrue(adv_after_http["rejected_suggestions"])
        self.assertIn("SUGGESTION_REJECTED_BY_USER", adv_after_http["reason_codes"])

        # Fresh service instance on same root (restart simulation) still honors persisted rejection.
        fresh_svc = ExperienceAdvisorService(app_service=self.svc)
        fresh_adv = fresh_svc.advice(self.pid, objective=self.objective_record)
        self.assertFalse(any(s.get("suggestion_key") == lr_sug["suggestion_key"] for s in fresh_adv["suggestions"]))
        fresh_svc.close()

        # Same request_key + same payload -> idempotent replay, no extra decision row.
        rr_rep = self.hc.post(self.eb + "/reject", json=rej_payload)
        self.assertEqual(rr_rep.status_code, 200)
        self.assertIs(rr_rep.json()["replayed"], True)
        self.assertEqual(rr_rep.json()["decision"]["decision_id"], decision_id)
        # Same request_key + different payload -> 409.
        rr_conf = self.hc.post(self.eb + "/reject", json={**rej_payload, "reason": "另一个原因"})
        self.assertEqual(rr_conf.status_code, 409, rr_conf.text)
        # Missing explicit confirmation -> 400.
        rr_noconf = self.hc.post(self.eb + "/reject", json={**rej_payload, "request_key": "reject-lr-2", "confirmed": False})
        self.assertEqual(rr_noconf.status_code, 400)
        # Tampered advice -> 400 ADVICE_DIGEST_MISMATCH.
        bad_adv = dict(adv2, state="UNKNOWN")
        rr_tamper = self.hc.post(self.eb + "/reject", json={
            "advice": bad_adv, "reason": "x", "confirmed": True, "request_key": "reject-tamper"})
        self.assertEqual(rr_tamper.status_code, 400)

        # Rejection ledger append-only & 09A facts never mutated.
        facts_after_rej = {f["fact_id"]: f["fact_digest"] for f in self.svc.store.experience_facts(self.pid)}
        self.assertEqual(facts_before_rej, facts_after_rej)
        dl = self.hc.get(self.eb + "/decisions").json()
        self.assertEqual(len(dl["items"]), 1)
        self.assertEqual(dl["items"][0]["decision_id"], decision_id)

        # Plan-scoped vs global HTTP search and 5-dimension filters + no-similar explicit.
        ps = self.hc.get(self.eb + f"/experiences?scope=plan&plan_id={plan['plan_id']}").json()
        self.assertTrue(ps["items"])
        self.assertTrue(all(i.get("plan_digest") == plan["plan_digest"] or i.get("plan_id") == plan["plan_id"]
                            for i in ps["items"] if i.get("kind") == "fact"), str(ps["items"][:1]))
        ps_neg = self.hc.get(self.eb + f"/experiences?scope=plan&plan_id={neg_plan['plan_id']}").json()
        ps_neg_runs = {i.get("run_id") for i in ps_neg["items"] if i.get("kind") == "fact"}
        self.assertEqual(ps_neg_runs, {neg_run_id})
        glob_cpu = self.hc.get(self.eb + "/experiences?scope=global&hardware=cpu").json()
        self.assertGreater(glob_cpu["matched_total"], 0)
        none_gpu = self.hc.get(self.eb + "/experiences?scope=global&hardware=NO_SUCH_GPU_999").json()
        self.assertEqual(none_gpu["matched_total"], 0)
        self.assertTrue(none_gpu["no_similar_experience"])
        self.assertIn("无相似", none_gpu["notice"])
        domain_q = self.hc.get(self.eb + "/experiences?domain=translation&language=zh&deployment=android").json()
        self.assertGreater(domain_q["matched_total"], 0)

        # L2 named routes.
        self.assertEqual(self.hc.get(self.pb + "/experiences").status_code, 200)
        self.assertEqual(self.hc.get(self.pb + f"/plans/{plan['plan_id']}/experiences").status_code, 200)
        dt = self.hc.post(self.pb + f"/plans/{plan['plan_id']}/derive-template",
                          json={"run_id": run1_id, "persist_chat": False})
        self.assertEqual(dt.status_code, 200, dt.text)
        self.assertTrue(dt.json()["valid"])
        self.assertEqual(dt.json()["template"]["project_id"], self.pid)
        # derive-template with run from another plan of same project -> 404.
        dt_bad = self.hc.post(self.pb + f"/plans/{neg_plan['plan_id']}/derive-template",
                              json={"run_id": run1_id, "persist_chat": False})
        self.assertEqual(dt_bad.status_code, 404)

        # Cross-project isolation over HTTP (all 404/400, never leak other project's data).
        other_pb = f"/api/v1/projects/{self.other_pid}"
        other_eb = f"{other_pb}/experience-advisor"
        self.assertEqual(self.hc.post(f"{other_eb}/runs/{run1_id}/extract-template", json={}).status_code, 404)
        self.assertEqual(self.hc.get(f"{other_eb}/plans/{plan['plan_id']}/experiences").status_code, 404)
        self.assertEqual(self.hc.get(self.eb + f"/plans/{'plan-does-not-exist'}/experiences").status_code, 404)
        # Create a real plan in other project; path under self.pid with other plan_id -> 404.
        other_tid = "t-other-proj"
        other_td = dict(plan["td"], project_id=self.other_pid, template_id=other_tid)
        prev_o = self.hc.post(other_pb + "/plans/preview", json={"bindings": {"template": other_td}, "overrides": {}}).json()
        other_plan_id = prev_o["plan"]["plan_id"]
        self.assertEqual(self.hc.get(self.eb + f"/plans/{other_plan_id}/experiences").status_code, 404)
        cross_obj = self.hc.post(other_eb + "/advice", json={"objective": self.objective_record})
        self.assertEqual(cross_obj.status_code, 400, cross_obj.text)
        caps = self.hc.get(self.eb + "/capabilities")
        self.assertEqual(caps.status_code, 200)
        self.assertEqual(caps.json()["boundaries"]["real_llm"], "NOT_RUN")
        self.assertEqual(caps.json()["boundaries"]["real_gpu"], "NOT_RUN")

    def test_run_to_draft_from_real_dirty_run_strips_and_persists(self):
        # Real 06A DAG run seeded directly through StateStore/engine so runtime graph parameters
        # contain concrete host paths and credential fields (never executed by cpu_scripted).
        pid = self.pid
        secret_token = "sk-live-998877665544332211"
        hf_tok = "hf_ABCDEFGHIJKLMNOPQRSTUV1234"
        model_p = str((self.root / "approved" / "weights" / "model.safetensors").resolve())
        out_p = str((self.root / "runs" / "private-out").resolve())
        nodes = [
            {"id": "prep", "kind": "capability", "capability": "engineering.cpu_scripted",
             "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
             "output_ports": {"out": {"type": "DatasetRevision"}},
             "inputs": {},
             "parameters": {"emit": {"prepared": True}, "learning_rate": 0.002, "rank": 8, "seed": 0,
                            "model_path": model_p, "output_dir": out_p, "api_key": secret_token,
                            "hf_token": hf_tok, "password": "top-secret-pw-7788"}},
            {"id": "train", "kind": "capability", "capability": "engineering.cpu_scripted",
             "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
             "output_ports": {"out": {"type": "DatasetRevision"}},
             "inputs": {}, "depends_on": ["prep"],
             "parameters": {"emit": {"improved": True, "outcome": "IMPROVED",
                                     "metrics": {"delta_corpus_chrfpp": 1.2}},
                            "checkpoint_dir": "D:\\ckpt\\private-run", "command": "bash run.sh --token " + secret_token,
                            "sample_text": "私有样本句子不得入模板", "run_id": "hardcoded-run-id"}},
        ]
        graph = {"schema": DAG_SCHEMA, "template_id": "tpl-src-runtime", "revision": 1,
                 "template_digest": digest({"t": 1}), "project_id": pid, "nodes": nodes,
                 "edges": [{"source": "prep", "target": "train", "conditional": False}],
                 "dependencies": {"prep": [], "train": ["prep"]}, "parameters": {"max_steps": 32}}
        prepared = prepare_dag_graph(graph)
        plan_digest = digest({"dirty-plan": pid})
        spec = RunSpec.create(pid, "engineering_fixture", digest({"engine": "09b-test"}),
                              {"plan_digest": plan_digest}, {"dag.engine": "r6-06a-dag-engine-v1"},
                              {"plan_digest": plan_digest, "graph_digest": prepared["graph_digest"],
                               "scope": "R6_06A_DAG"})
        store = self.svc.store
        internal_key = digest({"ik": "dirty-1"})
        meta = {"project_id": pid, "plan_digest": plan_digest, "plan_id": "plan-dirty-09b",
                "graph_digest": prepared["graph_digest"], "graph": graph,
                "public_request_key": "pub-dirty-1", "request_digest": digest({"rk": "pub-dirty-1"}),
                "facts": {}, "options": {}}
        task_specs = [{"task_id": n["id"], "kind": "capability", "human_gate": 0} for n in prepared["nodes"]]
        row = store.start_dag_run(spec, internal_key, meta, task_specs)
        rid = row["id"]
        gen = store.claim(rid, "09b-inproc-worker", ttl=60)
        res = run_dag_graph(graph, store=store, run_id=rid, owner="09b-inproc-worker", generation=gen,
                            run_dir=self.root / "dag-runs" / rid)
        self.assertEqual(res["state"], "COMPLETE", res)
        facts = store.experience_facts(pid, run_id=rid)
        self.assertTrue(facts)

        resp = self.hc.post(f"{self.eb}/runs/{rid}/extract-template", json={
            "template_id": "tpl-from-dirty-run", "title": "脱敏提取模板",
            "session_id": "tpl_tpl-from-dirty-run", "persist_chat": True, "save_template": True,
            "expected_revision": 0, "chat_request_key": "chat-extract-1",
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["valid"], str(body["validation"]["errors"][:3]))
        blob = canonical(body["template"]).decode("utf-8") + canonical(body["chat_proposal"]).decode("utf-8")
        for leaked in (secret_token, hf_tok, "top-secret-pw-7788", model_p, out_p, "D:\\ckpt",
                       "私有样本句子不得入模板", "bash run.sh"):
            self.assertNotIn(leaked, blob, f"leak: {leaked}")
        cats = {x["category"] for x in body["removed_fields"]}
        self.assertIn("secret", cats)
        self.assertIn("path", cats)
        self.assertIn("model_path", body["unbound_fields"])
        self.assertEqual(body["chat"]["session_id"], "tpl_tpl-from-dirty-run")
        self.assertIs(body["chat"]["execution_started"], False)

        # Persisted via real 05B RevisionStore -> existing GET /templates/{id} finds revision 1.
        tg = self.hc.get(self.pb + "/templates/tpl-from-dirty-run")
        self.assertEqual(tg.status_code, 200, tg.text)
        self.assertEqual(tg.json()["revision"], 1)
        # And real 05B validate route accepts saved template.
        tv = self.hc.post(self.pb + "/templates/validate", json={"template": tg.json(), "strict": True})
        self.assertEqual(tv.status_code, 200)
        self.assertTrue(tv.json()["valid"], str(tv.json().get("errors")))

        # Draft visible via existing 01D ChatStore route with intent="template".
        cv = self.hc.get(self.pb + "/chats/tpl_tpl-from-dirty-run/messages").json()
        self.assertEqual(cv["draft"]["intent"], "template")
        self.assertEqual(cv["draft"]["proposal"]["template_id"], "tpl-from-dirty-run")
        self.assertIs(cv["execution_started"], False)
        self._assert_chat_refs_resolvable(self.pid, cv["draft"])
        self.assertIn(body["template_ref"], cv["draft"]["refs"])
        self.assertTrue(all("model_id" not in n.get("parameters", {}) for n in body["template"]["nodes"]))

        # Fixed chat_request_key repeated -> HTTP 200 idempotent replay, no revision bump, no 409.
        fixed_body = {"template_id": "tpl-fixed-key-idem", "save_template": True, "persist_chat": True,
                      "chat_request_key": "fixed-extract-key-http-1"}
        f1r = self.hc.post(f"{self.eb}/runs/{rid}/extract-template", json=fixed_body)
        f2r = self.hc.post(f"{self.eb}/runs/{rid}/extract-template", json=fixed_body)
        self.assertEqual(f1r.status_code, 200, f1r.text)
        self.assertEqual(f2r.status_code, 200, f2r.text)
        self.assertTrue(f2r.json()["replayed"])
        self.assertEqual(self.hc.get(self.pb + "/templates/tpl-fixed-key-idem").json()["revision"], 1)
        self.assertEqual(f1r.json()["chat"]["revision"], f2r.json()["chat"]["revision"])
        self._assert_chat_refs_resolvable(self.pid, f2r.json()["chat"]["draft"])

        # Distinct logical request (different title) with stale expected_revision=0 on existing template -> 409, nothing overwritten.
        resp2 = self.hc.post(f"{self.eb}/runs/{rid}/extract-template", json={
            "template_id": "tpl-from-dirty-run", "save_template": True, "expected_revision": 0,
            "persist_chat": False,
        })
        self.assertEqual(resp2.status_code, 409, resp2.text)

        # Facts still linked on draft envelope evidence refs.
        self.assertTrue(body["evidence_refs"])

    def test_stale_hardware_end_to_end_and_08a_persisted_evaluations_and_provider(self):
        pid = self.pid
        # 07A real environment + snapshot with sampled_at=1000, ttl=60s.
        env_rec = self.svc.environment_register(
            pid, {"project_id": pid, "id": "env-v100", "name": "V100测试环境", "transport": "local"})
        env_ref = self.svc.environments.get_environment(pid, "env-v100").ref.to_dict()
        snap = CapabilitySnapshot.from_dict({
            "project_id": pid, "environment_id": "env-v100", "transport": "local",
            "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
            "cuda_available": True, "sampled_at": 1000.0, "ttl_seconds": 60.0, "stale": False,
            "age_seconds": 0.0, "ref": env_ref,
            "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                    "devices": [{"index": 0, "name": "Tesla V100S-PCIE-32GB", "uuid": "GPU-UUID-V100"}]},
            "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
            "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
        })
        self.svc.environments.registry.save_snapshot(snap)

        # Real in-process DAG run bound to this environment via graph["environment"].
        nodes = [_emit_node("train", {"improved": True, "outcome": "IMPROVED",
                                      "metrics": {"delta_corpus_chrfpp": 1.4}},
                            {"learning_rate": 0.002, "seed": 0})]
        graph = {"schema": DAG_SCHEMA, "template_id": "tpl-env-test", "revision": 1,
                 "template_digest": digest({"t": 2}), "project_id": pid, "nodes": nodes,
                 "edges": [], "dependencies": {"train": []}, "environment": env_ref,
                 "parameters": {"learning_rate": 0.002}}
        run_ids = []
        for tag in ("r1", "r2"):
            g = dict(graph)
            prepared = prepare_dag_graph(g)
            pdg = digest({"env-plan": pid})
            spec = RunSpec.create(pid, "engineering_fixture", digest({"e": "1"}), {"plan_digest": pdg},
                                  {"dag.engine": "r6-06a-dag-engine-v1"},
                                  {"plan_digest": pdg, "graph_digest": prepared["graph_digest"], "scope": "R6_06A_DAG"})
            st = self.svc.store
            row = st.start_dag_run(spec, digest({"ik": tag}), {
                "project_id": pid, "plan_digest": pdg, "plan_id": "plan-env-1",
                "graph_digest": prepared["graph_digest"], "graph": g, "public_request_key": "pk-" + tag,
                "request_digest": digest({"pk": tag}), "facts": {}, "options": {},
            }, [{"task_id": "train", "kind": "capability", "human_gate": 0}])
            gen = st.claim(row["id"], "w-env", ttl=60)
            out = run_dag_graph(g, store=st, run_id=row["id"], owner="w-env", generation=gen,
                                run_dir=self.root / "runs-env" / row["id"])
            self.assertEqual(out["state"], "COMPLETE")
            run_ids.append(row["id"])

        facts = self.svc.store.experience_facts(pid)
        self.assertTrue(any((f["environment"].get("snapshot") or {}).get("gpu", {}).get("devices") for f in facts))

        # At t=1010 snapshot fresh -> promotes (2 distinct runs); at t=4600 snapshot stale -> not promoted.
        svc_fresh = ExperienceAdvisorService(app_service=self.svc, clock=lambda: 1010.0)
        adv_fresh = svc_fresh.advice(pid, objective={"languages": ["zh", "my"], "domain": "translation",
                                                     "deployment": "android_offline_q4"})
        self.assertEqual(adv_fresh["stale_hardware"], [])
        svc_fresh.close()

        svc_stale = ExperienceAdvisorService(app_service=self.svc, clock=lambda: 1000.0 + 3600.0)
        adv_stale = svc_stale.advice(pid, objective={"languages": ["zh", "my"], "domain": "translation",
                                                     "deployment": "android_offline_q4"})
        self.assertEqual(adv_stale["suggestions"], [])
        self.assertTrue(adv_stale["stale_hardware"])
        self.assertIn("STALE_HARDWARE", " ".join(adv_stale["reason_codes"]))
        svc_stale.close()

        # 08A persisted Scorecards+Decision read-only consumption by 09B HTTP service.
        ie_svc = get_independent_evaluation_service(self.svc)
        scs = {s["id"]: s for s in scenario_catalog(pid)}
        for sid in ("bidirectional_improve", "semantic_degraded"):
            s = scs[sid]
            ie_svc.evaluate(pid, s["model_refs"], s["protocol"], dataset=s["dataset"],
                            benchmark=bool(s["benchmark"]), fixture_comet=s.get("fixture_comet"))
        r = self.hc.post(self.eb + "/advice", json={
            "objective": {"languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4"},
        })
        self.assertEqual(r.status_code, 200, r.text)
        adv = r.json()["advice"]
        ref_digs = {x["digest"] for x in adv["refs"] if x.get("digest")}
        self.assertTrue(any(x["kind"] == "scorecard" for x in adv["refs"]))
        self.assertGreater(adv["evaluations_considered"], 0)
        self.assertTrue(any(c.get("evidence_kind") == "SCORECARD_DECISION" for c in adv["counterexamples"]))
        self.assertTrue(ref_digs)

        # Injected local provider: bounded narrative only, citations preserved, real_llm stays NOT_RUN.
        def good_provider(ctx):
            return {"text": "本地注入provider补充说明：仅辅助阅读，不修改参数。"}

        svc_gp = ExperienceAdvisorService(app_service=self.svc, narrative_provider=good_provider,
                                          provider_label="injected-local-test-double")
        env = svc_gp.advice_with_chat(pid, objective={"languages": ["zh", "my"], "domain": "translation",
                                                      "deployment": "android_offline_q4"},
                                      persist_chat=True, session_id="advisor-provider-chat", request_key="prov-1")
        self.assertIn("本地注入provider补充说明", env["chat"]["text"])
        self.assertIn("正例", env["chat"]["text"])
        self.assertEqual(env["advice"]["llm"]["real_llm"], "NOT_RUN")
        self.assertEqual(env["advice"]["llm"]["mode"], "INJECTED_LOCAL_PROVIDER")
        svc_gp.close()

        def bad_provider(ctx):
            raise TimeoutError("local model timeout")

        svc_bp = ExperienceAdvisorService(app_service=self.svc, narrative_provider=bad_provider)
        env_b = svc_bp.advice_with_chat(pid, objective={"languages": ["zh", "my"], "domain": "translation",
                                                        "deployment": "android_offline_q4"},
                                        persist_chat=True, session_id="advisor-provider-timeout", request_key="prov-2")
        self.assertTrue(env_b["chat"].get("provider_warning"))
        self.assertIn("正例", env_b["chat"]["text"])
        self.assertIs(env_b["chat"]["execution_started"], False)
        svc_bp.close()

        def leaky_provider(ctx):
            return {"text": "path D:\\secret\\dir and token sk-leaked123456789012345"}

        svc_lp = ExperienceAdvisorService(app_service=self.svc, narrative_provider=leaky_provider)
        env_l = svc_lp.advice_with_chat(pid, objective={"languages": ["zh", "my"], "domain": "translation",
                                                        "deployment": "android_offline_q4"},
                                        persist_chat=True, session_id="advisor-provider-leak", request_key="prov-3")
        self.assertNotIn("sk-leaked123456789012345", env_l["chat"]["text"])
        self.assertNotIn("D:\\secret\\dir", env_l["chat"]["text"])
        svc_lp.close()

    def test_rejection_ledger_append_only_triggers_and_windows_handle_release(self):
        import sqlite3
        pid = self.pid
        # Build minimal verified advice-like body through real store with two synthetic? Use real plan run.
        emit = {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.1}}
        plan = self._make_plan("t-09b-append", emit, default_lr=0.003)
        self._replay_plan(plan, "a1")
        self._replay_plan(plan, "a2")
        adv = self.advisor.advice(pid)
        self.assertTrue(adv["suggestions"])
        out = self.advisor.reject_advice(
            pid, advice=adv, suggestion_key=adv["suggestions"][0]["suggestion_key"],
            reason="审计触发器验证拒绝原因", confirmed=True, request_key="append-only-1",
        )
        self.assertFalse(out["replayed"])
        did = out["decision"]["decision_id"]
        db_path = self.root / "state" / "experience-advisor.sqlite3"

        for sql in (
            f"UPDATE advisor_decisions SET reason='tampered' WHERE decision_id='{did}'",
            f"DELETE FROM advisor_decisions WHERE decision_id='{did}'",
        ):
            conn = sqlite3.connect(db_path, timeout=5)
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(sql)
                    conn.commit()
            finally:
                conn.close()

        items = self.advisor.list_decisions(pid)["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["reason"], "审计触发器验证拒绝原因")

        # Windows file lock release: close advisor + cached 05C plan authority + app service, then rmtree.
        adv2 = self.advisor.draft_from_run(pid, self.svc.store.experience_facts(pid)[0]["run_id"],
                                           persist_chat=True, save_template=False)
        self.assertTrue(adv2["valid"])
        self.advisor.close()
        for key in ("_r6_05c_plan_authority",):
            obj = self.svc.__dict__.get(key)
            if obj is not None and hasattr(obj, "close"):
                obj.close()
        self.svc.close()
        shutil.rmtree(self.root, ignore_errors=False)
        self.assertFalse(self.root.exists())
        self.tmp.cleanup()



    def _run_raw_with_env(self, run_id_tag, env_ref, emit, params=None):
        store = self.svc.store
        p = dict(params or {})
        node = {"id": "train", "kind": "capability", "capability": "engineering.cpu_scripted",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
                "parameters": {**p, "emit": emit}}
        graph = {"schema": DAG_SCHEMA, "template_id": f"t-{run_id_tag}", "revision": 1,
                 "template_digest": digest({"t": run_id_tag}), "project_id": self.pid,
                 "environment": env_ref, "nodes": [node], "edges": [],
                 "dependencies": {"train": []}, "parameters": dict(p)}
        prep = prepare_dag_graph(graph)
        pdg = digest({"raw-plan": run_id_tag, "pid": self.pid})
        spec = RunSpec.create(self.pid, "engineering_fixture", digest({"e": run_id_tag}),
                              {"plan_digest": pdg}, {"dag.engine": "r6-06a-dag-engine-v1"},
                              {"plan_digest": pdg, "graph_digest": prep["graph_digest"], "scope": "R6_06A_DAG"})
        row = store.start_dag_run(spec, digest({"ik": run_id_tag}), {
            "project_id": self.pid, "plan_digest": pdg, "plan_id": f"plan-{run_id_tag}",
            "graph_digest": prep["graph_digest"], "graph": graph,
            "public_request_key": "pub-" + run_id_tag, "request_digest": digest({"r": run_id_tag}),
            "facts": {}, "options": {},
        }, [{"task_id": "train", "kind": "capability", "human_gate": 0}], run_id=f"run-{run_id_tag}")
        # These raw in-process runs are started before any new background plan dispatch in these tests.
        gen = store.claim(row["id"], "raw-worker-" + run_id_tag, ttl=60)
        out = run_dag_graph(graph, store=store, run_id=row["id"], owner="raw-worker-" + run_id_tag,
                            generation=gen, run_dir=self.root / "raw-runs" / run_id_tag)
        self.assertEqual(out["state"], "COMPLETE", out)
        return row["id"]

    def test_http_now_spoof_ignored_and_stale_default(self):
        now_wall = time.time()
        env_ref = self._fresh_env_ref(self.pid, "env-stale-http", sampled_at=now_wall - 7200)
        # Patch stored snapshot TTL to 60s so it is genuinely expired on wall clock.
        snap = CapabilitySnapshot.from_dict({
            "project_id": self.pid, "environment_id": "env-stale-http", "transport": "local",
            "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
            "cuda_available": True, "sampled_at": now_wall - 7200.0, "ttl_seconds": 60.0, "stale": False,
            "age_seconds": 0.0, "ref": env_ref,
            "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                    "devices": [{"index": 0, "name": "NVIDIA V100", "uuid": "GPU-STALE-HTTP"}]},
            "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
            "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
        })
        self.svc.environments.registry.save_snapshot(snap)
        self._run_raw_with_env("stale-http-1", env_ref, {"improved": True, "outcome": "IMPROVED"},
                               {"learning_rate": 0.002, "direction": "zh-my"})
        self._run_raw_with_env("stale-http-2", env_ref, {"improved": True, "outcome": "IMPROVED"},
                               {"learning_rate": 0.002, "direction": "zh-my"})

        app2 = create_app(self.svc)
        hc2 = TestClient(app2, base_url="http://127.0.0.1")
        self.assertEqual(hc2.get(self.eb + "/capabilities").status_code, 200)
        self.assertEqual(hc2.get(self.pb + "/experiences").status_code, 200)
        obj = self.objective_record
        d = hc2.post(self.eb + "/advice", json={"persist_chat": False, "objective": obj})
        self.assertEqual(d.status_code, 200, d.text)
        s = hc2.post(self.eb + "/advice", json={"persist_chat": False, "objective": obj, "now": now_wall - 7195})
        self.assertEqual(s.status_code, 200, s.text)
        db, sb = d.json(), s.json()
        self.assertNotEqual(db["advice"]["state"], "SUGGESTED")
        self.assertNotEqual(sb["advice"]["state"], "SUGGESTED")
        self.assertTrue(sb.get("client_now_ignored"))
        self.assertGreater(sb["advice"]["evaluated_at"], now_wall - 100)

    def test_reject_unissued_rejected_scope_isolated_and_chat_synced(self):
        from xmodel_ext.contracts.advisor_r6 import _advice_digest_of
        # Unissued forged before rejected via HTTP and never enters ledger.
        n_before = len(self.hc.get(self.eb + "/decisions").json()["items"])
        r_un = self.hc.post(self.eb + "/reject", json={
            "advice_digest": "0" * 64, "reason": "unissued", "confirmed": True, "request_key": "unissued-dg-1"})
        self.assertEqual(r_un.status_code, 404)
        self.assertEqual(r_un.json()["detail"]["code"], "ADVICE_NOT_ISSUED")

        # Real two FRESH runs -> before with Chat, then forged body with recomputed digest -> 404.
        pos_emit = {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.3}}
        plan = self._make_plan("t-svc-forge-base", pos_emit, default_lr=0.002)
        self._replay_plan(plan, "r1")
        self._replay_plan(plan, "r2")
        env_b = self.hc.post(self.eb + "/advice", json={
            "objective": self.objective_record, "persist_chat": True, "session_id": "api-rej-sync-sess"})
        self.assertEqual(env_b.status_code, 200, env_b.text)
        before = env_b.json()["advice"]
        self.assertTrue(before["suggestions"])
        forged = json.loads(json.dumps(before))
        forged["suggestions"][0]["value"] = 99.9
        forged["advice_digest"] = _advice_digest_of(forged)
        rf = self.hc.post(self.eb + "/reject", json={
            "advice": forged, "reason": "forged", "confirmed": True, "request_key": "forged-http-rk"})
        self.assertEqual(rf.status_code, 404)
        self.assertEqual(rf.json()["detail"]["code"], "ADVICE_NOT_ISSUED")
        self.assertEqual(len(self.hc.get(self.eb + "/decisions").json()["items"]), n_before)

        # Valid rejection syncs ChatStore draft and diff keeps baseline/current.
        lr_s = before["suggestions"][0]
        rv = self.hc.post(self.eb + "/reject", json={
            "advice": before, "suggestion_key": lr_s["suggestion_key"],
            "reason": "拒绝并同步Chat", "confirmed": True, "request_key": "valid-rej-sync-1"})
        self.assertEqual(rv.status_code, 200, rv.text)
        vb = rv.json()
        self.assertIsNotNone(vb["chat"])
        self.assertTrue(vb["chat"]["rejection_synced"])
        self.assertFalse(any(s["suggestion_key"] == lr_s["suggestion_key"]
                             for s in vb["after"]["suggestions"]))
        self.assertEqual(vb["chat"]["draft"]["proposal"]["suggestions"], vb["after"]["suggestions"])
        self.assertGreater(vb["chat"]["revision"], env_b.json()["chat"]["revision"])
        cur_d = self.svc._chat_store().current_draft(self.pid, "api-rej-sync-sess")
        self.assertEqual(cur_d["digest"], vb["chat"]["draft"]["digest"])

    def test_chat_crash_pending_recovers_after_full_app_restart(self):
        # Seed real FRESH positive runs first so recovery must restore non-empty citations.
        plan = self._make_plan("t-crash-seed", {"improved": True, "outcome": "IMPROVED",
                                               "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "c1")
        self._replay_plan(plan, "c2")
        cs = self.advisor._chat()
        orig_finish = cs._finish
        crashed = [False]

        def crash_once(*a, **kw):
            if not crashed[0]:
                crashed[0] = True
                raise RuntimeError("injected crash after placeholder tx")
            return orig_finish(*a, **kw)

        cs._finish = crash_once
        try:
            with self.assertRaises(RuntimeError):
                self.advisor.advice_with_chat(
                    self.pid, objective=self.objective_record, persist_chat=True,
                    session_id="api-crash-recover-sess", request_key="api-crash-rk")
        finally:
            cs._finish = orig_finish
        # In-place service recovery on same ChatStore after process-level restart simulation:
        cs2 = self.svc._chat_store()
        cs2._finish = orig_finish
        adv_restart = ExperienceAdvisorService(app_service=self.svc, clock=self.advisor._clock)
        r1 = adv_restart.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                          session_id="api-crash-recover-sess", request_key="api-crash-rk")
        r3 = adv_restart.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                          session_id="api-crash-recover-sess", request_key="api-crash-rk")
        d1 = r1["chat"]["draft"]
        self.assertEqual(d1["proposal"].get("proposal_kind"), "r6_09b_experience_advice")
        self.assertEqual(d1["source"], "DETERMINISTIC_ADVISOR")
        self.assertTrue(d1["proposal"]["positive_examples"])
        self.assertEqual(r1["chat"]["revision"], r3["chat"]["revision"])
        self._assert_chat_refs_resolvable(self.pid, d1)
        adv_restart.close()


    # ---------------- Round 3 hardening negative & consistency tests ----------------

    def _dirty_run_for_extract(self, tag="r3"):
        pid = self.pid
        self.svc.stop_run_supervisor(timeout=10.0)
        nodes = [
            {"id": "train", "kind": "capability", "capability": "engineering.cpu_scripted",
             "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
             "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
             "parameters": {"emit": {"ok": True}, "learning_rate": 0.003, "seed": 0,
                            "command": "echo secret-cmd", "sample_text": "raw sample must not bind",
                            "api_key": "sk-r3-secret-112233445566", "model_id": "concrete-m"}},
        ]
        graph = {"schema": DAG_SCHEMA, "template_id": f"t-r3-{tag}", "revision": 1,
                 "template_digest": digest({"t": tag, "pid": pid}), "project_id": pid, "nodes": nodes,
                 "edges": [], "dependencies": {"train": []}, "parameters": {"learning_rate": 0.003}}
        prep = prepare_dag_graph(graph)
        pdg = digest({"r3-plan": tag, "pid": pid})
        spec = RunSpec.create(pid, "engineering_fixture", digest({"e": tag, "pid": pid}), {"plan_digest": pdg},
                              {"dag.engine": "r6-06a-dag-engine-v1"},
                              {"plan_digest": pdg, "graph_digest": prep["graph_digest"], "scope": "R6_06A_DAG"})
        row = self.svc.store.start_dag_run(spec, digest({"ik": tag, "pid": pid}), {
            "project_id": pid, "plan_digest": pdg, "plan_id": f"plan-r3-{tag}",
            "graph_digest": prep["graph_digest"], "graph": graph,
            "public_request_key": f"pub-r3-{tag}-{pid[:6]}", "request_digest": digest({"r": tag, "pid": pid}),
            "facts": {}, "options": {},
        }, [{"task_id": "train", "kind": "capability", "human_gate": 0}])
        rid = row["id"]
        gen = self.svc.store.claim(rid, "r3-worker", ttl=60)
        out = run_dag_graph(graph, store=self.svc.store, run_id=rid, owner="r3-worker", generation=gen,
                            run_dir=self.root / "engine-runs" / tag / rid)
        self.assertEqual(out["state"], "COMPLETE", out)
        return rid

    def test_r3_strict_domain_http_and_opt_in_fallback_hypotheses_only(self):
        plan = self._make_plan("t-r3-dom-pos", {"improved": True, "outcome": "IMPROVED",
                                               "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "r1")
        self._replay_plan(plan, "r2")
        obj_no_match = {"languages": ["zh", "my"], "domain": "medical-zero-match-domain",
                        "deployment": "android_offline_q4"}
        s = self.hc.get(self.eb + "/experiences", params={"domain": "medical-zero-match-domain"})
        self.assertEqual(s.status_code, 200, s.text)
        self.assertTrue(s.json()["no_similar_experience"])
        self.assertEqual(s.json()["matched_total"], 0)

        a_def = self.hc.post(self.eb + "/advice", json={"objective": obj_no_match, "persist_chat": False})
        self.assertEqual(a_def.status_code, 200, a_def.text)
        ad = a_def.json()["advice"]
        self.assertEqual(ad["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(ad["no_similar_experience"])
        self.assertEqual(ad["suggestions"], [])
        self.assertFalse(ad["domain_fallback_used"])

        a_opt = self.hc.post(self.eb + "/advice", json={
            "objective": obj_no_match, "persist_chat": False, "allow_domain_fallback": True})
        self.assertEqual(a_opt.status_code, 200, a_opt.text)
        ao = a_opt.json()["advice"]
        self.assertEqual(ao["state"], "NO_SIMILAR_EVIDENCE")
        self.assertTrue(ao["no_similar_experience"])
        self.assertTrue(ao["domain_fallback_used"])
        self.assertEqual(ao["suggestions"], [])
        self.assertTrue(ao["hypotheses"])
        self.assertTrue(all(h["promoted"] is False and h.get("domain_fallback") is True for h in ao["hypotheses"]))

    def test_r3_extraction_session_persist_revision_binding_and_prevalidation_before_reservation(self):
        import inspect
        rid = self._dirty_run_for_extract("bind")
        self.assertEqual(inspect.getsource(ExperienceAdvisorService).count("def _extraction_row("), 1)

        adv = self.advisor
        rA = adv.draft_from_run(self.pid, rid, template_id="tpl-r3-bind", session_id="extract-session-A",
                                persist_chat=True, save_template=False)
        self.assertEqual(rA["chat"]["session_id"], "extract-session-A")
        self.assertFalse(rA["replayed"])
        rB = adv.draft_from_run(self.pid, rid, template_id="tpl-r3-bind", session_id="extract-session-B",
                                persist_chat=True, save_template=False)
        self.assertEqual(rB["chat"]["session_id"], "extract-session-B")
        self.assertFalse(rB["replayed"])
        with adv._chat()._db() as db:
            sb = db.execute("SELECT id FROM chat_sessions WHERE project_id=? AND id=?",
                            (self.pid, "extract-session-B")).fetchone()
        self.assertIsNotNone(sb, "session B must actually be created in ChatStore")
        rA2 = adv.draft_from_run(self.pid, rid, template_id="tpl-r3-bind", session_id="extract-session-A",
                                 persist_chat=True, save_template=False)
        self.assertTrue(rA2["replayed"])
        self.assertEqual(rA2["chat"]["session_id"], "extract-session-A")

        adv.draft_from_run(self.pid, rid, template_id="tpl-r3-pc", save_template=False,
                           persist_chat=True, session_id="extract-pc-A", chat_request_key="rk-r3-pc")
        with self.assertRaises(ExperienceAdvisorError) as ctx:
            adv.draft_from_run(self.pid, rid, template_id="tpl-r3-pc", save_template=False,
                               persist_chat=False, session_id="extract-pc-A", chat_request_key="rk-r3-pc")
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(ctx.exception.code, "REQUEST_KEY_CONFLICT")

        body1 = {"template_id": "tpl-r3-http", "session_id": "http-extract-A",
                 "persist_chat": True, "chat_request_key": "http-r3-fixed-key"}
        h1 = self.hc.post(self.eb + f"/runs/{rid}/extract-template", json=body1)
        self.assertEqual(h1.status_code, 200, h1.text)
        h2 = self.hc.post(self.eb + f"/runs/{rid}/extract-template",
                          json={**body1, "session_id": "http-extract-B"})
        self.assertEqual(h2.status_code, 409, h2.text)
        self.assertEqual(h2.json()["detail"]["code"], "REQUEST_KEY_CONFLICT")
        h2_pc = self.hc.post(self.eb + f"/runs/{rid}/extract-template",
                             json={**body1, "persist_chat": False})
        self.assertEqual(h2_pc.status_code, 409, h2_pc.text)

        rk_bad_sess = "rk-r3-bad-session"
        with self.assertRaises(ExperienceAdvisorError):
            adv.draft_from_run(self.pid, rid, template_id="tpl-r3-poison", save_template=True,
                               expected_revision=None, persist_chat=True,
                               session_id="bad session id", chat_request_key=rk_bad_sess)
        self.assertIsNone(adv._extraction_row(self.pid, rk_bad_sess))

        adv.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                             session_id="r3-diag-intent-sess", chat_intent="diagnostic")
        rk_bad_intent = "rk-r3-bad-intent"
        with self.assertRaises(ExperienceAdvisorError) as ctx2:
            adv.draft_from_run(self.pid, rid, template_id="tpl-r3-poison-intent", save_template=True,
                               session_id="r3-diag-intent-sess", chat_request_key=rk_bad_intent)
        self.assertEqual(ctx2.exception.code, "CHAT_SESSION_INTENT_MISMATCH")
        self.assertIsNone(adv._extraction_row(self.pid, rk_bad_intent))

        base_t = rA["template"]
        other_t = copy.deepcopy(base_t)
        other_t["template_id"] = "tpl-r3-poison"
        other_t["title"] = "external writer r1"
        other_t = TemplateRevision.from_dict(other_t).to_dict()
        self.svc.template_save(self.pid, other_t, expected_revision=0)
        outs = [adv.draft_from_run(self.pid, rid, template_id="tpl-r3-poison", save_template=True,
                                   expected_revision=None, persist_chat=True,
                                   session_id="valid-session-retry", chat_request_key=rk_bad_sess)
                for _ in range(2)]
        self.assertFalse(outs[0]["replayed"])
        self.assertTrue(outs[1]["replayed"])
        self.assertEqual(self.svc.template_get(self.pid, "tpl-r3-poison")["revision"], 2)

        ex_dirty = adv.draft_from_run(self.pid, rid, template_id=None, persist_chat=False, save_template=False)
        self.assertIn("api_key", ex_dirty["unbound_fields"])
        for bad in ("command", "sample_text", "model_id"):
            self.assertNotIn(bad, ex_dirty["unbound_fields"], bad)

    def test_r3_pending_chat_payload_digest_mismatch_409_no_rewrite_and_positive_recovery(self):
        plan = self._make_plan("t-r3-pend-pos", {"improved": True, "outcome": "IMPROVED",
                                                "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "p1")
        self._replay_plan(plan, "p2")
        cs = self.advisor._chat()
        orig_finish = cs._finish
        flag = [True]

        def crash_once(*a, **kw):
            if flag[0]:
                flag[0] = False
                raise RuntimeError("injected crash before _finish")
            return orig_finish(*a, **kw)

        cs._finish = crash_once
        try:
            with self.assertRaises(RuntimeError):
                self.advisor.advice_with_chat(
                    self.pid, objective=self.objective_record, persist_chat=True,
                    session_id="r3-pend-sess", request_key="r3-pend-rk",
                    current_parameters={"learning_rate": 0.002})
        finally:
            cs._finish = orig_finish

        def read_row():
            with cs._db() as db:
                return db.execute(
                    "SELECT payload_digest, response_json FROM chat_requests WHERE session_id=? AND request_key=?",
                    ("r3-pend-sess", "r3-pend-rk")).fetchone()

        row_pre = read_row()
        self.assertIsNotNone(row_pre)
        self.assertIsNone(row_pre[1])
        pdg_before = row_pre[0]

        adv2 = ExperienceAdvisorService(app_service=self.svc, clock=self.advisor._clock)
        with self.assertRaises(ExperienceAdvisorError) as ctx:
            adv2.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                  session_id="r3-pend-sess", request_key="r3-pend-rk",
                                  current_parameters={"learning_rate": 0.009})
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(ctx.exception.code, "REQUEST_KEY_CONFLICT")
        row_after_bad = read_row()
        self.assertEqual(row_after_bad[0], pdg_before, "payload_digest must never be rewritten on pending mismatch")
        self.assertIsNone(row_after_bad[1], "mismatched retry must not finish pending request with wrong proposal")
        user_msgs_before = [m for m in cs.messages(self.pid, "r3-pend-sess") if m["role"] == "user"]
        self.assertEqual(len(user_msgs_before), 1)

        ok = adv2.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                   session_id="r3-pend-sess", request_key="r3-pend-rk",
                                   current_parameters={"learning_rate": 0.002})
        self.assertEqual(ok["chat"]["draft"]["source"], "DETERMINISTIC_ADVISOR")
        self.assertEqual(ok["chat"]["draft"]["proposal"].get("proposal_kind"), "r6_09b_experience_advice")
        self.assertIsNotNone(read_row()[1])
        adv2.close()

    def test_r3_reject_after_digest_and_chat_revision_no_inflation_and_after_recompute_match(self):
        plan = self._make_plan("t-r3-rej-pos", {"improved": True, "outcome": "IMPROVED",
                                               "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "r1")
        self._replay_plan(plan, "r2")
        env_b = self.advisor.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                              session_id="r3-rej-cons-sess")
        self.assertTrue(env_b["advice"]["suggestions"])
        target = env_b["advice"]["suggestions"][0]
        rej = self.advisor.reject_advice(
            self.pid, advice=env_b["advice"], suggestion_key=target["suggestion_key"],
            reason="digest consistency + no chat inflation", confirmed=True, request_key="r3-rej-cons-rk")
        self.assertTrue(rej["decision"]["decision_digest"])
        plain_after = self.advisor.advice(
            self.pid, objective=env_b["advice"]["objective"], filters=env_b["advice"]["filters"],
            scope=env_b["advice"]["view_scope"],
            plan_id=env_b["advice"]["plan_id"] if env_b["advice"]["view_scope"] == "plan" else None,
            now=env_b["advice"]["evaluated_at"], include_evaluations=env_b["advice"]["include_evaluations"],
            require_semantic_complete=env_b["advice"]["require_semantic_complete"],
            baseline_parameters=env_b["advice"]["baseline_parameters_input"],
            current_parameters=env_b["advice"]["current_parameters_input"])
        self.assertEqual(rej["after"]["advice_digest"], plain_after["advice_digest"])
        rev_sync = rej["chat"]["revision"]
        env_after = self.advisor.advice_with_chat(
            self.pid, objective=self.objective_record, persist_chat=True, session_id="r3-rej-cons-sess")
        self.assertEqual(env_after["advice"]["advice_digest"], rej["after"]["advice_digest"])
        self.assertEqual(env_after["chat"]["revision"], rev_sync)
        self.assertEqual(env_after["chat"]["draft"]["proposal"].get("advice_digest"),
                         env_after["advice"]["advice_digest"])
        rej2 = self.advisor.reject_advice(
            self.pid, advice=env_b["advice"], suggestion_key=target["suggestion_key"],
            reason="digest consistency + no chat inflation", confirmed=True, request_key="r3-rej-cons-rk")
        self.assertTrue(rej2["replayed"])
        self.assertEqual(rej2["decision"]["decision_id"], rej["decision"]["decision_id"])
        self.assertEqual(rej2["chat"]["revision"], rev_sync)

    def test_r3_rejection_ledger_first_and_crash_windows_converge_without_chat_leading_ledger(self):
        from contextlib import contextmanager
        plan = self._make_plan("t-r3-led-pos", {"improved": True, "outcome": "IMPROVED",
                                               "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "r1")
        self._replay_plan(plan, "r2")
        obj = self.objective_record

        env_a = self.advisor.advice_with_chat(self.pid, objective=obj, persist_chat=True, session_id="r3-win-a-sess")
        orig_db = self.advisor._db
        hit = [False]

        @contextmanager
        def fault_db(*, write=False):
            cm = orig_db(write=write)
            db = cm.__enter__()

            class CP:
                def execute(self, sql, *a, **kw):
                    if write and isinstance(sql, str) and "INSERT INTO advisor_decisions" in sql and not hit[0]:
                        hit[0] = True
                        raise RuntimeError("injected crash before ledger commit")
                    return db.execute(sql, *a, **kw)

                def __getattr__(self, k):
                    return getattr(db, k)

            try:
                yield CP()
            except BaseException as e:
                try:
                    cm.__exit__(type(e), e, e.__traceback__)
                except Exception:
                    pass
                raise
            else:
                cm.__exit__(None, None, None)

        self.advisor._db = fault_db
        try:
            with self.assertRaises(RuntimeError):
                self.advisor.reject_advice(self.pid, advice=env_a["advice"],
                                           suggestion_key=env_a["advice"]["suggestions"][0]["suggestion_key"],
                                           reason="winA", confirmed=True, request_key="r3-win-a-rk")
        finally:
            self.advisor._db = orig_db
        self.assertTrue(hit[0])
        adv_new = ExperienceAdvisorService(app_service=self.svc, clock=self.advisor._clock)
        self.assertEqual(len(adv_new.list_decisions(self.pid)["items"]), 0)
        self.assertTrue(adv_new.advice(self.pid, objective=obj)["suggestions"])
        cd_a = adv_new._chat().current_draft(self.pid, "r3-win-a-sess")
        self.assertTrue(cd_a["proposal"]["suggestions"])
        self.assertNotIn("last_rejection_decision_id", cd_a["proposal"])
        retry_a = adv_new.reject_advice(self.pid, advice=env_a["advice"],
                                        suggestion_key=env_a["advice"]["suggestions"][0]["suggestion_key"],
                                        reason="winA", confirmed=True, request_key="r3-win-a-rk")
        self.assertEqual(len(adv_new.list_decisions(self.pid)["items"]), 1)
        self.assertEqual(retry_a["after"]["suggestions"], [])
        adv_new.close()

        filters_b = {"hardware": "NVIDIA V100"}
        env_b = self.advisor.advice_with_chat(self.pid, objective=obj, filters=filters_b, persist_chat=True,
                                              session_id="r3-win-b-sess")
        orig_post = self.advisor._post_chat_recoverable
        bflag = [True]

        def fail_post_once(*a, **kw):
            if bflag[0]:
                bflag[0] = False
                raise RuntimeError("injected crash after ledger commit before Chat projection")
            return orig_post(*a, **kw)

        self.advisor._post_chat_recoverable = fail_post_once
        try:
            with self.assertRaises(RuntimeError):
                self.advisor.reject_advice(self.pid, advice=env_b["advice"],
                                           suggestion_key=env_b["advice"]["suggestions"][0]["suggestion_key"],
                                           reason="winB", confirmed=True, request_key="r3-win-b-rk")
        finally:
            self.advisor._post_chat_recoverable = orig_post

        adv_b2 = ExperienceAdvisorService(app_service=self.svc, clock=self.advisor._clock)
        decs_b = [d for d in adv_b2.list_decisions(self.pid)["items"] if d["reason"] == "winB"]
        self.assertEqual(len(decs_b), 1, "ledger decision committed first")
        self.assertFalse(any(s["suggestion_key"] == env_b["advice"]["suggestions"][0]["suggestion_key"]
                             for s in adv_b2.advice(self.pid, objective=obj, filters=filters_b)["suggestions"]))
        cd_b = adv_b2._chat().current_draft(self.pid, "r3-win-b-sess")
        self.assertNotEqual(cd_b["proposal"].get("last_rejection_decision_id"), decs_b[0]["decision_id"])

        healed = adv_b2.reject_advice(self.pid, advice=env_b["advice"],
                                      suggestion_key=env_b["advice"]["suggestions"][0]["suggestion_key"],
                                      reason="winB", confirmed=True, request_key="r3-win-b-rk")
        self.assertTrue(healed["replayed"])
        self.assertEqual(len([d for d in adv_b2.list_decisions(self.pid)["items"] if d["reason"] == "winB"]), 1)
        self.assertEqual(healed["chat"]["draft"]["proposal"].get("last_rejection_decision_id"),
                         decs_b[0]["decision_id"])
        env_after = adv_b2.advice_with_chat(self.pid, objective=obj, filters=filters_b, persist_chat=True, session_id="r3-win-b-sess")
        self.assertEqual(env_after["chat"]["revision"], healed["chat"]["revision"])
        adv_b2.close()

    def test_r3_refs_preserve_plan_objective_environment_and_search_model_hay_empty_fail_closed(self):
        from unittest.mock import patch
        plan = self._make_plan("t-r3-refs-pos", {"improved": True, "outcome": "IMPROVED",
                                                "metrics": {"delta_corpus_chrfpp": 1.3}}, default_lr=0.002)
        self._replay_plan(plan, "r1")
        self._replay_plan(plan, "r2")
        env = self.advisor.advice_with_chat(self.pid, objective=self.objective_record, persist_chat=True,
                                            session_id="r3-refs-sess")
        kinds = self._assert_chat_refs_resolvable(self.pid, env["chat"]["draft"])
        self.assertIn("plan", kinds, kinds)
        self.assertIn("objective", kinds, kinds)
        self.assertIn("template", kinds, kinds)

        from xmodel_ext.evaluation.independent import get_independent_evaluation_service, scenario_catalog
        ie = get_independent_evaluation_service(self.svc)
        scs = {s["id"]: s for s in scenario_catalog(self.pid)}
        s0 = scs["bidirectional_improve"]
        ie.evaluate(self.pid, s0["model_refs"], s0["protocol"], dataset=s0["dataset"],
                    benchmark=bool(s0.get("benchmark")), fixture_comet=s0.get("fixture_comet"))
        all_sc = self.advisor.search(self.pid, filters={})["scorecards"]
        self.assertTrue(all_sc)
        mismatch_sc = self.advisor.search(self.pid, filters={"model": "no-such-model-xyz-999"})["scorecards"]
        self.assertEqual(mismatch_sc, [])

        from xmodel_ext.contracts import advisor_r6 as _ar6
        fake_norm = [{"evaluation_id": "e1", "decision_digest": "a" * 64, "outcome": "IMPROVED",
                      "decision_action": "RECOMMEND_CANDIDATE", "comparable": True, "polarity": "positive",
                      "model_hay": [], "scorecards": []}]
        with patch.object(_ar6, "_verify_and_normalize_evaluations", return_value=fake_norm):
            sc_with_model = self.advisor.search(self.pid, filters={"model": "hy-mt"})["scorecards"]
            self.assertEqual(sc_with_model, [])
            sc_no_model = self.advisor.search(self.pid, filters={})["scorecards"]
            self.assertEqual(len(sc_no_model), 1)

if __name__ == "__main__":
    unittest.main()
