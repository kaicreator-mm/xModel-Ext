"""R6 09A experience ledger tests (`attemptEvent→Fact`; `runTerminal→Experience`).

Covers L3 09A first-test cases (failure, cancel, skip, negative result, duplicate
events), LLM-offline fact retention, restart compensation, unknown-history no-inference,
transactional outbox rollback, migration backup / old-program reopen / project isolation,
and item-by-item reconciliation against 06A runs/events/task_attempts.

Pure CPU / deterministic local fixtures only. Never calls an external LLM or touches GPU.
"""
from contextlib import closing
import hashlib
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "workflow"))

from test_r6_durable_engine import eng_node, external_node, seed_raw_dag, run_in_process

from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.experience import (
    ATTEMPT_FACT_EVENT_KINDS, FACT_SCHEMA_VERSION, LIBRARY, RUN_EXPERIENCE_SCHEMA_VERSION,
    RUN_TERMINAL_EVENT_KINDS, Fact, RunExperience, experience_from_run_terminal,
    fact_from_attempt_event, run_terminal_to_experience, attempt_event_to_fact,
    validate_fact, validate_run_experience,
)
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, policy_skip_receipt
from xmodel_ext.workflow.engine import (
    build_external_task_receipt, run_dag_graph, verify_dag_task_receipt,
)
from xmodel_ext.workflow.service import _handoff_preview_digest
from xmodel_ext.workflow.state import StateStore


def _hex(tag):
    return digest({"tag": tag})


def _receipt_for(run_id, plan_id, plan_digest, graph_digest, task_id, attempt, outputs, **extra):
    rec = {
        "format": "r6-06a-task-receipt-v1", "run_id": run_id, "plan_id": plan_id,
        "plan_digest": plan_digest, "graph_digest": graph_digest,
        "task_id": task_id, "stage_id": task_id, "attempt": attempt, "status": "SUCCEEDED",
        "source": "cpu_handler", "handler": "engineering.cpu_scripted",
        "input_digest": _hex(f"in-{task_id}-{attempt}"), "outputs": outputs,
        "output_digest": digest(outputs), "native_training": False, "training_authorized": False,
        "artifact": {"path": f"dag-artifacts/a-{task_id}-{attempt}.json", "sha256": _hex("art"), "bytes": 10},
    }
    rec.update(extra)
    return rec


class ExperienceContractTests(unittest.TestCase):
    def _sources(self):
        outputs = {
            "outcome": "POSITIVE",
            "metrics": {"delta_corpus_chrfpp": 1.25, "peak_memory_bytes": 4096},
            "supervised_tokens": 512, "actual_tokens": 1024,
        }
        rec = _receipt_for("run-1", "spec-1", _hex("pd"), _hex("gd"), "t1", 1, outputs,
                           parameters={"learning_rate": 0.001, "rank": 8, "seed": 0})
        rec["resume_ref"] = {"checkpoint": "ckpt-step-4", "cursor": 40}
        raw = canonical(rec).decode("utf-8")
        att = {
            "attempt_id": "att-1", "run_id": "run-1", "task_id": "t1", "attempt": 1,
            "status": "SUCCEEDED", "resource_kind": "gpu", "input_digest": rec["input_digest"],
            "output_digest": rec["output_digest"], "receipt_digest": digest(rec),
            "receipt_json": raw, "artifact_path": "dag-artifacts/a-t1-1.json",
            "worker_owner": "w", "worker_generation": 3, "lease_generation": 7,
            "lease_id": "lease-1", "job_id": "job-1", "resume_ref": canonical(rec["resume_ref"]).decode(),
            "started_at": 100.0, "finished_at": 105.5,
        }
        graph = {
            "schema": DAG_SCHEMA, "template_id": "tpl-1", "revision": 2, "template_digest": _hex("td"),
            "protocol_digest": _hex("proto"), "graph_digest": _hex("gd"),
            "nodes": [{
                "id": "t1", "kind": "capability", "capability": "train.lora",
                "parameters": {"learning_rate": 0.0005, "rank": 4, "seed": 0},
                "inputs": {"model": {"kind": "model", "id": "m1", "revision": 3}},
                "matrix": {"arm": "c25"},
                "method_ref": {"project_id": "p1", "kind": "method", "id": "lora", "revision": 2, "digest": _hex("m")},
                "preset_ref": {"project_id": "p1", "kind": "preset", "id": "pr1", "revision": 1, "digest": _hex("pr")},
            }],
            "order": ["t1"],
        }
        dag_run = {
            "run_id": "run-1", "project_id": "p1", "plan_digest": _hex("pd"), "plan_id": "plan-rev-1",
            "graph_digest": _hex("gd"), "execution_mode": "cpu_engineering", "graph": graph, "options": {},
        }
        plan_spec = {"parameters_json": canonical({"max_steps": 800, "seed": 0}).decode(),
                     "adapter_versions_json": canonical({"lora": "v2"}).decode()}
        lease = {"lease_id": "lease-1", "device_uuid": "GPU-UUID-01", "resource_kind": "gpu"}
        env_ref = {"project_id": "p1", "kind": "environment", "id": "env-1", "revision": 4,
                   "digest": _hex("envrev")}
        env_snap = {"digest": _hex("envsnap"), "sampled_at": 99.0,
                    "snapshot": {"capability_level": "GPU_CUDA", "gpu": {"name": "V100"}}}
        return rec, att, graph, dag_run, plan_spec, lease, env_ref, env_snap

    def test_attempt_event_to_fact_records_all_six_dimensions_and_aggregates_events(self):
        rec, att, graph, dag_run, plan_spec, lease, env_ref, env_snap = self._sources()
        start_ev = {"sequence": 10, "kind": "TASK_ATTEMPT_STARTED",
                    "detail": {"task_id": "t1", "attempt": 1, "attempt_id": "att-1", "input_digest": att["input_digest"]}}
        commit_ev = {"sequence": 12, "kind": "TASK_COMMITTED",
                     "detail": {"task_id": "t1", "attempt": 1, "attempt_id": "att-1",
                                "receipt_digest": att["receipt_digest"]}}
        f = attempt_event_to_fact(
            commit_ev, task_attempt=att, graph=graph, dag_run=dag_run, plan_spec=plan_spec,
            lease=lease, environment_ref=env_ref, environment_snapshot=env_snap,
            events=[commit_ev, start_ev], run={"plan_id": "spec-1"},
        )
        self.assertIsInstance(f, Fact)
        self.assertEqual(f.data["schema_version"], FACT_SCHEMA_VERSION)
        self.assertEqual((f.subject_kind, f.attempt_id, f.attempt, f.status, f.settled),
                         ("ATTEMPT", "att-1", 1, "SUCCEEDED", True))
        # Same aggregated Fact identity regardless of event ordering / entry point event.
        f_rev = fact_from_attempt_event(start_ev, task_attempt=att, graph=graph, dag_run=dag_run,
                                        plan_spec=plan_spec, lease=lease, environment_ref=env_ref,
                                        environment_snapshot=env_snap, events=[start_ev, commit_ev],
                                        run={"plan_id": "spec-1"})
        self.assertEqual(f_rev.fact_digest, f.fact_digest)
        self.assertEqual(f.data["source_event_sequences"], [10, 12])

        v = f.versions
        self.assertEqual(v["plan_digest"], _hex("pd"))
        self.assertEqual(v["plan_revision_id"], "plan-rev-1")
        self.assertEqual(v["run_spec_digest"], "spec-1")
        self.assertEqual(v["graph_digest"], _hex("gd"))
        self.assertEqual((v["template_id"], v["template_revision"]), ("tpl-1", 2))
        self.assertEqual(v["method_ref"]["id"], "lora")
        self.assertEqual(v["preset_ref"]["id"], "pr1")
        self.assertEqual(v["handler"], "engineering.cpu_scripted")
        self.assertEqual(v["adapter_versions"], {"lora": "v2"})
        self.assertEqual(v["receipt_digest"], att["receipt_digest"])

        p = f.parameters
        self.assertEqual(p["node"]["rank"], 4)
        self.assertEqual(p["plan"]["max_steps"], 800)
        self.assertEqual(p["effective"]["learning_rate"], 0.001)
        self.assertEqual(p["seed"], 0, "seed=0 must be preserved, never dropped by truthiness")
        self.assertEqual(p["matrix"], {"arm": "c25"})

        e = f.environment
        self.assertEqual(e["status"], "OBSERVED")
        self.assertEqual(e["device_uuid"], "GPU-UUID-01")
        self.assertEqual(e["snapshot"]["capability_level"], "GPU_CUDA")
        self.assertEqual(e["snapshot_digest"], _hex("envsnap"))
        self.assertNotIn("environment.snapshot", f.unknown_fields)

        r = f.resources
        self.assertAlmostEqual(r["duration_seconds"], 5.5)
        self.assertEqual((r["lease_generation"], r["worker_generation"]), (7, 3))
        self.assertEqual(r["usage"]["actual_tokens"], 1024)
        self.assertEqual(r["usage"]["supervised_tokens"], 512)
        self.assertEqual(r["usage"]["peak_memory_bytes"], 4096)

        m = f.metrics
        self.assertEqual(m["status"], "OBSERVED")
        self.assertEqual(m["values"]["delta_corpus_chrfpp"], 1.25)
        self.assertEqual(m["negative_result"], False)
        self.assertEqual(f.data["invalidated"], False)

        recov = f.recovery
        self.assertEqual(recov["resume_ref"], {"checkpoint": "ckpt-step-4", "cursor": 40})
        self.assertEqual(recov["resume_ref_source"], "task_attempts")
        self.assertEqual(recov["artifact_path"], "dag-artifacts/a-t1-1.json")
        self.assertEqual(recov["checkpoint"], "ckpt-step-4")
        self.assertEqual((recov["first_event_sequence"], recov["last_event_sequence"]), (10, 12))

        # Round-trip & immutability of validation.
        self.assertEqual(validate_fact(f.to_dict()).fact_digest, f.fact_digest)
        self.assertEqual(validate_fact(f).fact_digest, f.fact_digest)
        self.assertIs(validate_fact(f), f)
        self.assertEqual(len(LIBRARY), 16)

    def test_unknown_history_and_tampered_receipt_never_inferred(self):
        ev = {"sequence": 4, "kind": "TASK_COMMITTED",
              "detail": {"task_id": "t-old", "attempt": 1, "attempt_id": "a-old"}}
        att = {"attempt_id": "a-old", "run_id": "run-old", "task_id": "t-old", "attempt": 1,
               "status": "SUCCEEDED", "resource_kind": "cpu", "input_digest": _hex("i"),
               "receipt_digest": None, "receipt_json": None, "started_at": 10.0, "finished_at": None,
               "resume_ref": None}
        f = fact_from_attempt_event(ev, task_attempt=att, project_id="p-old", run_id="run-old")
        self.assertEqual(f.metrics["status"], "UNKNOWN")
        self.assertEqual(f.metrics["values"], {})
        self.assertIsNone(f.metrics["outputs"])
        self.assertIsNone(f.metrics["negative_result"], "COMPLETED without evidence is not positive")
        self.assertIsNone(f.environment["snapshot"])
        self.assertIsNone(f.resources["duration_seconds"])
        self.assertIsNone(f.recovery["resume_ref"])
        for field in ("receipt", "metrics.values", "environment.snapshot", "resources.duration_seconds"):
            self.assertIn(field, f.unknown_fields)
        self.assertEqual(f.parameters["effective"], None)

        # Tampered receipt (digest mismatch) must never be used as Fact metrics.
        bad_rec = {"format": "r6-06a-task-receipt-v1", "run_id": "run-old", "task_id": "t-old",
                   "attempt": 1, "outputs": {"metrics": {"fake": 999}}}
        att_bad = dict(att, receipt_json=canonical(bad_rec).decode(), receipt_digest="0" * 64)
        f_bad = fact_from_attempt_event(ev, task_attempt=att_bad, project_id="p-old", run_id="run-old")
        self.assertEqual(f_bad.versions["receipt_integrity"], "MISMATCH")
        self.assertIsNone(f_bad.metrics["outputs"])
        self.assertNotIn("fake", f_bad.metrics["values"])
        self.assertIn("receipt", f_bad.unknown_fields)

    def test_negative_results_and_policy_skip_never_conflated(self):
        neg_ev = {"sequence": 5, "kind": "TASK_COMMITTED",
                  "detail": {"task_id": "n1", "attempt": 1, "attempt_id": "an"}}
        rec = _receipt_for("r", "sp", _hex("pd"), _hex("gd"), "n1", 1,
                           {"outcome": "NEGATIVE", "improved": False,
                            "metrics": {"delta_corpus_chrfpp": -3.2, "delta_sentence_chrfpp": -1.1}})
        att = {"attempt_id": "an", "run_id": "r", "task_id": "n1", "attempt": 1, "status": "SUCCEEDED",
               "receipt_json": canonical(rec).decode(), "receipt_digest": digest(rec),
               "input_digest": _hex("i"), "started_at": 1.0, "finished_at": 2.0}
        f_neg = fact_from_attempt_event(neg_ev, task_attempt=att, project_id="p", run_id="r")
        self.assertEqual(f_neg.status, "SUCCEEDED", "negative quality result is not execution failure")
        self.assertTrue(f_neg.negative_result)
        self.assertEqual(f_neg.metrics["quality_status"], "NEGATIVE")
        self.assertEqual(f_neg.metrics["values"]["delta_corpus_chrfpp"], -3.2)
        self.assertFalse(f_neg.policy_skip)

        # Unlabelled metric sign is NOT guessed as negative or positive.
        rec_plain = _receipt_for("r", "sp", _hex("pd"), _hex("gd"), "n1", 1,
                                 {"metrics": {"some_delta": -5}})
        att_plain = dict(att, receipt_json=canonical(rec_plain).decode(), receipt_digest=digest(rec_plain))
        f_plain = fact_from_attempt_event(neg_ev, task_attempt=att_plain, project_id="p", run_id="r")
        self.assertIsNone(f_plain.negative_result)
        self.assertEqual(f_plain.metrics["values"]["some_delta"], -5)

        # Policy skip Fact has no attempt row and never overlaps an attempt Fact key.
        skip_ev = {"sequence": 9, "kind": "TASK_SKIPPED",
                   "detail": {"task_id": "s1", "policy_skip": True, "status": "SKIPPED",
                              "reason": "condition false", "receipt_digest": _hex("skiprd")}}
        f_skip = fact_from_attempt_event(skip_ev, project_id="p", run_id="r")
        self.assertEqual(f_skip.data["subject_kind"], "TASK")
        self.assertIsNone(f_skip.attempt_id)
        self.assertTrue(f_skip.policy_skip)
        self.assertEqual(f_skip.metrics["status"], "NOT_APPLICABLE")

        # Forged policy_skip on FAILED cannot pass normalizer.
        forged = dict(f_neg.data, status="FAILED", policy_skip=True, settled=True)
        forged.pop("fact_digest", None)
        with self.assertRaises(ContractError):
            Fact(forged)

    def test_fact_and_experience_digest_integrity_and_cross_project_guards(self):
        ev = {"sequence": 3, "kind": "TASK_FAILED",
              "detail": {"task_id": "t", "attempt": 1, "attempt_id": "a", "error_type": "RuntimeError", "reason": "boom"}}
        f = fact_from_attempt_event(ev, project_id="p1", run_id="r1")
        self.assertEqual((f.status, f.data["failure"]["type"]), ("FAILED", "RuntimeError"))
        tampered = f.to_dict()
        tampered["status"] = "SUCCEEDED"
        tampered["settled"] = True
        with self.assertRaises(ContractError):
            Fact(tampered)
        non_finite = f.data
        non_finite["metrics"] = dict(non_finite["metrics"], values={"x": float("nan")})
        non_finite.pop("fact_digest", None)
        with self.assertRaises(ContractError):
            Fact(non_finite)

        rex = run_terminal_to_experience(
            {"sequence": 8, "kind": "FAILED", "detail": {"detail": "boom"}},
            facts=[f], project_id="p1", run_id="r1",
            task_snapshot=[{"task_id": "t", "position": 0, "status": "FAILED"}],
            recorded_at=50.0, generation=1,
        )
        self.assertEqual(rex.data["schema_version"], RUN_EXPERIENCE_SCHEMA_VERSION)
        self.assertEqual((rex.status, rex.outcome), ("FAILED", "FAILED"))
        self.assertEqual(rex.fact_ids, [f.fact_id])
        self.assertEqual(rex.data["fact_digests"], {f.fact_id: f.fact_digest})
        self.assertEqual(rex.data["metrics"]["quality_status"], "UNEVALUATED")
        self.assertEqual(rex.data["metrics"]["adoption_status"], "NOT_DETERMINED")
        self.assertEqual(rex.data["recovery"]["last_event_sequence"], 8)
        self.assertEqual(rex.data["recovery"]["task_event_sequences"], [3])
        d = rex.to_dict()
        self.assertFalse(d["runnable"] or d["training_authorized"] or d["adoption_granted"])
        self.assertEqual(validate_run_experience(d).experience_digest, rex.experience_digest)
        with self.assertRaises(ContractError):
            experience_from_run_terminal(
                {"sequence": 9, "kind": "COMPLETE", "detail": {}}, facts=[f],
                project_id="OTHER_PROJECT", run_id="r1")
        bad_outcome = rex.data
        bad_outcome.pop("fact_digest", None)
        bad_outcome["outcome"] = "SUCCEEDED"
        with self.assertRaises(ContractError):
            RunExperience(bad_outcome)

        # Foreign environment ref is never attached to another project's Fact.
        f_foreign = fact_from_attempt_event(ev, project_id="p1", run_id="r1",
                                            environment_ref={"project_id": "p2", "kind": "environment", "id": "e"})
        self.assertIsNone(f_foreign.environment["ref"])
        self.assertIn("environment.ref", f_foreign.unknown_fields)

        self.assertIn("COMPLETE", RUN_TERMINAL_EVENT_KINDS)
        self.assertIn("TASK_FAILED", ATTEMPT_FACT_EVENT_KINDS)
        self.assertEqual(len(LIBRARY), 16, "historical seed library untouched")
        with self.assertRaises(ContractError):
            fact_from_attempt_event({"kind": "COMPLETE", "detail": {}}, project_id="p1", run_id="r1")
        with self.assertRaises(ContractError):
            experience_from_run_terminal({"kind": "TASK_COMMITTED", "detail": {}},
                                         project_id="p1", run_id="r1")


class ExperienceLedgerStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = [1000.0]
        self.path = self.root / "workspace.sqlite3"
        self.store = StateStore(self.path, clock=lambda: self.clock[0])
        self.pid = self.store.create_project("proj-a", "translation")["id"]
        self.other_pid = self.store.create_project("proj-b", "translation")["id"]

    def _seed(self, graph, key, *, pid=None, facts=None):
        return seed_raw_dag(self.store, pid or self.pid, graph, key, facts=facts)

    def _run(self, rid, graph, *, owner="worker-1", handlers=None, facts=None):
        row = self.store.claim(rid, owner, ttl=60)
        return run_dag_graph(graph, store=self.store, run_id=rid, owner=owner, generation=row,
                             run_dir=self.root / "runs" / rid, handlers=handlers, facts=facts)

    def test_success_run_six_dimensions_and_no_second_execution_ledger(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("t1", params={"seed": 0, "learning_rate": 0.002, "emit": {"skip_default": True}}),
                eng_node("t2", deps=["t1"], params={"seed": 0, "rank": 16}),
            ],
            "dependencies": {"t1": [], "t2": ["t1"]},
        }
        row, pdg, _ = self._seed(g, "succ-1")
        rid = row["id"]

        def handler(ctx):
            self.clock[0] += 2.5
            return {"metrics": {"score": 0.75}, "outcome": "POSITIVE", "task": ctx.task_id, "attempt": ctx.attempt}

        res = self._run(rid, g, handlers={"engineering.cpu_scripted": handler})
        self.assertEqual((res["state"], res["outcome"]), ("COMPLETE", "SUCCEEDED"))
        runs_after = self.store.run(rid)
        self.assertEqual(runs_after["state"], "COMPLETE")
        self.assertEqual(runs_after["events"][-1]["kind"], "COMPLETE",
                         "06A run terminal event remains the last 06A event")

        facts = self.store.experience_facts(self.pid, run_id=rid)
        self.assertEqual(len(facts), 2)
        self.assertEqual({f["subject_kind"] for f in facts}, {"ATTEMPT"})
        for f in facts:
            self.assertEqual(f["project_id"], self.pid)
            self.assertEqual(f["status"], "SUCCEEDED")
            self.assertTrue(f["settled"])
            self.assertEqual(f["versions"]["plan_digest"], pdg)
            self.assertEqual(f["versions"]["run_spec_digest"], row["plan_id"])
            self.assertEqual(f["parameters"]["seed"], 0)
            self.assertAlmostEqual(f["resources"]["duration_seconds"], 2.5)
            self.assertEqual(f["metrics"]["values"], {"score": 0.75})
            self.assertFalse(f["metrics"]["negative_result"])
            self.assertEqual(f["environment"]["resource_kind"], "cpu")
            self.assertEqual(f["environment"]["execution_mode"], "cpu_engineering")
            self.assertIsNotNone(f["recovery"]["resume_ref"])
            self.assertEqual(f["recovery"]["last_event_sequence"], f["source_event_sequences"][-1])
            self.assertTrue(f["recovery"]["artifact_path"].startswith("dag-artifacts/"))
        t1f = next(f for f in facts if f["task_id"] == "t1")
        self.assertEqual(t1f["parameters"]["node"]["learning_rate"], 0.002)
        self.assertEqual(t1f["versions"]["receipt_integrity"], "VERIFIED")

        exps = self.store.run_experiences(self.pid, run_id=rid)
        self.assertEqual(len(exps), 1)
        exp = exps[0]
        self.assertEqual((exp["status"], exp["outcome"]), ("COMPLETE", "SUCCEEDED"))
        self.assertEqual(set(exp["fact_ids"]), {f["fact_id"] for f in facts})
        self.assertEqual(exp["fact_digests"], {f["fact_id"]: f["fact_digest"] for f in facts})
        self.assertEqual(exp["metrics"]["quality_status"], "UNEVALUATED")
        self.assertEqual(exp["metrics"]["adoption_status"], "NOT_DETERMINED")
        self.assertFalse(exp["training_authorized"])
        self.assertEqual(exp["analysis_status"], "PENDING")
        self.assertIsNone(exp["analysis"])
        # Recovery position matches 06A task states and committed receipts, and is a
        # consistent superset of dag_runs.cursor (never missing graph/plan digests).
        dr = self.store.dag_run(rid)
        for k, val in dr["cursor"].items():
            self.assertEqual(exp["recovery"]["cursor"][k], val, f"cursor field {k} matches dag_runs.cursor")
        self.assertEqual(exp["recovery"]["cursor"]["run_id"], rid)
        self.assertEqual(exp["recovery"]["cursor"]["graph_digest"], dr["graph_digest"])
        self.assertEqual(exp["recovery"]["cursor"]["plan_digest"], dr["plan_digest"])
        self.assertEqual(exp["recovery"]["cursor_digest"], digest(exp["recovery"]["cursor"]))
        self.assertEqual(exp["recovery"]["last_event_sequence"], exp["terminal_event_sequence"])
        committed = {t["task_id"]: t["receipt_digest"] for t in self.store.dag_tasks(rid)}
        self.assertEqual(exp["recovery"]["committed_receipts"], committed)

        # Side tables added; no second runs/attempts table. 06A events untouched by ledger reads/compensation.
        self.store.compensate_experience_ledger(project_id=self.pid)
        self.assertEqual(self.store.run(rid)["events"], runs_after["events"])
        with closing(sqlite3.connect(self.path)) as raw:
            tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertTrue({"runs", "events", "task_attempts", "dag_runs", "dag_tasks",
                             "experience_outbox", "experience_facts", "experience_ledger"} <= tables)
            self.assertFalse(any(t.startswith("experience_runs") or t.startswith("experience_tasks")
                                 for t in tables))
            ev_n = raw.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (rid,)).fetchone()[0]
        self.assertEqual(ev_n, len(runs_after["events"]))

        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["attempt_event_count"], 4)  # 2 starts + 2 commits
        self.assertEqual(audit["summary"]["run_terminal_linked_count"], 1)
        self.assertEqual(audit["summary"]["attempts_without_fact_count"], 0)
        self.assertTrue(all(e["ok"] for e in audit["event_links"]))
        self.assertTrue(all(f["ok"] for f in audit["fact_links"]))
        self.assertTrue(all(a["ok"] for a in audit["attempt_links"]))

    def test_failure_skip_block_negative_and_event_reconciliation(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("ok_pos", params={"emit": {"outcome": "POSITIVE", "metrics": {"delta": 1.0}}}),
                eng_node("neg_done", params={"emit": {"outcome": "NEGATIVE", "improved": False,
                                                    "metrics": {"delta_chrfpp": -3.2}}}),
                eng_node("bad", params={"fail_with": "branch_boom"}),
                eng_node("skip_me", cond={"fact": "signal.go", "op": "eq", "value": True},
                         params={"emit": {"never": 1}}),
                eng_node("dep_bad", deps=["bad"]),
            ],
            "dependencies": {"ok_pos": [], "neg_done": [], "bad": [], "skip_me": [], "dep_bad": ["bad"]},
        }
        row, _, _ = self._seed(g, "mix-fail", facts={"signal": {"go": False}})
        rid = row["id"]
        res = self._run(rid, g)
        self.assertEqual(res["state"], "FAILED")
        self.assertEqual(res["tasks"], {"ok_pos": "SUCCEEDED", "neg_done": "SUCCEEDED", "bad": "FAILED",
                                        "skip_me": "SKIPPED", "dep_bad": "BLOCKED"})

        facts = self.store.experience_facts(self.pid, run_id=rid)
        self.assertEqual(len(facts), 5, "one Fact per executed attempt + task-level skip/block facts")
        by_task = {f["task_id"]: f for f in facts}
        self.assertEqual(by_task["bad"]["status"], "FAILED")
        self.assertEqual(by_task["bad"]["failure"]["code"], "DagTaskFailed")
        self.assertEqual(by_task["bad"]["failure"]["detail"], "branch_boom")
        self.assertFalse(by_task["bad"]["policy_skip"])

        self.assertEqual(by_task["skip_me"]["subject_kind"], "TASK")
        self.assertIsNone(by_task["skip_me"]["attempt_id"])
        self.assertEqual(by_task["skip_me"]["status"], "SKIPPED")
        self.assertTrue(by_task["skip_me"]["policy_skip"])
        self.assertTrue(by_task["skip_me"]["skip_reason"])

        self.assertEqual(by_task["dep_bad"]["status"], "BLOCKED")
        self.assertFalse(by_task["dep_bad"]["policy_skip"])

        self.assertEqual(by_task["neg_done"]["status"], "SUCCEEDED")
        self.assertTrue(by_task["neg_done"]["metrics"]["negative_result"])
        self.assertEqual(by_task["neg_done"]["metrics"]["quality_outcome"], "NEGATIVE")
        self.assertEqual(by_task["neg_done"]["metrics"]["values"]["delta_chrfpp"], -3.2)

        # Skip policy never fakes task_attempts rows.
        self.assertEqual(len(self.store.dag_attempts(rid, task_id="skip_me")), 0)

        exps = self.store.run_experiences(self.pid, run_id=rid)
        self.assertEqual(len(exps), 1)
        exp = exps[0]
        self.assertEqual((exp["status"], exp["outcome"]), ("FAILED", "FAILED"))
        self.assertTrue(exp["metrics"]["has_negative_result"])
        self.assertEqual([n["task_id"] for n in exp["metrics"]["negative_results"]], ["neg_done"])
        tmap = {t["task_id"]: t for t in exp["tasks"]}
        for tid, st in res["tasks"].items():
            self.assertEqual(tmap[tid]["final_status"], st)
        self.assertTrue(tmap["skip_me"]["policy_skip"])
        self.assertFalse(tmap["dep_bad"]["policy_skip"])
        self.assertFalse(tmap["bad"]["policy_skip"])

        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        linked_kinds = {e["kind"] for e in audit["event_links"]}
        for k in ("TASK_COMMITTED", "TASK_FAILED", "TASK_SKIPPED", "TASK_BLOCKED", "FAILED"):
            self.assertIn(k, linked_kinds)
        self.assertEqual(audit["summary"]["run_terminal_event_count"], 1)
        self.assertEqual(audit["summary"]["run_terminal_linked_count"], 1)

    def test_gate_condition_failure_before_attempt_is_task_fact_not_attempt_fact(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("c")], "dependencies": {"c": []}}
        row, _, _ = self._seed(g, "gate-err")
        rid = row["id"]
        gen = self.store.claim(rid, "wg")
        self.store.fail_dag_gate_error(rid, "wg", gen, "c", "ValueError", "bad condition expr")
        self.store.mark_remaining_tasks_blocked_for_failed_exit(rid)
        self.store.finish_dag_run(rid, "wg", gen, "FAILED", "gate failed")

        facts = self.store.experience_facts(self.pid, run_id=rid)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f["subject_kind"], "TASK")
        self.assertIsNone(f["attempt_id"])
        self.assertEqual(f["status"], "FAILED")
        self.assertEqual(f["failure"]["code"], "CONDITION_EVALUATION_ERROR")
        self.assertFalse(f["policy_skip"])
        self.assertEqual(len(self.store.dag_attempts(rid)), 0)
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rid)["ok"])

    def test_cancel_queued_and_running_attempt_and_cancel_wins_race(self):
        # A) Cancel QUEUED DAG run immediately.
        gq = {"schema": DAG_SCHEMA, "nodes": [eng_node("n1"), eng_node("n2", deps=["n1"])],
              "dependencies": {"n1": [], "n2": ["n1"]}}
        row_q, _, _ = self._seed(gq, "cancel-queued")
        rq = row_q["id"]
        out = self.store.cancel_dag_run(rq)
        self.assertTrue(out["cancelled"])
        fq = self.store.experience_facts(self.pid, run_id=rq)
        self.assertEqual(len(fq), 2)
        self.assertTrue(all(f["status"] == "CANCELLED" and f["subject_kind"] == "TASK" and f["attempt_id"] is None
                            for f in fq))
        self.assertFalse(any(f["policy_skip"] for f in fq))
        eq = self.store.run_experiences(self.pid, run_id=rq)
        self.assertEqual((eq[0]["status"], eq[0]["outcome"]), ("CANCELLED", "CANCELLED"))
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rq)["ok"])

        # B) Running attempt cancelled (attempt-bound CANCELLED Fact, not task-level).
        gr = {"schema": DAG_SCHEMA, "nodes": [eng_node("r1"), eng_node("r2")],
              "dependencies": {"r1": [], "r2": []}}
        row_r, _, _ = self._seed(gr, "cancel-running")
        rr = row_r["id"]
        gen = self.store.claim(rr, "w-run")
        lm = self.store.leases
        from xmodel_ext.workflow.engine import dag_task_job_id
        jid = dag_task_job_id(rr, "r1")
        lm.enqueue(jid, self.pid, kind="cpu", run_id=rr)
        grant = lm.acquire(jid, owner="w-run", ttl_seconds=60,
                           resume_ref={"dag_task": "r1", "run_id": rr, "step": 3})
        att = self.store.begin_dag_attempt(
            rr, "w-run", gen, "r1", job_id=jid, lease_generation=grant.generation,
            lease_id=grant.lease_id, lease_owner="w-run", input_digest=_hex("in-r1"),
            expires_at=grant.expires_at)
        self.store.cancel_dag_run(rr)  # CANCEL_REQUESTED while RUNNING
        self.store.abort_dag_attempt(rr, "w-run", gen, att["attempt_id"],
                                     attempt_status="CANCELLED", task_status="CANCELLED",
                                     detail="cancel requested")
        self.store.cancel_owned_dag_run(rr, "w-run", gen, detail="cancel acknowledged")
        self.assertEqual(self.store.run(rr)["state"], "CANCELLED")

        f_attempt = [f for f in self.store.experience_facts(self.pid, run_id=rr, task_id="r1")
                     if f["subject_kind"] == "ATTEMPT"]
        self.assertEqual(len(f_attempt), 1)
        self.assertEqual(f_attempt[0]["attempt_id"], att["attempt_id"])
        self.assertEqual(f_attempt[0]["status"], "CANCELLED")
        self.assertEqual(f_attempt[0]["recovery"]["resume_ref"],
                         {"dag_task": "r1", "run_id": rr, "step": 3})
        f_unstarted = [f for f in self.store.experience_facts(self.pid, run_id=rr, task_id="r2")]
        self.assertEqual(len(f_unstarted), 1)
        self.assertEqual(f_unstarted[0]["subject_kind"], "TASK")
        self.assertEqual(f_unstarted[0]["status"], "CANCELLED")
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rr)["ok"])

        # C) Cancel race arbitration: cancel committed first, worker finish(FAILED/COMPLETE) -> CANCELLED.
        gc = {"schema": DAG_SCHEMA, "nodes": [eng_node("c1")], "dependencies": {"c1": []}}
        row_c, _, _ = self._seed(gc, "cancel-race")
        rc = row_c["id"]
        genc = self.store.claim(rc, "w-race")
        self.store.cancel_dag_run(rc)
        self.store.finish_dag_run(rc, "w-race", genc, "FAILED", "worker tried to fail")
        self.assertEqual(self.store.run(rc)["state"], "CANCELLED")
        ec = self.store.latest_run_experience(self.pid, rc)
        self.assertEqual((ec["status"], ec["outcome"]), ("CANCELLED", "CANCELLED"))
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rc)["ok"])

    def test_pause_abort_and_stale_lease_reconcile_attempt_facts(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("a"), eng_node("b")],
             "dependencies": {"a": [], "b": []}}
        row, _, _ = self._seed(g, "pause-abort")
        rid = row["id"]
        gen = self.store.claim(rid, "wp")
        lm = self.store.leases
        from xmodel_ext.workflow.engine import dag_task_job_id
        ja = dag_task_job_id(rid, "a")
        lm.enqueue(ja, self.pid, kind="cpu", run_id=rid)
        grant = lm.acquire(ja, owner="wp", ttl_seconds=60)
        att = self.store.begin_dag_attempt(rid, "wp", gen, "a", job_id=ja,
                                           lease_generation=grant.generation, lease_id=grant.lease_id,
                                           lease_owner="wp", input_digest=_hex("pa"),
                                           expires_at=grant.expires_at)
        self.store.abort_dag_attempt(rid, "wp", gen, att["attempt_id"], attempt_status="INTERRUPTED",
                                     task_status="PAUSED", detail="pause requested")
        fa = self.store.experience_facts(self.pid, run_id=rid, task_id="a")
        self.assertEqual(len(fa), 1)
        self.assertEqual((fa[0]["status"], fa[0]["settled"], fa[0]["attempt_id"]),
                         ("INTERRUPTED", True, att["attempt_id"]))
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rid)["ok"])

    def test_retry_keeps_attempt_history_and_creates_immutable_experience_per_terminal(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [eng_node("bad", params={"fail_with": "first_boom"}), eng_node("keep")],
            "dependencies": {"bad": [], "keep": []},
        }
        row, _, _ = self._seed(g, "retry-hist")
        rid = row["id"]
        res1 = self._run(rid, g, owner="w1")
        self.assertEqual(res1["state"], "FAILED")
        facts1 = self.store.experience_facts(self.pid, run_id=rid)
        bad_f1 = next(f for f in facts1 if f["task_id"] == "bad")
        self.assertEqual((bad_f1["attempt"], bad_f1["status"]), (1, "FAILED"))
        keep_f1 = next(f for f in facts1 if f["task_id"] == "keep")
        exp1_before = self.store.latest_run_experience(self.pid, rid)

        self.clock[0] = 2000.0
        self.store.retry_dag_run(rid, task_id="bad")
        res2 = self._run(rid, g, owner="w2", handlers={
            "engineering.cpu_scripted": lambda ctx: {"ok": True, "attempt": ctx.attempt}})
        self.assertEqual(res2["state"], "COMPLETE")

        bad_facts = self.store.experience_facts(self.pid, run_id=rid, task_id="bad")
        self.assertEqual(len(bad_facts), 2)
        b1 = next(f for f in bad_facts if f["attempt"] == 1)
        b2 = next(f for f in bad_facts if f["attempt"] == 2)
        self.assertEqual(b1["fact_digest"], bad_f1["fact_digest"], "attempt 1 Fact never overwritten")
        self.assertEqual((b1["status"], b2["status"]), ("FAILED", "SUCCEEDED"))
        self.assertNotEqual(b1["attempt_id"], b2["attempt_id"])

        exps = self.store.run_experiences(self.pid, run_id=rid)
        self.assertEqual(len(exps), 2)
        by_st = {e["status"]: e for e in exps}
        self.assertEqual(by_st["FAILED"]["experience_id"], exp1_before["experience_id"])
        self.assertEqual(by_st["FAILED"]["experience_digest"], exp1_before["experience_digest"])
        self.assertLess(by_st["FAILED"]["terminal_event_sequence"], by_st["COMPLETE"]["terminal_event_sequence"])
        # Healthy `keep` was never re-executed on retry (06A prefix reuse).
        keep_facts = self.store.experience_facts(self.pid, run_id=rid, task_id="keep")
        self.assertEqual(len(keep_facts), 1)
        self.assertEqual(keep_facts[0]["fact_id"], keep_f1["fact_id"])

        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["run_terminal_event_count"], 2)
        self.assertEqual(audit["summary"]["run_terminal_linked_count"], 2)
        self.assertEqual(audit["summary"]["task_attempts_count"], 3)
        self.assertEqual(audit["summary"]["attempt_fact_count"], 3)

    def test_duplicate_commits_skips_and_raw_duplicate_events_are_idempotent(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [eng_node("ok1"), eng_node("sk", cond={"fact": "signal.go", "op": "eq", "value": True})],
            "dependencies": {"ok1": [], "sk": []},
        }
        row, _, _ = self._seed(g, "dup-events", facts={"signal": {"go": False}})
        rid = row["id"]
        res = self._run(rid, g)
        self.assertEqual(res["state"], "COMPLETE")
        facts_before = self.store.experience_facts(self.pid, run_id=rid)
        exps_before = self.store.run_experiences(self.pid, run_id=rid)

        # Duplicate attempt delivery at log/outbox level simulates crash/replay.
        with closing(sqlite3.connect(self.path)) as raw:
            src_events = raw.execute(
                "SELECT kind,detail_json FROM events WHERE run_id=? AND kind IN "
                "('TASK_COMMITTED','TASK_ATTEMPT_STARTED','TASK_SKIPPED','COMPLETE')", (rid,)).fetchall()
            for kind, dj in src_events:
                raw.execute("INSERT INTO events(run_id,kind,detail_json) VALUES(?,?,?)", (rid, kind, dj))
            raw.commit()

        # Also duplicate process_experience_outbox / compensate calls repeatedly.
        for _ in range(3):
            self.store.process_experience_outbox(run_id=rid)
            self.store.compensate_experience_ledger(project_id=self.pid)
        def _core_only(rows):
            return [{k: v for k, v in r.items() if k != "source_event_sequences"} for r in rows]
        self.assertEqual(_core_only(self.store.experience_facts(self.pid, run_id=rid)), _core_only(facts_before),
                         "duplicate deliveries never change Fact content or digests")
        self.assertEqual(len(self.store.experience_facts(self.pid, run_id=rid, include_history=True)),
                         len(facts_before), "duplicate deliveries append zero new Fact versions")
        self.assertEqual(self.store.run_experiences(self.pid, run_id=rid), exps_before)

        # Outbox links BOTH original and duplicate attempt events to the same Fact.
        outbox_done = self.store.experience_outbox_items(run_id=rid, state="DONE")
        fact_links = {}
        for o in outbox_done:
            if o["fact_id"]:
                fact_links.setdefault(o["fact_id"], []).append(o["event_sequence"])
        for f in facts_before:
            if f["attempt_id"] is not None:
                self.assertGreaterEqual(len(fact_links[f["fact_id"]]), 4,
                                        "start+commit+duplicates aggregate into one attempt Fact")
            else:
                self.assertEqual(len(fact_links[f["fact_id"]]), 2,
                                 "original + duplicate TASK_SKIPPED link to the same skip Fact")

        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["unlinked_attempt_event_count"], 0)
        self.assertTrue(any(e.get("deduped_terminal") for e in audit["event_links"]))
        self.assertTrue(all(x["ok"] for x in audit["experience_links"]))

    def test_receipt_invalidation_fail_closed_and_settled_fact_immutable_triggers(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [eng_node("a"), eng_node("hold", cond={"fact": "signal.missing", "op": "eq", "value": True})],
            "dependencies": {"a": [], "hold": []},
        }
        row, _, _ = self._seed(g, "inv-case")
        rid = row["id"]
        res = self._run(rid, g)
        self.assertEqual(res["state"], "PAUSED")
        fa_before = self.store.experience_facts(self.pid, run_id=rid, task_id="a")[0]
        self.assertEqual(fa_before["status"], "SUCCEEDED")

        self.store.resume_dag_run(rid)
        gen = self.store.claim(rid, "wi")
        self.store.mark_dag_receipt_invalid(rid, "wi", gen, "a", "artifact removed")
        fa_after = self.store.experience_facts(self.pid, run_id=rid, task_id="a")[0]
        self.assertNotEqual(fa_after["fact_id"], fa_before["fact_id"],
                            "receipt invalidation appends a new immutable Fact version")
        self.assertEqual(fa_after["supersedes_fact_id"], fa_before["fact_id"])
        self.assertEqual(fa_after["version_index"], 2)
        self.assertEqual((fa_after["status"], fa_after["invalidated"]), ("FAILED", True))
        self.assertEqual(fa_after["failure"]["code"], "RECEIPT_VERIFICATION_FAILED")
        self.assertEqual(fa_after["versions"]["receipt_digest"], fa_before["versions"]["receipt_digest"])
        # Old Fact version row is retained verbatim with its original digest and status.
        old_kept = self.store.experience_fact(self.pid, fa_before["fact_id"])
        self.assertEqual(old_kept["status"], "SUCCEEDED")
        self.assertEqual(old_kept["fact_digest"], fa_before["fact_digest"])
        self.assertEqual(old_kept["version_index"], 1)
        self.assertEqual(len(self.store.experience_facts(self.pid, run_id=rid, task_id="a",
                                                        include_history=True)), 2)
        # 06A task_attempts row is never modified.
        self.assertEqual(self.store.dag_attempts(rid, task_id="a")[0]["status"], "SUCCEEDED")

        # Append-only: neither new nor old Fact versions nor bookkeeping columns can be UPDATEd/DELETEd.
        with closing(sqlite3.connect(self.path)) as raw:
            for target_fid in (fa_after["fact_id"], fa_before["fact_id"]):
                for stmt in (
                    "UPDATE experience_facts SET status='RUNNING' WHERE fact_id=?",
                    "UPDATE experience_facts SET version_index=99 WHERE fact_id=?",
                    "UPDATE experience_facts SET last_event_sequence=last_event_sequence+1 WHERE fact_id=?",
                    "UPDATE experience_facts SET plan_digest='x' WHERE fact_id=?",
                    "UPDATE experience_facts SET created_at=0 WHERE fact_id=?",
                    "DELETE FROM experience_facts WHERE fact_id=?",
                ):
                    with self.assertRaises(sqlite3.IntegrityError):
                        raw.execute(stmt, (target_fid,))
        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)

        # Complete run -> run Experience immutable core protected by trigger while analysis mutable.
        self.store.run_experience_analysis(self.pid, analyzer=None)  # none yet ok

    def test_llm_offline_keeps_facts_across_restart_then_online_analysis(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("t")], "dependencies": {"t": []}}
        row, _, _ = self._seed(g, "llm-offline")
        rid = row["id"]
        self._run(rid, g)
        facts_before = self.store.experience_facts(self.pid, run_id=rid)
        exps_before = self.store.run_experiences(self.pid, run_id=rid)
        self.assertEqual(len(facts_before), 1)
        self.assertEqual(len(exps_before), 1)

        # No analyzer configured -> explicit LLM_OFFLINE, facts untouched.
        r1 = self.store.run_experience_analysis(self.pid, analyzer=None)
        self.assertEqual(r1["offline"], 1)
        e1 = self.store.run_experiences(self.pid, run_id=rid)[0]
        self.assertEqual(e1["analysis_status"], "LLM_OFFLINE")
        self.assertIsNone(e1["analysis"])
        self.assertEqual(e1["experience_digest"], exps_before[0]["experience_digest"])

        # ConnectionError from analyzer -> still LLM_OFFLINE; ValueError -> FAILED with core intact.
        def offline_analyzer(_):
            raise ConnectionError("local LLM server offline")
        r2 = self.store.run_experience_analysis(self.pid, analyzer=offline_analyzer)
        self.assertEqual(r2["offline"], 1)

        # Restart process/store -> facts and offline state persist.
        store2 = StateStore(self.path, clock=lambda: self.clock[0] + 100)
        self.assertEqual(store2.experience_facts(self.pid, run_id=rid), facts_before)
        e_re = store2.run_experiences(self.pid, run_id=rid)[0]
        self.assertEqual(e_re["experience_digest"], exps_before[0]["experience_digest"])
        self.assertEqual(e_re["analysis_status"], "LLM_OFFLINE")

        # Non-dict LLM garbage rejected without touching facts.
        r3 = store2.run_experience_analysis(self.pid, analyzer=lambda _: "free text not schema")
        self.assertEqual(r3["failed"], 1)
        e_fail = store2.run_experiences(self.pid, run_id=rid)[0]
        self.assertEqual(e_fail["analysis_status"], "FAILED")
        self.assertIsNotNone(e_fail["analysis_error"])
        self.assertEqual(e_fail["experience_digest"], exps_before[0]["experience_digest"])

        # LLM back online -> advisory analysis attached, factual core byte-identical.
        r4 = store2.run_experience_analysis(self.pid, analyzer=lambda d: {
            "summary": "deterministic observation", "cited_fact_ids": d["fact_ids"], "rejected": False})
        self.assertEqual(r4["completed"], 1)
        e_ok = store2.run_experiences(self.pid, run_id=rid)[0]
        self.assertEqual(e_ok["analysis_status"], "COMPLETED")
        self.assertEqual(e_ok["analysis"]["cited_fact_ids"], exps_before[0]["fact_ids"])
        self.assertEqual(e_ok["experience_digest"], exps_before[0]["experience_digest"])
        self.assertEqual(store2.experience_facts(self.pid, run_id=rid), facts_before)
        self.assertTrue(store2.reconcile_experience_events(self.pid, rid)["ok"])

    def test_restart_compensation_from_deferred_pending_outbox(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("d1"), eng_node("d2", deps=["d1"])],
             "dependencies": {"d1": [], "d2": ["d1"]}}
        # Deferred outbox store simulates crash before projector ran (or disabled sync).
        deferred = StateStore(self.path, clock=lambda: self.clock[0], experience_sync=False)
        pid2 = deferred.create_project("deferred-proj", "translation")["id"]
        row, _, _ = seed_raw_dag(deferred, pid2, g, "deferred-key")
        rid = row["id"]
        row_c = deferred.claim(rid, "wd")
        res = run_dag_graph(g, store=deferred, run_id=rid, owner="wd", generation=row_c,
                            run_dir=self.root / "runs" / rid)
        self.assertEqual(res["state"], "COMPLETE")

        self.assertEqual(deferred.experience_facts(pid2, run_id=rid), [])
        self.assertEqual(deferred.run_experiences(pid2, run_id=rid), [])
        pending = deferred.experience_outbox_items(run_id=rid, state="PENDING")
        self.assertEqual(len(pending), 5)  # 4 attempt events + 1 run terminal
        self.assertTrue(all(p["project_id"] == pid2 for p in pending))

        # Reopen default store -> startup compensation automatically projects PENDING facts.
        reopened = StateStore(self.path, clock=lambda: self.clock[0] + 500)
        facts = reopened.experience_facts(pid2, run_id=rid)
        exps = reopened.run_experiences(pid2, run_id=rid)
        self.assertEqual(len(facts), 2)
        self.assertEqual(len(exps), 1)
        self.assertEqual(exps[0]["recorded_at"], 1000.0,
                         "recorded_at comes from persisted terminal event clock, not reopen clock")
        self.assertEqual(reopened.experience_outbox_items(run_id=rid, state="PENDING"), [])
        self.assertTrue(reopened.reconcile_experience_events(pid2, rid)["ok"])
        # Running compensation again changes nothing.
        snap_f = reopened.experience_facts(pid2, run_id=rid)
        reopened.compensate_experience_ledger()
        self.assertEqual(reopened.experience_facts(pid2, run_id=rid), snap_f)

    def test_backfill_unenqueued_legacy_events_and_poison_subject_isolation_and_rollback(self):
        # Insert 06A-compatible rows via a raw connection (no _event, no post-commit drain).
        with closing(sqlite3.connect(self.path)) as raw:
            pid = self.pid
            raw.execute("INSERT INTO plans(id,project_id,spec_json,executable) VALUES(?,?,?,?)",
                        ("legacy-spec", pid, canonical({
                            "project_id": pid, "namespace": "engineering_fixture",
                            "recipe_digest": _hex("r"), "input_identities_json": "{}",
                            "adapter_versions_json": "{}", "parameters_json": "{}",
                        }).decode(), 1))
            raw.execute("INSERT INTO runs(id,plan_id,request_key,state) VALUES('legacy-run','legacy-spec','lk','FAILED')")
            graph = {"schema": DAG_SCHEMA, "nodes": [{"id": "ht", "parameters": {"lr": 0.01}}],
                     "dependencies": {"ht": []}}
            raw.execute(
                "INSERT INTO dag_runs(run_id,project_id,plan_digest,plan_id,preflight_digest,confirmation_id,"
                "public_request_key,request_digest,graph_digest,graph_json,created_at,updated_at) "
                "VALUES('legacy-run',?,?,?,'','','pk','rd',?,?,100,100)",
                (pid, _hex("pd"), "plan-rev-old", _hex("gd"), canonical(graph).decode()))
            raw.execute("INSERT INTO dag_tasks(run_id,task_id,position,kind,status,attempt,updated_at) "
                        "VALUES('legacy-run','ht',0,'capability','FAILED',1,100)")
            raw.execute(
                "INSERT INTO task_attempts(attempt_id,run_id,task_id,attempt,status,worker_owner,"
                "worker_generation,input_digest,started_at) VALUES('la1','legacy-run','ht',1,'FAILED','w',1,'id1',90)")
            raw.execute("INSERT INTO events(run_id,kind,detail_json) VALUES('legacy-run','TASK_FAILED',?)",
                        (canonical({"attempt": 1, "task_id": "ht"}).decode(),))
            raw.execute("INSERT INTO events(run_id,kind,detail_json) VALUES('legacy-run','FAILED',?)",
                        (canonical({"detail": "old failure"}).decode(),))
            raw.commit()

        # Reopen store -> backfills outbox from events and compensates with UNKNOWN preserved.
        s2 = StateStore(self.path, clock=lambda: 5000.0)
        facts = s2.experience_facts(self.pid, run_id="legacy-run")
        exps = s2.run_experiences(self.pid, run_id="legacy-run")
        self.assertEqual(len(facts), 1)
        self.assertEqual(len(exps), 1)
        f = facts[0]
        self.assertEqual((f["attempt_id"], f["status"]), ("la1", "FAILED"))
        self.assertEqual(f["versions"]["receipt_integrity"], "ABSENT")
        self.assertEqual(f["metrics"]["values"], {})
        self.assertIsNone(f["environment"]["snapshot"])
        self.assertIsNone(f["resources"]["finished_at"])
        self.assertIsNone(f["resources"]["duration_seconds"])
        self.assertIn("failure.detail", f["unknown_fields"])
        self.assertIn("failure.code", f["unknown_fields"])
        self.assertIn("environment.snapshot", f["unknown_fields"])
        self.assertIn("resources.duration_seconds", f["unknown_fields"])
        self.assertTrue(s2.reconcile_experience_events(self.pid, "legacy-run")["ok"])

        # Strict rollback on injected failure for a fresh deferred run.
        deferred = StateStore(self.path, clock=lambda: 6000.0, experience_sync=False)
        row, _, _ = self._seed(g := {"schema": DAG_SCHEMA, "nodes": [eng_node("x")], "dependencies": {"x": []}}, "rb-key")
        rid = row["id"]
        gen = deferred.claim(rid, "wrb")
        run_dag_graph(g, store=deferred, run_id=rid, owner="wrb", generation=gen,
                      run_dir=self.root / "runs" / rid)
        with closing(sqlite3.connect(self.path)) as raw:
            raw.execute("CREATE TRIGGER reject_exp_facts BEFORE INSERT ON experience_facts "
                        "BEGIN SELECT RAISE(ABORT,'injected fact failure'); END")
            raw.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            deferred.process_experience_outbox(run_id=rid, strict=True)
        # Whole tx rolled back: no Facts and no partial Experience; outbox rows remain PENDING.
        self.assertEqual(deferred.experience_facts(self.pid, run_id=rid), [])
        self.assertEqual(deferred.run_experiences(self.pid, run_id=rid), [])
        self.assertEqual(deferred.experience_outbox_items(run_id=rid, state="PENDING"), deferred.experience_outbox_items(run_id=rid))

        # Non-strict with per-task poison trigger isolates bad task while healthy task Fact commits.
        g2 = {"schema": DAG_SCHEMA, "nodes": [eng_node("good_t"), eng_node("bad_t")],
              "dependencies": {"good_t": [], "bad_t": []}}
        row2, _, _ = self._seed(g2, "rb-two", pid=self.other_pid)
        rid2 = row2["id"]
        gen2 = deferred.claim(rid2, "wrb2")
        run_dag_graph(g2, store=deferred, run_id=rid2, owner="wrb2", generation=gen2,
                      run_dir=self.root / "runs" / rid2)
        with closing(sqlite3.connect(self.path)) as raw:
            raw.execute("DROP TRIGGER reject_exp_facts")
            raw.execute("CREATE TRIGGER reject_two_bad BEFORE INSERT ON experience_facts "
                        "WHEN NEW.task_id='bad_t' BEGIN SELECT RAISE(ABORT,'poison task'); END")
            raw.commit()
        res = deferred.process_experience_outbox(run_id=rid2, strict=False)
        self.assertGreater(res["failed_outbox"], 0)
        good_facts = deferred.experience_facts(self.other_pid, run_id=rid2, task_id="good_t")
        self.assertEqual(len(good_facts), 1, "healthy task Fact committed despite poison sibling")
        self.assertEqual(deferred.experience_facts(self.other_pid, run_id=rid2, task_id="bad_t"), [])
        bad_ob = [o for o in deferred.experience_outbox_items(run_id=rid2, state="PENDING")]
        self.assertTrue(all(o["last_error"] for o in bad_ob if o["task_id"] == "bad_t"))
        self.assertTrue(all(o["attempts"] >= 1 for o in bad_ob if o["task_id"] == "bad_t"))

        # Remove poison trigger -> compensation finishes and audit becomes fully green.
        with closing(sqlite3.connect(self.path)) as raw:
            raw.execute("DROP TRIGGER reject_two_bad")
            raw.commit()
        deferred.process_experience_outbox(run_id=rid2)
        self.assertTrue(deferred.reconcile_experience_events(self.other_pid, rid2)["ok"])

    def test_external_return_attempt_without_start_event_and_immutable_ledger_delete_blocked(self):
        g = {"schema": DAG_SCHEMA, "nodes": [external_node("ext", [])], "dependencies": {"ext": []}}
        row, _, _ = self._seed(g, "ext-return")
        rid = row["id"]
        run_dir = self.root / "runs" / rid
        gen = self.store.claim(rid, "w1")
        run_dag_graph(g, store=self.store, run_id=rid, owner="w1", generation=gen, run_dir=run_dir)
        hid = self.store.dag_handoffs(rid)[0]["handoff_id"]
        mdg = digest({"m": "ext"})
        outputs = {"rows": 12, "metrics": {"chrF": 41.2}}
        pv_id = _handoff_preview_digest(hid, mdg, "1", digest(outputs))
        self.store.preview_dag_handoff(
            hid, manifest_digest=mdg, mapping_revision=1, preview_digest=pv_id,
            preview_payload={"manifest_digest": mdg, "payload_digest": digest(outputs),
                             "payload": outputs, "mapping_revision": 1})
        rrow = self.store.run(rid)
        dr = self.store.dag_run(rid)
        ext_rc = build_external_task_receipt(
            run_id=rid, plan_id=rrow["plan_id"], plan_digest=dr["plan_digest"],
            graph_digest=dr["graph_digest"], task_id="ext", input_digest=digest({"i": "e"}),
            upstream_receipt_digests=[], outputs=outputs, source="external_return",
            handoff_id=hid, manifest_digest=mdg)
        out = self.store.commit_external_task_result(
            rid, "ext", ext_rc, source="external_return",
            verify_artifact=lambda r: verify_dag_task_receipt(run_dir, rid, rrow["plan_id"], "ext", r),
            handoff_id=hid, preview_digest=pv_id, manifest_digest=mdg, mapping_revision="1",
            run_dir=run_dir)
        self.assertTrue(out["committed"])
        self.assertEqual(out["run_state"], "COMPLETE")

        facts = self.store.experience_facts(self.pid, run_id=rid)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual((f["subject_kind"], f["status"], f["attempt"]), ("ATTEMPT", "SUCCEEDED", 1))
        self.assertIsNotNone(f["attempt_id"])
        self.assertEqual(f["environment"]["resource_kind"], "external")
        self.assertIsNone(f["environment"]["device_uuid"])
        self.assertNotIn("environment.device_uuid", f["unknown_fields"])
        self.assertEqual(f["metrics"]["values"], {"chrF": 41.2})
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rid)["ok"])

        # Run Experience factual core immutable under SQL UPDATE/DELETE; analysis columns mutable.
        eid = self.store.latest_run_experience(self.pid, rid)["experience_id"]
        with closing(sqlite3.connect(self.path)) as raw:
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("UPDATE experience_ledger SET outcome='FAILED' WHERE experience_id=?", (eid,))
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("DELETE FROM experience_ledger WHERE experience_id=?", (eid,))
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("DELETE FROM experience_outbox WHERE run_id=?", (rid,))
            # Analysis-only column update succeeds.
            raw.execute("UPDATE experience_ledger SET analysis_status='LLM_OFFLINE' WHERE experience_id=?",
                        (eid,))
            raw.commit()
        self.assertEqual(self.store.run_experience(self.pid, eid)["analysis_status"], "LLM_OFFLINE")
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rid)["ok"])

    def test_project_isolation_on_all_reads_scoped_processing_and_sql_guards(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("shared_task")], "dependencies": {"shared_task": []}}
        r1, _, _ = self._seed(g, "iso-key-a", pid=self.pid)
        r2, _, _ = self._seed(g, "iso-key-b", pid=self.other_pid)
        self._run(r1["id"], g, owner="wa")
        self._run(r2["id"], g, owner="wb")

        fa = self.store.experience_facts(self.pid, run_id=r1["id"])
        fb = self.store.experience_facts(self.other_pid, run_id=r2["id"])
        self.assertEqual(len(fa), 1)
        self.assertEqual(len(fb), 1)
        self.assertNotEqual(fa[0]["fact_id"], fb[0]["fact_id"])
        self.assertTrue(all(f["project_id"] == self.pid for f in self.store.experience_facts(self.pid)))
        self.assertTrue(all(f["project_id"] == self.other_pid for f in self.store.experience_facts(self.other_pid)))

        ea = self.store.run_experiences(self.pid, run_id=r1["id"])[0]
        eb = self.store.run_experiences(self.other_pid, run_id=r2["id"])[0]
        self.assertEqual(self.store.run_experiences(self.pid, run_id=r1["id"])[0]["project_id"], self.pid)
        self.assertEqual(len(self.store.run_experiences(self.pid)), 1)
        self.assertEqual(len(self.store.run_experiences(self.other_pid)), 1)

        cross_calls = [
            lambda: self.store.experience_facts(self.other_pid, run_id=r1["id"]),
            lambda: self.store.run_experiences(self.other_pid, run_id=r1["id"]),
            lambda: self.store.experience_fact(self.other_pid, fa[0]["fact_id"]),
            lambda: self.store.run_experience(self.other_pid, ea["experience_id"]),
            lambda: self.store.latest_run_experience(self.other_pid, r1["id"]),
            lambda: self.store.reconcile_experience_events(self.other_pid, r1["id"]),
            lambda: self.store.experience_facts("missing-project"),
            lambda: self.store.experience_facts(self.pid, run_id="missing-run"),
        ]
        for fn in cross_calls:
            with self.assertRaises(KeyError):
                fn()

        # Outbox listing is project-isolated when filtered.
        ob_a = self.store.experience_outbox_items(project_id=self.pid)
        self.assertTrue(ob_a and all(o["project_id"] == self.pid for o in ob_a))

        # Scoped compensation does not touch other project's deferred outbox.
        deferred = StateStore(self.path, clock=lambda: 7000.0, experience_sync=False)
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("shared_task")], "dependencies": {"shared_task": []}}
        r5, _, _ = self._seed(g, "iso-defer-a2", pid=self.pid)
        r6, _, _ = self._seed(g, "iso-defer-b2", pid=self.other_pid)
        for rr, ow in ((r5["id"], "w5"), (r6["id"], "w6")):
            gen = deferred.claim(rr, ow)
            run_dag_graph(g, store=deferred, run_id=rr, owner=ow, generation=gen,
                          run_dir=self.root / "runs" / rr)
        self.assertEqual(len(deferred.experience_outbox_items(run_id=r5["id"], state="PENDING")), 3)
        self.assertEqual(len(deferred.experience_outbox_items(run_id=r6["id"], state="PENDING")), 3)
        deferred.compensate_experience_ledger(project_id=self.pid)
        self.assertEqual(len(deferred.experience_facts(self.pid, run_id=r5["id"])), 1)
        self.assertEqual(len(deferred.experience_facts(self.other_pid, run_id=r6["id"])), 0)
        self.assertEqual(len(deferred.experience_outbox_items(run_id=r6["id"], state="PENDING")), 3)

        # Raw SQL cross-project inserts rejected by side-table triggers.
        with closing(sqlite3.connect(self.path)) as raw:
            ev_seq = raw.execute("SELECT MAX(sequence) FROM events WHERE run_id=?", (r1["id"],)).fetchone()[0]
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    "INSERT INTO experience_outbox(event_sequence,project_id,run_id,category,subject_key,"
                    "event_kind,state,payload_json,created_at) VALUES(?,?,?,'RUN_TERMINAL','x','COMPLETE','PENDING','{}',1)",
                    (ev_seq, self.other_pid, r1["id"]))
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    "INSERT INTO experience_ledger(experience_id,project_id,run_id,terminal_event_sequence,"
                    "status,outcome,body_json,experience_digest,fact_ids_json,created_at) "
                    "VALUES('00000000000000000000000000000000000000000000000000000000000000ab',?,?,?,'COMPLETE','SUCCEEDED','{}','0','[]',1)",
                    (self.other_pid, r1["id"], ev_seq))

    def test_migration_snapshot_double_upgrade_old_backup_and_atomic_rollback(self):
        # Build pre-09A database: full 06A schema minus the three 09A side tables.
        pre_path = self.root / "pre09a.sqlite3"
        st = StateStore(pre_path, clock=lambda: 100.0)
        pid = st.create_project("legacy-p", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("old_t")], "dependencies": {"old_t": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "old-run-key")
        run_in_process(st, row["id"], g, self.root / "old-runs" / row["id"])
        runs_before = st.run(row["id"])
        del st
        with closing(sqlite3.connect(pre_path)) as raw:
            raw.execute("PRAGMA foreign_keys=OFF")
            for tbl in ("experience_ledger", "experience_facts", "experience_outbox"):
                raw.execute(f"DROP TABLE {tbl}")
            raw.commit()
            n_runs_before = raw.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            n_ev_before = raw.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            n_att_before = raw.execute("SELECT COUNT(*) FROM task_attempts").fetchone()[0]

        upgraded = StateStore(pre_path, clock=lambda: 200.0)
        backup = pre_path.with_name(pre_path.name + ".pre-r6-experience")
        self.assertTrue(backup.is_file(), "pre-upgrade snapshot created before adding side tables")
        sha1 = hashlib.sha256(backup.read_bytes()).hexdigest()
        with closing(sqlite3.connect(backup)) as bdb:
            b_tables = {r[0] for r in bdb.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertFalse(any(t.startswith("experience_") for t in b_tables))
            self.assertEqual(bdb.execute("SELECT COUNT(*) FROM runs").fetchone()[0], n_runs_before)
            # Old program read path on backup works unchanged.
            self.assertEqual(bdb.execute("SELECT id,state FROM runs WHERE id=?", (row["id"],)).fetchone(),
                             (row["id"], "COMPLETE"))

        # Migrated DB preserved old 06A rows byte-for-byte and backfilled ledger for old run.
        self.assertEqual(upgraded.run(row["id"])["events"], runs_before["events"])
        with closing(sqlite3.connect(pre_path)) as mdb:
            self.assertEqual(mdb.execute("SELECT COUNT(*) FROM runs").fetchone()[0], n_runs_before)
            self.assertEqual(mdb.execute("SELECT COUNT(*) FROM events").fetchone()[0], n_ev_before)
            self.assertEqual(mdb.execute("SELECT COUNT(*) FROM task_attempts").fetchone()[0], n_att_before)
        # Historical run finished COMPLETE: backfilled without inventing missing metrics/env.
        old_facts = upgraded.experience_facts(pid, run_id=row["id"])
        self.assertTrue(old_facts)
        self.assertTrue(all(f["project_id"] == pid for f in old_facts))
        self.assertTrue(upgraded.reconcile_experience_events(pid, row["id"])["ok"])

        # Double upgrade: snapshot bytes unchanged, side table row counts stable.
        upgraded2 = StateStore(pre_path, clock=lambda: 300.0)
        self.assertEqual(upgraded2.experience_facts(pid, run_id=row["id"]), old_facts)
        self.assertEqual(hashlib.sha256(backup.read_bytes()).hexdigest(), sha1)

        # Interruption mid-upgrade: create conflicting VIEW so SCHEMA script fails inside tx.
        broken = self.root / "broken-upgrade.sqlite3"
        with closing(sqlite3.connect(broken)) as db:
            db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL)")
            db.execute("INSERT INTO projects VALUES ('p','P','d')")
            db.execute("CREATE VIEW experience_facts AS SELECT 'x' AS fact_id")
            db.commit()
        with self.assertRaises(sqlite3.OperationalError):
            StateStore(broken)
        with closing(sqlite3.connect(broken)) as db:
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='experience_facts'").fetchone()[0], 0)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='experience_ledger'").fetchone()[0], 0)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='experience_outbox'").fetchone()[0], 0)
        self.assertTrue(broken.with_name(broken.name + ".pre-r6-experience").is_file())

    def test_outbox_pending_row_same_transaction_and_atomic_rollback(self):
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("t")], "dependencies": {"t": []}}
        row, _, _ = self._seed(g, "atomic-outbox")
        rid = row["id"]
        with closing(sqlite3.connect(self.path)) as raw:
            n_ev = raw.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (rid,)).fetchone()[0]
            n_ob = raw.execute("SELECT COUNT(*) FROM experience_outbox WHERE run_id=?", (rid,)).fetchone()[0]

        # Simulate power loss after writing run state + 06A event + outbox inside one tx.
        with self.assertRaises(RuntimeError):
            with self.store._tx() as db:
                db.execute("UPDATE runs SET state='FAILED' WHERE id=?", (rid,))
                self.store._event(db, rid, "FAILED", {"detail": "crash before commit"})
                pend = db.execute(
                    "SELECT state FROM experience_outbox WHERE run_id=? ORDER BY event_sequence DESC LIMIT 1",
                    (rid,)).fetchone()
                self.assertEqual(pend["state"], "PENDING", "outbox row written PENDING inside same tx")
                raise RuntimeError("injected power loss")

        self.assertEqual(self.store.run(rid)["state"], "QUEUED")
        with closing(sqlite3.connect(self.path)) as raw:
            self.assertEqual(raw.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (rid,)).fetchone()[0], n_ev)
            self.assertEqual(raw.execute("SELECT COUNT(*) FROM experience_outbox WHERE run_id=?", (rid,)).fetchone()[0], n_ob)

    def test_post_terminal_receipt_invalidation_preserves_historical_experience(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [eng_node("a"), eng_node("bad", params={"fail_with": "x"})],
            "dependencies": {"a": [], "bad": []},
        }
        row, _, _ = self._seed(g, "post-term-inv")
        rid = row["id"]
        self.assertEqual(self._run(rid, g)["state"], "FAILED")
        e1 = self.store.latest_run_experience(self.pid, rid)
        fa1 = next(f for f in self.store.experience_facts(self.pid, run_id=rid, task_id="a"))
        self.assertEqual(fa1["status"], "SUCCEEDED")

        # Later resume discovers committed artifact of `a` is invalid AFTER run FAILED.
        self.store.resume_dag_run(rid)
        gen = self.store.claim(rid, "wi")
        self.store.mark_dag_receipt_invalid(rid, "wi", gen, "a", "corrupt artifact on resume")

        e1_after = self.store.run_experience(self.pid, e1["experience_id"])
        self.assertEqual(e1_after["experience_digest"], e1["experience_digest"])
        self.assertEqual(e1_after["fact_digests"], e1["fact_digests"])
        fa_now = self.store.experience_facts(self.pid, run_id=rid, task_id="a")[0]
        self.assertEqual((fa_now["status"], fa_now["invalidated"]), ("FAILED", True))
        self.assertNotEqual(fa_now["fact_id"], fa1["fact_id"])
        # Old Fact version remains directly resolvable by its exact fact_id with its exact digest.
        self.assertEqual(self.store.experience_fact(self.pid, fa1["fact_id"])["fact_digest"], fa1["fact_digest"])

        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        link = next(x for x in audit["experience_links"] if x["experience_id"] == e1["experience_id"])
        self.assertEqual(link["fact_digest_mismatch_ids"], [])
        self.assertEqual(link["missing_fact_ids"], [])
        self.assertTrue(link["ok"])


class ExperiencePublicApiReviewRegressionTests(unittest.TestCase):
    """Public-API regression tests for independent review P0x2/P1x4/P2x3 reproductions.

    Uses only public StateStore methods, public engine run_dag_graph and exported pure
    contract functions (raw sqlite only to simulate pre-09A databases or fault-inject
    corrupted links / trigger-protected deletions to prove the audit is strict).
    """

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = [1000.0]
        self.store = StateStore(self.root / "ws.sqlite3", clock=lambda: self.clock[0])
        self.pid = self.store.create_project("review-p", "translation")["id"]

    def _run(self, rid, g, owner="w", handlers=None, run_dir=None):
        from xmodel_ext.workflow.engine import run_dag_graph
        gen = self.store.claim(rid, owner, ttl=60)
        return run_dag_graph(g, store=self.store, run_id=rid, owner=owner, generation=gen,
                             run_dir=run_dir or (self.root / "runs" / rid), handlers=handlers)

    def test_review_A_cross_epoch_blocked_retry_two_facts_and_matching_experiences(self):
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("bad"), eng_node("dep", deps=["bad"])],
             "dependencies": {"bad": [], "dep": ["bad"]}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "ra1")
        rid = row["id"]
        calls = [0]

        def fail_h(ctx):
            calls[0] += 1
            raise RuntimeError("boom-%d" % calls[0])

        h = {"engineering.cpu_scripted": fail_h}
        self.assertEqual(self._run(rid, g, "w1", h)["state"], "FAILED")
        self.store.retry_dag_run(rid, task_id="bad")
        self.assertEqual(self._run(rid, g, "w2", h)["state"], "FAILED")

        facts = self.store.experience_facts(self.pid, run_id=rid)
        dep_facts = [f for f in facts if f["task_id"] == "dep"]
        self.assertEqual(len(dep_facts), 2)
        self.assertEqual([f["source_event_sequences"] for f in dep_facts], [[7], [16]])
        self.assertNotEqual(dep_facts[0]["fact_id"], dep_facts[1]["fact_id"])
        self.assertEqual(dep_facts[0]["version_index"], 1)
        self.assertEqual(dep_facts[1]["version_index"], 1)

        exps = sorted(self.store.run_experiences(self.pid, run_id=rid),
                      key=lambda e: e["terminal_event_sequence"])
        self.assertEqual(len(exps), 2)
        def task_fids(ex, tid):
            return set(next(t for t in ex["tasks"] if t["task_id"] == tid)["fact_ids"])
        dep_ids = {dep_facts[0]["fact_id"], dep_facts[1]["fact_id"]}
        e1_dep = task_fids(exps[0], "dep") & dep_ids
        e2_dep = task_fids(exps[1], "dep") & dep_ids
        # Uniform run-history coverage as-of terminal: E1 excludes later epoch's Fact;
        # E2 (at T2) includes both historical task observations up to T2.
        self.assertEqual(e1_dep, {dep_facts[0]["fact_id"]})
        self.assertEqual(e2_dep, {dep_facts[0]["fact_id"], dep_facts[1]["fact_id"]})
        self.assertIn(dep_facts[1]["fact_id"], e2_dep)
        self.assertNotIn(dep_facts[1]["fact_id"], exps[0]["fact_ids"])

        stored_by_id = {f["fact_id"]: f for f in facts}
        for e in exps:
            for fid in e["fact_ids"]:
                self.assertIn(fid, stored_by_id)
                self.assertEqual(stored_by_id[fid]["fact_digest"], e["fact_digests"][fid])
        audit = self.store.reconcile_experience_events(self.pid, rid)
        self.assertTrue(audit["ok"], audit)
        self.assertTrue(all(x["ok"] for x in audit["fact_links"]))
        # Repeated drains / compensation never add duplicate Fact versions.
        self.store.process_experience_outbox(run_id=rid)
        self.store.compensate_experience_ledger(project_id=self.pid)
        self.assertEqual(len(self.store.experience_facts(self.pid, run_id=rid, include_history=True)),
                         len(self.store.experience_facts(self.pid, run_id=rid)))

    def test_review_B_gate_failure_and_unstarted_cancel_across_epochs(self):
        # B1: gate failure -> resume_dag_run from FAILED -> gate failure again.
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("c")], "dependencies": {"c": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "rb1")
        rid = row["id"]
        for owner in ("wg1", "wg2"):
            gen = self.store.claim(rid, owner)
            self.store.fail_dag_gate_error(rid, owner, gen, "c", "ValueError", "bad cond " + owner)
            self.store.mark_remaining_tasks_blocked_for_failed_exit(rid)
            self.store.finish_dag_run(rid, owner, gen, "FAILED", "gate failed")
            if owner == "wg1":
                self.store.resume_dag_run(rid)
        tfacts = [f for f in self.store.experience_facts(self.pid, run_id=rid)
                  if f["subject_kind"] == "TASK" and f["status"] == "FAILED"]
        self.assertEqual(len(tfacts), 2)
        self.assertEqual({f["reason"] for f in tfacts}, {"bad cond wg1", "bad cond wg2"})
        self.assertTrue(all(len(f["source_event_sequences"]) == 1 for f in tfacts))
        exps = sorted(self.store.run_experiences(self.pid, run_id=rid), key=lambda e: e["terminal_event_sequence"])
        self.assertEqual(len(exps), 2)
        e1_obs = next(t for t in exps[0]["tasks"] if t["task_id"] == "c")["observations"]
        e2_obs = next(t for t in exps[1]["tasks"] if t["task_id"] == "c")["observations"]
        self.assertEqual({o["reason"] for o in e1_obs}, {"bad cond wg1"})
        self.assertEqual({o["reason"] for o in e2_obs}, {"bad cond wg1", "bad cond wg2"})
        wg2_fid = next(f["fact_id"] for f in tfacts if f["reason"] == "bad cond wg2")
        self.assertIn(wg2_fid, exps[1]["fact_ids"])
        self.assertNotIn(wg2_fid, exps[0]["fact_ids"])
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rid)["ok"])

        # B2: unstarted-task CANCELLED across cancel -> retry -> cancel epochs.
        gc = {"schema": DAG_SCHEMA, "nodes": [eng_node("u")], "dependencies": {"u": []}}
        rowc, _, _ = seed_raw_dag(self.store, self.pid, gc, "rb2")
        rc = rowc["id"]
        self.store.cancel_dag_run(rc)
        self.store.retry_dag_run(rc)
        self.store.cancel_dag_run(rc)
        cfacts = [f for f in self.store.experience_facts(self.pid, run_id=rc) if f["status"] == "CANCELLED"]
        self.assertEqual(len(cfacts), 2)
        self.assertTrue(all(f["subject_kind"] == "TASK" and f["attempt_id"] is None for f in cfacts))
        self.assertEqual(len(self.store.run_experiences(self.pid, run_id=rc)), 2)
        self.assertTrue(self.store.reconcile_experience_events(self.pid, rc)["ok"])


    def test_review_C_abort_without_task_status_and_heal_attempt_binding(self):
        from xmodel_ext.workflow.engine import dag_task_job_id
        for attempt_status in ("FAILED", "CANCELLED", "INTERRUPTED"):
            st = StateStore(self.root / ("abort-" + attempt_status + ".sqlite3"),
                            clock=lambda: self.clock[0])
            pid = st.create_project("pc-" + attempt_status, "translation")["id"]
            g = {"schema": DAG_SCHEMA, "nodes": [eng_node("t")], "dependencies": {"t": []}}
            row, _, _ = seed_raw_dag(st, pid, g, "c-" + attempt_status)
            rid = row["id"]
            gen = st.claim(rid, "w", ttl=60)
            lm = st.leases
            jid = dag_task_job_id(rid, "t")
            lm.enqueue(jid, pid, kind="cpu", run_id=rid)
            grant = lm.acquire(jid, owner="w", ttl_seconds=60)
            att = st.begin_dag_attempt(
                rid, "w", gen, "t", job_id=jid, lease_generation=grant.generation,
                lease_id=grant.lease_id, lease_owner="w", input_digest="id1",
                expires_at=grant.expires_at)
            aid = att["attempt_id"]
            ev_before = len(st.run(rid)["events"])
            st.abort_dag_attempt(rid, "w", gen, aid, attempt_status=attempt_status,
                                         detail="attempt aborted without task_status")
            # 06A frozen event rule: no extra empty TASK_* events appended when task_status=None.
            self.assertEqual(len(st.run(rid)["events"]), ev_before)
            st.reconcile_dag_attempts(rid)

            t_att = st.dag_attempts(rid, task_id="t")[0]
            self.assertEqual(t_att["status"], attempt_status)
            facts = st.experience_facts(pid, run_id=rid, task_id="t")
            self.assertEqual(len(facts), 1, "exactly one attempt Fact, no stray task INTERRUPTED Fact")
            f = facts[0]
            self.assertEqual(f["subject_kind"], "ATTEMPT")
            self.assertEqual(f["attempt_id"], aid)
            self.assertEqual(f["status"], attempt_status)
            self.assertIs(f["settled"], True)
            self.assertFalse(any(x["subject_kind"] == "TASK" and x["status"] == "INTERRUPTED" for x in facts))
            audit = st.reconcile_experience_events(pid, rid)
            self.assertTrue(audit["ok"], audit)
            self.assertTrue(all(x["ok"] for x in audit["attempt_links"]))
            for al in audit["attempt_links"]:
                self.assertEqual(al["attempt_status"], al["fact_status"])
                self.assertIs(al["fact_settled"], True)
            self.assertEqual(audit["summary"]["unlinked_attempt_event_count"], 0)

    def test_review_C2_audit_strict_on_missing_outbox_missing_experience_and_wrong_link(self):
        pid = self.pid
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("m")], "dependencies": {"m": []}}
        row, _, _ = seed_raw_dag(self.store, pid, g, "c2")
        rid = row["id"]
        fail = lambda ctx: (_ for _ in ()).throw(RuntimeError("e"))
        self._run(rid, g, "w1", {"engineering.cpu_scripted": fail})
        self.store.retry_dag_run(rid, task_id="m")
        self._run(rid, g, "w2", {"engineering.cpu_scripted": lambda ctx: (_ for _ in ()).throw(RuntimeError("e2"))})

        last_failed_seq = max(e["sequence"] for e in self.store.run(rid)["events"] if e["kind"] == "FAILED")
        with closing(sqlite3.connect(self.store.path)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_no_delete")
            raw.execute("DELETE FROM experience_outbox WHERE event_sequence=?", (last_failed_seq,))
            raw.execute("CREATE TRIGGER experience_outbox_no_delete BEFORE DELETE ON experience_outbox "
                        "BEGIN SELECT RAISE(ABORT,'experience outbox rows are retained'); END")
            raw.commit()
        before = self.store.reconcile_experience_events(pid, rid)
        self.assertFalse(before["ok"], before)
        self.assertIs(before["summary"]["current_terminal_linked"], False)
        links = [(e["sequence"], e["ok"]) for e in before["event_links"] if e["category"] == "RUN_TERMINAL"]
        self.assertIn((last_failed_seq, False), links)
        self.assertTrue(any(s != last_failed_seq and ok for s, ok in links), "older epoch linked yet current not")
        self.assertLess(before["summary"]["run_terminal_linked_count"], before["summary"]["run_terminal_event_count"])

        self.store.compensate_experience_ledger(project_id=pid)
        after = self.store.reconcile_experience_events(pid, rid)
        self.assertTrue(after["ok"], after)
        self.assertTrue(all(ok for _, ok in [(e["sequence"], e["ok"]) for e in after["event_links"]
                                               if e["category"] == "RUN_TERMINAL"]))

        # Case B: delete ONLY current Experience row (outbox row still present) -> audit must FAIL.
        cur_exp = self.store.latest_run_experience(pid, rid)
        with closing(sqlite3.connect(self.store.path)) as raw:
            raw.execute("DROP TRIGGER experience_ledger_no_delete")
            raw.execute("DELETE FROM experience_ledger WHERE experience_id=?", (cur_exp["experience_id"],))
            raw.execute("CREATE TRIGGER experience_ledger_no_delete BEFORE DELETE ON experience_ledger "
                        "BEGIN SELECT RAISE(ABORT,'experience ledger entries are append-only'); END")
            raw.commit()
        a2 = self.store.reconcile_experience_events(pid, rid)
        self.assertFalse(a2["ok"], a2)
        self.assertIs(a2["summary"]["current_terminal_linked"], False)

        # Case C: cross-wire a DONE attempt outbox row's fact_id to another subject's Fact -> audit must FAIL.
        g2 = {"schema": DAG_SCHEMA, "nodes": [eng_node("x"), eng_node("y")], "dependencies": {"x": [], "y": []}}
        row2, _, _ = seed_raw_dag(self.store, pid, g2, "c2-wire")
        rid2 = row2["id"]
        self._run(rid2, g2, "w-wire")
        fids = [f["fact_id"] for f in self.store.experience_facts(pid, run_id=rid2) if f["attempt_id"]]
        self.assertEqual(len(fids), 2)
        start_seq = next(e["sequence"] for e in self.store.run(rid2)["events"] if e["kind"] == "TASK_ATTEMPT_STARTED")
        with closing(sqlite3.connect(self.store.path)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_identity_guard")
            raw.execute("UPDATE experience_outbox SET fact_id=? WHERE event_sequence=?",
                        (fids[1], start_seq))
            raw.execute("""CREATE TRIGGER experience_outbox_identity_guard BEFORE UPDATE ON experience_outbox
BEGIN
 SELECT CASE WHEN NEW.event_sequence IS NOT OLD.event_sequence OR NEW.run_id IS NOT OLD.run_id
  OR NEW.project_id IS NOT OLD.project_id OR NEW.subject_key IS NOT OLD.subject_key
  OR NEW.category IS NOT OLD.category OR NEW.event_kind IS NOT OLD.event_kind
  OR NEW.payload_json IS NOT OLD.payload_json OR NEW.created_at IS NOT OLD.created_at
  OR (OLD.state='DONE' AND (NEW.state IS NOT OLD.state OR NEW.fact_id IS NOT OLD.fact_id
      OR NEW.experience_id IS NOT OLD.experience_id))
 THEN RAISE(ABORT,'experience outbox identity/completed link is immutable') END;
END""")
            raw.commit()
        a3 = self.store.reconcile_experience_events(pid, rid2)
        self.assertFalse(a3["ok"], a3)

        with self.assertRaises(ContractError):
            self.store.experience_outbox_items()

    def test_review_D_pre09a_multiepoch_backfill_and_no_clock_or_cursor_forgery(self):
        base = self.root / "pre09a-multi"
        base.mkdir()
        p = base / "db.sqlite3"
        st = StateStore(p, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("pd", "translation")["id"]
        g2 = {"schema": DAG_SCHEMA, "nodes": [eng_node("m")], "dependencies": {"m": []}}
        row2, _, _ = seed_raw_dag(st, pid, g2, "d2")
        rid2 = row2["id"]
        gen1 = st.claim(rid2, "w2")
        from xmodel_ext.workflow.engine import run_dag_graph
        run_dag_graph(g2, store=st, run_id=rid2, owner="w2", generation=gen1, run_dir=base / "runs" / rid2,
                      handlers={"engineering.cpu_scripted": lambda ctx: (_ for _ in ()).throw(RuntimeError("e1"))})
        st.retry_dag_run(rid2, task_id="m")
        gen2 = st.claim(rid2, "w3")
        run_dag_graph(g2, store=st, run_id=rid2, owner="w3", generation=gen2, run_dir=base / "runs" / rid2,
                      handlers={"engineering.cpu_scripted": lambda ctx: {"ok": True}})
        del st
        with closing(sqlite3.connect(p)) as raw:
            raw.execute("PRAGMA foreign_keys=OFF")
            for tbl in ("experience_ledger", "experience_facts", "experience_outbox"):
                raw.execute("DROP TABLE " + tbl)
            raw.commit()
            term_seqs = [r[0] for r in raw.execute(
                "SELECT sequence FROM events WHERE run_id=? AND kind IN ('COMPLETE','FAILED','CANCELLED') "
                "ORDER BY sequence", (rid2,)).fetchall()]
        self.assertEqual(len(term_seqs), 2)

        up = StateStore(p, clock=lambda: 88888.0)
        exps = up.run_experiences(pid, run_id=rid2)
        self.assertEqual({e["status"] for e in exps}, {"FAILED", "COMPLETE"})
        self.assertEqual({e["terminal_event_sequence"] for e in exps}, set(term_seqs))
        for e in exps:
            self.assertNotEqual(e["recorded_at"], 88888.0)
            self.assertNotEqual((e["recovery"]["cursor"] or {}).get("sealed_at"), 88888.0)
            if e["status"] == "COMPLETE":
                self.assertEqual(e["recorded_at"], 1000.0)
                self.assertIsNotNone(e["recovery"]["cursor"])
                self.assertIsInstance(e["recovery"]["committed_receipts"], dict)
                self.assertTrue(e["recovery"]["committed_receipts"])
                self.assertEqual(e["recovery"]["cursor"], up.dag_run(rid2)["cursor"])
            else:
                self.assertIsNone(e["recorded_at"])
                self.assertIsNone(e["recovery"]["cursor"])
                self.assertIn("recorded_at", e["unknown_fields"])
                self.assertIn("recovery.cursor", e["unknown_fields"])
        audit = up.reconcile_experience_events(pid, rid2)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["run_terminal_event_count"], 2)
        self.assertEqual(audit["summary"]["run_terminal_linked_count"], 2)
        self.assertTrue(all(e["ok"] for e in audit["event_links"] if e["category"] == "RUN_TERMINAL"))
        sample_f = up.experience_facts(pid, run_id=rid2)[0]
        for uf in ("versions.template_revision", "versions.template_digest", "recovery.cursor"):
            self.assertIn(uf, sample_f["unknown_fields"])

        before = ([(e["experience_id"], e["experience_digest"]) for e in exps],
                  [(f["fact_id"], f["fact_digest"]) for f in up.experience_facts(pid, run_id=rid2)])
        up.compensate_experience_ledger(project_id=pid)
        after = ([(e["experience_id"], e["experience_digest"]) for e in up.run_experiences(pid, run_id=rid2)],
                 [(f["fact_id"], f["fact_digest"]) for f in up.experience_facts(pid, run_id=rid2)])
        self.assertEqual(sorted(before[0]), sorted(after[0]))
        self.assertEqual(sorted(before[1]), sorted(after[1]))

    def test_live_terminal_cursor_matches_persisted_dag_cursor_under_varying_clock(self):
        ticks = [0.0]

        def real_clock():
            ticks[0] += 0.137
            return 5000.0 + ticks[0]

        st = StateStore(self.root / "realclock.sqlite3", clock=real_clock)
        pid = st.create_project("rc", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("a")], "dependencies": {"a": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "rc-k")
        rid = row["id"]
        gen = st.claim(rid, "w", ttl=60)
        from xmodel_ext.workflow.engine import run_dag_graph
        run_dag_graph(g, store=st, run_id=rid, owner="w", generation=gen, run_dir=self.root / "rc-runs" / rid)
        exp = st.run_experiences(pid, run_id=rid)[0]
        dr = st.dag_run(rid)
        self.assertEqual(exp["recovery"]["cursor"], dr["cursor"])
        self.assertEqual(exp["recovery"]["cursor_digest"], digest(dr["cursor"]))
        self.assertGreaterEqual(exp["recorded_at"], dr["updated_at"])
        self.assertLess(exp["recorded_at"] - dr["updated_at"], 1.0)

    def test_review_E_environment_ref_snapshot_effective_config_and_improved_true(self):
        pid = self.pid
        rev_dg = digest({"envrev": 1})
        snap_dg = digest({"envsnap": 1})
        with closing(sqlite3.connect(self.store.path)) as db:
            db.execute("INSERT INTO environment_revisions(project_id,id,revision,spec_json,digest,created_at) "
                       "VALUES(?,?,?,?,?,?)", (pid, "env1", 1, "{}", rev_dg, 10.0))
            db.execute("INSERT INTO environment_snapshots(project_id,id,digest,snapshot_json,sampled_at) "
                       "VALUES(?,?,?,?,?)", (pid, "env1", snap_dg, canonical({"gpu": "V100", "cuda": "12.1"}).decode(), 99.0))
            db.commit()
        ref = {"project_id": pid, "kind": "environment", "id": "env1", "revision": 1,
               "digest": rev_dg, "snapshot_digest": snap_dg}
        g = {"schema": DAG_SCHEMA, "environment": ref,
             "nodes": [eng_node("t", params={"learning_rate": 0.03, "emit": {"improved": True, "metrics": {"s": 1.0}}})],
             "dependencies": {"t": []}}
        row, _, _ = seed_raw_dag(self.store, pid, g, "env-improved")
        self._run(row["id"], g, "w")
        f = self.store.experience_facts(pid, run_id=row["id"])[0]
        e = self.store.run_experiences(pid, run_id=row["id"])[0]
        self.assertEqual(f["environment"]["status"], "OBSERVED")
        self.assertEqual(e["environment"]["status"], "OBSERVED")
        self.assertEqual(f["environment"]["snapshot"], {"gpu": "V100", "cuda": "12.1"})
        self.assertEqual(e["environment"]["snapshot"], {"gpu": "V100", "cuda": "12.1"})
        self.assertEqual(f["environment"]["ref"], ref)
        self.assertEqual(e["environment"]["ref"], ref)
        self.assertEqual(f["environment"]["sampled_at"], 99.0)
        self.assertEqual(e["environment"]["sampled_at"], 99.0)
        self.assertNotIn("environment.snapshot", e["unknown_fields"])
        self.assertNotIn("environment.ref", e["unknown_fields"])
        self.assertEqual(f["parameters"]["effective"]["learning_rate"], 0.03)
        # improved=True without outcome label -> explicit non-negative quality signal False, not UNKNOWN.
        self.assertIs(f["metrics"]["negative_result"], False)
        self.assertEqual(f["metrics"]["quality_status"], "POSITIVE")
        self.assertTrue(self.store.reconcile_experience_events(pid, row["id"])["ok"])

        # Pure function fallback picks graph.environment ref and child Fact snapshot without explicit kwargs.
        from xmodel_ext.contracts.experience import experience_from_run_terminal
        pe = experience_from_run_terminal(
            {"sequence": 99, "kind": "COMPLETE", "detail": {}}, facts=[f], project_id=pid, run_id=row["id"],
            graph=g)
        self.assertEqual(pe.data["environment"]["ref"], ref)
        self.assertEqual(pe.data["environment"]["snapshot"], {"gpu": "V100", "cuda": "12.1"})

    def test_review_F_pure_function_attempt_subject_and_lease_isolation(self):
        start_ev = {"sequence": 1, "kind": "TASK_ATTEMPT_STARTED",
                    "detail": {"task_id": "t", "attempt": 1, "attempt_id": "a1"}}
        other_fail = {"sequence": 2, "kind": "TASK_FAILED",
                      "detail": {"task_id": "t", "attempt": 0, "code": "CONDITION_EVALUATION_ERROR",
                                 "reason": "gate failed"}}
        other_cancel = {"sequence": 3, "kind": "TASK_CANCELLED",
                        "detail": {"task_id": "t", "attempt": 0, "reason": "other task cancel"}}
        att_running = {"attempt_id": "a1", "run_id": "r1", "task_id": "t", "attempt": 1,
                       "status": "RUNNING", "started_at": 10.0, "lease_id": "L1"}
        f = fact_from_attempt_event(start_ev, project_id="p1", run_id="r1",
                                    events=[start_ev, other_fail, other_cancel], task_attempt=att_running)
        self.assertEqual(f.status, "RUNNING")
        self.assertIs(f.settled, False)
        self.assertEqual(f.data["source_event_sequences"], [1])
        self.assertEqual(f.to_dict()["source_event_sequences"], [1])
        self.assertIsNone(f.data["failure"])
        # Pure Fact round-trip still works with source sequences outside digest.
        self.assertEqual(Fact(f.to_dict()).fact_digest, f.fact_digest)

        f2 = fact_from_attempt_event(start_ev, project_id="p1", run_id="r1", task_attempt=att_running,
                                     lease={"project_id": "p2", "lease_id": "L1", "device_uuid": "GPU-FOREIGN",
                                            "generation": 1})
        self.assertIsNone(f2.environment["device_uuid"])
        self.assertIn("environment.lease", f2.unknown_fields)
        f3 = fact_from_attempt_event(start_ev, project_id="p1", run_id="r1", task_attempt=att_running,
                                     lease={"project_id": "p1", "lease_id": "OTHER-L", "device_uuid": "GPU-WRONG"})
        self.assertIsNone(f3.environment["device_uuid"])
        self.assertIn("environment.lease", f3.unknown_fields)

    def test_review_P2_1_production_05c_06a_dispatch_and_saved_plan_revision_config(self):
        import importlib.util, sys
        from xmodel_ext.contracts.template_graph import TemplateRevision
        from xmodel_ext.workflow.service import ApplicationService

        root = self.root / "prod-svc"
        svc = ApplicationService(str(root / "app"), approved_roots=[str(root)])
        self.addCleanup(lambda: (svc.stop_run_supervisor(timeout=10.0), svc.close()))
        svc._r6_05c_clock = lambda: self.clock[0]

        def load_mod(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        api_mod = load_mod("r6_05c_helpers_for_09a",
                           ROOT / "tests" / "api" / "test_r6_plan_compiler_api.py")
        FX = api_mod.FX

        # Part 1: real 05C preview/save/confirm + 06A run submit/dispatch path.
        pid = svc.create_project("prod-p1", "translation")["id"]
        env_row = svc.environment_register(pid, {
            "project_id": pid, "id": "env-gpu", "name": "env-gpu",
            "transport": "local", "python_executable": sys.executable,
        })
        env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
        api_mod._store_snapshot(svc, pid, env_ref, now=1000.0, ttl=3600)
        nodes = [eng_node("t1", params={"learning_rate": 0.02,
                                        "emit": {"metrics": {"score": 0.9}, "improved": True}})]
        t = TemplateRevision(
            project_id=pid, template_id="prod-tpl", revision=1, title="Prod DAG",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes,
            parameters={"learning_rate": {"type": "number", "default": 0.02},
                        "seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        svc.template_save(pid, t.to_dict())
        bindings = {"template": t.to_dict(), "environment": env_ref, "task_type": "data"}
        prev = svc.plan_compiler_preview(pid, bindings, {})
        self.assertEqual(prev["preflight"]["state"], "READY")
        self.assertEqual(prev["plan"]["graph"].get("template_revision"), 1)
        self.assertNotIn("revision", prev["plan"]["graph"])
        pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        svc.plan_compiler_save(pid, bindings, {}, preview_digest=pdg)
        conf = svc.plan_compiler_confirm(pid, plan_id, plan_digest=pdg, preflight_digest=pfdg,
                                         confirmed=True, request_key="cf-p1")
        hold = svc.plan_compiler_run_submit(pid, plan_id, plan_digest=pdg, preflight_digest=pfdg,
                                            confirmed=True, request_key="run-p1",
                                            confirmation_id=conf["confirmation_id"])
        disp = svc.plan_compiler_dispatch(pid, plan_id, run_id=hold["run_id"], confirmed=True, background=False)
        rid = disp["run_id"]
        if svc.store.run(rid)["state"] == "QUEUED":
            self._run_on_store(svc.store, rid, self.root / "prod-runs" / rid)
        self.assertEqual(svc.store.run(rid)["state"], "COMPLETE")
        f = svc.store.experience_facts(pid, run_id=rid)[0]
        e = svc.store.run_experiences(pid, run_id=rid)[0]
        self.assertEqual(f["versions"]["template_revision"], 1)
        self.assertEqual(e["versions"]["template_revision"], 1)
        self.assertNotIn("versions.template_revision", f["unknown_fields"])
        self.assertEqual(f["environment"]["ref"], env_ref)
        self.assertEqual(e["environment"]["ref"], env_ref)
        self.assertEqual(f["environment"]["status"], "OBSERVED")
        self.assertEqual(e["environment"]["status"], "OBSERVED")
        self.assertIsNotNone(f["environment"]["snapshot"])
        self.assertIsNotNone(e["environment"]["snapshot"])
        self.assertIsNotNone(f["parameters"]["effective"])
        self.assertIs(f["metrics"]["negative_result"], False)
        self.assertTrue(svc.store.reconcile_experience_events(pid, rid)["ok"])

        # Part 2: saved training PlanRevision in plan-authority.sqlite3 carries effective_config & env bindings.
        pid2 = svc.create_project("prod-p2", "translation")["id"]
        seed = api_mod._seed_service(svc, root, pid2, now=1000.0, ttl=3600)
        prev2 = svc.plan_compiler_preview(pid2, seed["bindings"], {})
        self.assertEqual(prev2["preflight"]["state"], "READY")
        self.assertIsNotNone(prev2["plan"].get("effective_config"))
        pdg2, pfdg2 = prev2["plan_digest"], prev2["preflight_digest"]
        svc.plan_compiler_save(pid2, seed["bindings"], {}, preview_digest=pdg2)
        plan2 = prev2["plan"]
        g2 = plan2["graph"]
        from xmodel_ext.workflow.engine import prepare_dag_graph
        prepared2 = prepare_dag_graph(g2)
        spec2 = self._engine_spec(pid2, pdg2, prepared2["graph_digest"])
        meta2 = {"project_id": pid2, "plan_digest": pdg2, "plan_id": plan2["plan_id"],
                 "preflight_digest": pfdg2, "confirmation_id": "c2",
                 "graph_digest": prepared2["graph_digest"], "graph": g2,
                 "public_request_key": "pk-p2", "request_digest": digest({"req": "p2"}),
                 "facts": {}, "options": {}}
        tasks2 = [{"task_id": n["id"], "kind": n.get("kind") or "capability"} for n in prepared2["nodes"]]
        st2 = svc.store.start_dag_run(spec2, digest({"int": "p2"}), meta2, tasks2)
        rid2 = st2["id"]
        hb = {n["capability"]: "engineering.cpu_scripted" for n in g2.get("nodes", []) if n.get("capability")}
        gen2 = svc.store.claim(rid2, "wp2")
        from xmodel_ext.workflow.engine import run_dag_graph
        run_dag_graph(g2, store=svc.store, run_id=rid2, owner="wp2", generation=gen2,
                      run_dir=self.root / "p2runs" / rid2,
                      handlers={"engineering.cpu_scripted": lambda ctx: {"out": 1}},
                      handler_bindings=hb)
        self.assertEqual(svc.store.run(rid2)["state"], "COMPLETE")
        f2s = svc.store.experience_facts(pid2, run_id=rid2)
        e2 = svc.store.run_experiences(pid2, run_id=rid2)[0]
        self.assertTrue(f2s)
        for f2 in f2s:
            self.assertEqual(f2["environment"]["ref"], seed["env_ref"])
            self.assertEqual(f2["environment"]["status"], "OBSERVED")
        self.assertIsNotNone(e2["parameters"]["effective_config"])
        self.assertEqual(e2["parameters"]["effective_config"]["identity"],
                         prev2["plan"]["effective_config"]["identity"])
        self.assertEqual(e2["environment"]["ref"], seed["env_ref"])
        self.assertEqual(e2["environment"]["status"], "OBSERVED")
        self.assertNotIn("parameters.effective_config", e2["unknown_fields"])
        self.assertTrue(svc.store.reconcile_experience_events(pid2, rid2)["ok"])

    def _run_on_store(self, st, rid, run_dir):
        from xmodel_ext.workflow.engine import run_dag_graph
        dr = st.dag_run(rid)
        gen = st.claim(rid, "w-inproc")
        return run_dag_graph(dr["graph"], store=st, run_id=rid, owner="w-inproc", generation=gen,
                             run_dir=run_dir)

    @staticmethod
    def _engine_spec(pid, plan_digest, graph_digest):
        from xmodel_ext.contracts import RunSpec
        return RunSpec.create(pid, "engineering_fixture", digest({"engine": "r6"}),
                              {"plan_digest": plan_digest},
                              {"dag.engine": "r6-06a-dag-engine-v1"},
                              {"plan_digest": plan_digest, "graph_digest": graph_digest,
                               "scope": "R6_06A_DAG"})


class ExperienceRound2ReviewRegressionTests(unittest.TestCase):
    """Public-API regression tests for round-2 review (P0, P1-1, P1-2, P2) and guards.

    Full-body `fact_digest == digest(canonical body)` is asserted unchanged; live vs
    deferred equality is compared on byte-identical same project/run database forks.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _p0_fork(self, subdir):
        base = self.root / subdir
        base.mkdir(parents=True, exist_ok=True)
        fork = base / "fork.sqlite3"
        st = StateStore(fork, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("p1", "translation")["id"]
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("a"), eng_node("bad", params={"fail_with": "first"})],
             "dependencies": {"a": [], "bad": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "p1-key2", run_id="run-p0-fixed")
        rid = row["id"]
        gen = st.claim(rid, "w2")
        from xmodel_ext.workflow.engine import run_dag_graph
        run_dag_graph(g, store=st, run_id=rid, owner="w2", generation=gen, run_dir=base / "runs0" / rid)
        self.assertEqual(st.run(rid)["state"], "FAILED")
        del st
        return base, fork, pid, rid

    def test_review2_P0_deferred_slices_and_T1_links_and_live_deferred_equality(self):
        base, fork, pid, rid = self._p0_fork("p0-deferred")
        st_late = StateStore(fork, clock=lambda: 1000.0, experience_sync=False)
        st_late.resume_dag_run(rid)
        gen = st_late.claim(rid, "wi")
        st_late.mark_dag_receipt_invalid(rid, "wi", gen, "a", "artifact missing on resume")
        st_late.mark_remaining_tasks_blocked_for_failed_exit(rid)
        st_late.finish_dag_run(rid, "wi", gen, "FAILED", "invalid after resume")
        term1_seq = min(e["sequence"] for e in st_late.run(rid)["events"] if e["kind"] == "FAILED")
        del st_late

        up = StateStore(fork, clock=lambda: 5000.0)
        exps = sorted(up.run_experiences(pid, run_id=rid), key=lambda e: e["terminal_event_sequence"])
        fversions = up.experience_facts(pid, run_id=rid, include_history=True)
        audit = up.reconcile_experience_events(pid, rid)
        self.assertEqual(len(exps), 2)
        self.assertEqual(exps[0]["terminal_event_sequence"], term1_seq)

        fa_v = sorted([f for f in fversions if f["task_id"] == "a"], key=lambda f: f["version_index"])
        self.assertEqual(len(fa_v), 2, "as-of slice projection must materialize both SUCCEEDED v1 and FAILED v2")
        v1, v2 = fa_v
        self.assertEqual((v1["status"], v2["status"]), ("SUCCEEDED", "FAILED"))
        self.assertEqual(v2["supersedes_fact_id"], v1["fact_id"])
        # Every T1-before outbox link points to v1, never to T2-after v2.
        term1_evs = [e for e in up.run(rid)["events"] if e["sequence"] < term1_seq]
        ob = {o["event_sequence"]: o for o in up.experience_outbox_items(run_id=rid)}
        for e in term1_evs:
            if e["kind"] in ("TASK_ATTEMPT_STARTED", "TASK_COMMITTED") and e["detail"].get("task_id") == "a":
                self.assertEqual(ob[e["sequence"]]["fact_id"], v1["fact_id"])
                self.assertNotEqual(ob[e["sequence"]]["fact_id"], v2["fact_id"])
        for f in (v1, v2):
            s_min, s_max = min(f["source_event_sequences"]), max(f["source_event_sequences"])
            self.assertEqual((f["recovery"]["first_event_sequence"], f["recovery"]["last_event_sequence"]),
                             (s_min, s_max))

        e_t1 = next(e for e in exps if e["terminal_event_sequence"] == term1_seq)
        t_a_t1 = next(t for t in e_t1["tasks"] if t["task_id"] == "a")
        self.assertEqual(t_a_t1["final_status"], "SUCCEEDED")
        self.assertIsNotNone(t_a_t1["receipt_digest"])
        self.assertTrue(t_a_t1["fact_ids"])
        self.assertIn(v1["fact_id"], t_a_t1["fact_ids"])
        self.assertNotIn(v2["fact_id"], e_t1["fact_ids"])
        self.assertGreaterEqual(t_a_t1["attempt_count"], 1)
        self.assertNotIn("tasks.a.facts", e_t1["unknown_fields"])
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["task_completeness_error_count"], 0)
        self.assertTrue(all(x["ok"] for x in audit["experience_links"]))

        # Byte-identical fork: immediate drain vs deferred restart produce full identical versions & Experiences.
        base2, fork2, pid2, rid2 = self._p0_fork("p0-fork-eq")

        def branch(name, sync_flag, reopen_after):
            p = base2 / (name + ".sqlite3")
            shutil.copyfile(fork2, p)
            s = StateStore(p, clock=lambda: 2000.0, experience_sync=sync_flag)
            if sync_flag:
                s.experience_facts(pid2, run_id=rid2)
            s.resume_dag_run(rid2)
            g = s.claim(rid2, "wi")
            s.mark_dag_receipt_invalid(rid2, "wi", g, "a", "artifact missing on resume")
            s.mark_remaining_tasks_blocked_for_failed_exit(rid2)
            s.finish_dag_run(rid2, "wi", g, "FAILED", "invalid after resume")
            if reopen_after:
                s = StateStore(p, clock=lambda: 5000.0)
            return s

        sl = branch("live", True, False)
        slat = branch("late", False, True)
        self.assertEqual(sl.experience_facts(pid2, run_id=rid2, include_history=True),
                         slat.experience_facts(pid2, run_id=rid2, include_history=True))
        el = sorted(sl.run_experiences(pid2, run_id=rid2), key=lambda e: e["terminal_event_sequence"])
        et = sorted(slat.run_experiences(pid2, run_id=rid2), key=lambda e: e["terminal_event_sequence"])
        self.assertEqual([e["experience_digest"] for e in el], [e["experience_digest"] for e in et])
        self.assertTrue(sl.reconcile_experience_events(pid2, rid2)["ok"])
        self.assertTrue(slat.reconcile_experience_events(pid2, rid2)["ok"])

    def test_review2_P1_1_byte_fork_full_digest_equal_and_cross_project_guard(self):
        from xmodel_ext.contracts import digest as _digest
        base = self.root / "clonecheck"
        base.mkdir(parents=True, exist_ok=True)
        fork_db = base / "fork.sqlite3"
        st = StateStore(fork_db, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("proj-fixed", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("c"), eng_node("b2")], "dependencies": {"c": [], "b2": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "fixed-key", run_id="run-fixed-001")
        rid = row["id"]
        gen = st.claim(rid, "wg")
        st.fail_dag_gate_error(rid, "wg", gen, "c", "ValueError", "gate boom epoch1")
        st.mark_remaining_tasks_blocked_for_failed_exit(rid)
        st.finish_dag_run(rid, "wg", gen, "FAILED", "gate failed")
        del st
        p_live, p_late = base / "live.sqlite3", base / "late.sqlite3"
        shutil.copyfile(fork_db, p_live)
        shutil.copyfile(fork_db, p_late)

        def epoch2(p, defer):
            st = StateStore(p, clock=lambda: 2000.0, experience_sync=not defer)
            if not defer:
                st.experience_facts(pid, run_id=rid)
            st.resume_dag_run(rid)
            gen2 = st.claim(rid, "wg2")
            st.skip_dag_task(rid, "wg2", gen2, "c", policy_skip_receipt("c", "skip in epoch 2"))
            st.fail_dag_gate_error(rid, "wg2", gen2, "b2", "ValueError", "gate2 boom epoch2")
            st.mark_remaining_tasks_blocked_for_failed_exit(rid)
            st.finish_dag_run(rid, "wg2", gen2, "FAILED", "epoch2 failed")
            if defer:
                st = StateStore(p, clock=lambda: 5000.0)
            f1 = next(f for f in st.experience_facts(pid, run_id=rid)
                      if f["task_id"] == "c" and f["status"] == "FAILED")
            return f1, st

        fl, stl = epoch2(p_live, False)
        ft, stt = epoch2(p_late, True)
        with closing(sqlite3.connect(p_live)) as a, closing(sqlite3.connect(p_late)) as b:
            self.assertEqual(a.execute("SELECT sequence,run_id,kind,detail_json FROM events ORDER BY sequence").fetchall(),
                             b.execute("SELECT sequence,run_id,kind,detail_json FROM events ORDER BY sequence").fetchall())
            self.assertEqual(a.execute("SELECT * FROM dag_tasks WHERE run_id=? ORDER BY task_id", (rid,)).fetchall(),
                             b.execute("SELECT * FROM dag_tasks WHERE run_id=? ORDER BY task_id", (rid,)).fetchall())
        self.assertEqual(fl["project_id"], ft["project_id"])
        self.assertEqual(fl["run_id"], ft["run_id"])
        body_diff = [k for k in fl if k != "source_event_sequences" and fl[k] != ft[k]]
        self.assertEqual(body_diff, [])
        self.assertEqual(fl["fact_id"], ft["fact_id"])
        self.assertEqual(fl["fact_digest"], ft["fact_digest"])
        self.assertIsNone(fl["versions"]["receipt_digest"])
        self.assertIsNone(ft["versions"]["receipt_digest"])
        self.assertEqual(fl["versions"]["receipt_integrity"], "ABSENT")
        self.assertEqual(ft["versions"]["receipt_integrity"], "ABSENT")
        self.assertTrue(stl.reconcile_experience_events(pid, rid)["ok"])
        self.assertTrue(stt.reconcile_experience_events(pid, rid)["ok"])

        # Full-body digest contract: digest(full canonical body) unchanged and sealed project/run.
        self.assertEqual(fl["fact_digest"], _digest(Fact(fl).body))
        self.assertEqual(Fact(fl).fact_digest, fl["fact_digest"])

        # Reverse guard: different project_id (or run_id) MUST produce different full-body digests/IDs.
        ev = {"sequence": 1, "kind": "TASK_FAILED",
              "detail": {"task_id": "t", "attempt": 0, "origin": "condition", "code": "CONDITION_EVALUATION_ERROR",
                         "error_type": "ValueError", "reason": "same reason"}}
        f_pa = fact_from_attempt_event(ev, project_id="proj-A", run_id="run-same")
        f_pb = fact_from_attempt_event(ev, project_id="proj-B", run_id="run-same")
        f_ra2 = fact_from_attempt_event(ev, project_id="proj-A", run_id="run-other")
        self.assertNotEqual(f_pa.fact_digest, f_pb.fact_digest)
        self.assertNotEqual(f_pa.fact_id, f_pb.fact_id)
        self.assertNotEqual(f_pa.fact_digest, f_ra2.fact_digest)
        # Store-level cross-project guard: same graph/inputs in two projects -> disjoint full digests.
        store = StateStore(self.root / "store-g.sqlite3")
        g2 = {"schema": DAG_SCHEMA, "nodes": [eng_node("z")], "dependencies": {"z": []}}
        p1 = store.create_project("gp1", "d")["id"]
        p2 = store.create_project("gp2", "d")["id"]
        r1, _, _ = seed_raw_dag(store, p1, g2, "sg1", run_id="store-run-1")
        r2, _, _ = seed_raw_dag(store, p2, g2, "sg2", run_id="store-run-2")
        for rr in (r1["id"], r2["id"]):
            from xmodel_ext.workflow.engine import run_dag_graph
            gen = store.claim(rr, "w-" + rr[:4])
            run_dag_graph(g2, store=store, run_id=rr, owner="w-" + rr[:4], generation=gen,
                          run_dir=self.root / "gruns" / rr)
        d1 = {f["fact_digest"] for f in store.experience_facts(p1, run_id=r1["id"])}
        d2 = {f["fact_digest"] for f in store.experience_facts(p2, run_id=r2["id"])}
        self.assertTrue(d1 and d2)
        self.assertTrue(d1.isdisjoint(d2), "different project/run must never share full-body fact_digest")

    def test_review2_P1_1_later_skip_cannot_change_prior_fact_row(self):
        base = self.root / "prior-stable"
        base.mkdir(parents=True, exist_ok=True)
        st = StateStore(base / "db.sqlite3", clock=lambda: 1000.0)
        pid = st.create_project("p", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("c", cond={"fact": "signal.go", "op": "eq", "value": True})],
             "dependencies": {"c": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "k", facts={"signal": {"go": True}})
        rid = row["id"]
        gen = st.claim(rid, "wg")
        st.fail_dag_gate_error(rid, "wg", gen, "c", "ValueError", "gate boom epoch1")
        st.mark_remaining_tasks_blocked_for_failed_exit(rid)
        st.finish_dag_run(rid, "wg", gen, "FAILED", "gate failed")
        before = st.experience_facts(pid, run_id=rid, task_id="c")
        self.assertTrue(before)

        st.resume_dag_run(rid)
        gen2 = st.claim(rid, "wg2")
        st.skip_dag_task(rid, "wg2", gen2, "c", policy_skip_receipt("c", "skip in epoch 2"))
        after_old = st.experience_fact(pid, before[0]["fact_id"])
        self.assertEqual(after_old, before[0])
        self.assertIsNone(after_old["versions"]["receipt_digest"])
        self.assertIsNone(after_old["recovery"]["receipt_digest"])
        self.assertEqual(after_old["versions"]["receipt_integrity"], "ABSENT")

    def test_review2_P1_2_run_experience_all_attempts_as_of_terminal(self):
        base = self.root / "p3-attempts"
        base.mkdir(parents=True, exist_ok=True)
        st = StateStore(base / "db.sqlite3", clock=lambda: 1000.0)
        pid = st.create_project("p3", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("bad"), eng_node("keep")],
             "dependencies": {"bad": [], "keep": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "p3-k")
        rid = row["id"]
        from xmodel_ext.workflow.engine import run_dag_graph
        st.claim(rid, "w1")
        run_dag_graph(g, store=st, run_id=rid, owner="w1", generation=1,
                      run_dir=base / "runs" / rid,
                      handlers={"engineering.cpu_scripted": lambda ctx: (_ for _ in ()).throw(RuntimeError("b1"))
                                if ctx.task_id == "bad" else {"keep": 1}})
        st.retry_dag_run(rid, task_id="bad")
        st.claim(rid, "w2")
        run_dag_graph(g, store=st, run_id=rid, owner="w2", generation=2, run_dir=base / "runs" / rid,
                      handlers={"engineering.cpu_scripted": lambda ctx: {"ok": 1}})
        exps = sorted(st.run_experiences(pid, run_id=rid), key=lambda e: e["terminal_event_sequence"])
        self.assertEqual(len(exps), 2)
        e1, e2 = exps
        t_bad = next(t for t in e2["tasks"] if t["task_id"] == "bad")
        t_keep = next(t for t in e2["tasks"] if t["task_id"] == "keep")
        self.assertEqual(len(st.dag_attempts(rid)), 3)
        self.assertEqual(e2["resources"]["attempt_fact_count"], 3)
        self.assertEqual(e2["resources"]["attempts_by_status"], {"FAILED": 1, "SUCCEEDED": 2})
        self.assertEqual(t_bad["attempt_count"], 2)
        self.assertEqual([a["status"] for a in t_bad["attempts"]], ["FAILED", "SUCCEEDED"])
        self.assertEqual(t_keep["attempt_count"], 1)
        for a in t_bad["attempts"] + t_keep["attempts"]:
            self.assertEqual(st.experience_fact(pid, a["fact_id"])["fact_digest"], a["fact_digest"])
            self.assertIn(a["fact_id"], e2["fact_ids"])
        # Earlier terminal E1 never includes epoch-2 attempts.
        self.assertEqual(e1["resources"]["attempt_fact_count"], 2)
        t_bad_e1 = next(t for t in e1["tasks"] if t["task_id"] == "bad")
        self.assertEqual(t_bad_e1["attempt_count"], 1)
        self.assertEqual([a["status"] for a in t_bad_e1["attempts"]], ["FAILED"])
        self.assertTrue(st.reconcile_experience_events(pid, rid)["ok"])

    def test_review2_P2_append_only_and_v2_span_matches_source_sequences(self):
        base = self.root / "p4-inline"
        base.mkdir(parents=True, exist_ok=True)
        st = StateStore(base / "db.sqlite3", clock=lambda: 1000.0)
        pid = st.create_project("p4", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("a"), eng_node("bad", params={"fail_with": "b"})],
             "dependencies": {"a": [], "bad": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "p4-k")
        rid = row["id"]
        from xmodel_ext.workflow.engine import run_dag_graph
        st.claim(rid, "w1")
        run_dag_graph(g, store=st, run_id=rid, owner="w1", generation=1, run_dir=base / "runs" / rid)
        self.assertEqual(st.run(rid)["state"], "FAILED")
        fa_before = next(f for f in st.experience_facts(pid, run_id=rid, task_id="a"))
        st.resume_dag_run(rid)
        gen2 = st.claim(rid, "wi")
        st.mark_dag_receipt_invalid(rid, "wi", gen2, "a", "corrupt artifact")
        f_all = st.experience_facts(pid, run_id=rid, task_id="a", include_history=True)
        f_default = st.experience_facts(pid, run_id=rid, task_id="a")
        with closing(sqlite3.connect(base / "db.sqlite3")) as raw:
            for sql in (f"UPDATE experience_facts SET status='SUCCEEDED' WHERE fact_id='{fa_before['fact_id']}'",
                        f"UPDATE experience_facts SET version_index=99 WHERE fact_id='{fa_before['fact_id']}'",
                        f"UPDATE experience_facts SET body_json='{{}}' WHERE fact_id='{fa_before['fact_id']}'",
                        f"DELETE FROM experience_facts WHERE fact_id='{fa_before['fact_id']}'"):
                with self.assertRaises(sqlite3.IntegrityError):
                    raw.execute(sql)
            raw.rollback()
        self.assertEqual(st.experience_fact(pid, fa_before["fact_id"])["fact_digest"], fa_before["fact_digest"])
        e1 = next(e for e in st.run_experiences(pid, run_id=rid)
                  if e["terminal_event_sequence"] == min(x["terminal_event_sequence"] for x in st.run_experiences(pid, run_id=rid)))
        self.assertIn(fa_before["fact_id"], e1["fact_ids"])
        self.assertEqual(e1["fact_digests"][fa_before["fact_id"]], fa_before["fact_digest"])
        self.assertEqual(len(f_all), 2)
        v1 = next(f for f in f_all if f["fact_id"] == fa_before["fact_id"])
        v2 = next(f for f in f_all if f["fact_id"] != fa_before["fact_id"])
        self.assertEqual((v1["version_index"], v2["version_index"]), (1, 2))
        self.assertEqual(v2["supersedes_fact_id"], v1["fact_id"])
        self.assertEqual(v2["status"], "FAILED")
        self.assertEqual((f_default[0]["version_index"], f_default[0]["status"]), (2, "FAILED"))
        for fv in (v1, v2):
            src = fv["source_event_sequences"]
            self.assertTrue(src)
            self.assertIn(fv["recovery"]["first_event_sequence"], src)
            self.assertIn(fv["recovery"]["last_event_sequence"], src)
            self.assertEqual(fv["recovery"]["first_event_sequence"], min(src))
            self.assertEqual(fv["recovery"]["last_event_sequence"], max(src))
        self.assertTrue(st.reconcile_experience_events(pid, rid)["ok"])

    def test_review2_audit_rejects_missing_fact_or_cross_terminal_link_or_unlinked_outbox(self):
        base, fork, pid, rid = self._p0_fork("audit-neg")
        st0 = StateStore(fork, clock=lambda: 1000.0, experience_sync=False)
        st0.resume_dag_run(rid)
        gen = st0.claim(rid, "wi")
        st0.mark_dag_receipt_invalid(rid, "wi", gen, "a", "artifact missing")
        st0.mark_remaining_tasks_blocked_for_failed_exit(rid)
        st0.finish_dag_run(rid, "wi", gen, "FAILED", "invalid after resume")
        del st0
        StateStore(fork, clock=lambda: 5000.0)  # materialize all

        def fault_store():
            return StateStore(fork, clock=lambda: 6000.0, experience_sync=False)

        def restore_facts_triggers(raw):
            raw.execute("""CREATE TRIGGER IF NOT EXISTS experience_facts_no_update BEFORE UPDATE ON experience_facts
BEGIN SELECT RAISE(ABORT,'experience facts are append-only versions'); END""")
            raw.execute("""CREATE TRIGGER IF NOT EXISTS experience_facts_no_delete BEFORE DELETE ON experience_facts
BEGIN SELECT RAISE(ABORT,'experience facts are append-only versions'); END""")
            raw.commit()

        # Case A: delete T1's referenced SUCCEEDED Fact row -> audit must fail (missing_fact_ids + task completeness).
        v1 = sorted(fault_store().experience_facts(pid, run_id=rid, task_id="a", include_history=True),
                    key=lambda f: f["version_index"])[0]
        with closing(sqlite3.connect(fork)) as raw:
            raw.execute("DROP TRIGGER experience_facts_no_delete")
            raw.execute("DELETE FROM experience_facts WHERE fact_id=?", (v1["fact_id"],))
            raw.commit()
            restore_facts_triggers(raw)
        aA = fault_store().reconcile_experience_events(pid, rid)
        self.assertFalse(aA["ok"], aA)
        self.assertTrue(any(x["missing_fact_ids"] or x["task_completeness_errors"] for x in aA["experience_links"]), aA)

        # Fresh run for cross-link and unlinked-outbox cases (restore Fact row by clean run).
        base2, fork2, pid2, rid2 = self._p0_fork("audit-neg-2")
        s2 = StateStore(fork2, clock=lambda: 1000.0, experience_sync=False)
        s2.resume_dag_run(rid2)
        g2 = s2.claim(rid2, "wi")
        s2.mark_dag_receipt_invalid(rid2, "wi", g2, "a", "artifact missing")
        s2.mark_remaining_tasks_blocked_for_failed_exit(rid2)
        s2.finish_dag_run(rid2, "wi", g2, "FAILED", "invalid after resume")
        del s2
        StateStore(fork2, clock=lambda: 5000.0)
        sf = StateStore(fork2, clock=lambda: 6000.0, experience_sync=False)
        va = sorted(sf.experience_facts(pid2, run_id=rid2, task_id="a", include_history=True),
                    key=lambda f: f["version_index"])
        v1_id, v2_id = va[0]["fact_id"], va[1]["fact_id"]
        commit_seq = next(o["event_sequence"] for o in sf.experience_outbox_items(run_id=rid2, state="DONE")
                          if o["fact_id"] == v1_id and o["event_kind"] == "TASK_COMMITTED")

        # Case B: link T1-before COMMIT event to T2-after v2 Fact version -> span/source slice mismatch -> ok False.
        with closing(sqlite3.connect(fork2)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_identity_guard")
            raw.execute("UPDATE experience_outbox SET fact_id=? WHERE event_sequence=?", (v2_id, commit_seq))
            raw.execute("DROP TRIGGER IF EXISTS experience_outbox_identity_guard")
            raw.execute("""CREATE TRIGGER experience_outbox_identity_guard BEFORE UPDATE ON experience_outbox
BEGIN
 SELECT CASE WHEN NEW.event_sequence IS NOT OLD.event_sequence OR NEW.run_id IS NOT OLD.run_id
  OR NEW.project_id IS NOT OLD.project_id OR NEW.subject_key IS NOT OLD.subject_key
  OR NEW.category IS NOT OLD.category OR NEW.event_kind IS NOT OLD.event_kind
  OR NEW.payload_json IS NOT OLD.payload_json OR NEW.created_at IS NOT OLD.created_at
  OR (OLD.state='DONE' AND (NEW.state IS NOT OLD.state OR NEW.fact_id IS NOT OLD.fact_id
      OR NEW.experience_id IS NOT OLD.experience_id))
 THEN RAISE(ABORT,'experience outbox identity/completed link is immutable') END;
END""")
            raw.commit()
        aB = StateStore(fork2, clock=lambda: 7000.0, experience_sync=False).reconcile_experience_events(pid2, rid2)
        self.assertFalse(aB["ok"], aB)
        self.assertTrue(any(not fl["ok"] for fl in aB["fact_links"]), aB["fact_links"])

        # Restore link and Case C: unlink T1 commit outbox row (PENDING, no fact_id) -> ok False.
        with closing(sqlite3.connect(fork2)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_identity_guard")
            raw.execute("UPDATE experience_outbox SET fact_id=? WHERE event_sequence=?", (v1_id, commit_seq))
            raw.execute("DROP TRIGGER IF EXISTS experience_outbox_identity_guard")
            raw.execute("""CREATE TRIGGER experience_outbox_identity_guard BEFORE UPDATE ON experience_outbox
BEGIN
 SELECT CASE WHEN NEW.event_sequence IS NOT OLD.event_sequence OR NEW.run_id IS NOT OLD.run_id
  OR NEW.project_id IS NOT OLD.project_id OR NEW.subject_key IS NOT OLD.subject_key
  OR NEW.category IS NOT OLD.category OR NEW.event_kind IS NOT OLD.event_kind
  OR NEW.payload_json IS NOT OLD.payload_json OR NEW.created_at IS NOT OLD.created_at
  OR (OLD.state='DONE' AND (NEW.state IS NOT OLD.state OR NEW.fact_id IS NOT OLD.fact_id
      OR NEW.experience_id IS NOT OLD.experience_id))
 THEN RAISE(ABORT,'experience outbox identity/completed link is immutable') END;
END""")
            raw.commit()
        with closing(sqlite3.connect(fork2)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_identity_guard")
            raw.execute("UPDATE experience_outbox SET state='PENDING',fact_id=NULL WHERE event_sequence=?",
                        (commit_seq,))
            raw.execute("DROP TRIGGER IF EXISTS experience_outbox_identity_guard")
            raw.execute("""CREATE TRIGGER experience_outbox_identity_guard BEFORE UPDATE ON experience_outbox
BEGIN
 SELECT CASE WHEN NEW.event_sequence IS NOT OLD.event_sequence OR NEW.run_id IS NOT OLD.run_id
  OR NEW.project_id IS NOT OLD.project_id OR NEW.subject_key IS NOT OLD.subject_key
  OR NEW.category IS NOT OLD.category OR NEW.event_kind IS NOT OLD.event_kind
  OR NEW.payload_json IS NOT OLD.payload_json OR NEW.created_at IS NOT OLD.created_at
  OR (OLD.state='DONE' AND (NEW.state IS NOT OLD.state OR NEW.fact_id IS NOT OLD.fact_id
      OR NEW.experience_id IS NOT OLD.experience_id))
 THEN RAISE(ABORT,'experience outbox identity/completed link is immutable') END;
END""")
            raw.commit()
        aC = StateStore(fork2, clock=lambda: 8000.0, experience_sync=False).reconcile_experience_events(pid2, rid2)
        self.assertFalse(aC["ok"], aC)
        self.assertTrue(aC["summary"]["unlinked_attempt_event_count"] > 0 or
                        aC["summary"]["unexpected_pending_outbox_count"] > 0, aC["summary"])


class ExperienceRound3PureProjectionTests(unittest.TestCase):
    """Round-3 public API regressions for pure deterministic event projection."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_review3_T1_mid_window_duplicate_byte_fork_full_versions_and_latest_equal(self):
        froot = self.root / "T1_dup_window"
        froot.mkdir()
        fork = froot / "fork.sqlite3"
        st = StateStore(fork, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("p-t1", "translation")["id"]
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("a"), eng_node("bad", params={"fail_with": "x"})],
             "dependencies": {"a": [], "bad": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "t1-k", run_id="run-t1-fixed")
        rid = row["id"]
        gen = st.claim(rid, "w1")
        run_dag_graph(g, store=st, run_id=rid, owner="w1", generation=gen, run_dir=froot / "runs")
        self.assertEqual(st.run(rid)["state"], "FAILED")
        del st

        def run_branch(name, sync_flag):
            p = froot / (name + ".sqlite3")
            shutil.copyfile(fork, p)
            s = StateStore(p, clock=lambda: 1000.0, experience_sync=sync_flag)
            if sync_flag:
                s.process_experience_outbox(run_id=rid)
            with closing(sqlite3.connect(p)) as raw:
                dj = raw.execute(
                    "SELECT detail_json FROM events WHERE run_id=? AND kind='TASK_COMMITTED' "
                    "AND json_extract(detail_json,'$.task_id')='a'", (rid,)).fetchone()[0]
                raw.execute("INSERT INTO events(run_id,kind,detail_json) VALUES(?,?,?)",
                            (rid, "TASK_COMMITTED", dj))
                raw.commit()
            if sync_flag:
                s.compensate_experience_ledger(project_id=pid)
            s.resume_dag_run(rid)
            g2 = s.claim(rid, "wi")
            s.mark_dag_receipt_invalid(rid, "wi", g2, "a", "artifact gone")
            s.mark_remaining_tasks_blocked_for_failed_exit(rid)
            s.finish_dag_run(rid, "wi", g2, "FAILED", "invalid")
            if not sync_flag:
                s = StateStore(p, clock=lambda: 5000.0)
            fa = sorted(s.experience_facts(pid, run_id=rid, task_id="a", include_history=True),
                        key=lambda f: f["version_index"])
            latest_default = s.experience_facts(pid, run_id=rid, task_id="a")
            audit = s.reconcile_experience_events(pid, rid)
            with closing(sqlite3.connect(p)) as raw:
                evs = raw.execute(
                    "SELECT sequence,run_id,kind,detail_json FROM events ORDER BY sequence").fetchall()
            return p, fa, latest_default, audit, evs

        _pl, fal, defl, al, evl = run_branch("live", True)
        _pt, fat, deft, at, evt = run_branch("late", False)
        self.assertEqual(evl, evt, "raw events tables must be identical after branch")
        self.assertEqual(fal, fat, "full include_history Fact version dicts must be identical")
        self.assertEqual([f["fact_digest"] for f in fal], [f["fact_digest"] for f in fat])
        self.assertEqual(defl, deft, "default latest Fact rows must be identical")
        self.assertEqual(len(fal), 2, "duplicate events must not create extra slices/versions")
        self.assertEqual(len(deft), 1)
        self.assertEqual(deft[0]["fact_id"], fal[-1]["fact_id"])
        v1, v2 = fal
        self.assertEqual(v1["status"], "SUCCEEDED")
        self.assertEqual(v2["status"], "FAILED")
        self.assertEqual(v1["version_index"], 1)
        self.assertEqual(v2["version_index"], 2)
        self.assertEqual(v2["supersedes_fact_id"], v1["fact_id"])
        self.assertLess(max(v1["source_event_sequences"]), min(v2["source_event_sequences"]))
        for fv in (v1, v2):
            src = fv["source_event_sequences"]
            self.assertEqual(fv["recovery"]["first_event_sequence"], min(src))
            self.assertEqual(fv["recovery"]["last_event_sequence"], max(src))
            self.assertEqual(Fact(fv).fact_digest, fv["fact_digest"])
        self.assertTrue(al["ok"], al)
        self.assertTrue(at["ok"], at)
        self.assertTrue(all(fl["span_ok"] for fl in al["fact_links"]))

    def test_review3_T2_abort_default_sync_intermediate_states_until_heal(self):
        from xmodel_ext.workflow.engine import dag_task_job_id
        for ast in ("FAILED", "INTERRUPTED", "CANCELLED"):
            root = self.root / ("T2_" + ast)
            root.mkdir()
            st = StateStore(root / "db.sqlite3", clock=lambda: 1000.0)  # default experience_sync=True
            pid = st.create_project("p-t2", "translation")["id"]
            g = {"schema": DAG_SCHEMA, "nodes": [eng_node("t")], "dependencies": {"t": []}}
            row, _, _ = seed_raw_dag(st, pid, g, "t2-" + ast)
            rid = row["id"]
            gen = st.claim(rid, "w")
            lm = st.leases
            jid = dag_task_job_id(rid, "t")
            lm.enqueue(jid, pid, kind="cpu", run_id=rid)
            grant = lm.acquire(jid, owner="w", ttl_seconds=60)
            att = st.begin_dag_attempt(
                rid, "w", gen, "t", job_id=jid, lease_generation=grant.generation,
                lease_id=grant.lease_id, lease_owner="w", input_digest="id1",
                expires_at=grant.expires_at)
            aid = att["attempt_id"]
            # Intermediate 1: RUNNING attempt after begin: no Fact, audit consistent.
            self.assertEqual(st.experience_facts(pid, run_id=rid, task_id="t", include_history=True), [])
            self.assertTrue(st.reconcile_experience_events(pid, rid)["ok"])
            ev_n_before_abort = len(st.run(rid)["events"])

            st.abort_dag_attempt(rid, "w", gen, aid, attempt_status=ast, detail="aborted no task_status")
            # 06A rule: task_status=None abort appends zero 06A events.
            self.assertEqual(len(st.run(rid)["events"]), ev_n_before_abort)
            # Intermediate 2: abort committed (task_attempts non-RUNNING) BEFORE heal event:
            # auto post-commit drain and read APIs must NOT fabricate a START-only settled Fact.
            f_before_heal_1 = st.experience_facts(pid, run_id=rid, task_id="t", include_history=True)
            f_before_heal_2 = st.experience_facts(pid, run_id=rid, task_id="t", include_history=True)
            self.assertEqual(f_before_heal_1, [])
            self.assertEqual(f_before_heal_2, [])
            audit_before = st.reconcile_experience_events(pid, rid)
            self.assertFalse(audit_before["ok"],
                             "settled task_attempts lacking evidence-backed Fact must fail audit closed")
            self.assertEqual(len(audit_before["attempt_links"]), 1)
            self.assertFalse(audit_before["attempt_links"][0]["ok"])
            self.assertEqual(audit_before["attempt_links"][0]["status_evidence"], "UNKNOWN")

            st.reconcile_dag_attempts(rid)
            f_after = st.experience_facts(pid, run_id=rid, task_id="t", include_history=True)
            audit_after = st.reconcile_experience_events(pid, rid)
            self.assertEqual(len(f_after), 1,
                             "heal must produce exactly ONE clean Fact version, no leftover bogus v1")
            fv = f_after[0]
            self.assertEqual(fv["version_index"], 1)
            self.assertEqual(fv["status"], ast)
            self.assertIs(fv["settled"], True)
            src = fv["source_event_sequences"]
            self.assertGreaterEqual(len(src), 2)
            self.assertEqual(fv["recovery"]["first_event_sequence"], min(src))
            self.assertEqual(fv["recovery"]["last_event_sequence"], max(src))
            self.assertTrue(audit_after["ok"], audit_after)
            self.assertEqual(audit_after["attempt_links"][0]["status_evidence"], "OBSERVED")

    def test_review3_historical_missing_evidence_is_explicit_unknown(self):
        p = self.root / "missing-ev.sqlite3"
        st = StateStore(p, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("me", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("t")], "dependencies": {"t": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "me-k")
        rid = row["id"]
        gen = st.claim(rid, "w")
        from xmodel_ext.workflow.engine import dag_task_job_id
        lm = st.leases
        jid = dag_task_job_id(rid, "t")
        lm.enqueue(jid, pid, kind="cpu", run_id=rid)
        grant = lm.acquire(jid, owner="w", ttl_seconds=60)
        att = st.begin_dag_attempt(
            rid, "w", gen, "t", job_id=jid, lease_generation=grant.generation,
            lease_id=grant.lease_id, lease_owner="w", input_digest="id1",
            expires_at=grant.expires_at)
        aid = att["attempt_id"]
        # Historical corruption: attempt row settled FAILED with NO status evidence event in events.
        with closing(sqlite3.connect(p)) as raw:
            raw.execute("UPDATE task_attempts SET status='FAILED',finished_at=95 WHERE attempt_id=?", (aid,))
            raw.commit()
        del st

        up = StateStore(p, clock=lambda: 7777.0)
        up.compensate_experience_ledger(project_id=pid)
        facts = [f for f in up.experience_facts(pid, run_id=rid, include_history=True)
                 if f["attempt_id"] == aid]
        self.assertEqual(facts, [], "no settled Fact may be fabricated from START alone when evidence missing")
        audit = up.reconcile_experience_events(pid, rid)
        self.assertFalse(audit["ok"])
        me_links = [x for x in audit["attempt_links"] if x["attempt_id"] == aid]
        self.assertEqual(len(me_links), 1)
        self.assertEqual(me_links[0]["status_evidence"], "UNKNOWN")
        self.assertFalse(me_links[0]["evidence_ok"])

    def test_review3_T3_selfconsistent_tamper_and_unexpected_or_missing_fact_rows_fail_audit(self):
        import copy
        from xmodel_ext.contracts.experience import RunExperience

        base = self.root / "T3"
        base.mkdir()
        db_path = base / "db.sqlite3"
        st = StateStore(db_path, clock=lambda: 1000.0)
        pid = st.create_project("p-t3", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("bad")], "dependencies": {"bad": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "t3-k")
        rid = row["id"]
        for ow in ("w1", "w2"):
            gen = st.claim(rid, ow)
            run_dag_graph(g, store=st, run_id=rid, owner=ow, generation=gen, run_dir=base / "runs" / rid,
                          handlers={"engineering.cpu_scripted": lambda ctx: (_ for _ in ()).throw(RuntimeError("b"))})
            if ow == "w1":
                st.retry_dag_run(rid, task_id="bad")
        exps = sorted(st.run_experiences(pid, run_id=rid), key=lambda e: e["terminal_event_sequence"])
        e2 = exps[-1]
        clean_audit = st.reconcile_experience_events(pid, rid)
        self.assertTrue(clean_audit["ok"], clean_audit)
        self.assertEqual(clean_audit["summary"]["unreferenced_expected_fact_count"], 0)
        self.assertEqual(clean_audit["summary"]["missing_expected_fact_count"], 0)

        core_fields = ("experience_digest", "analysis_status", "analysis", "analysis_error",
                       "analysis_updated_at", "runnable", "training_authorized",
                       "training_admission_granted", "adoption_authorized", "adoption_granted", "scope")

        def run_with_mutated_experience(mutate_fn):
            body = {k: copy.deepcopy(v) for k, v in e2.items() if k not in core_fields}
            mutate_fn(body)
            rexp_bad = RunExperience(body)  # normalizer + valid digest self-consistent
            raw_body = canonical(rexp_bad.data).decode("utf-8")
            copy_db = base / ("tamper_" + mutate_fn.__name__ + ".sqlite3")
            shutil.copyfile(db_path, copy_db)
            with closing(sqlite3.connect(copy_db)) as raw:
                trig_sql = raw.execute(
                    "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='experience_ledger_core_guard'"
                ).fetchone()[0]
                raw.execute("DROP TRIGGER experience_ledger_core_guard")
                raw.execute("UPDATE experience_ledger SET body_json=?, experience_digest=?, fact_ids_json=? "
                            "WHERE experience_id=?",
                            (raw_body, rexp_bad.experience_digest,
                             canonical(list(rexp_bad.fact_ids)).decode(), e2["experience_id"]))
                raw.execute(trig_sql)
                raw.commit()
            reader = StateStore(copy_db, clock=lambda: 2000.0, experience_sync=False)
            got = reader.run_experience(pid, e2["experience_id"])
            self.assertEqual(got["experience_digest"], rexp_bad.experience_digest)
            return reader.reconcile_experience_events(pid, rid)

        def drop_attempt1(body):
            new_tasks = []
            dropped = None
            for t in body["tasks"]:
                t2 = dict(t)
                if t2["task_id"] == "bad":
                    dropped = t2["attempts"][0]["fact_id"]
                    t2["attempts"] = t2["attempts"][1:]
                    t2["attempt_count"] = len(t2["attempts"])
                    t2["fact_ids"] = sorted({a["fact_id"] for a in t2["attempts"]} |
                                            {o["fact_id"] for o in t2["observations"]})
                new_tasks.append(t2)
            body["tasks"] = new_tasks
            body["fact_ids"] = sorted(x for x in body["fact_ids"] if x != dropped)
            body["fact_digests"] = {k: v for k, v in body["fact_digests"].items() if k != dropped}

        def drop_task_bad(body):
            dropped_fids = {a["fact_id"] for t in body["tasks"] if t["task_id"] == "bad" for a in t["attempts"]}
            body["tasks"] = [t for t in body["tasks"] if t["task_id"] != "bad"]
            body["fact_ids"] = sorted(x for x in body["fact_ids"] if x not in dropped_fids)
            body["fact_digests"] = {k: v for k, v in body["fact_digests"].items() if k not in dropped_fids}

        a1 = run_with_mutated_experience(drop_attempt1)
        self.assertFalse(a1["ok"], a1)
        link = next(x for x in a1["experience_links"] if x["experience_id"] == e2["experience_id"])
        self.assertFalse(link["ok"])
        self.assertIn("fact_ids_not_exact_expected", link["task_completeness_errors"])
        self.assertIn("task_attempts_seq_not_exact:bad", link["task_completeness_errors"])
        self.assertTrue(all(x["ok"] for x in a1["attempt_links"]))
        self.assertTrue(all(x["ok"] for x in a1["fact_links"]))

        a2 = run_with_mutated_experience(drop_task_bad)
        self.assertFalse(a2["ok"], a2)
        link2 = next(x for x in a2["experience_links"] if x["experience_id"] == e2["experience_id"])
        self.assertIn("experience_task_list_not_exact", link2["task_completeness_errors"])
        self.assertIn("fact_ids_not_exact_expected", link2["task_completeness_errors"])

        # Missing expected Fact row from experience_facts table (exact expected Fact ID set check).
        drop_db = base / "missing_fact_row.sqlite3"
        shutil.copyfile(db_path, drop_db)
        victim_fid = clean_audit["experience_links"][-1]["fact_ids"][0]
        with closing(sqlite3.connect(drop_db)) as raw:
            raw.execute("DROP TRIGGER experience_facts_no_delete")
            raw.execute("DELETE FROM experience_facts WHERE fact_id=?", (victim_fid,))
            raw.commit()
        a3 = StateStore(drop_db, clock=lambda: 2000.0, experience_sync=False).reconcile_experience_events(pid, rid)
        self.assertFalse(a3["ok"])
        self.assertIn(victim_fid, a3["summary"]["missing_expected_fact_ids"])
        self.assertGreaterEqual(a3["summary"]["missing_expected_fact_count"], 1)

    def test_review3_P2_no_span_override_strict_span_source_and_full_body_digest(self):
        import inspect
        self.assertNotIn("span_sequences", inspect.signature(fact_from_attempt_event).parameters)
        ev_start = {"sequence": 4, "kind": "TASK_ATTEMPT_STARTED",
                    "detail": {"task_id": "t", "attempt": 1, "attempt_id": "a1"}}
        att_row = {"attempt_id": "a1", "run_id": "r", "task_id": "t", "attempt": 1,
                   "status": "FAILED", "started_at": 1.0}
        # START-only events with post-hoc FAILED task_attempts row: pure builder must stay RUNNING/unsettled.
        f_start_only = fact_from_attempt_event(ev_start, project_id="p", run_id="r",
                                               task_attempt=att_row, events=[ev_start])
        self.assertEqual(f_start_only.status, "RUNNING")
        self.assertIs(f_start_only.settled, False)
        self.assertEqual(f_start_only.source_event_sequences, [4])

        # Explicit evidence event produces matching settled status with span == min/max(src).
        ev_int = {"sequence": 5, "kind": "TASK_INTERRUPTED",
                  "detail": {"task_id": "t", "attempt": 1, "attempt_id": "a1",
                             "attempt_status": "INTERRUPTED"}}
        f_ev = fact_from_attempt_event(ev_int, project_id="p", run_id="r",
                                       task_attempt=dict(att_row, status="INTERRUPTED"),
                                       events=[ev_start, ev_int])
        self.assertEqual(f_ev.status, "INTERRUPTED")
        self.assertIs(f_ev.settled, True)
        self.assertEqual(f_ev.body["recovery"]["first_event_sequence"], min(f_ev.source_event_sequences))
        self.assertEqual(f_ev.body["recovery"]["last_event_sequence"], max(f_ev.source_event_sequences))

        # Full-body fact_digest seals project_id/run_id (never excludes instance IDs).
        f_other_proj = fact_from_attempt_event(ev_int, project_id="p2", run_id="r",
                                               task_attempt=dict(att_row, status="INTERRUPTED"),
                                               events=[ev_start, ev_int])
        self.assertNotEqual(f_ev.fact_digest, f_other_proj.fact_digest)
        self.assertEqual(f_ev.fact_digest, digest(f_ev.body))

        # Normalizer rejects span inconsistent with source_event_sequences.
        bad = f_ev.to_dict()
        bad["recovery"] = dict(bad["recovery"], first_event_sequence=1)
        with self.assertRaises(ContractError):
            Fact(bad)

        # slice_event_sequences referencing sequences outside canonical slice events -> rejected.
        with self.assertRaises(ContractError):
            fact_from_attempt_event(ev_int, project_id="p", run_id="r",
                                    task_attempt=dict(att_row, status="INTERRUPTED"),
                                    events=[ev_start, ev_int],
                                    slice_event_sequences=[4, 999])

    def test_review3_startup_backfills_all_outbox_before_first_drain(self):
        from unittest import mock
        p = self.root / "boot-order.sqlite3"
        st = StateStore(p, clock=lambda: 1000.0, experience_sync=False)
        pid = st.create_project("boot", "translation")["id"]
        g = {"schema": DAG_SCHEMA, "nodes": [eng_node("n")], "dependencies": {"n": []}}
        row, _, _ = seed_raw_dag(st, pid, g, "boot-k")
        rid = row["id"]
        run_dag_graph(g, store=st, run_id=rid, owner="w", generation=st.claim(rid, "w"),
                      run_dir=self.root / "runs" / rid)
        # Simulate pre-09A DB: committed 06A events exist, zero outbox rows.
        with closing(sqlite3.connect(p)) as raw:
            raw.execute("DROP TRIGGER experience_outbox_no_delete")
            raw.execute("DELETE FROM experience_outbox WHERE run_id=?", (rid,))
            raw.execute("CREATE TRIGGER experience_outbox_no_delete BEFORE DELETE ON experience_outbox "
                        "BEGIN SELECT RAISE(ABORT,'experience outbox rows are retained'); END")
            raw.commit()
        del st

        events_log = []
        orig_bf = StateStore._backfill_experience_outbox
        orig_drain = StateStore.process_experience_outbox

        def spy_bf(self, *a, **kw):
            events_log.append("backfill_start")
            try:
                return orig_bf(self, *a, **kw)
            finally:
                events_log.append("backfill_end")

        def spy_drain(self, *a, **kw):
            events_log.append("drain")
            return orig_drain(self, *a, **kw)

        with mock.patch.object(StateStore, "_backfill_experience_outbox", spy_bf), \
                mock.patch.object(StateStore, "process_experience_outbox", spy_drain):
            up = StateStore(p, clock=lambda: 9000.0)
        names = list(events_log)
        self.assertIn("backfill_start", names)
        self.assertIn("drain", names)
        self.assertGreater(names.index("drain"), names.index("backfill_end"),
                           "first process_experience_outbox drain must happen AFTER backfill_end")
        self.assertNotIn("drain", names[names.index("backfill_start"):names.index("backfill_end") + 1],
                         "zero drains during backfill window")
        audit = up.reconcile_experience_events(pid, rid)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["summary"]["outbox_slice_link_mismatch_count"], 0)

if __name__ == "__main__":
    unittest.main()
