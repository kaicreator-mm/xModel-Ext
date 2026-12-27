"""R6 06A durable execution service and HTTP API contract tests (CPU-only, offline).

Verifies:
- 05C POST /plans/{id}/runs stays 202 HOLD (no auto dispatch / no Run created).
- Explicit dispatch of HOLD intents and direct plan dispatch re-check live confirmation,
  live FIT admission and full verify_run_submission (fit/environment snapshot drift).
- planDigest+requestKey idempotency, key conflict 409, strict bodies, cross-project 404.
- Default CPU engineering only: training/GPU nodes without explicit CPU handler binding
  never run training or acquire GPU leases; CPU handlers verify DAG branch progression.
- 06B-facing read models: run detail, task detail + attempt filter, event/log cursors,
  log redaction, actions with expected_generation CAS, stable created_at+id DESC list cursor.
- Legacy runs routes, models and supervisor behavior stay compatible.
"""
import http.client
import importlib.util
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.workflow.service import ApplicationService


def _load_05c_api_helpers():
    path = ROOT / "tests" / "api" / "test_r6_plan_compiler_api.py"
    spec = importlib.util.spec_from_file_location("_r6_05c_api_test_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H05 = _load_05c_api_helpers()
FX = H05.FX


def eng_node(nid, *, deps=(), depends_raw=None, cond=None, params=None, join=None):
    n = {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": params if params is not None else {"emit": {"tag": nid}},
    }
    if depends_raw is not None:
        n["depends_on"] = depends_raw
    elif deps:
        n["depends_on"] = list(deps)
    if cond is not None:
        n["condition"] = cond
    if join is not None:
        n["join"] = join
    return n


def external_node(nid, deps):
    return {
        "id": nid, "kind": "external", "depends_on": list(deps),
        "handoff": {"channel": "local_folder"},
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"receipt": {"type": "DatasetRevision"}}, "inputs": {},
    }


class DurableEngineApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self._cleanup)
        self.pid = self.svc.create_project("eng-a", "translation")["id"]
        self.other_pid = self.svc.create_project("eng-b", "translation")["id"]

        def forbidden(*args, **kwargs):
            raise AssertionError("06A dispatch/run must never probe GPU environments or legacy preflight")

        self.svc.environment_probe = forbidden
        self.svc.plan_preflight = forbidden
        self.svc.environments.probe = forbidden
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))
        self.base = f"/api/v1/projects/{self.pid}"

    def _cleanup(self):
        self.svc.stop_run_supervisor(timeout=15.0)
        self.svc.close()

    def _pin_custom_plan(self, nodes, template_id="api-eng-dag", request_key_suffix="1"):
        t = TemplateRevision(
            project_id=self.pid, template_id=template_id, revision=1, title="API Eng DAG",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes,
            parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        r_save_tpl = self.client.post(f"{self.base}/templates", json=t.to_dict())
        # Fall back to service-level save if HTTP templates route uses versioned path.
        if r_save_tpl.status_code not in (200, 201):
            self.svc.template_save(self.pid, t.to_dict())
        r_prev = self.client.post(self.base + "/plans/preview", json={
            "bindings": {"template": t.to_dict()}, "overrides": {}})
        self.assertEqual(r_prev.status_code, 200, r_prev.text)
        prev = r_prev.json()
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        r_pin = self.client.post(self.base + "/plans", json={
            "bindings": {"template": t.to_dict()}, "overrides": {}, "preview_digest": pdg})
        self.assertEqual(r_pin.status_code, 200, r_pin.text)
        r_conf = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "cf-" + template_id + "-" + request_key_suffix})
        self.assertEqual(r_conf.status_code, 200, r_conf.text)
        cid = r_conf.json()["confirmation_id"]
        return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
                "confirmation_id": cid, "template": t.to_dict()}

    def _hold(self, info, key):
        r = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        self.assertEqual(r.status_code, 202, r.text)
        body = r.json()
        self.assertEqual(body["state"], "HOLD")
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIs(body["autostart"], False)
        return body

    def _wait_run(self, rid, states, timeout=40.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            r = self.client.get(f"{self.base}/runs/{rid}")
            self.assertEqual(r.status_code, 200, r.text)
            last = r.json()
            if last["state"] in states:
                return last
            time.sleep(0.05)
        raise AssertionError(f"run {rid} did not reach {states}; last state={last and last.get('state')}")

    def test_hold_default_no_autostart_and_explicit_dispatch_idempotency(self):
        nodes = [eng_node("root"), eng_node("leaf", deps=["root"])]
        info = self._pin_custom_plan(nodes, "api-hold-dispatch")
        hold = self._hold(info, "rk-double")
        self.assertEqual(hold["state"], "HOLD")
        # HOLD creates zero legacy runs rows (not dispatched yet).
        legacy_list = self.client.get(self.base + "/runs").json()
        self.assertEqual([x for x in legacy_list if x["id"] == hold["run_id"]], [])

        disp_url = f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch"
        # Unconfirmed dispatch rejected.
        r_un = self.client.post(disp_url, json={"confirmed": False})
        self.assertEqual(r_un.status_code, 409, r_un.text)
        r_str = self.client.post(disp_url, json={"confirmed": "true"})
        self.assertEqual(r_str.status_code, 422)
        r_extra = self.client.post(disp_url, json={"confirmed": True, "command": "python train.py"})
        self.assertEqual(r_extra.status_code, 422)
        r_mode = self.client.post(disp_url, json={"confirmed": True, "execution_mode": "gpu_training"})
        self.assertEqual(r_mode.status_code, 409)
        r_hb = self.client.post(disp_url, json={"confirmed": True,
                                               "handler_bindings": {"root": "evil.module:fn"}})
        self.assertEqual(r_hb.status_code, 400)

        d1 = self.client.post(disp_url, json={"confirmed": True, "background": False})
        self.assertEqual(d1.status_code, 202, d1.text)
        b1 = d1.json()
        self.assertEqual(b1["run_id"], hold["run_id"], "dispatched run keeps HOLD run_id deep link")
        self.assertEqual(b1["plan_digest"], info["plan_digest"])
        self.assertIs(b1["replayed"], False)
        self.assertEqual(b1["state"], "QUEUED")
        self.assertIs(b1["training_authorized"], False)

        # Double-click same key returns identical run with zero new events.
        d2 = self.client.post(disp_url, json={"confirmed": True, "background": False})
        self.assertEqual(d2.status_code, 202)
        b2 = d2.json()
        self.assertEqual(b2["run_id"], b1["run_id"])
        self.assertIs(b2["replayed"], True)
        self.assertEqual(len(b2["events"]), len(b1["events"]))

        # Concurrent double-click on another intent -> one run, all callers succeed.
        hold_c = self._hold(info, "rk-concurrent-disp")
        disp_c = f"{self.base}/plans/{info['plan_id']}/runs/{hold_c['run_id']}/dispatch"
        results, errors = [], []

        def hit():
            try:
                resp = self.client.post(disp_c, json={"confirmed": True, "background": False})
                if resp.status_code != 202:
                    errors.append(resp.text)
                else:
                    results.append(resp.json())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=hit) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(15)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        self.assertEqual(len({x["run_id"] for x in results}), 1)
        self.assertEqual(sum(1 for x in results if x["replayed"] is False), 1)

        # Key conflict: same request_key reused for another plan -> 409.
        info2 = self._pin_custom_plan([eng_node("other_root")], "api-other-plan", "2")
        r_key_conf = self.client.post(f"{self.base}/plans/{info2['plan_id']}/runs", json={
            "plan_digest": info2["plan_digest"], "preflight_digest": info2["preflight_digest"],
            "confirmed": True, "request_key": "rk-double",
            "confirmation_id": info2["confirmation_id"]})
        self.assertEqual(r_key_conf.status_code, 409)
        self.assertIn("IDEMPOTENCY_KEY_CONFLICT", r_key_conf.json().get("reasons", []))

        # Direct plan dispatch endpoint: same key + same content replays, different facts conflicts.
        dd1 = self.client.post(f"{self.base}/plans/{info['plan_id']}/dispatch", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmation_id": info["confirmation_id"], "confirmed": True,
            "request_key": "rk-direct-1", "facts": {"signal": {"a": 1}}})
        self.assertEqual(dd1.status_code, 202, dd1.text)
        dd2 = self.client.post(f"{self.base}/plans/{info['plan_id']}/dispatch", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmation_id": info["confirmation_id"], "confirmed": True,
            "request_key": "rk-direct-1", "facts": {"signal": {"a": 1}}})
        self.assertEqual(dd2.status_code, 202)
        self.assertEqual(dd2.json()["run_id"], dd1.json()["run_id"])
        self.assertIs(dd2.json()["replayed"], True)
        dd_conf = self.client.post(f"{self.base}/plans/{info['plan_id']}/dispatch", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmation_id": info["confirmation_id"], "confirmed": True,
            "request_key": "rk-direct-1", "facts": {"signal": {"a": 2}}})
        self.assertEqual(dd_conf.status_code, 409)
        self.assertIn("IDEMPOTENCY_KEY_CONFLICT", dd_conf.json().get("reasons", []))

        # Cross-project isolation on dispatch and run reads.
        r_cross = self.client.post(
            f"/api/v1/projects/{self.other_pid}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch",
            json={"confirmed": True})
        self.assertEqual(r_cross.status_code, 404, r_cross.text)
        self.assertEqual(
            self.client.get(f"/api/v1/projects/{self.other_pid}/runs/{b1['run_id']}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/api/v1/projects/{self.other_pid}/runs/{b1['run_id']}/tasks/root").status_code,
            404)

    def test_revoked_confirmation_blocks_dispatch_and_replay(self):
        info = self._pin_custom_plan([eng_node("x")], "api-revoke-conf")
        hold = self._hold(info, "rk-revoke-d")
        store = self.svc.__dict__["_r6_05c_plan_authority"]
        store.revoke_confirmation(self.pid, info["confirmation_id"], actor="HUMAN",
                                  reason="user revoked before 06A dispatch")
        disp_url = f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch"
        r1 = self.client.post(disp_url, json={"confirmed": True})
        self.assertEqual(r1.status_code, 409)
        self.assertIn("CONFIRMATION_REQUIRED", r1.json().get("reasons", []))
        self.assertIsNone(self.svc.store.dag_run(hold["run_id"], required=False),
                          "refused dispatch creates no Run")

        # Re-confirm with new request_key -> new confirmation_id -> intent needs new key or matching.
        r_new = self.client.post(f"{self.base}/plans/{info['plan_id']}/confirm", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": "cf-after-revoke"})
        self.assertEqual(r_new.status_code, 200)
        cid2 = r_new.json()["confirmation_id"]
        # Old HOLD intent is still bound to revoked confirmation_id -> direct dispatch with new
        # request_key and cid2 creates a fresh HOLD intent and dispatches it.
        r2 = self.client.post(f"{self.base}/plans/{info['plan_id']}/dispatch", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmation_id": cid2, "confirmed": True, "request_key": "rk-after-revoke-new"})
        self.assertEqual(r2.status_code, 202, r2.text)

    def test_live_fit_revocation_blocks_lora_hold_dispatch_and_no_auto_training(self):
        # Full LoRA fixture seed (05C) -> READY plan with training.lora_sft node.
        self.svc._r6_05c_clock = lambda: 1005.0
        fx = H05._seed_service(self.svc, self.root, self.pid, now=1000.0, ttl=60.0)
        t = fx["bindings"]["template"]
        b = fx["bindings"]
        ov = {"seed": 0, "rank": 16, "backend": "transformers_trl"}
        r_prev = self.client.post(self.base + "/plans/preview", json={"bindings": b, "overrides": ov})
        self.assertEqual(r_prev.status_code, 200, r_prev.text)
        prev = r_prev.json()
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        self.assertEqual(self.client.post(self.base + "/plans", json={
            "bindings": b, "overrides": ov, "preview_digest": pdg}).status_code, 200)
        conf = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True}).json()
        cid = conf["confirmation_id"]

        hold = self._hold({"plan_id": plan_id, "plan_digest": pdg,
                           "preflight_digest": pfdg, "confirmation_id": cid}, "lora-hold-1")

        # Case A: live FIT revoked AFTER HOLD intent created -> explicit dispatch must refuse!
        fx["fit"].admitted = False
        r_rev = self.client.post(f"{self.base}/plans/{plan_id}/runs/{hold['run_id']}/dispatch",
                                 json={"confirmed": True})
        self.assertEqual(r_rev.status_code, 409, r_rev.text)
        self.assertTrue(any("FIT" in x for x in r_rev.json().get("reasons", [])), r_rev.json())
        self.assertIsNone(self.svc.store.dag_run(hold["run_id"], required=False))

        # Case B (R6 delta P1-02): restore live FIT -> dispatch is REFUSED before any Run is
        # materialized because the mandatory training node has no handler in CPU engineering
        # mode. The plan never starts and never parks in NO_CPU_HANDLER; the refusal names
        # the node, the missing capability and how to resolve it.
        fx["fit"].admitted = True
        r_disp = self.client.post(f"{self.base}/plans/{plan_id}/runs/{hold['run_id']}/dispatch",
                                  json={"confirmed": True, "background": False})
        self.assertEqual(r_disp.status_code, 409, r_disp.text)
        self.assertEqual(r_disp.json()["code"], "EXECUTION_COVERAGE_INCOMPLETE")
        self.assertIn("train:training.lora_sft", r_disp.json()["reasons"])
        cov = r_disp.json()["execution_coverage"]
        self.assertEqual(cov["status"], "MISSING_IMPLEMENTATION")
        self.assertIs(cov["startable"], False)
        self.assertEqual([m["node_id"] for m in cov["missing"]], ["train"])
        self.assertTrue(cov["missing"][0]["resolution"][0])
        self.assertIsNone(self.svc.store.dag_run(hold["run_id"], required=False),
                          "refused dispatch materializes no DAG run")
        with self.assertRaises(KeyError):
            self.svc.store.run(hold["run_id"])

        with self.svc.store._db() as db:
            gpu_leases = db.execute("SELECT COUNT(*) FROM device_leases WHERE resource_kind='gpu'").fetchone()[0]
            gpu_jobs = db.execute("SELECT COUNT(*) FROM job_queue WHERE kind='gpu'").fetchone()[0]
        self.assertEqual(gpu_leases, 0, "zero GPU leases allocated by default CPU engineering mode")
        self.assertEqual(gpu_jobs, 0, "zero GPU jobs enqueued by default CPU engineering mode")

    def test_run_read_models_redact_secrets_in_outputs_receipts_and_attempt_errors(self):
        # Delta review follow-up (06B): worker-produced outputs, stage receipts and attempt
        # error strings are server-facing text too, while token-count counters stay numeric.
        from xmodel_ext.workflow import service as service_mod
        nodes = [eng_node("s", params={"emit": {"tag": "s", "note": "token=supersecret123 password=hunter2",
                                                 "max_tokens": 512, "tokens_used": 7}})]
        info = self._pin_custom_plan(nodes, "api-redact-outputs")
        hold = self._hold(info, "rk-redact")
        disp_url = f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch"
        r = self.client.post(disp_url, json={"confirmed": True, "background": True})
        self.assertEqual(r.status_code, 202, r.text)
        done = self._wait_run(hold["run_id"], ("COMPLETE", "FAILED"))
        self.assertEqual(done["state"], "COMPLETE", done.get("detail"))
        rid = hold["run_id"]
        for path in (f"/runs/{rid}", f"/runs/{rid}/tasks/s", f"/runs/{rid}/logs"):
            resp = self.client.get(self.base + path, params={"limit": 200})
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertNotIn("supersecret123", resp.text, path)
            self.assertNotIn("hunter2", resp.text, path)
        run = self.client.get(self.base + f"/runs/{rid}").json()
        task = next(t for t in run["tasks"] if t["task_id"] == "s")
        emitted = task["outputs"]
        self.assertEqual(emitted["max_tokens"], 512)
        self.assertEqual(emitted["tokens_used"], 7)
        self.assertEqual(emitted["note"], "token=***REDACTED*** password=***REDACTED***")
        self.assertEqual(task["output"]["outputs"]["note"], emitted["note"])
        receipt_text = json.dumps(run["stages"][0]["receipt"], ensure_ascii=False)
        self.assertNotIn("supersecret123", receipt_text)
        self.assertIn('"max_tokens": 512', receipt_text)
        detail = self.client.get(self.base + f"/runs/{rid}/tasks/s").json()
        self.assertEqual(detail["output"]["outputs"]["note"], emitted["note"])
        self.assertEqual(detail["task"]["output"]["outputs"]["note"], emitted["note"])
        self.assertEqual(detail["parameters"]["emit"]["note"], emitted["note"])
        self.assertEqual(detail["node"]["parameters"]["emit"]["note"], emitted["note"])
        self.assertTrue(detail["attempts"] and detail["attempts"][0]["error_detail"] is None)
        base = {"attempt_id": "a1", "attempt": 1, "task_id": "s", "status": "FAILED", "worker_generation": 1,
                "lease_generation": 1, "resource_kind": "cpu", "input_digest": None, "output_digest": None,
                "receipt_digest": None, "artifact_path": None, "error_type": "DagTaskFailed",
                "started_at": 1.0, "finished_at": 2.0, "expires_at": None}
        brief = service_mod._redact_dag_detail(service_mod._dag_attempt_brief(
            {**base, "error_detail": "RuntimeError: hf_token=supersecret123"}))
        self.assertEqual(brief["error_detail"], "RuntimeError: hf_token=***REDACTED***")

    def test_task_detail_redacts_handoff_payloads_while_trusted_read_keeps_real_values(self):
        # Delta-4 review (06B P2): the handoff row's payload carriers (worker return
        # outputs, external preview payload) are execution-produced text and are redacted
        # like outputs/events; ids, digests and the cursor are protocol values served verbatim.
        # Delta-4 follow-up (08A regression): a trusted in-process reader must still get the
        # real emitted values -- redacting whole "token"-named counters had broken scoring.
        from xmodel_ext.evaluation.independent import get_independent_evaluation_service
        nodes = [external_node("ext", ())]
        info = self._pin_custom_plan(nodes, "api-redact-handoff")
        hold = self._hold(info, "rk-redact-handoff")
        rid = hold["run_id"]
        r = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs/{rid}/dispatch",
                             json={"confirmed": True, "background": True})
        self.assertEqual(r.status_code, 202, r.text)
        parked = self._wait_run(rid, {"WAITING_EXTERNAL"})
        self.assertEqual(next(t for t in parked["tasks"] if t["task_id"] == "ext")["status"],
                         "WAITING_EXTERNAL")
        mdg = digest({"external-manifest": "redact"})
        payload = {"predictions": [{"id": "r1", "text": "token=supersecret123 password=hunter2 visible-tail",
                                    "status": "ok", "generated_tokens": 11}],
                   "model_digest": "a" * 64}
        r_prev = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/preview",
            json={"manifest_digest": mdg, "mapping_revision": "v1", "payload": payload})
        self.assertEqual(r_prev.status_code, 200, r_prev.text)
        r_acc = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/accept",
            json={"manifest_digest": mdg, "mapping_revision": "v1", "payload": payload,
                  "background": False})
        self.assertEqual(r_acc.status_code, 200, r_acc.text)
        self.assertEqual(r_acc.json()["state"], "COMPLETE")

        served = self.client.get(f"{self.base}/runs/{rid}/tasks/ext")
        self.assertEqual(served.status_code, 200, served.text)
        self.assertNotIn("supersecret123", served.text)
        self.assertNotIn("hunter2", served.text)
        row = served.json()["handoffs"][-1]
        redacted_text = "token=***REDACTED*** password=***REDACTED*** visible-tail"
        self.assertEqual(row["return"]["predictions"][0]["text"], redacted_text)
        self.assertEqual(row["preview"]["payload"]["predictions"][0]["text"], redacted_text)
        # A counter whose key merely contains "token" is redacted whole unless it is one
        # of the client's safe token-count keys (generated_tokens is not one of them).
        self.assertEqual(row["return"]["predictions"][0]["generated_tokens"], "***REDACTED***")
        self.assertEqual(row["return"]["model_digest"], "a" * 64)

        raw = self.svc.dag_run_task_detail(self.pid, rid, "ext", redact=False)
        raw_row = raw["handoffs"][-1]
        for key in ("handoff_id", "task_id", "state", "channel", "preview_digest",
                    "manifest_digest", "return_digest", "cursor"):
            self.assertIn(key, raw_row, key)
            self.assertEqual(row[key], raw_row[key], key)
        self.assertEqual(raw_row["return"], payload)
        self.assertEqual(raw_row["preview"]["payload"], payload)
        self.assertEqual(raw["output"]["outputs"], payload)
        self.assertEqual(raw["task"]["output"]["outputs"], payload)
        # The standalone handoff-detail route serves the same redacted row (cursor intact).
        detail = self.client.get(f"{self.base}/dag-handoffs/{row['handoff_id']}")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertNotIn("supersecret123", detail.text)
        self.assertNotIn("hunter2", detail.text)
        self.assertEqual(detail.json()["return"]["predictions"][0]["text"], redacted_text)
        self.assertEqual(detail.json()["preview"]["payload"]["predictions"][0]["text"], redacted_text)
        self.assertEqual(detail.json()["cursor"], raw_row["cursor"])
        # The 08A node resolver is such a trusted reader: it sees the real counter and text.
        shared = get_independent_evaluation_service(self.svc)
        resolved = shared.node_resolver(self.pid, {"kind": "node_output", "run_id": rid, "task_id": "ext"})
        self.assertEqual(resolved["predictions"][0]["generated_tokens"], 11)
        self.assertEqual(resolved["predictions"][0]["text"], payload["predictions"][0]["text"])
        self.assertEqual(resolved["model_digest"], "a" * 64)

    def test_full_http_dag_branches_external_wait_actions_cursors_and_background_supervisor(self):
        nodes = [
            eng_node("a", params={"emit": {"branch": "a", "value": 10}}),
            eng_node("b", depends_raw=[{"node": "a", "conditional": True}],
                     cond={"fact": "signal.run_b", "op": "eq", "value": True},
                     join="success_or_explicit_policy_skip", params={"emit": {"branch": "b"}}),
            eng_node("join", depends_raw=["a", {"node": "b", "conditional": True}],
                     join="success_or_explicit_policy_skip", params={"tag": "join"}),
            external_node("ext", ["a"]),
        ]
        info = self._pin_custom_plan(nodes, "api-full-dag")
        hold = self._hold(info, "rk-full-dag")

        # Background supervisor via HTTP: run proceeds to external wait with branch join done.
        r_disp = self.client.post(
            f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch",
            json={"confirmed": True, "background": True, "facts": {"signal": {"run_b": False}}})
        self.assertEqual(r_disp.status_code, 202, r_disp.text)
        rid = hold["run_id"]
        parked = self._wait_run(rid, {"WAITING_EXTERNAL"})
        tmap = {t["task_id"]: t for t in parked["tasks"]}
        self.assertEqual(tmap["a"]["status"], "SUCCEEDED")
        self.assertEqual(tmap["b"]["status"], "SKIPPED")
        self.assertIs(tmap["b"]["policy_skip"], True)
        self.assertEqual(tmap["join"]["status"], "SUCCEEDED")
        self.assertEqual(tmap["ext"]["status"], "WAITING_EXTERNAL")
        self.assertIn("resume", parked["available_actions"])
        self.assertIn("cancel", parked["available_actions"])
        self.assertIs(parked["training_authorized"], False)
        self.assertIs(parked["autostart"], False)

        # Logs/events cursor pagination (after + limit) with no duplicates.
        seen_seq = []
        cursor = 0
        for _ in range(50):
            r = self.client.get(f"{self.base}/runs/{rid}/logs",
                                params={"after": cursor, "limit": 3})
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            for item in body["items"]:
                seen_seq.append(item["sequence"])
            cursor = body["next"]
            if not body["has_more"]:
                break
        self.assertEqual(seen_seq, sorted(set(seen_seq)))
        self.assertEqual(len(seen_seq), len(parked["events"]))
        self.assertGreater(len(seen_seq), 6)

        # Redaction check on logs endpoint.
        with self.svc.store._tx() as db:
            self.svc.store._event(db, rid, "AUDIT_NOTE", {
                "task_id": "ext", "password": "hunter2-secret", "api_key": "sk-test-123",
                "note": "visible"})
        r_logs = self.client.get(f"{self.base}/runs/{rid}/logs", params={"limit": 200})
        text = r_logs.text
        self.assertNotIn("hunter2-secret", text)
        self.assertNotIn("sk-test-123", text)
        audit_ev = [e for e in r_logs.json()["events"] if e["kind"] == "AUDIT_NOTE"][-1]
        self.assertEqual(audit_ev["detail"]["password"], "***REDACTED***")
        self.assertEqual(audit_ev["detail"]["note"], "visible")

        # Independent review (R4 06B P2): secrets embedded in VALUES under innocuous keys
        # (key=value, vendor prefixes, Bearer, URL userinfo, PEM) are redacted by the
        # server itself, on every endpoint that returns run events or task nodes.
        gh_token, aws_key = "ghp_" + "z" * 20, "AKIA" + "Q" * 16
        embedded = ("token=supersecret123 api_key=abcd1234 Authorization: Bearer QmVhcmVyLXNlY3JldA"
                    " https://deploy:pwned-pass@host.invalid/repo sk-live-abcdefghijklmnop"
                    " " + gh_token + " " + aws_key +
                    " -----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY----- tail-note")
        with self.svc.store._tx() as db:
            self.svc.store._event(db, rid, "AUDIT_NOTE", {"task_id": "ext", "text": embedded,
                                                          "rows": [{"nested": "password: 'quoted-secret'"}]})
        for path in (f"/runs/{rid}/logs", f"/runs/{rid}/tasks/ext", f"/runs/{rid}"):
            response = self.client.get(self.base + path, params={"limit": 200})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.text
            for leaked in ("supersecret123", "abcd1234", "QmVhcmVyLXNlY3JldA", "pwned-pass",
                           "sk-live-abcdefghijklmnop", gh_token, aws_key,
                           "MIIabc", "quoted-secret"):
                self.assertNotIn(leaked, body, f"{leaked!r} leaked via {path}")
            self.assertIn("tail-note", body)
        logs_again = self.client.get(f"{self.base}/runs/{rid}/logs", params={"limit": 200}).json()
        embedded_ev = [e for e in logs_again["events"] if e["kind"] == "AUDIT_NOTE"][-1]
        self.assertEqual(embedded_ev["detail"]["rows"][0]["nested"], "password: \"***REDACTED***\"")
        self.assertIn("token=***REDACTED***", embedded_ev["detail"]["text"])
        self.assertNotIn("***REDACTED***\"***REDACTED***\"", embedded_ev["detail"]["text"],
                         "redaction must be idempotent and leave no half-stripped quotes")

        # Task detail with attempt filter and event pagination.
        r_task = self.client.get(f"{self.base}/runs/{rid}/tasks/ext")
        self.assertEqual(r_task.status_code, 200)
        td = r_task.json()
        self.assertEqual(td["status"], "WAITING_EXTERNAL")
        self.assertEqual(td["upstream"], ["a"])
        self.assertIn("handoffs", td)
        # Accept missing preview -> 409 HANDOFF_PREVIEW_REQUIRED.
        mdg = digest({"external-manifest": 1})
        payload = {"external_ref": "folder-123", "count": 42}
        r_no_prev = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/preview", json={})
        self.assertEqual(r_no_prev.status_code, 422)  # manifest_digest required

        r_prev_h = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/preview",
            json={"manifest_digest": mdg, "mapping_revision": "v1", "payload": payload})
        self.assertEqual(r_prev_h.status_code, 200, r_prev_h.text)
        prev_h = r_prev_h.json()
        self.assertEqual(prev_h["state"], "PENDING")
        # Preview idempotent replay.
        r_prev_h2 = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/preview",
            json={"manifest_digest": mdg, "mapping_revision": "v1", "payload": payload})
        self.assertTrue(r_prev_h2.json()["replayed"])

        # Accept without preview_digest (recomputed from same manifest+payload) also matches.
        r_acc = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/accept",
            json={"manifest_digest": mdg, "mapping_revision": "v1", "payload": payload,
                  "background": False})
        self.assertEqual(r_acc.status_code, 200, r_acc.text)
        acc_body = r_acc.json()
        self.assertEqual(acc_body["state"], "COMPLETE",
                         "accepting last non-settled task completes run atomically")
        self.assertEqual(acc_body["outcome"], "SUCCEEDED")
        self.assertEqual(acc_body["terminal"], True)
        self.assertEqual(acc_body["tasks"][-1]["status"] if acc_body["tasks"][-1]["task_id"] == "ext"
                         else next(t for t in acc_body["tasks"] if t["task_id"] == "ext")["status"],
                         "SUCCEEDED")
        complete_evs = [e for e in acc_body["events"] if e["kind"] == "COMPLETE"]
        self.assertEqual(len(complete_evs), 1)
        self.assertTrue(complete_evs[0]["detail"].get("native_terminal_digest"))
        self.assertEqual(acc_body["events"][-1]["kind"], "COMPLETE")

        # Duplicate accept and conflicting accept after COMPLETE.
        r_dup = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/accept",
            json={"preview_digest": prev_h["preview_digest"], "background": False})
        self.assertEqual(r_dup.status_code, 200)
        self.assertTrue(r_dup.json()["duplicate"])
        self.assertEqual(r_dup.json()["state"], "COMPLETE")
        r_conf_dup = self.client.post(
            f"{self.base}/runs/{rid}/tasks/ext/handoff/accept",
            json={"preview_digest": prev_h["preview_digest"], "payload": {"evil": True},
                  "background": False})
        self.assertEqual(r_conf_dup.status_code, 409)

        # Cross-project handoff endpoints 404.
        self.assertEqual(self.client.post(
            f"/api/v1/projects/{self.other_pid}/runs/{rid}/tasks/ext/handoff/preview",
            json={"manifest_digest": mdg}).status_code, 404)
        self.assertEqual(self.client.get(
            f"/api/v1/projects/{self.other_pid}/dag-handoffs/{prev_h['handoff_id']}").status_code, 404)

    def test_actions_generation_cas_pause_resume_retry_and_deep_links(self):
        nodes = [eng_node("t1", params={"emit": {"v": 1}}), eng_node("t2", deps=["t1"])]
        info = self._pin_custom_plan(nodes, "api-actions-plan")
        # Dispatch 3 runs via background=False for action CAS tests.
        runs = []
        for i in range(3):
            hold = self._hold(info, f"rk-action-{i}")
            r = self.client.post(
                f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch",
                json={"confirmed": True, "background": False})
            self.assertEqual(r.status_code, 202, r.text)
            runs.append(r.json()["run_id"])

        r0, r1, r2 = runs
        # Pause queued r0 -> PAUSED; expected_generation mismatch -> 409.
        p = self.client.post(f"{self.base}/runs/{r0}/actions",
                             json={"action": "pause", "background": False})
        self.assertEqual(p.status_code, 200, p.text)
        self.assertEqual(p.json()["state"], "PAUSED")
        gen_after_pause = p.json()["generation"]
        bad = self.client.post(f"{self.base}/runs/{r0}/actions",
                               json={"action": "resume", "expected_generation": gen_after_pause + 99})
        self.assertEqual(bad.status_code, 409, bad.text)
        self.assertEqual(self.client.get(f"{self.base}/runs/{r0}").json()["state"], "PAUSED")
        res_ok = self.client.post(f"{self.base}/runs/{r0}/actions",
                                  json={"action": "resume", "expected_generation": gen_after_pause,
                                        "background": False})
        self.assertEqual(res_ok.status_code, 200)
        self.assertEqual(res_ok.json()["state"], "QUEUED")
        # Retry from QUEUED not allowed -> 409.
        r_bad_retry = self.client.post(f"{self.base}/runs/{r0}/actions",
                                       json={"action": "retry", "background": False})
        self.assertEqual(r_bad_retry.status_code, 409)

        # Cancel r0 via /actions with expected_generation CAS.
        cur_gen = self.client.get(f"{self.base}/runs/{r0}").json()["generation"]
        c0 = self.client.post(f"{self.base}/runs/{r0}/actions",
                              json={"action": "cancel", "expected_generation": cur_gen,
                                    "background": False})
        self.assertEqual(c0.json()["state"], "CANCELLED")
        # Retry CANCELLED r0 -> runs via background supervisor -> COMPLETE.
        rt = self.client.post(f"{self.base}/runs/{r0}/actions",
                              json={"action": "retry", "background": True})
        self.assertEqual(rt.status_code, 200)
        fin0 = self._wait_run(r0, {"COMPLETE"})
        self.assertEqual(fin0["outcome"], "SUCCEEDED")

        # Deep links & legacy routes work for DAG runs.
        self.assertEqual(self.client.get(f"/api/v1/runs/{r0}").json()["plan_digest"], info["plan_digest"])
        self.assertEqual(self.client.get(f"{self.base}/runs/{r0}").json()["state"], "COMPLETE")
        stg_id = fin0["tasks"][0]["task_id"]
        rs = self.client.get(f"/api/v1/runs/{r0}/stages/{stg_id}")
        self.assertEqual(rs.status_code, 200, rs.text)
        self.assertEqual(rs.json()["stage_id"], stg_id)
        self.assertEqual(self.client.get(f"{self.base}/runs/{r1}/tasks/nope").status_code, 404)
        # Task detail attempt filter on r0 t1 (only attempt 1 succeeded).
        td = self.client.get(f"{self.base}/runs/{r0}/tasks/t1", params={"attempt": 1}).json()
        self.assertEqual(len(td["attempts"]), 1)
        self.assertEqual(td["attempts"][0]["status"], "SUCCEEDED")

        # Plan runs list: identical created_at timestamps -> stable run_id DESC tie-break + cursor.
        original_clock = self.svc.store.clock
        self.svc.store.clock = lambda: 12345.0
        try:
            extra_ids = []
            for i in range(4):
                h = self._hold(info, f"rk-tie-{i}")
                rr = self.client.post(
                    f"{self.base}/plans/{info['plan_id']}/runs/{h['run_id']}/dispatch",
                    json={"confirmed": True, "background": False})
                self.assertEqual(rr.status_code, 202, rr.text)
                extra_ids.append(rr.json()["run_id"])
        finally:
            self.svc.store.clock = original_clock

        listed = []
        cur = None
        while True:
            params = {"limit": 2}
            if cur is not None:
                params["cursor"] = cur
            page = self.client.get(f"{self.base}/plans/{info['plan_id']}/runs", params=params).json()
            listed.extend(page["items"])
            if not page["next"]:
                break
            cur = page["next"]
        ids = [x["run_id"] for x in listed]
        self.assertEqual(len(ids), len(set(ids)), "no duplicate items across keyset pages")
        for extra in extra_ids:
            self.assertIn(extra, ids)
        # All tie-created items share created_at and are ordered run_id DESC relative to each other.
        tie_items = [x for x in listed if x["run_id"] in set(extra_ids)]
        tie_ids = [x["run_id"] for x in tie_items]
        self.assertEqual(tie_ids, sorted(tie_ids, reverse=True), tie_ids)

        # Legacy GET /runs list includes all without error and legacy submit route unchanged.
        all_runs = self.client.get(self.base + "/runs")
        self.assertEqual(all_runs.status_code, 200)
        self.assertIsInstance(all_runs.json(), list)

    def test_snapshot_expiry_after_hold_blocks_dispatch_live_recheck(self):
        self.svc._r6_05c_clock = lambda: 1005.0
        fx = H05._seed_service(self.svc, self.root, self.pid, now=1000.0, ttl=60.0)
        b, ov = fx["bindings"], {"seed": 0, "rank": 16, "backend": "transformers_trl"}
        prev = self.client.post(self.base + "/plans/preview", json={"bindings": b, "overrides": ov}).json()
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        self.assertEqual(self.client.post(self.base + "/plans", json={
            "bindings": b, "overrides": ov, "preview_digest": pdg}).status_code, 200)
        conf = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True}).json()
        hold = self._hold({"plan_id": plan_id, "plan_digest": pdg,
                           "preflight_digest": pfdg, "confirmation_id": conf["confirmation_id"]},
                          "lora-stale-hold")
        self.assertEqual(hold["state"], "HOLD")

        # Move clock past environment snapshot TTL (1000 + 60) while confirmation still valid.
        self.svc._r6_05c_clock = lambda: 1105.0
        r = self.client.post(f"{self.base}/plans/{plan_id}/runs/{hold['run_id']}/dispatch",
                             json={"confirmed": True})
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("SNAPSHOT_STALE", r.json().get("reasons", []), r.text)
        self.assertIsNone(self.svc.store.dag_run(hold["run_id"], required=False))

    def test_pause_running_worker_seals_cursor_releases_lease_and_resumes(self):
        nodes = [
            eng_node("p1", params={"wait_marker": "p1-go.txt", "emit": {"p": 1}}),
            eng_node("p2", deps=["p1"], params={"emit": {"p": 2}}),
        ]
        info = self._pin_custom_plan(nodes, "api-pause-running")
        hold = self._hold(info, "rk-pause-run")
        disp = self.client.post(
            f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch",
            json={"confirmed": True, "background": True})
        self.assertEqual(disp.status_code, 202, disp.text)
        rid = hold["run_id"]
        run_dir = self.svc.root / "runs" / rid
        deadline = time.monotonic() + 20.0
        while not (run_dir / "dag-waiting-p1-1.json").is_file() and time.monotonic() < deadline:
            time.sleep(0.03)
        self.assertTrue((run_dir / "dag-waiting-p1-1.json").is_file(), "p1 started and blocked")

        r_pause = self.client.post(f"{self.base}/runs/{rid}/actions",
                                   json={"action": "pause", "background": False})
        self.assertEqual(r_pause.status_code, 200, r_pause.text)
        paused = self._wait_run(rid, {"PAUSED"}, timeout=20.0)
        self.assertIsNone(paused["owner"])
        self.assertIsNone(paused["expires"])
        self.assertFalse(paused["pause_requested"])
        self.assertIsNotNone(paused["cursor"])
        self.assertIsNotNone(paused["cursor_digest"])
        self.assertIn("resume", paused["available_actions"])

        # Release marker and resume -> new attempt for interrupted task p1, run COMPLETE.
        (run_dir / "p1-go.txt").write_bytes(b"go")
        r_res = self.client.post(f"{self.base}/runs/{rid}/actions",
                                 json={"action": "resume", "background": True})
        self.assertEqual(r_res.status_code, 200, r_res.text)
        fin = self._wait_run(rid, {"COMPLETE"})
        atts_p1 = self.svc.store.dag_attempts(rid, task_id="p1")
        self.assertGreaterEqual(len(atts_p1), 2)
        self.assertEqual(atts_p1[-1]["status"], "SUCCEEDED")
        self.assertTrue(all(a["status"] != "SUCCEEDED" for a in atts_p1[:-1]),
                        "interrupted prior attempts are never marked SUCCEEDED retroactively")
        self.assertEqual(len(fin["stages"]), 2)

    def test_legacy_runs_compatible_and_side_table_migration_backup(self):
        # Legacy test_worker run through legacy preflight/submit/supervise APIs.
        pf = self.svc.run_plan_preflight(self.pid, kind="test_worker",
                                         _test_binding={"stage_steps": {"stage_a": 1, "stage_b": 2,
                                                                       "stage_c": 3},
                                                        "step_tokens": {"1": 5, "2": 6, "3": 7}})
        # _test_context stage_steps keys must match _TEST_STAGE_IDS (stage_a, stage_b, stage_c).
        sub = self.svc.submit_run(self.pid, "legacy-compat-1", expected_plan_digest=pf["plan_digest"],
                                  expected_preflight_digest=pf["preflight_digest"], confirmed=True,
                                  background=False)
        fin = self.svc.supervise_run(sub["run_id"])
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        http_view = self.client.get(f"{self.base}/runs/{sub['run_id']}").json()
        self.assertEqual(http_view["state"], "COMPLETE")
        self.assertEqual(http_view["kind"], "test_worker")
        self.assertIn("comparison", http_view)
        # Legacy list and 05C HOLD runs list are intact.

        # Migration backup test: remove 06A tables from a legacy DB copy, reopen -> .pre-r6-dag
        # snapshot written, legacy runs preserved.
        from xmodel_ext.workflow.state import StateStore
        db_path = self.svc.store.path
        import contextlib
        with contextlib.closing(sqlite3.connect(str(db_path))) as db:
            db.execute("PRAGMA foreign_keys=OFF")
            for tbl in ("external_handoffs", "task_attempts", "dag_tasks", "dag_runs"):
                db.execute(f"DROP TABLE IF EXISTS {tbl}")
            db.commit()
        backup = Path(str(db_path) + ".pre-r6-dag")
        if backup.exists():
            backup.unlink()
        st2 = StateStore(db_path)
        self.assertTrue(backup.exists(), "one-time pre-06A upgrade snapshot created")
        legacy_after = st2.run(sub["run_id"])
        self.assertEqual(legacy_after["state"], "COMPLETE")


class DurableEngineUvicornHttpTests(unittest.TestCase):
    def test_live_uvicorn_dispatch_and_background_completion(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        svc = ApplicationService(str(root / "app"), approved_roots=[str(root)])
        self.addCleanup(svc.close)
        pid = svc.create_project("uv-06a", "translation")["id"]
        t = TemplateRevision(
            project_id=pid, template_id="uv-eng", revision=1, title="UV Eng",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=[eng_node("u1"), eng_node("u2", deps=["u1"], params={"emit": {"ok": True}})],
            parameters={}, metadata={"task_type": "data"})
        svc.template_save(pid, t.to_dict())

        app = create_app(svc, allowed_hosts=("127.0.0.1",))
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                access_log=False, loop="asyncio")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 20.0
        while (not server.started or not getattr(server, "servers", None)) and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(server.started)
        port = server.servers[0].sockets[0].getsockname()[1]

        def req(method, path, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            try:
                headers = {"Content-Type": "application/json"} if body is not None else {}
                payload = json.dumps(body).encode("utf-8") if body is not None else None
                conn.request(method, path, body=payload, headers=headers)
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

        base = f"/api/v1/projects/{pid}"
        try:
            st, prev = req("POST", base + "/plans/preview", {"bindings": {"template": t.to_dict()}})
            self.assertEqual(st, 200, prev)
            pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
            plan_id = prev["plan"]["plan_id"]
            self.assertEqual(req("POST", base + "/plans", {
                "bindings": {"template": t.to_dict()}, "preview_digest": pdg})[0], 200)
            st, conf = req("POST", f"{base}/plans/{plan_id}/confirm", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
            self.assertEqual(st, 200, conf)
            cid = conf["confirmation_id"]
            st, disp = req("POST", f"{base}/plans/{plan_id}/dispatch", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": cid,
                "confirmed": True, "request_key": "uv-rk-1", "background": True})
            self.assertEqual(st, 202, disp)
            rid = disp["run_id"]
            deadline = time.time() + 30.0
            view = None
            while time.time() < deadline:
                st, view = req("GET", f"{base}/runs/{rid}")
                self.assertEqual(st, 200)
                if view["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
                    break
                time.sleep(0.05)
            self.assertEqual(view["state"], "COMPLETE", view.get("detail"))
            self.assertEqual({x["task_id"]: x["status"] for x in view["tasks"]},
                             {"u1": "SUCCEEDED", "u2": "SUCCEEDED"})
        finally:
            server.should_exit = True
            thread.join(timeout=20.0)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
