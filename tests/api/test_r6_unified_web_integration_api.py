"""R6 unified formal Web integration API tests (create_app real routes, no mocks).

Covers:
1. 08B CandidateModelsPanel backend mounted via create_app -> include_router(create_candidate_router),
   reusing ApplicationService._model_import_registry() and project-scoped fail-closed authorization.
2. 07C three read-only resource-eta / monitor / estimate routes backed by recovery.py collectors
   over the real StateStore / DeviceLeaseManager (read-only DB digest proof; cold 0-sample UNKNOWN;
   cross-project and unknown project/job -> 404; pure estimate -> exact Python parity).
3. Stock 03B `/handoffs/accept` server-side 06E TTL (DRAFT_EXPIRED), `06E:` label-binding and
   project ownership gate (cannot be bypassed by calling stock HTTP directly), while preserving
   pure 03B handoff accept and idempotent replay compatibility.

Usage:
  .venv/Scripts/python.exe -m unittest tests.api.test_r6_unified_web_integration_api -v
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.contracts.template_graph import TemplateRevision  # noqa: E402
from xmodel_ext.workflow.data_factory import (  # noqa: E402
    GenerationReturnBridge,
    GenerationReturnError,
    generation_exchange_dag_nodes,
    normalize_generation_plan,
)
from xmodel_ext.workflow.leases import DeviceLeaseManager  # noqa: E402
from xmodel_ext.workflow.recovery import estimate_resource_eta  # noqa: E402
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wf_fixtures = _load_module("r6_06e_wf_fixtures_integ", ROOT / "tests" / "workflow" / "test_r6_generation_return.py")
r6_07c_fixtures = _load_module("r6_07c_wf_fixtures_integ", ROOT / "tests" / "workflow" / "test_r6_resource_eta.py")

GIB = 1024 ** 3
GPU_A = "GPU-INT-AAAA-1111"
GPU_B = "GPU-INT-BBBB-2222"


class CandidateCreateAppMountTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_candidate_router_mounted_in_create_app_reuses_registry_and_scopes_project(self):
        svc = ApplicationService(self.root / "state-a")
        p1 = svc.create_project("候选项目甲", "translation")["id"]
        p2 = svc.create_project("候选项目乙", "translation")["id"]
        app1 = create_app(svc)
        app2 = create_app(svc)
        self.assertIsNot(app1, app2)
        c1 = TestClient(app1, base_url="http://127.0.0.1")
        c2 = TestClient(app2, base_url="http://127.0.0.1")

        cs = svc.__dict__["_candidate_model_service_08b"]
        self.assertIs(cs.registry, svc._model_import_registry())
        self.assertEqual(Path(cs.registry.db_path).name, "model-imports.sqlite3")

        r = c1.get(f"/api/v1/projects/{p1}/candidate-models")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["project_id"], p1)
        self.assertIsInstance(body["items"], list)
        self.assertIn("adoption", body)
        self.assertIn("recent_runs", body)
        self.assertIn("boundaries", body)

        r2 = c2.get(f"/api/v1/projects/{p1}/candidate-models")
        self.assertEqual(r2.status_code, 200, r2.text)

        rr = c1.get(f"/api/v1/projects/{p1}/candidate-models/transform-runs")
        self.assertEqual(rr.status_code, 200, rr.text)
        self.assertEqual(rr.json(), {"items": []})

        # Unknown project and cross-project model detail -> 404 (fail-closed).
        ru = c1.get("/api/v1/projects/nonexistent-project/candidate-models")
        self.assertEqual(ru.status_code, 404)
        self.assertEqual(ru.json()["detail"]["code"], "PROJECT_FORBIDDEN")
        rc = c1.get(f"/api/v1/projects/{p2}/candidate-models/nonexistent-model")
        self.assertEqual(rc.status_code, 404)

        # Invalid transform / unsupported field -> structured 400 with detail.code (not 500).
        rb = c1.post(f"/api/v1/projects/{p1}/candidate-models/transform",
                     json={"candidate": {}, "transform": "NOPE", "unexpected": 1})
        self.assertEqual(rb.status_code, 400, rb.text)
        self.assertEqual(rb.json()["detail"]["code"], "UNSUPPORTED_REQUEST_FIELD")
        rb2 = c1.post(f"/api/v1/projects/{p1}/candidate-models/transform",
                      json={"candidate": {"kind": "model"}, "transform": "NOPE"})
        self.assertEqual(rb2.status_code, 400, rb2.text)
        self.assertIn("code", rb2.json()["detail"])

        # 02B/02A model list route still works alongside candidate-models namespace.
        rm = c1.get(f"/api/v1/projects/{p1}/models")
        self.assertEqual(rm.status_code, 200)
        self.assertIn("items", rm.json())

    def test_candidate_output_root_lands_in_approved_roots_when_state_root_outside(self):
        approved = self.root / "approved"
        approved.mkdir()
        svc = ApplicationService(self.root / "elsewhere" / "state", approved_roots=[str(approved)])
        pid = svc.create_project("P", "translation")["id"]
        c = TestClient(create_app(svc), base_url="http://127.0.0.1")
        cs = svc.__dict__["_candidate_model_service_08b"]
        self.assertTrue(cs.output_root.is_relative_to(approved.resolve()))
        r = c.get(f"/api/v1/projects/{pid}/candidate-models")
        self.assertEqual(r.status_code, 200, r.text)


class ResourceEtaRoutesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(self.root / "state", approved_roots=[str(self.root)])
        self.p1 = self.svc.create_project("资源项目甲", "translation")["id"]
        self.p2 = self.svc.create_project("资源项目乙", "translation")["id"]
        # Setup manager with in-memory FakeInspector to create real 07B queue/lease rows.
        # HTTP routes use service.store.leases (pure DB reads; never call inspector).
        self.mgr = DeviceLeaseManager(
            self.svc.store, inspector=r6_07c_fixtures.FakeInspector(), clock=time.time,
            server_timezone="UTC")
        self.mgr.enqueue("job-cold-p1", self.p1, kind="gpu", device_uuid=GPU_A, confirmed=True)
        self.mgr.enqueue("job-other-p2", self.p2, kind="gpu", device_uuid=GPU_A, confirmed=True)
        self.mgr.enqueue("job-run-p1", self.p1, kind="gpu", device_uuid=GPU_B, confirmed=True,
                         metadata={"activity": "training", "dtype": "float16", "max_length": 128,
                                   "micro_batch_size": 2, "total_units": 100000})
        self.mgr.acquire("job-run-p1", owner="w-run", approve_gpu=True, ttl_seconds=300)
        self.c = TestClient(create_app(self.svc), base_url="http://127.0.0.1")

    def tearDown(self):
        try:
            self.svc.close()
        except Exception:
            pass

    def db_digest(self):
        with closing(sqlite3.connect(self.svc.store.path)) as db:
            text = "\n".join(db.iterdump())
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def test_job_resource_eta_real_telemetry_unknown_cold_isolation_and_readonly(self):
        before = self.db_digest()
        b1 = f"/api/v1/projects/{self.p1}"
        r = self.c.get(f"{b1}/jobs/job-cold-p1/resource-eta")
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        self.assertEqual(out["scope"], "XMODEL_R6_07C_RESOURCE_ETA_V1")
        self.assertEqual(out["schema_version"], 1)
        self.assertEqual(out["job"]["project_id"], self.p1)
        self.assertEqual(out["job_state"], "QUEUED")
        self.assertEqual(out["eta"]["status"], "UNKNOWN")
        self.assertIsNone(out["eta"]["low_seconds"])
        self.assertIsNone(out["eta"]["high_seconds"])
        self.assertIsNone(out["eta"]["point_seconds"])
        self.assertIn("INSUFFICIENT_SAMPLES", out["eta"]["reason_codes"])
        for flag in ("runnable", "training_authorized", "gpu_allocated", "queue_mutated"):
            self.assertFalse(out[flag], flag)

        # RUNNING with zero window samples still UNKNOWN (never fabricates throughput/ETA).
        rr = self.c.get(f"{b1}/jobs/job-run-p1/resource-eta")
        self.assertEqual(rr.status_code, 200, rr.text)
        rout = rr.json()
        self.assertEqual(rout["job_state"], "RUNNING")
        self.assertEqual(rout["eta"]["status"], "UNKNOWN")
        self.assertIsNone(rout["observed"]["throughput"])

        # Cross-project job IDs and unknown project/job -> 404 (no existence leak).
        self.assertEqual(self.c.get(f"{b1}/jobs/job-other-p2/resource-eta").status_code, 404)
        self.assertEqual(self.c.get(f"/api/v1/projects/{self.p2}/jobs/job-cold-p1/resource-eta").status_code, 404)
        self.assertEqual(self.c.get(f"{b1}/jobs/no-such-job/resource-eta").status_code, 404)
        self.assertEqual(self.c.get("/api/v1/projects/nope/jobs/job-cold-p1/resource-eta").status_code, 404)
        after = self.db_digest()
        self.assertEqual(before, after, "read-only resource-eta route mutated SQLite store")

    def test_device_monitor_route_real_store_and_404(self):
        b1 = f"/api/v1/projects/{self.p1}"
        r = self.c.get(f"{b1}/resource-devices/{GPU_A}/monitor")
        self.assertEqual(r.status_code, 200, r.text)
        m = r.json()
        self.assertEqual(m["scope"], "XMODEL_R6_07C_DEVICE_RESOURCE_MONITOR_V1")
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["project_id"], self.p1)
        self.assertIsInstance(m["idle"]["idle_reason_label"], str)
        self.assertTrue(m["idle"]["idle_reason_label"])
        self.assertIsInstance(m["jobs"], list)
        self.assertIsInstance(m["queue_summary"]["total_items"], int)
        for item in m["jobs"]:
            self.assertIn(item["job"]["project_id"], (self.p1, self.p2))
            self.assertIn(item["eta"]["status"], ("KNOWN", "UNKNOWN"))
        self.assertEqual(self.c.get(f"/api/v1/projects/nope/resource-devices/{GPU_A}/monitor").status_code, 404)

    def test_estimate_route_pure_matches_python_and_rejects_cross_project(self):
        now = time.time()
        samples = []
        for i in range(4):
            units = 1024
            active = 2.0 + 0.2 * i
            samples.append({
                "sample_id": f"s{i}", "activity": "training", "hardware": "Tesla V100S",
                "dtype": "float16", "input_length": 128, "batch_size": 2, "unit": "tokens",
                "units": units, "active_seconds": active, "observed_at": now - 5 + i,
                "lease_generation": 1, "completed_units": 1000 + i * 100,
            })
        tel = {
            "now": now,
            "job": {"job_id": "pure-1", "state": "RUNNING", "lease_generation": 1, "attempt": 1,
                    "created_at": now - 60, "started_at": now - 50, "heartbeat_at": now - 1,
                    "expires_at": now + 60},
            "hardware": {"name": "Tesla V100S"},
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "unit": "tokens", "total_units": 10000, "completed_units": 2000,
                        "progress_observed_at": now - 1},
            "samples": samples,
        }
        r = self.c.post(f"/api/v1/projects/{self.p1}/resource-eta/estimate", json=tel)
        self.assertEqual(r.status_code, 200, r.text)
        got = r.json()
        tel_stamped = json.loads(json.dumps(tel))
        tel_stamped["job"]["project_id"] = self.p1
        expected = estimate_resource_eta(tel_stamped)
        self.assertEqual(got["eta"]["status"], expected["eta"]["status"])
        if got["eta"]["status"] == "KNOWN":
            self.assertLessEqual(got["eta"]["low_seconds"], got["eta"]["point_seconds"])
            self.assertLessEqual(got["eta"]["point_seconds"], got["eta"]["high_seconds"])
        self.assertEqual(got["accounts"]["attempt_count"], expected["accounts"]["attempt_count"])
        self.assertEqual(got["job"]["project_id"], self.p1)
        self.assertFalse(got["queue_mutated"])
        self.assertFalse(got["training_authorized"])

        # Cold telemetry with 0 samples -> UNKNOWN.
        cold = dict(tel, samples=[], now=now)
        cold["job"] = dict(tel["job"])
        rc = self.c.post(f"/api/v1/projects/{self.p1}/resource-eta/estimate", json=cold)
        self.assertEqual(rc.status_code, 200, rc.text)
        self.assertEqual(rc.json()["eta"]["status"], "UNKNOWN")
        self.assertEqual(rc.json()["eta"]["sample_count"], 0)

        # Cross-project body project_id rejected; unknown path project 404.
        bad = json.loads(json.dumps(tel))
        bad["job"]["project_id"] = self.p2
        rb = self.c.post(f"/api/v1/projects/{self.p1}/resource-eta/estimate", json=bad)
        self.assertEqual(rb.status_code, 400, rb.text)
        codes = [fe.get("code") for fe in rb.json().get("field_errors", [])]
        self.assertIn("CROSS_PROJECT_DENIED", codes)
        self.assertEqual(self.c.post("/api/v1/projects/nope/resource-eta/estimate", json=tel).status_code, 404)


class StockHandoffAccept06EGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.services = []
        self.svc = self._new_service()
        self.c = TestClient(create_app(self.svc), base_url="http://127.0.0.1")
        self.pid = self.svc.create_project("06E-Gate-A", "translation")["id"]
        self.other_pid = self.svc.create_project("06E-Gate-B", "translation")["id"]

    def tearDown(self):
        for s in reversed(self.services):
            try:
                s.stop_run_supervisor(timeout=15.0)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass

    def _new_service(self):
        s = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.services.append(s)
        return s

    def base(self, pid=None):
        return f"/api/v1/projects/{pid or self.pid}"

    def seed_external(self, tag, *, pid=None, draft_ttl_seconds=3600):
        """Seed a real 06A WAITING_EXTERNAL gemini_exchange task + 06E: tagged 03B export via HTTP."""
        pid = pid or self.pid
        b = self.base(pid)
        plan = {"project_id": pid, "kind": "translation", "method": "external_gemini",
                "brief": "门禁测试外部生成 " + tag, "direction": "zh-my", "count": 6}
        pv = normalize_generation_plan(plan, project_id=pid)
        nodes = generation_exchange_dag_nodes(pv, draft_ttl_seconds=draft_ttl_seconds)
        t = TemplateRevision(
            project_id=pid, template_id="genGate" + hashlib.sha256(tag.encode()).hexdigest()[:16],
            revision=1, title="06E gate " + tag, slots=[], nodes=nodes,
            parameters={}, metadata={"task_type": "data"})
        td = t.to_dict()
        self.svc.template_save(pid, td)
        r1 = self.c.post(f"{b}/plans/preview", json={"bindings": {"template": td}, "overrides": {}})
        self.assertEqual(r1.status_code, 200, r1.text)
        prev = r1.json()
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        self.assertEqual(self.c.post(f"{b}/plans", json={
            "bindings": {"template": td}, "overrides": {}, "preview_digest": pdg}).status_code, 200)
        r3 = self.c.post(f"{b}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": f"cf-{tag}"})
        self.assertEqual(r3.status_code, 200, r3.text)
        cid = r3.json()["confirmation_id"]
        r4 = self.c.post(f"{b}/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": f"rk-{tag}", "confirmation_id": cid})
        self.assertEqual(r4.status_code, 202, r4.text)
        hold_id = r4.json()["run_id"]
        r5 = self.c.post(f"{b}/plans/{plan_id}/runs/{hold_id}/dispatch",
                         json={"confirmed": True, "background": False})
        self.assertEqual(r5.status_code, 202, r5.text)
        run_id = r5.json()["run_id"]
        view = self.svc.supervise_dag_run(run_id, lease_ttl=30)
        self.assertEqual(view["state"], "WAITING_EXTERNAL", view.get("detail"))
        rview = self.c.get(f"{b}/runs/{run_id}").json()
        task = next(x for x in rview["tasks"] if x["task_id"] == "external_generate")
        dhid = task["handoff_id"]
        dag_ho = self.c.get(f"{b}/dag-handoffs/{dhid}").json()
        contract = dag_ho["cursor"]["handoff_contract"]
        pi = contract["prompt_input"]
        pspec = self.c.post(f"{b}/handoffs/prompts", json={
            "mode": "configure", "schema": pi["schema"], "direction": pi["direction"],
            "task_description": pi["task_description"], "constraints": pi["constraints"],
            "prompt_template": pi["prompt_template"]}).json()
        return {"pid": pid, "run_id": run_id, "task_id": "external_generate",
                "dag_handoff_id": dhid, "contract": contract, "prompt_spec": pspec}

    def export_and_preview(self, pid, pspec, name, tag, *, direction="zh-my"):
        b = self.base(pid)
        rexp = self.c.post(f"{b}/handoffs/export", json={
            "prompt_spec": pspec, "confirmed": True, "request_key": f"exp-{tag}",
            "name": name, "direction": direction})
        self.assertEqual(rexp.status_code, 200, rexp.text)
        ehid = rexp.json()["handoff_id"]
        ret = self.root / f"ret-{tag}"
        wf_fixtures.write_return_dir(ret, ehid, pid)
        rp = self.c.post(f"{b}/handoffs/preview", json={"handoff_id": ehid, "return_dir": str(ret)})
        self.assertEqual(rp.status_code, 200, rp.text)
        return ehid, rp.json(), ret

    def accept_body(self, ehid, draft, tag):
        return {"handoff_id": ehid, "manifest_digest": draft["manifest_digest"],
                "mapping_revision": draft["mapping_revision"], "confirmed": True,
                "request_key": f"acc-{tag}"}

    def dataset_count(self, pid=None):
        ledger = self.svc.root / "handoff-ledger.sqlite3"
        if not ledger.is_file():
            return 0
        with closing(sqlite3.connect(str(ledger))) as db:
            return int(db.execute("SELECT COUNT(*) FROM acceptances WHERE project_id=?",
                                  (pid or self.pid,)).fetchone()[0])

    def test_stock_accept_enforces_06e_ttl_without_browser(self):
        ctx = self.seed_external("ttl-gate-1", draft_ttl_seconds=3600)
        ehid = self.export_tagged(ctx)
        ret = self.root / "ret-ttl-gate-1"
        wf_fixtures.write_return_dir(ret, ehid, self.pid)
        rp = self.c.post(f"{self.base()}/handoffs/preview", json={"handoff_id": ehid, "return_dir": str(ret)})
        self.assertEqual(rp.status_code, 200, rp.text)
        draft = rp.json()
        detail = self.c.get(f"{self.base()}/handoffs/{ehid}").json()
        created_epoch = datetime.fromisoformat(detail["active_draft"]["created_at"]).timestamp()
        ttl = ctx["contract"]["draft_ttl_seconds"]
        self.assertEqual(ttl, 3600)

        ds_before = self.dataset_count()
        # Bypass browser: direct stock HTTP accept AFTER TTL expiry with fresh request_key.
        with mock.patch("time.time", return_value=created_epoch + ttl + 10):
            r_exp = self.c.post(f"{self.base()}/handoffs/accept",
                                json=self.accept_body(ehid, draft, "ttl-expired-http"))
        self.assertEqual(r_exp.status_code, 409, r_exp.text)
        self.assertEqual(r_exp.json()["code"], "DRAFT_EXPIRED")
        self.assertTrue(r_exp.json().get("repair_prompt"))
        self.assertEqual(self.dataset_count(), ds_before, "expired stock accept created DatasetRevision")

        # In-process service.handoff_accept with explicit clock also enforces server gate.
        with self.assertRaises(GenerationReturnError) as cm:
            self.svc.handoff_accept(
                self.pid, ehid, manifest_digest=draft["manifest_digest"],
                mapping_revision=draft["mapping_revision"], confirmed=True,
                request_key="ttl-expired-inproc", clock=lambda: created_epoch + ttl + 10)
        self.assertEqual(cm.exception.code, "DRAFT_EXPIRED")

        # Fresh accept (within TTL) via stock HTTP succeeds -> proves gate is TTL-specific.
        r_ok = self.c.post(f"{self.base()}/handoffs/accept", json=self.accept_body(ehid, draft, "ttl-ok"))
        self.assertEqual(r_ok.status_code, 200, r_ok.text)
        self.assertEqual(self.dataset_count(), ds_before + 1)

        # Idempotent replay with same request_key after TTL still returns original receipt (03B semantics).
        with mock.patch("time.time", return_value=created_epoch + ttl + 999):
            r_rep = self.c.post(f"{self.base()}/handoffs/accept",
                                json=self.accept_body(ehid, draft, "ttl-ok"))
        self.assertEqual(r_rep.status_code, 200, r_rep.text)
        self.assertTrue(r_rep.json().get("idempotent_replay"))
        self.assertEqual(self.dataset_count(), ds_before + 1)

    def export_tagged(self, ctx):
        b = self.base(ctx["pid"])
        rexp = self.c.post(f"{b}/handoffs/export", json={
            "prompt_spec": ctx["prompt_spec"], "confirmed": True,
            "request_key": f"exp-06e-{ctx['dag_handoff_id']}",
            "name": f"06E:{ctx['dag_handoff_id']}", "direction": ctx["contract"]["direction"]})
        self.assertEqual(rexp.status_code, 200, rexp.text)
        return rexp.json()["handoff_id"]

    def test_stock_accept_rejects_forged_label_wrong_project_and_bad_tag(self):
        ctx_a = self.seed_external("label-victim-a")
        victim_dhid = ctx_a["dag_handoff_id"]

        # 1) Different prompt content impersonating victim's 06E:<dhid> label -> 409 PROMPT_MISMATCH.
        pi = dict(ctx_a["contract"]["prompt_input"])
        forged_spec = self.c.post(f"{self.base()}/handoffs/prompts", json={
            "mode": "configure", "schema": pi["schema"], "direction": pi["direction"],
            "task_description": "被篡改的提示词内容（不同 prompt_digest）", "constraints": pi["constraints"],
            "prompt_template": pi["prompt_template"]}).json()
        self.assertNotEqual(forged_spec["digest"], ctx_a["contract"]["prompt_digest"])
        eh_forged, d_forged, _ = self.export_and_preview(
            self.pid, forged_spec, f"06E:{victim_dhid}", "forged-label")
        ds_before = self.dataset_count()
        rf = self.c.post(f"{self.base()}/handoffs/accept", json=self.accept_body(eh_forged, d_forged, "forged-label"))
        self.assertEqual(rf.status_code, 409, rf.text)
        self.assertEqual(rf.json()["code"], "EXCHANGE_HANDOFF_PROMPT_MISMATCH")
        self.assertEqual(self.dataset_count(), ds_before)

        # 2) Project B handoff carrying 06E:<project_A_dhid> tag -> cross-project 404, no write.
        eh_xp, d_xp, _ = self.export_and_preview(
            self.other_pid, ctx_a["prompt_spec"], f"06E:{victim_dhid}", "cross-proj-tag")
        ds_b_before = self.dataset_count(self.other_pid)
        rx = self.c.post(f"{self.base(self.other_pid)}/handoffs/accept",
                         json=self.accept_body(eh_xp, d_xp, "cross-proj-tag"))
        self.assertEqual(rx.status_code, 404, rx.text)
        self.assertEqual(rx.json()["code"], "CROSS_PROJECT_DENIED")
        self.assertEqual(self.dataset_count(self.other_pid), ds_b_before)

        # 3) Reserved 06E: tag pointing to nonexistent 06A handoff -> 409 task mismatch.
        eh_bad, d_bad, _ = self.export_and_preview(
            self.pid, ctx_a["prompt_spec"], "06E:nonexistent-dag-handoff-xyz", "bad-tag")
        rbad = self.c.post(f"{self.base()}/handoffs/accept", json=self.accept_body(eh_bad, d_bad, "bad-tag"))
        self.assertEqual(rbad.status_code, 409, rbad.text)
        self.assertEqual(rbad.json()["code"], "EXCHANGE_HANDOFF_TASK_MISMATCH")

        # 4) Exact valid tag on matching prompt/schema still passes stock accept (200).
        eh_ok = self.export_tagged(ctx_a)
        ret_ok = self.root / "ret-label-ok"
        wf_fixtures.write_return_dir(ret_ok, eh_ok, self.pid)
        d_ok = self.c.post(f"{self.base()}/handoffs/preview",
                           json={"handoff_id": eh_ok, "return_dir": str(ret_ok)}).json()
        rok = self.c.post(f"{self.base()}/handoffs/accept", json=self.accept_body(eh_ok, d_ok, "tag-ok"))
        self.assertEqual(rok.status_code, 200, rok.text)

    def test_03b_untagged_handoff_compatibility_and_custom_sidecar_binding(self):
        ctx = self.seed_external("compat-base")
        # 03B ordinary handoff with non-06E name sharing the exact same prompt_spec -> stock accept 200.
        eh_03b, d_03b, _ = self.export_and_preview(
            self.pid, ctx["prompt_spec"], "普通03B交接包-自定义名", "plain-03b")
        ds0 = self.dataset_count()
        r03 = self.c.post(f"{self.base()}/handoffs/accept", json=self.accept_body(eh_03b, d_03b, "plain-03b"))
        self.assertEqual(r03.status_code, 200, r03.text)
        self.assertEqual(self.dataset_count(), ds0 + 1)
        self.assertFalse(r03.json().get("idempotent_replay", False))

        # Custom-named handoff bound via real GenerationReturnBridge.bind_exchange_handoff -> TTL enforced.
        bridge = GenerationReturnBridge(self.svc)
        plan = {"project_id": self.pid, "kind": "translation", "method": "external_gemini",
                "brief": "侧车自定义标签交接", "direction": "zh-my", "count": 6}
        st = bridge.start_external(plan, project_id=self.pid, request_key="bridge-custom-sidecar-1",
                                   draft_ttl_seconds=3600, export_package=False)
        run_id, task_id = st["run_id"], st["task_id"]
        dhid = next(x for x in self.svc.store.dag_tasks(run_id) if x["task_id"] == task_id)["handoff_id"]
        dag_ho = self.svc.store.dag_handoff(dhid)
        pi = dag_ho["cursor"]["handoff_contract"]["prompt_input"]
        pspec = self.c.post(f"{self.base()}/handoffs/prompts", json={
            "mode": "configure", "schema": pi["schema"], "direction": pi["direction"],
            "task_description": pi["task_description"], "constraints": pi["constraints"],
            "prompt_template": pi["prompt_template"]}).json()
        eh_custom, d_custom, _ = self.export_and_preview(
            self.pid, pspec, "custom-sidecar-label-001", "sidecar-custom")
        bound = bridge.bind_exchange_handoff(self.pid, run_id, task_id, eh_custom)
        self.assertEqual(bound["handoff_id"], eh_custom)
        self.assertEqual(bound["export"]["name"], "custom-sidecar-label-001")

        detail = self.c.get(f"{self.base()}/handoffs/{eh_custom}").json()
        created_epoch = datetime.fromisoformat(detail["active_draft"]["created_at"]).timestamp()
        ds_before = self.dataset_count()
        with mock.patch("time.time", return_value=created_epoch + 3600 + 5):
            r_exp = self.c.post(f"{self.base()}/handoffs/accept",
                                json=self.accept_body(eh_custom, d_custom, "sidecar-exp"))
        self.assertEqual(r_exp.status_code, 409, r_exp.text)
        self.assertEqual(r_exp.json()["code"], "DRAFT_EXPIRED")
        self.assertEqual(self.dataset_count(), ds_before)
        # Fresh clock on same custom-named sidecar-bound handoff still accepts (03B name preserved).
        r_fresh = self.c.post(f"{self.base()}/handoffs/accept",
                              json=self.accept_body(eh_custom, d_custom, "sidecar-fresh"))
        self.assertEqual(r_fresh.status_code, 200, r_fresh.text)


if __name__ == "__main__":
    unittest.main()
