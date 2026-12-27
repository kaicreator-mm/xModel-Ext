"""R6 06E pure HTTP route fixture tests over stock 03B/06A/03A endpoints.

Proves the browser HTTP flow (which calls ONLY existing FastAPI routes and never a
custom 06E route) works end to end, and pins real HTTP status codes for negative cases.

No real Drive/Gemini/rclone/paid API is used; folders are local synthetic fixtures.
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import importlib.util  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.contracts import canonical  # noqa: E402
from xmodel_ext.contracts.template_graph import TemplateRevision  # noqa: E402
from xmodel_ext.workflow.data_factory import (  # noqa: E402
    evaluate_draft_acceptance_gate,
    generation_exchange_dag_nodes,
    normalize_generation_plan,
    verify_exchange_binding_for_dag_handoff,
)
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "r6_06e_wf_fixtures", str(ROOT / "tests" / "workflow" / "test_r6_generation_return.py"))
wf_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wf_fixtures)


class GenerationReturnHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.services = []
        self.svc = self._new_service()
        self.c = TestClient(create_app(self.svc), base_url="http://127.0.0.1")
        self.pid = self.svc.create_project("06E-HTTP-A", "translation")["id"]
        self.other_pid = self.svc.create_project("06E-HTTP-B", "translation")["id"]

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

    def seed_external_via_http(self, tag, *, plan=None, pid=None, draft_ttl_seconds=3600):
        """Pin/preflight/save/confirm/submit/dispatch through HTTP; run parks via real 06A supervisor."""
        pid = pid or self.pid
        b = self.base(pid)
        plan = plan or {
            "project_id": pid, "kind": "translation", "method": "external_gemini",
            "brief": "HTTP 中缅日常对话外部生成", "direction": "zh-my", "count": 6,
        }
        pv = normalize_generation_plan(plan, project_id=pid)
        nodes = generation_exchange_dag_nodes(pv, draft_ttl_seconds=draft_ttl_seconds)
        t = TemplateRevision(project_id=pid, template_id="genHttp" + hashlib.sha256(tag.encode()).hexdigest()[:16],
                             revision=1, title="06E HTTP " + tag, slots=[], nodes=nodes,
                             parameters={}, metadata={"task_type": "data"})
        td = t.to_dict()
        self.svc.template_save(pid, td)
        r1 = self.c.post(f"{b}/plans/preview", json={"bindings": {"template": td}, "overrides": {}})
        self.assertEqual(r1.status_code, 200, r1.text)
        prev = r1.json()
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        r2 = self.c.post(f"{b}/plans", json={"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg})
        self.assertEqual(r2.status_code, 200, r2.text)
        r3 = self.c.post(f"{b}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": f"cf-{tag}"})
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

        # Read run and task through HTTP like the browser client will.
        rr = self.c.get(f"{b}/runs/{run_id}")
        self.assertEqual(rr.status_code, 200, rr.text)
        rview = rr.json()
        task = next(t for t in rview["tasks"] if t["task_id"] == "external_generate")
        dhid = task["handoff_id"]
        self.assertIsNotNone(dhid)
        rt = self.c.get(f"{b}/runs/{run_id}/tasks/external_generate")
        self.assertEqual(rt.status_code, 200)
        self.assertEqual(rt.json()["status"], "WAITING_EXTERNAL")

        rdh = self.c.get(f"{b}/dag-handoffs/{dhid}")
        self.assertEqual(rdh.status_code, 200, rdh.text)
        dag_ho = rdh.json()
        contract = dag_ho["cursor"]["handoff_contract"]

        # Deterministic prompt reconstruction + export via stock 03B HTTP routes.
        pi = contract["prompt_input"]
        rp = self.c.post(f"{b}/handoffs/prompts", json={
            "mode": "configure", "schema": pi["schema"], "direction": pi["direction"],
            "task_description": pi["task_description"], "constraints": pi["constraints"],
            "prompt_template": pi["prompt_template"]})
        self.assertEqual(rp.status_code, 200, rp.text)
        pspec = rp.json()
        self.assertEqual(pspec["digest"], contract["prompt_digest"])

        rexp = self.c.post(f"{b}/handoffs/export", json={
            "prompt_spec": pspec, "confirmed": True, "request_key": f"exp-06e-{dhid}",
            "name": f"06E:{dhid}", "direction": contract["direction"]})
        self.assertEqual(rexp.status_code, 200, rexp.text)
        ex = rexp.json()
        self.assertEqual(ex["remote_sync_state"], "NOT_SYNCED_NO_RCLONE")
        self.assertFalse(ex["remote_sync"]["real_drive_verified"])

        rg = self.c.get(f"{b}/handoffs/{ex['handoff_id']}")
        self.assertEqual(rg.status_code, 200)
        eh_detail = rg.json()
        guard = verify_exchange_binding_for_dag_handoff(
            project_id=pid, dag_handoff=dag_ho, exchange_detail=eh_detail)
        self.assertTrue(guard["ok"], guard)
        return {"pid": pid, "run_id": run_id, "task_id": "external_generate",
                "dag_handoff_id": dhid, "exchange_handoff_id": ex["handoff_id"],
                "dag_ho": dag_ho, "contract": contract, "prompt_spec": pspec, "export": ex}

    @staticmethod
    def _task_payload(acc, draft, plan_digest):
        return {
            "schema": "xmodel.r6.generation-return-task-output.v1",
            "dataset_ref": acc["dataset_ref"], "dataset_id": acc["dataset_id"],
            "dataset_revision": int(acc["dataset_revision"]),
            "acceptance_id": acc["acceptance_id"], "content_digest": acc["content_digest"],
            "rows": int(acc["dataset"]["rows"]), "valid_rows": int(acc["dataset"]["valid_rows"]),
            "bad_row_count": int(acc["dataset"]["bad_row_count"]),
            "data_admission": acc["data_admission"], "role": "FIT",
            "exchange_handoff_id": acc["handoff_id"],
            "return_manifest_digest": draft["manifest_digest"],
            "mapping_revision": int(acc["mapping_revision"]),
            "draft_digest": draft["draft_digest"],
            "generation_plan_digest": plan_digest,
        }

    def test_01_pure_http_roundtrip_and_dataset_and_task_backlinks(self):
        ctx = self.seed_external_via_http("http-e2e-1")
        b, run_id, ehid = self.base(), ctx["run_id"], ctx["exchange_handoff_id"]
        ret = self.root / "http-ret-1"
        wf_fixtures.write_return_dir(ret, ehid, self.pid)

        rp = self.c.post(f"{b}/handoffs/preview", json={"handoff_id": ehid, "return_dir": str(ret)})
        self.assertEqual(rp.status_code, 200, rp.text)
        draft = rp.json()
        self.assertEqual(draft["state"], "READY_FOR_CONFIRMATION")
        self.assertEqual(draft["field_diff"]["unmapped_required_fields"], [])

        ra = self.c.post(f"{b}/handoffs/accept", json={
            "handoff_id": ehid, "manifest_digest": draft["manifest_digest"],
            "mapping_revision": draft["mapping_revision"], "confirmed": True,
            "request_key": f"acc-{draft['draft_id']}"})
        self.assertEqual(ra.status_code, 200, ra.text)
        acc = ra.json()
        self.assertEqual(acc["dataset_ref"]["kind"], "dataset")
        self.assertFalse(acc["training_authorized"])

        rd = self.c.get(f"{b}/datasets/{acc['dataset_id']}", params={"revision": acc["dataset_revision"]})
        self.assertEqual(rd.status_code, 200, rd.text)
        self.assertEqual(rd.json()["scope"], "DATASET_REVISION_DETAIL")
        self.assertEqual(rd.json()["ref"]["digest"], acc["dataset_ref"]["digest"])

        payload = self._task_payload(acc, draft, ctx["contract"]["generation_plan_digest"])
        rpv = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/preview", json={
            "manifest_digest": draft["manifest_digest"], "mapping_revision": draft["mapping_revision"],
            "payload": payload})
        self.assertEqual(rpv.status_code, 200, rpv.text)
        prev = rpv.json()

        rac = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/accept", json={
            "preview_digest": prev["preview_digest"], "manifest_digest": draft["manifest_digest"],
            "mapping_revision": draft["mapping_revision"], "payload": payload, "background": False})
        self.assertEqual(rac.status_code, 200, rac.text)
        out = rac.json()
        self.assertEqual(out["state"], "COMPLETE")
        self.assertEqual(out["handoff_state"], "ACCEPTED")
        self.assertFalse(out["duplicate"])

        # 06A handoff detail & task detail expose committed DatasetRevision reference (back-link detail).
        hd = self.c.get(f"{b}/dag-handoffs/{ctx['dag_handoff_id']}")
        self.assertEqual(hd.status_code, 200)
        self.assertEqual(hd.json()["state"], "ACCEPTED")
        self.assertEqual(hd.json()["return"]["dataset_ref"], acc["dataset_ref"])
        td = self.c.get(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}").json()
        self.assertEqual(td["status"], "SUCCEEDED")
        self.assertEqual(td["output"]["outputs"]["dataset_ref"], acc["dataset_ref"])
        ext_attempts = [a for a in td["attempts"] if a["resource_kind"] == "external"]
        self.assertEqual(len(ext_attempts), 1)
        self.assertEqual(ext_attempts[0]["lease_generation"], 0)  # external attempt holds no CPU/GPU lease

        # Duplicate late return is idempotent 200 duplicate, no new COMPLETE event.
        events_before = len(self.svc.store.run(run_id)["events"])
        dup = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/accept", json={
            "preview_digest": prev["preview_digest"], "manifest_digest": draft["manifest_digest"],
            "mapping_revision": draft["mapping_revision"], "payload": payload, "background": False})
        self.assertEqual(dup.status_code, 200, dup.text)
        self.assertTrue(dup.json()["duplicate"])
        self.assertEqual(len(self.svc.store.run(run_id)["events"]), events_before)

    def test_02_http_stale_revision_preview_required_mismatch_and_guard_vectors(self):
        ctx = self.seed_external_via_http("http-neg-1")
        b, run_id, ehid = self.base(), ctx["run_id"], ctx["exchange_handoff_id"]
        ret = self.root / "http-neg-ret"
        wf_fixtures.write_return_dir(ret, ehid, self.pid)
        d1 = self.c.post(f"{b}/handoffs/preview", json={"handoff_id": ehid, "return_dir": str(ret)}).json()

        # Preview-before-accept on 06A enforced (409 HANDOFF_PREVIEW_REQUIRED).
        early = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/accept", json={
            "manifest_digest": d1["manifest_digest"], "mapping_revision": d1["mapping_revision"],
            "payload": {"x": 1}, "background": False})
        self.assertEqual(early.status_code, 409)
        self.assertIn("HANDOFF_PREVIEW_REQUIRED", early.json().get("reasons", []))

        # Revise to revision 2 -> accepting revision 1 gets real HTTP 409 + code STALE_MAPPING_REVISION.
        d2r = self.c.post(f"{b}/handoffs/{ehid}/mapping-drafts", json={
            "mapping": {"source": "zh", "target": "my"}, "expected_revision": 1})
        self.assertEqual(d2r.status_code, 200, d2r.text)
        d2 = d2r.json()
        self.assertEqual(d2["mapping_revision"], 2)
        stale = self.c.post(f"{b}/handoffs/accept", json={
            "handoff_id": ehid, "manifest_digest": d1["manifest_digest"],
            "mapping_revision": 1, "confirmed": True, "request_key": "acc-stale-1"})
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.json().get("code"), "STALE_MAPPING_REVISION")

        # Pure gate on live detail rejects stale MappingDraft object (rev 1) and expired TTL.
        live_detail = self.c.get(f"{b}/handoffs/{ehid}").json()
        g_stale = evaluate_draft_acceptance_gate(
            d1, live_detail, project_id=self.pid, handoff_id=ehid, now_epoch=live_detail_ts(live_detail),
            draft_ttl_seconds=3600, draft_id=d1["draft_id"], draft_digest=d1["draft_digest"])
        self.assertFalse(g_stale["ok"])
        self.assertEqual(g_stale["code"], "STALE_MAPPING_REVISION")

        # 06A preview P1 then accept mutated P2 with old preview_digest -> 409 mismatch.
        p1 = {"dataset_id": "d1", "dataset_revision": 1}
        pv1 = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/preview", json={
            "manifest_digest": d2["manifest_digest"], "mapping_revision": 2, "payload": p1})
        self.assertEqual(pv1.status_code, 200)
        mut = self.c.post(f"{b}/runs/{run_id}/tasks/{ctx['task_id']}/handoff/accept", json={
            "preview_digest": pv1.json()["preview_digest"], "manifest_digest": d2["manifest_digest"],
            "mapping_revision": 2, "payload": {"dataset_id": "d1", "dataset_revision": 99},
            "background": False})
        self.assertEqual(mut.status_code, 409)
        # Rejected mutation leaves handoff PENDING and task WAITING_EXTERNAL.
        self.assertEqual(self.c.get(f"{b}/dag-handoffs/{ctx['dag_handoff_id']}").json()["state"], "PENDING")
        self.assertEqual(self.svc.store.run(run_id)["state"], "WAITING_EXTERNAL")

        # Guard rejects another same-project task's handoff detail without touching 06A preview.
        ctx_b = self.seed_external_via_http("http-neg-2")
        eh_b_detail = self.c.get(f"{self.base()}/handoffs/{ctx_b['exchange_handoff_id']}").json()
        g_wrong_task = verify_exchange_binding_for_dag_handoff(
            project_id=self.pid, dag_handoff=ctx["dag_ho"], exchange_detail=eh_b_detail)
        self.assertFalse(g_wrong_task["ok"])
        self.assertEqual(g_wrong_task["code"], "EXCHANGE_HANDOFF_TASK_MISMATCH")
        # A fresh task that only had guard failure still has preview_digest None.
        self.assertIsNone(self.svc.store.dag_handoff(ctx_b["dag_handoff_id"])["preview_digest"])

    def test_03_http_cross_project_status_codes_and_prompt_digest_mismatch(self):
        ctx_a = self.seed_external_via_http("http-xp-a")
        ctx_b = self.seed_external_via_http("http-xp-b", pid=self.other_pid)
        dhid_a = ctx_a["dag_handoff_id"]
        ehid_a = ctx_a["exchange_handoff_id"]
        ehid_b = ctx_b["exchange_handoff_id"]

        # Cross-project dag-handoff read under other project -> real 404.
        r1 = self.c.get(f"{self.base(self.other_pid)}/dag-handoffs/{dhid_a}")
        self.assertEqual(r1.status_code, 404)
        # Cross-project 03B handoff read under other project -> generic ValueError handler 400.
        r2 = self.c.get(f"{self.base(self.other_pid)}/handoffs/{ehid_a}")
        self.assertEqual(r2.status_code, 400)
        self.assertIn("跨项目", r2.json()["detail"])
        # Cross-project preview using other project's exchange_handoff_id under this project -> 400.
        r3 = self.c.post(f"{self.base()}/handoffs/preview", json={
            "handoff_id": ehid_b, "return_dir": str(self.root / "does-not-matter")})
        self.assertEqual(r3.status_code, 400)
        self.assertIn("跨项目", r3.json()["detail"])
        # Pure guards still report exact machine codes independent of HTTP envelope flattening.
        dh_row_b = self.c.get(f"{self.base(self.other_pid)}/dag-handoffs/{ctx_b['dag_handoff_id']}").json()
        self.assertEqual(verify_exchange_binding_for_dag_handoff(
            project_id=self.pid, dag_handoff=dh_row_b, exchange_detail={})["code"], "CROSS_PROJECT_DENIED")
        # Handoff with wrong prompt_digest under this project -> guard rejects PROMPT_MISMATCH.
        other_prompt = dict(ctx_a["prompt_spec"])
        other_prompt["digest"] = "0" * 64
        eh_bad = dict(self.c.get(f"{self.base()}/handoffs/{ehid_a}").json(), prompt_digest="0" * 64)
        g_prompt = verify_exchange_binding_for_dag_handoff(
            project_id=self.pid, dag_handoff=ctx_a["dag_ho"], exchange_detail=eh_bad)
        self.assertFalse(g_prompt["ok"])
        self.assertEqual(g_prompt["code"], "EXCHANGE_HANDOFF_PROMPT_MISMATCH")
        _ = other_prompt

    def test_04_http_restart_continuation_and_boundary_ttl_vector(self):
        ctx = self.seed_external_via_http("http-restart-1", draft_ttl_seconds=3600)
        ret = self.root / "http-restart-ret"
        wf_fixtures.write_return_dir(ret, ctx["exchange_handoff_id"], self.pid)
        b = self.base()
        d1 = self.c.post(f"{b}/handoffs/preview",
                         json={"handoff_id": ctx["exchange_handoff_id"], "return_dir": str(ret)}).json()

        # Fresh ApplicationService + fresh FastAPI app on the same root (host restart).
        svc2 = self._new_service()
        c2 = TestClient(create_app(svc2), base_url="http://127.0.0.1")
        st = c2.get(f"{b}/runs/{ctx['run_id']}").json()
        self.assertEqual(st["state"], "WAITING_EXTERNAL")
        dh = c2.get(f"{b}/dag-handoffs/{ctx['dag_handoff_id']}").json()
        self.assertEqual(dh["state"], "PENDING")
        self.assertIsNone(svc2.store.run(ctx["run_id"])["owner"])
        live_h = c2.get(f"{b}/handoffs/{ctx['exchange_handoff_id']}").json()
        self.assertEqual(live_h["active_draft"]["draft_id"], d1["draft_id"])

        # Pure gate TTL boundary: exactly at expiry boundary passes (now - created == ttl),
        # one second past boundary returns DRAFT_EXPIRED with repair prompt.
        created_epoch = live_detail_ts(live_h)
        ttl = ctx["contract"]["draft_ttl_seconds"]
        g_edge_ok = evaluate_draft_acceptance_gate(
            d1, live_h, project_id=self.pid, handoff_id=ctx["exchange_handoff_id"],
            now_epoch=created_epoch + ttl, draft_ttl_seconds=ttl,
            draft_id=d1["draft_id"], draft_digest=d1["draft_digest"])
        self.assertTrue(g_edge_ok["ok"], g_edge_ok)
        g_over = evaluate_draft_acceptance_gate(
            d1, live_h, project_id=self.pid, handoff_id=ctx["exchange_handoff_id"],
            now_epoch=created_epoch + ttl + 1, draft_ttl_seconds=ttl,
            draft_id=d1["draft_id"], draft_digest=d1["draft_digest"])
        self.assertFalse(g_over["ok"])
        self.assertEqual(g_over["code"], "DRAFT_EXPIRED")
        self.assertIn("DRAFT_EXPIRED", g_over["repair_prompt"] or "")

        # Continue accept over HTTP on the restarted app instance -> COMPLETE + DatasetRevision.
        acc = c2.post(f"{b}/handoffs/accept", json={
            "handoff_id": ctx["exchange_handoff_id"], "manifest_digest": d1["manifest_digest"],
            "mapping_revision": d1["mapping_revision"], "confirmed": True,
            "request_key": f"acc-{d1['draft_id']}"}).json()
        payload = self._task_payload(acc, d1, ctx["contract"]["generation_plan_digest"])
        pv = c2.post(f"{b}/runs/{ctx['run_id']}/tasks/{ctx['task_id']}/handoff/preview", json={
            "manifest_digest": d1["manifest_digest"], "mapping_revision": d1["mapping_revision"],
            "payload": payload}).json()
        out = c2.post(f"{b}/runs/{ctx['run_id']}/tasks/{ctx['task_id']}/handoff/accept", json={
            "preview_digest": pv["preview_digest"], "manifest_digest": d1["manifest_digest"],
            "mapping_revision": d1["mapping_revision"], "payload": payload, "background": False}).json()
        self.assertEqual(out["state"], "COMPLETE")
        ds = c2.get(f"{b}/datasets/{acc['dataset_id']}",
                    params={"revision": acc["dataset_revision"]}).json()
        self.assertEqual(ds["scope"], "DATASET_REVISION_DETAIL")
        _ = canonical(acc)  # canonical serializability sanity


def live_detail_ts(detail):
    from datetime import datetime
    return datetime.fromisoformat(detail["active_draft"]["created_at"].replace("Z", "+00:00")).timestamp()


if __name__ == "__main__":
    unittest.main()
