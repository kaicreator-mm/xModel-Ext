"""R6 03D ApplicationService + FastAPI GenerationStudio integration tests.

Real ApplicationService, real GenerationStudio SQLite store, real DatasetRegistry
publication, and FastAPI TestClient routes. All teachers are explicit local
ModelRef OfflineTeacherAdapter instances (or forbidden hosted adapters with a
send spy); no network, no GPU and no paid remote transport is ever contacted.
"""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import ModelRef, canonical
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
from xmodel_ext.data.generation.studio import OfflineTeacherAdapter
from xmodel_ext.workflow import ApplicationService


H1 = "a" * 64
H2 = "b" * 64
IDENTITY = ModelRef("local-integration-teacher", H1, H2, "teacher")

_ZH = ["医院", "车站", "学校", "机场", "银行", "邮局", "餐厅", "酒店", "公园", "码头",
       "药房", "市场", "书店", "影院", "展馆", "食堂", "港口", "社区", "诊所", "站台"]
_MY = ["ဆေးရုံ", "ဘူတာ", "ကျောင်း", "လေဆိပ်", "ဘဏ်", "စာတိုက်", "စားသောက်", "ဟိုတယ်", "ပန်းခြံ", "ဆိပ်ကမ်း",
       "ဆေးဆိုင်", "ဈေး", "စာအုပ်ဆိုင်", "ရုပ်ရှင်", "ပြခန်း", "ထမင်း", "ဆိပ်", "ကုသခန်း", "ပလပ်ဖုံး", "ဘာသာ"]
_MOD_ZH = ["清晨", "午后", "傍晚", "雨前", "雪后", "周末", "节前", "月初"]
_MOD_MY = ["နံနက်", "ညနေ", "မွန်း", "မိုး", "ဆောင်း", "ပွဲ", "အစောပိုင်း", "လအစ"]


def _line(prompt, key):
    prefix = key + ": "
    for line in prompt.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    raise AssertionError("missing prompt line " + key)


def clean_unique_items(n, start):
    out = []
    for i in range(n):
        k = (start + i) % 400
        lo, hi = k % 20, k // 20
        src = f"{_MOD_ZH[k % 8]}{_ZH[lo]}{_ZH[(lo + hi * 3) % 20]}排队"
        tgt = f"{_MOD_MY[k % 8]} {_MY[lo]} {_MY[(hi * 2 + lo) % 20]}"
        out.append({"source": src, "target": tgt})
    return out


def make_local_teacher(fn):
    calls = []

    def infer(request):
        bid = _line(request.prompt, "Batch ID")
        n = int(_line(request.prompt, "Needed count"))
        start = int(_line(request.prompt, "Slot start"))
        calls.append({"batch_id": bid, "pass_kind": _line(request.prompt, "Pass kind"), "n": n})
        return fn(request, bid, n, start)

    return OfflineTeacherAdapter(infer, identity=IDENTITY), calls


def good_reply(request, bid, n, start):
    return canonical(clean_unique_items(n, start)).decode()


class GenerationStudioApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def make_client(self, teacher=None, **kwargs):
        service = ApplicationService(self.root, teacher_provider=teacher, **kwargs)
        client = TestClient(create_app(service, allowed_hosts=("testserver",)))
        return service, client

    def project(self, client, name="P"):
        r = client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        assert r.status_code == 201, r.text
        return r.json()["id"]

    def plan_form(self, client, pid, proposal=None, key="plan-form-1", **extra):
        body = {"request_key": key,
                "proposal": proposal or {"template_id": "clinicGen", "kind": "translation",
                                         "brief": "医院排队翻译", "direction": "zh-my", "count": 4,
                                         "batch_size": 2, "pilot": {"enabled": False}},
                **extra}
        r = client.post(f"/api/v1/projects/{pid}/generation-studio/plan", json=body)
        assert r.status_code == 200, r.text
        return r.json()

    def exec_body(self, tpl, **kw):
        body = {"template_id": tpl["template_id"], "template_revision": tpl["revision"],
                "expected_template_digest": tpl["digest"], "run_key": "run-a",
                "request_key": "exec-a", "mode": "batch", "approved": True, "allow_remote": False}
        body.update(kw)
        return body

    def test_form_plan_digest_validation_and_immutable_revisions(self):
        _, client = self.make_client()
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid)
        self.assertEqual(tpl["scope"], "GENERATION_TEMPLATE_DETAIL")
        self.assertEqual(tpl["project_id"], pid)
        self.assertEqual(tpl["digest"], tpl["template_digest"])
        self.assertEqual(len(tpl["digest"]), 64)
        self.assertEqual(len(tpl["dag_digest"]), 64)
        self.assertTrue(tpl["validation"]["valid"])
        self.assertEqual(tpl["template"]["teacher"]["allow_remote"], False)
        for flag in ("training_authorized", "runnable", "autostart"):
            self.assertFalse(tpl[flag], flag)
        self.assertEqual(tpl["data_admission"], "UNKNOWN")

        replay = client.post(base + "/plan", json={"request_key": "plan-form-1", "proposal": {
            "template_id": "clinicGen", "kind": "translation", "brief": "医院排队翻译",
            "direction": "zh-my", "count": 4, "batch_size": 2, "pilot": {"enabled": False}}})
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json(), tpl)
        conflict = client.post(base + "/plan", json={"request_key": "plan-form-1", "proposal": {
            "kind": "translation", "brief": "changed brief", "count": 4}})
        self.assertEqual(conflict.status_code, 409)

        unchanged = self.plan_form(client, pid, key="plan-form-2")
        self.assertTrue(unchanged["reused_revision"])
        self.assertEqual(unchanged["digest"], tpl["digest"])
        self.assertEqual(unchanged["revision"], 1)

        changed = self.plan_form(client, pid, proposal={
            "template_id": "clinicGen", "kind": "translation", "brief": "医院排队翻译",
            "direction": "zh-my", "count": 6, "batch_size": 2, "pilot": {"enabled": False}}, key="plan-form-3")
        self.assertEqual(changed["revision"], 2)
        self.assertNotEqual(changed["digest"], tpl["digest"])
        self.assertEqual(changed["template"]["parent"]["digest"], tpl["digest"])
        rev1 = client.get(base + "/templates/clinicGen?revision=1")
        self.assertEqual(rev1.status_code, 200)
        self.assertEqual(rev1.json()["digest"], tpl["digest"])
        listed = client.get(base + "/templates")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["total_revisions"], 2)

        ok_v = client.post(base + "/validate", json={"template": tpl["template"]})
        self.assertEqual(ok_v.status_code, 200)
        self.assertTrue(ok_v.json()["valid"])
        tampered = {**tpl["template"], "title": "tampered-title"}
        self.assertEqual(client.post(base + "/validate", json={"template": tampered}).status_code, 400)
        # Strict body and forbidden proposal keys
        self.assertEqual(client.post(base + "/plan", json={"request_key": "x1", "proposal": {"kind": "instruction", "brief": "b"}, "execute": True}).status_code, 422)
        self.assertEqual(client.post(base + "/plan", json={"request_key": "x2", "proposal": {"kind": "instruction", "brief": "b", "autostart": True}}).status_code, 400)
        self.assertEqual(client.post(base + "/plan", json={"request_key": "x3", "proposal": {"kind": "instruction", "brief": "b", "api_key": "secret"}}).status_code, 400)
        self.assertEqual(client.post(base + "/plan", json={"request_key": "x4"}).status_code, 400)
        self.assertEqual(client.post(base + "/plan", json={"request_key": "x5", "session_id": "s1", "proposal": {"kind": "instruction"}}).status_code, 400)

    def test_chat_draft_must_be_confirmed_and_digest_bound(self):
        _, client = self.make_client()
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        imp = client.post(f"/api/v1/projects/{pid}/chats/dsChat/import", json={
            "intent": "data", "refs": [], "text": "规划门诊翻译候选",
            "request_key": "chat-import-1",
            "proposal": {"kind": "translation", "brief": "门诊挂号翻译", "direction": "zh-my",
                         "count": 2, "batch_size": 2, "pilot": {"enabled": False}}})
        self.assertEqual(imp.status_code, 200, imp.text)
        draft = imp.json()["draft"]
        self.assertEqual(draft["state"], "DRAFT")

        rejected = client.post(base + "/plan", json={"request_key": "chat-plan-draft", "session_id": "dsChat"})
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("CONFIRMED", rejected.json()["detail"])
        self.assertEqual(client.get(base + "/templates").json()["templates"], [])

        conf = client.post(f"/api/v1/projects/{pid}/drafts/dsChat/confirm",
                           json={"expected_revision": draft["revision"]})
        self.assertEqual(conf.status_code, 200, conf.text)
        cdraft = conf.json()["draft"]
        self.assertEqual(cdraft["state"], "CONFIRMED")

        wrong_digest = client.post(base + "/plan", json={
            "request_key": "chat-plan-wrong-d", "session_id": "dsChat", "expected_draft_digest": "0" * 64})
        self.assertEqual(wrong_digest.status_code, 400)

        ok = client.post(base + "/plan", json={
            "request_key": "chat-plan-ok", "session_id": "dsChat",
            "expected_draft_revision": cdraft["revision"], "expected_draft_digest": cdraft["digest"]})
        self.assertEqual(ok.status_code, 200, ok.text)
        body = ok.json()
        self.assertEqual(body["source"]["kind"], "CHAT_DRAFT")
        self.assertEqual(body["source"]["draft_digest"], cdraft["digest"])
        self.assertEqual(body["template"]["source_draft"]["digest"], cdraft["digest"])
        self.assertEqual(body["template"]["source_draft"]["state"], "CONFIRMED")

        stale_rev = client.post(base + "/plan", json={
            "request_key": "chat-plan-stale", "session_id": "dsChat", "expected_draft_revision": draft["revision"]})
        self.assertEqual(stale_rev.status_code, 400)

        # Cross-project Chat session cannot be planned or leaked.
        pid2 = self.project(client, "Other")
        foreign = client.post(f"/api/v1/projects/{pid2}/generation-studio/plan",
                              json={"request_key": "foreign-plan", "session_id": "dsChat"})
        self.assertIn(foreign.status_code, (400, 404))
        self.assertNotIn("门诊挂号翻译", foreign.text)

        # Non data/generation intent rejected even when CONFIRMED.
        obj_imp = client.post(f"/api/v1/projects/{pid}/chats/objChat/import", json={
            "intent": "objective", "refs": [], "text": "目标草案", "request_key": "obj-1",
            "proposal": {"goal": "g"}}).json()
        client.post(f"/api/v1/projects/{pid}/drafts/objChat/confirm", json={"expected_revision": obj_imp["draft"]["revision"]})
        bad_intent = client.post(base + "/plan", json={"request_key": "obj-plan", "session_id": "objChat"})
        self.assertEqual(bad_intent.status_code, 400)

    def test_hold_without_local_teacher_and_hosted_provider_never_called(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "fake-env-key", "XMODEL_EXT_ALLOW_REMOTE": "1"}):
            _, client = self.make_client(teacher=None)
            pid = self.project(client)
            base = f"/api/v1/projects/{pid}/generation-studio"
            ov = client.get(base + "/overview")
            self.assertEqual(ov.status_code, 200)
            oj = ov.json()
            self.assertFalse(oj["local_teacher"]["configured"])
            self.assertEqual(oj["execution"]["pilot_and_batch"], "HOLD")
            self.assertFalse(oj["remote"]["allow_remote"])
            self.assertFalse(oj["default_teacher"]["allow_remote"])

            tpl = self.plan_form(client, pid, proposal={
                "template_id": "holdGen", "kind": "translation", "brief": "医院排队翻译",
                "direction": "zh-my", "count": 4, "batch_size": 2, "pilot": {"enabled": True}})
            for i, mode in enumerate(("pilot", "batch")):
                body = self.exec_body(tpl, mode=mode, run_key=f"hold-{mode}", request_key=f"hold-k-{i}")
                r = client.post(base + "/runs", json=body)
                self.assertEqual(r.status_code, 200, r.text)
                h = r.json()
                self.assertEqual(h["state"], "HOLD")
                self.assertEqual(h["execution_capability"], "DISABLED")
                self.assertEqual(h["reason_code"], "LOCAL_TEACHER_NOT_CONFIGURED")
                self.assertIsNone(h["candidate"])
                self.assertIsNone(h["version_id"])
                self.assertIsNone(h["run_id"])
                self.assertFalse(h["executed"])
                self.assertFalse(h["training_authorized"])
                self.assertEqual(h["data_admission"], "UNKNOWN")
                again = client.post(base + "/runs", json=body)
                self.assertEqual(again.json(), h)

            db = sqlite3.connect(str(Path(self.root) / "generation-studio.sqlite3"))
            try:
                count = db.execute("SELECT COUNT(*) FROM gen_runs").fetchone()[0]
            finally:
                db.close()
            self.assertEqual(count, 0, "HOLD must not create fake studio run rows")
            self.assertEqual(client.get(base + "/candidates").json()["count"], 0)
            self.assertEqual(client.post(base + "/runs", json=self.exec_body(tpl, approved=False, request_key="unapproved")).status_code, 400)
            self.assertEqual(client.post(base + "/runs", json=self.exec_body(tpl, mode="pilot", allow_remote=True, request_key="remote-hold")).json()["reason_code"], "REMOTE_EXECUTION_DISABLED")

        # Hosted DeepSeekAdapter (even wrapped as OfflineTeacherAdapter) never reaches send.
        sent = []

        def spy_send(key, body, timeout):
            sent.append(body)
            raise AssertionError("paid send must never be invoked")

        ds = DeepSeekAdapter(api_key="fake-key", allow_remote=True, send=spy_send, timeout=1)
        _, c_hosted = self.make_client(teacher=ds)
        pid_h = self.project(c_hosted, "Hosted")
        bh = f"/api/v1/projects/{pid_h}/generation-studio"
        tpl_h = self.plan_form(c_hosted, pid_h)
        rh = c_hosted.post(bh + "/runs", json=self.exec_body(tpl_h, request_key="hosted-direct"))
        self.assertEqual(rh.status_code, 200, rh.text)
        self.assertEqual(rh.json()["state"], "HOLD")
        self.assertEqual(rh.json()["reason_code"], "REMOTE_TEACHER_FORBIDDEN")

        _, c_wrap = self.make_client(teacher=OfflineTeacherAdapter(provider=ds))
        pid_w = self.project(c_wrap, "Wrapped")
        tpl_w = self.plan_form(c_wrap, pid_w)
        rw = c_wrap.post(f"/api/v1/projects/{pid_w}/generation-studio/runs",
                         json=self.exec_body(tpl_w, request_key="hosted-wrap"))
        self.assertEqual(rw.json()["state"], "HOLD")
        self.assertEqual(rw.json()["reason_code"], "REMOTE_TEACHER_FORBIDDEN")
        self.assertEqual(sent, [])

    def test_batch_run_success_status_reads_candidates_and_project_isolation(self):
        teacher, calls = make_local_teacher(good_reply)
        _, client = self.make_client(teacher=teacher)
        p1 = self.project(client, "P1")
        p2 = self.project(client, "P2")
        b1 = f"/api/v1/projects/{p1}/generation-studio"
        tpl = self.plan_form(client, p1)
        body = self.exec_body(tpl, request_key="batch-req-1", run_key="shared-run-key")
        r = client.post(b1 + "/runs", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        run = r.json()
        self.assertEqual(run["state"], "COMPLETE")
        self.assertEqual(run["studio_state"], "COMPLETE")
        self.assertTrue(run["candidate"]["complete"])
        self.assertTrue(run["candidate"]["published"])
        self.assertTrue(run["version_id"])
        self.assertEqual(run["typed_ref"]["version_id"], run["version_id"])
        self.assertEqual(run["provenance"]["teacher"]["kind"], "offline")
        self.assertEqual(run["provenance"]["teacher"]["identity"]["model_id"], IDENTITY.model_id)
        self.assertFalse(run["training_authorized"])
        self.assertEqual(run["data_admission"], "UNKNOWN")

        n_calls = len(calls)
        replay = client.post(b1 + "/runs", json=body)
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json(), run)
        self.assertEqual(len(calls), n_calls, "idempotent replay must not call teacher")

        detail = client.get(b1 + "/runs/" + run["run_id"])
        self.assertEqual(detail.status_code, 200, detail.text)
        dj = detail.json()
        self.assertEqual(dj["state"], "COMPLETE")
        self.assertEqual(len(dj["attempts"]), 1)
        self.assertEqual(dj["attempts"][0]["project_id"], p1)
        self.assertEqual(len(dj["batch_attempts"]), 2)
        self.assertEqual(len(dj["candidates"]), 1)

        runs = client.get(b1 + "/runs")
        self.assertEqual(runs.status_code, 200, runs.text)
        self.assertEqual(runs.json()["runs"][0]["state"], "COMPLETE")
        self.assertEqual(runs.json()["runs"][0]["run_id"], run["run_id"])

        cands = client.get(b1 + "/candidates")
        self.assertEqual(cands.status_code, 200, cands.text)
        self.assertEqual(cands.json()["count"], 1)
        cand = cands.json()["candidates"][0]
        self.assertTrue(cand["complete"])
        self.assertEqual(cand["attempt_refs"][0]["run_id"], run["run_id"])
        self.assertEqual(cand["attempt_refs"][0]["run_state"], "COMPLETE")

        preview = client.get(b1 + "/candidates/" + run["version_id"])
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["scope"], "TYPED_DATASET_VERSION")
        self.assertEqual(preview.json()["asset"]["role"], "FIT")
        self.assertFalse(preview.json()["training_authorized"])
        self.assertGreater(len(preview.json()["preview"]), 0)
        export = client.get(b1 + "/candidates/" + run["version_id"] + "/export?view=FIT_SUPERVISION")
        self.assertEqual(export.status_code, 200)
        self.assertEqual(len(export.json()["jsonl"].strip().splitlines()), cand["asset"]["rows"])
        self.assertFalse(export.json()["training_authorized"])

        # Same run_key in another project is independent; cross-project IDs return 404.
        tpl2 = self.plan_form(client, p2, key="p2-plan")
        r2 = client.post(f"/api/v1/projects/{p2}/generation-studio/runs",
                         json=self.exec_body(tpl2, run_key="shared-run-key", request_key="p2-run"))
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertNotEqual(r2.json()["run_id"], run["run_id"])
        self.assertEqual(client.get(f"/api/v1/projects/{p2}/generation-studio/runs/" + run["run_id"]).status_code, 404)
        self.assertEqual(client.get(f"/api/v1/projects/{p2}/generation-studio/candidates/" + run["version_id"]).status_code, 404)
        self.assertEqual(client.get(f"/api/v1/projects/{p2}/generation-studio/candidates/" + run["version_id"] + "/export").status_code, 404)
        self.assertEqual(client.get(b1 + "/runs/" + r2.json()["run_id"]).status_code, 404)
        only_p1 = self.plan_form(client, p1, key="only-p1-plan", proposal={
            "template_id": "onlyP1Template", "kind": "translation", "brief": "仅 P1 的模板",
            "direction": "zh-my", "count": 2, "pilot": {"enabled": False}})
        self.assertEqual(client.post(f"/api/v1/projects/{p2}/generation-studio/runs",
                                     json=self.exec_body(only_p1, request_key="cross-tpl")).status_code, 404)
        self.assertEqual({t["template_id"] for t in client.get(b1 + "/templates").json()["templates"]},
                         {"clinicGen", "onlyP1Template"})
        self.assertEqual({t["template_id"] for t in client.get(f"/api/v1/projects/{p2}/generation-studio/templates").json()["templates"]},
                         {"clinicGen"})
        self.assertEqual(len(client.get(f"/api/v1/projects/{p2}/generation-studio/runs").json()["runs"]), 1)

    def test_failure_vs_complete_and_retry_only_failed_then_targeted_replay(self):
        state = {"fail_b1": True}
        sent = []

        def fn(request, bid, n, start):
            sent.append(bid)
            if bid == "b001" and state["fail_b1"]:
                return "not-a-json-array"
            return canonical(clean_unique_items(n, start + (0 if not state["fail_b1"] else 37))).decode()

        teacher, _ = make_local_teacher(fn)
        _, client = self.make_client(teacher=teacher)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid)

        r1 = client.post(base + "/runs", json=self.exec_body(tpl, request_key="fail-run-1", run_key="fr"))
        self.assertEqual(r1.status_code, 200, r1.text)
        f1 = r1.json()
        self.assertEqual(f1["state"], "FAILED")
        self.assertEqual(f1["failed_stage"], "generate")
        self.assertIsNone(f1["version_id"])
        self.assertIsNotNone(f1["candidate"])
        self.assertFalse(f1["candidate"]["published"])
        self.assertFalse(f1["candidate"]["complete"])
        self.assertIn("b001", f1["failed_batches"])
        # Partial FAILED candidates are not published into candidate registry.
        self.assertEqual(client.get(base + "/candidates").json()["count"], 0)
        runs_list = client.get(base + "/runs").json()["runs"]
        self.assertEqual(runs_list[0]["state"], "FAILED")

        state["fail_b1"] = False
        sent.clear()
        r2 = client.post(base + "/runs", json=self.exec_body(tpl, request_key="retry-run-2", run_key="fr"))
        self.assertEqual(r2.status_code, 200, r2.text)
        ok = r2.json()
        self.assertEqual(ok["state"], "COMPLETE")
        self.assertTrue(ok["version_id"])
        self.assertEqual(sent, ["b001"], "retry must re-dispatch only affected failed batch")
        self.assertEqual(ok["attempt"], 2)
        self.assertEqual(len(ok["attempts"]), 2)
        self.assertEqual({a["dag_digest"] for a in ok["attempts"]}, {ok["dag_digest"]})
        self.assertEqual({a["template_digest"] for a in ok["attempts"]}, {ok["template_digest"]})
        self.assertEqual(client.get(base + "/candidates").json()["count"], 1)

        sent.clear()
        r3 = client.post(base + "/runs", json=self.exec_body(
            tpl, request_key="targeted-replay-3", run_key="fr", batch_ids=["b000"], repair_mode="regenerate_batch"))
        self.assertEqual(r3.status_code, 200, r3.text)
        rep = r3.json()
        self.assertEqual(rep["state"], "COMPLETE")
        self.assertEqual(sent, ["b000"], "targeted repair replays only selected batch")
        self.assertEqual(rep["provenance"]["dispatched_batch_ids"], ["b000"])
        self.assertEqual(len(rep["attempts"]), 3)
        self.assertTrue(all(b["reused"] for b in rep["batches"] if b["id"] != "b000"))

    def test_exception_after_claim_keeps_request_key_and_never_reexecutes(self):
        teacher, calls = make_local_teacher(good_reply)
        service, client = self.make_client(teacher=teacher)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid)
        body = self.exec_body(tpl, request_key="fault-key-1", run_key="fault-run")

        def broken_view(*args, **kwargs):
            raise RuntimeError("simulated readback outage after execution")

        orig = service._studio_run_view
        service._studio_run_view = broken_view
        # Default TestClient re-raises unhandled exceptions; our handler must turn this into a JSON 500.
        first = client.post(base + "/runs", json=body)
        self.assertEqual(first.status_code, 500, first.text)
        self.assertEqual(first.json(), {"detail": "simulated readback outage after execution"})
        service._studio_run_view = orig
        n_calls = len(calls)

        for _ in range(3):
            again = client.post(base + "/runs", json=body)
            self.assertEqual(again.status_code, first.status_code, "replay status must match first status")
            self.assertEqual(again.json(), first.json(), "replay body/detail must match first body")
            self.assertEqual(len(calls), n_calls, "same request_key must never execute a second time")

        # The actual studio run DID complete and is readable through status endpoints now.
        runs = client.get(base + "/runs")
        self.assertEqual(runs.status_code, 200, runs.text)
        self.assertEqual(len(runs.json()["runs"]), 1)
        self.assertEqual(runs.json()["runs"][0]["state"], "COMPLETE")
        self.assertEqual(len(runs.json()["runs"][0]["attempts"]), 1)

    def test_post_claim_value_and_conflict_errors_keep_exact_status_on_replay(self):
        from xmodel_ext.workflow import StateConflict
        teacher, calls = make_local_teacher(good_reply)
        service, client = self.make_client(teacher=teacher)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid)
        orig = service._studio_run_view

        for label, exc_factory, expected_status in (
            ("val", lambda: ValueError("simulated post-claim contract failure"), 400),
            ("conf", lambda: StateConflict("simulated post-claim lease conflict"), 409),
        ):
            with self.subTest(label=label):
                def broken_view(*args, _f=exc_factory, **kwargs):
                    raise _f()

                service._studio_run_view = broken_view
                body = self.exec_body(tpl, request_key=f"{label}-key", run_key=f"{label}-run")
                first = client.post(base + "/runs", json=body)
                service._studio_run_view = orig
                self.assertEqual(first.status_code, expected_status, first.text)
                n_calls = len(calls)
                for _ in range(2):
                    replay = client.post(base + "/runs", json=body)
                    self.assertEqual(replay.status_code, first.status_code)
                    self.assertEqual(replay.json(), first.json())
                    self.assertEqual(len(calls), n_calls, "replay must not re-dispatch teacher")

    def test_orphaned_candidate_linked_to_publication_journal_not_green_and_not_hidden(self):
        teacher, _ = make_local_teacher(good_reply)
        service, client = self.make_client(teacher=teacher)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        orphan_tpl = self.plan_form(client, pid, key="orph-plan", proposal={
            "template_id": "orphTpl", "kind": "translation", "brief": "孤立候选场景甲",
            "direction": "zh-my", "count": 2, "batch_size": 2, "pilot": {"enabled": False}})

        reg = service._dataset_registry(pid)
        orig_pub = reg.publish_typed
        published_ids = []

        def crash_after_real_publish(*args, **kwargs):
            manifest = orig_pub(*args, **kwargs)
            published_ids.append(manifest["version_id"])
            raise RuntimeError("simulated crash after physical registry publish")

        reg.publish_typed = crash_after_real_publish
        try:
            r = client.post(base + "/runs", json=self.exec_body(
                orphan_tpl, request_key="orph-exec-1", run_key="orph-run"))
            self.assertEqual(r.status_code, 500, r.text)
        finally:
            reg.publish_typed = orig_pub

        self.assertEqual(len(published_ids), 1)
        vid = published_ids[0]
        # Physical typed registry row exists (not hidden/deleted), while attempt has no candidate_json link.
        typed = [x for x in reg.list_typed(pid, 100) if x["version_id"] == vid]
        self.assertEqual(len(typed), 1)

        listed = client.get(base + "/candidates")
        self.assertEqual(listed.status_code, 200, listed.text)
        cands = listed.json()["candidates"]
        self.assertEqual(len(cands), 1, "physical registry record must still be listed, never hidden")
        c = cands[0]
        self.assertEqual(c["version_id"], vid)
        self.assertEqual(c["publication_state"], "ORPHANED")
        self.assertTrue(c["orphaned"])
        self.assertFalse(c["complete"])
        self.assertFalse(c["published"])
        self.assertTrue(c["in_registry"])
        self.assertEqual(c["attempt_refs"], [])
        self.assertTrue(c["journal_refs"])
        self.assertTrue(all(j["state"] == "ORPHANED" for j in c["journal_refs"]))
        self.assertFalse(c["training_authorized"])
        self.assertEqual(c["data_admission"], "UNKNOWN")

        detail = client.get(base + "/candidates/" + vid)
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(detail.json()["publication_state"], "ORPHANED")
        self.assertFalse(detail.json()["complete"])
        self.assertGreater(len(detail.json()["preview"]), 0)

        # A separate genuine COMPLETE run publishes normally; both records stay visible and distinguished.
        good_tpl = self.plan_form(client, pid, key="good-plan", proposal={
            "template_id": "goodTpl", "kind": "translation", "brief": "完整候选场景乙",
            "direction": "zh-my", "count": 2, "batch_size": 2, "pilot": {"enabled": False}})
        gr = client.post(base + "/runs", json=self.exec_body(
            good_tpl, request_key="good-exec-1", run_key="good-run"))
        self.assertEqual(gr.status_code, 200, gr.text)
        good_vid = gr.json()["version_id"]
        self.assertNotEqual(good_vid, vid)

        after = {x["version_id"]: x for x in client.get(base + "/candidates").json()["candidates"]}
        self.assertEqual(set(after), {vid, good_vid})
        self.assertEqual(after[vid]["publication_state"], "ORPHANED")
        self.assertFalse(after[vid]["complete"])
        self.assertFalse(after[vid]["published"])
        self.assertEqual(after[good_vid]["publication_state"], "PUBLISHED")
        self.assertTrue(after[good_vid]["complete"])
        self.assertTrue(after[good_vid]["published"])
        self.assertFalse(after[good_vid]["orphaned"])
        self.assertTrue(after[good_vid]["attempt_refs"])

    def test_pilot_only_pause_and_resume_after_pilot_public_contract(self):
        teacher, calls = make_local_teacher(good_reply)
        _, client = self.make_client(teacher=teacher)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid, proposal={
            "template_id": "pilotFlow", "kind": "translation", "brief": "医院导诊翻译",
            "direction": "zh-my", "count": 4, "batch_size": 2,
            "pilot": {"enabled": True, "count": 2, "batch_size": 2, "min_accept_rate": 1.0, "min_accept_count": 2}})

        pb = self.exec_body(tpl, mode="pilot", run_key="pilot-run", request_key="pilot-req-1")
        pr = client.post(base + "/runs", json=pb)
        self.assertEqual(pr.status_code, 200, pr.text)
        p = pr.json()
        self.assertEqual(p["state"], "PAUSED_AFTER_PILOT")
        self.assertEqual(p["studio_state"], "PAUSED_AFTER_PILOT")
        self.assertTrue(p["production_deferred"])
        self.assertTrue(p["pilot"]["passed"])
        self.assertTrue(p["pilot"].get("receipt_digest"))
        self.assertTrue(p["pilot"].get("teacher_subject"))
        self.assertIsNone(p["candidate"])
        self.assertIsNone(p["version_id"])
        self.assertIsNone(p["typed_ref"])
        self.assertEqual([c["batch_id"] for c in calls], ["p000"])
        self.assertEqual(client.get(base + "/candidates").json()["count"], 0)

        # pilot_only replay with a new request_key must not re-dispatch pilot batches.
        n_after_pilot = len(calls)
        pr2 = client.post(base + "/runs", json={**pb, "request_key": "pilot-req-2"})
        self.assertEqual(pr2.status_code, 200, pr2.text)
        self.assertEqual(pr2.json()["state"], "PAUSED_AFTER_PILOT")
        self.assertEqual(len(calls), n_after_pilot)

        # Batch resume after pilot uses the same run and never re-runs pilot with unchanged teacher.
        calls.clear()
        br = client.post(base + "/runs", json=self.exec_body(
            tpl, mode="batch", run_key="pilot-run", request_key="batch-after-pilot"))
        self.assertEqual(br.status_code, 200, br.text)
        b = br.json()
        self.assertEqual(b["state"], "COMPLETE")
        self.assertTrue(b["version_id"])
        self.assertEqual(b["pilot"]["state"], "PASSED")
        self.assertEqual([c["batch_id"] for c in calls], ["b000", "b001"])
        self.assertFalse(any(c["batch_id"].startswith("p") for c in calls))

    def test_changed_teacher_after_pilot_pause_revalidates_pilot_first(self):
        teacher1, calls1 = make_local_teacher(good_reply)
        service, client = self.make_client(teacher=teacher1)
        pid = self.project(client)
        base = f"/api/v1/projects/{pid}/generation-studio"
        tpl = self.plan_form(client, pid, proposal={
            "template_id": "teacherBoundFlow", "kind": "translation", "brief": "学校报到翻译",
            "direction": "zh-my", "count": 4, "batch_size": 2,
            "pilot": {"enabled": True, "count": 2, "batch_size": 2, "min_accept_rate": 1.0, "min_accept_count": 2}})
        pr = client.post(base + "/runs", json=self.exec_body(
            tpl, mode="pilot", run_key="tb-run", request_key="tb-pilot"))
        self.assertEqual(pr.status_code, 200, pr.text)
        self.assertEqual(pr.json()["state"], "PAUSED_AFTER_PILOT")
        self.assertEqual([c["batch_id"] for c in calls1], ["p000"])

        ident2 = ModelRef("local-teacher-changed", H2, H1, "teacher")
        calls2 = []

        def infer2(request):
            bid = _line(request.prompt, "Batch ID")
            n = int(_line(request.prompt, "Needed count"))
            start = int(_line(request.prompt, "Slot start"))
            calls2.append(bid)
            return canonical(clean_unique_items(n, start + 11)).decode()

        service.teacher_provider = OfflineTeacherAdapter(infer2, identity=ident2)
        br = client.post(base + "/runs", json=self.exec_body(
            tpl, mode="batch", run_key="tb-run", request_key="tb-batch"))
        self.assertEqual(br.status_code, 200, br.text)
        b = br.json()
        self.assertEqual(b["state"], "COMPLETE")
        self.assertTrue(b["version_id"])
        self.assertEqual(calls2[0], "p000", "teacher change must re-validate pilot before production")
        self.assertTrue(calls2[0].startswith("p") and b["provenance"]["dispatched_batch_ids"] == ["b000", "b001"])
        self.assertEqual(b["provenance"]["teacher"]["identity"]["model_id"], ident2.model_id)


if __name__ == "__main__":
    unittest.main()
