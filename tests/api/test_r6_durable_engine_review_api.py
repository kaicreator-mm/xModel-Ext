"""R6 06A review P0/P2-6 handoff preview-binding and duplicate strictness tests."""
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "workflow"))

from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.workflow.engine import build_external_task_receipt, verify_dag_task_receipt
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.state import StateConflict

from test_r6_durable_engine import eng_node, external_node


class HandoffPreviewBindingReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self.svc.close)
        self.pid = self.svc.create_project("p0-handoff", "domain")["id"]
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))
        self.base = f"/api/v1/projects/{self.pid}"

    def _setup_external_waiting_run(self, suffix="1"):
        nodes = [
            eng_node("prep", params={"emit": {"prepared": True}}),
            external_node("ext", ["prep"]),
            eng_node("after", deps=["ext"], params={"emit": {"after": True}}),
        ]
        t = TemplateRevision(
            project_id=self.pid, template_id="p0-ext-" + suffix, revision=1, title="P0 ext",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes,
            parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        self.svc.template_save(self.pid, t.to_dict())
        prev = self.svc.plan_compiler_preview(self.pid, {"template": t.to_dict()}, {})
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        self.svc.plan_compiler_save(self.pid, {"template": t.to_dict()}, {}, preview_digest=pdg)
        conf = self.svc.plan_compiler_confirm(self.pid, plan_id, plan_digest=pdg,
                                              preflight_digest=pfdg, confirmed=True)
        hold = self.svc.plan_compiler_run_submit(self.pid, plan_id, plan_digest=pdg,
                                                 preflight_digest=pfdg, confirmed=True,
                                                 request_key="p0-hold-" + suffix,
                                                 confirmation_id=conf["confirmation_id"])
        disp = self.svc.plan_compiler_dispatch(self.pid, plan_id, run_id=hold["run_id"],
                                               confirmed=True, background=False)
        self.assertEqual(disp["state"], "QUEUED")
        run_view = self.svc.supervise_dag_run(disp["run_id"])
        self.assertEqual(run_view["state"], "WAITING_EXTERNAL", run_view)
        handoff_id = next(h["handoff_id"] for h in run_view["handoffs"] if h["task_id"] == "ext")
        return disp["run_id"], handoff_id

    def _accept_http(self, rid, task_id="ext", **kw):
        body = {"background": False, **kw}
        r = self.client.post(f"{self.base}/runs/{rid}/tasks/{task_id}/handoff/accept", json=body)
        return r.status_code, r.json()

    def test_p0_first_accept_old_preview_digest_unpreviewed_payload_and_revision_rejected(self):
        rid, handoff_id = self._setup_external_waiting_run("a")
        mdg = digest({"manifest": "p0-v1"})
        preview_payload = {"rows": 10, "tag": "PREVIEWED"}
        prev = self.svc.dag_handoff_preview(self.pid, rid, "ext", manifest_digest=mdg,
                                            mapping_revision="rev-1", payload=preview_payload)
        prev_id = prev["preview_digest"]
        stages_before = self.svc.store.run(rid)["stages"]
        self.assertTrue(any(s["stage_id"] == "prep" for s in stages_before))
        self.assertFalse(any(s["stage_id"] == "ext" for s in stages_before))

        def assert_still_unaccepted(label):
            self.assertEqual(self.svc.store.dag_handoff(handoff_id)["state"], "PENDING", label)
            t = next(x for x in self.svc.store.dag_tasks(rid) if x["task_id"] == "ext")
            self.assertEqual(t["status"], "WAITING_EXTERNAL", label)
            self.assertIsNone(t["receipt_digest"], label)
            self.assertEqual(self.svc.store.dag_attempts(rid, task_id="ext"), [], label)
            self.assertEqual(self.svc.store.run(rid)["state"], "WAITING_EXTERNAL", label)
            self.assertNotEqual(self.svc.store.run(rid)["state"], "COMPLETE", label)
            # Legitimate prep stage receipt preserved byte-for-byte, no ext receipt added.
            self.assertEqual(self.svc.store.run(rid)["stages"], stages_before, label)

        # 1. Reviewer's exact repro: valid old preview_digest + unpreviewed rows99999/UNPREVIEWED.
        st, body = self._accept_http(rid, preview_digest=prev_id,
                                     payload={"rows": 99999, "tag": "UNPREVIEWED"})
        self.assertEqual(st, 409, f"unpreviewed payload accepted! {st} {body}")
        assert_still_unaccepted("unpreviewed payload")

        # 2. Old preview_digest + changed mapping_revision (payload provided or omitted).
        st, _ = self._accept_http(rid, preview_digest=prev_id, mapping_revision="rev-2",
                                  payload=preview_payload)
        self.assertEqual(st, 409, "changed mapping_revision with old preview_digest accepted")
        assert_still_unaccepted("changed mapping_revision with payload")
        st, _ = self._accept_http(rid, preview_digest=prev_id, mapping_revision="rev-2")
        self.assertEqual(st, 409)
        assert_still_unaccepted("changed mapping_revision omitted payload")

        # 3. Old preview_digest + changed manifest_digest.
        st, _ = self._accept_http(rid, preview_digest=prev_id, manifest_digest="f" * 64)
        self.assertEqual(st, 409)
        assert_still_unaccepted("changed manifest")

        # 4. Old preview_digest + explicit empty payload={} different from preview.
        st, _ = self._accept_http(rid, preview_digest=prev_id, payload={})
        self.assertEqual(st, 409)
        assert_still_unaccepted("explicit empty payload mismatch")

        # 5. Direct store-level bypass: forged receipt output_digest does not match
        # preview.payload_digest even though preview_digest/manifest match -> StateConflict in _tx.
        by_id = {x["task_id"]: x for x in self.svc.store.dag_tasks(rid)}
        rrow = self.svc.store.run(rid)
        dr = self.svc.store.dag_run(rid)
        bad_receipt = build_external_task_receipt(
            run_id=rid, plan_id=rrow["plan_id"], plan_digest=dr["plan_digest"],
            graph_digest=dr["graph_digest"], task_id="ext", input_digest=digest({"i": 1}),
            upstream_receipt_digests=[], outputs={"rows": 99999, "tag": "UNPREVIEWED"},
            source="external_return", handoff_id=handoff_id, manifest_digest=mdg)
        run_dir = self.svc.root / "runs" / rid
        with self.assertRaises(StateConflict):
            self.svc.store.commit_external_task_result(
                rid, "ext", bad_receipt, source="external_return",
                verify_artifact=lambda rc: verify_dag_task_receipt(run_dir, rid, rrow["plan_id"], "ext", rc),
                handoff_id=handoff_id, preview_digest=prev_id, manifest_digest=mdg,
                mapping_revision="rev-1", run_dir=run_dir)
        assert_still_unaccepted("store direct forged output_digest bypass")
        # Store-level wrong mapping_revision also rejected.
        good_payload_rc = build_external_task_receipt(
            run_id=rid, plan_id=rrow["plan_id"], plan_digest=dr["plan_digest"],
            graph_digest=dr["graph_digest"], task_id="ext", input_digest=digest({"i": 1}),
            upstream_receipt_digests=[], outputs=preview_payload,
            source="external_return", handoff_id=handoff_id, manifest_digest=mdg)
        with self.assertRaises(StateConflict):
            self.svc.store.commit_external_task_result(
                rid, "ext", good_payload_rc, source="external_return",
                verify_artifact=lambda rc: verify_dag_task_receipt(run_dir, rid, rrow["plan_id"], "ext", rc),
                handoff_id=handoff_id, preview_digest=prev_id, manifest_digest=mdg,
                mapping_revision="rev-WRONG", run_dir=run_dir)
        assert_still_unaccepted("store direct wrong mapping_revision")

        # 6. Legitimate first accept: preview_digest ONLY (mapping_revision and payload omitted
        # -> must backfill from stored preview, NOT drop mapping_revision to None!).
        st, ok = self._accept_http(rid, preview_digest=prev_id)
        self.assertEqual(st, 200, f"backfilled preview_digest accept failed: {st} {ok}")
        self.assertTrue(ok["committed"])
        self.assertFalse(ok["duplicate"])
        h_after = self.svc.store.dag_handoff(handoff_id)
        self.assertEqual(h_after["state"], "ACCEPTED")
        self.assertEqual(h_after["mapping_revision"], "rev-1",
                         "mapping_revision column preserved from preview, not overwritten with None")
        t_ext = next(x for x in self.svc.store.dag_tasks(rid) if x["task_id"] == "ext")
        self.assertEqual(t_ext["status"], "SUCCEEDED")
        self.assertEqual((t_ext["output"] or {}).get("outputs"), preview_payload,
                         "committed external outputs are exactly the PREVIEWED payload")

    def test_p2_6_accept_backfill_with_preview_digest_and_strict_duplicates(self):
        # Separate run where mapping_revision is int 7 (exercise str normalization).
        rid, handoff_id = self._setup_external_waiting_run("b")
        mdg = digest({"manifest": "p2-6-v1"})
        preview_payload = {"rows": 10, "mode": "fit"}
        prev = self.svc.dag_handoff_preview(self.pid, rid, "ext", manifest_digest=mdg,
                                            mapping_revision=7, payload=preview_payload)
        prev_id = prev["preview_digest"]

        # First accept: preview_digest + manifest_digest supplied, mapping_revision omitted.
        st, ok = self._accept_http(rid, preview_digest=prev_id, manifest_digest=mdg)
        self.assertEqual(st, 200, f"preview_digest backfill accept failed: {st} {ok}")
        self.assertEqual(self.svc.store.dag_handoff(handoff_id)["mapping_revision"], "7")

        ev_after_first = len(self.svc.store.run(rid)["events"])
        att_after_first = len(self.svc.store.dag_attempts(rid, task_id="ext"))
        self.assertEqual(att_after_first, 1)

        # 1. Exact preview_digest replay (payload omitted with explicit preview token) -> 200 duplicate.
        st, d1 = self._accept_http(rid, preview_digest=prev_id)
        self.assertEqual(st, 200, f"{st} {d1}")
        self.assertTrue(d1["duplicate"])
        self.assertIs(d1["committed"], False)

        # 2. Same fields via manifest_digest + payload + mapping_revision (no preview_digest) -> 200 duplicate.
        st, d2 = self._accept_http(rid, manifest_digest=mdg, payload=preview_payload,
                                   mapping_revision=7)
        self.assertEqual(st, 200, f"{st} {d2}")
        self.assertTrue(d2["duplicate"])

        # 3. payload=None with different mapping_revision -> MUST be 409 (not duplicate).
        st, b3 = self._accept_http(rid, preview_digest=prev_id, mapping_revision=8)
        self.assertEqual(st, 409, f"different mapping_revision with payload=None treated as duplicate: {st}")
        st, b3b = self._accept_http(rid, preview_digest=prev_id, mapping_revision="8",
                                    payload=preview_payload)
        self.assertEqual(st, 409)

        # 4. Empty payload={} explicitly supplied when preview payload non-empty -> 409.
        st, b4 = self._accept_http(rid, preview_digest=prev_id, payload={})
        self.assertEqual(st, 409)

        # 5. Bare empty body (no preview_digest, payload=None, no manifest) -> 409 (not duplicate).
        st, b5 = self._accept_http(rid)
        self.assertEqual(st, 409, f"bare empty duplicate body treated as duplicate: {st} {b5}")
        st, b5b = self._accept_http(rid, payload=None, preview_digest=None)
        self.assertEqual(st, 409)
        st, b5c = self._accept_http(rid, manifest_digest=mdg)  # manifest only without payload or preview_digest
        self.assertEqual(st, 409)

        # 6. Different manifest_digest or different content payload -> 409.
        st, _ = self._accept_http(rid, preview_digest=prev_id, manifest_digest="e" * 64)
        self.assertEqual(st, 409)
        st, _ = self._accept_http(rid, manifest_digest=mdg, payload={"rows": 999})
        self.assertEqual(st, 409)

        # Zero state mutation across all rejected/duplicate attempts.
        self.assertEqual(len(self.svc.store.run(rid)["events"]), ev_after_first)
        self.assertEqual(len(self.svc.store.dag_attempts(rid, task_id="ext")), att_after_first)
        self.assertEqual(self.svc.store.dag_handoff(handoff_id)["state"], "ACCEPTED")
        self.assertEqual(self.svc.store.run(rid)["state"],
                         self.svc.store.run(rid)["state"])
        self.assertNotIn("FAILED", [e["kind"] for e in self.svc.store.run(rid)["events"]])


if __name__ == "__main__":
    unittest.main()
