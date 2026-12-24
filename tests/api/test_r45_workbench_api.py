"""R4.5 T05B workbench end-to-end API tests (CPU only, no GPU, no external network).

Covers /projects/{id}/runs/* preflight + explicit confirmed submit + double-click
idempotency + stale summary/digest rejection + persisted polling/refresh + cancel/
interrupt resume/retry + two-direction comparison + negative/unevaluated archive
without base replacement + corrupt/missing artifact fail-closed + new-process
reload probe via existing ArtifactRegistry.reload_probe. Application-studio
execution remains fail-closed.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest
from xmodel_ext.models.inspector import model_file_snapshot
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.service import RunSupervisor

HAS_NATIVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "trl", "peft", "datasets"))
TID = "teacher-assisted-lora"


def _make_df13_student_and_pilot(assets: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "[zh-my]": 3, "[my-zh]": 4}
    for i in range(16):
        vocab[f"x{i}"] = len(vocab)
        vocab[f"y{i}"] = len(vocab)
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")

    student = assets / "df13_student"
    student.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                      pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=False)
    Qwen3ForCausalLM(cfg).save_pretrained(str(student), safe_serialization=True)
    tok.save_pretrained(str(student))

    pilot = assets / "df13_pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    fit = []
    for g in range(4):
        fit.append(dict(id=f"g{g}-zh", group=f"fam-{g}", role="FIT", origin="fixture", direction="zh-my",
                        source=f"x{g}", target=f"y{g}"))
        fit.append(dict(id=f"g{g}-my", group=f"fam-{g}", role="FIT", origin="fixture", direction="my-zh",
                        source=f"y{g}", target=f"x{g}"))
    dev = [dict(id="dev-0", group="dev-0", role="DEV_SELECTION", origin="fixture", direction="zh-my",
                source="x0", target="y0")]
    ret = [dict(id="ret-0", group="ret-0", role="RETENTION", origin="fixture", direction="zh-my",
                source="x1", target="y1")]
    for name, rows in (("fit.candidate.jsonl", fit), ("dev_selection.candidate.jsonl", dev),
                       ("retention.candidate.jsonl", ret)):
        (pilot / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # Sealed marker file must be present for pilot contract but never opened by runs.
    (pilot / "independent_eval.candidate.jsonl").write_text('{"id":"SEALED-UNTOUCHED"}\n', encoding="utf-8")
    (pilot / "manifest.json").write_text(json.dumps({"row_counts": {
        "FIT": len(fit), "DEV_SELECTION": len(dev), "RETENTION": len(ret), "INDEPENDENT_EVAL": 1}}), encoding="utf-8")
    return student, pilot


class WorkbenchAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.other_root = self.root / "other-root"
        self.other_root.mkdir()
        self.service = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self.client = TestClient(create_app(self.service), base_url="http://127.0.0.1")
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        try:
            self.service.stop_run_supervisor(timeout=15.0)
        except Exception:
            pass

    def project(self, name="t05b"):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def run_base(self, pid):
        return f"/api/v1/projects/{pid}/runs"

    def pf_test(self, pid, shift=0):
        tb = {"stage_steps": {"stage_a": 2, "stage_b": 4, "stage_c": 6},
              "step_tokens": {str(i): t for i, t in enumerate([12, 14, 13, 15, 11, 16], start=1)},
              "overrides": {"tokens_a": 2 + shift}}
        return self.service.run_plan_preflight(pid, kind="test_worker", _test_binding=tb)

    def bind_selection(self, pid):
        r = self.client.post(f"/api/v1/projects/{pid}/selection/evaluate", json={"max_new_tokens": 4})
        self.assertEqual(r.status_code, 200, r.text)
        a = r.json()
        cand = next(p for p in a["pairs"] if p["state"] == "CANDIDATE")
        c = self.client.post(f"/api/v1/projects/{pid}/selection/confirm", json={
            "assessment_digest": a["assessment_digest"], "teacher_id": cand["teacher"],
            "student_id": cand["student"], "approved": True})
        self.assertEqual(c.status_code, 200, c.text)
        return c.json()["selection_id"]

    def fixture_preflight(self, pid, selection_id=None, overrides=None, key_digest=None):
        body = {"kind": "fixture", "template_id": TID,
                "overrides": overrides or {"rank": 4, "max_steps": 2, "learning_rate": 0.0001},
                "selection_id": selection_id}
        r = self.client.post(self.run_base(pid) + "/plan-preflight", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        pf = r.json()
        self.assertEqual(pf["state"], "PLANNABLE", pf.get("blocking_fields"))
        self.assertEqual(pf["run_kind"], "fixture")
        self.assertIs(pf["candidate_only"], True)
        self.assertIs(pf["training_authorized"], False)
        self.assertIs(pf["runnable"], False)
        self.assertEqual(pf["environment"]["source"], "LIVE_OBSERVED")
        return pf

    def wait_terminal(self, pid, run_id, timeout=150.0):
        deadline = time.monotonic() + timeout
        body = {}
        while time.monotonic() < deadline:
            r = self.client.get(f"{self.run_base(pid)}/{run_id}")
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            if body["terminal"]:
                return body
            time.sleep(0.25)
        self.fail("run did not reach terminal state: " + json.dumps({k: body.get(k) for k in ("state", "detail", "completed")}))

    # ------------------------------------------------------------------

    def test_strict_bodies_capability_candidate_and_fail_closed_studio_and_test_worker_view(self):
        pid_a = self.project("strict-a")
        pid_b = self.project("strict-b")

        ws = self.client.get("/api/v1/workspace").json()
        self.assertEqual(ws["capabilities"]["runs"], "CANDIDATE")
        self.assertNotEqual(ws["capabilities"]["runs"], "SUPPORTED")
        self.assertEqual(ws["capabilities"]["evaluation"], "PENDING")
        self.assertEqual(ws["capabilities"]["generation"], "PENDING")

        # Application-studio execution endpoints do not exist / stay fail-closed.
        for suffix in ("/studio/run", "/studio/runs", "/studio/execute", "/studio/templates/run"):
            resp = self.client.post(f"/api/v1/projects/{pid_a}{suffix}",
                                    json={"template_id": TID, "overrides": {"rank": 4}})
            self.assertIn(resp.status_code, (404, 405))
        self.assertIn(self.client.post(self.run_base(pid_a) + "/plan-preflight",
                                       json={"kind": "studio", "template_id": TID}).status_code, (400, 422))

        # Strict extra-forbid + non-authority on new T05B bodies.
        good_archive = {"root": str(self.assets), "arm": "teacher", "expected_artifact_digest": "a" * 64,
                        "expected_plan_digest": "b" * 64, "confirmed": True}
        for extra in ({"runnable": True}, {"training_authorized": True}, {"base_replaced": True},
                      {"replaces_base": True}, {"asset_id": "c" * 64}, {"verifier": "x"}, {"command": "echo"}):
            r = self.client.post(f"{self.run_base(pid_a)}/{'0'*32}/archive", json={**good_archive, **extra})
            self.assertIn(r.status_code, (400, 422), r.text)
        self.assertEqual(self.client.post(f"{self.run_base(pid_a)}/{'0'*32}/archive",
                                          json={**good_archive, "confirmed": False}).status_code, 404)

        good_reload = {"root": str(self.assets), "asset_id": "a" * 64, "prompt": "fit_src", "mode": "new_process"}
        for extra in ({"selected_model_qualified": True}, {"runnable": True}, {"receipt": {"finite": True}},
                      {"verifier": "cb"}, {"argv": ["x"]}):
            r = self.client.post(f"/api/v1/projects/{pid_a}/studio/assets/reload", json={**good_reload, **extra})
            self.assertIn(r.status_code, (400, 422), r.text)
        self.assertEqual(self.client.post(f"/api/v1/projects/{pid_a}/studio/assets/reload",
                                          json={**good_reload, "mode": "shell"}).status_code, 400)
        self.assertEqual(self.client.post(f"/api/v1/projects/{pid_a}/studio/assets/reload",
                                          json=good_reload).status_code, 400, "unregistered asset_id not in root catalog")

        # test_worker runs get honest UNEVALUATED view and cannot be archived as model adapters.
        pf = self.pf_test(pid_a)
        sub = self.service.submit_run(pid_a, "tw-status", pf["plan_digest"], pf["preflight_digest"],
                                      confirmed=True, background=False)
        rid = sub["run_id"]
        # Existing run with confirmed=False -> 400 and run remains QUEUED.
        self.assertEqual(self.client.post(f"{self.run_base(pid_a)}/{rid}/archive",
                                          json={**good_archive, "confirmed": False}).status_code, 400)
        self.assertEqual(self.client.get(f"{self.run_base(pid_a)}/{rid}").json()["state"], "QUEUED")
        self.assertEqual(sub["training_status"], "QUEUED")
        self.assertEqual(sub["quality_status"], "UNEVALUATED")
        self.assertEqual(sub["adoption_status"], "NOT_DETERMINED")
        comp = self.client.get(f"{self.run_base(pid_a)}/{rid}/comparison")
        self.assertEqual(comp.status_code, 200, comp.text)
        cj = comp.json()
        self.assertEqual(cj["quality_status"], "UNEVALUATED")
        self.assertEqual(cj["evaluation_status"], "UNEVALUATED")
        self.assertEqual(cj["directions"]["zh-my"]["state"], "UNEVALUATED")
        self.assertIsNone(cj["directions"]["zh-my"]["delta_corpus_chrfpp"])
        self.assertEqual(cj["directions"]["my-zh"]["state"], "UNEVALUATED")
        self.assertIs(cj["sealed_independent_eval_read"], False)

        arch = self.client.post(f"{self.run_base(pid_a)}/{rid}/archive",
                                json={**good_archive, "expected_artifact_digest": "d" * 64,
                                      "expected_plan_digest": sub["expected_plan_digest"]})
        self.assertEqual(arch.status_code, 400, arch.text)

        # Cross-project run scoping on all delivery routes.
        self.assertEqual(self.client.get(f"{self.run_base(pid_b)}/{rid}/comparison").status_code, 404)
        self.assertEqual(self.client.get(f"{self.run_base(pid_b)}/{rid}/archives").status_code, 404)
        self.assertEqual(self.client.post(f"{self.run_base(pid_b)}/{rid}/archive",
                                          json=good_archive).status_code, 404)
        self.assertEqual(self.client.get(f"{self.run_base(pid_b)}/{'0'*32}/comparison").status_code, 404)

        # Root must be an approved root on reload (outside approved_roots -> 400).
        bad_root = self.client.post(f"/api/v1/projects/{pid_a}/studio/assets/reload",
                                    json={**good_reload, "root": str(self.other_root)})
        self.assertEqual(bad_root.status_code, 400, bad_root.text)

    def test_df13_http_preflight_live_observation_and_cpu_hold_submit_refused(self):
        pid = self.project("df13-cpu")
        student, pilot = _make_df13_student_and_pilot(self.assets)
        sealed_before = hashlib.sha256((pilot / "independent_eval.candidate.jsonl").read_bytes()).hexdigest()

        body = {"kind": "df13", "model_ref": str(student), "data_refs": str(pilot),
                "overrides": {"row_budget": 4, "max_steps": 2, "max_length": 32, "dtype": "float16"}}
        r = self.client.post(self.run_base(pid) + "/plan-preflight", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        pf = r.json()
        self.assertEqual(pf["run_kind"], "df13")
        self.assertEqual(pf["environment"]["source"], "LIVE_OBSERVED")
        self.assertIs(pf["candidate_only"], True)
        self.assertIs(pf["training_authorized"], False)
        self.assertIs(pf["runnable"], False)
        consumed = pf["plan_summary"]["consumed_overrides"]
        self.assertEqual(consumed["row_budget"], 4)
        self.assertEqual(consumed["max_steps"], 2)
        self.assertEqual(consumed["max_length"], 32)
        self.assertEqual(consumed["max_new_tokens"], 4)
        self.assertEqual(consumed["dtype"], "float16")
        if pf["environment"].get("cuda_available") is True:
            # A live capable GPU is PLANNABLE; do not submit a training job in this API test.
            self.assertEqual(pf["state"], "PLANNABLE", pf.get("blocking_fields"))
            self.assertIs(pf["plannable"], True)
        else:
            # Without live V100/CUDA this CPU host preflight is HOLD and cannot be submitted.
            self.assertEqual(pf["state"], "HOLD", pf.get("blocking_fields"))
            self.assertIs(pf["plannable"], False)
            sub = self.client.post(self.run_base(pid), json={
                "request_key": "df13-cpu-hold", "expected_plan_digest": pf["plan_digest"],
                "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": False})
            self.assertEqual(sub.status_code, 409, sub.text)
            self.assertNotIn("run_id", sub.json())

        # Client cannot pass environment snapshots or authority flags over HTTP.
        for extra in ({"environment": {"cuda": {"name": "fake"}}}, {"confirmed": True}, {"runnable": True}):
            r_bad = self.client.post(self.run_base(pid) + "/plan-preflight", json={**body, **extra})
            self.assertIn(r_bad.status_code, (400, 422))
        # Sealed independent_eval file never modified or read by preflight.
        self.assertEqual(hashlib.sha256((pilot / "independent_eval.candidate.jsonl").read_bytes()).hexdigest(),
                         sealed_before)
        self.assertFalse(self.service.store.busy())

    @unittest.skipUnless(HAS_NATIVE, "native CPU training runtime not installed")
    def test_native_fixture_two_direction_negative_archive_new_process_reload_and_corruption(self):
        pid = self.project("native-two-dir")
        selection_id = self.bind_selection(pid)
        pf = self.fixture_preflight(pid, selection_id=selection_id)
        base_dir = Path(pf["bindings"]["model_path"])
        base_digest_before = model_file_snapshot(str(base_dir))["content_digest"]

        # Idempotent double submit under same request_key -> one run.
        submit_body = {"request_key": "t05b-double-click", "expected_plan_digest": pf["plan_digest"],
                       "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": True}
        r1 = self.client.post(self.run_base(pid), json=submit_body)
        self.assertEqual(r1.status_code, 200, r1.text)
        r2 = self.client.post(self.run_base(pid), json=submit_body)
        self.assertEqual(r2.status_code, 200, r2.text)
        run_id = r1.json()["run_id"]
        self.assertEqual(r2.json()["run_id"], run_id)
        self.assertIs(r2.json()["replayed"], True)
        listed = self.client.get(self.run_base(pid)).json()
        self.assertEqual(len([x for x in listed if x["request_key"] == "t05b-double-click"]), 1)

        # Same request_key with different plan summary -> 409; wrong expected preflight digest -> 409.
        pf_other = self.fixture_preflight(pid, selection_id=selection_id,
                                          overrides={"rank": 5, "max_steps": 2, "learning_rate": 0.0001})
        self.assertNotEqual(pf_other["plan_digest"], pf["plan_digest"])
        r_conflict = self.client.post(self.run_base(pid), json={
            **submit_body, "expected_plan_digest": pf_other["plan_digest"],
            "expected_preflight_digest": pf_other["preflight_digest"]})
        self.assertEqual(r_conflict.status_code, 409, r_conflict.text)
        r_badpf = self.client.post(self.run_base(pid), json={
            **submit_body, "request_key": "t05b-wrong-pf", "expected_preflight_digest": "0" * 64})
        self.assertEqual(r_badpf.status_code, 409, r_badpf.text)

        # Also reject preflight submitted under different plan_digest even with a fresh request_key.
        r_mismatch = self.client.post(self.run_base(pid), json={
            **submit_body, "request_key": "t05b-mismatch-plan",
            "expected_plan_digest": pf_other["plan_digest"]})
        self.assertEqual(r_mismatch.status_code, 409, r_mismatch.text)

        done = self.wait_terminal(pid, run_id)
        self.assertEqual(done["state"], "COMPLETE", done.get("detail"))
        self.assertEqual(done["training_status"], "COMPLETE")
        self.assertIn(done["quality_status"], ("NEGATIVE", "MIXED", "POSITIVE", "INCOMPARABLE"))
        self.assertEqual(done["adoption_status"], "NOT_DETERMINED")
        self.assertEqual(done["artifact_status"], "VERIFIED")
        self.assertIs(done["base_replaced"], False)
        self.assertIs(done["selected_model_qualified"], False)
        self.assertEqual(done["scientific_adoption"], "NOT_DETERMINED")

        dig = done["digests"]
        for k in ("parent_model_digest", "config_digest", "recipe_digest", "dataset_digest",
                  "plan_digest", "preflight_digest", "native_terminal_digest"):
            self.assertIsInstance(dig.get(k), str, k)
            self.assertEqual(len(dig[k]), 64, k)
        self.assertEqual(dig["plan_digest"], pf["plan_digest"])
        self.assertEqual(dig["preflight_digest"], pf["preflight_digest"])

        comp_r = self.client.get(f"{self.run_base(pid)}/{run_id}/comparison")
        self.assertEqual(comp_r.status_code, 200, comp_r.text)
        comp = comp_r.json()
        self.assertEqual(comp["missing_directions"], [])
        self.assertIs(comp["two_direction_complete"], True)
        self.assertEqual(comp["directions"]["zh-my"]["state"], "EVALUATED")
        self.assertEqual(comp["directions"]["my-zh"]["state"], "EVALUATED")
        for d in ("zh-my", "my-zh"):
            self.assertIsInstance(comp["directions"][d]["delta_corpus_chrfpp"], (int, float))
            self.assertEqual(comp["directions"][d]["n"], 1)
        run_dir = Path(self.service.root) / "runs" / run_id
        cmp_file = json.loads((run_dir / "stages" / "attempt-1" / "compare.json").read_text(encoding="utf-8"))
        self.assertEqual(comp["comparison_receipt_digest"], digest(cmp_file["evidence"]["report"]))

        # Native log correspondence: logs exist, hashes match, native-terminal bound to run_id/plan_id.
        self.assertTrue(comp["logs"]["worker_stdout"])
        for entry in comp["logs"]["worker_stdout"]:
            raw = Path(entry["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
            self.assertTrue(Path(entry["path"]).is_relative_to(run_dir))
        self.assertIs(comp["native_terminal_verified"], True)
        nt_raw = json.loads((run_dir / "native-terminal-1.json").read_text(encoding="utf-8"))
        self.assertEqual(nt_raw["run_id"], run_id)
        self.assertEqual(nt_raw["plan_id"], pf["plan_digest"])

        # Archive candidate adapter with explicit confirmation; parent base never replaced.
        cand_digest = comp["candidate"]["artifact_digest"]
        arch_body = {"root": str(self.assets), "arm": "teacher", "expected_artifact_digest": cand_digest,
                     "expected_plan_digest": pf["plan_digest"], "confirmed": True, "note": "fixture negative archive"}
        # Stale artifact / plan digest rejected.
        self.assertEqual(self.client.post(f"{self.run_base(pid)}/{run_id}/archive",
                                          json={**arch_body, "expected_artifact_digest": "1" * 64}).status_code, 409)
        self.assertEqual(self.client.post(f"{self.run_base(pid)}/{run_id}/archive",
                                          json={**arch_body, "expected_plan_digest": "2" * 64}).status_code, 409)

        ar = self.client.post(f"{self.run_base(pid)}/{run_id}/archive", json=arch_body)
        self.assertEqual(ar.status_code, 200, ar.text)
        archive = ar.json()
        self.assertIs(archive["base_replaced"], False)
        self.assertIs(archive["base_model_unchanged"], True)
        self.assertEqual(archive["adoption_decision"], "ARCHIVE_ONLY_NO_BASE_REPLACEMENT")
        self.assertEqual(archive["quality_status"], comp["quality_status"])
        self.assertEqual(archive["adoption_status"], "ARCHIVED_NEGATIVE" if comp["quality_status"] in ("NEGATIVE", "INCOMPARABLE")
                         else ("ARCHIVED_UNEVALUATED" if comp["quality_status"] == "UNEVALUATED" else "ARCHIVED_CANDIDATE"))
        ar2 = self.client.post(f"{self.run_base(pid)}/{run_id}/archive", json=arch_body).json()
        self.assertEqual(ar2["asset_id"], archive["asset_id"])
        self.assertIs(ar2["replayed"], True)
        # Original fixture base model bytes unchanged.
        self.assertEqual(model_file_snapshot(str(base_dir))["content_digest"], base_digest_before)

        # New-process reload probe on archived adapter via HTTP route.
        rl = self.client.post(f"/api/v1/projects/{pid}/studio/assets/reload", json={
            "root": str(self.assets), "asset_id": archive["asset_id"], "prompt": "fit_src",
            "mode": "new_process", "expected_artifact_digest": cand_digest})
        self.assertEqual(rl.status_code, 200, rl.text)
        rlb = rl.json()
        self.assertEqual(rlb["mode"], "new_process")
        self.assertIs(rlb["process_isolated"], True)
        self.assertEqual(rlb["server_pid"], os.getpid())
        self.assertNotEqual(rlb["child_pid"], rlb["server_pid"])
        self.assertIsInstance(rlb["child_pid"], int)
        self.assertIs(rlb["receipt"]["finite"], True)
        self.assertIs(rlb["receipt"]["selected_model_qualified"], False)
        self.assertEqual(rlb["receipt"]["artifact_digest"], cand_digest)
        rc_body = {k: v for k, v in rlb["receipt"].items() if k != "receipt_digest"}
        self.assertEqual(digest(rc_body), rlb["receipt_digest"])
        # Stale expected_artifact_digest on reload rejected (400), not success.
        self.assertEqual(self.client.post(f"/api/v1/projects/{pid}/studio/assets/reload", json={
            "root": str(self.assets), "asset_id": archive["asset_id"], "prompt": "fit_src",
            "mode": "new_process", "expected_artifact_digest": "3" * 64}).status_code, 400)

        # Cross-process persistence: fresh ApplicationService instance sees run and persisted archive decision.
        svc2 = ApplicationService(self.service.root, approved_roots=[self.assets])
        c2 = TestClient(create_app(svc2), base_url="http://127.0.0.1")
        st2 = c2.get(f"{self.run_base(pid)}/{run_id}").json()
        self.assertEqual(st2["state"], "COMPLETE")
        self.assertEqual(st2["adoption_status"], archive["adoption_status"])
        self.assertEqual(st2["quality_status"], comp["quality_status"])
        alist = c2.get(f"{self.run_base(pid)}/{run_id}/archives").json()
        self.assertEqual(alist["count"], 1)
        self.assertEqual(alist["records"][0]["asset_id"], archive["asset_id"])

        # Corrupt RUN source export -> status never shows artifact VERIFIED and archive refused;
        # immutable archived copy remains byte-verified and reloadable until its own bytes are touched.
        run_export = Path(comp["candidate"]["export_path"])
        (run_export / "adapter_model.safetensors").write_bytes(b"corrupted-run-export")
        st_bad = self.client.get(f"{self.run_base(pid)}/{run_id}").json()
        self.assertEqual(st_bad["artifact_status"], "MISSING_OR_CHANGED")
        self.assertEqual(st_bad["comparison"]["artifact_status"], "MISSING_OR_CHANGED")
        # Archive teacher again on corrupt run source must refuse (even though a prior archive exists).
        self.assertEqual(self.client.post(f"{self.run_base(pid)}/{run_id}/archive", json=arch_body).status_code, 400)
        rl_copy = self.client.post(f"/api/v1/projects/{pid}/studio/assets/reload", json={
            "root": str(self.assets), "asset_id": archive["asset_id"], "prompt": "fit_src",
            "mode": "new_process", "expected_artifact_digest": cand_digest})
        self.assertEqual(rl_copy.status_code, 200, rl_copy.text)

        # Now corrupt the registered archived adapter itself: reload probe and status fail closed.
        (Path(archive["path"]) / "adapter_config.json").write_text('{"corrupted": true}', encoding="utf-8")
        rl_fail = self.client.post(f"/api/v1/projects/{pid}/studio/assets/reload", json={
            "root": str(self.assets), "asset_id": archive["asset_id"], "prompt": "fit_src",
            "mode": "new_process", "expected_artifact_digest": cand_digest})
        self.assertEqual(rl_fail.status_code, 400, rl_fail.text)
        ast = self.client.post(f"/api/v1/projects/{pid}/studio/assets/status",
                               json={"root": str(self.assets), "asset_id": archive["asset_id"]}).json()
        self.assertEqual(ast["record"]["availability"], "MISSING_OR_CHANGED")
        self.assertIs(ast["runnable"], False)
        self.service.stop_run_supervisor(timeout=15.0)

    @unittest.skipUnless(HAS_NATIVE, "native CPU training runtime not installed")
    def test_comparison_missing_sentence_chrfpp_never_classified_positive(self):
        from xmodel_ext.contracts import canonical
        from xmodel_ext.contracts.identity import StageReceipt
        from xmodel_ext.workflow.service import (
            _t05b_build_summary, _t05b_load_submission, _t05b_preflight_record,
        )

        pid = self.project("sentence-component-required")
        selection_id = self.bind_selection(pid)
        pf = self.fixture_preflight(pid, selection_id=selection_id)
        r = self.client.post(self.run_base(pid), json={
            "request_key": "t05b-missing-sentence-ds", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": True})
        self.assertEqual(r.status_code, 200, r.text)
        run_id = r.json()["run_id"]
        done = self.wait_terminal(pid, run_id)
        self.assertEqual(done["state"], "COMPLETE", done.get("detail"))

        # Real persisted fixture run row and verified compare stage receipt from disk.
        row, run_dir, sub = _t05b_load_submission(self.service, run_id)
        self.assertEqual(sub.get("kind"), "fixture")
        pf_record = _t05b_preflight_record(self.service, sub)
        baseline = _t05b_build_summary(self.service, row, run_dir, sub, pf_record)
        self.assertEqual(baseline["evaluation_status"], "EVALUATED")

        real_cmp_entry = next(s["receipt"] for s in row["stages"] if s["stage_id"] == "compare")
        cmp_file_before = (Path(run_dir) / real_cmp_entry["path"]).read_bytes()
        real_body = json.loads(cmp_file_before.decode("utf-8"))

        def summary_with_sentence_case(tag, sentence_deltas, *, comparable=True):
            # Clearly synthetic in-memory missing-component mutation of the real fixture run row:
            # mutated compare evidence goes to a separate non-committed file referenced ONLY by an
            # in-memory copy of the row; real committed run files and SQLite rows stay untouched.
            body = copy.deepcopy(real_body)
            metrics = {}
            for d in ("zh-my", "my-zh"):
                m = dict(body["evidence"]["report"]["metrics"].get(d) or {})
                m.update({"n": 1, "candidate_minus_reference_chrfpp": 2.0,
                          "candidate_semantic_status": "REVIEWED"})
                ds = sentence_deltas.get(d)
                if ds is None:
                    m.pop("candidate_minus_reference_sentence_chrfpp", None)
                    m.pop("delta_sentence_chrfpp", None)
                else:
                    m["candidate_minus_reference_sentence_chrfpp"] = ds
                metrics[d] = m
            report = {**body["evidence"]["report"], "comparable": comparable,
                      "reasons": [] if comparable else ["SYNTHETIC_IN_MEMORY_MUTATION_NOT_COMPARABLE"],
                      "metrics": metrics}
            ev = {**body["evidence"], "report": report,
                  "receipt": {**body["evidence"]["receipt"], "result_digest": digest(report),
                              "comparable": report["comparable"],
                              "budget_digest": report.get("budget")}}
            body["evidence"] = ev
            raw = canonical(body)
            rel_name = f"compare-synthetic-mutation-{tag}.json"
            (Path(run_dir) / rel_name).write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()

            entry = copy.deepcopy(real_cmp_entry)
            entry.update({"path": rel_name, "sha256": sha, "bytes": len(raw), "evidence": ev})
            sr_old = entry["stage_receipt"]
            sr = StageReceipt(sr_old["run_digest"], sr_old["namespace"], sr_old["stage_id"],
                              sr_old["stage_input_digest"], sr_old["adapter_version"],
                              tuple(sr_old["upstream_receipt_digests"]), (sha,), sr_old["status"])
            entry["stage_receipt"] = {**sr_old, "artifact_digests": [sha]}
            entry["receipt_digest"] = sr.identity

            row_mut = copy.deepcopy(row)
            for s in row_mut["stages"]:
                if s["stage_id"] == "compare":
                    s["receipt"] = entry
            return _t05b_build_summary(self.service, row_mut, run_dir, sub, pf_record)

        # Positive control: dc>0, ds>0, non-degraded on both directions still classifies POSITIVE.
        pos = summary_with_sentence_case("both-present", {"zh-my": 1.5, "my-zh": 1.4})
        self.assertEqual(pos["quality_status"], "POSITIVE", pos["reasons"])
        self.assertNotIn("SENTENCE_COMPONENT_MISSING", pos["reasons"])

        # Missing delta_sentence_chrfpp on zh-my must NOT be treated as non-regressing/POSITIVE.
        missing = summary_with_sentence_case("zh-my-missing", {"zh-my": None, "my-zh": 1.4})
        self.assertIsNone(missing["directions"]["zh-my"]["delta_sentence_chrfpp"])
        self.assertEqual(missing["directions"]["zh-my"]["delta_corpus_chrfpp"], 2.0)
        self.assertNotEqual(missing["quality_status"], "POSITIVE")
        self.assertEqual(missing["quality_status"], "MIXED")
        self.assertIn("SENTENCE_COMPONENT_MISSING", missing["reasons"])
        self.assertIn("SENTENCE_COMPONENT_MISSING", missing["directions"]["zh-my"]["reasons"])
        self.assertNotIn("SENTENCE_COMPONENT_MISSING", missing["directions"]["my-zh"]["reasons"])

        # Legacy other statuses preserved: negative ds -> MIXED, incomparable -> INCOMPARABLE.
        neg_ds = summary_with_sentence_case("one-neg", {"zh-my": -0.5, "my-zh": 1.4})
        self.assertEqual(neg_ds["quality_status"], "MIXED")
        self.assertNotIn("SENTENCE_COMPONENT_MISSING", neg_ds["reasons"])
        inc = summary_with_sentence_case("incomparable", {"zh-my": None, "my-zh": 1.4}, comparable=False)
        self.assertEqual(inc["quality_status"], "INCOMPARABLE")

        # Persisted run evidence on disk/DB was never replaced by the synthetic mutation.
        self.assertEqual((Path(run_dir) / real_cmp_entry["path"]).read_bytes(), cmp_file_before)
        after = self.client.get(f"{self.run_base(pid)}/{run_id}/comparison")
        self.assertEqual(after.status_code, 200, after.text)
        self.assertEqual(after.json()["quality_status"], baseline["quality_status"])
        self.assertEqual(after.json()["comparison_receipt_digest"], baseline["comparison_receipt_digest"])

    @unittest.skipUnless(HAS_NATIVE, "native CPU training runtime not installed")
    def test_interrupt_unevaluated_archive_and_http_resume_skips_committed_stages(self):
        pid = self.project("interrupt-unevaluated")
        pf = self.fixture_preflight(pid, selection_id=None,
                                    overrides={"rank": 4, "max_steps": 2, "learning_rate": 0.0001})
        sub = self.client.post(self.run_base(pid), json={
            "request_key": "t05b-interrupt-resume", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": False})
        self.assertEqual(sub.status_code, 200, sub.text)
        run_id = sub.json()["run_id"]
        plan_id = sub.json()["plan_id"]

        # Supervise in a dedicated supervisor thread and kill the real worker once reference_sft committed.
        sup = RunSupervisor(self.service, lease_ttl=30, poll_interval=0.03, idle_interval=0.05)
        self.addCleanup(sup.stop, 10.0)
        errs = []
        def run_sup():
            try:
                sup.supervise_run(run_id, expected_plan_id=plan_id, lease_ttl=30, timeout=150)
            except BaseException as exc:  # pragma: no cover - diagnostics
                errs.append(exc)
        t = threading.Thread(target=run_sup, daemon=True)
        t.start()
        run_dir = Path(self.service.root) / "runs" / run_id
        killed = False
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            row = self.service.store.run(run_id)
            committed = [s["stage_id"] for s in row["stages"]]
            if "reference_sft" in committed and row["state"] == "RUNNING":
                proc = (sup._active.get(run_id) or {}).get("proc")
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    killed = True
                    break
            time.sleep(0.05)
        self.assertTrue(killed, "worker never reached reference_sft commit for external kill")
        t.join(timeout=60)
        self.assertFalse(t.is_alive(), errs)
        self.assertEqual(errs, [], errs)

        st = self.client.get(f"{self.run_base(pid)}/{run_id}").json()
        self.assertEqual(st["state"], "INTERRUPTED", st.get("detail"))
        self.assertEqual(st["training_status"], "INTERRUPTED")
        self.assertEqual(st["quality_status"], "UNEVALUATED")
        self.assertIs(st["recovery_required"], True)

        # Unevaluated negative/interrupted artifact CAN be archived for committed reference arm without base replacement.
        comp = self.client.get(f"{self.run_base(pid)}/{run_id}/comparison").json()
        self.assertTrue(comp["reference"]["committed"])
        self.assertTrue(comp["reference"]["verified"], comp)
        self.assertIsNone(comp["candidate"]["artifact_digest"] if not comp["candidate"]["committed"] else None)
        ref_digest = comp["reference"]["artifact_digest"]
        ar = self.client.post(f"{self.run_base(pid)}/{run_id}/archive", json={
            "root": str(self.assets), "arm": "reference", "expected_artifact_digest": ref_digest,
            "expected_plan_digest": pf["plan_digest"], "confirmed": True, "note": "unevaluated reference archive"})
        self.assertEqual(ar.status_code, 200, ar.text)
        arb = ar.json()
        self.assertEqual(arb["quality_status"], "UNEVALUATED")
        self.assertEqual(arb["evaluation_status"], "UNEVALUATED")
        self.assertEqual(arb["adoption_status"], "ARCHIVED_UNEVALUATED")
        self.assertEqual(arb["training_status"], "INTERRUPTED")
        self.assertIs(arb["base_replaced"], False)
        self.assertIsNone(arb["evaluation_digest"], "unevaluated archive must not fabricate an evaluation digest")

        # HTTP resume with expected plan digest skips committed reference_sft and reaches COMPLETE.
        wrong = self.client.post(f"{self.run_base(pid)}/{run_id}/resume",
                                 json={"expected_plan_digest": "0" * 64, "background": False})
        self.assertEqual(wrong.status_code, 400)
        ok = self.client.post(f"{self.run_base(pid)}/{run_id}/resume",
                              json={"expected_plan_digest": pf["plan_digest"], "background": False})
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(ok.json()["state"], "QUEUED")

        fin = self.service.supervise_run(run_id, expected_plan_id=plan_id, lease_ttl=60, timeout=180)
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        fin_view = self.client.get(f"{self.run_base(pid)}/{run_id}").json()
        self.assertEqual(fin_view["training_status"], "COMPLETE")
        self.assertNotEqual(fin_view["quality_status"], "UNEVALUATED", "completed fixture should have verified compare")
        committed_events = [e for e in fin["events"] if e["kind"] == "STAGE_COMMITTED"]
        self.assertEqual(len(committed_events), 11, "resumed run must not duplicate committed stage writes")
        # Archived decision for reference arm remains persisted independently.
        self.assertEqual(fin_view["adoption_status"], "ARCHIVED_UNEVALUATED")
        self.service.stop_run_supervisor(timeout=15.0)


if __name__ == "__main__":
    unittest.main()
