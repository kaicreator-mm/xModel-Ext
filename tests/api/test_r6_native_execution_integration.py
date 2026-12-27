"""R6 native handler registry and stock create_app dispatch integration tests.

CPU-only, no GPU, no optimizer step, never launches native_hf training worker Popen.
Stock `create_app(svc)` is used without custom handler injection arguments; fail-closed
native attempts run in the real 06A child worker and stop before job dir / Popen creation.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from xmodel_ext.adapters.training.native_hf import _tokenizer_obj_digest
from xmodel_ext.api import create_app
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.workflow.df13_arms import student_ref
from xmodel_ext.workflow.engine import default_cpu_engineering_handlers
from xmodel_ext.workflow.hymt import compile_hymt_effective_config
from xmodel_ext.workflow.service import (
    ApplicationService, PlanCompilerGateError, _06a_validate_handler_bindings,
    _NATIVE_WORKER_CONFIG_ENV, _native_static_bindings_for_persist,
    register_native_dag_handler, register_native_service_configurator,
    registered_native_dag_handler_names, unregister_native_dag_handler,
    unregister_native_service_configurators,
)


def _eng_node(nid, *, deps=(), params=None, capability="engineering.cpu_scripted"):
    n = {
        "id": nid, "kind": "capability", "capability": capability,
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": params if params is not None else {"emit": {"tag": nid}},
    }
    if deps:
        n["depends_on"] = list(deps)
    return n


def _external_node(nid, deps):
    return {
        "id": nid, "kind": "external", "depends_on": list(deps),
        "handoff": {"channel": "local_folder"},
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"receipt": {"type": "DatasetRevision"}}, "inputs": {},
    }


def _write_tiny_tokenizer_dir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 16,
        "eos_token_id": 2, "bos_token_id": 1, "pad_token_id": 0,
    }), encoding="utf-8")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7,
             "e": 8, "f": 9, "g": 10, "h": 11, "i": 12, "j": 13, "k": 14, "l": 15}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] + ':' + m['content'] + '</s>' }}{% endfor %}"
    tok.save_pretrained(str(d))
    import torch
    from safetensors.torch import save_file
    save_file({"model.embed_tokens.weight": torch.zeros(16, 16)}, str(d / "model.safetensors"))
    return d


class R6NativeExecutionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self._cleanup)
        self.pid = self.svc.create_project("native-r6", "translation")["id"]
        self.other_pid = self.svc.create_project("native-r6-other", "translation")["id"]

        def forbidden(*args, **kwargs):
            raise AssertionError("must never probe GPU environments or legacy preflight")

        self.svc.environment_probe = forbidden
        self.svc.plan_preflight = forbidden
        self.svc.environments.probe = forbidden

        # Pure stock create_app without custom handler wiring arguments.
        self.app = create_app(self.svc)
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        self.base = f"/api/v1/projects/{self.pid}"

    def _cleanup(self):
        self.svc.stop_run_supervisor(timeout=15.0)
        self.svc.close()

    def _pin_custom_plan(self, nodes, template_id="native-int-dag", suffix="1"):
        t = TemplateRevision(
            project_id=self.pid, template_id=template_id, revision=1, title="Native Integration DAG",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes,
            parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        r_tpl = self.client.post(f"{self.base}/templates", json={"template": t.to_dict(), "expected_revision": 0})
        if r_tpl.status_code not in (200, 201):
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
            "request_key": "cf-" + template_id + "-" + suffix})
        self.assertEqual(r_conf.status_code, 200, r_conf.text)
        return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
                "confirmation_id": r_conf.json()["confirmation_id"]}

    def _hold(self, info, key):
        r = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        self.assertEqual(r.status_code, 202, r.text)
        body = r.json()
        self.assertEqual(body["state"], "HOLD")
        self.assertIs(body["training_authorized"], False)
        return body

    def _dispatch(self, info, hold, payload):
        return self.client.post(
            f"{self.base}/plans/{info['plan_id']}/runs/{hold['run_id']}/dispatch", json=payload)

    def _assert_not_materialized(self, run_id):
        self.assertIsNone(self.svc.store.dag_run(run_id, required=False))
        self.assertFalse((self.svc.root / "runs" / run_id / "submission.json").exists())

    def _assert_no_native_launch_artifacts(self, run_id):
        run_dir = self.svc.root / "runs" / run_id
        self.assertFalse((run_dir / "native-hf").exists(), "native-hf output dir must not be created")
        self.assertFalse((run_dir / "native-hf-jobs").exists(), "native-hf job dir must not be created")
        self.assertEqual(list(run_dir.rglob("job.json")), [])
        self.assertEqual(list(run_dir.rglob("native-terminal.json")), [])

    # ------------------------------------------------------------------
    # Registry & allowlist boundaries
    # ------------------------------------------------------------------

    def test_01_cpu_engineering_mode_and_defaults_unchanged(self):
        self.assertEqual(sorted(default_cpu_engineering_handlers()),
                         ["engineering.cpu_scripted", "engineering.merge", "engineering.pass"])
        # R6 delta P1-02: the registry additionally holds the real default handlers named
        # after their template capabilities; the CPU engineering default map is unchanged.
        from xmodel_ext.workflow.handlers import EXECUTION_HANDLER_NAMES
        self.assertEqual(registered_native_dag_handler_names(), sorted([
            "native_hf.train", "r41.d1.mine_fit_errors", "r41.d2.preference_pair",
            *EXECUTION_HANDLER_NAMES]))
        with self.assertRaises(ValueError):
            _06a_validate_handler_bindings({"training.j_continue": "native_hf.train"})
        self.assertEqual(
            _06a_validate_handler_bindings({"training.j_continue": "engineering.pass"}),
            {"training.j_continue": "engineering.pass"})

        info = self._pin_custom_plan([_eng_node("j-node")], "native-cpu-default")
        h1 = self._hold(info, "rk-cpu-rej-native")
        r = self._dispatch(info, h1, {
            "confirmed": True, "execution_mode": "cpu_engineering", "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r.status_code, 400, r.text)
        self._assert_not_materialized(h1["run_id"])

        # Default omitted execution_mode also stays CPU engineering-only.
        h2 = self._hold(info, "rk-cpu-rej-native-default")
        r2 = self._dispatch(info, h2, {
            "confirmed": True, "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r2.status_code, 400, r2.text)
        self._assert_not_materialized(h2["run_id"])

        # Arbitrary gpu_training execution_mode stays 409 (not accepted as native alias).
        h3 = self._hold(info, "rk-gpu-training-mode")
        r3 = self._dispatch(info, h3, {
            "confirmed": True, "execution_mode": "gpu_training", "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r3.status_code, 409, r3.text)
        self._assert_not_materialized(h3["run_id"])

        # Pure CPU engineering fixture still runs to COMPLETE without native permission.
        h4 = self._hold(info, "rk-cpu-ok")
        r4 = self._dispatch(info, h4, {
            "confirmed": True, "background": False,
            "handler_bindings": {"j-node": "engineering.pass"}})
        self.assertEqual(r4.status_code, 202, r4.text)
        done = self.svc.supervise_run(h4["run_id"], timeout=60)
        self.assertEqual(done["state"], "COMPLETE", done)
        v = self.client.get(f"{self.base}/runs/{h4['run_id']}").json()
        self.assertIs(v["training_authorized"], False)
        self.assertIs(v["native_training"], False)
        self.assertIs(v["cpu_engineering"], True)

    def test_02_native_mode_rejects_non_native_arbitrary_and_unregistered_names(self):
        info = self._pin_custom_plan([_eng_node("j-node")], "native-bad-names")
        bad_values = [
            "engineering.pass", "engineering.merge", "engineering.cpu_scripted",
            "evil.module:fn", "os.system", "/tmp/handler.py", "C:\\handlers\\x.py",
            "native_hf", "preference.cpo", "NATIVE_HF.TRAIN", "native_hf.train ",
            "subprocess.Popen", "",
        ]
        for i, val in enumerate(bad_values):
            h = self._hold(info, f"rk-bad-hb-{i}")
            r = self._dispatch(info, h, {
                "confirmed": True, "execution_mode": "native_hf", "background": False,
                "handler_bindings": {"j-node": val}})
            self.assertEqual(r.status_code, 400, f"{val!r}: {r.text}")
            self._assert_not_materialized(h["run_id"])

        # Non-string binding value via direct service validator also rejected.
        for bad in (123, None, {"handler": "native_hf.train"}, ["native_hf.train"], True):
            with self.assertRaises(ValueError):
                _06a_validate_handler_bindings({"j-node": bad}, execution_mode="native_hf")

        # Native mode must explicitly bind native handlers (empty/missing refused).
        for empty_hb in (None, {}):
            h = self._hold(info, f"rk-empty-hb-{empty_hb}")
            r = self._dispatch(info, h, {
                "confirmed": True, "execution_mode": "native_hf", "background": False,
                "handler_bindings": empty_hb})
            self.assertIn(r.status_code, (400, 409), r.text)
            self._assert_not_materialized(h["run_id"])

        # Confirmation still required in native mode.
        h_nc = self._hold(info, "rk-native-unconfirmed")
        r_nc = self._dispatch(info, h_nc, {
            "confirmed": False, "execution_mode": "native_hf", "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r_nc.status_code, 409, r_nc.text)
        self._assert_not_materialized(h_nc["run_id"])

        # Invalid credential JSON shape rejected before run materialization.
        h_cr = self._hold(info, "rk-native-bad-cred-shape")
        r_cr = self._dispatch(info, h_cr, {
            "confirmed": True, "execution_mode": "native_hf", "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}, "credential": "bad-shape"})
        self.assertEqual(r_cr.status_code, 422, r_cr.text)  # StrictBody credential: dict|None
        self._assert_not_materialized(h_cr["run_id"])

    def test_03_controlled_registration_seam_for_future_d1_d2(self):
        name = "preference.registration_seam_fixture"
        self.addCleanup(lambda: unregister_native_dag_handler(name))

        def factory(service, bindings, *, store=None, launch_fn=None):
            def handler(ctx):
                return {"fixture_only": True, "service_bound": service is not None,
                        "param_echo": (bindings or {}).get("tag")}
            return handler

        register_native_dag_handler(name, factory)
        self.assertIn(name, registered_native_dag_handler_names())
        self.assertEqual(
            _06a_validate_handler_bindings({"d1": name}, execution_mode="native_hf"),
            {"d1": name})
        # Still never allowed in CPU engineering mode.
        with self.assertRaises(ValueError):
            _06a_validate_handler_bindings({"d1": name}, execution_mode="cpu_engineering")

        with self.assertRaises(ValueError):
            register_native_dag_handler(name, factory)  # duplicate without replace
        for bad_name in ("evil/name", "a.b:c", "engineering.pass", "singleword", "", None, 123):
            with self.assertRaises(ValueError):
                register_native_dag_handler(bad_name, factory)
        for bad_factory in ("not-callable", "pkg.mod:fn", None, 42):
            with self.assertRaises(ValueError):
                register_native_dag_handler("preference.other_seam", bad_factory)

        unregister_native_dag_handler(name)
        self.assertNotIn(name, registered_native_dag_handler_names())
        with self.assertRaises(ValueError):
            _06a_validate_handler_bindings({"d1": name}, execution_mode="native_hf")

    # ------------------------------------------------------------------
    # Live admission / confirmation / FIT credential recheck on native dispatch
    # ------------------------------------------------------------------

    def test_04_native_dispatch_live_admission_recheck_fail_closed(self):
        info = self._pin_custom_plan([_eng_node("j-node")], "native-live-recheck")
        h = self._hold(info, "rk-native-live-recheck")

        # Simulate FIT-admitted preflight whose live submission re-verification fails
        # (missing/expired FIT credential): dispatch must refuse 409 with zero runs rows.
        with patch("xmodel_ext.workflow.service._05c_preflight_has_fit_admission", return_value=True), \
                patch("xmodel_ext.workflow.service._05c_compiler") as mc:
            mc.return_value.verify_run_submission.return_value = {
                "ok": False, "accepted_for_dispatch": False, "reasons": ["FIT_CREDENTIAL_REQUIRED"]}
            r = self._dispatch(info, h, {
                "confirmed": True, "execution_mode": "native_hf", "background": False,
                "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("FIT_CREDENTIAL_REQUIRED", r.text)
        self._assert_not_materialized(h["run_id"])

        # Unconfirmed or cross-plan confirmation also fails closed.
        r_bad_c = self.client.post(
            f"{self.base}/plans/{info['plan_id']}/runs/{h['run_id']}/dispatch",
            json={"confirmed": True, "confirmation_id": "nonexistent-confirmation",
                  "execution_mode": "native_hf", "background": False,
                  "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r_bad_c.status_code, 409, r_bad_c.text)
        self._assert_not_materialized(h["run_id"])

    # ------------------------------------------------------------------
    # Stock create_app end-to-end native_hf dispatch in real child worker
    # ------------------------------------------------------------------

    def test_05_stock_create_app_native_dispatch_fails_closed_before_probe_job_or_popen(self):
        mdir = _write_tiny_tokenizer_dir(self.root / "models" / "tiny-base")
        # Server-owned native static config includes model_dir inside approved_roots and
        # approve_gpu=True for case B; browser only selects the handler registered name.
        info = self._pin_custom_plan([_eng_node("j-node")], "native-e2e-fail-closed")

        # Case A: stock server defaults (no approve_gpu, no probe) -> EXPLICIT_GPU_APPROVAL_REQUIRED.
        h_a = self._hold(info, "rk-native-e2e-a")
        r_a = self._dispatch(info, h_a, {
            "confirmed": True, "execution_mode": "native_hf", "background": False,
            "handler_bindings": {"j-node": "native_hf.train"}})
        self.assertEqual(r_a.status_code, 202, r_a.text)
        rid_a = h_a["run_id"]
        self.assertEqual(self.svc.store.run(rid_a)["state"], "QUEUED")
        done_a = self.svc.supervise_run(rid_a, timeout=90)
        self.assertEqual(self.svc.store.run(rid_a)["state"], "FAILED")
        tasks_a = self.svc.store.dag_tasks(rid_a)
        tj_a = next(t for t in tasks_a if t["task_id"] == "j-node")
        self.assertEqual(tj_a["status"], "FAILED")
        self.assertIn("EXPLICIT_GPU_APPROVAL_REQUIRED", tj_a.get("block_reason") or "")
        self._assert_no_native_launch_artifacts(rid_a)

        run_dir_a = self.svc.root / "runs" / rid_a
        sub_a = json.loads((run_dir_a / "submission.json").read_text(encoding="utf-8"))
        self.assertEqual(sub_a["namespace"], "application")
        self.assertIs(sub_a["native_training"], True)
        self.assertIs(sub_a["training_authorized"], False)
        self.assertEqual(sub_a["binding"]["handler_bindings"], {"j-node": "native_hf.train"})

        v_a = self.client.get(f"{self.base}/runs/{rid_a}").json()
        self.assertEqual(v_a["execution_mode"], "native_hf")
        self.assertIs(v_a["training_authorized"], False)
        self.assertIs(v_a["cpu_engineering"], False)
        self.assertIs(v_a["gpu_allocated"], False)
        self.assertIs(done_a["training_authorized"], False) if isinstance(done_a, dict) and "training_authorized" in done_a else None

        # Case B: server sets approve_gpu=True and model_dir, but NO queue_idle_probe ->
        # child worker fails with QUEUE_IDLE_PROBE_REQUIRED before creating any job dir/Popen.
        self.svc.native_handler_options = {
            "native_hf.train": {"approve_gpu": True, "model_dir": str(mdir)},
        }
        self.addCleanup(lambda: setattr(self.svc, "native_handler_options", {}))
        h_b = self._hold(info, "rk-native-e2e-b")
        r_b = self._dispatch(info, h_b, {
            "confirmed": True, "execution_mode": "native_hf", "background": False,
            # Capability-key binding (not only task_id) resolves too.
            "handler_bindings": {"engineering.cpu_scripted": "native_hf.train"}})
        self.assertEqual(r_b.status_code, 202, r_b.text)
        rid_b = h_b["run_id"]
        self.svc.supervise_run(rid_b, timeout=90)
        self.assertEqual(self.svc.store.run(rid_b)["state"], "FAILED")
        tj_b = next(t for t in self.svc.store.dag_tasks(rid_b) if t["task_id"] == "j-node")
        self.assertEqual(tj_b["status"], "FAILED")
        self.assertIn("QUEUE_IDLE_PROBE_REQUIRED", tj_b.get("block_reason") or "")
        self._assert_no_native_launch_artifacts(rid_b)

        # Case C: approve_gpu=True + probe callable present in-process server config, but
        # missing FIT credentials -> FIT_CREDENTIALS_REQUIRED before probe/Popen/job dir.
        # Use in-process native handler construction to exercise server-only probe callable.
        probe_calls = []
        self.svc.queue_idle_probe = lambda: (probe_calls.append(1) or {"idle": True})
        self.addCleanup(lambda: setattr(self.svc, "queue_idle_probe", None))
        handlers_c = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {"approve_gpu": True, "model_dir": str(mdir)}})
        h_c = handlers_c["native_hf.train"]
        run_dir_c = Path(self.svc.root) / "runs" / "inproc-fit-gate"
        eff = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 32, "alpha": 64, "dtype": "float16"},
            device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
            profile="1.8b", project_id=self.pid).to_dict()
        with self.assertRaises(Exception) as cm_c:
            h_c({"run_id": "inproc-c", "task_id": "j-node", "attempt": 1,
                 "run_dir": str(run_dir_c), "inputs": {"effective_config": eff},
                 "parameters": {}, "check": None})
        self.assertIn("FIT_CREDENTIALS_REQUIRED", str(cm_c.exception))
        self.assertEqual(probe_calls, [], "probe must not run when FIT gate fails first")
        self.assertFalse((run_dir_c / "native-hf").exists())

    def test_06_inprocess_native_handler_bridges_tokenizer_and_reuses_hymt_launch_contract(self):
        mdir = _write_tiny_tokenizer_dir(self.root / "models" / "tiny-bridge")
        outside_dir = _write_tiny_tokenizer_dir(Path(tempfile.mkdtemp(prefix="outside-approved-")))

        obj_tok = PreTrainedTokenizerFast.from_pretrained(str(mdir))
        obj_dg = _tokenizer_obj_digest(obj_tok)
        legacy_dg = student_ref(mdir).tokenizer_digest
        self.assertNotEqual(obj_dg, legacy_dg)

        eff = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 32, "alpha": 64, "dtype": "float16"},
            device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
            profile="1.8b", project_id=self.pid).to_dict()
        from xmodel_ext.contracts.studio import StartRef
        sr = StartRef(project_id=self.pid, label="J@3200", step=3200,
                      content_digest="a" * 64, base_digest="b" * 64,
                      tokenizer_digest=legacy_dg,
                      adapter="continue_J_weights_reset_optimizer")

        captured = []

        def fake_launch(job, **kwargs):
            captured.append((job, kwargs))
            return {"ok": False, "status": "CAPTURED_NO_LAUNCH_NO_GPU", "log_path": "none"}

        probe_calls = []
        probe = lambda: (probe_calls.append(1) or {"idle": True})

        srv_bindings = {
            "approve_gpu": True, "allow_cpu_fixture": False, "model_dir": str(mdir),
            "effective_config": eff, "fit_credentials": [{"vid": "c" * 64}],
            "start_ref": sr.to_dict(), "queue_idle_probe": probe,
        }
        handlers = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": srv_bindings}, launch_fn=fake_launch)
        h = handlers["native_hf.train"]
        run_dir = self.root / "runs" / "inproc-capture"
        out_err = None
        try:
            h({"run_id": "inproc-cap", "task_id": "j-node", "attempt": 1,
               "run_dir": str(run_dir), "inputs": {}, "parameters": {}, "check": None})
        except Exception as exc:
            out_err = exc
        # fake_launch returns ok=False -> hymt raises RuntimeError after capture.
        self.assertIsNotNone(out_err)
        self.assertIn("CAPTURED_NO_LAUNCH_NO_GPU", str(out_err))
        self.assertEqual(len(captured), 1, "launch_fn must be called once through hymt.make_dag_handler")
        job, kwargs = captured[0]
        json.dumps(job)
        self.assertNotIn("queue_idle_probe", job)
        self.assertIs(job["approve_gpu"], True)
        self.assertIs(job["allow_cpu_fixture"], False)
        self.assertEqual(Path(job["model_dir"]).resolve(), Path(mdir).resolve())
        # Production FIT credentials never enter the persisted job mapping; they are
        # handed to the launcher as an in-memory argument (stdin pipe to the 06C worker).
        self.assertNotIn("fit_credentials", job)
        self.assertEqual(kwargs.get("fit_credentials"), [{"vid": "c" * 64}])
        # Tokenizer pin bridged from legacy student_ref digest to canonical 06C obj digest.
        self.assertEqual(job["start_ref"]["tokenizer_digest"], obj_dg)
        self.assertIs(callable(kwargs.get("queue_idle_probe")), True)
        self.assertEqual(probe_calls, [], "pre-gate must not consume the read-only queue probe")

        # Privileged flags in node parameters/facts must NOT override server-controlled gates.
        captured.clear()
        h_bad = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {
                "approve_gpu": False, "model_dir": str(mdir), "queue_idle_probe": probe,
                "fit_credentials": [{"vid": "c" * 64}], "effective_config": eff}},
            launch_fn=fake_launch)["native_hf.train"]
        with self.assertRaises(Exception) as cm_priv:
            h_bad({"run_id": "inproc-priv", "task_id": "j-node", "attempt": 1,
                   "run_dir": str(self.root / "runs" / "inproc-priv"), "inputs": {},
                   "parameters": {"approve_gpu": True, "fit_rows": [{"role": "FIT"}],
                                  "allow_cpu_fixture": True},
                   "check": None})
        self.assertIn("EXPLICIT_GPU_APPROVAL_REQUIRED", str(cm_priv.exception))
        self.assertEqual(captured, [])

        # Wrong tokenizer pin fails closed before launch_fn and before native-hf dir creation.
        bad_sr = dict(sr.to_dict(), tokenizer_digest="9" * 64)
        captured.clear()
        h_wrong_tok = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {**srv_bindings, "start_ref": bad_sr}},
            launch_fn=fake_launch)["native_hf.train"]
        rd_wrong = self.root / "runs" / "inproc-wrong-tok"
        with self.assertRaises(Exception) as cm_tok:
            h_wrong_tok({"run_id": "inproc-wt", "task_id": "j-node", "attempt": 1,
                         "run_dir": str(rd_wrong), "inputs": {}, "parameters": {}, "check": None})
        self.assertIn("WRONG_START_J", str(cm_tok.exception))
        self.assertEqual(captured, [])
        self.assertFalse((rd_wrong / "native-hf").exists())

        # model_dir outside approved_roots rejected (never passed raw to hymt).
        h_out = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {**srv_bindings, "model_dir": str(outside_dir)}},
            launch_fn=fake_launch)["native_hf.train"]
        with self.assertRaises(Exception) as cm_out:
            h_out({"run_id": "inproc-out", "task_id": "j-node", "attempt": 1,
                   "run_dir": str(self.root / "runs" / "inproc-out"), "inputs": {},
                   "parameters": {}, "check": None})
        self.assertEqual(captured, [])

    # ------------------------------------------------------------------
    # Builtin D1/D2 registration, persisted-option secret guard, in-memory callables
    # ------------------------------------------------------------------

    def test_08_builtin_r41_handlers_secret_guard_and_in_memory_callables(self):
        from xmodel_ext.workflow import service as svcmod
        from xmodel_ext.workflow.handlers import EXECUTION_HANDLER_NAMES
        builtins = {"native_hf.train", "r41.d1.mine_fit_errors", "r41.d2.preference_pair",
                    *EXECUTION_HANDLER_NAMES}
        self.assertEqual(set(registered_native_dag_handler_names()), builtins)
        self.assertEqual(set(svcmod._BUILTIN_NATIVE_HANDLER_NAMES), builtins)
        for name in builtins:
            with self.assertRaises(ValueError):
                unregister_native_dag_handler(name)
        # D1/D2 resolve through the native allowlist only (never CPU engineering).
        self.assertEqual(
            _06a_validate_handler_bindings({"D1": "r41.d1.mine_fit_errors",
                                            "D2": "r41.d2.preference_pair"}, execution_mode="native_hf"),
            {"D1": "r41.d1.mine_fit_errors", "D2": "r41.d2.preference_pair"})
        with self.assertRaises(ValueError):
            _06a_validate_handler_bindings({"D1": "r41.d1.mine_fit_errors"})
        view = self.svc.native_handler_registry_view()
        self.assertEqual(set(view["builtin_native_handlers"]), builtins)
        self.assertIn("queue_idle_probe", view["server_configuration_required"])
        self.assertIn("fit_credentials", view["server_configuration_required"])
        self.assertIs(view["training_authorized"], False)

        # Secret-bearing keys are refused anywhere inside options that get persisted.
        for bad in ({"fit_credentials": [{"vid": "a" * 64}]},
                    {"start_ref": {"tokenizer_digest": "b" * 64, "access_token": "x"}},
                    {"d1_fit": {"credential": "hmac-secret"}},
                    {"items": [{"nested": {"api_key": "k"}}]},
                    # Independent review P3: lists of lists, camelCase, dotted and
                    # Unicode-folded spellings must be rejected like the plain key.
                    {"meta": [[{"credential": {"hmac": "k"}}]]},
                    {"meta": [[[{"private_key": "k"}]]]},
                    {"meta": {"PrivateKey": "k"}},
                    {"meta": {"credentİal": "x"}},
                    {"meta": {"passwÖrd": "x"}},
                    {"meta": {"api-key": "k"}},
                    {"meta": {"access.token": "t"}}):
            with self.subTest(bad=bad):
                self.svc.native_handler_options = {"native_hf.train": bad}
                with self.assertRaisesRegex(ValueError, "secret-like key"):
                    _native_static_bindings_for_persist(self.svc)
        # Benign similarly shaped keys still pass.
        self.svc.native_handler_options = {"native_hf.train": {"meta": [[{"opaque_ids": [1, 2]}]],
                                                                     "reference_notes": [], "attempt_count": 0}}
        self.assertEqual(_native_static_bindings_for_persist(self.svc)["native_hf.train"],
                         {"meta": [[{"opaque_ids": [1, 2]}]], "reference_notes": [], "attempt_count": 0})
        self.svc.native_handler_options = {"native_hf.train": {"approve_gpu": True, "queue_id": "r42"}}
        self.assertEqual(_native_static_bindings_for_persist(self.svc),
                         {"native_hf.train": {"approve_gpu": True, "queue_id": "r42"}})

        # In-memory callables are merged into handler bindings and never persisted.
        self.svc.native_handler_callables = {"native_hf.train": {"queue_idle_probe": lambda: {"idle": True}}}
        self.assertTrue(callable(self.svc.native_dag_handlers()["native_hf.train"]))
        self.assertEqual(_native_static_bindings_for_persist(self.svc),
                         {"native_hf.train": {"approve_gpu": True, "queue_id": "r42"}})
        self.svc.native_handler_callables = {"native_hf.train": {"approve_gpu": False}}
        with self.assertRaisesRegex(ValueError, "both static options and in-memory"):
            self.svc.native_dag_handlers(native_bindings=self.svc.native_handler_options)
        self.svc.native_handler_callables = {"native_hf.train": None}
        with self.assertRaises(ValueError):
            self.svc.native_dag_handlers(native_bindings=self.svc.native_handler_options)

    def test_09_in_process_configurator_applies_to_fresh_services(self):
        applied = []

        def configurator(service):
            applied.append(service)
            service.queue_idle_probe = lambda: {"idle": True}

        register_native_service_configurator(configurator)
        self.addCleanup(unregister_native_service_configurators)
        fresh = ApplicationService(str(self.root / "cfg"), approved_roots=[str(self.root)])
        self.addCleanup(fresh.close)
        self.assertIsNone(fresh.queue_idle_probe, "construction stays side-effect free")
        fresh.configure_native_handlers()
        self.assertTrue(callable(fresh.queue_idle_probe))
        self.assertIs(applied[-1], fresh)
        self.assertEqual(self.svc.native_handler_registry_view()["in_process_configurators"], 1)
        for bad in ("pkg.mod:fn", None, 42):
            with self.assertRaises(ValueError):
                register_native_service_configurator(bad)

    def test_10_credential_provider_and_node_parameter_config_travel_in_memory(self):
        mdir = _write_tiny_tokenizer_dir(self.root / "models" / "tiny-prov")
        device = {"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]}
        node_params = {"rank": 8, "max_steps": 2, "warmup_steps": 1, "learning_rate": 1e-4,
                       "adapter": "continue_J_weights_reset_optimizer", "snapshots": [2]}
        provider_calls, probe_calls, captured = [], [], []

        def provider():
            provider_calls.append(os.getpid())
            return [{"vid": "e" * 64, "credential": "PROVIDER-ONLY-SECRET-MARKER"}]

        def fake_launch(job, **kwargs):
            captured.append((job, kwargs))
            return {"ok": False, "status": "CAPTURED_NO_LAUNCH_NO_GPU", "log_path": "none"}

        def busy():
            probe_calls.append(os.getpid())
            return {"idle": False, "queue_id": "r42-queue-v2"}

        server = {"approve_gpu": True, "model_dir": str(mdir), "device": device,
                  "fit_credential_provider": provider}
        ctx = {"run_id": "prov-run", "task_id": "c0", "attempt": 1, "inputs": {},
               "parameters": node_params, "check": None}

        # Real launcher: the busy queue refuses before job dir / Popen, in this process.
        busy_handler = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {**server, "queue_idle_probe": busy}})["native_hf.train"]
        busy_dir = self.root / "runs" / "prov-busy"
        with self.assertRaisesRegex(ValueError, "GPU_QUEUE_NOT_IDLE"):
            busy_handler({**ctx, "run_dir": str(busy_dir)})
        self.assertEqual(provider_calls, [os.getpid()])
        self.assertEqual(probe_calls, [os.getpid()], "read-only probe runs exactly once in the launching process")
        self.assertFalse((busy_dir / "native-hf-jobs").exists())

        # Launch seam capture: credentials and R41 non-training settings travel in memory.
        idle_handler = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {**server, "queue_idle_probe": lambda: {"idle": True}}},
            launch_fn=fake_launch)["native_hf.train"]
        idle_dir = self.root / "runs" / "prov-idle"
        with self.assertRaisesRegex(RuntimeError, "CAPTURED_NO_LAUNCH_NO_GPU"):
            idle_handler({**ctx, "run_dir": str(idle_dir)})
        self.assertEqual(provider_calls, [os.getpid(), os.getpid()])
        job, kwargs = captured[0]
        self.assertNotIn("fit_credentials", job)
        self.assertEqual(kwargs["fit_credentials"],
                         [{"vid": "e" * 64, "credential": "PROVIDER-ONLY-SECRET-MARKER"}])
        self.assertEqual(job["effective_config"]["parameters"]["max_steps"], 2)
        self.assertEqual(job["effective_config"]["parameters"]["learning_rate"], 1e-4)
        self.assertEqual(job["effective_config"]["parameters"]["warmup_steps"], 1)
        self.assertEqual(job["adapter_mode"], "continue_J_weights_reset_optimizer")
        self.assertEqual(list(job["snapshot_steps"]), [2])
        for path in idle_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"PROVIDER-ONLY-SECRET-MARKER", path.read_bytes())

        # Guards run before the provider, the probe and any filesystem write.
        static = {"approve_gpu": True, "model_dir": str(mdir), "device": device,
                  "fit_credentials": [{"vid": "e" * 64}], "queue_idle_probe": lambda: {"idle": True}}
        guard = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": static}, launch_fn=fake_launch)["native_hf.train"]
        for params, code in (
                ({"rank": 8, "max_steps": 800}, "LONG_TRAINING_BUDGET_REFUSED"),
                ({"rank": 8, "max_steps": 2, "emit": {"tag": "x"}}, "UNKNOWN_NODE_PARAMETER"),
                ({"max_steps": 2, "steps": 4}, "AMBIGUOUS_PARAMETER"),
                ({"emit": "x"}, "UNKNOWN_NODE_PARAMETER"),
                ({"rank": 8}, "EFFECTIVE_CONFIG_REQUIRED"),
                ({}, "EFFECTIVE_CONFIG_REQUIRED")):
            with self.subTest(params=params):
                guard_dir = self.root / "runs" / ("guard-" + code + str(len(params)))
                with self.assertRaises(Exception) as cm:
                    guard({**ctx, "parameters": params, "run_dir": str(guard_dir)})
                self.assertIn(code, str(cm.exception))
                self.assertFalse(guard_dir.exists())
        no_device = self.svc.native_dag_handlers(
            native_bindings={"native_hf.train": {k: v for k, v in static.items() if k != "device"}},
            launch_fn=fake_launch)["native_hf.train"]
        with self.assertRaisesRegex(Exception, "DEVICE_REQUIRED"):
            no_device({**ctx, "run_dir": str(self.root / "runs" / "guard-nodevice")})
        self.assertEqual(len(captured), 1, "guards must refuse before any launch")

    def test_11_worker_subprocess_rebuilds_server_configuration_and_refuses_busy_queue(self):
        from xmodel_ext.contracts.studio import compile_effective_config
        mdir = _write_tiny_tokenizer_dir(self.root / "models" / "tiny-e2e-cfg")
        eff = compile_effective_config({"profile": "1.8b", "rank": 8, "max_steps": 2}, "V100",
                                       backend="hymt_hf", project_id=self.pid).to_dict()
        boot_dir = self.root / "bootstrap"
        boot_dir.mkdir()
        marker = self.root / "probe-pid.txt"
        (boot_dir / "r6_native_test_bootstrap.py").write_text(
            "import os\nfrom pathlib import Path\n"
            f"MARKER = {str(marker)!r}\n"
            "def configure(service):\n"
            "    def probe():\n"
            "        Path(MARKER).write_text(str(os.getpid()))\n"
            "        return {'idle': False, 'queue_id': 'r42-queue-v2'}\n"
            "    service.queue_idle_probe = probe\n"
            "    service.native_handler_callables = {'native_hf.train': {'fit_credential_provider': "
            "lambda: [{'vid': 'e' * 64, 'credential': 'WORKER-ONLY-SECRET-MARKER'}]}}\n",
            encoding="utf-8")
        self.svc.native_handler_options = {"native_hf.train": {
            "approve_gpu": True, "model_dir": str(mdir), "effective_config": eff}}
        self.addCleanup(lambda: setattr(self.svc, "native_handler_options", {}))
        info = self._pin_custom_plan([_eng_node("j-node")], "native-e2e-worker-cfg")
        payload = {"confirmed": True, "execution_mode": "native_hf", "background": False,
                   "handler_bindings": {"j-node": "native_hf.train"}}

        hold = self._hold(info, "rk-native-e2e-worker-cfg")
        with patch.dict(os.environ, {"PYTHONPATH": str(boot_dir),
                                     _NATIVE_WORKER_CONFIG_ENV: "r6_native_test_bootstrap:configure"}):
            r = self._dispatch(info, hold, payload)
            self.assertEqual(r.status_code, 202, r.text)
            self.svc.supervise_run(hold["run_id"], timeout=120)
        self.assertEqual(self.svc.store.run(hold["run_id"])["state"], "FAILED")
        task = next(t for t in self.svc.store.dag_tasks(hold["run_id"]) if t["task_id"] == "j-node")
        self.assertEqual(task["status"], "FAILED")
        self.assertIn("GPU_QUEUE_NOT_IDLE", task.get("block_reason") or "")
        self.assertTrue(marker.is_file(), "server-configured probe must run inside the worker process")
        self.assertNotEqual(int(marker.read_text()), os.getpid())
        run_dir = self.svc.root / "runs" / hold["run_id"]
        self.assertFalse((run_dir / "native-hf-jobs").exists(), "busy queue refuses before job dir/Popen")
        self.assertEqual(list(run_dir.rglob("job.json")), [])
        sub = json.loads((run_dir / "submission.json").read_text(encoding="utf-8"))
        self.assertEqual(sub["binding"]["handler_bindings"], {"j-node": "native_hf.train"})
        self.assertEqual(sub["binding"]["native_bindings"]["native_hf.train"]["approve_gpu"], True)
        self.assertNotIn("fit_credential_provider", json.dumps(sub))
        for path in run_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"WORKER-ONLY-SECRET-MARKER", path.read_bytes())

        # A malformed bootstrap spec refuses the worker before any handler runs.
        marker.unlink()
        hold_bad = self._hold(info, "rk-native-e2e-bad-bootstrap")
        with patch.dict(os.environ, {_NATIVE_WORKER_CONFIG_ENV: "evil module:fn"}):
            r_bad = self._dispatch(info, hold_bad, payload)
            self.assertEqual(r_bad.status_code, 202, r_bad.text)
            self.svc.supervise_run(hold_bad["run_id"], timeout=120)
        self.assertIn(self.svc.store.run(hold_bad["run_id"])["state"], ("FAILED", "INTERRUPTED"))
        self.assertFalse(marker.exists())
        self.assertTrue(all(t["status"] != "SUCCEEDED"
                            for t in self.svc.store.dag_tasks(hold_bad["run_id"])))

    # ------------------------------------------------------------------
    # 06E external wait regression alongside native registry
    # ------------------------------------------------------------------

    def test_07_external_wait_06e_preserved(self):
        nodes = [_eng_node("a"), _external_node("ext", ["a"])]
        info = self._pin_custom_plan(nodes, "native-ext-wait")
        h = self._hold(info, "rk-native-ext-wait")
        r = self._dispatch(info, h, {
            "confirmed": True, "background": False,
            "handler_bindings": {"a": "engineering.pass"}})
        self.assertEqual(r.status_code, 202, r.text)
        rid = h["run_id"]
        self.svc.supervise_run(rid, timeout=60)
        parked = self.client.get(f"{self.base}/runs/{rid}").json()
        self.assertEqual(parked["state"], "WAITING_EXTERNAL", parked.get("state"))
        self.assertIs(parked["waiting_external"], True)
        self.assertIs(parked["training_authorized"], False)
        tmap = {t["task_id"]: t for t in parked["tasks"]}
        self.assertEqual(tmap["a"]["status"], "SUCCEEDED")
        self.assertEqual(tmap["ext"]["status"], "WAITING_EXTERNAL")
        self.assertIsNotNone(tmap["ext"]["handoff_id"])
        # Clean up parked run via cancel action.
        gen = self.svc.store.run(rid)["generation"]
        rc = self.client.post(f"{self.base}/runs/{rid}/actions",
                              json={"action": "cancel", "expected_generation": gen})
        self.assertIn(rc.status_code, (200, 202, 409), rc.text)


if __name__ == "__main__":
    unittest.main()
