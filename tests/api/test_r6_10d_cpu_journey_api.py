"""R6 10D pioneering CPU full-journey API integration tests (CPU-only, offline, no GPU/training).

Scope (L3 10D + 05C/06A/09A/10A evidence):
- Empty SQLite database -> real project/template/plan preview/pin/confirm -> 202 HOLD intent
  (never auto-runs) -> explicit 06A dispatch -> isolated subprocess CPU workers (RunSupervisor
  Popen `--run-worker` with 07B CPU leases) -> durable receipts, cursors, terminal state.
- Replay/idempotency, power-loss hard-kill of child worker + fresh ApplicationService reopen
  on the same SQLite file + resume without re-executing committed prefix tasks.
- Cancel running worker, pause/resume, failure localized to exact node (healthy sibling
  branch still SUCCEEDs) + explicit task retry producing a new attempt while preserving
  attempt-1 history.
- R41 12-node conditional topology (exact conditions, joins, depends_on, conditional edges
  and candidates from builtin R41 template) executed through 05C+06A with allowlisted CPU
  handlers: 799/800/1599/1600 capacity boundaries, C25 unsafe regression, D-branch toggle,
  C50 RUNNING/WAITING_EXTERNAL never impersonating policy skip.
- Cross-project isolation across HTTP and 09A ledger reads; service reopen and automatic
  startup experience-outbox compensation idempotency.
- Minimal real-registry reproduction of the 05C FIT credential wiring gap (no registry
  double): real FIT parquet + real HMAC credential admitted via HTTP, yet 05C preview
  fails closed with FIT_CREDENTIAL_MISSING because compiler_for_service never supplies
  the request/startup credential. Ephemeral keys live only in process memory; no secret
  or credential value is ever written to Git or evidence output.

Fixture discipline: all runs use `engineering.*` allowlisted handlers in the explicit
`engineering_fixture` namespace (`native_training=False`, `training_authorized=False`,
`training_status="NOT_TRAINING_CPU_ENGINEERING"`). They never count as model training.
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest
from xmodel_ext.contracts.builtin import builtin_r41_fixture, builtin_r41_template
from xmodel_ext.contracts.template_graph import TemplateRevision, compile_template
from xmodel_ext.data.processing.multilingual import ViewRef
from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
from xmodel_ext.workflow import service as service_mod
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor


def _load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R41_FIXTURE = builtin_r41_fixture()
TEMP_ROOT_PARENT = (
    Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
    if os.name == "nt" and Path(r"D:\xDev\_tmp").exists()
    else Path(tempfile.gettempdir())
)


def eng_node(nid, *, deps=(), params=None, cond=None, join=None, depends_raw=None):
    n = {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {},
        "parameters": params if params is not None else {
            "emit": {"tag": nid, "loss": 0.5, "step": 1,
                     "metrics": [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.2}]},
        },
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


def external_node(nid, deps, *, cond=None):
    n = {
        "id": nid, "kind": "external", "depends_on": list(deps),
        "handoff": {"channel": "local_folder"},
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"receipt": {"type": "DatasetRevision"}}, "inputs": {},
    }
    if cond is not None:
        n["condition"] = cond
    return n


def r41_cpu_template(project_id, *, template_id="r41-cpu-topology", c50_external=False, c50_wait_seconds=None):
    """Build R41's exact 12-node topology on allowlisted CPU engineering handlers.

    Preserves node ids, depends_on (including conditional edges), condition names,
    join barriers and conditions whitelist verbatim from `builtin_r41_template`.
    Capabilities are mapped to `engineering.cpu_scripted` so 05C `task_type="data"`
    preflight is READY without model/FIT/GPU while 06A executes the exact branch and
    barrier semantics in isolated CPU subprocess workers.
    """
    rt = builtin_r41_template(project_id=project_id)
    td = rt.to_dict()
    nodes = []
    for n in td["nodes"]:
        nid = n["id"]
        if nid == "C50" and c50_external:
            node = external_node("C50", [], cond=n.get("condition"))
            # Keep exact conditional depends_on entries for C50 from template.
            node["depends_on"] = list(n.get("depends_on") or [])
            nodes.append(node)
            continue
        params = {
            "emit": {
                "node": nid, "loss": 0.8 - 0.05 * (td["nodes"].index(n)) ,
                "step": td["nodes"].index(n) + 1,
                "metrics": [{"step": 1, "loss": 0.8}, {"step": 2, "loss": 0.3}],
            },
        }
        if nid == "C50" and c50_wait_seconds is not None:
            params["wait_marker"] = "c50-external-gate.flag"
            params["wait_timeout_seconds"] = c50_wait_seconds
        deps = n.get("depends_on") or []
        # TemplateRevision rejects mixed str/dict in depends_on in some versions; use edges via dict form.
        norm_deps = [d if isinstance(d, (str, dict)) else str(d) for d in deps]
        nodes.append(eng_node(
            nid, params=params, cond=n.get("condition"), join=n.get("join"),
            depends_raw=norm_deps or None,
        ))
    t = TemplateRevision(
        project_id=project_id, template_id=template_id, revision=1,
        title="10D R41 CPU topology drill (engineering_fixture only)",
        slots=[], nodes=nodes, parameters={}, conditions=td["conditions"],
        metadata={"task_type": "data", "r41_source_digest": rt.digest, "fixture": True},
    )
    return t


def seed_real_r41_fit_assets(svc, pid, root_dir, http_post_fn, http_get_fn, *, tag="10d"):
    """Seed REAL model/FIT parquet/HMAC admission/env/protocol/objective/template via real APIs.

    `http_post_fn(path_suffix, body, expected_statuses)` and `http_get_fn(path_suffix)` operate
    on `/api/v1/projects/{pid}` routes. `svc` is used only for fixture registry writes
    (environment snapshot save, HMAC verifier startup binding) — never `_dataset_registry`
    replacement. Returns R41 bindings/overrides plus request-scoped credential selector maps
    held ONLY in memory (callers must never write returned `credential_selector_map` or
    `secret_signatures` to evidence/Git).
    """
    try:
        from datasets import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    mlt = _load_module(f"_10d_ml_{tag}", "tests/data/test_r6_multilingual_admission.py")
    r41t = _load_module(f"_10d_r41t_{tag}", "tests/workflow/test_r6_r41_boundary_replay.py")
    fx = _load_module(f"_10d_fx_{tag}", "tests/workflow/test_r6_plan_compiler.py")

    # Real tiny local model import -> ModelRevision detail.
    mdir = r41t.make_tiny_model_dir(str(root_dir), f"j-model-{tag}")
    pv = http_post_fn("/imports/preview", {"kind": "model", "source": str(mdir)}, (200, 201))
    mrb = http_post_fn("/imports/commit", {
        "kind": "model", "preview_digest": pv["preview_digest"], "request_key": f"{tag}-m1"}, (200, 201))
    mdetail = svc.model_revision(pid, mrb["id"], mrb.get("revision", 1))
    man_dg = mdetail["card"]["identity"]["manifest_digest"]

    # Real objective & evaluation protocol.
    svc.save_objective(pid, {
        "languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
        "quality_priorities": ["domain_quality"], "comparator": None,
    }, objective_id="obj-main")
    obj = svc.objective(pid, "obj-main")
    draft = http_post_fn("/studio/eval/source-draft", {"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"}, (200,))
    http_post_fn("/studio/eval/protocols", {
        "eval_method": draft, "selection_policy": draft, "title": f"{tag}-eval"}, (200, 201))
    prow = svc._evaluation_store().find_protocol_versions(pid, limit=5)
    assert prow, "protocol must be persisted in evaluation store"

    # Real FIT parquet dataset import + projection + real HMAC TrainingAdmissionVerifier admission.
    path = Path(root_dir) / f"fit-master-{tag}.jsonl"
    path.write_bytes(mlt.raw_jsonl(mlt.six_train_units(3)))
    pv_d = http_post_fn("/imports/preview", {
        "kind": "dataset", "source": str(path), "role": "FIT", "license": "CC-BY-4.0"}, (200, 201))
    rev_d = http_post_fn("/imports/commit", {
        "kind": "dataset", "preview_digest": pv_d["preview_digest"], "request_key": f"{tag}-ds1"}, (200, 201))
    pr = http_post_fn("/datasets/multilingual/project", {
        "dataset_rev": rev_d, "projection": ["zh-my", "my-zh"], "role": "FIT"}, (200,))
    vrefs = pr["view_refs"]
    vzh, vmy = vrefs["zh-my"], vrefs["my-zh"]
    ds_dg = pr["dataset_digest"]

    reg = svc._dataset_registry(pid)
    verifier = TrainingAdmissionVerifier(os.urandom(32), authorities=["external-fit-review-board"])
    configure_training_admission(reg, verifier=verifier)
    creds = {}
    for vr in (vzh, vmy):
        subj = reg.get_view_admission_subject(pid, vr)
        cred = verifier.issue(**subj, authority="external-fit-review-board",
                              credential_id=f"{tag}-cred-" + vr["direction"])
        creds[vr["direction"]] = cred
        adm = http_post_fn("/datasets/multilingual/admission", {"view_ref": vr, "credential": cred}, (200,))
        assert adm["admitted"] is True and adm["training_authorized"] is False, adm

    bad_verifier = TrainingAdmissionVerifier(os.urandom(32), authorities=["external-fit-review-board"])
    bad_creds = {
        vr["direction"]: bad_verifier.issue(
            **reg.get_view_admission_subject(pid, vr),
            authority="external-fit-review-board", credential_id=f"{tag}-bad-" + vr["direction"])
        for vr in (vzh, vmy)
    }

    # Environment registration + explicit fixture snapshot saved into real environment registry (no probe).
    env_row = svc.environment_register(pid, {
        "project_id": pid, "id": f"env-{tag}-fixture", "name": f"env-{tag}-fixture",
        "transport": "local", "python_executable": sys.executable})
    env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    snap = fx.make_gpu_snapshot(pid=pid, env_id=env_ref["id"], sampled_at=time.time(), ttl=3600)
    sd = snap.to_dict()
    sd["ref"] = dict(env_ref)
    sd["environment_id"] = env_ref["id"]
    svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))

    vdev = ViewRef.create(
        project_id=pid, id=f"view-devselection-{tag}", revision=1,
        dataset_id=vzh["dataset_id"], dataset_revision=vzh["dataset_revision"],
        dataset_digest=ds_dg, direction="zh-my", domain="translation",
        role="DEV_SELECTION", sampling={"limit": 100}, partition="dev",
        partition_digest=digest({"part": f"dev-{tag}"}),
        mapping_digest=digest({"mapping": f"zh-my-dev-{tag}"})).to_dict()

    rt = builtin_r41_template(project_id=pid)
    td = rt.to_dict()
    http_post_fn("/templates", {"template": td, "expected_revision": 0}, (200, 201))
    fixture = builtin_r41_fixture()
    bindings = {
        "objective": obj, "template": td, "model": mdetail,
        "start_ref": {"label": "J", "step": 3200, "content_digest": man_dg,
                      "adapter": fixture["settings"]["adapter"]},
        "views": {"zh-my": vzh, "my-zh": vmy, "dev": vdev},
        "environment": env_ref,
        "acceptance": {"protocol_digest": prow[0]["protocol_digest"], "role": prow[0]["role"]},
        "task_type": "fine_tuning",
    }
    overrides = {"seed": 0, "backend": "transformers_trl", "rank": 32, "alpha": 64,
                 "learning_rate": 1e-5, "max_steps": 800, "warmup_steps": 40,
                 "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "dropout": 0,
                 "dtype": "float16", "adapter": fixture["settings"]["adapter"]}
    sigs = [str(c.get("signature") or "") for c in list(creds.values()) + list(bad_creds.values())]
    return {
        "bindings": bindings, "overrides": overrides,
        "credential_selector_map": {vzh["digest"]: creds["zh-my"], vmy["digest"]: creds["my-zh"]},
        "bad_credential_selector_map": {vzh["digest"]: bad_creds["zh-my"], vmy["digest"]: bad_creds["my-zh"]},
        "secret_signatures": [s for s in sigs if s],
        "template": td, "fit_views": [vzh, vmy],
        "fixture_snapshot_env_ref": env_ref,
    }


class R6TenDCpuJourneyApiTests(unittest.TestCase):
    def setUp(self):
        TEMP_ROOT_PARENT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(
            prefix="10d-api-", dir=str(TEMP_ROOT_PARENT), ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self._closed_services = set()
        self.probe_calls = []
        self._guard_svc(self.svc)
        self.app = create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1"))
        self.client = TestClient(self.app)
        self.client.__enter__()
        # Empty database verified over real HTTP before any project exists.
        ws = self.client.get("/api/v1/workspace")
        self.assertEqual(ws.status_code, 200, ws.text)
        self.assertEqual(ws.json()["projects"], [])
        self.pid = self._create_project("10D 空库项目 A", "translation")
        self.other_pid = self._create_project("10D 隔离项目 B", "translation")
        self.base = f"/api/v1/projects/{self.pid}"
        self.other_base = f"/api/v1/projects/{self.other_pid}"

    def tearDown(self):
        try:
            self.client.__exit__(None, None, None)
        except Exception:
            pass
        for svc in list({id(self.svc): self.svc, **{k: v for k, v in self.__dict__.get("_extra_svcs", {}).items()}}.values()):
            if id(svc) in self._closed_services:
                continue
            try:
                svc.stop_run_supervisor(timeout=15.0)
            except Exception:
                pass
            try:
                svc.close()
            except Exception:
                pass
            self._closed_services.add(id(svc))
        self.assertEqual(self.probe_calls, [], f"environment/GPU probe was called: {self.probe_calls}")
        self.tmp.cleanup()

    def _guard_svc(self, svc):
        def forbid_probe(*args, **kwargs):
            self.probe_calls.append(("probe", args[:1]))
            raise AssertionError("10D CPU journey must never probe GPU environments or legacy preflight")

        svc.environment_probe = forbid_probe
        svc.plan_preflight = forbid_probe
        svc.environments.probe = forbid_probe

    def _close_svc(self, svc):
        if id(svc) in self._closed_services:
            return
        try:
            svc.stop_run_supervisor(timeout=15.0)
        except Exception:
            pass
        try:
            svc.close()
        except Exception:
            pass
        self._closed_services.add(id(svc))

    def _http_ok(self, method, url, body, expected):
        r = self.client.request(method, url, json=body) if body is not None else self.client.request(method, url)
        assert r.status_code in expected, f"{method} {url} -> {r.status_code}: {r.text[:800]}"
        return r.json()

    def _create_project(self, name, domain):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": domain})
        self.assertIn(r.status_code, (200, 201), r.text)
        return r.json()["id"]

    def _save_template(self, t, *, pid=None, expected=None):
        b = (pid or self.pid)
        base = f"/api/v1/projects/{b}"
        r = self.client.post(base + "/templates", json={"template": t.to_dict(), "expected_revision": 0})
        if expected is None:
            self.assertIn(r.status_code, (200, 201), r.text)
        else:
            self.assertEqual(r.status_code, expected, r.text)
        v = self.client.post(base + "/templates/validate", json={"template": t.to_dict(), "strict": True})
        self.assertEqual(v.status_code, 200, v.text)
        return r.json()

    def _pin_plan(self, t, *, pid=None, overrides=None):
        b = pid or self.pid
        base = f"/api/v1/projects/{b}"
        self._save_template(t, pid=b)
        bindings = {"task_type": "data", "template": t.ref}
        ov = overrides if overrides is not None else {}
        prev = self.client.post(base + "/plans/preview", json={"bindings": bindings, "overrides": ov})
        self.assertEqual(prev.status_code, 200, prev.text)
        pv = prev.json()
        self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("issues"))
        plan_id = pv["plan"]["plan_id"]
        # Pure preview wrote nothing to PlanAuthorityStore.
        pinned = self.client.post(base + "/plans", json={
            "bindings": bindings, "overrides": ov, "preview_digest": pv["plan_digest"]})
        self.assertEqual(pinned.status_code, 200, pinned.text)
        conf = self.client.post(base + f"/plans/{plan_id}/confirm", json={
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"],
            "confirmed": True})
        self.assertEqual(conf.status_code, 200, conf.text)
        return {
            "plan_id": plan_id, "plan_digest": pv["plan_digest"],
            "preflight_digest": pv["preflight_digest"],
            "confirmation_id": conf.json()["confirmation_id"],
            "plan": pv["plan"], "preflight": pv["preflight"], "template": t,
        }

    def _hold(self, info, key, *, pid=None):
        b = pid or self.pid
        base = f"/api/v1/projects/{b}"
        r = self.client.post(base + f"/plans/{info['plan_id']}/runs", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        self.assertEqual(r.status_code, 202, r.text)
        body = r.json()
        self.assertEqual(body["state"], "HOLD")
        self.assertIs(body["runnable"], False)
        self.assertIs(body["training_authorized"], False)
        self.assertIs(body["autostart"], False)
        # HOLD never materializes a durable DAG run by itself.
        self.assertIsNone(self.svc.store.dag_run(body["run_id"], required=False))
        return body

    def _dispatch_hold(self, info, hold_id, *, background=True, facts=None, hb=None, confirmed=True, extra=None):
        body = {"confirmed": confirmed, "background": background,
                **({"facts": facts} if facts is not None else {}),
                **({"handler_bindings": hb} if hb is not None else {}),
                **(extra or {})}
        r = self.client.post(
            self.base + f"/plans/{info['plan_id']}/runs/{hold_id}/dispatch", json=body)
        return r

    def _run_bg(self, info, key, *, facts=None, hb=None):
        h = self._hold(info, key)
        r = self._dispatch_hold(info, h["run_id"], background=True, facts=facts, hb=hb)
        self.assertEqual(r.status_code, 202, r.text)
        d = r.json()
        self.assertEqual(d["run_id"], h["run_id"])
        self.assertIs(d["training_authorized"], False)
        return d["run_id"]

    def _wait_run(self, rid, states, *, pid=None, timeout=45.0):
        base = f"/api/v1/projects/{pid or self.pid}"
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            r = self.client.get(f"{base}/runs/{rid}")
            self.assertEqual(r.status_code, 200, r.text)
            last = r.json()
            if last["state"] in states:
                return last
            time.sleep(0.05)
        raise AssertionError(f"run {rid} did not reach {states}; last={last and last.get('state')}")

    def _assert_fixture_not_training(self, view):
        self.assertIs(view.get("training_authorized"), False)
        self.assertIs(view.get("native_training"), False)
        self.assertIs(view.get("gpu_allocated"), False)
        self.assertIs(view.get("cuda_allocated"), False)
        self.assertEqual(view.get("training_status"), "NOT_TRAINING_CPU_ENGINEERING")
        self.assertEqual(view.get("quality_status"), "UNEVALUATED")
        self.assertEqual(view.get("adoption_status"), "NOT_DETERMINED")
        run_dir = Path(self.svc.root) / "runs" / view["id"]
        sub = json.loads((run_dir / "submission.json").read_text(encoding="utf-8"))
        self.assertEqual(sub["namespace"], "engineering_fixture")
        self.assertIs(sub["native_training"], False)
        self.assertIs(sub["training_authorized"], False)

    def _wait_ledger(self, pid, rid, *, expected_outcomes=None, timeout=15.0, store=None):
        st = store or self.svc.store
        deadline = time.monotonic() + timeout
        last_rec = None
        last_outcomes = None
        while time.monotonic() < deadline:
            st.process_experience_outbox(run_id=rid)
            exps = st.run_experiences(pid, run_id=rid)
            last_outcomes = sorted(e["outcome"] for e in exps)
            last_rec = st.reconcile_experience_events(pid, rid)
            outcomes_ok = (expected_outcomes is None or last_outcomes == sorted(expected_outcomes))
            if last_rec["ok"] and outcomes_ok and last_rec["summary"].get("pending_outbox_count", 0) == 0:
                return exps, last_rec
            time.sleep(0.1)
        with st._db() as db:
            bad = [dict(r) for r in db.execute(
                "SELECT event_sequence,category,subject_key,state,attempts,last_error "
                "FROM experience_outbox WHERE run_id=? AND state!='DONE'", (rid,)).fetchall()]
        raise AssertionError(
            f"09A ledger did not converge for run {rid}: outcomes={last_outcomes} "
            f"expected={expected_outcomes} reconcile_ok={last_rec and last_rec.get('ok')} "
            f"summary={last_rec and last_rec.get('summary')} bad_outbox={bad}")

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_01_empty_db_preview_pin_confirm_hold_dispatch_complete_and_09a(self):
        # Preview before pin writes zero plan_records rows.
        t = TemplateRevision(
            project_id=self.pid, template_id="t10d-basic-loop", revision=1,
            title="10D shortest CPU loop",
            slots=[],
            nodes=[
                eng_node("source_step", params={"emit": {"loss": 0.9, "step": 1, "rows": 12}}),
                eng_node("train_like_cpu", deps=["source_step"],
                         params={"emit": {"loss": 0.4, "step": 2, "metrics": [{"step": 1, "loss": 0.9}, {"step": 2, "loss": 0.4}]}}),
            ],
            parameters={}, metadata={"task_type": "data"},
        )
        self._save_template(t)
        b = {"task_type": "data", "template": t.ref}
        prev = self.client.post(self.base + "/plans/preview", json={"bindings": b, "overrides": {}})
        self.assertEqual(prev.status_code, 200, prev.text)
        pv = prev.json()
        self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("issues"))
        auth_store = self.svc.__dict__["_r6_05c_plan_authority"]
        with auth_store._db() as db:
            n_plans = db.execute("SELECT COUNT(*) FROM plan_records WHERE project_id=?",
                                 (self.pid,)).fetchone()[0]
        self.assertEqual(n_plans, 0, "pure preview must not write plan_records")
        # Confirm/pin/run before pin refused.
        plan_id = pv["plan"]["plan_id"]
        r_early = self.client.post(self.base + f"/plans/{plan_id}/confirm", json={
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"], "confirmed": True})
        self.assertEqual(r_early.status_code, 404, r_early.text)

        pinned = self.client.post(self.base + "/plans", json={
            "bindings": b, "overrides": {}, "preview_digest": pv["plan_digest"]})
        self.assertEqual(pinned.status_code, 200, pinned.text)
        conf = self.client.post(self.base + f"/plans/{plan_id}/confirm", json={
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"], "confirmed": True})
        self.assertEqual(conf.status_code, 200, conf.text)
        cid = conf.json()["confirmation_id"]

        # Unconfirmed run intent rejected.
        bad_h = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"],
            "confirmed": False, "request_key": "bad-unconfirmed", "confirmation_id": cid})
        self.assertEqual(bad_h.status_code, 409, bad_h.text)

        hold = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pv["plan_digest"], "preflight_digest": pv["preflight_digest"],
            "confirmed": True, "request_key": "10d-loop-rk-1", "confirmation_id": cid})
        self.assertEqual(hold.status_code, 202, hold.text)
        hb = hold.json()
        self.assertEqual(hb["state"], "HOLD")
        self.assertIs(hb["autostart"], False)
        rid = hb["run_id"]

        # Explicit dispatch into isolated subprocess worker.
        disp = self._dispatch_hold({"plan_id": plan_id}, rid, background=True)
        self.assertEqual(disp.status_code, 202, disp.text)
        # worker-process.json is written by the supervisor at spawn and unlinked by its reap,
        # i.e. some time after COMPLETE (RunSupervisor cleanup block): read it as soon as it
        # appears, not after the wait below — a fast child exit plus a fast reap removed it
        # before the read in one gate-chain run (FileNotFoundError on Windows).
        proc_path = Path(self.svc.root) / "runs" / rid / "worker-process.json"
        proc_info = None
        spawn_deadline = time.monotonic() + 15.0
        while time.monotonic() < spawn_deadline:
            if proc_path.exists():
                try:
                    proc_info = json.loads(proc_path.read_text(encoding="utf-8"))
                    break
                except (FileNotFoundError, json.JSONDecodeError):
                    pass   # being written or already unlinked: retry
            time.sleep(0.05)
        self.assertIsNotNone(proc_info, "worker-process.json never appeared after dispatch")
        view = self._wait_run(rid, ("COMPLETE",), timeout=45.0)
        self.assertEqual(view["outcome"], "SUCCEEDED")
        self._assert_fixture_not_training(view)
        tmap = {t["task_id"]: t["status"] for t in view["tasks"]}
        self.assertEqual(tmap, {"source_step": "SUCCEEDED", "train_like_cpu": "SUCCEEDED"})
        # Isolated child process executed tasks; after COMPLETE child must exit AND supervisor
        # must finish reaping (worker-process.json unlinked by RunSupervisor cleanup block).
        self.assertNotEqual(proc_info["pid"], os.getpid())
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            alive = service_mod._pid_alive(proc_info["pid"])
            reaped_file = proc_path.exists()
            if not alive and not reaped_file:
                break
            time.sleep(0.1)
        self.assertFalse(service_mod._pid_alive(proc_info["pid"]),
                         "worker child process must exit cleanly after COMPLETE")
        self.assertFalse(proc_path.exists(), "supervisor must remove worker-process.json after reaping")
        # Stage receipts on disk verified by engine.
        self.assertEqual(len(view["stages"]), 2)
        run_dir = Path(self.svc.root) / "runs" / rid
        for s in view["stages"]:
            art = s["receipt"]["artifact"]
            art_path = (run_dir / art["path"]).resolve()
            self.assertTrue(art_path.is_file(), f"committed receipt artifact missing: {art_path}")

        # 09A per-attempt Facts and terminal Experience.
        exps, rec = self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"])
        self.assertEqual(rec["summary"]["attempts_without_fact_count"], 0)
        facts = self.svc.store.experience_facts(self.pid, run_id=rid)
        fmap = {(f["task_id"], f["attempt"]): f["status"] for f in facts}
        self.assertEqual(fmap.get(("source_step", 1)), "SUCCEEDED")
        self.assertEqual(fmap.get(("train_like_cpu", 1)), "SUCCEEDED")
        for e in exps:
            self.assertIs(e["training_authorized"], False)
            self.assertIs(e["runnable"], False)

    def test_02_double_click_idempotent_replay_and_request_key_conflict(self):
        t = TemplateRevision(
            project_id=self.pid, template_id="t10d-idem", revision=1, slots=[],
            nodes=[eng_node("n1", params={"sleep_seconds": 0.3, "emit": {"ok": 1}})],
            parameters={}, metadata={"task_type": "data"})
        info = self._pin_plan(t)
        h = self._hold(info, "10d-idem-rk")
        d1 = self._dispatch_hold(info, h["run_id"], background=False)
        self.assertEqual(d1.status_code, 202, d1.text)
        d2 = self._dispatch_hold(info, h["run_id"], background=False)
        self.assertEqual(d2.status_code, 202, d2.text)
        self.assertEqual(d2.json()["run_id"], d1.json()["run_id"])
        self.assertIs(d2.json()["replayed"], True)
        self.assertEqual(len(d2.json()["events"]), len(d1.json()["events"]))

        # Direct plan dispatch with same public request_key and same content -> replayed.
        direct_body = {
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmation_id": info["confirmation_id"], "confirmed": True,
            "request_key": "10d-direct-rk", "background": False, "facts": {"tag": "same"}}
        r1 = self.client.post(self.base + f"/plans/{info['plan_id']}/dispatch", json=direct_body)
        self.assertEqual(r1.status_code, 202, r1.text)
        r2 = self.client.post(self.base + f"/plans/{info['plan_id']}/dispatch", json=direct_body)
        self.assertEqual(r2.status_code, 202, r2.text)
        self.assertEqual(r1.json()["run_id"], r2.json()["run_id"])
        self.assertIs(r2.json()["replayed"], True)
        # Same key with different facts -> conflict 409.
        r3 = self.client.post(self.base + f"/plans/{info['plan_id']}/dispatch",
                              json={**direct_body, "facts": {"tag": "different"}})
        self.assertEqual(r3.status_code, 409, r3.text)
        # Strict extra command / mode flags rejected.
        r_bad = self._dispatch_hold(info, self._hold(info, "10d-extra")["run_id"],
                                    background=False, extra={"execution_mode": "gpu_training"})
        self.assertEqual(r_bad.status_code, 409, r_bad.text)
        r_unconf = self._dispatch_hold(info, self._hold(info, "10d-unconf")["run_id"], confirmed=False)
        self.assertEqual(r_unconf.status_code, 409, r_unconf.text)

    def test_03_power_loss_kill_worker_reopen_sqlite_and_resume_no_prefix_reexecution(self):
        t = TemplateRevision(
            project_id=self.pid, template_id="t10d-crash", revision=1, slots=[],
            nodes=[eng_node("a", params={"emit": {"tag": "a", "v": 1}}),
                   eng_node("b", deps=["a"], params={"emit": {"tag": "b", "v": 2}})],
            parameters={}, metadata={"task_type": "data"})
        info = self._pin_plan(t)
        h = self._hold(info, "10d-crash-rk")
        d = self._dispatch_hold(info, h["run_id"], background=False)
        self.assertEqual(d.status_code, 202, d.text)
        rid = h["run_id"]
        self.assertEqual(self.svc.store.run(rid)["state"], "QUEUED")

        # Hard kill worker mid-task-b after task-a commit; half-written staging file left behind.
        self.svc.set_dag_test_faults(rid, {"kill_before_commit": "b", "half_write_task": "b"})
        sup = RunSupervisor(self.svc, lease_ttl=20, poll_interval=0.05)
        first = sup.supervise_run(rid)
        self.assertEqual(first["state"], "INTERRUPTED", first.get("detail"))
        ts = {x["task_id"]: x["status"] for x in self.svc.store.dag_tasks(rid)}
        self.assertEqual(ts, {"a": "SUCCEEDED", "b": "PENDING"})
        b_att1 = self.svc.store.dag_attempts(rid, task_id="b")
        self.assertEqual([(a["attempt"], a["status"]) for a in b_att1], [(1, "INTERRUPTED")])
        a_att_before = self.svc.store.dag_attempts(rid, task_id="a")
        self.assertEqual(len(a_att_before), 1)
        a_receipt_before = a_att_before[0]["receipt_digest"] or a_att_before[0].get("output_digest")

        run_dir = Path(self.svc.root) / "runs" / rid
        sub = json.loads((run_dir / "submission.json").read_text(encoding="utf-8"))
        a_art_rel = [s["receipt"]["artifact"]["path"] for s in first["stages"] if s["stage_id"] == "a"][0]
        orphan_files = [p for p in (run_dir / "dag-artifacts").glob("*.json")
                        if p.relative_to(run_dir).as_posix() not in {a_art_rel}]
        self.assertGreaterEqual(len(orphan_files), 1, "uncommitted b artifact must exist but never be committed")

        # Simulate full host/service restart: close first ApplicationService, open fresh on same SQLite.
        state_root = str(self.svc.root)
        self._close_svc(self.svc)
        self.svc2 = ApplicationService(state_root, approved_roots=[str(self.root)])
        self._extra_svcs = {"svc2": self.svc2}
        self._guard_svc(self.svc2)
        self.svc2.set_dag_test_faults(rid, {})
        c2 = TestClient(create_app(self.svc2, allowed_hosts=("testserver",)))
        with c2:
            rb = f"/api/v1/projects/{self.pid}"
            before = c2.get(f"{rb}/runs/{rid}")
            self.assertEqual(before.status_code, 200, before.text)
            self.assertEqual(before.json()["state"], "INTERRUPTED")
            resumed = c2.post(f"{rb}/runs/{rid}/actions", json={"action": "resume", "background": True})
            self.assertEqual(resumed.status_code, 200, resumed.text)
            deadline = time.monotonic() + 40.0
            view = None
            while time.monotonic() < deadline:
                view = c2.get(f"{rb}/runs/{rid}").json()
                if view["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
                    break
                time.sleep(0.05)
            self.assertEqual(view["state"], "COMPLETE", view.get("detail"))

        # a never re-executed (same single attempt & receipt); b re-ran in attempt 2 with new generation.
        a_att_after = self.svc2.store.dag_attempts(rid, task_id="a")
        self.assertEqual(len(a_att_after), 1)
        b_att_after = self.svc2.store.dag_attempts(rid, task_id="b")
        self.assertEqual([(a["attempt"], a["status"]) for a in b_att_after],
                         [(1, "INTERRUPTED"), (2, "SUCCEEDED")])
        self.assertGreater(b_att_after[1]["worker_generation"], b_att_after[0]["worker_generation"])
        self.assertNotEqual(b_att_after[1]["job_id"], b_att_after[0]["job_id"])
        committed_paths = {s["receipt"]["artifact"]["path"] for s in view["stages"]}
        for orphan in orphan_files:
            self.assertNotIn(orphan.relative_to(run_dir).as_posix(), committed_paths)

        # 09A ledger survives reopen & restart compensation; records both attempts of b.
        exps, rec = self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"], store=self.svc2.store)
        facts = self.svc2.store.experience_facts(self.pid, run_id=rid)
        fmap = {(f["task_id"], f["attempt"]): f["status"] for f in facts}
        self.assertEqual(fmap.get(("a", 1)), "SUCCEEDED")
        self.assertEqual(fmap.get(("b", 1)), "INTERRUPTED")
        self.assertEqual(fmap.get(("b", 2)), "SUCCEEDED")

    def test_04_cancel_running_worker_and_terminal_state_not_overwritten(self):
        t = TemplateRevision(
            project_id=self.pid, template_id="t10d-cancel", revision=1, slots=[],
            nodes=[eng_node("prep"),
                   eng_node("slow", deps=["prep"], params={
                       "wait_marker": "cancel-release.flag", "wait_timeout_seconds": 30, "emit": {"ok": 1}}),
                   eng_node("after", deps=["slow"])],
            parameters={}, metadata={"task_type": "data"})
        info = self._pin_plan(t)
        rid = self._run_bg(info, "10d-cancel-rk")
        # Wait until slow task actually RUNNING in child worker; capture handler PID from marker.
        deadline = time.monotonic() + 25.0
        run_dir = Path(self.svc.root) / "runs" / rid
        marker_path = run_dir / "dag-waiting-slow-1.json"
        worker_pid = None
        while time.monotonic() < deadline:
            v = self.client.get(f"{self.base}/runs/{rid}").json()
            tm = {x["task_id"]: x["status"] for x in v["tasks"]}
            if tm.get("slow") == "RUNNING" and marker_path.is_file():
                worker_pid = json.loads(marker_path.read_text(encoding="utf-8"))["pid"]
                break
            time.sleep(0.05)
        else:
            self.fail(f"slow task never entered RUNNING: {tm}")
        self.assertNotEqual(worker_pid, os.getpid())
        self.assertTrue(service_mod._pid_alive(worker_pid))

        r = self.client.post(f"{self.base}/runs/{rid}/actions", json={"action": "cancel", "background": True})
        self.assertEqual(r.status_code, 200, r.text)
        view = self._wait_run(rid, ("CANCELLED",), timeout=30.0)
        self.assertEqual(view["available_actions"], ["retry"])
        tmap = {x["task_id"]: x["status"] for x in view["tasks"]}
        self.assertEqual(tmap["prep"], "SUCCEEDED")
        self.assertEqual(tmap["slow"], "CANCELLED")
        self.assertNotEqual(tmap["after"], "SUCCEEDED")
        # Worker child process terminated AND supervisor reaped it (worker-process.json removed).
        proc_file = run_dir / "worker-process.json"
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if not service_mod._pid_alive(worker_pid) and not proc_file.exists():
                break
            time.sleep(0.1)
        self.assertFalse(service_mod._pid_alive(worker_pid), "cancelled worker process still alive")
        self.assertFalse(proc_file.exists(), "supervisor did not complete post-exit cleanup on cancel")

        exps, rec = self._wait_ledger(self.pid, rid, expected_outcomes=["CANCELLED"])
        facts = self.svc.store.experience_facts(self.pid, run_id=rid)
        self.assertTrue(any(f["status"] == "CANCELLED" for f in facts))

        # Cancel on already-COMPLETE run cannot overwrite COMPLETE.
        ok_t = TemplateRevision(project_id=self.pid, template_id="t10d-done", revision=1, slots=[],
                                nodes=[eng_node("only")], parameters={}, metadata={"task_type": "data"})
        ok_info = self._pin_plan(ok_t)
        ok_rid = self._run_bg(ok_info, "10d-done-rk")
        done_view = self._wait_run(ok_rid, ("COMPLETE",))
        c_again = self.client.post(f"{self.base}/runs/{ok_rid}/actions", json={"action": "cancel"})
        self.assertIn(c_again.status_code, (200, 409))
        after = self.client.get(f"{self.base}/runs/{ok_rid}").json()
        self.assertEqual(after["state"], "COMPLETE", "cancel after COMPLETE must never overwrite terminal")
        self._assert_fixture_not_training(done_view)

    def test_05_pause_resume_and_failure_localization_with_task_retry_experience(self):
        # Pause -> resume to COMPLETE on a marker-gated task.
        tp = TemplateRevision(
            project_id=self.pid, template_id="t10d-pause", revision=1, slots=[],
            nodes=[eng_node("pw", params={"wait_marker": "pause-release.flag",
                                          "wait_timeout_seconds": 30, "emit": {"loss": 0.3}})],
            parameters={}, metadata={"task_type": "data"})
        pin_p = self._pin_plan(tp)
        rid_p = self._run_bg(pin_p, "10d-pause-rk")
        self._wait_run(rid_p, ("RUNNING",))
        r_pause = self.client.post(f"{self.base}/runs/{rid_p}/actions", json={"action": "pause", "background": True})
        self.assertEqual(r_pause.status_code, 200, r_pause.text)
        vp = self._wait_run(rid_p, ("PAUSED",), timeout=25.0)
        self.assertIn("resume", vp["available_actions"])
        self.assertIn("cancel", vp["available_actions"])
        (Path(self.svc.root) / "runs" / rid_p / "pause-release.flag").write_text("go", encoding="utf-8")
        r_res = self.client.post(f"{self.base}/runs/{rid_p}/actions", json={"action": "resume", "background": True})
        self.assertEqual(r_res.status_code, 200, r_res.text)
        self._wait_run(rid_p, ("COMPLETE",), timeout=30.0)
        self._wait_ledger(self.pid, rid_p, expected_outcomes=["SUCCEEDED"])

        # Failure localized to `flaky` node while independent `keep` branch SUCCEEDs; targeted retry.
        tf = TemplateRevision(
            project_id=self.pid, template_id="t10d-fail-retry", revision=1, slots=[],
            nodes=[eng_node("keep", params={"emit": {"kept": True, "loss": 0.5, "step": 1}}),
                   eng_node("flaky", params={"wait_marker": "operator-fix.flag",
                                             "wait_timeout_seconds": 1.2, "emit": {"loss": 0.1}}),
                   eng_node("down", deps=["flaky"])],
            parameters={}, metadata={"task_type": "data"})
        pin_f = self._pin_plan(tf)
        rid_f = self._run_bg(pin_f, "10d-fail-rk")
        vf = self._wait_run(rid_f, ("FAILED",), timeout=25.0)
        self._assert_fixture_not_training(vf)
        tmap = {x["task_id"]: x["status"] for x in vf["tasks"]}
        self.assertEqual(tmap, {"keep": "SUCCEEDED", "flaky": "FAILED", "down": "BLOCKED"})
        # Failure localized in task detail + attempt error + task-scoped events/logs.
        td = self.client.get(f"{self.base}/runs/{rid_f}/tasks/flaky")
        self.assertEqual(td.status_code, 200, td.text)
        tdb = td.json()
        self.assertEqual(tdb["status"], "FAILED")
        self.assertEqual(len(tdb["attempts"]), 1)
        self.assertEqual(tdb["attempts"][0]["status"], "FAILED")
        self.assertEqual(tdb["attempts"][0]["error_type"], "DagTaskFailed")
        self.assertIn("wait_marker_timeout", tdb["attempts"][0]["error_detail"])
        down_td = self.client.get(f"{self.base}/runs/{rid_f}/tasks/down").json()
        self.assertEqual(down_td["status"], "BLOCKED")
        logs = self.client.get(f"{self.base}/runs/{rid_f}/logs", params={"limit": 200}).json()
        log_txt = json.dumps(logs, ensure_ascii=False)
        self.assertIn("flaky", log_txt)

        exps1, rec1 = self._wait_ledger(self.pid, rid_f, expected_outcomes=["FAILED"])
        failed_exp_id = exps1[0]["experience_id"]

        # Operator fixes precondition (marker file), then retries ONLY failed task.
        (Path(self.svc.root) / "runs" / rid_f / "operator-fix.flag").write_text("fixed", encoding="utf-8")
        r_retry = self.client.post(f"{self.base}/runs/{rid_f}/actions", json={
            "action": "retry", "task_id": "flaky", "background": True})
        self.assertEqual(r_retry.status_code, 200, r_retry.text)
        vfin = self._wait_run(rid_f, ("COMPLETE", "FAILED"), timeout=30.0)
        self.assertEqual(vfin["state"], "COMPLETE", vfin.get("detail"))
        tfmap = {x["task_id"]: x["status"] for x in vfin["tasks"]}
        self.assertEqual(tfmap, {"keep": "SUCCEEDED", "flaky": "SUCCEEDED", "down": "SUCCEEDED"})
        # Healthy branch never re-executed.
        keep_attempts = self.svc.store.dag_attempts(rid_f, task_id="keep")
        self.assertEqual(len(keep_attempts), 1)
        flaky_attempts = self.svc.store.dag_attempts(rid_f, task_id="flaky")
        self.assertEqual([(a["attempt"], a["status"]) for a in flaky_attempts],
                         [(1, "FAILED"), (2, "SUCCEEDED")])
        # DOM-level task detail via HTTP also keeps both attempts.
        td2 = self.client.get(f"{self.base}/runs/{rid_f}/tasks/flaky").json()
        self.assertEqual([(a["attempt"], a["status"]) for a in td2["attempts"]],
                         [(1, "FAILED"), (2, "SUCCEEDED")])

        exps2, rec2 = self._wait_ledger(self.pid, rid_f, expected_outcomes=["SUCCEEDED", "FAILED"])
        exp_ids = {e["experience_id"] for e in exps2}
        self.assertEqual(len(exp_ids), 2)
        self.assertIn(failed_exp_id, exp_ids)
        facts = self.svc.store.experience_facts(self.pid, run_id=rid_f)
        flaky_facts = {(f["task_id"], f["attempt"], f["status"]) for f in facts if f["task_id"] == "flaky"}
        self.assertIn(("flaky", 1, "FAILED"), flaky_facts)
        self.assertIn(("flaky", 2, "SUCCEEDED"), flaky_facts)
        keep_facts = [f for f in facts if f["task_id"] == "keep" and f["attempt"] == 1]
        self.assertEqual(len(keep_facts), 1)

    def test_06_r41_cpu_topology_boundaries_799_800_1599_1600_and_c25_unsafe(self):
        # Sanity: R41 drill template conditions/joins/conditional parents match authentic R41 DAG.
        r41_auth = builtin_r41_template(project_id=self.pid)
        r41_dag = compile_template(r41_auth).dag
        self.assertTrue(r41_dag["valid"] if "valid" in r41_dag else True)
        t = r41_cpu_template(self.pid, template_id="r41-cpu-10d-main")
        self.assertEqual(t.conditions, builtin_r41_template(project_id=self.pid).to_dict()["conditions"])
        info = self._pin_plan(t)
        self.assertEqual(info["preflight"]["state"], "READY")
        auth_nodes = {n["id"]: n for n in r41_dag["nodes"]}
        pinned_nodes = {n["id"]: n for n in info["plan"]["graph"]["nodes"]}
        self.assertEqual(set(pinned_nodes), set(auth_nodes))
        for nid, an in auth_nodes.items():
            pn = pinned_nodes[nid]
            self.assertEqual(pn.get("join"), an.get("join"), nid)
            self.assertEqual(sorted(pn.get("required_parents") or []), sorted(an.get("required_parents") or []), nid)
            self.assertEqual(sorted(pn.get("conditional_parents") or []),
                             sorted(an.get("conditional_parents") or []), nid)
            self.assertEqual(pn.get("condition"), an.get("condition"), nid)

        cases = [
            ("b799", {"capacity": {"min_mobile_rows_per_direction": 799},
                      "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}, "FAILED"),
            ("b800", {"capacity": {"min_mobile_rows_per_direction": 800},
                      "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}, "COMPLETE"),
            ("b1599", {"capacity": {"min_mobile_rows_per_direction": 1599},
                       "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}, "COMPLETE"),
            ("b1600-all", {"capacity": {"min_mobile_rows_per_direction": 1600},
                           "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": True}}, "COMPLETE"),
            ("b1600-c25-unsafe", {"capacity": {"min_mobile_rows_per_direction": 1600},
                                  "quality": {"c25_no_significant_regression": False}, "arm": {"d_branch_enabled": False}}, "COMPLETE"),
        ]
        seen_rids = set()
        expected_outcome = {}
        for tag, facts, exp_state in cases:
            with self.subTest(case=tag):
                rid = self._run_bg(info, f"10d-r41-{tag}", facts=facts)
                self.assertNotIn(rid, seen_rids)
                seen_rids.add(rid)
                v = self._wait_run(rid, (exp_state,), timeout=60.0)
                self.assertEqual(v["state"], exp_state)
                self._assert_fixture_not_training(v)
                self.assertEqual(v["plan_digest"], info["plan_digest"], "facts differ, plan_digest unchanged")
                tmap = {x["task_id"]: x["status"] for x in v["tasks"]}
                by_id = {x["task_id"]: x for x in v["tasks"]}
                for base_ok in ("A1", "A2", "B1", "C_smoke"):
                    self.assertEqual(tmap[base_ok], "SUCCEEDED", f"{tag}:{base_ok}")
                if exp_state == "FAILED":
                    self.assertEqual(facts["capacity"]["min_mobile_rows_per_direction"], 799)
                    self.assertEqual(tmap["C0"], "SKIPPED")
                    self.assertEqual(tmap["C25"], "SKIPPED")
                    self.assertEqual(tmap["C50"], "SKIPPED")
                    self.assertEqual(tmap["C_select"], "BLOCKED")
                    self.assertIn("C25", by_id["C_select"]["block_reason"] or "")
                    for dn in ("D1", "D2", "E1", "E2"):
                        self.assertEqual(tmap[dn], "BLOCKED", f"{tag}:{dn}")
                    self.assertEqual(by_id["C50"]["policy_skip"], True)
                    self.assertEqual(by_id["C_select"]["policy_skip"], False)
                    expected_outcome[rid] = "FAILED"
                    self._wait_ledger(self.pid, rid, expected_outcomes=["FAILED"])
                elif tag in ("b800", "b1599"):
                    self.assertEqual(v["progress"]["policy_skipped"], ["C50", "D1", "D2"])
                    for sk in ("C50", "D1", "D2"):
                        self.assertEqual(by_id[sk]["policy_skip"], True)
                        self.assertTrue(by_id[sk]["skip_reason"])
                    self.assertEqual(tmap["C0"], "SUCCEEDED")
                    self.assertEqual(tmap["C25"], "SUCCEEDED")
                    self.assertEqual(tmap["E1"], "SUCCEEDED")
                    expected_outcome[rid] = "SUCCEEDED"
                    self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"])
                    skip_facts = [f for f in self.svc.store.experience_facts(self.pid, run_id=rid)
                                  if f["status"] == "SKIPPED"]
                    self.assertTrue(len(skip_facts) >= 3)
                elif tag == "b1600-all":
                    self.assertEqual(v["progress"]["policy_skipped"], [])
                    self.assertTrue(all(st == "SUCCEEDED" for st in tmap.values()), tmap)
                    expected_outcome[rid] = "SUCCEEDED"
                    self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"])
                elif tag == "b1600-c25-unsafe":
                    # C25 regression -> C50 policy-skipped; D branch disabled -> D1/D2 policy-skipped; C_select/E1 pass.
                    self.assertEqual(v["progress"]["policy_skipped"], ["C50", "D1", "D2"])
                    self.assertEqual(tmap["C_select"], "SUCCEEDED")
                    self.assertEqual(tmap["E1"], "SUCCEEDED")
                    expected_outcome[rid] = "SUCCEEDED"
                    self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"])
        self.assertEqual(len(seen_rids), len(cases))
        # Also prove authentic R41 fixture template remains non-admitted / fixture-only at API.
        r41_pre = self.client.get(self.base + "/templates/r41-preview")
        self.assertEqual(r41_pre.status_code, 200, r41_pre.text)
        self.assertEqual(r41_pre.json()["scope"], "PLANNING_FIXTURE_ONLY")
        self.assertIs(r41_pre.json()["training_admitted"], False)
        self.assertIs(r41_pre.json()["autostart"], False)
        # Project B sees zero of A's runs.
        b_exps = self.svc.store.run_experiences(self.other_pid)
        self.assertFalse({e["run_id"] for e in b_exps} & seen_rids)

    def test_07_r41_c50_external_wait_and_running_never_impersonate_policy_skip(self):
        # Case A: C50 external handoff parks run in WAITING_EXTERNAL; C_select waits (not skipped/passed).
        tx = r41_cpu_template(self.pid, template_id="r41-c50-external", c50_external=True)
        ix = self._pin_plan(tx)
        facts_hi = {"capacity": {"min_mobile_rows_per_direction": 1600},
                    "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
        rid_x = self._run_bg(ix, "10d-c50-ext-rk", facts=facts_hi)
        vx = self._wait_run(rid_x, ("WAITING_EXTERNAL",), timeout=45.0)
        self.assertEqual(vx["park_reason"], "EXTERNAL_HANDOFF")
        self.assertFalse(vx["terminal"])
        tmap = {x["task_id"]: x["status"] for x in vx["tasks"]}
        self.assertEqual(tmap["C50"], "WAITING_EXTERNAL")
        self.assertEqual(tmap["C_select"], "PENDING")
        by_id = {x["task_id"]: x for x in vx["tasks"]}
        self.assertIs(by_id["C50"]["policy_skip"], False)
        self.assertIsNone(by_id["C50"]["receipt_digest"])
        # Cancel parks cleanly into CANCELLED (never COMPLETE).
        rc = self.client.post(f"{self.base}/runs/{rid_x}/actions", json={"action": "cancel"})
        self.assertEqual(rc.status_code, 200, rc.text)
        self._wait_run(rid_x, ("CANCELLED",), timeout=20.0)

        # Case B: C50 long-running wait_marker keeps run RUNNING; C50 not SKIPPED and C_select not READY.
        tr = r41_cpu_template(self.pid, template_id="r41-c50-waiting", c50_wait_seconds=20)
        ir = self._pin_plan(tr)
        rid_r = self._run_bg(ir, "10d-c50-wait-rk", facts=facts_hi)
        deadline = time.monotonic() + 30.0
        vr = None
        while time.monotonic() < deadline:
            vr = self.client.get(f"{self.base}/runs/{rid_r}").json()
            tm = {x["task_id"]: x["status"] for x in vr["tasks"]}
            if tm.get("C50") == "RUNNING" and tm.get("C25") == "SUCCEEDED":
                break
            time.sleep(0.05)
        self.assertEqual(tm.get("C50"), "RUNNING", tm)
        self.assertEqual(vr["state"], "RUNNING")
        self.assertEqual(tm.get("C_select"), "PENDING")
        by_id = {x["task_id"]: x for x in vr["tasks"]}
        self.assertIs(by_id["C50"]["policy_skip"], False)
        self.assertNotIn("COMPLETE", [e["kind"] for e in vr["events"]])
        rc2 = self.client.post(f"{self.base}/runs/{rid_r}/actions", json={"action": "cancel"})
        self.assertEqual(rc2.status_code, 200, rc2.text)
        self._wait_run(rid_r, ("CANCELLED",), timeout=25.0)

    def test_08_cross_project_isolation_same_request_key_and_ledger_guards(self):
        # Identical public request_key in project A and project B creates two distinct isolated runs.
        ta = TemplateRevision(project_id=self.pid, template_id="t10d-iso-a", revision=1, slots=[],
                              nodes=[eng_node("iso", params={"emit": {"owner": "A"}})],
                              parameters={}, metadata={"task_type": "data"})
        tb = TemplateRevision(project_id=self.other_pid, template_id="t10d-iso-b", revision=1, slots=[],
                              nodes=[eng_node("iso", params={"emit": {"owner": "B"}})],
                              parameters={}, metadata={"task_type": "data"})
        ia = self._pin_plan(ta, pid=self.pid)
        ib = self._pin_plan(tb, pid=self.other_pid)
        ra = self._run_bg(ia, "shared-10d-key")
        # Dispatch B via B base URL using same public request_key string.
        hb = self.client.post(self.other_base + f"/plans/{ib['plan_id']}/runs", json={
            "plan_digest": ib["plan_digest"], "preflight_digest": ib["preflight_digest"],
            "confirmed": True, "request_key": "shared-10d-key", "confirmation_id": ib["confirmation_id"]})
        self.assertEqual(hb.status_code, 202, hb.text)
        rb_id = hb.json()["run_id"]
        rd_b = self.client.post(self.other_base + f"/plans/{ib['plan_id']}/runs/{rb_id}/dispatch",
                                json={"confirmed": True, "background": True})
        self.assertEqual(rd_b.status_code, 202, rd_b.text)
        self.assertNotEqual(ra, rb_id)
        va = self._wait_run(ra, ("COMPLETE",), pid=self.pid)
        vb = self._wait_run(rb_id, ("COMPLETE",), pid=self.other_pid)

        # Cross-project HTTP isolation (all must be 404 and never mutate A).
        cross_checks = [
            ("GET", self.other_base + f"/runs/{ra}", None),
            ("POST", self.other_base + f"/runs/{ra}/actions", {"action": "cancel"}),
            ("POST", self.other_base + f"/runs/{ra}/actions", {"action": "retry"}),
            ("GET", self.other_base + f"/runs/{ra}/tasks/iso", None),
            ("GET", self.other_base + f"/runs/{ra}/logs", None),
            ("GET", self.other_base + f"/runs/{ra}/events", None),
            ("GET", self.other_base + f"/plans/{ia['plan_id']}", None),
            ("POST", self.other_base + f"/plans/{ia['plan_id']}/confirm",
             {"plan_digest": ia["plan_digest"], "preflight_digest": ia["preflight_digest"], "confirmed": True}),
            ("POST", self.other_base + f"/plans/{ia['plan_id']}/runs/{ra}/dispatch", {"confirmed": True}),
            ("GET", f"{self.base}/runs/{rb_id}", None),
            ("POST", f"{self.base}/runs/{rb_id}/actions", {"action": "cancel"}),
        ]
        for method, url, body in cross_checks:
            resp = self.client.request(method, url, json=body) if body is not None else self.client.request(method, url)
            self.assertEqual(resp.status_code, 404, f"{method} {url} -> {resp.status_code} {resp.text}")

        self.assertEqual(self.client.get(f"{self.base}/runs/{ra}").json()["state"], "COMPLETE")
        self.assertEqual(self.client.get(f"{self.other_base}/runs/{rb_id}").json()["state"], "COMPLETE")

        # Cross-project 09A experience reads fail closed; per-project lists contain only own runs.
        self._wait_ledger(self.pid, ra, expected_outcomes=["SUCCEEDED"])
        self._wait_ledger(self.other_pid, rb_id, expected_outcomes=["SUCCEEDED"])
        a_exp = self.svc.store.run_experiences(self.pid, run_id=ra)[0]
        b_ids = {e["run_id"] for e in self.svc.store.run_experiences(self.other_pid)}
        self.assertNotIn(ra, b_ids)
        self.assertIn(rb_id, b_ids)
        with self.assertRaises(KeyError):
            self.svc.store.experience_facts(self.other_pid, run_id=ra)
        with self.assertRaises(KeyError):
            self.svc.store.run_experiences(self.other_pid, run_id=ra)
        with self.assertRaises(KeyError):
            self.svc.store.run_experience(self.other_pid, a_exp["experience_id"])
        with self.assertRaises(KeyError):
            self.svc.store.experience_fact(self.other_pid, self.svc.store.experience_facts(self.pid, run_id=ra)[0]["fact_id"])

    def test_09_reopen_compensation_and_legacy_studio_experience_scope(self):
        t = TemplateRevision(project_id=self.pid, template_id="t10d-reopen", revision=1, slots=[],
                             nodes=[eng_node("r1"), eng_node("r2", deps=["r1"])],
                             parameters={}, metadata={"task_type": "data"})
        info = self._pin_plan(t)
        rid = self._run_bg(info, "10d-reopen-rk")
        self._wait_run(rid, ("COMPLETE",))
        self._wait_ledger(self.pid, rid, expected_outcomes=["SUCCEEDED"])
        facts_before = self.svc.store.experience_facts(self.pid, run_id=rid)
        exps_before = self.svc.store.run_experiences(self.pid, run_id=rid)

        # Legacy /studio/experience UI endpoint works, is advisory-only and never runnable.
        elib = self.client.get(f"{self.base}/studio/experience")
        self.assertEqual(elib.status_code, 200, elib.text)
        eb = elib.json()
        self.assertIs(eb["runnable"], False)
        self.assertIs(eb["sdk"]["runnable"], False)
        self.assertEqual(eb["experience"]["scope"], "EXPERIENCE_LIBRARY")
        self.assertIs(eb["experience"]["runnable"], False)
        self.assertIs(eb["experience"]["training_authorized"], False)
        # Seed library is built-in fixture, NOT our run facts; every record explicitly non-runnable/unauthorized.
        self.assertTrue(all(r.get("runnable") is False and r.get("training_authorized") is False
                            for r in eb["experience"]["records"]))
        elib_neg = self.client.get(f"{self.base}/studio/experience", params={"outcome": "NEGATIVE"})
        self.assertEqual(elib_neg.status_code, 200)
        self.assertTrue(all(r.get("outcome") == "NEGATIVE" for r in elib_neg.json()["experience"]["records"]))

        state_root = str(self.svc.root)
        self._close_svc(self.svc)
        self.svc = ApplicationService(state_root, approved_roots=[str(self.root)])
        self._guard_svc(self.svc)
        c3 = TestClient(create_app(self.svc, allowed_hosts=("testserver",)))
        with c3:
            # Startup compensation in StateStore.__init__ already ran; explicit repeat is a pure no-op.
            comp1 = self.svc.store.compensate_experience_ledger(project_id=self.pid)
            comp2 = self.svc.store.compensate_experience_ledger(project_id=self.pid)
            self.assertEqual(comp2["processed_outbox"], 0)
            self.assertEqual(comp2["backfilled_outbox"], 0)
            self.assertEqual(comp1["facts_total"], comp2["facts_total"])
            self.assertEqual(comp1["experiences_total"], comp2["experiences_total"])
            self.assertEqual(comp2["pending"], 0)
            self.assertEqual(
                self.svc.store.experience_facts(self.pid, run_id=rid), facts_before)
            self.assertEqual(
                self.svc.store.run_experiences(self.pid, run_id=rid), exps_before)
            self.assertTrue(self.svc.store.reconcile_experience_events(self.pid, rid)["ok"])
            vr = c3.get(f"{self.base}/runs/{rid}")
            self.assertEqual(vr.status_code, 200)
            self.assertEqual(vr.json()["state"], "COMPLETE")
            vp = c3.get(f"{self.base}/plans/{info['plan_id']}")
            self.assertEqual(vp.status_code, 200)
            self.assertEqual(vp.json()["plan_digest"], info["plan_digest"])

    def test_09b_legacy_studio_experience_top_level_training_authorized_strict(self):
        """Strict outer-envelope authority check for legacy `/studio/experience`.

        Previously omitted `training_authorized` in the outer response envelope while
        nested `experience.training_authorized` and per-record flags were False.
        Coordinator added outer `training_authorized=False` in `service.experience_library`
        on 2026-12-26; now enforced strictly (must never regress).
        """
        eb = self.client.get(f"{self.base}/studio/experience").json()
        self.assertIn("training_authorized", eb)
        self.assertIs(eb["training_authorized"], False)
        self.assertIs(eb["runnable"], False)
        self.assertIs(eb["experience"]["training_authorized"], False)

    def test_10b_generation_studio_first_init_concurrency_serialized_strict(self):
        """Strict multi-trial concurrency stress for first-init `/generation-studio/runs`.

        Previously `_generation_studio_instance` lazily constructed `GenerationStudio`
        without a lock; concurrent first requests raced `ALTER TABLE ... ADD COLUMN
        last_batch_attempt_id` (`sqlite3.OperationalError: duplicate column name`) and
        intermittently returned HTTP 500. Coordinator added a service-level double-checked
        RLock on 2026-12-26. Enforced strictly here: 16 fresh SQLite state roots x 24
        concurrent requests each must ALL return 200 with non-training scope flags.
        """
        import concurrent.futures

        total_requests = 0
        total_trials = 16
        for trial in range(total_trials):
            sub_root = Path(tempfile.mkdtemp(prefix="10d-genrace-", dir=str(TEMP_ROOT_PARENT)))
            sub_svc = ApplicationService(str(sub_root / "app"), approved_roots=[str(sub_root)])
            self._guard_svc(sub_svc)
            try:
                sub_pid = sub_svc.create_project(f"10d-race-{trial}", "translation")["id"]
                app = create_app(sub_svc, allowed_hosts=("testserver",))
                with TestClient(app, raise_server_exceptions=False) as c:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                        futs = [ex.submit(c.get, f"/api/v1/projects/{sub_pid}/generation-studio/runs")
                                for _ in range(24)]
                        results = [f.result() for f in futs]
                    codes = [r.status_code for r in results]
                    total_requests += len(codes)
                    self.assertEqual(codes.count(200), 24,
                                     f"trial {trial} non-200: {codes} "
                                     + str([r.text[:200] for r in results if r.status_code != 200][:3]))
                    for r in results:
                        b = r.json()
                        self.assertIs(b["training_authorized"], False)
                        self.assertIs(b["runnable"], False)
            finally:
                try:
                    sub_svc.stop_run_supervisor(timeout=10.0)
                except Exception:
                    pass
                try:
                    sub_svc.close()
                except Exception:
                    pass
                try:
                    shutil.rmtree(sub_root, ignore_errors=True)
                except Exception:
                    pass
        self.assertEqual(total_requests, total_trials * 24)

    def test_10_request_scoped_fit_credential_closed_loop_and_non_persistence(self):
        """Real-registry end-to-end test of request-scoped FIT credential lifecycle.

        Real DatasetRegistry + real HMAC verifier + real parquet projections (zero
        `_dataset_registry` double). Verifies fail-closed default/wrong-key behavior,
        authentic `builtin_r41_template` READY -> pin -> confirm -> HOLD -> 06A dispatch
        with allowlisted CPU handler_bindings, live recheck on `/runs` and `/dispatch`
        (including idempotent replay), and zero credential-signature persistence in
        SQLite (+WAL), run_dir files, HTTP responses or `/logs`.
        """
        seed = seed_real_r41_fit_assets(
            self.svc, self.pid, self.root,
            lambda p, body, exp: self._http_ok("POST", self.base + p, body, exp),
            lambda p: self._http_ok("GET", self.base + p, None, (200,)),
            tag="t10a")
        bindings, ov = seed["bindings"], seed["overrides"]
        selector_map = seed["credential_selector_map"]
        bad_selector_map = seed["bad_credential_selector_map"]
        secret_sigs = seed["secret_signatures"]

        def assert_no_secret_in_text(label, text):
            for sig in secret_sigs:
                self.assertNotIn(sig, text, f"credential signature leaked into {label}")

        # A) Fail-closed WITHOUT credential / with wrong-key credential / malformed type.
        r_nocred = self.client.post(self.base + "/plans/preview", json={"bindings": bindings, "overrides": ov})
        self.assertEqual(r_nocred.status_code, 200, r_nocred.text)
        pf_nc = r_nocred.json()["preflight"]
        self.assertEqual(pf_nc["state"], "BLOCKED")
        self.assertEqual(pf_nc["blockers"], ["FIT_ADMISSION_REJECTED"])
        nc_fit = [v for v in pf_nc.get("fit_admission", {}).values() if v.get("role") == "FIT"]
        self.assertTrue(nc_fit and all("FIT_CREDENTIAL_MISSING" in v.get("reasons", []) for v in nc_fit), nc_fit)
        assert_no_secret_in_text("no-credential preview response", r_nocred.text)

        r_badcred = self.client.post(self.base + "/plans/preview", json={
            "bindings": bindings, "overrides": ov, "credential": bad_selector_map})
        self.assertEqual(r_badcred.status_code, 200, r_badcred.text)
        self.assertEqual(r_badcred.json()["preflight"]["state"], "BLOCKED")
        assert_no_secret_in_text("bad-credential preview response", r_badcred.text)

        r_badtype = self.client.post(self.base + "/plans/preview", json={
            "bindings": bindings, "overrides": ov, "credential": "not-an-object"})
        self.assertIn(r_badtype.status_code, (400, 422), r_badtype.text)

        # B) Happy path WITH valid request-scoped credential selector map (keyed by ViewRef digest).
        cred_bodies = []
        r1 = self.client.post(self.base + "/plans/preview", json={
            "bindings": bindings, "overrides": ov, "credential": selector_map})
        cred_bodies.append(r1.text)
        self.assertEqual(r1.status_code, 200, r1.text)
        pv = r1.json()
        self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("issues"))
        pdg, pfdg = pv["plan_digest"], pv["preflight_digest"]
        plan_id = pv["plan"]["plan_id"]
        gnodes = {n["id"]: n for n in pv["plan"]["graph"]["nodes"]}
        self.assertEqual(set(gnodes), {"A1", "A2", "B1", "C_smoke", "C0", "C25", "C50", "C_select", "D1", "D2", "E1", "E2"})
        self.assertEqual(gnodes["C50"]["capability"], "training.j_continue")
        self.assertEqual(gnodes["C_select"]["conditional_parents"], ["C50"])
        self.assertEqual(gnodes["E1"]["conditional_parents"], ["D2"])

        r2 = self.client.post(self.base + "/plans", json={
            "bindings": bindings, "overrides": ov, "preview_digest": pdg, "credential": selector_map})
        cred_bodies.append(r2.text)
        self.assertEqual(r2.status_code, 200, r2.text)

        r3 = self.client.post(self.base + f"/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-cf-1", "credential": selector_map})
        cred_bodies.append(r3.text)
        self.assertEqual(r3.status_code, 200, r3.text)
        cid = r3.json()["confirmation_id"]

        # Live recheck negatives at `/runs` submit (missing/wrong credential -> clean 409, never 500).
        sub_no = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-hold-negative", "confirmation_id": cid})
        self.assertEqual(sub_no.status_code, 409, sub_no.text)
        sub_bad = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-hold-negative", "confirmation_id": cid,
            "credential": bad_selector_map})
        self.assertEqual(sub_bad.status_code, 409, sub_bad.text)
        assert_no_secret_in_text("submit 409 body (no cred)", sub_no.text)
        assert_no_secret_in_text("submit 409 body (bad cred)", sub_bad.text)

        # Positive HOLD submit WITH valid credential -> 202 HOLD (still no auto run).
        r4 = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-hold-pos", "confirmation_id": cid, "credential": selector_map})
        cred_bodies.append(r4.text)
        self.assertEqual(r4.status_code, 202, r4.text)
        hold = r4.json()
        self.assertEqual(hold["state"], "HOLD")
        self.assertIs(hold["autostart"], False)
        self.assertIs(hold["training_authorized"], False)
        rid = hold["run_id"]
        self.assertIsNone(self.svc.store.dag_run(rid, required=False))

        # Idempotent replay: valid credential -> 202 replayed=True; missing credential -> 409.
        r4_replay_ok = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-hold-pos", "confirmation_id": cid, "credential": selector_map})
        cred_bodies.append(r4_replay_ok.text)
        self.assertEqual(r4_replay_ok.status_code, 202, r4_replay_ok.text)
        self.assertEqual(r4_replay_ok.json()["run_id"], rid)
        self.assertIs(r4_replay_ok.json().get("replayed"), True)
        r4_replay_nocred = self.client.post(self.base + f"/plans/{plan_id}/runs", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "10d-r41-hold-pos", "confirmation_id": cid})
        self.assertEqual(r4_replay_nocred.status_code, 409, r4_replay_nocred.text)

        # Dispatch to 06A isolated subprocess workers via allowlisted CPU handler_bindings.
        caps = sorted({n.get("capability") for n in gnodes.values() if n.get("capability")})
        hb = {cap: "engineering.pass" for cap in caps}
        d_no = self.client.post(self.base + f"/plans/{plan_id}/runs/{rid}/dispatch", json={
            "confirmed": True, "background": False, "handler_bindings": hb})
        self.assertEqual(d_no.status_code, 409, d_no.text)
        d_bad = self.client.post(self.base + f"/plans/{plan_id}/runs/{rid}/dispatch", json={
            "confirmed": True, "background": False, "handler_bindings": hb, "credential": bad_selector_map})
        self.assertEqual(d_bad.status_code, 409, d_bad.text)

        facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                 "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}
        d_ok = self.client.post(self.base + f"/plans/{plan_id}/runs/{rid}/dispatch", json={
            "confirmed": True, "background": True, "handler_bindings": hb,
            "facts": facts, "credential": selector_map})
        cred_bodies.append(d_ok.text)
        self.assertEqual(d_ok.status_code, 202, d_ok.text)
        view = self._wait_run(rid, ("COMPLETE", "FAILED", "CANCELLED"), timeout=90.0)
        self.assertEqual(view["state"], "COMPLETE", view.get("detail"))
        self._assert_fixture_not_training(view)
        tmap = {x["task_id"]: x["status"] for x in view["tasks"]}
        dag_row = self.svc.store.dag_run(rid)
        self.assertTrue(any(n.get("capability") == "training.j_continue" for n in dag_row["graph"]["nodes"]),
                        "dag_runs graph must keep authentic R41 capabilities")
        self.assertEqual(tmap["C0"], "SUCCEEDED")
        self.assertEqual(tmap["C25"], "SUCCEEDED")
        self.assertEqual(tmap["C50"], "SUCCEEDED")
        self.assertEqual(tmap["D1"], "SKIPPED")
        self.assertEqual(tmap["D2"], "SKIPPED")
        self.assertEqual(tmap["E1"], "SUCCEEDED")

        for pth in (f"/runs/{rid}", f"/runs/{rid}/logs?limit=500", f"/runs/{rid}/tasks/C50", f"/plans/{plan_id}"):
            rr = self.client.get(self.base + pth)
            self.assertEqual(rr.status_code, 200, rr.text)
            cred_bodies.append(rr.text)
        for i, txt in enumerate(cred_bodies):
            assert_no_secret_in_text(f"HTTP response #{i}", txt)

        # Persistent storage sweep: raw bytes of every SQLite file (+WAL) and run_dir files.
        self.assertFalse(self.probe_calls)
        for db_file in Path(self.svc.root).rglob("*.sqlite3*"):
            raw = db_file.read_bytes()
            for sig in secret_sigs:
                self.assertNotIn(sig.encode("utf-8"), raw, f"signature persisted in DB file {db_file.name}")
        run_dir = Path(self.svc.root) / "runs" / rid
        for f in run_dir.rglob("*"):
            if f.is_file() and f.suffix in (".json", ".log", ".txt"):
                assert_no_secret_in_text(f"run_dir file {f.name}", f.read_text(encoding="utf-8", errors="replace"))

    def test_11_live_uvicorn_tcp_full_closed_loop(self):
        config = uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error",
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

        try:
            st, proj = req("POST", "/api/v1/projects", {"name": "10D TCP 实时项目", "domain": "translation"})
            self.assertIn(st, (200, 201), proj)
            pid = proj["id"]
            base = f"/api/v1/projects/{pid}"
            t = TemplateRevision(project_id=pid, template_id="t10d-tcp", revision=1, slots=[],
                                 nodes=[eng_node("tcp_a"), eng_node("tcp_b", deps=["tcp_a"])],
                                 parameters={}, metadata={"task_type": "data"})
            self.svc.template_save(pid, t.to_dict())
            st, prev = req("POST", base + "/plans/preview", {"bindings": {"template": t.ref}})
            self.assertEqual(st, 200, prev)
            self.assertEqual(prev["preflight"]["state"], "READY")
            pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
            plan_id = prev["plan"]["plan_id"]
            st, _ = req("POST", base + "/plans", {"bindings": {"template": t.ref}, "preview_digest": pdg})
            self.assertEqual(st, 200)
            st, conf = req("POST", f"{base}/plans/{plan_id}/confirm",
                           {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True})
            self.assertEqual(st, 200)
            st, hold = req("POST", f"{base}/plans/{plan_id}/runs", {
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                "request_key": "10d-tcp-rk", "confirmation_id": conf["confirmation_id"]})
            self.assertEqual(st, 202)
            self.assertEqual(hold["state"], "HOLD")
            st, disp = req("POST", f"{base}/plans/{plan_id}/runs/{hold['run_id']}/dispatch",
                           {"confirmed": True, "background": True})
            self.assertEqual(st, 202, disp)
            rid = disp["run_id"]
            deadline = time.time() + 40.0
            view = None
            while time.time() < deadline:
                st, view = req("GET", f"{base}/runs/{rid}")
                self.assertEqual(st, 200)
                if view["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
                    break
                time.sleep(0.05)
            self.assertEqual(view["state"], "COMPLETE", view.get("detail"))
            self.assertIs(view["training_authorized"], False)
            self.assertIs(view["gpu_allocated"], False)
            self._wait_ledger(pid, rid, expected_outcomes=["SUCCEEDED"])
        finally:
            server.should_exit = True
            thread.join(timeout=20.0)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
