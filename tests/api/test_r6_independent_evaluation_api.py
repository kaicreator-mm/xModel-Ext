"""R6 08A HTTP API and shared-service integration tests (CPU, offline, real FastAPI routes).

Uses real ApplicationService + SQLite stores, real 02A model imports, real 06A DAG
execution for node refs. Never downloads models, never calls paid APIs or GPU.
"""
import json
import shutil
import struct
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import digest
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.evaluation.independent import (
    fixture_bundle, make_dataset_bundle, make_fixture_runner, make_eval_protocol,
    get_independent_evaluation_service, scenario_catalog,
)
from xmodel_ext.evaluation.directional import score
from xmodel_ext.workflow.service import ApplicationService

NS = "engineering_fixture"
H = "9" * 64


def write_safetensors(path):
    header = {"model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)
    return path


def make_model_dir(root, name, tag):
    p = Path(root) / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2, "hidden_size": 4,
    }), encoding="utf-8")
    write_safetensors(p / "model.safetensors")
    (p / "tokenizer.json").write_text(json.dumps({"version": "1.0", "tag": tag}), encoding="utf-8")
    return p


def eng_node(nid, params, deps=()):
    return {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": params, "depends_on": list(deps),
    }


def scen(sid, pid):
    return next(s for s in scenario_catalog(pid) if s["id"] == sid)


class IndependentEvaluationApiTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp(prefix="r6-08a-api-")
        self.approved = Path(self.td) / "approved"
        self.approved.mkdir(parents=True, exist_ok=True)
        self.state_root = str(Path(self.td) / "app-state")
        self.service = ApplicationService(self.state_root, approved_roots=[str(self.approved)])
        self.app = create_app(self.service)
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        self.pid = self._new_project("08A API 项目")
        self.other_pid = self._new_project("08A 其它项目")
        self.base = f"/api/v1/projects/{self.pid}"

    def _new_project(self, name):
        r = self.client.post("/api/v1/projects", json={"name": name, "domain": "translation"})
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["id"]

    def tearDown(self):
        self.service.close()
        shutil.rmtree(self.td, ignore_errors=True)
        self.assertFalse(Path(self.td).exists(), "Windows sqlite file handle leaked")

    def _import_model(self, name, tag):
        mdir = make_model_dir(self.approved, name, tag)
        rp = self.client.post(self.base + "/imports/preview", json={
            "kind": "model", "source": str(mdir), "license": "apache-2.0",
        })
        self.assertEqual(rp.status_code, 200, rp.text)
        prev = rp.json()
        rc = self.client.post(self.base + "/imports/commit", json={
            "kind": "model", "preview_digest": prev["preview_digest"],
            "request_key": "commit-" + name, "license": "apache-2.0",
        })
        self.assertEqual(rc.status_code, 200, rc.text)
        return rc.json()

    def test_capabilities_and_explicit_modelrefs_protocol_route(self):
        cap = self.client.get(self.base + "/evaluation/capabilities")
        self.assertEqual(cap.status_code, 200, cap.text)
        body = cap.json()
        self.assertEqual(body["contract"], "modelRefs+protocol->Scorecards+Decision")
        self.assertIs(body["shared_service"]["model_library_and_nodes_shared"], True)
        self.assertEqual(len(body["scenarios"]), 13)
        self.assertEqual(body["boundaries"]["real_gpu"], "NOT_RUN")
        self.assertEqual(body["boundaries"]["real_comet"], "NOT_RUN")

        s = scen("bidirectional_opposite", self.pid)
        r = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": s["protocol"], "dataset": s["dataset"],
            "fixture_comet": True, "request_key": "req-08a-1",
        })
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertEqual(res["contract"], "modelRefs+protocol->Scorecards+Decision")
        self.assertEqual(res["decision"]["outcome"], "PARTIAL_IMPROVEMENT")
        self.assertEqual(res["decision"]["decision"], "RETAIN_BASELINE")
        self.assertEqual(res["decision"]["adoption"], "NOT_DETERMINED")
        self.assertIs(res["persisted"], True)
        self.assertFalse(res["boundaries"]["fit_data_used_for_scoring"])

        # Idempotent request_key replay and conflict.
        r2 = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": s["protocol"], "dataset": s["dataset"],
            "fixture_comet": True, "request_key": "req-08a-1",
        })
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["evaluation_id"], res["evaluation_id"])
        self.assertIs(r2.json()["replayed"], True)
        s2 = scen("no_gain", self.pid)
        rc = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": s2["model_refs"], "protocol": s2["protocol"], "dataset": s2["dataset"],
            "fixture_comet": True, "request_key": "req-08a-1",
        })
        self.assertEqual(rc.status_code, 409, rc.text)

        eid = res["evaluation_id"]
        lst = self.client.get(self.base + "/evaluation/runs")
        self.assertEqual(lst.status_code, 200)
        self.assertEqual(lst.json()["items"][0]["evaluation_id"], eid)
        det = self.client.get(self.base + "/evaluation/runs/" + eid)
        self.assertEqual(det.status_code, 200)
        self.assertEqual(det.json()["decision"]["decision_digest"], res["decision"]["decision_digest"])
        cross = self.client.get(f"/api/v1/projects/{self.other_pid}/evaluation/runs/{eid}")
        self.assertEqual(cross.status_code, 404)
        self.assertEqual(self.client.get(self.base + "/evaluation/runs/ie-missing").status_code, 404)

        # Close service and reopen a fresh ApplicationService on same state root (no lock leak, durable read).
        self.service.close()
        self.service = ApplicationService(self.state_root, approved_roots=[str(self.approved)])
        self.app = create_app(self.service)
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        det2 = self.client.get(self.base + "/evaluation/runs/" + eid)
        self.assertEqual(det2.status_code, 200, det2.text)
        self.assertEqual(det2.json()["decision"]["decision_digest"], res["decision"]["decision_digest"])
        again = self.client.post(self.base + "/models/compare-evaluation", json={"scenario": "no_gain"})
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["decision"]["outcome"], "NO_GAIN")

    def test_model_library_and_dag_nodes_share_same_service(self):
        m1 = self._import_model("m-base", "base")
        m2 = self._import_model("m-cand", "cand")
        self.assertNotEqual(m1["id"], m2["id"])

        s = scen("bidirectional_improve", self.pid)
        lib_refs = [
            {"kind": "model", "id": m1["id"], "revision": m1["revision"], "digest": m1["digest"],
             "label": "模型库基线", "profile": "baseline"},
            {"kind": "model", "id": m2["id"], "revision": m2["revision"], "digest": m2["digest"],
             "label": "模型库候选", "profile": "candidate_improved"},
        ]
        body = {"modelRefs": lib_refs, "protocol": s["protocol"], "dataset": s["dataset"],
                "fixture_comet": True}
        # Model-library-namespaced route delegates to shared service.
        r_lib = self.client.post(self.base + "/models/compare-evaluation", json=body)
        self.assertEqual(r_lib.status_code, 200, r_lib.text)
        res_lib = r_lib.json()
        for sc in res_lib["scorecards"]:
            self.assertEqual(sc["status"], "SCORED")
            self.assertEqual(sc["model_ref"]["source"], "MODEL_LIBRARY")
            self.assertEqual(sc["model_ref"]["kind"], "model")
        self.assertEqual(res_lib["decision"]["decision"], "RECOMMEND_CANDIDATE")

        # Same Python node caller gets the exact same shared instance and identical semantic digests.
        shared = get_independent_evaluation_service(self.service)
        self.assertIs(shared, get_independent_evaluation_service(self.service))
        self.assertIs(self.service.__dict__["_r6_independent_eval_service"], shared)
        res_node_py = shared.evaluate(self.pid, model_refs=lib_refs, protocol=s["protocol"],
                                      dataset=s["dataset"], fixture_comet=True, persist=False)
        self.assertEqual(res_lib["decision"]["decision_digest"], res_node_py["decision"]["decision_digest"])
        self.assertEqual([sc["scorecard_digest"] for sc in res_lib["scorecards"]],
                         [sc["scorecard_digest"] for sc in res_node_py["scorecards"]])

        # Real 06A DAG run whose node outputs carry predictions -> resolved via node modelRefs over HTTP.
        b = fixture_bundle("std-node", role="DEV_SELECTION")
        # Use scenario dataset row bundle (same ids as scenario fixture).
        b_sc = fixture_bundle("std-bidirectional_improve", role="DEV_SELECTION")
        gen_b = make_fixture_runner("baseline")
        gen_c = make_fixture_runner("candidate_improved")
        out_b = gen_b(b_sc["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
        out_c = gen_c(b_sc["rows"], {"batch_size": 1, "max_new_tokens": 64})["items"]
        slim_b = [{"id": o["id"], "text": o["text"], "status": o["status"],
                   "eos_reached": o["eos_reached"], "generated_tokens": o["generated_tokens"]} for o in out_b]
        slim_c = [{"id": o["id"], "text": o["text"], "status": o["status"],
                   "eos_reached": o["eos_reached"], "generated_tokens": o["generated_tokens"]} for o in out_c]
        nodes = [
            eng_node("base-node", {"emit": {"predictions": slim_b, "model_digest": "a" * 64}}),
            eng_node("cand-node", {"emit": {"predictions": slim_c, "model_digest": "b" * 64}}),
        ]
        info = self._pin_plan(nodes, "t08a-nodes")
        run_id = self._run_plan(info, "rk-08a-nodes")

        nr = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": [
                {"kind": "node_output", "run_id": run_id, "task_id": "base-node", "label": "节点基线"},
                {"kind": "node_output", "run_id": run_id, "task_id": "cand-node", "label": "节点候选"},
            ],
            "protocol": s["protocol"], "dataset": s["dataset"],
        })
        self.assertEqual(nr.status_code, 200, nr.text)
        nres = nr.json()
        for idx, md in ((0, "a" * 64), (1, "b" * 64)):
            sc = nres["scorecards"][idx]
            self.assertEqual(sc["status"], "SCORED", sc)
            self.assertEqual(sc["model_ref"]["source"], "NODE")
            self.assertEqual(sc["model_digest"], md)
            self.assertEqual(sc["directions"]["zh-my"]["n"], 8)
        # Node predictions have no adjudication labels -> PENDING_REVIEW, never adopted.
        self.assertEqual(nres["decision"]["outcome"], "PENDING_REVIEW")
        self.assertEqual(nres["decision"]["decision"], "RETAIN_BASELINE")
        self.assertEqual(nres["decision"]["adoption"], "NOT_DETERMINED")

        # Node belongs to self.pid: another project cannot reference its run_id.
        cross = self.client.post(f"/api/v1/projects/{self.other_pid}/evaluation/compare", json={
            "modelRefs": [{"kind": "node_output", "run_id": run_id, "task_id": "base-node"}],
            "protocol": s["protocol"], "dataset": s["dataset"],
        })
        self.assertIn(cross.status_code, (400, 404), cross.text)
        missing_task = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": [{"kind": "node_output", "run_id": run_id, "task_id": "no-such-task"}],
            "protocol": s["protocol"], "dataset": s["dataset"],
        })
        self.assertEqual(missing_task.status_code, 404, missing_task.text)

    def _pin_plan(self, nodes, template_id):
        t = TemplateRevision(
            project_id=self.pid, template_id=template_id, revision=1, title="08A " + template_id,
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes, parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        self.service.template_save(self.pid, t.to_dict())
        prev_r = self.client.post(self.base + "/plans/preview", json={"bindings": {"template": t.to_dict()}, "overrides": {}})
        self.assertEqual(prev_r.status_code, 200, prev_r.text)
        prev = prev_r.json()
        self.assertEqual(prev["preflight"]["state"], "READY", prev["preflight"].get("issues"))
        pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        rp = self.client.post(self.base + "/plans", json={"bindings": {"template": t.to_dict()}, "overrides": {}, "preview_digest": pdg})
        self.assertEqual(rp.status_code, 200, rp.text)
        rc = self.client.post(f"{self.base}/plans/{plan_id}/confirm", json={
            "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
            "request_key": "cf-" + template_id})
        self.assertEqual(rc.status_code, 200, rc.text)
        return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
                "confirmation_id": rc.json()["confirmation_id"]}

    def _run_plan(self, info, key):
        rh = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs", json={
            "plan_digest": info["plan_digest"], "preflight_digest": info["preflight_digest"],
            "confirmed": True, "request_key": key, "confirmation_id": info["confirmation_id"]})
        self.assertEqual(rh.status_code, 202, rh.text)
        hold_id = rh.json()["run_id"]
        rd = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs/{hold_id}/dispatch",
                              json={"confirmed": True, "background": True})
        self.assertEqual(rd.status_code, 202, rd.text)
        run_id = rd.json()["run_id"]
        deadline = time.monotonic() + 60.0
        last = None
        resumes = 0
        while time.monotonic() < deadline:
            st = self.client.get(f"{self.base}/runs/{run_id}")
            self.assertEqual(st.status_code, 200, st.text)
            last = st.json()
            if last["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
                self.assertEqual(last["state"], "COMPLETE", last)
                return run_id
            # Transient OS/launcher worker exit before any task started leaves run INTERRUPTED with all tasks PENDING.
            # Drive real 06A resume API (up to 3 startup resumes); task failures are never swallowed.
            tasks = last.get("tasks") or []
            if (last["state"] == "INTERRUPTED" and resumes < 3 and tasks
                    and all(t.get("status") == "PENDING" for t in tasks)):
                body = {"action": "resume", "background": True}
                if isinstance(last.get("generation"), int):
                    body["expected_generation"] = last["generation"]
                rr = self.client.post(f"{self.base}/runs/{run_id}/actions", json=body)
                self.assertIn(rr.status_code, (200, 409), rr.text)
                resumes += 1
                time.sleep(0.3)
            time.sleep(0.1)
        self.fail(f"DAG run did not complete in time: state={last and last.get('state')}, resumes={resumes}, "
                  f"tasks={[(t.get('task_id'), t.get('status')) for t in (last or {}).get('tasks', [])]}")

    def test_saved_04c_protocol_resolution_and_cross_project_isolation(self):
        s = scen("single_direction", self.pid)
        rs = self.client.post(self.base + "/studio/eval/protocols", json={
            "eval_method": s["protocol"]["eval_method"],
            "selection_policy": s["protocol"]["selection_policy"],
            "title": "08A single-direction pinned",
        })
        self.assertEqual(rs.status_code, 200, rs.text)
        saved = rs.json()
        pdg = saved["protocol_digest"]

        r1 = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": pdg, "dataset": s["dataset"], "fixture_comet": True,
        })
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json()["protocol_digest"], pdg)
        self.assertEqual(r1.json()["decision"]["outcome"], "IMPROVED")

        r2 = self.client.post(self.base + "/evaluation/compare", json={
            "model_refs": s["model_refs"],
            "protocol": {"protocol_id": saved["id"], "revision": saved["revision"]},
            "dataset": s["dataset"], "fixture_comet": True,
        })
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["protocol_digest"], pdg)

        # Another project cannot resolve self.pid's protocol digest or protocol_id.
        other_base = f"/api/v1/projects/{self.other_pid}"
        rx = self.client.post(other_base + "/evaluation/compare", json={
            "modelRefs": s["model_refs"], "protocol": pdg, "dataset": s["dataset"], "fixture_comet": True,
        })
        self.assertEqual(rx.status_code, 404, rx.text)
        rx2 = self.client.post(other_base + "/evaluation/compare", json={
            "modelRefs": s["model_refs"],
            "protocol": {"protocol_id": saved["id"], "revision": saved["revision"]},
            "dataset": s["dataset"], "fixture_comet": True,
        })
        self.assertEqual(rx2.status_code, 404, rx2.text)

    def test_http_boundaries_and_strict_body_rejections(self):
        pd = make_eval_protocol(self.pid, directions=("zh-my",), references={}).to_dict()
        protocol_body = {"eval_method": pd["specification"] and scen("single_direction", self.pid)["protocol"]["eval_method"],
                         "selection_policy": scen("single_direction", self.pid)["protocol"]["selection_policy"]}
        # Override directions to single to avoid pin mismatch noise; FIT role fails before pin check anyway.
        mrefs = [{"profile": "baseline"}, {"profile": "candidate_improved"}]

        r_fit = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body,
            "dataset": {"fixture": "fit-bad", "role": "FIT", "directions": ["zh-my"]},
        })
        self.assertEqual(r_fit.status_code, 400, r_fit.text)
        self.assertEqual(r_fit.json()["field_errors"][0]["code"], "INVALID_EVAL_ROLE")

        rows_bad = [{"id": "r1", "group": "g", "role": "DEV_SELECTION", "split": "holdout",
                     "direction": "zh-my", "source": "s", "target": "t"}]
        r_sp = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body,
            "dataset": {"rows": rows_bad, "role": "DEV_SELECTION", "namespace": NS},
        })
        self.assertEqual(r_sp.status_code, 400, r_sp.text)
        self.assertEqual(r_sp.json()["field_errors"][0]["code"], "FORBIDDEN_SPLIT")

        # Holdout/Test file names rejected with 400 BEFORE filesystem open (not 404 even if nonexistent).
        for name in ("holdout.jsonl", "test.jsonl"):
            rh = self.client.post(self.base + "/evaluation/compare", json={
                "modelRefs": mrefs, "protocol": protocol_body,
                "dataset": {"path": str(self.approved / name), "role": "DEV_SELECTION"},
            })
            self.assertEqual(rh.status_code, 400, rh.text)
            self.assertEqual(rh.json()["field_errors"][0]["code"], "FORBIDDEN_DATASET_PATH")

        # Path outside approved_roots rejected.
        outside = Path(self.td) / "outside-eval.jsonl"
        outside.write_text('{"id":"a","group":"g","role":"DEV_SELECTION","direction":"zh-my","source":"s","target":"t"}\n', encoding="utf-8")
        rout = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body,
            "dataset": {"path": str(outside), "role": "DEV_SELECTION", "namespace": "application"},
        })
        self.assertEqual(rout.status_code, 400, rout.text)

        # FIT lineage overlap -> 400 FIT_EVAL_OVERLAP.
        r_ov = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body,
            "dataset": {"fixture": "fx-overlap", "directions": ["zh-my"]},
            "fit_lineage": {"group_ids": ["zh-my-fam-0"]},
        })
        self.assertEqual(r_ov.status_code, 400, r_ov.text)
        self.assertEqual(r_ov.json()["field_errors"][0]["code"], "FIT_EVAL_OVERLAP")

        # Client-supplied semantic labels on application namespace forbidden; fixture allowed.
        app_rows = [{"id": f"r{i}", "group": f"g{i}", "role": "DEV_SELECTION", "direction": "zh-my",
                     "source": "s" + str(i), "target": "t" + str(i), "fact_token": "7"} for i in range(2)]
        pd_fx = make_eval_protocol(self.pid, directions=("zh-my",), references={}).to_dict()
        r_lab = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": pd_fx,
            "dataset": {"rows": app_rows, "role": "DEV_SELECTION", "namespace": NS},
            "severe_labels": {r["id"]: "CLEAR" for r in app_rows},
        })
        # namespace NS is engineering_fixture -> fixture labels allowed and produce REVIEWED scorecards:
        self.assertEqual(r_lab.status_code, 200, r_lab.text)
        self.assertEqual(r_lab.json()["scorecards"][1]["directions"]["zh-my"]["semantic"]["status"], "REVIEWED")
        r_lab_app = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body,
            "dataset": {"rows": app_rows, "role": "DEV_SELECTION", "namespace": "application"},
            "severe_labels": {r["id"]: "CLEAR" for r in app_rows},
        })
        self.assertEqual(r_lab_app.status_code, 400, r_lab_app.text)
        self.assertEqual(r_lab_app.json()["field_errors"][0]["code"], "CLIENT_SEMANTIC_LABELS_FORBIDDEN")

        # Extra unknown / auto_promote fields rejected 422 by StrictBody.
        r_extra = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": mrefs, "protocol": protocol_body, "auto_promote": True,
        })
        self.assertEqual(r_extra.status_code, 422)
        # Missing protocol / missing modelRefs -> 400.
        self.assertEqual(self.client.post(self.base + "/evaluation/compare", json={"modelRefs": mrefs}).status_code, 400)
        self.assertEqual(self.client.post(self.base + "/evaluation/compare", json={"protocol": protocol_body}).status_code, 400)
        # Unknown scenario -> 400.
        self.assertEqual(self.client.post(self.base + "/evaluation/compare", json={"scenario": "not-a-scenario"}).status_code, 400)
        # Forbidden auto-promote fallback in policy -> 400 AUTO_PROMOTION_FORBIDDEN.
        bad_pol = scen("no_gain", self.pid)["protocol"]
        bad_pol["selection_policy"]["fallback"] = {"on_no_gain": "PROMOTE"}
        r_fp = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": scen("no_gain", self.pid)["model_refs"], "protocol": bad_pol,
            "dataset": scen("no_gain", self.pid)["dataset"],
        })
        self.assertEqual(r_fp.status_code, 400, r_fp.text)
        # #100 benchmark grid restricted to 1/4/8 (+16 explicit opt-in): 3/7/512/2 rejected HTTP 400.
        for grid in ([3], [7], [512], [1, 2]):
            rg = self.client.post(self.base + "/evaluation/compare", json={
                "scenario": "batch_parity", "batch_sizes": grid,
            })
            self.assertEqual(rg.status_code, 400, (grid, rg.text))
            self.assertEqual(rg.json()["field_errors"][0]["code"], "INVALID_BATCH_SIZE")

    def test_http_application_jsonl_loader_pin_and_text_redaction(self):
        rows = [{"id": f"app-{i}", "group": f"app-g{i}", "role": "DEV_SELECTION", "direction": "zh-my",
                 "domain": "general", "source": f"src {i}", "target": f"参考私密目标 {i} UNIQUE_TARGET",
                 "fact_token": str(100 + i)} for i in range(4)]
        p = self.approved / "app-eval.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        # Load through make_dataset_bundle to compute exact manifest with chosen source_digest.
        bundle = make_dataset_bundle(rows, role="DEV_SELECTION", namespace="application", source_digest=H)
        pd = make_eval_protocol(self.pid, directions=("zh-my",), domains=("general",), references={
            "manifest_digest": bundle["manifest_digest"], "source_digest": H,
        })
        outs = [{"id": r["id"], "text": r["target"], "status": "EOS", "eos_reached": True} for r in rows]
        refs = [{"kind": "model", "model_digest": "a" * 64, "id": "m-a", "predictions": outs, "label": "A"}]
        # Note kind="model" with model_resolver set: supply kind="custom" so predictions path used without library lookup.
        refs[0]["kind"] = "custom"
        r = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": refs, "protocol": pd.to_dict(), "dataset": {"path": str(p), "role": "DEV_SELECTION",
                                                         "namespace": "application", "source_digest": H},
        })
        # Single model (len 1) -> Scorecard produced, SINGLE_MODEL_ONLY HOLD; reference text redacted in HTTP response.
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["scorecards"][0]["status"], "SCORED")
        self.assertNotIn("UNIQUE_TARGET", r.text)
        self.assertNotIn("src 0", r.text)

        # Wrong source_digest pin vs actual loaded file -> preflight INCOMPARABLE REJECTED, still no text leak.
        bad_bundle = make_dataset_bundle(rows, role="DEV_SELECTION", namespace="application", source_digest="8" * 64)
        pd_bad = make_eval_protocol(self.pid, directions=("zh-my",), domains=("general",), references={
            "manifest_digest": bad_bundle["manifest_digest"], "source_digest": "8" * 64,
        })
        rb = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": refs, "protocol": pd_bad.to_dict(), "dataset": {"path": str(p), "role": "DEV_SELECTION",
                                                              "namespace": "application", "source_digest": H},
        })
        self.assertEqual(rb.status_code, 200, rb.text)
        self.assertEqual(rb.json()["decision"]["outcome"], "INCOMPARABLE")
        self.assertEqual(rb.json()["scorecards"][0]["status"], "REJECTED")
        self.assertNotIn("UNIQUE_TARGET", rb.text)

    def test_http_precomputed_reports_protocol_mismatch_no_text_leak(self):
        s = scen("single_direction", self.pid)
        b = fixture_bundle("std-single_direction", directions=("zh-my",))
        pd1 = make_eval_protocol(self.pid, directions=("zh-my",), domains=("medical", "general"),
                                 decoding={"max_new_tokens": 64, "batch_size": 4, "do_sample": False})
        pd2 = make_eval_protocol(self.pid, directions=("zh-my",), domains=("medical", "general"),
                                 decoding={"max_new_tokens": 64, "batch_size": 8, "do_sample": False})
        labels = {r["id"]: "CLEAR" for r in b["rows"]}
        ob = [dict(id=r["id"], text=r["target"][:-3] + " 略", status="EOS", eos_reached=True) for r in b["rows"]]
        oc = [dict(id=r["id"], text=r["target"], status="EOS", eos_reached=True) for r in b["rows"]]
        rb = score(b["manifest"], b["rows"], b["source_digest"], pd1, "a" * 64, ob,
                   route_digest=H, controls=pd1.controls, severe_labels=labels, family_resamples=0, extended=True).report
        rc = score(b["manifest"], b["rows"], b["source_digest"], pd2, "b" * 64, oc,
                   route_digest=H, controls=pd2.controls, severe_labels=labels, family_resamples=0, extended=True).report
        r = self.client.post(self.base + "/evaluation/compare", json={
            "modelRefs": [{"score_report": rb, "label": "A"}, {"score_report": rc, "label": "B"}],
            "protocol": pd1.to_dict(), "persist": True,
        })
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertEqual(res["decision"]["outcome"], "INCOMPARABLE")
        self.assertFalse(res["decision"]["comparable"])
        self.assertIn("PROTOCOL_MISMATCH", res["decision"]["reasons"])
        self.assertNotIn("参考译文 编号", r.text)
        # Read persisted run back too: still no text.
        det = self.client.get(self.base + "/evaluation/runs/" + res["evaluation_id"])
        self.assertEqual(det.status_code, 200)
        self.assertNotIn("参考译文 编号", det.text)
