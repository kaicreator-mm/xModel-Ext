"""Shared real-registry / real-HMAC / real-parquet FastAPI server for FIT credential tests.

CPU-only, offline: never calls environment/GPU probes or legacy preflight (guarded to raise
and write `probe-called.flag`). Binds `TrainingAdmissionVerifier` as startup composition
only; external signer keys/credentials live only in process memory and the private test
`fixture.json` inside `--work` (which callers place under a `fit-credential-*` temp dir).

Usage:
  python -I -u tests/ui/integration/fixtures/fit_credential_server.py <work_dir> <src_dir> [--dist <vite_dist>]

Stops gracefully when `<work_dir>/stop.flag` is created. Prints first stdout line as JSON:
  {"port": <int>, "work": "<work_dir>", "fixture": "<work_dir>/fixture.json"}
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_app_and_fixture(work: Path, repo_root: Path, verifier_holder: dict):
    from fastapi.testclient import TestClient
    from xmodel_ext.api import create_app
    from xmodel_ext.contracts import digest
    from xmodel_ext.contracts.builtin import builtin_r41_fixture, builtin_r41_template
    from xmodel_ext.data.processing.multilingual import ViewRef
    from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
    from xmodel_ext.workflow.service import ApplicationService

    work.mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(work / "app"), approved_roots=[str(work)])
    probe_file = work / "probe-called.flag"

    def forbidden_probe(*a, **kw):
        probe_file.write_text("PROBE_CALLED", encoding="utf-8")
        raise AssertionError("FIT credential server must never probe GPU environments or legacy preflight")

    svc.environment_probe = forbidden_probe
    svc.plan_preflight = forbidden_probe
    svc.environments.probe = forbidden_probe

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    verifier_holder["svc"] = svc
    verifier_holder["app"] = app

    # Seed via real HTTP routes + service methods against the REAL DatasetRegistry.
    with TestClient(app, base_url="http://127.0.0.1") as client:
        ra = client.post("/api/v1/projects", json={"name": "FIT闭环项目A", "domain": "translation"})
        rb = client.post("/api/v1/projects", json={"name": "FIT闭环项目B", "domain": "translation"})
        assert ra.status_code in (200, 201) and rb.status_code in (200, 201), (ra.text, rb.text)
        pid_a, pid_b = ra.json()["id"], rb.json()["id"]
        base_a = f"/api/v1/projects/{pid_a}"

        mlt = _load_module("_fc_srv_mlt", repo_root / "tests/data/test_r6_multilingual_admission.py")
        r41t = _load_module("_fc_srv_r41t", repo_root / "tests/workflow/test_r6_r41_boundary_replay.py")
        fx = _load_module("_fc_srv_fx05", repo_root / "tests/workflow/test_r6_plan_compiler.py")

        mdir = r41t.make_tiny_model_dir(str(work), "j-model-fit")
        pv = client.post(base_a + "/imports/preview", json={"kind": "model", "source": str(mdir)})
        assert pv.status_code == 200, pv.text
        mr = client.post(base_a + "/imports/commit", json={
            "kind": "model", "preview_digest": pv.json()["preview_digest"], "request_key": "fit-srv-m1"})
        assert mr.status_code == 200, mr.text
        mrb = mr.json()
        mdetail = svc.model_revision(pid_a, mrb["id"], mrb.get("revision", 1))
        man_dg = mdetail["card"]["identity"]["manifest_digest"]

        svc.save_objective(pid_a, {
            "languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
            "quality_priorities": ["domain_quality"], "comparator": None,
        }, objective_id="obj-main")
        obj = svc.objective(pid_a, "obj-main")
        draft = client.post(base_a + "/studio/eval/source-draft",
                            json={"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"}).json()
        sp = client.post(base_a + "/studio/eval/protocols", json={
            "eval_method": draft, "selection_policy": draft, "title": "fit-srv-eval"})
        assert sp.status_code == 200, sp.text
        prow = svc._evaluation_store().find_protocol_versions(pid_a, limit=5)
        assert prow

        path = work / "fit-master.jsonl"
        path.write_bytes(mlt.raw_jsonl(mlt.six_train_units(3)))
        pv_d = client.post(base_a + "/imports/preview", json={
            "kind": "dataset", "source": str(path), "role": "FIT", "license": "CC-BY-4.0"})
        assert pv_d.status_code == 200, pv_d.text
        rev_d = client.post(base_a + "/imports/commit", json={
            "kind": "dataset", "preview_digest": pv_d.json()["preview_digest"], "request_key": "fit-srv-ds1"})
        assert rev_d.status_code == 200, rev_d.text
        pr = client.post(base_a + "/datasets/multilingual/project", json={
            "dataset_rev": rev_d.json(), "projection": ["zh-my", "my-zh"], "role": "FIT"})
        assert pr.status_code == 200, pr.text
        vrefs = pr.json()["view_refs"]
        vzh, vmy = vrefs["zh-my"], vrefs["my-zh"]
        ds_dg = pr.json()["dataset_digest"]

        reg = svc._dataset_registry(pid_a)
        hmac_key = os.urandom(32)
        verifier = TrainingAdmissionVerifier(hmac_key, authorities=["external-fit-review-board"])
        # Startup composition binding on the server registry; key stays in process memory.
        configure_training_admission(reg, verifier=verifier)
        wrong_verifier = TrainingAdmissionVerifier(os.urandom(32), authorities=["external-fit-review-board"])

        creds, wrong_creds, same_cid_wrong_creds = {}, {}, {}
        for vr in (vzh, vmy):
            subj = reg.get_view_admission_subject(pid_a, vr)
            cid = "fit-srv-cred-" + vr["direction"]
            cred = verifier.issue(**subj, authority="external-fit-review-board", credential_id=cid)
            creds[vr["direction"]] = cred
            wrong_creds[vr["direction"]] = wrong_verifier.issue(
                **subj, authority="external-fit-review-board", credential_id=cid + "-wrong")
            same_cid_wrong_creds[vr["direction"]] = wrong_verifier.issue(
                **subj, authority="external-fit-review-board", credential_id=cid)
            adm = client.post(base_a + "/datasets/multilingual/admission", json={
                "view_ref": vr, "credential": cred})
            assert adm.status_code == 200 and adm.json()["admitted"] is True, adm.text
            assert adm.json()["training_authorized"] is False

        env_row = svc.environment_register(pid_a, {
            "project_id": pid_a, "id": "env-fit-srv", "name": "env-fit-srv",
            "transport": "local", "python_executable": sys.executable})
        env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
        snap = fx.make_gpu_snapshot(pid=pid_a, env_id=env_ref["id"], sampled_at=time.time(), ttl=3600)
        sd = snap.to_dict()
        sd["ref"] = dict(env_ref)
        sd["environment_id"] = env_ref["id"]
        svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))

        vdev = ViewRef.create(
            project_id=pid_a, id="view-dev-fit-srv", revision=1,
            dataset_id=vzh["dataset_id"], dataset_revision=vzh["dataset_revision"],
            dataset_digest=ds_dg, direction="zh-my", domain="translation",
            role="DEV_SELECTION", sampling={"limit": 100}, partition="dev",
            partition_digest=digest({"part": "dev-fit-srv"}),
            mapping_digest=digest({"mapping": "zh-my-dev-fit-srv"})).to_dict()

        rt = builtin_r41_template(project_id=pid_a)
        tr = client.post(base_a + "/templates", json={"template": rt.to_dict(), "expected_revision": 0})
        assert tr.status_code in (200, 201), tr.text
        tv = client.post(base_a + "/templates/validate", json={"template": rt.to_dict(), "strict": True})
        assert tv.status_code == 200, tv.text

        fixture = builtin_r41_fixture()
        bindings_a = {
            "objective": obj, "template": rt.to_dict(), "model": mdetail,
            "start_ref": {"label": "J", "step": 3200, "content_digest": man_dg,
                          "adapter": fixture["settings"]["adapter"]},
            "views": {"zh-my": vzh, "my-zh": vmy, "dev": vdev},
            "environment": env_ref,
            "acceptance": {"protocol_digest": prow[0]["protocol_digest"], "role": prow[0]["role"]},
            "task_type": "fine_tuning",
        }
        ov_a = {"seed": 0, "backend": "transformers_trl", "rank": 32, "alpha": 64,
                "learning_rate": 1e-5, "max_steps": 800, "warmup_steps": 40,
                "lr_scheduler_type": "cosine", "max_grad_norm": 1.0, "dropout": 0,
                "dtype": "float16", "adapter": fixture["settings"]["adapter"]}

        cred_map_a = {vzh["digest"]: creds["zh-my"], vmy["digest"]: creds["my-zh"]}
        wrong_map_a = {vzh["digest"]: wrong_creds["zh-my"], vmy["digest"]: wrong_creds["my-zh"]}
        same_cid_wrong_map_a = {vzh["digest"]: same_cid_wrong_creds["zh-my"], vmy["digest"]: same_cid_wrong_creds["my-zh"]}
        swapped_map_a = {vzh["digest"]: creds["my-zh"], vmy["digest"]: creds["zh-my"]}

        caps = sorted({n.get("capability") for n in rt.to_dict()["nodes"] if n.get("capability")})
        hb = {cap: "engineering.pass" for cap in caps}
        facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                 "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}

        all_sigs = [c["signature"] for group in (creds, wrong_creds, same_cid_wrong_creds) for c in group.values()]
        fixture_data = {
            "pidA": pid_a, "pidB": pid_b,
            "baseA": base_a, "baseB": f"/api/v1/projects/{pid_b}",
            "bindingsA": bindings_a, "ovA": ov_a,
            "credMapA": cred_map_a,
            "credDirMapA": {"zh-my": creds["zh-my"], "my-zh": creds["my-zh"]},
            "wrongMapA": wrong_map_a,
            "sameCidWrongMapA": same_cid_wrong_map_a,
            "swappedMapA": swapped_map_a,
            "singleZhCred": creds["zh-my"],
            "dispatchOptions": {"handler_bindings": hb, "facts": facts},
            "hb": hb, "facts": facts,
            "signatures": all_sigs,
            "viewDigests": {"zh": vzh["digest"], "my": vmy["digest"]},
            "hmacKeyHex": hmac_key.hex(),
        }
        fixture_path = work / "fixture.json"
        fixture_path.write_text(json.dumps(fixture_data, ensure_ascii=False), encoding="utf-8")
        # Server keeps hmacKeyHex only inside fixture for external signer re-issuance tests;
        # remove it after writing? Keep test-side signing material out of service memory — fixture
        # lives only in test tmp dir and is deleted by test cleanup.
    verifier_holder["hmac_key"] = hmac_key
    verifier_holder["verifier"] = verifier
    return app, svc, fixture_path


async def _serve(args):
    work = Path(args.work).resolve()
    repo_root = Path(args.src_dir).resolve().parent
    sys.path.insert(0, str(Path(args.src_dir).resolve()))
    holder: dict = {}
    app, svc, fixture_path = build_app_and_fixture(work, repo_root, holder)

    if args.dist:
        dist_dir = Path(args.dist).resolve()
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="fit-cred-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_static(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "not found"}, status_code=404)
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                            access_log=False, loop="asyncio")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(400):
        if server.started and getattr(server, "servers", None):
            break
        await asyncio.sleep(0.05)
    if not server.started:
        raise RuntimeError("uvicorn failed to start")
    port = server.servers[0].sockets[0].getsockname()[1]
    print(json.dumps({"port": port, "work": str(work), "fixture": str(fixture_path)}), flush=True)
    stop_file = work / "stop.flag"
    while not stop_file.exists():
        await asyncio.sleep(0.1)
    server.should_exit = True
    await task
    svc.stop_run_supervisor(timeout=15)
    svc.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work")
    p.add_argument("src_dir")
    p.add_argument("--dist", default=None)
    args = p.parse_args()
    try:
        from datasets import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
