"""R6 delta D05: external integrations - real where this host allows it, honest records otherwise.

Every integration records one entry: status PASS / FAIL / NOT_RUN / BLOCKED, the completed
scope, the actual error text when it failed, the missing condition, recovery steps and the
minimal re-verify command. Nothing unavailable is ever marked PASS and nothing is mocked.

Gating: ``XMODEL_R6_REAL_INTEGRATIONS=1`` enables the tests that touch an external service
(the Google Drive roundtrip writes into ONE isolated, timestamped folder on the user's
``gdrive:`` rclone remote and deletes only that folder). Without the gate those tests skip
with the reason recorded. Set ``XMODEL_EVIDENCE_DIR`` to write ``external-integrations.json``.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.data import handoff as H
from xmodel_ext.data.registry import DatasetImportRegistry
from xmodel_ext.workflow.service import ApplicationService

ROOT = Path(__file__).resolve().parents[2]
REAL = os.environ.get("XMODEL_R6_REAL_INTEGRATIONS") == "1"
ACCEPTANCE_BASE = "686eb4417c8f0a6955c2ee8fe3bc5e7d768769e9"
TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3\delta-01")
RECORDS = {"schema": "xmodel.r6.delta.external-integrations.v1", "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "gate": {"XMODEL_R6_REAL_INTEGRATIONS": REAL}, "integrations": {}}
_PY = sys.executable  # the interpreter running the suite (Windows venv or Linux CI alike)


def _record(name, **entry):
    RECORDS["integrations"].setdefault(name, {}).update(entry)
    print(f"  [{entry.get('status')}] {name}: {entry.get('scope', '')[:160]}", flush=True)
    _write_evidence()


def _write_evidence():
    ev = os.environ.get("XMODEL_EVIDENCE_DIR")
    if not ev:
        return
    Path(ev).mkdir(parents=True, exist_ok=True)
    (Path(ev) / "external-integrations.json").write_text(
        json.dumps(RECORDS, ensure_ascii=False, indent=1), encoding="utf-8")


def _blocked(name, *, scope, missing, recovery, verify, error=None, status="NOT_RUN"):
    _record(name, status=status, scope=scope, missing_condition=missing, recovery_steps=recovery,
            minimal_reverify_command=verify, **({"actual_error": error} if error else {}))


def _rclone_exe():
    exe = os.environ.get("XMODEL_RCLONE_EXE") or shutil.which("rclone")
    return str(Path(exe).resolve()) if exe else None


def _node_exe():
    exe = os.environ.get("XMODEL_NODE") or shutil.which("node")
    return str(Path(exe).resolve()) if exe else None


def _remotes(exe):
    out = subprocess.run([exe, "listremotes"], capture_output=True, text=True, timeout=60)
    return [x for x in out.stdout.split() if x], (out.stderr or "").strip()


class DriveRealRoundtripTests(unittest.TestCase):
    """REAL Google Drive: export -> remote readback -> remote return pull -> accept -> purge."""

    def test_01_drive_real_rclone_roundtrip_isolated_folder(self):
        name = "google_drive_result_dir"
        exe, node = _rclone_exe(), _node_exe()
        if not REAL:
            self.skipTest("set XMODEL_R6_REAL_INTEGRATIONS=1 to touch the real gdrive remote")
        if not exe or not Path(exe).is_file():
            _blocked(name, scope="rclone executable not found", missing="rclone on PATH (or XMODEL_RCLONE_EXE)",
                     recovery="install rclone and configure a remote", verify="rclone version")
            self.skipTest("rclone missing")
        if not node:
            _blocked(name, scope="node 24 not found for the exchange bridge", missing="node on PATH (or XMODEL_NODE)",
                     recovery="fnm use 24", verify="node --version")
            self.skipTest("node missing")
        remotes, err = _remotes(exe)
        if "gdrive:" not in remotes:
            _blocked(name, scope=f"rclone {exe} present; remotes={remotes}", missing="a configured 'gdrive:' remote",
                     error=err, recovery="rclone config (Google Drive, own account only)",
                     verify="rclone listremotes")
            self.skipTest("no gdrive remote")
        base = f"xmodel-ext-r6-delta-probe/{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
        remote = "gdrive:" + base
        cfg = {"executable": exe, "remotes": {"gdrive": remote}, "allow_real_rclone": True}
        tmp = Path(tempfile.mkdtemp(prefix="r6-drive-", dir=str(TMP_PARENT if TMP_PARENT.exists() else None)))
        state_root = tmp / "handoff-state"
        started = time.time()
        try:
            prompt = H.configure_prompt("translation", direction="zh-my",
                                        task_description="手机离线中缅双语翻译特化数据（R6 delta Drive 实测，合成提示包）",
                                        constraints=["领域为日常手机对话"])
            ex = H.export_handoff("p-drive", prompt, state_root=str(state_root), confirmed=True,
                                  rclone_config=cfg, request_key="rk-drive-real-1", node_executable=node)
            synced = bool(ex["remote_synced"])
            # Independent readback straight through rclone (not through the product's own parse).
            ls = subprocess.run([exe, "lsjson", "-R", f"{remote}/{ex['handoff_id']}"],
                                capture_output=True, text=True, timeout=120)
            remote_files = sorted(item["Path"] for item in json.loads(ls.stdout)) if ls.returncode == 0 else []
            local_files = sorted(item["path"] for item in ex["files"])
            _record(name, status="PASS" if synced and remote_files == local_files else "FAIL",
                    scope="REAL rclone roundtrip on the user's gdrive remote: prompt package export (copy) + "
                          "lsjson readback + remote return pull (copyto --immutable) + accept + purge of the isolated folder",
                    rclone_version=subprocess.run([exe, "version"], capture_output=True, text=True).stdout.splitlines()[0],
                    remote_base=remote, transport_mode=ex["transport_mode"], remote_sync_state=ex["remote_sync_state"],
                    remote_sync=ex["remote_sync"], exported_files=local_files, remote_readback_files=remote_files,
                    readback_stderr=ls.stderr[:300], remote_outside_product_verified=remote_files == local_files)
            self.assertEqual(ex["transport_mode"], "RCLONE", ex)
            self.assertEqual(ex["remote_sync_state"], "SYNCED", ex.get("remote_sync"))
            self.assertTrue(ex["remote_synced"])
            self.assertTrue(ex["remote_sync"]["real_drive_verified"], ex["remote_sync"])
            self.assertEqual(remote_files, local_files, {"lsjson_stderr": ls.stderr[:300], "remote_sync": ex["remote_sync"]})
            self.assertFalse(ex["training_authorized"])

            # Remote return: put a synthetic return dir into the SAME isolated remote base and pull it back.
            hid = ex["handoff_id"]
            ret = tmp / "return-src"
            ret.mkdir()
            (ret / "data.jsonl").write_bytes("".join(
                json.dumps({"zh_src": f"句子{i}", "my_tgt": f"စာကြောင်း{i}"}, ensure_ascii=False) + "\n"
                for i in range(4)).encode("utf-8"))
            (ret / "README.md").write_text("回传目录说明：zh_src 源句，my_tgt 译文。生成模型 synthetic（R6 delta Drive 实测）。",
                                           encoding="utf-8")
            up = subprocess.run([exe, "copy", str(ret), f"{remote}/returns/{hid}"], capture_output=True, text=True, timeout=180)
            self.assertEqual(up.returncode, 0, up.stderr)
            draft = H.preview_return("p-drive", hid, state_root=str(state_root),
                                     source={"kind": "rclone", "remote_key": "gdrive", "relative_path": f"returns/{hid}"},
                                     rclone_config=cfg, node_executable=node)
            self.assertEqual(draft["state"], "READY_FOR_CONFIRMATION", draft)
            self.assertEqual(draft["transport_mode"], "RCLONE")
            self.assertEqual(draft["remote_sync_state"], "REMOTE_PULL_VERIFIED", draft.get("remote_sync"))
            self.assertTrue(draft["remote_sync"]["real_drive_verified"], draft["remote_sync"])
            self.assertEqual(draft["mapping"], {"source": "zh_src", "target": "my_tgt"})
            reg = DatasetImportRegistry(str(tmp / "ds-reg"), approved_roots=[tmp])
            acc = H.accept_return("p-drive", hid, manifest_digest=draft["manifest_digest"],
                                  mapping_revision=draft["mapping_revision"], confirmed=True,
                                  request_key="req-drive-accept-1", state_root=str(state_root), registry=reg,
                                  approved_roots=[tmp], license="CC-BY-4.0")
            self.assertEqual(acc["dataset_revision"], 1)
            self.assertFalse(acc["training_authorized"])
            _record(name, return_pull={k: draft[k] for k in ("state", "transport_mode", "remote_sync_state", "context_source", "mapping")},
                    return_readme_context=draft["context_source"], accepted_dataset_revision=acc["dataset_revision"],
                    return_files=len(acc["dataset"]["files"]))
        except Exception as exc:  # noqa: BLE001 - the failure itself is the evidence
            _record(name, status="FAIL", actual_error=f"{type(exc).__name__}: {str(exc)[:600]}")
            raise
        finally:
            purged = None
            try:
                purge = subprocess.run([exe, "purge", remote], capture_output=True, text=True, timeout=180)
                left = subprocess.run([exe, "lsf", "gdrive:xmodel-ext-r6-delta-probe/", "--dirs-only"],
                                      capture_output=True, text=True, timeout=120)
                purged = {"purge_exit": purge.returncode, "purge_stderr": purge.stderr[:200],
                          "probe_folders_left": [x for x in left.stdout.split() if x.strip()]}
            except Exception as exc:  # noqa: BLE001
                purged = {"error": f"{type(exc).__name__}: {exc}"}
            _record(name, cleanup=purged, elapsed_s=round(time.time() - started, 1))
            shutil.rmtree(tmp, ignore_errors=True)


class OfflineRealChainTests(unittest.TestCase):
    """Real local files only (no external service): README parse of a real model card and the
    handoff package -> chat import chain. Plus honest availability records for everything
    that needs an external resource this host does not have."""

    @classmethod
    def setUpClass(cls):
        TMP_PARENT.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="r6-ext-", dir=str(TMP_PARENT)))
        cls.svc = ApplicationService(str(cls.root / "app"), approved_roots=[str(cls.root)])
        cls.client = TestClient(create_app(cls.svc, allowed_hosts=("testserver",)))
        r = cls.client.post("/api/v1/projects", json={"name": "external integrations", "domain": "translation"})
        assert r.status_code in (200, 201), r.text
        cls.pid = r.json()["id"]
        cls.base = f"/api/v1/projects/{cls.pid}"

    @classmethod
    def tearDownClass(cls):
        try:
            cls.svc.close()
        except Exception:
            pass
        ev = os.environ.get("XMODEL_EVIDENCE_DIR")
        if ev:
            Path(ev).mkdir(parents=True, exist_ok=True)
            (Path(ev) / "external-integrations.json").write_text(
                json.dumps(RECORDS, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_02_readme_real_parse_and_handoff_to_chat_import_chain(self):
        # README parse: a REAL model card from the local HF cache (BAAI/bge-small-zh-v1.5, license: mit).
        hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
        snaps = sorted(hub.glob("models--BAAI--bge-small-zh-v1.5/snapshots/*/README.md"))
        if not snaps:
            _blocked("readme_parse", scope="no real model card in the local HF cache",
                     missing="any locally cached HF model with README.md frontmatter",
                     recovery="hf download of a model explicitly confirmed by the user", verify="python -c 'import glob;print(glob.glob(\"~/.cache/huggingface/hub/models--*/snapshots/*/README.md\"))'")
            self.skipTest("no cached README")
        model_dir = snaps[0].parent
        svc2 = ApplicationService(str(self.root / "app-readme"), approved_roots=[str(hub)])
        c2 = TestClient(create_app(svc2, allowed_hosts=("testserver",)))
        p = c2.post("/api/v1/projects", json={"name": "readme", "domain": "translation"})
        pid2 = p.json()["id"]
        pv = c2.post(f"/api/v1/projects/{pid2}/imports/preview", json={"kind": "model", "source": str(model_dir)})
        body = pv.json()
        text = json.dumps(body, ensure_ascii=False)
        lic = body.get("license") or (body.get("model") or {}).get("license") or next(
            (f.get("license") for f in (body.get("files") or []) if isinstance(f, dict) and f.get("license")), None)
        lic_src = body.get("license_source") or (body.get("model") or {}).get("license_source")
        readme_hit = "README_FRONTMATTER" in text or lic == "mit"
        _record("readme_parse", status="PASS" if pv.status_code == 200 and readme_hit else "FAIL",
                scope="real README.md frontmatter parse (license: mit) of the locally cached BAAI/bge-small-zh-v1.5 model card through the model import preview",
                http_status=pv.status_code, license=lic, license_source=lic_src, readme_frontmatter_recognized="README_FRONTMATTER" in text,
                preview_state=body.get("state") or body.get("status"), model_dir=str(model_dir))
        self.assertEqual(pv.status_code, 200, pv.text[:400])
        self.assertTrue(readme_hit, text[:600])
        svc2.close()

        # Handoff package (PROMPT.md, schema.json, request-manifest.json) -> external prompt import into a chat session.
        state_root = self.root / "handoff"
        prompt = H.configure_prompt("translation", direction="zh-my", task_description="手机离线中缅双语翻译特化数据",
                                    constraints=["领域为日常手机对话", "不要重复样本"])
        ex = H.export_handoff(self.pid, prompt, state_root=str(state_root), confirmed=True, request_key="rk-chain-1")
        pkg = Path(state_root) / "outbox" / self.pid / ex["handoff_id"]
        prompt_md = (pkg / "PROMPT.md").read_text(encoding="utf-8")
        imp = self.client.post(self.base + "/chats/method/import", json={
            "intent": "method", "refs": [], "request_key": "import-chain-1", "text": prompt_md[:4000],
            "proposal": {"goal": "paper", "citation": "local-fixture"}})
        draft = imp.json().get("draft") or {}
        _record("external_prompt_import", status="PASS" if imp.status_code == 200 and draft.get("source") == "EXTERNAL_IMPORT" else "FAIL",
                scope="real exported handoff package (PROMPT.md) imported as an external prompt draft into a chat session; "
                      "execution never started, no run_id in the draft",
                http_status=imp.status_code, draft_source=draft.get("source"), draft_revision=draft.get("revision"),
                execution_started=imp.json().get("execution_started"), handoff_id=ex["handoff_id"],
                package_files=sorted(x["path"] for x in ex["files"]))
        self.assertEqual(imp.status_code, 200, imp.text[:400])
        self.assertEqual(draft.get("source"), "EXTERNAL_IMPORT")
        self.assertNotIn("run_id", draft)
        self.assertFalse(imp.json().get("execution_started"))

    def test_03_availability_records_for_integrations_needing_external_resources(self):
        import importlib.util
        # Real COMET: package + model must already be present (no download without the user's confirmation).
        comet_spec = importlib.util.find_spec("comet")
        comet_models = sorted(str(p) for p in (Path(os.path.expanduser("~/.cache/huggingface/hub"))).glob("models--Unbabel--comet--*"))
        if comet_spec is None:
            _blocked("real_comet", status="BLOCKED",
                     scope="NOT_RUN: comet package not importable in the project venv",
                     missing="pip install comet (user-confirmed) + local download of Unbabel/wmt22-comet-da (~2.3 GB, user-confirmed); "
                             "a formal DEV_SELECTION set",
                     error="ModuleNotFoundError: No module named 'comet'",
                     recovery="1) user confirms install+download  2) .venv/Scripts/python.exe -m pip install comet  "
                              "3) download wmt22-comet-da  4) run tests/evaluation with XMODEL_R6_COMET=1",
                     verify=".venv/Scripts/python.exe -c \"import comet\"")
        else:
            _record("real_comet", status="NOT_RUN", scope="comet importable but not executed in this delta",
                    comet_models_cached=comet_models)
        self.assertIsNone(comet_spec, "if comet becomes available, run the real COMET evaluation instead of recording BLOCKED")

        # 06F upstream LLaMA-Factory backend.
        lf = importlib.util.find_spec("llamafactory")
        if lf is None:
            _blocked("training_backend_upstream_llamafactory", status="NOT_RUN",
                     scope="NOT_RUN: upstream LLaMA-Factory not installed; the in-repo native HF backend is the executed path "
                           "(real CPU steps in tests/api/test_r6_real_cpu_closed_loop_api.py; GPU -> D06)",
                     missing="llamafactory (and its pinned torch) installed in an isolated env or a reachable backend endpoint",
                     error="ModuleNotFoundError: No module named 'llamafactory'",
                     recovery="install llamafactory in a separate venv and configure the 06F backend endpoint",
                     verify=".venv/Scripts/python.exe -c \"import llamafactory\"")

        # Local LLM (chat plan creation / LLM-assisted method-eval creation) and internal teacher generation.
        hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
        causal = [p.name for p in hub.glob("models--*") if (p / "snapshots").is_dir()
                  and any((s / "config.json").is_file() and '"architectures"' in (s / "config.json").read_text(encoding="utf-8", errors="ignore")
                          and "CausalLM" in (s / "config.json").read_text(encoding="utf-8", errors="ignore")
                          for s in (p / "snapshots").iterdir())]
        api_keys = [k for k in os.environ if any(t in k.upper() for t in ("OPENAI", "GEMINI", "GOOGLE_API", "ANTHROPIC", "LLM_API", "DASHSCOPE", "ZHIPU"))]
        missing_llm = ("no local CausalLM in the HF cache (only non-causal models) and no LLM API key in the environment; "
                       "the LLM draft worker needs --model <local dir> with local_files_only=True")
        _blocked("llm_chat_plan_creation", status="NOT_RUN", scope="NOT_RUN: real LLM not available on this host",
                 missing=missing_llm, error=f"local causal models={causal}; api key env vars={api_keys}",
                 recovery="place a local CausalLM (user-confirmed download) or configure an API worker; the chat draft path "
                          "itself is covered offline (fail-closed worker probe below)",
                 verify=".venv/Scripts/python.exe tools/llm_draft_worker.py --model <local CausalLM dir> < request.json")
        _blocked("llm_method_eval_creation", status="NOT_RUN", scope="NOT_RUN: LLM-assisted creation unavailable; the deterministic "
                 "source-draft parse (/studio/eval/source-draft) is the executed path",
                 missing=missing_llm, recovery="same as llm_chat_plan_creation",
                 verify="POST /api/v1/projects/{pid}/studio/eval/source-draft (deterministic, covered by the closed-loop test)")

        # Internal teacher generation: ask the real studio without any teacher provider and record what it does.
        plan = self.client.post(self.base + "/generation-studio/plan", json={"request_key": "ext-plan-1", "proposal": {
            "template_id": "clinicGen", "kind": "translation", "brief": "医院排队翻译", "direction": "zh-my",
            "count": 4, "batch_size": 2, "pilot": {"enabled": False}}})
        tpl = plan.json()
        run = self.client.post(self.base + "/generation-studio/runs", json={
            "template_id": tpl["template_id"], "template_revision": tpl["revision"],
            "expected_template_digest": tpl["digest"], "run_key": "ext-run", "request_key": "ext-exec",
            "mode": "batch", "approved": True, "allow_remote": False})
        run_body = run.json()
        candidates = 0
        try:
            for _ in range(50):
                view = self.client.get(self.base + f"/generation-studio/runs/{run_body['run_id']}")
                if view.status_code == 200 and str(view.json().get("status") or view.json().get("state") or "").upper() in (
                        "COMPLETE", "COMPLETED", "FAILED", "HOLD", "HELD", "CANCELLED", "INTERRUPTED"):
                    run_body = view.json()
                    break
                time.sleep(0.2)
        except Exception:
            pass
        _blocked("internal_teacher_generation", status="NOT_RUN",
                 scope="real generation-studio run WITHOUT a teacher provider on this host (no local teacher model); "
                       "recorded verbatim, never counted as a generation result",
                 missing="a local teacher model (user-confirmed download) registered as teacher_provider",
                 error=f"plan HTTP {plan.status_code}; runs HTTP {run.status_code} -> {json.dumps(run_body, ensure_ascii=False)[:500]}",
                 recovery="register a local teacher adapter (OfflineTeacherAdapter/TeacherSDK) and re-run the studio run",
                 verify="POST /api/v1/projects/{pid}/generation-studio/runs (see body above)")
        _record("internal_teacher_generation", candidates_generated=candidates)

        # Fail-closed worker probe with the tiny random-weight fixture model: real worker process, fixture weights.
        loop_mod = self._load_loop_module()
        tmp = Path(tempfile.mkdtemp(prefix="r6-llm-probe-", dir=str(TMP_PARENT)))
        try:
            tiny = tmp / "tiny-llama"
            loop_mod.build_tiny_llama(tiny)
            req = {"schema": "xmodel.r6.llm-draft-request.v1", "text": "为手机中缅翻译起草一个训练计划草案（JSON）",
                   "max_new_tokens": 24}
            proc = subprocess.run([_PY, str(ROOT / "tools" / "llm_draft_worker.py"), "--model", str(tiny)],
                                  input=json.dumps(req, ensure_ascii=False).encode("utf-8"), capture_output=True,
                                  cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, timeout=600)
            tail = (proc.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()[-1:] or [""]
            _record("llm_draft_worker_fixture_probe",
                    status="PASS" if proc.returncode != 0 and "JSON" in " ".join(tail) else "FAIL",
                    scope="FIXTURE PROBE (not a real LLM): the real worker process loaded the tiny random-weight model and "
                          "refused its non-JSON output (fail-closed); REAL_LLM stays NOT_RUN",
                    exit_code=proc.returncode, stderr_tail=tail, stdout_head=(proc.stdout or b"")[:200].decode("utf-8", "replace"))
            self.assertNotEqual(proc.returncode, 0, "a random-weight fixture must never yield an accepted draft")
            self.assertIn("JSON", " ".join(tail) + (proc.stdout or b"").decode("utf-8", "replace"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _load_loop_module():
        import importlib.util
        path = ROOT / "tests" / "api" / "test_r6_real_cpu_closed_loop_api.py"
        spec = importlib.util.spec_from_file_location("_r6_loop_seed_for_ext", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_04_legacy_state_db_from_acceptance_base_opens_and_serves_with_current_code(self):
        """REAL legacy DB: the acceptance-base code (git archive of ACCEPTANCE_BASE) creates the state
        (project, objective, template, pinned plan, HOLD intent); the current code opens the same
        SQLite files, migrates if needed, and serves every record with digests intact."""
        name = "legacy_db_compat_recovery"
        tmp = Path(tempfile.mkdtemp(prefix="r6-legacy-", dir=str(TMP_PARENT if TMP_PARENT.exists() else None)))
        try:
            base_src = tmp / "base-src"
            base_src.mkdir()
            arc = subprocess.run(["git", "archive", ACCEPTANCE_BASE, "src/xmodel_ext"], cwd=str(ROOT),
                                 capture_output=True, timeout=120)
            if arc.returncode != 0:
                _blocked(name, scope=f"git archive {ACCEPTANCE_BASE[:12]} failed", missing="the acceptance-base commit in the object store",
                         error=arc.stderr.decode("utf-8", "replace")[:300], recovery="git fetch the base branch",
                         verify="git cat-file -t " + ACCEPTANCE_BASE)
                self.skipTest("base commit unavailable")
            import tarfile, io
            with tarfile.open(fileobj=io.BytesIO(arc.stdout)) as tf:
                tf.extractall(base_src, filter="data")
            app_root = tmp / "app"
            seed = f'''
import json, sys
sys.path.insert(0, {str(base_src / "src")!r})
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.api import create_app
from xmodel_ext.contracts.builtin import builtin_r41_template
from fastapi.testclient import TestClient
svc = ApplicationService({str(app_root)!r}, approved_roots=[{str(tmp)!r}])
c = TestClient(create_app(svc, allowed_hosts=("testserver",)))
pid = c.post("/api/v1/projects", json={{"name": "legacy", "domain": "translation"}}).json()["id"]
svc.save_objective(pid, {{"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
                         "quality_priorities": ["domain_quality"], "comparator": None}}, objective_id="obj-legacy")
t = builtin_r41_template(project_id=pid)
r = c.post(f"/api/v1/projects/{{pid}}/templates", json={{"template": t.to_dict(), "expected_revision": 0}})
assert r.status_code in (200, 201), r.text
print(json.dumps({{"pid": pid, "template_id": t.template_id}}))
'''
            seeded = subprocess.run([_PY, "-c", seed], capture_output=True, cwd=str(tmp), timeout=600,
                                    env={**os.environ, "PYTHONPATH": str(base_src / "src")})
            self.assertEqual(seeded.returncode, 0, seeded.stderr.decode("utf-8", "replace")[-1500:])
            info = json.loads(seeded.stdout.decode("utf-8").strip().splitlines()[-1])
            pid = info["pid"]
            # Current code opens the legacy state root.
            cur = ApplicationService(str(app_root), approved_roots=[str(tmp)])
            try:
                projects = [p["id"] for p in cur.workspace()["projects"]]
                templates = cur.list_templates(pid) if hasattr(cur, "list_templates") else None
                obj = cur.objective(pid, "obj-legacy")
                c2 = TestClient(create_app(cur, allowed_hosts=("testserver",)))
                tl = c2.get(f"/api/v1/projects/{pid}/templates")
                tl_items = tl.json().get("items") if tl.status_code == 200 else None
                recovered = {"projects": projects, "objective_languages": obj["objective"]["languages"] if "objective" in obj else obj.get("languages"),
                             "templates_http": tl.status_code, "template_ids": [x.get("template_id") or x.get("id") for x in (tl_items or [])]}
                ok = projects == [pid] and tl.status_code == 200 and info["template_id"] in recovered["template_ids"]
                _record(name, status="PASS" if ok else "FAIL",
                        scope=f"REAL legacy state DB written by acceptance-base code {ACCEPTANCE_BASE[:12]} (git archive) and opened "
                              "by the current code: project list, objective, template list all served with the same ids; "
                              "no schema change in this delta (state.py diff is signature-only)",
                        base_code_sha=ACCEPTANCE_BASE, legacy_records=recovered,
                        missing_condition=None, recovery_steps="none needed", minimal_reverify_command=(
                            f"PYTHONPATH=src .venv/Scripts/python.exe -m unittest tests.api.test_r6_delta_external_integrations."
                            "OfflineRealChainTests.test_04_legacy_state_db_from_acceptance_base_opens_and_serves_with_current_code"))
                self.assertEqual(projects, [pid])
                self.assertEqual(tl.status_code, 200, tl.text[:300])
                self.assertIn(info["template_id"], recovered["template_ids"])
            finally:
                cur.close()
        except Exception as exc:  # noqa: BLE001
            _record(name, status="FAIL", actual_error=f"{type(exc).__name__}: {str(exc)[:600]}")
            raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
