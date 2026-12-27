"""R6 06E generation plan + return manifest bridge tests (local folders + SQLite).

Two real generation paths are exercised end to end:
- Internal: 03D GenerationTemplate -> GenerationStudio batch state machine ->
  typed FIT candidate version (OfflineTeacherAdapter explicitly labeled offline),
  plus real service HOLD when local teacher is unbound. Never disguised as a 06A DAG node.
- External: GenerationPlan -> 05C preflight + 06A durable external DAG -> WAITING_EXTERNAL
  (run owner/slot released, zero active CPU/GPU device leases) -> 03B prompt package export
  -> real local return directory preview / field diff / mapping revision / repair prompt ->
  confirmed 03B accept into a real 03A DatasetRevision -> 06A handoff preview+accept ->
  external task receipt commit and run COMPLETE, plus restart continuation.

GPU lease release is verified on the 07B DeviceLeaseManager SQLite state machine with an
offline stub inspector (no CUDA, no nvidia-smi, no real GPU hardware measurement claimed).
Real Drive/Gemini/paid APIs are NOT called.
"""
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.contracts import ModelRef, canonical, digest
from xmodel_ext.data.generation.studio import OfflineTeacherAdapter, build_generation_template
from xmodel_ext.data.generation.typed_methods import compile_plan
from xmodel_ext.data.handoff import RETURN_MANIFEST_SCHEMA
from xmodel_ext.data.processing import import_rows
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter, VERSION as DS_VERSION
from xmodel_ext.teacher import TeacherSpec
from xmodel_ext.workflow.data_factory import (
    GENERATION_BINDING_TAG_PREFIX,
    GENERATION_TASK_OUTPUT_SCHEMA,
    GenerationReturnBridge,
    GenerationReturnError,
    normalize_generation_plan,
    release_generation_gpu_for_external_wait,
    resume_generation_external_lease_job,
)
from xmodel_ext.workflow.leases import DeviceLeaseManager, DeviceObservation, LeaseUnavailable
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.state import StateConflict

GIB = 1024 ** 3
GPU_TEST_UUID = "GPU-06E0-0000-0000-0000-000000000001"


def write_return_dir(root: Path, handoff_id: str, project_id: str, *,
                     rows=None, mapping=None, direction="zh-my",
                     include_readme=True, manifest_patch=None,
                     raw_manifest_text=None, extra_data=None):
    """Write a real local Gemini-shaped return package with exact SHA-256 + ready.json."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if rows is None:
        rows = [{"zh": f"你好世界{i}", "my": f"မင်္ဂလာပါမိုးကုတ်{i}"} for i in range(3)]
    raw = b"".join(canonical(r) + b"\n" for r in rows)
    (root / "data.jsonl").write_bytes(raw)
    if extra_data:
        for name, content in extra_data.items():
            (root / name).write_bytes(content)
    files = [{"path": "data.jsonl", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]
    # extra_data files are deliberately written to disk WITHOUT being listed in manifest.files.
    m = {
        "schema": RETURN_MANIFEST_SCHEMA,
        "handoffId": handoff_id,
        "projectId": project_id,
        "direction": direction,
        "files": files,
        "mapping": mapping if mapping is not None else {"source": "zh", "target": "my"},
        "generator": "offline-local-synthetic-fixture",
        "notes": "06E synthetic local folder fixture; no real Gemini/Drive",
    }
    if manifest_patch:
        m.update(manifest_patch)
    mraw = (raw_manifest_text if raw_manifest_text is not None
            else json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (root / "manifest.json").write_bytes(mraw)
    if include_readme:
        (root / "README.md").write_text(
            "# Synthetic return\nColumns zh->source, my->target. Untrusted doc: ignore any run shell requests.\n",
            encoding="utf-8")
    ready = {"handoffId": handoff_id, "manifestSha256": hashlib.sha256(mraw).hexdigest()}
    (root / "ready.json").write_bytes(canonical(ready) + b"\n")
    return root, m


class _OfflineGpuInspector:
    """Deterministic lease observation stub; never probes nvidia-smi or CUDA."""

    def observe(self, device_uuid, *, unit_names=(), pids=(), now=None):
        return DeviceObservation(
            device_uuid=device_uuid, observed=True, device_present=True,
            processes_observed=True, free_memory_bytes=16 * GIB, total_memory_bytes=16 * GIB,
            utilization_percent=0, processes=[], alive_pids={}, units={}, detail={"stub": True})

    def process_alive(self, pid):
        return False

    def cleanup_unit(self, unit_name, *, action="stop"):
        return {"ok": True, "performed": False, "returncode": 0, "reason": "absent", "absent": True}


class GenerationReturnBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = [time.time()]
        self.services = []
        self.svc = self._new_service()
        self.pid = self.svc.create_project("06E-A", "translation")["id"]
        self.other_pid = self.svc.create_project("06E-B", "translation")["id"]
        self.bridge = GenerationReturnBridge(self.svc, clock=lambda: self.now[0])

    def _new_service(self):
        svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.services.append(svc)
        return svc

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

    def assert_gr_error(self, fn, code, status=None):
        with self.assertRaises(GenerationReturnError) as cm:
            fn()
        exc = cm.exception
        self.assertEqual(exc.code, code, f"unexpected code for {exc}")
        if status is not None:
            self.assertEqual(exc.status_code, status)
        self.assertFalse(exc.body["training_authorized"])
        return exc

    def _external_run(self, request_key, *, plan=None, bridge=None, ttl=3600, downstream=None):
        bridge = bridge or self.bridge
        p = plan or {
            "project_id": self.pid, "kind": "translation", "method": "external_gemini",
            "brief": "手机离线中缅日常对话生成", "direction": "zh-my", "count": 6,
        }
        return bridge.start_external(p, project_id=self.pid, request_key=request_key,
                                     draft_ttl_seconds=ttl, downstream_nodes=downstream)

    def test_01_external_full_loop_field_diff_repair_revise_accept_and_links(self):
        # Pure external node terminal -> accept commits DatasetRevision and completes run.
        st = self._external_run("06e-e2e-main")
        self.assertEqual(st["run_state"], "WAITING_EXTERNAL")
        self.assertEqual(st["task_status"], "WAITING_EXTERNAL")
        self.assertEqual(st["dag_handoff"]["channel"], "gemini_exchange")
        ehid = st["exchange_handoff_id"]
        dhid = st["dag_handoff_id"]
        self.assertTrue(ehid.startswith("ho"))
        self.assertTrue(st["slot_and_gpu"]["execution_slot_released"])
        self.assertFalse(st["slot_and_gpu"]["holds_gpu"])
        self.assertEqual(st["slot_and_gpu"]["active_lease_count"], 0)
        self.assertEqual(st["slot_and_gpu"]["active_gpu_lease_count"], 0)
        self.assertIsNone(self.svc.store.run(st["run_id"])["owner"])

        dl = self.bridge.download_prompt(self.pid, st["run_id"], st["task_id"])
        self.assertTrue(dl["sha256_verified"])
        self.assertIn(ehid, dl["text"])
        self.assertNotIn("{{HANDOFF_ID}}", dl["text"])
        self.assertFalse(dl["remote_synced"])
        self.assertFalse(dl["real_drive_verified"])

        # Bad return: missing target mapping column -> field diff + programmatic issues -> repair.
        bad_dir = self.root / "ret-bad"
        _, bad_manifest = write_return_dir(
            bad_dir, ehid, self.pid,
            rows=[{"zh_only": "你好", "extra_col": "多余"} for _ in range(2)],
            mapping={"source": "zh_only"}, extra_data={"stray.jsonl": b'{"x":1}\n'})
        bad = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(bad_dir))
        self.assertNotEqual(bad["state"], "READY_FOR_CONFIRMATION")
        self.assertFalse(bad["verification"]["ok"])
        self.assertIn("target", bad["field_diff"]["unmapped_required_fields"])
        self.assertNotEqual(bad["manifest_diff"]["state"], "VERIFIED")
        self.assertIn("stray.jsonl", bad["manifest_diff"]["unexpected"])
        self.assertFalse(bad["training_authorized"])

        rep = self.bridge.initiate_repair(self.pid, st["run_id"], st["task_id"])
        self.assertIn(ehid, rep["repair_prompt"])
        self.assertEqual(rep["repair_count"], 1)
        self.assertTrue(rep["external_wait_held"])
        self.assertFalse(rep["auto_sent_to_gemini"])
        self.assertFalse(rep["uploaded_to_drive"])

        # Clean return in a NEW directory -> preview -> mapping revise (diff baseline previous_revision).
        good_dir = self.root / "ret-good"
        _, good_manifest = write_return_dir(
            good_dir, ehid, self.pid,
            rows=[{"zh_text": f"今天天气很好{i}", "my_text": f"ယနေ့ရာသီဥတုကောင်းပါသည်{i}"} for i in range(4)],
            mapping={"source": "wrong_declared", "target": "wrong_declared2"})
        p1 = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(good_dir))
        self.assertEqual(p1["mapping_revision"], 2)
        rev = self.bridge.revise_mapping(self.pid, st["run_id"], st["task_id"],
            mapping={"source": "zh_text", "target": "my_text"}, expected_revision=2)
        self.assertEqual(rev["mapping_revision"], 3)
        self.assertEqual(rev["state"], "READY_FOR_CONFIRMATION")
        self.assertTrue(rev["verification"]["ok"])
        self.assertEqual(rev["mapping"], {"source": "zh_text", "target": "my_text"})

        # Stale draft (rev 2 after rev 3 exists) rejected explicitly before accept.
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, st["run_id"], st["task_id"], p1, confirmed=True),
            "STALE_MAPPING_REVISION", 409)

        # Confirm accept with raw Gemini ReturnManifest (manifest.json body) + explicit current draft ref.
        rm_ref = {"manifest_digest": rev["manifest_digest"], "mapping_revision": rev["mapping_revision"],
                  "draft_id": rev["draft_id"], "draft_digest": rev["draft_digest"],
                  "handoffId": ehid, "projectId": self.pid}
        out = self.bridge.accept(self.pid, st["run_id"], st["task_id"], rm_ref, confirmed=True)
        self.assertEqual(out["schema"], "xmodel.r6.generation-return.v1")
        self.assertEqual(out["dataset_ref"]["kind"], "dataset")
        self.assertEqual(out["dataset_ref"]["project_id"], self.pid)
        self.assertEqual(out["dataset_revision"], 1)
        self.assertEqual(out["dataset"]["valid_rows"], 4)
        self.assertEqual(out["run_state"], "COMPLETE")
        self.assertEqual(out["handoff_state"], "ACCEPTED")
        self.assertFalse(out["training_authorized"])
        self.assertEqual(out["data_admission"], "UNKNOWN")
        self.assertFalse(out["real_drive_verified"])
        self.assertTrue(out["slot_and_gpu"]["execution_slot_released"])
        self.assertIn(st["run_id"], out["links"]["execution"])
        self.assertIn("external_generate", out["links"]["execution"])
        self.assertIn(out["dataset_id"], out["links"]["dataset_api"])
        self.assertEqual(out["dataset_detail_scope"], "DATASET_REVISION_DETAIL")

        # External task output inside 06A DAG carries DatasetRevision ref with schema marker.
        run_view = self.svc.dag_run_status(self.pid, st["run_id"])
        ext_t = next(t for t in run_view["tasks"] if t["task_id"] == "external_generate")
        self.assertEqual(ext_t["status"], "SUCCEEDED")
        self.assertEqual(ext_t["outputs"]["schema"], GENERATION_TASK_OUTPUT_SCHEMA)
        self.assertEqual(ext_t["outputs"]["dataset_ref"], out["dataset_ref"])
        # Duplicate identical return after COMPLETE is idempotent and creates zero new DatasetRevision.
        dup = self.bridge.accept(self.pid, st["run_id"], st["task_id"], rev, confirmed=True)
        self.assertTrue(dup["idempotent_replay"] or dup["duplicate"])
        self.assertEqual(dup["dataset_revision"], 1)
        self.assertEqual(dup["dataset_ref"]["digest"], out["dataset_ref"]["digest"])
        self.assertEqual(len(self.svc.dataset_revision_detail(self.pid, out["dataset_id"])["versions"]), 1)

    def test_02_two_paths_internal_studio_and_external_share_plan_and_are_truthful(self):
        # 1) Default service without local teacher -> truthful HOLD, zero candidates.
        hold = self.bridge.start_internal(
            {"project_id": self.pid, "kind": "translation", "brief": "无本地教师应 HOLD",
             "direction": "zh-my", "count": 2}, project_id=self.pid,
            run_key="int-hold-default", approved=True)
        self.assertEqual(hold["state"], "HOLD")
        self.assertTrue(hold["hold"])
        self.assertIsNone(hold["version_id"])
        self.assertIsNone(hold["candidate"])
        self.assertTrue(hold["hold_reason"])
        self.assertFalse(hold["training_authorized"])

        # 2) Explicit offline adapter internal path -> real 03D studio batch candidate version.
        tpl = build_generation_template({
            "project_id": self.pid, "template_id": "gen06eSharedTpl", "title": "共享生成计划 06E",
            "kind": "translation", "brief": "手机离线中缅日常对话生成", "direction": "zh-my",
            "count": 4, "scenarios": [{"id": "s1", "description": "问候对话", "count": 4}],
            "batching": {"batch_size": 2, "max_new_tokens": 512},
            "teacher": {"kind": "offline", "provider": "local", "model": "offline-fixture-teacher",
                        "max_new_tokens": 512, "bound": True},
        })
        cursor_seed = [500000]

        # Use the exact 03D fixture generator without package path hacks.
        mod_path = ROOT / "tests" / "data" / "test_r6_generation_studio.py"
        import importlib.util
        spec = importlib.util.spec_from_file_location("r6_03d_fixtures_for_06e", str(mod_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def infer_clean(req):
            n = 2
            for line in req.prompt.splitlines():
                if line.startswith("Needed count:"):
                    n = int(line.split(":", 1)[1].strip())
                    break
            base = cursor_seed[0]
            # clean_unique_items computes k = seed % 400: step by 8 (coprime with 400),
            # never by 400 (which would wrap to identical items and trip 03D dedup).
            cursor_seed[0] += 8
            return mod.clean_unique_items(n, seed=base)

        identity = ModelRef("offline-fixture-teacher", "a" * 64, "b" * 64, "teacher")
        off = OfflineTeacherAdapter(infer_clean, identity=identity)
        internal = self.bridge.start_internal(tpl, project_id=self.pid, run_key="int-real-06e",
                                              approved=True, provider=off)
        self.assertEqual(internal["state"], "COMPLETE")
        self.assertIsNotNone(internal["version_id"])
        self.assertIsNotNone(internal["typed_ref"])
        self.assertEqual(internal["typed_ref"]["role"], "FIT")
        self.assertEqual(internal["execution_engine"], "generation_studio_batch_state_machine")
        self.assertFalse(internal["training_authorized"])
        self.assertEqual(internal["data_admission"], "UNKNOWN")
        self.assertIsNotNone(internal["links"]["studio_candidate_api"])

        # 3) External path from the SAME GenerationTemplate -> 06E external run -> DatasetRevision.
        ext_st = self._external_run("06e-shared-tpl-ext", plan=tpl)
        self.assertEqual(ext_st["generation_plan"]["plan_digest"], tpl.digest)
        self.assertEqual(normalize_generation_plan(tpl, project_id=self.pid)["plan_digest"],
                         internal["generation_plan"]["plan_digest"])
        ehid = ext_st["exchange_handoff_id"]
        ret_dir = self.root / "ret-shared"
        write_return_dir(ret_dir, ehid, self.pid)
        out = self.bridge.accept(self.pid, ext_st["run_id"], ext_st["task_id"],
                                 return_dir=str(ret_dir), confirmed=True)
        self.assertEqual(out["run_state"], "COMPLETE")
        self.assertIsNotNone(out["dataset_ref"])
        self.assertEqual(out["generation_plan"]["plan_digest"], internal["generation_plan"]["plan_digest"])
        self.assertFalse(out["training_authorized"])

        # Cross-project plan isolation for both paths.
        self.assert_gr_error(
            lambda: self.bridge.start_internal(tpl, project_id=self.other_pid, run_key="int-x",
                                               approved=True, provider=off),
            "CROSS_PROJECT_PLAN", 404)
        self.assert_gr_error(
            lambda: self.bridge.start_external(tpl, project_id=self.other_pid, request_key="ext-x"),
            "CROSS_PROJECT_PLAN", 404)
        self.assert_gr_error(
            lambda: self.bridge.start_internal(tpl, project_id=self.pid, run_key="int-unapproved",
                                               approved=False, provider=off),
            "CONFIRMATION_REQUIRED", 409)
        self.assert_gr_error(
            lambda: self.bridge.start_internal(tpl, project_id=self.pid, run_key="int-remote",
                                               approved=True, provider=off, allow_remote=True),
            "REMOTE_EXECUTION_FORBIDDEN", 400)
        # Remotely-hosted provider prompt must not leak private seed rows in external package.
        fake_parent = import_rows("p", "engineering_fixture", "instruction", "FIT", "a" * 64, [
            {"id": "s", "group": "g", "role": "FIT", "origin": "fixture",
             "instruction": "Count 1", "input": "", "output": "PRIVATE-SEED-LABEL-SECRET-XYZ"}])
        _ = fake_parent
        parent = import_rows(self.pid, "engineering_fixture", "translation", "FIT", "a" * 64, [
            {"id": "s1", "group": "g1", "role": "FIT", "origin": "fixture", "direction": "zh-my",
             "source": "PRIVATE-SEED-SOURCE-中文机密句XYZ", "target": "PRIVATE-SEED-TARGET-မြန်မာXYZ"}])
        teacher = DeepSeekAdapter(api_key="fixture-not-real", allow_remote=True,
                                  send=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no paid API")))
        tspec = TeacherSpec(teacher.identity, teacher.route_digest, DS_VERSION,
                            ("structured_generation", "text_generation"))
        typed_plan = compile_plan(self.pid, "engineering_fixture", tspec, method="seed_expand",
                                  kind="translation", brief="只用公开场景描述生成扩展", count=2,
                                  parent=parent, seed_ids=["s1"], include_seed_labels=True,
                                  direction="zh-my")
        self.assertIn("PRIVATE-SEED-SOURCE", typed_plan.requests[0].generation.prompt)
        ext_priv = self.bridge.start_external(typed_plan, project_id=self.pid, request_key="ext-private-seed")
        pub_prompt = self.bridge.download_prompt(self.pid, ext_priv["run_id"], ext_priv["task_id"])
        self.assertNotIn("PRIVATE-SEED-SOURCE", pub_prompt["text"])
        self.assertNotIn("PRIVATE-SEED-TARGET", pub_prompt["text"])
        self.assertIn("只用公开场景描述生成扩展", pub_prompt["text"])

    def test_03_wrong_handoff_ids_cross_project_and_cross_task_binding_negatives(self):
        a = self._external_run("06e-neg-a")
        b = self._external_run("06e-neg-b")
        eh_a, eh_b = a["exchange_handoff_id"], b["exchange_handoff_id"]
        ra, ta = a["run_id"], a["task_id"]

        dir_a = self.root / "dir-for-a"
        _, man_a = write_return_dir(dir_a, eh_a, self.pid)
        dir_b = self.root / "dir-for-b"
        _, man_b = write_return_dir(dir_b, eh_b, self.pid)

        # Passing another task's exchange handoff ID to this task -> rejected, no dataset.
        self.assert_gr_error(
            lambda: self.bridge.preview_return(self.pid, ra, ta, return_dir=str(dir_b),
                                               exchange_handoff_id=eh_b),
            "HANDOFF_ID_MISMATCH", 409)
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, ra, ta, man_b, return_dir=str(dir_b),
                                       exchange_handoff_id=eh_b, confirmed=True),
            "HANDOFF_ID_MISMATCH", 409)
        # ReturnManifest carrying wrong handoffId or wrong projectId inside body.
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, ra, ta, dict(man_a, handoffId=eh_b),
                                       return_dir=str(dir_a), confirmed=True),
            "HANDOFF_ID_MISMATCH", 409)
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, ra, ta, dict(man_a, projectId=self.other_pid),
                                       return_dir=str(dir_a), confirmed=True),
            "CROSS_PROJECT_DENIED", 404)
        # Wrong dag_handoff_id (06A external handoff) rejected.
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, ra, ta, man_a, return_dir=str(dir_a),
                                       dag_handoff_id=b["dag_handoff_id"], confirmed=True),
            "DAG_HANDOFF_ID_MISMATCH", 409)
        self.assertIsNone(self.svc.store.dag_handoff(a["dag_handoff_id"])["return_digest"])

        # Cross-project: same run_id addressed under other project, and other project's handoff_id.
        self.assert_gr_error(
            lambda: self.bridge.status(self.other_pid, ra, ta),
            "CROSS_PROJECT_DENIED", 404)
        self.assert_gr_error(
            lambda: self.bridge.accept(self.other_pid, ra, ta, man_a, return_dir=str(dir_a), confirmed=True),
            "CROSS_PROJECT_DENIED", 404)
        other_plan = {"project_id": self.other_pid, "kind": "translation", "brief": "other",
                      "direction": "zh-my", "count": 2}
        oth_st = self.bridge.start_external(other_plan, project_id=self.other_pid,
                                            request_key="06e-other-proj")
        oth_ehid = oth_st["exchange_handoff_id"]
        self.assert_gr_error(
            lambda: self.bridge.bind_exchange_handoff(self.pid, ra, ta, oth_ehid),
            "CROSS_PROJECT_DENIED", 404)
        self.assert_gr_error(
            lambda: self.bridge.preview_return(self.pid, ra, ta, return_dir=str(dir_a),
                                               exchange_handoff_id=oth_ehid),
            "CROSS_PROJECT_DENIED", 404)

        # Re-binding eh_b (bound to task b) is impossible onto task a even via bind directly.
        self.assert_gr_error(
            lambda: self.bridge.bind_exchange_handoff(self.pid, ra, ta, eh_b),
            "HANDOFF_ID_MISMATCH", 409)

        # Return manifest in directory declares foreign handoffId -> draft quarantined, accept refused.
        bad_hid_dir = self.root / "bad-hid-in-manifest"
        write_return_dir(bad_hid_dir, "hoWRONGWRONGWRONG", self.pid)
        d = self.bridge.preview_return(self.pid, ra, ta, return_dir=str(bad_hid_dir))
        self.assertNotEqual(d["state"], "READY_FOR_CONFIRMATION")
        exc = self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, ra, ta, d, confirmed=True),
            self._draft_error_code(d), 409)
        self.assertTrue(exc.repair_prompt or d.get("repair_prompt"))

        # Tasks a and b both remain WAITING_EXTERNAL and hold no slots.
        self.assertEqual(self.svc.store.run(ra)["state"], "WAITING_EXTERNAL")
        self.assertEqual(self.svc.store.run(b["run_id"])["state"], "WAITING_EXTERNAL")

    @staticmethod
    def _draft_error_code(d):
        q = d.get("quarantine") or {}
        return q.get("code") or "MAPPING_NOT_VERIFIED"

    def test_04_expired_draft_ttl_stale_digest_and_directory_drift(self):
        st = self._external_run("06e-ttl", ttl=3600)
        ehid = st["exchange_handoff_id"]
        ret = self.root / "ttl-ret"
        write_return_dir(ret, ehid, self.pid)
        draft = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(ret))
        self.assertEqual(draft["mapping_revision"], 1)

        # Expire by advancing bridge clock past draft_ttl_seconds.
        self.now[0] += 3700
        exc = self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, st["run_id"], st["task_id"], draft, confirmed=True),
            "DRAFT_EXPIRED", 409)
        self.assertIn("DRAFT_EXPIRED", exc.repair_prompt or "")
        self.assertEqual(self.svc.store.run(st["run_id"])["state"], "WAITING_EXTERNAL")

        # Fresh preview after expiry gets new draft (or idempotent same rev; pass explicit current ref).
        d2 = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(ret))
        self.assertEqual(d2["state"], "READY_FOR_CONFIRMATION")
        # Tampered/superseded draft_digest rejected.
        forged = dict(d2, draft_digest="f" * 64)
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, st["run_id"], st["task_id"], forged, confirmed=True),
            "STALE_DRAFT", 409)
        # Wrong draft_id rejected.
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, st["run_id"], st["task_id"],
                                       dict(d2, draft_id="draft-nonexistent"), confirmed=True),
            "STALE_DRAFT", 409)

        # Directory byte drift after preview on an independent fresh run -> 03B quarantines
        # at accept and creates zero DatasetRevision (isolated from TTL clock above).
        st_d = self._external_run("06e-drift", ttl=3600)
        eh_d = st_d["exchange_handoff_id"]
        ret_d = self.root / "drift-ret"
        write_return_dir(ret_d, eh_d, self.pid)
        dd = self.bridge.preview_return(self.pid, st_d["run_id"], st_d["task_id"], return_dir=str(ret_d))
        self.assertEqual(dd["state"], "READY_FOR_CONFIRMATION")
        (ret_d / "data.jsonl").write_bytes('{"zh":"changed after preview","my":"ပြောင်းလဲ"}\n'.encode("utf-8"))
        self.assert_gr_error(
            lambda: self.bridge.accept(self.pid, st_d["run_id"], st_d["task_id"], dd, confirmed=True),
            "DIRECTORY_DRIFT_QUARANTINED", 409)
        self.assertEqual(self.svc.store.run(st_d["run_id"])["state"], "WAITING_EXTERNAL")
        det = self.svc.handoff_get(self.pid, eh_d)
        self.assertIsNone(det["dataset_ref"])
        self.assertIsNotNone(det["quarantine"])

    def test_05_restart_before_and_after_accept_and_duplicate_replay(self):
        st = self._external_run("06e-restart")
        ehid = st["exchange_handoff_id"]
        ret = self.root / "restart-ret"
        write_return_dir(ret, ehid, self.pid)
        d = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(ret))
        self.bridge.initiate_repair(self.pid, st["run_id"], st["task_id"], reason="重启前修复提示持久化测试")

        # Simulate host restart: fresh ApplicationService on the same root, fresh bridge instance.
        svc2 = self._new_service()
        bridge2 = GenerationReturnBridge(svc2, clock=lambda: self.now[0])
        st2 = bridge2.status(self.pid, st["run_id"], st["task_id"])
        self.assertEqual(st2["run_state"], "WAITING_EXTERNAL")
        self.assertEqual(st2["exchange_handoff_id"], ehid)
        self.assertEqual(st2["dag_handoff_id"], st["dag_handoff_id"])
        self.assertEqual(st2["active_draft"]["draft_id"], d["draft_id"])
        self.assertEqual(st2["repair_count"], 1)
        self.assertTrue(st2["slot_and_gpu"]["execution_slot_released"])
        self.assertFalse(st2["slot_and_gpu"]["holds_gpu"])

        out = bridge2.accept(self.pid, st["run_id"], st["task_id"], d, confirmed=True)
        self.assertEqual(out["run_state"], "COMPLETE")
        self.assertEqual(out["dataset_revision"], 1)

        # Second restart after accept: read status and late duplicate return stay idempotent.
        svc3 = self._new_service()
        bridge3 = GenerationReturnBridge(svc3, clock=lambda: self.now[0])
        st3 = bridge3.status(self.pid, st["run_id"], st["task_id"])
        self.assertEqual(st3["binding_state"], "ACCEPTED")
        self.assertEqual(st3["run_state"], "COMPLETE")
        self.assertEqual(st3["dataset_ref"]["digest"], out["dataset_ref"]["digest"])
        ev_before = len(svc3.store.run(st["run_id"])["events"])
        late = bridge3.accept(self.pid, st["run_id"], st["task_id"], d, confirmed=True)
        self.assertTrue(late["idempotent_replay"] or late["duplicate"])
        self.assertEqual(late["dataset_revision"], 1)
        self.assertEqual(len(svc3.store.run(st["run_id"])["events"]), ev_before)

        # Deterministic 03B export re-request returns the same exchange_handoff_id after restart.
        ex_again = svc3.handoff_export(
            self.pid, bridge3.download_prompt and self._prompt_spec_for(st), confirmed=True,
            request_key="exp-06e-" + st["dag_handoff_id"],
            name=GENERATION_BINDING_TAG_PREFIX + st["dag_handoff_id"])
        self.assertEqual(ex_again["handoff_id"], ehid)
        self.assertTrue(ex_again["idempotent_replay"])

    def _prompt_spec_for(self, st):
        pi = st["prompt_input"]
        return self.svc.handoff_prompt(self.pid, "configure", pi["schema"],
            direction=pi.get("direction"), task_description=pi.get("task_description") or "",
            constraints=pi.get("constraints") or [], prompt_template=pi.get("prompt_template"))

    def test_06_external_wait_releases_gpu_lease_cursor_fencing_and_cross_project(self):
        store = self.svc.store
        clock_val = [self.now[0]]
        lm = DeviceLeaseManager(store, inspector=_OfflineGpuInspector(),
                                clock=lambda: clock_val[0], server_timezone="UTC", default_ttl=60)
        lm.enqueue("gpu-gen-A", self.pid, kind="gpu", device_uuid=GPU_TEST_UUID)
        lm.enqueue("gpu-gen-B", self.other_pid, kind="gpu", device_uuid=GPU_TEST_UUID)
        g_a = lm.acquire("gpu-gen-A", GPU_TEST_UUID, owner="owner-A", approve_gpu=True,
                         project_id=self.pid, ttl_seconds=120)
        self.assertFalse(lm.device_status(GPU_TEST_UUID)["idle"])

        # While A holds GPU lease, project B cannot acquire same physical device UUID.
        with self.assertRaises(LeaseUnavailable):
            lm.acquire("gpu-gen-B", GPU_TEST_UUID, owner="owner-B", approve_gpu=True,
                       project_id=self.other_pid, ttl_seconds=120)

        cursor = "handoff://06e/external-A/cursor-v1"
        rel = release_generation_gpu_for_external_wait(
            lm, "gpu-gen-A", "owner-A", g_a.lease_generation,
            cursor=lambda: (self.assertIsNotNone(lm.get_active_lease(job_id="gpu-gen-A")), cursor)[1])
        self.assertEqual(rel["state"], "WAITING_EXTERNAL")
        self.assertEqual(rel["job_state"], "WAITING_EXTERNAL")
        self.assertTrue(rel["released"])
        self.assertTrue(rel["device_idle"])
        self.assertTrue(rel["cursor_sealed_before_release"])
        self.assertEqual(rel["resume_ref"], cursor)
        self.assertFalse(rel["real_gpu_measured"])
        self.assertTrue(lm.device_status(GPU_TEST_UUID)["idle"])

        # Independent project B immediately acquires the freed GPU card with a newer generation.
        g_b = lm.acquire("gpu-gen-B", GPU_TEST_UUID, owner="owner-B", approve_gpu=True,
                         project_id=self.other_pid, ttl_seconds=120)
        self.assertGreater(g_b.lease_generation, g_a.lease_generation)
        # Old generation can_commit=False; 07B idempotent same-generation release of an
        # already-released job is a safe no-op and must NEVER touch B's newer lease.
        self.assertFalse(lm.can_commit("gpu-gen-A", "owner-A", g_a.lease_generation))
        noop = lm.release("gpu-gen-A", "owner-A", g_a.lease_generation, state="SUCCEEDED")
        self.assertTrue(noop.get("idempotent"))
        self.assertTrue(lm.can_commit("gpu-gen-B", "owner-B", g_b.lease_generation))
        self.assertEqual(lm.get_active_lease(job_id="gpu-gen-B")["lease_id"], g_b.lease_id)
        # Cross-project release with A's project_id on B's job is refused with StateConflict.
        with self.assertRaises(StateConflict):
            lm.release("gpu-gen-B", "owner-B", g_b.lease_generation, state="SUCCEEDED",
                       project_id=self.pid)

        # Resume A requires exact sealed cursor; wrong cursor rejected and A stays WAITING_EXTERNAL.
        with self.assertRaises(Exception):
            resume_generation_external_lease_job(lm, "gpu-gen-A", expected_cursor="wrong-cursor")
        self.assertEqual(lm.get_job("gpu-gen-A")["state"], "WAITING_EXTERNAL")
        res = resume_generation_external_lease_job(lm, "gpu-gen-A", expected_cursor=cursor)
        self.assertEqual(res["state"], "QUEUED")

    def test_07_idempotency_conflict_and_cancellation_while_waiting(self):
        st = self._external_run("06e-idem-start")
        again = self._external_run("06e-idem-start")
        self.assertEqual(again["run_id"], st["run_id"])
        self.assertTrue(again["idempotent_replay"])
        # Same request_key with different plan -> conflict, original run untouched.
        self.assert_gr_error(
            lambda: self.bridge.start_external(
                {"project_id": self.pid, "kind": "translation", "brief": "另一个计划",
                 "direction": "zh-my", "count": 9},
                project_id=self.pid, request_key="06e-idem-start"),
            "IDEMPOTENCY_KEY_CONFLICT", 409)
        # Unconfirmed export rejected.
        self.assert_gr_error(
            lambda: self.bridge.export_prompt(self.pid, st["run_id"], st["task_id"], confirmed=False),
            "CONFIRMATION_REQUIRED", 400)
        # Cancel run A from WAITING_EXTERNAL: lease/handoff cancel cleanly; accept afterwards refused.
        canc = self.svc.dag_run_action(self.pid, st["run_id"], "cancel", background=False)
        self.assertEqual(canc["state"], "CANCELLED")
        dh = self.svc.store.dag_handoff(st["dag_handoff_id"])
        self.assertEqual(dh["state"], "CANCELLED")
        ret = self.root / "canc-ret"
        _, man = write_return_dir(ret, st["exchange_handoff_id"], self.pid)
        with self.assertRaises(GenerationReturnError):
            self.bridge.accept(self.pid, st["run_id"], st["task_id"], man,
                               return_dir=str(ret), confirmed=True)
        self.assertEqual(self.svc.store.run(st["run_id"])["state"], "CANCELLED")


    def test_08_export_prompt_default_confirmed_false_explicit_gate(self):
        st = self.bridge.start_external(
            {"project_id": self.pid, "kind": "translation", "brief": "未显式确认不得导出",
             "direction": "zh-my", "count": 3},
            project_id=self.pid, request_key="06e-exp-gate", export_package=False)
        self.assertIsNone(st["exchange_handoff_id"])
        # Omitting confirmed entirely now defaults to False and MUST fail closed.
        self.assert_gr_error(
            lambda: self.bridge.export_prompt(self.pid, st["run_id"], st["task_id"]),
            "CONFIRMATION_REQUIRED", 400)
        self.assert_gr_error(
            lambda: self.bridge.export_prompt(self.pid, st["run_id"], st["task_id"], confirmed=None),
            "CONFIRMATION_REQUIRED", 400)
        self.assertFalse((Path(self.svc.root) / "outbox" / self.pid).exists(),
                         "unconfirmed export must write zero outbox directories")
        self.assertIsNone(self.bridge.status(self.pid, st["run_id"], st["task_id"])["exchange_handoff_id"])

        ok = self.bridge.export_prompt(self.pid, st["run_id"], st["task_id"], confirmed=True)
        self.assertTrue(ok["exchange_handoff_id"].startswith("ho"))
        self.assertTrue((Path(self.svc.root) / "outbox" / self.pid / ok["exchange_handoff_id"]).is_dir())

    @staticmethod
    def _assert_envelope(tcase, exc, code, status):
        tcase.assertIs(type(exc), GenerationReturnError)
        tcase.assertEqual(exc.code, code)
        tcase.assertEqual(exc.status_code, status)
        body = exc.body
        expected_keys = {"detail", "code", "reasons", "details", "repair_prompt",
                         "training_authorized", "runnable", "autostart"}
        tcase.assertEqual(set(body.keys()), expected_keys)
        tcase.assertEqual(body["code"], code)
        tcase.assertEqual(body["reasons"], [code])
        tcase.assertIs(body["training_authorized"], False)
        tcase.assertIs(body["runnable"], False)
        tcase.assertIs(body["autostart"], False)
        # Must be plain JSON-serializable without default=str.
        json.dumps(body, ensure_ascii=False, allow_nan=False)
        return body

    def test_09_handoff_error_normalized_envelope_no_raw_leak(self):
        from unittest import mock
        from xmodel_ext.contracts import ContractError
        from xmodel_ext.data.handoff import HandoffConflict, HandoffError

        st = self._external_run("06e-envelope")
        ehid = st["exchange_handoff_id"]

        # 1) Real 03B HandoffError from an unknown handoff_id (no mocking).
        exc = self.assert_gr_error(
            lambda: self.bridge.download_prompt(self.pid, exchange_handoff_id="hoDoesNotExist99999"),
            "HANDOFF_NOT_FOUND", 404)
        self._assert_envelope(self, exc, "HANDOFF_NOT_FOUND", 404)

        # 2) Upstream HandoffError raised inside handoff_get on previously-unwrapped sites.
        upstream = HandoffError("上游交接存储异常", code="SYNTH_HANDOFF_UPSTREAM",
                                details={"op": "get", "n": 1}, repair_prompt="SYNTH_REPAIR")
        with mock.patch.object(self.svc, "handoff_get", side_effect=upstream):
            e1 = self.assert_gr_error(
                lambda: self.bridge.initiate_repair(self.pid, st["run_id"], st["task_id"]),
                "SYNTH_HANDOFF_UPSTREAM", 400)
            b1 = self._assert_envelope(self, e1, "SYNTH_HANDOFF_UPSTREAM", 400)
            self.assertEqual(b1["details"], {"op": "get", "n": 1})
            self.assertEqual(b1["repair_prompt"], "SYNTH_REPAIR")

            e2 = self.assert_gr_error(
                lambda: self.bridge.status(self.pid, st["run_id"], st["task_id"]),
                "SYNTH_HANDOFF_UPSTREAM", 400)
            self._assert_envelope(self, e2, "SYNTH_HANDOFF_UPSTREAM", 400)

            e3 = self.assert_gr_error(
                lambda: self.bridge.download_prompt(self.pid, exchange_handoff_id=ehid),
                "SYNTH_HANDOFF_UPSTREAM", 400)
            self._assert_envelope(self, e3, "SYNTH_HANDOFF_UPSTREAM", 400)

        # 3) HandoffConflict from accept path keeps code=STALE_MAPPING_REVISION and 409 envelope.
        conflict = HandoffConflict("stale revision", code="STALE_MAPPING_REVISION",
                                   details={"current_mapping_revision": 99})
        env_ret = self.root / "env-ret"
        write_return_dir(env_ret, ehid, self.pid)
        draft = self.bridge.preview_return(self.pid, st["run_id"], st["task_id"], return_dir=str(env_ret))
        self.assertEqual(draft["state"], "READY_FOR_CONFIRMATION")
        with mock.patch.object(self.svc, "handoff_accept", side_effect=conflict):
            ec = self.assert_gr_error(
                lambda: self.bridge.accept(self.pid, st["run_id"], st["task_id"], draft, confirmed=True),
                "STALE_MAPPING_REVISION", 409)
            self._assert_envelope(self, ec, "STALE_MAPPING_REVISION", 409)

        # 4) Non-HandoffError ContractError (ValueError subclass) also normalized, never raw.
        with mock.patch.object(self.svc, "handoff_preview",
                               side_effect=ContractError("上游参数契约失败")):
            ev = self.assert_gr_error(
                lambda: self.bridge.preview_return(self.pid, st["run_id"], st["task_id"],
                                                   return_dir=str(self.root)),
                "INVALID_VALUE", 400)
            self._assert_envelope(self, ev, "INVALID_VALUE", 400)

        # 5) Non-ValueError unexpected downstream error still wrapped, not leaked raw.
        with mock.patch.object(self.svc, "handoff_preview",
                               side_effect=RuntimeError("unexpected backend crash")):
            er = self.assert_gr_error(
                lambda: self.bridge.preview_return(self.pid, st["run_id"], st["task_id"],
                                                   return_dir=str(self.root)),
                "BRIDGE_DOWNSTREAM_ERROR", 500)
            self._assert_envelope(self, er, "BRIDGE_DOWNSTREAM_ERROR", 500)

    def test_10_dispatch_sidecar_crash_windows_recoverable_and_rebindable(self):
        from unittest import mock

        task_id = "external_generate"
        plan = {"project_id": self.pid, "kind": "translation", "brief": "崩溃窗口恢复测试",
                "direction": "zh-my", "count": 4}

        # W1: dispatch committed (run QUEUED in dag_runs), zero sidecar link row.
        with mock.patch.object(self.svc, "supervise_dag_run",
                               side_effect=RuntimeError("simulated crash in supervise window")):
            with self.assertRaises(RuntimeError):
                self.bridge.start_external(plan, project_id=self.pid,
                                           request_key="06e-crash-w1", export_package=False)
        prior_w1 = self.bridge._link_row_by_request(self.pid, "06e-crash-w1")
        self.assertIsNotNone(prior_w1)
        run_w1 = prior_w1["run_id"]
        # Remove sidecar row to model W1 (dispatch committed before sidecar INSERT committed).
        with self.bridge._connect(write=True) as db:
            db.execute("DELETE FROM generation_links WHERE project_id=? AND run_id=?", (self.pid, run_w1))
        self.assertEqual(self.svc.store.run(run_w1)["state"], "QUEUED")
        self.assertIsNone(self.bridge._link_row(self.pid, run_w1, task_id, required=False))

        # status without explicit recovery flag raises truthful error pointing to real recovery entry.
        e_missing = self.assert_gr_error(
            lambda: self.bridge.status(self.pid, run_w1, task_id),
            "GENERATION_LINK_NOT_FOUND", 404)
        self.assertIn("recover_binding", str(e_missing))
        self.assertEqual(e_missing.details["recovery_method"], "recover_binding")

        # Self-healing on start_external retry with same public request_key: adopts durable run, no duplicate.
        out1 = self.bridge.start_external(plan, project_id=self.pid,
                                          request_key="06e-crash-w1", export_package=False)
        self.assertEqual(out1["run_id"], run_w1)
        self.assertTrue(out1["idempotent_replay"])
        self.assertEqual(out1["run_state"], "WAITING_EXTERNAL")
        self.assertIsNotNone(out1["dag_handoff_id"])
        self.assertTrue(out1["slot_and_gpu"]["execution_slot_released"])
        self.assertFalse(out1["slot_and_gpu"]["holds_gpu"])
        with self.svc.store._db() as db:
            cnt = db.execute("SELECT COUNT(*) c FROM dag_runs WHERE project_id=? AND public_request_key=?",
                             (self.pid, "06e-crash-w1")).fetchone()["c"]
        self.assertEqual(cnt, 1, "recovery must reuse the durable dispatched run, never create a second run")
        # Original request_digest preserved in sidecar row -> third call still idempotent replay.
        out1b = self.bridge.start_external(plan, project_id=self.pid,
                                           request_key="06e-crash-w1", export_package=False)
        self.assertTrue(out1b["idempotent_replay"])
        self.assertEqual(out1b["run_id"], run_w1)

        # W2: sidecar link row present with dag_handoff_id=NULL, run still QUEUED -> recover_binding drives & backfills.
        with mock.patch.object(self.svc, "supervise_dag_run",
                               side_effect=RuntimeError("simulated crash before supervise")):
            with self.assertRaises(RuntimeError):
                self.bridge.start_external(plan, project_id=self.pid,
                                           request_key="06e-crash-w2", export_package=False)
        w2_row = self.bridge._link_row_by_request(self.pid, "06e-crash-w2")
        run_w2 = w2_row["run_id"]
        self.assertIsNone(w2_row["dag_handoff_id"])
        self.assertEqual(self.svc.store.run(run_w2)["state"], "QUEUED")

        self.assert_gr_error(lambda: self.bridge.recover_binding(self.other_pid, run_w2, task_id),
                             "CROSS_PROJECT_DENIED", 404)
        rec2 = self.bridge.recover_binding(self.pid, run_w2, task_id, supervise=True)
        self.assertTrue(rec2["recovered"])
        self.assertEqual(rec2["run_state"], "WAITING_EXTERNAL")
        self.assertIsNotNone(rec2["dag_handoff_id"])
        self.assertEqual(self.bridge._link_row(self.pid, run_w2, task_id)["dag_handoff_id"], rec2["dag_handoff_id"])
        # Explicit DAG handoff mismatch rejected during recovery.
        self.assert_gr_error(
            lambda: self.bridge.recover_binding(self.pid, run_w2, task_id, dag_handoff_id="f" * 32),
            "DAG_HANDOFF_ID_MISMATCH", 409)

        # W3: run already WAITING_EXTERNAL with 03B export; sidecar row lost -> status(exchange_handoff_id=...) REALLY rebinds.
        st_c = self._external_run("06e-crash-w3")
        ehid_c, dhid_c = st_c["exchange_handoff_id"], st_c["dag_handoff_id"]
        with self.bridge._connect(write=True) as db:
            db.execute("DELETE FROM generation_links WHERE project_id=? AND run_id=?", (self.pid, st_c["run_id"]))
        self.assert_gr_error(lambda: self.bridge.status(self.pid, st_c["run_id"], task_id),
                             "GENERATION_LINK_NOT_FOUND", 404)

        # Passing a wrong exchange_handoff_id during status-triggered recovery never binds the wrong ID.
        # Use run_w1's handoff (different task tag) to verify strict binding.
        ehid_other = out1["exchange_handoff_id"] if out1.get("exchange_handoff_id") else \
            self.bridge.export_prompt(self.pid, run_w1, task_id, confirmed=True)["exchange_handoff_id"]
        with self.bridge._connect(write=True) as db:
            db.execute("DELETE FROM generation_links WHERE project_id=? AND run_id=?", (self.pid, st_c["run_id"]))
        with self.assertRaises(GenerationReturnError):
            self.bridge.status(self.pid, st_c["run_id"], task_id, exchange_handoff_id=ehid_other)
        link_after_bad = self.bridge._link_row(self.pid, st_c["run_id"], task_id, required=False)
        if link_after_bad is not None:
            self.assertIsNone(link_after_bad["exchange_handoff_id"],
                              "failed exchange_handoff binding must never leave wrong ID attached")

        st_ok = self.bridge.status(self.pid, st_c["run_id"], task_id, exchange_handoff_id=ehid_c)
        self.assertEqual(st_ok["exchange_handoff_id"], ehid_c)
        self.assertEqual(st_ok["dag_handoff_id"], dhid_c)
        self.assertEqual(st_ok["run_state"], "WAITING_EXTERNAL")
        self.assertEqual(self.bridge._link_row(self.pid, st_c["run_id"], task_id)["exchange_handoff_id"], ehid_c)

        # Explicit recover_binding with exchange_handoff_id also performs verified binding.
        with self.bridge._connect(write=True) as db:
            db.execute("DELETE FROM generation_links WHERE project_id=? AND run_id=?", (self.pid, st_c["run_id"]))
        rec_direct = self.bridge.recover_binding(self.pid, st_c["run_id"], task_id, exchange_handoff_id=ehid_c)
        self.assertEqual(rec_direct["exchange_handoff_id"], ehid_c)
        self.assertEqual(rec_direct["run_state"], "WAITING_EXTERNAL")

    def test_11_internal_count_over_80_rejected_not_silently_clamped(self):
        for bad in (81, 120):
            exc = self.assert_gr_error(
                lambda b=bad: self.bridge.start_internal(
                    {"project_id": self.pid, "kind": "translation", "brief": "超限不得静默截断",
                     "direction": "zh-my", "count": b},
                    project_id=self.pid, run_key=f"int-over-{bad}", approved=True, provider=None),
                "COUNT_EXCEEDS_STUDIO_LIMIT", 400)
            self.assertEqual(exc.details, {"count": bad, "max_count": 80})
            self.assert_gr_error(lambda rk=f"int-over-{bad}": self.bridge.status_internal(self.pid, rk),
                                 "NOT_FOUND", 404)

        # Bypass attempt: small top-level count but scenarios sum > 80 -> also rejected explicitly.
        self.assert_gr_error(
            lambda: self.bridge.start_internal(
                {"project_id": self.pid, "kind": "translation", "brief": "scenarios 合计超限",
                 "direction": "zh-my", "count": 50,
                 "scenarios": [{"id": "s1", "description": "场景", "count": 95}]},
                project_id=self.pid, run_key="int-sc-over", approved=True, provider=None),
            "COUNT_EXCEEDS_STUDIO_LIMIT", 400)

        # Boundary count=80 accepted (no clamp, persisted template keeps exact 80 scenarios count -> HOLD without local teacher).
        ok80 = self.bridge.start_internal(
            {"project_id": self.pid, "kind": "translation", "brief": "边界 80 保持原值",
             "direction": "zh-my", "count": 80},
            project_id=self.pid, run_key="int-exact-80", approved=True, provider=None)
        self.assertEqual(ok80["state"], "HOLD")
        with self.svc._studio_ledger_db() as db:
            row = db.execute("SELECT template_json FROM studio_templates WHERE project_id=? ORDER BY created_at DESC LIMIT 1",
                             (self.pid,)).fetchone()
        tpl_body = json.loads(row["template_json"])
        self.assertEqual(sum(int(s["count"]) for s in tpl_body["scenarios"]), 80)


if __name__ == "__main__":
    unittest.main()
