"""R6 delta P1-02 / D04 J05+J06+J07 (API level): the REAL CPU closed loop inside xModel-Ext.

A tiny llama-architecture model (random init, real tokenizer, built locally) is imported
through the service, multilingual FIT views (history + mobile domain) and admission
credentials are registered, an R41 plan is pinned and dispatched in ``native_hf`` mode
with NO handler bindings: every node resolves its real default handler. The worker
subprocess then performs real work: batch-equivalence generation + chrF++ scoring,
training-entry FIT admission, real optimizer steps for the smoke (with checkpoint +
resume) and three arms, per-arm evaluation, rule-based selection with attribution,
confirmation, and the merge/registration step. Nothing is mocked; the numbers are what
the tiny random model actually produces (MODEL_QUALITY is not a claim of competence).

Scope labels: CPU_FIXTURE engineering evidence (``allow_cpu_fixture``), engineering
evaluation rows from a server-owned file (DEV_SELECTION is a protected role and is never
read by handlers), zero GPU leases.
"""
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.adapters.training import _files
from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.builtin import builtin_r41_fixture, builtin_r41_template
from xmodel_ext.data.processing.multilingual import ViewRef
from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
from xmodel_ext.workflow.coverage import coverage_matrix
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor

TMP_PARENT = (Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
              if os.name == "nt" and Path(r"D:\xDev\_tmp").exists()
              else Path(os.environ.get("TMPDIR") or "/tmp"))
AUTHORITY = "external-fit-review-board"
ZH = ["请核对货物的交付地址", "天气很好今天", "我喜欢学习语言"]
MY = ["ကုန်ပစ္စည်း၏ လိပ်စာကို အတည်ပြပါ", "ရာသီဥတု ကောင်းပါသည်", "ဘာသာစကား လေ့လာရတာ ကြိုက်ပါသည်"]
BOOT_SOURCE = (
    "import json, os\n"
    "def configure(service):\n"
    "    creds = json.load(open(os.environ['R6_LOOP_CREDENTIALS'], encoding='utf-8'))\n"
    "    service.native_handler_callables = {n: {'fit_credentials': creds} for n in "
    "('data.admit_fit', 'model.reload_smoke', 'training.j_continue')}\n")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MLT = _load("_loop_mlt", "tests/data/test_r6_multilingual_admission.py")
FX = _load("_loop_fx", "tests/workflow/test_r6_plan_compiler.py")


def build_tiny_llama(d):
    """Complete 1-layer Llama with a character-level WordLevel tokenizer and chat template."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    d.mkdir(parents=True, exist_ok=True)
    template = ("{% for m in messages %}{{ m['role'] + ':' + m['content'] + '</s>' }}{% endfor %}"
                "{% if add_generation_prompt %}assistant:{% endif %}")
    instruction = ("将以下文本翻译为`缅甸语`，注意**只需要输出翻译后的结果，不要额外解释**："
                   "Translate the following text into `Chinese`. Note that you should **only output the "
                   "translated result without any additional explanation**:\n\nuser:assistant:`")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for ch in sorted(set("".join(ZH + MY)) | set(instruction)):
        if ch not in vocab and not ch.isspace():
            vocab[ch] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tok.chat_template = template
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=len(vocab) + 4, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2)
    LlamaForCausalLM(cfg).save_pretrained(str(d), safe_serialization=True)
    tok.save_pretrained(str(d))
    (d / "LICENSE").write_text("Apache License 2.0 (engineering tiny model, random init)\n", encoding="utf-8")
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n# engineering tiny llama (random init)\n",
                                 encoding="utf-8")


def units(prefix, texts_zh, texts_my, domain, split="train"):
    out = []
    for i, (zh, my) in enumerate(zip(texts_zh, texts_my), start=1):
        u = MLT.make_unit(f"{prefix}{i}", f"{prefix}f{i}", {"zh": zh, "my": my}, split=split)
        u["domain"] = domain
        out.append(u)
    return out


class R6RealCpuClosedLoopApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TMP_PARENT.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="r6-real-loop-", dir=str(TMP_PARENT)))
        cls.key_hex = os.urandom(32).hex()
        cls.verifier = TrainingAdmissionVerifier(bytes.fromhex(cls.key_hex), authorities=[AUTHORITY])
        cls.svc = ApplicationService(str(cls.root / "app"), approved_roots=[str(cls.root)])
        # The real loop spans minutes of wall-clock and the fixture capability snapshot is issued
        # with ttl=3600; the service-level TTL must agree with it (the 60 s default would make the
        # live run-submission recheck refuse honestly — that refusal is covered by the compiler tests).
        cls.svc.environments.ttl_seconds = 3600.0
        cls.client = TestClient(create_app(cls.svc, allowed_hosts=("testserver",)))
        build_tiny_llama(cls.root / "tiny-llama")
        r = cls.client.post("/api/v1/projects", json={"name": "real loop", "domain": "translation"})
        assert r.status_code in (200, 201), r.text
        cls.pid = r.json()["id"]
        cls.base = f"/api/v1/projects/{cls.pid}"
        cls._seed()

    @classmethod
    def _seed(cls):
        base, client, svc = cls.base, cls.client, cls.svc
        reg = svc._dataset_registry(cls.pid)
        configure_training_admission(reg, verifier=cls.verifier)
        pv = client.post(base + "/imports/preview", json={"kind": "model", "source": str(cls.root / "tiny-llama")})
        assert pv.status_code == 200, pv.text
        mr = client.post(base + "/imports/commit", json={"kind": "model", "preview_digest": pv.json()["preview_digest"],
                                                          "request_key": "loop-model"})
        assert mr.status_code == 200, mr.text
        cls.model_rev = mr.json()
        cls.mdetail = svc.model_revision(cls.pid, mr.json()["id"], mr.json().get("revision", 1))
        svc.save_objective(cls.pid, {"languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
                                     "quality_priorities": ["domain_quality"], "comparator": None}, objective_id="obj-main")
        obj = svc.objective(cls.pid, "obj-main")
        draft = client.post(base + "/studio/eval/source-draft",
                            json={"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"}).json()
        sp = client.post(base + "/studio/eval/protocols", json={"eval_method": draft, "selection_policy": draft,
                                                                 "title": "loop-eval"})
        assert sp.status_code == 200, sp.text
        prow = svc._evaluation_store().find_protocol_versions(cls.pid, limit=5)

        def dataset(tag, us):
            path = cls.root / f"{tag}.jsonl"
            path.write_bytes(MLT.raw_jsonl(us))
            p = client.post(base + "/imports/preview", json={"kind": "dataset", "source": str(path), "role": "FIT",
                                                             "license": "CC-BY-4.0"})
            assert p.status_code == 200, p.text
            r = client.post(base + "/imports/commit", json={"kind": "dataset", "preview_digest": p.json()["preview_digest"],
                                                            "request_key": "loop-" + tag})
            assert r.status_code == 200, r.text
            return r.json()

        def views(rev, domain=None):
            kw = {"domain": domain} if domain else {}
            res = reg.project_multilingual_view(cls.pid, rev, ["zh-my", "my-zh"], "FIT", **kw).to_dict()
            assert res["view_refs"], res.get("admissions")
            return res["view_refs"]

        hist = views(dataset("fit-history", units("s", ZH, MY, "business")))
        mob = views(dataset("fit-mobile", units("m", [s + "。" for s in ZH], MY, "mobile")), domain="mobile")
        cls.creds = {}
        for vr in list(hist.values()) + list(mob.values()):
            cred = cls.verifier.issue(**reg.get_view_admission_subject(cls.pid, vr), authority=AUTHORITY,
                                      credential_id="cred-" + vr["digest"][:12])
            adm = client.post(base + "/datasets/multilingual/admission", json={"view_ref": vr, "credential": cred})
            assert adm.status_code == 200 and adm.json()["admitted"] is True, adm.text
            cls.creds[vr["digest"]] = cred
        dev_rows = []
        for i in range(1, 5):
            dev_rows.append({"id": f"dev-zm-{i}", "direction": "zh-my", "source": "今天天气非常好我们一起去公园散步",
                             "target": "ယနေ့ရာသီဥတု အလွန်ကောင်းပါသည်"})
            dev_rows.append({"id": f"dev-mz-{i}", "direction": "my-zh", "source": "သူသည် စာကြည့်တိုက်တွင် စာဖတ်နေသည်",
                             "target": "他正在图书馆看书"})
        cls.eval_path = cls.root / "eval-rows.jsonl"
        cls.eval_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows), encoding="utf-8")
        common = {"eval_rows_file": str(cls.eval_path), "max_new_tokens": 8}
        svc.native_handler_options = {
            "model.batch_equivalence": {**common, "batch_size": 2, "equivalence_samples": 4},
            "evaluation.score_candidates": {**common, "batch_size": 1},
            "training.j_continue": {"allow_cpu_fixture": True, **common},
            "model.reload_smoke": {"allow_cpu_fixture": True, "smoke_steps": 2, **common},
            "model.merge_quantize": {**common},
        }
        boot = cls.root / "bootstrap"
        boot.mkdir(exist_ok=True)
        cls.cred_file = cls.root / "worker-credentials.json"
        cls.cred_file.write_text(json.dumps(cls.creds), encoding="utf-8")
        (boot / "r6_loop_bootstrap.py").write_text(BOOT_SOURCE, encoding="utf-8")
        env_row = svc.environment_register(cls.pid, {"project_id": cls.pid, "id": "env-loop", "name": "env-loop",
                                                     "transport": "local", "python_executable": sys.executable})
        env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
        snap = FX.make_gpu_snapshot(pid=cls.pid, env_id=env_ref["id"], sampled_at=time.time(), ttl=3600)
        sd = snap.to_dict()
        sd["ref"], sd["environment_id"] = dict(env_ref), env_ref["id"]
        svc.environments.registry.save_snapshot(snap.__class__.from_dict(sd))
        rt = builtin_r41_template(project_id=cls.pid)
        tr = client.post(base + "/templates", json={"template": rt.to_dict(), "expected_revision": 0})
        assert tr.status_code in (200, 201), tr.text
        dev = ViewRef.create(
            project_id=cls.pid, id="view-dev-loop", revision=1, dataset_id=hist["zh-my"]["dataset_id"],
            dataset_revision=hist["zh-my"]["dataset_revision"], dataset_digest=hist["zh-my"]["dataset_digest"],
            direction="zh-my", domain="translation", role="DEV_SELECTION", sampling={"limit": 100}, partition="dev",
            partition_digest=digest({"part": "dev-loop"}), mapping_digest=digest({"mapping": "dev-loop"})).to_dict()
        cls.bindings = {"objective": obj, "template": rt.to_dict(), "model": cls.mdetail,
                        "start_ref": {"label": "J@3200", "step": 3200,
                                      "content_digest": cls.mdetail["card"]["identity"]["manifest_digest"],
                                      "adapter": builtin_r41_fixture()["settings"]["adapter"]},
                        "views": {"zh-my": hist["zh-my"], "my-zh": hist["my-zh"],
                                  "zh-my-mobile": mob["zh-my"], "my-zh-mobile": mob["my-zh"], "dev": dev},
                        "environment": env_ref,
                        "acceptance": {"protocol_digest": prow[0]["protocol_digest"], "role": prow[0]["role"]},
                        "task_type": "fine_tuning"}
        cls.overrides = {"seed": 0, "backend": "transformers_trl", "rank": 4, "alpha": 8, "learning_rate": 1e-2,
                         "max_steps": 4, "warmup_steps": 1, "lr_scheduler_type": "cosine", "max_grad_norm": 1.0,
                         "dropout": 0, "dtype": "float16", "adapter": builtin_r41_fixture()["settings"]["adapter"]}
        cls.cred_map = dict(cls.creds)
        cls.facts = {"capacity": {"min_mobile_rows_per_direction": 1600},
                     "quality": {"c25_no_significant_regression": True}, "arm": {"d_branch_enabled": False}}

    @classmethod
    def tearDownClass(cls):
        try:
            cls.svc.stop_run_supervisor(timeout=15.0)
        except Exception:
            pass
        try:
            cls.svc.close()
        except Exception:
            pass

    # -- helpers ---------------------------------------------------------------
    def _worker_env(self):
        """Server-owned worker configuration, scoped to the spawn that needs it (never leaks)."""
        return {"XMODEL_EXT_NATIVE_WORKER_CONFIG": "r6_loop_bootstrap:configure",
                "R6_LOOP_CREDENTIALS": str(self.cred_file),
                "XMODEL_EXT_TRAINING_ADMISSION_KEY_HEX": self.key_hex,
                "XMODEL_EXT_TRAINING_ADMISSION_AUTHORITIES": AUTHORITY,
                "PYTHONPATH": str(self.root / "bootstrap") + os.pathsep + str(ROOT / "src")}

    def _pin_confirm_hold(self, tag):
        """Pin + confirm once per class; every test takes its own HOLD intent from that plan."""
        cls = self.__class__
        if not hasattr(cls, "pinned"):
            r = cls.client.post(cls.base + "/plans/preview", json={"bindings": cls.bindings, "overrides": cls.overrides,
                                                                   "credential": cls.cred_map})
            self.assertEqual(r.status_code, 200, r.text)
            pv = r.json()
            self.assertEqual(pv["preflight"]["state"], "READY", pv["preflight"].get("blockers"))
            pdg, pfdg, plan_id = pv["plan_digest"], pv["preflight_digest"], pv["plan"]["plan_id"]
            s = cls.client.post(cls.base + "/plans", json={"bindings": cls.bindings, "overrides": cls.overrides,
                                                           "preview_digest": pdg, "credential": cls.cred_map})
            self.assertEqual(s.status_code, 200, s.text)
            self.assertIn("execution_coverage", s.json())
            c = cls.client.post(f"{cls.base}/plans/{plan_id}/confirm", json={
                "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-loop",
                "credential": cls.cred_map})
            self.assertEqual(c.status_code, 200, c.text)
            cls.pinned = {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg,
                          "confirmation_id": c.json()["confirmation_id"], "preview": pv}
        pin = cls.pinned
        h = self.client.post(f"{self.base}/plans/{pin['plan_id']}/runs", json={
            "plan_digest": pin["plan_digest"], "preflight_digest": pin["preflight_digest"], "confirmed": True,
            "request_key": f"hold-{tag}", "confirmation_id": pin["confirmation_id"], "credential": self.cred_map})
        self.assertEqual(h.status_code, 202, h.text)
        self.assertEqual(h.json()["state"], "HOLD")
        return {"plan_id": pin["plan_id"], "run_id": h.json()["run_id"]}

    def _dispatch(self, info, tag, **extra):
        body = {"confirmed": True, "background": False, "execution_mode": "native_hf", "facts": self.facts,
                "credential": self.cred_map, **extra}
        return self.client.post(f"{self.base}/plans/{info['plan_id']}/runs/{info['run_id']}/dispatch", json=body)

    def _run(self, run_id, *, supervisor=None):
        with mock.patch.dict(os.environ, self._worker_env()):
            sup = supervisor or RunSupervisor(self.svc, lease_ttl=60)
            row = self.svc.store.run(run_id)
            sup.supervise_run(run_id, expected_plan_id=row["plan_id"])
        r = self.client.get(f"{self.base}/runs/{run_id}")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def _outputs(self, run_id):
        out = {}
        for t in self.svc.store.dag_tasks(run_id):
            raw = t.get("output_json") or t.get("output")
            if isinstance(raw, str) and raw:
                raw = json.loads(raw)
            out[t["task_id"]] = {"status": t["status"], "outputs": (raw or {}).get("outputs") if isinstance(raw, dict) else None,
                                 "raw": raw}
        return out

    def _assert_no_gpu(self):
        with self.svc.store._db() as db:
            gpu = db.execute("SELECT COUNT(*) FROM device_leases WHERE resource_kind='gpu'").fetchone()[0]
            jobs = db.execute("SELECT COUNT(*) FROM job_queue WHERE kind='gpu'").fetchone()[0]
        self.assertEqual((gpu, jobs), (0, 0))

    # -- tests -----------------------------------------------------------------
    def test_01_full_real_cpu_loop_from_import_to_registration_and_experience(self):
        info = self._pin_confirm_hold("loop-1")
        cov = self.__class__.pinned["preview"]["execution_coverage"]
        self.assertEqual(cov["status"], "READY")
        self.assertEqual(cov["placeholder_nodes"], [], "no engineering placeholder is involved")
        self.assertEqual({n["handler"] for n in cov["nodes"] if n["node_id"] in ("A1", "B1", "C_select", "E2")},
                         {"model.batch_equivalence", "data.admit_fit", "selection.winner", "model.merge_quantize"})
        d = self._dispatch(info, "loop-1")
        self.assertEqual(d.status_code, 202, d.text)
        self.assertIs(d.json()["training_authorized"], False)
        rid = info["run_id"]
        t0 = time.monotonic()
        view = self._run(rid)
        elapsed = time.monotonic() - t0
        self.assertEqual(view["state"], "COMPLETE", view.get("detail"))
        self.assertEqual(view["outcome"], "SUCCEEDED")
        self.assertIs(view["training_authorized"], False)
        self.assertIs(view["gpu_allocated"], False)
        status = {t["task_id"]: t["status"] for t in view["tasks"]}
        self.assertEqual(status, {"A1": "SUCCEEDED", "A2": "SUCCEEDED", "B1": "SUCCEEDED", "C_smoke": "SUCCEEDED",
                                  "C0": "SUCCEEDED", "C25": "SUCCEEDED", "C50": "SUCCEEDED", "C_select": "SUCCEEDED",
                                  "D1": "SKIPPED", "D2": "SKIPPED", "E1": "SUCCEEDED", "E2": "SUCCEEDED"})
        out = self._outputs(rid)
        for tid in ("D1", "D2"):
            self.assertTrue(out[tid]["raw"].get("policy_skip"), tid)
            self.assertIn("D_branch_triggered", out[tid]["raw"].get("reason", ""))
        # A1: real batch-1 vs batch-2 generation compared; the J baseline report is chrF++ over 8 rows.
        a1 = out["A1"]["outputs"]
        self.assertEqual(a1["equivalence"]["samples"], 4)
        self.assertIn(a1["equivalence"]["batch_size"], (2,))
        self.assertEqual(set(a1["execution"]["equivalence_runs"]), {"1", "2"})
        self.assertEqual(a1["execution"]["equivalence_runs"]["2"]["batch_size_histogram"]["2"], 4)
        self.assertEqual(a1["report"]["rows"] and len(a1["report"]["rows"]), 8)
        for d_, v in a1["report"]["directions"].items():
            self.assertEqual(v["n"], 4)
            self.assertIsInstance(v["raw_chrfpp"], float)
        self.assertEqual(a1["rows_source"], "SERVER_OWNED_ENGINEERING_ROWS_FILE")
        self.assertEqual(a1["report_digest"], digest(a1["report"]))
        a2 = out["A2"]["outputs"]
        self.assertEqual(len(a2["report"]["rows"]), 8)
        self.assertEqual(a2["protocol_digest"], a1["report"]["protocol_digest"])
        # B1: training-entry admission re-verified for all four FIT views with real checks.
        b1 = out["B1"]["outputs"]["receipt"]
        self.assertIs(b1["admitted"], True)
        self.assertEqual(len(b1["views"]), 4)
        for v in b1["views"]:
            self.assertIs(v["admitted"], True)
            for check in ("hmac_verified", "parquet_verified", "mapping_verified", "ledger_clean", "master_verified"):
                self.assertIs(v["checks"][check], True, check)
        self.assertEqual(b1["row_count"], 12)
        # C_smoke: real optimizer steps, published checkpoint, exact resume under the same plan digest.
        smoke = out["C_smoke"]["outputs"]["receipt"]
        self.assertIs(smoke["reload_verified"], True)
        self.assertIs(smoke["checkpoint_published"], True)
        self.assertEqual(smoke["resume"]["start_mode"], "resume")
        self.assertEqual(smoke["resume"]["initial_step"], 1)
        self.assertEqual(smoke["resume"]["completed_step"], smoke["steps"])
        self.assertIs(smoke["resume"]["verified"], True)
        self.assertEqual(smoke["evidence_scope"], "CPU_FIXTURE")
        self.assertIs(out["C_smoke"]["outputs"]["model"]["in_selection"], False)
        # Arms: real optimizer steps (actual_updates == max_steps), distinct adapters, per-arm reports.
        arms = {}
        for tid, fraction in (("C0", 0.0), ("C25", 0.25), ("C50", 0.5)):
            o = out[tid]["outputs"]
            rec = o["receipt"]
            self.assertEqual(rec["actual_updates"], self.overrides["max_steps"], tid)
            self.assertGreater(rec["actual_tokens"], 0)
            self.assertEqual(rec["completed_step"], self.overrides["max_steps"])
            self.assertEqual((rec["evidence_scope"], rec["execution_device"], rec["dtype"]), ("CPU_FIXTURE", "cpu", "float32"))
            self.assertEqual(o["arm"]["requested"]["mobile_fraction"], fraction)
            self.assertEqual(o["model"]["artifact_digest"], rec["artifact_digest"])
            self.assertEqual(digest(_files(Path(o["model"]["adapter_path"]))), o["model"]["artifact_digest"])
            self.assertEqual(len(o["report"]["rows"]), 8)
            self.assertEqual(o["fit_source"]["source"], "LIVE_ADMITTED_FIT")
            self.assertEqual(len(o["fit_source"]["admissions"]), 4)
            arms[tid] = o
        self.assertEqual(len({arms[t]["model"]["artifact_digest"] for t in arms}), 3, "each arm trains its own adapter")
        self.assertFalse(arms["C0"]["arm"]["actual_mobile_share"])
        self.assertGreater(arms["C25"]["arm"]["actual_mobile_share"], 0)
        self.assertGreaterEqual(arms["C50"]["arm"]["actual_mobile_share"], arms["C25"]["arm"]["actual_mobile_share"])
        # Selection: rule applied with C0 comparison-only and full attribution; C0 can never win.
        sel = out["C_select"]["outputs"]
        dec = sel["decision"]
        self.assertIn(dec["winner"], ("C25", "C50", "J@3200"))
        self.assertNotEqual(dec["winner"], "C0")
        self.assertEqual(dec["comparison_only"], ["C0"])
        self.assertEqual(sorted(dec["candidates_considered"]), ["C25", "C50"])
        att = dec["attribution"]
        for key in ("data_gain", "net_gain", "dose_gain"):
            self.assertIn(att[key]["status"], ("COMPUTED", "REFUSED", "NOT_COMPUTABLE"), key)
        self.assertEqual(att["data_gain"]["causal_strength"], "SINGLE_VARIABLE",
                         "C0 vs C25 differ only in data composition: %s" % att["data_gain"].get("condition_differences"))
        self.assertIn("C25−C0", att["conclusion"])
        self.assertEqual(dec["training_authorized"], False)
        self.assertEqual(dec["adoption"], "HUMAN_DECISION_ONLY")
        negative = dec["negative_result"]
        self.assertIs(sel["negative_result"], negative)
        self.assertEqual(sel["evaluation"]["quality_outcome"], "NEGATIVE" if negative else sel["evaluation"]["quality_outcome"])
        for handle in sel["artifacts"].values():
            self.assertTrue((Path(self.svc.root) / "runs" / rid / handle["path"]).is_file())
        # E1 confirms the winner (D2 not eligible); E2 registers/merges only a real winning adapter.
        e1 = out["E1"]["outputs"]["decision"]
        self.assertEqual(e1["winner"], dec["winner"])
        self.assertEqual(e1["reason"], "NO_CANDIDATES")
        e2 = out["E2"]["outputs"]
        if dec["winner"] == "J@3200":
            self.assertEqual(e2["artifact"]["artifact_kind"], "BASE_WEIGHTS")
            self.assertEqual(e2["receipt"]["merge"], {"status": "SKIPPED", "reason": "RETAIN_BASELINE"})
            self.assertIs(e2["negative_result"], negative, "registration inherits the decision's outcome")
        else:
            self.assertEqual(e2["receipt"]["merge"]["status"], "MERGED")
            self.assertIn(e2["receipt"]["quantization"]["status"], ("QUANTIZED", "UNSUPPORTED"))
            self.assertTrue(e2["artifact"]["model_ref"]["id"].startswith(f"r6-{dec['winner']}-{rid[:8]}-merged"),
                            e2["artifact"]["model_ref"])
        self._assert_no_gpu()
        # Experience: the decision's quality reaches the 09A ledger as a retrievable fact.
        self.svc.store.process_experience_outbox(run_id=rid)
        facts = {(f["task_id"], f["attempt"]): f for f in self.svc.store.experience_facts(self.pid, run_id=rid)}
        c_sel = facts[("C_select", 1)]
        self.assertEqual(c_sel["metrics"]["negative_result"], negative)
        self.assertEqual(c_sel["metrics"]["quality_status"], "NEGATIVE" if negative else c_sel["metrics"]["quality_status"])
        exps = self.svc.store.run_experiences(self.pid, run_id=rid)
        self.assertEqual(len(exps), 1)
        self.assertEqual(exps[0]["outcome"], "SUCCEEDED")
        self.assertEqual(exps[0]["metrics"]["has_negative_result"], negative)
        from xmodel_ext.workflow.experience_advisor import ExperienceAdvisorService
        found = ExperienceAdvisorService(app_service=self.svc).search(self.pid, limit=50)
        self.assertEqual(found["scope"], "R6_09B_EXPERIENCE_SEARCH")
        self.assertTrue(any(it.get("run_id") == rid and it.get("task_id") == "C_select" for it in found["items"]),
                        "the selection's negative fact is retrievable by the next template")
        self.assertTrue(any(r.get("run_id") == rid and r.get("has_negative_result") is negative
                            for r in found["run_experiences"]),
                        "the run's experience (incl. negative result) is retrievable by the next template")
        # Coverage matrix from the real run (evidence: handler-coverage.json).
        with self.svc.store._db() as db:
            graph = json.loads(db.execute("SELECT graph_json FROM dag_runs WHERE run_id=?", (rid,)).fetchone()[0])
        executed = {t: {"status": "SUCCEEDED", "evidence": f"run {rid} (CPU_FIXTURE, {round(elapsed, 1)}s)"}
                    for t, s in status.items() if s == "SUCCEEDED"}
        matrix = coverage_matrix(graph, executed=executed)
        self.assertEqual(sum(1 for r in matrix["matrix"] if r["verification_status"].startswith("EXECUTED_REAL")), 10)
        ev = os.environ.get("XMODEL_EVIDENCE_DIR")
        if ev:
            Path(ev).mkdir(parents=True, exist_ok=True)
            (Path(ev) / "handler-coverage.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=1), encoding="utf-8")
            summary = {"run_id": rid, "elapsed_s": round(elapsed, 1), "winner": dec["winner"], "reason": dec["reason"],
                       "arms": {t: {d_: v["raw_chrfpp"] for d_, v in arms[t]["report"]["directions"].items()} for t in arms},
                       "baseline": {d_: v["raw_chrfpp"] for d_, v in a1["report"]["directions"].items()},
                       "equivalence": a1["equivalence"]["equivalent"], "negative_result": negative}
            (Path(ev) / "real-cpu-closed-loop.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        self.__class__.loop_run = {"run_id": rid, "outputs": out, "decision": dec}

    def test_02_interrupt_and_resume_never_reexecute_committed_real_tasks(self):
        info = self._pin_confirm_hold("loop-2")
        d = self._dispatch(info, "loop-2")
        self.assertEqual(d.status_code, 202, d.text)
        rid = info["run_id"]
        self.svc.set_dag_test_faults(rid, {"kill_before_commit": "C0"})
        first = self._run(rid, supervisor=RunSupervisor(self.svc, lease_ttl=20, poll_interval=0.05))
        self.assertEqual(first["state"], "INTERRUPTED", first.get("detail"))
        before = {t["task_id"]: len(self.svc.store.dag_attempts(rid, task_id=t["task_id"]))
                  for t in self.svc.store.dag_tasks(rid)}
        self.assertEqual({t: before[t] for t in ("A1", "A2", "B1", "C_smoke")}, {"A1": 1, "A2": 1, "B1": 1, "C_smoke": 1})
        self.svc.set_dag_test_faults(rid, {})
        resumed = self.client.post(f"{self.base}/runs/{rid}/actions", json={"action": "resume", "background": False})
        self.assertEqual(resumed.status_code, 200, resumed.text)
        view = self._run(rid)
        self.assertEqual(view["state"], "COMPLETE", view.get("detail"))
        after = {t["task_id"]: [(a["attempt"], a["status"]) for a in self.svc.store.dag_attempts(rid, task_id=t["task_id"])]
                 for t in self.svc.store.dag_tasks(rid)}
        for t in ("A1", "A2", "B1", "C_smoke"):
            self.assertEqual(after[t], [(1, "SUCCEEDED")], f"{t} must not be re-executed after resume")
        self.assertEqual(after["C0"][0], (1, "INTERRUPTED"))
        self.assertEqual(after["C0"][-1], (2, "SUCCEEDED"))
        self.assertEqual({t["task_id"]: t["status"] for t in view["tasks"]}["E2"], "SUCCEEDED")
        self._assert_no_gpu()

    def test_03_missing_handler_is_refused_before_any_run_materializes(self):
        info = self._pin_confirm_hold("loop-3")
        rid = info["run_id"]
        # CPU engineering mode holds no real handler for the R41 capabilities.
        r = self.client.post(f"{self.base}/plans/{info['plan_id']}/runs/{rid}/dispatch",
                             json={"confirmed": True, "background": False, "facts": self.facts, "credential": self.cred_map})
        self.assertEqual(r.status_code, 409, r.text)
        body = r.json()
        self.assertEqual(body["code"], "EXECUTION_COVERAGE_INCOMPLETE")
        cov = body["execution_coverage"]
        self.assertEqual(cov["status"], "MISSING_IMPLEMENTATION")
        # With the supplied facts C50 runs too, so every node except the policy-skipped D branch is required.
        self.assertEqual({m["node_id"] for m in cov["missing"]},
                         {"A1", "A2", "B1", "C_smoke", "C0", "C25", "C50", "C_select", "E1", "E2"})
        self.assertTrue(all(m["resolution"] and m["resolution"][0] for m in cov["missing"]))
        # A binding whose contract does not match the node is refused as well (not "any intersection").
        r2 = self._dispatch(info, "loop-3b", handler_bindings={"C_select": "training.j_continue"})
        self.assertEqual(r2.status_code, 409, r2.text)
        self.assertEqual(r2.json()["code"], "EXECUTION_COVERAGE_INCOMPLETE")
        codes = {x["code"] for x in next(n for n in r2.json()["execution_coverage"]["nodes"] if n["node_id"] == "C_select")["reasons"]}
        self.assertTrue({"IO_CONTRACT_INPUT_MISSING", "IO_CONTRACT_OUTPUT_MISSING"} & codes)
        # An unknown binding target is a 400, never silently ignored.
        r3 = self._dispatch(info, "loop-3c", handler_bindings={"not-a-node": "native_hf.train"})
        self.assertEqual(r3.status_code, 400, r3.text)
        self.assertIn("HANDLER_BINDING_TARGET_UNKNOWN", r3.json()["reasons"])
        self.assertIsNone(self.svc.store.dag_run(rid, required=False), "refused dispatch creates no DAG run")
        self._assert_no_gpu()

    def test_04_merge_register_handler_on_a_real_trained_adapter(self):
        loop = getattr(self.__class__, "loop_run", None)
        if loop is None:
            self.skipTest("requires the real loop of test_01 in the same class run")
        from xmodel_ext.workflow.handlers import _merge_quantize
        rid, out = loop["run_id"], loop["outputs"]
        c25 = out["C25"]["outputs"]
        model = dict(c25["model"])   # the real adapter trained by the C25 arm of test_01
        run_dir = Path(self.svc.root) / "runs" / rid
        art_dir = run_dir / "handlers" / "E1-merge-test" / "attempt-1"
        art_dir.mkdir(parents=True, exist_ok=True)
        handles = {}
        for key, name, body in (("winner_report", "winner-report.json", c25["report"]),
                                ("winner_training", "winner-training.json", {"receipt": c25["receipt"], "arm": c25["arm"]})):
            raw = canonical(body)
            (art_dir / name).write_bytes(raw)
            handles[key] = {"path": (art_dir / name).relative_to(run_dir).as_posix(),
                            "sha256": digest(body), "bytes": len(raw)}
        upstream = {"status": "SUCCEEDED", "outputs": {
            "decision": {"winner": "C25", "retained_baseline": "J@3200"}, "winner_node": "C25", "winner_model": model,
            "artifacts": handles}}
        ctx = {"run_id": rid, "task_id": "E2-merge-test", "attempt": 1, "run_dir": str(run_dir),
               "inputs": {"selection": "E1.decision"}, "parameters": {}, "node": {"id": "E2-merge-test", "input_refs": {"selection": "E1.decision"}},
               "upstream": {"E1": upstream}, "check": None}
        res = _merge_quantize(self.svc, self.svc.native_handler_options.get("model.merge_quantize"),
                              store=self.svc.store)(ctx)
        receipt = res["receipt"]
        kinds = [s["kind"] for s in receipt["steps"]]
        self.assertEqual(kinds[:2], ["REGISTER_ADAPTER", "MERGE"], "real adapter registration then real weight merge")
        self.assertIn(receipt["quantization"]["status"], ("QUANTIZED", "UNSUPPORTED"))
        self.assertIn(receipt["merge"]["status"], ("MERGED",))
        reg = receipt["regression"]
        self.assertIsInstance(reg["delta"], float)
        self.assertEqual(reg["regressed"], reg["delta"] < -1e-6)
        merged_ref = receipt["merge"]["revision"]
        detail = self.svc.model_revision(self.pid, merged_ref["id"], merged_ref["revision"])
        self.assertEqual(detail["card"]["artifact_kind"], "MERGED")
        # The model detail names the real training source: the R6 DAG run that trained the adapter.
        producing = detail["training"]["producing"]
        self.assertTrue(producing and (producing[0].get("source") or {}).get("run_id") == rid,
                        f"merged model detail must show training source run {rid}: {producing}")
        self.assertEqual(producing[0]["source"]["winner"], "C25")
        self.assertIn(merged_ref["id"], {m["id"] for m in self.svc.model_revisions(self.pid)},
                      "the merged candidate is a registered model revision visible in the model list")
        self.assertIs(res["training_authorized"], False)


if __name__ == "__main__":
    unittest.main()
