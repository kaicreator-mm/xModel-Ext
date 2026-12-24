import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService, hymt as h
from xmodel_ext.workflow.gpu_slot import pressure


class Tokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        self.prompt = messages[0]["content"]
        return [1, 4] if add_generation_prompt else [1, 4, 5, 6, 2]

    def decode(self, ids, **kwargs):
        return "x" if ids else ""


class HyMTTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.service = ApplicationService(self.root/"workspace", approved_roots=[self.root])
        self.pid = self.service.create_project("test", "mt")["id"]
        model = self.root/"model"
        model.mkdir()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
            (model/name).write_text("{}")
        self.cfg = dict(model=str(model), project=self.pid, profile="1.8b", pilot=str(self.root))
        self.rows = {}
        for role in h.ROLES:
            self.rows[role] = [
                dict(role=role, id=role+str(j), group=role, origin="fixture", direction=d,
                     source=role+str(j), target=role+str(1-j))
                for j,d in enumerate(sorted(h.DIRECTIONS))]
            (self.root/(role.lower()+".candidate.jsonl")).write_text(
                "".join(json.dumps(r)+"\n" for r in self.rows[role]))
        (self.root/"manifest.json").write_text(json.dumps({"row_counts":dict.fromkeys(h.ROLES,2)}))
        (self.root/"independent_eval.candidate.jsonl").write_bytes(b"\xff")
        self.file = self.root/"recipe.json"
        self.file.write_text(json.dumps(self.cfg))

    def plan(self):
        return h.execute(self.service, self.cfg)

    def test_templates(self):
        tok = Tokenizer()
        for row in self.rows["FIT"]:
            self.assertEqual(h.encode(tok, row, 5, True), ([1,4,5,6,2],[-100,-100,5,6,2]))
            self.assertIn("Chinese" if row["direction"]=="my-zh" else "缅甸语", tok.prompt)
            self.assertEqual(h.encode(tok, {"direction":row["direction"],"source":"a"}, 2, False), [1,4])
            with self.assertRaises(ValueError):
                h.encode(tok, row, 4, True)
        tok.eos_token_id = 9
        with self.assertRaises(ValueError):
            h.encode(tok, row, 5, True)

    def test_profiles_and_balance(self):
        p = self.plan()
        self.assertEqual(p["scope"], "PILOT_ONLY")
        self.assertEqual(p["route"], "fp16-lora")
        self.cfg["profile"] = "7b"
        other = self.plan()
        self.assertIn("nf4", other["route"])
        self.assertNotEqual(p["plan_id"], other["plan_id"])
        self.assertEqual(p["data"], other["data"])
        for batch in h.batches(self.rows["FIT"], p["parameters"]):
            self.assertEqual(sorted(batch), [0,0,1,1])

    def test_invalid(self):
        for changes in (dict(profile="30b"),dict(accumulation=3),dict(lr=float("nan")),
                        dict(rank=True),dict(steps=11),dict(INDEPENDENT_EVAL=[])):
            with self.assertRaises(ValueError):
                h.options({**self.cfg,**changes})
        for free in (None, 0, 1, True):
            with self.assertRaises(ValueError):
                pressure({"free_memory_bytes":free}, 2)
        pressure({"free_memory_bytes":2}, 2)

    def test_overlap(self):
        self.rows["FIT"][0]["target"] = " retention0 "
        with self.assertRaisesRegex(ValueError, "leakage"):
            h.audit(self.rows)

    def test_change_before_launch(self):
        key = self.plan()["plan_id"]
        (self.root/"model/model.safetensors").write_bytes(b"changed")
        with patch.object(h,"run") as runner, self.assertRaisesRegex(ValueError,"plan changed"):
            h.execute(self.service, self.cfg, key)
        runner.assert_not_called()

    def test_fail_and_duplicate(self):
        key = self.plan()["plan_id"]
        with patch.object(h, "run", side_effect=ValueError("gpu busy")):
            with self.assertRaises(ValueError):
                h.execute(self.service, self.cfg, key)
        out = h.directory(self.service,self.pid)/key
        self.assertEqual(h.recipe(out/"status.json")["state"],"FAILED")
        self.assertFalse((out/"ledger.json").exists())
        with self.assertRaises(FileExistsError):
            h.execute(self.service, self.cfg, key)

    def test_api_approval(self):
        plan = self.plan()
        with patch.dict(os.environ, XMODEL_EXT_HYMT_RECIPE=str(self.file)):
            app = create_app(self.service)
        url = "/api/v1/projects/"+self.pid+"/hymt"
        with TestClient(app,base_url="http://localhost") as client, patch("subprocess.Popen") as spawn:
            spawn.return_value.wait.return_value = 0
            self.assertEqual(client.get(url).json()["plan"],plan)
            self.assertEqual(client.get(url.replace(self.pid,"other")).status_code,404)
            body = dict(plan_id=plan["plan_id"],approve_gpu=True)
            for bad in (dict(approve_gpu=False),dict(plan_id="other"),dict(path="other")):
                self.assertEqual(client.post(url,json={**body,**bad}).status_code,400)
            spawn.assert_not_called()
            self.assertEqual(client.post(url,json=body).status_code,202)
            self.assertEqual(client.post(url,json=body).status_code,409)
            spawn.assert_called_once()

    def test_admission_required(self):
        cfg = dict(project=self.pid, FIT=[dict(vid="unknown",credential={},mapping=[])])
        reg = Mock()
        reg.load_typed_for_training.side_effect = ValueError("unapproved")
        with patch.object(self.service,"_dataset_registry",return_value=reg), \
             patch("xmodel_ext.data.typed_registry.load_startup_training_admission_from_env") as start:
            with self.assertRaisesRegex(ValueError, "unapproved"):
                h.rows_for(self.service,cfg)
            start.assert_called_once_with(reg)
            reg.load_typed.assert_not_called()

    def test_negative_retention(self):
        def scores(ret):
            return {k:{d:dict(n=1,corpus=ret if k=="RETENTION" else 44,sentence=43,empty=0,
                              truncated=0) for d in h.DIRECTIONS} for k in h.ROLES[1:]}
        report = h.compare(scores(50),scores(40))
        self.assertEqual(report["delta"]["RETENTION"]["my-zh"]["corpus"],-10)
        self.assertEqual(report["adoption"],"NOT_DETERMINED")

    def test_verify_changed_export(self):
        from xmodel_ext.adapters.training import _files
        plan = self.plan()
        key = plan["plan_id"]
        folder = h.directory(self.service,self.pid)/key
        adapter = folder/"adapter"
        adapter.mkdir(parents=True)
        file = adapter/"adapter_model.safetensors"
        file.write_bytes(b"example")
        metrics = {k:{d:dict(n=2,corpus=40,sentence=42,empty=0,truncated=0)
                      for d in h.DIRECTIONS} for k in h.ROLES[1:]}
        training = dict(adapter_digest=h.digest(_files(adapter)),steps=2)
        result = dict(plan_id=key,training=training,**h.compare(metrics,metrics))
        for name, record in dict(plan=plan,training=training,M0=metrics,ledger=result,
                status=dict(state="COMPLETE",plan_id=key,result=result)).items():
            h.write(folder/(name+".json"),record)
        self.assertEqual(h.verify(folder,plan)["state"],"COMPLETE")
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"adapter changed"):
            h.verify(folder,plan)

    def test_wrong_pilot_role(self):
        path = self.root/"fit.candidate.jsonl"
        path.write_text(path.read_text().replace('"role": "FIT"', '"role": "DEV_SELECTION"'))
        with self.assertRaisesRegex(ValueError,"role/count"):
            self.plan()

    def test_live_memory(self):
        from xmodel_ext.workflow import df13_cuda
        live = dict(source="LIVE_OBSERVED",gpu_live_observed=True,run_confirmation_allowed=True)
        with patch.object(df13_cuda,"observe_preflight_environment",return_value=(live,{})), \
             patch.object(df13_cuda,"peek_cuda",return_value=dict(free_memory_bytes=1)):
            with self.assertRaisesRegex(ValueError,"GPU_BUSY"):
                df13_cuda.require_live_gpu_admission("float16")
