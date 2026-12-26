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


class TemplateTokenizer:
    """Token-level chat template double with native special tokens around content."""

    def __init__(self, eos=120020, trailing=(120026,), generation=True, target_ids=None, mutate=None):
        self.eos_token_id = eos
        self.trailing = tuple(trailing)
        self.generation = generation
        self.target_ids = target_ids
        self.mutate = mutate
        self.vocab = {}
        self.prompt = None

    def text_ids(self, text):
        ids = []
        for ch in text:
            if ch not in self.vocab:
                self.vocab[ch] = 1000 + len(self.vocab)
            ids.append(self.vocab[ch])
        return ids

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        self.prompt = messages[0]["content"]
        ids = [120000, 120006] + self.text_ids(self.prompt) + [120007]
        if len(messages) == 1:
            return ids if add_generation_prompt and self.generation else ids + list(self.trailing)
        body = []
        for m in messages[1:]:
            body = self.text_ids(m["content"])
            if m["content"] and self.target_ids is not None:
                body = list(self.target_ids)
            ids += body + [self.eos_token_id]
        ids += list(self.trailing)
        if self.mutate is not None and messages[-1]["content"]:
            ids = self.mutate(ids, body)
        return list(ids)

    def decode(self, ids, **kwargs):
        # Post-EOS special tokens decode to non-empty strings, as on Hy-MT 1.8B.
        return "".join("<special>" if i >= 120000 else "t" for i in ids)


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

    def test_native_suffix_and_exact_masks(self):
        row = self.rows["FIT"][0]
        tok = TemplateTokenizer(eos=120020, trailing=(120026,), target_ids=[501,502,503])
        prompt = h.encode(tok, row, 512, False)
        n = len(prompt)
        self.assertIn("Chinese" if row["direction"]=="my-zh" else "缅甸语", tok.prompt)
        ids, labels = h.encode(tok, row, n+4, True)
        self.assertEqual(ids, prompt+[501,502,503,120020])
        self.assertEqual(labels, [-100]*n+[501,502,503,120020])
        self.assertEqual(labels[:n], [-100]*n)
        self.assertEqual(labels[n:], ids[n:])
        self.assertEqual(ids[-1], tok.eos_token_id)
        self.assertEqual(labels[-1], tok.eos_token_id)
        self.assertNotIn(120026, ids)
        self.assertNotIn(120026, labels)
        with self.assertRaises(ValueError):
            h.encode(tok, row, n+3, True)
        # Suffix is derived from the live template, never hardcoded.
        other = TemplateTokenizer(eos=55555, trailing=(66666,), target_ids=[501])
        o_prompt = h.encode(other, row, 512, False)
        self.assertEqual(h.encode(other, row, 512, True),
                         (o_prompt+[501,55555], [-100]*len(o_prompt)+[501,55555]))
        for r in self.rows["FIT"]:
            p_r = h.encode(tok, r, 512, False)
            got, mask = h.encode(tok, r, 512, True)
            self.assertEqual(got, p_r+[501,502,503,120020])
            self.assertEqual(mask, [-100]*len(p_r)+got[len(p_r):])

    def test_7b_suffix_behavior_preserved(self):
        row = self.rows["FIT"][1]
        # 7B template ignores add_generation_prompt and appends only EOS.
        tok = TemplateTokenizer(eos=2, trailing=(), generation=False, target_ids=[501,502])
        prompt = h.encode(tok, row, 512, False)
        n = len(prompt)
        ids, labels = h.encode(tok, row, n+3, True)
        self.assertEqual(ids, prompt+[501,502,2])
        self.assertEqual(labels, [-100]*n+[501,502,2])
        for mutate in (lambda ids, body: ids+[503], lambda ids, body: ids[:-1]+[9]):
            tok.mutate = mutate
            with self.assertRaises(ValueError):
                h.encode(tok, row, 512, True)

    def test_wrong_special_suffix_rejected(self):
        row = self.rows["FIT"][0]
        for mutate in (
                lambda ids, body: ids[:-1]+[120025],          # wrong trailing special token
                lambda ids, body: ids[:-2]+[120021,120026],   # wrong EOS special token
                lambda ids, body: ids[:-1],                   # missing post-EOS template token
                lambda ids, body: ids[:-2]+[120026,120020],   # swapped suffix order
                lambda ids, body: ids+[120027]):              # extra special after suffix
            tok = TemplateTokenizer(mutate=mutate)
            with self.assertRaises(ValueError):
                h.encode(tok, row, 512, True)

    def test_content_after_suffix_rejected(self):
        row = self.rows["FIT"][0]
        for mutate in (
                lambda ids, body: ids+[777],                  # extra text after legal suffix
                lambda ids, body: ids[:-1]+[777,ids[-1]],     # text between EOS and suffix
                lambda ids, body: ids+body):                  # repeated translation after suffix
            tok = TemplateTokenizer(mutate=mutate)
            with self.assertRaises(ValueError):
                h.encode(tok, row, 512, True)

    def test_early_eos_and_empty_target_rejected(self):
        row = self.rows["FIT"][0]
        for body in ([501,120020,502], [120020,501], [501,502,120020]):
            # Final template suffix [120020, 120026] stays intact despite early EOS.
            tok = TemplateTokenizer(target_ids=body)
            with self.assertRaises(ValueError):
                h.encode(tok, row, 512, True)
        with self.assertRaises(ValueError):
            h.encode(TemplateTokenizer(), dict(row, target=""), 512, True)
        tok = TemplateTokenizer(mutate=lambda ids, body: [999999]+ids[1:])
        with self.assertRaises(ValueError):
            h.encode(tok, row, 512, True)

    def test_real_hymt_tokenizer_when_configured(self):
        path = os.getenv("XMODEL_EXT_HYMT_TOKENIZER")
        if not path:
            self.skipTest("set XMODEL_EXT_HYMT_TOKENIZER to check a real local tokenizer")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.assertTrue(tok.chat_template and type(tok.eos_token_id) is int)
        for row in self.rows["FIT"]:
            prompt = h.encode(tok, row, 512, False)
            n = len(prompt)
            with patch.object(tok, "apply_chat_template", wraps=tok.apply_chat_template) as chat:
                ids, labels = h.encode(tok, row, 512, True)
            user_messages = [dict(m) for m in chat.call_args_list[0].args[0] if m["role"] == "user"]
            self.assertEqual(len(user_messages), 1)
            self.assertEqual(user_messages[0]["role"], "user")
            self.assertEqual(ids[:n], prompt)
            self.assertEqual(labels, [-100]*n+ids[n:])
            self.assertEqual(ids[-1], tok.eos_token_id)
            self.assertNotIn(tok.eos_token_id, ids[n:-1])
            self.assertEqual(h.encode(tok, row, len(ids), True), (ids, labels))
            with self.assertRaises(ValueError):
                h.encode(tok, row, len(ids)-1, True)
            render = lambda msgs: list(tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, return_dict=False))
            empty = render(list(user_messages)+[dict(role="assistant", content="")])
            full = render(list(user_messages)+[dict(role="assistant", content=row["target"])])
            suffix = empty[n:]
            cut = len(full)-len(suffix)+suffix.index(tok.eos_token_id)
            self.assertEqual(full[:cut+1], ids)
            self.assertEqual(full[cut+1:], suffix[suffix.index(tok.eos_token_id)+1:])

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
            h.install(app, self.service)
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

class HymtR6SurfaceTests(unittest.TestCase):
    def test_module_exports_and_r41_translation_accounting(self):
        from xmodel_ext.contracts.studio import StartRef
        r41 = json.loads(Path("docs/implementation/0.1.0/R6/r41.json").read_text(encoding="utf-8"))
        out = h.parse_r41_hymt_settings(r41["settings"], profile="1.8b", project_id="p-r41")
        eff = out["effective_config"]
        self.assertEqual(eff.parameters["seed"], 0)
        self.assertEqual(eff.config["targets"], "all")
        self.assertEqual(len(h.SEVEN_PROJECTIONS), 7)
        self.assertFalse(eff.runnable)
        self.assertFalse(eff.training_authorized)
        self.assertEqual(out["adapter_mode"], "continue_J_weights_reset_optimizer")
        with self.assertRaises(ValueError):
            h.parse_r41_hymt_settings({**r41["settings"], "unknown_param": 1})

        sr = StartRef(project_id="p-r41", label="J", step=3200)
        self.assertEqual(sr.id, "J@3200")
        self.assertTrue(callable(h.train_native_hf))
        self.assertTrue(callable(h.execute_native_hf_attempt))
        self.assertTrue(callable(h.make_dag_handler))


if __name__ == "__main__":
    unittest.main()
