import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from xmodel_ext.adapters.distillation.response import prepare_response_sft
from xmodel_ext.adapters.training.full_sft import train_full_cpu, reload_full_cpu
from xmodel_ext.contracts import (ModelRef, SelectionReceipt, TeacherQualificationReceipt,
                                  digest, model_subject_digest)
from xmodel_ext.data.generation import TransformersAdapter, teacher_responses
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter, DEFAULT_MODEL
from xmodel_ext.data.inventory import DataView, fit_prompts
from xmodel_ext.data.registry import DatasetRegistry

H = "a"*64
S = "b"*64


class ResponseDistillationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = DatasetRegistry(self.root / "db.sqlite", self.root / "assets")
        self.student = ModelRef("student", S, H, "student")
        self.fit = DataView.create("engineering_fixture", "FIT", "FIT_SOURCE_MANIFEST", H, [
            dict(id="1", group="g1", role="FIT", direction="zh-my", source="hello", target="reference"),
            dict(id="2", group="g2", role="FIT", direction="my-zh", source="hello", target="other reference"),
            dict(id="3", group="g2", role="FIT", direction="my-zh", source="hello", target="another reference")])

    def generate(self, teacher, route, infer):
        selection = SelectionReceipt("engineering_fixture", model_subject_digest(teacher), S, H,
                                    digest({"teacher": route, "student": H}), H)
        q = TeacherQualificationReceipt(selection, H, True)
        generated, raw = teacher_responses(fit_prompts(self.fit), teacher, q, selection,
                    teacher_route_digest=route, student_route_digest=H, infer=infer,
                    render_prompt=lambda r: "[" + r["direction"] + "] " + r["source"] + "\n",
                    max_new_tokens=4)
        return generated, raw, selection, q

    def prepare(self, args, **kw):
        return prepare_response_sft(self.registry, "fixture", self.fit, *args, self.student,
                                    max_steps=2, max_length=32, **kw)

    def test_controlled_deepseek_and_family_exclusions(self):
        sent = []
        def send(key, body, timeout):
            sent.append(body)
            return {"id": "fixture", "model": DEFAULT_MODEL, "system_fingerprint": "fixture",
                    "choices": [{"finish_reason": "length" if len(sent) == 2 else "stop",
                                 "message": {"role": "assistant", "content": "world"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}
        adapter = DeepSeekAdapter(api_key="fixture-not-real", allow_remote=True, send=send)
        args = self.generate(adapter.identity, adapter.route_digest, adapter.generate)
        report = self.prepare(args)
        self.assertEqual(report["retained_rows"], 1)
        self.assertEqual([r["reason"] for r in report["exclusions"]], ["LENGTH", "SCENARIO_FAMILY_EXCLUDED"])
        self.assertEqual(report["spec"].data.pairs(), [{"prompt": "[zh-my] hello\n", "completion": "world"}])
        self.assertNotIn("reference", json.dumps(sent))
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["verified_explanations"])
        rec = self.registry.get("fixture", report["dataset_version"])
        self.assertEqual(rec["source"]["generation_artifact_digest"], args[0].artifact_digest)
        self.assertEqual(rec["preview"][0]["origin"], "selected_teacher")
        changed = [dict(r) for r in args[1]]
        changed[0]["text"] = "altered"
        with self.assertRaises(ValueError):
            self.prepare((args[0], changed, *args[2:]))
        with self.assertRaises(ValueError):
            self.prepare((replace(args[0], teacher_digest="d"*64), *args[1:]))
        self.assertEqual(self.prepare(args, method="explanation_kd")["state"], "HOLD")
        self.assertIsNone(self.prepare(args, method="explanation_kd")["spec"])

    def test_native_teacher_to_sequence_sft(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        torch.set_num_threads(1)
        torch.manual_seed(42)
        raw = Tokenizer(WordLevel({"[UNK]":0, "[PAD]":1, "[EOS]":2, "hello":3, "world":4},
                                   unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]",
                                      eos_token="[EOS]")
        def model():
            return GPT2LMHeadModel(GPT2Config(vocab_size=5, n_positions=32, n_embd=16, n_layer=1,
                 n_head=2, bos_token_id=2, eos_token_id=2, pad_token_id=1, tie_word_embeddings=False)).cpu()
        teacher = model().eval()
        with torch.no_grad():
            for p in teacher.parameters():
                p.zero_()
            teacher.transformer.ln_f.weight.fill_(1)
            for i in range(5):
                teacher.transformer.wte.weight[i,i] = 1
            teacher.lm_head.weight[4,3] = 5
            teacher.lm_head.weight[2,4] = 5
        ref = ModelRef("teacher", "c"*64, H, "teacher")
        adapter = TransformersAdapter(teacher, tok, ref, H)
        args = self.generate(ref, H, adapter.generate)
        self.assertTrue(all(x["status"] == "COMPLETE" and x["text"] == "world" for x in args[1]))
        report = self.prepare(args, method="sequence_kd")
        self.assertEqual(report["retained_rows"], 3)
        self.assertTrue(all(x["completion"] == "world" for x in report["spec"].data.pairs()))
        result = train_full_cpu(report["spec"], model(), tok, self.root / "native", available_bytes=2**30)
        self.assertEqual(result["actual_steps"], 2)
        self.assertNotEqual(result["before_parameters"], result["after_parameters"])
        self.assertTrue(reload_full_cpu(result["export"], result["artifact_digest"], "hello")["finite"])

    def test_all_failed_and_wrong_student(self):
        ref = ModelRef("teacher", "c"*64, H, "teacher")
        args = self.generate(ref, H, lambda req: dict(id=req.row_id, status="FAILED", text=""))
        self.assertEqual(self.prepare(args)["state"], "HOLD")
        self.assertIsNone(self.prepare(args)["spec"])
        self.student = ModelRef("wrong", "d"*64, H, "student")
        with self.assertRaises(ValueError):
            self.prepare(args)


if __name__ == "__main__":
    unittest.main()
