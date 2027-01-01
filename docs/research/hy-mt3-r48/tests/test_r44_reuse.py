import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common as C  # noqa: E402
from preflight import audit_r44_arm  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestR44ReuseIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r44-reuse-test-")
        self.root = Path(self.tmp.name)
        self.r44 = self.root / "r44-candidates-v2"
        self.mobile = self.r44 / "eval" / "mobile"
        self.r44.mkdir(parents=True)
        self.model = self.root / "hy-mt3-1.8b"
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"base-model")
        (self.model / "tokenizer.json").write_bytes(b"base-tokenizer")
        (self.r44 / "train.py").write_text(
            f'MODEL_SHA = "{sha(self.model / "model.safetensors")}"\n', encoding="utf-8")
        (self.r44 / "decode.py").write_text(
            "net = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float16)\n"
            "net.generate(x, do_sample=False, num_beams=1, repetition_penalty=1.0)\n",
            encoding="utf-8")
        self.historical = self.root / "prepared-summary.json"
        self.historical.write_text(json.dumps({
            "tokenizer_sha256": sha(self.model / "tokenizer.json")}), encoding="utf-8")
        self.rows = [{
            "token_record_sha256": "row-1", "id": "MDEV-ZHMY-000001",
            "semantic_family": "MDEV-F000001", "direction": "zh-my",
            "source": "来源", "reference": "参考", "domain": "chat", "budget": 12,
        }]
        self.identities = {
            "base_model": sha(self.model / "model.safetensors"),
            "base_tokenizer": sha(self.model / "tokenizer.json"),
            "model7b_index": "7b-index",
            "m64_adapter": None,
            "m64_config": None,
            "comet_evaluator": "evaluator-sha",
            "comet_checkpoint_sha_file": "checkpoint-file-sha",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def make_arm(self, directory="base", model="base", adapter=None, config=None):
        arm = self.mobile / directory
        (arm / "scores").mkdir(parents=True)
        panel = [dict(self.rows[0])]
        (arm / "panel.jsonl").write_text(json.dumps(panel[0], ensure_ascii=False) + "\n", encoding="utf-8")
        raw = {
            "id": "row-1", "source": "来源", "reference": "参考", "direction": "zh-my",
            "family": "MDEV-F000001", "domain": "chat", "translation": "译文",
            "seconds": 0.25, "capped": False,
        }
        (arm / "0000.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        (arm / "inputs.jsonl").write_text(json.dumps(raw, ensure_ascii=False) + "\n", encoding="utf-8")
        (arm / "scores" / "scores.jsonl").write_text(json.dumps({"id": "row-1", "comet": 0.8}) + "\n", encoding="utf-8")
        (arm / "scores" / "summary.json").write_text(json.dumps({"checkpoint": "Unbabel/wmt22-comet-da"}), encoding="utf-8")
        identity = {
            "panel": sha(arm / "panel.jsonl"), "model": model, "adapter": adapter,
            "config": config, "code": sha(self.r44 / "decode.py"),
        }
        (arm / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
        receipt = {
            "inputs": sha(arm / "inputs.jsonl"), "scores": sha(arm / "scores" / "scores.jsonl"),
            "metrics": {"checkpoint": "Unbabel/wmt22-comet-da"}, "release_ready": False,
        }
        (arm / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return arm

    def audit(self, arm="base18", directory="base"):
        return audit_r44_arm(
            arm, self.identities, self.rows, r44_root=self.r44, model_dir=self.model,
            historical_summary=self.historical,
            prompt_verifier=lambda panel, rows, model_name: {
                "ok": True, "checked": len(rows), "historical_budget_sha256": "historical",
                "current_prompt_budget_sha256": "current",
            })

    def test_base_directory_maps_to_base18_with_complete_identity(self):
        self.make_arm()
        manifest, records = self.audit()
        self.assertTrue(manifest["eligible"], manifest)
        self.assertEqual(manifest["r44_directory"], "base")
        self.assertEqual(manifest["model_sha256"], self.identities["base_model"])
        self.assertEqual(manifest["tokenizer_sha256"], self.identities["base_tokenizer"])
        self.assertEqual(manifest["quantization"], "float16")
        self.assertEqual(manifest["prompt_budget"]["checked"], 1)
        self.assertTrue(manifest["scoring"]["rescore_required"])
        self.assertEqual(records["row-1"]["translation"], "译文")

    def test_model_or_cache_mismatch_rejects_reuse(self):
        arm = self.make_arm()
        self.identities["base_model"] = "0" * 64
        manifest, records = self.audit()
        self.assertFalse(manifest["eligible"])
        self.assertIn("model_sha256_mismatch", manifest["problems"])
        self.assertEqual(records, {})

        self.identities["base_model"] = sha(self.model / "model.safetensors")
        raw = json.loads((arm / "0000.json").read_text(encoding="utf-8"))
        raw["translation"] = "被篡改"
        (arm / "0000.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        manifest, records = self.audit()
        self.assertFalse(manifest["eligible"])
        self.assertIn("raw_inputs_mismatch", manifest["problems"])

    def test_r44_fp16_7b_cannot_reuse_as_current_nf4(self):
        self.make_arm(directory="7b", model="7b")
        manifest, records = self.audit(arm="7b", directory="7b")
        self.assertFalse(manifest["eligible"])
        self.assertIn("quantization_mismatch:r44=float16:current=nf4_double_quant", manifest["problems"])
        self.assertEqual(records, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
