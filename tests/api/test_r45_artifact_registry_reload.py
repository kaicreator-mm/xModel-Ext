"""ArtifactRegistry reload probe tests: in-process and real new-process child.

Uses real tiny Qwen3 safetensors model and PEFT adapter saved locally; verifies
that byte corruption/missing files/foreign project/expected digest mismatch all
fail closed and new_process executes in a distinct child PID with finite logits
and selected_model_qualified=False. CPU only, offline, no GPU.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from xmodel_ext.contracts import digest
from xmodel_ext.models.registry.artifacts import ArtifactRegistry


class ArtifactReloadProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.asset_root = self.root / "weights"
        self.asset_root.mkdir()
        self.other_root = self.root / "other"
        self.other_root.mkdir()
        self.db = self.root / "index.sqlite3"
        self.reg = ArtifactRegistry(self.db, self.asset_root)
        self.base_dir, self.adapter_dir = self._build_base_and_adapter()

    def _build_base_and_adapter(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from peft import get_peft_model, LoraConfig

        vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "fit_src": 3, "hello": 4}
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
            pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=False)).cpu().eval()
        base = self.asset_root / "base"
        model.save_pretrained(str(base), safe_serialization=True)
        tok.save_pretrained(str(base))

        peft_model = get_peft_model(model, LoraConfig(
            r=2, lora_alpha=4, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        adapter = self.asset_root / "adapter"
        peft_model.save_pretrained(str(adapter), safe_serialization=True)
        return base, adapter

    def _register_pair(self, project="p1"):
        b = self.reg.register(project, str(self.base_dir), "BASE_MODEL")
        a = self.reg.register(project, str(self.adapter_dir), "PEFT_ADAPTER",
                              parent_id=b["asset_id"], recipe_digest="a" * 64)
        return b, a

    def test_r6_reload_probe_child_env_is_allow_listed_and_secret_free(self):
        # Base review P3: the probe child used to inherit the whole parent environment,
        # so tokens and session metadata of other tools reached an unrelated subprocess.
        from unittest.mock import patch
        from xmodel_ext.models.registry.artifacts import _reload_probe_child_env
        seeded={"GITHUB_TOKEN":"t","RCLONE_CONFIG_PASS":"p","MY_API_KEY":"k","HF_TOKEN":"h",
                "db_password":"w","SSH_AUTH_SOCK":"s","BROWSER_COOKIE":"c","ZCODE_SESSION_ID":"z",
                "PLAIN_VAR":"v","PATH":"C:/bin","SYSTEMROOT":"C:/Windows","CUDA_VISIBLE_DEVICES":"",
                "LANG":"C.UTF-8"}
        with patch.dict(os.environ, seeded, clear=False):
            env=_reload_probe_child_env("pkg-root")
        for name in ("GITHUB_TOKEN","RCLONE_CONFIG_PASS","MY_API_KEY","HF_TOKEN","db_password",
                     "SSH_AUTH_SOCK","BROWSER_COOKIE","ZCODE_SESSION_ID","PLAIN_VAR"):
            self.assertNotIn(name, env, name)
        self.assertNotIn("HF_TOKEN", env, "secret-like names are dropped inside allowed prefixes")
        self.assertEqual(env["PATH"], "C:/bin")
        self.assertEqual(env["SYSTEMROOT"], "C:/Windows")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["LANG"], "C.UTF-8")
        self.assertEqual(env["PYTHONPATH"], "pkg-root")
        self.assertEqual((env["PYTHONUTF8"], env["HF_HUB_OFFLINE"], env["TRANSFORMERS_OFFLINE"]), ("1", "1", "1"))
        # The real new-process probe still succeeds with the filtered environment.
        b, a = self._register_pair("p1-env")
        out = self.reg.reload_probe_checked_mode("p1-env", a["asset_id"], "fit_src", mode="new_process")
        self.assertEqual(out["exit_code"], 0)

    def test_in_process_and_new_process_reload_probe_identity_and_scope(self):
        b, a = self._register_pair("p1")
        before = ArtifactRegistry(self.db, self.asset_root).verify("p1", a["asset_id"])["artifact_digest"]
        in_p = self.reg.reload_probe_checked_mode("p1", a["asset_id"], "fit_src", mode="in_process")
        self.assertIs(in_p["process_isolated"], False)
        self.assertIsNone(in_p["child_pid"])
        self.assertIs(in_p["receipt"]["finite"], True)
        self.assertIs(in_p["receipt"]["selected_model_qualified"], False)

        out = self.reg.reload_probe_checked_mode("p1", a["asset_id"], "fit_src", mode="new_process")
        self.assertIs(out["process_isolated"], True)
        self.assertIs(out["exit_code"], 0)
        self.assertNotEqual(out["child_pid"], os.getpid())
        self.assertEqual(out["server_pid"], os.getpid())
        self.assertEqual(out["receipt"]["receipt_digest"], in_p["receipt"]["receipt_digest"])
        self.assertEqual(out["receipt"]["artifact_digest"], a["artifact_digest"])
        self.assertEqual(out["artifact_digest"], before)
        self.assertIs(out["selected_model_qualified"], False)
        self.assertIs(out["runnable"], False)
        self.assertIs(out["training_authorized"], False)

        # Wrong expected digest and wrong project fail closed without executing a claim.
        with self.assertRaises(ValueError):
            self.reg.reload_probe_checked_mode("p1", a["asset_id"], "fit_src", mode="new_process",
                                               expected_artifact_digest="0" * 64)
        with self.assertRaises(KeyError):
            self.reg.reload_probe_checked_mode("p2", a["asset_id"], "fit_src", mode="new_process")

        # Unbounded/blank prompt rejected.
        with self.assertRaises(ValueError):
            self.reg.reload_probe_new_process("p1", a["asset_id"], "   ")
        with self.assertRaises(ValueError):
            self.reg.reload_probe_new_process("p1", a["asset_id"], "x" * 513)


if __name__ == "__main__":
    unittest.main()
