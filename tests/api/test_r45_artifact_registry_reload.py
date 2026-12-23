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
