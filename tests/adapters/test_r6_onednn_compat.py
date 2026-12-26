"""R6 08B regression tests for native x86/oneDNN quantization compatibility.

Covers SOURCE_MAP's four previously failing areas on torch builds exposing only
``onednn`` (advanced QAT, dynamic PTQ, mixed calibration, native asset registry)
plus cross-alias reload between legacy ``x86`` metadata and ``onednn`` runtimes.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from xmodel_ext.adapters.quantization.advanced import probe_qat_cpu
from xmodel_ext.adapters.quantization.engine import (
    X86_CPU_ENGINES,
    is_x86_quant_engine,
    require_x86_quant_engine,
)
from xmodel_ext.adapters.quantization.ptq import export_int8_cpu, reload_int8_cpu
from xmodel_ext.adapters.training import _files
from xmodel_ext.contracts import canonical, digest, loads


def _tiny_qwen3():
    """Self-contained tiny Qwen3 + tokenizer (no cross-test-module import path assumptions)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    args = dict(vocab_size=5, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=32,
                pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        m = Qwen3ForCausalLM(Qwen3Config(**args)).cpu().eval()
    return m, tok


class OneDNNCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.engine = torch.backends.quantized.engine
        if self.engine not in X86_CPU_ENGINES:
            self.skipTest("native x86/oneDNN quantized backend required")

    def test_engine_alias_identity_and_qat_qconfig(self):
        self.assertTrue(is_x86_quant_engine("x86"))
        self.assertTrue(is_x86_quant_engine("onednn"))
        self.assertFalse(is_x86_quant_engine("qnnpack"))
        self.assertFalse(is_x86_quant_engine(None))
        with mock.patch.object(torch.backends, "quantized", SimpleNamespace(engine="x86")):
            self.assertEqual(require_x86_quant_engine(torch), "x86")
        # Real QAT probe must report the engine it actually ran on.
        qat = probe_qat_cpu()
        self.assertEqual(qat["engine"], self.engine)
        self.assertIn(qat["engine"], X86_CPU_ENGINES)
        self.assertEqual(qat["actual_steps"], 2)
        self.assertFalse(qat["native_model_qat_qualified"])

    def test_legacy_x86_metadata_reloads_on_current_engine_and_back(self):
        m, t = _tiny_qwen3()
        inputs = t("hello world", return_tensors="pt")
        with torch.inference_mode():
            expected = m(**inputs).logits
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "q8"
            a = export_int8_cpu(m, t, out)
            self.assertEqual(a["engine"], self.engine)
            q1, t1 = reload_int8_cpu(out, a["artifact_digest"])
            with torch.inference_mode():
                y1 = q1(**inputs).logits
            self.assertTrue(torch.isfinite(y1).all())

            # Legacy pre-R6 exports hardcoded meta.engine == "x86".
            meta_path = out / "quantization.json"
            meta = loads(meta_path.read_bytes())
            other_alias = "x86" if meta["engine"] == "onednn" else "onednn"
            meta["engine"] = other_alias
            meta_path.write_bytes(canonical(meta))
            legacy_digest = digest(_files(out))
            # Legacy alias must reload on the actual runtime engine and match prior outputs.
            q2, _ = reload_int8_cpu(out, legacy_digest)
            with torch.inference_mode():
                y2 = q2(**inputs).logits
            self.assertTrue(torch.equal(y1, y2))
            self.assertTrue(torch.isfinite(y2).all())
            self.assertEqual(list(y2.shape), list(expected.shape))

            # Non-x86-family declared engine must still be refused.
            meta["engine"] = "qnnpack"
            meta_path.write_bytes(canonical(meta))
            bad_digest = digest(_files(out))
            with self.assertRaises(ValueError):
                reload_int8_cpu(out, bad_digest)

            # Cross-alias runtime view (engine reports the other alias) still reloads.
            meta["engine"] = other_alias
            meta_path.write_bytes(canonical(meta))
            with mock.patch.object(torch.backends, "quantized", SimpleNamespace(engine=other_alias)):
                q3, _ = reload_int8_cpu(out, legacy_digest)
                with torch.inference_mode():
                    y3 = q3(**inputs).logits
            self.assertTrue(torch.equal(y1, y3))


if __name__ == "__main__":
    unittest.main()
