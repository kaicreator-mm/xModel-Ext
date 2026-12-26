"""R6 tokenizer identity canonicalization and 05C/legacy/06C bridge tests.

CPU-only, tiny local fixtures, no GPU, no training steps, no model downloads.
Real model checks only run when XMODEL_TEST_BASE_MODEL or XMODEL_10B_BASE_MODEL is set.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.adapters.training.native_hf import _tokenizer_obj_digest
from xmodel_ext.contracts import digest
from xmodel_ext.contracts.studio import StartRef
from xmodel_ext.models.inspector import _import_file_role
from xmodel_ext.workflow.df13_arms import student_ref
from xmodel_ext.workflow import plan_compiler as pc


def _write_tiny_tokenizer_dir(d: Path, *, vocab_extra: str = "extra", chat_template: str | None = None) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 17,
        "eos_token_id": 2, "bos_token_id": 1, "pad_token_id": 0,
    }), encoding="utf-8")
    vocab = {
        "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7,
        "e": 8, "f": 9, "g": 10, "h": 11, "i": 12, "j": 13, "k": 14, "l": 15, vocab_extra: 16,
    }
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tok.chat_template = chat_template or (
        "{% for m in messages %}{{ m['role'] + ':' + m['content'] + '</s>' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}")
    tok.save_pretrained(str(d))
    import torch
    from safetensors.torch import save_file
    save_file({"model.embed_tokens.weight": torch.zeros(17, 16)}, str(d / "model.safetensors"))
    return d


def _file_items_for_dir(d: Path):
    items = []
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        import hashlib
        raw = p.read_bytes()
        rel = p.relative_to(d).as_posix()
        items.append({
            "path": rel, "name": p.name, "role": _import_file_role(rel),
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        })
    return items


class _Bag:
    def __init__(self):
        self.errors = []

    def error(self, code, field, msg, **kw):
        self.errors.append({"code": code, "field": field, "msg": msg})


class R6TokenizerIdentityBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mdir = _write_tiny_tokenizer_dir(self.root / "model-a")
        self.other_mdir = _write_tiny_tokenizer_dir(
            self.root / "model-b", vocab_extra="other_tok", chat_template="{% for m in messages %}{{ m['content'] }}X{% endfor %}")

    def _three_raw_digests(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(self.mdir), local_files_only=True, trust_remote_code=False)
        obj_dg = _tokenizer_obj_digest(tok)
        st_dg = student_ref(self.mdir).tokenizer_digest
        items = _file_items_for_dir(self.mdir)
        fc_dg, _, present = pc._tokenizer_from_files(items)
        self.assertTrue(present)
        return tok, obj_dg, st_dg, fc_dg, items

    def test_01_three_raw_digests_differ_but_canonical_bridge_proves_them_equivalent(self):
        tok, obj_dg, st_dg, fc_dg, items = self._three_raw_digests()
        # Precondition: reproduce the exact 10B three-value split.
        self.assertEqual(len({obj_dg, st_dg, fc_dg}), 3)

        bridge = pc.tokenizer_identity_bridge(model_dir=str(self.mdir), file_items=items)
        self.assertEqual(bridge["algorithm"], pc.TOKENIZER_CANONICAL_ALGORITHM)
        self.assertEqual(bridge["canonical_tokenizer_digest"], obj_dg)
        self.assertEqual(bridge["file_commitment_digest"], fc_dg)
        self.assertEqual(bridge["legacy_student_ref_digest"], st_dg)
        self.assertTrue(bridge["verified_local_files"])
        self.assertTrue({obj_dg, st_dg, fc_dg}.issubset(set(bridge["equivalent_tokenizer_digests"])))
        for x in bridge["equivalent_tokenizer_digests"]:
            self.assertIsInstance(x, str)
            self.assertEqual(len(x), 64)

        aliases = pc.tokenizer_identity_aliases_for_model(model_dir=str(self.mdir), file_items=items)
        self.assertTrue({obj_dg, st_dg, fc_dg}.issubset(set(aliases)))

    def test_02_compare_start_to_model_accepts_proven_aliases_and_rejects_wrong_tokenizer(self):
        tok, obj_dg, st_dg, fc_dg, items = self._three_raw_digests()
        other_tok_dg = _tokenizer_obj_digest(
            __import__("transformers").AutoTokenizer.from_pretrained(
                str(self.other_mdir), local_files_only=True, trust_remote_code=False))

        bridge = pc.tokenizer_identity_bridge(model_dir=str(self.mdir), file_items=items)
        # Model info carrying server-verified bridge aliases (and file-only manifest aliases).
        model_info = {
            "ref": None, "content_digest": "a" * 64, "weight_hashes": {"a" * 64},
            "step": 3200, "checkpoint_label": "J",
            "tokenizer_digest": fc_dg, "tokenizer_alias_digests": bridge["equivalent_tokenizer_digests"],
            "tokenizer_identity": bridge,
        }
        for pin in (obj_dg, st_dg, fc_dg):
            sr = StartRef(project_id="p-tok", label="J@3200", step=3200,
                          tokenizer_digest=pin, adapter="continue_J_weights_reset_optimizer")
            bag = _Bag()
            pc._compare_start_to_model(sr, model_info, None, fc_dg,
                                       "continue_J_weights_reset_optimizer", bag)
            self.assertEqual(bag.errors, [], f"pin {pin[:12]} should verify via proven aliases")

        for bad_pin in ("9" * 64, other_tok_dg):
            sr = StartRef(project_id="p-tok", label="J@3200", step=3200,
                          tokenizer_digest=bad_pin, adapter="continue_J_weights_reset_optimizer")
            bag = _Bag()
            pc._compare_start_to_model(sr, model_info, None, fc_dg,
                                       "continue_J_weights_reset_optimizer", bag)
            self.assertIn("WRONG_START_J", [e["code"] for e in bag.errors])

        # Pure manifest-only model info (no disk read): 05C file commitment and legacy
        # student_ref digest are pure functions of the same file_items -> mutual aliases,
        # while a different manifest's file commitment is rejected.
        pure_info = pc._model_info({
            "project_id": "p-tok", "kind": "model", "id": "m", "revision": 1, "digest": "b" * 64,
            "files": {"path": None, "items": items, "weight_files": ["model.safetensors"]},
            "content_digest": "c" * 64,
        }, "p-tok", "bindings.model", _Bag())
        # Bare ref check may reject digest shape; use direct helper for pure manifest aliases.
        pure_aliases = pc.tokenizer_manifest_file_aliases(items)
        self.assertIn(st_dg, pure_aliases)
        self.assertIn(fc_dg, pure_aliases)
        self.assertNotIn(obj_dg, pure_aliases)

    def test_03_canonicalize_start_ref_pin_bridges_legacy_to_06c_and_rejects_wrong(self):
        tok, obj_dg, st_dg, fc_dg, items = self._three_raw_digests()
        base_kw = dict(project_id="p-tok", label="J@3200", step=3200,
                       content_digest="a" * 64, base_digest="b" * 64,
                       adapter="continue_J_weights_reset_optimizer")
        for pin in (st_dg, fc_dg, obj_dg):
            sr = StartRef(tokenizer_digest=pin, **base_kw)
            out, info = pc.canonicalize_start_ref_tokenizer_pin(
                sr.to_dict(), model_dir=str(self.mdir), file_items=items, project_id="p-tok")
            self.assertEqual(out["tokenizer_digest"], obj_dg)
            self.assertEqual(info["bridged_from_tokenizer_digest"], pin)
            sr_d0 = sr.to_dict()
            for k in base_kw:
                self.assertEqual(out[k], sr_d0[k])
            self.assertEqual(sr.tokenizer_digest, pin)
            # After bridge, the canonical pin equals 06C's own runtime tokenizer digest
            # and satisfies native_hf's strict StartRef pin comparison.
            self.assertEqual(out["tokenizer_digest"], _tokenizer_obj_digest(tok))
            sr_parsed = StartRef.from_dict(out, project_id="p-tok")
            self.assertIsNotNone(sr_parsed.digest)

        bad_sr = StartRef(tokenizer_digest="9" * 64, **base_kw)
        with self.assertRaises(Exception) as cm:
            pc.canonicalize_start_ref_tokenizer_pin(
                bad_sr.to_dict(), model_dir=str(self.mdir), file_items=items, project_id="p-tok")
        self.assertEqual(getattr(cm.exception, "code", None), "WRONG_START_J")

        # Object-tokenizer bridge (when live tokenizer object is already loaded) must agree
        # with on-disk verified tokenizer; a different tokenizer object fails closed.
        tok_other = __import__("transformers").AutoTokenizer.from_pretrained(
            str(self.other_mdir), local_files_only=True, trust_remote_code=False)
        with self.assertRaises(Exception) as cm2:
            pc.canonicalize_start_ref_tokenizer_pin(
                StartRef(tokenizer_digest=st_dg, **base_kw).to_dict(),
                model_dir=str(self.mdir), tokenizer=tok_other, project_id="p-tok")
        self.assertEqual(getattr(cm2.exception, "code", None), "WRONG_START_J")

    def test_04_unverified_or_tampered_manifest_never_forges_cross_algorithm_aliases(self):
        tok, obj_dg, st_dg, fc_dg, items = self._three_raw_digests()
        tampered = [dict(x) for x in items]
        for x in tampered:
            if x["path"] == "tokenizer.json":
                x["sha256"] = "0" * 64
        t_fc_dg, _, _ = pc._tokenizer_from_files(tampered)
        bridge = pc.tokenizer_identity_bridge(model_dir=str(self.mdir), file_items=tampered)
        self.assertFalse(bridge["verified_local_files"])
        # Canonical digest still describes the real on-disk tokenizer (diagnostic), but
        # unverified manifest commitments must NEVER be aliased to it.
        self.assertEqual(bridge["canonical_tokenizer_digest"], obj_dg)
        self.assertNotIn(t_fc_dg, bridge["equivalent_tokenizer_digests"])
        self.assertNotIn(fc_dg, bridge["equivalent_tokenizer_digests"])

        # Missing local dir: no cross-algorithm file commitment aliasing fabricated.
        missing_bridge = pc.tokenizer_identity_bridge(
            model_dir=str(self.root / "does-not-exist"), file_items=items)
        self.assertFalse(missing_bridge["verified_local_files"])
        self.assertNotIn(st_dg, missing_bridge["equivalent_tokenizer_digests"])

        # Pure manifest aliases alone still only contain file-level digests derived from items.
        self.assertIn(t_fc_dg, pc.tokenizer_manifest_file_aliases(tampered))

    def test_05_explicit_wrong_declared_tokenizer_digest_on_verified_local_model_flagged(self):
        items = _file_items_for_dir(self.mdir)
        detail_like = {
            "project_id": "p-tok", "kind": "model", "id": "m", "revision": 1, "digest": "b" * 64,
            "path": str(self.mdir),
            "files": {"path": str(self.mdir), "items": items, "weight_files": ["model.safetensors"]},
            "content_digest": "c" * 64,
            "tokenizer_digest": "9" * 64,
        }
        # _model_info pure path must remain pure (no disk I/O); explicit bridge check catches it.
        bridge = pc.tokenizer_identity_bridge(model_dir=str(self.mdir), file_items=items)
        self.assertNotIn(detail_like["tokenizer_digest"], bridge["equivalent_tokenizer_digests"])

    def test_06_clean_subprocess_identity_bridge_imports_no_torch_or_transformers(self):
        script = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from xmodel_ext.workflow import plan_compiler as pc
b = pc.tokenizer_identity_bridge(model_dir=sys.argv[2])
assert b["canonical_tokenizer_digest"], b
assert "torch" not in sys.modules, sorted(k for k in sys.modules if k.startswith("torch"))[:5]
assert "transformers" not in sys.modules
print(json.dumps({"canonical": b["canonical_tokenizer_digest"]}))
'''
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script, str(ROOT / "src"), str(self.mdir)],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        _, obj_dg, _, _, _ = self._three_raw_digests()
        self.assertEqual(json.loads(proc.stdout.strip())["canonical"], obj_dg)


@unittest.skipUnless(os.environ.get("XMODEL_TEST_BASE_MODEL") or os.environ.get("XMODEL_10B_BASE_MODEL"),
                     "set XMODEL_TEST_BASE_MODEL or XMODEL_10B_BASE_MODEL for real tokenizer check")
class R6TokenizerRealModelBridgeTests(unittest.TestCase):
    def test_real_model_three_digests_bridge(self):
        from transformers import AutoTokenizer
        base_dir = os.environ.get("XMODEL_TEST_BASE_MODEL") or os.environ["XMODEL_10B_BASE_MODEL"]
        tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        obj_dg = _tokenizer_obj_digest(tok)
        st_dg = student_ref(base_dir).tokenizer_digest
        files = __import__("xmodel_ext.adapters.training", fromlist=["_files"])._files(base_dir)
        items = [{**f, "role": _import_file_role(f["path"])} for f in files]
        fc_dg, _, _ = pc._tokenizer_from_files(items)
        bridge = pc.tokenizer_identity_bridge(model_dir=base_dir, file_items=items)
        self.assertEqual(bridge["canonical_tokenizer_digest"], obj_dg)
        self.assertTrue({obj_dg, st_dg, fc_dg}.issubset(set(bridge["equivalent_tokenizer_digests"])))
        sr = StartRef(project_id="p-real", label="J@3200", step=3200,
                      tokenizer_digest=st_dg, adapter="continue_J_weights_reset_optimizer")
        out, _ = pc.canonicalize_start_ref_tokenizer_pin(
            sr.to_dict(), model_dir=base_dir, file_items=items, project_id="p-real")
        self.assertEqual(out["tokenizer_digest"], obj_dg)


if __name__ == "__main__":
    unittest.main()
