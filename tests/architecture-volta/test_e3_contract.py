"""CPU contract tests; synthetic files/tokenizer are NOT native model evidence."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from e3_contract import (
    REQUIRED_STATE, check_native_labels, checkpoint_manifest, git_blob,
    prompt_completion_ids, seal_checkpoint, sha256, verify_assets, verify_checkpoint,
)


class ToyTokenizer:
    eos_token = "<end>"
    eos_token_id = 99

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        eos = text.endswith(self.eos_token)
        if eos:
            text = text[:-len(self.eos_token)]
        # Explicit adversarial prefix-changing merge.
        ids = [77] + [ord(c) for c in text[2:]] if text.startswith("ab") else [ord(c) for c in text]
        return {"input_ids": ids + ([99] if eos else [])}


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def asset_fixture(self):
        entries = []
        files = {
            "LICENSE": b"synthetic license file",
            "config.json": b'{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}',
            "generation_config.json": b"{}",
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{}",
            "model.safetensors.index.json": b'{"weight_map":{"p":"model-00001.safetensors"}}',
            "model-00001.safetensors": b"synthetic bytes, not weights",
        }
        for name, b in files.items():
            p = self.root / name
            p.write_bytes(b)
            entries.append({"path": name, "size": len(b), "git_blob": git_blob(p),
                            "lfs_sha256": sha256(p) if name.endswith(".safetensors") else None})
        return {"role": "student", "license": "apache-2.0", "repo": "toy",
                "revision": "toy", "files": entries, "total_bytes": sum(map(len, files.values()))}

    def checkpoint_fixture(self, scaler=True):
        for name in REQUIRED_STATE:
            (self.root / name).write_bytes(b"synthetic checkpoint bytes")
        (self.root / "trainer_state.json").write_text('{"global_step":2,"max_steps":4}')
        if scaler:
            (self.root / "scaler.pt").write_bytes(b"synthetic scaler")

    def test_asset_positive(self):
        m = self.asset_fixture()
        self.assertEqual(verify_assets(self.root, m)["total_bytes"], m["total_bytes"])

    def test_asset_same_size_corruption(self):
        m = self.asset_fixture()
        p = self.root / "model-00001.safetensors"
        p.write_bytes(b"X" * p.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            verify_assets(self.root, m)

    def test_asset_unlisted_file(self):
        m = self.asset_fixture()
        (self.root / "other.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "unexpected asset file"):
            verify_assets(self.root, m)

    def test_asset_bad_index_with_matching_hash(self):
        m = self.asset_fixture()
        p = self.root / "model.safetensors.index.json"
        p.write_text('{"weight_map":{"p":"absent.safetensors"}}')
        x = next(e for e in m["files"] if e["path"] == p.name)
        m["total_bytes"] += p.stat().st_size - x["size"]
        x.update(size=p.stat().st_size, git_blob=git_blob(p))
        with self.assertRaisesRegex(ValueError, "shard index"):
            verify_assets(self.root, m)

    def test_prefix_label_positive(self):
        ids, labels = prompt_completion_ids(ToyTokenizer(), "A", " B")
        self.assertEqual(ids, [65, 32, 66, 99])
        self.assertEqual(labels, [-100, 32, 66, 99])
        check_native_labels({"input_ids": ids, "labels": labels}, ids, labels)

    def test_prefix_mismatch(self):
        with self.assertRaisesRegex(ValueError, "prefix mismatch"):
            prompt_completion_ids(ToyTokenizer(), "a", "b")

    def test_empty_completion(self):
        with self.assertRaisesRegex(ValueError, "empty text"):
            prompt_completion_ids(ToyTokenizer(), "A", " ")

    def test_overlength(self):
        with self.assertRaisesRegex(ValueError, "overlength"):
            prompt_completion_ids(ToyTokenizer(), "A", " B", max_length=3)

    def test_embedded_eos(self):
        with self.assertRaisesRegex(ValueError, "embedded EOS"):
            prompt_completion_ids(ToyTokenizer(), "A", " B<end>")

    def test_native_label_leak(self):
        ids, labels = prompt_completion_ids(ToyTokenizer(), "A", " B")
        with self.assertRaisesRegex(ValueError, "loss mask"):
            check_native_labels({"input_ids": ids, "labels": ids}, ids, labels)

    def test_checkpoint_round_trip(self):
        self.checkpoint_fixture()
        expected = seal_checkpoint(self.root, "a"*64, 2, True)
        self.assertEqual(verify_checkpoint(self.root, "a"*64, 2, True), expected)

    def test_checkpoint_missing_scaler(self):
        self.checkpoint_fixture(False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            seal_checkpoint(self.root, "a"*64, 2, True)

    def test_checkpoint_wrong_identity(self):
        self.checkpoint_fixture()
        seal_checkpoint(self.root, "a"*64, 2, True)
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_checkpoint(self.root, "b"*64, 2, True)

    def test_checkpoint_corruption(self):
        self.checkpoint_fixture()
        seal_checkpoint(self.root, "a"*64, 2, True)
        (self.root / "optimizer.pt").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            verify_checkpoint(self.root, "a"*64, 2, True)

    def test_checkpoint_wrong_total_steps(self):
        self.checkpoint_fixture()
        (self.root / "trainer_state.json").write_text('{"global_step":2,"max_steps":2}')
        with self.assertRaisesRegex(ValueError, "schedule mismatch"):
            checkpoint_manifest(self.root, "a"*64, 2, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
