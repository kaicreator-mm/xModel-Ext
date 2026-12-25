import tempfile
import unittest
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from test_r6_model_imports import SHA_A, write_config, write_safetensors
from xmodel_ext.data.sources import normalize_source
from xmodel_ext.models.registry import ModelImportError, ModelImportRegistry


class R6ModelImportRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "registry"

    def make_model(self, name="model", extra=None):
        path = self.base / name
        path.mkdir(parents=True)
        write_config(path / "config.json", extra=extra)
        write_safetensors(path / "model.safetensors")
        (path / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        (path / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")
        return path

    def test_hf_file_links_split_revision_from_file_path(self):
        self.assertEqual(normalize_source("https://huggingface.co/org/model/tree/main/sub/dir").revision, "main")
        self.assertEqual(normalize_source("https://huggingface.co/org/model/resolve/refs/pr/1/config.json").revision, "refs/pr/1")
        self.assertEqual(normalize_source("https://huggingface.co/org/model/tree/refs/heads/main/config.json").revision, "refs/heads/main")
        self.assertEqual(normalize_source("https://github.com/owner/repo/tree/main/sub/dir").revision, "main")

    def test_hf_dict_scan_path_is_used_and_missing_path_is_not_ignored(self):
        model = self.make_model()
        registry = ModelImportRegistry(self.root, approved_roots=[self.base])
        preview = registry.preview({"kind": "huggingface", "locator": "org/model", "path": str(model), "revision": SHA_A}, project_id="p")
        self.assertEqual(preview["path"], str(model.resolve()))
        self.assertEqual(preview["commit"], SHA_A)
        self.assertTrue(preview["usable"])
        with self.assertRaises(OSError):
            registry.preview({"kind": "huggingface", "locator": "org/model", "path": str(self.base / "missing")}, project_id="p")

    def test_remote_code_is_not_registered_as_usable_weights(self):
        model = self.make_model(extra={"auto_map": {"AutoModelForCausalLM": "custom.Model"}})
        registry = ModelImportRegistry(self.root, approved_roots=[self.base])
        preview = registry.preview(model, project_id="p")
        self.assertFalse(preview["usable"])
        self.assertIn("REMOTE_CODE_DECLARED", preview["errors"])
        with self.assertRaises(ModelImportError):
            registry.commit(preview, project_id="p", request_key="remote-code")

    def test_preview_approved_roots_survive_reopen_for_commit(self):
        model = self.make_model()
        registry = ModelImportRegistry(self.root)
        preview = registry.preview(model, project_id="p", approved_roots=[self.base], revision=SHA_A)
        self.assertEqual(preview.context["approved_roots"], [str(self.base.resolve())])
        with closing(sqlite3.connect(self.root / "model-imports.sqlite3")) as db:
            stored = db.execute("SELECT context_json FROM model_previews WHERE preview_digest=?", (preview.preview_digest,)).fetchone()
        self.assertEqual(json.loads(stored[0])["approved_roots"], [str(self.base.resolve())])
        reopened = ModelImportRegistry(self.root)
        revision = reopened.commit(preview_digest=preview.preview_digest, project_id="p", request_key="bounded-root")
        self.assertEqual(revision["project_id"], "p")
        self.assertEqual(revision["source_revision"], SHA_A)
        with closing(sqlite3.connect(self.root / "model-imports.sqlite3")) as db:
            context = json.loads(stored[0])
            context["approved_roots"] = [str(self.base / "other-root")]
            db.execute("UPDATE model_previews SET context_json=? WHERE preview_digest=?", (json.dumps(context), preview.preview_digest))
            db.commit()
        with self.assertRaises(ValueError):
            reopened.commit(preview_digest=preview.preview_digest, project_id="p", request_key="out-of-bounded-root")


if __name__ == "__main__":
    unittest.main()
