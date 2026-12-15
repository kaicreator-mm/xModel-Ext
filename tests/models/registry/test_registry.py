import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from xmodel_ext.models.registry import register_local, discover_local, discover_hf_cache, hub_metadata


def make_safetensors(path):
    header = json.dumps({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0"*4)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_model(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path/"config.json").write_text('{"model_type":"fixture","architectures":["Fixture"]}')
        make_safetensors(path/"model.safetensors")
        return path

    def test_local_and_identity(self):
        p=self.make_model(self.root/"model")
        a=register_local(p)
        self.assertEqual(a["headers"][0]["tensor_count"], 1)
        self.assertEqual(a["headers"][0]["dtypes"], ["F32"])
        self.assertFalse(a["runnable"])
        self.assertFalse(a["identity_verified"])
        self.assertEqual(a["registry_digest"], register_local(p)["registry_digest"])
        self.assertEqual(len(discover_local(self.root)["records"]),1)
        (p/"config.json").write_text('{"model_type":"changed"}')
        self.assertNotEqual(a["registry_digest"],register_local(p)["registry_digest"])

    def test_empty(self):
        self.assertEqual(discover_local(self.root)["records"],[])
        self.assertEqual(discover_hf_cache(self.root)["records"],[])

    def test_gguf_header(self):
        p=self.root/"fixture"
        p.mkdir()
        (p/"model.gguf").write_bytes(struct.pack("<4sIQQ",b"GGUF",3,0,0))
        a=register_local(p)
        self.assertEqual(a["headers"][0]["version"],3)
        self.assertEqual(a["headers"][0]["scope"],"HEADER_ONLY")
        self.assertFalse(a["runnable"])

    def test_bad_header(self):
        p=self.make_model(self.root/"bad")
        (p/"model.safetensors").write_bytes(b"bad")
        a=register_local(p)
        self.assertEqual(a["capability"],"INCOMPATIBLE_METADATA")
        self.assertEqual(len(a["inspection_issues"]),1)

    def test_cache_snapshot(self):
        repo=self.root/"models--owner--model"
        blob=self.make_model(repo/"blobs")
        rev="a"*40
        p=repo/"snapshots"/rev
        p.mkdir(parents=True)
        for f in blob.iterdir(): (p/f.name).symlink_to(f)
        a=discover_hf_cache(self.root)["records"][0]
        self.assertEqual(a["revision"],rev)
        self.assertEqual(a["model_id"],"owner/model")
        self.assertFalse(a["identity_verified"])

    def test_cache_escape(self):
        repo=self.root/"models--owner--model"
        p=repo/"snapshots"/("b"*40)
        p.mkdir(parents=True)
        outside=self.make_model(self.root/"outside")
        (p/"config.json").symlink_to(outside/"config.json")
        r=discover_hf_cache(self.root)
        self.assertEqual(r["records"],[])
        self.assertEqual(len(r["errors"]),1)

    def test_index_missing(self):
        p=self.make_model(self.root/"missing")
        (p/"model.safetensors.index.json").write_text('{"weight_map":{"w":"absent.safetensors"}}')
        self.assertEqual(register_local(p)["capability"],"INCOMPATIBLE_MISSING_ASSETS")

    def test_metadata_only_provider(self):
        calls=[]
        def provider(model_id, **kw):
            calls.append((model_id,kw))
            return SimpleNamespace(sha="a"*40,pipeline_tag="text-generation",library_name="transformers")
        r=hub_metadata("owner/model",revision="main",provider=provider)
        self.assertEqual(calls,[("owner/model",{"revision":"main","files_metadata":False})])
        self.assertEqual(r["state"],"METADATA_ONLY")
        self.assertFalse(r["runnable"])
        self.assertEqual(r["acquisition_policy"],"NEVER")

    def test_date_provenance_and_full_config_metadata_digest(self):
        p=self.make_model(self.root/"model")
        a=register_local(p)
        self.assertEqual(a["source"],"LOCAL")
        self.assertIsNone(a["dates"]["release_date"])
        self.assertEqual(a["availability"],"LOCAL_UNVERIFIED")
        config=json.loads((p/"config.json").read_text())
        config["hidden_size"]=128
        (p/"config.json").write_text(json.dumps(config))
        self.assertNotEqual(a["registry_digest"],register_local(p)["registry_digest"])
        r=hub_metadata("owner/model",provider=lambda *a,**kw:SimpleNamespace(
            sha="a"*40,last_modified="2026-10-01",created_at="2024-01-01",
            card_data=SimpleNamespace(license="apache-2.0")))
        self.assertEqual(r["dates"]["hub_updated_at"],"2026-10-01")
        self.assertIsNone(r["dates"]["release_date"])
        self.assertEqual(r["license"],"apache-2.0")
        self.assertEqual(r["availability"],"REMOTE_METADATA_ONLY")

    def test_metadata_failure_no_fallback(self):
        calls=[]
        def provider(*args,**kwargs):
            calls.append(args)
            raise ConnectionError("offline")
        r=hub_metadata("owner/model",provider=provider)
        self.assertEqual(len(calls),1)
        self.assertEqual(r["state"],"UNAVAILABLE")
        self.assertFalse(r["runnable"])
