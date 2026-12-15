import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from gguf import GGUFWriter

from xmodel_ext.models.registry import register_local
from xmodel_ext.models.eligibility import probe_local,eligibility,shortlist

class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def hf(self):
        p=self.root/"fixture"
        p.mkdir()
        (p/"config.json").write_text(json.dumps({"architectures":["Fixture"],"hidden_size":4,"num_hidden_layers":1}))
        save_file({"w":np.ones((3,4),dtype=np.float32)},str(p/"model.safetensors"))
        t=Tokenizer(WordLevel({"[UNK]":0,"你好":1,"hello":2},unk_token="[UNK]"))
        t.pre_tokenizer=Whitespace()
        t.save(str(p/"tokenizer.json"))
        return p

    def test_actual_native_probe(self):
        p=self.hf();r=register_local(p);a=probe_local(p,["hello","你好"])
        self.assertEqual(a["stored_elements"],12)
        self.assertEqual(a["probe_files"][0]["state"],"VERIFIED_METADATA")
        self.assertEqual(a["tokenizer"]["vocab_size"],3)
        self.assertEqual(a["tokenizer"]["samples"][0]["tokens"],1)
        self.assertIsNone(a["active_parameters"])
        self.assertEqual(a["native_load"],"NOT_RUN")
        e=eligibility(r,"student",backend="transformers",device="cuda",available_bytes=1000,probe=a)
        self.assertEqual(e["estimated_weight_bytes"],24)
        self.assertEqual(e["state"],"CONDITIONAL")
        self.assertFalse(e["runnable"])

    def test_actual_gguf_native_metadata(self):
        p=self.root/"gguf";p.mkdir()
        w=GGUFWriter(p/"fixture.gguf","llama")
        w.add_tensor("w",np.ones((2,4),dtype=np.float32))
        w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
        r=register_local(p);a=probe_local(p)
        self.assertEqual(a["stored_elements"],8)
        self.assertEqual(a["probe_files"][0]["architecture"],"llama")
        self.assertEqual(eligibility(r,"student",backend="transformers",device="cpu",probe=a)["state"],"INCOMPATIBLE")
        self.assertEqual(eligibility(r,"teacher",backend="llama.cpp",device="cpu",probe=a)["state"],"CONDITIONAL")

    def test_budget_and_v100_bf16(self):
        p=self.hf();r=register_local(p);a=probe_local(p)
        e=eligibility(r,"student",backend="transformers",device="cuda",precision="bf16",
                      compute_capability=(7,0),available_bytes=10,probe=a)
        self.assertIn("BF16_DEVICE_UNSUPPORTED",e["reasons"])
        self.assertIn("ESTIMATED_WEIGHT_BUDGET_EXCEEDED",e["reasons"])

    def test_owner_exclusion_and_probe_mismatch(self):
        p=self.hf();r=register_local(p);a=probe_local(p)
        self.assertTrue(eligibility(r,"student",backend="transformers",device="cpu",excluded_ids=[r["model_id"]])["excluded"])
        with self.assertRaises(ValueError):
            eligibility(r,"student",backend="transformers",device="cpu",probe=dict(a,registry_digest="wrong"))

    def test_unknown_remote_and_release_dates(self):
        a={"model_id":"new","availability":"REMOTE_METADATA_ONLY","dates":{"hub_updated_at":"2026-12-15"}}
        b={"model_id":"dated","availability":"REMOTE_METADATA_ONLY","dates":{"release_date":"2026-10-01"}}
        r=shortlist([a,b],role="teacher",backend="transformers",device="cpu",as_of="2026-12-16")
        self.assertEqual(r[0]["model_id"],"dated")
        self.assertEqual(r[1]["freshness"],"UNKNOWN")
        self.assertTrue(all(x["state"]=="UNKNOWN" and x["domain_quality"] is None for x in r))

    def test_native_cached_snapshot_and_shortlist(self):
        from xmodel_ext.models.registry import discover_hf_cache
        p=self.hf()
        cache=self.root/"hub"; repo=cache/"models--owner--fixture"
        blobs=repo/"blobs"; blobs.mkdir(parents=True)
        snap=repo/"snapshots"/("a"*40);snap.mkdir(parents=True)
        for f in p.iterdir():
            target=blobs/f.name
            f.rename(target)
            (snap/f.name).symlink_to(target)
        record=discover_hf_cache(cache)["records"][0]
        probe=probe_local(snap,["hello"],cache_root=cache)
        self.assertEqual(probe["registry_digest"],record["registry_digest"])
        self.assertEqual(probe["stored_elements"],12)
        self.assertEqual(probe["tokenizer"]["state"],"VERIFIED_METADATA")
        result=shortlist([record],role="student",backend="transformers",device="cpu",
                         as_of="2026-12-16",probes={record["registry_digest"]:probe})
        self.assertEqual(result[0]["state"],"CONDITIONAL")
        with self.assertRaises(ValueError): probe_local(snap,cache_root=p)
