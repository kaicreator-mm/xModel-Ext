import unittest
from unittest.mock import patch
from xmodel_ext.data.sources import discover

class SourceDiscoveryTests(unittest.TestCase):
    @patch("xmodel_ext.data.sources._fetch")
    def test_hf_metadata(self,fetch):
        fetch.return_value=[
            dict(id="org/dataset",sha="a"*40,private=False,gated=False,tags=["language:zh","language:my","license:cc-by-sa-4.0"],downloads=42),
            dict(id="org/gated",sha="b"*40,private=False,gated="auto",tags=[]),
            dict(id="org/private",private=True)]
        r=discover("huggingface","translation","zh","my")
        self.assertEqual(r["returned"],2)
        a,b=r["results"]
        self.assertEqual(a["language_pair"],"BOTH_TAGGED")
        self.assertEqual(a["revision"],"a"*40)
        self.assertEqual(a["license_tags"],["cc-by-sa-4.0"])
        self.assertIn("access_review",b["import_plan"]["missing"])
        self.assertFalse(a["import_plan"]["download_authorized"])
        self.assertEqual(a["import_plan"]["state"],"METADATA_ONLY")
        self.assertIn("search=translation",fetch.call_args.args[0])
    @patch("xmodel_ext.data.sources._fetch")
    def test_opus_pair_and_license(self,fetch):
        fetch.return_value={"corpora":[dict(corpus="sample",version="v1",source="my",target="zh",preprocessing="moses",alignment_pairs=100,url="https://example.invalid/data"),dict(corpus="other",source="en",target="my",preprocessing="moses")]}
        r=discover("opus")
        self.assertEqual(r["returned"],1)
        c=r["results"][0]
        self.assertEqual(c["pair_count"],100)
        self.assertIn("corpus_license",c["import_plan"]["missing"])
        self.assertNotIn("url",c)
        self.assertFalse(c["import_plan"]["training_authorized"])
    @patch("xmodel_ext.data.sources._fetch")
    def test_invalid_and_empty(self,fetch):
        for args in [("unknown",),("huggingface",""),("opus","","https://x","my")]:
            with self.assertRaises(ValueError):discover(*args)
        fetch.assert_not_called()
        fetch.return_value={"corpora":[]}
        self.assertEqual(discover("opus")["results"],[])
        fetch.return_value={}
        with self.assertRaises(ValueError):discover("opus")
if __name__=="__main__":unittest.main()
