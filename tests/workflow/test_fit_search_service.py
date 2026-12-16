"""Native service search without model runtime or external dependencies."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from xmodel_ext.workflow import ApplicationService

class FitSearchServiceTests(TestCase):
    def test_explicit_project_and_asset_scope(self):
        with TemporaryDirectory() as d:
            root=Path(d);assets=root/"assets";assets.mkdir()
            svc=ApplicationService(root/"state",approved_roots=[assets])
            pid=svc.create_project("search","translation")["id"]
            row=dict(id="1",group="g",role="FIT",direction="zh-my",source="医院",target="ဆေးရုံ",origin="synthetic_fixture")
            f=assets/"fit.jsonl"
            f.write_text(json.dumps(row)+"\n",encoding="utf-8")
            r=svc.data_search(pid,str(f),"医院","zh-my")
            self.assertEqual(r["results"][0]["id"],"1")
            self.assertFalse(r["training_authorized"])
            self.assertEqual(svc.data_search(pid,str(f),"医院","zh-my",exclude_group="g")["results"],[])
            outside=root/"outside.jsonl";outside.write_text(f.read_text(),encoding="utf-8")
            with self.assertRaises(ValueError):svc.data_search(pid,str(outside),"医院","zh-my")
            with self.assertRaises(KeyError):svc.data_search("unknown",str(f),"医院","zh-my")
            row["role"]="DEV_SELECTION";f.write_text(json.dumps(row)+"\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"FIT-only"):svc.data_search(pid,str(f),"医院","zh-my")
            self.assertFalse(svc.store.busy())

if __name__=="__main__":main()
