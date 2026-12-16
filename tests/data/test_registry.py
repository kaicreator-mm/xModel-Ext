import json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.registry import DatasetRegistry
def row(i,source,target):
    return dict(id=i,group=i,role="FIT",origin="fixture",direction="zh-my",source=source,target=target,factory_stratum="core",provider_receipt_digest="r")
class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.reg=DatasetRegistry(self.root/"db.sqlite",self.root/"data")
    def regrows(self,rows,**opts):
        return self.reg.register("p",rows,name="travel",schema="translation",source={"kind":"LOCAL_FILE","source_sha256":"fixture"},**opts)
    def test_register_reload_diff_export(self):
        a=row("a","医院","ဆေးရုံ");b=row("b","车站","ဘူတာ");v=self.regrows([a],tags=["core"])
        self.assertEqual(v,self.regrows([a],tags=["core"]))
        self.reg=DatasetRegistry(self.root/"db.sqlite",self.root/"data")
        w=self.regrows([a,b],parents=[v["version_id"]])
        self.assertEqual(self.reg.get("p",w["version_id"])["preview"],[a,b])
        self.assertEqual(self.reg.diff("p",v["version_id"],w["version_id"])["counts"],dict(added=1,removed=0,changed=0,unchanged=1))
        full=self.reg.export("p",w["version_id"]);self.assertEqual(full["sha256"],w["content_sha256"])
        cal=self.reg.export("p",w["version_id"],"calibration");self.assertNotIn("target",json.loads(cal["jsonl"].splitlines()[0]))
        training=self.reg.export("p",w["version_id"],"training");self.assertIn("target",json.loads(training["jsonl"].splitlines()[0]))
        self.assertFalse(training["training_authorized"])
        exported=self.root/"export.jsonl";exported.write_text(full["jsonl"])
        restored=self.reg.register_file("p",exported,name="restored",schema="translation")
        self.assertEqual(restored["content_sha256"],w["content_sha256"])
        self.assertEqual(self.reg.get("p",restored["version_id"])["preview"],[a,b])
        self.assertEqual(len(self.reg.list("p")["versions"]),3)
        with self.assertRaises(KeyError):self.reg.get("other",v["version_id"])
    def test_merge_conflicts(self):
        a=row("a","医院","ဆေးရုံ");b=row("b","车站","ဘူတာ")
        v=self.regrows([a]);w=self.regrows([b]);m=self.reg.merge("p",v["version_id"],w["version_id"])
        self.assertEqual(m["summary"]["rows"],2);self.assertEqual(m["parents"],[v["version_id"],w["version_id"]])
        x=self.regrows([{**a,"target":"different"}])
        with self.assertRaises(ValueError):self.reg.merge("p",v["version_id"],x["version_id"])
        d=self.regrows([row("c","医院","ဆေးရုံ")]);merged=self.reg.merge("p",v["version_id"],d["version_id"])
        self.assertEqual(merged["summary"]["rows"],2)
        self.assertEqual(self.reg.export("p",merged["version_id"],"calibration")["rows"],1)
        y=self.regrows([row("c","医院","different")])
        with self.assertRaises(ValueError):self.reg.merge("p",v["version_id"],y["version_id"])
    def test_role_and_drift(self):
        a=row("a","医院","ဆေးရုံ")
        with self.assertRaises(ValueError):self.regrows([{**a,"role":"RETENTION"}])
        v=self.regrows([a]);Path(v["candidate_path"]).write_text("changed")
        with self.assertRaises(ValueError):self.reg.get("p",v["version_id"])
    def test_instruction_file(self):
        p=self.root/"instruction.jsonl";r=dict(id="q",group="q",role="FIT",origin="fixture",instruction="question",input="",output="answer")
        p.write_text(json.dumps(r)+"\n")
        v=self.reg.register_file("p",p,name="docs",schema="instruction")
        self.assertEqual(v["summary"]["rows"],1)
        self.assertNotIn("output",json.loads(self.reg.export("p",v["version_id"],"calibration")["jsonl"]))
if __name__=="__main__":unittest.main()
