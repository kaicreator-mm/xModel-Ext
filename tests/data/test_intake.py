import unittest,json
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.intake import describe,mapped,convert,candidate_asset
from xmodel_ext.data.knowledge import search_document
class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def test_csv_preview_convert_reuse(self):
        p=self.root/"a.csv";p.write_text("zh,my,scenario,tag\n医院,ဆေးရုံ,a,core\n车站,ဘူတာ,b,core\n错误,,c,hard\n")
        self.assertEqual(describe(p)["rows"],3)
        args=dict(schema="translation",mapping={"source":"zh","target":"my"},direction="zh-my",group_field="scenario",stratum_field="tag")
        r,rows=mapped(p,**args);self.assertEqual(r["accepted"],2);self.assertEqual(len(r["rejected"]),1)
        out=convert(p,self.root/"out",**args,expected_source=r["source_sha256"],expected_mapping=r["mapping_id"])
        self.assertEqual(out,convert(p,self.root/"out",**args,expected_source=r["source_sha256"],expected_mapping=r["mapping_id"]))
        self.assertEqual(json.loads(Path(out["candidate_path"]).read_text().splitlines()[0])["factory_stratum"],"core")
        saved=Path(out["candidate_path"]);self.assertEqual(candidate_asset(saved),saved)
        saved.write_text("changed")
        with self.assertRaises(ValueError):candidate_asset(saved)
        with self.assertRaises(ValueError):convert(p,self.root/"out",**args,expected_source=r["source_sha256"],expected_mapping=r["mapping_id"])
        p.write_text("zh,my\nnew,new\n")
        with self.assertRaises(ValueError):convert(p,self.root/"out",**args,expected_source=r["source_sha256"],expected_mapping=r["mapping_id"])
    def test_json_and_jsonl_instruction(self):
        for suffix in ("json","jsonl"):
            p=self.root/("a."+suffix);row={"q":"How?","a":"Example"}
            p.write_text(json.dumps([row] if suffix=="json" else row))
            r,rows=mapped(p,"instruction",{"instruction":"q","output":"a"})
            self.assertEqual(r["accepted"],1);self.assertEqual(rows[0]["input"],"")
    def test_reject_mixed(self):
        p=self.root/"a.jsonl";p.write_text(json.dumps(dict(role="RETENTION",q="q",a="a")))
        with self.assertRaises(ValueError):describe(p)
    def test_knowledge(self):
        p=self.root/"knowledge.md";p.write_text("unrelated filler "*80+"\n医院挂号流程：携带身份证明，前往服务台登记。")
        r=search_document(p,"医院挂号",limit=1,chunk_chars=200)
        self.assertIn("医院挂号",r["results"][0]["text"])
        self.assertFalse(r["training_authorized"])
    def test_parquet_optional(self):
        try:import pyarrow as pa;import pyarrow.parquet as pq
        except ImportError:self.skipTest("native Parquet backend unavailable")
        p=self.root/"a.parquet";pq.write_table(pa.table({"q":["q"],"a":["a"]}),p)
        self.assertEqual(mapped(p,"instruction",{"instruction":"q","output":"a"})[0]["accepted"],1)
if __name__=="__main__":unittest.main()
