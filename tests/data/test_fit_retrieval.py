import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from xmodel_ext.data.retrieval import search_fit

class RetrievalTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"fit.jsonl"
        self.rows=[
            dict(id="a",group="g1",role="FIT",direction="zh-my",source="医院急诊入口",target="synthetic a",origin="synthetic_fixture"),
            dict(id="b",group="g1",role="FIT",direction="zh-my",source="医院急诊",target="synthetic b",origin="synthetic_fixture"),
            dict(id="c",group="g2",role="FIT",direction="zh-my",source="公交车站",target="synthetic c",origin="synthetic_fixture"),
            dict(id="d",group="g3",role="FIT",direction="my-zh",source="ဆေးရုံ",target="synthetic d",origin="synthetic_fixture"),
            dict(id="e",group="g4",role="FIT",direction="my-zh",source="ဘူတာရုံ",target="synthetic e",origin="synthetic_fixture")]
        self.write()
    def write(self):
        self.path.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in self.rows),encoding="utf-8")
    def test_chinese_rank_group_and_repeat(self):
        r=search_fit(self.path,"医院急诊","zh-my")
        self.assertEqual(len(r["results"]),1)
        self.assertEqual(r["results"][0]["id"],"b")
        self.assertEqual(r["matched_rows"],2)
        self.assertEqual(r,search_fit(self.path,"医院急诊","zh-my"))
        self.assertFalse(r["training_authorized"])
        self.assertEqual(r["data_admission"],"UNKNOWN")
    def test_burmese_rank_and_direction(self):
        r=search_fit(self.path,"ဆေးရုံ","my-zh")
        self.assertEqual(r["results"][0]["id"],"d")
        self.assertTrue(all(x["direction"]=="my-zh" for x in r["results"]))
        self.assertEqual(search_fit(self.path,"ဆေးရုံ","zh-my")["results"],[])
    def test_exclude_group_and_no_hit(self):
        self.assertEqual(search_fit(self.path,"医院","zh-my",exclude_group="g1")["results"],[])
        self.assertEqual(search_fit(self.path,"苹果","zh-my")["results"],[])
    def test_role_mixing_and_invalid_requests(self):
        self.rows[-1]["role"]="RETENTION";self.write()
        with self.assertRaisesRegex(ValueError,"FIT-only"):search_fit(self.path,"医院","zh-my")
        self.rows.pop();self.write()
        for query,direction,k in [("!!!","zh-my",5),("医院","bad",5),("医院","zh-my",21)]:
            with self.assertRaises(ValueError):search_fit(self.path,query,direction,limit=k)
    def test_digest_changes_when_source_changes(self):
        before=search_fit(self.path,"医院","zh-my")
        self.rows[0]["target"]="changed";self.write()
        after=search_fit(self.path,"医院","zh-my")
        self.assertNotEqual(before["source_digest"],after["source_digest"])
        self.assertNotEqual(before["search_digest"],after["search_digest"])
if __name__=="__main__":main()
