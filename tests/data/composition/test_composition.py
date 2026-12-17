import unittest
from xmodel_ext.data.processing import import_rows,derive
from xmodel_ext.data.composition import compose
H="a"*64
def asset(rows,role="FIT"):
    return import_rows("p","engineering_fixture","translation",role,H,
        [dict(id=str(i),group=g,role=role,origin="fixture",direction=d,source=s,target=t)
         for i,(g,d,s,t) in enumerate(rows)])
class CompositionTests(unittest.TestCase):
    def test_weighted_matched_replay(self):
        a=asset([("a","zh-my","医院","ဆေးရုံ"),("a","zh-my","车站","ဘူတာ"),
                 ("b","zh-my","你好","မင်္ဂလာပါ"),("c","zh-my","谢谢","ကျေးဇူး"),
                 ("d","my-zh","ဟုတ်","是"),("e","my-zh","မဟုတ်","否")])
        kw=dict(row_budget=4,seed=9,weights={"zh-my":3,"my-zh":1},check_language=False,
                token_count=lambda s:len(s),tokenizer_digest=H)
        x,y,r=compose([a],**kw)
        self.assertEqual(r["counts"]["zh-my"]["selected"],3)
        self.assertEqual(r["counts"]["my-zh"]["selected"],1)
        self.assertEqual(len(x.rows),len(y.rows));self.assertEqual(len(x.rows),4)
        self.assertEqual(r["candidate_stats"]["token_status"],"CALLER_TOKENIZER")
        self.assertEqual(compose([a],**kw)[2],r)
        for result in (x,y):
            ids={r["id"] for r in result.rows}
            self.assertEqual("0" in ids,"1" in ids)
        self.assertFalse(r["training_authorized"])
    def test_exclusion_and_shortfall(self):
        a=asset([("a","zh-my","医院","ဆေးရုံ"),("a","zh-my","车站","ဘူတာ"),
                 ("b","zh-my","医院","different"),("c","my-zh","ဟုတ်","是")])
        x,y,r=compose([a],row_budget=4,seed=2,check_language=False)
        self.assertEqual(len(x.rows),1);self.assertEqual(len(y.rows),1)
        self.assertEqual(r["counts"]["zh-my"]["shortfall"],2)
        self.assertEqual(r["candidate_stats"]["tokens"],None)
        self.assertEqual(len(r["excluded_families"]),2)
    def test_mixed_family_and_heldout(self):
        a=asset([("a","zh-my","医院","ဆေးရုံ"),("a","my-zh","ဟုတ်","是")])
        x,y,r=compose([a],row_budget=2,seed=1,check_language=False)
        self.assertIsNone(x);self.assertIsNone(y)
        self.assertEqual(r["excluded_families"][0]["reason"],"MIXED_STRATUM")
        held=asset([("b","zh-my","你好","မင်္ဂလာပါ")],"RETENTION")
        with self.assertRaises(ValueError):compose([held],row_budget=1,seed=1)
        with self.assertRaises(ValueError):compose([a],row_budget=1,seed=1,token_count=len)
    def test_mixed_sources_and_family_ancestry(self):
        a=asset([("a","zh-my","医院","ဆေးရုံ"),("b","zh-my","车站","ဘူတာ")])
        child=derive(a,"translation",[{"row":dict(id="new",group="new",role="FIT",origin="fixture",direction="zh-my",source="机场",target="လေဆိပ်"),"parent_ids":["0"]}],operation="expand",operation_receipt=H)
        x,y,r=compose([a,child],row_budget=2,seed=1,check_language=False)
        for result in (x,y):
            ids={r["id"] for r in result.rows}
            self.assertEqual("0" in ids,"new" in ids)
