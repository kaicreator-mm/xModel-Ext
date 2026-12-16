import hashlib,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.quality import assess,read_fit,save_screened
from xmodel_ext.data.intake import candidate_asset

def row(i,source,target,**extra):
    return dict(id=str(i),group="g"+str(i),role="FIT",origin="fixture",direction="zh-my",source=source,target=target,factory_stratum="core",**extra)
def report(rows,**kwargs):
    sha=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return assess(rows,"translation",source_sha256=sha,**kwargs)

class QualityTests(unittest.TestCase):
    def test_exact_duplicate_conflict_and_noise(self):
        rows=[row(1," 医院 ","ဆေးရုံ"),row(2,"医院","ဆေးရုံ"),row(3,"车站","ဘူတာ"),row(4,"车站","ဆိပ်ကမ်း"),row(5,"","က"),row(6,"aaaaaaaaaaaa","က")]
        r,clean=report(rows)
        self.assertEqual((r["accepted"],r["review"],r["rejected"]),(1,3,2))
        self.assertEqual(r["reason_counts"]["CONFLICTING_SUPERVISION"],2)
        self.assertEqual(r["reason_counts"]["EXACT_DUPLICATE"],1)
        self.assertEqual(r["normalized"],1)
        self.assertEqual(clean[0]["source"],"医院")
        self.assertEqual(r["coverage"][0]["accepted_groups"],1)
        self.assertEqual(r["semantic_quality"],"NOT_EVALUATED")
    def test_near_differs_not_deleted_and_short(self):
        rows=[row(1,"请在医院窗口登记后领取预约号码并等待叫号","ဆေးရုံ"),row(2,"请在医院窗口登记后领取预约号码并等待叫号。","ဆေးခန်း"),row(3,"是","ဟုတ်"),row(4,"否","မဟုတ်")]
        r,_=report(rows,near_threshold=.85)
        self.assertEqual(r["reason_counts"]["NEAR_INPUT_MATCH"],2)
        self.assertEqual(r["rejected"],0)
        self.assertEqual(r["review"],2)
        self.assertEqual(r["accepted"],2)
    def test_instruction_repair_and_immutable_save(self):
        rows=[dict(id="1",group="g",role="FIT",origin="fixture",instruction="Answer",input="",output="")]
        sha="a"*64
        r,_=assess(rows,"instruction",source_sha256=sha)
        self.assertEqual(r["rejected"],1)
        fixed,clean=assess(rows,"instruction",source_sha256=sha,repairs=[{"row":0,"changes":{"output":"Example"}}])
        self.assertEqual(fixed["accepted"],1)
        self.assertEqual(clean[0]["origin"],"manual_quality_repair_candidate")
        self.assertEqual(rows[0]["output"],"")
        with TemporaryDirectory() as td:
            with self.assertRaises(ValueError):save_screened(fixed,clean,td,r["report_id"])
            saved=save_screened(fixed,clean,td,fixed["report_id"])
            self.assertEqual(candidate_asset(saved["candidate_path"]),Path(saved["candidate_path"]))
            self.assertEqual(saved,save_screened(fixed,clean,td,fixed["report_id"]))
    def test_role_and_identity(self):
        r=row(1,"a","b");r["role"]="RETENTION"
        with self.assertRaises(ValueError):report([r])
        with self.assertRaises(ValueError):report([row(1,"a","b")],repairs=[{"row":0,"changes":{"role":"FIT"}}])
        a,b=report([row(1,"a","b"),row(1,"c","d")])
        self.assertEqual(a["rejected"],2)
        self.assertEqual(b,[])
    def test_bounded_near_index(self):
        from unittest.mock import patch
        rows=[row(1,"请在医院窗口登记后领取预约号码并等待叫号","ဆေးရုံ"),row(2,"请在医院窗口登记后领取预约号码并等待叫号。","ဆေးခန်း")]
        with patch("xmodel_ext.data.quality.MAX_INDEX_TERMS",1):
            r,_=report(rows)
        self.assertTrue(r["near_scan_truncated"])
        self.assertEqual(r["near_comparisons"],0)
    def test_language_review_and_policy(self):
        rows=[row(1,"long English source","another English target")]
        a,_=report(rows);self.assertEqual(a["review"],1)
        b,_=report(rows,check_language=False);self.assertEqual(b["accepted"],1)
        self.assertNotEqual(a["report_id"],b["report_id"])
if __name__=="__main__":unittest.main()
