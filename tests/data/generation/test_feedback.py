import json,unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from xmodel_ext.data.generation.builder import DatasetBuilder
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
from xmodel_ext.data.quality import read_fit

class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.builder=DatasetBuilder(self.root/"db.sqlite")
        self.calls=[];self.responses=[]
        def send(key,body,timeout):
            self.calls.append(body);return {"id":"resp-"+str(len(self.calls)),"model":"deepseek-flash","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":self.responses.pop(0)}}]}
        self.adapter=DeepSeekAdapter(api_key="controlled-only",allow_remote=True,send=send)
    def plan(self,existing=None,**options):
        return self.builder.plan_demand("p","travel","test","translation","sft",[dict(id="core",description="common",direction="zh-my",target_groups=3)],3,3,1024,self.adapter,existing,**options)["plan_id"]
    def run_batch(self,p):
        return self.builder.advance("p",p,0,self.adapter,approved=True,remote_configured=True)
    def feedback(self,p,**options):
        return self.builder.refill("p",p,self.adapter,self.root/"assets",**options)
    def test_multiple_rounds_quality_and_replay(self):
        p=self.plan()
        with self.assertRaises(ValueError):self.feedback(p)
        self.responses=[json.dumps([dict(source="医院",target="ဆေးရုံ"),dict(source="车站",target="ဘူတာ"),dict(source="wrong language",target="wrong language")])]
        self.assertEqual(self.run_batch(p)["accepted"],3)
        f=self.feedback(p,budget=2)
        self.assertEqual(f["state"],"NEXT_PLAN_READY");self.assertEqual(f["accepted_rows"],2);self.assertEqual(f["remaining_gap"],1)
        child=f["next_plan_id"];self.assertEqual(f["next_plan"]["spec"]["count"],1)
        self.assertEqual(len(self.calls),1)
        self.builder=DatasetBuilder(self.root/"db.sqlite")
        self.assertEqual(self.feedback(p,budget=2)["next_plan_id"],child)
        with self.assertRaises(ValueError):self.feedback(p,budget=1)
        self.responses=[json.dumps([dict(source="wrong language",target="new answer")])]
        self.assertEqual(self.run_batch(child)["accepted"],0)
        f2=self.feedback(child,budget=2)
        self.assertEqual(f2["accepted_rows"],2);self.assertEqual(f2["remaining_gap"],1)
        self.assertEqual(f2["failed_batches"],1)
        self.responses=[json.dumps([dict(source="机场",target="လေဆိပ်")])]
        third=f2["next_plan_id"];self.run_batch(third)
        f3=self.feedback(third,budget=2)
        self.assertEqual(f3["state"],"TARGET_MET");self.assertIsNone(f3["next_plan"])
        self.assertEqual(f3["completed_rounds"],3);self.assertEqual(f3["accepted_rows"],3)
        self.assertEqual(len(read_fit(f3["screened_path"])[0]),3)
        self.run_batch(third);self.assertEqual(len(self.calls),3)
        self.assertEqual(self.feedback(third,budget=2)["feedback_id"],f3["feedback_id"])
    def test_root_existing_binding(self):
        pth=self.root/"existing.jsonl";pth.write_text(json.dumps(dict(id="e",group="e",role="FIT",origin="fixture",direction="zh-my",source="医院",target="ဆေးရုံ",factory_stratum="core"))+"\n")
        p=self.plan(pth)
        self.responses=[json.dumps([dict(source="车站",target="ဘူတာ"),dict(source="机场",target="လေဆိပ်")])]
        self.run_batch(p)
        with self.assertRaises(ValueError):self.feedback(p)
        self.assertEqual(self.feedback(p,existing=pth)["state"],"TARGET_MET")
        pth.write_text("changed")
        with self.assertRaises(ValueError):self.feedback(p,existing=pth)
    def test_context_reused_and_redacted(self):
        doc=self.root/"ref.md";doc.write_text("GROUNDING_FACT hospital registration")
        p=self.plan(methods=["grounded","hard_cases"],knowledge_path=doc,knowledge_query="hospital",include_context=True)
        self.responses=["bad JSON"]
        self.run_batch(p)
        f=self.feedback(p,budget=1)
        self.assertEqual(f["cumulative_rows"],0);self.assertIsNone(f["quality_report"])
        self.assertNotIn("GROUNDING_FACT",json.dumps(f["next_plan"]))
        self.assertNotIn("method_contexts",f["next_plan"]["spec"])
        doc.unlink()
        self.responses=[json.dumps([dict(source="医院",target="ဆေးရုံ")])]
        self.run_batch(f["next_plan_id"])
        self.assertIn("GROUNDING_FACT",self.calls[-1]["messages"][0]["content"])
    def test_truncated_scan_stops(self):
        from unittest.mock import patch
        p=self.plan()
        self.responses=[json.dumps([dict(source="请在医院窗口登记后领取预约号码并等待叫号",target="ဆေးရုံ"),dict(source="车站",target="ဘူတာ"),dict(source="机场",target="လေဆိပ်")])]
        self.run_batch(p)
        with patch("xmodel_ext.data.quality.MAX_INDEX_TERMS",1):f=self.feedback(p)
        self.assertEqual(f["state"],"REVIEW_REQUIRED");self.assertIsNone(f["next_plan"])
        self.assertEqual(len(self.calls),1)
if __name__=="__main__":unittest.main()
