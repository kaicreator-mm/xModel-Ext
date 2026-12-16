import json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.generation.builder import DatasetBuilder
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
from xmodel_ext.data.generation.iteration import feedback,commit,committed_feedback

class IterationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.b=DatasetBuilder(self.root/"db.sqlite");self.calls=[];self.responses=[]
        def send(key,body,timeout):
            self.calls.append(body);return {"id":str(len(self.calls)),"model":"deepseek-flash","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":self.responses.pop(0)}}]}
        self.a=DeepSeekAdapter(api_key="controlled",allow_remote=True,send=send)
    def plan(self,target=3,existing=None):
        strata=[dict(id="core",description="common",direction="zh-my",target_groups=target)]
        return self.b.plan_demand("p","travel","brief","translation","sft",strata,2,2,512,self.a,existing)["plan_id"]
    def advance(self,p,rows):
        self.responses.append(json.dumps(rows))
        return self.b.advance("p",p,0,self.a,approved=True,remote_configured=True)
    def preview(self,p,**opts):return feedback(self.b,"p",p,self.a,**opts)
    def commit(self,p,r,**opts):return commit(self.b,"p",p,self.a,self.root/"out",expected_feedback=r["feedback_id"],**opts)
    def test_multiround_with_quality_and_replay(self):
        p=self.plan()
        with self.assertRaises(ValueError):self.preview(p)
        self.advance(p,[{"source":"医院","target":"ဆေးရုံ"},{"source":"english noise","target":"english noise"}])
        r=self.preview(p,budget=2);self.assertEqual(r["remaining_gap"],2);self.assertEqual(r["effective_rows"],1)
        c=self.commit(p,r,budget=2);child=c["next_plan_id"];self.assertEqual(len(self.calls),1)
        self.b=DatasetBuilder(self.root/"db.sqlite")
        self.assertEqual(self.commit(p,r,budget=2),c)
        self.assertTrue(self.preview(p)["committed"])
        self.advance(child,[{"source":"车站","target":"ဘူတာ"},{"source":"机场","target":"လေဆိပ်"}])
        end=self.preview(child);self.assertEqual(end["state"],"TARGET_MET");self.assertEqual(end["effective_rows"],3)
        final=self.commit(child,end);self.assertIsNone(final["next_plan_id"])
        self.assertEqual(len(Path(final["candidate_path"]).read_text().splitlines()),3)
        self.b.advance("p",child,0,self.a,approved=True,remote_configured=True);self.assertEqual(len(self.calls),2)
    def test_no_progress_requires_explicit_retry(self):
        p=self.plan(1);self.responses.append("malformed")
        self.b.advance("p",p,0,self.a,approved=True,remote_configured=True)
        r=self.preview(p);self.assertEqual(r["state"],"RETRY_REQUIRED")
        with self.assertRaises(ValueError):self.commit(p,r)
        child=self.commit(p,r,retry=True)["next_plan_id"];self.assertNotEqual(p,child)
        self.assertEqual(len(self.calls),1)
    def test_manual_repair_stop_and_recovery(self):
        p=self.plan(3);self.advance(p,[{"source":"医院","target":"ဆေးရုံ"},{"source":"english noise","target":"english noise"}])
        r=self.preview(p)
        repair=[{"row":1,"changes":{"source":"车站","target":"ဘူတာ"}}]
        with self.assertRaises(ValueError):self.preview(p,repairs=repair)
        opts=dict(repairs=repair,expected_source=r["quality"]["source_sha256"])
        fixed=self.preview(p,**opts);self.assertEqual(fixed["effective_rows"],2)
        saved=self.commit(p,fixed,stop=True,**opts)
        self.assertEqual(saved["state"],"STOPPED");self.assertIsNone(saved["next_plan_id"])
        self.assertEqual(saved["remaining_gap"],1)
        recovered=committed_feedback(self.b,"p",p,self.root/"out")
        self.assertEqual(recovered,saved)
        self.assertEqual(self.commit(p,fixed),saved)
        self.assertEqual(len(self.calls),1)
    def test_original_baseline_and_source_binding(self):
        f=self.root/"fit.jsonl";row=dict(id="old",group="old",role="FIT",origin="fixture",direction="zh-my",source="医院",target="ဆေးရုံ",factory_stratum="core")
        f.write_text(json.dumps(row)+"\n");p=self.plan(2,f)
        self.advance(p,[{"source":"车站","target":"ဘူတာ"}])
        with self.assertRaises(ValueError):self.preview(p)
        r=self.preview(p,existing=f);self.assertEqual(r["remaining_gap"],0)
        row["target"]="ဆေးခန်း";f.write_text(json.dumps(row)+"\n")
        with self.assertRaises(ValueError):self.commit(p,r,existing=f)
    def test_quality_conflict_excluded_and_retry_does_not_reproduce(self):
        p=self.plan(2);self.advance(p,[{"source":"医院","target":"ဆေးရုံ"},{"source":"english noise","target":"english noise"}])
        r=self.preview(p);child=self.commit(p,r)["next_plan_id"]
        out=self.advance(child,[{"source":"english noise","target":"new answer"}])
        self.assertEqual(out["accepted"],0)
        self.assertEqual(self.preview(child)["remaining_gap"],1)
if __name__=="__main__":unittest.main()
