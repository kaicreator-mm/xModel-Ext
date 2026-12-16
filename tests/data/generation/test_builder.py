import json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.generation.builder import DatasetBuilder
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter

class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"build.sqlite"
        self.builder=DatasetBuilder(self.path)
        self.calls=[]
        self.responses=[]
        def send(key,body,timeout):
            self.calls.append(body)
            content=self.responses.pop(0)
            return {"id":"response-"+str(len(self.calls)),"model":"deepseek-flash","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":content}}]}
        self.adapter=DeepSeekAdapter(api_key="controlled-only",allow_remote=True,send=send)
    def plan(self,schema="translation",count=3):
        return self.builder.plan("p","translation","short travel examples",schema,"zh-my" if schema=="translation" else None,count,2,1024,self.adapter)
    def run_batch(self,p,i):
        return self.builder.advance("p",p,i,self.adapter,approved=True,remote_configured=True)
    def test_plan_resume_export(self):
        self.responses=[json.dumps([dict(source="医院",target="ဆေးရုံ"),dict(source="车站",target="ဘူတာ")]),json.dumps([dict(source="医院",target="ဆေးရုံ")])]
        p=self.plan()["plan_id"];self.assertEqual(self.calls,[])
        with self.assertRaises(ValueError):self.builder.advance("p",p,0,self.adapter,approved=False,remote_configured=True)
        with self.assertRaises(ValueError):self.run_batch(p,1)
        self.assertEqual(self.calls,[])
        self.assertEqual(self.run_batch(p,0)["accepted"],2)
        self.builder=DatasetBuilder(self.path)
        self.assertEqual(self.run_batch(p,0)["accepted"],2)
        self.assertEqual(len(self.calls),1)
        r=self.run_batch(p,1)
        self.assertEqual(r["state"],"FINISHED")
        self.assertEqual(r["batches"][1]["state"],"FAILED")
        self.assertEqual(r["accepted"],2)
        e=self.builder.export("p",p)
        rows=[json.loads(x) for x in e["jsonl"].splitlines()]
        self.assertEqual(len(rows),2)
        self.assertTrue(all(x["role"]=="FIT" and x["direction"]=="zh-my" for x in rows))
        self.assertFalse(e["training_authorized"])
        with self.assertRaises(KeyError):self.builder.status("other",p)
    def test_instruction_and_malformed(self):
        p=self.plan("instruction",3)["plan_id"]
        self.responses=['not json',json.dumps([dict(instruction="Summarize",input="",output="Example")])]
        self.assertEqual(self.run_batch(p,0)["batches"][0]["state"],"FAILED")
        self.assertEqual(self.run_batch(p,1)["accepted"],1)
        self.assertEqual(json.loads(self.builder.export("p",p)["jsonl"])["instruction"],"Summarize")
    def test_conflicting_input_and_partial_preview(self):
        p=self.plan(count=2)["plan_id"]
        self.responses=[json.dumps([dict(source="same",target="one"),dict(source="same",target="two")])]
        r=self.run_batch(p,0)
        self.assertEqual(r["accepted"],1)
        self.assertEqual(r["batches"][0]["state"],"PARTIAL")
        self.assertEqual(r["preview"][0]["target"],"one")
        self.assertIn("conflicting supervision",r["batches"][0]["rejected"][0]["reason"])
    def test_demand_reuse_and_gap_window(self):
        existing=Path(self.tmp.name)/"existing.jsonl"
        existing.write_text(json.dumps(dict(id="e1",group="g1",role="FIT",direction="zh-my",source="old",target="ref",factory_stratum="core"))+"\n",encoding="utf-8")
        strata=[dict(id="core",description="common",direction="zh-my",target_groups=3),
                dict(id="hard",description="difficult",direction="my-zh",target_groups=3)]
        r=self.builder.plan_demand("p","travel","brief","translation","sft@1",strata,4,2,1024,self.adapter,existing)
        p=r["plan_id"];self.assertEqual(self.calls,[])
        self.assertEqual([x["planned"] for x in r["coverage"]],[2,2])
        self.assertEqual([x["remaining_gap"] for x in r["coverage"]],[2,3])
        self.assertNotIn("existing_input_digests",r["spec"])
        self.assertTrue(all("old" not in x["prompt"] for x in r["spec"]["batches"]))
        self.responses=[json.dumps([dict(source="new1",target="a"),dict(source="new2",target="b")]),
                        json.dumps([dict(source="new3",target="c"),dict(source="new4",target="d")])]
        r=self.builder.advance_window("p",p,0,2,self.adapter,approved=True,remote_configured=True)
        self.assertEqual([x["remaining_gap"] for x in r["coverage"]],[0,1])
        self.assertEqual(len(self.calls),2)
        self.builder.advance_window("p",p,0,2,self.adapter,approved=True,remote_configured=True)
        self.assertEqual(len(self.calls),2)
        rows=[json.loads(x) for x in self.builder.export("p",p)["jsonl"].splitlines()]
        self.assertEqual([x["direction"] for x in rows],["zh-my","zh-my","my-zh","my-zh"])
        self.assertTrue(all(x["recipe_ref"]=="sft@1" for x in rows))
    def test_demand_duplicate_and_zero_gap(self):
        existing=Path(self.tmp.name)/"existing.jsonl"
        existing.write_text(json.dumps(dict(id="e",group="g",role="FIT",direction="zh-my",source="old",target="ref",factory_stratum="core"))+"\n",encoding="utf-8")
        strata=[dict(id="core",description="common",direction="zh-my",target_groups=1)]
        r=self.builder.plan_demand("p","d","b","translation","sft",strata,2,2,512,self.adapter,existing)
        self.assertEqual(r["state"],"FINISHED");self.assertEqual(r["coverage"][0]["remaining_gap"],0)
        strata[0]["target_groups"]=2
        r=self.builder.plan_demand("p","d","b","translation","sft",strata,2,2,512,self.adapter,existing)
        self.responses=[json.dumps([dict(source="old",target="changed")])]
        r=self.run_batch(r["plan_id"],0)
        self.assertEqual(r["accepted"],0)
        self.assertEqual(r["coverage"][0]["remaining_gap"],1)
    def test_inflight_never_replayed(self):
        p=self.plan()["plan_id"]
        with self.builder._db() as db:db.execute("UPDATE batches SET state='IN_FLIGHT' WHERE plan=? AND idx=0",(p,))
        self.assertIsNone(self.run_batch(p,0)["next_batch"])
        with self.assertRaises(ValueError):self.run_batch(p,1)
        self.assertEqual(self.calls,[])
if __name__=="__main__":unittest.main()
