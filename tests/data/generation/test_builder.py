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
    def test_inflight_never_replayed(self):
        p=self.plan()["plan_id"]
        with self.builder._db() as db:db.execute("UPDATE batches SET state='IN_FLIGHT' WHERE plan=? AND idx=0",(p,))
        self.assertIsNone(self.run_batch(p,0)["next_batch"])
        with self.assertRaises(ValueError):self.run_batch(p,1)
        self.assertEqual(self.calls,[])
if __name__=="__main__":unittest.main()
