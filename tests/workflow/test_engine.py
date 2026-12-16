import unittest
from dataclasses import replace
from xmodel_ext.contracts import (RecipeDefinition,ModelRef,DatasetManifest,EvaluationProtocol,
                                  EvaluationReport,canonical,loads,digest,teacher_assisted_lora)
from xmodel_ext.workflow.engine import Value,StageResult,run_graph
H="a"*64
B="b"*64
C="c"*64

class EngineTests(unittest.TestCase):
    def setUp(self):
        raw=loads(teacher_assisted_lora().canonical_json)
        raw["stages"]=[raw["stages"][0]]
        raw["inputs"]={k:v for k,v in raw["inputs"].items() if k in {"student","dev","evaluation_protocol"}}
        raw["parameters"]={"max_new_tokens":raw["parameters"]["max_new_tokens"]}
        self.recipe=RecipeDefinition.from_json(canonical(raw).decode())
        self.records={"student":ModelRef("fixture",H,B,"student"),
                      "dev":DatasetManifest(C,"DEV_SELECTION","DEV_SELECTION_EVAL_ONLY","engineering_fixture"),
                      "evaluation_protocol":EvaluationProtocol(H,"DEV_SELECTION")}
        self.plan=self.recipe.build_plan("project","engineering_fixture",self.records,
                  {"evaluation.generate_score":"native-test-v1"},{"max_new_tokens":3})
        self.inputs={k:Value(v) for k,v in self.records.items()}
        self.persisted=[]
    def handler(self,sid,values,params):
        self.assertEqual(sid,"baseline")
        self.assertEqual(params,{"max_new_tokens":3})
        r=EvaluationReport("engineering_fixture","DEV_SELECTION",H,H,C,B)
        return StageResult({"report":Value(r)},{"scope":"engine unit contract only"})
    def persist(self,*args):
        self.persisted.append(args)
        return digest({"stage":args[0],"input":args[1],"outputs":args[4]})
    def execute(self,**kw):
        args=dict(check=lambda:None,persist=self.persist)
        args.update(kw)
        return run_graph(self.recipe,self.plan,self.inputs,{"evaluation.generate_score":self.handler},**args)
    def test_dispatch_exact_plan_and_outputs(self):
        r=self.execute()
        self.assertEqual(list(r),["baseline"])
        self.assertEqual(len(self.persisted),1)
        self.assertEqual(self.persisted[0][2],"native-test-v1")
    def test_wrong_input_identity_before_handler(self):
        self.inputs["student"]=Value(replace(self.records["student"],content_digest=B))
        with self.assertRaises(ValueError):self.execute()
        self.assertEqual(self.persisted,[])
    def test_cancel_before_durable_receipt(self):
        calls=[]
        def check():
            calls.append(True)
            if len(calls)==2:raise RuntimeError("cancel")
        with self.assertRaises(RuntimeError):self.execute(check=check)
        self.assertEqual(self.persisted,[])
