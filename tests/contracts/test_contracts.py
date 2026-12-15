import json
import unittest
from dataclasses import FrozenInstanceError
from xmodel_ext.contracts import *

class Contracts(unittest.TestCase):
    def setUp(self):
        self.recipe=teacher_assisted_lora()
        self.raw=json.loads(self.recipe.canonical_json)
    def parse(self):
        return RecipeDefinition.from_json(json.dumps(self.raw))
    def test_builtin(self):
        self.assertEqual(len(self.recipe.order),11)
        self.assertLess(self.recipe.order.index("teacher_qualify"),self.recipe.order.index("generate"))
        self.assertEqual(self.recipe.resolve_parameters({"max_steps":4,"max_new_tokens":32})["rank"],8)
    def test_clone(self):
        clone=self.recipe.clone("1.1.1",{"rank":16})
        self.assertNotEqual(clone.identity,self.recipe.identity)
        self.assertEqual(clone.resolve_parameters({"max_steps":4,"max_new_tokens":16})["rank"],16)
    def test_second_composition(self):
        self.raw["stages"]=[s for s in self.raw["stages"] if s["id"]=="baseline"]
        self.raw["inputs"]={k:v for k,v in self.raw["inputs"].items() if k in {"student","dev","evaluation_protocol"}}
        self.raw["parameters"]={"max_new_tokens":self.raw["parameters"]["max_new_tokens"]}
        self.raw["recipe_id"]="dev-evaluate"
        self.assertEqual(self.parse().order,("baseline",))
    def test_cycle(self):
        # A type-compatible cycle through artifact and comparison outputs.
        self.raw["stages"][0]["inputs"]["model"]="stage.export.artifact"
        with self.assertRaises(ValueError): self.parse()
    def test_missing_stage(self):
        self.raw["stages"][0]["inputs"]["model"]="stage.absent.artifact"
        with self.assertRaises(ValueError): self.parse()
    def test_missing_output(self):
        self.raw["stages"][0]["inputs"]["model"]="stage.export.missing"
        with self.assertRaises(ValueError): self.parse()
    def test_unknown_capability(self):
        self.raw["stages"][0]["capability"]="shell.run"
        with self.assertRaises(ValueError): self.parse()
    def test_role(self):
        self.raw["stages"][0]["inputs"]["data"]="input.fit"
        with self.assertRaises(ValueError): self.parse()
    def test_view(self):
        self.raw["stages"][3]["input_view"]={}
        with self.assertRaises(ValueError): self.parse()
    def test_type(self):
        self.raw["stages"][0]["inputs"]["model"]="input.dev"
        with self.assertRaises(ValueError): self.parse()
    def test_invalid_parameter(self):
        for bad in (0,True,"8",65):
            with self.assertRaises(ValueError):
                self.recipe.resolve_parameters({"rank":bad,"max_steps":4,"max_new_tokens":32})
        with self.assertRaises(ValueError):
            self.recipe.resolve_parameters({"max_steps":4,"max_new_tokens":32,"command":"x"})
        self.raw["parameters"]["rank"]["maximum"]=1000
        with self.assertRaises(ValueError):
            self.parse().resolve_parameters({"rank":100,"max_steps":4,"max_new_tokens":32})
    def test_script(self):
        self.raw["stages"][0]["script"]="python x.py"
        with self.assertRaises(ValueError): self.parse()
    def test_duplicate(self):
        self.raw["stages"].append(self.raw["stages"][0])
        with self.assertRaises(ValueError): self.parse()
        with self.assertRaises(ValueError): RecipeDefinition.from_json('{"x":1,"x":2}')
    def test_nonfinite(self):
        with self.assertRaises(ValueError): RecipeDefinition.from_json('{"x":NaN}')
    def test_immutable_plan(self):
        h="a"*64
        a=RunSpec.create("project","engineering_fixture",self.recipe.identity,{"student":h},{"evaluation":"v1"},{"max_steps":4})
        b=RunSpec.create("project","engineering_fixture",self.recipe.identity,{"student":h},{"evaluation":"v2"},{"max_steps":4})
        self.assertNotEqual(a.identity,b.identity)
        with self.assertRaises(FrozenInstanceError): a.project_id="other"
        rec=StageReceipt(a.identity,"engineering_fixture","baseline",h,"v1",(),(h,),"COMPLETE")
        self.assertTrue(rec.matches_plan(a))
        self.assertFalse(rec.matches_plan(b))
    def test_namespace(self):
        h="a"*64
        a=SelectionReceipt("engineering_fixture",h,h,h,h,h)
        b=SelectionReceipt("application",h,h,h,h,h)
        r=TeacherQualificationReceipt(a,h,True)
        with self.assertRaises(ValueError): r.require_for(b)
        with self.assertRaises(ValueError): TeacherQualificationReceipt(a,h,False).require_for(a)
        with self.assertRaises(ValueError): DatasetManifest(h,"FIT","DEV_SELECTION_EVAL_ONLY","application")
    def test_registry(self):
        r=effective_registry()
        self.assertTrue(all(not v["runnable"] for v in r["capabilities"].values()))
        self.assertEqual(r["sources"]["csv"],"DISABLED")
        with self.assertRaises(ValueError): AdapterSupport("training.lora_sft",state="VERIFIED")

    def test_typed_plan(self):
        h="a"*64
        inputs={"teacher":ModelRef("t",h,h,"teacher"),"student":ModelRef("s",h,h,"student"),
                "fit":DatasetManifest(h,"FIT","FIT_SOURCE_MANIFEST","engineering_fixture"),
                "dev":DatasetManifest(h,"DEV_SELECTION","DEV_SELECTION_EVAL_ONLY","engineering_fixture"),
                "evaluation_protocol":EvaluationProtocol(h,"DEV_SELECTION"),
                "selection":SelectionReceipt("engineering_fixture",h,h,h,h,h)}
        adapters={k:"1" for k in CAPABILITIES}
        args={"max_steps":4,"max_new_tokens":16}
        plan=self.recipe.build_plan("p","engineering_fixture",inputs,adapters,args)
        with self.assertRaises(ValueError):
            self.recipe.build_plan("p","application",inputs,adapters,args)
        with self.assertRaises(ValueError):
            self.recipe.build_plan("p","engineering_fixture",inputs,{},args)
        invalid=dict(inputs,selection=SelectionReceipt("engineering_fixture","b"*64,h,h,h,h))
        with self.assertRaises(ValueError):
            self.recipe.build_plan("p","engineering_fixture",invalid,adapters,args)
        rec=StageReceipt(plan.identity,plan.namespace,"baseline",h,"1",(),(h,),"COMPLETE")
        self.assertTrue(rec.matches_stage(plan,"baseline",h,"1",()))
        self.assertFalse(rec.matches_stage(plan,"baseline",h,"2",()))
        self.assertFalse(rec.matches_stage(plan,"baseline",h,"1",(h,)))
        self.assertEqual(len(rec.identity),64)
    def test_wrong_port_shape(self):
        self.raw["inputs"]["student"]["role"]=[]
        with self.assertRaises(ValueError): self.parse()
    def test_mismatched_budget(self):
        m=next(s for s in self.raw["stages"] if s["id"]=="match").copy()
        m["id"]="match2"
        self.raw["stages"].append(m)
        next(s for s in self.raw["stages"] if s["id"]=="teacher_sft")["inputs"]["budget"]="stage.match2.budget"
        with self.assertRaises(ValueError): self.parse()
