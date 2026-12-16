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
        adapters={stage["capability"]:"1" for stage in json.loads(self.recipe.canonical_json)["stages"]}
        args={"max_steps":4,"max_new_tokens":16}
        plan=self.recipe.build_plan("p","engineering_fixture",inputs,adapters,args)
        with self.assertRaises(ValueError):
            self.recipe.build_plan("p","engineering_fixture",inputs,{**adapters,"pruning.depth_recovery":"1"},args)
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


class LineageRepair(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(teacher_assisted_lora().canonical_json)
        h, t = "a" * 64, "b" * 64
        self.inputs = {
            "teacher": ModelRef("t", t, h, "teacher"),
            "student": ModelRef("s", h, h, "student"),
            "fit": DatasetManifest(h, "FIT", "FIT_SOURCE_MANIFEST", "engineering_fixture"),
            "dev": DatasetManifest(h, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", "engineering_fixture"),
            "evaluation_protocol": EvaluationProtocol(h, "DEV_SELECTION"),
            "selection": SelectionReceipt("engineering_fixture", t, h, h, h, h),
        }
        self.adapters = {stage["capability"]: "1" for stage in self.raw["stages"]}
        self.args = {"max_steps": 4, "max_new_tokens": 16}

    def stage(self, sid):
        return next(s for s in self.raw["stages"] if s["id"] == sid)

    def parse(self):
        return RecipeDefinition.from_json(json.dumps(self.raw))

    def plan(self):
        return self.parse().build_plan("p", "engineering_fixture", self.inputs, self.adapters, self.args)

    def rename_all(self):
        inputs = {k: "external_" + k for k in self.raw["inputs"]}
        stages = {s["id"]: "node_" + s["id"] for s in self.raw["stages"]}
        self.raw["inputs"] = {inputs[k]: v for k, v in self.raw["inputs"].items()}
        self.inputs = {inputs[k]: v for k, v in self.inputs.items()}
        for s in self.raw["stages"]:
            s["id"] = stages[s["id"]]
            for k, ref in s["inputs"].items():
                p = ref.split(".")
                p[1] = (inputs if p[0] == "input" else stages)[p[1]]
                s["inputs"][k] = ".".join(p)

    def test_renamed_valid_graph_and_selection(self):
        self.rename_all()
        self.assertEqual(len(self.parse().order), 11)
        self.assertEqual(len(self.plan().identity), 64)

    def test_renamed_mismatched_selection(self):
        self.rename_all()
        s = self.inputs["external_selection"]
        self.inputs["external_selection"] = SelectionReceipt(
            s.namespace, "c"*64, s.student_digest, s.protocol_digest, s.route_digest, s.dev_manifest_digest)
        with self.assertRaisesRegex(ValueError, "selection identity mismatch"):
            self.plan()

    def test_multiple_qualification_inputs_validate_selected_edge(self):
        self.raw["inputs"]["alternative_selection"] = {"type": "SelectionReceipt"}
        s = self.inputs["selection"]
        self.inputs["alternative_selection"] = SelectionReceipt(
            s.namespace, "c"*64, s.student_digest, s.protocol_digest, s.route_digest, s.dev_manifest_digest)
        self.stage("teacher_qualify")["inputs"]["selection"] = "input.alternative_selection"
        with self.assertRaisesRegex(ValueError, "selection identity mismatch"):
            self.plan()

    def test_wrong_generation_teacher(self):
        self.raw["inputs"]["other_teacher"] = {"type":"ModelRef", "role":"teacher"}
        self.stage("generate")["inputs"]["teacher"] = "input.other_teacher"
        with self.assertRaisesRegex(ValueError, "generation teacher differs"):
            self.parse()

    def test_qualification_wrong_model_role(self):
        self.stage("teacher_qualify")["inputs"]["teacher"] = "stage.baseline.report"
        with self.assertRaises(ValueError):
            self.parse()

    def test_duplicate_training_arm(self):
        self.stage("compare")["inputs"]["candidate_training"] = "stage.reference_sft.receipt"
        with self.assertRaisesRegex(ValueError, "distinct training arms"):
            self.parse()

    def test_swapped_training_arms(self):
        c = self.stage("compare")["inputs"]
        c["reference_training"], c["candidate_training"] = c["candidate_training"], c["reference_training"]
        with self.assertRaisesRegex(ValueError, "correct FIT views"):
            self.parse()

    def test_swapped_score_lineage(self):
        c = self.stage("compare")["inputs"]
        c["reference"], c["candidate"] = c["candidate"], c["reference"]
        with self.assertRaisesRegex(ValueError, "score-to-training lineage"):
            self.parse()

    def test_unrelated_score_lineage(self):
        self.stage("compare")["inputs"]["candidate"] = "stage.baseline.report"
        with self.assertRaisesRegex(ValueError, "score-to-training lineage"):
            self.parse()

    def add_second_match(self):
        m = self.stage("match").copy()
        m["id"] = "match2"
        self.raw["stages"].append(m)

    def test_unrelated_comparison_budget(self):
        self.add_second_match()
        self.stage("compare")["inputs"]["budget"] = "stage.match2.budget"
        with self.assertRaisesRegex(ValueError, "same matched budget"):
            self.parse()

    def test_split_matched_budgets(self):
        self.add_second_match()
        self.stage("teacher_sft")["inputs"]["budget"] = "stage.match2.budget"
        self.stage("teacher_sft")["inputs"]["data"] = "stage.match2.teacher"
        with self.assertRaisesRegex(ValueError, "same matched budget"):
            self.parse()

    def test_mismatched_resolved_training_controls(self):
        self.raw["parameters"]["other_rank"] = {"type":"integer", "default":16}
        self.stage("teacher_sft")["parameters"]["rank"] = "param.other_rank"
        with self.assertRaisesRegex(ValueError, "mismatched resolved controls"):
            self.plan()
        self.args["other_rank"] = 8
        self.assertEqual(len(self.plan().identity), 64)

    def test_mismatched_resolved_evaluation_controls(self):
        self.raw["parameters"]["other_tokens"] = {"type":"integer", "default":32}
        self.stage("score_teacher")["parameters"]["max_new_tokens"] = "param.other_tokens"
        with self.assertRaisesRegex(ValueError, "mismatched resolved controls"):
            self.plan()

    def test_mismatched_eval_protocol(self):
        self.raw["inputs"]["other_protocol"] = {"type":"EvaluationProtocol"}
        self.stage("score_teacher")["inputs"]["protocol"] = "input.other_protocol"
        with self.assertRaisesRegex(ValueError, "mismatched evaluation manifest/protocol"):
            self.parse()

    def test_mismatched_comparison_student(self):
        self.raw["inputs"]["other_student"] = {"type":"ModelRef", "role":"student"}
        self.stage("teacher_sft")["inputs"]["student"] = "input.other_student"
        with self.assertRaisesRegex(ValueError, "comparison student/base mismatch"):
            self.parse()
