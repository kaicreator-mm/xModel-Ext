import unittest
from dataclasses import replace
from xmodel_ext.contracts import DatasetManifest,MatchedBudgetPlan,TrainingReceipt,digest,record_identity
from xmodel_ext.evaluation.directional import score,protocol_for
from xmodel_ext.evaluation.data_evolution import compare_data_arms
H="a"*64
NS="engineering_fixture"
class DataEvolutionTests(unittest.TestCase):
    def setUp(self):
        self.controls={"seed":7,"max_steps":2,"token_tolerance":0,"update_tolerance":0}
        self.budget=MatchedBudgetPlan(NS,H,"b"*64,"c"*64,"d"*64,"e"*64,digest(self.controls))
        bid=record_identity(self.budget)
        self.r=TrainingReceipt(NS,bid,"d"*64,"b"*64,"1"*64,2,64,7)
        self.c=TrainingReceipt(NS,bid,"d"*64,"c"*64,"2"*64,2,64,7)
    def scores(self,role):
        rows=[dict(id="test",group="group",role=role,direction="zh-my",source="reference-source-private",target="reference-target-private")]
        view="DEV_SELECTION_EVAL_ONLY" if role=="DEV_SELECTION" else "RETENTION_ONLY"
        m=DatasetManifest(digest({"namespace":NS,"role":role,"view":view,"source":H,"rows":rows}),role,view,NS)
        protocol=protocol_for(role,{"fixture":"directional"})
        return tuple(score(m,rows,H,protocol,model,[dict(id="test",text=output,status="COMPLETE")],
                           route_digest=H,controls={"max_new_tokens":8}) for model,output in
                     (("1"*64,"reference-target-private"),("2"*64,"wrong")))
    def compare(self,r=None,c=None,dev=None,ret=None):
        return compare_data_arms(self.budget,r or self.r,c or self.c,*(dev or self.scores("DEV_SELECTION")),
                *(ret or self.scores("RETENTION")),controls=self.controls,
                baseline_actual_controls=self.controls,candidate_actual_controls=self.controls)
    def test_actual_metric_feedback_only_dev(self):
        result=self.compare()
        self.assertTrue(result["comparable"])
        self.assertEqual(result["feedback"]["requests"][0]["kind"],"QUALITY_REGRESSION")
        self.assertEqual(result["feedback"]["source_comparison"],result["dev"]["comparison_digest"])
        self.assertEqual(result["retention"]["role"],"RETENTION")
        self.assertNotIn("reference-target-private",str(result))
        self.assertNotIn("reference-source-private",str(result))
        self.assertFalse(result["training_authorized"])
    def test_actual_training_mismatch_holds(self):
        result=self.compare(c=replace(self.c,actual_tokens=63))
        self.assertFalse(result["comparable"]);self.assertIn("TOKENS",result["reasons"])
        self.assertEqual(result["feedback"]["requests"],[])
        self.assertIsNone(result["dev"])
        result=self.compare(c=replace(self.c,artifact_digest="3"*64))
        self.assertIn("MODEL_LINEAGE",result["reasons"])
    def test_role_mix_rejected(self):
        with self.assertRaises(ValueError):self.compare(dev=self.scores("RETENTION"))
