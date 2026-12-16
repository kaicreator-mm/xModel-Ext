import unittest
from xmodel_ext.contracts.studio import plan_goal
class StudioTests(unittest.TestCase):
    def test_composed(self):
        p=plan_goal("translation",["deployment_size","domain_quality","parameter_reduction"],base_parameters=4000000000,target_parameters=2000000000,target_bytes=1600000000)
        self.assertEqual([s["method"] for s in p["steps"]],["evaluate","structured_prune","response_kd","lora_sft","ptq","evaluate"])
        self.assertFalse(p["runnable"])
        self.assertTrue(all(not s["runnable"] for s in p["steps"]))
        self.assertEqual(len(p["proposal_id"]),64)
        self.assertEqual(p,plan_goal("translation",["domain_quality","parameter_reduction","deployment_size"],base_parameters=4000000000,target_parameters=2000000000,target_bytes=1600000000))
    def test_quant_only(self):
        p=plan_goal("support",["deployment_size"],target_bytes=1000000000)
        self.assertEqual([s["method"] for s in p["steps"]],["evaluate","ptq","evaluate"])
        self.assertNotIn("teacher_supervision",[d["purpose"] for d in p["data_requirements"]])
    def test_bad_target_and_none_teacher(self):
        p=plan_goal("education",["parameter_reduction"],teacher="none",base_parameters=100,target_parameters=100)
        self.assertIn("TARGET_NOT_SMALLER_THAN_BASE",p["blockers"])
        self.assertNotIn("response_kd",[s["method"] for s in p["steps"]])
        with self.assertRaises(ValueError):plan_goal("d",["unknown"])
if __name__=="__main__":unittest.main()
