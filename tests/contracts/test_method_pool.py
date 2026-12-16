import unittest
from xmodel_ext.contracts.method_pool import METHODS,MethodDefinition,build_catalog,catalog,preflight
class MethodPoolTests(unittest.TestCase):
    def test_catalog(self):
        c=catalog();self.assertEqual(len(c["methods"]),46)
        self.assertEqual({m["family"] for m in c["methods"]},{"distillation","fine_tuning","pruning","quantization"})
        self.assertTrue(all(not m["runnable"] and not m["native_verified"] for m in c["methods"]))
        self.assertEqual(c,catalog())
    def test_teacher_output(self):
        r=preflight("logits_kd",teacher="deepseek-flash",teacher_outputs=["logits"],architecture="dense",data_purposes=["supervision"],device="v100")
        self.assertIn("HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT",r["reasons"]);self.assertFalse(r["runnable"])
        r=preflight("logits_kd",teacher="local",teacher_outputs=["logits"],architecture="dense",data_purposes=["supervision"],device="v100")
        self.assertEqual(r["state"],"CANDIDATE_METADATA_ONLY");self.assertFalse(r["runnable"])
    def test_data_structure_and_device(self):
        r=preflight("expert_prune",architecture="dense",device="cpu")
        self.assertIn("MOE_STRUCTURE_REQUIRED",r["reasons"]);self.assertIn("REQUIRED_DATA_VIEW_NOT_DECLARED",r["reasons"])
        self.assertIn("BACKEND_HARDWARE_SUPPORT_UNVERIFIED",preflight("qlora",architecture="dense",device="v100",data_purposes=["supervision"])["reasons"])
    def test_parameters(self):
        r=preflight("lora_sft",architecture="dense",device="cpu",data_purposes=["supervision"],parameters={"rank":16})
        self.assertEqual(r["parameters"]["rank"],16)
        self.assertEqual(r["parameters"]["max_steps"],100)
        self.assertFalse(r["runnable"])
        for parameters in ({"rank":True},{"rank":65},{"unknown":1}):
            with self.assertRaises(ValueError):preflight("lora_sft",parameters=parameters)
    def test_extension_contract(self):
        m=MethodDefinition("new_method","ST02.4","P1","none","preference","candidate")
        self.assertFalse(build_catalog([m])["new_method"].public()["runnable"])
        with self.assertRaises(ValueError):build_catalog([m,m])
        with self.assertRaises(ValueError):MethodDefinition("bad","ST02.4","P1","none","preference","candidate",("fake.cap",))
if __name__=="__main__":unittest.main()
