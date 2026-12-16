import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from xmodel_ext.contracts import teacher_assisted_lora
from xmodel_ext.contracts.demand import derive_requirements,derive_proposal,templates,requirement_catalog
from xmodel_ext.contracts.studio import plan_goal
from xmodel_ext.data.generation.builder import DatasetBuilder
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter

class DemandTests(unittest.TestCase):
    def test_actual_recipe_translation_and_zero_gap(self):
        recipe=teacher_assisted_lora()
        r=derive_requirements(recipe,domain="中缅旅游",preset="translation",directions=["zh-my","my-zh"])
        self.assertEqual(r["source_identity"],recipe.identity)
        self.assertEqual({n["role"] for n in r["requirements"]},{"FIT","DEV_SELECTION"})
        g=r["generation"];self.assertEqual(len(g["strata"]),6)
        self.assertEqual(g["budget"],80)
        with TemporaryDirectory() as td:
            p=Path(td)/"existing.jsonl"
            rows=[]
            for s in g["strata"]:
                for i in range(s["target_groups"]):
                    rid=s["id"]+"-"+str(i)
                    rows.append(dict(id=rid,group=rid,role="FIT",direction=s["direction"],source=rid,target="reference",factory_stratum=s["id"]))
            p.write_text("".join(json.dumps(row)+"\n" for row in rows))
            b=DatasetBuilder(Path(td)/"b.sqlite")
            result=b.plan_demand("p",g["domain"],g["brief"],g["schema_type"],g["recipe_ref"],g["strata"],g["budget"],g["batch_size"],g["max_tokens"],DeepSeekAdapter(),p)
            self.assertEqual(result["state"],"FINISHED")
            self.assertEqual(result["batches"],[])
    def test_instruction_proposal_and_builder(self):
        proposal=plan_goal("customer support",["domain_quality","deployment_size"])
        r=derive_proposal(proposal,domain="customer support",preset="instruction",directions=[None])
        g=r["generation"];self.assertEqual(g["schema_type"],"instruction")
        self.assertEqual({n["role"] for n in r["requirements"]},{"FIT","DEV_SELECTION","RETENTION"})
        self.assertTrue(any(n["source_policy"]=="REPRESENTATIVE_FIT_INPUTS_ONLY" for n in r["requirements"]))
        self.assertFalse(r["training_authorized"])
        with TemporaryDirectory() as td:
            b=DatasetBuilder(Path(td)/"b.sqlite")
            result=b.plan_demand("p",g["domain"],g["brief"],g["schema_type"],g["recipe_ref"],g["strata"],g["budget"],g["batch_size"],g["max_tokens"],DeepSeekAdapter())
            self.assertEqual(result["spec"]["count"],56)
            self.assertTrue(all(x["direction"] is None for x in result["spec"]["batches"]))
    def test_quant_only_does_not_generate_supervision(self):
        p=plan_goal("docs",["deployment_size"],target_bytes=1024)
        r=derive_proposal(p,domain="docs",preset="instruction",directions=[None])
        self.assertIsNone(r["generation"])
    def test_invalid_tampered_and_directions(self):
        p=plan_goal("docs",["domain_quality"])
        p["data_requirements"]=[]
        with self.assertRaises(ValueError):derive_proposal(p,domain="docs",preset="instruction",directions=[None])
        with self.assertRaises(ValueError):derive_requirements(teacher_assisted_lora(),domain="d",preset="translation",directions=["zh-my","zh-my"])
        self.assertEqual(len(templates()),2)
        catalog={r["purpose"]:r for r in requirement_catalog()}
        self.assertEqual(catalog["preference"]["generation"],"NOT_IMPLEMENTED_DF03")
        self.assertEqual(catalog["independent_reference"]["generation"],"NOT_ALLOWED_BY_FACTORY")
if __name__=="__main__":unittest.main()
