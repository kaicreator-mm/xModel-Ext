import tempfile,unittest
from pathlib import Path
from xmodel_ext.contracts import ModelRef,digest
from xmodel_ext.data.inventory import DataView
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.adapters.training.full_sft import FullSFTSpec,supervision_from_registry
from xmodel_ext.adapters.training.corpus import encode_corpus,corpus_eval
from xmodel_ext.adapters.pruning.recovery import recover_depth_cpu
from xmodel_ext.adapters.quantization.mixed import calibrate_mixed_cpu,export_mixed_cpu
from xmodel_ext.adapters.quantization.ptq import export_int8_cpu,reload_int8_cpu
from xmodel_ext.adapters.quantization.backends import backend_matrix
from xmodel_ext.contracts.advisor import advise_goal
from xmodel_ext.models.inspector import inspect_structure
from test_physical_ptq import fixture
H="a"*64
def corpus(role,view,id,text):
    return DataView.create("engineering_fixture",role,view,H,[dict(id=id,group=id,role=role,text=text)])
def evals():
    return corpus("DEV_SELECTION","DEV_CORPUS_TEXT","d","hello hello"),corpus("RETENTION","RETENTION_CORPUS_TEXT","r","world world")
class RecoveryTests(unittest.TestCase):
    def test_recovery(self):
        m,t=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);reg=DatasetRegistry(root/"db.sqlite",root/"assets")
            row=dict(id="f",group="f",role="FIT",origin="fixture",instruction="hello",input="",output="world")
            rec=reg.register("fixture",[row],name="fit",schema="instruction",source={"kind":"LOCAL_FILE"})
            spec=FullSFTSpec(ModelRef("tiny",H,H,"student"),supervision_from_registry(reg,"fixture",rec["version_id"]),max_steps=2,max_length=32)
            dev,ret=evals()
            r=recover_depth_cpu(m,t,(1,),spec,dev,ret,root/"recovery",available_bytes=2**30)
            self.assertEqual(r["training"]["actual_steps"],2)
            self.assertTrue(r["baseline_preserved"]);self.assertTrue(r["physical"]["physical_reduction"])
            self.assertFalse(r["formal_recipe_integrated"])
            self.assertEqual(r["decision"],"ROLLBACK_TO_BASELINE")
            print("RECOVERY",r["decision"],r["baseline"],r["pruned"],r["recovered"])
    def test_mixed(self):
        m,t=fixture()
        fit=DataView.create("engineering_fixture","FIT","FIT_SOURCE_MANIFEST",H,[dict(id="f",group="f",role="FIT",direction="zh-my",source="hello world",target="NOT_USED")])
        plan=calibrate_mixed_cpu(m,t,fit,keep_fp32=2)
        self.assertEqual(len(plan["fp32_modules"]),2)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=export_int8_cpu(m,t,root/"int8");b=export_mixed_cpu(m,t,root/"mixed",plan)
            self.assertEqual(b["quantized_modules"],a["quantized_modules"]-2);self.assertGreater(b["file_bytes"],a["file_bytes"])
            q,_=reload_int8_cpu(root/"int8",a["artifact_digest"]);mix,_=reload_int8_cpu(root/"mixed",b["artifact_digest"])
            dev,ret=evals();results={}
            for role,view in (("DEV_SELECTION",dev),("RETENTION",ret)):
                blocks,_=encode_corpus(view,t,role=role,block_size=32,packing=False)
                results[role]=[corpus_eval(x,blocks) for x in (m,q,mix)]
            print("MIXED",a["file_bytes"],b["file_bytes"],plan["fp32_modules"],results)
    def test_advisor(self):
        i={"scope":"HEADER_METADATA_ONLY","state":"COMPLETE_METADATA","structure":{"model_type":"qwen3"},
           "quantized_or_non_float":False,"issues":[],"lora_target_candidates":["q_proj"],"estimated_weight_bytes":{"fp32":1000}}
        i["inspection_digest"]=digest(i)
        p=advise_goal("translation",["domain_quality","parameter_reduction","deployment_size"],inspection=i,
                      backend=backend_matrix(compute_capability=(7,0)),teacher_available=False,
                      base_parameters=100,target_parameters=50,target_bytes=200,available_bytes=2000)
        self.assertFalse(p["runnable"]);self.assertIn("TEACHER_AVAILABILITY_UNVERIFIED",p["blockers"])
        self.assertEqual(next(x for x in p["steps"] if x["method"]=="structured_prune")["candidate_route"],"native_dense_depth")
        self.assertTrue(p["requires_user_confirmation"])

    def test_real_inspector_advisor_goals(self):
        m,t=fixture()
        with tempfile.TemporaryDirectory() as d:
            m.save_pretrained(d,safe_serialization=True)
            t.save_pretrained(d)
            inspection=inspect_structure(d,available_bytes=2**30)
            backend=backend_matrix(compute_capability=(7,0))
            self.assertEqual(inspection["state"],"COMPLETE_METADATA")
            for goals in (["domain_quality"],["parameter_reduction"],["deployment_size"],
                          ["domain_quality","parameter_reduction","deployment_size"]):
                p=advise_goal("translation",goals,inspection=inspection,backend=backend,
                     teacher_available=False,base_parameters=74432,target_parameters=37408,
                     target_bytes=100000,available_bytes=2**30)
                self.assertTrue(all(not x["runnable"] for x in p["steps"]))
                self.assertEqual(p["inspection_digest"],inspection["inspection_digest"])
                self.assertTrue(p["data_requirements"])
                self.assertTrue(p["requires_user_confirmation"])
                print("ADVISOR",goals,[(s["method"],s["state"],s["candidate_route"]) for s in p["steps"]])
            blocked=advise_goal("translation",["deployment_size"],inspection=inspection,
                  backend={**backend,"cpu_engine":"none"},target_bytes=100000,available_bytes=2**30)
            self.assertIn("NATIVE_QUANT_BACKEND_UNAVAILABLE",blocked["blockers"])
