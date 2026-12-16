import tempfile,unittest
from pathlib import Path
from xmodel_ext.contracts import digest
from xmodel_ext.data.inventory import DataView
from xmodel_ext.evaluation.directional import score,protocol_for
from xmodel_ext.evaluation.lab import compare_pair,evaluation_summary,feedback_requests
from xmodel_ext.models.registry.artifacts import ArtifactRegistry
from xmodel_ext.adapters.pruning.physical import prune_dense_depth,export_pruned_cpu
from xmodel_ext.adapters.quantization.ptq import export_int8_cpu
from test_physical_ptq import fixture

H="a"*64
class StudioTests(unittest.TestCase):
    def test_evaluation(self):
        def pair(role,view):
            rows=[dict(id="1",group="g1",role=role,direction="zh-my",source="hello",target="မင်္ဂလာပါ"),
                  dict(id="2",group="g2",role=role,direction="my-zh",source="world",target="你好")]
            d=DataView.create("engineering_fixture",role,view,H,rows)
            p=protocol_for(role,{"metric":"chrfpp","fixture":True})
            def s(model,out,ctrl=None):
                return score(d.manifest,d.rows,d.source_digest,p,model,out,route_digest=H,
                  controls=ctrl or {"greedy":True},domain_rules={"empty":lambda r,o:not o["text"]})
            a=s("b"*64,[dict(id=r["id"],text=r["target"],status="COMPLETE",latency_ms=2) for r in rows])
            b=s("c"*64,[dict(id="1",text=rows[0]["target"],status="COMPLETE",latency_ms=1)])
            sizes={"baseline_asset":{"model_digest":"b"*64,"file_bytes":100,"parameters":80},
                   "candidate_asset":{"model_digest":"c"*64,"file_bytes":50,"parameters":40}}
            result=compare_pair(a,b,**sizes)
            self.assertEqual(result["metrics"]["my-zh"]["candidate_status_counts"],{"MISSING":1})
            self.assertIsNone(result["metrics"]["my-zh"]["resources"]["latency_ms_total"]["delta"])
            self.assertEqual(result["compression"]["file_bytes"]["reduction_fraction"],.5)
            with self.assertRaises(ValueError):compare_pair(a,s("c"*64,[],{"greedy":False}),**sizes)
            return result
        dev=pair("DEV_SELECTION","DEV_SELECTION_EVAL_ONLY")
        ret=pair("RETENTION","RETENTION_ONLY")
        self.assertEqual(evaluation_summary(dev,ret)["adoption"],"NOT_DETERMINED")
        self.assertEqual(feedback_requests(ret)["state"],"HOLD")
        self.assertTrue(feedback_requests(dev)["requests"])
        self.assertFalse(feedback_requests(dev)["includes_reference_text"])
        independent=pair("INDEPENDENT_EVAL","INDEPENDENT_EVAL_ONLY")
        self.assertEqual(feedback_requests(independent)["state"],"HOLD")
        print("EVAL_PAIR",dev["metrics"],feedback_requests(dev))

    def test_registry_native_assets(self):
        from peft import LoraConfig,get_peft_model
        m,t=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"assets";root.mkdir()
            reg=ArtifactRegistry(Path(d)/"index.sqlite",root)
            base=root/"base";m.save_pretrained(base,safe_serialization=True);t.save_pretrained(base)
            b=reg.register("fixture",base,"BASE_MODEL")
            self.assertTrue(reg.reload_probe("fixture",b["asset_id"],"hello")["finite"])
            n,r=prune_dense_depth(m,(1,))
            export_pruned_cpu(n,t,root/"pruned","hello",r)
            p=reg.register("fixture",root/"pruned","PRUNED_MODEL",parent_id=b["asset_id"],recipe_digest=H)
            self.assertEqual([x["asset_id"] for x in reg.lineage("fixture",p["asset_id"])],[p["asset_id"],b["asset_id"]])
            self.assertTrue(reg.reload_probe("fixture",p["asset_id"],"hello")["finite"])
            export_int8_cpu(m,t,root/"int8")
            q=reg.register("fixture",root/"int8","XMODEL_INT8",parent_id=b["asset_id"],recipe_digest=H,evaluation_digest=H)
            self.assertTrue(reg.reload_probe("fixture",q["asset_id"],"hello")["finite"])
            adapter=get_peft_model(fixture()[0],LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj"],task_type="CAUSAL_LM"))
            adapter.save_pretrained(root/"lora",safe_serialization=True)
            l=reg.register("fixture",root/"lora","PEFT_ADAPTER",parent_id=b["asset_id"],recipe_digest=H,dataset_digest=H)
            self.assertTrue(reg.reload_probe("fixture",l["asset_id"],"hello")["finite"])
            with self.assertRaises(KeyError):reg.verify("other",b["asset_id"])
            (root/"int8"/"quantization.json").write_text("changed")
            self.assertEqual(reg.status("fixture",q["asset_id"])["availability"],"MISSING_OR_CHANGED")
            with self.assertRaises(ValueError):reg.reload_probe("fixture",q["asset_id"],"hello")
            (base/"model.safetensors").unlink()
            self.assertEqual(reg.status("fixture",b["asset_id"])["availability"],"MISSING_OR_CHANGED")
            with self.assertRaises(ValueError):reg.reload_probe("fixture",l["asset_id"],"hello")
            print("ASSET_REGISTRY",[(x["kind"],x["file_bytes"]) for x in (b,p,q,l)])
