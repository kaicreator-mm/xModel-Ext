import tempfile,unittest,hashlib,os
from dataclasses import asdict
from pathlib import Path
from xmodel_ext.contracts import canonical,digest,StageReceipt,record_identity
from xmodel_ext.data.inventory import DataView
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.workflow.state import StateStore
from xmodel_ext.workflow.engine import Value,run_graph
from xmodel_ext.workflow.recovery import recovery_recipe,recovery_fit_view,sealed_fixture_ref,CAP,VERSION
from xmodel_ext.contracts.extension_sdk import recovery_extension
from xmodel_ext.workflow.extension_sdk import bind_recovery_fixture
from xmodel_ext.adapters.quantization.advanced import extension_catalog,probe_qat_cpu
from test_physical_ptq import fixture

class FinalPoolsTests(unittest.TestCase):
    def test_recovery_recipe(self):
        model,tok=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);base=root/"base"
            model.save_pretrained(base,safe_serialization=True);tok.save_pretrained(base)
            store=StateStore(root/"state.sqlite")
            project=store.create_project("fixture","translation")["id"]
            registry=DatasetRegistry(root/"data.sqlite",root/"assets")
            data=registry.register(project,[dict(id="f",group="f",role="FIT",origin="fixture",instruction="hello",input="",output="world")],
                name="fit",schema="instruction",source={"kind":"LOCAL_FILE"})
            ns="engineering_fixture";fit=recovery_fit_view(registry,project,data["version_id"],ns)
            def corpus(role,view,id,txt):
                return DataView.create(ns,role,view,"a"*64,[dict(id=id,group=id,role=role,text=txt)])
            dev=corpus("DEV_SELECTION","DEV_CORPUS_TEXT","d","hello hello")
            ret=corpus("RETENTION","RETENTION_CORPUS_TEXT","r","world world")
            sr=sealed_fixture_ref(base);records={"student":sr,"fit":fit.manifest,"dev":dev.manifest,"retention":ret.manifest}
            recipe=recovery_recipe();plan=recipe.build_plan(project,ns,records,{CAP:VERSION},{})
            inputs={"student":Value(sr),"fit":Value(fit.manifest),"dev":Value(dev.manifest,dev),"retention":Value(ret.manifest,ret)}
            handlers=bind_recovery_fixture(recovery_extension(),ns,base_path=base,registry=registry,project=project,version_id=data["version_id"],
                                      output_root=root/"native",available_bytes=2**30)
            # Explicit server-owned fixture admission; generic service remains unqualified.
            pid=store.save_plan(plan,executable=True);run=store.start(pid,"recovery-fixture")
            rid=run["id"];owner="fixture-worker";generation=store.claim(rid,owner,ttl=60)
            def check():store.heartbeat(rid,owner,generation,ttl=60)
            def persist(sid,inp,ver,up,identities,result):
                raw=canonical({"evidence":result.evidence,"outputs":identities})
                path=root/"receipt.json"
                with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
                sha=hashlib.sha256(raw).hexdigest()
                receipt=StageReceipt(plan.identity,ns,sid,inp,ver,up,(sha,),"COMPLETE")
                body={"path":str(path),"sha256":sha,"stage_receipt":asdict(receipt),"receipt_digest":receipt.identity}
                store.stage(rid,owner,generation,sid,body,verify_artifact=lambda x:hashlib.sha256(Path(x["path"]).read_bytes()).hexdigest()==x["sha256"])
                return receipt.identity
            with self.assertRaises(ValueError):
                run_graph(recipe,plan,inputs,{},check=check,persist=persist)
            self.assertFalse((root/"native").exists())
            result=run_graph(recipe,plan,inputs,handlers,check=check,persist=persist)
            value=result["recovery"]["receipt"];r=value.payload
            self.assertEqual(value.record.decision,"ROLLBACK_TO_BASELINE")
            self.assertEqual(r["training"]["actual_steps"],2)
            self.assertEqual(r["physical"]["after_parameters"],37408)
            self.assertTrue(r["baseline_preserved"])
            self.assertEqual(value.record.candidate_digest,r["training"]["artifact_digest"])
            self.assertEqual(value.record.fit_manifest_digest,fit.manifest.manifest_digest)
            store.finish(rid,owner,generation,"COMPLETE",legacy_fixture=True)
            actual=store.run(rid)
            self.assertEqual(actual["state"],"COMPLETE");self.assertEqual(len(actual["stages"]),1)
            self.assertEqual(sealed_fixture_ref(base),sr)
            print("TYPED_RECOVERY",recipe.identity,plan.identity,value.record.decision,actual["stages"][0]["receipt"]["receipt_digest"])
    def test_advanced_quant(self):
        catalog=extension_catalog()
        self.assertEqual(len(catalog["methods"]),5)
        self.assertTrue(all(not x["runnable"] for x in catalog["methods"]))
        r=probe_qat_cpu()
        self.assertEqual(r["actual_steps"],2);self.assertEqual(r["observed_weight_scales"],16)
        self.assertEqual(r["int8_weight_payload_bytes"]*4,r["float_weight_payload_bytes"])
        self.assertFalse(r["native_model_qat_qualified"])
        print("QAT",r)
