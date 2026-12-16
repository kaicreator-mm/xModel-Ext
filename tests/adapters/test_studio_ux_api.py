import tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.api import create_app
from xmodel_ext.adapters.pruning.physical import prune_dense_depth,export_pruned_cpu
from test_physical_ptq import fixture

class StudioUXAPI(unittest.TestCase):
    def test_native_assets_and_model_advice(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);assets=root/"assets";assets.mkdir()
            other=root/"other";other.mkdir()
            model,tok=fixture()
            base=assets/"base";model.save_pretrained(base,safe_serialization=True);tok.save_pretrained(base)
            pruned,report=prune_dense_depth(model,(1,))
            export_pruned_cpu(pruned,tok,assets/"pruned","hello",report)
            svc=ApplicationService(root/"state",approved_roots=(assets,other))
            with TestClient(create_app(svc),base_url="http://localhost") as c:
                project=c.post("/api/v1/projects",json={"name":"fixture","domain":"translation"}).json()["id"]
                uri=f"/api/v1/projects/{project}/studio"
                r=c.post(uri+"/assets/register",json={"root":str(assets),"path":str(base),"kind":"BASE_MODEL"})
                self.assertEqual(r.status_code,200,r.text)
                a=r.json()["record"]
                r=c.post(uri+"/assets/register",json={"root":str(assets),"path":str(assets/"pruned"),"kind":"PRUNED_MODEL","parent_id":a["asset_id"],"recipe_digest":"a"*64})
                self.assertEqual(r.status_code,200,r.text)
                b=r.json()["record"]
                self.assertLess(b["file_bytes"],a["file_bytes"])
                self.assertEqual(len(c.get(uri+"/assets",params={"root":str(assets)}).json()["records"]),2)
                r=c.post(uri+"/assets/status",json={"root":str(assets),"asset_id":b["asset_id"]})
                self.assertEqual(r.status_code,200,r.text)
                self.assertEqual(r.json()["record"]["availability"],"LOCAL_BYTES_VERIFIED")
                self.assertEqual([x["asset_id"] for x in r.json()["lineage"]],[b["asset_id"],a["asset_id"]])
                self.assertEqual(c.get(uri+"/assets",params={"root":str(other)}).json()["records"],[])
                self.assertEqual(c.post(uri+"/assets/status",json={"root":str(other),"asset_id":b["asset_id"]}).status_code,400)
                self.assertEqual(c.post(uri+"/assets/register",json={"root":str(assets),"path":str(other),"kind":"BASE_MODEL"}).status_code,400)
                goals={"domain":"translation","goals":["domain_quality","parameter_reduction","deployment_size"],"base_parameters":74432,"target_parameters":37408,"target_bytes":100000,"available_bytes":2**30}
                original=c.post(uri+"/proposal",json=goals).json()
                r=c.post(uri+"/experience-advice",json={**goals,"model_path":str(base)})
                self.assertEqual(r.status_code,200,r.text)
                x=r.json()
                self.assertEqual(x["proposal"],original)
                self.assertFalse(x["model_advice"]["runnable"])
                self.assertEqual(x["inspection"]["state"],"COMPLETE_METADATA")
                self.assertEqual(x["model_advice"]["inspection_digest"],x["inspection"]["inspection_digest"])
                self.assertEqual(c.post(uri+"/experience-advice",json={**goals,"model_path":str(root)}).status_code,400)
                (assets/"pruned"/"config.json").write_text("{}")
                x=c.post(uri+"/assets/status",json={"root":str(assets),"asset_id":b["asset_id"]}).json()
                self.assertEqual(x["record"]["availability"],"MISSING_OR_CHANGED")
                self.assertFalse(x["runnable"])
