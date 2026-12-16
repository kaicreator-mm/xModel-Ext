import unittest,tempfile,hashlib
from pathlib import Path
from dataclasses import replace
from fastapi.testclient import TestClient
from xmodel_ext.contracts import AdapterSupport,digest
from xmodel_ext.contracts.experience import LIBRARY,query_experiences,build_library
from xmodel_ext.contracts.extension_sdk import recovery_extension,build_extensions,extension_catalog
from xmodel_ext.workflow.extension_sdk import bind_recovery_fixture
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.api import create_app

class ExtensionSDKTests(unittest.TestCase):
    def test_experience_sources_and_queries(self):
        self.assertEqual(len(LIBRARY),10)
        self.assertEqual({r.outcome for r in LIBRARY.values()},{"SCOPED_SUCCESS","NEGATIVE","BLOCKED"})
        for r in LIBRARY.values():
            p=Path(r.source_path)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r.source_sha256)
        q=query_experiences(method="prune_recovery",outcome="NEGATIVE")
        self.assertEqual(q["count"],1)
        self.assertIn("ROLLBACK_TO_BASELINE",q["records"][0]["condition"])
        self.assertEqual(len(query_experiences(method="int8_ptq")["records"][0]["artifact_digests"]),3)
        with self.assertRaises(ValueError):query_experiences(method="unknown")
        with self.assertRaises(ValueError):build_library([next(iter(LIBRARY.values()))]*2)
    def test_extension_fail_closed(self):
        e=recovery_extension();self.assertFalse(e.public()["runnable"])
        self.assertTrue(e.support.has_evidence)
        with self.assertRaises(ValueError):build_extensions([e,e])
        with self.assertRaises(ValueError):replace(e,support=replace(e.support,evidence_digest="b"*64))
        unverified=replace(e,support=AdapterSupport(e.capability.capability_id),experience_id=None)
        self.assertFalse(unverified.public()["runnable"])
        with self.assertRaises(ValueError):bind_recovery_fixture(unverified,"engineering_fixture")
        with self.assertRaises(ValueError):bind_recovery_fixture(e,"application")
    def test_api_advice_preserves_original_proposal(self):
        with tempfile.TemporaryDirectory() as d:
            svc=ApplicationService(d)
            with TestClient(create_app(svc),base_url="http://localhost") as c:
                pid=c.post("/api/v1/projects",json={"name":"fixture","domain":"translation"}).json()["id"]
                path=f"/api/v1/projects/{pid}/studio"
                r=c.get(path+"/experience",params={"outcome":"NEGATIVE"})
                self.assertEqual(r.status_code,200);self.assertEqual(r.json()["experience"]["count"],3)
                self.assertFalse(r.json()["sdk"]["runnable"])
                self.assertEqual(c.get(path+"/experience",params={"method":"unknown"}).status_code,400)
                self.assertEqual(c.get("/api/v1/projects/not-real/studio/experience").status_code,404)
                for goals in (["domain_quality"],["parameter_reduction"],["deployment_size"],["domain_quality","parameter_reduction","deployment_size"]):
                    body={"domain":"translation","goals":goals,"base_parameters":100,"target_parameters":50,"target_bytes":1000,"available_bytes":2000}
                    proposal=c.post(path+"/proposal",json=body).json()
                    rr=c.post(path+"/experience-advice",json=body)
                    self.assertEqual(rr.status_code,200);a=rr.json()
                    self.assertEqual(a["proposal"],proposal)
                    self.assertEqual(a["advice"]["proposal_id"],proposal["proposal_id"])
                    self.assertFalse(a["runnable"]);self.assertTrue(a["advice"]["records"])
                    self.assertTrue(all(not e["runnable"] for e in a["advice"]["records"]))
                    print("ADVICE",goals,len(a["advice"]["records"]))
