import unittest
from dataclasses import replace
from xmodel_ext.contracts import ModelRef,DatasetManifest,digest
from xmodel_ext.data.inventory import DataView
from xmodel_ext.evaluation.directional import protocol_for,score
from xmodel_ext.models.selection import Candidate,PairPolicy,assess_pairs,confirm_pair
H="a"*64
T="b"*64
S="c"*64
class SelectionTests(unittest.TestCase):
    def setUp(self):
        rows=[dict(id="1",group="g1",role="DEV_SELECTION",direction="zh-my",source="one",target="reference one"),
              dict(id="2",group="g2",role="DEV_SELECTION",direction="my-zh",source="two",target="reference two")]
        self.view=DataView.create("engineering_fixture","DEV_SELECTION","DEV_SELECTION_EVAL_ONLY",H,rows)
        self.protocol=protocol_for("DEV_SELECTION",{"fixture":"synthetic English tokens, not actual translation"})
        self.policy=PairPolicy(1,1.,1.,0.)
        self.t=self.candidate("teacher",T,True)
        self.s=self.candidate("student",S,False)
    def candidate(self,role,sha,correct,labels=True,control=4):
        r=ModelRef(role,sha,H,role)
        outputs=[dict(id=x["id"],text=x["target"] if correct else "xyz",status="COMPLETE") for x in self.view.rows]
        a=score(self.view.manifest,self.view.rows,H,self.protocol,sha,outputs,
                route_digest=H,controls={"max_new_tokens":control},severe_labels={"1":"CLEAR","2":"CLEAR"} if labels else {})
        return Candidate(r,H,H,a)
    def assess(self,candidates=None,**kw):
        args=dict(data_evidence_digest=H,verify_data=lambda *a:True,verify_inference=lambda *a:True,verify_score=lambda *a:True)
        args.update(kw)
        return assess_pairs([self.t,self.s] if candidates is None else candidates,self.view.manifest,self.protocol,self.policy,**args)
    def test_no_authority_no_pair(self):
        self.assertEqual(self.assess(data_evidence_digest=None)["state"],"HOLD_DATA")
        self.assertEqual(self.assess(verify_data=lambda *a:False)["state"],"HOLD_DATA")
        self.assertEqual(self.assess(verify_inference=lambda *a:False)["state"],"NO_ELIGIBLE_PAIR")
        self.assertEqual(self.assess(verify_score=lambda *a:False)["state"],"NO_ELIGIBLE_PAIR")
    def test_pair_requires_explicit_choice(self):
        a=self.assess()
        self.assertEqual(a["state"],"PAIR_CONFIRMATION_REQUIRED")
        self.assertFalse(a["training_authorized"])
        args=(a,self.t.identity,self.s.identity)
        with self.assertRaises(ValueError):confirm_pair(*args,expected_digest=a["assessment_digest"],verify_confirmation=lambda *a:False)
        r=confirm_pair(*args,expected_digest=a["assessment_digest"],verify_confirmation=lambda *a:True)
        self.assertEqual((r.teacher_digest,r.student_digest),(T,S))
        with self.assertRaises(ValueError):confirm_pair(*args,expected_digest=H,verify_confirmation=lambda *a:True)
    def test_metadata_or_excluded_not_eligible(self):
        a=self.assess([replace(self.t,score=None),self.s])
        self.assertEqual(a["state"],"NO_ELIGIBLE_PAIR")
        self.assertEqual(self.assess([replace(self.t,excluded=True),self.s])["state"],"NO_ELIGIBLE_PAIR")
    def test_unknown_severity_and_incomparable_controls(self):
        self.assertEqual(self.assess([self.candidate("teacher",T,True,labels=False),self.s])["state"],"NO_ELIGIBLE_PAIR")
        a=self.assess([self.candidate("teacher",T,True,control=8),self.s])
        self.assertEqual(a["pairs"][0]["state"],"INCOMPARABLE")
    def test_no_positive_margin(self):
        self.assertEqual(self.assess([self.candidate("teacher",T,False),self.s])["pairs"][0]["state"],"NO_MARGIN_OR_FLOOR")
