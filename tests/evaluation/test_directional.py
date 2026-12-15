import unittest
from dataclasses import replace
from xmodel_ext.contracts import (DatasetManifest, SelectionReceipt, MatchedBudgetPlan,
                                 TrainingReceipt, digest, record_identity)
from xmodel_ext.evaluation.directional import protocol_for, score, teacher_qualification, compare

H="a"*64
B="b"*64
T="c"*64
R="d"*64
C="e"*64

class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id="1",group="g1",role="DEV_SELECTION",direction="zh-my",source="一二三",target="မင်္ဂလာပါ"),
                   dict(id="2",group="g2",role="DEV_SELECTION",direction="my-zh",source="ကခဂ",target="你好世界")]
        self.manifest=DatasetManifest(digest({"namespace":"engineering_fixture","role":"DEV_SELECTION",
            "view":"DEV_SELECTION_EVAL_ONLY","source":H,"rows":self.rows}),"DEV_SELECTION","DEV_SELECTION_EVAL_ONLY","engineering_fixture")
        self.protocol=protocol_for("DEV_SELECTION",{"metric":"chrfpp","decoding":"greedy"})
        self.controls={"max_new_tokens":32,"do_sample":False}
        self.training_controls={"seed":42,"rank":8,"learning_rate":.001,"max_steps":4,
                                "trainable_parameters_digest":H,"token_tolerance":2,"update_tolerance":0}
        self.correct=[dict(id=r["id"],text=r["target"],status="COMPLETE",latency_ms=2,generated_tokens=4) for r in self.rows]
        self.bad=[dict(id=r["id"],text="",status="FAILED") for r in self.rows]
        self.clear={"1":"CLEAR","2":"CLEAR"}

    def s(self, model, outputs=None, labels=None, **kw):
        return score(self.manifest,self.rows,H,self.protocol,model,
                     self.correct if outputs is None else outputs,
                     route_digest=H,controls=self.controls,severe_labels=labels,**kw)

    def test_native_exact_and_flags(self):
        s=self.s(B,labels=self.clear,domain_rules={"empty":lambda r,o:not o["text"]})
        for d in s.report["directions"].values():
            self.assertAlmostEqual(d["strict_chrfpp"],100)
            self.assertAlmostEqual(d["strict_chrf"],100)
            self.assertEqual(d["complete"],1)
            self.assertEqual(d["severe_rate"],0)
            self.assertEqual(d["resources"]["generated_tokens"],4)
            self.assertEqual(d["domain_flags"]["empty"],0)

    def test_missing_partial_in_denominator(self):
        s=self.s(B,[dict(self.correct[0],status="LENGTH")])
        self.assertEqual(sum(d["n"] for d in s.report["directions"].values()),2)
        self.assertEqual(sum(d["complete"] for d in s.report["directions"].values()),0)
        self.assertEqual(s.report["directions"]["my-zh"]["status_counts"],{"MISSING":1})
        self.assertIsNone(s.report["directions"]["zh-my"]["severe_rate"])
        self.assertAlmostEqual(s.report["directions"]["zh-my"]["strict_chrfpp"],0)

    def test_duplicate_unknown_and_manifest_drift(self):
        for outputs in ([self.correct[0]]*2,[dict(self.correct[0],id="x")]):
            with self.assertRaises(ValueError): self.s(B,outputs)
        self.rows[0]["target"]="changed"
        with self.assertRaises(ValueError): self.s(B)

    def selection(self):
        return SelectionReceipt("engineering_fixture",T,B,self.protocol.protocol_digest,
                                digest({"teacher":H,"student":H}),self.manifest.manifest_digest)

    def test_teacher_qualification_known_and_unknown(self):
        args=dict(min_margin=1,completion_floor=1,severe_ceiling=0)
        b=self.s(B,self.bad,self.clear); t=self.s(T,labels=self.clear)
        q,p=teacher_qualification(t,b,self.selection(),**args)
        self.assertTrue(q.qualified)
        self.assertFalse(teacher_qualification(self.s(T),b,self.selection(),**args)[0].qualified)
        self.assertFalse(teacher_qualification(self.s(T,labels={"1":"SEVERE","2":"CLEAR"}),b,self.selection(),**args)[0].qualified)
        with self.assertRaises(ValueError): teacher_qualification(t,b,replace(self.selection(),route_digest=B),**args)

    def compare_args(self):
        budget=MatchedBudgetPlan("engineering_fixture",H,R,C,B,H,digest(self.training_controls))
        r=TrainingReceipt("engineering_fixture",record_identity(budget),B,R,R,4,100,42)
        c=TrainingReceipt("engineering_fixture",record_identity(budget),B,C,C,4,101,42)
        return [self.s(B,self.bad),self.s(T),self.s(R,self.bad),self.s(C),r,c,budget,self.training_controls]

    def compare(self,args,**kw):
        actual=dict(reference_actual_controls=self.training_controls,candidate_actual_controls=self.training_controls)
        actual.update(kw)
        return compare(*args,**actual)

    def test_matched_actual_comparison(self):
        receipt,report=self.compare(self.compare_args())
        self.assertTrue(receipt.comparable)
        self.assertAlmostEqual(report["metrics"]["zh-my"]["candidate_minus_reference_chrfpp"],100)
        self.assertEqual(report["scientific_adoption"],"NOT_DETERMINED")

    def test_reject_false_matched_comparisons(self):
        for k,v,reason in [("actual_tokens",200,"TOKENS"),("actual_updates",2,"UPDATES"),("seed",9,"SEED"),
                           ("budget_digest",H,"BUDGET_IDENTITY"),("manifest_digest",R,"ARM_MANIFEST"),
                           ("artifact_digest",R,"ARM_SCORE_LINEAGE")]:
            args=self.compare_args();args[5]=replace(args[5],**{k:v})
            receipt,report=self.compare(args)
            self.assertFalse(receipt.comparable)
            self.assertIn(reason,report["reasons"])
            self.assertEqual(report["metrics"],{})
        args=self.compare_args()
        self.assertFalse(self.compare(args,candidate_actual_controls=dict(self.training_controls,rank=16))[0].comparable)

    def test_score_identity_control_mismatch(self):
        args=self.compare_args()
        args[3]=score(self.manifest,self.rows,H,self.protocol,C,self.correct,route_digest=H,controls={"max_new_tokens":16})
        with self.assertRaises(ValueError): self.compare(args)
