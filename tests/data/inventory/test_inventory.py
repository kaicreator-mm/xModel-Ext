import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

from xmodel_ext.contracts import GeneratedDataset, EvaluationProtocol, ModelRef, digest
from xmodel_ext.data.inventory import import_jsonl, preview, role_view, fit_prompts, match_supervision

H = "a"*64

def row(i, group, role, source, target, direction="zh-my"):
    return dict(id=i, group=group, role=role, direction=direction, source=source,
                target=target, origin="synthetic_fixture")


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"fixture.jsonl"
        self.rows=[row("a","g1","FIT","甲","က"),row("b","g1","FIT","乙","ခ"),
                   row("c","g2","FIT","丙","ဂ"),row("d","g3","DEV_SELECTION","丁","ဃ"),
                   row("e","g4","INDEPENDENT_EVAL","戊","င"),row("f","g5","RETENTION","己","စ")]
        self.protocol=EvaluationProtocol(H,"DEV_SELECTION")
        self.student=ModelRef("student",H,H,"student")
        self.controls=dict(seed=42,rank=8,learning_rate=0.001,max_steps=4,
                           trainable_parameters_digest=H,token_tolerance=0,update_tolerance=0)

    def inventory(self):
        self.path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in self.rows),encoding="utf-8")
        return import_jsonl(self.path)

    def match(self, raw, *, change=None):
        fit=role_view(self.inventory(),"FIT")
        prompts=fit_prompts(fit)
        receipt=GeneratedDataset("engineering_fixture",prompts.manifest.manifest_digest,H,H,digest(raw))
        if change: receipt=replace(receipt,**change)
        return match_supervision(fit,receipt,raw,self.protocol,self.student,self.controls)

    def test_native_import_preview_roles(self):
        from datasets import Dataset
        inv=self.inventory()
        self.assertIsInstance(inv["dataset"],Dataset)
        self.assertEqual(len(inv["dataset"]),6)
        self.assertEqual(len(inv["groups"]),5)
        self.assertEqual(preview(inv,"FIT",1)["total"],3)
        self.assertEqual(role_view(inv,"DEV_SELECTION").rows[0]["id"],"d")
        self.assertEqual(role_view(inv,"INDEPENDENT_EVAL").manifest.view,"INDEPENDENT_EVAL_ONLY")
        self.assertEqual(inv["data_admission"],"UNKNOWN")

    def test_prompt_view_no_target_and_stable(self):
        inv=self.inventory()
        fit=role_view(inv,"FIT")
        p=fit_prompts(fit)
        self.assertEqual(len(p.rows),3)
        self.assertTrue(all("target" not in r and "origin" not in r for r in p.rows))
        self.assertEqual(p.manifest,fit_prompts(role_view(inv,"FIT")).manifest)
        with self.assertRaises(ValueError): fit_prompts(role_view(inv,"DEV_SELECTION"))

    def test_cross_role_overlap_blocks_views(self):
        self.rows[3]["source"]="甲"
        inv=self.inventory()
        self.assertEqual(inv["report"]["structural_status"],"REVIEW_OVERLAP")
        with self.assertRaises(ValueError): role_view(inv,"FIT")

    def test_scenario_family_cross_role(self):
        self.rows[3]["group"]="g1"
        with self.assertRaises(ValueError): self.inventory()

    def test_duplicates_report_and_explicit_dedup(self):
        self.rows.append(row("dup","g2","FIT","丙","ဂ"))
        inv=self.inventory()
        self.assertEqual(len(inv["duplicates"]),1)
        self.assertEqual(len(role_view(inv,"FIT").rows),4)
        self.assertEqual(len(role_view(inv,"FIT",deduplicate=True).rows),3)
        with self.assertRaises(ValueError): role_view(inv,"DEV_SELECTION",deduplicate=True)

    def test_matched_group_exclusion(self):
        raw=[dict(id="a",status="COMPLETE",text="A"),dict(id="b",status="FAILED",text=""),
             dict(id="c",status="COMPLETE",text="C")]
        r=self.match(raw)
        self.assertEqual(r["state"],"MATCHED_PLAN")
        self.assertEqual(r["report"]["original_rows"],3)
        self.assertEqual(r["report"]["matched_rows"],1)
        self.assertEqual(r["report"]["matched_groups"],1)
        self.assertEqual({x["id"] for x in r["report"]["exclusions"]},{"a","b"})
        self.assertEqual(r["reference"].rows[0]["target"],"ဂ")
        self.assertEqual(r["teacher"].rows[0]["target"],"C")
        self.assertEqual(r["budget"].reference_manifest_digest,r["reference"].manifest.manifest_digest)
        self.assertEqual(r["budget"].teacher_manifest_digest,r["teacher"].manifest.manifest_digest)
        self.assertEqual(r["budget"].parameters_digest,digest(self.controls))

    def test_all_fail_no_budget(self):
        r=self.match([])
        self.assertEqual(r["state"],"INCOMPARABLE")
        self.assertIsNone(r["budget"])
        self.assertEqual(len(r["report"]["exclusions"]),3)

    def test_mismatched_receipt(self):
        with self.assertRaises(ValueError): self.match([],change={"fit_prompt_digest":H})
        with self.assertRaises(ValueError): self.match([],change={"namespace":"application"})

    def test_duplicate_and_unexpected_generation(self):
        a=dict(id="a",status="COMPLETE",text="a")
        with self.assertRaises(ValueError): self.match([a,a])
        with self.assertRaises(ValueError): self.match([dict(a,id="d")])

    def test_invalid_controls(self):
        self.controls["rank"]=0
        with self.assertRaises(ValueError): self.match([])

    def test_reference_fit_not_teacher_generated(self):
        self.rows[0]["origin"]="selected_teacher"
        with self.assertRaisesRegex(ValueError,"reference FIT cannot"):
            self.match([dict(id="a",status="COMPLETE",text="teacher")])

    def test_match_binds_teacher_qualification_lineage(self):
        raw=[dict(id="c",status="COMPLETE",text="C")]
        a=self.match(raw)
        b=self.match(raw,change={"qualification_digest":"b"*64})
        self.assertNotEqual(a["budget"].common_fit_digest,b["budget"].common_fit_digest)
        self.assertEqual(a["report"]["controls"],self.controls)
