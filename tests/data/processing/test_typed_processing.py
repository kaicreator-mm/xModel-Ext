import tempfile,unittest,json,hashlib
from pathlib import Path
from dataclasses import replace
from xmodel_ext.data.processing import (FIELDS,import_rows,derive,check_partitions,select,filter_rows,combine,
                                        family_components,view,write_parquet,read_parquet,write_arrow,read_arrow,split_families,load_local)
from xmodel_ext.contracts import digest
H="a"*64
NS="engineering_fixture"
def row(id,group,role="FIT",**data):
    return dict(id=id,group=group,role=role,origin="synthetic",**data)
def asset(kind,rows,role="FIT",source=H,project="p"):
    return import_rows(project,NS,kind,role,source,rows)
def tr(id,group,role="FIT",source="hello",target="world"):
    return row(id,group,role,direction="zh-my",source=source,target=target)
class ProcessingTests(unittest.TestCase):
    def test_all_native_schemas_and_roundtrip(self):
        rows={
            "translation":tr("t","g"),
            "instruction":row("i","g",instruction="explain",input="",output="answer"),
            "response":row("r","g",prompt="question",response="answer"),
            "corpus":row("c","g",text="domain text"),
            "calibration":row("q","g",source="prompt"),
            "evaluation":row("e","g","DEV_SELECTION",prompt="test",reference="reference"),
            "preference":row("p","g",prompt="choose",chosen="good",rejected="bad"),
            "reward":row("w","g",prompt="count",expected="2",verifier="exact"),
        }
        with tempfile.TemporaryDirectory() as d:
            for kind,r in rows.items():
                a=asset(kind,[r],role=r["role"])
                self.assertEqual(set(a.native().column_names),set(r)|{"ancestor_families"})
                path=Path(d)/(kind+".parquet");receipt=write_parquet(a,path)
                self.assertEqual(list(read_parquet(a,path,receipt)),a.rows)
                self.assertEqual(a.identity,asset(kind,[r],role=r["role"]).identity)
                self.assertFalse(receipt["training_authorized"])
                with self.assertRaises(ValueError):write_parquet(a,path)
                path.write_bytes(b"tampered")
                with self.assertRaises(ValueError):read_parquet(a,path,receipt)
    def test_views_and_roles(self):
        a=asset("translation",[tr("1","g")])
        self.assertNotIn("target",view(a,"FIT_PROMPTS_ONLY")["rows"][0])
        self.assertIn("target",view(a,"FIT_SUPERVISION")["rows"][0])
        cal=asset("calibration",[row("c","g",source="prompt")])
        with self.assertRaises(ValueError):view(cal,"FIT_SUPERVISION")
        self.assertNotIn("target",view(cal,"FIT_CALIBRATION_SOURCE_ONLY")["rows"][0])
        dev=asset("evaluation",[row("e","g","DEV_SELECTION",prompt="other",reference="ref")],"DEV_SELECTION")
        with self.assertRaises(ValueError):view(dev,"FIT_PROMPTS_ONLY")
        with self.assertRaises(ValueError):select(dev,[0])
        with self.assertRaises(ValueError):derive(dev,"evaluation",[],operation="repair",operation_receipt=H)
        ret=asset("corpus",[row("r","g","RETENTION",text="retain")],"RETENTION")
        self.assertEqual(view(ret,"RETENTION_CORPUS_TEXT")["role"],"RETENTION")
        with self.assertRaises(ValueError):view(ret,"FIT_CORPUS_TEXT")
        with self.assertRaises(ValueError):asset("calibration",[row("c","g","RETENTION",source="q")],"RETENTION")
    def test_ancestry_from_trusted_parents(self):
        p=asset("translation",[tr("1","g1"),tr("2","g2",source="second")])
        c=derive(p,"translation",[{"row":tr("3","new",source="paraphrase"),"parent_ids":["1","2"]}],
                 operation="repair",operation_receipt=H)
        self.assertTrue(set(p.rows[0]["ancestor_families"]+p.rows[1]["ancestor_families"])<=set(c.rows[0]["ancestor_families"]))
        self.assertEqual(family_components(combine([p,c])),[[0,1,2]])
        with self.assertRaises(ValueError):derive(p,"translation",[{"row":tr("3","new"),"parent_ids":["unknown"]}],operation="repair",operation_receipt=H)
        with self.assertRaises(ValueError):derive(p,"translation",[{"row":{**tr("3","new"),"ancestor_families":[H]},"parent_ids":["1"]}],operation="repair",operation_receipt=H)
        with self.assertRaises(ValueError):derive(p,"translation",[{"row":tr("3","new","DEV_SELECTION"),"parent_ids":["1"]}],operation="repair",operation_receipt=H)
        ret=asset("translation",[tr("r","g1","RETENTION",source="unrelated")],"RETENTION")
        with self.assertRaises(ValueError):check_partitions([c,ret])
    def test_overlap_and_native_composition(self):
        a=asset("translation",[tr("a","g1"),tr("b","g2",source="second")])
        b=asset("translation",[tr("c","g3",source="third"),tr("d","g4",source="fourth")])
        self.assertEqual(len(combine([a,b]).rows),4)
        self.assertEqual(combine([a,b],seed=3,probabilities=[.5,.5]).identity,combine([a,b],seed=3,probabilities=[.5,.5]).identity)
        self.assertEqual(select(a,[1]).rows,[a.rows[1]])
        self.assertEqual(filter_rows(a,lambda r:r["id"]=="a",rule_digest=H).rows,[a.rows[0]])
        dev=asset("translation",[tr("e","other","DEV_SELECTION",source="  HELLO  ")],"DEV_SELECTION","b"*64)
        with self.assertRaises(ValueError):check_partitions([a,dev])
        with self.assertRaises(ValueError):check_partitions([a,asset("translation",[tr("q","other")],project="other")])
        with self.assertRaises(ValueError):combine([a,a])

    def test_arrow_local_import_and_family_split(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"input.jsonl"
            rs=[tr("a","g1"),tr("b","g1",source="hello again"),tr("c","g2",source="other")]
            p.write_text("".join(json.dumps(r)+"\n" for r in rs))
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            a=load_local("p",NS,"translation","FIT",p,expected_sha256=h)
            left,right=split_families(a,fraction=.5,seed=3)
            self.assertEqual(len(left.rows)+len(right.rows),3)
            f=lambda x:{f for r in x.rows for f in r["ancestor_families"]}
            self.assertFalse(f(left)&f(right))
            self.assertEqual([x.identity for x in split_families(a,fraction=.5,seed=3)],[left.identity,right.identity])
            out=root/"arrow";receipt=write_arrow(a,out)
            self.assertEqual(list(read_arrow(a,out,receipt)),a.rows)
            (out/"extra").write_text("tamper")
            with self.assertRaises(ValueError):read_arrow(a,out,receipt)
            with self.assertRaises(ValueError):load_local("p",NS,"translation","FIT",p,expected_sha256=H)

    def test_translation_prompt_preserves_direction_not_target(self):
        a=asset("translation",[tr("z","g1"),{**tr("m","g2",source="မင်္ဂလာပါ"),"direction":"my-zh"}])
        v=view(a,"FIT_PROMPTS_ONLY")
        self.assertEqual([r["direction"] for r in v["rows"]],["zh-my","my-zh"])
        self.assertTrue(all("target" not in r for r in v["rows"]))
        self.assertEqual([r["source"] for r in v["rows"]],["hello","မင်္ဂလာပါ"])
        self.assertEqual([r["ancestor_families"] for r in v["rows"]],[r["ancestor_families"] for r in a.rows])
        b=asset("translation",[{**tr("z","g1"),"direction":"my-zh"},{**tr("m","g2",source="မင်္ဂလာပါ"),"direction":"my-zh"}])
        self.assertNotEqual(v["view_digest"],view(b,"FIT_PROMPTS_ONLY")["view_digest"])
        with self.assertRaises(ValueError):asset("translation",[{**tr("x","g"),"direction":"en-fr"}])
