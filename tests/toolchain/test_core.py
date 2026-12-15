import json
import tempfile
import unittest
from pathlib import Path
from xmodel_ext.contracts import project_init, loads, digest
from xmodel_ext.models import inspect_local, scan_local
from xmodel_ext.data import check_data, read_rows
from xmodel_ext.evaluation import evaluate

class Core(unittest.TestCase):
    def test_init(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.assertEqual(project_init(p,"translation")["acquisition_policy"],"NEVER")
            with self.assertRaises(FileExistsError): project_init(p,"other")
            self.assertEqual(json.loads((p/"project.json").read_text())["domain"],"translation")

    def test_identity(self):
        self.assertEqual(digest({"a":1,"b":2}),digest({"b":2,"a":1}))
        with self.assertRaises(ValueError): loads('{"a":1,"a":2}')
        with self.assertRaises(ValueError): loads('{"a":NaN}')

    def test_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"model";p.mkdir()
            (p/"config.json").write_text('{"architectures":["LlamaForCausalLM"]}')
            (p/"model.safetensors.index.json").write_text('{"weight_map":{"x":"model.safetensors"}}')
            self.assertEqual(inspect_local(p)["capability"],"INCOMPATIBLE_MISSING_ASSETS")
            (p/"model.safetensors").write_bytes(b"metadata-fixture-not-weights")
            row=inspect_local(p)
            self.assertEqual(row["capability"],"CONDITIONAL_NATIVE_BACKEND_CHECK")
            self.assertFalse(row["identity_verified"])
            self.assertEqual(len(scan_local(root)),1)

    def test_unsafe_index(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"model.safetensors.index.json").write_text('{"weight_map":{"x":"../escape.safetensors"}}')
            with self.assertRaises(ValueError): inspect_local(p)

    def test_data(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"toy.jsonl"
            rows=[{"id":"1","group":"g1","role":"FIT","direction":"zh-my","source":"A","target":"B","origin":"authored"},
                  {"id":"2","group":"g2","role":"DEV_SELECTION","direction":"my-zh","source":"C","target":"D","origin":"authored"}]
            p.write_text("\n".join(json.dumps(r) for r in rows))
            self.assertEqual(check_data(read_rows(p))["structural_status"],"PASS_STRUCTURAL")
            self.assertEqual(check_data([rows[0],dict(rows[1],source="B")])["structural_status"],"REVIEW_OVERLAP")
            with self.assertRaises(ValueError): check_data([rows[0],dict(rows[1],group="g1")])
            p.write_text(json.dumps(dict(rows[1],origin="selected_teacher")))
            with self.assertRaises(ValueError): read_rows(p)

    def test_evaluation(self):
        rows=[{"id":"a","role":"DEV_SELECTION","direction":"zh-my","target":"abcdef"},
              {"id":"b","role":"DEV_SELECTION","direction":"my-zh","target":"ghijkl"}]
        out=[{"id":"a","text":"abcdef","status":"LENGTH"},{"id":"b","text":"ghijkl","status":"EOS"}]
        result=evaluate(rows,out)["directions"]
        self.assertAlmostEqual(result["zh-my"]["raw_chrfpp"],100)
        self.assertEqual(result["zh-my"]["strict_chrfpp"],0)
        self.assertAlmostEqual(result["my-zh"]["strict_chrfpp"],100)
        with self.assertRaises(ValueError): evaluate(rows,out[:1])
        with self.assertRaises(ValueError): evaluate([dict(rows[0],role="FIT")],out[:1])

if __name__=="__main__":
    unittest.main()
