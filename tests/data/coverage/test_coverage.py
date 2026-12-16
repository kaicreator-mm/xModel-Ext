import json,tempfile,unittest
from pathlib import Path
from xmodel_ext.contracts import ROLES,DIRECTIONS
from xmodel_ext.data.inventory import import_jsonl
from xmodel_ext.data.coverage import CoveragePolicy,assess

class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"fixture.jsonl"
        self.rows=[dict(id=f"id{i}",group=f"g{i}",role=r,direction=d,source=f"source-{i}",target=f"target-{i}",origin="synthetic_fixture")
                   for i,(r,d) in enumerate((r,d) for r in sorted(ROLES) for d in sorted(DIRECTIONS))]
        self.policy=CoveragePolicy(tuple((r,d,1) for r in sorted(ROLES) for d in sorted(DIRECTIONS)),1.,.95,.05,"fixture-method")
    def inventory(self):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in self.rows),encoding="utf-8")
        return import_jsonl(self.path)
    def test_all_roles_and_directions_not_admission(self):
        r=assess(self.inventory(),self.policy)
        self.assertEqual(r["state"],"STRUCTURAL_COVERAGE_MET")
        self.assertEqual(r["admission"],"UNKNOWN")
        self.assertEqual(len(r["coverage"]),8)
        self.assertEqual(len(r["protocols"]),3)
        self.assertNotIn("source-0",json.dumps(r))
    def test_missing_group_and_no_resplit(self):
        missing=self.rows.pop()
        r=assess(self.inventory(),self.policy)
        self.assertEqual(r["state"],"HOLD_COVERAGE")
        self.assertEqual([(x["role"],x["direction"]) for x in r["coverage"] if x["missing_groups"]],
                         [(missing["role"],missing["direction"])])
    def test_overlap_blocks_protocols(self):
        first=self.rows[0]
        other=next(r for r in self.rows if r["role"]!=first["role"])
        other["source"]=first["source"]
        r=assess(self.inventory(),self.policy)
        self.assertEqual(r["state"],"HOLD_OVERLAP")
        self.assertEqual(r["protocols"],{})
    def test_manifest_binds_protocol_before_outputs(self):
        a=assess(self.inventory(),self.policy)
        row=next(r for r in self.rows if r["role"]=="DEV_SELECTION")
        row["target"]="different-reference"
        b=assess(self.inventory(),self.policy)
        self.assertNotEqual(a["protocols"]["DEV_SELECTION"]["protocol_digest"],b["protocols"]["DEV_SELECTION"]["protocol_digest"])
    def test_group_count_not_row_count(self):
        r=self.rows[0]
        self.rows.append(dict(r,id="extra",source="another",target="another-target"))
        a=assess(self.inventory(),self.policy)
        entry=next(x for x in a["coverage"] if x["role"]==r["role"] and x["direction"]==r["direction"])
        self.assertEqual((entry["rows"],entry["groups"]),(2,1))
