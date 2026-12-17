import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.processing import import_rows,derive
from xmodel_ext.contracts import digest,loads
H="a"*64
NS="engineering_fixture"
def row(i,source,target,role="FIT"):
    return dict(id=i,group=i,role=role,origin="fixture",direction="zh-my",source=source,target=target)
def asset(rows,role="FIT",project="p",source=H,namespace=NS):
    return import_rows(project,namespace,"translation",role,source,rows)
class TypedRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.reg=DatasetRegistry(self.root/"db.sqlite",self.root/"data")
    def publish(self,a,**kw):
        return self.reg.publish_typed(a.project,a,name=kw.pop("name","fixture"),
            provenance=kw.pop("provenance",{"kind":"IMPORT"}),**kw)
    def test_reload_native_views_and_legacy_refusal(self):
        a=asset([row("a","医院","ဆေးရုံ")])
        v=self.publish(a);self.assertEqual(self.publish(a),v)
        self.reg=DatasetRegistry(self.root/"db.sqlite",self.root/"data")
        self.assertEqual(self.reg.load_typed("p",v["version_id"]),a)
        self.assertEqual(self.reg.get_typed("p",v["version_id"])["preview"],a.rows)
        self.assertEqual(len(self.reg.list_typed("p")),1)
        cal=self.reg.export_typed("p",v["version_id"],"FIT_PROMPTS_ONLY")
        self.assertNotIn("target",cal["rows"][0]);self.assertEqual(cal["rows"][0]["direction"],"zh-my")
        self.assertFalse(cal["training_authorized"])
        legacy=self.reg.legacy_typed_view("p",v["version_id"],"FIT_PROMPTS_ONLY")
        self.assertEqual(set(legacy.rows[0]),{"id","group","role","direction","source"})
        self.assertEqual(legacy.source_digest,v["version_id"])
        with self.assertRaises(ValueError):self.reg.legacy_typed_view("p",v["version_id"],"FIT_SOURCE_MANIFEST")
        with self.assertRaises(ValueError):self.reg.export("p",v["version_id"])
        with self.assertRaises(KeyError):self.reg.load_typed("other",v["version_id"])
        with self.assertRaises(ValueError):self.reg.export_typed("p",v["version_id"],"RETENTION_ONLY")
        with self.assertRaises(ValueError):self.reg.publish_typed("../other",a,name="bad",provenance={"kind":"IMPORT"})
    def test_parent_lineage_diff_merge(self):
        a=asset([row("a","医院","ဆေးရုံ")]);v=self.publish(a)
        b=asset([row("b","车站","ဘူတာ")],source="b"*64);w=self.publish(b)
        m=self.reg.merge_typed("p",v["version_id"],w["version_id"],name="merged")
        self.assertEqual(m["parent_versions"],[v["version_id"],w["version_id"]])
        self.assertEqual(self.reg.diff_typed("p",v["version_id"],m["version_id"])["added"],["b"])
        c=derive(a,"translation",[{"row":row("c","机场","လေဆိပ်"),"parent_ids":["a"]}],operation="expand",operation_receipt=H)
        with self.assertRaises(ValueError):self.publish(c)
        with self.assertRaises(ValueError):self.publish(c,parents=[w["version_id"]],provenance={"kind":"DERIVED","receipt_digests":[H]})
        z=self.publish(c,parents=[v["version_id"]],provenance={"kind":"DERIVED","receipt_digests":[H],"operation":"expand"})
        self.assertEqual(self.reg.load_typed("p",z["version_id"]).parent_ids,(a.identity,))
        d=self.publish(asset([row("d","医院","different")],source="c"*64))
        with self.assertRaises(ValueError):self.reg.merge_typed("p",v["version_id"],d["version_id"],name="bad")
    def test_durable_partition_and_legacy_bridge(self):
        old=self.reg.register("p",[row("a","医院","ဆေးရုံ")],name="old",schema="translation",source={"kind":"LOCAL_FILE"})
        migrated=self.reg.migrate_v1("p",old["version_id"],NS,name="migrated")
        self.assertEqual(migrated["provenance"]["legacy_version"],old["version_id"])
        self.assertEqual(self.reg.legacy_typed_view("p",migrated["version_id"],"FIT_SOURCE_MANIFEST").rows[0]["source"],"医院")
        self.assertEqual(self.reg.get("p",old["version_id"])["preview"],[row("a","医院","ဆေးရုံ")])
        self.reg=DatasetRegistry(self.root/"db.sqlite",self.root/"data")
        with self.assertRaises(ValueError):self.publish(asset([row("b"," 医院 ","held","RETENTION")],"RETENTION",source="b"*64))
        held=self.publish(asset([row("x","车站","held","RETENTION")],"RETENTION",source="c"*64))
        with self.assertRaises(ValueError):self.publish(asset([row("y","车站","answer")],source="d"*64))
        with self.assertRaises(ValueError):self.reg.register("p",[row("z","车站","answer")],name="old2",schema="translation",source={"kind":"LOCAL_FILE"})
        with self.assertRaises(ValueError):self.reg.legacy_typed_view("p",held["version_id"],"FIT_SOURCE_MANIFEST")
        self.assertEqual(self.reg.export_typed("p",held["version_id"],"RETENTION_ONLY")["role"],"RETENTION")
        # Same raw source in another project is isolated.
        self.publish(asset([row("y","车站","answer")],project="other"))
    def test_tamper_and_experience(self):
        v=self.publish(asset([row("a","医院","ဆေးရုံ")]))
        e=self.reg.record_data_experience("p",method="self_instruct",outcome="NEGATIVE",
            condition="fixture",lesson="retain negative",evidence_digest=H,versions=[v["version_id"]],
            evidence={"comparison":{"score":0,"scope":"synthetic fixture"}})
        self.assertEqual(self.reg.query_data_experiences("p",outcome="NEGATIVE"),[e])
        self.assertEqual(self.reg.query_data_experiences("other"),[])
        self.assertFalse(e["runnable"])
        path=self.root/"data"/"p"/"v2"/(v["file_sha256"]+".parquet")
        path.write_bytes(b"tampered")
        with self.assertRaises(ValueError):self.reg.load_typed("p",v["version_id"])
    def test_other_types_and_ancestry_collision(self):
        a=import_rows("p",NS,"calibration","FIT",H,[dict(id="c",group="c",role="FIT",origin="fixture",source="cal")])
        v=self.publish(a)
        with self.assertRaises(ValueError):self.reg.legacy_typed_view("p",v["version_id"],"FIT_SOURCE_MANIFEST")
        self.assertNotIn("target",self.reg.export_typed("p",v["version_id"],"FIT_CALIBRATION_SOURCE_ONLY")["rows"][0])
        fit=asset([row("r","你好","မင်္ဂလာပါ")],source="b"*64)
        self.publish(fit)
        # Same original family and namespace, different role and input.
        held=asset([row("r","other","held","RETENTION")],"RETENTION",source="b"*64)
        with self.assertRaises(ValueError):self.publish(held)
