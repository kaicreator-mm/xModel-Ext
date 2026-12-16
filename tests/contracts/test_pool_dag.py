import json,unittest
from pathlib import Path
from xmodel_ext.contracts.method_pool import METHODS
class PoolDagTests(unittest.TestCase):
    def test_topology_and_inheritance(self):
        p=Path(__file__).resolve().parents[2]/"docs/architecture/0.1.0/task-dag-r4.3-toolchain.json"
        d=json.loads(p.read_text());nodes={n["id"]:n for n in d["nodes"]}
        self.assertEqual(len(nodes),33)
        self.assertEqual(d["node_count"],len(nodes))
        self.assertEqual(d["edge_count"],sum(len(n["depends_on"]) for n in nodes.values()))
        self.assertEqual(d["parent_node_count"],16)
        self.assertEqual(d["original_formal_completed"],10)
        done=set()
        for layer in d["topological_layers"]:
            for i in layer:
                self.assertNotIn(i,done)
                self.assertTrue(set(nodes[i]["depends_on"])<=done)
            done.update(layer)
        self.assertEqual(done,set(nodes))
        for i in ("DF01","DF02","DF03","DF04","DF05","DF06","ST05"):
            self.assertEqual(nodes[i]["state"],"COMPLETE_SCOPED")
        for i in ("ST01","ST02","ST03","ST04"):
            self.assertEqual(set(nodes[i]["depends_on"]),{i+"."+str(j) for j in range(1,5)})
        self.assertTrue(all(m.owner in nodes for m in METHODS.values()))
if __name__=="__main__":unittest.main()
