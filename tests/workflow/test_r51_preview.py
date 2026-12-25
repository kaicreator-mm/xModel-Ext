import unittest

from xmodel_ext.adapters.training_preview import catalog, preview
from xmodel_ext.contracts import ContractError, loads


def sample(**kw):
    return dict({"example": "hf18", "device": "V100", "preset": "轻量试配",
                 "data": "FIT", "overrides": {}}, **kw)


class PreviewTest(unittest.TestCase):
    def test_projection(self):
        for key, route in catalog()["examples"].items():
            with self.subTest(key=key):
                edits = {"rank": 13, "learning_rate": 0.0002, "max_steps": 9}
                plan = preview(sample(example=key, device=route["device"], overrides=edits))
                self.assertFalse(plan["runnable"] or route["runnable"])
                self.assertEqual(plan["namespace"], "engineering_fixture")
                self.assertIsNone(plan["estimate"])
                self.assertNotIn("consumed_overrides", plan)
                self.assertEqual(set(plan["mapped_parameters"]), set(edits))
                for name, trace in plan["mapped_parameters"].items():
                    self.assertEqual(trace["source"], "override")
                    for path in trace["targets"]:
                        target = plan["config"]
                        for part in path.split("."):
                            target = target[part]
                        self.assertEqual(target, edits[name] * (2 if path.endswith("alpha") else 1))
                if key == "trl":
                    self.assertTrue(plan["config"]["SFTConfig"]["use_cpu"])
                    self.assertEqual(plan["config"]["LoraConfig"], {"r": 13, "lora_alpha": 26})
                else:
                    self.assertEqual(plan["config"]["profile"], "7b" if key == "hf7" else "1.8b")
                    self.assertEqual(plan["config"]["lr"], edits["learning_rate"])

    def test_stable_effective_parameters(self):
        a = preview(sample())
        self.assertEqual(a, preview(dict(reversed(list(sample().items())))))
        self.assertEqual(a["mapped_parameters"]["rank"]["source"], "preset")
        self.assertEqual(a["identity"], preview(sample(overrides={"rank": 8}))["identity"])
        for change in (dict(example="hf7"), dict(preset="双向试配"), dict(overrides={"rank": 9}),
                       dict(overrides={"max_steps": 4}), dict(overrides={"learning_rate": 0.001})):
            self.assertNotEqual(a["identity"], preview(sample(**change))["identity"])

    def test_reject(self):
        for change in (dict(example="CPO"), dict(device="CPU"), dict(data="DEV_SELECTION"),
                       dict(data="RETENTION"), dict(preset="custom"), dict(runnable=True),
                       dict(overrides={"lr": 1}), dict(overrides={"rank": True}),
                       dict(overrides={"learning_rate": 0.02}), dict(overrides={"max_steps": 11}),
                       dict(overrides={"rank": 65}), dict(overrides={"learning_rate": 0}),
                       dict(overrides={"learning_rate": float("nan")})):
            with self.subTest(change=change), self.assertRaises(ContractError):
                preview(sample(**change))
        with self.assertRaises(ContractError):
            loads('{"rank": 12, "rank": 16}')
