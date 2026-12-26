import unittest
from types import SimpleNamespace

from xmodel_ext.adapters.quantization.engine import require_x86_quant_engine
from xmodel_ext.contracts import ContractError


class R6QuantEngineTests(unittest.TestCase):
    def test_x86_and_onednn_are_native_cpu_backends(self):
        for name in ("x86", "onednn"):
            with self.subTest(name=name):
                torch = SimpleNamespace(backends=SimpleNamespace(quantized=SimpleNamespace(engine=name)))
                self.assertEqual(require_x86_quant_engine(torch), name)

    def test_other_backend_is_rejected(self):
        torch = SimpleNamespace(backends=SimpleNamespace(quantized=SimpleNamespace(engine="qnnpack")))
        with self.assertRaises(ContractError):
            require_x86_quant_engine(torch)


if __name__ == "__main__":
    unittest.main()
