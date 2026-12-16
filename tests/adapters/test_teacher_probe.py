import unittest
from types import SimpleNamespace

import torch
from xmodel_ext.adapters.teacher_probe import (backend_inventory, hosted_teacher_capabilities,
                                             probe_local_teacher)


class TinyTeacher(torch.nn.Module):
    def __init__(self, invalid=False):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8)
        self.invalid = invalid

    def forward(self, input_ids, output_hidden_states, return_dict):
        hidden = self.embedding(input_ids)
        logits = self.head(hidden)
        if self.invalid:
            logits = logits * float("nan")
        return SimpleNamespace(logits=logits, hidden_states=(hidden,))


class TeacherProbeTests(unittest.TestCase):
    def probe(self, model, student="a" * 64):
        return probe_local_teacher(model, torch.tensor([[1, 2, 3]]),
                                   teacher_tokenizer_digest="a" * 64,
                                   student_tokenizer_digest=student,
                                   teacher_subject_digest="b" * 64, route_digest="c" * 64)

    def test_hosted_contract(self):
        hosted = hosted_teacher_capabilities("deepseek-chat-v1")
        self.assertEqual(hosted["logits"], "UNSUPPORTED_BY_ADAPTER")
        self.assertEqual(hosted["hidden_states"], "UNSUPPORTED_BY_ADAPTER")
        self.assertEqual(hosted["responses"], "DECLARED_NOT_WITNESSED")
        self.assertFalse(hosted["runnable"])
        self.assertEqual(hosted_teacher_capabilities("other_hosted")["logits"], "UNKNOWN")

    def test_native_forward(self):
        model = TinyTeacher()
        model.train()
        model.head.eval()
        result = self.probe(model)
        self.assertEqual(result["logits_shape"], [1, 3, 8])
        self.assertEqual(result["hidden_shape"], [1, 3, 4])
        self.assertTrue(result["token_kd_candidate"])
        self.assertTrue(model.training)
        self.assertFalse(model.head.training)
        self.assertFalse(result["training_authorized"])
        self.assertFalse(result["fit_admission"])
        self.assertNotIn("input_ids", result)
        self.assertEqual(len(result["evidence_digest"]), 64)

    def test_mismatch_and_nonfinite(self):
        self.assertFalse(self.probe(TinyTeacher(), "d" * 64)["token_kd_candidate"])
        invalid = self.probe(TinyTeacher(invalid=True))
        self.assertEqual(invalid["logits"], "INVALID_OR_UNAVAILABLE")
        self.assertFalse(invalid["token_kd_candidate"])

    def test_inventory_is_not_qualification(self):
        result = backend_inventory()
        self.assertTrue(result["packages"]["torch"]["discoverable"])
        self.assertFalse(result["runnable"])

    def test_reject_dtype(self):
        with self.assertRaises(ValueError):
            self.probe(TinyTeacher().half())


if __name__ == "__main__":
    unittest.main()
