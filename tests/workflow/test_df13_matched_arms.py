"""DF13 matched-arms harness planning/ledger tests.

Tiny synthetic fixtures only: these tests exercise deterministic plan
construction, composition binding, score redaction, comparison binding and the
CLI preflight/dry-run path on CPU. They are NOT training evidence and never
touch a GPU or the real pilot bundle.
"""
import json
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts import (DatasetManifest, TrainingReceipt, canonical,
                                  digest, record_identity)
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.evaluation.directional import protocol_for, score
from xmodel_ext.evaluation.data_evolution import compare_data_arms
from xmodel_ext.workflow.df13_arms import (ARM_VIEWS, build_plan, link_comparison,
                                           load_pilot, main, open_registry, planned_supervised_tokens,
                                           redact_score, train_route, write_artifact)
from xmodel_ext.workflow.df13_cuda import cuda_preflight, require_finite_training_state

H = "a" * 64
NS = "engineering_fixture"



def toy_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 2, "x": 3, "y": 4}, unk_token="[UNK]"))
    t.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", eos_token="[EOS]")


def arm_rows(groups=6):
    rows = []
    for g in range(groups):
        rows.append(dict(id=f"g{g}-zh", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="zh-my", source=f"x{g}", target=f"y{g}"))
        rows.append(dict(id=f"g{g}-my", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="my-zh", source=f"y{g}", target=f"x{g}"))
    return rows


def eval_rows(role, groups=1):
    return [dict(id=f"{role.lower()}-{g}-zh", group=f"{role.lower()}-{g}", role=role,
                 origin="fixture", direction="zh-my", source="x", target="y")
            for g in range(groups)]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def make_pilot(root, fit, dev, ret):
    root.mkdir(parents=True)
    write_jsonl(root / "fit.candidate.jsonl", fit)
    write_jsonl(root / "dev_selection.candidate.jsonl", dev)
    write_jsonl(root / "retention.candidate.jsonl", ret)
    (root / "independent_eval.candidate.jsonl").write_text(
        '{"id":"SEALED-MARKER","note":"must never be read by the harness"}\n', encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"row_counts": {
        "FIT": len(fit), "DEV_SELECTION": len(dev), "RETENTION": len(ret),
        "INDEPENDENT_EVAL": 2}}), encoding="utf-8")
    return root


def make_student(root):
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (root / name).write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"fixture-weights")
    return root


def fake_layout(student_dir, rank=8):
    return ("q_proj", "v_proj"), H, 4


def build(student, pilot, tokenizer, *, max_steps=10, row_budget=8, groups=6):
    return build_plan(student, pilot, project="df13", namespace_id=NS, seed=7, rank=8,
                      learning_rate=1e-4, max_steps=max_steps, max_length=32,
                      row_budget=row_budget, near_threshold=.85, check_language=False,
                      dtype="float16", tokenizer=tokenizer, layout_fn=fake_layout)


class CompositionPlanTests(unittest.TestCase):
    def test_plan_deterministic_matched_and_sealed_free(self):
        tok = toy_tokenizer()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pilot = make_pilot(root / "pilot", arm_rows(), eval_rows("DEV_SELECTION", 2),
                               eval_rows("RETENTION"))
            student = make_student(root / "student")
            first = build(student, pilot, tok)
            second = build(student, pilot, tok)
            self.assertEqual(first["plan_id"], second["plan_id"])
            plan = first["plan"]
            self.assertEqual(plan["arms"]["reference"]["rows"], 12)
            self.assertEqual(plan["arms"]["teacher"]["rows"], 8)
            self.assertNotEqual(plan["arms"]["reference"]["row_ids"],
                                plan["arms"]["teacher"]["row_ids"])
            tolerance = plan["controls"]["token_tolerance"]
            self.assertEqual(tolerance, abs(first["planned"]["reference"] -
                                            first["planned"]["teacher"]))
            self.assertEqual(plan["controls"]["update_tolerance"], 0)
            self.assertEqual(digest(plan["controls"]), first["budget"].parameters_digest)
            self.assertFalse(plan["independent_eval_read"])
            self.assertFalse(plan["includes_reference_text"])
            self.assertIs(plan["pilot"]["sealed"]["read_by_harness"], False)
            self.assertNotIn("SEALED-MARKER", canonical(plan).decode())
            for arm in ARM_VIEWS:
                spec = first["specs"][arm]
                self.assertEqual(spec.arm, arm)
                self.assertEqual(spec.data.manifest.manifest_digest,
                                 plan["arms"][arm]["manifest_digest"])
                self.assertEqual(spec.route, "trl-peft-cuda-fp16-v1")

    def test_planned_tokens_sequential_cycle_and_bound(self):
        tok = toy_tokenizer()
        rows = arm_rows(2)
        total, counts = planned_supervised_tokens(rows, tok, max_length=32, max_steps=5)
        self.assertEqual(counts, [2, 2, 2, 2])
        self.assertEqual(total, 10)
        with self.assertRaises(ValueError):
            planned_supervised_tokens(rows, tok, max_length=3, max_steps=5)

    def test_load_pilot_sealed_never_read_and_counts_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            pilot = make_pilot(Path(d) / "pilot", arm_rows(2), eval_rows("DEV_SELECTION"),
                               eval_rows("RETENTION"))
            loaded = load_pilot(pilot)
            self.assertTrue(loaded["sealed"]["exists"])
            self.assertFalse(loaded["sealed"]["read_by_harness"])
            projection = {k: loaded[k] for k in ("namespace", "row_counts", "source_digests",
                                                 "manifest_digests", "sealed")}
            self.assertNotIn("SEALED-MARKER", canonical(projection).decode())
            self.assertNotIn("must never be read", canonical(projection).decode())
            manifest = json.loads((pilot / "manifest.json").read_text())
            manifest["row_counts"]["FIT"] = 5
            (pilot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pilot(pilot)

    def test_artifact_write_is_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            write_artifact(out, "x.json", {"a": 1})
            with self.assertRaises(ValueError):
                write_artifact(out, "x.json", {"a": 1})


class RedactionAndComparisonTests(unittest.TestCase):
    def scores(self, role):
        rows = eval_rows(role)
        view = "DEV_SELECTION_EVAL_ONLY" if role == "DEV_SELECTION" else "RETENTION_ONLY"
        manifest = DatasetManifest(digest({"namespace": NS, "role": role, "view": view,
                                           "source": H, "rows": rows}), role, view, NS)
        protocol = protocol_for(role, {"fixture": "df13-test"})
        return tuple(score(manifest, rows, H, protocol, model,
                           [dict(id=rows[0]["id"], text=output, status="COMPLETE")],
                           route_digest=H, controls={"max_new_tokens": 8})
                     for model, output in (("1" * 64, "reference-target-private"),
                                           ("2" * 64, "wrong-output-private")))

    def compare(self, controls, budget, r, c):
        return compare_data_arms(budget, r, c, *self.scores("DEV_SELECTION"),
                                 *self.scores("RETENTION"), controls=controls,
                                 baseline_actual_controls=controls,
                                 candidate_actual_controls=controls)

    def test_redact_score_strips_all_text(self):
        baseline, _ = self.scores("DEV_SELECTION")
        redacted = redact_score(baseline)
        raw = canonical(redacted).decode()
        self.assertNotIn("reference-target-private", raw)
        self.assertNotIn("wrong-output-private", raw)
        self.assertNotIn("reference-source-private", raw)
        self.assertEqual(redacted["result_digest"], baseline.receipt.result_digest)
        self.assertTrue(redacted["row_outcomes"][0]["id"].endswith("-zh"))
        self.assertFalse(redacted["includes_output_text"])

    def test_actual_comparison_binding_and_negative(self):
        from xmodel_ext.contracts import MatchedBudgetPlan
        controls = {"seed": 7, "rank": 4, "learning_rate": 1e-4, "max_steps": 2,
                    "trainable_parameters_digest": H, "token_tolerance": 0,
                    "update_tolerance": 0}
        budget = MatchedBudgetPlan(NS, H, "b" * 64, "c" * 64, "d" * 64, "e" * 64,
                                   digest(controls))
        r = TrainingReceipt(NS, record_identity(budget), "d" * 64, "b" * 64, "1" * 64, 2, 64, 7)
        c = TrainingReceipt(NS, record_identity(budget), "d" * 64, "c" * 64, "2" * 64, 2, 64, 7)
        result = self.compare(controls, budget, r, c)
        self.assertTrue(result["comparable"])
        self.assertNotIn("private", canonical(result).decode())
        self.assertEqual(result["adoption"], "NOT_DETERMINED")
        self.assertFalse(result["training_authorized"])
        negative = compare_data_arms(budget, r,
            TrainingReceipt(NS, record_identity(budget), "d" * 64, "c" * 64, "2" * 64, 2, 63, 7),
            *self.scores("DEV_SELECTION"), *self.scores("RETENTION"), controls=controls,
            baseline_actual_controls=controls, candidate_actual_controls=controls)
        self.assertFalse(negative["comparable"])
        self.assertIn("TOKENS", negative["reasons"])
        self.assertIsNone(negative["dev"])


class RegistryLinkTests(unittest.TestCase):
    def test_registry_link_round_trip_with_typed_fixtures(self):
        from xmodel_ext.contracts import MatchedBudgetPlan
        tok = toy_tokenizer()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pilot = make_pilot(root / "pilot", arm_rows(4), eval_rows("DEV_SELECTION"),
                               eval_rows("RETENTION"))
            student = make_student(root / "student")
            built = build(student, pilot, tok, max_steps=4, row_budget=4, groups=4)
            controls = built["controls"]
            base_digest = built["student"].content_digest
            artifacts = {"reference": "1" * 64, "teacher": "2" * 64}
            receipts = {}
            for arm in ARM_VIEWS:
                receipts[arm] = TrainingReceipt(NS, record_identity(built["budget"]),
                    base_digest, built["views"][arm].manifest.manifest_digest,
                    artifacts[arm], 4, built["planned"][arm], 7)
            scored = {}
            for role in ("DEV_SELECTION", "RETENTION"):
                view = built["pilot"]["views"][role]
                protocol = protocol_for(role, {"fixture": "df13-test"})
                scored[role] = tuple(score(view.manifest, view.rows, view.source_digest,
                    protocol, artifacts[arm],
                    [dict(id=r["id"], text=r["target"], status="COMPLETE") for r in view.rows],
                    route_digest=H, controls={"max_new_tokens": 8})
                    for arm in ARM_VIEWS)
            comparison = compare_data_arms(built["budget"], receipts["reference"],
                receipts["teacher"], scored["DEV_SELECTION"][0], scored["DEV_SELECTION"][1],
                scored["RETENTION"][0], scored["RETENTION"][1], controls=controls,
                baseline_actual_controls=controls, candidate_actual_controls=controls)
            registry = DatasetRegistry(str(root / "registry.db"), str(root / "assets"))
            from xmodel_ext.workflow.df13_arms import link_comparison
            training = {arm: {"result": {"artifact_digest": artifacts[arm]}}
                        for arm in ARM_VIEWS}
            link = link_comparison(registry, "df13", built, comparison, training)
            self.assertEqual(link["state"], "LINKED")
            self.assertEqual(link["experience"]["method"], "df13_matched_arms")
            self.assertEqual(link["experience"]["evidence_digest"], comparison["report_id"])
            versions = link["versions"]
            self.assertEqual(len(set(versions.values())), 4)
            candidate = registry.load_typed("df13", versions["candidate"])
            self.assertEqual({r["id"] for r in candidate.rows},
                             {r["id"] for r in built["selected_rows"]})
            experiences = registry.query_data_experiences("df13", method="df13_matched_arms")
            self.assertEqual(len(experiences), 1)
            self.assertIn("candidate_adapter=" + artifacts["teacher"],
                          experiences[0]["condition"])
            self.assertEqual(experiences[0]["evidence"]["comparison"]["report_id"],
                             comparison["report_id"])
            self.assertFalse(experiences[0]["evidence"]["comparison"]["includes_reference_text"])
            with self.assertRaises(ValueError):
                link_comparison(registry, "df13", built,
                                dict(comparison, report_id="0" * 64), training)


class CudaPolicyTests(unittest.TestCase):
    def test_nonfinite_training_state_is_retained_and_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d)
            (checkpoint / "trainer_state.json").write_text(
                '{"global_step":2,"log_history":[{"step":1,"grad_norm":Infinity},{"step":2,"loss":NaN}]}')
            with self.assertRaises(ValueError) as caught:
                require_finite_training_state(checkpoint)
            self.assertIn("not a valid matched arm", str(caught.exception))
            retained = json.loads((checkpoint / "nonfinite-metrics.json").read_text())
            self.assertEqual([x["value"] for x in retained["metrics"]], ["Infinity", "NaN"])

    def test_preflight_capability_policy(self):
        hold = cuda_preflight(None, dtype="float16")
        self.assertEqual(hold["state"], "HOLD")
        self.assertIn("CUDA_UNAVAILABLE", hold["reasons"])
        v100 = cuda_preflight({"capability": [7, 0]}, dtype="float16")
        self.assertEqual(v100["state"], "READY_FOR_EXPLICIT_GPU_RUN")
        self.assertEqual(v100["route"], "trl-peft-cuda-fp16-v1")
        bf16 = cuda_preflight({"capability": [7, 0]}, dtype="bfloat16")
        self.assertEqual(bf16["state"], "HOLD")
        self.assertIn("DTYPE_CAPABILITY_NOT_MET", bf16["reasons"])
        ampere = cuda_preflight({"capability": [8, 0]}, dtype="bfloat16")
        self.assertEqual(ampere["state"], "READY_FOR_EXPLICIT_GPU_RUN")
        self.assertEqual(train_route("float16"), "trl-peft-cuda-fp16-v1")
        self.assertEqual(train_route("float32"), "trl-peft-cuda-fp32-v1")
        fp32 = cuda_preflight({"capability": [7, 0]}, dtype="float32")
        self.assertEqual(fp32["state"], "READY_FOR_EXPLICIT_GPU_RUN")
        self.assertEqual(fp32["route"], "trl-peft-cuda-fp32-v1")
        with self.assertRaises(ValueError):
            train_route("int8")


class CliPreflightTests(unittest.TestCase):
    def real_student(self, root):
        from transformers import PreTrainedTokenizerFast, Qwen3Config
        root.mkdir(parents=True)
        Qwen3Config(vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    max_position_embeddings=128, pad_token_id=1, eos_token_id=2,
                    use_cache=False).save_pretrained(root)
        toy_tokenizer().save_pretrained(root)
        (root / "model.safetensors").write_bytes(b"fixture-weights")
        return root

    def args(self, cmd, student, pilot, out, extra=()):
        return [cmd, "--student", str(student), "--pilot", str(pilot), "--out", str(out),
                "--project", "df13", "--max-steps", "4", "--row-budget", "4",
                "--max-length", "32", "--no-language-check", *extra]

    def test_registry_root_is_created_before_sqlite_open(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "new" / "registry"
            registry = open_registry(root)
            self.assertTrue(root.is_dir())
            self.assertTrue((root / "registry.db").is_file())
            self.assertEqual(registry.root, root)

    def test_preflight_dry_run_and_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            student = self.real_student(root / "student")
            pilot = make_pilot(root / "pilot", arm_rows(3), eval_rows("DEV_SELECTION"),
                               eval_rows("RETENTION"))
            self.assertEqual(main(self.args("preflight", student, pilot, root / "pre")), 0)
            plan = json.loads((root / "pre" / "plan.json").read_text())
            self.assertEqual(plan["plan"]["arms"]["teacher"]["rows"], 4)
            state = json.loads((root / "pre" / "preflight.json").read_text())
            self.assertEqual(state["state"], "PLAN_VALID_CPU_ONLY")
            self.assertEqual(main(self.args("run", student, pilot, root / "dry",
                                            ["--dry-run"])), 0)
            dry = json.loads((root / "dry" / "dry_run.json").read_text())
            self.assertEqual(dry["state"], "PLAN_VALID_NO_GPU")
            self.assertIn("compare_data_arms", dry["would_execute"])
            with self.assertRaises(SystemExit):
                main(self.args("run", student, pilot, root / "refused"))
            self.assertFalse((root / "refused").exists())


if __name__ == "__main__":
    unittest.main()
