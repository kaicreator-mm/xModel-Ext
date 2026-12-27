"""R6 02B model detail & lineage tests (offline CPU only; no network/GPU/weight load).

All fixtures are synthetic local files with real safetensors / GGUF headers.
"""
from __future__ import annotations

import json
import math
import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from xmodel_ext.contracts import ContractError, digest
from xmodel_ext.models.inspector import inspect_structure
from xmodel_ext.models.lineage import (
    CARD_SCHEMA,
    DETAIL_SCHEMA,
    LINEAGE_SCHEMA,
    ModelLineageError,
    ModelNotFoundError,
    build_model_card,
    build_model_detail,
    build_model_lineage,
    build_model_summary,
    compare_model_details,
    list_model_summaries,
    normalize_model_ref,
)
from xmodel_ext.models.registry import ModelImportRegistry, ModelRevision
from xmodel_ext.models.registry.artifacts import ArtifactRegistry

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


def write_safetensors(path, tensors):
    """tensors: iterable of (name, shape) or (name, shape, dtype)."""
    header = {}
    offset = 0
    for item in tensors:
        name, shape = item[0], list(item[1])
        dt = item[2] if len(item) > 2 else "F16"
        count = math.prod(shape) if shape else 1
        width = DTYPE_BYTES[dt]
        nbytes = count * width
        header[name] = {"dtype": dt, "shape": shape,
                        "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return path


def dense_tensors(layers=2, hidden=4, inter=8, vocab=16, dtype="F16", expert_count=0):
    out = [("model.embed_tokens.weight", [vocab, hidden], dtype)]
    for i in range(layers):
        p = f"model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"{p}.self_attn.{proj}.weight", [hidden, hidden], dtype))
        if expert_count:
            for e in range(expert_count):
                for w in ("w1", "w2", "w3"):
                    shape = [inter, hidden] if w != "w2" else [hidden, inter]
                    out.append((f"{p}.block_sparse_moe.experts.{e}.{w}.weight", shape, dtype))
            out.append((f"{p}.block_sparse_moe.gate.weight", [expert_count, hidden], dtype))
        else:
            out.append((f"{p}.mlp.gate_proj.weight", [inter, hidden], dtype))
            out.append((f"{p}.mlp.up_proj.weight", [inter, hidden], dtype))
            out.append((f"{p}.mlp.down_proj.weight", [hidden, inter], dtype))
        out.append((f"{p}.input_layernorm.weight", [hidden], dtype))
        out.append((f"{p}.post_attention_layernorm.weight", [hidden], dtype))
    out.append(("model.norm.weight", [hidden], dtype))
    out.append(("lm_head.weight", [vocab, hidden], dtype))
    return out


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def make_base_dir(base, name, *, model_id_type="llama", layers=2, hidden=4, inter=8,
                  vocab=16, dtype="F16", extra_cfg=None, extra_files=None, expert_count=0):
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": model_id_type, "architectures": ["LlamaForCausalLM"],
           "num_hidden_layers": layers, "hidden_size": hidden,
           "intermediate_size": inter, "num_attention_heads": 2, "num_key_value_heads": 2,
           "max_position_embeddings": 4096, "torch_dtype": dtype}
    if expert_count:
        cfg["num_local_experts"] = expert_count
        cfg["num_experts_per_tok"] = 2
        cfg["architectures"] = ["MixtralForCausalLM"]
    cfg.update(extra_cfg or {})
    write_json(d / "config.json", cfg)
    write_safetensors(d / "model.safetensors",
                      dense_tensors(layers, hidden, inter, vocab, dtype, expert_count))
    (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n# fixture\n", encoding="utf-8")
    for fname, content in (extra_files or {}).items():
        if isinstance(content, (dict, list)):
            write_json(d / fname, content)
        else:
            (d / fname).write_bytes(content if isinstance(content, bytes) else str(content).encode())
    return d


def make_adapter_dir(base, name, declared_base, *, rank=4, hidden=4, layers=2,
                     lora_in=None, extra_cfg=None, include_cfg=True, dtype="F16"):
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=True)
    acfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank * 2,
            "lora_dropout": 0.05, "bias": "none", "target_modules": ["q_proj", "v_proj"],
            "base_model_name_or_path": declared_base}
    acfg.update(extra_cfg or {})
    if include_cfg:
        write_json(d / "adapter_config.json", acfg)
    tensors = []
    in_dim = hidden if lora_in is None else lora_in
    for i in range(layers):
        for mod in ("q_proj", "v_proj"):
            stem = f"base_model.model.model.layers.{i}.self_attn.{mod}"
            tensors.append((f"{stem}.lora_A.weight", [rank, in_dim], dtype))
            tensors.append((f"{stem}.lora_B.weight", [hidden, rank], dtype))
    write_safetensors(d / "adapter_model.safetensors", tensors)
    (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return d


def ref_of(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def assert_dag(testcase, edges):
    adj = {}
    nodes = set()
    for e in edges:
        adj.setdefault(e["from"], set()).add(e["to"])
        nodes.update((e["from"], e["to"]))
    visiting, done = set(), set()

    def visit(n):
        testcase.assertNotIn(n, visiting, "lineage edges must be acyclic")
        if n in done:
            return
        visiting.add(n)
        for nxt in adj.get(n, ()):
            visit(nxt)
        visiting.remove(n)
        done.add(n)

    for n in sorted(nodes):
        visit(n)


def make_probe_receipt(asset_id, artifact_digest, fmt="BASE_MODEL", logits=(1, 3, 16)):
    body = {"scope": "ARTIFACT_NATIVE_RELOAD", "asset_id": asset_id,
            "artifact_digest": artifact_digest, "format": fmt, "finite": True,
            "logits_shape": list(logits), "selected_model_qualified": False}
    return {**body, "receipt_digest": digest(body)}


class LineageTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.state_root = self.base / "registry-state"
        self.store = ModelImportRegistry(self.state_root, approved_roots=[self.base])
        self._req_counter = 0

    def import_dir(self, d, *, pid="p1", model_id=None, entity_id=None, artifact_kind=None):
        pv = self.store.preview({"kind": "local", "locator": str(d)}, project_id=pid, artifact_kind=artifact_kind)
        self.assertTrue(pv["usable"], f"preview unusable: {pv['errors']}")
        self._req_counter += 1
        return self.store.commit(pv, project_id=pid, model_id=model_id, id=entity_id,
                                 request_key=f"req-{pid}-{self._req_counter}")


class CompleteModelTests(LineageTestBase):
    def test_complete_model_card_and_lineage_parity_with_inspector(self):
        d = make_base_dir(self.base, "full-base", dtype="BF16", layers=2, hidden=4)
        rev = self.import_dir(d, model_id="org/full-base", entity_id="FullBase")
        dref = ref_of(rev)
        detail = build_model_detail(dref, registry=self.store)
        self.assertEqual(detail["schema"], DETAIL_SCHEMA)
        self.assertEqual(detail["card"]["schema"], CARD_SCHEMA)
        self.assertEqual(detail["lineage"]["schema"], LINEAGE_SCHEMA)
        self.assertEqual(detail["ref"], dref)

        card = detail["card"]
        self.assertEqual(card["artifact_kind"], "BASE_WEIGHTS")
        self.assertEqual(card["model_id"], "org/full-base")
        self.assertEqual(card["model_type"], "llama")
        self.assertEqual(card["license"], "apache-2.0")
        self.assertEqual(card["structure"]["family"], "DENSE_OR_UNSPECIFIED")
        self.assertTrue(card["structure"]["structure_known"])
        self.assertEqual(card["structure"]["state"], "COMPLETE_METADATA")
        self.assertIsNone(card["structure"]["unique_parameters"])
        self.assertIsNone(card["structure"]["active_parameters"])
        self.assertFalse(card["quantization"]["quantized"])
        self.assertFalse(card["moe"]["is_moe"])
        self.assertIsNone(card["adapter"])
        self.assertFalse(card["runnable"])
        self.assertFalse(card["training_authorized"])
        self.assertEqual(card["native_load"], "NOT_RUN")

        # Cross-check exact stored elements against existing inspector output.
        insp = inspect_structure(str(d))
        self.assertEqual(card["structure"]["stored_elements"], insp["stored_elements"])
        self.assertEqual(card["structure"]["tensor_count"],
                         sum(x["tensor_count"] for x in insp["distribution"]))

        layers = detail["layers"]
        self.assertEqual(layers["state"], "OBSERVED")
        self.assertTrue(layers["complete"])
        self.assertEqual(layers["layer_count"], 2)
        self.assertEqual([r["index"] for r in layers["items"]], [0, 1])
        l0 = layers["items"][0]
        self.assertEqual(l0["module"], "model.layers.0")
        self.assertEqual(l0["dtypes"], ["BF16"])
        self.assertEqual(l0["precision"], "BF16")
        self.assertIsNone(l0["unique_parameters"])
        self.assertEqual(l0["categories"]["attention"], 4 * 16)
        self.assertEqual(l0["categories"]["ffn"], 3 * 32)
        self.assertEqual(layers["indexed_stored_elements"] + layers["non_layer_stored_elements"],
                         card["structure"]["stored_elements"])
        self.assertTrue(any(g["module"] == "model.embed_tokens" for g in layers["non_layer"]))

        lineage = detail["lineage"]
        self.assertTrue(lineage["complete"])
        self.assertEqual(lineage["base_state"], "ROOT_BASE")
        self.assertEqual(lineage["base_ref"], dref)
        self.assertEqual(lineage["edges"], [])
        self.assertEqual(lineage["rejected_edges"], [])
        self.assertEqual(lineage["cycles"], [])
        self.assertEqual(lineage["immediate_parent"]["state"], "NONE")

        self.assertEqual(detail["files"]["state"], "PRESENT_SIZE_MATCH")
        self.assertTrue(all(f["present_on_disk"] is True for f in detail["files"]["items"]))
        for f in detail["files"]["items"]:
            self.assertFalse(f["link"]["enabled"])
            self.assertTrue(f["link"]["reason"])
            self.assertIsNone(f["link"]["href"])

        self.assertEqual(detail["versions"]["current_revision"], 1)
        self.assertEqual(len(detail["versions"]["items"]), 1)
        self.assertTrue(detail["versions"]["items"][0]["is_requested"])
        self.assertTrue(detail["versions"]["items"][0]["link"]["enabled"])
        self.assertTrue(detail["versions"]["items"][0]["href"].startswith("#/projects/p1/models/"))

        self.assertEqual(detail["training"]["state"], "UNKNOWN")
        self.assertIsNone(detail["training"]["hyperparameters"])
        self.assertTrue(detail["training"]["reasons"])
        self.assertEqual(detail["evaluation"]["state"], "UNEVALUATED")
        self.assertEqual(detail["data"]["state"], "NONE_RECORDED")
        self.assertEqual(detail["trial"]["state"], "NO_VERIFIED_RECEIPT")
        self.assertFalse(detail["trial"]["link"]["enabled"])
        self.assertEqual(detail["trial"]["link"]["status"], "NOT_CONNECTED")
        self.assertTrue(detail["trial"]["link"]["reason"])
        self.assertFalse(detail["export"]["link"]["enabled"])
        self.assertTrue(detail["export"]["link"]["reason"])
        self.assertFalse(detail["links"]["train"]["enabled"])
        self.assertTrue(detail["links"]["train"]["reason"])
        self.assertFalse(detail["links"]["compare"]["enabled"])
        self.assertTrue(detail["links"]["compare"]["reason"])
        self.assertFalse(detail["links"]["parent"]["enabled"])
        self.assertTrue(detail["links"]["parent"]["reason"])

        # Pure deterministic digests + convenience single-section builders.
        again = build_model_detail(dref, registry=self.store)
        self.assertEqual(detail["detail_digest"], again["detail_digest"])
        self.assertEqual(detail["card"]["card_digest"], again["card"]["card_digest"])
        self.assertEqual(build_model_card(dref, registry=self.store), card)
        self.assertEqual(build_model_lineage(dref, registry=self.store), lineage)
        self.assertEqual(detail["card"]["card_digest"],
                         digest({k: v for k, v in card.items() if k != "card_digest"}))
        self.assertEqual(detail["lineage"]["lineage_digest"],
                         digest({k: v for k, v in lineage.items() if k != "lineage_digest"}))

        # Accepts RevisionRef, ModelRevision and str refs.
        self.assertEqual(build_model_detail(rev.ref, registry=self.store)["ref"], dref)
        self.assertEqual(build_model_detail(rev, registry=self.store)["ref"], dref)

    def test_deep_link_and_version_history(self):
        d1 = make_base_dir(self.base, "ver-src-1", layers=1)
        d2 = make_base_dir(self.base, "ver-src-2", layers=2)
        r1 = self.import_dir(d1, model_id="org/ver-base", entity_id="VerBase")
        r2 = self.import_dir(d2, model_id="org/ver-base", entity_id="VerBase")
        self.assertEqual(r2["revision"], 2)
        self.assertEqual(self.store.list_models("p1")[0]["revision"], 2)

        d_old = build_model_detail({"project_id": "p1", "kind": "model", "id": "VerBase",
                                    "revision": 1}, registry=self.store)
        self.assertEqual(d_old["ref"]["revision"], 1)
        self.assertEqual(d_old["ref"]["digest"], r1["digest"])
        vitems = d_old["versions"]["items"]
        self.assertEqual([v["ref"]["revision"] for v in vitems], [2, 1])
        self.assertTrue(vitems[0]["is_current"])
        self.assertFalse(vitems[0]["is_requested"])
        self.assertFalse(vitems[1]["is_current"])
        self.assertTrue(vitems[1]["is_requested"])
        self.assertIn("revision=1", vitems[1]["href"])
        self.assertEqual(d_old["layers"]["layer_count"], 1)
        self.assertEqual(d_old["layers"]["items"][0]["dtypes"], ["F16"])
        self.assertEqual(len(d_old["versions"]["items"][1]["ref"]["digest"]), 64)

        # Unknown pinned root revision is a clean KeyError-family miss (HTTP 404).
        with self.assertRaises(KeyError):
            build_model_detail({"project_id": "p1", "id": "VerBase", "revision": 99},
                               registry=self.store)
        with self.assertRaises(KeyError):
            build_model_detail({"project_id": "p1", "id": "missing-entity"}, registry=self.store)

    def test_file_link_capability_and_controlled_href(self):
        d = make_base_dir(self.base, "cap-base")
        rev = self.import_dir(d, model_id="org/cap-base")
        detail = build_model_detail(ref_of(rev), registry=self.store,
                                    capabilities={"file_read": True, "compare": True})
        for f in detail["files"]["items"]:
            self.assertTrue(f["link"]["enabled"], f)
            self.assertTrue(f["link"]["href"].startswith("/api/v1/projects/p1/"))
            self.assertNotIn(str(d), f["link"]["href"])
            self.assertNotIn("\\", f["link"]["href"])
        self.assertTrue(detail["links"]["compare"]["enabled"])
        self.assertIsNone(detail["links"]["compare"]["reason"])

    def test_deleted_shard_marks_live_missing_and_blocks_trial_export(self):
        tensors = [("model.embed_tokens.weight", [16, 4]),
                   ("model.layers.0.q_proj.weight", [4, 4]),
                   ("model.layers.1.q_proj.weight", [4, 4])]
        d = self.base / "shardy"
        d.mkdir()
        write_json(d / "config.json", {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 4})
        write_safetensors(d / "model-00001-of-00002.safetensors", tensors[:2])
        write_safetensors(d / "model-00002-of-00002.safetensors", tensors[2:])
        write_json(d / "model.safetensors.index.json", {
            "metadata": {"total_size": 80},
            "weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                           "model.layers.0.q_proj.weight": "model-00001-of-00002.safetensors",
                           "model.layers.1.q_proj.weight": "model-00002-of-00002.safetensors"}})
        rev = self.import_dir(d, model_id="org/shardy")
        self.assertEqual(rev["expected_shard_count"], 2)
        (d / "model-00002-of-00002.safetensors").unlink()

        detail = build_model_detail(ref_of(rev), registry=self.store,
                                    capabilities={"trial": True, "export": True})
        self.assertEqual(detail["files"]["state"], "MISSING_OR_CHANGED")
        self.assertIn("model-00002-of-00002.safetensors", detail["files"]["missing_shards"])
        self.assertEqual(detail["layers"]["state"], "PARTIAL")
        self.assertFalse(detail["layers"]["complete"])
        self.assertIsNone(detail["card"]["structure"]["stored_elements"])
        self.assertIsNone(detail["card"]["structure"]["payload_bytes"])
        # Observed layer 0 is still reported from real headers, never guessed zeros.
        self.assertEqual([r["index"] for r in detail["layers"]["items"]], [0])
        self.assertFalse(detail["trial"]["link"]["enabled"])
        self.assertIn("MODEL_BYTES_MISSING_OR_CHANGED", detail["trial"]["link"]["reasons"])
        self.assertFalse(detail["export"]["link"]["enabled"])

        # Opt-in full byte verification also fails closed.
        rechecked = build_model_detail(ref_of(rev), registry=self.store, verify_bytes=True)
        self.assertFalse(rechecked["card"]["bytes_verified"])
        self.assertTrue(rechecked["card"]["verification"]["checked"])
        self.assertTrue(rechecked["card"]["verification"]["rechecked"])

    def test_list_summaries_and_summary_links(self):
        d1 = make_base_dir(self.base, "s1")
        da = make_adapter_dir(self.base, "sa", "org/s1")
        r1 = self.import_dir(d1, model_id="org/s1", entity_id="s1")
        ra = self.import_dir(da, model_id="org/sa", entity_id="sa")
        summaries = list_model_summaries("p1", registry=self.store)
        self.assertEqual(summaries["count"], 2)
        only_ad = list_model_summaries("p1", registry=self.store, artifact_kind="ADAPTER")
        self.assertEqual(only_ad["count"], 1)
        self.assertEqual(only_ad["items"][0]["ref"]["id"], ra["id"])
        by_q = list_model_summaries("p1", registry=self.store, query="org/s1")
        self.assertEqual(by_q["count"], 1)
        self.assertEqual(by_q["items"][0]["ref"]["id"], r1["id"])
        one = build_model_summary(r1, is_current=True)
        self.assertTrue(one["link"]["enabled"])
        self.assertTrue(one["detail_href"].startswith("#/projects/p1/models/"))
        self.assertFalse(one["runnable"])


class AdapterAndWrongBaseTests(LineageTestBase):
    def test_adapter_with_resolved_base_full_chain(self):
        db = make_base_dir(self.base, "real-base", layers=2, hidden=4)
        da = make_adapter_dir(self.base, "good-adapter", "org/real-base", rank=4, hidden=4)
        rb = self.import_dir(db, model_id="org/real-base", entity_id="RealBase")
        ra = self.import_dir(da, model_id="org/good-adapter", entity_id="GoodAdapter")
        detail = build_model_detail(ref_of(ra), registry=self.store)
        card, lin = detail["card"], detail["lineage"]
        self.assertEqual(card["artifact_kind"], "ADAPTER")
        self.assertIsNotNone(card["adapter"])
        self.assertEqual(card["adapter"]["peft_type"], "LORA")
        self.assertEqual(card["adapter"]["rank"], 4)
        self.assertEqual(card["adapter"]["base_model_name_or_path"], "org/real-base")
        expected_lora = 2 * 2 * (4 * 4 + 4 * 4)  # layers * modules * (A + B)
        self.assertEqual(card["adapter"]["lora_trainable_elements"], expected_lora)
        # Adapter per-layer view reports adapter LoRA header elements.
        self.assertEqual(detail["layers"]["state"], "OBSERVED")
        self.assertEqual(detail["layers"]["layer_count"], 2)
        self.assertEqual(detail["layers"]["items"][0]["stored_elements"], 2 * (4 * 4 + 4 * 4))

        self.assertTrue(lin["complete"])
        self.assertTrue(lin["requires_parent"])
        self.assertEqual(lin["base_state"], "RESOLVED")
        self.assertEqual(lin["base_ref"], ref_of(rb))
        self.assertEqual(lin["immediate_parent"]["state"], "RESOLVED")
        self.assertEqual(lin["immediate_parent"]["ref"], ref_of(rb))
        self.assertEqual(len(lin["edges"]), 1)
        self.assertEqual(lin["edges"][0]["state"], "RESOLVED")
        self.assertTrue(lin["edges"][0]["resolved"])
        self.assertEqual(lin["chain"][0], lin["root_node_id"])
        self.assertEqual(len(lin["chain"]), 2)
        self.assertEqual(lin["root_to_base"][0], lin["chain"][1])
        self.assertTrue(detail["links"]["parent"]["enabled"])
        assert_dag(self, lin["edges"])

        # Trial with capability is allowed once base and bytes are sound.
        dt = build_model_detail(ref_of(ra), registry=self.store, capabilities={"trial": True})
        self.assertTrue(dt["trial"]["link"]["enabled"], dt["trial"]["link"])

    def test_missing_parent_adapter_never_falls_back_to_other_or_cross_project_base(self):
        # Distractor base in same project AND a matching-name base in another project.
        db_other = make_base_dir(self.base, "other-base", layers=2, hidden=4)
        db_p2 = make_base_dir(self.base, "p2-base", layers=2, hidden=4)
        rb_other = self.import_dir(db_other, pid="p1", model_id="org/other-base", entity_id="OtherBase")
        self.import_dir(db_p2, pid="p2", model_id="org/missing-base-7b", entity_id="P2Base")
        da = make_adapter_dir(self.base, "orphan-adapter", "org/missing-base-7b")
        ra = self.import_dir(da, pid="p1", model_id="org/orphan-adapter", entity_id="OrphanAdapter")

        detail = build_model_detail(ref_of(ra), registry=self.store, capabilities={"trial": True})
        card, lin = detail["card"], detail["lineage"]
        self.assertEqual(card["artifact_kind"], "ADAPTER")
        self.assertEqual(card["adapter"]["base_model_name_or_path"], "org/missing-base-7b")
        self.assertFalse(lin["complete"])
        self.assertTrue(lin["requires_parent"])
        self.assertEqual(lin["base_state"], "MISSING_PARENT")
        self.assertIsNone(lin["base_ref"])
        self.assertEqual(lin["immediate_parent"]["state"], "MISSING")
        self.assertIsNone(lin["immediate_parent"]["ref"])
        self.assertIsNone(lin["base_model"]["ref"])
        self.assertFalse(lin["base_model"]["resolved"])
        self.assertEqual(len(lin["edges"]), 1)
        self.assertEqual(lin["edges"][0]["state"], "MISSING")
        self.assertFalse(lin["edges"][0]["resolved"])
        missing_nodes = [n for n in lin["nodes"] if not n["resolved"]]
        self.assertEqual(len(missing_nodes), 1)
        self.assertEqual(missing_nodes[0]["state"], "MISSING_PARENT")
        self.assertIsNone(missing_nodes[0]["ref"])
        self.assertIn("org/missing-base-7b", missing_nodes[0]["label"])
        self.assertIn(missing_nodes[0]["node_id"], lin["chain"])

        all_ids = {n["model_id"] for n in lin["nodes"] if n["model_id"]}
        self.assertNotIn("org/other-base", all_ids)
        self.assertNotIn(rb_other["id"], {n["ref"]["id"] for n in lin["nodes"] if n["ref"]})
        for n in lin["nodes"]:
            if n["ref"]:
                self.assertEqual(n["ref"]["project_id"], "p1")
        self.assertIn("MISSING_PARENT", lin["issues"])

        # Even when trial capability is connected, missing base blocks trial with reason.
        self.assertFalse(detail["trial"]["link"]["enabled"])
        self.assertEqual(detail["trial"]["link"]["status"], "BLOCKED")
        self.assertIn("BASE_MODEL_UNRESOLVED", detail["trial"]["link"]["reasons"])
        self.assertTrue(detail["trial"]["link"]["reason"])
        self.assertFalse(detail["links"]["parent"]["enabled"])
        self.assertTrue(detail["links"]["parent"]["reason"])

        # Card + Lineage alone also succeed without raising.
        self.assertEqual(build_model_card(ref_of(ra), registry=self.store)["lineage_summary"]["base_state"],
                         "MISSING_PARENT")
        self.assertFalse(build_model_lineage(ref_of(ra), registry=self.store)["complete"])

    def test_adapter_without_declared_base_is_still_missing_parent(self):
        d = make_adapter_dir(self.base, "no-base-field", None)
        ra = self.import_dir(d, model_id="org/no-base-adapter", entity_id="NoBaseAdapter")
        lin = build_model_lineage(ref_of(ra), registry=self.store)
        self.assertFalse(lin["complete"])
        self.assertEqual(lin["base_state"], "MISSING_PARENT")
        self.assertIsNone(lin["base_ref"])
        self.assertEqual(lin["immediate_parent"]["state"], "MISSING")

    def test_explicit_wrong_base_declared_mismatch_rejected_without_fallback(self):
        rb_real = self.import_dir(make_base_dir(self.base, "real-base"), model_id="org/real-base", entity_id="RealBase")
        rb_wrong = self.import_dir(make_base_dir(self.base, "wrong-base"), model_id="org/wrong-base", entity_id="WrongBase")
        da = make_adapter_dir(self.base, "conflicted-adapter", "org/real-base")
        ra = self.import_dir(da, model_id="org/conflicted", entity_id="Conflicted")

        detail = build_model_detail(ref_of(ra), registry=self.store, parent_ref=ref_of(rb_wrong))
        lin = detail["lineage"]
        self.assertFalse(lin["complete"])
        self.assertEqual(lin["base_state"], "REJECTED_WRONG_BASE")
        self.assertIsNone(lin["base_ref"])
        self.assertEqual(lin["immediate_parent"]["state"], "REJECTED")
        self.assertIsNone(lin["immediate_parent"]["ref"])
        # Neither the wrong explicit candidate nor the declared alternative is auto-bound.
        resolved_non_root = [n for n in lin["nodes"] if n["resolved"] and n["node_id"] != lin["root_node_id"]]
        self.assertEqual(resolved_non_root, [])
        self.assertFalse(any(e["state"] == "RESOLVED" for e in lin["edges"]))
        self.assertEqual(len(lin["rejected_edges"]), 1)
        rej = lin["rejected_edges"][0]
        self.assertIn("DECLARED_BASE_MISMATCH", rej["reasons"])
        self.assertFalse(rej["resolved"])
        self.assertEqual(rej["candidate"]["model_id"], "org/wrong-base")
        self.assertTrue(rej["message"])
        self.assertIn("REJECTED_WRONG_BASE", lin["issues"])
        self.assertFalse(build_model_detail(ref_of(ra), registry=self.store,
                                            parent_ref=ref_of(rb_wrong), capabilities={"trial": True})["trial"]["link"]["enabled"])

    def test_explicit_parent_revision_digest_project_and_clue_guards(self):
        rb = self.import_dir(make_base_dir(self.base, "guard-base"), model_id="org/guard-base", entity_id="GuardBase")
        da = make_adapter_dir(self.base, "guard-adapter", "org/guard-base")
        ra = self.import_dir(da, model_id="org/guard-adapter", entity_id="GuardAdapter")
        base_ref = ref_of(rb)

        # Wrong digest pin -> rejected, never silently re-pinned to latest.
        bad_digest = dict(base_ref, digest=HEX_A if base_ref["digest"] != HEX_A else HEX_B)
        lin = build_model_lineage(ref_of(ra), registry=self.store, parent_ref=bad_digest)
        self.assertIsNone(lin["base_ref"])
        self.assertEqual(lin["base_state"], "REJECTED_WRONG_BASE")
        self.assertIn("PARENT_DIGEST_MISMATCH", lin["rejected_edges"][0]["reasons"])

        # Non-existent revision pin -> revision mismatch reason, not another revision.
        bad_rev = dict(base_ref, revision=99)
        lin = build_model_lineage(ref_of(ra), registry=self.store, parent_ref=bad_rev)
        self.assertIsNone(lin["base_ref"])
        self.assertIn("PARENT_REVISION_MISMATCH", lin["rejected_edges"][0]["reasons"])

        # Cross-project ref -> rejected even if id exists in p2.
        self.import_dir(make_base_dir(self.base, "p2-guard-base"), pid="p2",
                        model_id="org/guard-base", entity_id="GuardBase")
        cross_ref = dict(base_ref, project_id="p2")
        lin = build_model_lineage(ref_of(ra), registry=self.store, parent_ref=cross_ref)
        self.assertIsNone(lin["base_ref"])
        self.assertIn("CROSS_PROJECT_PARENT", lin["rejected_edges"][0]["reasons"])
        for n in lin["nodes"]:
            if n["ref"]:
                self.assertEqual(n["ref"]["project_id"], "p1")

        # Self parent -> rejected, no self loop.
        lin = build_model_lineage(ref_of(ra), registry=self.store, parent_ref=ref_of(ra))
        self.assertIsNone(lin["base_ref"])
        self.assertFalse(lin["edges"])
        self.assertTrue(any("SELF_PARENT" in r["reasons"] for r in lin["rejected_edges"]))

        # Code clue cannot be a base model.
        clue_rev = self.store.commit(
            self.store.preview("https://github.com/org/model-code", project_id="p1"),
            project_id="p1")
        self.assertEqual(clue_rev.get("record_type"), "MODEL_CLUE")
        lin = build_model_lineage(ref_of(ra), registry=self.store, records=[clue_rev.to_dict()],
                                  parent_ref={"project_id": "p1", "id": clue_rev["clue_id"]})
        self.assertIsNone(lin["base_ref"])
        self.assertTrue(any("PARENT_IS_CODE_CLUE" in r["reasons"] for r in lin["rejected_edges"]))

    def test_cycle_rejected_and_edges_remain_dag(self):
        b1 = self.import_dir(make_base_dir(self.base, "cyc1"), model_id="org/cyc1", entity_id="CycOne")
        b2 = self.import_dir(make_base_dir(self.base, "cyc2"), model_id="org/cyc2", entity_id="CycTwo")
        edges = [
            {"child": {"id": b1["id"], "project_id": "p1"}, "parent": {"id": b2["id"], "project_id": "p1"},
             "transform": "merge"},
            {"child": {"id": b2["id"], "project_id": "p1"}, "parent": {"id": b1["id"], "project_id": "p1"},
             "transform": "merge"},
        ]
        detail = build_model_detail(ref_of(b1), registry=self.store, edges=edges)
        lin = detail["lineage"]
        assert_dag(self, lin["edges"])
        self.assertTrue(lin["cycles"])
        self.assertFalse(lin["complete"])
        self.assertTrue(any("LINEAGE_CYCLE" in r["reasons"] for r in lin["rejected_edges"]))
        # Non-cyclic part of chain (b1 -> b2) is preserved with transform provenance.
        self.assertEqual(len(lin["edges"]), 1)
        self.assertEqual(lin["edges"][0]["transform"], "merge")
        self.assertEqual(len(lin["chain"]), 2)

    def test_adapter_attention_lora_shape_mismatch_rejects_wrong_base(self):
        # Declared base id matches candidate model_id, but LoRA attention input dim disagrees with hidden_size.
        rb = self.import_dir(make_base_dir(self.base, "hid4-base", hidden=4),
                             model_id="org/shape-base", entity_id="ShapeBase")
        da = make_adapter_dir(self.base, "hid8-adapter", "org/shape-base", hidden=4, lora_in=8)
        ra = self.import_dir(da, model_id="org/hid8-adapter", entity_id="Hid8Adapter")
        detail = build_model_detail(ref_of(ra), registry=self.store, parent_ref=ref_of(rb))
        lin = detail["lineage"]
        self.assertIsNone(lin["base_ref"])
        self.assertFalse(lin["complete"])
        self.assertIn("ADAPTER_HIDDEN_SIZE_MISMATCH", lin["rejected_edges"][0]["reasons"])


class QuantizedAndMoeTests(LineageTestBase):
    def test_gptq_quantized_model_params_and_precision(self):
        d = self.base / "gptq-model"
        d.mkdir()
        write_json(d / "config.json", {
            "model_type": "llama", "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 16,
            "torch_dtype": "float16",
            "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128}})
        tensors = [
            ("model.embed_tokens.weight", [16, 8], "F16"),
            ("model.layers.0.self_attn.q_proj.qweight", [8, 8], "I32"),
            ("model.layers.0.self_attn.q_proj.qzeros", [1, 8], "I32"),
            ("model.layers.0.self_attn.q_proj.scales", [1, 8], "F16"),
            ("model.layers.1.self_attn.q_proj.qweight", [8, 8], "I32"),
            ("model.layers.1.self_attn.q_proj.qzeros", [1, 8], "I32"),
            ("model.layers.1.self_attn.q_proj.scales", [1, 8], "F16"),
            ("model.norm.weight", [8], "F16"),
        ]
        write_safetensors(d / "model.safetensors", tensors)
        (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        rev = self.import_dir(d, model_id="org/gptq-4bit", entity_id="GptqModel")
        detail = build_model_detail(ref_of(rev), registry=self.store)
        card = detail["card"]
        self.assertEqual(card["artifact_kind"], "QUANTIZED")
        q = card["quantization"]
        self.assertTrue(q["quantized"])
        self.assertEqual(q["quant_method"], "gptq")
        self.assertEqual(q["bits"], 4)
        self.assertEqual(q["group_size"], 128)
        self.assertIn("I32", q["weight_dtypes"])
        self.assertIn("I32", q["non_float_dtypes"])
        self.assertTrue(q["scales_or_qzeros_present"])
        self.assertEqual(q["non_float_tensor_count"], 4)
        self.assertEqual(q["non_float_stored_elements"], 2 * (64 + 8))
        self.assertEqual(q["declared_config"]["bits"], 4)

        # Quantized layer precision shows MIXED header dtypes (never config float16 guess).
        l0 = detail["layers"]["items"][0]
        self.assertEqual(l0["dtypes"], ["F16", "I32"])
        self.assertEqual(l0["precision"], "MIXED")
        self.assertEqual(l0["stored_elements"], 64 + 8 + 8)
        self.assertEqual(card["structure"]["estimated_weight_bytes"], {})

        # Quantized with known matching parent base links cleanly; mismatched hidden_size rejects.
        base_mismatch = self.import_dir(make_base_dir(self.base, "wrong-hid-base", hidden=16),
                                        model_id="org/qbase16", entity_id="QBase16")
        lin_bad = build_model_lineage(ref_of(rev), registry=self.store, parent_ref=ref_of(base_mismatch))
        self.assertIsNone(lin_bad["base_ref"])
        self.assertTrue(any("CONFIG_HIDDEN_SIZE_MISMATCH" in r["reasons"]
                            for r in lin_bad["rejected_edges"]))

        base_ok = self.import_dir(make_base_dir(self.base, "right-hid-base", hidden=8, layers=2),
                                  model_id="org/qbase8", entity_id="QBase8")
        lin_ok = build_model_lineage(ref_of(rev), registry=self.store, parent_ref=ref_of(base_ok))
        self.assertEqual(lin_ok["base_ref"], ref_of(base_ok))
        self.assertTrue(lin_ok["complete"])

    def test_quantized_unknown_bits_not_guessed(self):
        d = self.base / "quant-nobits"
        d.mkdir()
        write_json(d / "config.json", {"model_type": "llama", "num_hidden_layers": 1, "hidden_size": 4})
        write_safetensors(d / "model.safetensors", [("model.layers.0.qweight", [4, 4], "I8")])
        (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        rev = self.import_dir(d, model_id="org/quant-nobits", artifact_kind="QUANTIZED")
        q = build_model_detail(ref_of(rev), registry=self.store)["card"]["quantization"]
        self.assertTrue(q["quantized"])
        self.assertIsNone(q["bits"])
        self.assertIsNone(q["quant_method"])
        self.assertTrue(any("BITS" in n.upper() for n in q["notes"]))

    def test_moe_experts_and_shared_experts_and_mismatch(self):
        dm = make_base_dir(self.base, "moe-full", model_id_type="mixtral", layers=2, hidden=8,
                           inter=16, vocab=32, expert_count=4)
        rm = self.import_dir(dm, model_id="org/moe-full", entity_id="MoeFull")
        detail = build_model_detail(ref_of(rm), registry=self.store)
        card = detail["card"]
        self.assertTrue(card["moe"]["is_moe"])
        self.assertEqual(card["structure"]["family"], "MOE")
        self.assertEqual(card["moe"]["configured_experts"], 4)
        self.assertEqual(card["moe"]["experts_per_token"], 2)
        self.assertEqual(card["moe"]["expert_consistency"], "MATCH")
        self.assertEqual(card["moe"]["observed_expert_indices"], [0, 1, 2, 3])
        self.assertIsNone(card["moe"]["active_parameters"])
        self.assertIsNone(card["structure"]["active_parameters"])
        l0 = detail["layers"]["items"][0]
        self.assertEqual(l0["observed_expert_count"], 4)
        self.assertEqual(l0["expert_observation"], "NAMED_TENSORS")
        # 4 experts * 3 matrices * (16*8) = 1536
        self.assertEqual(l0["expert_elements"], 4 * 3 * 16 * 8)
        self.assertEqual(l0["shared_expert_elements"], 0)
        self.assertEqual(l0["expert_elements"] + l0["shared_expert_elements"] + l0["non_expert_elements"],
                         l0["stored_elements"])

        # Mismatch: config declares 4 experts but only experts 0 and 1 in tensors.
        tensors = [("model.embed_tokens.weight", [16, 8])]
        for i in range(2):
            for e in (0, 1):
                tensors.append((f"model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight", [16, 8]))
            tensors.append((f"model.layers.{i}.mlp.shared_experts.gate_proj.weight", [16, 8]))
        dp = self.base / "moe-partial-experts"
        dp.mkdir()
        write_json(dp / "config.json", {"model_type": "deepseek", "num_hidden_layers": 2,
                                        "hidden_size": 8, "num_local_experts": 4,
                                        "num_experts_per_tok": 1, "n_shared_experts": 1})
        write_safetensors(dp / "model.safetensors", tensors)
        rp = self.import_dir(dp, model_id="org/moe-partial")
        pd = build_model_detail(ref_of(rp), registry=self.store)
        self.assertTrue(pd["card"]["moe"]["is_moe"])
        self.assertEqual(pd["card"]["moe"]["configured_experts"], 4)
        self.assertEqual(pd["card"]["moe"]["expert_consistency"], "MISMATCH")
        self.assertEqual(pd["card"]["moe"]["configured_shared_experts"], 1)
        self.assertIn("EXPERT_COUNT_MISMATCH", pd["card"]["moe"]["issues"])
        l0 = pd["layers"]["items"][0]
        self.assertEqual(l0["observed_expert_count"], 2)
        self.assertEqual(l0["expert_elements"], 2 * 128)
        self.assertEqual(l0["shared_expert_elements"], 128)

    def test_gguf_quantized_tensor_types_and_kv_config(self):
        import numpy as np
        from gguf import GGUFWriter, GGMLQuantizationType
        d = self.base / "gguf-q"
        d.mkdir()
        p = d / "model.gguf"
        w = GGUFWriter(str(p), "llama")
        w.add_name("gguf-fixture")
        w.add_uint32("llama.block_count", 2)
        w.add_uint32("llama.embedding_length", 64)
        w.add_uint32("llama.expert_count", 0)
        w.add_uint32("llama.context_length", 2048)
        # Two F16 tensors and one Q8_0 tensor (34 bytes per 32 logical elements).
        w.add_tensor("token_embd.weight", np.zeros((8, 64), dtype=np.float16))
        w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
        q8_bytes = np.zeros((2 * 34,), dtype=np.uint8)
        w.add_tensor("blk.1.ffn_down.weight", q8_bytes, raw_shape=[2 * 34], raw_dtype=GGMLQuantizationType.Q8_0)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        rev = self.import_dir(d, model_id="org/gguf-q")
        detail = build_model_detail(ref_of(rev), registry=self.store)
        card, layers = detail["card"], detail["layers"]
        self.assertIn("gguf", card["formats"])
        self.assertIn("gguf", card["structure"]["formats"])
        self.assertEqual(card["config"]["basis"], "GGUF_METADATA")
        self.assertEqual(card["config"]["layers"], 2)
        self.assertEqual(card["config"]["hidden_size"], 64)
        self.assertEqual(card["config"]["context"], 2048)
        self.assertEqual(layers["state"], "OBSERVED")
        self.assertEqual(layers["basis"], "GGUF_TENSOR_HEADERS")
        self.assertEqual([r["index"] for r in layers["items"]], [0, 1])
        self.assertEqual(layers["items"][0]["module"], "blk.0")
        self.assertEqual(layers["items"][0]["dtypes"], ["F16"])
        l1 = layers["items"][1]
        self.assertEqual(l1["dtypes"], ["Q8_0"])
        self.assertEqual(l1["precision"], "Q8_0")
        self.assertEqual(l1["stored_elements"], 64)
        self.assertTrue(card["quantization"]["quantized"])
        self.assertIsNone(card["quantization"]["bits"])  # never guessed from filename/type
        # Windows memmap must be released so temp dir cleanup succeeds.


class UnknownStructureTests(LineageTestBase):
    def test_bin_weights_unknown_structure_not_guessed(self):
        d = self.base / "bin-only"
        d.mkdir()
        # Unknown config type, no standard layer tensor names, non-safetensors .bin weight.
        write_json(d / "config.json", {"model_type": "custom_unknown_arch_xyz", "foo": "bar"})
        (d / "pytorch_model.bin").write_bytes(b"\x80\x04fake-pickle-header-not-loaded" * 4)
        (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        pv = self.store.preview({"kind": "local", "locator": str(d)}, project_id="p1")
        self.assertTrue(pv["usable"], pv["errors"])
        rev = self.store.commit(pv, project_id="p1", model_id="org/bin-only", request_key="bin-1")
        detail = build_model_detail(ref_of(rev), registry=self.store)
        layers, st = detail["layers"], detail["card"]["structure"]
        self.assertEqual(layers["state"], "UNAVAILABLE")
        self.assertEqual(layers["items"], [])
        self.assertEqual(layers["non_layer"], [])
        self.assertIsNone(st["stored_elements"])
        self.assertIsNone(st["unique_parameters"])
        self.assertIsNone(st["active_parameters"])
        self.assertFalse(st["structure_known"])
        self.assertTrue(layers["reasons"])
        self.assertIsNone(st["payload_bytes"])
        self.assertEqual(detail["card"]["config"]["layers"], None)
        # Comparison against known model marks incomparable with None deltas, never zero.
        known = build_model_detail(ref_of(self.import_dir(make_base_dir(self.base, "known-dense"))),
                                   registry=self.store)
        cmp = compare_model_details(known, detail)
        self.assertFalse(cmp["comparable"])
        self.assertIsNone(cmp["stored_elements"]["right"])
        self.assertIsNone(cmp["stored_elements"]["delta"])
        self.assertTrue(cmp["reasons"])

    def test_unknown_model_type_with_observed_layers_is_not_moe_guessed(self):
        d = make_base_dir(self.base, "unknown-mt", model_id_type="mystery_model_99", layers=2)
        rev = self.import_dir(d, model_id="org/unknown-mt")
        detail = build_model_detail(ref_of(rev), registry=self.store)
        self.assertEqual(detail["card"]["structure"]["family"], "DENSE_OR_UNSPECIFIED")
        self.assertFalse(detail["card"]["moe"]["is_moe"])
        self.assertEqual(detail["layers"]["state"], "OBSERVED")
        self.assertEqual(detail["layers"]["layer_count"], 2)


class EvidenceLinksAndReceiptsTests(LineageTestBase):
    def test_training_data_evaluation_and_links_with_evidence(self):
        rev = self.import_dir(make_base_dir(self.base, "ev-base"),
                              model_id="org/ev-base", entity_id="EvBase")
        dref = ref_of(rev)
        params = {"learning_rate": 0.0002, "max_steps": 4, "rank": 8, "seed": 0}
        evidence = {
            "training": [{"run_id": "run-123", "plan_id": "plan-9", "method": "lora_sft",
                          "state": "COMPLETE", "parameters": params, "recipe_digest": HEX_A}],
            "datasets": [
                {"id": "ds-zhmy", "project_id": "p1", "kind": "dataset", "revision": 3,
                 "digest": HEX_B, "role": "FIT", "admission": "ADMITTED"},
                {"digest": HEX_C},
                {"id": "ds-other-proj", "project_id": "p2", "kind": "dataset"},
            ],
            "evaluations": [
                {"id": "ev-1", "evaluation_status": "EVALUATED", "quality_status": "NEGATIVE",
                 "training_status": "COMPLETE", "comparable": True, "run_id": "run-123",
                 "protocol_digest": HEX_A, "metrics": {"chrF++": {"zh-my": 21.5}}},
            ],
        }
        detail = build_model_detail(dref, registry=self.store, evidence=evidence)
        tr = detail["training"]
        self.assertEqual(tr["state"], "RECORDED")
        self.assertEqual(tr["items"][0]["parameters"], params)
        self.assertEqual(tr["items"][0]["parameters"]["seed"], 0)
        self.assertTrue(tr["items"][0]["link"]["enabled"])
        self.assertTrue(tr["items"][0]["link"]["href"].startswith("#/projects/p1/plans/"))
        self.assertEqual(tr["items"][0]["link"]["href"].count("?"), 0)

        data = detail["data"]
        self.assertEqual(data["state"], "PARTIAL")
        by_status = {i["status"]: i for i in data["items"]}
        linked = by_status["LINKED"]
        self.assertTrue(linked["link"]["enabled"])
        self.assertTrue(linked["link"]["href"].startswith("#/projects/p1/datasets/ds-zhmy"))
        self.assertEqual(linked["admission"], "ADMITTED")
        digest_only = by_status["DIGEST_ONLY"]
        self.assertFalse(digest_only["link"]["enabled"])
        self.assertIsNone(digest_only["link"]["href"])
        self.assertTrue(digest_only["link"]["reason"])
        cross = by_status["CROSS_PROJECT_REJECTED"]
        self.assertFalse(cross["link"]["enabled"])
        self.assertEqual(cross["link"]["status"], "BLOCKED")
        self.assertIn("CROSS_PROJECT_DATASET_REF", cross["link"]["reasons"])
        self.assertIsNone(data["admission"])  # section never aggregates per-view admission into a pass

        ev = detail["evaluation"]
        self.assertEqual(ev["state"], "RECORDED")
        item = ev["items"][0]
        self.assertEqual(item["quality_status"], "NEGATIVE")
        self.assertEqual(item["evaluation_status"], "EVALUATED")
        self.assertEqual(item["metrics"], {"chrF++": {"zh-my": 21.5}})
        self.assertFalse(ev["quality_qualified"])

        # training_args.json on disk also surfaces factual hyperparameters with source.
        d2 = make_base_dir(self.base, "ckpt-with-args", extra_files={
            "training_args.json": {"learning_rate": 0.001, "num_train_epochs": 2, "seed": 0}})
        r2 = self.import_dir(d2, model_id="org/ckpt-args")
        d_tr = build_model_detail(ref_of(r2), registry=self.store)["training"]
        self.assertEqual(d_tr["hyperparameters_source"], "training_args.json")
        self.assertEqual(d_tr["hyperparameters"]["learning_rate"], 0.001)
        self.assertEqual(d_tr["hyperparameters"]["seed"], 0)
        self.assertEqual(d_tr["state"], "RECORDED")

    def test_trial_receipts_verified_and_forged_or_wrong_model_rejected(self):
        d = make_base_dir(self.base, "ar-base", hidden=4)
        # Use AR01 ArtifactRegistry so asset_id / artifact_digest receipts bind exactly.
        aroot = self.base / "aroot"
        aroot.mkdir()
        ar_base = aroot / "base-asset"
        make_base_dir(aroot, "base-asset", hidden=4)
        ar = ArtifactRegistry(self.base / "artifacts.sqlite3", aroot)
        rec = ar.register("p1", ar_base, "BASE_MODEL")

        good_probe = make_probe_receipt(rec["asset_id"], rec["artifact_digest"])
        env = {"scope": "ARTIFACT_NATIVE_RELOAD_MODE", "mode": "new_process",
               "process_isolated": True, "server_pid": 100, "child_pid": 101, "exit_code": 0,
               "receipt": good_probe, "asset_id": rec["asset_id"],
               "artifact_digest": rec["artifact_digest"],
               "selected_model_qualified": False, "runnable": False, "training_authorized": False}
        other_probe = make_probe_receipt("f" * 64, HEX_C)

        forged_body = {k: v for k, v in good_probe.items() if k != "receipt_digest"}
        forged_body["selected_model_qualified"] = True
        forged = {**forged_body, "receipt_digest": digest(forged_body)}

        tampered = dict(good_probe, finite=True, logits_shape=[1, 99, 16])  # stale digest

        detail = build_model_detail({"project_id": "p1", "kind": "artifact", "asset_id": rec["asset_id"]},
                                    artifact_registry=ar,
                                    evidence={"trials": [env, other_probe, forged, tampered]},
                                    capabilities={"trial": True})
        card = detail["card"]
        self.assertEqual(card["record_type"], "ARTIFACT")
        self.assertEqual(card["artifact_kind_raw"], "BASE_MODEL")
        trial = detail["trial"]
        self.assertEqual(trial["state"], "VERIFIED_RECEIPT")
        self.assertEqual(len(trial["receipts"]), 1)
        r0 = trial["receipts"][0]
        self.assertEqual(r0["receipt_digest"], good_probe["receipt_digest"])
        self.assertEqual(r0["child_pid"], 101)
        self.assertEqual(r0["server_pid"], 100)
        self.assertTrue(r0["process_isolated"])
        self.assertFalse(r0["selected_model_qualified"])
        self.assertEqual(r0["receipt"], good_probe)
        self.assertEqual(len(trial["rejected_receipts"]), 3)
        rejected_codes = {code for r in trial["rejected_receipts"] for code in r["reasons"]}
        self.assertIn("TRIAL_RECEIPT_MODEL_MISMATCH", rejected_codes)
        self.assertIn("RECEIPT_CLAIMS_MODEL_QUALIFIED", rejected_codes)
        self.assertIn("TRIAL_RECEIPT_DIGEST_MISMATCH", rejected_codes)
        self.assertTrue(trial["link"]["enabled"])
        self.assertEqual(trial["link"]["status"], "VERIFIED")
        self.assertFalse(trial["selected_model_qualified"])
        self.assertFalse(trial["runnable"])
        self.assertFalse(trial["training_authorized"])

    def test_ar01_adapter_lineage_and_missing_parent_in_db(self):
        aroot = self.base / "ar-root2"
        aroot.mkdir()
        ar = ArtifactRegistry(self.base / "ar2.sqlite3", aroot)
        make_base_dir(aroot, "ar-base", hidden=4)
        base_rec = ar.register("p1", aroot / "ar-base", "BASE_MODEL")
        make_adapter_dir(aroot, "ar-adapter", str(aroot / "ar-base"), rank=4, hidden=4)
        ad_rec = ar.register("p1", aroot / "ar-adapter", "PEFT_ADAPTER",
                             parent_id=base_rec["asset_id"], recipe_digest=HEX_A,
                             dataset_digest=HEX_B, evaluation_digest=HEX_C)

        # Healthy chain through public ArtifactRegistry.
        detail = build_model_detail({"project_id": "p1", "kind": "artifact", "id": ad_rec["asset_id"]},
                                    artifact_registry=ar, verify_bytes=True)
        self.assertEqual(detail["card"]["artifact_kind"], "ADAPTER")
        self.assertEqual(detail["card"]["artifact_kind_raw"], "PEFT_ADAPTER")
        self.assertTrue(detail["lineage"]["complete"])
        self.assertEqual(detail["lineage"]["base_ref"], detail["lineage"]["nodes"][1]["ref"])
        self.assertTrue(detail["card"]["bytes_verified"])
        self.assertTrue(detail["card"]["verification"]["rechecked"])
        self.assertEqual(detail["files"]["state"], "BYTES_VERIFIED")
        # recipe/dataset/eval digests surface without fabrication.
        self.assertEqual(detail["data"]["items"][0]["digest"], HEX_B)
        self.assertEqual(detail["data"]["items"][0]["status"], "DIGEST_ONLY")
        self.assertTrue(detail["evaluation"]["evaluation_digests"])

        # Delete base row directly in SQLite -> ArtifactRegistry.lineage raises KeyError,
        # whereas our detail builder returns partial lineage with MISSING_PARENT placeholder.
        with closing(sqlite3.connect(str(self.base / "ar2.sqlite3"))) as db:
            with db:
                db.execute("DELETE FROM artifacts WHERE project=? AND id=?", ("p1", base_rec["asset_id"]))
        with self.assertRaises(KeyError):
            ar.lineage("p1", ad_rec["asset_id"])
        orphan = build_model_detail({"project_id": "p1", "kind": "artifact", "asset_id": ad_rec["asset_id"]},
                                    artifact_registry=ar)
        self.assertEqual(orphan["card"]["artifact_kind"], "ADAPTER")
        self.assertFalse(orphan["lineage"]["complete"])
        self.assertEqual(orphan["lineage"]["base_state"], "MISSING_PARENT")
        self.assertIsNone(orphan["lineage"]["base_ref"])
        self.assertEqual(orphan["lineage"]["immediate_parent"]["state"], "MISSING")
        self.assertEqual(orphan["lineage"]["edges"][0]["state"], "MISSING")

    def test_exports_and_controlled_links_and_unconnected_reasons(self):
        rev = self.import_dir(make_base_dir(self.base, "exp-base"), model_id="org/exp-base")
        archive_body = {
            "version": "r45-t05b-archive-v1", "scope": "RUN_ARTIFACT_ARCHIVE", "project_id": "p1",
            "run_id": "run-exp-1", "kind": "PEFT_ADAPTER", "arm": "teacher", "stage_id": "teacher_sft",
            "asset_id": "1" * 64, "base_asset_id": "2" * 64, "artifact_digest": HEX_A,
            "export_path": "D:\\srv\\runs\\run-exp-1\\export", "artifact_status": "VERIFIED",
            "dataset_digest": HEX_B, "recipe_digest": HEX_C, "quality_status": "UNEVALUATED",
            "evaluation_status": "UNEVALUATED", "training_status": "COMPLETE",
        }
        archive = {**archive_body, "archive_receipt_digest": digest(archive_body)}
        exports = [
            {"export_id": "exp-ok", "artifact_digest": HEX_A, "artifact_status": "VERIFIED",
             "export_verified": True, "run_id": "run-exp-1",
             "download_href": "/api/v1/projects/p1/exports/exp-ok"},
            {"export_id": "exp-evil", "artifact_digest": HEX_A, "artifact_status": "VERIFIED",
             "download_href": "javascript:alert(1)"},
            {"export_id": "exp-missing", "artifact_digest": HEX_B, "artifact_status": "MISSING_OR_CHANGED"},
        ]
        d_no_cap = build_model_detail(ref_of(rev), registry=self.store,
                                      evidence={"exports": exports, "archives": [archive]})
        # Unconnected export backend: every export download link disabled with explicit reason.
        self.assertFalse(d_no_cap["export"]["link"]["enabled"])
        self.assertEqual(d_no_cap["export"]["link"]["status"], "NOT_CONNECTED")
        self.assertTrue(d_no_cap["export"]["link"]["reason"])
        self.assertTrue(all(not i["link"]["enabled"] and i["link"]["reason"]
                            for i in d_no_cap["export"]["items"]))
        # Archive also contributed training provenance & data/eval digests without guessing.
        self.assertTrue(any(i["run_id"] == "run-exp-1" for i in d_no_cap["training"]["items"]))

        d_cap = build_model_detail(ref_of(rev), registry=self.store,
                                   capabilities={"export": True},
                                   evidence={"exports": exports})
        items = {i["export_id"]: i for i in d_cap["export"]["items"]}
        self.assertTrue(items["exp-ok"]["link"]["enabled"])
        self.assertEqual(items["exp-ok"]["link"]["href"], "/api/v1/projects/p1/exports/exp-ok")
        self.assertFalse(items["exp-evil"]["link"]["enabled"])
        self.assertIn("UNSAFE_HREF_REJECTED", items["exp-evil"]["link"]["reasons"])
        self.assertIsNone(items["exp-evil"]["link"]["href"])
        self.assertFalse(items["exp-missing"]["link"]["enabled"])
        self.assertIn("EXPORT_ARTIFACT_UNAVAILABLE", items["exp-missing"]["link"]["reasons"])
        self.assertTrue(d_cap["export"]["link"]["enabled"])

    def test_model_clue_root_is_displayable_but_never_runnable_or_exportable(self):
        clue = self.store.commit(
            self.store.preview("https://github.com/org/code-only", project_id="p1"),
            project_id="p1")
        detail = build_model_detail({"project_id": "p1", "id": clue["clue_id"]},
                                    registry=self.store, capabilities={"trial": True, "export": True})
        self.assertEqual(detail["card"]["record_type"], "MODEL_CLUE")
        self.assertIsNone(detail["card"]["artifact_kind"])
        self.assertEqual(detail["layers"]["state"], "CLUE_ONLY")
        self.assertFalse(detail["trial"]["link"]["enabled"])
        self.assertIn("TRIAL_CODE_CLUE", detail["trial"]["link"]["reasons"])
        self.assertFalse(detail["export"]["link"]["enabled"])
        self.assertFalse(detail["lineage"]["complete"])


class ContractGuardAndComparisonTests(LineageTestBase):
    def test_normalize_ref_and_cross_project_root_guards(self):
        r = normalize_model_ref("org/m", default_project_id="p1")
        self.assertEqual(r["project_id"], "p1")
        self.assertEqual(r["id"], "org/m")
        self.assertIsNone(r["revision"])
        with self.assertRaises(ModelLineageError):
            normalize_model_ref({"id": "x", "digest": "not-hex"})
        with self.assertRaises(ModelLineageError):
            normalize_model_ref({"id": "x", "revision": 0})
        rev = self.import_dir(make_base_dir(self.base, "cross-root"), model_id="org/cross-root")
        with self.assertRaises(ModelLineageError):
            build_model_detail(dict(ref_of(rev), project_id="p2"), project_id="p1", registry=self.store)
        # Tampered ModelRevision dict rejected by digest verification.
        tampered = rev.to_dict()
        tampered["license"] = "mit-forged"
        with self.assertRaises(ModelLineageError):
            build_model_detail(ref_of(rev), records=[tampered])

    def test_compare_models_layers_precision_and_moe(self):
        d1 = make_base_dir(self.base, "cmp-a", layers=2, hidden=4, dtype="F16")
        d2 = make_base_dir(self.base, "cmp-b", layers=3, hidden=4, dtype="BF16")
        r1 = self.import_dir(d1, model_id="org/cmp-a")
        r2 = self.import_dir(d2, model_id="org/cmp-b")
        left = build_model_detail(ref_of(r1), registry=self.store)
        right = build_model_detail(ref_of(r2), registry=self.store)
        cmp = compare_model_details(left, right)
        self.assertTrue(cmp["comparable"], cmp["reasons"])
        self.assertEqual(cmp["layers"]["common_count"], 2)
        self.assertEqual(cmp["layers"]["only_right"], [2])
        self.assertEqual(cmp["layers"]["only_left"], [])
        self.assertEqual(cmp["stored_elements"]["delta"],
                         right["card"]["structure"]["stored_elements"] - left["card"]["structure"]["stored_elements"])
        l0 = [x for x in cmp["layers"]["items"] if x["index"] == 0][0]
        self.assertEqual(l0["state"], "BOTH")
        self.assertTrue(l0["dtypes_changed"])
        self.assertFalse(l0["elements_changed"])
        self.assertEqual(l0["left_precision"], "F16")
        self.assertEqual(l0["right_precision"], "BF16")
        only2 = [x for x in cmp["layers"]["items"] if x["index"] == 2][0]
        self.assertEqual(only2["state"], "RIGHT_ONLY")
        self.assertIsNone(only2["left_stored_elements"])
        self.assertTrue(cmp["config"]["layers"]["changed"])

        # MoE comparison expert counts.
        m1 = build_model_detail(ref_of(self.import_dir(
            make_base_dir(self.base, "moe-a", model_id_type="mixtral", expert_count=2, hidden=8, inter=16),
            model_id="org/moe-a")), registry=self.store)
        m2 = build_model_detail(ref_of(self.import_dir(
            make_base_dir(self.base, "moe-b", model_id_type="mixtral", expert_count=4, hidden=8, inter=16),
            model_id="org/moe-b")), registry=self.store)
        mcmp = compare_model_details(m1, m2)
        self.assertEqual(mcmp["moe"]["left_experts"], 2)
        self.assertEqual(mcmp["moe"]["right_experts"], 4)
        self.assertTrue(mcmp["moe"]["experts_changed"])


    def test_explicit_parent_pinned_to_older_existing_revision_and_string_refs(self):
        d_v1 = make_base_dir(self.base, "base-rv1", layers=1, hidden=4)
        d_v2 = make_base_dir(self.base, "base-rv2", layers=2, hidden=4)
        rb1 = self.import_dir(d_v1, model_id="org/multi-ver-base", entity_id="MultiVerBase")
        rb2 = self.import_dir(d_v2, model_id="org/multi-ver-base", entity_id="MultiVerBase")
        self.assertEqual(rb2["revision"], 2)
        da = make_adapter_dir(self.base, "multi-ver-ad", "org/multi-ver-base", layers=1, hidden=4)
        ra = self.import_dir(da, model_id="org/multi-ver-ad", entity_id="MultiVerAd")

        # Pool preloads current (revision 2) only; pinned older revision=1 must fetch & resolve revision 1.
        older_ref = dict(ref_of(rb1))
        lin = build_model_lineage(ref_of(ra), registry=self.store, parent_ref=older_ref)
        self.assertEqual(lin["base_ref"]["revision"], 1)
        self.assertEqual(lin["base_ref"]["digest"], rb1["digest"])
        self.assertTrue(lin["complete"])

        # Non-existent revision pin (99) still rejected with PARENT_REVISION_MISMATCH.
        lin_bad = build_model_lineage(ref_of(ra), registry=self.store,
                                      parent_ref=dict(ref_of(rb1), revision=99))
        self.assertIsNone(lin_bad["base_ref"])
        self.assertIn("PARENT_REVISION_MISMATCH", lin_bad["rejected_edges"][0]["reasons"])

        # String model_id parent ref resolves unambiguous unique base by model_id.
        lin_str = build_model_lineage(ref_of(ra), registry=self.store, parent_ref="org/multi-ver-base")
        self.assertEqual(lin_str["base_state"], "RESOLVED")
        self.assertEqual(lin_str["base_ref"]["id"], "MultiVerBase")

        # Root string ref with project_id kwarg resolves via registry.
        d_root = build_model_detail("MultiVerBase", project_id="p1", registry=self.store)
        self.assertEqual(d_root["ref"]["id"], "MultiVerBase")
        self.assertEqual(d_root["ref"]["revision"], 2)


if __name__ == "__main__":
    unittest.main()
