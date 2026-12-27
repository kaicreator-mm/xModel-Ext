"""R6 10A R41 template boundary replay (CPU-only, gate-only + 05C instantiation).

Covers the #128 / L3 10A / FREEZE.md P2 scope using the real template compiler
(`template_from_r41` / `compile_template`), the 05A gate/scheduler primitives
(`evaluate_task_gate` / `schedule_template_tasks` / `resolve_join` /
`policy_skip_receipt` / `is_policy_skip`) and the 05C stateless plan compiler
(`compile_plan`). Nothing here runs training, invokes external scripts, touches
holdout/Test, calls paid APIs, or initializes CUDA/torch.

Scope proven here is fixture/gate/instantiation replay only:
- canonical builtin R41 fixture + TemplateRevision helper (stable digests);
- four capacity boundaries 799/800/1599/1600 and two-direction minimum rule;
- C50 delay / WAITING_EXTERNAL never policy-skipped at C50 -> C_select barrier;
- D2 FAILED blocks vs explicit policy_skip passes at D2 -> E1 barrier; bare SKIPPED rejected;
- conditional joins at C_select and E1; FREEZE P2-1 J-retained D1/D2 explicit skips;
- LR2@200/3200 never auto-resumed and cannot impersonate fixed J@3200;
- sampling pool, error-sample (FIT-only) and Q4 merge/regression declarations;
- unadmitted inputs only produce preview/blocked preflight, never run authority.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.builtin import (
    BUILTIN_R41_JSON,
    builtin_r41_fixture,
    builtin_r41_template,
)
from xmodel_ext.contracts.studio import Objective, new_objective_revision
from xmodel_ext.contracts.template_graph import (
    TemplateRevision,
    compile_template,
    dag_to_template,
    evaluate_condition,
    evaluate_task_gate,
    is_policy_skip,
    policy_skip_receipt,
    resolve_join,
    template_from_r41,
)
from xmodel_ext.data.processing.multilingual import Admission, ViewRef
from xmodel_ext.evaluation.protocol import compile_protocol, new_eval_method
from xmodel_ext.models.lineage import build_model_detail
from xmodel_ext.models.registry import ModelImportRegistry
from xmodel_ext.workflow.engine import schedule_template_tasks
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.plan_authority import PlanAuthorityStore
from xmodel_ext.workflow.plan_compiler import compile_plan, verify_run_submission

ROOT = Path(__file__).resolve().parents[2]
R41_DOC_PATH = ROOT / "docs" / "implementation" / "0.1.0" / "R6" / "r41.json"
PID = "proj-r6-10a"
GIB = 1024 ** 3
R41_CANONICAL_DIGEST = "e29305409897bd5136311cc2e372fadc092e33ba8e4e646364f3ec6f652ea8a7"

R41_NODE_IDS = [
    "A1", "A2", "B1", "C_smoke", "C0", "C25", "C50",
    "C_select", "D1", "D2", "E1", "E2",
]
ARM_IDS = ("C0", "C25", "C50")


# ---------------------------------------------------------------------------
# Offline, deterministic fixture builders (no network, no CUDA, no real weights)
# ---------------------------------------------------------------------------

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def write_safetensors(path, tensors):
    header = {}
    offset = 0
    for name, shape in tensors:
        count = 1
        for d in shape:
            count *= d
        nbytes = count * 2
        header[name] = {"dtype": "F16", "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return path


def make_tiny_model_dir(base, name, *, hidden=4, vocab=16, layers=1):
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "config.json", {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": layers, "hidden_size": hidden, "intermediate_size": hidden * 2,
        "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 512,
        "torch_dtype": "float16",
    })
    tensors = [("model.embed_tokens.weight", [vocab, hidden]), ("lm_head.weight", [vocab, hidden]),
               ("model.norm.weight", [hidden])]
    for i in range(layers):
        p = f"model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors.append((f"{p}.self_attn.{proj}.weight", [hidden, hidden]))
        tensors.append((f"{p}.mlp.gate_proj.weight", [hidden * 2, hidden]))
        tensors.append((f"{p}.mlp.down_proj.weight", [hidden, hidden * 2]))
        tensors.append((f"{p}.mlp.up_proj.weight", [hidden * 2, hidden]))
        tensors.append((f"{p}.input_layernorm.weight", [hidden]))
        tensors.append((f"{p}.post_attention_layernorm.weight", [hidden]))
    write_safetensors(d / "model.safetensors", tensors)
    (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n# offline fixture\n", encoding="utf-8")
    return d


def model_ref_of(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def make_objective_rev(pid=PID):
    obj = Objective(languages=("zh", "my"), domain="mobile-translation", deployment="offline-mobile",
                    quality_priorities=("domain_quality",), comparator=None)
    return new_objective_revision(pid, "obj-r41", 1, obj)


def make_view(*, direction="zh-my", role="FIT", pid=PID, tag="v1"):
    part = "train" if role == "FIT" else "dev"
    return ViewRef.create(
        project_id=pid, id=f"view-{role.lower().replace('_', '')}-{direction.replace('-', '')}-{tag}",
        revision=1, dataset_id="ds-r41-fit", dataset_revision=1,
        dataset_digest=digest({"dataset": "ds-r41-fit"}), direction=direction, domain="translation",
        role=role, sampling={"per_direction_per_step": 8, "budget": 6400} if role == "FIT" else {"limit": 100},
        partition=part, partition_digest=digest({"part": part, "direction": direction, "role": role}),
        mapping_digest=digest({"mapping": direction}),
    )


def make_fit_admission(view, *, admitted=True, reasons=()):
    return Admission.create(
        project_id=view.project_id, role="FIT", dataset_digest=view.dataset_digest,
        projection_digest=digest({"projection": view.id}), directions=(view.direction,),
        admitted=admitted, reasons=list(reasons), view_digests=(view.digest,),
        credential_id="cred-fit-r41-10a", authority="server-fit-authority",
    )


class FakeFitVerifier:
    """Deterministic server-side FIT verifier test double (never caller self-signed)."""

    def __init__(self, default_admit=True):
        self.default_admit = default_admit
        self.calls = []

    def __call__(self, project_id, view_ref, credential=None):
        self.calls.append((project_id, view_ref["digest"], credential))
        v = ViewRef.from_dict({k: view_ref[k] for k in ViewRef.__dataclass_fields__ if k in view_ref})
        admitted = self.default_admit
        return make_fit_admission(v, admitted=admitted, reasons=[] if admitted else ["FIT_ADMISSION_REJECTED"])


def make_protocol(pid=PID):
    return compile_protocol(new_eval_method(pid, "eval-r41", 1, role="DEV_SELECTION",
                                            directions=["zh-my", "my-zh"]), project_id=pid)


def make_gpu_snapshot(*, pid=PID, env_id="env-gpu", sampled_at=1000.0, ttl=60.0):
    contract = {
        "schema": "environment-capability-contract-v1", "torch_version": "2.10.0",
        "gpus": [{"index": 0, "uuid": "GPU-abc", "capability": [7, 0], "total_memory_bytes": 16 * GIB}],
        "packages": {"torch": "2.10.0", "transformers": "5.24.1", "trl": "1.18.0", "peft": "0.21.2"},
    }
    env_ref = {"project_id": pid, "kind": "environment", "id": env_id, "revision": 1,
               "digest": digest({"env": env_id, "rev": 1})}
    body = {
        "scope": "ENVIRONMENT_CAPABILITY_SNAPSHOT", "ref": env_ref,
        "project_id": pid, "environment_id": env_id, "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": sampled_at, "ttl_seconds": ttl,
        "stale": False, "age_seconds": 0.0,
        "cpu": {"state": "OBSERVED", "ram_total_bytes": 64 * GIB, "ram_available_bytes": 48 * GIB,
                "logical_cores": 16},
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "uuid": "GPU-abc", "name": "Tesla V100S",
                             "capability": [7, 0], "compute_capability": "7.0",
                             "total_memory_bytes": 16 * GIB, "free_memory_bytes": 15 * GIB}]},
        "framework": {"state": "OBSERVED", "packages": {
            name: {"package": name, "installed": True, "version": ver, "ok": True}
            for name, ver in (("torch", "2.10.0"), ("transformers", "5.24.1"),
                              ("trl", "1.18.0"), ("peft", "0.21.2"))
        }},
        "storage": {"state": "OBSERVED", "items": []},
        "capability_contract": contract, "capability_digest": digest(contract),
        "runnable": False, "training_authorized": False,
    }
    return CapabilitySnapshot.from_dict(body)


def make_hold_cpu_snapshot(*, pid=PID, sampled_at=1000.0, ttl=60.0):
    body = make_gpu_snapshot(pid=pid, sampled_at=sampled_at, ttl=ttl).to_dict()
    body.update(state="HOLD", status="UNKNOWN", capability_level="UNKNOWN", cuda_available=False, stale=False)
    body["gpu"] = {"state": "UNKNOWN", "cuda_available": False, "devices": [], "device_count": 0}
    body["capability_contract"] = None
    body["capability_digest"] = None
    return CapabilitySnapshot.from_dict(body)


def read_doc_r41():
    return json.loads(R41_DOC_PATH.read_text(encoding="utf-8"))


def r41_sampling_budget(fixture):
    settings = fixture["settings"]
    steps = settings["steps"]
    per_step = settings["per_direction_per_step"]
    return {
        "per_direction_per_step": per_step,
        "steps": steps,
        "total_draws_per_direction": steps * per_step,
        "snapshots": list(settings["snapshots"]),
        "loss_weights": dict(settings["loss_weights"]),
        "repeat_cap_per_item_per_arm": 2,
        "arms": {
            a["id"]: {
                "mobile_percent": a["mobile_percent"],
                "mobile_draws_per_direction": a["mobile_draws_per_direction"],
                "history_draws_per_direction": a["history_draws_per_direction"],
                "min_mobile_rows_per_direction": a["min_mobile_rows_per_direction"],
            }
            for a in fixture["arms"]
        },
    }


# ---------------------------------------------------------------------------
# Gate-only replay helpers (pure state transitions; never execute any handler)
# ---------------------------------------------------------------------------

def r41_facts(min_per_direction, *, c25_safe=True, d_enabled=False, zh_rows=None, my_rows=None):
    zh_rows = min_per_direction if zh_rows is None else zh_rows
    my_rows = min_per_direction if my_rows is None else my_rows
    return {
        "capacity": {
            "min_mobile_rows_per_direction": min(zh_rows, my_rows),
            "zh_my_qualified_mobile_rows": zh_rows,
            "my_zh_qualified_mobile_rows": my_rows,
        },
        "quality": {
            "c25_no_significant_regression": bool(c25_safe),
            "c25_safe": bool(c25_safe),
        },
        "arm": {"d_branch_enabled": bool(d_enabled)},
    }


def _assert_gate_matches_scheduler(case, node, dag, gate, sched):
    nid = node["id"]
    sdec = sched["tasks"][nid]
    for key in ("action", "status", "ready", "policy_skip"):
        case.assertEqual(sdec.get(key), gate.get(key), f"{nid}.{key} gate/scheduler mismatch")
    case.assertEqual(sdec.get("code"), gate.get("code"), f"{nid}.code gate/scheduler mismatch")
    if gate["action"] == "READY" and node.get("kind") not in {"human", "external"}:
        case.assertIn(nid, sched["ready"])
        case.assertIs(sdec.get("requires_plan_approval"), True)
        case.assertIsNot(sdec.get("auto_execute"), True)
    elif is_policy_skip(gate):
        case.assertIn(nid, sched["policy_skipped"])
        case.assertNotIn(nid, sched["ready"])
    elif gate["action"] == "BLOCKED":
        case.assertIn(nid, sched["blocked"])
        case.assertNotIn(nid, sched["ready"])
        case.assertNotIn(nid, sched["policy_skipped"])
    else:
        case.assertNotIn(nid, sched["ready"])
        case.assertNotIn(nid, sched["policy_skipped"])


def replay_gate_only(dag, facts, *, outcomes=None):
    """Replay R41 in topological levels via 05A gate + scheduler with zero execution."""
    case = unittest.TestCase()
    by_id = {n["id"]: n for n in dag["nodes"]}
    states = {}
    ran_arms = []
    events = []
    outcomes = dict(outcomes or {})
    step = 0
    for level in dag["levels"]:
        ordered = sorted(level, key=lambda x: dag["order"].index(x))
        for nid in ordered:
            node = by_id[nid]
            up = {p: states[p] for p in dag["dependencies"][nid] if p in states}
            sched = schedule_template_tasks(dag, states, facts=facts)
            gate = evaluate_task_gate(node, up, facts, skippable=node.get("conditional_parents", ()))
            _assert_gate_matches_scheduler(case, node, dag, gate, sched)
            if gate["action"] == "READY":
                outcome = copy.deepcopy(outcomes.get(nid, "SUCCEEDED"))
                states[nid] = outcome
                if outcome == "SUCCEEDED" and nid in ARM_IDS:
                    ran_arms.append(nid)
                outcome_label = outcome if isinstance(outcome, str) else outcome.get("status")
            elif is_policy_skip(gate):
                states[nid] = dict(gate)
                outcome_label = "POLICY_SKIP"
            else:
                states[nid] = {"status": gate["status"], "code": gate.get("code"),
                               "action": gate["action"], "policy_skip": False}
                outcome_label = gate["action"]
            events.append({
                "step": step, "node": nid, "gate_action": gate["action"], "code": gate.get("code"),
                "outcome": outcome_label, "policy_skip": is_policy_skip(states[nid]),
                "policy_skipped_parents": list(gate.get("policy_skipped_parents") or []),
                "satisfied_parents": list(gate.get("satisfied_parents") or []),
            })
            step += 1
    return {"states": states, "ran_arms": ran_arms, "events": events}


def simulate_after_resolution(dag, base_states, target_id, resolution_outcome, *, facts):
    """Place one upstream outcome at a barrier and read the downstream gate/scheduler view."""
    states = copy.deepcopy(base_states)
    if resolution_outcome is not None:
        states[target_id] = copy.deepcopy(resolution_outcome)
    sched = schedule_template_tasks(dag, states, facts=facts)
    by_id = {n["id"]: n for n in dag["nodes"]}
    down = "C_select" if target_id == "C50" else "E1"
    node = by_id[down]
    up = {p: states[p] for p in dag["dependencies"][down] if p in states}
    gate = evaluate_task_gate(node, up, facts, skippable=node.get("conditional_parents", ()))
    sdec = sched["tasks"][down]
    assert gate["action"] == sdec["action"], (gate, sdec)
    return states, gate, sdec, sched


# ---------------------------------------------------------------------------
# 1. Builtin canonical fixture and TemplateRevision helper
# ---------------------------------------------------------------------------

class R41BuiltinFixtureTests(unittest.TestCase):
    def test_builtin_fixture_matches_frozen_docs_canonical_and_is_isolated(self):
        doc = read_doc_r41()
        self.assertIsInstance(BUILTIN_R41_JSON, str)
        self.assertEqual(BUILTIN_R41_JSON, canonical(doc).decode("utf-8"))
        self.assertEqual(loads(BUILTIN_R41_JSON), doc)
        self.assertEqual(digest(loads(BUILTIN_R41_JSON)), digest(doc))
        self.assertEqual(digest(doc), R41_CANONICAL_DIGEST)

        f1 = builtin_r41_fixture()
        self.assertIs(type(f1), dict)
        self.assertEqual(f1, doc)
        self.assertEqual(f1["id"], "Hy-MT3-1.8B-R41.1")
        self.assertEqual(f1["status"], "PLANNING_FIXTURE_ONLY")
        self.assertIs(f1["autostart"], False)
        self.assertIs(f1["training_admitted"], False)
        self.assertEqual(f1["base"], "J@3200")
        self.assertEqual(f1["paused"], ["LR2@200/3200"])
        self.assertEqual(f1["excluded"], [
            "holdout", "test", "paid_api", "7B_bulk_teacher", "30B_bulk_teacher",
            "reasoning_traces", "logits_kd",
        ])
        self.assertEqual(len(f1["nodes"]), 12)
        self.assertEqual([c["min_per_direction"] for c in f1["cases"]], [799, 800, 1599, 1600])

        # Mutating returned fixture never leaks into subsequent calls or constant text.
        f1["settings"]["rank"] = 999
        f1["paused"].clear()
        f1["arms"][2]["mobile_draws_per_direction"] = 1
        f2 = builtin_r41_fixture()
        self.assertEqual(f2, doc)
        self.assertEqual(digest(builtin_r41_fixture()), R41_CANONICAL_DIGEST)
        # Fixture helper works without docs/ file lookup; built-in string is self-contained.
        self.assertEqual(digest(loads(BUILTIN_R41_JSON)), R41_CANONICAL_DIGEST)

    def test_builtin_template_reuses_template_from_r41_and_preserves_twelve_nodes(self):
        doc = read_doc_r41()
        base = template_from_r41(doc, project_id=PID)
        t = builtin_r41_template(project_id=PID)
        self.assertIsInstance(t, TemplateRevision)
        self.assertEqual(t.status, "PLANNING_FIXTURE_ONLY")
        self.assertEqual(t.project_id, PID)
        # Frozen slots, conditions, execution, capabilities, inputs, depends_on and joins
        # come verbatim from template_from_r41; builtin enriches parameter mappings/metadata.
        self.assertEqual(t.slots, base.slots)
        self.assertEqual(t.conditions, base.conditions)
        self.assertEqual(t.execution, base.execution)
        self.assertEqual(t.parameters.keys() >= base.parameters.keys(), True)
        raw_nodes = {n["id"]: n for n in base.nodes}
        self.assertEqual({n["id"] for n in t.nodes}, set(raw_nodes))
        for n in t.nodes:
            rn = raw_nodes[n["id"]]
            self.assertEqual(n["capability"], rn["capability"], n["id"])
            self.assertEqual(n["depends_on"], rn["depends_on"], n["id"])
            self.assertEqual(n["join"], rn["join"], n["id"])
            self.assertEqual(n["condition"], rn["condition"], n["id"])
            self.assertEqual(n["inputs"], rn["inputs"], n["id"])
        self.assertEqual(t.status, base.status)

        td = t.to_dict()
        for flag in ("runnable", "training_authorized", "autostart"):
            self.assertIs(td[flag], False)
        self.assertEqual(t.execution["approval"], "explicit_run")
        self.assertEqual(t.execution["autostart"], False)
        self.assertEqual(t.execution["acquisition_policy"], "NEVER")
        self.assertEqual(t.execution["adoption_policy"], "HUMAN_DECISION_ONLY")

        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        self.assertEqual(len(c.dag["nodes"]), 12)
        self.assertEqual({n["id"] for n in c.dag["nodes"]}, set(R41_NODE_IDS))
        self.assertEqual(len(c.dag["order"]), 12)
        self.assertEqual(sorted(c.dag["order"]), sorted(R41_NODE_IDS))
        self.assertFalse(c.dag["runnable"])
        self.assertFalse(c.dag["training_authorized"])
        self.assertFalse(c.dag["autostart"])

        # depends_on and join preserved verbatim from frozen r41.json for all 12 nodes.
        deps = {rn["id"]: set(rn["depends_on"]) for rn in doc["nodes"]}
        # P1-03: the mapping adds the comparison-only C0 control to C_select (L2 R41.1
        # "C25 对照 C0 估计数据增益"); every other edge is verbatim from r41.json.
        deps["C_select"].add("C0")
        joins = {rn["id"]: rn["join"] for rn in doc["nodes"]}
        self.assertEqual(set(c.dag["dependencies"]), set(R41_NODE_IDS))
        for nid in R41_NODE_IDS:
            self.assertEqual(set(c.dag["dependencies"][nid]), deps[nid], nid)
            self.assertEqual(c.dag["nodes"][[n["id"] for n in c.dag["nodes"]].index(nid)]["join"],
                             joins[nid], nid)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["C_select"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(by_id["C_select"]["conditional_parents"], ["C50"])
        self.assertEqual(by_id["C_select"]["required_parents"], ["A1", "C0", "C25"])
        self.assertEqual(by_id["E1"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(by_id["E1"]["conditional_parents"], ["D2"])
        self.assertEqual(by_id["E1"]["required_parents"], ["C_select"])
        for nid in R41_NODE_IDS:
            if nid not in ("C_select", "E1"):
                self.assertEqual(by_id[nid]["join"], "all_success")
        # No LR2 node exists in the twelve-node graph.
        self.assertFalse(any("LR2" in nid for nid in by_id))

    def test_builtin_template_declares_fixed_j_pools_error_samples_and_q4(self):
        doc = read_doc_r41()
        t = builtin_r41_template(project_id=PID)
        md = t.metadata
        self.assertEqual(md["source_fixture_id"], doc["id"])
        self.assertEqual(md["excluded"], doc["excluded"])
        self.assertEqual(md["fixture_digest"], digest(doc))
        self.assertEqual(md["base"], "J@3200")
        self.assertEqual(md["adapter"], "continue_J_weights_reset_optimizer")
        self.assertEqual(md["paused"], ["LR2@200/3200"])
        self.assertIs(md["auto_resume_paused"], False)
        self.assertIs(md["training_admitted"], False)
        self.assertEqual(md["settings"], doc["settings"])
        self.assertEqual(md["arms"], doc["arms"])
        self.assertEqual(md["cases"], doc["cases"])
        self.assertEqual(md["case_assumptions"], doc["case_assumptions"])
        self.assertEqual(md["hardware"], doc["hardware"])
        self.assertEqual(md["max_concurrent_gpu_jobs"], 1)
        self.assertEqual(md["source_commit"], doc["source_commit"])

        # Sampling pool declaration: per-step budget, draws, pools, repeat cap, loss weights.
        pool = md["sampling_pool"]
        settings = doc["settings"]
        self.assertEqual(pool["per_direction_per_step"], 8)
        self.assertEqual(pool["per_direction_per_step"], settings["per_direction_per_step"])
        self.assertEqual(pool["steps"], 800)
        self.assertEqual(pool["steps"], settings["steps"])
        self.assertEqual(pool["total_draws_per_direction"], 6400)
        self.assertEqual(pool["snapshots"], [400, 800])
        self.assertEqual(pool["loss_weights"], {"zh-my": 0.75, "my-zh": 0.25})
        self.assertAlmostEqual(sum(pool["loss_weights"].values()), 1.0)
        self.assertEqual(pool["repeat_cap_per_item_per_arm"], 2)
        self.assertEqual(pool["batch_equivalence_samples"], 100)
        self.assertEqual(pool["c_smoke_steps"], 4)
        self.assertIs(pool["c_smoke_isolated_output"], True)
        self.assertIs(pool["c_smoke_in_selection"], False)
        self.assertIs(pool["independent_fit_admission"], True)
        self.assertIs(pool["history_pool_mutex"], True)
        self.assertIs(pool["scenario_family_isolation"], True)
        self.assertIs(pool["zero_update_control_from_j"], True)
        self.assertIs(pool["arms_independent_from_j"], True)
        self.assertIs(pool["retain_j_on_no_gain"], True)
        self.assertIs(pool["auto_extend_steps"], False)

        by_arm = {a["id"]: a for a in md["arms"]}
        repeat_cap = pool["repeat_cap_per_item_per_arm"]
        total_draws = settings["steps"] * settings["per_direction_per_step"]
        for aid, arm in by_arm.items():
            self.assertEqual(arm["mobile_draws_per_direction"] + arm["history_draws_per_direction"],
                             total_draws, aid)
            self.assertEqual(arm["mobile_draws_per_direction"] * 100,
                             total_draws * arm["mobile_percent"], aid)
            # Mobile pool fits min unique rows under the per-item per-arm repeat cap of 2.
            self.assertLessEqual(arm["mobile_draws_per_direction"],
                                 repeat_cap * arm["min_mobile_rows_per_direction"], aid)
        # C25 25% and C50 50% minimum unique mobile rows are exactly draws / repeat cap (800 / 1600).
        self.assertEqual(by_arm["C25"]["mobile_draws_per_direction"] // repeat_cap, 800)
        self.assertEqual(by_arm["C25"]["min_mobile_rows_per_direction"], 800)
        self.assertEqual(by_arm["C50"]["mobile_draws_per_direction"] // repeat_cap, 1600)
        self.assertEqual(by_arm["C50"]["min_mobile_rows_per_direction"], 1600)

        # Error-sample (D1/D2) declaration: FIT-only, blind review, pair count, CPO/SFT settings.
        es = md["error_samples"]
        d1, d2 = es["d1"], es["d2"]
        self.assertEqual(d1["node"], "D1")
        self.assertEqual(d1["scope"], "mine_fit_only_and_review")
        self.assertEqual(d1["source_role"], "FIT")
        self.assertIs(d1["separate_fit_only"], True)
        self.assertIs(d1["dev_replay_forbidden"], True)
        self.assertEqual(d1["fit_max_per_direction"], 1000)
        self.assertIs(d1["blind_review_required"], True)
        self.assertEqual(d1["target_pairs_per_direction"], 256)
        self.assertEqual(d1["pair_port_type"], "PreferenceView")
        self.assertEqual(d2["node"], "D2")
        self.assertEqual(d2["scope"], "chosen_only_SFT_vs_CPO_then_optional_SimPO")
        self.assertEqual(d2["methods"], ["chosen_only_sft", "cpo"])
        self.assertIs(d2["optional_simpo"], True)
        self.assertIs(d2["same_sample_order"], True)
        self.assertEqual(d2["effective_batch_size"], 8)
        self.assertEqual(d2["steps"], 64)
        self.assertEqual(d2["model_input"], "input.base")

        # Graph ports and input refs back the error-sample declaration structurally.
        c = compile_template(t)
        by_id = {n["id"]: n for n in c.dag["nodes"]}
        self.assertEqual(by_id["D1"]["capability"], "data.mine_fit_errors")
        self.assertEqual(by_id["D1"]["input_ports"]["fit"]["role"], "FIT")
        self.assertEqual(by_id["D1"]["input_ports"]["fit"]["view"], "FIT_SOURCE_MANIFEST")
        self.assertEqual(by_id["D1"]["inputs"]["fit"], "input.fit")
        self.assertEqual(by_id["D1"]["output_ports"]["pairs"]["type"], "PreferenceView")
        self.assertEqual(by_id["D1"]["depends_on"], ["C_select"])
        self.assertIsNotNone(by_id["D1"]["condition"])
        self.assertEqual(by_id["D2"]["capability"], "training.preference_pair")
        self.assertEqual(by_id["D2"]["input_ports"]["data"]["type"], "PreferenceView")
        self.assertEqual(by_id["D2"]["inputs"]["data"], "D1.pairs")
        self.assertEqual(by_id["D2"]["inputs"]["model"], "input.base")
        self.assertIsNotNone(by_id["D2"]["condition"])

        # Q4 declaration: E2 merge and Q4 independent regression after E1, engineering-only.
        q4 = md["q4"]
        self.assertEqual(q4["node"], "E2")
        self.assertEqual(q4["scope"], "merge_and_q4_regression")
        self.assertEqual(q4["format"], "Q4")
        self.assertIs(q4["independent_regression"], True)
        self.assertEqual(q4["upstream_selection_node"], "E1")
        self.assertEqual(q4["receipt_type"], "QuantizationReceipt")
        self.assertEqual(q4["artifact_type"], "ModelArtifact")
        self.assertEqual(q4["evidence_class"], "engineering_regression_only")
        self.assertIs(q4["is_ac09_product_support"], False)
        self.assertEqual(q4["adoption_policy"], "HUMAN_DECISION_ONLY")
        self.assertEqual(by_id["E2"]["capability"], "model.merge_quantize")
        self.assertEqual(by_id["E2"]["scope"], "merge_and_q4_regression")
        self.assertEqual(by_id["E2"]["depends_on"], ["E1"])
        self.assertEqual(by_id["E2"]["inputs"], {"selection": "E1.decision"})
        self.assertEqual(by_id["E2"]["output_ports"]["receipt"]["type"], "QuantizationReceipt")
        self.assertEqual(by_id["E2"]["output_ports"]["artifact"]["type"], "ModelArtifact")

    def test_stable_template_and_graph_digests_and_metadata_digest_pinning(self):
        t1 = builtin_r41_template(project_id=PID)
        t2 = builtin_r41_template(project_id=PID)
        self.assertEqual(t1.digest, t2.digest)
        self.assertEqual(t1.to_json(), t2.to_json())
        self.assertEqual(len(t1.digest), 64)
        rt = TemplateRevision.from_dict(t1.to_dict(), verify_digest=True)
        self.assertEqual(rt.digest, t1.digest)
        self.assertEqual(rt.metadata["base"], "J@3200")

        c1 = compile_template(t1)
        c2 = compile_template(t2)
        self.assertEqual(c1.dag["digest"], c2.dag["digest"])
        self.assertEqual(c1.dag["graph_digest"], c2.dag["graph_digest"])
        self.assertEqual(c1.dag["template_digest"], t1.digest)

        # Declarations participate in template identity (tampering forks template digest).
        body = t1.to_dict()
        body["metadata"] = dict(body["metadata"], base="LR2@200")
        tampered = TemplateRevision.from_dict(body)
        self.assertNotEqual(tampered.digest, t1.digest)
        body2 = t1.to_dict()
        body2["metadata"] = copy.deepcopy(body2["metadata"])
        body2["metadata"]["sampling_pool"]["repeat_cap_per_item_per_arm"] = 99
        self.assertNotEqual(TemplateRevision.from_dict(body2).digest, t1.digest)

    def test_arms_independent_j_c50_candidate_wiring_and_budget_parameters(self):
        t = builtin_r41_template(project_id=PID)
        c = compile_template(t)
        self.assertTrue(c.valid, c.diagnostics)
        by_id = {n["id"]: n for n in c.dag["nodes"]}

        # 1) Each arm reads J (input.base) independently; C_smoke 4-step weights never flow to arms/selection.
        for aid in ARM_IDS:
            self.assertEqual(by_id[aid]["inputs"]["model"], "input.base", aid)
        for nid in R41_NODE_IDS:
            self.assertNotIn("C_smoke.model", canonical(by_id[nid]["inputs"]).decode("utf-8"), nid)
            self.assertNotIn("C0.model", canonical(by_id[nid]["inputs"]).decode("utf-8"), nid)
            self.assertNotIn("C25.model", canonical(by_id[nid]["inputs"]).decode("utf-8"), nid)
        # Frozen depends_on order/comparison barriers remain verbatim.
        self.assertEqual(by_id["C0"]["depends_on"], ["C_smoke"])
        self.assertEqual(by_id["C25"]["depends_on"], ["C0"])
        self.assertEqual(by_id["C50"]["depends_on"], ["C25"])
        self.assertEqual(by_id["C50"]["required_parents"], ["C25"])

        # 2) C_select wires BOTH C25 (required) and C50 (conditional policy-skippable) reports
        #    into its actual candidate input port, with baseline reference separated.
        cs = by_id["C_select"]
        self.assertEqual(cs["candidates"], ["C25", "C50"])
        self.assertEqual(cs["inputs"]["candidate"], ["C25.report", "C50.report"])
        self.assertEqual(cs["inputs"]["reference"], "A1.report")
        self.assertEqual(cs["input_ports"]["candidate"]["multiple"], True)
        self.assertEqual(cs["input_ports"]["candidate"]["required"], False)
        self.assertEqual(cs["required_parents"], ["A1", "C0", "C25"])
        self.assertEqual(cs["conditional_parents"], ["C50"])
        self.assertEqual(cs["depends_on"], ["A1", "C0", "C25", "C50"])
        # P1-03: C0.report is wired as a comparison-only control, never a candidate.
        self.assertEqual(cs["inputs"]["control"], "C0.report")
        self.assertEqual(cs["metadata"]["comparison_only"], ["C0"])
        self.assertNotIn("C0", cs["candidates"])
        cand_edges = {(e["source"], e["target"]): e for e in c.dag["edges"] if e["kind"] == "data"}
        e25 = cand_edges[("C25.report", "C_select.candidate")]
        e50 = cand_edges[("C50.report", "C_select.candidate")]
        self.assertIs(e25["conditional"], False)
        self.assertIs(e25["allow_policy_skip"], False)
        self.assertIs(e50["conditional"], True)
        self.assertIs(e50["allow_policy_skip"], True)

        # E1 baseline/candidate semantics: C_select decision is reference; D2 report is optional candidate.
        e1 = by_id["E1"]
        self.assertEqual(e1["inputs"]["reference"], "C_select.decision")
        self.assertEqual(e1["inputs"]["candidate"], "D2.report")
        self.assertEqual(e1["input_ports"]["candidate"]["required"], False)
        self.assertEqual(e1["candidates"], ["D2"])

        # Metadata selection_semantics declarations match graph wiring verbatim (not detached claims).
        ss = t.metadata["selection_semantics"]
        self.assertEqual(ss["c_select"]["reference_input"], cs["inputs"]["reference"])
        self.assertEqual(ss["c_select"]["candidate_inputs"], cs["inputs"]["candidate"])
        self.assertEqual(ss["c_select"]["conditional_candidates"], cs["conditional_parents"])
        self.assertEqual(ss["c_select"]["retained_baseline"], "J@3200")
        self.assertEqual(ss["c_select"]["rule"], cs["scope"])
        self.assertEqual(ss["e1"]["reference_input"], e1["inputs"]["reference"])
        self.assertEqual(ss["e1"]["candidate_input"], e1["inputs"]["candidate"])
        self.assertEqual(ss["e1"]["conditional_candidates"], e1["conditional_parents"])
        self.assertEqual(ss["e1"]["rule"], e1["scope"])

        # Roundtrip preserves the multi-candidate graph identity exactly.
        rt = compile_template(dag_to_template(c.dag))
        self.assertTrue(rt.valid, rt.diagnostics)
        self.assertEqual(rt.dag["graph_digest"], c.dag["graph_digest"])

        # 3) D1/D2 L2 numeric bounds are real template + node parameters (not metadata-only strings).
        tp = t.parameters
        self.assertEqual(tp["d1_max_fit_per_direction"]["default"], 1000)
        self.assertEqual(tp["d1_max_fit_per_direction"]["maximum"], 1000)
        self.assertEqual(tp["d1_target_pairs_per_direction"]["default"], 256)
        self.assertEqual(tp["d2_effective_batch_size"]["default"], 8)
        self.assertEqual(tp["d2_preference_steps"]["default"], 64)
        d1_meta = t.metadata["error_samples"]["d1"]
        d2_meta = t.metadata["error_samples"]["d2"]
        for port_key, tparam in d1_meta["parameter_refs"].items():
            self.assertEqual(by_id["D1"]["parameters"][port_key], f"param.{tparam}")
        self.assertEqual(d1_meta["fit_max_per_direction"], tp[d1_meta["parameter_refs"]["max_fit_per_direction"]]["default"])
        self.assertEqual(d1_meta["target_pairs_per_direction"],
                         tp[d1_meta["parameter_refs"]["target_pairs_per_direction"]]["default"])
        for port_key, tparam in d2_meta["parameter_refs"].items():
            self.assertEqual(by_id["D2"]["parameters"][port_key], f"param.{tparam}")
        self.assertEqual(d2_meta["effective_batch_size"], tp["d2_effective_batch_size"]["default"])
        self.assertEqual(d2_meta["steps"], tp["d2_preference_steps"]["default"])


# ---------------------------------------------------------------------------
# 2. Gate-only boundary and barrier timing replays (05A gate + scheduler)
# ---------------------------------------------------------------------------

class R41GateOnlyReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = builtin_r41_fixture()
        cls.t = builtin_r41_template(project_id=PID)
        cls.compiled = compile_template(cls.t)
        assert cls.compiled.valid, cls.compiled.diagnostics
        cls.dag = cls.compiled.dag
        cls.by_id = {n["id"]: n for n in cls.dag["nodes"]}

    def test_four_capacity_boundaries_and_two_direction_minimum(self):
        expected_from_cases = {799: [], 800: ["C0", "C25"], 1599: ["C0", "C25"],
                               1600: ["C0", "C25", "C50"]}
        self.assertEqual([c["min_per_direction"] for c in self.fixture["cases"]],
                         [799, 800, 1599, 1600])
        for case in self.fixture["cases"]:
            m = case["min_per_direction"]
            facts = r41_facts(m, c25_safe=True, d_enabled=False)
            rep = replay_gate_only(self.dag, facts)
            self.assertEqual(rep["ran_arms"], case["arms"], f"capacity {m}")
            self.assertEqual(rep["ran_arms"], expected_from_cases[m])
            self.assertEqual(sum(1 for a in rep["ran_arms"] if a in ARM_IDS), len(case["arms"]))

            st = rep["states"]
            # Simulated SUCCEEDED only ever assigned to READY gates; verify by event mapping.
            ready_nodes = [e["node"] for e in rep["events"] if e["gate_action"] == "READY"]
            for nid in R41_NODE_IDS:
                if st[nid] == "SUCCEEDED":
                    self.assertIn(nid, ready_nodes)
            if m == 799:
                for aid in ARM_IDS:
                    self.assertTrue(is_policy_skip(st[aid]), (aid, st[aid]))
                    self.assertTrue(st[aid]["reason"])
                    self.assertNotEqual(st[aid].get("status"), "SUCCEEDED")
                self.assertIs(type(st["C_select"]), dict)
                self.assertEqual(st["C_select"]["status"], "BLOCKED")
                self.assertNotEqual(st["C_select"], "SUCCEEDED")
                self.assertNotEqual(st["E1"], "SUCCEEDED")
                self.assertNotEqual(st["E2"], "SUCCEEDED")
            elif m in (800, 1599):
                self.assertEqual(st["C0"], "SUCCEEDED")
                self.assertEqual(st["C25"], "SUCCEEDED")
                self.assertTrue(is_policy_skip(st["C50"]))
                self.assertEqual(st["C_select"], "SUCCEEDED")
                cs_ev = next(e for e in rep["events"] if e["node"] == "C_select")
                self.assertEqual(cs_ev["policy_skipped_parents"], ["C50"])
                self.assertIn("C25", cs_ev["satisfied_parents"])
            else:
                self.assertEqual(st["C0"], "SUCCEEDED")
                self.assertEqual(st["C25"], "SUCCEEDED")
                self.assertEqual(st["C50"], "SUCCEEDED")
                self.assertEqual(st["C_select"], "SUCCEEDED")
                cs_ev = next(e for e in rep["events"] if e["node"] == "C_select")
                self.assertEqual(cs_ev["policy_skipped_parents"], [])
                self.assertTrue({"C25", "C50"}.issubset(set(cs_ev["satisfied_parents"])))

        # Two-direction rule: smaller qualified direction decides arm admission (L2).
        skewed = replay_gate_only(self.dag, r41_facts(0, zh_rows=1200, my_rows=799))
        self.assertEqual(skewed["ran_arms"], [])
        at_800 = replay_gate_only(self.dag, r41_facts(0, zh_rows=900, my_rows=800))
        self.assertEqual(at_800["ran_arms"], ["C0", "C25"])
        # C50 also requires C25 safety: 1600 capacity with C25 regression skips C50 via policy_skip.
        unsafe = replay_gate_only(self.dag, r41_facts(1600, c25_safe=False, d_enabled=False))
        self.assertEqual(unsafe["ran_arms"], ["C0", "C25"])
        self.assertTrue(is_policy_skip(unsafe["states"]["C50"]))
        self.assertEqual(unsafe["states"]["C_select"], "SUCCEEDED")

    def test_c50_delay_and_waiting_external_cannot_skip_barrier_timeline(self):
        # Capacity 1600 + C25 safe: C50 is eligible and expected to run (not capacity-skipped),
        # so its delay/pending/external-wait must hold C_select rather than skip C50.
        facts = r41_facts(1600, c25_safe=True, d_enabled=False)
        pre_c50 = {
            "A1": "SUCCEEDED", "A2": "SUCCEEDED", "B1": "SUCCEEDED",
            "C_smoke": "SUCCEEDED", "C0": "SUCCEEDED", "C25": "SUCCEEDED",
        }
        delay_sequence = [
            ("t0_pending_not_dispatched", None),
            ("t1_ready_not_terminal", "READY"),
            ("t2_running_step200", "RUNNING"),
            ("t3_running_after_400_snapshot", "RUNNING"),
            ("t4_waiting_external", "WAITING_EXTERNAL"),
            ("t5_waiting_external_forged_policy_skip",
             {"status": "WAITING_EXTERNAL", "policy_skip": True, "reason": "forged skip while waiting"}),
            ("t6_paused", "PAUSED"),
            ("t7_interrupted", "INTERRUPTED"),
            ("t8_resource_wait", {"status": "RESOURCE_WAIT", "code": "GPU_RESOURCE_WAIT"}),
        ]
        timeline_evidence = {"delays": [], "resolutions": {}}
        for label, st_c50 in delay_sequence:
            states = {**pre_c50, "LR2@200/3200": "PAUSED", "LR2": "PAUSED"}
            if st_c50 is not None:
                states["C50"] = st_c50
            sched = schedule_template_tasks(self.dag, states, facts=facts)
            csel = sched["tasks"]["C_select"]
            self.assertEqual(csel["action"], "WAIT", label)
            self.assertFalse(csel["ready"], label)
            self.assertNotIn("C_select", sched["ready"], label)
            self.assertNotIn("C_select", sched["policy_skipped"], label)
            self.assertFalse(is_policy_skip(csel), label)
            self.assertFalse(sched["tasks"]["C50"]["policy_skip"], label)
            self.assertFalse(is_policy_skip(sched["tasks"]["C50"]), label)
            self.assertNotIn("LR2@200/3200", sched["tasks"])
            self.assertNotIn("LR2", sched["tasks"])
            self.assertFalse(any("LR2" in x for x in sched["ready"]))
            if label.startswith("t4") or label.startswith("t5"):
                self.assertIn("C50", sched["external_waiting"])
                self.assertEqual(sched["tasks"]["C50"]["status"], "WAITING_EXTERNAL")
            timeline_evidence["delays"].append({
                "label": label, "c_select_action": csel["action"],
                "c_select_in_ready": "C_select" in sched["ready"],
                "c50_in_external_waiting": "C50" in sched["external_waiting"],
            })
        self.assertTrue(all(not d["c_select_in_ready"] for d in timeline_evidence["delays"]))

        # Positive A: C50 eventually SUCCEEDs -> C_select becomes ready at exactly that step.
        ready_trace = []
        for label, st_c50 in delay_sequence:
            states = {**pre_c50}
            if st_c50 is not None:
                states["C50"] = st_c50
            s = schedule_template_tasks(self.dag, states, facts=facts)
            ready_trace.append("C_select" in s["ready"])
        s_succ, g_succ, sd_succ, sched_succ = simulate_after_resolution(
            self.dag, pre_c50, "C50", "SUCCEEDED", facts=facts)
        self.assertEqual(g_succ["action"], "READY")
        self.assertEqual(g_succ["policy_skipped_parents"], [])
        self.assertIn("C_select", sched_succ["ready"])
        self.assertFalse(sd_succ["policy_skip"])
        ready_trace.append("C_select" in sched_succ["ready"])
        self.assertEqual(ready_trace, [False] * len(delay_sequence) + [True])
        timeline_evidence["resolutions"]["succeeded"] = {
            "ready_trace": ready_trace, "policy_skipped_parents": g_succ["policy_skipped_parents"],
        }

        # Positive B: explicit reasoned policy skip receipt -> C_select ready, C50 terminal skipped.
        skip_rcpt = policy_skip_receipt("C50", "capacity_800_below_1600_min_mobile_rows")
        self.assertTrue(is_policy_skip(skip_rcpt))
        _, g_skip, sd_skip, sched_skip = simulate_after_resolution(
            self.dag, pre_c50, "C50", skip_rcpt, facts=facts)
        self.assertEqual(g_skip["action"], "READY")
        self.assertEqual(g_skip["policy_skipped_parents"], ["C50"])
        self.assertIn("C_select", sched_skip["ready"])
        self.assertFalse(sd_skip["policy_skip"])
        self.assertEqual(sched_skip["tasks"]["C50"]["action"], "TERMINAL")
        self.assertTrue(sched_skip["tasks"]["C50"]["policy_skip"])
        self.assertNotIn("C50", sched_skip["ready"])
        self.assertIn("C50", sched_skip["policy_skipped"])

        # Negative: FAILED / CANCELLED / forged FAILED-as-skip -> BLOCKED, never ready or skipped.
        for bad in ("FAILED", "CANCELLED", {"status": "FAILED", "policy_skip": True, "reason": "mask"}):
            _, g_bad, sd_bad, sched_bad = simulate_after_resolution(self.dag, pre_c50, "C50", bad, facts=facts)
            self.assertEqual(g_bad["action"], "BLOCKED", bad)
            self.assertEqual(g_bad["code"], "UPSTREAM_FAILED")
            self.assertFalse(sd_bad["policy_skip"])
            self.assertNotIn("C_select", sched_bad["ready"])
            self.assertNotIn("C_select", sched_bad["policy_skipped"])
            self.assertIn("C_select", sched_bad["blocked"])

        # Bare/unexplained SKIPPED variants -> rejected even on the conditional C50 edge.
        bare_skips = [
            "SKIPPED",
            {"status": "SKIPPED"},
            {"status": "SKIPPED", "policy_skip": False, "reason": "has reason but flag false"},
            {"status": "SKIPPED", "policy_skip": True},
            {"status": "SKIPPED", "policy_skip": True, "reason": "   "},
        ]
        for bad in bare_skips:
            self.assertFalse(is_policy_skip(bad))
            _, g_bad, sd_bad, sched_bad = simulate_after_resolution(self.dag, pre_c50, "C50", bad, facts=facts)
            self.assertEqual(g_bad["action"], "BLOCKED", bad)
            self.assertEqual(g_bad["code"], "INVALID_POLICY_SKIP")
            self.assertNotIn("C_select", sched_bad["ready"])
            self.assertNotIn("C_select", sched_bad["policy_skipped"])
            self.assertFalse(sd_bad["policy_skip"])

        # Required parents C25 / A1 cannot be substituted by C50 policy skip or failure masking.
        for req_parent in ("C25", "A1"):
            st_fail = {**pre_c50, req_parent: "FAILED", "C50": skip_rcpt}
            sf = schedule_template_tasks(self.dag, st_fail, facts=facts)
            self.assertEqual(sf["tasks"]["C_select"]["action"], "BLOCKED")
            self.assertEqual(sf["tasks"]["C_select"]["code"], "UPSTREAM_FAILED")
            self.assertNotIn("C_select", sf["ready"])
            st_skip = {**pre_c50, req_parent: policy_skip_receipt(req_parent, "try_skip_required"),
                       "C50": skip_rcpt}
            ss = schedule_template_tasks(self.dag, st_skip, facts=facts)
            self.assertEqual(ss["tasks"]["C_select"]["action"], "BLOCKED")
            self.assertEqual(ss["tasks"]["C_select"]["code"], "REQUIRED_PARENT_NOT_SUCCEEDED")
            self.assertNotIn("C_select", ss["ready"])

        # Timeline evidence itself is deterministic and digestible.
        self.assertEqual(digest(timeline_evidence), digest(copy.deepcopy(timeline_evidence)))

    def test_d2_failed_vs_policy_skip_and_bare_skip_at_e1_barrier_and_timeline(self):
        facts = r41_facts(1600, c25_safe=True, d_enabled=True)
        # Reach E1 barrier with D branch triggered and D1 SUCCEEDED; C50 succeeded too.
        pre_d2 = {
            "A1": "SUCCEEDED", "A2": "SUCCEEDED", "B1": "SUCCEEDED", "C_smoke": "SUCCEEDED",
            "C0": "SUCCEEDED", "C25": "SUCCEEDED", "C50": "SUCCEEDED", "C_select": "SUCCEEDED",
            "D1": "SUCCEEDED",
        }
        delay_sequence = [
            ("t0_pending", None),
            ("t1_running_64_steps_not_done", "RUNNING"),
            ("t2_waiting_external", "WAITING_EXTERNAL"),
            ("t3_waiting_external_forged_skip",
             {"status": "WAITING_EXTERNAL", "policy_skip": True, "reason": "nope"}),
            ("t4_paused", "PAUSED"),
            ("t5_resource_wait", {"status": "RESOURCE_WAIT"}),
        ]
        e1_ready_flags = []
        for label, st_d2 in delay_sequence:
            _, g, sd, sched = simulate_after_resolution(self.dag, pre_d2, "D2", st_d2, facts=facts)
            self.assertEqual(g["action"], "WAIT", label)
            self.assertEqual(sd["action"], "WAIT", label)
            self.assertNotIn("E1", sched["ready"])
            self.assertNotIn("E1", sched["policy_skipped"])
            self.assertFalse(is_policy_skip(sched["tasks"]["D2"]), label)
            self.assertNotIn("E2", sched["ready"])
            e1_ready_flags.append("E1" in sched["ready"])

        # D2 explicit policy skip -> E1 READY (itself NOT skipped); E2 only after E1 SUCCEEDED.
        d2_skip = policy_skip_receipt("D2", "insufficient_blind_reviewed_pairs_below_256")
        st_after, g_skip, sd_skip, sched_skip = simulate_after_resolution(
            self.dag, pre_d2, "D2", d2_skip, facts=facts)
        self.assertEqual(g_skip["action"], "READY")
        self.assertEqual(g_skip["policy_skipped_parents"], ["D2"])
        self.assertIn("E1", sched_skip["ready"])
        self.assertFalse(sd_skip["policy_skip"])
        self.assertNotIn("E2", sched_skip["ready"])  # E1 has not succeeded yet
        # Even E1=READY (dispatched but not SUCCEEDED) cannot release E2.
        st_running_e1 = {**st_after, "E1": "READY"}
        s_re1 = schedule_template_tasks(self.dag, st_running_e1, facts=facts)
        self.assertEqual(s_re1["tasks"]["E2"]["action"], "WAIT")
        self.assertNotIn("E2", s_re1["ready"])
        st_e1_done = {**st_after, "E1": "SUCCEEDED"}
        s_after_e1 = schedule_template_tasks(self.dag, st_e1_done, facts=facts)
        self.assertIn("E2", s_after_e1["ready"])
        self.assertEqual(s_after_e1["tasks"]["E2"]["action"], "READY")
        e1_ready_flags.append(True)
        self.assertEqual(e1_ready_flags, [False] * len(delay_sequence) + [True])

        # D2 SUCCEEDED -> E1 READY without policy skips.
        _, g_ok, _, sched_ok = simulate_after_resolution(self.dag, pre_d2, "D2", "SUCCEEDED", facts=facts)
        self.assertEqual(g_ok["action"], "READY")
        self.assertEqual(g_ok["policy_skipped_parents"], [])
        self.assertIn("E1", sched_ok["ready"])

        # D2 FAILED -> E1 BLOCKED (never policy skip), E2 never becomes ready.
        for fail_st in ("FAILED", "CANCELLED"):
            st_f, g_f, sd_f, sched_f = simulate_after_resolution(self.dag, pre_d2, "D2", fail_st, facts=facts)
            self.assertEqual(g_f["action"], "BLOCKED")
            self.assertEqual(g_f["code"], "UPSTREAM_FAILED")
            self.assertEqual(g_f["failed_parents"], ["D2"])
            self.assertFalse(sd_f["policy_skip"])
            self.assertIn("E1", sched_f["blocked"])
            self.assertNotIn("E1", sched_f["ready"])
            self.assertNotIn("E1", sched_f["policy_skipped"])
            self.assertNotIn("D2", sched_f["policy_skipped"])
            self.assertNotIn("E2", sched_f["ready"])
            # Propagate one more scheduling round with E1 marked blocked: E2 still never runs.
            st_next = {**st_f, "E1": {"status": "BLOCKED", "code": sd_f["code"]}}
            s_next = schedule_template_tasks(self.dag, st_next, facts=facts)
            self.assertNotIn("E2", s_next["ready"])
            self.assertNotEqual(s_next["tasks"]["E2"]["action"], "READY")

        # Bare SKIPPED variants rejected at D2 -> E1 barrier too.
        for bare in ("SKIPPED", {"status": "SKIPPED"}, {"status": "SKIPPED", "policy_skip": True},
                     {"status": "SKIPPED", "policy_skip": True, "reason": "  "}):
            _, g_b, _, sched_b = simulate_after_resolution(self.dag, pre_d2, "D2", bare, facts=facts)
            self.assertEqual(g_b["action"], "BLOCKED")
            self.assertEqual(g_b["code"], "INVALID_POLICY_SKIP")
            self.assertNotIn("E1", sched_b["ready"])
            self.assertNotIn("E1", sched_b["policy_skipped"])

        # Required parent C_select cannot skip/fail behind D2 policy skip.
        for bad_cs, expected_act in (
            ("FAILED", "BLOCKED"),
            ("RUNNING", "WAIT"),
            (policy_skip_receipt("C_select", "not_allowed_here"), "BLOCKED"),
        ):
            st_mix = {**pre_d2, "C_select": bad_cs, "D2": d2_skip}
            s_mix = schedule_template_tasks(self.dag, st_mix, facts=facts)
            self.assertEqual(s_mix["tasks"]["E1"]["action"], expected_act)
            self.assertNotIn("E1", s_mix["ready"])
            self.assertFalse(s_mix["tasks"]["E1"]["policy_skip"])

        # Direct resolve_join cross-check on conditional edge rules.
        rj = resolve_join("success_or_explicit_policy_skip", {"C_select": "SUCCEEDED", "D2": "FAILED"},
                          skippable=["D2"])
        self.assertEqual(rj["action"], "BLOCKED")
        self.assertFalse(rj["ready"])

    def test_freeze_p2_d_not_triggered_d1_d2_explicit_skips_and_e1_join_intact(self):
        # FREEZE.md P2-1: C_select retains J, D not triggered -> D1/D2 explicit policy skips,
        # E1 still honors its join (and C50/C_select barrier is not weakened).
        for m in (800, 1599, 1600):
            facts = r41_facts(m, c25_safe=True, d_enabled=False)
            rep = replay_gate_only(self.dag, facts)
            st = rep["states"]
            self.assertEqual(rep["ran_arms"], self.fixture["cases"][[799, 800, 1599, 1600].index(m)]["arms"])
            self.assertEqual(st["C_select"], "SUCCEEDED")
            for dn in ("D1", "D2"):
                self.assertIs(type(st[dn]), dict, (m, dn, st[dn]))
                self.assertEqual(st[dn]["status"], "SKIPPED")
                self.assertTrue(is_policy_skip(st[dn]), (m, dn, st[dn]))
                self.assertTrue(st[dn].get("reason", "").strip())
                self.assertFalse(st[dn].get("succeeded", False))
            # E1 reached READY only because D2 carried a policy-skip receipt on its conditional edge.
            e1_event = next(e for e in rep["events"] if e["node"] == "E1")
            self.assertEqual(e1_event["gate_action"], "READY")
            self.assertEqual(e1_event["policy_skipped_parents"], ["D2"])
            self.assertIn("C_select", e1_event["satisfied_parents"])
            self.assertEqual(st["E1"], "SUCCEEDED")
            self.assertEqual(st["E2"], "SUCCEEDED")
            self.assertFalse(e1_event["policy_skip"])

            # Negative controls proving E1's join is NOT weakened on this path:
            base = {k: v for k, v in st.items() if k not in ("D1", "D2", "E1", "E2")}
            # 1) D2 never resolved (still running / waiting external / absent) -> E1 not ready.
            for d2_pending in (None, "RUNNING", "WAITING_EXTERNAL"):
                s2 = dict(base)
                if d2_pending is not None:
                    s2["D2"] = d2_pending
                sched = schedule_template_tasks(self.dag, s2, facts=facts)
                self.assertNotIn("E1", sched["ready"], (m, d2_pending))
                self.assertEqual(sched["tasks"]["E1"]["action"], "WAIT")
            # 2) D2 bare SKIPPED or FAILED -> E1 blocked, never skipped.
            for d2_bad in ("SKIPPED", {"status": "SKIPPED"}, "FAILED"):
                sched = schedule_template_tasks(self.dag, {**base, "D2": d2_bad}, facts=facts)
                self.assertEqual(sched["tasks"]["E1"]["action"], "BLOCKED", (m, d2_bad))
                self.assertNotIn("E1", sched["ready"])
            # 3) C50 never resolves -> C_select is NOT ready -> C_select cannot reach SUCCEEDED.
            c_pre = {k: v for k, v in st.items()
                     if k not in ("C50", "C_select", "D1", "D2", "E1", "E2")}
            s_c = schedule_template_tasks(self.dag, {**c_pre, "C50": "RUNNING"}, facts=facts)
            self.assertNotIn("C_select", s_c["ready"])
            self.assertEqual(s_c["tasks"]["C_select"]["action"], "WAIT")

        # D branch triggered positive path also traverses D1 -> D2 -> E1 -> E2 cleanly.
        d_on = replay_gate_only(self.dag, r41_facts(1600, c25_safe=True, d_enabled=True))
        self.assertEqual(d_on["states"]["D1"], "SUCCEEDED")
        self.assertEqual(d_on["states"]["D2"], "SUCCEEDED")
        self.assertEqual(d_on["states"]["E1"], "SUCCEEDED")
        self.assertEqual(d_on["states"]["E2"], "SUCCEEDED")
        d1_ev = next(e for e in d_on["events"] if e["node"] == "D1")
        d2_ev = next(e for e in d_on["events"] if e["node"] == "D2")
        self.assertFalse(d1_ev["policy_skip"])
        self.assertFalse(d2_ev["policy_skip"])

        # D2 FAILED inside full topological replay blocks E1 and E2 (never runs Q4 downstream).
        d_fail = replay_gate_only(self.dag, r41_facts(1600, c25_safe=True, d_enabled=True),
                                  outcomes={"D2": "FAILED"})
        self.assertEqual(d_fail["states"]["D2"], "FAILED")
        self.assertNotEqual(d_fail["states"]["E1"], "SUCCEEDED")
        self.assertEqual(d_fail["states"]["E1"]["status"], "BLOCKED")
        self.assertNotEqual(d_fail["states"]["E2"], "SUCCEEDED")
        self.assertEqual(d_fail["ran_arms"], ["C0", "C25", "C50"])

    def test_paused_lr2_never_auto_resumed_and_paused_upstream_blocks_only_by_wait(self):
        t = builtin_r41_template(project_id=PID)
        c = compile_template(t)
        self.assertFalse(any("LR2" in nid for nid in c.dag["order"]))
        self.assertEqual(set(c.dag["order"]), set(R41_NODE_IDS))
        facts = r41_facts(1600, d_enabled=True)

        for lr2_state in ("PAUSED", "INTERRUPTED", {"status": "PAUSED", "step": 200, "max_steps": 3200}):
            states = {"LR2@200/3200": lr2_state, "LR2": lr2_state, "B1": "SUCCEEDED"}
            sched = schedule_template_tasks(c.dag, states, facts=facts)
            self.assertFalse(any("LR2" in nid for nid in sched["tasks"]))
            self.assertFalse(any("LR2" in nid for nid in sched["ready"]))
            for nid, dec in sched["tasks"].items():
                self.assertNotEqual(dec.get("action"), "RESUME")
                self.assertNotEqual(dec.get("next_status"), "RUNNING")

        # Paused upstream node is never auto-resumed or skipped: dependents WAIT.
        paused_up = {"A1": "SUCCEEDED", "A2": "SUCCEEDED", "B1": "SUCCEEDED", "C_smoke": "SUCCEEDED",
                     "C0": "SUCCEEDED", "C25": "PAUSED"}
        s_paused = schedule_template_tasks(c.dag, paused_up, facts=facts)
        self.assertEqual(s_paused["tasks"]["C50"]["action"], "WAIT")
        self.assertNotIn("C50", s_paused["ready"])
        # C25 itself is PAUSED in supplied states: 05A re-evaluates gate from upstreams and
        # still marks any READY dispatch with requires_plan_approval=True (never auto-executes).
        for nid in s_paused["ready"]:
            self.assertIs(s_paused["tasks"][nid]["requires_plan_approval"], True)
        c_select_paused = schedule_template_tasks(
            c.dag, {"A1": "SUCCEEDED", "C25": "PAUSED", "C50": "RUNNING"}, facts=facts)
        self.assertEqual(c_select_paused["tasks"]["C_select"]["action"], "WAIT")
        self.assertNotIn("C_select", c_select_paused["ready"])

        # Condition evaluation over R41 conditions stays declarative and allowlisted.
        for name, cond in t.conditions.items():
            self.assertIs(type(cond), dict)
            self.assertIs(type(evaluate_condition(cond, {
                "capacity": {"min_mobile_rows_per_direction": 1600},
                "quality": {"c25_no_significant_regression": True},
                "arm": {"d_branch_enabled": True},
            })), bool, name)


# ---------------------------------------------------------------------------
# 3. 05C compile_plan instantiation replay (CPU-only, stateless, preview-only)
# ---------------------------------------------------------------------------

class R41PlanCompilerInstantiationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = ModelImportRegistry(self.root / "models", approved_roots=[self.root])
        self._req = 0
        self.obj_rev = make_objective_rev(PID)
        self.fit_verifier = FakeFitVerifier(default_admit=True)
        now_ref = lambda: 1005.0
        self.store = PlanAuthorityStore(self.root / "authority.sqlite3", clock=now_ref)
        self.addCleanup(self.store.close)

        rev = self.import_model(make_tiny_model_dir(self.root, "j3200-base"))
        self.detail = build_model_detail(model_ref_of(rev), registry=self.registry)
        self.manifest_dg = self.detail["card"]["identity"]["manifest_digest"]
        self.j_detail = {**self.detail, "step": 3200, "checkpoint_id": "J@3200"}
        self.j_model_loader = lambda ref: dict(self.j_detail)
        self.t = builtin_r41_template(project_id=PID)
        self.fixture = builtin_r41_fixture()
        self.loaders = {
            "objective": lambda ref: self.obj_rev.to_dict(),
            "model": self.j_model_loader,
        }

    def import_model(self, directory):
        pv = self.registry.preview({"kind": "local", "locator": str(directory)},
                                   project_id=PID, artifact_kind=None)
        if not pv["usable"]:
            raise AssertionError(f"fixture model preview unusable: {pv['errors']}")
        self._req += 1
        return self.registry.commit(pv, project_id=PID, model_id="org/j-hymt", id="J3200",
                                    request_key=f"req-r41-{self._req}")

    def make_bindings(self, **extra):
        v_zh = make_view(direction="zh-my", role="FIT")
        v_my = make_view(direction="my-zh", role="FIT")
        v_dev = make_view(direction="zh-my", role="DEV_SELECTION", tag="dev1")
        b = {
            "objective": self.obj_rev.to_dict(),
            "template": self.t.to_dict(),
            "model": self.j_detail,
            "start_ref": {
                "label": "J", "step": 3200, "content_digest": self.manifest_dg,
                "adapter": self.fixture["settings"]["adapter"],
            },
            "views": {"zh-my": v_zh.to_dict(), "my-zh": v_my.to_dict(), "dev": v_dev.to_dict()},
            "environment": make_gpu_snapshot(pid=PID).to_dict(),
            "acceptance": make_protocol(PID).to_dict(),
            "task_type": "fine_tuning",
        }
        b.update(extra)
        return b

    def make_overrides(self, **extra):
        settings = self.fixture["settings"]
        ov = {
            "seed": settings["seed"],
            "backend": "transformers_trl",
            "rank": settings["rank"],
            "alpha": settings["alpha"],
            "learning_rate": settings["peak_lr"],
            "max_steps": settings["steps"],
            "warmup_steps": settings["warmup_steps"],
            "lr_scheduler_type": "cosine",
            "max_grad_norm": settings["clip"],
            "dropout": settings["dropout"],
            "dtype": "float16",
            "adapter": settings["adapter"],
            "sampling_budget": r41_sampling_budget(self.fixture),
        }
        ov.update(extra)
        return ov

    def compile(self, bindings=None, overrides=None, *, verifier="default", loaders="default"):
        b = self.make_bindings() if bindings is None else bindings
        o = self.make_overrides() if overrides is None else overrides
        kw = {}
        kw["fit_admission_verifier"] = self.fit_verifier if verifier == "default" else verifier
        kw["loaders"] = self.loaders if loaders == "default" else loaders
        return compile_plan(PID, b, o, now=1005.0, **kw)

    def test_05c_instantiation_replay_graph_declarations_and_stable_digests(self):
        t_digest_before = self.t.digest
        comp = self.compile()
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertEqual(comp.preflight.blockers, ())
        self.assertIsNone(comp.confirmation)
        self.assertIs(comp.confirmation_verified, False)

        # Plan and graph identity bind to the exact R41 TemplateRevision digest.
        pd = comp.plan.to_dict()
        pfd = comp.preflight.to_dict()
        cd = comp.to_dict()
        for d in (pd, pfd, cd):
            for flag in ("runnable", "training_authorized", "autostart"):
                self.assertIs(d[flag], False)
        self.assertIs(pfd["cuda_context_resident"], False)
        self.assertIs(pfd["gpu_allocated"], False)
        self.assertEqual(comp.plan.graph["template_digest"], self.t.digest)
        self.assertEqual(pd["bindings"]["template"]["digest"], self.t.digest)
        self.assertEqual(comp.plan.graph["autostart"], False)
        self.assertEqual(comp.plan.graph["runnable"], False)
        self.assertEqual(comp.plan.graph["training_authorized"], False)

        # Twelve instantiated graph nodes, all input slots bound, J fixed at J@3200.
        gnodes = {n["id"]: n for n in comp.plan.graph["nodes"]}
        self.assertEqual(set(gnodes), set(R41_NODE_IDS))
        self.assertFalse(any("LR2" in nid for nid in gnodes))
        for nid, gn in gnodes.items():
            self.assertIs(gn["bound"], True, nid)
            self.assertEqual(gn["unbound_slots"], [], nid)
        self.assertEqual(set(comp.plan.bindings["slot_bindings"]), {"base", "fit", "dev", "protocol"})
        for sname, info in comp.plan.bindings["slot_bindings"].items():
            self.assertIs(info["bound"], True, sname)

        sr = pd["bindings"]["start_ref"]
        self.assertEqual(sr["label"], "J")
        self.assertEqual(sr["step"], 3200)
        self.assertEqual(sr["id"], "J@3200")
        self.assertEqual(sr["content_digest"], self.manifest_dg)
        self.assertEqual(pd["bindings"]["start"]["adapter"], "continue_J_weights_reset_optimizer")

        # Effective parameters reflect frozen R41 settings where 05C models them.
        params = comp.plan.parameters
        self.assertEqual(params["rank"], 32)
        self.assertEqual(params["alpha"], 64)
        self.assertEqual(params["learning_rate"], 1e-5)
        self.assertEqual(params["max_steps"], 800)
        self.assertEqual(params["warmup_steps"], 40)
        self.assertEqual(params["lr_scheduler_type"], "cosine")
        self.assertEqual(params["max_grad_norm"], 1.0)
        self.assertEqual(params["dropout"], 0.0)
        self.assertEqual(params["seed"], 0)
        self.assertEqual(params["dtype"], "float16")
        self.assertEqual(len(params["target_modules"]), 7)

        # Sampling pool budget declaration is carried in plan cost_range; paid calls NONE.
        self.assertEqual(pd["cost_range"]["sampling_budget"], r41_sampling_budget(self.fixture))
        self.assertEqual(pd["cost_range"]["paid_calls"], "NONE")
        self.assertIs(pd["cost_range"]["training_authorized"], False)

        # Graph slot bindings separate FIT training/mining from DEV_SELECTION evaluation.
        self.assertEqual(gnodes["D1"]["input_refs"]["fit"], "input.fit")
        self.assertEqual(gnodes["D1"]["inputs"]["fit"]["role"], "FIT")
        self.assertEqual(gnodes["D1"]["inputs"]["fit"]["view"], "FIT_SOURCE_MANIFEST")
        fit_vrefs = gnodes["D1"]["inputs"]["fit"]["view_refs"]
        self.assertEqual({v["role"] for v in fit_vrefs}, {"FIT"})
        self.assertEqual({v["partition"] for v in fit_vrefs}, {"train"})
        self.assertEqual(gnodes["D1"]["input_refs"]["selection"], "C_select.decision")
        self.assertEqual(gnodes["A1"]["inputs"]["data"]["role"], "DEV_SELECTION")
        self.assertEqual(gnodes["A1"]["inputs"]["data"]["view"], "DEV_SELECTION_EVAL_ONLY")
        self.assertEqual(gnodes["D2"]["input_refs"], {"data": "D1.pairs", "model": "input.base"})
        self.assertEqual(gnodes["E2"]["input_refs"], {"selection": "E1.decision"})
        self.assertEqual(gnodes["E2"]["depends_on"], ["E1"])
        self.assertEqual(gnodes["E2"]["output_ports"]["receipt"]["type"], "QuantizationReceipt")
        self.assertEqual(gnodes["C_select"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(gnodes["C_select"]["conditional_parents"], ["C50"])
        self.assertEqual(gnodes["E1"]["join"], "success_or_explicit_policy_skip")
        self.assertEqual(gnodes["E1"]["conditional_parents"], ["D2"])

        # All three arms instantiate from the SAME fixed J base binding (not chained weights).
        arm_model_bindings = []
        for aid in ARM_IDS:
            self.assertEqual(gnodes[aid]["input_refs"]["model"], "input.base", aid)
            arm_model_bindings.append(canonical(gnodes[aid]["bound_inputs"]["model"]))
        self.assertEqual(arm_model_bindings[0], arm_model_bindings[1])
        self.assertEqual(arm_model_bindings[0], arm_model_bindings[2])
        self.assertEqual(gnodes["C0"]["bound_inputs"]["model"]["content_digest"],
                         pd["bindings"]["model_identity"]["content_digest"])

        # C50 report is an actual instantiated candidate input of C_select alongside C25.
        self.assertEqual(gnodes["C_select"]["inputs"]["candidate"], ["C25.report", "C50.report"])
        self.assertEqual(gnodes["C_select"]["bound_inputs"]["candidate"], ["C25.report", "C50.report"])
        self.assertEqual(gnodes["C_select"]["required_parents"], ["A1", "C0", "C25"])

        # D1/D2 numeric budgets are resolved in instantiated graph node parameters and pinned in plan.parameters,
        # while 05C explicitly reports runtime_consumed=False (graph/budget parameters, NOT trainer backend params).
        self.assertEqual(gnodes["D1"]["parameters"],
                         {"max_fit_per_direction": 1000, "target_pairs_per_direction": 256})
        self.assertEqual(gnodes["D2"]["parameters"]["effective_batch_size"], 8)
        self.assertEqual(gnodes["D2"]["parameters"]["preference_steps"], 64)
        for shared_pk in ("learning_rate", "warmup_steps", "max_length", "lr_scheduler_type",
                          "max_grad_norm", "alpha", "dropout", "rank", "seed"):
            self.assertEqual(gnodes["D2"]["parameters"][shared_pk], params[shared_pk], shared_pk)
        self.assertEqual(params["d1_max_fit_per_direction"], 1000)
        self.assertEqual(params["d1_target_pairs_per_direction"], 256)
        self.assertEqual(params["d2_effective_batch_size"], 8)
        self.assertEqual(params["d2_preference_steps"], 64)
        pprev = pfd["parameter_preview"]
        for pname in ("d1_max_fit_per_direction", "d1_target_pairs_per_direction",
                      "d2_effective_batch_size", "d2_preference_steps"):
            self.assertIs(pprev[pname]["non_training_or_graph_param"], True, pname)
            self.assertIs(pprev[pname]["runtime_consumed"], False, pname)

        # Stateless compile_plan NEVER writes any authority store tables.
        with self.store._db() as db:
            for table in ("plan_records", "preflight_records", "confirmations", "confirmation_revocations"):
                cnt = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                self.assertEqual(cnt, 0, f"{table} must stay empty for stateless preview")

        # Even with a READY preflight, R41 preview cannot self-authorize a run.
        vs = verify_run_submission(
            PID, plan_digest=comp.plan.digest, preflight_digest=comp.preflight.preflight_digest,
            confirmed=True, now=1005.0, store=self.store, fit_admission_verifier=self.fit_verifier)
        self.assertIs(vs["ok"], False)
        self.assertIs(vs["accepted_for_dispatch"], False)
        self.assertIn("PLAN_NOT_FOUND_IN_STORE", vs["reasons"])
        self.assertIn("CONFIRMATION_REQUIRED", vs["reasons"])
        self.assertIs(vs["training_authorized"], False)
        self.assertIs(vs["runnable"], False)

        # Stable digests on identical inputs (fresh copies); input template not mutated.
        comp2 = self.compile(self.make_bindings(), self.make_overrides())
        self.assertEqual(comp2.plan.digest, comp.plan.digest)
        self.assertEqual(comp2.preflight.preflight_digest, comp.preflight.preflight_digest)
        self.assertEqual(canonical(comp2.to_dict()), canonical(comp.to_dict()))
        self.assertEqual(self.t.digest, t_digest_before)

        # Changing seed (05C 改种子) forks plan digest (requires recompute, never silent reuse).
        comp_seed1 = self.compile(overrides=self.make_overrides(seed=1))
        self.assertNotEqual(comp_seed1.plan.digest, comp.plan.digest)
        self.assertEqual(comp_seed1.plan.parameters["seed"], 1)

        # D1 L2 hard cap (<=1000 FIT rows per direction) is enforced by 05C parameter bounds.
        comp_over_cap = self.compile(overrides=self.make_overrides(d1_max_fit_per_direction=1001))
        self.assertEqual(comp_over_cap.preflight.state, "BLOCKED")
        self.assertIn("PARAMETER_OUT_OF_RANGE", comp_over_cap.preflight.blockers)
        # Changing an in-range D1 budget rebinds D1 graph parameter and forks plan digest.
        comp_pairs128 = self.compile(overrides=self.make_overrides(d1_target_pairs_per_direction=128))
        self.assertEqual(comp_pairs128.preflight.state, "READY", comp_pairs128.preflight.issues)
        self.assertNotEqual(comp_pairs128.plan.digest, comp.plan.digest)
        g128 = {n["id"]: n for n in comp_pairs128.plan.graph["nodes"]}
        self.assertEqual(g128["D1"]["parameters"]["target_pairs_per_direction"], 128)

        # Declared template metadata base pin alone fixes J@3200 even if caller omits start_ref.
        b_no_sr = self.make_bindings()
        b_no_sr.pop("start_ref", None)
        comp_meta_only = self.compile(b_no_sr, loaders={"objective": lambda ref: self.obj_rev.to_dict()})
        self.assertEqual(comp_meta_only.plan.bindings["start_ref"]["step"], 3200)
        self.assertEqual(comp_meta_only.plan.bindings["start_ref"]["id"], "J@3200")

    def test_05c_unadmitted_fit_and_protected_views_only_preview_never_authorize(self):
        b = self.make_bindings()
        o = self.make_overrides()

        # 1) Missing live FIT verifier -> FIT_ADMISSION_UNVERIFIED, BLOCKED preview only.
        c_no_v = self.compile(b, o, verifier=None)
        self.assertEqual(c_no_v.preflight.state, "BLOCKED")
        self.assertIn("FIT_ADMISSION_UNVERIFIED", c_no_v.preflight.blockers)
        self.assertIs(c_no_v.to_dict()["training_authorized"], False)

        # 2) Server FIT admission rejects -> FIT_ADMISSION_REJECTED, never runnable.
        c_rej = self.compile(b, o, verifier=FakeFitVerifier(default_admit=False))
        self.assertEqual(c_rej.preflight.state, "BLOCKED")
        self.assertIn("FIT_ADMISSION_REJECTED", c_rej.preflight.blockers)
        self.assertIs(c_rej.to_dict()["training_authorized"], False)

        # 3) Protected / non-FIT views (INDEPENDENT_EVAL, RETENTION) cannot fill FIT slots.
        for protected_role in ("INDEPENDENT_EVAL", "RETENTION"):
            vp = make_view(role=protected_role, tag="prot1").to_dict()
            self.assertNotIn(vp["partition"], ("train",))
            b_prot = self.make_bindings(views={"fit": vp, "zh-my": vp})
            c_prot = self.compile(b_prot, o)
            self.assertEqual(c_prot.preflight.state, "BLOCKED")
            self.assertIn("FIT_ROLE_REQUIRED", c_prot.preflight.blockers)
            self.assertIn("FIT_VIEW_REQUIRED", c_prot.preflight.blockers)
            self.assertIs(c_prot.to_dict()["training_authorized"], False)

        # 3b) Even when a holdout-partition protected view is smuggled alongside valid FIT views,
        #     it never binds into any of the 12 instantiated node inputs (FIT/DEV only).
        vp_holdout = ViewRef.create(
            project_id=PID, id="view-eval-holdout-sec1", revision=1, dataset_id="ds-protected-holdout",
            dataset_revision=1, dataset_digest=digest({"dataset": "ds-protected-holdout"}), direction="zh-my",
            domain="translation", role="INDEPENDENT_EVAL", sampling={"limit": 100}, partition="holdout",
            partition_digest=digest({"part": "holdout"}), mapping_digest=digest({"mapping": "zh-my"}),
        ).to_dict()
        b_smuggle = self.make_bindings()
        b_smuggle["views"] = {**b_smuggle["views"], "holdout": vp_holdout}
        c_sm = self.compile(b_smuggle, o)
        self.assertEqual(c_sm.preflight.state, "READY", c_sm.preflight.issues)
        for gn in c_sm.plan.graph["nodes"]:
            bound_blob = canonical(gn.get("bound_inputs", {})).decode("utf-8")
            self.assertNotIn(vp_holdout["digest"], bound_blob, gn["id"])
            self.assertNotIn(vp_holdout["id"], bound_blob, gn["id"])
        self.assertIs(c_sm.plan.to_dict()["training_authorized"], False)
        self.assertIs(c_sm.preflight.to_dict()["cuda_context_resident"], False)

        # 4) HOLD / UNKNOWN CPU-only environment (no CUDA): preview computed, BLOCKED/HOLD,
        #    never resident on CUDA and never authorized; digests remain deterministic.
        cpu_env = make_hold_cpu_snapshot(pid=PID).to_dict()
        self.assertIs(cpu_env["cuda_available"], False)
        b_cpu = self.make_bindings(environment=cpu_env)
        c_cpu1 = self.compile(b_cpu, o)
        c_cpu2 = self.compile(b_cpu, o)
        self.assertEqual(c_cpu1.preflight.state, "BLOCKED")
        self.assertIn("ENVIRONMENT_CAPABILITY_HOLD", c_cpu1.preflight.blockers)
        self.assertIs(c_cpu1.preflight.to_dict()["cuda_context_resident"], False)
        self.assertIs(c_cpu1.preflight.to_dict()["gpu_allocated"], False)
        self.assertIs(c_cpu1.plan.to_dict()["training_authorized"], False)
        self.assertEqual(c_cpu1.plan.digest, c_cpu2.plan.digest)
        self.assertEqual(c_cpu1.preflight.preflight_digest, c_cpu2.preflight.preflight_digest)

    def test_05c_fixed_j3200_pin_rejects_lr2_and_wrong_start_evidence(self):
        b = self.make_bindings()
        o = self.make_overrides()

        # Template metadata pins expected_start J@3200 via metadata.base; even without
        # caller start_ref the plan start_ref resolves to J step 3200.
        c_default = self.compile(b, o)
        self.assertEqual(c_default.preflight.state, "READY")
        self.assertEqual(c_default.plan.bindings["start_ref"]["id"], "J@3200")
        self.assertEqual(c_default.plan.bindings["start_ref"]["step"], 3200)

        # 1) Paused LR2 model (step 200) supplied via authoritative model loader -> WRONG_START_J,
        #    both against explicit J start_ref pin and against template metadata J@3200 pin alone.
        lr2_detail = {**self.detail, "step": 200, "checkpoint_id": "LR2@200"}
        c_lr2_model = self.compile(
            b, o, loaders={"objective": self.loaders["objective"], "model": lambda ref: lr2_detail})
        self.assertEqual(c_lr2_model.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_lr2_model.preflight.blockers)
        b_no_sr = dict(b)
        b_no_sr.pop("start_ref", None)
        c_lr2_meta = self.compile(
            b_no_sr, o, loaders={"objective": self.loaders["objective"], "model": lambda ref: lr2_detail})
        self.assertEqual(c_lr2_meta.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_lr2_meta.preflight.blockers)

        # 2) start_ref attempts LR2 step 200 / label LR2 -> WRONG_START_J.
        c_lr2_sr = self.compile(dict(b, start_ref={
            "label": "LR2", "step": 200, "content_digest": self.manifest_dg,
        }), o)
        self.assertEqual(c_lr2_sr.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_lr2_sr.preflight.blockers)

        # 3) Wrong J checkpoint step on model loader (3100) -> WRONG_START_J.
        j3100 = {**self.detail, "step": 3100, "checkpoint_id": "J@3100"}
        c_j3100 = self.compile(b, o, loaders={
            "objective": self.loaders["objective"], "model": lambda ref: j3100})
        self.assertEqual(c_j3100.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_j3100.preflight.blockers)

        # 4) Wrong content_digest pin -> WRONG_START_J.
        c_wrong_hash = self.compile(dict(b, start_ref={
            "label": "J", "step": 3200, "content_digest": "f" * 64,
        }), o)
        self.assertEqual(c_wrong_hash.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_wrong_hash.preflight.blockers)

        # 5) Adapter mode mismatch against template adapter declaration -> WRONG_START_J.
        c_bad_adapter = self.compile(dict(b, start_ref={
            "label": "J", "step": 3200, "content_digest": self.manifest_dg,
            "adapter": "fresh_from_scratch_adapter",
        }), o)
        self.assertEqual(c_bad_adapter.preflight.state, "BLOCKED")
        self.assertIn("WRONG_START_J", c_bad_adapter.preflight.blockers)

        # 6) Valid explicit start_ref with adapter pin matching template adapter -> READY.
        c_good_sr = self.compile(dict(b, start_ref={
            "label": "J", "step": 3200, "content_digest": self.manifest_dg,
            "adapter": "continue_J_weights_reset_optimizer",
        }), o)
        self.assertEqual(c_good_sr.preflight.state, "READY", c_good_sr.preflight.issues)

    def test_clean_subprocess_replay_has_no_torch_cuda_or_external_process_and_same_digests(self):
        # Pure JSON-serializable bindings so parent and subprocess compile identical inputs.
        bindings = self.make_bindings()
        # With loaders=None objective full body and model full detail self-verify.
        overrides = self.make_overrides()
        json.dumps({"bindings": bindings, "overrides": overrides})  # ensure pure JSON

        parent_comp = compile_plan(PID, copy.deepcopy(bindings), copy.deepcopy(overrides),
                                   now=1005.0, fit_admission_verifier=FakeFitVerifier(), loaders=None)
        self.assertEqual(parent_comp.preflight.state, "READY", parent_comp.preflight.issues)
        parent_t = builtin_r41_template(project_id=PID)
        parent_c = compile_template(parent_t)

        bundle_path = self.root / "r41_subprocess_bundle.json"
        write_json(bundle_path, {"project_id": PID, "bindings": bindings, "overrides": overrides})

        script = r'''
import json, os, subprocess, sys

BLOCKED_ROOTS = {"torch", "transformers", "trl", "peft"}

class _NoTorchFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED_ROOTS:
            raise RuntimeError("forbidden ML/CUDA import during R41 replay: " + fullname)
        return None

sys.meta_path.insert(0, _NoTorchFinder())
os.environ["CUDA_VISIBLE_DEVICES"] = ""

def _forbid_popen(*args, **kwargs):
    raise RuntimeError("external process spawn forbidden during R41 replay")

subprocess.Popen = _forbid_popen
os.system = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("os.system forbidden"))

src_dir, test_dir, bundle_file = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, src_dir)
sys.path.insert(0, test_dir)

import test_r6_r41_boundary_replay as h
from xmodel_ext.contracts import digest, loads
from xmodel_ext.contracts.builtin import BUILTIN_R41_JSON, builtin_r41_fixture, builtin_r41_template
from xmodel_ext.contracts.template_graph import compile_template
from xmodel_ext.workflow.plan_compiler import compile_plan

assert "torch" not in sys.modules and "transformers" not in sys.modules

fixture = builtin_r41_fixture()
t = builtin_r41_template(project_id="proj-r6-10a")
tc = compile_template(t)
assert tc.valid, tc.diagnostics

case_arms = {}
for case in fixture["cases"]:
    m = case["min_per_direction"]
    facts = h.r41_facts(m, c25_safe=True, d_enabled=False)
    rep = h.replay_gate_only(tc.dag, facts)
    assert rep["ran_arms"] == case["arms"], (m, rep["ran_arms"])
    case_arms[str(m)] = rep["ran_arms"]

bundle = json.loads(open(bundle_file, encoding="utf-8").read())
comp = compile_plan(bundle["project_id"], bundle["bindings"], bundle["overrides"],
                    now=1005.0, fit_admission_verifier=h.FakeFitVerifier(), loaders=None)
assert comp.preflight.state == "READY", comp.preflight.blockers

# CWD must not contain docs/ (isolated temp dir); builtin fixture still matched frozen digest.
import pathlib
assert not (pathlib.Path.cwd() / "docs").exists()
assert digest(loads(BUILTIN_R41_JSON)) == digest(fixture)

out = {
    "ok": True,
    "fixture_digest": digest(fixture),
    "template_digest": t.digest,
    "graph_digest": tc.dag["graph_digest"],
    "dag_digest": tc.dag["digest"],
    "plan_digest": comp.plan.digest,
    "preflight_digest": comp.preflight.preflight_digest,
    "case_arms": case_arms,
    "torch_in_modules": "torch" in sys.modules,
    "transformers_in_modules": "transformers" in sys.modules,
    "cuda_context_resident": comp.preflight.to_dict()["cuda_context_resident"],
    "gpu_allocated": comp.preflight.to_dict()["gpu_allocated"],
    "runnable": comp.to_dict()["runnable"],
    "training_authorized": comp.to_dict()["training_authorized"],
    "autostart": comp.to_dict()["autostart"],
}
print(json.dumps(out, sort_keys=True))
'''
        # Run inside an empty directory with no docs/ checkout to prove self-containment.
        with tempfile.TemporaryDirectory() as isolated_cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script,
                 str(ROOT / "src"), str(Path(__file__).resolve().parent), str(bundle_path)],
                cwd=isolated_cwd, capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertIs(out["ok"], True)
        self.assertEqual(out["fixture_digest"], R41_CANONICAL_DIGEST)
        self.assertEqual(out["template_digest"], parent_t.digest)
        self.assertEqual(out["graph_digest"], parent_c.dag["graph_digest"])
        self.assertEqual(out["dag_digest"], parent_c.dag["digest"])
        self.assertEqual(out["plan_digest"], parent_comp.plan.digest)
        self.assertEqual(out["preflight_digest"], parent_comp.preflight.preflight_digest)
        self.assertEqual(out["case_arms"], {str(c["min_per_direction"]): c["arms"]
                                           for c in self.fixture["cases"]})
        self.assertIs(out["torch_in_modules"], False)
        self.assertIs(out["transformers_in_modules"], False)
        self.assertIs(out["cuda_context_resident"], False)
        self.assertIs(out["gpu_allocated"], False)
        for flag in ("runnable", "training_authorized", "autostart"):
            self.assertIs(out[flag], False)


if __name__ == "__main__":
    unittest.main()
