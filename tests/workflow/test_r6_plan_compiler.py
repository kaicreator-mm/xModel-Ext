"""R6 05C plan instantiation & preflight tests (CPU-only, offline, no CUDA/GPU).

Covers hardened 05C contracts after independent review:
- P0 strict digest integrity (mandatory digests, full graph & EffectiveConfig body
  verification, state in plan digest, no forgeable confirmation flags on preflight);
- P0 store-anchored run authorization via real `PlanAuthorityStore` (client bodies,
  `confirmed=True`, self-minted PlanConfirmation or stripped digests NEVER authorize);
- FIT: live verifier required for training FIT, self-minted static Admission never
  proves admission, live revocation at confirm/submit blocks; ViewRef role rules;
- task_type never spoofable via overrides; capability consistency;
- ref loader verification, method/preset ref pinning, strict J pin fields;
- 04B blockers propagation and parameter consistency; HOLD/UNKNOWN env fail-closed;
- from_scratch real structure dims and sha256 tokenizer evidence; P2 optional params,
  unknown overrides, canonical digest stability, acceptance verification, lineage.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from xmodel_ext.contracts import ContractError, canonical, digest
from xmodel_ext.contracts.identity import EvaluationProtocol, MatchedBudgetPlan, record_identity
from xmodel_ext.contracts.methods import new_method_revision, new_preset
from xmodel_ext.contracts.studio import (
    BINDING_REQUIREMENTS,
    PLAN_STATES,
    TASK_TYPES,
    Objective,
    PlanConfirmation,
    PlanRevision,
    Preflight,
    StartRef,
    binding_requirements,
    new_objective_revision,
)
from xmodel_ext.contracts.template_graph import TemplateRevision, compile_template, template_from_r41
from xmodel_ext.data.processing.multilingual import Admission, ViewRef
from xmodel_ext.evaluation.protocol import compile_protocol, new_eval_method
from xmodel_ext.models.lineage import build_model_detail
from xmodel_ext.models.registry import ModelImportRegistry
from xmodel_ext.workflow.environments import CapabilitySnapshot, EnvironmentRef
from xmodel_ext.workflow.plan_authority import PlanAuthorityStore
from xmodel_ext.workflow.plan_compiler import (
    InMemoryTrustedPlanStore,
    PlanCompiler,
    PlanRevisionConflict,
    compiler_for_service,
    compile_plan,
    confirm_plan,
    preview_plan,
    verify_confirmation,
    verify_preflight,
    verify_run_submission,
)
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.state import StateConflict
from xmodel_ext.contracts.data_factory import DataFactoryConfig
from xmodel_ext.data.generation.studio import build_generation_template
from xmodel_ext.teacher.batch import BatchLimits

PID = "proj-r6-05c"
OTHER_PID = "proj-other"
GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# Offline fixture builders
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


def make_base_dir(base, name, *, hidden=4, vocab=16, layers=1, model_type="llama"):
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "config.json", {
        "model_type": model_type, "architectures": ["LlamaForCausalLM"],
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
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n# fixture\n", encoding="utf-8")
    return d


def make_adapter_dir(base, name, declared_base, *, rank=4, hidden=4):
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "adapter_config.json", {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank * 2,
        "lora_dropout": 0.0, "bias": "none", "target_modules": ["q_proj", "v_proj"],
        "base_model_name_or_path": str(declared_base),
    })
    tensors = []
    for mod in ("q_proj", "v_proj"):
        stem = f"base_model.model.model.layers.0.self_attn.{mod}"
        tensors.append((f"{stem}.lora_A.weight", [rank, hidden]))
        tensors.append((f"{stem}.lora_B.weight", [hidden, rank]))
    write_safetensors(d / "adapter_model.safetensors", tensors)
    (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return d


def model_ref_of(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def make_objective_rev(pid=PID, obj_id="obj-main", revision=1):
    obj = Objective(languages=("zh", "my"), domain="mobile-translation", deployment="offline-mobile",
                    quality_priorities=("domain_quality",), comparator=None)
    return new_objective_revision(pid, obj_id, revision, obj)


def make_view(*, direction="zh-my", role="FIT", pid=PID, dataset_id="ds-main", tag="v1"):
    part = "train" if role == "FIT" else ("dev" if role == "DEV_SELECTION" else "cal")
    return ViewRef.create(
        project_id=pid, id=f"view-{role.lower().replace('_', '')}-{direction.replace('-', '')}-{tag}",
        revision=1, dataset_id=dataset_id, dataset_revision=1,
        dataset_digest=digest({"dataset": dataset_id}), direction=direction, domain="translation",
        role=role, sampling={"per_direction_per_step": 8, "budget": 6400} if role == "FIT" else {"limit": 200},
        partition=part, partition_digest=digest({"part": part, "direction": direction, "role": role}),
        mapping_digest=digest({"mapping": direction}),
    )


def make_fit_admission(view, *, admitted=True, reasons=(), credential_id="cred-fit-1"):
    return Admission.create(
        project_id=view.project_id, role="FIT", dataset_digest=view.dataset_digest,
        projection_digest=digest({"projection": view.id}), directions=(view.direction,),
        admitted=admitted, reasons=list(reasons), view_digests=(view.digest,),
        credential_id=credential_id, authority="server-fit-authority",
    )


class FakeServerFitVerifier:
    """TEST DOUBLE for server DatasetRegistry.verify_multilingual_training_admission.

    Holds server-side decisions not controlled by plan bindings. Tests can flip a
    decision to simulate live admission revocation between preview and confirm/run.
    """

    def __init__(self, default_admit=True):
        self.default_admit = default_admit
        self.by_digest = {}
        self.calls = []

    def admit(self, view):
        self.by_digest[view.digest] = make_fit_admission(view, admitted=True)
        return view.digest

    def reject(self, view, reason="FIT_CREDENTIAL_REVOKED"):
        self.by_digest[view.digest] = make_fit_admission(view, admitted=False, reasons=[reason])
        return view.digest

    def __call__(self, project_id, view_ref, credential=None):
        self.calls.append((project_id, view_ref["digest"], credential))
        vdg = view_ref["digest"]
        if vdg in self.by_digest:
            return self.by_digest[vdg]
        if self.default_admit:
            v = ViewRef.from_dict({k: view_ref[k] for k in ViewRef.__dataclass_fields__ if k in view_ref})
            return make_fit_admission(v, admitted=True)
        v = ViewRef.from_dict({k: view_ref[k] for k in ViewRef.__dataclass_fields__ if k in view_ref})
        return make_fit_admission(v, admitted=False, reasons=["FIT_ADMISSION_REJECTED_DEFAULT"])


def make_budget():
    return MatchedBudgetPlan("application", *["a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64, "f" * 64])


def make_protocol(role="DEV_SELECTION", directions=("zh-my", "my-zh"), *, pid=PID, view_refs=None):
    return compile_protocol(new_eval_method(pid, "eval-main", 1, role=role,
                                            directions=list(directions), view_refs=view_refs), project_id=pid)


def make_gpu_snapshot(*, pid=PID, env_id="env-gpu", cc=(7, 0), sampled_at=1000.0, ttl=60.0,
                      total=16 * GIB, free=15 * GIB):
    contract = {
        "schema": "environment-capability-contract-v1", "torch_version": "2.10.0",
        "gpus": [{"index": 0, "uuid": "GPU-abc", "capability": list(cc), "total_memory_bytes": total}],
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
                             "capability": list(cc), "compute_capability": f"{cc[0]}.{cc[1]}",
                             "total_memory_bytes": total, "free_memory_bytes": free}]},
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


def lora_template(*, project_id=PID, revision=1, metadata=None, protocol=None, fit_role=True):
    fit_port = {"type": "DatasetManifest", "role": "FIT", "view": "FIT_SOURCE_MANIFEST"} if fit_role else {
        "type": "DatasetManifest"}
    return TemplateRevision(
        project_id=project_id, template_id="lora-study", revision=revision, title="LoRA study",
        slots=[
            {"name": "student", "port": {"type": "ModelRef", "role": "student"}, "required": True},
            {"name": "fit", "port": fit_port, "required": True},
            {"name": "budget", "port": {"type": "MatchedBudgetPlan"}, "required": True},
        ],
        nodes=[{
            "id": "train", "kind": "capability", "capability": "training.lora_sft",
            "inputs": {"student": "input.student", "data": "input.fit", "budget": "input.budget"},
            "parameters": {"rank": "param.rank", "learning_rate": "param.learning_rate",
                           "max_steps": "param.max_steps"},
        }],
        parameters={
            "rank": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
            "learning_rate": {"type": "number", "default": 2e-4, "exclusiveMinimum": 0},
            "max_steps": {"type": "integer", "default": 10, "minimum": 1},
            "seed": {"type": "integer", "default": 42, "minimum": 0, "maximum": 4294967295},
        },
        protocol=protocol, metadata=dict(metadata or {}),
    )


def scratch_template(*, project_id=PID):
    return TemplateRevision(
        project_id=project_id, template_id="scratch-study", revision=1, title="From scratch",
        slots=[{"name": "fit", "port": {"type": "ViewRef", "role": "FIT"}, "required": True}],
        nodes=[{
            "id": "pretrain", "kind": "capability", "capability": "training.from_scratch",
            "input_ports": {"data": {"type": "ViewRef", "role": "FIT"}},
            "output_ports": {"model": {"type": "ModelRevision"}},
            "inputs": {"data": "input.fit"},
            "parameters": {"learning_rate": "param.learning_rate", "max_steps": "param.max_steps",
                           "seed": "param.seed"},
        }],
        parameters={
            "learning_rate": {"type": "number", "default": 1e-4, "exclusiveMinimum": 0},
            "max_steps": {"type": "integer", "default": 10, "minimum": 1},
            "seed": {"type": "integer", "default": 0, "minimum": 0},
        },
        metadata={"task_type": "from_scratch"},
    )


def data_template(*, project_id=PID, with_required_model_slot=False):
    slots = [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}]
    input_ports = {"dataset": {"type": "DatasetRevision", "required": False}}
    inputs = {}
    if with_required_model_slot:
        slots.append({"name": "model_slot", "port": {"type": "ModelRef"}, "required": True})
        input_ports["student"] = {"type": "ModelRef", "required": True}
        inputs["student"] = "input.model_slot"
    nodes = [{
        "id": "gen", "kind": "capability", "capability": "data.custom.generate",
        "input_ports": input_ports, "output_ports": {"candidate": {"type": "DatasetRevision"}},
        "inputs": inputs, "parameters": {"max_new_tokens": "param.max_new_tokens"},
    }]
    return TemplateRevision(
        project_id=project_id, template_id="data-task", revision=1, title="Data task",
        slots=slots, nodes=nodes,
        parameters={"max_new_tokens": {"type": "integer", "default": 64, "minimum": 1, "maximum": 512}},
        metadata={"task_type": "data"},
    )


def eval_template(*, project_id=PID):
    return TemplateRevision(
        project_id=project_id, template_id="eval-task", revision=1, title="Evaluation",
        slots=[
            {"name": "model", "port": {"type": "ModelRef", "role": "student"}, "required": True},
            {"name": "dev", "port": {"type": "ViewRef", "role": "DEV_SELECTION"}, "required": True},
            {"name": "protocol", "port": {"type": "EvaluationProtocol"}, "required": True},
        ],
        nodes=[{
            "id": "score", "kind": "capability", "capability": "evaluation.custom_score",
            "input_ports": {
                "model": {"type": "ModelRef", "role": "student"},
                "data": {"type": "ViewRef", "role": "DEV_SELECTION"},
                "protocol": {"type": "EvaluationProtocol"},
            },
            "output_ports": {"report": {"type": "EvaluationReport"}},
            "inputs": {"model": "input.model", "data": "input.dev", "protocol": "input.protocol"},
        }],
        parameters={},
    )


class Base05CTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = ModelImportRegistry(self.root / "models", approved_roots=[self.root])
        self._req = 0
        self.fit_authority = FakeServerFitVerifier()
        self._objectives = {}
        obj = make_objective_rev()
        self.obj_rev = obj
        self._objectives[(obj.ref.id, obj.ref.revision)] = obj
        self.loaders = {"model": self._model_loader, "objective": self._objective_loader}
        self.store_now = 1005.0
        self.store = PlanAuthorityStore(self.root / "authority.sqlite3",
                                        clock=lambda: self.store_now, confirmation_ttl=120.0)
        self.addCleanup(self.store.close)

    def _model_loader(self, ref):
        return build_model_detail(
            {"project_id": ref["project_id"], "kind": "model", "id": ref["id"],
             "revision": ref.get("revision"), "digest": ref.get("digest")},
            registry=self.registry,
        )

    def _objective_loader(self, ref):
        key = (ref["id"], ref.get("revision"))
        if key not in self._objectives:
            raise KeyError("objective not found")
        return self._objectives[key]

    def import_model(self, directory, *, model_id="org/base", entity_id="BaseModel", pid=PID, artifact_kind=None):
        pv = self.registry.preview({"kind": "local", "locator": str(directory)},
                                   project_id=pid, artifact_kind=artifact_kind)
        if not pv["usable"]:
            raise AssertionError(f"fixture model preview unusable: {pv['errors']}")
        self._req += 1
        return self.registry.commit(pv, project_id=pid, model_id=model_id, id=entity_id,
                                    request_key=f"req-{self._req}")

    def detail(self, rev):
        return build_model_detail(model_ref_of(rev), registry=self.registry)

    def fine_bindings(self, detail=None, *, pid=PID, snap=None):
        if detail is None:
            if not hasattr(self, "_default_detail"):
                self._default_detail = self.detail(self.import_model(make_base_dir(self.root, "default-fine-base")))
            detail = self._default_detail
        view = make_view(pid=pid)
        return {
            "objective": self.obj_rev, "template": lora_template(project_id=pid),
            "model": detail, "views": {"fit": view},
            "environment": snap or make_gpu_snapshot(pid=pid),
            "acceptance": make_protocol(pid=pid), "budget": make_budget(),
        }

    def compile_fine(self, bindings=None, overrides=None, *, now=1005.0, use_verifier=True, **kw):
        b = bindings if bindings is not None else self.fine_bindings()
        o = overrides if overrides is not None else {"backend": "transformers_trl", "seed": 0}
        kw.setdefault("fit_admission_verifier", self.fit_authority if use_verifier else None)
        kw.setdefault("loaders", self.loaders)
        return compile_plan(PID, b, o, now=now, **kw)

    def save_comp(self, comp):
        self.store.save_plan(comp.plan.project_id, comp.plan.to_storage_dict(), plan_digest=comp.plan.digest)
        self.store.save_preflight(
            comp.preflight.project_id, comp.preflight.to_storage_dict(),
            preflight_digest=comp.preflight.preflight_digest, plan_digest=comp.plan.digest,
            state=comp.preflight.state, blockers=list(comp.preflight.blockers),
            verifier_evidence={"fit_mode": "live"},
        )


# ---------------------------------------------------------------------------
# 1. Hardened value contracts & P0 strict digest tests
# ---------------------------------------------------------------------------

class HardenedContractTests(Base05CTest):
    def test_from_dict_requires_mandatory_digests_on_plan_preflight_confirmation(self):
        comp = self.compile_fine()
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)

        p = comp.plan.to_dict()
        for missing in ("digest", "plan_digest"):
            d = dict(p)
            d.pop(missing)
            with self.assertRaises(ContractError, msg=missing):
                PlanRevision.from_dict(d)
        d = dict(p)
        d.pop("digest")
        d.pop("plan_digest")
        d["state"] = "BLOCKED"
        with self.assertRaises(ContractError):
            PlanRevision.from_dict(d)

        pf = comp.preflight.to_dict()
        for missing in ("preflight_digest", "digest"):
            d = dict(pf)
            d.pop(missing)
            with self.assertRaises(ContractError, msg=missing):
                Preflight.from_dict(d)

        # Tampered state / blockers / confirmation flags rejected.
        d = dict(pf)
        d["state"] = "BLOCKED"
        d["blockers"] = ["SNAPSHOT_STALE"]
        with self.assertRaises(ContractError):
            Preflight.from_dict(d)
        for flag in ("confirmation_valid", "confirmed"):
            d = dict(pf)
            d[flag] = True
            with self.assertRaises(ContractError):
                Preflight.from_dict(d)
        self.assertIs(comp.preflight.confirmed, False)
        self.assertIs(comp.preflight.confirmation_valid, False)

    def test_plan_digest_binds_state_graph_and_effective_config_full_bodies(self):
        comp = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 0, "rank": 16})
        plan = comp.plan
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)

        # 1) state is a non-authority display mirror: excluded from plan_digest, never used by verify_*.
        d = plan.to_dict()
        d["state"] = "BLOCKED"
        self.assertEqual(PlanRevision.from_dict(d).digest, plan.digest)
        self.assertEqual(PlanRevision(**{**{k: v for k, v in plan.to_dict().items() if k in PlanRevision.__dataclass_fields__}, "state": "BLOCKED"}).digest, plan.digest)

        # 2) Mutate graph node resolved parameter (keep graph.bound_digest string unchanged) -> from_dict rejects.
        g_tamper = copy.deepcopy(plan.to_dict())
        node = next(n for n in g_tamper["graph"]["nodes"] if n["id"] == "train")
        node["parameters"]["rank"] = 63
        with self.assertRaises(ContractError):
            PlanRevision.from_dict(g_tamper)

        # Even constructing a new PlanRevision with altered graph recomputes a different plan_digest.
        p_fields = {k: v for k, v in plan.to_dict().items()
                    if k in PlanRevision.__dataclass_fields__}
        g2 = copy.deepcopy(g_tamper["graph"])
        p2 = PlanRevision(**{**p_fields, "graph": g2})
        self.assertNotEqual(p2.digest, plan.digest)

        # 3) Mutate graph slot bound value -> digest changes.
        g3 = copy.deepcopy(plan.graph)
        fit_val = g3["slots"]["fit"]["value"]
        fit_val["manifest_digest"] = "0" * 64
        p3 = PlanRevision(**{**p_fields, "graph": g3})
        self.assertNotEqual(p3.digest, plan.digest)

        # 4) Mutate effective_config inner config -> EffectiveConfig.from_dict rejects tampered inner identity.
        eff_tamper = copy.deepcopy(plan.to_dict())
        eff_tamper["effective_config"]["config"]["SFTConfig"]["max_steps"] = 777
        with self.assertRaises(ContractError):
            PlanRevision.from_dict(eff_tamper)

        eff_tamper2 = copy.deepcopy(plan.to_dict())
        eff_tamper2["effective_config"]["parameters"]["seed"] = 88
        with self.assertRaises(ContractError):
            PlanRevision.from_dict(eff_tamper2)

        # 5) Parameter consistency enforced: changing plan.parameters while keeping eff.parameters raises.
        p_bad = {**p_fields, "parameters": {**plan.parameters, "seed": 77}}
        with self.assertRaises(ContractError):
            PlanRevision(**p_bad)

    def test_plan_confirmation_plain_value_not_self_authorizing(self):
        comp = self.compile_fine()
        c = PlanConfirmation(PID, comp.plan.plan_id, comp.plan.digest, comp.preflight.preflight_digest)
        self.assertEqual(PlanConfirmation.from_dict(c.to_dict()).confirmation_digest, c.confirmation_digest)
        d = c.to_dict()
        d.pop("confirmation_digest")
        with self.assertRaises(ContractError):
            PlanConfirmation.from_dict(d)
        # Without store, even a well-formed confirmation object is never trusted.
        res = verify_confirmation(comp.plan, comp.preflight, c, now=1010.0)
        self.assertFalse(res["valid"])
        self.assertIn("TRUSTED_AUTHORITY_REQUIRED", res["reasons"])


# ---------------------------------------------------------------------------
# 2. P0 store-anchored run authorization with real PlanAuthorityStore
# ---------------------------------------------------------------------------

class StoreAuthorizationTests(Base05CTest):
    def _ready_comp(self, overrides=None, now=1005.0):
        o = overrides or {"backend": "transformers_trl", "seed": 0, "rank": 16}
        comp = self.compile_fine(overrides=o, now=now)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.save_comp(comp)
        return comp

    def test_store_happy_flow_confirm_verify_and_run_submission(self):
        comp = self._ready_comp()
        rec = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                           preflight_digest=comp.preflight.preflight_digest,
                           confirmed=True, actor="human-alice", now=1008.0, ttl_seconds=60.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        # Native store receipt shape (not fed into 6-field PlanConfirmation.from_dict).
        self.assertIn("confirmation_id", rec)
        self.assertIn("expires_at", rec)
        self.assertEqual(rec["confirmed"], True)
        self.assertEqual(rec["revoked"], False)
        self.assertEqual(rec["training_authorized"], False)
        self.assertEqual(rec["runnable"], False)
        self.assertEqual(rec["plan_digest"], comp.plan.digest)
        self.assertEqual(rec["preflight_digest"], comp.preflight.preflight_digest)

        vc = verify_confirmation(store=self.store, project_id=PID, plan_digest=comp.plan.digest,
                                 preflight_digest=comp.preflight.preflight_digest,
                                 confirmation=rec, now=1010.0,
                                 fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(vc["valid"], vc)
        self.assertFalse(vc["training_authorized"])

        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1011.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(vs["ok"], vs)
        self.assertTrue(vs["accepted_for_dispatch"])
        self.assertEqual(vs["training_authorized"], False)
        self.assertEqual(vs["runnable"], False)
        self.assertEqual(vs["autostart"], False)

    def test_p0_blocked_preflight_digest_stripping_or_client_bodies_never_authorize(self):
        # BLOCKED preflight from fine-tune missing model (self-minted via pure compile_plan).
        b = self.fine_bindings()
        b["model"] = None
        blocked = self.compile_fine(b)
        self.assertEqual(blocked.preflight.state, "BLOCKED")

        # Attack A: pure client bodies + confirmed=True with NO store.
        forged_pf = blocked.preflight.to_dict()
        forged_pf.pop("digest", None)
        forged_pf.pop("preflight_digest", None)
        forged_pf["state"] = "READY"
        forged_pf["blockers"] = []
        forged_pf["plannable"] = True
        forged_pf["can_confirm"] = True
        res_no_store = verify_run_submission(
            PID, blocked.plan, forged_pf, confirmed=True, now=1006.0,
            fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(res_no_store["ok"])
        self.assertFalse(res_no_store["accepted_for_dispatch"])
        self.assertIn("TRUSTED_AUTHORITY_REQUIRED", res_no_store["reasons"])

        # Attack B: store present, but attacker never stored plan/preflight (or stored blocked one).
        res_not_stored = verify_run_submission(
            PID, blocked.plan, forged_pf, plan_digest=blocked.plan.digest,
            preflight_digest=forged_pf.get("preflight_digest") or ("f" * 64), confirmed=True, store=self.store,
            now=1006.0, fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(res_not_stored["ok"])

        # Save the genuinely BLOCKED preflight into store; even with forged client body,
        # verify_run_submission loads authoritative preflight from store (BLOCKED) and refuses.
        self.save_comp(blocked)
        forged_from_real = blocked.preflight.to_dict()
        forged_from_real["state"] = "READY"
        forged_from_real["blockers"] = []
        res_store_blocked = verify_run_submission(
            PID, blocked.plan, forged_from_real, plan_digest=blocked.plan.digest,
            preflight_digest=blocked.preflight.preflight_digest, confirmed=True, store=self.store,
            now=1006.0, fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(res_store_blocked["ok"])
        self.assertFalse(res_store_blocked["accepted_for_dispatch"])

        # confirm_plan also refuses to issue confirmation on a store BLOCKED preflight.
        with self.assertRaises(ContractError):
            confirm_plan(PID, store=self.store, plan_digest=blocked.plan.digest,
                         preflight_digest=blocked.preflight.preflight_digest,
                         actor="attacker", now=1006.0,
                         fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)

    def test_p0_self_minted_confirmation_or_confirmed_true_alone_never_authorizes(self):
        comp = self._ready_comp()
        # Without calling store.issue_confirmation / confirm_plan, store has NO confirmation record.
        self_minted = PlanConfirmation(PID, comp.plan.plan_id, comp.plan.digest, comp.preflight.preflight_digest)

        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, confirmation=self_minted.to_dict(), now=1007.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs["ok"], vs)
        self.assertFalse(vs["accepted_for_dispatch"])

        vc = verify_confirmation(store=self.store, project_id=PID, plan_digest=comp.plan.digest,
                                 preflight_digest=comp.preflight.preflight_digest,
                                 confirmation=self_minted, now=1007.0,
                                 fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vc["valid"])

        # confirmed=False with a real stored confirmation still refuses run submission.
        confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                     preflight_digest=comp.preflight.preflight_digest, actor="user-1", now=1007.0,
                     fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        vs_false = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                         preflight_digest=comp.preflight.preflight_digest,
                                         confirmed=False, now=1008.0,
                                         fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs_false["ok"])
        self.assertIn("CONFIRMATION_REQUIRED", vs_false["reasons"])

    def test_confirmation_expiry_and_revocation_enforced_at_submission(self):
        comp = self._ready_comp()
        rec = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                           preflight_digest=comp.preflight.preflight_digest, actor="u1",
                           now=1005.0, ttl_seconds=20.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        ok_before = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                          preflight_digest=comp.preflight.preflight_digest,
                                          confirmed=True, now=1024.0,
                                          fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(ok_before["ok"], ok_before)
        expired = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                        preflight_digest=comp.preflight.preflight_digest,
                                        confirmed=True, confirmation=rec, now=1025.0,
                                        fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(expired["ok"])
        self.assertFalse(verify_confirmation(
            store=self.store, project_id=PID, plan_digest=comp.plan.digest,
            preflight_digest=comp.preflight.preflight_digest, confirmation=rec, now=1025.0,
            fit_admission_verifier=self.fit_authority, loaders=self.loaders)["valid"])

        # Revoke before expiry -> immediately invalid.
        rec2 = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                            preflight_digest=comp.preflight.preflight_digest, actor="u1",
                            now=1030.0, ttl_seconds=60.0,
                            fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        self.store.revoke_confirmation(PID, rec2["confirmation_id"], actor="security", now=1031.0)
        after_revoke = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                             preflight_digest=comp.preflight.preflight_digest,
                                             confirmed=True, confirmation=rec2, now=1032.0,
                                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(after_revoke["ok"])

    def test_overrides_drift_on_confirm_and_submit_without_bindings(self):
        comp = self._ready_comp(overrides={"backend": "transformers_trl", "seed": 0})
        confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                     preflight_digest=comp.preflight.preflight_digest, actor="u1", now=1006.0,
                     fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)

        # Omitted overrides (None) uses stored overrides -> succeeds (no false mismatch).
        ok_default = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                           preflight_digest=comp.preflight.preflight_digest,
                                           confirmed=True, now=1007.0,
                                           fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(ok_default["ok"], ok_default)

        # Explicit seed change without bindings -> rejected.
        drift = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                      preflight_digest=comp.preflight.preflight_digest,
                                      confirmed=True, overrides={"backend": "transformers_trl", "seed": 9},
                                      now=1007.0, fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(drift["ok"])
        self.assertTrue({"OVERRIDES_CHANGED", "PLAN_DIGEST_MISMATCH"} & set(drift["reasons"]), drift)

        # Explicit seed change at confirm also rejected even though client omitted bindings.
        comp2 = self._ready_comp(overrides={"backend": "transformers_trl", "seed": 5})
        with self.assertRaises(ContractError) as ctx:
            confirm_plan(PID, store=self.store, plan_digest=comp2.plan.digest,
                         preflight_digest=comp2.preflight.preflight_digest, actor="u1",
                         overrides={"backend": "transformers_trl", "seed": 6}, now=1006.0,
                         fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        self.assertIn(ctx.exception.code, ("OVERRIDES_CHANGED", "PLAN_DIGEST_MISMATCH", "OVERRIDES_MISMATCH"),
                      ctx.exception.code)

    def test_confirm_and_verify_with_external_store_lacking_writers_fail_closed(self):
        comp = self.compile_fine()
        with self.assertRaises(ContractError) as ctx:
            confirm_plan(PID, comp.plan, comp.preflight, confirmed=True, actor="u", now=1005.0)
        self.assertIn("TRUSTED_AUTHORITY_REQUIRED", str(ctx.exception) + str(getattr(ctx.exception, "code", "")))

        # verify_confirmation requires store/confirmation loader.
        r = verify_confirmation(comp.plan, comp.preflight, None, now=1005.0)
        self.assertFalse(r["valid"])
        self.assertIn("TRUSTED_AUTHORITY_REQUIRED", r["reasons"])


# ---------------------------------------------------------------------------
# 3. FIT admission, DatasetManifest bridging & task_type / slot security
# ---------------------------------------------------------------------------

class FitAndTaskTypeSecurityTests(Base05CTest):
    def test_training_requires_live_verifier_self_minted_admission_not_accepted(self):
        v = make_view()
        self_minted = make_fit_admission(v, admitted=True)  # Public dataclass -> self-mintable!
        b = self.fine_bindings()
        b["admissions"] = [self_minted]  # client supplies receipt directly

        no_verifier = self.compile_fine(b, use_verifier=False)
        self.assertEqual(no_verifier.preflight.state, "BLOCKED")
        self.assertIn("FIT_ADMISSION_UNVERIFIED", no_verifier.preflight.blockers)
        self.assertFalse(no_verifier.preflight.can_confirm)

        # With live server verifier injected, verifier is called and governs.
        b["admissions"] = [make_fit_admission(v, admitted=False, reasons=["CLIENT_FAKE_REJECT"])]
        ok = self.compile_fine(b, use_verifier=True)
        self.assertEqual(ok.preflight.state, "READY", ok.preflight.issues)
        self.assertTrue(self.fit_authority.calls, "live fit_admission_verifier must be called")

    def test_live_fit_revocation_blocks_confirm_and_run_submission(self):
        comp = self.compile_fine()
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.save_comp(comp)

        # Revoke FIT admission in the server-side verifier between preview and confirm.
        self.fit_authority.reject(make_view(), "FIT_CREDENTIAL_REVOKED")
        with self.assertRaises(ContractError) as ctx:
            confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                         preflight_digest=comp.preflight.preflight_digest, actor="u1", now=1008.0,
                         fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        self.assertIn("FIT", str(getattr(ctx.exception, "code", "")) + str(ctx.exception))

        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1009.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs["ok"])
        self.assertTrue(any(c.startswith("FIT_ADMISSION") for c in vs["reasons"]), vs)

    def test_dataset_manifest_slot_bridges_viewref_and_checks_view_admission(self):
        # Slot is DatasetManifest but bound value originates from a 03C ViewRef: verifier MUST run on that ViewRef.
        b = self.fine_bindings()
        calls_before = len(self.fit_authority.calls)
        comp = self.compile_fine(b)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertGreater(len(self.fit_authority.calls), calls_before)
        slot_val = comp.plan.graph["slots"]["fit"]["value"]
        self.assertEqual(slot_val["view_ref"]["digest"], make_view().digest)

        # Bare legacy DatasetManifest in views pool cannot satisfy training FIT slot (requires exact ViewRef).
        b2 = self.fine_bindings()
        dm_dict = {"manifest_digest": "a" * 64, "role": "FIT", "view": "FIT_SOURCE_MANIFEST", "namespace": "application"}
        b2["views"] = {"fit": dm_dict}
        b2.pop("admissions", None)
        bad = self.compile_fine(b2)
        self.assertEqual(bad.preflight.state, "BLOCKED")
        self.assertTrue({"FIT_VIEW_REF_REQUIRED", "FIT_VIEW_REQUIRED", "SLOT_UNBOUND"} & set(bad.preflight.blockers),
                        bad.preflight.blockers)

    def test_overrides_task_type_data_cannot_reclassify_training_graph(self):
        b = self.fine_bindings()
        comp = compile_plan(PID, b, {"task_type": "data", "seed": 0}, task_type=None, now=1005.0,
                            fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertNotEqual(comp.plan.task_type, "data")
        self.assertFalse(comp.preflight.model_exempt)
        self.assertIn("UNKNOWN_PARAMETER", comp.preflight.blockers)

    def test_bindings_task_type_data_on_training_graph_rejected_by_capability_check(self):
        b = self.fine_bindings()
        b["task_type"] = "data"
        comp = self.compile_fine(b)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("TASK_TYPE_CAPABILITY_MISMATCH", comp.preflight.blockers)
        self.assertFalse(comp.preflight.model_exempt)

    def test_explicit_slots_cross_project_role_and_arbitrary_dict_rejected(self):
        # Explicit slot with DEV_SELECTION view into training FIT slot.
        b = self.fine_bindings()
        dev_view = make_view(role="DEV_SELECTION")
        b["slots"] = {"fit": dev_view.to_dict()}
        c1 = self.compile_fine(b)
        self.assertEqual(c1.preflight.state, "BLOCKED")
        self.assertTrue({"FIT_ROLE_REQUIRED", "FIT_VIEW_REF_REQUIRED", "SLOT_TYPE_MISMATCH"} & set(c1.preflight.blockers))

        # Explicit cross-project model ref in slot.
        foreign_ref = {"project_id": OTHER_PID, "kind": "model", "id": "M", "revision": 1, "digest": "a" * 64}
        b2 = self.fine_bindings()
        b2["slots"] = {"student": foreign_ref}
        c2 = self.compile_fine(b2)
        self.assertEqual(c2.preflight.state, "BLOCKED")
        self.assertIn("CROSS_PROJECT_REFERENCE", c2.preflight.blockers)

        # Arbitrary dict into typed budget slot rejected.
        b3 = self.fine_bindings()
        b3["slots"] = {"budget": {"arbitrary": "dict", "not": "a budget"}}
        c3 = self.compile_fine(b3)
        self.assertEqual(c3.preflight.state, "BLOCKED")
        self.assertFalse(c3.plan.graph["slots"]["budget"]["bound"])

    def test_role_none_slot_consumed_by_training_cannot_take_dev_view(self):
        # Template slot omits role; node input port omits role, but node is a training capability.
        t = TemplateRevision(
            project_id=PID, template_id="roleless-train", revision=1,
            slots=[{"name": "fit", "port": {"type": "ViewRef"}, "required": True}],
            nodes=[{"id": "tr", "kind": "capability", "capability": "training.custom_fit",
                    "input_ports": {"data": {"type": "ViewRef"}},
                    "output_ports": {"model": {"type": "ModelRevision"}},
                    "inputs": {"data": "input.fit"}}],
            parameters={"seed": {"type": "integer", "default": 0}},
        )
        dev_view = make_view(role="DEV_SELECTION")
        comp = compile_plan(PID, {"template": t, "views": {"fit": dev_view}, "environment": make_gpu_snapshot()},
                            {"backend": "transformers_trl"}, task_type="fine_tuning", now=1005.0,
                            fit_admission_verifier=self.fit_authority)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertFalse(comp.plan.graph["slots"]["fit"]["bound"])
        self.assertTrue({"FIT_ROLE_REQUIRED", "FIT_VIEW_REQUIRED", "FIT_VIEW_REF_REQUIRED", "SLOT_UNBOUND",
                         "MODEL_REQUIRED"} & set(comp.preflight.blockers))

    def test_multilingual_bundle_and_live_verifier_overrides_static_claim(self):
        base_detail = self.detail(self.import_model(make_base_dir(self.root, "ml-base")))
        v = make_view()
        bundle = {"project_id": PID, "role": "FIT", "view_refs": {v.direction: v.to_dict()},
                  "admissions": {v.direction: make_fit_admission(v, admitted=False, reasons=["STATIC_REJECT"]).to_dict()}}
        b = self.fine_bindings(base_detail)
        b["views"] = bundle
        # Static receipt says REJECTED, live verifier says ADMITTED -> live verifier governs.
        comp = self.compile_fine(b)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)


# ---------------------------------------------------------------------------
# 4. Model/objective/method/preset ref loader verification & missing base
# ---------------------------------------------------------------------------

class RefAndBaseModelTests(Base05CTest):
    def test_finetune_missing_model_or_adapter_missing_base_blocked(self):
        b = self.fine_bindings()
        b["model"] = None
        comp = self.compile_fine(b)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("MODEL_REQUIRED", comp.preflight.blockers)
        self.assertFalse(comp.binding_report_ok("model") if hasattr(comp, "binding_report_ok") else comp.preflight.binding_report["model"]["ok"])

        base_dir = make_base_dir(self.root, "declared-b")
        adir = make_adapter_dir(self.root, "ad-orphan", str(self.root / "nonexistent-base-dir"))
        arev = self.import_model(adir, model_id="org/ad", entity_id="AdOrphan", artifact_kind="ADAPTER")
        adetail = self.detail(arev)
        self.assertEqual(adetail["lineage"]["base_state"], "MISSING_PARENT")
        comp2 = self.compile_fine(self.fine_bindings(adetail))
        self.assertEqual(comp2.preflight.state, "BLOCKED")
        self.assertIn("BASE_MODEL_MISSING", comp2.preflight.blockers)

    def test_adapter_explicit_wrong_base_and_matching_base(self):
        base_a = make_base_dir(self.root, "ba")
        base_b = make_base_dir(self.root, "bb", hidden=8)
        adir = make_adapter_dir(self.root, "ada", base_a)
        arev = self.import_model(adir, model_id="org/ada", entity_id="Ada", artifact_kind="ADAPTER")
        adetail = self.detail(arev)
        # Import base A and base B AFTER adapter so we also test explicit base resolution.
        brev_a = self.import_model(base_a, model_id="org/ba", entity_id="Ba")
        brev_b = self.import_model(base_b, model_id="org/bb", entity_id="Bb")
        b = self.fine_bindings(adetail)
        b["base_model"] = self.detail(brev_b)
        bad = self.compile_fine(b)
        self.assertEqual(bad.preflight.state, "BLOCKED")
        self.assertIn("BASE_MODEL_MISMATCH", bad.preflight.blockers)

        b["base_model"] = self.detail(brev_a)
        good = self.compile_fine(b)
        self.assertEqual(good.preflight.state, "READY", good.preflight.issues)
        self.assertIsNotNone(good.plan.bindings["base_model"])

    def test_loader_is_authoritative_over_caller_forged_model_detail_and_checks_version(self):
        # Adapter really missing base in registry; caller tampers detail dict claiming base_state RESOLVED.
        adir = make_adapter_dir(self.root, "ad-forge", str(self.root / "missing-x"))
        arev = self.import_model(adir, model_id="org/adf", entity_id="AdF", artifact_kind="ADAPTER")
        detail = self.detail(arev)
        forged = copy.deepcopy(detail)
        forged["lineage"]["base_state"] = "RESOLVED"
        forged["lineage"]["base_model"]["resolved"] = True
        forged["lineage"]["base_ref"] = forged["ref"]
        comp = self.compile_fine(self.fine_bindings(forged))
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("BASE_MODEL_MISSING", comp.preflight.blockers,
                      "loader's authoritative model detail must be used, not caller-forged lineage")

        # Loader returning mismatched digest -> MODEL_REF_MISMATCH blocker.
        wrong_ref = model_ref_of(arev)
        wrong_ref["digest"] = "0" * 64
        b = self.fine_bindings(forged)
        b["model"] = wrong_ref
        comp2 = self.compile_fine(b)
        self.assertEqual(comp2.preflight.state, "BLOCKED")
        self.assertTrue({"MODEL_REF_MISMATCH", "MODEL_NOT_FOUND"} & set(comp2.preflight.blockers))

    def test_bare_refs_without_loader_not_ready_for_model_or_objective(self):
        base_rev = self.import_model(make_base_dir(self.root, "bare-base"))
        mref = model_ref_of(base_rev)
        oref = self.obj_rev.ref and {k: getattr(self.obj_rev.ref, k) for k in ("project_id", "kind", "id", "revision", "digest")}
        b = {
            "objective": oref, "template": lora_template(), "model": mref,
            "views": {"fit": make_view()}, "environment": make_gpu_snapshot(),
            "acceptance": make_protocol(), "budget": make_budget(),
        }
        comp = compile_plan(PID, b, {"backend": "transformers_trl"}, now=1005.0,
                            fit_admission_verifier=self.fit_authority)  # no loaders
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("MODEL_REF_UNVERIFIED", comp.preflight.blockers)
        self.assertIn("OBJECTIVE_REF_UNVERIFIED", comp.preflight.blockers)
        self.assertFalse(comp.preflight.binding_report["model"]["ok"])
        self.assertFalse(comp.preflight.binding_report["objective"]["ok"])

    def test_objective_loader_version_mismatch_rejected(self):
        other_obj = make_objective_rev(obj_id="obj-other", revision=1)
        self._objectives[(other_obj.ref.id, other_obj.ref.revision)] = other_obj
        b = self.fine_bindings()
        # Objective ref points to obj-main but loader returns obj-other (mismatched id/digest).
        b["objective"] = {k: getattr(self.obj_rev.ref, k) for k in ("project_id", "kind", "id", "revision", "digest")}
        bad_loaders = {"model": self._model_loader,
                       "objective": lambda ref: other_obj}
        comp = compile_plan(PID, b, {"backend": "transformers_trl"}, now=1005.0,
                            loaders=bad_loaders, fit_admission_verifier=self.fit_authority)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertTrue({"OBJECTIVE_REF_MISMATCH", "OBJECTIVE_REF_UNVERIFIED"} & set(comp.preflight.blockers))

    def test_method_and_preset_refs_pinned_verified_and_never_treated_as_params(self):
        mr = new_method_revision(PID, "lora_sft", 1, parameters={"rank": 8, "learning_rate": 2e-4})
        mr2 = new_method_revision(PID, "lora_sft", 2, parameters={"rank": 12})
        preset = new_preset(PID, "p-lora", "lora_sft", parameters={"rank": 16, "max_steps": 20})
        methods_db = {mr.ref["digest"]: mr, mr2.ref["digest"]: mr2}
        presets_db = {preset.ref["digest"]: preset}
        m_loaders = {
            **self.loaders,
            "method": lambda ref: methods_db.get(ref["digest"]) or (_ for _ in ()).throw(KeyError("method")),
            "preset": lambda ref: presets_db.get(ref["digest"]) or (_ for _ in ()).throw(KeyError("preset")),
        }

        b = self.fine_bindings()
        b["method"] = dict(mr.ref)
        b["preset"] = dict(preset.ref)
        comp = compile_plan(PID, b, {"device": "cpu", "seed": 0}, now=1005.0,
                            loaders=m_loaders, fit_admission_verifier=self.fit_authority)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertEqual(comp.plan.bindings["method"]["digest"], mr.digest)
        self.assertEqual(comp.plan.bindings["preset"]["digest"], preset.digest)
        self.assertNotIn("preset_id", comp.plan.parameters)
        self.assertNotIn("preset_id", comp.plan.overrides)

        # Preset ref pinned into plan digest: changing preset ref changes plan.digest.
        preset2 = new_preset(PID, "p-lora2", "lora_sft", parameters={"rank": 24})
        presets_db[preset2.ref["digest"]] = preset2
        b2 = dict(b)
        b2["preset"] = dict(preset2.ref)
        comp_b = compile_plan(PID, b2, {"device": "cpu", "seed": 0}, now=1005.0,
                              loaders=m_loaders, fit_admission_verifier=self.fit_authority)
        self.assertNotEqual(comp_b.plan.digest, comp.plan.digest)

        # Wrong method revision returned by loader -> METHOD_REF_MISMATCH blocker.
        bad_m_loaders = dict(m_loaders)
        bad_m_loaders["method"] = lambda ref: mr2
        bad = compile_plan(PID, b, {"device": "cpu"}, now=1005.0,
                           loaders=bad_m_loaders, fit_admission_verifier=self.fit_authority)
        self.assertEqual(bad.preflight.state, "BLOCKED")
        self.assertIn("METHOD_REF_MISMATCH", bad.preflight.blockers)

        # Method ref without loader is not trusted.
        no_loader_m = compile_plan(PID, b, {"device": "cpu"}, now=1005.0,
                                   loaders={"model": self._model_loader, "objective": self._objective_loader},
                                   fit_admission_verifier=self.fit_authority)
        self.assertEqual(no_loader_m.preflight.state, "BLOCKED")
        self.assertIn("METHOD_REF_UNVERIFIED", no_loader_m.preflight.blockers)
        self.assertIn("PRESET_REF_UNVERIFIED", no_loader_m.preflight.blockers)
        self.assertEqual(no_loader_m.plan.bindings["method"]["digest"], mr.digest)

    def test_plan_compiler_facade_and_in_memory_store_end_to_end(self):
        pc = PlanCompiler(store=InMemoryTrustedPlanStore(clock=lambda: 1005.0),
                          loaders=self.loaders, fit_admission_verifier=self.fit_authority,
                          clock=lambda: 1005.0)
        comp = pc.preview(self.fine_bindings(), {"backend": "transformers_trl", "seed": 0}, project_id=PID)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        rec = pc.confirm(comp.plan.digest, comp.preflight.preflight_digest, actor="tester", now=1006.0, confirmed=True)
        self.assertTrue(rec["confirmed"])
        vs = pc.verify_run_submission(PID, plan_digest=comp.plan.digest,
                                      preflight_digest=comp.preflight.preflight_digest,
                                      confirmed=True, now=1007.0)
        self.assertTrue(vs["ok"], vs)
        # PlanCompiler.confirm forward loaders properly: wrong overrides rejected.
        with self.assertRaises(ContractError):
            pc.confirm(comp.plan.digest, comp.preflight.preflight_digest, overrides={"backend": "transformers_trl", "seed": 99}, now=1007.0, confirmed=True, actor="tester")

    def test_in_memory_store_revision_conflict_guard(self):
        store = InMemoryTrustedPlanStore(clock=lambda: 1005.0)
        p1 = PlanRevision(PID, "plan-x", 1, "data", "READY")
        p2 = PlanRevision(PID, "plan-x", 1, "data", "BLOCKED")
        store.save_plan(PID, p1)
        with self.assertRaises(PlanRevisionConflict):
            store.save_plan(PID, p2)


# ---------------------------------------------------------------------------
# 5. Strict J / StartRef verification
# ---------------------------------------------------------------------------

class JStrictTests(Base05CTest):
    def test_j_all_pinned_fields_strictly_checked(self):
        detail = self.detail(self.import_model(make_base_dir(self.root, "j-base")))
        manifest_dg = detail["card"]["identity"]["manifest_digest"]
        config_dg = detail["card"]["identity"]["config_digest"]
        tok_dg = detail["card"]["identity"]["manifest_digest"]  # replaced below with model tokenizer evidence
        # Compute model tokenizer digest via plan's tokenizer summary from happy compile or derive via model detail:
        from xmodel_ext.workflow.plan_compiler import _tokenizer_from_files
        items = detail["files"]["items"]
        tok_digest, _, _ = _tokenizer_from_files(items)
        self.assertIsNotNone(tok_digest)

        j_model = {**detail, "step": 3200, "checkpoint_id": "J@3200"}

        base_sj = {
            "label": "J", "step": 3200, "content_digest": manifest_dg,
            "tokenizer_digest": tok_digest, "adapter": "continue_J_weights_reset_optimizer",
        }
        b = self.fine_bindings(j_model)
        b["start_ref"] = dict(base_sj)
        b["adapter"] = "continue_J_weights_reset_optimizer"
        ok = self.compile_fine(b)
        self.assertEqual(ok.preflight.state, "READY", ok.preflight.issues)
        self.assertEqual(ok.plan.bindings["start_ref"]["step"], 3200)

        # config_digest cannot impersonate weight content_digest.
        b_cfg = self.fine_bindings(j_model)
        b_cfg["start_ref"] = {**base_sj, "content_digest": config_dg}
        c_cfg = self.compile_fine(b_cfg)
        self.assertIn("WRONG_START_J", c_cfg.preflight.blockers)

        # Missing step evidence on model when step-only pin -> unverified, never skipped.
        b_nostep = self.fine_bindings(detail)  # detail has no top-level step or checkpoint_id
        b_nostep["start_ref"] = {"label": "J", "step": 3200}
        c_ns = self.compile_fine(b_nostep)
        self.assertEqual(c_ns.preflight.state, "BLOCKED")
        self.assertTrue({"START_REF_UNVERIFIED", "START_REF_REQUIRED"} & set(c_ns.preflight.blockers), c_ns.preflight.blockers)

        # Wrong step -> WRONG_START_J (model record carrying step=3100 evidence without loader override).
        b_badstep = self.fine_bindings({**detail, "step": 3100, "checkpoint_id": "J@3100"})
        b_badstep["start_ref"] = {"label": "J", "step": 3200}
        c_bs = compile_plan(PID, b_badstep, {"backend": "transformers_trl", "seed": 0}, now=1005.0,
                            loaders={"objective": self._objective_loader},
                            fit_admission_verifier=self.fit_authority)
        self.assertIn("WRONG_START_J", c_bs.preflight.blockers)

        # Tokenizer digest mismatch -> WRONG_START_J.
        b_tok = self.fine_bindings(j_model)
        b_tok["start_ref"] = {**base_sj, "tokenizer_digest": "9" * 64}
        b_tok["adapter"] = "continue_J_weights_reset_optimizer"
        self.assertIn("WRONG_START_J", self.compile_fine(b_tok).preflight.blockers)

        # Adapter mismatch between expected_start_ref and start_ref -> WRONG_START_J.
        b_ad = self.fine_bindings(j_model)
        b_ad["expected_start_ref"] = {**base_sj, "adapter": "continue_J_weights_reset_optimizer"}
        b_ad["start_ref"] = {**base_sj, "adapter": "fresh_from_scratch_adapter"}
        self.assertIn("WRONG_START_J", self.compile_fine(b_ad).preflight.blockers)

        # base_digest pin with explicit base model evidence.
        b_base = self.fine_bindings(j_model)
        base_hashes_dg = manifest_dg
        b_base["base_model"] = j_model
        b_base["start_ref"] = {**base_sj, "base_digest": base_hashes_dg}
        b_base["adapter"] = "continue_J_weights_reset_optimizer"
        ok_base = self.compile_fine(b_base)
        self.assertEqual(ok_base.preflight.state, "READY", ok_base.preflight.issues)
        b_base_bad = dict(b_base)
        b_base_bad["start_ref"] = {**base_sj, "base_digest": "7" * 64}
        self.assertIn("WRONG_START_J", self.compile_fine(b_base_bad).preflight.blockers)

    def test_model_card_direct_input_supported(self):
        detail = self.detail(self.import_model(make_base_dir(self.root, "card-direct")))
        b = self.fine_bindings()
        b["model"] = detail["card"]  # pass ModelCard directly (no loader)
        # Remove model loader so card body itself used; objective loader can remain.
        comp = compile_plan(PID, b, {"backend": "transformers_trl", "seed": 0}, now=1005.0,
                            loaders={"objective": self._objective_loader},
                            fit_admission_verifier=self.fit_authority)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertEqual(comp.plan.bindings["model"]["digest"], detail["ref"]["digest"])


# ---------------------------------------------------------------------------
# 6. EffectiveConfig blockers, parameter consistency, HOLD environment fail-closed
# ---------------------------------------------------------------------------

class EffectiveConfigAndEnvTests(Base05CTest):
    def test_eff_non_flow_blockers_all_block_preflight(self):
        # Unverified backend llama_factory emits LLAMA_FACTORY_ADAPTER_UNVERIFIED in 04B blockers.
        comp = self.compile_fine(overrides={"backend": "llama_factory", "seed": 0})
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("LLAMA_FACTORY_ADAPTER_UNVERIFIED", comp.preflight.blockers)

        # Standing workflow reminder code alone does NOT block READY fine-tune.
        ok = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 0})
        self.assertEqual(ok.preflight.state, "READY", ok.preflight.issues)
        self.assertIn("PREFLIGHT_DATA_MODEL_AND_EXPLICIT_RUN_ADMISSION_REQUIRED",
                      ok.plan.effective_config["blockers"])
        self.assertNotIn("PREFLIGHT_DATA_MODEL_AND_EXPLICIT_RUN_ADMISSION_REQUIRED", ok.preflight.blockers)

    def test_parameters_plan_graph_and_eff_share_single_truth(self):
        comp = self.compile_fine(overrides={"backend": "transformers_trl", "rank": 24, "max_steps": 7, "seed": 0})
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        eff_params = comp.plan.effective_config["parameters"]
        for k, v in eff_params.items():
            self.assertEqual(comp.plan.parameters[k], v, f"param mismatch {k}")
        node = next(n for n in comp.plan.graph["nodes"] if n["id"] == "train")
        for k in ("rank", "max_steps", "learning_rate"):
            self.assertEqual(node["parameters"][k], comp.plan.parameters[k])
        self.assertEqual(comp.plan.parameters["seed"], 0)

    def test_sm70_bf16_unknown_params_nan_and_seed_zero_distinct(self):
        bf16 = self.compile_fine(overrides={"backend": "transformers_trl", "dtype": "bfloat16"})
        self.assertEqual(bf16.preflight.state, "BLOCKED")
        self.assertTrue(any("BF16" in c for c in bf16.preflight.blockers))

        unk = self.compile_fine(overrides={"backend": "transformers_trl", "unknown_knob": 1})
        self.assertEqual(unk.preflight.state, "BLOCKED")
        self.assertIn("UNKNOWN_PARAMETER", unk.preflight.blockers)

        nan = self.compile_fine(overrides={"backend": "transformers_trl", "learning_rate": float("nan")})
        self.assertEqual(nan.preflight.state, "BLOCKED")
        self.assertTrue(nan.preflight.blockers)

        s0 = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 0})
        s1 = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 1})
        self.assertNotEqual(s0.plan.digest, s1.plan.digest)
        self.assertEqual(s0.plan.parameters["seed"], 0)

    def test_hold_unknown_cpu_environment_fail_closed_and_ref_mismatch(self):
        hold_snap = make_hold_cpu_snapshot()
        b = self.fine_bindings(snap=hold_snap)
        b["overrides"] = None
        comp = compile_plan(PID, b, {"backend": "transformers_trl", "device": "cpu", "seed": 0}, now=1005.0,
                            fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertEqual(comp.preflight.state, "BLOCKED")
        self.assertIn("ENVIRONMENT_CAPABILITY_HOLD", comp.preflight.blockers)

        # Cross-project snapshot blocked.
        b2 = self.fine_bindings(snap=make_gpu_snapshot(pid=OTHER_PID))
        comp2 = self.compile_fine(b2)
        self.assertIn("CROSS_PROJECT_REFERENCE", comp2.preflight.blockers)

        # Snapshot ref mismatch with explicit environment ref blocked.
        b3 = self.fine_bindings()
        other_env = {"project_id": PID, "kind": "environment", "id": "env-other", "revision": 1,
                     "digest": "3" * 64}
        b3["snapshot"] = make_gpu_snapshot().to_dict()
        b3["environment"] = other_env
        comp3 = self.compile_fine(b3)
        self.assertIn("ENVIRONMENT_REF_MISMATCH", comp3.preflight.blockers)

    def test_stale_snapshot_expiry_reprobe_and_reconfirm_flow(self):
        comp = self.compile_fine(now=1005.0)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.save_comp(comp)
        confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                     preflight_digest=comp.preflight.preflight_digest, actor="u", now=1005.0,
                     fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)

        # Environment expires at 1060 (sampled_at=1000, ttl=60); confirmation ttl is 120 so confirmation not expired.
        vp = verify_preflight(comp.preflight, now=1050.0)
        self.assertTrue(vp["fresh"], vp)
        vp_late = verify_preflight(comp.preflight, now=1061.0)
        self.assertFalse(vp_late["fresh"])
        self.assertIn("SNAPSHOT_STALE", vp_late["reasons"])

        # Run submission at expired snapshot time -> SNAPSHOT_STALE from live check.
        sub_late = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                         preflight_digest=comp.preflight.preflight_digest,
                                         confirmed=True, now=1061.0,
                                         fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(sub_late["ok"])
        self.assertIn("SNAPSHOT_STALE", sub_late["reasons"])
        self.assertFalse(verify_confirmation(
            store=self.store, project_id=PID, plan_digest=comp.plan.digest,
            preflight_digest=comp.preflight.preflight_digest, now=1061.0,
            fit_admission_verifier=self.fit_authority, loaders=self.loaders)["valid"])

        # New preview at expired now is BLOCKED SNAPSHOT_STALE.
        expired_now = self.compile_fine(now=1100.0)
        self.assertEqual(expired_now.preflight.state, "BLOCKED")
        self.assertIn("SNAPSHOT_STALE", expired_now.preflight.blockers)

        # Re-probe (fresh snapshot sampled_at=1100) -> new preflight READY, new confirmation required.
        fresh_snap = make_gpu_snapshot(sampled_at=1100.0, ttl=60.0)
        recomp = self.compile_fine(self.fine_bindings(snap=fresh_snap), now=1105.0,
                                   prior_plan=comp.plan, prior_preflight=comp.preflight)
        self.assertEqual(recomp.preflight.state, "READY", recomp.preflight.issues)
        self.assertTrue(recomp.requires_recompute)
        self.assertEqual(recomp.preflight.confirmation_valid, False)
        self.save_comp(recomp)
        new_rec = confirm_plan(PID, store=self.store, plan_digest=recomp.plan.digest,
                               preflight_digest=recomp.preflight.preflight_digest, actor="u", now=1106.0,
                               fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        self.assertTrue(verify_run_submission(PID, store=self.store, plan_digest=recomp.plan.digest,
                                              preflight_digest=recomp.preflight.preflight_digest,
                                              confirmed=True, now=1107.0,
                                              fit_admission_verifier=self.fit_authority, loaders=self.loaders)["ok"])


# ---------------------------------------------------------------------------
# 7. Seed derivation, diff, optional params, canonical digest P2
# ---------------------------------------------------------------------------

class SeedDiffAndP2Tests(Base05CTest):
    def test_seed_change_derives_revision_diff_and_invalidates_old_confirmation(self):
        c0 = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 0})
        self.save_comp(c0)
        confirm_plan(PID, store=self.store, plan_digest=c0.plan.digest,
                     preflight_digest=c0.preflight.preflight_digest, actor="u", now=1006.0,
                     fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)

        c1 = compile_plan(PID, self.fine_bindings(), {"backend": "transformers_trl", "seed": 1},
                          prior_plan=c0.plan, prior_preflight=c0.preflight, now=1008.0,
                          fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertNotEqual(c1.plan.digest, c0.plan.digest)
        self.assertEqual(c1.plan.revision, c0.plan.revision + 1)
        self.assertEqual(c1.plan.parent_digest, c0.plan.digest)
        seed_changes = [ch for ch in c1.changes if ch.get("field") == "parameters.seed"]
        self.assertTrue(seed_changes, c1.changes)
        self.assertEqual(seed_changes[0]["before"], 0)
        self.assertEqual(seed_changes[0]["after"], 1)
        self.assertTrue(c1.requires_recompute)

        # Old confirmation is not valid for new plan/preflight.
        vc = verify_confirmation(store=self.store, project_id=PID, plan_digest=c1.plan.digest,
                                 preflight_digest=c1.preflight.preflight_digest, now=1009.0,
                                 fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vc["valid"])

        # Idempotent recompile with prior_plan yields same revision & digests.
        again = compile_plan(PID, self.fine_bindings(), {"backend": "transformers_trl", "seed": 0},
                             prior_plan=c0.plan, now=1010.0,
                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertEqual(again.plan.revision, c0.plan.revision)
        self.assertEqual(again.plan.digest, c0.plan.digest)
        self.assertEqual(again.preflight.preflight_digest, c0.preflight.preflight_digest)

    def test_input_context_live_recompute_reproduces_identical_digests(self):
        comp = self.compile_fine(overrides={"backend": "transformers_trl", "rank": 18, "seed": 0})
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        ctx = comp.preflight.input_context
        rec = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"],
                           now=1030.0, plan_id=ctx["plan_id"], revision=ctx["revision"],
                           parent_ref=ctx["parent"], parent_digest=ctx["parent_digest"],
                           fit_admission_verifier=self.fit_authority)
        self.assertEqual(rec.plan.digest, comp.plan.digest)
        self.assertEqual(rec.preflight.preflight_digest, comp.preflight.preflight_digest)
        self.assertEqual(rec.plan.to_storage_dict(), comp.plan.to_storage_dict())
        self.assertEqual(rec.preflight.to_storage_dict(), comp.preflight.to_storage_dict())
        self.assertEqual(PlanRevision.from_dict(comp.plan.to_storage_dict()).digest, comp.plan.digest)
        self.assertEqual(Preflight.from_dict(comp.preflight.to_storage_dict()).preflight_digest,
                         comp.preflight.preflight_digest)

    def test_optional_params_without_default_and_preset_without_default(self):
        t = lora_template()
        t_dict = t.to_dict()
        t_dict.pop("digest")
        t_dict.pop("ref")
        t_dict["parameters"] = dict(t_dict["parameters"])
        t_dict["parameters"]["optional_note"] = {"type": "string", "required": False}
        t_dict["parameters"]["preset_only_param"] = {"type": "integer", "required": False, "minimum": 0, "maximum": 10}
        t2 = TemplateRevision.from_dict(t_dict)
        b = self.fine_bindings()
        b["template"] = t2
        b["preset"] = {"preset_parameters": {"preset_only_param": 5}}
        comp = self.compile_fine(b, {"backend": "transformers_trl", "seed": 0})
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertNotIn("optional_note", comp.plan.parameters)
        self.assertEqual(comp.plan.parameters["preset_only_param"], 5)

    def test_data_tasks_exempt_model_but_reject_unknown_overrides(self):
        comp = compile_plan(PID, {"template": data_template()}, {}, task_type="data", now=1005.0)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertTrue(comp.preflight.model_exempt)
        self.assertIsNone(comp.plan.effective_config)

        unk = compile_plan(PID, {"template": data_template()}, {"mystery_knob": 5}, task_type="data", now=1005.0)
        self.assertEqual(unk.preflight.state, "BLOCKED")
        self.assertIn("UNKNOWN_PARAMETER", unk.preflight.blockers)

        bad_ns = compile_plan(PID, {"template": data_template()}, {"namespace": "evil-ns"}, task_type="data", now=1005.0)
        self.assertIn("INVALID_NAMESPACE", bad_ns.preflight.blockers)

        good_ns = compile_plan(PID, {"template": data_template()}, {"namespace": "engineering_fixture", "max_new_tokens": 99},
                               task_type="data", now=1005.0)
        self.assertEqual(good_ns.preflight.state, "READY", good_ns.preflight.issues)
        self.assertEqual(good_ns.plan.parameters["max_new_tokens"], 99)
        self.assertEqual(good_ns.plan.bindings["namespace"], "engineering_fixture")

    def test_data_task_with_required_model_slot_exempt(self):
        comp = compile_plan(PID, {"template": data_template(with_required_model_slot=True)}, {},
                            task_type="data", now=1005.0)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertTrue(comp.plan.graph["slots"]["model_slot"]["exempt"])
        self.assertFalse(comp.plan.graph["slots"]["model_slot"]["bound"])

    def test_digest_stability_ignores_view_map_keys_sampled_at_and_set_order(self):
        v = make_view()
        b1 = self.fine_bindings()
        b1["views"] = {"fit": v}
        b2 = self.fine_bindings()
        b2["views"] = {"completely-different-display-key": v}
        c1 = self.compile_fine(b1)
        c2 = self.compile_fine(b2)
        self.assertEqual(c1.plan.digest, c2.plan.digest)
        self.assertEqual(c1.preflight.preflight_digest, c2.preflight.preflight_digest)

        # Different sampled_at (both fresh at now=1015) changes preflight freshness digest but not plan digest.
        snap2 = make_gpu_snapshot(sampled_at=1010.0, ttl=60.0)
        b3 = self.fine_bindings(snap=snap2)
        b3["views"] = {"fit": v}
        c3 = self.compile_fine(b3, now=1015.0)
        self.assertEqual(c1.plan.digest, c3.plan.digest, "sampled_at must not enter plan_digest")
        self.assertNotEqual(c1.preflight.preflight_digest, c3.preflight.preflight_digest)

        # Set ordering of input views keys cannot affect digests for multi-direction views.
        v1 = make_view(direction="zh-my")
        v2 = make_view(direction="my-zh")
        ba = self.fine_bindings()
        ba["views"] = {"z-key": v1, "a-key": v2}
        bb = self.fine_bindings()
        bb["views"] = {"a-key": v2, "z-key": v1}
        ca = self.compile_fine(ba)
        cb = self.compile_fine(bb)
        self.assertEqual(ca.plan.digest, cb.plan.digest)
        self.assertEqual(ca.preflight.preflight_digest, cb.preflight.preflight_digest)

    def test_acceptance_requires_verified_spec_or_protocol_loader_and_view_pins(self):
        # Bare protocol_digest without specification/loader -> unverified.
        b = self.fine_bindings()
        b["acceptance"] = {"protocol_digest": "a" * 64, "role": "DEV_SELECTION"}
        c = self.compile_fine(b)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertIn("ACCEPTANCE_PROTOCOL_UNVERIFIED", c.preflight.blockers)

        # With protocol_loader returning real protocol -> verified.
        real_pd = make_protocol()
        b_loader = dict(b)
        b_loader["acceptance"] = {"protocol_digest": real_pd.protocol_digest, "role": real_pd.role}
        pl = lambda pid, dg: real_pd.to_dict() if dg == real_pd.protocol_digest else (_ for _ in ()).throw(KeyError("nf"))
        c2 = compile_plan(PID, b_loader, {"backend": "transformers_trl"}, now=1005.0,
                          loaders={**self.loaders, "protocol": pl}, fit_admission_verifier=self.fit_authority)
        self.assertEqual(c2.preflight.state, "READY", c2.preflight.issues)

        # Template pin vs mismatched acceptance rejected.
        t = lora_template(protocol="b" * 64)
        b3 = self.fine_bindings()
        b3["template"] = t
        b3["acceptance"] = make_protocol()
        c3 = self.compile_fine(b3)
        self.assertEqual(c3.preflight.state, "BLOCKED")
        self.assertTrue({"ACCEPTANCE_PROTOCOL_MISMATCH", "PROTOCOL_MISMATCH"} & set(c3.preflight.blockers))

        # Protocol view pins mismatch for evaluation.
        dev1 = make_view(role="DEV_SELECTION", tag="pin1")
        dev2 = make_view(role="DEV_SELECTION", tag="pin2")
        pd_pin = make_protocol(directions=("zh-my",), view_refs=[dev1])
        ev_b = {"template": eval_template(), "model": self.detail(self.import_model(make_base_dir(self.root, "ev-b"))),
                "views": {"dev": dev2}, "acceptance": pd_pin}
        ec = compile_plan(PID, ev_b, {}, task_type="evaluation", now=1005.0)
        self.assertEqual(ec.preflight.state, "BLOCKED")
        self.assertIn("ACCEPTANCE_VIEW_MISMATCH", ec.preflight.blockers)

    def test_plan_parent_lineage_and_state_hashing(self):
        p = PlanRevision(PID, "plan-a", 2, "data", "READY", parent={"project_id": PID, "kind": "plan", "id": "plan-a", "revision": 1, "digest": "a" * 64})
        self.assertEqual(p.parent_digest, "a" * 64)
        # Parent with different plan_id rejected.
        with self.assertRaises(ContractError):
            PlanRevision(PID, "plan-a", 2, "data", "READY",
                         parent={"project_id": PID, "kind": "plan", "id": "other", "revision": 1, "digest": "a" * 64})
        # Parent revision >= child rejected.
        with self.assertRaises(ContractError):
            PlanRevision(PID, "plan-a", 1, "data", "READY",
                         parent={"project_id": PID, "kind": "plan", "id": "plan-a", "revision": 2, "digest": "a" * 64})
        # state display mirror excluded from plan_digest (FIT outcome flip never forks plan revision).
        pf_state = PlanRevision(PID, "plan-f", 1, "data", "FIXED")
        pr_state = PlanRevision(PID, "plan-f", 1, "data", "READY")
        self.assertEqual(pf_state.digest, pr_state.digest)
        self.assertEqual(pf_state.to_storage_dict(), pr_state.to_storage_dict())

    def test_r41_template_instantiation_slots_and_j(self):
        r41 = json.loads((Path(__file__).resolve().parents[2] /
                          "docs/implementation/0.1.0/R6/r41.json").read_text(encoding="utf-8"))
        t = template_from_r41(r41, project_id=PID)
        detail = self.detail(self.import_model(make_base_dir(self.root, "r41-b")))
        v1, v2 = make_view(direction="zh-my"), make_view(direction="my-zh")
        dev = make_view(role="DEV_SELECTION", direction="zh-my")
        manifest_dg = detail["card"]["identity"]["manifest_digest"]
        j_model = {**detail, "step": 3200, "checkpoint_id": "J@3200"}
        b = {
            "objective": self.obj_rev, "template": t, "model": j_model,
            "start_ref": {"label": "J", "step": 3200, "content_digest": manifest_dg},
            "views": {"zh-my": v1, "my-zh": v2, "dev": dev}, "environment": make_gpu_snapshot(),
            "acceptance": make_protocol(), "task_type": "fine_tuning",
        }
        comp = self.compile_fine(b, {"seed": 0, "backend": "transformers_trl"})
        slot_unbound = [i for i in comp.preflight.issues if i["code"] == "SLOT_UNBOUND"]
        self.assertEqual(slot_unbound, [], comp.preflight.issues)
        self.assertNotIn("WRONG_START_J", comp.preflight.blockers)
        self.assertEqual(len(comp.plan.graph["nodes"]), 12)

    def test_store_tampered_row_detected_fail_closed(self):
        comp = self.compile_fine()
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.save_comp(comp)
        # Corrupt store body_json via raw sqlite (bypassing append-only update trigger by testing decode check on a fresh insert? Triggers block UPDATE).
        # Instead pass a tampered explicit loader wrapping store to simulate untrusted transport/body.
        def bad_plan_loader(pid, pdg):
            body = self.store.get_plan(pid, pdg)
            body = dict(body)
            body["overrides"] = {**body["overrides"], "seed": 123}
            # keep stale digest fields -> from_dict must reject.
            return body
        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1006.0,
                                   plan_loader=bad_plan_loader,
                                   fit_admission_verifier=self.fit_authority)
        self.assertFalse(vs["ok"])


# ---------------------------------------------------------------------------
# 8. From-scratch structure/tokenizer and CUDA non-residency & service integration
# ---------------------------------------------------------------------------

class FromScratchAndIsolationTests(Base05CTest):
    def _scratch_base(self):
        v = make_view()
        return {
            "template": scratch_template(), "views": {"fit": v}, "environment": make_gpu_snapshot(),
            "acceptance": make_protocol(), "objective": self.obj_rev,
        }

    def test_from_scratch_requires_real_dims_and_hex64_tokenizer(self):
        common = self._scratch_base()
        good_s = {"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 512}
        good_t = {"tokenizer_digest": "c" * 64}
        ok = compile_plan(PID, {**common, "structure": good_s, "tokenizer": good_t}, {}, task_type="from_scratch",
                          now=1005.0, fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertEqual(ok.preflight.state, "READY", ok.preflight.issues)

        for bad_struct in (None, {"structure_known": True}, {"model_type": "llama"},
                          {"structure_known": True, "hidden_size": 0, "num_hidden_layers": 2}):
            b = dict(common, tokenizer=good_t)
            if bad_struct is not None:
                b["structure"] = bad_struct
            c = compile_plan(PID, b, {}, task_type="from_scratch", now=1005.0,
                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            self.assertEqual(c.preflight.state, "BLOCKED", bad_struct)
            self.assertIn("FROM_SCRATCH_STRUCTURE_REQUIRED", c.preflight.blockers)

        for bad_tok in (None, {"tokenizer_digest": "not-sha256"}, {"digest": "xyz"},
                        {"files": [{"path": "tokenizer.json", "sha256": "bad"}]}):
            b = dict(common, structure=good_s)
            if bad_tok is not None:
                b["tokenizer"] = bad_tok
            c = compile_plan(PID, b, {}, task_type="from_scratch", now=1005.0,
                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            self.assertEqual(c.preflight.state, "BLOCKED", bad_tok)
            self.assertIn("FROM_SCRATCH_TOKENIZER_REQUIRED", c.preflight.blockers)

    def test_no_cuda_or_torch_in_clean_subprocess(self):
        root = Path(__file__).resolve().parents[2]
        script = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from xmodel_ext.workflow.plan_compiler import compile_plan
from xmodel_ext.contracts.template_graph import TemplateRevision
pid = "p-nocuda"
t = TemplateRevision(project_id=pid, template_id="d", revision=1,
    slots=[{"name": "s", "port": {"type": "DatasetRevision"}, "required": False}],
    nodes=[{"id": "n", "kind": "capability", "capability": "data.custom.x",
            "input_ports": {"x": {"type": "DatasetRevision", "required": False}},
            "output_ports": {"y": {"type": "DatasetRevision"}}, "inputs": {}}],
    metadata={"task_type": "data"})
c = compile_plan(pid, {"template": t}, {}, now=1000.0)
assert c.preflight.state == "READY", c.preflight.blockers
assert "torch" not in sys.modules
assert c.preflight.to_dict()["cuda_context_resident"] is False
assert c.preflight.to_dict()["gpu_allocated"] is False
print(json.dumps({"ok": True}))
'''
        proc = subprocess.run([sys.executable, "-I", "-c", script, str(root / "src")],
                              cwd=str(root), capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout.strip())["ok"])

    def test_compiler_for_service_with_application_service(self):
        svc = ApplicationService(self.root / "app", approved_roots=[self.root])
        self.addCleanup(svc.close)
        proj = svc.create_project("r6-05c-service", "translation")
        pid = proj["id"]
        base_dir = make_base_dir(self.root, "svc-base")
        pv = svc.import_preview(pid, "model", {"kind": "local", "locator": str(base_dir)})
        rev = svc.import_commit(pid, "model", pv["preview_digest"], id="SvcBase")
        detail = svc.model_revision(pid, rev["id"], rev["revision"])

        svc.save_objective(pid, {
            "languages": ["zh", "my"], "domain": "translation", "deployment": "offline-mobile",
            "quality_priorities": ["domain_quality"], "comparator": None,
        }, objective_id="obj-main")
        obj_row = svc.objective(pid, "obj-main")
        obj_ref = {k: obj_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}

        t = lora_template(project_id=pid)
        svc.template_save(pid, t.to_dict())
        t_ref = t.ref

        env_row = svc.environment_register(pid, {"project_id": pid, "id": "env-local", "name": "local-gpu",
                                                 "transport": "local", "python_executable": sys.executable})
        env_ref = {k: env_row[k] for k in ("project_id", "kind", "id", "revision", "digest")}
        snap_d = make_gpu_snapshot(pid=pid).to_dict()
        # Persist snapshot via environment manager storage? Use environment_snapshot_loader explicit override
        # OR pass snapshot explicitly while also testing loader for model/template/objective refs.

        v = make_view(pid=pid)
        admitted = make_fit_admission(v)

        class FakeDsRegistry:
            def __init__(self):
                self.seen = []

            def verify_multilingual_training_admission(self, project_id, view_ref, credential=None):
                self.seen.append((project_id, view_ref))
                return admitted

        fake_ds = FakeDsRegistry()
        svc._dataset_registry = lambda p: fake_ds

        b = {
            "objective": obj_ref, "template": t_ref, "model": model_ref_of(rev),
            "views": {"fit": v.to_dict()}, "environment": snap_d,  # snapshot binding includes its own ref (env-gpu)
            "acceptance": make_protocol(pid=pid), "budget": asdict(make_budget()),
        }
        # Environment snapshot ref matches its own env ref -> consistent.
        comp_c = compiler_for_service(svc, store=InMemoryTrustedPlanStore())
        comp = comp_c.preview(b, {"seed": 0, "backend": "transformers_trl"}, project_id=pid, now=1005.0)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertTrue(fake_ds.seen, "compiler_for_service must call service.multilingual_admission")
        self.assertEqual(comp.plan.bindings["objective"]["id"], obj_ref["id"])
        self.assertEqual(comp.plan.bindings["template"]["id"], t.template_id)
        self.assertEqual(comp.plan.bindings["model"]["id"], rev["id"])
        rec = comp_c.confirm(comp.plan.digest, comp.preflight.preflight_digest, now=1006.0, confirmed=True, actor="tester")
        self.assertTrue(rec["confirmed"])
        vs = comp_c.verify_run_submission(pid, plan_digest=comp.plan.digest,
                                          preflight_digest=comp.preflight.preflight_digest,
                                          confirmed=True, now=1007.0)
        self.assertTrue(vs["ok"], vs)


class ExtraReviewClosureTests(Base05CTest):
    def test_extra_review_p2_notes_diff_and_storage_canonical_invariants(self):
        c1 = self.compile_fine()
        p_dict = c1.plan.to_dict()
        fields = {k: v for k, v in p_dict.items() if k in PlanRevision.__dataclass_fields__}
        p_notes = PlanRevision(**{**fields, "notes": ("free text note A", "note B"), "diff": {"x": 1}})
        self.assertEqual(p_notes.digest, c1.plan.digest)
        # State in digest even for same notes/diff.
        p_ready = PlanRevision(**{**fields, "state": "READY"})
        self.assertEqual(p_ready.digest, c1.plan.digest)
        # Storage roundtrip exact.
        self.assertEqual(PlanRevision.from_dict(c1.plan.to_storage_dict()).to_storage_dict(), c1.plan.to_storage_dict())
        self.assertEqual(Preflight.from_dict(c1.preflight.to_storage_dict()).to_storage_dict(),
                         c1.preflight.to_storage_dict())

    def test_verify_confirmation_rechecks_live_fit_and_environment(self):
        comp = self.compile_fine()
        self.save_comp(comp)
        rec = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                           preflight_digest=comp.preflight.preflight_digest, actor="u", now=1005.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders, confirmed=True)
        # Revoke live FIT -> verify_confirmation false.
        self.fit_authority.reject(make_view(), "FIT_REVOKED")
        vc = verify_confirmation(store=self.store, project_id=PID, plan_digest=comp.plan.digest,
                                 preflight_digest=comp.preflight.preflight_digest, confirmation=rec, now=1007.0,
                                 fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vc["valid"])
        # Missing fit_admission_verifier on training verify_confirmation also fails closed.
        vc_nover = verify_confirmation(store=self.store, project_id=PID, plan_digest=comp.plan.digest,
                                       preflight_digest=comp.preflight.preflight_digest, confirmation=rec, now=1007.0,
                                       fit_admission_verifier=None, loaders=self.loaders)
        self.assertFalse(vc_nover["valid"])

    def test_plan_compiler_forwards_full_loader_and_verifier_context(self):
        calls = {"model": 0, "template": 0, "verifier": 0}
        base_loader = self.loaders["model"]

        def counting_model(ref, now=None):
            calls["model"] += 1
            return base_loader(ref)

        t_obj = lora_template()
        svc_t_body = t_obj.to_dict()

        def counting_template(ref, now=None):
            calls["template"] += 1
            return svc_t_body

        def counting_verifier(pid, view_ref, credential=None):
            calls["verifier"] += 1
            return self.fit_authority(pid, view_ref, credential=credential)

        pc = PlanCompiler(PID, store=InMemoryTrustedPlanStore(clock=lambda: 1005.0),
                          model_detail_loader=counting_model, template_loader=counting_template,
                          objective_loader=self._objective_loader,
                          fit_admission_verifier=counting_verifier, clock=lambda: 1005.0)
        comp = pc.preview(self.fine_bindings(), {"backend": "transformers_trl", "seed": 0}, project_id=PID)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        m0, t0, v0 = calls["model"], calls["template"], calls["verifier"]
        self.assertGreater(m0, 0)
        self.assertGreater(t0, 0)
        self.assertGreater(v0, 0)
        pc.confirm(comp.plan.digest, comp.preflight.preflight_digest, now=1006.0, confirmed=True, actor="tester")
        self.assertGreater(calls["model"], m0)
        self.assertGreater(calls["template"], t0)
        self.assertGreater(calls["verifier"], v0)
        vs = pc.verify_run_submission(PID, plan_digest=comp.plan.digest,
                                      preflight_digest=comp.preflight.preflight_digest,
                                      confirmed=True, now=1007.0)
        self.assertTrue(vs["ok"], vs)
        self.assertGreater(calls["model"], m0 + 1)
        self.assertGreater(calls["verifier"], v0 + 1)



class Round2ReviewClosureTests(Base05CTest):
    def _compile_and_save_store(self, comp):
        self.save_comp(comp)
        return comp

    def test_p0_general_training_graph_never_bypasses_fit_or_requirements(self):
        t_fit = TemplateRevision(
            project_id=PID, template_id="t-gen-fit", revision=1,
            slots=[{"name": "data_in", "port": {"type": "ViewRef"}, "required": False}],
            nodes=[{"id": "tr", "kind": "capability", "capability": "training.custom_nofit",
                    "input_ports": {"data": {"type": "ViewRef", "role": "FIT"}},
                    "output_ports": {"model": {"type": "ModelRevision"}},
                    "inputs": {}}],
            parameters={"seed": {"type": "integer", "default": 0}},
        )
        # task_type=general, no views, no verifier.
        b = {"template": t_fit}
        c = compile_plan(PID, b, {}, task_type="general", now=1005.0)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertIn("TASK_TYPE_CAPABILITY_MISMATCH", c.preflight.blockers)
        self.assertNotEqual(c.preflight.state, "READY")

        # Even explicit task_type general with model bound and non-training-labelled general requirements.
        b2 = dict(b, model=self.fine_bindings()["model"])
        c2 = compile_plan(PID, b2, {"backend": "transformers_trl"}, task_type="general", now=1005.0)
        self.assertEqual(c2.preflight.state, "BLOCKED")
        self.assertIn("TASK_TYPE_CAPABILITY_MISMATCH", c2.preflight.blockers)
        self.assertFalse(c2.preflight.binding_report["objective"]["ok"] or c2.preflight.binding_report["acceptance"]["ok"] and False or c2.preflight.plannable)

        # Training DAG with no views + verifier present still blocked by FIT_VIEW_REQUIRED on training type.
        c3 = compile_plan(PID, {"template": t_fit, "model": self.fine_bindings()["model"]},
                          {"backend": "transformers_trl"}, task_type="fine_tuning", now=1005.0,
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(c3.preflight.state, "BLOCKED")
        self.assertTrue({"VIEW_REQUIRED", "FIT_VIEW_REQUIRED"} & set(c3.preflight.blockers))

        # Training node with NO data ports still requires verifier/FIT unless data consumption disproven on training type:
        # unverifier error must never depend on non-empty fit_views_to_verify loop.
        t_noin = TemplateRevision(
            project_id=PID, template_id="t-noin", revision=1, slots=[],
            nodes=[{"id": "tr", "kind": "capability", "capability": "training.custom_nofit",
                    "output_ports": {"model": {"type": "ModelRevision"}}, "inputs": {}}],
        )
        # task_type general on training graph always blocked regardless.
        cg = compile_plan(PID, {"template": t_noin}, {}, task_type="general", now=1005.0)
        self.assertEqual(cg.preflight.state, "BLOCKED")
        # Save blocked to real store: confirm and submit must fail.
        self.save_comp(cg)
        with self.assertRaises(ContractError):
            confirm_plan(PID, store=self.store, plan_digest=cg.plan.digest,
                         preflight_digest=cg.preflight.preflight_digest, confirmed=True, actor="u", now=1005.0)
        vs = verify_run_submission(PID, store=self.store, plan_digest=cg.plan.digest,
                                   preflight_digest=cg.preflight.preflight_digest, confirmed=True, now=1005.0)
        self.assertFalse(vs["ok"])

    def test_p1_loader_model_evidence_not_overridable_by_fake_j_fields(self):
        detail = self.detail(self.import_model(make_base_dir(self.root, "j-auth")))
        manifest_dg = detail["card"]["identity"]["manifest_digest"]
        # Caller claims model has checkpoint_id J@9999 / step 9999 while loader returns registry detail.
        m_forged = {**detail, "checkpoint_id": "J@9999", "step": 9999}
        b = self.fine_bindings(m_forged)
        b["start_ref"] = {"label": "J", "step": 3200}  # step-only pin without authoritative model step
        c = self.compile_fine(b)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertTrue({"START_REF_UNVERIFIED", "START_REF_REQUIRED"} & set(c.preflight.blockers))

        # Wrong J content_digest still WRONG_START_J even with fake checkpoint_id claim.
        b2 = self.fine_bindings(m_forged)
        b2["start_ref"] = {"label": "J", "step": 9999, "content_digest": "f" * 64}
        c2 = self.compile_fine(b2)
        self.assertIn("WRONG_START_J", c2.preflight.blockers)
        # Correct content pin works without relying on caller fake step.
        b3 = self.fine_bindings(m_forged)
        b3["start_ref"] = {"label": "J", "step": 3200, "content_digest": manifest_dg}
        c3 = self.compile_fine(b3)
        self.assertNotIn("WRONG_START_J", c3.preflight.blockers)

    def test_p1_service_method_and_preset_full_dicts_roundtrip_with_loaders(self):
        svc = ApplicationService(self.root / "msvc-clean", approved_roots=[self.root])
        self.addCleanup(svc.close)
        proj = svc.create_project("m-p-dict", "translation")
        pid = proj["id"]

        mr = new_method_revision(pid, "lora_sft", 1, parameters={"rank": 8})
        pr = new_preset(pid, "p-lora", "lora_sft", parameters={"max_steps": 20})
        svc.method_save(pid, mr.to_dict())
        svc.preset_save(pid, pr.to_dict())
        m_row = svc.method_get(pid, mr.method_id, mr.revision)
        p_row = svc.preset_get(pid, pr.preset_id, pr.revision)
        self.assertEqual(m_row.get("kind"), "method")
        self.assertIn("dimensions", m_row)
        self.assertEqual(p_row.get("kind"), "preset")
        self.assertIn("parameters", p_row)

        # Direct full-dict parsing via service getters as loaders: both full dict and bare ref work.
        m_loaders = {
            "method": lambda ref, **kw: svc.method_get(ref["project_id"], ref["id"], ref.get("revision")),
            "preset": lambda ref, **kw: svc.preset_get(ref["project_id"], ref["id"], ref.get("revision")),
        }
        from xmodel_ext.workflow.plan_compiler import _normalize_method, _normalize_preset, _Bag
        bag = _Bag()
        m_obj, m_ref = _normalize_method(m_row, pid, bag, m_loaders, {})
        p_obj, p_ref, p_params = _normalize_preset(p_row, pid, bag, m_loaders, {})
        self.assertIsNotNone(m_obj, bag.issues)
        self.assertIsNotNone(p_obj, bag.issues)
        self.assertEqual(m_ref["digest"], mr.digest)
        self.assertEqual(p_ref["digest"], pr.digest)
        self.assertEqual(p_params["max_steps"], 20)
        self.assertEqual(bag.issues, [])

        # Bare refs with service loaders also resolve and verify five-tuples.
        bag2 = _Bag()
        m_obj2, m_ref2 = _normalize_method(dict(mr.ref), pid, bag2, m_loaders, {})
        p_obj2, p_ref2, _ = _normalize_preset(dict(pr.ref), pid, bag2, m_loaders, {})
        self.assertIsNotNone(m_obj2, bag2.issues)
        self.assertIsNotNone(p_obj2, bag2.issues)
        self.assertEqual(m_ref2["digest"], mr.digest)
        self.assertEqual(p_ref2["digest"], pr.digest)

        # Full end-to-end compile_plan under pid with bare method/preset refs + service loaders.
        model_rev = self.import_model(make_base_dir(self.root, "svc-m-model"), pid=pid, entity_id="SvcMModel")
        model_ref = model_ref_of(model_rev)
        obj_p = make_objective_rev(pid, obj_id="obj-svc-mp")
        v_p = make_view(pid=pid)
        ldrs = {
            "model": lambda ref: build_model_detail(dict(ref), registry=self.registry),
            "method": m_loaders["method"], "preset": m_loaders["preset"],
        }
        # Objective full object (self-hash verified) + method/preset bare refs via loaders.
        b = {
            "objective": obj_p, "template": lora_template(project_id=pid), "model": model_ref,
            "views": {"fit": v_p}, "environment": make_gpu_snapshot(pid=pid),
            "acceptance": make_protocol(pid=pid), "budget": make_budget(),
            "method": dict(mr.ref), "preset": dict(pr.ref),
        }
        comp = compile_plan(pid, b, {"device": "cpu"}, now=1005.0,
                            loaders=ldrs, fit_admission_verifier=self.fit_authority)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertEqual(comp.plan.bindings["method"]["digest"], mr.digest)
        self.assertEqual(comp.plan.bindings["preset"]["digest"], pr.digest)


    def test_p1_explicit_viewref_slot_no_attr_error_and_aux_fit_rule_and_ghost_slot_model(self):
        # Explicit ViewRef in slots["fit"] -> works, no AttributeError, verifier called.
        b = self.fine_bindings()
        v = make_view()
        b["slots"] = {"fit": v.to_dict()}
        comp = self.compile_fine(b)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertTrue(any(c[1] == v.digest for c in self.fit_authority.calls))

        # Aux non-standard port name role=None on training node must not accept DEV_SELECTION view.
        t_aux = TemplateRevision(
            project_id=PID, template_id="aux-tr", revision=1,
            slots=[{"name": "aux_slot", "port": {"type": "ViewRef"}, "required": True}],
            nodes=[{"id": "tr", "kind": "capability", "capability": "training.custom_aux",
                    "input_ports": {"aux_data_in": {"type": "ViewRef"}},
                    "output_ports": {"model": {"type": "ModelRevision"}},
                    "inputs": {"aux_data_in": "input.aux_slot"}}],
        )
        dev = make_view(role="DEV_SELECTION")
        ca = compile_plan(PID, {"template": t_aux, "views": {"aux_slot": dev}, "model": self.fine_bindings()["model"],
                                "objective": self.obj_rev, "acceptance": make_protocol(),
                                "environment": make_gpu_snapshot(), "budget": make_budget()},
                          {"backend": "transformers_trl"}, task_type="fine_tuning", now=1005.0,
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(ca.preflight.state, "BLOCKED")
        self.assertFalse(ca.plan.graph["slots"]["aux_slot"]["bound"])
        self.assertTrue({"FIT_ROLE_REQUIRED", "SLOT_UNBOUND", "FIT_VIEW_REQUIRED"} & set(ca.preflight.blockers))

        # Ghost model in explicit student slot only (top-level model omitted) -> cannot READY.
        ghost_ref = {"project_id": PID, "kind": "model", "id": "GhostModel", "revision": 1, "digest": "9" * 64}
        bg = self.fine_bindings()
        bg.pop("model")
        bg["slots"] = {"student": ghost_ref}
        cg = self.compile_fine(bg)
        self.assertEqual(cg.preflight.state, "BLOCKED")
        self.assertFalse(cg.preflight.binding_report["model"]["ok"] and cg.preflight.plannable)
        self.assertTrue({"MODEL_NOT_FOUND", "MODEL_REF_MISMATCH", "MODEL_REQUIRED"} & set(cg.preflight.blockers), cg.preflight.blockers)

        # Clue model in explicit student slot -> MODEL_NOT_WEIGHTS blocker.
        clue = {"project_id": PID, "kind": "model", "id": "ClueM", "revision": 1, "digest": "8" * 64,
                "artifact_kind": "BASE_WEIGHTS", "clue_only": True, "usable": False}
        bg2 = self.fine_bindings()
        bg2["model"] = clue
        bg2["slots"] = {"student": clue}
        ccl = compile_plan(PID, bg2, {"backend": "transformers_trl"}, now=1005.0,
                           loaders={"objective": self._objective_loader}, fit_admission_verifier=self.fit_authority)
        self.assertIn("MODEL_NOT_WEIGHTS", ccl.preflight.blockers)

    def test_p1_input_context_lossless_with_slots_device_confirm_and_submit(self):
        b = self.fine_bindings()
        b["slots"] = {"budget": asdict(make_budget())}
        comp = compile_plan(PID, b, {"device": "cpu", "backend": "transformers_trl", "seed": 0}, now=1005.0,
                            fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.save_comp(comp)
        rec = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                           preflight_digest=comp.preflight.preflight_digest, confirmed=True, actor="u", now=1006.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(rec["confirmed"])
        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1007.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(vs["ok"], vs)

    def test_p1_fit_state_flip_same_plan_revision_and_unique_revision_constraint(self):
        b = self.fine_bindings()
        # 1) FIT rejected -> preflight BLOCKED, plan content same.
        self.fit_authority.reject(make_view(), "FIT_REJECT")
        c_blocked = self.compile_fine(b, now=1005.0)
        self.assertEqual(c_blocked.preflight.state, "BLOCKED")
        self.save_comp(c_blocked)
        pdg1 = c_blocked.plan.digest
        rev1 = c_blocked.plan.revision

        # 2) FIT admitted at later check -> same plan_digest/revision (plan content unchanged), new preflight row.
        self.fit_authority.admit(make_view())
        c_ready = self.compile_fine(b, now=1010.0, prior_plan=c_blocked.plan)
        self.assertEqual(c_ready.preflight.state, "READY", c_ready.preflight.issues)
        self.assertEqual(c_ready.plan.digest, pdg1)
        self.assertEqual(c_ready.plan.revision, rev1)
        self.save_comp(c_ready)  # PlanAuthorityStore must accept idempotent same plan row.
        self.assertEqual(self.store.get_plan(PID, pdg1)["plan_digest"], pdg1)
        # Confirmation on BLOCKED preflight_digest still forbidden; on READY preflight_digest allowed.
        with self.assertRaises(ContractError):
            confirm_plan(PID, store=self.store, plan_digest=pdg1,
                         preflight_digest=c_blocked.preflight.preflight_digest,
                         confirmed=True, actor="u", now=1011.0,
                         fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        rec = confirm_plan(PID, store=self.store, plan_digest=pdg1,
                           preflight_digest=c_ready.preflight.preflight_digest,
                           confirmed=True, actor="u", now=1011.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(rec["confirmed"])

        # Direct conflicting plan_id+revision different plan_digest into PlanAuthorityStore -> StateConflict.
        with self.assertRaises(StateConflict):
            self.store.save_plan(PID, {"project_id": PID, "plan_id": "plan-fixed-1", "id": "plan-fixed-1",
                                       "revision": 1, "plan_digest": "pd-rev-a", "parameters": {"seed": 1}})
            self.store.save_plan(PID, {"project_id": PID, "plan_id": "plan-fixed-1", "id": "plan-fixed-1",
                                       "revision": 1, "plan_digest": "pd-rev-b", "parameters": {"seed": 2}})

    def test_p1_plan_authority_revision_unique_constraint_explicit(self):
        s = self.store
        s.save_plan(PID, {"project_id": PID, "plan_id": "p-uniq", "id": "p-uniq", "revision": 1,
                          "plan_digest": "dg-A", "parameters": {"a": 1}})
        with self.assertRaises(StateConflict):
            s.save_plan(PID, {"project_id": PID, "plan_id": "p-uniq", "id": "p-uniq", "revision": 1,
                              "plan_digest": "dg-B", "parameters": {"a": 2}})
        # Same plan_digest idempotent replay OK.
        s.save_plan(PID, {"project_id": PID, "plan_id": "p-uniq", "id": "p-uniq", "revision": 1,
                          "plan_digest": "dg-A", "parameters": {"a": 1}})

    def test_p1_mixed_plan_preflight_digests_verify_returns_mismatch_no_exception(self):
        c_a = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 0})
        c_b = self.compile_fine(overrides={"backend": "transformers_trl", "seed": 1})
        self.assertEqual(c_a.preflight.state, "READY")
        self.assertEqual(c_b.preflight.state, "READY")
        self.save_comp(c_a)
        self.save_comp(c_b)
        # Mix plan A digest with preflight B digest (different plan_digest inside preflight).
        vs = verify_run_submission(PID, store=self.store, plan_digest=c_a.plan.digest,
                                   preflight_digest=c_b.preflight.preflight_digest,
                                   confirmed=True, now=1007.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs["ok"])
        self.assertFalse(vs["accepted_for_dispatch"])
        self.assertTrue(any("MISMATCH" in r for r in vs["reasons"]), vs)

        vc = verify_confirmation(store=self.store, project_id=PID, plan_digest=c_a.plan.digest,
                                 preflight_digest=c_b.preflight.preflight_digest, now=1007.0,
                                 fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vc["valid"])
        with self.assertRaises(ContractError):
            confirm_plan(PID, store=self.store, plan_digest=c_a.plan.digest,
                         preflight_digest=c_b.preflight.preflight_digest, confirmed=True, actor="u",
                         now=1007.0, fit_admission_verifier=self.fit_authority, loaders=self.loaders)

    def test_p2_literal_node_param_unified_template_five_tuple_and_confirm_defaults_and_j_kind(self):
        # Literal node rank vs override rank unified to plan parameters.
        t = lora_template()
        td = t.to_dict()
        td.pop("digest"); td.pop("ref")
        td["nodes"][0]["parameters"]["rank"] = 12  # literal rank instead of param.rank
        t_lit = TemplateRevision.from_dict(td)
        b = self.fine_bindings()
        b["template"] = t_lit
        c = self.compile_fine(b, {"backend": "transformers_trl", "rank": 24, "seed": 0})
        self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
        node = next(n for n in c.plan.graph["nodes"] if n["id"] == "train")
        self.assertEqual(node["parameters"]["rank"], 24)
        self.assertEqual(node["parameters"]["rank"], c.plan.parameters["rank"])
        self.assertEqual(node["parameters"]["rank"], c.plan.effective_config["parameters"]["rank"])

        # Template loader returns rev 2 for rev 1 ref -> strict five-tuple mismatch.
        t1 = lora_template(revision=1)
        t2 = lora_template(revision=2)
        ref1 = dict(t1.ref)
        b2 = self.fine_bindings()
        b2["template"] = ref1
        ct = compile_plan(PID, b2, {"backend": "transformers_trl"}, now=1005.0,
                          loaders={**self.loaders, "template": lambda ref, **kw: t2},
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(ct.preflight.state, "BLOCKED")
        self.assertIn("TEMPLATE_REF_MISMATCH", ct.preflight.blockers)

        # confirm_plan defaults fail closed: confirmed default False and actor default None.
        okc = self.compile_fine()
        self.save_comp(okc)
        with self.assertRaises(ContractError) as e1:
            confirm_plan(PID, store=self.store, plan_digest=okc.plan.digest,
                         preflight_digest=okc.preflight.preflight_digest, now=1006.0)
        self.assertEqual(e1.exception.code, "CONFIRMATION_REQUIRED")
        with self.assertRaises(ContractError) as e2:
            confirm_plan(PID, store=self.store, plan_digest=okc.plan.digest,
                         preflight_digest=okc.preflight.preflight_digest, confirmed=True, now=1006.0)
        self.assertEqual(e2.exception.code, "ACTOR_REQUIRED")

        # J kind mismatch and missing adapter evidence on expected pin.
        bj = self.fine_bindings()
        bj["expected_start_ref"] = {"label": "J", "step": 3200, "kind": "checkpoint"}
        bj["start_ref"] = StartRef(PID, "J", step=3200, kind="model")
        cj = self.compile_fine(bj)
        self.assertIn("WRONG_START_J", cj.preflight.blockers)

        bja = self.fine_bindings()
        bja["expected_start_ref"] = {"label": "J", "step": 3200, "adapter": "continue_J_weights_reset_optimizer"}
        # No actual start_ref.adapter and no bindings/overrides adapter declaration.
        cja = self.compile_fine(bja)
        self.assertEqual(cja.preflight.state, "BLOCKED")
        self.assertTrue({"START_REF_UNVERIFIED", "WRONG_START_J"} & set(cja.preflight.blockers))


class DataFactoryConfigSlotTests(Base05CTest):
    def _make_tpl_and_cfg(self):
        pid = PID
        proposal = {
            "project_id": pid, "intent": "data",
            "proposal": {
                "template_id": "studioTpl05C", "kind": "translation", "brief": "中缅日常场景翻译",
                "direction": "zh-my", "scenarios": [{"id": "daily", "description": "日常问答", "count": 6}],
                "terminology": [], "pilot": {"enabled": False},
                "batching": {"batch_size": 2, "max_new_tokens": 1024},
                "review": {"check_language": True, "check_pair_quality": True, "near_threshold": 0.95},
                "dedup": {"enabled": True, "exclude_source_inputs": True},
                "repair": {"max_rounds": 3, "mode": "fill_failed"},
            },
        }
        tpl = build_generation_template(proposal)
        tr = tpl.to_template_revision()
        limits = asdict(BatchLimits(rows=2, requests=2, attempts=2, input_tokens=2048, output_tokens=512,
                                    total_reserved_tokens=6000, call_seconds=2, wall_seconds=60))
        settings = {
            "method": "response_distillation", "kind": "translation", "brief": "fixture translation",
            "count": 2, "seed_ids": ["a", "b"], "direction": "zh-my", "include_seed_labels": False,
            "max_new_tokens": 512, "row_budget": 1, "seed": 7, "weights": {"zh-my": 1},
            "near_threshold": 0.85, "check_language": False, "limits": limits,
        }
        cfg = DataFactoryConfig(pid, tpl.namespace, digest("teacher-subject-05c"), canonical(settings).decode())
        return tpl, tr, cfg

    def test_03d_to_template_revision_data_factory_config_bound_and_required(self):
        from dataclasses import asdict as dc_asdict
        tpl, tr, cfg = self._make_tpl_and_cfg()
        # Current 03D template exposes DataFactoryConfig on node input_ports and slots=[].
        # Without config binding: real 03D contract allows preview (03D test asserts READY).
        bare = compile_plan(PID, {"template": tr}, {}, task_type="data", now=1005.0)
        self.assertEqual(bare.preflight.state, "READY", bare.preflight.issues)
        self.assertTrue(bare.preflight.model_exempt)

        # Binding via top-level factory_config binds node DataFactoryConfig input ports and pins digest.
        c1 = compile_plan(PID, {"template": tr, "factory_config": cfg}, {}, task_type="data", now=1005.0)
        self.assertEqual(c1.preflight.state, "READY", c1.preflight.issues)
        self.assertTrue(c1.preflight.model_exempt)
        self.assertIsNone(c1.plan.effective_config)
        node0 = c1.plan.graph["nodes"][0]
        self.assertEqual(node0["bound_inputs"]["config"]["teacher_subject"], cfg.teacher_subject)
        self.assertEqual(c1.plan.bindings["factory_config"]["teacher_subject"], cfg.teacher_subject)
        self.assertEqual(c1.plan.bindings["factory_config"]["settings_json"], cfg.settings_json)
        self.assertEqual(c1.plan.bindings["factory_config"]["config_digest"], record_identity(cfg))

        # Binding via slots.config with 4-field dict produces the same slot/node value & plan digest.
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        c2 = compile_plan(PID, {"template": tr, "slots": {"config": sample}}, {}, task_type="data", now=1005.0)
        self.assertEqual(c2.preflight.state, "READY", c2.preflight.issues)
        self.assertEqual(c2.plan.bindings["factory_config"], c1.plan.bindings["factory_config"])
        self.assertEqual(c2.plan.digest, c1.plan.digest)

        # settings change changes plan digest.
        st2 = json.loads(cfg.settings_json)
        st2["row_budget"] = 5
        cfg2 = DataFactoryConfig(cfg.project, cfg.namespace, cfg.teacher_subject, canonical(st2).decode())
        c3 = compile_plan(PID, {"template": tr, "factory_config": cfg2}, {}, task_type="data", now=1005.0)
        self.assertNotEqual(c3.plan.digest, c1.plan.digest)

        # input_context recompute roundtrip identical digests (for both binding shapes).
        for orig in (c1, c2):
            ctx = orig.preflight.input_context
            rc = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"], now=1010.0,
                              plan_id=ctx["plan_id"], revision=ctx["revision"],
                              parent_ref=ctx["parent"], parent_digest=ctx["parent_digest"])
            self.assertEqual(rc.plan.digest, orig.plan.digest)
            self.assertEqual(rc.preflight.preflight_digest, orig.preflight.preflight_digest)

        # Required DataFactoryConfig slot template: omitting config is NEVER exempt on data task.
        tr_req = TemplateRevision(
            project_id=PID, template_id="df-required-cfg", revision=1,
            slots=[{"name": "config", "port": {"type": "DataFactoryConfig"}, "required": True}],
            nodes=[{"id": "g", "kind": "capability", "capability": "data.factory_generate_root",
                    "inputs": {"config": "input.config"}}],
            metadata={"task_type": "data"},
        )
        miss = compile_plan(PID, {"template": tr_req}, {}, task_type="data", now=1005.0)
        self.assertEqual(miss.preflight.state, "BLOCKED")
        self.assertIn("SLOT_UNBOUND", miss.preflight.blockers)
        self.assertFalse(miss.plan.graph["slots"]["config"]["exempt"])
        ok_req = compile_plan(PID, {"template": tr_req, "slots": {"config": cfg}}, {}, task_type="data", now=1005.0)
        self.assertEqual(ok_req.preflight.state, "READY", ok_req.preflight.issues)
        self.assertTrue(ok_req.plan.graph["slots"]["config"]["bound"])

        # Cross-project DataFactoryConfig rejected.
        cfg_other = DataFactoryConfig(OTHER_PID, cfg.namespace, cfg.teacher_subject, cfg.settings_json)
        cross = compile_plan(PID, {"template": tr, "factory_config": cfg_other}, {}, task_type="data", now=1005.0)
        self.assertEqual(cross.preflight.state, "BLOCKED")
        self.assertIn("CROSS_PROJECT_REFERENCE", cross.preflight.blockers)

        # Explicit namespace mismatch rejected.
        bad_ns = DataFactoryConfig(cfg.project, "engineering_fixture", cfg.teacher_subject, cfg.settings_json)
        ns_bad = compile_plan(PID, {"template": tr, "factory_config": bad_ns, "namespace": "application"},
                              {}, task_type="data", now=1005.0)
        self.assertIn("NAMESPACE_MISMATCH", ns_bad.preflight.blockers)

        # Non-canonical settings_json / bad teacher_subject rejected by DataFactoryConfig contract.
        bad_dict = dict(sample)
        bad_dict["settings_json"] = json.dumps(json.loads(cfg.settings_json), indent=2)
        bad_c = compile_plan(PID, {"template": tr, "factory_config": bad_dict}, {}, task_type="data", now=1005.0)
        self.assertEqual(bad_c.preflight.state, "BLOCKED")
        self.assertIn("DATA_FACTORY_CONFIG_INVALID", bad_c.preflight.blockers)

        bad_t = dict(sample)
        bad_t["teacher_subject"] = "not-hex64"
        bad_t_c = compile_plan(PID, {"template": tr, "factory_config": bad_t}, {}, task_type="data", now=1005.0)
        self.assertEqual(bad_t_c.preflight.state, "BLOCKED")
        self.assertIn("DATA_FACTORY_CONFIG_INVALID", bad_t_c.preflight.blockers)


# ---------------------------------------------------------------------------
# Round 3 review closure tests (P1-1..P1-3, P2-1..P2-4)
# ---------------------------------------------------------------------------

class Round3ReviewClosureTests(Base05CTest):
    def _mk_slot_template(self, extra_slots, extra_inputs, extra_ports, *, tid="r3-slot-tpl", fit_port=None):
        slots = [
            {"name": "student", "port": {"type": "ModelRef", "role": "student"}, "required": True},
            {"name": "fit", "port": fit_port or {"type": "ViewRef", "role": "FIT"}, "required": True},
            {"name": "budget", "port": {"type": "MatchedBudgetPlan"}, "required": True},
        ] + [dict(s) for s in extra_slots]
        input_ports = {
            "student": {"type": "ModelRef", "role": "student"},
            "data": {"type": "ViewRef", "role": "FIT"},
            "budget": {"type": "MatchedBudgetPlan"},
        }
        input_ports.update(extra_ports)
        inputs = {"student": "input.student", "data": "input.fit", "budget": "input.budget"}
        inputs.update(extra_inputs)
        return TemplateRevision(
            project_id=PID, template_id=tid, revision=1, slots=slots,
            nodes=[{
                "id": "train", "kind": "capability", "capability": "training.custom_aux",
                "input_ports": input_ports, "output_ports": {"model": {"type": "ModelRevision"}},
                "inputs": inputs,
            }],
            parameters={"rank": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
                        "seed": {"type": "integer", "default": 42, "minimum": 0}},
            metadata={},
        )

    def _compile_aux(self, b, ov=None, task_type="fine_tuning"):
        return compile_plan(PID, b, ov if ov is not None else {"backend": "transformers_trl", "seed": 0},
                            task_type=task_type, now=1005.0, loaders=self.loaders,
                            fit_admission_verifier=self.fit_authority)

    def _assert_cannot_confirm_or_submit_anywhere(self, comp):
        self.assertEqual(comp.preflight.state, "BLOCKED", comp.preflight.issues)
        self.assertFalse(comp.preflight.plannable)
        self.assertTrue(comp.preflight.blockers)

        # Real PlanAuthorityStore: persist BLOCKED records, confirm must raise and submit must fail closed.
        self.save_comp(comp)
        for plan_arg, pf_arg in ((None, None), (comp.plan.to_dict(), comp.preflight.to_dict())):
            with self.assertRaises(ContractError):
                confirm_plan(PID, plan_arg, pf_arg, store=self.store, plan_digest=comp.plan.digest,
                             preflight_digest=comp.preflight.preflight_digest, confirmed=True,
                             actor="reviewer", now=1006.0,
                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1007.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs["ok"], vs)

        # InMemoryTrustedPlanStore: same fail-closed behavior.
        mem = InMemoryTrustedPlanStore(clock=lambda: 1005.0)
        mem.save_plan(PID, comp.plan.to_storage_dict(), plan_digest=comp.plan.digest)
        mem.save_preflight(PID, comp.preflight.to_storage_dict(),
                           preflight_digest=comp.preflight.preflight_digest,
                           plan_digest=comp.plan.digest, state=comp.preflight.state,
                           blockers=list(comp.preflight.blockers))
        with self.assertRaises(ContractError):
            confirm_plan(PID, store=mem, plan_digest=comp.plan.digest,
                         preflight_digest=comp.preflight.preflight_digest, confirmed=True,
                         actor="reviewer", now=1006.0,
                         fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        vs_mem = verify_run_submission(PID, store=mem, plan_digest=comp.plan.digest,
                                       preflight_digest=comp.preflight.preflight_digest,
                                       confirmed=True, now=1007.0,
                                       fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertFalse(vs_mem["ok"], vs_mem)

    def _import_base_and_adapters(self, tag):
        base_dir = Path(self.root) / f"base-dir-{tag}"
        make_base_dir(base_dir.parent, base_dir.name)
        brev = self.import_model(base_dir, model_id=f"org/base-{tag}", entity_id=f"Base{tag}")
        bdetail = self.detail(brev)
        ok_adir = make_adapter_dir(self.root, f"ad-ok-{tag}", base_dir)
        ok_arev = self.import_model(ok_adir, model_id=f"org/ad-ok-{tag}", entity_id=f"AdOk{tag}", artifact_kind="ADAPTER")
        ok_ad = self.detail(ok_arev)
        miss_adir = make_adapter_dir(self.root, f"ad-miss-{tag}", Path(self.root) / f"nonexistent-parent-{tag}")
        miss_arev = self.import_model(miss_adir, model_id=f"org/ad-miss-{tag}", entity_id=f"AdMiss{tag}", artifact_kind="ADAPTER")
        miss_ad = self.detail(miss_arev)
        return bdetail, ok_ad, miss_ad

    # ---------------- P1-1: uniform model slot checks ----------------

    def test_r3_p1_1_aux_model_slot_missing_parent_adapter_cannot_confirm_or_submit(self):
        bdetail_p11a, ok_ad, miss_ad = self._import_base_and_adapters("p11a")
        self.assertEqual(miss_ad["lineage"]["base_state"], "MISSING_PARENT")
        self.assertEqual(ok_ad["lineage"]["base_state"], "RESOLVED")
        t_aux = self._mk_slot_template(
            [{"name": "aux_model", "port": {"type": "ModelRef", "role": "student"}, "required": False}],
            {"aux_in": "input.aux_model"}, {"aux_in": {"type": "ModelRef", "role": "student"}},
            tid="p11-aux-model",
        )
        # Via explicit slots.aux_model.
        b = self.fine_bindings()
        b["template"] = t_aux
        b["slots"] = {"aux_model": miss_ad}
        c = self._compile_aux(b)
        self.assertIn("BASE_MODEL_MISSING", c.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # Via non-standard top-level bindings["aux_model"] key as well.
        b2 = self.fine_bindings()
        b2["template"] = t_aux
        b2["aux_model"] = miss_ad
        c2 = self._compile_aux(b2)
        self.assertIn("BASE_MODEL_MISSING", c2.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c2)

        # Positive control: resolved adapter in the very same aux_model slot with matching base is READY.
        b_ok = self.fine_bindings(detail=bdetail_p11a)
        b_ok["template"] = t_aux
        b_ok["base_model"] = bdetail_p11a
        b_ok["slots"] = {"aux_model": ok_ad}
        c_ok = self._compile_aux(b_ok)
        self.assertEqual(c_ok.preflight.state, "READY", c_ok.preflight.issues)

    def test_r3_p1_1_aux_model_adapter_wrong_explicit_base_and_wrong_base_state_blocked(self):
        bdetail, ok_ad, _ = self._import_base_and_adapters("p11b")
        t_aux = self._mk_slot_template(
            [{"name": "aux_model", "port": {"type": "ModelRef", "role": "student"}, "required": False}],
            {"aux_in": "input.aux_model"}, {"aux_in": {"type": "ModelRef", "role": "student"}},
            tid="p11-aux-wrong-base",
        )
        b = self.fine_bindings()
        b["template"] = t_aux
        other_base = self.detail(self.import_model(make_base_dir(self.root, "other-base-p11"),
                                                   model_id="org/other-base", entity_id="OtherBase"))
        b["base_model"] = other_base  # adapter resolved base is bdetail's model, not other_base
        b["slots"] = {"aux_model": ok_ad}
        c = self._compile_aux(b)
        self.assertIn("BASE_MODEL_MISMATCH", c.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # REJECTED_WRONG_BASE lineage in an aux slot is blocked too.
        bad_lin_ad = copy.deepcopy(ok_ad)
        bad_lin_ad["lineage"]["base_state"] = "REJECTED_WRONG_BASE"
        b2 = self.fine_bindings()
        b2["template"] = t_aux
        b2["slots"] = {"aux_model": bad_lin_ad}
        # Synthetic lineage field without model_loader (with loader, authoritative registry lineage wins and is RESOLVED).
        c2 = compile_plan(PID, b2, {"backend": "transformers_trl", "seed": 0}, task_type="fine_tuning", now=1005.0,
                          loaders={"objective": self._objective_loader}, fit_admission_verifier=self.fit_authority)
        self.assertIn("BASE_MODEL_MISMATCH", c2.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c2)

    def test_r3_p1_1_base_model_slot_rejects_adapter_by_slot_and_consumer_port(self):
        _, ok_ad, _ = self._import_base_and_adapters("p11c")
        # Named base_model slot via slots.base_model (canonicalized to base_model).
        t_bm = self._mk_slot_template(
            [{"name": "base_model", "port": {"type": "ModelRef"}, "required": False}],
            {"bm_in": "input.base_model"}, {"bm_in": {"type": "ModelRef"}},
            tid="p11-bm-slot",
        )
        b = self.fine_bindings()
        b["template"] = t_bm
        b["slots"] = {"base_model": ok_ad}
        c = self._compile_aux(b)
        self.assertIn("BASE_MODEL_MISMATCH", c.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # Non-base-named slot whose consumer input port is named base_model also rejects adapter.
        t_cb = self._mk_slot_template(
            [{"name": "custom_holder", "port": {"type": "ModelRef"}, "required": False}],
            {"base_model": "input.custom_holder"}, {"base_model": {"type": "ModelRef"}},
            tid="p11-consumer-base-port",
        )
        b2 = self.fine_bindings()
        b2["template"] = t_cb
        b2["slots"] = {"custom_holder": ok_ad}
        c2 = self._compile_aux(b2)
        self.assertIn("BASE_MODEL_MISMATCH", c2.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c2)

    def test_r3_p1_1_model_slot_weight_and_usability_and_ref_checks_unified(self):
        t_aux = self._mk_slot_template(
            [{"name": "aux_weights", "port": {"type": "ModelRef"}, "required": False}],
            {"aux_w": "input.aux_weights"}, {"aux_w": {"type": "ModelRef"}},
            tid="p11-weights-check",
        )
        good_detail = self.detail(self.import_model(make_base_dir(self.root, "w-check-base")))
        # Zero weight files model in non-student slot -> BASE_MODEL_MISSING.
        no_w = copy.deepcopy(good_detail)
        no_w["files"] = {"items": [], "weight_files": [], "weight_file_count": 0}
        no_w["weight_files"] = []
        b = self.fine_bindings()
        b["template"] = t_aux
        b["slots"] = {"aux_weights": no_w}
        # Without model_loader: caller-supplied self-verifying body evidence is evaluated directly.
        c = compile_plan(PID, b, {"backend": "transformers_trl", "seed": 0}, task_type="fine_tuning", now=1005.0,
                         loaders={"objective": self._objective_loader}, fit_admission_verifier=self.fit_authority)
        self.assertIn("BASE_MODEL_MISSING", c.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # Clue/unusable model in non-student slot -> MODEL_NOT_WEIGHTS / MODEL_NOT_USABLE (body evidence, no loader override).
        clue_detail = copy.deepcopy(good_detail)
        clue_detail["clue_only"] = True
        clue_detail["usable"] = False
        b2 = self.fine_bindings()
        b2["template"] = t_aux
        b2["slots"] = {"aux_weights": clue_detail}
        c2 = compile_plan(PID, b2, {"backend": "transformers_trl", "seed": 0}, task_type="fine_tuning", now=1005.0,
                          loaders={"objective": self._objective_loader}, fit_admission_verifier=self.fit_authority)
        self.assertIn("MODEL_NOT_WEIGHTS", c2.preflight.blockers)
        self.assertIn("MODEL_NOT_USABLE", c2.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c2)

    # ---------------- P1-2: _build_bound_graph input_bindings ----------------

    def test_r3_p1_2_data_factory_inputs_empty_no_error_and_config_binding_recorded(self):
        _, tr, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        c = compile_plan(PID, {"template": tr, "factory_config": cfg}, {}, task_type="data", now=1005.0)
        self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
        fc_nodes = [n for n in c.plan.graph["nodes"] if "config" in (n.get("input_ports") or {})]
        self.assertTrue(fc_nodes)
        for n in fc_nodes:
            if n["bound_inputs"].get("config") is not None:
                self.assertEqual(n["bound_inputs"]["config"]["config_digest"], c.plan.bindings["factory_config"]["config_digest"])
                self.assertEqual(n["input_bindings"]["config"]["source"], "DataFactoryConfig")
                self.assertIs(n["input_bindings"]["config"]["bound"], True)

        # Minimal explicit template with inputs={} and only DataFactoryConfig input_port.
        t_empty = TemplateRevision(
            project_id=PID, template_id="empty-inputs-fc", revision=1, slots=[],
            nodes=[{"id": "g", "kind": "capability", "capability": "data.custom_cfg_only",
                    "input_ports": {"config": {"type": "DataFactoryConfig", "required": False}},
                    "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {}}],
            metadata={"task_type": "data"},
        )
        c2 = compile_plan(PID, {"template": t_empty, "factory_config": cfg}, {}, task_type="data", now=1005.0)
        self.assertEqual(c2.preflight.state, "READY", c2.preflight.issues)
        n0 = c2.plan.graph["nodes"][0]
        self.assertEqual(n0["input_bindings"]["config"]["source"], "DataFactoryConfig")
        self.assertEqual(n0["bound_inputs"]["config"]["config_digest"], record_identity(cfg))
        # And without factory_config on empty inputs: compiles cleanly, empty input_bindings.
        c3 = compile_plan(PID, {"template": t_empty}, {}, task_type="data", now=1005.0)
        self.assertEqual(c3.plan.graph["nodes"][0]["input_bindings"], {})
        PlanRevision.from_dict(c2.plan.to_dict())

    def test_r3_p1_2_normal_and_multi_slot_input_bindings_recorded_per_port(self):
        t_multi = self._mk_slot_template(
            [{"name": "m_a", "port": {"type": "ModelRef"}, "required": False},
             {"name": "m_b", "port": {"type": "ModelRef"}, "required": False}],
            {"pair": ["input.m_a", "input.m_b"], "first": "input.m_a", "second": "input.m_b"},
            {"pair": {"type": "ModelRef", "multiple": True},
             "first": {"type": "ModelRef"},
             "second": {"type": "ModelRef"}},
            tid="multi-slot-inputs",
        )
        wa = self.detail(self.import_model(make_base_dir(self.root, "ma-base")))
        wb = self.detail(self.import_model(make_base_dir(self.root, "mb-base")))
        b = self.fine_bindings()
        b["template"] = t_multi
        b["slots"] = {"m_a": wa, "m_b": wb}
        c = self._compile_aux(b)
        self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
        ib = c.plan.graph["nodes"][0]["input_bindings"]
        self.assertEqual(ib["pair"]["slots"], ["m_a", "m_b"])
        self.assertIs(ib["pair"]["bound"], True)
        self.assertEqual(ib["first"]["slots"], ["m_a"])
        self.assertEqual(ib["second"]["slots"], ["m_b"])
        self.assertIs(ib["first"]["bound"], True)
        self.assertIs(ib["second"]["bound"], True)
        # Recompute from canonical input_context preserves identical graph & digests.
        ctx = c.preflight.input_context
        rc = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"], now=1005.0,
                          plan_id=ctx["plan_id"], revision=ctx["revision"],
                          parent_ref=ctx["parent"], parent_digest=ctx["parent_digest"],
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(rc.plan.digest, c.plan.digest)
        self.assertEqual(rc.preflight.preflight_digest, c.preflight.preflight_digest)

    def test_r3_p1_2_unbound_and_exempt_slot_flags_accurate_in_input_bindings(self):
        # Data task model-typed slot is exempt when no model bound -> bound=False, exempt=True recorded per port.
        t_data = data_template(with_required_model_slot=True)
        c = compile_plan(PID, {"template": t_data}, {}, task_type="data", now=1005.0)
        self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
        ib = c.plan.graph["nodes"][0]["input_bindings"]["student"]
        self.assertEqual(ib["slots"], ["model_slot"])
        self.assertIs(ib["bound"], False)
        self.assertIs(ib["exempt"], True)

        # Unbound optional non-auto-filled slot -> bound=False, exempt=False.
        t_opt = TemplateRevision(
            project_id=PID, template_id="opt-unbound-input-bindings", revision=1,
            slots=[{"name": "extra_ref", "port": {"type": "RevisionRef"}, "required": False}],
            nodes=[{"id": "n", "kind": "capability", "capability": "data.custom_opt_ref",
                    "input_ports": {"extra": {"type": "RevisionRef", "required": False}},
                    "inputs": {"extra": "input.extra_ref"}}],
            metadata={"task_type": "data"},
        )
        c2 = compile_plan(PID, {"template": t_opt}, {}, task_type="data", now=1005.0)
        ib2 = c2.plan.graph["nodes"][0]["input_bindings"]["extra"]
        self.assertEqual(ib2["slots"], ["extra_ref"])
        self.assertIs(ib2["bound"], False)
        self.assertIs(ib2["exempt"], False)

    # ---------------- P1-3: canonical input_context & dual-store sequential preview ----------------

    def test_r3_p1_3_views_fit_vs_fit_alias_identical_storage_and_dual_store_preview(self):
        v = make_view()
        b1 = self.fine_bindings()
        b1["views"] = {"fit": v}
        b2 = self.fine_bindings()
        b2.pop("views")
        b2["fit"] = v.to_dict()
        b3 = self.fine_bindings()
        b3.pop("views")
        b3["fit"] = v  # ViewRef object directly

        comps = [self.compile_fine(b) for b in (b1, b2, b3)]
        for c in comps:
            self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
            ctx_b = c.preflight.input_context["bindings"]
            self.assertNotIn("fit", ctx_b)
            self.assertIn("views", ctx_b)
            self.assertEqual(ctx_b["views"], {"fit": v.to_dict()})
        for c in comps[1:]:
            self.assertEqual(c.plan.digest, comps[0].plan.digest)
            self.assertEqual(c.preflight.preflight_digest, comps[0].preflight.preflight_digest)
            self.assertEqual(c.plan.to_storage_dict(), comps[0].plan.to_storage_dict())
            self.assertEqual(c.preflight.to_storage_dict(), comps[0].preflight.to_storage_dict())
            self.assertEqual(c.preflight.input_context["bindings"], comps[0].preflight.input_context["bindings"])

        # Sequential preview on BOTH store implementations in both orders must not conflict.
        for make_store in (lambda: self.store, lambda: InMemoryTrustedPlanStore(clock=lambda: 1005.0)):
            for order in ((b1, b2), (b2, b1), (b3, b1)):
                st = make_store()
                pc = PlanCompiler(project_id=PID, store=st, loaders=self.loaders,
                                  fit_admission_verifier=self.fit_authority, clock=lambda: 1005.0)
                ca = pc.preview(order[0], {"backend": "transformers_trl", "seed": 0})
                cb = pc.preview(order[1], {"backend": "transformers_trl", "seed": 0})
                self.assertEqual(ca.plan.digest, cb.plan.digest)
                self.assertEqual(ca.preflight.preflight_digest, cb.preflight.preflight_digest)
                rec = pc.confirm(cb.plan.digest, cb.preflight.preflight_digest,
                                 confirmed=True, actor="reviewer", now=1006.0)
                self.assertTrue(rec["confirmed"])
                vs = pc.verify_run_submission(PID, plan_digest=cb.plan.digest,
                                              preflight_digest=cb.preflight.preflight_digest,
                                              confirmed=True, now=1007.0)
                self.assertTrue(vs["ok"], vs)

    def test_r3_p1_3_factory_config_alias_forms_dual_store_sequential_preview_and_confirm(self):
        _, tr, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        forms = [
            {"template": tr.to_dict(), "factory_config": sample},
            {"template": tr, "slots": {"config": sample}},
            {"template": tr, "data_factory_config": cfg},
            {"template": tr, "config": sample},
        ]
        base_c = compile_plan(PID, forms[0], {}, task_type="data", now=1005.0)
        self.assertEqual(base_c.preflight.state, "READY", base_c.preflight.issues)
        for f in forms[1:]:
            c = compile_plan(PID, f, {}, task_type="data", now=1005.0)
            self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
            self.assertEqual(c.plan.digest, base_c.plan.digest)
            self.assertEqual(c.preflight.preflight_digest, base_c.preflight.preflight_digest)
            self.assertEqual(c.preflight.to_storage_dict(), base_c.preflight.to_storage_dict())
            ctx_b = c.preflight.input_context["bindings"]
            self.assertIn("factory_config", ctx_b)
            self.assertNotIn("slots", ctx_b)
            self.assertNotIn("data_factory_config", ctx_b)
            self.assertNotIn("config", ctx_b)

        for make_store in (lambda: self.store, lambda: InMemoryTrustedPlanStore(clock=lambda: 1005.0)):
            for a_idx, b_idx in ((0, 1), (1, 0), (0, 2), (3, 1)):
                st = make_store()
                pc = PlanCompiler(project_id=PID, store=st, clock=lambda: 1005.0)
                ca = pc.preview(forms[a_idx], {}, task_type="data")
                cb = pc.preview(forms[b_idx], {}, task_type="data")
                self.assertEqual(ca.plan.digest, cb.plan.digest)
                self.assertEqual(ca.preflight.preflight_digest, cb.preflight.preflight_digest)
                rec = pc.confirm(cb.plan.digest, cb.preflight.preflight_digest,
                                 confirmed=True, actor="reviewer", now=1006.0)
                self.assertTrue(rec["confirmed"])
                vs = pc.verify_run_submission(PID, plan_digest=cb.plan.digest,
                                              preflight_digest=cb.preflight.preflight_digest,
                                              confirmed=True, now=1007.0)
                self.assertTrue(vs["ok"], vs)

    def test_r3_p1_3_canonical_input_context_fixed_point_and_loaderless_recompute(self):
        v = make_view()
        b = self.fine_bindings()
        b["views"] = {"fit": v}
        b["slots"] = {"budget": asdict(make_budget())}
        b["start_ref"] = StartRef(PID, "J")
        c = self.compile_fine(b, overrides={"backend": "transformers_trl", "seed": 0})
        ctx = c.preflight.input_context
        # Fixed-point canonicalization helper directly.
        from xmodel_ext.workflow.plan_compiler import _canonical_input_bindings
        self.assertEqual(_canonical_input_bindings(ctx["bindings"], PID), ctx["bindings"])
        # Loaderless recompute from resolved bodies inside canonical input_context.
        rc = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"],
                          now=1010.0, plan_id=ctx["plan_id"], revision=ctx["revision"],
                          parent_ref=ctx["parent"], parent_digest=ctx["parent_digest"],
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(rc.plan.digest, c.plan.digest)
        self.assertEqual(rc.preflight.preflight_digest, c.preflight.preflight_digest)
        self.assertEqual(rc.preflight.to_storage_dict(), c.preflight.to_storage_dict())

    def test_r3_p1_3_storage_body_is_function_of_digest_and_canonical_context_only(self):
        b = self.fine_bindings()
        c1 = self.compile_fine(b, overrides={"backend": "transformers_trl", "seed": 0}, now=1005.0)
        c2 = self.compile_fine(b, overrides={"backend": "transformers_trl", "seed": 0}, now=1012.0,
                               prior_preflight=c1.preflight.to_dict())
        # prior_preflight_digest/diff/changes/evaluated_at are excluded from identity and storage body.
        self.assertEqual(c2.preflight.preflight_digest, c1.preflight.preflight_digest)
        self.assertEqual(c2.plan.digest, c1.plan.digest)
        self.assertEqual(c2.preflight.to_storage_dict(), c1.preflight.to_storage_dict())
        self.assertEqual(c2.preflight.input_context["bindings"], c1.preflight.input_context["bindings"])
        rt = Preflight.from_dict(c1.preflight.to_storage_dict())
        self.assertEqual(rt.preflight_digest, c1.preflight.preflight_digest)
        self.assertEqual(rt.to_storage_dict(), c1.preflight.to_storage_dict())

    # ---------------- P2-1: slot-only ViewRef and plan.bindings.views/FIT ----------------

    def test_r3_p2_1_slot_only_fit_viewref_ready_in_plan_views_and_live_fit_checked(self):
        v = make_view(tag="slot-only-fit")
        for raw_val in (v.to_dict(), v):
            b = self.fine_bindings()
            b.pop("views")
            b["slots"] = {"fit": raw_val}
            c = self.compile_fine(b)
            self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
            self.assertNotIn("VIEW_REQUIRED", c.preflight.blockers)
            self.assertTrue(any(vd.get("digest") == v.digest for vd in c.plan.bindings["views"]))
            self.assertIn(v.direction, c.plan.bindings["view_directions"])
            self.assertEqual(c.preflight.fit_admission[v.digest]["admitted"], True)
            self.assertTrue(any(call[1] == v.digest for call in self.fit_authority.calls))
            # Confirm + submit through real store works with slot-only FIT view.
            self.save_comp(c)
            rec = confirm_plan(PID, store=self.store, plan_digest=c.plan.digest,
                               preflight_digest=c.preflight.preflight_digest, confirmed=True,
                               actor="reviewer", now=1006.0,
                               fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            self.assertTrue(rec["confirmed"])
            vs = verify_run_submission(PID, store=self.store, plan_digest=c.plan.digest,
                                       preflight_digest=c.preflight.preflight_digest,
                                       confirmed=True, now=1007.0,
                                       fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            self.assertTrue(vs["ok"], vs)

    def test_r3_p2_1_slot_only_non_fit_view_still_blocked(self):
        b = self.fine_bindings()
        b.pop("views")
        b["slots"] = {"fit": make_view(role="DEV_SELECTION").to_dict()}
        c = self.compile_fine(b)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertTrue({"FIT_ROLE_REQUIRED", "FIT_VIEW_REF_REQUIRED", "SLOT_TYPE_MISMATCH", "FIT_VIEW_REQUIRED"} & set(c.preflight.blockers))

    # ---------------- P2-2: start_ref.adapter no self-declaration ----------------

    def test_r3_p2_2_start_ref_adapter_self_pin_unverified_and_not_surfaced_as_declared(self):
        b = self.fine_bindings()
        b["start_ref"] = {"label": "J", "adapter": "continue_J_weights_reset_optimizer"}
        c = self.compile_fine(b)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertIn("START_REF_UNVERIFIED", c.preflight.blockers)
        self.assertNotIn("WRONG_START_J", c.preflight.blockers)
        self.assertIsNone(c.plan.bindings["start"]["adapter"])
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # With independent binding adapter declaration, same pin becomes verifiable.
        b_ok = self.fine_bindings()
        b_ok["start_ref"] = {"label": "J", "adapter": "continue_J_weights_reset_optimizer"}
        b_ok["adapter"] = "continue_J_weights_reset_optimizer"
        c_ok = self.compile_fine(b_ok)
        self.assertEqual(c_ok.preflight.state, "READY", c_ok.preflight.issues)
        self.assertEqual(c_ok.plan.bindings["start"]["adapter"], "continue_J_weights_reset_optimizer")

        # With conflicting independent adapter declaration -> WRONG_START_J.
        b_bad = self.fine_bindings()
        b_bad["start_ref"] = {"label": "J", "adapter": "continue_J_weights_reset_optimizer"}
        b_bad["adapter"] = "fresh_from_scratch_adapter"
        c_bad = self.compile_fine(b_bad)
        self.assertIn("WRONG_START_J", c_bad.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c_bad)

    # ---------------- P2-3: DataFactoryConfig namespace/config_digest consistency ----------------

    def test_r3_p2_3_slots_config_namespace_mismatch_and_multi_source_ambiguous(self):
        _, tr, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        bad_ns_cfg = DataFactoryConfig(cfg.project, "engineering_fixture", cfg.teacher_subject, cfg.settings_json)
        bad_ns_sample = {k: getattr(bad_ns_cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}

        # slots.config namespace conflicts with explicit plan namespace -> AMBIGUOUS + NAMESPACE_MISMATCH.
        c1 = compile_plan(PID, {"template": tr, "slots": {"config": bad_ns_sample}, "namespace": "application"},
                          {}, task_type="data", now=1005.0)
        self.assertEqual(c1.preflight.state, "BLOCKED")
        self.assertIn("AMBIGUOUS_FACTORY_CONFIG", c1.preflight.blockers)
        self.assertIn("NAMESPACE_MISMATCH", c1.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c1)

        # slots.config namespace conflicts with namespace override as well.
        c1b = compile_plan(PID, {"template": tr, "slots": {"config": bad_ns_sample}},
                           {"namespace": "application"}, task_type="data", now=1005.0)
        self.assertIn("AMBIGUOUS_FACTORY_CONFIG", c1b.preflight.blockers)
        self.assertIn("NAMESPACE_MISMATCH", c1b.preflight.blockers)

        # No explicit namespace: slots.config namespace adopted uniformly on plan and nodes.
        ok_ns = compile_plan(PID, {"template": tr, "slots": {"config": bad_ns_sample}}, {}, task_type="data", now=1005.0)
        self.assertEqual(ok_ns.preflight.state, "READY", ok_ns.preflight.issues)
        self.assertEqual(ok_ns.plan.bindings["namespace"], "engineering_fixture")
        self.assertEqual(ok_ns.plan.bindings["factory_config"]["config_digest"], record_identity(bad_ns_cfg))
        for n in ok_ns.plan.graph["nodes"]:
            if n["bound_inputs"].get("config") is not None:
                self.assertEqual(n["bound_inputs"]["config"]["config_digest"], ok_ns.plan.bindings["factory_config"]["config_digest"])

        # Conflicting top-level config aliases (factory_config vs config) -> AMBIGUOUS, node value == summary value.
        st2 = json.loads(cfg.settings_json)
        st2["row_budget"] = 99
        cfg2 = DataFactoryConfig(cfg.project, cfg.namespace, cfg.teacher_subject, canonical(st2).decode())
        sample2 = {k: getattr(cfg2, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        amb = compile_plan(PID, {"template": tr, "factory_config": sample, "config": sample2}, {}, task_type="data", now=1005.0)
        self.assertIn("AMBIGUOUS_FACTORY_CONFIG", amb.preflight.blockers)
        self.assertEqual(amb.preflight.state, "BLOCKED")
        summary_dg = amb.plan.bindings["factory_config"]["config_digest"]
        for n in amb.plan.graph["nodes"]:
            if n["bound_inputs"].get("config") is not None:
                self.assertEqual(n["bound_inputs"]["config"]["config_digest"], summary_dg)
        self._assert_cannot_confirm_or_submit_anywhere(amb)

    def test_r3_p2_3_multiple_data_factory_slots_consistent_or_ambiguous(self):
        _, _, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        t_two = TemplateRevision(
            project_id=PID, template_id="two-fc-slots", revision=1,
            slots=[{"name": "cfg_a", "port": {"type": "DataFactoryConfig"}, "required": True},
                   {"name": "cfg_b", "port": {"type": "DataFactoryConfig"}, "required": True}],
            nodes=[{"id": "g", "kind": "capability", "capability": "data.factory_custom_two",
                    "input_ports": {"ca": {"type": "DataFactoryConfig"}, "cb": {"type": "DataFactoryConfig"}},
                    "inputs": {"ca": "input.cfg_a", "cb": "input.cfg_b"}}],
            metadata={"task_type": "data"},
        )
        ok = compile_plan(PID, {"template": t_two, "slots": {"cfg_a": sample, "cfg_b": sample}},
                          {}, task_type="data", now=1005.0)
        self.assertEqual(ok.preflight.state, "READY", ok.preflight.issues)
        self.assertNotIn("AMBIGUOUS_FACTORY_CONFIG", ok.preflight.blockers)
        dg = ok.plan.bindings["factory_config"]["config_digest"]
        self.assertEqual(ok.plan.graph["slots"]["cfg_a"]["value"]["config_digest"], dg)
        self.assertEqual(ok.plan.graph["slots"]["cfg_b"]["value"]["config_digest"], dg)

        st2 = json.loads(cfg.settings_json)
        st2["seed"] = 12345
        cfg2 = DataFactoryConfig(cfg.project, cfg.namespace, cfg.teacher_subject, canonical(st2).decode())
        sample2 = {k: getattr(cfg2, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        bad = compile_plan(PID, {"template": t_two, "slots": {"cfg_a": sample, "cfg_b": sample2}},
                           {}, task_type="data", now=1005.0)
        self.assertEqual(bad.preflight.state, "BLOCKED")
        self.assertIn("AMBIGUOUS_FACTORY_CONFIG", bad.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(bad)

    # ---------------- P2-4: UNKNOWN_SLOT & documented config bridge ----------------

    def test_r3_p2_4_unknown_slots_keys_raise_unknown_slot_and_never_confirm(self):
        b = self.fine_bindings()
        b["slots"] = {"totally_unknown_slot": {"foo": 1}}
        c = self.compile_fine(b)
        self.assertEqual(c.preflight.state, "BLOCKED")
        self.assertIn("UNKNOWN_SLOT", c.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c)

        # Unknown slot survives canonicalization so input_context recompute also reports UNKNOWN_SLOT.
        ctx = c.preflight.input_context
        rc = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"], now=1005.0)
        self.assertIn("UNKNOWN_SLOT", rc.preflight.blockers)

        # slots.config on template without config slot and without DataFactoryConfig input_port -> UNKNOWN_SLOT.
        _, _, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        c_cfg = self.compile_fine(dict(self.fine_bindings(), slots={"config": sample}))
        self.assertEqual(c_cfg.preflight.state, "BLOCKED")
        self.assertIn("UNKNOWN_SLOT", c_cfg.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(c_cfg)

    def test_r3_p2_4_03d_documented_config_bridge_allowed_but_other_keys_rejected(self):
        _, tr, cfg = DataFactoryConfigSlotTests._make_tpl_and_cfg(self)
        sample = {k: getattr(cfg, k) for k in ("project", "namespace", "teacher_subject", "settings_json")}
        # Documented 03D bridge: slots.config allowed because node input_ports declares DataFactoryConfig.
        ok_bridge = compile_plan(PID, {"template": tr, "slots": {"config": sample}}, {}, task_type="data", now=1005.0)
        self.assertEqual(ok_bridge.preflight.state, "READY", ok_bridge.preflight.issues)
        self.assertNotIn("UNKNOWN_SLOT", ok_bridge.preflight.blockers)

        # Arbitrary other key on the very same 03D empty-slots template -> UNKNOWN_SLOT.
        bad_bridge = compile_plan(PID, {"template": tr, "slots": {"config": sample, "random_key": 123}},
                                  {}, task_type="data", now=1005.0)
        self.assertEqual(bad_bridge.preflight.state, "BLOCKED")
        self.assertIn("UNKNOWN_SLOT", bad_bridge.preflight.blockers)
        self._assert_cannot_confirm_or_submit_anywhere(bad_bridge)


class Round4SlotLiftTests(Base05CTest):
    def _assert_lift_ok_confirm_submit(self, comp):
        self.assertEqual(comp.preflight.state, "READY", comp.preflight.issues)
        self.assertNotIn("UNKNOWN_SLOT", comp.preflight.blockers)
        self.save_comp(comp)
        rec = confirm_plan(PID, store=self.store, plan_digest=comp.plan.digest,
                           preflight_digest=comp.preflight.preflight_digest, confirmed=True,
                           actor="reviewer", now=1006.0,
                           fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(rec["confirmed"])
        vs = verify_run_submission(PID, store=self.store, plan_digest=comp.plan.digest,
                                   preflight_digest=comp.preflight.preflight_digest,
                                   confirmed=True, now=1007.0,
                                   fit_admission_verifier=self.fit_authority, loaders=self.loaders)
        self.assertTrue(vs["ok"], vs)

    def test_r4_a_only_slots_student_lifts_to_model(self):
        b = self.fine_bindings()
        m = b.pop("model")
        b["slots"] = {"student": m}
        c = self.compile_fine(b)
        self._assert_lift_ok_confirm_submit(c)
        mref = c.plan.bindings["model"]
        self.assertIsNotNone(mref)
        self.assertTrue(c.plan.graph["slots"]["student"]["bound"])
        self.assertEqual(c.plan.graph["slots"]["student"]["value"]["model_ref"], mref)
        ctx_b = c.preflight.input_context["bindings"]
        self.assertIn("model", ctx_b)
        self.assertNotIn("student", ctx_b.get("slots", {}))
        self.assertNotIn("model", ctx_b.get("slots", {}))
        # Recompute equality.
        ctx = c.preflight.input_context
        rc = compile_plan(PID, ctx["bindings"], ctx["overrides"], task_type=ctx["task_type"], now=1010.0,
                          plan_id=ctx["plan_id"], revision=ctx["revision"],
                          parent_ref=ctx["parent"], parent_digest=ctx["parent_digest"],
                          fit_admission_verifier=self.fit_authority)
        self.assertEqual(rc.plan.digest, c.plan.digest)
        self.assertEqual(rc.preflight.preflight_digest, c.preflight.preflight_digest)

    def test_r4_a_slots_model_maps_to_canonical_model_and_binds_student_or_model_slot(self):
        # Template has `student` slot and NO `model` slot: slots.model must lift into canonical model (no UNKNOWN_SLOT).
        b = self.fine_bindings()
        m = b.pop("model")
        b["slots"] = {"model": m}
        c = self.compile_fine(b)
        self._assert_lift_ok_confirm_submit(c)
        mref = c.plan.bindings["model"]
        self.assertIsNotNone(mref)
        self.assertTrue(c.plan.graph["slots"]["student"]["bound"])
        ctx_b = c.preflight.input_context["bindings"]
        self.assertIn("model", ctx_b)
        self.assertNotIn("model", ctx_b.get("slots", {}))

        # Template that declares a literal `model` slot: still lifts to model and binds that slot.
        t_m = TemplateRevision(
            project_id=PID, template_id="declared-model-slot-r4", revision=1,
            slots=[{"name": "model", "port": {"type": "ModelRef", "role": "student"}, "required": True}],
            nodes=[{"id": "tr", "kind": "capability", "capability": "training.custom_model_slot",
                    "input_ports": {"m": {"type": "ModelRef", "role": "student"}},
                    "inputs": {"m": "input.model"}}],
            metadata={},
        )
        b2 = self.fine_bindings()
        b2.pop("model")
        b2["template"] = t_m
        b2["slots"] = {"model": m}
        c2 = compile_plan(PID, b2, {"backend": "transformers_trl", "seed": 0}, task_type="fine_tuning",
                          now=1005.0, loaders=self.loaders, fit_admission_verifier=self.fit_authority)
        self.assertEqual(c2.preflight.state, "READY", c2.preflight.issues)
        self.assertNotIn("UNKNOWN_SLOT", c2.preflight.blockers)
        self.assertTrue(c2.plan.graph["slots"]["model"]["bound"])
        self.assertEqual(c2.plan.graph["slots"]["model"]["value"]["model_ref"], mref)

    def test_r4_a_conflicting_slots_student_or_model_with_top_level_model_rejected(self):
        other_detail = self.detail(self.import_model(make_base_dir(self.root, "r4-other-model"),
                                                     model_id="org/r4-other", entity_id="R4OtherModel"))
        for sk in ("student", "model"):
            b = self.fine_bindings()
            b["slots"] = {sk: other_detail}
            c = self.compile_fine(b)
            self.assertEqual(c.preflight.state, "BLOCKED")
            self.assertIn("MODEL_REF_MISMATCH", c.preflight.blockers)
            self.save_comp(c)
            with self.assertRaises(ContractError):
                confirm_plan(PID, store=self.store, plan_digest=c.plan.digest,
                             preflight_digest=c.preflight.preflight_digest, confirmed=True,
                             actor="reviewer", now=1006.0,
                             fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            vs = verify_run_submission(PID, store=self.store, plan_digest=c.plan.digest,
                                       preflight_digest=c.preflight.preflight_digest,
                                       confirmed=True, now=1007.0,
                                       fit_admission_verifier=self.fit_authority, loaders=self.loaders)
            self.assertFalse(vs["ok"], vs)


class Round4ViewsCanonicalTests(Base05CTest):
    def _dual_store_preview_confirm_submit_both_orders(self, forms, *, task_type, overrides, loaders=None, verifier="default"):
        ldrs = self.loaders if loaders is None else loaders
        ver = self.fit_authority if verifier == "default" else verifier
        base_comp = compile_plan(PID, forms[0], overrides, task_type=task_type, now=1005.0,
                                 loaders=ldrs, fit_admission_verifier=ver)
        self.assertEqual(base_comp.preflight.state, "READY", base_comp.preflight.issues)
        for f in forms[1:]:
            c = compile_plan(PID, f, overrides, task_type=task_type, now=1005.0,
                             loaders=ldrs, fit_admission_verifier=ver)
            self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
            self.assertEqual(c.plan.digest, base_comp.plan.digest)
            self.assertEqual(c.preflight.preflight_digest, base_comp.preflight.preflight_digest)
            self.assertEqual(c.plan.to_storage_dict(), base_comp.plan.to_storage_dict())
            self.assertEqual(c.preflight.to_storage_dict(), base_comp.preflight.to_storage_dict())
            self.assertEqual(c.preflight.input_context["bindings"], base_comp.preflight.input_context["bindings"])
        # Fixed-point canonical bindings.
        from xmodel_ext.workflow.plan_compiler import _canonical_input_bindings
        canon_b = base_comp.preflight.input_context["bindings"]
        self.assertEqual(_canonical_input_bindings(canon_b, PID), canon_b)

        store_factories = [
            ("sqlite", lambda tag: self._fresh_sqlite_store(tag)),
            ("memory", lambda tag: InMemoryTrustedPlanStore(clock=lambda: 1005.0)),
        ]
        n = len(forms)
        pairs = [(i, (i + 1) % n) for i in range(n)] + [(0, 0), (1 if n > 1 else 0, 0)]
        for sname, sf in store_factories:
            for idx, (ai, bi) in enumerate(pairs):
                st = sf(f"{sname}-{task_type}-{idx}")
                pc = PlanCompiler(project_id=PID, store=st, loaders=ldrs,
                                  fit_admission_verifier=ver, clock=lambda: 1005.0)
                ca = pc.preview(forms[ai], overrides, task_type=task_type)
                cb = pc.preview(forms[bi], overrides, task_type=task_type)
                self.assertEqual(ca.plan.digest, base_comp.plan.digest)
                self.assertEqual(cb.plan.digest, ca.plan.digest)
                self.assertEqual(ca.preflight.preflight_digest, base_comp.preflight.preflight_digest)
                self.assertEqual(cb.preflight.preflight_digest, ca.preflight.preflight_digest)
                rec = pc.confirm(cb.plan.digest, cb.preflight.preflight_digest,
                                 confirmed=True, actor="reviewer", now=1006.0)
                self.assertTrue(rec["confirmed"])
                vs = pc.verify_run_submission(PID, plan_digest=cb.plan.digest,
                                              preflight_digest=cb.preflight.preflight_digest,
                                              confirmed=True, now=1007.0)
                self.assertTrue(vs["ok"], (sname, ai, bi, vs))

    def _fresh_sqlite_store(self, tag):
        st = PlanAuthorityStore(Path(self.root) / f"auth-r4-{tag}.sqlite3",
                                clock=lambda: 1005.0, confirmation_ttl=120.0)
        self.addCleanup(st.close)
        return st

    def test_r4_b_views_inner_key_and_fit_view_aliases_dual_store_both_orders(self):
        v = make_view(tag="canon-fit-b")
        b0 = self.fine_bindings()
        b0["views"] = {"fit": v}
        forms = []
        for b in [
            dict(b0),
            {**self.fine_bindings(), "views": {"custom": v}},
            {**self.fine_bindings(), "views": {"custom_arbitrary_key_99": v.to_dict()}, },
            {**{k: val for k, val in self.fine_bindings().items() if k != "views"}, "fit": v},
            {**{k: val for k, val in self.fine_bindings().items() if k != "views"}, "view": v},
            {**{k: val for k, val in self.fine_bindings().items() if k != "views"}, "views": [v.to_dict()]},
        ]:
            b["views"] = b.get("views") if "views" in b else None
            if b.get("views") is None:
                b.pop("views", None)
            forms.append(b)
        # Explicitly ensure `fit`/`view` top-level alias forms do not also carry views:
        forms[3].pop("views", None)
        forms[4].pop("views", None)
        self._dual_store_preview_confirm_submit_both_orders(
            forms, task_type="fine_tuning", overrides={"backend": "transformers_trl", "seed": 0})
        for f in forms:
            c = self.compile_fine(f)
            self.assertEqual(c.preflight.input_context["bindings"]["views"], {"fit": v.to_dict()})

    def test_r4_b_evaluation_view_vs_views_dev_alias_dual_store_both_orders(self):
        ev = make_view(role="DEV_SELECTION", tag="canon-dev-b")
        detail = self.detail(self.import_model(make_base_dir(self.root, "ev-canon-base")))
        base = {
            "template": eval_template(), "model": detail,
            "acceptance": make_protocol(directions=("zh-my",)),
            "environment": make_gpu_snapshot(),
        }
        forms = [
            {**base, "view": ev},
            {**base, "views": {"dev": ev}},
            {**base, "views": {"dev": ev.to_dict()}},
            {**base, "views": {"totally_custom_map_key": ev}},
            {**base, "dev": ev},
        ]
        self._dual_store_preview_confirm_submit_both_orders(
            forms, task_type="evaluation", overrides={})
        for f in forms:
            c = compile_plan(PID, f, {}, task_type="evaluation", now=1005.0)
            self.assertEqual(c.preflight.state, "READY", c.preflight.issues)
            self.assertEqual(c.preflight.input_context["bindings"]["views"], {"dev": ev.to_dict()})

    def test_r4_b_multiple_same_role_views_under_different_keys_canonical_sorted(self):
        v1 = make_view(tag="multi-1")
        v2 = make_view(tag="multi-2", direction="my-zh")
        # Both FIT role views (different directions) supplied under different user keys vs together.
        b1 = self.fine_bindings()
        b1["views"] = {"fit": v1, "other_fit_key": v2}
        b2 = self.fine_bindings()
        b2["views"] = {"z_key": v2, "a_key": v1}
        c1 = self.compile_fine(b1)
        c2 = self.compile_fine(b2)
        self.assertEqual(c1.preflight.input_context["bindings"]["views"], c2.preflight.input_context["bindings"]["views"])
        views_canon = c1.preflight.input_context["bindings"]["views"]
        self.assertIn("fit", views_canon)
        self.assertIsInstance(views_canon["fit"], list)
        self.assertEqual(len(views_canon["fit"]), 2)
        # Same preflight_digest iff storage body identical.
        self.assertEqual(c1.preflight.preflight_digest, c2.preflight.preflight_digest)
        self.assertEqual(c1.preflight.to_storage_dict(), c2.preflight.to_storage_dict())
        self.assertEqual(c1.plan.digest, c2.plan.digest)
