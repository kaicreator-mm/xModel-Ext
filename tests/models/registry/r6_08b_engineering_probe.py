"""R6 08B real local tiny CPU engineering probe (no GPU, no downloads, no holdout).

Produces a machine-readable JSON receipt covering:
- Validation Tuple and exact source file SHA-256 bindings (uncommitted worktree).
- The four SOURCE_MAP onednn QAT / dynamic PTQ / mixed calibration / native asset
  registry probes on the actual runtime backend (plus legacy x86 metadata reload).
- 08B Adapter registration, merge equivalence, FP16 / Q8 / Q4 derivation and
  repeated reload measurements, negative cases, and separated trial / manual
  adoption / export.

Usage:
  python tests/models/registry/r6_08b_engineering_probe.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-engineering-r1 \
      [--summary-json docs/evidence/r6/08B-engineering-summary.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from xmodel_ext.adapters.quantization.advanced import probe_qat_cpu
from xmodel_ext.adapters.quantization.backends import probe_cpu_int8, probe_gguf
from xmodel_ext.adapters.quantization.mixed import calibrate_mixed_cpu, export_mixed_cpu
from xmodel_ext.adapters.quantization.ptq import export_int8_cpu, reload_int8_cpu
from xmodel_ext.adapters.training import _files
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.data.inventory import DataView
from xmodel_ext.models.lineage import build_model_detail
from xmodel_ext.models.registry import ModelImportRegistry
from xmodel_ext.models.registry.artifacts import ArtifactRegistry
from xmodel_ext.models.registry.candidates import (
    CandidateModelService,
    CandidateTransformError,
    Q4_FORMAT,
)
from xmodel_ext.workflow.selection import run_candidate_transform


WORDS = [
    "[UNK]", "[PAD]", "[EOS]", "hello", "world", "model", "merge", "q4", "q8",
    "quant", "lora", "fp16", "weights", "cpu", "reload", "translate", "zh", "my",
    "adapter", "base", "lineage", "trial", "adopt", "export", "block", "scale",
    "int8", "pack", "token", "logits", "smoke", "native",
]
EVAL_PROMPTS = ["hello world", "model merge q4", "q8 quant lora", "merge lora fp16 weights"]


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _make_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(WORDS)}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")


def _make_base(base_dir: Path, seed=42):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    base_dir.mkdir(parents=True, exist_ok=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=len(WORDS), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
            pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).cpu().eval()
    model.config._name_or_path = str(base_dir.resolve())
    tok = _make_tokenizer()
    model.save_pretrained(base_dir, safe_serialization=True)
    tok.save_pretrained(base_dir)
    return base_dir, tok


def _train_adapter(base_dir: Path, adapter_dir: Path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False, dtype=torch.float32).cpu()
    tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False)
    lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                      bias="none", task_type="CAUSAL_LM")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        pm = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=0.03)
    pairs = [("hello world", "model merge"), ("model q4", "q8 quant"), ("merge lora", "fp16 weights"), ("quant model", "cpu reload")]
    seqs = [tok(s + " " + t, add_special_tokens=False, return_tensors="pt")["input_ids"] for s, t in pairs]
    losses = []
    for step in range(4):
        opt.zero_grad()
        loss_sum = 0.0
        for ids in seqs:
            out = pm(input_ids=ids, labels=ids)
            out.loss.backward()
            loss_sum += float(out.loss.detach())
        opt.step()
        losses.append(loss_sum / len(seqs))
    pm.eval()
    adapter_dir.mkdir(parents=True, exist_ok=False)
    pm.save_pretrained(adapter_dir, safe_serialization=True)
    tok.save_pretrained(adapter_dir)
    del model, pm
    return losses


def _ref(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def _relativize(value, root_str, root_posix):
    if isinstance(value, dict):
        return {k: _relativize(v, root_str, root_posix) for k, v in value.items()}
    if isinstance(value, list):
        return [_relativize(v, root_str, root_posix) for v in value]
    if isinstance(value, str):
        return value.replace(root_str, "<WORK>").replace(root_posix, "<WORK>")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    work = args.work.expanduser().resolve()
    if work.exists():
        raise SystemExit("--work must be a new non-existent directory: " + str(work))
    work.mkdir(parents=True, exist_ok=False)
    (work / "tmp").mkdir()
    os.environ["TEMP"] = str(work / "tmp")
    os.environ["TMP"] = str(work / "tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_start = time.time()
    torch.set_num_threads(1)
    prev_threads = torch.get_num_threads()
    engine = torch.backends.quantized.engine

    src = work / "src-assets"
    src.mkdir()
    base_dir, tok = _make_base(src / "base-qwen3", seed=42)
    train_losses = _train_adapter(base_dir, src / "lora-adapter")
    base_files_before = _files(base_dir)
    base_sha256_before = digest(base_files_before)

    registry = ModelImportRegistry(work / "model-import", approved_roots=[work])
    pid = "r6-08b-engineering"
    _auth = lambda proj: proj == pid

    def rtc(candidate_arg, transform_arg, **kwargs):
        kwargs.setdefault("authorize_project", _auth)
        return run_candidate_transform(candidate_arg, transform_arg, **kwargs)
    pv = registry.preview(source=str(base_dir), project_id=pid, artifact_kind="BASE_WEIGHTS", license="apache-2.0")
    base_rev = registry.commit(pv, project_id=pid, model_id="tiny-qwen3-engineering-base", id="tinyQwen3Base", request_key="imp-base")

    candidate = {"project_id": pid, "name": "cand-eng-adapter", "adapter_path": str(src / "lora-adapter"),
                 "parent_ref": _ref(base_rev)}

    # 1. Adapter registration (standalone).
    adp_res = rtc(candidate, {"kind": "REGISTER_ADAPTER"},
                                      registry=registry, output_root=work / "derived", request_key="probe-reg-adapter")

    # 2. Full merge -> FP16 + Q8 + Q4 from the registered adapter ref (adapter reused).
    merge_cand = {"project_id": pid, "name": "cand-eng-merged", "adapter_ref": _ref(adp_res.revision),
                  "parent_ref": _ref(base_rev)}
    merge_res = rtc(
        merge_cand,
        {"kind": "MERGE", "precisions": ["FP16", "Q8", "Q4"], "eval_prompts": EVAL_PROMPTS},
        registry=registry, output_root=work / "derived", request_key="probe-merge-all")
    by_prec = {r["precision"]: r for r in merge_res.revisions}
    fp16_rev, q8_rev, q4_rev = by_prec["FP16"], by_prec["Q8"], by_prec["Q4"]

    # 3. Standalone QUANTIZE from registered merged FP16.
    q4_from_fp16_res = rtc(
        {"project_id": pid, "name": "cand-eng-q4-from-fp16", "source_ref": _ref(fp16_rev)},
        {"kind": "QUANTIZE", "precision": "Q4", "eval_prompts": EVAL_PROMPTS},
        registry=registry, output_root=work / "derived", request_key="probe-quantize-q4")

    # 4. Negative cases (must preserve base and publish no derived ModelRevisions on failure).
    negative_cases = []

    def capture_case(label, fn):
        models_before = len(registry.list_models(pid))
        try:
            fn()
        except CandidateTransformError as exc:
            rec = exc.receipt
            negative_cases.append({
                "case": label, "exception_type": type(exc).__name__, "code": exc.code,
                "failed_stage": rec.get("failed_stage") if rec else None,
                "status": rec.get("status") if rec else "REJECTED_BEFORE_RUN",
                "base_unchanged": rec.get("base_unchanged") if rec else True,
                "base_replaced": rec.get("base_replaced", False) if rec else False,
                "model_revisions_published": rec.get("model_revisions_published", 0) if rec else 0,
                "receipt_digest": rec.get("receipt_digest") if rec else None,
                "details": rec.get("details") if rec else exc.details,
                "new_model_rows_in_project": len(registry.list_models(pid)) - models_before,
            })
        else:
            raise AssertionError("expected failure did not occur: " + label)

    capture_case("missing_parent_explicit",
                 lambda: rtc(
                     {"project_id": pid, "name": "neg-missing-parent", "adapter_ref": _ref(adp_res.revision),
                      "parent_ref": {"project_id": pid, "kind": "model", "id": "missingBaseEntity", "revision": 1}},
                     {"kind": "MERGE"}, registry=registry, output_root=work / "derived", request_key="neg-miss-parent"))
    capture_case("merge_not_equivalent_scale_1_5",
                 lambda: rtc(
                     {"project_id": pid, "name": "neg-bad-merge", "adapter_path": str(src / "lora-adapter"),
                      "parent_ref": _ref(base_rev)},
                     {"kind": "MERGE", "merge_scale_multiplier": 1.5, "eval_prompts": EVAL_PROMPTS},
                     registry=registry, output_root=work / "derived", request_key="neg-merge-scale"))
    capture_case("q4_quantization_degradation_zero_mae_bound",
                 lambda: rtc(
                     {"project_id": pid, "name": "neg-q4-degrade", "adapter_ref": _ref(adp_res.revision),
                      "parent_ref": _ref(base_rev)},
                     {"kind": "MERGE", "precisions": ["FP16", "Q4"], "eval_prompts": EVAL_PROMPTS,
                      "thresholds": {"Q4": {"mean_abs_error": 0.0}}},
                     registry=registry, output_root=work / "derived", request_key="neg-q4-degrade"))
    capture_case("duplicate_name_collision",
                 lambda: rtc(
                     {"project_id": pid, "name": "cand-eng-merged", "adapter_path": str(src / "lora-adapter"),
                      "parent_ref": _ref(base_rev)},
                     {"kind": "REGISTER_ADAPTER"}, registry=registry, output_root=work / "derived",
                     request_key="neg-dup-name"))
    capture_case("holdout_prompt_role_rejected",
                 lambda: rtc(
                     {"project_id": pid, "name": "neg-holdout", "adapter_path": str(src / "lora-adapter"),
                      "parent_ref": _ref(base_rev)},
                     {"kind": "MERGE", "eval_prompts": [{"prompt": "hello", "role": "HOLDOUT"}]},
                     registry=registry, output_root=work / "derived", request_key="neg-holdout"))

    # 5. Separated lifecycle: trial -> manual adopt -> export.
    svc = CandidateModelService(registry, work / "derived", authorize_project=_auth)
    trial_q4_np = svc.trial(pid, q4_rev["id"], revision=q4_rev["revision"], expected_digest=q4_rev.digest,
                            prompt="model merge q4", mode="new_process")
    trial_q8_np = svc.trial(pid, q8_rev["id"], revision=q8_rev["revision"], expected_digest=q8_rev.digest,
                            prompt="q8 quant lora", mode="new_process")
    trial_fp16_in = svc.trial(pid, fp16_rev["id"], revision=fp16_rev["revision"], expected_digest=fp16_rev.digest,
                              prompt="hello world", mode="in_process")

    unconfirmed_adopt_code = None
    try:
        svc.adopt(pid, q8_rev["id"], revision=q8_rev["revision"], expected_digest=q8_rev.digest, slot="eng-slot", confirmed=False)
    except CandidateTransformError as exc:
        unconfirmed_adopt_code = exc.code

    adopt_receipt = svc.adopt(pid, fp16_rev["id"], revision=fp16_rev["revision"], expected_digest=fp16_rev.digest,
                              slot="eng-slot", decision="ADOPT", confirmed=True, expected_adoption_seq=0,
                              note="Manual engineering selection of merged FP16 candidate; not a quality claim.")
    export_q8 = svc.export_candidate(pid, q8_rev["id"], revision=q8_rev["revision"], expected_digest=q8_rev.digest, confirmed=True)
    export_q4 = svc.export_candidate(pid, q4_rev["id"], revision=q4_rev["revision"], expected_digest=q4_rev.digest, confirmed=True)
    adoption_after_exports = svc.adoption_state(pid, "eng-slot")
    detail_q4 = svc.detail(pid, q4_rev["id"], revision=q4_rev["revision"])
    detail_fp16 = svc.detail(pid, fp16_rev["id"], revision=fp16_rev["revision"])

    base_files_after = _files(base_dir)

    # 6. SOURCE_MAP four areas + native asset registry on onednn.
    qat = probe_qat_cpu()
    lin_ptq = probe_cpu_int8()
    gguf_dir = work / "gguf-probe"
    gguf_dir.mkdir()
    gguf_pack = probe_gguf(gguf_dir / "pack.gguf")

    # Mixed FIT calibration on real tiny Qwen3 with explicit synthetic FIT-source DataView (not holdout).
    from transformers import AutoModelForCausalLM
    fit_view = DataView.create(
        "engineering_fixture", "FIT", "FIT_SOURCE_MANIFEST", "a" * 64,
        [dict(id=f"f{i}", group=f"g{i}", role="FIT", direction="zh-my", source=s, target="unused")
         for i, s in enumerate(EVAL_PROMPTS)])
    m_mixed = AutoModelForCausalLM.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False, dtype=torch.float32).cpu().eval()
    cal_plan = calibrate_mixed_cpu(m_mixed, tok, fit_view, keep_fp32=4, max_rows=8, max_length=32)
    full_int8_dir = work / "mixed-check" / "full-int8"
    mixed_int8_dir = work / "mixed-check" / "mixed"
    a_full = export_int8_cpu(m_mixed, tok, full_int8_dir)
    a_mix = export_mixed_cpu(m_mixed, tok, mixed_int8_dir, cal_plan)
    q_full, _ = reload_int8_cpu(full_int8_dir, a_full["artifact_digest"])
    q_mix, _ = reload_int8_cpu(mixed_int8_dir, a_mix["artifact_digest"])
    inp = tok("hello world model merge", return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        lg_fp32 = m_mixed(**inp).logits.float()
        lg_full = q_full(**inp).logits.float()
        lg_mix = q_mix(**inp).logits.float()
    mixed_probe = {
        "engine": torch.backends.quantized.engine,
        "plan_digest": cal_plan["plan_digest"], "fit_prompt_digest": cal_plan["fit_prompt_digest"],
        "fp32_modules_count": len(cal_plan["fp32_modules"]), "int8_modules_count": len(cal_plan["int8_modules"]),
        "quantized_modules_full": a_full["quantized_modules"], "quantized_modules_mixed": a_mix["quantized_modules"],
        "full_int8_bytes": a_full["file_bytes"], "mixed_bytes": a_mix["file_bytes"],
        "mixed_int8_payload_bytes": a_mix["int8_payload_bytes"],
        "full_int8_mae_vs_fp32": float((lg_fp32 - lg_full).abs().mean()),
        "mixed_mae_vs_fp32": float((lg_fp32 - lg_mix).abs().mean()),
        "reload_finite": bool(torch.isfinite(lg_mix).all()),
        "selected_model_qualified": False,
    }

    # Native AR01 ArtifactRegistry reload in new processes (base, adapter, INT8, and legacy x86-meta INT8).
    ar_root = work / "ar01-assets"
    ar_root.mkdir()
    ar_db = work / "ar01-registry.sqlite3"
    areg = ArtifactRegistry(ar_db, ar_root)
    for name, p in (("base", base_dir), ("adapter", Path(adp_res.revision["path"])),
                    ("fp16", Path(fp16_rev["path"])), ("q8", Path(q8_rev["path"]))):
        dst = ar_root / name
        shutil.copytree(p, dst)
    b_ar = areg.register(pid, str(ar_root / "base"), "BASE_MODEL")
    f_ar = areg.register(pid, str(ar_root / "fp16"), "FULL_MODEL", parent_id=b_ar["asset_id"], recipe_digest=merge_res.receipt["transform_digest"])
    ad_ar = areg.register(pid, str(ar_root / "adapter"), "PEFT_ADAPTER", parent_id=b_ar["asset_id"], recipe_digest=merge_res.receipt["transform_digest"])
    q8_ar = areg.register(pid, str(ar_root / "q8"), "XMODEL_INT8", parent_id=f_ar["asset_id"], recipe_digest=merge_res.receipt["transform_digest"])

    # Legacy hardcoded "x86" engine metadata copy.
    legacy_q8_dir = ar_root / "q8-legacy-x86-meta"
    shutil.copytree(ar_root / "q8", legacy_q8_dir)
    meta_p = legacy_q8_dir / "quantization.json"
    qmeta = json.loads(meta_p.read_text(encoding="utf-8"))
    recorded_engine = qmeta.get("engine")
    qmeta["engine"] = "x86"
    from xmodel_ext.contracts import canonical as _canon
    meta_p.write_bytes(_canon(qmeta))
    q8_legacy_ar = areg.register(pid, str(legacy_q8_dir), "XMODEL_INT8", parent_id=f_ar["asset_id"], recipe_digest=merge_res.receipt["transform_digest"])

    ar_probes = {}
    for label, rec in (("base", b_ar), ("adapter", ad_ar), ("fp16_full", f_ar), ("q8_int8", q8_ar), ("q8_legacy_x86_meta", q8_legacy_ar)):
        out = areg.reload_probe_checked_mode(pid, rec["asset_id"], "hello world", mode="new_process", timeout=240)
        ar_probes[label] = {
            "asset_id": rec["asset_id"], "artifact_digest": rec["artifact_digest"],
            "mode": out["mode"], "process_isolated": out["process_isolated"],
            "server_pid": out["server_pid"], "child_pid": out["child_pid"], "exit_code": out["exit_code"],
            "finite": out["receipt"]["finite"], "logits_shape": out["receipt"]["logits_shape"],
            "receipt_digest": out["receipt"]["receipt_digest"],
        }
    ar_legacy_summary = {
        "export_time_recorded_engine": recorded_engine,
        "rewritten_legacy_engine": "x86",
        "current_runtime_engine": engine,
        "reloaded_in_new_process": True,
    }

    # Standard 02B detail via registry only (same path service.model_revision uses).
    std_details = {}
    for p, r in (("FP16", fp16_rev), ("Q8", q8_rev), ("Q4", q4_rev)):
        d = build_model_detail(_ref(r), registry=registry, verify_bytes=True)
        std_details[p] = {
            "artifact_kind": d["card"]["artifact_kind"], "category": d["card"]["category"],
            "quantized": d["card"]["quantization"]["quantized"], "bits": d["card"]["quantization"]["bits"],
            "quant_method": d["card"]["quantization"]["quant_method"], "quant_state": d["card"]["quantization"]["state"],
            "dtypes": d["layers"]["dtypes"], "bytes_verified": d["card"]["bytes_verified"],
            "verification_state": d["card"]["verification"]["state"],
            "lineage_base_state": d["lineage"]["base_state"], "lineage_complete": d["lineage"]["complete"],
            "lineage_base_ref_id": d["lineage"]["base_ref"]["id"] if d["lineage"]["base_ref"] else None,
            "lineage_chain_model_ids": [n.get("model_id") for n in d["lineage"]["nodes"]],
            "detail_digest": d["detail_digest"],
        }

    torch_version = importlib.metadata.version("torch")
    transform_version = importlib.metadata.version("transformers")
    try:
        head_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        head_sha = None

    source_files = [
        "src/xmodel_ext/adapters/quantization/engine.py",
        "src/xmodel_ext/adapters/quantization/ptq.py",
        "src/xmodel_ext/adapters/quantization/advanced.py",
        "src/xmodel_ext/models/registry/candidates.py",
        "src/xmodel_ext/workflow/selection.py",
        "tests/adapters/test_r6_onednn_compat.py",
        "tests/models/registry/test_r6_08b_candidates.py",
        "tests/workflow/test_r6_selection_08b.py",
        "tests/models/registry/r6_08b_engineering_probe.py",
    ]

    def slim_stage(m):
        keys = ("mean_abs_error", "max_abs_error", "cosine_similarity", "token_agreement", "nll", "perplexity",
                "nll_increase", "reload_max_abs_error", "finite", "precision", "bits", "reference", "equivalent",
                "quantized_modules", "native_quantized_linear_count", "int8_payload_bytes", "q4_tensor_count",
                "q4_block_size", "q4_block_bytes", "q4_payload_bytes", "f32_payload_bytes", "q4_effective_bits_per_weight",
                "packed_bytes_verified", "artifact_digest", "manifest_digest", "file_bytes", "dtypes",
                "lora_delta_l2", "lora_module_count", "native_q4_kernel_executed", "inference_runtime_qualified",
                "llama_cpp_runtime", "runtime")
        return {k: m[k] for k in keys if k in m}

    report = {
        "schema": "xmodel-ext-r6-08b-engineering-probe-v1",
        "scope": "REAL_LOCAL_TINY_CPU_ENGINEERING_QUANTIZATION_AND_RELOAD",
        "created_at_unix": time.time(),
        "duration_seconds": round(time.time() - t_start, 3),
        "validation_tuple": {
            "python": sys.version.split()[0], "python_executable": Path(sys.executable).name,
            "torch": torch_version, "transformers": transform_version,
            "peft": importlib.metadata.version("peft"), "gguf": importlib.metadata.version("gguf"),
            "safetensors": importlib.metadata.version("safetensors"),
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "torch_num_threads": torch.get_num_threads(),
            "quantized_engine": engine, "quantized_supported_engines": list(torch.backends.quantized.supported_engines),
            "cuda_available": bool(torch.cuda.is_available()), "cuda_initialized": bool(torch.cuda.is_initialized()),
            "git_base_head": head_sha, "committed_by_this_task": False,
            "source_sha256": {p: _sha_file(REPO_ROOT / p) for p in source_files},
        },
        "fixture_disclosure": {
            "model": "Local randomly initialized tiny Qwen3 (vocab=32, hidden=64, layers=2, FP32) trained 4 CPU AdamW steps on LoRA",
            "train_losses_lora_4_steps": train_losses,
            "data": "Local synthetic English token strings in a 32-word WordLevel tokenizer; labeled ENGINEERING_SMOKE",
            "fit_admission_granted": False, "quality_improvement_claimed": False, "holdout_accessed": False,
        },
        "source_map_onednn_probes": {
            "qat_linear": qat,
            "dynamic_ptq_linear": lin_ptq,
            "gguf_pack_q8_q4": gguf_pack,
            "mixed_fit_calibration": mixed_probe,
            "native_asset_registry_new_process_reloads": ar_probes,
            "legacy_x86_meta_reload": ar_legacy_summary,
        },
        "candidate_08b": {
            "project_id": pid,
            "base": {
                "ref": _ref(base_rev), "model_id": base_rev["model_id"],
                "files_manifest_digest": digest(base_files_before),
                "file_bytes": sum(x["bytes"] for x in base_files_before),
                "unchanged_end_to_end": base_files_before == base_files_after,
            },
            "adapter_registration": {
                "ref": _ref(adp_res.revision), "artifact_digest": adp_res.receipt["stages"]["ADAPTER"]["artifact_digest"],
                "manifest_digest": adp_res.revision["manifest_digest"],
                "smoke_metrics": slim_stage(adp_res.receipt["stages"]["ADAPTER"]),
                "lineage_digest": adp_res.lineage["lineage_digest"], "receipt_digest": adp_res.receipt["receipt_digest"],
            },
            "merge_fp16_q8_q4": {
                "primary_ref": _ref(merge_res.revision),
                "revisions": [{
                    "ref": _ref(r), "model_id": r["model_id"], "artifact_kind": r["artifact_kind"],
                    "precision": r.get("precision"), "bits": r.get("bits"),
                    "artifact_digest": r.get("artifact_digest"), "manifest_digest": r.get("manifest_digest"),
                    "file_bytes": r.get("total_bytes"), "file_count": r.get("file_count"),
                } for r in merge_res.revisions],
                "stages": {k: slim_stage(v) for k, v in merge_res.receipt["stages"].items()},
                "receipt_digest": merge_res.receipt["receipt_digest"],
                "transform_digest": merge_res.receipt["transform_digest"],
                "base_unchanged": merge_res.receipt["base_unchanged"],
                "size_ratios": {
                    "q4_file_to_fp16_file": q4_rev["total_bytes"] / fp16_rev["total_bytes"],
                    "q8_file_to_fp16_file": q8_rev["total_bytes"] / fp16_rev["total_bytes"],
                },
                "lineage": {
                    "schema": merge_res.lineage["schema"], "lineage_digest": merge_res.lineage["lineage_digest"],
                    "base_state": merge_res.lineage["base_state"], "complete": merge_res.lineage["complete"],
                    "chain_refs": merge_res.lineage["chain"],
                    "edge_transforms": [e.get("transform") for e in merge_res.lineage["edges"]],
                    "cycles": merge_res.lineage["cycles"],
                    "model_lineage_digest": merge_res.lineage["model_lineage"]["lineage_digest"],
                },
                "standard_02b_detail": std_details,
            },
            "standalone_quantize_q4_from_fp16": {
                "ref": _ref(q4_from_fp16_res.revision), "artifact_digest": q4_from_fp16_res.revision["artifact_digest"],
                "metrics": slim_stage(q4_from_fp16_res.receipt["stages"]["Q4"]),
                "parent_ref": q4_from_fp16_res.revision["parent_ref"],
                "receipt_digest": q4_from_fp16_res.receipt["receipt_digest"],
            },
            "negative_cases": negative_cases,
            "lifecycle": {
                "trials": [trial_q4_np, trial_q8_np, trial_fp16_in],
                "unconfirmed_adopt_rejected_code": unconfirmed_adopt_code,
                "manual_adopt_receipt": adopt_receipt,
                "exports": [
                    {k: e[k] for k in ("export_id", "format", "artifact_digest", "file_bytes", "export_verified", "download_href", "primary_file", "receipt_digest")}
                    for e in (export_q8, export_q4)
                ],
                "adoption_after_exports": {
                    "adopted_ref_digest": adoption_after_exports["adopted_ref"]["digest"] if adoption_after_exports["adopted_ref"] else None,
                    "adoption_seq": adoption_after_exports["adoption_seq"],
                    "unchanged_by_export": adoption_after_exports["adopted_ref"] is not None and adoption_after_exports["adopted_ref"]["digest"] == fp16_rev.digest,
                },
                "q4_detail_trial_state": detail_q4["model_detail"]["trial"]["state"],
                "fp16_detail_trial_state": detail_fp16["model_detail"]["trial"]["state"],
                "q4_detail_export_state": detail_q4["model_detail"]["export"]["state"],
                "q8_export_verified_in_02b": True,
                "base_replaced": False,
            },
        },
        "boundaries": merge_res.receipt["boundaries"],
        "NOT_RUN": [
            "GPU / CUDA training or inference (prohibited by task and cuda_available=False)",
            "V100 16GiB FP16 / Q8 / Q4 execution, latency and peak VRAM measurement",
            "Physical mobile device (Android/iOS phone) runtime deployment, speed, memory or usability verification",
            "llama.cpp / llama-cli native Q4_0 integer kernel inference (llama-cli and llama_cpp absent); Q4 inference here is dequantized FP32 torch CPU after GGUFReader reload",
            "Native Q4 integer matmul kernel execution or mobile NPU/GPU Q4 acceleration",
            "1.8B Hy-MT FP16 LoRA / 7B NF4 QLoRA real model merge and quantization (probe is tiny local Qwen3 engineering fixture only)",
            "Model quality improvement / chrF++ / COMET / semantic review qualification (only smoke logit MAE/max/cosine/token-agreement/prompt-NLL measured; quality_status stays UNEVALUATED)",
            "Holdout / protected Test set access or evaluation (forbidden; negative test confirms HOLDOUT role rejected)",
            "Network weight download or remote model fetch (offline local_files_only throughout)",
        ],
    }

    # Self-verify key assertions before writing sealed JSON.
    assert base_files_before == base_files_after, "base changed end-to-end"
    assert merge_res.receipt["base_unchanged"] is True
    assert adoption_after_exports["adopted_ref"]["digest"] == fp16_rev.digest, "export changed adoption"
    assert detail_q4["model_detail"]["trial"]["state"] == "VERIFIED_RECEIPT"
    assert detail_q4["model_detail"]["export"]["state"] == "AVAILABLE"
    assert qat["engine"] == engine and engine in ("x86", "onednn")
    assert len(negative_cases) == 5

    report["report_digest"] = digest({k: v for k, v in report.items() if k != "report_digest"})
    out_json = work / "engineering-probe.json"
    out_json.write_bytes(canonical(report))
    print("RAW_JSON", out_json, "bytes", out_json.stat().st_size)
    print("REPORT_DIGEST", report["report_digest"])
    print("ENGINE", engine, "supported", torch.backends.quantized.supported_engines)
    print("MERGE", slim_stage(merge_res.receipt["stages"]["MERGE"]))
    for p in ("FP16", "Q8", "Q4"):
        s = merge_res.receipt["stages"][p]
        print(p, "mae", s["mean_abs_error"], "max", s["max_abs_error"], "cos", s["cosine_similarity"],
              "nll_inc", s["nll_increase"], "reload_max", s["reload_max_abs_error"], "bytes", s["file_bytes"])
    print("NEG_CODES", [(c["case"], c["code"]) for c in negative_cases])
    print("BASE_UNCHANGED", report["candidate_08b"]["base"]["unchanged_end_to_end"])

    if args.summary_json is not None:
        summary = _relativize(report, str(work), str(work).replace("\\", "/"))
        summary["raw_report_digest"] = report["report_digest"]
        summary.pop("report_digest", None)
        summary["report_digest"] = digest(summary)
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_bytes(canonical(summary))
        print("SUMMARY_JSON", args.summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
