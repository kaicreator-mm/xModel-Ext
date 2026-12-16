"""ST01.1 teacher output discovery. Probe evidence is not execution admission."""
from hashlib import sha256
from importlib import metadata, util
import json


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def backend_inventory():
    result = {}
    for name in ("torch", "transformers", "trl", "peft", "tokenizers"):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        result[name] = {"version": version, "discoverable": util.find_spec(name) is not None}
    return {"packages": result, "scope": "DISCOVERY_ONLY", "runnable": False}


def hosted_teacher_capabilities(route):
    if route not in ("deepseek-chat-v1", "other_hosted"):
        raise ValueError("unknown hosted route")
    deepseek = route == "deepseek-chat-v1"
    return {"route": route, "responses": "DECLARED_NOT_WITNESSED" if deepseek else "UNKNOWN",
            "logits": "UNSUPPORTED_BY_ADAPTER" if deepseek else "UNKNOWN",
            "hidden_states": "UNSUPPORTED_BY_ADAPTER" if deepseek else "UNKNOWN",
            "verified_explanations": "REQUIRES_INDEPENDENT_VERIFIER",
            "runnable": False, "training_authorized": False}


def probe_local_teacher(model, input_ids, *, teacher_tokenizer_digest, student_tokenizer_digest,
                        teacher_subject_digest, route_digest):
    """One bounded CPU forward on caller-owned loaded causal model, using synthetic IDs.

    The service must authenticate model/tokenizer/route identities before use in a
    Recipe. No tensors or token IDs are returned, no FIT data or weights acquired.
    Exact tokenizer identity is conservative; vocabulary-size equality is insufficient.
    """
    import torch
    for value in (teacher_tokenizer_digest, student_tokenizer_digest, teacher_subject_digest, route_digest):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("invalid identity digest")
    if (not isinstance(input_ids, torch.Tensor) or input_ids.device.type != "cpu"
            or input_ids.dtype != torch.long or input_ids.ndim != 2
            or input_ids.shape[0] != 1 or not 1 <= input_ids.shape[1] <= 16):
        raise ValueError("bounded CPU token fixture required")
    if int(input_ids.min()) < 0:
        raise ValueError("negative token id")
    params = list(model.parameters())
    if not params or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in params):
        raise ValueError("CPU FP32 model required")
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        raise ValueError("causal teacher probe only")
    modules = [(m, m.training) for m in model.modules()]
    body = {"scope": "NATIVE_TENSOR_PROBE_ONLY", "teacher_subject_digest": teacher_subject_digest,
            "route_digest": route_digest, "fixture_digest": _digest(input_ids.tolist()),
            "teacher_tokenizer_digest": teacher_tokenizer_digest,
            "student_tokenizer_digest": student_tokenizer_digest,
            "tokenizer_identity_equal": teacher_tokenizer_digest == student_tokenizer_digest,
            "responses": "NOT_RUN", "verified_explanations": "NOT_RUN", "logits": "NOT_RUN",
            "hidden_states": "NOT_RUN", "torch_version": str(torch.__version__),
            "runnable": False, "training_authorized": False, "fit_admission": False}
    try:
        model.eval()
        with torch.inference_mode():
            output = model(input_ids=input_ids, output_hidden_states=True, return_dict=True)
        logits = getattr(output, "logits", None)
        if (isinstance(logits, torch.Tensor) and logits.ndim == 3
                and tuple(logits.shape[:2]) == tuple(input_ids.shape)
                and logits.shape[-1] > int(input_ids.max()) and torch.isfinite(logits).all().item()):
            body.update(logits="FINITE_FORWARD_OBSERVED", logits_shape=list(logits.shape))
        else:
            body["logits"] = "INVALID_OR_UNAVAILABLE"
        hidden = getattr(output, "hidden_states", None)
        if isinstance(hidden, (tuple, list)) and hidden:
            last = hidden[-1]
            if (isinstance(last, torch.Tensor) and last.ndim == 3
                    and tuple(last.shape[:2]) == tuple(input_ids.shape) and last.shape[-1] > 0
                    and torch.isfinite(last).all().item()):
                body.update(hidden_states="FINITE_LAST_LAYER_OBSERVED", hidden_shape=list(last.shape))
            else:
                body["hidden_states"] = "INVALID_OR_UNAVAILABLE"
        else:
            body["hidden_states"] = "INVALID_OR_UNAVAILABLE"
    except (RuntimeError, TypeError, ValueError, IndexError, AttributeError) as exc:
        body.update(logits="PROBE_FAILED", hidden_states="PROBE_FAILED", error=type(exc).__name__)
    finally:
        for module, training in modules:
            module.training = training
    body["token_kd_candidate"] = (body["logits"] == "FINITE_FORWARD_OBSERVED"
                                  and body["tokenizer_identity_equal"])
    return {**body, "evidence_digest": _digest(body)}
def probe_sealed_fit_teacher(teacher_root, student_root, *, teacher_registry_digest,
                             student_registry_digest, prompts, expected_prompt_digest, row_id):
    """Explicit local CPU probe with existing model seals and immutable FIT prompt view.

    The caller supplies the trusted registry/view identities from the application
    service. This is an engineering probe, not a public execution endpoint.
    Load teacher and student sequentially; never expose raw text, IDs or tensors.
    """
    import torch
    from ..contracts import digest, model_subject_digest, require
    from ..data.inventory import DataView
    from ..models.selection.local_runtime import seal_local, verify_seal, loaded_cpu

    require(isinstance(prompts, DataView) and prompts.manifest.role == "FIT"
            and prompts.manifest.view == "FIT_PROMPTS_ONLY", "FIT prompts-only view required")
    require(prompts.manifest.manifest_digest == expected_prompt_digest, "prompt manifest mismatch")
    rows = prompts.rows
    require(len({row["id"] for row in rows}) == len(rows), "duplicate prompt identities")
    matches = [row for row in rows if row["id"] == row_id]
    require(len(matches) == 1, "selected FIT row not found")
    text = matches[0]["source"]
    require(isinstance(text, str) and 0 < len(text.strip()) <= 512
            and len(text.encode("utf-8")) <= 2048, "bounded FIT prompt required")

    teacher_seal = seal_local(teacher_root, "teacher", expected_registry_digest=teacher_registry_digest)
    student_seal = seal_local(student_root, "student", expected_registry_digest=student_registry_digest)
    teacher_ref = verify_seal(teacher_root, teacher_seal)
    student_ref = verify_seal(student_root, student_seal)
    with loaded_cpu(teacher_root, teacher_seal) as teacher:
        require(teacher.identity == teacher_ref, "teacher identity mismatch")
        ids = teacher.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        witness = probe_local_teacher(
            teacher.model, ids, teacher_tokenizer_digest=teacher_ref.tokenizer_digest,
            student_tokenizer_digest=student_ref.tokenizer_digest,
            teacher_subject_digest=model_subject_digest(teacher_ref),
            route_digest=teacher.route_digest)
        teacher_route = teacher.route_digest

    student_route = None
    student_vocab = None
    aligned = False
    state = "TOKENIZER_IDENTITY_MISMATCH"
    if witness["tokenizer_identity_equal"]:
        state = "TEACHER_FORWARD_UNAVAILABLE"
        if witness["logits"] == "FINITE_FORWARD_OBSERVED":
            with loaded_cpu(student_root, student_seal) as student:
                require(student.identity == student_ref, "student identity mismatch")
                student_route = student.route_digest
                student_ids = student.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
                require(not getattr(student.model.config, "is_encoder_decoder", False),
                        "causal student probe only")
                if not torch.equal(ids, student_ids):
                    state = "TOKENIZATION_MISMATCH"
                else:
                    with torch.inference_mode():
                        student_logits = student.model(input_ids=student_ids, return_dict=True).logits
                    student_vocab = int(student_logits.shape[-1]) if student_logits.ndim == 3 else None
                    aligned = (list(student_logits.shape) == witness["logits_shape"]
                               and torch.isfinite(student_logits).all().item())
                    state = "ALIGNED_FORWARD_OBSERVED" if aligned else "STUDENT_LOGITS_INCOMPATIBLE"
    body = {"scope": "SEALED_LOCAL_FIT_PROBE_ONLY", "state": state,
            "teacher_subject_digest": model_subject_digest(teacher_ref),
            "student_subject_digest": model_subject_digest(student_ref),
            "teacher_seal_digest": teacher_seal["seal_digest"],
            "student_seal_digest": student_seal["seal_digest"],
            "teacher_route_digest": teacher_route, "student_route_digest": student_route,
            "fit_prompt_manifest_digest": prompts.manifest.manifest_digest,
            "fit_source_manifest_digest": prompts.source_digest,
            "row_identity_digest": digest({"id": row_id, "manifest": expected_prompt_digest}),
            "teacher_witness": witness, "student_vocab": student_vocab,
            "token_kd_candidate": bool(aligned), "runnable": False,
            "training_authorized": False, "fit_admission": False}
    return {**body, "evidence_digest": digest(body)}

