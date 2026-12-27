"""R6 delta P1-02: real default DAG handlers for the template capabilities.

Every handler here performs real work: live admission verification against the dataset
registry, real generation with chrF++ scoring, real optimizer steps through the 06C
native HF loop (with reload / checkpoint verification), rule-based selection on top of
the P1-03 attribution record, and real adapter registration + merge (+ quantization when
the architecture supports it) through the candidate model service. Nothing returns a
fixed success: a handler either produces evidence from the artifacts it touched or
raises ``HandlerError`` with a machine-readable code.

Resolution rules (kept identical for all handlers):

- Model / dataset / protocol come from the plan-bound node inputs (``ctx.inputs``) and
  from the plan graph's bound slots; upstream artifacts come from ``ctx.upstream``.
  Caller-supplied paths are never trusted: registered model bytes are re-verified and
  adapter directories must live inside the run directory.
- Privileged options (``allow_cpu_fixture`` / ``approve_gpu`` / ``queue_idle_probe`` /
  ``fit_credentials`` / ``fit_rows`` / ``device`` / budgets) come only from server-owned
  bindings, exactly like ``native_hf.train``.
- Arm data composition is handler policy keyed by node ``scope`` (overridable through the
  server-owned ``arm_policy`` binding); the engine itself knows nothing about arms.
"""
import json
import os
import time
from pathlib import Path

from ..adapters.training.native_hf import _tokenizer_obj_digest
from ..contracts import ModelRef, canonical, digest, loads
from ..contracts.identity import EvaluationProtocol

HANDLER_OUTPUT_SCHEMA = "xmodel.r6.handler-output.v1"
ADMISSION_RECEIPT_SCHEMA = "xmodel.r6.admission-receipt.v1"
SMOKE_RECEIPT_SCHEMA = "xmodel.r6.smoke-receipt.v1"
EVIDENCE_CPU_FIXTURE = "CPU_FIXTURE"
EVIDENCE_CUDA = "CUDA_DEVICE_RUN"

EXECUTION_HANDLER_NAMES = (
    "data.admit_fit", "model.batch_equivalence", "evaluation.score_candidates",
    "model.reload_smoke", "training.j_continue", "selection.winner", "model.merge_quantize",
)

# Frozen R41 arm composition by node scope (mobile share of the per-direction draws).
DEFAULT_ARM_POLICY = {
    "matched_history_control": {"mobile_fraction": 0.0},
    "matched_mobile_mix": {"mobile_fraction": 0.25},
    "conditional_dose": {"mobile_fraction": 0.5},
}
_MOBILE_MARKERS = ("mobile", "mobile_app", "mobile-domain", "mobile_app_domain")
_SERVER_PASSTHRU = ("allow_cpu_fixture", "approve_gpu", "queue_idle_probe", "queue_id",
                   "queue_probe_max_age_seconds", "adapter_dir", "resume_from", "start_ref",
                   "expected_base_digest", "zero_update", "adapter_mode", "device_uuid", "job_id",
                   "owner", "capability_snapshot", "snapshot_steps", "snapshot_every",
                   "stop_after_steps", "max_repeats_per_row", "stratum_key", "namespace",
                   "max_engineering_steps", "device")


class HandlerError(RuntimeError):
    """Real-handler failure with a machine-readable code (recorded on the task)."""

    def __init__(self, code, message, **detail):
        self.code = str(code)
        self.detail = detail
        super().__init__(self.code + ": " + str(message))


def _g(ctx, name, default=None):
    return ctx.get(name, default) if isinstance(ctx, dict) else getattr(ctx, name, default)


def _is_mobile(row):
    """Mobile rows are the rows of views bound with a mobile domain (plan-bound ViewRef.domain)."""
    for key in ("stratum", "domain", "subset"):
        v = row.get(key)
        if isinstance(v, str) and v.strip().lower() in _MOBILE_MARKERS:
            return True
    return bool(row.get("mobile") is True)


class _Rt:
    """Per-invocation runtime: project, paths, plan slots and server bindings."""

    def __init__(self, service, store, bindings, ctx):
        self.service = service
        self.store = store
        self.b = dict(bindings or {})
        self.run_id = _g(ctx, "run_id")
        self.task_id = _g(ctx, "task_id")
        self.attempt = int(_g(ctx, "attempt", 1) or 1)
        self.run_dir = Path(_g(ctx, "run_dir")).resolve()
        self.inputs = dict(_g(ctx, "inputs", {}) or {})
        self.params = dict(_g(ctx, "parameters", {}) or {})
        self.upstream = dict(_g(ctx, "upstream", {}) or {})
        self.node = dict(_g(ctx, "node", {}) or {})
        self.check = _g(ctx, "check")
        self.dag = store.dag_run(self.run_id) if store is not None and self.run_id else None
        self.project_id = self.b.get("project_id") or (self.dag or {}).get("project_id")
        if not self.project_id:
            raise HandlerError("PROJECT_REQUIRED", "handler needs the run's project id")
        self.out_dir = self.run_dir / "handlers" / str(self.task_id) / ("attempt-%d" % self.attempt)

    def pause(self):
        if callable(self.check):
            self.check()

    def up(self, parent):
        o = self.upstream.get(parent) or {}
        return o if str(o.get("status", "")).upper() == "SUCCEEDED" else None

    def slot(self, name):
        """Plan-bound slot value (``graph.slots``), or a server-owned binding of the same name."""
        graph = (self.dag or {}).get("graph") or {}
        s = (graph.get("slots") or {}).get(name) or {}
        if s.get("bound") and s.get("value") is not None:
            return s["value"]
        return self.b.get("slot_" + name)

    def resolve_input(self, ref):
        """``input.x`` -> bound input; ``P.port`` -> upstream output (None when absent/skipped)."""
        if isinstance(ref, list):
            return [x for x in (self.resolve_input(r) for r in ref) if x is not None]
        if not isinstance(ref, str) or "." not in ref:
            return ref if isinstance(ref, dict) else None
        if ref.startswith("input."):
            return self.inputs.get(ref[6:])
        parent, port = ref.split(".", 1)
        o = self.up(parent)
        return (o.get("outputs") or {}).get(port) if o else None

    def input_or_slot(self, port, slot=None):
        """Node input value: bound slot value, upstream artifact (``P.port``) or the plan slot."""
        v = self.inputs.get(port)
        if isinstance(v, str):
            v = self.resolve_input(v)
        if v is not None:
            return v
        ref = (self.node.get("input_refs") or {}).get(port)
        if isinstance(ref, str):
            resolved = self.resolve_input(ref)
            if resolved is not None:
                return resolved
        return self.slot(slot or port)

    def write(self, name, body):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        raw = canonical(body)
        path = self.out_dir / name
        with path.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        return {"path": path.relative_to(self.run_dir).as_posix(), "sha256": digest(body),
                "bytes": len(raw)}

    def read_artifact(self, handle):
        path = (self.run_dir / str(handle["path"])).resolve()
        if not path.is_relative_to(self.run_dir) or not path.is_file():
            raise HandlerError("ARTIFACT_MISSING", "run artifact missing: " + str(handle["path"]))
        body = loads(path.read_bytes())
        if digest(body) != handle["sha256"]:
            raise HandlerError("ARTIFACT_CHANGED", "run artifact digest mismatch")
        return body

    def fit_credential(self, view_ref):
        fc = self.b.get("fit_credentials")
        if fc is None:
            fc = self.service.__dict__.get("_request_fit_credentials")
        if callable(fc):
            return fc(view_ref)
        if isinstance(fc, dict):
            return (fc.get(view_ref.get("digest")) or fc.get(view_ref.get("direction")) or
                    fc.get("default"))
        return None


# ---------------------------------------------------------------------------
# Model / dataset / protocol resolution
# ---------------------------------------------------------------------------

def _model_root(rt, value):
    """Registered base model directory with bytes re-verified against the registry record."""
    if not isinstance(value, dict):
        raise HandlerError("MODEL_INPUT_REQUIRED", "bound ModelRef required")
    ref = value.get("model_ref") or value.get("ref") or {}
    model_id = value.get("model_id") or ref.get("id")
    reg = rt.service._model_import_registry()
    try:
        verified = reg.verify_model(rt.project_id, model_id, ref.get("revision"))
    except KeyError as exc:
        raise HandlerError("MODEL_NOT_REGISTERED", "model revision not registered: " + str(model_id)) from exc
    if not verified["ok"]:
        raise HandlerError("MODEL_BYTES_UNVERIFIED", "registered model bytes changed or missing",
                           issues=verified["issues"])
    record = verified["model"]
    # Registry revisions carry the file-manifest digest at the top level (imports and derived
    # models alike); the service-level card nests the same value under ``identity``.
    ident = record.get("manifest_digest") or (record.get("identity") or {}).get("manifest_digest")
    expected = value.get("content_digest")
    if expected and ident and expected != ident:
        raise HandlerError("MODEL_IDENTITY_MISMATCH", "bound model digest differs from the registered revision")
    return Path(record["path"]), ident or expected, record, {"project_id": rt.project_id, "kind": "model",
                                                             "id": record.get("id"), "revision": record.get("revision"),
                                                             "digest": record.get("digest")}


def _adapter_dir(rt, model_value):
    path = Path(str(model_value["adapter_path"])).resolve()
    if not path.is_relative_to(rt.run_dir) or not path.is_dir():
        raise HandlerError("ADAPTER_DIR_INVALID", "adapter directory must be inside the run directory")
    from ..adapters.training import _files
    actual = digest(_files(path))
    if actual != model_value.get("artifact_digest"):
        raise HandlerError("ADAPTER_CHANGED", "adapter bytes differ from the training artifact digest")
    return path


def _load_model(rt, model_value):
    """Load base (+ optional adapter) on CPU with local files only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    is_adapter = isinstance(model_value, dict) and model_value.get("kind") == "adapter"
    base_value = model_value
    if is_adapter:
        base_value = model_value.get("base")
        if isinstance(base_value, dict) and "model_ref" not in base_value and "ref" not in base_value and                 {"project_id", "kind", "id", "revision", "digest"} <= set(base_value):
            base_value = {"model_ref": dict(base_value)}
        if not isinstance(base_value, dict):
            raise HandlerError("BASE_MODEL_REQUIRED", "adapter value lacks its base model reference")
    root, ident, _record, ref = _model_root(rt, base_value)
    try:
        tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True,
                                                     trust_remote_code=False, dtype=torch.float32)
    except Exception as exc:
        raise HandlerError("MODEL_LOAD_FAILED", type(exc).__name__ + ": " + str(exc)[:200]) from exc
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    adapter_digest = None
    if is_adapter:
        from peft import PeftModel
        adapter_dir = _adapter_dir(rt, model_value)
        try:
            model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        except Exception as exc:
            raise HandlerError("ADAPTER_LOAD_FAILED", type(exc).__name__ + ": " + str(exc)[:200]) from exc
        adapter_digest = model_value.get("artifact_digest")
    model.eval()
    model_id = str(base_value.get("model_id") or ref["id"])
    content_digest = adapter_digest or ident
    identity = ModelRef(model_id[:120], content_digest, _tokenizer_obj_digest(tok), "student")
    return {"model": model, "tok": tok, "root": root, "identity": identity, "base_ref": ref,
            "adapter": bool(is_adapter), "adapter_digest": adapter_digest}


def _view_refs(value):
    if not isinstance(value, dict):
        return []
    refs = list(value.get("view_refs") or [])
    if value.get("view_ref") and value["view_ref"] not in refs:
        refs.insert(0, value["view_ref"])
    return [v for v in refs if isinstance(v, dict)]


def _dataset_registry(rt):
    """Project dataset registry; a worker process binds the startup verifier from the
    startup environment exactly like the 06C training path (never from request values)."""
    reg = rt.service._dataset_registry(rt.project_id)
    if getattr(reg, "_admission_verifier", None) is None:
        from ..data.typed_registry import load_startup_training_admission_from_env
        from ..contracts.legacy import ContractError
        try:
            load_startup_training_admission_from_env(reg)
        except ContractError:
            pass  # not configured at startup: FIT entry fails closed later (FIT_VERIFIER_NOT_CONFIGURED)
    return reg


def _view_rows(rt, value, *, role):
    """Rows of a bound dataset view. FIT is loaded only through the training-entry admission."""
    reg = _dataset_registry(rt)
    refs = _view_refs(value)
    if not refs:
        raise HandlerError("DATASET_VIEW_REQUIRED", "bound dataset carries no view references")
    rows, parts, namespaces, admissions = [], [], set(), []
    for vr in refs:
        rt.pause()
        if role == "FIT":
            try:
                loaded = reg.load_multilingual_for_training(rt.project_id, vr, credential=rt.fit_credential(vr))
            except Exception as exc:
                reasons = list(getattr(getattr(exc, "admission", None), "reasons", None) or [])
                raise HandlerError("FIT_NOT_ADMITTED", "FIT view refused at training entry: " + str(exc)[:200],
                                   reasons=reasons, view_digest=vr.get("digest")) from exc
            part = [{**r, "stratum": str(vr.get("domain") or "history")} for r in loaded["rows"]]
            namespace = loaded["asset"].namespace
            admissions.append(loaded["admission"])
        else:
            try:
                manifest = reg.get_view_manifest(rt.project_id, vr)
                asset = reg._ml_load_fit_asset(manifest)
            except Exception as exc:
                raise HandlerError("DATASET_VIEW_UNAVAILABLE", "evaluation view cannot be loaded: " +
                                   type(exc).__name__ + ": " + str(exc)[:160]) from exc
            part, namespace = list(asset.rows), asset.namespace
        rows.extend(part)
        parts.append(digest(part))
        namespaces.add(namespace)
    if not rows:
        raise HandlerError("DATASET_EMPTY", "bound view has no rows")
    norm = [{**r, "role": role, "group": str(r.get("group") or (r.get("ancestor_families") or [r["id"]])[0])}
            for r in rows]
    for r in norm:
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("id", "direction", "source", "target")):
            raise HandlerError("DATASET_ROW_INVALID", "view rows need non-empty id/direction/source/target")
    namespace = sorted(namespaces)[0]
    return norm, digest({"views": parts}), namespace, admissions


def _normalize_eval_rows(raw, *, role="DEV_SELECTION"):
    rows = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise HandlerError("EVAL_ROW_INVALID", "evaluation row %d is not an object" % i)
        rows.append({**r, "role": role,
                     "group": str(r.get("group") or (r.get("ancestor_families") or ["f%d" % (i // 2)])[0]),
                     "id": str(r.get("id") or "eval-%d" % i)})
    if not rows:
        raise HandlerError("EVAL_ROWS_EMPTY", "no evaluation rows")
    for r in rows:
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("id", "direction", "source", "target")):
            raise HandlerError("EVAL_ROW_INVALID", "evaluation rows need non-empty id/direction/source/target")
    if len({r["id"] for r in rows}) != len(rows):
        raise HandlerError("EVAL_ROW_INVALID", "duplicate evaluation row ids")
    return rows


def _eval_rows(rt, value):
    """DEV_SELECTION rows for real generation + scoring.

    DEV_SELECTION is a protected role: the registry stores commitments only and this
    handler never reads a protected body. Rows therefore come from a server-owned
    provider (production isolation flow) or explicit engineering rows (fixtures), or
    from a stored non-protected view. The source is recorded on every report.
    """
    provider = rt.b.get("eval_rows_provider")
    if callable(provider):
        try:
            rows = _normalize_eval_rows(list(provider(value) or []))
        except HandlerError:
            raise
        except Exception as exc:
            raise HandlerError("EVAL_ROWS_PROVIDER_FAILED", type(exc).__name__ + ": " + str(exc)[:200]) from exc
        return rows, "SERVER_PROVIDER"
    raw = rt.b.get("eval_rows")
    if isinstance(raw, list) and raw:
        return _normalize_eval_rows(raw), "SERVER_OWNED_ENGINEERING_ROWS"
    path = rt.b.get("eval_rows_file")
    if isinstance(path, str) and path.strip():
        resolved = Path(rt.service.asset(path))
        if not resolved.is_file():
            raise HandlerError("EVAL_ROWS_FILE_MISSING", "eval_rows_file not found inside approved roots")
        lines = [x for x in resolved.read_text(encoding="utf-8").splitlines() if x.strip()]
        return _normalize_eval_rows([loads(x) for x in lines]), "SERVER_OWNED_ENGINEERING_ROWS_FILE"
    refs = [v for v in _view_refs(value)]
    if refs and all(str(v.get("role", "DEV_SELECTION")) != "DEV_SELECTION" for v in refs):
        rows, _digest, _ns, _ = _view_rows(rt, value, role="DEV_SELECTION")
        return rows, "STORED_VIEW"
    raise HandlerError("EVAL_ROWS_REQUIRED",
                       "DEV_SELECTION is a protected role (body never read by handlers): supply evaluation rows "
                       "through a server-owned eval_rows_provider (isolation flow) or engineering eval_rows/eval_rows_file")


def _dev_view(rt, value):
    from ..data.inventory import DataView
    rows, source = _eval_rows(rt, value)
    namespace = "application"
    refs = _view_refs(value)
    if refs and isinstance(refs[0].get("namespace"), str):
        namespace = refs[0]["namespace"]
    view = DataView.create(namespace, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", digest({"rows": rows}), rows)
    return view, source


def _fit_rows(rt, value):
    """FIT rows for a training consumer: server-owned engineering rows or admitted live rows."""
    server_rows = rt.b.get("fit_rows")
    if isinstance(server_rows, list) and server_rows:
        from ..adapters.training.native_hf import _validate_fit_rows
        return _validate_fit_rows(server_rows, fixture=True), {"source": "SERVER_OWNED_ENGINEERING_ROWS",
                                                                  "evidence_scope": EVIDENCE_CPU_FIXTURE}
    rows, source_digest, _ns, admissions = _view_rows(rt, value, role="FIT")
    return rows, {"source": "LIVE_ADMITTED_FIT", "rows_digest": source_digest, "admissions": admissions,
                  "evidence_scope": EVIDENCE_CUDA}


# ---------------------------------------------------------------------------
# Real generation + chrF++ scoring
# ---------------------------------------------------------------------------

def _versions():
    from importlib.metadata import version, PackageNotFoundError
    out = {}
    for name in ("torch", "transformers", "peft", "sacrebleu"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _renderer(tok):
    template = getattr(tok, "chat_template", None)
    if template:
        def render(row):
            try:
                text = tok.apply_chat_template([{"role": "user", "content": row["source"]}],
                                               tokenize=False, add_generation_prompt=True)
                if isinstance(text, str) and text.strip():
                    return text
            except Exception:
                pass
            return row["source"] + " "
        render.name = "chat_template"
    else:
        def render(row):
            return row["source"] + " "
        render.name = "source_space_v1"
    return render


def _prompt(row, tok):
    return _renderer(tok)(row)


def _controls(rt, *, max_new_tokens=None):
    n = max_new_tokens if max_new_tokens is not None else rt.b.get("max_new_tokens", 16)
    if type(n) is not int or not 1 <= n <= 256:
        raise HandlerError("INVALID_SERVER_OPTION", "max_new_tokens must be an int in 1..256")
    return {"max_new_tokens": n, "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "seed": 0}


def _route(model_digest, tok_digest, controls, render_name):
    return digest({"model": model_digest, "tokenizer": tok_digest, "controls": controls,
                   "renderer": render_name, "versions": _versions(), "device": "cpu",
                   "decoding": "greedy"})


def _protocol_digest(rt, controls, render_name):
    bound = rt.input_or_slot("protocol", "protocol") or {}
    from ..evaluation.directional import protocol_for
    spec = {"metric": "chrfpp", "max_new_tokens": controls["max_new_tokens"], "do_sample": False,
            "num_beams": 1, "renderer": render_name,
            "bound_protocol": bound.get("protocol_digest") if isinstance(bound, dict) else None}
    return protocol_for("DEV_SELECTION", spec).protocol_digest


def _batched_fn(loaded, render, max_new):
    import torch
    model, tok = loaded["model"], loaded["tok"]

    def fn(part, _ctx):
        rt_pause = None
        prompts = [render(r) for r in part]
        enc = tok(prompts, return_tensors="pt", padding=True)
        width = int(enc["input_ids"].shape[1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(part))
        items = []
        for i, r in enumerate(part):
            ids = seq[i, width:].tolist()
            eos = tok.eos_token_id is not None and tok.eos_token_id in ids
            text = tok.decode(ids, skip_special_tokens=True)
            status = "COMPLETE" if eos and text.strip() else ("LENGTH" if len(ids) >= max_new else "FAILED")
            items.append({"id": r["id"], "text": text, "status": status, "eos_reached": eos,
                          "generated_tokens": len(ids), "latency_ms": ms})
        return {"items": items, "actual_controls": {"max_new_tokens": max_new, "do_sample": False,
                                                     "repetition_penalty": 1.0}}
    return fn


def _generate(rt, loaded, view, *, controls, batch_size):
    """Real greedy generation over every dev row; returns (outputs, execution block)."""
    from ..data.generation import GenerationRequest, TransformersAdapter
    from ..evaluation.directional import generate_batched
    render = _renderer(loaded["tok"])
    route = _route(loaded["identity"].content_digest, loaded["identity"].tokenizer_digest, controls, render.name)
    if batch_size == 1:
        adapter = TransformersAdapter(loaded["model"], loaded["tok"], loaded["identity"], route)
        outputs = []
        for i, r in enumerate(view.rows):
            rt.pause()
            if i % 16 == 0:
                _progress(rt, "GENERATE", completed=i, total=len(view.rows))
            o = adapter.generate(GenerationRequest(adapter.identity, route, r["id"], render(r),
                                                   controls["max_new_tokens"]))
            o["eos_reached"] = o["status"] == "COMPLETE"
            outputs.append(o)
        return outputs, {"batch_size": 1, "mode": "batch_1", "row_count": len(outputs)}
    res = generate_batched(view.rows, batch_size, _batched_fn(loaded, render, controls["max_new_tokens"]),
                           controls=controls)
    return res["outputs"], {"batch_size": batch_size, "mode": "batched", "row_count": len(res["outputs"]),
                            "execution": res["execution"], "timing": res["timing"]}


def _progress(rt, stage, **fields):
    try:
        rt.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = rt.out_dir / "progress.json.tmp"
        tmp.write_bytes(canonical({"task_id": rt.task_id, "stage": stage, "at": time.time(), **fields}))
        os.replace(tmp, rt.out_dir / "progress.json")
    except Exception:
        pass


def _score_report(view, protocol_digest, model_digest, outputs, route, controls):
    from ..evaluation.directional import score
    protocol = EvaluationProtocol(protocol_digest, "DEV_SELECTION")
    scored = score(view.manifest, view.rows, view.source_digest, protocol, model_digest, outputs,
                   route_digest=route, controls=dict(controls), extended=True)
    return scored.report, scored.receipt


def _evaluate(rt, model_value, *, batch_size=None, max_new_tokens=None, label=None):
    """Load a model, generate over the bound DEV_SELECTION view and score it (chrF++)."""
    loaded = _load_model(rt, model_value)
    view, rows_source = _dev_view(rt, rt.input_or_slot("data", "dev"))
    controls = _controls(rt, max_new_tokens=max_new_tokens)
    render = _renderer(loaded["tok"])
    route = _route(loaded["identity"].content_digest, loaded["identity"].tokenizer_digest, controls, render.name)
    protocol = _protocol_digest(rt, controls, render.name)
    bs = batch_size if batch_size is not None else int(rt.b.get("batch_size", 1) or 1)
    if type(bs) is not int or not 1 <= bs <= 32:
        raise HandlerError("INVALID_SERVER_OPTION", "batch_size must be an int in 1..32")
    outputs, execution = _generate(rt, loaded, view, controls=controls, batch_size=bs)
    report, receipt = _score_report(view, protocol, loaded["identity"].content_digest, outputs, route, controls)
    dirs = report["directions"]
    summary = {"rows": len(view.rows), "directions": {d: {"raw_chrfpp": v["raw_chrfpp"],
                                                            "complete": v["complete"], "n": v["n"]}
                                                      for d, v in dirs.items()},
               "report_digest": receipt.result_digest}
    return {"report": report, "report_digest": receipt.result_digest, "model_digest": loaded["identity"].content_digest,
            "tokenizer_digest": loaded["identity"].tokenizer_digest, "protocol_digest": protocol,
            "controls": controls, "route_digest": route, "execution": execution, "summary": summary,
            "rows_source": rows_source, "evidence_scope": EVIDENCE_CPU_FIXTURE, "device": "cpu", "label": label,
            "training_authorized": False, "holdout_read": False, "independent_eval_read": False}


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _admit_fit(service, bindings, *, store=None, launch_fn=None):
    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        value = rt.input_or_slot("data", "fit")
        rows, rows_digest, namespace, admissions = _view_rows(rt, value, role="FIT")
        rt.out_dir.mkdir(parents=True, exist_ok=True)
        rows_file = rt.out_dir / "fit-rows.jsonl"
        with rows_file.open("xb") as f:
            for r in rows:
                f.write(canonical(r) + b"\n")
        dirs = {}
        for r in rows:
            dirs[r["direction"]] = dirs.get(r["direction"], 0) + 1
        receipt = {"schema": ADMISSION_RECEIPT_SCHEMA, "node": rt.task_id, "admitted": True,
                   "row_count": len(rows), "rows_digest": rows_digest, "directions": dirs,
                   "namespace": namespace, "views": admissions, "checks": "TRAINING_ENTRY_READMISSION",
                   "data_admission": "ADMITTED", "training_authorized": False}
        receipt["receipt_digest"] = digest(receipt)
        return {"fit": {**value, "rows_digest": rows_digest, "row_count": len(rows), "directions": dirs,
                        "admitted_view_digests": [a.get("view_digests") for a in admissions],
                        "rows_file": rows_file.relative_to(rt.run_dir).as_posix()},
                "receipt": receipt}
    handler.__name__ = "data.admit_fit"
    return handler


def _batch_equivalence(service, bindings, *, store=None, launch_fn=None):
    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        from ..evaluation.directional import check_batch_equivalence, generate_batched, score
        loaded = _load_model(rt, rt.input_or_slot("model", "base"))
        view, rows_source = _dev_view(rt, rt.input_or_slot("data", "dev"))
        controls = _controls(rt)
        n = int(rt.b.get("equivalence_samples", 100) or 100)
        sample = sorted(view.rows, key=lambda r: r["id"])[:max(1, min(n, len(view.rows)))]
        bs = int(rt.b.get("batch_size", 4) or 4)
        bs = max(1, min(bs, len(sample)))
        render = _renderer(loaded["tok"])
        route = _route(loaded["identity"].content_digest, loaded["identity"].tokenizer_digest, controls, render.name)
        protocol = _protocol_digest(rt, controls, render.name)
        from ..data.inventory import DataView
        part = DataView.create(view.manifest.namespace, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY",
                               digest({"sample": sample}), sample)
        fn = _batched_fn(loaded, render, controls["max_new_tokens"])
        runs = {}
        for size in sorted({1, bs}):
            res = generate_batched(sample, size, fn, controls=controls)
            sc = score(part.manifest, part.rows, part.source_digest, EvaluationProtocol(protocol, "DEV_SELECTION"),
                       loaded["identity"].content_digest, res["outputs"], route_digest=route,
                       controls=dict(controls), extended=True)
            runs[size] = {"report": sc.report, "execution": res["execution"], "timing": res["timing"]}
        eq = check_batch_equivalence({"report": runs[1]["report"], "execution": runs[1]["execution"]},
                                     {"report": runs[bs]["report"], "execution": runs[bs]["execution"]})
        full = _evaluate(rt, rt.input_or_slot("model", "base"), batch_size=1, label="J_BASELINE")
        return {"report": full["report"], "report_digest": full["report_digest"],
                "equivalence": {**eq, "samples": len(sample), "batch_size": bs,
                                "batch_size_admissible": bool(eq["equivalent"])},
                "execution": {"baseline": full["execution"], "equivalence_runs": {str(k): v["execution"]
                                                                                  for k, v in runs.items()}},
                "model_digest": full["model_digest"], "protocol_digest": protocol,
                "rows_source": rows_source, "evidence_scope": EVIDENCE_CPU_FIXTURE, "training_authorized": False}
    handler.__name__ = "model.batch_equivalence"
    return handler


def _score_candidates(service, bindings, *, store=None, launch_fn=None):
    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        base = rt.up("A1") if rt.node.get("id") != "A1" else None
        if base is None:
            for parent in sorted(rt.upstream):
                o = rt.up(parent)
                if o and (o.get("outputs") or {}).get("report"):
                    base = o
                    break
        eq = (base or {}).get("outputs", {}).get("equivalence") if base else None
        bs = 1
        if isinstance(eq, dict) and eq.get("batch_size_admissible") is True:
            bs = int(eq.get("batch_size") or 1)
        model_value = rt.input_or_slot("model", "base")
        ev = _evaluate(rt, model_value, batch_size=bs, label=rt.task_id)
        return {"report": ev["report"], "report_digest": ev["report_digest"],
                "model_digest": ev["model_digest"], "protocol_digest": ev["protocol_digest"],
                "execution": ev["execution"], "summary": ev["summary"], "evidence_scope": ev["evidence_scope"],
                "training_authorized": False}
    handler.__name__ = "evaluation.score_candidates"
    return handler


_PARAM_TO_SETTING = (("learning_rate", "peak_lr"), ("max_steps", "steps"), ("lr_scheduler_type", "decay"),
                     ("max_grad_norm", "clip"), ("projections", "projections"))
_SETTING_KEYS = ("rank", "alpha", "peak_lr", "warmup_steps", "end_lr", "decay", "clip", "dropout",
                 "weight_decay", "max_length", "seed", "per_direction_per_step", "loss_weights", "dtype",
                 "adapter", "snapshots", "projections", "steps")


def _arm_settings(rt, params, *, steps):
    """R41 settings for one arm: frozen defaults, then plan-level parameters, then node parameters.

    The frozen R41 ``settings`` block supplies the research knobs the template does not
    expose per node (per-direction draws, loss weights, end LR, LoRA projections); the
    plan-bound node/plan parameters override them. A server-owned ``r41_settings``
    binding replaces the defaults entirely.
    """
    from ..contracts.builtin import builtin_r41_fixture
    settings = dict(rt.b.get("r41_settings") or builtin_r41_fixture()["settings"])
    for source in (((rt.dag or {}).get("graph") or {}).get("parameters") or {}, params):
        for key, value in (source or {}).items():
            if key in _SETTING_KEYS and value is not None:
                settings[key] = value
            for param_key, setting_key in _PARAM_TO_SETTING:
                if key == param_key and value is not None:
                    settings[setting_key] = value
    steps = int(steps if steps is not None else settings.get("steps", 4))
    if not 1 <= steps <= 64:
        raise HandlerError("INVALID_SERVER_OPTION", "training steps must be an int in 1..64")
    settings["steps"] = steps
    if not 0 <= int(settings.get("warmup_steps", 0)) < steps:
        settings["warmup_steps"] = min(int(settings.get("warmup_steps", 0)), steps - 1)
    snaps = [int(x) for x in (settings.get("snapshots") or []) if 0 < int(x) <= steps]
    settings["snapshots"] = snaps or ([1] if steps > 1 else [])
    return settings


def _train_bindings(rt, *, fit_rows, params, max_steps=None):
    """Server-owned bindings for one native training attempt, with the EffectiveConfig compiled
    by the native-compatible R41 compiler (``parse_r41_hymt_settings``) from the arm settings."""
    from .hymt import parse_r41_hymt_settings
    root, ident, _record, ref = _model_root(rt, rt.input_or_slot("model", "base"))
    b = {k: rt.b[k] for k in _SERVER_PASSTHRU if k in rt.b}
    b["project_id"] = rt.project_id
    b["model_dir"] = str(root)
    b["fit_rows"] = fit_rows
    if "device" not in b:
        # CPU engineering compiles the R41 research config (fp16/CUDA target) and executes
        # on CPU fp32 exactly like the 06C fixture path; real runs need a server-owned device.
        b["device"] = ({"device_type": "cuda", "name": "planned-research-device", "compute_capability": [7, 0]}
                       if b.get("allow_cpu_fixture") is True else None)
    if b.get("device") is None:
        raise HandlerError("DEVICE_REQUIRED", "server-owned device descriptor required for native training")
    steps = max_steps if max_steps is not None else (params or {}).get("max_steps") or (params or {}).get("steps")
    settings = _arm_settings(rt, params or {}, steps=steps)
    try:
        parsed = parse_r41_hymt_settings(settings, profile=str(rt.b.get("profile", "1.8b")), device=b["device"],
                                         project_id=rt.project_id,
                                         max_length=int(settings.get("max_length", 512)))
    except Exception as exc:
        raise HandlerError("EFFECTIVE_CONFIG_COMPILE_FAILED", type(exc).__name__ + ": " + str(exc)[:200]) from exc
    b["effective_config"] = parsed["effective_config"].to_dict()
    b.setdefault("adapter_mode", parsed["adapter_mode"])
    b.setdefault("snapshot_steps", list(parsed["snapshot_steps"]))
    meta = {"base_ref": ref, "base_digest": ident, "root": root, "settings_digest": parsed["settings_digest"],
            "effective_config_digest": parsed["effective_config"].identity, "steps": int(settings["steps"])}
    return b, meta


def _run_native(rt, b, *, resume_from=None, task_suffix=""):
    """One COMPLETE native attempt through the registered native_hf.train handler (server gates apply)."""
    from .service import _native_dag_handler_factory
    b = dict(b)
    if resume_from is not None:
        b["resume_from"] = str(resume_from)
    inner = _native_dag_handler_factory("native_hf.train")(rt.service, b, store=rt.store)
    sub_ctx = ctx_for(rt)
    if task_suffix:
        sub_ctx["task_id"] = str(rt.task_id) + task_suffix   # fresh native output directory
    return inner(sub_ctx)


def _inner_train(rt, *, fit_rows, params, resume_from=None, max_steps=None, task_suffix=""):
    b, meta = _train_bindings(rt, fit_rows=fit_rows, params=params, max_steps=max_steps)
    out = _run_native(rt, b, resume_from=resume_from, task_suffix=task_suffix)
    return out, meta


def ctx_for(rt):
    return {"run_id": rt.run_id, "task_id": rt.task_id, "attempt": rt.attempt, "run_dir": str(rt.run_dir),
            "inputs": rt.inputs, "parameters": rt.params, "upstream": rt.upstream, "node": rt.node,
            "check": rt.check, "facts": {}}


def _arm_pool(rows, mobile_fraction, *, repeat_cap=2):
    if {r.get("direction") for r in rows} != {"zh-my", "my-zh"}:
        raise HandlerError("DIRECTION_COVERAGE_REQUIRED", "both zh-my and my-zh FIT rows are required for an arm")
    history = [r for r in rows if not _is_mobile(r)]
    mobile = [r for r in rows if _is_mobile(r)]
    pool = []
    for d in sorted({r["direction"] for r in rows}):
        h = [r for r in history if r["direction"] == d]
        m = [r for r in mobile if r["direction"] == d]
        if not h or not m:
            if mobile_fraction > 0 and not m:
                raise HandlerError("ARM_DATA_INSUFFICIENT",
                                   "arm needs mobile rows in direction %s but the admitted FIT pool has none" % d,
                                   direction=d, mobile_fraction=mobile_fraction)
            if mobile_fraction < 1 and not h:
                raise HandlerError("ARM_DATA_INSUFFICIENT",
                                   "arm needs history rows in direction %s but the admitted FIT pool has none" % d,
                                   direction=d, mobile_fraction=mobile_fraction)
        n_m = int(round(len(h + m) * mobile_fraction)) if (h and m) else (len(m) if mobile_fraction >= 1 else 0)
        n_h = len(h + m) - n_m if (h and m) else (len(h) if mobile_fraction < 1 else 0)
        # Draw with the arm's composition, honouring the repeat cap; the native sampler
        # then draws per step from this pool exactly as it would from the full pool.
        def draw(src, n):
            if not src:
                return []
            k = 0
            out = []
            while len(out) < n:
                out.append(src[k % len(src)])
                k += 1
                if k > len(src) * repeat_cap and len(out) < n:
                    break
            return out
        pm, ph = draw(m, n_m), draw(h, n_h)
        if len(pm) < n_m or len(ph) < n_h:
            raise HandlerError("ARM_DATA_INSUFFICIENT",
                               "admitted FIT pool cannot supply the arm composition in direction %s" % d,
                               direction=d, mobile_fraction=mobile_fraction)
        pool.extend(pm)
        pool.extend(ph)
    actual = (sum(1 for r in pool if _is_mobile(r)) / len(pool)) if pool else 0.0
    return pool, {"mobile_fraction": mobile_fraction, "actual_mobile_share": actual,
                  "rows_in_pool": len(pool), "history_rows": len(history), "mobile_rows": len(mobile),
                  "repeat_cap": repeat_cap}


def _train_arm(rt, *, scope, fit_rows):
    policy = {**DEFAULT_ARM_POLICY, **{k: dict(v) for k, v in (rt.b.get("arm_policy") or {}).items()
                                        if isinstance(v, dict)}}
    arm = dict(policy.get(scope) or {"mobile_fraction": 0.0})
    pool, info = _arm_pool(fit_rows, float(arm.get("mobile_fraction", 0.0)))
    out, meta = _inner_train(rt, fit_rows=pool, params=rt.params)
    adapter = out["adapter"]
    arm_info = {**info, "scope": scope, "requested": arm,
                "source": "SERVER_OWNED" if isinstance(rt.b.get("fit_rows"), list) else "ADMITTED_FIT"}
    return out, meta, arm_info, Path(adapter["path"])


def _train_continue(service, bindings, *, store=None, launch_fn=None):
    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        scope = rt.node.get("scope") or rt.task_id
        fit_rows, fit_source = _fit_rows(rt, rt.input_or_slot("fit", "fit"))
        out, meta, arm_info, adapter_dir = _train_arm(rt, scope=scope, fit_rows=fit_rows)
        receipt = out["receipt"]
        model_value = {"kind": "adapter", "adapter_path": str(adapter_dir), "artifact_digest": out["artifact_digest"],
                       "base": {"model_ref": meta["base_ref"], "content_digest": meta["base_digest"]},
                       "reload_verified": bool(adapter_reload_verified(out)), "in_selection": True}
        ev = _evaluate(rt, model_value, batch_size=1, label=scope)
        return {"model": model_value, "receipt": receipt, "report": ev["report"],
                "report_digest": ev["report_digest"], "arm": arm_info, "fit_source": fit_source,
                "training_parameters": _training_params(rt.params, receipt),
                "evidence_scope": out.get("evidence_scope", receipt.get("evidence_scope")),
                "base_model_ref": meta["base_ref"], "artifact_digest": out["artifact_digest"],
                "train_receipt": out.get("train_receipt"), "native_terminal": out.get("native_terminal"),
                "evaluation": {k: v for k, v in ev.items() if k != "report"}, "training_authorized": False,
                "candidate_only": True}
    handler.__name__ = "training.j_continue"
    return handler


def adapter_reload_verified(out):
    return bool((out.get("adapter") or {}).get("reload_verified") is True or
                (out.get("receipt") or {}).get("reload", {}).get("verified") is True)


def _training_params(params, receipt):
    keys = ("rank", "learning_rate", "peak_lr", "max_steps", "steps", "seed", "alpha", "warmup_steps")
    out = {k: params[k] for k in keys if k in params}
    # Conditions only: what the arm was trained with. Outcome fields (adapter artifact digest,
    # wall time, config digest) differ by construction and are not experimental conditions.
    for k in ("actual_updates", "actual_tokens", "completed_step", "global_step", "seed", "base_digest",
              "manifest_digest", "evidence_scope", "execution_device", "dtype"):
        if receipt and receipt.get(k) is not None:
            out[k] = receipt[k]
    return out


def _reload_smoke(service, bindings, *, store=None, launch_fn=None):
    """model.reload_smoke: a real, isolated training smoke of the J reload / mask / resume path.

    Segment 1 trains ``smoke_steps`` under a controlled stop after the first checkpoint
    (status PAUSED is the expected outcome of a controlled stop); segment 2 resumes from
    that published checkpoint under the same EffectiveConfig and completes. The receipt
    records reload verification, the published checkpoint and the resume continuity. The
    adapter is isolated (``in_selection=False``).
    """

    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        from ..adapters.training.native_hf import execute_native_hf_attempt
        steps = int(rt.b.get("smoke_steps", 2) or 2)
        if not 2 <= steps <= 4:
            raise HandlerError("INVALID_SERVER_OPTION", "smoke_steps must be an int in 2..4 (checkpoint + resume)")
        fit_rows, fit_source = _fit_rows(rt, rt.input_or_slot("fit", "fit"))
        pool, _info = _arm_pool(fit_rows, 0.0)
        b, meta = _train_bindings(rt, fit_rows=pool, params=rt.params, max_steps=steps)
        b["snapshot_steps"] = [1]
        b.pop("stop_after_steps", None)
        seg1_dir = rt.out_dir / "smoke-segment-1"
        try:
            seg1 = execute_native_hf_attempt(
                b["effective_config"], b.get("start_ref"), model_dir=b["model_dir"], fit_rows=pool,
                fit_credentials=b.get("fit_credentials"), output_dir=str(seg1_dir),
                run_id=("%s:%s:smoke-1" % (rt.run_id, rt.task_id))[:128], namespace=b.get("namespace"),
                project_id=rt.project_id, approve_gpu=bool(b.get("approve_gpu", False)),
                allow_cpu_fixture=bool(b.get("allow_cpu_fixture", False)), zero_update=bool(b.get("zero_update", False)),
                adapter_mode=b.get("adapter_mode"), expected_base_digest=b.get("expected_base_digest"),
                service=rt.service, store=rt.store, snapshot_steps=tuple(b.get("snapshot_steps") or ()),
                stop_after_steps=1, max_repeats_per_row=b.get("max_repeats_per_row"),
                stratum_key=b.get("stratum_key"), check=rt.check)
        except HandlerError:
            raise
        except Exception as exc:
            raise HandlerError("SMOKE_PREFLIGHT_FAILED", type(exc).__name__ + ": " + str(exc)[:200]) from exc
        ck = seg1.get("partial_checkpoint") or next((c for c in reversed((seg1.get("progress") or {}).get("checkpoints") or [])
                                                     if isinstance(c, dict)), None)
        if seg1.get("status") != "PAUSED" or not isinstance(ck, dict) or not ck.get("directory"):
            code = (seg1.get("failure") or {}).get("code") or seg1.get("status")
            raise HandlerError("SMOKE_CHECKPOINT_NOT_PUBLISHED",
                               "controlled stop did not publish a checkpoint (%s); evidence at %s" % (code, seg1_dir))
        resume_from = Path(str(ck["directory"]))
        if not resume_from.is_relative_to(rt.run_dir):
            resume_from = seg1_dir / str(ck["directory"])
        try:
            out2, _meta2 = _inner_train(rt, fit_rows=pool, params=rt.params, max_steps=steps,
                                        resume_from=resume_from, task_suffix="-resume")
        except HandlerError:
            raise
        except Exception as exc:
            raise HandlerError("RESUME_VERIFICATION_FAILED",
                               "resuming from the smoke checkpoint failed: " + str(exc)[:200]) from exc
        receipt = out2["receipt"]
        resume = {"verified": bool(receipt.get("start_mode") == "resume" and receipt.get("initial_step") == 1
                                   and receipt.get("completed_step") == steps),
                  "start_mode": receipt.get("start_mode"), "initial_step": receipt.get("initial_step"),
                  "completed_step": receipt.get("completed_step"), "segment_updates": receipt.get("actual_updates"),
                  "segment_1_status": seg1.get("status"),
                  "segment_1_checkpoint": {"directory": str(ck.get("directory")),
                                           "manifest_digest": ck.get("manifest_digest"),
                                           "local_step": ck.get("local_step")},
                  "receipt_digest": receipt.get("digest")}
        smoke = {"schema": SMOKE_RECEIPT_SCHEMA, "node": rt.task_id, "steps": steps,
                 "reload_verified": adapter_reload_verified(out2), "checkpoint_published": True,
                 "checkpoint_count": 1, "resume": resume, "train_receipt_digest": receipt.get("digest"),
                 "actual_updates": receipt.get("actual_updates"), "isolated_output": True, "in_selection": False,
                 "evidence_scope": out2.get("evidence_scope", receipt.get("evidence_scope")),
                 "fit_source": fit_source, "base_model_ref": meta["base_ref"],
                 "effective_config_digest": meta["effective_config_digest"], "training_authorized": False}
        smoke["smoke_digest"] = digest(smoke)
        if not smoke["reload_verified"]:
            raise HandlerError("RELOAD_NOT_VERIFIED", "the trained adapter did not verify on reload")
        if not resume["verified"]:
            raise HandlerError("RESUME_NOT_VERIFIED",
                               "resume from the smoke checkpoint did not continue at the expected step")
        return {"model": {"kind": "adapter", "adapter_path": str(out2["adapter"]["path"]),
                          "artifact_digest": out2["artifact_digest"],
                          "base": {"model_ref": meta["base_ref"], "content_digest": meta["base_digest"]},
                          "isolated": True, "in_selection": False},
                "receipt": smoke, "train_receipt": receipt, "evidence_scope": smoke["evidence_scope"],
                "training_authorized": False}
    handler.__name__ = "model.reload_smoke"
    return handler


# ---------------------------------------------------------------------------
# Selection (rule + P1-03 attribution) and merge / quantize / registration
# ---------------------------------------------------------------------------

def _is_report(value):
    return (isinstance(value, dict) and isinstance(value.get("directions"), dict)
            and isinstance(value.get("rows"), list) and isinstance(value.get("protocol_digest"), str))


def _refs(rt):
    refs = rt.node.get("input_refs")
    if not isinstance(refs, dict):
        refs = rt.inputs
    return refs or {}


def _ref_list(refs, key):
    v = refs.get(key)
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return [v] if isinstance(v, str) else []


def _split(ref):
    parent, _, port = ref.partition(".")
    return parent, port


def _evidence(parent, outputs):
    from .attribution import arm_evidence, with_report
    report = outputs.get("report")
    if not _is_report(report):
        return None
    return with_report(arm_evidence(parent, report, receipt=outputs.get("receipt"),
                                    parameters=outputs.get("training_parameters"),
                                    condition=outputs.get("arm") or {"arm": parent}), report)


def _select(service, bindings, *, store=None, launch_fn=None):
    """selection.winner: candidates vs reference under the frozen rule, with full attribution.

    ``reference`` is either an EvaluationReport (the J baseline) or an upstream
    SelectionDecision (confirmation stage); the latter reads the winner's report from
    the artifacts the earlier selection wrote into the run directory.
    """

    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        from .attribution import DEFAULT_BASELINE_LABEL, arm_evidence, decide, with_report
        refs = _refs(rt)
        candidates, control, baseline = [], None, None
        reference_kind = reference_decision = reference_node = None
        for ref in _ref_list(refs, "candidate"):
            parent, port = _split(ref)
            o = rt.up(parent)
            if o and _is_report((o.get("outputs") or {}).get(port)):
                ev = _evidence(parent, {**o["outputs"], "report": o["outputs"][port]})
                if ev:
                    candidates.append(ev)
        for ref in _ref_list(refs, "control"):
            parent, port = _split(ref)
            o = rt.up(parent)
            if o and _is_report((o.get("outputs") or {}).get(port)):
                control = _evidence(parent, {**o["outputs"], "report": o["outputs"][port]})
        for ref in _ref_list(refs, "reference"):
            parent, port = _split(ref)
            o = rt.up(parent)
            value = (o.get("outputs") or {}).get(port) if o else None
            if _is_report(value):
                baseline = with_report(arm_evidence(parent, value, condition={"arm": "J", "role": "BASELINE"}), value)
                reference_kind, reference_node = "BASELINE_REPORT", parent
            elif isinstance(value, dict) and "winner" in value:
                reference_kind, reference_decision, reference_node = "SELECTION_DECISION", value, parent
                arts = (o.get("outputs") or {}).get("artifacts") or {}
                retained = value.get("retained_baseline") in (None, DEFAULT_BASELINE_LABEL) and \
                    value["winner"] in (value.get("retained_baseline"), DEFAULT_BASELINE_LABEL)
                key = "reference_report" if retained else "winner_report"
                if key not in arts:
                    raise HandlerError("BASELINE_ARTIFACT_MISSING", "upstream selection did not archive " + key)
                report = rt.read_artifact(arts[key])
                training = rt.read_artifact(arts[key.replace("report", "training")])
                baseline = with_report(arm_evidence(str(value["winner"]), report, receipt=training.get("receipt"),
                                                    parameters=training.get("parameters"),
                                                    condition=training.get("arm")), report)
        if baseline is None:
            raise HandlerError("BASELINE_REPORT_REQUIRED", "selection needs a reference report or decision")
        policy = dict(rt.b.get("selection_policy") or {})
        if reference_kind == "SELECTION_DECISION":
            policy.setdefault("rule", str(rt.node.get("scope") or "confirm_winner_include_D2_if_eligible"))
            policy["retained_baseline"] = str(reference_decision.get("winner") or DEFAULT_BASELINE_LABEL)
        else:
            policy.setdefault("rule", str(rt.node.get("scope") or "J_or_safe_winner_include_C50_if_run"))
        decision = decide(selection=rt.task_id, candidates=candidates, baseline=baseline, control=control,
                          policy=policy)
        winner = decision["winner"]
        winner_ev = next((c for c in candidates if c["node"] == winner), None) or baseline
        winner_up = (rt.up(winner) or {}).get("outputs") or {}
        base_up = (rt.up(reference_node) or {}).get("outputs") or {} if reference_kind == "BASELINE_REPORT" else {}
        artifacts = {
            "reference_report": rt.write("reference-report.json", baseline["_report"]),
            "reference_training": rt.write("reference-training.json", {
                "node": baseline["node"], "training": baseline.get("training"), "condition": baseline.get("condition"),
                "receipt": base_up.get("receipt"), "parameters": base_up.get("training_parameters"),
                "arm": base_up.get("arm")}),
            "winner_report": rt.write("winner-report.json", winner_ev["_report"]),
            "winner_training": rt.write("winner-training.json", {
                "node": winner, "training": winner_ev.get("training"), "condition": winner_ev.get("condition"),
                "receipt": winner_up.get("receipt"), "parameters": winner_up.get("training_parameters"),
                "arm": winner_up.get("arm")}),
        }
        # Top-level quality block: the 09A experience ledger reads exactly these keys
        # from a task's outputs, so a regression becomes a retrievable negative experience.
        # A confirmation stage (reference = upstream decision, no candidates of its own) inherits
        # that decision's quality: confirming a winner is not a new, neutral evaluation of it.
        upstream_eval = reference_decision.get("evaluation") if reference_kind == "SELECTION_DECISION" else None
        if not candidates and isinstance(upstream_eval, dict) and upstream_eval.get("quality_status"):
            evaluation = {**upstream_eval, "quality_outcome": upstream_eval["quality_status"],
                          "confirmed_from": reference_node}
            negative = reference_decision.get("negative_result") is True
        else:
            evaluation = {**decision["evaluation"], "quality_outcome": decision["evaluation"]["quality_status"]}
            negative = decision["negative_result"]
        evaluation["attribution_conclusion"] = decision["attribution"].get("conclusion")
        return {"decision": decision, "artifacts": artifacts, "winner_node": winner,
                "winner_model": winner_up.get("model") if winner_ev is not baseline else None,
                "candidates_present": [c["node"] for c in candidates],
                "control_node": control["node"] if control else None,
                "evaluation": evaluation,
                "negative_result": negative,
                "quality_outcome": evaluation["quality_outcome"],
                "training_authorized": False, "auto_promote": False}
    handler.__name__ = "selection.winner"
    return handler


def _ref_of(revision):
    d = revision.to_dict() if hasattr(revision, "to_dict") else dict(revision)
    return {"project_id": d["project_id"], "kind": "model", "id": d["id"],
            "revision": d.get("revision"), "digest": d.get("digest")}


def _transform(rt, cand_svc, candidate, transform, key):
    from ..models.registry.candidates import CandidateTransformError
    try:
        return cand_svc.execute(candidate, transform, project_id=rt.project_id, request_key=key)
    except CandidateTransformError as exc:
        raise HandlerError(transform["kind"] + "_FAILED", str(exc)[:240], underlying_code=exc.code,
                           reasons=list(getattr(exc, "reasons", None) or [])) from exc


def _merge_quantize(service, bindings, *, store=None, launch_fn=None):
    """model.merge_quantize: register the winning adapter, merge it, quantize when the
    architecture supports it, run a regression evaluation and emit the artifact ref."""

    def handler(ctx):
        rt = _Rt(service, store, bindings, ctx)
        from ..models.registry.candidates import CandidateTransformError
        from .attribution import report_metric
        refs = _refs(rt)
        sel = (_ref_list(refs, "selection") or [None])[0]
        if not sel:
            raise HandlerError("SELECTION_REQUIRED", "merge step needs an upstream selection decision")
        parent, port = _split(sel)
        o = rt.up(parent)
        decision = (o.get("outputs") or {}).get(port) if o else None
        if not isinstance(decision, dict) or "winner" not in decision:
            raise HandlerError("SELECTION_NOT_READY", "upstream selection did not produce a decision")
        outputs = o["outputs"]
        winner, winner_model, winner_node = str(decision["winner"]), outputs.get("winner_model"), outputs.get("winner_node")
        _root, ident, _record, base_ref = _model_root(rt, rt.input_or_slot("model", "base"))
        cand_svc = rt.service.candidate_model_service()
        receipt = {"schema": "xmodel.r6.merge-quantize-receipt.v1", "node": rt.task_id, "selection": parent,
                   "winner": winner, "winner_node": winner_node, "base_model_ref": base_ref, "steps": [],
                   "training_authorized": False, "auto_promote": False, "adoption": "HUMAN_DECISION_ONLY"}
        if not isinstance(winner_model, dict):
            artifact = {"artifact_kind": "BASE_WEIGHTS", "model_ref": base_ref, "content_digest": ident,
                        "merged": False, "quantized": False}
            receipt.update(merge={"status": "SKIPPED", "reason": "RETAIN_BASELINE"},
                           quantization={"status": "SKIPPED", "reason": "RETAIN_BASELINE"}, regression=None)
            receipt["receipt_digest"] = digest(receipt)
            # Nothing is adopted; the registration fact carries the decision's quality outcome
            # unchanged so the ledger sees the same negative/neutral result as the selection.
            negative = (outputs.get("negative_result", decision.get("negative_result"))) is True
            return {"artifact": artifact, "receipt": receipt, "training_authorized": False,
                    "evaluation": {"negative_result": negative,
                                   "quality_outcome": "NEGATIVE" if negative else "RETAIN_BASELINE",
                                   "adoption": "RETAIN_BASELINE", "retained": winner, "selection": parent},
                    "negative_result": negative}
        adapter_dir = _adapter_dir(rt, winner_model)
        # Each registered entity needs its own name (the registry refuses duplicate names):
        # adapter, merged weights and the quantized export are three revisions of one candidate.
        name = "r6-%s-%s" % (winner_node or winner, rt.run_id[:8])
        key = "r6-e2:" + rt.run_id + ":" + rt.task_id
        provenance = {"run_id": rt.run_id, "winner": winner, "selection": parent}
        r1 = _transform(rt, cand_svc, {"project_id": rt.project_id, "name": name, "adapter_path": str(adapter_dir),
                                       "parent_ref": base_ref, "metadata": provenance},
                        {"kind": "REGISTER_ADAPTER"}, key + ":adapter")
        receipt["steps"].append({"kind": "REGISTER_ADAPTER", "revision": _ref_of(r1.revision),
                                 "artifact_digest": (r1.receipt or {}).get("artifact_digest")})
        r2 = _transform(rt, cand_svc, {"project_id": rt.project_id, "name": name + "-merged",
                                       "adapter_ref": _ref_of(r1.revision), "parent_ref": base_ref,
                                       "metadata": provenance},
                        {"kind": "MERGE", "precisions": ["FP16"]}, key + ":merge")
        merged_ref = _ref_of(r2.revision)
        receipt["steps"].append({"kind": "MERGE", "revision": merged_ref,
                                 "artifact_digest": (r2.receipt or {}).get("artifact_digest")})
        merged_record = rt.service._model_import_registry().get_model(rt.project_id, merged_ref["id"], merged_ref["revision"])
        ev = _evaluate(rt, {"model_ref": merged_ref, "content_digest": merged_record.get("manifest_digest")},
                       batch_size=1, label="MERGED_REGRESSION")
        winner_report = rt.read_artifact(outputs["artifacts"]["winner_report"])
        merged_metric, winner_metric = report_metric(ev["report"]), report_metric(winner_report)
        delta = (merged_metric["value"] - winner_metric["value"]) if merged_metric and winner_metric else None
        receipt["regression"] = {"merged_raw_chrfpp": merged_metric["value"] if merged_metric else None,
                                 "winner_raw_chrfpp": winner_metric["value"] if winner_metric else None,
                                 "delta": delta, "report_digest": ev["report_digest"],
                                 "regressed": bool(delta is not None and delta < -1e-6)}
        final_ref, quant = merged_ref, {"status": "NOT_ATTEMPTED"}
        precision = rt.b.get("quantization_precision", "Q4")
        if precision is not None:
            try:
                r3 = cand_svc.execute({"project_id": rt.project_id, "name": name + "-merged-" + str(precision).lower(),
                                       "source_ref": merged_ref, "metadata": provenance},
                                      {"kind": "QUANTIZE", "precision": precision},
                                      project_id=rt.project_id, request_key=key + ":quantize")
            except CandidateTransformError as exc:
                quant = {"status": "UNSUPPORTED", "precision": precision, "code": exc.code, "message": str(exc)[:240]}
            else:
                final_ref = _ref_of(r3.revision)
                receipt["steps"].append({"kind": "QUANTIZE", "revision": final_ref,
                                         "artifact_digest": (r3.receipt or {}).get("artifact_digest")})
                quant = {"status": "QUANTIZED", "precision": precision}
        receipt["quantization"] = quant
        receipt["merge"] = {"status": "MERGED", "revision": merged_ref}
        artifact = {"artifact_kind": "QUANTIZED" if quant["status"] == "QUANTIZED" else "MERGED",
                    "model_ref": final_ref, "merged": True, "quantized": quant["status"] == "QUANTIZED",
                    "lineage_digest": digest(r2.lineage)}
        receipt["receipt_digest"] = digest(receipt)
        regressed = bool(receipt["regression"]["regressed"])
        return {"artifact": artifact, "receipt": receipt, "regression_report_digest": ev["report_digest"],
                "evaluation": {"negative_result": regressed, "quality_outcome": "NEGATIVE" if regressed else "NEUTRAL",
                               "regressed": regressed, "delta_raw_chrfpp": delta},
                "negative_result": regressed, "training_authorized": False}
    handler.__name__ = "model.merge_quantize"
    return handler


EXECUTION_FACTORIES = (
    ("data.admit_fit", _admit_fit),
    ("model.batch_equivalence", _batch_equivalence),
    ("evaluation.score_candidates", _score_candidates),
    ("model.reload_smoke", _reload_smoke),
    ("training.j_continue", _train_continue),
    ("selection.winner", _select),
    ("model.merge_quantize", _merge_quantize),
)


def register_execution_handlers():
    """Register the real default handlers as server-owned native handlers (idempotent)."""
    from .service import register_native_dag_handler, registered_native_dag_handler_names
    names = set(registered_native_dag_handler_names())
    for name, factory in EXECUTION_FACTORIES:
        if name not in names:
            register_native_dag_handler(name, factory)
    return [name for name, _ in EXECUTION_FACTORIES]
