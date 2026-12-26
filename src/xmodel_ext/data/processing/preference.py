"""R6 06D preference data contracts: admitted FIT error mining, blind review, projection.

Scope and boundaries:
- ``mine_fit_errors`` (D1 ``data.mine_fit_errors`` port producer) only mines from
  ``role="FIT"`` data admitted either through the platform's startup-bound registry
  credentials (``load_multilingual_for_training`` / ``verify_training_admission``)
  or, for isolated engineering tests, explicitly flagged CPU fixture rows.
- Student policy is frozen during error generation: weights are hashed before and
  after in-memory generation, decoding is single-pass greedy, and candidate records
  are bound to the declared ``student_model_digest``. Caller-supplied callbacks or
  pre-generated candidate lists without in-memory weights carry explicit
  ``weights_verified=False`` provenance rather than a fabricated freeze proof.
- Reviewers receive only anonymized 7-field blind packets (no origin, no chosen or
  rejected labels, no model identity, no scenario group); each verdict must echo the
  exact ``packet_digest`` of the packet reviewed. Only clear ``reference > student``
  verdicts that survive pseudo-negative/equivalence guards become pairs:
  ``chosen`` is always the preferred reference translation and ``rejected`` is the
  confirmed student error. Reversed verdicts (student preferred over reference),
  equivalence/ties, unclear labels and ``BOTH_WRONG`` are excluded, never flipped
  into pairs or padded.
- Insufficient clear pairs per direction returns ``status="INSUFFICIENT_PAIRS"``
  with ``view=None`` and exact shortfall; nothing is duplicated to reach quota.
- Everything here is pure data/provenance (torch-free at import). Nothing grants
  runnable/training_authorized/adoption, and holdout/Test bodies are never read.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, field
from hashlib import sha256
import math
import re
import unicodedata

from ...contracts import (ContractError, DIRECTIONS, SelectionReceipt,
                          canonical, digest, loads, record_identity)

PREFERENCE_VIEW_SCHEMA = "xmodel-ext-preference-view-v1"
PREFERENCE_VIEW_PORT = "PreferenceView"
PREFERENCE_VIEW_NAME = "FIT_PREFERENCE"
BLIND_PACKET_SCHEMA = "xmodel-ext-blind-preference-packet-v1"
SEQUENCE_KD_PROJECTION_SCHEMA = "xmodel-ext-sequence-kd-projection-v1"
MINING_RESULT_SCHEMA = "xmodel-ext-preference-mining-result-v1"

PRIORITY_ERROR_TYPES = ("number_amount", "negation", "condition", "subject_object", "omission")
ALLOWED_ERROR_TYPES = frozenset({
    *PRIORITY_ERROR_TYPES,
    "addition", "fluency", "terminology", "loanword", "time",
    "review_confirmed_semantic_error",
})
BLIND_VERDICTS = ("A_BETTER", "B_BETTER", "EQUIVALENT", "UNCLEAR", "BOTH_WRONG")
ADMISSION_MODES = frozenset({
    "MULTILINGUAL_VIEW_REGISTRY", "TYPED_VERSION_REGISTRY", "CPU_FIXTURE_EXPLICIT",
})
VERIFIED_ADMISSION_MODES = frozenset({"MULTILINGUAL_VIEW_REGISTRY", "TYPED_VERSION_REGISTRY"})

_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

_PACKET_KEYS = frozenset({
    "schema", "packet_id", "direction", "source", "option_a", "option_b", "packet_digest",
})
_VERDICT_REQUIRED = frozenset({"packet_digest", "verdict", "reviewer_id"})
_VERDICT_ALLOWED = _VERDICT_REQUIRED | {"error_types", "note_digest"}

_PAIR_KEYS = frozenset({
    "id", "pair_id", "fit_row_id", "group", "role", "origin", "ancestor_families",
    "direction", "source", "prompt", "chosen", "rejected",
    "chosen_kind", "rejected_kind", "error_types",
    "review_packet_digest", "review_verdict_digest",
})
_SEQ_KEYS = frozenset({
    "id", "pair_id", "fit_row_id", "group", "role", "direction",
    "source", "target", "prompt", "chosen_origin", "origin",
})

_VIEW_FIELDS = (
    "schema", "project_id", "namespace", "role", "view", "kind",
    "records_json", "sample_order", "fit_source_digest", "fit_admission_digest",
    "admission_mode", "verified_admission", "student_model_digest",
    "generation_digest", "review_policy_digest", "review_bundle_digest",
    "start_mode", "start_weights_digest", "start_ref_digest", "selection_digest", "selection_binding_kind",
    "target_pairs_per_direction", "max_fit_per_direction",
)

_SEQ_FIELDS = (
    "schema", "project_id", "namespace", "records_json", "sample_order",
    "preference_view_digest", "method", "target_origin", "training_authorized",
    "admission_mode", "verified_admission",
)


class PreferenceContractError(ContractError):
    """Fail-closed preference contract error with machine-readable code."""

    def __init__(self, code, message=None, details=None):
        super().__init__(message or code)
        self.code = code
        self.details = dict(details or {})


def _fail(code, message=None, **details):
    raise PreferenceContractError(code, message, details or None)


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _req_hex64(v, label):
    if not _is_hex64(v):
        _fail("INVALID_DIGEST", f"{label} must be a sha256 hex digest", field=label)


def _opt_hex64(v, label):
    if v is not None:
        _req_hex64(v, label)


def _canon_copy(value, label="value"):
    try:
        return loads(canonical(value).decode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise PreferenceContractError("NON_CANONICAL_JSON", f"{label} must be canonical JSON") from exc


def norm_text(text):
    if not isinstance(text, str):
        _fail("TEXT_REQUIRED", "norm_text expects str")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _numbers(text):
    return tuple(sorted(set(_NUM_RE.findall(text))))


_CHRF = None


def _chrf_score(candidate, reference):
    global _CHRF
    if _CHRF is None:
        from sacrebleu import CHRF
        _CHRF = CHRF(word_order=2, lowercase=False)
    return float(_CHRF.sentence_score(candidate, [reference]).score)


def _tensor_bytes(t):
    # Contiguous 1-D uint8 view preserves exact bytes for bfloat16 (and other dtypes where
    # Tensor.numpy() raises TypeError); original shape and dtype are hashed separately.
    import torch
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _model_state_digest(model):
    h = sha256()
    tensors = model.state_dict()
    for k in sorted(tensors):
        t = tensors[k]
        h.update(canonical([k, list(t.shape), str(t.dtype)]))
        h.update(_tensor_bytes(t))
    return h.hexdigest()


def render_hymt_prompt(tokenizer, direction, source):
    """Exact Hy-MT user prompt string matching 06C ``encode_translation`` prefix."""
    if direction not in DIRECTIONS or not isinstance(source, str) or not source.strip():
        _fail("INVALID_PROMPT_INPUT", "direction/source invalid for prompt rendering")
    q = chr(96)
    prefix = ("将以下文本翻译为 " + q + "缅甸语" + q + "，注意**只需要输出翻译后的结果，不要额外解释**："
              if direction == "zh-my" else
              "Translate the following text into " + q + "Chinese" + q +
              ". Note that you should **only output the translated result without any additional explanation**:")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix + "\n\n" + q + source + q}],
        tokenize=False, add_generation_prompt=True)


def default_text_prompt(direction, source):
    return f"Translate [{direction}] only, output translation:\n{source}\nTranslation:"


def _root_family(project_id, namespace, source_digest, group):
    return digest({"project": project_id, "namespace": namespace, "source": source_digest, "group": group})


def _blind_limitation(reviewer_source):
    if reviewer_source == "HUMAN_BLIND":
        return ("DECLARED_HUMAN_BLIND_NOT_SERVICE_AUTHENTICATED", False)
    return ("READER_AGENT_BLIND_READ_NOT_INDEPENDENT_HUMAN_CERTIFICATION", False)


@dataclass(frozen=True, slots=True)
class BlindReviewPolicy:
    seed: int = 0
    reviewer_source: str = "READER_AGENT_BLIND"
    use_chrf_prefilter: bool = True
    equivalence_chrf_threshold: float = 96.0

    def __post_init__(self):
        if type(self.seed) is not int or not (0 <= self.seed < 2**32):
            _fail("INVALID_POLICY", "seed must be an int in [0, 2^32)")
        # TEACHER_SELF_REVIEW is never blind review and is refused outright.
        if self.reviewer_source not in ("HUMAN_BLIND", "READER_AGENT_BLIND"):
            _fail("SELF_REVIEW_NOT_BLIND" if self.reviewer_source == "TEACHER_SELF_REVIEW" else "INVALID_REVIEWER_SOURCE",
                  "reviewer_source must be HUMAN_BLIND or READER_AGENT_BLIND (blinded)")
        if type(self.use_chrf_prefilter) is not bool:
            _fail("INVALID_POLICY", "use_chrf_prefilter must be bool")
        if type(self.equivalence_chrf_threshold) not in (int, float) or \
                not math.isfinite(self.equivalence_chrf_threshold) or \
                not (80.0 <= self.equivalence_chrf_threshold <= 100.0):
            _fail("INVALID_POLICY", "equivalence_chrf_threshold must be in [80, 100]")

    def body(self):
        return {
            "seed": self.seed, "reviewer_source": self.reviewer_source,
            "use_chrf_prefilter": self.use_chrf_prefilter,
            "equivalence_chrf_threshold": self.equivalence_chrf_threshold,
            "blinded": True, "independent_human_certification": False,
            "limitation": _blind_limitation(self.reviewer_source)[0],
        }

    @property
    def digest(self):
        return digest(self.body())


# ---------------------------------------------------------------------------
# PreferenceView (typed port "PreferenceView")
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreferenceView:
    project_id: str
    namespace: str
    records_json: tuple[str, ...]
    sample_order: tuple[str, ...]
    fit_source_digest: str
    fit_admission_digest: str
    admission_mode: str
    verified_admission: bool
    student_model_digest: str
    generation_digest: str
    review_policy_digest: str
    review_bundle_digest: str
    start_mode: str = "base"
    start_weights_digest: str | None = None
    start_ref_digest: str | None = None
    selection_digest: str | None = None
    selection_binding_kind: str | None = None
    target_pairs_per_direction: int = 256
    max_fit_per_direction: int = 1000
    role: str = "FIT"
    view: str = "FIT_PREFERENCE"
    kind: str = "PreferenceView"
    schema: str = PREFERENCE_VIEW_SCHEMA

    def __post_init__(self):
        if self.schema != PREFERENCE_VIEW_SCHEMA or self.kind != "PreferenceView":
            _fail("VIEW_SCHEMA_MISMATCH", "PreferenceView schema/kind mismatch")
        if self.role != "FIT" or self.view != PREFERENCE_VIEW_NAME:
            _fail("VIEW_ROLE_MISMATCH", "PreferenceView must have role FIT and view FIT_PREFERENCE")
        if not isinstance(self.project_id, str) or not self.project_id.strip() or \
                not isinstance(self.namespace, str) or not self.namespace.strip():
            _fail("INVALID_PROJECT", "project_id and namespace required")
        if self.admission_mode not in ADMISSION_MODES or type(self.verified_admission) is not bool:
            _fail("INVALID_ADMISSION_BINDING", "admission_mode/verified_admission invalid")
        if self.verified_admission != (self.admission_mode in VERIFIED_ADMISSION_MODES):
            _fail("ADMISSION_FLAG_MISMATCH", "verified_admission inconsistent with admission_mode")
        for name in ("fit_source_digest", "fit_admission_digest", "student_model_digest",
                     "generation_digest", "review_policy_digest", "review_bundle_digest"):
            _req_hex64(getattr(self, name), name)
        for name in ("start_weights_digest", "start_ref_digest", "selection_digest"):
            _opt_hex64(getattr(self, name), name)
        if self.selection_binding_kind is not None:
            if not isinstance(self.selection_binding_kind, str) or not self.selection_binding_kind or self.selection_digest is None:
                _fail("SELECTION_BINDING_INVALID", "selection_binding_kind requires selection_digest")
        if self.start_mode not in ("base", "adapter_warm_start"):
            _fail("INVALID_START_MODE", "start_mode must be base or adapter_warm_start")
        if (self.start_mode == "adapter_warm_start") != (self.start_weights_digest is not None):
            _fail("START_BINDING_MISMATCH", "start_weights_digest must be set iff adapter_warm_start")
        if type(self.max_fit_per_direction) is not int or not (1 <= self.max_fit_per_direction <= 1000) or \
                type(self.target_pairs_per_direction) is not int or self.target_pairs_per_direction < 1:
            _fail("INVALID_MINING_BUDGET", "max_fit_per_direction in 1..1000 and target >= 1 required")

        if not isinstance(self.records_json, tuple) or not self.records_json:
            _fail("EMPTY_PREFERENCE_VIEW", "PreferenceView requires non-empty tuple records_json")
        object.__setattr__(self, "sample_order", tuple(self.sample_order))

        seen_pids, seen_fids, seen_triples, seen_rej = set(), set(), set(), set()
        for raw in self.records_json:
            if not isinstance(raw, str):
                _fail("NON_CANONICAL_ROW", "records_json entries must be canonical JSON strings")
            r = loads(raw)
            if type(r) is not dict or set(r) != _PAIR_KEYS or canonical(r).decode("utf-8") != raw:
                _fail("ROW_SCHEMA_MISMATCH", "pair row keys or canonical encoding mismatch")
            if r["id"] != r["pair_id"] or not isinstance(r["pair_id"], str) or not r["pair_id"]:
                _fail("INVALID_PAIR_ID", "id must equal non-empty pair_id")
            if r["role"] != "FIT" or r["direction"] not in DIRECTIONS:
                _fail("ROW_ROLE_OR_DIRECTION", "pair row must be FIT with valid direction")
            for k in ("fit_row_id", "group", "origin", "source", "prompt", "chosen", "rejected"):
                if not isinstance(r[k], str) or not r[k].strip():
                    _fail("ROW_FIELD_EMPTY", f"{k} must be non-empty string")
            if r["chosen_kind"] not in ("fit_reference", "reviewed_candidate") or r["rejected_kind"] != "student_error":
                _fail("ROW_ORIGIN_KIND_INVALID", "invalid chosen_kind or rejected_kind")
            if norm_text(r["chosen"]) == norm_text(r["rejected"]):
                _fail("IDENTICAL_PREFERENCE", "chosen and rejected must differ (including normalized text)")
            et = r["error_types"]
            if type(et) is not list or not et or et != sorted(set(et)) or any(e not in ALLOWED_ERROR_TYPES for e in et):
                _fail("ERROR_TYPES_INVALID", "error_types must be sorted unique allowed codes")
            fams = r["ancestor_families"]
            if type(fams) is not list or not fams or fams != sorted(set(fams)) or any(not _is_hex64(f) for f in fams):
                _fail("ANCESTRY_INVALID", "ancestor_families must be non-empty sorted unique hex64")
            _req_hex64(r["review_packet_digest"], "review_packet_digest")
            _req_hex64(r["review_verdict_digest"], "review_verdict_digest")

            if r["pair_id"] in seen_pids or r["fit_row_id"] in seen_fids:
                _fail("DUPLICATE_PAIR_OR_SOURCE", "pair_id and fit_row_id must each be unique (no duplicate padding)")
            seen_pids.add(r["pair_id"])
            seen_fids.add(r["fit_row_id"])
            trip = (norm_text(r["source"]), norm_text(r["chosen"]), norm_text(r["rejected"]))
            rej_key = (norm_text(r["source"]), norm_text(r["rejected"]))
            if trip in seen_triples or rej_key in seen_rej:
                _fail("DUPLICATE_PREFERENCE_CONTENT", "duplicate source/chosen/rejected content refused")
            seen_triples.add(trip)
            seen_rej.add(rej_key)

        if not self.sample_order or len(self.sample_order) != len(seen_pids) or \
                set(self.sample_order) != seen_pids or any(not isinstance(x, str) for x in self.sample_order):
            _fail("SAMPLE_ORDER_NOT_PERMUTATION", "sample_order must be a permutation of unique pair_ids")

    @classmethod
    def create(cls, *, project_id, namespace, rows, sample_order, fit_source_digest, fit_admission_digest,
               admission_mode, verified_admission, student_model_digest, generation_digest,
               review_policy_digest, review_bundle_digest, start_mode="base", start_weights_digest=None,
               start_ref_digest=None, selection_digest=None, selection_binding_kind=None,
               target_pairs_per_direction=256, max_fit_per_direction=1000):
        if not isinstance(rows, (list, tuple)):
            _fail("ROWS_REQUIRED", "rows must be a sequence of pair dicts")
        norm_rows = []
        for r in rows:
            if type(r) is not dict or set(r) != _PAIR_KEYS:
                _fail("ROW_SCHEMA_MISMATCH", "row must be dict with exact pair fields")
            item = {k: _canon_copy(r[k], k) for k in _PAIR_KEYS}
            if "error_types" in item and isinstance(item["error_types"], list):
                item["error_types"] = sorted(set(item["error_types"]))
            if "ancestor_families" in item and isinstance(item["ancestor_families"], list):
                item["ancestor_families"] = sorted(set(item["ancestor_families"]))
            norm_rows.append(item)
        return cls(
            project_id=project_id, namespace=namespace,
            records_json=tuple(canonical(r).decode("utf-8") for r in norm_rows),
            sample_order=tuple(sample_order), fit_source_digest=fit_source_digest,
            fit_admission_digest=fit_admission_digest, admission_mode=admission_mode,
            verified_admission=verified_admission, student_model_digest=student_model_digest,
            generation_digest=generation_digest, review_policy_digest=review_policy_digest,
            review_bundle_digest=review_bundle_digest, start_mode=start_mode,
            start_weights_digest=start_weights_digest, start_ref_digest=start_ref_digest,
            selection_digest=selection_digest, selection_binding_kind=selection_binding_kind,
            target_pairs_per_direction=target_pairs_per_direction, max_fit_per_direction=max_fit_per_direction,
        )

    @property
    def rows(self):
        return [loads(raw) for raw in self.records_json]

    def ordered_rows(self):
        by_pid = {r["pair_id"]: r for r in self.rows}
        return [by_pid[pid] for pid in self.sample_order]

    @property
    def pair_ids(self):
        return tuple(r["pair_id"] for r in self.rows)

    @property
    def port_type(self):
        return PREFERENCE_VIEW_PORT

    @property
    def sample_order_digest(self):
        return digest(list(self.sample_order))

    @property
    def counts_by_direction(self):
        c = Counter(r["direction"] for r in self.rows)
        return {d: c[d] for d in sorted(c)}

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def body(self):
        d = {}
        for k in _VIEW_FIELDS:
            v = getattr(self, k)
            d[k] = list(v) if isinstance(v, tuple) else v
        return d

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, PreferenceView):
            return value
        if type(value) is not dict:
            _fail("VIEW_DICT_REQUIRED", "PreferenceView dict required")
        unknown = set(value) - set(_VIEW_FIELDS) - {"digest"}
        if unknown:
            _fail("VIEW_UNKNOWN_FIELDS", "unknown PreferenceView fields", fields=sorted(unknown))
        missing = set(_VIEW_FIELDS) - set(value)
        if missing:
            _fail("VIEW_MISSING_FIELDS", "missing PreferenceView fields", fields=sorted(missing))
        kwargs = {k: value[k] for k in _VIEW_FIELDS if k not in ("records_json", "sample_order")}
        kwargs["records_json"] = tuple(value["records_json"])
        kwargs["sample_order"] = tuple(value["sample_order"])
        obj = cls(**kwargs)
        if value.get("digest") != obj.digest:
            _fail("DIGEST_MISMATCH", "PreferenceView digest mismatch (tampered or stale)")
        return obj

    def to_consumer_view(self):
        return {
            "asset_id": self.identity, "view_id": self.identity, "kind": "preference",
            "port_type": PREFERENCE_VIEW_PORT, "role": "FIT", "view": PREFERENCE_VIEW_NAME,
            "project_id": self.project_id, "rows": self.rows,
            "ordered_pair_ids": list(self.sample_order),
            "sample_order_digest": self.sample_order_digest,
            "view_digest": self.digest,
            "data_admission": "ADMITTED" if self.verified_admission else "UNKNOWN",
            "verified_admission": self.verified_admission,
            "training_authorized": False, "runnable": False,
        }

    def to_text_asset(self):
        """Project to native ``data.processing.TextAsset(kind='preference', role='FIT')``."""
        from . import TextAsset

        rows = [{
            "id": r["id"], "group": r["group"], "role": "FIT",
            "origin": r["origin"], "prompt": r["prompt"],
            "chosen": r["chosen"], "rejected": r["rejected"],
            "ancestor_families": list(r["ancestor_families"]),
        } for r in self.rows]
        op = {"method": "d1_blind_preference_view", "preference_view_digest": self.digest}
        return TextAsset(
            self.project_id, self.namespace, "preference", "FIT", self.fit_source_digest,
            (), digest(op), tuple(canonical(r).decode("utf-8") for r in rows))


# ---------------------------------------------------------------------------
# Sequence-level distillation / hard-target supervision projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SequenceKDProjection:
    project_id: str
    namespace: str
    records_json: tuple[str, ...]
    sample_order: tuple[str, ...]
    preference_view_digest: str
    method: str = "sequence_kd"
    target_origin: str = "chosen_reviewed_sequence"
    training_authorized: bool = False
    schema: str = SEQUENCE_KD_PROJECTION_SCHEMA
    admission_mode: str = "CPU_FIXTURE_EXPLICIT"
    verified_admission: bool = False

    def __post_init__(self):
        if self.admission_mode not in ADMISSION_MODES or type(self.verified_admission) is not bool or                 self.verified_admission != (self.admission_mode in VERIFIED_ADMISSION_MODES):
            _fail("SEQ_ADMISSION_BINDING_INVALID", "invalid admission_mode/verified_admission on projection")
        if self.schema != SEQUENCE_KD_PROJECTION_SCHEMA or self.method != "sequence_kd" or self.training_authorized is not False:
            _fail("SEQ_PROJECTION_INVALID", "sequence_kd projection method/training_authorized invalid")
        _req_hex64(self.preference_view_digest, "preference_view_digest")
        object.__setattr__(self, "sample_order", tuple(self.sample_order))
        if not isinstance(self.records_json, tuple) or not self.records_json:
            _fail("SEQ_PROJECTION_EMPTY", "projection must be non-empty")
        ids = set()
        for raw in self.records_json:
            r = loads(raw)
            if type(r) is not dict or set(r) != _SEQ_KEYS or canonical(r).decode("utf-8") != raw:
                _fail("SEQ_ROW_SCHEMA", "sequence projection row schema mismatch")
            if r["id"] != r["pair_id"] or r["role"] != "FIT" or r["direction"] not in DIRECTIONS:
                _fail("SEQ_ROW_IDENTITY", "sequence projection row id/role/direction mismatch")
            for k in ("pair_id", "fit_row_id", "group", "source", "target", "prompt"):
                if not isinstance(r[k], str) or not r[k].strip():
                    _fail("SEQ_ROW_EMPTY", f"sequence row {k} must be non-empty")
            if r["chosen_origin"] not in ("fit_reference", "reviewed_candidate"):
                _fail("SEQ_ROW_ORIGIN", "invalid chosen_origin")
            ids.add(r["pair_id"])
        if len(ids) != len(self.records_json):
            _fail("SEQ_DUPLICATE_ID", "sequence projection ids must be unique")
        if len(self.sample_order) != len(ids) or set(self.sample_order) != ids:
            _fail("SEQ_ORDER_INVALID", "sample_order must permute projection pair ids")

    @property
    def rows(self):
        return [loads(raw) for raw in self.records_json]

    def ordered_rows(self):
        by = {r["pair_id"]: r for r in self.rows}
        return [by[pid] for pid in self.sample_order]

    @property
    def sample_order_digest(self):
        return digest(list(self.sample_order))

    @property
    def teacher_generated(self):
        return False  # chosen_origin values here are fit_reference/reviewed_candidate, never fake teacher claim

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def body(self):
        d = {}
        for k in _SEQ_FIELDS:
            v = getattr(self, k)
            d[k] = list(v) if isinstance(v, tuple) else v
        d["sample_order_digest"] = self.sample_order_digest
        d["teacher_generated"] = self.teacher_generated
        d["granularity"] = "sequence_hard_target"
        return d

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, SequenceKDProjection):
            return value
        if type(value) is not dict:
            _fail("SEQ_DICT_REQUIRED", "SequenceKDProjection dict required")
        allowed = set(_SEQ_FIELDS) | {"digest", "sample_order_digest", "teacher_generated", "granularity"}
        if set(value) - allowed:
            _fail("SEQ_UNKNOWN_FIELDS", "unknown SequenceKDProjection fields")
        kwargs = {k: value[k] for k in _SEQ_FIELDS if k in value and k not in ("records_json", "sample_order")}
        kwargs["records_json"] = tuple(value["records_json"])
        kwargs["sample_order"] = tuple(value["sample_order"])
        obj = cls(**kwargs)
        if value.get("digest") != obj.digest:
            _fail("DIGEST_MISMATCH", "SequenceKDProjection digest mismatch")
        return obj

    def supervision_rows(self):
        """Exact translation supervision rows compatible with registry/FullSFT export."""
        return [{
            "id": r["id"], "group": r["group"], "role": "FIT", "direction": r["direction"],
            "source": r["source"], "target": r["target"],
        } for r in self.ordered_rows()]

    def training_examples(self):
        """Prompt/completion rows in exact sample_order for native SFT supervision."""
        return [{
            "prompt": r["prompt"], "completion": r["target"], "pair_id": r["pair_id"],
        } for r in self.ordered_rows()]


def project_sequence_kd(view):
    """Project blind-verified ``chosen`` sequences into sequence-level hard supervision.

    Sequence-level hard targets are text sequences (tokenizer-agnostic at the data
    level; no logits/token-alignment claim). ``rejected`` never enters ``target``.
    """
    if not isinstance(view, PreferenceView):
        _fail("PREFERENCE_VIEW_REQUIRED", "project_sequence_kd requires a PreferenceView")
    records = []
    for vr in view.rows:
        records.append({
            "id": vr["pair_id"], "pair_id": vr["pair_id"], "fit_row_id": vr["fit_row_id"],
            "group": vr["group"], "role": "FIT", "direction": vr["direction"],
            "source": vr["source"], "target": vr["chosen"], "prompt": vr["prompt"],
            "chosen_origin": vr["chosen_kind"],
            "origin": "sequence_kd_projection_of_preference_chosen",
        })
    records.sort(key=lambda r: r["id"])
    return SequenceKDProjection(
        project_id=view.project_id, namespace=view.namespace,
        records_json=tuple(canonical(r).decode("utf-8") for r in records),
        sample_order=tuple(view.sample_order), preference_view_digest=view.digest,
        admission_mode=view.admission_mode, verified_admission=view.verified_admission)


# ---------------------------------------------------------------------------
# D1 error mining and blind pairing
# ---------------------------------------------------------------------------

def infer_error_signals(source, chosen, rejected):
    """Deterministic comparison signals between reference and student output.

    These are candidate-side comparison signals (never claimed to be a human
    semantic certification on their own); blind reviewer error_types are unioned
    with them and recorded per accepted pair.
    """
    out = set()
    if _numbers(chosen) != _numbers(rejected):
        out.add("number_amount")
    from .multilingual import has_negation
    if has_negation(chosen) != has_negation(rejected):
        out.add("negation")
    if len(rejected.strip()) < 0.6 * max(1, len(chosen.strip())):
        out.add("omission")
    return sorted(out)


def _pool_index_from_rows(rows):
    idx = {"ids": set(), "groups": set(), "families": set(), "texts": set(), "semantics": set()}
    from .multilingual import text_commitment
    for r in rows:
        if r.get("id"):
            idx["ids"].add(r["id"])
        if r.get("group"):
            idx["groups"].add(r["group"])
        for f in r.get("ancestor_families") or []:
            idx["families"].add(f)
        if isinstance(r.get("source"), str) and r["source"].strip():
            idx["texts"].add(text_commitment(r["source"]))
        if isinstance(r.get("target"), str) and r["target"].strip():
            idx["texts"].add(text_commitment(r["target"]))
        if r.get("semantic_id") is not None:
            idx["semantics"].add(str(r["semantic_id"]))
    return idx


def _merge_idx(dst, src):
    for k in dst:
        dst[k] |= src[k]


def _exclusion_index(pools, *, c_pool):
    idx = {"ids": set(), "groups": set(), "families": set(), "texts": set(), "semantics": set()}
    if pools is None:
        return idx
    if not isinstance(pools, (list, tuple)):
        _fail("EXCLUSION_POOL_INVALID", "exclusion pools must be a list/tuple")
    for pool in pools:
        if hasattr(pool, "rows") and isinstance(getattr(pool, "rows"), list):
            # TextAsset / DirectionalTextAsset: derive commitment hashes in memory;
            # protected plaintext is never echoed or placed in the output.
            _merge_idx(idx, _pool_index_from_rows(pool.rows))
        elif isinstance(pool, dict) and pool.get("kind") == "commitments":
            allowed = {"kind", "row_ids", "groups", "ancestor_families", "text_commitments", "semantic_ids"}
            if set(pool) - allowed:
                _fail("EXCLUSION_COMMITMENT_SCHEMA", "unknown commitment pool fields")
            mapping = {
                "row_ids": "ids", "groups": "groups", "ancestor_families": "families",
                "text_commitments": "texts", "semantic_ids": "semantics",
            }
            for src_k, dst_k in mapping.items():
                vals = pool.get(src_k) or []
                if not isinstance(vals, list) or any(not isinstance(v, str) or not v for v in vals):
                    _fail("EXCLUSION_COMMITMENT_SCHEMA", f"{src_k} must be a list of non-empty strings")
                idx[dst_k].update(vals)
        elif isinstance(pool, list):
            # Raw row bodies in exclusion pools are ONLY allowed for FIT (e.g. C FIT pool).
            # Non-FIT / unlabeled raw bodies are refused: protected pools must pass commitments.
            for item in pool:
                if type(item) is not dict or item.get("role") != "FIT":
                    _fail("PROTECTED_BODY_REFUSED",
                          "raw exclusion bodies must be FIT; pass kind='commitments' hashes for protected pools")
            _merge_idx(idx, _pool_index_from_rows(pool))
        else:
            _fail("EXCLUSION_POOL_INVALID", "unsupported exclusion pool element")
    return idx


def _cross_set_hit(row, idx, *, c_pool):
    fams = set(row["ancestor_families"])
    if row["id"] in idx["ids"]:
        return "HOMOLOGOUS_ID_OVERLAP_C_FIT" if c_pool else "PROTECTED_ID_OVERLAP"
    if row["group"] in idx["groups"]:
        return "HOMOLOGOUS_GROUP_OVERLAP_C_FIT" if c_pool else "PROTECTED_GROUP_OVERLAP"
    if fams & idx["families"]:
        return "HOMOLOGOUS_GROUP_OVERLAP_C_FIT" if c_pool else "PROTECTED_FAMILY_OVERLAP"
    from .multilingual import text_commitment
    if text_commitment(row["source"]) in idx["texts"]:
        return "HOMOLOGOUS_TEXT_OVERLAP_C_FIT" if c_pool else "PROTECTED_COMMITMENT_OVERLAP"
    if row.get("semantic_id") is not None and str(row["semantic_id"]) in idx["semantics"]:
        return "HOMOLOGOUS_SEMANTIC_OVERLAP_C_FIT" if c_pool else "PROTECTED_COMMITMENT_OVERLAP"
    return None


def _validate_verdict(raw, packet_digest):
    if type(raw) is not dict:
        _fail("BLIND_VERDICT_SCHEMA", "reviewer verdict must be a dict")
    if not _VERDICT_REQUIRED <= set(raw) or set(raw) - _VERDICT_ALLOWED:
        _fail("BLIND_VERDICT_SCHEMA", "verdict fields must be subset of allowed and include required keys",
              keys=sorted(raw.keys()))
    if raw["packet_digest"] != packet_digest:
        _fail("BLIND_REVIEW_DIGEST_MISMATCH", "verdict packet_digest does not match reviewed packet")
    if raw["verdict"] not in BLIND_VERDICTS:
        _fail("BLIND_VERDICT_INVALID", "verdict must be one of BLIND_VERDICTS", verdict=raw["verdict"])
    if not isinstance(raw["reviewer_id"], str) or not (0 < len(raw["reviewer_id"].strip()) <= 128):
        _fail("BLIND_REVIEWER_ID_INVALID", "reviewer_id must be a non-empty string <= 128 chars")
    et = raw.get("error_types")
    if et is not None:
        if type(et) is not list or any(e not in ALLOWED_ERROR_TYPES for e in et):
            _fail("UNKNOWN_ERROR_TYPE", "verdict error_types must be known machine codes")
    nd = raw.get("note_digest")
    if nd is not None:
        _req_hex64(nd, "note_digest")
    return raw


def _student_candidates_from_iterable(items, drawn_ids):
    if not isinstance(items, (list, tuple)):
        _fail("STUDENT_CANDIDATES_INVALID", "student candidates must be a list/tuple")
    by_id = {}
    allowed = {"id", "text", "status", "finish_reason", "model_digest"}
    for c in items:
        if type(c) is not dict or not set(c) <= allowed or "id" not in c or "text" not in c:
            _fail("STUDENT_CANDIDATE_SCHEMA", "candidate dict fields invalid")
        cid = c["id"]
        if cid not in drawn_ids:
            _fail("UNEXPECTED_STUDENT_CANDIDATE_ID", "candidate id is not a known admitted FIT row for this draw",
                  candidate_id=cid)
        if cid in by_id:
            _fail("DUPLICATE_STUDENT_CANDIDATE", "duplicate student candidate for FIT row", candidate_id=cid)
        if not isinstance(c["text"], str):
            _fail("STUDENT_CANDIDATE_SCHEMA", "candidate text must be str")
        by_id[cid] = c
    return by_id


@dataclass(frozen=True, slots=True)
class PreferenceMiningResult:
    status: str
    project_id: str
    reason: str | None
    view: PreferenceView | None
    shortfall_by_direction: dict
    counts_by_direction: dict
    qualified_by_direction: dict
    fit_drawn_by_direction: dict
    excluded_by_reason: dict
    exclusions: tuple
    reversal_count: int
    equivalent_count: int
    copied_or_padded_rows: int
    training_ready: bool
    next_action: str
    admission: dict
    provenance: dict
    accounting: dict
    audit: dict

    def __post_init__(self):
        if self.status not in ("READY", "INSUFFICIENT_PAIRS"):
            _fail("MINING_STATUS_INVALID", "invalid mining status")
        if self.status == "READY":
            if self.view is None or self.training_ready is not True or any(self.shortfall_by_direction.values()):
                _fail("MINING_RESULT_INCONSISTENT", "READY result must carry complete view with zero shortfall")
        else:
            if self.view is not None or self.training_ready is not False or not any(self.shortfall_by_direction.values()):
                _fail("MINING_RESULT_INCONSISTENT", "INSUFFICIENT_PAIRS must have view=None and positive shortfall")
        if self.copied_or_padded_rows != 0:
            _fail("PADDING_FORBIDDEN", "copied_or_padded_rows must be zero")

    def to_capability_outputs(self, fit_port):
        """Map READY result to ``data.mine_fit_errors`` output ports (``fit``, ``pairs``)."""
        if self.view is None:
            _fail("PREFERENCE_VIEW_UNAVAILABLE", "cannot emit pairs port when view is None")
        return {"fit": _canon_copy(fit_port, "fit_port"), "pairs": self.view.to_consumer_view()}

    def to_dict(self):
        return {
            "schema": MINING_RESULT_SCHEMA, "status": self.status, "project_id": self.project_id,
            "reason": self.reason, "view": self.view.to_dict() if self.view is not None else None,
            "view_digest": self.view.digest if self.view is not None else None,
            "shortfall_by_direction": dict(self.shortfall_by_direction),
            "counts_by_direction": dict(self.counts_by_direction),
            "qualified_by_direction": dict(self.qualified_by_direction),
            "fit_drawn_by_direction": dict(self.fit_drawn_by_direction),
            "excluded_by_reason": dict(self.excluded_by_reason), "exclusions": [dict(x) for x in self.exclusions],
            "reversal_count": self.reversal_count, "equivalent_count": self.equivalent_count,
            "copied_or_padded_rows": self.copied_or_padded_rows, "training_ready": self.training_ready,
            "next_action": self.next_action, "admission": copy.deepcopy(self.admission),
            "provenance": copy.deepcopy(self.provenance), "accounting": dict(self.accounting),
            "audit": copy.deepcopy(self.audit),
            "training_authorized": False, "runnable": False, "holdout_read": False,
        }

    @property
    def digest(self):
        return digest(self.to_dict())


def mine_fit_errors(
    *,
    project_id,
    reviewer,
    student_model_digest=None,
    policy=None,
    directions=("zh-my", "my-zh"),
    max_fit_per_direction=1000,
    target_pairs_per_direction=256,
    namespace="engineering_fixture",
    registry=None,
    view_ref=None,
    fit_credentials=None,
    fit_credential=None,
    fit_asset=None,
    fit_rows=None,
    allow_cpu_fixture=False,
    c_fit_exclusions=(),
    other_exclusions=(),
    extra_references=None,
    selection_decision=None,
    start_adapter=None,
    start_ref=None,
    student_model=None,
    tokenizer=None,
    prompt_renderer=None,
    student_generator=None,
    student_candidates=None,
    generation_controls=None,
    forbid_fit_source_digests=None,
    require_weights_verified=False,
):
    """D1: mine confirmed frozen-student errors from separately admitted FIT -> PreferenceView.

    Returns a ``PreferenceMiningResult``. On insufficient clear pairs after blind
    review it returns ``status='INSUFFICIENT_PAIRS'`` and ``view=None`` (never pads).
    """
    if not isinstance(project_id, str) or not project_id.strip():
        _fail("INVALID_PROJECT", "project_id required")
    if not callable(reviewer):
        _fail("REVIEWER_REQUIRED", "injected blind reviewer callable is required")
    if isinstance(policy, dict):
        try:
            policy = BlindReviewPolicy(**policy)
        except TypeError as exc:
            raise PreferenceContractError("UNKNOWN_POLICY_PARAMETER", str(exc)) from exc
    policy = policy or BlindReviewPolicy()
    if not isinstance(policy, BlindReviewPolicy):
        _fail("POLICY_REQUIRED", "policy must be BlindReviewPolicy")

    if not isinstance(directions, (list, tuple)) or not directions or \
            any(d not in DIRECTIONS for d in directions) or len(set(directions)) != len(directions):
        _fail("INVALID_DIRECTIONS", "directions must be unique non-empty subset of DIRECTIONS")
    dirs = tuple(sorted(directions))
    if type(max_fit_per_direction) is not int or not (1 <= max_fit_per_direction <= 1000):
        _fail("INVALID_MAX_FIT_BUDGET", "max_fit_per_direction must be int in 1..1000")
    if type(target_pairs_per_direction) is not int or target_pairs_per_direction < 1:
        _fail("INVALID_TARGET_BUDGET", "target_pairs_per_direction must be int >= 1")
    if type(allow_cpu_fixture) is not bool or type(require_weights_verified) is not bool:
        _fail("INVALID_FIXTURE_FLAG", "allow_cpu_fixture and require_weights_verified must be bool")
    forbid_sources = set()
    if forbid_fit_source_digests is not None:
        if not isinstance(forbid_fit_source_digests, (list, tuple, set)):
            _fail("FORBID_FIT_SOURCE_INVALID", "forbid_fit_source_digests must be a sequence of hex64 digests")
        for d in forbid_fit_source_digests:
            _req_hex64(d, "forbid_fit_source_digests")
            forbid_sources.add(d)

    selection_digest = None
    selection_binding_kind = None
    selection_details = None
    if selection_decision is not None:
        if isinstance(selection_decision, SelectionReceipt):
            if selection_decision.namespace != namespace:
                _fail("SELECTION_NAMESPACE_MISMATCH", "SelectionReceipt namespace differs from mining namespace")
            selection_digest = record_identity(selection_decision)
            selection_binding_kind = "contracts.SelectionReceipt"
            selection_details = {
                "namespace": selection_decision.namespace,
                "student_digest": selection_decision.student_digest,
                "teacher_digest": selection_decision.teacher_digest,
                "dev_manifest_digest": selection_decision.dev_manifest_digest,
            }
        elif type(selection_decision) is dict:
            tag_vals = [selection_decision[k] for k in ("port_type", "type", "kind") if selection_decision.get(k) is not None]
            if not tag_vals or any(v != "SelectionDecision" for v in tag_vals):
                _fail("SELECTION_DECISION_UNTYPED",
                      "selection_decision dict must be tagged type/port_type='SelectionDecision' or be a SelectionReceipt")
            if selection_decision.get("project_id") is not None and selection_decision["project_id"] != project_id:
                _fail("CROSS_PROJECT_SELECTION", "selection_decision belongs to another project")
            selection_digest = digest(selection_decision)
            selection_binding_kind = "R6_SelectionDecision_tagged_dict"
            selection_details = {"keys": sorted(selection_decision.keys())}
        else:
            _fail("SELECTION_DECISION_TYPE", "selection_decision must be SelectionReceipt or tagged SelectionDecision dict")

    # --- FIT admission & source rows (admitted via registry OR explicit CPU fixture) ---
    adm_digests = []
    loaded_assets = []
    admission_mode = None
    verified_admission = False
    registry_entries = None
    if fit_credentials is not None or view_ref is not None:
        if registry is None:
            _fail("REGISTRY_REQUIRED_FOR_VIEW_REF", "registry is required for ViewRef/credential admission")
        if fit_credentials is not None and view_ref is not None:
            _fail("AMBIGUOUS_FIT_SOURCE", "pass either view_ref or fit_credentials, not both")
        if fit_credentials is not None:
            if not isinstance(fit_credentials, (list, tuple)) or not fit_credentials:
                _fail("FIT_CREDENTIAL_INVALID", "fit_credentials must be a non-empty list of dicts")
            registry_entries = list(fit_credentials)
        elif isinstance(view_ref, (list, tuple)):
            if not view_ref:
                _fail("FIT_CREDENTIAL_INVALID", "view_ref list must be non-empty")
            registry_entries = [{"view_ref": vr, "credential": fit_credential} for vr in view_ref]
        else:
            registry_entries = [{"view_ref": view_ref, "credential": fit_credential}]

    if registry_entries is not None:
        if fit_rows is not None:
            _fail("AMBIGUOUS_FIT_SOURCE", "raw fit_rows cannot be mixed with registry admission credentials")
        first = registry_entries[0]
        ml_mode = isinstance(first, dict) and "view_ref" in first
        raw_rows = []
        adm_payloads = []
        try:
            for entry in registry_entries:
                if type(entry) is not dict:
                    _fail("FIT_CREDENTIAL_INVALID", "each admission entry must be a dict")
                if ml_mode:
                    if set(entry) - {"view_ref", "credential", "mapping", "protected_credentials"}:
                        _fail("FIT_CREDENTIAL_INVALID", "unknown multilingual admission entry keys")
                    out = registry.load_multilingual_for_training(
                        project_id, entry["view_ref"], credential=entry.get("credential"),
                        mapping=entry.get("mapping"), protected_credentials=entry.get("protected_credentials"))
                    adm = out["admission"]
                    if adm.get("admitted") is not True or adm.get("role") != "FIT" or out.get("data_admission") != "ADMITTED":
                        _fail("FIT_ADMISSION_REFUSED", "multilingual admission did not grant FIT")
                    asset = out["asset"]
                    if getattr(asset, "role", None) != "FIT" or getattr(asset, "kind", None) != "translation":
                        _fail("FIT_ROLE_MISMATCH", "admitted view asset must be FIT translation")
                    loaded_assets.append(asset)
                    adm_digests.append(adm["digest"])
                    adm_payloads.append(adm)
                    raw_rows.extend(list(asset.rows))
                else:
                    if set(entry) - {"vid", "credential", "mapping", "projection"} or "vid" not in entry:
                        _fail("FIT_CREDENTIAL_INVALID", "typed admission entry requires vid and known keys")
                    receipt = registry.verify_training_admission(
                        project_id, entry["vid"], credential=entry.get("credential"),
                        mapping=entry.get("mapping"), projection=entry.get("projection"))
                    if receipt.get("admitted") is not True or receipt.get("role") != "FIT":
                        _fail("FIT_ADMISSION_REFUSED", "typed admission did not grant FIT")
                    asset = registry.load_typed(project_id, entry["vid"])
                    if getattr(asset, "role", None) != "FIT" or getattr(asset, "kind", None) != "translation":
                        _fail("FIT_ROLE_MISMATCH", "admitted typed asset must be FIT translation")
                    loaded_assets.append(asset)
                    adm_digests.append(receipt["receipt_digest"])
                    adm_payloads.append(receipt)
                    raw_rows.extend(list(asset.rows))
        except PreferenceContractError:
            raise
        except Exception as exc:
            raise PreferenceContractError("FIT_ADMISSION_REFUSED", f"registry FIT admission refused: {exc}") from exc

        verified_admission = True
        admission_mode = "MULTILINGUAL_VIEW_REGISTRY" if ml_mode else "TYPED_VERSION_REGISTRY"
        if fit_asset is not None:
            identities = {a.identity for a in loaded_assets}
            if getattr(fit_asset, "identity", None) not in identities:
                _fail("FIT_ASSET_ADMISSION_MISMATCH", "supplied fit_asset is not an admitted loaded asset")
        fit_source_digest = digest(sorted({a.logical_digest for a in loaded_assets}))
        fit_admission_digest = digest({"admission_digests": sorted(adm_digests), "mode": admission_mode})
        admission_authority = sorted({str(p.get("authority")) for p in adm_payloads if p.get("authority")})
    else:
        if fit_rows is not None and fit_asset is not None:
            _fail("AMBIGUOUS_FIT_SOURCE", "pass fit_asset or fit_rows, not both")
        if fit_rows is None and fit_asset is None:
            _fail("FIT_SOURCE_REQUIRED", "an admitted registry view/version or explicit FIT rows are required")
        raw_rows = list(fit_asset.rows) if fit_asset is not None else list(fit_rows)
        if not isinstance(raw_rows, list) or not raw_rows:
            _fail("FIT_ROWS_REQUIRED", "non-empty FIT rows required")
        if fit_asset is not None:
            if getattr(fit_asset, "role", None) != "FIT":
                _fail("FIT_ROLE_MISMATCH", "fit_asset must have role FIT")
            if hasattr(fit_asset, "kind") and fit_asset.kind != "translation":
                _fail("FIT_KIND_MISMATCH", "fit_asset must be a translation asset")
        if allow_cpu_fixture is not True:
            _fail("FIT_ADMISSION_REQUIRED",
                  "in-memory FIT requires separately verified registry admission or explicit allow_cpu_fixture=True")
        admission_mode = "CPU_FIXTURE_EXPLICIT"
        verified_admission = False
        fit_source_digest = getattr(fit_asset, "logical_digest", None) or digest(sorted(digest(_canon_copy(r, "raw_row")) for r in raw_rows))
        _req_hex64(fit_source_digest, "fit_source_digest")
        fit_admission_digest = digest({
            "mode": admission_mode, "fixture_only": True, "verified_admission": False,
            "fit_rows_digest": digest(sorted(digest(_canon_copy(r, "raw_row")) for r in raw_rows)),
        })
        admission_authority = []

    # Same-pool C FIT reuse is refused explicitly before any draw, generation or review.
    fit_source_identities = {fit_source_digest}
    for a in loaded_assets:
        ld = getattr(a, "logical_digest", None)
        if isinstance(ld, str) and _is_hex64(ld):
            fit_source_identities.add(ld)
    overlap_sources = sorted(fit_source_identities & forbid_sources)
    if overlap_sources:
        _fail("FIT_POOL_NOT_INDEPENDENT",
              "D1 mining FIT source is the same pool as C FIT / forbidden source",
              fit_source_identities=overlap_sources)

    # --- Per-row FIT role, split and schema validation (fail closed before any generation) ---
    norm_rows = []
    seen_ids = set()
    eos_token = getattr(tokenizer, "eos_token", None) if tokenizer is not None else None
    for r in raw_rows:
        if type(r) is not dict or r.get("role") != "FIT":
            _fail("FIT_ROLE_MISMATCH", "all FIT mining rows must explicitly carry role='FIT'")
        split = r.get("split")
        if split is not None and str(split).lower() not in ("fit", "train"):
            _fail("FIT_SPLIT_MISMATCH", "FIT mining rows cannot come from non-fit splits")
        for k in ("id", "group", "source", "target"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                _fail("FIT_ROW_INVALID", f"FIT row {k} must be non-empty string")
        if r["id"] != r["id"].strip():
            _fail("FIT_ROW_INVALID", "row id must not have surrounding whitespace")
        if r["direction"] not in DIRECTIONS:
            _fail("INVALID_DIRECTION", "FIT row direction must be in DIRECTIONS")
        if r["id"] in seen_ids:
            _fail("DUPLICATE_FIT_ROW_ID", "duplicate FIT row id", row_id=r["id"])
        seen_ids.add(r["id"])
        fams = r.get("ancestor_families")
        if fams is None:
            fams = [_root_family(project_id, namespace, fit_source_digest, r["group"])]
        if not isinstance(fams, (list, tuple)) or not fams or any(not _is_hex64(f) for f in fams):
            _fail("ANCESTRY_INVALID", "row ancestor_families must be hex64 commitments")
        if eos_token and any(eos_token in r[k] for k in ("source", "target")):
            _fail("EMBEDDED_EOS", "FIT source or target contains EOS token")
        norm_rows.append({
            "id": r["id"], "group": r["group"], "direction": r["direction"],
            "source": r["source"], "target": r["target"],
            "ancestor_families": sorted(set(fams)),
            "semantic_id": r.get("semantic_id"),
        })

    # --- Cross-set homologous isolation against C FIT and protected/history commitments ---
    c_idx = _exclusion_index(c_fit_exclusions, c_pool=True)
    p_idx = _exclusion_index(other_exclusions, c_pool=False)
    cross_set_exclusions = []
    eligible = []
    for r in norm_rows:
        reason = _cross_set_hit(r, c_idx, c_pool=True) or _cross_set_hit(r, p_idx, c_pool=False)
        if reason:
            cross_set_exclusions.append({
                "fit_row_id": r["id"], "group": r["group"], "direction": r["direction"], "reason": reason,
            })
        else:
            eligible.append(r)

    # Deterministic per-direction draw of up to max_fit_per_direction FIT rows (dedup same source).
    drawn_by_dir = {}
    pool_dedup_total = 0
    over_max_fit_total = 0
    for d in dirs:
        cand = sorted(
            [r for r in eligible if r["direction"] == d],
            key=lambda r: (digest(["d1-fit-draw", policy.seed, d, r["id"]]), r["id"]),
        )
        seen_src, deduped, dup_n = set(), [], 0
        for r in cand:
            key = norm_text(r["source"])
            if key in seen_src:
                dup_n += 1
                continue
            seen_src.add(key)
            deduped.append(r)
        pool_dedup_total += dup_n
        over_max_fit_total += max(0, len(deduped) - max_fit_per_direction)
        drawn_by_dir[d] = deduped[:max_fit_per_direction]

    drawn = [r for d in dirs for r in drawn_by_dir[d]]
    drawn_ids = {r["id"] for r in drawn}
    fit_drawn_by_direction = {d: len(drawn_by_dir[d]) for d in dirs}

    # --- Prompt renderer ---
    if prompt_renderer is not None:
        if not callable(prompt_renderer):
            _fail("PROMPT_RENDERER_INVALID", "prompt_renderer must be callable")
        render_prompt = prompt_renderer
    elif tokenizer is not None:
        render_prompt = lambda d, s: render_hymt_prompt(tokenizer, d, s)
    else:
        render_prompt = default_text_prompt

    # --- Student generation (frozen policy; single pass) ---
    gc_in = generation_controls or {}
    if type(gc_in) is not dict or set(gc_in) - {"do_sample", "max_new_tokens"}:
        _fail("GENERATION_CONTROLS_INVALID", "only do_sample/max_new_tokens supported")
    do_sample = gc_in.get("do_sample", False)
    max_new_tokens = gc_in.get("max_new_tokens", 32)
    if do_sample is not False:
        _fail("SAMPLING_NOT_DETERMINISTIC", "D1 student error mining uses one greedy pass (do_sample=False)")
    if type(max_new_tokens) is not int or not (1 <= max_new_tokens <= 1024):
        _fail("GENERATION_CONTROLS_INVALID", "max_new_tokens must be int in 1..1024")
    gcontrols = {"do_sample": False, "max_new_tokens": max_new_tokens, "passes_per_fit_item": 1}

    if student_candidates is not None and student_model is not None:
        _fail("AMBIGUOUS_STUDENT_INPUT",
              "pre-generated student_candidates cannot be combined with student_model (origin of candidates would be ambiguous)")

    weights_before = None
    model_weights_unchanged = None
    candidate_weights_verified = False
    student_candidate_source = None
    student_model_device_str = None
    if student_model is not None:
        try:
            student_model.eval()
        except Exception as exc:
            raise PreferenceContractError("STUDENT_MODEL_INVALID", f"student_model.eval() failed: {exc}") from exc
        weights_before = _model_state_digest(student_model)
        model_weights_unchanged = True
        if student_model_digest is None:
            student_model_digest = weights_before
        elif student_model_digest != weights_before:
            _fail("STUDENT_MODEL_DIGEST_MISMATCH",
                  "supplied student_model_digest disagrees with actual student_model state digest")

    if student_model_digest is None or not _is_hex64(student_model_digest):
        _fail("STUDENT_MODEL_DIGEST_REQUIRED", "student_model_digest must be a hex64 policy identity")

    if require_weights_verified and (
            student_model is None or tokenizer is None or
            student_candidates is not None or student_generator is not None):
        _fail("FROZEN_STUDENT_UNVERIFIED",
              "require_weights_verified demands in-memory student_model+tokenizer generation")

    if student_candidates is not None and student_generator is not None:
        _fail("AMBIGUOUS_STUDENT_INPUT", "pass student_candidates or student_generator, not both")

    student_model_training_flag = None
    raw_cands_by_id = None
    eligible_ids = {r["id"] for r in eligible}
    if student_candidates is not None:
        student_candidate_source = "CALLER_PRE_GENERATED_CANDIDATES"
        raw_cands_by_id = _student_candidates_from_iterable(student_candidates, eligible_ids)
    elif student_generator is not None:
        student_candidate_source = "CALLER_STUDENT_GENERATOR_CALLBACK"
        if not callable(student_generator):
            _fail("STUDENT_GENERATOR_INVALID", "student_generator must be callable")
        prompt_items = [{"id": r["id"], "direction": r["direction"], "source": r["source"]} for r in drawn]
        try:
            gen_out = student_generator(copy.deepcopy(prompt_items))
        except Exception as exc:
            raise PreferenceContractError("STUDENT_GENERATION_FAILED", f"student_generator raised: {type(exc).__name__}: {exc}") from exc
        raw_cands_by_id = _student_candidates_from_iterable(gen_out, drawn_ids)
    elif student_model is not None and tokenizer is not None:
        import torch

        student_candidate_source = "INTERNAL_MODEL_GREEDY_GENERATE"
        params_list = list(student_model.parameters())
        if not params_list:
            _fail("STUDENT_MODEL_NO_PARAMETERS", "student_model has no parameters to determine generation device")
        param_devices = {p.device for p in params_list}
        if len(param_devices) != 1:
            _fail("STUDENT_DEVICE_AMBIGUOUS", "student_model parameters span multiple devices")
        model_device = next(iter(param_devices))
        student_model_device_str = str(model_device)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        gen_cands = []
        student_model.eval()
        try:
            with torch.inference_mode():
                for r in drawn:
                    p_text = render_prompt(r["direction"], r["source"])
                    ids = tokenizer(p_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
                    ids = ids.to(device=model_device, dtype=torch.long)
                    att_mask = torch.ones_like(ids, dtype=torch.long, device=model_device)
                    if ids.device != model_device or att_mask.device != model_device:
                        _fail("STUDENT_INPUT_DEVICE_MISMATCH", "student generation inputs not on model device")
                    out = student_model.generate(
                        input_ids=ids, attention_mask=att_mask,
                        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                        pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id)
                    new_ids = out[0][ids.shape[1]:].detach().cpu()
                    text = tokenizer.decode(new_ids, skip_special_tokens=True)
                    gen_cands.append({
                        "id": r["id"], "text": text,
                        "status": "COMPLETE" if int(new_ids.numel()) > 0 and bool(text.strip()) else "FAILED",
                        "finish_reason": "COMPLETE" if int(tokenizer.eos_token_id) in new_ids.tolist() else "LENGTH",
                    })
        except PreferenceContractError:
            raise
        except Exception as exc:
            raise PreferenceContractError(
                "STUDENT_GENERATION_FAILED", f"student_model.generate failed: {type(exc).__name__}: {exc}") from exc
        raw_cands_by_id = _student_candidates_from_iterable(gen_cands, drawn_ids)
        candidate_weights_verified = True
    else:
        _fail("STUDENT_CANDIDATES_REQUIRED",
              "supply student_candidates, student_generator, or student_model with tokenizer")

    if student_model is not None:
        student_model_training_flag = bool(getattr(student_model, "training", False))
        weights_after = _model_state_digest(student_model)
        if weights_after != weights_before:
            model_weights_unchanged = False
            _fail("STUDENT_WEIGHTS_CHANGED", "frozen student weights changed during D1 error generation")
        if student_model_training_flag:
            _fail("STUDENT_NOT_EVAL_MODE", "student model left training mode during error generation")

    # Verify candidate model_digest bindings before pairing.
    for cid, c in raw_cands_by_id.items():
        md = c.get("model_digest")
        if md is not None and md != student_model_digest:
            _fail("STUDENT_CANDIDATE_MODEL_MISMATCH",
                  "student candidate model_digest disagrees with frozen student policy identity",
                  candidate_id=cid)

    unused_candidate_count = sum(1 for cid in raw_cands_by_id if cid not in drawn_ids)
    gen_digest = digest({
        "controls": gcontrols, "student_model_digest": student_model_digest,
        "weights_state_digest": weights_before,
        "candidate_digests": sorted(
            (cid, digest(c["text"]), c.get("status", "COMPLETE")) for cid, c in raw_cands_by_id.items()),
    })

    # --- Cross-reference extras and pseudo-negative guards, then blind review ---
    extra_refs = {}
    if extra_references is not None:
        if type(extra_references) is not dict:
            _fail("EXTRA_REFERENCES_INVALID", "extra_references must be dict of fit_row_id -> list[str]")
        for k, vals in extra_references.items():
            if not isinstance(vals, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in vals):
                _fail("EXTRA_REFERENCES_INVALID", "extra reference lists must contain non-empty strings")
            extra_refs[k] = {norm_text(x) for x in vals}

    review_exclusions = []
    post_draw_counter = Counter()
    cross_counter = Counter(x["reason"] for x in cross_set_exclusions)
    qualifying = {d: [] for d in dirs}
    audit_items = []
    reversal_count = 0
    equivalent_count = 0
    reviewed_pairs_count = 0

    # Iterate in deterministic fit draw order (dirs sorted, within dir deterministic hash order).
    for r in drawn:
        c = raw_cands_by_id.get(r["id"])
        if c is None:
            reason = "STUDENT_CANDIDATE_MISSING"
            review_exclusions.append({"fit_row_id": r["id"], "group": r["group"], "direction": r["direction"], "reason": reason})
            post_draw_counter[reason] += 1
            audit_items.append({"fit_row_id": r["id"], "outcome": "excluded", "stage": "student_generation", "reason": reason})
            continue
        st_status = c.get("status", "COMPLETE")
        st_text = c["text"].strip() if isinstance(c["text"], str) else ""
        if st_status != "COMPLETE" or not st_text:
            reason = "STUDENT_GENERATION_NOT_COMPLETE"
            review_exclusions.append({"fit_row_id": r["id"], "group": r["group"], "direction": r["direction"], "reason": reason})
            post_draw_counter[reason] += 1
            audit_items.append({"fit_row_id": r["id"], "outcome": "excluded", "stage": "student_generation", "reason": reason})
            continue

        ref_text = r["target"]
        # Deterministic pseudo-negative / equivalence pre-guards.
        pre_reason = None
        if norm_text(st_text) == norm_text(ref_text):
            pre_reason = "PSEUDO_NEGATIVE_NORMALIZED_IDENTICAL"
        elif norm_text(st_text) in extra_refs.get(r["id"], set()):
            pre_reason = "PSEUDO_NEGATIVE_VALID_ALT_REFERENCE"
        elif policy.use_chrf_prefilter:
            if _numbers(st_text) == _numbers(ref_text) and _has_same_negation(st_text, ref_text) and \
                    _chrf_score(st_text, ref_text) >= policy.equivalence_chrf_threshold:
                pre_reason = "PSEUDO_NEGATIVE_HIGH_SIMILARITY"

        if pre_reason is not None:
            review_exclusions.append({"fit_row_id": r["id"], "group": r["group"], "direction": r["direction"], "reason": pre_reason})
            post_draw_counter[pre_reason] += 1
            audit_items.append({
                "fit_row_id": r["id"], "outcome": "excluded_prefilter", "stage": "pre_review",
                "reason": pre_reason, "student_text_digest": digest(st_text), "ref_text_digest": digest(ref_text),
            })
            continue

        # Blind A/B assignment by deterministic keyed hash parity.
        side_bit = int(digest(["ab-side", policy.seed, r["id"]]), 16) & 1
        if side_bit == 0:
            option_a, option_b, a_role = ref_text, st_text, "reference"
        else:
            option_a, option_b, a_role = st_text, ref_text, "student"
        b_role = "student" if a_role == "reference" else "reference"
        pbody = {
            "schema": BLIND_PACKET_SCHEMA,
            "packet_id": "bp-" + digest(["bp-id", project_id, r["id"]])[:24],
            "direction": r["direction"], "source": r["source"],
            "option_a": option_a, "option_b": option_b,
        }
        packet = {**pbody, "packet_digest": digest(pbody)}
        if set(packet.keys()) != _PACKET_KEYS:
            _fail("BLIND_PACKET_SCHEMA", "blind packet must contain exactly the 7 anonymized fields")

        try:
            raw_verdict = reviewer(loads(canonical(packet).decode("utf-8")))
        except PreferenceContractError:
            raise
        except Exception as exc:
            raise PreferenceContractError("BLIND_REVIEWER_FAILED", f"reviewer callback raised: {exc}") from exc
        verdict = _validate_verdict(raw_verdict, packet["packet_digest"])
        reviewed_pairs_count += 1
        vd = digest(verdict)
        vname = verdict["verdict"]

        outcome, reason = None, None
        if vname == "EQUIVALENT":
            outcome, reason = "excluded", "BLIND_EQUIVALENT"
            equivalent_count += 1
        elif vname == "UNCLEAR":
            outcome, reason = "excluded", "BLIND_UNCLEAR"
        elif vname == "BOTH_WRONG":
            outcome, reason = "excluded", "BLIND_BOTH_WRONG"
        else:
            winner_role = a_role if vname == "A_BETTER" else b_role
            if winner_role == "student":
                # 优劣反转: reviewer prefers student over reference -> reference is NOT preferred;
                # never keep (chosen=ref, rejected=student) and never silently auto-flip.
                outcome, reason = "excluded_reversal", "BLIND_REFERENCE_WORSE_THAN_STUDENT"
                reversal_count += 1
            else:
                chosen, rejected = ref_text, st_text
                error_types = sorted(set(infer_error_signals(r["source"], chosen, rejected)) |
                                     set(verdict.get("error_types") or [])) or ["review_confirmed_semantic_error"]
                pair_id = "pp-" + digest(["pair-id", project_id, r["id"], digest(chosen), digest(rejected)])[:24]
                fams = list(r["ancestor_families"])
                if r["group"] and _root_family(project_id, namespace, fit_source_digest, r["group"]) not in fams:
                    fams = sorted(set(fams + [_root_family(project_id, namespace, fit_source_digest, r["group"])]))
                prow = {
                    "id": pair_id, "pair_id": pair_id, "fit_row_id": r["id"], "group": r["group"],
                    "role": "FIT", "origin": "d1_blind_fit_error",
                    "ancestor_families": fams, "direction": r["direction"],
                    "source": r["source"], "prompt": render_prompt(r["direction"], r["source"]),
                    "chosen": chosen, "rejected": rejected,
                    "chosen_kind": "fit_reference", "rejected_kind": "student_error",
                    "error_types": error_types,
                    "review_packet_digest": packet["packet_digest"], "review_verdict_digest": vd,
                }
                prio = 0 if set(error_types) & set(PRIORITY_ERROR_TYPES) else 1
                skey = (prio, digest(["pair-select", policy.seed, r["id"]]), r["id"])
                qualifying[r["direction"]].append((skey, prow))

        if outcome is not None:
            review_exclusions.append({"fit_row_id": r["id"], "group": r["group"], "direction": r["direction"], "reason": reason})
            post_draw_counter[reason] += 1
        audit_items.append({
            "fit_row_id": r["id"], "outcome": outcome or "qualified_for_budget",
            "stage": "blind_review", "reason": reason,
            "packet_id": packet["packet_id"], "packet_digest": packet["packet_digest"],
            "option_a_digest": digest(option_a), "option_b_digest": digest(option_b),
            "a_origin": a_role, "verdict": vname, "verdict_digest": vd, "reviewer_id": verdict["reviewer_id"],
        })

    # Select budget per direction (no copy/repeat padding).
    selected_by_dir = {}
    surplus_total = 0
    for d in dirs:
        q = sorted(qualifying[d], key=lambda item: item[0])
        chosen_slice = [prow for _, prow in q[:target_pairs_per_direction]]
        selected_by_dir[d] = chosen_slice
        surplus_total += max(0, len(q) - target_pairs_per_direction)
        # Record surplus audit linkage without losing provenance.
        selected_ids = {p["pair_id"] for p in chosen_slice}
        for _, prow in q:
            if prow["pair_id"] not in selected_ids:
                for a in audit_items:
                    if a.get("fit_row_id") == prow["fit_row_id"] and a.get("stage") == "blind_review":
                        a["outcome"] = "not_selected_surplus"

    shortfall = {d: max(0, target_pairs_per_direction - len(selected_by_dir[d])) for d in dirs}
    merged_counts = Counter(cross_counter)
    merged_counts.update(post_draw_counter)
    excluded_by_reason = dict(sorted(merged_counts.items()))

    counts_by_direction = {d: len(selected_by_dir[d]) for d in dirs}
    qualified_by_direction = {d: len(qualifying[d]) for d in dirs}
    all_selected = [p for d in dirs for p in selected_by_dir[d]]

    cross_set_exclusions = sorted(cross_set_exclusions, key=lambda x: x["fit_row_id"])
    review_exclusions = sorted(review_exclusions, key=lambda x: x["fit_row_id"])
    all_exclusions = cross_set_exclusions + review_exclusions
    accounting = {
        "input_fit_rows": len(norm_rows),
        "cross_set_excluded": len(cross_set_exclusions),
        "pool_dedup_excluded": pool_dedup_total,
        "fit_selected_for_mining": len(drawn),
        "selected_fit_total": len(drawn),
        "reviewed_blind_packets": reviewed_pairs_count,
        "accepted": len(all_selected),
        "excluded_after_fit_draw": len(review_exclusions),
        "surplus_qualified_not_selected": surplus_total,
        "selected_fit_reconciled": (
            len(review_exclusions) + len(all_selected) + surplus_total == len(drawn)),
        "outside_requested_directions": sum(1 for r in eligible if r["direction"] not in dirs),
        "over_max_fit_not_drawn": over_max_fit_total,
        "cross_set_reconciled": (
            len(cross_set_exclusions) + pool_dedup_total + len(drawn)
            + sum(1 for r in eligible if r["direction"] not in dirs)
            + over_max_fit_total) == len(norm_rows),
    }
    if not accounting["selected_fit_reconciled"] or not accounting["cross_set_reconciled"]:
        _fail("DENOMINATOR_RECONCILIATION_FAILED", "internal denominator accounting does not reconcile",
              accounting=accounting)

    review_bundle_digest = digest({
        "policy": policy.body(), "audit": audit_items,
        "verdicts_digest_only": True,
    })

    admission_info = {
        "admission_mode": admission_mode, "verified_admission": verified_admission,
        "fit_admission_digest": fit_admission_digest, "fit_source_digest": fit_source_digest,
        "data_admission": "ADMITTED" if verified_admission else "UNKNOWN",
        "authorities": admission_authority, "allow_cpu_fixture": allow_cpu_fixture,
        "fixture_only": not verified_admission,
        "fit_source_identities": sorted(fit_source_identities),
    }
    provenance = {
        "project_id": project_id, "namespace": namespace,
        "input_fit_rows_digest": digest([{k: r[k] for k in ("id", "group", "direction", "source", "target")} for r in sorted(norm_rows, key=lambda r: r["id"])]),
        "unused_supplied_candidate_count": unused_candidate_count,
        "fit_source_digest": fit_source_digest, "fit_admission_digest": fit_admission_digest,
        "student_model_digest": student_model_digest,
        "student_weights_state_digest": weights_before,
        "student_candidate_source": student_candidate_source,
        "model_weights_unchanged_verified": model_weights_unchanged,
        "candidate_weights_verified": candidate_weights_verified,
        "weights_verified_during_mining": candidate_weights_verified,
        "student_model_device": student_model_device_str,
        "student_training_flag_after_generation": student_model_training_flag,
        "generation_digest": gen_digest, "generation_controls": gcontrols,
        "review_policy_digest": policy.digest, "review_policy": policy.body(),
        "review_bundle_digest": review_bundle_digest,
        "selection_digest": selection_digest,
        "reviewed_blind_packets": reviewed_pairs_count,
        "independent_human_certification": False,
        "reviewer_authenticity": "IN_PROCESS_CALLBACK_INTERFACE_BLIND_DECLARED_NOT_AUTHENTICATED",
    }

    if any(shortfall.values()):
        return PreferenceMiningResult(
            status="INSUFFICIENT_PAIRS", project_id=project_id,
            reason="INSUFFICIENT_CLEAR_PREFERENCE_PAIRS", view=None,
            shortfall_by_direction=shortfall, counts_by_direction=counts_by_direction,
            qualified_by_direction=qualified_by_direction, fit_drawn_by_direction=fit_drawn_by_direction,
            excluded_by_reason=excluded_by_reason, exclusions=tuple(all_exclusions),
            reversal_count=reversal_count, equivalent_count=equivalent_count,
            copied_or_padded_rows=0, training_ready=False,
            next_action="ADMIT_MORE_INDEPENDENT_FIT_AND_BLIND_REVIEW_NO_COPY_PADDING",
            admission=admission_info, provenance=provenance, accounting=accounting,
            audit={"pairs": audit_items},
        )

    # Canonical storage sorted by pair_id; sample_order interleaves directions deterministically.
    canonical_rows = sorted(all_selected, key=lambda r: r["pair_id"])
    per_dir_pids = {d: sorted(p["pair_id"] for p in selected_by_dir[d]) for d in dirs}
    order_pids = []
    for i in range(target_pairs_per_direction):
        for d in dirs:
            order_pids.append(per_dir_pids[d][i])

    start_weights_digest = None
    start_mode = "base"
    start_ref_digest = None
    if start_adapter is not None:
        from ...adapters.training.native_hf import inspect_start_adapter

        if hasattr(start_adapter, "artifact_digest") and hasattr(start_adapter, "path"):
            start_adapter.verify()
            start_weights_digest = start_adapter.artifact_digest
            info = inspect_start_adapter(start_adapter.path)
        elif isinstance(start_adapter, (str, bytes)) or hasattr(start_adapter, "__fspath__"):
            info = inspect_start_adapter(str(start_adapter))
            start_weights_digest = info["dir_digest"]
        else:
            _fail("START_ADAPTER_INVALID", "start_adapter must be 06C Adapter or local adapter directory")
        if info["dir_digest"] != start_weights_digest:
            _fail("START_ADAPTER_DIGEST_MISMATCH", "start_adapter digest does not match adapter dir digest")
        start_mode = "adapter_warm_start"
    if start_ref is not None:
        from ...contracts.studio import StartRef
        sr = StartRef.from_dict(start_ref, project_id=project_id) if not isinstance(start_ref, StartRef) else start_ref
        if sr.project_id != project_id:
            _fail("CROSS_PROJECT_START_REF", "StartRef project_id differs from mining project")
        start_ref_digest = sr.digest
        if start_weights_digest is None and sr.content_digest is not None:
            # Explicit StartRef pin binds warm-start content identity for downstream D2 pinning.
            start_weights_digest = sr.content_digest
            start_mode = "adapter_warm_start"
        elif start_weights_digest is not None and sr.content_digest is not None and \
                sr.content_digest != start_weights_digest:
            _fail("START_REF_CONTENT_MISMATCH", "StartRef content_digest disagrees with start_adapter artifact_digest")

    view = PreferenceView.create(
        project_id=project_id, namespace=namespace, rows=canonical_rows, sample_order=tuple(order_pids),
        fit_source_digest=fit_source_digest, fit_admission_digest=fit_admission_digest,
        admission_mode=admission_mode, verified_admission=verified_admission,
        student_model_digest=student_model_digest, generation_digest=gen_digest,
        review_policy_digest=policy.digest, review_bundle_digest=review_bundle_digest,
        start_mode=start_mode, start_weights_digest=start_weights_digest, start_ref_digest=start_ref_digest,
        selection_digest=selection_digest, selection_binding_kind=selection_binding_kind,
        target_pairs_per_direction=target_pairs_per_direction, max_fit_per_direction=max_fit_per_direction,
    )
    return PreferenceMiningResult(
        status="READY", project_id=project_id, reason=None, view=view,
        shortfall_by_direction=shortfall, counts_by_direction=counts_by_direction,
        qualified_by_direction=qualified_by_direction, fit_drawn_by_direction=fit_drawn_by_direction,
        excluded_by_reason=excluded_by_reason, exclusions=tuple(all_exclusions),
        reversal_count=reversal_count, equivalent_count=equivalent_count,
        copied_or_padded_rows=0, training_ready=True,
        next_action="READY_FOR_D2_MATCHED_CHOSEN_SFT_VS_CPO",
        admission=admission_info, provenance=provenance, accounting=accounting,
        audit={"pairs": audit_items},
    )


def _has_same_negation(a, b):
    from .multilingual import has_negation
    return has_negation(a) == has_negation(b)
