"""R6 03C multilingual view value objects, commitments and quality checks.

Pure, deterministic and CPU-only. Nothing in this module grants training or
execution authorization: ``ViewRef`` pins direction, domain, role, sampling,
partition and mapping identity; ``Admission`` records a verification decision
whose credential checks live in ``data.typed_registry``. Quality checkers emit
structured codes and never copy sentence text into issue details.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

from ...contracts import ROLES, canonical, digest, loads, require, ContractError

VIEW_KIND = "dataset_view"
ADMISSION_SCHEMA = "xmodel-ext-multilingual-admission-v1"
QUALITY_POLICY_VERSION = "ml-quality-amount-time-negation-loanword-v1"
PROTECTED_ROLES = frozenset({"DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"})
DEFAULT_ROLE_SPLITS = {
    "FIT": ("train",),
    "DEV_SELECTION": ("dev",),
    "INDEPENDENT_EVAL": ("test",),
    "RETENTION": ("cal",),
}

_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_VIEW_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_ID_RE = re.compile(r"[a-zA-Z0-9_.:-]+\Z")
_LANG_PART_RE = re.compile(r"[a-z]{2,3}\Z")
_PROJECT_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_SPLITS = frozenset({"train", "cal", "dev", "diagnostic", "test", "unassigned"})


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def valid_pair_code(direction):
    if not isinstance(direction, str):
        return False
    parts = direction.split("-")
    return (len(parts) == 2 and all(_LANG_PART_RE.fullmatch(p) is not None for p in parts)
            and parts[0] != parts[1])


def _require_hex64(v, label):
    require(_is_hex64(v), "invalid sha256 for " + label)


def _check_project_id(project_id):
    require(isinstance(project_id, str) and _PROJECT_RE.fullmatch(project_id) is not None
            and project_id not in {".", ".."}, "invalid project_id")


def _json_copy(value):
    try:
        raw = canonical(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("value must be canonical JSON with finite numbers") from exc
    return loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# Isolation commitments (hashes only; never carry plaintext protected body).
# ---------------------------------------------------------------------------

def semantic_commitment(semantic_id):
    require(isinstance(semantic_id, str) and bool(semantic_id), "semantic_id required")
    return digest(["ml-semantic-v1", semantic_id])


def family_commitment(family_id):
    require(isinstance(family_id, str) and bool(family_id), "family_id required")
    return digest(["ml-family-v1", family_id])


def text_commitment(text):
    require(isinstance(text, str) and bool(text.strip()), "text required for commitment")
    return digest(["ml-text-v1", _norm(text)])


def ml_partition_digest(role, partition):
    require(role in ROLES and isinstance(partition, str) and bool(partition),
            "role and partition required")
    return digest({"schema": "ml-view-partition-v1", "role": role, "partition": partition})


# ---------------------------------------------------------------------------
# ViewRef and Admission immutable value objects.
# ---------------------------------------------------------------------------

_VIEW_FIELDS = (
    "project_id", "kind", "id", "revision", "dataset_id", "dataset_revision",
    "dataset_digest", "direction", "domain", "role", "sampling", "partition",
    "partition_digest", "mapping_digest",
)


@dataclass(frozen=True, slots=True)
class ViewRef:
    """Immutable view reference pinning L2 view identity fields.

    Pins project_id/kind/id/revision/digest plus dataset revision identity,
    direction, domain, role, sampling, partition and mapping identity. Digest is
    ``contracts.digest`` over all non-digest fields.
    """

    project_id: str
    id: str
    revision: int
    dataset_id: str
    dataset_revision: int
    dataset_digest: str
    direction: str
    domain: str
    role: str
    sampling: dict
    partition: str
    partition_digest: str
    mapping_digest: str
    digest: str
    kind: str = VIEW_KIND

    def __post_init__(self):
        _check_project_id(self.project_id)
        require(self.kind == VIEW_KIND, "invalid ViewRef kind")
        require(isinstance(self.id, str) and _VIEW_ID_RE.fullmatch(self.id) is not None,
                "invalid ViewRef id")
        require(type(self.revision) is int and self.revision >= 1, "invalid ViewRef revision")
        require(isinstance(self.dataset_id, str) and bool(self.dataset_id)
                and len(self.dataset_id) <= 128, "invalid dataset_id")
        require(type(self.dataset_revision) is int and self.dataset_revision >= 1,
                "invalid dataset_revision")
        for k in ("dataset_digest", "partition_digest", "mapping_digest", "digest"):
            _require_hex64(getattr(self, k), k)
        require(valid_pair_code(self.direction), "invalid ViewRef direction")
        require(isinstance(self.domain, str) and 0 < len(self.domain.strip()) <= 120,
                "invalid ViewRef domain")
        require(isinstance(self.role, str) and self.role in ROLES, "invalid ViewRef role")
        require(type(self.sampling) is dict, "ViewRef sampling must be mapping")
        s = _json_copy(self.sampling)
        object.__setattr__(self, "sampling", s)
        require(isinstance(self.partition, str) and 0 < len(self.partition.strip()) <= 256,
                "invalid ViewRef partition")
        require(digest(self.body()) == self.digest, "ViewRef digest mismatch")

    @property
    def schema_version(self):
        return 1

    @property
    def identity(self):
        return self.digest

    @property
    def directions(self):
        return (self.direction,)

    def dataset_ref(self):
        return {"project_id": self.project_id, "kind": "dataset", "id": self.dataset_id,
                "revision": self.dataset_revision, "digest": self.dataset_digest}

    @property
    def dataset(self):
        return self.dataset_ref()

    @property
    def sampling_digest(self):
        return digest(self.sampling)

    def ref(self):
        return {"project_id": self.project_id, "kind": self.kind, "id": self.id,
                "revision": self.revision, "digest": self.digest}

    def body(self):
        d = {k: getattr(self, k) for k in _VIEW_FIELDS if k != "kind"}
        d["kind"] = self.kind
        d["sampling"] = _json_copy(self.sampling)
        return {k: d[k] for k in _VIEW_FIELDS}

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    @classmethod
    def create(cls, **kwargs):
        kw = dict(kwargs)
        kw.setdefault("kind", VIEW_KIND)
        body = {k: _json_copy(kw[k]) if k == "sampling" else kw[k] for k in _VIEW_FIELDS}
        d = digest(body)
        if "digest" in kw and kw["digest"] is not None:
            require(kw["digest"] == d, "supplied ViewRef digest does not match body")
        return cls(**body, digest=d)

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "ViewRef dict required")
        expected = set(_VIEW_FIELDS) | {"digest"}
        require(set(value) == expected, "ViewRef fields mismatch")
        obj = cls(**{k: value[k] for k in _VIEW_FIELDS}, digest=value["digest"])
        require(obj.to_dict() == _json_copy(value), "ViewRef noncanonical dict")
        return obj

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    def __contains__(self, key):
        return key in self.to_dict()

    def __hash__(self):
        return hash(self.digest)


_ADM_FIELDS = (
    "schema", "project_id", "role", "dataset_digest", "projection_digest",
    "view_digests", "directions", "admitted", "decision", "data_admission",
    "reasons", "reason_details", "checks", "authority", "credential_id",
)
_ADM_DECISIONS = frozenset({"ADMITTED", "ISOLATION_VERIFIED", "PENDING", "REJECTED"})
_ADM_DATA_STATES = frozenset({"ADMITTED", "ISOLATION_VERIFIED", "UNKNOWN"})
_ADM_EXTRA_FALSE = ("training_authorized", "runnable", "execution_blocked")


@dataclass(frozen=True, slots=True)
class Admission:
    """Immutable data-admission / protected-isolation decision receipt.

    ``admitted`` means FIT data admission passed (for role FIT) or protected
    isolation credential verification passed (for protected roles). It NEVER
    authorizes GPU or training execution: ``training_authorized`` stays False.
    ``reasons`` holds exact machine-readable codes; ``reason_details`` holds
    structured explanations without protected plaintext.
    """

    project_id: str
    role: str
    dataset_digest: str
    projection_digest: str
    view_digests: tuple
    directions: tuple
    admitted: bool
    decision: str
    data_admission: str
    reasons: tuple
    reason_details: tuple
    checks: dict
    digest: str
    authority: str | None = None
    credential_id: str | None = None
    schema: str = ADMISSION_SCHEMA

    def __post_init__(self):
        _check_project_id(self.project_id)
        require(self.schema == ADMISSION_SCHEMA, "unsupported Admission schema")
        require(self.role in ROLES, "invalid Admission role")
        _require_hex64(self.dataset_digest, "dataset_digest")
        _require_hex64(self.projection_digest, "projection_digest")
        _require_hex64(self.digest, "digest")
        vd = tuple(self.view_digests)
        require(type(self.view_digests) in (list, tuple) and all(_is_hex64(x) for x in vd),
                "invalid view_digests")
        dirs = tuple(self.directions)
        require(type(self.directions) in (list, tuple) and bool(dirs)
                and all(valid_pair_code(d) for d in dirs) and len(set(dirs)) == len(dirs),
                "invalid Admission directions")
        rs = tuple(self.reasons)
        require(type(self.reasons) in (list, tuple)
                and all(isinstance(r, str) and bool(r.strip()) for r in rs)
                and len(set(rs)) == len(rs), "invalid Admission reasons")
        rd = tuple(_json_copy(x) for x in self.reason_details)
        require(type(self.reason_details) in (list, tuple) and all(type(x) is dict for x in rd),
                "invalid reason_details")
        require(type(self.admitted) is bool, "admitted must be bool")
        require(self.decision in _ADM_DECISIONS, "invalid Admission decision")
        require(self.data_admission in _ADM_DATA_STATES, "invalid data_admission")
        require(self.admitted or self.decision in {"PENDING", "REJECTED"},
                "non-admitted decision must be PENDING or REJECTED")
        require(not self.admitted or not rs, "admitted Admission cannot carry rejection reasons")
        require(type(self.checks) is dict, "checks must be mapping")
        c = _json_copy(self.checks)
        require(c.get("training_authorized", False) is False, "Admission cannot authorize execution")
        for k in ("authority", "credential_id"):
            v = getattr(self, k)
            require(v is None or (isinstance(v, str) and bool(v.strip()) and len(v) <= 128),
                    "invalid " + k)
        object.__setattr__(self, "view_digests", vd)
        object.__setattr__(self, "directions", dirs)
        object.__setattr__(self, "reasons", rs)
        object.__setattr__(self, "reason_details", rd)
        object.__setattr__(self, "checks", c)
        require(digest(self.body()) == self.digest, "Admission digest mismatch")

    def body(self):
        return {
            "schema": self.schema, "project_id": self.project_id, "role": self.role,
            "dataset_digest": self.dataset_digest, "projection_digest": self.projection_digest,
            "view_digests": list(self.view_digests), "directions": list(self.directions),
            "admitted": self.admitted, "decision": self.decision,
            "data_admission": self.data_admission, "reasons": list(self.reasons),
            "reason_details": [_json_copy(x) for x in self.reason_details],
            "checks": _json_copy(self.checks), "authority": self.authority,
            "credential_id": self.credential_id,
        }

    @property
    def receipt_digest(self):
        return self.digest

    @property
    def view_digest(self):
        return self.view_digests[0] if len(self.view_digests) == 1 else digest(list(self.view_digests))

    @property
    def direction(self):
        return self.directions[0] if len(self.directions) == 1 else None

    def to_dict(self):
        return {
            **self.body(), "digest": self.digest,
            "view_digest": self.view_digest, "direction": self.direction,
            "fit_data_admitted": bool(self.role == "FIT" and self.admitted),
            "isolation_verified": bool(
                self.admitted and self.role in PROTECTED_ROLES
                and self.checks.get("isolation_verified") is True),
            "training_authorized": False, "runnable": False, "execution_blocked": True,
            "includes_row_data": False, "includes_reference_text": False,
            "sealed_body_read": False,
        }

    @classmethod
    def create(cls, *, project_id, role, dataset_digest, projection_digest, directions,
               admitted, decision=None, data_admission=None, reasons=(), reason_details=(),
               checks=None, view_digests=(), authority=None, credential_id=None, digest_value=None):
        reasons = list(dict.fromkeys(reasons))
        if admitted:
            reasons = []
            reason_details = []
        if decision is None:
            decision = ("ISOLATION_VERIFIED" if (admitted and role in PROTECTED_ROLES)
                        else "ADMITTED" if admitted
                        else "PENDING" if role == "FIT" and list(reasons) == ["FIT_CREDENTIAL_MISSING"]
                        else "REJECTED")
        if data_admission is None:
            data_admission = ("ADMITTED" if (admitted and role == "FIT")
                              else "ISOLATION_VERIFIED" if admitted else "UNKNOWN")
        c = {"training_authorized": False}
        if checks:
            c.update(_json_copy(checks))
            c["training_authorized"] = False
        body = {
            "schema": ADMISSION_SCHEMA, "project_id": project_id, "role": role,
            "dataset_digest": dataset_digest, "projection_digest": projection_digest,
            "view_digests": list(view_digests), "directions": list(directions),
            "admitted": bool(admitted), "decision": decision, "data_admission": data_admission,
            "reasons": reasons, "reason_details": [_json_copy(x) for x in reason_details],
            "checks": c, "authority": authority, "credential_id": credential_id,
        }
        d = digest(body)
        if digest_value is not None:
            require(digest_value == d, "supplied Admission digest mismatch")
        return cls(project_id=project_id, role=role, dataset_digest=dataset_digest,
                   projection_digest=projection_digest, view_digests=tuple(view_digests),
                   directions=tuple(directions), admitted=bool(admitted), decision=decision,
                   data_admission=data_admission, reasons=tuple(reasons),
                   reason_details=tuple(body["reason_details"]), checks=c, digest=d,
                   authority=authority, credential_id=credential_id)

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "Admission dict required")
        for k in _ADM_EXTRA_FALSE:
            if k in value:
                require(value[k] is False, "Admission dict claims execution authorization")
        if "fit_data_admitted" in value:
            require(value["fit_data_admitted"] == bool(value.get("role") == "FIT" and value.get("admitted")),
                    "fit_data_admitted mismatch")
        expected = set(_ADM_FIELDS) | {"digest", "view_digest", "direction", "fit_data_admitted",
                                      "isolation_verified", *_ADM_EXTRA_FALSE,
                                      "includes_row_data", "includes_reference_text",
                                      "sealed_body_read"}
        require(set(value) <= expected and set(_ADM_FIELDS) <= set(value) and "digest" in value,
                "Admission fields mismatch")
        obj = cls(**{k: value[k] for k in _ADM_FIELDS}, digest=value["digest"])
        require(obj.to_dict() == value, "Admission dict derived field mismatch")
        return obj

    def __bool__(self):
        return self.admitted

    def __hash__(self):
        return hash(self.digest)

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


@dataclass(frozen=True, slots=True)
class MultilingualViewResult:
    """Result of ``datasetRev + projection + role -> ViewRef(s) + Admission``.

    Supports single-direction ``.view_ref`` and multi-direction ``.view_refs``.
    ``direction_rows`` and ``direction_mappings`` are populated for FIT candidate
    views only; protected roles always keep them empty (no body read/materialized).
    """

    project_id: str
    role: str
    dataset_digest: str
    directions: tuple
    view_refs: dict
    admissions: dict
    admission: Admission
    gaps: dict
    coverage: dict
    quality_rejections: tuple
    isolation_summary: dict
    manifests: dict
    direction_rows: dict
    direction_mappings: dict

    def __post_init__(self):
        object.__setattr__(self, "directions", tuple(self.directions))
        for k in ("view_refs", "admissions", "gaps", "manifests", "direction_rows",
                  "direction_mappings"):
            object.__setattr__(self, k, dict(getattr(self, k)))
        object.__setattr__(self, "quality_rejections", tuple(self.quality_rejections))

    @property
    def view_ref(self):
        if len(self.directions) != 1:
            raise ContractError("multi-direction result: select .view_refs[direction]")
        return self.view_refs.get(self.directions[0])

    @property
    def subject(self):
        d = self.directions[0] if len(self.directions) == 1 else None
        if d is None or d not in self.manifests:
            return None
        from ..typed_registry import _ml_subject_from_manifest
        return _ml_subject_from_manifest(self.manifests[d])

    @property
    def subjects(self):
        from ..typed_registry import _ml_subject_from_manifest
        return {d: _ml_subject_from_manifest(self.manifests[d])
                for d in self.directions if d in self.manifests}

    @property
    def present_directions(self):
        return [d for d in self.directions if d in self.view_refs]

    @property
    def missing_directions(self):
        return [d for d in self.directions if d not in self.view_refs]

    def admission_for(self, direction):
        require(direction in self.directions, "direction not requested in this result")
        return self.admissions[direction]

    def manifest_for(self, direction):
        require(direction in self.directions, "direction not requested in this result")
        return self.manifests.get(direction)

    def require_complete(self):
        require(not self.missing_directions,
                "missing required directions %s; refusing to fabricate FIT directions"
                % self.missing_directions)
        return self

    def to_dict(self):
        return {
            "schema": "xmodel-ext-multilingual-view-result-v1",
            "project_id": self.project_id, "role": self.role,
            "dataset_digest": self.dataset_digest, "directions": list(self.directions),
            "view_refs": {d: v.to_dict() for d, v in self.view_refs.items()},
            "admissions": {d: a.to_dict() for d, a in self.admissions.items()},
            "admission": self.admission.to_dict(),
            "gaps": _json_copy(self.gaps), "coverage": _json_copy(self.coverage),
            "quality_rejections": _json_copy(list(self.quality_rejections)),
            "isolation_summary": _json_copy(self.isolation_summary),
            "present_directions": self.present_directions,
            "missing_directions": self.missing_directions,
            "includes_row_data": False, "training_authorized": False,
        }

    def __iter__(self):
        yield self.view_ref if len(self.directions) == 1 else self.view_refs
        yield self.admission

    def __getitem__(self, key):
        if key == "rows":
            return self.direction_rows.get(self.directions[0]) if len(self.directions) == 1 else None
        if key == "view_ref":
            return self.view_ref
        if key in ("view_refs", "admissions", "admission", "gaps", "coverage", "quality_rejections",
                   "isolation_summary", "direction_rows", "direction_mappings"):
            return getattr(self, key)
        if key in ("project_id", "role", "dataset_digest", "directions"):
            return getattr(self, key)
        raise KeyError(key)


# ---------------------------------------------------------------------------
# Deterministic amount / time / negation / loanword checks.
# ---------------------------------------------------------------------------

_BURMESE_DIGIT_MAP = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_EN_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_MY_NUM_WORDS = {
    "တစ်": 1, "နှစ်": 2, "သုံး": 3, "လေး": 4, "ငါး": 5,
    "ခြောက်": 6, "ခုနစ်": 7, "ရှစ်": 8, "ကိုး": 9, "ဆယ်": 10,
}

_NUM_RE = re.compile(
    r"(?P<num_ar>\d+(?:\.\d+)?)"
    r"|(?P<num_cn>[零〇一二三四五六七八九十百千万两]+)"
    r"|(?P<num_en>(?<![A-Za-z])(?:" + "|".join(sorted(_EN_NUM_WORDS, key=len, reverse=True))
    + r")(?![A-Za-z]))"
    r"|(?P<num_my>(?:" + "|".join(sorted(_MY_NUM_WORDS, key=len, reverse=True))
    + r")(?=\s*(?:ရက်|ပတ်|အပတ်|နာရီ|မိနစ်)))",
    re.IGNORECASE,
)


def _cn_to_int(s):
    total, section, number, seen = 0, 0, 0, False
    for ch in s:
        if ch in _CN_DIGIT:
            number = _CN_DIGIT[ch]
            seen = True
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                section += (number if number else 1) * unit
            number = 0
            seen = True
        else:
            return None
    return total + section + number if seen else None


def _num_value(kind, raw):
    if kind == "num_ar":
        v = float(raw)
        return int(v) if v.is_integer() else v
    if kind == "num_cn":
        return _cn_to_int(raw)
    if kind == "num_en":
        return _EN_NUM_WORDS[raw.casefold()]
    if kind == "num_my":
        return _MY_NUM_WORDS[raw]
    return None


def _iter_numbers(text):
    for m in _NUM_RE.finditer(text):
        for k, v in m.groupdict().items():
            if v is not None:
                val = _num_value(k, v)
                if val is not None:
                    yield (m.start(k), m.end(k), val)
                break


_CURRENCY_ALIASES = {
    "CNY": ("人民币元", "人民币", "RMB", "CNY", "¥", "￥", "块钱", "元", "块",
            "တရုတ်ယွမ်", "ယွမ်"),
    "MMK": ("缅甸元", "缅甸币", "缅元", "缅币", "缅钞", "MMK", "kyats", "kyat", "ကျပ်"),
    "USD": ("美元", "美金", "USD", "dollars", "dollar", "ဒေါ်လာ", "$"),
    "VND": ("越南盾", "VND", "đồng"),
    "EUR": ("欧元", "EUR", "euros", "euro", "€"),
    "THB": ("泰铢", "THB", "baht"),
    "JPY": ("日元", "日圆", "JPY", "yen"),
    "HKD": ("港币", "港元", "HKD"),
    "KRW": ("韩元", "KRW"),
}
_ALIAS_TO_CODE = {}
_LATIN_CURR = []
_NONLATIN_CURR = []
for _code, _aliases in _CURRENCY_ALIASES.items():
    for _a in _aliases:
        _ALIAS_TO_CODE[_a] = _code
        _ALIAS_TO_CODE[_a.casefold()] = _code
        if _a.isascii() and _a.isalpha():
            _LATIN_CURR.append(_a)
        else:
            _NONLATIN_CURR.append(_a)
_LATIN_CURR = sorted(set(_LATIN_CURR), key=lambda s: (-len(s), s))
_NONLATIN_CURR = sorted(set(_NONLATIN_CURR), key=lambda s: (-len(s), s))
_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?i:" + "|".join(_LATIN_CURR) + r")(?![A-Za-z0-9])|"
    + "|".join(re.escape(x) for x in _NONLATIN_CURR)
)


def canonicalize_currency(value):
    if not isinstance(value, str):
        return None
    v = value.strip()
    return _ALIAS_TO_CODE.get(v) or _ALIAS_TO_CODE.get(v.casefold()) or (
        v.upper() if v.upper() in _CURRENCY_ALIASES else None)


def _currency_and_amounts(text):
    t = text.translate(_BURMESE_DIGIT_MAP)
    currencies = sorted({
        code for code in (
            _ALIAS_TO_CODE.get(m.group(0)) or _ALIAS_TO_CODE.get(m.group(0).casefold())
            for m in _CURRENCY_RE.finditer(t)) if code
    })
    amounts = set()
    nums = list(_iter_numbers(t))
    for m in _CURRENCY_RE.finditer(t):
        cs, ce = m.start(), m.end()
        for ns, ne, val in nums:
            if 0 <= cs - ne <= 6 or 0 <= ns - ce <= 6:
                amounts.add(val)
    # Percent values adjacent to percent / percentage-point markers.
    for pm in re.finditer(r"个百分点|百分点|百分之|percentage\s+points?|%|percent|ရာခိုင်နှုန်း", t, re.I):
        for ns, ne, val in nums:
            if 0 <= ns - pm.end() <= 3 or 0 <= pm.start() - ne <= 4:
                amounts.add(val)
    approx = bool(re.search(r"大约|约|近|approximately|approx\.?|about", t, re.I)) if (
        currencies or amounts) else False
    return set(currencies), amounts, approx


_PCT_POINT_RE = re.compile(r"百分点|percentage\s+points?\b", re.I)
_PCT_PLAIN_RE = re.compile(r"百分之|%|(?<![A-Za-z])percents?(?![A-Za-z])|ရာခိုင်နှုန်း", re.I)


def _amount_issues(src, tgt, constraints):
    sc, sa, sapprox = _currency_and_amounts(src)
    tc, ta, tapprox = _currency_and_amounts(tgt)
    issues = []

    def add(code, cat, detail):
        issues.append({"code": code, "category": cat, "group": "amount", "detail": detail})

    declared_curr = canonicalize_currency(constraints.get("currency")) if constraints.get("currency") else None
    if (sc and tc and sc != tc) or ((bool(sc) != bool(tc)) and (sc or tc)):
        add("CURRENCY_MISMATCH", "currency", "currency set differs or missing across direction pair")
    elif declared_curr and (declared_curr not in tc or any(c != declared_curr for c in tc - sc)):
        add("CURRENCY_MISMATCH", "currency", "declared currency constraint not preserved")
    if sa and ta and sa != ta:
        add("AMOUNT_VALUE_MISMATCH", "amount", "currency/percent-adjacent numeric values differ")
    elif (sa or ta) and sc and tc and sa != ta:
        add("AMOUNT_VALUE_MISMATCH", "amount", "amount value present only on one side")

    sp, tp = bool(_PCT_POINT_RE.search(src)), bool(_PCT_POINT_RE.search(tgt))
    splain, tplain = bool(_PCT_PLAIN_RE.search(src)), bool(_PCT_PLAIN_RE.search(tgt))
    if (sp and not tp and tplain) or (tp and not sp and splain):
        add("PERCENTAGE_POINT_MISMATCH", "percentage_points",
            "percentage-point unit confused with relative percent")
    if sapprox and tapprox is False and (sc or sa) and (tc or ta):
        add("AMOUNT_VALUE_MISMATCH", "amount", "amount approximation qualifier dropped")

    declared_amt = constraints.get("amount")
    if declared_amt:
        vals = {v for _, _, v in _iter_numbers(declared_amt.translate(_BURMESE_DIGIT_MAP))}
        all_tgt_vals = {v for _, _, v in _iter_numbers(tgt.translate(_BURMESE_DIGIT_MAP))}
        if vals and not vals.issubset(all_tgt_vals):
            add("AMOUNT_VALUE_MISMATCH", "amount", "declared amount constraint value missing in target")
    return issues


_DATE_PATTERNS = (
    re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?"),
    re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*日"),
    re.compile(r"\d{4}-\d{1,2}-\d{1,2}"),
)
_WORKDAY_RE = re.compile(r"工作日|工作天|上班日|working\s+days?|work\s*days?|business\s+days?|ရုံးဖွင့်ရက်", re.I)


def _mask_spans(text, spans):
    chars = list(text)
    for a, b in spans:
        for i in range(a, min(b, len(chars))):
            chars[i] = " "
    return "".join(chars)


_TIME_UNIT_TOKEN = (
    r"(?:个工作日|工作天|上班日|工作日|小时|钟头|分钟|星期|礼拜|个月|日|天|年|"
    r"နာရီ|မိနစ်|အပတ်|ရက်|လ|နစ်|"
    r"(?<![A-Za-z])(?:hours?|minutes?|weeks?|months?|years?|days?)(?![A-Za-z]))"
)
_TIME_PAIR_RE = re.compile(
    r"(?P<num_all>" + _NUM_RE.pattern + r")\s*(?:个\s*)?(?P<unit>" + _TIME_UNIT_TOKEN + r")", re.I)


def _time_facts(text):
    t = text.translate(_BURMESE_DIGIT_MAP)
    date_spans = [m.span() for pat in _DATE_PATTERNS for m in pat.finditer(t)]
    t1 = _mask_spans(t, date_spans)

    values = {}
    for m in _TIME_PAIR_RE.finditer(t1):
        nums = list(_iter_numbers(m.group("num_all")))
        unit_raw = m.group("unit")
        if not nums:
            continue
        val = nums[0][2]
        if re.fullmatch(r"个工作日|工作天|上班日|工作日", unit_raw):
            u = "workday"
        elif unit_raw in ("小时", "钟头") or unit_raw.lower().startswith("hour") or unit_raw == "နာရီ":
            u = "hour"
        elif unit_raw == "分钟" or unit_raw == "မိနစ်" or unit_raw.lower().startswith("minute"):
            u = "minute"
        elif unit_raw in ("星期", "礼拜", "အပတ်") or unit_raw.lower().startswith("week"):
            u = "week"
        elif unit_raw in ("个月", "月") or unit_raw.lower().startswith("month") or unit_raw == "လ":
            u = "month"
        elif unit_raw in ("年", "နစ်") or unit_raw.lower().startswith("year"):
            u = "year"
        else:
            u = "day"
        values.setdefault(u, []).append(val)

    types = set(values)
    wd_matches = list(_WORKDAY_RE.finditer(t1))
    if wd_matches:
        types.add("workday")
    # Bare unambiguous unit tokens (English words and Burmese unit nouns).
    bare_units = re.finditer(
        r"(?<![A-Za-z])(hours?|minutes?|weeks?|months?|years?|days?)(?![A-Za-z])|ရက်|နာရီ|မိနစ်", t1, re.I)
    for m in bare_units:
        tok = m.group(0)
        low = tok.lower()
        if low.startswith("hour") or tok == "နာရီ":
            types.add("hour")
        elif low.startswith("minute") or tok == "မိနစ်":
            types.add("minute")
        elif low.startswith("week"):
            types.add("week")
        elif low.startswith("month"):
            types.add("month")
        elif low.startswith("year"):
            types.add("year")
        else:
            types.add("day")
    return types, values


def _time_issues(src, tgt, constraints):
    issues = []

    def add(code, detail):
        issues.append({"code": code, "category": "time_unit", "group": "time", "detail": detail})

    st, sv = _time_facts(src)
    tt, tv = _time_facts(tgt)
    workday_diff = ("workday" in st) != ("workday" in tt)
    if workday_diff and ((st | tt) & {"workday", "day"}):
        add("TIME_WORKDAY_MISMATCH", "calendar days and working/business days must not be conflated")
    else:
        non_wd_s, non_wd_t = st - {"workday"}, tt - {"workday"}
        if non_wd_s and non_wd_t and (non_wd_s != non_wd_t or workday_diff):
            add("TIME_UNIT_MISMATCH", "time unit kinds differ across source and target")
        for u in sorted(non_wd_s & non_wd_t):
            sv_u = sorted(v for v in sv.get(u, []) if v is not None)
            tv_u = sorted(v for v in tv.get(u, []) if v is not None)
            if sv_u and tv_u and sv_u != tv_u:
                add("TIME_VALUE_MISMATCH", "time quantity value differs")
                break
    deadline = constraints.get("deadline")
    if deadline:
        dt, dv = _time_facts(deadline)
        if dt:
            if ("workday" in dt) != ("workday" in tt) and "workday" in (dt | tt):
                add("TIME_WORKDAY_MISMATCH", "deadline constraint workday unit mismatch")
            else:
                for u in sorted(dt & tt):
                    du = sorted(dv.get(u, []))
                    tu = sorted(tv.get(u, []))
                    if du and tu and du != tu:
                        add("TIME_VALUE_MISMATCH", "deadline constraint numeric value mismatch")
                        break
    return issues


_ZH_NEG_MASK = ("无论", "不但", "不仅", "不妨", "不同", "不日")
_ZH_NEG_CUES = (
    "请勿", "切勿", "不要", "不得", "不能", "不可", "不准", "不再", "不用", "不许",
    "禁止", "严禁", "没有", "并无", "毫无", "绝不", "决不", "毫不", "并未", "未能",
    "不曾", "从未", "从没", "别", "勿", "不", "没", "未",
)
_EN_NEG_RE = re.compile(
    r"(?<![A-Za-z])(?:cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|couldn't|"
    r"mustn't|isn't|aren't|wasn't|weren't|not|no|never|none|nothing|nobody|neither|nor|"
    r"without|avoid|prohibited|forbidden)(?![A-Za-z])", re.I)
_MY_NEG_CUES = (
    "မဟုတ်", "မရှိ", "မသွား", "မပြု", "မပေး", "မပြန်", "မဆက်သွယ်",
    "မသင့်", "မဖွင့်", "မပိတ်", "မပြော", "မသိ", "မဖြစ်",
)
_HAN_RE = re.compile(r"[一-鿿]")
_MYANMAR_LETTER_RE = re.compile(r"[က-ဪ]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z-]{2,}")


def has_negation(text):
    if not isinstance(text, str) or not text:
        return False
    if _HAN_RE.search(text):
        t = text
        for m in _ZH_NEG_MASK:
            t = t.replace(m, " ")
        if any(c in t for c in _ZH_NEG_CUES):
            return True
    if _EN_NEG_RE.search(text):
        return True
    if _MYANMAR_LETTER_RE.search(text) and any(c in text for c in _MY_NEG_CUES):
        return True
    return False


def _negation_issues(src, tgt, constraints):
    sneg, tneg = has_negation(src), has_negation(tgt)
    declared = constraints.get("negation")
    if isinstance(declared, str):
        v = declared.strip().casefold()
        if v in {"true", "yes", "1", "present", "required", "negative", "有", "是"}:
            sneg = True
        elif v in {"false", "no", "0", "absent", "none", "无", "否"}:
            sneg = False
    if sneg != tneg:
        return [{"code": "NEGATION_MISMATCH", "category": "negation", "group": "negation",
                 "detail": "negation polarity differs between source and target"}]
    return []


def _constraint_tokens(value):
    if not isinstance(value, str) or not value.strip():
        return []
    parts = re.split(r"[,，、;；|]", value)
    return [p.strip() for p in parts if p.strip()]


def _lang_base(lang, text):
    if isinstance(lang, str) and lang:
        return lang.split("-", 1)[0].lower()
    if _MYANMAR_LETTER_RE.search(text):
        return "my"
    if _HAN_RE.search(text):
        return "zh"
    return "en"


def _loanword_issues(src, tgt, *, source_language=None, target_language=None,
                     constraints=None, allow_loanwords=()):
    constraints = constraints or {}
    issues = []
    required = []
    for key in ("loanword", "loanwords", "terminology"):
        if key in constraints:
            required.extend(_constraint_tokens(constraints[key]))
    required = list(dict.fromkeys(required))
    allowed_tokens = list(dict.fromkeys(list(allow_loanwords) + required))
    allowed_low = {a.casefold() for a in allowed_tokens}

    for tok in required:
        if tok.casefold() not in tgt.casefold():
            issues.append({"code": "LOANWORD_MISSING", "category": "loanword", "group": "loanword",
                           "detail": "declared loanword/terminology token absent from target (len=%d)" % len(tok)})

    tl = _lang_base(target_language, tgt)
    sl = _lang_base(source_language, src)
    unexpected = False
    # Source Han script left untranslated in Myanmar target.
    if tl == "my":
        for m in re.finditer(r"[一-鿿]+", tgt):
            span = m.group(0)
            if not any(span in a or a in span for a in allowed_tokens if _HAN_RE.search(a)):
                unexpected = True
                break
    # Source Myanmar script left untranslated in Chinese target.
    if not unexpected and tl == "zh" and sl != "my":
        for m in _MYANMAR_LETTER_RE.finditer(tgt):
            # Only flag contiguous Myanmar letter runs when source is non-Myanmar.
            if m.group(0) and m.group(0) not in allowed_tokens:
                unexpected = True
                break
    # Verbatim Latin source words copied into non-Latin zh/my target without loanword allowance.
    if not unexpected and ((tl in {"zh", "my"} and sl != "my")
                           or (tl == "my" and re.search(r"[A-Za-z]{3,}", src))):
        src_words = {w.casefold() for w in _LATIN_WORD_RE.findall(src)}
        for w in _LATIN_WORD_RE.findall(tgt):
            if re.fullmatch(r"[A-Z0-9-]{2,8}", w) and re.search(r"[A-Z]", w):
                continue
            if w.casefold() in allowed_low:
                continue
            if w.casefold() in src_words:
                unexpected = True
                break
    if unexpected:
        issues.append({"code": "LOANWORD_UNEXPECTED", "category": "loanword", "group": "loanword",
                       "detail": "untranslated source-script span or undeclared borrowed token in target"})
    return issues


def check_pair_quality(source, target, *, source_language=None, target_language=None,
                       constraints=None, allow_loanwords=()):
    """Deterministic hard checks for amount/currency, time, negation and loanwords.

    Returns ``{"ok": bool, "codes": [...], "issues": [...], "checks": {amount, time,
    negation, loanword}}`` where each ``checks`` entry is True iff that group passed.
    Issue details never echo raw source/target text.
    """
    require(isinstance(source, str) and isinstance(target, str), "source/target strings required")
    require(constraints is None or type(constraints) is dict, "constraints must be mapping")
    require(type(allow_loanwords) in (list, tuple) and all(isinstance(x, str) and x for x in allow_loanwords),
            "allow_loanwords must be sequence of strings")
    ctx = constraints or {}
    issues = []
    issues.extend(_amount_issues(source, target, ctx))
    issues.extend(_time_issues(source, target, ctx))
    issues.extend(_negation_issues(source, target, ctx))
    issues.extend(_loanword_issues(source, target, source_language=source_language,
                                  target_language=target_language, constraints=ctx,
                                  allow_loanwords=tuple(allow_loanwords)))
    codes = list(dict.fromkeys(i["code"] for i in issues))
    checks = {
        "amount": not any(i["group"] == "amount" for i in issues),
        "time": not any(i["group"] == "time" for i in issues),
        "negation": not any(i["group"] == "negation" for i in issues),
        "loanword": not any(i["group"] == "loanword" for i in issues),
    }
    return {"ok": not issues, "codes": codes, "issues": issues, "checks": checks,
            "quality_policy_version": QUALITY_POLICY_VERSION}


check_translation_quality = check_pair_quality


# ---------------------------------------------------------------------------
# Projection specification normalization.
# ---------------------------------------------------------------------------

_SPEC_KEYS = frozenset({
    "directions", "direction", "source_language", "target_language", "domain",
    "sampling", "partition", "view_name", "role_splits", "semantic_ids",
    "family_namespace", "allow_loanwords", "contract_digest", "history",
})


@dataclass(frozen=True, slots=True)
class ProjectionSpec:
    directions: tuple
    domain: str = "*"
    sampling: dict = field(default_factory=lambda: {"method": "all"})
    partition: str | None = None
    view_name: str | None = None
    role_splits: dict | None = None
    semantic_ids: tuple | None = None
    family_namespace: str = "ml-corpus"
    allow_loanwords: tuple = ()
    contract_digest: str | None = None
    history_sha256: tuple = ()
    history: tuple = field(default=(), compare=False, repr=False)

    def __post_init__(self):
        dirs = tuple(sorted(self.directions))
        require(bool(dirs) and all(valid_pair_code(d) for d in dirs),
                "projection directions must be nonempty valid src-tgt codes")
        require(len(set(dirs)) == len(dirs), "duplicate direction in projection spec")
        object.__setattr__(self, "directions", dirs)
        require(isinstance(self.domain, str) and 0 < len(self.domain.strip()) <= 120,
                "invalid projection domain")
        s = _normalize_sampling(self.sampling)
        object.__setattr__(self, "sampling", s)
        require(self.partition is None or (isinstance(self.partition, str)
                and 0 < len(self.partition.strip()) <= 256), "invalid projection partition")
        require(self.view_name is None or (isinstance(self.view_name, str)
                and 0 < len(self.view_name) <= 64), "invalid view_name")
        if self.role_splits is not None:
            rs = _normalize_role_splits(self.role_splits)
            object.__setattr__(self, "role_splits", rs)
        if self.semantic_ids is not None:
            sids = tuple(self.semantic_ids)
            require(bool(sids) and all(isinstance(s, str) and _ID_RE.fullmatch(s) for s in sids),
                    "semantic_ids must be nonempty sequence of ids")
            object.__setattr__(self, "semantic_ids", sids)
        require(isinstance(self.family_namespace, str)
                and _ID_RE.fullmatch(self.family_namespace) is not None,
                "invalid family_namespace")
        al = tuple(self.allow_loanwords)
        require(all(isinstance(x, str) and x.strip() for x in al), "invalid allow_loanwords")
        object.__setattr__(self, "allow_loanwords", al)
        require(self.contract_digest is None or _is_hex64(self.contract_digest),
                "invalid contract_digest")
        hs = tuple(self.history_sha256)
        require(all(_is_hex64(x) for x in hs), "invalid history_sha256")
        object.__setattr__(self, "history_sha256", hs)

    def canonical_dict(self):
        return {
            "schema": "xmodel-ext-multilingual-projection-spec-v1",
            "directions": list(self.directions), "domain": self.domain,
            "sampling": _json_copy(self.sampling), "partition": self.partition,
            "view_name": self.view_name,
            "role_splits": ({r: list(v) for r, v in sorted(self.role_splits.items())}
                            if self.role_splits is not None else None),
            "semantic_ids": (sorted(self.semantic_ids) if self.semantic_ids is not None else None),
            "family_namespace": self.family_namespace,
            "allow_loanwords": sorted(set(self.allow_loanwords)),
            "contract_digest": self.contract_digest,
            "history_sha256": sorted(self.history_sha256),
        }

    @property
    def spec_digest(self):
        return digest(self.canonical_dict())

    @classmethod
    def from_canonical_dict(cls, value):
        require(type(value) is dict and value.get("schema") ==
                "xmodel-ext-multilingual-projection-spec-v1", "invalid canonical projection spec")
        expected = (set(cls.__dataclass_fields__) - {"history"}) | {"schema"}
        require(set(value) == expected, "canonical projection spec fields mismatch")
        return cls(directions=tuple(value["directions"]), domain=value["domain"],
                   sampling=value["sampling"], partition=value["partition"],
                   view_name=value["view_name"], role_splits=value["role_splits"],
                   semantic_ids=(tuple(value["semantic_ids"])
                                 if value["semantic_ids"] is not None else None),
                   family_namespace=value["family_namespace"],
                   allow_loanwords=tuple(value["allow_loanwords"]),
                   contract_digest=value["contract_digest"],
                   history_sha256=tuple(value["history_sha256"]), history=())


def _normalize_sampling(sampling):
    require(type(sampling) is dict, "sampling must be mapping")
    method = sampling.get("method", "all")
    if method == "head":
        method = "take"
    require(method in {"all", "take", "seeded"}, "unsupported sampling method")
    if method == "all":
        require(set(sampling) <= {"method"}, "sampling fields mismatch for method=all")
        return {"method": "all"}
    require(set(sampling) <= {"method", "count", "seed"}, "unsupported sampling fields")
    count = sampling.get("count")
    require(type(count) is int and count >= 1, "sampling count must be positive int")
    out = {"method": method, "count": count}
    if method == "seeded":
        seed = sampling.get("seed", 0)
        require(type(seed) is int, "sampling seed must be int (seed=0 allowed)")
        out["seed"] = seed
    else:
        require("seed" not in sampling, "seed only valid for seeded sampling")
    return out


def _normalize_role_splits(role_splits):
    require(type(role_splits) is dict and bool(role_splits), "role_splits must be nonempty mapping")
    out = {}
    used = {}
    for r, splits in role_splits.items():
        require(r in ROLES and type(splits) in (list, tuple) and splits, "invalid role_splits entry")
        vals = sorted(set(splits))
        require(all(isinstance(s, str) and s in _SPLITS for s in vals), "invalid role split label")
        for s in vals:
            require(s not in used or used[s] == r,
                    "split %r assigned to multiple roles in role_splits" % s)
            used[s] = r
        out[r] = vals
    return out


def _default_view_name(role):
    return {"FIT": "FIT_SUPERVISION", "DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
            "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY", "RETENTION": "RETENTION_ONLY"}[role]


def coerce_projection_spec(projection, *, role, domain=None, sampling=None, partition=None,
                           view_name=None, role_splits=None, semantic_ids=None,
                           family_namespace=None, allow_loanwords=None, history=None):
    """Normalize projection input (contract, dict, direction(s), CandidateProjection) to spec."""
    from ...contracts.directional import DirectionSetContract
    from ..translation_corpus import CandidateProjection, DirectionCandidateSet

    require(role in ROLES, "invalid projection role")
    d: dict = {}
    history_items = ()
    if isinstance(projection, DirectionSetContract):
        d = {"directions": list(projection.directions),
             "contract_digest": projection.contract_digest}
    elif isinstance(projection, DirectionCandidateSet):
        d = {"directions": list(projection.contract.directions),
             "contract_digest": projection.contract.contract_digest}
    elif isinstance(projection, CandidateProjection):
        d = {"directions": [projection.source_language + "-" + projection.target_language],
             "family_namespace": projection.family_namespace}
    elif isinstance(projection, str):
        d = {"directions": [projection]}
    elif type(projection) in (list, tuple):
        d = {"directions": list(projection)}
    elif type(projection) is dict:
        unknown = set(projection) - _SPEC_KEYS
        require(not unknown, "unsupported projection fields: " + ", ".join(sorted(unknown)))
        d = dict(projection)
        if "directions" not in d:
            if "direction" in d:
                d["directions"] = [d["direction"]]
            elif "source_language" in d and "target_language" in d:
                d["directions"] = [d["source_language"] + "-" + d["target_language"]]
        history_items = d.pop("history", None) or ()
    else:
        raise ContractError("unsupported projection specification type")

    # Forbidden override attempts are never silently ignored.
    for bad_key in ("verifier", "credentials", "credential", "isolation_credential"):
        require(bad_key not in d, "per-call verifier/credential is not a projection field")

    def pick(name, kw):
        return kw if kw is not None else d.get(name)

    dirs = pick("directions", None)
    require(type(dirs) in (list, tuple) and bool(dirs), "projection directions required")
    dom = pick("domain", domain) or "*"
    samp = pick("sampling", sampling) or {"method": "all"}
    part = pick("partition", partition)
    vn = pick("view_name", view_name) or _default_view_name(role)
    rs = pick("role_splits", role_splits)
    if rs is not None:
        rs = _normalize_role_splits(rs)
        require(role in rs, "role_splits must define requested role %r" % role)
    sids = pick("semantic_ids", semantic_ids)
    fns = family_namespace or d.get("family_namespace") or "ml-corpus"
    al = tuple(pick("allow_loanwords", allow_loanwords) or ())
    cd = d.get("contract_digest")
    hist = tuple(history if history is not None else history_items or ())
    if hist:
        from ..translation_corpus import CorpusSnapshot
        require(all(isinstance(h, CorpusSnapshot) for h in hist),
                "history must contain CorpusSnapshot items")
        hs = tuple(sorted({h.file_sha256 for h in hist}))
    else:
        hs = ()
    spec = ProjectionSpec(
        directions=tuple(dirs), domain=dom, sampling=samp, partition=part, view_name=vn,
        role_splits=rs, semantic_ids=tuple(sids) if sids is not None else None,
        family_namespace=fns, allow_loanwords=al, contract_digest=cd, history_sha256=hs,
        history=hist,
    )
    # Validate consumer view compatibility with role without importing TextAsset rules.
    if role == "FIT":
        require(vn in ("FIT_SUPERVISION", "FIT_PROMPTS_ONLY"), "incompatible FIT consumer view_name")
    else:
        expected_vn = _default_view_name(role)
        require(vn == expected_vn, "incompatible %s consumer view_name" % role)
    return spec
