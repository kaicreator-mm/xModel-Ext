"""Scoped six-direction workflow planning, admission and recovery (T07B).

Write-scope bounded implementation over T07A contracts:

- Requires an explicit ``DirectionSetContract`` instance everywhere; never widens
  ``legacy.DIRECTIONS`` and never routes scoped candidates into legacy
  ``DatasetRegistry.publish_typed`` / ``verify_training_admission`` / ``df13_arms``.
- Predeclared direction weights (strict coverage of ``contract.directions``, no
  silent omissions or zero-sum mixtures) and predeclared budget/token tolerances.
  Planned supervised-token accounting uses real tokenizer label masks via
  ``prompt_completion_ids`` with the scoped ``plain-supervision-v1`` renderer
  (``[<direction>] <source>\\n``), or explicit declared token counts marked
  unverified; without either, per-direction supervised tokens are ``None``
  (UNKNOWN) and balance is ``UNKNOWN_TOKENS``, never estimated from character count.
- Role coverage and cross-role isolation use T07A ``bind_directional_roles`` with
  explicit family-count bases (scenario group vs mapping family_id never mixed),
  plus a durable SQLite role-partition ledger keyed like DF12 ``_keys_for``.
- Scoped training data admission is fail-closed and only verifiable with all of:
  startup-bound ``DirectionalAdmissionVerifier`` (external pinned-authority HMAC
  bound to project/namespace/direction/contract_digest/asset_id/logical_digest/
  physical Parquet sha256/mapping_digest/snapshot_sha256), physical Parquet reopen
  (``reopen_directional_parquet``), T07A ``verify_directional_candidate`` against
  a ``read_snapshot`` checked-alignment corpus snapshot, clean durable role-
  partition ledger, and (optional) credential pair whitelist. Default service
  instances have NO verifier bound: admission fails closed ``admitted=False``.
- Even verified data admission never authorizes execution: plan/comparison/
  admission responses keep ``training_authorized=False``, ``runnable=False`` and
  ``execution.state=BLOCKED`` with exact blockers and recovery entrypoints.
  Sealed ``INDEPENDENT_EVAL`` files and references are never opened.
"""
from contextlib import contextmanager
from hashlib import sha256 as hash_bytes
import hmac
import math
import os
from pathlib import Path
import re
import sqlite3
import time

from ..contracts import canonical, digest, loads, require, ContractError, ROLES
from ..contracts.directional import DirectionSetContract
from ..contracts.identity import NAMESPACES, sha256 as require_sha256
from ..adapters.training import prompt_completion_ids
from ..data.processing import EVAL_VIEWS, _norm
from ..data.processing.directional import (
    DirectionalTextAsset, import_directional_rows, bind_directional_roles,
    reopen_directional_parquet,
)
from ..data.translation_corpus import (
    read_snapshot, project_direction_candidates, verify_directional_candidate,
    mapping_digest,
)
from ..evaluation.directional import protocol_for, score_directional
from ..evaluation.six_direction import ARMS, compare_six_directions

PLAN_SCHEMA = "xmodel-ext-six-direction-plan-v1"
PLAN_SCOPE = "SIX_DIRECTION_PLAN"
BUNDLE_SCHEMA = "xmodel-ext-six-direction-bundle-v1"
DIRECTIONAL_CREDENTIAL_SCHEMA = "xmodel-ext-directional-training-admission-v1"
SCOPED_ADMISSION_SCHEMA = "xmodel-ext-scoped-directional-admission-receipt-v1"

ENV_DIR_ADMISSION_KEY_HEX = "XMODEL_EXT_DIRECTIONAL_ADMISSION_KEY_HEX"
ENV_DIR_ADMISSION_KEY_FILE = "XMODEL_EXT_DIRECTIONAL_ADMISSION_KEY_FILE"
ENV_DIR_ADMISSION_AUTHORITIES = "XMODEL_EXT_DIRECTIONAL_ADMISSION_AUTHORITIES"

SCOPED_PROMPT_RENDERER = "plain-supervision-v1"
LEDGER_DB_NAME = "directional-partitions.sqlite3"
MAX_BUNDLE_JSON_BYTES = 64 * 1024 * 1024
MAX_BUNDLE_FILE_BYTES = 256 * 1024 * 1024
MAX_ROWS_BUNDLE = 100000

DEFAULT_BUDGET = {
    "max_steps": 120, "gradient_accumulation_steps": 1, "seed": 42, "max_length": 128,
    "token_tolerance": 64, "update_tolerance": 0, "token_share_tolerance": 0.15,
    "min_direction_tokens": 1,
}
_BUDGET_INT_BOUNDS = {
    "max_steps": (1, 10000), "gradient_accumulation_steps": (1, 64),
    "seed": (0, 2**31 - 1), "max_length": (8, 4096),
    "token_tolerance": (0, 100000000), "update_tolerance": (0, 100000),
    "min_direction_tokens": (0, 1000000000),
}
_ROOT_FIELDS = ("id", "group", "role", "origin", "direction", "source", "target")

class ScopedBoundaryError(ContractError):
    """Typed security/scope boundary error (never downgraded to a per-direction gap).

    Subclasses ContractError (still HTTP 400 via FastAPI ValueError handler) and
    carries machine-readable ``code``. Used instead of error-string substring
    triage for path escape/absolute/NUL, sealed INDEPENDENT_EVAL access, approved-
    root escape, cross-project/namespace binding and role/direction scope forgery.
    """

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _scoped_asset_path(service, path, label):
    try:
        return service.asset(path)
    except ContractError as exc:
        raise ScopedBoundaryError("PATH_OUTSIDE_APPROVED_ROOTS", label + ": " + str(exc)) from exc

_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX_KEY = re.compile(r"[0-9a-fA-F]+")
_CRED_REQUIRED = frozenset({
    "schema", "decision", "project", "namespace", "role", "direction",
    "contract_digest", "asset_id", "logical_digest", "file_sha256",
    "mapping_digest", "snapshot_sha256", "authority", "credential_id", "key_id",
})
_Ledger_roles = frozenset({"FIT", "DEV_SELECTION", "RETENTION"})


def coerce_direction_contract(value):
    """Accept a DirectionSetContract instance or full T07A manifest dict only.

    Raw partial dicts are never silently promoted: dict inputs must pass T07A
    DirectionSetContract.from_manifest (digest + training_authorized=False check).
    """
    if isinstance(value, DirectionSetContract):
        return value
    if type(value) is dict:
        return DirectionSetContract.from_manifest(value)
    raise ContractError("explicit DirectionSetContract instance or full manifest required")


def resolve_direction_contract_response(*, x_language=None, version="1.0.0",
                                        directions=None, languages=None):
    """Server-side construction of explicit zh/en/X DirectionSetContract manifest."""
    if languages is not None:
        require(isinstance(languages, (list, tuple)) and len(languages) == 3,
                "languages must be a three-language combination containing zh and en plus X")
        contract = DirectionSetContract.for_languages(
            tuple(languages), version=version,
            directions=tuple(directions) if directions is not None else None)
    else:
        require(isinstance(x_language, str) and bool(x_language),
                "x_language or languages required")
        contract = DirectionSetContract(
            x_language, version=version,
            directions=tuple(directions) if directions is not None else None)
    dirs = list(contract.directions)
    return {
        "scope": "DIRECTION_SET_CONTRACT_RESOLUTION", "contract": contract.manifest,
        "direction_contract_digest": contract.contract_digest,
        "contract_digest": contract.contract_digest,
        "directions": dirs, "all_directions": list(contract.all_directions),
        "languages": list(contract.languages), "base_languages": list(contract.base_languages),
        "x_language": contract.x_language, "version": contract.version,
        "excluded_directions": list(contract.excluded_directions),
        "full_six_declared": len(dirs) == 6 and set(dirs) == set(contract.all_directions),
        "default_weights": {d: 1.0 / len(dirs) for d in dirs},
        "comparison_arms": list(ARMS), "default_budget": dict(DEFAULT_BUDGET),
        "specialist_directions": list(_default_specialist_directions(contract)),
        "second_x_policy": "SECOND_X_REQUIRES_SEPARATE_ASSETS_AND_MEASUREMENT_NO_QUALITY_EXTRAPOLATION",
        "second_x_support": "NOT_CLAIMED_UNLESS_SEPARATELY_MEASURED",
        "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False,
        "candidate_only": True, "adoption": "NOT_DETERMINED",
    }


def scoped_render_prompt(row, contract):
    """Scoped plain-supervision renderer; requires explicit contract membership.

    Identical string format to models.inspector 'plain-supervision-v1', but scoped
    to contract.directions instead of legacy DIRECTIONS (df13_arms.render_prompt
    itself is deliberately left unchanged and still rejects non-legacy rows).
    """
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract required for scoped prompt rendering")
    require(isinstance(row, dict), "training row dict required")
    direction = row.get("direction")
    contract.require_direction(direction)
    src = row.get("source")
    require(isinstance(src, str) and bool(src.strip()), "nonempty training source required")
    return "[" + direction + "] " + src + "\n"


def _is_hex64(x):
    return isinstance(x, str) and _HEX64.fullmatch(x) is not None


def _finite(x):
    return type(x) in (int, float) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------------------
# Startup-bound external HMAC directional admission authority (key never via HTTP)
# ---------------------------------------------------------------------------

def _pinned_authorities(authorities):
    require(type(authorities) in (list, tuple, set, frozenset) and bool(authorities),
            "nonempty pinned authority allowlist required")
    out = set()
    for a in authorities:
        require(isinstance(a, str) and a == a.strip() and 0 < len(a) <= 128
                and a not in {"*", "ALL"}, "invalid pinned authority identity")
        out.add(a)
    return frozenset(out)


def _decode_hex_key(value):
    require(isinstance(value, str) and bool(value.strip()), "hex admission key required")
    text = value.strip()
    require(len(text) % 2 == 0 and _HEX_KEY.fullmatch(text) is not None,
            "admission key must be hex encoded")
    key = bytes.fromhex(text)
    require(32 <= len(key) <= 1024, "admission key must be 32..1024 bytes")
    return key


def _canonical_pairs(pairs):
    require(type(pairs) in (list, tuple) and bool(pairs), "pair whitelist must be nonempty")
    out = set()
    for p in pairs:
        require(type(p) in (list, tuple) and len(p) == 3
                and all(isinstance(x, str) and x.strip() for x in p),
                "pair entry must be (semantic_id, src, tgt)")
        out.add(tuple(p))
    return [list(t) for t in sorted(out)]


class DirectionalAdmissionVerifier:
    """Pinned external FIT admission verifier for explicit contract directions.

    Both issue and verify enforce ``authorities`` membership. The HMAC key must
    be bound once by trusted server startup code via
    ``configure_directional_admission`` (or
    ``load_startup_directional_admission_from_env``); it is never accepted from
    HTTP bodies, credentials, logs or receipts.
    """

    def __init__(self, key, *, authorities):
        require(type(key) is bytes and 32 <= len(key) <= 1024,
                "admission key must be 32..1024 bytes")
        self._key = key
        self.authorities = _pinned_authorities(authorities)
        self.key_id = hash_bytes(key).hexdigest()

    def __repr__(self):
        return ("DirectionalAdmissionVerifier(key_id=%r, authorities=%r)"
                % (self.key_id, sorted(self.authorities)))

    def _sign(self, body):
        try:
            return hmac.new(self._key, canonical(body), hash_bytes).hexdigest()
        except (TypeError, ValueError) as exc:
            raise ContractError("credential is not canonical JSON") from exc

    def issue(self, *, project, namespace, direction, contract_digest, asset_id,
              logical_digest, file_sha256, mapping_digest, snapshot_sha256,
              authority, credential_id, pairs=None):
        for x in (contract_digest, asset_id, logical_digest, file_sha256,
                  mapping_digest, snapshot_sha256):
            require_sha256(x)
        require(isinstance(project, str) and bool(project.strip()), "project required")
        require(isinstance(namespace, str) and namespace in NAMESPACES, "namespace invalid")
        require(isinstance(direction, str) and "-" in direction, "direction required")
        require(isinstance(authority, str) and authority in self.authorities,
                "issuer authority is not in pinned allowlist")
        require(isinstance(credential_id, str) and 0 < len(credential_id.strip()) <= 128
                and credential_id == credential_id.strip(), "invalid credential id")
        body = {
            "schema": DIRECTIONAL_CREDENTIAL_SCHEMA, "decision": "APPROVED",
            "project": project, "namespace": namespace, "role": "FIT",
            "direction": direction, "contract_digest": contract_digest,
            "asset_id": asset_id, "logical_digest": logical_digest,
            "file_sha256": file_sha256, "mapping_digest": mapping_digest,
            "snapshot_sha256": snapshot_sha256, "authority": authority,
            "credential_id": credential_id, "key_id": self.key_id,
        }
        if pairs is not None:
            body["pairs"] = _canonical_pairs(pairs)
        return {**body, "signature": self._sign(body)}

    def verify(self, credential, *, expected):
        require(type(credential) is dict and _is_hex64(credential.get("signature")),
                "external credential signature required")
        sig = credential["signature"]
        body = {k: v for k, v in credential.items() if k != "signature"}
        require(hmac.compare_digest(sig, self._sign(body)),
                "credential signature mismatch")
        require(set(body) == _CRED_REQUIRED or set(body) == _CRED_REQUIRED | {"pairs"},
                "credential fields mismatch")
        require(body["schema"] == DIRECTIONAL_CREDENTIAL_SCHEMA
                and body["decision"] == "APPROVED" and body["role"] == "FIT",
                "credential decision, schema or FIT role mismatch")
        require(isinstance(body["authority"], str) and body["authority"] in self.authorities,
                "credential issuer authority is not in pinned allowlist")
        require(body["key_id"] == self.key_id, "credential key identity mismatch")
        require(isinstance(body["credential_id"], str) and 0 < len(body["credential_id"].strip()) <= 128
                and body["credential_id"] == body["credential_id"].strip(),
                "invalid credential id")
        for k in ("contract_digest", "asset_id", "logical_digest", "file_sha256",
                  "mapping_digest", "snapshot_sha256"):
            require(_is_hex64(body[k]), "invalid credential digest binding: " + k)
        if "pairs" in body:
            require(body["pairs"] == _canonical_pairs(body["pairs"]),
                    "noncanonical credential pairs")
        require(type(expected) is dict, "credential expected bindings required")
        for k, v in expected.items():
            require(body.get(k) == v, "credential binding mismatch: " + k)
        return body


def configure_directional_admission(service, verifier):
    """Bind startup-configured directional verifier to service (never via HTTP)."""
    require(isinstance(verifier, DirectionalAdmissionVerifier),
            "DirectionalAdmissionVerifier instance required")
    service._directional_admission_verifier = verifier
    return verifier


def load_startup_directional_admission_from_env(service, *, env=None):
    """Startup-only loader of key + pinned authorities from env / restricted file.

    Never called from HTTP request handlers with caller-supplied values. Reads
    exactly one of ENV_DIR_ADMISSION_KEY_HEX or ENV_DIR_ADMISSION_KEY_FILE plus
    ENV_DIR_ADMISSION_AUTHORITIES (comma-separated non-wildcard allowlist).
    """
    e = os.environ if env is None else env
    require(hasattr(e, "get"), "environment mapping required")
    key_hex, key_file = e.get(ENV_DIR_ADMISSION_KEY_HEX), e.get(ENV_DIR_ADMISSION_KEY_FILE)
    require(bool(key_hex) != bool(key_file),
            "exactly one directional admission key source (hex or key file) required")
    if key_hex:
        key = _decode_hex_key(key_hex)
    else:
        require(isinstance(key_file, str) and bool(key_file.strip()), "admission key file path required")
        p = Path(key_file)
        require(p.is_absolute(),
                "admission key file must be an absolute path (relative key files rejected)")
        require(p.is_file() and not p.is_symlink() and p.stat().st_size <= 4096,
                "invalid admission key file")
        try:
            text = p.read_text(encoding="ascii")
        except UnicodeError as exc:
            raise ContractError("admission key file must contain ASCII hex") from exc
        key = _decode_hex_key(text)
    raw = e.get(ENV_DIR_ADMISSION_AUTHORITIES)
    require(isinstance(raw, str) and bool(raw.strip()), "pinned authorities config required")
    authorities = [a.strip() for a in raw.split(",")]
    require(all(authorities), "empty authority entry in pinned authorities config")
    return configure_directional_admission(service, DirectionalAdmissionVerifier(
        key, authorities=authorities))


# ---------------------------------------------------------------------------
# Durable role-partition ledger (project-scoped; conflicts never overwritten)
# ---------------------------------------------------------------------------

def _ledger_connect(service):
    db_path = Path(service.root) / LEDGER_DB_NAME
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(db_path), timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("""CREATE TABLE IF NOT EXISTS directional_partition_keys (
        project TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
        role TEXT NOT NULL, namespace TEXT NOT NULL, asset_id TEXT, contract_digest TEXT,
        created_at REAL NOT NULL, PRIMARY KEY(project, kind, key))""")
    db.execute("""CREATE TABLE IF NOT EXISTS directional_admission_receipts (
        receipt_digest TEXT PRIMARY KEY, project_id TEXT NOT NULL,
        direction_contract_digest TEXT NOT NULL, admitted INTEGER NOT NULL,
        receipt_json TEXT NOT NULL, created_at REAL NOT NULL)""")
    return db


@contextmanager
def _ledger_tx(service):
    db = _ledger_connect(service)
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
    finally:
        db.close()


def _row_partition_keys(namespace, rows):
    keys = set()
    for r in rows:
        keys.add(("ROW_ID", digest([namespace, r["id"]])))
        keys.add(("GROUP", str(r["group"])))
        for f in r.get("ancestor_families") or ():
            keys.add(("FAMILY", f))
        keys.add(("SRC_TEXT", digest(_norm(r["source"]))))
        keys.add(("TGT_TEXT", digest(_norm(r["target"]))))
    return sorted(keys)


def _ledger_conflicts(db, project_id, role, keys):
    conflicts = []
    for kind, key in keys:
        row = db.execute(
            "SELECT role FROM directional_partition_keys WHERE project=? AND kind=? AND key=?",
            (project_id, kind, key)).fetchone()
        if row is not None and row["role"] != role:
            conflicts.append({"kind": kind, "ledger_role": row["role"],
                              "submitted_role": role, "key_sha256": digest(key)})
    return conflicts


def register_role_partitions(service, project_id, role_rows, *, contract, namespace="engineering_fixture"):
    """Record durable role-partition keys for FIT/DEV_SELECTION/RETENTION atomically.

    ``role_rows`` maps role to per-direction row lists or DirectionalTextAsset
    objects. Cross-role collisions (in input or against existing durable ledger)
    raise ContractError and roll back the whole transaction.
    """
    require(isinstance(contract, DirectionSetContract), "DirectionSetContract required")
    require(namespace in NAMESPACES, "invalid namespace")
    require(type(role_rows) is dict and bool(role_rows), "nonempty role_rows required")
    require(set(role_rows) <= _Ledger_roles, "ledger roles limited to FIT/DEV_SELECTION/RETENTION (INDEPENDENT_EVAL sealed)")

    def collect_rows(sub):
        items = sub if isinstance(sub, (list, tuple)) else [sub]
        out = []
        for item in items:
            if isinstance(item, DirectionalTextAsset):
                require(item.role == role, "asset role mismatch with declared role")
                out.extend(item.rows)
            else:
                require(isinstance(item, dict), "role binding entries must be rows or DirectionalTextAsset")
                out.append(item)
        return out

    inserted, checked = 0, 0
    with _ledger_tx(service) as db:
        for role in sorted(role_rows):
            rows = []
            seen_ids = set()
            spec = role_rows[role]
            entries = list(spec.items()) if isinstance(spec, dict) else [(None, spec)]
            for d, sub in entries:
                if d is not None:
                    contract.require_direction(d)
                for r in collect_rows(sub):
                    if d is not None:
                        require(r.get("direction") == d,
                                "role row direction mismatch with binding key")
                    require(r.get("role") == role, "row role mismatch")
                    contract.require_direction(r.get("direction"))
                    if r["id"] not in seen_ids:
                        seen_ids.add(r["id"])
                        rows.append(r)
            keys = _row_partition_keys(namespace, rows)
            conflicts = _ledger_conflicts(db, project_id, role, keys)
            require(not conflicts,
                    "cross-role partition conflict in durable ledger: %s" % conflicts[:3])
            checked += len(keys)
            now = time.time()
            for kind, key in keys:
                cur = db.execute(
                    "INSERT OR IGNORE INTO directional_partition_keys"
                    "(project,kind,key,role,namespace,asset_id,contract_digest,created_at)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (project_id, kind, key, role, namespace, None, contract.contract_digest, now))
                inserted += int(cur.rowcount == 1)
    body = {
        "schema": "xmodel-ext-directional-role-ledger-receipt-v1",
        "scope": "DIRECTIONAL_ROLE_PARTITION_REGISTRATION", "project_id": project_id,
        "namespace": namespace, "direction_contract_digest": contract.contract_digest,
        "roles": sorted(role_rows), "keys_checked": checked, "keys_inserted": inserted,
        "role_isolation": "ENFORCED", "data_admission": "UNKNOWN",
        "training_authorized": False,
    }
    return {**body, "receipt_digest": digest(body)}


# ---------------------------------------------------------------------------
# Budget, weights, supervised tokens and schedule
# ---------------------------------------------------------------------------

def _validate_budget(budget):
    if budget is not None:
        require(type(budget) is dict, "budget must be a dict")
        unknown = sorted(set(budget) - set(DEFAULT_BUDGET))
        require(not unknown, "unknown budget keys: " + ", ".join(unknown))
    out = {**DEFAULT_BUDGET, **(budget or {})}
    for k, (lo, hi) in _BUDGET_INT_BOUNDS.items():
        require(type(out[k]) is int and not isinstance(out[k], bool) and lo <= out[k] <= hi,
                "%s must be an integer in [%d, %d]" % (k, lo, hi))
    tol = out["token_share_tolerance"]
    require(_finite(tol) and 0.0 <= tol <= 1.0,
            "token_share_tolerance must be a finite number in [0, 1]")
    require(out["max_steps"] * out["gradient_accumulation_steps"] <= 20000,
            "max_steps * gradient_accumulation_steps must be <= 20000")
    return dict(out)


def _validate_weights(weights, contract):
    dirs = list(contract.directions)
    if weights is None:
        declared = {d: 1.0 / len(dirs) for d in dirs}
        source = "DEFAULT_EQUAL_DECLARED"
    else:
        require(type(weights) is dict and set(weights) == set(dirs),
                "predeclared weights keys must equal contract.directions exactly (no omissions/extras)")
        for d in dirs:
            w = weights[d]
            require(_finite(w) and w >= 0, "weight for %s must be finite and >= 0" % d)
        total = float(sum(weights[d] for d in dirs))
        require(total > 0 and math.isfinite(total), "declared weights must have positive finite sum")
        declared = {d: float(weights[d]) for d in dirs}
        source = "EXPLICIT_PREDECLARED"
    raw_sum = sum(declared[d] for d in dirs)
    probs = {d: declared[d] / raw_sum for d in dirs}
    # Exact deterministic normalization: adjust last direction so float sum == 1.0 within 1e-12.
    probs[dirs[-1]] = max(0.0, 1.0 - sum(probs[d] for d in dirs[:-1]))
    return declared, probs, source


def _default_specialist_directions(contract):
    dirs = list(contract.directions)
    if "zh-my" in contract.all_directions and "zh-my" in dirs and "my-zh" in dirs:
        return ["my-zh", "zh-my"]
    x = contract.x_language
    cand = [d for d in (f"zh-{x}", f"{x}-zh") if d in dirs]
    return cand or [dirs[0]]


def _validate_specialist_directions(spec_dirs, contract):
    if spec_dirs is None:
        spec_dirs = _default_specialist_directions(contract)
    require(type(spec_dirs) in (list, tuple) and bool(spec_dirs),
            "specialist_directions must be a nonempty list")
    require(all(isinstance(d, str) and d in contract.directions for d in spec_dirs),
            "specialist_directions must belong to contract.directions")
    require(len(set(spec_dirs)) == len(spec_dirs), "duplicate specialist_directions")
    return tuple(sorted(spec_dirs))


def _apportion(total_draws, probs, dirs):
    raw = {d: total_draws * probs[d] for d in dirs}
    base = {d: int(math.floor(raw[d])) for d in dirs}
    rem = total_draws - sum(base.values())
    order = sorted(dirs, key=lambda d: (-(raw[d] - base[d]), d))
    for i in range(rem):
        base[order[i]] += 1
    return base


def _token_sum_for_pool(pool, draws):
    n = len(pool)
    if draws == 0:
        return 0
    if not n:
        return None
    total = 0
    for i in range(draws):
        v = pool[i % n][1]
        if v is None:
            return None
        total += v
    return total


def _pools_and_draws(target_draws, dirs, pools):
    drawn_counts, token_sums, sampled_ids, unfilled = {}, {}, {}, {}
    schedule_pairs = []
    total_target = sum(target_draws[d] for d in dirs)
    assigned = {d: 0 for d in dirs}
    cursors = {d: 0 for d in dirs}
    for j in range(total_target):
        best_d, best_num = None, None
        for d in dirs:
            num = target_draws[d] * (j + 1) - assigned[d] * total_target
            if best_num is None or num > best_num:
                best_num, best_d = num, d
        assigned[best_d] += 1
        pool = pools.get(best_d) or []
        if not pool:
            unfilled[best_d] = unfilled.get(best_d, 0) + 1
            continue
        row, sup = pool[cursors[best_d] % len(pool)]
        cursors[best_d] += 1
        drawn_counts[best_d] = drawn_counts.get(best_d, 0) + 1
        sampled_ids.setdefault(best_d, set()).add(row["id"])
        schedule_pairs.append((best_d, row["id"]))
    for d in dirs:
        drawn_counts.setdefault(d, 0)
        unfilled.setdefault(d, 0)
        sampled_ids.setdefault(d, set())
        token_sums[d] = _token_sum_for_pool(pools.get(d) or [], drawn_counts[d])
    return drawn_counts, token_sums, sampled_ids, unfilled, digest(schedule_pairs)


def _balance_from_token_totals(dirs, probs, tokens_by_dir, rows_by_dir, budget, *, basis):
    missing = [d for d in dirs if rows_by_dir.get(d, 0) == 0]
    zero_weight = [d for d in dirs if probs[d] <= 0]
    tol = budget["token_share_tolerance"]
    min_tok = budget["min_direction_tokens"]
    by_d = {}
    reasons = []
    if missing:
        state = "MISSING_DIRECTION"
        for d in missing:
            reasons.append("MISSING_DIRECTION_ROWS:" + d)
        for d in zero_weight:
            reasons.append("ZERO_PREDECLARED_WEIGHT:" + d)
        # Also surface known share deviations on present directions for diagnosis.
        present_tokens = [tokens_by_dir[d] for d in dirs if tokens_by_dir.get(d) is not None]
        total_known = sum(t for t in present_tokens if t is not None)
        for d in dirs:
            tok = tokens_by_dir.get(d)
            share = (tok / total_known) if (tok is not None and total_known > 0) else None
            by_d[d] = {"declared_weight": probs[d], "tokens": tok, "token_share": share,
                       "share_deviation": (abs(share - probs[d]) if share is not None else None),
                       "pool_rows": rows_by_dir.get(d, 0)}
        return {"state": state, "balance_status": state, "reasons": reasons, "by_direction": by_d,
                "basis": basis, "token_share_tolerance": tol, "min_direction_tokens": min_tok,
                "zero_weight_directions": zero_weight, "missing_directions": missing,
                "max_token_share_deviation": None,
                "non_uniform_declared_weights": (max(probs.values()) - min(probs.values())) > 1e-12}

    unknown = [d for d in dirs if tokens_by_dir.get(d) is None]
    total = sum(tokens_by_dir[d] for d in dirs if tokens_by_dir.get(d) is not None)
    devs = {}
    for d in dirs:
        tok = tokens_by_dir.get(d)
        share = (tok / total) if (tok is not None and total > 0) else None
        dev = abs(share - probs[d]) if share is not None else None
        devs[d] = dev
        by_d[d] = {"declared_weight": probs[d], "tokens": tok, "token_share": share,
                   "share_deviation": dev, "pool_rows": rows_by_dir.get(d, 0)}
    max_dev = max((devs[d] for d in dirs if devs[d] is not None), default=None)

    if unknown:
        state = "UNKNOWN_TOKENS"
        reasons.append("SUPERVISED_TOKEN_COUNTS_UNKNOWN:" + ",".join(unknown))
    elif total <= 0:
        state = "UNBALANCED"
        reasons.append("ZERO_SUPERVISED_TOKENS")
    else:
        for d in dirs:
            if devs[d] is not None and devs[d] > tol:
                reasons.append("TOKEN_SHARE_DEVIATION_EXCEEDS_TOLERANCE:" + d)
            if tokens_by_dir[d] < min_tok:
                reasons.append("MIN_DIRECTION_TOKENS_NOT_MET:" + d)
        for d in zero_weight:
            reasons.append("ZERO_PREDECLARED_WEIGHT:" + d)
        state = "UNBALANCED" if reasons else "BALANCED"
    return {"state": state, "balance_status": state, "reasons": reasons, "by_direction": by_d,
            "basis": basis, "token_share_tolerance": tol, "min_direction_tokens": min_tok,
            "zero_weight_directions": zero_weight, "missing_directions": [],
            "max_token_share_deviation": max_dev,
            "non_uniform_declared_weights": (max(probs.values()) - min(probs.values())) > 1e-12}


def _field(name, state, reasons=(), correction=None):
    rs = [str(r) for r in reasons if r]
    return {"field": name, "state": state, "reasons": rs,
            "reason": "；".join(rs) if rs else None, "correction": correction}


def build_execution_gate(contract, *, missing_fit_directions, balance_state,
                         role_partition_ok, admission_info, gap_reasons=None,
                         extra_blockers=()):
    """Explicit fail-closed execution gate; always BLOCKED in scoped service."""
    blockers = []

    def add(code, reason, recovery):
        blockers.append({"code": code, "reason": reason, "recovery": recovery})

    if missing_fit_directions:
        add("MISSING_FIT_DIRECTIONS",
            "missing required FIT directions: " + ", ".join(missing_fit_directions)
            + (" (gap reasons: " + json_reasons(gap_reasons) + ")" if gap_reasons else ""),
            "Supply real checked-alignment MT-Corpus alignments and admitted per-direction FIT "
            "Parquet candidates for each missing direction; reverse/pivot edges never substitute.")
    if balance_state != "BALANCED":
        add("TRAINING_MIX_NOT_BALANCED",
            "planned six-direction supervised-token balance status is " + str(balance_state) + " (planned schedule only, not actual training)",
            "Bind a real local tokenizer via model_ref (or verified token counts) and adjust "
            "predeclared weights / FIT mixture until planned training_balance.state=BALANCED within "
            "predeclared token_share_tolerance and min_direction_tokens.")
    if not role_partition_ok:
        add("ROLE_PARTITION_NOT_VERIFIED",
            "cross-role partition isolation failed or contains missing held-out/FIT roles",
            "Separate FIT, DEV_SELECTION and RETENTION families, scenario groups, row IDs and "
            "normalized texts; register clean roles via register_role_partitions before admission.")
    if not admission_info or not admission_info.get("admitted"):
        top_reasons = (admission_info or {}).get("reasons") or ["ADMISSION_NOT_EVALUATED"]
        add("SCOPED_FIT_ADMISSION_NOT_VERIFIED",
            "scoped six-direction training data admission not verified: " + ", ".join(map(str, top_reasons[:6])),
            "Bind DirectionalAdmissionVerifier at server startup via "
            "configure_directional_admission / load_startup_directional_admission_from_env and "
            "present per-direction HMAC credentials from a pinned authority plus canonical "
            "Parquet/mapping verified against snapshot.jsonl checked alignments.")
    add("LEGACY_DF13_RUNNER_TWO_DIRECTION_ONLY",
        "legacy /projects/{id}/runs (fixture/df13), df13_arms.load_pilot and df13_arms.render_prompt "
        "enforce legacy DIRECTIONS={zh-my,my-zh} and two-arm DF13; scoped T07A views never enter "
        "legacy training admission",
        "Do not submit six-direction FIT to legacy /runs or legacy_typed_candidate; native "
        "six-direction training must run in a separate operator-approved worker entrypoint that "
        "injects scoped_render_prompt and verifies scoped admission receipts.")
    add("SCOPED_GPU_EXECUTION_DISABLED",
        "GPU allocation is disabled for T07B scoped candidate service (no V100 allocated, "
        "no GPU worker launched, and no scoped six-direction native trainer entrypoint enabled)",
        "On a verified idle local V100 16 GiB worker (check cuda_preflight and existing GPU "
        "processes first; never preempt other jobs), an operator-approved native worker runner "
        "must load the admitted per-direction Parquet candidates with scoped_render_prompt and "
        "matched seeds/steps/tokens. This HTTP service never launches it.")
    for item in extra_blockers:
        if isinstance(item, dict) and item.get("code"):
            blockers.append(dict(item))
    # De-duplicate by code.
    uniq = {}
    for b in blockers:
        uniq.setdefault(b["code"], b)
    blockers = list(uniq.values())
    miss_txt = (", ".join(missing_fit_directions) if missing_fit_directions else "none")
    recovery = {
        "python_module": "xmodel_ext.workflow.six_direction",
        "evaluation_module": "xmodel_ext.evaluation.six_direction",
        "python_entrypoints": [
            "xmodel_ext.workflow.six_direction.load_startup_directional_admission_from_env (server startup only)",
            "xmodel_ext.workflow.six_direction.verify_scoped_training_admission",
            "xmodel_ext.workflow.six_direction.register_role_partitions",
            "xmodel_ext.workflow.six_direction.build_six_direction_plan",
            "xmodel_ext.workflow.six_direction.audit_six_direction_training_receipts",
            "xmodel_ext.evaluation.six_direction.compare_six_directions",
        ],
        "cpu_api_entrypoints_now": [
            "POST /api/v1/projects/{project_id}/six-direction/contract",
            "POST /api/v1/projects/{project_id}/six-direction/plan",
            "POST /api/v1/projects/{project_id}/six-direction/admission/verify",
            "GET /api/v1/projects/{project_id}/six-direction/admission/receipts",
            "POST /api/v1/projects/{project_id}/six-direction/compare",
            "GET /api/v1/projects/{project_id}/runs/{run_id}/comparison?x_language=<X>",
        ],
        "missing_fit_directions_to_resolve": list(missing_fit_directions),
        "startup_env_vars": [ENV_DIR_ADMISSION_KEY_HEX, ENV_DIR_ADMISSION_KEY_FILE,
                             ENV_DIR_ADMISSION_AUTHORITIES],
        "gpu_worker_preflight_reference": "xmodel_ext.workflow.df13_cuda.cuda_preflight (observe-only preflight; does not authorize launch)",
        "gpu_launch_entrypoint_status": "NOT_IMPLEMENTED_IN_SCOPED_SERVICE_FAIL_CLOSED",
        "gpu_launch_command": None,
        "operator_steps": [
            "1. Resolve missing FIT directions (%s) in real MT-Corpus snapshot with checked direct "
            "alignments; regenerate canonical DirectionalTextAsset Parquet via "
            "directional_typed_candidate + write_directional_parquet and mapping files." % miss_txt,
            "2. Register non-FIT role partitions (DEV_SELECTION / RETENTION) in durable ledger via "
            "register_role_partitions so cross-role collisions are persisted and rejected.",
            "3. At server process startup (never over HTTP) call load_startup_directional_admission_from_env "
            "with XMODEL_EXT_DIRECTIONAL_ADMISSION_KEY_HEX (or _KEY_FILE) and "
            "XMODEL_EXT_DIRECTIONAL_ADMISSION_AUTHORITIES from the external pinned authority; "
            "obtain per-direction HMAC credentials bound to contract_digest and asset/file/mapping digests.",
            "4. Call POST /api/v1/projects/{project_id}/six-direction/admission/verify and confirm "
            "admitted=true for every contract direction (data admission only; still training_authorized=false).",
            "5. Actual six-direction LoRA training requires separately provisioned, verified-free V100 GPU "
            "and a native scoped worker runner (not legacy df13 /runs): currently NOT_IMPLEMENTED here, "
            "so execution stays BLOCKED until that runner and GPU window exist.",
        ],
    }
    return {
        "state": "BLOCKED", "status": "BLOCKED", "execution_blocked": True,
        "blocked": True, "runnable": False, "training_authorized": False,
        "run_authorized": False, "execution_authorized": False, "gpu_allocated": False,
        "blockers": blockers, "blocker_codes": sorted({b["code"] for b in blockers}),
        "recovery_entrypoint": recovery,
    }


def json_reasons(gap_reasons):
    if not isinstance(gap_reasons, dict) or not gap_reasons:
        return ""
    return "; ".join("%s=%s" % (k, gap_reasons[k]) for k in sorted(gap_reasons)[:6])


def _normalize_fit_rows(spec, role, contract, project, namespace):
    """Return (rows_by_dir, direction_assets_dict_or_None, per_asset_for_binding)."""
    rows_by_dir = {d: [] for d in contract.directions}
    explicit_assets = {}
    ids_seen = set()

    def add_rows(rows, expected_dir=None, source_asset=None):
        nonlocal_rows = rows
        for r in nonlocal_rows:
            require(isinstance(r, dict), "FIT/role rows must be dicts")
            d = r.get("direction")
            contract.require_direction(d)
            require(expected_dir is None or d == expected_dir,
                    "direction key does not match row direction")
            require(r.get("role") == role, "row role mismatch: expected " + role)
            require(isinstance(r.get("id"), str) and bool(r["id"].strip()), "row id required")
            require(isinstance(r.get("group"), str) and bool(r["group"].strip()), "row group required")
            require(isinstance(r.get("source"), str) and r["source"].strip()
                    and isinstance(r.get("target"), str) and r["target"].strip(),
                    "nonempty source/target text required")
            key = (role, r["id"])
            require(key not in ids_seen, "duplicate row id within role: " + r["id"])
            ids_seen.add(key)
            rows_by_dir[d].append(r)

    if spec is None:
        pass
    elif isinstance(spec, DirectionalTextAsset):
        require(spec.role == role, "asset role != declared role")
        require(spec.namespace == namespace, "asset namespace mismatch")
        for r in spec.rows:
            contract.require_direction(r["direction"])
            explicit_assets.setdefault(r["direction"], []).append(spec)
        add_rows(spec.rows, None, spec)
    elif type(spec) is dict:
        for d in sorted(spec):
            contract.require_direction(d)
            sub = spec[d]
            if isinstance(sub, DirectionalTextAsset):
                require(sub.role == role, "asset role mismatch")
                require(sub.namespace == namespace, "asset namespace mismatch")
                explicit_assets.setdefault(d, []).append(sub)
                add_rows(sub.rows, d)
            elif type(sub) in (list, tuple):
                add_rows(list(sub), d)
            else:
                raise ContractError("direction entry must map to DirectionalTextAsset or row list")
    elif type(spec) in (list, tuple):
        add_rows(list(spec), None)
    else:
        raise ContractError("unsupported role asset specification type")

    # Canonical row order by id per direction for deterministic accounting.
    for d in rows_by_dir:
        rows_by_dir[d].sort(key=lambda r: r["id"])

    # Build DirectionalTextAsset(s) for T07A bind_directional_roles.
    binding_assets = {}
    for d, rows in rows_by_dir.items():
        if not rows:
            continue
        if explicit_assets.get(d):
            # One asset per direction when given explicitly (merged if multiple shared direction).
            if len(explicit_assets[d]) == 1 and rows == sorted(
                    [r for r in explicit_assets[d][0].rows if r["direction"] == d], key=lambda r: r["id"]):
                binding_assets[d] = explicit_assets[d][0]
                continue
        root_rows = []
        for r in rows:
            rr = {k: r[k] for k in _ROOT_FIELDS if k in r}
            if "origin" not in rr or not isinstance(rr["origin"], str) or not rr["origin"].strip():
                rr["origin"] = "scoped_directional_candidate"
            root_rows.append(rr)
        src_digest = digest([canonical(r).decode("utf-8") for r in rows])
        binding_assets[d] = import_directional_rows(
            project, namespace, "translation", role, src_digest, root_rows, contract=contract)
    return rows_by_dir, binding_assets


def build_six_direction_plan(project_id, *, contract, fit=None, roles=None,
                             weights=None, budget=None, tokenizer=None,
                             token_counts=None, candidate_set=None,
                             specialist_directions=None, namespace="engineering_fixture",
                             token_error_note=None, gap_overrides=None,
                             admission_info=None):
    """Pure scoped six-direction planning with predeclared weights and token budget.

    Never launches training or writes ledger/admission state. Output is
    candidate-only (training_authorized=False, data_admission='UNKNOWN') and
    execution.state is always BLOCKED with precise recovery entrypoints.
    """
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract (DirectionSetContract) instance required")
    require(isinstance(project_id, str) and bool(project_id.strip()), "project_id required")
    require(namespace in NAMESPACES, "namespace must be in NAMESPACES")
    roles = {} if roles is None else roles
    require(type(roles) is dict, "roles must be a dict")
    if "INDEPENDENT_EVAL" in roles:
        raise ScopedBoundaryError("SEALED_INDEPENDENT_EVAL_FORBIDDEN",
                                  "INDEPENDENT_EVAL is sealed and must never enter scoped training/selection planning")
    require(set(roles) <= (_Ledger_roles - {"FIT"}), "roles supports only DEV_SELECTION and RETENTION")
    require(not (fit is not None and roles.get("FIT") is not None),
            "pass FIT rows via fit= or roles['FIT'], not both")

    bcfg = _validate_budget(budget)
    declared_weights, probs, weight_source = _validate_weights(weights, contract)
    spec_dirs = _validate_specialist_directions(specialist_directions, contract)
    dirs = list(contract.directions)

    role_specs = {"FIT": fit}
    role_specs.update({k: roles[k] for k in sorted(roles)})
    rows_by_role, assets_by_role = {}, {}
    for role, spec in role_specs.items():
        rbd, bad = _normalize_fit_rows(spec, role, contract, project_id, namespace)
        rows_by_role[role] = rbd
        assets_by_role[role] = bad

    fit_by_dir = rows_by_role.get("FIT", {d: [] for d in dirs})
    binding_inputs = {role: list(assets_by_role[role].values())
                      for role in sorted(assets_by_role) if assets_by_role[role]}
    role_partition_ok = True
    binding_manifest = None
    role_binding_obj = None
    role_partition_error = None
    try:
        role_binding_obj = bind_directional_roles(binding_inputs, contract=contract)
        binding_manifest = role_binding_obj.manifest
    except ContractError as exc:
        role_partition_ok = False
        role_partition_error = str(exc)[:300]
        binding_manifest = {
            "role_isolation": "CONFLICT", "data_admission": "UNKNOWN",
            "training_authorized": False, "error": role_partition_error,
        }

    # Per-direction family counts from T07A role binding and optional candidate_set views.
    text_supported_by_dir = {}
    cand_view_by_dir = {}
    if candidate_set is not None:
        from ..data.translation_corpus import DirectionCandidateSet
        require(isinstance(candidate_set, DirectionCandidateSet)
                and candidate_set.contract.contract_digest == contract.contract_digest,
                "candidate_set must be DirectionCandidateSet bound to the same contract")
        for d in dirs:
            v = candidate_set.view(d)
            cand_view_by_dir[d] = v
            text_supported_by_dir[d] = bool(v["text_candidate_supported"])

    fit_binding_summary = (role_binding_obj.roles.get("FIT")
                           if role_binding_obj is not None else None)

    # Supervised token counts per FIT row (all roles not needed; FIT only).
    all_fit_rows = [r for d in dirs for r in fit_by_dir.get(d, [])]
    tokens_by_row_id = None
    token_source = "UNKNOWN_NO_TOKENIZER_OR_COUNTS"
    tokens_verified = False
    tokenizer_digest = None
    if tokenizer is not None and not token_error_note:
        tokens_by_row_id = {}
        max_len = bcfg["max_length"]
        for r in all_fit_rows:
            _, labels = prompt_completion_ids(
                tokenizer, scoped_render_prompt(r, contract), r["target"], max_len)
            sup = sum(1 for x in labels if x != -100)
            require(sup > 0, "empty supervised labels on FIT row")
            tokens_by_row_id[r["id"]] = sup
        token_source = "VERIFIED_TOKENIZER_LABEL_MASK"
        tokens_verified = True
        tokenizer_digest = digest({"vocab": sorted(tokenizer.get_vocab().items()),
                                   "eos_token_id": tokenizer.eos_token_id})
    elif token_counts is not None:
        require(type(token_counts) is dict, "token_counts must be dict of row_id -> positive int")
        expected_ids = {r["id"] for r in all_fit_rows}
        require(set(token_counts) == expected_ids,
                "token_counts keys must equal supplied FIT row IDs exactly")
        for k, v in token_counts.items():
            require(type(v) is int and not isinstance(v, bool) and v > 0,
                    "token_counts values must be positive integers")
        tokens_by_row_id = dict(token_counts)
        token_source = "DECLARED_TOKEN_COUNTS_UNVERIFIED"
        tokens_verified = False

    def pool_for(d):
        out = []
        for r in fit_by_dir.get(d, []):
            sup = tokens_by_row_id.get(r["id"]) if tokens_by_row_id is not None else None
            out.append((r, sup))
        return out

    total_draws = bcfg["max_steps"] * bcfg["gradient_accumulation_steps"]
    pools_cand = {d: pool_for(d) for d in dirs}
    target_cand = _apportion(total_draws, probs, dirs)
    drawn_c, toks_c, sids_c, unfilled_c, sched_dig_c = _pools_and_draws(target_cand, dirs, pools_cand)

    spec_raw_sum = sum(declared_weights[d] for d in spec_dirs)
    require(spec_raw_sum > 0, "predeclared weights over specialist_directions sum to zero")
    spec_probs = {d: declared_weights[d] / spec_raw_sum for d in spec_dirs}
    spec_probs[sorted(spec_dirs)[-1]] = max(0.0, 1.0 - sum(spec_probs[d] for d in sorted(spec_dirs)[:-1]))
    spec_target = _apportion(total_draws, spec_probs, list(spec_dirs))
    pools_spec = {d: pool_for(d) for d in spec_dirs}
    drawn_s, toks_s, sids_s, unfilled_s, sched_dig_s = _pools_and_draws(
        spec_target, list(spec_dirs), pools_spec)

    def arm_dir_metrics(d, eligible, target_map, drawn_map, toks_map, sids_map, pool_rows, arm_probs):
        tmap_d = target_map.get(d, 0)
        dmap_d = drawn_map.get(d, 0)
        tok = toks_map.get(d, 0) if eligible else 0
        return {
            "direction": d, "in_arm_scope": eligible, "pool_rows": len(pool_rows) if eligible else 0,
            "target_draws": tmap_d if eligible else 0, "drawn_micro_batches": dmap_d if eligible else 0,
            "unfilled_draws": (tmap_d - dmap_d) if eligible else 0,
            "planned_supervised_tokens": tok,
            "planned_token_share": None,
            "target_weight": arm_probs.get(d) if eligible else 0.0,
            "unique_rows_sampled": len(sids_map.get(d, set())) if eligible else 0,
            "pool_row_ids_digest": digest(sorted(r["id"] for r in pool_rows)) if eligible else digest([]),
        }

    # For share denominator of candidate use drawable tokens only.
    cand_total_tokens = (sum(t for t in toks_c.values() if t is not None)
                         if all(t is not None for t in toks_c.values()) else None)
    cand_by_d = {}
    for d in dirs:
        m = arm_dir_metrics(d, True, target_cand, drawn_c, toks_c, sids_c,
                            fit_by_dir.get(d, []), probs)
        tok = m["planned_supervised_tokens"]
        m["planned_token_share"] = (tok / cand_total_tokens) if (cand_total_tokens and tok is not None) else None
        cand_by_d[d] = m
    spec_total_tokens = (sum(toks_s.values()) if all(t is not None for t in toks_s.values()) else None)
    spec_by_d = {}
    for d in dirs:
        eligible = d in set(spec_dirs)
        m = arm_dir_metrics(d, eligible, spec_target, drawn_s, toks_s, sids_s,
                            fit_by_dir.get(d, []) if eligible else [], spec_probs)
        if eligible:
            tok = m["planned_supervised_tokens"]
            m["planned_token_share"] = (tok / spec_total_tokens) if (spec_total_tokens and tok is not None) else None
        else:
            m["planned_token_share"] = 0.0
        spec_by_d[d] = m

    token_rows_count = {d: len(fit_by_dir.get(d, [])) for d in dirs}
    balance = _balance_from_token_totals(dirs, probs, toks_c, token_rows_count, bcfg,
                                         basis="PLANNED_DRAWABLE_SUPERVISED_TOKEN_SHARE")
    balance["unfilled_draws_total"] = sum(unfilled_c.values())
    balance["gradient_accumulation_steps"] = bcfg["gradient_accumulation_steps"]

    planned_gap = (abs(cand_total_tokens - spec_total_tokens)
                   if (cand_total_tokens is not None and spec_total_tokens is not None) else None)
    planned_tokens_matched = (planned_gap <= bcfg["token_tolerance"]
                              if planned_gap is not None else None)

    missing_fit = []
    by_d_cov = {}
    fit_binding_dirs = fit_binding_summary["by_direction"] if fit_binding_summary else {}
    for d in dirs:
        rows_d = fit_by_dir.get(d, [])
        scenario_groups = len({r["group"] for r in rows_d})
        text_ok = text_supported_by_dir.get(d, True)
        fit_available = bool(rows_d and text_ok)
        if not fit_available:
            missing_fit.append(d)
        if candidate_set is not None:
            v = cand_view_by_dir[d]
            mapping_fam_count = v["mapping_family_id_count"]
            sem_count = v["semantic_count"]
            gap = v["gap"]
            if gap is None and not fit_available:
                gap = {"direction": d, "reason": "FIT_CANDIDATE_ASSET_NOT_BOUND",
                       "detail": "direction has corpus projection but is not bound as usable FIT candidate asset",
                       "status_counts": {}}
        else:
            mapping_fam_count = None
            sem_count = None
            gap = None
            if not fit_available:
                gap = (dict(gap_overrides[d]) if isinstance(gap_overrides, dict) and d in gap_overrides
                       else {"direction": d, "reason": "MISSING_FIT_ROWS",
                             "detail": "no FIT candidate rows supplied for declared direction "
                                       "(reverse/pivot never substituted)",
                             "status_counts": {}})
        ancs = sorted({f for r in rows_d for f in (r.get("ancestor_families") or ())})
        by_d_cov[d] = {
            "direction": d, "status": "AVAILABLE" if fit_available else "MISSING",
            "available": fit_available, "rows": len(rows_d),
            "scenario_group_count": scenario_groups,
            "family_count": scenario_groups, "family_count_basis": "scenario_group",
            "mapping_family_id_count": mapping_fam_count,
            "mapping_family_id_available": mapping_fam_count is not None,
            "semantic_count": sem_count, "ancestor_family_digest_count": len(ancs),
            "ancestor_families_digest": digest(ancs),
            "row_ids_digest": digest(sorted(r["id"] for r in rows_d)),
            "text_candidate_supported": text_ok,
            "gap": gap, "data_admission": "UNKNOWN", "training_authorized": False,
        }

    role_coverage = {}
    for role in sorted(rows_by_role):
        r_by_d = {}
        for d in dirs:
            rows_d = rows_by_role[role].get(d, [])
            r_by_d[d] = {"rows": len(rows_d), "scenario_group_count": len({r["group"] for r in rows_d}),
                         "family_count": len({r["group"] for r in rows_d}),
                         "family_count_basis": "scenario_group", "present": bool(rows_d)}
        present = [d for d in dirs if r_by_d[d]["present"]]
        role_coverage[role] = {
            "role": role, "expected_directions": dirs, "present_directions": present,
            "missing_directions": [d for d in dirs if d not in present],
            "complete": len(present) == len(dirs),
            "total_rows": sum(r_by_d[d]["rows"] for d in dirs), "by_direction": r_by_d,
            "data_admission": "UNKNOWN", "training_authorized": False,
        }

    gap_reason_map = {d: by_d_cov[d]["gap"]["reason"] for d in missing_fit if by_d_cov[d]["gap"]}
    fields = {
        "contract": _field("contract", "PASS"),
        "fit_coverage": _field("fit_coverage", "PASS" if not missing_fit else "HOLD",
                               ["MISSING_FIT_DIRECTION:" + d for d in missing_fit],
                               "Provide checked text FIT candidates for missing directions" if missing_fit else None),
        "specialist_coverage": _field(
            "specialist_coverage", "PASS" if all(d not in missing_fit for d in spec_dirs) else "HOLD",
            ["SPECIALIST_FIT_DIRECTION_MISSING:" + d for d in spec_dirs if d in missing_fit],
            "Provide FIT rows for all declared specialist_directions" if any(d in missing_fit for d in spec_dirs) else None),
        "weights_and_balance": _field(
            "weights_and_balance", "PASS" if balance["state"] == "BALANCED" else "HOLD",
            balance["reasons"],
            "Bind model_ref with local tokenizer for verified supervised token counts and balance the "
            "planned token shares within token_share_tolerance" if balance["state"] != "BALANCED" else None),
        "planned_budget_match": _field(
            "planned_budget_match", "PASS" if planned_tokens_matched is True else "HOLD",
            (["PLANNED_ARM_TOTAL_TOKENS_DIFF_EXCEEDS_TOLERANCE"] if planned_tokens_matched is False
             else (["PLANNED_ARM_TOTAL_TOKENS_UNKNOWN"] if planned_tokens_matched is None else [])),
            "Adjust specialist/trilingual schedules or token_tolerance predeclaration" if planned_tokens_matched is not True else None),
        "role_partition": _field(
            "role_partition", "PASS" if role_partition_ok else "HOLD",
            ([role_partition_error] if role_partition_error else []),
            "Separate cross-role ancestor families, scenario groups, row IDs and normalized source/target text"
            if not role_partition_ok else None),
        "scoped_admission": _field(
            "scoped_admission", "PASS" if (admission_info and admission_info.get("admitted")) else "HOLD",
            ([] if (admission_info and admission_info.get("admitted"))
             else ["SCOPED_FIT_ADMISSION_NOT_VERIFIED"]),
            "Verify external HMAC credentials + snapshot checked alignment + Parquet + durable ledger via "
            "verify_scoped_training_admission"),
        "execution": _field("execution", "BLOCKED", ["SCOPED_GPU_EXECUTION_DISABLED"],
                            "Execution is intentionally BLOCKED in scoped T07B candidate service"),
    }
    coherent_fields = ("fit_coverage", "specialist_coverage", "weights_and_balance",
                       "planned_budget_match", "role_partition")
    plan_coherent = all(fields[k]["state"] == "PASS" for k in coherent_fields)
    planning_state = "CONTRACT_PLAN_COHERENT_ADMISSION_AND_EXECUTION_BLOCKED" if plan_coherent else "HOLD"

    execution = build_execution_gate(
        contract, missing_fit_directions=missing_fit, balance_state=balance["state"],
        role_partition_ok=role_partition_ok, admission_info=admission_info,
        gap_reasons=gap_reason_map)
    if planned_tokens_matched is False:
        execution["blockers"].append({
            "code": "PLANNED_ARM_TOTAL_TOKENS_MISMATCH",
            "reason": "planned zh_my_specialist vs trilingual_candidate supervised token totals differ by %s (> token_tolerance %s)"
                      % (planned_gap, bcfg["token_tolerance"]),
            "recovery": "Predeclare matched arm budgets/schedules so planned totals fall within token_tolerance before training",
        })
        execution["blocker_codes"] = sorted({b["code"] for b in execution["blockers"]})

    field_errors = [{"field": f["field"], "code": f["state"], "reason": f["reason"]}
                    for k, f in fields.items() if f["state"] == "HOLD"]
    body = {
        "schema": PLAN_SCHEMA, "scope": PLAN_SCOPE, "project_id": project_id,
        "namespace": namespace, "direction_contract_digest": contract.contract_digest,
        "contract": contract.manifest, "contract_version": contract.version,
        "x_language": contract.x_language, "languages": list(contract.languages),
        "expected_directions": dirs, "all_six_directions": list(contract.all_directions),
        "full_six_declared": len(dirs) == 6 and set(dirs) == set(contract.all_directions),
        "excluded_directions": list(contract.excluded_directions),
        "weights": {"declared": declared_weights, "probabilities": probs,
                    "source": weight_source, "declared_sum": sum(declared_weights.values())},
        "budget": {**bcfg, "renderer": SCOPED_PROMPT_RENDERER,
                   "prompt_format": "[<direction>] <source>\\n",
                   "schedule_policy": "EXACT_INTEGER_DEFICIT_ROUND_ROBIN_OVER_TARGET_DRAWS_CANONICAL_ROW_ID_CYCLE",
                   "micro_batch_size": 1, "total_target_micro_batches": total_draws},
        "specialist_directions": list(spec_dirs),
        "specialist_weights_normalized": spec_probs,
        "arms": {
            "base": {"arm": "base", "role_in_design": "ORIGINAL_MODEL_M0_GENERATION_ONLY",
                     "generation_only": True, "trained": False, "fit_rows_used": 0,
                     "planned_supervised_tokens": 0, "target_draws": 0, "drawn_micro_batches": 0,
                     "planned_token_share": None},
            "zh_my_specialist": {
                "arm": "zh_my_specialist", "role_in_design": "ZH_MY_SPECIALIST_M1",
                "trained": True, "generation_only": False, "scope_directions": list(spec_dirs),
                "target_draws_total": total_draws, "schedule_digest": sched_dig_s,
                "planned_total_supervised_tokens": spec_total_tokens,
                "by_direction": spec_by_d,
            },
            "trilingual_candidate": {
                "arm": "trilingual_candidate", "role_in_design": "TRILINGUAL_CANDIDATE_M2",
                "trained": True, "generation_only": False, "scope_directions": dirs,
                "target_draws_total": total_draws, "schedule_digest": sched_dig_c,
                "planned_total_supervised_tokens": cand_total_tokens,
                "by_direction": cand_by_d,
            },
        },
        "planned_arm_token_gap": planned_gap,
        "planned_arm_tokens_matched_within_tolerance": planned_tokens_matched,
        "token_accounting": {
            "source": token_source, "tokens_verified": tokens_verified,
            "tokenizer_digest": tokenizer_digest,
            "error": token_error_note,
            "prompt_masked": True, "completion_and_eos_supervised": True,
            "silent_truncation_allowed": False,
            "note": "Planned supervised tokens; actual training supervised tokens must be audited from per-direction execution receipts",
        },
        "coverage": {
            "complete": not missing_fit, "six_direction_complete": not missing_fit and len(dirs) == 6
            and set(dirs) == set(contract.all_directions),
            "present_fit_directions": [d for d in dirs if d not in set(missing_fit)],
            "missing_fit_directions": missing_fit, "missing_directions": list(missing_fit),
            "missing_count": len(missing_fit), "by_direction": by_d_cov,
            "family_count_note": "family_count here is scenario group count (family_count_basis='scenario_group'); "
                                 "mapping_family_id_count is mapping family_id count or None when mapping unbound (never conflated)",
            "cross_snapshot_history": (candidate_set.coverage["cross_snapshot_history"]
                                       if candidate_set is not None else None),
        },
        "role_partition": {
            "status": "VERIFIED_CANDIDATE_ISOLATION" if role_partition_ok else "CONFLICT",
            "role_isolation": "ENFORCED" if role_partition_ok else "VIOLATED",
            "binding_digest": binding_manifest.get("binding_digest") if binding_manifest else None,
            "manifest": binding_manifest,
            "error": role_partition_error,
            "durable_ledger_checked_separately": True,
            "data_admission": "UNKNOWN", "training_authorized": False,
        },
        "role_coverage": role_coverage,
        "training_balance_status": balance["state"],
        "training_balance": balance,
        "admission": admission_info if admission_info is not None else {
            "admitted": False, "data_admission": "UNKNOWN", "training_authorized": False,
            "reasons": ["ADMISSION_DRY_RUN_NOT_RUN"],
        },
        "fields": fields,
        "field_errors": field_errors,
        "blocking_fields": sorted(k for k, f in fields.items() if f["state"] == "HOLD"),
        "state": planning_state, "planning_status": planning_state,
        "plannable": bool(plan_coherent), "plan_coherent": bool(plan_coherent),
        "verification_kind": "DECLARED_PLAN_VERIFICATION",
        "authenticity_basis": "DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED",
        "execution": execution, "execution_state": "BLOCKED",
        "execution_blocked": True, "recovery_entrypoint": execution["recovery_entrypoint"],
        "missing_directions": list(missing_fit),
        "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False,
        "run_authorized": False, "verified_runnable": False, "confirmation_required": True,
        "gpu_allocated": False, "real_training_evidence": False,
        "synthetic_contract_only": True, "evidence_class": "PLAN_CONTRACT_ONLY_NOT_TRAINING",
        "scientific_adoption": "NOT_DETERMINED", "adoption": "NOT_DETERMINED",
        "sealed_independent_eval_read": False, "authenticity": "DECLARED_NOT_AUTHENTICATED",
    }
    return {**body, "plan_digest": digest(body)}


# ---------------------------------------------------------------------------
# Scoped training-receipt supervised-token audit (actual receipts vs predeclared)
# ---------------------------------------------------------------------------

def _training_receipt_fields(r):
    from dataclasses import asdict, is_dataclass
    if isinstance(r, dict):
        return dict(r)
    if is_dataclass(r):
        return asdict(r)
    raise ContractError("training receipt must be dict or TrainingReceipt dataclass")


def audit_six_direction_training_receipts(contract, *, plan=None, budget=None,
                                         weights=None, specialist_directions=None,
                                         receipts):
    """Audit actual per-direction supervised-token receipts against predeclaration.

    Predeclared weights/tolerances come from a self-digest ``plan``
    (tamper-evident predeclaration consistency) or explicit ``budget``/``weights``.

    DECLARED-RECEIPT VERIFICATION ONLY (F3, not authenticity): caller-supplied
    dict/TrainingReceipt values and flags (such as ``native_terminal_verified`` or
    ``receipt_kind``) are declared inputs, never proof of real native execution or
    service authenticity. This pure audit therefore NEVER sets ``budget_matched``,
    ``matched_budget_verified`` or ``real_training_evidence`` to True; it exposes
    ``declared_budget_matched`` for cross-arm math consistency on declared values
    and per-direction declared token balance states. Only a trusted service receipt
    store (e.g. outer compare_data_arms after on-disk receipt verification) may
    supply budget_matched=True to compare_six_directions.

    ``receipts`` maps arm -> dict (or TrainingReceipt). To verify per-direction
    token balance a dict receipt MUST carry ``per_direction`` mapping direction ->
    non-negative int supervised tokens (or {"supervised_tokens": int, ...}).
    Base M0 must have zero training updates; any positive base training violates
    the comparison contract.
    """
    require(isinstance(contract, DirectionSetContract), "DirectionSetContract required")
    plan_digest_val = None
    if plan is not None:
        require(type(plan) is dict and _is_hex64(plan.get("plan_digest")),
                "plan with 64-hex plan_digest required")
        body = {k: v for k, v in plan.items() if k != "plan_digest"}
        require(digest(body) == plan["plan_digest"], "plan predeclaration digest mismatch (tampered or stale plan)")
        plan_digest_val = plan["plan_digest"]
        p_w = plan["weights"]["probabilities"]
        declared_w = plan["weights"]["declared"]
        bcfg = _validate_budget({k: plan["budget"][k] for k in DEFAULT_BUDGET})
        spec_dirs = list(plan["specialist_directions"])
        for d in spec_dirs:
            require(d in contract.directions, "plan specialist direction outside contract")
        require(set(p_w) == set(contract.directions), "plan probabilities outside contract")
    else:
        bcfg = _validate_budget(budget)
        declared_w, p_w, _ = _validate_weights(weights, contract)
        spec_dirs = list(_validate_specialist_directions(specialist_directions, contract))

    require(isinstance(receipts, dict), "receipts must be dict of arm -> receipt")
    require(set(receipts) <= set(ARMS), "receipts contain unknown comparison arms")
    reasons = []
    cross_reasons = []
    per_arm = {}

    base_rec = receipts.get("base")
    base_trained = False
    if base_rec is not None:
        br = _training_receipt_fields(base_rec)
        upd = br.get("actual_updates") if type(br.get("actual_updates")) is int else br.get("updates")
        base_trained = bool(br.get("trained") is True or (type(upd) is int and upd > 0))
        if base_trained:
            cross_reasons.append("BASE_M0_MUST_BE_GENERATION_ONLY")

    dirs = list(contract.directions)
    cand_tokens, cand_rows_proxy = {}, {}
    cand_bal = None
    spec_missing = []
    arm_nativeness = []
    arm_extracted = {}

    for arm, spec_dirs_for_arm in (("trilingual_candidate", dirs), ("zh_my_specialist", spec_dirs)):
        r = receipts.get(arm)
        if r is None:
            cross_reasons.append("MISSING_ARM_TRAINING_RECEIPT:" + arm)
            per_arm[arm] = {"present": False, "native_verified": False, "service_authenticated": False, "reasons": ["MISSING_RECEIPT"]}
            arm_extracted[arm] = None
            continue
        d = _training_receipt_fields(r)
        native_verified = (d.get("receipt_kind") == "NATIVE_TRAINING_RECEIPT"
                           and d.get("native_terminal_verified") is True
                           and d.get("synthetic") is not True)
        synthetic = bool(d.get("synthetic") is True or d.get("receipt_kind") == "SYNTHETIC_CONTRACT_ONLY_RECEIPT"
                         or not native_verified)
        # Caller-declared flag only; never proof of service-authenticated native execution.
        arm_nativeness.append(False)
        tok = d.get("actual_tokens") if type(d.get("actual_tokens")) is int else None
        upd = d.get("actual_updates") if type(d.get("actual_updates")) is int else None
        seed = d.get("seed") if type(d.get("seed")) is int else None
        per_d_raw = d.get("per_direction")
        per_tok = None
        arm_r_reasons = []
        if isinstance(per_d_raw, dict):
            bad_dirs = sorted(set(per_d_raw) - set(dirs))
            if bad_dirs:
                arm_r_reasons.append("RECEIPT_DIRECTION_OUTSIDE_CONTRACT:" + ",".join(bad_dirs))
                cross_reasons.append("RECEIPT_DIRECTION_OUTSIDE_CONTRACT:" + arm)
            per_tok = {}
            for k, v in per_d_raw.items():
                if k not in dirs:
                    continue
                tv = v.get("supervised_tokens") if isinstance(v, dict) else v
                if type(tv) is int and not isinstance(tv, bool) and tv >= 0:
                    per_tok[k] = tv
                else:
                    per_tok[k] = None
                    arm_r_reasons.append("INVALID_PER_DIRECTION_TOKEN_COUNT:" + k)
        if tok is not None and per_tok is not None and all(v is not None for v in per_tok.values()):
            if sum(per_tok.values()) != tok:
                arm_r_reasons.append("RECEIPT_TOKEN_SUM_MISMATCH")
                cross_reasons.append("RECEIPT_TOKEN_SUM_MISMATCH:" + arm)
        if not native_verified:
            arm_r_reasons.append("DECLARED_RECEIPT_NOT_SERVICE_AUTHENTICATED")

        if arm == "trilingual_candidate":
            for dd in dirs:
                cand_tokens[dd] = (per_tok.get(dd) if per_tok is not None else None)
                cand_rows_proxy[dd] = (1 if (per_tok is not None and (per_tok.get(dd) or 0) > 0) else 0)
            if per_tok is None:
                cand_bal = _balance_from_token_totals(
                    dirs, p_w, {dd: None for dd in dirs}, {dd: 1 for dd in dirs}, bcfg,
                    basis="ACTUAL_RECEIPT_PER_DIRECTION_TOKENS")
                cand_bal["state"] = cand_bal["balance_status"] = "UNKNOWN_TOKENS"
                cand_bal["reasons"] = ["PER_DIRECTION_TOKEN_RECEIPTS_MISSING"]
            else:
                cand_bal = _balance_from_token_totals(
                    dirs, p_w, cand_tokens, cand_rows_proxy, bcfg,
                    basis="ACTUAL_RECEIPT_PER_DIRECTION_TOKENS")
        else:
            for dd in spec_dirs_for_arm:
                if per_tok is None or not per_tok.get(dd):
                    spec_missing.append(dd)
            for reason in arm_r_reasons:
                reasons.append("zh_my_specialist:" + reason)

        for reason in arm_r_reasons:
            if not reason.startswith("DECLARED_RECEIPT_NOT_SERVICE_AUTHENTICATED"):
                reasons.append(arm + ":" + reason)
        per_arm[arm] = {
            "present": True, "native_verified": False, "native_fields_declared": native_verified,
            "service_authenticated": False, "synthetic": synthetic,
            "actual_updates": upd, "actual_tokens": tok, "seed": seed,
            "base_digest": d.get("base_digest"), "manifest_digest": d.get("manifest_digest"),
            "artifact_digest": d.get("artifact_digest"), "plan_digest": d.get("plan_digest"),
            "per_direction_tokens": per_tok,
            "balance_state": (cand_bal["state"] if arm == "trilingual_candidate" else None),
            "reasons": arm_r_reasons,
        }
        arm_extracted[arm] = (d, per_tok)

    for a in ("zh_my_specialist", "trilingual_candidate"):
        ex = arm_extracted[a]
        if ex is not None:
            pd = ex[0].get("plan_digest")
            if plan_digest_val is not None and pd is not None and pd != plan_digest_val:
                cross_reasons.append("RECEIPT_PLAN_DIGEST_MISMATCH:" + a)
            if pd is not None and not _is_hex64(pd):
                cross_reasons.append("RECEIPT_PLAN_DIGEST_INVALID:" + a)

    s_ex, c_ex = arm_extracted.get("zh_my_specialist"), arm_extracted.get("trilingual_candidate")
    math_budget_ok = False
    if s_ex is not None and c_ex is not None:
        sd, cd_ = s_ex[0], c_ex[0]
        s_u, c_u = sd.get("actual_updates"), cd_.get("actual_updates")
        s_t, c_t = sd.get("actual_tokens"), cd_.get("actual_tokens")
        max_s = bcfg["max_steps"]
        utol, ttol = bcfg["update_tolerance"], bcfg["token_tolerance"]
        if not (s_u is not None and c_u is not None and s_u > 0 and c_u > 0
                and max(abs(s_u - max_s), abs(c_u - max_s), abs(s_u - c_u)) <= utol):
            cross_reasons.append("UPDATES")
        if not (s_t is not None and c_t is not None and s_t > 0 and c_t > 0 and abs(s_t - c_t) <= ttol):
            cross_reasons.append("TOKENS")
        if not (sd.get("seed") == cd_.get("seed") == bcfg["seed"]):
            cross_reasons.append("SEED")
        if not (sd.get("base_digest") and sd.get("base_digest") == cd_.get("base_digest")):
            cross_reasons.append("BASE")
        if not (sd.get("manifest_digest") and cd_.get("manifest_digest")
                and sd.get("manifest_digest") != cd_.get("manifest_digest")):
            cross_reasons.append("DATA_ARMS_MANIFEST")
        if not (sd.get("artifact_digest") and cd_.get("artifact_digest")
                and sd.get("artifact_digest") != cd_.get("artifact_digest")):
            cross_reasons.append("ARM_ARTIFACT_DISTINCT")
        math_budget_ok = not any(code in cross_reasons for code in
                                 ("UPDATES", "TOKENS", "SEED", "BASE", "DATA_ARMS_MANIFEST",
                                  "ARM_ARTIFACT_DISTINCT")) and not base_trained

    if base_trained:
        bal_state = "UNBALANCED"
        reasons.append("BASE_M0_MUST_BE_GENERATION_ONLY")
    elif cand_bal is None:
        bal_state = "UNKNOWN_TOKENS"
        reasons.append("CANDIDATE_TRAINING_RECEIPT_MISSING")
    elif cand_bal["state"] == "MISSING_DIRECTION" or spec_missing:
        bal_state = "MISSING_DIRECTION"
        for d in spec_missing:
            reasons.append("SPECIALIST_MISSING_TRAINED_DIRECTION:" + d)
    elif cand_bal["state"] == "UNBALANCED":
        bal_state = "UNBALANCED"
    elif cand_bal["state"] == "UNKNOWN_TOKENS" or s_ex is None or s_ex[1] is None:
        bal_state = "UNKNOWN_TOKENS"
    else:
        bal_state = "BALANCED"

    # F3: declared-receipt audit never self-certifies real training authenticity or budget authority.
    real_training = False
    matched_budget_verified = False
    by_d_balance = cand_bal["by_direction"] if cand_bal is not None else {}
    reasons = list(dict.fromkeys(reasons + (cand_bal["reasons"] if cand_bal else [])))
    all_reasons = list(dict.fromkeys(reasons + cross_reasons))
    body = {
        "state": bal_state, "balance_status": bal_state,
        "basis": "ACTUAL_RECEIPT_PER_DIRECTION_TOKENS_VS_PREDECLARED_PLAN",
        "reasons": all_reasons, "balance_reasons": reasons, "cross_arm_reasons": list(dict.fromkeys(cross_reasons)),
        "by_direction": by_d_balance, "per_arm": per_arm,
        "specialist_missing_directions": sorted(set(spec_missing)),
        "token_share_tolerance": bcfg["token_share_tolerance"],
        "token_tolerance": bcfg["token_tolerance"], "update_tolerance": bcfg["update_tolerance"],
        "verification_kind": "DECLARED_RECEIPT_VERIFICATION",
        "authenticity_basis": "DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED",
        "contract_budget_consistent": bool(math_budget_ok),
        "declared_budget_matched": bool(math_budget_ok),
        "matched_budget_verified": matched_budget_verified,
        "budget_matched": matched_budget_verified,
        "base_model_trained": base_trained,
        "plan_digest": plan_digest_val,
        "real_training_evidence": False, "synthetic_contract_only": True,
        "training_authorized": False, "adoption": "NOT_DETERMINED",
    }
    return body


# ---------------------------------------------------------------------------
# Approved-directory bundle loading (never reads sealed INDEPENDENT_EVAL)
# ---------------------------------------------------------------------------

def _bundle_file(bundle_root, rel, *, max_bytes=MAX_BUNDLE_FILE_BYTES):
    if not (isinstance(rel, str) and bool(rel.strip())) or chr(0) in rel:
        raise ScopedBoundaryError("BUNDLE_PATH_INVALID", "bundle file relative path required")
    rel_clean = rel.replace(chr(92), "/")
    if rel_clean.startswith("/") or re.match(r"^[A-Za-z]:", rel_clean):
        raise ScopedBoundaryError("BUNDLE_PATH_ABSOLUTE",
                                  "bundle file path must be relative to bundle root")
    root = Path(bundle_root).resolve()
    p = (root / rel_clean).resolve()
    if not (p.is_relative_to(root) and p != root):
        raise ScopedBoundaryError("BUNDLE_PATH_ESCAPE", "bundle file path escapes bundle root")
    low = (rel_clean + " " + p.name).lower()
    if "independent_eval" in low or "independent-eval" in low:
        raise ScopedBoundaryError("SEALED_INDEPENDENT_EVAL_FORBIDDEN",
                                  "sealed INDEPENDENT_EVAL files are never opened by scoped workflow")
    require(p.is_file() and not p.is_symlink(), "bundle file missing or not a plain file: " + rel_clean)
    require(p.stat().st_size <= max_bytes, "bundle file exceeds size bound: " + rel_clean)
    return p


def _bundle_subdir(bundle_root, rel):
    if not (isinstance(rel, str) and bool(rel.strip())) or chr(0) in rel:
        raise ScopedBoundaryError("BUNDLE_PATH_INVALID", "bundle subdirectory relative path required")
    rel_clean = rel.replace(chr(92), "/")
    if rel_clean.startswith("/") or re.match(r"^[A-Za-z]:", rel_clean):
        raise ScopedBoundaryError("BUNDLE_PATH_ABSOLUTE", "bundle subdirectory path must be relative")
    root = Path(bundle_root).resolve()
    p = (root / rel_clean).resolve()
    if not (p.is_relative_to(root) and p != root):
        raise ScopedBoundaryError("BUNDLE_PATH_ESCAPE", "bundle subdirectory escapes bundle root")
    if "independent_eval" in rel_clean.lower():
        raise ScopedBoundaryError("SEALED_INDEPENDENT_EVAL_FORBIDDEN", "sealed INDEPENDENT_EVAL path forbidden")
    require(p.is_dir() and not p.is_symlink(), "bundle subdirectory missing or symlink: " + rel_clean)
    return p


def _load_bundle_manifest(bundle_root):
    p = _bundle_file(bundle_root, "manifest.json", max_bytes=MAX_BUNDLE_JSON_BYTES)
    manifest = loads(p.read_bytes())
    require(isinstance(manifest, dict), "bundle manifest.json must be JSON object")
    schema = manifest.get("schema")
    require(schema in (None, BUNDLE_SCHEMA), "unsupported bundle manifest schema")
    return manifest


def _json_entry(bundle_root, entry, inline_key, file_key):
    val = entry.get(inline_key)
    if val is not None:
        return val
    rel = entry.get(file_key)
    if rel is None:
        return None
    p = _bundle_file(bundle_root, rel, max_bytes=MAX_BUNDLE_JSON_BYTES)
    return loads(p.read_bytes())


def _read_jsonl_rows(bundle_root, rel):
    p = _bundle_file(bundle_root, rel, max_bytes=MAX_BUNDLE_JSON_BYTES)
    raw = p.read_bytes()
    rows = []
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        require(len(rows) < MAX_ROWS_BUNDLE, "bundle JSONL row limit exceeded")
        obj = loads(line)
        require(isinstance(obj, dict), "bundle JSONL row must be object")
        rows.append(obj)
    return rows, hash_bytes(raw).hexdigest()


def _clean_root_rows(rows, role):
    out = []
    for r in rows:
        require(isinstance(r, dict), "JSONL candidate row must be object")
        rr = {
            "id": r.get("id"), "group": r.get("group"),
            "role": r.get("role", role),
            "origin": r.get("origin") if isinstance(r.get("origin"), str) and r["origin"].strip() else "scoped_jsonl_bundle",
            "direction": r.get("direction"), "source": r.get("source"), "target": r.get("target"),
        }
        out.append(rr)
    return out


def load_bundle_planning_inputs(service, project_id, bundle_dir, *, contract,
                                namespace="engineering_fixture"):
    """Load bundle inputs from an approved directory for planning/admission.

    Returns dict with fit, roles, candidate_set, snapshot, family_namespace,
    gap_overrides, manifest, bundle_root. Raises ContractError/ValueError on
    cross-project, sealed-file, path-escape, forged role or contract violations.
    """
    require(isinstance(contract, DirectionSetContract), "DirectionSetContract required")
    root = _scoped_asset_path(service, bundle_dir, "data_ref")
    require(root.is_dir(), "data_ref must resolve to an approved bundle directory")
    manifest = _load_bundle_manifest(root)
    mns = manifest.get("namespace", namespace)
    if not (mns == namespace and namespace in NAMESPACES):
        raise ScopedBoundaryError("BUNDLE_NAMESPACE_MISMATCH", "bundle namespace mismatch")
    asset_project = manifest.get("asset_project", project_id)
    if not (isinstance(asset_project, str) and asset_project == project_id):
        raise ScopedBoundaryError("CROSS_PROJECT_BUNDLE",
                                  "bundle asset_project must equal the requesting service project_id")
    family_namespace = manifest.get("family_namespace")

    snapshot = None
    candidate_set = None
    snap_rel = manifest.get("snapshot_file") or "snapshot.jsonl"
    snap_path = None
    try:
        snap_path = _bundle_file(root, snap_rel)
    except ScopedBoundaryError:
        raise
    except ContractError:
        snap_path = None
    if snap_path is not None:
        snapshot = read_snapshot(snap_path.read_bytes())
        require(isinstance(family_namespace, str) and bool(family_namespace.strip()),
                "manifest family_namespace required with snapshot")
        history = None
        h_files = manifest.get("history_files")
        if h_files is not None:
            require(type(h_files) is list and all(isinstance(x, str) for x in h_files),
                    "history_files must be list of relative paths")
            history = [read_snapshot(_bundle_file(root, hf).read_bytes()) for hf in h_files]
        candidate_set = project_direction_candidates(
            snapshot, contract=contract, family_namespace=family_namespace,
            history=history, role="FIT")

    fit_assets = {}
    roles_assets = {}
    gap_overrides = {}
    fit_spec = manifest.get("fit")
    if fit_spec is not None:
        require(isinstance(fit_spec, dict), "manifest fit must be {direction: entry}")
        if not set(fit_spec) <= set(contract.directions):
            raise ScopedBoundaryError("FIT_DIRECTION_OUTSIDE_CONTRACT",
                                      "manifest fit contains directions outside contract.directions")
        for d in sorted(fit_spec):
            entry = fit_spec[d]
            require(isinstance(entry, dict), "manifest fit entry must be object for " + d)
            pq_rel = entry.get("parquet")
            require(isinstance(pq_rel, str) and pq_rel.strip(), "manifest fit parquet path required")
            try:
                pq_path = _bundle_file(root, pq_rel)
            except ScopedBoundaryError:
                raise
            except ContractError:
                gap_overrides[d] = {"direction": d, "reason": "FIT_PARQUET_MISSING",
                                    "detail": "declared Parquet file missing for direction (not fabricated)",
                                    "status_counts": {}}
                continue
            if not pq_path.is_file():
                gap_overrides[d] = {"direction": d, "reason": "FIT_PARQUET_MISSING",
                                    "detail": "declared Parquet file missing for direction (not fabricated)",
                                    "status_counts": {}}
                continue
            try:
                receipt = _json_entry(root, entry, "receipt", "receipt_file")
            except ScopedBoundaryError:
                raise
            except ContractError as exc:
                gap_overrides[d] = {"direction": d, "reason": "FIT_PARQUET_RECEIPT_INVALID",
                                    "detail": str(exc)[:120], "status_counts": {}}
                continue
            if not isinstance(receipt, dict):
                gap_overrides[d] = {"direction": d, "reason": "FIT_PARQUET_RECEIPT_MISSING",
                                    "detail": "Parquet receipt missing/unverifiable for direction",
                                    "status_counts": {}}
                continue
            try:
                asset = reopen_directional_parquet(pq_path, receipt, contract=contract)
            except ContractError as exc:
                gap_overrides[d] = {"direction": d, "reason": "FIT_PARQUET_VERIFICATION_FAILED",
                                    "detail": "Parquet reopen/hash/receipt verification failed: " + str(exc)[:120],
                                    "status_counts": {}}
                continue
            require(asset.role == "FIT", "FIT Parquet asset role mismatch")
            require(asset.project == project_id and asset.namespace == namespace,
                    "FIT Parquet asset project/namespace mismatch")
            require(all(r["direction"] == d for r in asset.rows),
                    "FIT Parquet direction does not match manifest key")
            try:
                mapping_list = _json_entry(root, entry, "mapping", "mapping_file")
                if snapshot is not None and isinstance(mapping_list, list) and mapping_list:
                    # Snapshot-bound checked alignment + hash + ancestry check on each row.
                    verify_directional_candidate(
                        asset, contract=contract, mapping=mapping_list, snapshot=snapshot)
            except ScopedBoundaryError:
                raise
            except ContractError as exc:
                gap_overrides[d] = {"direction": d, "reason": "FIT_MAPPING_SNAPSHOT_VERIFICATION_FAILED",
                                    "detail": "mapping/checked-alignment verification failed: " + str(exc)[:120],
                                    "status_counts": {}}
                continue
            fit_assets[d] = asset

        held_out = manifest.get("held_out") or {}
        require(isinstance(held_out, dict), "manifest held_out must be object")
        if "INDEPENDENT_EVAL" in held_out:
            raise ScopedBoundaryError("SEALED_INDEPENDENT_EVAL_FORBIDDEN",
                                      "INDEPENDENT_EVAL is sealed and never bound by scoped workflow")
        require(set(held_out) <= {"DEV_SELECTION", "RETENTION"}, "unsupported held_out role")
        for role, hspec in held_out.items():
            require(isinstance(hspec, dict), "held_out role spec must be direction map")
            require(set(hspec) <= set(contract.directions), "held_out direction outside contract")
            roles_assets[role] = {}
            for d, entry in hspec.items():
                if isinstance(entry, dict) and "rows_file" in entry:
                    rows, src_d = _read_jsonl_rows(root, entry["rows_file"])
                    rows = _clean_root_rows(rows, role)
                    roles_assets[role][d] = import_directional_rows(
                        project_id, namespace, "translation", role, src_d, rows, contract=contract)
                    continue
                require(isinstance(entry, dict) and isinstance(entry.get("parquet"), str),
                        "held_out entry requires parquet or rows_file")
                pq_path = _bundle_file(root, entry["parquet"])
                receipt = _json_entry(root, entry, "receipt", "receipt_file")
                require(isinstance(receipt, dict), "held_out Parquet receipt required")
                asset = reopen_directional_parquet(pq_path, receipt, contract=contract)
                require(asset.role == role and asset.project == project_id
                        and asset.namespace == namespace and all(r["direction"] == d for r in asset.rows),
                        "held_out asset role/direction/project mismatch")
                roles_assets[role][d] = asset
        fit_out = fit_assets
    else:
        # JSONL role_files bundle path (planning candidate views only; admission fails closed).
        role_files = manifest.get("role_files")
        if role_files is None:
            role_files = {}
            for role, fname in (("FIT", "fit.jsonl"), ("DEV_SELECTION", "dev_selection.jsonl"),
                                ("RETENTION", "retention.jsonl")):
                try:
                    _bundle_file(root, fname)
                    role_files[role] = fname
                except ScopedBoundaryError:
                    raise
                except ContractError:
                    pass
        require(isinstance(role_files, dict), "manifest role_files must be dict")
        require("INDEPENDENT_EVAL" not in role_files
                and set(role_files) <= {"FIT", "DEV_SELECTION", "RETENTION"},
                "role_files roles limited to FIT/DEV_SELECTION/RETENTION")
        role_rows = {}
        for role, rel in sorted(role_files.items()):
            rows, _ = _read_jsonl_rows(root, rel)
            rows = _clean_root_rows(rows, role)
            for r in rows:
                require(r["role"] == role, "JSONL row role mismatch with role_files key")
            role_rows[role] = rows
        fit_out = role_rows.get("FIT")
        roles_assets = {k: v for k, v in role_rows.items() if k != "FIT"}

    return {
        "fit": fit_out, "roles": roles_assets, "candidate_set": candidate_set,
        "snapshot": snapshot, "family_namespace": family_namespace,
        "gap_overrides": gap_overrides, "manifest": manifest, "bundle_root": root,
        "namespace": namespace, "asset_project": project_id,
    }


def load_scoped_tokenizer(service, model_ref):
    """Load a local tokenizer offline from an approved directory (never downloads)."""
    require(isinstance(model_ref, str) and model_ref.strip(), "model_ref path required")
    p = _scoped_asset_path(service, model_ref, "model_ref")
    require(p.is_dir(), "model_ref must be an approved local directory")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True, trust_remote_code=False)
    return tok


def build_bundle_plan(service, project_id, *, contract, data_ref=None, model_ref=None,
                      weights=None, budget=None, specialist_directions=None,
                      namespace="engineering_fixture", run_admission_dry_run=True):
    """Service helper: bind approved data/tokenizer and run side-effect-free plan."""
    service.store.project(project_id)
    require(namespace == "engineering_fixture",
            "scoped HTTP planning restricted to engineering_fixture candidate namespace")
    tokenizer, token_error = None, None
    fit, roles, candidate_set, gap_overrides, admission_info = None, None, None, None, None
    if data_ref is not None:
        loaded = load_bundle_planning_inputs(
            service, project_id, data_ref, contract=contract, namespace=namespace)
        fit, roles = loaded["fit"], loaded["roles"]
        candidate_set, gap_overrides = loaded["candidate_set"], loaded["gap_overrides"]
        if run_admission_dry_run:
            admission_info = verify_scoped_training_admission(
                service, project_id, contract=contract, bundle_dir=data_ref,
                namespace=namespace, record_ledger=False, _loaded=loaded)
    else:
        admission_info = {"admitted": False, "data_admission": "UNKNOWN",
                          "training_authorized": False, "reasons": ["DATA_REF_NOT_BOUND"]}

    if model_ref is not None:
        try:
            tokenizer = load_scoped_tokenizer(service, model_ref)
        except Exception as exc:
            token_error = type(exc).__name__ + ": " + str(exc)[:180]
            tokenizer = None
    elif data_ref is not None and isinstance(loaded["manifest"].get("tokenizer_dir"), str):
        try:
            tdir = _bundle_subdir(loaded["bundle_root"], loaded["manifest"]["tokenizer_dir"])
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(tdir), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            token_error = type(exc).__name__ + ": " + str(exc)[:180]
            tokenizer = None

    plan = build_six_direction_plan(
        project_id, contract=contract, fit=fit, roles=roles, weights=weights, budget=budget,
        tokenizer=tokenizer, candidate_set=candidate_set, specialist_directions=specialist_directions,
        namespace=namespace, token_error_note=token_error, gap_overrides=gap_overrides,
        admission_info=admission_info)
    # Plan side-effect-free: never mutates ledger or submission state. Bind tokenizer flags by digest.
    plan_body = {k: v for k, v in plan.items() if k != "plan_digest"}
    plan_body["model_ref_bound"] = model_ref is not None
    plan_body["tokenizer_loaded"] = tokenizer is not None
    plan = {**plan_body, "plan_digest": digest(plan_body)}
    return plan


# ---------------------------------------------------------------------------
# Fail-closed scoped training data admission verification
# ---------------------------------------------------------------------------

def _empty_dir_admission(direction, reasons):
    return {
        "direction": direction, "admitted": False, "reasons": list(reasons),
        "rows": 0, "asset_id": None, "logical_digest": None, "file_sha256": None,
        "mapping_digest": None, "snapshot_sha256": None,
        "snapshot_verified": False, "parquet_verified": False, "mapping_verified": False,
        "hmac_verified": False, "ledger_clean": False,
        "authority": None, "credential_id": None, "verification_receipt_digest": None,
        "gap": None,
    }


def verify_scoped_training_admission(service, project_id, *, contract, bundle_dir,
                                     namespace="engineering_fixture", record_ledger=False,
                                     _loaded=None):
    """Fail-closed scoped six-direction FIT data-admission verification.

    Requires ALL of: startup-bound DirectionalAdmissionVerifier, pinned external
    HMAC credential bound to every digest, independent Parquet reopen + file hash,
    T07A verify_directional_candidate against read_snapshot checked alignments,
    and clean durable role-partition ledger + cross-role isolation. On overall
    success with record_ledger=True, FIT partition keys and the admission receipt
    are persisted atomically (conflicting concurrent writes roll back). When
    record_ledger=True rejected attempts are also persisted as receipts (never
    polluting FIT partition keys).

    Data admission NEVER authorizes GPU execution: training_authorized stays False.
    """
    service.store.project(project_id)
    require(isinstance(contract, DirectionSetContract), "DirectionSetContract required")
    dirs = list(contract.directions)
    verifier = getattr(service, "_directional_admission_verifier", None)
    verifier_ok = isinstance(verifier, DirectionalAdmissionVerifier)
    global_reasons = []
    if not verifier_ok:
        global_reasons.append("SCOPED_ADMISSION_VERIFIER_NOT_CONFIGURED")

    _schema_db = _ledger_connect(service)
    _schema_db.close()

    try:
        loaded = _loaded or load_bundle_planning_inputs(
            service, project_id, bundle_dir, contract=contract, namespace=namespace)
    except FileNotFoundError:
        global_reasons.append("BUNDLE_LOAD_FAILED_MISSING_FILE")
        by_d = {}
        for d in dirs:
            by_d[d] = _empty_dir_admission(d, list(global_reasons) + ["FIT_PARQUET_MISSING"])
        r_err = _admission_result(
            project_id, contract, namespace, False, by_d, global_reasons,
            ledger_recorded=False, verifier_key_id=(verifier.key_id if verifier_ok else None),
            cross_role_detail=None, dry_run=(not record_ledger))
        return {**r_err, "ledger_keys_inserted": 0, "replayed": False}
    except ScopedBoundaryError:
        raise
    except ContractError as exc:
        msg = str(exc)
        global_reasons.append("BUNDLE_SNAPSHOT_OR_HISTORY_REJECTED:" + msg[:160])
        by_d = {d: _empty_dir_admission(d, list(global_reasons)) for d in dirs}
        r_err = _admission_result(
            project_id, contract, namespace, False, by_d, global_reasons,
            ledger_recorded=False, verifier_key_id=(verifier.key_id if verifier_ok else None),
            cross_role_detail=None, dry_run=(not record_ledger))
        return {**r_err, "ledger_keys_inserted": 0, "replayed": False}

    manifest = loaded["manifest"]
    root = loaded["bundle_root"]
    snapshot = loaded["snapshot"]
    candidate_set = loaded["candidate_set"]
    gap_overrides = loaded.get("gap_overrides") or {}
    if snapshot is None:
        global_reasons.append("CORPUS_SNAPSHOT_MISSING")
    fit_manifest = manifest.get("fit")
    fit_manifest = fit_manifest if isinstance(fit_manifest, dict) else {}

    by_d = {}
    fit_assets_for_ledger = {}
    for d in dirs:
        reasons = list(global_reasons)
        entry_out = _empty_dir_admission(d, [])
        if isinstance(gap_overrides.get(d), dict):
            gcode = gap_overrides[d].get("reason")
            if isinstance(gcode, str):
                reasons.append(gcode)
        if candidate_set is not None and d in candidate_set.missing_directions:
            v = candidate_set.view(d)
            g = v["gap"]
            if g:
                entry_out["gap"] = dict(g)
                reasons.append(g["reason"])
            else:
                reasons.append("FIT_CORPUS_DIRECTION_MISSING")

        fit_entry = fit_manifest.get(d)
        asset, receipt, mapping_list = None, None, None
        pq_path, file_sha = None, None
        if not isinstance(fit_entry, dict) or not isinstance(fit_entry.get("parquet"), str):
            reasons.append("FIT_PARQUET_ENTRY_MISSING")
        else:
            try:
                pq_path = _bundle_file(root, fit_entry["parquet"])
            except ScopedBoundaryError:
                raise
            except ContractError:
                reasons.append("FIT_PARQUET_MISSING")
                pq_path = None
            if pq_path is None or not pq_path.is_file():
                if "FIT_PARQUET_MISSING" not in reasons:
                    reasons.append("FIT_PARQUET_MISSING")
            else:
                try:
                    receipt = _json_entry(root, fit_entry, "receipt", "receipt_file")
                    if not isinstance(receipt, dict):
                        reasons.append("FIT_PARQUET_RECEIPT_MISSING")
                    else:
                        asset = reopen_directional_parquet(pq_path, receipt, contract=contract)
                        file_sha = hash_bytes(pq_path.read_bytes()).hexdigest()
                        entry_out["parquet_verified"] = True
                        entry_out["file_sha256"] = file_sha
                except ScopedBoundaryError:
                    raise
                except Exception as exc:
                    reasons.append("PARQUET_REOPEN_FAILED:" + type(exc).__name__)
                    asset = None

            try:
                mapping_list = _json_entry(root, fit_entry, "mapping", "mapping_file")
            except ScopedBoundaryError:
                raise
            except Exception:
                mapping_list = None
                reasons.append("MAPPING_INVALID_OR_UNREADABLE")
            if not isinstance(mapping_list, list) or not mapping_list:
                if "MAPPING_MISSING" not in reasons:
                    reasons.append("MAPPING_MISSING")
                mapping_list = None

        if asset is not None:
            entry_out["asset_id"] = asset.identity
            entry_out["logical_digest"] = asset.logical_digest
            entry_out["rows"] = len(asset.rows)
            entry_out["snapshot_sha256"] = asset.source_digest
            if asset.role != "FIT" or asset.project != project_id or asset.namespace != namespace \
                    or any(r["direction"] != d for r in asset.rows):
                reasons.append("ASSET_PROJECT_ROLE_DIRECTION_MISMATCH")
            if mapping_list is not None:
                try:
                    md = mapping_digest(mapping_list)
                    entry_out["mapping_digest"] = md
                    entry_out["mapping_verified"] = True
                except Exception:
                    reasons.append("MAPPING_DIGEST_INVALID")
            if snapshot is not None and mapping_list is not None and entry_out["mapping_verified"]:
                try:
                    ver = verify_directional_candidate(
                        asset, contract=contract, mapping=mapping_list, snapshot=snapshot,
                        expected_mapping_digest=entry_out["mapping_digest"],
                        family_namespace=loaded["family_namespace"])
                    entry_out["snapshot_verified"] = True
                    entry_out["verification_receipt_digest"] = ver["receipt_digest"]
                except Exception as exc:
                    reasons.append("SNAPSHOT_VERIFICATION_FAILED:" + str(exc)[:120])
            elif snapshot is None and "CORPUS_SNAPSHOT_MISSING" not in reasons:
                reasons.append("CORPUS_SNAPSHOT_MISSING")
            fit_assets_for_ledger[d] = asset

        cred_body = None
        if verifier_ok:
            credential = fit_entry.get("credential") if isinstance(fit_entry, dict) else None
            if not isinstance(credential, dict):
                reasons.append("EXTERNAL_HMAC_CREDENTIAL_MISSING")
            elif asset is not None and entry_out["mapping_digest"] is not None and file_sha is not None:
                expected = {
                    "project": project_id, "namespace": namespace, "role": "FIT",
                    "direction": d, "contract_digest": contract.contract_digest,
                    "asset_id": asset.identity, "logical_digest": asset.logical_digest,
                    "file_sha256": file_sha, "mapping_digest": entry_out["mapping_digest"],
                    "snapshot_sha256": asset.source_digest,
                }
                try:
                    cred_body = verifier.verify(credential, expected=expected)
                    entry_out["hmac_verified"] = True
                    entry_out["authority"] = cred_body["authority"]
                    entry_out["credential_id"] = cred_body["credential_id"]
                    if "pairs" in cred_body:
                        approved = {tuple(p) for p in cred_body["pairs"]}
                        if not (mapping_list and all(
                                (m["semantic_id"], m["src"], m["tgt"]) in approved for m in mapping_list)):
                            reasons.append("PAIR_NOT_IN_CREDENTIAL_WHITELIST")
                except ContractError as exc:
                    reasons.append("CREDENTIAL_REJECTED:" + str(exc)[:100])
        else:
            reasons.append("SCOPED_ADMISSION_VERIFIER_NOT_CONFIGURED")

        if asset is not None:
            db = _ledger_connect(service)
            try:
                conflicts = _ledger_conflicts(
                    db, project_id, "FIT", _row_partition_keys(namespace, asset.rows))
            finally:
                db.close()
            if conflicts:
                reasons.append("CROSS_ROLE_LEDGER_CONFLICT")
                entry_out["ledger_conflict_count"] = len(conflicts)
            else:
                entry_out["ledger_clean"] = True

        required_flags = ("snapshot_verified", "parquet_verified", "mapping_verified",
                          "hmac_verified", "ledger_clean")
        dir_ok = bool(asset is not None and not reasons and all(entry_out[k] for k in required_flags))
        entry_out["admitted"] = dir_ok
        entry_out["reasons"] = list(dict.fromkeys(reasons))
        by_d[d] = entry_out

    # Cross-role in-memory isolation across loaded FIT and held-out role assets.
    role_assets_for_bind = {}
    if loaded["fit"] and isinstance(loaded["fit"], dict) and loaded["fit"]:
        if all(isinstance(v, DirectionalTextAsset) for v in loaded["fit"].values()):
            role_assets_for_bind["FIT"] = list(loaded["fit"].values())
    if loaded["roles"]:
        for role, rmap in loaded["roles"].items():
            vals = list(rmap.values()) if isinstance(rmap, dict) else rmap
            if vals and all(isinstance(v, DirectionalTextAsset) for v in vals):
                role_assets_for_bind[role] = vals
    cross_role_conflict = False
    cross_role_detail = None
    if "FIT" in role_assets_for_bind and len(role_assets_for_bind) >= 1:
        try:
            bind_directional_roles(role_assets_for_bind, contract=contract)
        except ContractError as exc:
            cross_role_conflict = True
            cross_role_detail = str(exc)[:200]
            global_reasons.append("CROSS_ROLE_PARTITION_CONFLICT")

    all_dirs_ok = bool(dirs) and all(by_d[d]["admitted"] for d in dirs)
    if cross_role_conflict:
        for d in dirs:
            by_d[d]["admitted"] = False
            if "CROSS_ROLE_PARTITION_CONFLICT" not in by_d[d]["reasons"]:
                by_d[d]["reasons"].append("CROSS_ROLE_PARTITION_CONFLICT")
        all_dirs_ok = False

    ledger_recorded = False
    ledger_keys_written = 0
    if all_dirs_ok and record_ledger and verifier_ok:
        try:
            with _ledger_tx(service) as db:
                now = time.time()
                for d in dirs:
                    asset = fit_assets_for_ledger[d]
                    keys = _row_partition_keys(namespace, asset.rows)
                    conflicts = _ledger_conflicts(db, project_id, "FIT", keys)
                    if conflicts:
                        raise ContractError("concurrent cross-role partition conflict on ledger commit")
                    for kind, key in keys:
                        cur = db.execute(
                            "INSERT OR IGNORE INTO directional_partition_keys"
                            "(project,kind,key,role,namespace,asset_id,contract_digest,created_at)"
                            " VALUES(?,?,?,?,?,?,?,?)",
                            (project_id, kind, key, "FIT", namespace, asset.identity,
                             contract.contract_digest, now))
                        ledger_keys_written += int(cur.rowcount == 1)
            ledger_recorded = True
        except ContractError:
            ledger_recorded = False
            all_dirs_ok = False
            global_reasons.append("CROSS_ROLE_LEDGER_CONFLICT")
            for d in dirs:
                by_d[d]["admitted"] = False
                if "CROSS_ROLE_LEDGER_CONFLICT" not in by_d[d]["reasons"]:
                    by_d[d]["reasons"].append("CROSS_ROLE_LEDGER_CONFLICT")

    if not all_dirs_ok and not global_reasons:
        global_reasons.extend(sorted({r for d in dirs for r in by_d[d]["reasons"] if r}))

    receipt = _admission_result(
        project_id, contract, namespace, all_dirs_ok, by_d, global_reasons,
        ledger_recorded=ledger_recorded, verifier_key_id=(verifier.key_id if verifier_ok else None),
        cross_role_detail=cross_role_detail, dry_run=(not record_ledger))
    # Receipt digest is content-addressed over the deterministic admission decision
    # (like T05B archive receipts): volatile per-call write counters and replay flags
    # are outer fields outside the digest, so identical re-verification replays the
    # exact same receipt_digest and never duplicates stored receipts.
    if record_ledger:
        with _ledger_tx(service) as db:
            db.execute(
                "INSERT OR IGNORE INTO directional_admission_receipts"
                "(receipt_digest,project_id,direction_contract_digest,admitted,receipt_json,created_at)"
                " VALUES(?,?,?,?,?,?)",
                (receipt["receipt_digest"], project_id, contract.contract_digest,
                 int(receipt["admitted"]), canonical(receipt).decode("utf-8"), time.time()))
    return {**receipt, "ledger_keys_inserted": ledger_keys_written,
            "replayed": bool(ledger_recorded and ledger_keys_written == 0)}


def _admission_result(project_id, contract, namespace, admitted, by_d, reasons, *,
                      ledger_recorded, verifier_key_id, cross_role_detail, dry_run=False):
    dirs = list(contract.directions)
    admitted_dirs = [d for d in dirs if by_d[d]["admitted"]]
    rejected_dirs = [d for d in dirs if not by_d[d]["admitted"]]
    missing_dirs = sorted({d for d in rejected_dirs
                           if "FIT_PARQUET_ENTRY_MISSING" in by_d[d]["reasons"]
                           or "FIT_PARQUET_MISSING" in by_d[d]["reasons"] or by_d[d]["gap"] is not None})
    body = {
        "schema": SCOPED_ADMISSION_SCHEMA,
        "scope": "SCOPED_DIRECTIONAL_TRAINING_ADMISSION",
        "project_id": project_id, "namespace": namespace,
        "direction_contract_digest": contract.contract_digest,
        "contract_version": contract.version, "x_language": contract.x_language,
        "expected_directions": dirs,
        "admitted": bool(admitted), "decision": "ADMITTED" if admitted else "REJECTED",
        "fit_data_admitted": bool(admitted),
        "data_admission": ("ADMITTED" if (admitted and not dry_run) else "UNKNOWN"),
        "dry_run": bool(dry_run), "would_admit": bool(admitted),
        "admission_committed": bool(admitted and ledger_recorded),
        "admitted_directions": admitted_dirs, "rejected_directions": rejected_dirs,
        "missing_directions": missing_dirs,
        "by_direction": by_d, "reasons": list(dict.fromkeys(reasons)),
        "cross_role_partition": ("CONFLICT" if cross_role_detail else "NO_CROSS_ROLE_CONFLICT_OBSERVED"),
        "cross_role_detail": cross_role_detail,
        "role_isolation": "ENFORCED" if not cross_role_detail else "VIOLATED",
        "verifier_configured": verifier_key_id is not None,
        "verifier_key_id": verifier_key_id,
        "ledger_recorded": bool(ledger_recorded),
        "verification_kind": "DECLARED_RECEIPT_AND_CREDENTIAL_VERIFICATION",
        "authenticity_basis": "DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED",
        "authority_semantics": "FIT_DATA_ADMISSION_ONLY_NEVER_GPU_OR_EXECUTION_AUTHORIZATION",
        "data_admission_is_not_execution_authorization": True,
        "training_authorized": False, "runnable": False, "execution_blocked": True,
        "execution_state": "BLOCKED", "gpu_allocated": False,
        "sealed_independent_eval_read": False, "includes_reference_text": False,
        "includes_row_data": False, "scientific_adoption": "NOT_DETERMINED",
        "adoption": "NOT_DETERMINED",
    }
    return {**body, "receipt_digest": digest(body)}


def list_directional_admission_receipts(service, project_id):
    service.store.project(project_id)
    db = _ledger_connect(service)
    try:
        rows = db.execute(
            "SELECT receipt_json FROM directional_admission_receipts WHERE project_id=? ORDER BY rowid DESC LIMIT 100",
            (project_id,)).fetchall()
    finally:
        db.close()
    out = []
    for r in rows:
        rec = loads(r["receipt_json"])
        if isinstance(rec, dict) and rec.get("project_id") == project_id and _is_hex64(rec.get("receipt_digest")):
            if digest({k: v for k, v in rec.items() if k != "receipt_digest"}) == rec["receipt_digest"]:
                out.append(rec)
    return {
        "scope": "DIRECTIONAL_ADMISSION_RECEIPTS", "project_id": project_id,
        "records": out, "count": len(out), "runnable": False, "training_authorized": False,
    }


# ---------------------------------------------------------------------------
# Service-side real scoring + three-arm comparison over approved bundle
# ---------------------------------------------------------------------------

def run_scoped_comparison(service, project_id, *, contract, data_ref,
                          namespace="engineering_fixture"):
    """Compute contract-scoped Scored records on server from bundle references/outputs.

    References and hypotheses are read only from ``data_ref`` inside approved
    roots (never inline client metric numbers); scoring uses real T07A
    ``score_directional``. Output is always labeled synthetic/contract-only
    (``synthetic_contract_only=True``, ``real_training_evidence=False``) because
    scoped candidate bundles never prove native GPU training lineage here.
    """
    service.store.project(project_id)
    require(isinstance(contract, DirectionSetContract), "DirectionSetContract required")
    require(namespace == "engineering_fixture" and namespace in NAMESPACES,
            "scoped comparison restricted to engineering_fixture candidate namespace")
    from ..contracts import DatasetManifest

    plan = build_bundle_plan(
        service, project_id, contract=contract, data_ref=data_ref,
        namespace=namespace, run_admission_dry_run=True)
    admission_full = verify_scoped_training_admission(
        service, project_id, contract=contract, bundle_dir=data_ref,
        namespace=namespace, record_ledger=False)

    root = _scoped_asset_path(service, data_ref, "data_ref")
    manifest = _load_bundle_manifest(root)
    evals = manifest.get("evaluations")
    require(isinstance(evals, dict) and bool(evals), "bundle manifest evaluations dict required")
    require("INDEPENDENT_EVAL" not in evals and set(evals) <= {"DEV_SELECTION", "RETENTION"},
            "evaluations roles limited to DEV_SELECTION and separate RETENTION (INDEPENDENT_EVAL sealed)")

    dev_scores, ret_scores = {}, {}
    for role, target_map in (("DEV_SELECTION", dev_scores), ("RETENTION", ret_scores)):
        if role not in evals:
            continue
        spec = evals[role]
        require(isinstance(spec, dict), "evaluation spec must be object for " + role)
        rows_rel = spec.get("rows_file")
        require(isinstance(rows_rel, str) and rows_rel, "evaluation rows_file required")
        rows_path = _bundle_file(root, rows_rel, max_bytes=MAX_BUNDLE_JSON_BYTES)
        raw_rows = rows_path.read_bytes()
        rows = []
        for line in raw_rows.split(b"\n"):
            if line.strip():
                obj = loads(line)
                require(isinstance(obj, dict), "evaluation reference row must be object")
                rows.append(obj)
        source_digest = hash_bytes(raw_rows).hexdigest()
        view_name = EVAL_VIEWS[role]
        m_digest = digest({"namespace": namespace, "role": role, "view": view_name,
                           "source": source_digest, "rows": rows})
        ds_manifest = DatasetManifest(m_digest, role, view_name, namespace)
        proto_spec = spec.get("protocol") or {"metric": "chrfpp", "scoped": "t07b-six-direction"}
        protocol = protocol_for(role, proto_spec)
        controls = spec.get("controls") or {"max_new_tokens": 32, "do_sample": False}
        family_resamples = spec.get("family_resamples", 20)
        require(type(family_resamples) is int and 0 <= family_resamples <= 200,
                "evaluations family_resamples must be int in [0, 200] for scoped service")
        family_seed = spec.get("family_seed", 0)
        models_spec = spec.get("models")
        require(isinstance(models_spec, dict), "evaluation models map required")
        require(set(models_spec) <= set(ARMS), "evaluation models must use comparison arm names")
        for arm in ARMS:
            if arm not in models_spec or models_spec[arm] is None:
                continue
            ms = models_spec[arm]
            require(isinstance(ms, dict), "arm model spec must be object")
            model_digest = ms.get("model_digest")
            require(_is_hex64(model_digest), "model_digest must be 64-hex in evaluation spec")
            out_rel = ms.get("outputs_file")
            require(isinstance(out_rel, str) and out_rel, "outputs_file required for each scored arm")
            out_path = _bundle_file(root, out_rel, max_bytes=MAX_BUNDLE_JSON_BYTES)
            outputs = loads(out_path.read_bytes())
            require(type(outputs) is list, "outputs file must hold JSON list")
            severe_labels = _json_entry(root, ms, "severe_labels", "severe_labels_file")
            route_digest = ms.get("route_digest") or digest({
                "scoped_route": "six-direction-contract-only", "arm": arm, "namespace": namespace})
            blind_read = ms.get("blind_read")
            sc = score_directional(
                ds_manifest, rows, source_digest, protocol, model_digest, outputs,
                contract=contract, route_digest=route_digest, controls=controls,
                severe_labels=severe_labels, blind_read=blind_read,
                family_resamples=family_resamples, family_seed=family_seed)
            target_map[arm] = sc

    comp = compare_six_directions(
        dev_scores, contract=contract, retention_scores=ret_scores or None,
        budget_matched=False, training_balance=None,
        training_resources=None, synthetic_contract_only=True)

    compact_admission = {
        "admitted": admission_full["admitted"], "data_admission": admission_full["data_admission"],
        "admitted_directions": admission_full["admitted_directions"],
        "rejected_directions": admission_full["rejected_directions"],
        "reasons": admission_full["reasons"], "receipt_digest": admission_full["receipt_digest"],
        "training_authorized": False,
    }
    body = {k: v for k, v in comp.items() if k != "report_digest"}
    body.update({
        "project_id": project_id, "namespace": namespace,
        "plan_digest": plan["plan_digest"], "plan_state": plan["state"],
        "training_balance_status": "NOT_ASSESSED",
        "training_balance": {"state": "NOT_ASSESSED",
                             "reasons": ["NO_ACTUAL_TRAINING_RECEIPTS_IN_CONTRACT_ONLY_COMPARISON"],
                             "basis": "NOT_ASSESSED_NO_TRAINING_RUN"},
        "planned_schedule_balance": plan["training_balance"],
        "planned_schedule_balance_status": plan["training_balance_status"],
        "verification_kind": "DECLARED_SCORE_RECEIPT_VERIFICATION",
        "authenticity_basis": "DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED",
        "admission": compact_admission,
        "execution": plan["execution"], "execution_state": "BLOCKED",
        "execution_blocked": True,
        "recovery_entrypoint": plan["recovery_entrypoint"],
        "eval_protocol_roles": sorted(evals),
        "real_training_evidence": False, "synthetic_contract_only": True,
        "evidence_class": "SYNTHETIC_CONTRACT_ONLY",
        "training_authorized": False, "runnable": False,
        "data_admission": "UNKNOWN", "adoption": "NOT_DETERMINED",
        "adoption_status": "NOT_DETERMINED", "scientific_adoption": "NOT_DETERMINED",
        "sealed_independent_eval_read": False, "includes_reference_text": False,
        "includes_output_text": False, "includes_row_data": False,
    })
    return {**body, "report_digest": digest(body)}
