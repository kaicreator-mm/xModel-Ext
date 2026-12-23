"""Scoped directional translation typed candidate and processing primitives (T07A).

These primitives require an explicit DirectionSetContract and never widen
legacy.DIRECTIONS or change legacy TextAsset validation/admission. Scoped assets
are candidate-only: metadata, views and receipts always declare data_admission
UNKNOWN and training_authorized False. Training admission continues to belong
exclusively to external admission verification (not implemented or granted here).
"""
from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
from pathlib import Path
import re

from ...contracts import ROLES, canonical, digest, loads, require, ContractError
from ...contracts.directional import DirectionSetContract
from ...contracts.identity import sha256, namespace, nonempty
from . import (
    EVAL_VIEWS, FIELDS, MAX_ROWS, MAX_TEXT_BYTES, META, VIEWS, TextAsset, _keys,
    _native, _norm, features, read_parquet, read_arrow, write_parquet, write_arrow,
    _file_hashes,
)

DIRECTIONAL_ASSET_SCOPE = "directional_candidate_v1"
ROLE_BINDING_SCHEMA = "xmodel-ext-directional-role-binding-v1"
_STORAGE_MAX_BYTES = 128 * 1024 * 1024
_LANG_PART = re.compile(r"[a-z]{2,3}")


def _require_contract(contract):
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract required")
    return contract


def _valid_pair_code(direction):
    if not isinstance(direction, str):
        return False
    parts = direction.split("-")
    return (len(parts) == 2 and all(_LANG_PART.fullmatch(p) is not None for p in parts)
            and parts[0] != parts[1])


def _validate_directional(role, rows):
    require(role in ROLES, "invalid directional asset role")
    require(type(rows) is list and 0 < len(rows) <= MAX_ROWS,
            "bounded nonempty directional asset required")
    expected = set((*META, *FIELDS["translation"], "ancestor_families"))
    ids = set()
    for r in rows:
        require(type(r) is dict and set(r) == expected,
                "directional translation row schema mismatch (unsupported kind/fields)")
        require(r["role"] == role, "directional row role mismatch")
        for k in (*META, *FIELDS["translation"]):
            v = r[k]
            require(isinstance(v, str) and len(v.encode("utf-8")) <= MAX_TEXT_BYTES and bool(v.strip()),
                    "invalid " + k)
        require(_valid_pair_code(r["direction"]), "invalid directional language pair code")
        require(r["id"] == r["id"].strip() and r["id"] not in ids,
                "duplicate or noncanonical directional row id")
        ids.add(r["id"])
        families = r["ancestor_families"]
        require(type(families) is list and families and families == sorted(set(families)),
                "invalid directional ancestry")
        for f in families:
            sha256(f)
    return rows


@dataclass(frozen=True, slots=True)
class DirectionalTextAsset:
    """Candidate-only translation asset supporting explicit non-legacy directions.

    Deliberately NOT a TextAsset subclass: legacy DatasetRegistry.publish_typed,
    legacy combine/import and legacy training admission continue to reject it.
    Use scoped processing/view/IO functions (which require `contract`) for it.
    """

    project: str
    namespace: str
    kind: str
    role: str
    source_digest: str
    parent_ids: tuple[str, ...]
    operation_digest: str
    records_json: tuple[str, ...]

    def __post_init__(self):
        nonempty(self.project)
        namespace(self.namespace)
        sha256(self.source_digest)
        sha256(self.operation_digest)
        require(type(self.parent_ids) is tuple
                and len(set(self.parent_ids)) == len(self.parent_ids), "invalid parents")
        for p in self.parent_ids:
            sha256(p)
        require(self.kind == "translation",
                "directional typed asset supports translation text kind only")
        require(type(self.records_json) is tuple, "immutable records required")
        rows = self.rows
        _validate_directional(self.role, rows)
        require(tuple(canonical(r).decode() for r in rows) == self.records_json,
                "noncanonical records")

    @property
    def rows(self):
        return [loads(r) for r in self.records_json]

    @property
    def schema_digest(self):
        return digest({"version": 2, "kind": self.kind, "features": features(self.kind).to_dict()})

    @property
    def logical_digest(self):
        return digest({"schema": self.schema_digest, "ordered_rows": self.rows})

    @property
    def identity(self):
        return digest({"asset_scope": DIRECTIONAL_ASSET_SCOPE, "version": 1,
                       "project": self.project, "namespace": self.namespace,
                       "kind": self.kind, "role": self.role, "source": self.source_digest,
                       "parents": list(self.parent_ids), "operation": self.operation_digest,
                       "logical": self.logical_digest})

    def native(self):
        return _native(self.kind, self.rows)

    def metadata(self):
        return {"schema_version": 1, "asset_scope": DIRECTIONAL_ASSET_SCOPE,
                "asset_id": self.identity, "schema_digest": self.schema_digest,
                "logical_digest": self.logical_digest, "project": self.project,
                "namespace": self.namespace, "kind": self.kind, "role": self.role,
                "source_digest": self.source_digest, "parents": list(self.parent_ids),
                "operation_digest": self.operation_digest, "rows": len(self.records_json),
                "data_admission": "UNKNOWN", "training_authorized": False}


def _asset_from_rows(project, ns, role, source_digest, parent_ids, operation, rows):
    return DirectionalTextAsset(project, ns, "translation", role, source_digest, tuple(parent_ids),
                                digest(operation), tuple(canonical(r).decode() for r in rows))


def _check_asset_contract(asset, contract, *, allowed_roles=None):
    _require_contract(contract)
    require(isinstance(asset, DirectionalTextAsset), "scoped DirectionalTextAsset required")
    if allowed_roles is not None:
        require(asset.role in allowed_roles, "directional asset role not allowed for this operation")
    for r in asset.rows:
        contract.require_direction(r["direction"])
    return asset


def import_directional_rows(project, ns, kind, role, source_digest, rows, *, contract):
    """Scoped translation root import requiring explicit contract; no admission grant.

    Root rows carry exactly (id, group, role, origin, direction, source, target);
    caller-supplied ancestry or dialogue speaker fields are rejected. Directions
    must be declared in `contract.directions`.
    """
    _require_contract(contract)
    require(kind == "translation", "unsupported directional kind %r: translation text only" % (kind,))
    sha256(source_digest)
    require(role in ROLES, "invalid directional import role")
    require(type(rows) is list and bool(rows), "nonempty import rows required")
    fields = set((*META, *FIELDS["translation"]))
    out = []
    for r in rows:
        require(type(r) is dict and set(r) == fields,
                "directional root fields mismatch (unsupported kind or speaker fields)")
        require(isinstance(r.get("group"), str) and bool(r["group"].strip()), "invalid group")
        contract.require_direction(r["direction"])
        family = digest({"project": project, "namespace": ns, "source": source_digest,
                         "group": r["group"]})
        out.append({**r, "ancestor_families": [family]})
    ds = _native(kind, out)
    rows_native = list(ds)
    _validate_directional(role, rows_native)
    return _asset_from_rows(project, ns, role, source_digest, (),
                            {"method": "directional_root_import_v1",
                             "contract_digest": contract.contract_digest, "role": role},
                            rows_native)


def directional_view(asset, name, *, contract):
    """Scoped consumer view of a DirectionalTextAsset bound to explicit contract."""
    _check_asset_contract(asset, contract)
    require(isinstance(name, str), "view name required")
    allowed = (VIEWS["translation"] if asset.role == "FIT"
               else (EVAL_VIEWS[asset.role],))
    require(name in allowed, "incompatible consumer view")
    fields = ("direction", "source") if name == "FIT_PROMPTS_ONLY" else FIELDS["translation"]
    ds = asset.native().select_columns([*META, *fields, "ancestor_families"])
    rows = list(ds)
    return {"asset_id": asset.identity, "asset_scope": DIRECTIONAL_ASSET_SCOPE,
            "kind": asset.kind, "role": asset.role, "view": name,
            "contract_digest": contract.contract_digest,
            "directions": sorted({r["direction"] for r in rows}), "rows": rows,
            "view_digest": digest({"asset": asset.identity, "view": name,
                                  "contract_digest": contract.contract_digest, "rows": rows}),
            "data_admission": "UNKNOWN", "training_authorized": False}


def check_directional_partitions(assets, *, contract):
    """Cross-role partition isolation check over explicit contract directions.

    Accepts DirectionalTextAsset (and read-only legacy TextAsset) items sharing one
    (project, namespace). Any shared ancestor family, scenario group, row ID or
    normalized input key across different roles is rejected.
    """
    _require_contract(contract)
    require(type(assets) in (list, tuple) and bool(assets)
            and all(isinstance(a, (DirectionalTextAsset, TextAsset)) for a in assets),
            "directional/legacy text assets required")
    scope = set()
    for a in assets:
        require(a.kind == "translation", "partition check requires translation text assets")
        scope.add((a.project, a.namespace))
        for r in a.rows:
            contract.require_direction(r["direction"])
    require(len(scope) == 1, "cross-project/namespace in directional assets")
    families, ids, groups, texts = {}, {}, {}, {}
    for a in assets:
        for r in a.rows:
            for mapping, keys, label in (
                    (families, r["ancestor_families"], "ancestor family"),
                    (groups, [r["group"]], "scenario group"),
                    (ids, [r["id"]], "row id"),
                    (texts, _keys(a.kind, r), "normalized input")):
                for key in keys:
                    prev = mapping.setdefault(key, a.role)
                    require(prev == a.role,
                            "cross-role partition overlap on %s between roles %s and %s"
                            % (label, prev, a.role))
    return True


def combine_directional(assets, *, contract, seed=None, probabilities=None):
    """Combine per-direction FIT candidates under explicit contract (candidate-only)."""
    _require_contract(contract)
    require(type(assets) in (list, tuple) and bool(assets)
            and all(isinstance(x, DirectionalTextAsset) for x in assets),
            "directional FIT assets required")
    check_directional_partitions(assets, contract=contract)
    a = assets[0]
    require(a.role == "FIT" and all(x.role == "FIT" for x in assets), "FIT combination role required")
    all_ids = [r["id"] for x in assets for r in x.rows]
    require(len(set(all_ids)) == len(all_ids), "duplicate row id in directional combination")
    from datasets import concatenate_datasets, interleave_datasets
    if probabilities is None:
        require(seed is None, "seed without probabilities is invalid")
        ds = concatenate_datasets([x.native() for x in assets])
    else:
        require(type(seed) is int and len(probabilities) == len(assets)
                and all(isinstance(p, (int, float)) and not isinstance(p, bool) and p > 0
                        for p in probabilities) and abs(sum(probabilities) - 1) < 1e-9,
                "invalid directional mixing controls")
        ds = interleave_datasets([x.native() for x in assets], probabilities=probabilities,
                                 seed=seed, stopping_strategy="first_exhausted")
    return _asset_from_rows(a.project, a.namespace, a.role,
                            digest([x.source_digest for x in assets]),
                            tuple(x.identity for x in assets),
                            {"method": "directional_mix_v1", "contract_digest": contract.contract_digest,
                             "seed": seed, "probabilities": probabilities}, list(ds))


def write_directional_parquet(asset, path, *, contract):
    """Write scoped directional asset to a new Parquet path under explicit contract."""
    _check_asset_contract(asset, contract)
    return write_parquet(asset, path)


def _rebuild_from_rows(rows, receipt):
    required = ("project", "namespace", "kind", "role", "source_digest", "parents",
                "operation_digest", "rows")
    require(type(receipt) is dict and all(k in receipt for k in required),
            "receipt missing asset reconstruction fields")
    require(type(receipt["parents"]) in (list, tuple), "receipt parents must be list")
    try:
        asset = DirectionalTextAsset(
            receipt["project"], receipt["namespace"], receipt["kind"], receipt["role"],
            receipt["source_digest"], tuple(receipt["parents"]), receipt["operation_digest"],
            tuple(canonical(r).decode() for r in rows))
    except TypeError as exc:
        raise ContractError("invalid receipt reconstruction fields") from exc
    require(asset.metadata() == {k: receipt.get(k) for k in asset.metadata()},
            "reopened asset metadata drift")
    return asset


def read_directional_parquet(asset, path, receipt, *, contract):
    _check_asset_contract(asset, contract)
    return read_parquet(asset, path, receipt)


def reopen_directional_parquet(path, receipt, *, contract):
    """Independently reopen a Parquet file from disk + receipt under explicit contract.

    Does not take an in-memory asset: reconstructs the asset from physical Parquet
    bytes, verifies file hash, Arrow features, logical digest, full receipt equality
    and explicit contract direction membership. Returns DirectionalTextAsset.
    """
    _require_contract(contract)
    path = Path(path)
    require(type(receipt) is dict and receipt.get("format") == "parquet"
            and receipt.get("asset_scope") == DIRECTIONAL_ASSET_SCOPE,
            "scoped directional parquet receipt required")
    require(receipt.get("training_authorized") is False and receipt.get("data_admission") == "UNKNOWN",
            "receipt must not declare training authorization")
    require(path.is_file() and not path.is_symlink() and path.suffix == ".parquet"
            and path.stat().st_size <= _STORAGE_MAX_BYTES, "bounded parquet file required")
    file_sha = hash_bytes(path.read_bytes()).hexdigest()
    require(file_sha == receipt.get("file_sha256"), "parquet file hash drift")
    from datasets import Dataset
    ds = Dataset.from_parquet(str(path))
    require(ds.features.to_dict() == features("translation").to_dict(), "parquet features drift")
    rows = [dict(r) for r in ds]
    require(len(rows) == receipt.get("rows"), "parquet row count drift")
    asset = _rebuild_from_rows(rows, receipt)
    _check_asset_contract(asset, contract)
    expected = {**asset.metadata(), "format": "parquet", "file_sha256": file_sha}
    require(receipt == expected, "parquet receipt/asset digest mismatch")
    return asset


def write_directional_arrow(asset, path, *, contract):
    _check_asset_contract(asset, contract)
    return write_arrow(asset, path)


def read_directional_arrow(asset, path, receipt, *, contract):
    _check_asset_contract(asset, contract)
    return read_arrow(asset, path, receipt)


def reopen_directional_arrow(path, receipt, *, contract):
    """Independently reopen an HF Arrow directory from disk + receipt and contract."""
    _require_contract(contract)
    path = Path(path)
    require(type(receipt) is dict and receipt.get("format") == "arrow"
            and receipt.get("asset_scope") == DIRECTIONAL_ASSET_SCOPE,
            "scoped directional arrow receipt required")
    require(receipt.get("training_authorized") is False and receipt.get("data_admission") == "UNKNOWN",
            "receipt must not declare training authorization")
    hashes = _file_hashes(path)
    from datasets import load_from_disk
    ds = load_from_disk(str(path))
    require(ds.features.to_dict() == features("translation").to_dict(), "arrow features drift")
    rows = [dict(r) for r in ds]
    require(len(rows) == receipt.get("rows"), "arrow row count drift")
    asset = _rebuild_from_rows(rows, receipt)
    _check_asset_contract(asset, contract)
    expected = {**asset.metadata(), "format": "arrow", "file_hashes": hashes}
    require(receipt == expected, "arrow receipt/asset digest mismatch")
    return asset


@dataclass(frozen=True, slots=True)
class DirectionalRoleBinding:
    """Verified per-role per-direction binding summary (digests/counts only)."""

    contract: DirectionSetContract
    role_names: tuple[str, ...]
    summary_json: str

    def __post_init__(self):
        _require_contract(self.contract)
        require(type(self.role_names) is tuple and tuple(sorted(set(self.role_names))) == self.role_names,
                "canonical role names required")
        obj = loads(self.summary_json)
        require(canonical(obj).decode() == self.summary_json and type(obj) is dict
                and set(obj) == set(self.role_names), "noncanonical role binding summary")

    @property
    def roles(self):
        return loads(self.summary_json)

    @property
    def manifest(self):
        body = {"schema": ROLE_BINDING_SCHEMA, "schema_version": 1,
                "contract_digest": self.contract.contract_digest,
                "contract_version": self.contract.version,
                "languages": list(self.contract.languages),
                "directions": list(self.contract.directions),
                "roles": list(self.role_names), "role_summary": self.roles,
                "role_isolation": "ENFORCED", "includes_reference_text": False,
                "includes_row_data": False, "data_admission": "UNKNOWN",
                "training_authorized": False}
        return {**body, "binding_digest": digest(body)}

    def require_role_complete(self, role):
        require(role in self.role_names, "role %r is not bound in this role binding" % (role,))
        summary = self.roles[role]
        require(summary["complete"],
                "role %s missing directions %s (no rows fabricated)"
                % (role, summary["missing_directions"]))
        return summary


def _coerce_role_assets(role, spec, contract):
    """Normalize role binding spec into {direction: {"rows": [...], "assets": set()}}."""
    by_dir = {}
    assets_with_hint = []
    if isinstance(spec, (DirectionalTextAsset, TextAsset)):
        assets_with_hint.append((None, spec))
    elif type(spec) is dict:
        for d, sub in spec.items():
            contract.require_direction(d)
            if isinstance(sub, (DirectionalTextAsset, TextAsset)):
                subs = [sub]
            elif type(sub) in (list, tuple):
                subs = list(sub)
            else:
                raise ContractError("role binding direction entry must map to text assets")
            for a in subs:
                assets_with_hint.append((d, a))
    elif type(spec) in (list, tuple):
        for a in spec:
            assets_with_hint.append((None, a))
    else:
        raise ContractError("role binding entry must be an asset, sequence of assets or direction mapping")

    seen_ids = set()
    for hint, a in assets_with_hint:
        require(isinstance(a, (DirectionalTextAsset, TextAsset)) and a.kind == "translation",
                "directional role binding requires translation text assets")
        require(a.role == role and all(r.get("role") == role for r in a.rows),
                "role binding mismatch: asset role %s != declared role %s" % (a.role, role))
        meta = a.metadata()
        require(meta.get("training_authorized") is False and meta.get("data_admission") == "UNKNOWN",
                "asset must not self-declare training admission")
        for r in a.rows:
            contract.require_direction(r["direction"])
            if hint is not None:
                require(r["direction"] == hint, "direction key does not match asset row directions")
            require(r["id"] not in seen_ids, "duplicate row id within role binding")
            seen_ids.add(r["id"])
            entry = by_dir.setdefault(r["direction"], {"rows": [], "assets": set()})
            entry["rows"].append(r)
            entry["assets"].add(a.identity)
    return by_dir


def bind_directional_roles(role_bindings, *, contract):
    """Bind explicit data roles to per-direction text candidates with isolation.

    `role_bindings` maps role (FIT / DEV_SELECTION / INDEPENDENT_EVAL / RETENTION)
    to a DirectionalTextAsset/TextAsset (or sequence or {direction: asset(s)}).
    Missing directions per role are reported as explicit gaps (never fabricated).
    Cross-role collisions on ancestor family, scenario group, row id, normalized
    source or normalized target raise ContractError. Output manifest contains only
    counts/digests/asset IDs and never grants training authorization.

    Count semantics: in `by_direction[d]`, `family_count` is retained for backward
    compatibility and equals `scenario_group_count` (distinct row `group`), tagged
    by `family_count_basis="scenario_group"`. `mapping_family_id_count` is the
    distinct mapping `family_id` count only when every row explicitly carries
    `family_id`, otherwise None (UNKNOWN — typed asset rows do not carry mapping
    family_id and it is never conflated with scenario group count). For mapping-bound
    `family_id` counts, use DirectionCandidateSet views/coverage which tag
    `family_count_basis="mapping_family_id"`.
    """
    _require_contract(contract)
    require(type(role_bindings) is dict and bool(role_bindings), "nonempty role binding dict required")
    role_names = tuple(sorted(role_bindings))
    for role in role_names:
        require(isinstance(role, str) and role in ROLES, "unsupported role binding role %r" % (role,))

    normalized = {role: _coerce_role_assets(role, role_bindings[role], contract)
                  for role in role_names}
    global_keys = {}
    for role in role_names:
        by_dir = normalized[role]
        for d in sorted(by_dir):
            for r in by_dir[d]["rows"]:
                row_keys = ({("ID", r["id"]), ("GROUP", r["group"]),
                             ("SRC", digest(_norm(r["source"]))),
                             ("TGT", digest(_norm(r["target"])))}
                            | {("FAMILY", f) for f in r["ancestor_families"]})
                for key in row_keys:
                    prev = global_keys.setdefault(key, role)
                    require(prev == role,
                            "cross-role partition conflict on %s between roles %s and %s"
                            % (key[0], prev, role))

    expected = list(contract.directions)
    summary = {}
    for role in role_names:
        by_dir = normalized[role]
        present, missing, by_d = [], [], {}
        for d in expected:
            entry = by_dir.get(d, {"rows": [], "assets": set()})
            rows_d = entry["rows"]
            fams = {r["group"] for r in rows_d}
            ancs = {f for r in rows_d for f in r["ancestor_families"]}
            if rows_d:
                present.append(d)
            else:
                missing.append(d)
            by_d[d] = {"direction": d, "rows": len(rows_d), "present": bool(rows_d),
                       "family_count": len(fams),
                       "family_count_basis": "scenario_group",
                       "scenario_group_count": len(fams),
                       "mapping_family_id_count": (
                           len({r["family_id"] for r in rows_d})
                           if rows_d and all(isinstance(r.get("family_id"), str) and r["family_id"]
                                             for r in rows_d) else None),
                       "ancestor_family_count": len(ancs),
                       "asset_ids": sorted(entry["assets"]),
                       "row_ids_digest": digest(sorted(r["id"] for r in rows_d)),
                       "families_digest": digest(sorted(fams))}
        summary[role] = {"role": role, "expected_directions": expected,
                         "present_directions": present, "missing_directions": missing,
                         "complete": not missing,
                         "total_rows": sum(v["rows"] for v in by_d.values()),
                         "by_direction": by_d, "data_admission": "UNKNOWN",
                         "training_authorized": False}
    summary_json = canonical(summary).decode()
    return DirectionalRoleBinding(contract, role_names, summary_json)
