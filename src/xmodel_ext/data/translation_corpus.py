"""MT-Corpus v1 interchange and candidate projection.

This module checks supplied snapshots. It cannot authenticate semantic review,
source rights, historical exposure or training authorization.
"""
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

from ..contracts import canonical, digest, loads, require, ContractError, DIRECTIONS
from ..contracts.directional import DirectionSetContract

_ID = re.compile(r"[a-zA-Z0-9_.:-]+")
_LANG = re.compile(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8})*")
_HASH = re.compile(r"[a-f0-9]{64}")
_UNIT = set("schema_version semantic_id family_id domain kind split state synthetic "
            "training_admitted external_accepted admission_status sources expressions "
            "alignments constraints flags".split())
_SOURCE = set("dataset version record_id path file_sha256 row direction original_split "
              "original_family original_status".split())
_EXPRESSION = set("id text sha256 origin producer parents speakers".split())
_EDGE = set("src tgt status evidence".split())
_MAPPING = set("row_id semantic_id family_id src tgt kind source_speakers target_speakers "
               "src_sha256 tgt_sha256 alignment_evidence".split())
_SPLITS = {"train", "cal", "dev", "diagnostic", "test", "unassigned"}
_HELD_OUT_ORIGINAL_SPLITS = {"cal", "dev", "diagnostic", "test"}
_UNKNOWN_SPLITS = {"unknown", "unassigned"}


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _strings(value):
    return type(value) is list and all(_text(x) for x in value)


def _hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _validate_unit(unit):
    require(type(unit) is dict and set(unit) == _UNIT, "unit fields mismatch")
    require(unit["schema_version"] == "1.0.0", "unsupported corpus version")
    require(all(_matches(_ID, unit[k]) for k in ("semantic_id", "family_id")), "invalid unit identity")
    require(_text(unit["domain"]) and unit["kind"] in ("text", "dialogue"), "invalid domain or kind")
    require(isinstance(unit["split"], str) and unit["split"] in _SPLITS, "invalid split")
    require(unit["state"] in ("candidate", "review", "quarantine"), "invalid state")
    require(type(unit["synthetic"]) is bool and unit["training_admitted"] is False
            and unit["external_accepted"] is False
            and unit["admission_status"] == "PENDING_VERIFICATION", "invalid admission declaration")
    require(_strings(unit["flags"]), "invalid flags")
    if unit["state"] == "candidate":
        require(unit["split"] != "unassigned" and not unit["flags"], "unresolved candidate")
    require(type(unit["constraints"]) is dict
            and all(_text(k) and _text(v) for k, v in unit["constraints"].items()), "invalid constraints")
    require(type(unit["sources"]) is list and unit["sources"], "sources required")
    for source in unit["sources"]:
        require(type(source) is dict and set(source) == _SOURCE, "source fields mismatch")
        require(_matches(_ID, source["dataset"]) and _matches(_HASH, source["file_sha256"]),
                "invalid source identity")
        require(type(source["row"]) is int and source["row"] >= 1, "invalid source row")
        require(all(_text(source[k]) for k in _SOURCE - {"row"}), "invalid source metadata")
    expressions = unit["expressions"]
    require(type(expressions) is dict and len(expressions) >= 2, "two languages required")
    by_id = {}
    for lang, variants in expressions.items():
        require(_matches(_LANG, lang) and type(variants) is list and variants, "invalid language")
        for expression in variants:
            require(type(expression) is dict and set(expression) == _EXPRESSION, "expression fields mismatch")
            eid = expression["id"]
            require(_matches(_ID, eid) and eid not in by_id, "duplicate or invalid expression ID")
            require(_text(expression["text"]) and _hash(expression["text"]) == expression["sha256"],
                    "expression hash mismatch")
            require(expression["origin"] in ("imported", "generated", "revised", "native")
                    and _text(expression["producer"]), "invalid expression origin")
            parents, speakers = expression["parents"], expression["speakers"]
            require(_strings(parents) and len(set(parents)) == len(parents), "invalid parents")
            require(expression["origin"] not in ("generated", "revised") or parents, "parent required")
            require(_strings(speakers), "invalid speakers")
            if unit["kind"] == "dialogue":
                require(len(speakers) == len(expression["text"].splitlines()), "dialogue turns mismatch")
            else:
                require(not speakers, "text expression cannot carry speakers")
            by_id[eid] = (lang, expression)

    # Topological traversal detects cycles without recursion on long revision chains.
    children = {eid: [] for eid in by_id}
    degree = {}
    for eid, (_, expression) in by_id.items():
        parents = expression["parents"]
        require(all(p in by_id for p in parents), "unknown expression parent")
        degree[eid] = len(parents)
        for parent in parents:
            children[parent].append(eid)
    queue = deque(eid for eid, n in degree.items() if n == 0)
    visited = 0
    while queue:
        eid = queue.popleft()
        visited += 1
        for child in children[eid]:
            degree[child] -= 1
            if degree[child] == 0:
                queue.append(child)
    require(visited == len(by_id), "cyclic expression ancestry")
    require(type(unit["alignments"]) is list and unit["alignments"], "alignments required")
    seen = set()
    for edge in unit["alignments"]:
        require(type(edge) is dict and set(edge) == _EDGE, "alignment fields mismatch")
        src, tgt = edge["src"], edge["tgt"]
        require(isinstance(src, str) and isinstance(tgt, str) and src in by_id and tgt in by_id
                and by_id[src][0] != by_id[tgt][0], "invalid alignment endpoints")
        require((src, tgt) not in seen, "duplicate alignment")
        require(edge["status"] in ("pending", "checked", "disputed", "rejected")
                and _text(edge["evidence"]), "invalid alignment evidence")
        require(unit["state"] != "candidate" or edge["status"] != "disputed", "disputed candidate")
        if unit["kind"] == "dialogue" and edge["status"] == "checked":
            require(by_id[src][1]["speakers"] == by_id[tgt][1]["speakers"], "dialogue roles mismatch")
        seen.add((src, tgt))
    return by_id


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def mapping_digest(mapping):
    """Canonical digest of mapping entries, independent of list order."""
    require(type(mapping) in (list, tuple), "mapping list required")
    items = [loads(m) if isinstance(m, (str, bytes)) else m for m in mapping]
    require(all(type(m) is dict and isinstance(m.get("row_id"), str) for m in items),
            "mapping entries require row_id")
    try:
        return digest(sorted(items, key=lambda m: m["row_id"]))
    except TypeError as exc:
        raise ContractError("mapping entries must be JSON objects") from exc


def _validate_mapping(rows, mapping, *, family_namespace, source_language=None, target_language=None):
    """Verify an exact 1:1 bijection between rows and corpus mapping entries."""
    require(_matches(_ID, family_namespace), "stable family namespace required")
    require(type(mapping) is list and bool(rows) and len(mapping) == len(rows),
            "complete mapping required for every row")
    require(all(isinstance(r.get("id"), str) for r in rows)
            and len({r["id"] for r in rows}) == len(rows), "duplicate or invalid row id")
    by_id = {}
    for entry in mapping:
        require(type(entry) is dict and set(entry) == _MAPPING, "mapping fields mismatch")
        require(_matches(_HASH, entry["row_id"]) and _matches(_ID, entry["semantic_id"])
                and _matches(_ID, entry["family_id"]), "invalid mapping identity")
        require(entry["kind"] in ("text", "dialogue") and _text(entry["alignment_evidence"]),
                "invalid mapping kind or evidence")
        require(_matches(_HASH, entry["src_sha256"]) and _matches(_HASH, entry["tgt_sha256"]),
                "invalid mapping expression hash")
        require(_strings(entry["source_speakers"]) and _strings(entry["target_speakers"]),
                "invalid mapping speakers")
        require(entry["row_id"] not in by_id, "duplicate mapping row_id")
        by_id[entry["row_id"]] = entry
    expected_direction = (source_language + "-" + target_language
                          if source_language is not None and target_language is not None else None)
    for row in rows:
        entry = by_id.get(row["id"])
        require(entry is not None, "missing mapping for row")
        require(row["group"] == digest([family_namespace, entry["family_id"]]),
                "scenario family group mismatch")
        require(_hash(row["source"]) == entry["src_sha256"]
                and _hash(row["target"]) == entry["tgt_sha256"], "mapping text hash mismatch")
        if expected_direction is not None:
            require(row["direction"] == expected_direction, "row direction mismatch")
    return by_id


def check_cross_snapshot_history(snapshots):
    """Reject family, normalized text or original-family split changes across snapshots.

    Single-snapshot validation cannot see historical partition relabeling. This
    compares visible labels only and never grants training authorization.
    """
    require(type(snapshots) in (list, tuple) and bool(snapshots)
            and all(isinstance(s, CorpusSnapshot) for s in snapshots), "snapshots required")
    family_splits, text_splits, original_family_splits = {}, {}, {}
    for snapshot in snapshots:
        for unit in snapshot.units:
            split, family = unit["split"], unit["family_id"]
            require(family_splits.setdefault(family, split) == split,
                    "family crosses snapshot partitions")
            for lang, variants in unit["expressions"].items():
                for expression in variants:
                    key = (lang, _normalized(expression["text"]))
                    require(text_splits.setdefault(key, split) == split,
                            "normalized text crosses snapshot partitions")
            for source in unit["sources"]:
                ofam, osplit = source["original_family"], source["original_split"]
                if ofam not in _UNKNOWN_SPLITS and osplit not in _UNKNOWN_SPLITS:
                    okey = (source["dataset"], ofam)
                    require(original_family_splits.setdefault(okey, osplit) == osplit,
                            "original_family crosses historical original_split partitions")
    return {"schema": "mt-corpus-cross-snapshot-history-v1", "status": "CONSISTENT",
            "snapshots": len(snapshots),
            "snapshot_sha256": sorted({s.file_sha256 for s in snapshots}),
            "families": len(family_splits), "data_admission": "UNKNOWN",
            "training_authorized": False}


@dataclass(frozen=True, slots=True)
class CorpusSnapshot:
    file_sha256: str
    records_json: tuple[str, ...]

    @property
    def units(self):
        return [loads(record) for record in self.records_json]


def read_snapshot(raw: bytes) -> CorpusSnapshot:
    """Validate one supplied UTF-8 JSONL snapshot and its visible partitions."""
    require(type(raw) is bytes and raw and raw.endswith(b"\n") and not raw.startswith(b"\xef\xbb\xbf")
            and b"\r" not in raw, "UTF-8 LF JSONL required")
    records, ids, families, texts = [], set(), {}, {}
    for line in raw.split(b"\n")[:-1]:
        require(bool(line.strip()), "blank JSONL line")
        unit = loads(line.decode("utf-8"))
        _validate_unit(unit)
        sid, split = unit["semantic_id"], unit["split"]
        require(sid not in ids, "duplicate semantic ID")
        ids.add(sid)
        family = unit["family_id"]
        require(families.setdefault(family, split) == split, "family crosses partitions")
        for lang, variants in unit["expressions"].items():
            for expression in variants:
                key = (lang, _normalized(expression["text"]))
                require(texts.setdefault(key, split) == split, "normalized text crosses partitions")
        records.append(canonical(unit).decode())
    return CorpusSnapshot(sha256(raw).hexdigest(), tuple(records))


@dataclass(frozen=True, slots=True)
class CandidateProjection:
    snapshot_sha256: str
    family_namespace: str
    source_language: str
    target_language: str
    rows_json: tuple[str, ...]
    mapping_json: tuple[str, ...]

    @property
    def rows(self):
        return [loads(row) for row in self.rows_json]

    @property
    def manifest(self):
        body = {"schema": "mt-corpus-candidate-projection-v1", "snapshot_sha256": self.snapshot_sha256,
                "family_namespace": self.family_namespace, "source_language": self.source_language,
                "target_language": self.target_language, "mapping": [loads(x) for x in self.mapping_json],
                "rows_digest": digest(self.rows), "training_authorized": False}
        return {**body, "projection_id": digest(body)}


def project_candidates(snapshot, *, family_namespace, source_language, target_language):
    """Project explicitly checked directed edges from train candidates only."""
    require(isinstance(snapshot, CorpusSnapshot), "validated snapshot required")
    require(_matches(_ID, family_namespace), "stable family namespace required")
    require(_matches(_LANG, source_language) and _matches(_LANG, target_language)
            and source_language != target_language, "distinct language codes required")
    rows, mapping = [], []
    for unit in snapshot.units:
        if unit["split"] != "train" or unit["state"] != "candidate" or unit["flags"]:
            continue
        require(all(s["original_split"] not in _HELD_OUT_ORIGINAL_SPLITS for s in unit["sources"]),
                "historical source original_split partition conflict")
        by_id = _validate_unit(unit)
        for edge in unit["alignments"]:
            src, tgt = edge["src"], edge["tgt"]
            if edge["status"] != "checked" or (by_id[src][0], by_id[tgt][0]) != (source_language, target_language):
                continue
            a, b = by_id[src][1], by_id[tgt][1]
            family = digest([family_namespace, unit["family_id"]])
            row_id = digest([family_namespace, unit["semantic_id"], src, tgt, a["sha256"], b["sha256"]])
            rows.append({"id": row_id, "group": family, "role": "FIT",
                         "origin": "mt-corpus-v1:" + snapshot.file_sha256,
                         "direction": source_language + "-" + target_language,
                         "source": a["text"], "target": b["text"]})
            mapping.append({"row_id": row_id, "semantic_id": unit["semantic_id"],
                            "family_id": unit["family_id"], "src": src, "tgt": tgt,
                            "kind": unit["kind"], "source_speakers": a["speakers"],
                            "target_speakers": b["speakers"],
                            "src_sha256": a["sha256"], "tgt_sha256": b["sha256"],
                            "alignment_evidence": edge["evidence"]})
    return CandidateProjection(snapshot.file_sha256, family_namespace, source_language,
                               target_language, tuple(canonical(r).decode() for r in rows),
                               tuple(canonical(r).decode() for r in mapping))


def legacy_typed_candidate(projection, *, project, namespace):
    """Build an unpublished DF12 candidate for directions supported by v0.1.

    Persist projection.manifest with the registry provenance. The caller owns
    source verification, historical partition checks and any training admission.
    """
    from .processing import TextAsset

    require(isinstance(projection, CandidateProjection) and projection.rows, "nonempty projection required")
    direction = projection.source_language + "-" + projection.target_language
    require(direction in DIRECTIONS, "direction unsupported by legacy typed consumers")
    require(all(loads(item)["kind"] == "text" for item in projection.mapping_json),
            "dialogue requires a role-aware consumer")
    _validate_mapping(projection.rows, [loads(x) for x in projection.mapping_json],
                      family_namespace=projection.family_namespace,
                      source_language=projection.source_language,
                      target_language=projection.target_language)
    rows = []
    for row in projection.rows:
        family = digest({"project": project, "namespace": namespace, "mt_family": row["group"]})
        rows.append({**row, "ancestor_families": [family]})
    return TextAsset(project, namespace, "translation", "FIT", projection.snapshot_sha256, (),
                     digest({"method": "mt_corpus_v1_projection",
                             "projection_id": projection.manifest["projection_id"]}),
                     tuple(canonical(row).decode() for row in rows))


def corpus_provenance(projection):
    """Explicit provenance binding snapshot, projection, mapping and family namespace."""
    require(isinstance(projection, CandidateProjection), "candidate projection required")
    _validate_mapping(projection.rows, [loads(x) for x in projection.mapping_json],
                      family_namespace=projection.family_namespace,
                      source_language=projection.source_language,
                      target_language=projection.target_language)
    manifest = projection.manifest
    return {"kind": "IMPORT", "operation": "mt_corpus_v1_projection",
            "receipt_digests": [manifest["projection_id"]],
            "projection_id": manifest["projection_id"],
            "snapshot_sha256": projection.snapshot_sha256,
            "mapping_digest": mapping_digest(projection.mapping_json),
            "family_namespace": projection.family_namespace}


def publish_corpus_candidate(registry, projection, *, project, namespace, name, tags=()):
    """Publish a legacy-compatible corpus candidate with mapping provenance.

    Publication stores a candidate only; training_authorized remains False and
    training entry separately verifies external admission credentials.
    """
    asset = legacy_typed_candidate(projection, project=project, namespace=namespace)
    return registry.publish_typed(project, asset, name=name, tags=tags,
                                  provenance=corpus_provenance(projection))


def _overlap_items(value):
    from .processing import TextAsset

    items = [value] if isinstance(value, (CandidateProjection, TextAsset)) else value
    require(type(items) in (list, tuple) and items
            and all(isinstance(x, (CandidateProjection, TextAsset)) for x in items),
            "projections or typed assets required")
    return list(items)


def overlap_report(baseline, candidate):
    """Aggregate overlap and net-new report by source sentence, pair and scenario family.

    Accepts one or more CandidateProjection or TextAsset items per side (so a new
    snapshot projection can be compared with a previously registered snapshot).
    Counts are unique-set counts; raw sentences are never emitted, only digests.
    """
    b_items, c_items = _overlap_items(baseline), _overlap_items(candidate)

    def collect(items, direction=None):
        source_keys, pair_keys, family_keys = set(), set(), set()
        rows, directions = 0, set()
        projections, assets = [], []
        for item in items:
            if isinstance(item, CandidateProjection):
                projections.append(item.manifest["projection_id"])
            else:
                assets.append(item.identity)
            for row in item.rows:
                if direction is not None and row["direction"] != direction:
                    continue
                rows += 1
                directions.add(row["direction"])
                source_keys.add(_normalized(row["source"]))
                pair_keys.add((row["direction"], _normalized(row["source"]), _normalized(row["target"])))
                family_keys.add(row["group"])
        return (source_keys, pair_keys, family_keys), {
            "rows": rows, "projections": sorted(set(projections)),
            "assets": sorted(set(assets)), "directions": directions,
        }

    names = ("source_sentence", "bilingual_pair", "scenario_family")

    def summarize(b_sets, c_sets):
        result = {}
        for name, b, c in zip(names, b_sets, c_sets):
            overlap, net_new, removed = b & c, c - b, b - c
            result[name] = {"baseline": len(b), "candidate": len(c), "overlap": len(overlap),
                            "net_new": len(net_new), "removed": len(removed),
                            "overlap_digest": digest(sorted(overlap)),
                            "net_new_digest": digest(sorted(net_new))}
        return result

    b_sets, b_meta = collect(b_items)
    c_sets, c_meta = collect(c_items)
    directions = sorted(b_meta["directions"] | c_meta["directions"])
    by_direction = {d: summarize(collect(b_items, d)[0], collect(c_items, d)[0]) for d in directions}
    body = {"schema": "mt-corpus-overlap-report-v1",
            "baseline": {k: b_meta[k] for k in ("rows", "projections", "assets")},
            "candidate": {k: c_meta[k] for k in ("rows", "projections", "assets")},
            "dimensions": summarize(b_sets, c_sets), "by_direction": by_direction,
            "data_admission": "UNKNOWN", "training_authorized": False}
    return {**body, "report_digest": digest(body)}


# ---------------------------------------------------------------------------
# T07A scoped six-direction (zh/en/X) candidate contract support.
#
# Everything below requires an explicit DirectionSetContract and never widens
# legacy.DIRECTIONS, project_candidates, legacy_typed_candidate or legacy
# training admission. Per-direction projections and typed assets are pure
# functions of (snapshot, family_namespace, src, tgt, project, namespace), so
# replacing X leaves shared zh-en / en-zh edges byte-identical.
# ---------------------------------------------------------------------------

DIRECTION_SET_COVERAGE_SCHEMA = "mt-corpus-direction-coverage-v1"
DIRECTION_SET_VIEW_SCHEMA = "mt-corpus-directional-candidate-view-v1"


def _require_direction_contract(contract):
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract required (DirectionSetContract)")
    return contract


def _unit_direction_status(units_index, src, tgt):
    """Aggregate directed (src->tgt) alignment statuses by partition eligibility."""
    all_status, elig_status = Counter(), Counter()
    elig_families, outside_families = set(), set()
    for unit, by_id, eligible in units_index:
        matched = False
        for edge in unit["alignments"]:
            e_src, e_tgt = edge["src"], edge["tgt"]
            if (by_id[e_src][0], by_id[e_tgt][0]) != (src, tgt):
                continue
            matched = True
            all_status[edge["status"]] += 1
            if eligible:
                elig_status[edge["status"]] += 1
        if matched:
            if eligible:
                elig_families.add(unit["family_id"])
            else:
                outside_families.add(unit["family_id"])
    return all_status, elig_status, elig_families, outside_families


def _direction_gap(direction, src, tgt, rows_count, mapping, all_status, elig_status,
                   outside_families):
    non_text = [m for m in mapping if m.get("kind") != "text"]
    speakers = [m for m in mapping if m.get("source_speakers") or m.get("target_speakers")]
    if non_text or speakers:
        reason = ("UNSUPPORTED_DIALOGUE_KIND"
                  if speakers or any(m.get("kind") == "dialogue" for m in non_text)
                  else "UNSUPPORTED_MAPPING_KIND")
        detail = ("direction %s has dialogue or non-text/speaker checked alignments; text-only "
                  "directional candidates require kind='text' (dialogue needs a role-aware consumer)" % direction)
        status_counts = {s: all_status.get(s, 0) for s in sorted(all_status)} or {"checked": rows_count}
    elif rows_count > 0:
        return None
    elif sum(elig_status.values()) > 0:
        reason = "UNCHECKED_ALIGNMENT"
        status_counts = {s: elig_status[s] for s in sorted(elig_status)}
        detail = ("direction %s (%s->%s) has only unchecked alignment statuses %s in eligible FIT "
                  "candidate units; checked direct alignment required (reverse/pivot do not substitute)"
                  % (direction, src, tgt, status_counts))
    elif sum(all_status.values()) > 0:
        reason = "OUTSIDE_FIT_CANDIDATE_PARTITION"
        status_counts = {s: all_status[s] for s in sorted(all_status)}
        detail = ("direction %s has alignments (%s) only outside eligible train candidate partitions "
                  "(held-out split, non-candidate state or flagged units)" % (direction, status_counts))
    else:
        reason = "MISSING_ALIGNMENT"
        status_counts = {}
        detail = ("no directed alignment %s->%s present in snapshot; reverse edge or pivot through "
                  "another language is not substituted" % (src, tgt))
    return {"direction": direction, "reason": reason, "detail": detail,
            "status_counts": status_counts,
            "outside_partition_family_count": len(outside_families)}


def _verify_mapping_against_snapshot(projection, mapping_list, snapshot):
    require(isinstance(snapshot, CorpusSnapshot)
            and snapshot.file_sha256 == projection.snapshot_sha256,
            "bound snapshot does not match projection snapshot_sha256")
    src_lang, tgt_lang = projection.source_language, projection.target_language
    units_by_sem = {}
    for unit in snapshot.units:
        units_by_sem[unit["semantic_id"]] = (unit, _validate_unit(unit))
    for entry in mapping_list:
        pair = units_by_sem.get(entry["semantic_id"])
        require(pair is not None, "mapping semantic_id not found in bound snapshot")
        unit, by_id = pair
        require(unit["family_id"] == entry["family_id"],
                "mapping family_id does not match snapshot semantic unit")
        require(unit["split"] == "train" and unit["state"] == "candidate" and not unit["flags"],
                "mapping source unit is outside eligible FIT candidate partition")
        require(entry["src"] in by_id and entry["tgt"] in by_id,
                "mapping expression endpoint missing in bound snapshot unit")
        sl, se = by_id[entry["src"]]
        tl, te = by_id[entry["tgt"]]
        require((sl, tl) == (src_lang, tgt_lang),
                "mapping direction languages do not match snapshot expressions")
        require(se["sha256"] == entry["src_sha256"] and te["sha256"] == entry["tgt_sha256"],
                "mapping text hash mismatch against snapshot expressions")
        edge = next((e for e in unit["alignments"]
                     if e["src"] == entry["src"] and e["tgt"] == entry["tgt"]), None)
        require(edge is not None, "mapping references missing alignment edge in snapshot")
        require(edge["status"] == "checked",
                "mapping references unchecked alignment edge (status=%s); checked required" % edge["status"])
        require(edge["evidence"] == entry["alignment_evidence"],
                "mapping alignment_evidence does not match snapshot checked alignment evidence")
        require(unit["kind"] == entry["kind"]
                and se["speakers"] == entry["source_speakers"]
                and te["speakers"] == entry["target_speakers"],
                "mapping kind/speaker metadata mismatch with snapshot unit")


def directional_typed_candidate(projection, *, contract, project, namespace, snapshot=None):
    """Scoped directional text FIT candidate requiring explicit contract.

    Reuses project_candidates rows/mapping and semantic_id/family_id lineage. Unlike
    legacy_typed_candidate, non-legacy directions declared by `contract` are
    supported; legacy DIRECTIONS is untouched. Optional `snapshot` (when supplied)
    cryptographically verifies every mapping row against a checked alignment in
    that exact snapshot, rejecting forged or unchecked mappings precisely.
    """
    from .processing.directional import DirectionalTextAsset

    _require_direction_contract(contract)
    require(isinstance(projection, CandidateProjection), "candidate projection required")
    direction = projection.source_language + "-" + projection.target_language
    contract.require_direction(direction)
    require(bool(projection.rows),
            "nonempty checked projection required for direction %s (direction missing, unchecked, "
            "or outside eligible candidate partitions)" % direction)
    mapping_list = [loads(x) for x in projection.mapping_json]
    _validate_mapping(projection.rows, mapping_list,
                      family_namespace=projection.family_namespace,
                      source_language=projection.source_language,
                      target_language=projection.target_language)
    for entry in mapping_list:
        require(_matches(_ID, entry["src"]) and _matches(_ID, entry["tgt"]),
                "mapping endpoint expression ID invalid")
        require(entry["kind"] == "text",
                "direction %s: dialogue or unsupported mapping kind %r (text only; dialogue "
                "requires a role-aware consumer)" % (direction, entry["kind"]))
        require(not entry["source_speakers"] and not entry["target_speakers"],
                "direction %s: speaker roles/dialogue mapping require a role-aware consumer" % direction)
    if snapshot is not None:
        _verify_mapping_against_snapshot(projection, mapping_list, snapshot)
        expected_proj = project_candidates(snapshot, family_namespace=projection.family_namespace,
                                           source_language=projection.source_language,
                                           target_language=projection.target_language)
        require({r["id"]: canonical(r).decode() for r in projection.rows}
                == {r["id"]: canonical(r).decode() for r in expected_proj.rows}
                and mapping_digest(projection.mapping_json) == mapping_digest(expected_proj.mapping_json),
                "projection rows/mapping do not match complete checked canonical snapshot projection")

    rows = []
    for row in projection.rows:
        family = digest({"project": project, "namespace": namespace, "mt_family": row["group"]})
        rows.append({**row, "ancestor_families": [family]})
    return DirectionalTextAsset(
        project, namespace, "translation", "FIT", projection.snapshot_sha256, (),
        digest({"method": "mt_corpus_v1_directional_projection",
                "projection_id": projection.manifest["projection_id"]}),
        tuple(canonical(r).decode() for r in rows))


def directional_corpus_provenance(projection, *, contract):
    """Provenance binding projection/mapping to explicit contract (not publishable legacy)."""
    _require_direction_contract(contract)
    require(isinstance(projection, CandidateProjection), "candidate projection required")
    direction = projection.source_language + "-" + projection.target_language
    contract.require_direction(direction)
    mapping_list = [loads(x) for x in projection.mapping_json]
    _validate_mapping(projection.rows, mapping_list,
                      family_namespace=projection.family_namespace,
                      source_language=projection.source_language,
                      target_language=projection.target_language)
    manifest = projection.manifest
    body = {"kind": "IMPORT", "operation": "mt_corpus_v1_directional_projection",
            "receipt_digests": [manifest["projection_id"]],
            "projection_id": manifest["projection_id"],
            "snapshot_sha256": projection.snapshot_sha256,
            "mapping_digest": mapping_digest(mapping_list),
            "family_namespace": projection.family_namespace,
            "contract_digest": contract.contract_digest, "direction": direction,
            "data_admission": "UNKNOWN", "training_authorized": False}
    return {**body, "provenance_digest": digest(body)}


def verify_directional_candidate(asset, *, contract, mapping, snapshot=None,
                                 expected_mapping_digest=None, family_namespace=None):
    """Re-verify a scoped directional FIT candidate against mapping/ancestry/snapshot.

    Pure candidate verification; returns training_authorized=False and admitted=False
    always. It never substitutes for external training admission credentials.
    """
    from .processing.directional import DirectionalTextAsset

    _require_direction_contract(contract)
    require(isinstance(asset, DirectionalTextAsset) and asset.role == "FIT",
            "directional FIT candidate asset required")
    directions = {r["direction"] for r in asset.rows}
    require(len(directions) == 1, "per-direction candidate must hold exactly one direction")
    direction = next(iter(directions))
    src, tgt = contract.require_direction(direction)
    mapping_list = [loads(m) if isinstance(m, (str, bytes)) else m for m in mapping]
    require(type(mapping_list) in (list, tuple) and bool(mapping_list),
            "mapping list required for candidate verification")
    if expected_mapping_digest is not None:
        require(_matches(_HASH, expected_mapping_digest)
                and mapping_digest(mapping_list) == expected_mapping_digest,
                "expected mapping_digest mismatch")

    rows = asset.rows
    require(all(isinstance(e, dict) and isinstance(e.get("row_id"), str) for e in mapping_list),
            "mapping entries require row_id")
    by_id = {}
    for entry in mapping_list:
        require(set(entry) == _MAPPING, "mapping fields mismatch")
        require(_matches(_HASH, entry["row_id"]) and _matches(_ID, entry["semantic_id"])
                and _matches(_ID, entry["family_id"]), "invalid mapping identity")
        require(entry["row_id"] not in by_id, "duplicate mapping row_id")
        by_id[entry["row_id"]] = entry
    require(len(mapping_list) == len(rows) and {r["id"] for r in rows} == set(by_id),
            "complete 1:1 mapping bijection required for every candidate row")
    for r in rows:
        e = by_id[r["id"]]
        require(e["kind"] == "text" and not e["source_speakers"] and not e["target_speakers"],
                "dialogue or speaker mapping requires a role-aware consumer")
        require(r["direction"] == direction and _matches(_HASH, e["src_sha256"])
                and _matches(_HASH, e["tgt_sha256"])
                and _hash(r["source"]) == e["src_sha256"] and _hash(r["target"]) == e["tgt_sha256"],
                "candidate row text hash/direction mismatch with mapping")
        require(isinstance(e["alignment_evidence"], str) and bool(e["alignment_evidence"].strip()),
                "mapping alignment_evidence required")
        if family_namespace is not None:
            require(r["group"] == digest([family_namespace, e["family_id"]]),
                    "scenario family group mismatch with family_namespace")
        require(r["ancestor_families"] == [digest({"project": asset.project,
                                                 "namespace": asset.namespace,
                                                 "mt_family": r["group"]})],
                "candidate ancestor family binding mismatch")
    if snapshot is not None:
        require(isinstance(snapshot, CorpusSnapshot) and snapshot.file_sha256 == asset.source_digest,
                "candidate asset source_digest does not match bound snapshot")
        plain_rows = [{k: r[k] for k in r if k != "ancestor_families"} for r in rows]
        require(all(r["origin"] == "mt-corpus-v1:" + snapshot.file_sha256 for r in plain_rows),
                "candidate row origin does not match bound snapshot")
        proj = CandidateProjection(snapshot.file_sha256, family_namespace or "unscoped",
                                   src, tgt,
                                   tuple(canonical(r).decode() for r in plain_rows),
                                   tuple(canonical(e).decode() for e in mapping_list))
        _verify_mapping_against_snapshot(proj, mapping_list, snapshot)
        if family_namespace is not None:
            expected_proj = project_candidates(snapshot, family_namespace=family_namespace,
                                               source_language=src, target_language=tgt)
            require({r["id"]: canonical(r).decode() for r in plain_rows}
                    == {r["id"]: canonical(r).decode() for r in expected_proj.rows}
                    and mapping_digest(mapping_list) == mapping_digest(expected_proj.mapping_json)
                    and asset.operation_digest == digest({
                        "method": "mt_corpus_v1_directional_projection",
                        "projection_id": expected_proj.manifest["projection_id"]}),
                    "candidate does not match complete checked canonical snapshot projection")
    body = {"schema": "xmodel-ext-directional-candidate-verification-v1",
            "scope": "DIRECTIONAL_CANDIDATE_VERIFICATION", "project": asset.project,
            "namespace": asset.namespace, "role": "FIT", "direction": direction,
            "asset_id": asset.identity, "logical_digest": asset.logical_digest,
            "rows": len(rows), "mapping_digest": mapping_digest(mapping_list),
            "semantic_count": len({e["semantic_id"] for e in mapping_list}),
            "family_count": len({e["family_id"] for e in mapping_list}),
            "snapshot_sha256": snapshot.file_sha256 if snapshot is not None else None,
            "checked_against_snapshot": snapshot is not None,
            "verified": True, "admitted": False, "data_admission": "UNKNOWN",
            "training_authorized": False}
    return {**body, "receipt_digest": digest(body)}


@dataclass(frozen=True, slots=True)
class DirectionCandidateSet:
    """Immutable per-direction candidate views, coverage stats and missing-edge gaps.

    Stores one CandidateProjection per direction declared in contract.directions
    (including empty projections for missing edges, never fabricated rows) and
    deterministic diagnostics. `coverage` and `manifest` hold counts/digests only;
    per-direction `.view(d)` returns rows, mapping and semantic_id/family_id bindings.
    """

    contract: DirectionSetContract
    snapshot_sha256: str
    family_namespace: str
    role: str
    projections: tuple[CandidateProjection, ...]
    diagnostics_json: tuple[str, ...]
    history_summary_json: str

    def __post_init__(self):
        _require_direction_contract(self.contract)
        require(self.role == "FIT", "corpus candidate set role must be FIT")
        require(_matches(_HASH, self.snapshot_sha256), "invalid snapshot sha256")
        require(_matches(_ID, self.family_namespace), "invalid family namespace")
        require(type(self.projections) is tuple
                and len(self.projections) == len(self.contract.directions)
                and all(isinstance(p, CandidateProjection) for p in self.projections),
                "one CandidateProjection per contract direction required")
        seen = {}
        for p in self.projections:
            d = p.source_language + "-" + p.target_language
            require(d not in seen and d in self.contract.directions
                    and p.snapshot_sha256 == self.snapshot_sha256
                    and p.family_namespace == self.family_namespace,
                    "projection direction/snapshot mismatch with candidate set contract")
            seen[d] = True
        require(len(seen) == len(self.contract.directions), "incomplete projection map")
        require(type(self.diagnostics_json) is tuple
                and len(self.diagnostics_json) == len(self.projections),
                "diagnostics per direction required")
        diag_keys = set()
        for raw in self.diagnostics_json:
            d = loads(raw)
            require(canonical(d).decode() == raw and isinstance(d.get("direction"), str),
                    "noncanonical direction diagnostics")
            diag_keys.add(d["direction"])
        require(diag_keys == set(self.contract.directions), "diagnostics directions mismatch")
        h = loads(self.history_summary_json)
        require(canonical(h).decode() == self.history_summary_json, "noncanonical history summary")

    def _proj_map(self):
        return {p.source_language + "-" + p.target_language: p for p in self.projections}

    def _diag_map(self):
        return {loads(raw)["direction"]: loads(raw) for raw in self.diagnostics_json}

    def projection_for(self, direction):
        contract = self.contract
        contract.require_direction(direction)
        return self._proj_map()[direction]

    @property
    def projections_by_direction(self):
        return self._proj_map()

    def view(self, direction):
        src, tgt = self.contract.require_direction(direction)
        proj = self._proj_map()[direction]
        diag = self._diag_map()[direction]
        rows = proj.rows
        mapping = [loads(x) for x in proj.mapping_json]
        by_row = {m["row_id"]: m for m in mapping}
        row_bindings = [{"id": r["id"], "semantic_id": by_row[r["id"]]["semantic_id"],
                         "family_id": by_row[r["id"]]["family_id"],
                         "group": r["group"], "direction": direction,
                         "src": by_row[r["id"]]["src"], "tgt": by_row[r["id"]]["tgt"]}
                        for r in rows]
        text_supported = diag["text_candidate_supported"]
        sem_ids = {m["semantic_id"] for m in mapping}
        fam_ids = {m["family_id"] for m in mapping}
        return {"schema": DIRECTION_SET_VIEW_SCHEMA,
                "contract_digest": self.contract.contract_digest,
                "contract_version": self.contract.version,
                "direction": direction, "source_language": src, "target_language": tgt,
                "role": self.role, "snapshot_sha256": self.snapshot_sha256,
                "family_namespace": self.family_namespace,
                "projection_id": proj.manifest["projection_id"],
                "rows": rows, "mapping": mapping, "row_bindings": row_bindings,
                "mapping_digest": mapping_digest(mapping),
                "rows_count": len(rows), "semantic_count": len(sem_ids),
                "family_count": len(fam_ids) if rows else 0,
                "family_count_basis": "mapping_family_id",
                "mapping_family_id_count": len(fam_ids) if rows else 0,
                "scenario_group_count": len({r["group"] for r in rows}),
                "available": text_supported and bool(rows),
                "projection_available": bool(rows),
                "text_candidate_supported": text_supported,
                "status": "AVAILABLE" if (text_supported and rows) else "MISSING",
                "gap": diag["gap"],
                "eligible_alignment_status_counts": diag["elig_status"],
                "all_alignment_status_counts": diag["all_status"],
                "data_admission": "UNKNOWN", "training_authorized": False}

    @property
    def views(self):
        return {d: self.view(d) for d in self.contract.directions}

    @property
    def coverage(self):
        by_d = {}
        sem_all, fam_all, grp_all = set(), set(), set()
        total_rows = 0
        proj_map = self._proj_map()
        for d in self.contract.directions:
            v = self.view(d)
            by_d[d] = {"direction": d, "status": v["status"], "available": v["available"],
                       "projection_available": v["projection_available"],
                       "text_candidate_supported": v["text_candidate_supported"],
                       "rows": v["rows_count"], "semantic_count": v["semantic_count"],
                       "family_count": v["family_count"],
                       "family_count_basis": "mapping_family_id",
                       "mapping_family_id_count": v["mapping_family_id_count"],
                       "scenario_group_count": v["scenario_group_count"],
                       "projection_id": v["projection_id"],
                       "mapping_digest": v["mapping_digest"], "rows_digest": digest(v["rows"]),
                       "eligible_alignment_status_counts": v["eligible_alignment_status_counts"],
                       "all_alignment_status_counts": v["all_alignment_status_counts"],
                       "gap": v["gap"]}
            total_rows += v["rows_count"]
            for m in proj_map[d].mapping_json:
                entry = loads(m)
                sem_all.add(entry["semantic_id"])
                fam_all.add(entry["family_id"])
            grp_all.update(r["group"] for r in v["rows"])
        present = [d for d in self.contract.directions if by_d[d]["available"]]
        missing = [d for d in self.contract.directions if d not in set(present)]
        body = {"schema": DIRECTION_SET_COVERAGE_SCHEMA,
                "contract_digest": self.contract.contract_digest,
                "contract_version": self.contract.version,
                "languages": list(self.contract.languages), "x_language": self.contract.x_language,
                "snapshot_sha256": self.snapshot_sha256,
                "family_namespace": self.family_namespace, "role": self.role,
                "expected_directions": list(self.contract.directions),
                "all_six_directions": list(self.contract.all_directions),
                "present_directions": present, "missing_directions": missing,
                "present_count": len(present), "missing_count": len(missing),
                "complete": not missing, "by_direction": by_d,
                "totals": {"rows": total_rows, "distinct_semantic_ids": len(sem_all),
                           "distinct_family_ids": len(fam_all),
                           "distinct_scenario_groups": len(grp_all)},
                "cross_snapshot_history": loads(self.history_summary_json),
                "identity_reuse": "semantic_id/family_id from MT-Corpus mapping; group=H(family_namespace,family_id)",
                "data_admission": "UNKNOWN", "training_authorized": False}
        return {**body, "coverage_digest": digest(body)}

    @property
    def present_directions(self):
        return list(self.coverage["present_directions"])

    @property
    def missing_directions(self):
        return list(self.coverage["missing_directions"])

    def require_complete(self):
        missing = self.missing_directions
        require(not missing,
                "missing required directions %s; refusing to fabricate six-direction FIT" % missing)
        return self

    def typed_candidate(self, direction, *, project, namespace, snapshot=None):
        self.contract.require_direction(direction)
        if direction in self.missing_directions:
            gap = self.view(direction)["gap"]
            raise ContractError("direction %s missing/unavailable text candidate (%s): %s"
                                % (direction, gap["reason"], gap["detail"]))
        return directional_typed_candidate(self.projection_for(direction), contract=self.contract,
                                           project=project, namespace=namespace, snapshot=snapshot)

    def typed_candidates(self, *, project, namespace, snapshot=None):
        return {d: self.typed_candidate(d, project=project, namespace=namespace, snapshot=snapshot)
                for d in self.present_directions}


def project_direction_candidates(snapshot, *, contract, family_namespace, history=None, role="FIT"):
    """Project all directions in explicit contract independently from a snapshot.

    Missing or unchecked-only directions become independent gaps (never failing
    other present directions and never fabricating rows). Cross-partition history
    violations (cross-snapshot family/text/original_family relabeling via `history`
    or held-out original_split leakage on eligible FIT units) raise ContractError.
    """
    _require_direction_contract(contract)
    require(isinstance(snapshot, CorpusSnapshot), "validated snapshot required")
    require(role == "FIT", "corpus train candidate projection binds FIT role only; "
                           "use bind_directional_roles for held-out roles")
    require(_matches(_ID, family_namespace), "stable family namespace required")
    if history is not None:
        require(type(history) in (list, tuple), "history must be a list or tuple of snapshots")
        if history:
            h = check_cross_snapshot_history([*history, snapshot])
        else:
            h = check_cross_snapshot_history([snapshot])
        history_json = canonical(h).decode()
    else:
        history_json = canonical({"schema": "mt-corpus-cross-snapshot-history-v1",
                                  "status": "NOT_REQUESTED",
                                  "training_authorized": False}).decode()

    units_index = []
    for unit in snapshot.units:
        by_id = _validate_unit(unit)
        eligible = unit["split"] == "train" and unit["state"] == "candidate" and not unit["flags"]
        units_index.append((unit, by_id, eligible))

    projections, diagnostics = [], []
    for direction in contract.directions:
        src, tgt = contract.require_direction(direction)
        proj = project_candidates(snapshot, family_namespace=family_namespace,
                                  source_language=src, target_language=tgt)
        mapping = [loads(x) for x in proj.mapping_json]
        all_status, elig_status, _elig_fams, outside_fams = _unit_direction_status(
            units_index, src, tgt)
        text_supported = bool(proj.rows) and all(
            m["kind"] == "text" and not m["source_speakers"] and not m["target_speakers"]
            for m in mapping)
        gap = _direction_gap(direction, src, tgt, len(proj.rows), mapping,
                             all_status, elig_status, outside_fams)
        diag = {"direction": direction, "text_candidate_supported": text_supported,
                "elig_status": {s: elig_status[s] for s in sorted(elig_status)},
                "all_status": {s: all_status[s] for s in sorted(all_status)},
                "gap": gap}
        projections.append(proj)
        diagnostics.append(canonical(diag).decode())
    return DirectionCandidateSet(contract, snapshot.file_sha256, family_namespace, role,
                                 tuple(projections), tuple(diagnostics), history_json)


project_direction_set = project_direction_candidates


def direction_candidate_views(snapshot, *, contract, family_namespace, history=None):
    """Return {direction: view_dict} for every direction in contract.directions."""
    return project_direction_candidates(snapshot, contract=contract,
                                        family_namespace=family_namespace, history=history).views


def directional_coverage(snapshot, *, contract, family_namespace, history=None):
    """Return direction coverage stats (counts/digests only) under explicit contract."""
    return project_direction_candidates(snapshot, contract=contract,
                                        family_namespace=family_namespace, history=history).coverage


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Validate or project a supplied MT-Corpus snapshot")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("snapshot", type=Path)
    project = commands.add_parser("project")
    project.add_argument("snapshot", type=Path)
    project.add_argument("--family-namespace", required=True)
    project.add_argument("--source", required=True)
    project.add_argument("--target", required=True)
    project.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    try:
        snapshot = read_snapshot(args.snapshot.read_bytes())
        if args.command == "validate":
            print(canonical({"snapshot_sha256": snapshot.file_sha256, "units": len(snapshot.records_json),
                             "training_authorized": False}).decode())
        else:
            result = project_candidates(snapshot, family_namespace=args.family_namespace,
                                        source_language=args.source, target_language=args.target)
            args.out.mkdir(exist_ok=False)
            (args.out / "candidates.jsonl").write_bytes(b"".join(canonical(r) + b"\n" for r in result.rows))
            (args.out / "projection.json").write_bytes(canonical(result.manifest) + b"\n")
            print(canonical({"projection_id": result.manifest["projection_id"], "rows": len(result.rows),
                             "training_authorized": False}).decode())
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, "error: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
