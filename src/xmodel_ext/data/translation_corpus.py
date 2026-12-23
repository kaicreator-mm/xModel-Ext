"""MT-Corpus v1 interchange and candidate projection.

This module checks supplied snapshots. It cannot authenticate semantic review,
source rights, historical exposure or training authorization.
"""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

from ..contracts import canonical, digest, loads, require, DIRECTIONS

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
_SPLITS = {"train", "cal", "dev", "diagnostic", "test", "unassigned"}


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
    rows = []
    for row in projection.rows:
        family = digest({"project": project, "namespace": namespace, "mt_family": row["group"]})
        rows.append({**row, "ancestor_families": [family]})
    return TextAsset(project, namespace, "translation", "FIT", projection.snapshot_sha256, (),
                     digest({"method": "mt_corpus_v1_projection",
                             "projection_id": projection.manifest["projection_id"]}),
                     tuple(canonical(row).decode() for row in rows))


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
