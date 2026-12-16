"""Role coverage and prospective protocol binding for local corpus reuse.

Structural coverage does not establish rights, semantic quality or independence.
Only explicitly supplied, already-authorized local inventories are considered.
No corpus discovery, acquisition, reassignment or held-out label disclosure.
"""
from collections import Counter
from dataclasses import dataclass
from ..inventory import role_view
from ...contracts import ROLES, DIRECTIONS, digest, require
from ...contracts.identity import sha256
from ...evaluation.directional import protocol_for


@dataclass(frozen=True, slots=True)
class CoveragePolicy:
    """Predeclared minimum group coverage per direction/role, not a quality score."""
    minima: tuple[tuple[str, str, int], ...]
    min_teacher_margin: float
    completion_floor: float
    severe_ceiling: float
    reference_method: str

    def __post_init__(self):
        from math import isfinite
        keys={(r,d) for r,d,n in self.minima}
        require(type(self.minima) is tuple and len(self.minima)==len(keys)==len(ROLES)*len(DIRECTIONS)
                and keys=={(r,d) for r in ROLES for d in DIRECTIONS}, "all role/direction minima required")
        require(all(type(n) is int and n>0 for r,d,n in self.minima),"positive group minima required")
        for v in (self.min_teacher_margin,self.completion_floor,self.severe_ceiling):
            require(type(v) in (float,int) and isfinite(v),"invalid threshold")
        require(0<self.min_teacher_margin<=100 and 0<=self.completion_floor<=1 and 0<=self.severe_ceiling<=1,
                "invalid qualification thresholds")
        require(isinstance(self.reference_method,str) and bool(self.reference_method.strip()),"reference method required")


def assess(inventory, policy):
    """Report actual group denominators and missing strata; never silently resplit."""
    require(isinstance(policy,CoveragePolicy),"predeclared coverage policy required")
    report=inventory["report"]
    if report["structural_status"]!="PASS_STRUCTURAL":
        return {"state":"HOLD_OVERLAP","source_digest":inventory["source_digest"],
                "admission":"UNKNOWN","protocols":{},"coverage":[]}
    views={role:role_view(inventory,role) for role in sorted(ROLES)}
    coverage=[]
    for role,direction,minimum in sorted(policy.minima):
        rows=[r for r in views[role].rows if r["direction"]==direction]
        groups=len({r["group"] for r in rows})
        coverage.append({"role":role,"direction":direction,"rows":len(rows),
                         "groups":groups,"minimum_groups":minimum,"missing_groups":max(0,minimum-groups)})
    # Prospective protocol per evaluation role; no reference rows in result.
    protocols={}
    for role in sorted(set(ROLES)-{"FIT"}):
        view=views[role]
        if not view.rows:continue
        spec={"source_digest":inventory["source_digest"],"manifest_digest":view.manifest.manifest_digest,
              "role":role,"reference_method":policy.reference_method,
              "metrics":{"chrf":{"char_order":6,"word_order":0,"beta":2},
                         "chrfpp":{"char_order":6,"word_order":2,"beta":2}},
              "completion":"EOS_NONEMPTY_ALL_EXPECTED_ROWS","normalization":"NFC_OVERLAP_RAW_EVAL",
              "decoding":"GREEDY","severity":"INDEPENDENT_BILINGUAL_ADJUDICATION",
              "min_teacher_margin":policy.min_teacher_margin,"completion_floor":policy.completion_floor,
              "severe_ceiling":policy.severe_ceiling,
              "coverage_policy":sorted(policy.minima)}
        protocol=protocol_for(role,spec)
        protocols[role]={"protocol_digest":protocol.protocol_digest,"specification":spec}
    return {"state":"HOLD_COVERAGE" if any(x["missing_groups"] for x in coverage) else "STRUCTURAL_COVERAGE_MET",
            "namespace":inventory["namespace"],"source_digest":inventory["source_digest"],
            "admission":"UNKNOWN","coverage":coverage,"protocols":protocols,
            "role_manifest_digests":{r:v.manifest.manifest_digest for r,v in views.items()},
            "independence":"NOT_ESTABLISHED","rights":"NOT_ESTABLISHED","semantic_quality":"NOT_ESTABLISHED"}
