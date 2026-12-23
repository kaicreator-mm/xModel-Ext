"""Finite Recipe execution using server-owned, typed native handlers.

The graph never imports a plugin, executes a script, or trusts a caller-supplied
receipt. The application service supplies authenticated inputs and handlers.
"""
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

from ..contracts import RecipeDefinition, RunSpec, CAPABILITIES, loads, digest, require, record_identity
from ..contracts.identity import sha256
from ..contracts.recipe import Port, compatible, parse_port


@dataclass(frozen=True, slots=True)
class Value:
    record: Any
    payload: Any = None

    def check(self, port, namespace):
        typ=type(self.record).__name__
        actual=Port((typ,),getattr(self.record,"role",None),getattr(self.record,"view",None))
        require(compatible(actual,port),"runtime port type/role/view mismatch")
        require(getattr(self.record,"namespace",namespace)==namespace,"runtime namespace mismatch")
        # Ensure it is an immutable typed contract, not merely a dict with a claimed type.
        return record_identity(self.record)


@dataclass(frozen=True, slots=True)
class StageResult:
    outputs: dict[str,Value]
    evidence: dict


@dataclass(frozen=True, slots=True)
class CompletedStage:
    """Restored prior stage binding used to skip verified stages on resume.

    input_digest must equal the freshly recomputed stage input digest and
    receipt_digest is the prior persist() receipt identity bound to upstream.
    """
    input_digest: str
    receipt_digest: str
    result: StageResult

    def __post_init__(self):
        sha256(self.input_digest)
        sha256(self.receipt_digest)
        require(isinstance(self.result,StageResult),"completed stage result required")


def _prior_entries(completed):
    if completed is None:
        return {}
    require(isinstance(completed,Mapping),"completed must be a mapping of stage_id to prior entry")
    return dict(completed)


def run_graph(recipe,plan,inputs,handlers,*,check,persist,
              completed=None,verify_completed=None,restore=None,expected_plan_id=None):
    """Execute the validated DAG, resolve exact ports and bind actual output identities.

    persist is the service-owned durable write/receipt commit callback. Failed stages
    never publish outputs to dependents; prior actual results remain available.

    Optional resume: when completed maps stage_id to prior receipt entries, each
    candidate is verified by the mandatory verify_completed(stage_id, entry)
    server callback and restored by restore(stage_id, entry) (or directly if the
    entry is a CompletedStage) into a CompletedStage. Its input_digest must match
    the freshly computed input digest (plan, stage, input identities, parameters
    and upstream receipt digests) and its outputs must pass port/identity checks.
    Skipped stages never invoke handlers or persist, so receipts are never
    duplicate-written. Any verification or binding failure fails closed (raises).
    """
    require(isinstance(recipe,RecipeDefinition) and isinstance(plan,RunSpec) and
            recipe.identity==plan.recipe_digest,"plan/recipe mismatch")
    if expected_plan_id is not None:
        require(isinstance(expected_plan_id,str) and expected_plan_id==plan.identity,
                "expected plan digest mismatch")
    require(callable(check) and callable(persist),"check and persist callbacks required")
    prior=_prior_entries(completed)
    raw=loads(recipe.canonical_json);params=loads(plan.parameters_json)
    require(recipe.resolve_parameters(params)==params,"plan parameters mismatch")
    identity_map=loads(plan.input_identities_json)
    require(set(inputs)==set(raw["inputs"])==set(identity_map),"runtime input set mismatch")
    for key,port in raw["inputs"].items():
        v=inputs[key]
        require(isinstance(v,Value) and v.check(parse_port(port),plan.namespace)==identity_map[key],
                "runtime input identity mismatch")
    stages={s["id"]:s for s in raw["stages"]}
    require(set(prior)<=set(stages),"unknown completed stage")
    if prior:
        require(callable(verify_completed),"verify_completed server callback required to skip completed stages")
        if restore is not None:
            require(callable(restore),"restore must be callable")
    versions=loads(plan.adapter_versions_json)
    caps={s["capability"] for s in stages.values()}
    require(set(versions)==caps and caps<=set(handlers),"native capability unavailable")
    output_values={};receipt_ids={}
    for sid in recipe.order:
        check()
        stage=stages[sid];cap=CAPABILITIES[stage["capability"]]
        resolved={};actual={}
        upstream=[]
        for name,ref in stage["inputs"].items():
            parts=ref.split(".")
            if parts[0]=="input":v=inputs[parts[1]]
            else:
                v=output_values[parts[1]][parts[2]]
                upstream.append(receipt_ids[parts[1]])
            actual[name]=v.check(dict(cap.inputs)[name],plan.namespace)
            resolved[name]=v
        native={k:params[v[6:]] for k,v in stage.get("parameters",{}).items()}
        input_digest=digest({"plan":plan.identity,"stage":stage,"inputs":actual,
                             "parameters":native,"upstream":upstream})
        if sid in prior:
            entry=prior[sid]
            require(verify_completed(sid,entry) is True,"completed stage verification failed")
            restored=restore(sid,entry) if restore is not None else entry
            require(isinstance(restored,CompletedStage),"restore must return CompletedStage")
            require(restored.input_digest==input_digest,"completed stage input digest mismatch")
            sha256(restored.receipt_digest)
            require(type(restored.result.outputs) is dict and
                    set(restored.result.outputs)==set(dict(cap.outputs)),
                    "completed stage output mismatch")
            for name,port in cap.outputs:
                v=restored.result.outputs[name]
                require(isinstance(v,Value),"typed restored output required")
                v.check(port,plan.namespace)
            receipt_ids[sid]=restored.receipt_digest
            output_values[sid]=restored.result.outputs
            continue
        result=handlers[stage["capability"]](sid,resolved,native)
        require(isinstance(result,StageResult) and type(result.evidence) is dict and
                type(result.outputs) is dict and set(result.outputs)==set(dict(cap.outputs)),
                "native output contract mismatch")
        identities={}
        for name,port in cap.outputs:
            v=result.outputs[name]
            require(isinstance(v,Value),"typed native output required")
            identities[name]=v.check(port,plan.namespace)
        check()
        receipt_ids[sid]=persist(sid,input_digest,versions[stage["capability"]],tuple(upstream),identities,result)
        sha256(receipt_ids[sid])
        output_values[sid]=result.outputs
    return output_values
