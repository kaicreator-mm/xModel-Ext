"""Finite Recipe execution using server-owned, typed native handlers.

The graph never imports a plugin, executes a script, or trusts a caller-supplied
receipt. The application service supplies authenticated inputs and handlers.
"""
from dataclasses import dataclass
from typing import Any

from ..contracts import RecipeDefinition, RunSpec, CAPABILITIES, loads, digest, require, record_identity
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


def run_graph(recipe,plan,inputs,handlers,*,check,persist):
    """Execute the validated DAG, resolve exact ports and bind actual output identities.

    persist is the service-owned durable write/receipt commit callback. Failed stages
    never publish outputs to dependents; prior actual results remain available.
    """
    require(isinstance(recipe,RecipeDefinition) and isinstance(plan,RunSpec) and
            recipe.identity==plan.recipe_digest,"plan/recipe mismatch")
    raw=loads(recipe.canonical_json);params=loads(plan.parameters_json)
    require(recipe.resolve_parameters(params)==params,"plan parameters mismatch")
    identity_map=loads(plan.input_identities_json)
    require(set(inputs)==set(raw["inputs"])==set(identity_map),"runtime input set mismatch")
    for key,port in raw["inputs"].items():
        v=inputs[key]
        require(isinstance(v,Value) and v.check(parse_port(port),plan.namespace)==identity_map[key],
                "runtime input identity mismatch")
    stages={s["id"]:s for s in raw["stages"]}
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
        input_digest=digest({"plan":plan.identity,"stage":stage,"inputs":actual,
                             "parameters":native,"upstream":upstream})
        receipt_ids[sid]=persist(sid,input_digest,versions[stage["capability"]],tuple(upstream),identities,result)
        from ..contracts.identity import sha256
        sha256(receipt_ids[sid])
        output_values[sid]=result.outputs
    return output_values
