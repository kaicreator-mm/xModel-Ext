"""ST03.4 bounded physical-prune/SFT/evaluate composition witness.

This adapter composes existing native operations, not a new Recipe executor.
The service must bind actual model/data identities; no automatic adoption.
"""
from pathlib import Path
from ...contracts import digest,loads,require,ModelRef
from ...data.inventory import DataView
from ..training import _parameter_digest
from ..training.full_sft import FullSFTSpec,train_full_cpu
from ..training.corpus import encode_corpus,corpus_eval,validate_corpus
from .physical import prune_dense_depth,export_pruned_cpu

def recover_depth_cpu(model,tokenizer,keep_layers,supervision,dev,retention,output_root,*,available_bytes,max_steps=2,max_length=32,retention_nll_tolerance=0.):
    from math import isfinite
    from transformers import AutoModelForCausalLM
    require(type(retention_nll_tolerance) in (int,float) and isfinite(retention_nll_tolerance) and retention_nll_tolerance>=0,"invalid retention tolerance")
    require(isinstance(supervision,FullSFTSpec),"explicit FIT SFT required")
    require(dev.manifest.namespace==retention.manifest.namespace,"evaluation namespace mismatch")
    fit=[loads(r) for r in supervision.data.rows_json]
    parts=[fit,validate_corpus(dev,"DEV_SELECTION"),validate_corpus(retention,"RETENTION")]
    ids=set();groups=set()
    for rows in parts:
        i={r["id"] for r in rows};g={r["group"] for r in rows}
        require(not (ids&i or groups&g),"evaluation partition overlap");ids|=i;groups|=g
    d,_=encode_corpus(dev,tokenizer,role="DEV_SELECTION",block_size=max_length,packing=False)
    r,_=encode_corpus(retention,tokenizer,role="RETENTION",block_size=max_length,packing=False)
    def evaluate(m):return {"domain":corpus_eval(m,d),"retention":corpus_eval(m,r)}
    root=Path(output_root);require(not root.exists(),"existing output")
    root.mkdir(parents=True)
    before=(_parameter_digest(model,True),_parameter_digest(model,False))
    baseline=evaluate(model)
    pruned,report=prune_dense_depth(model,keep_layers)
    raw=evaluate(pruned)
    sealed=export_pruned_cpu(pruned,tokenizer,root/"pruned","hello",report)
    # Reuse the existing training spec with explicit pruned artifact identity.
    spec=FullSFTSpec(ModelRef("pruned",sealed["artifact_digest"],supervision.student.tokenizer_digest,"student"),
            supervision.data,supervision.learning_rate,max_steps,max_length,supervision.seed)
    run=train_full_cpu(spec,pruned,tokenizer,root/"recovery",available_bytes=available_bytes)
    recovered=AutoModelForCausalLM.from_pretrained(run["export"],local_files_only=True,trust_remote_code=False,use_safetensors=True).cpu().eval()
    after=evaluate(recovered)
    require(sum(p.numel() for p in recovered.parameters())==report["after_parameters"],"physical size changed during recovery")
    require(before==(_parameter_digest(model,True),_parameter_digest(model,False)),"baseline changed")
    passed=after["retention"]["nll"]<=baseline["retention"]["nll"]+retention_nll_tolerance and after["domain"]["nll"]<=baseline["domain"]["nll"]
    body={"scope":"NATIVE_PRUNE_RECOVERY_COMPOSITION","baseline":baseline,"pruned":raw,"recovered":after,
          "physical":sealed,"training":run,"dev_manifest":dev.manifest.manifest_digest,
          "retention_manifest":retention.manifest.manifest_digest,"retention_nll_tolerance":retention_nll_tolerance,
          "decision":"CANDIDATE_ONLY" if passed else "ROLLBACK_TO_BASELINE","baseline_preserved":True,
          "formal_recipe_integrated":False,"selected_model_qualified":False}
    return {**body,"receipt_digest":digest(body)}
