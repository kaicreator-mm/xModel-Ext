"""Bounded offline comparison of explicit local models on exposed DEV examples.

Diagnostic only. No FIT, held-out references, model acquisition, qualification
or training. This function runs on the intended model host with CPU ownership.
"""
from dataclasses import asdict
from pathlib import Path
import hashlib

from ...contracts import digest, record_identity, require, DIRECTIONS, model_subject_digest, ProviderModelRef
from ...data.inventory import import_jsonl, role_view
from ...data.generation import GenerationRequest
from ...evaluation.directional import score, protocol_for
from .local_runtime import preflight, seal_local, loaded_cpu

MAX_ROWS=48
RENDERER="zh-my-explicit-translation-v1"


def render(row):
    require(row["direction"] in DIRECTIONS,"invalid direction")
    source,target=("Chinese","Burmese") if row["direction"]=="zh-my" else ("Burmese","Chinese")
    return f"Translate the following {source} text into {target}. Output only the translation.\n{row['source']}\nTranslation:"


def load_exposed_dev(path,*,expected_file_sha256):
    """Reject other roles before creating a native dataset or reading references into a model."""
    from ...data._legacy_jsonl import read_rows
    p=Path(path).resolve(strict=True)
    require(p.is_file() and p.stat().st_size<=1024*1024,"bounded DEV file required")
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==expected_file_sha256,"DEV file changed")
    rows=read_rows(p,max_rows=MAX_ROWS)
    require(all(r["role"]=="DEV_SELECTION" for r in rows),"only exposed DEV_SELECTION permitted")
    require(all(r.get("exposure")=="EXPOSED_CANDIDATE" and
                r.get("qualification")=="PREPARATION_ONLY" and
                r.get("origin")=="original_synthetic_candidate" for r in rows),
            "explicit exposed synthetic candidate provenance required")
    require(all(len(r["source"])<=512 and len(r["target"])<=512 for r in rows),"bounded text required")
    inv=import_jsonl(p,namespace_id="engineering_fixture")
    require(p.read_bytes()==raw,"DEV file changed during import")
    require(not inv["duplicates"],"duplicate DEV rows")
    dev=role_view(inv,"DEV_SELECTION")
    require(set(r["direction"] for r in dev.rows)==set(DIRECTIONS),"both directions required")
    groups={}
    for r in dev.rows:groups.setdefault(r["group"],[]).append(r)
    require(all(len(v)==2 and v[0]["direction"]!=v[1]["direction"] and
                v[0]["source"]==v[1]["target"] and v[0]["target"]==v[1]["source"] for v in groups.values()),
            "paired directions required")
    return dev


def compare_local_dev(teacher_path,student_path,dev_path,*,teacher_registry_digest,
                      student_registry_digest,expected_file_sha256,max_new_tokens=64,
                      excluded_ids=(),check=lambda:None,teacher_adapter=None):
    """Actually infer both models sequentially on a common, explicitly exposed DEV set.

    check is an internal caller's ownership/cancellation callback, not a user
    authority input. Results are diagnostic and never an eligible pair receipt.
    """
    require(type(max_new_tokens) is int and 1<=max_new_tokens<=128,"bounded decoding required")
    dev=load_exposed_dev(dev_path,expected_file_sha256=expected_file_sha256)
    remote=teacher_adapter is not None
    if remote:
        from ...data.generation.deepseek import DeepSeekAdapter
        require(isinstance(teacher_adapter,DeepSeekAdapter) and isinstance(teacher_adapter.identity,ProviderModelRef),
                "explicit hosted teacher adapter required")
        require(teacher_path is None and teacher_adapter.route_digest==teacher_registry_digest,
                "hosted teacher route changed")
    else:
        require(Path(teacher_path).resolve()!=Path(student_path).resolve(),"distinct local models required")
    controls={"max_new_tokens":max_new_tokens,"do_sample":False,"renderer":RENDERER}
    if remote:controls["teacher_decoding"]="remote temperature=0; thinking disabled; provider stop"
    protocol=protocol_for("DEV_SELECTION",{"scope":"EXPOSED_SYNTHETIC_DIAGNOSTIC_ONLY",
        "manifest":dev.manifest.manifest_digest,"source":dev.source_digest,"controls":controls,
        "metrics":"SacreBLEU chrF/chrF++ strict EOS nonempty; full denominator",
        "severity":"UNKNOWN_UNTIL_ACTUAL_BILINGUAL_ADJUDICATION"})
    specs=[("student",student_path,student_registry_digest)] if remote else [
        ("teacher",teacher_path,teacher_registry_digest),("student",student_path,student_registry_digest)]
    # Check both candidates before any loading; content hashing stays sequential.
    for role,path,expected in specs:
        check()
        p=preflight(path,role,excluded_ids=excluded_ids)
        require(p["state"]=="READY_FOR_EXPLICIT_NATIVE_PROBE" and p["registry_digest"]==expected,
                role+" preflight not ready or changed")
    scores={};identities={}
    for role,path,expected in specs:
        check()
        sealed=seal_local(path,role,expected_registry_digest=expected,excluded_ids=excluded_ids)
        if role=="student" and not remote:
            require(sealed["model"]["content_digest"]!=identities["teacher"]["content_digest"],
                    "identical model contents cannot form a comparison")
        with loaded_cpu(path,sealed,excluded_ids=excluded_ids) as adapter:
            outputs=[]
            for row in dev.rows:
                check()
                outputs.append(adapter.generate(GenerationRequest(adapter.identity,adapter.route_digest,
                                   row["id"],render(row),max_new_tokens)))
            check()
            measured=score(dev.manifest,dev.rows,dev.source_digest,protocol,adapter.identity.content_digest,
                           outputs,route_digest=adapter.route_digest,controls=controls)
            identities[role]=asdict(adapter.identity)
            scores[role]={"receipt":asdict(measured.receipt),"report":measured.report,
                          "inference_digest":digest(outputs),"outputs":outputs,
                          "model_seal_digest":sealed["seal_digest"]}
    if remote:
        # Run student first so an invalid local runtime cannot trigger paid requests.
        # The provider receives rendered source prompts, never target references.
        outputs=[]
        for row in dev.rows:
            check()
            outputs.append(teacher_adapter.generate(GenerationRequest(teacher_adapter.identity,
                           teacher_adapter.route_digest,row["id"],render(row),max_new_tokens)))
        check()
        measured=score(dev.manifest,dev.rows,dev.source_digest,protocol,
                       model_subject_digest(teacher_adapter.identity),outputs,
                       route_digest=teacher_adapter.route_digest,controls=controls)
        identities["teacher"]=asdict(teacher_adapter.identity)
        scores["teacher"]={"receipt":asdict(measured.receipt),"report":measured.report,
                           "inference_digest":digest(outputs),"outputs":outputs,
                           "provider_subject_digest":model_subject_digest(teacher_adapter.identity)}
    directions={}
    for d in sorted(DIRECTIONS):
        t=scores["teacher"]["report"]["directions"][d];s=scores["student"]["report"]["directions"][d]
        directions[d]={"n":t["n"],"groups":t["groups"],"teacher_strict_chrfpp":t["strict_chrfpp"],
                       "student_strict_chrfpp":s["strict_chrfpp"],
                       "margin":t["strict_chrfpp"]-s["strict_chrfpp"],
                       "teacher_completion":t["completion_rate"],"student_completion":s["completion_rate"],
                       "teacher_severe_rate":t["severe_rate"],"student_severe_rate":s["severe_rate"]}
    report={"state":"DIAGNOSTIC_COMPLETE","scope":"EXPOSED_SYNTHETIC_DEV_ONLY","namespace":"engineering_fixture",
            "application_qualified":False,"selection_authorized":False,"training_authorized":False,
            "acquisition_policy":"NEVER","data_admission":"UNKNOWN","severity":"UNADJUDICATED",
            "source_file_sha256":expected_file_sha256,"manifest":asdict(dev.manifest),"protocol":asdict(protocol),
            "controls":controls,"models":identities,"directions":directions,"scores":scores}
    return {**report,"diagnostic_digest":digest(report)}
