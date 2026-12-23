"""Bounded native engineering fixture, isolated from application data and models.

All weights and examples are constructed locally. The teacher is a deliberately
constructed synthetic oracle, NOT evidence of trained model competence.
"""
from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata as metadata
import os
from uuid import uuid4

from ..contracts import (ModelRef, ModelArtifact, RecipeDefinition, SelectionReceipt, StageReceipt, digest, canonical,
                         loads, record_identity, require, teacher_assisted_lora)
from ..data.inventory import import_jsonl, role_view, fit_prompts, match_supervision
from ..data.generation import GenerationRequest, TransformersAdapter, teacher_responses
from ..evaluation.directional import protocol_for, score, teacher_qualification, compare
from ..adapters.training import TrainingSpec, train_cpu, reload_cpu, trainable_layout_digest
from .state import StateConflict
from .engine import Value, StageResult, run_graph


def _model_digest(model):
    h=hashlib.sha256()
    for n,p in sorted(model.state_dict().items()):
        h.update(canonical([n,list(p.shape),str(p.dtype)]))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _render(row):
    return row["source"]+" "


def _plain(value):
    if is_dataclass(value): return asdict(value)
    if isinstance(value,dict): return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [_plain(v) for v in value]
    return value


def _fixture_inputs(rank,learning_rate,max_steps):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast,GPT2Config,GPT2LMHeadModel,Qwen3Config,Qwen3ForCausalLM
    from peft import get_peft_model,LoraConfig
    vocab={"[UNK]":0,"[PAD]":1,"[EOS]":2,"fit_src":3,"dev_src":4,
           "teacher_fit":5,"dev_target":6,"reference_fit":7,"wrong":8}
    raw=Tokenizer(WordLevel(vocab,unk_token="[UNK]"));raw.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
    tok_digest=digest({"native_tokenizer":loads(raw.to_str()),"special_tokens":tok.special_tokens_map})
    teacher=GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=32,n_embd=16,n_layer=1,n_head=2,
                      bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu().eval()
    with torch.no_grad():
        for p in teacher.parameters():p.zero_()
        teacher.transformer.ln_f.weight.fill_(1)
        for i in range(len(vocab)):teacher.transformer.wte.weight[i,i]=1
        teacher.lm_head.weight[5,3]=5;teacher.lm_head.weight[6,4]=5
        teacher.lm_head.weight[2,5]=5;teacher.lm_head.weight[2,6]=5
    def student_base():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab),hidden_size=32,intermediate_size=64,
                num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                max_position_embeddings=128,pad_token_id=1,eos_token_id=2,use_cache=False,
                tie_word_embeddings=False)).cpu().eval()
            with torch.no_grad():
                h=model.model(**tok("dev_src",return_tensors="pt")).last_hidden_state[0,-1]
                model.lm_head.weight.zero_()
                model.lm_head.weight[8].copy_(h/(h.norm()+1e-8))
        return model
    student=student_base()
    tr=ModelRef("fixture-teacher",_model_digest(teacher),tok_digest,"teacher")
    sr=ModelRef("fixture-student",_model_digest(student),tok_digest,"student")
    probe=get_peft_model(student_base(),LoraConfig(r=rank,lora_alpha=rank*2,lora_dropout=0,bias="none",
                         target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    controls={"seed":42,"rank":rank,"learning_rate":learning_rate,"max_steps":max_steps,
              "trainable_parameters_digest":trainable_layout_digest(probe),"token_tolerance":0,"update_tolerance":0}
    versions={n:metadata.version(n) for n in ("torch","transformers","tokenizers","datasets","peft","trl","sacrebleu")}
    def route(ref):
        return digest({"model":record_identity(ref),"versions":versions,"device":"cpu","renderer":"fixture-space-v2"})
    return teacher,student,student_base,tok,tr,sr,controls,versions,route


def _rows(bidirectional=False):
    rows = [{"id":"fit-1","group":"fit-family","role":"FIT","direction":"zh-my","source":"fit_src",
             "target":"reference_fit","origin":"synthetic_fixture"},
            {"id":"dev-1","group":"dev-family","role":"DEV_SELECTION","direction":"zh-my","source":"dev_src",
             "target":"dev_target","origin":"synthetic_fixture"}]
    if bidirectional:
        rows.append({"id":"dev-2","group":"dev-family-2","role":"DEV_SELECTION","direction":"my-zh",
                     "source":"dev_src dev_src","target":"dev_target","origin":"synthetic_fixture"})
    return rows


def _fixture_data(service,bidirectional,max_new_tokens):
    fixture_root=service.root/"engineering-fixture"
    fixture_root.mkdir(exist_ok=True)
    require(not fixture_root.is_symlink(),"invalid fixture directory")
    rows=_rows(bidirectional);data_file=fixture_root/(digest(rows)+".jsonl")
    content="".join(canonical(r).decode()+"\n" for r in rows)
    try:
        with data_file.open("x",encoding="utf-8") as f:f.write(content);f.flush();os.fsync(f.fileno())
    except FileExistsError:
        require(not data_file.is_symlink() and data_file.read_text()==content,"fixture data drift")
    inventory=import_jsonl(data_file,"engineering_fixture")
    fit,dev=role_view(inventory,"FIT"),role_view(inventory,"DEV_SELECTION")
    protocol=protocol_for("DEV_SELECTION",{"task":"synthetic exact token mapping","metric":"chrfpp",
                       "completion":"EOS nonempty","severity":"exact synthetic oracle","min_margin":1,
                       "completion_floor":1,"severe_ceiling":0,"max_new_tokens":max_new_tokens})
    return fit,dev,protocol


def _prepare(service,project_id,raw=None,overrides=None,selection_id=None):
    service.store.project(project_id)
    recipe=teacher_assisted_lora() if raw is None else RecipeDefinition.from_json(raw)
    definition=loads(recipe.canonical_json)
    require(len(definition["stages"])<=16,"engineering fixture stage limit")
    overrides=({"max_steps":4,"max_new_tokens":4}|(overrides or {})) if raw is None else (overrides or {})
    params=recipe.resolve_parameters(overrides)
    stage_params=[(s["capability"],{k:params[v[6:]] for k,v in s.get("parameters",{}).items()}) for s in definition["stages"]]
    train=[p for c,p in stage_params if c=="training.lora_sft"]
    tc=train[0] if train else {"rank":4,"learning_rate":.0001,"max_steps":4}
    require(all(p==tc for p in train),"fixture requires one matched training control set")
    require(1<=tc["rank"]<=8 and 2<=tc["max_steps"]<=4 and 0<tc["learning_rate"]<=.01,
            "engineering fixture training limits")
    evaluation_limits={p["max_new_tokens"] for c,p in stage_params if c=="evaluation.generate_score"}
    require(len(evaluation_limits)<=1,"fixture requires one evaluation token limit")
    require(all(2<=p["max_new_tokens"]<=8 for _,p in stage_params if "max_new_tokens" in p),
            "engineering fixture generation limits")
    teacher,student,student_base,tok,tr,sr,controls,versions,route=_fixture_inputs(tc["rank"],tc["learning_rate"],tc["max_steps"])
    fit,dev,protocol=_fixture_data(service,selection_id is not None,next(iter(evaluation_limits),4))
    selected=SelectionReceipt("engineering_fixture",tr.content_digest,sr.content_digest,
                    protocol.protocol_digest,digest({"teacher":route(tr),"student":route(sr)}),
                    dev.manifest.manifest_digest)
    if selection_id is not None:
        confirmed=service.store.confirmed_selection(project_id,selection_id)
        require(confirmed==selected,"confirmed selection does not match exact model, route, data or protocol; evaluate again")
        require(any(p["type"]=="SelectionReceipt" for p in definition["inputs"].values()),"recipe has no selection input")
        selected=confirmed
    inputs={}
    for k,p in definition["inputs"].items():
        t=p["type"];role=p.get("role");view=p.get("view")
        if t=="ModelRef":
            inputs[k]=Value(tr,teacher) if role=="teacher" else Value(sr,student)
        elif t=="DatasetManifest":
            if role=="FIT" and view=="FIT_SOURCE_MANIFEST":inputs[k]=Value(fit.manifest,fit)
            elif role=="DEV_SELECTION" and view=="DEV_SELECTION_EVAL_ONLY":inputs[k]=Value(dev.manifest,dev)
            else:raise ValueError("fixture does not supply requested data view")
        elif t=="EvaluationProtocol":inputs[k]=Value(protocol)
        elif t=="SelectionReceipt":inputs[k]=Value(selected)
        else:raise ValueError("fixture input unavailable")
    adapters={s["capability"]:digest({"runtime":versions,"fixture_adapter":"w01-graph-v2","capability":s["capability"]})
              for s in definition["stages"]}
    plan=recipe.build_plan(project_id,"engineering_fixture",{k:v.record for k,v in inputs.items()},adapters,params)
    service.store.save_plan(plan,executable=True)
    return recipe,plan,inputs,student_base,tok,tr,sr,selected,controls,route


def prepare_fixture(service,project_id,raw=None,overrides=None,selection_id=None):
    recipe,plan,*_=_prepare(service,project_id,raw,overrides,selection_id)
    return {"plan_id":plan.identity,"namespace":plan.namespace,"recipe_digest":recipe.identity,
            "stages":recipe.order,"parameters":loads(plan.parameters_json),"state":"READY",
            "scope":"engineering_fixture","application_runnable":False,"selection_id":selection_id}


def execute_fixture(service,project_id,request_key,raw=None,overrides=None,expected_plan_id=None,selection_id=None):
    """Explicit synchronous bounded CPU execution through the shared typed graph."""
    recipe,plan,inputs,student_base,tok,tr,sr,selected,controls,route=_prepare(service,project_id,raw,overrides,selection_id)
    require(expected_plan_id is None or expected_plan_id==plan.identity,"prepared plan identity changed")
    run=service.store.start(plan.identity,request_key);rid=run["id"]
    if run["state"]!="QUEUED":return service.store.run(rid)
    owner=uuid4().hex
    generation=service.store.claim(rid,owner,ttl=300)
    root=service.root/"runs"/rid
    def check():
        if service.store.cancelled(rid,owner,generation):raise StateConflict("cancel requested")
        service.store.heartbeat(rid,owner,generation,ttl=300)
    def persist(stage,input_digest,version,upstream,identities,result):
        check()
        raw=canonical(_plain({**result.evidence,"output_identities":identities,
                               "outputs":{k:v.record for k,v in result.outputs.items()}}))
        path=root/"stages"/(stage+".json")
        with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
        artifact=hashlib.sha256(raw).hexdigest()
        receipt=StageReceipt(plan.identity,plan.namespace,stage,input_digest,version,
                             upstream,(artifact,),"COMPLETE")
        stored={"path":str(path.relative_to(root)),"sha256":artifact,"bytes":len(raw),
                "stage_receipt":asdict(receipt),"receipt_digest":receipt.identity}
        def verify(x):
            p=(root/x["path"]).resolve(strict=True)
            return p.is_relative_to(root.resolve()) and p.is_file() and p.stat().st_size==x["bytes"] and hashlib.sha256(p.read_bytes()).hexdigest()==x["sha256"]
        service.store.stage(rid,owner,generation,stage,stored,verify_artifact=verify)
        return receipt.identity
    def fresh_base():
        m=student_base()
        require(_model_digest(m)==sr.content_digest,"student content drift")
        return m
    def loaded(value):
        if isinstance(value.record,ModelRef):
            require(_model_digest(value.payload)==value.record.content_digest,"loaded model identity changed")
            return value.payload,value.record
        from peft import PeftModel
        from ..adapters.training import _files
        t=value.payload["training"]
        require(digest(_files(t["export"]))==value.record.artifact_digest,"export content changed")
        model=PeftModel.from_pretrained(fresh_base(),t["export"],is_trainable=False,local_files_only=True).eval()
        return model,ModelRef("fixture-adapter",value.record.artifact_digest,sr.tokenizer_digest,"student")
    def score_handler(stage,v,p):
        model,ref=loaded(v["model"]);dev=v["data"].payload;protocol=v["protocol"].record
        adapter=TransformersAdapter(model,tok,ref,route(ref))
        outputs=[adapter.generate(GenerationRequest(ref,route(ref),r["id"],_render(r),p["max_new_tokens"])) for r in dev.rows]
        by={r["id"]:r for r in dev.rows}
        labels={o["id"]:"CLEAR" if o["status"]=="COMPLETE" and o["text"].strip()==by[o["id"]]["target"] else "SEVERE" for o in outputs}
        value=score(dev.manifest,dev.rows,dev.source_digest,protocol,ref.content_digest,outputs,
                    route_digest=route(ref),controls={"max_new_tokens":p["max_new_tokens"],"do_sample":False},severe_labels=labels)
        return StageResult({"report":Value(value.receipt,value)},{"receipt":value.receipt,"report":value.report})
    def qualify_handler(stage,v,p):
        q,report=teacher_qualification(v["teacher"].payload,v["baseline"].payload,v["selection"].record,
                                        min_margin=1,completion_floor=1,severe_ceiling=0)
        # Keep a negative qualification as an actual completed evaluation; the
        # generation adapter refuses to proceed on a nonpositive receipt.
        return StageResult({"qualification":Value(q)},{"receipt":q,"report":report})
    def generation_handler(stage,v,p):
        model,ref=loaded(v["teacher"])
        adapter=TransformersAdapter(model,tok,ref,route(ref))
        generated,raw=teacher_responses(fit_prompts(v["fit"].payload),ref,v["qualification"].record,selected,
                teacher_route_digest=route(ref),student_route_digest=route(sr),
                infer=adapter.generate,render_prompt=_render,max_new_tokens=p["max_new_tokens"])
        return StageResult({"raw":Value(generated,raw)},{"receipt":generated,"rows":raw})
    def match_handler(stage,v,p):
        m=match_supervision(v["fit"].payload,v["raw"].record,v["raw"].payload,v["protocol"].record,sr,controls)
        require(m["state"]=="MATCHED_PLAN","fixture matched data missing")
        return StageResult({"reference":Value(m["reference"].manifest,m["reference"]),
                            "teacher":Value(m["teacher"].manifest,m["teacher"]),
                            "budget":Value(m["budget"])},{"state":m["state"],"report":m["report"],"budget":m["budget"]})
    def training_handler(stage,v,p):
        require(all(p[k]==controls[k] for k in p),"native matched controls drift")
        data=v["data"].payload;arm="reference" if data.manifest.view=="FIT_MATCHED_REFERENCE" else "teacher"
        spec=TrainingSpec(v["student"].record,v["budget"].record,data,arm,canonical(controls).decode(),("q_proj","v_proj"),32)
        pause=p["max_steps"]//2
        first=train_cpu(spec,fresh_base(),tok,root/stage,render_prompt=_render,stop_at=pause)
        require(first["state"]=="PAUSED","native pause mismatch")
        check()
        final=train_cpu(spec,fresh_base(),tok,root/stage,render_prompt=_render,resume_step=pause)
        artifact=ModelArtifact(sr.content_digest,final["artifact_digest"],sr.tokenizer_digest)
        return StageResult({"model":Value(artifact,{"training":final,"spec":spec}),
                            "receipt":Value(final["training_receipt"],final["actual_controls"])},
                           {"phase1":first,"phase2":final})
    def compare_handler(stage,v,p):
        c,report=compare(v["base"].payload,v["teacher"].payload,v["reference"].payload,v["candidate"].payload,
             v["reference_training"].record,v["candidate_training"].record,v["budget"].record,controls,
             reference_actual_controls=v["reference_training"].payload,candidate_actual_controls=v["candidate_training"].payload)
        return StageResult({"report":Value(c,report)},{"receipt":c,"report":report})
    def export_handler(stage,v,p):
        require(v["comparison"].record.comparable,"fixture comparison budget mismatch")
        t=v["model"].payload["training"]
        ex,report=reload_cpu(v["model"].payload["spec"],fresh_base(),tok,t["export"],"fit_src",t["artifact_digest"])
        return StageResult({"artifact":v["model"],"receipt":Value(ex)},
                           {"receipt":ex,"report":report,"scientific_adoption":"NOT_DETERMINED","namespace":"engineering_fixture"})
    handlers={"evaluation.generate_score":score_handler,"evaluation.teacher_qualification":qualify_handler,
              "generation.teacher_response":generation_handler,"data.match_supervision":match_handler,
              "training.lora_sft":training_handler,"evaluation.compare":compare_handler,
              "model.export_reload":export_handler}
    try:
        root.mkdir(parents=True,exist_ok=False);(root/"stages").mkdir()
        run_graph(recipe,plan,inputs,handlers,check=check,persist=persist)
        service.store.finish(rid,owner,generation,"COMPLETE","engineering fixture only",legacy_fixture=True)
    except Exception as exc:
        try:
            cancelled=service.store.cancelled(rid,owner,generation)
            service.store.finish(rid,owner,generation,"CANCELLED" if cancelled else "FAILED",type(exc).__name__+": "+str(exc)[:500])
        except StateConflict:
            service.store.reconcile()
    return service.store.run(rid)
