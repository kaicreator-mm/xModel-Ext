"""Native TRL/PEFT CPU adapter with matched-data and checkpoint contracts.

Loaded model/tokenizer identity, root ownership and resource admission belong to W01.
No acquisition, remote model loading, independent qualification or GPU route here.
"""
from dataclasses import dataclass
from pathlib import Path
from math import isfinite
import hashlib
import os

from ...contracts import (ModelRef, MatchedBudgetPlan, TrainingReceipt, ExportReceipt,
                          digest, record_identity, canonical, loads, require)
from ...contracts.identity import sha256
from ...data.inventory import DataView, _controls


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    student: ModelRef
    budget: MatchedBudgetPlan
    data: DataView
    arm: str
    controls_json: str
    target_modules: tuple[str, ...]
    max_length: int = 128
    route: str = "trl-peft-cpu-v1"

    def __post_init__(self):
        require(isinstance(self.student, ModelRef) and self.student.role=="student", "student required")
        require(isinstance(self.budget,MatchedBudgetPlan) and isinstance(self.data,DataView), "matched budget and view required")
        require(self.arm in {"reference","teacher"}, "unknown training arm")
        role_view = "FIT_MATCHED_REFERENCE" if self.arm=="reference" else "FIT_MATCHED_TEACHER"
        expected = self.budget.reference_manifest_digest if self.arm=="reference" else self.budget.teacher_manifest_digest
        m=self.data.manifest
        require(m.role=="FIT" and m.view==role_view and m.manifest_digest==expected and
                m.namespace==self.budget.namespace and self.data.source_digest==self.budget.common_fit_digest,
                "matched arm identity mismatch")
        require(self.student.content_digest==self.budget.base_digest and
                self.student.tokenizer_digest==self.budget.tokenizer_digest, "student identity mismatch")
        c=loads(self.controls_json)
        _controls(c)
        require(canonical(c).decode()==self.controls_json and digest(c)==self.budget.parameters_digest, "budget controls mismatch")
        require(type(self.target_modules) is tuple and self.target_modules and len(set(self.target_modules))==len(self.target_modules)
                and all(isinstance(x,str) and x.isidentifier() for x in self.target_modules),"invalid target modules")
        require(type(self.max_length) is int and 8<=self.max_length<=4096,"invalid max_length")
        require(isinstance(self.route,str) and bool(self.route.strip()),"invalid route")
        require(bool(self.data.rows),"empty training view")

    @property
    def controls(self):
        return loads(self.controls_json)

    @property
    def identity(self):
        return digest({"student":record_identity(self.student),"budget":record_identity(self.budget),
                       "manifest":self.data.manifest.manifest_digest,"arm":self.arm,
                       "controls":self.controls,"modules":self.target_modules,"max_length":self.max_length,
                       "route":self.route})


def prompt_completion_ids(tokenizer,prompt,completion,max_length):
    """Reuse the R5 native label invariant: no silent boundary drift or truncation."""
    require(isinstance(prompt,str) and bool(prompt.strip()) and
            isinstance(completion,str) and bool(completion.strip()), "empty training text")
    eos=tokenizer.eos_token; eos_id=tokenizer.eos_token_id
    require(isinstance(eos,str) and bool(eos) and type(eos_id) is int,"missing EOS")
    require(eos not in prompt and eos not in completion,"embedded EOS")
    p=tokenizer(prompt,add_special_tokens=False)["input_ids"]
    full=tokenizer(prompt+completion+eos,add_special_tokens=False)["input_ids"]
    require(bool(p) and full[:len(p)]==p,"prompt token prefix mismatch")
    require(len(full)>len(p)+1 and len(full)<=max_length,"empty or overlength completion")
    require(full[-1]==eos_id and eos_id not in full[:-1],"invalid EOS boundary")
    return full,[-100]*len(p)+full[len(p):]


def trainable_layout_digest(model):
    """Digest of exact trainable parameter names, shapes and dtype, not values."""
    return digest(sorted((n,list(p.shape),str(p.dtype)) for n,p in model.named_parameters() if p.requires_grad))


def _parameter_digest(model,trainable):
    h=hashlib.sha256()
    for n,p in sorted(model.named_parameters(),key=lambda x:x[0]):
        if bool(p.requires_grad)!=trainable: continue
        h.update(canonical([n,list(p.shape),str(p.dtype)]))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _files(root, *, exclude=()):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink(),"artifact directory required")
    entries=[]
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(),"artifact symlink unsupported")
        if path.is_dir(): continue
        require(path.is_file(),"invalid artifact entry")
        name=path.relative_to(root).as_posix()
        if name in exclude: continue
        h=hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                h.update(block)
        entries.append({"path":name,"bytes":path.stat().st_size,"sha256":h.hexdigest()})
    require(bool(entries),"empty artifact")
    return entries


def seal_checkpoint(path,spec,step,tokens):
    path=Path(path)
    require(isinstance(spec,TrainingSpec) and type(step) is int and 0<step<=spec.controls["max_steps"]
            and type(tokens) is int and tokens>0,"invalid checkpoint counters")
    state=path/"trainer_state.json"
    require(state.is_file() and not state.is_symlink(),"missing trainer state")
    require(loads(state.read_text())["global_step"]==step,"checkpoint step mismatch")
    for name in ("adapter_config.json","adapter_model.safetensors","optimizer.pt","scheduler.pt"):
        require((path/name).is_file() and not (path/name).is_symlink(),"incomplete native checkpoint: "+name)
    marker=path/"xmodel-checkpoint.json"
    require(not marker.exists(),"checkpoint already sealed")
    payload={"spec":spec.identity,"step":step,"tokens":tokens,"files":_files(path)}
    with marker.open("x",encoding="utf-8") as f:
        f.write(canonical(payload).decode()+"\n");f.flush();os.fsync(f.fileno())
    return payload


def verify_checkpoint(path,spec,step):
    path=Path(path); marker=path/"xmodel-checkpoint.json"
    require(marker.is_file() and not marker.is_symlink(),"checkpoint manifest missing")
    value=loads(marker.read_text())
    require(value["spec"]==spec.identity and value["step"]==step and
            type(value["tokens"]) is int and value["tokens"]>0,"checkpoint identity mismatch")
    require(value["files"]==_files(path,exclude=("xmodel-checkpoint.json",)),"checkpoint contents changed")
    require(loads((path/"trainer_state.json").read_text())["global_step"]==step,"native state drift")
    return value


def train_cpu(spec,model,tokenizer,output_root,*,render_prompt,stop_at=None,resume_step=None):
    """Execute a small native SFT run. Fixed max_steps across resume.

    The caller supplies a fresh verified CPU base for each invocation. W01 owns
    worker lifecycle/cancel and verifies its authenticated model/data provenance.
    """
    require(isinstance(spec,TrainingSpec),"training spec required")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig,SFTTrainer
    c=spec.controls; maximum=c["max_steps"]
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
            "only CPU FP32 native route supported")
    require(stop_at is None or type(stop_at) is int and 0<stop_at<=maximum,"invalid stop")
    target=maximum if stop_at is None else stop_at
    start=0 if resume_step is None else resume_step
    require(type(start) is int and 0<=start<target and (resume_step is None or start>0),"invalid resume step")
    out=Path(output_root)
    if resume_step is None:
        require(not out.exists(),"existing training output")
        prior_tokens=0
    else:
        prior_tokens=verify_checkpoint(out/f"checkpoint-{start}",spec,start)["tokens"]
    rows=[{"prompt":render_prompt(r),"completion":r["target"]} for r in spec.data.rows]
    expected=[prompt_completion_ids(tokenizer,r["prompt"],r["completion"],spec.max_length) for r in rows]
    seen=[]

    class CounterTrainer(SFTTrainer):
        # Native trainer still owns optimizer, batching, loss and scheduler.
        # Count the exact supervised next-token positions presented during updates.
        supervised_tokens=0
        def compute_loss(self,model,inputs,*args,**kwargs):
            if model.training:
                self.supervised_tokens+=int((inputs["labels"][...,1:]!=-100).sum().item())
            return super().compute_loss(model,inputs,*args,**kwargs)

    class Witness(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            require(state.global_step==start,"native resume step mismatch")
        def on_step_end(self,args,state,control,**kw):
            seen.append(state.global_step)
            if state.global_step==target:
                control.should_save=True
                control.should_training_stop=True
            return control

    cfg=SFTConfig(output_dir=str(out),max_steps=maximum,max_length=spec.max_length,
        packing=False,padding_free=False,completion_only_loss=True,assistant_only_loss=False,
        eos_token=tokenizer.eos_token,shuffle_dataset=False,use_cpu=True,fp16=False,bf16=False,tf32=False,
        gradient_checkpointing=False,per_device_train_batch_size=1,gradient_accumulation_steps=1,
        learning_rate=c["learning_rate"],optim="adamw_torch",save_strategy="no",save_only_model=False,
        logging_steps=1,logging_nan_inf_filter=False,eval_strategy="no",report_to=[],seed=c["seed"],
        data_seed=c["seed"],ignore_data_skip=False,dataloader_num_workers=0,disable_tqdm=True)
    trainer=CounterTrainer(model=model,args=cfg,train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,peft_config=LoraConfig(r=c["rank"],lora_alpha=2*c["rank"],
        lora_dropout=0.0,bias="none",target_modules=list(spec.target_modules),task_type="CAUSAL_LM"),
        callbacks=[Witness()])
    require(trainable_layout_digest(trainer.model)==c["trainable_parameters_digest"],
            "actual trainable parameter layout mismatch")
    require(len(trainer.train_dataset)==len(expected),"native dataset denominator mismatch")
    for row,(ids,labels) in zip(trainer.train_dataset,expected,strict=True):
        require(list(row["input_ids"])==ids and list(row["labels"])==labels,"native loss mask mismatch")
    batch=trainer.data_collator([trainer.train_dataset[i] for i in range(len(expected))])
    for i,(ids,labels) in enumerate(expected):
        require(batch["input_ids"][i].tolist()[:len(ids)]==ids and
                batch["labels"][i].tolist()[:len(labels)]==labels and
                all(x==-100 for x in batch["labels"][i].tolist()[len(labels):]),"collator loss mask mismatch")
    frozen=_parameter_digest(trainer.model,False)
    trainer.train(resume_from_checkpoint=str(out/f"checkpoint-{start}") if resume_step is not None else None)
    require(seen==list(range(start+1,target+1)) and trainer.state.global_step==target,"actual update mismatch")
    require(_parameter_digest(trainer.model,False)==frozen,"base parameters changed")
    tokens=prior_tokens+trainer.supervised_tokens
    require(trainer.supervised_tokens>0,"no supervised tokens")
    checkpoint=out/f"checkpoint-{target}"
    sealed=seal_checkpoint(checkpoint,spec,target,tokens)
    result={"state":"COMPLETE" if target==maximum else "PAUSED","step":target,"actual_tokens":tokens,
            "token_measure":"SUPERVISED_NEXT_TOKEN_POSITIONS","updates":seen,"checkpoint":str(checkpoint),
            "checkpoint_digest":digest(sealed),"frozen_digest":frozen,"actual_controls":c,
            "gpu_route":"UNKNOWN"}
    if target==maximum:
        export=out/"export"
        require(not export.exists(),"existing export")
        trainer.model.save_pretrained(export,safe_serialization=True)
        artifact=digest(_files(export))
        result.update(export=str(export),artifact_digest=artifact,
            training_receipt=TrainingReceipt(spec.data.manifest.namespace,record_identity(spec.budget),
                 spec.student.content_digest,spec.data.manifest.manifest_digest,artifact,target,tokens,c["seed"]))
    return result


def reload_cpu(spec,base,tokenizer,export,prompt,expected_artifact_digest):
    """Actual native adapter reload and finite-forward evidence, no acquisition."""
    import torch
    from peft import PeftModel
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in base.parameters()),"CPU FP32 base required")
    sha256(expected_artifact_digest)
    export=Path(export)
    artifact=digest(_files(export))
    require(artifact==expected_artifact_digest,"export identity mismatch")
    model=PeftModel.from_pretrained(base,str(export),is_trainable=False,local_files_only=True).eval()
    with torch.inference_mode():
        logits=model(**tokenizer(prompt,return_tensors="pt")).logits
    require(torch.isfinite(logits).all().item(),"nonfinite reload")
    evidence={"artifact":artifact,"spec":spec.identity,"shape":list(logits.shape),
              "finite":True,"route":"CPU_FP32_FORWARD","gpu_route":"UNKNOWN"}
    return ExportReceipt(spec.data.manifest.namespace,spec.student.content_digest,artifact,digest(evidence)),evidence


# T03B bounded zero-start native route, receipts and recovery (imports no torch at module load).
from .native import (RECOVERY_POLICY, NATIVE_TERMINAL_FILENAME, NATIVE_FAILURE_FILENAME,
                     NativeAttemptError, execute_native_attempt, run_bounded_native,
                     make_native_terminal_verifier, record_native_worker_exit,
                     label_mask_regression, verify_native_reload, inspect_df13_recovery)

# R6 06C Native HF LoRA/QLoRA + J warm-start and exact-resume engine (torch-free at import).
from .native_hf import (
    Adapter, TrainReceipt, NativeHFResult, NativeHFRunRejected, NativeHFContractError,
    StartRefVerificationError, SnapshotCorruptionError, DirectionalSampler,
    train_native_hf, execute_native_hf_attempt, resolve_hymt_params,
    sentence_loss, lr_at, encode_translation, load_native_hf_base,
    load_training_checkpoint, save_training_checkpoint,
    load_and_verify_native_hf_terminal, make_native_hf_terminal_verifier,
)
verify_native_hf_terminal = load_and_verify_native_hf_terminal
