"""ST02.3 native continued causal-LM pretraining on immutable text-only views.

DAPT and TAPT share a native Transformers Trainer objective. Source and role
authentication belong to the application; this adapter enforces disjoint declared
FIT/dev/retention inputs and never converts supervision or evaluation answers.
"""
from dataclasses import dataclass
from math import isfinite, exp
from pathlib import Path
from ...contracts import ModelRef, digest, record_identity, require
from ...data.inventory import DataView
from . import _parameter_digest, _files

ROUTE = "transformers-corpus-causal-cpu-v1"
VIEWS = {"FIT": "FIT_CORPUS_TEXT", "DEV_SELECTION": "DEV_CORPUS_TEXT", "RETENTION": "RETENTION_CORPUS_TEXT"}


def validate_corpus(view, role):
    require(isinstance(view, DataView) and view.manifest.role == role
            and view.manifest.view == VIEWS[role], "explicit text-only corpus view required")
    rows = view.rows
    require(0 < len(rows) <= 10000, "bounded corpus required")
    ids = set()
    for r in rows:
        require(set(r) == {"id", "group", "role", "text"}, "corpus fields must be text only")
        require(all(isinstance(r[k], str) and r[k].strip() for k in ("id","group","text")),
                "nonempty corpus fields required")
        require(len(r["text"]) <= 65536 and r["id"] not in ids, "corpus size or duplicate id")
        ids.add(r["id"])
    return rows


def validate_partition(fit, dev, retention):
    partitions = [validate_corpus(fit,"FIT"), validate_corpus(dev,"DEV_SELECTION"),
                  validate_corpus(retention,"RETENTION")]
    require(len({v.manifest.namespace for v in (fit,dev,retention)}) == 1, "namespace mismatch")
    seen_ids, seen_groups, seen_text = set(), set(), set()
    for rows in partitions:
        ids, groups = {r["id"] for r in rows}, {r["group"] for r in rows}
        texts = {digest(" ".join(r["text"].casefold().split())) for r in rows}
        require(not (ids & seen_ids or groups & seen_groups or texts & seen_text),
                "corpus partition leakage")
        seen_ids.update(ids); seen_groups.update(groups); seen_text.update(texts)


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    student: ModelRef
    fit: DataView
    dev: DataView
    retention: DataView
    method: str
    block_size: int = 128
    packing: bool = True
    learning_rate: float = 0.0001
    max_steps: int = 2
    seed: int = 42

    def __post_init__(self):
        require(isinstance(self.student, ModelRef) and self.student.role == "student", "student required")
        require(self.method in {"dapt","tapt"}, "unknown corpus method")
        validate_partition(self.fit,self.dev,self.retention)
        require(type(self.block_size) is int and 4 <= self.block_size <= 4096, "invalid block size")
        require(type(self.packing) is bool, "invalid packing")
        require(type(self.learning_rate) in (int,float) and isfinite(self.learning_rate)
                and 1e-8 <= self.learning_rate <= 1, "invalid learning rate")
        require(type(self.max_steps) is int and 1 <= self.max_steps <= 1000000, "invalid steps")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "invalid seed")

    @property
    def identity(self):
        return digest({"student":record_identity(self.student), "fit":self.fit.manifest.manifest_digest,
                       "dev":self.dev.manifest.manifest_digest,"retention":self.retention.manifest.manifest_digest,
                       "method":self.method,"block_size":self.block_size,"packing":self.packing,
                       "learning_rate":self.learning_rate,"max_steps":self.max_steps,"seed":self.seed,"route":ROUTE})


def encode_corpus(view, tokenizer, *, role, block_size, packing):
    """EOS-delimited documents, mask first token of each document and block.

    Packing is greedy whole-document concatenation, not block-diagonal attention.
    Long documents are rejected rather than silently truncated. Evaluation uses
    unpacked documents to avoid cross-document conditioning.
    """
    rows = validate_corpus(view,role)
    require(type(block_size) is int and 4 <= block_size <= 4096 and type(packing) is bool,
            "invalid packing settings")
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    require(type(eos) is int and type(pad) is int and eos >= 0 and pad >= 0 and eos != pad,
            "distinct EOS/PAD required")
    blocks, ids, labels = [], [], []
    def flush():
        if ids:
            blocks.append({"input_ids":list(ids),"labels":list(labels),"attention_mask":[1]*len(ids)})
            ids.clear(); labels.clear()
    for row in rows:
        require(tokenizer.eos_token and tokenizer.eos_token not in row["text"], "embedded EOS")
        tokens = tokenizer(row["text"],add_special_tokens=False)["input_ids"]
        require(bool(tokens) and all(type(t) is int and t >= 0 and t not in {eos,pad} for t in tokens),
                "empty or special-token corpus")
        tokens = tokens + [eos]
        require(len(tokens) <= block_size, "overlength document; split upstream")
        if not packing or len(ids)+len(tokens)>block_size:
            flush()
        ids.extend(tokens); labels.extend([-100]+tokens[1:])
    flush()
    count = sum(sum(x != -100 for x in b["labels"][1:]) for b in blocks)
    require(count > 0, "no supervised tokens")
    return blocks, {"documents":len(rows),"blocks":len(blocks),
                    "tokens":sum(len(b["input_ids"]) for b in blocks),"supervised_tokens":count,
                    "packing":packing,"cross_document_attention":packing}


def corpus_eval(model, blocks):
    import torch
    import torch.nn.functional as F
    model.eval()
    total, n = 0., 0
    with torch.inference_mode():
        for b in blocks:
            x = torch.tensor([b["input_ids"]],dtype=torch.long)
            mask = torch.tensor([b["attention_mask"]],dtype=torch.long)
            y = torch.tensor([b["labels"]],dtype=torch.long)[:,1:]
            logits = model(input_ids=x,attention_mask=mask).logits[:,:-1].float()
            require(torch.isfinite(logits).all().item(),"nonfinite evaluation logits")
            total += float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),
                                          ignore_index=-100,reduction="sum"))
            n += int((y!=-100).sum())
    require(n>0 and isfinite(total),"invalid corpus evaluation")
    loss = total/n
    return {"tokens":n,"nll":loss,"perplexity":exp(loss) if loss<700 else None}


def train_corpus_cpu(spec, model, tokenizer, output_root, *, available_bytes):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, default_data_collator
    require(isinstance(spec,CorpusSpec),"corpus spec required")
    params = list(model.parameters())
    require(params and all(p.requires_grad and p.device.type=="cpu" and p.dtype==torch.float32 for p in params)
            and not getattr(model.config,"is_encoder_decoder",False),"fresh CPU FP32 causal model required")
    estimate = 24*sum(p.numel() for p in params)+512*1024**2
    require(type(available_bytes) is int and available_bytes>=estimate,"memory screening blocked")
    out = Path(output_root)
    require(not out.exists(),"existing output")
    fit, summary = encode_corpus(spec.fit,tokenizer,role="FIT",block_size=spec.block_size,packing=spec.packing)
    dev,_ = encode_corpus(spec.dev,tokenizer,role="DEV_SELECTION",block_size=spec.block_size,packing=False)
    ret,_ = encode_corpus(spec.retention,tokenizer,role="RETENTION",block_size=spec.block_size,packing=False)
    require(all(max(b["input_ids"]) < model.config.vocab_size for b in fit+dev+ret),"token outside model vocabulary")
    before_eval = {"domain":corpus_eval(model,dev),"retention":corpus_eval(model,ret)}
    before = _parameter_digest(model,True)
    seen = []
    class CorpusTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            n = int((labels[:,1:]!=-100).sum())
            require(n>0,"empty causal loss mask")
            result = model(**inputs)
            require(torch.isfinite(result.loss).item(),"nonfinite training loss")
            seen.append(n)
            return (result.loss,result) if return_outputs else result.loss
    args = TrainingArguments(output_dir=str(out),max_steps=spec.max_steps,per_device_train_batch_size=1,
        gradient_accumulation_steps=1,learning_rate=spec.learning_rate,optim="adamw_torch",
        use_cpu=True,fp16=False,bf16=False,tf32=False,activation_checkpointing=False,
        save_strategy="steps",save_steps=spec.max_steps,eval_strategy="no",report_to=[],
        logging_steps=1,logging_nan_inf_filter=False,seed=spec.seed,data_seed=spec.seed,
        dataloader_num_workers=0,disable_tqdm=True,remove_unused_columns=False)
    trainer=CorpusTrainer(model=model,args=args,train_dataset=Dataset.from_list(fit),
                         data_collator=default_data_collator,processing_class=tokenizer)
    trainer.model_accepts_loss_kwargs=False
    result=trainer.train()
    require(trainer.state.global_step==spec.max_steps and len(seen)==spec.max_steps
            and isfinite(result.training_loss),"native corpus run incomplete")
    after=_parameter_digest(model,True)
    require(after!=before and all(torch.isfinite(p).all().item() for p in params),"invalid model update")
    after_eval={"domain":corpus_eval(model,dev),"retention":corpus_eval(model,ret)}
    checkpoint=out/f"checkpoint-{spec.max_steps}"
    for name in ("model.safetensors","config.json","optimizer.pt","scheduler.pt","trainer_state.json"):
        require((checkpoint/name).is_file(),"incomplete checkpoint")
    export=out/"export"
    model.save_pretrained(export,safe_serialization=True)
    tokenizer.save_pretrained(export)
    body={"scope":"CONTINUED_PRETRAINING_NATIVE_RESULT","route":ROUTE,"method":spec.method,
          "spec_digest":spec.identity,"fit_manifest":spec.fit.manifest.manifest_digest,
          "dev_manifest":spec.dev.manifest.manifest_digest,"retention_manifest":spec.retention.manifest.manifest_digest,
          "packing_summary":summary,"actual_steps":trainer.state.global_step,
          "actual_supervised_tokens":sum(seen),"training_loss":result.training_loss,
          "before_parameters":before,"after_parameters":after,"before_evaluation":before_eval,
          "after_evaluation":after_eval,"evaluation_scope":"DECLARED_TEXT_PARTITIONS_NOT_INDEPENDENT_QUALIFICATION",
          "checkpoint_digest":digest(_files(checkpoint)),"export":str(export),"artifact_digest":digest(_files(export)),
          "estimated_minimum_bytes":estimate,"estimate_not_peak_bound":True,
          "selected_model_qualified":False,"data_admission":"UNKNOWN","resume_supported":False}
    return {**body,"receipt_digest":digest(body)}
