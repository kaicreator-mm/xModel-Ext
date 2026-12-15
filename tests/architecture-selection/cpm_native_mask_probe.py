"""Native CPU label/collator test with existing MiniCPM5-2B tokenizer.
No pretrained weights, no corpus, no GPU or network. Tiny random Llama only."""
from pathlib import Path
import hashlib
import json
import tempfile
import torch
from datasets import Dataset
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig

ROOT = Path("/home/cc/.cache/domain-harness/v01110/r56-cpm2-fp16-42433e90")
TOK_HASH = "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"
CASES = [
    {"prompt":"Translate Chinese to Burmese.\nChinese: 你好\nBurmese:", "completion":" မင်္ဂလာပါ"},
    {"prompt":"Translate Burmese to Chinese.\nBurmese: ကျေးဇူးတင်ပါတယ်\nChinese:", "completion":" 谢谢。"},
    {"prompt":"Translate Chinese to Burmese.\nChinese: 不要打开门。\nBurmese:", "completion":" တံခါးမဖွင့်ပါနဲ့။"},
]
def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def main():
    torch.set_num_threads(1)
    need(hashlib.sha256((ROOT/"tokenizer.json").read_bytes()).hexdigest()==TOK_HASH,"tokenizer identity")
    tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True,trust_remote_code=False)
    need(tok.eos_token_id==tok.pad_token_id==1,"expected PAD/EOS identity")
    expected=[]
    for row in CASES:
        # Native plain-text TRL tokenization applies this tokenizer's BOS policy.
        plain_p=tok(row["prompt"],add_special_tokens=False)["input_ids"]
        plain_ids=tok(row["prompt"]+row["completion"]+tok.eos_token,add_special_tokens=False)["input_ids"]
        p=tok(row["prompt"],add_special_tokens=True)["input_ids"]
        ids=tok(row["prompt"]+row["completion"]+tok.eos_token,add_special_tokens=True)["input_ids"]
        need(tok.bos_token_id==0 and p==[0]+plain_p and ids==[0]+plain_ids,"unexpected native special-token policy")
        need(ids[:len(p)]==p and len(ids)>len(p)+1 and ids[-1]==1 and 1 not in ids[:-1],"prefix/EOS")
        expected.append((ids,[-100]*len(p)+ids[len(p):]))
        print("EXPECTED",len(p),len(ids),flush=True)
    # Use the full tokenizer vocabulary but tiny random weights, not pretrained weights.
    size=len(tok)
    cfg=LlamaConfig(vocab_size=size,hidden_size=16,intermediate_size=32,
                    num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
                    max_position_embeddings=256,pad_token_id=1,eos_token_id=1,
                    tie_word_embeddings=True)
    torch.manual_seed(11)
    model=LlamaForCausalLM(cfg)
    with tempfile.TemporaryDirectory(prefix="xmodel-cpm-mask-") as d:
        args=SFTConfig(output_dir=d,max_steps=1,max_length=192,packing=False,
                       padding_free=False,completion_only_loss=True,assistant_only_loss=False,
                       eos_token=tok.eos_token,shuffle_dataset=False,use_cpu=True,
                       fp16=False,bf16=False,gradient_checkpointing=False,
                       per_device_train_batch_size=1,report_to=[],save_strategy="no",
                       eval_strategy="no",disable_tqdm=True,logging_steps=1)
        tr=SFTTrainer(model=model,args=args,train_dataset=Dataset.from_list(CASES),
                      processing_class=tok,peft_config=LoraConfig(r=2,lora_alpha=4,
                      target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
        need(len(tr.train_dataset)==len(expected),"row count")
        for row,(ids,labels) in zip(tr.train_dataset,expected,strict=True):
            need(list(row["input_ids"])==ids and list(row["labels"])==labels,"native label mismatch")
        batch=tr.data_collator([tr.train_dataset[i] for i in range(len(expected))])
        padding=0
        for i,(ids,labels) in enumerate(expected):
            n=len(ids)
            need(batch["input_ids"][i,:n].tolist()==ids,"collated ids")
            need(batch["labels"][i,:n].tolist()==labels,"collated labels")
            need(batch["labels"][i,n-1].item()==1,"actual EOS masked")
            need(all(v==-100 for v in batch["labels"][i,n:].tolist()),"pad label leak")
            need(all(v==1 for v in batch["attention_mask"][i,:n].tolist()),"valid attention masked")
            need(all(v==0 for v in batch["attention_mask"][i,n:].tolist()),"padding attention")
            padding+=batch["labels"].shape[1]-n
        need(padding>0,"no actual padding witness")
        print("NATIVE_PAD_EQ_EOS_PASS",json.dumps({"rows":len(expected),"pad_positions":padding,
              "active_eos":len(expected),"vocab":size}),flush=True)
    print("CPM_TOKENIZER_NATIVE_MASK_PASS_SCOPED",flush=True)

if __name__=="__main__":
    main()
