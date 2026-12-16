import json,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
torch.set_num_threads(1)
root=Path(sys.argv[1]);root.mkdir()
for role,word in (("teacher",4),("student",3)):
 folder=root/role;folder.mkdir()
 raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4,":":5},unk_token="[UNK]"));raw.pre_tokenizer=Whitespace()
 tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
 model=GPT2LMHeadModel(GPT2Config(vocab_size=6,n_positions=128,n_embd=16,n_layer=1,n_head=2,bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu()
 with torch.no_grad():
  for param in model.parameters():param.zero_()
  model.transformer.ln_f.weight.fill_(1)
  for i in range(6):model.transformer.wte.weight[i,i]=1
  model.lm_head.weight[word,5]=5
  model.lm_head.weight[2,word]=5
 model.save_pretrained(folder,safe_serialization=True);tok.save_pretrained(folder)
rows=[dict(id=d,group="pair",role="DEV_SELECTION",direction=d,source=s,target=t,origin="original_synthetic_candidate",exposure="EXPOSED_CANDIDATE",qualification="PREPARATION_ONLY") for d,s,t in [("zh-my","hello","world"),("my-zh","world","hello")]]
(root/"dev.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
