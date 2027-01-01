import torch, json, os, time
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
torch.manual_seed(47)
path=os.path.expanduser('~/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b')
t=AutoTokenizer.from_pretrained(path,local_files_only=True)
def ids(s,hint=False):
    prompt=('参考下面的翻译：\n'+''.join(u+' 翻译成 '+v+'\n' for u,v in terms if u in s) if hint and any(u in s for u,v in terms) else '')+'将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'+s
    return t.encode(t.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True).eval().requires_grad_(False)
layers=m.model.layers
versions=[p._version for p in m.parameters()]

torch.set_grad_enabled(False)

from safetensors.torch import save_file,load_file
import re
def batch(seqs):
    w=max(map(len,seqs))
    return torch.tensor([[m.config.pad_token_id]*(w-len(s))+s for s in seqs]),torch.tensor([[0]*(w-len(s))+[1]*len(s) for s in seqs])

terms=[('ကျပ်','缅元'),('ဘတ်','泰铢'),('ဒေါ်လာ','美元'),('ယွမ်','人民币'),('ယူရို','欧元'),('ရူပီး','卢比'),('ယန်း','日元'),('ရူဘယ်','卢布'),('ကီလိုဂရမ်','千克'),('မီတာ','米'),('လီတာ','升'),('ကီလိုမီတာ','公里'),('မိနစ်','分钟'),('နာရီ','小时'),('ရက်','天'),('နှစ်','年')]
def num(a):return ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
def src(i,n):return num(n)+' '+terms[i][0]
def prefix(i,n,hint=False):
    s=src(i,n)
    if not hint:return ids(s)
    u,v=terms[i]
    prompt='参考下面的翻译：\n'+u+' 翻译成 '+v+'\n将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'+s
    return t.encode(t.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
def enc(s):return t.encode(s,add_special_tokens=False)
controls=[('၅ ယောက်','5'),('၂၅ လ','25'),('၈၀၀ စက္ကန့်','800'),('၅ ပေ','5'),('၅ မိုင်','5'),('၂၅ စင်တီမီတာ','25'),('ကျွန်တော် မသိပါဘူး။','我'),('သူ လာမယ်။','他')]
train=[(i,n) for n in (5,25,800) for i in range(16)]
def run(seqs):
    x,mask=batch(seqs)
    pos=mask.cumsum(-1).sub(1).clamp(min=0)
    return m.model(x,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state

