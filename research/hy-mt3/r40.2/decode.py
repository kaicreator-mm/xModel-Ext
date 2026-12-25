from plan import *
import time,os
def decode(folder,panel,model,adapter):
 sys.path.insert(0,str(SRC))
 from fresh_dev_eval import hf
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from peft import PeftModel
 name='hy-mt3-7b' if model.startswith('7') else 'hy-mt3-1.8b'
 m=M.parent/name
 tok=AutoTokenizer.from_pretrained(m,local_files_only=True)
 rows=lines(folder/'panel.jsonl')
 prompts,budget,_=hf.prompts(tok,rows,name)
 check(budget=='973a3ade76a551e4d68e4a4faf41bd472ceb1ebaba0e8d85c1bf699fbf20ba98','budget drift')
 print('prompts',len(prompts),budget,flush=True)
 if panel=='dry':return
 torch.manual_seed(0)
 net=AutoModelForCausalLM.from_pretrained(m,local_files_only=True,dtype=torch.float16,device_map={'':0}).eval()
 if adapter!='-':net=PeftModel.from_pretrained(net,adapter).eval()
 eos=hf.as_list(net.generation_config.eos_token_id)
 pad=net.generation_config.pad_token_id or tok.pad_token_id or eos[0]
 start=time.monotonic()
 with torch.inference_mode():
  for i,(a,b) in enumerate(zip(rows,prompts,strict=True)):
   dest=folder/f'{i:04d}.json'
   if dest.exists():continue
   check(b['budget']>0 and b['key']==a['token_record_sha256'],'prompt mismatch')
   x=torch.tensor([b['prompt_ids']],device='cuda')
   t=time.monotonic()
   y=net.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=b['budget'],do_sample=False,num_beams=1,repetition_penalty=hf.REPEAT_PENALTY,pad_token_id=pad)
   ids=y[0,x.shape[1]:].tolist();txt=tok.decode(ids,skip_special_tokens=True)
   save(dest,dict(id=b['key'],source=a['source'],reference=a['reference'],direction=a['direction'],family=b['family'],domain=a.get('domain','legacy'),translation=txt,seconds=time.monotonic()-t,capped=ids[-1] not in eos and len(ids)>=b['budget']))
   if time.monotonic()-start>2400:break
if __name__=='__main__':decode(Path(sys.argv[1]),*sys.argv[2:])
