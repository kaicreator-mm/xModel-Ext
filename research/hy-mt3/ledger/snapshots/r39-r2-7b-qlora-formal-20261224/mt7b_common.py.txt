import hashlib,json,os,pathlib,sys
P=pathlib.Path(__file__).resolve().parent
Q=pathlib.Path('/home/cc/.cache/mt-pruning/r39-r2-v25-queue-20261223')
ROOT=pathlib.Path('/home/cc/worktrees/mt-pruning-r39r2-v25-recovery')
MODEL=pathlib.Path('/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-7b')
PILOT=pathlib.Path('/home/cc/.cache/mt-pruning/r39-r2-7b-qlora-pilot-20261224')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(ROOT))
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,obj,exclusive=True):
 p=pathlib.Path(p)
 if exclusive:
  with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 else:
  tmp=p.with_name(p.name+'.tmp')
  with tmp.open('w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
def event(kind,**kw):
 import time
 item=dict(time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),event=kind,**kw)
 with (P/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
 print(json.dumps(item,ensure_ascii=False,allow_nan=False),flush=True)
def encode(tok,src,target,direction):
 from mtpruning.corpus import build_prompt
 a,b=direction.split('-')
 msgs=[dict(role='user',content=build_prompt(a,b,src)[0])]
 def render(m,g):
  x=tok.apply_chat_template(m,add_generation_prompt=g,tokenize=True)
  return x if isinstance(x,list) else x['input_ids']
 prompt=render(msgs,True);full=render(msgs+[dict(role='assistant',content=target)],False)
 if full[:len(prompt)]!=prompt or not prompt or len(full)<=len(prompt):raise ValueError('invalid chat template')
 response=full[len(prompt):]
 if tok.eos_token_id in response:response=response[:response.index(tok.eos_token_id)+1]
 if not response:raise ValueError('empty response')
 return prompt,response
def adapter_hash(model):
 from peft import get_peft_model_state_dict
 h=hashlib.sha256()
 for k,v in sorted(get_peft_model_state_dict(model).items()):
  h.update(k.encode());h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def verify_code():
 m=read(P/'code_manifest.json')
 for n,h in m['files'].items():
  if sha(P/n)!=h:raise ValueError('code changed: '+n)
 return sha(P/'code_manifest.json')
def prepared():
 verify_code()
 m=read(P/'prepared/manifest.json')
 for n,h in m['files'].items():
  if sha(P/'prepared'/n)!=h:raise ValueError('prepared file changed: '+n)
 if m['tokenizer_sha256']!=sha(MODEL/'tokenizer.json'):raise ValueError('tokenizer changed')
 return m
