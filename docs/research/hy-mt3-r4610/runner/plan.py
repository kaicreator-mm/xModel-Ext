import json,random,hashlib,unicodedata,sys,subprocess,shutil,tempfile
from pathlib import Path
from train import digest,MODEL_SHA
ROOT=Path(__file__).resolve().parent
C=Path.home()/'.cache/mt-pruning'
Q=C/'r39-r2-v25-queue-20261223'
F=Q/'recovery/plans/f-longer'
PRE=Q/'prepared'
M=C/'r39-r1-hf/hy-mt3-1.8b'
ARM='reviewed_augmented'
L=C/'hij-18b-20261224/lease-idle-baseline.sh'
COM=C/'comet-eval-v1'
CP=Path.home()/'venvs/mt-comet-eval-v1/bin/python'
SRC=Path.home()/'worktrees/mt-pruning-r39r2-v25-recovery/scripts/r39_r2_admission'
DIRS=('my-zh','zh-my')
def read(p):return json.loads(p.read_text())
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
def save(p,r):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def check(v,m):
 if not v: raise ValueError(str(m))
def verify(p,h):check(digest(p)==h,p)
def preflight():
 for p,h in {
 F/'plan.json':'0f7ff853c7c51ca184592a964d4067e8c3155774cc167d9008ab86ee722cbe94',
 F/(ARM+'.json'):'863694b24933c05eee3e6a1288e9aab7360e22ac5af0263ef1877d0c93a942d6',
 PRE/'fit_tokens.jsonl':'bfce63d510bd825170ac1412cd5240cb8f14c6a1a4eba1db34ce6b283172adfa',
 PRE/'summary.json':'0f8f2db342077e85731070968d473a431ce80e6d79dcb9453cfd52b4aba13ff0',
 PRE/'panel.jsonl':'c3557b4f7fdbc7e90b77604ccabce573e4416b9a49f972d8cf0eeb0462100531',
 ROOT/'mobile-dev.jsonl':'c4de63043bf7d0a1e69139cc3e01bd9ea71faa6cd89de04b1e9066517988247f',
 L:'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9',
 COM/'evaluate.py':'9080bce58663e5c3e3ee29c71c8234060986ccbe040e26809ba572bc2022591b',
 M/'tokenizer.json':read(PRE/'summary.json')['tokenizer_sha256']}.items():verify(p,h)
 for p in [CP,SRC/'fresh_dev_eval.py',M/'model.safetensors']:check(p.is_file(),p)
def norm(x):return ''.join(c for c in unicodedata.normalize('NFKC',x).casefold() if c.isalnum() or unicodedata.category(c).startswith('M'))
def admitted(folder):
 f=folder/'fit.jsonl';a=read(folder/'admission.json')
 for k in ['training_admitted','external_accepted','historical_checked','dev_disjoint','test_fingerprints_disjoint','family_disjoint']:
  check(a[k] is True,k)
 verify(f,a['sha256']);verify(folder/'review.md',a['review_sha256'])
 check((folder/'review.md').stat().st_size>0,'review')
 return lines(f)
def extra(folder,prep,old):
 from transformers import AutoTokenizer
 sys.path.insert(0,str(SRC.parents[1]))
 from mtpruning.corpus import build_prompt
 chosen=set(read(ROOT/'selected.json'));rs=[r for r in admitted(folder) if r['id'] in chosen];check(len(rs)==len(chosen),'selection');tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
 block=set();seen=set();ids={r['id'] for r in old};families=set()
 for p in (PRE/'panel.jsonl',ROOT/'mobile-dev.jsonl'):
  for r in lines(p):
   families.add(r['semantic_family'])
   for k in ['source','reference']:block.add(norm(r[k]))
 new=[]
 for r in rs:
  d=r['direction'];i=r['id']
  check(r['split']=='fit' and d in DIRS and i not in ids and r['family'] and r['family'] not in families and r['training_admitted'] is True,i)
  ids.add(i)
  s,t=r['source'],r['reference'];pair=(d,norm(s),norm(t))
  check(all(pair) and pair not in seen and not block.intersection(pair[1:]),i);seen.add(pair)
  x=tok.apply_chat_template([dict(role='user',content=build_prompt(*d.split('-'),s)[0])],tokenize=True,add_generation_prompt=True)
  if not isinstance(x,list):x=x['input_ids']
  y=tok.encode(t,add_special_tokens=False)
  check(0<len(y)<512 and len(x)+len(y)<1024 and tok.eos_token_id not in y,i)
  new.append(dict(id=i,direction=d,group=r['family'],split='fit',bucket='special',prompt_ids=x,response_ids=y+[tok.eos_token_id]))
 prep.mkdir()
 with (prep/'fit_tokens.jsonl').open('w') as f:
  for r in old+new:print(json.dumps(r),file=f)
 save(prep/'summary.json',dict(tokenizer_sha256=digest(M/'tokenizer.json'),admission=read(folder/'admission.json'),rows=len(old+new),files={'fit_tokens.jsonl':digest(prep/'fit_tokens.jsonl')}))
 return new
def schedule(old,n,new=None,mix=None):
 rng=random.Random(0)
 pools=[{d:sorted(r['id'] for r in pool if r['direction']==d) for d in DIRS} for pool in [old,new or []]]
 queues={};out=[];streams={(i,d):random.Random(i*10+DIRS.index(d)) for i in (0,1) for d in DIRS}
 if mix:check(len(mix)==2 and n%2==0 and all(0<=x<=100 for x in mix) and all(pools[1].values()),'mix')
 for step in range(n):
  b=[];k=step%(n//2) if mix else 0
  pct=mix[step//(n//2)] if mix else 0
  count=((k+1)*8*pct)//100-(k*8*pct)//100
  for d in DIRS:
   for j in range(8):
    idx=int(j<count);key=(idx,d)
    if not queues.get(key):
     queues[key]=pools[idx][d][:]
     (streams[key] if mix else rng).shuffle(queues[key])
    b.append(queues[key].pop())
  out.append(b)
 return out
def prepare(name):
 cfg=read(ROOT/'recipes.json')[name];n=cfg.get('steps',3200)
 jobs=ROOT/'jobs';jobs.mkdir(exist_ok=True);job=jobs/name
 if job.exists():
  check(read(job/'plan.json')['settings']==cfg,'recipe changed, new name required')
  return job
 p=read(F/'plan.json');old=lines(PRE/'fit_tokens.jsonl')
 tmp=Path(tempfile.mkdtemp(dir=jobs));prep=PRE;new=[]
 if 'mix' in cfg:
  prep=tmp/'prepared';new=extra(ROOT/'inputs'/cfg.get('pool','mobile'),prep,old)
 b=schedule(old,n,new,cfg.get('mix'))
 if not new:check(b[:3200]==read(F/(ARM+'.json'))[:n],'schedule changed')
 f=tmp/(ARM+'.json');f.write_text(json.dumps(b,separators=(',',':'))+'\n')
 if n==3200 and not new:verify(f,digest(F/f.name))
 r=p['recipe'];mlp=['gate_proj','up_proj','down_proj'];w=cfg.get('weight',.75)
 r.update(rank=32,alpha=64,layer_ranks=[32]*32,modules=r['modules']+mlp,only=None,clip=cfg.get('clip',1.),lr=cfg.get('lr',5e-5),direction_weights={'zh-my':w,'my-zh':round(1-w,2)})
 if 'mlp' in cfg:r['module_ranks']=dict.fromkeys(mlp,cfg['mlp'])
 p.update(steps=n,seed=cfg.get('seed',0),settings=cfg,snapshots=cfg.get('snapshots',[]),experiment={'name':name,'schedule_seed':0},
  arms={ARM:dict(schedule_sha256=digest(f),pool_rows=len(old)+len(new),scheduled_draws=n*16,used_draws=n*16)},
  planner_sha256=digest(Path(__file__)),trainer_sha256=digest(ROOT/'train.py'),checkpoint_sha256=digest(ROOT/'checkpoint.py'),
  tokens_sha256=digest(prep/'fit_tokens.jsonl'),prepared_summary_sha256=digest(prep/'summary.json'))
 save(tmp/'plan.json',p);tmp.rename(job);return job
def command(j):
 p=read(j/'plan.json');verify(ROOT/'plan.py',p['planner_sha256'])
 prep=ROOT/'prepared'
 folder=ROOT/'inbound/pools/train_zhmy_1p8b'
 admitted(folder);check(read(folder/'admission.json')==read(prep/'summary.json')['admission'],'changed admission')
 verify(ROOT/'prepare45.py',p['schedule_builder_sha256'])
 return [ROOT/'train.py','--prepared',prep,'--plan',j,'--model',M,'--output',j/'output','--arm',ARM]
