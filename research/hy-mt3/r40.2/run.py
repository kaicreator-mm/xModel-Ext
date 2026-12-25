from plan import *
import argparse,fcntl,time,uuid,os,math
PY=sys.executable
def lease(name,args):
 while True:
  tag='r402-'+uuid.uuid4().hex[:12]
  cmd=[L,'run','--holder','mt40','--project','mt-pruning-platform','--batch',name,'--kind','gpu','--max-minutes','175','--unit',tag,'--','/usr/bin/env','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','HF_HOME='+str(COM/'hf'),'OMP_NUM_THREADS=2','TOKENIZERS_PARALLELISM=false',*args]
  print(tag,name,flush=True)
  result=subprocess.run(cmd)
  if result.returncode!=75:result.check_returncode();return
  print('lease busy, retrying in 120s',flush=True);time.sleep(120)
def train(name,execute):
 j=prepare(name);p=read(j/'plan.json');cmd=command(j);out=j/'output'
 subprocess.run([PY,*cmd],check=True)
 if not execute:return
 while not (out/'receipt.json').exists():
  check(shutil.disk_usage(ROOT).free>5*1024**3,'disk space')
  more=[]
  if out.exists():
   check((out/'checkpoint.pt').exists(),'no checkpoint, preserve folder and use fresh job')
   more=['--resume']
  paused=out/'paused';paused.unlink(missing_ok=True)
  lease(name,[PY,*cmd,'--execute',*more])
  check(paused.exists() or (out/'receipt.json').exists(),'incomplete')
 r=read(out/'receipt.json')
 for key,path in [('plan',j/'plan.json'),('steps',out/'steps.jsonl'),('adapter',out/'adapter/adapter_model.safetensors'),('config',out/'adapter/adapter_config.json')]:verify(path,r[key+'_sha256'])
 logs=lines(out/'steps.jsonl')
 check(len(logs)==r['steps']==p['steps'] and all(i==v['step'] and all(math.isfinite(v[k]) for k in ['loss','lr','gradient_norm']) for i,v in enumerate(logs,1)),'invalid logs')
 save(j/'training.json',dict(receipt=r,last_loss=sum(l['loss'] for l in logs[-400:])/min(400,len(logs)),tokens=sum(l['supervised_tokens'] for l in logs),clip_rate=sum(l['gradient_norm']>1 for l in logs)/len(logs)))
def adapter(n):
 if n in ('base','7b'):return None
 if n in ('j','i','7t'):
  a=C/('r39-r2-7b-qlora-formal-20261224/best-adapter' if n=='7t' else 'hij-18b-20261224/'+n.upper()+'/train/adapter')
  h={'j':'dd1491c928e71dd6a4074639b48f4a7058c3a3c13e02bc63ba51f64fefd3f1d8','i':'5506929a8b86f1947ce0186d78842a7c9820610d0c1d559be5ac49bf0afbf0d4','7t':'7c29c0c6d6a89ab981086676b36db64d568bee75794cc4e9ba1c30625f91a1e1'}[n]
 else:
  k,_,step=n.partition('@');check(k in read(ROOT/'recipes.json'),n)
  j=ROOT/'jobs'/k;o=j/'output';p=read(j/'plan.json')
  if step:
   check(int(step) in p['snapshots'],n)
   a=o/('step-'+step);r=read(a/'binding.json');verify(j/'plan.json',r['plan']);h=r['weights'];verify(a/'adapter_config.json',r['config'])
  else:
   a=o/'adapter';r=read(o/'receipt.json');verify(j/'plan.json',r['plan_sha256']);h=r['adapter_sha256'];verify(a/'adapter_config.json',r['config_sha256'])
 verify(a/'adapter_model.safetensors',h);return a
def evaluate(panel,n):
 a=adapter(n);folder=ROOT/'eval'/panel/n;folder.mkdir(exist_ok=True,parents=True)
 src=PRE/'panel.jsonl' if panel=='legacy' else ROOT/'mobile-dev.jsonl'
 rows=lines(src)
 if panel=='pilot':
  rows=sorted(rows,key=lambda r:len(r['source']))
  rows=[v[i*len(v)//25] for d in DIRS for v in [[x for x in rows if x['direction']==d]] for i in range(25)]
 dest=folder/'panel.jsonl'
 data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 if dest.exists():check(dest.read_text()==data,'panel changed')
 else:dest.write_text(data)
 identity=dict(panel=digest(dest),model=n,adapter=digest(a/'adapter_model.safetensors') if a else None,config=digest(a/'adapter_config.json') if a else None,code=digest(ROOT/'decode.py'))
 if (folder/'identity.json').exists():check(identity==read(folder/'identity.json'),'evaluation changed')
 else:save(folder/'identity.json',identity)
 files=[folder/f'{i:04d}.json' for i in range(len(rows))]
 while True:
  count=sum(f.exists() for f in files)
  if count==len(rows):break
  lease('dev-'+panel,[PY,ROOT/'decode.py',folder,panel,n,a or '-'])
  check(sum(f.exists() for f in files)>count,'no progress')
 items=[read(f) for f in files]
 for x,y in zip(items,rows):check(x['id']==y['token_record_sha256'] and x['translation'].strip() and x['source']==y['source'] and x['reference']==y['reference'],'empty or mismatched translation')
 inp=folder/'inputs.jsonl';s=''.join(json.dumps(i,ensure_ascii=False)+'\n' for i in items)
 if inp.exists():check(inp.read_text()==s,'decoded data changed')
 else:inp.write_text(s)
 scores=folder/'scores'
 if not scores.exists():
  tmp=folder/('score-'+uuid.uuid4().hex[:8])
  lease('comet',[CP,COM/'evaluate.py','--input',inp,'--output',tmp,'--device','gpu','--batch-size','8'])
  check(len(lines(tmp/'scores.jsonl'))==len(rows),'score count');tmp.rename(scores)
 fact=dict(inputs=digest(inp),scores=digest(scores/'scores.jsonl'),metrics=read(scores/'summary.json'),release_ready=False)
 if (folder/'receipt.json').exists():check(fact==read(folder/'receipt.json'),'score drift')
 else:save(folder/'receipt.json',fact)
 print(panel,n,fact['metrics']['directions'],flush=True)
 return folder
def main():
 p=argparse.ArgumentParser()
 p.add_argument('tasks',nargs='+');p.add_argument('--execute',action='store_true')
 a=p.parse_args()
 with (ROOT/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  preflight()
  if a.execute:verify(M/'model.safetensors',MODEL_SHA)
  for task in a.tasks:
   print('START',task,flush=True)
   if ':' not in task:train(task,a.execute)
   else:
    panel,n,*ref=task.split(':');check(panel in ('pilot','mobile','legacy') and len(ref)<=1,task)
    if n.startswith('7'):verify(M.parent/'hy-mt3-7b/model.safetensors.index.json','2615f93095f7c171938910750def0d67c32d1bd92fbbe9dfcfecb9faa5e34392')
    if not a.execute:print('planned eval',task);continue
    b=evaluate(panel,ref[0] if ref else 'j')
    if n!=b.name:
     d=evaluate(panel,n)
     subprocess.run([CP,ROOT/'compare.py',d,b],check=True)
   print('DONE',task,flush=True)
if __name__=='__main__':main()
