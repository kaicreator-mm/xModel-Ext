"""Stage 2: keep the original 800-step run immutable. Only move pause boundary."""
from eval10 import *
import fcntl,statistics
os.umask(0o077)
dst=ROOT/'continuation'
names=['G01','G02','G03','G04']
def prepare(n):
 import torch
 from safetensors.torch import load_file
 src=ROOT/n; parent=src/'pilot';o=parent/'out';s=o/'step-800'
 before=read(parent/'plan.json');b=read(s/'binding.json')
 assert b['step']==800 and b['plan']==digest(parent/'plan.json')
 for key,file in [('weights','adapter_model.safetensors'),('config','adapter_config.json'),('rows','rows.safetensors')]:verify(s/file,b[key])
 verify(parent/(ARM+'.json'),before['arms'][ARM]['schedule_sha256'])
 verify(src/'fit_tokens.jsonl',before['tokens_sha256'])
 verify(src/'tokenizer.json',read(src/'summary.json')['expanded'])
 assert before['steps']==8000 and (o/'paused').read_text()=='800'
 cp=o/'checkpoint.pt'
 state=torch.load(cp,map_location='cpu',weights_only=True)
 assert state['step']==800 and state['plan_sha256']==b['plan'] and state['optimizer']['state']
 saved=load_file(str(s/'adapter_model.safetensors'))
 extra=load_file(str(s/'rows.safetensors'))['rows']
 matched=set();nr=0
 for key,tensor in state['params'].items():
  key=key.replace('.default.weight','.weight')
  if key in saved:
   assert torch.equal(tensor,saved[key]);matched.add(key)
  else:
   assert key.endswith('.rows') and torch.equal(tensor,extra);nr+=1
 assert len(matched)==len(saved)==448 and nr==int(n in ['G01','G03'])
 log=lines(o/'steps.jsonl')
 assert len(log)==800 and all(x['step']==i and math.isfinite(x['loss']) for i,x in enumerate(log,1))
 trainer='adapt.py' if nr else 'control.py'
 verify(ROOT/trainer,before['trainer_sha256'])
 j=dst/n;d=j/'pilot';z=d/'out';z.mkdir(parents=True,exist_ok=True)
 for f in ['fit_tokens.jsonl','init.safetensors','summary.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','config.json','chat_template.jinja']:
  if not (j/f).exists():(j/f).symlink_to(src/f)
 for f in ['checkpoint.py','extra.py']:
  if not (dst/f).exists():shutil.copyfile(ROOT/f,dst/f)
 code0=(ROOT/trainer).read_text();assert code0.count('step+1==800 or')==1
 code1=code0.replace('step+1==800 or','step+1==3200 or')
 if not (dst/trainer).exists():(dst/trainer).write_text(code1)
 assert (dst/trainer).read_text()==code1
 plan=dict(before,trainer_sha256=digest(dst/trainer),resume_lineage=dict(parent_plan=b['plan'],checkpoint=digest(cp),pause_at=3200,previous_step=800))
 if (j/'ready.json').exists():
  assert read(d/'plan.json')==plan;return
 assert not (z/'checkpoint.pt').exists()
 shutil.copyfile(parent/(ARM+'.json'),d/(ARM+'.json'));save(d/'plan.json',plan)
 shutil.copyfile(o/'steps.jsonl',z/'steps.jsonl')
 state['plan_sha256']=digest(d/'plan.json')
 torch.save(state,z/'checkpoint.tmp');(z/'checkpoint.tmp').replace(z/'checkpoint.pt')
 save(j/'ready.json',dict(plan=state['plan_sha256'],checkpoint800=digest(z/'checkpoint.pt'),params=len(matched),new_rows=nr,trainer=trainer,source=plan['resume_lineage']))
 print('PREPARED',n,len(matched),nr,flush=True)
def train(n):
 j=dst/n;d=j/'pilot';o=d/'out';r=read(j/'ready.json')
 verify(d/'plan.json',r['plan'])
 args=[dst/r['trainer'],'--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',o,'--resume']
 subprocess.run([sys.executable,'-Bu',*args],check=True)
 while not (o/'step-3200/binding.json').exists() or not (o/'paused').exists() or (o/'paused').read_text()!='3200':
  assert shutil.disk_usage(dst).free>16*1024**3
  k=len(lines(o/'steps.jsonl'));assert 800<=k<=3200
  if k==800:verify(o/'checkpoint.pt',r['checkpoint800'])
  (o/'paused').unlink(missing_ok=True)
  save(dst/'status.json',dict(task=n,phase='train',from_step=k,target=3200,utc=time.time()))
  lease(n+'T3200',[*args,'--execute'])
  assert (o/'paused').exists() and int((o/'paused').read_text())>k
 log=lines(o/'steps.jsonl');assert len(log)==3200 and all(x['step']==i and math.isfinite(x['loss']) for i,x in enumerate(log,1))
 assert read(o/'step-3200/binding.json')['plan']==r['plan']
 save(j/'stage2.json',dict(steps=3200,checkpoint=digest(o/'checkpoint.pt'),log=digest(o/'steps.jsonl'),mean100=statistics.mean(x['loss'] for x in log[-100:])))
if __name__=='__main__':
 if sys.argv[1]=='prepare':
  for n in names:prepare(n)
 elif sys.argv[1]=='run':
  lock=open(ROOT/'gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
  for n in names:
   z=ROOT/'dev/800'/n
   verify(z/'inputs.jsonl',read(z/'identity.json')['inputs'])
   assert len(lines(z/'inputs.jsonl'))==900
   for x in lines(z/'inputs.jsonl'):assert x['translation'].strip()
  for n in names:train(n)
  save(dst/'status.json',dict(phase='train3200_done',utc=time.time()))
 else:raise ValueError(sys.argv)

