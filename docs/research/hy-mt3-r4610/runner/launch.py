from plan import *
import os,uuid,fcntl,time
lock=open(ROOT/'gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=C/'r469-v1'
verify(L,'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9')
N=8000
for name in sys.argv[1:]:
 assert name in ['G01','G02','G03','G04']
 mixed=name in ['G01','G02']
 q='Q04' if name in ['G01','G03'] else 'Q07'
 parent=old/q
 o=parent/'pilot/out'
 verify(o/'receipt.json',{'Q04':'819e21ef42edb0ab982bbbd0cc33614d372690bba0150e722a6c687c090e9805','Q07':'2905894cdcf82ba11ee9f900af5bced1f46831b446e36063816cbf9ef523357a'}[q])
 r=read(o/'receipt.json')
 for k,f in [('adapter',o/'adapter/adapter_model.safetensors'),('config',o/'adapter/adapter_config.json'),('rows',o/'rows.safetensors'),('plan',parent/'pilot/plan.json'),('tokens',parent/'fit_tokens.jsonl')]:verify(f,r[k+'_sha256'])
 j=ROOT/name;d=j/'pilot';out=d/'out'
 p=read(parent/'pilot/plan.json')
 for k in ['checkpoint','extra']:verify(ROOT/(k+'.py'),p[k+'_sha256'] if k=='checkpoint' else p[k])
 trainer='adapt.py' if q=='Q04' else 'control.py'
 verify(old/trainer,p['trainer_sha256'])
 verify(parent/'tokenizer.json',read(parent/'summary.json')['expanded'])
 if not (d/'plan.json').exists():
  assert not out.exists()
  d.mkdir(parents=True,exist_ok=True)
  for f in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','config.json','chat_template.jinja','summary.json','fit_tokens.jsonl','init.safetensors']:
   dst=j/f
   if dst.is_symlink():dst.unlink()
   dst.symlink_to(o/'rows.safetensors' if f=='init.safetensors' else ROOT/'approved'/q/f if mixed and f in ['summary.json','fit_tokens.jsonl'] else parent/f)
  code=(old/trainer).read_text().replace("a.prepared.parent.parent/'r45-data-v1/jobs/D00/output/adapter/adapter_model.safetensors'","Path(plan['parent_adapter'])").replace('D00 initial','Parent initial').replace('should_pause = (','should_pause = (step+1==800 or ')
  target=ROOT/trainer
  if target.exists():assert target.read_text()==code
  else:target.write_text(code)
  ids={k:[] for k in DIRS};fresh={k:[] for k in DIRS}
  for line in open(j/'fit_tokens.jsonl'):
   x=json.loads(line);(fresh if x['id'].startswith('v12:') else ids)[x['direction']].append(x['id'])
  assert sum(map(len,ids.values()))==58050
  def stream(a,seed):
   rng=random.Random(seed)
   while True:
    rng.shuffle(a);yield from a
  streams={k:stream(ids[k],k+'47') for k in DIRS}
  if mixed:
   report=read(ROOT/'approved/report.json')
   assert report['training_admitted'] and min(map(len,fresh.values()))>=4800
   verify(j/'fit_tokens.jsonl',report[q])
   for k in DIRS:random.Random(k+'new47').shuffle(fresh[k])
  batches=[]
  for i in range(N):
   b=[]
   for k in DIRS:
    v=[next(streams[k]) for _ in range(8)]
    if mixed:v[2:]=[fresh[k][(i*6+t)%len(fresh[k])] for t in range(6)]
    b+=v
   batches.append(b)
  f=d/(ARM+'.json');save(f,batches)
  p['recipe'].update(lr=1e-5,warmup_share=.03)
  p.update(experiment=dict(name=name,parent=q,inherit=True,extra=1024 if q=='Q04' else 0),source=q,seed=47,steps=N,joint_steps=N,snapshots=list(range(800,N,800)),parent_adapter=str(o/'adapter/adapter_model.safetensors'),d00=r['adapter_sha256'],init=r['rows_sha256'],inherit=True,row_lr=1e-5*p['multiplier'],trainer_sha256=digest(target),tokens_sha256=digest(j/'fit_tokens.jsonl'),prepared_summary_sha256=digest(j/'summary.json'),schedule_builder_sha256=digest(Path(__file__)),planner_sha256=digest(Path(__file__)),arms={ARM:dict(schedule_sha256=digest(f),pool_rows=58050+sum(map(len,fresh.values())),scheduled_draws=N*16,used_draws=N*16)})
  p['settings'].update(steps=N,seed=47);save(d/'plan.json',p)
 args=[sys.executable,'-Bu',ROOT/trainer,'--prepared',j,'--plan',d,'--model',M,'--arm',ARM,'--output',out]
 subprocess.run(args,check=True)
 if (out/'paused').exists() and (out/'paused').read_text()=='800':continue
 if out.exists():assert (out/'checkpoint.pt').exists()
 cmd=[L,'run','--holder','mt45','--project','mt-pruning-platform','--batch','R4610-'+name,'--kind','gpu','--max-minutes','175','--unit','mtstudio-job-'+uuid.uuid4().hex[:12],'--','/usr/bin/env','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','TOKENIZERS_PARALLELISM=false','OMP_NUM_THREADS=2',*args,'--execute']+(['--resume'] if out.exists() else [])
 while True:
  ret=subprocess.run(cmd)
  if ret.returncode!=75:ret.check_returncode();break
  time.sleep(30)
 assert (out/'paused').read_text()=='800'
