import argparse,collections,gc,math,pathlib,shutil,tempfile,time
from mt7b_common import *
LIMIT=8550
TOTAL_LIMIT=2*LIMIT
def load_model(torch,adapter=None):
 from transformers import AutoModelForCausalLM,BitsAndBytesConfig
 from peft import LoraConfig,PeftModel,get_peft_model,prepare_model_for_kbit_training
 import bitsandbytes as bnb
 cfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
 m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False,dtype=torch.float16,device_map={'':0},quantization_config=cfg)
 n=sum(isinstance(x,bnb.nn.Linear4bit) for x in m.modules())
 if not getattr(m,'is_loaded_in_4bit',False) or n==0:raise ValueError('no 4-bit layers')
 m.config.use_cache=False
 m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
 targets=['q_proj','k_proj','v_proj','o_proj']
 if not set(targets)<={n.rsplit('.',1)[-1] for n,_ in m.named_modules()}:raise ValueError('missing target modules')
 if adapter:m=PeftModel.from_pretrained(m,str(adapter),is_trainable=True)
 else:m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',target_modules=targets))
 for p in m.parameters():
  if p.requires_grad:p.data=p.data.float()
 params=[p for p in m.parameters() if p.requires_grad]
 if not params:raise ValueError('no trainable parameters')
 opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
 scaler=torch.amp.GradScaler('cuda',init_scale=32)
 m.train()
 event('model_loaded',linear4bit=n,trainable=sum(p.numel() for p in params),allocated_mib=torch.cuda.memory_allocated()>>20)
 return m,opt,scaler
def loss_for(torch,m,row):
 import torch.nn.functional as F
 p,t=row['prompt'],row['response']
 if not p or not t or len(p)+len(t)>1024:raise ValueError('invalid token row')
 x=torch.tensor([p+t],dtype=torch.long,device='cuda')
 y=torch.tensor(t,dtype=torch.long,device='cuda')
 with torch.autocast('cuda',dtype=torch.float16):
  logits=m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
  return F.cross_entropy(logits[0,len(p)-1:len(p)-1+len(t),:].float(),y)
def update(torch,m,opt,scaler,rows,lr):
 params=[p for p in m.parameters() if p.requires_grad]
 for attempt in range(4):
  opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g['lr']=lr
  loss_sum=0.
  for row in rows:
   loss=loss_for(torch,m,row)/len(rows)
   if not torch.isfinite(loss):raise ValueError('non-finite loss')
   loss_sum+=float(loss.detach());scaler.scale(loss).backward()
   del loss
  scaler.unscale_(opt)
  norm=torch.nn.utils.clip_grad_norm_(params,1.)
  if torch.isfinite(norm) and float(norm)>0:
   scaler.step(opt);scaler.update()
   return loss_sum,float(norm)
  scale=scaler.get_scale()
  if scale<=1:raise ValueError('non-finite or zero gradients at minimum scale')
  scaler.update(new_scale=max(1.,scale/2))
  event('gradient_retry',attempt=attempt+1,scale=scale)
 raise ValueError('repeated gradient overflow')
def ck_save(torch,m,opt,scaler,step,stage,identity,counts):
 root=P/'checkpoints';root.mkdir(exist_ok=True)
 name='step-%06d'%step;dest=root/name
 if dest.exists():
  c=verify_ck(dest,identity)
  if c['step']!=step:raise ValueError('existing checkpoint mismatch')
  write(P/'latest.json',dict(checkpoint=name,step=step),False)
  return name
 tmp=pathlib.Path(tempfile.mkdtemp(prefix='.checkpoint-',dir=root))
 try:
  m.save_pretrained(tmp/'adapter',safe_serialization=True)
  names=[n for n,p in m.named_parameters() if p.requires_grad]
  torch.save(dict(optimizer=opt.state_dict(),scaler=scaler.state_dict(),names=names,step=step,
   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp/'resume.pt')
  files={str(f.relative_to(tmp)):sha(f) for f in tmp.rglob('*') if f.is_file()}
  write(tmp/'receipt.json',dict(schema='mt7b-qlora-checkpoint-v1',stage=stage,step=step,identity=identity,
   adapter_hash=adapter_hash(m),counts=counts,files=files))
  tmp.rename(dest)
 except BaseException:
  shutil.rmtree(tmp,ignore_errors=True);raise
 write(P/'latest.json',dict(checkpoint=name,step=step),False)
 event('checkpoint',step=step,checkpoint=name)
 return name
def verify_ck(d,identity):
 c=read(d/'receipt.json')
 if c['identity']!=identity:raise ValueError('checkpoint identity mismatch')
 for n,h in c['files'].items():
  if sha(d/n)!=h:raise ValueError('checkpoint file changed: '+n)
 return c
def model_identity():
 ident=read(ROOT/'docs/research/r39-specialization/results/P01/identity.json')['models']['hy-mt3-7b']
 for n,v in ident['weights'].items():
  if (MODEL/n).stat().st_size!=v['bytes'] or sha(MODEL/n)!=v['sha256']:raise ValueError('7B weight mismatch '+n)
 return ident['revision']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',type=int,choices=(1,2),required=True);a=ap.parse_args()
 pm=prepared();done=P/('stage%d.done.json'%a.stage)
 if done.exists():event('stage_already_done',stage=a.stage);return
 if a.stage==2 and not (P/'stage1.done.json').exists():raise ValueError('stage 1 missing')
 import torch
 if not torch.cuda.is_available():raise ValueError('CUDA unavailable')
 torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.cuda.reset_peak_memory_stats()
 revision=model_identity()
 identity=dict(code_sha256=sha(P/'code_manifest.json'),prepared_sha256=sha(P/'prepared/manifest.json'),model_revision=revision)
 schedule=read(P/'prepared/schedule.json')
 rows={}
 with (P/'prepared/train.jsonl').open() as f:
  for l in f:
   r=json.loads(l);rows[r['id']]=r
 if len(rows)!=pm['usable'] or len(schedule)!=pm['steps']:raise ValueError('schedule mismatch')
 for batch in schedule:
  if len(batch)!=8 or collections.Counter(rows[i]['direction'] for i in batch)!={'my-zh':4,'zh-my':4}:raise ValueError('unbalanced schedule')
 input_counts=[sum(len(rows[i]['prompt'])+len(rows[i]['response']) for i in b) for b in schedule]
 output_counts=[sum(len(rows[i]['response']) for i in b) for b in schedule]
 dev=read(P/'prepared/dev_nll.json')
 startfile=P/('stage%d.start.json'%a.stage)
 if not startfile.exists():write(startfile,dict(start_unix=time.time(),budget_seconds=LIMIT,identity=identity))
 start=read(startfile)
 if start['identity']!=identity:raise ValueError('stage identity changed')
 deadline=start['start_unix']+LIMIT
 previous=read(P/'stage1.done.json')['elapsed_seconds'] if a.stage==2 else 0
 latest=read(P/'latest.json') if (P/'latest.json').exists() else None
 if latest:
  name=latest['checkpoint']
  if not __import__('re').fullmatch(r'step-\d{6}',name):raise ValueError('invalid checkpoint name')
  c=verify_ck(P/'checkpoints'/name,identity);step=c['step']
  m,opt,scaler=load_model(torch,P/'checkpoints'/name/'adapter')
  if adapter_hash(m)!=c['adapter_hash']:raise ValueError('adapter restore mismatch')
  state=torch.load(P/'checkpoints'/name/'resume.pt',map_location='cpu',weights_only=True)
  if state['step']!=step or state['names']!=[n for n,p in m.named_parameters() if p.requires_grad]:raise ValueError('optimizer parameter mismatch')
  opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
  torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng']);del state
  event('resumed',stage=a.stage,step=step)
 else:
  if a.stage!=1:raise ValueError('no checkpoint to resume')
  step=0;m,opt,scaler=load_model(torch)
 def counts(s):
  return dict(steps=s,draws=s*8,unique=len({i for b in schedule[:s] for i in b}),
              input_tokens=sum(input_counts[:s]),supervised_tokens=sum(output_counts[:s]))
 saved=step;lastsave=time.time();lastlog=0;train_start=time.monotonic()
 event('stage_start',stage=a.stage,step=step,total=len(schedule),deadline_unix=deadline)
 m.train()
 while step<len(schedule) and time.time()<deadline-90:
  elapsed=previous+max(0,time.time()-start['start_unix'])
  progress=min(1.,max(step/len(schedule),elapsed/TOTAL_LIMIT))
  lr=5e-5*(max(0.01,progress/0.05) if progress<0.05 else 0.1+0.9*(1+math.cos(math.pi*(progress-0.05)/0.95))/2)
  loss,norm=update(torch,m,opt,scaler,[rows[i] for i in schedule[step]],lr)
  step+=1
  now=time.time()
  if now-lastlog>=30 or step==len(schedule):
   cc=counts(step)
   write(P/'progress.json',dict(stage=a.stage,**cc,total_steps=len(schedule),stage_elapsed_seconds=round(now-start['start_unix'],1),
    lr=lr,loss=round(loss,5),grad_norm=round(norm,5),peak_mib=torch.cuda.max_memory_allocated()>>20),False)
   event('progress',stage=a.stage,step=step,loss=round(loss,5),lr=lr)
   lastlog=now
  if now-lastsave>=900:
   ck_save(torch,m,opt,scaler,step,a.stage,identity,counts(step));saved=step;lastsave=now
 if step==0:raise ValueError('no training steps completed within stage budget')
 name=ck_save(torch,m,opt,scaler,step,a.stage,identity,counts(step))
 elapsed=min(LIMIT,max(0,time.time()-start['start_unix']))
 m.eval();scores=[]
 with torch.inference_mode():
  for row in dev:
   v=float(loss_for(torch,m,row))
   if not math.isfinite(v):raise ValueError('non-finite dev loss')
   scores.append((row['direction'],v))
 per={d:sum(v for k,v in scores if k==d)/sum(k==d for k,v in scores) for d in ('my-zh','zh-my')}
 result=dict(stage=a.stage,checkpoint=name,step=step,epoch_complete=step==len(schedule),elapsed_seconds=round(elapsed,1),
             dev_nll=sum(per.values())/2,dev_nll_by_direction=per,dev_rows=len(scores),counts=counts(step),
             peak_allocated_mib=torch.cuda.max_memory_allocated()>>20,identity=identity)
 write(done,result);event('stage_complete',**result)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  event('train_failed',error_type=type(e).__name__,message=str(e)[:1000]);raise
