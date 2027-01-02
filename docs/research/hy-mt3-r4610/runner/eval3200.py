from plan import *
import os,uuid,time,math
code=C/'r48-r49-v1/code-r5-af583a4'
sys.path.insert(0,str(code))
verify(code/'modeling.py','9ca21f9d638222768105f2d425ac65cc2f73338fc9dae8b0298b8ec1ac892b2e')
import modeling as m
verify(m.DEV900_PATH,'f415a0fb41ff70909d48c172c69b7b171139bec173e91fcefe1e9b06d5323614')
verify(m.BUDGETS_PATH,'51d137e2451777122924f21a101b69b4a38b923d0ba32369d0e8069e4e008f6c')
verify(L,'ed1b6bca890364f505855c3a6a63b516a1889e6c3483ce6fef720e133a2fc0a9')
def lease(label,args):
 while True:
  cmd=[L,'run','--holder','mt45','--project','mt-pruning-platform','--batch','R4610-'+label,'--kind','gpu','--max-minutes','175','--unit','mtstudio-job-'+uuid.uuid4().hex[:12],'--','/usr/bin/env','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','TOKENIZERS_PARALLELISM=false','OMP_NUM_THREADS=2',sys.executable,'-Bu',*args]
  ret=subprocess.run(cmd)
  if ret.returncode==75:time.sleep(30);continue
  ret.check_returncode();return
def decode(n,k):
 j=ROOT/'continuation'/n;d=j/'pilot';out=d/'out';s=out/f'step-{k}';z=ROOT/'dev'/str(k)/n
 p=read(d/'plan.json');b=read(s/'binding.json')
 assert b['step']==k and b['plan']==digest(d/'plan.json')
 for f,key in [('rows.safetensors','rows'),('adapter_model.safetensors','weights'),('adapter_config.json','config')]:verify(s/f,b[key])
 verify(j/'tokenizer.json',read(j/'summary.json')['expanded'])
 v=z/'pilot/out';v.mkdir(parents=True,exist_ok=True)
 for f in ['tokenizer.json','tokenizer_config.json','config.json','special_tokens_map.json','chat_template.jinja']:
  if not (z/f).exists():(z/f).symlink_to(j/f)
  assert (z/f).resolve()==(j/f).resolve()
 for dest,src in [(v/'adapter',s),(v/'rows.safetensors',s/'rows.safetensors')]:
  if not dest.exists():dest.symlink_to(src)
  assert dest.resolve()==src.resolve()
 arm=p['experiment']['parent'].lower()
 assert arm==('q04' if n in ('G01','G03') else 'q07')
 m.Q04_DIR=m.Q07_DIR=z
 tok,model,_=m.load_arm(arm)
 rows=m.load_dev900()
 data=m.generate_rows(arm,tok,model,rows,batch_size=16,log=print)
 assert len(data)==len({x['id'] for x in data})==900
 tmp=z/'inputs.tmp';tmp.write_text(''.join(json.dumps(dict(x,family=x['semantic_family'],arm=n,step=k),ensure_ascii=False)+'\n' for x in data));tmp.replace(z/'inputs.jsonl')
 save(z/'identity.json',dict(binding=b,inputs=digest(z/'inputs.jsonl'),dev=digest(m.DEV900_PATH),budget=digest(m.BUDGETS_PATH),modeling=digest(code/'modeling.py')))
if __name__=='__main__':
 mode,n,k=sys.argv[1:];k=int(k)
 if mode=='decode':decode(n,k)
 elif mode=='lease':lease(n+'E'+str(k),[ROOT/'eval10.py','decode',n,str(k)])
 else:raise ValueError(mode)

