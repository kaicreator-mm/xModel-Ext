import os,sys,time,subprocess,uuid,fcntl
from pathlib import Path
import run
from plan import *
deadline=int(os.environ['R402_DEADLINE'])
def bounded_lease(name,args):
 while True:
  mins=min(175,(deadline-int(time.time())-120)//60)
  if mins<2:raise TimeoutError('budget exhausted')
  tag='hycompact-'+uuid.uuid4().hex[:12]
  cmd=[L,'run','--holder','mt40','--project','mt-pruning-platform','--batch',name,'--kind','gpu','--max-minutes',str(mins),'--unit',tag,'--','/usr/bin/env','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','HF_HOME='+str(COM/'hf'),'OMP_NUM_THREADS=2','TOKENIZERS_PARALLELISM=false',*args]
  print('LEASE',name,'minutes',mins,flush=True)
  p=subprocess.run(cmd)
  if p.returncode!=75:p.check_returncode();return
  time.sleep(60)
run.lease=bounded_lease
sys.argv=['run.py','--execute','mobile:j','pilot:7t','curve','legacy:curve@3200','legacy:curve','pilot:curve','lr2','legacy:lr2','pilot:lr2']
try:run.main()
except (TimeoutError,subprocess.CalledProcessError) as e:
 print('STOPPED with checkpoints retained',e,flush=True)
 sys.exit(1)
