from eval10 import *
import fcntl
lk=open(ROOT/'gpu.lock','a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
k=int(sys.argv[1]);jobs=[]
for n in ('G01','G02','G03','G04'):
 z=ROOT/'dev'/str(k)/n
 if k==800 and n=='G01':
  while subprocess.run(['systemctl','--user','is-active','--quiet','mt4610-e01']).returncode==0:time.sleep(4)
 if not (z/'identity.json').exists():lease(n+'E'+str(k),[ROOT/'eval3200.py','decode',n,str(k)])
 verify(z/'inputs.jsonl',read(z/'identity.json')['inputs'])
 if not (z/'metrics.json').exists():
  if len(jobs)>=2:jobs.pop(0).wait()
  jobs.append(subprocess.Popen([sys.executable,'-Bu',ROOT/'score10.py',n,str(k)],stdout=open(z/'score.log','a'),stderr=subprocess.STDOUT))
for j in jobs:j.wait()
assert all((ROOT/'dev'/str(k)/n/'metrics.json').exists() for n in ('G01','G02','G03','G04'))

