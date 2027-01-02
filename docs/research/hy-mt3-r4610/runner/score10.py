from eval10 import *
import statistics
def score(n,k):
 z=ROOT/'dev'/str(k)/n;inp=z/'inputs.jsonl'
 verify(inp,read(z/'identity.json')['inputs'])
 data=lines(inp);assert len(data)==900
 verify(COM/'evaluate.py','9080bce58663e5c3e3ee29c71c8234060986ccbe040e26809ba572bc2022591b')
 if not (z/'scores').exists():
  tmp=z/('temp-'+uuid.uuid4().hex)
  env=dict(os.environ,HF_HOME=str(COM/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
  subprocess.run([CP,COM/'evaluate.py','--input',inp,'--output',tmp,'--device','cpu','--batch-size','8'],env=env,check=True)
  tmp.rename(z/'scores')
 sc=lines(z/'scores/scores.jsonl')
 sys.path.insert(0,str(code))
 import common
 for a,b in zip(data,sc,strict=True):
  assert a['id']==b['id'] and all(math.isfinite(b[t]) for t in ['comet','chrfpp'])
  a.update(b)
 metrics={}
 for direction in DIRS:
  x=[a for a in data if a['direction']==direction];assert len(x)==450
  metrics[direction]={t:statistics.mean(a[t] if not a['capped'] else 0 for a in x) for t in ['comet','chrfpp']}
  metrics[direction].update(capped=sum(a['capped'] for a in x),replacement=sum('�' in a['translation'] for a in x),generated=sum(a['generated'] for a in x),new_ids=sum(a['new_ids'] for a in x),flags=sum(common.critical_error(a['reference'],a['translation'],direction,a['capped'])['critical'] for a in x))
 save(z/'metrics.json',dict(task=n,step=k,metrics=metrics,inputs=digest(inp),scores=digest(z/'scores/scores.jsonl')))
 print(n,k,metrics,flush=True)
if __name__=='__main__':score(sys.argv[1],int(sys.argv[2]))

