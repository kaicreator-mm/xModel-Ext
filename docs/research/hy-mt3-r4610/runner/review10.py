from eval10 import *
import numpy as np
import common
verify(code/'common.py','86e0ff67f551d3f0077b0b335ca3c2780bb9f5af791d57c99b47b8314932e357')
k=int(sys.argv[1]);root=ROOT/'dev'/str(k)
ref=C/'r48-r49-v1/tasks/R48G01/attempt-2'
scores={x['id']:x for x in lines(next((ref/'scores_work').glob('comet_*/scores.jsonl')))}
panel=m.load_dev900()
arms={}
def pair(rows,sc):
 assert len(rows)==900
 data={}
 for t,x in zip(panel,rows,strict=True):
  assert all(x[key]==t[key] for key in ['id','source','reference','direction','semantic_family'])
  v=sc[x['id']]
  assert all(math.isfinite(v[z]) for z in ['comet','chrfpp'])
  x.update({z:0 if x['capped'] else v[z] for z in ['comet','chrfpp']})
  x['flag']=common.critical_error(x['reference'],x['translation'],x['direction'],x['capped'])['critical']
  data[x['id']]=x
 assert len(data)==900
 return data
base=lines(ref/'baseline.jsonl')
for a in ('q04','q07','q05'):
 rows=[x for x in base if x['arm']==a]
 arms[a]=pair(rows,{x['id']:scores[a+'|'+x['id']] for x in rows})
summary={}
for n in ['G01','G02','G03','G04']:
 z=root/n;v=read(z/'metrics.json')
 verify(z/'inputs.jsonl',v['inputs']);verify(z/'scores/scores.jsonl',v['scores'])
 arms[n]=pair(lines(z/'inputs.jsonl'),{x['id']:x for x in lines(z/'scores/scores.jsonl')})
 summary[n]=v['metrics']
diff={}
for a,b in [('G01','G03'),('G02','G04'),('G01','G02'),('G03','G04'),('G01','q04'),('G02','q07'),('G03','q04'),('G04','q07'),('G01','q07'),('G01','q05')]:
 for d in DIRS:
  ids=[x['id'] for x in panel if x['direction']==d]
  assert len({arms[a][i]['semantic_family'] for i in ids})==len(ids)==450
  rec={}
  for t in ['comet','chrfpp']:
   delta=np.array([arms[a][i][t]-arms[b][i][t] for i in ids])
   boot=np.random.default_rng(47).choice(delta,(3000,len(ids))).mean(axis=1)
   rec[t]=dict(delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
  rec['new_flags']=sum(arms[a][i]['flag'] and not arms[b][i]['flag'] for i in ids)
  rec['fixed_flags']=sum(arms[b][i]['flag'] and not arms[a][i]['flag'] for i in ids)
  diff[a+'-'+b+'_'+d]=rec
report=dict(step=k,metrics=summary,paired=diff,scope='Dev900 only; sentence chrF++ mean; capped zero; flags require review',release=False,baseline_sha=digest(ref/'baseline.jsonl'))
save(root/'review.json',report)
print(k,summary,flush=True)

