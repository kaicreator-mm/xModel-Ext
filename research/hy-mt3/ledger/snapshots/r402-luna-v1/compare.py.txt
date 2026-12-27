from plan import *
import numpy as np
from sacrebleu.metrics import CHRF
def compare(a,b):
 metric=CHRF(word_order=2)
 def get(d):
  rows=lines(d/'inputs.jsonl');scores=lines(d/'scores/scores.jsonl')
  for r,v in zip(rows,scores,strict=True):
   check(r['id']==v['id'] and np.isfinite(v['comet']),'score alignment')
   r['comet']=v['comet']
  return rows
 x,y=get(a),get(b);out={};diff=[]
 for i,j in zip(x,y,strict=True):
  check(all(i[k]==j[k] for k in ['id','direction','family','source','reference']),'unpaired')
  diff.append(dict(id=i['id'],direction=i['direction'],domain=i['domain'],delta=i['comet']-j['comet'],capped=i['capped']))
 for d in DIRS:
  u,v=[[i for i in z if i['direction']==d] for z in (x,y)]
  fam=sorted({i['family'] for i in u});n=len(fam)
  group=[fam.index(i['family']) for i in u]
  w=np.random.default_rng(402).multinomial(n,[1/n]*n,3000)
  def stats(rows):
   st=np.array(metric._extract_corpus_statistics([i['translation'] for i in rows],[[i['reference'] for i in rows]]))
   g=np.zeros((n,st.shape[1]),dtype=np.int64);np.add.at(g,group,st)
   cs=np.bincount(group,weights=[i['comet'] for i in rows])
   score=lambda s:metric._compute_score_from_stats(s.tolist()).score
   return dict(chrfpp=score(g.sum(0)),comet=cs.sum()/len(rows),caps=sum(i['capped'] for i in rows)),np.array([score(t) for t in w@g]),w@cs/(w@np.bincount(group))
  m,p,q=stats(u);l,r,s=stats(v)
  out[d]=dict(rows=len(u),families=n,candidate=m,control=l,chrfpp95=np.quantile(p-r,[.025,.975]).tolist(),comet95=np.quantile(q-s,[.025,.975]).tolist(),wins=int(sum(i['comet']>j['comet'] for i,j in zip(u,v))))
 save(a/('vs-'+b.name+'.json'),dict(metrics=out,scope='exploratory Dev only',candidate=digest(a/'inputs.jsonl'),control=digest(b/'inputs.jsonl'),review=sorted(diff,key=lambda i:i['delta'])))
 print(json.dumps(out))
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
