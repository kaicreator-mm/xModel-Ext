from plan import *
from collections import Counter
import statistics,zipfile
def metrics(x):
 return {d:{t:round(v['candidate'][t],6) for t in ['comet','chrfpp','caps'] if t in v['candidate']} for d,v in x.get('metrics',{}).items() if d in DIRS and 'candidate' in v}
def stamp(p):return {str(p.relative_to(C)):digest(p)}
def extract():
 out={}
 for p in sorted(C.glob('r4[456]*-v*')):
  if p==ROOT or not p.is_dir():continue
  v={}
  for f in ['screen.json','paired.json','manifest.json','gpu-status.json','cpu-status.json','recipes.json','queue.json','status.json','pool.json','C07.json','C06-cancellation.json','summary.json','SHA256SUMS','selected.json']:
   if (p/f).is_file():v[f]=digest(p/f)
  trials={}
  for pattern in ['*/pilot/out/receipt.json','jobs/*/output/receipt.json','eval/*/*/receipt.json']:
   for f in sorted(p.glob(pattern)):
    a=read(f);val={k:a[k] for k in ['steps','seconds','status','tokens_sha256','plan_sha256','adapter_sha256','rows_sha256','steps_sha256','peak_mib','old_embedding_unchanged'] if k in a and isinstance(a[k],(str,bool,int,float))}
    val['receipt']=digest(f)
    if (f.parent/'steps.jsonl').is_file() and 'steps_sha256' in val:val['log_matches']=digest(f.parent/'steps.jsonl')==val['steps_sha256']
    trials[str(f.relative_to(p))]=val
  scores={}
  if (p/'screen.json').exists():
   for n,x in read(p/'screen.json').items():
    if isinstance(x,dict) and metrics(x):scores[n]=metrics(x)
  for f in sorted(p.glob('Q*/scored.json')):
   scores[f.parent.name]=dict(step=read(f)['step'],sha=digest(f),vs_D00=metrics({'metrics':read(f)['metrics']['D00']}))
  for f in sorted(p.glob('*/scores/summary.json')):
   scores[f.parent.parent.name]={d:{t:a.get(t) for t in ['comet_mean','chrfpp_corpus','n']} for d,a in read(f).get('directions',{}).items()}
  if v or trials or scores:out[p.name]=dict(index=v,trials=trials,scores=scores)
 save(ROOT/'prior46.json',out)
 r=C/'r47-nnp';f=r/'a97_100/final.json';a=read(f)
 b=C/'r48-r49-v1';s=read(b/'state.json')['tasks']
 h={'R47':dict(version='94d3b17a9dc215cd6937dbcbbd397402cc057c30',final=digest(f),nodes=a['nodes'],verdict=a['verdict'],zip_index={p.name:digest(p) for p in sorted(r.glob('a*/R47*.zip'))})}
 for ver,fn in [('R48','R48C14/attempt-2'),('R49','R49C08/attempt-1')]:
  p=b/'tasks'/fn/(ver+'-final.json');x=read(p);archives={}
  for item in x['archives']:
   z=Path(item['zip']);assert z.parent==b/'archives' and item['verified'];verify(z,item['sha256'])
   archives[z.name]={k:item[k] for k in ['sha256','files_checked','verified','size']}
  nodes={}
  for k,v in s.items():
   if not k.startswith(ver):continue
   rec=b/'receipts'/(k+'.json');assert read(rec)['status']==v['status']
   nodes[k]=dict(status=v['status'],attempt=v.get('attempt'),note=str(v.get('note','')).replace(str(C),'$CACHE')[:300],receipt=digest(rec))
  h[ver]=dict(final=digest(p),archives=archives,nodes=nodes,statuses=Counter(v['status'] for v in nodes.values()))
 joint=read(b/'tasks/R49C05/attempt-1/joint-lock.json')
 h['R49']['candidates']={x['candidate_id']:{k:x.get(k) for k in ['status','failed_criteria','mean_target_diff','improving_seeds','admitted']} for x in joint['candidate_results']}
 for x in joint['candidate_results']:
  if x['status']=='NEGATIVE':
   h['R49']['candidates'][x['candidate_id']]['dev900']={dr:{key:statistics.mean(v[dr][key] for v in x['per_seed'].values()) for key in ['comet_mean_cand','comet_mean_ref','chrfpp_mean_cand','chrfpp_mean_ref']} for dr in DIRS}
 save(ROOT/'prior47-49.json',h)
 print('historical receipts',[(k,len(v['trials']),len(v['scores'])) for k,v in out.items()])
if __name__=='__main__':extract()

