import collections,gzip,hashlib,json,random,re,shutil,tempfile
from mt7b_common import *
from transformers import AutoTokenizer
def main():
 verify_code()
 if (P/'prepared').exists():
  prepared();event('prepare_already_complete');return
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
 expected=read(PILOT/'data_check.json')
 if sha(MODEL/'tokenizer.json')!=expected['tokenizer_sha256']:raise ValueError('pilot tokenizer mismatch')
 fit={}
 with (Q/'prepared/fit_tokens.jsonl').open() as f:
  for l in f:
   r=json.loads(l)
   if r['split']!='fit' or r['id'] in fit:raise ValueError('invalid fit index')
   fit[r['id']]=r['direction']
 if len(fit)!=expected['fit_rows']:raise ValueError('fit count mismatch')
 tmp=pathlib.Path(tempfile.mkdtemp(prefix='.prepare-',dir=P))
 try:
  counts=collections.Counter();ids=collections.defaultdict(list);seen=set();stream=hashlib.sha256()
  with (tmp/'train.jsonl').open('x',encoding='utf-8') as out,(tmp/'excluded.jsonl').open('x',encoding='utf-8') as excluded,gzip.open(Q/'subset_25k.jsonl.gz','rt',encoding='utf-8') as src:
   for line in src:
    match=re.search(r'(?:^|[,{])\s*"id"\s*:\s*"([^"]+)"',line)
    if not match:raise ValueError('missing source id')
    rid=match.group(1)
    if rid not in fit:continue
    r=json.loads(line)
    if r['id']!=rid or rid in seen or r['direction']!=fit[rid]:raise ValueError('fit lineage mismatch')
    seen.add(rid);p,t=encode(tok,r['source'],r['target'],r['direction'])
    stream.update(json.dumps([rid,p,t],separators=(',',':')).encode())
    if len(p)+len(t)>1024:
     counts[r['direction']+'|over_1024']+=1
     excluded.write(json.dumps(dict(id=rid,direction=r['direction'],tokens=len(p)+len(t),reason='over_1024'))+'\n');continue
    counts[r['direction']+'|usable']+=1
    ids[r['direction']].append(rid)
    out.write(json.dumps(dict(id=rid,direction=r['direction'],prompt=p,response=t),separators=(',',':'))+'\n')
  if seen!=fit.keys() or stream.hexdigest()!=expected['token_stream_sha256']:raise ValueError('7B token stream differs from validated pilot')
  for k,v in counts.items():
   if k.endswith('|usable') and v!=expected['counts'][k]:raise ValueError('usable count mismatch')
  rng=random.Random(42)
  for g in ids.values():rng.shuffle(g)
  n=max(map(len,ids.values()));draws={}
  for d,g in ids.items():
   arr=list(g)
   while len(arr)<n:
    extra=list(g);rng.shuffle(extra);arr.extend(extra)
   draws[d]=arr[:n]
  if n%4:raise ValueError('direction count not divisible by four')
  schedule=[]
  for i in range(0,n,4):
   batch=draws['my-zh'][i:i+4]+draws['zh-my'][i:i+4];rng.shuffle(batch);schedule.append(batch)
  if len({x for b in schedule for x in b})!=sum(map(len,ids.values())):raise ValueError('schedule coverage mismatch')
  write(tmp/'schedule.json',schedule)
  dev=[json.loads(l) for l in (Q/'prepared/panel.jsonl').open()]
  selected=[]
  for d in ('my-zh','zh-my'):
   pool=sorted((r for r in dev if r['direction']==d),key=lambda r:hashlib.sha256(('dev-nll-v1:'+r['token_record_sha256']).encode()).digest())
   for r in pool:
    p,t=encode(tok,r['source'],r['reference'],d)
    if len(p)+len(t)>1024:continue
    selected.append(dict(id=r['token_record_sha256'],direction=d,prompt=p,response=t))
    if sum(x['direction']==d for x in selected)==32:break
  if len(selected)!=64:raise ValueError('insufficient dev NLL rows')
  write(tmp/'dev_nll.json',selected)
  files={f.name:sha(f) for f in tmp.iterdir() if f.is_file()}
  write(tmp/'manifest.json',dict(schema='mt7b-formal-prepared-v1',fit_rows=len(fit),counts=dict(counts),
   usable=sum(map(len,ids.values())),draws=2*n,steps=len(schedule),seed=42,limit=1024,
   tokenizer_sha256=sha(MODEL/'tokenizer.json'),fit_index_sha256=sha(Q/'prepared/fit_tokens.jsonl'),
   source_sha256=sha(Q/'subset_25k.jsonl.gz'),dev_panel_sha256=sha(Q/'prepared/panel.jsonl'),
   token_stream_sha256=stream.hexdigest(),files=files))
  tmp.rename(P/'prepared')
 except BaseException:
  shutil.rmtree(tmp,ignore_errors=True);raise
 event('prepared',usable=sum(map(len,ids.values())),steps=len(schedule),draws=2*n)
if __name__=='__main__':main()
