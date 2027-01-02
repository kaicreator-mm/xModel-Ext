from plan import *
from evalhash import norm,sha,simple
from collections import Counter,defaultdict
from tokenizers import Tokenizer
import re,os
sys.path.insert(0,str(SRC.parents[1]))
from mtpruning.corpus import build_prompt
rel=C/'corpus-v12-v11/inbound/release'
mf=rel/'MASTER_MANIFEST_50000_v11.json'
verify(mf,'b941f953b8b9609cbbd8fd818e0e8391173cee93d08194bde2f71c720313b201')
audit=Path('audit/LOCAL_ADMISSION_REPORT_v11.json')
assert read(audit)['all_gates_passed']
old=C/'r469-v1'
h=set(Path('frozen.sha').read_text().split());fam=set(Path('family.sha').read_text().split())
assert len(h)>=34230
forbidden=set()
for x in lines(C/'r45-data-v1/inbound/pools/train_zhmy_1p8b/fit.jsonl'):
 forbidden.update(norm(x[t]) for t in ['source','reference']);fam.add(sha(x['family']))
qs=['Q04','Q07']
toks={q:Tokenizer.from_file(str(old/q/'tokenizer.json')) for q in qs}
for q in qs:
 verify(old/q/'fit_tokens.jsonl',read(old/q/'pilot/out/receipt.json')['tokens_sha256'])
 verify(old/q/'tokenizer.json',read(old/q/'summary.json')['expanded'])
assert all(t.token_to_id("<｜hy_place▁holder▁no▁2｜>")==120020 for t in toks.values()) and read(M/"config.json")["eos_token_id"]==120020
dst=Path('approved');dst.mkdir(exist_ok=True)
assert not (dst/'report.json').exists()
files={}
for q in qs:
 p=dst/q;p.mkdir(exist_ok=True);shutil.copyfile(old/q/'fit_tokens.jsonl',p/'fit_tokens.jsonl')
 files[q]=open(p/'fit_tokens.jsonl','a')
rows=[];bad={};seen=set();counts=Counter()
for shard in read(mf)['shards']:
 p=Path('source')/shard['relative_path'];verify(p,shard['sha256'])
 for x in lines(p):
  rows.append(x);f=x['semantic_family'];a,b,c=(x[k] for k in ['zh','my','en']);z,m,e=map(norm,[a,b,c])
  if not z or not m or not e or not re.search('[一-鿿]',a) or not re.search('[က-အ]',b) or not re.search('[a-zA-Z]',c) or any(s in a+b+c for s in ['�','<｜','\x00']):bad[f]='text'
  elif sha(f) in fam or any(sha(v) in h for v in [z,m,e]):bad[f]='eval'
  elif {z,m}&forbidden:bad[f]='old'
  elif {z,m}&seen:bad[f]='duplicate'
  elif x['meta'].get('doubt') not in [None,False,'','none','无',[]] or x['meta'].get('doubts') not in [None,False,'','none','无',[]]:bad[f]='doubt'
  seen.update([z,m])
print('raw',len(rows),Counter(bad.values()),flush=True)
assert len(rows)==50000
def encode(x):
 out={q:[] for q in qs}
 for d in DIRS:
  l,r=d.split('-');s,t=x[l],x[r]
  prompt='<｜hy_begin▁of▁sentence｜><｜hy_User｜>'+build_prompt(l,r,s)[0]+'<｜hy_Assistant｜>'
  for q,tok in toks.items():
   a=tok.encode(prompt,add_special_tokens=False).ids;b=tok.encode(t,add_special_tokens=False).ids
   if len(b)>=512 or not b or len(a)+len(b)>=1024 or tok.decode(a,skip_special_tokens=False)!=prompt or tok.decode(b,skip_special_tokens=False)!=t or any(120000<=i<120818 for i in b):return None
   out[q].append(dict(id='v12:'+x['id']+'#'+d,direction=d,group=x['semantic_family'],split='fit',bucket=x['dataset'],prompt_ids=a,response_ids=b+[120020]))
 return out
groups=defaultdict(list)
for x in rows:groups[x['semantic_family']].append(x)
cov=Counter();kept=0
with open(dst/'lineage.jsonl','w') as log:
 for f,xs in groups.items():
  if f not in bad:
   ys=[encode(x) for x in xs]
   if None in ys:bad[f]='length_or_roundtrip'
  for i,x in enumerate(xs):
   reason=bad.get(f,'fit');counts[reason]+=1
   print(json.dumps([x['id'],f,reason]),file=log)
   if reason!='fit':continue
   for q in qs:
    for y in ys[i][q]:
     print(json.dumps(y),file=files[q])
     if q=='Q04' and y['direction']=='zh-my':cov.update(t for t in y['response_ids'] if t>=120818)
   kept+=1
   if kept%5000==0:print('kept',kept,flush=True)
assert kept>=4800
rep=dict(training_admitted=True,scope='R4610 paired zh-my research only',counts=counts,coverage=len(cov),manifest=digest(mf),audit=digest(audit),lineage=digest(dst/'lineage.jsonl'),frozen=digest(Path('frozen.sha')),family=digest(Path('family.sha')))
for q in qs:
 files[q].close();p=dst/q;rep[q]=digest(p/'fit_tokens.jsonl')
 save(p/'summary.json',dict(expanded=digest(old/q/'tokenizer.json'),tokenizer_sha256=digest(M/'tokenizer.json'),rows=58050+2*kept,draws=128000,pool=rep[q]))
save(dst/'coverage.json',cov);save(dst/'report.json',rep);print(rep)
