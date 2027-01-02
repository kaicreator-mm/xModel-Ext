from plan import *
import os
from collections import Counter
from tokenizers import Tokenizer
from transformers import AutoTokenizer
sys.path.insert(0,str(SRC.parents[1]))
from mtpruning.corpus import build_prompt
r=read(ROOT/'approved/report.json')
assert r['training_admitted']
tok=AutoTokenizer.from_pretrained(M,local_files_only=True)
assert tok.eos_token_id==120020
examples={}
for e in read(C/'corpus-v12-v11/inbound/release/MASTER_MANIFEST_50000_v11.json')['shards']:
 f=ROOT/'source'/e['relative_path'];verify(f,e['sha256'])
 row=json.loads(open(f).readline());examples[row['id']]=row
paired=None
for q in ['Q04','Q07']:
 f=ROOT/'approved'/q/'fit_tokens.jsonl';verify(f,r[q])
 ext=Tokenizer.from_file(str(C/'r469-v1'/q/'tokenizer.json'))
 ids=[];cnt=Counter();samples=0
 for l in open(f):
  x=json.loads(l);i=x['id'];ids.append(i)
  if not i.startswith('v12:'):continue
  assert x['response_ids'][-1]==120020 and x['prompt_ids'][-1]==120007
  cnt[x['direction']]+=1
  source=examples.get(i[4:].split('#')[0])
  if not source:continue
  a,b=x['direction'].split('-')
  prompt=tok.apply_chat_template([dict(role='user',content=build_prompt(a,b,source[a])[0])],tokenize=False,add_generation_prompt=True)
  assert x['prompt_ids']==ext.encode(prompt,add_special_tokens=False).ids
  assert x['response_ids']==ext.encode(source[b],add_special_tokens=False).ids+[tok.eos_token_id]
  samples+=1
 assert len(ids)==len(set(ids))==58050+2*r['counts']['fit'] and samples>900 and (paired is None or paired==ids)
 paired=ids
 print(q,cnt,samples,flush=True)
src=Path('launch.py').read_text().replace("open(ROOT/'gpu.lock'","open(ROOT/'prepare.lock'").replace(" if (out/'paused').exists()", " continue\n if (out/'paused').exists()")
sys.argv=['launch.py','G01','G02']
exec(compile(src,'launch.py','exec'),{'__file__':str(ROOT/'launch.py'),'__name__':'__main__'})
a,b=[read(ROOT/i/'pilot/reviewed_augmented.json') for i in ['G01','G02']]
assert a==b and len(a)==8000
old=read(ROOT/'G03/pilot/reviewed_augmented.json')
assert all(sum(s.startswith('v12:') for s in v)==12 and v[:2]+v[8:10]==w[:2]+w[8:10] for v,w in zip(a,old))
save(ROOT/'queue.json',dict(order=['G03','G04','G01','G02'],stage=800,horizon=8000,approval=digest(ROOT/'approved/report.json'),mix_schedule=digest(ROOT/'G01/pilot/reviewed_augmented.json'),unique_new_directions=len({i for b in a for i in b if i.startswith('v12:')}),release=False))
