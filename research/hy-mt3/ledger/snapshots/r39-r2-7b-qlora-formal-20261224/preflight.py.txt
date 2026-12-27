import collections
from mt7b_common import *
def main():
 m=prepared()
 rows={}
 with (P/'prepared/train.jsonl').open() as f:
  for l in f:
   r=json.loads(l)
   if r['id'] in rows or not r['prompt'] or not r['response'] or len(r['prompt'])+len(r['response'])>1024:raise ValueError('invalid training row')
   rows[r['id']]=r
 schedule=read(P/'prepared/schedule.json')
 for b in schedule:
  if len(b)!=8 or collections.Counter(rows[i]['direction'] for i in b)!={'my-zh':4,'zh-my':4}:raise ValueError('invalid batch')
 if len(rows)!=m['usable'] or len({i for b in schedule for i in b})!=len(rows):raise ValueError('coverage mismatch')
 dev=read(P/'prepared/dev_nll.json')
 if len(dev)!=64 or any(r['id'] in rows for r in dev):raise ValueError('dev ID overlap')
 sys.path.insert(0,str(ROOT/'scripts/r39_r2_admission'))
 from fresh_dev_eval import hf
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
 panel=Q/'prepared/panel.jsonl'
 data=[json.loads(l) for l in panel.open()]
 prompts,budget,_=hf.prompts(tok,data,'hy-mt3-7b')
 base=pathlib.Path('/home/cc/.cache/mt-pruning/r39r2-d-vs-7b-20261223')
 rec=read(base/'7b-fp16.receipt.json')
 if rec['panel_sha256']!=sha(panel) or rec['budget_sha256']!=budget or rec['records_sha256']!=sha(base/'7b-fp16.records.json'):raise ValueError('baseline receipt mismatch')
 orig={r['key']:r for r in read(base/'7b-fp16.records.json')}
 if {r['key'] for r in prompts}!=orig.keys():raise ValueError('baseline panel mismatch')
 for r in prompts:
  for k in ('direction','family','source_sha256','text_reference','screen'):
   if r[k]!=orig[r['key']][k]:raise ValueError('baseline field mismatch '+k)
 obj=dict(status='PASS',usable=len(rows),steps=len(schedule),draws=sum(map(len,schedule)),dev_nll_rows=len(dev),
          dev_generation_rows=len(data),baseline_revision=rec['revision'],code_sha256=sha(P/'code_manifest.json'),
          prepared_sha256=sha(P/'prepared/manifest.json'),baseline_budget_sha256=budget)
 write(P/'preflight.json',obj);event('preflight_complete',**obj)
if __name__=='__main__':main()
