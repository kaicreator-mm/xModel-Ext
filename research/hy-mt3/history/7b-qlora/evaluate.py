import collections,math,time
from mt7b_common import *
from formal_train import model_identity
sys.path.insert(0,str(ROOT/'scripts/r39_r2_admission'))
from fresh_dev_eval import hf,scores
def main():
 start=time.monotonic();pm=prepared();selection=read(P/'selected.json')
 for n,h in selection['adapter_files'].items():
  if sha(P/'best-adapter'/n)!=h:raise ValueError('export changed')
 panel=Q/'prepared/panel.jsonl'
 if sha(panel)!=pm['dev_panel_sha256']:raise ValueError('dev panel changed')
 rows=[json.loads(l) for l in panel.open()]
 baseline=pathlib.Path('/home/cc/.cache/mt-pruning/r39r2-d-vs-7b-20261223')
 receipt=read(baseline/'7b-fp16.receipt.json')
 if receipt['panel_sha256']!=sha(panel) or receipt['records_sha256']!=sha(baseline/'7b-fp16.records.json'):
  raise ValueError('baseline receipt mismatch')
 base={r['key']:r for r in read(baseline/'7b-fp16.records.json')}
 revision=model_identity()
 if receipt['revision']!=revision:raise ValueError('baseline model revision mismatch')
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from peft import PeftModel
 torch.manual_seed(0);torch.cuda.reset_peak_memory_stats()
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
 prompts,budget_sha,_=hf.prompts(tok,rows,'hy-mt3-7b')
 if budget_sha!=receipt['budget_sha256']:raise ValueError('generation budget changed')
 keys={r['key'] for r in prompts}
 if keys!=base.keys() or len(keys)!=len(rows):raise ValueError('baseline panel mismatch')
 identity=dict(selection_sha256=sha(P/'selected.json'),panel_sha256=sha(panel),budget_sha256=budget_sha,revision=revision)
 rid=P/'eval-identity.json'
 if rid.exists():
  if read(rid)!=identity:raise ValueError('evaluation identity changed')
 else:write(rid,identity)
 path=P/'dev-records.jsonl';existing={}
 if path.exists():
  for l in path.open():
   r=json.loads(l)
   if r['key'] in existing:raise ValueError('duplicate evaluation key')
   existing[r['key']]=r
  if not existing.keys()<=keys:raise ValueError('unexpected evaluation key')
 if (P/'dev-summary.json').exists():raise ValueError('evaluation already summarized')
 m=AutoModelForCausalLM.from_pretrained(str(MODEL),dtype=torch.float16,device_map={'':0},trust_remote_code=False,local_files_only=True).eval()
 m=PeftModel.from_pretrained(m,str(P/'best-adapter')).eval()
 eos=hf.as_list(m.generation_config.eos_token_id);pad=m.generation_config.pad_token_id or tok.pad_token_id or eos[0]
 with path.open('a',encoding='utf-8') as f,torch.inference_mode():
  for row in prompts:
   k=row['key'];b=base[k]
   for field in ('direction','family','source_sha256','text_reference','screen'):
    if row[field]!=b[field]:raise ValueError('paired field mismatch '+field)
   if k in existing:continue
   if time.monotonic()-start>=2400:break
   ids=torch.tensor([row['prompt_ids']],dtype=torch.long,device='cuda')
   timer,st=hf.Timer(),time.perf_counter()
   y=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=row['budget'],do_sample=False,
                repetition_penalty=hf.REPEAT_PENALTY,num_beams=1,pad_token_id=pad,streamer=timer)
   wall=time.perf_counter()-st;new=[int(x) for x in y[0,ids.shape[1]:].tolist()]
   finish,end=hf.finish_of(new,row['budget'],eos)
   if timer.first is None:timer.first=timer.last=st
   r={a:v for a,v in row.items() if a!='prompt_ids'}
   r.update(new_tokens=len(new),finish=finish,end_token=end,text=tok.decode(new,skip_special_tokens=True),
            prefill_s=timer.first-st,decode_s=max(0.,timer.last-timer.first),wall_s=wall)
   scores.score(r,r['text_reference'])
   f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');f.flush();existing[k]=r
   if len(existing)%25==0:event('dev_progress',rows=len(existing),total=len(rows))
 summary={}
 for d in ('my-zh','zh-my'):
  k=[k for k in existing if existing[k]['direction']==d]
  if not k:continue
  def metrics(rs):
   return dict(chrfpp_corpus=scores.corpus_chrfpp([scores.segment_statistics(r['text'],r['text_reference']) for r in rs]),
               digit_flags=sum(bool(r['digit_multiset_diff']) for r in rs),budget_hits=sum(r['finish']=='budget' for r in rs),
               empty=sum(not r['text'].strip() for r in rs))
  tuned=metrics([existing[i] for i in k]);original=metrics([base[i] for i in k])
  summary[d]=dict(rows=len(k),base=original,tuned=tuned,delta_chrfpp=tuned['chrfpp_corpus']-original['chrfpp_corpus'])
 status='COMPLETE' if len(existing)==len(rows) else 'PARTIAL_TIME_LIMIT'
 result=dict(status=status,rows=len(existing),expected=len(rows),directions=summary,identity=identity,
             records_sha256=sha(path),baseline_records_sha256=sha(baseline/'7b-fp16.records.json'),
             precision='fp16 base plus LoRA',elapsed_seconds=round(time.monotonic()-start,1),
             peak_allocated_mib=torch.cuda.max_memory_allocated()>>20,
             limitation='development set used for checkpoint selection; exploratory comparison')
 write(P/'dev-summary.json',result);event('dev_complete',status=status,rows=len(existing),expected=len(rows))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  event('evaluation_failed',error_type=type(e).__name__,message=str(e)[:1000]);raise
