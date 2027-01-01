import json,sys,subprocess,urllib.request,time,os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
jobs={'time':16,'exchange':16,'control':24}
def complete(k):
    f=Path(k+'.jsonl')
    if not f.exists():return False
    rows=list(map(json.loads,f.read_text().splitlines()))
    return len(rows)==jobs[k]==len(set(r['case'][0] for r in rows)) and all(not r['truncated'] for r in rows) and Path(k+'.log').read_text().strip().endswith('DONE')
pending=[k for k in jobs if not complete(k)]
active={}
while pending or active:
    while pending and len(active)<2:
        prompt='You schedule translation patch experiments. time tests days/years with MMK and THB. exchange tests JPY and RUB for the previous year/day failure. control tests retention. Prioritize likely regressions. Select next job from '+str(pending)+' only. Completed: '+str([k for k in jobs if k not in pending and k not in active])+'. Next job:'
        body=dict(prompt=prompt,grammar='root ::= '+' | '.join(map(json.dumps,pending)),temperature=0,n_predict=10)
        req=urllib.request.Request('http://127.0.0.1:18477/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
        r=json.load(urllib.request.urlopen(req,timeout=90))
        k=r['content'].strip()
        if k not in pending:raise ValueError(k)
        print(json.dumps(dict(job=k,choices=pending,tokens=r.get('tokens_predicted'),timestamp=time.time())),flush=True)
        pending.remove(k)
        for suffix in ['.jsonl','.log']:
            f=Path(k+suffix)
            if f.exists():f.rename(str(f)+'.partial.'+str(time.time_ns()))
        with open(k+'.log','w') as out:
            active[k]=subprocess.Popen([sys.executable,'-u','eval.py',k],stdout=out,stderr=subprocess.STDOUT)
    time.sleep(3)
    for k,p in list(active.items()):
        if p.poll() is None:continue
        if p.returncode or not complete(k):raise RuntimeError(k)
        del active[k]
print('DONE',flush=True)
