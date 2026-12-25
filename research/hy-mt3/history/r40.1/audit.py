"""Read-only training trajectory audit. Python 3.10+, no GPU."""
import hashlib,json,statistics,math,sys
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(plan_dir,run):
    p=plan_dir/'plan.json'; t=run/'steps.jsonl'
    plan=json.loads(p.read_text()); receipt=json.loads((run/'receipt.json').read_text())
    for key,path in [('plan_sha256',p),('steps_sha256',t),('schedule_sha256',plan_dir/'reviewed_augmented.json')]:
        if receipt[key]!=sha(path):raise ValueError(str(path)+' hash mismatch')
    rows=[json.loads(x) for x in t.read_text().splitlines()]
    if len(rows)!=receipt['steps'] or len(rows)!=plan['steps'] or any(x['step']!=i for i,x in enumerate(rows,1)): raise ValueError('step sequence')
    if any(not math.isfinite(x[k]) for x in rows for k in ('loss','gradient_norm','lr')):raise ValueError('non-finite')
    clip=plan['recipe']['clip']
    def window(block):
        g=[x['gradient_norm'] for x in block]
        return dict(end=block[-1]['step'],loss=statistics.mean(x['loss'] for x in block),grad_median=statistics.median(g),grad_p95=sorted(g)[math.ceil(.95*len(g))-1],above_clip=sum(v>clip for v in g),mean_clip_factor=statistics.mean(min(1,clip/v) if v else 1 for v in g),lr_end=block[-1]['lr'],supervised_tokens=sum(x['supervised_tokens'] for x in block))
    return dict(receipt=receipt,recipe=plan['recipe'],seed=plan['seed'],total=window(rows),windows=[window(rows[i:i+400]) for i in range(0,len(rows),400)])
if __name__=='__main__':
    if len(sys.argv)==3:
        data=audit(*map(Path,sys.argv[1:]))
    elif len(sys.argv)==1:
        root=Path.home()/'.cache/mt-pruning'
        q=root/'r39-r2-v25-queue-20261223/recovery'
        data={'F':audit(q/'plans/f-longer',q/'training/f-longer')}
        for n in 'HIJ':
            p=root/'hij-18b-20261224'/n
            data[n]=audit(p,p/'train')
    else:raise SystemExit('audit.py [PLAN_DIR TRAIN_OUTPUT_DIR]')
    print(json.dumps(data,indent=2,allow_nan=False))
