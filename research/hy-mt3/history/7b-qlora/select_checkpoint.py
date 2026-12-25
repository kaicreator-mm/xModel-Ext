import shutil
from mt7b_common import *
from formal_train import verify_ck
def main():
 pm=prepared();a=read(P/'stage1.done.json')
 stages=[a]
 if not a['epoch_complete']:stages.append(read(P/'stage2.done.json'))
 if any(not __import__('math').isfinite(x['dev_nll']) for x in stages):raise ValueError('invalid development score')
 best=min(stages,key=lambda x:(x['dev_nll'],x['step']))
 ck=P/'checkpoints'/best['checkpoint']
 rec=verify_ck(ck,best['identity'])
 if rec['step']!=best['step']:raise ValueError('selection checkpoint mismatch')
 target=P/'best-adapter'
 if not target.exists():shutil.copytree(ck/'adapter',target)
 hashes={str(f.relative_to(target)):sha(f) for f in target.rglob('*') if f.is_file()}
 for n,h in hashes.items():
  if sha(ck/'adapter'/n)!=h:raise ValueError('export differs from checkpoint')
 obj=dict(checkpoint=best['checkpoint'],step=best['step'],dev_nll=best['dev_nll'],
          candidates=[dict(stage=x['stage'],step=x['step'],dev_nll=x['dev_nll']) for x in stages],
          selection='lowest balanced dev sentence NLL across stage boundaries',adapter_files=hashes,
          identity=best['identity'])
 if (P/'selected.json').exists():
  if read(P/'selected.json')!=obj:raise ValueError('selection changed')
 else:write(P/'selected.json',obj)
 event('selected',step=best['step'],dev_nll=best['dev_nll'])
if __name__=='__main__':main()
