import hashlib,json,unicodedata,subprocess,sys,re
from pathlib import Path
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum() or unicodedata.category(c).startswith('M'))
def simple(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s).strip())
if __name__=='__main__':
 h=set();f=set()
 def visit(v):
  if isinstance(v,dict):
   for k,z in v.items():
    if k in ('semantic_family','family_id','semantic_id','family'):f.add(sha(str(z)))
    visit(z)
  elif isinstance(v,list):
   for z in v:visit(z)
  elif isinstance(v,str) and len(v)>1:h.update([sha(norm(v)),sha(simple(v))])
 for p in ['r39-r2-v25-queue-20261223/prepared/panel.jsonl','r45-data-v1/mobile-dev.jsonl','r468-v1/dev900.jsonl','r39-r2-independent-v103-audit1-20261224/audit_panel.jsonl','r39-r2-independent-v103-audit1-20261224/evaluation_panel.jsonl']:
  for l in open('../'+p):visit(json.loads(l))
 for folder in json.loads(Path("private-eval-folders.json").read_text()):
  raw=subprocess.check_output(['rclone','cat','gdrive:independent_test/units.jsonl','--drive-root-folder-id',folder,'--retries','2'])
  assert raw
  for l in raw.splitlines():visit(json.loads(l))
  print(folder,len(raw.splitlines()),list(json.loads(raw.splitlines()[0])),len(h),flush=True)
 Path('frozen.sha').write_text('\n'.join(sorted(h))+'\n');Path('family.sha').write_text('\n'.join(sorted(f))+'\n')
