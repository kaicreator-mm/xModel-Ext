"""Produce the public (desensitized) copies for Git: dev source / reference text is replaced by its digest everywhere.
The private package keeps the full files. Writes into public/ : paired.json, scores.json, results.txt, errors.json, pending.json,
retrieval_index.json, naturalness.json, audit.json, lock.json, manifest.json, fits.json, progress.jsonl, inputs15_public.json.
usage: public15.py [round=15]   (generic: walks every JSON / JSONL / TXT and redacts any string equal to a dev source or reference)
"""
import json, hashlib, sys, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / 'public'; OUT.mkdir(exist_ok=True)
inputs = json.loads((HERE / 'inputs15.json').read_text(encoding='utf-8')) if (HERE / 'inputs15.json').exists() else None
dev = [it for it in inputs['items'] if it['set'] == 'dev'] if inputs else []
SECRET = set()
for it in dev: SECRET.add(it['src']); SECRET.add(it['reference'])
if (HERE / 'dev_lock.json').exists():
    for it in json.loads((HERE / 'dev_lock.json').read_text(encoding='utf-8'))['items']: SECRET.add(it['src']); SECRET.add(it['reference'])
RED = 'REDACTED_PRIVATE_DEV'
def red_str(s): return RED if s in SECRET else s
def walk(o):
    if isinstance(o, dict): return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list): return [walk(v) for v in o]
    if isinstance(o, str): return red_str(o)
    return o
WHITE = ['audit.json', 'lock.json', 'manifest.json', 'naturalness.json', 'retrieval_index.json', 'fits.json', 'paired.json', 'scores.json', 'results.txt', 'errors.json', 'pending.json',
         'progress.jsonl', 'inputs15_public.json', 'dev_lock_public.json', 'transfer.json', 'generalization.json', 'results18.txt', 'baseline.json', 'systems.json', 'cost.json',
         'selection.json', 'pairs.json', 'loss_map.json', 'rescue_map.json', 'sites.json', 'results16.txt', 'composition.json', 'final.json', 'final.txt']
for q in OUT.iterdir():
    if q.is_file(): q.unlink()
n_files = 0
for name in WHITE:
    p = HERE / name
    if not p.exists(): continue
    txt = p.read_text(encoding='utf-8'); out = txt
    for sec in SECRET:
        if sec and sec in out: out = out.replace(sec, RED)
    (OUT / p.name).write_text(out, encoding='utf-8'); n_files += 1
print('public copies', n_files, 'secrets', len(SECRET))
left = sum(1 for p in OUT.iterdir() if p.is_file() for s in SECRET if s and s in p.read_text(encoding='utf-8', errors='ignore'))
assert left == 0, f'{left} dev strings still present in public/'
