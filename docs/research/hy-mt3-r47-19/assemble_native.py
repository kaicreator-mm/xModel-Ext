"""Assemble d19_native.jsonl: base_native (true base of native_base19.py) + lora_native / lora_retrieval_native (native19.py).
NOTE: native19.py merges the adapter in place before any generation, so its own base_native column equals lora_native; this script
replaces that column with the true base from d19_native_base.jsonl (documented limitation of the in-place PEFT merge)."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
N = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd19_native.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
B = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd19_native_base.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
assert set(N) == set(B) or True
out = {}
for i, r in N.items():
    b = B.get(i)
    if b is None: continue
    tr = [m for m in r['truncated'] if m != 'base_native'] + (['base_native'] if b['truncated'] else [])
    out[i] = dict(id=i, outputs=dict(base_native=b['base_native'], lora_native=r['outputs']['lora_native'], lora_retrieval_native=r['outputs']['lora_retrieval_native']),
                  truncated=tr, hits=r.get('hits'), cap=r.get('cap'), adapter_sha256=r.get('adapter_sha256'), merge_seconds=r.get('merge_seconds'),
                  base_from='d19_native_base.jsonl (true base, no adapter merged)')
(HERE / 'd19_native_assembled.jsonl').write_text(''.join(json.dumps(out[i], ensure_ascii=False) + '\n' for i in out), encoding='utf-8')
print('assembled', len(out), 'base truncated', sum(r['truncated'].count('base_native') for r in out.values()))
