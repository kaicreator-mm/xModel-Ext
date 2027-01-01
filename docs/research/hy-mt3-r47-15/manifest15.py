"""Build manifest.json (code + adapter digests) before any generation; verify on later runs."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
seeds = lock['seeds']
parts = dict(code={n: sha(HERE / n) for n in ('common.py', 'semantic.py', 'd15.py', 'a77_audit.py', 'lock15.py', 'train15.py', 'eval15.py', 'score15.py', 'manifest15.py')},
             adapters={f'{a}_s{s}': sha(HERE / f'{a}_s{s}.safetensors') for s in seeds for a in ('L31', 'L16', 'readout')},
             lock_sha256=sha(HERE / 'lock.json'), inputs15_sha256=sha(HERE / 'inputs15.json'), fits_sha256=sha(HERE / 'fits.json'))
man = dict(round='R47.15', parts=parts)
man['manifest_sha256'] = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
p = HERE / 'manifest.json'
if p.exists():
    old = json.loads(p.read_text(encoding='utf-8'))
    assert old['manifest_sha256'] == man['manifest_sha256'], f'manifest drift: {json.dumps({k: (old["parts"].get(k), v) for k in set(old["parts"]) | set(parts) for k2, v in parts[k].items() if old["parts"][k].get(k2) != v})}'
    print('manifest unchanged', man['manifest_sha256'][:16])
else:
    p.write_text(json.dumps(man, indent=1, sort_keys=True) + '\n', encoding='utf-8'); print('manifest written', man['manifest_sha256'][:16])
