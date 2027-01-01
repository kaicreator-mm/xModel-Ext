"""A89: lock the real-scene dev sets from the admitted isolated dev pool (MDEV dev900, my-zh, test=false).

160 sentences, 40 per category: 日常 = chat + complex_spoken, 交易 = street_shopping + dining, 出行 = transport, 服务 = life_services + work.
Split D18 / D19 half per category (20 + 20 each). Deterministic order sha256(salt|id); the 20 D15 dev ids are excluded.
No Test, no synthetic fill: a shortfall is reported as the real count (PARTIAL). Source text stays private; the public lock
carries ids, domains, semantic families and digests only. Writes dev_lock.json (private) and dev_lock_public.json.
"""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
POOL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.home() / '.cache/mt-pruning/r468-v1/dev900.jsonl'
SALT = 'R47-D18-D19-dev-v1'
TAG = {'daily': 'dai', 'transaction': 'trx', 'travel': 'trv', 'service': 'srv'}   # unique 3-letter tags (travel/transaction both start with 'tra')
CATS = {'daily': ['chat', 'complex_spoken'], 'transaction': ['street_shopping', 'dining'], 'travel': ['transport'], 'service': ['life_services', 'work']}
d15 = json.loads((HERE.parent / 'a77_80' / 'inputs15.json').read_text(encoding='utf-8'))
EXCL = {it['dev_id'] for it in d15['items'] if it['set'] == 'dev'}; assert len(EXCL) == 20
pool = [json.loads(l) for l in POOL.read_text(encoding='utf-8').splitlines() if l.strip()]
pool = [d for d in pool if d['direction'] == 'my-zh']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
items = []; shortfall = {}
for cat, doms in CATS.items():
    c = [d for d in pool if d['domain'] in doms and d['id'] not in EXCL]
    c.sort(key=lambda d: hashlib.sha256(f'{SALT}|{d["id"]}'.encode()).hexdigest())
    if len(c) < 40: shortfall[cat] = len(c)
    for j, d in enumerate(c[:40]):
        split = 'D18' if j % 2 == 0 else 'D19'          # alternate -> 20 / 20 per category
        items.append(dict(id=f"{split}-{TAG[cat]}-{j // 2:02d}", split=split, cat=cat, domain=d['domain'], src=d['source'], reference=d['reference'], semantic_family=d['semantic_family'],
                          dev_id=d['id'], token_record_sha256=d['token_record_sha256'], src_sha256=hashlib.sha256(d['source'].encode()).hexdigest(),
                          reference_sha256=hashlib.sha256(d['reference'].encode()).hexdigest()))
assert len({it['dev_id'] for it in items}) == 160 and len({it['semantic_family'] for it in items}) == 160
counts = {s: {c: sum(it['split'] == s and it['cat'] == c for it in items) for c in CATS} for s in ('D18', 'D19')}
assert all(v == 20 for s in counts.values() for v in s.values()), counts
out = dict(task='A89', round='R47.18', pool=dict(path=str(POOL), sha256=sha(POOL), families_total=len({d['semantic_family'] for d in pool}), my_zh=len(pool), provenance='MDEV dev900: admitted isolated dev pool used by R39-R46 (manifest test=false); origin tier not independently verified; NOT the frozen Independent Test; no synthetic fill'),
           salt=SALT, categories=CATS, excluded_d15_dev=sorted(EXCL), counts=counts, shortfall=shortfall, status='LOCKED' if not shortfall else 'PARTIAL', items=items)
(HERE / 'dev_lock.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
pub = json.loads(json.dumps(out))
for it in pub['items']: it['src'] = 'REDACTED_PRIVATE_DEV'; it['reference'] = 'REDACTED_PRIVATE_DEV'
pub['pool']['path'] = 'PRIVATE'
(HERE / 'dev_lock_public.json').write_text(json.dumps(pub, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps(dict(status=out['status'], n=len(items), counts=counts, shortfall=shortfall, dev_lock_sha256=sha(HERE / 'dev_lock.json')), ensure_ascii=False))
for it in items[:3]: print(it['id'], it['domain'], it['src'][:50], '|', it['reference'][:30])
