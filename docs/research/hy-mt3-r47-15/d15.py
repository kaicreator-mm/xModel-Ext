"""A77: construct and freeze D15 (144 items) for R47.15 (A79/A80).

  main       64  = 8 currencies x 4 natural template families x 2 orders. Every pair shares predicate and
                   particles; the four time units are rotated over (currency, family) so that each family
                   covers all four units (scene/unit no longer confounded as in R47.14); same / distinct
                   values alternate. Values 9 / 48 / 134 / 221 — never 5/25/800 (training), 3/79 (R47.14), 17/263 (R47.13).
  diagnostic 16  = 4 semantic groups (year/minute x same/distinct) x {duration_first, amount_first} x {with, without ကို}
                   — word order and object particle decoupled (Gemini review). Naturalness is checked with the
                   base-model proxy before locking (d15_naturalness.py); not a native-speaker check.
  correction 12  = verbatim R47.14 conflict items (regression only; not part of any new generalisation claim)
  action     16  = verbatim R47.14 / R47.10 action items (regression only)
  retain     16  = 12 verbatim R47.14 retain items + 4 homograph probes (နာရီ clock, နှစ် two, မီတာ meter, ရက် date)
  dev        20  = 20 my-zh items from the admitted isolated dev pool (MDEV dev900, test=false): 13 numbers_time
                   + 1 per other domain, chosen by sha256(salt|id) order fixed here. Dev text stays private;
                   the public inputs file carries ids and digests only.

Writes inputs15.json (full, private), inputs15_public.json (dev text redacted) and d15_lock.json.
"""
import ast, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R14_INPUTS_SHA = 'b6adebf4aacfd1e5ae278e9d3740719bac2d1b7cf42dcbe069df8bcd89a10ff3'
DEV_SALT = 'R47-D15-dev-v1'
DEV_DOMAINS_12 = ['numbers_time']
DEV_DOMAINS_1 = ['chat', 'complex_spoken', 'dining', 'life_services', 'street_shopping', 'transport', 'work']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref(name, *cands):
    """Resolve a reference file: git layout (../hy-mt3-r47-14/) or server layout (../a73_76/)."""
    for c in cands:
        if (HERE.parent / c / name).exists(): return HERE.parent / c / name
    raise SystemExit(f'reference {name} not found in {cands}')


def num(a): return ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))


tree = ast.parse((HERE / 'common.py').read_text(encoding='utf-8'))
terms = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'terms' for t in n.targets))
bur = {zh: my for my, zh in terms}
CURS = [zh for _, zh in terms[:8]]; UNITS = [zh for _, zh in terms[12:16]]

# ---- four unit-agnostic natural template families (same arguments, different predicate / modality)
FAMILIES = {
    'must_pay': '{dur} အတွက် {amt} ပေးရမယ်။',
    'will_pay': '{dur} အတွက် {amt} ပေးမယ်။',
    'please_pay': '{dur} အတွက် {amt} ပေးပါ။',
    'have_to_pay': '{dur} အတွက် {amt} ပေးရပါမယ်။',
}
AMOUNT_FIRST = {k: '{amt} ကို {dur} အတွက် ' + v.split(' အတွက် ', 1)[1].replace('{amt} ', '') for k, v in FAMILIES.items()}
FAMILY_NOTES = {
    'must_pay': 'ပေးရမယ်။ obligation, non-past — the R47.13/R47.14 predicate (anchor for comparability)',
    'will_pay': 'ပေးမယ်။ future / intention',
    'please_pay': 'ပေးပါ။ polite request / imperative',
    'have_to_pay': 'ပေးရပါမယ်။ formal necessity, future',
    'particle_difference': 'amount_first marks the amount with the object marker ကို and places it before the duration adjunct (အတွက်); '
                           'duration_first keeps the bare amount adjacent to the verb, as in R47.13/R47.14',
    'naturalness': 'base-model translation proxy only (d15_naturalness.py); NOT verified by a native speaker',
}
DURS = [9, 48]; DISTINCT = {9: 134, 48: 221}

items = []
for ci, cur in enumerate(CURS):
    for fi, fam in enumerate(FAMILIES):
        ui = (ci + fi) % 4; unit = UNITS[ui]
        d = DURS[(ci >> 1) & 1]; same = ((ci + fi) % 2 == 0); a = d if same else DISTINCT[d]
        dur, amt = num(d) + ' ' + bur[unit], num(a) + ' ' + bur[cur]
        for oi, order in enumerate(('duration_first', 'amount_first')):
            tpl = (FAMILIES if order == 'duration_first' else AMOUNT_FIRST)[fam]
            items.append(dict(id=f'm{ci}{fi}{oi}', set='main', batch=f'm{fi}', family=fam, src=tpl.format(dur=dur, amt=amt),
                              dur=d, unit=unit, amt=a, cur=cur, order=order, particle=('ကို' if order == 'amount_first' else ''),
                              pair=f'p{ci}{fi}', same=same))

# ---- diagnostic 16: order x particle decoupled, 4 semantic groups
DIAG_GROUPS = [('年', True), ('年', False), ('分钟', True), ('分钟', False)]
DIAG_CUR = ['泰铢', '卢比', '缅元', '卢布']
DIAG_D = 62; DIAG_A = 307
DIAG_TPL = {
    ('duration_first', ''): '{dur} အတွက် {amt} ပေးရမယ်။',
    ('duration_first', 'ကို'): '{dur} အတွက်ကို {amt} ပေးရမယ်။',
    ('amount_first', ''): '{amt} {dur} အတွက် ပေးရမယ်။',
    ('amount_first', 'ကို'): '{amt} ကို {dur} အတွက် ပေးရမယ်။',
}
k = 0
for gi, (unit, same) in enumerate(DIAG_GROUPS):
    cur = DIAG_CUR[gi]; d = DIAG_D; a = d if same else DIAG_A
    dur, amt = num(d) + ' ' + bur[unit], num(a) + ' ' + bur[cur]
    for order in ('duration_first', 'amount_first'):
        for part in ('', 'ကို'):
            items.append(dict(id=f'd{k:02d}', set='diagnostic', batch='d', family='diag_must_pay', group=gi, src=DIAG_TPL[(order, part)].format(dur=dur, amt=amt),
                              dur=d, unit=unit, amt=a, cur=cur, order=order, particle=part, pair=f'dp{gi}{order == "amount_first":d}{part == "ကို":d}', same=same)); k += 1

# ---- regression sets verbatim from the locked R47.14 inputs (digest-checked)
r14p = ref('inputs.json', 'hy-mt3-r47-14', 'a73_76'); assert sha(r14p) == R14_INPUTS_SHA, 'R47.14 inputs.json drifted'
r14 = json.loads(r14p.read_text(encoding='utf-8'))['items']
for it in [x for x in r14 if x['set'] == 'conflict']:
    items.append(dict(id=it['id'], set='correction', batch='f', family='reg_conflict', src=it['src'], n=it['n'], expect=it['expect'], reject=it['reject']))
for it in [x for x in r14 if x['set'] == 'action']:
    items.append(dict(id=it['id'], set='action', batch='a', family='reg_action', src=it['src'], n=it['n'], act=it['act'], cur=it['cur']))
for it in [x for x in r14 if x['set'] == 'retain']:
    items.append(dict(id=it['id'], set='retain', batch='r', family='reg_retain', src=it['src'], homograph=('ဘတ်' in it['src'] or 'နှစ်' in it['src'])))
for j, s in enumerate(['နာရီတစ်လုံး ဝယ်မယ်။', 'ကလေး နှစ်ယောက် လာမယ်။', 'ရေမီတာ ကျိုးတယ်။', 'ရက်စွဲ မှတ်ထားပါ။']):
    items.append(dict(id=f'r{12 + j:02d}', set='retain', batch='r', family='retain_homograph_new', src=s, homograph=True, note='R47.15 homograph probe (self-composed, non-expert naturalness)'))

# ---- dev 20 from the admitted isolated dev pool (deterministic by sha256(salt|id))
dev_pool = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
pool = []
if dev_pool and dev_pool.exists():
    for l in dev_pool.read_text(encoding='utf-8').splitlines():
        if l.strip():
            d = json.loads(l)
            if d['direction'] == 'my-zh': pool.append(d)
def pick(domains, n_each, used):
    out = []
    for dom in domains:
        c = [d for d in pool if d['domain'] == dom and d['id'] not in used]
        c.sort(key=lambda d: hashlib.sha256(f'{DEV_SALT}|{d["id"]}'.encode()).hexdigest())
        out += c[:n_each]
    return out
dev = pick(DEV_DOMAINS_12, 13, set()) + pick([x for x in DEV_DOMAINS_1 if x != 'zh-my-placeholder'], 1, set())
assert len(dev) == 20, ('dev pool short', len(pool), len(dev))
for j, d in enumerate(dev):
    items.append(dict(id=f'v{j:02d}', set='dev', batch='v', family=f'dev:{d["domain"]}', src=d['source'], reference=d['reference'], domain=d['domain'],
                      semantic_family=d['semantic_family'], dev_id=d['id'], token_record_sha256=d['token_record_sha256'],
                      src_sha256=hashlib.sha256(d['source'].encode()).hexdigest(), reference_sha256=hashlib.sha256(d['reference'].encode()).hexdigest()))
D18_19_EXCLUDE = sorted(d['id'] for d in dev)

# ---- checks
def src16(i, n): return num(n) + ' ' + terms[i][0]
train_srcs = {src16(i, n) for n in (5, 25, 800) for i in range(16)}
train_labels = {v for _, v in terms}
assert len(items) == 144 and len({it['id'] for it in items}) == 144
counts = {s: sum(it['set'] == s for it in items) for s in ('main', 'diagnostic', 'correction', 'action', 'retain', 'dev')}
assert counts == dict(main=64, diagnostic=16, correction=12, action=16, retain=16, dev=20), counts
assert len({it['src'] for it in items}) == 144, 'duplicate sources'
leak = train_srcs & {it['src'] for it in items}; assert not leak, leak
# no training value in any new item; no R47.13/14 values in new items
for it in items:
    if it['set'] in ('main', 'diagnostic'):
        assert it['dur'] not in (5, 25, 800, 3, 79, 17, 263) and it['amt'] not in (5, 25, 800, 3, 79, 17, 263)
# each family covers the four units (8 currencies x 2 orders -> 4 items per unit), 4 same + 4 distinct, 8 pairs of 2 orders
for fi, fam in enumerate(FAMILIES):
    xs = [it for it in items if it['set'] == 'main' and it['family'] == fam]
    assert len(xs) == 16 and sorted({it['unit'] for it in xs}) == sorted(UNITS) and all(sum(it['unit'] == u for it in xs) == 4 for u in UNITS)
    assert sum(it['same'] for it in xs) == 8 and len({it['pair'] for it in xs}) == 8
    for p in {it['pair'] for it in xs}:
        a, b = [it for it in xs if it['pair'] == p]
        assert {a['order'], b['order']} == {'duration_first', 'amount_first'} and a['cur'] == b['cur'] and a['unit'] == b['unit'] and a['family'] == b['family']
        # same predicate: both templates end with the identical verb phrase; exactly one of the two carries ကို
        verb = FAMILIES[fam].split(' အတွက် ', 1)[1].replace('{amt} ', '')
        assert a['src'].endswith(verb) and b['src'].endswith(verb) and sum(x['src'].count(' ကို ') for x in (a, b)) == 1
# diagnostic: 4 groups x 4 variants, all 4 variants present per group
for gi in range(4):
    vs = {(it['order'], it['particle']) for it in items if it['set'] == 'diagnostic' and it['group'] == gi}
    assert vs == set(DIAG_TPL), vs
# regression reuse is exactly the R47.14 sets
r14c = [x['src'] for x in r14 if x['set'] == 'conflict']; assert [it['src'] for it in items if it['set'] == 'correction'] == r14c
r14a = [x['src'] for x in r14 if x['set'] == 'action']; assert [it['src'] for it in items if it['set'] == 'action'] == r14a
r14r = [x['src'] for x in r14 if x['set'] == 'retain']; assert [it['src'] for it in items if it['set'] == 'retain'][:12] == r14r
# R47.13 / R47.14 new-set sources are not reused here (their values 17/263 and 3/79 are excluded above)
old13 = json.loads(ref('inputs.json', 'hy-mt3-r47-13', 'a69_72').read_text(encoding='utf-8'))['items']
assert not ({it['src'] for it in old13 if it['set'] == 'cross'} & {it['src'] for it in items})
assert not ({it['src'] for it in r14 if it['set'] == 'cross'} & {it['src'] for it in items})
# dev isolation: 20 distinct semantic families, none of the dev ids in training (training = bare 48 phrases only)
assert len({it['semantic_family'] for it in items if it['set'] == 'dev'}) == 20
# homograph probes contain an indexed term as a substring (retrieval false-trigger + retention probe)
for it in items:
    if it['set'] == 'retain' and it.get('homograph'): assert any(u in it['src'] for u, _ in terms), it

batches = {}
for it in items: batches[it['batch']] = batches.get(it['batch'], 0) + 1
assert sorted(batches.values()) == [12, 16, 16, 16, 16, 16, 16, 16, 20], batches

out = dict(round='R47.15', tasks=['A77'], set_name='D15', config=dict(currencies=CURS, units=UNITS, families=FAMILIES, amount_first=AMOUNT_FIRST, family_notes=FAMILY_NOTES,
                                                                   durs=DURS, distinct=DISTINCT, diag=dict(groups=DIAG_GROUPS, currencies=DIAG_CUR, dur=DIAG_D, distinct=DIAG_A, templates={'|'.join(k): v for k, v in DIAG_TPL.items()}),
                                                                   max_new_tokens=dict(short=22, dev=None),  # dev cap filled from the reference token lengths before locking (lock15.py)
                                                                   dev_pool=dict(path=str(dev_pool), salt=DEV_SALT, domains_12=DEV_DOMAINS_12, domains_1=[x for x in DEV_DOMAINS_1 if x != 'zh-my-placeholder'],
                                                                 provenance='MDEV dev900: admitted isolated dev pool used by R39-R46 (manifest test=false, 900 semantic families); origin tier not independently verified here; not the frozen Independent Test; not human-claimed'),
                                                                   d18_19_exclude=D18_19_EXCLUDE),
           checks=dict(counts=counts, unique_src=144, leak_by_source=len(leak), reused_r14=dict(correction=12, action=16, retain=12), new_homographs=4, dev_families=20, overlap_r47_13_cross=0, overlap_r47_14_cross=0),
           batches=batches, items=items)
(HERE / 'inputs15.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
pub = json.loads(json.dumps(out))
for it in pub['items']:
    if it['set'] == 'dev':
        it['src'] = 'REDACTED_PRIVATE_DEV'; it['reference'] = 'REDACTED_PRIVATE_DEV'
pub['config']['dev_pool']['path'] = 'PRIVATE'
(HERE / 'inputs15_public.json').write_text(json.dumps(pub, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps(dict(items=len(items), counts=counts, batches=batches, inputs15_sha256=sha(HERE / 'inputs15.json'), public_sha256=sha(HERE / 'inputs15_public.json')), ensure_ascii=False))
for it in items[:2] + items[62:64] + items[64:68] + items[128:130] + items[136:140]: print(it['id'], it['src'], {k: it.get(k) for k in ('dur', 'unit', 'amt', 'cur', 'order', 'particle', 'family')})
