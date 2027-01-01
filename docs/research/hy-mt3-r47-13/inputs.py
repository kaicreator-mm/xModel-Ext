"""A69 freeze inputs for R47.13 (A69-A72).

Writes inputs.json and input_sha256.txt. Must be run and locked before any formal inference.
Term table, Burmese digits and the 12 conflict / 12 retain sources are single-sourced from
the reference a65_68 package (common.py, eval.py); nothing is retyped here.
"""
import ast, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def num(a): return ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))


# common.py loads the 1.8B model at import time; read its term table without importing.
_tree = ast.parse((HERE / 'common.py').read_text(encoding='utf-8'))
terms = next(ast.literal_eval(n.value) for n in _tree.body
            if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'terms' for t in n.targets))


def src(i, n): return num(n) + ' ' + terms[i][0]


bur = {zh: my for my, zh in terms}

# Paired templates: same predicate, tense and obligation; only order differs.
# amount_first needs the object marker ကို because the object precedes the duration adjunct.
TEMPLATES = {
    'duration_first': '{dur} အတွက် {amt} ပေးရမယ်။',
    'amount_first': '{amt} ကို {dur} အတွက် ပေးရမယ်။',
}
TEMPLATE_NOTES = {
    'shared_predicate': 'ပေးရမယ်။ (must pay; obligation, non-past) is identical in both templates',
    'duration_marker': 'အတွက် (for) marks the duration adjunct in both templates',
    'particle_difference': 'amount_first puts the amount before the duration adjunct, so it takes the object marker ကို; duration_first keeps the bare object adjacent to the verb, exactly as the R47.12 template {dur} အတွက် {amt} ပေးရမယ်။',
    'equivalence': 'both templates assert: one must pay {amt} for {dur}; same arguments, tense, modality',
}


def reference_sets():
    """Re-derive conflict/retain from the reference eval.py body (no model import)."""
    ref_py = HERE / 'ref_a65_68' / 'eval.py'
    assert sha(ref_py) == CFG['sha256']['eval.py'], 'reference eval.py digest mismatch'
    body = ref_py.read_text(encoding='utf-8').split('\ngroup=sys.argv[1]')[0].split('import sys\n', 1)[1]
    ns = dict(terms=terms, num=num, src=src)
    exec(body, ns)
    return ns['conflict'], ns['retain']


conflict_ref, retain_ref = reference_sets()

items = []
for ci, cur in enumerate(CFG['currencies']):
    for ui, unit in enumerate(CFG['units']):
        for vi, (d, a) in enumerate(CFG['values']):
            for oi, order in enumerate(CFG['orders']):
                dur, amt = num(d) + ' ' + bur[unit], num(a) + ' ' + bur[cur]
                items.append(dict(id=f'x{ci}{ui}{vi}{oi}', set='cross', batch=f'c{ci}',
                                  src=TEMPLATES[order].format(dur=dur, amt=amt),
                                  dur=d, unit=unit, amt=a, cur=cur, order=order,
                                  pair=f'p{ci}{ui}{vi}', same=(d == a)))
for k, (s, n, v, q) in enumerate(conflict_ref):
    # reference tuple is (src, n, negated_currency, asserted_currency)
    items.append(dict(id=f'f{k:02d}', set='conflict', batch='f', src=s, n=n, expect=q, reject=v))
for k, s in enumerate(retain_ref):
    items.append(dict(id=f'r{k:02d}', set='retain', batch='r', src=s))

cross = [it for it in items if it['set'] == 'cross']
checks = {}
checks['cross_count'] = len(cross); assert len(cross) == CFG['counts']['cross'] == 128
checks['pairs'] = len({it['pair'] for it in cross}); assert checks['pairs'] == 64
checks['cross_unique_src'] = len({it['src'] for it in cross}); assert checks['cross_unique_src'] == 128
checks['ids_unique'] = len({it['id'] for it in items}); assert checks['ids_unique'] == 152
checks['src_unique_all'] = len({it['src'] for it in items}); assert checks['src_unique_all'] == 152
assert len([it for it in items if it['set'] == 'conflict']) == CFG['counts']['conflict'] == 12
assert len([it for it in items if it['set'] == 'retain']) == CFG['counts']['retain'] == 12
# no training duplicates: common.py trains on src(i,n) for n in (5,25,800), all 16 terms
assert '(5,25,800)' in (HERE / 'common.py').read_text(encoding='utf-8')
train_vals = (5, 25, 800)
train_srcs = {src(i, n) for n in train_vals for i in range(16)}
checks['train_overlap'] = len(train_srcs & {it['src'] for it in items}); assert checks['train_overlap'] == 0
checks['value_overlap_train'] = sorted(({it['dur'] for it in cross} | {it['amt'] for it in cross}) & set(train_vals))
assert not checks['value_overlap_train']
# R47.12 cross values (41, 286) are distinct from this round's (17, 263)
assert not {41, 286} & {17, 263}

batches = {}
for it in items: batches[it['batch']] = batches.get(it['batch'], 0) + 1
assert sorted(batches) == sorted([f'c{i}' for i in range(8)] + ['f', 'r'])

out = dict(round=CFG['round'], tasks=CFG['tasks'], config_sha256=sha(HERE / 'config.json'),
           common_sha256=sha(HERE / 'common.py'), ref_eval_sha256=CFG['sha256']['eval.py'],
           currencies=CFG['currencies'], units=CFG['units'], values=CFG['values'], orders=CFG['orders'],
           methods=CFG['methods'], max_new_tokens=22,
           templates=TEMPLATES, template_notes=TEMPLATE_NOTES, terms=terms,
           checks=checks, batches=batches, items=items)
(HERE / 'inputs.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
(HERE / 'input_sha256.txt').write_text(sha(HERE / 'inputs.json') + '\n')
print(json.dumps(dict(input_sha256=sha(HERE / 'inputs.json'), items=len(items), batches=batches, checks=checks), ensure_ascii=False, indent=1))
for it in items[:3] + items[128:130] + items[140:142]: print(it['id'], it['src'])
