"""A74: freeze the R47.14 re-verification set (168 items) and lock inputs, labels and scoring digests.

128 cross  = 8 currencies x 4 time units x {(3,3),(3,79)} x 2 orders, each in a natural scene tied to
             its unit (年→合同, 天→住宿, 小时→租赁, 分钟→停车); both orders of a pair share the predicate
             ပေးရမယ်။ (must pay). Values: duration 3, amount 3 or 79 — never in training (5/25/800).
 12 conflict + 12 retain = verbatim from the reference a65_68 eval.py
 16 action  = verbatim from the reference a57_60 eval.py (R47.10 action regression)
Writes inputs.json, input_sha256.txt and lock.json (inputs + labels + scoring code digests).
The R47.13 128 are not reused here; they are diagnosis-only (A73).
"""
import ast, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def num(a): return ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))


tree = ast.parse((HERE / 'common.py').read_text(encoding='utf-8'))
terms = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'terms' for t in n.targets))
def src(i, n): return num(n) + ' ' + terms[i][0]
bur = {zh: my for my, zh in terms}

SCENE = {'年': ('合同', 'စာချုပ်'), '天': ('住宿', 'ဟိုတယ်'), '小时': ('租赁', 'ငှားရမ်းမှု'), '分钟': ('停车', 'ကားရပ်ခြင်း')}
TEMPLATES = {
    'duration_first': '{dur} {scene}အတွက် {amt} ပေးရမယ်။',
    'amount_first': '{amt} ကို {dur} {scene}အတွက် ပေးရမယ်။',
}
TEMPLATE_NOTES = {
    'shared_predicate': 'ပေးရမယ်။ (must pay; obligation, non-past) is identical in both templates',
    'scene_noun': 'the scene noun follows the duration phrase and is marked by အတွက် (for): {dur} {scene} အတွက်',
    'particle_difference': 'amount_first puts the amount before the scene phrase, so it takes the object marker ကို; duration_first keeps the bare object adjacent to the verb',
    'naturalness_proxy': 'base-model translations of two candidates per unit were compared before locking (a74_scene_smoke.json); non-expert check',
}

items = []
for ci, cur in enumerate(CFG['currencies']):
    for ui, unit in enumerate(CFG['units']):
        for vi, (d, a) in enumerate(CFG['values']):
            for oi, order in enumerate(CFG['orders']):
                dur, amt = num(d) + ' ' + bur[unit], num(a) + ' ' + bur[cur]
                items.append(dict(id=f'y{ci}{ui}{vi}{oi}', set='cross', batch=f'c{ci}',
                                  src=TEMPLATES[order].format(dur=dur, amt=amt, scene=SCENE[unit][1]),
                                  dur=d, unit=unit, amt=a, cur=cur, order=order, scene=SCENE[unit][0],
                                  pair=f'q{ci}{ui}{vi}', same=(d == a)))

# reference sets, re-derived from the digest-checked reference scripts (no model import)
ref65 = HERE / 'ref_a65_68' / 'eval.py'; assert sha(ref65) == CFG['sha256']['ref_a65_68/eval.py']
ns = dict(terms=terms, num=num, src=src)
exec(ref65.read_text(encoding='utf-8').split('\ngroup=sys.argv[1]')[0].split('import sys\n', 1)[1], ns)
for k, (s, n, v, q) in enumerate(ns['conflict']):   # (src, n, negated_currency, asserted_currency)
    items.append(dict(id=f'f{k:02d}', set='conflict', batch='f', src=s, n=n, expect=q, reject=v))
for k, s in enumerate(ns['retain']):
    items.append(dict(id=f'r{k:02d}', set='retain', batch='r', src=s))
ref57 = HERE / 'ref_a57_60' / 'eval.py'; assert sha(ref57) == CFG['sha256']['ref_a57_60/eval.py']
body = ref57.read_text(encoding='utf-8').split('\naction=[]', 1)[1].split('\nsets.update(action=action', 1)[0]
ns2 = dict(terms=terms, num=num, src=src); exec('action=[]' + body, ns2)
for k, tup in enumerate(ns2['action']):
    s, n, act = tup[0], tup[1], tup[2]
    items.append(dict(id=f'a{k:02d}', set='action', batch='a', src=s, n=n, act=act, cur=(tup[3] if len(tup) > 3 else None)))
assert len(ns2['action']) == 16

# ---- checks
cross = [it for it in items if it['set'] == 'cross']
assert len(cross) == CFG['counts']['cross'] == 128
assert len({it['pair'] for it in cross}) == 64 and len({it['src'] for it in cross}) == 128
assert len({it['id'] for it in items}) == 168 == len({it['src'] for it in items})
for s, k in CFG['counts'].items(): assert len([it for it in items if it['set'] == s]) == k, s
for i in range(0, 128, 2):   # each pair: same currency/unit/values, both end in the shared predicate, differ only in order
    a, b = items[i], items[i + 1]
    assert (a['cur'], a['unit'], a['dur'], a['amt'], a['pair']) == (b['cur'], b['unit'], b['dur'], b['amt'], b['pair'])
    assert a['src'].endswith('ပေးရမယ်။') and b['src'].endswith('ပေးရမယ်။') and {a['order'], b['order']} == set(CFG['orders'])
# leak check by source text: training phrases are src(i,n) for n in (5,25,800); R47.13 cross values 17/263
assert '(5,25,800)' in (HERE / 'common.py').read_text(encoding='utf-8')
train_srcs = {src(i, n) for n in (5, 25, 800) for i in range(16)}
leak_src = len(train_srcs & {it['src'] for it in items}); assert leak_src == 0
assert not ({it['dur'] for it in cross} | {it['amt'] for it in cross}) & {5, 25, 800, 17, 263}
# leak check by template family: the training labels are single terms (no sentence template); the
# only trained sentence templates (R47.9 multi/joint adapters) are not used in this round.
old13 = json.loads((Path(sys.argv[1]).resolve() / 'inputs.json').read_text(encoding='utf-8')) if len(sys.argv) > 1 else None
if old13:
    old_src = {it['src'] for it in old13['items']}
    old13_overlap = len(old_src & {it['src'] for it in cross + [x for x in items if x['set'] == 'action']})   # new sets only
    reused = len(old_src & {it['src'] for it in items if it['set'] in ('conflict', 'retain')})                 # intentionally reused
    assert old13_overlap == 0 and reused == 24, (old13_overlap, reused)
else: old13_overlap = 'NOT_RUN'

batches = {}
for it in items: batches[it['batch']] = batches.get(it['batch'], 0) + 1
assert sorted(batches.values()) == [12, 12] + [16] * 9

out = dict(round=CFG['round'], tasks=CFG['tasks'], config_sha256=sha(HERE / 'config.json'), common_sha256=sha(HERE / 'common.py'),
           currencies=CFG['currencies'], units=CFG['units'], values=CFG['values'], orders=CFG['orders'], methods=CFG['methods'],
           seeds=CFG['seeds'], methods_per_seed=CFG['methods_per_seed'], max_new_tokens=CFG['max_new_tokens'],
           scenes={u: SCENE[u][0] for u in CFG['units']}, scenes_burmese={u: SCENE[u][1] for u in CFG['units']},
           templates=TEMPLATES, template_notes=TEMPLATE_NOTES, terms=terms,
           checks=dict(cross=128, pairs=64, unique_src=168, leak_by_source=leak_src, overlap_r47_13_new_sets=old13_overlap, reused_conflict_retain_from_r47_13=(reused if old13 else 'NOT_RUN'),
                       template_family='training labels are bare terms; no sentence template in training', action_from_ref=16),
           batches=batches, items=items)
(HERE / 'inputs.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
(HERE / 'input_sha256.txt').write_text(sha(HERE / 'inputs.json') + '\n')
lock = dict(round=CFG['round'], inputs_sha256=sha(HERE / 'inputs.json'), config_sha256=sha(HERE / 'config.json'),
            scoring=dict(semantic_py=sha(HERE / 'semantic.py'), score_py=sha(HERE / 'score14.py')),
            labels='conflict: expect=asserted reject=negated (verified against ref_a65_68/eval.py); action: n/act/cur from ref_a57_60/eval.py')
(HERE / 'lock.json').write_text(json.dumps(lock, indent=1, sort_keys=True) + '\n')
print(json.dumps(dict(input_sha256=lock['inputs_sha256'], items=len(items), batches=batches, checks=out['checks']), ensure_ascii=False, indent=1))
for it in items[:2] + items[62:64] + items[128:130] + items[140:142] + items[152:154]: print(it['id'], it['src'])
