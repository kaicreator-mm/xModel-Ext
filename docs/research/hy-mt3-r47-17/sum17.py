"""R47.17 results summary -> results17.txt (reporting only; decisions follow G17 frozen rules)."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
parts = json.loads((HERE / 'parts.json').read_text(encoding='utf-8'))
I = json.loads((HERE / 'interference.json').read_text(encoding='utf-8'))
R = json.loads((HERE / 'rollback.json').read_text(encoding='utf-8'))
C = json.loads((HERE / 'composition.json').read_text(encoding='utf-8'))
items = I['items']; sets = {s: [it for it in items if it['set'] == s] for s in ('cross', 'currency_only', 'unit_only', 'conflict', 'retain')}
L = ['R47.17 A85-A88  site = L%s %s  (G16)' % (parts['site']['layer'], parts['site']['pos_type']),
     'A85 fits: ' + ' '.join(f"{k}:r{v['rank']}/{v['params']}p/last {v['hist'][-1]['correct']}/{v['hist'][-1]['n']}" for k, v in parts['fits'].items()),
     '', 'A86/D17 (128 items: 64 cross, 16 currency-only, 16 unit-only, 16 conflict, 16 retain) pass/ok counts:',
     'seed  method            cross/64 cur/16 unit/16 conf/16 ret/16']
for s in ('47', '83', '131'):
    V = I['per_seed'][s]['V']
    for m in ('base', f'cur_only_s{s}', f'unit_only_s{s}', f'sum_all_s{s}', f'sum_domain_s{s}', f'joint_s{s}'):
        c = sum(V[it['id']][m] in ('pass', 'ok') for it in sets['cross']); cu = sum(V[it['id']][m] in ('pass', 'ok') for it in sets['currency_only'])
        un = sum(V[it['id']][m] in ('pass', 'ok') for it in sets['unit_only']); cf = sum(V[it['id']][m] in ('pass', 'ok') for it in sets['conflict'])
        rt = sum(V[it['id']][m] in ('pass', 'ok') for it in sets['retain'])
        L.append(f"{s:4s}  {m:17s} {c:3d} {cu:4d} {un:5d} {cf:6d} {rt:5d}")
    both = [it for it in sets['cross'] if V[it['id']][f'cur_only_s{s}'] == 'pass' and V[it['id']][f'unit_only_s{s}'] == 'pass']
    both_broken = [it['id'] for it in both if V[it['id']][f'sum_domain_s{s}'] != 'pass']
    L.append(f"     singles both right {len(both)} -> combined wrong {len(both_broken)} {both_broken}; single-right-combined-wrong {C['single_right_combined_wrong'][s]}")
    fails = {m: [(it['id'], V[it['id']][m]) for it in sets['cross'] if V[it['id']][m] != 'pass'] for m in (f'sum_domain_s{s}', f'joint_s{s}')}
    for m, xs in fails.items(): L.append(f"     {m} fails {len(xs)}: {xs[:12]}")
L += ['', f"A87 rollback: subspace rank {R['subspace']['rank']} n_train {R['subspace']['n_train']} energy_topK {R['subspace']['energy_topK']:.3f}; unload_hash identical {R['unload_hash']['identical']}",
      'projection (relative residual / cos with subspace): ' + ', '.join(f"{k} {v['residual_rel']:.3f}/{v['cos_with_subspace']:.3f}" for k, v in R['projection'].items())]
for s in ('47', '83', '131'):
    t = R['tests'][s]
    L.append(f"seed {s}: reverse_order_equivalent {t['reverse_order_equivalent']}; unload_identical {t['unload_identical']}; retain_changed {t['retain_changed']}; conflict_ok {t['conflict_ok']}")
L += ['', 'G17: ' + json.dumps(C['G17']), 'DECISION: ' + C['decision']]
(HERE / 'results17.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
