"""A76: score the R47.14 re-verification (168 items x 10 methods). Writes results.txt, scores.json, errors.json, pending.json.

Per method: field tier (R47.13 strict) and semantic tier (semantic.py) on cross; conflict direction;
retain identity; R47.10 action set. Per seed: direct sum and unit-input-orthogonal vs the joint Rank 2
of the same seed. Three-seed mean and range. Undetermined/ambiguous items go to the research lead.
"""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S

HERE = Path(__file__).resolve().parent
inputs = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
MODES = cfg['methods']; SEEDS = cfg['seeds']; FAM = cfg['methods_per_seed']
assert lock['scoring']['semantic_py'] == hashlib.sha256((HERE / 'semantic.py').read_bytes()).hexdigest(), 'semantic.py drifted from lock'
items = {it['id']: it for it in inputs['items']}

rows = {}
for b, n in inputs['batches'].items():
    rs = [json.loads(l) for l in (HERE / f'{b}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(rs) == n and {r['id'] for r in rs} == {it['id'] for it in inputs['items'] if it['batch'] == b}, b
    for r in rs: rows[r['id']] = r
assert len(rows) == 168
OUTPUT_COUNT = sum(len(r['outputs']) for r in rows.values()); TRUNCATED = sum(len(r['truncated']) for r in rows.values())
MANIFESTS = {r['manifest'] for r in rows.values()}; assert len(MANIFESTS) == 1

V = {}
for i, r in rows.items():
    it = items[i]; V[i] = {}
    for m in MODES:
        y, tr = r['outputs'][m], m in r['truncated']
        if it['set'] == 'cross':
            v = S.verdict(it, y, tr); v['lead'] = S.lead_screen(it, y)
        elif it['set'] == 'conflict':
            v = dict(field=False, verdict=('ok' if S.conflict_ok(it, y) else 'conflict_fail'), tags=[])
        elif it['set'] == 'action':
            ok, why = S.action_verdict(it, y, tr)[:2]; v = dict(field=False, verdict=('ok' if ok else 'action_fail'), tags=[why] if why else [])
        else:
            v = dict(field=False, verdict=('ok' if y == r['outputs']['base'] else 'retain_changed'), tags=[])
        V[i][m] = v

cross = [i for i in items if items[i]['set'] == 'cross']; conflict = [i for i in items if items[i]['set'] == 'conflict']
retain = [i for i in items if items[i]['set'] == 'retain']; action = [i for i in items if items[i]['set'] == 'action']
by = lambda f: [i for i in cross if f(items[i])]
groups = dict(cross=cross, same=by(lambda i: i['same']), distinct=by(lambda i: not i['same']),
              duration_first=by(lambda i: i['order'] == 'duration_first'), amount_first=by(lambda i: i['order'] == 'amount_first'))
for u in cfg['units']: groups[f'unit:{u}'] = by(lambda i, u=u: i['unit'] == u)
for c in cfg['currencies']: groups[f'currency:{c}'] = by(lambda i, c=c: i['cur'] == c)

def agg(ids, m):
    return dict(n=len(ids), strict=sum(V[i][m]['field'] for i in ids), pass_=sum(V[i][m]['verdict'] == 'pass' for i in ids),
                error=sum(V[i][m]['verdict'] == 'error' for i in ids), ambiguous=sum(V[i][m]['verdict'] == 'ambiguous' for i in ids),
                undetermined=sum(V[i][m]['verdict'] == 'undetermined' for i in ids),
                field_error=sum(V[i][m]['verdict'] == 'field_error' for i in ids), truncated=sum(V[i][m]['verdict'] == 'truncated' for i in ids),
                lead=sum(1 for i in ids if V[i][m].get('lead')), give=sum('give_duration' in V[i][m]['tags'] for i in ids),
                pay=sum('pay_duration' in V[i][m]['tags'] for i in ids), cn_numeral=sum(1 for i in ids if V[i][m].get('cn_numeral')))
A = {m: {g: agg(ids, m) for g, ids in groups.items()} for m in MODES}
simple = {m: dict(conflict_ok=sum(V[i][m]['verdict'] == 'ok' for i in conflict), retain_changed=sum(V[i][m]['verdict'] != 'ok' for i in retain),
                  action_ok=sum(V[i][m]['verdict'] == 'ok' for i in action)) for m in MODES}

# unit x order (/16 each) for strict and semantic pass
uo = {m: {u: {o: dict(strict=agg([i for i in cross if items[i]['unit'] == u and items[i]['order'] == o], m)['strict'],
                         pass_=agg([i for i in cross if items[i]['unit'] == u and items[i]['order'] == o], m)['pass_']) for o in cfg['orders']} for u in cfg['units']} for m in MODES}

# paired gains/losses by order (semantic pass) for every non-base method vs the joint Rank 2 of its seed
pairs = {}
for i in cross: pairs.setdefault(items[i]['pair'], {})[items[i]['order']] = i
pair_stats = {}
for m in MODES:
    c = dict(both=0, only_duration_first=0, only_amount_first=0, neither=0)
    for p, dd in pairs.items():
        a, b = V[dd['duration_first']][m]['verdict'] == 'pass', V[dd['amount_first']][m]['verdict'] == 'pass'
        c['both' if a and b else 'only_duration_first' if a else 'only_amount_first' if b else 'neither'] += 1
    pair_stats[m] = dict(c, n=64)

def rec(i, m, ref): return dict(id=i, src=items[i]['src'], out=rows[i]['outputs'][m], out_ref=rows[i]['outputs'][ref], verdict=V[i][m]['verdict'], ref_verdict=V[i][ref]['verdict'], tags=V[i][m]['tags'])
def bad(v): return v not in ('pass', 'ok')
vs = {}
for m in MODES:
    ref = f'r2_s{m.split("_s")[-1]}' if m != 'base' and not m.startswith('r2_') else None
    d = dict()
    if ref:
        for name, ids in (('cross', cross), ('conflict', conflict), ('action', action)):
            d[f'new_errors_{name}'] = [rec(i, m, ref) for i in ids if bad(V[i][m]['verdict']) and not bad(V[i][ref]['verdict'])]
            d[f'fixed_{name}'] = [rec(i, m, ref) for i in ids if not bad(V[i][m]['verdict']) and bad(V[i][ref]['verdict'])]
        d['new_retain_changes'] = [rec(i, m, ref) for i in retain if V[i][m]['verdict'] != 'ok' and V[i][ref]['verdict'] == 'ok']
        d['gains_by_order'] = {o: sum(1 for i in cross if items[i]['order'] == o and V[i][m]['verdict'] == 'pass' and V[i][ref]['verdict'] != 'pass') for o in cfg['orders']}
        d['losses_by_order'] = {o: sum(1 for i in cross if items[i]['order'] == o and V[i][m]['verdict'] != 'pass' and V[i][ref]['verdict'] == 'pass') for o in cfg['orders']}
        d['new_critical'] = len(d['new_errors_cross']) + len(d['new_errors_conflict']) + len(d['new_errors_action']) + len(d['new_retain_changes'])
    d['retain_changed_list'] = [rec(i, m, 'base') for i in retain if V[i][m]['verdict'] != 'ok'] if m != 'base' else []
    d['broke_base_right'] = [rec(i, m, 'base') for i in cross + conflict + action if bad(V[i][m]['verdict']) and not bad(V[i]['base']['verdict'])] if m != 'base' else []
    vs[m] = d

pending = {m: [dict(id=i, src=items[i]['src'], out=rows[i]['outputs'][m], verdict=V[i][m]['verdict'], tags=V[i][m]['tags']) for i in cross if V[i][m]['verdict'] in ('undetermined', 'ambiguous')] for m in MODES}
errors = {m: [dict(id=i, set=items[i]['set'], src=items[i]['src'], out=rows[i]['outputs'][m], verdict=V[i][m]['verdict'], tags=V[i][m]['tags'])
              for s in (cross, conflict, retain, action) for i in s if bad(V[i][m]['verdict']) and not (s is retain and m == 'base')] for m in MODES}

fam = {f: [f'{f}_s{s}' if f != 'r2' else f'r2_s{s}' for s in SEEDS] for f in FAM}
mean_range = {}
for f, ms in fam.items():
    mean_range[f] = {k: dict(values=[A[m]['cross'][k] for m in ms], mean=sum(A[m]['cross'][k] for m in ms) / len(ms), lo=min(A[m]['cross'][k] for m in ms), hi=max(A[m]['cross'][k] for m in ms))
                     for k in ('strict', 'pass_', 'error', 'ambiguous', 'undetermined')}
    for k in ('conflict_ok', 'retain_changed', 'action_ok'):
        vals = [simple[m][k] for m in ms]; mean_range[f][k] = dict(values=vals, mean=sum(vals) / len(vals), lo=min(vals), hi=max(vals))

total_pending = sum(len(pending[m]) for m in MODES)
promo = {}
for f in ('sum', 'orth_unit_input'):
    per_seed = {}
    for s in SEEDS:
        m, ref = f'{f}_s{s}', f'r2_s{s}'
        per_seed[s] = dict(pass_m=A[m]['cross']['pass_'], pass_ref=A[ref]['cross']['pass_'], strict_m=A[m]['cross']['strict'], strict_ref=A[ref]['cross']['strict'],
                           new_critical=vs[m]['new_critical'], conflict_m=simple[m]['conflict_ok'], conflict_ref=simple[ref]['conflict_ok'],
                           action_m=simple[m]['action_ok'], action_ref=simple[ref]['action_ok'], retain_changed=simple[m]['retain_changed'])
    eligible = all(p['pass_m'] >= p['pass_ref'] and p['new_critical'] == 0 and p['retain_changed'] == 0 and p['conflict_m'] >= p['conflict_ref'] and p['action_m'] >= p['action_ref'] for p in per_seed.values())
    promo[f] = dict(per_seed=per_seed, eligible_every_seed=eligible)
if total_pending: decision = 'research_status_pending_review'
elif any(promo[f]['eligible_every_seed'] for f in promo): decision = 'promote_candidate:' + ','.join(f for f in promo if promo[f]['eligible_every_seed'])
else: decision = 'keep_joint_reference_no_promotion'
DECISION = dict(rule='every seed: pass >= joint r2 of the same seed AND zero new critical fact errors; any pending item -> research status',
                pending_total=total_pending, candidates=promo, decision=decision)

scores = dict(round=cfg['round'], input_sha256=lock['inputs_sha256'], manifest=next(iter(MANIFESTS)), output_count=OUTPUT_COUNT, truncated=TRUNCATED,
              methods=MODES, seeds=SEEDS, semantic_rules_sha256=lock['scoring']['semantic_py'], aggregate=A, unit_by_order=uo, simple=simple,
              pairs=pair_stats, vs_joint=vs, mean_range=mean_range, decision=DECISION, pending=pending,
              items={i: dict(set=items[i]['set'], src=items[i]['src'], unit=items[i].get('unit'), cur=items[i].get('cur'), order=items[i].get('order'),
                             scene=items[i].get('scene'), dur=items[i].get('dur'), amt=items[i].get('amt'), act=items[i].get('act'), n=items[i].get('n'),
                             verdict={m: dict(verdict=V[i][m]['verdict'], field=V[i][m]['field'], tags=V[i][m]['tags'], lead=V[i][m].get('lead')) for m in MODES},
                             outputs={m: rows[i]['outputs'][m] for m in MODES}) for i in items})
(HERE / 'scores.json').write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding='utf-8')
(HERE / 'errors.json').write_text(json.dumps(dict(output_count=OUTPUT_COUNT, truncated=TRUNCATED, errors=errors), ensure_ascii=False, indent=1), encoding='utf-8')
(HERE / 'pending.json').write_text(json.dumps(dict(total=total_pending, pending=pending), ensure_ascii=False, indent=1), encoding='utf-8')

L = [f"R47.14 inputs {lock['inputs_sha256']}  outputs {OUTPUT_COUNT}  truncated {TRUNCATED}  semantic rules {lock['scoring']['semantic_py'][:16]}",
     'method           strict/128 pass error ambig undet fielderr | cn | lead give pay | conflict/12 retainchg action/16 | same/64 distinct/64 durfirst/64 amtfirst/64 (strict/pass)',
     'per unit strict/pass (/32): 分钟 小时 天 年   (cn = semantic passes where the strict tier missed only because of Chinese numerals)']
for m in MODES:
    a, s = A[m]['cross'], simple[m]
    L.append(f"{m:16s} {a['strict']:3d} {a['pass_']:3d} {a['error']:3d} {a['ambiguous']:3d} {a['undetermined']:3d} {a['field_error']:3d} | {a['cn_numeral']:2d} | {a['lead']:2d} {a['give']:2d} {a['pay']:2d} | {s['conflict_ok']:2d} {s['retain_changed']:2d} {s['action_ok']:2d} | "
             + ' '.join(f"{A[m][g]['strict']}/{A[m][g]['pass_']}" for g in ('same', 'distinct', 'duration_first', 'amount_first'))
             + ' | ' + ' '.join(f"{A[m]['unit:' + u]['strict']}/{A[m]['unit:' + u]['pass_']}" for u in cfg['units']))
L.append('')
L.append('per currency strict/pass (/16): ' + ' '.join(cfg['currencies']))
for m in MODES: L.append(f"{m:16s} " + ' '.join(f"{A[m]['currency:' + c]['strict']}/{A[m]['currency:' + c]['pass_']}" for c in cfg['currencies']))
L.append('')
L.append('unit x order strict/pass (/16):   分钟[df/af]  小时[df/af]  天[df/af]  年[df/af]')
for m in MODES:
    L.append(f"{m:16s} " + '  '.join(f"{u}:{uo[m][u]['duration_first']['strict']}/{uo[m][u]['duration_first']['pass_']}-{uo[m][u]['amount_first']['strict']}/{uo[m][u]['amount_first']['pass_']}" for u in cfg['units']))
L.append('')
L.append('pairs semantic pass (n=64): both only_duration_first only_amount_first neither')
for m in MODES: p = pair_stats[m]; L.append(f"{m:16s} {p['both']} {p['only_duration_first']} {p['only_amount_first']} {p['neither']}")
L.append('')
L.append('vs joint r2 of same seed: new_err_cross new_err_conflict new_err_action new_retain new_critical | gains df/af losses df/af | broke_base_right')
for m in MODES:
    d = vs[m]
    if m == 'base' or m.startswith('r2_'): L.append(f"{m:16s} (reference) broke_base_right={len(d['broke_base_right'])}"); continue
    L.append(f"{m:16s} {len(d['new_errors_cross'])} {len(d['new_errors_conflict'])} {len(d['new_errors_action'])} {len(d['new_retain_changes'])} {d['new_critical']} | "
             f"{d['gains_by_order']['duration_first']}/{d['gains_by_order']['amount_first']} {d['losses_by_order']['duration_first']}/{d['losses_by_order']['amount_first']} | {len(d['broke_base_right'])}")
L.append('')
L.append('three-seed mean [lo, hi]: strict pass error conflict retain_changed action')
for f in FAM:
    r = mean_range[f]
    L.append(f"{f:16s} {r['strict']['mean']:.1f}[{r['strict']['lo']},{r['strict']['hi']}] {r['pass_']['mean']:.1f}[{r['pass_']['lo']},{r['pass_']['hi']}] {r['error']['mean']:.1f}[{r['error']['lo']},{r['error']['hi']}] "
             f"{r['conflict_ok']['mean']:.1f}[{r['conflict_ok']['lo']},{r['conflict_ok']['hi']}] {r['retain_changed']['mean']:.1f} {r['action_ok']['mean']:.1f}[{r['action_ok']['lo']},{r['action_ok']['hi']}]")
L.append('')
L.append(f"DECISION {decision}  pending_total={total_pending}")
for f in promo: L.append(f"  {f}: eligible_every_seed={promo[f]['eligible_every_seed']} " + ' '.join(f"s{s}:pass{p['pass_m']}/ref{p['pass_ref']} newcrit{p['new_critical']}" for s, p in promo[f]['per_seed'].items()))
L.append('')
for m in MODES:
    L.append(f'--- errors {m} ({len(errors[m])}) ---')
    for e in errors[m]: L.append(f"{e['id']} {e['src']} -> {e['out']} {e['verdict']} {e['tags']}")
for m in MODES:
    for p in pending[m]: L.append(f"PENDING_REVIEW [{m}] {p['id']} {p['src']} -> {p['out']} {p['verdict']} {p['tags']}")
for m in MODES:
    if m == 'base' or m.startswith('r2_'): continue
    for k in ('new_errors_cross', 'new_errors_conflict', 'new_errors_action', 'new_retain_changes'):
        for e in vs[m][k]: L.append(f"NEW vs joint [{m}] {e['id']} {e['src']} -> {e['out']} ({e['verdict']}; r2: {e['out_ref']} {e['ref_verdict']})")
    for e in vs[m]['broke_base_right']: L.append(f"BROKE_BASE_RIGHT [{m}] {e['id']} {e['src']} -> {e['out']} (base: {e['out_ref']})")
(HERE / 'results.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[:L.index(next(x for x in L if x.startswith('--- errors')))]))
