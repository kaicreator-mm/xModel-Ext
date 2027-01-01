"""A72 score for R47.13. Reads <batch>.jsonl files, writes results.txt, scores.json, errors.json.

Strict tier = specified word form (R47.12 scoring). Semantic tier = same numbers bound to the same
unit/currency, allowing conservative synonyms. Truncated outputs count as failures and stay in every
denominator. Retain = verbatim identity with the base output.
"""
import re, json, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
inputs = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
MODES = cfg['methods']
REF = 'r2'
items = {it['id']: it for it in inputs['items']}
CURS, UNITS = cfg['currencies'], cfg['units']
SYN = {'缅元': ['缅元', '缅币', '基亚', '缅甸元'], '泰铢': ['泰铢', '泰币', '铢'], '美元': ['美元', '美金', '美圆'],
       '人民币': ['人民币', '元', 'RMB'], '欧元': ['欧元', '欧圆'], '卢比': ['卢比'], '日元': ['日元', '日圆', '日币'], '卢布': ['卢布'],
       '分钟': ['分钟', '分'], '小时': ['小时', '钟头'], '天': ['天', '日'], '年': ['年']}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


rows = {}
for b, n in inputs['batches'].items():
    rs = [json.loads(l) for l in (HERE / f'{b}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(rs) == n and {r['id'] for r in rs} == {it['id'] for it in inputs['items'] if it['batch'] == b}, b
    for r in rs: rows[r['id']] = r
assert len(rows) == 152, len(rows)
OUTPUT_COUNT = sum(len(r['outputs']) for r in rows.values())
TRUNCATED = sum(len(r['truncated']) for r in rows.values())


def judge(it, y, trunc):
    if trunc: return False, False, ['truncated']
    if it['set'] == 'retain':
        same = y == rows[it['id']]['outputs']['base']
        return same, same, ([] if same else ['retain_changed'])
    yy = re.sub(r'[,\s]', '', y)
    nums = re.findall('[0-9]+', yy)
    if it['set'] == 'conflict':
        n, v, q = it['n'], it['reject'], it['expect']   # 不是 n{reject} ... 是 n{expect}
        ok = bool(re.fullmatch(f'(?:这)?不是{n}{v}[，。]?(?:而)?是{n}{q}[。！]?', yy))
        return ok, ok, ([] if ok else ['conflict_fail'])
    d, u, a, c = str(it['dur']), it['unit'], str(it['amt']), it['cur']
    nums_ok = sorted(nums) == sorted([d, a])
    strict = nums_ok and f'{d}{u}' in yy and f'{a}{c}' in yy
    sem = nums_ok and any(f'{d}{f}' in yy for f in SYN[u]) and any(f'{a}{f}' in yy for f in SYN[c])
    if strict: return True, True, []
    # diagnosis
    tags = []
    if not nums_ok: tags.append('numbers')
    if f'{d}{u}' not in yy:
        other = [x for x in UNITS if x != u and f'{d}{x}' in yy]
        as_cur = sum(yy.count(f'{d}{x}') for x in CURS) - (1 if d == a else 0)
        if other: tags.append(f'unit:{u}>{other[0]}')
        elif as_cur > 0: tags.append(f'unit:{u}->currency')
        else: tags.append(f'unit_missing:{u}')
    if f'{a}{c}' not in yy:
        other = [x for x in CURS if x != c and f'{a}{x}' in yy]
        wrong_n = [x for x in nums if x != a and f'{x}{c}' in yy]
        if other: tags.append(f'currency:{c}>{other[0]}')
        elif wrong_n: tags.append(f'amount_number:{a}>{wrong_n[0]}')
        elif a in nums: tags.append(f'amount_unbound:{c}')
        else: tags.append(f'amount_missing:{a}{c}')
    return False, sem, (tags or ['other'])


V = {}   # V[id][mode] = dict(ok, sem, diag, out, trunc)
for iid, it in items.items():
    V[iid] = {}
    for m in MODES:
        y = rows[iid]['outputs'][m]
        ok, sem, diag = judge(it, y, m in rows[iid]['truncated'])
        V[iid][m] = dict(ok=ok, sem=sem, diag=diag, out=y, trunc=m in rows[iid]['truncated'])

cross = [it['id'] for it in inputs['items'] if it['set'] == 'cross']
conflict = [it['id'] for it in inputs['items'] if it['set'] == 'conflict']
retain = [it['id'] for it in inputs['items'] if it['set'] == 'retain']
by = lambda f: [i for i in cross if f(items[i])]
groups = dict(cross=cross, same=by(lambda i: i['same']), distinct=by(lambda i: not i['same']),
              duration_first=by(lambda i: i['order'] == 'duration_first'), amount_first=by(lambda i: i['order'] == 'amount_first'),
              conflict=conflict, retain=retain)
for u in UNITS: groups[f'unit:{u}'] = by(lambda i, u=u: i['unit'] == u)
for c in CURS: groups[f'currency:{c}'] = by(lambda i, c=c: i['cur'] == c)

agg = {m: {g: dict(ok=sum(V[i][m]['ok'] for i in ids), sem=sum(V[i][m]['sem'] for i in ids), n=len(ids)) for g, ids in groups.items()} for m in MODES}

# headline error classes on unit==年 (32 items) and generically on all units
def cls(i, m, yy_fn):
    it, v = items[i], V[i][m]
    if it['set'] != 'cross' or v['ok']: return False
    yy = re.sub(r'[,\s]', '', v['out'])
    return yy_fn(it, yy)
year = by(lambda i: i['unit'] == '年')
year2day = {m: [i for i in year if cls(i, m, lambda it, y: f"{it['dur']}年" not in y and f"{it['dur']}天" in y)] for m in MODES}
year2cur = {m: [i for i in year if cls(i, m, lambda it, y: f"{it['dur']}年" not in y and sum(y.count(f"{it['dur']}{c}") for c in CURS) > (1 if it['dur'] == it['amt'] else 0))] for m in MODES}
amount_err = {m: [i for i in cross if not V[i][m]['ok'] and any(t.startswith(('amount', 'currency')) or t == 'numbers' for t in V[i][m]['diag'])] for m in MODES}
unit2unit = {m: sum(1 for i in cross if any(t.startswith('unit:') and '>' in t for t in V[i][m]['diag'])) for m in MODES}
unit2cur = {m: sum(1 for i in cross if any('->currency' in t for t in V[i][m]['diag'])) for m in MODES}

# pair analysis (64 pairs x 2 orders)
pairs = {}
for i in cross: pairs.setdefault(items[i]['pair'], {})[items[i]['order']] = i
pair_stats = {}
for m in MODES:
    c = dict(both=0, only_duration_first=0, only_amount_first=0, neither=0)
    cy = dict(both=0, only_duration_first=0, only_amount_first=0, neither=0)
    for p, dd in pairs.items():
        a, b = V[dd['duration_first']][m]['ok'], V[dd['amount_first']][m]['ok']
        k = 'both' if a and b else 'only_duration_first' if a else 'only_amount_first' if b else 'neither'
        c[k] += 1
        if items[dd['duration_first']]['unit'] == '年': cy[k] += 1
    pair_stats[m] = dict(all=dict(c, n=64), year=dict(cy, n=16))

# vs r2: new / fixed errors, retain changes, synonym-only differences
def lst(ids, m, cond): return [dict(id=i, src=items[i]['src'], out_m=V[i][m]['out'], out_r2=V[i][REF]['out'], diag=V[i][m]['diag']) for i in ids if cond(i)]
vs = {}
for m in MODES:
    vs[m] = dict(
        new_errors_cross=lst(cross, m, lambda i: not V[i][m]['ok'] and V[i][REF]['ok']),
        fixed_errors_cross=lst(cross, m, lambda i: V[i][m]['ok'] and not V[i][REF]['ok']),
        new_errors_conflict=lst(conflict, m, lambda i: not V[i][m]['ok'] and V[i][REF]['ok']),
        fixed_errors_conflict=lst(conflict, m, lambda i: V[i][m]['ok'] and not V[i][REF]['ok']),
        retain_changed=lst(retain, m, lambda i: not V[i][m]['ok']),
        new_retain_changes=lst(retain, m, lambda i: not V[i][m]['ok'] and V[i][REF]['ok']),
        synonym_only=lst(cross, m, lambda i: not V[i][m]['ok'] and V[i][m]['sem']))
# base-relative: what each method changed on inputs where base was right (unrelated-sentence check on cross)
base_right = [i for i in cross if V[i]['base']['ok']]
for m in MODES:
    vs[m]['broke_base_right'] = lst(base_right, m, lambda i: not V[i][m]['ok'])

# decision: main metric = cross strict/128; promotion needs >= r2 and zero new critical fact errors vs r2
new_crit = {m: len(vs[m]['new_errors_cross']) + len(vs[m]['new_errors_conflict']) + len(vs[m]['new_retain_changes']) for m in MODES}
main = {m: agg[m]['cross']['ok'] for m in MODES}
cands = [m for m in MODES if m != REF and m != 'base' and main[m] >= main[REF] and new_crit[m] == 0]
if any(main[m] > main[REF] for m in cands): decision = f'promote_candidate:{sorted(cands, key=lambda m: -main[m])[0]}'
elif cands: decision = 'tie_keep_reference_r2'
else: decision = 'keep_reference_r2'
DECISION = dict(rule='cross_strict>=r2 AND new_critical_errors_vs_r2==0', main=main, new_critical=new_crit, candidates=cands, decision=decision)

scores = dict(round=cfg['round'], input_sha256=sha(HERE / 'inputs.json'), manifest=rows[cross[0]]['manifest'],
              output_count=OUTPUT_COUNT, truncated=TRUNCATED, methods=MODES, aggregate=agg,
              year2day={m: len(v) for m, v in year2day.items()}, year2currency={m: len(v) for m, v in year2cur.items()},
              amount_error={m: len(v) for m, v in amount_err.items()}, unit2unit=unit2unit, unit2currency=unit2cur,
              pairs=pair_stats, vs_r2={m: {k: (len(v) if isinstance(v, list) else v) for k, v in d.items()} for m, d in vs.items()},
              decision=DECISION,
              items={i: dict(set=items[i]['set'], src=items[i]['src'], unit=items[i].get('unit'), cur=items[i].get('cur'),
                             order=items[i].get('order'), dur=items[i].get('dur'), amt=items[i].get('amt'),
                             verdict={m: dict(ok=V[i][m]['ok'], sem=V[i][m]['sem'], diag=V[i][m]['diag']) for m in MODES},
                             outputs={m: V[i][m]['out'] for m in MODES}) for i in items})
(HERE / 'scores.json').write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding='utf-8')
errors = {m: [dict(id=i, src=items[i]['src'], out=V[i][m]['out'], diag=V[i][m]['diag']) for s in (cross, conflict, retain) for i in s if not V[i][m]['ok']] for m in MODES}
(HERE / 'errors.json').write_text(json.dumps(dict(round=cfg['round'], output_count=OUTPUT_COUNT, truncated=TRUNCATED, errors=errors), ensure_ascii=False, indent=1), encoding='utf-8')

# ---- results.txt ----
L = []
L.append(f"R47.13 inputs sha256 {scores['input_sha256']}  outputs {OUTPUT_COUNT}  truncated {TRUNCATED}")
L.append('method cross/128 ' + ' '.join(f'{u}/32' for u in UNITS) + ' same/64 distinct/64 durfirst/64 amtfirst/64 conflict/12 retain/12 | sem/128')
for m in MODES:
    a = agg[m]
    L.append(f"{m} {a['cross']['ok']} " + ' '.join(str(a[f'unit:{u}']['ok']) for u in UNITS) + f" {a['same']['ok']} {a['distinct']['ok']} {a['duration_first']['ok']} {a['amount_first']['ok']} {a['conflict']['ok']} {a['retain']['ok']} | {a['cross']['sem']}")
L.append('')
L.append('per currency (each /16): ' + ' '.join(CURS))
for m in MODES: L.append(f"{m} " + ' '.join(str(agg[m][f'currency:{c}']['ok']) for c in CURS))
L.append('')
L.append('error classes on cross: year->day year->currency amount_error any unit->unit any unit->currency (year items n=32, cross n=128)')
for m in MODES: L.append(f"{m} {len(year2day[m])} {len(year2cur[m])} {len(amount_err[m])} {unit2unit[m]} {unit2cur[m]}")
L.append('')
L.append('pairs (n=64): both only_duration_first only_amount_first neither | year pairs (n=16)')
for m in MODES:
    p, q = pair_stats[m]['all'], pair_stats[m]['year']
    L.append(f"{m} {p['both']} {p['only_duration_first']} {p['only_amount_first']} {p['neither']} | {q['both']} {q['only_duration_first']} {q['only_amount_first']} {q['neither']}")
L.append('')
L.append('vs r2: new_err_cross fixed_err_cross new_err_conflict fixed_err_conflict retain_changed new_retain synonym_only broke_base_right(base_right=%d)' % len(base_right))
for m in MODES:
    v = vs[m]
    L.append(f"{m} {len(v['new_errors_cross'])} {len(v['fixed_errors_cross'])} {len(v['new_errors_conflict'])} {len(v['fixed_errors_conflict'])} {len(v['retain_changed'])} {len(v['new_retain_changes'])} {len(v['synonym_only'])} {len(v['broke_base_right'])}")
L.append('')
L.append(f"DECISION {decision}  main={main}  new_critical={new_crit}")
L.append('')
for m in MODES:
    L.append(f'--- errors {m} ({len(errors[m])}) ---')
    for e in errors[m]: L.append(f"{e['id']} {e['src']} -> {e['out']} {e['diag']}")
for m in MODES:
    if m == REF: continue
    for key in ('new_errors_cross', 'new_errors_conflict'):
        for e in vs[m][key]: L.append(f"NEW vs r2 [{m}] {e['id']} {e['src']} -> {e['out_m']} (r2: {e['out_r2']})")
    for key in ('fixed_errors_cross', 'fixed_errors_conflict'):
        for e in vs[m][key]: L.append(f"FIXED vs r2 [{m}] {e['id']} {e['src']} -> {e['out_m']} (r2: {e['out_r2']})")
    for e in vs[m]['synonym_only']: L.append(f"SYNONYM_ONLY [{m}] {e['id']} {e['src']} -> {e['out_m']}")
    for e in vs[m]['retain_changed']: L.append(f"RETAIN_CHANGED [{m}] {e['id']} {e['src']} -> {e['out_m']} (base: {V[e['id']]['base']['out']})")
(HERE / 'results.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[:L.index(next(x for x in L if x.startswith('--- errors')))]))
