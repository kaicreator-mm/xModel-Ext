"""A80: pair the 1584 outputs, score with the frozen v3 rules, judge G15. Writes paired.json, scores.json, results.txt,
errors.json, pending.json.

Main metric: of the 64 main items, v3 verdict 'pass' (amount, currency, duration bound; role flags clean). Roles are
annotated even when the field fails. Truncated / ambiguous / undetermined never count as pass and stay in the
denominator; lower (all non-pass = fail) and upper (ambiguous + undetermined = pass) bounds are both reported.
New critical error = control right (pass/ok/identical) while the candidate mistranslates number, unit, negation, role
or action (verdict error / field_error / conflict_fail / action_fail / retain_changed).
G15 (frozen): per seed on main-64, net gain vs base >= 4 AND zero new critical errors AND no retain regression -> advantage.
Both layers pass -> larger worst-seed net gain; tie -> L16. Cross-round single body: seed 47, never the best score.
"""
import sys, json, hashlib, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S
import sacrebleu

HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs = json.loads((HERE / 'inputs15.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert lock['scoring']['semantic_py'] == sha(HERE / 'semantic.py'), 'semantic.py drifted from lock'
items = {it['id']: it for it in inputs['items']}
SEEDS = lock['seeds']; ARMS = [f'{a}_s{s}' for s in SEEDS for a in ('L31', 'L16', 'readout')]
MODES = ['base', 'retrieval'] + ARMS

rows = {}
for bt, n in inputs['batches'].items():
    for grp in ('controls', 'arms'):
        rs = [json.loads(l) for l in (HERE / f'{bt}.{grp}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        want = n if (grp == 'ctrl' or bt == 'v') else n
        assert len(rs) == want, (bt, grp, len(rs), want)
        assert {r['id'] for r in rs} == {it['id'] for it in inputs['items'] if it['batch'] == bt}
        for r in rs:
            rows.setdefault(r['id'], {}).update(r['outputs']); rows[r['id']].setdefault('truncated', []).extend(r['truncated']); rows[r['id']]['manifest'] = r['manifest']
assert len(rows) == 144 and all(set(rows[i]) >= set(MODES) for i in rows), 'missing modes'
OUTPUT_COUNT = sum(sum(m in rows[i] for m in MODES) for i in rows); TRUNCATED = sum(len(rows[i]['truncated']) for i in rows)
assert OUTPUT_COUNT == 1584, OUTPUT_COUNT
assert len({rows[i]['manifest'] for i in rows}) == 1
MANIFEST = next(iter(rows[i]['manifest'] for i in rows))
ridx = json.loads((HERE / 'retrieval_index.json').read_text(encoding='utf-8'))['items']

# ---------------- per-item verdicts
V = {}
for i, r in rows.items():
    it = items[i]; V[i] = {}
    for m in MODES:
        y, tr = r[m], (m in r['truncated'])
        if it['set'] in ('main', 'diagnostic'):
            v = S.verdict(it, y, tr); v['lead'] = S.lead_screen(it, y)
        elif it['set'] == 'correction': v = dict(field=False, verdict=('ok' if S.conflict_ok(it, y) else 'conflict_fail'), tags=[])
        elif it['set'] == 'action':
            ok, why = S.action_verdict(it, y, tr)[:2]; v = dict(field=False, verdict=('ok' if ok else 'action_fail'), tags=[why] if why else [])
        elif it['set'] == 'retain':
            v = dict(field=False, verdict=('ok' if y == r['base'] else 'retain_changed'), tags=[]); v['hit_terms'] = [h['zh'] for h in ridx[i]['hits']]
        else:
            y_ref = it['reference']; hyp = '' if tr else y
            v = dict(field=False, verdict='dev', tags=[], chrf=float(sacrebleu.sentence_chrf(hyp, [y_ref], word_order=2).score), truncated=tr,
                     src_digits=sorted(re.findall(r'[0-9]+', re.sub(r'[၀-၉]', lambda k: str('၀၁၂၃၄၅၆၇၈၉'.index(k.group())), it['src']))),
                     hyp_digits=sorted(re.findall(r'[0-9]+', S.cn2num(y).replace(',', ''))), ref_digits=sorted(re.findall(r'[0-9]+', S.cn2num(y_ref).replace(',', ''))),
                     hit_terms=[h['zh'] for h in ridx[i]['hits']], ref_terms=[c for c in S.CURS + S.UNITS if c in y_ref])
        V[i][m] = v
for i, it in items.items():
    if it['set'] == 'dev':
        for m in MODES:
            v = V[i][m]; v['digits_ok'] = (not v['truncated']) and v['hyp_digits'] == v['ref_digits']
            v['term_wrong'] = any(t in v['ref_terms'] and t not in rows[i][m] for t in v['ref_terms']) if not v['truncated'] else True

sets = {s: [i for i in items if items[i]['set'] == s] for s in ('main', 'diagnostic', 'correction', 'action', 'retain', 'dev')}
def agg(ids, m):
    xs = [V[i][m] for i in ids]
    return dict(n=len(ids), strict=sum(x['field'] for x in xs), pass_=sum(x['verdict'] == 'pass' for x in xs), error=sum(x['verdict'] == 'error' for x in xs),
                ambiguous=sum(x['verdict'] == 'ambiguous' for x in xs), undetermined=sum(x['verdict'] == 'undetermined' for x in xs),
                field_error=sum(x['verdict'] == 'field_error' for x in xs), truncated=sum(x['verdict'] == 'truncated' for x in xs),
                give=sum('give_duration' in x['tags'] for x in xs), pay=sum('pay_duration' in x['tags'] for x in xs), cn=sum(bool(x.get('cn_numeral')) for x in xs),
                lower=sum(x['verdict'] == 'pass' for x in xs) / len(ids), upper=sum(x['verdict'] in ('pass', 'ambiguous', 'undetermined') for x in xs) / len(ids))
by = lambda f: [i for i in sets['main'] if f(items[i])]
groups = dict(main=sets['main'], same=by(lambda i: i['same']), distinct=by(lambda i: not i['same']), duration_first=by(lambda i: i['order'] == 'duration_first'), amount_first=by(lambda i: i['order'] == 'amount_first'))
for u in inputs['config']['units']: groups[f'unit:{u}'] = by(lambda i, u=u: i['unit'] == u)
for c in inputs['config']['currencies']: groups[f'currency:{c}'] = by(lambda i, c=c: i['cur'] == c)
for f in inputs['config']['families']: groups[f'family:{f}'] = by(lambda i, f=f: i['family'] == f)
A = {m: {g: agg(ids, m) for g, ids in groups.items()} for m in MODES}
D = {m: {g: agg(ids, m) for g, ids in dict(diag=sets['diagnostic'], **{f'diag:{o}|{p or "no_ko"}': [i for i in sets['diagnostic'] if items[i]['order'] == o and items[i]['particle'] == p] for o in ('duration_first', 'amount_first') for p in ('', 'ကို')},
                                           **{f'diag_group:{g}': [i for i in sets['diagnostic'] if items[i]['group'] == g] for g in range(4)}).items()} for m in MODES}
simple = {m: dict(conflict_ok=sum(V[i][m]['verdict'] == 'ok' for i in sets['correction']), action_ok=sum(V[i][m]['verdict'] == 'ok' for i in sets['action']),
                  retain_changed=sum(V[i][m]['verdict'] != 'ok' for i in sets['retain']), retain_changed_homograph=sum(V[i][m]['verdict'] != 'ok' and items[i].get('homograph') for i in sets['retain']),
                  chrf_mean=round(sum(V[i][m]['chrf'] for i in sets['dev']) / len(sets['dev']), 2), digits_ok=sum(V[i][m]['digits_ok'] for i in sets['dev']),
                  term_wrong=sum(V[i][m]['term_wrong'] for i in sets['dev']), dev_truncated=sum(V[i][m]['truncated'] for i in sets['dev'])) for m in MODES}

# ---------------- retrieval index statistics (hits / misses / false triggers / prompt length)
ret = dict(items_with_hits=sum(ridx[i]['n_hits'] > 0 for i in items), total_hits=sum(ridx[i]['n_hits'] for i in items),
           extra_prompt_tokens_mean=round(sum(ridx[i]['prompt_tokens'] - ridx[i]['base_prompt_tokens'] for i in items) / len(items), 2),
           extra_prompt_tokens_max=max(ridx[i]['prompt_tokens'] - ridx[i]['base_prompt_tokens'] for i in items),
           by_set={s: dict(items=len(ids), with_hits=sum(ridx[i]['n_hits'] > 0 for i in ids), hits=sum(ridx[i]['n_hits'] for i in ids)) for s, ids in sets.items()})
# false trigger: a hit on a retain item whose base translation does not contain the Chinese term (homograph / substring)
ret['false_triggers_retain'] = [dict(id=i, src=items[i]['src'], hits=[h['zh'] for h in ridx[i]['hits']], base=rows[i]['base'], retrieval=rows[i]['retrieval']) for i in sets['retain'] if ridx[i]['n_hits'] and any(h['zh'] not in rows[i]['base'] for h in ridx[i]['hits'])]
ret['retrieval_changed_retain'] = [dict(id=i, src=items[i]['src'], base=rows[i]['base'], retrieval=rows[i]['retrieval'], hits=[h['zh'] for h in ridx[i]['hits']]) for i in sets['retain'] if rows[i]['retrieval'] != rows[i]['base']]
# miss (dev): reference term with no corresponding source hit
miss = []
for i in sets['dev']:
    hit_zh = {h['zh'] for h in ridx[i]['hits']}
    for tname in V[i]['base']['ref_terms']:
        if tname not in hit_zh: miss.append(dict(id=i, term=tname, src=items[i]['src'], reference=items[i]['reference']))
ret['misses_dev'] = miss
# expected-term coverage on the synthetic sets: every labelled term of main/diag/action/correction that the index found
exp = 0; found = 0
for s in ('main', 'diagnostic'):
    for i in sets[s]:
        for tname in (items[i]['cur'], items[i]['unit']):
            exp += 1; found += tname in {h['zh'] for h in ridx[i]['hits']}
ret['labelled_terms'] = dict(expected=exp, found=found)

# ---------------- paired analysis vs base and vs retrieval
def bad(v): return v not in ('pass', 'ok')
def crit(v): return v in ('error', 'field_error', 'conflict_fail', 'action_fail', 'retain_changed', 'truncated')
def rec(i, m, ref): return dict(id=i, src=items[i]['src'], out=rows[i][m], out_ref=rows[i][ref], verdict=V[i][m]['verdict'], ref_verdict=V[i][ref]['verdict'], tags=V[i][m]['tags'])
PAIR = {}
for m in MODES:
    if m == 'base': continue
    d = dict(vs_base={}, vs_retrieval={})
    for ref, key in (('base', 'vs_base'), ('retrieval', 'vs_retrieval')):
        if m == ref: continue
        e = {}
        for s in ('main', 'diagnostic', 'correction', 'action', 'retain'):
            e[f'new_critical_{s}'] = [rec(i, m, ref) for i in sets[s] if crit(V[i][m]['verdict']) and not bad(V[i][ref]['verdict'])]
            e[f'fixed_{s}'] = [rec(i, m, ref) for i in sets[s] if not bad(V[i][m]['verdict']) and bad(V[i][ref]['verdict'])]
            e[f'new_undetermined_{s}'] = [rec(i, m, ref) for i in sets[s] if V[i][m]['verdict'] in ('ambiguous', 'undetermined') and not bad(V[i][ref]['verdict'])]
        e['new_critical_total'] = sum(len(e[f'new_critical_{s}']) for s in ('main', 'diagnostic', 'correction', 'action', 'retain'))
        e['net_main'] = len(e['fixed_main']) - len(e['new_critical_main']) - len(e['new_undetermined_main'])
        e['gains_by_order'] = {o: sum(1 for x in e['fixed_main'] if items[x['id']]['order'] == o) for o in ('duration_first', 'amount_first')}
        e['losses_by_order'] = {o: sum(1 for x in e['new_critical_main'] if items[x['id']]['order'] == o) for o in ('duration_first', 'amount_first')}
        e['dev'] = dict(chrf_delta=round(simple[m]['chrf_mean'] - simple[ref]['chrf_mean'], 2), digits_ok_delta=simple[m]['digits_ok'] - simple[ref]['digits_ok'],
                        per_item=[dict(id=i, chrf_m=V[i][m]['chrf'], chrf_ref=V[i][ref]['chrf'], digits_ok_m=V[i][m]['digits_ok'], digits_ok_ref=V[i][ref]['digits_ok'], out_m=rows[i][m], out_ref=rows[i][ref]) for i in sets['dev']])
        d[key] = e
    PAIR[m] = d

# leave-one-currency-out / leave-one-family-out (descriptive only)
loo = {m: dict(currency={c: agg([i for i in sets['main'] if items[i]['cur'] != c], m)['pass_'] for c in inputs['config']['currencies']},
               family={f: agg([i for i in sets['main'] if items[i]['family'] != f], m)['pass_'] for f in inputs['config']['families']}) for m in MODES}

# ---------------- G15
def pass_main(m): return A[m]['main']['pass_']
G15 = {}
for fam in ('L31', 'L16', 'readout'):
    per_seed = {}
    for s in SEEDS:
        m = f'{fam}_s{s}'; e = PAIR[m]['vs_base']
        per_seed[s] = dict(pass_m=pass_main(m), pass_base=pass_main('base'), net=pass_main(m) - pass_main('base'), new_critical=e['new_critical_total'],
                           retain_changed=simple[m]['retain_changed'], conflict=simple[m]['conflict_ok'], action=simple[m]['action_ok'], diag_pass=D[m]['diag']['pass_'], chrf=simple[m]['chrf_mean'])
    advantage = all(p['net'] >= 4 and p['new_critical'] == 0 and p['retain_changed'] == 0 for p in per_seed.values())
    G15[fam] = dict(per_seed=per_seed, advantage_every_seed=advantage, worst_seed_net=min(p['net'] for p in per_seed.values()), worst_seed_diag=min(p['diag_pass'] for p in per_seed.values()))
e = PAIR['retrieval']['vs_base']
G15['retrieval'] = dict(pass_main=pass_main('retrieval'), pass_base=pass_main('base'), net=pass_main('retrieval') - pass_main('base'), new_critical=e['new_critical_total'], retain_changed=simple['retrieval']['retain_changed'],
                        conflict=simple['retrieval']['conflict_ok'], action=simple['retrieval']['action_ok'], diag_pass=D['retrieval']['diag']['pass_'], chrf=simple['retrieval']['chrf_mean'],
                        false_triggers_retain=len(ret['false_triggers_retain']), misses_dev=len(ret['misses_dev']))
layers_pass = [f for f in ('L31', 'L16') if G15[f]['advantage_every_seed']]
if layers_pass:
    direction = max(layers_pass, key=lambda f: (G15[f]['worst_seed_net'], f == 'L16'))
    direction = 'L16' if G15['L16']['worst_seed_net'] == G15['L31']['worst_seed_net'] and 'L16' in layers_pass else direction
else: direction = None
HOLD = sum(1 for m in MODES for i in sets['main'] + sets['diagnostic'] if V[i][m]['verdict'] in ('ambiguous', 'undetermined') and V[i][m]['verdict'] != V[i]['base']['verdict']) > 0
mech = dict(readout_advantage=G15['readout']['advantage_every_seed'], readout_worst_net=G15['readout']['worst_seed_net'], l31_worst_net=G15['L31']['worst_seed_net'], l16_worst_net=G15['L16']['worst_seed_net'],
            retrieval_net=G15['retrieval']['net'], readout_ge_l31_every_seed=all(G15['readout']['per_seed'][s]['net'] >= G15['L31']['per_seed'][s]['net'] for s in SEEDS),
            retrieval_ge_all_arms=(G15['retrieval']['net'] >= max(G15[f]['per_seed'][s]['net'] for f in ('L31', 'L16', 'readout') for s in SEEDS)),
            readout_retains_clean=all(G15['readout']['per_seed'][s]['new_critical'] == 0 and G15['readout']['per_seed'][s]['retain_changed'] == 0 for s in SEEDS))
DECISION = dict(gate='G15', direction=direction or 'NO_ADVANTAGE', direction_basis='layers passing G15 every seed; larger worst-seed net gain; tie -> L16', single_body_seed=47 if direction else None,
                layers_passing=layers_pass, readout_advantage=G15['readout']['advantage_every_seed'], retrieval_advantage=(G15['retrieval']['net'] >= 4 and G15['retrieval']['new_critical'] == 0 and G15['retrieval']['retain_changed'] == 0),
                hold_items=HOLD, hold='HOLD if any main/diagnostic item is ambiguous/undetermined for an arm but not for base and it could flip the verdict (listed in pending.json)', mechanism=mech,
                undetermined=(direction is None and HOLD > 0))

pending = {m: [dict(id=i, src=items[i]['src'], out=rows[i][m], verdict=V[i][m]['verdict'], tags=V[i][m]['tags']) for s in ('main', 'diagnostic') for i in sets[s] if V[i][m]['verdict'] in ('undetermined', 'ambiguous')] for m in MODES}
errors = {m: [dict(id=i, set=items[i]['set'], src=items[i]['src'], out=rows[i][m], verdict=V[i][m]['verdict'], tags=V[i][m]['tags']) for s in ('main', 'diagnostic', 'correction', 'action', 'retain') for i in sets[s] if bad(V[i][m]['verdict']) and not (s == 'retain' and m == 'base')] for m in MODES}
scores = dict(round='R47.15', task='A80', input_sha256=lock['inputs15_sha256'], manifest=MANIFEST, scorer_sha256=sha(HERE / 'score15.py'), output_count=OUTPUT_COUNT, truncated=TRUNCATED, methods=MODES, seeds=SEEDS,
              semantic_rules_sha256=lock['scoring']['semantic_py'], aggregate=A, diagnostic=D, simple=simple, retrieval=ret, paired=PAIR, loo=loo, G15=G15, decision=DECISION, pending=pending,
              items={i: dict(set=items[i]['set'], src=items[i]['src'], family=items[i].get('family'), unit=items[i].get('unit'), cur=items[i].get('cur'), order=items[i].get('order'), particle=items[i].get('particle'),
                             dur=items[i].get('dur'), amt=items[i].get('amt'), act=items[i].get('act'), n=items[i].get('n'), domain=items[i].get('domain'),
                             verdict={m: dict(verdict=V[i][m]['verdict'], field=V[i][m]['field'], tags=V[i][m]['tags'], chrf=V[i][m].get('chrf'), digits_ok=V[i][m].get('digits_ok')) for m in MODES},
                             outputs={m: rows[i][m] for m in MODES}) for i in items})
for n, o in (('scores.json', scores), ('errors.json', dict(output_count=OUTPUT_COUNT, truncated=TRUNCATED, errors=errors)), ('pending.json', dict(total=sum(len(v) for v in pending.values()), pending=pending)),
             ('paired.json', dict(round='R47.15', task='A80', output_count=OUTPUT_COUNT, truncated=TRUNCATED, manifest=MANIFEST, scorer_sha256=sha(HERE / 'score15.py'), inputs_sha256=lock['inputs15_sha256'], simple=simple, G15=G15, decision=DECISION, retrieval=ret,
                                  paired_vs_base={m: PAIR[m]['vs_base'] for m in PAIR}, paired_vs_retrieval={m: PAIR[m]['vs_retrieval'] for m in PAIR}, loo=loo))):
    (HERE / n).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8')

L = [f"R47.15 A80  inputs {lock['inputs15_sha256'][:16]}  outputs {OUTPUT_COUNT}  truncated {TRUNCATED}  semantic {lock['scoring']['semantic_py'][:16]}  manifest {MANIFEST[:16]}",
     'method           main: strict pass err amb undet flderr trunc [lo,hi] | diag/16 | conflict/12 action/16 retainchg/16 | dev chrF++ digits_ok/20 term_wrong',
     'per family pass (/16): ' + ' '.join(inputs['config']['families']) + '   per unit pass (/16): ' + ' '.join(inputs['config']['units'])]
for m in MODES:
    a, s, d = A[m]['main'], simple[m], D[m]['diag']
    L.append(f"{m:16s} {a['strict']:3d} {a['pass_']:3d} {a['error']:2d} {a['ambiguous']:2d} {a['undetermined']:2d} {a['field_error']:3d} {a['truncated']:2d} [{a['lower']:.3f},{a['upper']:.3f}] | {d['pass_']:2d} | {s['conflict_ok']:2d} {s['action_ok']:2d} {s['retain_changed']:2d} | {s['chrf_mean']:6.2f} {s['digits_ok']:2d} {s['term_wrong']:2d}   "
             + ' '.join(f"{A[m]['family:' + f]['pass_']:2d}" for f in inputs['config']['families']) + '   ' + ' '.join(f"{A[m]['unit:' + u]['pass_']:2d}" for u in inputs['config']['units']))
L.append('')
L.append('diagnostic by variant pass (/4): df|no_ko df|ko af|no_ko af|ko   by group: year-same year-distinct min-same min-distinct')
for m in MODES: L.append(f"{m:16s} " + ' '.join(f"{D[m][k]['pass_']:2d}" for k in ('diag:duration_first|no_ko', 'diag:duration_first|ကို', 'diag:amount_first|no_ko', 'diag:amount_first|ကို')) + '   ' + ' '.join(f"{D[m][f'diag_group:{g}']['pass_']:2d}" for g in range(4)))
L.append('')
L.append('paired vs base: net_main | new_crit main/diag/conf/act/ret total | gains df/af | new_undet | diag net | dev chrfΔ digitsΔ | retain changed')
for m in MODES:
    if m == 'base': continue
    e = PAIR[m]['vs_base']
    L.append(f"{m:16s} {e['net_main']:+3d} | {len(e['new_critical_main'])}/{len(e['new_critical_diagnostic'])}/{len(e['new_critical_correction'])}/{len(e['new_critical_action'])}/{len(e['new_critical_retain'])} {e['new_critical_total']:2d} | "
             f"{e['gains_by_order']['duration_first']}/{e['gains_by_order']['amount_first']} | {len(e['new_undetermined_main'])} | {len(e['fixed_diagnostic']) - len(e['new_critical_diagnostic']) - len(e['new_undetermined_diagnostic']):+d} | "
             f"{e['dev']['chrf_delta']:+.2f} {e['dev']['digits_ok_delta']:+d} | {simple[m]['retain_changed']}")
L.append('')
L.append('G15 (per seed: net vs base on main-64 / new critical / retain changed / diag pass):')
for f in ('L31', 'L16', 'readout'): L.append(f"  {f:8s} " + ' '.join(f"s{s}: {p['net']:+d}/{p['new_critical']}/{p['retain_changed']}/{p['diag_pass']}" for s, p in G15[f]['per_seed'].items()) + f"  -> advantage_every_seed={G15[f]['advantage_every_seed']} worst_net={G15[f]['worst_seed_net']}")
L.append(f"  retrieval net {G15['retrieval']['net']:+d} new_crit {G15['retrieval']['new_critical']} retain_chg {G15['retrieval']['retain_changed']} diag {G15['retrieval']['diag_pass']} false_triggers {G15['retrieval']['false_triggers_retain']} misses_dev {G15['retrieval']['misses_dev']}")
L.append('')
L.append(f"RETRIEVAL index: items_with_hits {ret['items_with_hits']}/144 hits {ret['total_hits']} extra_tokens mean {ret['extra_prompt_tokens_mean']} max {ret['extra_prompt_tokens_max']} labelled_terms {ret['labelled_terms']}")
for x in ret['false_triggers_retain']: L.append(f"  FALSE_TRIGGER {x['id']} {x['src']} hits={x['hits']} base={x['base']} retrieval={x['retrieval']}")
for x in ret['misses_dev']: L.append(f"  MISS_DEV {x['id']} term={x['term']} src={x['src'][:60]}")
L.append('')
L.append('leave-one-out main pass (/56): min..max over currencies, over families')
for m in MODES: c = loo[m]['currency'].values(); f = loo[m]['family'].values(); L.append(f"{m:16s} currency {min(c)}..{max(c)}  family {min(f)}..{max(f)}")
L.append('')
L.append(f"DECISION {json.dumps(DECISION, ensure_ascii=False)}")
L.append('')
for m in MODES:
    L.append(f'--- errors {m} ({len(errors[m])}) ---')
    for e in errors[m][:400]: L.append(f"{e['id']} {e['src']} -> {e['out']} {e['verdict']} {e['tags']}")
for m in MODES:
    for p in pending[m]: L.append(f"PENDING_REVIEW [{m}] {p['id']} {p['src']} -> {p['out']} {p['verdict']} {p['tags']}")
for m in MODES:
    if m == 'base': continue
    for k in ('new_critical_main', 'new_critical_diagnostic', 'new_critical_correction', 'new_critical_action', 'new_critical_retain'):
        for e in PAIR[m]['vs_base'][k]: L.append(f"NEW_CRIT_vs_base [{m}] {e['id']} {e['src']} -> {e['out']} ({e['verdict']} {e['tags']}; base: {e['out_ref']} {e['ref_verdict']})")
L.append('')
L.append('dev items (20): id domain | chrf base/retrieval/L31_47/L16_47/readout_47 | digits_ok base/L31_47 | base -> L31_s47')
for i in sets['dev']:
    L.append(f"{i} {items[i]['domain']:14s} {V[i]['base']['chrf']:5.1f}/{V[i]['retrieval']['chrf']:5.1f}/{V[i]['L31_s47']['chrf']:5.1f}/{V[i]['L16_s47']['chrf']:5.1f}/{V[i]['readout_s47']['chrf']:5.1f} | {V[i]['base']['digits_ok']}/{V[i]['L31_s47']['digits_ok']} | {rows[i]['base']} -> {rows[i]['L31_s47']}  (ref {items[i]['reference']})")
(HERE / 'results.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[:L.index(next(x for x in L if x.startswith('--- errors')))]))
