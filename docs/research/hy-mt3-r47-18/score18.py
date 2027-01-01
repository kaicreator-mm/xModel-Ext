"""A90 / A92: score D18 (real, 80) and the stress set (synthetic, 96) for base / retrieval / the seed-47 single bodies.
Real sentences: chrF++ (sacrebleu, word_order=2), digit fidelity (Myanmar digits -> Arabic; hyp digits == reference digits),
term fidelity (currency / unit words of the reference present), critical error = digits or term wrong or truncated.
Stress: every locked fact present (prefix + whole number + term, synonym tier; AFF / NEG polarity; SEND / ARRIVE / PAY / REFUND keyword).
G18 (frozen): keep only arms with zero new critical errors vs base on BOTH sets, >= 1 net fact gain in at least one set, and
D18 chrF++ not below base -> single frozen candidate. None -> NO_QUALIFIED_INTERVENTION (retrieval and the conventional route are still compared).
Writes transfer.json, generalization.json, results18.txt.
"""
import sys, json, hashlib, re
from pathlib import Path
from common import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S
import sacrebleu
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODES = sys.argv[1].split(',') if len(sys.argv) > 1 else ['base', 'retrieval', 'L31_s47', 'L16_s47', 'readout_s47']
dev = json.loads((HERE / 'dev_lock.json').read_text(encoding='utf-8'))['items']; dev = [it for it in dev if it['split'] == 'D18']
stress = json.loads((HERE / 'stress_lock.json').read_text(encoding='utf-8'))['items']
D = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd18.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
X = {r['id']: r for r in (json.loads(l) for l in (HERE / 'stress.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
assert set(D) == {it['id'] for it in dev} and set(X) == {it['id'] for it in stress}
MY = '၀၁၂၃၄၅၆၇၈၉'
def ar(s): return ''.join(str(MY.index(ch)) if ch in MY else ch for ch in s)
def fact_ok(fact, out):
    mo = re.match(r'^(\D*?)(\d+)(.+)$', fact)
    if mo:
        prefix, n, term = mo.groups(); yy = S.cn2num(S.strip(out))     # strip spaces and commas (outputs write '支付 511 欧元')
        return bool(re.search(r'(?<![0-9])' + n + r'(?![0-9])(?:' + (S.CUR_RE.get(term) or S.UNIT_RE.get(term) or re.escape(term)) + ')', yy) and (not prefix or prefix in yy))
    yy = S.strip(out)
    if fact == 'AFF': return not re.search(r'没有|不是|不|未|无', yy)
    if fact == 'NEG': return bool(re.search(r'没有|不|未|无|没', yy))
    if fact == 'SEND': return bool(re.search(S.SEND, yy)) and not re.search(S.ARRIVE, yy)
    if fact == 'ARRIVE': return bool(re.search(S.ARRIVE, yy)) and not re.search(S.SEND, yy)
    if fact == 'PAY': return bool(re.search(S.PAY_A, yy)) and not re.search(S.REFUND, yy)
    if fact == 'REFUND': return bool(re.search(S.REFUND, yy))
    raise SystemExit(fact)
V = {}
for i, it in {**{x['id']: x for x in dev}, **{x['id']: x for x in stress}}.items():
    V[i] = {}
    for m in MODES:
        y, tr = (D[i] if i in D else X[i])['outputs'][m], (m in (D[i] if i in D else X[i])['truncated'])
        if i in D:
            ref = it['reference']; hyp = '' if tr else y
            ref_d = sorted(re.findall(r'\d+', S.cn2num(ar(ref).replace(',', '')))); hyp_d = sorted(re.findall(r'\d+', S.cn2num(ar(hyp).replace(',', ''))))
            terms_ref = [c for c in S.CURS + S.UNITS if c in ref]; term_wrong = [c for c in terms_ref if c not in hyp]
            V[i][m] = dict(chrf=float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score), digits_ok=(not tr and hyp_d == ref_d), term_wrong=term_wrong, truncated=tr,
                           critical=(tr or hyp_d != ref_d or bool(term_wrong)))
        else:
            ok = (not tr) and all(fact_ok(f, y) for f in it['facts'])
            V[i][m] = dict(fact_ok=ok, facts={f: fact_ok(f, y) for f in it['facts']}, truncated=tr, critical=(tr or not ok))
def summ(ids, m):
    xs = [V[i][m] for i in ids]
    return dict(n=len(ids), critical=sum(x['critical'] for x in xs), digits_ok=sum(x.get('digits_ok', False) for x in xs), term_wrong=sum(bool(x.get('term_wrong')) for x in xs), truncated=sum(x['truncated'] for x in xs),
                chrf=round(sum(x['chrf'] for x in xs) / max(1, len(xs)), 2) if ids and 'chrf' in xs[0] else None, fact_ok=sum(x.get('fact_ok', False) for x in xs))
cats = sorted({it['cat'] for it in dev}); scats = sorted({it['cat'] for it in stress})
per_cat = {m: {c: dict(**summ([it['id'] for it in dev if it['cat'] == c], m)) for c in cats} for m in MODES}
per_scat = {m: {c: summ([it['id'] for it in stress if it['cat'] == c], m) for c in scats} for m in MODES}
did = [it['id'] for it in dev]; sid = [it['id'] for it in stress]
agg = {m: dict(D18=summ(did, m), stress=summ(sid, m), D18_by_cat=per_cat[m], stress_by_cat=per_scat[m]) for m in MODES}
paired = {}
for m in MODES:
    if m == 'base': continue
    e = dict(D18=dict(new_critical=[i for i in did if V[i][m]['critical'] and not V[i]['base']['critical']], fixed=[i for i in did if not V[i][m]['critical'] and V[i]['base']['critical']],
                      chrf_delta=round(agg[m]['D18']['chrf'] - agg['base']['D18']['chrf'], 2), chrf_per_item_delta=round(sum(V[i][m]['chrf'] - V[i]['base']['chrf'] for i in did) / len(did), 2),
                      chrf_items_up=sum(V[i][m]['chrf'] > V[i]['base']['chrf'] for i in did), chrf_items_down=sum(V[i][m]['chrf'] < V[i]['base']['chrf'] for i in did)),
              stress=dict(new_critical=[i for i in sid if V[i][m]['critical'] and not V[i]['base']['critical']], fixed=[i for i in sid if not V[i][m]['critical'] and V[i]['base']['critical']]))
    e['D18']['net'] = len(e['D18']['fixed']) - len(e['D18']['new_critical']); e['stress']['net'] = len(e['stress']['fixed']) - len(e['stress']['new_critical'])
    e['details'] = dict(D18_new=[dict(id=i, src=next(it['src'] for it in dev if it['id'] == i), out=V[i][m] | {'text': D[i]['outputs'][m]}, base=D[i]['outputs']['base']) for i in e['D18']['new_critical']],
                        D18_fixed=[dict(id=i, out=D[i]['outputs'][m], base=D[i]['outputs']['base'], ref=next(it['reference'] for it in dev if it['id'] == i)) for i in e['D18']['fixed']],
                        stress_new=[dict(id=i, out=X[i]['outputs'][m], base=X[i]['outputs']['base'], facts=V[i][m]['facts']) for i in e['stress']['new_critical']],
                        stress_fixed=[dict(id=i, out=X[i]['outputs'][m], base=X[i]['outputs']['base']) for i in e['stress']['fixed']])
    paired[m] = e
# pairs on the stress set: both versions correct = pair solved
pairs = {}
for it in stress: pairs.setdefault(it['pair'], []).append(it['id'])
pair_stats = {m: dict(n=len(pairs), both=sum(all(V[i][m]['fact_ok'] for i in ids) for ids in pairs.values()), discriminable=sum(X[ids[0]]['outputs'][m] != X[ids[1]]['outputs'][m] for ids in pairs.values())) for m in MODES}
G18 = {}
for m in MODES:
    if m == 'base': continue
    e = paired[m]
    G18[m] = dict(new_critical_total=len(e['D18']['new_critical']) + len(e['stress']['new_critical']), net_D18=e['D18']['net'], net_stress=e['stress']['net'], chrf_delta=e['D18']['chrf_delta'],
                  passes=(len(e['D18']['new_critical']) == 0 and len(e['stress']['new_critical']) == 0 and max(e['D18']['net'], e['stress']['net']) >= 1 and e['D18']['chrf_delta'] >= 0))
pool = [m for m in MODES if m in ('L31_s47', 'comp_s47')]      # G15 single body (L31_s47) and the G17 composition that passed (comp_s47 = sum @ L23 prediction)
passing = [m for m in pool if G18[m]['passes']]
candidate = max(passing, key=lambda m: (min(G18[m]['net_D18'], G18[m]['net_stress']), m == 'comp_s47')) if passing else None
all_passing = [m for m in G18 if G18[m]['passes']]
transfer = dict(task='A90', round='R47.18', n_D18=len(did), categories=cats, methods=MODES, aggregate={m: agg[m]['D18'] for m in MODES}, by_category=per_cat, paired_vs_base={m: {k: v for k, v in paired[m]['D18'].items()} for m in paired},
                retrieval=dict(items_with_hits=sum(bool(D[i]['hits']) for i in did), false_triggers=[dict(id=i, hits=D[i]['hits'], base=D[i]['outputs']['base'], retrieval=D[i]['outputs']['retrieval']) for i in did if D[i]['hits'] and D[i]['outputs']['retrieval'] != D[i]['outputs']['base'] and V[i]['retrieval']['critical'] and not V[i]['base']['critical']]),
                items={i: dict(cat=next(it['cat'] for it in dev if it['id'] == i), domain=next(it['domain'] for it in dev if it['id'] == i), outputs=D[i]['outputs'], **{m: dict(chrf=V[i][m]['chrf'], digits_ok=V[i][m]['digits_ok'], term_wrong=V[i][m]['term_wrong']) for m in MODES}) for i in did})
generalization = dict(task='A92', round='R47.18', stress_n=len(sid), pairs=48, methods=MODES, stress={m: agg[m]['stress'] for m in MODES}, stress_by_cat=per_scat, pair_stats=pair_stats,
                      paired_vs_base={m: dict(D18=paired[m]['D18'], stress=paired[m]['stress'], details=paired[m]['details']) for m in paired}, G18=G18,
                      decision=dict(gate='G18', candidate=candidate, passing_arms=passing, all_arms_passing=all_passing, candidate_pool=pool, result=(f'SINGLE_CANDIDATE:{candidate}' if candidate else 'NO_QUALIFIED_INTERVENTION'),
                                    note='none -> retrieval and the conventional route are still compared in R47.19; the single body is seed 47 by G15 rule, never the best score'),
                      items={i: dict(cat=next(it['cat'] for it in stress if it['id'] == i), outputs=X[i]['outputs'], facts={m: V[i][m]['facts'] for m in MODES}) for i in sid})
for n, o in (('transfer.json', transfer), ('generalization.json', generalization)):
    (HERE / n).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8')
L = ['R47.18 A90/A92   D18 real (80, chrF++)   stress synthetic (96, facts)', 'method         | D18: crit digits_ok term_wrong trunc chrF++ | chrfΔ items up/down | new_crit fixed net | stress: fact_ok/96 crit new fixed net | pairs both/48 disc/48 | G18']
for m in MODES:
    a, e, s, g, p = agg[m]['D18'], paired.get(m, {'D18': dict(chrf_delta=0, chrf_items_up=0, chrf_items_down=0, new_critical=[], fixed=[], net=0), 'stress': dict(chrf_delta=0, chrf_items_up=0, chrf_items_down=0, new_critical=[], fixed=[], net=0)}), agg[m]['stress'], G18.get(m), pair_stats[m]
    L.append(f"{m:14s} | {a['critical']:3d} {a['digits_ok']:3d} {a['term_wrong']:3d} {a['truncated']:2d} {a['chrf']:6.2f} | {e['D18']['chrf_delta']:+5.2f} {e['D18']['chrf_items_up']:2d}/{e['D18']['chrf_items_down']:2d} | {len(e['D18']['new_critical']):3d} {len(e['D18']['fixed']):3d} {e['D18']['net']:+3d} | {s['fact_ok']:3d} {s['critical']:3d} {len(e['stress']['new_critical']):3d} {len(e['stress']['fixed']):3d} {e['stress']['net']:+3d} | {p['both']:2d} {p['discriminable']:2d} | {g['passes'] if g else '-'}")
L.append(''); L.append('D18 by category (critical/20): ' + ' '.join(cats))
for m in MODES: L.append(f"{m:14s} " + ' '.join(f"{per_cat[m][c]['critical']:2d}" for c in cats) + '   chrF++ ' + ' '.join(f"{per_cat[m][c]['chrf']:5.1f}" for c in cats))
L.append('stress by category (fact_ok/24): ' + ' '.join(scats))
for m in MODES: L.append(f"{m:14s} " + ' '.join(f"{per_scat[m][c]['fact_ok']:2d}" for c in scats))
L.append(''); L.append('DECISION ' + json.dumps(generalization['decision'], ensure_ascii=False))
for m in paired:
    for x in paired[m]['details']['D18_new'][:20]: L.append(f"NEW_CRIT_D18 [{m}] {x['id']} {x['src'][:50]} -> {x['out'].get('text', '')} (base {x['base']})")
    for x in paired[m]['details']['stress_new'][:20]: L.append(f"NEW_CRIT_STRESS [{m}] {x['id']} -> {x['out']} (base {x['base']}) facts {x['facts']}")
(HERE / 'results18.txt').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L[:40]))
