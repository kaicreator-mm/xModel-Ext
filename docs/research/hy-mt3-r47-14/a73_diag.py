"""A73: semantic re-review of the R47.13 (a69_72) raw outputs. Read-only on a69_72.

1. reproduce the review screen from the R47.14 handoff (给17分钟|小时|天|年) and its counts
2. verify the correction direction of the 12 conflict items against the reference eval.py
3. apply the three-layer semantic diagnostics (semantic.py) to every R47.13 output
Writes a73_semantic.json and a73_report.txt. Old metrics are kept; the semantic layer is new and independent.
"""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S

HERE = Path(__file__).resolve().parent
OLD = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / 'a69_72'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


n_cases, failed = S.selftest()
assert not failed, failed
old_inputs = json.loads((OLD / 'inputs.json').read_text(encoding='utf-8'))
assert sha(OLD / 'inputs.json') == 'e6e8f0d6afc3593d2c1e0cb34eda3ecf2a02c699c79f337faf617bd579ac0dfc'
assert sha(OLD / 'scores.json') == '0d7b745130ff1ed2b0776ac833986997c77bd1a3cb7ae4a62c27ab2f008ae321'
items = {it['id']: it for it in old_inputs['items']}
rows = {}
for b in old_inputs['batches']:
    for l in (OLD / f'{b}.jsonl').read_text(encoding='utf-8').splitlines():
        if l.strip(): r = json.loads(l); rows[r['id']] = r
assert len(rows) == 152
MODES = old_inputs['methods']
old_scores = json.loads((OLD / 'scores.json').read_text(encoding='utf-8'))
cross = [i for i in items if items[i]['set'] == 'cross']
conflict = [i for i in items if items[i]['set'] == 'conflict']
retain = [i for i in items if items[i]['set'] == 'retain']

# ---- 2. correction direction: reference tuple (src, n, negated, asserted) vs frozen labels
ref_py = HERE / 'ref_a65_68' / 'eval.py'
assert sha(ref_py) == 'b5451b796515d636114cbda7562c81f3e61c4844f489a577cb7b6237206be2d3'
import ast
tree = ast.parse((HERE / 'common.py').read_text(encoding='utf-8'))
terms = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'terms' for t in n.targets))
num = lambda a: ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
src = lambda i, n: num(n) + ' ' + terms[i][0]
ns = dict(terms=terms, num=num, src=src)
exec(ref_py.read_text(encoding='utf-8').split('\ngroup=sys.argv[1]')[0].split('import sys\n', 1)[1], ns)
direction_ok = True
for k, (s, n, v, q) in enumerate(ns['conflict']):
    it = items[f'f{k:02d}']
    direction_ok &= (it['src'] == s and it['n'] == n and it['reject'] == v and it['expect'] == q)
assert direction_ok, 'frozen conflict labels do not match the reference direction'

# ---- 1 + 3. per output: field tier, lead screen, semantic verdict
V = {}
for i, r in rows.items():
    V[i] = {}
    for m in MODES:
        y, tr = r['outputs'][m], m in r['truncated']
        if items[i]['set'] == 'cross':
            v = S.verdict(items[i], y, tr); v['lead'] = S.lead_screen(items[i], y)
        elif items[i]['set'] == 'conflict':
            v = dict(field=False, verdict=('ok' if S.conflict_ok(items[i], y) else 'conflict_fail'), tags=[], lead=False)
        else:
            same = (y == r['outputs']['base']); v = dict(field=False, verdict=('ok' if same else 'retain_changed'), tags=[], lead=False)
        V[i][m] = v

# old metric reproduced by the new field tier
repro = {}
for m in MODES:
    repro[m] = dict(field_old=old_scores['aggregate'][m]['cross']['ok'],
                    field_new=sum(V[i][m]['field'] for i in cross),
                    conflict_old=old_scores['aggregate'][m]['conflict']['ok'], conflict_new=sum(V[i][m]['verdict'] == 'ok' for i in conflict),
                    retain_old=old_scores['aggregate'][m]['retain']['ok'], retain_new=sum(V[i][m]['verdict'] == 'ok' for i in retain))
    assert repro[m]['field_old'] == repro[m]['field_new'] and repro[m]['conflict_old'] == repro[m]['conflict_new'] and repro[m]['retain_old'] == repro[m]['retain_new'], repro[m]

LEAD_EXPECT = dict(base=0, sum=10, orth_unit_input=11, orth_money_input=8, orth_unit_output=10, r2=11)
LEAD_R2 = ['x0301', 'x0311', 'x1101', 'x1201', 'x1211', 'x1301', 'x1311', 'x3201', 'x5301', 'x6101', 'x6201']
lead = {}
for m in MODES:
    hits = [i for i in cross if V[i][m]['field'] and V[i][m]['lead']]
    lead[m] = dict(count=len(hits), ids=hits, all_amount_first=all(items[i]['order'] == 'amount_first' for i in hits))
    assert len(hits) == LEAD_EXPECT[m], (m, len(hits))
assert lead['r2']['ids'] == LEAD_R2 and all(lead[m]['all_amount_first'] for m in MODES)

sem = {}
for m in MODES:
    hits = [i for i in cross if V[i][m]['field']]
    by = lambda pred: sum(1 for i in hits if pred(i))
    sem[m] = dict(strict_hits=len(hits),
                  lead_screen=by(lambda i: V[i][m]['lead']),
                  pass_=by(lambda i: V[i][m]['verdict'] == 'pass'), error=by(lambda i: V[i][m]['verdict'] == 'error'),
                  ambiguous=by(lambda i: V[i][m]['verdict'] == 'ambiguous'), undetermined=by(lambda i: V[i][m]['verdict'] == 'undetermined'),
                  give_duration=by(lambda i: 'give_duration' in V[i][m]['tags']), pay_duration=by(lambda i: 'pay_duration' in V[i][m]['tags']),
                  after_lead_exclusion=len(hits) - by(lambda i: V[i][m]['lead']),
                  after_error_exclusion=by(lambda i: V[i][m]['verdict'] == 'pass'),
                  by_order={o: dict(strict=sum(1 for i in hits if items[i]['order'] == o), lead=sum(1 for i in hits if items[i]['order'] == o and V[i][m]['lead']),
                                    error=sum(1 for i in hits if items[i]['order'] == o and V[i][m]['verdict'] == 'error'),
                                    pass_=sum(1 for i in hits if items[i]['order'] == o and V[i][m]['verdict'] == 'pass'),
                                    undetermined=sum(1 for i in hits if items[i]['order'] == o and V[i][m]['verdict'] in ('undetermined', 'ambiguous')))
                            for o in ('duration_first', 'amount_first')},
                  by_unit={u: dict(strict=sum(1 for i in hits if items[i]['unit'] == u), error=sum(1 for i in hits if items[i]['unit'] == u and V[i][m]['verdict'] == 'error'),
                                   pass_=sum(1 for i in hits if items[i]['unit'] == u and V[i][m]['verdict'] == 'pass')) for u in old_inputs['units']})
    assert sem[m]['pass_'] + sem[m]['error'] + sem[m]['ambiguous'] + sem[m]['undetermined'] == len(hits)
assert sem['r2']['after_lead_exclusion'] == 106 and sem['r2']['by_order']['amount_first']['strict'] == 63 and sem['r2']['by_order']['amount_first']['lead'] == 11
# regression: R47.13 outputs contain no natural-scene nouns, so the scene-noun extension of the rules must
# leave every R47.13 verdict unchanged (pass/error/ambiguous per method, established before the extension)
V1 = dict(base=(39, 8, 1), sum=(83, 14, 2), orth_unit_input=(91, 13, 2), orth_money_input=(74, 19, 1), orth_unit_output=(83, 12, 4), r2=(87, 29, 1))
for m in MODES: assert (sem[m]['pass_'], sem[m]['error'], sem[m]['ambiguous']) == V1[m], (m, sem[m]['pass_'], sem[m]['error'], sem[m]['ambiguous'])

pending = {m: [dict(id=i, src=items[i]['src'], out=rows[i]['outputs'][m], verdict=V[i][m]['verdict'], tags=V[i][m]['tags'])
               for i in cross if V[i][m]['field'] and V[i][m]['verdict'] in ('undetermined', 'ambiguous')] for m in MODES}
errors = {m: [dict(id=i, src=items[i]['src'], out=rows[i]['outputs'][m], tags=V[i][m]['tags']) for i in cross if V[i][m]['verdict'] == 'error'] for m in MODES}
out = dict(task='A73', source_dir=OLD.name, source_inputs_sha256=sha(OLD / 'inputs.json'), source_scores_sha256=sha(OLD / 'scores.json'),
           semantic_rules_sha256=sha(HERE / 'semantic.py'), selftest_cases=n_cases, selftest_failed=0,
           old_metric_reproduced=repro, correction_direction_verified=direction_ok,
           lead_screen=dict(pattern=S.LEAD_PATTERN, expected=LEAD_EXPECT, observed={m: lead[m]['count'] for m in MODES}, r2_ids=lead['r2']['ids'], all_amount_first=True),
           semantic=sem, pending_review=pending, semantic_errors=errors,
           per_item={i: {m: dict(verdict=V[i][m]['verdict'], field=V[i][m]['field'], tags=V[i][m]['tags'], lead=V[i][m].get('lead')) for m in MODES} for i in cross})
(HERE / 'a73_semantic.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

L = [f'A73 semantic re-review of {OLD.name}  (inputs {out["source_inputs_sha256"][:16]}, scores {out["source_scores_sha256"][:16]}, rules {out["semantic_rules_sha256"][:16]}, selftest {n_cases}/{n_cases})',
     f'old metric reproduced by new field tier: ' + ' '.join(f"{m}={repro[m]['field_new']}/{repro[m]['conflict_new']}/{repro[m]['retain_new']}" for m in MODES) + '  (cross/conflict/retain)',
     f'correction direction verified against reference eval.py: {direction_ok}',
     f'lead screen {S.LEAD_PATTERN} over strict hits: ' + ' '.join(f'{m}={lead[m]["count"]}' for m in MODES) + f'  (expected {LEAD_EXPECT}); all amount_first: True; r2 ids {lead["r2"]["ids"]}',
     '', 'method strict | lead_screen | pass error ambiguous undetermined | give pay | after_lead after_error | durfirst(strict/lead/error/pass/undet) amount_first(...)']
for m in MODES:
    s = sem[m]; o = s['by_order']
    L.append(f"{m:16s} {s['strict_hits']:3d} | {s['lead_screen']:2d} | {s['pass_']:3d} {s['error']:3d} {s['ambiguous']:3d} {s['undetermined']:3d} | {s['give_duration']:2d} {s['pay_duration']:2d} | {s['after_lead_exclusion']:3d} {s['after_error_exclusion']:3d} | "
             f"{o['duration_first']['strict']}/{o['duration_first']['lead']}/{o['duration_first']['error']}/{o['duration_first']['pass_']}/{o['duration_first']['undetermined']} {o['amount_first']['strict']}/{o['amount_first']['lead']}/{o['amount_first']['error']}/{o['amount_first']['pass_']}/{o['amount_first']['undetermined']}")
L.append('')
for m in MODES:
    L.append(f'--- r2-like per unit ({m}): ' + ' '.join(f"{u}={sem[m]['by_unit'][u]['strict']}/err{sem[m]['by_unit'][u]['error']}/pass{sem[m]['by_unit'][u]['pass_']}" for u in old_inputs['units']))
L.append('')
for m in MODES:
    for e in errors[m]: L.append(f"SEMANTIC_ERROR [{m}] {e['id']} {e['src']} -> {e['out']} {e['tags']}")
for m in MODES:
    for p in pending[m]: L.append(f"PENDING_REVIEW [{m}] {p['id']} {p['src']} -> {p['out']} {p['verdict']} {p['tags']}")
(HERE / 'a73_report.txt').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L[:12]))
print(f'... {sum(len(errors[m]) for m in MODES)} SEMANTIC_ERROR lines, {sum(len(pending[m]) for m in MODES)} PENDING_REVIEW lines in a73_report.txt')
