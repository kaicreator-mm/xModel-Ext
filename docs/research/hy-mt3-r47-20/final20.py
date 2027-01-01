"""A100: final research summary. Reads every round's decision file, applies the frozen gates G15-G20, records the 24-node terminal
states (DONE / SKIPPED-by-gate / NOT_RUN) and the complete evidence index (package names + SHA-256 from progress receipts).
Writes final.json and final.txt. Nothing is judged here that the gates did not already decide.
"""
import json, hashlib, sys
from pathlib import Path
R = Path.home() / '.cache/mt-pruning/r47-nnp'
HERE = Path(__file__).resolve().parent
def J(p):
    p = R / p
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
def sha(p):
    p = R / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
G15 = J('a77_80/paired.json'); G16 = J('a81_84/sites.json'); G17 = J('a85_88/composition.json'); G18 = J('a89_92/generalization.json'); G19 = J('a93_96/selection.json'); G20 = J('a97_100/device.json')
ARCH = {}
for name in ('R47-HyMT3-A77-A80', 'R47-HyMT3-A81-A84', 'R47-HyMT3-A85-A88', 'R47-HyMT3-A89-A92', 'R47-HyMT3-A93-A96'):   # own package (A97-A100) excluded: its sha is recorded in the R47.20 ledger entry / commit (avoids a self-referential hash)
    for d in ('a77_80', 'a81_84', 'a85_88', 'a89_92', 'a93_96', 'a97_100'):
        if (R / d / f'{name}.zip').exists(): ARCH[name] = dict(dir=d, sha256=sha(f'{d}/{name}.zip'))
st = {}
def put(ids, s, note=''): 
    for i in ids: st[i] = dict(status=s, note=note)
put(['A77', 'A78', 'A79', 'A80'], 'DONE', 'R47.15')
d15 = G15['decision'] if G15 else None
put(['A81', 'A82', 'A83', 'A84'], 'DONE' if G16 else 'NOT_RUN', 'R47.16')
g16 = (G16 or {}).get('decision', 'NOT_RUN')
if G16 and g16 != 'NO_QUALIFIED_SITE' and any(not x['readout_only'] and x['passes'] for x in G16.get('G16', [])): put(['A85', 'A86', 'A87', 'A88'], 'DONE' if G17 else 'NOT_RUN', 'R47.17 ran: G16 site found')
else: put(['A85', 'A86', 'A87', 'A88'], 'SKIPPED', f'G16 negative ({g16}): skip_on_negative per hy-mt3-r47-dag.json')
put(['A89', 'A90', 'A91', 'A92'], 'DONE' if G18 else 'NOT_RUN', 'R47.18')
put(['A93', 'A94', 'A95', 'A96'], 'DONE' if G19 else 'NOT_RUN', 'R47.19')
g19 = (G19 or {}).get('decision', 'NOT_RUN')
if G19 and g19.startswith('DEPLOY'): put(['A97', 'A98', 'A99'], 'DONE' if G20 else 'NOT_RUN', 'G19 passed')
else: put(['A97', 'A98', 'A99'], 'SKIPPED', f'G19 negative ({g19}): skip_on_negative per hy-mt3-r47-dag.json')
st['A100'] = dict(status='DONE', note='this file')
order = ['A77', 'A78', 'A79', 'A80', 'A81', 'A82', 'A83', 'A84', 'A85', 'A86', 'A87', 'A88', 'A89', 'A90', 'A91', 'A92', 'A93', 'A94', 'A95', 'A96', 'A97', 'A98', 'A99', 'A100']
assert len(order) == 24 and all(k in st for k in order)
final = dict(task='A100', round='R47.20', base_sha='20a80d9', planning_sha='b6899a75c5e09e018a637cdda03f8992cfb1303c', pr=143, branch='docs/hy-mt3-r47-results',
             nodes={k: st[k] for k in order}, gates=dict(G15=d15, G16=g16, G17=(G17 or {}).get('decision', 'SKIPPED' if st['A88']['status'] == 'SKIPPED' else 'NOT_RUN'),
                                                         G18=(G18 or {}).get('decision', 'NOT_RUN'), G19=g19, G20=(G20 or {}).get('decision', 'SKIPPED' if st['A99']['status'] == 'SKIPPED' else 'NOT_RUN')),
             verdict=dict(mechanism=dict(g15_direction=((d15 or {}).get('direction') if d15 else 'NOT_RUN'), single_body_seed=((d15 or {}).get('single_body_seed') if d15 else None),
                                         readout_control_within_2_seeds=(sum(abs(G15['G15']['L31']['per_seed'][str(s)]['net'] - G15['G15']['readout']['per_seed'][str(s)]['net']) <= 2 for s in (47, 83, 131)) if G15 and 'G15' in G15 else None),
                                         readout_worst_net=((d15 or {}).get('mechanism', {}).get('readout_worst_net')), l31_worst_net=((d15 or {}).get('mechanism', {}).get('l31_worst_net')), l16_worst_net=((d15 or {}).get('mechanism', {}).get('l16_worst_net')),
                                         retrieval_net=((d15 or {}).get('mechanism', {}).get('retrieval_net')),
                                         note='L31 gain is reproducible by an equal-parameter Rank-4 readout control at seeds 47/83 (within 2 points; strict G15 advantage_every_seed false because readout seed 131 broke 4 items) -> not evidence of internal knowledge rewriting; L16 intermediate arm adds role errors; source-position activation swaps have zero effect (R47.16); G16 site L23 prediction is a late last-token decision state'),
                          intermediate_site=dict(g16=g16, source_position_effect='~0 at L8/15/16/23/31', l23_prediction=dict(nec=0.985, suf=0.979), l31_prediction='readout only'),
                          composition=dict(g17=(G17 or {}).get('decision', 'SKIPPED'), sum_vs_joint=[(G17 or {}).get('G17', {}).get(s, {}).get('diff') for s in ('47', '83', '131')] if G17 else None,
                                           note='plus 2 pts over joint R2 at every seed; reverse-order equivalent; unload exact; retention projection no benefit; at a late prediction-position decision state, not a source-position knowledge module'),
                          generalisation=dict(g18=((G18 or {}).get('decision', {}).get('result') if isinstance((G18 or {}).get('decision'), dict) else (G18 or {}).get('decision', 'NOT_RUN')),
                                              D18_chrFpp={m: ((G18 or {}).get('G18', {}).get(m) is not None and m) for m in []} if False else 'see a89_92/generalization.json', note='no arm has zero new critical errors on both D18 and the stress set; stress big gains +26..+28 for retrieval/L31/comp (synthetic only)'),
                          product=g19, deployment=(G20 or {}).get('decision', 'SKIPPED') if G20 else 'SKIPPED (G19 no candidate)'),
             evidence_index=ARCH, files={p: sha(p) for p in ('a77_80/audit.json', 'a77_80/lock.json', 'a77_80/fits.json', 'a77_80/paired.json', 'a77_80/results.txt', 'a81_84/pairs.json', 'a81_84/loss_map.json', 'a81_84/rescue_map.json', 'a81_84/sites.json',
                                                          'a85_88/composition.json', 'a89_92/dev_lock.json', 'a89_92/transfer.json', 'a89_92/stress_lock.json', 'a89_92/generalization.json', 'a93_96/baseline.json', 'a93_96/systems.json', 'a93_96/cost.json', 'a93_96/selection.json')},
             not_proven=['human / native-speaker semantic confirmation (all verdicts are rule-based screening)', 'frozen Independent Test (never touched)', 'real-device (phone) latency / memory (CPU proxy only)', 'template families beyond the four used', 'transfer to other models (7B / W25) in this DAG'])
(HERE / 'final.json').write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding='utf-8')
L = ['R47.15-20 FINAL (A100)', 'node  status   note'] + [f"{k:5s} {st[k]['status']:8s} {st[k]['note']}" for k in order] + ['', 'gates ' + json.dumps(final['gates'], ensure_ascii=False), 'verdict ' + json.dumps(final['verdict'], ensure_ascii=False), 'evidence ' + json.dumps(ARCH, ensure_ascii=False)]
(HERE / 'final.txt').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))
