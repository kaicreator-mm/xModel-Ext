"""Summarise R47.16 into results16.txt: necessity / sufficiency effects per layer x position x category (discovery), the
replication check for the selected sites, controls, unload, and the G16 decision. Pure reporting; no judgement beyond G16."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
Lm = json.loads((HERE / 'loss_map.json').read_text(encoding='utf-8')); Rm = json.loads((HERE / 'rescue_map.json').read_text(encoding='utf-8'))
St = json.loads((HERE / 'sites.json').read_text(encoding='utf-8')); P = json.loads((HERE / 'pairs.json').read_text(encoding='utf-8'))
LAYERS = Lm['rows'][0]['layer'] and sorted({r['layer'] for r in Lm['rows']}); CATS = ['currency', 'time', 'negation', 'action']
mean = lambda xs, k: sum(r[k] for r in xs) / max(1, len(xs))
sel = lambda rows, L, pt, c=None, st='disc': [r for r in rows if r['layer'] == L and r['pos_type'] == pt and (c is None or r['cat'] == c) and (st is None or r.get('set', st) == st)]
L = [f"R47.16 A81-A84   pairs: disc {P['base_discriminable']['disc']}/32 discriminable, repl {P['base_discriminable']['repl']}/32; by cat disc {P['by_cat']}",
     'necessity (discovery): mean effect of swapping the PERTURBED activation into the clean input; 1.0 = fully flips to the perturbed preference, 0 = no effect',
     'layer pos_type    ' + ' '.join(f'{c:>9s}' for c in CATS) + '     all | random-pos ctrl | flipped/24']
for Lr in LAYERS:
    for pt in ('source', 'prediction'):
        xs = sel(Lm['rows'], Lr, pt); cs = [sel(Lm['rows'], Lr, pt, c) for c in CATS]
        L.append(f"{Lr:5d} {pt:11s} " + ' '.join(f"{mean(c, 'eff_swap'):9.3f}" if c else '        -' for c in cs) + f" {mean(xs, 'eff_swap'):7.3f} | {mean(xs, 'eff_rand'):13.3f} | {sum(r['d_swap'] < 0 for r in xs):3d}")
L += ['', f"same-value backfill max |effect| = {Lm['same_value_backfill_max_abs']:.2e}; versions unchanged = {Lm['versions_unchanged']}", '',
      'sufficiency (discovery): mean effect of swapping the CLEAN activation back into the perturbed input; 1.0 = fully restores the clean preference',
      'layer pos_type    ' + ' '.join(f'{c:>9s}' for c in CATS) + '     all | equal-norm rand ctrl | recovered/24 | source-swap decode: ==clean first=yc ==pert fact_clean_ok']
for Lr in LAYERS:
    for pt in ('source', 'prediction'):
        xs = sel(Rm['rows'], Lr, pt); cs = [sel(Rm['rows'], Lr, pt, c) for c in CATS]
        fs = [x for x in Rm['facts'] if x['layer'] == Lr] if pt == 'source' else None
        extra = f" | {sum(x['equals_clean'] for x in fs):2d} {sum(x['first_token_is_yc'] for x in fs):2d} {sum(x['equals_pert'] for x in fs):2d} {sum(x['fact_clean_ok'] for x in fs):2d}" if fs else ''
        L.append(f"{Lr:5d} {pt:11s} " + ' '.join(f"{mean(c, 'eff_back'):9.3f}" if c else '        -' for c in cs) + f" {mean(xs, 'eff_back'):7.3f} | {mean(xs, 'eff_rand'):17.3f} | {sum(r['d_back'] > 0 for r in xs):3d}{extra}")
L += ['', f"no-hook check: clean outputs identical before/after = {Rm['no_hook_check']['clean_identical']}; versions unchanged = {Rm['versions_unchanged']}", '',
      'A84 discovery ranking (site = layer x pos_type; weakest = min(necessity, sufficiency); intact = share of source-swap decodes equal to the clean output):']
for c in St['discovery_ranking']: L.append(f"  L{c['layer']:2d} {c['pos_type']:11s} nec {c['nec']:+.3f} suf {c['suf']:+.3f} weakest {c['weakest']:+.3f} intact {c['full_output_equal_ratio']}")
L += ['', 'selected sites: ' + json.dumps(St['selected']), '', 'replication (G16):']
for g in St['G16']:
    L.append(f"  L{g['layer']} {g['pos_type']} n={g['n']} nec {g['mean_nec']:+.3f} suf {g['mean_suf']:+.3f} | controls nec_rand {g['mean_nec_rand']:+.3f} suf_rand {g['mean_suf_rand']:+.3f} | same-direction cats {g['same_direction_cats']}/4 | intact {g['source_swap_leaves_output_intact']} | readout_only {g['readout_only']} -> passes {g['passes']}")
    for k, v in g['by_cat'].items(): L.append(f"      {k:9s} n={v['n']:2d} nec {v['nec']:+.3f} suf {v['suf']:+.3f}")
L += ['', 'G16 DECISION: ' + St['decision'], '', 'per-pair replication rows (source site):']
for r in St['replication'][:40]: L.append(f"  {r['id']} {r['cat']:9s} L{r['layer']} {r['pos_type']:11s} nec {r['nec']:+.2f} (rand {r['nec_rand']:+.2f}) suf {r['suf']:+.2f} (rand {r['suf_rand']:+.2f})")
(HERE / 'results16.txt').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L[:60]))
