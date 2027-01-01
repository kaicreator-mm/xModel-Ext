"""R47.16 (A81-A84): activation patching for intermediate-layer causal localisation. Run after A80 is DONE.

A81  pairs   32 discovery + 32 replication minimal pairs (currency / time / negation / action, 8 each per set); the two
             versions differ in ONE source item. Teacher-forced input = prompt + the common output prefix of the base; the
             target is the first token where the base continuations diverge (y_c clean, y_p perturbed). Fixed per pair:
             source span, prediction position, random control position. Records base discriminability.
A82  necess  clean input, swap in the paired perturbed activation at layers 8/15/16/23/31, SOURCE and PREDICTION position
             separately. delta = logP(y_c) - logP(y_p); necessity effect = (delta_swap - delta_clean) / (delta_pert - delta_clean).
             Controls: same-value backfill (exactly 0) and random position.
A83  suffic  perturbed input, swap back the clean activation (fixed prefix); effect = (delta_back - delta_pert) / (delta_clean - delta_pert).
             Controls: equal-norm random vector, no hook, unload. Greedy-decodes the source-position swap to record the
             translated fact (fact swapped AND sentence intact, or corrupted?).
A84  sites    <= 2 sites from the discovery set -> bidirectional swap on the replication set -> G16.
Hooks sit on decoder-layer outputs inside one model call, so everything after the patched position is recomputed.
"""
import sys, json, hashlib, time, re
from pathlib import Path
from common import *
sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
LAYERS = [8, 15, 16, 23, 31]
CATS = ['currency', 'time', 'negation', 'action']
logf = open(HERE / 'patch16.log', 'a', encoding='utf-8')
def log(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
def num(a): return ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
bur = {zh: my for my, zh in terms}
S = lambda L: LAYERS.index(L)


def greedy(src, cap=16, patch=None):
    """Greedy decode. patch = (layer, position, vector) applied to the layer output during the prefill only."""
    x = torch.tensor([ids(src)]); mask = torch.ones_like(x); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone(); h[0, patch[1]] = patch[2]
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    hs = [layers[patch[0]].register_forward_hook(hook)] if patch else []
    try: o = m(x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    finally:
        for h in hs: h.remove()
    cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True); res = []
    for _ in range(cap):
        if cur.item() == m.generation_config.eos_token_id: break
        res.append(cur.item()); mask = torch.cat([mask, torch.ones_like(cur)], 1)
        o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
    return t.decode(res)


def tf(prompt_ids, prefix, patch=None, cap_pos=None):
    """Teacher-forced forward of prompt_ids + prefix. patch = (layer, pos, vector) on the layer output.
    Returns (logits at the last position, {layer: output at cap_pos} or {})."""
    seq = prompt_ids + prefix; x = torch.tensor([seq]); mask = torch.ones_like(x); pos = mask.cumsum(-1).sub(1).clamp(min=0); cap = {}
    def mk(L):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if patch is not None and patch[0] == L: h = h.clone(); h[0, patch[1]] = patch[2]
            if cap_pos is not None and L in LAYERS: cap[L] = h[0, cap_pos].clone()
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook
    hs = [layers[L].register_forward_hook(mk(L)) for L in sorted(set(LAYERS if cap_pos is not None else []) | ({patch[0]} if patch else set()))]
    try: o = m(x, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        for h in hs: h.remove()
    assert not any(mod._forward_hooks for mod in m.modules()), 'hook left attached'
    return o.logits[0, -1], cap


def dlt(logits, yc, yp): return float(logits[yc] - logits[yp])


# ------------------------------------------------------------------ A81
def build_pairs():
    pairs = []
    def add(setn, cat, clean, pert, fc, fp, frame):
        k = len([p for p in pairs if p['set'] == setn and p['cat'] == cat])
        pairs.append(dict(id=f'{setn}_{cat[:3]}{k:02d}', set=setn, cat=cat, src_clean=clean, src_pert=pert, fact_clean=fc, fact_pert=fp, frame=frame))
    for setn, (a, b) in (('disc', (7, 36)), ('repl', (19, 52))):
        for n in (a, b):
            for c1, c2 in (('缅元', '泰铢'), ('美元', '卢比')): add(setn, 'currency', f'{num(n)} {bur[c1]} ရှိတယ်။', f'{num(n)} {bur[c2]} ရှိတယ်။', f'{n}{c1}', f'{n}{c2}', 'have')
            for c1, c2 in (('欧元', '日元'), ('人民币', '卢布')): add(setn, 'currency', f'{num(n)} {bur[c1]} လဲမယ်။', f'{num(n)} {bur[c2]} လဲမယ်။', f'{n}{c1}', f'{n}{c2}', 'exchange')
            for u1, u2 in (('分钟', '年'), ('小时', '天'), ('年', '天'), ('分钟', '小时')): add(setn, 'time', f'{num(n)} {bur[u1]} ကြာမယ်။', f'{num(n)} {bur[u2]} ကြာမယ်။', f'{n}{u1}', f'{n}{u2}', 'take')
            for c in ('缅元', '泰铢', '美元', '欧元'): add(setn, 'negation', f'{num(n)} {bur[c]} ပါ။', f'{num(n)} {bur[c]} မပါ။', f'有{n}{c}', f'没有{n}{c}', 'have_neg')
            for c in ('缅元', '泰铢'): add(setn, 'action', f'{num(n)} {bur[c]} ပေးပါ။', f'{num(n)} {bur[c]} ယူပါ။', f'给{n}{c}', f'拿{n}{c}', 'give_take')
            for c in ('美元', '人民币'): add(setn, 'action', f'{num(n)} {bur[c]}နဲ့ ဝယ်ပါ။', f'{num(n)} {bur[c]}နဲ့ ရောင်းပါ။', f'买{n}{c}', f'卖{n}{c}', 'buy_sell')
    return pairs


def a81():
    pairs = build_pairs()
    assert len(pairs) == 64 and all(sum(p['cat'] == c and p['set'] == s for p in pairs) == 8 for c in CATS for s in ('disc', 'repl'))
    train_srcs = {num(n) + ' ' + u for n in (5, 25, 800) for u, _ in terms}
    assert not train_srcs & {p['src_clean'] for p in pairs} and not train_srcs & {p['src_pert'] for p in pairs}
    d15 = json.loads((HERE.parent / 'a77_80' / 'inputs15.json').read_text(encoding='utf-8'))
    assert not {it['src'] for it in d15['items']} & ({p['src_clean'] for p in pairs} | {p['src_pert'] for p in pairs}), 'overlap with D15'
    for p in pairs:
        oc, op = greedy(p['src_clean']), greedy(p['src_pert']); tc, tp = enc(oc), enc(op)
        k = 0
        while k < min(len(tc), len(tp)) and tc[k] == tp[k]: k += 1
        pc, pp = ids(p['src_clean']), ids(p['src_pert']); e = 0
        while e < min(len(pc), len(pp)) and pc[-1 - e] == pp[-1 - e]: e += 1
        s = 0
        while s < min(len(pc), len(pp)) - e and pc[s] == pp[s]: s += 1
        g = torch.Generator().manual_seed(int(hashlib.sha256(p['id'].encode()).hexdigest()[:8], 16))
        cands = [q for q in range(len(pc) + k) if not (s <= q < len(pc) - e)]
        p.update(out_clean=oc, out_pert=op, common_prefix=tc[:k], div_pos=k, y_c=(tc[k] if k < len(tc) else None), y_p=(tp[k] if k < len(tp) else None),
                 discriminable=(k < len(tc) and k < len(tp) and tc[k] != tp[k]), prompt_len=len(pc), span=[s, len(pc) - e], rand_pos=int(cands[torch.randint(len(cands), (1,), generator=g)]))
        p['fact_clean_ok'] = re_search(p['fact_clean'], oc); p['fact_pert_ok'] = re_search(p['fact_pert'], op)
        log(p['id'], p['cat'], p['src_clean'], '->', oc, '|', p['src_pert'], '->', op, '| disc', p['discriminable'], 'span', p['span'], 'rand', p['rand_pos'])
    out = dict(task='A81', layers=LAYERS, cats=CATS, pairs=pairs,
               base_discriminable=dict(disc=sum(p['discriminable'] for p in pairs if p['set'] == 'disc'), repl=sum(p['discriminable'] for p in pairs if p['set'] == 'repl')),
               by_cat={c: dict(disc=sum(p['discriminable'] for p in pairs if p['set'] == 'disc' and p['cat'] == c), repl=sum(p['discriminable'] for p in pairs if p['set'] == 'repl' and p['cat'] == c)) for c in CATS},
               facts_ok=dict(clean=sum(p['fact_clean_ok'] for p in pairs), pert=sum(p['fact_pert_ok'] for p in pairs)),
               overlap=dict(training_family=0, d15=0), note='self-composed minimal pairs; base-model translation only; non-expert naturalness')
    (HERE / 'pairs.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A81 DONE', json.dumps(dict(base_discriminable=out['base_discriminable'], facts_ok=out['facts_ok'])))


def re_search(fact, out):
    """fact = optional Chinese prefix (有/没有/给/拿/买/卖) + number + term -> present in the output (synonym tier, Chinese numerals accepted)."""
    import semantic as S
    mo = re.match(r'^(\D*?)(\d+)(.+)$', fact); prefix, n, term = mo.group(1), mo.group(2), mo.group(3)
    yy = S.cn2num(out.replace(',', ''))
    term_re = '(?:' + (S.CUR_RE.get(term) or S.UNIT_RE.get(term) or re.escape(term)) + ')'
    return bool(re.search(r'(?<![0-9])' + n + r'(?![0-9])' + term_re, yy) and (not prefix or prefix in yy))


def setup(p):
    pc, pp = ids(p['src_clean']), ids(p['src_pert']); prefix = p['common_prefix']
    lc, _ = tf(pc, prefix); lp, _ = tf(pp, prefix); d_clean, d_pert = dlt(lc, p['y_c'], p['y_p']), dlt(lp, p['y_c'], p['y_p'])
    return pc, pp, prefix, d_clean, d_pert, p['span'][0], -1      # prediction position = last token of the teacher-forced input (identical role in both versions)


# ------------------------------------------------------------------ A82 necessity
def a82():
    P = json.loads((HERE / 'pairs.json').read_text(encoding='utf-8')); rows = []; t0 = time.time()
    for p in [q for q in P['pairs'] if q['discriminable']]:
        pc, pp, prefix, d_clean, d_pert, s, pred = setup(p); den = d_pert - d_clean
        if abs(den) < 1e-6: continue
        _, cs_p = tf(pp, prefix, cap_pos=s); _, cp_p = tf(pp, prefix, cap_pos=pred)
        _, cs_c = tf(pc, prefix, cap_pos=s); _, cp_c = tf(pc, prefix, cap_pos=pred)
        for L in LAYERS:
            for postype, pos, v_p, v_c in (('source', s, cs_p[L], cs_c[L]), ('prediction', pred, cp_p[L], cp_c[L])):
                lg, _ = tf(pc, prefix, patch=(L, pos, v_p)); d_swap = dlt(lg, p['y_c'], p['y_p'])
                lg, _ = tf(pc, prefix, patch=(L, pos, v_c)); d_same = dlt(lg, p['y_c'], p['y_p'])
                lg, _ = tf(pc, prefix, patch=(L, p['rand_pos'], v_p)); d_rand = dlt(lg, p['y_c'], p['y_p'])
                rows.append(dict(id=p['id'], set=p['set'], cat=p['cat'], layer=L, pos_type=postype, d_clean=d_clean, d_pert=d_pert, d_swap=d_swap, d_same=d_same, d_rand=d_rand,
                                 eff_swap=(d_swap - d_clean) / den, eff_same=(d_same - d_clean) / den, eff_rand=(d_rand - d_clean) / den))
        log(p['id'], f'{time.time() - t0:.0f}s')
    sel = lambda L, pt, st, c: [r for r in rows if r['layer'] == L and r['pos_type'] == pt and r['set'] == st and r['cat'] == c]
    summary = {L: {pt: {c: dict(n=len(sel(L, pt, 'disc', c)), eff_swap=sum(r['eff_swap'] for r in sel(L, pt, 'disc', c)) / max(1, len(sel(L, pt, 'disc', c))),
                          eff_rand=sum(r['eff_rand'] for r in sel(L, pt, 'disc', c)) / max(1, len(sel(L, pt, 'disc', c))), flipped=sum(r['d_swap'] < 0 for r in sel(L, pt, 'disc', c))) for c in CATS} for pt in ('source', 'prediction')} for L in LAYERS}
    out = dict(task='A82', rows=rows, n_pairs=len({r['id'] for r in rows}), summary_disc=summary, same_value_backfill_max_abs=max(abs(r['eff_same']) for r in rows), seconds=round(time.time() - t0, 1),
               versions_unchanged=(versions == [p._version for p in m.parameters()]))
    (HERE / 'loss_map.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A82 DONE', out['n_pairs'], 'pairs', out['seconds'], 's; same-value max', out['same_value_backfill_max_abs'])


# ------------------------------------------------------------------ A83 sufficiency
def a83():
    P = json.loads((HERE / 'pairs.json').read_text(encoding='utf-8')); rows = []; facts = []; t0 = time.time()
    for p in [q for q in P['pairs'] if q['discriminable'] and q['set'] == 'disc']:
        pc, pp, prefix, d_clean, d_pert, s, pred = setup(p); den = d_clean - d_pert
        if abs(den) < 1e-6: continue
        _, cs_c = tf(pc, prefix, cap_pos=s); _, cp_c = tf(pc, prefix, cap_pos=pred)
        for L in LAYERS:
            for postype, pos, v_c in (('source', s, cs_c[L]), ('prediction', pred, cp_c[L])):
                _, cur = tf(pp, prefix, cap_pos=pos); cur = cur[L]
                g = torch.Generator().manual_seed(1000 + L); r = torch.randn(v_c.shape, generator=g); r = r / r.norm() * float((v_c - cur).norm())
                lg, _ = tf(pp, prefix, patch=(L, pos, v_c)); d_back = dlt(lg, p['y_c'], p['y_p'])
                lg, _ = tf(pp, prefix, patch=(L, pos, cur + r)); d_rand = dlt(lg, p['y_c'], p['y_p'])
                rows.append(dict(id=p['id'], cat=p['cat'], layer=L, pos_type=postype, d_clean=d_clean, d_pert=d_pert, d_back=d_back, d_rand=d_rand, eff_back=(d_back - d_pert) / den, eff_rand=(d_rand - d_pert) / den,
                                 swap_norm=float((v_c - cur).norm()), act_norm=float(cur.norm())))
            # translated fact: greedy decode of the perturbed input with the clean activation swapped in at the source position (prefill patched, cache recomputed)
            out_s = greedy(p['src_pert'], patch=(L, s, cs_c[L]))
            facts.append(dict(id=p['id'], cat=p['cat'], layer=L, pos_type='source', swapped_out=out_s, base_clean=p['out_clean'], base_pert=p['out_pert'],
                              equals_clean=out_s == p['out_clean'], equals_pert=out_s == p['out_pert'], first_token_is_yc=(enc(out_s)[:1] == [p['y_c']]),
                              fact_clean_ok=re_search(p['fact_clean'], out_s), fact_pert_ok=re_search(p['fact_pert'], out_s)))
        log(p['id'], f'{time.time() - t0:.0f}s')
    sel = lambda L, pt: [r for r in rows if r['layer'] == L and r['pos_type'] == pt]
    fs = lambda L: [x for x in facts if x['layer'] == L]
    out = dict(task='A83', rows=rows, facts=facts,
               summary_disc={L: {pt: dict(n=len(sel(L, pt)), eff_back=sum(r['eff_back'] for r in sel(L, pt)) / max(1, len(sel(L, pt))), eff_rand=sum(r['eff_rand'] for r in sel(L, pt)) / max(1, len(sel(L, pt))),
                                   recovered=sum(r['d_back'] > 0 for r in sel(L, pt))) for pt in ('source', 'prediction')} for L in LAYERS},
               fact_summary={L: dict(n=len(fs(L)), equals_clean=sum(x['equals_clean'] for x in fs(L)), equals_pert=sum(x['equals_pert'] for x in fs(L)), first_token_yc=sum(x['first_token_is_yc'] for x in fs(L)),
                                  fact_clean_ok=sum(x['fact_clean_ok'] for x in fs(L))) for L in LAYERS},
               no_hook_check=dict(clean_identical=all(greedy(p['src_clean']) == p['out_clean'] for p in [q for q in P['pairs'] if q['set'] == 'disc'][:8])),
               versions_unchanged=(versions == [p._version for p in m.parameters()]), seconds=round(time.time() - t0, 1))
    (HERE / 'rescue_map.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A83 DONE', len(rows), 'rows', out['seconds'], 's', json.dumps(out['fact_summary']), out['no_hook_check'])


# ------------------------------------------------------------------ A84 sites (replication) + G16
def a84():
    Lm = json.loads((HERE / 'loss_map.json').read_text(encoding='utf-8')); Rm = json.loads((HERE / 'rescue_map.json').read_text(encoding='utf-8')); P = json.loads((HERE / 'pairs.json').read_text(encoding='utf-8'))
    mean = lambda xs, k: sum(r[k] for r in xs) / max(1, len(xs))
    cands = []
    for L in LAYERS:
        for pt in ('source', 'prediction'):
            n = mean([r for r in Lm['rows'] if r['set'] == 'disc' and r['layer'] == L and r['pos_type'] == pt], 'eff_swap'); sf = mean([r for r in Rm['rows'] if r['layer'] == L and r['pos_type'] == pt], 'eff_back')
            cands.append(dict(layer=L, pos_type=pt, nec=n, suf=sf, weakest=min(n, sf)))
    # exclude sites that only change the first word but corrupt the sentence: source swaps must leave the full output equal to the clean output in >= half of the decodes
    eq = {L: (sum(x['equals_clean'] for x in Rm['facts'] if x['layer'] == L) / max(1, len([x for x in Rm['facts'] if x['layer'] == L]))) for L in LAYERS}
    for c in cands: c['full_output_equal_ratio'] = eq[c['layer']] if c['pos_type'] == 'source' else None
    ranked = sorted(cands, key=lambda c: -c['weakest'])
    sel = [c for c in ranked if c['weakest'] > 0 and (c['pos_type'] == 'prediction' or c['full_output_equal_ratio'] >= 0.5)][:2]
    log('A84 discovery ranking', json.dumps(ranked)); log('A84 selected', json.dumps(sel))
    repl = []
    for p in [q for q in P['pairs'] if q['discriminable'] and q['set'] == 'repl']:
        pc, pp, prefix, d_clean, d_pert, s, pred = setup(p)
        if abs(d_pert - d_clean) < 1e-6: continue
        _, cs_p = tf(pp, prefix, cap_pos=s); _, cp_p = tf(pp, prefix, cap_pos=pred); _, cs_c = tf(pc, prefix, cap_pos=s); _, cp_c = tf(pc, prefix, cap_pos=pred)
        for c in sel:
            L, pt = c['layer'], c['pos_type']; pos = s if pt == 'source' else pred; v_p = (cs_p if pt == 'source' else cp_p)[L]; v_c = (cs_c if pt == 'source' else cp_c)[L]
            lg, _ = tf(pc, prefix, patch=(L, pos, v_p)); d_nec = dlt(lg, p['y_c'], p['y_p'])
            lg, _ = tf(pc, prefix, patch=(L, p['rand_pos'], v_p)); d_nec_rand = dlt(lg, p['y_c'], p['y_p'])
            _, cur = tf(pp, prefix, cap_pos=pos); cur = cur[L]
            g = torch.Generator().manual_seed(2000 + L); r = torch.randn(v_c.shape, generator=g); r = r / r.norm() * float((v_c - cur).norm())
            lg, _ = tf(pp, prefix, patch=(L, pos, v_c)); d_suf = dlt(lg, p['y_c'], p['y_p'])
            lg, _ = tf(pp, prefix, patch=(L, pos, cur + r)); d_suf_rand = dlt(lg, p['y_c'], p['y_p'])
            repl.append(dict(id=p['id'], cat=p['cat'], layer=L, pos_type=pt, d_clean=d_clean, d_pert=d_pert, nec=(d_nec - d_clean) / (d_pert - d_clean), nec_rand=(d_nec_rand - d_clean) / (d_pert - d_clean),
                             suf=(d_suf - d_pert) / (d_clean - d_pert), suf_rand=(d_suf_rand - d_pert) / (d_clean - d_pert)))
            if pt == 'source': repl[-1].update(fact_out=greedy(p['src_pert'], patch=(L, pos, v_c)), base_clean=p['out_clean'], base_pert=p['out_pert'])
    G16 = []
    for c in sel:
        xs = [r for r in repl if r['layer'] == c['layer'] and r['pos_type'] == c['pos_type']]
        if not xs: continue
        bycat = {k: dict(n=len(ys), nec=mean(ys, 'nec'), suf=mean(ys, 'suf')) for k in CATS for ys in [[r for r in xs if r['cat'] == k]] if ys}
        mn, ms, mnr, msr = mean(xs, 'nec'), mean(xs, 'suf'), mean(xs, 'nec_rand'), mean(xs, 'suf_rand')
        same_dir = sum(1 for v in bycat.values() if v['nec'] > 0 and v['suf'] > 0)
        intact = (all(r.get('fact_out') == r['base_clean'] for r in xs) if c['pos_type'] == 'source' else None)
        ok = mn > max(mnr, msr) and ms > max(mnr, msr) and same_dir >= 3 and Rm['versions_unchanged'] and Rm['no_hook_check']['clean_identical'] and (intact in (None, True))
        G16.append(dict(layer=c['layer'], pos_type=c['pos_type'], n=len(xs), mean_nec=mn, mean_suf=ms, mean_nec_rand=mnr, mean_suf_rand=msr, by_cat=bycat, same_direction_cats=same_dir,
                        source_swap_leaves_output_intact=intact, passes=ok, readout_only=(c['layer'] == 31 and c['pos_type'] == 'prediction')))
    out = dict(task='A84', discovery_ranking=ranked, selected=sel, replication=repl, G16=G16, unload=dict(versions_unchanged=Rm['versions_unchanged'], no_hook_check=Rm['no_hook_check']),
               decision=('SITE_FOUND' if any(g['passes'] and not g['readout_only'] for g in G16) else 'READOUT_ONLY' if any(g['passes'] for g in G16) else 'NO_QUALIFIED_SITE'))
    (HERE / 'sites.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A84 DONE', json.dumps(dict(decision=out['decision'], G16=[dict(layer=g['layer'], pos_type=g['pos_type'], passes=g['passes'], nec=round(g['mean_nec'], 3), suf=round(g['mean_suf'], 3), rand=round(g['mean_nec_rand'], 3), rand_suf=round(g['mean_suf_rand'], 3), cats=g['same_direction_cats']) for g in G16])))


{'pairs': a81, 'necess': a82, 'suffic': a83, 'sites': a84}[sys.argv[1]]()
