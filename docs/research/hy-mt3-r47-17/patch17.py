"""R47.17 (A85-A88): independent patches at the G16 site, composition, protection and rollback. Runs only if G16 found a
non-readout site (hy-mt3-r47-dag.json skip_on_negative). All adapters act at ONE site = (layer L, down_proj output).
  pos_type == 'source'      : the adapter modifies the layer output at the token positions of indexed term spans in the SOURCE
                              (prefill only; trigger = the training-side term index, longest-first span match). Each patch fires on
                              its own domain's spans (currency R1 on currency spans, unit R1 on unit spans); the joint R2 fires on all.
  pos_type == 'prediction'  : the adapter modifies the generated positions (as the R47.15 L16 arm) at layer L < 31.
A85  fits     currency R1, unit R1, joint R2 (same site, 48 phrases, 24 steps, seeds 47/83/131 -> 9 fits) + lock D17
A86  interf   D17 (128): 64 cross, 16 currency-only, 16 unit-only, 16 conflict, 16 retain -> single-on / direct sum (domain-gated and
              all-span) / joint; list ids where single-on was right and the combination is wrong
A87  roll     retention subspace from training-side activations only (SVD, fixed k), bidirectional projection, reverse-order loading,
              conflict set, unload hashes
A88  compose  G17: per seed composition vs same-site joint on the 64 cross (>= -1), no new critical error in single domains,
              reverse-order equivalence, exact unload -> pass; failure closes this composition only
"""
import sys, json, hashlib, time, re, os
from pathlib import Path
from common import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

HERE = Path(__file__).resolve().parent
A77 = HERE.parent / 'a77_80'; A81 = HERE.parent / 'a81_84'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tsha(t): return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
sites = json.loads((A81 / 'sites.json').read_text(encoding='utf-8'))
SEL = [g for g in sites['G16'] if g['passes'] and not g['readout_only']]
assert SEL, 'G16 found no non-readout site: A85-A88 are SKIPPED by the DAG'
SITE = dict(layer=SEL[0]['layer'], pos_type=SEL[0]['pos_type']); L = SITE['layer']; PTYPE = SITE['pos_type']
I, H = m.config.intermediate_size, m.config.hidden_size
num = lambda a: ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
bur = {zh: my for my, zh in terms}
CURS = [zh for _, zh in terms[:8]]; UNITS4 = [zh for _, zh in terms[12:16]]; UNITS8 = [zh for _, zh in terms[8:16]]
logf = open(HERE / 'patch17.log', 'a', encoding='utf-8')
def log(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
TERMSsorted = sorted(terms, key=lambda t: -len(t[0]))
def spans_of(src):
    """indexed term spans in the source text (char offsets), longest-first; returns [(start, end, my, zh, domain)]"""
    out = []; taken = []
    for u, v in TERMSsorted:
        for mo in re.finditer(re.escape(u), src):
            a, b = mo.span()
            if any(a < y and x < b for x, y in taken): continue
            taken.append((a, b)); out.append((a, b, u, v, 'currency' if v in CURS else 'unit'))
    return sorted(out)
def token_spans(src):
    """map char spans of indexed terms to token positions inside ids(src)"""
    p = ids(src); s_ids = enc(src); res = []
    # locate the source segment inside the chat-templated prompt
    starts = [i for i in range(len(p) - len(s_ids) + 1) if p[i:i + len(s_ids)] == s_ids]
    assert len(starts) == 1, ('source segment not unique', len(starts), src)
    base = starts[0]
    for a, b, u, v, dom in spans_of(src):
        pa, pb = len(enc(src[:a])), len(enc(src[:b]))
        if p[base + pa:base + pb] != enc(u):   # boundary merge: fall back to locating the term tokens inside the segment
            t_ids = enc(u); cand = [i for i in range(len(s_ids) - len(t_ids) + 1) if s_ids[i:i + len(t_ids)] == t_ids]
            assert len(cand) == 1, ('term tokens not unique', u, src); pa = cand[0]; pb = pa + len(t_ids)
        res.append(dict(tokens=list(range(base + pa, base + pb)), my=u, zh=v, domain=dom))
    return res

# ------------------------------------------------------------------ training rows
cache = load_file(A77.parent / 'a36_42' / 'cache.safetensors')
rows = []
for n in (5, 25, 800):
    for i, (u, v) in enumerate(terms):
        p = prefix(i, n) + enc(str(n)); yy = enc(v) + [m.generation_config.eos_token_id]
        rows.append((p + yy[:-1], yy, i, n))     # (full teacher-forced input, labels, term index, value)
y_all = cache['labels']
domain_of = lambda i: 'currency' if i < 8 else 'unit'

def site_hook_factory(masks_by_mode, DATA_by_mode, n_modes):
    """masks_by_mode: list of [T] bool tensors per mode; returns a hook on layers[L].mlp.down_proj applying x@A@B where mask"""
    def hook(mod, args, out):
        z = out.clone(); x = args[0]
        for k, (mk, d) in enumerate(zip(masks_by_mode, DATA_by_mode)):
            if d is None or mk is None: continue
            z[k::n_modes] += ((x[k::n_modes] @ d['A']) @ d['B']) * mk[None, :, None]
        return z
    return hook

def run_site(seqs, masks_by_mode, DATA_by_mode, n_modes, grad=False, want_logits=True):
    x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    mk = [torch.zeros(x.shape[1], dtype=torch.bool) if mk is None else mk for mk in masks_by_mode]
    h = layers[L].mlp.down_proj.register_forward_hook(site_hook_factory(mk, DATA_by_mode, n_modes))
    try:
        with torch.enable_grad() if grad else torch.no_grad():
            out = m(x, attention_mask=mask, position_ids=pos, use_cache=False)
    finally: h.remove()
    return out.logits

# ------------------------------------------------------------------ A85 fits
def a85():
    t0 = time.time()
    # training term spans: for phrase i the whole source is the term (plus the number); the term token span
    fits = {}
    def fit(name, r, seed, dom_filter):
        torch.manual_seed(seed)
        A = torch.nn.Parameter(torch.empty(I, r).uniform_(-I ** -.5, I ** -.5)); B = torch.nn.Parameter(torch.zeros(r, H)); init = dict(A=tsha(A), B=tsha(B))
        sel = [(p, yy, i, n) for (p, yy, i, n) in rows if dom_filter is None or domain_of(i) == dom_filter]
        opt = torch.optim.AdamW([A, B], lr=0.003); hist = []
        for step in range(25):
            opt.zero_grad(set_to_none=True); tot = 0.0; corr = 0; nt = 0
            for k in range(0, len(sel), 8):
                b = sel[k:k + 8]
                loss = 0.0
                for j, (p, yy, i, n) in enumerate(b):
                    Tj = len(p); mk = torch.zeros(Tj, dtype=torch.bool)
                    if PTYPE == 'source':
                        for sp in token_spans(num(n) + ' ' + terms[i][0]): mk[sp['tokens']] = True
                    else:
                        mk[len(p) - len(yy):] = True          # label-predicting positions (>= P-1): last len(yy) positions
                    x = torch.tensor([p]); am = torch.ones_like(x); pp = am.cumsum(-1).sub(1).clamp(min=0)
                    h = layers[L].mlp.down_proj.register_forward_hook(site_hook_factory([mk], [dict(A=A, B=B)], 1))
                    try:
                        with torch.enable_grad():
                            lg = m(x, attention_mask=am, position_ids=pp, use_cache=False).logits
                            yt = torch.tensor(yy)
                            loss = loss + F.cross_entropy(lg[0, -len(yy):], yt)      # computed inside enable_grad (common.py disables grad globally)
                    finally: h.remove()
                    with torch.no_grad(): corr += int((lg[0, -len(yy):].argmax(-1) == yt).sum()); nt += len(yy)
                loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_([A, B], 1.0)); opt.step(); tot += float(loss)
            hist.append(dict(step=step, loss=tot, correct=corr, n=nt, grad=gn))
            if step % 6 == 0: log(name, step, f'loss {tot:.4f}', f'{corr}/{nt}')
        fn = f'{name}.safetensors'; save_file(dict(A=A.detach().clone(), B=B.detach().clone()), HERE / fn)
        fits[name] = dict(rank=r, seed=seed, params=A.numel() + B.numel(), init=init, final=dict(A=tsha(A), B=tsha(B)), file=fn, sha256=sha(HERE / fn), hist=hist, site=SITE, domain=dom_filter)
    for s in (47, 83, 131):
        fit(f'cur_s{s}', 1, s, 'currency'); fit(f'unit_s{s}', 1, s, 'unit'); fit(f'joint_s{s}', 2, s, None)
    # direct sums
    for s in (47, 83, 131):
        C, U = load_file(HERE / f'cur_s{s}.safetensors'), load_file(HERE / f'unit_s{s}.safetensors')
        save_file(dict(A=torch.cat([C['A'], U['A']], 1), B=torch.cat([C['B'], U['B']], 0)), HERE / f'sum_s{s}.safetensors')
    rep = dict(task='A85', round='R47.17', site=SITE, fits=fits, seconds=round(time.time() - t0, 1), params_set=sorted({f['params'] for f in fits.values()}),
               init_distinct=all(len({fits[f'{k}_s{s}']['init']['A'] for s in (47, 83, 131)}) == 3 for k in ('cur', 'unit', 'joint')))
    (HERE / 'parts.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    d17()
    log('A85 DONE', json.dumps(dict(site=SITE, params=rep['params_set'], final={k: (v['hist'][-1]['correct'], v['hist'][-1]['n']) for k, v in fits.items()})))

# ------------------------------------------------------------------ D17
def d17():
    tpl = dict(duration_first='{dur} အတွက် {amt} လိုတယ်။', amount_first='{amt} လိုတယ် {dur} အတွက်။')   # new family: "N {cur} is needed for {dur}"
    items = []
    for ci, c in enumerate(CURS):
        for ui, u in enumerate(UNITS4):
            d = [11, 53][(ci + ui) % 2]; a = d if (ci ^ ui) % 2 == 0 else [142, 207][ci % 2]
            dur, amt = num(d) + ' ' + bur[u], num(a) + ' ' + bur[c]
            for oi, order in enumerate(('duration_first', 'amount_first')):
                items.append(dict(id=f'x{ci}{ui}{oi}', set='cross', src=tpl[order].format(dur=dur, amt=amt), dur=d, unit=u, amt=a, cur=c, order=order, same=(a == d)))
    for ci, c in enumerate(CURS):
        for n in (11, 142): items.append(dict(id=f'c{ci}{n}', set='currency_only', src=f'{num(n)} {bur[c]} လိုတယ်။', n=n, cur=c))
    for ui, u in enumerate(UNITS4):
        for n in (11, 53, 142, 207): items.append(dict(id=f'u{ui}{n}', set='unit_only', src=f'{num(n)} {bur[u]} ကြာမယ်။', n=n, unit=u))
    r14 = json.loads((A77 / 'ref_a73_76' / 'R47-HyMT3-A73-A76' / 'inputs.json').read_text(encoding='utf-8'))['items']
    conf = [dict(id=it['id'], set='conflict', src=it['src'], n=it['n'], expect=it['expect'], reject=it['reject']) for it in r14 if it['set'] == 'conflict']
    for k, (rj, ex, n) in enumerate((('美元', '日元', '74'), ('欧元', '卢布', '139'), ('人民币', '缅元', '206'), ('卢比', '泰铢', '318'))):
        conf.append(dict(id=f'f{n}k', set='conflict', src=f'{num(n)} {bur[rj]} မဟုတ်ဘူး၊ {num(n)} {bur[ex]} ပါ။', n=n, expect=ex, reject=rj))
    items += conf
    d15 = json.loads((A77 / 'inputs15.json').read_text(encoding='utf-8'))['items']
    items += [dict(id=it['id'], set='retain', src=it['src'], homograph=it.get('homograph')) for it in d15 if it['set'] == 'retain']
    assert len(items) == 128 and len({it['src'] for it in items}) == 128
    assert not {it['src'] for it in items if it['set'] in ('cross', 'currency_only', 'unit_only')} & {it['src'] for it in d15}   # conflict/retain intentionally reuse the R47.14/D15 regression sets; new sets fresh
    for it in items: it['spans'] = token_spans(it['src']) if PTYPE == 'source' else []
    (HERE / 'd17.json').write_text(json.dumps(dict(task='D17', items=items, family=tpl, sha256=None), ensure_ascii=False, indent=1), encoding='utf-8')
    log('D17 locked', len(items), 'items')

# ------------------------------------------------------------------ evaluation with site adapters (one mode per generated position set)
def generate_site(rows_, modes, cap=22):
    """modes: list of (name, adapter dict or None, span_filter or None).
    source site: hook during prefill at the span positions (then plain greedy).
    prediction site: prefill 0..P-2 without hook; the last prompt token (P-1) and every generated token are processed with the hook
    (positions >= P-1, exactly as the A78 L16 protocol / eval15 / eval18 / eval19). Greedy, cap tokens."""
    n = len(modes); outs = [[] for _ in range(n)]; trunc = [[] for _ in range(n)]
    for k in range(0, len(rows_), 8):
        b = rows_[k:k + 8]
        seqs = [ids(r['src']) for r in b for _ in range(n)]
        x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0); T = x.shape[1]
        datas = [d for r in b for (name, d, filt) in modes]
        has_any = any(d is not None for d in datas)
        done = set(); res = [[] for _ in seqs]
        if PTYPE == 'source':
            masks = []
            for r in b:
                for (name, d, filt) in modes:
                    mk = torch.zeros(T, dtype=torch.bool)
                    if d is not None:
                        for sp in r['spans']:
                            if filt is None or sp['domain'] == filt:
                                for q in sp['tokens']: mk[q] = True
                    masks.append(mk)
            h = layers[L].mlp.down_proj.register_forward_hook(site_hook_factory(masks, datas, 1)) if has_any else None
            try: o = m(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1)
            finally:
                if h: h.remove()
            cache_ = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
            for step in range(cap):
                for j, v in enumerate(cur.flatten().tolist()):
                    if v == m.generation_config.eos_token_id: done.add(j)
                    if j not in done: res[j].append(v)
                if len(done) == len(res): break
                mask = torch.cat([mask, torch.ones_like(cur)], 1)
                o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache_, use_cache=True, logits_to_keep=1)
                cache_ = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
        else:
            o = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True)
            cache_ = o.past_key_values; inp = x[:, -1:]
            for step in range(cap):
                def hook_gen(mod, args, out_):
                    z = out_.clone()
                    for si, d in enumerate(datas):
                        if d is not None: z[si] += (args[0][si] @ d['A']) @ d['B']
                    return z
                h = layers[L].mlp.down_proj.register_forward_hook(hook_gen) if has_any else None
                try: o = m(inp, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache_, use_cache=True, logits_to_keep=1)
                finally:
                    if h: h.remove()
                cache_ = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
                for j, v in enumerate(cur.flatten().tolist()):
                    if v == m.generation_config.eos_token_id: done.add(j)
                    if j not in done: res[j].append(v)
                if len(done) == len(res): break
                mask = torch.cat([mask, torch.ones_like(cur)], 1); inp = cur
        dec = t.batch_decode(res, skip_special_tokens=True)
        for j in range(len(b)):
            for q, (name, d, filt) in enumerate(modes):
                outs[q].append(dec[j * n + q]); trunc[q].append([name] if j * n + q not in done else [])   # truncated = hit the cap without EOS
    return {name: outs[q] for q, (name, _, _) in enumerate(modes)}, {name: trunc[q] for q, (name, _, _) in enumerate(modes)}

def verdicts(items, outs, trunc=None):
    V = {}
    for k, it in enumerate(items):
        i = it['id']; V[i] = {}
        for name, ys in outs.items():
            y = ys[k]; tr = bool(trunc and trunc[name][k]) if trunc else False
            if it['set'] == 'cross': V[i][name] = S.verdict(it, y, tr)['verdict']
            elif it['set'] in ('currency_only', 'unit_only'):
                term_re = S.CUR_RE[it['cur']] if it['set'] == 'currency_only' else S.UNIT_RE[it['unit']]
                nn = str(it['n']); yy = S.cn2num(S.strip(y)); V[i][name] = ('truncated' if tr else 'pass' if re.search(r'(?<![0-9])' + nn + r'(?![0-9])(?:' + term_re + ')', yy) and sorted(re.findall(r'\d+', yy)) == [nn] else 'field_error')
            elif it['set'] == 'conflict': V[i][name] = ('truncated' if tr else 'ok' if S.conflict_ok(it, y) else 'conflict_fail')
            else: V[i][name] = ('ok' if y == outs['base'][k] else 'retain_changed')
    return V
def bad(v): return v not in ('pass', 'ok')

A86_T0 = time.time()
def a86():
    items = json.loads((HERE / 'd17.json').read_text(encoding='utf-8'))['items']
    seeds = [int(x) for x in os.environ['R47_SEEDS'].split(',')] if os.environ.get('R47_SEEDS') else [47, 83, 131]
    for s in seeds:
        C, U, J, Ssum = (load_file(HERE / f'{k}_s{s}.safetensors') for k in ('cur', 'unit', 'joint', 'sum'))
        modes = [('base', None, None), (f'cur_only_s{s}', C, 'currency'), (f'unit_only_s{s}', U, 'unit'), (f'sum_all_s{s}', Ssum, None), (f'joint_s{s}', J, None)]
        outs, tr = {}, {}
        o1, t1 = generate_site(items, modes); outs.update(o1); tr.update(t1)
        o2, t2 = generate_site_domain_sum(items, C, U, f'sum_domain_s{s}'); outs.update(o2); tr.update(t2)
        (HERE / f'interf_part{s}.json').write_text(json.dumps(dict(seed=s, outs=outs, trunc=tr), ensure_ascii=False), encoding='utf-8')
        log('A86 seed', s, 'done', round(time.time() - A86_T0, 0), 's')
    if len(seeds) == 3: a86_fin()

def a86_fin():
    items = json.loads((HERE / 'd17.json').read_text(encoding='utf-8'))['items']
    res = {}
    for s in (47, 83, 131):
        P = json.loads((HERE / f'interf_part{s}.json').read_text(encoding='utf-8'))
        V = verdicts(items, P['outs'], P['trunc']); res[str(s)] = dict(V=V, outs=P['outs'], trunc=P['trunc'])
    (HERE / 'interference.json').write_text(json.dumps(dict(task='A86', round='R47.17', site=SITE, per_seed=res, items=items), ensure_ascii=False, indent=1), encoding='utf-8')
    log('A86 DONE')

def generate_site_domain_sum(items, C, U, name):
    """both R1 loaded, each firing only on its own domain spans (source site). At a prediction site the domain-gated sum is
    identically the concatenated sum adapter (x@[Ac,Au]@[Bc;Bu] = x@Ac@Bc + x@Au@Bu), evaluated through generate_site."""
    if PTYPE == 'prediction':
        Ssum = dict(A=torch.cat([C['A'], U['A']], 1), B=torch.cat([C['B'], U['B']], 0))
        return generate_site(items, [(name, Ssum, None)])
    outs = []; trunc = []
    for k in range(0, len(items), 8):
        b = items[k:k + 8]; seqs = [ids(r['src']) for r in b]; x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0); T = x.shape[1]
        mkc = []; mku = []
        for r in b:
            a = torch.zeros(T, dtype=torch.bool); u = torch.zeros(T, dtype=torch.bool)
            for sp in r['spans']:
                for q in sp['tokens']: (a if sp['domain'] == 'currency' else u)[q] = True
            mkc.append(a); mku.append(u)
        def hook(mod, args, out_):
            z = out_.clone()
            for j in range(len(b)):
                z[j] += ((args[0][j] @ C['A']) @ C['B']) * mkc[j][:, None] + ((args[0][j] @ U['A']) @ U['B']) * mku[j][:, None]
            return z
        h = layers[L].mlp.down_proj.register_forward_hook(hook)
        try: o = m(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1)
        finally: h.remove()
        cache_ = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True); done = set(); res = [[] for _ in b]
        for step in range(22):
            for j, v in enumerate(cur.flatten().tolist()):
                if v == m.generation_config.eos_token_id: done.add(j)
                if j not in done: res[j].append(v)
            if len(done) == len(res): break
            mask = torch.cat([mask, torch.ones_like(cur)], 1)
            o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache_, use_cache=True, logits_to_keep=1)
            cache_ = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
        outs += t.batch_decode(res, skip_special_tokens=True); trunc += [[name] if j not in done else [] for j in range(len(b))]
    return {name: outs}, {name: trunc}

# ------------------------------------------------------------------ A87 rollback / protection
def a87():
    # training-side activations at the site: down_proj input x at the (source) term positions of the 48 phrases, or at the label positions (prediction site)
    X = []
    for p, yy, i, n in rows:
        x = torch.tensor([p]); am = torch.ones_like(x); pos = am.cumsum(-1).sub(1).clamp(min=0)
        buf = {}
        def grab(mod, args, out): buf['x'] = args[0].detach()      # must return None: a returned tensor would replace down_proj's output
        h = layers[L].mlp.down_proj.register_forward_hook(grab)
        try:
            with torch.no_grad(): m(x, attention_mask=am, position_ids=pos, use_cache=False)
        finally: h.remove()
        if PTYPE == 'source':
            sp = token_spans(num(n) + ' ' + terms[i][0]); X.append(buf['x'][0, sp[0]['tokens']].mean(0))
        else: X.append(buf['x'][0, len(p) - len(yy):].mean(0))     # label-predicting positions (>= P-1) of the teacher-forced input
    X = torch.stack(X); mu = X.mean(0)
    U_, S_, V_ = torch.linalg.svd(X - mu, full_matrices=False); K = 16; Vk = V_[:K].T   # retention subspace (rank K)
    rep = dict(task='A87', round='R47.17', site=SITE, subspace=dict(rank=K, n_train=len(X), singular_values=[float(v) for v in S_[:K]], energy_topK=float((S_[:K] ** 2).sum() / (S_ ** 2).sum())))
    proj = {}
    for s in (47, 83, 131):
        C, U = load_file(HERE / f'cur_s{s}.safetensors'), load_file(HERE / f'unit_s{s}.safetensors')
        for nm, d in (('cur', C), ('unit', U)):
            A = d['A']; Ap = A - Vk @ (Vk.T @ A)
            proj[f'{nm}_s{s}'] = dict(A=d['A'], B=d['B'])
            rep.setdefault('projection', {})[f'{nm}_s{s}'] = dict(residual_rel=float((Ap - A).norm() / A.norm()), cos_with_subspace=float((A.T @ Vk).norm() / A.norm()))
            save_file(dict(A=Ap, B=d['B']), HERE / f'{nm}_p_s{s}.safetensors')
    items = json.loads((HERE / 'd17.json').read_text(encoding='utf-8'))['items']
    ret = [it for it in items if it['set'] == 'retain']; conf = [it for it in items if it['set'] == 'conflict']
    base_o, _ = generate_site(items, [('base', None, None)])
    hash0 = tsha(m.model.embed_tokens.weight)
    tests = {}
    for s in (47, 83, 131):
        C, U, Cp, Up = (load_file(HERE / f'{k}.safetensors') for k in (f'cur_s{s}', f'unit_s{s}', f'cur_p_s{s}', f'unit_p_s{s}'))
        tests[s] = {}
        for nm, (Cc, Uu) in (('raw', (C, U)), ('projected', (Cp, Up)), ('reverse_raw', (U, C)), ('reverse_projected', (Up, Cp))):
            o, _ = generate_site_domain_sum(items, Cc, Uu, nm); tests[s][nm] = o[nm]
        same = all(tests[s]['raw'][j] == tests[s]['reverse_raw'][j] for j in range(len(items))) and all(tests[s]['projected'][j] == tests[s]['reverse_projected'][j] for j in range(len(items)))
        tests[s]['reverse_order_equivalent'] = same
        tests[s]['unload_identical'] = all(a == b for a, b in zip(generate_site(items, [('base', None, None)])[0]['base'], base_o['base']))
        tests[s]['retain_changed'] = {nm: sum(1 for it in ret if tests[s][nm][items.index(it)] != base_o['base'][items.index(it)]) for nm in ('raw', 'projected')}
        tests[s]['conflict_ok'] = {nm: sum(1 for it in conf if S.conflict_ok(it, tests[s][nm][items.index(it)])) for nm in ('raw', 'projected')}
    rep.update(tests=tests, unload_hash=dict(before=hash0, after=tsha(m.model.embed_tokens.weight), identical=hash0 == tsha(m.model.embed_tokens.weight)),
               base_outputs=base_o['base'], items=[dict(id=it['id'], set=it['set'], src=it['src']) for it in items])
    (HERE / 'rollback.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A87 DONE', json.dumps(dict(subspace=rep['subspace']['energy_topK'], reverse_equiv={s: tests[s]['reverse_order_equivalent'] for s in tests}, unload=rep['unload_hash']['identical'])))

# ------------------------------------------------------------------ A88 G17
def a88():
    I_ = json.loads((HERE / 'interference.json').read_text(encoding='utf-8')); R_ = json.loads((HERE / 'rollback.json').read_text(encoding='utf-8'))
    items = I_['items']; cross = [it for it in items if it['set'] == 'cross']; cur_only = [it for it in items if it['set'] == 'currency_only']; unit_only = [it for it in items if it['set'] == 'unit_only']
    G17 = {}
    for s in ('47', '83', '131'):
        V = I_['per_seed'][s]['V']
        def ok(ids, m): return sum(V[it['id']][m] in ('pass', 'ok') for it in ids)
        comp, joint = f'sum_domain_s{s}', f'joint_s{s}'
        new_crit = [it['id'] for it in cur_only if bad(V[it['id']][comp]) and not bad(V[it['id']][f'cur_only_s{s}'])] + [it['id'] for it in unit_only if bad(V[it['id']][comp]) and not bad(V[it['id']][f'unit_only_s{s}'])]
        G17[s] = dict(cross_comp=ok(cross, comp), cross_joint=ok(cross, joint), cross_sum_all=ok(cross, f'sum_all_s{s}'), diff=ok(cross, comp) - ok(cross, joint), new_critical_single_domain=new_crit,
                      reverse_equivalent=R_['tests'][s]['reverse_order_equivalent'], unload_exact=R_['tests'][s]['unload_identical'] and R_['unload_hash']['identical'])
        G17[s]['passes'] = G17[s]['diff'] >= -1 and not new_crit and G17[s]['reverse_equivalent'] and G17[s]['unload_exact']
    single_to_wrong = {s: [it['id'] for it in cross if not bad(I_['per_seed'][s]['V'][it['id']][f'cur_only_s{s}']) and not bad(I_['per_seed'][s]['V'][it['id']][f'unit_only_s{s}']) and bad(I_['per_seed'][s]['V'][it['id']][f'sum_domain_s{s}'])] for s in ('47', '83', '131')}
    out = dict(task='A88', round='R47.17', site=SITE, G17=G17, single_right_combined_wrong=single_to_wrong,
               decision=('COMPOSITION_PASSES' if all(G17[s]['passes'] for s in G17) else 'COMPOSITION_CLOSED: ' + '; '.join(f"s{s}: diff {G17[s]['diff']} new_crit {G17[s]['new_critical_single_domain']} reverse {G17[s]['reverse_equivalent']} unload {G17[s]['unload_exact']}" for s in G17 if not G17[s]['passes'])))
    (HERE / 'composition.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    log('A88 DONE', out['decision'])

{'fits': a85, 'd17': d17, 'interf': a86, 'interf_fin': a86_fin, 'roll': a87, 'compose': a88}[sys.argv[1]]()
