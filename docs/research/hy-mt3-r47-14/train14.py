"""A75: three-seed retraining on the R47.11 cache. Reuses the a61_64 / a50_56 training method unchanged
(same cache, AdamW lr .003, 24 optimiser steps, grad clip 1, A ~ U(-6144^-0.5, 6144^-0.5), B = 0)
with the hardcoded `torch.manual_seed(47)` replaced by a parameter.

- verifies the cache: labels == term tokens + EOS, activations == fresh capture on the frozen base
- records the initial parameter digest of every fit and checks the three seeds initialise differently
- trains, per seed, joint Rank 2 (all 48 phrases) and the two domain Rank 1 (money / unit), 24 steps each
- compares the seed-47 joint Rank 2 with the reference r2.safetensors used in R47.12–R47.13
Writes train_report.json, train.log and *_s{seed}.safetensors (private; never committed).
"""
from common import *
import torch.nn.functional as F, hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tsha(t): return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


CACHE = HERE.parent / 'a36_42' / 'cache.safetensors'
REF_R2 = HERE.parent / 'a65_68' / 'r2.safetensors'
assert sha(CACHE) == cfg['sha256']['cache.safetensors'], 'cache digest mismatch'
assert sha(REF_R2) == cfg['sha256']['r2.safetensors'], 'reference r2 digest mismatch'
assert sha(HERE / 'ref_a61_64' / 'train.py') == cfg['sha256']['ref_a61_64/train.py'] and sha(HERE / 'ref_a50_56' / 'train.py') == cfg['sha256']['ref_a50_56/train.py']
L = layers[31]
LOG = open(HERE / 'train.log', 'w', encoding='utf-8')
def log(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

c = load_file(CACHE)
y = c['labels']
eos = m.generation_config.eos_token_id
domain = torch.tensor([i // 8 for i, n in train for _ in enc(terms[i][1]) + [eos]])
assert y.tolist() == [v for i, n in train for v in enc(terms[i][1]) + [eos]], 'cache labels != term tokens'
assert int(domain.sum()) == 48 and len(y) == 111

# ---- cache verification: fresh capture on the frozen base must reproduce xfull / zfull
def capture(rows):
    buf = {}
    def grab(k):
        def f(mod, args, out): buf[k] = args[0]
        return f
    handles = [mod.register_forward_hook(grab(k)) for k, mod in [('x', L.mlp.down_proj)]]
    def last(mod, args, z): buf['z'] = z[0] if isinstance(z, tuple) else z
    handles.append(L.register_forward_hook(last))
    out = []
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        run([p + yy[:-1] for p, yy in b])
        for j, (_, yy) in enumerate(b): out.append([buf[k][j, -len(yy):].clone() for k in ('x', 'z')])
    for h in handles: h.remove()
    return [torch.cat(q) for q in zip(*out)]

rows = [(prefix(i, n) + enc(str(n)), enc(v) + [eos]) for n in [5, 25, 800] for i, (u, v) in enumerate(terms)]
xf, zf = capture(rows)
cache_check = dict(labels_match=True, x_equal=torch.equal(xf, c['xfull']), z_equal=torch.equal(zf, c['zfull']),
                   x_maxdiff=float((xf - c['xfull']).abs().max()), z_maxdiff=float((zf - c['zfull']).abs().max()))
log('cache_check', json.dumps(cache_check))
assert cache_check['x_maxdiff'] < 1e-3 and cache_check['z_maxdiff'] < 1e-3, cache_check   # same base, CPU-vs-GPU rounding tolerated; training uses the cached tensors

# ---- fit: reference method with the seed as a parameter
def fit(b, r, seed, name):
    torch.manual_seed(seed)
    x, z, yy = b
    A = torch.nn.Parameter(torch.empty(6144, r).uniform_(-6144 ** -.5, 6144 ** -.5))
    B = torch.nn.Parameter(torch.zeros(r, 2048))
    init = dict(A=tsha(A), B=tsha(B))
    params = [A, B]; hist = []
    with torch.enable_grad():
        opt = torch.optim.AdamW(params, lr=cfg['train_lr'])
        for step in range(cfg['train_steps'] + 1):
            opt.zero_grad(set_to_none=True)
            logits = m.lm_head(m.model.norm(z + x @ A @ B))
            loss = F.cross_entropy(logits, yy)
            hist.append(dict(step=step, loss=float(loss.detach()), correct=int((logits.argmax(-1) == yy).sum()), n=len(yy)))
            if step % 6 == 0: log(name, step, hist[-1]['loss'], hist[-1]['correct'], len(yy))
            if step == cfg['train_steps']: break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg['train_clip'])
            opt.step()
    return dict(A=A.detach().clone(), B=B.detach().clone()), init, hist

report = dict(round=cfg['round'], cache_sha256=sha(CACHE), cache_check=cache_check, torch_threads=torch.get_num_threads(),
              seeds=cfg['seeds'], steps=cfg['train_steps'], lr=cfg['train_lr'], clip=cfg['train_clip'], fits={}, files={})
mask = {0: domain == 0, 1: domain == 1}
fits_by_name = {n: [] for n in ('r2', 'money', 'unit')}
t0 = time.time()
for s in cfg['seeds']:
    out = {}
    for name, b, r in (('r2', (c['xfull'], c['zfull'], y), 2), ('money', (c['xfull'][mask[0]], c['zfull'][mask[0]], y[mask[0]]), 1),
                       ('unit', (c['xfull'][mask[1]], c['zfull'][mask[1]], y[mask[1]]), 1)):
        params, init, hist = fit(b, r, s, f'{name}_s{s}')
        assert torch.isfinite(params['A']).all() and torch.isfinite(params['B']).all()
        fn = f'{name}_s{s}.safetensors'; save_file(params, HERE / fn)
        report['fits'][f'{name}_s{s}'] = dict(rank=r, seed=s, tokens=len(b[2]), init=init, init_A_sha16=init['A'][:16],
                                             final=dict(A=tsha(params['A']), B=tsha(params['B'])), last=hist[-1], hist=hist, file=fn, file_sha256=sha(HERE / fn))
        fits_by_name[name].append(init['A']); out[name] = params
    S = dict(A=torch.cat([out['money']['A'], out['unit']['A']], 1), B=torch.cat([out['money']['B'], out['unit']['B']], 0))
    fn = f'sum_s{s}.safetensors'; save_file(S, HERE / fn)
    report['files'][fn] = sha(HERE / fn)
# three initialisations must differ (per adapter family)
report['init_distinct'] = {n: len(set(v)) == len(cfg['seeds']) for n, v in fits_by_name.items()}
report['init_distinct_all'] = all(report['init_distinct'].values())
assert report['init_distinct_all'], report['init_distinct']
# parameter count parity: joint Rank 2 == sum of two Rank 1 == orth variant
pc = lambda d: d['A'].numel() + d['B'].numel()
report['param_count'] = {f'r2_s{s}': pc(load_file(HERE / f'r2_s{s}.safetensors')) for s in cfg['seeds']}
report['param_count'].update({f'sum_s{s}': pc(load_file(HERE / f'sum_s{s}.safetensors')) for s in cfg['seeds']})
assert len(set(report['param_count'].values())) == 1
# seed-47 joint Rank 2 vs the reference used in R47.12-R47.13
ref = load_file(REF_R2); mine = load_file(HERE / 'r2_s47.safetensors')
report['seed47_vs_reference_r2'] = dict(reference_sha256=sha(REF_R2), mine_sha256=sha(HERE / 'r2_s47.safetensors'),
    byte_identical=sha(REF_R2) == sha(HERE / 'r2_s47.safetensors'), A_allclose=torch.allclose(ref['A'], mine['A'], atol=0, rtol=0), B_allclose=torch.allclose(ref['B'], mine['B'], atol=0, rtol=0),
    A_maxdiff=float((ref['A'] - mine['A']).abs().max()), B_maxdiff=float((ref['B'] - mine['B']).abs().max()),
    A_relmax=float(((ref['A'] - mine['A']).abs().max() / ref['A'].abs().max())), B_relmax=float(((ref['B'] - mine['B']).abs().max() / ref['B'].abs().max())))
# the same check for money/unit (seed 47) against the reference Rank-1 files
for n in ('money', 'unit'):
    rf = load_file(HERE.parent / 'a65_68' / f'{n}.safetensors'); mn = load_file(HERE / f'{n}_s47.safetensors')
    report['seed47_vs_reference_r2'][f'{n}_47'] = dict(byte_identical=sha(HERE.parent / 'a65_68' / f'{n}.safetensors') == sha(HERE / f'{n}_s47.safetensors'),
        A_maxdiff=float((rf['A'] - mn['A']).abs().max()), B_maxdiff=float((rf['B'] - mn['B']).abs().max()))
log('seed47_vs_reference', json.dumps(report['seed47_vs_reference_r2']))
assert versions == [p._version for p in m.parameters()], 'base parameters modified'
report['seconds'] = round(time.time() - t0, 1); report['base_params_unchanged'] = True
(HERE / 'train_report.json').write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
log('DONE', report['seconds'])
