"""A70/A71 eval for R47.13: six methods on L31 MLP down_proj, greedy, 22-token cap.

usage (cwd decides where outputs go):
  python eval.py smoke            # isolated smoke: hook removal + base invariance
  python eval.py <batch>          # formal batch from inputs.json -> <batch>.jsonl (+ .time.json)
"""
import sys, json, hashlib, time, os
from pathlib import Path
from common import *

HERE = Path(__file__).resolve().parent
OUT = Path.cwd()


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


inputs = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
assert sha(HERE / 'inputs.json') == (HERE / 'input_sha256.txt').read_text().strip(), 'inputs.json drifted from lock'
MODES = cfg['methods']
MAX_NEW = inputs['max_new_tokens']

# Resume key: input + code + model + adapters + config (manifest.json is written by agent.py).
man = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
MANIFEST = hashlib.sha256(json.dumps(man['parts'], sort_keys=True).encode()).hexdigest()
assert MANIFEST == man['manifest_sha256'], 'manifest.json corrupted'
for n, h in man['parts']['code'].items(): assert sha(HERE / n) == h, f'code drift: {n}'
for n, h in man['parts']['adapters'].items(): assert sha(HERE / f'{n}.safetensors') == h, f'adapter drift: {n}'
assert sha(HERE / 'inputs.json') == man['parts']['input'] and sha(HERE / 'config.json') == man['parts']['config']


def build_methods():
    """base / sum / orth_unit_input / orth_money_input / orth_unit_output / r2.

    Adapter adds x@A@B to down_proj output. Input orthogonalisation acts on columns of A,
    output orthogonalisation on rows of B: u <- u - v(u.v)/(v.v), v unchanged.
    """
    S, M, U, R = (load_file(HERE / f'{n}.safetensors') for n in ['sum', 'money', 'unit', 'r2'])
    A, B = S['A'].clone(), S['B'].clone()
    # concatenation order check (column 0 = money, column 1 = unit)
    assert torch.equal(A[:, 0], M['A'][:, 0]) and torch.equal(A[:, 1], U['A'][:, 0])
    assert torch.equal(B[0], M['B'][0]) and torch.equal(B[1], U['B'][0])
    assert torch.allclose(A @ B, M['A'] @ M['B'] + U['A'] @ U['B'], atol=1e-5)

    def orth(u, v):
        vv = (v @ v).item()
        if vv == 0: raise SystemExit('zero denominator in projection; branch stopped')
        before = ((u @ v).item() / (u.norm().item() * v.norm().item()))
        u = u - v * ((u @ v).item() / vv)
        after = ((u @ v).item() / (u.norm().item() * v.norm().item()))
        return u, dict(cos_before=before, cos_after=after, norm_before=float(v.norm()), norm_after=float(u.norm()))

    a_ui, r_ui = orth(A[:, 1].clone(), A[:, 0])   # unit input  vs money input
    a_mi, r_mi = orth(A[:, 0].clone(), A[:, 1])   # money input vs unit input
    b_uo, r_uo = orth(B[1].clone(), B[0])         # unit output vs money output
    data = dict(base=None, sum=dict(A=A, B=B),
                orth_unit_input=dict(A=torch.stack([A[:, 0], a_ui], 1), B=B),
                orth_money_input=dict(A=torch.stack([a_mi, A[:, 1]], 1), B=B),
                orth_unit_output=dict(A=A, B=torch.stack([B[0], b_uo], 0)),
                r2=dict(A=R['A'], B=R['B']))
    assert list(data) == MODES
    checks = dict(concat_order='A[:,0]=money A[:,1]=unit; B[0]=money B[1]=unit (verified)',
                  finite=all(bool(torch.isfinite(x).all()) for d in data.values() if d for x in d.values()),
                  residual=dict(orth_unit_input=r_ui, orth_money_input=r_mi, orth_unit_output=r_uo),
                  param_count={k: (0 if d is None else sum(x.numel() for x in d.values())) for k, d in data.items()})
    assert checks['finite'], 'non-finite adapter tensor'
    return data, checks


data, method_checks = build_methods()
(OUT / 'methods_check.json').write_text(json.dumps(method_checks, indent=1))


def generate(rows, modes):
    n = len(modes)
    x, mask = batch([ids(r['src']) for r in rows])
    pos = mask.cumsum(-1).sub(1).clamp(min=0)
    cache = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    cache.batch_repeat_interleave(n)
    mask = mask.repeat_interleave(n, dim=0)
    current = x[:, -1:].repeat_interleave(n, dim=0)

    def hook(mod, args, out):
        z = out.clone()
        for i, mode in enumerate(modes):
            d = data[mode]
            if d is None: continue
            z[i::n] += (args[0][i::n] @ d['A']) @ d['B']
        return z

    handle = layers[31].mlp.down_proj.register_forward_hook(hook)
    done = set(); results = [[] for _ in range(len(current))]
    try:
        for step in range(MAX_NEW):
            o = m(current, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values
            current = o.logits[:, -1].argmax(-1, keepdim=True)
            for j, v in enumerate(current.flatten().tolist()):
                if v == m.generation_config.eos_token_id: done.add(j)
                if j not in done: results[j].append(v)
            if len(done) == len(results): break
            mask = torch.cat([mask, torch.ones_like(current)], 1)
    finally:
        handle.remove()
    assert not layers[31].mlp.down_proj._forward_hooks, 'hook not removed'
    out = t.batch_decode(results, skip_special_tokens=True)
    ys = [out[j * n:(j + 1) * n] for j in range(len(rows))]
    trunc = [[mode for k, mode in enumerate(modes) if j * n + k not in done] for j in range(len(rows))]
    return ys, trunc


mode = sys.argv[1]
t0 = time.time()
if mode == 'smoke':
    rows = [inputs['items'][i] for i in (0, 63, 128, 140)]   # 2 cross + 1 conflict + 1 retain
    a1, _ = generate(rows, ['base']); a1 = [y[0] for y in a1]
    b, tr = generate(rows, MODES)
    a2, _ = generate(rows, ['base']); a2 = [y[0] for y in a2]
    # control: same 24-sequence batch shape, NO hook at all (rows repeated 6x)
    rows6 = [r for r in rows for _ in MODES]
    a24, _ = generate(rows6, ['base']); a24 = [y[0] for y in a24]
    copies_agree = all(len(set(a24[i * len(MODES):(i + 1) * len(MODES)])) == 1 for i in range(len(rows)))
    a24 = a24[::len(MODES)]
    assert a1 == a2, 'base output changed after hook removal'
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
    # base inside the 6-method batch (24 seqs) can differ from isolated base (4 seqs) at fp32 near-ties:
    # measured and recorded, not asserted. All six methods always share one batch, so comparisons stay fair.
    in_batch = [y[MODES.index('base')] for y in b]
    shape_diff = [dict(id=r['id'], isolated=a, in_batch=c) for r, a, c in zip(rows, a1, in_batch) if a != c]
    res = dict(manifest=MANIFEST, rows=[dict(id=r['id'], src=r['src']) for r in rows], base_pass1=a1, base_pass2=a2,
               base_no_hook_batch24=a24, all_modes=[dict(zip(MODES, y)) for y in b], truncated=tr, base_invariant=True, hooks_removed=True,
               params_unchanged=True, in_batch_base_equals_no_hook_batch24=(in_batch == a24), batch24_copies_agree=copies_agree,
               base_in_batch_equals_isolated=not shape_diff, batch_shape_differences=shape_diff,
               method_checks=method_checks, seconds=round(time.time() - t0, 1))
    (OUT / 'smoke.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(smoke='PASS', base_invariant=True, hooks_removed=True, params_unchanged=True,
                          in_batch_base_equals_no_hook_batch24=(in_batch == a24), batch24_copies_agree=copies_agree,
                          base_in_batch_equals_isolated=not shape_diff, batch_shape_diff_rows=len(shape_diff), seconds=res['seconds']), ensure_ascii=False))
    for d in shape_diff: print('BATCH_SHAPE_DIFF', d['id'], repr(d['isolated']), '->', repr(d['in_batch']))
    for r, y in zip(rows, b): print(r['id'], dict(zip(MODES, y)))
else:
    rows = [it for it in inputs['items'] if it['batch'] == mode]
    assert len(rows) == inputs['batches'][mode], f'unknown batch {mode}'
    assert not (OUT / f'{mode}.jsonl').exists(), 'refusing to append to an existing batch file'
    ys, tr = generate(rows, MODES)
    with open(OUT / f'{mode}.jsonl', 'a', encoding='utf-8') as f:
        for r, y, t_ in zip(rows, ys, tr):
            rec = dict(id=r['id'], manifest=MANIFEST, case=r['src'], outputs=dict(zip(MODES, y)), truncated=t_)
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(r['id'], y, 'TRUNC' if t_ else '')
    (OUT / f'{mode}.time.json').write_text(json.dumps(dict(batch=mode, n=len(rows), modes=len(MODES), seconds=round(time.time() - t0, 1))))
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
print('DONE')
