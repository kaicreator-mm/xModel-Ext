"""A75 inference: ten methods (base + per seed {joint Rank 2, direct sum, unit-input-orthogonal}) on the
168-item R47.14 set, L31 MLP down_proj, frozen base, greedy, 22-token cap. Rows are generated in chunks of 8
(80 sequences per forward) so every method of a row shares one batch. Resume key = manifest.json.

  python eval14.py smoke       # isolated: hook removal, base invariance, no-hook batch control
  python eval14.py <batch>     # formal batch -> <batch>.jsonl (+ .time.json)
"""
import sys, json, hashlib, time
from pathlib import Path
from common import *

HERE = Path(__file__).resolve().parent
OUT = Path.cwd()
CHUNK = 8


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


inputs = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert sha(HERE / 'inputs.json') == lock['inputs_sha256'] == (HERE / 'input_sha256.txt').read_text().strip(), 'inputs drifted from lock'
MODES = cfg['methods']; MAX_NEW = inputs['max_new_tokens']
man = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
MANIFEST = hashlib.sha256(json.dumps(man['parts'], sort_keys=True).encode()).hexdigest()
assert MANIFEST == man['manifest_sha256']
for n, h in man['parts']['code'].items(): assert sha(HERE / n) == h, f'code drift: {n}'
for n, h in man['parts']['adapters'].items(): assert sha(HERE / f'{n}.safetensors') == h, f'adapter drift: {n}'


def build_methods():
    data = {'base': None}; checks = {}
    for s in cfg['seeds']:
        M, U, R, S = (load_file(HERE / f'{n}_s{s}.safetensors') for n in ['money', 'unit', 'r2', 'sum'])
        A, B = S['A'].clone(), S['B'].clone()
        assert torch.equal(A[:, 0], M['A'][:, 0]) and torch.equal(A[:, 1], U['A'][:, 0]) and torch.equal(B[0], M['B'][0]) and torch.equal(B[1], U['B'][0])
        def orth(u, v):
            vv = (v @ v).item()
            if vv == 0: raise SystemExit('zero denominator; branch stopped')
            before = ((u @ v).item() / (u.norm().item() * v.norm().item())); u = u - v * ((u @ v).item() / vv)
            return u, dict(cos_before=before, cos_after=((u @ v).item() / (u.norm().item() * v.norm().item())))
        a_ui, r_ui = orth(A[:, 1].clone(), A[:, 0])
        data[f'r2_s{s}'] = dict(A=R['A'], B=R['B']); data[f'sum_s{s}'] = dict(A=A, B=B)
        data[f'orth_unit_input_s{s}'] = dict(A=torch.stack([A[:, 0], a_ui], 1), B=B)
        checks[f's{s}'] = dict(concat_order='A[:,0]=money A[:,1]=unit (verified)', orth_unit_input=r_ui,
                               cos_money_unit_input=((A[:, 0] @ A[:, 1]).item() / (A[:, 0].norm() * A[:, 1].norm()).item()),
                               params={k: (0 if d is None else sum(x.numel() for x in d.values())) for k, d in data.items() if k.endswith(f'_s{s}')})
    assert list(data) == MODES
    fin = all(bool(torch.isfinite(x).all()) for d in data.values() if d for x in d.values()); assert fin
    return data, dict(finite=fin, per_seed=checks)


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
    return [out[j * n:(j + 1) * n] for j in range(len(rows))], [[mode for k, mode in enumerate(modes) if j * n + k not in done] for j in range(len(rows))]


def run_all(rows):
    ys, tr = [], []
    for k in range(0, len(rows), CHUNK):
        a, b = generate(rows[k:k + CHUNK], MODES); ys += a; tr += b
    return ys, tr


mode = sys.argv[1]
t0 = time.time()
if mode == 'smoke':
    rows = [inputs['items'][i] for i in (0, 63, 128, 140, 152)]   # 2 cross (one year/amount_first) + conflict + retain + action
    a1, _ = generate(rows, ['base']); a1 = [y[0] for y in a1]
    b, tr = run_all(rows)
    a2, _ = generate(rows, ['base']); a2 = [y[0] for y in a2]
    rowsN = [r for r in rows for _ in MODES]
    aN, _ = generate(rowsN, ['base']); aN = [y[0] for y in aN]
    copies_agree = all(len(set(aN[i * len(MODES):(i + 1) * len(MODES)])) == 1 for i in range(len(rows))); aN = aN[::len(MODES)]
    in_batch = [y[MODES.index('base')] for y in b]
    assert a1 == a2, 'base changed after hook removal'
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
    res = dict(manifest=MANIFEST, rows=[dict(id=r['id'], src=r['src']) for r in rows], base_pass1=a1, base_pass2=a2, base_no_hook_batchN=aN,
               all_modes=[dict(zip(MODES, y)) for y in b], truncated=tr, base_invariant=True, hooks_removed=True, params_unchanged=True,
               in_batch_base_equals_no_hook_batchN=(in_batch == aN), base_in_batch_equals_isolated=(in_batch == a1), copies_agree=copies_agree,
               method_checks=method_checks, chunk=CHUNK, seconds=round(time.time() - t0, 1))
    (OUT / 'smoke.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(smoke='PASS', base_invariant=True, hooks_removed=True, params_unchanged=True, in_batch_base_equals_no_hook_batchN=(in_batch == aN),
                          base_in_batch_equals_isolated=(in_batch == a1), copies_agree=copies_agree, seconds=res['seconds']), ensure_ascii=False))
    for r, y in zip(rows, b): print(r['id'], dict(zip(MODES, y)))
else:
    rows = [it for it in inputs['items'] if it['batch'] == mode]
    assert len(rows) == inputs['batches'][mode], f'unknown batch {mode}'
    assert not (OUT / f'{mode}.jsonl').exists(), 'refusing to append to an existing batch file'
    ys, tr = run_all(rows)
    with open(OUT / f'{mode}.jsonl', 'a', encoding='utf-8') as f:
        for r, y, t_ in zip(rows, ys, tr):
            f.write(json.dumps(dict(id=r['id'], manifest=MANIFEST, case=r['src'], outputs=dict(zip(MODES, y)), truncated=t_), ensure_ascii=False) + '\n')
            print(r['id'], y, 'TRUNC' if t_ else '')
    (OUT / f'{mode}.time.json').write_text(json.dumps(dict(batch=mode, n=len(rows), modes=len(MODES), seconds=round(time.time() - t0, 1))))
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
print('DONE')
