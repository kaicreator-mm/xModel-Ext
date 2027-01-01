"""A79 / A80 generation: D15 (144 items) x {base, retrieval} (A79, 288) + nine trained arms (A80, 1296) = 1584.

Hooks (all forward hooks, removed after every batch; base parameters never touched):
  L31 / L16  layers[k].mlp.down_proj output + x@A@B at the generated positions (prefill runs before the hook attaches)
  readout    m.model.norm output h_norm -> h_norm + (h_n @ A^T) @ B^T  (lm_head input; W_out frozen and shared)
  retrieval  no hook: the prompt carries '参考下面的翻译：\\n{my} 翻译成 {zh}\\n' for every indexed term found in the source
             (longest-first span match over the 16 training-side terms; overlapping shorter terms masked)
Rows are generated in chunks of 8 with the methods interleaved per row so every method of a row shares one forward.
Resume key: <batch>.jsonl (+ .time.json). Resume never appends to an existing batch file.

  python eval15.py smoke                 # isolated: hook removal, base invariance, in-batch base == no-hook batch-N
  python eval15.py controls [batch|all]  # A79: ['base','retrieval'] -> <batch>.ctrl.jsonl (existing batches skipped)
  python eval15.py arms [batch|all]      # A80: nine trained arms -> <batch>.arms.jsonl (existing batches skipped)
  python eval15.py retrieval_index       # A79 index: hits / prompt lengths for all 144 -> retrieval_index.json
"""
import sys, json, hashlib, time, re
from pathlib import Path
from common import *

HERE = Path(__file__).resolve().parent
OUT = Path.cwd()
CHUNK = 8
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

inputs = json.loads((HERE / 'inputs15.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert lock['status'] == 'LOCKED' and sha(HERE / 'inputs15.json') == lock['inputs15_sha256'], 'inputs15 drifted from lock'
man = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
MANIFEST = hashlib.sha256(json.dumps(man['parts'], sort_keys=True).encode()).hexdigest()
assert MANIFEST == man['manifest_sha256']
for n, h in man['parts']['code'].items(): assert sha(HERE / n) == h, f'code drift: {n}'
for n, h in man['parts']['adapters'].items(): assert sha(HERE / f'{n}.safetensors') == h, f'adapter drift: {n}'
SEEDS = lock['seeds']; ARMS = [f'{a}_s{s}' for s in SEEDS for a in ('L31', 'L16', 'readout')]
CAP = dict(short=lock['decoding']['max_new_tokens_short'], dev=lock['decoding']['max_new_tokens_dev'])
MAXC = {it['id']: (CAP['dev'] if it['set'] == 'dev' else CAP['short']) for it in inputs['items']}

# ---------------- retrieval index (training-side terms only)
TERMS = sorted(terms, key=lambda t: -len(t[0]))   # longest first
def retrieval(src):
    spans = []; hits = []
    for u, v in TERMS:
        for mo in re.finditer(re.escape(u), src):
            a, b = mo.span()
            if any(a < y and x < b for x, y in spans): continue
            spans.append((a, b)); hits.append((a, u, v))
    hits.sort()
    hint = ''.join(f'{u} 翻译成 {v}\n' for _, u, v in hits)
    prompt = ('参考下面的翻译：\n' + hint if hint else '') + '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n' + src
    return dict(hits=[dict(start=a, my=u, zh=v) for a, u, v in hits], n_hits=len(hits), prompt=prompt)

def ids_r(src):
    r = retrieval(src)
    return t.encode(t.apply_chat_template([dict(role='user', content=r['prompt'])], tokenize=False, add_generation_prompt=True), add_special_tokens=False), r

def max_new(rows): return max(MAXC[r['id']] for r in rows)

# ---------------- methods
DATA = {}
def load_arms():
    for a in ARMS: DATA[a] = load_file(HERE / f'{a}.safetensors')
load_arms()
assert all(torch.isfinite(x).all() for d in DATA.values() for x in d.values())

def attach(modes):
    n = len(modes); hs = []
    idx31 = [i for i, mo in enumerate(modes) if mo.startswith('L31')]
    idx16 = [i for i, mo in enumerate(modes) if mo.startswith('L16')]
    idxro = [i for i, mo in enumerate(modes) if mo.startswith('readout')]
    def down(idx):
        def hook(mod, args, out):
            z = out.clone()
            for i in idx: z[i::n] += (args[0][i::n] @ DATA[modes[i]]['A']) @ DATA[modes[i]]['B']
            return z
        return hook
    if idx31: hs.append(layers[31].mlp.down_proj.register_forward_hook(down(idx31)))
    if idx16: hs.append(layers[16].mlp.down_proj.register_forward_hook(down(idx16)))
    if idxro:
        def ro(mod, args, out):
            z = out.clone()
            for i in idxro:
                d = DATA[modes[i]]; z[i::n] += (out[i::n] @ d['A'].T) @ d['B'].T
            return z
        hs.append(m.model.norm.register_forward_hook(ro))
    return hs

def generate(rows, modes, hinted):
    """rows: items; modes: method names; hinted: set of method names that use the retrieval prompt."""
    n = len(modes); rws = [r for r in rows for _ in range(n)]
    seqs = [ids_r(r['src'])[0] if mo in hinted else ids(r['src']) for r in rows for mo in modes]
    x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    cache = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    cap = max_new(rows); done = set(); results = [[] for _ in range(len(seqs))]
    hs = attach(modes)
    try:
        for step in range(cap):
            o = m(x[:, -1:] if step == 0 else current, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values; current = o.logits[:, -1].argmax(-1, keepdim=True)
            for j, v in enumerate(current.flatten().tolist()):
                if v == m.generation_config.eos_token_id: done.add(j)
                if j not in done: results[j].append(v)
            if len(done) == len(results): break
            mask = torch.cat([mask, torch.ones_like(current)], 1)
    finally:
        for h in hs: h.remove()
    assert not layers[31].mlp.down_proj._forward_hooks and not layers[16].mlp.down_proj._forward_hooks and not m.model.norm._forward_hooks, 'hook not removed'
    out = t.batch_decode(results, skip_special_tokens=True)
    return [out[k * n:(k + 1) * n] for k in range(len(rows))], [[mo for q, mo in enumerate(modes) if k * n + q not in done] for k in range(len(rows))]

def run_all(rows, modes, hinted):
    ys, tr = [], []
    for k in range(0, len(rows), CHUNK):
        a, b = generate(rows[k:k + CHUNK], modes, hinted); ys += a; tr += b
    return ys, tr

mode = sys.argv[1]; t0 = time.time()
if mode == 'smoke':
    rows = [it for it in inputs['items'] if it['id'] in ('m000', 'm031', 'd03', 'f00', 'r12', 'a10', 'v00')]
    ALL = ['base', 'retrieval'] + ARMS
    a1, _ = generate(rows, ['base'], set()); a1 = [y[0] for y in a1]
    b, tr = run_all(rows, ALL, {'retrieval'})
    a2, _ = generate(rows, ['base'], set()); a2 = [y[0] for y in a2]
    aN, _ = generate([r for r in rows for _ in ALL], ['base'], set()); aN = [y[0] for y in aN]; copies_agree = all(len(set(aN[i * len(ALL):(i + 1) * len(ALL)])) == 1 for i in range(len(rows))); aN = aN[::len(ALL)]
    in_batch = [y[ALL.index('base')] for y in b]
    assert a1 == a2, 'base changed after hook removal'
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
    res = dict(manifest=MANIFEST, rows=[dict(id=r['id'], src=r['src']) for r in rows], base_pass1=a1, base_pass2=a2, base_no_hook_batchN=aN, all_modes=[dict(zip(ALL, y)) for y in b], truncated=tr,
               base_invariant=True, hooks_removed=True, params_unchanged=True, in_batch_base_equals_no_hook_batchN=(in_batch == aN), base_in_batch_equals_isolated=(in_batch == a1), copies_agree=copies_agree,
               retrieval={r['id']: retrieval(r['src']) for r in rows}, cap={r['id']: MAXC[r['id']] for r in rows}, seconds=round(time.time() - t0, 1))
    (OUT / 'smoke.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(smoke='PASS', base_invariant=True, hooks_removed=True, params_unchanged=True, in_batch_base_equals_no_hook_batchN=(in_batch == aN), base_in_batch_equals_isolated=(in_batch == a1), copies_agree=copies_agree, seconds=res['seconds']), ensure_ascii=False))
    for r, y in zip(rows, b): print(r['id'], dict(zip(ALL, y)))
elif mode == 'retrieval_index':
    idx = {it['id']: retrieval(it['src']) for it in inputs['items']}
    for it in inputs['items']: idx[it['id']]['prompt_tokens'] = len(ids_r(it['src'])[0]); idx[it['id']]['base_prompt_tokens'] = len(ids(it['src']))
    (OUT / 'retrieval_index.json').write_text(json.dumps(dict(index=[dict(my=u, zh=v) for u, v in terms], items=idx, hint_format='参考下面的翻译：\\n{my} 翻译成 {zh}\\n'), ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(items=len(idx), with_hits=sum(v['n_hits'] > 0 for v in idx.values()), total_hits=sum(v['n_hits'] for v in idx.values()),
                          extra_tokens_mean=round(sum(v['prompt_tokens'] - v['base_prompt_tokens'] for v in idx.values()) / len(idx), 1)), ensure_ascii=False))
else:
    group, bts = (mode.split() + ['all'])[:2]
    todo = [bt for bt in (list(inputs['batches']) if bts == 'all' else [bts]) if not (OUT / f'{bt}.{group}.jsonl').exists()]
    for bt in todo:
        tb = time.time(); rows = [it for it in inputs['items'] if it['batch'] == bt]
        assert len(rows) == inputs['batches'][bt], f'unknown batch {bt}'
        if group == 'controls': MODES = ['base', 'retrieval']; hinted = {'retrieval'}
        elif group == 'arms': MODES = ARMS; hinted = set()
        else: raise SystemExit(f'unknown group {group}')
        fn = f'{bt}.{group}.jsonl'
        assert not (OUT / fn).exists(), f'refusing to append to an existing batch file {fn}'
        ys, tr = run_all(rows, MODES, hinted)
        with open(OUT / (fn + '.partial'), 'a', encoding='utf-8') as f:
            for r, y, t_ in zip(rows, ys, tr):
                f.write(json.dumps(dict(id=r['id'], manifest=MANIFEST, case=r['src'], outputs=dict(zip(MODES, y)), truncated=t_, cap=MAXC[r['id']]), ensure_ascii=False) + '\n')
        (OUT / (fn + '.partial')).rename(OUT / fn)
        (OUT / f'{fn}.time.json').write_text(json.dumps(dict(batch=bt, group=group, n=len(rows), modes=len(MODES), seconds=round(time.time() - tb, 1))))
        print(bt, 'rows', len(rows), 'modes', len(MODES), 'truncated', sum(bool(x) for x in tr), 'seconds', round(time.time() - tb, 1), flush=True)
    assert versions == [p._version for p in m.parameters()], 'base parameters modified'
print('DONE')
