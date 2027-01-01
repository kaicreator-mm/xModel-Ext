"""A90 / A92 generation on a locked item set: base, retrieval, and the frozen R47.15 single bodies (seed 47, never best-scored).
Same hooks as eval15.py; prefill before the hook; greedy; cap per item set. Idempotent (existing output file is never appended).

  python eval18.py <items.json> <out.jsonl> <cap|auto> <methods comma-separated>
methods: base, retrieval, L31_s47, L16_s47, readout_s47 (+ any composition adapter files present as <name>.safetensors)
"""
import sys, json, hashlib, time, re
from pathlib import Path
from common import *
HERE = Path(__file__).resolve().parent
A77 = HERE.parent / 'a77_80'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ITEMS = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')); OUT = Path(sys.argv[2]); MODES = sys.argv[4].split(',')
_ITEMS = ITEMS['items'] if isinstance(ITEMS, dict) else ITEMS
CAP = int(sys.argv[3]) if sys.argv[3] != 'auto' else int(((max(len(enc(it['reference'])) for it in _ITEMS) + 8 + 3) // 4) * 4)   # locked rule: max(reference tokens)+8
items = ITEMS['items'] if isinstance(ITEMS, dict) else ITEMS
assert not OUT.exists(), f'refusing to append to {OUT}'
terms_list = sorted(terms, key=lambda t: -len(t[0]))
def retrieval(src):
    spans = []; hits = []
    for u, v in terms_list:
        for mo in re.finditer(re.escape(u), src):
            a, b = mo.span()
            if any(a < y and x < b for x, y in spans): continue
            spans.append((a, b)); hits.append((a, u, v))
    hits.sort(); hint = ''.join(f'{u} 翻译成 {v}\n' for _, u, v in hits)
    return dict(hits=[dict(start=a, my=u, zh=v) for a, u, v in hits], prompt=('参考下面的翻译：\n' + hint if hint else '') + '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n' + src)
def ids_r(src): r = retrieval(src); return t.encode(t.apply_chat_template([dict(role='user', content=r['prompt'])], tokenize=False, add_generation_prompt=True), add_special_tokens=False), r
DATA = {mo: load_file(HERE / f'{mo}.safetensors' if not (A77 / f'{mo}.safetensors').exists() else A77 / f'{mo}.safetensors') for mo in MODES if mo not in ('base', 'retrieval')}
def attach(modes):
    n = len(modes); hs = []
    def down(idx):
        def hook(mod, args, out):
            z = out.clone()
            for i in idx: z[i::n] += (args[0][i::n] @ DATA[modes[i]]['A']) @ DATA[modes[i]]['B']
            return z
        return hook
    i31 = [i for i, mo in enumerate(modes) if mo.startswith('L31')]; i16 = [i for i, mo in enumerate(modes) if mo.startswith('L16')]; iro = [i for i, mo in enumerate(modes) if mo.startswith('readout')]
    icomp = [i for i, mo in enumerate(modes) if mo.startswith('comp')]   # G17 composition arm: sum of two R1 at L23 prediction (R47.17 site)
    if i31: hs.append(layers[31].mlp.down_proj.register_forward_hook(down(i31)))
    if i16: hs.append(layers[16].mlp.down_proj.register_forward_hook(down(i16)))
    if icomp: hs.append(layers[23].mlp.down_proj.register_forward_hook(down(icomp)))
    if iro:
        def ro(mod, args, out):
            z = out.clone()
            for i in iro: d = DATA[modes[i]]; z[i::n] += (out[i::n] @ d['A'].T) @ d['B'].T
            return z
        hs.append(m.model.norm.register_forward_hook(ro))
    return hs
def generate(rows):
    n = len(MODES); seqs = [ids_r(r['src'])[0] if mo == 'retrieval' else ids(r['src']) for r in rows for mo in MODES]
    x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    cache = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    done = set(); results = [[] for _ in seqs]; hs = attach(MODES)
    try:
        for step in range(CAP):
            o = m(x[:, -1:] if step == 0 else current, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values; current = o.logits[:, -1].argmax(-1, keepdim=True)
            for j, v in enumerate(current.flatten().tolist()):
                if v == m.generation_config.eos_token_id: done.add(j)
                if j not in done: results[j].append(v)
            if len(done) == len(results): break
            mask = torch.cat([mask, torch.ones_like(current)], 1)
    finally:
        for h in hs: h.remove()
    assert not any(mod._forward_hooks for mod in m.modules())
    out = t.batch_decode(results, skip_special_tokens=True)
    return [out[k * n:(k + 1) * n] for k in range(len(rows))], [[mo for q, mo in enumerate(MODES) if k * n + q not in done] for k in range(len(rows))]
t0 = time.time()
with open(OUT.with_suffix('.partial'), 'a', encoding='utf-8') as f:
    for k in range(0, len(items), 8):
        ys, tr = generate(items[k:k + 8])
        for r, y, t_ in zip(items[k:k + 8], ys, tr):
            f.write(json.dumps(dict(id=r['id'], src=r['src'], outputs=dict(zip(MODES, y)), truncated=t_, hits=[h['zh'] for h in retrieval(r['src'])['hits']], cap=CAP), ensure_ascii=False) + '\n')
        f.flush(); print(k + len(ys), '/', len(items), f'{time.time() - t0:.0f}s', flush=True)
OUT.with_suffix('.partial').rename(OUT)
assert versions == [p._version for p in m.parameters()]
(Path(str(OUT) + '.time.json')).write_text(json.dumps(dict(n=len(items), modes=MODES, cap=CAP, seconds=round(time.time() - t0, 1))))
print('DONE', OUT, len(items), 'x', len(MODES), f'{time.time() - t0:.0f}s')
