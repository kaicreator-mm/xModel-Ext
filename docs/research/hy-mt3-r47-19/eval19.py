"""A94 / A95 generation. Two phases (separate processes: the LoRA phase merges 64M parameters into the base weights).

  python eval19.py hooks <items.json> <out.jsonl> <cap|auto> <methods>     # base, retrieval, frozen candidate (hooks; one model load)
  python eval19.py lora  <adapter_dir> <items.json> <out.jsonl> <cap|auto>  # conventional LoRA merged (PEFT merge_and_unload), plain and retrieval prompts
  python eval19.py cost  <items.json> <cost.json>                           # A95: load, first token, throughput, RSS, disk, prompt overhead
Items: D19 (80 real sentences) from dev_lock.json; the 32 cost sentences from cost32.json.
"""
import sys, json, hashlib, time, re, os, resource
from pathlib import Path
from common import *
HERE = Path(__file__).resolve().parent; A77 = HERE.parent / 'a77_80'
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
def enc_prompt(prompt): return t.encode(t.apply_chat_template([dict(role='user', content=prompt)], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
def ids_r(src): r = retrieval(src); return enc_prompt(r['prompt']), r
def auto_cap(items): return int(((max(len(enc(it['reference'])) for it in items) + 8 + 3) // 4) * 4)

def gen_batch(model, seqs, cap):
    x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    o = model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1)
    cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True); done = set(); res = [[] for _ in seqs]
    for step in range(cap):
        for j, v in enumerate(cur.flatten().tolist()):
            if v == m.generation_config.eos_token_id: done.add(j)
            if j not in done: res[j].append(v)
        if len(done) == len(res): break
        mask = torch.cat([mask, torch.ones_like(cur)], 1)
        o = model(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
    return t.batch_decode(res, skip_special_tokens=True), [[q for q in range(len(res)) if False] for _ in [0]], [j in done for j in range(len(seqs))]

def attach(modes, DATA):
    n = len(modes); hs = []
    def down(idx):
        def hook(mod, args, out):
            z = out.clone()
            for i in idx: z[i::n] += (args[0][i::n] @ DATA[modes[i]]['A']) @ DATA[modes[i]]['B']
            return z
        return hook
    i31 = [i for i, mo in enumerate(modes) if mo.startswith('L31')]; i16 = [i for i, mo in enumerate(modes) if mo.startswith('L16')]; iro = [i for i, mo in enumerate(modes) if mo.startswith('readout')]
    icomp = [i for i, mo in enumerate(modes) if mo.startswith('comp')]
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

def _adapter_path(mo):
    for d in (HERE, A77, HERE.parent / 'a85_88'):
        p = d / f'{mo}.safetensors'
        if p.exists(): return p
    raise SystemExit(f'adapter {mo} not found')
def run_hooks(items, modes, cap, out):
    DATA = {mo: load_file(_adapter_path(mo)) for mo in modes if mo not in ('base', 'retrieval')}
    n = len(modes)
    with open(out.with_suffix('.partial'), 'a', encoding='utf-8') as f:
        for k in range(0, len(items), 8):
            rows = items[k:k + 8]
            seqs = [ids_r(r['src'])[0] if mo == 'retrieval' else ids(r['src']) for r in rows for mo in modes]
            x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
            o = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True); cache = o.past_key_values
            inp = x[:, -1:]; done = set(); res = [[] for _ in seqs]
            for step in range(cap):
                hs = attach(modes, DATA)       # hook on the current token (first step = last prompt token, position P-1, as in eval15/eval18)
                try: o = m(inp, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
                finally:
                    for h in hs: h.remove()
                cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
                for j, v in enumerate(cur.flatten().tolist()):
                    if v == m.generation_config.eos_token_id: done.add(j)
                    if j not in done: res[j].append(v)
                if len(done) == len(res): break
                mask = torch.cat([mask, torch.ones_like(cur)], 1); inp = cur
            ys = t.batch_decode(res, skip_special_tokens=True)
            for q, r in enumerate(rows):
                outs = ys[q * n:(q + 1) * n]; tr = [modes[i] for i in range(n) if q * n + i not in done]   # truncated = hit the cap without EOS
                f.write(json.dumps(dict(id=r['id'], outputs=dict(zip(modes, outs)), truncated=tr, hits=[h['zh'] for h in retrieval(r['src'])['hits']], cap=cap), ensure_ascii=False) + '\n')
            f.flush()
    out.with_suffix('.partial').rename(out)

def run_lora(adapter_dir, items, cap, out):
    from peft import PeftModel
    t0 = time.time(); pm = PeftModel.from_pretrained(m, str(adapter_dir)); merged = pm.merge_and_unload(); t_merge = time.time() - t0
    modes = ['lora', 'lora_retrieval']; n = 2
    with open(out.with_suffix('.partial'), 'a', encoding='utf-8') as f:
        for k in range(0, len(items), 8):
            rows = items[k:k + 8]
            seqs = [ids_r(r['src'])[0] if mo == 'lora_retrieval' else ids(r['src']) for r in rows for mo in modes]
            x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
            o = merged(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1); cache = o.past_key_values
            cur = o.logits[:, -1].argmax(-1, keepdim=True); done = set(); res = [[] for _ in seqs]
            for step in range(cap):
                for j, v in enumerate(cur.flatten().tolist()):
                    if v == m.generation_config.eos_token_id: done.add(j)
                    if j not in done: res[j].append(v)
                if len(done) == len(res): break
                mask = torch.cat([mask, torch.ones_like(cur)], 1)
                o = merged(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
            ys = t.batch_decode(res, skip_special_tokens=True)
            for q, r in enumerate(rows):
                outs = ys[q * n:(q + 1) * n]; tr = [modes[i] for i in range(n) if q * n + i not in done]   # truncated = hit the cap without EOS
                f.write(json.dumps(dict(id=r['id'], outputs=dict(zip(modes, outs)), truncated=tr, hits=[h['zh'] for h in retrieval(r['src'])['hits']], cap=cap, adapter=str(adapter_dir).split('/')[-3:] and '/'.join(str(adapter_dir).split('/')[-3:]),
                                        adapter_sha256=hashlib.sha256((Path(adapter_dir) / 'adapter_model.safetensors').read_bytes()).hexdigest(), merge_seconds=round(t_merge, 1)), ensure_ascii=False) + '\n')
            f.flush()
    out.with_suffix('.partial').rename(out)

def cost(items, out):
    """A95: single process, same threads, warm-up then three alternating rounds per system. Load / first token / throughput / RSS / disk / prompt overhead."""
    res = dict(threads=torch.get_num_threads(), n_items=len(items), systems={})
    def measure(name, model, make_seq, disk_bytes, extra=None):
        seqs = [make_seq(it['src']) for it in items]
        for _ in range(2): model(torch.tensor([seqs[0]])[:, :-1], attention_mask=torch.ones(1, len(seqs[0]) - 1, dtype=torch.long), position_ids=torch.zeros(1, len(seqs[0]) - 1, dtype=torch.long), use_cache=False, logits_to_keep=1)
        rounds = []; firsts = []; ttfts = []; toks = []; prompt_lens = []
        for rnd in range(3):
            for s in seqs:
                x = torch.tensor([s]); mask = torch.ones_like(x); pos = torch.zeros_like(x); t0 = time.time()
                o = model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1); cache = o.past_key_values
                cur = o.logits[:, -1].argmax(-1, keepdim=True); t1 = time.time(); n = 0
                for step in range(32):
                    if cur.item() == m.generation_config.eos_token_id: break
                    n += 1; mask = torch.cat([mask, torch.ones_like(cur)], 1)
                    o = model(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1); cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
                t2 = time.time(); ttfts.append(t1 - t0); rounds.append(t2 - t0); toks.append(n); prompt_lens.append(len(s))
            firsts.append(sum(ttfts[-len(seqs):]) / len(seqs))
        import statistics as st
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        res['systems'][name] = dict(prompt_tokens_mean=round(sum(prompt_lens) / len(prompt_lens), 1), prompt_tokens_max=max(prompt_lens), ttft_s_mean=round(st.mean(ttfts), 3), ttft_s_p50=round(st.median(ttfts), 3), ttft_s_p95=round(sorted(ttfts)[int(0.95 * len(ttfts)) - 1], 3),
                                     tokens_per_s_mean=round(sum(toks) / sum(rounds), 3), tokens_per_s_p50=round(st.median([b / a for a, b in zip(rounds, toks) if a > 0]), 3),
                                     e2e_s_p50=round(st.median(rounds), 3), e2e_s_p95=round(sorted(rounds)[int(0.95 * len(rounds)) - 1], 3), rounds_seconds=[round(sum(rounds[i * len(seqs):(i + 1) * len(seqs)]), 1) for i in range(3)],
                                     peak_rss_mib=round(rss, 0), disk_bytes=disk_bytes, extra=extra)
    t_load = time.time()
    res['model_load_seconds_this_process'] = 'recorded by the caller (import time)'
    measure('base', m, lambda s: ids(s), 0)
    measure('retrieval', m, lambda s: ids_r(s)[0], 0, dict(index_bytes=len(json.dumps(terms, ensure_ascii=False).encode()), extra_prompt_tokens_mean=round(sum(len(ids_r(it['src'])[0]) - len(ids(it['src'])) for it in items) / len(items), 2)))
    cand = [p.stem for p in A77.glob('*_s47.safetensors')]
    for c in cand:
        d = load_file(A77 / f'{c}.safetensors'); hs = attach([c], {c: d})
        measure(f'hook:{c}', m, lambda s: ids(s), (A77 / f'{c}.safetensors').stat().st_size)
        for h in hs: h.remove()
    res['disk'] = dict(adapter_files_bytes={c: (A77 / f'{c}.safetensors').stat().st_size for c in cand}, base_model_bytes=(Path(os.path.expanduser('~/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b/model.safetensors')).stat().st_size),
                       lora_adapter_bytes=(Path.home() / '.cache/mt-pruning/r45-data-v1/jobs/D00/output/adapter/adapter_model.safetensors').stat().st_size)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8'); print(json.dumps(res, ensure_ascii=False, indent=1))

mode = sys.argv[1]
if mode == 'hooks':
    items = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')); items = items['items'] if isinstance(items, dict) else items
    cap = auto_cap(items) if sys.argv[4] == 'auto' else int(sys.argv[4]); run_hooks(items, sys.argv[5].split(','), cap, Path(sys.argv[3])); print('DONE', sys.argv[3], 'cap', cap)
elif mode == 'lora':
    items = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8')); items = items['items'] if isinstance(items, dict) else items
    cap = auto_cap(items) if sys.argv[5] == 'auto' else int(sys.argv[5]); run_lora(Path(sys.argv[2]), items, cap, Path(sys.argv[4])); print('DONE', sys.argv[4], 'cap', cap)
elif mode == 'cost':
    items = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')); items = items['items'] if isinstance(items, dict) else items; cost(items, Path(sys.argv[3]))
