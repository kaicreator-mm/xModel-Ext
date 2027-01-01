"""A94 addendum: conventional LoRA under its NATIVE prompt protocol (R46.8 / mtpruning.corpus.build_prompt), for a fair system
comparison. The R47 research prompt (Chinese '将以下文本翻译为中文...') is out-of-distribution for the R39-R46 adapters: under it the
adapter loops and hits the token cap. Here base and the merged LoRA are decoded with the English default-translation prompt from
the model card used by R46.8:
  'Translate the following text into `中文`. Note that you should **only output the translated result without any additional explanation**:\n\n`{source}`'
(raw text wrapped in the chat template), greedy, cap 48 (historical D00 outputs on D19 were 5-35 tokens, none capped).
Modes: base_native, lora_native, lora_retrieval_native (hint lines prepended). Writes d19_native.jsonl.
usage: python native19.py <adapter_dir> <items.json> <out.jsonl>
"""
import sys, json, hashlib, time
from pathlib import Path
from common import *
HERE = Path(__file__).resolve().parent
ADP = Path(sys.argv[1]); ITEMS = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')); OUT = Path(sys.argv[3])
MODES = ['base_native', 'lora_native', 'lora_retrieval_native']; CAP = 48   # NOTE: merge_and_unload modifies the model in place, so this script's base_native == lora_native; the TRUE base comes from native_base19.py and assemble_native.py replaces the column
termlist = sorted(terms, key=lambda t: -len(t[0]))
import re
def hint_of(src):
    spans = []; hits = []
    for u, v in termlist:
        for mo in re.finditer(re.escape(u), src):
            a, b = mo.span()
            if any(a < y and x < b for x, y in spans): continue
            spans.append((a, b)); hits.append((a, u, v))
    hits.sort()
    return ''.join(f'{u} 翻译成 {v}\n' for _, u, v in hits), [h[2] for h in hits]
NATIVE_EN = "Translate the following text into `Chinese`. Note that you should **only output the translated result without any additional explanation**:\n\n`{source}`"
def ids_native(src, with_hint=False):
    hint, hits = hint_of(src)
    prompt = (('参考下面的翻译：\n' + hint) if with_hint and hint else '') + NATIVE_EN.format(source=src)
    objs = [dict(role='user', content=prompt)]
    return t.encode(t.apply_chat_template(objs, tokenize=False, add_generation_prompt=True), add_special_tokens=False), hits
from peft import PeftModel
t0 = time.time()
pm = PeftModel.from_pretrained(m, str(ADP)); merged = pm.merge_and_unload(); t_merge = time.time() - t0
def gen(model, seqs, cap):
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
    return t.batch_decode(res, skip_special_tokens=True), [j not in done for j in range(len(seqs))]
with open(OUT.with_suffix('.partial'), 'a', encoding='utf-8') as f:
    for k in range(0, len(ITEMS), 8):
        rows = ITEMS[k:k + 8]
        seqs_base = [ids_native(r['src'])[0] for r in rows]
        seqs_hint = [ids_native(r['src'], True)[0] for r in rows]
        ob, tb = gen(m, seqs_base, CAP)
        ol, tl = gen(merged, seqs_base, CAP)
        orr, trr = gen(merged, seqs_hint, CAP)
        for q, r in enumerate(rows):
            f.write(json.dumps(dict(id=r['id'], outputs=dict(base_native=ob[q], lora_native=ol[q], lora_retrieval_native=orr[q]),
                                    truncated=[nm for nm, is_trunc in (('base_native', tb[q]), ('lora_native', tl[q]), ('lora_retrieval_native', trr[q])) if is_trunc],
                                    hits=hint_of(r['src'])[1], cap=CAP, adapter_sha256=hashlib.sha256((ADP / 'adapter_model.safetensors').read_bytes()).hexdigest(),
                                    merge_seconds=round(t_merge, 1)), ensure_ascii=False) + '\n')
        f.flush(); print(k + len(rows), '/', len(ITEMS), f'{time.time() - t0:.0f}s', flush=True)
OUT.with_suffix('.partial').rename(OUT)
print('DONE', OUT, f'{time.time() - t0:.0f}s')
