"""Phase A of the native-protocol D19 evaluation: TRUE base model (no adapter merged) on the R46.8 default-translation prompt.
Writes d19_native_base.jsonl (id, outputs.base_native, truncated). Kept separate because PeftModel.merge_and_unload() modifies the
model in place. usage: python native_base19.py <items.json> <out.jsonl>"""
import sys, json, time
from pathlib import Path
from common import *
ITEMS = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')); OUT = Path(sys.argv[2]); CAP = 48
NATIVE_EN = "Translate the following text into `Chinese`. Note that you should **only output the translated result without any additional explanation**:\n\n`{source}`"
def ids_native(src):
    p = NATIVE_EN.format(source=src)
    return t.encode(t.apply_chat_template([dict(role='user', content=p)], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
def gen(seqs, cap):
    x, mask = batch(seqs); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    o = m(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1)
    cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True); done = set(); res = [[] for _ in seqs]
    for step in range(cap):
        for j, v in enumerate(cur.flatten().tolist()):
            if v == m.generation_config.eos_token_id: done.add(j)
            if j not in done: res[j].append(v)
        if len(done) == len(res): break
        mask = torch.cat([mask, torch.ones_like(cur)], 1)
        o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
    return t.batch_decode(res, skip_special_tokens=True), [j not in done for j in range(len(seqs))]
t0 = time.time()
with open(OUT.with_suffix('.partial'), 'a', encoding='utf-8') as f:
    for k in range(0, len(ITEMS), 8):
        rows = ITEMS[k:k + 8]; ys, tr = gen([ids_native(r['src']) for r in rows], CAP)
        for r, y, tr_ in zip(rows, ys, tr):
            f.write(json.dumps(dict(id=r['id'], base_native=y, truncated=tr_, cap=CAP), ensure_ascii=False) + '\n')
        f.flush(); print(k + len(rows), '/', len(ITEMS), f'{time.time() - t0:.0f}s', flush=True)
OUT.with_suffix('.partial').rename(OUT); print('DONE', OUT)
