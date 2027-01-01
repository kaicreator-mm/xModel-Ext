"""A74 pre-lock naturalness proxy (base model only, no adapter): translate two candidate scene nouns per
time unit in the duration_first template and record the base output. Non-expert check; the choice is
recorded in inputs14.py and this file is archived as evidence. Writes a74_scene_smoke.json.
"""
from common import *
import json, hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
CAND = {'年': ['စာချုပ်', 'စာချုပ်သက်တမ်း'], '天': ['စာရင်းသွင်းမှု', 'ဟိုတယ်'], '小时': ['ငှားရမ်းမှု', 'အလုပ်'], '分钟': ['ကားရပ်ခြင်း', 'ဖုန်းခေါ်ဆိုမှု']}
bur = {zh: my for my, zh in terms}
rows = []
for u, cands in CAND.items():
    for c in cands:
        rows.append(dict(unit=u, scene=c, src=f'၃ {bur[u]} {c}အတွက် ၇၉ ကျပ် ပေးရမယ်။'))
x, mask = batch([ids(r['src']) for r in rows])
pos = mask.cumsum(-1).sub(1).clamp(min=0)
cache = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
cur = x[:, -1:]; done = set(); res = [[] for _ in rows]
for step in range(22):
    o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
    for j, v in enumerate(cur.flatten().tolist()):
        if v == m.generation_config.eos_token_id: done.add(j)
        if j not in done: res[j].append(v)
    if len(done) == len(res): break
    mask = torch.cat([mask, torch.ones_like(cur)], 1)
for r, toks in zip(rows, res): r['base'] = t.decode(toks, skip_special_tokens=True); print(r['unit'], r['scene'], r['src'], '->', r['base'])
assert versions == [p._version for p in m.parameters()]
(HERE / 'a74_scene_smoke.json').write_text(json.dumps(dict(model_sha256=sha(Path(os.path.expanduser('~/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b/model.safetensors'))), rows=rows), ensure_ascii=False, indent=1), encoding='utf-8')
print('DONE')
