"""Diagnostic: exact native prompt (R46.8 build_prompt) for my->zh and base first token / short decode."""
import sys, json
sys.path.insert(0, '/home/cc/worktrees/mt-pruning-r39r2-v25-recovery')
from mtpruning.corpus import build_prompt
from common import *
item = json.load(open('d19_items.json'))[0]
p_exact, lang = build_prompt('my', 'zh', item['src'])
print('exact prompt repr head:', repr(p_exact[:120]), '... tail:', repr(p_exact[-40:]), 'lang', lang)
NATIVE_EN = "Translate the following text into `Chinese`. Note that you should **only output the translated result without any additional explanation**:\n\n`{source}`"
p_mine = NATIVE_EN.format(source=item['src'])
print('mine == exact:', p_mine == p_exact)
for tag, p in (('exact', p_exact), ('mine', p_mine)):
    ids_ = t.encode(t.apply_chat_template([dict(role='user', content=p)], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    x = torch.tensor([ids_]); mk = torch.ones_like(x); ps = mk.cumsum(-1).sub(1).clamp(min=0)
    o = m(x[:, :-1], attention_mask=mk[:, :-1], position_ids=ps[:, :-1], use_cache=True, logits_to_keep=1)
    print(tag, 'first argmax', int(o.logits[:, -1].argmax()), 'prompt_len', len(ids_))
