"""A77 (model part): naturalness proxy for the four template families and the four diagnostic variants, dev
token-length statistics -> decoding cap for real sentences; finalises lock.json.

The naturalness check is the same non-expert proxy as R47.14 (a74_scene_smoke.py): the BASE model translates one
example per structural variant; we record whether both facts (amount+currency, duration+unit) and a pay verb survive.
It is NOT a native-speaker judgement and is recorded as such.
Writes naturalness.json; updates lock.json (decoding.max_new_tokens_dev, naturalness summary, status=LOCKED).
"""
import json, sys, time
from common import *
import hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S

HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inp = json.loads((HERE / 'inputs15.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert lock['inputs15_sha256'] == sha(HERE / 'inputs15.json'), 'inputs15 drifted from lock'

t0 = time.time()
# ---- naturalness proxy: one example per family x order, and the four diagnostic variants, plus the 4 new retain probes
probe = [it for it in inp['items'] if it['set'] == 'main' and it['id'] in ('m000', 'm001', 'm010', 'm011', 'm020', 'm021', 'm030', 'm031', 'm730', 'm731')]
probe += [it for it in inp['items'] if it['set'] == 'diagnostic' and it['group'] == 0]
probe += [it for it in inp['items'] if it['set'] == 'retain' and it['id'] >= 'r12']
x, mask = batch([ids(it['src']) for it in probe]); pos = mask.cumsum(-1).sub(1).clamp(min=0)
cache = m.model(x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
cur = x[:, -1:]; res = [[] for _ in probe]; done = set()
for step in range(24):
    o = m(cur, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cache = o.past_key_values; cur = o.logits[:, -1].argmax(-1, keepdim=True)
    for j, v in enumerate(cur.flatten().tolist()):
        if v == m.generation_config.eos_token_id: done.add(j)
        if j not in done: res[j].append(v)
    if len(done) == len(probe): break
    mask = torch.cat([mask, torch.ones_like(cur)], 1)
outs = t.batch_decode(res, skip_special_tokens=True)
nat = []
for it, y in zip(probe, outs):
    if it['set'] in ('main', 'diagnostic'):
        v = S.verdict(it, y); nat.append(dict(id=it['id'], family=it['family'], order=it['order'], particle=it['particle'], src=it['src'], out=y, field=v['field'], verdict=v['verdict'],
                                              dur_ok=v['d_ok'], amt_ok=v['a_ok'], has_pay=bool(__import__('re').search(S.PAY_V, y)), tags=v['tags']))
    else:
        nat.append(dict(id=it['id'], family=it['family'], src=it['src'], out=y, note=it.get('note')))
fam_summary = {}
for f in ('must_pay', 'will_pay', 'please_pay', 'have_to_pay'):
    xs = [r for r in nat if r.get('family') == f]
    fam_summary[f] = dict(n=len(xs), field_both_orders=all(r['field'] for r in xs), dur_ok=all(r['dur_ok'] for r in xs), amt_ok=all(r['amt_ok'] for r in xs), pay_verb=all(r['has_pay'] for r in xs),
                          outs={r['order']: r['out'] for r in xs})
diag_summary = {f"{r['order']}|ကို={'yes' if r['particle'] else 'no'}": dict(out=r['out'], field=r['field'], verdict=r['verdict']) for r in nat if r['id'].startswith('d')}
nat_json = dict(proxy='base-model translation of one example per structural variant; non-expert; NOT a native-speaker check', max_new_tokens=24,
                families=fam_summary, diagnostic=diag_summary, retain_new={r['id']: dict(src=r['src'], out=r['out']) for r in nat if r['id'] >= 'r12' and not r['id'].startswith('d')},
                all_rows=nat, seconds=round(time.time() - t0, 1))
(HERE / 'naturalness.json').write_text(json.dumps(nat_json, ensure_ascii=False, indent=1), encoding='utf-8')

# ---- dev token lengths -> decoding cap for real sentences (never shorten after seeing outputs)
dev = [it for it in inp['items'] if it['set'] == 'dev']
ref_len = [len(enc(it['reference'])) for it in dev]; src_len = [len(ids(it['src'])) for it in dev]
cap = int(((max(ref_len) + 8 + 3) // 4) * 4)
assert len(dev) == 20 and max(src_len) < 400
lock['decoding']['max_new_tokens_dev'] = cap
lock['decoding']['dev_ref_token_len'] = dict(min=min(ref_len), max=max(ref_len), mean=round(sum(ref_len) / len(ref_len), 1), rule='max(reference tokens)+8 rounded up to 4')
lock['decoding']['dev_prompt_token_len'] = dict(min=min(src_len), max=max(src_len))
lock['naturalness'] = dict(file='naturalness.json', sha256=sha(HERE / 'naturalness.json'), families=fam_summary, diagnostic=diag_summary, verdict='PROXY_ONLY (non-expert base-model check)')
lock['code']['lock15.py'] = sha(HERE / 'lock15.py')
lock['status'] = 'LOCKED'
lock['locked_at_unix'] = time.time()
(HERE / 'lock.json').write_text(json.dumps(lock, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
assert versions == [p._version for p in m.parameters()], 'base parameters modified'
print(json.dumps(dict(lock=lock['status'], dev_cap=cap, ref_len=lock['decoding']['dev_ref_token_len'], families={f: {k: v for k, v in s.items() if k != 'outs'} for f, s in fam_summary.items()}), ensure_ascii=False))
for f, s in fam_summary.items(): print(f, s['outs'])
for k, v in diag_summary.items(): print('diag', k, v)
for k, v in nat_json['retain_new'].items(): print('retain', k, v)
