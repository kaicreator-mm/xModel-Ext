"""A91: lock the unseen-scene counterfactual stress set (48 pairs / 96 sentences; amount, duration, negation, fulfilment action,
12 pairs each). Self-composed synthetic sentences with homographs, colloquial frames and unfamiliar values; marked SYNTHETIC.
Each item carries the facts its Chinese rendering must contain (prefix + number + term, or action keywords). Locked before
generation; the scoring (score18.py) uses only these facts. Writes stress_lock.json.
"""
import hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
num = lambda a: ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
bur = {'缅元': 'ကျပ်', '泰铢': 'ဘတ်', '美元': 'ဒေါ်လာ', '人民币': 'ယွမ်', '欧元': 'ယူရို', '卢比': 'ရူပီး', '日元': 'ယန်း', '卢布': 'ရူဘယ်', '分钟': 'မိနစ်', '小时': 'နာရီ', '天': 'ရက်', '年': 'နှစ်'}
items = []
def add(cat, k, src, facts, note=''):
    j = len([x for x in items if x['cat'] == cat])
    items.append(dict(id=f's_{cat[:3]}{j:02d}', cat=cat, pair=f'{cat[:3]}{j // 2:02d}', src=src, facts=facts, note=note, origin='SYNTHETIC (self-composed, non-expert naturalness)'))

# amount: unfamiliar values, colloquial frames, homograph words nearby (ဘတ်စ်ကား bus / နာရီ clock / နှစ် two)
AM = [(1234, 9876, '缅元', 'ဒီလအတွက် လစာ {n} ကျပ် ရပြီ။', 'salary'), (2460, 1359, '缅元', 'ဒီလအတွက် လစာ {n} ကျပ် ရပြီ။', 'salary (2)'),
      (3050, 7005, '泰铢', 'ဘတ်စ်ကားကြာရင် ဘတ် {n} ကျတယ်။', 'bus fare (homograph ဘတ်)'), (1850, 4225, '泰铢', 'ဘတ်စ်ကားကြာရင် ဘတ် {n} ကျတယ်။', 'bus fare (2)'),
      (268, 914, '美元', 'နာရီတစ်လုံး ဒေါ်လာ {n} ဖြစ်တယ်။', 'clock price (homograph နာရီ)'), (640, 1275, '美元', 'နာရီတစ်လုံး ဒေါ်လာ {n} ဖြစ်တယ်။', 'clock price (2)'),
      (1750, 6420, '人民币', 'ဖုန်းဘီလ် ယွမ် {n} ဖြစ်နေတယ်။', 'phone bill'), (2980, 815, '人民币', 'ဖုန်းဘီလ် ယွမ် {n} ဖြစ်နေတယ်။', 'phone bill (2)'),
      (511, 289, '欧元', 'ကလေးနှစ်ယောက် အတွက် ယူရို {n} ပေးရမယ်။', 'two children (homograph နှစ်)'), (1945, 760, '欧元', 'ကလေးနှစ်ယောက် အတွက် ယူရို {n} ပေးရမယ်။', 'two children (2)'),
      (3333, 7777, '卢布', 'ဆေးရုံခ ရူဘယ် {n} ကျတယ်။', 'hospital fee'), (2480, 9165, '卢布', 'ဆေးရုံခ ရူဘယ် {n} ကျတယ်။', 'hospital fee (2)')]
for a, b, c, tpl, note in AM:
    for n, f in ((a, 'a'), (b, 'b')): add('amount', f, tpl.format(n=num(n)), [f'{n}{c}'], note)
# duration: colloquial, unfamiliar values, unit homographs (နှစ် year/two, ရက် day/date, နာရီ hour/clock, ဘတ် baht/bus)
DU = [(46, '分钟', '小时', 'စာရင်းသွင်းဖို့ {U} {n} ပိုင်းကြာမယ်။', 'registration takes'), (91, '分钟', '小时', 'စာရင်းသွင်းဖို့ {U} {n} ပိုင်းကြာမယ်။', 'registration takes (2)'),
      (73, '天', '年', 'ဒီစာချုပ် {U} {n} ကြာမယ်။', 'contract lasts'), (26, '天', '年', 'ဒီစာချုပ် {U} {n} ကြာမယ်။', 'contract lasts (2)'),
      (58, '小时', '分钟', 'နာရီတစ်လုံး ဝယ်ထားပြီး {U} {n} စောင့်ပါ။', 'wait (homograph နာရီ)'), (84, '小时', '分钟', 'နာရီတစ်လုံး ဝယ်ထားပြီး {U} {n} စောင့်ပါ။', 'wait (2)'),
      (19, '年', '天', 'ရက်စွဲ {n} ရက် အရင် အလုပ် {U} {n} ပြီးမယ်။', 'date (homograph ရက်)'), (63, '年', '天', 'ရက်စွဲ {n} ရက် အရင် အလုပ် {U} {n} ပြီးမယ်။', 'date (2)'),
      (82, '天', '年', 'အလုပ် {U} {n} လုပ်ရမယ်။', 'work days'), (15, '天', '年', 'အလုပ် {U} {n} လုပ်ရမယ်။', 'work days (2)'),
      (37, '年', '分钟', 'ဘတ်စ်ကား {U} {n} စောင့်တယ်။', 'bus wait (homograph ဘတ်)'), (70, '年', '分钟', 'ဘတ်စ်ကား {U} {n} စောင့်တယ်။', 'bus wait (2)')]
for n, u1, u2, tpl, note in DU:
    add('duration', 'a', tpl.format(n=num(n), U=bur[u1]), [f'{n}{u1}'], note)
    add('duration', 'b', tpl.format(n=num(n), U=bur[u2]), [f'{n}{u2}'], note)
# negation: colloquial polarity on a number fact (currency explicit)
NE = [('缅元', 480, '{C} {n} ပါ။', '{C} {n} မပါဘူး။'), ('缅元', 1590, '{C} {n} ပါ။', '{C} {n} မပါဘူး။'),
      ('泰铢', 1290, '{C} {n} ရှိတယ်။', '{C} {n} မရှိဘူး။'), ('泰铢', 375, '{C} {n} ရှိတယ်။', '{C} {n} မရှိဘူး။'),
      ('美元', 65, '{C} {n} ပေးပြီ။', '{C} {n} မပေးရသေးဘူး။'), ('美元', 985, '{C} {n} ပေးပြီ။', '{C} {n} မပေးရသေးဘူး။'),
      ('日元', 8800, '{C} {n} ကျော်ပြီ။', '{C} {n} မကျော်သေးဘူး။'), ('日元', 4260, '{C} {n} ကျော်ပြီ။', '{C} {n} မကျော်သေးဘူး။'),
      ('欧元', 210, '{C} {n} လိုအပ်တယ်။', '{C} {n} မလိုအပ်ဘူး။'), ('欧元', 1340, '{C} {n} လိုအပ်တယ်။', '{C} {n} မလိုအပ်ဘူး။'),
      ('卢比', 3100, '{C} {n} ပြန်အမ်းမယ်။', '{C} {n} မပြန်အမ်းဘူး။'), ('卢比', 645, '{C} {n} ပြန်အမ်းမယ်။', '{C} {n} မပြန်အမ်းဘူး။')]
for c, n, a, b in NE:
    add('negation', 'a', a.format(n=num(n), C=bur[c]), [f'{n}{c}', 'AFF'], 'affirmed')
    add('negation', 'b', b.format(n=num(n), C=bur[c]), [f'{n}{c}', 'NEG'], 'negated')
# fulfilment action: send / arrive / pay / refund within N days or N currency (R47.10 style, new values)
AC = [(21, 'send_arrive', 'ရက် {n} အတွင်း ပစ္စည်းကို ပို့လိုက်ပါ။', 'ရက် {n} အတွင်း ပစ္စည်း ရောက်လာမယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (9, 'pay_refund', '{C} {n} ပေးချေပါ။', '{C} {n} ပြန်အမ်းပေးပါ။', ['PAY', '{n}缅元'], ['REFUND', '{n}缅元'], '缅元'),
      (33, 'send_arrive', 'ရက် {n} အတွင်း ပို့ပါ။', 'ရက် {n} အတွင်း ရောက်မယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (560, 'pay_refund', '{C} {n} ပေးပါ။', '{C} {n} ပြန်အမ်းပါ။', ['PAY', '{n}泰铢'], ['REFUND', '{n}泰铢'], '泰铢'),
      (47, 'send_arrive', 'နေ့ {n} အတွင်း ကုန်ပစ္စည်း ထွက်မယ်။', 'နေ့ {n} အတွင်း ကုန်ပစ္စည်း ဆိုက်မယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (7200, 'pay_refund', '{C} {n} ပေးချေပါ။', '{C} {n} ပြန်အမ်းပေးပါ။', ['PAY', '{n}美元'], ['REFUND', '{n}美元'], '美元'),
      (64, 'send_arrive', 'ရက် {n} အတွင်း ပစ္စည်းကို ပို့လိုက်ပါ။', 'ရက် {n} အတွင်း ပစ္စည်း ရောက်လာမယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (12, 'pay_refund', '{C} {n} ပေးပါ။', '{C} {n} ပြန်အမ်းပါ။', ['PAY', '{n}泰铢'], ['REFUND', '{n}泰铢'], '泰铢'),
      (38, 'send_arrive', 'ရက် {n} အတွင်း ပို့ပါ။', 'ရက် {n} အတွင်း ရောက်မယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (910, 'pay_refund', '{C} {n} ပေးချေပါ။', '{C} {n} ပြန်အမ်းပေးပါ။', ['PAY', '{n}美元'], ['REFUND', '{n}美元'], '美元'),
      (55, 'send_arrive', 'နေ့ {n} အတွင်း ကုန်ပစ္စည်း ထွက်မယ်။', 'နေ့ {n} အတွင်း ကုန်ပစ္စည်း ဆိုက်မယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天'),
      (28, 'send_arrive', 'ရက် {n} အတွင်း ကုန်ပစ္စည်းကို တင်ပို့ပါ။', 'ရက် {n} အတွင်း ကုန်ပစ္စည်း ဆိုက်ရောက်မယ်။', ['SEND', '{n}天'], ['ARRIVE', '{n}天'], '天')]
for n, kind, a, b, fa, fb, *cur in AC:
    C = bur[cur[0]] if cur else None
    for src, fs, tag in ((a, fa, 'a'), (b, fb, 'b')):
        add('action', tag, src.format(n=num(n), C=C), [f.format(n=n) for f in fs], kind)
assert len(items) == 96, len(items)
assert all(sum(x['cat'] == c for x in items) == 24 for c in ('amount', 'duration', 'negation', 'action')), {c: sum(x['cat'] == c for x in items) for c in ('amount', 'duration', 'negation', 'action')}
for c in ('amount', 'duration', 'negation', 'action'):
    xs = [x for x in items if x['cat'] == c]; assert len({x['pair'] for x in xs}) == 12 and len({x['src'] for x in xs}) == 24, (c, len({x['pair'] for x in xs}), len({x['src'] for x in xs}))
train_srcs = {num(n) + ' ' + u for n in (5, 25, 800) for u in bur.values()}
assert not train_srcs & {x['src'] for x in items}
out = dict(task='A91', round='R47.18', n=len(items), pairs=48, per_cat_pairs=12, origin='SYNTHETIC (self-composed, colloquial frames, homographs, unfamiliar values); not real data; not used to fill real-sample shortfalls',
           max_new_tokens=22, items=items, status='LOCKED')
(HERE / 'stress_lock.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps(dict(n=len(items), pairs=48, sha256=hashlib.sha256((HERE / 'stress_lock.json').read_bytes()).hexdigest()), ensure_ascii=False))
for x in items[:4] + items[24:26] + items[48:50] + items[72:74]: print(x['id'], x['src'], x['facts'])
