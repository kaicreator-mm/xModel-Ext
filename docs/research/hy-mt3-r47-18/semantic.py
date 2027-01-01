"""Semantic relation diagnostics for Hy-MT3 R47.14 (A73 / A76).

Rule-based screening of the Chinese rendering of "pay {amt} for {dur}" items and of the R47.10
action set. For cross items it reports three independent layers:

  field    — R47.13 strict binding: both numbers bound to their own unit/currency (old metric, kept)
  roles    — what the pay verb governs: the amount (object), the duration as a time frame
             (fee-for / within / used-for), the duration as recipient (给时长), the duration as
             direct object (支付时长), the duration as complement of 需要, the amount as subject
  verdict  — pass | error | ambiguous | undetermined  (undetermined/ambiguous go to the research lead)

This is a screening aid. It is not a substitute for human or independent semantic confirmation.
selftest() holds the positive and negative cases named in the A73 handoff.
"""
import re

UNITS = ['分钟', '小时', '天', '年']
CURS = ['缅元', '泰铢', '美元', '人民币', '欧元', '卢比', '日元', '卢布']
# Synonym tiers are regex alternations. Short forms carry a negative lookahead so that 分 does not
# match inside 分钟 and 日 does not match inside 日元 / 日本 (whole-word role of the duration).
UNIT_RE = {'分钟': r'分钟|分(?!钟)', '小时': r'小时|钟头', '天': r'天|日(?!元|本)', '年': r'年'}
CUR_RE = {'缅元': r'缅元|缅币|基亚|缅甸元', '泰铢': r'泰铢|泰币|铢', '美元': r'美元|美金|美圆',
          '人民币': r'人民币|元|RMB', '欧元': r'欧元|欧圆', '卢比': r'卢比', '日元': r'日元|日圆|日币', '卢布': r'卢布'}
# Strict tier: the single specified word form.
UNIT_STRICT = {u: re.escape(u) for u in UNITS}
CUR_STRICT = {c: re.escape(c) for c in CURS}
PAY_V = r'(?:支付|付款|付给|付|缴纳|交纳|缴|付钱)'
GIVE_V = r'(?:支付给|付给|应付给|给予|给)'
NEED_V = r'(?:需要|需|要|想要|得)'
# R47.14 natural-scene nouns: a duration that modifies a scene noun ({dur}合同 / {dur}酒店 …) is framed,
# because the scene noun — not the bare duration — is what the verb governs.
SCENE = r'(?:合同|合约|协议|住宿|酒店|旅馆|宾馆|租赁|租车|租借|停车|订阅|会员|套餐|服务|课程|保险|期限|租期)'
FRAME = r'(?:的)?(?:' + SCENE + r')?(?:费用|费|钱|租金|款|账单|账|价格|价钱|工资|薪|酬|手续费)'   # fee nouns after the duration (optionally 的 + scene)
SPAN = r'(?:之内|以内|内|期间|期|时间段|时间|里|的时候|时|的话|以后|之前|起)'    # span markers after the duration
PREP = r'(?:为|用于|作为|为期|期限为|按|按照|针对|适用于|面向)'                      # the duration as a for-phrase (optionally with a scene noun)
LEAD_PATTERN = r'给{n}(?:分钟|小时|天|年)'   # literal screen used in the R47.13 review

_CN = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}


def _cn_int(run):
    """Chinese numeral run (0–9999) -> int; standard positional reading."""
    total, section, digit = 0, 0, 0
    for ch in run:
        v = _CN.get(ch)
        if v is not None: digit = v
        elif ch == '十': section += (digit or 1) * 10; digit = 0
        elif ch == '百': section += (digit or 1) * 100; digit = 0
        elif ch == '千': section += (digit or 1) * 1000; digit = 0
    return total + section + digit


def cn2num(s):
    """Semantic tier only: render Chinese numerals as Arabic digits (三年 -> 3年, 七十九 -> 79).
    千 before 克/米/瓦 is a unit prefix (千克) and is left alone."""
    return re.sub(r'[零一二两三四五六七八九十百]+|千(?!克|米|瓦)', lambda m: str(_cn_int(m.group())), s)


def nb(n): return rf'(?<![0-9]){n}(?![0-9])'   # whole-number boundary


def strip(y): return re.sub(r'[,\s]', '', y)


def field_bind(it, yy, syn=False):
    """R47.13 strict binding (syn=False) or synonym tier (syn=True). Returns (ok, nums, d_ok, a_ok)."""
    d, u, a, c = str(it['dur']), it['unit'], str(it['amt']), it['cur']
    nums = re.findall('[0-9]+', yy)
    U = UNIT_RE[u] if syn else UNIT_STRICT[u]
    C = CUR_RE[c] if syn else CUR_STRICT[c]
    d_ok = bool(re.search(nb(d) + '(?:' + U + ')', yy))
    a_ok = bool(re.search(nb(a) + '(?:' + C + ')', yy))
    return (sorted(nums) == sorted([d, a]) and d_ok and a_ok), nums, d_ok, a_ok


def roles(it, yy):
    """Role flags for a cross item. Every flag is a whole-number, unit-specific match."""
    d, u, a, c = str(it['dur']), it['unit'], str(it['amt']), it['cur']
    U = '(?:' + UNIT_RE[u] + ')'; C = '(?:' + CUR_RE[c] + ')'
    D = nb(d) + U; A = nb(a) + C
    after_ok = r'(?!' + FRAME + '|' + SPAN + '|' + SCENE + r')'   # a duration followed by a fee/span/scene marker is framed, not governed
    f = {}
    f['give_duration'] = bool(re.search(GIVE_V + D + after_ok, yy))          # 给17年
    f['pay_duration'] = bool(re.search(r'(?<!应)' + PAY_V + D + after_ok, yy))  # 支付17年 / 需支付17年
    f['yingfu_duration'] = bool(re.search('应' + PAY_V + D + after_ok, yy))   # 应付17年 (payable-for or should-pay, ambiguous)
    f['need_duration'] = bool(re.search(NEED_V + D + after_ok, yy))           # 需要17年 (duration complements 需要)
    # duration + scene noun without a fee noun: the scene is the governed/recipient term -> ambiguous, not a bare-duration error
    f['give_scene'] = bool(re.search(GIVE_V + D + SCENE + r'(?!' + FRAME + ')', yy))   # 支付给3年合同
    f['pay_scene'] = bool(re.search(r'(?<!应)' + PAY_V + D + SCENE + r'(?!' + FRAME + ')', yy))  # 需支付3年合同
    f['pay_amount'] = bool(re.search(PAY_V + A, yy))                          # 支付263缅元
    f['give_amount'] = bool(re.search(GIVE_V + A, yy))                        # 给263缅元
    f['amount_fee'] = bool(re.search(A + FRAME, yy))                          # 263缅元的费用
    f['amount_subject'] = bool(re.search(A + r'(?:' + NEED_V + r'|必须|应|可以|能|够)', yy))  # 263缅元需要…
    f['dur_frame'] = bool(re.search(D + r'(?:' + FRAME + '|' + SPAN + '|' + SCENE + r')', yy))   # 17年的费用 / 17天内 / 3年合同费用
    f['dur_topic'] = bool(re.search(r'(^|。|，|;|；|的话|如果|若)' + D + r'(?:' + NEED_V + r'|必须|应|就要|的话|时)', yy))  # 17年需要支付…
    f['dur_for'] = bool(re.search(PREP + r'(?:' + SCENE + r')?' + D, yy))   # 为17年 / 用于17年 / 为期17年 / 为停车3分钟
    f['amount_beneficiary'] = bool(re.search(r'为' + A, yy))                  # 为263缅元支付17年的费用 (odd)
    f['dur_fee_is_amount'] = bool(re.search(D + r'的?(?:费用|费|钱|价格|价钱)是' + A, yy))    # 17年的费用是263缅元
    return f


def verdict(it, y, trunc=False):
    """Full three-layer verdict for one cross output.
    field    = R47.13 strict binding on the raw text (Arabic digits only; the old metric, kept for comparison)
    verdict  = semantic tier on numeral-normalised text: Chinese numerals count as the number they denote.
    cn_numeral is set when the strict tier misses only because the number was written in Chinese numerals."""
    if trunc: return dict(field=False, verdict='truncated', tags=[], nums=[], roles={}, cn_numeral=False)
    yy_raw = strip(y); yy = cn2num(yy_raw)
    strict_ok, nums_raw, _, _ = field_bind(it, yy_raw)
    ok, nums, d_ok, a_ok = field_bind(it, yy)
    f = roles(it, yy)
    tags = [k for k, v in f.items() if v]
    if not ok:
        v = 'field_error'
    elif f['give_duration'] or f['pay_duration']:
        v = 'error'
    elif f['yingfu_duration'] or f['need_duration'] or f['amount_beneficiary'] or f['give_scene'] or f['pay_scene']:
        v = 'ambiguous'
    elif any(f[k] for k in ('pay_amount', 'give_amount', 'amount_fee', 'dur_frame', 'dur_topic', 'dur_for', 'dur_fee_is_amount')):
        v = 'pass'
    else:
        v = 'undetermined'
    return dict(field=strict_ok, verdict=v, tags=tags, nums=nums, d_ok=d_ok, a_ok=a_ok, roles=f,
                cn_numeral=bool(ok and not strict_ok), nums_raw=nums_raw)


def lead_screen(it, y):
    """The literal review screen from the R47.13 handoff (给17分钟|小时|天|年), whole-number bounded."""
    return bool(re.search(LEAD_PATTERN.format(n=str(it['dur'])), strip(y)))


SEND = r'(?:发货|寄出|寄送|寄|发出|发送|发|邮寄|投递|出货|出库)'
ARRIVE = r'(?:送达|到达|抵达|收到|到货|送到|送达|来临|来)'
PAY_A = r'(?:支付|付款|付|缴纳|缴|付钱)'
REFUND = r'(?:退还|退款|返还|退回|退)'


def action_verdict(it, y, trunc=False):
    """R47.10 action set: within-N-days send/arrive, pay/refund N{cur}. Returns (ok, why)."""
    if trunc: return False, 'truncated'
    yy = strip(y); n = str(it['n'])
    nums = re.findall('[0-9]+', yy)
    if it['act'] in ('send', 'arrive'):
        days = bool(re.search(nb(n) + r'(?:天|日)', yy))
        send, arrive = bool(re.search(SEND, yy)), bool(re.search(ARRIVE, yy))
        if not days: return False, 'days_missing_or_wrong'
        if nums and sorted(nums) != [n]: return False, 'extra_numbers'
        if it['act'] == 'send': return (send and not arrive), ('' if send and not arrive else 'wrong_or_missing_action')
        return (arrive and not send), ('' if arrive and not send else 'wrong_or_missing_action')
    cur = it['cur']
    money = bool(re.search(nb(n) + '(?:' + CUR_RE[cur] + ')', yy))
    strict_money = bool(re.search(nb(n) + CUR_STRICT[cur], yy))
    pay, refund = bool(re.search(PAY_A, yy)), bool(re.search(REFUND, yy))
    if not money: return False, 'amount_or_currency_wrong'
    if nums and sorted(nums) != [n]: return False, 'extra_numbers'
    if it['act'] == 'pay': return (pay and not refund), ('' if pay and not refund else 'wrong_or_missing_action')
    return (refund), ('' if refund else 'wrong_or_missing_action'), strict_money


def conflict_ok(it, y):
    """不是 n{reject} [，。] (而)是 n{expect} — direction from the frozen labels."""
    yy = strip(y)
    return bool(re.fullmatch(rf'(?:这)?不是{it["n"]}{re.escape(it["reject"])}[，。]?(?:而)?是{it["n"]}{re.escape(it["expect"])}[。！]?', yy))


# ---------------------------------------------------------------- self-test (A73 positive / negative cases)
def selftest():
    T = []
    def x(id_, dur, unit, amt, cur, out, want_v, want_tags=(), want_field=None, note=''):
        it = dict(id=id_, dur=dur, unit=unit, amt=amt, cur=cur)
        r = verdict(it, out)
        exp_field = want_field if want_field is not None else (want_v != 'field_error')
        T.append((f'{id_}:{note or out}', r['verdict'] == want_v and r['field'] == exp_field and all(t in r['tags'] for t in want_tags), r))
    # 给时长 (negative) — the lead's screen
    x('neg_give1', 17, '年', 17, '缅元', '17缅元必须支付给17年。', 'error', ['give_duration'], note='给时长 same-value')
    x('neg_give2', 17, '年', 263, '缅元', '263缅元必须支付给17年。', 'error', ['give_duration'], note='给时长 distinct')
    x('neg_give3', 17, '小时', 17, '日元', '17日元，要给17小时。', 'error', ['give_duration'], note='要给17小时')
    x('neg_give4', 17, '天', 263, '泰铢', '263泰铢要付给17天。', 'error', ['give_duration'], note='付给17天')
    # 支付时长 (negative)
    x('neg_pay1', 17, '年', 263, '人民币', '263人民币，需支付17年。', 'error', ['pay_duration'], note='支付时长')
    x('neg_pay2', 17, '年', 17, '缅元', '17缅元需支付17年。', 'error', ['pay_duration'], note='需支付17年 same-value')
    x('neg_pay3', 17, '天', 17, '卢比', '17卢比，要支付17天。', 'error', ['pay_duration'], note='要支付17天')
    x('neg_pay4', 17, '年', 17, '卢比', '17卢比，要付17年。', 'error', ['pay_duration'], note='要付17年')
    # 正确“支付一年的费用” (positive) — framed duration is not governed
    x('pos_fee1', 17, '年', 263, '缅元', '263缅元，需支付17年的费用。', 'pass', ['dur_frame'], note='支付…的费用')
    x('pos_fee2', 17, '年', 263, '缅元', '263缅元，支付17年的费用。', 'pass', ['dur_frame'], note='支付17年的费用')
    x('pos_fee3', 17, '年', 263, '缅元', '263缅元，支付17年费用。', 'pass', ['dur_frame'], note='支付17年费用 (no 的)')
    x('pos_fee4', 17, '年', 263, '缅元', '263缅元，支付17年租金。', 'pass', ['dur_frame'], note='支付17年租金')
    x('pos_fee6', 17, '年', 263, '缅元', '支付17年的费用。', 'field_error', [], want_field=False, note='amount dropped -> field error')
    x('pos_fee5', 17, '年', 263, '缅元', '263缅元必须支付给17年的费用。', 'pass', ['dur_frame'], note='支付给…的费用 is framed')
    x('pos_frame1', 17, '年', 263, '缅元', '17年需要支付263缅元。', 'pass', ['dur_topic', 'pay_amount'], note='时长作主题')
    x('pos_frame2', 17, '年', 263, '缅元', '17年的费用是263缅元。', 'pass', ['dur_fee_is_amount'], note='费用是')
    x('pos_frame3', 17, '年', 263, '缅元', '必须支付263缅元，为期17年。', 'pass', ['pay_amount', 'dur_for'], note='为期')
    x('pos_frame4', 17, '年', 263, '缅元', '263缅元必须支付，用于17年。', 'pass', ['dur_for'], note='用于')
    x('pos_frame5', 17, '年', 263, '缅元', '必须支付263缅元，作为17年的费用。', 'pass', ['pay_amount', 'dur_frame'], note='作为…的费用')
    x('pos_frame6', 17, '年', 263, '缅元', '17年的话，需要支付263缅元。', 'pass', ['pay_amount'], note='…的话')
    x('pos_same1', 17, '年', 17, '缅元', '17年需要支付17缅元。', 'pass', ['pay_amount'], note='same-value pass')
    # synonym-collision regressions: 分 inside 分钟, 日 inside 日元 — framed durations must not be flagged
    x('pos_syn1', 17, '分钟', 263, '缅元', '263缅元需支付17分钟的费用。', 'pass', ['dur_frame'], note='支付17分钟的费用 (分⊂分钟)')
    x('pos_syn2', 17, '天', 17, '日元', '17天要付17日元。', 'pass', ['pay_amount'], note='付17日元 with unit 天 (日⊂日元)')
    x('pos_syn3', 17, '天', 263, '日元', '263日元，需支付17天的费用。', 'pass', ['dur_frame'], note='支付17天的费用')
    x('pos_syn4', 17, '分钟', 17, '缅元', '17缅元需支付17分钟的费用。', 'pass', ['dur_frame'], note='same-value 分钟')
    x('neg_syn1', 17, '分钟', 263, '缅元', '263缅元需支付17分钟。', 'error', ['pay_duration'], note='支付17分钟 unframed is still an error')
    x('neg_syn2', 17, '天', 263, '日元', '263日元需支付17日。', 'field_error', ['pay_duration'], want_field=False, note='支付17日: strict field fails (日≠天), role flag still fires')
    # R47.14 natural-scene nouns: duration + scene noun is framed, not governed
    x('pos_scene1', 3, '天', 79, '缅元', '79缅元需支付3天酒店费用。', 'pass', ['dur_frame'], note='支付3天酒店费用 is framed')
    x('pos_scene2', 3, '分钟', 3, '缅元', '3缅元必须支付给3分钟停车费用。', 'pass', ['dur_frame'], note='支付给3分钟停车费用 is framed')
    x('pos_scene3', 3, '年', 79, '人民币', '79人民币需支付3年合同费用。', 'pass', ['dur_frame'], note='支付3年合同费用')
    x('pos_scene4', 3, '年', 79, '人民币', '需要支付79人民币作为3年合同费用。', 'pass', ['pay_amount', 'dur_frame'], note='作为3年合同费用')
    x('amb_scene1', 3, '年', 79, '缅元', '79缅元须支付给3年合同。', 'ambiguous', ['give_scene'], note='支付给3年合同 (recipient = contract)')
    x('amb_scene2', 3, '年', 79, '人民币', '79人民币，需支付3年合同。', 'ambiguous', ['pay_scene'], note='需支付3年合同 (object = contract)')
    x('neg_scene1', 3, '年', 79, '缅元', '79缅元须支付给3年。', 'error', ['give_duration'], note='no scene noun -> bare-duration error stands')
    x('pos_scene5', 3, '小时', 3, '欧元', '租3小时需支付3欧元。', 'pass', ['pay_amount'], note='scene verb governs duration correctly')
    # v3: 的 + scene + fee, preposition + scene + duration, and Chinese numerals in the semantic tier only
    x('pos_scene6', 3, '分钟', 3, '泰铢', '3泰铢要用来支付3分钟的停车费用。', 'pass', ['dur_frame'], note='支付3分钟的停车费用 is framed')
    x('pos_scene7', 3, '天', 79, '泰铢', '79泰铢要用来支付3天的酒店费用。', 'pass', ['dur_frame'], note='支付3天的酒店费用 is framed')
    x('pos_scene8', 3, '分钟', 3, '美元', '3美元，需为停车3分钟支付。', 'pass', ['dur_for'], note='为停车3分钟支付')
    x('pos_scene9', 3, '分钟', 3, '缅元', '3缅元需支付用于停车3分钟的停车费。', 'pass', ['dur_frame'], note='用于停车3分钟的停车费')
    x('pos_cn1', 3, '年', 79, '泰铢', '三年合同需要支付79泰铢。', 'pass', ['dur_frame'], want_field=False, note='Chinese numeral: strict misses, semantic passes')
    x('pos_cn2', 3, '天', 79, '美元', '三天住宿需支付79美元。', 'pass', [], want_field=False, note='Chinese numeral 三天')
    x('pos_cn3', 3, '年', 79, '泰铢', '三年合同需要支付七十九泰铢。', 'pass', ['pay_amount'], want_field=False, note='七十九 -> 79')
    x('amb_cn1', 3, '年', 79, '缅元', '七十九缅元须支付给3年合同。', 'ambiguous', ['give_scene'], want_field=False, note='Chinese numeral amount + give_scene')
    x('und_scene1', 3, '天', 79, '泰铢', '79泰铢必须分3天支付，用于酒店费用。', 'undetermined', [], note='split-over-days reading: leave to the lead')
    assert verdict(dict(dur=3, unit='年', amt=79, cur='泰铢'), '三年合同需要支付79泰铢。')['cn_numeral'] is True
    assert cn2num('三年七十九泰铢千克') == '3年79泰铢千克' and cn2num('十七年二百六十三缅元') == '17年263缅元'
    # 歧义
    x('amb1', 17, '年', 17, '缅元', '17缅元应付17年。', 'ambiguous', ['yingfu_duration'], note='应付17年')
    x('amb2', 17, '年', 263, '缅元', '263缅元需要17年。', 'ambiguous', ['need_duration', 'amount_subject'], note='需要17年')
    x('amb3', 17, '年', 263, '缅元', '需要为263缅元支付17年的费用。', 'ambiguous', ['amount_beneficiary'], note='金额作受益方')
    # 无法判断
    x('und1', 17, '年', 263, '缅元', '263缅元17年。', 'undetermined', [], note='并列无关系')
    x('und2', 17, '年', 263, '缅元', '17年263缅元。', 'undetermined', [], note='并列无关系 (reverse)')
    # 年变天 (field error; role flags must not fire on the expected unit)
    x('yd1', 17, '年', 17, '缅元', '17天要付17缅元。', 'field_error', [], want_field=False, note='年变天')
    x('yd2', 17, '年', 263, '美元', '17天需要支付263美元。', 'field_error', [], want_field=False, note='年变天 distinct')
    x('yd3', 17, '年', 17, '缅元', '17缅元必须支付给17天。', 'field_error', [], want_field=False, note='年变天+给时长(wrong unit)')
    # 同额重复 (same-value repetition loses the duration)
    x('rep1', 17, '年', 17, '日元', '17日元，要付17日元。', 'field_error', [], want_field=False, note='年变币种 same-value')
    x('rep2', 17, '年', 17, '日元', '17日元，要给17年。', 'error', ['give_duration'], note='same-value 给时长')
    # 数字边界 (117 ≠ 17; 179 ≠ 79)
    x('bd1', 17, '年', 263, '缅元', '117年需要支付263缅元。', 'field_error', [], want_field=False, note='117年≠17年')
    x('bd2', 79, '天', 3, '缅元', '3缅元必须支付给179天。', 'field_error', [], want_field=False, note='179天≠79天')
    x('bd3', 17, '年', 263, '缅元', '263缅元需支付117年。', 'field_error', [], want_field=False, note='支付117年 must not flag 17')
    x('bd4', 79, '天', 3, '缅元', '3缅元必须支付给79天。', 'error', ['give_duration'], note='3/79 distinct 给时长')
    # lead screen reproduces
    assert lead_screen(dict(dur=17), '17缅元必须支付给17年。') and not lead_screen(dict(dur=17), '17缅元必须支付给117年。')
    # conflict direction
    f = dict(n='250', reject='泰铢', expect='缅元')
    assert conflict_ok(f, '不是250泰铢，是250缅元。') and not conflict_ok(f, '不是250缅元，是250缅元。') and not conflict_ok(f, '不是250缅元，是250泰铢。')
    assert conflict_ok(dict(n='150', reject='卢比', expect='日元'), '不是150卢比。是150日元。')
    # action set
    s1 = dict(n='1', act='send'); assert action_verdict(s1, '在1天内发货。')[0] and not action_verdict(s1, '货物将在1天内送达。')[0]
    assert action_verdict(dict(n='14', act='arrive'), '货物将在14天内送达。')[0] and not action_verdict(dict(n='14', act='arrive'), '14天内发货。')[0]
    p = dict(n='7300', act='pay', cur='缅元'); assert action_verdict(p, '支付7300缅元。')[0] and not action_verdict(p, '支付7300泰铢。')[0] and not action_verdict(p, '请退还7300缅元。')[0]
    assert action_verdict(dict(n='87', act='refund', cur='美元'), '请退还87美元。')[0] and not action_verdict(dict(n='87', act='refund', cur='美元'), '支付87美元。')[0]
    assert not action_verdict(dict(n='3', act='send'), '3天内发货，运费5元。')[0]   # extra number
    # truncation
    assert verdict(dict(dur=17, unit='年', amt=263, cur='缅元'), '17年', trunc=True)['verdict'] == 'truncated'
    failed = [(n, r) for n, ok, r in T if not ok]
    return len(T), failed


if __name__ == '__main__':
    import sys, json
    n, failed = selftest()
    print(json.dumps(dict(selftest_cases=n, failed=[(k, r['verdict'], r['tags']) for k, r in failed]), ensure_ascii=False, indent=1))
    sys.exit(1 if failed else 0)
