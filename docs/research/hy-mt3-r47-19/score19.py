"""A94 scoring + A96 (G19). Systems on D19 (80 real sentences): base, retrieval, conventional LoRA (merged), LoRA + retrieval,
frozen candidate (hooks). Metrics as in score18: chrF++ (corpus and per-item), digit fidelity, term fidelity, critical errors.
G19 (frozen): candidate vs the strongest full conventional system on D19 -> fact net gain, zero new critical errors, chrF++ not
below that system, and within the pre-recorded target-device budget. Missing arms are NOT_RUN, never imputed.
Writes systems.json, selection.json, results19.txt.
"""
import sys, json, re, os
from pathlib import Path
from common import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic as S
import sacrebleu
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
hooks = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd19_hooks.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
lora = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd19_lora.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())} if (HERE / 'd19_lora.jsonl').exists() else {}
dev = [it for it in json.loads((HERE.parent / 'a89_92/dev_lock.json').read_text(encoding='utf-8'))['items'] if it['split'] == 'D19'] if (HERE.parent / 'a89_92/dev_lock.json').exists() else [it for it in json.loads((HERE / 'dev_lock.json').read_text(encoding='utf-8'))['items'] if it['split'] == 'D19']
ids = [it['id'] for it in dev]; ref = {it['id']: it['reference'] for it in dev}; src = {it['id']: it['src'] for it in dev}; cat = {it['id']: it['cat'] for it in dev}
all_hook_arms = [k for k in next(iter(hooks.values()))['outputs'] if k not in ('base', 'retrieval')]
cand_env = os.environ.get('R47_CANDIDATES')
cand = ([c for c in cand_env.split(',') if c] if cand_env is not None else all_hook_arms)      # G18 froze no candidate -> R47_CANDIDATES=''
diag_arms = [k for k in all_hook_arms if k not in cand]
native = {r['id']: r for r in (json.loads(l) for l in (HERE / 'd19_native.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())} if (HERE / 'd19_native.jsonl').exists() else {}
NAT = ['base_native', 'lora_native', 'lora_retrieval_native']
SYS = {s: {} for s in ['base', 'retrieval'] + all_hook_arms + ['lora', 'lora_retrieval'] + NAT}     # diagnostics included; G19 candidates stay = cand (none from G18)
for i in ids:
    for s in ('base', 'retrieval') + tuple(all_hook_arms): SYS[s][i] = (hooks[i]['outputs'][s], s in hooks[i]['truncated'])
    for s in ('lora', 'lora_retrieval'):
        if i in lora: SYS[s][i] = (lora[i]['outputs'][s], s in lora[i]['truncated'])
    for s in NAT:
        if i in native: SYS[s][i] = (native[i]['outputs'][s], s in native[i]['truncated'])
MY = '၀၁၂၃၄၅၆၇၈၉'
def ar(s): return ''.join(str(MY.index(ch)) if ch in MY else ch for ch in s)
V = {}
for s, d in SYS.items():
    if not d: continue
    V[s] = {}
    for i, (y, tr) in d.items():
        hyp = '' if tr else y; r = ref[i]
        rd = sorted(re.findall(r'\d+', ar(r).replace(',', ''))); hd = sorted(re.findall(r'\d+', ar(hyp).replace(',', '')))
        terms_ref = [c for c in S.CURS + S.UNITS if c in r]
        V[s][i] = dict(chrf=float(sacrebleu.sentence_chrf(hyp, [r], word_order=2).score), digits_ok=(not tr and hd == rd), term_wrong=[c for c in terms_ref if c not in hyp], truncated=tr, critical=(tr or hd != rd or any(c not in hyp for c in terms_ref)))
def summ(s, sel=None):
    xs = [V[s][i] for i in (sel or ids) if i in V[s]]
    return dict(n=len(xs), critical=sum(x['critical'] for x in xs), digits_ok=sum(x['digits_ok'] for x in xs), term_wrong=sum(bool(x['term_wrong']) for x in xs), truncated=sum(x['truncated'] for x in xs), chrf_mean=round(sum(x['chrf'] for x in xs) / max(1, len(xs)), 2))
agg = {s: dict(all=summ(s), by_cat={c: summ(s, [i for i in ids if cat[i] == c]) for c in sorted(set(cat.values()))}) for s in SYS if SYS[s]}
conv = [s for s in (('lora_native', 'lora_retrieval_native') if native else ()) if s in V] or [s for s in ('lora', 'lora_retrieval') if s in V]   # native-protocol LoRA systems when measured (fair prompt for the R39-R46 adapter)
strongest = max(conv, key=lambda s: agg[s]['all']['chrf_mean']) if conv else None
cost = json.loads((HERE / 'cost.json').read_text(encoding='utf-8')) if (HERE / 'cost.json').exists() else None
BUDGET = dict(adapter_disk_mb_max=50, ram_overhead_mb_max=100, latency_overhead_pct_max=10, note='pre-recorded target: phone-class offline deployment; the frozen candidate must fit it (CPU proxy only here)')
G19 = {}
for c in cand:
    vs = strongest
    e = dict(new_critical=[i for i in ids if V[c][i]['critical'] and not V[vs][i]['critical']] if vs else None, fixed=[i for i in ids if not V[c][i]['critical'] and V[vs][i]['critical']] if vs else None)
    budget_ok = None
    if cost and f'hook:{c}' in cost['systems']:
        hs = cost['systems'][f'hook:{c}']; b = cost['systems']['base']
        budget_ok = (cost['disk']['adapter_files_bytes'].get(c, 1e9) <= BUDGET['adapter_disk_mb_max'] * 2**20) and (hs['ttft_s_p50'] <= b['ttft_s_p50'] * (1 + BUDGET['latency_overhead_pct_max'] / 100))
    passes = (vs is not None) and (len(e['new_critical']) == 0) and (len(e['fixed']) >= 1) and (agg[c]['all']['chrf_mean'] >= agg[vs]['all']['chrf_mean']) and bool(budget_ok)
    G19[c] = dict(vs_strongest_conventional=vs, new_critical_vs_strongest=(len(e['new_critical']) if vs else None), fixed_vs_strongest=(len(e['fixed']) if vs else None),
                  fact_net_vs_strongest=((len(e['fixed']) - len(e['new_critical'])) if vs else None), chrf_candidate=agg[c]['all']['chrf_mean'], chrf_strongest=(agg[vs]['all']['chrf_mean'] if vs else None),
                  budget=BUDGET, budget_ok=budget_ok, passes=passes, new_critical_ids=e['new_critical'])
selection = dict(task='A96', round='R47.19', gate='G19', systems=list(agg), conventional_arms_run=conv, strongest_conventional_system=strongest, candidates=cand, G19=G19,
                 diagnostic_arms=diag_arms, frozen_candidate_source=('G18 candidate' if cand else 'NONE (G18 NO_QUALIFIED_INTERVENTION)'),
                 decision=((('DEPLOY:' + ','.join(c for c in G19 if G19[c]['passes'])) if any(G19[c]['passes'] for c in G19) else 'NO_PRODUCT_WIN') if cand else 'NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED'),
                 next_step=('A97-A100 (whole-model export/quantisation/device check)' if any(G19[c]['passes'] for c in G19) else 'A97-A99 SKIPPED by G19; A100 closes with the negative conclusion'),
                 simplicity_rule='similar metrics -> prefer the simpler system (retrieval) over trained weights', cost=cost)
systems = dict(task='A94', round='R47.19', n_D19=len(ids), systems=agg, protocols=dict(research_prompt='R47 Chinese translation prompt (将以下文本翻译为中文…); L31_s47/comp_s47 hooks and retrieval arms; LoRA under it is out-of-distribution (loops, truncates)', native_prompt='R46.8 mtpruning default-translation prompt (English template, model-card default); base_native, lora_native, lora_retrieval_native'), per_item={i: dict(cat=cat[i], **{s: dict(chrf=V[s][i]['chrf'], critical=V[s][i]['critical'], digits_ok=V[s][i]['digits_ok'], term_wrong=V[s][i]['term_wrong'], out=SYS[s][i][0]) for s in V if i in V[s]}) for i in ids},
               lora_adapter=(next(iter(lora.values())).get('adapter_sha256') if lora else None), retrieval=dict(items_with_hits=sum(bool(hooks[i]['hits']) for i in ids)),
               arms_not_run=[s for s in SYS if not SYS[s]])
for n, o in (('systems.json', systems), ('selection.json', selection)): (HERE / n).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8')
L = ['R47.19 A94 systems on D19 (80 real): critical digits_ok term_wrong trunc chrF++ | by cat critical', 'system          |  all | ' + ' '.join(sorted(set(cat.values())))]
for s in agg: L.append(f"{s:15s} | {agg[s]['all']['critical']:3d} {agg[s]['all']['digits_ok']:3d} {agg[s]['all']['term_wrong']:3d} {agg[s]['all']['truncated']:2d} {agg[s]['all']['chrf_mean']:6.2f} | " + ' '.join(f"{agg[s]['by_cat'][c]['critical']:2d}" for c in sorted(set(cat.values()))))
L.append(''); L.append('DECISION ' + json.dumps(dict(decision=selection['decision'], strongest=strongest, G19={c: dict(new_crit=G19[c]['new_critical_vs_strongest'], fixed=G19[c]['fixed_vs_strongest'], chrf=G19[c]['chrf_candidate'], vs=G19[c]['chrf_strongest'], budget_ok=G19[c]['budget_ok'], passes=G19[c]['passes']) for c in G19}), ensure_ascii=False))
if cost: L.append('COST ' + json.dumps({k: dict(ttft_p50=v['ttft_s_p50'], ttft_p95=v['ttft_s_p95'], tok_s=v['tokens_per_s_mean'], rss=v['peak_rss_mib'], prompt=v['prompt_tokens_mean']) for k, v in cost['systems'].items()}, ensure_ascii=False))
(HERE / 'results19.txt').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))
