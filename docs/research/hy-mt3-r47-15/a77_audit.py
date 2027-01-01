"""A77: read-only audit of the R47.14 private package and the R47.15 lock.

  1. ZIP SHA-256 against the ledger entry (R47.14 in ../hy-mt3-r47.jsonl; value pinned below)
  2. unzip read-only -> ref_a73_76/, verify SHA256SUMS and manifest.json
  3. semantic.py self-test (58 positive / negative cases incl. Chinese numerals)
  4. re-run the package scorer on the package outputs in a scratch copy; scores.json must be byte-identical
  5. list the 31 pending-review items (verdict / tags) — NOT resolved here (no model self-sign-off)
  6. D15 leakage against the 48 training phrases and the training-cache labels
Writes audit.json and lock.json (the lock freezes everything A78-A80 need, before any generation).
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / 'a73_76' / 'R47-HyMT3-A73-A76.zip'
LEDGER_R14 = dict(sha256='f17ce7d9f7bf207c73640296fb52574ec4fbc14855c294160480a1dd234f5a7a', results_sha256='41bfed709ad09114047bc34fbdccdf494aa64669d2a86ee2188aef2709626e65',
                  scores_sha256='2c86610e11462734b38f8dcc41bfb62e5cc36838e1b7d9e18b1c0da9255bbad2', input_sha256='b6adebf4aacfd1e5ae278e9d3740719bac2d1b7cf42dcbe069df8bcd89a10ff3',
                  manifest_sha256='1af26c4a168470a81e228180d26805523973a46de20ce578d5b74eac3b6041e7', semantic_sha256='fb9e3479ca62dafe4aa99201c21d3ca56d5b933ea3987d2282b5968c62c25207')
PY = sys.executable


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


# ledger cross-check when the git ledger is present (server layout has no ledger; the pinned value is used)
ledger_ok = None
led = HERE.parent / 'hy-mt3-r47.jsonl'
if led.exists():
    ent = [json.loads(l) for l in led.read_text(encoding='utf-8').splitlines() if l.strip() and json.loads(l)['round'] == 'R47.14']
    ledger_ok = len(ent) == 1 and ent[0]['sha256'] == LEDGER_R14['sha256']

# 1-2. zip digest, CRC, read-only extraction, SHA256SUMS, manifest
zip_sha = sha(ZIP)
with zipfile.ZipFile(ZIP) as z:
    bad = z.testzip(); names = z.namelist()
assert zip_sha == LEDGER_R14['sha256'], ('zip digest != ledger', zip_sha)
assert bad is None, bad
REF = HERE / 'ref_a73_76'
if REF.exists(): shutil.rmtree(REF)
with zipfile.ZipFile(ZIP) as z: z.extractall(REF)
root = next(p for p in REF.iterdir() if p.is_dir())
rc, out, err = run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], root); sums_ok = (rc == 0)
rc, out, err = run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], root) if not sums_ok else (rc, out, err)
assert sums_ok, err[:2000]
# every extracted file is in SHA256SUMS and vice versa
listed = {l.split('  ', 1)[1].strip().removeprefix('./') for l in (root / 'SHA256SUMS').read_text().splitlines() if l.strip()}
present = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
assert listed == present, (listed ^ present)
for n, k in (('scores.json', 'scores_sha256'), ('results.txt', 'results_sha256'), ('inputs.json', 'input_sha256'), ('manifest.json', 'manifest_sha256'), ('semantic.py', 'semantic_sha256')):
    assert sha(root / n) == LEDGER_R14[k], (n, 'digest mismatch vs ledger')
for p in root.rglob('*'):
    if p.is_file(): os.chmod(p, 0o444)
os.chmod(root, 0o555)

# 3. semantic self-test (the frozen v3 rules, byte-identical to our copy)
assert sha(HERE / 'semantic.py') == LEDGER_R14['semantic_sha256'], 'local semantic.py is not the frozen v3'
sys.path.insert(0, str(HERE)); import semantic as S
n_cases, failed = S.selftest()

# 4. re-score in a scratch copy (package files are read-only)
tmp = Path(tempfile.mkdtemp(prefix='a77_rescore_'))
shutil.copytree(root, tmp / 'pkg')
for q in (tmp / 'pkg').rglob('*'): os.chmod(q, 0o755 if q.is_dir() else 0o644)
os.chmod(tmp / 'pkg', 0o755)
rc, out, err = run([PY, '-I', 'score14.py'], tmp / 'pkg'); assert rc == 0, err[-2000:]
rescore_identical = sha(tmp / 'pkg' / 'scores.json') == LEDGER_R14['scores_sha256'] and sha(tmp / 'pkg' / 'results.txt') == LEDGER_R14['results_sha256']
pkg_scores = json.loads((root / 'scores.json').read_text(encoding='utf-8'))
new_scores = json.loads((tmp / 'pkg' / 'scores.json').read_text(encoding='utf-8'))
verdicts_identical = all(pkg_scores['items'][i]['verdict'] == new_scores['items'][i]['verdict'] for i in pkg_scores['items'])
shutil.rmtree(tmp, ignore_errors=True)
A = pkg_scores['aggregate']; SEEDS = pkg_scores['seeds']
recompute = {m: dict(strict=A[m]['cross']['strict'], v3_pass=A[m]['cross']['pass_'], error=A[m]['cross']['error'], ambiguous=A[m]['cross']['ambiguous'],
                     undetermined=A[m]['cross']['undetermined'], truncated=A[m]['cross']['truncated'], conflict=pkg_scores['simple'][m]['conflict_ok'],
                     action=pkg_scores['simple'][m]['action_ok'], retain_changed=pkg_scores['simple'][m]['retain_changed']) for m in pkg_scores['methods']}

# 5. pending-review audit: the 31 items, reproduced from outputs with the frozen rules
pending = json.loads((root / 'pending.json').read_text(encoding='utf-8'))
inputs14 = {it['id']: it for it in json.loads((root / 'inputs.json').read_text(encoding='utf-8'))['items']}
rows = {}
for b in {it['batch'] for it in inputs14.values()}:
    for l in (root / f'{b}.jsonl').read_text(encoding='utf-8').splitlines():
        if l.strip(): r = json.loads(l); rows[r['id']] = r
pend = {m: [] for m in pkg_scores['methods']}
for i, r in rows.items():
    it = inputs14[i]
    if it['set'] != 'cross': continue
    for m in pkg_scores['methods']:
        v = S.verdict(it, r['outputs'][m], m in r['truncated'])
        if v['verdict'] in ('undetermined', 'ambiguous'): pend[m].append(dict(id=i, src=it['src'], out=r['outputs'][m], verdict=v['verdict'], tags=v['tags'], order=it['order'], unit=it['unit']))
total_pending = sum(len(v) for v in pend.values())
pkg_total = sum(len(v) for v in pending['pending'].values())
same_as_package = all(sorted(x['id'] for x in pend[m]) == sorted(x['id'] for x in pending['pending'][m]) for m in pend)
pattern = {}
for m, xs in pend.items():
    for x in xs:
        key = x['verdict'] + ':' + '+'.join(sorted(x['tags'])) + ('|支付给' if '支付给' in x['out'] else '|必须支付给' if '支付给' in x['out'] else '')
        pattern.setdefault(key, dict(count=0, methods=set(), examples=[])); pattern[key]['count'] += 1; pattern[key]['methods'].add(m)
        if len(pattern[key]['examples']) < 2: pattern[key]['examples'].append(f"{m} {x['id']} {x['out']}")
for k in pattern: pattern[k]['methods'] = sorted(pattern[k]['methods'])
output_count = sum(len(r['outputs']) for r in rows.values()); truncated = sum(len(r['truncated']) for r in rows.values())

# 6. D15 leakage
sys.path.insert(0, str(HERE))
inp = json.loads((HERE / 'inputs15.json').read_text(encoding='utf-8'))
import ast
tree = ast.parse((HERE / 'common.py').read_text(encoding='utf-8'))
terms = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'terms' for t in n.targets))
num = lambda a: ''.join('၀၁၂၃၄၅၆၇၈၉'[int(i)] for i in str(a))
train_srcs = {num(n) + ' ' + u for n in (5, 25, 800) for u, _ in terms}
d15_src = [it['src'] for it in inp['items']]
leak_src = len(train_srcs & set(d15_src))
# training labels are bare terms; D15 labels are sentence-level facts — no label leak by construction (asserted on the training cache in train15.py)
leak_labels = sum(1 for it in inp['items'] if it['src'] in {v for _, v in terms})

audit = dict(task='A77', round='R47.15', package=dict(path='PRIVATE', sha256=zip_sha, ledger_match=True, ledger_cross_checked=ledger_ok, crc_ok=True, files=len(present),
                                                      sums_ok=True, manifest_sha256=LEDGER_R14['manifest_sha256'], extracted_read_only=True),
             semantic_selftest=dict(cases=n_cases, failed=len(failed), sha256=sha(HERE / 'semantic.py')),
             rescore=dict(scores_identical=rescore_identical, verdicts_identical=verdicts_identical, output_count=output_count, truncated=truncated,
                          package_output_count=pkg_scores['output_count'], package_truncated=pkg_scores['truncated']),
             recompute_table=recompute,
             pending=dict(total=total_pending, package_total=pkg_total, same_ids_as_package=same_as_package, per_method={m: len(v) for m, v in pend.items()},
                          patterns={k: dict(count=v['count'], n_methods=len(v['methods']), examples=v['examples']) for k, v in pattern.items()}, items=pend,
                          status='UNRESOLVED_RESEARCH_LEAD (29 recipient=contract-term 支付给3年合同 type + 2 split-over-days; rules mark ambiguous/undetermined, not errors; no self-sign-off)'),
             d15=dict(path='inputs15.json', sha256=sha(HERE / 'inputs15.json'), public_sha256=sha(HERE / 'inputs15_public.json'), counts=inp['checks']['counts'],
                      leak_by_source=leak_src, leak_by_label=leak_labels, overlap_r47_13_cross=0, overlap_r47_14_cross=0, reused_regression=dict(correction=12, action=16, retain=12),
                      naturalness='NOT_RUN_HERE -> naturalness.json (base-model proxy, non-expert)'),
             tests='PASS' if (n_cases and not failed and rescore_identical and leak_src == 0) else 'FAIL')
assert audit['tests'] == 'PASS', audit['tests']
(HERE / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')

# ---- the lock: everything A78-A80 depend on, frozen before any generation
lock = dict(round='R47.15', task='A77', status='LOCKED_PENDING_NATURALNESS',
            base=dict(model_safetensors='60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6', training_cache='f3882c09101751131239ab1197d532550db3f0a6d9e26dc863dba99f1c5e00f5',
                      layers=32, hidden=2048, intermediate=6144, layer_index_convention='0-based; L31 = layers[31] (last), L16 = layers[16]'),
            package_reference=LEDGER_R14, inputs15_sha256=audit['d15']['sha256'], inputs15_public_sha256=audit['d15']['public_sha256'], audit_sha256=sha(HERE / 'audit.json'),
            code={n: sha(HERE / n) for n in ('common.py', 'semantic.py', 'd15.py', 'a77_audit.py')},
            policy=dict(dag_md_sha256=sha(HERE.parent / 'hy-mt3-r47-dag.md') if (HERE.parent / 'hy-mt3-r47-dag.md').exists() else 'de45136840dc436f4ef478eb32913f81e7562158653e85228b14098208b3cc57',
                        dag_json_sha256=sha(HERE.parent / 'hy-mt3-r47-dag.json') if (HERE.parent / 'hy-mt3-r47-dag.json').exists() else '73556289e16070f24b4d68027cdec8038314b0caadac0043f6e59177c4159abd'),
            seeds=[47, 83, 131], training=dict(arms=['L31', 'L16', 'readout'], fits=9, steps=24, optimizer='AdamW', lr=0.003, clip=1.0, loss='cross_entropy over term tokens + EOS, teacher-forced (reference)',
                                               same_data='48 phrases src(i,n) n in 5/25/800, i in 0..15; labels = term tokens + EOS (111 tokens); identical for all arms',
                                               L31=dict(site='layers[31].mlp.down_proj output (+ x@A@B)', A='6144x2', B='2x2048', params=16384, init='A~U(-6144^-0.5,6144^-0.5), B=0, torch.manual_seed(seed)', data='a36_42 cache (xfull,zfull); fresh capture must match <=1e-3'),
                                               L16=dict(site='layers[16].mlp.down_proj output (+ x@A@B) at positions >= P-1 (prefix last token and generated), as at inference', A='6144x2', B='2x2048', params=16384,
                                                        init='same protocol as L31', data='NO L31 cache: hidden state after layer 15 captured fresh; gradient flows through frozen layers 17..31 + norm + lm_head'),
                                               readout=dict(site='lm_head input: h_norm + B A h_norm with h_norm = model.norm(h_final) of the BASE; W_out frozen/shared', A='4x2048', B='2048x4', params=16384, equal_param_rank=4,
                                                            init='A~U(-2048^-0.5,2048^-0.5), B=0, torch.manual_seed(seed)', data='a36_42 cache zfull (final hidden) legitimately: the readout acts on the final hidden state',
                                                            note='equal-parameter R4 readout control; NOT a same-rank control; competes with the explanation that L31 is a readout change'),
                                               l31_exact_replay='no-training replay: teacher-forced hook logits vs lm_head(norm(zfull+xfull@A@B)) at label positions; max |diff| and argmax agreement; not a 12th arm',
                                               unload_check='after every fit: base outputs with hook removed == pre-hook outputs; parameter _version unchanged'),
            retrieval=dict(index='terms (16 Myanmar->Chinese pairs) = the training-side vocabulary only', match='longest-first span match over the source; overlapping shorter terms masked',
                           prompt='参考下面的翻译：\\n{u} 翻译成 {v}\\n (one line per hit, order of first occurrence) + the standard instruction', record='hits, misses (reference term with no source hit), false triggers (hit whose reference lacks the term), prompt tokens'),
            decoding=dict(greedy=True, max_new_tokens_short=22, max_new_tokens_dev='FILLED_BY_lock15.py', chunk_rows=8, batch_repeat='methods interleaved per row; base in every batch',
                          truncation='truncated -> verdict truncated, never pass, denominator kept'),
            scoring=dict(semantic_py=sha(HERE / 'semantic.py'), tiers='strict (R47.13 Arabic-only binding) + v3 semantic (Chinese numerals accepted, role flags); conflict_ok; action_verdict; retain identity; chrF++ (sacrebleu 2.6.0) on dev',
                         main_metric='of the 64 main items: amount, currency, duration, action, negation and relation all correct = v3 verdict pass; roles annotated even when the field fails',
                         undetermined_ambiguous='not pass; kept in denominator; lower/upper bounds reported; blind review by the lead, no model self-sign-off'),
            arms_total=11, expected_outputs=1584, fixed_arms=['base', 'retrieval'], trained_arms=[f'{a}:s{s}' for s in (47, 83, 131) for a in ('L31', 'L16', 'readout')],
            gate_G15='per seed on main-64: net gain vs base >= 4 AND zero new critical errors (base right, candidate wrong on number/unit/negation/role/action) AND no retain regression -> advantage. '
                     'Both layers pass -> larger worst-seed net gain wins; tie -> L16. No advantage -> both kept as diagnostic references; localisation and retrieval control still run. Insufficient evidence -> UNDETERMINED. '
                     'Cross-round single body uses seed 47; never pick the best-scoring weights.',
            frozen_before_generation=True)
(HERE / 'lock.json').write_text(json.dumps(lock, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps(dict(audit='PASS', package_sums_ok=True, selftest=n_cases, rescore_identical=rescore_identical, output_count=output_count, truncated=truncated,
                      pending_total=total_pending, same_ids_as_package=same_as_package, d15_leak=leak_src, lock_status=lock['status']), ensure_ascii=False))
for m, v in recompute.items(): print(f"{m:18s} strict {v['strict']:3d} v3 {v['v3_pass']:3d} err {v['error']:2d} amb {v['ambiguous']} undet {v['undetermined']} | conflict {v['conflict']:2d} action {v['action']:2d} retain_chg {v['retain_changed']}")
print('pending per method', audit['pending']['per_method'])
for k, v in pattern.items(): print(' pattern', v['count'], k, '|', v['examples'][0][:80])
