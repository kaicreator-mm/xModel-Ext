# R47-HyMT3-A77-A80 — Hy-MT3 1.8B, mechanism discrimination (R47.15)

Private evidence package. Public Git (kaicreator-mm/xModel-Ext, branch `docs/hy-mt3-r47-results`, PR #143) carries only
desensitized scripts, config, synthetic inputs, result summaries and this README. Base weights, the training cache, dev text,
raw logs and trained adapters stay outside Git (adapters are included here for exact reproduction).

## Identity

| item | value |
|---|---|
| round / tasks | R47.15 / A77–A80 |
| work base (PR #143 HEAD at start) | `20a80d9` (planning commit `b6899a7` is its ancestor; R47.14 archive + ledger link integrated, nothing overwritten) |
| reference package | R47-HyMT3-A73-A76.zip `f17ce7d9f7bf207c73640296fb52574ec4fbc14855c294160480a1dd234f5a7a` (A77 input, read-only; SHA256SUMS all ok) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| training cache a36_42/cache.safetensors | `f3882c09101751131239ab1197d532550db3f0a6d9e26dc863dba99f1c5e00f5` (fresh capture ≤ 1.0e-5) |
| inputs15.json (D15 lock) | `e516667496fa5c929ebf050eb1ff99960c281846070408c1f5e111f75ec93493` (144 items; dev text redacted in `inputs15_public.json`) |
| semantic.py (frozen v3 rules) | `fb9e3479ca62dafe4aa99201c21d3ca56d5b933ea3987d2282b5968c62c25207` (58/58 self-tests) |
| common.py | `30688fc9dbc160d943861e417b044836ffd998d3426ebf5ef3d047bbd0dc7c87` |
| dev pool | MDEV dev900 `f415a0fb41ff70909d48c172c69b7b171139bec173e91fcefe1e9b06d5323614` (admitted isolated dev pool used by R39–R46; `test=false`; origin tier not independently verified; NOT the frozen Independent Test) |
| hardware | V100 host, CPU only (`CUDA_VISIBLE_DEVICES=''`), nice 15, 2 workers × 4 threads, 16 logical CPUs, 61 GB RAM |

## A77 — audit and lock (`audit.json`, `lock.json`, `naturalness.json`)

- ZIP SHA-256 equals the R47.14 ledger entry; CRC ok; extracted read-only; every file in `SHA256SUMS` and vice versa; manifest, inputs,
  scores, results and rule digests equal the ledger. The package scorer re-run in a scratch copy reproduces `scores.json` and
  `results.txt` byte-for-byte (1680 outputs, 0 truncated).
- Recomputed table (strict / v3 pass / ambiguous / undetermined | conflict /12 | action /16 | retain changed): base 48/48/0/0 | 0 | 12 | 0;
  r2 112/124/3/1, 123/127/1/0, 125/123/2/1 | 12/12/11 | 16 | 0; sum 76/97, 75/79, 77/87; orth_unit_input 78/98, 78/81, 78/89 — identical to the DAG table.
- **31 pending items reproduced with the same ids** (r2 4/1/3, sum 3/4/4, orth 4/4/4): 28 `支付给3年合同`-type (recipient = the contract term,
  rules → ambiguous), 2 split-over-days (`必须分3天支付`), 1 `支付给酒店3天`. They stay UNRESOLVED for the research lead; nothing is self-signed.
- **D15 (144)**: main 64 = 8 currencies × 4 unit-agnostic template families (must_pay / will_pay / please_pay / have_to_pay) × 2 orders, units
  rotated so every family covers all four (4 items per unit), same/distinct alternating, values 9/48/134/221; diagnostic 16 = year/minute ×
  same/distinct × {duration_first, amount_first} × {with, without ကို} (order and particle decoupled); correction 12 + action 16 + retain 12
  verbatim from R47.14 (regression only) + 4 homograph probes (နာရီ clock, နှစ် two, မီတာ meter, ရက် date); dev 20 = 13 numbers_time + 1 per
  other MDEV domain, chosen by sha256(salt|id). Leakage against the 48 training phrases: 0. No R47.13/R47.14 cross source reused.
- Naturalness: base-model proxy only (non-expert). All four families and all four diagnostic variants render both facts with a pay verb
  (currency errors are the base's known defect and the intervention target); the 4 homograph probes translate correctly
  (一块表 / 两个孩子 / 水表 / 日期). Decoding locked before generation: greedy, 22 tokens (short), 32 (dev = max reference tokens + 8).

## A78 — same-budget interventions (`fits.json`, 9 adapters)

Same 48 phrases, labels (111 tokens) and cross-entropy, AdamW lr 0.003, 24 steps, clip 1, 16384 parameters each.

| arm | site | data | init | notes |
|---|---|---|---|---|
| L31 | layers[31].mlp.down_proj + x·A·B (A 6144×2, B 2×2048) | a36_42 cache | A~U(±6144^-0.5), B=0, seed | reference method; seed 47 byte-identical to R47.14 `r2_s47` |
| L16 | layers[16].mlp.down_proj + x·A·B at the label-predicting positions | **no L31 cache**: full frozen forward every step, gradient through layers 17–31 + norm + lm_head | same protocol, same init digest as L31 per seed | tests an intermediate site |
| readout | lm_head input h_norm + B·A·h_norm (A 4×2048, B 2048×4) | cache zfull → norm (legitimate: the readout acts on the final hidden state) | A~U(±2048^-0.5), B=0 | equal-parameter Rank-4 readout control, NOT a same-rank control |

Also recorded: gradient norms per step, L31 exact replay (teacher-forced hook logits vs the cached objective), unload consistency
(hook removed → base states identical, parameter `_version` unchanged). One implementation error was found and fixed before any
formal output: `last_hidden_state` is already final-normalised, so norming it again double-normalised the L16 / replay path
(`_failed_attempt1/`); L31 and readout fits were unaffected and are deterministic.

## A79 — engineering control (`retrieval_index.json`, `*.ctrl.jsonl`)

Base vs base + real terminology retrieval. Index = the 16 training-side terms only; longest-first span match (overlapping shorter terms
masked, e.g. မီတာ inside ကီလိုမီတာ); prompt `参考下面的翻译：\n{my} 翻译成 {zh}\n` + the standard instruction. Recorded: hits, prompt tokens,
false triggers (hit on a retain item whose base translation lacks the term), misses (reference term with no source hit).

## A80 — paired discrimination (`paired.json`, `scores.json`, `results.txt`)

1584 outputs (144 × 11), 0 truncated, one manifest (`1ba2004f6f6d3fac…`). Denominators explicit; "pass" = v3 semantic verdict.

| arm | main-64 pass (strict) | error | undet | diag/16 | conflict/12 | action/16 | retain chg/16 | dev chrF++ (20) | digits ok/20 | net vs base | new critical |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 19 (23) | 3 | 1 | 2 | 0 | 12 | 0 | 13.59 | 10 | — | — |
| retrieval | **54** (64) | 5 | 2 | 11 | **12** | **16** | 2 | 14.24 | 9 | **+35** | 3 (1 main 给时长, 2 retain) |
| L31 s47 / s83 / s131 | 51 / 52 / 51 (63/63/63) | 9 / 9 / 9 | 3 / 2 / 3 | 9 / 8 / 9 | 12 / 12 / 11 | 16 | 0 / 0 / 0 | 13.28 / 13.85 / 13.54 | 10 | +32 / +33 / +32 | **0 / 0 / 0** |
| L16 s47 / s83 / s131 | 43 / 45 / 42 (62/63/62) | 16 / 17 / 18 | 3 / 1 / 2 | 11 / 11 / 12 | 11 / 11 / 12 | 16 | 1 / 2 / 1 | 13.68 / 13.72 / 13.32 | 9 | +24 / +26 / +23 | 5 / 5 / 4 |
| readout s47 / s83 / s131 | 49 / 52 / 44 (62/63/55) | 10 / 9 / 8 | 3 / 2 / 3 | 9 / 11 / 8 | 12 / 12 / 11 | 16 | 0 / 0 / 1 | 13.95 / 13.88 / 13.76 | 10 | +30 / +33 / +25 | 0 / 0 / 4 |

**G15 decision: direction = L31, single body = seed 47** (the only arm with net ≥ 4, zero new critical errors and no retain regression at every seed;
L16 never ties, so the L16 tie-break is not exercised). L16 and readout stay as diagnostic references; localisation (R47.16) and the retrieval
control run regardless. `hold_items` = 3 main + 1 diagnostic per L31 seed (ambiguous / undetermined for an arm but not for base) are listed in
`pending.json` for the lead; the L31 margin (≥ 32) is far above that count.

Reading against the five competing explanations:
- **Last-layer readout change (1)**: the equal-parameter Rank-4 readout control reaches +30 / +33 / +25 — within 2 points of L31 at seeds 47 and 83
  and clean at those two seeds. The L31 adapter's gain is therefore reproducible as a pure readout change; it is not evidence that internal
  knowledge was rewritten. (Seed 131 readout is weaker and breaks 4 items, incl. 年→天 on two diagnostic items.)
- **Intermediate-layer causal intervention (3)**: L16 (frozen back-propagation through layers 17–31) gains less (+23…26) and adds 4–5 new
  critical errors per seed — it strips the fee framing (`需支付9分钟的费用` → `需要支付9分钟`, 给48年) and changes 1–2 retain outputs. No evidence of a
  better intermediate site; R47.16 tests this directly with activation patching.
- **Real terminology retrieval (5)**: highest net (+35), perfect conflict / action, fixes 基普→缅元 on real sentences — but 9 homograph false
  triggers on the retain set (နှစ် two / ဘတ်စ်ကား bus / နာရီ clock / ရေမီတာ meter / ရက်စွဲ date), two of which change the output
  (`水表坏了` → `水米断了` is a real new error), plus one new 给时长. It fails the zero-new-critical rule by 3 items; with a trigger fix it would
  dominate every trained arm at zero training cost.
- L31's residual errors are role errors (`支付9天`, `给48年`, `就给48年`): the currency now binds, which unmasks the duration-role problem already
  seen in R47.13–14; `9小时收费134缅元` (3 items) is marked undetermined by the rules (no pay verb) and goes to the lead.
- Dev (20 real sentences): chrF++ differences are within ±0.7 for every arm (13.3–14.2 vs 13.6); digits ok 9–10/20 for every arm including base;
  retrieval misses 2 items (နေ့ = day, a synonym outside the index). Descriptive only.
- Leave-one-out (descriptive): retrieval 47–48 / L31 43–47 / readout 36–48 / L16 34–40 of 56 over currencies; the order of arms is stable.
- Retrieval index: 130/144 items have hits, 235 hits, 160/160 labelled terms found, +22.5 prompt tokens on average (max +37).

Mechanism verdict (research status, not product): the R47 L31 effect is a same-budget readout phenomenon; the retrieval control matches or beats
it on every synthetic metric and is the only arm that solves negation; an intermediate site is not supported. Nothing here is promotion-eligible.

## Files

Scripts: `common.py` (verbatim), `semantic.py` (frozen v3), `d15.py`, `a77_audit.py`, `lock15.py`, `train15.py`, `eval15.py`, `score15.py`,
`manifest15.py`, `run15.sh`, `archive15.sh`, `receipt.py`. Config / lock: `inputs15.json`, `inputs15_public.json`, `lock.json`, `manifest.json`,
`audit.json`, `naturalness.json`, `retrieval_index.json`, `environment.txt`, `progress.jsonl`. A78: `fits.json`, `train.log`, `*_s{47,83,131}.safetensors`.
Outputs: `<batch>.ctrl.jsonl` (base, retrieval), `<batch>.arms.jsonl` (nine arms) for batches m0–m3, d, f, r, a, v (+ `.time.json`), `smoke/`, logs.
Scores: `paired.json`, `scores.json`, `results.txt`, `errors.json`, `pending.json`. Reference: `ref_a73_76/` (read-only extraction).

## Verify

```
sha256sum -c SHA256SUMS
python semantic.py          # 58/58
python score15.py           # regenerates paired.json / scores.json / results.txt; byte-identical
```
Recompute from the unzipped package was performed during archiving and matched byte-for-byte.

## Not proven / limits

- Rule-based screening only; ambiguous / undetermined items go to the lead; no human or native-speaker confirmation.
- Four unit-agnostic template families, self-composed; naturalness is a base-model proxy.
- Dev sentences come from the admitted MDEV pool (origin tier not independently verified here); 20 items, descriptive chrF++ only.
- Values 9/48/134/221 and the four predicates are one design; no frozen Independent Test; no real device.
