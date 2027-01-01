# R47-HyMT3-A89-A92 — Hy-MT3 1.8B, real-scene generalisation (R47.18)

Private evidence package. Public Git carries desensitized scripts, locks (dev text redacted), result summaries and this README.

## Identity

| item | value |
|---|---|
| round / tasks | R47.18 / A89–A92 |
| work base | `20a80d9` (planning `b6899a7`) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| upstream | R47.15 (G15 single body = L31 seed 47; L16 / readout kept as diagnostic references), R47.16 (G16), R47.17 (G17 or SKIPPED) |
| dev pool | MDEV dev900 `f415a0fb41ff70909d48c172c69b7b171139bec173e91fcefe1e9b06d5323614` (admitted isolated dev pool, `test=false`; NOT the frozen Independent Test; no synthetic fill) |
| hardware | V100 host, CPU only, nice 15, 2 workers × 4 threads |

## A89 — real dev sets (`dev_lock.json`, `dev_lock_public.json`)

160 my-zh sentences from dev900, 40 per category (日常 = chat + complex_spoken, 交易 = street_shopping + dining, 出行 = transport,
服务 = life_services + work), split D18 / D19 half per category (20 + 20) by sha256(salt|id) order; the 20 D15 dev ids are excluded.
160 distinct semantic families; shortfall 0. Source and reference text stay private.

## A91 — stress set (`stress_lock.json`)

48 counterfactual pairs / 96 sentences (amount, duration, negation, fulfilment action — 12 pairs each), self-composed, colloquial frames,
homographs (နှစ် two, ဘတ် bus, နာရီ clock, ရက် date), unfamiliar values (1234 / 9876 / 3050 …). Marked SYNTHETIC; each item carries the
facts its Chinese rendering must contain (whole number + term at synonym tier, AFF / NEG polarity, SEND / ARRIVE / PAY / REFUND keyword).

## A90 / A92 — transfer and generalisation (`transfer.json`, `generalization.json`, `results18.txt`)

Methods (locked before generation): base, retrieval, L31_s47, L16_s47, readout_s47 — seed-47 bodies per G15, never the best score; no
combination (G17 outcome recorded in R47.17). Greedy, D18 cap = max reference tokens + 8, stress cap 22. Real sentences: chrF++
(sacrebleu, word_order=2), digit fidelity (Myanmar digits → Arabic, Chinese numerals accepted), term fidelity, critical error = digits
or term wrong or truncated. G18 (frozen): keep only arms with zero new critical errors vs base on BOTH D18 and the stress set, ≥ 1 net
fact gain in at least one set, and D18 chrF++ not below base → single frozen candidate; none → NO_QUALIFIED_INTERVENTION.

**G18 decision: NO_QUALIFIED_INTERVENTION (no arm passes the frozen rule on both sets).** Locked before generation: base, retrieval, L31_s47 (G15
single), comp_s47 (G17 composition = currency R1 + unit R1 sum at L23 prediction), plus L16_s47 / readout_s47 as diagnostic references.
D18 cap = max reference tokens + 8; stress cap 22; greedy.

| arm | D18 critical/80 | D18 digits ok/80 | D18 term wrong | D18 chrF++ (Δ, up/down items) | D18 new crit / fixed / net | stress fact ok/96 | stress new crit / fixed / net | G18 |
|---|---|---|---|---|---|---|---|---|
| base | 26 | 54 | 1 | 20.88 | — | 58 | — | — |
| retrieval | 22 | 58 | 1 | 20.29 (−0.59, 10/14) | 0 / 4 / +4 | 86 | 2 / 30 / +28 | False |
| L31_s47 | 24 | 57 | 2 | 20.68 (−0.20, 18/25) | 3 / 5 / +2 | 85 | 1 / 28 / +27 | False |
| comp_s47 | 24 | 56 | 1 | 20.87 (−0.01, 13/21) | 2 / 4 / +2 | 84 | 0 / 26 / +26 | False |
| L16_s47 | 22 | 59 | 2 | 19.62 (−1.26) | 4 / 8 / +4 | 68 | 7 / 17 / +10 | False |
| readout_s47 | 24 | 57 | 2 | 21.27 (+0.39, 18/9) | 4 / 6 / +2 | 84 | 1 / 27 / +26 | False |

- **Real D18**: every arm is within ±1.3 chrF++ of base; the trained arms break 2–4 real items the base had right (digit fidelity on unseen
  real sentences) and fix 4–6; retrieval breaks 0 but fixes 4, yet its corpus chrF++ is 0.59 below base (−0.59, 10 up / 14 down) and it has
  2 new critical on the stress set → fails G18 on three counts. G18 requires zero new critical on both sets AND ≥1 net fact gain AND D18
  chrF++ not below base → **no arm passes**.
- **Stress (synthetic 96)**: all trained arms and retrieval lift the fact rate from 58 to 84–86/96 (amount/duration/negation/action);
  comp_s47 breaks 0 base-right items, L31_s47 1, retrieval 2. This is the clearest positive signal for the additive edits — on synthetic
  counterfactuals — but G18 does not retain them because of the real-D18 new critical errors and the trivial chrF++ differences.
- **Frozen candidate: none.** R47.19 still compares retrieval and the conventional route as required.
- Fixes to scoring before the decision: digit fidelity normalised with Chinese numerals (S.cn2num) and stress fact matching strips whitespace
  (outputs write `支付 511 欧元`); both were caught before the decision, rerun results in the package.

## Files

`dev18.py`, `stress18.py`, `eval18.py`, `score18.py`, `run18.sh`, `archive_r47.sh`, `common.py`, `semantic.py`, `dev_lock.json`,
`dev_lock_public.json`, `stress_lock.json`, `d18_items.json`, `d18.jsonl`, `stress.jsonl` (+ `.time.json`), `transfer.json`,
`generalization.json`, `results18.txt`, `d18.log`, `stress.log`, `environment.txt`, `progress.jsonl`.

## Verify

```
sha256sum -c SHA256SUMS
```

## Not proven / limits

- 80 + 80 real sentences from one admitted pool whose origin tier was not independently verified here; chrF++ against one reference.
- Stress set is self-composed and rule-scored; naturalness not native-checked.
- No frozen Independent Test; no human evaluation; descriptive only for 20-item D15 dev.
