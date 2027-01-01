# R47-HyMT3-A69-A72 — Hy-MT3 1.8B Burmese→Chinese, L31 MLP down_proj adapters (R47.13)

Private evidence package. Public Git (kaicreator-mm/xModel-Ext, branch `docs/hy-mt3-r47-results`, PR #143)
carries only desensitized scripts, config, inputs and result summaries. Weights, adapters and raw logs stay outside Git.

## Identity

| item | value |
|---|---|
| round / tasks | R47.13 / A69–A72 |
| work base (PR #143 HEAD at start) | `e6fb90a4db48bc420015aaed942a608e6da99b02` |
| reference package | R47-HyMT3-A65-A68.zip `de4263c24be8308d40657e9b9e70da88957e75503a7f9473da96b0107b85ee61` (commit 80a5fd1) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| adapters money / unit / sum / r2 | `b2848906…31224` / `1a0f89a2…1e2cd` / `14cf83ff…1f12ca` / `086269dd…c55a5` (full digests in config.json, manifest.json) |
| inputs.json (A69 lock) | `e6e8f0d6afc3593d2c1e0cb34eda3ecf2a02c699c79f337faf617bd579ac0dfc` |
| manifest (input+code+model+adapters+config) | `febd478e17f99066bfa5fc52ad6322cec5d99158c63c4ae47bc580ac77fda5ab` |
| scheduler | MiniCPM5-2B-Q4_K_M (`ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`), llama-server on loopback, grammar-constrained to pending batch names |
| hardware | V100 host, CPU only (`CUDA_VISIBLE_DEVICES=''`), nice 15, 2 eval workers × 4 threads, scheduler 3 threads; GPU queue untouched. `environment.txt` records `nproc 4` because nproc honours `OMP_NUM_THREADS`; the host has 8 cores × 2 threads = 16 logical CPUs (see its lscpu lines) |
| software | Python 3.13.18, torch 2.10.0+cu126 (CUDA hidden), transformers 5.24.1, safetensors 0.8.0 |

## What was run

- **A69** `inputs.py` → `inputs.json`: 8 currencies × 4 time units × 2 (duration, amount) value pairs × 2 orders = 128 cross
  sentences; plus the 12 same-amount corrections and 12 retain sentences from R47.12 (re-derived from the reference
  `eval.py`, byte-identical). 64 pairs, 128 unique cross sources, 0 training overlap (training values 5/25/800 vs 17/263).
  Templates share the predicate `ပေးရမယ်။` (must pay); `amount_first` adds the object marker `ကို` because the amount
  precedes the duration adjunct. Locked before inference (`input_sha256.txt`).
- **A70** six methods on L31 `mlp.down_proj`, frozen base, greedy, 22-token cap: `base`, `sum` (= money ⊕ unit Rank-1),
  `orth_unit_input` (unit input column ⊥ money input column), `orth_money_input` (money input column ⊥ unit input column),
  `orth_unit_output` (unit output row ⊥ money output row), `r2` (joint Rank 2). Projection u ← u − v(u·v)/(v·v), v unchanged.
  Concatenation order verified (`A[:,0]`=money, `A[:,1]`=unit; `B[0]`=money, `B[1]`=unit); all tensors finite;
  residual cosines after projection 1.3e-7 / 9.5e-8 / 6.5e-9 (`methods_check.json`). All adapters 16384 parameters.
- **A71** `run.sh` → preflight SHA-256 of 14 manifest files → `agent.py --manifest-only` → isolated smoke (`smoke/smoke.json`:
  hook removed, base byte-identical before/after, parameters untouched, base-in-batch == no-hook batch-24 control) →
  scheduler server → `agent.py` runs 10 batches (c0–c7 = 16 cross each by currency, f = 12 conflict, r = 12 retain),
  2 concurrent `eval.py` children → `score.py`. Resume keyed on the manifest; partial files are renamed, never deleted.
- **A72** `score.py` → `results.txt`, `scores.json`, `errors.json`.

The formal inference was executed twice: run 1 used an `inputs.json` whose 12 conflict items had `expect`/`reject`
labels swapped (the scorer pattern was inverted → every method scored 0/12 on conflict). The labels were fixed, inputs
re-locked, and run 2 executed in full. Run-1 batch files are preserved as `*.jsonl.partial.*` / `*.log.partial.*`.
Greedy decoding is deterministic: **912/912 outputs identical** between run 1 and run 2.

## Results (strict tier, denominators explicit)

| method | cross/128 | 分钟/32 | 小时/32 | 天/32 | 年/32 | same/64 | distinct/64 | duration-first/64 | amount-first/64 | conflict/12 | retain/12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 48 | 12 | 12 | 12 | 12 | 24 | 24 | 24 | 24 | 0 | 12 |
| sum | 99 | 24 | 25 | 25 | 25 | 51 | 48 | 48 | 51 | 8 | 12 |
| orth_unit_input | 106 | 26 | 28 | 26 | 26 | 54 | 52 | 53 | 53 | 8 | 12 |
| orth_money_input | 95 | 24 | 22 | 24 | 25 | 45 | 50 | 40 | 55 | 5 | 12 |
| orth_unit_output | 99 | 24 | 25 | 25 | 25 | 51 | 48 | 48 | 51 | 8 | 12 |
| **r2** | **117** | 32 | 32 | 32 | 21 | 56 | 61 | 54 | 63 | **12** | 12 |

Outputs 912, truncated 0. Semantic tier equals strict for every adapter method; base reaches 64/128 semantically because it
renders 人民币 as `元` on 16 items (synonym-only, see `results.txt`).

Per currency (/16): base 0 0 16 0 16 16 0 0 · sum/orth_unit_output 16 0 16 16 16 16 3 16 · orth_unit_input 16 0 16 16 16 16 10 16 ·
orth_money_input 13 0 16 16 16 12 12 10 · r2 14 15 15 15 16 14 14 14 (缅元 泰铢 美元 人民币 欧元 卢比 日元 卢布).

Error classes on cross: r2 year→day 7, year→currency 4, amount 0. Every other method: year→day 0, year→currency 0,
amount errors 22–33 (base 80). r2 unit→unit 11 (all on 年), unit→currency 4.

Pairs (both / only-duration-first / only-amount-first / neither): base 24/0/0/40 · sum 48/0/3/13 · orth_unit_input 51/2/2/9 ·
orth_money_input 39/1/16/8 · orth_unit_output 48/0/3/13 · r2 54/0/9/1. Year pairs (n=16): r2 6/0/9/1.

r2 by unit × order (/16): 分钟 16/16, 小时 16/16, 天 16/16, **年 6 (duration-first) / 15 (amount-first)**.
r2's 11 errors are all on 年; 10/11 are duration-first (year precedes amount). year→currency occurs only on same-value
pairs (4/4); year→day splits 4 same / 3 distinct.

vs r2 (new cross errors / fixed cross errors / new conflict errors / retain changes): base 72/3/12/0 · sum 27/9/4/0 ·
orth_unit_input 20/9/4/0 · orth_money_input 29/7/7/0 · orth_unit_output 27/9/4/0. Retain changed: 0 for every method.
r2 breaks 3 items the base had right (all 年 duration-first → `17天`); orth_money_input breaks 4 (卢比→卢布).
orth_unit_output shares 128/152 outputs with `sum` and identical aggregate scores.

**Decision: `keep_reference_r2`.** No method reaches r2's 117/128 with zero new critical fact errors. The verb-fixed,
order-only manipulation reproduces the R47.12 failure: the year confusion is tied to the year-first position in these two
templates. Orthogonalising input or output directions does not remove the interference on the main metric; input-side
orthogonalisation against the money direction trades years (26/32) for 泰铢 (0/16 → `泰米`) and amount-binding errors.
This is a template-level correlation on 64 synthetic pairs, not a general causal claim about position.

## Files

- Scripts: `inputs.py` (A69), `eval.py` (A70/A71), `agent.py` (scheduler), `score.py` (A72), `run.sh`, `server.sh`, `common.py` (verbatim reference)
- Config / lock: `config.json` (= docs/research/hy-mt3-r47-13.json), `inputs.json`, `input_sha256.txt`, `manifest.json`, `methods_check.json`
- Environment: `environment.txt`
- Scheduler record: `agent.log` (JSON lines: manifest, resume, choice, exit, done), `server.log`
- Smoke: `smoke/smoke.json`, `smoke.log`
- Per-sentence outputs: `c0–c7.jsonl`, `f.jsonl`, `r.jsonl` (+ `.log`, `.time.json`); run-1 records as `*.partial.*`
- Scores: `results.txt` (summary + every error / NEW / FIXED / SYNONYM_ONLY / RETAIN_CHANGED line), `scores.json`, `errors.json`
- Reference scripts (digest-checked): `ref_a65_68/`
- Integrity: `SHA256SUMS`

## Verify

```
sha256sum -c SHA256SUMS
python score.py        # regenerates results.txt / scores.json / errors.json from the .jsonl files; scores.json must match
```

Recompute was performed from the unzipped package during archiving (`archive.sh`) and matched byte-for-byte.

## Not proven / limits

- Two templates only, 64 synthetic pairs, one seed, one checkpoint; no frozen independent Test.
- Position effect is observed for 年 only; 分钟/小时/天 are at ceiling for r2, so no order effect can be seen for them.
- Strict tier requires Arabic digits and exact term adjacency; synonym tier is a conservative list, not a human evaluation.
- No retraining or parameter tuning was performed on this re-verification set.
