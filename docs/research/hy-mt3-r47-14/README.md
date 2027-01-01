# R47-HyMT3-A73-A76 — Hy-MT3 1.8B, semantic review, three-seed retraining (R47.14)

Private evidence package. Public Git (kaicreator-mm/xModel-Ext, branch `docs/hy-mt3-r47-results`, PR #143) carries
only desensitized scripts, config, inputs, result summaries and the evidence README. Base weights, the activation
cache, raw logs and trained adapters stay outside Git (adapters are included here for exact reproduction).

## Identity

| item | value |
|---|---|
| round / tasks | R47.14 / A73–A76 |
| work base (PR #143 HEAD at start) | `5f6f35b8e6555e89f1989b0830d3bda1af28d487` (review commits `6d9b428`, `5f6f35b` on top of my `3409a64`) |
| reference package | R47-HyMT3-A69-A72.zip `7fe52d7ae1f2542e3e39bc5b78bb7acc79db309a3a40282e23205d77313f2eff` (A73 input, read-only) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| training cache a36_42/cache.safetensors | `f3882c09101751131239ab1197d532550db3f0a6d9e26dc863dba99f1c5e00f5` |
| inputs.json (A74 lock) | `b6adebf4aacfd1e5ae278e9d3740719bac2d1b7cf42dcbe069df8bcd89a10ff3` (168 items) |
| lock.json (inputs + scoring digests) | `e4358afa4869f3e11372077e17ac771d0f8e32d3cee0fd0b8847008097ccd5f7` |
| semantic.py (scoring rules, v3) | `fb9e3479ca62dafe4aa99201c21d3ca56d5b933ea3987d2282b5968c62c25207` |
| score14.py | `4c46f1b2fe566183baf0578f411cfc350e76aa7f60f1db633b28ede86d39b2c1` |
| inference manifest.json | `1af26c4a168470a81e228180d26805523973a46de20ce578d5b74eac3b6041e7` (manifest sha `1d07f4ec…`) |
| scores.json / results.txt | `2c86610e11462734b38f8dcc41bfb62e5cc36838e1b7d9e18b1c0da9255bbad2` / `41bfed709ad09114047bc34fbdccdf494aa64669d2a86ee2188aef2709626e65` |
| train_report.json | `74f092c4f61ace06d56496d2b43f6f18766ef9738706550d4340899b13b50f1d` |
| a73_semantic.json / a73_report.txt | `bfc90fec50a2c42a2b4d0e6b633eb54bf9fe88f6a07768f82aa7836d90b679fc` / `86b98bdd54d1658f149d58e30790c80b69160e451e847d19be69e7855249e4e4` |
| scheduler | MiniCPM5-2B-Q4_K_M `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`, loopback llama-server, grammar-constrained to pending batch names |
| hardware | V100 host, CPU only (`CUDA_VISIBLE_DEVICES=''`), nice 15, 2 eval workers × 4 threads, scheduler 3 threads; GPU queue untouched; 16 logical CPUs |

## A73 — semantic re-review of R47.13 (read-only on a69_72)

- Reproduced the review screen `给{n}(分钟|小时|天|年)` on strict hits: base 0, sum 10, orth_unit_input 11,
  orth_money_input 8, orth_unit_output 10, **r2 11** (IDs x0301 x0311 x1101 x1201 x1211 x1301 x1311 x3201 x5301 x6101 x6201, all
  amount_first); after exclusion r2 106/128, duration_first 54/64, amount_first 63→52/64 — exactly as in the handoff.
- Correction direction verified: the 12 conflict labels (expect = asserted, reject = negated) match the reference eval.py.
- Old metric reproduced by the new field tier for all six methods (48/99/106/95/99/117; conflict 0/8/8/5/8/12; retain 12).
- New independent semantic layer (whole-number, unit-specific role rules; 58 positive/negative self-test cases in
  `semantic.py::selftest`, covering number boundaries, same-value repetition, year→day, 给时长, 支付时长, 支付…的费用,
  synonym collisions 分⊂分钟 / 日⊂日元, scene nouns and Chinese numerals):

| R47.13 method | strict hits | pass | error | ambiguous | 给时长 | 支付时长 | duration_first (strict/pass/error) | amount_first (strict/pass/error) |
|---|---|---|---|---|---|---|---|---|
| base | 48 | 39 | 8 | 1 | 0 | 8 | 24/24/0 | 24/15/8 |
| sum | 99 | 83 | 14 | 2 | 9 | 10 | 48/48/0 | 51/35/14 |
| orth_unit_input | 106 | 91 | 13 | 2 | 8 | 9 | 53/53/0 | 53/38/13 |
| orth_money_input | 95 | 74 | 19 | 1 | 8 | 18 | 40/40/0 | 55/34/19 |
| orth_unit_output | 99 | 83 | 12 | 4 | 8 | 8 | 48/48/0 | 51/35/12 |
| r2 | 117 | **87** | **29** | 1 | 11 | 28 | 54/54/0 | 63/33/29 |

The handoff's 11 给时长 hits are a subset: 支付时长 (`需支付17年`, `要支付17天`) adds 18 more for r2. Every r2 role error
is amount_first; duration_first hits are 54/54 clean. The R47.13 "amount-first advantage" on years is therefore a
field-match artefact: the model satisfies the binding by making the year the object of 支付. Pending for the lead: 12
items over all methods (1 for r2: x5311 `需为263卢比支付17年费用`, amount as beneficiary). These R47.13 verdicts are
regression-asserted unchanged under rule versions v1→v3.

## A74 — frozen re-verification set (168)

128 cross = 8 currencies × 4 time units × {(3,3),(3,79)} × 2 orders in natural scenes tied to the unit
(年→合同 `စာချုပ်`, 天→住宿 `ဟိုတယ်`, 小时→租赁 `ငှားရမ်းမှု`, 分钟→停车 `ကားရပ်ခြင်း`); both orders of a pair share the
predicate `ပေးရမယ်။`; `amount_first` adds the object marker `ကို`. Scene nouns were chosen from two candidates per unit by a
base-model translation check before locking (`a74_scene_smoke.json`, non-expert proxy; the planned 订阅 `စာရင်းသွင်းမှု` was
rendered 登记 by the base and was not used). Plus the 12 conflict + 12 retain (reused verbatim, 24 shared sources) and
the 16 R47.10 action items (re-derived from the reference a57_60 eval.py). Leak checks: 0 overlap with the 48 training
phrases (values 5/25/800 vs 3/79), 0 overlap with the R47.13 new sets, training labels contain no sentence template.
Scene and unit are confounded by design.

## A75 — three-seed retraining and 1680-output evaluation

- `train14.py` = the a61_64/a50_56 method with the hardcoded `torch.manual_seed(47)` made a parameter; same cache
  (digest-verified; fresh CPU capture differs from the cache by ≤1.0e-5, training uses the cached tensors), AdamW lr
  0.003, 24 optimiser steps, clip 1.0, A ~ U(±6144^-0.5), B = 0.
- **Seed 47 reproduces the reference exactly**: r2_s47, money_s47, unit_s47 and sum_s47 are byte-identical to the
  R47.12–R47.13 reference files (`086269dd…`, `b2848906…`, `1a0f89a2…`, `14cf83ff…`). Comparability with the earlier
  rounds is therefore exact, not approximate.
- Initial parameter digests differ across seeds for r2, money and unit (`init_distinct_all = true`; money and unit share
  an init within a seed because each fit resets the seed, as in the reference). All 9 fits reach 100 % train accuracy
  at step 24 (final loss r2 0.0042/0.0041/0.0117; money 0.023/0.026/0.026; unit 0.00037/0.00031/0.00031). All adapters
  16384 parameters.
- Evaluation: 10 methods (base + per seed {joint Rank 2, direct sum, unit-input-orthogonal}) on 168 items in 11 batches
  (c0–c7 by currency, f, r, a), 8-row chunks (80 sequences per forward), L31 `mlp.down_proj`, frozen base, greedy,
  22-token cap, MiniCPM scheduling (11 choices, all within the pending set). Smoke: hook removed, base byte-identical
  before/after, parameters untouched, base-in-batch == no-hook 80-sequence control. **Outputs 1680, truncated 0.**
  Inference ran twice (v1-locked and v2 rule sets): **1680/1680 outputs identical**; the v1 batch files are kept as `*.partial.*`.

## A76 — results (denominators explicit; "pass" = semantic tier, Chinese numerals accepted; "strict" = R47.13 Arabic-only metric)

| method | strict/128 | pass | ambiguous | undetermined | cn | conflict/12 | retain changed/12 | action/16 | pairs both / only-df / only-af / neither (n=64) |
|---|---|---|---|---|---|---|---|---|---|
| base | 48 | 48 | 0 | 0 | 0 | 0 | 0 | 12 | 24/0/0/40 |
| r2_s47 | 112 | **124** | 3 | 1 | 16 | 12 | 0 | 16 | 60/4/0/0 |
| sum_s47 | 76 | 97 | 2 | 1 | 24 | 8 | 0 | 14 | 45/3/4/12 |
| orth_unit_input_s47 | 78 | 98 | 3 | 1 | 24 | 8 | 0 | 14 | 45/3/5/11 |
| r2_s83 | 123 | **127** | 1 | 0 | 5 | 12 | 0 | 16 | 63/1/0/0 |
| sum_s83 | 75 | 79 | 4 | 0 | 8 | 7 | 1 | 14 | 34/9/2/19 |
| orth_unit_input_s83 | 78 | 81 | 4 | 0 | 7 | 7 | 0 | 14 | 36/7/2/19 |
| r2_s131 | 125 | **123** | 2 | 1 | 1 | 11 | 0 | 16 | 59/3/2/0 |
| sum_s131 | 77 | 87 | 4 | 0 | 14 | 5 | 1 | 14 | 35/12/5/12 |
| orth_unit_input_s131 | 78 | 89 | 4 | 0 | 15 | 5 | 1 | 14 | 35/14/5/10 |

Three-seed mean [lo, hi]: joint r2 strict 120.0 [112,125], pass 124.7 [123,127], conflict 11.7 [11,12], action 16.0;
sum strict 76.0 [75,77], pass 87.7 [79,97]; orth_unit_input strict 78.0 [78,78], pass 89.3 [81,98].

- **Role errors (给时长 / 支付时长): 0 for every adapter at every seed** in the natural-scene templates (base 1), versus
  29 for r2 on the R47.13 bare template. The scene noun after the duration frames its role.
- **Year and 泰铢**: r2 年 pass 29/30/30 of 32 (duration_first 16/15/16), 泰铢 15/15/13. sum / orth_unit_input fail 泰铢
  at every seed (1/0/2; outputs 泰米, 元, 布阿) and show seed-specific currency confusions (日元, 人民币, 卢布, 缅元).
- **The seed-47 "year-first weakness" of R47.13 does not reproduce here**: on natural scenes r2_s47 is 16/16 on 年
  duration_first; its 16 strict misses are `三年合同` renderings (Chinese numerals), not semantic errors.
- Cross-seed spread: joint r2 strict 112–125 (13 points); s47 is the weakest on the Arabic-only metric and the one
  most likely to write Chinese numerals (cn 16 vs 5 vs 1).
- vs joint r2 of the same seed: sum / orth_unit_input add 29–48 new cross errors, 4–6 conflict errors and 2 action
  errors per seed, change 0–1 retain outputs, and break 1–3 items the base had right; joint r2 breaks 0. Gains over the
  joint r2 are ≤3 per seed.
- Action set: r2 16/16 at every seed; sum / orth 14/14 (泰铢→泰米 on a10/a11); base 12/16 (缅元→泰铢, 泰铢→盾).
- **Pending review: 31 items** — 29 are `支付给3年合同` / `必须支付给3年合同` (money paid *to the contract*: recipient =
  the contract term, not the bare duration; the rules mark this ambiguous rather than an error) and 2 are
  `79泰铢必须分3天支付，用于酒店费用` (split-over-days reading). Per method: base 0, r2 4/1/3, sum 3/4/4, orth 4/4/4.

**Decision: `research_status_pending_review`.** No method is promotion-eligible: at every seed sum and orth_unit_input are
below the joint Rank 2 of that seed on semantic pass and carry new critical fact errors (35–56 per seed). Joint Rank 2
remains the reference; 31 items await the research lead. Screening hits are not a substitute for human or independent
semantic confirmation.

### Scoring-rule history (all three versions archived; outputs identical)

| version | change | motivation | R47.13 verdicts |
|---|---|---|---|
| v1 `47a66e11…` | initial rules (developed on R47.13 outputs) | locked before the first formal run | 87/29/1 for r2 |
| v2 `5638ace5…` | scene nouns as frame heads; `give_scene` / `pay_scene` → ambiguous | seen on 5 smoke items before any formal result: `支付3天酒店费用` was flagged | unchanged (asserted) |
| v3 `fb9e3479…` | `的+scene+费用` framing, preposition+scene (`为停车3分钟`), Chinese numerals in the semantic tier only | seen on formal outputs: 6 false-positive "errors" (`支付3分钟的停车费用`) and 16 `三年合同` strict misses | unchanged (asserted) |

v1-locked and v2-rule scores are kept (`*_v1locked.*`, `*_v2rules.*`, `a73_*_v1rules.*`, `a73_*_v2rules.*`). The strict
tier was never changed; it is the R47.13 metric and is reported alongside the semantic tier (`cn` = passes where the
strict tier missed only because of Chinese numerals).

## Files

- Scripts: `semantic.py` (rules + 58 self-tests), `a73_diag.py`, `a74_scene_smoke.py`, `inputs14.py` (A74), `train14.py` (A75),
  `eval14.py`, `agent14.py` (scheduler), `score14.py` (A76), `run14.sh`, `archive14.sh`, `server.sh`, `common.py` (verbatim reference)
- Config / lock: `config.json`, `config-r47-13.json`, `inputs.json`, `input_sha256.txt`, `lock.json`, `manifest.json`, `methods_check.json`
- A73: `a73_semantic.json`, `a73_report.txt` (+ v1/v2 rule variants), `a74_scene_smoke.json`
- A75: `train_report.json`, `train.log`, adapters `{money,unit,r2,sum}_s{47,83,131}.safetensors`, `smoke.json`, `smoke.log`
- Scheduler / env: `agent.log`, `agent_v1locked.log`, `server.log`, `run.log`, `run_v1locked.log`, `environment.txt`
- Outputs: `c0–c7.jsonl`, `f.jsonl`, `r.jsonl`, `a.jsonl` (+ `.log`, `.time.json`); first-run records as `*.partial.*`
- Scores: `results.txt` (every error / NEW / BROKE / PENDING line), `scores.json`, `errors.json`, `pending.json` (+ v1/v2 variants)
- References (digest-checked): `ref_a65_68/`, `ref_a57_60/`, `ref_a61_64/`, `ref_a50_56/`
- Integrity: `SHA256SUMS`

## Verify

```
sha256sum -c SHA256SUMS
python semantic.py        # 58/58 self-tests
python score14.py         # regenerates results.txt / scores.json / errors.json / pending.json; scores.json must match
python a73_diag.py ../a69_72   # against the read-only R47.13 directory; regenerates a73_*.(json|txt)
```

Recompute from the unzipped package was performed during archiving (`archive14.sh`) and matched byte-for-byte.

## Not proven / limits

- Natural scenes: one scene per time unit (confounded), two templates, one value pair set (3 / 3|79), 64 synthetic pairs.
- Semantic verdicts are rule-based screening with a 58-case self-test; 31 items are explicitly left undecided.
- The R47.13 bare-template role errors (`需支付17年`) and the natural-scene templates differ in both scene noun and values;
  their relative contribution is not separated here.
- No threshold tuning, no retraining beyond the reference recipe; no frozen independent Test; no human evaluation.
