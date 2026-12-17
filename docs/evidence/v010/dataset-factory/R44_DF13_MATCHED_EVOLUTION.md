# R4.4 DF13 — actual matched data evolution on V100

Scope: `COMPLETE_SCOPED` engineering evidence, not dataset admission, scientific/blind evaluation, automatic adoption, or release qualification. ADS 4.19.0. All large artifacts remain outside Git under `/tmp`.

## Exact identities

- Actual successful training/evaluation HEAD: `1c891daf5a873286336925363c266f9db2e1f0de`, tree `a8428dd6b46fe12eef6bcb39705dce83f1118cf9`.
- Evidence-rich registry relink HEAD (CPU only, no retraining or new metrics): `b3a97313bce89fe97f922e1bf9d87eefec5163ef`, tree `14a83feadc405b48e7d85b6f715042a0a453afa5`.
- Plan: `a87d5c20ef72d74632de35338eba091ea228e966cec5520baf61baf49c2baf85`.
- Comparison report: `cb37a2e9da35cfb1ead5749f6c72eedb1d905c772f82a8c5947e852967bd32a9`.
- Evidence-rich experience: `e24bde69fcf28ca557d28f4be6974310133817322ba9ca7771298458f58d2a9c`.
- Student: existing Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; no model download. Runtime: Python 3.13.18, Torch 2.10.0+cu126, Transformers 5.24.1, TRL 1.18.0, PEFT 0.21.2, Tesla V100-SXM2-16GB.
- Ledger: `/tmp/df13-actual-v4/ledger.json`, SHA256 `e1d6ffd64f4bf020a0356d80d04c40f3b8b4de818b23fd3a56de4d4873032bac`; index SHA256 `cd0e6c766d3749e5a168d31c93b651283d3796caff8b7fe8bf19e6e33b055de1`; native log SHA256 `6d6cdaaf4d5af684d1e322c677fb5e4f51abc6f7983721bf21f867387013069d`.

## Data and matched controls

Only `fit.candidate.jsonl` (72 rows) fed training. `dev_selection.candidate.jsonl` (24 rows) was used only for DEV scoring; `retention.candidate.jsonl` (12 rows) only for separate RETENTION scoring. INDEPENDENT_EVAL bytes were never read by planning, training, or generation. These are previously authored engineering candidates, not blind scientific data.

- Reference arm: original 72 FIT rows in file order, 2208 actual supervised next-token positions.
- Candidate arm: deterministic typed-quality screening and family-aware composition of the same FIT pool only, 60 rows, 2331 actual supervised next-token positions. No teacher call, external generation, or evaluation-reference augmentation.
- Both arms: same base/tokenizer/revision, seed 42, rank 8, LR 1e-4, max length 128, sequential sampling, 60 updates, CUDA FP32 route `trl-peft-cuda-fp32-v1`; update tolerance 0 and explicit token tolerance 123. The outer `compare_data_arms()` result is `comparable=true`, `reasons=[]`. Nested paired evaluation objects are evaluation-only; their `training_budget_matched` field is not the outer budget verdict.

## Actual training and reload

| Arm | Updates | Tokens | Train wall (s) | Peak train allocated bytes | Adapter artifact digest |
|---|---:|---:|---:|---:|---|
| Reference | 60 | 2208 | 12.4877 | 9,184,187,904 | `d56ba318a24f1fb331c5fa454f43ad1d490f5c34c5aeec88b08266f7d4181e8c` |
| Candidate | 60 | 2331 | 11.1671 | 9,184,187,904 | `04dcd9afe2b3b87b2858cc9eec9adf7642f5d1f3bfe46406ecc1f9b37324cf75` |

Both adapters were saved, independently reloaded onto a fresh FP32 base, and passed finite CUDA forward checks (`CUDA_FP32_FORWARD`). Evaluation peak allocations were about 13.9 GB. GPU was 0 MiB after the run. No base parameter change was detected by the harness.

## Actual scores — negative results retained

CHRF++ deltas are candidate minus reference. DEV and RETENTION denominators are independent and unchanged.

| Role | Direction | Reference | Candidate | Delta | Complete reference → candidate |
|---|---|---:|---:|---:|---|
| DEV | my-zh | 20.204946 | 17.001007 | **-3.203939** | 12/12 → 12/12 |
| DEV | zh-my | 2.971676 | 3.055263 | +0.083587 | 6/12 → 9/12 |
| RETENTION | my-zh | 9.665851 | 10.179063 | +0.513212 | 5/6 → 6/6 |
| RETENTION | zh-my | 0.000000 | 1.371615 | +1.371615 | 1/6 → 3/6 |

The candidate is NOT an overall quality improvement: DEV my-zh regressed materially and DEV zh-my changed only slightly. Retention improvements do not erase that regression. `adoption=NOT_DETERMINED`, `training_authorized=false`, `includes_reference_text=false`.

DEV-only aggregate next-FIT demand (`CANDIDATE_REQUESTS`):

- `my-zh / QUALITY_REGRESSION`, observed count 12.
- `zh-my / COMPLETION_GAP`, observed count 3.

No reference or generated output text is included in this demand or the registry evidence. The existing experience API exposes the actual optional `experience.evidence.comparison` report for Studio; older/digest-only experiences remain valid but do not display metrics.

## Attempts and failure experience

| Attempt | Result and retained lesson |
|---|---|
| `/tmp/df13-actual-v1` | STOPPED before GPU: explicit registry root did not exist, SQLite open failed. Added `open_registry()` parent creation and a regression test. Plan SHA256 `23498b567e0f249d1f7344f00123e6524120fc0a8973e07df0c83ebde037016d`. |
| `/tmp/df13-actual-v2` | ACTUAL NEGATIVE FP16 run at LR 1e-4: 60 reference updates completed, but Infinity/NaN gradients caused strict receipt serialization to fail. No valid matched arm or comparison. Failure SHA256 `40ac35b13b0c7348218c7a9662e1601f03e7e0c0ac0ff62b890156c54a35a0dc`; native checkpoint/log retained. |
| `/tmp/df13-actual-v3` | ACTUAL NEGATIVE FP16 run at LR 1e-5: the same numerical instability occurred. New explicit guard retained `nonfinite-metrics.json` and rejected the arm before comparison. Failure SHA256 `4aca21d6dd14692c1430d78529cd937ba11052e248eead2266b569693c01dffd`. Lowering LR was not a valid fix. |
| `/tmp/df13-actual-v4` | FP32 removed GradScaler instability; both arms, reload, DEV/RETENTION scoring, comparison and registry link COMPLETE. Exit 0 and final GPU 0 MiB. |
| Evidence relink | First isolated `-I` invocation lacked the explicit source path and failed before writes; corrected invocation linked only the existing actual ledger, with plan-id assertion and no GPU. No retraining or metric fabrication. |

CPU tests during implementation: final DF13 suite 11/11; typed registry plus DF13 16/16; integrated focused suite 67/67 before the final two small fixes. Final closure regression is recorded separately in the closeout evidence.

## What was not proven

No live remote teacher, blind/independent quality result, broad dataset admission, scientific improvement, production deployment, or release qualification is claimed. Sixty updates on a small engineering bundle cannot establish generalization. FP16 failure artifacts are retained as negative results; FP32 is the successful route for this exact V100/model/data/budget tuple, not a universal performance recommendation.
