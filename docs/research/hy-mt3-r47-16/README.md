# R47-HyMT3-A81-A84 — Hy-MT3 1.8B, intermediate-layer causal localisation (R47.16)

Private evidence package. Public Git carries desensitized scripts, pairs, result summaries and this README.

## Identity

| item | value |
|---|---|
| round / tasks | R47.16 / A81–A84 |
| work base | `20a80d9` (planning `b6899a7`) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| upstream | R47-HyMT3-A77-A80.zip (A80 DONE; G15 decision recorded in `a77_80/paired.json`) |
| rules | `semantic.py` `fb9e3479ca62dafe4aa99201c21d3ca56d5b933ea3987d2282b5968c62c25207` (verbatim) |
| hardware | V100 host, CPU only, nice 15, 4 threads, single worker |

## Method

Minimal pairs (`pairs.json`): 32 discovery + 32 replication; currency / time / negation / action, 8 each per set; the two versions
differ in ONE source item (e.g. `၇ ကျပ် ရှိတယ်။` vs `၇ ဘတ် ရှိတယ်။`). Teacher-forced input = prompt + the common output prefix of the
base; the target is the first diverging token (y_c clean, y_p perturbed). Fixed per pair: source span, prediction position, a
random control position. No training-family overlap, no D15 overlap. delta = logP(y_c) − logP(y_p).

- A82 necessity: clean input, swap in the paired perturbed activation at the layer output (L8/15/16/23/31), SOURCE and PREDICTION
  position separately; effect = (delta_swap − delta_clean)/(delta_pert − delta_clean). Controls: same-value backfill (must be 0),
  random position.
- A83 sufficiency: perturbed input, swap back the clean activation; effect = (delta_back − delta_pert)/(delta_clean − delta_pert).
  Controls: equal-norm random vector, no hook, unload. The source-position swap is also greedy-decoded (prefill patched, cache
  recomputed) to record whether the fact changes while the sentence stays intact.
- A84 sites: ≤ 2 sites from discovery (weakest-direction effect, sentence-intact filter) → bidirectional swap on the replication set → G16:
  both directions in the right sense and above both negative controls, ≥ 3/4 categories same direction, unload consistent. A prediction-position
  swap at L31 is a readout effect only.

## Results

Base outputs of the 64 pairs: 30/32 (discovery) and 28/32 (replication) are discriminable (the two base continuations differ at the first
diverging token; by category disc 8/8/8/6, repl 8/8/8/4). delta = logP(y_c) − logP(y_p); effects are normalised to 1.0 = fully reaches the
other version's preference.

**Necessity (A82, swapping the perturbed activation into the clean input; discovery set, 30 pairs; same-value backfill max |effect| = 0.00):**

| layer | source pos | prediction pos | random-pos control | flipped (pred) |
|---|---|---|---|---|
| L8 | +0.017 | +0.009 | 0.09–0.11 | 0/30 |
| L15 | +0.010 | +0.410 | 0.03 | 11/30 |
| L16 | +0.009 | +0.428 | 0.03 | 11/30 |
| L23 | +0.001 | **+0.979** | 0.05 | 29/30 |
| L31 | +0.000 | +1.000 (readout, by construction) | 0.03 | 30/30 |

**Sufficiency (A83, swapping the clean activation back into the perturbed input; equal-norm random-vector control ≈ 0; no-hook clean outputs identical):**

| layer | source pos | prediction pos | random control | recovered (pred) |
|---|---|---|---|---|
| L8 | +0.016 | +0.002 | −0.003 | 0/30 |
| L15 | +0.001 | +0.429 | 0.013 | 12/30 |
| L16 | +0.001 | +0.453 | 0.028 | 14/30 |
| L23 | −0.000 | **+0.971** | 0.10 | 30/30 |
| L31 | +0.000 | +1.000 (readout) | 0.14 | 30/30 |

- **Source-position swapping does nothing at any layer** (|effect| ≤ 0.02 necessity and sufficiency; greedy decodes of the source-swapped
  perturbed input stay byte-identical to the perturbed output in 28–30/30 pairs): the differing source item is NOT read out from the single
  source position; its effect reaches the prediction through the full forward pass. No source-site localisation is supported.
- **Prediction-position swapping is the only causal effect and it increases monotonically with depth**: L8 ~0, L15/L16 ~0.42, L23 **0.98**,
  L31 1.00. L31's effect is the final-step readout (trivially 1.0: it replaces the hidden state that produces the logit). L23's near-total
  effect means the decision is already formed on the last-token state by layer 23 — a late decision-state site, not a knowledge module.
- **A84 / G16**: replication set (28 pairs) at the two discovery-selected sites: L31 prediction passes (nec 1.000 / suf 1.000, controls 0.000 / 0.028,
  4/4 categories) but is flagged `readout_only`; **L23 prediction passes** (nec **+0.985**, suf **+0.979**, controls nec_rand +0.006 / suf_rand +0.039,
  4/4 categories same direction: currency 0.967/0.973, time 0.985/0.984, negation 1.001/0.971, action 0.990/0.995) and is not a final-step readout.
  **G16 decision: SITE_FOUND → site = (layer 23, prediction position)**; A85–A88 run at this site with the DAG's frozen protocol.
- Honest caveat: the qualified site is a last-token decision state 8 layers before the LM head, not a source-position fact store; the frozen G16
  rule admits it, and R47.17 tests whether two domain Rank-1 patches at this site compose, interfere and roll back.
- Two bugs were fixed before any formal result (documented in `_failed_attempt1_position_ids/`, `_failed_attempt2_predpos.out`): zero
  `position_ids` (RoPE broken → garbage base outputs, caught at A81) and the prediction position indexed with the clean-prompt length on the
  perturbed input (off-by-length IndexError, caught at A82 before writing any row). A81–A83 were re-run clean after the fixes.

## Files

`patch16.py`, `run16.sh`, `archive_r47.sh`, `common.py`, `semantic.py`, `pairs.json`, `loss_map.json`, `rescue_map.json`, `sites.json`,
`patch16.log`, `*.log`, `environment.txt`, `progress.jsonl`, `results16.txt`.

## Verify

```
sha256sum -c SHA256SUMS
```

## Not proven / limits

- Single model, self-composed pairs, base-model-relative "correct" continuation; model-relative localisation, not human correctness.
- One random position per pair; equal-norm random vector control for sufficiency only; layer outputs only (no head-level).
- G16 is a resource-allocation rule, not a significance test.
