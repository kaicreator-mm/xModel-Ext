# R47-HyMT3-A97-A100 — Hy-MT3 1.8B, whole-model deployment and final summary (R47.20)

Private evidence package. Public Git carries desensitized scripts, result summaries and this README.

## Identity

| item | value |
|---|---|
| round / tasks | R47.20 / A97–A100 |
| work base | `20a80d9` (planning `b6899a7`) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| upstream | R47.19 G19 (`a93_96/selection.json`): `skip_on_negative.G19` skips A97–A99 unless a candidate passes |

## Gate status and content

**A97–A99 SKIPPED by G19 (`skip_on_negative.G19`). A100 executed: `final.json` / `final.txt` record the 24-node terminal state, gates
G15–G20, verdicts and the evidence index.**

- 24 nodes: A77–A96 DONE; A97 / A98 / A99 SKIPPED (G19 no candidate); A100 DONE.
- Gate results: **G15** direction L31 (seed 47), readout control within 2 points of L31 at 2 of 3 seeds, L16 not advantage, retrieval net +35 with 3 new critical;
  **G16** SITE_FOUND — L23 prediction passes (nec 0.985, suf 0.979, 4/4 categories; controls ≈0.006/0.039), L31 prediction readout-only, source-position effect ≈0 at every layer;
  **G17** COMPOSITION_PASSES — direct sum 53/52/54 vs joint R2 51/50/52 on D17 cross (out of 64), singles both-right 17/16/17 → combined wrong 0/1/0, reverse-order identical, unload exact, projection no benefit;
  **G18** NO_QUALIFIED_INTERVENTION — no arm has zero new critical errors on both D18 (real, 80) and the stress set (synthetic, 96); frozen candidate = none;
  **G19** NO_CANDIDATE_FROM_G18 → A97–A99 skipped; **G20** SKIPPED (A99 not run).
- Answers to the research questions (negative and positive):
  1. *Last-layer vocabulary/readout bias*: the equal-parameter Rank-4 readout control reproduces L31's gain at seeds 47/83 (within 2 pts) → the L31 effect is a readout phenomenon, not internal knowledge rewriting.
  2. *Plain low-rank fine-tuning*: L16 (intermediate, frozen network back-propagation) gains less and adds 4–5 role errors per seed; L31 (last layer) is the best same-budget trained arm but is indistinguishable from a readout change.
  3. *Intermediate causal intervention*: source-position activation swaps at L8/15/16/23/31 have zero effect (necessity/sufficiency ≤0.017; greedy decodes unchanged 28–30/30); the only causal effect is on the last-token prediction state (L23 0.98–0.985; L31 1.0 readout).
  4. *Composable neural modules*: at the L23 prediction-position decision state, two domain Rank-1 patches (currency, unit) compose additively (sum ≥ joint+2/seed), are order-invariant and unload exactly; this is late decision-state editing, not a knowledge-module claim.
  5. *Real terminology retrieval*: highest net gain on synthetic sets (+35 main-64 in R47.15; +28 stress), zero training, but homograph false triggers break the zero-new-critical rule (2 retain in R47.15; 2 stress) and it lowers D18 chrF++ (−0.36); under the Chinese research prompt it beats every trained arm and matches the strongest conventional system (21.10 vs 21.33) within 0.2 chrF++.
- Real-scene result: on D18 (80 real) chrF++ base 18.58, L31_s47 18.78, comp_s47 18.76, retrieval 18.22, L16 17.57, readout 18.81; critical 23–26/80 for all — the synthetic gains (+26–28 facts on the stress set) do not carry to real sentences, where each trained arm breaks 2–4 items the base had right. On D19 the conventional LoRA D00 is prompt-sensitive (13.34 under the research prompt with 33/80 truncations; 21.18–21.33 under its native R46.8 prompt; historical R46.8 fp16 outputs 26.37, gap flagged).
- Cost: base TTFT p50 1.163 s at 3.315 tok/s single-process 4-thread CPU; retrieval adds 5.5 prompt tokens; hook arms add 14–51 % TTFT; adapter 65,680 B vs LoRA adapter 255.9 MB; peak RSS 10.9 GB (process max, shared).
- Not proven: native-speaker semantic confirmation; the frozen Independent Test (never touched); real device (phone) latency/memory; transfer to other models; whole-model Q4_K_M (skipped by gate); the cause of the historical-vs-reproduced LoRA chrF gap.

## Files

`final20.py`, `archive_r47.sh`, `final.json`, `final.txt`, logs, `environment.txt`, `progress.jsonl`.

## Verify

```
sha256sum -c SHA256SUMS
python final20.py   # regenerates final.json / final.txt byte-identically (reads a77_80 .. a97_100 on the host)
```

## Not proven / limits

- The frozen Independent Test was never touched; no release or product claim is made.
- Whole-model Q4_K_M export, quantisation and device verification were only attempted if G19 passed; otherwise SKIPPED by gate.
- Human / native-speaker semantic confirmation is outstanding; all verdicts are rule-based screening.
