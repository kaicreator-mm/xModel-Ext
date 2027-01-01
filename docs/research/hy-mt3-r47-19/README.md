# R47-HyMT3-A93-A96 — Hy-MT3 1.8B, engineering competitiveness (R47.19)

Private evidence package. Public Git carries desensitized scripts, result summaries and this README.

## Identity

| item | value |
|---|---|
| round / tasks | R47.19 / A93–A96 |
| work base | `20a80d9` (planning `b6899a7`) |
| base model model.safetensors | `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6` |
| upstream | R47.18 (G18 single candidate or none); R47.15 seed-47 bodies; retrieval index (training-side terms) |
| hardware | V100 host, CPU only, nice 15, 4 threads, single process for timing |

## A93 — conventional route binding (`baseline.json`)

Candidates = the four conventional LoRA adapters evaluated by R46.8 on dev900: D00 (r45-data-v1, reviewed_augmented, 800 steps),
G01 (r465-v1, 1600 steps), G08 (r465-v1, expanded tokenizer), N06 (r467-v1, expanded tokenizer); all PEFT LoRA r=32 (rank 64 on MLP),
alpha 64/128, all attention + MLP projections, 63.96–66.06 M trainable parameters, same base digest. Their per-adapter dev900 outputs
already exist (R46.8 raw records); the blind review file was not touched. Selection = chrF++ on dev900 my-zh minus D18/D19 (selection pool);
same-tokenizer adapters preferred (an expanded tokenizer needs resized embeddings and is not a same-tokenizer system). No retraining.

## A94 — systems on D19 (`systems.json`, `results19.txt`)

D19 (80 real sentences, locked in A89): base, retrieval, conventional LoRA (PEFT `merge_and_unload`, fp32), LoRA + retrieval, frozen R47
candidate (hook). Metrics as in R47.18. Missing arms are NOT_RUN, never imputed.

## A95 — inference cost (`cost.json`)

32 independent fixed sentences; single process, same threads; warm-up then three alternating rounds per system: prompt tokens, time to
first token (p50 / p95), tokens/s, end-to-end p50 / p95, peak RSS, disk (base model, adapter files, LoRA adapter), retrieval prompt overhead.

## A96 — product comparison (`selection.json`)

G19 (frozen): candidate vs the strongest full conventional system on D19 → fact net gain, zero new critical errors, chrF++ not below that
system, and within the pre-recorded target-device budget (adapter ≤ 50 MB, RAM overhead ≤ 100 MB, latency overhead ≤ 10 %). Similar
metrics → prefer the simpler system. Pass → A97–A100; fail → A97–A99 SKIPPED and A100 closes with the negative result.

**G18 froze no candidate, so the A94 "frozen candidate" arm is NOT_RUN and G19 has no candidate to admit: decision
`NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED`.** The round still compares retrieval and the conventional route as required, and records
the diagnostic R47 arms (not candidates).

A93 bound the conventional LoRA **D00** (r45-data-v1 `reviewed_augmented`, 800 steps, 63.96 M trainable, adapter sha `b0dd122d…`, base digest
matches, same tokenizer; selection on dev900 my-zh minus D18/D19: D00 21.94 > G01 21.74 > G08 19.25 > N06 18.90 chrF++; G01 is the same
tokenizer, G08/N06 use an expanded tokenizer). No retraining.

A94 — D19 (80 real sentences, locked in A89) under **two prompt protocols**:

| protocol | system | critical/80 | digits ok | term wrong | truncated | chrF++ (sentence mean) |
|---|---|---|---|---|---|---|
| R47 research prompt (中文) | base | 17 | 67 | 5 | 0 | 20.63 |
| | retrieval | 17 | 65 | 3 | 0 | **21.10** |
| | L31_s47 (diag) | 16 | 68 | 5 | 0 | 20.65 |
| | comp_s47 (diag) | 17 | 67 | 5 | 0 | 20.49 |
| | lora (D00 merged) | 41 | 40 | 11 | 33 | 13.34 |
| | lora_retrieval | 36 | 45 | 5 | 23 | 14.86 |
| R46.8 native prompt (English card template) | base_native | 25 | 75 | 20 | 3 | 2.22 (base emits EOS at once → empty) |
| | lora_native | 16 | 67 | 4 | 2 | 21.18 |
| | lora_retrieval_native | 16 | 67 | 5→4 | 2 | **21.33** |

- **Prompt protocol dominates**: the R39–R46 LoRA answers the English card template (its training protocol); under the R47 Chinese
  research prompt it is out of distribution and loops (33/80 hit the 36-token cap). Conversely the base model emits EOS immediately on
  the English card template and only translates under the Chinese research prompt. Under each model's own prompt the numbers are:
  research prompt → retrieval 21.10 ≥ base 20.63 ≈ L31 20.65 > comp 20.49; native prompt → lora_retrieval 21.33 ≈ lora 21.18 ≫ base_native.
- **Historical R46.8 D00 outputs** on the same 80 D19 sentences score **23.89 corpus / 26.37 sentence chrF++** (fp16 GPU, R46.8 harness),
  higher than our fp32 CPU reproduction of the same prompt (lora_native 21.18). The gap is unexplained here (fp16-vs-fp32 or harness
  detail; flagged as unresolved, not used to change any decision).
- Strongest complete conventional system in this round = lora_retrieval_native (21.33); it has 16 critical (2 trunc) vs base 17 under
  the research prompt, i.e. all systems are within ≈1 chrF++ point of the base once each is run under a sensible prompt. No candidate
  exists to beat them → G19 cannot admit anything.

A95 — cost (32 fixed sentences from the selection pool, single process, 4 threads, warm-up + 3 alternating rounds):

| system | prompt tokens | TTFT p50 (s) | TTFT p95 (s) | tokens/s | e2e p50 (s) | peak RSS (MiB) | disk |
|---|---|---|---|---|---|---|---|
| base | 91.1 | 1.163 | 1.671 | 3.315 | 9.599 | 10899 | 3.58 GB model |
| retrieval | 96.6 (+5.5) | 1.238 | 1.920 | 3.209 | 9.715 | 10899 | index 481 B |
| hook L16_s47 | 91.1 | 1.323 | 2.108 | 2.924 | 9.998 | 10899 | 65,680 B |
| hook L31_s47 | 91.1 | 1.677 | 2.627 | 2.545 | 12.298 | 10899 | 65,680 B |
| hook readout_s47 | 91.1 | 1.757 | 2.670 | 2.439 | 12.636 | 10899 | 65,680 B |

(peak RSS is the process maximum, monotone across systems; Python hook overhead costs 14–51 % TTFT. Merged LoRA has base timing with a
255.9 MB adapter on disk.)

A96: G19 has no qualified candidate (G18 froze none) → selection = `NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED`; A97–A99 are skipped by the
DAG `skip_on_negative.G19`; A100 records the negative conclusion. Retrieval is the simplest zero-training arm and matches the best
conventional system within 0.2 chrF++ under its own prompt (21.10 vs 21.33) — recorded as experience, not as a product win.

## Files

`a93_baseline.py`, `eval19.py`, `score19.py`, `run19.sh`, `archive_r47.sh`, `common.py`, `semantic.py`, `baseline.json`, `d19_items.json`,
`cost32.json`, `d19_hooks.jsonl`, `d19_lora.jsonl`, `cost.json`, `systems.json`, `selection.json`, `results19.txt`, logs, `environment.txt`, `progress.jsonl`.

## Verify

```
sha256sum -c SHA256SUMS
```

## Not proven / limits

- The conventional LoRA was selected on the same pool D19 is drawn from (dev900 minus D18/D19); the R47 arms and retrieval were never tuned on D19, so the comparison is conservative against them, not for them.
- CPU timing only; no phone / GPU; merged-LoRA timing = base-model timing with a larger disk footprint.
